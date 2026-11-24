// src/core/expert_tier.cpp - the routed-expert tiers.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/core/memory_usage.hpp"
#include <cstdlib>

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include <cstdio>
#include <optional>

#include "basalt/core/expert_source.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::memory_usage(MemoryUsage& usage) const {
    if (!usage.claim(this)) return;
    usage.device(device_, "experts", cache_.mapped_bytes() + ext_.mapped_bytes());
    for (const auto& peer : peers_) {
        usage.device(peer->device(), "expert_helper", peer->cache().mapped_bytes());
        usage.device(peer->device(), "scratch", peer->device_scratch_bytes());
    }
    for (const auto& share : shares_)
        if (share) share->memory_usage(usage);
    if (peer_workspace_backup_.capacity()) usage.host["expert_swap_workspace"] += peer_workspace_backup_.capacity();
    if (parked_main_cache_.capacity()) usage.host["expert_homes"] += parked_main_cache_.capacity();
    for (const auto& alloc : ram_allocations_)
        usage.host["resident_experts"] += alloc.capacity();
    for (const auto& pin : ram_pins_) {
        usage.host["pinned_experts"] += pin.registered_bytes;
        usage.host["locked_experts"] += pin.locked_bytes;
    }
}
namespace {

constexpr size_t kMaxPending = 128;              // copies claimed a window
constexpr size_t kEvents = 2 * kMaxPending;      // a window's and the last one's copies
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}
}  // namespace

ExpertTier::ExpertTier(ExpertTierSpec spec) : s_(std::move(spec)) {}

ExpertTier::~ExpertTier() {
    if (peer_decode_rows_) cudaFree(peer_decode_rows_);
    std::string read_err;
    await_reads(read_err);   // the reads write into the RAM tier freed below
    if (file_.data() != nullptr) platform::ram_guard_reclaim_view(nullptr, 0);   // before the view is unmapped
    report("final");
    if (copy_stream_) issue(-1, kAllPieces);
    if (!peer_moves_.empty()) {   // every card: an idle card's sync is cheap, a skipped one leaves a copy in flight
        std::string e;
        for (const auto& p : peers_) p->read_wait(e);
    }
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);
    if (out_stream_) cudaStreamSynchronize(out_stream_);
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    if (parked_main_cache_.data()) core::unpin_ram(parked_main_cache_.data(), parked_main_pin_);
    for (cudaEvent_t e : events_) cudaEventDestroy(e);
    for (cudaEvent_t e : out_events_) cudaEventDestroy(e);
    if (fetch_ev_) cudaEventDestroy(fetch_ev_);
    close_fetch_scratch();
    if (gap_ev_) cudaEventDestroy(gap_ev_);
    if (copy_stream_) cudaStreamDestroy(copy_stream_);
    if (out_stream_) cudaStreamDestroy(out_stream_);
    if (fetch_stream_) cudaStreamDestroy(fetch_stream_);
    for (size_t l = 0; l < ram_.size(); ++l) {
        if (ram_[l] == nullptr) continue;
        if (l < ram_pins_.size()) core::unpin_ram(ram_[l], ram_pins_[l]);
    }
    ram_allocations_.clear();
    platform::free_aligned(act_);
    if (held_ev_) {
        cudaEventSynchronize(held_ev_);
        cudaEventDestroy(held_ev_);
    }
    cudaFree(held_dev_);
    cudaFreeHost(held_pin_);
    cudaFree(route_counts_);
    cudaFree(zero_row_);
}

const ExpertTierSpec::Replacement* ExpertTier::replacement(int layer, int id) const {
    if (s_.replacements.empty() || id < 0 || id >= n_expert_) return nullptr;
    const auto& r = s_.replacements[(size_t) layer * n_expert_ + id];
    return r.bytes ? &r : nullptr;
}

uint64_t ExpertTier::expert_bytes(int layer, int id) const {
    return blob_bytes_at(layer, id);
}

uint64_t ExpertTier::ram_stride(int layer) const { return ram_stride_[(size_t) layer]; }

uint8_t* ExpertTier::ram_place(int layer, int32_t place) const {
    return ram_[(size_t) layer] + (ram_offsets_.empty() ? (uint64_t) place * ram_stride(layer) :
                                  ram_offsets_[(size_t) layer][(size_t) place]);
}

int32_t ExpertTier::take_spare(int layer, uint64_t bytes) {
    if (ram_spares_.empty()) return std::exchange(spare_[(size_t) layer], -1);
    auto& slots = ram_spares_[(size_t) layer];
    const auto& off = ram_offsets_[(size_t) layer];
    const auto it = std::find_if(slots.begin(), slots.end(), [&](int32_t p) {
        return off[(size_t) p + 1] - off[(size_t) p] == bytes;
    });
    if (it == slots.end()) return -1;
    const int32_t result = *it;
    slots.erase(it);
    return result;
}

void ExpertTier::release_spare(int layer, int32_t place) {
    if (ram_spares_.empty()) spare_[(size_t) layer] = place;
    else if (place >= 0) ram_spares_[(size_t) layer].push_back(place);
}

bool ExpertTier::open(const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err) {
    cudaGetDevice(&device_);
    const char* profile = std::getenv("BASALT_DS_PROFILE_PEER_EXCHANGE");
    profile_peer_exchange_ = s_.name == "deepseek41" && profile && profile[0] == '1' && profile[1] == '\0';
    n_layers_ = s_.n_layers;
    n_expert_ = s_.n_expert;
    uint64_t one_each = 0, one_each_ram = 0, max_blob = 0;   // bytes of one slot in every layer, of one RAM place in every layer
    ram_stride_.resize((size_t) n_layers_);
    bool any_per_expert = false;
    uint64_t compact_ram_total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& e = s_.layers[(size_t) l];
        uint64_t bytes = e.blob_bytes;
        if (!s_.replacements.empty())
            for (int id = 0; id < n_expert_; ++id) bytes = std::max(bytes, blob_bytes_at(l, id));
        ram_stride_[(size_t) l] = bytes;
        const uint64_t aligned = (bytes + 255) / 256 * 256;
        one_each += aligned;
        one_each_ram += bytes;
        max_blob = std::max(max_blob, aligned);
        any_per_expert = any_per_expert || has_per_expert(l);
        if (s_.replacements.empty()) compact_ram_total += layer_bytes(l);
        else {
            uint64_t population = 0;
            for (int id = 0; id < n_expert_; ++id) population += blob_bytes_at(l, id);
            one_each_ram -= bytes - (population + n_expert_ - 1) / n_expert_;
            compact_ram_total += population;
        }
    }
    fetch_scratch_max_blob_ = max_blob;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    one_each_ = one_each;
    auto slots_in = [&](uint64_t room, uint64_t left_free) {
        return (int) std::min<uint64_t>(room > left_free ? (room - left_free) / one_each : 0, (uint64_t) n_expert_);
    };
    if (!load_rank(err)) return false;
    const bool mixed = !s_.replacements.empty();
    const auto mixed_slots = [&](uint64_t room, uint64_t keep, int first, int lo, int hi) {
        if (room <= keep) return 0;
        room -= keep;
        int slots = 0;
        for (int r = first; r < n_expert_; ++r) {
            uint64_t cost = 0;
            for (int l = lo; l < hi; ++l)
                cost += (expert_bytes(l, ranked(l, r)) + 255) & ~uint64_t{255};
            if (cost > room) break;
            room -= cost;
            ++slots;
        }
        return slots;
    };
    const uint64_t asked_free = (uint64_t) s_.vram_reserve_mib << 20;
    int copies = slots_in(free_b, reserve.copies + asked_free);
    if (any_per_expert)
        copies = (int) std::max<int64_t>(copies, fit_tiered_slots(free_b, reserve.copies, asked_free, n_expert_));
    int main_homes = mixed ? mixed_slots(free_b, reserve.homes + asked_free, 0, 0, n_layers_) :
                             slots_in(free_b, reserve.homes + asked_free);
    start_floor_ = free_floor_ = asked_free;
    if (s_.expert_cache > 0) {
        cap_per_layer_ = s_.expert_cache / n_layers_;
        exact_per_layer_ = std::min<int64_t>(cap_per_layer_, n_expert_);   // honoured or refused (plan_ext), never trimmed
    }
    if (s_.diag_tier_vram >= 0) cap_per_layer_ = cap_per_layer_ >= 0 ? std::min<int64_t>(cap_per_layer_, s_.diag_tier_vram) : s_.diag_tier_vram;
    if (cap_per_layer_ >= 0) {
        copies = (int) std::min<int64_t>(copies, cap_per_layer_);
        main_homes = (int) std::min<int64_t>(main_homes, cap_per_layer_);
    }

    // The second cards (model::PeerHooks): each owns a block of layers and holds that block's second-card homes, so every
    // layer has one. They open here, before the prompt buffers and the RAM reading below, so the RAM tier sees their host
    // buffers; a card that would hold nothing is refused there, not left idle.
    layer_card_.assign((size_t) n_layers_, 0);
    peer_rows_ = h_rows;
    main_homes_ = main_homes;
    if (!peer_open(s_.gpus, err)) return false;
    int peer_slots = peers_.empty() ? 0 : peer_placement().homes;
    if (mixed && peers_.size() == 1) {
        const uint64_t keep = (uint64_t) s_.peer_reserve_mib << 20;
        peer_slots = mixed_slots(peers_[0]->room(), keep, main_homes, 0, n_layers_);
        if (s_.diag_tier_peer >= 0) peer_slots = std::min(peer_slots, s_.diag_tier_peer);
    }

    // The prompt and image buffers first, so the free memory the tier reads already lacks them. The ring of file reads
    // comes only when experts may stay in the file.
    platform::HostMemory hm;
    auto available = [&] { return platform::host_available_memory(hm) ? hm.pinnable : 0; };
    const uint64_t ram_reserve = platform::ram_reserve();
    uint64_t tier_reserve = ram_reserve;   // and the file cache's floor once experts stay in the file
    // the image encoder's cuBLAS handle takes host memory when created, so it is taken before the reading
    if (s_.host.open && !s_.host.open(err)) return false;
    host_bytes_ = s_.host.bytes ? s_.host.bytes() : 0;
    uint64_t avail = available();
    // places per layer above the reserve, less the spare each layer keeps, in `bytes` of RAM.
    // For v8 per-expert layers:
    //  - if ALL n_expert_ experts fit compactly (exact sizes, no swap spare needed), report n_expert_;
    //  - otherwise, if GPU homes take the hottest `dev_homes` experts and the remaining cold experts fit
    //    compactly in RAM, report `n_expert_ - dev_homes` so
    //    plan_homes assigns zero file spill while keeping GPU homes pinned in place.
    const int dev_homes = std::min(n_expert_, main_homes + peer_slots);
    auto cold_ram_bytes = [&](int homed) -> uint64_t {
        uint64_t sum = 0;
        for (int l = 0; l < n_layers_; ++l) {
            if (has_per_expert(l)) {
                for (int r = homed; r < n_expert_; ++r) sum += blob_bytes_at(l, ranked(l, r));
            } else {
                sum += (uint64_t) std::max(0, n_expert_ - homed) * s_.layers[(size_t) l].blob_bytes;
            }
        }
        return sum;
    };
    const uint64_t cold_ram_total = (any_per_expert && dev_homes > 0) ? cold_ram_bytes(dev_homes) : 0;
    auto places_in = [&](uint64_t bytes) {
        const uint64_t room = core::ram_tier_room(bytes, tier_reserve, true);
        if (any_per_expert && room >= compact_ram_total) return (uint64_t) n_expert_;
        if (any_per_expert && dev_homes > 0 && room >= cold_ram_total)
            return (uint64_t) (n_expert_ - dev_homes);
        const uint64_t places = room / one_each_ram;
        return places > 0 ? places - 1 : 0;
    };
    const bool ram_given = s_.resident_budget > 0 || s_.diag_tier_ram >= 0;
    auto ram_in = [&] {
        int slots = (int) std::min<uint64_t>(places_in(avail), (uint64_t) n_expert_);
        if (s_.resident_budget > 0) {
            uint64_t b_slots = s_.resident_budget / one_each_ram;
            if (any_per_expert && s_.resident_budget >= compact_ram_total) b_slots = (uint64_t) n_expert_;
            else if (any_per_expert && dev_homes > 0 && s_.resident_budget >= cold_ram_total)
                b_slots = std::max(b_slots, (uint64_t) (n_expert_ - dev_homes));
            slots = std::min(slots, (int) std::min<uint64_t>(b_slots, (uint64_t) n_expert_));
        }
        if (s_.diag_tier_ram >= 0) slots = std::min(s_.diag_tier_ram, n_expert_);
        return slots;
    };
    int ram_slots = ram_in();
    // what the machine can give the tier whatever else runs: its RAM (or the container's) less the engine's own buffers.
    // The home-versus-copies choice reads this alone, so the cache state at start never moves it.
    const uint64_t machine = std::min(platform::total_physical_memory(), hm.cgroup_limit);
    const uint64_t total = machine - std::min(machine, hm.available - hm.pinnable);   // less what a pin cannot take
    // In --gpu-mode split each card's tier holds only n_layers_ of s_.profile_layers MoE layers, so one_each_ram is
    // that slice's size; share the machine's whole expert RAM room proportionally across the slices so split tiers do
    // not each claim the whole host RAM and falsely switch from VRAM homes to copies-only.
    const uint64_t whole_room = core::ram_tier_room(total > host_bytes_ ? total - host_bytes_ : 0, tier_reserve, true);
    const uint64_t slice_room = core::policy::split_ram_share(whole_room, n_layers_, s_.profile_layers);
    const uint64_t cap_places =
        (any_per_expert && slice_room >= compact_ram_total)
            ? (uint64_t) n_expert_ + 1 + (slice_room - compact_ram_total) / one_each_ram
            : slice_room / one_each_ram;
    // (a model that keeps its homes reads it as no room: plan_homes then homes all the card holds)
    const int ram_cap = ram_given ? -1 : s_.keep_homes ? 0 : (int) std::min<uint64_t>(cap_places > 0 ? cap_places - 1 : 0, 1u << 20);
    homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap, s_.keep_main_homes);
    reserve_ = reserve.beside_homes;
    modules_ = reserve.modules;
    const auto exclude_extra_homes = [&] {
        const int left = n_expert_ - homes_.main - homes_.peer - (int) ext_per_layer_;
        homes_.ram = std::min(ram_slots, left);
        homes_.file = left - homes_.ram;
    };
    if (s_.exclusive_main_cache) {
        if (homes_.main == 0) {
            err = s_.name + ": no room for main expert homes with --ds-no-expert-ram-mirrors";
            return false;
        }
        // Size both arenas before reading their weights, so the RAM tier skips both sets of homes.
        per_layer_ = homes_.main;
        if (!open_base(per_layer_, err) || !plan_ext(err)) return false;
        avail = available();
        ram_slots = ram_in();
        exclude_extra_homes();
    }
    if (mixed) {
        homes_.peer = std::min(peer_slots, n_expert_);
        homes_.main = std::min(main_homes, n_expert_ - homes_.peer);
        const int first_ram = homes_.main + homes_.peer + (int) ext_per_layer_;
        homes_.ram = n_expert_ - first_ram;
        homes_.file = 0;
        const auto plan_mixed_ram = [&](bool keep_file) {
            mixed_file_.assign((size_t) n_layers_ * n_expert_, 0);
            std::vector<std::vector<int>> base((size_t) n_layers_);
            uint64_t used = 0;
            int possible = homes_.ram;
            for (int l = 0; l < n_layers_; ++l) {
                uint64_t layer_bytes = 0;
                std::vector<uint64_t> sizes;
                for (int r = first_ram; r < n_expert_; ++r) {
                    const int e = ranked(l, r);
                    const auto bytes = expert_bytes(l, e);
                    layer_bytes += bytes;
                    if (!replacement(l, e)) base[(size_t) l].push_back(e);
                    if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) {
                        sizes.push_back(bytes);
                        layer_bytes += bytes;  // a RAM exchange place of each size in use
                    }
                }
                used += ram_padded(layer_bytes);
                possible = std::min(possible, (int) base[(size_t) l].size());
            }
            uint64_t budget = ram_tier_room(avail, ram_reserve, true);
            if (s_.resident_budget) budget = std::min(budget, s_.resident_budget);
            uint64_t per_layer_set = 0;
            for (const auto& l : s_.layers) per_layer_set += l.blob_bytes;
            int drop = used > budget ? (int) ((used - budget + per_layer_set - 1) / per_layer_set) + 1 : 0;
            if (s_.diag_tier_ram >= 0) drop = std::max(drop, homes_.ram - s_.diag_tier_ram);
            if (drop > possible) {
                err = s_.name + ": insufficient RAM for the replacement expert weights";
                return false;
            }
            if (keep_file) {
                for (int l = 0; l < n_layers_; ++l)
                    for (int i = 0; i < drop; ++i) {
                        const auto& ids = base[(size_t) l];
                        const int e = ids[ids.size() - 1 - i];
                        mixed_file_[(size_t) l * n_expert_ + e] = 1;
                    }
                homes_.ram -= drop;
            }
            homes_.file = drop;
            return true;
        };
        if (!plan_mixed_ram(false)) return false;
        if (homes_.file > 0 && s_.host.set_ring && !s_.host.set_ring(s_.ring_pieces, err)) return false;
        avail = available();
        if (!plan_mixed_ram(true)) return false;
    }
    if (!mixed && homes_.file > 0) {   // experts stay in the file: the ring of its reads takes RAM before the tier is sized
        if (s_.host.set_ring && !s_.host.set_ring(s_.ring_pieces, err)) return false;
        avail = available();
        // and they read through the OS file cache, which keeps its floor beside the reserve (the ring holds a prompt's
        // reads, so only the layers count)
        core::FileCache cache;
        for (const auto& e : s_.layers) cache.layer_bytes = std::max<uint64_t>(cache.layer_bytes, (uint64_t) n_expert_ * e.blob_bytes);
        if (!ram_given)
            tier_reserve = ram_reserve + core::pinned_cache_keep(
                core::file_cache_keep(avail, ram_reserve, true,
                                      (uint64_t) (homes_.ram + homes_.file + 1) * one_each_ram, cache),
                hm.available - hm.pinnable);
        ram_slots = ram_in();
        homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap, s_.keep_main_homes);
        if (s_.exclusive_main_cache) exclude_extra_homes();
    }
    const bool use_compact_est = any_per_expert && homes_.ram > 0 && homes_.file == 0;
    const uint64_t est_ram_bytes =
        use_compact_est ? ((homes_.main + homes_.peer) > 0 ? cold_ram_bytes(homes_.main + homes_.peer) : compact_ram_total)
                        : (uint64_t) (homes_.ram + 1) * one_each_ram;
    const uint64_t ram_floor = tier_reserve + (homes_.ram > 0 ? core::pin_tracking_bytes(est_ram_bytes) : 0);
    if (s_.direct_peer_results && peers_.size() == 1 && core::vmm::tcc_mode()) {
        const int helper = peers_[0]->device();
        int tcc = 0, access = 0;
        if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, helper) == cudaSuccess && tcc &&
            cudaDeviceCanAccessPeer(&access, helper, device_) == cudaSuccess && access) {
            cudaError_t enabled;
            {
                OnDevice on(helper);
                enabled = cudaDeviceEnablePeerAccess(device_, 0);
                if (enabled != cudaSuccess) cudaGetLastError();
            }
            if (enabled == cudaSuccess || enabled == cudaErrorPeerAccessAlreadyEnabled) {
                if (cudaMalloc((void**) &peer_decode_rows_, (size_t) kMaxK * s_.n_embd * sizeof(float)) == cudaSuccess)
                    basalt::log::info(s_.area.c_str(), "decode experts: direct peer results");
                else { peer_decode_rows_ = nullptr; cudaGetLastError(); }
            }
        }
    }

    // the base arena (homes, or copies a long prompt borrows) leaves its reserve free; plan_ext() sizes what fills it
    // beside a short prompt
    per_layer_ = homes_.main > 0 ? homes_.main : copies;
    if (homes_.main == 0 && per_layer_ < s_.top_k) {
        // A card cap below one token's pick count is not tight memory, it is a configuration that cannot run: with
        // nothing resident on the card, every picked expert lands in a card copy, so `top_k` copies per layer are the
        // floor whatever the machine has.
        if (cap_per_layer_ >= 0 && cap_per_layer_ < s_.top_k)
            err = s_.name + ": asks for " + std::to_string(cap_per_layer_) + " expert(s) per layer on the card, but a"
                  " token routes to " + std::to_string(s_.top_k) + " and each needs a card copy of its own, so the"
                  " floor is " + std::to_string(s_.top_k) + " (--expert-cache or --diag-tier-vram)";
        else
            err = s_.name + ": not enough device memory for the expert tier";
        return false;
    }
    if (!s_.exclusive_main_cache && !open_base(per_layer_, err)) return false;
    res_.assign((size_t) n_layers_ * n_expert_, -1);
    stamp_.assign((size_t) n_layers_ * n_expert_, 0);
    if (s_.victim_half_life > 0) looks_.assign((size_t) n_layers_ * n_expert_, 0);
    owner_.assign((size_t) slot_total(), -1);
    busy_.assign((size_t) slot_total(), 0);
    int lo_prio = 0, hi_prio = 0;
    cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    if (cudaEventCreateWithFlags(&fetch_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&gap_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&out_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithPriority(&fetch_stream_, cudaStreamNonBlocking, hi_prio) != cudaSuccess) {
        err = s_.name + ": cannot create the promotion stream";
        return false;
    }
    claim_cap_ = (int) kMaxPending;
    const size_t n_events = std::max(kEvents, (size_t) 2 * (size_t) std::max(s_.claims_per_row, 0) * kMaxWindow);
    for (size_t i = 0; i < n_events; ++i) {
        cudaEvent_t e, o;
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = s_.name + ": cannot create a promotion event";
            return false;
        }
        events_.push_back(e);
        if (cudaEventCreateWithFlags(&o, cudaEventDisableTiming) != cudaSuccess) {
            err = s_.name + ": cannot create a promotion event";
            return false;
        }
        out_events_.push_back(o);
        free_events_.push_back((int) i);
    }

    // the CPU side: the file view, the per-layer formats, the pool
    if (homes_.file > 0) {
        std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(s_.path, &err);
        if (!mf) return false;
        file_ = std::move(*mf);
        platform::ram_guard_reclaim_view(file_.data(), file_.size());
    }
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        // A layer with no expert blob (a model's dense lead layers, which the model itself never looks up) has no
        // expert to compute, so no format to build either: its types come from the pack as 0, and asking for a dot
        // product for those would stop a start that has nothing wrong with it.
        if (!el.blob_bytes) {
            fmt_.push_back({});
            continue;
        }
        kernels::cpu::NativeFmt f;
        if (!kernels::cpu::native_fmt(el.gu_type, el.d_type, s_.n_embd, s_.n_ff, f, err, el.clamp))
            return false;
        f.gate_softcap = el.gate_softcap;
        f.up_softcap = el.up_softcap;
        f.gelu = el.gelu;
        fmt_.push_back(f);
    }
    // v8: a layer whose experts have types of their own gets one format per expert; a uniform model keeps this empty.
    // Prefer per-expert specs passed on ExpertTierSpec::Layer (works in single-card and split mode), falling back to
    // the global expert_layout() singleton when a caller loaded it instead.
    if (any_per_expert) {
        const auto& lay = kernels::cpu::expert_layout();
        fmt_at_.assign((size_t) n_layers_ * (size_t) n_expert_, {});
        for (int l = 0; l < n_layers_; ++l) {
            if (!has_per_expert(l)) continue;
            const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
            const bool from_spec = el.has_per_expert();
            for (int e = 0; e < n_expert_; ++e) {
                const int gu = from_spec ? el.expert_gu_type[(size_t) e] : lay.gu_type(l, e);
                const int dt = from_spec ? el.expert_d_type[(size_t) e] : lay.d_type(l, e);
                const int up = from_spec ? (el.expert_up_type.empty() ? gu : el.expert_up_type[(size_t) e])
                                         : lay.up_type(l, e);
                kernels::cpu::NativeFmt f;
                if (!kernels::cpu::native_fmt(gu, dt, s_.n_embd, s_.n_ff, f, err, el.clamp, up)) return false;
                f.gate_softcap = el.gate_softcap;
                f.up_softcap = el.up_softcap;
                f.gelu = el.gelu;
                fmt_at_[(size_t) l * (size_t) n_expert_ + (size_t) e] = f;
            }
        }
    }
    act_stride_ = kernels::cpu::native_act_stride();   // the layout is loaded before the tier (an EXL3 layer's floats are wider)
    for (const kernels::cpu::NativeFmt& f : fmt_) act_stride_ = std::max(act_stride_, f.act_bytes);
    for (const kernels::cpu::NativeFmt& f : fmt_at_) act_stride_ = std::max(act_stride_, f.act_bytes);
    act_stride_ = (act_stride_ + 63) / 64 * 64;
    std::vector<int> act_types;
    if (!s_.replacements.empty()) {
        const auto add = [&](int type) {
            if (std::find(act_types.begin(), act_types.end(), type) == act_types.end()) act_types.push_back(type);
        };
        for (const auto& f : fmt_) add(f.gu_act);
        for (const auto& r : s_.replacements)
            if (r.cpu) add(r.cpu->gu_act);
    }
    act_ = (uint8_t*) platform::alloc_aligned(act_stride_ * kMaxRows * std::max<size_t>(act_types.size(), 1), 64);
    const kernels::cpu::PoolAffinity affinity = s_.pool_affinity_given ? s_.pool_affinity : kernels::cpu::PoolAffinity::All;
    if (s_.shared_pool)
        pool_ = s_.shared_pool;   // the second card's tier joins the first's pool: the workers run once for both cards
    else
        pool_ = std::make_shared<kernels::cpu::ExpertPool>(
            kernels::cpu::start_pool_workers(s_.pool_workers, s_.pool_affinity_given, affinity), affinity);

    if (!load_ram(reads, err)) return false;
    if (homes_.file > 0 && cover_ > 0) {
        if (!reads_.open(s_.path, s_.fd, err)) return false;
        uses_.assign((size_t) n_layers_ * n_expert_, 0);
    }
    if (s_.admit_uses > 0) uses_.assign((size_t) n_layers_ * n_expert_, 0);
    // what the start picked by itself, on the server's auto line; secondary split tiers joining a shared pool omit a
    // second stdout relay line (their own RAM/VRAM details still go to the engine log below)
    if (!s_.shared_pool) {
        uint64_t resident_bytes = 0;
        for (int l = 0; l < n_layers_; ++l)
            resident_bytes += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                                  ? ram_compact_span_[(size_t) l]
                                  : s_.layers[(size_t) l].blob_bytes * (uint64_t) cover_;
        std::printf("auto flags: resident %.1f GB, pool-workers %d\n",
                    (double) resident_bytes / 1e9, pool_->workers());   // the server keeps the words after the name
        std::fflush(stdout);
    }
    basalt::log::info("basalt generate", "RAM floor %.1f GiB of %.1f GiB free", (double) ram_floor / 1073741824.0,
                      (double) avail / 1073741824.0);
    for (size_t c = 0; c < peers_.size(); ++c) {   // one card: the single second card's line; several: each with its block of layers
        const int nl = blocks_.hi[c] - blocks_.lo[c];
        if (peers_.size() == 1)
            basalt::log::info(s_.area.c_str(), "peer GPU %d: %lld experts", peers_[c]->device(), (long long) nl * homes_.peer);
        else
            basalt::log::info(s_.area.c_str(), "peer GPU %d: %lld experts (layers %d-%d)", peers_[c]->device(),
                              (long long) nl * homes_.peer, blocks_.lo[c], blocks_.hi[c] - 1);
    }
    basalt::log::info(s_.area.c_str(), "expert homes of %d per layer: main card %d, second card %d, RAM %d, file %d; main card %s %lld",
                 n_expert_, homes_.main, homes_.peer, homes_.ram, homes_.file,
                 s_.exclusive_main_cache ? "loanable homes" : "copies", (long long) (per_layer_ + ext_per_layer_ - homes_.main));
    program::warn_spill(spill(), peers_.empty() ? ", or --gpu 0,1 --gpu-mode peer" : "");
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %.2f GiB, %lld of %d experts per layer (%.0f%%); CPU pool %d workers",
                 cache_.gib(), (long long) per_layer_, n_expert_, 100.0 * (double) per_layer_ / n_expert_, pool_->workers());
    bool uniform = true;
    for (int l = 0; l < n_layers_; ++l) uniform = uniform && base_n(l) == per_layer_;
    if (!uniform) {
        std::string by;
        for (int l = 0; l < n_layers_; ++l) by += (l ? " " : "") + std::to_string(base_n(l));
        basalt::log::info(s_.area.c_str(), "VRAM expert tier copies by layer (the model's weights): %s", by.c_str());
    }
    // the RAM the tier took emptied the file cache; with no expert read from the file, it takes the token embedding back
    if (homes_.file == 0 && s_.host.ram_only) s_.host.ram_only();
    return true;
}

// Second card `card` (1 = the first): its plain slots, then its prompt share's buffers, before the slots are sized.
bool ExpertTier::peer_card(size_t card, int device, std::string& err) {
    auto is_exl3_or_stq = [](int t) {
        return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
    };
    for (const ExpertTierSpec::Layer& el : s_.layers) {
        bool unsupported = is_exl3_or_stq(el.gu_type) || is_exl3_or_stq(el.d_type);
        if (!unsupported)
            for (int t : el.expert_gu_type)
                if (is_exl3_or_stq(t)) { unsupported = true; break; }
        if (!unsupported)
            for (int t : el.expert_d_type)
                if (is_exl3_or_stq(t)) { unsupported = true; break; }
        if (unsupported) {
            err = s_.name + ": peer experts: EXL3/STQ experts are not supported (use single GPU or --gpu-mode split)";
            return false;
        }
    }
    std::string pe;
    auto p = std::make_unique<core::PeerExperts>();
    bool ok = p->open_plain(device, n_layers_, n_expert_, s_.n_embd, s_.n_ff, peer_rows_, pe);
    if (ok) {
        peers_.push_back(std::move(p));
        ok = open_share(card - 1, pe);
    }
    if (!ok) err = s_.name + ": a second card cannot open: " + pe;
    return ok;
}

// Every card is open with its share's buffers, so its room is what its slots will get.
uint64_t ExpertTier::peer_room(size_t card) const { return peers_[card - 1]->room(); }

// The blocks of layers, one slot of each layer as one_each counts them (bigger late layers go to more cards).
model::PeerSpec ExpertTier::peer_spec() const {
    model::PeerSpec s;
    s.deal = model::PeerDeal::Blocks;
    for (int l = 0; l < n_layers_; ++l) s.unit.push_back((ram_stride(l) + 255) / 256 * 256);
    s.block_most = s_.diag_tier_peer >= 0 ? std::min(n_expert_, s_.diag_tier_peer) : n_expert_;
    s.reserve = (uint64_t) s_.peer_reserve_mib << 20;
    s.main_holds_all = main_homes_ >= n_expert_;
    return s;
}

// Each card's block, then each block's prompt-share prices.
bool ExpertTier::peer_place(const model::PeerPlacement& p, std::string&) {
    blocks_ = {};
    for (size_t c = 1; c < p.first.size(); ++c) {
        blocks_.lo.push_back(p.first[c]);
        blocks_.hi.push_back(p.end[c]);
        for (int l = p.first[c]; l < p.end[c]; ++l) layer_card_[(size_t) l] = (int) c - 1;
    }
    fill_share_rates();
    return true;
}

std::string ExpertTier::peer_main() const {
    char b[160];
    std::snprintf(b, sizeof b, "dense, KV, %lld of %d experts per layer (%.1f GiB)", (long long) per_layer_, n_expert_, cache_.gib());
    return b;
}

int ExpertTier::peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                          int tokens, double pre_route_cycles) const {
    if (rates_.empty()) return 0;
    const prefill::ShareRates& r = rates_[(size_t) layer];
    const double lead = r.sm_hz0 > 0 ? (double) tokens * pre_route_cycles / r.sm_hz0 : 0;
    return prefill::peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, (double) s_.layers[(size_t) layer].blob_bytes,
                              (double) (prefill::mmq::q8_bytes(2, s_.n_embd) - prefill::mmq::q8_bytes(1, s_.n_embd)),
                              4.0 * (double) s_.n_embd, lead);
}

// Second card `card`'s prompt share takes its buffers before the card's slots are sized, and the prices of its layers.
bool ExpertTier::open_share(size_t card, std::string& err) {
    // A model that states no prompt chunk has no prompt share: the peer holds and computes experts, and the model's own
    // prompt path reads them the way it reads the rest, so no staging goes on that card.
    if (!s_.share_max_tokens) return true;
    prefill::PeerShare::Dims d;
    d.n_embd = s_.n_embd;
    d.n_ff = s_.n_ff;
    d.group_bytes = (size_t) s_.share_stride * (size_t) d.launch_experts;
    d.act_bytes = prefill::mmq::q8_bytes(s_.share_max_tokens, s_.n_embd);
    d.max_tokens = s_.share_max_tokens;
    d.max_rows = (int64_t) s_.share_max_tokens * s_.top_k;
    d.n_expert = n_expert_;
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    // the share runs on the card that holds the block's homes: start_peer hands it device pointers into that card's slots
    const int dev = peers_[card]->device();
    auto share = std::make_unique<prefill::PeerShare>();
    if (!share->open(main_dev, dev, d, err)) return false;
    shares_.push_back(std::move(share));
    return true;
}

// Each layer's prompt-share prices, from the main card and the card that holds the layer (blocks_ is set).
void ExpertTier::fill_share_rates() {
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    const core::DeviceRates r0 = core::device_rates(main_dev);
    rates_.assign((size_t) n_layers_, {});
    for (size_t card = 0; card < blocks_.lo.size() && card < peers_.size(); ++card) {
        const core::DeviceRates r1 = core::device_rates(peers_[card]->device());
        for (int l = blocks_.lo[card]; l < blocks_.hi[card]; ++l) {
            rates_[(size_t) l] = prefill::share_rates(r0.link_bytes, r0.sm_hz, r1.link_bytes, r1.sm_hz, s_.n_embd, s_.n_ff);
        }
    }
}

program::ExpertSpill ExpertTier::spill() const {
    uint64_t one_each = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) one_each += e.blob_bytes;
    return {(int64_t) n_layers_ * homes_.file, (int64_t) n_layers_ * n_expert_, one_each * (uint64_t) homes_.file};
}

namespace {

// The second card's real path over the homes of the layer it holds most of, one token at a time: each share is armed
// as a layer arms it with its head, the card waits at its word, and the round trip runs from the plan to the rows.
class PeerPath final : public program::ProbePeerPath {
public:
    PeerPath(core::PeerExperts& peer, int top_k) : peer_(peer), k_(top_k) {}
    bool setup(const program::ProbeEnv& env, const kernels::cpu::NativeFmt& f, std::string& why) override {
        L_ = kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        for (int64_t e = 0; e < env.n_expert && (int) ids_.size() < 8; ++e)
            if (peer_.slot_ptr(0, e) != nullptr) ids_.push_back((int32_t) e);
        if (ids_.empty()) { why = "no_experts_on_peer"; return false; }
        if (!x_.alloc((size_t) f.n_embd * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped)) { why = "alloc_failed"; return false; }
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int64_t i = 0; i < f.n_embd; ++i) ((float*) x_.p)[i] = nd(rng);
        return true;
    }
    int max_entries() const override { return (int) ids_.size(); }
    int rings() const override { return 24; }
    int blocks() const override { return 0; }
    void fill(int n) override { n_ = n; }
    bool window(const kernels::cpu::NativeFmt&, const std::function<void(int)>& before, std::vector<double>& rt,
                std::string& err) override {
        int32_t ids[ExpertTier::kMaxK] = {}, kind[ExpertTier::kMaxK] = {};
        const int k = std::max(k_, n_);
        for (int i = 0; i < n_; ++i) { ids[i] = ids_[(size_t) i]; kind[i] = 2; }
        rt.clear();
        bool ok = true;
        for (int r = 0; r < rings() && ok; ++r) {
            before(r);
            ok = peer_.arm(L_, (const float*) x_.p, 1, k, core::policy::peer_groups(1), err);
            const auto ta = program::ProbeClock::now();
            while (ok && program::us_since(ta) < kHeadUs) {
            }
            const auto t0 = program::ProbeClock::now();
            ok = ok && peer_.raise(0, ids, kind, err) && peer_.finish(nullptr, err);
            rt.push_back(program::us_since(t0));
        }
        return ok;
    }

private:
    static constexpr double kHeadUs = 100;   // about a head's time: the arm's launches are on the card by then
    core::PeerExperts& peer_;
    program::HostBuf x_;
    int k_, n_ = 1;
    kernels::NativeExpertLayout L_;
    std::vector<int32_t> ids_;
};

}  // namespace

void ExpertTier::probe_env(program::ProbeEnv& env) {
    env.pool = pool_.get();
    env.ram_blob = [this](int64_t l, int64_t e) { return locate((int) l, (int) e).pinned; };
    env.fmt = fmt_;
    env.n_layers = n_layers_;
    env.n_expert = n_expert_;
    env.top_k = s_.top_k;
    if (!peers_.empty()) {   // the probe prices the first second card's path for every second card
        env.peer_device = peer_for(0)->device();
        env.peer_path = std::make_shared<PeerPath>(*peer_for(0), s_.top_k);
    }
}

bool ExpertTier::has_per_expert(int layer) const {
    if (s_.layers[(size_t) layer].has_per_expert()) return true;
    const auto& lay = kernels::cpu::expert_layout();
    return !lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer);
}

uint64_t ExpertTier::layer_bytes(int layer) const {
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    if (el.has_per_expert()) {
        uint64_t n = 0;
        for (uint64_t b : el.expert_bytes) n += b;
        return n;
    }
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer))
        return lay.layer_total_bytes(layer);
    return el.blob_bytes * (uint64_t) n_expert_;
}

uint64_t ExpertTier::blob_bytes_at(int layer, int e) const {
    if (const auto* r = replacement(layer, e)) return r->bytes;
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    if (el.has_per_expert()) return el.expert_bytes[(size_t) e];
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer))
        return lay.blob_size(layer, e);
    return el.blob_bytes;
}

uint64_t ExpertTier::blob_rel_off_at(int layer, int e) const {
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    if (el.has_per_expert()) return el.expert_offset[(size_t) e];
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(layer))
        return lay.expert_off[(size_t) layer][(size_t) e];
    return (uint64_t) e * el.blob_bytes;
}

uint64_t ExpertTier::blob_off_at(int layer, int e) const {
    return s_.range.offset + s_.layers[(size_t) layer].offset + blob_rel_off_at(layer, e);
}

uint8_t* ExpertTier::ram_ptr(int layer, int e) const {
    if (!ram_compact_.empty() && ram_compact_[(size_t) layer])
        return ram_[(size_t) layer] + (size_t) ram_compact_off_[(size_t) layer * n_expert_ + (size_t) e];
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    return ram_place(layer, r);
}

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    uint64_t max_blob = 0;
    for (const uint64_t bytes : ram_stride_) max_blob = std::max(max_blob, bytes);
    cover_ = homes_.ram;
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    spare_.assign((size_t) n_layers_, -1);
    last_miss_.assign((size_t) n_layers_ * n_expert_, 0);
    if (s_.main_promote_misses > 0) prev_miss_.assign(last_miss_.size(), 0);
    std::vector<int32_t> device_home;   // [layer * n_expert + e] the slot of a home on either card, or -1
    if (homes_.main > 0 || homes_.peer > 0) device_home.assign((size_t) n_layers_ * n_expert_, -1);
    if (!peers_.empty()) {   // peer_owner_ keeps the global slot l * homes_.peer + n; each card numbers its own from 0
        peer_owner_.assign((size_t) n_layers_ * homes_.peer, -1);
        for (size_t c = 0; c < peers_.size(); ++c) {
            std::vector<int64_t> sizes;
            for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
                if (s_.replacements.empty()) {
                    for (int slot = 0; slot < homes_.peer; ++slot) sizes.push_back((int64_t) ram_stride(l));
                    continue;
                }
                for (int r = 0; r < n_expert_; ++r)
                    if (core::policy::place_of_rank(homes_, homes_.main ? 0 : (int) base_n(l), r) ==
                        core::policy::Place::Peer)
                        sizes.push_back((int64_t) expert_bytes(l, ranked(l, r)));
            }
            if (!peers_[c]->open_slots(sizes, err)) return false;
            // scratch slots for the misses the card fetches over its own link, in what its homes leave above its reserve
            const uint64_t keep = (uint64_t) s_.peer_reserve_mib << 20, room = peers_[c]->room();
            const uint64_t slot = (max_blob + 255) / 256 * 256;
            const int n = room > keep ? (int) std::min<uint64_t>(core::policy::kPeerFetchSlots, (room - keep) / slot) : 0;
            std::string se;
            if (s_.replacements.empty() && n > 0 && !peers_[c]->open_scratch(n, max_blob, se))
                basalt::log::warn(s_.area.c_str(), "second card GPU %d fetches no misses over its link: %s",
                                  peers_[c]->device(), se.c_str());
        }
    }
    if (!s_.replacements.empty()) {
        ram_offsets_.resize((size_t) n_layers_);
        ram_spares_.resize((size_t) n_layers_);
    }
    const int first_extra = homes_.main + homes_.peer;
    const int first_ram = first_extra + (s_.exclusive_main_cache ? (int) ext_per_layer_ : 0);
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<int> held;
        int n_main = 0, n_peer = 0;
        for (int r = 0; r < n_expert_; ++r) {
            const int e = ranked(l, r);
            const size_t idx = (size_t) l * n_expert_ + e;
            if (r >= first_extra && r < first_ram) {
                const int32_t slot = (int32_t) (base_slots() + (int64_t) l * ext_per_layer_ + r - first_extra);
                res_[idx] = slot;
                owner_[(size_t) slot] = e;
                device_home[idx] = slot;
                continue;
            }
            switch (core::policy::place_of_rank(homes_, homes_.main > 0 ? 0 : (int) base_n(l), r)) {
                case core::policy::Place::Main: {
                    const int32_t slot = (int32_t) (base_lo_[(size_t) l] + n_main++);
                    res_[idx] = slot;
                    owner_[(size_t) slot] = e;
                    device_home[idx] = slot;
                    break;
                }
                case core::policy::Place::Peer: {
                    const int32_t slot = (int32_t) ((int64_t) l * homes_.peer + n_peer);   // global
                    const int32_t local = core::policy::local_slot(blocks_, homes_.peer, l, n_peer++);
                    peer_for(l)->admit(l, e, local);
                    peer_owner_[(size_t) slot] = e;
                    device_home[idx] = local;   // the load sink finds the card from the layer
                    break;
                }
                case core::policy::Place::Ram:
                case core::policy::Place::File:
                    if (mixed_file_.empty() ? r < first_ram + homes_.ram : !mixed_file_[idx])
                        held.push_back(e);
                    break;
            }
        }
        std::sort(held.begin(), held.end());
        for (size_t i = 0; i < held.size(); ++i) ram_idx_[(size_t) l * n_expert_ + held[i]] = (int32_t) i;
        if (!ram_offsets_.empty() && !held.empty()) {
            auto& off = ram_offsets_[(size_t) l];
            auto& spares = ram_spares_[(size_t) l];
            off.push_back(0);
            std::vector<uint64_t> sizes;
            for (int e : held) {
                const auto bytes = expert_bytes(l, e);
                off.push_back(off.back() + bytes);
                if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) sizes.push_back(bytes);
            }
            for (uint64_t bytes : sizes) {
                spares.push_back((int32_t) off.size() - 1);
                off.push_back(off.back() + bytes);
            }
        }
    }
    if (cover_ <= 0 && device_home.empty()) return true;
    ram_compact_.assign((size_t) n_layers_, 0);
    ram_compact_span_.assign((size_t) n_layers_, 0);
    ram_compact_off_.assign((size_t) n_layers_ * n_expert_, 0);
    if (cover_ > 0) {
        for (int l = 0; l < n_layers_; ++l) {
            // When all RAM-homed experts of a v8 layer stay pinned in RAM with zero file spill,
            // pack them contiguously at their exact sizes (0 spare needed, saving ~35-45% RAM).
            // With homes_.main > 0, spare_[l] = -1 keeps GPU homes pinned while ext_ copies remain dynamic LRU.
            if (ram_offsets_.empty() && has_per_expert(l) && homes_.file == 0) {
                ram_compact_[(size_t) l] = 1;
                spare_[(size_t) l] = -1;
                uint64_t off = 0;
                for (int e = 0; e < n_expert_; ++e) {
                    const size_t idx = (size_t) l * n_expert_ + (size_t) e;
                    if (ram_idx_[idx] >= 0) {
                        ram_compact_off_[idx] = off;
                        off += blob_bytes_at(l, e);
                    }
                }
                ram_compact_span_[(size_t) l] = off;
            } else {
                spare_[(size_t) l] = cover_;   // one more RAM place per layer takes the experts on the move
            }
        }
    }
    ram_t0_ = std::chrono::steady_clock::now();
    ram_queued_ = true;
    // the layout: one span per layer, each with its swap spare (or exact compact bytes when ram_compact_[l])
    ram_allocations_.resize((size_t) n_layers_);
    uint64_t mixed_ram = 0;
    for (const auto& off : ram_offsets_)
        if (!off.empty()) mixed_ram += ram_padded(off.back());
    if (mixed_ram) {
        platform::HostMemory hm;
        if (!platform::host_available_memory(hm) ||
            mixed_ram > ram_tier_room(hm.available, platform::ram_reserve(), true) ||
            (s_.resident_budget && mixed_ram > s_.resident_budget)) {
            err = s_.name + ": the mixed expert RAM tier needs " + std::to_string(mixed_ram >> 20) +
                  " MiB after GPU placement (available " + std::to_string(hm.available >> 20) + " MiB before reserve)";
            return false;
        }
    }
    uint64_t ram_total = mixed_ram;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0 || mixed_ram) continue;
        const uint64_t span = !ram_offsets_.empty() ? ram_offsets_[(size_t) l].back() :
                              ram_compact_[(size_t) l]
                                  ? ram_compact_span_[(size_t) l]
                                  : ram_stride(l) * (uint64_t) (cover_ + 1);
        ram_total += core::ram_padded(span);
    }
    const bool huge = !core::pin_reaches_cma(ram_total);   // (see pin_reaches_cma)
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        const uint64_t span = !ram_offsets_.empty() ? ram_offsets_[(size_t) l].back() :
                              ram_compact_[(size_t) l] ? ram_compact_span_[(size_t) l] : ram_stride(l) * (uint64_t) (cover_ + 1);
        if (!ram_allocations_[(size_t) l].allocate(span, true, huge)) {
            err = s_.name + ": cannot allocate the RAM expert tier";
            return false;
        }
        ram_[(size_t) l] = ram_allocations_[(size_t) l].data();
    }
    // every expert's blob: into its RAM place, and onto the card that is its home, in the start's pass (the file's
    // share is not read)
    const int experts_file = plan.file_fd(s_.fd);
    const int replacement_file = s_.replacements.empty() ? -1 : plan.file(s_.replacement_file.path);
    int main_device = 0;
    if (cudaGetDevice(&main_device) != cudaSuccess) main_device = 0;
    for (int l = 0; l < n_layers_; ++l) {
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * n_expert_ + (size_t) e;
            core::LoadItem it;
            it.file = experts_file;
            it.off = blob_off_at(l, e);
            it.bytes = blob_bytes_at(l, e);
            if (const auto* r = replacement(l, e)) {
                it.file = replacement_file;
                it.off = s_.replacement_file.offset + r->offset;
                it.bytes = r->bytes;
            }
            if (ram_idx_[idx] >= 0) {
                it.host = ram_ptr(l, e);
                plan.add(it);
                it.host = nullptr;
            }
            if (!device_home.empty() && device_home[idx] >= 0) {
                const int32_t home = device_home[idx];
                if (res_[idx] >= 0) {
                    it.dev = const_cast<uint8_t*>(slot_ptr(home));
                    it.device = main_device;
                } else {
                    it.dev = peer_for(l)->slot_ptr(home);
                    it.device = peer_for(l)->device();
                }
                plan.add(it);
            }
        }
    }
    return true;
}

bool ExpertTier::attach(std::string& err) {
    if (!land_ram(err)) return false;
    if (homes_.main == 0) seed_copies(0, /*base_shares=*/true);
    promoted_ = 0;
    if ((!s_.exclusive_main_cache && !plan_ext(err)) || !open_route(err)) return false;   // after the RAM tier is pinned: its registration takes VRAM too
    open_fetch_scratch();
    return true;
}

// Non-evicting flat byte-packed PCIe fetch scratch, allocated only from headroom left free AFTER base/ext VRAM slots
// are placed so it never evicts a permanent slot per layer. Before the first prompt loads prefill/cuBLAS modules,
// keeps free_floor_ + 192 MiB untouched; after reclaim() (modules already resident), keeps free_floor_ + 64 MiB.
// Double-buffered (2 banks + 2 events) when each bank can hold at least 4 max-size blobs; falls back to 1 bank (or off)
// rather than activating a tiny bank that would starve wide-window fetches.
void ExpertTier::open_fetch_scratch(bool after_reclaim) {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || fetch_scratch_ != nullptr) return;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return;
    const uint64_t headroom = after_reclaim ? (64ull << 20) : (192ull << 20);
    const uint64_t keep = free_floor_ + headroom;
    if (free_b <= keep) return;
    const uint64_t avail = free_b - keep;
    const uint64_t max_blob = fetch_scratch_max_blob_;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * max_blob) & ~uint64_t(255u);
    if (want_bank < max_blob) return;
    const uint64_t min_bank = std::min<uint64_t>(want_bank, uint64_t{4} * max_blob);
    int banks = 0;
    uint64_t bank_bytes = 0;
    if (avail >= 2 * want_bank) {
        banks = 2;
        bank_bytes = want_bank;
    } else if (s_.admit_uses == 0 && avail >= 2 * min_bank) {
        banks = 2;
        bank_bytes = (avail / 2) & ~uint64_t(255u);
    } else if (avail >= want_bank) {
        banks = 1;
        bank_bytes = want_bank;
    } else if (avail >= min_bank) {
        banks = 1;
        bank_bytes = avail & ~uint64_t(255u);
    } else {
        return;
    }
    const size_t total_alloc = (size_t) banks * (size_t) bank_bytes;
    bool ev_ok = true;
    for (int i = 0; i < banks; ++i)
        if (cudaEventCreateWithFlags(&fetch_done_ev_[i], cudaEventDisableTiming) != cudaSuccess) ev_ok = false;
    if (ev_ok && cudaMalloc(&fetch_scratch_, total_alloc) == cudaSuccess) {
        fetch_scratch_banks_ = banks;
        fetch_scratch_bank_bytes_ = bank_bytes;
        fetch_scratch_bank_ = 0;
        fetch_scratch_used_ = false;
        fetch_scratch_released_[0] = fetch_scratch_released_[1] = false;
    } else {
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (fetch_done_ev_[i]) {
                cudaEventDestroy(fetch_done_ev_[i]);
                fetch_done_ev_[i] = nullptr;
            }
        }
        fetch_scratch_ = nullptr;
        fetch_scratch_banks_ = 0;
        fetch_scratch_bank_bytes_ = 0;
    }
}

void ExpertTier::close_fetch_scratch() {
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (int i = 0; i < 2; ++i) {
        if (fetch_done_ev_[i]) {
            if (fetch_scratch_released_[i]) cudaEventSynchronize(fetch_done_ev_[i]);
            cudaEventDestroy(fetch_done_ev_[i]);
            fetch_done_ev_[i] = nullptr;
        }
        fetch_scratch_released_[i] = false;
    }
    if (fetch_scratch_) {
        cudaFree(fetch_scratch_);
        fetch_scratch_ = nullptr;
    }
    fetch_scratch_banks_ = 0;
    fetch_scratch_bank_bytes_ = 0;
    fetch_scratch_bank_ = 0;
    fetch_scratch_used_ = false;
}

bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e) != nullptr);
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) basalt::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) basalt::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (cudaMalloc((void**) &held_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    const size_t ne = (size_t) n_expert_;
    for (int l = 0; l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                const int32_t v = held(layer, e) ? 0 : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    cudaEventRecord(held_ev_, stream);
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    return t;
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        ram_pins_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
        if (host_pinned)
            basalt::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        int unpinned = 0;
        for (const core::RamPin& p : ram_pins_) unpinned += p.registered_bytes == 0;
        if (unpinned > 0)
            basalt::log::warn(s_.area.c_str(), "RAM expert tier: %d of %d layers not pinned, locked: %s", unpinned, n_layers_,
                              ram_pins_[(size_t) n_layers_ - 1].lock_note.c_str());
        // Pinned past what the driver backs, the runtime stops answering on every card, and returning the pages does not
        // bring it back: the start ends here rather than at the first request.
        std::vector<int> cards{-1};   // the main card is the current one
        for (const auto& p : peers_) cards.push_back(p->device());
        std::string dead;
        if (!core::devices_allocate(cards, dead)) {
            err = s_.name + ": the device cannot allocate after pinning the RAM tier (" + dead +
                  "); pin less with a smaller --resident-budget-gib";
            return false;
        }
    }
    // what the load left in the page cache goes
    platform::advise_dontneed(s_.fd, s_.range.offset, s_.range.size());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    uint64_t loaded_bytes = 0;
    for (int l = 0; l < n_layers_; ++l)
        loaded_bytes += !ram_offsets_.empty() && !ram_offsets_[(size_t) l].empty() ? ram_offsets_[(size_t) l].back() :
                        (!ram_compact_.empty() && ram_compact_[(size_t) l])
                            ? ram_compact_span_[(size_t) l]
                            : s_.layers[(size_t) l].blob_bytes * (uint64_t) cover_;
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) loaded_bytes / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

// The routing order from the profile file: per layer, the order its pairs come in.  A tier that owns a SLICE of the
// model's layers (ExpertTierSpec::profile_*, a gpu-mode split card) reads the full profile and keeps the ranking of
// its own layers - the same slice core::build_expert_rank applies in the CPU unit tests.
bool ExpertTier::load_rank(std::string& err) {
    const std::string& path = s_.expert_profile;
    if (path.empty()) return true;
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange{path, 0, bytes}, total_layers, n_expert_, pairs, slots, err)) return false;
    return core::build_expert_rank(pairs, total_layers, s_.profile_layer_lo, n_layers_, n_expert_, rank_, err);
}

uint64_t ExpertTier::slot_cap(int layer, int32_t slot) const {
    if (slot >= 0 && slot < (int32_t) base_cap_.size()) return base_cap_[(size_t) slot];
    return s_.layers[(size_t) layer].blob_bytes;
}

std::vector<int64_t> ExpertTier::base_counts_for(int64_t per_layer, bool allow_weighted) const {
    const bool weighted = allow_weighted && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_;
    return weighted ? core::policy::layer_slots(per_layer, s_.layer_weights, std::min<int64_t>(per_layer, s_.top_k), n_expert_)
                    : std::vector<int64_t>((size_t) n_layers_, per_layer);
}

void ExpertTier::plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    std::vector<uint64_t> szs;
    for (int e = 0; e < n_expert_; ++e) {
        const uint64_t b = (blob_bytes_at(layer, e) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(n_expert_, N);
    const int64_t K2 = std::min<int64_t>(n_expert_, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    // Walk largest-to-smallest capacity classes using cumulative upper tails (> szs[i - 1]) so Hall's condition holds
    // for both the top-N profile prefix and the top-100 density (with +1 slack, floor 2 on the largest class when
    // N < n_expert_ for domain shift).
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < n_expert_) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

bool ExpertTier::any_per_expert() const {
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l)) return true;
    return false;
}

int64_t ExpertTier::fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t kVmmHeadroom = 4ull << 20;
    const uint64_t room = free_b - (room_reserve + floor_b);
    const uint64_t avail_b = room > kVmmHeadroom ? room - kVmmHeadroom : 0;
    if (cap >= n_expert_ && tiered_base_bytes(n_expert_) <= avail_b) return n_expert_;
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - 1);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_base_bytes(mid) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ExpertTier::tiered_base_bytes(int64_t per_layer) const {
    const std::vector<int64_t> counts = base_counts_for(per_layer, /*allow_weighted=*/true);
    std::vector<SlotClass> cls;
    uint64_t total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        plan_layer_classes(l, counts[(size_t) l], cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

// The base arena's layout: per_layer slots in every layer, or, for copies with layer weights, the same total spread by them.
void ExpertTier::set_base(int64_t per_layer) {
    const std::vector<int64_t> n = base_counts_for(per_layer, homes_.main == 0);
    base_lo_.assign((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) base_lo_[(size_t) l + 1] = base_lo_[(size_t) l] + n[(size_t) l];
}

// Copies the most routed RAM tier experts the main card does not hold yet into `n` slots of each layer.
void ExpertTier::seed_copies(int64_t n_each, bool base_shares) {
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t n = base_shares ? base_n(l) : n_each;
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + (int64_t) l * ext_per_layer_;
        auto has_empty_for = [&](int e) {
            const uint64_t need = blob_bytes_at(l, e);
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
            for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s)
                if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
            return false;
        };
        for (int64_t r = 0, placed = 0; r < n_expert_ && placed < n; ++r) {
            const int e = ranked(l, (int) r);
            if (!pinned(l, e) || res_[(size_t) l * n_expert_ + e] >= 0) continue;
            if (!base_cap_.empty() && !has_empty_for(e)) continue;
            ++tick_;
            if (claim(l, e, blob_of(l, e), copy_stream_) < 0) {
                if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
                    basalt::log::error(s_.area.c_str(), "tier seed copy sync: %s", cudaGetErrorString(ce));
                land_all();
                ++tick_;
                if (claim(l, e, blob_of(l, e), copy_stream_) < 0) {
                    if (!base_cap_.empty()) continue;
                    return;
                }
            }
            ++placed;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier seed sync: %s", cudaGetErrorString(ce));
    land_all();
}

const uint8_t* ExpertTier::blob_of(int layer, int e) const {
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    if (r >= 0) return ram_ptr(layer, e);
    if (const auto* parked = parked_blob(layer, e)) return parked;
    if (replacement(layer, e) || !file_.data()) return nullptr;
    return file_.data() + blob_off_at(layer, e);
}

const uint8_t* ExpertTier::slot_ptr(int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot < nb) return cache_.device_slot(phys_.empty() ? slot : phys_[(size_t) slot]);
    return ext_.device_slot((int32_t) (slot - nb));
}

uint64_t ExpertTier::slot_capacity(int32_t slot) const {
    const bool base = slot < base_slots();
    const auto index = base ? (phys_.empty() ? slot : phys_[(size_t) slot]) : slot - base_slots();
    const ExpertCache& cache = base ? cache_ : ext_;
    return cache.bytes_of(index + 1) - cache.bytes_of(index);
}

void ExpertTier::apply(const Pending& p) {
    const size_t in = (size_t) p.layer * n_expert_ + p.expert;
    res_[in] = p.slot;
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
    if (p.out >= 0) {   // the home that left has its RAM place, and the one that came gives its own up
        ram_idx_[(size_t) p.layer * n_expert_ + p.out] = p.place;
        release_spare(p.layer, ram_idx_[in]);
        ram_idx_[in] = -1;
    }
}

void ExpertTier::apply(const PeerMove& m) {
    const size_t base = (size_t) m.layer * n_expert_;
    core::PeerExperts* p = peer_for(m.layer);   // m.slot is that card's local slot
    p->admit(m.layer, m.out, -1);
    p->admit(m.layer, m.in, m.slot);
    ram_idx_[base + m.out] = m.place;
    release_spare(m.layer, ram_idx_[base + m.in]);
    ram_idx_[base + m.in] = -1;
}

// A layer's copies were claimed after its last lookup and before anything else reads its places: they land together,
// in the order they were claimed, before its next lookup.
void ExpertTier::land(int layer) {
    issue(layer, 0);
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        if (p.layer != layer) {
            pending_[keep++] = p;
            continue;
        }
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.resize(keep);
    if (peer_moves_.empty()) return;
    std::string err;
    keep = 0;
    for (size_t i = 0; i < peer_moves_.size(); ++i) {
        const PeerMove m = peer_moves_[i];
        if (m.layer != layer) {
            peer_moves_[keep++] = m;
            continue;
        }
        peer_for(m.layer)->read_until(m.in_mark, err);
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    issue(-1, kAllPieces);
    for (const Pending& p : pending_) {
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land_all layer %d sync: %s", p.layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.clear();
    claims_ = 0;
    if (peer_moves_.empty()) return;
    std::string err;
    for (const auto& p : peers_) p->read_wait(err);
    for (const PeerMove& m : peer_moves_) apply(m);
    peer_moves_.clear();
}

void ExpertTier::settle() {
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    land_all();
    for (const auto& [name, st] : std::array<std::pair<const char*, cudaStream_t>, 3>{
             {{"copy", copy_stream_}, {"out", out_stream_}, {"fetch", fetch_stream_}}}) {
        if (const cudaError_t ce = cudaStreamSynchronize(st); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier settle %s sync: %s", name, cudaGetErrorString(ce));
    }
}

void ExpertTier::begin_token(int n_tokens) {
    if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
        for (uint16_t& u : uses_) u >>= 1;
    if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) n_tokens, (uint64_t) s_.victim_half_life))
        for (uint16_t& u : looks_) u >>= 1;
    token_ += (uint64_t) n_tokens;
    claims_ = 0;
    claim_cap_ = s_.claims_per_row > 0 ? s_.claims_per_row * std::max(n_tokens, 1) : (int) kMaxPending;
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() { std::fill(looks_.begin(), looks_.end(), (uint16_t) 0); }

bool ExpertTier::lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err) {
    land(layer);
    const uint64_t now = ++tick_;
    lk.k = k;
    if (reads_.is_open() && !read_misses(layer, ids, k, lk.reading, err)) return false;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = false;
        lk.main_admit[i] = false;
        lk.fetched[i] = false;
        lk.dropped[i] = e == -1 && route_tail_skip_ > 0;
        if (lk.dropped[i]) {
            lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
            continue;
        }
        if (e < 0 || e >= n_expert_) {
            err = s_.name + ": router returned a bad expert id";
            return false;
        }
        const size_t idx = (size_t) layer * n_expert_ + e;
        stamp_[idx] = now;
        map_.note(layer, e);
        if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        const int32_t s = res_[idx];
        lk.peer[i] = nullptr;
        if (s >= 0) {
            lk.dev[i] = slot_ptr(s);
            lk.host[i] = nullptr;
            ++hits_;
        } else if (!peers_.empty() && (lk.peer[i] = peer_for(layer)->slot_ptr(layer, e))) {
            lk.dev[i] = nullptr;
            lk.host[i] = nullptr;
            ++peer_hits_;
        } else {
            lk.dev[i] = nullptr;
            lk.host[i] = blob_of(layer, e);
            if (!lk.host[i]) {
                err = s_.name + ": no backing for routed expert " + std::to_string(e) + " in layer " + std::to_string(layer);
                return false;
            }
            lk.again[i] = s_.admit_uses > 0 ? core::policy::count_use(uses_[idx], s_.admit_uses)
                                            : core::policy::repeat_miss(last_miss_[idx], token_, core::policy::kPromoteWindow);
            ++((pinned(layer, e) || parked_blob(layer, e)) && !lk.reading[i] ? ram_hits_ : file_hits_);
            if (!prev_miss_.empty()) {
                lk.main_admit[i] = lk.again[i] && (s_.main_promote_misses == 2 ||
                    core::policy::repeat_miss(prev_miss_[idx], token_, 64));
                prev_miss_[idx] = last_miss_[idx];
            }
            last_miss_[idx] = token_ + 1;
            ++cpu_;
        }
    }
    return true;
}

std::vector<ExpertTier::CardSlots> ExpertTier::slots_by_card() const {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<CardSlots> out{{dev, slots(), (uint64_t) (cache_.mapped_bytes() + ext_.mapped_bytes())}};
    for (const auto& p : peers_)
        if (p) out.push_back({p->device(), p->cache().slots(), (uint64_t) p->cache().mapped_bytes()});
    return out;
}

uint64_t ExpertTier::ram_bytes() const {
    if (ram_.empty() || cover_ <= 0) return 0;
    uint64_t n = 0;
    for (int l = 0; l < n_layers_; ++l)
        n += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                 ? ram_compact_span_[(size_t) l]
                 : (uint64_t) (cover_ + 1) * s_.layers[(size_t) l].blob_bytes;
    return n;
}

int64_t ExpertTier::gpu_slots() const {
    int64_t n = slots();
    for (const auto& p : peers_)
        if (p) n += p->cache().slots();
    return n;
}

void ExpertTier::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    if (!map_.is_open()) map_.open(n_layers_, n_expert_);
    total = map_.total();
    homes.clear();
    for (const int32_t p : map_.pairs()) {
        const Source s = locate(p / n_expert_, p % n_expert_);
        homes.push_back((uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File));
    }
    map_.take(routed);
}

ExpertTier::Source ExpertTier::locate(int layer, int e) const {
    Source r;
    const int32_t s = res_[(size_t) layer * n_expert_ + e];
    if (s >= 0) {
        r.dev = slot_ptr(s);
        return r;
    }
    if (!peers_.empty()) r.peer = peer_for(layer)->slot_ptr(layer, e);
    if (!r.peer && (pinned(layer, e) || parked_blob(layer, e))) r.pinned = blob_of(layer, e);
    return r;
}

const uint8_t* ExpertTier::host_blob(int layer, int e) const {
    if (pinned(layer, e) || homes_.file > 0) return blob_of(layer, e);
    return nullptr;
}

bool ExpertTier::all_on_main() const {
    if (n_layers_ <= 0 || n_expert_ <= 0 || !pending_.empty() || !queue_.empty()) return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    if (slots() < (int64_t) total || res_.size() < total) return false;
    for (size_t i = 0; i < total; ++i)
        if (res_[i] < 0) return false;
    return true;
}

void ExpertTier::start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, nullptr, nullptr, nullptr, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    if (!s_.replacements.empty()) {
        Use use[kMaxK]{};
        for (int i = 0; i < lk.k; ++i) {
            use[i].nt = 1;
            use[i].row[0] = i;
        }
        start_cpu_window(layer, x, lk, use, rows, reading);
        return;
    }
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
        cpu_jobs_[n].blob = lk.host[i];
        cpu_jobs_[n].nt = 1;
        cpu_jobs_[n].nact[0] = act_;
        cpu_jobs_[n].out[0] = rows + (size_t) i * (size_t) s_.n_embd;
        ++n;
    }
    if (!n) {
        cpu_batch_active_ = false;
        return;
    }
    kernels::cpu::native_quant_act(f, x, act_);
    cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
}

void ExpertTier::start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading) {
    int start[kMaxK + 1], tok[kMaxK * kMaxWindow], row[kMaxK * kMaxWindow];
    int e = 0;
    for (int i = 0; i < lk.k; ++i) {
        start[i] = e;
        for (int j = 0; j < use[i].nt; ++j, ++e) {
            tok[e] = use[i].tok[j];
            row[e] = use[i].row[j];
        }
    }
    start[lk.k] = e;
    start_cpu_rows(layer, x, lk, start, tok, row, rows, reading);
}

void ExpertTier::start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                float* rows, bool reading) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, start, tok, row, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    const size_t n_embd = (size_t) s_.n_embd;
    if (!s_.replacements.empty()) {
        int types[kMaxK]{};
        bool quantized[kMaxK][kMaxRows]{};
        int n = 0, formats = 0;
        for (int i = 0; i < lk.k; ++i) {
            if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
            const auto* r = replacement(layer, lk.experts[i]);
            const auto& format = r ? *r->cpu : f;
            int q = 0;
            while (q < formats && types[q] != format.gu_act) ++q;
            if (q == formats) types[formats++] = format.gu_act;
            for (int j = start[i]; j < start[i+1]; ++j) {
                if ((j - start[i]) % kernels::cpu::MAXT == 0) {
                    if (n == kMaxJobs) break;
                    cpu_jobs_[n] = {};
                    cpu_jobs_[n].fmt = &format;
                    cpu_jobs_[n++].blob = lk.host[i];
                }
                auto& job = cpu_jobs_[n-1];
                const int t = tok[j];
                auto* act = act_ + ((size_t) q * kMaxRows + t) * act_stride_;
                if (!quantized[q][t]) {
                    kernels::cpu::native_quant_act(format, x + (size_t) t * n_embd, act);
                    quantized[q][t] = true;
                }
                job.nact[job.nt] = act;
                job.out[job.nt++] = rows + (size_t) row[j] * n_embd;
            }
        }
        cpu_batch_active_ = n > 0 && pool_->start_split_multi_native(f, cpu_jobs_, n);
        return;
    }
    bool quantized[kMaxRows] = {};
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if ((j - start[i]) % kernels::cpu::MAXT == 0) {   // a job takes MAXT rows: the expert's next rows start another
                if (n == kMaxJobs) break;
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                ++n;
            }
            kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
            const int t = tok[j];
            if (!quantized[t]) {
                kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                quantized[t] = true;
            }
            jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
            jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
            ++jb.nt;
        }
    }
    cpu_batch_active_ = n > 0 && pool_->start_split_multi_native(f, cpu_jobs_, n);
}

// v8: a layer whose experts have types of their own.  Experts that share the same activation format and kernel family
// (e.g. all PAIR1 bitrates on an STQ layer) run together in ONE asynchronous pool batch via per-job `ExpertJobMulti::fmt`,
// eliminating synchronous host waits between bitrates so CPU work fully overlaps GPU execution.
void ExpertTier::cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                   float* rows, bool reading) {
    const size_t n_embd = (size_t) s_.n_embd;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    bool done[kMaxK] = {};
    cpu_batch_active_ = false;
    auto is_exl3_fam = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    for (int i0 = 0; i0 < lk.k; ++i0) {
        if (done[i0] || lk.dev[i0] || lk.peer[i0] || lk.dropped[i0] || lk.reading[i0] != reading) continue;
        // Only if a layer genuinely mixes incompatible activation formats (e.g. GGUF + STQ) do we finish the previous batch.
        if (cpu_batch_active_) {
            cpu_batch_active_ = false;
            pool_->finish_split_multi_native();
        }
        const kernels::cpu::NativeFmt& f = fmt_at_[base + (size_t) lk.experts[i0]];
        const bool fam0 = is_exl3_fam(f.gu_type);
        bool quantized[kMaxRows] = {};
        int n = 0;
        for (int i = i0; i < lk.k; ++i) {
            if (done[i] || lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
            const kernels::cpu::NativeFmt& fi = fmt_at_[base + (size_t) lk.experts[i]];
            if (fi.gu_act != f.gu_act || is_exl3_fam(fi.gu_type) != fam0) continue;
            done[i] = true;
            if (start == nullptr) {
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                cpu_jobs_[n].fmt = &fi;
                cpu_jobs_[n].nt = 1;
                cpu_jobs_[n].nact[0] = act_;
                cpu_jobs_[n].out[0] = rows + (size_t) i * n_embd;
                ++n;
                continue;
            }
            for (int j = start[i]; j < start[i + 1]; ++j) {
                if ((j - start[i]) % kernels::cpu::MAXT == 0) {
                    if (n == kMaxJobs) break;
                    cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                    cpu_jobs_[n].blob = lk.host[i];
                    cpu_jobs_[n].fmt = &fi;
                    ++n;
                }
                kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
                const int t = tok[j];
                if (!quantized[t]) {
                    kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                    quantized[t] = true;
                }
                jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
                jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
                ++jb.nt;
            }
        }
        if (start == nullptr && n > 0) kernels::cpu::native_quant_act(f, x, act_);
        if (n > 0) cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
    }
}

void ExpertTier::finish_cpu() {
    if (cpu_batch_active_) {
        cpu_batch_active_ = false;
        pool_->finish_split_multi_native();
    }
    if (!fetch_active_.exchange(false, std::memory_order_acquire)) return;
    const cudaError_t q = fetch_main_ ? cudaEventQuery(fetch_ev_) : cudaSuccess;   // never a sync: the bus may still be copying
    const bool peer_busy = fetch_peer_ && fetch_peer_->fetch_busy();
    if (q == cudaSuccess || q == cudaErrorNotReady) {
        // the CPU share just joined: either PCIe link still busy says the bus share was too big, both idle says it was small
        const bool bus_busy = (q == cudaErrorNotReady) || peer_busy;
        const int reg = core::policy::bus_regime(window_tokens_.load(std::memory_order_relaxed));
        const float cur = bus_share_[reg].load(std::memory_order_relaxed);
        bus_share_[reg].store(core::policy::update_bus_share(cur, bus_busy), std::memory_order_relaxed);
    }
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const size_t base = (size_t) layer * n_expert_;
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool home = homes_.main > 0 && (s < base_slots() || s_.exclusive_main_cache);
            if (!s_.replacements.empty() && need_bytes > 0 &&
                (slot_capacity((int32_t) s) < need_bytes ||
                 (home && o >= 0 && expert_bytes(layer, o) != need_bytes)))
                continue;
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (!looks_.empty()) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
                if (!empty && st == tick_) continue;
                const uint16_t lk = empty ? 0 : looks_[base + o];
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                else if (st != best) take = st < best;
                else take = cap < best_cap;
                if (take) {
                    best = st;
                    best_looks = lk;
                    best_cap = cap;
                    best_empty = empty;
                    slot = (int32_t) s;
                }
                continue;
            }
            bool take = false;
            if (slot < 0) take = true;
            else if (empty != best_empty) take = empty;
            else if (empty) take = cap < best_cap;
            else if (st != best) take = st < best;
            else take = cap < best_cap;
            if (take) {
                best = st;
                best_cap = cap;
                best_empty = empty;
                slot = (int32_t) s;
            }
        }
    };
    const bool can_swap_home = homes_too && (!ram_spares_.empty() || spare_[(size_t) layer] >= 0);
    if (homes_.main == 0 || can_swap_home)
        scan(base_lo_[(size_t) layer], live_n(layer));
    if (ext_per_layer_ && (!s_.exclusive_main_cache || can_swap_home))
        scan(base_slots() + (int64_t) layer * ext_per_layer_, ext_per_layer_);
    if (slot < 0 && !looks_.empty()) best = tick_;
    return slot;
}

bool ExpertTier::move_to_peer(int layer, int e, const uint8_t* src) {
    if (homes_.peer == 0 || (ram_spares_.empty() && spare_[(size_t) layer] < 0)) return false;
    const size_t base = (size_t) layer * n_expert_;
    int32_t slot = -1;
    uint64_t oldest = ~0ull;
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s) {
        const uint64_t st = stamp_[base + peer_owner_[(size_t) s]];
        if (!s_.replacements.empty() && expert_bytes(layer, e) != expert_bytes(layer, peer_owner_[(size_t) s])) continue;
        if (st != tick_ && st < oldest) {   // not in use by this very lookup
            oldest = st;
            slot = (int32_t) s;
        }
    }
    uint64_t on_main = ~0ull;
    oldest_slot(layer, /*homes_too=*/true, on_main);
    // the second card computes an expert ~3.6x slower than the main card: a promotion goes there only when what it
    // replaces has gone unused well longer than the main card's oldest
    if (slot < 0 || oldest + core::policy::kPeerMoveAge >= on_main) return false;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = blob_bytes_at(layer, e);
    const uint64_t out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : ram_stride(layer);
    const int32_t place = take_spare(layer, out_bytes);
    if (place < 0) return false;
    const int32_t local = core::policy::local_slot(blocks_, homes_.peer, layer, (int) (slot - (int64_t) layer * homes_.peer));
    peer_moves_.push_back({layer, e, out_e, local, place, ram_place(layer, place), src, in_bytes, out_bytes});
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later) {
    if (claims_ >= claim_cap_ || free_events_.empty()) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int32_t slot = oldest_slot(layer, homes_too, best, bytes);
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    const int32_t o = owner_[(size_t) slot];
    const bool home = homes_.main > 0 && (slot < base_slots() || s_.exclusive_main_cache);
    if (home && s_.exclusive_main_cache && (o < 0 || !pinned(layer, e))) return -1;
    const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : ram_stride(layer);
    const int32_t place = home ? take_spare(layer, home_bytes) : -1;
    if (home && place < 0) return -1;
    if (o >= 0) res_[(size_t) layer * n_expert_ + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
        const uint64_t piece = whole ? len : core::policy::kPieceBytes;
        for (uint64_t off = 0; off < len; off += piece)
            cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
    };
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
    if (later) {
        Queued q{{layer, e, slot, ev, home ? o : -1, place}, dst, src,
                 home ? ram_place(layer, place) : nullptr, bytes, home_bytes};
        queue_.push_back(q);
        return slot;
    }
    if (home) pieces(ram_place(layer, place), dst, home_bytes, cudaMemcpyDeviceToHost);
    pieces(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place});
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = left && cudaEventRecord(gap_ev_, main) == cudaSuccess;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    const uint64_t P = core::policy::kPieceBytes;
    // the slot's bytes out first, then the incoming expert's in: the stream keeps the order
    const auto copy_start = [&] {
        return profile_peer_exchange_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    };
    const auto elapsed = [&](std::chrono::steady_clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    };
    const auto piece = [&](PeerMove& m) {
        const auto start = copy_start();
        if (m.out_off < m.out_bytes) {
            peer_for(m.layer)->slot_out(m.slot, m.to, m.out_off, std::min(P, m.out_bytes - m.out_off));
            if (profile_peer_exchange_) peer_read_ns_ += elapsed(start);
            m.out_off += P;
            return;
        }
        peer_for(m.layer)->slot_in(m.slot, m.from, m.in_off, std::min(P, m.in_bytes - m.in_off));
        m.in_off += P;
        if (profile_peer_exchange_) peer_write_ns_ += elapsed(start);
        if (m.in_off >= m.in_bytes) {
            m.in_mark = peer_for(m.layer)->mark_in();
            if (profile_peer_exchange_) ++peer_exchanges_;
        }
    };
    for (PeerMove& m : peer_moves_)
        if (m.layer == layer)
            while (m.in_off < m.in_bytes) piece(m);
    for (size_t i = 0; i < peer_moves_.size() && pieces > 0; ++i)
        for (PeerMove& m = peer_moves_[i]; m.in_off < m.in_bytes && pieces > 0; --pieces) piece(m);
}

void ExpertTier::issue(int layer, int pieces) {
    if (gap_marked_) {
        cudaStreamWaitEvent(copy_stream_, gap_ev_, 0);
        cudaStreamWaitEvent(out_stream_, gap_ev_, 0);
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (layer_card_[(size_t) m.layer] == (int) c) {
                    peers_[c]->copies_after(gap_ev_);
                    break;
                }
    }
    gap_marked_ = false;
    // the second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) issue_peer(layer, pieces == kAllPieces ? pieces : std::min(pieces, core::policy::kPeerGapPieces));
    if (queue_.empty()) return;
    const uint64_t P = core::policy::kPieceBytes;
    // A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most. The home's bytes go out on a stream of their own, so
    // the pieces in do not wait for them, nor they for the copies in.
    const auto out = [&](Queued& q) {   // the home q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.home_bytes) return;
        cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, q.home_bytes - q.home_off, cudaMemcpyDeviceToHost, out_stream_);
        cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_);   // out already; the pieces in overwrite it
        q.home_off = q.home_bytes;
        cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_);
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0);
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0) cudaMemsetAsync(q.dst, 0, 4, copy_stream_);   // the copy overwrites it
        cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_);
        q.off += len;
        if (q.off >= q.bytes) {
            cudaEventRecord(events_[(size_t) q.p.event], copy_stream_);
            pending_.push_back(q.p);
        }
        return n;
    };
    // the layer's own copies whole: its lookup is next
    for (Queued& q : queue_)
        if (q.p.layer == layer) drain(q, std::numeric_limits<int>::max());
    for (size_t i = 0; i < queue_.size() && pieces > 0; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    (void) cudaStreamQuery(out_stream_);   // submit the promotions' copies now, not at the next query
    (void) cudaStreamQuery(copy_stream_);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.p.layer == layer;
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.in_bytes);
    if (!main && !far) return;
    cudaStreamWaitEvent(copy_stream_, ev, 0);
    cudaStreamWaitEvent(out_stream_, ev, 0);
    if (far) peer_for(layer)->copies_after(ev);
    gap_marked_ = false;
    if (far) issue_peer(layer, 0);
    if (!main) return;
    issue(layer, 0);
}

void ExpertTier::pump(int layer, int pieces) {
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

int ExpertTier::fetch(int layer, Lookup& lk, const Use* use) { return fetch_impl(layer, lk, use, nullptr); }

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start) { return fetch_impl(layer, lk, nullptr, start); }

int ExpertTier::fetch_impl(int layer, Lookup& lk, const Use* use, const int* start) {
    fetch_active_.store(false, std::memory_order_relaxed);   // an early return leaves no stale fetch for finish_cpu to observe
    fetch_scratch_used_ = false;
    // with the RAM tier caching the file the bus stays with the reads and the promotions
    if (s_.diag_tier_frozen || reads_.is_open()) return 0;
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0;
    int np = 0, nf = 0;
    // Without scratch, only an expert that earned a permanent slot goes over the bus; with non-evicting fetch scratch,
    // every pinned RAM miss is eligible (hot ones claim a permanent slot, cold ones stage in scratch without thrashing LRU).
    const auto eligible = [&](int i) {
        return !lk.dropped[i] && pinned(layer, lk.experts[i]) && (use_scratch || s_.admit_uses == 0 || lk.again[i]);
    };
    for (int i = 0; i < lk.k; ++i)
        if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i]) ++(eligible(i) ? np : nf);
    // Learn the PCIe-bus vs. CPU split dynamically in both single-link (one/split) and dual-link (peer) modes so the
    // machine's real PCIe bandwidth(s) and CPU memory throughput stay balanced across narrow and wide windows.
    const int win_tok = window_tokens_.load(std::memory_order_relaxed);
    const int regime = core::policy::bus_regime(win_tok);
    // On admit_uses == 0 tiers, narrow/medium windows (T <= 3: conv/prose) warm permanent VRAM slots first and use
    // fetch_scratch only as overflow when claim() returns < 0; wide speculative bursts (T >= 4: struct) gate
    // permanent admission behind earns_slot() so burst misses stream through scratch without thrashing warm LRU.
    const bool protect_lru = s_.admit_uses > 0 || win_tok >= 4;
    int left = core::policy::adaptive_bus_count(np, nf, bus_share_[regime].load(std::memory_order_relaxed));
    if (s_.gpu_single_miss && np == 1 && nf == 0) left = 1;
    // A second card fetches a link-weighted share of the bus's misses over its own link into a scratch slot and computes
    // them there (half on symmetric links; proportionally less/more on asymmetric PCIe topologies). Their main card slots
    // are claimed all the same (when they earn one), filled behind the window's work as a promotion is.
    core::PeerExperts* pc = peer_for(layer);   // this layer's second card: it computes the experts it fetches
    const double link0 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link0 : 1.0;
    const double link1 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link1 : 1.0;
    int far = pc ? std::min(core::policy::adaptive_peer_bus_count(left, link0, link1), pc->scratch_free()) : 0;
    const auto earns_slot = [&](int i) -> bool {
        if (s_.admit_uses > 0 && !lk.again[i]) return false;
        if (s_.admit_margin > 0 && !looks_.empty()) {
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/false, best, need);
            if (vs < 0 || best == tick_) return false;
            const int32_t vo = owner_[(size_t) vs];
            const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
            // Only protect warm slots (lv > 0): untouched slots after prompt/clear_looks() must warm immediately.
            if (lv > 0 && (int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return false;
        }
        return true;
    };
    // Pick eligible RAM misses to fetch over PCIe. Prioritize experts shared by more tokens (one PCIe transfer serves
    // all of them on the GPU), then misses that earn a permanent VRAM slot; on mixed-rate v8 layers where CPU compute
    // time is nearly bitrate-independent while PCIe transfer scales linearly with blob size, prefer sending smaller
    // cold scratch misses over PCIe and leaving larger cold blobs for the CPU.
    int order[kMaxK];
    int n_ord = 0;
    bool ord_earns[kMaxK] = {};
    uint64_t ord_bytes[kMaxK] = {};
    const bool per_exp = has_per_expert(layer);
    for (int i = lk.k - 1; i >= 0; --i) {
        if (lk.dev[i] || lk.peer[i] || !eligible(i)) continue;   // pinned sources only
        order[n_ord++] = i;
        if (per_exp) {
            ord_earns[i] = use_scratch && protect_lru && earns_slot(i);
            ord_bytes[i] = blob_bytes_at(layer, lk.experts[i]);
        }
    }
    if (n_ord > 1) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start ? start[a + 1] - start[a] : 1;
            const int nb = use ? use[b].nt : start ? start[b + 1] - start[b] : 1;
            if (na != nb) return na > nb;
            if (per_exp) {
                if (ord_earns[a] != ord_earns[b]) return ord_earns[a];
                if (ord_bytes[a] != ord_bytes[b]) return ord_bytes[a] < ord_bytes[b];
            }
            return lk.again[a] && !lk.again[b];
        });
    }
    int started = 0;
    int far_started = 0;
    const int bank = fetch_scratch_bank_;
    uint64_t scratch_off = 0;
    bool waited_scratch = false;
    for (int idx = 0; idx < n_ord && left > 0; ++idx) {
        const int i = order[idx];
        --left;
        const uint64_t e_bytes = blob_bytes_at(layer, lk.experts[i]);
        const bool admit = !use_scratch || !protect_lru || earns_slot(i);
        if (far > 0) {
            if (admit) {
                const int32_t slot = claim(layer, lk.experts[i], lk.host[i], copy_stream_, false, false, /*later=*/true);
                if (slot < 0 && !use_scratch) continue;
            }
            lk.peer[i] = pc->fetch(lk.experts[i], lk.host[i], e_bytes);
            if (!lk.peer[i]) continue;
            --far;
            ++far_started;
        } else {
            int32_t slot = -1;
            if (admit) slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, /*whole=*/true);
            if (slot >= 0) {
                lk.dev[i] = slot_ptr(slot);
                lk.host[i] = nullptr;
                ++started;
            } else if (use_scratch) {
                const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
                if (scratch_off + aligned > fetch_scratch_bank_bytes_) continue;
                if (!waited_scratch && fetch_scratch_released_[bank]) {
                    cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
                    fetch_scratch_released_[bank] = false;
                    waited_scratch = true;
                }
                uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
                cudaMemcpyAsync(dst, lk.host[i], e_bytes, cudaMemcpyHostToDevice, fetch_stream_);
                scratch_off += aligned;
                lk.dev[i] = dst;
                lk.host[i] = nullptr;
                ++started;
            } else {
                continue;
            }
        }
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
    }
    fetch_scratch_used_ = scratch_off > 0;
    if (started) {
        cudaEventRecord(fetch_ev_, fetch_stream_);
        (void) cudaStreamQuery(fetch_stream_);   // submit the copies now: the driver can hold queued work until a query
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);   // keep background promotions behind this layer's critical-path fetch
    }
    if (started > 0 || far_started > 0) {
        fetch_main_ = started > 0;
        fetch_peer_ = far_started > 0 ? pc : nullptr;
        fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
    }
    return started;
}

void ExpertTier::await_fetch(cudaStream_t main) { cudaStreamWaitEvent(main, fetch_ev_, 0); }

void ExpertTier::release_fetch(cudaStream_t main) {
    if (!fetch_scratch_used_ || fetch_scratch_banks_ <= 0) return;
    const int bank = fetch_scratch_bank_;
    fetch_scratch_used_ = false;
    if (fetch_done_ev_[bank])
        fetch_scratch_released_[bank] = cudaEventRecord(fetch_done_ev_[bank], main) == cudaSuccess;
    if (fetch_scratch_banks_ > 1) fetch_scratch_bank_ ^= 1;
}

void ExpertTier::promote(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i])) continue;   // pinned sources only
        // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
        if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[(size_t) layer * n_expert_ + lk.experts[i]]) : !lk.again[i]) continue;
        if (s_.admit_margin > 0 && !looks_.empty()) {   // only an expert looked up enough more than its victim
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
            if (vs < 0 || best == tick_) {
                // Keep peer promotions reachable when the main card has no evictable slot; without peers nothing can claim.
                if (peers_.empty()) continue;
            } else {
                const int32_t vo = owner_[(size_t) vs];
                const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
                if ((int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) continue;
            }
        }
        if (!move_to_peer(layer, lk.experts[i], lk.host[i]) &&
            (prev_miss_.empty() || lk.main_admit[i]))
            claim(layer, lk.experts[i], lk.host[i], copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
    }
}

void ExpertTier::recall(int layer, int64_t lo, int64_t n) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    std::vector<int32_t>& r = recall_[(size_t) layer];
    for (int64_t s = lo; s < lo + n; ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0 && std::find(r.begin(), r.end(), o) == r.end()) r.push_back(o);
    }
    const size_t base = (size_t) layer * n_expert_;
    std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
}

bool ExpertTier::recalled() const {
    for (const auto& r : recall_)
        if (!r.empty()) return true;
    return false;
}

void ExpertTier::restore(bool ranked_too) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    cudaDeviceSynchronize();   // a slot arena opened or mapped again is zeroed off the copy stream: the copies go after it
    const int64_t nb = base_slots(), promoted = promoted_;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + (int64_t) l * ext_per_layer_;
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s) empty += owner_[(size_t) s] < 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            ++tick_;
            if (claim(l, e, blob_of(l, e), copy_stream_) < 0) {
                if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
                    basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
                land_all();
                ++tick_;
                if (claim(l, e, blob_of(l, e), copy_stream_) < 0) return false;
            }
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (base_cap_.empty()) {
            size_t used = 0;
            for (; used < r.size() && empty > 0; ++used)
                if (!place(r[used])) break;
            r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
                if (!place(ranked(l, k))) break;
        } else {
            // With multi-class VRAM slots, a larger expert may find no empty fitting slot while smaller empty slots remain:
            // never let restore() evict an already-resident expert — only place when an empty fitting slot exists.
            const auto has_empty_for = [&](int e) {
                const uint64_t need = blob_bytes_at(l, e);
                for (int64_t s = lo; s < lo + live_n(l); ++s)
                    if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
                for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s)
                    if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
                return false;
            };
            std::vector<int32_t> keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || held(e)) continue;
                if (empty <= 0 || !has_empty_for(e) || !place(e)) keep_rem.push_back(e);
            }
            r = std::move(keep_rem);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k) {
                const int e = ranked(l, k);
                if (pinned(l, e) && !held(e) && has_empty_for(e)) (void) place(e);
            }
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    land_all();
    promoted_ = promoted;
}

bool ExpertTier::borrow_peer_workspace(uint64_t bytes, void*& storage, uint64_t& capacity, std::string& err) {
    storage = nullptr;
    capacity = 0;
    auto* helper = peer();
    if (!helper || !bytes || bytes > (uint64_t) helper->cache().bytes() || peer_workspace_backup_.data()) {
        err = s_.name + ": the helper expert arena cannot lend the image workspace";
        return false;
    }
    settle();
    platform::HostMemory hm;
    if (!platform::host_available_memory(hm) ||
        ram_padded(bytes) > ram_tier_room(hm.available, platform::ram_reserve(), true) ||
        !peer_workspace_backup_.allocate(bytes, /*pin=*/false)) {
        err = s_.name + ": insufficient RAM to back up the helper's expert weights";
        return false;
    }
    OnDevice on(helper->device());
    auto* base = helper->slot_ptr(0);
    if (const auto status = cudaMemcpy(peer_workspace_backup_.data(), base, bytes, cudaMemcpyDeviceToHost);
        status != cudaSuccess) {
        peer_workspace_backup_.reset();
        err = cudaGetErrorString(status);
        return false;
    }
    storage = base;
    capacity = bytes;
    return true;
}

bool ExpertTier::return_peer_workspace(std::string& err) {
    if (!peer_workspace_backup_.data()) return true;
    auto* helper = peer();
    OnDevice on(helper->device());
    if (const auto status = cudaMemcpy(helper->slot_ptr(0), peer_workspace_backup_.data(),
                                      peer_workspace_backup_.bytes(), cudaMemcpyHostToDevice);
        status != cudaSuccess) {
        err = cudaGetErrorString(status);
        return false;
    }
    peer_workspace_backup_.reset();
    return true;
}

bool ExpertTier::park_main_cache(std::string& err) {
    const auto start = Clock::now();
    const int64_t nb = base_slots();
    std::vector<int32_t> owners(owner_.begin() + nb, owner_.end());
    uint64_t bytes = 0;
    for (size_t i = 0; i < owners.size(); ++i)
        if (owners[i] >= 0) bytes += (expert_bytes((int) (i / ext_per_layer_), owners[i]) + 255) & ~uint64_t{255};
    platform::HostMemory hm;
    if (!platform::host_available_memory(hm) ||
        ram_padded(bytes) > ram_tier_room(hm.available, platform::ram_reserve(), true)) {
        err = "not enough RAM above the reserve to hold the loaned main-GPU experts";
        return false;
    }
    if (const auto status = cudaDeviceSynchronize(); status != cudaSuccess) {
        err = cudaGetErrorString(status);
        return false;
    }
    const auto allocate_at = Clock::now();
    if (!parked_main_cache_.allocate(bytes)) {
        err = "could not allocate RAM for the loaned main-GPU experts";
        return false;
    }
    const auto pin_at = Clock::now();
    parked_main_pin_ = core::pin_ram(parked_main_cache_, {}, false);
    std::vector<uint8_t*> blobs(ram_idx_.size(), nullptr);
    uint64_t offset = 0;
    cudaError_t status = cudaSuccess;
    const auto copy_at = Clock::now();
    for (size_t i = 0; i < owners.size() && status == cudaSuccess; ++i) {
        const int expert = owners[i], layer = (int) (i / ext_per_layer_);
        if (expert < 0) continue;
        const uint64_t size = expert_bytes(layer, expert);
        auto* dst = parked_main_cache_.data() + offset;
        status = cudaMemcpyAsync(dst, slot_ptr((int32_t) (nb + i)), size, cudaMemcpyDeviceToHost, copy_stream_);
        blobs[(size_t) layer * n_expert_ + expert] = dst;
        offset += (size + 255) & ~uint64_t{255};
    }
    const auto sync = cudaStreamSynchronize(copy_stream_);
    const auto copied_at = Clock::now();
    if (status != cudaSuccess || sync != cudaSuccess) {
        err = cudaGetErrorString(status != cudaSuccess ? status : sync);
        core::unpin_ram(parked_main_cache_.data(), parked_main_pin_);
        parked_main_pin_ = {};
        parked_main_cache_.reset();
        return false;
    }
    parked_owners_ = std::move(owners);
    parked_blobs_ = std::move(blobs);
    basalt::log::info(s_.area.c_str(), "loanable main expert weights copied from VRAM to %.2f GiB temporary RAM: "
                      "prepare %.1f ms, allocate %.1f ms, register %.1f ms, D2H %.1f ms, total %.1f ms (%.2f GiB CUDA-registered)",
                      (double) bytes / 1073741824.0, elapsed_ms(start, allocate_at), elapsed_ms(allocate_at, pin_at),
                      elapsed_ms(pin_at, copy_at), elapsed_ms(copy_at, copied_at), elapsed_ms(start, copied_at),
                      (double) parked_main_pin_.registered_bytes / 1073741824.0);
    return true;
}

bool ExpertTier::return_main_cache(double arena_ms, std::string& err) {
    const auto start = Clock::now();
    auto copy_at = start;
    const auto copy = [&]() {
        // The arena initialization and any reads of the temporary RAM finish before it can be freed.
        if (const auto ce = cudaDeviceSynchronize(); ce != cudaSuccess) return ce;
        for (const auto& peer : peers_) {
            const OnDevice on(peer->device());
            if (const auto ce = cudaDeviceSynchronize(); ce != cudaSuccess) return ce;
        }
        copy_at = Clock::now();
        for (size_t i = 0; i < parked_owners_.size(); ++i) {
            const int expert = parked_owners_[i], layer = (int) (i / ext_per_layer_);
            if (expert < 0) continue;
            const auto ce = cudaMemcpyAsync(ext_.device_slot((int32_t) i), parked_blob(layer, expert),
                                            expert_bytes(layer, expert), cudaMemcpyHostToDevice, copy_stream_);
            if (ce != cudaSuccess) return ce;
        }
        return cudaSuccess;
    };
    const auto status = copy();
    const auto sync = cudaStreamSynchronize(copy_stream_);
    const auto copied_at = Clock::now();
    if (status != cudaSuccess || sync != cudaSuccess) {
        err = cudaGetErrorString(status != cudaSuccess ? status : sync);
        return false;
    }
    const int64_t nb = base_slots();
    for (size_t i = 0; i < parked_owners_.size(); ++i) {
        const int expert = parked_owners_[i], layer = (int) (i / ext_per_layer_);
        if (expert < 0) continue;
        const int32_t slot = (int32_t) (nb + i);
        owner_[(size_t) slot] = expert;
        res_[(size_t) layer * n_expert_ + expert] = slot;
    }
    const auto unpin_at = Clock::now();
    core::unpin_ram(parked_main_cache_.data(), parked_main_pin_);
    parked_main_pin_ = {};
    parked_main_cache_.reset();
    parked_owners_.clear();
    parked_blobs_.clear();
    const auto finish = Clock::now();
    basalt::log::info(s_.area.c_str(), "loanable main expert weights returned to VRAM, temporary RAM released: "
                      "arena %.1f ms, prepare %.1f ms, H2D %.1f ms, release %.1f ms, total %.1f ms",
                      arena_ms, elapsed_ms(start, copy_at), elapsed_ms(copy_at, copied_at), elapsed_ms(unpin_at, finish),
                      arena_ms + elapsed_ms(start, finish));
    return true;
}

bool ExpertTier::shrink() {
    if (ext_per_layer_ == 0) return true;
    settle();
    if (s_.exclusive_main_cache) {
        std::string err;
        if (!park_main_cache(err)) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its extra slots: %s", err.c_str());
            return false;
        }
    }
    const int64_t nb = base_slots();
    if (!s_.exclusive_main_cache)
        for (int l = 0; l < n_layers_; ++l) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
    for (int64_t s = nb; s < (int64_t) owner_.size(); ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0) res_[(size_t) ((s - nb) / ext_per_layer_) * n_expert_ + o] = -1;
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ext_.close();
    ext_per_layer_ = 0;
    return true;
}

void ExpertTier::lend_all() {
    if (!shrink()) return;
    if (lent_per_layer_ > 0 || !cache_.valid() || homes_.main > 0) return;
    settle();
    for (int l = 0; l < n_layers_; ++l) recall(l, base_lo_[(size_t) l], live_n(l));
    std::fill(res_.begin(), res_.end(), -1);
    owner_.clear();
    busy_.clear();
    lent_per_layer_ = per_layer_;
    planned_per_layer_ = std::max(planned_per_layer_, per_layer_);
    per_layer_ = 0;
    set_base(0);
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    cache_.close();
    close_fetch_scratch();
}

bool ExpertTier::reopen_base(int64_t n, std::string& err) {
    std::string e;
    if (!open_base(n, e)) {
        set_base(0);
        phys_.clear();
        live_.clear();
        base_cap_.clear();
        err = s_.name + ": the VRAM expert tier cannot take back its " + std::to_string(n) + " slots per layer: " + e;
        return false;
    }
    per_layer_ = n;
    lent_per_layer_ = 0;
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    return true;
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    std::vector<int32_t> order((size_t) nb);   // [place in the arena] its slot
    std::vector<int> layer_of((size_t) nb);
    std::vector<int64_t> k_of((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t k = 0; k < base_n(l); ++k) {
            layer_of[(size_t) (base_lo_[(size_t) l] + k)] = l;
            k_of[(size_t) (base_lo_[(size_t) l] + k)] = k;
        }
    for (int64_t i = 0; i < nb; ++i) order[(size_t) i] = (int32_t) i;
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    bool any_tiered = false;
    if (homes_.main == 0 && nb > 0) {
        std::vector<uint64_t> caps((size_t) nb, 0);
        std::vector<SlotClass> cls;
        struct SlotTag {
            uint64_t cap;
            int64_t j;
            int64_t m;
        };
        std::vector<SlotTag> tags;
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t N = base_n(l);
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_layer_classes(l, N, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            // Interleave all capacity classes at rational positions j / m (largest cap first on ties, so slot 0 is
            // always max capacity) to preserve every class's ratio proportionally under VMM tail shrinking.
            tags.clear();
            tags.reserve((size_t) N);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (int64_t k = 0; k < N; ++k) caps[(size_t) (base_lo_[(size_t) l] + k)] = tags[(size_t) k].cap;
        }
        if (any_tiered) base_cap_ = std::move(caps);
    }
    const bool slabs = core::vmm::tcc_mode() && !core::vmm::supported() && homes_.main == 0 && nb > 0;
    const bool seg = (s_.lend_segment > 0 && homes_.main == 0 && nb > 0 && core::vmm::supported()) || slabs;
    cache_.set_malloc_slabs(slabs);
    if (seg) {
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int la = layer_of[(size_t) a], lb = layer_of[(size_t) b];
            const int64_t x = (2 * k_of[(size_t) a] + 1) * base_n(lb), y = (2 * k_of[(size_t) b] + 1) * base_n(la);
            return x != y ? x < y : la < lb;
        });
        phys_.resize((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) phys_[(size_t) order[(size_t) i]] = (int32_t) i;
    }
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) nb);
    for (int32_t slot : order) {
        const int l = layer_of[(size_t) slot];
        const auto bytes = homes_.main > 0 && !s_.replacements.empty()
            ? expert_bytes(l, ranked(l, (int) k_of[(size_t) slot])) : (any_tiered ? base_cap_[(size_t) slot] : ram_stride(l));
        slot_bytes.push_back((int64_t) bytes);
    }
    cache_.set_segment_bytes(seg ? (int64_t) (s_.lend_segment ? s_.lend_segment : (256ull << 20)) : 0);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
void ExpertTier::count_live() {
    live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = cache_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < mapped) ++k;
        live_[(size_t) l] = k;
    }
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], kept = std::min(keep[(size_t) l], live_n(l));
        // the layer's slots holding an expert, base then beside, the most recently used first
        held.clear();
        for (int64_t s = lo; s < lo + live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        if (base_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            std::fill(hot.begin(), hot.end(), 0);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            // the hot ones outside the kept slots move into kept slots that hold none of them
            int64_t d = lo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= lo && src < lo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) d] >= 0) res_[base + owner_[(size_t) d]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr((int32_t) d)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) d] = e;
                res_[base + e] = (int32_t) d;
                owner_[(size_t) src] = -1;
                ++d;
            }
        } else if (kept > 0) {
            // Multi-class capacity-safe keep:
            // Step 1: pick the hottest feasible subset matching [lo, lo + kept)'s capacity multiset (tightest fit).
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = lo; s < lo + kept; ++s) {
                const uint64_t c = slot_cap(l, (int32_t) s);
                auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
                if (it != kcap.end() && *it == c) {
                    ++avail[(size_t) (it - kcap.begin())];
                } else {
                    const size_t pos = (size_t) (it - kcap.begin());
                    kcap.insert(it, c);
                    avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
                }
            }
            std::fill(hot.begin(), hot.end(), 0);
            std::vector<int32_t> outside_hot;
            for (int32_t src : held) {
                const int e = owner_[(size_t) src];
                const uint64_t sz = blob_bytes_at(l, e);
                size_t pick = kcap.size();
                for (size_t c = 0; c < kcap.size(); ++c) {
                    if (kcap[c] >= sz && avail[c] > 0) {
                        pick = c;
                        break;
                    }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < lo || src >= lo + kept) outside_hot.push_back(src);
            }
            // Step 2: place outside hot experts (largest first) via tightest free kept slot or exact BFS augmenting
            // chain executed backwards on copy_stream_ (guaranteed feasible by Berge's Lemma).
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            auto move_slot = [&](int32_t src, int32_t dst) {
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) dst] >= 0) res_[base + owner_[(size_t) dst]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) dst] = e;
                res_[base + e] = dst;
                owner_[(size_t) src] = -1;
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(lo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (lo + i));
                    if (c >= sz && c < direct_cap) {
                        direct = i;
                        direct_cap = c;
                    }
                }
                if (direct >= 0) {
                    move_slot(src, (int32_t) (lo + direct));
                    continue;
                }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (lo + i)) >= sz) {
                        parent[(size_t) i] = -1;
                        q.push_back(i);
                    }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (lo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (lo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(lo + v)) {
                            sink = v;
                            break;
                        }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur = sink;
                    while (parent[(size_t) cur] >= 0) {
                        const int64_t prev = parent[(size_t) cur];
                        move_slot((int32_t) (lo + prev), (int32_t) (lo + cur));
                        cur = prev;
                    }
                    move_slot(src, (int32_t) (lo + cur));
                }
            }
        }
        // the rest past the kept slots leave the card
        recall(l, lo + kept, live_n(l) - kept);
        if (ext_per_layer_) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live_n(l); ++s) drop(s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s) drop(s);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
}

bool ExpertTier::lend(uint64_t bytes) {
    if ((!partial_lend() && !s_.keep_main_homes) || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    const uint64_t miss = bytes + free_floor_ - free_b;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    if (!partial_lend()) {
        if (miss > beside) return false;
        return shrink();
    }
    const int64_t mapped = cache_.mapped_bytes();
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    keep_hottest(keep);
    shrink();
    if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - cache_.mapped_bytes())) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent) {
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_bytes() - mapped;
        const bool all = free_b >= free_floor_ + (uint64_t) lent;
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
        count_live();
        if (!ok || !all)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent) restore(false);
        return true;
    }
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t scratch_b = (uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_;
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes() + scratch_b;
            const int64_t could = tiered_copies
                ? fit_tiered_slots(avail, reclaim_room, free_floor_, planned_per_layer_)
                : core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) {
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t n = tiered_copies
        ? fit_tiered_slots(free_b, reclaim_room, free_floor_, want)
        : core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent) restore(false);
    if (n < want)
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

// The slots beside the base arena keep their startup size across prompt loans.
bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int limit = n_expert_ - (s_.exclusive_main_cache ? homes_.peer : 0);
    ext_n_ = per_layer_ >= limit || !cache_.valid()
        ? 0 : core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, limit, cap_per_layer_);
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    if (s_.exclusive_main_cache) return ext_n_ == 0 || open_ext(ext_n_, err);
    grow();
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    const uint64_t previous_floor = free_floor_;
    set_free_floor(mib);
    if (s_.exclusive_main_cache) {
        if (lend(0)) {
            grow();
            return true;
        }
        free_floor_ = previous_floor;
        err = s_.name + ": cannot leave the requested reserve with the exclusive expert homes";
        return false;
    }
    lend_all();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    if (lent_per_layer_ > 0) {
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b, reserve_, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) planned_per_layer_ = n;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    ext_n_ = per_layer_ >= n_expert_ || !cache_.valid()
        ? 0 : core::policy::grow_slots(free_b, reserve_ + (token_ > 0 ? 0 : modules_), free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
    grow();
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    return true;
}

bool ExpertTier::open_ext(int64_t n, std::string& err) {
    std::vector<int64_t> slot_bytes;
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t s = 0; s < n; ++s) slot_bytes.push_back((int64_t) ram_stride(l));
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err)) return false;
    ext_per_layer_ = n;
    return true;
}

void ExpertTier::grow() {
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid()) return;
    const int64_t n = ext_n_;
    std::string err;
    if (s_.exclusive_main_cache) {
        if (parked_owners_.empty()) return;
        uint64_t free_b = 0, total_b = 0;
        if (!core::device_memory(-1, free_b, total_b, err) || free_b < (uint64_t) n * one_each_ + reserve_ + free_floor_)
            return;
    }
    const auto open_at = s_.exclusive_main_cache ? Clock::now() : Clock::time_point{};
    if (!open_ext(n, err)) {
        cudaGetLastError();
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    if (s_.exclusive_main_cache) {
        if (!return_main_cache(elapsed_ms(open_at, Clock::now()), err)) {
            ext_.close();
            ext_per_layer_ = 0;
            owner_.resize((size_t) base_slots());
            busy_.resize((size_t) base_slots());
            basalt::log::warn(s_.area.c_str(), "loanable main expert weights stayed in RAM: %s", err.c_str());
        }
        return;
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    cudaDeviceSynchronize();   // the arena's zeroing is not ordered against the copy stream
    if (recalled()) {   // what a shrink or lend took off the card goes back first
        restore(true);
        return;
    }
    const int64_t promoted = promoted_;
    seed_copies(n);
    promoted_ = promoted;
}

bool ExpertTier::read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    if (!await_reads(err)) return false;
    const size_t base = (size_t) layer * n_expert_;
    blobs_.clear();
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || parked_blob(layer, e) ||
            (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e))) {
            for (int j = 0; j < i; ++j) reading[i] = reading[i] || (reading[j] && ids[j] == e);
            continue;
        }
        int v = -1;
        if (mixed_file_.empty()) {
            v = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k);
        } else {
            uint64_t oldest = ~uint64_t{0};
            for (int candidate = 0; candidate < n_expert_; ++candidate) {
                if (replacement(layer, candidate) || ram_idx_[base + candidate] < 0 ||
                    blob_bytes_at(layer, candidate) != blob_bytes_at(layer, e) ||
                    stamp_[base + candidate] >= oldest || std::find(ids, ids + k, candidate) != ids + k) continue;
                oldest = stamp_[base + candidate];
                v = candidate;
            }
        }
        if (v < 0) continue;   // every place holds one of `ids`: the CPU reads this one from the mapped file
        ram_idx_[base + e] = ram_idx_[base + v];
        ram_idx_[base + v] = -1;
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e),
                          ram_ptr(layer, e)});
        reading[i] = true;
    }
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::await_reads(std::string& err) { return reads_.wait(err); }

uint64_t ExpertTier::closed_wanted(uint64_t free_bytes) const {
    uint64_t closed = 0;
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ > 0) {
        const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
        closed += tiered_copies ? tiered_base_bytes(want) : (uint64_t) want * one_each_;
    } else if (partial_lend() && cache_.mapped_bytes() < cache_.full_bytes()) {
        closed += (uint64_t) (cache_.full_bytes() - cache_.mapped_bytes());
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (ext_per_layer_ == 0 && ext_n_ > 0) closed += (uint64_t) ext_n_ * one_each_;
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

void ExpertTier::report(const char* tag) const {
    if (profile_peer_exchange_)
        basalt::log::info(s_.area.c_str(), "peer exchange %s: count=%llu d2h_submit_ms=%.3f h2d_submit_ms=%.3f",
                          tag, (unsigned long long) peer_exchanges_, peer_read_ns_ / 1e6, peer_write_ns_ / 1e6);
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (n == 0) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed));
    if (reads_.is_open())
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into the RAM tier (%s)", tag, (long long) read_,
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

}  // namespace basalt::core
