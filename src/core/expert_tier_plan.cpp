// src/core/expert_tier_plan.cpp - the routed-expert tiers' sizing: the base and extra slots, what a prompt borrows and
// gives back, the regrowth, and the report.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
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

bool ExpertTier::bulk_place(int layer, int e) {
    if (bulk_submit_failed_ || !pinned(layer, e)) return false;
    const uint64_t bytes = blob_bytes_at(layer, e);
    ++tick_;
    uint64_t best = ~0ull;
    const int32_t slot = oldest_slot(layer, /*homes_too=*/false, best, bytes);
    if (slot < 0 || owner_[(size_t) slot] >= 0) return false;
    bulk_pending_.push_back({layer, e, slot});
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    if (const cudaError_t ce = cudaMemcpyAsync(dst, blob_of(layer, e), bytes, cudaMemcpyHostToDevice, copy_stream_);
        ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier bulk copy: %s", cudaGetErrorString(ce));
        bulk_submit_failed_ = true;
        return false;
    }
    return true;
}

bool ExpertTier::base_ready() {
    if (base_zero_pending_) {
        if (const cudaError_t ce = cudaDeviceSynchronize(); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier base zero sync: %s", cudaGetErrorString(ce));
            tier_failed_ = true;
        }
        base_zero_pending_ = false;
    }
    return !tier_failed_;
}

bool ExpertTier::finish_bulk() {
    const bool base_ok = base_ready();
    if (bulk_pending_.empty() && !ext_zero_pending_) return base_ok;
    const cudaError_t ce = cudaStreamSynchronize(copy_stream_);
    if (ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    const bool ok = base_ok && !bulk_submit_failed_ && ce == cudaSuccess;
    if (ok) {
        for (const BulkPending& b : bulk_pending_) {
            res_[(size_t) b.layer * n_expert_ + b.expert] = b.slot;
            busy_[(size_t) b.slot] = 0;
        }
    } else {
        // A submitted copy need not have landed. Keep the host source and recall entry, and retire the reservation.
        const int64_t nb = base_slots();
        for (const BulkPending& b : bulk_pending_) {
            recall(b.layer, b.slot, 1);
            owner_[(size_t) b.slot] = -1;
            busy_[(size_t) b.slot] = 0;
            // Empty slots within an arena retained after a failed copy must again contain finite zero padding.
            if (!ext_zero_pending_ || b.slot < nb) {
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(b.slot)), 0,
                        (size_t) slot_cap(b.layer, b.slot), copy_stream_); zero != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier restore rollback zero: %s", cudaGetErrorString(zero));
                    tier_failed_ = true;
                }
            }
        }
        if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier restore rollback sync: %s", cudaGetErrorString(drain));
            tier_failed_ = true;
        }
        if (ext_zero_pending_) {   // its zeroing was part of the failed batch; a later grow opens it again
            ext_.close();
            ext_cap_.clear();
            ext_lo_.clear();
            ext_phys_.clear();
            ext_live_.clear();
            ext_per_layer_ = 0;
            owner_.resize((size_t) nb);
            busy_.resize((size_t) nb);
        }
    }
    bulk_pending_.clear();
    bulk_submit_failed_ = false;
    ext_zero_pending_ = false;
    return ok;
}

void ExpertTier::restore_enqueue(bool ranked_too) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = extra_lo(l), xend = xlo + extra_live(l);
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; s < xend; ++s) empty += owner_[(size_t) s] < 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; s < xend; ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            if (!bulk_place(l, e)) return false;
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (base_cap_.empty() && ext_cap_.empty()) {
            size_t used = 0;
            for (; used < r.size() && empty > 0; ++used)
                if (!place(r[used])) break;
            r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
                if (!place(ranked(l, k))) break;
        } else {
            // With multi-class VRAM slots, a larger expert may find no empty fitting slot while smaller empty slots remain:
            // never let restore() evict an already-resident expert; bulk_place only takes empty fitting slots.
            std::vector<int32_t> keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || held(e)) continue;
                if (empty <= 0 || !place(e)) keep_rem.push_back(e);
            }
            r = std::move(keep_rem);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k) {
                const int e = ranked(l, k);
                if (pinned(l, e) && !held(e)) (void) place(e);
            }
        }
    }
}

bool ExpertTier::restore(bool ranked_too) {
    restore_enqueue(ranked_too);
    return finish_bulk();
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

bool ExpertTier::park_main_cache(std::string& err, uint64_t need) {
    if (!parked_owners_.empty()) return true;   // another chunk of the same prompt
    const auto start = Clock::now();
    const int64_t nb = base_slots();
    std::vector<int32_t> owners(owner_.begin() + nb, owner_.end());
    platform::HostMemory hm;
    const uint64_t room = platform::host_available_memory(hm)
                            ? ram_tier_room(hm.pinnable, platform::ram_reserve(), true) : 0;
    const auto parked_size = [&](size_t i) -> uint64_t {
        return owners[i] < 0 ? 0 : (blob_bytes_at((int) (i / ext_per_layer_), owners[i]) + 255) & ~uint64_t{255};
    };
    uint64_t bytes = 0;
    int64_t keep = 0;
    if (segmented_homes()) {
        // A segment boundary can bisect a slot. Back up the whole straddling
        // expert before unmapping, and keep only complete slots addressable.
        const int64_t mapped = ext_.mapped_bytes();
        keep = mapped;
        size_t first = owners.size();
        while (keep > 0 && (uint64_t) (mapped - keep) < need) {
            const int64_t next = ext_.seg_start_below(keep);
            if (next < 0) break;
            const size_t slots = (size_t) ext_.slots_after_shrink(next);
            uint64_t more = 0;
            for (size_t i = slots; i < first; ++i) more += parked_size(i);
            if (ram_padded(bytes + more) > room) break;
            bytes += more;
            keep = next;
            first = slots;
        }
        std::fill_n(owners.begin(), first, -1);
    } else {
        for (size_t i = 0; i < owners.size(); ++i) bytes += parked_size(i);
    }
    if (!bytes || ram_padded(bytes) > room) {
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
    RamPinChunks chunks{s_.pin_chunk_bytes, {}};
    if (chunks.limit && parked_main_cache_.capacity() > chunks.limit) {
        uint64_t at = 0;
        for (size_t i = 0; i < owners.size(); ++i) {
            if (owners[i] < 0) continue;
            chunks.starts.push_back(at);
            at += parked_size(i);
        }
    }
    parked_main_pin_ = core::pin_expert_ram(parked_main_cache_, chunks);
    if (parked_main_pin_.registered_bytes < bytes)
        basalt::log::warn(s_.area.c_str(), "loaned main experts: CUDA pinned %.1f of %.1f MiB (%s)",
                          parked_main_pin_.registered_bytes / 1048576.0, parked_main_cache_.capacity() / 1048576.0,
                          parked_main_pin_.refused.c_str());
    std::vector<uint8_t*> blobs(ram_idx_.size(), nullptr);
    uint64_t offset = 0;
    cudaError_t status = cudaSuccess;
    const auto copy_at = Clock::now();
    for (size_t i = 0; i < owners.size() && status == cudaSuccess; ++i) {
        const int expert = owners[i], layer = (int) (i / ext_per_layer_);
        if (expert < 0) continue;
        const uint64_t size = blob_bytes_at(layer, expert);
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
    if (segmented_homes()) {
        // Even on a partial unmap failure the RAM copy remains authoritative.
        for (size_t i = 0; i < parked_owners_.size(); ++i) {
            const int e = parked_owners_[i];
            if (e < 0) continue;
            res_[(i / ext_per_layer_) * n_expert_ + e] = -1;
            owner_[(size_t) nb + i] = -1;
        }
        if (!ext_.shrink(keep, err)) return false;
    }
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
                                            blob_bytes_at(layer, expert), cudaMemcpyHostToDevice, copy_stream_);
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
    if (segmented_copies()) return lend_copies(ext_.mapped_bytes());
    settle();
    if (s_.exclusive_main_cache) {
        std::string err;
        if (!park_main_cache(err)) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its extra slots: %s", err.c_str());
            return false;
        }
        if (segmented_homes()) return true;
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
    ext_cap_.clear();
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

// Exclusive variable-width slots are opened in rank order and loaded directly into
// their final addresses. They do not need the padding that a general LRU slot needs.
uint64_t ExpertTier::home_bytes(int first, int count) const {
    uint64_t bytes = core::ExpertCache::kReadPast;
    for (int l = 0; l < n_layers_; ++l)
        for (int r = first; r < first + count; ++r)
            bytes += (blob_bytes_at(l, ranked(l, r)) + 255) & ~uint64_t{255};
    return bytes;
}

int ExpertTier::fit_homes(int first, int limit, uint64_t free, uint64_t keep) const {
    int lo = 0, hi = std::min(limit, n_expert_ - first);
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (free > keep && home_bytes(first, mid) <= free - keep) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// A cut through the physical arena keeps a proportional prefix of every layer.
// The home addresses never move when only the extra copies use this layout.
static void interleave_slots(const std::vector<int64_t>& offsets, std::vector<int64_t>& bytes,
                             std::vector<int32_t>& physical) {
    struct Place { int32_t logical; int64_t depth, count; };
    std::vector<Place> places;
    places.reserve(bytes.size());
    for (size_t l = 1; l < offsets.size(); ++l) {
        const int64_t lo = offsets[l - 1], count = offsets[l] - lo;
        for (int64_t k = 0; k < count; ++k) places.push_back({(int32_t) (lo + k), 2 * k + 1, count});
    }
    std::stable_sort(places.begin(), places.end(), [](const Place& a, const Place& b) {
        return a.depth * b.count < b.depth * a.count;
    });
    const auto logical = bytes;
    physical.resize(bytes.size());
    for (size_t i = 0; i < places.size(); ++i) {
        physical[places[i].logical] = (int32_t) i;
        bytes[i] = logical[places[i].logical];
    }
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    bool any_tiered = false;
    if (s_.keep_main_homes && homes_.main > 0 && any_per_expert() && nb > 0) {
        any_tiered = true;
        for (int l = 0; l < n_layers_; ++l)
            for (int r = 0; r < base_n(l); ++r) base_cap_.push_back(blob_bytes_at(l, ranked(l, r)));
    } else if (nb > 0) {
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
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t i = base_lo_[l]; i < base_lo_[l + 1]; ++i)
            slot_bytes.push_back((int64_t) (any_tiered ? base_cap_[i] : s_.layers[l].blob_bytes));
    if (seg) interleave_slots(base_lo_, slot_bytes, phys_);
    cache_.set_segment_bytes(seg ? (int64_t) (s_.lend_segment ? s_.lend_segment : (256ull << 20)) : 0);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    base_zero_pending_ = true;
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
static std::vector<int64_t> layer_prefix(const std::vector<int64_t>& offsets,
                                         const std::vector<int32_t>& physical, int64_t mapped) {
    std::vector<int64_t> live(offsets.size() - 1);
    for (size_t l = 0; l < live.size(); ++l) {
        const int64_t lo = offsets[l];
        while (lo + live[l] < offsets[l + 1] && physical[lo + live[l]] < mapped) ++live[l];
    }
    return live;
}

void ExpertTier::count_live() { live_ = layer_prefix(base_lo_, phys_, cache_.slots()); }

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep, bool extra_only) {
    std::vector<int32_t> held;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = extra_only ? extra_lo(l) : base_lo_[(size_t) l];
        const int64_t live = extra_only ? extra_live(l) : live_n(l);
        const int64_t kept = std::min(keep[(size_t) l], live);
        const int64_t xlo = extra_lo(l), xn = extra_only ? 0 : extra_live(l);
        // the layer's slots holding an expert, base then beside, the most recently used first
        held.clear();
        for (int64_t s = lo; s < lo + live; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = xlo; s < xlo + xn; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        if (extra_only ? ext_cap_.empty() : base_cap_.empty()) {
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
        recall(l, lo + kept, live - kept);
        if (xn) recall(l, xlo, xn);
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live; ++s) drop(s);
        for (int64_t s = xlo; s < xlo + xn; ++s) drop(s);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
}

// A mirrored slot already has a host copy. Retire it before unmapping and keep
// both the base homes and the hottest fitting copies accessible to the next lookup.
bool ExpertTier::lend_copies(uint64_t bytes) {
    const int64_t mapped = ext_.mapped_bytes();
    if (bytes > (uint64_t) mapped) return false;
    if (!bytes) return true;
    const int64_t keep = ext_.seg_start_below(mapped - (int64_t) bytes + 1);
    if (keep < 0) return false;
    settle();
    const int64_t before = slots();
    keep_hottest(layer_prefix(ext_lo_, ext_phys_, ext_.slots_after_shrink(keep)), /*extra_only=*/true);
    std::string err;
    const bool ok = ext_.shrink(keep, err);
    ext_live_ = layer_prefix(ext_lo_, ext_phys_, ext_.slots());
    if (!ok) {
        basalt::log::warn(s_.area.c_str(), "could not lend expert copies: %s", err.c_str());
        return false;
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (homes and hot copies)",
                      (double) (mapped - ext_.mapped_bytes()) / (1ull << 30), (long long) slots(), (long long) before);
    return true;
}

void ExpertTier::regrow_copies() {
    if (ext_.mapped_bytes() == ext_.full_mapped_bytes()) return;
    uint64_t free = 0, total = 0;
    std::string err;
    if (!core::device_memory(-1, free, total, err) || free <= free_floor_) return;
    const int64_t before = ext_.slots();
    if (!ext_.grow(ext_.mapped_bytes() + (int64_t) (free - free_floor_), err))
        basalt::log::warn(s_.area.c_str(), "could not restore all expert copies: %s", err.c_str());
    ext_live_ = layer_prefix(ext_lo_, ext_phys_, ext_.slots());
    if (ext_.slots() == before) return;
    restore(true);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier restored %lld of %lld slots (including homes)",
                      (long long) slots(), (long long) slot_total());
}

bool ExpertTier::lend(uint64_t bytes) {
    if ((!partial_lend() && !s_.keep_main_homes) || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    const uint64_t miss = bytes + free_floor_ - free_b;
    if (segmented_copies()) return lend_copies(miss);
    if (segmented_homes()) {
        settle();
        if (!park_main_cache(why, miss)) {
            basalt::log::warn(s_.area.c_str(), "main expert loan: %s", why.c_str());
            return false;
        }
        return core::device_memory(-1, free_b, total_b, why) && free_b >= bytes + free_floor_;
    }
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
bool ExpertTier::reclaim(std::string& err, bool restore_lent, bool* no_room) {
    if (no_room) *no_room = false;
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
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
        if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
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
        if (no_room) *no_room = true;
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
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
    const bool no_ext_source = !s_.exclusive_main_cache && homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const int64_t uniform_ext = core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        if (copy_budget_) {
            // The same startup budget as a copies-only placement, with the actual
            // free bytes after registration as a second bound.
            const uint64_t available = free_b > free_floor_ ? free_b - free_floor_ : 0;
            ext_n_ = fit_tiered_ext_slots(std::min(available, copy_budget_), 0, 0,
                                         std::min<int64_t>(max_ext, n_expert_ - homes_.peer - homes_.main));
        } else if (compact_homes())
            ext_n_ = fit_homes(homes_.main + homes_.peer, (int) max_ext, free_b, reserve_ + modules_ + free_floor_);
        else
            ext_n_ = any_per_expert()
                ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, reserve_ + modules_, free_floor_, max_ext))
                : uniform_ext;
    }
    if (s_.keep_main_homes && homes_.main > 0)
        ext_n_ = std::min<int64_t>(ext_n_, n_expert_ - homes_.peer - homes_.main);
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    if (s_.exclusive_main_cache) return ext_n_ == 0 || open_ext(ext_n_, err);
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    const uint64_t previous_floor = free_floor_;
    set_free_floor(mib);
    if (segmented_copies()) {
        if (lend(0)) { grow(); return true; }
        free_floor_ = previous_floor;
        err = s_.name + ": cannot leave the requested reserve with the main expert homes";
        return false;
    }
    if (s_.exclusive_main_cache) {
        if (lend(0)) { grow(); return true; }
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
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const uint64_t room = reserve_ + (token_ > 0 ? 0 : modules_);
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
        if (s_.keep_main_homes && homes_.main > 0)
            ext_n_ = std::min<int64_t>(ext_n_, n_expert_ - homes_.peer - homes_.main);
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    return true;
}

bool ExpertTier::open_ext(int64_t n, std::string& err) {
    std::vector<int64_t> slot_bytes;
    const bool packed = compact_homes();
    for (int l = 0; l < n_layers_; ++l)
        for (int r = 0; r < n; ++r)
            slot_bytes.push_back((int64_t) (packed ? blob_bytes_at(l, ranked(l, homes_.main + homes_.peer + r))
                                                   : s_.layers[(size_t) l].blob_bytes));
    if (packed && s_.lend_segment && core::vmm::supported()) ext_.set_segment_bytes((int64_t) s_.lend_segment);
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err)) return false;
    if (packed) ext_cap_.assign(slot_bytes.begin(), slot_bytes.end());
    ext_per_layer_ = n;
    return true;
}

void ExpertTier::grow_start() {
    if (segmented_copies()) { regrow_copies(); return; }
    if ((ext_per_layer_ > 0 && !segmented_homes()) || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid() || !base_ready()) return;
    const int64_t n = ext_n_;
    if (s_.exclusive_main_cache) {
        if (parked_owners_.empty()) return;
        uint64_t free_b = 0, total_b = 0;
        std::string err;
        const bool segmented = segmented_homes();
        const uint64_t need = segmented ? (uint64_t) std::max<int64_t>(0, ext_.full_bytes() - ext_.mapped_bytes())
                              : compact_homes() ? home_bytes(homes_.main + homes_.peer, (int) n) : (uint64_t) n * one_each_;
        const uint64_t keep = free_floor_ + (compact_homes() ? std::min<uint64_t>(reserve_, 128ull << 20) : reserve_);
        if (!core::device_memory(-1, free_b, total_b, err) || free_b < need + keep) return;
        const auto open_at = Clock::now();
        if (segmented ? !ext_.grow(INT64_MAX, err) : !open_ext(n, err)) {
            basalt::log::warn(s_.area.c_str(), "loanable expert arena could not reopen: %s", err.c_str());
            return;
        }
        owner_.resize((size_t) slot_total(), -1);
        busy_.resize((size_t) slot_total(), 0);
        if (!return_main_cache(elapsed_ms(open_at, Clock::now()), err)) {
            if (!segmented) {
                ext_.close();
                ext_per_layer_ = 0;
                owner_.resize((size_t) base_slots());
                busy_.resize((size_t) base_slots());
            }
            basalt::log::warn(s_.area.c_str(), "loanable main expert weights stayed in RAM: %s", err.c_str());
        }
        return;
    }
    const auto counts = extra_counts(n);
    std::vector<int64_t> slot_bytes, offsets{0};
    std::vector<SlotClass> cls;
    bool any_tiered = false;
    for (int l = 0; l < n_layers_; ++l) {
        const uint64_t max_b = (s_.layers[l].blob_bytes + 255) / 256 * 256;
        plan_ext_classes(l, counts[l], cls);
        if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
        for (const SlotClass& sc : cls) slot_bytes.insert(slot_bytes.end(), (size_t) sc.count, (int64_t) sc.cap);
        offsets.push_back((int64_t) slot_bytes.size());
    }
    std::vector<uint64_t> caps;
    if (any_tiered) caps.assign(slot_bytes.begin(), slot_bytes.end());
    std::vector<int32_t> physical;
    if (copy_budget_) {
        interleave_slots(offsets, slot_bytes, physical);
        ext_.set_segment_bytes((int64_t) s_.lend_segment);
    }
    std::string err;
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err, copy_stream_)) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_zero_pending_ = true;
    if (copy_budget_) {
        ext_lo_ = std::move(offsets);
        ext_phys_ = std::move(physical);
        ext_live_ = counts;
    }
    ext_per_layer_ = n;
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    if (recalled()) {   // what a shrink or lend took off the card goes back first
        restore_enqueue(true);
        return;
    }
    seed_copies_enqueue(n, /*base_shares=*/false);
}

bool ExpertTier::grow_finish() { return finish_bulk(); }

void ExpertTier::grow() {
    grow_start();
    grow_finish();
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
        const uint64_t need = blob_bytes_at(layer, e);
        const bool packed = ram_compact_[(size_t) layer] != 0;
        const int v = core::policy::pick_fitting_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k,
            [&](int candidate) { return !packed || blob_bytes_at(layer, candidate) == need; });
        if (v < 0) continue;   // every place holds one of `ids`: the CPU reads this one from the mapped file
        if (packed) std::swap(ram_compact_ptr_[base + e], ram_compact_ptr_[base + v]);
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
    if (segmented_copies()) closed += (uint64_t) (ext_.full_mapped_bytes() - ext_.mapped_bytes());
    else if (ext_.segmented()) closed += std::max<int64_t>(0, ext_.full_bytes() - ext_.mapped_bytes());
    else if (ext_per_layer_ == 0 && ext_n_ > 0)
        closed += compact_homes() ? home_bytes(homes_.main + homes_.peer, (int) ext_n_)
                                  : any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_;
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

void ExpertTier::report(const char* tag) const {
    if (packed_spares_.size())
        basalt::log::info(s_.area.c_str(), "compact expert swaps %s: main %llu, peer %llu completed", tag,
                          (unsigned long long) packed_main_swaps_, (unsigned long long) packed_peer_swaps_);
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
    if (const kernels::cpu::ExpertPool* pl = pool(); pl && pl->multi_bytes > 0) {
        const double ms = pl->ms_multi_gu + pl->ms_multi_down;
        basalt::log::info(s_.area.c_str(), "TIER %s: the CPU pool's batches: %.0f MB in %.1f ms, %.1f GB/s", tag,
                          (double) pl->multi_bytes / 1e6, ms, (double) pl->multi_bytes / 1e6 / (ms > 0 ? ms : 1e-9));
    }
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
