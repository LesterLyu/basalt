// The segmented expert cache (--vram-elastic).  A shrink gives the last segments' VRAM back to the driver and
// keeps every slot left exactly as it was (same address, same bytes); a grow maps them again at the same addresses.
// A slot at or past the live count rejects (null) until a grow maps it again.  Uniform and sized slots.
// Needs a CUDA device with virtual memory management (exits 77 without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

size_t free_vram() {
    size_t f = 0, t = 0;
    basalt::core::gpu_mem_info(&f, &t);
    return f;
}

// slot i holds the byte (i * 7 + 1) everywhere
bool fill(basalt::core::ExpertCache& c, int64_t from, int64_t to, int64_t blob) {
    std::vector<uint8_t> b((size_t) blob);
    for (int64_t i = from; i < to; ++i) {
        std::fill(b.begin(), b.end(), (uint8_t) (i * 7 + 1));
        if (cudaMemcpy(c.device_slot((int32_t) i), b.data(), (size_t) blob, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
    }
    return true;
}

bool check(const basalt::core::ExpertCache& c, int64_t to, int64_t blob) {
    std::vector<uint8_t> b((size_t) blob);
    for (int64_t i = 0; i < to; ++i) {
        if (cudaMemcpy(b.data(), c.device_slot((int32_t) i), (size_t) blob, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        for (const uint8_t x : b)
            if (x != (uint8_t) (i * 7 + 1)) return false;
    }
    return true;
}
int test_malloc_slabs() {
    constexpr int64_t M = 1ll << 20;
    const std::vector<int64_t> sizes{3*M,3*M,3*M,5*M,2*M,7*M,2*M,4*M};
    basalt::core::ExpertCache c;
    c.set_segment_bytes(8*M);
    c.set_malloc_slabs(true);
    std::string err;
    if (!c.open_sized(sizes,2,8,err) || !c.malloc_slab_backed() || c.slots() != 8)
        return fail("malloc slab open",err);
    const auto put = [&](int from, int until = 8) {
        for (int i=from; i<until; ++i) {
            std::vector<uint8_t> data((size_t)sizes[i],(uint8_t)(i+19));
            if (!c.fill_slot_blocking(i,data.data(),err,sizes[i])) return false;
        }
        return true;
    };
    const auto verify = [&](int until) {
        for (int i=0; i<until; ++i) {
            std::vector<uint8_t> data((size_t)sizes[i],(uint8_t)(i+19));
            if (!c.verify_slot(i,data.data(),err,sizes[i])) return false;
        }
        return true;
    };
    auto* first = c.device_slot(0);
    if (!put(0) || c.malloc_slab_boundary(10*M) != 6*M || c.malloc_slab_boundary(14*M) != 14*M)
        return fail("malloc slab boundaries",err);
    const auto before = free_vram();
    if (!c.shrink(14*M,err) || c.slots() != 4 || c.mapped_bytes() != 14*M ||
        c.device_slot(4) != nullptr || c.device_slot(0) != first || !verify(4))
        return fail("malloc slab shrink",err);
    if (free_vram() < before + 15*M) return fail("malloc slab did not release VRAM");
    if (!c.grow(23*M,err) || c.slots() != 6 || !c.grow(c.full_bytes(),err) || c.slots() != 8 ||
        c.device_slot(0) != first || !verify(4) || !put(4) || !verify(8))
        return fail("malloc slab grow and refill",err);
    c.close();
    if (c.valid() || c.segmented()) return fail("malloc slab close");
    for (const int64_t prefix : {0*M, 9*M}) {
        c.set_initial_bytes(prefix);
        const int64_t live = prefix ? 3 : 0;
        if (!c.open_sized(sizes,2,8,err) || !c.valid() || !c.malloc_slab_backed() ||
            c.full_slots() != 8 || c.slots() != live || c.mapped_bytes() != prefix || c.device_slot((int32_t)live))
            return fail("malloc slab initial prefix",err);
        if ((live && (!put(0, (int)live) || !verify(live))) || !c.grow(c.full_bytes(),err) ||
            c.slots() != 8 || !put((int)live) || !verify(8))
            return fail("malloc slab prefix grow",err);
        if (c.slots_after_shrink(0) != 0 || !c.shrink(0,err) || !c.valid() || c.slots() || c.mapped_bytes() || c.device_slot(0))
            return fail("malloc slab lend all",err);
        if (!c.grow(c.full_bytes(),err) || !put(0) || !verify(8)) return fail("malloc slab recover after lend all",err);
        c.close();
        if (c.valid() || c.segmented()) return fail("malloc prefix close");
    }
    std::puts("expert cache malloc slabs: mixed slot boundaries, release and byte-for-byte refill");
    return 0;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    if (basalt::core::vmm::tcc_mode()) return test_malloc_slabs();
    constexpr int64_t kBlob = 1 << 20, kSlots = 96, kSeg = 8ll << 20;
    for (int sized = 0; sized < 2; ++sized) {
        basalt::core::ExpertCache c;
        c.set_segment_bytes(kSeg);
        std::string err;
        const bool ok = sized ? c.open_sized(std::vector<int64_t>(kSlots, kBlob), 4, 64, err)
                              : c.open(kSlots, 4, 64, kBlob, err);
        if (!ok) {
            if (err.find("virtual memory management") != std::string::npos) {
                std::printf("%s: skipped\n", err.c_str());
                return 77;
            }
            return fail("open", err);
        }
        if (!c.segmented() || c.slots() != kSlots || c.mapped_bytes() < kSlots * kBlob) return fail("open sizes");
        uint8_t* const first = c.device_slot(0);
        if (!fill(c, 0, kSlots, kBlob)) return fail("fill");
        // admission follows the mapped prefix too: slots 32..39 sit in the tail the shrink below takes
        for (int64_t e = 0; e < 40; ++e)
            if (c.admit(0, e) != (int32_t) e) return fail("admit before the shrink");
        const size_t before = free_vram();
        // keep 30 MiB: rounded up to whole 8 MiB segments = 32 MiB = 32 slots
        if (!c.shrink(30ll << 20, err)) return fail("shrink", err);
        if (c.slots() != 32 || c.mapped_bytes() != 32ll << 20 || c.bytes() != 32ll << 20)
            return fail("shrunk sizes");
        if (c.full_slots() != kSlots || c.full_bytes() != kSlots * kBlob) return fail("full sizes");
        const size_t freed = free_vram() - before;
        if (freed + (8u << 20) < (size_t) (64ll << 20)) {   // ~64 MiB back to the driver (WDDM rounds a little)
            std::fprintf(stderr, "freed %zu bytes\n", freed);
            return fail("VRAM not given back");
        }
        if (c.device_slot(0) != first || !check(c, 32, kBlob)) return fail("slots kept after the shrink");
        // the live bound: the shrunk tail's slots reject instead of handing an unmapped address to the caller
        if (c.device_slot(31) == nullptr || c.device_slot(32) != nullptr || c.device_slot(95) != nullptr)
            return fail("live bound after the shrink");
        // the residency table follows it: a tail slot is a miss, and no new expert is admitted there
        if (c.slot_of(0, 31) != 31 || c.slot_of(0, 32) != basalt::core::kNotResident ||
            c.slot_of(0, 39) != basalt::core::kNotResident)
            return fail("residency after the shrink");
        if (c.admit(0, 40) != basalt::core::kNotResident) return fail("admission into the shrunk tail");
        // grow to 70 MiB: whole segments only, 64 MiB = 64 slots
        if (!c.grow(70ll << 20, err) || c.slots() != 64) return fail("grow part", err);
        if (!c.grow(1ll << 40, err) || c.slots() != kSlots || c.mapped_bytes() < kSlots * kBlob)
            return fail("grow all", err);
        if (c.device_slot(0) != first || !check(c, 32, kBlob)) return fail("slots kept after the grow");
        if (!fill(c, 32, kSlots, kBlob) || !check(c, kSlots, kBlob)) return fail("the grown slots");
        if (c.device_slot(95) == nullptr) return fail("live bound after the grow");
        if (c.slots_within(0) != 0 || c.slots_within(kBlob * 3 + 5) != 3 || c.bytes_of(5) != 5 * kBlob)
            return fail("slots_within / bytes_of");
        c.close();
        if (c.valid() || c.slots() != 0) return fail("close");
    }
    // A reserved arena can start empty or with a physical prefix, for uniform and sized slots.
    for (int sized = 0; sized < 2; ++sized) for (int initial : {0,25}) {
        basalt::core::ExpertCache c;
        c.set_segment_bytes(kSeg);
        c.set_initial_bytes((int64_t)initial<<20);
        std::string err;
        const bool ok = sized ? c.open_sized(std::vector<int64_t>(kSlots,kBlob),4,64,err)
                              : c.open(kSlots,4,64,kBlob,err);
        if (!ok) return fail("initial prefix open",err);
        const int64_t live = initial ? 32 : 0;
        if (!c.valid() || c.full_slots() != kSlots || c.slots() != live || c.mapped_bytes() != live*kBlob)
            return fail("initial prefix sizes");
        uint8_t* const first = c.device_slot(0);
        if (!fill(c,0,live,kBlob)) return fail("initial prefix fill");
        if (!c.grow(c.full_bytes(),err) || c.slots() != kSlots || c.device_slot(0) != first || !check(c,live,kBlob))
            return fail("initial prefix grow",err);
        if (!fill(c,live,kSlots,kBlob) || !check(c,kSlots,kBlob)) return fail("initial prefix contents");
        if (!c.shrink(0,err) || c.slots() != 0 || c.mapped_bytes() != 0 || !c.valid()) return fail("lend all prefix",err);
        if (!c.grow(c.full_bytes(),err) || !fill(c,0,kSlots,kBlob) || !check(c,kSlots,kBlob))
            return fail("restore empty prefix",err);
    }
    // the elastic tail: large head segments, granule-sized ones over the last bytes; a shrink by whole granules
    {
        basalt::core::ExpertCache c;
        std::string err;
        constexpr int64_t kTail = 20ll << 20;
        c.set_elastic_tail(kTail);
        if (!c.open(kSlots, 4, 64, kBlob, err)) return fail("tail open", err);
        if (!c.segmented() || c.elastic_bytes() < kTail - (2ll << 20) || c.elastic_bytes() > kTail)
            return fail("tail size");
        uint8_t* const first = c.device_slot(0);
        if (!fill(c, 0, kSlots, kBlob)) return fail("tail fill");
        const int64_t keep = c.full_bytes() - c.elastic_bytes() / 2;
        if (!c.shrink(keep, err) || c.mapped_bytes() > keep + (2ll << 20) || c.mapped_bytes() < keep)
            return fail("tail shrink", err);
        if (c.slots() != c.slots_within(c.mapped_bytes()) || !check(c, c.slots(), kBlob)) return fail("tail kept");
        if (c.device_slot((int32_t) c.slots()) != nullptr) return fail("live bound after the tail shrink");
        if (!c.grow(c.full_bytes(), err) || c.slots() != kSlots || c.device_slot(0) != first) return fail("tail grow", err);
        if (!check(c, keep / kBlob, kBlob)) return fail("tail head after grow");
    }
    // admission stops at the live count, not the full count: after a shrink the tail is a miss until a grow
    {
        basalt::core::ExpertCache c;
        std::string err;
        c.set_segment_bytes(kSeg);
        if (!c.open(16, 1, 16, kBlob, err)) return fail("admit open", err);
        for (int64_t e = 0; e < 8; ++e)
            if (c.admit(0, e) != (int32_t) e) return fail("admit before the tail shrink");
        if (!c.shrink(8ll << 20, err) || c.slots() != 8) return fail("admit shrink", err);
        if (c.admit(0, 8) != basalt::core::kNotResident) return fail("admit at the live count");
        if (!c.grow(c.full_bytes(), err) || c.slots() != 16) return fail("admit grow", err);
        if (c.admit(0, 8) != 8) return fail("admit after the grow");
        // a refill after the grow names its expert again: the lookup hits, and the count follows
        if (c.slot_of(0, 5) != 5 || c.slot_of(0, 9) != basalt::core::kNotResident) return fail("residency before restore");
        if (!c.shrink(8ll << 20, err) || c.slot_of(0, 8) != basalt::core::kNotResident) return fail("restore shrink", err);
        if (c.restore(0, 8, 8)) return fail("restore into the shrunk tail");
        if (!c.grow(c.full_bytes(), err)) return fail("restore grow", err);
        if (!c.restore(0, 8, 8) || c.slot_of(0, 8) != 8) return fail("restore after the grow");
        if (c.restore(0, 16, 9) || c.restore(1, 0, 9)) return fail("restore out of range");
        c.close();
    }
    // the default (no segment size): one allocation, shrink refused
    basalt::core::ExpertCache d;
    std::string err;
    if (!d.open(8, 2, 4, kBlob, err) || d.segmented() || d.shrink(0, err)) return fail("unsegmented", err);
    std::puts("expert cache segments: shrink gives VRAM back and keeps the slots, grow maps them again");
    return 0;
}
