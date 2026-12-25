// Feed one group at a time to the unmodified b13638 host cache.
// build.sh extracts moe_cache_lru from a pinned, clean llama.cpp checkout.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#define GGML_ABORT(...) __builtin_trap()
#define GGML_ASSERT(x) do { if (!(x)) __builtin_trap(); } while (false)
#include "class-lru.inc"

namespace {
moe_cache_lru cache;
std::vector<int32_t> slots;
std::vector<moe_cache_lru::fill> copies, host;
constexpr int max_ids = 32 * 64;
int32_t ids[max_ids];
uint32_t counts[4];
}

extern "C" {

int32_t * input_ids() { return ids; }
uint32_t * output_counts() { return counts; }

// il is a dense index in the order of the physical layers in this group.
// Repeated visits to an expert must use its *physical* slot map and clock.
int start_group(int layers, int experts, int capacity, int populate) {
    if (layers < 1 || experts < 1 || capacity < 1 || layers > 4096 ||
        experts > 8192 || layers * experts > 524288 || capacity > layers * experts) {
        return 0;
    }
    cache.init(layers, experts, capacity);
    cache.seen_gen = 0;
    slots.assign(layers * experts, capacity);
    for (int il = 0; il < layers; ++il) {
        cache.slot_map[il] = slots.data() + il * experts;
    }
    // Same initialization as warmup_group. No advance of the token clocks.
    if (populate) {
        for (int slot = 0; slot < capacity; ++slot) {
            const int il = slot / experts;
            cache.use(il, slot);
            cache.key_of[slot] = slot;
            slots[slot] = slot;
            cache.move(slot, cache.class_of(slot));
            ++cache.n_filled;
        }
    }
    return 1;
}

// The miss carry belongs to a logical layer, even when weights are shared.
// The host applies the share only when the group was full before this lookup.
int route(int il, int used, int n, int zero, int share_q, int carry) {
    if (il < 0 || size_t(il) >= cache.slot_map.size() || used < 1 || used > 64 ||
        n <= 0 || n > max_ids || n % used || n / used > 32 ||
        zero < 0 || zero > 64 || share_q < 0 || share_q > 65536 ||
        carry < 0 || carry >= 65536 || (share_q && !zero)) {
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= cache.n_expert) return 0;
    }
    const uint32_t q = cache.n_filled == cache.n_slots ? share_q : 0;
    auto n_cpu = [&](size_t misses) -> size_t {
        const uint64_t acc = uint64_t(misses) * q + carry;
        carry = int(acc & 0xffff);
        return acc >> 16;
    };
    size_t hits = 0;
    if (!cache.plan(il, ids, n, n / used, used, zero, n_cpu, copies, host, hits)) {
        return 0;
    }
    counts[0] = hits;
    counts[1] = copies.size();
    counts[2] = host.size();
    counts[3] = carry;
    return 1;
}
}
