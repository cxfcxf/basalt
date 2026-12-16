// include/basalt/platform/numa.hpp - memory masks for interleaving host allocations.
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>

namespace basalt::platform {

// One 2 MiB unit per allowed node, then one more per full node if some have half as
// much RAM. Accept small differences from firmware reservations. On other layouts
// leave placement to the OS. Bit positions are node ids, which may have holes.
struct NumaStripes {
    uint64_t all = 0, extra = 0;
    int nodes() const { return std::popcount(all); }
};

inline NumaStripes numa_stripes(uint64_t allowed, const uint64_t (&capacity)[64]) {
    if (std::popcount(allowed) < 2) return {};
    uint64_t least = UINT64_MAX;
    for (uint64_t bits = allowed; bits; bits &= bits - 1)
        least = std::min(least, capacity[std::countr_zero(bits)]);
    if (!least || least > UINT64_MAX / 3) return {};
    uint64_t extra = 0;
    for (uint64_t bits = allowed; bits; bits &= bits - 1) {
        const uint64_t size = capacity[std::countr_zero(bits)];
        if (size <= least + least / 8) continue;
        if (size < 2 * least - least / 4 || size > 2 * least + least / 4) return {};
        extra |= bits & (~bits + 1);
    }
    return {allowed, extra};
}

}  // namespace basalt::platform
