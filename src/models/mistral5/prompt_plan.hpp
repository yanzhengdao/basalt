// Single-card prompt experiment. Only the extra streams are optional: the work buffers,
// both staging layers, the tier floor and launch scratch must still fit.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5::prompt_plan {

constexpr bool valid_cap(long long cap) { return cap >= 512 && cap <= 4096 && cap % 512 == 0; }

// Each engine reads its model flags before loading the pack, as for --draft-vocab.
inline int& diagnostic_cap() {
    static int cap = 0;
    return cap;
}

inline bool& diagnostic_file() {
    static bool enabled = false;
    return enabled;
}

// The stock limit sizes the outer read in full-width chunks. Smaller chunks can share
// a layer's staged experts without growing that read. Budget at most seven extra streams.
constexpr int extras(int rows, int width, int stock_limit, bool trial) {
    return rows > 0 ? std::min((rows - 1) / width, trial ? 7 : stock_limit - 1) : 0;
}

constexpr int retry(int extra, bool trial) { return trial && extra > 0 ? extra - 1 : 0; }

constexpr int after_shrink(int target, int original, bool trial) { return trial ? target : original; }

// With room for at most two wide chunks, switch only if the narrower target
// already fits and reduces the number of expert sweeps. No speculative loan.
constexpr bool prefer_narrow(int rows, int wide, int wide_chunks, int narrow, int narrow_chunks,
                             uint64_t available, uint64_t needed) {
    return available >= needed && (rows - 1) / (narrow * narrow_chunks) < (rows - 1) / (wide * wide_chunks);
}

}  // namespace basalt::models::mistral5::prompt_plan
