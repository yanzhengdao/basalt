// Single-card prompt experiment. Only the extra streams are optional: the work buffers,
// both staging layers, the tier floor and launch scratch must still fit.
#pragma once

#include <algorithm>
#include <cstddef>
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

inline bool& diagnostic_graphs() {
    static bool enabled = false;
    return enabled;
}

constexpr bool graph_trim_allowed(bool requested, int slots, int batch_rows, bool peer, bool off_card, bool frozen) {
    return requested && slots == 1 && batch_rows == 0 && !peer && off_card && !frozen;
}

// Target graphs use keys << 17 (bit 16 is residency), draft graphs use keys << 8. Preserve every
// row/head shape belonging to the next context bucket.
constexpr unsigned kTargetGraphShift = 17;
constexpr unsigned kDraftGraphShift = 8;
constexpr bool stale_graph(uint64_t key, unsigned shift, int64_t keep_keys) {
    return (key >> shift) != static_cast<uint64_t>(keep_keys);
}

template<class Graphs>
std::size_t stale_graph_count(const Graphs& graphs, unsigned shift, int64_t keep_keys) {
    std::size_t count = 0;
    for (const auto& entry : graphs)
        if (stale_graph(entry.first, shift, keep_keys)) ++count;
    return count;
}

template<class Graphs>
std::size_t erase_stale_graphs(Graphs& graphs, unsigned shift, int64_t keep_keys) {
    std::size_t count = 0;
    for (auto it = graphs.begin(); it != graphs.end();) {
        if (stale_graph(it->first, shift, keep_keys)) {
            it = graphs.erase(it);
            ++count;
        } else {
            ++it;
        }
    }
    return count;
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
