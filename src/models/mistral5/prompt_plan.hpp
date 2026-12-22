// Single-card prompt experiment. Only the extra streams are optional: the work buffers,
// both staging layers, the tier floor and launch scratch must still fit.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>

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

inline bool& diagnostic_short() {
    static bool enabled = false;
    return enabled;
}

constexpr bool graph_trim_allowed(bool requested, int slots, int batch_rows, bool peer, bool off_card, bool frozen) {
    return requested && slots == 1 && batch_rows == 0 && !peer && off_card && !frozen;
}

// Learn only from complete, successful incremental text reads in one context bucket.
// No samples from a failed chunk fallback or a cross-bucket request. Stay on stock until
// both paths have observations. Reprobe after at most seven intentional window reads.
struct ShortPrefill {
    static constexpr int kMinRows = 64;
    static constexpr int kMaxRows = 1024;
    static constexpr int kMaxForced = 7;
    double window_ms_per_row = 0;
    double chunk_ms = 0;
    int chunk_rows = 0;
    int forced = 0;

    static bool eligible(int rows, int64_t pos, int64_t start_keys, int64_t end_keys) {
        return pos > 0 && rows >= kMinRows && rows <= kMaxRows && start_keys == end_keys;
    }
    double window_estimate(int rows) const { return window_ms_per_row * rows; }
    // A smaller chunk still pays for staging, but scale its observed cost down conservatively.
    double chunk_estimate(int rows) const {
        return chunk_rows > 0 ? chunk_ms * std::min(1.0, (double) rows / chunk_rows) : 0;
    }
    enum class Path { Stock, Windows, Probe };
    Path choose(int rows, int cutoff) {
        if (rows <= cutoff || rows > kMaxRows) return Path::Stock;
        if (window_ms_per_row > 0 && chunk_ms > 0 &&
            window_estimate(rows) <= 0.8 * chunk_estimate(rows)) {
            if (forced < kMaxForced) {
                ++forced;
                return Path::Windows;
            }
            forced = 0;
            return Path::Probe;
        }
        forced = 0;
        return Path::Stock;
    }
    void observe(int rows, double ms, bool windows) {
        if (rows < kMinRows || rows > kMaxRows || !std::isfinite(ms) || ms <= 0) return;
        if (windows) {
            const double rate = ms / rows;
            window_ms_per_row = window_ms_per_row > 0 ? 0.75 * window_ms_per_row + 0.25 * rate : rate;
        } else {
            chunk_ms = ms;
            chunk_rows = rows;
        }
    }
};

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
