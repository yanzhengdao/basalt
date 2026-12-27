// Single-card prompt experiment. Only the extra streams are optional: the work buffers,
// both staging layers, the tier floor and launch scratch must still fit.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>

namespace basalt::models::mistral5::prompt_plan {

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

// Use the engine’s current context-key decoder to preserve every shape in the next bucket.
template<class Graphs, class Keys>
std::size_t stale_graph_count(const Graphs& graphs, Keys keys, int64_t keep_keys) {
    std::size_t count = 0;
    for (const auto& entry : graphs)
        if (keys(entry.first) != keep_keys) ++count;
    return count;
}

template<class Graphs, class Keys>
std::size_t erase_stale_graphs(Graphs& graphs, Keys keys, int64_t keep_keys) {
    std::size_t count = 0;
    for (auto it = graphs.begin(); it != graphs.end();) {
        if (keys(it->first) != keep_keys) {
            it = graphs.erase(it);
            ++count;
        } else {
            ++it;
        }
    }
    return count;
}

}  // namespace basalt::models::mistral5::prompt_plan
