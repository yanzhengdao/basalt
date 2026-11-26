// src/program/serve/decode_window_stats.hpp - opt-in interval totals for a solo decode run.
#pragma once

#include <cmath>
#include <cstdint>

namespace basalt::program::serve {

// The experiment gate is a double; reject fractional, non-finite and out-of-range values before casting.
inline int decode_window_period(double value) {
    return value >= 1.0 && value <= 65536.0 && std::floor(value) == value ? (int) value : 0;
}

struct DecodeWindowCounts {
    int64_t tokens = 0, windows = 0, rows = 0, kept = 0, folded = 0;
    int64_t other_offered = 0, other_accepted = 0, suffix_offered = 0, suffix_accepted = 0;
    int64_t context = 0;   // last successfully committed position (exclusive)
};

class DecodeWindowStats {
public:
    explicit DecodeWindowStats(int period) : period_(period) {}
    bool enabled() const { return period_ > 0; }
    void note(int tokens, int rows, int kept, int folded, int accepted, bool suffix, int64_t context) {
        if (!enabled()) return;
        counts_.tokens += tokens;
        ++counts_.windows;
        counts_.rows += rows;
        counts_.kept += kept;
        counts_.folded += folded;
        const int offered = rows - 1 - folded;
        if (suffix) {
            counts_.suffix_offered += offered;
            counts_.suffix_accepted += accepted;
        } else {
            counts_.other_offered += offered;
            counts_.other_accepted += accepted;
        }
        counts_.context = context;
    }
    bool due(bool final = false) const {
        return enabled() && counts_.tokens > 0 && (final || counts_.tokens >= period_);
    }
    DecodeWindowCounts take() {
        const DecodeWindowCounts result = counts_;
        counts_ = {};
        return result;
    }

private:
    int period_;
    DecodeWindowCounts counts_{};
};

}  // namespace basalt::program::serve
