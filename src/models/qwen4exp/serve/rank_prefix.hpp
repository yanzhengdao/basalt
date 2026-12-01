#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace basalt::models::qwen4exp::serve::detail {

struct RankEntry { float u; int32_t rank, layer, e; };

inline auto rank_key(const RankEntry& x) { return std::make_tuple(x.rank, x.layer, x.e); }
inline bool hotter(const RankEntry& a, const RankEntry& b) {
    return a.u != b.u ? a.u > b.u : rank_key(a) < rank_key(b);
}
inline bool colder(const RankEntry& a, const RankEntry& b) {
    return a.u != b.u ? a.u < b.u : rank_key(a) > rank_key(b);
}

// Only the paired prefix can be used. Both orders have a total tie-break by expert identity.
inline size_t rank_prefix(std::vector<RankEntry>& cand, std::vector<RankEntry>& vict, size_t limit) {
    const size_t n = std::min({cand.size(), vict.size(), limit});
    if (n == 0) return 0;
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(n), cand.end(), hotter);
    std::partial_sort(vict.begin(), vict.begin() + static_cast<std::ptrdiff_t>(n), vict.end(), colder);
    return n;
}

}  // namespace basalt::models::qwen4exp::serve::detail
