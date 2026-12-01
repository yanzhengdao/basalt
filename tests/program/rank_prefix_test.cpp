#include "rank_prefix.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::qwen4exp::serve::detail;

static bool same(const RankEntry& a, const RankEntry& b) {
    return a.u == b.u && rank_key(a) == rank_key(b);
}

int main() {
    std::mt19937 rng(103);
    const size_t limits[] = {0, 1, 8, 24, 48, 96, 2304, 24576};
    for (int run = 0; run < 180; ++run) {
        std::vector<RankEntry> c, v;
        const int n = run % 6 == 0 ? 24576 : (int) (rng() % 400);
        for (int i = 0; i < n; ++i) {
            RankEntry e{(float) (rng() % 64) * 0.125f, (int32_t) (rng() % 50), i / 512, i % 512};
            (rng() % 9 == 0 ? v : c).push_back(e);
        }
        std::shuffle(c.begin(), c.end(), rng);
        std::shuffle(v.begin(), v.end(), rng);
        auto sc = c, sv = v;
        std::sort(sc.begin(), sc.end(), hotter);
        std::sort(sv.begin(), sv.end(), colder);
        for (size_t cap : limits) {
            auto a = c, b = v;
            const size_t expected = std::min({cap, sc.size(), sv.size()});
            const size_t k = rank_prefix(a, b, cap);
            if (k != expected) return 1;
            for (size_t i = 0; i < k; ++i) {
                if (!same(a[i], sc[i]) || !same(b[i], sv[i])) {
                    std::fprintf(stderr, "prefix differs at run %d, cap %zu, pair %zu\n", run, cap, i);
                    return 1;
                }
            }
        }
    }
    std::puts("rank_prefix_test: all prefixes match the full ranking");
    return 0;
}
