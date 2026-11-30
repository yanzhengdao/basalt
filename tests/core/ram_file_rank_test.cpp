#include "basalt/core/ram_file_rank.hpp"
#include <cstdio>

using namespace basalt::core;
int main() {
    using T = RamFileTier;
    const std::vector<RamFileSample> s{
        {0, 10, 0, 20, T::file}, {1, 10, 2, 0, T::ram},
        {2, 10, 0, 100, T::gpu}, {3, 10, 3, 2, T::ram},
        {4, 10, 0, 9, T::file}, {5, 20, 0, 30, T::file},
        {6, 20, 1, 0, T::ram}, {7, 30, 0, 1000, T::file},
        {8, 10, 0, 0, T::file}, {9, 40, 9, 0, T::ram},
        {10, 40, 0, 9, T::file}
    };
    const auto a = rank_ram_file(s, 10);
    if (a.size() != 3 || a[0].in != 5 || a[0].out != 6 || a[0].bytes != 20 ||
        a[1].in != 0 || a[1].out != 1 || a[1].incoming_reads != 20 || a[1].outgoing_reads != 2 ||
        a[2].in != 4 || a[2].out != 3 || a[2].outgoing_reads != 5) return 1;
    const auto b = rank_ram_file(s, 1);
    if (b.size() != 1 || b[0].in != 5 || !rank_ram_file(s, 0).empty() ||
        !rank_ram_file({}, 10).empty()) return 2;
    const std::vector<RamFileSample> ties{{3, 10, 0, 5, T::file}, {2, 10, 0, 5, T::file},
                                         {1, 10, 0, 0, T::ram}, {0, 10, 0, 0, T::ram}};
    const auto c = rank_ram_file(ties, 2);
    if (c.size() != 2 || c[0].in != 2 || c[0].out != 0 || c[1].in != 3 || c[1].out != 1) return 3;
    auto next = s;
    next[0].file_reads = 1; next[1].ram_reads = 7;
    next[5].tier = T::gpu;   // changed tier: no longer eligible
    const auto replay = replay_ram_file(a, next);
    if (replay.eligible != 2 || replay.improved != 1 ||
        replay.incoming_reads != 10 || replay.outgoing_reads != 12) return 4;
    if (replay_ram_file(a, {}).eligible != 0) return 5;
    std::puts("ram_file_rank_test OK");
    return 0;
}
