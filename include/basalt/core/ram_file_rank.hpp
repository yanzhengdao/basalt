#pragma once
// Equal-size RAM/file replacement candidates from observed host blob demand.
// This is a shadow planner: it does not move bytes or predict future routing.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace basalt::core {
enum class RamFileTier { gpu, ram, file };
struct RamFileSample {
    size_t index;
    uint64_t bytes, ram_reads, file_reads;
    RamFileTier tier;
};
struct RamFileMove {
    size_t in, out;
    uint64_t bytes, incoming_reads, outgoing_reads;
};
inline std::vector<RamFileMove> rank_ram_file(const std::vector<RamFileSample>& samples, size_t cap) {
    using List = std::vector<const RamFileSample*>;
    struct Group { List hot, cold; };
    std::map<uint64_t, Group> groups;
    for (const auto& s : samples) {
        if (!s.bytes || s.tier == RamFileTier::gpu) continue;
        if (s.tier == RamFileTier::file && s.file_reads) groups[s.bytes].hot.push_back(&s);
        else if (s.tier == RamFileTier::ram) groups[s.bytes].cold.push_back(&s);
    }
    std::vector<RamFileMove> moves;
    for (auto& [bytes, g] : groups) {
        const auto demand = [](const RamFileSample* s) { return s->ram_reads + s->file_reads; };
        std::sort(g.hot.begin(), g.hot.end(), [&](auto* a, auto* b) {
            return a->file_reads != b->file_reads ? a->file_reads > b->file_reads : a->index < b->index;
        });
        std::sort(g.cold.begin(), g.cold.end(), [&](auto* a, auto* b) {
            return demand(a) != demand(b) ? demand(a) < demand(b) : a->index < b->index;
        });
        for (size_t i = 0; i < std::min(g.hot.size(), g.cold.size()); ++i) {
            const auto* in = g.hot[i];
            const auto* out = g.cold[i];
            // Conservative: count only observed file lookups for the incoming expert,
            // but all observed host lookups for the victim (which may have moved during decode).
            if (in->file_reads <= demand(out)) break;
            moves.push_back({in->index, out->index, bytes, in->file_reads, demand(out)});
        }
    }
    std::sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) {
        const auto da = a.incoming_reads - a.outgoing_reads, db = b.incoming_reads - b.outgoing_reads;
        return da != db ? da > db : a.in < b.in;
    });
    if (moves.size() > cap) moves.resize(cap);
    return moves;
}
// Evaluate the previous request's plan against the next observed request, not the
// counts used to choose it. Eligibility is rechecked against the current placement.
struct RamFileReplay {
    size_t eligible = 0, improved = 0;
    uint64_t incoming_reads = 0, outgoing_reads = 0;
};
inline RamFileReplay replay_ram_file(const std::vector<RamFileMove>& previous,
                                     const std::vector<RamFileSample>& current) {
    RamFileReplay r;
    for (const auto& m : previous) {
        if (m.in >= current.size() || m.out >= current.size()) continue;
        const auto& in = current[m.in];
        const auto& out = current[m.out];
        if (in.index != m.in || out.index != m.out ||
            in.tier != RamFileTier::file || out.tier != RamFileTier::ram ||
            in.bytes != m.bytes || out.bytes != m.bytes) continue;
        const uint64_t cost = out.ram_reads + out.file_reads;
        ++r.eligible;
        r.improved += in.file_reads > cost;
        r.incoming_reads += in.file_reads;
        r.outgoing_reads += cost;
    }
    return r;
}
}  // namespace basalt::core
