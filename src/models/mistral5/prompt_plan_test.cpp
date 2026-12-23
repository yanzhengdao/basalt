// CPU tests for the prompt planner. No model file or CUDA runtime needed.
#include "prompt_plan.hpp"
#include "residency.hpp"
#include <map>

using namespace basalt::models::mistral5::prompt_plan;

static_assert(!valid_cap(0) && !valid_cap(511) && !valid_cap(513) && !valid_cap(4608));
static_assert(valid_cap(512) && valid_cap(2048) && valid_cap(4096));
static_assert(extras(321, 512, 3, true) == 0);
static_assert(extras(2048, 2048, 3, true) == 0);
static_assert(extras(2049, 2048, 3, true) == 1);
static_assert(extras(11376, 2048, 3, true) == 5);
static_assert(extras(11803, 2048, 3, true) == 5);
static_assert(extras(11376, 1024, 3, true) == 7);
static_assert(extras(49152, 2048, 3, true) == 7);
static_assert(retry(5, false) == 0 && retry(5, true) == 4 && retry(0, true) == 0);
static_assert(after_shrink(2, 1, false) == 1 && after_shrink(5, 1, true) == 5);
static_assert(after_shrink(0, 2, false) == 2 && after_shrink(0, 2, true) == 0);
static_assert(prefer_narrow(11376, 2048, 2, 1024, 8, 100, 100));
static_assert(!prefer_narrow(11376, 2048, 2, 1024, 8, 99, 100));
static_assert(!prefer_narrow(4096, 2048, 2, 1024, 4, 100, 100));

static_assert(graph_trim_allowed(true, 1, 0, false, true, false));
static_assert(!graph_trim_allowed(false, 1, 0, false, true, false));
static_assert(!graph_trim_allowed(true, 2, 0, false, true, false));
static_assert(!graph_trim_allowed(true, 1, 32, false, true, false));
static_assert(!graph_trim_allowed(true, 1, 0, true, true, false));
static_assert(!graph_trim_allowed(true, 1, 0, false, false, false));
static_assert(!graph_trim_allowed(true, 1, 0, false, true, true));

int main() {
    if (diagnostic_graphs()) return 5;
    constexpr uint64_t k = 32768, old = 16384, next = 65536;
    using namespace basalt::models::mistral5;
    const auto keep_partial = single_window_graph_key(k, false, 2, 8);
    const auto keep_full = single_window_graph_key(k, true, 2, 8);
    const auto keep_narrow = single_window_graph_key(k, false, 2, 8, 2);
    std::map<uint64_t, int> target{{keep_partial, 1}, {keep_full, 2}, {keep_narrow, 5},
        {single_window_graph_key(old, true, 2, 8), 3}, {single_window_graph_key(next, false, 0, 1), 4}};
    const auto keep_draft_gpu = draft_graph_key(k, 4, false);
    const auto keep_draft_ram = draft_graph_key(k, 4, true);
    std::map<uint64_t, int> draft{{keep_draft_gpu, 1}, {keep_draft_ram, 2}, {draft_graph_key(old, 4, true), 3}};
    if (stale_graph_count(target, single_window_graph_keys, k) != 2 || erase_stale_graphs(target, single_window_graph_keys, k) != 2 ||
        target.size() != 3 || !target.count(keep_partial) || !target.count(keep_full) || !target.count(keep_narrow)) return 6;
    if (stale_graph_count(draft, draft_graph_keys, k) != 1 || erase_stale_graphs(draft, draft_graph_keys, k) != 1 ||
        draft.size() != 2 || !draft.count(keep_draft_gpu) || !draft.count(keep_draft_ram)) return 7;
    if (erase_stale_graphs(target, single_window_graph_keys, k) || erase_stale_graphs(draft, draft_graph_keys, k)) return 8;

    using P = ShortPrefill::Path;
    ShortPrefill short_read;
    if (diagnostic_short() || ShortPrefill::eligible(63, 1000, 1024, 1024) ||
        ShortPrefill::eligible(321, 0, 1024, 1024) ||
        ShortPrefill::eligible(321, 1000, 1024, 2048) ||
        ShortPrefill::eligible(1025, 1000, 2048, 2048) ||
        !ShortPrefill::eligible(321, 1000, 2048, 2048)) return 9;
    if (short_read.choose(362, 320) != P::Stock) return 10;
    short_read.observe(300, 3000, true);
    short_read.observe(362, 4600, false);
    if (short_read.choose(320, 320) != P::Stock || short_read.choose(362, 320) != P::Windows) return 11;
    for (int i = 1; i < ShortPrefill::kMaxForced; ++i)
        if (short_read.choose(362, 320) != P::Windows) return 12;
    if (short_read.choose(362, 320) != P::Probe) return 13;
    short_read.observe(362, 1500, false);
    if (short_read.choose(362, 320) != P::Stock) return 14;
    short_read.observe(500, 12000, false);
    if (short_read.choose(500, 320) != P::Windows || short_read.choose(1025, 320) != P::Stock) return 15;
    short_read.observe(500, -1, false);
    if (short_read.chunk_ms != 12000 || short_read.chunk_estimate(250) != 6000) return 16;
    short_read.observe(300, 6000, true);
    if (short_read.window_ms_per_row != 12.5) return 17;
    ShortPrefill other_bucket;
    if (other_bucket.choose(500, 320) != P::Stock) return 18;

    if (diagnostic_cap() != 0) return 1;
    for (int rows = 321; rows <= 3 * 16384; ++rows) {
        for (int width = 512; width <= 16384; width += 512) {
            const int chunks = (rows + width - 1) / width;
            if (extras(rows, width, 3, false) != std::min(3, chunks) - 1) return 2;
            const int extra = extras(rows, width, 3, true);
            if (extra != std::min(8, chunks) - 1) return 3;
            for (int n = extra; n > 0; --n)
                if (retry(n, true) != n - 1) return 4;
        }
    }
    return 0;
}
