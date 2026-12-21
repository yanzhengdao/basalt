// CPU tests for the prompt planner. No model file or CUDA runtime needed.
#include "prompt_plan.hpp"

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

int main() {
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
