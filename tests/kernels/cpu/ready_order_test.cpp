#include "basalt/kernels/cpu/ready_order.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

using basalt::kernels::cpu::detail::ReadyOrder;

int main() {
    constexpr int capacity = 96;
    ReadyOrder<capacity> order;
    for (int round = 0; round < 120; ++round) {
        const int n = round % 2 == 0 ? capacity : 1 + round % 23;
        order.reset(n);
        std::atomic<int> next{0};
        std::atomic<bool> failed{false};
        std::vector<int> payload((size_t) n, -1);
        std::vector<int> received((size_t) n, -1);
        std::vector<std::thread> writers;
        for (int w = 0; w < 8; ++w) writers.emplace_back([&] {
            for (;;) {
                const int k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= n) return;
                const int e = n - 1 - k;
                if ((e + round) % 7 == 0) std::this_thread::yield();
                payload[(size_t) e] = e + round;
                if (!order.publish(e, n)) failed.store(true);
            }
        });
        // Read concurrently; the acquire must see the payload written before each release.
        for (int i = 0; i < n; ++i) {
            int e = -1;
            while ((e = order.at(i)) < 0 && !failed.load()) std::this_thread::yield();
            if (e < 0 || e >= n || payload[(size_t) e] != e + round) {
                failed.store(true);
                break;
            }
            received[(size_t) i] = e;
        }
        for (auto& t : writers) t.join();
        std::sort(received.begin(), received.end());
        for (int i = 0; i < n; ++i) if (received[(size_t) i] != i) failed.store(true);
        if (failed.load() || order.publish(n, n)) {
            std::fprintf(stderr, "ready_order_test failed at round %d\n", round);
            return 1;
        }
    }
    std::puts("ready_order_test: all 120 batches passed");
    return 0;
}
