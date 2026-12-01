#pragma once

#include <atomic>

namespace basalt::kernels::cpu::detail {

// An append-only completion order for one native expert batch. Only the final
// gate/up task of each expert publishes, AFTER quantizing its intermediate.
// CAS the slot itself, not a separately reserved index: a preempted publisher
// cannot leave an empty hole in front of already-ready experts.
template <int Capacity>
class ReadyOrder {
public:
    void reset(int n) {
        for (int i = 0; i < n; ++i) slots_[i].store(-1, std::memory_order_relaxed);
    }
    bool publish(int expert, int n) {
        for (int i = 0; i < n; ++i) {
            if (slots_[i].load(std::memory_order_relaxed) >= 0) continue;
            int empty = -1;
            if (slots_[i].compare_exchange_strong(empty, expert, std::memory_order_release,
                                                   std::memory_order_relaxed))
                return true;
        }
        return false;   // more publications than experts is a protocol error
    }
    int at(int i) const { return slots_[i].load(std::memory_order_acquire); }

private:
    std::atomic<int> slots_[Capacity]{};
};

}  // namespace basalt::kernels::cpu::detail
