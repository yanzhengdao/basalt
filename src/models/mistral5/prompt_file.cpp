// Fill one host batch while the preceding one moves to the expert staging slots.
#include "models/mistral5/prompt_file.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace basalt::models::mistral5 {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
}  // namespace

PromptFile::~PromptFile() {
    if (fd_ >= 0) platform::close_fd(fd_);   // every start has already been waited for
    for (int i = 0; i < 2; ++i) {
        if (done_[i]) {
            cudaEventSynchronize(done_[i]);
            cudaEventDestroy(done_[i]);
        }
        if (host_[i]) cudaFreeHost(host_[i]);
    }
}

bool PromptFile::open(const std::string& path, uint64_t slot, std::string& err) {
    constexpr uint64_t align = platform::DirectFile::alignment();
    if (!slot || slot > kHalfLimit || path.empty() || stride_) {
        err = "invalid prompt file staging geometry or descriptor";
        return false;
    }
    stride_ = (slot + align - 1) / align * align;
    batch_ = std::min<uint64_t>(8, kHalfLimit / stride_);
    // FileReads also reserves 32 aligned pieces plus alignment padding.
    bool known = false;
    const uint64_t room = platform::ram_budget(&known);
    if (known && room < pinned_bytes() + (33ull << 20)) {
        err = "insufficient RAM above the reserve";
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        cudaError_t rc = cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming);
        if (rc == cudaSuccess) rc = cudaMallocHost((void**) &host_[i], (size_t) (batch_ * stride_));
        if (rc != cudaSuccess) {
            cudaGetLastError();
            err = std::string("cannot allocate prompt file staging: ") + cudaGetErrorString(rc);
            return false;
        }
    }
    blobs_.reserve((size_t) batch_);
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) {
        err = "cannot open the prompt experts file";
        return false;
    }
    return reads_.open(path, fd_, err);
}

bool PromptFile::copy(const std::vector<Copy>& jobs, cudaStream_t stream, Stats& stats, std::string& err) {
    if (!reads_.is_open()) {
        err = "prompt file reader is closed";
        return false;
    }
    for (size_t i = 0; i < jobs.size();) {
        const int h = next_;
        const auto reuse = Clock::now();
        const cudaError_t wait = cudaEventSynchronize(done_[h]);   // a new event is complete
        if (wait != cudaSuccess) {
            err = std::string("waiting for prompt file staging: ") + cudaGetErrorString(wait);
            return false;
        }
        stats.reuse_ms += elapsed(reuse);
        const size_t n = std::min((size_t) batch_, jobs.size() - i);
        blobs_.clear();
        for (size_t j = 0; j < n; ++j) {
            const Copy& job = jobs[i + j];
            if (!job.bytes || job.bytes > stride_ || !job.dst || (!job.ram && job.off > UINT64_MAX - job.bytes)) {
                err = "invalid expert in prompt file batch";
                return false;
            }
            if (!job.ram) blobs_.push_back({job.off, job.bytes, host_[h] + j * stride_});
        }
        if (!blobs_.empty()) reads_.start(blobs_);
        if (blobs_.size() != n) {
            const auto ram = Clock::now();
            for (size_t j = 0; j < n; ++j) {
                const Copy& job = jobs[i + j];
                if (job.ram) std::memcpy(host_[h] + j * stride_, job.ram, (size_t) job.bytes);
            }
            stats.ram_ms += elapsed(ram);
        }
        if (!blobs_.empty()) {
            const auto waiting = Clock::now();
            if (!reads_.wait(err)) return false;
            stats.read_ms += elapsed(waiting);
            ++stats.batches;
        }
        cudaError_t rc = cudaSuccess;
        for (size_t j = 0; j < n; ++j) {
            const Copy& job = jobs[i + j];
            rc = cudaMemcpyAsync(job.dst, host_[h] + j * stride_, (size_t) job.bytes, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess) break;
            if (job.ram) stats.ram_bytes += job.bytes;
            else stats.bytes += job.bytes;
        }
        if (rc == cudaSuccess) rc = cudaEventRecord(done_[h], stream);
        if (rc != cudaSuccess) {
            // A partial batch may be using this half without a completion event.
            cudaStreamSynchronize(stream);
            err = std::string("copying prompt file batch: ") + cudaGetErrorString(rc);
            return false;
        }
        next_ ^= 1;
        i += n;
    }
    return true;
}

}  // namespace basalt::models::mistral5
