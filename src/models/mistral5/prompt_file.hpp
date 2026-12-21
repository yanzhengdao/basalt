// Single-card prompt staging for file-only and pageable RAM experts.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class PromptFile {
public:
    struct Copy {
        uint64_t off, bytes;
        uint8_t* dst;
        const uint8_t* ram = nullptr;  // non-null: stage the resident bytes, not the original pack
    };
    struct Stats {
        uint64_t bytes = 0;
        uint64_t ram_bytes = 0;
        int batches = 0;
        double read_ms = 0, reuse_ms = 0, ram_ms = 0;
    };

    PromptFile() = default;
    PromptFile(const PromptFile&) = delete;
    PromptFile& operator=(const PromptFile&) = delete;
    ~PromptFile();
    // Owned by one PromptPath, on its device and copy stream.
    bool open(const std::string& path, uint64_t slot, std::string& err);
    bool copy(const std::vector<Copy>& jobs, cudaStream_t stream, Stats& stats, std::string& err);
    bool unbuffered() const { return reads_.unbuffered(); }
    uint64_t pinned_bytes() const { return 2 * stride_ * batch_; }

private:
    static constexpr uint64_t kHalfLimit = 32ull << 20;
    uint64_t stride_ = 0, batch_ = 0;
    int next_ = 0;
    uint8_t* host_[2] = {};
    cudaEvent_t done_[2] = {};
    int fd_ = -1;
    core::FileReads reads_;
    std::vector<core::FileReads::Blob> blobs_;
};

}  // namespace basalt::models::mistral5
