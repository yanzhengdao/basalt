// The transfer alone: reorder file blobs, reuse both halves, and check bytes on the device.
#include "models/mistral5/prompt_file.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <random>

namespace {
using basalt::models::mistral5::PromptFile;
constexpr size_t kSlot = (1u << 20) + 256, kCount = 19;

bool exercise(const std::string& path, const std::vector<uint8_t>& data, uint8_t* dev, cudaStream_t stream, std::string& err) {
    const uint64_t reserve = basalt::platform::ram_reserve();
    basalt::platform::set_ram_reserve(UINT64_MAX);
    bool known = false;
    basalt::platform::ram_budget(&known);
    PromptFile low;
    const bool refused = !low.open(path, kSlot, err);
    basalt::platform::set_ram_reserve(reserve);
    if (known && !refused) return false;
    err.clear();
    PromptFile reader;
    if (!reader.open(path, kSlot, err) || reader.pinned_bytes() > (64ull << 20)) return false;
    PromptFile::Stats stats;
    std::vector<uint8_t> result(kSlot * kCount);
    for (size_t round = 0; round < 3; ++round) {
        std::vector<PromptFile::Copy> jobs;
        for (size_t i = 0; i < kCount; ++i) {
            const size_t index = (i * 7 + round) % kCount;
            jobs.push_back({13 + index * kSlot, kSlot, dev + i * kSlot});
        }
        if (!reader.copy(jobs, stream, stats, err) ||
            cudaMemcpyAsync(result.data(), dev, result.size(), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            return false;
        for (size_t i = 0; i < kCount; ++i)
            if (std::memcmp(result.data() + i * kSlot, data.data() + jobs[i].off, kSlot)) return false;
    }
    if (stats.batches != 9 || stats.bytes != 3 * result.size()) return false;
    // Resident bytes can differ from the pack after load-time layout conversion. Mix them with
    // real file reads, then use a RAM-only pass. Invalid file offsets must never be dereferenced.
    std::vector<uint8_t> resident(result.size());
    for (size_t i = 0; i < resident.size(); ++i)
        resident[i] = data[13 + i] ^ 0xff;
    for (bool all_ram : {false, true}) {
        PromptFile::Stats mixed;
        std::vector<PromptFile::Copy> jobs;
        uint64_t file_bytes = 0, ram_bytes = 0;
        for (size_t i = 0; i < kCount; ++i) {
            const size_t index = (i * 7 + 1) % kCount;
            if (all_ram || i % 2 == 0) {
                jobs.push_back({UINT64_MAX, kSlot, dev + i * kSlot, resident.data() + index * kSlot});
                ram_bytes += kSlot;
            } else {
                jobs.push_back({13 + index * kSlot, kSlot, dev + i * kSlot});
                file_bytes += kSlot;
            }
        }
        if (!reader.copy(jobs, stream, mixed, err) ||
            cudaMemcpyAsync(result.data(), dev, result.size(), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess || mixed.bytes != file_bytes || mixed.ram_bytes != ram_bytes ||
            (all_ram && mixed.batches != 0))
            return false;
        for (size_t i = 0; i < kCount; ++i) {
            const auto& job = jobs[i];
            if (std::memcmp(result.data() + i * kSlot, job.ram ? job.ram : data.data() + job.off, kSlot))
                return false;
        }
    }
    if (reader.copy({{0, kSlot * 2, dev}}, stream, stats, err)) return false;
    err.clear();
    if (reader.copy({{data.size() - 10, 20, dev}}, stream, stats, err)) return false;
    err.clear();
    return reader.copy({{0, 4096, dev}}, stream, stats, err) &&
           cudaMemcpyAsync(result.data(), dev, 4096, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
           cudaStreamSynchronize(stream) == cudaSuccess && !std::memcmp(result.data(), data.data(), 4096);
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    std::mt19937 rng(171);
    std::vector<uint8_t> data(13 + kCount * kSlot);
    for (auto& v : data) v = (uint8_t) rng();
    const std::string path = "mistral5_prompt_file_test.bin";
    std::FILE* f = basalt::platform::open_file_utf8(path, "wbx");
    if (!f) return 1;
    const bool written = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    uint8_t* dev = nullptr;
    cudaStream_t stream = nullptr;
    std::string err;
    const bool ok = written && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaMalloc((void**) &dev, kCount * kSlot) == cudaSuccess && exercise(path, data, dev, stream, err);
    if (stream) cudaStreamDestroy(stream);
    if (dev) cudaFree(dev);
    basalt::platform::remove_file(path);
    if (!ok) basalt::log::error("basalt mistral5", "prompt file test failed: %s", err.c_str());
    return ok ? 0 : 1;
}
