#pragma once
// Experimental one-card Volta path. Host staging contains a row directory
// followed by the misses. On a hit the GPU reads the original FP32 values.
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#define STRATA_PLE_HOT_TRIAL 1
#include "strata/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <vector>

namespace strata::kernels::hot {
void land(const float* cache, const float* packet, float* dst, int rows, void* stream);
struct Cache {
    std::unordered_map<uint32_t, uint32_t> slots;
    float* device = nullptr;
    PleTable* table = nullptr;
    std::atomic<uint64_t> asks[2]{}, hits[2]{};
    Cache() = default;
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    ~Cache() { if (device) cudaFree(device); }

    bool init(PleTable& t, const char* profile, int mib, std::string& err) {
        const auto start = std::chrono::steady_clock::now();
        if (!profile || t.mode() != PleIo::Mmap || t.locked() || (mib != 256 && mib != 512 && mib != 1024)) {
            err = "need unlocked mmap, a ranked profile and a 256, 512 or 1024 MiB budget";
            return false;
        }
        constexpr size_t stride = PLE_HEAD_DIM * sizeof(float);
        const size_t n = ((size_t)mib << 20) / stride;
        std::vector<uint32_t> ids(n);
        std::ifstream input(profile, std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(ids.data()), n * sizeof(uint32_t))) {
            err = "missing or short row profile";
            return false;
        }
        std::sort(ids.begin(), ids.end());
        if (ids.back() >= t.rows() || std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
            err = "out-of-range or duplicate row in profile";
            return false;
        }
        if (cudaMalloc(&device, n * stride) != cudaSuccess) {
            err = "could not allocate PLE row cache";
            return false;
        }
        table = &t;
        slots.reserve(n);
        for (size_t i = 0; i < n; ++i) slots.emplace(ids[i], uint32_t(i));
        // Reuse the exact decoder for every format. Only a small staging block
        // is live on the CPU, and sorted reads reduce random IO at startup.
        constexpr size_t block = 16384;
        ids.resize((n + PLE_N_HEADS - 1) / PLE_N_HEADS * PLE_N_HEADS, UINT32_MAX);
        std::vector<float> tmp(block * PLE_HEAD_DIM);
        for (size_t i = 0; i < n; i += block) {
            const size_t count = std::min(n - i, block);
            if (!t.gather_batch(ids.data() + i, (count + PLE_N_HEADS - 1) / PLE_N_HEADS, tmp.data(), err)) return false;
            if (cudaMemcpy(device + i * PLE_HEAD_DIM, tmp.data(), count * stride, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "row cache upload failed";
                return false;
            }
        }
        std::fprintf(stderr, "PLE VRAM: %zu FP32 rows, %zu bytes, preload %.3f s\n", n, n * stride,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return true;
    }

    bool stage(const uint32_t* ids, size_t nt, float* packet, bool prefill, std::string& err) {
        const size_t n = nt * PLE_N_HEADS;
        // The extra 16 uint32 entries per token are reserved by both callers.
        auto* dir = reinterpret_cast<uint32_t*>(packet);
        thread_local std::vector<uint32_t> cold;
        cold.clear();
        cold.reserve(n);
        const auto& map = slots;
        for (size_t i = 0; i < n; ++i) {
            const auto it = map.find(ids[i]);
            if (it != map.end()) dir[i] = 0x80000000u | it->second;
            else { dir[i] = uint32_t(cold.size()); cold.push_back(ids[i]); }
        }
        const uint64_t count = n - cold.size();
        const auto a = asks[prefill].fetch_add(n, std::memory_order_relaxed) + n;
        const auto h = hits[prefill].fetch_add(count, std::memory_order_relaxed) + count;
        if (prefill || (a & 4095) < n)
            std::fprintf(stderr, "PLE hits %s: %llu/%llu\n", prefill ? "prompt" : "verify",
                         (unsigned long long) h, (unsigned long long) a);
        if (cold.empty()) return true;
        cold.resize((cold.size() + PLE_N_HEADS - 1) / PLE_N_HEADS * PLE_N_HEADS, UINT32_MAX);
        return table->gather_batch(cold.data(), cold.size() / PLE_N_HEADS, packet + n, err);
    }
};
// Published before prefill/graph creation and reset after the engine stops.
inline Cache* active = nullptr;
struct Owner {
    Cache rows;
    ~Owner() { if (active == &rows) active = nullptr; }
};
inline bool gather(PleTable* t, const uint32_t* ids, size_t nt, float* out, std::string& err) {
    return active ? active->stage(ids, nt, out, false, err) : t->gather_batch(ids, nt, out, err);
}
}
#endif
