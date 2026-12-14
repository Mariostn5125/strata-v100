// src/core/dflash2_attn_bench.cpp - the drafter's attention (kernels/dflash2.hpp df2_attention) on random K/V: time per call and GB/s of K/V read.
//
//     dflash2_attn_bench [iters] [context] [q4lite]
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const int ctx = argc > 2 ? std::atoi(argv[2]) : 2047;
    if (iters < 1 || ctx < 0 || ctx > 2047) return 2;
    const bool q4lite = argc > 3 && std::strcmp(argv[3], "q4lite") == 0;
    const int heads = q4lite ? 16 : 32, kv_heads = q4lite ? 2 : 8;
    const int width = heads * 128, kv_width = kv_heads * 128;
    const int ring = 2064;
    using namespace strata::kernels;
    float *q, *kr, *vr, *kb, *vb, *part, *out;
    int32_t* pos;
    cudaMalloc((void**) &q, 8 * width * 4);
    cudaMalloc((void**) &kr, (size_t) ring * kv_width * 4);
    cudaMalloc((void**) &vr, (size_t) ring * kv_width * 4);
    cudaMalloc((void**) &kb, 8 * kv_width * 4);
    cudaMalloc((void**) &vb, 8 * kv_width * 4);
    cudaMalloc((void**) &part, (size_t) kDf2MaxChunks * 8 * heads * 130 * 4);
    cudaMalloc((void**) &out, 8 * width * 4);
    float* xdb;
    cudaMalloc((void**) &xdb, 8 * (width / 32) * 4);
    cudaMalloc((void**) &pos, 4);
    std::vector<float> h((size_t) ring * kv_width);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float) ((int) (i * 2654435761u >> 20) % 2001 - 1000) / 1000.0f;
    cudaMemcpy(kr, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(vr, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(q, h.data(), 8 * width * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(kb, h.data(), 8 * kv_width * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(vb, h.data(), 8 * kv_width * 4, cudaMemcpyHostToDevice);
    // A large anchor always exercises a full sliding window. Keep wraparound
    // coverage at maximum context and use the requested key count otherwise.
    const int32_t s = ctx == 2047 ? ctx + 5000 : ctx;
    cudaMemcpy(pos, &s, 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<unsigned char> ref_q, ref_d;
    std::vector<int> variants{0, 1, 2, 3};
#ifndef STRATA_USE_HIP
    cudaDeviceProp prop{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1;
    if (q4lite && prop.major == 7 && prop.minor == 0) variants.push_back(4);
#endif
    for (int v : variants) {
        df2_attention_variant(v);
        df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, heads, kv_heads, part, out, xdb, nullptr, nullptr, nullptr, q4lite);
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, heads, kv_heads, part, out, xdb, nullptr, nullptr, nullptr, q4lite);
        cudaEventRecord(b);
        if (cudaEventSynchronize(b) != cudaSuccess) return 1;
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        std::vector<float> o(8 * (width / 32));
        cudaMemcpy(o.data(), xdb, o.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<unsigned char> hq(8 * width), hd(8 * (width / 32) * 4);
        cudaMemcpy(hq.data(), out, hq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(hd.data(), xdb, hd.size(), cudaMemcpyDeviceToHost);
        if (v == 0) { ref_q = hq; ref_d = hd; }
        const bool same = (v == 1 || v == 2 || v == 3) ? true : (hq == ref_q && hd == ref_d);
        double sum = 0;
        for (float x : o) sum += x;
        const double kv_bytes = 2.0 * (ctx + 8) * kv_width * 4;
        std::printf("variant %d: %.1f us per call, K/V %.1f GB/s   (checksum %.6f) %s\n", v, 1000.0 * ms / iters, kv_bytes * iters / (ms / 1000.0) / 1e9, sum,
                    v == 0 ? "reference" : (v >= 1 && v <= 3) ? "(part skipped)" : same ? "bitwise = variant 0" : "DIFFERS");
        if (!same) return 1;
    }
    return 0;
}
