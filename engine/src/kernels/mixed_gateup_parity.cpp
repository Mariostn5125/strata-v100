// Standalone CUDA regression for Qwen4 v7. Link to the same strata libraries
// and compile definitions as the program. Use a single device under the lab guard.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace strata::kernels;
using Bytes = std::vector<uint8_t>;
constexpr int H = 2048, FF = 512, N = 37;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc((void**) &p, n * sizeof(T))); }
    Device(const Device&) = delete;
    ~Device() { cudaFree(p); }
    void put(const T* v, size_t n) { check(cudaMemcpy(p, v, n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

// Exact, nonconstant up rows representable in all three formats. Use a
// power-of-two scale, unit subscales and no min. Only the up role changes.
static void exact_up(uint8_t* p, int type) {
    for (int r = 0; r < FF; ++r) {
        for (int k = 0; k < H / 256; ++k) {
            const uint8_t q = 1 + (7*r + 3*k) % 15;
            const uint16_t scale = 0x2000; // 2^-7
            if (type == 12) {
                std::memcpy(p, &scale, 2);
                std::memset(p+2, 0, 2);
                std::memset(p+4, 1, 8);
                std::memset(p+12, 0x11, 4);
                std::memset(p+16, q*17, 128);
                p += 144;
            } else if (type == 14) {
                std::memset(p, q*17, 128);
                std::memset(p+128, 0xaa, 64); // high two bits of 32 + q
                std::memset(p+192, 1, 16);
                std::memcpy(p+208, &scale, 2);
                p += 210;
            } else if (type == 8) {
                for (int i = 0; i < 8; ++i) {
                    std::memcpy(p, &scale, 2);
                    std::memset(p+2, q, 32);
                    p += 34;
                }
            } else throw std::runtime_error("unexpected type");
        }
    }
}

static void test(const std::string& path) {
    std::string err;
    if (!cpu::expert_layout_load(path + "/pack-trunk40", 40, 256, err)) throw std::runtime_error(err);
    const auto& lay = cpu::expert_layout();
    if (lay.version != 7) throw std::runtime_error("need v7");
    std::ifstream file(path + "/trunk40.gguf", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    Device<uint8_t> blob(4u << 20), q(N * H / 32 * 36), iq(N * H / 32 * 36);
    Device<uint8_t> scratch(std::max(native_expert_scratch_bytes(N, FF), native_expert_i8_scratch_bytes(N, 1, FF)));
    Device<float> x(H*N), y(H*N);
    Device<uint16_t> fp16(2*FF*H);
    Device<unsigned long long> ptr(1);
    Device<int32_t> index(N), plan(3);
    const unsigned long long addr = (unsigned long long) blob.p;
    ptr.put(&addr, 1);
    int32_t rows[N], offsets[3] = {0, N, 1};
    for (int t = 0; t < N; ++t) rows[t] = t;
    index.put(rows, N);
    plan.put(offsets, 3);
    std::vector<float> act(H*N);
    for (int i = 0; i < H*N; ++i) act[i] = (float) std::sin(i*0.017 + i%13);
    x.put(act.data(), act.size());
    quantize_q8_1_rows(x.p, N, H, q.p, nullptr);
    native_expert_i8_quantize(x.p, N, H, iq.p, nullptr);
    auto dots = [&](const NativeExpertLayout& L, const Bytes& data) {
        blob.put(data.data(), data.size());
        check(cudaMemset(scratch.p, 0xff, 2*N*FF*sizeof(float)));
        native_expert_set_mode(0, 3);
        native_expert_grouped(L, ptr.p, plan.p, plan.p+2, index.p, index.p, 1, N, q.p, scratch.p, y.p, nullptr);
        native_expert_set_mode(-1, 0);
        std::vector<float> result(2*N*FF);
        check(cudaMemcpy(result.data(), scratch.p, result.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (auto v : result) if (!std::isfinite(v)) throw std::runtime_error("invalid GEMV");
        return result;
    };
    auto gemm = [&](const NativeExpertLayout& L, const Bytes& data) {
        blob.put(data.data(), data.size());
        check(cudaMemset(y.p, 0xff, H*N*sizeof(float)));
        native_expert_i8(L, ptr.p, plan.p, plan.p+2, index.p, index.p, 1, N, iq.p, scratch.p, y.p, nullptr);
        auto result = y.get(H*N);
        for (auto v : result) if (!std::isfinite(v)) throw std::runtime_error("invalid GEMM");
        if (*std::max_element(result.begin(), result.end()) == 0) throw std::runtime_error("empty GEMM");
        return result;
    };
    int tested = 0;
    for (int l = 0; l < 40; ++l) {
        const auto& f = lay.fmt[l];
        if (!f.mixed()) continue;
        const auto L = native_expert_layout(f);
        const auto G = native_expert_layout(f.gu_type, f.d_type, H, FF);
        const auto U = native_expert_layout(f.up_type, f.d_type, H, FF);
        if (L.bytes != f.bytes || L.down_off != f.down_off || L.up_off + U.up_off != L.down_off)
            throw std::runtime_error("stride");
        Bytes actual(L.bytes), g(G.bytes), u(U.bytes);
        const size_t at[] = {0, L.up_off, L.down_off, L.bytes};
        for (int j = 0; j < 3; ++j) {
            const size_t size = at[j+1] - at[j];
            file.seekg(lay.gguf_off[3*l+j] + (17 + 3*l)*size);
            file.read((char*) actual.data()+at[j], size);
        }
        std::copy_n(actual.data(), G.up_off, g.data());
        std::copy_n(actual.data()+L.up_off, U.up_off, u.data()+U.up_off);
        std::copy(actual.begin()+L.down_off, actual.end(), g.begin()+G.down_off);
        auto a = dots(L, actual), b = dots(G, g), c = dots(U, u);
        if (std::memcmp(a.data(), b.data(), N*FF*sizeof(float)) ||
            std::memcmp(a.data()+N*FF, c.data()+N*FF, N*FF*sizeof(float)))
            throw std::runtime_error("mixed GEMV differs from independent homogeneous calls");
        blob.put(actual.data(), actual.size());
        iq_dequant_gu_mixed_f16(f.gu_type, f.up_type, blob.p, blob.p+L.up_off, FF, H, fp16.p, nullptr);
        auto both = fp16.get(2*FF*H);
        for (int role = 0; role < 2; ++role) {
            iq_dequant_f16(role ? f.up_type : f.gu_type, blob.p+(role ? L.up_off : 0), H*FF, fp16.p, nullptr);
            auto plain = fp16.get(H*FF);
            for (int r = 0; r < FF; ++r)
                if (std::memcmp(both.data()+(2*r+role)*H, plain.data()+r*H, H*sizeof(uint16_t)))
                    throw std::runtime_error("mixed FP16 interleave");
        }
        exact_up(actual.data()+L.up_off, f.up_type);
        exact_up(g.data()+G.up_off, f.gu_type);
        const auto m = gemm(L, actual), h = gemm(G, g);
        if (std::memcmp(m.data(), h.data(), H*N*sizeof(float))) {
            double e = 0, norm = 0;
            for (size_t j=0; j<m.size(); ++j) { e += std::pow(m[j]-h[j], 2); norm += h[j]*h[j]; }
            throw std::runtime_error("mixed GEMM discrepancy at " + std::to_string(l) +
                                     " relative L2 " + std::to_string(std::sqrt(e/norm)));
        }
        std::printf("layer %d %d/%d/%d GEMV, FP16 rows, int8 GEMM exact\n", l, f.gu_type, f.up_type, f.d_type);
        ++tested;
    }
    if (tested != 11) throw std::runtime_error("expected 11 mixed layers");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    setenv("STRATA_I8_TM", "2", 1);
    setenv("STRATA_I8_N8", "1", 1);
    try { test(argv[1]); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
