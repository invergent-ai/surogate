// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Chunked-sequence causal convolution backward with the FP32 tail carry (ops/mamba_conv1d.cpp): the windows run
// last to first, each on its extended input (the previous window's last kernel-1 inputs, then its own), and hand the
// gradient with respect to those tail inputs to the previous window in FP32. Checked against a double-precision
// reference of the whole sequence: the carry itself to FP32 accuracy, every input gradient within one BF16 rounding
// of the reference (the in-window part is rounded once by the backward kernel, the carry is added with one more
// rounding), the interior columns as the unchunked kernel gives them.

#include <catch2/catch_test_macros.hpp>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "kernels/kernels.h"
#include "utilities/tensor.h"

namespace {

void require_cuda(cudaError_t status) { REQUIRE(status == cudaSuccess); }

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

struct DeviceTensor {
    Tensor tensor;
    DeviceTensor(ETensorDType dtype, std::vector<long> shape) {
        long count = 1;
        for (long n : shape) count *= n;
        void* data = nullptr;
        require_cuda(cudaMalloc(&data, count * get_dtype_size(dtype)));
        tensor = Tensor::from_pointer(static_cast<std::byte*>(data), 0, dtype, shape);
        require_cuda(cudaMemset(data, 0, tensor.bytes()));
    }
    ~DeviceTensor() { cudaFree(tensor.Data); }
    void put(const std::vector<nv_bfloat16>& values) {
        REQUIRE(values.size() * sizeof(nv_bfloat16) == tensor.bytes());
        require_cuda(cudaMemcpy(tensor.Data, values.data(), tensor.bytes(), cudaMemcpyHostToDevice));
    }
    std::vector<nv_bfloat16> get_bf16() {
        std::vector<nv_bfloat16> result(tensor.nelem());
        require_cuda(cudaMemcpy(result.data(), tensor.Data, tensor.bytes(), cudaMemcpyDeviceToHost));
        return result;
    }
};

// Deterministic values in [-scale, scale), rounded to BF16.
std::vector<nv_bfloat16> values(std::size_t n, std::uint32_t seed, float scale) {
    std::vector<nv_bfloat16> out(n);
    std::uint32_t state = seed;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = nv_bfloat16(scale * (static_cast<float>(state >> 8) / 8388608.0f - 1.0f));
    }
    return out;
}

double f(nv_bfloat16 v) { return static_cast<double>(static_cast<float>(v)); }

// One BF16 rounding step at the magnitude of v (the spacing of the BF16 values around it).
double bf16_ulp(double v) {
    const double a = std::max(std::fabs(v), 1e-30);
    return std::ldexp(1.0, std::ilogb(a) - 7);
}

}  // namespace

TEST_CASE("Chunked causal convolution backward carries the tail gradient in FP32", "[kernels][conv-chunk-carry]") {
    if (!have_gpu()) SKIP("CUDA device required");
    constexpr int C = 48, K = 4, KM1 = K - 1, WIN = 16, CHUNKS = 4, TOTAL = WIN * CHUNKS;
    for (bool silu : {true, false}) {
        const auto x = values(static_cast<std::size_t>(C) * TOTAL, 11u, 2.0f);
        const auto w = values(static_cast<std::size_t>(C) * K, 23u, 0.8f);
        const auto dout = values(static_cast<std::size_t>(C) * TOTAL, 37u, 1.0f);

        // Double-precision reference of the whole sequence: y[t] = sum_j w[j] x[t - K + 1 + j],
        // g[t] = dout[t] * act'(y[t]), dx[s] = sum_j w[j] g[s + K - 1 - j].
        std::vector<double> ref(static_cast<std::size_t>(C) * TOTAL, 0.0);
        for (int c = 0; c < C; ++c) {
            std::vector<double> g(TOTAL);
            for (int t = 0; t < TOTAL; ++t) {
                double y = 0.0;
                for (int j = 0; j < K; ++j) {
                    const int src = t - K + 1 + j;
                    if (src >= 0) y += f(w[c * K + j]) * f(x[c * TOTAL + src]);
                }
                double d = f(dout[c * TOTAL + t]);
                if (silu) {
                    const double s = 1.0 / (1.0 + std::exp(-y));
                    d = d * s * (1.0 + y * (1.0 - s));
                }
                g[t] = d;
            }
            for (int s = 0; s < TOTAL; ++s) {
                double acc = 0.0;
                for (int j = 0; j < K; ++j) {
                    const int dst = s + K - 1 - j;
                    if (dst < TOTAL) acc += f(w[c * K + j]) * g[dst];
                }
                ref[c * TOTAL + s] = acc;
            }
        }

        DeviceTensor weight(ETensorDType::BF16, {C, K});
        weight.put(w);
        DeviceTensor dweight(ETensorDType::FP32, {C, K});

        // Unchunked kernel: the interior reference for the chunked result.
        DeviceTensor x_full(ETensorDType::BF16, {1, C, TOTAL}), dout_full(ETensorDType::BF16, {1, C, TOTAL}),
            dx_full(ETensorDType::BF16, {1, C, TOTAL});
        x_full.put(x);
        dout_full.put(dout);
        mamba_causal_conv1d_backward(dx_full.tensor, dweight.tensor, nullptr, x_full.tensor, weight.tensor,
                                     dout_full.tensor, 1, TOTAL, C, K, silu, nullptr);
        require_cuda(cudaDeviceSynchronize());
        const auto unchunked = dx_full.get_bf16();

        // Chunked, last window first, as ops/mamba_conv1d.cpp runs it.
        float* carry = nullptr;
        require_cuda(cudaMalloc(&carry, sizeof(float) * C * KM1));
        require_cuda(cudaMemset(carry, 0, sizeof(float) * C * KM1));
        std::vector<nv_bfloat16> chunked(static_cast<std::size_t>(C) * TOTAL);
        std::vector<std::vector<float>> carries(CHUNKS, std::vector<float>(C * KM1));
        for (int win = CHUNKS - 1; win >= 0; --win) {
            const int p0 = win * WIN, L = WIN + KM1;
            std::vector<nv_bfloat16> xe(static_cast<std::size_t>(C) * L), de(static_cast<std::size_t>(C) * L);
            for (int c = 0; c < C; ++c) {
                for (int i = 0; i < L; ++i) {
                    const int src = p0 - KM1 + i;
                    xe[c * L + i] = src >= 0 ? x[c * TOTAL + src] : nv_bfloat16(0.0f);
                    de[c * L + i] = i >= KM1 ? dout[c * TOTAL + src] : nv_bfloat16(0.0f);
                }
            }
            DeviceTensor x_ext(ETensorDType::BF16, {1, C, L}), dout_ext(ETensorDType::BF16, {1, C, L}),
                dx_ext(ETensorDType::BF16, {1, C, L}), dx(ETensorDType::BF16, {1, C, WIN});
            x_ext.put(xe);
            dout_ext.put(de);
            mamba_causal_conv1d_backward(dx_ext.tensor, dweight.tensor, nullptr, x_ext.tensor, weight.tensor,
                                         dout_ext.tensor, 1, L, C, K, silu, nullptr);
            require_cuda(cudaMemcpy2D(dx.tensor.Data, WIN * sizeof(nv_bfloat16),
                                      dx_ext.tensor.Data + KM1 * sizeof(nv_bfloat16), L * sizeof(nv_bfloat16),
                                      WIN * sizeof(nv_bfloat16), C, cudaMemcpyDeviceToDevice));
            mamba_conv1d_chunk_add_carry(dx.tensor, carry, 1, WIN, C, K, nullptr);
            mamba_conv1d_chunk_tail_grad(carry, x_ext.tensor, weight.tensor, dout_ext.tensor, 1, L, C, K, silu,
                                         nullptr);
            require_cuda(cudaDeviceSynchronize());
            require_cuda(cudaMemcpy(carries[win].data(), carry, sizeof(float) * C * KM1, cudaMemcpyDeviceToHost));
            const auto got = dx.get_bf16();
            for (int c = 0; c < C; ++c)
                for (int i = 0; i < WIN; ++i) chunked[c * TOTAL + p0 + i] = got[c * WIN + i];
        }
        cudaFree(carry);

        // The carry window w hands back is the part of the reference input gradient at positions p0-K+1..p0-1 that
        // comes from this window's outputs (positions >= p0), computed in double here.
        std::vector<double> carry_ref(static_cast<std::size_t>(C) * TOTAL, 0.0);  // by position; 0 = no carry
        for (int win = 1; win < CHUNKS; ++win) {
            const int p0 = win * WIN;
            for (int c = 0; c < C; ++c) {
                for (int s = 0; s < KM1; ++s) {
                    const int pos = p0 - KM1 + s;
                    double acc = 0.0;
                    for (int j = 0; j < K; ++j) {
                        const int dst = pos + K - 1 - j;
                        if (dst < p0 || dst >= TOTAL) continue;
                        double y = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const int src = dst - K + 1 + k;
                            if (src >= 0) y += f(w[c * K + k]) * f(x[c * TOTAL + src]);
                        }
                        double d = f(dout[c * TOTAL + dst]);
                        if (silu) {
                            const double sg = 1.0 / (1.0 + std::exp(-y));
                            d = d * sg * (1.0 + y * (1.0 - sg));
                        }
                        acc += f(w[c * K + j]) * d;
                    }
                    const double got = carries[win][c * KM1 + s];
                    REQUIRE(std::fabs(got - acc) <= 1e-5 * (1.0 + std::fabs(acc)));
                    carry_ref[c * TOTAL + pos] = acc;
                }
            }
        }

        // A column that receives a carry is round(round(in-window part) + carry): within half a BF16 step of the
        // in-window part plus half a step of the result (plus FP32 noise). Every other column carries no
        // contribution from a later window and equals the unchunked kernel's value.
        for (int c = 0; c < C; ++c) {
            for (int t = 0; t < TOTAL; ++t) {
                const double r = ref[c * TOTAL + t];
                const double got = f(chunked[c * TOTAL + t]);
                const bool receives_carry = (t % WIN) >= WIN - KM1 && t < TOTAL - KM1;
                if (receives_carry) {
                    const double in_window = r - carry_ref[c * TOTAL + t];
                    REQUIRE(std::fabs(got - r) <= 0.51 * (bf16_ulp(in_window) + bf16_ulp(r)) + 1e-6);
                } else {
                    REQUIRE(got == f(unchunked[c * TOTAL + t]));
                    REQUIRE(std::fabs(got - r) <= 0.51 * bf16_ulp(r) + 1e-6);
                }
            }
        }
    }
}
