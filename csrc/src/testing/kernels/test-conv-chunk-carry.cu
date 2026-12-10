// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Chunked-sequence causal convolution backward with the FP32 tail carry (ops/mamba_conv1d.cpp): the windows run
// last to first, each on its extended input (the previous window's last kernel-1 inputs, then its own), and hand the
// gradient with respect to those tail inputs to the previous window in FP32. Checked against a double-precision
// reference of the whole sequence: the carry itself to FP32 accuracy, every input gradient within the storage
// rounding of the reference (once for the in-window part, once more where the carry is added) plus the FP32
// arithmetic of the kernels (tap chain, exp, sigmoid; relative to the magnitude of the summed terms), the other
// columns exactly as the unchunked kernel gives them. The tail kernel ignores the output gradients of the previous
// window's columns.
//
// The chunked emulation below follows the op's call sequence in dispatch_mamba_conv1d_backward (chunk path): the
// backward kernel on the extended window, the copy of its last T columns, mamba_conv1d_chunk_add_carry with the
// incoming carry, then mamba_conv1d_chunk_tail_grad overwriting the carry with this window's. A change of that order
// or of the extended length there has to be mirrored here.

#include <catch2/catch_test_macros.hpp>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "kernels/kernels.h"
#include "utilities/tensor.h"

namespace {

void require_cuda(cudaError_t status) { REQUIRE(status == cudaSuccess); }

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T> constexpr ETensorDType dtype_of();
template <> constexpr ETensorDType dtype_of<nv_bfloat16>() { return ETensorDType::BF16; }
template <> constexpr ETensorDType dtype_of<float>() { return ETensorDType::FP32; }

double to_double(nv_bfloat16 v) { return static_cast<double>(static_cast<float>(v)); }
double to_double(float v) { return static_cast<double>(v); }

// One rounding step of the element type at the magnitude of v (the spacing of representable values around it).
template <typename T> double step_at(double v) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>, "BF16 or FP32");
    const double a = std::max(std::fabs(v), 1e-30);
    constexpr int mantissa = std::is_same_v<T, float> ? 23 : 7;
    return std::ldexp(1.0, std::ilogb(a) - mantissa);
}

template <typename T>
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
    void put(const std::vector<T>& values) {
        REQUIRE(values.size() * sizeof(T) == tensor.bytes());
        require_cuda(cudaMemcpy(tensor.Data, values.data(), tensor.bytes(), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() {
        std::vector<T> result(tensor.nelem());
        require_cuda(cudaMemcpy(result.data(), tensor.Data, tensor.bytes(), cudaMemcpyDeviceToHost));
        return result;
    }
};

// Deterministic values in [-scale, scale), stored in T.
template <typename T> std::vector<T> values(std::size_t n, std::uint32_t seed, float scale) {
    std::vector<T> out(n);
    std::uint32_t state = seed;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = T(scale * (static_cast<float>(state >> 8) / 8388608.0f - 1.0f));
    }
    return out;
}

// act'(y) * dout for the convolution output y (SiLU or identity), in double.
double output_grad(double y, double dout, bool silu) {
    if (!silu) return dout;
    const double s = 1.0 / (1.0 + std::exp(-y));
    return dout * s * (1.0 + y * (1.0 - s));
}

template <typename T> void run_case(int B, int K, bool silu, bool with_bias = false) {
    constexpr int C = 40, WIN = 16, CHUNKS = 4, TOTAL = WIN * CHUNKS;
    const int KM1 = K - 1;
    const long rows = static_cast<long>(B) * C;
    const auto x = values<T>(static_cast<std::size_t>(rows) * TOTAL, 11u + B, 2.0f);
    const auto w = values<T>(static_cast<std::size_t>(C) * K, 23u + K, 0.8f);
    const auto dout = values<T>(static_cast<std::size_t>(rows) * TOTAL, 37u + B, 1.0f);
    const auto b = values<T>(static_cast<std::size_t>(C), 53u, with_bias ? 2.0f : 0.0f);
    auto X = [&](long row, int t) { return t >= 0 ? to_double(x[row * TOTAL + t]) : 0.0; };
    auto Wt = [&](long row, int j) { return to_double(w[(row % C) * K + j]); };
    auto G = [&](long row, int t) {  // act'(y[t]) * dout[t] of the whole sequence
        double y = to_double(b[row % C]);
        for (int j = 0; j < K; ++j) y += Wt(row, j) * X(row, t - K + 1 + j);
        return output_grad(y, to_double(dout[row * TOTAL + t]), silu);
    };

    // Double-precision reference: dx[s] = sum_j w[j] g[s + K - 1 - j]; carry_ref = the part from later windows;
    // mag = sum of |terms| (the scale of the FP32 arithmetic error).
    std::vector<double> ref(static_cast<std::size_t>(rows) * TOTAL, 0.0), carry_ref(ref.size(), 0.0),
        mag(ref.size(), 0.0);
    for (long row = 0; row < rows; ++row) {
        for (int s = 0; s < TOTAL; ++s) {
            for (int j = 0; j < K; ++j) {
                const int dst = s + K - 1 - j;
                if (dst >= TOTAL) continue;
                const double term = Wt(row, j) * G(row, dst);
                ref[row * TOTAL + s] += term;
                mag[row * TOTAL + s] += std::fabs(term);
                if (dst / WIN > s / WIN) carry_ref[row * TOTAL + s] += term;
            }
        }
    }

    const ETensorDType dt = dtype_of<T>();
    DeviceTensor<T> weight(dt, {C, K});
    weight.put(w);
    DeviceTensor<T> bias_gpu(dt, {C});
    bias_gpu.put(b);
    const Tensor* bias = with_bias ? &bias_gpu.tensor : nullptr;
    DeviceTensor<float> dweight(ETensorDType::FP32, {C, K}), dbias(ETensorDType::FP32, {C});

    // Unchunked kernel.
    DeviceTensor<T> x_full(dt, {B, C, TOTAL}), dout_full(dt, {B, C, TOTAL}), dx_full(dt, {B, C, TOTAL});
    x_full.put(x);
    dout_full.put(dout);
    mamba_causal_conv1d_backward(dx_full.tensor, dweight.tensor, &dbias.tensor, x_full.tensor, weight.tensor, bias,
                                 dout_full.tensor, B, TOTAL, C, K, silu, nullptr);
    require_cuda(cudaDeviceSynchronize());
    const auto unchunked = dx_full.get();
    const auto dweight_unchunked = dweight.get(), dbias_unchunked = dbias.get();

    // Chunked, last window first.
    DeviceTensor<float> carry_buf(ETensorDType::FP32, {rows, KM1}), probe_buf(ETensorDType::FP32, {rows, KM1});
    float* carry = reinterpret_cast<float*>(carry_buf.tensor.Data);
    std::vector<T> chunked(static_cast<std::size_t>(rows) * TOTAL);
    const int L = WIN + KM1;
    for (int win = CHUNKS - 1; win >= 0; --win) {
        const int p0 = win * WIN;
        std::vector<T> xe(static_cast<std::size_t>(rows) * L), de(static_cast<std::size_t>(rows) * L);
        for (long row = 0; row < rows; ++row) {
            for (int i = 0; i < L; ++i) {
                const int src = p0 - KM1 + i;
                xe[row * L + i] = src >= 0 ? x[row * TOTAL + src] : T(0.0f);
                de[row * L + i] = i >= KM1 ? dout[row * TOTAL + src] : T(0.0f);
            }
        }
        DeviceTensor<T> x_ext(dt, {B, C, L}), dout_ext(dt, {B, C, L}), dx_ext(dt, {B, C, L}), dx(dt, {B, C, WIN});
        x_ext.put(xe);
        dout_ext.put(de);
        mamba_causal_conv1d_backward(dx_ext.tensor, dweight.tensor, &dbias.tensor, x_ext.tensor, weight.tensor, bias,
                                     dout_ext.tensor, B, L, C, K, silu, nullptr);
        require_cuda(cudaMemcpy2D(dx.tensor.Data, WIN * sizeof(T), dx_ext.tensor.Data + KM1 * sizeof(T),
                                  L * sizeof(T), WIN * sizeof(T), rows, cudaMemcpyDeviceToDevice));
        mamba_conv1d_chunk_add_carry(dx.tensor, carry, B, WIN, C, K, nullptr);
        mamba_conv1d_chunk_tail_grad(carry, x_ext.tensor, weight.tensor, bias, dout_ext.tensor, B, L, C, K, silu,
                                     nullptr);
        // The tail kernel ignores the previous window's output gradients: nonzero values there change nothing.
        {
            std::vector<T> dirty = de;
            for (long row = 0; row < rows; ++row)
                for (int i = 0; i < KM1; ++i) dirty[row * L + i] = T(0.75f + 0.125f * i);
            DeviceTensor<T> dout_dirty(dt, {B, C, L});
            dout_dirty.put(dirty);
            mamba_conv1d_chunk_tail_grad(reinterpret_cast<float*>(probe_buf.tensor.Data), x_ext.tensor, weight.tensor,
                                         bias, dout_dirty.tensor, B, L, C, K, silu, nullptr);
            require_cuda(cudaDeviceSynchronize());
            const auto a = carry_buf.get(), b = probe_buf.get();
            for (std::size_t i = 0; i < a.size(); ++i) REQUIRE(a[i] == b[i]);
        }
        require_cuda(cudaDeviceSynchronize());
        if (win > 0) {
            // The carry handed to window win-1: the reference's later-window part at positions p0-K+1..p0-1.
            std::vector<float> got(static_cast<std::size_t>(rows) * KM1);
            require_cuda(cudaMemcpy(got.data(), carry, sizeof(float) * got.size(), cudaMemcpyDeviceToHost));
            for (long row = 0; row < rows; ++row)
                for (int s = 0; s < KM1; ++s) {
                    const double want = carry_ref[row * TOTAL + p0 - KM1 + s];
                    REQUIRE(std::fabs(got[row * KM1 + s] - want) <= 1e-5 * (1.0 + std::fabs(want)));
                }
        }
        const auto got = dx.get();
        for (long row = 0; row < rows; ++row)
            for (int i = 0; i < WIN; ++i) chunked[row * TOTAL + p0 + i] = got[row * WIN + i];
    }

    // The windows' gradients of the weight and the bias add up to the unchunked ones, which the buffers already held.
    auto require_twice = [](const std::vector<float>& sum, const std::vector<float>& once) {
        for (std::size_t i = 0; i < sum.size(); ++i)
            REQUIRE(std::fabs(sum[i] - 2.0 * once[i]) <= 1e-4 * (1.0 + std::fabs(once[i])));
    };
    require_twice(dweight.get(), dweight_unchunked);
    require_twice(dbias.get(), dbias_unchunked);
    if (with_bias) REQUIRE(*std::max_element(dbias_unchunked.begin(), dbias_unchunked.end()) > 0.0f);

    // A column receiving a carry is round(round(in-window part) + carry): within half a step of the in-window part
    // plus half a step of the result. Every other column equals the unchunked kernel's value (the same arithmetic).
    for (long row = 0; row < rows; ++row) {
        for (int t = 0; t < TOTAL; ++t) {
            const double r = ref[row * TOTAL + t];
            const double got = to_double(chunked[row * TOTAL + t]);
            const bool receives_carry = (t % WIN) >= WIN - KM1 && t < TOTAL - KM1;
            if (receives_carry) {
                const double in_window = r - carry_ref[row * TOTAL + t];
                REQUIRE(std::fabs(got - r) <=
                        0.51 * (step_at<T>(in_window) + step_at<T>(r)) + 1e-6 * (1.0 + mag[row * TOTAL + t]));
            } else {
                REQUIRE(got == to_double(unchunked[row * TOTAL + t]));
                REQUIRE(std::fabs(got - r) <= 0.51 * step_at<T>(r) + 1e-6 * (1.0 + mag[row * TOTAL + t]));
            }
        }
    }
}

}  // namespace

TEST_CASE("Chunked causal convolution backward carries the tail gradient in FP32", "[kernels][conv-chunk-carry]") {
    if (!have_gpu()) SKIP("CUDA device required");
    for (bool silu : {true, false}) {
        run_case<nv_bfloat16>(1, 4, silu);
        run_case<nv_bfloat16>(2, 4, silu);
        run_case<float>(2, 3, silu);
        run_case<nv_bfloat16>(2, 4, silu, true);
    }
}
