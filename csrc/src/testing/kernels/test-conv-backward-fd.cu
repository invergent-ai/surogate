// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// The causal convolution's backward (mamba_causal_conv1d_backward) against central finite differences of the same
// convolution in double precision, with and without a bias: the gradients of the input, the weight and the bias, for
// the dense kernel and for the one that keeps packed documents apart. With SiLU the slope is taken at the output, bias
// included, so a backward that does not get the bias is wrong in every gradient, not only in the bias's own.

#include <catch2/catch_test_macros.hpp>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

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

double to_double(nv_bfloat16 v) { return static_cast<double>(static_cast<float>(v)); }
double to_double(float v) { return static_cast<double>(v); }

template <typename T>
struct DeviceTensor {
    Tensor tensor;
    explicit DeviceTensor(std::vector<long> shape) {
        const ETensorDType dtype = std::is_same_v<T, nv_bfloat16> ? ETensorDType::BF16
                                   : std::is_same_v<T, int>       ? ETensorDType::INT32
                                                                  : ETensorDType::FP32;
        long count = 1;
        for (long n : shape) count *= n;
        void* data = nullptr;
        require_cuda(cudaMalloc(&data, count * sizeof(T)));
        tensor = Tensor::from_pointer(static_cast<std::byte*>(data), 0, dtype, shape);
        require_cuda(cudaMemset(data, 0, count * sizeof(T)));
    }
    DeviceTensor(std::vector<long> shape, const std::vector<T>& values) : DeviceTensor(shape) {
        require_cuda(cudaMemcpy(tensor.Data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceTensor() { cudaFree(tensor.Data); }
    std::vector<T> get() {
        std::vector<T> result(tensor.nelem());
        require_cuda(cudaMemcpy(result.data(), tensor.Data, result.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

// Deterministic values in [-scale, scale), stored in T, and the same values in double.
template <typename T> std::vector<T> values(std::size_t n, std::uint32_t seed, float scale) {
    std::vector<T> out(n);
    std::uint32_t state = seed;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = T(scale * (static_cast<float>(state >> 8) / 8388608.0f - 1.0f));
    }
    return out;
}
template <typename T> std::vector<double> doubles(const std::vector<T>& v) {
    std::vector<double> out;
    for (const T& e : v) out.push_back(to_double(e));
    return out;
}

constexpr int B = 2, C = 5, T_LEN = 24, K = 4;
// Row-major token positions where a document starts, and the end: a document that ends inside a row, one of a
// single token, and one per row start.
const std::vector<int> DOCUMENTS = {0, 9, 10, T_LEN, T_LEN + 17, 2 * T_LEN};

// sum(dout * act(conv(x, w) + b)) of the whole batch, in double; *packed*: no tap reaches before its document.
double loss(const std::vector<double>& x, const std::vector<double>& w, const std::vector<double>& b,
            const std::vector<double>& dout, bool silu, bool packed) {
    double sum = 0.0;
    for (int row = 0; row < B; ++row)
        for (int t = 0; t < T_LEN; ++t) {
            int start = row * T_LEN;
            if (packed)
                for (int d : DOCUMENTS)
                    if (d <= row * T_LEN + t) start = d;
            start -= row * T_LEN;
            for (int c = 0; c < C; ++c) {
                const std::size_t line = static_cast<std::size_t>(row * C + c) * T_LEN;
                double y = b.empty() ? 0.0 : b[c];
                for (int j = 0; j < K; ++j) {
                    const int source = t - K + 1 + j;
                    if (source >= start) y += w[c * K + j] * x[line + source];
                }
                sum += dout[line + t] * (silu ? y / (1.0 + std::exp(-y)) : y);
            }
        }
    return sum;
}

// The kernel's gradient of *what* against (loss(+h) - loss(-h)) / 2h, value by value.
template <typename T, typename Loss>
void require_gradient(const std::vector<T>& got, std::vector<double> what, double tolerance, Loss&& at) {
    constexpr double h = 1e-5;
    REQUIRE(got.size() == what.size());
    for (std::size_t i = 0; i < what.size(); ++i) {
        const double v = what[i];
        what[i] = v + h;
        const double up = at(what);
        what[i] = v - h;
        const double down = at(what);
        what[i] = v;
        const double want = (up - down) / (2.0 * h);
        REQUIRE(std::fabs(to_double(got[i]) - want) <= tolerance * (1.0 + std::fabs(want)));
    }
}

template <typename T> void run_case(bool with_bias, bool silu, bool packed) {
    const auto x = values<T>(B * C * T_LEN, 11u, 2.0f), w = values<T>(C * K, 23u, 0.8f);
    const auto dout = values<T>(B * C * T_LEN, 37u, 1.0f);
    // Far from 0, so that the slope without the bias is another one.
    auto b = values<T>(C, 53u, 0.25f);
    for (std::size_t c = 0; c < b.size(); ++c) b[c] = T(static_cast<float>(b[c]) + (c % 2 ? 1.5f : -1.5f));
    if (!with_bias) b.clear();

    DeviceTensor<T> dx({B, C, T_LEN}), x_gpu({B, C, T_LEN}, x), w_gpu({C, K}, w), dout_gpu({B, C, T_LEN}, dout);
    DeviceTensor<T> b_gpu({C});
    if (with_bias) require_cuda(cudaMemcpy(b_gpu.tensor.Data, b.data(), C * sizeof(T), cudaMemcpyHostToDevice));
    DeviceTensor<float> dw({C, K}), db({C});
    DeviceTensor<int> documents({static_cast<long>(DOCUMENTS.size())}, DOCUMENTS);
    const int* cu_seqlens = packed ? reinterpret_cast<const int*>(documents.tensor.Data) : nullptr;
    const int num_docs = packed ? static_cast<int>(DOCUMENTS.size()) - 1 : 0;
    const Tensor* bias = with_bias ? &b_gpu.tensor : nullptr;
    auto backward = [&](Tensor* dbias) {
        mamba_causal_conv1d_backward(dx.tensor, dw.tensor, dbias, x_gpu.tensor, w_gpu.tensor, bias, dout_gpu.tensor, B,
                                     T_LEN, C, K, silu, nullptr, cu_seqlens, num_docs);
        require_cuda(cudaDeviceSynchronize());
    };
    backward(with_bias ? &db.tensor : nullptr);

    const auto xd = doubles(x), wd = doubles(w), bd = doubles(b), gd = doubles(dout);
    // The input's gradient is stored in T (one rounding), those of the weight and the bias in FP32.
    const double stored = std::is_same_v<T, float> ? 2e-6 : 0.0041;
    const auto dx_got = dx.get();
    require_gradient(dx_got, xd, stored, [&](const auto& v) { return loss(v, wd, bd, gd, silu, packed); });
    require_gradient(dw.get(), wd, 1e-5, [&](const auto& v) { return loss(xd, v, bd, gd, silu, packed); });
    if (with_bias) {
        require_gradient(db.get(), bd, 1e-5, [&](const auto& v) { return loss(xd, wd, v, gd, silu, packed); });
        if (packed) {
            // A frozen bias has no gradient buffer there; the other gradients are the same.
            backward(nullptr);
            const auto again = dx.get();
            for (std::size_t i = 0; i < again.size(); ++i) REQUIRE(to_double(again[i]) == to_double(dx_got[i]));
        } else {
            REQUIRE_THROWS(backward(nullptr));
        }
    }
}

}  // namespace

TEST_CASE("Causal convolution backward matches finite differences, bias included", "[kernels][conv-backward]") {
    if (!have_gpu()) SKIP("CUDA device required");
    for (bool with_bias : {false, true})
        for (bool silu : {false, true})
            for (bool packed : {false, true}) {
                INFO("bias " << with_bias << " silu " << silu << " packed " << packed);
                run_case<float>(with_bias, silu, packed);
                run_case<nv_bfloat16>(with_bias, silu, packed);
            }
}
