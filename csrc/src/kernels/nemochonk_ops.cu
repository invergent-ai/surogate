// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// NemoChonk-Nano trainer kernels (runtime/ops/nemochonk_ops.cpp): the read and the write of the wide residual and the
// clamped ReLU². The forward arithmetic is the serving engine's (serve/targets/nemochonk/impl/kernels.cu: the read of
// read_norm_kernel / wide_read, write_kernel / wide_write_kernel, clamped_relu2_kernel), value for value, so a trainer
// forward and an engine forward give the same bits:
//   * products and sums the engine keeps apart with __fmul_rn / __fadd_rn are kept apart here, in the same order;
//   * the per-stream factors (sigmoid, 2 sigmoid, 1 - max_forget sigmoid) and the clamp are the engine's source
//     expressions, and this file is built with the same nvcc floating-point flags as the engine's kernels.cu (the
//     defaults: no -fmad=false, no fast math), so the compiler treats those expressions alike in both builds.
// The backward kernels compute in FP32 with explicit round-to-nearest operations.
//
// Layout: the residual is [N, streams*D] BF16, stream s at columns [s*D, (s+1)*D). One block per token row (grid-
// stride over rows), threads over D.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "utilities/utils.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxStreams = 4;
constexpr long kMaxRowBlocks = 1L << 20;
constexpr long kMaxElementBlocks = 4096;

__device__ __forceinline__ float bf(const nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float bfr(const float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
// The engine's sigmoid, written as there.
__device__ __forceinline__ float engine_sigmoid(const float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float logit(const nv_bfloat16* p, int s) { return bf(p[s]); }
__device__ __forceinline__ float logit(const float* p, int s) { return p[s]; }

// f_s = sigmoid(read_logit_s) (read_norm_kernel / wide_read).
template <typename L>
__device__ __forceinline__ void read_factors(const L* read_logit, int streams, float (&f)[kMaxStreams]) {
#pragma unroll
    for (int s = 0; s < kMaxStreams; ++s) {
        f[s] = s < streams ? engine_sigmoid(logit(read_logit, s)) : 0.0F;
    }
}

// wr_s = 2 sigmoid(write_logit_s), ret_s = 1 - max_forget sigmoid(-retention_logit_s) (write_kernel /
// wide_write_kernel; the expressions as the engine writes them).
template <typename L>
__device__ __forceinline__ void write_factors(const L* write_logit, const L* retention_logit, float max_forget,
                                              int streams, float (&wr)[kMaxStreams], float (&ret)[kMaxStreams]) {
#pragma unroll
    for (int s = 0; s < kMaxStreams; ++s) {
        if (s < streams) {
            wr[s] = 2.0F * engine_sigmoid(logit(write_logit, s));
            ret[s] = 1.0F - max_forget * engine_sigmoid(-logit(retention_logit, s));
        } else {
            wr[s] = 0.0F;
            ret[s] = 0.0F;
        }
    }
}

template <typename L>
__global__ void __launch_bounds__(kThreads) wide_read_kernel(nv_bfloat16* __restrict__ y,
                                                             const nv_bfloat16* __restrict__ x,
                                                             const L* __restrict__ read_logit,
                                                             long N,
                                                             int D,
                                                             int streams) {
    float f[kMaxStreams];
    read_factors(read_logit, streams, f);
    const long width = static_cast<long>(streams) * D;
    for (long t = blockIdx.x; t < N; t += gridDim.x) {
        const nv_bfloat16* col = x + t * width;
        nv_bfloat16* out = y + t * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = __fmul_rn(bf(col[d]), f[0]);
            for (int s = 1; s < streams; ++s) {
                acc = __fadd_rn(acc, __fmul_rn(bf(col[static_cast<long>(s) * D + d]), f[s]));
            }
            out[d] = __float2bfloat16_rn(acc);
        }
    }
}

template <typename L>
__global__ void __launch_bounds__(kThreads) wide_read_backward_kernel(nv_bfloat16* __restrict__ dx,
                                                                      const nv_bfloat16* __restrict__ dy,
                                                                      const L* __restrict__ read_logit,
                                                                      long N,
                                                                      int D,
                                                                      int streams) {
    float f[kMaxStreams];
    read_factors(read_logit, streams, f);
    const long width = static_cast<long>(streams) * D;
    for (long t = blockIdx.x; t < N; t += gridDim.x) {
        const nv_bfloat16* g = dy + t * D;
        nv_bfloat16* col = dx + t * width;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float gv = bf(g[d]);
            for (int s = 0; s < streams; ++s) {
                col[static_cast<long>(s) * D + d] = __float2bfloat16_rn(__fmul_rn(gv, f[s]));
            }
        }
    }
}

// `out` may alias `x`: every value is read and then written by the same thread.
template <typename L>
__global__ void __launch_bounds__(kThreads) wide_write_kernel(nv_bfloat16* out,
                                                              const nv_bfloat16* x,
                                                              const nv_bfloat16* __restrict__ u,
                                                              const L* __restrict__ write_logit,
                                                              const L* __restrict__ retention_logit,
                                                              float max_forget,
                                                              long N,
                                                              int D,
                                                              int streams) {
    float wr[kMaxStreams], ret[kMaxStreams];
    write_factors(write_logit, retention_logit, max_forget, streams, wr, ret);
    const long width = static_cast<long>(streams) * D;
    for (long t = blockIdx.x; t < N; t += gridDim.x) {
        const nv_bfloat16* xc = x + t * width;
        nv_bfloat16* oc = out + t * width;
        const nv_bfloat16* uc = u + t * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float uv = bf(uc[d]);
            for (int s = 0; s < streams; ++s) {
                const long i = static_cast<long>(s) * D + d;
                oc[i] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(bf(xc[i]), ret[s]), __fmul_rn(uv, wr[s])));
            }
        }
    }
}

// `dx` may alias `dout` (same thread reads, then writes); dx / du null = not wanted.
template <typename L>
__global__ void __launch_bounds__(kThreads) wide_write_backward_kernel(nv_bfloat16* dx,
                                                                       nv_bfloat16* __restrict__ du,
                                                                       const nv_bfloat16* dout,
                                                                       const L* __restrict__ write_logit,
                                                                       const L* __restrict__ retention_logit,
                                                                       float max_forget,
                                                                       long N,
                                                                       int D,
                                                                       int streams) {
    float wr[kMaxStreams], ret[kMaxStreams];
    write_factors(write_logit, retention_logit, max_forget, streams, wr, ret);
    const long width = static_cast<long>(streams) * D;
    for (long t = blockIdx.x; t < N; t += gridDim.x) {
        const nv_bfloat16* gc = dout + t * width;
        nv_bfloat16* dxc = dx != nullptr ? dx + t * width : nullptr;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0F;
            for (int s = 0; s < streams; ++s) {
                const long i = static_cast<long>(s) * D + d;
                const float g = bf(gc[i]);
                const float p = __fmul_rn(g, wr[s]);
                acc = s == 0 ? p : __fadd_rn(acc, p);
                if (dxc != nullptr) dxc[i] = __float2bfloat16_rn(__fmul_rn(g, ret[s]));
            }
            if (du != nullptr) du[t * D + d] = __float2bfloat16_rn(acc);
        }
    }
}

// clamped_relu2_kernel of the engine, out of place.
__global__ void __launch_bounds__(kThreads) clamped_relu2_kernel(nv_bfloat16* y, const nv_bfloat16* x, long n,
                                                                 float clamp) {
    for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long>(gridDim.x) * blockDim.x) {
        const float r = fmaxf(bfr(clamp * tanhf(bf(x[i]) / clamp)), 0.0F);
        y[i] = __float2bfloat16_rn(__fmul_rn(r, r));
    }
}

// d/dx relu(c tanh(x/c))^2 = 2 relu(c tanh(x/c)) (1 - tanh(x/c)^2), from the unrounded c tanh(x/c).
__global__ void __launch_bounds__(kThreads) clamped_relu2_backward_kernel(nv_bfloat16* dx, const nv_bfloat16* x,
                                                                          const nv_bfloat16* dy, long n,
                                                                          float clamp) {
    for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long>(gridDim.x) * blockDim.x) {
        const float th = tanhf(__fdiv_rn(bf(x[i]), clamp));
        const float r = fmaxf(__fmul_rn(clamp, th), 0.0F);
        const float slope = __fsub_rn(1.0F, __fmul_rn(th, th));
        const float g = __fmul_rn(__fmul_rn(__fmul_rn(bf(dy[i]), 2.0F), r), slope);
        dx[i] = __float2bfloat16_rn(g);
    }
}

void check_wide(long N, int D, int streams, const char* op) {
    if (N < 0 || D <= 0 || streams < 1 || streams > kMaxStreams) {
        throw std::invalid_argument(std::string(op) + ": needs N >= 0, D > 0 and 1..4 streams");
    }
}

unsigned row_grid(long N) { return static_cast<unsigned>(std::min(N, kMaxRowBlocks)); }

unsigned element_grid(long n) {
    return static_cast<unsigned>(std::min((n + kThreads - 1) / kThreads, kMaxElementBlocks));
}

template <typename L>
void launch_wide_read(nv_bfloat16* y, const nv_bfloat16* x, const L* read_logit, long N, int D, int streams,
                      cudaStream_t stream) {
    check_wide(N, D, streams, "nemochonk_wide_read");
    if (N == 0) return;
    wide_read_kernel<L><<<row_grid(N), kThreads, 0, stream>>>(y, x, read_logit, N, D, streams);
    CUDA_CHECK(cudaGetLastError());
}

template <typename L>
void launch_wide_read_backward(nv_bfloat16* dx, const nv_bfloat16* dy, const L* read_logit, long N, int D, int streams,
                               cudaStream_t stream) {
    check_wide(N, D, streams, "nemochonk_wide_read_backward");
    if (N == 0) return;
    wide_read_backward_kernel<L><<<row_grid(N), kThreads, 0, stream>>>(dx, dy, read_logit, N, D, streams);
    CUDA_CHECK(cudaGetLastError());
}

template <typename L>
void launch_wide_write(nv_bfloat16* out, const nv_bfloat16* x, const nv_bfloat16* u, const L* write_logit,
                       const L* retention_logit, float max_forget, long N, int D, int streams, cudaStream_t stream) {
    check_wide(N, D, streams, "nemochonk_wide_write");
    if (N == 0) return;
    wide_write_kernel<L><<<row_grid(N), kThreads, 0, stream>>>(out, x, u, write_logit, retention_logit, max_forget, N,
                                                               D, streams);
    CUDA_CHECK(cudaGetLastError());
}

template <typename L>
void launch_wide_write_backward(nv_bfloat16* dx, nv_bfloat16* du, const nv_bfloat16* dout, const L* write_logit,
                                const L* retention_logit, float max_forget, long N, int D, int streams,
                                cudaStream_t stream) {
    check_wide(N, D, streams, "nemochonk_wide_write_backward");
    if (N == 0 || (dx == nullptr && du == nullptr)) return;
    wide_write_backward_kernel<L><<<row_grid(N), kThreads, 0, stream>>>(dx, du, dout, write_logit, retention_logit,
                                                                        max_forget, N, D, streams);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void nemochonk_wide_read(nv_bfloat16* y, const nv_bfloat16* x, const nv_bfloat16* read_logit, long N, int D,
                         int streams, cudaStream_t stream) {
    launch_wide_read(y, x, read_logit, N, D, streams, stream);
}

void nemochonk_wide_read(nv_bfloat16* y, const nv_bfloat16* x, const float* read_logit, long N, int D, int streams,
                         cudaStream_t stream) {
    launch_wide_read(y, x, read_logit, N, D, streams, stream);
}

void nemochonk_wide_read_backward(nv_bfloat16* dx, const nv_bfloat16* dy, const nv_bfloat16* read_logit, long N,
                                  int D, int streams, cudaStream_t stream) {
    launch_wide_read_backward(dx, dy, read_logit, N, D, streams, stream);
}

void nemochonk_wide_read_backward(nv_bfloat16* dx, const nv_bfloat16* dy, const float* read_logit, long N, int D,
                                  int streams, cudaStream_t stream) {
    launch_wide_read_backward(dx, dy, read_logit, N, D, streams, stream);
}

void nemochonk_wide_write(nv_bfloat16* out, const nv_bfloat16* x, const nv_bfloat16* u,
                          const nv_bfloat16* write_logit, const nv_bfloat16* retention_logit, float max_forget, long N,
                          int D, int streams, cudaStream_t stream) {
    launch_wide_write(out, x, u, write_logit, retention_logit, max_forget, N, D, streams, stream);
}

void nemochonk_wide_write(nv_bfloat16* out, const nv_bfloat16* x, const nv_bfloat16* u, const float* write_logit,
                          const float* retention_logit, float max_forget, long N, int D, int streams,
                          cudaStream_t stream) {
    launch_wide_write(out, x, u, write_logit, retention_logit, max_forget, N, D, streams, stream);
}

void nemochonk_wide_write_backward(nv_bfloat16* dx, nv_bfloat16* du, const nv_bfloat16* dout,
                                   const nv_bfloat16* write_logit, const nv_bfloat16* retention_logit,
                                   float max_forget, long N, int D, int streams, cudaStream_t stream) {
    launch_wide_write_backward(dx, du, dout, write_logit, retention_logit, max_forget, N, D, streams, stream);
}

void nemochonk_wide_write_backward(nv_bfloat16* dx, nv_bfloat16* du, const nv_bfloat16* dout, const float* write_logit,
                                   const float* retention_logit, float max_forget, long N, int D, int streams,
                                   cudaStream_t stream) {
    launch_wide_write_backward(dx, du, dout, write_logit, retention_logit, max_forget, N, D, streams, stream);
}

void nemochonk_clamped_relu2(nv_bfloat16* y, const nv_bfloat16* x, long n, float clamp, cudaStream_t stream) {
    if (n < 0 || !(clamp > 0.0F)) throw std::invalid_argument("nemochonk_clamped_relu2: needs n >= 0 and clamp > 0");
    if (n == 0) return;
    clamped_relu2_kernel<<<element_grid(n), kThreads, 0, stream>>>(y, x, n, clamp);
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_clamped_relu2_backward(nv_bfloat16* dx, const nv_bfloat16* x, const nv_bfloat16* dy, long n,
                                      float clamp, cudaStream_t stream) {
    if (n < 0 || !(clamp > 0.0F)) {
        throw std::invalid_argument("nemochonk_clamped_relu2_backward: needs n >= 0 and clamp > 0");
    }
    if (n == 0) return;
    clamped_relu2_backward_kernel<<<element_grid(n), kThreads, 0, stream>>>(dx, x, dy, n, clamp);
    CUDA_CHECK(cudaGetLastError());
}
