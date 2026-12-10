// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// Mamba2 kernels and wrappers (conv1d + selective scan + group RMSNorm).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

#include "kernels/kernels.h"
#include "third_party/causal_conv1d/causal_conv1d.h"
#include "third_party/mamba/selective_scan/selective_scan.h"
#include "utilities/tensor.h"
#include "utilities/utils.h"

namespace {

template <typename T>
__device__ __forceinline__ float to_float(T v) {
    return static_cast<float>(v);
}

template <>
__device__ __forceinline__ float to_float<nv_bfloat16>(nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<half>(half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ nv_bfloat16 from_float<nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ half from_float<half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

inline int div_up(long n, int d) {
    return static_cast<int>((n + d - 1) / d);
}

__device__ int convolution_document_start(const int* cu_seqlens, int num_docs, int token) {
    int lo = 0, hi = num_docs;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (cu_seqlens[mid] <= token) lo = mid;
        else hi = mid;
    }
    return cu_seqlens[lo];
}

// The document-aware convolution (packed rows: a document never sees another's inputs). Its
// arithmetic is the dense kernel's (third_party/causal_conv1d) operation for operation -- the same
// fp32 multiply-add chain in tap order, SiLU as y / (1 + exp(-y)), the backward's
// (dout * sigmoid) * (1 + y * (1 - sigmoid)) and its dx chain -- so a document packed after
// others gives exactly the values it gives alone at the start of a row (row packing's
// bit-identity with padded training). A tap before the document's first token reads zero, which
// is what the dense kernel reads before a row's first token.
template <typename T>
__device__ float packed_conv_value(const T* x, const T* w, int t, int start, int kernel, float bias) {
    float result = bias;
    for (int j = 0; j < kernel; ++j) {
        int source = t - kernel + 1 + j;
        result += to_float(w[j]) * (source >= start ? to_float(x[source]) : 0.f);
    }
    return result;
}

// Block-wide sum for the weight/bias gradients: one atomic per block and tap instead of one per
// token (thousands of tokens per channel would otherwise serialise on the same address).
__device__ __forceinline__ float packed_block_sum(float value, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();  // scratch may still be read by the previous call's warp 0
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    value = threadIdx.x < (blockDim.x >> 5) ? scratch[threadIdx.x] : 0.f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;  // valid in thread 0
}

template <typename T, bool Backward>
__global__ void packed_convolution(T* out, const T* x, const T* weight, const T* bias, const T* dout,
                                  float* dw, float* db, int Tlen, int channels, int kernel, bool silu,
                                  const int* cu_seqlens, int num_docs) {
    const int row = blockIdx.y, channel = blockIdx.z, t = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = t < Tlen;
    // Inactive threads stay alive: the backward's block reductions need every thread.
    if constexpr (!Backward) {
        if (!active) return;
    }
    const int start = active ? convolution_document_start(cu_seqlens, num_docs, row * Tlen + t) - row * Tlen : 0;
    x += (row * channels + channel) * Tlen;
    out += (row * channels + channel) * Tlen;
    weight += channel * kernel;
    const float b = bias ? to_float(bias[channel]) : 0.f;
    if constexpr (!Backward) {
        float value = packed_conv_value(x, weight, t, start, kernel, b);
        if (silu) value = value / (1 + expf(-value));
        out[t] = from_float<T>(value);
    } else {
        __shared__ float scratch[32];
        dout += (row * channels + channel) * Tlen;
        auto grad = [&](int r) {
            float value = to_float(dout[r]);
            if (silu) {
                float y = packed_conv_value(x, weight, r, start, kernel, b);
                float sigmoid = 1.0f / (1.0f + expf(-y));
                value = value * sigmoid * (1.0f + y * (1.0f - sigmoid));
            }
            return value;
        };
        const float dy = active ? grad(t) : 0.f;
        if (active) {
            float dx = 0.f;
            for (int j = 0; j < kernel; ++j) {
                const int dest = t + kernel - 1 - j;
                if (dest < Tlen &&
                    convolution_document_start(cu_seqlens, num_docs, row * Tlen + dest) == row * Tlen + start)
                    dx += to_float(weight[j]) * grad(dest);
            }
            out[t] = from_float<T>(dx);
        }
        if (db) {
            const float sum = packed_block_sum(dy, scratch);
            if (threadIdx.x == 0) atomicAdd(db + channel, sum);
        }
        if (dw) {
            for (int j = 0; j < kernel; ++j) {
                const int source = t - kernel + 1 + j;
                const float term = active && source >= start ? to_float(x[source]) * dy : 0.f;
                const float sum = packed_block_sum(term, scratch);
                if (threadIdx.x == 0) atomicAdd(dw + channel * kernel + j, sum);
            }
        }
    }
}

template <typename T>
__global__ void mamba_copy_gate_kernel(T* gate, const T* proj, long total, int D, int proj_size) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long d = idx % D;
    long bt = idx / D;
    gate[idx] = proj[bt * proj_size + d];
}

template <typename T>
__global__ void
mamba_copy_conv_in_kernel(T* conv_in, const T* proj, long total, int Tlen, int D, int conv_dim, int proj_size) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long t = idx % Tlen;
    long c = (idx / Tlen) % conv_dim;
    long b = idx / (static_cast<long>(conv_dim) * Tlen);
    long proj_base = (b * Tlen + t) * proj_size;
    conv_in[idx] = proj[proj_base + D + c];
}

template <typename T>
__global__ void mamba_expand_delta_kernel(T* delta,
                                          const T* proj,
                                          long total,
                                          int Tlen,
                                          int D,
                                          int conv_dim,
                                          int num_heads,
                                          int head_dim,
                                          int proj_size) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long t = idx % Tlen;
    long d = (idx / Tlen) % D;
    long b = idx / (static_cast<long>(D) * Tlen);
    int h = static_cast<int>(d / head_dim);
    if (h >= num_heads) return;
    long proj_base = (b * Tlen + t) * proj_size;
    delta[idx] = proj[proj_base + D + conv_dim + h];
}

template <typename T>
__global__ void
mamba_split_conv_out_kernel(const T* conv_out, T* u, T* B, T* C, long total, int Tlen, int D, int groups, int dstate) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long t = idx % Tlen;
    long c = (idx / Tlen) % (D + 2 * groups * dstate);
    long b = idx / (static_cast<long>(D + 2 * groups * dstate) * Tlen);

    if (c < D) {
        u[(b * D + c) * Tlen + t] = conv_out[idx];
    } else if (c < D + groups * dstate) {
        long off = c - D;
        int g = static_cast<int>(off / dstate);
        int s = static_cast<int>(off - g * dstate);
        B[(((b * groups + g) * dstate + s) * Tlen) + t] = conv_out[idx];
    } else {
        long off = c - D - groups * dstate;
        int g = static_cast<int>(off / dstate);
        int s = static_cast<int>(off - g * dstate);
        C[(((b * groups + g) * dstate + s) * Tlen) + t] = conv_out[idx];
    }
}

template <typename T>
__global__ void mamba_pack_conv_out_kernel(T* d_conv_out,
                                           const T* d_u,
                                           const float* d_B,
                                           const float* d_C,
                                           long total,
                                           int Tlen,
                                           int D,
                                           int groups,
                                           int dstate) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long t = idx % Tlen;
    long c = (idx / Tlen) % (D + 2 * groups * dstate);
    long b = idx / (static_cast<long>(D + 2 * groups * dstate) * Tlen);

    if (c < D) {
        d_conv_out[idx] = d_u[(b * D + c) * Tlen + t];
    } else if (c < D + groups * dstate) {
        long off = c - D;
        int g = static_cast<int>(off / dstate);
        int s = static_cast<int>(off - g * dstate);
        float v = d_B[(((b * groups + g) * dstate + s) * Tlen) + t];
        d_conv_out[idx] = from_float<T>(v);
    } else {
        long off = c - D - groups * dstate;
        int g = static_cast<int>(off / dstate);
        int s = static_cast<int>(off - g * dstate);
        float v = d_C[(((b * groups + g) * dstate + s) * Tlen) + t];
        d_conv_out[idx] = from_float<T>(v);
    }
}

template <typename T>
__global__ void mamba_transpose_btd_to_bdt_kernel(T* out, const T* in, long total, int Tlen, int D) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long d = idx % D;
    long bt = idx / D;
    long t = bt % Tlen;
    long b = bt / Tlen;
    out[(b * D + d) * Tlen + t] = in[idx];
}

template <typename T>
__global__ void mamba_transpose_bdt_to_btd_kernel(T* out, const T* in, long total, int Tlen, int D) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long t = idx % Tlen;
    long d = (idx / Tlen) % D;
    long b = idx / (static_cast<long>(D) * Tlen);
    out[(b * Tlen + t) * D + d] = in[(b * D + d) * Tlen + t];
}

__global__ void mamba_expand_A_kernel(float* A, const float* A_log, long total, int dstate, int head_dim) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long d = idx / dstate;
    int h = static_cast<int>(d / head_dim);
    float val = -expf(A_log[h]);
    A[idx] = val;
}

__global__ void mamba_expand_head_param_kernel(float* out, const float* param, long total, int head_dim) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int h = static_cast<int>(idx / head_dim);
    out[idx] = param[h];
}

__global__ void
mamba_reduce_dA_log_kernel(float* dA_log, const float* dA, const float* A, long total, int dstate, int head_dim) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long d = idx / dstate;
    int h = static_cast<int>(d / head_dim);
    atomicAdd(&dA_log[h], dA[idx] * A[idx]);
}

__global__ void mamba_reduce_head_param_kernel(float* d_param, const float* d_param_exp, long total, int head_dim) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int h = static_cast<int>(idx / head_dim);
    atomicAdd(&d_param[h], d_param_exp[idx]);
}

template <typename T>
__global__ void
mamba_reduce_delta_kernel(T* d_dt, const T* d_delta, long total, int Tlen, int D, int num_heads, int head_dim) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long t = idx % Tlen;
    long h = (idx / Tlen) % num_heads;
    long b = idx / (static_cast<long>(num_heads) * Tlen);
    float sum = 0.f;
    long base = (b * D + h * head_dim) * Tlen + t;
    for (int i = 0; i < head_dim; ++i) {
        sum += to_float(d_delta[base + i * Tlen]);
    }
    d_dt[idx] = from_float<T>(sum);
}

template <typename T>
__global__ void mamba_pack_dproj_kernel(T* d_proj,
                                        const T* d_gate,
                                        const T* d_conv_in,
                                        const T* d_delta,
                                        long total,
                                        int Tlen,
                                        int D,
                                        int conv_dim,
                                        int num_heads,
                                        int head_dim) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long k = idx % (D + conv_dim + num_heads);
    long bt = idx / (D + conv_dim + num_heads);
    long t = bt % Tlen;
    long b = bt / Tlen;

    if (k < D) {
        d_proj[idx] = d_gate[(b * Tlen + t) * D + k];
    } else if (k < D + conv_dim) {
        long c = k - D;
        d_proj[idx] = d_conv_in[(b * conv_dim + c) * Tlen + t];
    } else {
        // Reduce d_delta [B, D, T] back to per-head d_dt [B, T, num_heads]
        // by summing over head_dim elements for each head
        long h = k - D - conv_dim;
        float sum = 0.f;
        long base = (b * D + h * head_dim) * Tlen + t;
        for (int i = 0; i < head_dim; ++i) {
            sum += to_float(d_delta[base + i * Tlen]);
        }
        d_proj[idx] = from_float<T>(sum);
    }
}

template <typename T>
__global__ void mamba_group_rmsnorm_forward_kernel(const T* inp,
                                                   const T* weight,
                                                   T* out,
                                                   float* rstd,
                                                   int tokens,
                                                   int D,
                                                   int groups,
                                                   int group_size,
                                                   float eps) {
    int token = blockIdx.x;
    int group = blockIdx.y;
    if (token >= tokens || group >= groups) return;
    int tid = threadIdx.x;
    int base = token * D + group * group_size;

    float sum = 0.f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = to_float(inp[base + i]);
        sum += v * v;
    }
    // Shared reduction
    extern __shared__ float smem[];
    smem[tid] = sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) smem[tid] += smem[tid + offset];
        __syncthreads();
    }
    float r = rsqrtf(smem[0] / static_cast<float>(group_size) + eps);
    if (tid == 0) {
        rstd[token * groups + group] = r;
    }
    __syncthreads();
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = to_float(inp[base + i]);
        float w = to_float(weight[group * group_size + i]);
        out[base + i] = from_float<T>(v * r * w);
    }
}

template <typename T>
__global__ void mamba_group_rmsnorm_backward_dx_kernel(const T* dout,
                                                       const T* inp,
                                                       const T* weight,
                                                       const float* rstd,
                                                       T* dinp,
                                                       int tokens,
                                                       int D,
                                                       int groups,
                                                       int group_size) {
    int token = blockIdx.x;
    int group = blockIdx.y;
    if (token >= tokens || group >= groups) return;
    int tid = threadIdx.x;
    int base = token * D + group * group_size;

    float sum = 0.f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float x = to_float(inp[base + i]);
        float dy = to_float(dout[base + i]);
        float w = to_float(weight[group * group_size + i]);
        sum += dy * w * x;
    }
    extern __shared__ float smem[];
    smem[tid] = sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) smem[tid] += smem[tid + offset];
        __syncthreads();
    }
    float r = rstd[token * groups + group];
    float r3 = r * r * r;
    float inv_n = 1.0f / static_cast<float>(group_size);
    float coeff = r3 * inv_n * smem[0];

    for (int i = tid; i < group_size; i += blockDim.x) {
        float x = to_float(inp[base + i]);
        float dy = to_float(dout[base + i]);
        float w = to_float(weight[group * group_size + i]);
        float dx = dy * w * r - x * coeff;
        dinp[base + i] = from_float<T>(dx);
    }
}

template <typename T>
__global__ void mamba_group_rmsnorm_backward_dweight_kernel(float* dweight,
                                                            const T* dout,
                                                            const T* inp,
                                                            const float* rstd,
                                                            long total,
                                                            int D,
                                                            int groups,
                                                            int group_size) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long token = idx / D;
    long d = idx % D;
    int group = static_cast<int>(d / group_size);
    float r = rstd[token * groups + group];
    float grad = to_float(dout[idx]) * to_float(inp[idx]) * r;
    atomicAdd(&dweight[d], grad);
}

}  // namespace

// =============================================================================
// Public wrappers
// =============================================================================

void mamba_split_proj(Tensor& gate,
                      Tensor& conv_in,
                      Tensor& delta,
                      const Tensor& proj,
                      int B,
                      int Tlen,
                      int D,
                      int conv_dim,
                      int num_heads,
                      int head_dim,
                      cudaStream_t stream) {
    const long gate_total = static_cast<long>(B) * Tlen * D;
    const long conv_total = static_cast<long>(B) * conv_dim * Tlen;
    const long delta_total = static_cast<long>(B) * D * Tlen;
    const int proj_size = D + conv_dim + num_heads;

    const int threads = 256;
    if (proj.DType == ETensorDType::BF16) {
        mamba_copy_gate_kernel<<<div_up(gate_total, threads), threads, 0, stream>>>(gate.get<nv_bfloat16>(),
                                                                                    proj.get<nv_bfloat16>(),
                                                                                    gate_total,
                                                                                    D,
                                                                                    proj_size);
        mamba_copy_conv_in_kernel<<<div_up(conv_total, threads), threads, 0, stream>>>(conv_in.get<nv_bfloat16>(),
                                                                                       proj.get<nv_bfloat16>(),
                                                                                       conv_total,
                                                                                       Tlen,
                                                                                       D,
                                                                                       conv_dim,
                                                                                       proj_size);
        mamba_expand_delta_kernel<<<div_up(delta_total, threads), threads, 0, stream>>>(delta.get<nv_bfloat16>(),
                                                                                        proj.get<nv_bfloat16>(),
                                                                                        delta_total,
                                                                                        Tlen,
                                                                                        D,
                                                                                        conv_dim,
                                                                                        num_heads,
                                                                                        head_dim,
                                                                                        proj_size);
    } else if (proj.DType == ETensorDType::FP16) {
        mamba_copy_gate_kernel<<<div_up(gate_total, threads), threads, 0, stream>>>(gate.get<half>(),
                                                                                    proj.get<half>(),
                                                                                    gate_total,
                                                                                    D,
                                                                                    proj_size);
        mamba_copy_conv_in_kernel<<<div_up(conv_total, threads), threads, 0, stream>>>(conv_in.get<half>(),
                                                                                       proj.get<half>(),
                                                                                       conv_total,
                                                                                       Tlen,
                                                                                       D,
                                                                                       conv_dim,
                                                                                       proj_size);
        mamba_expand_delta_kernel<<<div_up(delta_total, threads), threads, 0, stream>>>(delta.get<half>(),
                                                                                        proj.get<half>(),
                                                                                        delta_total,
                                                                                        Tlen,
                                                                                        D,
                                                                                        conv_dim,
                                                                                        num_heads,
                                                                                        head_dim,
                                                                                        proj_size);
    } else {
        throw std::logic_error("mamba_split_proj: unsupported dtype");
    }
}

void mamba_split_conv_out(Tensor& u,
                          Tensor& B,
                          Tensor& C,
                          const Tensor& conv_out,
                          int Bsz,
                          int Tlen,
                          int D,
                          int groups,
                          int dstate,
                          cudaStream_t stream) {
    const long total = static_cast<long>(Bsz) * (D + 2 * groups * dstate) * Tlen;
    const int threads = 256;
    if (conv_out.DType == ETensorDType::BF16) {
        mamba_split_conv_out_kernel<<<div_up(total, threads), threads, 0, stream>>>(conv_out.get<nv_bfloat16>(),
                                                                                    u.get<nv_bfloat16>(),
                                                                                    B.get<nv_bfloat16>(),
                                                                                    C.get<nv_bfloat16>(),
                                                                                    total,
                                                                                    Tlen,
                                                                                    D,
                                                                                    groups,
                                                                                    dstate);
    } else if (conv_out.DType == ETensorDType::FP16) {
        mamba_split_conv_out_kernel<<<div_up(total, threads), threads, 0, stream>>>(conv_out.get<half>(),
                                                                                    u.get<half>(),
                                                                                    B.get<half>(),
                                                                                    C.get<half>(),
                                                                                    total,
                                                                                    Tlen,
                                                                                    D,
                                                                                    groups,
                                                                                    dstate);
    } else {
        throw std::logic_error("mamba_split_conv_out: unsupported dtype");
    }
}

void mamba_pack_conv_out(Tensor& d_conv_out,
                         const Tensor& d_u,
                         const Tensor& d_B,
                         const Tensor& d_C,
                         int Bsz,
                         int Tlen,
                         int D,
                         int groups,
                         int dstate,
                         cudaStream_t stream) {
    const long total = static_cast<long>(Bsz) * (D + 2 * groups * dstate) * Tlen;
    const int threads = 256;
    if (d_conv_out.DType == ETensorDType::BF16) {
        mamba_pack_conv_out_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_conv_out.get<nv_bfloat16>(),
                                                                                   d_u.get<nv_bfloat16>(),
                                                                                   d_B.get<float>(),
                                                                                   d_C.get<float>(),
                                                                                   total,
                                                                                   Tlen,
                                                                                   D,
                                                                                   groups,
                                                                                   dstate);
    } else if (d_conv_out.DType == ETensorDType::FP16) {
        mamba_pack_conv_out_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_conv_out.get<half>(),
                                                                                   d_u.get<half>(),
                                                                                   d_B.get<float>(),
                                                                                   d_C.get<float>(),
                                                                                   total,
                                                                                   Tlen,
                                                                                   D,
                                                                                   groups,
                                                                                   dstate);
    } else {
        throw std::logic_error("mamba_pack_conv_out: unsupported dtype");
    }
}

void mamba_transpose_btd_to_bdt(Tensor& out, const Tensor& inp, int B, int Tlen, int D, cudaStream_t stream) {
    const long total = static_cast<long>(B) * Tlen * D;
    const int threads = 256;
    if (inp.DType == ETensorDType::BF16) {
        mamba_transpose_btd_to_bdt_kernel<<<div_up(total, threads), threads, 0, stream>>>(out.get<nv_bfloat16>(),
                                                                                          inp.get<nv_bfloat16>(),
                                                                                          total,
                                                                                          Tlen,
                                                                                          D);
    } else if (inp.DType == ETensorDType::FP16) {
        mamba_transpose_btd_to_bdt_kernel<<<div_up(total, threads), threads, 0, stream>>>(out.get<half>(),
                                                                                          inp.get<half>(),
                                                                                          total,
                                                                                          Tlen,
                                                                                          D);
    } else {
        throw std::logic_error("mamba_transpose_btd_to_bdt: unsupported dtype");
    }
}

void mamba_transpose_bdt_to_btd(Tensor& out, const Tensor& inp, int B, int Tlen, int D, cudaStream_t stream) {
    const long total = static_cast<long>(B) * Tlen * D;
    const int threads = 256;
    if (inp.DType == ETensorDType::BF16) {
        mamba_transpose_bdt_to_btd_kernel<<<div_up(total, threads), threads, 0, stream>>>(out.get<nv_bfloat16>(),
                                                                                          inp.get<nv_bfloat16>(),
                                                                                          total,
                                                                                          Tlen,
                                                                                          D);
    } else if (inp.DType == ETensorDType::FP16) {
        mamba_transpose_bdt_to_btd_kernel<<<div_up(total, threads), threads, 0, stream>>>(out.get<half>(),
                                                                                          inp.get<half>(),
                                                                                          total,
                                                                                          Tlen,
                                                                                          D);
    } else {
        throw std::logic_error("mamba_transpose_bdt_to_btd: unsupported dtype");
    }
}

void mamba_expand_A(Tensor& A, const Tensor& A_log, int num_heads, int head_dim, int dstate, cudaStream_t stream) {
    (void)num_heads;
    const long total = static_cast<long>(head_dim) * num_heads * dstate;
    const int threads = 256;
    mamba_expand_A_kernel<<<div_up(total, threads), threads, 0, stream>>>(A.get<float>(),
                                                                          A_log.get<float>(),
                                                                          total,
                                                                          dstate,
                                                                          head_dim);
}

void mamba_expand_head_param(Tensor& out, const Tensor& param, int num_heads, int head_dim, cudaStream_t stream) {
    (void)num_heads;
    const long total = static_cast<long>(head_dim) * num_heads;
    const int threads = 256;
    mamba_expand_head_param_kernel<<<div_up(total, threads), threads, 0, stream>>>(out.get<float>(),
                                                                                   param.get<float>(),
                                                                                   total,
                                                                                   head_dim);
}

void mamba_reduce_dA_log(Tensor& dA_log,
                         const Tensor& dA,
                         const Tensor& A,
                         int num_heads,
                         int head_dim,
                         int dstate,
                         bool accumulate,
                         cudaStream_t stream) {
    if (!accumulate) {
        CUDA_CHECK(cudaMemsetAsync(dA_log.Data, 0, dA_log.bytes(), stream));
    }
    const long total = static_cast<long>(head_dim) * num_heads * dstate;
    const int threads = 256;
    mamba_reduce_dA_log_kernel<<<div_up(total, threads), threads, 0, stream>>>(dA_log.get<float>(),
                                                                               dA.get<float>(),
                                                                               A.get<float>(),
                                                                               total,
                                                                               dstate,
                                                                               head_dim);
}

void mamba_reduce_head_param(Tensor& d_param,
                             const Tensor& d_param_exp,
                             int num_heads,
                             int head_dim,
                             bool accumulate,
                             cudaStream_t stream) {
    if (!accumulate) {
        CUDA_CHECK(cudaMemsetAsync(d_param.Data, 0, d_param.bytes(), stream));
    }
    const long total = static_cast<long>(head_dim) * num_heads;
    const int threads = 256;
    mamba_reduce_head_param_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_param.get<float>(),
                                                                                   d_param_exp.get<float>(),
                                                                                   total,
                                                                                   head_dim);
}

void mamba_reduce_delta_to_dt(Tensor& d_dt,
                              const Tensor& d_delta,
                              int B,
                              int Tlen,
                              int num_heads,
                              int head_dim,
                              cudaStream_t stream) {
    const long total = static_cast<long>(B) * Tlen * num_heads;
    const int threads = 256;
    if (d_delta.DType == ETensorDType::BF16) {
        mamba_reduce_delta_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_dt.get<nv_bfloat16>(),
                                                                                  d_delta.get<nv_bfloat16>(),
                                                                                  total,
                                                                                  Tlen,
                                                                                  num_heads * head_dim,
                                                                                  num_heads,
                                                                                  head_dim);
    } else if (d_delta.DType == ETensorDType::FP16) {
        mamba_reduce_delta_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_dt.get<half>(),
                                                                                  d_delta.get<half>(),
                                                                                  total,
                                                                                  Tlen,
                                                                                  num_heads * head_dim,
                                                                                  num_heads,
                                                                                  head_dim);
    } else {
        throw std::logic_error("mamba_reduce_delta_to_dt: unsupported dtype");
    }
}

void mamba_pack_dproj(Tensor& d_proj,
                      const Tensor& d_gate,
                      const Tensor& d_conv_in,
                      const Tensor& d_delta,
                      int B,
                      int Tlen,
                      int D,
                      int conv_dim,
                      int num_heads,
                      int head_dim,
                      cudaStream_t stream) {
    const long total = static_cast<long>(B) * Tlen * (D + conv_dim + num_heads);
    const int threads = 256;
    if (d_proj.DType == ETensorDType::BF16) {
        mamba_pack_dproj_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_proj.get<nv_bfloat16>(),
                                                                                d_gate.get<nv_bfloat16>(),
                                                                                d_conv_in.get<nv_bfloat16>(),
                                                                                d_delta.get<nv_bfloat16>(),
                                                                                total,
                                                                                Tlen,
                                                                                D,
                                                                                conv_dim,
                                                                                num_heads,
                                                                                head_dim);
    } else if (d_proj.DType == ETensorDType::FP16) {
        mamba_pack_dproj_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_proj.get<half>(),
                                                                                d_gate.get<half>(),
                                                                                d_conv_in.get<half>(),
                                                                                d_delta.get<half>(),
                                                                                total,
                                                                                Tlen,
                                                                                D,
                                                                                conv_dim,
                                                                                num_heads,
                                                                                head_dim);
    } else {
        throw std::logic_error("mamba_pack_dproj: unsupported dtype");
    }
}

void mamba_group_rmsnorm_forward(Tensor& out,
                                 Tensor& rstd,
                                 const Tensor& inp,
                                 const Tensor& weight,
                                 float epsilon,
                                 int B,
                                 int Tlen,
                                 int D,
                                 int groups,
                                 cudaStream_t stream) {
    const int tokens = B * Tlen;
    const int group_size = D / groups;
    dim3 grid(tokens, groups, 1);
    const int threads = 256;
    const size_t smem = threads * sizeof(float);
    if (inp.DType == ETensorDType::BF16) {
        mamba_group_rmsnorm_forward_kernel<<<grid, threads, smem, stream>>>(inp.get<nv_bfloat16>(),
                                                                            weight.get<nv_bfloat16>(),
                                                                            out.get<nv_bfloat16>(),
                                                                            rstd.get<float>(),
                                                                            tokens,
                                                                            D,
                                                                            groups,
                                                                            group_size,
                                                                            epsilon);
    } else if (inp.DType == ETensorDType::FP16) {
        mamba_group_rmsnorm_forward_kernel<<<grid, threads, smem, stream>>>(inp.get<half>(),
                                                                            weight.get<half>(),
                                                                            out.get<half>(),
                                                                            rstd.get<float>(),
                                                                            tokens,
                                                                            D,
                                                                            groups,
                                                                            group_size,
                                                                            epsilon);
    } else {
        throw std::logic_error("mamba_group_rmsnorm_forward: unsupported dtype");
    }
}

void mamba_group_rmsnorm_backward_dx(Tensor& dinp,
                                     const Tensor& dout,
                                     const Tensor& inp,
                                     const Tensor& weight,
                                     const Tensor& rstd,
                                     int B,
                                     int Tlen,
                                     int D,
                                     int groups,
                                     cudaStream_t stream) {
    const int tokens = B * Tlen;
    const int group_size = D / groups;
    dim3 grid(tokens, groups, 1);
    const int threads = 256;
    const size_t smem = threads * sizeof(float);
    if (inp.DType == ETensorDType::BF16) {
        mamba_group_rmsnorm_backward_dx_kernel<<<grid, threads, smem, stream>>>(dout.get<nv_bfloat16>(),
                                                                                inp.get<nv_bfloat16>(),
                                                                                weight.get<nv_bfloat16>(),
                                                                                rstd.get<float>(),
                                                                                dinp.get<nv_bfloat16>(),
                                                                                tokens,
                                                                                D,
                                                                                groups,
                                                                                group_size);
    } else if (inp.DType == ETensorDType::FP16) {
        mamba_group_rmsnorm_backward_dx_kernel<<<grid, threads, smem, stream>>>(dout.get<half>(),
                                                                                inp.get<half>(),
                                                                                weight.get<half>(),
                                                                                rstd.get<float>(),
                                                                                dinp.get<half>(),
                                                                                tokens,
                                                                                D,
                                                                                groups,
                                                                                group_size);
    } else {
        throw std::logic_error("mamba_group_rmsnorm_backward_dx: unsupported dtype");
    }
}

void mamba_group_rmsnorm_backward_dweight_fp32(Tensor& dweight_fp32,
                                               const Tensor& dout,
                                               const Tensor& inp,
                                               const Tensor& rstd,
                                               int B,
                                               int Tlen,
                                               int D,
                                               int groups,
                                               cudaStream_t stream) {
    const long total = static_cast<long>(B) * Tlen * D;
    const int group_size = D / groups;
    const int threads = 256;
    CUDA_CHECK(cudaMemsetAsync(dweight_fp32.Data, 0, dweight_fp32.bytes(), stream));
    if (inp.DType == ETensorDType::BF16) {
        mamba_group_rmsnorm_backward_dweight_kernel<<<div_up(total, threads), threads, 0, stream>>>(
            dweight_fp32.get<float>(),
            dout.get<nv_bfloat16>(),
            inp.get<nv_bfloat16>(),
            rstd.get<float>(),
            total,
            D,
            groups,
            group_size);
    } else if (inp.DType == ETensorDType::FP16) {
        mamba_group_rmsnorm_backward_dweight_kernel<<<div_up(total, threads), threads, 0, stream>>>(
            dweight_fp32.get<float>(),
            dout.get<half>(),
            inp.get<half>(),
            rstd.get<float>(),
            total,
            D,
            groups,
            group_size);
    } else {
        throw std::logic_error("mamba_group_rmsnorm_backward_dweight_fp32: unsupported dtype");
    }
}

// -----------------------------------------------------------------------------
// Causal Conv1D wrappers
// -----------------------------------------------------------------------------

template <typename input_t, typename weight_t>
void causal_conv1d_fwd_cuda(ConvParamsBase& params, cudaStream_t stream);
template <typename input_t, typename weight_t>
void causal_conv1d_bwd_cuda(ConvParamsBwd& params, cudaStream_t stream);

void mamba_causal_conv1d_forward(Tensor& out,
                                 const Tensor& x,
                                 const Tensor& weight,
                                 const Tensor* bias,
                                 int B,
                                 int Tlen,
                                 int conv_dim,
                                 int kernel,
                                 bool silu,
                                 cudaStream_t stream, const int* cu_seqlens, int num_docs) {
    if (cu_seqlens) {
        auto launch = [&]<typename D>() {
            packed_convolution<D, false><<<dim3(div_up(Tlen, 256), B, conv_dim), 256, 0, stream>>>(
                reinterpret_cast<D*>(out.Data), reinterpret_cast<const D*>(x.Data),
                reinterpret_cast<const D*>(weight.Data), bias ? reinterpret_cast<const D*>(bias->Data) : nullptr,
                static_cast<const D*>(nullptr), nullptr, nullptr,
                Tlen, conv_dim, kernel, silu, cu_seqlens, num_docs);
        };
        if (x.DType == ETensorDType::BF16) launch.template operator()<nv_bfloat16>();
        else if (x.DType == ETensorDType::FP16) launch.template operator()<half>();
        else launch.template operator()<float>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ConvParamsBase params{};
    params.batch = B;
    params.dim = conv_dim;
    params.seqlen = Tlen;
    params.width = kernel;
    params.silu_activation = silu;

    params.x_batch_stride = conv_dim * Tlen;
    params.x_c_stride = Tlen;
    params.x_l_stride = 1;
    params.weight_c_stride = kernel;
    params.weight_width_stride = 1;
    params.out_batch_stride = conv_dim * Tlen;
    params.out_c_stride = Tlen;
    params.out_l_stride = 1;

    params.x_ptr = x.Data;
    params.weight_ptr = weight.Data;
    params.bias_ptr = bias ? bias->Data : nullptr;
    params.out_ptr = out.Data;

    params.conv_state_ptr = nullptr;
    params.cache_seqlens = nullptr;
    params.conv_state_indices_ptr = nullptr;
    params.seq_idx_ptr = nullptr;
    params.initial_states_ptr = nullptr;
    params.final_states_ptr = nullptr;
    params.conv_state_len = 0;

    if (x.DType == ETensorDType::BF16 && weight.DType == ETensorDType::BF16) {
        causal_conv1d_fwd_cuda<at::BFloat16, at::BFloat16>(params, stream);
    } else if (x.DType == ETensorDType::FP16 && weight.DType == ETensorDType::FP16) {
        causal_conv1d_fwd_cuda<at::Half, at::Half>(params, stream);
    } else if (x.DType == ETensorDType::FP32 && weight.DType == ETensorDType::FP32) {
        causal_conv1d_fwd_cuda<float, float>(params, stream);
    } else {
        throw std::logic_error("mamba_causal_conv1d_forward: unsupported dtype");
    }
}

void mamba_causal_conv1d_backward(Tensor& dx,
                                  Tensor& dweight_fp32,
                                  Tensor* dbias_fp32,
                                  const Tensor& x,
                                  const Tensor& weight,
                                  const Tensor* bias,
                                  const Tensor& dout,
                                  int B,
                                  int Tlen,
                                  int conv_dim,
                                  int kernel,
                                  bool silu,
                                  cudaStream_t stream, const int* cu_seqlens, int num_docs) {
    if (cu_seqlens) {
        auto launch = [&]<typename D>() {
            packed_convolution<D, true><<<dim3(div_up(Tlen, 256), B, conv_dim), 256, 0, stream>>>(
                reinterpret_cast<D*>(dx.Data), reinterpret_cast<const D*>(x.Data),
                reinterpret_cast<const D*>(weight.Data), bias ? reinterpret_cast<const D*>(bias->Data) : nullptr,
                reinterpret_cast<const D*>(dout.Data), reinterpret_cast<float*>(dweight_fp32.Data), dbias_fp32 ? reinterpret_cast<float*>(dbias_fp32->Data) : nullptr,
                Tlen, conv_dim, kernel, silu, cu_seqlens, num_docs);
        };
        if (x.DType == ETensorDType::BF16) launch.template operator()<nv_bfloat16>();
        else if (x.DType == ETensorDType::FP16) launch.template operator()<half>();
        else launch.template operator()<float>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (bias && !dbias_fp32) throw std::logic_error("mamba_causal_conv1d_backward: a bias needs its gradient buffer");
    ConvParamsBwd params{};
    params.batch = B;
    params.dim = conv_dim;
    params.seqlen = Tlen;
    params.width = kernel;
    params.silu_activation = silu;

    params.x_batch_stride = conv_dim * Tlen;
    params.x_c_stride = Tlen;
    params.x_l_stride = 1;
    params.weight_c_stride = kernel;
    params.weight_width_stride = 1;
    params.out_batch_stride = conv_dim * Tlen;
    params.out_c_stride = Tlen;
    params.out_l_stride = 1;

    params.dx_batch_stride = conv_dim * Tlen;
    params.dx_c_stride = Tlen;
    params.dx_l_stride = 1;
    params.dweight_c_stride = kernel;
    params.dweight_width_stride = 1;
    params.dout_batch_stride = conv_dim * Tlen;
    params.dout_c_stride = Tlen;
    params.dout_l_stride = 1;

    params.x_ptr = x.Data;
    params.weight_ptr = weight.Data;
    params.bias_ptr = bias ? bias->Data : nullptr;  // in the output the SiLU slope is taken at; dbias only with it
    params.out_ptr = nullptr;

    params.dx_ptr = dx.Data;
    params.dweight_ptr = dweight_fp32.Data;
    params.dbias_ptr = dbias_fp32 ? dbias_fp32->Data : nullptr;
    params.dout_ptr = dout.Data;

    params.conv_state_ptr = nullptr;
    params.cache_seqlens = nullptr;
    params.conv_state_indices_ptr = nullptr;
    params.seq_idx_ptr = nullptr;
    params.initial_states_ptr = nullptr;
    params.final_states_ptr = nullptr;
    params.conv_state_len = 0;

    params.dinitial_states_ptr = nullptr;
    params.dfinal_states_ptr = nullptr;
    params.dweight_workspace_ptr = nullptr;
    params.dbias_workspace_ptr = nullptr;
    params.dweight_workspace_batch_stride = 0;
    params.dweight_workspace_dim_stride = 0;
    params.dbias_workspace_batch_stride = 0;
    params.deterministic = false;

    if (x.DType == ETensorDType::BF16 && weight.DType == ETensorDType::BF16) {
        causal_conv1d_bwd_cuda<at::BFloat16, at::BFloat16>(params, stream);
    } else if (x.DType == ETensorDType::FP16 && weight.DType == ETensorDType::FP16) {
        causal_conv1d_bwd_cuda<at::Half, at::Half>(params, stream);
    } else if (x.DType == ETensorDType::FP32 && weight.DType == ETensorDType::FP32) {
        causal_conv1d_bwd_cuda<float, float>(params, stream);
    } else {
        throw std::logic_error("mamba_causal_conv1d_backward: unsupported dtype");
    }
}

// -----------------------------------------------------------------------------
// Chunked-sequence convolution carry in FP32
// -----------------------------------------------------------------------------
// Under chunked-sequence training each window's convolution reads the previous window's last kernel-1 inputs (the
// extended-input trick, ops/mamba_conv1d.cpp). Its backward hands the gradient with respect to those inputs to the
// previous window. These kernels keep that carry in FP32: the tail gradient is computed from the window's extended
// input with the dense kernel's arithmetic (fp32 tap chain, SiLU backward as (dout * sigmoid) * (1 + y * (1 -
// sigmoid))), and the previous window adds it to its input gradient with a single rounding.

namespace {

template <typename T>
__global__ void conv1d_chunk_tail_grad_kernel(float* d_tail, const T* x_ext, const T* weight, const T* bias,
                                              const T* dout_ext, long rows, int Tlen, int conv_dim, int kernel,
                                              bool silu) {
    const int km1 = kernel - 1;
    const long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * km1) return;
    const long row = idx / km1;
    const int s = static_cast<int>(idx % km1);
    const T* x = x_ext + row * Tlen;
    const T* dout = dout_ext + row * Tlen;
    const T* w = weight + (row % conv_dim) * kernel;
    const float b = bias ? to_float(bias[row % conv_dim]) : 0.f;
    auto grad = [&](int r) {
        float value = to_float(dout[r]);
        if (silu) {
            float y = b;
            for (int j = 0; j < kernel; ++j) {
                const int source = r - kernel + 1 + j;
                y += to_float(w[j]) * (source >= 0 ? to_float(x[source]) : 0.f);
            }
            const float sigmoid = 1.0f / (1.0f + expf(-y));
            value = value * sigmoid * (1.0f + y * (1.0f - sigmoid));
        }
        return value;
    };
    // Outputs before column kernel-1 belong to the previous window (their dout_ext columns are zero): skipped.
    float dx = 0.f;
    for (int j = 0; j < kernel; ++j) {
        const int dest = s + kernel - 1 - j;
        if (dest >= km1 && dest < Tlen) dx += to_float(w[j]) * grad(dest);
    }
    d_tail[idx] = dx;
}

template <typename T>
__global__ void conv1d_chunk_add_carry_kernel(T* dx, const float* carry, long rows, int T_len, int km1) {
    const long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * km1) return;
    const long row = idx / km1;
    const int j = static_cast<int>(idx % km1);
    T* dst = dx + row * T_len + (T_len - km1) + j;
    *dst = from_float<T>(to_float(*dst) + carry[idx]);
}

}  // namespace

void mamba_conv1d_chunk_tail_grad(float* d_tail,
                                  const Tensor& x_ext,
                                  const Tensor& weight,
                                  const Tensor* bias,
                                  const Tensor& dout_ext,
                                  int B,
                                  int Tlen,
                                  int conv_dim,
                                  int kernel,
                                  bool silu,
                                  cudaStream_t stream) {
    if (kernel < 2) return;
    if (x_ext.DType != weight.DType || x_ext.DType != dout_ext.DType) {
        throw std::logic_error("mamba_conv1d_chunk_tail_grad: x_ext, weight and dout_ext must share a dtype");
    }
    if (Tlen < kernel - 1) throw std::logic_error("mamba_conv1d_chunk_tail_grad: window shorter than the tail");
    const long rows = static_cast<long>(B) * conv_dim;
    const long n = rows * (kernel - 1);
    auto launch = [&]<typename D>() {
        conv1d_chunk_tail_grad_kernel<D><<<div_up(n, 256), 256, 0, stream>>>(
            d_tail, reinterpret_cast<const D*>(x_ext.Data), reinterpret_cast<const D*>(weight.Data),
            bias ? reinterpret_cast<const D*>(bias->Data) : nullptr, reinterpret_cast<const D*>(dout_ext.Data), rows,
            Tlen, conv_dim, kernel, silu);
    };
    if (x_ext.DType == ETensorDType::BF16) launch.template operator()<nv_bfloat16>();
    else if (x_ext.DType == ETensorDType::FP16) launch.template operator()<half>();
    else if (x_ext.DType == ETensorDType::FP32) launch.template operator()<float>();
    else throw std::logic_error("mamba_conv1d_chunk_tail_grad: unsupported dtype");
    CUDA_CHECK(cudaGetLastError());
}

void mamba_conv1d_chunk_add_carry(Tensor& dx, const float* carry, int B, int T, int conv_dim, int kernel,
                                  cudaStream_t stream) {
    if (kernel < 2) return;
    if (T < kernel - 1) throw std::logic_error("mamba_conv1d_chunk_add_carry: window shorter than the tail");
    const long rows = static_cast<long>(B) * conv_dim;
    const long n = rows * (kernel - 1);
    auto launch = [&]<typename D>() {
        conv1d_chunk_add_carry_kernel<D><<<div_up(n, 256), 256, 0, stream>>>(reinterpret_cast<D*>(dx.Data), carry,
                                                                              rows, T, kernel - 1);
    };
    if (dx.DType == ETensorDType::BF16) launch.template operator()<nv_bfloat16>();
    else if (dx.DType == ETensorDType::FP16) launch.template operator()<half>();
    else if (dx.DType == ETensorDType::FP32) launch.template operator()<float>();
    else throw std::logic_error("mamba_conv1d_chunk_add_carry: unsupported dtype");
    CUDA_CHECK(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// Selective scan wrappers
// -----------------------------------------------------------------------------

template <typename input_t, typename weight_t>
void selective_scan_fwd_cuda(SSMParamsBase& params, cudaStream_t stream);
template <typename input_t, typename weight_t>
void selective_scan_bwd_cuda(SSMParamsBwd& params, cudaStream_t stream);

void mamba_selective_scan_forward(Tensor& out,
                                  const Tensor& u,
                                  const Tensor& delta,
                                  const Tensor& A,
                                  const Tensor& B,
                                  const Tensor& C,
                                  const Tensor& D,
                                  const Tensor& delta_bias,
                                  float delta_min,
                                  float delta_max,
                                  Tensor& x,
                                  int Bsz,
                                  int Tlen,
                                  int Ddim,
                                  int dstate,
                                  int groups,
                                  int n_chunks,
                                  cudaStream_t stream) {
    SSMParamsBase params{};
    params.batch = Bsz;
    params.dim = Ddim;
    params.seqlen = Tlen;
    params.dstate = dstate;
    params.n_groups = groups;
    params.n_chunks = n_chunks;
    params.dim_ngroups_ratio = Ddim / groups;
    params.is_variable_B = true;
    params.is_variable_C = true;
    params.delta_softplus = true;
    params.delta_min = delta_min;
    params.delta_max = delta_max;

    params.A_ptr = A.Data;
    params.B_ptr = B.Data;
    params.C_ptr = C.Data;
    params.D_ptr = D.Data;
    params.u_ptr = u.Data;
    params.delta_ptr = delta.Data;
    params.delta_bias_ptr = delta_bias.Data;
    params.out_ptr = out.Data;
    params.x_ptr = x.Data;
    params.z_ptr = nullptr;
    params.out_z_ptr = nullptr;

    params.A_d_stride = dstate;
    params.A_dstate_stride = 1;
    params.B_batch_stride = groups * dstate * Tlen;
    params.B_group_stride = dstate * Tlen;
    params.B_dstate_stride = Tlen;
    params.C_batch_stride = groups * dstate * Tlen;
    params.C_group_stride = dstate * Tlen;
    params.C_dstate_stride = Tlen;
    params.u_batch_stride = Ddim * Tlen;
    params.u_d_stride = Tlen;
    params.delta_batch_stride = Ddim * Tlen;
    params.delta_d_stride = Tlen;
    params.out_batch_stride = Ddim * Tlen;
    params.out_d_stride = Tlen;

    if (u.DType == ETensorDType::BF16) {
        selective_scan_fwd_cuda<at::BFloat16, float>(params, stream);
    } else if (u.DType == ETensorDType::FP16) {
        selective_scan_fwd_cuda<at::Half, float>(params, stream);
    } else if (u.DType == ETensorDType::FP32) {
        selective_scan_fwd_cuda<float, float>(params, stream);
    } else {
        throw std::logic_error("mamba_selective_scan_forward: unsupported dtype");
    }
}

void mamba_selective_scan_backward(Tensor& du,
                                   Tensor& ddelta,
                                   Tensor& dA,
                                   Tensor& dB,
                                   Tensor& dC,
                                   Tensor* dD,
                                   Tensor* ddelta_bias,
                                   const Tensor& u,
                                   const Tensor& delta,
                                   const Tensor& A,
                                   const Tensor& B,
                                   const Tensor& C,
                                   const Tensor& D,
                                   const Tensor& delta_bias,
                                   float delta_min,
                                   float delta_max,
                                   const Tensor& dout,
                                   Tensor& x,
                                   int Bsz,
                                   int Tlen,
                                   int Ddim,
                                   int dstate,
                                   int groups,
                                   int n_chunks,
                                   cudaStream_t stream) {
    SSMParamsBwd params{};
    params.batch = Bsz;
    params.dim = Ddim;
    params.seqlen = Tlen;
    params.dstate = dstate;
    params.n_groups = groups;
    params.n_chunks = n_chunks;
    params.dim_ngroups_ratio = Ddim / groups;
    params.is_variable_B = true;
    params.is_variable_C = true;
    params.delta_softplus = true;
    params.delta_min = delta_min;
    params.delta_max = delta_max;

    params.A_ptr = A.Data;
    params.B_ptr = B.Data;
    params.C_ptr = C.Data;
    params.D_ptr = D.Data;
    params.u_ptr = u.Data;
    params.delta_ptr = delta.Data;
    params.delta_bias_ptr = delta_bias.Data;
    params.out_ptr = dout.Data;  // not used
    params.x_ptr = x.Data;
    params.z_ptr = nullptr;
    params.out_z_ptr = nullptr;

    params.A_d_stride = dstate;
    params.A_dstate_stride = 1;
    params.B_batch_stride = groups * dstate * Tlen;
    params.B_group_stride = dstate * Tlen;
    params.B_dstate_stride = Tlen;
    params.C_batch_stride = groups * dstate * Tlen;
    params.C_group_stride = dstate * Tlen;
    params.C_dstate_stride = Tlen;
    params.u_batch_stride = Ddim * Tlen;
    params.u_d_stride = Tlen;
    params.delta_batch_stride = Ddim * Tlen;
    params.delta_d_stride = Tlen;
    params.out_batch_stride = Ddim * Tlen;
    params.out_d_stride = Tlen;

    params.dout_ptr = dout.Data;
    params.du_ptr = du.Data;
    params.dA_ptr = dA.Data;
    params.dB_ptr = dB.Data;
    params.dC_ptr = dC.Data;
    params.dD_ptr = dD ? dD->Data : nullptr;
    params.ddelta_ptr = ddelta.Data;
    params.ddelta_bias_ptr = ddelta_bias ? ddelta_bias->Data : nullptr;
    params.dz_ptr = nullptr;

    params.dout_batch_stride = Ddim * Tlen;
    params.dout_d_stride = Tlen;
    params.dA_d_stride = dstate;
    params.dA_dstate_stride = 1;
    params.dB_batch_stride = groups * dstate * Tlen;
    params.dB_group_stride = dstate * Tlen;
    params.dB_d_stride = 0;
    params.dB_dstate_stride = Tlen;
    params.dC_batch_stride = groups * dstate * Tlen;
    params.dC_group_stride = dstate * Tlen;
    params.dC_d_stride = 0;
    params.dC_dstate_stride = Tlen;
    params.du_batch_stride = Ddim * Tlen;
    params.du_d_stride = Tlen;
    params.ddelta_batch_stride = Ddim * Tlen;
    params.ddelta_d_stride = Tlen;

    if (u.DType == ETensorDType::BF16) {
        selective_scan_bwd_cuda<at::BFloat16, float>(params, stream);
    } else if (u.DType == ETensorDType::FP16) {
        selective_scan_bwd_cuda<at::Half, float>(params, stream);
    } else if (u.DType == ETensorDType::FP32) {
        selective_scan_bwd_cuda<float, float>(params, stream);
    } else {
        throw std::logic_error("mamba_selective_scan_backward: unsupported dtype");
    }
}

// -----------------------------------------------------------------------------
// Simple element-wise multiply kernel for gated operations
// -----------------------------------------------------------------------------

namespace {

template <typename T>
__global__ void elementwise_mul_kernel(T* out, const T* a, const T* b, long total) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float va = to_float(a[idx]);
    float vb = to_float(b[idx]);
    out[idx] = from_float<T>(va * vb);
}

// FP32 specialization
template <>
__global__ void elementwise_mul_kernel<float>(float* out, const float* a, const float* b, long total) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = a[idx] * b[idx];
}

}  // namespace

void elementwise_mul(nv_bfloat16* out, const nv_bfloat16* a, const nv_bfloat16* b, long total, cudaStream_t stream) {
    const int threads = 256;
    elementwise_mul_kernel<<<div_up(total, threads), threads, 0, stream>>>(out, a, b, total);
}

void elementwise_mul(half* out, const half* a, const half* b, long total, cudaStream_t stream) {
    const int threads = 256;
    elementwise_mul_kernel<<<div_up(total, threads), threads, 0, stream>>>(out, a, b, total);
}

void elementwise_mul(float* out, const float* a, const float* b, long total, cudaStream_t stream) {
    const int threads = 256;
    elementwise_mul_kernel<<<div_up(total, threads), threads, 0, stream>>>(out, a, b, total);
}

// -----------------------------------------------------------------------------
// Broadcast row-scale: out[i,j] = data[i,j] * scale[i]
// shape: (N, M) * (N, 1) -> (N, M)
//
// Grid: (ceil(M/4/blockDim.x), N)  — one row per blockIdx.y, vectorized 8-byte loads.
// Each thread processes 4 elements (128-bit load/store for bf16/fp16, or 4 floats).
// The per-row scale is loaded once into shared memory (broadcast across all threads in row).
// -----------------------------------------------------------------------------

template <typename T, int VEC>
__global__ void
scale_rows_kernel(T* __restrict__ out, const T* __restrict__ data, const T* __restrict__ scale, long M) {
    const long row = blockIdx.y;
    const float s = to_float(scale[row]);
    const long base = row * M;
    // Each thread handles VEC consecutive elements
    long col = (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x) * VEC;
    if (col + VEC <= M) {
        // Vectorized path: load VEC elements at once
        using Vec = typename std::
            conditional<sizeof(T) == 2, typename std::conditional<VEC == 8, uint4, uint2>::type, float4>::type;
        Vec v = *reinterpret_cast<const Vec*>(&data[base + col]);
        T* elems = reinterpret_cast<T*>(&v);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
            elems[i] = from_float<T>(to_float(elems[i]) * s);
        }
        *reinterpret_cast<Vec*>(&out[base + col]) = v;
    } else {
        // Tail elements
        for (long i = col; i < M; ++i) {
            out[base + i] = from_float<T>(to_float(data[base + i]) * s);
        }
    }
}

// FP32 specialization (no to_float/from_float overhead)
template <>
__global__ void scale_rows_kernel<float, 4>(float* __restrict__ out,
                                            const float* __restrict__ data,
                                            const float* __restrict__ scale,
                                            long M) {
    const long row = blockIdx.y;
    const float s = scale[row];
    const long base = row * M;
    long col = (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (col + 4 <= M) {
        float4 v = *reinterpret_cast<const float4*>(&data[base + col]);
        v.x *= s;
        v.y *= s;
        v.z *= s;
        v.w *= s;
        *reinterpret_cast<float4*>(&out[base + col]) = v;
    } else {
        for (long i = col; i < M; ++i) {
            out[base + i] = data[base + i] * s;
        }
    }
}

void scale_rows(nv_bfloat16* out,
                const nv_bfloat16* data,
                const nv_bfloat16* scale,
                long N,
                long M,
                cudaStream_t stream) {
    constexpr int VEC = 8;  // 8 x bf16 = 128 bits
    const int threads = 256;
    dim3 grid(div_up(M, threads * VEC), static_cast<unsigned>(N));
    scale_rows_kernel<nv_bfloat16, VEC><<<grid, threads, 0, stream>>>(out, data, scale, M);
}

void scale_rows(half* out, const half* data, const half* scale, long N, long M, cudaStream_t stream) {
    constexpr int VEC = 8;
    const int threads = 256;
    dim3 grid(div_up(M, threads * VEC), static_cast<unsigned>(N));
    scale_rows_kernel<half, VEC><<<grid, threads, 0, stream>>>(out, data, scale, M);
}

void scale_rows(float* out, const float* data, const float* scale, long N, long M, cudaStream_t stream) {
    constexpr int VEC = 4;  // 4 x fp32 = 128 bits
    const int threads = 256;
    dim3 grid(div_up(M, threads * VEC), static_cast<unsigned>(N));
    scale_rows_kernel<float, VEC><<<grid, threads, 0, stream>>>(out, data, scale, M);
}

// -----------------------------------------------------------------------------
// Row-reduce multiply: out[i] = sum_j(a[i,j] * b[i,j])
// shape: (N, M) -> (N, 1)
// One block per row, block-level reduction via shared memory.
// -----------------------------------------------------------------------------

template <typename T>
__global__ void reduce_row_mul_kernel(T* __restrict__ out, const T* __restrict__ a, const T* __restrict__ b, long M) {
    extern __shared__ float smem[];
    const long row = blockIdx.x;
    const long base = row * M;
    float sum = 0.0f;
    for (long j = threadIdx.x; j < M; j += blockDim.x) {
        sum += to_float(a[base + j]) * to_float(b[base + j]);
    }
    smem[threadIdx.x] = sum;
    __syncthreads();
    // Block reduce
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[row] = from_float<T>(smem[0]);
}

void reduce_row_mul(nv_bfloat16* out, const nv_bfloat16* a, const nv_bfloat16* b, long N, long M, cudaStream_t stream) {
    const int threads = 256;
    reduce_row_mul_kernel<<<static_cast<unsigned>(N), threads, threads * sizeof(float), stream>>>(out, a, b, M);
}

void reduce_row_mul(half* out, const half* a, const half* b, long N, long M, cudaStream_t stream) {
    const int threads = 256;
    reduce_row_mul_kernel<<<static_cast<unsigned>(N), threads, threads * sizeof(float), stream>>>(out, a, b, M);
}

void reduce_row_mul(float* out, const float* a, const float* b, long N, long M, cudaStream_t stream) {
    const int threads = 256;
    reduce_row_mul_kernel<<<static_cast<unsigned>(N), threads, threads * sizeof(float), stream>>>(out, a, b, M);
}

namespace {

__device__ __forceinline__ float softplus_stable(float x) {
    // Stable softplus: log(1 + exp(x))
    // For large x, softplus(x) ~= x.
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

template <typename TOut, typename TIn, typename TParam>
__global__ void
qwen3_5_decay_forward_kernel(TOut* out, const TIn* a, const TParam* a_log, const TParam* dt_bias, long total, int H) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int h = static_cast<int>(idx % H);
    const float af = to_float(a[idx]);
    const float A = to_float(a_log[h]);
    const float dt = to_float(dt_bias[h]);
    const float x = af + dt;
    const float sp = softplus_stable(x);
    const float g = -expf(A) * sp;
    out[idx] = from_float<TOut>(g);
}

template <typename TIn, typename TGrad, typename TParam>
__global__ void qwen3_5_decay_backward_kernel(TIn* d_a,
                                              float* d_a_log,
                                              float* d_dt_bias,
                                              const TGrad* d_out,
                                              const TIn* a,
                                              const TParam* a_log,
                                              const TParam* dt_bias,
                                              long total,
                                              int H) {
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int h = static_cast<int>(idx % H);

    const float dout = to_float(d_out[idx]);
    const float af = to_float(a[idx]);
    const float A = to_float(a_log[h]);
    const float dt = to_float(dt_bias[h]);
    const float x = af + dt;
    const float expA = expf(A);
    const float sig = 1.0f / (1.0f + expf(-x));
    const float sp = softplus_stable(x);

    const float dga = -expA * sig;  // dg/da and dg/ddt_bias
    d_a[idx] = from_float<TIn>(dout * dga);
    atomicAdd(&d_a_log[h], dout * (-expA * sp));  // dg/dA_log
    atomicAdd(&d_dt_bias[h], dout * dga);
}

template <typename T>
__global__ void
repeat_interleave_heads_forward_kernel(T* out, const T* inp, int B, int Tlen, int H_in, int D, int repeats) {
    const int H_out = H_in * repeats;
    const long total = static_cast<long>(B) * Tlen * H_out * D;
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int d = static_cast<int>(idx % D);
    long t0 = idx / D;
    const int h_out = static_cast<int>(t0 % H_out);
    t0 /= H_out;
    const int t = static_cast<int>(t0 % Tlen);
    const int b = static_cast<int>(t0 / Tlen);
    const int h_in = h_out / repeats;

    const long in_idx = (((static_cast<long>(b) * Tlen + t) * H_in + h_in) * D + d);
    out[idx] = inp[in_idx];
}

template <typename T>
__global__ void
repeat_interleave_heads_backward_kernel(T* d_inp, const T* d_out, int B, int Tlen, int H_in, int D, int repeats) {
    const long total = static_cast<long>(B) * Tlen * H_in * D;
    long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int d = static_cast<int>(idx % D);
    long t0 = idx / D;
    const int h_in = static_cast<int>(t0 % H_in);
    t0 /= H_in;
    const int t = static_cast<int>(t0 % Tlen);
    const int b = static_cast<int>(t0 / Tlen);

    const int base_h_out = h_in * repeats;
    const int H_out = H_in * repeats;
    float acc = 0.0f;
    for (int r = 0; r < repeats; ++r) {
        const int h_out = base_h_out + r;
        const long out_idx = (((static_cast<long>(b) * Tlen + t) * H_out + h_out) * D + d);
        acc += to_float(d_out[out_idx]);
    }
    d_inp[idx] = from_float<T>(acc);
}

template <typename TOut, typename TIn, typename TParam>
void launch_qwen3_5_decay_forward(TOut* out,
                                  const TIn* a,
                                  const TParam* a_log,
                                  const TParam* dt_bias,
                                  long total,
                                  int H,
                                  cudaStream_t stream) {
    const int threads = 256;
    qwen3_5_decay_forward_kernel<<<div_up(total, threads), threads, 0, stream>>>(out, a, a_log, dt_bias, total, H);
}

template <typename TIn, typename TGrad, typename TParam>
void launch_qwen3_5_decay_backward(TIn* d_a,
                                   float* d_a_log,
                                   float* d_dt_bias,
                                   const TGrad* d_out,
                                   const TIn* a,
                                   const TParam* a_log,
                                   const TParam* dt_bias,
                                   long total,
                                   int H,
                                   cudaStream_t stream) {
    const int threads = 256;
    qwen3_5_decay_backward_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_a,
                                                                                  d_a_log,
                                                                                  d_dt_bias,
                                                                                  d_out,
                                                                                  a,
                                                                                  a_log,
                                                                                  dt_bias,
                                                                                  total,
                                                                                  H);
}

template <typename T>
void launch_repeat_interleave_heads_forward(T* out,
                                            const T* inp,
                                            int B,
                                            int Tlen,
                                            int H_in,
                                            int D,
                                            int repeats,
                                            cudaStream_t stream) {
    const int H_out = H_in * repeats;
    const long total = static_cast<long>(B) * Tlen * H_out * D;
    const int threads = 256;
    repeat_interleave_heads_forward_kernel<<<div_up(total, threads), threads, 0, stream>>>(out,
                                                                                           inp,
                                                                                           B,
                                                                                           Tlen,
                                                                                           H_in,
                                                                                           D,
                                                                                           repeats);
}

template <typename T>
void launch_repeat_interleave_heads_backward(T* d_inp,
                                             const T* d_out,
                                             int B,
                                             int Tlen,
                                             int H_in,
                                             int D,
                                             int repeats,
                                             cudaStream_t stream) {
    const long total = static_cast<long>(B) * Tlen * H_in * D;
    const int threads = 256;
    repeat_interleave_heads_backward_kernel<<<div_up(total, threads), threads, 0, stream>>>(d_inp,
                                                                                            d_out,
                                                                                            B,
                                                                                            Tlen,
                                                                                            H_in,
                                                                                            D,
                                                                                            repeats);
}

}  // namespace

void qwen3_5_decay_forward(Tensor& out,
                           const Tensor& a,
                           const Tensor& A_log,
                           const Tensor& dt_bias,
                           cudaStream_t stream) {
    if (a.Rank != 3 || A_log.Rank != 1 || dt_bias.Rank != 1) {
        throw std::logic_error("qwen3_5_decay_forward: invalid ranks");
    }
    const int H = static_cast<int>(a.Sizes[2]);
    const long total = a.nelem();
    if (A_log.Sizes[0] != H || dt_bias.Sizes[0] != H) {
        throw std::logic_error("qwen3_5_decay_forward: head dimension mismatch");
    }

    if (a.DType == ETensorDType::BF16) {
        if (out.DType == ETensorDType::FP32) {
            if (A_log.DType == ETensorDType::BF16 && dt_bias.DType == ETensorDType::BF16) {
                launch_qwen3_5_decay_forward(out.get<float>(),
                                             a.get<nv_bfloat16>(),
                                             A_log.get<nv_bfloat16>(),
                                             dt_bias.get<nv_bfloat16>(),
                                             total,
                                             H,
                                             stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_forward(out.get<float>(),
                                             a.get<nv_bfloat16>(),
                                             A_log.get<float>(),
                                             dt_bias.get<float>(),
                                             total,
                                             H,
                                             stream);
            } else {
                throw std::logic_error("qwen3_5_decay_forward: unsupported A_log/dt_bias dtype combo");
            }
        } else if (out.DType == ETensorDType::BF16) {
            if (A_log.DType == ETensorDType::BF16 && dt_bias.DType == ETensorDType::BF16) {
                launch_qwen3_5_decay_forward(out.get<nv_bfloat16>(),
                                             a.get<nv_bfloat16>(),
                                             A_log.get<nv_bfloat16>(),
                                             dt_bias.get<nv_bfloat16>(),
                                             total,
                                             H,
                                             stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_forward(out.get<nv_bfloat16>(),
                                             a.get<nv_bfloat16>(),
                                             A_log.get<float>(),
                                             dt_bias.get<float>(),
                                             total,
                                             H,
                                             stream);
            } else {
                throw std::logic_error("qwen3_5_decay_forward: unsupported A_log/dt_bias dtype combo");
            }
        } else {
            throw std::logic_error("qwen3_5_decay_forward: unsupported output dtype for BF16 input");
        }
    } else if (a.DType == ETensorDType::FP16) {
        if (out.DType == ETensorDType::FP32) {
            if (A_log.DType == ETensorDType::FP16 && dt_bias.DType == ETensorDType::FP16) {
                launch_qwen3_5_decay_forward(out.get<float>(),
                                             a.get<half>(),
                                             A_log.get<half>(),
                                             dt_bias.get<half>(),
                                             total,
                                             H,
                                             stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_forward(out.get<float>(),
                                             a.get<half>(),
                                             A_log.get<float>(),
                                             dt_bias.get<float>(),
                                             total,
                                             H,
                                             stream);
            } else {
                throw std::logic_error("qwen3_5_decay_forward: unsupported A_log/dt_bias dtype combo");
            }
        } else if (out.DType == ETensorDType::FP16) {
            if (A_log.DType == ETensorDType::FP16 && dt_bias.DType == ETensorDType::FP16) {
                launch_qwen3_5_decay_forward(out.get<half>(),
                                             a.get<half>(),
                                             A_log.get<half>(),
                                             dt_bias.get<half>(),
                                             total,
                                             H,
                                             stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_forward(out.get<half>(),
                                             a.get<half>(),
                                             A_log.get<float>(),
                                             dt_bias.get<float>(),
                                             total,
                                             H,
                                             stream);
            } else {
                throw std::logic_error("qwen3_5_decay_forward: unsupported A_log/dt_bias dtype combo");
            }
        } else {
            throw std::logic_error("qwen3_5_decay_forward: unsupported output dtype for FP16 input");
        }
    } else if (a.DType == ETensorDType::FP32) {
        if (out.DType != ETensorDType::FP32) {
            throw std::logic_error("qwen3_5_decay_forward: FP32 input requires FP32 output");
        }
        if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
            launch_qwen3_5_decay_forward(out.get<float>(),
                                         a.get<float>(),
                                         A_log.get<float>(),
                                         dt_bias.get<float>(),
                                         total,
                                         H,
                                         stream);
        } else if (A_log.DType == ETensorDType::BF16 && dt_bias.DType == ETensorDType::BF16) {
            launch_qwen3_5_decay_forward(out.get<float>(),
                                         a.get<float>(),
                                         A_log.get<nv_bfloat16>(),
                                         dt_bias.get<nv_bfloat16>(),
                                         total,
                                         H,
                                         stream);
        } else if (A_log.DType == ETensorDType::FP16 && dt_bias.DType == ETensorDType::FP16) {
            launch_qwen3_5_decay_forward(out.get<float>(),
                                         a.get<float>(),
                                         A_log.get<half>(),
                                         dt_bias.get<half>(),
                                         total,
                                         H,
                                         stream);
        } else {
            throw std::logic_error("qwen3_5_decay_forward: unsupported A_log/dt_bias dtype combo");
        }
    } else {
        throw std::logic_error("qwen3_5_decay_forward: unsupported dtype");
    }
}

void qwen3_5_decay_backward(Tensor& d_a,
                            Tensor& d_A_log,
                            Tensor& d_dt_bias,
                            const Tensor& d_out,
                            const Tensor& a,
                            const Tensor& A_log,
                            const Tensor& dt_bias,
                            cudaStream_t stream) {
    if (d_out.Rank != 3 || a.Rank != 3 || A_log.Rank != 1 || dt_bias.Rank != 1) {
        throw std::logic_error("qwen3_5_decay_backward: invalid ranks");
    }
    if (d_a.DType != a.DType) {
        throw std::logic_error("qwen3_5_decay_backward: d_a dtype must match a dtype");
    }
    if (d_A_log.DType != ETensorDType::FP32 || d_dt_bias.DType != ETensorDType::FP32) {
        throw std::logic_error("qwen3_5_decay_backward: d_A_log and d_dt_bias must be FP32");
    }
    const int H = static_cast<int>(a.Sizes[2]);
    const long total = a.nelem();

    fill_zero(d_A_log, stream);
    fill_zero(d_dt_bias, stream);

    if (a.DType == ETensorDType::BF16) {
        if (d_out.DType == ETensorDType::BF16) {
            if (A_log.DType == ETensorDType::BF16 && dt_bias.DType == ETensorDType::BF16) {
                launch_qwen3_5_decay_backward(d_a.get<nv_bfloat16>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<nv_bfloat16>(),
                                              a.get<nv_bfloat16>(),
                                              A_log.get<nv_bfloat16>(),
                                              dt_bias.get<nv_bfloat16>(),
                                              total,
                                              H,
                                              stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_backward(d_a.get<nv_bfloat16>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<nv_bfloat16>(),
                                              a.get<nv_bfloat16>(),
                                              A_log.get<float>(),
                                              dt_bias.get<float>(),
                                              total,
                                              H,
                                              stream);
            } else {
                throw std::logic_error("qwen3_5_decay_backward: unsupported A_log/dt_bias dtype combo");
            }
        } else if (d_out.DType == ETensorDType::FP32) {
            if (A_log.DType == ETensorDType::BF16 && dt_bias.DType == ETensorDType::BF16) {
                launch_qwen3_5_decay_backward(d_a.get<nv_bfloat16>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<float>(),
                                              a.get<nv_bfloat16>(),
                                              A_log.get<nv_bfloat16>(),
                                              dt_bias.get<nv_bfloat16>(),
                                              total,
                                              H,
                                              stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_backward(d_a.get<nv_bfloat16>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<float>(),
                                              a.get<nv_bfloat16>(),
                                              A_log.get<float>(),
                                              dt_bias.get<float>(),
                                              total,
                                              H,
                                              stream);
            } else {
                throw std::logic_error("qwen3_5_decay_backward: unsupported A_log/dt_bias dtype combo");
            }
        } else {
            throw std::logic_error("qwen3_5_decay_backward: unsupported d_out dtype for BF16 input");
        }
    } else if (a.DType == ETensorDType::FP16) {
        if (d_out.DType == ETensorDType::FP16) {
            if (A_log.DType == ETensorDType::FP16 && dt_bias.DType == ETensorDType::FP16) {
                launch_qwen3_5_decay_backward(d_a.get<half>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<half>(),
                                              a.get<half>(),
                                              A_log.get<half>(),
                                              dt_bias.get<half>(),
                                              total,
                                              H,
                                              stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_backward(d_a.get<half>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<half>(),
                                              a.get<half>(),
                                              A_log.get<float>(),
                                              dt_bias.get<float>(),
                                              total,
                                              H,
                                              stream);
            } else {
                throw std::logic_error("qwen3_5_decay_backward: unsupported A_log/dt_bias dtype combo");
            }
        } else if (d_out.DType == ETensorDType::FP32) {
            if (A_log.DType == ETensorDType::FP16 && dt_bias.DType == ETensorDType::FP16) {
                launch_qwen3_5_decay_backward(d_a.get<half>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<float>(),
                                              a.get<half>(),
                                              A_log.get<half>(),
                                              dt_bias.get<half>(),
                                              total,
                                              H,
                                              stream);
            } else if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
                launch_qwen3_5_decay_backward(d_a.get<half>(),
                                              d_A_log.get<float>(),
                                              d_dt_bias.get<float>(),
                                              d_out.get<float>(),
                                              a.get<half>(),
                                              A_log.get<float>(),
                                              dt_bias.get<float>(),
                                              total,
                                              H,
                                              stream);
            } else {
                throw std::logic_error("qwen3_5_decay_backward: unsupported A_log/dt_bias dtype combo");
            }
        } else {
            throw std::logic_error("qwen3_5_decay_backward: unsupported d_out dtype for FP16 input");
        }
    } else if (a.DType == ETensorDType::FP32 && d_out.DType == ETensorDType::FP32) {
        if (A_log.DType == ETensorDType::FP32 && dt_bias.DType == ETensorDType::FP32) {
            launch_qwen3_5_decay_backward(d_a.get<float>(),
                                          d_A_log.get<float>(),
                                          d_dt_bias.get<float>(),
                                          d_out.get<float>(),
                                          a.get<float>(),
                                          A_log.get<float>(),
                                          dt_bias.get<float>(),
                                          total,
                                          H,
                                          stream);
        } else if (A_log.DType == ETensorDType::BF16 && dt_bias.DType == ETensorDType::BF16) {
            launch_qwen3_5_decay_backward(d_a.get<float>(),
                                          d_A_log.get<float>(),
                                          d_dt_bias.get<float>(),
                                          d_out.get<float>(),
                                          a.get<float>(),
                                          A_log.get<nv_bfloat16>(),
                                          dt_bias.get<nv_bfloat16>(),
                                          total,
                                          H,
                                          stream);
        } else if (A_log.DType == ETensorDType::FP16 && dt_bias.DType == ETensorDType::FP16) {
            launch_qwen3_5_decay_backward(d_a.get<float>(),
                                          d_A_log.get<float>(),
                                          d_dt_bias.get<float>(),
                                          d_out.get<float>(),
                                          a.get<float>(),
                                          A_log.get<half>(),
                                          dt_bias.get<half>(),
                                          total,
                                          H,
                                          stream);
        } else {
            throw std::logic_error("qwen3_5_decay_backward: unsupported A_log/dt_bias dtype combo");
        }
    } else {
        throw std::logic_error("qwen3_5_decay_backward: unsupported dtype");
    }
}

void repeat_interleave_heads_forward(Tensor& out, const Tensor& inp, int repeats, cudaStream_t stream) {
    if (repeats <= 0) {
        throw std::logic_error("repeat_interleave_heads_forward: repeats must be > 0");
    }
    if (inp.Rank != 4 || out.Rank != 4) {
        throw std::logic_error("repeat_interleave_heads_forward: rank must be 4");
    }
    const int B = static_cast<int>(inp.Sizes[0]);
    const int Tlen = static_cast<int>(inp.Sizes[1]);
    const int H_in = static_cast<int>(inp.Sizes[2]);
    const int D = static_cast<int>(inp.Sizes[3]);
    if (out.Sizes[0] != B || out.Sizes[1] != Tlen || out.Sizes[2] != static_cast<long>(H_in * repeats) ||
        out.Sizes[3] != D) {
        throw std::logic_error("repeat_interleave_heads_forward: output shape mismatch");
    }
    if (inp.DType != out.DType) {
        throw std::logic_error("repeat_interleave_heads_forward: dtype mismatch");
    }

    if (inp.DType == ETensorDType::BF16) {
        launch_repeat_interleave_heads_forward(out.get<nv_bfloat16>(),
                                               inp.get<nv_bfloat16>(),
                                               B,
                                               Tlen,
                                               H_in,
                                               D,
                                               repeats,
                                               stream);
    } else if (inp.DType == ETensorDType::FP16) {
        launch_repeat_interleave_heads_forward(out.get<half>(), inp.get<half>(), B, Tlen, H_in, D, repeats, stream);
    } else if (inp.DType == ETensorDType::FP32) {
        launch_repeat_interleave_heads_forward(out.get<float>(), inp.get<float>(), B, Tlen, H_in, D, repeats, stream);
    } else {
        throw std::logic_error("repeat_interleave_heads_forward: unsupported dtype");
    }
}

void repeat_interleave_heads_backward(Tensor& d_inp, const Tensor& d_out, int repeats, cudaStream_t stream) {
    if (repeats <= 0) {
        throw std::logic_error("repeat_interleave_heads_backward: repeats must be > 0");
    }
    if (d_inp.Rank != 4 || d_out.Rank != 4) {
        throw std::logic_error("repeat_interleave_heads_backward: rank must be 4");
    }
    const int B = static_cast<int>(d_inp.Sizes[0]);
    const int Tlen = static_cast<int>(d_inp.Sizes[1]);
    const int H_in = static_cast<int>(d_inp.Sizes[2]);
    const int D = static_cast<int>(d_inp.Sizes[3]);
    if (d_out.Sizes[0] != B || d_out.Sizes[1] != Tlen || d_out.Sizes[2] != static_cast<long>(H_in * repeats) ||
        d_out.Sizes[3] != D) {
        throw std::logic_error("repeat_interleave_heads_backward: output shape mismatch");
    }
    if (d_inp.DType != d_out.DType) {
        throw std::logic_error("repeat_interleave_heads_backward: dtype mismatch");
    }

    if (d_inp.DType == ETensorDType::BF16) {
        launch_repeat_interleave_heads_backward(d_inp.get<nv_bfloat16>(),
                                                d_out.get<nv_bfloat16>(),
                                                B,
                                                Tlen,
                                                H_in,
                                                D,
                                                repeats,
                                                stream);
    } else if (d_inp.DType == ETensorDType::FP16) {
        launch_repeat_interleave_heads_backward(d_inp.get<half>(),
                                                d_out.get<half>(),
                                                B,
                                                Tlen,
                                                H_in,
                                                D,
                                                repeats,
                                                stream);
    } else if (d_inp.DType == ETensorDType::FP32) {
        launch_repeat_interleave_heads_backward(d_inp.get<float>(),
                                                d_out.get<float>(),
                                                B,
                                                Tlen,
                                                H_in,
                                                D,
                                                repeats,
                                                stream);
    } else {
        throw std::logic_error("repeat_interleave_heads_backward: unsupported dtype");
    }
}
