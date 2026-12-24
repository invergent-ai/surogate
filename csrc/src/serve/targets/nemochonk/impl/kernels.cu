// NemoChonk-Nano device kernels (kernels.h). Correctness first: each kernel follows the arithmetic of an unfused PyTorch
// reference of the model, validated against Mistral's vLLM fork, and its BF16 roundings; products and sums that the reference rounds separately are kept
// apart with __fmul_rn / __fadd_rn so the compiler does not fuse them.

#include "targets/nemochonk/impl/kernels.h"

#include "core/device.h"
#include "ops/kernel/func_attribute.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <stdexcept>

namespace sinfer::targets::nemochonk::kernels {
namespace {

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float bfr(const float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float sigmoidf(const float x) { return 1.0F / (1.0F + expf(-x)); }

template <int Threads>
__device__ float block_sum(float v, float* scratch) {
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { scratch[warp] = v; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < Threads / 32; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

// ---- wide residual ----------------------------------------------------------------------------------------------

__global__ void embed_streams_kernel(const std::int32_t* ids, const __nv_bfloat16* table, int D, int streams,
                                     __nv_bfloat16* x, std::int64_t ld) {
    const int t = blockIdx.x;
    const __nv_bfloat16* row = table + static_cast<std::int64_t>(ids[t]) * D;
    __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * ld;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __nv_bfloat16 v = row[d];
        for (int s = 0; s < streams; ++s) { col[s * D + d] = v; }
    }
}

__global__ void scatter_streams_kernel(const __nv_bfloat16* visual, const std::int32_t* indices, int D, int streams,
                                       __nv_bfloat16* x, std::int64_t ld) {
    const int v = blockIdx.x;
    const __nv_bfloat16* row = visual + static_cast<std::int64_t>(v) * D;
    __nv_bfloat16* col = x + static_cast<std::int64_t>(indices[v]) * ld;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __nv_bfloat16 e = row[d];
        for (int s = 0; s < streams; ++s) { col[s * D + d] = e; }
    }
}

constexpr int kNormThreads = 256;

__global__ void read_norm_kernel(const __nv_bfloat16* x, std::int64_t ld, int D, int streams,
                                 const __nv_bfloat16* read, const __nv_bfloat16* weight, float eps,
                                 __nv_bfloat16* out) {
    extern __shared__ float buf[];
    __shared__ float scratch[32];
    const int t = blockIdx.x;
    const __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * ld;
    float f[4];
    for (int s = 0; s < streams; ++s) { f[s] = sigmoidf(bf(read[s])); }
    float sq = 0.0F;
    for (int d = threadIdx.x; d < D; d += kNormThreads) {
        float acc = __fmul_rn(bf(col[d]), f[0]);
        for (int s = 1; s < streams; ++s) { acc = __fadd_rn(acc, __fmul_rn(bf(col[s * D + d]), f[s])); }
        acc = bfr(acc);
        buf[d] = acc;
        sq += acc * acc;
    }
    const float total = block_sum<kNormThreads>(sq, scratch);
    const float rstd = rsqrtf(total / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += kNormThreads) {
        out[static_cast<std::int64_t>(t) * D + d] = __float2bfloat16(__fmul_rn(buf[d] * rstd, bf(weight[d])));
    }
}

__global__ void write_kernel(__nv_bfloat16* x, std::int64_t ld, int D, int streams, const __nv_bfloat16* u1,
                             const __nv_bfloat16* u2, const __nv_bfloat16* write_logit,
                             const __nv_bfloat16* retention_logit, float max_forget) {
    const int t = blockIdx.x;
    float wr[4], ret[4];
    for (int s = 0; s < streams; ++s) {
        wr[s]  = 2.0F * sigmoidf(bf(write_logit[s]));
        ret[s] = 1.0F - max_forget * sigmoidf(-bf(retention_logit[s]));
    }
    __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * ld;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const std::int64_t i = static_cast<std::int64_t>(t) * D + d;
        float u = bf(u1[i]);
        if (u2 != nullptr) { u = bfr(__fadd_rn(u, bf(u2[i]))); }
        for (int s = 0; s < streams; ++s) {
            const float v = __fadd_rn(__fmul_rn(bf(col[s * D + d]), ret[s]), __fmul_rn(u, wr[s]));
            col[s * D + d] = __float2bfloat16(v);
        }
    }
}

// ---- vectorised wide residual (D = 3072, 3 streams): one CTA of D / 8 threads per column, 8 values a thread ---------
constexpr int kWideD = 3072, kWideStreams = 3, kWideThreads = kWideD / 8;

struct WideRead {
    const __nv_bfloat16* read   = nullptr; ///< [streams] logits
    const __nv_bfloat16* weight = nullptr; ///< [D] RMSNorm weight
    __nv_bfloat16* out          = nullptr; ///< [D, T]
};

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&v)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void store8(__nv_bfloat16* p, const float (&v)[8]) {
    uint4 raw;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) { h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); }
    *reinterpret_cast<uint4*>(p) = raw;
}

/// The read of ref_model.read: bf16(sum_s sigmoid(r_s) x_s) (rounded products and sums, stream order), RMS-normed.
__device__ __forceinline__ void wide_read(const float (&xs)[kWideStreams][8], const WideRead& r, int t, int d0,
                                          float eps, float* scratch) {
    float f[kWideStreams];
#pragma unroll
    for (int s = 0; s < kWideStreams; ++s) { f[s] = sigmoidf(bf(r.read[s])); }
    float m[8], sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = __fmul_rn(xs[0][i], f[0]);
#pragma unroll
        for (int s = 1; s < kWideStreams; ++s) { acc = __fadd_rn(acc, __fmul_rn(xs[s][i], f[s])); }
        m[i] = bfr(acc);
        sq += m[i] * m[i];
    }
    const float rstd = rsqrtf(block_sum<kWideThreads>(sq, scratch) / static_cast<float>(kWideD) + eps);
    float w[8], o[8];
    load8(r.weight + d0, w);
#pragma unroll
    for (int i = 0; i < 8; ++i) { o[i] = __fmul_rn(m[i] * rstd, w[i]); }
    store8(r.out + static_cast<std::int64_t>(t) * kWideD + d0, o);
}

__global__ void __launch_bounds__(kWideThreads) wide_read_kernel(const __nv_bfloat16* x, std::int64_t ld, WideRead r0,
                                                                 WideRead r1, float eps) {
    __shared__ float scratch[32];
    const int t = blockIdx.x, d0 = threadIdx.x * 8;
    const __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * ld;
    float xs[kWideStreams][8];
#pragma unroll
    for (int s = 0; s < kWideStreams; ++s) { load8(col + s * kWideD + d0, xs[s]); }
    wide_read(xs, r0, t, d0, eps, scratch);
    if (r1.out != nullptr) { wide_read(xs, r1, t, d0, eps, scratch); }
}

/// The write of ref_model.write (u = bf16(u1 + u2) when u2 is given), then up to two reads of the written streams.
__global__ void __launch_bounds__(kWideThreads)
wide_write_kernel(__nv_bfloat16* x, std::int64_t ld, const __nv_bfloat16* u1, const __nv_bfloat16* u2,
                  const __nv_bfloat16* write_logit, const __nv_bfloat16* retention_logit, float max_forget,
                  WideRead r0, WideRead r1, float eps) {
    __shared__ float scratch[32];
    const int t = blockIdx.x, d0 = threadIdx.x * 8;
    __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * ld;
    float u[8];
    load8(u1 + static_cast<std::int64_t>(t) * kWideD + d0, u);
    if (u2 != nullptr) {
        float v[8];
        load8(u2 + static_cast<std::int64_t>(t) * kWideD + d0, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) { u[i] = bfr(__fadd_rn(u[i], v[i])); }
    }
    float xs[kWideStreams][8];
#pragma unroll
    for (int s = 0; s < kWideStreams; ++s) {
        load8(col + s * kWideD + d0, xs[s]);
        const float wr  = 2.0F * sigmoidf(bf(write_logit[s]));
        const float ret = 1.0F - max_forget * sigmoidf(-bf(retention_logit[s]));
#pragma unroll
        for (int i = 0; i < 8; ++i) { xs[s][i] = bfr(__fadd_rn(__fmul_rn(xs[s][i], ret), __fmul_rn(u[i], wr))); }
        store8(col + s * kWideD + d0, xs[s]);
    }
    if (r0.out != nullptr) { wide_read(xs, r0, t, d0, eps, scratch); }
    if (r1.out != nullptr) { wide_read(xs, r1, t, d0, eps, scratch); }
}

__global__ void clamped_relu2_kernel(__nv_bfloat16* x, std::int64_t n, float clamp) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float y = fmaxf(bfr(clamp * tanhf(bf(x[i]) / clamp)), 0.0F);
        x[i] = __float2bfloat16(y * y);
    }
}

__global__ void rmsnorm_kernel(const __nv_bfloat16* x, std::int64_t ldx, int D, const __nv_bfloat16* weight,
                               float eps, __nv_bfloat16* out, std::int64_t ldo) {
    __shared__ float scratch[32];
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * ldx;
    const std::int64_t obase = static_cast<std::int64_t>(blockIdx.x) * ldo;
    float sq = 0.0F;
    for (int d = threadIdx.x; d < D; d += kNormThreads) {
        const float v = bf(x[base + d]);
        sq += v * v;
    }
    const float rstd = rsqrtf(block_sum<kNormThreads>(sq, scratch) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += kNormThreads) {
        out[obase + d] = __float2bfloat16(__fmul_rn(bf(x[base + d]) * rstd, bf(weight[d])));
    }
}

__global__ void add_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, std::int64_t n) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16(bf(a[i]) + bf(b[i]));
    }
}

// ---- GDP --------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void lane_of(const Lanes& l, int b, int& first, int& count, int& slot) {
    first = l.column + b * l.width;
    count = l.valid != nullptr ? min(max(l.valid[b], 0), l.width) : l.width;
    slot  = l.slots != nullptr ? l.slots[b] : l.slot;
}

__global__ void gdp_conv_kernel(const __nv_bfloat16* in, std::int64_t ld_in, int channels,
                                const __nv_bfloat16* weight, __nv_bfloat16* state, std::int64_t slot_stride,
                                Lanes lanes, __nv_bfloat16* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    int first, count, slot;
    lane_of(lanes, blockIdx.y, first, count, slot);
    if (count <= 0 || slot < 0) { return; }
    __nv_bfloat16* st = state + static_cast<std::int64_t>(slot) * slot_stride;
    float h0 = bf(st[c]), h1 = bf(st[channels + c]), h2 = bf(st[2 * channels + c]);
    const float w0 = bf(weight[4 * c]), w1 = bf(weight[4 * c + 1]), w2 = bf(weight[4 * c + 2]),
                w3 = bf(weight[4 * c + 3]);
    for (int i = 0; i < count; ++i) {
        const std::int64_t col = first + i;
        const float x = bf(in[col * ld_in + c]);
        float acc = __fmul_rn(w0, h0);
        acc = __fadd_rn(acc, __fmul_rn(w1, h1));
        acc = __fadd_rn(acc, __fmul_rn(w2, h2));
        acc = __fadd_rn(acc, __fmul_rn(w3, x));
        out[col * channels + c] = __float2bfloat16(acc / (1.0F + expf(-acc)));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (!lanes.persist) { return; }
    st[c]                = __float2bfloat16(h0);
    st[channels + c]     = __float2bfloat16(h1);
    st[2 * channels + c] = __float2bfloat16(h2);
}

// One CTA per (lane, head); thread t owns value row v = t / 4 and key columns [32 (t % 4), +32) of the head's state.
// A decode or verify lane has a few columns, so the CTA takes them kGdpChunk at a time in four phases: load every
// column's q / k / v and compute its decay and betas; L2-normalise the columns' q and k vectors (a warp a vector); run
// the state recurrence over the columns (no barrier inside: each thread updates only its own 32 state values, the
// column's outputs land in o_s); then the gated RMSNorm, a warp a column. A column's arithmetic -- each expression, the
// lanes of every reduction, their shuffle trees -- is that of a token-at-a-time walk, so the outputs and the state do
// not depend on how many columns a round has (MTP verification compares them with plain decode's). The phases replace
// three dependent global round trips and four barriers per column with four barriers per chunk.
constexpr int kGdpThreads = 256;
constexpr int kDk = 128, kDv = 64, kMaxH = 4;
constexpr int kGdpChunk = kGdpThreads / 32; // columns per chunk: the norm phase takes a warp a column

__global__ void __launch_bounds__(kGdpThreads)
gdp_recurrent_kernel(int heads, int householder, const __nv_bfloat16* qkv, const __nv_bfloat16* proj,
                     std::int64_t ld_proj, int gate_row, int decay_row, int beta_row, const __nv_bfloat16* a_log,
                     const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm, float eps, float* state,
                     std::int64_t slot_stride, Lanes lanes, __nv_bfloat16* out) {
    __shared__ float q_s[kGdpChunk][kDk];
    __shared__ float k_s[kGdpChunk][kMaxH][kDk];
    __shared__ float v_s[kGdpChunk][kMaxH][kDv];
    __shared__ float beta_s[kGdpChunk][kMaxH];
    __shared__ float decay_s[kGdpChunk];
    __shared__ float o_s[kGdpChunk][kDv];
    const int h = blockIdx.x;
    int first, count, slot;
    lane_of(lanes, blockIdx.y, first, count, slot);
    if (count <= 0 || slot < 0) { return; }
    const int t = threadIdx.x, v = t >> 2, kq = t & 3, warp = t >> 5, lane = t & 31;
    const int H = householder;
    float* S = state + static_cast<std::int64_t>(slot) * slot_stride + static_cast<std::int64_t>(h) * kDk * kDv +
               static_cast<std::int64_t>(v) * kDk + kq * 32;
    // 16-byte state accesses (gdp_recurrent checks the alignment): as scalars the compiler cannot prove it, and the
    // warp's 4-byte accesses at a 128-byte stride cost more than the recurrence itself
    float s[32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f = reinterpret_cast<const float4*>(S)[i];
        s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w;
    }
    const int q_rows = heads * kDk, k_rows = heads * H * kDk;
    const int qkv_rows = q_rows + k_rows + heads * H * kDv;
    for (int c0 = 0; c0 < count; c0 += kGdpChunk) {
        const int n = min(kGdpChunk, count - c0);
        // 1. inputs: q, k_j, v_j of every column (BF16 -> FP32), its decay and betas
        for (int i = t; i < n * kDk; i += kGdpThreads) {
            const int c = i / kDk, d = i % kDk;
            q_s[c][d] = bf(qkv[(first + c0 + c) * static_cast<std::int64_t>(qkv_rows) + h * kDk + d]);
        }
        for (int i = t; i < n * H * kDk; i += kGdpThreads) {
            const int c = i / (H * kDk), j = i / kDk % H, d = i % kDk;
            k_s[c][j][d] = bf(qkv[(first + c0 + c) * static_cast<std::int64_t>(qkv_rows) + q_rows +
                                  (h * H + j) * kDk + d]);
        }
        for (int i = t; i < n * H * kDv; i += kGdpThreads) {
            const int c = i / (H * kDv), j = i / kDv % H, d = i % kDv;
            v_s[c][j][d] = bf(qkv[(first + c0 + c) * static_cast<std::int64_t>(qkv_rows) + q_rows + k_rows +
                                  (h * H + j) * kDv + d]);
        }
        if (t < n) {
            const __nv_bfloat16* pc = proj + (first + c0 + t) * ld_proj;
            const float neg_a = -expf(bf(a_log[h]));
            const float x     = bf(pc[decay_row + h]) + bf(dt_bias[h]);
            const float sp    = x > 20.0F ? x : log1pf(expf(x));
            decay_s[t] = expf(neg_a * sp);
        }
        if (t >= 32 && t < 32 + n * H) {
            const int c = (t - 32) / H, j = (t - 32) % H;
            beta_s[c][j] = sigmoidf(bf(proj[(first + c0 + c) * ld_proj + beta_row + h * H + j]));
        }
        __syncthreads();
        // 2. L2-normalise q (scaled by 128^-0.5) and each k: vector w of a column = q (w = 0) or k_{w-1}
        for (int i = warp; i < n * (1 + H); i += kGdpThreads / 32) {
            const int c = i / (1 + H), w = i % (1 + H);
            float* vec = w == 0 ? q_s[c] : k_s[c][w - 1];
            float sq = 0.0F;
            for (int d = lane; d < kDk; d += 32) { sq += vec[d] * vec[d]; }
            for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffU, sq, o); }
            const float scale = (1.0F / fmaxf(sqrtf(sq), 1e-6F)) * (w == 0 ? rsqrtf(static_cast<float>(kDk)) : 1.0F);
            for (int d = lane; d < kDk; d += 32) { vec[d] = vec[d] * scale; }
        }
        __syncthreads();
        // 3. the recurrence, column by column
        for (int c = 0; c < n; ++c) {
            const float g = decay_s[c];
#pragma unroll
            for (int e = 0; e < 32; ++e) { s[e] *= g; }
            for (int j = 0; j < H; ++j) {
                const float* kj = k_s[c][j] + kq * 32;
                float pred = 0.0F;
#pragma unroll
                for (int e = 0; e < 32; ++e) { pred += s[e] * kj[e]; }
                pred += __shfl_xor_sync(0xffffffffU, pred, 1);
                pred += __shfl_xor_sync(0xffffffffU, pred, 2);
                const float delta = (v_s[c][j][v] - pred) * beta_s[c][j];
#pragma unroll
                for (int e = 0; e < 32; ++e) { s[e] += delta * kj[e]; }
            }
            float o = 0.0F;
            const float* qq = q_s[c] + kq * 32;
#pragma unroll
            for (int e = 0; e < 32; ++e) { o += s[e] * qq[e]; }
            o += __shfl_xor_sync(0xffffffffU, o, 1);
            o += __shfl_xor_sync(0xffffffffU, o, 2);
            if (kq == 0) { o_s[c][v] = o; }
        }
        __syncthreads();
        // 4. gated RMSNorm over the head's 64 values (mamba2): bf16(o) * silu(gate), normalised, times o_norm
        if (warp < n) {
            const std::int64_t col  = first + c0 + warp;
            const __nv_bfloat16* pc = proj + col * ld_proj;
            float y[2];
            float sq = 0.0F;
            for (int r = 0; r < 2; ++r) {
                const int d   = lane + 32 * r;
                const float z = bf(pc[gate_row + h * kDv + d]);
                y[r] = bfr(o_s[warp][d]) * (z / (1.0F + expf(-z)));
                sq += y[r] * y[r];
            }
            for (int o2 = 16; o2 > 0; o2 >>= 1) { sq += __shfl_xor_sync(0xffffffffU, sq, o2); }
            const float rstd = rsqrtf(sq / static_cast<float>(kDv) + eps);
            for (int r = 0; r < 2; ++r) {
                const int d = lane + 32 * r;
                out[col * (heads * kDv) + h * kDv + d] =
                    __float2bfloat16(__fmul_rn(y[r] * rstd, bf(o_norm[h * kDv + d])));
            }
        }
        __syncthreads(); // the next chunk reuses the shared inputs
    }
    if (!lanes.persist) { return; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        reinterpret_cast<float4*>(S)[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
    }
}

// ---- GDP prompt path: per-token prep, a row-split scan with prefetched inputs, the gated norm ---------------------
// The value rows of a head's state evolve independently (S_v *= g; S_v += beta (v[v] - S_v.k) k^T; o_v = S_v.q), so a
// prompt group splits each head's 64 rows over kScanSplit CTAs. Everything that does not depend on the state -- the q /
// k L2 scales, the decay, the betas -- comes from gdp_prep_kernel in parallel; the gated RMSNorm over the head's 64
// outputs from gdp_gate_norm_kernel after the scan. Same arithmetic as gdp_recurrent_kernel but for the order of the
// 128-wide dot products' FP32 sums.
constexpr int kScanSplit   = 4;                 // CTAs per head
constexpr int kScanRows    = kDv / kScanSplit;  // 16 value rows per CTA
constexpr int kScanTpr     = 8;                 // threads per row
constexpr int kScanCols    = kDk / kScanTpr;    // 16 key columns per thread
constexpr int kScanThreads = kScanRows * kScanTpr;
constexpr int kPrepFloats  = 12;                // [qscale, kscale x4, decay, beta x4, pad x2]
constexpr int kScanStages  = 3;
// one token of one head in shared memory: q [128] | k [H][128] | v [H][64] (raw BF16), then the 12 prep floats
constexpr int kStageBf16   = kDk + kMaxH * kDk + kMaxH * kDv;

__global__ void gdp_prep_kernel(int heads, int householder, const __nv_bfloat16* qkv, const __nv_bfloat16* proj,
                                std::int64_t ld_proj, int decay_row, int beta_row, const __nv_bfloat16* a_log,
                                const __nv_bfloat16* dt_bias, Lanes lanes, float* prep) {
    int first, count, slot;
    lane_of(lanes, blockIdx.y, first, count, slot);
    if (static_cast<int>(blockIdx.x) >= count || slot < 0) { return; }
    const std::int64_t col = first + blockIdx.x;
    const int q_rows = heads * kDk, k_rows = heads * householder * kDk;
    const int qkv_rows = q_rows + k_rows + heads * householder * kDv;
    const __nv_bfloat16* xc = qkv + col * qkv_rows;
    const __nv_bfloat16* pc = proj + col * ld_proj;
    float* out = prep + col * heads * kPrepFloats;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    // vector i < heads: q of head i; else k_j of head (i - heads) / householder
    for (int i = warp; i < heads * (1 + householder); i += warps) {
        const bool is_q = i < heads;
        const int h = is_q ? i : (i - heads) / householder, j = is_q ? 0 : (i - heads) % householder;
        const __nv_bfloat16* vec = is_q ? xc + h * kDk : xc + q_rows + (h * householder + j) * kDk;
        float sq = 0.0F;
        for (int d = lane; d < kDk; d += 32) {
            const float x = bf(vec[d]);
            sq += x * x;
        }
        for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffU, sq, o); }
        if (lane == 0) {
            out[h * kPrepFloats + (is_q ? 0 : 1 + j)] =
                (1.0F / fmaxf(sqrtf(sq), 1e-6F)) * (is_q ? rsqrtf(static_cast<float>(kDk)) : 1.0F);
        }
    }
    for (int i = threadIdx.x; i < heads * (1 + householder); i += blockDim.x) {
        if (i < heads) {
            const float x  = bf(pc[decay_row + i]) + bf(dt_bias[i]);
            const float sp = x > 20.0F ? x : log1pf(expf(x));
            out[i * kPrepFloats + 5] = expf(-expf(bf(a_log[i])) * sp);
        } else {
            const int h = (i - heads) / householder, j = (i - heads) % householder;
            out[h * kPrepFloats + 6 + j] = sigmoidf(bf(pc[beta_row + h * householder + j]));
        }
    }
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__global__ void __launch_bounds__(kScanThreads)
gdp_scan_kernel(int heads, int householder, const __nv_bfloat16* qkv, const float* prep, float* state,
                std::int64_t slot_stride, Lanes lanes, __nv_bfloat16* out) {
    __shared__ __align__(16) __nv_bfloat16 xs[kScanStages][kStageBf16];
    __shared__ __align__(16) float ps[kScanStages][kPrepFloats];
    const int h = blockIdx.x / kScanSplit, part = blockIdx.x % kScanSplit;
    int first, count, slot;
    lane_of(lanes, blockIdx.y, first, count, slot);
    if (count <= 0 || slot < 0) { return; }
    const int t = threadIdx.x, r = t / kScanTpr, kq = t % kScanTpr, v = part * kScanRows + r;
    const int H = householder;
    const int q_rows = heads * kDk, k_rows = heads * H * kDk;
    const int qkv_rows = q_rows + k_rows + heads * H * kDv;
    // 16-byte chunks of a token: q 16, k 16 H, v 8 H, prep 3
    const int qc = kDk / 8, kc = H * kDk / 8, vc = H * kDv / 8, chunks = qc + kc + vc + 3;
    const auto fetch = [&](int i, int stage) {
        if (i < count) {
            const std::int64_t col = first + i;
            const __nv_bfloat16* xc = qkv + col * qkv_rows;
            for (int c = t; c < chunks; c += kScanThreads) {
                if (c < qc) {
                    cp_async16(&xs[stage][c * 8], xc + h * kDk + c * 8);
                } else if (c < qc + kc) {
                    const int o = (c - qc) * 8;
                    cp_async16(&xs[stage][kDk + o], xc + q_rows + h * H * kDk + o);
                } else if (c < qc + kc + vc) {
                    const int o = (c - qc - kc) * 8;
                    cp_async16(&xs[stage][kDk + kMaxH * kDk + o], xc + q_rows + k_rows + h * H * kDv + o);
                } else {
                    const int o = (c - qc - kc - vc) * 4;
                    cp_async16(&ps[stage][o], prep + (col * heads + h) * kPrepFloats + o);
                }
            }
        }
        cp_async_commit(); // an empty group past the end keeps the wait counts uniform
    };
    float* S = state + static_cast<std::int64_t>(slot) * slot_stride + static_cast<std::int64_t>(h) * kDk * kDv +
               static_cast<std::int64_t>(v) * kDk + kq * kScanCols;
    float s[kScanCols];
#pragma unroll
    for (int e = 0; e < kScanCols; ++e) { s[e] = S[e]; }
    fetch(0, 0);
    fetch(1, 1);
    for (int i = 0; i < count; ++i) {
        const int stage = i % kScanStages;
        cp_async_wait<1>(); // token i has landed (token i + 1 may still be in flight)
        __syncthreads();    // ... for every thread; and every thread is done with token i - 1's stage
        fetch(i + 2, (i + 2) % kScanStages);
        const __nv_bfloat16* xq = xs[stage];
        const float* pp = ps[stage];
        const float g = pp[5];
#pragma unroll
        for (int e = 0; e < kScanCols; ++e) { s[e] *= g; }
        for (int j = 0; j < H; ++j) {
            const __nv_bfloat16* kj = xq + kDk + j * kDk + kq * kScanCols;
            const float ks = pp[1 + j];
            float kn[kScanCols];
            const uint4 k0 = *reinterpret_cast<const uint4*>(kj), k1 = *reinterpret_cast<const uint4*>(kj + 8);
            const __nv_bfloat162* k2[2] = {reinterpret_cast<const __nv_bfloat162*>(&k0),
                                           reinterpret_cast<const __nv_bfloat162*>(&k1)};
#pragma unroll
            for (int e = 0; e < kScanCols / 2; ++e) {
                const float2 f = __bfloat1622float2(k2[e / 4][e % 4]);
                kn[2 * e]     = f.x * ks;
                kn[2 * e + 1] = f.y * ks;
            }
            float pred = 0.0F;
#pragma unroll
            for (int e = 0; e < kScanCols; ++e) { pred += s[e] * kn[e]; }
            pred += __shfl_xor_sync(0xffffffffU, pred, 1);
            pred += __shfl_xor_sync(0xffffffffU, pred, 2);
            pred += __shfl_xor_sync(0xffffffffU, pred, 4);
            const float delta = (bf(xq[kDk + kMaxH * kDk + j * kDv + v]) - pred) * pp[6 + j];
#pragma unroll
            for (int e = 0; e < kScanCols; ++e) { s[e] += delta * kn[e]; }
        }
        const __nv_bfloat16* qv = xq + kq * kScanCols;
        const float qs = pp[0];
        float o = 0.0F;
#pragma unroll
        for (int e = 0; e < kScanCols; ++e) { o += s[e] * (bf(qv[e]) * qs); }
        o += __shfl_xor_sync(0xffffffffU, o, 1);
        o += __shfl_xor_sync(0xffffffffU, o, 2);
        o += __shfl_xor_sync(0xffffffffU, o, 4);
        if (kq == 0) { out[(first + i) * static_cast<std::int64_t>(heads * kDv) + h * kDv + v] = __float2bfloat16(o); }
    }
    cp_async_wait<0>();
    if (!lanes.persist) { return; }
#pragma unroll
    for (int e = 0; e < kScanCols; ++e) { S[e] = s[e]; }
}

// In place over the scan's BF16 o: out = bf16(rms_64(o * silu(gate)) * o_norm), one warp per (column, head).
__global__ void gdp_gate_norm_kernel(int heads, const __nv_bfloat16* proj, std::int64_t ld_proj, int gate_row,
                                     const __nv_bfloat16* o_norm, float eps, Lanes lanes, __nv_bfloat16* out) {
    int first, count, slot;
    lane_of(lanes, blockIdx.y, first, count, slot);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int i = blockIdx.x * (blockDim.x / 32) + warp;
    if (i >= count * heads || slot < 0) { return; }
    const std::int64_t col = first + i / heads;
    const int h = i % heads;
    const __nv_bfloat16* pc = proj + col * ld_proj;
    __nv_bfloat16* oc = out + col * (heads * kDv) + h * kDv;
    float y[2];
    float sq = 0.0F;
    for (int r = 0; r < 2; ++r) {
        const int d   = lane + 32 * r;
        const float z = bf(pc[gate_row + h * kDv + d]);
        y[r] = bf(oc[d]) * (z / (1.0F + expf(-z)));
        sq += y[r] * y[r];
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) { sq += __shfl_xor_sync(0xffffffffU, sq, o2); }
    const float rstd = rsqrtf(sq / static_cast<float>(kDv) + eps);
    for (int r = 0; r < 2; ++r) {
        const int d = lane + 32 * r;
        oc[d] = __float2bfloat16(__fmul_rn(y[r] * rstd, bf(o_norm[h * kDv + d])));
    }
}

// ---- MoE --------------------------------------------------------------------------------------------------------

__global__ void route_kernel(const float* logits, int E, int T, const float* bias, int k, float scale,
                             std::int32_t* ids, float* weights) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (warp >= T) { return; }
    constexpr int kMaxPer = 16; // E <= 512 (checked by the launcher)
    float key[kMaxPer], score[kMaxPer];
#pragma unroll
    for (int i = 0; i < kMaxPer; ++i) {
        const int e = lane + 32 * i;
        if (e < E) {
            score[i] = 1.0F / (1.0F + expf(-logits[static_cast<std::int64_t>(warp) * E + e]));
            key[i]   = score[i] + bias[e];
            // A non-finite row (a warm-up over unwritten columns) still routes to valid experts.
            if (!isfinite(key[i])) {
                score[i] = 0.0F;
                key[i]   = -FLT_MAX;
            }
        } else {
            score[i] = 0.0F;
            key[i]   = -FLT_MAX;
        }
    }
    float sum = 0.0F;
    float chosen_score[32];
    int chosen[32];
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int best_e = E;
#pragma unroll
        for (int i = 0; i < kMaxPer; ++i) {
            const int e = lane + 32 * i;
            if (key[i] > best || (key[i] == best && e < best_e)) {
                best   = key[i];
                best_e = e;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffU, best, o);
            const int oe   = __shfl_xor_sync(0xffffffffU, best_e, o);
            if (ob > best || (ob == best && oe < best_e)) {
                best   = ob;
                best_e = oe;
            }
        }
        // the owner retires it and shares its score (compile-time indices: the arrays stay in registers)
        float sc = 0.0F;
#pragma unroll
        for (int i = 0; i < kMaxPer; ++i) {
            if (lane + 32 * i == best_e) {
                sc     = score[i];
                key[i] = -FLT_MAX;
            }
        }
        sc = __shfl_sync(0xffffffffU, sc, best_e & 31);
        chosen[r]       = min(best_e, E - 1);
        chosen_score[r] = sc;
        sum += sc;
    }
    if (lane == 0) {
        for (int r = 0; r < k; ++r) {
            ids[warp * k + r]     = chosen[r];
            weights[warp * k + r] = chosen_score[r] / sum * scale;
        }
    }
}

constexpr int kPlanThreads = 1024;

__global__ void plan_experts_kernel(const std::int32_t* ids, int pairs, int experts, ExpertPlan plan) {
    // experts <= blockDim.x (checked by the launcher). Thread e owns expert e: its pair count and tile count, whose
    // exclusive prefix sums (a Hillis-Steele scan, deterministic) place its pairs and tiles.
    extern __shared__ std::int32_t sh[];
    std::int32_t* counts = sh;               // [E]
    std::int32_t* runs   = sh + experts;     // [E] inclusive scan of counts
    std::int32_t* tiles  = sh + 2 * experts; // [E] inclusive scan of tile counts
    std::int32_t* offset = sh + 3 * experts; // [E] next free sorted position
    const int e = threadIdx.x;
    if (e < experts) { counts[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) { atomicAdd(&counts[ids[p]], 1); }
    __syncthreads();
    const int mine = e < experts ? counts[e] : 0;
    const int tile = plan.tile;
    const int my_tiles = (mine + tile - 1) / tile;
    if (e < experts) {
        runs[e]  = mine;
        tiles[e] = my_tiles;
    }
    __syncthreads();
    for (int o = 1; o < experts; o <<= 1) {
        int r = 0, t = 0;
        if (e < experts && e >= o) {
            r = runs[e - o];
            t = tiles[e - o];
        }
        __syncthreads();
        if (e < experts && e >= o) {
            runs[e] += r;
            tiles[e] += t;
        }
        __syncthreads();
    }
    if (e < experts) {
        const int run0 = runs[e] - mine, tile0 = tiles[e] - my_tiles;
        offset[e] = run0;
        for (int i = 0; i < my_tiles; ++i) {
            plan.tiles[3 * (tile0 + i)]     = e;
            plan.tiles[3 * (tile0 + i) + 1] = run0 + i * tile;
            plan.tiles[3 * (tile0 + i) + 2] = min(tile, mine - i * tile);
        }
        if (e == experts - 1) { *plan.tile_count = tiles[e]; }
    }
    __syncthreads();
    // The order within an expert is the atomics' (any): every pair is computed on its own, so its values do not
    // depend on which pairs share its tile.
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int ex     = ids[p];
        const int pos    = atomicAdd(&offset[ex], 1);
        plan.order[pos]  = p;
        plan.position[p] = pos;
    }
}

__device__ __forceinline__ std::int64_t scale_index(std::int64_t row, int group, int k_tiles) {
    return (((row >> 7) * k_tiles + (group >> 2)) << 9) + ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (group & 3);
}

__device__ __forceinline__ float e2m1(unsigned code) {
    constexpr float lut[16] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                               -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
    return lut[code & 15U];
}

constexpr int kExpertThreads = 256, kExpertRows = 64;

/// One tile of <= kExpertTile pairs of one expert x kExpertRows rows. `gather`: the inputs are token columns of `x`
/// (pair p reads token p / k); otherwise sorted-pair columns. `up`: write bf16(clamped_relu2) else FP32; `Raw` (up
/// only): write bf16 of the projection, no activation (an adapter round adds its delta before the activation).
template <bool Up, bool Raw = false>
__global__ void __launch_bounds__(kExpertThreads)
experts_kernel(Nvfp4Bank bank, ExpertPlan plan, int k, const __nv_bfloat16* x, float clamp, void* out) {
    extern __shared__ __nv_bfloat16 xs[]; // [kExpertTile][K]
    if (static_cast<int>(blockIdx.x) >= *plan.tile_count) { return; }
    const int e = plan.tiles[3 * blockIdx.x], start = plan.tiles[3 * blockIdx.x + 1],
              count = plan.tiles[3 * blockIdx.x + 2];
    const int K = bank.columns, N = bank.rows;
    for (int s = 0; s < count; ++s) {
        const int src = Up ? plan.order[start + s] / k : start + s;
        const __nv_bfloat16* xc = x + static_cast<std::int64_t>(src) * K;
        for (int i = threadIdx.x; i < K; i += kExpertThreads) { xs[s * K + i] = xc[i]; }
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int groups = K / 16, k_tiles = (groups + 3) / 4;
    const float second = bank.second[e];
    for (int r = warp; r < kExpertRows; r += kExpertThreads / 32) {
        const int row = blockIdx.y * kExpertRows + r;
        if (row >= N) { break; }
        const std::int64_t grow = static_cast<std::int64_t>(e) * N + row;
        const std::uint8_t* codes = bank.codes + grow * (K / 2);
        float acc[kExpertTile];
#pragma unroll
        for (int s = 0; s < kExpertTile; ++s) { acc[s] = 0.0F; }
        for (int g = lane; g < groups; g += 32) {
            const uint2 word = *reinterpret_cast<const uint2*>(codes + g * 8);
            const __nv_fp8_e4m3 sc = *reinterpret_cast<const __nv_fp8_e4m3*>(bank.scales + scale_index(grow, g, k_tiles));
            const float scale = static_cast<float>(sc);
            float w[16];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const unsigned lo = (word.x >> (8 * b)) & 0xFFU, hi = (word.y >> (8 * b)) & 0xFFU;
                w[2 * b]         = e2m1(lo) * scale;
                w[2 * b + 1]     = e2m1(lo >> 4) * scale;
                w[8 + 2 * b]     = e2m1(hi) * scale;
                w[8 + 2 * b + 1] = e2m1(hi >> 4) * scale;
            }
#pragma unroll
            for (int s = 0; s < kExpertTile; ++s) {
                if (s < count) {
                    const __nv_bfloat16* xv = xs + s * K + g * 16;
                    float a = 0.0F;
#pragma unroll
                    for (int i = 0; i < 16; ++i) { a += w[i] * bf(xv[i]); }
                    acc[s] += a;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < kExpertTile; ++s) {
            for (int o = 16; o > 0; o >>= 1) { acc[s] += __shfl_xor_sync(0xffffffffU, acc[s], o); }
        }
        if (lane == 0) {
            for (int s = 0; s < count; ++s) {
                const float val = acc[s] * second;
                const std::int64_t at = static_cast<std::int64_t>(start + s) * N + row;
                if constexpr (Up && Raw) {
                    static_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16(val);
                } else if constexpr (Up) {
                    const float y = fmaxf(bfr(clamp * tanhf(bfr(val) / clamp)), 0.0F);
                    static_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16(y * y);
                } else {
                    static_cast<float*>(out)[at] = val;
                }
            }
        }
    }
}

// The coalesced expert GEMV. TPR threads share a row; thread `sub` takes quads q = sub + i * TPR (i < QPT) of it -- a
// quad = 4 groups of 16 = 64 values = 32 code bytes + one 4-byte word of the swizzled E4M3 scales (the four groups'
// scales are adjacent: scale_index(row, 4q + j) = scale_index(row, 4q) + j). All loads are issued before any math.
// The TPR partial sums of a row meet in a fixed shuffle tree (deterministic).
//
// Scales: the bank's are swizzled (blockscale-k16-m128x4: a 512-byte block per 128 rows and 64 columns, row r's word
// at (r % 32) * 16 + (r / 32 % 4) * 4). A CTA owns rows whose words are contiguous there and stages them with
// coalesced loads: R = 128, one whole block per tile; R = 32, the rows {8m + i + 32s : i < 8, s < 4} of block b
// (m = by % 4), one 128-byte span per tile. Local row w maps to s = w % 4, i = w / 4 (word order).
template <int TPR, int QPT, bool Up, int R, bool Raw = false>
__global__ void __launch_bounds__(kExpertThreads)
experts_gemv_kernel(Nvfp4Bank bank, ExpertPlan plan, int k, const __nv_bfloat16* x, float clamp, void* out) {
    constexpr int K = TPR * QPT * 64, kTiles = K / 64, kRowsPerPass = kExpertThreads / TPR;
    static_assert(R == 32 || R == 128, "a CTA owns 32 or 128 rows");
    __shared__ std::uint32_t scale_words[kTiles * R];
    if (static_cast<int>(blockIdx.x) >= *plan.tile_count) { return; }
    const int e = plan.tiles[3 * blockIdx.x], start = plan.tiles[3 * blockIdx.x + 1],
              count = plan.tiles[3 * blockIdx.x + 2];
    const int N = bank.rows;
    const int block128 = R == 128 ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.y) >> 2;
    const int span     = R == 128 ? 0 : static_cast<int>(blockIdx.y) & 3;
    const auto local_row = [&](int w) { // the bank row (within the expert) of local row w
        return R == 128 ? block128 * 128 + w : block128 * 128 + 32 * (w & 3) + 8 * span + (w >> 2);
    };
    {
        const std::int64_t first_block = (static_cast<std::int64_t>(e) * N + block128 * 128) >> 7;
        const auto* words = reinterpret_cast<const std::uint32_t*>(bank.scales);
        // consecutive threads read consecutive words; word g of a block span belongs to local row
        // (R = 128) g % 4 * 32 + g / 4, (R = 32) g.
        for (int i = threadIdx.x; i < kTiles * R; i += kExpertThreads) {
            const int t = i / R, g = i % R;
            const int w = R == 128 ? ((g & 3) << 5) + (g >> 2) : g;
            scale_words[t * R + w] = __ldg(words + ((first_block * kTiles + t) << 7) + (R == 128 ? 0 : 32 * span) + g);
        }
    }
    __syncthreads();
    // The tile's input columns, read through the cache: every CTA of the tile reads the same few KiB, so they stay
    // in L1/L2, and no shared-memory staging limits how many CTAs an SM holds.
    const __nv_bfloat16* xs[kExpertTile];
#pragma unroll
    for (int c = 0; c < kExpertTile; ++c) {
        const int src = c < count ? (Up ? plan.order[start + c] / k : start + c) : 0;
        xs[c] = x + static_cast<std::int64_t>(src) * K;
    }
    const int sub = threadIdx.x % TPR, rloc = threadIdx.x / TPR;
    const float second = bank.second[e];
    for (int r0 = 0; r0 < R; r0 += kRowsPerPass) {
        const int w   = r0 + rloc;
        const int row = local_row(w);
        const bool ok = w < R && row < N;
        float acc[kExpertTile];
#pragma unroll
        for (int c = 0; c < kExpertTile; ++c) { acc[c] = 0.0F; }
        if (ok) {
            const std::int64_t grow = static_cast<std::int64_t>(e) * N + row;
            const std::uint8_t* codes = bank.codes + grow * (K / 2);
            uint4 cw[QPT][2];
            std::uint32_t sw[QPT];
#pragma unroll
            for (int i = 0; i < QPT; ++i) {
                const int q = sub + i * TPR;
                cw[i][0] = __ldg(reinterpret_cast<const uint4*>(codes + q * 32));
                cw[i][1] = __ldg(reinterpret_cast<const uint4*>(codes + q * 32 + 16));
                sw[i]    = scale_words[q * R + w];
            }
#pragma unroll
            for (int i = 0; i < QPT; ++i) {
                const int q = sub + i * TPR;
                const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(&cw[i][0]);
#pragma unroll
                for (int j = 0; j < 4; ++j) { // group 4q + j: code words 2j, 2j + 1
                    const __half_raw sraw = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>((sw[i] >> (8 * j)) & 0xFFU), __NV_E4M3);
                    const float scale = __half2float(__half(sraw));
                    float w[16];
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const std::uint32_t word = words[2 * j + (b >> 2)];
                        const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
                            static_cast<__nv_fp4x2_storage_t>((word >> (8 * (b & 3))) & 0xFFU), __NV_E2M1);
                        const float2 f = __half22float2(__half2(h2));
                        w[2 * b]     = f.x * scale;
                        w[2 * b + 1] = f.y * scale;
                    }
                    const int k0 = (4 * q + j) * 16;
#pragma unroll
                    for (int c = 0; c < kExpertTile; ++c) {
                        if (c < count) {
                            const uint4* xv4 = reinterpret_cast<const uint4*>(xs[c] + k0);
                            const uint4 a0 = __ldg(xv4), a1 = __ldg(xv4 + 1);
                            const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                            const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                            float a = 0.0F;
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                const float2 x0 = __bfloat1622float2(h0[t]), x1 = __bfloat1622float2(h1[t]);
                                a = fmaf(w[2 * t], x0.x, a);
                                a = fmaf(w[2 * t + 1], x0.y, a);
                                a = fmaf(w[8 + 2 * t], x1.x, a);
                                a = fmaf(w[8 + 2 * t + 1], x1.y, a);
                            }
                            acc[c] += a;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kExpertTile; ++c) {
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) { acc[c] += __shfl_xor_sync(0xffffffffU, acc[c], o); }
        }
        if (ok && sub == 0) {
            for (int c = 0; c < count; ++c) {
                const float val = acc[c] * second;
                const std::int64_t at = static_cast<std::int64_t>(start + c) * N + row;
                if constexpr (Up && Raw) {
                    static_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16(val);
                } else if constexpr (Up) {
                    const float y = fmaxf(bfr(clamp * tanhf(bfr(val) / clamp)), 0.0F);
                    static_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16(y * y);
                } else {
                    static_cast<float*>(out)[at] = val;
                }
            }
        }
    }
}

__global__ void combine_kernel(const float* y, int N2, int k, const float* weights, ExpertPlan plan,
                               __nv_bfloat16* out) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < N2; d += blockDim.x) {
        float acc = 0.0F;
        for (int s = 0; s < k; ++s) {
            const int pos = plan.position[t * k + s];
            acc = __fadd_rn(acc, __fmul_rn(weights[t * k + s], y[static_cast<std::int64_t>(pos) * N2 + d]));
        }
        out[static_cast<std::int64_t>(t) * N2 + d] = __float2bfloat16(acc);
    }
}

// ---- W8 head with FP32 logits -------------------------------------------------------------------------------------
// Row-split W8G32_F16S: codes [N, K] int8 row-major, scales [N, K/32] binary16. A warp per `Rows` rows; lane j reads 8
// codes of each at k = 256 p + 8 j. Up to kHeadCols columns per weight pass, so a decode or a verify round of up to 4
// lanes of 4 reads the 0.8 GB matrix once; a warp's two rows share each column's x load, which halves the L1 traffic
// of a wide pass. Every (row, column) sum runs in the same order at any Cols / Rows / n -- lane j's 8-wide fmaf chain
// over its k, then the xor reduction -- so a column's logits do not depend on the round's width (MTP verification
// compares them with plain decode's). Past 16 columns the 2 x Cols accumulators spill, so wider rounds take equal
// passes of at most 16.
constexpr int kHeadCols = 16;

template <int Cols, int Rows>
__global__ void __launch_bounds__(256, 2) w8_head_kernel(const __nv_bfloat16* x, std::int64_t ldx, int n,
                                                      const std::int8_t* codes, const __half* scales, int N, int K,
                                                      float* out, std::int64_t ldo) {
    const int lane  = threadIdx.x & 31;
    const int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * Rows;
    if (first >= N) { return; }
    float acc[Rows][Cols];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) { acc[r][c] = 0.0F; }
    }
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
        float w[Rows][8];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int row = min(first + r, N - 1); // a missing last row computes row N - 1 again, unwritten
            const uint2 packed = *reinterpret_cast<const uint2*>(codes + static_cast<std::int64_t>(row) * K + k0);
            const float sc     = __half2float(scales[static_cast<std::int64_t>(row) * (K / 32) + (k0 >> 5)]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t word = i < 4 ? packed.x : packed.y;
                w[r][i] = bfr(static_cast<float>(static_cast<std::int8_t>(word >> ((i & 3) * 8))) * sc);
            }
        }
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            // columns past n repeat the last one (computed, never written): no branch in the unrolled chains
            const int cc   = c < n ? c : n - 1;
            const uint4 xv = *reinterpret_cast<const uint4*>(x + cc * ldx + k0);
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(h[i]);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    acc[r][c] = fmaf(w[r][2 * i], f.x, acc[r][c]);
                    acc[r][c] = fmaf(w[r][2 * i + 1], f.y, acc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float v = acc[r][c];
            for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
            if (lane == 0 && c < n && first + r < N) { out[c * ldo + first + r] = v; }
        }
    }
}

void check(bool ok, const char* what) {
    if (!ok) { throw std::invalid_argument(std::string("nemochonk kernels: ") + what); }
}

} // namespace

void embed_streams(const std::int32_t* ids, std::int32_t T, const void* table, std::int32_t D, std::int32_t streams,
                   void* x, std::int64_t ld, cudaStream_t stream) {
    if (T <= 0) { return; }
    embed_streams_kernel<<<T, 256, 0, stream>>>(ids, static_cast<const __nv_bfloat16*>(table), D, streams,
                                                static_cast<__nv_bfloat16*>(x), ld);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_streams(const void* visual, std::int32_t V, const std::int32_t* indices, std::int32_t D,
                     std::int32_t streams, void* x, std::int64_t ld, cudaStream_t stream) {
    if (V <= 0) { return; }
    scatter_streams_kernel<<<V, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(visual), indices, D, streams,
                                                  static_cast<__nv_bfloat16*>(x), ld);
    CUDA_CHECK(cudaGetLastError());
}

void read_norm(const void* x, std::int64_t ld, std::int32_t T, std::int32_t D, std::int32_t streams, const void* read,
               const void* weight, float eps, void* out, cudaStream_t stream) {
    if (T <= 0) { return; }
    check(streams >= 1 && streams <= 4, "1..4 streams");
    read_norm_kernel<<<T, kNormThreads, static_cast<std::size_t>(D) * sizeof(float), stream>>>(
        static_cast<const __nv_bfloat16*>(x), ld, D, streams, static_cast<const __nv_bfloat16*>(read),
        static_cast<const __nv_bfloat16*>(weight), eps, static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void write(void* x, std::int64_t ld, std::int32_t T, std::int32_t D, std::int32_t streams, const void* u1,
           const void* u2, const void* write_logit, const void* retention_logit, float max_forget,
           cudaStream_t stream) {
    if (T <= 0) { return; }
    check(streams >= 1 && streams <= 4, "1..4 streams");
    write_kernel<<<T, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(x), ld, D, streams,
                                        static_cast<const __nv_bfloat16*>(u1), static_cast<const __nv_bfloat16*>(u2),
                                        static_cast<const __nv_bfloat16*>(write_logit),
                                        static_cast<const __nv_bfloat16*>(retention_logit), max_forget);
    CUDA_CHECK(cudaGetLastError());
}

void wide_read(const void* x, std::int64_t ld, std::int32_t T, const WideReadArgs& a, const WideReadArgs& b, float eps,
               cudaStream_t stream) {
    if (T <= 0) { return; }
    const WideRead r0{static_cast<const __nv_bfloat16*>(a.read), static_cast<const __nv_bfloat16*>(a.weight),
                      static_cast<__nv_bfloat16*>(a.out)};
    const WideRead r1{static_cast<const __nv_bfloat16*>(b.read), static_cast<const __nv_bfloat16*>(b.weight),
                      static_cast<__nv_bfloat16*>(b.out)};
    wide_read_kernel<<<T, kWideThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), ld, r0, r1, eps);
    CUDA_CHECK(cudaGetLastError());
}

void wide_write(void* x, std::int64_t ld, std::int32_t T, const void* u1, const void* u2, const void* write_logit,
                const void* retention_logit, float max_forget, const WideReadArgs& a, const WideReadArgs& b,
                float eps, cudaStream_t stream) {
    if (T <= 0) { return; }
    const WideRead r0{static_cast<const __nv_bfloat16*>(a.read), static_cast<const __nv_bfloat16*>(a.weight),
                      static_cast<__nv_bfloat16*>(a.out)};
    const WideRead r1{static_cast<const __nv_bfloat16*>(b.read), static_cast<const __nv_bfloat16*>(b.weight),
                      static_cast<__nv_bfloat16*>(b.out)};
    wide_write_kernel<<<T, kWideThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x), ld, static_cast<const __nv_bfloat16*>(u1),
        static_cast<const __nv_bfloat16*>(u2), static_cast<const __nv_bfloat16*>(write_logit),
        static_cast<const __nv_bfloat16*>(retention_logit), max_forget, r0, r1, eps);
    CUDA_CHECK(cudaGetLastError());
}

void clamped_relu2(void* x, std::int64_t n, float clamp, cudaStream_t stream) {
    if (n <= 0) { return; }
    const int blocks = static_cast<int>(std::min<std::int64_t>((n + 255) / 256, 4096));
    clamped_relu2_kernel<<<blocks, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(x), n, clamp);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm(const void* x, std::int32_t D, std::int32_t T, const void* weight, float eps, void* out,
             cudaStream_t stream) {
    if (T <= 0) { return; }
    rmsnorm_strided(x, D, D, T, weight, eps, out, D, stream);
}

void rmsnorm_strided(const void* x, std::int64_t ldx, std::int32_t D, std::int32_t T, const void* weight, float eps,
                     void* out, std::int64_t ldo, cudaStream_t stream) {
    if (T <= 0) { return; }
    rmsnorm_kernel<<<T, kNormThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, D,
                                                   static_cast<const __nv_bfloat16*>(weight), eps,
                                                   static_cast<__nv_bfloat16*>(out), ldo);
    CUDA_CHECK(cudaGetLastError());
}

void add(const void* a, const void* b, void* out, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    const int blocks = static_cast<int>(std::min<std::int64_t>((n + 255) / 256, 4096));
    add_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b),
                                           static_cast<__nv_bfloat16*>(out), n);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_conv(const void* in, std::int64_t ld_in, std::int32_t channels, const void* weight, void* state,
              std::int64_t slot_stride, const Lanes& lanes, void* out, cudaStream_t stream) {
    if (lanes.count <= 0) { return; }
    const dim3 grid((channels + 255) / 256, lanes.count);
    gdp_conv_kernel<<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(in), ld_in, channels,
                                              static_cast<const __nv_bfloat16*>(weight),
                                              static_cast<__nv_bfloat16*>(state), slot_stride, lanes,
                                              static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void gdp_recurrent(const GdpShape& shape, const void* qkv, const void* proj, std::int64_t ld_proj,
                   std::int32_t gate_row, std::int32_t decay_row, std::int32_t beta_row, const void* a_log,
                   const void* dt_bias, const void* o_norm, float eps, float* state, std::int64_t slot_stride,
                   const Lanes& lanes, void* out, cudaStream_t stream, float* prep) {
    check(shape.key_dim == kDk && shape.value_dim == kDv && shape.householder >= 1 && shape.householder <= kMaxH,
          "gdp_recurrent serves key 128 / value 64 heads and 1..4 Householder steps");
    if (lanes.count <= 0) { return; }
    if (prep != nullptr && lanes.width >= kGdpScanMinWidth) {
        const auto* x = static_cast<const __nv_bfloat16*>(qkv);
        const auto* p = static_cast<const __nv_bfloat16*>(proj);
        auto* o       = static_cast<__nv_bfloat16*>(out);
        gdp_prep_kernel<<<dim3(lanes.width, lanes.count), 256, 0, stream>>>(
            shape.heads, shape.householder, x, p, ld_proj, decay_row, beta_row,
            static_cast<const __nv_bfloat16*>(a_log), static_cast<const __nv_bfloat16*>(dt_bias), lanes, prep);
        CUDA_CHECK(cudaGetLastError());
        gdp_scan_kernel<<<dim3(shape.heads * kScanSplit, lanes.count), kScanThreads, 0, stream>>>(
            shape.heads, shape.householder, x, prep, state, slot_stride, lanes, o);
        CUDA_CHECK(cudaGetLastError());
        const int per = 8; // warps (column, head pairs) per CTA
        gdp_gate_norm_kernel<<<dim3((lanes.width * shape.heads + per - 1) / per, lanes.count), 32 * per, 0, stream>>>(
            shape.heads, p, ld_proj, gate_row, static_cast<const __nv_bfloat16*>(o_norm), eps, lanes, o);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    check(reinterpret_cast<std::uintptr_t>(state) % 16 == 0 && slot_stride % 4 == 0,
          "gdp_recurrent: the state slots must be 16-byte aligned");
    const dim3 grid(shape.heads, lanes.count);
    gdp_recurrent_kernel<<<grid, kGdpThreads, 0, stream>>>(
        shape.heads, shape.householder, static_cast<const __nv_bfloat16*>(qkv),
        static_cast<const __nv_bfloat16*>(proj), ld_proj, gate_row, decay_row, beta_row,
        static_cast<const __nv_bfloat16*>(a_log), static_cast<const __nv_bfloat16*>(dt_bias),
        static_cast<const __nv_bfloat16*>(o_norm), eps, state, slot_stride, lanes,
        static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void route(const float* logits, std::int32_t E, std::int32_t T, const float* bias, std::int32_t k, float scale,
           std::int32_t* ids, float* weights, cudaStream_t stream) {
    check(E <= 512 && k <= 32, "route serves up to 512 experts and top-32");
    if (T <= 0) { return; }
    const int warps = 4;
    route_kernel<<<(T + warps - 1) / warps, 32 * warps, 0, stream>>>(logits, E, T, bias, k, scale, ids, weights);
    CUDA_CHECK(cudaGetLastError());
}

std::int32_t max_expert_tiles(std::int32_t pairs, std::int32_t experts) noexcept {
    return std::min(pairs, (pairs + kExpertTile - 1) / kExpertTile + std::min(experts, pairs));
}

std::size_t expert_plan_bytes(std::int32_t pairs, std::int32_t experts) noexcept {
    const auto up = [](std::size_t b) { return (b + 255U) & ~std::size_t{255}; };
    return up(pairs * 4U) * 2 + up(static_cast<std::size_t>(max_expert_tiles(pairs, experts)) * 12U) + up(4) +
           up(experts * 8U);
}

ExpertPlan carve_expert_plan(void* bytes, std::int32_t pairs, std::int32_t experts) noexcept {
    const auto up = [](std::size_t b) { return (b + 255U) & ~std::size_t{255}; };
    auto* p = static_cast<std::byte*>(bytes);
    ExpertPlan plan;
    plan.pairs     = pairs;
    plan.experts   = experts;
    plan.max_tiles = max_expert_tiles(pairs, experts);
    plan.order     = reinterpret_cast<std::int32_t*>(p);
    p += up(pairs * 4U);
    plan.position = reinterpret_cast<std::int32_t*>(p);
    p += up(pairs * 4U);
    plan.tiles = reinterpret_cast<std::int32_t*>(p);
    p += up(static_cast<std::size_t>(plan.max_tiles) * 12U);
    plan.tile_count = reinterpret_cast<std::int32_t*>(p);
    p += up(4);
    plan.scratch = reinterpret_cast<std::int32_t*>(p);
    return plan;
}

void plan_experts(const std::int32_t* ids, std::int32_t pairs, std::int32_t experts, const ExpertPlan& plan,
                  cudaStream_t stream) {
    if (pairs <= 0) { return; }
    check(experts <= kPlanThreads, "plan_experts: more experts than threads");
    plan_experts_kernel<<<1, kPlanThreads, static_cast<std::size_t>(experts) * 16, stream>>>(ids, pairs, experts,
                                                                                              plan);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
// ---- prompt-width experts: tensor-core GEMM over 64-pair tiles ----------------------------------------------------
// CTA = (tile of <= 64 sorted pairs of one expert, 128 weight rows = one scale block). K goes in steps of 64: the
// activations land in shared memory as they are, the weight rows as bf16(e2m1 * e4m3) -- exact in BF16 -- and an
// mma.m16n8k16 (FP32 accumulation) multiplies them; the per-expert second level and the epilogue are the GEMV's.
// 8 warps: 2 along the pairs (32 each) x 4 along the rows (32 each).
constexpr int kMmaRows   = 128;
constexpr int kMmaStride = 64 + 8; // bf16 per staged row: 64 + 8 pad (conflict-free ldmatrix)

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool Up, bool Raw = false>
__global__ void __launch_bounds__(256, 2) experts_mma_kernel(Nvfp4Bank bank, ExpertPlan plan, int k,
                                                          const __nv_bfloat16* x, float clamp, void* out) {
    __shared__ __align__(16) __nv_bfloat16 as[kExpertMmaTile][kMmaStride];
    __shared__ __align__(16) __nv_bfloat16 bs[kMmaRows][kMmaStride];
    // Down: grid (row blocks, tiles), so a tile's 6 row blocks run side by side and share its 64 x 8 KiB activations
    // in L2. Up: grid (tiles, row blocks) -- its activations are small, and this order measured faster.
    const int tile   = static_cast<int>(Up ? blockIdx.x : blockIdx.y);
    const int rblock = static_cast<int>(Up ? blockIdx.y : blockIdx.x);
    if (tile >= *plan.tile_count) { return; }
    const int e = plan.tiles[3 * tile], start = plan.tiles[3 * tile + 1], count = plan.tiles[3 * tile + 2];
    const int K = bank.columns, N = bank.rows, kTiles = K / 64;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 4, wn = warp % 4;
    // 16-pair fragments of this warp's 32 rows that hold any pair (warp-uniform)
    const int mfrags = max(0, min(2, (count - wm * 32 + 15) / 16));
    // activations: thread -> pair row tid / 4, 16-byte chunks 2 (tid % 4), +1 of the 64-wide step
    const int arow = tid / 4, achunk = (tid % 4) * 2;
    const __nv_bfloat16* asrc = nullptr;
    if (arow < count) {
        const int src = Up ? plan.order[start + arow] / k : start + arow;
        asrc = x + static_cast<std::int64_t>(src) * K;
    }
    // weights: thread -> row tid / 2, codes 16 bytes (groups 2 (tid % 2), +1) of the step
    const int brow = tid / 2, bhalf = tid % 2;
    const std::int64_t grow = static_cast<std::int64_t>(e) * N + static_cast<std::int64_t>(rblock) * kMmaRows + brow;
    const std::uint8_t* bcodes = bank.codes + grow * (K / 2) + bhalf * 16;
    const auto* swords = reinterpret_cast<const std::uint32_t*>(bank.scales);
    const std::int64_t sbase = (grow >> 7) * kTiles;
    const int sword = static_cast<int>(((grow & 31) << 2) + ((grow & 127) >> 5));
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc[i][j][c] = 0.0F; }
        }
    }
    // Codes and scales come four 64-wide steps (a 128-byte line of each row) at a time, one group ahead; the
    // activations (L2-resident) one step ahead.
    uint4 na0 = make_uint4(0, 0, 0, 0), na1 = na0;
    const auto fetch_acts = [&](int q) {
        if (asrc != nullptr) {
            const uint4* av = reinterpret_cast<const uint4*>(asrc + q * 64) + achunk;
            na0 = __ldg(av);
            na1 = __ldg(av + 1);
        }
    };
    uint4 ncw[4], ccw[4];
    std::uint32_t nsw[4], csw[4];
    const auto fetch_codes = [&](int m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = 4 * m + j;
            if (q < kTiles) {
                ncw[j] = __ldg(reinterpret_cast<const uint4*>(bcodes + q * 32));
                nsw[j] = __ldg(swords + ((sbase + q) << 7) + sword);
            }
        }
    };
    fetch_acts(0);
    fetch_codes(0);
    for (int q = 0; q < kTiles; ++q) {
        if ((q & 3) == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ccw[j] = ncw[j];
                csw[j] = nsw[j];
            }
            if (q + 4 < kTiles) { fetch_codes(q / 4 + 1); }
        }
        uint4 cw = ccw[0];
        std::uint32_t sw = csw[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if ((q & 3) == j) {
                cw = ccw[j];
                sw = csw[j];
            }
        }
        const uint4 a0 = na0, a1 = na1;
        if (q + 1 < kTiles) { fetch_acts(q + 1); }
        __syncthreads(); // the previous step's fragments are read
        reinterpret_cast<uint4*>(&as[arow][achunk * 8])[0] = a0;
        reinterpret_cast<uint4*>(&as[arow][achunk * 8])[1] = a1;
        {
            const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(&cw);
            __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&bs[brow][bhalf * 32]);
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const __half_raw sraw = __nv_cvt_fp8_to_halfraw(
                    static_cast<__nv_fp8_storage_t>((sw >> (8 * (2 * bhalf + gi))) & 0xFFU), __NV_E4M3);
                const __half2 scale2 = __half2(__half(sraw), __half(sraw));
#pragma unroll
                for (int b = 0; b < 8; ++b) { // byte 8 gi + b: columns 16 gi + 2b, +1
                    const std::uint32_t word = words[2 * gi + (b >> 2)];
                    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
                        static_cast<__nv_fp4x2_storage_t>((word >> (8 * (b & 3))) & 0xFFU), __NV_E2M1);
                    dst[8 * gi + b] = __float22bfloat162_rn(__half22float2(__hmul2(__half2(h2), scale2)));
                }
            }
        }
        __syncthreads();
        if (mfrags == 0) { continue; } // this warp's 32 pair rows are all past the tile's count
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned af[2][4], bf[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (mi < mfrags) { ldsm_x4(af[mi], &as[wm * 32 + mi * 16 + (lane % 16)][kk * 16 + (lane / 16) * 8]); }
            }
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                ldsm_x4(bf[nj], &bs[wn * 32 + nj * 16 + (lane % 8) + (lane / 16) * 8][kk * 16 + ((lane / 8) % 2) * 8]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (mi >= mfrags) { continue; }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_bf16(acc[mi][ni], af[mi], bf[ni / 2][(ni % 2) * 2], bf[ni / 2][(ni % 2) * 2 + 1]);
                }
            }
        }
    }
    const float second = bank.second[e];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int row = rblock * kMmaRows + wn * 32 + ni * 8 + (lane % 4) * 2;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = wm * 32 + mi * 16 + lane / 4 + hh * 8;
                if (m >= count) { continue; }
                const std::int64_t at = static_cast<std::int64_t>(start + m) * N + row;
                const float v0 = acc[mi][ni][2 * hh] * second, v1 = acc[mi][ni][2 * hh + 1] * second;
                if constexpr (Up && Raw) {
                    reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out) + at)[0] =
                        __floats2bfloat162_rn(v0, v1);
                } else if constexpr (Up) {
                    const float y0 = fmaxf(bfr(clamp * tanhf(bfr(v0) / clamp)), 0.0F);
                    const float y1 = fmaxf(bfr(clamp * tanhf(bfr(v1) / clamp)), 0.0F);
                    reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out) + at)[0] =
                        __floats2bfloat162_rn(y0 * y0, y1 * y1);
                } else {
                    reinterpret_cast<float2*>(static_cast<float*>(out) + at)[0] = make_float2(v0, v1);
                }
            }
        }
    }
}

template <bool Up, bool Raw = false>
void launch_experts(const Nvfp4Bank& bank, const ExpertPlan& plan, std::int32_t k, const void* x, float clamp,
                    void* out, cudaStream_t stream) {
    check(bank.columns % 64 == 0 && bank.rows > 0, "an expert bank's K must be a multiple of 64");
    if (plan.max_tiles <= 0) { return; }
    if (plan.tile == kExpertMmaTile) {
        check(bank.rows % kMmaRows == 0, "the expert GEMM needs whole 128s of rows");
        // at most one partial tile per expert on top of the full ones
        const std::int32_t tiles = std::min<std::int32_t>(
            plan.max_tiles, (plan.pairs + kExpertMmaTile - 1) / kExpertMmaTile + std::min(plan.experts, plan.pairs));
        const dim3 g = Up ? dim3(tiles, bank.rows / kMmaRows) : dim3(bank.rows / kMmaRows, tiles);
        experts_mma_kernel<Up, Raw><<<g, 256, 0, stream>>>(bank, plan, k, static_cast<const __nv_bfloat16*>(x), clamp, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    check(plan.tile == kExpertTile, "an expert plan's tile is 8 (GEMV) or 64 (GEMM)");
    // A tile holds at most one pair per token (a token's top-k experts are distinct): its inputs need
    // min(kExpertTile, tokens) columns of shared memory, which at decode widths keeps several CTAs on an SM.
    const std::int32_t tile_cap = std::min<std::int32_t>(kExpertTile, std::max<std::int32_t>(1, plan.pairs / std::max(k, 1)));
    const std::size_t smem = static_cast<std::size_t>(tile_cap) * bank.columns * 2;
    // per device: a pipeline runs this on every stage's card
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        experts_kernel<Up, Raw>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    check(smem <= 96 * 1024, "an expert tile's inputs exceed 96 KiB of shared memory");
    // The two NemoChonk shapes run the coalesced GEMV: up [4096 x 768] (4 threads a row, 128 rows a CTA), down
    // [768 x 4096] (32 threads a row, 32 rows a CTA). Anything else takes the generic kernel.
    const auto gemv = [&](auto kernel, int rows_per_cta) {
        const dim3 g(plan.max_tiles, (bank.rows + rows_per_cta - 1) / rows_per_cta);
        kernel<<<g, kExpertThreads, 0, stream>>>(bank, plan, k, static_cast<const __nv_bfloat16*>(x), clamp, out);
        CUDA_CHECK(cudaGetLastError());
    };
    if (std::getenv("SUROGATE_SERVE_NEMO_NAIVE_EXPERTS") == nullptr) {
        if (bank.columns == 768 && bank.rows % 128 == 0) {
            gemv(experts_gemv_kernel<4, 3, Up, 128, Raw>, 128);
            return;
        }
        if (bank.columns == 4096 && bank.rows % 128 == 0) {
            gemv(experts_gemv_kernel<32, 2, Up, 32, Raw>, 32); // a warp a row: fastest at T = 1, 4, 16 (kbench)
            return;
        }
    }
    const dim3 grid(plan.max_tiles, (bank.rows + kExpertRows - 1) / kExpertRows);
    experts_kernel<Up, Raw><<<grid, kExpertThreads, smem, stream>>>(bank, plan, k, static_cast<const __nv_bfloat16*>(x),
                                                               clamp, out);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void experts_up(const Nvfp4Bank& w1, const ExpertPlan& plan, const std::int32_t*, std::int32_t k, const void* z,
                float clamp, void* h, cudaStream_t stream) {
    launch_experts<true>(w1, plan, k, z, clamp, h, stream);
}

void experts_down(const Nvfp4Bank& w2, const ExpertPlan& plan, const std::int32_t*, std::int32_t k, const void* h,
                  float* y, cudaStream_t stream) {
    launch_experts<false>(w2, plan, k, h, 0.0F, y, stream);
}

void experts_up_raw(const Nvfp4Bank& w1, const ExpertPlan& plan, const std::int32_t*, std::int32_t k, const void* z,
                    void* h, cudaStream_t stream) {
    launch_experts<true, true>(w1, plan, k, z, 0.0F, h, stream);
}

namespace {

constexpr int kExpertLoraThreads = 256;

/// One sorted pair a CTA: u = A x (a warp a rank row), then out[:, i] += B u. Pairs of one expert are adjacent in the
/// sorted order, so its A and B stay in L2 across the expert's CTAs.
template <bool Fp32Out>
__global__ void __launch_bounds__(kExpertLoraThreads)
experts_lora_kernel(ExpertLora lora, int part, ExpertPlan plan, const std::int32_t* ids, int k,
                    const __nv_bfloat16* x, int K, bool gather, void* out, int N) {
    __shared__ float u[kMaxExpertLoraRank];
    const int i = static_cast<int>(blockIdx.x);
    if (i >= plan.pairs) { return; }
    const int p = plan.order[i];
    const int e = ids[p];
    const int t = p / k;
    const int slot = lora.token_slot != nullptr ? lora.token_slot[t] : *lora.uniform_slot;
    if (slot < 0 || e < 0 || e >= plan.experts) { return; }
    const ops::LoraBank bank = lora.table[2 * e + part];
    const int R = bank.rank;
    if (bank.a == nullptr || bank.b == nullptr || R <= 0) { return; }
    const auto* A = static_cast<const __nv_bfloat16*>(bank.a) + static_cast<std::int64_t>(slot) * bank.a_stride;
    const auto* B = static_cast<const __nv_bfloat16*>(bank.b) + static_cast<std::int64_t>(slot) * bank.b_stride;
    const __nv_bfloat16* xc = x + static_cast<std::int64_t>(gather ? t : i) * K;
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    for (int r = warp; r < R; r += kExpertLoraThreads / 32) {
        float acc = 0.0F;
        for (int c = lane; c < K; c += 32) { acc += bf(A[static_cast<std::int64_t>(r) * K + c]) * bf(xc[c]); }
        for (int o = 16; o > 0; o >>= 1) { acc += __shfl_xor_sync(0xffffffffU, acc, o); }
        if (lane == 0) { u[r] = acc; }
    }
    __syncthreads();
    for (int n = static_cast<int>(threadIdx.x); n < N; n += kExpertLoraThreads) {
        float d = 0.0F;
        for (int r = 0; r < R; ++r) { d += bf(B[static_cast<std::int64_t>(n) * R + r]) * u[r]; }
        const std::int64_t at = static_cast<std::int64_t>(i) * N + n;
        if constexpr (Fp32Out) {
            static_cast<float*>(out)[at] += d;
        } else {
            auto* o = static_cast<__nv_bfloat16*>(out);
            o[at] = __float2bfloat16(bf(o[at]) + d);
        }
    }
}

} // namespace

void experts_lora(const ExpertLora& lora, std::int32_t part, const ExpertPlan& plan, const std::int32_t* ids,
                  std::int32_t k, const void* x, std::int32_t K, bool gather, void* out, bool fp32_out, std::int32_t N,
                  cudaStream_t stream) {
    check(lora.table != nullptr && (lora.token_slot != nullptr || lora.uniform_slot != nullptr),
          "expert LoRA: a bank table and the round's slots");
    check(lora.max_rank > 0 && lora.max_rank <= kMaxExpertLoraRank, "expert LoRA: rank 1..64");
    check(part == 0 || part == 1, "expert LoRA: part 0 (w1) or 1 (w2)");
    if (plan.pairs <= 0) { return; }
    const auto* xb = static_cast<const __nv_bfloat16*>(x);
    if (fp32_out) {
        experts_lora_kernel<true><<<plan.pairs, kExpertLoraThreads, 0, stream>>>(lora, part, plan, ids, k, xb, K, gather,
                                                                                 out, N);
    } else {
        experts_lora_kernel<false><<<plan.pairs, kExpertLoraThreads, 0, stream>>>(lora, part, plan, ids, k, xb, K,
                                                                                  gather, out, N);
    }
    CUDA_CHECK(cudaGetLastError());
}

void combine_experts(const float* y, std::int32_t N2, std::int32_t T, std::int32_t k, const float* weights,
                     const ExpertPlan& plan, void* out, cudaStream_t stream) {
    if (T <= 0) { return; }
    combine_kernel<<<T, 256, 0, stream>>>(y, N2, k, weights, plan, static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void w8_head_fp32(const void* x, std::int64_t ldx, std::int32_t T, const void* codes, const void* scales,
                  std::int32_t N, std::int32_t K, float* out, std::int64_t ldo, cudaStream_t stream) {
    check(K % 256 == 0, "w8_head_fp32: K must be a multiple of 256");
    const auto* xb = static_cast<const __nv_bfloat16*>(x);
    const auto* cb = static_cast<const std::int8_t*>(codes);
    const auto* sb = static_cast<const __half*>(scales);
    const std::int32_t passes = (T + kHeadCols - 1) / kHeadCols;
    const std::int32_t width  = (T + passes - 1) / passes; // T = 20 -> 10 + 10, not 16 + 4
    for (std::int32_t c = 0; c < T; c += width) {
        const int n    = std::min<std::int32_t>(width, T - c);
        const auto* xc = xb + c * ldx;
        float* oc      = out + c * ldo;
        const int g1 = (N + 7) / 8, g2 = (N + 15) / 16; // a warp per row up to 8 columns, two rows a warp past that
        if (n <= 4) {
            w8_head_kernel<4, 1><<<g1, 256, 0, stream>>>(xc, ldx, n, cb, sb, N, K, oc, ldo);
        } else if (n <= 8) {
            w8_head_kernel<8, 1><<<g1, 256, 0, stream>>>(xc, ldx, n, cb, sb, N, K, oc, ldo);
        } else if (n <= 12) {
            w8_head_kernel<12, 2><<<g2, 256, 0, stream>>>(xc, ldx, n, cb, sb, N, K, oc, ldo);
        } else {
            w8_head_kernel<16, 2><<<g2, 256, 0, stream>>>(xc, ldx, n, cb, sb, N, K, oc, ldo);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace sinfer::targets::nemochonk::kernels
