#include "ops/linear/w8/w8_q4.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/inkling_mix/q4_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstdlib>
#include <map>
#include <mutex>

namespace sinfer::ops {
namespace {

struct Copy {
    std::uint8_t* tiles = nullptr;
    std::int32_t n = 0, k = 0, ebias = 0;
    std::size_t bytes = 0;
};

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}
std::map<const void*, Copy>& registry() {
    static std::map<const void*, Copy> r;
    return r;
}

/// A W8 value: code * its group's binary16 scale.
__device__ __forceinline__ float w8_value(const std::int8_t* codes, const __half* scales, int row, int col,
                                          int padded_k) {
    return static_cast<float>(codes[static_cast<std::int64_t>(row) * padded_k + col]) *
           __half2float(scales[static_cast<std::int64_t>(row) * (padded_k / 32) + col / 32]);
}

__global__ void q4_exponent_kernel(const std::int8_t* codes, const __half* scales, std::int32_t n, std::int32_t k,
                                   std::int32_t padded_k, int* emax) {
    const std::int64_t groups = static_cast<std::int64_t>(n) * (k / 16);
    int best                  = INT_MIN;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < groups;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(i / (k / 16)), g = static_cast<int>(i % (k / 16));
        float amax    = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) { amax = fmaxf(amax, fabsf(w8_value(codes, scales, row, g * 16 + j, padded_k))); }
        if (amax > 0.0F) { best = max(best, q4::group_exponent(amax)); }
    }
    for (int o = 16; o > 0; o >>= 1) { best = max(best, __shfl_xor_sync(0xffffffffU, best, o)); }
    if ((threadIdx.x & 31) == 0 && best != INT_MIN) { atomicMax(emax, best); }
}

/// One thread per (row block, k16 group, row pair ri / ri + 8).
__global__ void q4_quant_kernel(const std::int8_t* codes, const __half* scales, std::int32_t n, std::int32_t k,
                                std::int32_t padded_k, int ebias, std::uint8_t* tiles) {
    const int groups         = k / 16;
    const std::int64_t i     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(n / 16) * groups * 8;
    if (i >= total) { return; }
    const int ri            = static_cast<int>(i % 8);
    const std::int64_t rest = i / 8;
    const int g = static_cast<int>(rest % groups), rb = static_cast<int>(rest / groups);
    const int t = g >> 2, s = g & 3;
    std::uint8_t* tile = tiles + (static_cast<std::int64_t>(rb) * (k / 64) + t) * q4::kTile;
    unsigned words[4]  = {0U, 0U, 0U, 0U};
    for (int h = 0; h < 2; ++h) {
        const int row = rb * 16 + ri + 8 * h;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] = w8_value(codes, scales, row, g * 16 + j, padded_k); }
        double unused[3] = {0.0, 0.0, 0.0};
        q4::quantize_group(v, ebias, tile, ri + 8 * h, s, words, unused);
    }
    q4::store_words(tile, ri, s, words);
}

struct GemmArgs {
    const std::uint8_t* tiles;
    const std::uint16_t* x; // BF16 [tokens][k]
    __nv_bfloat16* out;     // [tokens][n]
    std::int32_t n, k, tokens, ebias;
};

/// A CTA per 16-row block; warp w takes k tiles w, w + 4, ..., P of them in flight; warp 0 adds the four partial
/// accumulators in warp order. kSwiGLU: eight warps, 0-3 on gate block b and 4-7 on up block b + n / 32 of a
/// [gate; up] parent, and out [n / 2, T] = silu(gate) * up.
template <int P, bool kSwiGLU>
__global__ void __launch_bounds__(kSwiGLU ? 256 : 128) q4_gemm_kernel(const __grid_constant__ GemmArgs a) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    constexpr int kWarps = kSwiGLU ? 8 : 4;
    __shared__ float partial[kWarps][32][4];
    const int wid = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = wid & 3; // the k split
    const int gid = lane >> 2, lid = lane & 3;
    const int rb  = static_cast<int>(blockIdx.x) + (kSwiGLU && wid >= 4 ? a.n / 32 : 0);
    const int k_tiles = a.k / 64;
    const int count   = k_tiles > warp ? (k_tiles - warp + 3) / 4 : 0;
    const std::uint8_t* tiles = a.tiles + static_cast<std::int64_t>(rb) * k_tiles * q4::kTile;
    const bool x_valid        = gid < a.tokens;
    const auto* x_row = reinterpret_cast<const unsigned*>(a.x + static_cast<std::int64_t>(x_valid ? gid : 0) * a.k);

    uint4 codes[P];
    unsigned slo[P], shi[P];
    const auto load = [&](int i, int slot) {
        const std::uint8_t* tile = tiles + static_cast<std::int64_t>(warp + 4 * i) * q4::kTile;
        codes[slot] = __ldg(reinterpret_cast<const uint4*>(tile + lane * 16));
        slo[slot]   = __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + gid * 4));
        shi[slot]   = __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + (gid + 8) * 4));
    };
    unsigned xb[2][8];
    const auto load_x = [&](int i, unsigned (&dst)[8]) {
        const int t = warp + 4 * i;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k0   = t * 64 + s * 16 + 2 * lid;
            dst[2 * s]     = x_valid ? x_row[k0 / 2] : 0U;
            dst[2 * s + 1] = x_valid ? x_row[(k0 + 8) / 2] : 0U;
        }
    };
#pragma unroll
    for (int j = 0; j < P; ++j) {
        if (j < count) { load(j, j); }
    }
    if (count > 0) { load_x(0, xb[0]); }
    float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
#pragma unroll 1
    for (int i0 = 0; i0 < count; i0 += P) {
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const int i = i0 + j;
            if (i >= count) { break; }
            const int xs = j & 1;
            if (i + 1 < count) { load_x(i + 1, xb[xs ^ 1]); }
            unsigned frag[4][4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const unsigned word = q4::word_of(codes[j], s);
                const unsigned lo   = q4::scale_pair((slo[j] >> (8 * s)) & 0xffU, a.ebias);
                const unsigned hi   = q4::scale_pair((shi[j] >> (8 * s)) & 0xffU, a.ebias);
#pragma unroll
                for (int r = 0; r < 4; ++r) { frag[s][r] = q4::decode_pair(word, r, (r & 1) ? hi : lo); }
            }
            if (i + P < count) { load(i + P, j); }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                mma_bf16(c0, c1, c2, c3, frag[s][0], frag[s][1], frag[s][2], frag[s][3], xb[xs][2 * s],
                         xb[xs][2 * s + 1]);
            }
        }
    }
    partial[wid][lane][0] = c0;
    partial[wid][lane][1] = c1;
    partial[wid][lane][2] = c2;
    partial[wid][lane][3] = c3;
    __syncthreads();
    if (wid != 0) { return; }
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        v[e] = partial[0][lane][e] + partial[1][lane][e] + partial[2][lane][e] + partial[3][lane][e];
        if constexpr (kSwiGLU) {
            const float up = partial[4][lane][e] + partial[5][lane][e] + partial[6][lane][e] + partial[7][lane][e];
            v[e]           = v[e] / (1.0F + __expf(-v[e])) * up;
        }
    }
    c0 = v[0];
    c1 = v[1];
    c2 = v[2];
    c3 = v[3];
    const int out_rows = kSwiGLU ? a.n / 2 : a.n;
    const int row0     = rb * 16 + gid, t0 = 2 * lid;
    const auto store = [&](int row, int token, float value) {
        if (row < out_rows && token < a.tokens) {
            a.out[static_cast<std::int64_t>(token) * out_rows + row] = __float2bfloat16_rn(value);
        }
    };
    store(row0, t0, c0);
    store(row0, t0 + 1, c1);
    store(row0 + 8, t0, c2);
    store(row0 + 8, t0 + 1, c3);
}

} // namespace

bool w8_q4_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("SUROGATE_SERVE_DFLASH_Q4");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

bool w8_q4_prepare(const Weight& w, cudaStream_t stream) {
    if (w.qtype != QType::W8G32_F16S || w.layout != QuantLayout::RowSplit || w.qdata == nullptr ||
        w.scales == nullptr || w.n <= 0 || w.n % 16 != 0 || w.k <= 0 || w.k % 64 != 0 ||
        w.padded_shape[1] < w.k || w.padded_shape[1] % 32 != 0) {
        return false;
    }
    const std::lock_guard<std::mutex> lock(registry_mutex());
    auto& r = registry();
    if (r.count(w.qdata) != 0) { return true; }
    Copy c;
    c.n     = w.n;
    c.k     = w.k;
    c.bytes = static_cast<std::size_t>(w.n / 16) * (w.k / 64) * q4::kTile;
    if (cudaMalloc(&c.tiles, c.bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const auto* codes  = static_cast<const std::int8_t*>(w.qdata);
    const auto* scales = static_cast<const __half*>(w.scales);
    const int padded_k = w.padded_shape[1];
    int* emax          = nullptr;
    CUDA_CHECK(cudaMalloc(&emax, sizeof(int)));
    const int lowest = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(emax, &lowest, sizeof(int), cudaMemcpyHostToDevice, stream));
    q4_exponent_kernel<<<256, 256, 0, stream>>>(codes, scales, w.n, w.k, padded_k, emax);
    CUDA_CHECK(cudaGetLastError());
    int top = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(&top, emax, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    c.ebias = (top == INT_MIN ? 0 : top) - 30;
    CUDA_CHECK(cudaMemsetAsync(c.tiles, 0, c.bytes, stream));
    const std::int64_t threads = static_cast<std::int64_t>(w.n / 16) * (w.k / 16) * 8;
    q4_quant_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(codes, scales, w.n, w.k,
                                                                                      padded_k, c.ebias, c.tiles);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(emax));
    r[w.qdata] = c;
    return true;
}

bool w8_q4_has(const Weight& w) noexcept {
    const std::lock_guard<std::mutex> lock(registry_mutex());
    const auto it = registry().find(w.qdata);
    return it != registry().end() && it->second.n == w.n && it->second.k == w.k;
}

std::size_t w8_q4_bytes() noexcept {
    const std::lock_guard<std::mutex> lock(registry_mutex());
    std::size_t total = 0;
    for (const auto& [key, c] : registry()) { total += c.bytes; }
    return total;
}

namespace detail {

bool w8_q4_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!w8_q4_enabled() || x.dtype != DType::BF16 || out.dtype != DType::BF16 || !x.is_contiguous() ||
        !out.is_contiguous() || x.ne[0] != w.k || out.ne[0] != w.n || x.ne[1] <= 0 || x.ne[1] > 8 ||
        out.ne[1] != x.ne[1]) {
        return false;
    }
    Copy c;
    {
        const std::lock_guard<std::mutex> lock(registry_mutex());
        const auto it = registry().find(w.qdata);
        if (it == registry().end()) { return false; }
        c = it->second;
    }
    if (c.n != w.n || c.k != w.k) { return false; }
    const GemmArgs a{c.tiles, static_cast<const std::uint16_t*>(x.data), static_cast<__nv_bfloat16*>(out.data), c.n,
                     c.k, static_cast<std::int32_t>(x.ne[1]), c.ebias};
    CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>(c.n / 16)), dim3(128), 0, stream},
                                     q4_gemm_kernel<8, false>, a));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool w8_q4_swiglu_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!w8_q4_enabled() || x.dtype != DType::BF16 || out.dtype != DType::BF16 || !x.is_contiguous() ||
        !out.is_contiguous() || x.ne[0] != w.k || w.n % 32 != 0 || out.ne[0] != w.n / 2 || x.ne[1] <= 0 ||
        x.ne[1] > 8 || out.ne[1] != x.ne[1]) {
        return false;
    }
    Copy c;
    {
        const std::lock_guard<std::mutex> lock(registry_mutex());
        const auto it = registry().find(w.qdata);
        if (it == registry().end()) { return false; }
        c = it->second;
    }
    if (c.n != w.n || c.k != w.k) { return false; }
    const GemmArgs a{c.tiles, static_cast<const std::uint16_t*>(x.data), static_cast<__nv_bfloat16*>(out.data), c.n,
                     c.k, static_cast<std::int32_t>(x.ne[1]), c.ebias};
    CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>(c.n / 32)), dim3(256), 0, stream},
                                     q4_gemm_kernel<8, true>, a));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace detail
} // namespace sinfer::ops
