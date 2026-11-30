#include "ops/inkling_mix/inkling_cert_head.h"

#include "api/ops/head_certificate.h"
#include "api/ops/sampling.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/inkling_mix/inkling_pack12.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <string>
#include <stdexcept>

namespace sinfer::ops {

// ---- the round's certificate (api/ops/head_certificate.h) ----------------------------------------------------------

namespace {
thread_local const HeadCertificate* g_certificate = nullptr;
} // namespace

const HeadCertificate* head_certificate() noexcept { return g_certificate; }

ScopedHeadCertificate::ScopedHeadCertificate(const SamplingConfig* configs, std::int32_t domain, std::int32_t lanes,
                                             std::int32_t width) noexcept
    : current_{configs, domain, lanes, width}, previous_(g_certificate) {
    g_certificate = &current_;
}

ScopedHeadCertificate::~ScopedHeadCertificate() { g_certificate = previous_; }

namespace {

// The proxy: 16-row x 64-column tiles, row blocks outer, k tiles inner (pack12's order). A tile is 512 bytes of int4
// codes in m16n8k16 A-fragment order -- lane L's 16 bytes [16 L, 16 L + 16), word s (the k16 step) holding fragment
// register r's two values at bits 4 r (element 0) and 16 + 4 r (element 1), code = q + 8, q in [-7, 7] -- then 64
// scale bytes, [row][k16 step]. A scale byte c is 0 (scale 0) or (1 + (c & 7) / 8) * 2^((c >> 3) + ebias): four
// significant bits, so q * scale has at most seven and the decoded weight is exact in BF16.
constexpr int kTile      = 576;
constexpr int kCodeBytes = 512;
constexpr float kDelta   = 1e-3F; // softcap-space margin, far above the softcap's rounding (~1.2e-5)

struct Proxy {
    const void* weight = nullptr;
    std::int32_t rows = 0, k = 0, ebias = 0;
    std::uint8_t* tiles       = nullptr;
    float* bounds             = nullptr; // [rows]
    float* upper              = nullptr; // [kInklingCertMaxTokens][rows]
    InklingCertState* state   = nullptr;
    std::uint8_t* need        = nullptr; // [rows / 16]
    void* storage             = nullptr;
    std::size_t bytes         = 0;
};

std::mutex& proxy_mutex() {
    static std::mutex m;
    return m;
}
Proxy& proxy() {
    static Proxy p;
    return p;
}

constexpr std::size_t align_up(std::size_t v) { return (v + 255) / 256 * 256; }

__device__ __forceinline__ float bf16_value(std::uint16_t bits) { return __uint_as_float(static_cast<unsigned>(bits) << 16); }

/// The smallest scale code whose value is >= v (v > 0), clamped to the code range.
__device__ __forceinline__ int scale_code_up(float v, int ebias) {
    if (!(v > 0.0F)) { return 0; }
    int x        = 0;
    const float f = frexpf(v, &x); // v = f 2^x, f in [0.5, 1)
    int m        = static_cast<int>(ceilf((2.0F * f - 1.0F) * 8.0F));
    int e        = x - 1;
    if (m >= 8) { m = 0; e += 1; }
    int code_e = e - ebias;
    if (code_e < 1) { return 1 << 3; } // the smallest scale, still >= v
    if (code_e > 31) { code_e = 31; m = 7; }
    return (code_e << 3) | m;
}

__device__ __forceinline__ float scale_value(int code, int ebias) {
    return code == 0 ? 0.0F : ldexpf(static_cast<float>(8 + (code & 7)), (code >> 3) + ebias - 3);
}

/// floor(log2(amax / 7)) over every group of 16, maximum into *emax.
__global__ void cert_exponent_kernel(const std::uint16_t* __restrict__ w, std::int64_t groups, int* emax) {
    int best = INT_MIN;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < groups;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) { amax = fmaxf(amax, fabsf(bf16_value(w[i * 16 + j]))); }
        if (amax > 0.0F) {
            int x = 0;
            (void)frexpf(amax / 7.0F, &x);
            best = max(best, x - 1);
        }
    }
    for (int o = 16; o > 0; o >>= 1) { best = max(best, __shfl_xor_sync(0xffffffffU, best, o)); }
    if ((threadIdx.x & 31) == 0 && best != INT_MIN) { atomicMax(emax, best); }
}

/// One thread per (row block, k16 group, row pair ri / ri + 8): both rows' codes (whole bytes) and scales, and their
/// residual / weight / proxy squared norms into sums[row][3].
__global__ void cert_quant_kernel(const std::uint16_t* __restrict__ w, std::int32_t rows, std::int32_t k, int ebias,
                                  std::uint8_t* __restrict__ tiles, double* __restrict__ sums) {
    const int groups         = k / 16;
    const std::int64_t i     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(rows / 16) * groups * 8;
    if (i >= total) { return; }
    const int ri = static_cast<int>(i % 8);
    const std::int64_t rest = i / 8;
    const int g  = static_cast<int>(rest % groups);
    const int rb = static_cast<int>(rest / groups);
    const int t = g >> 2, s = g & 3;
    std::uint8_t* tile = tiles + (static_cast<std::int64_t>(rb) * (k / 64) + t) * kTile;
    unsigned words[4] = {0U, 0U, 0U, 0U}; // lane ri * 4 + j, word s
    for (int h = 0; h < 2; ++h) {
        const int row = rb * 16 + ri + 8 * h;
        float v[16];
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = bf16_value(w[static_cast<std::int64_t>(row) * k + g * 16 + j]);
            amax = fmaxf(amax, fabsf(v[j]));
        }
        int best_code    = 0;
        double best_err  = 0.0;
        bool have        = false;
        const float tries[5] = {1.0F, 0.95F, 0.9F, 0.85F, 0.8F};
        for (int f = 0; f < 5 && amax > 0.0F; ++f) {
            const int code = scale_code_up(amax / 7.0F * tries[f], ebias);
            const float sv = scale_value(code, ebias);
            double err     = 0.0;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float q = fminf(7.0F, fmaxf(-7.0F, rintf(v[j] / sv)));
                const double d = static_cast<double>(v[j]) - static_cast<double>(q) * sv;
                err += d * d;
            }
            if (!have || err < best_err) { have = true; best_err = err; best_code = code; }
        }
        const float sv = scale_value(best_code, ebias);
        double d2 = 0.0, w2 = 0.0, p2 = 0.0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float q  = sv > 0.0F ? fminf(7.0F, fmaxf(-7.0F, rintf(v[j] / sv))) : 0.0F;
            const double p = static_cast<double>(q) * sv;
            const double d = static_cast<double>(v[j]) - p;
            d2 += d * d;
            w2 += static_cast<double>(v[j]) * v[j];
            p2 += p * p;
            const unsigned code = static_cast<unsigned>(static_cast<int>(q) + 8);
            const int r = h + ((j >= 8) ? 2 : 0), e = j & 1, lane_j = (j & 7) >> 1;
            words[lane_j] |= code << ((e ? 16 : 0) + 4 * r);
        }
        tile[kCodeBytes + (ri + 8 * h) * 4 + s] = static_cast<std::uint8_t>(best_code);
        atomicAdd(&sums[row * 3 + 0], d2);
        atomicAdd(&sums[row * 3 + 1], w2);
        atomicAdd(&sums[row * 3 + 2], p2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<unsigned*>(tile + (ri * 4 + j) * 16 + s * 4) = words[j];
    }
}

/// bound[row] = |w - p| + 2^-10 (|w| + |p|), rounded upward with a little slack.
__global__ void cert_bounds_kernel(const double* __restrict__ sums, std::int32_t rows, float* __restrict__ bounds) {
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const double b = sqrt(sums[row * 3]) + 0x1p-10 * (sqrt(sums[row * 3 + 1]) + sqrt(sums[row * 3 + 2]));
    bounds[row]    = __double2float_ru(b * (1.0 + 0x1p-20));
}

// ---- the certified round ----------------------------------------------------------------------------------------

/// One CTA of 256 threads: eligibility, |x| per column, the state and the block marks reset.
__global__ void __launch_bounds__(256) cert_prepare_kernel(const SamplingConfig* configs, int lanes,
                                                           const std::uint16_t* x, int tokens, int k, int blocks,
                                                           InklingCertState* st, std::uint8_t* need) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    __shared__ int bad;
    if (threadIdx.x == 0) {
        int b_bad = 0;
        for (int b = 0; b < lanes; ++b) {
            const SamplingConfig& c = configs[b];
            if (!(c.temperature <= 0.0F) || c.top_logprobs >= 0 || c.token_bitmask != nullptr ||
                c.logit_bias != nullptr || c.suppressed_count > 0) {
                b_bad = 1;
            }
        }
        bad         = b_bad;
        st->fallback = 0U;
    }
    for (int i = static_cast<int>(threadIdx.x); i < blocks; i += blockDim.x) { need[i] = 0; }
    __syncthreads();
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    if (warp < kInklingCertMaxTokens) {
        float sum = 0.0F;
        if (warp < tokens) {
            for (int i = lane; i < k; i += 32) {
                const float v = bf16_value(x[static_cast<std::int64_t>(warp) * k + i]);
                sum           = __fmaf_ru(v, v, sum);
            }
        }
        for (int o = 16; o > 0; o >>= 1) { sum = __fadd_ru(sum, __shfl_xor_sync(0xffffffffU, sum, o)); }
        if (lane == 0) {
            const float n     = __fsqrt_ru(sum);
            st->norms[warp]   = n;
            st->seed[warp]    = 0ULL;
            st->cutoff[warp]  = CUDART_INF_F;
            if (warp < tokens && !isfinite(n)) { atomicOr(&bad, 1); }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { st->eligible = bad ? 0U : 1U; }
}

__device__ __forceinline__ unsigned word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ unsigned scale_pair(unsigned code, int ebias) {
    const unsigned bits =
        code == 0U ? 0U : ((static_cast<unsigned>((code >> 3) + ebias + 127) & 0xffU) << 7) | ((code & 7U) << 4);
    return bits | (bits << 16);
}

__device__ __forceinline__ unsigned decode_pair(unsigned word, int r, unsigned scale) {
    const unsigned v = ((word >> (4 * r)) & 0x000F000FU) | 0x43004300U; // bf16 128 + code, both halves
    __nv_bfloat162 q = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&v),
                               __halves2bfloat162(__ushort_as_bfloat16(0x4308), __ushort_as_bfloat16(0x4308)));
    __nv_bfloat162 p = __hmul2(q, *reinterpret_cast<const __nv_bfloat162*>(&scale)); // exact: <= 7 significant bits
    return *reinterpret_cast<const unsigned*>(&p);
}

struct ProxyArgs {
    const std::uint8_t* tiles;
    const float* bounds;
    const std::uint16_t* x;
    float* upper;
    InklingCertState* state;
    std::int32_t rows, k, tokens, domain, ebias;
    __nv_bfloat16* logits; // kLogits: the proxy's own logits, [tokens][ldc]
    std::int32_t ldc;
};

/// The proxy GEMM: four warps a CTA, a warp per 16-row block, P tiles in flight. Upper bounds per (column, row) and
/// each column's best-proxy row of the domain into state->seed; kLogits: BF16 logits instead (the drafter's head).
template <int P, bool kLogits>
__global__ void __launch_bounds__(128) cert_proxy_kernel(const __grid_constant__ ProxyArgs a) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    if constexpr (!kLogits) {
        if (!a.state->eligible) { return; }
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int rb  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (rb * 16 >= a.rows) { return; }
    const int k_tiles           = a.k / 64;
    const std::uint8_t* tiles   = a.tiles + static_cast<std::int64_t>(rb) * k_tiles * kTile;
    const bool x_valid          = gid < a.tokens;
    const auto* x_row = reinterpret_cast<const unsigned*>(a.x + static_cast<std::int64_t>(x_valid ? gid : 0) * a.k);

    uint4 codes[P];
    unsigned slo[P], shi[P];
    const auto load = [&](int t, int slot) {
        const std::uint8_t* tile = tiles + static_cast<std::int64_t>(t) * kTile;
        codes[slot] = __ldg(reinterpret_cast<const uint4*>(tile + lane * 16));
        slo[slot]   = __ldg(reinterpret_cast<const unsigned*>(tile + kCodeBytes + gid * 4));
        shi[slot]   = __ldg(reinterpret_cast<const unsigned*>(tile + kCodeBytes + (gid + 8) * 4));
    };
    unsigned xb[2][8];
    const auto load_x = [&](int t, unsigned (&dst)[8]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k0   = t * 64 + s * 16 + 2 * lid;
            dst[2 * s]     = x_valid ? x_row[k0 / 2] : 0U;
            dst[2 * s + 1] = x_valid ? x_row[(k0 + 8) / 2] : 0U;
        }
    };
#pragma unroll
    for (int j = 0; j < P; ++j) {
        if (j < k_tiles) { load(j, j); }
    }
    load_x(0, xb[0]);
    float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
#pragma unroll 1
    for (int t0 = 0; t0 < k_tiles; t0 += P) {
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const int t = t0 + j;
            if (t >= k_tiles) { break; }
            const int xs = j & 1;
            if (t + 1 < k_tiles) { load_x(t + 1, xb[xs ^ 1]); }
            unsigned frag[4][4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const unsigned word = word_of(codes[j], s);
                const unsigned lo   = scale_pair((slo[j] >> (8 * s)) & 0xffU, a.ebias);
                const unsigned hi   = scale_pair((shi[j] >> (8 * s)) & 0xffU, a.ebias);
#pragma unroll
                for (int r = 0; r < 4; ++r) { frag[s][r] = decode_pair(word, r, (r & 1) ? hi : lo); }
            }
            if (t + P < k_tiles) { load(t + P, j); }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                mma_bf16(c0, c1, c2, c3, frag[s][0], frag[s][1], frag[s][2], frag[s][3], xb[xs][2 * s],
                         xb[xs][2 * s + 1]);
            }
        }
    }

    const int row0 = rb * 16 + gid, row1 = row0 + 8, t0 = 2 * lid, t1 = t0 + 1;
    if constexpr (kLogits) {
        const auto store = [&](int row, int token, float value) {
            if (row < a.rows && token < a.tokens) {
                a.logits[static_cast<std::int64_t>(token) * a.ldc + row] = __float2bfloat16_rn(value);
            }
        };
        store(row0, t0, c0);
        store(row0, t1, c1);
        store(row1, t0, c2);
        store(row1, t1, c3);
        return;
    }
    const auto upper = [&](int row, int token, float value) {
        if (row >= a.rows || token >= a.tokens) { return; }
        a.upper[static_cast<std::int64_t>(token) * a.rows + row] =
            __fadd_ru(value, __fmul_ru(a.state->norms[token], a.bounds[row]));
    };
    upper(row0, t0, c0);
    upper(row0, t1, c1);
    upper(row1, t0, c2);
    upper(row1, t1, c3);
    const auto key = [&](int row, int token, float value) -> unsigned long long {
        if (row >= a.domain || token >= a.tokens || isnan(value)) { return 0ULL; }
        const unsigned bits    = __float_as_uint(value);
        const unsigned ordered = (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
        return (static_cast<unsigned long long>(ordered) << 32) | static_cast<unsigned>(~row);
    };
    unsigned long long k0 = max(key(row0, t0, c0), key(row1, t0, c2));
    unsigned long long k1 = max(key(row0, t1, c1), key(row1, t1, c3));
    for (int o = 4; o < 32; o <<= 1) {
        k0 = max(k0, __shfl_xor_sync(0xffffffffU, k0, o));
        k1 = max(k1, __shfl_xor_sync(0xffffffffU, k1, o));
    }
    if (gid == 0) {
        if (k0 != 0ULL && k0 > *reinterpret_cast<volatile unsigned long long*>(&a.state->seed[t0])) {
            atomicMax(&a.state->seed[t0], k0);
        }
        if (k1 != 0ULL && k1 > *reinterpret_cast<volatile unsigned long long*>(&a.state->seed[t1])) {
            atomicMax(&a.state->seed[t1], k1);
        }
    }
}

/// One CTA, a warp per column: the best softcapped exact value over the seed blocks (the softcap kernel's own
/// expression, inkling_mix.cu softcap_f32_kernel, built with the same flags) and the raw cutoff below which every
/// value's softcap is smaller.
__global__ void __launch_bounds__(256) cert_cutoff_kernel(const float* logits, int ldc, int tokens, int domain,
                                                          float cap, InklingCertState* st) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    if (!st->eligible) { return; }
    const int c = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    if (c >= tokens) { return; }
    float best = -CUDART_INF_F;
    for (int j = 0; j < tokens; ++j) {
        const unsigned long long key = st->seed[j];
        if (key == 0ULL || lane >= 16) { continue; }
        const int row = static_cast<int>(((~static_cast<unsigned>(key)) >> 4) * 16) + lane;
        if (row < domain) {
            const float y = logits[static_cast<std::int64_t>(c) * ldc + row];
            best          = fmaxf(best, tanhf(__fdiv_rn(y, cap)) * cap);
        }
    }
    for (int o = 16; o > 0; o >>= 1) { best = fmaxf(best, __shfl_xor_sync(0xffffffffU, best, o)); }
    if (lane == 0) {
        const double t = (static_cast<double>(best) - kDelta) / cap;
        if (!(best > -cap) || !(t > -1.0 + 1e-6) || !(t < 1.0)) {
            atomicExch(&st->fallback, 1U);
        } else {
            const double cut = cap * atanh(t);
            st->cutoff[c]    = __double2float_rd(cut - 1e-4 * (1.0 + fabs(cut)));
        }
    }
}

/// A thread per row of the domain: its 16-row block is needed when its upper bound reaches a column's cutoff.
__global__ void __launch_bounds__(256) cert_mark_kernel(const float* upper, int rows, int tokens, int domain,
                                                        const InklingCertState* st, std::uint8_t* need) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    if (!st->eligible || st->fallback) { return; }
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= domain) { return; }
    for (int t = 0; t < tokens; ++t) {
        if (!(upper[static_cast<std::int64_t>(t) * rows + row] < st->cutoff[t])) {
            need[row >> 4] = 1;
            return;
        }
    }
}

} // namespace

bool inkling_cert_head_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("SUROGATE_SERVE_INKLING_CERT_HEAD");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

bool inkling_cert_head_prepare(const void* weight, std::int32_t rows, std::int32_t k, cudaStream_t stream) {
    const std::lock_guard<std::mutex> lock(proxy_mutex());
    Proxy& p = proxy();
    if (p.weight != nullptr) { return p.weight == weight && p.rows == rows && p.k == k; }
    if (weight == nullptr || rows <= 0 || rows % 16 != 0 || k <= 0 || k % 64 != 0) { return false; }
    const auto* w              = static_cast<const std::uint16_t*>(weight);
    const std::int32_t blocks  = rows / 16;
    const std::size_t tile_b   = align_up(static_cast<std::size_t>(blocks) * (k / 64) * kTile);
    const std::size_t bound_b  = align_up(static_cast<std::size_t>(rows) * sizeof(float));
    const std::size_t upper_b  = align_up(static_cast<std::size_t>(kInklingCertMaxTokens) * rows * sizeof(float));
    const std::size_t state_b  = align_up(sizeof(InklingCertState));
    const std::size_t need_b   = align_up(static_cast<std::size_t>(blocks));
    Proxy built;
    built.bytes = tile_b + bound_b + upper_b + state_b + need_b;
    if (cudaMalloc(&built.storage, built.bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    auto* cursor  = static_cast<std::uint8_t*>(built.storage);
    built.tiles   = cursor;                                     cursor += tile_b;
    built.bounds  = reinterpret_cast<float*>(cursor);           cursor += bound_b;
    built.upper   = reinterpret_cast<float*>(cursor);           cursor += upper_b;
    built.state   = reinterpret_cast<InklingCertState*>(cursor); cursor += state_b;
    built.need    = cursor;
    CUDA_CHECK(cudaMemsetAsync(built.storage, 0, built.bytes, stream));

    double* sums = nullptr;
    int* emax    = nullptr;
    CUDA_CHECK(cudaMalloc(&sums, static_cast<std::size_t>(rows) * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&emax, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(sums, 0, static_cast<std::size_t>(rows) * 3 * sizeof(double), stream));
    const int lowest = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(emax, &lowest, sizeof(int), cudaMemcpyHostToDevice, stream));
    const std::int64_t groups = static_cast<std::int64_t>(rows) * (k / 16);
    cert_exponent_kernel<<<1024, 256, 0, stream>>>(w, groups, emax);
    CUDA_CHECK(cudaGetLastError());
    int top = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(&top, emax, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    built.ebias = (top == INT_MIN ? 0 : top) - 30; // codes 1..31 reach top + 1 (a mantissa rounded up)
    const std::int64_t threads = static_cast<std::int64_t>(blocks) * (k / 16) * 8;
    cert_quant_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(w, rows, k, built.ebias,
                                                                                        built.tiles, sums);
    CUDA_CHECK(cudaGetLastError());
    cert_bounds_kernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, stream>>>(sums, rows, built.bounds);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(sums));
    CUDA_CHECK(cudaFree(emax));
    built.weight = weight;
    built.rows   = rows;
    built.k      = k;
    p            = built;
    return true;
}

std::size_t inkling_cert_head_bytes() noexcept {
    const std::lock_guard<std::mutex> lock(proxy_mutex());
    return proxy().bytes;
}

bool inkling_cert_lm_head(const void* weight, std::int32_t rows, std::int32_t k, const void* x, std::int32_t tokens,
                          std::int32_t lanes, float* logits, std::int32_t ldc, const SamplingConfig* configs,
                          std::int32_t domain, float cap, cudaStream_t stream) {
    if (!inkling_cert_head_enabled() || configs == nullptr || tokens <= 0 || tokens > kInklingCertMaxTokens ||
        lanes <= 0 || tokens % lanes != 0 || domain <= 0 || domain > rows || ldc != rows || cap <= 0.0F) {
        return false;
    }
    Proxy p;
    {
        const std::lock_guard<std::mutex> lock(proxy_mutex());
        p = proxy();
    }
    if (p.weight != weight || p.rows != rows || p.k != k) { return false; }
    Pack12View view;
    if (!inkling_pack12_get(weight, rows, k, stream, view)) { return false; }
    const int blocks = rows / 16;
    const auto* xs   = static_cast<const std::uint16_t*>(x);
    CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(256), 0, stream}, cert_prepare_kernel, configs,
                                     lanes, xs, tokens, k, blocks, p.state, p.need));
    const ProxyArgs pa{p.tiles, p.bounds, xs, p.upper, p.state, rows, k, tokens, domain, p.ebias, nullptr, 0};
    CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>((blocks + 3) / 4)), dim3(128), 0, stream},
                                     cert_proxy_kernel<8, false>, pa));
    if (!inkling_gemm_inv_p12_cert(weight, rows, k, x, tokens, logits, ldc, p.state, 1, nullptr, stream)) {
        throw std::logic_error("inkling_cert_lm_head: the pack12 head went missing mid-round");
    }
    CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(256), 0, stream}, cert_cutoff_kernel,
                                     static_cast<const float*>(logits), ldc, tokens, domain, cap, p.state));
    CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>((domain + 255) / 256)), dim3(256), 0, stream},
                                     cert_mark_kernel, static_cast<const float*>(p.upper), rows, tokens, domain,
                                     static_cast<const InklingCertState*>(p.state), p.need));
    (void)inkling_gemm_inv_p12_cert(weight, rows, k, x, tokens, logits, ldc, p.state, 2, p.need, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool inkling_proxy_logits(const void* weight, std::int32_t rows, std::int32_t k, const void* x, std::int32_t tokens,
                          void* logits, std::int32_t ldc, cudaStream_t stream) {
    if (tokens <= 0 || ldc < rows) { return false; }
    Proxy p;
    {
        const std::lock_guard<std::mutex> lock(proxy_mutex());
        p = proxy();
    }
    if (p.weight == nullptr || p.weight != weight || p.rows != rows || p.k != k) { return false; }
    const int blocks = rows / 16;
    for (std::int32_t c0 = 0; c0 < tokens; c0 += kInklingCertMaxTokens) {
        const std::int32_t n = std::min<std::int32_t>(kInklingCertMaxTokens, tokens - c0);
        const ProxyArgs pa{p.tiles, p.bounds, static_cast<const std::uint16_t*>(x) + static_cast<std::int64_t>(c0) * k,
                           nullptr, nullptr, rows, k, n, rows, p.ebias,
                           static_cast<__nv_bfloat16*>(logits) + static_cast<std::int64_t>(c0) * ldc, ldc};
        CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>((blocks + 3) / 4)), dim3(128), 0, stream},
                                         cert_proxy_kernel<8, true>, pa));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool inkling_draft_head_int4_requested() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("SUROGATE_SERVE_DFLASH_DRAFT_HEAD");
        return e != nullptr && std::string(e) == "int4";
    }();
    return on;
}

} // namespace sinfer::ops
