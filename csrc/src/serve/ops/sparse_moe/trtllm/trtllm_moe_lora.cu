// Routed LoRA on the TRT-LLM (W4A4) expert route (see trtllm_moe_lora.h).
//
// The kernels follow the Marlin route's fast LoRA kernels (marlin_moe_lora.cu): one CUDA block per
// 64-row tile of one expert's rows, operands staged with cp.async, mma.sync m16n8k16 in BF16 with
// FP32 accumulation, the delta added by 16-byte read-modify-writes. What differs is the row space:
// the runner's permuted rows are contiguous per expert (no padded block slots), a row's token is
// recovered from the runner's permutation map, the product a delta lands on is indexed by the
// permuted row, the down delta is unweighted (the runner's finalize applies the routing weight),
// and the down projection's input is formed from the adapted gated product on the fly.

#include "ops/sparse_moe/trtllm/trtllm_moe_lora.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace sinfer::ops::detail::trtllm_moe {
namespace {

constexpr int kTileRows           = 64;
constexpr int kThreads            = 128; // four warps, sixteen rows each
constexpr int kShrinkK            = 64;  // K columns per cp.async stage
constexpr int kExpandCols         = 128; // output columns per CUDA block
constexpr std::size_t kScratchAlign = 256;

std::size_t aligned(std::size_t bytes) { return (bytes + kScratchAlign - 1) / kScratchAlign * kScratchAlign; }

std::int64_t tile_capacity(std::int64_t rows, std::int32_t experts) {
    // Each expert's span cut into 64-row tiles: sum of ceil(span / 64) <= rows / 64 + experts.
    return rows / kTileRows + experts + 1;
}

struct ScratchViews {
    __nv_bfloat16* low       = nullptr; ///< [rows][3][rank]
    int2* tiles              = nullptr; ///< {expert, first row} per tile
    std::int32_t* tile_count = nullptr;
    std::int64_t tiles_cap   = 0;
};

ScratchViews scratch_views(const RoutedAdapterCall& call, std::int64_t rows) {
    auto* base = static_cast<unsigned char*>(call.scratch);
    ScratchViews views;
    views.low          = reinterpret_cast<__nv_bfloat16*>(base);
    std::size_t offset = aligned(static_cast<std::size_t>(rows) * 3 * call.rank * sizeof(__nv_bfloat16));
    views.tiles_cap    = tile_capacity(rows, call.experts);
    views.tiles        = reinterpret_cast<int2*>(base + offset);
    offset += aligned(static_cast<std::size_t>(views.tiles_cap) * sizeof(int2));
    views.tile_count = reinterpret_cast<std::int32_t*>(base + offset);
    return views;
}

// tiles[t] = {expert, first row}: each expert's rows [offsets[e], offsets[e + 1]) cut into 64-row
// tiles, in expert order. One block, a thread an expert.
__global__ void tile_map_kernel(const std::int64_t* __restrict__ offsets, int experts,
                                int2* __restrict__ tiles, std::int32_t* __restrict__ tile_count) {
    __shared__ int scan[1024];
    const int e     = static_cast<int>(threadIdx.x);
    const int start = e < experts ? static_cast<int>(offsets[e]) : 0;
    const int count = e < experts ? (static_cast<int>(offsets[e + 1]) - start + kTileRows - 1) / kTileRows : 0;
    scan[e] = count;
    __syncthreads();
    for (int stride = 1; stride < static_cast<int>(blockDim.x); stride <<= 1) {
        const int add = e >= stride ? scan[e - stride] : 0;
        __syncthreads();
        scan[e] += add;
        __syncthreads();
    }
    const int first = scan[e] - count;
    for (int j = 0; j < count; ++j) { tiles[first + j] = make_int2(e, start + j * kTileRows); }
    if (e == static_cast<int>(blockDim.x) - 1) { *tile_count = scan[e]; }
}

// This block's tile: its expert, rows_s[i] = the permuted row of tile slot i (or -1: past the
// expert's rows, or a row whose token selected another adapter slot) and token_s[i] its token.
// False, for the whole block, when the tile holds no such row.
__device__ __forceinline__ bool tile_rows(const int2* tiles, const std::int32_t* tile_count,
                                          const std::int64_t* offsets, const std::int32_t* perm,
                                          int tokens, const std::int32_t* slots, int slot_stride,
                                          int slot, int* rows_s, int* token_s, int& expert) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= *tile_count) { return false; }
    const int2 tile = tiles[t];
    expert          = tile.x;
    const int first = tile.y;
    const int last  = min(first + kTileRows, static_cast<int>(offsets[expert + 1]));
    int row         = -1;
    if (threadIdx.x < kTileRows) {
        const int candidate = first + static_cast<int>(threadIdx.x);
        int token           = -1;
        if (candidate < last) {
            token = perm[candidate] % tokens;
            if (slots[static_cast<std::int64_t>(token) * slot_stride] == slot) {
                row = candidate;
            } else {
                token = -1;
            }
        }
        rows_s[threadIdx.x] = row;
        if (token_s != nullptr) { token_s[threadIdx.x] = token; }
    }
    return __syncthreads_or(row >= 0) != 0;
}

// low[row][part][0:rank] = A[expert, part, slot] . in(row) for the tile's rows, every part at once:
// a 64 x N x k GEMM, N = parts x rank16, K in 64-column stages. in(row) is the row's token of `input`
// ([tokens][k], the runner's BF16 input) or, for kAct, bf16(silu(gate) * up) of the row's gated
// product ([rows][input_ld], [up; gate] each `intermediate` wide).
template <int N, bool kAct>
__global__ __launch_bounds__(kThreads) void shrink_kernel(
    const __nv_bfloat16* __restrict__ input, int input_ld, int k, int intermediate,
    const int2* __restrict__ tiles, const std::int32_t* __restrict__ tile_count,
    const std::int64_t* __restrict__ offsets, const std::int32_t* __restrict__ perm, int tokens,
    const LoraBank* __restrict__ banks, int part_first, int parts, const std::int32_t* __restrict__ slots,
    int slot_stride, int rank, __nv_bfloat16* __restrict__ low) {
    constexpr int kStages = N <= 32 ? 3 : 2;
    __shared__ int rows_s[kTileRows];
    __shared__ int token_s[kTileRows];
    __shared__ std::int64_t src_s[kTileRows];
    __shared__ __align__(128) __nv_bfloat16 xs[kStages][kTileRows * kShrinkK];
    __shared__ __align__(128) __nv_bfloat16 as[kStages][N * kShrinkK];
    const int slot = static_cast<int>(blockIdx.y);
    int expert     = -1;
    if (!tile_rows(tiles, tile_count, offsets, perm, tokens, slots, slot_stride, slot, rows_s, token_s, expert)) {
        return;
    }
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int rank16 = N / parts;
    const __nv_bfloat16* a_part[2] = {nullptr, nullptr};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < parts) {
            const LoraBank bank = banks[2 + 3 * expert + part_first + p];
            if (bank.a != nullptr && bank.k == k) {
                a_part[p] = static_cast<const __nv_bfloat16*>(bank.a) + static_cast<std::int64_t>(slot) * bank.a_stride;
            }
        }
    }
    if (tid < kTileRows) {
        const int r = rows_s[tid];
        src_s[tid]  = r < 0 ? -1
                            : static_cast<std::int64_t>(kAct ? r : token_s[tid]) * input_ld;
    }
    __syncthreads();
    const auto stage_inputs = [&](int stage, int kt) {
        const int k0 = kt * kShrinkK;
        for (int c = tid; c < kTileRows * (kShrinkK / 8); c += kThreads) {
            const int row          = c / (kShrinkK / 8);
            const int k8           = c - row * (kShrinkK / 8);
            const std::int64_t src = src_s[row];
            __nv_bfloat16* dst     = &xs[stage][row * kShrinkK + gemm_swz64(row, k8 * 8)];
            if constexpr (kAct) {
                // The runner's SwiGLU of the adapted product, rounded to BF16: what a BF16 path
                // would hand the down projection. Plain loads: the values are computed, not copied.
                uint4 packed = make_uint4(0U, 0U, 0U, 0U);
                if (src >= 0) {
                    const uint4 up   = *reinterpret_cast<const uint4*>(input + src + k0 + k8 * 8);
                    const uint4 gate = *reinterpret_cast<const uint4*>(input + src + intermediate + k0 + k8 * 8);
                    const auto* u2   = reinterpret_cast<const __nv_bfloat162*>(&up);
                    const auto* g2   = reinterpret_cast<const __nv_bfloat162*>(&gate);
                    auto* o2         = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 u = __bfloat1622float2(u2[e]);
                        const float2 g = __bfloat1622float2(g2[e]);
                        o2[e] = __floats2bfloat162_rn(g.x / (1.0F + __expf(-g.x)) * u.x,
                                                      g.y / (1.0F + __expf(-g.y)) * u.y);
                    }
                }
                *reinterpret_cast<uint4*>(dst) = packed;
            } else {
                cp_async_zfill<16, Cache::cg>(dst, input + (src >= 0 ? src : 0) + k0 + k8 * 8, src >= 0 ? 16 : 0);
            }
        }
        for (int c = tid; c < N * (kShrinkK / 8); c += kThreads) {
            const int nrow = c / (kShrinkK / 8);
            const int k8   = c - nrow * (kShrinkK / 8);
            const int p    = nrow / rank16;
            const int rr   = nrow - p * rank16;
            const __nv_bfloat16* a = p == 0 ? a_part[0] : a_part[1];
            const bool real        = a != nullptr && rr < rank;
            cp_async_zfill<16, Cache::cg>(&as[stage][nrow * kShrinkK + gemm_swz64(nrow, k8 * 8)],
                                          real ? a + static_cast<std::int64_t>(rr) * k + k0 + k8 * 8 : input,
                                          real ? 16 : 0);
        }
    };
    const int k_tiles = k / kShrinkK;
#pragma unroll
    for (int stage = 0; stage < kStages - 1; ++stage) {
        if (stage < k_tiles) { stage_inputs(stage, stage); }
        cp_commit();
    }
    float acc[N / 8][4] = {};
    const int a_row = warp * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) << 3;
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_wait<kStages - 2>();
        __syncthreads();
        const int next = kt + kStages - 1;
        if (next < k_tiles) { stage_inputs(next % kStages, next); }
        cp_commit();
        const int stage = kt % kStages;
#pragma unroll
        for (int ki = 0; ki < kShrinkK / 16; ++ki) {
            unsigned af[4];
            const int ac = ki * 16 + a_col;
            ldmatrix_x4(af[0], af[1], af[2], af[3], smem_addr(&xs[stage][a_row * kShrinkK + gemm_swz64(a_row, ac)]));
#pragma unroll
            for (int j = 0; j < N / 8; ++j) {
                unsigned bf[2];
                const int br = j * 8 + b_row;
                const int bc = ki * 16 + b_col;
                ldmatrix_x2(bf[0], bf[1], smem_addr(&as[stage][br * kShrinkK + gemm_swz64(br, bc)]));
                mma_bf16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
            }
        }
    }
    cp_wait<0>();
    const int gid = lane >> 2;
    const int lid = lane & 3;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
        const int col = j * 8 + 2 * lid;
        const int p   = col / rank16;
        const int rr  = col - p * rank16;
        if (rr >= rank) { continue; }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = rows_s[warp * 16 + gid + 8 * h];
            if (r < 0) { continue; }
            *reinterpret_cast<__nv_bfloat162*>(&low[(static_cast<std::int64_t>(r) * 3 + part_first + p) * rank + rr]) =
                __floats2bfloat162_rn(acc[j][2 * h], acc[j][2 * h + 1]);
        }
    }
}

// out[row][offset(part) + c] += B[expert, part, slot][c] . low[row][part] for the tile's rows and 128
// output columns: a 64 x 128 x rank16 MMA, the delta staged through shared memory for 16-byte
// read-modify-writes. A delta of exactly zero leaves the stored value as it was.
template <int KR>
__global__ __launch_bounds__(kThreads) void expand_kernel(
    __nv_bfloat16* __restrict__ out, int out_ld, const __nv_bfloat16* __restrict__ low,
    const int2* __restrict__ tiles, const std::int32_t* __restrict__ tile_count,
    const std::int64_t* __restrict__ offsets, const std::int32_t* __restrict__ perm, int tokens,
    const LoraBank* __restrict__ banks, int part_first, int parts, int offset_first, int offset_second,
    const std::int32_t* __restrict__ slots, int slot_stride, int rank, int n) {
    constexpr int kLd           = KR + 8;           // padded operand rows: conflict-free ldmatrix
    constexpr int kCLd          = kExpandCols + 4;  // padded FP32 delta rows
    constexpr int kOperandBytes = (kTileRows + kExpandCols) * kLd * 2;
    constexpr int kDeltaBytes   = kTileRows * kCLd * 4;
    __shared__ int rows_s[kTileRows];
    __shared__ __align__(128) unsigned char smem[kOperandBytes > kDeltaBytes ? kOperandBytes : kDeltaBytes];
    auto* l_s = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* b_s = l_s + kTileRows * kLd;
    auto* c_s = reinterpret_cast<float*>(smem); // after the MMA
    const int col0 = static_cast<int>(blockIdx.y) * kExpandCols;
    const int part = part_first + static_cast<int>(blockIdx.z) % parts;
    const int slot = static_cast<int>(blockIdx.z) / parts;
    int expert     = -1;
    if (!tile_rows(tiles, tile_count, offsets, perm, tokens, slots, slot_stride, slot, rows_s, nullptr, expert)) {
        return;
    }
    const LoraBank bank = banks[2 + 3 * expert + part];
    if (bank.b == nullptr || bank.n != n) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int c = tid; c < kTileRows * (KR / 8); c += kThreads) {
        const int i     = c / (KR / 8);
        const int r8    = c - i * (KR / 8);
        const int r     = rows_s[i];
        const bool real = r >= 0 && r8 * 8 < rank;
        cp_async_zfill<16, Cache::cg>(&l_s[i * kLd + r8 * 8],
                                      real ? low + (static_cast<std::int64_t>(r) * 3 + part) * rank + r8 * 8 : low,
                                      real ? 16 : 0);
    }
    const auto* b_base = static_cast<const __nv_bfloat16*>(bank.b) + static_cast<std::int64_t>(slot) * bank.b_stride;
    for (int c = tid; c < kExpandCols * (KR / 8); c += kThreads) {
        const int col   = c / (KR / 8);
        const int r8    = c - col * (KR / 8);
        const bool real = r8 * 8 < rank;
        cp_async_zfill<16, Cache::cg>(&b_s[col * kLd + r8 * 8],
                                      real ? b_base + static_cast<std::int64_t>(col0 + col) * bank.rank + r8 * 8 : b_base,
                                      real ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    float acc[kExpandCols / 8][4] = {};
    const int a_row = warp * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) << 3;
#pragma unroll
    for (int kk = 0; kk < KR / 16; ++kk) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3], smem_addr(&l_s[a_row * kLd + kk * 16 + a_col]));
#pragma unroll
        for (int j = 0; j < kExpandCols / 8; ++j) {
            unsigned bf[2];
            ldmatrix_x2(bf[0], bf[1], smem_addr(&b_s[(j * 8 + b_row) * kLd + kk * 16 + b_col]));
            mma_bf16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
        }
    }
    __syncthreads(); // the operands are dead: the delta takes their shared memory
    const int gid = lane >> 2;
    const int lid = lane & 3;
#pragma unroll
    for (int j = 0; j < kExpandCols / 8; ++j) {
        const int col  = j * 8 + 2 * lid;
        const int row0 = warp * 16 + gid;
        *reinterpret_cast<float2*>(&c_s[row0 * kCLd + col])       = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(&c_s[(row0 + 8) * kCLd + col]) = make_float2(acc[j][2], acc[j][3]);
    }
    __syncthreads();
    const int offset = part == part_first ? offset_first : offset_second;
    for (int c = tid; c < kTileRows * (kExpandCols / 8); c += kThreads) {
        const int i  = c / (kExpandCols / 8);
        const int c8 = c - i * (kExpandCols / 8);
        const int r  = rows_s[i];
        if (r < 0) { continue; }
        auto* dst          = reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(r) * out_ld + offset + col0 + c8 * 8);
        uint4 v            = *dst;
        auto* v2           = reinterpret_cast<__nv_bfloat162*>(&v);
        const float* delta = &c_s[i * kCLd + c8 * 8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 o = __bfloat1622float2(v2[e]);
            if (delta[2 * e] != 0.0F) { v2[e].x = __float2bfloat16_rn(o.x + delta[2 * e]); }
            if (delta[2 * e + 1] != 0.0F) { v2[e].y = __float2bfloat16_rn(o.y + delta[2 * e + 1]); }
        }
        *dst = v;
    }
}

int round16(int rank) { return (rank + 15) / 16 * 16; }

template <bool kAct>
void launch_shrink(int width, dim3 grid, const __nv_bfloat16* input, int input_ld, int k,
                   const RoutedAdapterCall& call, const AdapterRows& rows, const ScratchViews& views,
                   int part_first, int parts, cudaStream_t stream) {
    const auto go = [&](auto n) {
        shrink_kernel<decltype(n)::value, kAct><<<grid, kThreads, 0, stream>>>(
            input, input_ld, k, call.intermediate, views.tiles, views.tile_count,
            rows.expert_first_token_offset, rows.permuted_to_unpermuted, rows.tokens, call.banks,
            part_first, parts, call.slots, call.slot_stride, call.rank, views.low);
    };
    switch (width) {
    case 16: go(std::integral_constant<int, 16>{}); break;
    case 32: go(std::integral_constant<int, 32>{}); break;
    case 64: go(std::integral_constant<int, 64>{}); break;
    default: throw std::logic_error("trtllm_moe lora: shrink width outside the kernels");
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_expand(int rank16, dim3 grid, __nv_bfloat16* out, int out_ld, const RoutedAdapterCall& call,
                   const AdapterRows& rows, const ScratchViews& views, int part_first, int parts,
                   int offset_first, int offset_second, int n, cudaStream_t stream) {
    const auto go = [&](auto kr) {
        expand_kernel<decltype(kr)::value><<<grid, kThreads, 0, stream>>>(
            out, out_ld, views.low, views.tiles, views.tile_count, rows.expert_first_token_offset,
            rows.permuted_to_unpermuted, rows.tokens, call.banks, part_first, parts, offset_first,
            offset_second, call.slots, call.slot_stride, call.rank, n);
    };
    switch (rank16) {
    case 16: go(std::integral_constant<int, 16>{}); break;
    case 32: go(std::integral_constant<int, 32>{}); break;
    default: throw std::logic_error("trtllm_moe lora: expand rank outside the kernels");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t adapter_scratch_bytes(std::int64_t rows, std::int32_t experts, std::int32_t rank) {
    if (rows < 0 || experts <= 0 || rank <= 0) {
        throw std::invalid_argument("trtllm_moe lora: invalid scratch request");
    }
    return aligned(static_cast<std::size_t>(rows) * 3 * rank * sizeof(__nv_bfloat16)) +
           aligned(static_cast<std::size_t>(tile_capacity(rows, experts)) * sizeof(int2)) +
           aligned(sizeof(std::int32_t));
}

void validate_adapter_call(const RoutedAdapterCall& call, std::int64_t rows) {
    if (call.banks == nullptr || call.slots == nullptr || call.x == nullptr) {
        throw std::invalid_argument("trtllm_moe lora: a routed adapter call needs its banks, slots and input");
    }
    if (call.rank <= 0 || call.rank > kAdapterMaxRank || call.rank % 8 != 0) {
        throw std::invalid_argument("trtllm_moe lora: the W4A4 expert route serves adapter ranks that are multiples "
                                    "of 8 up to " + std::to_string(kAdapterMaxRank) +
                                    " (--max-lora-rank " + std::to_string(call.rank) + ")");
    }
    if (call.hidden <= 0 || call.intermediate <= 0 || call.hidden % kShrinkK != 0 ||
        call.hidden % kExpandCols != 0 || call.intermediate % kShrinkK != 0 ||
        call.intermediate % kExpandCols != 0) {
        throw std::invalid_argument("trtllm_moe lora: expert widths must be multiples of 128");
    }
    if (call.experts <= 0 || call.experts > 1024 || call.slot_count <= 0 || rows < 0) {
        throw std::invalid_argument("trtllm_moe lora: invalid expert, slot or row count");
    }
    if (call.scratch == nullptr ||
        (reinterpret_cast<std::uintptr_t>(call.scratch) & (kScratchAlign - 1)) != 0 ||
        call.scratch_bytes < adapter_scratch_bytes(rows, call.experts, call.rank)) {
        throw std::invalid_argument("trtllm_moe lora: the round's " + std::to_string(rows) +
                                    " routed paths need " +
                                    std::to_string(adapter_scratch_bytes(rows, call.experts, call.rank)) +
                                    " bytes of aligned adapter scratch, the store holds " +
                                    std::to_string(call.scratch_bytes));
    }
}

void adapter_fc1(void* context, const AdapterRows& rows, __nv_bfloat16* product, cudaStream_t stream) {
    const auto& call = *static_cast<const RoutedAdapterCall*>(context);
    validate_adapter_call(call, rows.rows);
    if (rows.rows <= 0 || rows.tokens <= 0) { return; }
    const ScratchViews views = scratch_views(call, rows.rows);
    tile_map_kernel<<<1, static_cast<unsigned>((call.experts + 31) / 32 * 32), 0, stream>>>(
        rows.expert_first_token_offset, call.experts, views.tiles, views.tile_count);
    CUDA_CHECK(cudaGetLastError());
    const int rank16    = round16(call.rank);
    const auto tiles    = static_cast<unsigned>(views.tiles_cap);
    const auto slots    = static_cast<unsigned>(call.slot_count);
    const int gated_ld  = 2 * call.intermediate;
    // gate (bank part 0) and up (part 1) from the runner's BF16 input rows.
    launch_shrink<false>(2 * rank16, dim3(tiles, slots), call.x, call.hidden, call.hidden, call, rows, views,
                         /*part_first=*/0, /*parts=*/2, stream);
    // The runner's product is [up; gate]: the gate delta lands at column `intermediate`, up at 0.
    launch_expand(rank16, dim3(tiles, static_cast<unsigned>(call.intermediate / kExpandCols), 2 * slots), product,
                  gated_ld, call, rows, views, /*part_first=*/0, /*parts=*/2,
                  /*offset_first=*/call.intermediate, /*offset_second=*/0, call.intermediate, stream);
    // The down projection's low-rank input, from the adapted product the activation reads next.
    launch_shrink<true>(rank16, dim3(tiles, slots), product, gated_ld, call.intermediate, call, rows, views,
                        /*part_first=*/2, /*parts=*/1, stream);
}

void adapter_fc2(void* context, const AdapterRows& rows, __nv_bfloat16* product, cudaStream_t stream) {
    const auto& call = *static_cast<const RoutedAdapterCall*>(context);
    validate_adapter_call(call, rows.rows);
    if (rows.rows <= 0 || rows.tokens <= 0) { return; }
    const ScratchViews views = scratch_views(call, rows.rows);
    const int rank16 = round16(call.rank);
    launch_expand(rank16,
                  dim3(static_cast<unsigned>(views.tiles_cap), static_cast<unsigned>(call.hidden / kExpandCols),
                       static_cast<unsigned>(call.slot_count)),
                  product, call.hidden, call, rows, views, /*part_first=*/2, /*parts=*/1, 0, 0, call.hidden, stream);
}

} // namespace sinfer::ops::detail::trtllm_moe
