#pragma once

#include "api/ops/gqa_attention.h"

// gqa_block_visible is shared with the decode kernel.
#include "ops/kernel/gqa_attention_decode_bf16.cuh"

// BF16-only GQA prompt kernel. INT8 has an independent kernel body and resource
// policy in gqa_attention_prefill_i8.cuh.
//
//   * Br = 64 query rows and Bc = 32 key columns per CTA tile.
//   * 4 warps / 128 threads; each warp owns 16 query rows of the tile.
//   * Q, K, V staged in (Br + 2*Bc) * head_dim bf16 of dynamic shared memory
//     (64 KiB at head dim 256, 32 KiB at 128; at 512 two CTAs split the output
//     columns and V holds only a CTA's half), single-buffered, with
//     the cp.async of the next K/V tile overlapped against the current
//     QK / PV tensor-core work (exactly FA's single-buffer overlap pattern).
//   * m16n8k16 bf16 MMA for both S = Q Kᵀ and O += P V, online softmax in exp2.
//
// The op first writes the new chunk K/V into absolute positions in the paged cache,
// then computes causal GQA attention for
// every chunk token over all cached history using bottom-right causal alignment
// (query row i attends to keys [0, base_pos + i]).

#include <math_constants.h>

#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/gqa_attention_kv_fp4.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"

// ldmatrix .m16n16 .trans .b8, which the e4m3 P V product reads V's codes with, is an sm_12x
// family instruction (120a, 121a and the family targets); the launcher gates the path on the
// device's compute capability.
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && \
    __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300
#define SINFER_SM12X_LDMATRIX_B8 1
#endif

namespace sinfer::ops {

template <typename Geometry, typename Metadata, typename CacheT = __nv_bfloat16>
__global__ void gqa_attention_prefill_fill_bf16_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    CacheT* __restrict__ cache_k, CacheT* __restrict__ cache_v, std::int32_t width) {
    constexpr bool kFp8Cache = GqaKvIsFp8<CacheT>::value;
    constexpr bool kFp4Cache = GqaKvIsFp4<CacheT>::value;
    constexpr int D        = Geometry::HeadDim;
    // 8 bf16 == 16 B, matching the cache row alignment; a packed FP4 row encodes whole blocks.
    constexpr int VecElems = kFp4Cache ? kGqaKvFp4Block : 8;
    const int tokens       = metadata.valid_tokens(width);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n =
        static_cast<std::int64_t>(tokens) * Geometry::KVHeads * (D / VecElems);
    if (idx >= n) { return; }

    const int vec                   = static_cast<int>(idx % (D / VecElems));
    const int tmp                   = static_cast<int>(idx / (D / VecElems));
    const int kv_head               = tmp % Geometry::KVHeads;
    const int token                 = tmp / Geometry::KVHeads;
    const int d                     = vec * VecElems;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    // Every lane looks its own page up. The lane0-plus-broadcast form this
    // replaced was valid only while a warp was guaranteed to share one
    // `position`, which holds exactly when D / VecElems == 32, i.e. head dim 256.
    // At 128 a warp spans two `tmp` values, which always differ in kv_head and
    // straddle a token boundary once every KVHeads warps, so the broadcast wrote
    // those lanes' K/V to the wrong cache page -- silently, with no hang here
    // only because n stays a multiple of 32 for this geometry.
    const int physical_page = paged_kv_physical_page(block_table, position);
    const std::int64_t src_off =
        static_cast<std::int64_t>(d) +
        static_cast<std::int64_t>(D) * (kv_head + Geometry::KVHeads * token);

    const std::int64_t cache_off = paged_kv_element_offset<D, Geometry::KVHeads>(
        physical_page, kv_head, position & kPagedKVPageMask, d);
    if constexpr (kFp8Cache) {
        gqa_kv_store_fp8x8(&cache_k[cache_off], &k[src_off]);
        gqa_kv_store_fp8x8(&cache_v[cache_off], &v[src_off]);
    } else if constexpr (kFp4Cache) {
        gqa_kv_fp4_store16<D>(cache_k, cache_off, &k[src_off]);
        gqa_kv_fp4_store16<D>(cache_v, cache_off, &v[src_off]);
    } else {
        store_vec(&cache_k[cache_off], load_vec<int4>(&k[src_off]));
        store_vec(&cache_v[cache_off], load_vec<int4>(&v[src_off]));
    }
}

// Stage one [Bc, D] K or V tile from the per-kv-head contiguous cache into the
// swizzled smem buffer. Keys beyond max_query_abs (which the causal mask always
// drops) are zeroed so the padded/uninitialized cache tail never feeds NaNs into
// the tensor cores. Mirrors FA's predicated K/V cp.async + Clear_OOB path.
// `Cols` columns from `col0` (a V tile shared between output-split CTAs), the whole row by default.
template <typename Geometry, typename CacheT = __nv_bfloat16, int Cols = Geometry::HeadDim>
__device__ __forceinline__ void gqa_prefill_stage_kv(__nv_bfloat16* dst, const CacheT* cache,
                                                     int kv_head, int k0, int max_query_abs,
                                                     int physical_page, int tid, int col0 = 0) {
    constexpr int D         = Geometry::HeadDim;
    constexpr int Bc        = kGqaPrefillBcFor<Geometry::HeadDim>;
    constexpr int Threads   = kGqaPrefillThreads;
    constexpr int VecPerRow = Cols / 8; // 8 bf16 per 16B cp.async
    const bool full_tile    = (k0 + Bc - 1) <= max_query_abs;
    if constexpr (GqaKvIsFp4<CacheT>::value) {
        // Packed FP4 rows widen to the BF16 values they hold, into the same swizzled slots.
        const std::int64_t base = paged_kv_element_offset<D, Geometry::KVHeads>(
                                      physical_page, kv_head, k0 & kPagedKVPageMask, 0) + col0;
#pragma unroll
        for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
            const int key_l  = chunk / VecPerRow;
            const int d      = (chunk % VecPerRow) * 8;
            __nv_bfloat16* p = &dst[key_l * Cols + gqa_prefill_swz(key_l, d)];
            if (full_tile || (k0 + key_l) <= max_query_abs) {
                store_vec(p, gqa_kv_fp4_dequant8<D>(cache, base + key_l * D + d));
            } else {
                store_vec(p, make_int4(0, 0, 0, 0));
            }
        }
        return;
    }
    // Block base pointer computed once (int64); per-element offsets stay 32-bit.
    constexpr bool kFp8Cache = GqaKvIsFp8<CacheT>::value;
    const CacheT* cache_block =
        cache + paged_kv_element_offset<D, Geometry::KVHeads>(
                    physical_page, kv_head, k0 & kPagedKVPageMask, 0) + col0;
    // e4m3 codes are widened on the way into the swizzled tile; bf16 moves untouched.
    const auto stage_one = [](__nv_bfloat16* p, const CacheT* src) {
        if constexpr (kFp8Cache) {
            store_vec(p, gqa_kv_dequant_fp8x8_from(src));
        } else {
            cp_async<16, Cache::cg>(p, src);
        }
    };
    if (full_tile) {
#pragma unroll
        for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
            const int key_l  = chunk / VecPerRow;
            const int d      = (chunk % VecPerRow) * 8;
            __nv_bfloat16* p = &dst[key_l * Cols + gqa_prefill_swz(key_l, d)];
            stage_one(p, &cache_block[key_l * D + d]);
        }
    } else {
#pragma unroll
        for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
            const int key_l  = chunk / VecPerRow;
            const int d      = (chunk % VecPerRow) * 8;
            __nv_bfloat16* p = &dst[key_l * Cols + gqa_prefill_swz(key_l, d)];
            if ((k0 + key_l) <= max_query_abs) {
                stage_one(p, &cache_block[key_l * D + d]);
            } else {
                store_vec(p, make_int4(0, 0, 0, 0));
            }
        }
    }
}

// Byte offset of code `d` of row `row` in an e4m3 tile whose 16-byte chunks are XOR-swizzled by
// row, the byte image of gqa_prefill_swz's bf16 tiles: an m16n8k32 e4m3 fragment covers the same
// 32 bytes of a row as an m16n8k16 bf16 one, so the ldmatrix addressing carries over unchanged.
template <int D>
__device__ __forceinline__ int gqa_prefill_swz8(int row, int d) {
    return row * D + ((((d >> 4) ^ (row & 7)) << 4) | (d & 15));
}

// The e4m3 P V product (PvFp8) takes P straight from the score registers as the m16n8k32 A
// operand, which wants keys 4l..4l+3 of each 16 in thread l of a quad, while an m16n8 score
// fragment gives that thread columns 2l, 2l+1 of each 8-column n-tile. The K tile's rows are
// therefore stored in a fixed key order (SageAttention2's trick, the sum over keys being
// order-free): score column 16h + 8t + 2l + i holds key 16h + 4l + 2t + i, so a thread's columns
// are its four A-operand keys, and V's codes stay in key order for ldmatrix .b8 to transpose.
// The K row a block-local key lands in, and the key a score column holds.
__device__ __forceinline__ int gqa_prefill_pv8_row(int key) {
    return (key & 16) | ((key & 2) << 2) | ((key >> 1) & 6) | (key & 1);
}
__device__ __forceinline__ int gqa_prefill_pv8_column_key(int column) {
    return (column & 16) | ((column & 6) << 1) | ((column >> 2) & 2) | (column & 1);
}

// What P is multiplied by before its e4m3 rounding, so the block's largest probability (1) lands
// on e4m3's largest finite value and small ones keep their subnormal range; divided out with l.
inline constexpr float kGqaPrefillPv8Scale = 448.0F;

// One key block's softmax in flight in the software-pipelined e4m3 P V loop: the block's row maxima,
// exponent bases and rescale factors, its row sums, and P packed as the m16n8k32 A operand.
struct GqaPrefillPv8Softmax {
    float bm0, bm1, base0, base1, alpha0, alpha1, bl0, bl1;
    unsigned p8[4];
};

// A warp's scores of one key block in the e4m3 P V loop: an m16n8 fragment per 8-key n-tile. The
// loop's lambdas take it under this name: a lambda parameter whose type names the kernel's own
// constexpr n-tile count crashes cudafe++ (CUDA 13.0).
template <int HeadDim>
using GqaPrefillPv8Scores = float[kGqaPrefillBcFor<HeadDim> / 8][4];

// Two 16x16 tiles of e4m3 codes, rows keys 0-15 and 16-31 at lanes 0-15 and 16-31's addresses,
// transposed: lane l gets keys 4(l%4)..+3 of columns l/4 and 8 + l/4 from the first tile (b0, b1)
// and the same of the second (b2, b3) -- the m16n8k32 B operand of two 8-column n-tiles.
__device__ __forceinline__ void gqa_ldmatrix_x2_trans_b8(unsigned& b0, unsigned& b1, unsigned& b2,
                                                         unsigned& b3, unsigned addr) {
#if !defined(__CUDA_ARCH__) || defined(SINFER_SM12X_LDMATRIX_B8)
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                 : "r"(addr));
#else
    // An sm_12x instruction; the launcher's compute-capability gate keeps this unreachable.
    (void)addr;
    b0 = b1 = b2 = b3 = 0U;
    __trap();
#endif
}

// Land one [Bc, D] block of e4m3 codes in the raw arena with cp.async, unswizzled for widening or
// swizzled for the e4m3 tensor cores to read as they are. Keys past max_query_abs are zeroed,
// which widens to +0, for the same reason gqa_prefill_stage_kv zeroes them: a stale code can be a
// NaN. `Cols` codes of each key from `col0` (an output-split CTA's V columns), whole rows by
// default. `PermuteKeys` lands each key in its gqa_prefill_pv8_row (the e4m3 P V product's K).
template <typename Geometry, bool Swizzle = false, int Cols = Geometry::HeadDim,
          bool PermuteKeys = false>
__device__ __forceinline__ void gqa_prefill_stage_raw_fp8(std::uint8_t* dst,
                                                          const std::uint8_t* cache, int kv_head,
                                                          int k0, int max_query_abs,
                                                          int physical_page, int tid, int col0 = 0) {
    constexpr int D         = Geometry::HeadDim;
    constexpr int Bc        = kGqaPrefillBcFor<Geometry::HeadDim>;
    constexpr int VecPerRow = Cols / 16; // 16 codes per 16B cp.async
    static_assert(!Swizzle || Cols == D, "only whole K rows land swizzled");
    static_assert(!PermuteKeys || Bc == 32, "the permuted key order covers 32-key blocks");
    const bool full_tile    = (k0 + Bc - 1) <= max_query_abs;
    const std::uint8_t* cache_block =
        cache + paged_kv_element_offset<D, Geometry::KVHeads>(physical_page, kv_head,
                                                              k0 & kPagedKVPageMask, 0) + col0;
#pragma unroll
    for (int chunk = tid; chunk < Bc * VecPerRow; chunk += kGqaPrefillThreads) {
        const int key_l = chunk / VecPerRow;
        const int d     = (chunk % VecPerRow) * 16;
        const int row   = PermuteKeys ? gqa_prefill_pv8_row(key_l) : key_l;
        std::uint8_t* p = &dst[Swizzle ? gqa_prefill_swz8<D>(row, d) : row * Cols + d];
        if (full_tile || (k0 + key_l) <= max_query_abs) {
            cp_async<16, Cache::cg>(p, &cache_block[key_l * D + d]);
        } else {
            store_vec(p, make_int4(0, 0, 0, 0));
        }
    }
}

// Quantize this warp's 16 query rows of the tile to e4m3, each against its own absolute maximum
// (mapped to 448), into the swizzled e4m3 Q tile, and record each row's scale. A row is D / 8
// chunks of eight values, a lane each up to 256 wide and a lane every 32 past it; rows past
// `rows_valid` are zero, with a zero scale.
template <int D>
__device__ __forceinline__ void gqa_prefill_quantize_q_fp8(std::uint8_t* q8, float* q_scale,
                                                           const __nv_bfloat16* q_block,
                                                           int row_stride, int rows_valid,
                                                           int warp_row0, int lane) {
    constexpr int Chunks      = D / 8;
    constexpr int LanesPerRow = Chunks < 32 ? Chunks : 32;
    constexpr int PerLane     = Chunks / LanesPerRow;
    constexpr int RowsPerStep = 32 / LanesPerRow;
    static_assert(Chunks % LanesPerRow == 0 && 16 % RowsPerStep == 0);
#pragma unroll
    for (int r = 0; r < 16; r += RowsPerStep) {
        const int row = warp_row0 + r + lane / LanesPerRow;
        float2 x[PerLane][4];
        float amax = 0.0f;
#pragma unroll
        for (int c = 0; c < PerLane; ++c) {
            const int d = (lane % LanesPerRow + c * LanesPerRow) * 8;
            int4 raw    = make_int4(0, 0, 0, 0);
            if (row < rows_valid) { raw = load_vec<int4>(&q_block[row * row_stride + d]); }
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[c][i] = __bfloat1622float2(pairs[i]);
                amax    = fmaxf(amax, fmaxf(fabsf(x[c][i].x), fabsf(x[c][i].y)));
            }
        }
        amax            = warp_max<LanesPerRow>(amax);
        const float inv = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
        for (int c = 0; c < PerLane; ++c) {
            const int d = (lane % LanesPerRow + c * LanesPerRow) * 8;
            unsigned codes[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                codes[i] = __nv_cvt_float2_to_fp8x2(make_float2(x[c][i].x * inv, x[c][i].y * inv),
                                                    __NV_SATFINITE, __NV_E4M3);
            }
            store_vec(&q8[gqa_prefill_swz8<D>(row, d)],
                      make_int2(static_cast<int>(codes[0] | (codes[1] << 16)),
                                static_cast<int>(codes[2] | (codes[3] << 16))));
        }
        if (lane % LanesPerRow == 0) { q_scale[row] = amax * (1.0f / 448.0f); }
    }
}

// Widen raw codes into the swizzled bf16 tile, with the codec gqa_prefill_stage_kv uses, so the
// tile holds the same bits either way. A thread widens the 8-code chunks `tid + i * Threads`;
// the slice form hands out chunks [begin, end) of those, so a caller can spread one block's
// widening over the steps of an MMA loop.
template <int D>
inline constexpr int kGqaPrefillWidenChunks =
    kGqaPrefillBcFor<D> * D / 8 / kGqaPrefillThreads;

template <int D>
__device__ __forceinline__ void gqa_prefill_widen_fp8_slice(__nv_bfloat16* dst,
                                                            const std::uint8_t* raw, int tid,
                                                            int begin, int end) {
    constexpr int VecPerRow = D / 8;
#pragma unroll
    for (int i = begin; i < end; ++i) {
        const int chunk = tid + i * kGqaPrefillThreads;
        const int key_l = chunk / VecPerRow;
        const int d     = (chunk % VecPerRow) * 8;
        store_vec(&dst[key_l * D + gqa_prefill_swz(key_l, d)],
                  gqa_kv_dequant_fp8x8_raw(load_vec<int2>(&raw[key_l * D + d])));
    }
}

// Land one [Bc] block of packed FP4 rows (kGqaPrefillFp4RowBytes each: codes, then block scales)
// in a raw slot with cp.async, rows back to back as the cache holds them: a 32-key block never
// crosses a 64-key page, so the block is one contiguous run of the page, and a row is a whole
// number of 16-byte chunks. Rows past max_query_abs land as zeros (codes 0 under scale 0 widen to
// +0), as gqa_prefill_stage_kv zeroes them.
template <typename Geometry>
__device__ __forceinline__ void gqa_prefill_stage_raw_fp4(std::uint8_t* dst, const std::uint8_t* cache,
                                                          int kv_head, int k0, int max_query_abs,
                                                          int physical_page, int tid) {
    constexpr int D         = Geometry::HeadDim;
    constexpr int Bc        = kGqaPrefillBcFor<D>;
    constexpr int RowBytes  = kGqaPrefillFp4RowBytes<D>;
    constexpr int VecPerRow = RowBytes / 16;
    static_assert(RowBytes % 16 == 0 && kPagedKVPageSize % Bc == 0);
    const bool full_tile = (k0 + Bc - 1) <= max_query_abs;
    const std::uint8_t* block =
        cache + paged_kv_element_offset<RowBytes, Geometry::KVHeads>(physical_page, kv_head,
                                                                     k0 & kPagedKVPageMask, 0);
#pragma unroll
    for (int chunk = tid; chunk < Bc * VecPerRow; chunk += kGqaPrefillThreads) {
        const int key_l = chunk / VecPerRow;
        if (full_tile || (k0 + key_l) <= max_query_abs) {
            cp_async<16, Cache::cg>(&dst[chunk * 16], &block[chunk * 16]);
        } else {
            store_vec(&dst[chunk * 16], make_int4(0, 0, 0, 0));
        }
    }
}

// Widen a slot's packed FP4 rows into the swizzled bf16 tile through gqa_kv_fp4_widen8, the codec
// every FP4 reader uses, so the tile holds the bits gqa_prefill_stage_kv's global widening gives.
// Chunks are handed out as gqa_prefill_widen_fp8_slice hands them out.
template <int D>
__device__ __forceinline__ void gqa_prefill_widen_fp4_slice(__nv_bfloat16* dst,
                                                            const std::uint8_t* raw, int tid,
                                                            int begin, int end) {
    constexpr int VecPerRow = D / 8;
    constexpr int RowBytes  = kGqaPrefillFp4RowBytes<D>;
#pragma unroll
    for (int i = begin; i < end; ++i) {
        const int chunk         = tid + i * kGqaPrefillThreads;
        const int key_l         = chunk / VecPerRow;
        const int d             = (chunk % VecPerRow) * 8;
        const std::uint8_t* row = raw + key_l * RowBytes;
        store_vec(&dst[key_l * D + gqa_prefill_swz(key_l, d)],
                  gqa_kv_fp4_widen8(*reinterpret_cast<const std::uint32_t*>(row + d / 2),
                                    row[D / 2 + d / 16]));
    }
}
static_assert(kGqaPrefillFp4RowBytes<256> == kGqaKvFp4RowBytes<256>);

// FlashAttention-2 forward, one CTA per (query 64-row block, query head, output slice). Grid is
// (ceil(tokens/64), q_heads, kGqaPrefillOutSplit). seqlen_q = tokens, seqlen_k = base_pos + tokens, with
// bottom-right causal alignment (query row i sees keys [0, base_pos + i]). The grid's q_heads
// is the tensors' query head count: the geometry's own, or a query group the registry does not
// carry (Qwen3-8B's 32 over 8) over the geometry's KV heads and head dimension, which are all
// the staging and the tiles depend on.
// `Sparse` adds the QSA block selection (design/INFERENCE.md, phase 4): one bit per block of
// `SparseBlock` cells for every query row of the chunk. `Sparse == false` is the dense kernel.
// `QkFp8` (an e4m3 cache only) takes S = Q Kᵀ on the e4m3 tensor cores, one raw block in
// flight (kGqaPrefillFp8QkSmemBytes), two CTAs to an SM up to 256 wide; false keeps it in bf16.
// `Gather` (Sparse only) walks the blocks the tile's rows selected between them
// (block_mask.tile_blocks, ops::qsa_tile_union) instead of every key of the history: a key block
// is Bc / SparseBlock of those blocks, in key order, and each row still masks the blocks only its
// neighbours chose.
// `PvFp8` (QkFp8, 32-key blocks, sm_12x) takes O += P V on the e4m3 tensor cores too: P rounded
// to e4m3 straight from the score registers, V's codes read as the cache holds them by ldmatrix
// .b8, nothing widened. The bf16 V tile's room holds a second block of K and V codes, so a block's
// codes land a whole block ahead behind one barrier per block, and the loop is software-pipelined:
// block kb + 1's Q Kᵀ goes to the tensor cores with block kb's softmax between its steps.
// MEASURED (DGX Spark, d256-h16-kv2, 2,048 new tokens over 32K and 131K cached keys): 110 ->
// 147 TFLOP/s, ~154 pipelined, ~169 with whole blocks' codes landed from precomputed offsets. Skipping parts of the bf16-P V kernel one at a time had shown it waiting, not
// tensor-bound: its non-tensor work alone (staging, widening, softmax, two barriers) took about as
// long as the whole kernel.
template <typename Geometry, typename Metadata, typename CacheT = __nv_bfloat16,
          bool Sparse = false, int SparseBlock = 4, bool QkFp8 = false, bool Gather = false,
          bool PvFp8 = false, bool Fp4Direct = false>
__launch_bounds__(kGqaPrefillThreads, QkFp8 ? 2 : 1) __global__
    void gqa_attention_prefill_bf16_kernel(const __nv_bfloat16* __restrict__ q,
                                           const CacheT* __restrict__ cache_k,
                                           const CacheT* __restrict__ cache_v,
                                           Metadata metadata,
                                           const std::int32_t* __restrict__ positions, float scale,
                                           __nv_bfloat16* __restrict__ out, std::int32_t width,
                                           GqaBlockMask block_mask = GqaBlockMask{}) {
    constexpr int D             = Geometry::HeadDim;
    constexpr int Br            = kGqaPrefillBr;      // 64 query rows
    constexpr int Bc            = kGqaPrefillBcFor<Geometry::HeadDim>;      // 64 key cols
    constexpr int Threads       = kGqaPrefillThreads; // 128
    constexpr int QKNt          = Bc / 8;             // 8  QK score n-tiles
    constexpr int QKKs          = D / 16;             // QK contraction steps over head_dim
    // This CTA's output columns: all of them, or one of kGqaPrefillOutSplit slices of a 512-wide
    // head (blockIdx.z), whose V tile holds only those columns.
    constexpr int OutSplit      = kGqaPrefillOutSplit<D>;
    constexpr int DOut          = D / OutSplit;
    constexpr int PVNt          = DOut / 8;           // PV output n-tiles
    constexpr int PVKs          = Bc / 16;            // 4  PV contraction steps over keys
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(Threads == 128);
    // ldmatrix addresses below are byte offsets into the swizzled tiles, so every
    // row/tile step is a multiple of the row's byte width. Deriving them from D
    // rather than writing 512/4096/8192 is what makes the kernel head-dim generic;
    // the swizzle itself (8 chunks of 8 bf16) needs 8 <= D/8, i.e. D >= 64.
    static_assert(D >= 64 && D % 64 == 0, "head dimension must be a multiple of 64");
    constexpr unsigned RowBytes    = static_cast<unsigned>(D) * 2u;  // 512 at D=256
    constexpr unsigned EightRows   = RowBytes * 8u;                  // 4096 at D=256
    // The V tile's rows are the CTA's output columns.
    constexpr unsigned VRowBytes     = static_cast<unsigned>(DOut) * 2u;
    constexpr unsigned VEightRows    = VRowBytes * 8u;
    constexpr unsigned VSixteenRows  = VRowBytes * 16u;

    // e4m3 Q Kᵀ: the Q and K tiles are e4m3 codes, a byte a value, and the contraction steps
    // are 32 wide; the ldmatrix byte geometry is the bf16 one's (gqa_prefill_swz8).
    constexpr bool kQk8 = QkFp8;
    static_assert(!kQk8 || (GqaKvIsFp8<CacheT>::value && kGqaPrefillFp8QkRegistered<D>));
    constexpr unsigned QkRowBytes  = kQk8 ? static_cast<unsigned>(D) : RowBytes;
    constexpr unsigned QkEightRows = QkRowBytes * 8u;
    // e4m3 codes in flight: two [Bc, D] slots each for K and V on the widening path
    // (kGqaPrefillFp8Raw), one each for the e4m3 one. Block j's codes live in slot
    // (j - n_block_min) % Slots.
    constexpr bool kRawFp8 = GqaKvIsFp8<CacheT>::value && kGqaPrefillFp8Raw<D> && !kQk8;
    // Packed FP4 rows take the same raw pipeline, a slot row being the packed row
    // (kGqaPrefillFp4Raw); `Fp4Direct` keeps the earlier widening from global memory (A/B only).
    constexpr bool kRawFp4 = GqaKvIsFp4<CacheT>::value && kGqaPrefillFp4Raw<D> && !Fp4Direct;
    constexpr bool kRaw    = kRawFp8 || kRawFp4;
    constexpr int RawRow   = kRawFp4 ? kGqaPrefillFp4RowBytes<D> : D;
    // e4m3 P V: two slots each, K in gqa_prefill_pv8_row order, V in key order, both swizzled.
    constexpr bool kPv8 = PvFp8;
    static_assert(!kPv8 || (kQk8 && Bc == 32 && OutSplit == 1),
                  "e4m3 P V rides on the e4m3 Q K^T path's 32-key blocks and whole rows");
    constexpr int Slots    = kQk8 && !kPv8 ? 1 : 2;
    // The widening path stages whole V rows; the e4m3 one lands and widens the CTA's V columns.
    static_assert(OutSplit == 1 || !kRaw, "an output split stages its V columns");
    // V codes widened per thread per key block: the CTA's columns only.
    constexpr int VWidenChunks = Bc * DOut / 8 / Threads;
    static_assert(VWidenChunks * 8 * Threads == Bc * DOut);
    static_assert(!Gather || (Sparse && Bc % SparseBlock == 0 && SparseBlock % 2 == 0),
                  "a gathered key block holds whole selection blocks, and a key pair one block");
    static_assert(!GqaKvIsFp4<CacheT>::value || ((!Gather || kRawFp4) && !kQk8 && !kPv8),
                  "packed FP4 rows take the BF16 cache's tiles: gathered blocks on the raw pipeline only, no "
                  "e4m3 MMA");

    extern __shared__ __align__(16) __nv_bfloat16 gqa_smem[];
    __nv_bfloat16* q_s;  // [Br, D] swizzled; e4m3 codes under kQk8
    __nv_bfloat16* k_s;  // [Bc, D] swizzled; unused under kQk8, which reads K from its codes
    __nv_bfloat16* v_s;  // [Bc, DOut] swizzled
    std::uint8_t* k_raw;
    std::uint8_t* v_raw;
    float* q_scale_s = nullptr; // [Br] e4m3 Q row scales
    if constexpr (kQk8) {
        auto* bytes = reinterpret_cast<std::uint8_t*>(gqa_smem);
        q_s         = gqa_smem;
        q_scale_s   = reinterpret_cast<float*>(bytes + Br * D);
        k_raw       = reinterpret_cast<std::uint8_t*>(q_scale_s + Br);
        v_raw       = k_raw + Slots * Bc * D;
        // e4m3 P V reads V's codes and keeps no bf16 tile; its second slots fill the same bytes.
        v_s         = kPv8 ? nullptr : reinterpret_cast<__nv_bfloat16*>(v_raw + Slots * Bc * DOut);
        k_s         = nullptr;
    } else {
        q_s   = gqa_smem;
        k_s   = q_s + Br * D;
        v_s   = k_s + Bc * D;
        k_raw = reinterpret_cast<std::uint8_t*>(v_s + Bc * DOut);
        v_raw = k_raw + 2 * Bc * RawRow;
    }

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int d_out0  = static_cast<int>(blockIdx.z) * DOut;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int q_heads = static_cast<int>(gridDim.y);
    const int kv_head = q_head / (q_heads / Geometry::KVHeads);
    const int tokens  = metadata.valid_tokens(width);

    if (q0 >= width) { return; }
    if (q0 >= tokens) {
        gqa_prefill_zero_output_rows<Geometry, DOut>(out, q_head, q0, min(q0 + Br, width), tid,
                                                     Threads, q_heads, d_out0);
        return;
    }
    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16; // this warp owns rows [warp_row0, warp_row0+16)

    // Per-lane precomputed swizzled ldmatrix base addresses (see gqa_prefill_swz_addr).
    const unsigned q_sbase = smem_addr(q_s);
    // Under kQk8 the K fragments come from the first raw slot, a slot's bytes further per slot.
    const unsigned k_sbase = kQk8 ? smem_addr(k_raw) : smem_addr(k_s);
    const unsigned v_sbase = kPv8 ? 0U : smem_addr(v_s);
    // Q A-fragment: row = warp_row0 + a_rowoff, col = k*16 + a_coloff.
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>(warp_row0 + a_rowoff) * QkRowBytes;
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    // K B-fragment via ldmatrix.x4 (2 n-tiles/instr): lanes 16-31 fetch the +8-key
    // half (one EightRows step), lanes with bit3 set fetch the +8 d-contract half.
    const unsigned k_lane_base = k_sbase + static_cast<unsigned>(b_rin) * QkRowBytes +
                                 static_cast<unsigned>(lane >> 4) * QkEightRows;
    const unsigned k_as = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r  = static_cast<unsigned>(b_rin << 4);
    // V B-fragment via ldmatrix.x4.trans (2 n-tiles/instr): row = k*16 + (bit3)*8 + b_rin,
    // col = n*8 + (lane>>4)*8.
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>((lane >> 3) & 1) * VEightRows +
                                 static_cast<unsigned>(b_rin) * VRowBytes;
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    // Stage Q into smem once via cp.async (overlaps with the K(0) prologue load
    // below); it stays resident for the whole key loop. Global Q rows are D bf16
    // contiguous, with a token stride of D*q_heads. The e4m3 Q is quantized in the
    // prologue instead, behind the first block's codes.
    if constexpr (!kQk8) {
        constexpr int VecPerRow      = D / 8;
        const int QRowStride         = D * q_heads; // global stride between tokens
        const __nv_bfloat16* q_block = q + gqa_prefill_q_index<Geometry>(q_head, 0, q0, q_heads);
        if (q0 + Br <= tokens) {
#pragma unroll
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int row    = chunk / VecPerRow;
                const int d      = (chunk % VecPerRow) * 8;
                __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
                cp_async<16, Cache::cg>(p, &q_block[row * QRowStride + d]);
            }
        } else {
#pragma unroll
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int row    = chunk / VecPerRow;
                const int d      = (chunk % VecPerRow) * 8;
                __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
                if (q0 + row < tokens) {
                    cp_async<16, Cache::cg>(p, &q_block[row * QRowStride + d]);
                } else {
                    store_vec(p, make_int4(0, 0, 0, 0));
                }
            }
        }
    }

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = block_mask.tile_last_key(base_pos + q0, base_pos + q0 + tile_rows - 1);
    // Gather: this tile's selected blocks, Bc / SparseBlock to a key block.
    const std::int32_t* tile_list = nullptr;
    int tile_selected             = 0;
    if constexpr (Gather) {
        tile_list = block_mask.tile_blocks + static_cast<std::int64_t>(q_block) * block_mask.tile_stride;
        tile_selected = block_mask.tile_counts[q_block];
    }
    const int n_block_max =
        Gather ? (tile_selected * SparseBlock + Bc - 1) / Bc : (max_query_abs / Bc) + 1;
    // A window makes the oldest keys invisible to every query in this tile, so
    // the loop need not start at zero. The tile's earliest query sits at
    // `base_pos + q0`, and it admits keys from `base_pos + q0 - window + 1`;
    // anything below that is masked for all Br rows. Starting at that key's
    // block turns the scan from O(context) into O(window) per tile -- the mask
    // was correct without this, just paid for on every key ever written.
    // A sparse chunk carries no window (the block mask is its selection), so it
    // keeps starting at zero.
    const int first_visible_key =
        metadata.window > 0 ? (base_pos + q0) - metadata.window + 1 : 0;
    const int n_block_min = !Gather && first_visible_key > 0 ? (first_visible_key / Bc) : 0;


    // A key block and a KV page were the same thing while a block was 64 keys; at 16 they are
    // not, and the page is the one the block's first key lives in. The INT8 prompt kernel
    // always indexed it this way.
    // A gathered block reads each key's own page.
    const auto page_of = [&](int kb) {
        return Gather ? 0 : block_table[(kb * Bc) >> kPagedKVPageShift];
    };
    int physical_page  = page_of(n_block_min);
    // The `column`-th key of gathered block `kb`, or -1 past the selection.
    const auto gathered_key = [&](int kb, int column) {
        const int slot = kb * (Bc / SparseBlock) + column / SparseBlock;
        return slot < tile_selected ? tile_list[slot] * SparseBlock + column % SparseBlock : -1;
    };
    // Land key block kb's e4m3 codes (swizzled for the e4m3 tensor cores, or plain for the
    // widening), or its bf16 rows, from the contiguous history or from the gathered keys. A key
    // past the tile's last query (an open block's unwritten tail) or past the selection lands as
    // zeros, as gqa_prefill_stage_kv's tail does.
    // `Cols` codes of each key from `col0`: K whole, an output-split CTA's V its own columns.
    const auto stage_raw = [&]<bool Swizzle, int Cols = Geometry::HeadDim, bool PermuteKeys = false>(
                               std::uint8_t* dst, const std::uint8_t* codes, int kb, int page,
                               int col0 = 0) {
        if constexpr (Gather) {
            constexpr int VecPerRow = Cols / 16;
#pragma unroll
            for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
                const int key_l = chunk / VecPerRow;
                const int d     = (chunk % VecPerRow) * 16;
                const int row   = PermuteKeys ? gqa_prefill_pv8_row(key_l) : key_l;
                std::uint8_t* p = &dst[Swizzle ? gqa_prefill_swz8<D>(row, d) : row * Cols + d];
                const int key   = gathered_key(kb, key_l);
                if (key >= 0 && key <= max_query_abs) {
                    cp_async<16, Cache::cg>(
                        p, &codes[paged_kv_element_offset<D, Geometry::KVHeads>(
                               block_table[key >> kPagedKVPageShift], kv_head,
                               key & kPagedKVPageMask, col0 + d)]);
                } else {
                    store_vec(p, make_int4(0, 0, 0, 0));
                }
            }
        } else {
            gqa_prefill_stage_raw_fp8<Geometry, Swizzle, Cols, PermuteKeys>(
                dst, codes, kv_head, kb * Bc, max_query_abs, page, tid, col0);
        }
    };
    // `Cols` columns of each key from `col0`: a K tile is whole rows, a V tile the CTA's outputs.
    const auto stage_rows = [&]<int Cols>(__nv_bfloat16* dst, const CacheT* cache, int kb, int page,
                                          int col0) {
        if constexpr (Gather) {
            constexpr int VecPerRow = Cols / 8;
#pragma unroll
            for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
                const int key_l  = chunk / VecPerRow;
                const int d      = (chunk % VecPerRow) * 8;
                __nv_bfloat16* p = &dst[key_l * Cols + gqa_prefill_swz(key_l, d)];
                const int key    = gathered_key(kb, key_l);
                if (key >= 0 && key <= max_query_abs) {
                    const CacheT* src = &cache[paged_kv_element_offset<D, Geometry::KVHeads>(
                        block_table[key >> kPagedKVPageShift], kv_head, key & kPagedKVPageMask,
                        col0 + d)];
                    if constexpr (GqaKvIsFp8<CacheT>::value) {
                        store_vec(p, gqa_kv_dequant_fp8x8_from(src));
                    } else {
                        cp_async<16, Cache::cg>(p, src);
                    }
                } else {
                    store_vec(p, make_int4(0, 0, 0, 0));
                }
            }
        } else {
            gqa_prefill_stage_kv<Geometry, CacheT, Cols>(dst, cache, kv_head, kb * Bc,
                                                         max_query_abs, page, tid, col0);
        }
    };
    const auto stage_k = [&](int kb, int page) {
        stage_rows.template operator()<D>(k_s, cache_k, kb, page, 0);
    };
    const auto stage_v = [&](int kb, int page) {
        stage_rows.template operator()<DOut>(v_s, cache_v, kb, page, d_out0);
    };

    // The raw pipeline, block kb (s = kb - n_block_min):
    //   wait, barrier  K(kb) is widened in k_s; V(kb) and K(kb+1) codes have landed
    //   land           V(kb+1) codes into V slot (s+1)&1, K(kb+2) codes into K slot s&1
    //   QK             widening V(kb) into v_s between the contraction steps
    //   barrier        v_s holds V(kb); every warp is done reading k_s
    //   PV             widening K(kb+1) into k_s between the output tiles
    // so a block's codes land a full block ahead of their widening, and the widening runs in the
    // shadow of the tensor-core work instead of between barriers.
    const auto* codes_k = reinterpret_cast<const std::uint8_t*>(cache_k);
    const auto* codes_v = reinterpret_cast<const std::uint8_t*>(cache_v);
    const auto raw_slot = [&](std::uint8_t* base, int kb) {
        return base + ((kb - n_block_min) & (Slots - 1)) * (Bc * RawRow);
    };
    // The raw pipeline's landing and widening: e4m3 codes, or packed FP4 rows.
    const auto land_raw = [&](std::uint8_t* dst, const std::uint8_t* codes, int kb, int page) {
        if constexpr (kRawFp4 && Gather) {
            // A gathered block's packed rows, each from its own key's page, land back to back as
            // gqa_prefill_stage_raw_fp4 lands a contiguous block's, so the widening reads them alike.
            // A key past the selection or the tile's last query lands as zeros (+0 once widened).
            constexpr int RowBytes  = kGqaPrefillFp4RowBytes<D>;
            constexpr int VecPerRow = RowBytes / 16;
#pragma unroll
            for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
                const int key_l = chunk / VecPerRow;
                const int key   = gathered_key(kb, key_l);
                if (key >= 0 && key <= max_query_abs) {
                    cp_async<16, Cache::cg>(
                        &dst[chunk * 16],
                        codes + paged_kv_element_offset<RowBytes, Geometry::KVHeads>(
                                    block_table[key >> kPagedKVPageShift], kv_head,
                                    key & kPagedKVPageMask, 0) +
                            (chunk % VecPerRow) * 16);
                } else {
                    store_vec(&dst[chunk * 16], make_int4(0, 0, 0, 0));
                }
            }
        } else if constexpr (kRawFp4) {
            gqa_prefill_stage_raw_fp4<Geometry>(dst, codes, kv_head, kb * Bc, max_query_abs, page,
                                                tid);
        } else {
            stage_raw.template operator()<false>(dst, codes, kb, page);
        }
    };
    const auto widen_raw = [&](__nv_bfloat16* dst, const std::uint8_t* raw, int begin, int end) {
        if constexpr (kRawFp4) {
            gqa_prefill_widen_fp4_slice<D>(dst, raw, tid, begin, end);
        } else {
            gqa_prefill_widen_fp8_slice<D>(dst, raw, tid, begin, end);
        }
    };
    // The e4m3 path lands K swizzled, for its ldmatrix, and V plain, for the widening: only the
    // CTA's columns of it under an output split. One slot each.
    const auto stage_qk8 = [&](int kb, int page) {
        stage_raw.template operator()<true>(k_raw, codes_k, kb, page);
        stage_raw.template operator()<false, DOut>(v_raw, codes_v, kb, page, d_out0);
    };
    // This thread's two rows' e4m3 Q scales, times the softmax scale (kQk8).
    float qk_scale0 = scale, qk_scale1 = scale;

    if constexpr (kPv8) {
        // e4m3 P V, software-pipelined the way FlashAttention-3 overlaps a warpgroup's softmax with
        // its next GEMM: block kb + 1's Q Kᵀ goes to the tensor cores first and block kb's softmax
        // runs between its contraction steps, so the exp2s, the row maxima and P's e4m3 packing no
        // longer stand between the two products while the warp's tensor-core work waits. K's codes
        // therefore land two blocks ahead and V's one, in the same two slots each: at block kb's
        // barrier the K slot block kb's Q Kᵀ read (a block earlier) and the V slot block kb - 1's
        // P V read are both free.
        //   prologue  land K(n0) and V(n0), then K(n0 + 1); quantize Q; S(n0) = Q K(n0)ᵀ
        //   block kb  wait, barrier: V(kb) and K(kb + 1) have landed
        //             land V(kb + 1) and K(kb + 2)
        //             S(kb + 1) = Q K(kb + 1)ᵀ, block kb's softmax between its steps
        //             O += P(kb) V(kb)
        constexpr int Ks8 = D / 32;
        // Score arrays in the lambdas' parameter type, GqaPrefillPv8Scores (whose comment says why).
        using Scores = GqaPrefillPv8Scores<Geometry::HeadDim>;
        static_assert(sizeof(Scores) == QKNt * 4 * sizeof(float));
        // A thread's share of a key block's codes is Loads8 16-byte chunks each of K and V: keys
        // key8 + i * KeysPerStep8, bytes [d8, d8 + 16) of the row. Their places in a slot (K's rows
        // permuted, both swizzled) and in the cache's page are the same for every block, so they
        // are worked out once, and a block whose keys are all visible lands from one base pointer
        // a tensor (a 32-key block never crosses a 64-key page). Blocks on the diagonal, and
        // gathered ones, take stage_raw's checked path. MEASURED: building the addresses per block
        // was ~100 integer instructions a thread around its 8 cp.async.
        constexpr int VecPerRow8   = D / 16;
        constexpr int KeysPerStep8 = Threads / VecPerRow8;
        constexpr int Loads8       = Bc / KeysPerStep8;
        static_assert(Threads % VecPerRow8 == 0 && Loads8 * KeysPerStep8 == Bc);
        static_assert(kPagedKVPageSize % Bc == 0, "a key block lies in one page");
        const int key8 = tid / VecPerRow8;
        const int d8   = (tid % VecPerRow8) * 16;
        unsigned k_dst8[Loads8];
        unsigned v_dst8[Loads8];
#pragma unroll
        for (int i = 0; i < Loads8; ++i) {
            const int key = key8 + i * KeysPerStep8;
            k_dst8[i]     = static_cast<unsigned>(gqa_prefill_swz8<D>(gqa_prefill_pv8_row(key), d8));
            v_dst8[i]     = static_cast<unsigned>(gqa_prefill_swz8<D>(key, d8));
        }
        const auto page_codes = [&](const std::uint8_t* codes, int kb, int page) {
            return codes + paged_kv_element_offset<D, Geometry::KVHeads>(page, kv_head,
                                                                         (kb * Bc) & kPagedKVPageMask,
                                                                         key8 * D + d8);
        };
        const auto all_visible = [&](int kb) { return !Gather && kb * Bc + Bc - 1 <= max_query_abs; };
        const auto stage_k8 = [&](int kb, int page) {
            if (all_visible(kb)) {
                std::uint8_t* slot = raw_slot(k_raw, kb);
                const std::uint8_t* src = page_codes(codes_k, kb, page);
#pragma unroll
                for (int i = 0; i < Loads8; ++i) {
                    cp_async<16, Cache::cg>(slot + k_dst8[i], src + i * KeysPerStep8 * D);
                }
            } else {
                stage_raw.template operator()<true, D, true>(raw_slot(k_raw, kb), codes_k, kb, page);
            }
        };
        const auto stage_v8 = [&](int kb, int page) {
            if (all_visible(kb)) {
                std::uint8_t* slot = raw_slot(v_raw, kb);
                const std::uint8_t* src = page_codes(codes_v, kb, page);
#pragma unroll
                for (int i = 0; i < Loads8; ++i) {
                    cp_async<16, Cache::cg>(slot + v_dst8[i], src + i * KeysPerStep8 * D);
                }
            } else {
                stage_raw.template operator()<true, D>(raw_slot(v_raw, kb), codes_v, kb, page);
            }
        };
        const int qrow0 = q0 + warp_row0 + gid;
        const int qrow1 = qrow0 + 8;
        const int qabs0 = (qrow0 < tokens) ? base_pos + qrow0 : -1;
        const int qabs1 = (qrow1 < tokens) ? base_pos + qrow1 : -1;
        const std::uint32_t* mask0 =
            Sparse && qrow0 < tokens
                ? block_mask.words + static_cast<std::int64_t>(qrow0) * block_mask.stride
                : nullptr;
        const std::uint32_t* mask1 =
            Sparse && qrow1 < tokens
                ? block_mask.words + static_cast<std::int64_t>(qrow1) * block_mask.stride
                : nullptr;

        // Block kb's softmax in kSoftStages stages, spread over the steps of the Q Kᵀ beside it:
        // scale and mask, the row maxima and the rescale factors, then each n-tile's exp2s and
        // their e4m3 packing. P is the k32 A operand, P * kGqaPrefillPv8Scale in e4m3: p8[0]/p8[1]
        // are rows gid/gid+8 over n-tiles 0-1 (keys 4l..4l+3 of the first 16,
        // gqa_prefill_pv8_column_key), p8[2]/p8[3] the same over n-tiles 2-3; a pair's first key is
        // the lower byte. The same arithmetic as the unpipelined kernel's, in the same order.
        constexpr int kSoftStages = 2 + QKNt;
        const auto soft = [&]<bool Full>(int stage, int kb, GqaPrefillPv8Scores<Geometry::HeadDim>& s,
                                         GqaPrefillPv8Softmax& st) {
            if (stage == 0) {
                // qk_scale0/1: Q's row scales times the softmax scale.
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    s[nt][0] *= qk_scale0;
                    s[nt][1] *= qk_scale0;
                    s[nt][2] *= qk_scale1;
                    s[nt][3] *= qk_scale1;
                }
                st.bm0 = -CUDART_INF_F;
                st.bm1 = -CUDART_INF_F;
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    if constexpr (!Full) {
                        // The column's key is gqa_prefill_pv8_column_key's (pairs stay pairs). A
                        // gathered column past the selection is -1 (both of a pair), and must not
                        // reach the mask, whose word -1 / 4 is 0.
                        const int col   = gqa_prefill_pv8_column_key(nt * 8 + 2 * lid);
                        const int key0  = Gather ? gathered_key(kb, col) : kb * Bc + col;
                        const int key1  = (Gather && key0 < 0) ? -1 : key0 + 1;
                        const bool live = !Gather || key0 >= 0;
                        s[nt][0] = (live && qrow0 < tokens && key0 <= block_mask.last_key(qabs0) &&
                                    gqa_within_window(qabs0, key0, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask0, key0))
                                       ? s[nt][0]
                                       : -CUDART_INF_F;
                        s[nt][1] = (live && qrow0 < tokens && key1 <= block_mask.last_key(qabs0) &&
                                    gqa_within_window(qabs0, key1, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask0, key1))
                                       ? s[nt][1]
                                       : -CUDART_INF_F;
                        s[nt][2] = (live && qrow1 < tokens && key0 <= block_mask.last_key(qabs1) &&
                                    gqa_within_window(qabs1, key0, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask1, key0))
                                       ? s[nt][2]
                                       : -CUDART_INF_F;
                        s[nt][3] = (live && qrow1 < tokens && key1 <= block_mask.last_key(qabs1) &&
                                    gqa_within_window(qabs1, key1, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask1, key1))
                                       ? s[nt][3]
                                       : -CUDART_INF_F;
                    }
                    st.bm0 = fmaxf(st.bm0, fmaxf(s[nt][0], s[nt][1]));
                    st.bm1 = fmaxf(st.bm1, fmaxf(s[nt][2], s[nt][3]));
                }
            } else if (stage == 1) {
                // Online softmax against the running maximum (see the unpipelined kernel below).
                const float nm0 = fmaxf(m0, warp_max<4>(st.bm0, FullMask));
                const float nm1 = fmaxf(m1, warp_max<4>(st.bm1, FullMask));
                st.base0  = (nm0 == -CUDART_INF_F) ? 0.0f : nm0 * Log2E;
                st.base1  = (nm1 == -CUDART_INF_F) ? 0.0f : nm1 * Log2E;
                st.alpha0 = (m0 == nm0) ? 1.0f : exp2_approx(fmaf(m0, Log2E, -st.base0));
                st.alpha1 = (m1 == nm1) ? 1.0f : exp2_approx(fmaf(m1, Log2E, -st.base1));
                m0        = nm0;
                m1        = nm1;
                st.bl0 = st.bl1 = 0.0f;
                st.p8[0] = st.p8[1] = st.p8[2] = st.p8[3] = 0U;
            } else {
                const int nt    = stage - 2;
                const float p00 = exp2_approx(fmaf(s[nt][0], Log2E, -st.base0));
                const float p01 = exp2_approx(fmaf(s[nt][1], Log2E, -st.base0));
                const float p10 = exp2_approx(fmaf(s[nt][2], Log2E, -st.base1));
                const float p11 = exp2_approx(fmaf(s[nt][3], Log2E, -st.base1));
                st.bl0 += p00 + p01;
                st.bl1 += p10 + p11;
                constexpr float S = kGqaPrefillPv8Scale;
                const unsigned c0 = __nv_cvt_float2_to_fp8x2(make_float2(p00 * S, p01 * S),
                                                             __NV_SATFINITE, __NV_E4M3);
                const unsigned c1 = __nv_cvt_float2_to_fp8x2(make_float2(p10 * S, p11 * S),
                                                             __NV_SATFINITE, __NV_E4M3);
                const int reg   = (nt >> 1) * 2;
                const int shift = (nt & 1) * 16;
                st.p8[reg] |= (c0 & 0xffffU) << shift;
                st.p8[reg + 1] |= (c1 & 0xffffU) << shift;
                if (nt == QKNt - 1) {
                    l0 = fmaf(l0, st.alpha0, st.bl0);
                    l1 = fmaf(l1, st.alpha1, st.bl1);
                }
            }
        };
        // S = Q K(kb)ᵀ for this warp's 16 rows from K's slot, ldmatrix a step ahead of the MMAs.
        // Interleave: block soft_kb's softmax stages (of soft_s, into st) go between the steps,
        // stage i once step i * Ks8 / kSoftStages's MMAs are issued.
        const auto qk8 = [&]<bool Interleave, bool Full>(int kb, GqaPrefillPv8Scores<Geometry::HeadDim>& s, int soft_kb,
                                                         GqaPrefillPv8Scores<Geometry::HeadDim>& soft_s,
                                                         GqaPrefillPv8Softmax& st) {
            const unsigned k_slot_base =
                k_lane_base + static_cast<unsigned>(((kb - n_block_min) & (Slots - 1)) * Bc * D);
            unsigned af[2][4];
            unsigned bf[2][QKNt][2];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f; }
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                        gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                            gqa_prefill_swz_addr(k_slot_base + static_cast<unsigned>(nt2) * QkEightRows,
                                                 0u, k_as, k_r));
            }
#pragma unroll
            for (int k = 0; k < Ks8; ++k) {
                const int cur = k & 1;
                const int nxt = cur ^ 1;
                if (k + 1 < Ks8) {
                    const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                    ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
#pragma unroll
                    for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                        ldmatrix_x4(bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0],
                                    bf[nxt][nt2 + 1][1],
                                    gqa_prefill_swz_addr(
                                        k_slot_base + static_cast<unsigned>(nt2) * QkEightRows, ck,
                                        k_as, k_r));
                    }
                }
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    mma_fp8_e4m3(s[nt][0], s[nt][1], s[nt][2], s[nt][3], af[cur][0], af[cur][1],
                                 af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
                }
                if constexpr (Interleave) {
#pragma unroll
                    for (int i = 0; i < kSoftStages; ++i) {
                        if (i * Ks8 / kSoftStages == k) {
                            soft.template operator()<Full>(i, soft_kb, soft_s, st);
                        }
                    }
                }
            }
        };

        // O += P V: lane l's ldmatrix row is key l of the slot's V codes; a 16-column step of every
        // row is its 16-byte chunk, swizzled by gqa_prefill_swz8.
        const auto pv8 = [&](int kb, const unsigned (&p8)[4]) {
            const unsigned v_row = smem_addr(raw_slot(v_raw, kb)) + static_cast<unsigned>(lane * D);
            const unsigned v_xor = static_cast<unsigned>(lane & 7);
#pragma unroll
            for (int n2 = 0; n2 < PVNt; n2 += 2) {
                unsigned b[4];
                gqa_ldmatrix_x2_trans_b8(b[0], b[1], b[2], b[3],
                                         v_row + ((static_cast<unsigned>(n2 >> 1) ^ v_xor) << 4));
                mma_fp8_e4m3(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p8[0], p8[1], p8[2],
                             p8[3], b[0], b[2]);
                mma_fp8_e4m3(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p8[0],
                             p8[1], p8[2], p8[3], b[1], b[3]);
            }
        };
        // Block kb: block kb + 1's Q Kᵀ into `next` (Next) with block kb's softmax between its
        // steps, the rescale, then block kb's P V. Full: no key of the block needs a mask.
        const auto step = [&]<bool Next, bool Full>(int kb, GqaPrefillPv8Scores<Geometry::HeadDim>& cur,
                                                    GqaPrefillPv8Scores<Geometry::HeadDim>& next) {
            GqaPrefillPv8Softmax st;
            if constexpr (Next) {
                qk8.template operator()<true, Full>(kb + 1, next, kb, cur, st);
            } else {
#pragma unroll
                for (int i = 0; i < kSoftStages; ++i) { soft.template operator()<Full>(i, kb, cur, st); }
            }
            // The maximum settles early in a long scan, so most blocks skip the rescale; the vote
            // keeps the branch warp-uniform.
            if (__any_sync(FullMask, st.alpha0 != 1.0f || st.alpha1 != 1.0f)) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    acc[n][0] *= st.alpha0;
                    acc[n][1] *= st.alpha0;
                    acc[n][2] *= st.alpha1;
                    acc[n][3] *= st.alpha1;
                }
            }
            pv8(kb, st.p8);
        };

        // Prologue. A warp quantizes and reads only its own 16 rows of Q, so its own barrier
        // publishes them; the first block's codes need the CTA's.
        stage_k8(n_block_min, physical_page);
        stage_v8(n_block_min, physical_page);
        sinfer::ops::cp_commit();
        if (n_block_min + 1 < n_block_max) { stage_k8(n_block_min + 1, page_of(n_block_min + 1)); }
        sinfer::ops::cp_commit();
        gqa_prefill_quantize_q_fp8<D>(reinterpret_cast<std::uint8_t*>(q_s), q_scale_s,
                                      q + gqa_prefill_q_index<Geometry>(q_head, 0, q0, q_heads),
                                      D * q_heads, tokens - q0, warp_row0, lane);
        __syncwarp();
        qk_scale0 = q_scale_s[warp_row0 + gid] * scale;
        qk_scale1 = q_scale_s[warp_row0 + gid + 8] * scale;
        sinfer::ops::cp_wait<1>();
        __syncthreads();
        Scores score;
        GqaPrefillPv8Softmax unused;
        qk8.template operator()<false, true>(n_block_min, score, n_block_min, score, unused);

        for (int kb = n_block_min; kb < n_block_max; ++kb) {
            const bool has_next = kb + 1 < n_block_max;
            // Read ahead of the wait, so the table loads hide behind it.
            const int page1 = has_next ? page_of(kb + 1) : physical_page;
            const int page2 = kb + 2 < n_block_max ? page_of(kb + 2) : physical_page;
            sinfer::ops::cp_wait<0>();
            __syncthreads();
            if (has_next) { stage_v8(kb + 1, page1); }
            if (kb + 2 < n_block_max) { stage_k8(kb + 2, page2); }
            sinfer::ops::cp_commit();
            // A sparse chunk never has a "full" tile: every key must pass its query's selection.
            // Under a window a fully causal tile can still hold keys older than the window.
            const int k0    = kb * Bc;
            const bool full = !Sparse && (q0 + Br <= tokens) && ((k0 + Bc - 1) <= (base_pos + q0)) &&
                              gqa_within_window(max_query_abs, k0, metadata.window) &&
                              block_mask.image_end == 0;
            Scores next;
            if (has_next) {
                if (full) {
                    step.template operator()<true, true>(kb, score, next);
                } else {
                    step.template operator()<true, false>(kb, score, next);
                }
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { score[nt][i] = next[nt][i]; }
                }
            } else if (full) {
                step.template operator()<false, true>(kb, score, next);
            } else {
                step.template operator()<false, false>(kb, score, next);
            }
        }
    } else {
        // Prologue: commit Q, then kick off the first key block the loop will read (K, or the codes
        // of K and V and of the next block's K, widening the first K). The e4m3 path lands the first
        // block's codes and quantizes Q behind them.
        sinfer::ops::cp_commit();
        if constexpr (kQk8) {
            stage_qk8(n_block_min, physical_page);
            sinfer::ops::cp_commit();
            // A warp quantizes and reads only its own 16 rows, so its own barrier publishes them.
            gqa_prefill_quantize_q_fp8<D>(reinterpret_cast<std::uint8_t*>(q_s), q_scale_s,
                                          q + gqa_prefill_q_index<Geometry>(q_head, 0, q0, q_heads),
                                          D * q_heads, tokens - q0, warp_row0, lane);
            __syncwarp();
            qk_scale0 = q_scale_s[warp_row0 + gid] * scale;
            qk_scale1 = q_scale_s[warp_row0 + gid + 8] * scale;
        } else if constexpr (kRaw) {
            land_raw(raw_slot(k_raw, n_block_min), codes_k, n_block_min, physical_page);
            land_raw(raw_slot(v_raw, n_block_min), codes_v, n_block_min, physical_page);
            sinfer::ops::cp_commit();
            if (n_block_min + 1 < n_block_max) {
                land_raw(raw_slot(k_raw, n_block_min + 1), codes_k, n_block_min + 1,
                         page_of(n_block_min + 1));
            }
            sinfer::ops::cp_commit();
            sinfer::ops::cp_wait<1>(); // Q and the first block's codes
            __syncthreads();
            widen_raw(k_s, raw_slot(k_raw, n_block_min), 0, kGqaPrefillWidenChunks<D>);
        } else {
            stage_k(n_block_min, physical_page);
            sinfer::ops::cp_commit();
        }

        for (int kb = n_block_min; kb < n_block_max; ++kb) {
            const int k0 = kb * Bc;
            // Read ahead of the wait, so the table load hides behind it.
            const int page1 = (kb + 1 < n_block_max) ? page_of(kb + 1) : physical_page;
            const int page2 = (kRaw && kb + 2 < n_block_max) ? page_of(kb + 2) : physical_page;

            sinfer::ops::cp_wait<0>();
            __syncthreads();

            // The e4m3 Q Kᵀ path's next block waits for the barrier after QK, which frees its slot.
            if constexpr (kRaw) {
                if (kb + 1 < n_block_max) { land_raw(raw_slot(v_raw, kb + 1), codes_v, kb + 1, page1); }
                if (kb + 2 < n_block_max) { land_raw(raw_slot(k_raw, kb + 2), codes_k, kb + 2, page2); }
                sinfer::ops::cp_commit();
            } else if constexpr (!kQk8) {
                // Overlap V(kb) load against the QK MMA below.
                stage_v(kb, physical_page);
                sinfer::ops::cp_commit();
            }

            // S = Q Kᵀ for this warp's 16 rows over all Bc keys, in registers.
            // Software-pipelined like cute's gemm: issue the ldmatrix for contraction
            // step k+1 while the m16n8k16 MMAs for step k run, so the LSU (ldmatrix)
            // and tensor pipes overlap instead of stalling on each other.
            float score[QKNt][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            }
            // Swizzled ldmatrix addresses via precomputed per-lane bases + immediates.
            unsigned af[2][4];
            unsigned bf[2][QKNt][2];
            if constexpr (kQk8) {
                // The same pipeline over D / 32 steps of e4m3 codes, K straight from its raw slot;
                // V's codes are widened between the steps.
                constexpr int Ks8    = D / 32;
                constexpr int Chunks = VWidenChunks;
                const unsigned k_slot_base =
                    k_lane_base + static_cast<unsigned>(((kb - n_block_min) & (Slots - 1)) * Bc * D);
                ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                                gqa_prefill_swz_addr(
                                    k_slot_base + static_cast<unsigned>(nt2) * QkEightRows, 0u, k_as,
                                    k_r));
                }
#pragma unroll
                for (int k = 0; k < Ks8; ++k) {
                    const int cur = k & 1;
                    const int nxt = cur ^ 1;
                    if (k + 1 < Ks8) {
                        const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                        ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
#pragma unroll
                        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                            ldmatrix_x4(bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0],
                                        bf[nxt][nt2 + 1][1],
                                        gqa_prefill_swz_addr(
                                            k_slot_base + static_cast<unsigned>(nt2) * QkEightRows, ck,
                                            k_as, k_r));
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        mma_fp8_e4m3(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                     af[cur][0], af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0],
                                     bf[cur][nt][1]);
                    }
                    gqa_prefill_widen_fp8_slice<DOut>(v_s, v_raw, tid, k * Chunks / Ks8,
                                                      (k + 1) * Chunks / Ks8);
                }
            } else {
                ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                                gqa_prefill_swz_addr(
                                    k_lane_base + static_cast<unsigned>(nt2) * EightRows, 0u, k_as,
                                    k_r));
                }
#pragma unroll
                for (int k = 0; k < QKKs; ++k) {
                    const int cur = k & 1;
                    const int nxt = cur ^ 1;
                    if (k + 1 < QKKs) {
                        const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                        ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
#pragma unroll
                        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                            ldmatrix_x4(
                                bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                                gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2) * EightRows,
                                                     ck, k_as, k_r));
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                                 af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
                    }
                    if constexpr (kRaw) {
                        constexpr int Chunks = kGqaPrefillWidenChunks<D>;
                        widen_raw(v_s, raw_slot(v_raw, kb), k * Chunks / QKKs, (k + 1) * Chunks / QKKs);
                    }
                }
            }

            // qk_scale0/1 are the softmax scale itself unless Q was quantized.
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] *= qk_scale0;
                score[nt][1] *= qk_scale0;
                score[nt][2] *= qk_scale1;
                score[nt][3] *= qk_scale1;
            }

            const int row0             = warp_row0 + gid;
            const int row1             = warp_row0 + gid + 8;
            const int qrow0            = q0 + row0;
            const int qrow1            = q0 + row1;
            const int qabs0            = (qrow0 < tokens) ? base_pos + qrow0 : -1;
            const int qabs1            = (qrow1 < tokens) ? base_pos + qrow1 : -1;
            // A sparse chunk never has a "full" tile: every key must pass its query's selection.
            //
            // "Every key in this tile is causally visible" is not "every key in this tile
            // needs no mask". Under a sliding window a fully-causal tile is precisely an
            // OLD-key tile -- the ones furthest below the diagonal are the first to fall
            // out of the window -- so the tile is only mask-free when its oldest key is
            // still within the window of its newest query.
            const bool full_score_tile = !Sparse && (q0 + Br <= tokens) &&
                                         ((k0 + Bc - 1) <= (base_pos + q0)) &&
                                         gqa_within_window(max_query_abs, k0, metadata.window) && block_mask.image_end == 0;
            const std::uint32_t* mask0 =
                Sparse && qrow0 < tokens
                    ? block_mask.words + static_cast<std::int64_t>(qrow0) * block_mask.stride
                    : nullptr;
            const std::uint32_t* mask1 =
                Sparse && qrow1 < tokens
                    ? block_mask.words + static_cast<std::int64_t>(qrow1) * block_mask.stride
                    : nullptr;

            // Block row-max on scaled scores.
            float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
            if (full_score_tile) {
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                    bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    // A gathered column past the selection is -1 (both of a pair: a block holds
                    // whole even pairs), and must not reach the mask, whose word -1 / 4 is 0.
                    const int col  = nt * 8 + 2 * lid;
                    const int key0 = Gather ? gathered_key(kb, col) : k0 + col;
                    const int key1 = (Gather && key0 < 0) ? -1 : key0 + 1;
                    const bool live = !Gather || key0 >= 0;
                    score[nt][0] = (live && qrow0 < tokens && key0 <= block_mask.last_key(qabs0) && gqa_within_window(qabs0, key0, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask0, key0))
                                       ? score[nt][0]
                                       : -CUDART_INF_F;
                    score[nt][1] = (live && qrow0 < tokens && key1 <= block_mask.last_key(qabs0) && gqa_within_window(qabs0, key1, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask0, key1))
                                       ? score[nt][1]
                                       : -CUDART_INF_F;
                    score[nt][2] = (live && qrow1 < tokens && key0 <= block_mask.last_key(qabs1) && gqa_within_window(qabs1, key0, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask1, key0))
                                       ? score[nt][2]
                                       : -CUDART_INF_F;
                    score[nt][3] = (live && qrow1 < tokens && key1 <= block_mask.last_key(qabs1) && gqa_within_window(qabs1, key1, metadata.window) &&
                                    gqa_block_visible<Sparse, SparseBlock>(mask1, key1))
                                       ? score[nt][3]
                                       : -CUDART_INF_F;
                    bm0            = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                    bm1            = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                }
            }
            bm0 = warp_max<4>(bm0, FullMask);
            bm1 = warp_max<4>(bm1, FullMask);

            // Online softmax against the running maximum, as FlashAttention-2 does: P = exp2(S - m)
            // feeds the tensor cores straight into the output accumulator, which is rescaled only
            // when some row's maximum moved. Bits differ from the split-KV kernels', which round P
            // against each tile's own maximum; --batch-invariant keeps prompts on those.
            const float nm0 = fmaxf(m0, bm0);
            const float nm1 = fmaxf(m1, bm1);
            // A row with no visible key yet keeps an infinite maximum and contributes nothing; its
            // exponent base is taken as zero so -inf - -inf never makes a NaN.
            const float base0  = (nm0 == -CUDART_INF_F) ? 0.0f : nm0 * Log2E;
            const float base1  = (nm1 == -CUDART_INF_F) ? 0.0f : nm1 * Log2E;
            const float alpha0 = (m0 == nm0) ? 1.0f : exp2_approx(fmaf(m0, Log2E, -base0));
            const float alpha1 = (m1 == nm1) ? 1.0f : exp2_approx(fmaf(m1, Log2E, -base1));
            m0 = nm0;
            m1 = nm1;

            // P, repacked into the PV A-fragment layout, and this thread's share of each row sum;
            // the quad's shares are added once, after the last block. A masked score is -inf, whose
            // exp2 is zero.
            float bl0 = 0.0f, bl1 = 0.0f;
            unsigned p_frag[PVKs][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = exp2_approx(fmaf(score[nt][0], Log2E, -base0));
                const float p01 = exp2_approx(fmaf(score[nt][1], Log2E, -base0));
                const float p10 = exp2_approx(fmaf(score[nt][2], Log2E, -base1));
                const float p11 = exp2_approx(fmaf(score[nt][3], Log2E, -base1));
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                const int pk = nt >> 1;
                if ((nt & 1) == 0) {
                    p_frag[pk][0] = pack_bf16x2(p00, p01);
                    p_frag[pk][1] = pack_bf16x2(p10, p11);
                } else {
                    p_frag[pk][2] = pack_bf16x2(p00, p01);
                    p_frag[pk][3] = pack_bf16x2(p10, p11);
                }
            }
            l0 = fmaf(l0, alpha0, bl0);
            l1 = fmaf(l1, alpha1, bl1);

            if constexpr (kQk8) {
                __syncthreads(); // v_s holds V(kb); every warp is done with this block's codes
                if (kb + 1 < n_block_max) { stage_qk8(kb + 1, page1); }
                sinfer::ops::cp_commit();
            } else if constexpr (kRaw) {
                __syncthreads(); // v_s holds V(kb); every warp is done reading k_s
            } else {
                sinfer::ops::cp_wait<0>(); // V(kb) landed; QK done reading k_s
                __syncthreads();

                // Prefetch K(kb+1) into the (now-free) K buffer, overlapping the PV MMA.
                if (kb + 1 < n_block_max) {
                    physical_page = page1;
                    stage_k(kb + 1, physical_page);
                    sinfer::ops::cp_commit();
                }
            }

            // The maximum settles early in a long scan, so most blocks skip the rescale; the vote
            // keeps the branch warp-uniform.
            if (__any_sync(FullMask, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    acc[n][0] *= alpha0;
                    acc[n][1] *= alpha0;
                    acc[n][2] *= alpha1;
                    acc[n][3] *= alpha1;
                }
            }

            // O += P V.
#pragma unroll
            for (int n2 = 0; n2 < PVNt; n2 += 2) {
#pragma unroll
                for (int k = 0; k < PVKs; ++k) {
                    unsigned vf[4];
                    const unsigned col = static_cast<unsigned>(n2 << 4);
                    ldmatrix_x4_t(vf[0], vf[1], vf[2], vf[3],
                        gqa_prefill_swz_addr(v_lane_base + static_cast<unsigned>(k) * VSixteenRows,
                                             col, v_as, v_r));
                    mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0],
                             p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[0], vf[1]);
                    mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                             p_frag[k][0], p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[2], vf[3]);
                }
                if constexpr (kRaw) {
                    constexpr int Groups = PVNt / 2;
                    constexpr int Chunks = kGqaPrefillWidenChunks<D>;
                    const int g          = n2 >> 1;
                    if (kb + 1 < n_block_max) {
                        widen_raw(k_s, raw_slot(k_raw, kb + 1), g * Chunks / Groups,
                                  (g + 1) * Chunks / Groups);
                    }
                }
            }
        }
    }

    l0 = warp_sum<4>(l0, FullMask);
    l1 = warp_sum<4>(l1, FullMask);
    if constexpr (kPv8) {
        // P met V scaled by kGqaPrefillPv8Scale; l was summed from the unscaled probabilities.
        l0 *= kGqaPrefillPv8Scale;
        l1 *= kGqaPrefillPv8Scale;
    }
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0    = d_out0 + n * 8 + 2 * lid;
        const int qrow0 = q0 + warp_row0 + gid;
        const int qrow1 = q0 + warp_row0 + gid + 8;
        if (qrow0 < tokens) {
            *reinterpret_cast<unsigned*>(&out[gqa_prefill_q_index<Geometry>(q_head, d0, qrow0, q_heads)]) =
                pack_bf16x2(l0 > 0.0f ? acc[n][0] / l0 : 0.0f, l0 > 0.0f ? acc[n][1] / l0 : 0.0f);
        }
        if (qrow1 < tokens) {
            *reinterpret_cast<unsigned*>(&out[gqa_prefill_q_index<Geometry>(q_head, d0, qrow1, q_heads)]) =
                pack_bf16x2(l1 > 0.0f ? acc[n][2] / l1 : 0.0f, l1 > 0.0f ? acc[n][3] / l1 : 0.0f);
        }
    }
    gqa_prefill_zero_output_rows<Geometry, DOut>(out, q_head, tokens, min(q0 + Br, width), tid,
                                                 Threads, q_heads, d_out0);
}

} // namespace sinfer::ops
