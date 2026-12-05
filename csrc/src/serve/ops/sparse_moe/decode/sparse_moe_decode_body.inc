constexpr int kDecodeScratch = std::max(kPaths, (kRouterRows + kIntermediate - 1) / kIntermediate) * kIntermediate;

// Sparse-MoE decode kernels, instantiated per geometry by sparse_moe_decode_kernels.cu; the
// including namespace defines kHidden, kExperts, kRouterRows, kTopK, and kIntermediate.

namespace {

constexpr int kD1Warps          = 8;
constexpr int kAdaptiveD3Blocks = 5 * kIntermediate;
constexpr int kAdaptiveD4Blocks = 5 * (kHidden / 4);

__device__ __forceinline__ float dot_bf16_eight(const __nv_bfloat16* a, const __nv_bfloat16* b) {
    const uint4 av  = load_vec<uint4>(a);
    const uint4 bv  = load_vec<uint4>(b);
    const float2 a0 = bf16x2_bits_to_float2(av.x);
    const float2 a1 = bf16x2_bits_to_float2(av.y);
    const float2 a2 = bf16x2_bits_to_float2(av.z);
    const float2 a3 = bf16x2_bits_to_float2(av.w);
    const float2 b0 = bf16x2_bits_to_float2(bv.x);
    const float2 b1 = bf16x2_bits_to_float2(bv.y);
    const float2 b2 = bf16x2_bits_to_float2(bv.z);
    const float2 b3 = bf16x2_bits_to_float2(bv.w);
    float sum       = 0.0f;
    sum             = fmaf(a0.x, b0.x, sum);
    sum             = fmaf(a0.y, b0.y, sum);
    sum             = fmaf(a1.x, b1.x, sum);
    sum             = fmaf(a1.y, b1.y, sum);
    sum             = fmaf(a2.x, b2.x, sum);
    sum             = fmaf(a2.y, b2.y, sum);
    sum             = fmaf(a3.x, b3.x, sum);
    sum             = fmaf(a3.y, b3.y, sum);
    return sum;
}

__device__ __forceinline__ float router_row_dot(const __nv_bfloat16* x, const __nv_bfloat16* row) {
    constexpr int kSlice = kHidden / kD1Warps;
    static_assert(kHidden % kD1Warps == 0 && kSlice % 8 == 0);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float sum      = 0.0f;
    // Each lane walks its slice eight values at a time; a slice that is not a multiple of
    // 256 leaves its tail to the low lanes.
    for (int k = warp * kSlice + lane * 8; k < (warp + 1) * kSlice; k += 32 * 8) {
        sum += dot_bf16_eight(row + k, x + k);
    }
    return warp_reduce_sum(sum);
}

// Expert indices are selected on the device. Low-rank intermediates therefore
// follow routed paths, while each bank remains indexed by its checkpoint expert.
// `act_stride`: floats between two tokens' activations (kDecodeScratch in a decode round's scratch,
// kPaths * kIntermediate in a small-T round's).
__global__ void moe_lora_low_kernel(const __nv_bfloat16* x, const float* act, const int* ids,
                                     const LoraBank* banks, const int* slot, float* low, bool down, int slot_stride,
                                     int act_stride) {
    const int token = blockIdx.z;
    if (x) { x += token * kHidden; }
    if (act) { act += static_cast<std::int64_t>(token) * act_stride; }
    ids += token * kTopK;
    slot += token * slot_stride;
    low += token * 2 * kPaths * kMoeLoraMaxRank;
    const int r = blockIdx.x;
    const int path = down ? blockIdx.y : blockIdx.y / 2;
    const int part = down ? 2 : blockIdx.y % 2;
    const int expert = path < kTopK ? ids[path] : kExperts;
    const LoraBank bank = banks[2 + 3 * expert + part];
    if (r >= bank.rank) { return; }
    float sum = 0;
    if (*slot >= 0 && bank.a) {
        const auto* a = static_cast<const __nv_bfloat16*>(bank.a) + *slot * bank.a_stride + r * bank.k;
        for (int k = threadIdx.x; k < bank.k; k += 32) {
            const float value = down ? act[path * kIntermediate + k] : __bfloat162float(x[k]);
            sum = fmaf(__bfloat162float(a[k]), value, sum);
        }
    }
    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) { low[blockIdx.y * kMoeLoraMaxRank + r] = sum; }
}

// The rank rows `moe_lora_low_kernel` launches over (SparseMoeDecodeWorkspace::lora_rank),
// held to the low vector's stride.
inline unsigned moe_lora_rank_rows(const SparseMoeDecodeWorkspace& workspace) {
    return static_cast<unsigned>(std::clamp(workspace.lora_rank, 1, kMoeLoraMaxRank));
}

__device__ float moe_lora_expand(const LoraBank* banks, int index, const int* slot,
                                  int row, const float* low) {
    if (!banks || !slot || *slot < 0) { return 0; }
    const LoraBank bank = banks[index];
    if (!bank.b) { return 0; }
    const auto* b = static_cast<const __nv_bfloat16*>(bank.b) + *slot * bank.b_stride + row * bank.rank;
    float sum = 0;
    for (int r = 0; r < bank.rank; ++r) { sum = fmaf(__bfloat162float(b[r]), low[r], sum); }
    return sum;
}

__device__ float moe_lora_adjust(const LoraBank* banks, int index, const int* slot, int row, float value) {
    if (!banks || !slot || *slot < 0) { return value; }
    const auto bank = banks[index];
    const auto offset = static_cast<std::int64_t>(*slot) * bank.n + row;
    return value * (bank.gain ? 1.0F + bank.gain[offset] : 1.0F) + (bank.bias ? bank.bias[offset] : 0.0F);
}

// moe_lora_adjust for the exact adapter paths of a mixture whose shared expert runs on the native
// route (see the D3 / D4 kernels): a plain LoRA bank's gain and bias are zero and the value comes
// back as it went in, bit for bit (multiplying by one and adding zero would turn a -0 into +0).
__device__ float moe_lora_adjust_exact(const LoraBank* banks, int index, const int* slot, int row, float value) {
    if (!banks || !slot || *slot < 0) { return value; }
    const auto bank = banks[index];
    const auto offset = static_cast<std::int64_t>(*slot) * bank.n + row;
    const float gain = bank.gain ? bank.gain[offset] : 0.0F;
    const float bias = bank.bias ? bank.bias[offset] : 0.0F;
    if (gain == 0.0F && bias == 0.0F) { return value; }
    return value * (1.0F + gain) + bias;
}

/// Whether the bank adjusts this row of a path affinely (moe_lora_adjust_exact does more than return).
__device__ bool moe_lora_affine(const LoraBank* banks, int index, const int* slot, int row) {
    if (!banks || !slot || *slot < 0) { return false; }
    const auto bank = banks[index];
    const auto offset = static_cast<std::int64_t>(*slot) * bank.n + row;
    return (bank.gain && bank.gain[offset] != 0.0F) || (bank.bias && bank.bias[offset] != 0.0F);
}

/// value + delta, where a zero delta leaves value's bits alone.
__device__ __forceinline__ float moe_lora_add(float value, float delta) {
    return delta != 0.0F ? value + delta : value;
}

__global__ void moe_lora_router_kernel(const __nv_bfloat16* x, const LoraBank* banks,
                                        const int* slot, float* scores, int slot_stride) {
    const int token = blockIdx.y;
    x += token * kHidden;
    slot += token * slot_stride;
    scores += token * kDecodeScratch;
    if (*slot < 0) { return; }
    const int row = blockIdx.x;
    const LoraBank bank = banks[row < kExperts ? 0 : 1];
    if (!bank.a) { return; }
    const auto* a = static_cast<const __nv_bfloat16*>(bank.a) + *slot * bank.a_stride;
    const auto* b = static_cast<const __nv_bfloat16*>(bank.b) + *slot * bank.b_stride +
                    (row < kExperts ? row : 0) * bank.rank;
    float delta = 0;
    for (int r = 0; r < bank.rank; ++r) {
        float dot = 0;
        for (int k = threadIdx.x; k < bank.k; k += 32) {
            dot = fmaf(__bfloat162float(a[r * bank.k + k]), __bfloat162float(x[k]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (threadIdx.x == 0) { delta = fmaf(__bfloat162float(b[r]), dot, delta); }
    }
    if (threadIdx.x == 0) { scores[row] = moe_lora_adjust(banks, row < kExperts ? 0 : 1, slot, row < kExperts ? row : 0, scores[row] + delta); }
}

// moe_lora_router_kernel for a wide adapter round, in two launches. That kernel computes a token's
// rank dots against its bank's A once per router row although they do not depend on the row --
// at a prefill slice of 1,024 tokens it took as long as the expert kernels. Here each token's dots
// are taken once (`low`, the round's lora_low before the experts' low-rank inputs overwrite it),
// in the same lanes and order, and each row's delta from them as that kernel's lane 0 takes it.
__global__ void moe_lora_router_low_kernel(const __nv_bfloat16* x, const LoraBank* banks,
                                           const int* slot, float* low, int slot_stride) {
    const int token = blockIdx.z;
    x += token * kHidden;
    slot += token * slot_stride;
    low += token * 2 * kPaths * kMoeLoraMaxRank;
    if (*slot < 0) { return; }
    const int r = blockIdx.x, which = blockIdx.y;   // bank 0: the router rows; 1: the shared gate
    const LoraBank bank = banks[which];
    if (!bank.a || r >= bank.rank) { return; }
    const auto* a = static_cast<const __nv_bfloat16*>(bank.a) + *slot * bank.a_stride;
    float dot = 0;
    for (int k = threadIdx.x; k < bank.k; k += 32) {
        dot = fmaf(__bfloat162float(a[r * bank.k + k]), __bfloat162float(x[k]), dot);
    }
    dot = warp_reduce_sum(dot);
    if (threadIdx.x == 0) { low[which * kMoeLoraMaxRank + r] = dot; }
}

__global__ void moe_lora_router_apply_kernel(const LoraBank* banks, const int* slot, const float* low,
                                             float* scores, int slot_stride) {
    const int row   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int token = blockIdx.y;
    if (row >= kRouterRows) { return; }
    slot += token * slot_stride;
    if (*slot < 0) { return; }
    const int which     = row < kExperts ? 0 : 1;
    const LoraBank bank = banks[which];
    if (!bank.a) { return; }
    const auto* b = static_cast<const __nv_bfloat16*>(bank.b) + *slot * bank.b_stride +
                    (row < kExperts ? row : 0) * bank.rank;
    low += token * 2 * kPaths * kMoeLoraMaxRank + which * kMoeLoraMaxRank;
    float delta = 0;
    for (int r = 0; r < bank.rank; ++r) { delta = fmaf(__bfloat162float(b[r]), low[r], delta); }
    scores += token * kDecodeScratch;
    scores[row] = moe_lora_adjust(banks, which, slot, row < kExperts ? row : 0, scores[row] + delta);
}

__global__ void sparse_moe_d1_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ router,
                                     float* __restrict__ scores) {
    x += blockIdx.y * kHidden;
    scores += blockIdx.y * kDecodeScratch;
    __shared__ float partial[kD1Warps];
    const int row   = static_cast<int>(blockIdx.x);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const float dot = router_row_dot(x, router + static_cast<std::int64_t>(row) * kHidden);
    if (lane == 0) { partial[warp] = dot; }
    __syncthreads();
    if (warp == 0) {
        float value = lane < kD1Warps ? partial[lane] : 0.0f;
        value       = warp_reduce_sum<kD1Warps>(value);
        if (lane == 0) { scores[row] = value; }
    }
}

__global__ void sparse_moe_d2_warp_kernel(const float* __restrict__ scores, int* __restrict__ ids,
                                          float* __restrict__ alpha,
                                          float* __restrict__ shared_scale,
                                          const float* __restrict__ router_bias,
                                          const float* __restrict__ per_expert_scale) {
    scores += blockIdx.y * kDecodeScratch;
    ids += blockIdx.y * kTopK;
    alpha += blockIdx.y * kTopK;
    shared_scale += blockIdx.y;
    __shared__ float selected_logits[kTopK];
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    sparse_moe_select_top_k_warp<kExperts, kTopK, kHasShared, kGating, kSharedGated,
                                 kPerExpertScaled>(
        scores, ids, alpha, shared_scale, selected_logits, router_bias, kRoutedScale,
        per_expert_scale);
}

/// An expert's gate/up block stores the gate rows first in every groupwise-int and W8 artifact.
/// The NVFP4 profile stores them second, because it is served by TensorRT-LLM's fused MoE runner
/// wherever the round is wide enough to prefer it, and that runner reads [up; gate]. The order is
/// a property of the codec's artifact, so it rides on the codec rather than on a runtime flag.
struct Q4Codec {
    static constexpr bool kGateRowsFirst = true;
    static constexpr int kGroupK         = 64;
    static constexpr bool kD3PackedWord8 = true;
    /// Row-split storage pads K to 128; see `kStoredGroups`.
    static constexpr int kStoredKAlignment = 128;
};

struct Q5Codec {
    static constexpr bool kGateRowsFirst = true;
    static constexpr int kGroupK       = 64;
    static constexpr bool kPackedWord8 = true;
    static constexpr int kStoredKAlignment = 128;

    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* high, const std::uint8_t* scales,
               std::int64_t group_index, int lane_in_group, float (&weights)[8]) {
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
            codes + group_index * Q5RowSplitStorage::kCodeBytesPerGroup + lane_in_group * 4);
        const std::uint8_t high_bits =
            high[group_index * Q5RowSplitStorage::kHighBytesPerGroup + lane_in_group];
        const auto scale_bits = *reinterpret_cast<const std::uint16_t*>(
            scales + group_index * Q5RowSplitStorage::kScaleBytesPerGroup);
        Q5SimtDecodeAtom::decode_eight(packed, high_bits, scale_bits, weights);
    }
};

struct Q6Codec {
    static constexpr bool kGateRowsFirst = true;
    static constexpr int kGroupK       = 64;
    static constexpr bool kPackedWord8 = true;
    static constexpr int kStoredKAlignment = 128;

    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* high, const std::uint8_t* scales,
               std::int64_t group_index, int lane_in_group, float (&weights)[8]) {
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
            codes + group_index * Q6RowSplitStorage::kCodeBytesPerGroup + lane_in_group * 4);
        const std::uint16_t high_bits = *reinterpret_cast<const std::uint16_t*>(
            high + group_index * Q6RowSplitStorage::kHighBytesPerGroup + lane_in_group * 2);
        const auto scale_bits = *reinterpret_cast<const std::uint16_t*>(
            scales + group_index * Q6RowSplitStorage::kScaleBytesPerGroup);
        Q6SimtDecodeAtom::decode_eight(packed, high_bits, scale_bits, weights);
    }
};

// NVFP4: e2m1 codes with an e4m3 scale every 16 values, in the same
// `BlockScaleK16M128x4` layout the dense NVFP4 path and the artifact use — one layout for the
// format across the engine rather than a routed-only variant (design/NVFP4_ROUTED_EXPERTS.md).
//
// Codes are row-major, two values per byte, so a group's eight-value lane slice is at
// `group_index * 8 + lane * 4` exactly as the other codecs index. Scales are swizzled: a tile
// covers 128 rows by 4 groups in 512 bytes, addressed as
//     (row/128 · tiles_per_row + group/4) · 512 + (row%128 %32) · 16 + (row%128 /32) · 4 + group%4
// which is why the codec needs the row width as a template parameter — the shared codec
// interface passes only the flattened `group_index`.
//
// The second level of the format, the per-expert `weight_global_scale`, is deliberately not
// applied here: a factor constant over an expert comes out of the dot product, so the kernels
// multiply the finished dot by `divisor[expert]` once instead of touching every weight.
template <int kGroupsPerRow>
struct Nvfp4CodecFor {
    static constexpr bool kGateRowsFirst        = false;
    static constexpr int kGroupK                = 16;
    /// `BlockScaleK16M128x4` stores K exactly; it does not pad to 128.
    static constexpr int kStoredKAlignment      = 1;
    static constexpr bool kPackedWord8          = true;
    // D3 has two specialised transaction shapes (Q4's four-group word and W8's one value per
    // lane); NVFP4 uses neither and takes the generic packed branch below.
    static constexpr bool kD3PackedWord8        = false;
    static constexpr bool kD3SingleValuePerLane = false;

    __device__ static __forceinline__ std::int64_t scale_offset(std::int64_t group_index) {
        constexpr int kTilesPerRow = kGroupsPerRow / 4;
        const int row              = static_cast<int>(group_index / kGroupsPerRow);
        const int group            = static_cast<int>(group_index - static_cast<std::int64_t>(row) * kGroupsPerRow);
        const int row_inner        = row & 127;
        return (static_cast<std::int64_t>(row >> 7) * kTilesPerRow + (group >> 2)) * 512 +
               static_cast<std::int64_t>(row_inner & 31) * 16 +
               static_cast<std::int64_t>(row_inner >> 5) * 4 + (group & 3);
    }

    __device__ static __forceinline__ float scale_of(const std::uint8_t* scales,
                                                     std::int64_t group_index) {
        return detail::decode_nvfp4_e4m3(scales[scale_offset(group_index)]);
    }

    // The wide path (WideRows below): sixteen code bytes are 32 values, two whole groups, and
    // the two groups' scales are adjacent bytes of a tile (`group % 4` runs fastest; the first
    // group is even), one 16-bit load.
    static constexpr int kWideValues = 32;

    __device__ static __forceinline__ uint4 wide_codes(const std::uint8_t* codes,
                                                       std::int64_t group_index, int /*part*/) {
        return load_vec<uint4>(codes + group_index * (kGroupK / 2));
    }

    __device__ static __forceinline__ std::uint32_t wide_scales(const std::uint8_t* scales,
                                                                std::int64_t group_index) {
        return *reinterpret_cast<const std::uint16_t*>(scales + scale_offset(group_index));
    }

    /// Accumulates values [8 piece, 8 piece + 8) of a wide load against `x`: the eight products,
    /// then their group's scale once. Split in two -- the piece's weights, then their products --
    /// so a caller with several inputs decodes a piece once for all of them (WideRowsTokens).
    __device__ static __forceinline__ void wide_weights(const uint4& codes, std::uint32_t scale_bits,
                                                        int piece, float (&weights)[8], float& scale) {
        const std::uint32_t word = piece == 0   ? codes.x
                                   : piece == 1 ? codes.y
                                   : piece == 2 ? codes.z
                                                : codes.w;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 decoded =
                detail::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(word >> (8 * pair)));
            weights[2 * pair]     = decoded.x;
            weights[2 * pair + 1] = decoded.y;
        }
        scale = detail::decode_nvfp4_e4m3(static_cast<std::uint8_t>(scale_bits >> (piece < 2 ? 0 : 8)));
    }

    __device__ static __forceinline__ void wide_apply(const float (&weights)[8], float scale,
                                                      const float (&x)[8], float& acc) {
        float part = 0.0f;
#pragma unroll
        for (int item = 0; item < 8; ++item) { part = fmaf(weights[item], x[item], part); }
        acc = fmaf(part, scale, acc);
    }

    __device__ static __forceinline__ void wide_piece(const uint4& codes, std::uint32_t scale_bits,
                                                      int piece, const float (&x)[8], float& acc) {
        float weights[8];
        float scale;
        wide_weights(codes, scale_bits, piece, weights, scale);
        wide_apply(weights, scale, x, acc);
    }

    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* /*high*/,
               const std::uint8_t* scales, std::int64_t group_index, int lane_in_group,
               float (&weights)[8]) {
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
            codes + group_index * (kGroupK / 2) + lane_in_group * 4);
        const float scale = scale_of(scales, group_index);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 decoded = detail::decode_nvfp4_e2m1x2(
                static_cast<std::uint8_t>((packed >> (8 * pair)) & 0xFFu));
            weights[2 * pair]     = decoded.x * scale;
            weights[2 * pair + 1] = decoded.y * scale;
        }
    }
};

/// W8 is the always-on expert's format in every artifact, so it runs in one warp of every D3
/// and D4 block beside the routed warps. It used to read one byte per lane per 32-value group:
/// 64 dependent DRAM round trips across a 2048-wide row where a Q4_K warp beside it makes 8,
/// and in D4 a loop that left half the warp idle. That warp was the long pole of both kernels
/// -- D4's barrier stall was the routed warps waiting for it. Eight consecutive values per
/// lane, as every other codec: one 8-byte load per lane per group, four lanes to a group,
/// eight groups per warp step.
struct W8Codec {
    static constexpr bool kGateRowsFirst        = true;
    static constexpr int kGroupK                = 32;
    static constexpr int kStoredKAlignment      = 128;
    static constexpr bool kD3SingleValuePerLane = false;
    static constexpr bool kD3PackedWord8        = false;
    static constexpr bool kPackedWord8          = true;

    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* /*high*/,
               const std::uint8_t* scales, std::int64_t group_index, int lane_in_group,
               float (&weights)[8]) {
        const uint2 packed = load_vec<uint2>(
            codes + group_index * W8RowSplitStorage::kCodeBytesPerGroup + lane_in_group * 8);
        const float scale = __half2float(
            __ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scales + group_index * 2)));
        const std::uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            // Arithmetic shift out of the word sign-extends the byte.
            const int code = static_cast<int>(words[item >> 2] << (24 - 8 * (item & 3))) >> 24;
            weights[item]  = w8_a16_weight(static_cast<std::int8_t>(code), scale);
        }
    }

    // The wide path (WideRows below): sixteen code bytes are half a group, under its one scale.
    static constexpr int kWideValues = 16;

    __device__ static __forceinline__ uint4 wide_codes(const std::uint8_t* codes,
                                                       std::int64_t group_index, int part) {
        return load_vec<uint4>(codes + group_index * W8RowSplitStorage::kCodeBytesPerGroup +
                               part * 16);
    }

    __device__ static __forceinline__ std::uint32_t wide_scales(const std::uint8_t* scales,
                                                                std::int64_t group_index) {
        return *reinterpret_cast<const std::uint16_t*>(scales + group_index * 2);
    }

    /// Accumulates values [8 piece, 8 piece + 8) of a wide load against `x`, each weight
    /// rounded as load_eight rounds it. Split in two as NVFP4's is; the scale is in the weights.
    __device__ static __forceinline__ void wide_weights(const uint4& codes, std::uint32_t scale_bits,
                                                        int piece, float (&weights)[8], float& scale) {
        scale = __half2float(__ushort_as_half(static_cast<std::uint16_t>(scale_bits)));
        const std::uint32_t words[2] = {piece == 0 ? codes.x : codes.z,
                                        piece == 0 ? codes.y : codes.w};
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            const int code = static_cast<int>(words[item >> 2] << (24 - 8 * (item & 3))) >> 24;
            weights[item]  = w8_a16_weight(static_cast<std::int8_t>(code), scale);
        }
    }

    __device__ static __forceinline__ void wide_apply(const float (&weights)[8], float /*scale*/,
                                                      const float (&x)[8], float& acc) {
#pragma unroll
        for (int item = 0; item < 8; ++item) { acc = fmaf(weights[item], x[item], acc); }
    }

    __device__ static __forceinline__ void wide_piece(const uint4& codes, std::uint32_t scale_bits,
                                                      int piece, const float (&x)[8], float& acc) {
        float weights[8];
        float scale;
        wide_weights(codes, scale_bits, piece, weights, scale);
        wide_apply(weights, scale, x, acc);
    }
};

/// Block-FP8 routed experts, as Qwen's FP8 export stores them and Hopper's grouped GEMM reads
/// them (`fp8_moe_sm90`): E4M3 codes row-major [rows, K] and one FP32 scale per 128 x 128 cell,
/// [rows / 128, K / 128]. A group is one cell's span of a row, 128 values over sixteen lanes.
/// The wide rounds stay on the grouped GEMM; this is what a decode or small-T round reads, so a
/// narrow round pays four launches instead of the prefill family's chain.
template <int kGroupsPerRow>
struct Fp8BlockCodecFor {
    static constexpr bool kGateRowsFirst        = true;
    static constexpr int kGroupK                = 128;
    static constexpr int kStoredKAlignment      = 128;
    static constexpr bool kD3SingleValuePerLane = false;
    static constexpr bool kD3PackedWord8        = false;
    static constexpr bool kPackedWord8          = true;

    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* /*high*/,
               const std::uint8_t* scales, std::int64_t group_index, int lane_in_group,
               float (&weights)[8]) {
        const uint2 packed = load_vec<uint2>(codes + group_index * kGroupK + lane_in_group * 8);
        const std::int64_t row   = group_index / kGroupsPerRow;
        const std::int64_t group = group_index - row * kGroupsPerRow;
        const float scale =
            reinterpret_cast<const float*>(scales)[(row >> 7) * kGroupsPerRow + group];
        const std::uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            __nv_fp8x2_e4m3 two;
            two.__x              = static_cast<__nv_fp8x2_storage_t>(words[pair >> 1] >> (16 * (pair & 1)));
            const float2 decoded = static_cast<float2>(two);
            weights[2 * pair]     = decoded.x * scale;
            weights[2 * pair + 1] = decoded.y * scale;
        }
    }
};

/// Block-FP8 needs both reduction axes in whole 128-wide cells; a mixture without them never
/// reaches these kernels (the wrapper refuses its weights), so it compiles none.
inline constexpr bool kFp8BlockGeometry = kHidden % 128 == 0 && kIntermediate % 128 == 0;
using Fp8GateUpCodec = Fp8BlockCodecFor<kHidden / 128>;
using Fp8DownCodec   = Fp8BlockCodecFor<kIntermediate / 128>;

/// How wide a stored row is, against how wide the math reads.
///
/// `row-split-k128-v1` pads K up to 128 and stores `padded / group` groups per row
/// (`row_split_geometry` in `artifact/storage_layouts.cpp`), so a row's stride is the *padded*
/// width while the dot product still reads only the real one. Every mixture registered before
/// Gemma 4 had feed-forward widths that were multiples of 128 -- 512, 640, 768, 2048 -- so the
/// two coincided and nothing here distinguished them. Gemma 4's routed experts are 704 wide,
/// which is 5.5 x 128: the artifact holds 24 groups per row where the width is 22, and a stride
/// of 22 reads every row after the first from the middle of its predecessor.
///
/// The GGML superblock and NVFP4 layouts store K exactly, so their alignment is one. The
/// constant rides on the codec because the layout does.
template <class Codec, int K>
inline constexpr int kStoredGroups =
    ((K + Codec::kStoredKAlignment - 1) / Codec::kStoredKAlignment) * Codec::kStoredKAlignment /
    Codec::kGroupK;

/// The wide decode path: every lane loads its rows' codes sixteen bytes at a time, and a warp
/// issues all of its loads for a dot product before it uses any.
///
/// The packed paths below load four or eight bytes a lane and keep one warp step in flight, so
/// a warp makes a DRAM round trip per step -- eight of them across a 2048-wide NVFP4 or W8
/// row. On a DGX Spark this took surogate/Surogate3.7-35B-A3B-NVFP4's one-user decode from
/// 72.3 to 73.7 tok/s, and the W8 profile's one-token round from 150.5 to 148.5 us. Going
/// further did not pay there (08b24ce, reverted): a D3 kernel that issued every warp's loads
/// before staging the input held three blocks per SM instead of five and lost more than it
/// gained, and D4 loads issued before its programmatic wait slowed the round. A codec offers
/// this path with kWideValues (the values sixteen of its code bytes hold, whole groups or a
/// whole share of one), wide_codes, wide_scales and wide_piece.
template <class Codec>
concept WideCodec = requires { Codec::kWideValues; };

/// `Rows` rows of K values: kLoads sixteen-byte loads a lane. A row of 32 or more loads takes
/// whole warp steps; a shorter one takes a share of the lanes and a step covers several rows.
/// The rows are evenly spaced, row r at `first + r * stride`, which is what every caller reads:
/// a gate row and its up row, or consecutive down rows.
template <class Codec, int K, int Rows>
struct WideRows {
    static constexpr int kChunks = K / Codec::kWideValues;
    static constexpr int kLoads  = Rows * kChunks / 32;
    static constexpr int kPieces = Codec::kWideValues / 8;
    /// Loads i and i + kSteps read the same chunk of different rows, so they share the input.
    static constexpr int kSteps = kChunks >= 32 ? kChunks / 32 : 1;

    /// Which row and which of its sixteen-byte chunks a lane's `load`-th load reads.
    __device__ static __forceinline__ void slot(int lane, int load, int& row, int& chunk) {
        if constexpr (kChunks >= 32) {
            row   = load / kSteps;
            chunk = load % kSteps * 32 + lane;
        } else {
            row   = load * (32 / kChunks) + lane / kChunks;
            chunk = lane % kChunks;
        }
    }

    /// Issues every load of the lane's share of the rows into the first kLoads entries.
    template <int N>
    __device__ static __forceinline__ void load(const std::uint8_t* codes, const std::uint8_t* scales,
                                                int first, int stride, uint4 (&packed)[N],
                                                std::uint32_t (&scale_bits)[N]) {
        static_assert(N >= kLoads);
        constexpr int kGroups = kStoredGroups<Codec, K>;
        const int lane        = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            int row, chunk;
            slot(lane, i, row, chunk);
            const int part = chunk * Codec::kWideValues % Codec::kGroupK / Codec::kWideValues;
            const std::int64_t group = static_cast<std::int64_t>(first + row * stride) * kGroups +
                                       chunk * Codec::kWideValues / Codec::kGroupK;
            packed[i]     = Codec::wide_codes(codes, group, part);
            scale_bits[i] = Codec::wide_scales(scales, group);
        }
    }

    /// Finishes the dot products against `x(k, values)`, which fills the eight values from k,
    /// and leaves each row's sum in lane 0's `result`. The input is read once per chunk and
    /// piece and feeds every load of that chunk. Each load sums into its own accumulator, which
    /// joins its row's sum at the end; the order is fixed, so the sums are deterministic.
    template <int N, class X>
    __device__ static __forceinline__ void dot(const uint4 (&packed)[N],
                                               const std::uint32_t (&scale_bits)[N], X&& x,
                                               float (&result)[Rows]) {
        static_assert(N >= kLoads);
        const int lane = static_cast<int>(threadIdx.x) & 31;
        float acc[kLoads];
#pragma unroll
        for (int i = 0; i < kLoads; ++i) { acc[i] = 0.0f; }
#pragma unroll
        for (int step = 0; step < kSteps; ++step) {
            int row, chunk;
            slot(lane, step, row, chunk);
#pragma unroll
            for (int piece = 0; piece < kPieces; ++piece) {
                float values[8];
                x(chunk * Codec::kWideValues + piece * 8, values);
#pragma unroll
                for (int i = step; i < kLoads; i += kSteps) {
                    Codec::wide_piece(packed[i], scale_bits[i], piece, values, acc[i]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                int row, chunk;
                slot(lane, i, row, chunk);
                if (row == r) { sum += acc[i]; }
            }
            result[r] = warp_reduce_sum(sum);
        }
    }
};

/// Whether `Rows` rows of K take the wide path: a codec that has one, rows stored unpadded,
/// whole loads for every lane, and no more than eight of them, which is what a lane holds in
/// registers beside the rest of the kernel.
template <class Codec, int K, int Rows>
inline constexpr bool kWideRows = [] {
    if constexpr (WideCodec<Codec>) {
        constexpr int kChunks = K / Codec::kWideValues;
        return K % Codec::kWideValues == 0 && kStoredGroups<Codec, K> * Codec::kGroupK == K &&
               (kChunks % 32 == 0 || 32 % kChunks == 0) && Rows * kChunks % 32 == 0 &&
               Rows * kChunks / 32 <= 8;
    } else {
        return false;
    }
}();

/// WideRows::dot for up to N inputs against one lane's loads, which stay in registers across
/// calls: each piece's weights are decoded once and applied to every input, and every input's
/// sums are taken in WideRows::dot's own order -- the bits each input gets alone. `x(t, k,
/// values)` fills input t's eight values from k; n (warp-uniform) inputs are live, and lane 0
/// holds each live input's row sums in `result`.
template <class Codec, int K, int Rows>
struct WideRowsTokens {
    using Wide = WideRows<Codec, K, Rows>;
    static constexpr int kPerStep = Wide::kLoads / Wide::kSteps;
    static_assert(Wide::kLoads % Wide::kSteps == 0);

    template <int N, int L, class X>
    __device__ static __forceinline__ void dot(const uint4 (&packed)[L],
                                               const std::uint32_t (&scale_bits)[L], X&& x, int n,
                                               float (&result)[N][Rows]) {
        static_assert(L >= Wide::kLoads);
        const int lane = static_cast<int>(threadIdx.x) & 31;
        float acc[N][Wide::kLoads];
#pragma unroll
        for (int t = 0; t < N; ++t) {
#pragma unroll
            for (int i = 0; i < Wide::kLoads; ++i) { acc[t][i] = 0.0f; }
        }
#pragma unroll
        for (int step = 0; step < Wide::kSteps; ++step) {
            int row, chunk;
            Wide::slot(lane, step, row, chunk);
#pragma unroll
            for (int piece = 0; piece < Wide::kPieces; ++piece) {
                float weights[kPerStep][8];
                float scale[kPerStep];
#pragma unroll
                for (int m = 0; m < kPerStep; ++m) {
                    const int i = step + m * Wide::kSteps;
                    Codec::wide_weights(packed[i], scale_bits[i], piece, weights[m], scale[m]);
                }
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    if (t >= n) { break; }
                    float values[8];
                    x(t, chunk * Codec::kWideValues + piece * 8, values);
#pragma unroll
                    for (int m = 0; m < kPerStep; ++m) {
                        Codec::wide_apply(weights[m], scale[m], values, acc[t][step + m * Wide::kSteps]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < Wide::kLoads; ++i) {
                    int row, chunk;
                    Wide::slot(lane, i, row, chunk);
                    if (row == r) { sum += acc[t][i]; }
                }
                if (t < n) { result[t][r] = warp_reduce_sum(sum); } else { result[t][r] = 0.0f; }
            }
        }
    }
};

/// A staged BF16 input as WideRows::dot reads it.
struct SharedBf16Input {
    const __nv_bfloat16* x;
    __device__ __forceinline__ void operator()(int k, float (&values)[8]) const {
        const uint4 input = load_vec<uint4>(x + k);
        const float2 x0   = bf16x2_bits_to_float2(input.x);
        const float2 x1   = bf16x2_bits_to_float2(input.y);
        const float2 x2   = bf16x2_bits_to_float2(input.z);
        const float2 x3   = bf16x2_bits_to_float2(input.w);
        values[0] = x0.x; values[1] = x0.y; values[2] = x1.x; values[3] = x1.y;
        values[4] = x2.x; values[5] = x2.y; values[6] = x3.x; values[7] = x3.y;
    }
};

/// An FP32 input in global memory as WideRows::dot reads it.
struct GlobalF32Input {
    const float* x;
    __device__ __forceinline__ void operator()(int k, float (&values)[8]) const {
        const float4 x0 = load_vec<float4>(x + k);
        const float4 x1 = load_vec<float4>(x + k + 4);
        values[0] = x0.x; values[1] = x0.y; values[2] = x0.z; values[3] = x0.w;
        values[4] = x1.x; values[5] = x1.y; values[6] = x1.z; values[7] = x1.w;
    }
};

template <class Codec, int K>
__device__ __forceinline__ void dot_two_rows(const std::uint8_t* codes, const std::uint8_t* high,
                                             const std::uint8_t* scales, int row0, int row1,
                                             const __nv_bfloat16* x, int k_begin, int k_end,
                                             float& result0, float& result1) {
    if constexpr (kWideRows<Codec, K, 2>) {
        // Every caller reads whole rows; the wide path has no partial range.
        (void)high;
        (void)k_begin;
        (void)k_end;
        using Wide = WideRows<Codec, K, 2>;
        uint4 packed[Wide::kLoads];
        std::uint32_t scale_bits[Wide::kLoads];
        Wide::load(codes, scales, row0, row1 - row0, packed, scale_bits);
        float result[2];
        Wide::dot(packed, scale_bits, SharedBf16Input{x}, result);
        result0 = result[0];
        result1 = result[1];
        return;
    }
    constexpr int kGroups = kStoredGroups<Codec, K>;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    float acc0            = 0.0f;
    float acc1            = 0.0f;
    const int first_group = k_begin / Codec::kGroupK;
    const int last_group  = k_end / Codec::kGroupK;
    if constexpr (Codec::kD3PackedWord8) {
        // Four adjacent Q4 groups form one 128-byte warp transaction. Each lane owns eight
        // consecutive K values, so one mantissa decode feeds eight FP32 FMAs instead of issuing
        // four scalar code-pair/decode iterations.
        const int lane_group    = lane >> 3;
        const int lane_in_group = lane & 7;
        for (int group_base = first_group; group_base < last_group; group_base += 4) {
            const int group           = group_base + lane_group;
            const std::int64_t index0 = static_cast<std::int64_t>(row0) * kGroups + group;
            const std::int64_t index1 = static_cast<std::int64_t>(row1) * kGroups + group;
            const std::uint32_t packed0 =
                *reinterpret_cast<const std::uint32_t*>(codes + index0 * 32 + lane_in_group * 4);
            const std::uint32_t packed1 =
                *reinterpret_cast<const std::uint32_t*>(codes + index1 * 32 + lane_in_group * 4);
            const auto scale0 = *reinterpret_cast<const std::uint16_t*>(scales + index0 * 2);
            const auto scale1 = *reinterpret_cast<const std::uint16_t*>(scales + index1 * 2);
            float weights0[8];
            float weights1[8];
            Q4SimtDecodeAtom::decode_eight(packed0, scale0, weights0);
            Q4SimtDecodeAtom::decode_eight(packed1, scale1, weights1);
            const uint4 input     = load_vec<uint4>(x + group * Codec::kGroupK + lane_in_group * 8);
            const float2 x0       = bf16x2_bits_to_float2(input.x);
            const float2 x1       = bf16x2_bits_to_float2(input.y);
            const float2 x2       = bf16x2_bits_to_float2(input.z);
            const float2 x3       = bf16x2_bits_to_float2(input.w);
            const float values[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                acc0 = fmaf(weights0[item], values[item], acc0);
                acc1 = fmaf(weights1[item], values[item], acc1);
            }
        }
    } else if constexpr (Codec::kPackedWord8) {
        // Generic packed path: every lane owns eight consecutive K values, so a group spans
        // kGroupK/8 lanes and a warp steps 32/(kGroupK/8) groups at a time. Same shape as the
        // D4 loop; it serves any codec that offers load_eight (NVFP4 today, Q5/Q6 if they are
        // ever wanted for gate/up).
        constexpr int kLanesPerGroup = Codec::kGroupK / 8;
        constexpr int kGroupsPerWarp = 32 / kLanesPerGroup;
        static_assert(Codec::kGroupK % 8 == 0, "packed codecs own eight values per lane");
        const int lane_group    = lane / kLanesPerGroup;
        const int lane_in_group = lane % kLanesPerGroup;
#pragma unroll
        for (int group_base = first_group; group_base < last_group; group_base += kGroupsPerWarp) {
            const int group = group_base + lane_group;
            if (group >= last_group) { break; }
            const uint4 input = load_vec<uint4>(x + group * Codec::kGroupK + lane_in_group * 8);
            const float2 x0   = bf16x2_bits_to_float2(input.x);
            const float2 x1   = bf16x2_bits_to_float2(input.y);
            const float2 x2   = bf16x2_bits_to_float2(input.z);
            const float2 x3   = bf16x2_bits_to_float2(input.w);
            const float values[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
            const std::int64_t index0 = static_cast<std::int64_t>(row0) * kGroups + group;
            const std::int64_t index1 = static_cast<std::int64_t>(row1) * kGroups + group;
            float weights0[8];
            float weights1[8];
            Codec::load_eight(codes, high, scales, index0, lane_in_group, weights0);
            Codec::load_eight(codes, high, scales, index1, lane_in_group, weights1);
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                acc0 = fmaf(weights0[item], values[item], acc0);
                acc1 = fmaf(weights1[item], values[item], acc1);
            }
        }
    } else if constexpr (Codec::kD3SingleValuePerLane) {
        for (int group = first_group; group < last_group; ++group) {
            const std::int64_t index0 = static_cast<std::int64_t>(row0) * kGroups + group;
            const std::int64_t index1 = static_cast<std::int64_t>(row1) * kGroups + group;
            const float w0            = Codec::load_one(codes, scales, index0, lane);
            const float w1            = Codec::load_one(codes, scales, index1, lane);
            const float xv            = __bfloat162float(x[group * Codec::kGroupK + lane]);
            acc0                      = fmaf(w0, xv, acc0);
            acc1                      = fmaf(w1, xv, acc1);
        }
    } else if (lane < Codec::kGroupK / 2) {
        for (int group = first_group; group < last_group; ++group) {
            float w00, w01, w10, w11;
            Codec::load_pair(codes, high, scales, static_cast<std::int64_t>(row0) * kGroups + group,
                             lane, w00, w01);
            Codec::load_pair(codes, high, scales, static_cast<std::int64_t>(row1) * kGroups + group,
                             lane, w10, w11);
            const int k     = group * Codec::kGroupK + lane * 2;
            const float2 xv = __bfloat1622float2(load_vec<__nv_bfloat162>(x + k));
            acc0            = fmaf(w00, xv.x, acc0);
            acc0            = fmaf(w01, xv.y, acc0);
            acc1            = fmaf(w10, xv.x, acc1);
            acc1            = fmaf(w11, xv.y, acc1);
        }
    }
    result0 = warp_reduce_sum(acc0);
    result1 = warp_reduce_sum(acc1);
}

template <class RoutedCodec>
__global__ void sparse_moe_d3_nine_warp_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales,
    const int* __restrict__ slot_of_expert, const float* __restrict__ routed_gate_up_scale,
    const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales, float* __restrict__ act,
    const LoraBank* adapters, const int* adapter_slot, const float* lora_low, int slot_stride, bool exact) {
    const int token = blockIdx.y;
    x += token * kHidden;
    ids += token * kTopK;
    act += token * kDecodeScratch;
    if (adapter_slot) { adapter_slot += token * slot_stride; }
    if (lora_low) { lora_low += token * 2 * kPaths * kMoeLoraMaxRank; }
    // The input can be produced by preparation kernels in the routing chain too.
    // Wait before staging it, not only before reading the selected expert indices.
    pdl::wait_for_dependencies();
    __shared__ __align__(16) __nv_bfloat16 x_shared[kHidden];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) { pdl::trigger_dependents(); }
    for (int vector = tid; vector < kHidden / 8; vector += static_cast<int>(blockDim.x)) {
        store_vec(x_shared + vector * 8, load_vec<uint4>(x + vector * 8));
    }
    __syncthreads();

    const int j = static_cast<int>(blockIdx.x);
    float gate  = 0.0f;
    float up    = 0.0f;
    if (warp < kTopK) {
        const int expert   = ids[warp];
        const int block  = slot_of_expert != nullptr ? slot_of_expert[expert] : expert;
        const int row_base = block * (2 * kIntermediate);
        if (block >= 0) {
            float& first  = RoutedCodec::kGateRowsFirst ? gate : up;
            float& second = RoutedCodec::kGateRowsFirst ? up : gate;
            dot_two_rows<RoutedCodec, kHidden>(routed_codes, routed_high, routed_scales,
                                               row_base + j, row_base + kIntermediate + j, x_shared,
                                               0, kHidden, first, second);
            // NVFP4's second level, one multiply per path instead of one per weight. It lands
            // before SwiGLU, which is where a gate/up scale has to be. The array is indexed by
            // row half, so it follows the codec's order rather than the names.
            if (routed_gate_up_scale != nullptr) {
                first *= routed_gate_up_scale[block * 2];
                second *= routed_gate_up_scale[block * 2 + 1];
            }
        }
    } else if constexpr (kHasShared) {
        if (shared_codes) {
            dot_two_rows<W8Codec, kHidden>(shared_codes, nullptr, shared_scales, j, kIntermediate + j,
                                       x_shared, 0, kHidden, gate, up);
        }
    }
    if (lane == 0) {
        if (adapters && (warp >= kTopK || !slot_of_expert || slot_of_expert[ids[warp]] >= 0)) {
            const int expert = warp < kTopK ? ids[warp] : kExperts;
            const float gate_delta = moe_lora_expand(adapters, 2 + 3 * expert, adapter_slot, j,
                                                     lora_low + (warp * 2) * kMoeLoraMaxRank);
            const float up_delta = moe_lora_expand(adapters, 3 + 3 * expert, adapter_slot, j,
                                                   lora_low + (warp * 2 + 1) * kMoeLoraMaxRank);
            if (exact) {   // a native shared expert's mixture: a zero delta keeps the base value's bits
                gate = moe_lora_adjust_exact(adapters, 2 + 3 * expert, adapter_slot, j, moe_lora_add(gate, gate_delta));
                up = moe_lora_adjust_exact(adapters, 3 + 3 * expert, adapter_slot, j, moe_lora_add(up, up_delta));
            } else {       // every other mixture: the expert-major kernels' arithmetic, unchanged
                gate = moe_lora_adjust(adapters, 2 + 3 * expert, adapter_slot, j, gate + gate_delta);
                up = moe_lora_adjust(adapters, 3 + 3 * expert, adapter_slot, j, up + up_delta);
            }
        }
        act[static_cast<std::int64_t>(warp) * kIntermediate + j] = gated_clamped(gate, up, kSwigluLimit, kActivation);
    }
}

template <class RoutedCodec, int PathsPerBlock, bool Adaptive>
__global__ void sparse_moe_d3_path_tiled_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ token_ids,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales,
    const int* __restrict__ slot_of_expert, const float* __restrict__ routed_gate_up_scale,
    const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales, float* __restrict__ token_activations,
    int tokens, const int* __restrict__ adaptive_route_jobs,
    const LoraBank* adapters, const int* adapter_slot, const float* lora_low, int slot_stride) {
    // Three path CTAs per token/output row expose enough blocks for the 170-SM target and keep the
    // heavier shared W8 path from holding eight completed routed warps resident.
    // `adapters`: a small-T adapter round of a mixture whose shared expert runs on the native route
    // (routed-expert adapters only): the routed paths take sparse_moe_d3_nine_warp_kernel's exact
    // adapter arithmetic on top of this kernel's own base values, so a zero delta keeps the base
    // round's bits.
    static_assert(PathsPerBlock > 0 && kPaths % PathsPerBlock == 0);
    constexpr int kPathBlocks = kPaths / PathsPerBlock;
    __shared__ __align__(16) __nv_bfloat16 x_shared[kHidden];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (!Adaptive) { pdl::wait_for_dependencies(); }
    if constexpr (Adaptive) {
        if (*adaptive_route_jobs >= 0) { return; }
    }
    const int total_work = tokens * kPathBlocks * kIntermediate;
    const int first_work =
        Adaptive ? static_cast<int>(blockIdx.x)
                 : static_cast<int>(blockIdx.y) * kIntermediate + static_cast<int>(blockIdx.x);
    const int work_stride = Adaptive ? static_cast<int>(gridDim.x) : total_work;
    for (int work = first_work; work < total_work; work += work_stride) {
        const int token_path = work / kIntermediate;
        const int j          = work - token_path * kIntermediate;
        const int token      = token_path / kPathBlocks;
        const int path_block = token_path - token * kPathBlocks;
        const int path       = path_block * PathsPerBlock + warp;
        const auto* input    = x + static_cast<std::int64_t>(token) * kHidden;
        for (int vector = tid; vector < kHidden / 8; vector += static_cast<int>(blockDim.x)) {
            store_vec(x_shared + vector * 8, load_vec<uint4>(input + vector * 8));
        }
        __syncthreads();

        float gate = 0.0f;
        float up   = 0.0f;
        if (path < kTopK) {
            const int expert   = token_ids[token * kTopK + path];
            const int block  = slot_of_expert != nullptr ? slot_of_expert[expert] : expert;
            const int row_base = block * (2 * kIntermediate);
            if (block >= 0) {
                float& first  = RoutedCodec::kGateRowsFirst ? gate : up;
                float& second = RoutedCodec::kGateRowsFirst ? up : gate;
                dot_two_rows<RoutedCodec, kHidden>(routed_codes, routed_high, routed_scales,
                                                   row_base + j, row_base + kIntermediate + j,
                                                   x_shared, 0, kHidden, first, second);
                if (routed_gate_up_scale != nullptr) {
                    first *= routed_gate_up_scale[block * 2];
                    second *= routed_gate_up_scale[block * 2 + 1];
                }
            }
        } else if constexpr (kHasShared) {
            if (shared_codes) {
                dot_two_rows<W8Codec, kHidden>(shared_codes, nullptr, shared_scales, j,
                                           kIntermediate + j, x_shared, 0, kHidden, gate, up);
            }
        }
        if (lane == 0) {
            if (adapters != nullptr && path < kTopK) {
                const int expert = token_ids[token * kTopK + path];
                if (slot_of_expert == nullptr || slot_of_expert[expert] >= 0) {
                    const int* slot = adapter_slot + token * slot_stride;
                    const float* low = lora_low + static_cast<std::int64_t>(token) * 2 * kPaths * kMoeLoraMaxRank +
                                       (path * 2) * kMoeLoraMaxRank;
                    const float gate_delta = moe_lora_expand(adapters, 2 + 3 * expert, slot, j, low);
                    const float up_delta   = moe_lora_expand(adapters, 3 + 3 * expert, slot, j, low + kMoeLoraMaxRank);
                    gate = moe_lora_adjust_exact(adapters, 2 + 3 * expert, slot, j, moe_lora_add(gate, gate_delta));
                    up   = moe_lora_adjust_exact(adapters, 3 + 3 * expert, slot, j, moe_lora_add(up, up_delta));
                }
            }
            token_activations[(static_cast<std::int64_t>(token) * kPaths + path) *
                                  kIntermediate +
                              j] = gated_clamped(gate, up, kSwigluLimit, kActivation);
        }
        if constexpr (Adaptive) { __syncthreads(); }
    }
}

template <class Codec, int Rows>
__device__ __forceinline__ void dot_fp32_rows(const std::uint8_t* codes, const std::uint8_t* high,
                                              const std::uint8_t* scales, int row_base,
                                              const float* x, int first_group, int last_group,
                                              float (&result)[Rows]) {
    if constexpr (kWideRows<Codec, kIntermediate, Rows>) {
        // Every caller reads whole rows; the wide path has no partial range.
        (void)high;
        (void)first_group;
        (void)last_group;
        using Wide = WideRows<Codec, kIntermediate, Rows>;
        uint4 packed[Wide::kLoads];
        std::uint32_t scale_bits[Wide::kLoads];
        Wide::load(codes, scales, row_base, 1, packed, scale_bits);
        Wide::dot(packed, scale_bits, GlobalF32Input{x}, result);
        return;
    }
    constexpr int kGroups = kStoredGroups<Codec, kIntermediate>;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    float acc[Rows];
#pragma unroll
    for (int row = 0; row < Rows; ++row) { acc[row] = 0.0f; }
    if constexpr (Codec::kPackedWord8) {
        // Every lane owns eight consecutive K values, so a group spans kGroupK/8 lanes and a
        // warp covers 32/(kGroupK/8) groups per step. That is 8 lanes and 4 groups for the
        // 64-wide codecs (Q5/Q6, unchanged) and 2 lanes and 16 groups for NVFP4's 16-wide one.
        constexpr int kLanesPerGroup   = Codec::kGroupK / 8;
        constexpr int kGroupsPerWarp   = 32 / kLanesPerGroup;
        static_assert(Codec::kGroupK % 8 == 0, "packed codecs own eight values per lane");
        const int lane_group    = lane / kLanesPerGroup;
        const int lane_in_group = lane % kLanesPerGroup;
        // Not unrolled, unlike D3's loop above: unrolling this one cost GLM-5.3-Flash's
        // 2048-wide Q6_K down projection 12 % (5090, cold), and gained nothing at FFN 512.
        for (int group_base = first_group; group_base < last_group; group_base += kGroupsPerWarp) {
            const int group = group_base + lane_group;
            // The last step is short whenever the group count is not a whole number of warp
            // steps -- 20 groups of 32 against a step of 8, which is what a 640-wide expert
            // gives. Lanes past the end contribute nothing rather than the codec refusing.
            if (group >= last_group) { continue; }
            const float4 x0 = load_vec<float4>(x + group * Codec::kGroupK + lane_in_group * 8);
            const float4 x1 = load_vec<float4>(x + group * Codec::kGroupK + lane_in_group * 8 + 4);
            const float values[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(row_base + row) * kGroups + group;
                float weights[8];
                Codec::load_eight(codes, high, scales, group_index, lane_in_group, weights);
#pragma unroll
                for (int item = 0; item < 8; ++item) {
                    acc[row] = fmaf(weights[item], values[item], acc[row]);
                }
            }
        }
    } else if (lane < Codec::kGroupK / 2) {
        for (int group = first_group; group < last_group; ++group) {
            const int k     = group * Codec::kGroupK + lane * 2;
            const float2 xv = load_vec<float2>(x + k);
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                float w0, w1;
                Codec::load_pair(codes, high, scales,
                                 static_cast<std::int64_t>(row_base + row) * kGroups + group, lane,
                                 w0, w1);
                acc[row] = fmaf(w0, xv.x, acc[row]);
                acc[row] = fmaf(w1, xv.y, acc[row]);
            }
        }
    }
#pragma unroll
    for (int row = 0; row < Rows; ++row) { result[row] = warp_reduce_sum(acc[row]); }
}

template <class RoutedCodec, int Rows>
__global__ void sparse_moe_d4_nine_warp_kernel(
    const int* __restrict__ ids, const float* __restrict__ alpha,
    const float* __restrict__ shared_scale, const float* __restrict__ act,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales,
    const int* __restrict__ slot_of_expert, const float* __restrict__ routed_down_scale,
    const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales,
    const __nv_bfloat16* __restrict__ shared_output, __nv_bfloat16* __restrict__ destination,
    const LoraBank* adapters, const int* adapter_slot, const float* lora_low, int slot_stride) {
    const int token = blockIdx.y;
    ids += token * kTopK;
    alpha += token * kTopK;
    shared_scale += token;
    act += token * kDecodeScratch;
    destination += token * kHidden;
    if (adapter_slot) { adapter_slot += token * slot_stride; }
    if (lora_low) { lora_low += token * 2 * kPaths * kMoeLoraMaxRank; }
    __shared__ float paths[kPaths][Rows];
    pdl::wait_for_dependencies();
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_base = static_cast<int>(blockIdx.x) * Rows;
    if (warp < kTopK) {
        const int expert = ids[warp];
        const int block  = slot_of_expert != nullptr ? slot_of_expert[expert] : expert;
        float dot[Rows];
        // NVFP4's per-expert second level rides along with the routing weight: both are constant
        // over the path, so the epilogue costs the same multiply it already did.
        // exact: a mixture whose shared expert runs on the native route (shared_output), the only one
        // that takes adapters through these lines with the base path kept bit for bit (below). Every
        // other mixture keeps the arithmetic of the expert-major adapter kernels.
        const bool exact         = shared_output != nullptr;
        const float route_weight = alpha[warp];
        float weight             = route_weight;
        if (block >= 0) {
            dot_fp32_rows<RoutedCodec, Rows>(routed_codes, routed_high, routed_scales,
                                             block * kHidden + row_base,
                                             act + static_cast<std::int64_t>(warp) * kIntermediate,
                                             0, kIntermediate / RoutedCodec::kGroupK, dot);
            if (routed_down_scale != nullptr) {
                if (!adapters || exact) { weight *= routed_down_scale[block]; }
                else if (lane == 0) { for (int r = 0; r < Rows; ++r) { dot[r] *= routed_down_scale[block]; } }
            }
        } else {
            for (int r = 0; r < Rows; ++r) { dot[r] = 0.0f; }
        }
        if (lane == 0) {
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                // The base path exactly as a base round computes it; an adapter's down delta is
                // added on top, weighted by the routing weight alone (the second-level scale is the
                // base weight's). A zero delta leaves the path's bits as a base round has them. A
                // bank with an affine adjustment scales the adapted path as a whole.
                if (adapters && block >= 0 && !exact) {
                    dot[row] += moe_lora_expand(adapters, 4 + 3 * expert, adapter_slot, row_base + row,
                                                lora_low + warp * kMoeLoraMaxRank);
                    dot[row] = moe_lora_adjust(adapters, 4 + 3 * expert, adapter_slot, row_base + row, dot[row]);
                }
                float path = weight * dot[row];
                if (adapters && block >= 0 && exact) {
                    const int bank    = 4 + 3 * expert;
                    const float delta = moe_lora_expand(adapters, bank, adapter_slot, row_base + row,
                                                        lora_low + warp * kMoeLoraMaxRank);
                    if (moe_lora_affine(adapters, bank, adapter_slot, row_base + row)) {
                        const float base = routed_down_scale != nullptr ? dot[row] * routed_down_scale[block] : dot[row];
                        path = route_weight * moe_lora_adjust_exact(adapters, bank, adapter_slot, row_base + row, base + delta);
                    } else if (delta != 0.0F) {
                        path += route_weight * delta;
                    }
                }
                paths[warp][row] = path;
            }
        }
    } else if constexpr (kHasShared) {
        float dot[Rows];
        if (shared_output) {
            for (int row = 0; row < Rows; ++row) {
                dot[row] = __bfloat162float(shared_output[static_cast<std::int64_t>(token) * kHidden + row_base + row]);
            }
        } else {
            dot_fp32_rows<W8Codec, Rows>(shared_codes, nullptr, shared_scales, row_base,
                act + static_cast<std::int64_t>(kTopK) * kIntermediate, 0,
                kIntermediate / W8Codec::kGroupK, dot);
        }
        if (lane == 0) {
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                if (adapters) { dot[row] += moe_lora_expand(adapters, 4 + 3 * kExperts, adapter_slot,
                    row_base + row, lora_low + kTopK * kMoeLoraMaxRank);
                    dot[row] = moe_lora_adjust(adapters, 4 + 3 * kExperts, adapter_slot, row_base + row, dot[row]); }
                paths[kTopK][row] = *shared_scale * dot[row];
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < Rows) {
        float value = __bfloat162float(destination[row_base + lane]);
#pragma unroll
        for (int path = 0; path < kPaths; ++path) { value += paths[path][lane]; }
        destination[row_base + lane] = __float2bfloat16_rn(value);
    }
}

template <class RoutedCodec, int Rows, bool Adaptive>
__global__ void sparse_moe_d4_token_kernel(
    const int* __restrict__ token_ids, const float* __restrict__ token_alpha,
    const float* __restrict__ shared_scale, const float* __restrict__ token_activations,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales,
    const int* __restrict__ slot_of_expert, const float* __restrict__ routed_down_scale,
    const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales,
    const __nv_bfloat16* __restrict__ shared_output, __nv_bfloat16* __restrict__ destination,
    int tokens, const int* __restrict__ adaptive_route_jobs,
    const LoraBank* adapters, const int* adapter_slot, const float* lora_low, int slot_stride) {
    // Token is a grid dimension rather than an in-CTA serial loop. Rows lets one routed-weight
    // stream serve adjacent outputs while retaining the deterministic rank-order FP32 epilogue.
    // `adapters`: as in sparse_moe_d3_path_tiled_kernel; the routed paths take
    // sparse_moe_d4_nine_warp_kernel's exact adapter arithmetic on this kernel's base path.
    __shared__ float paths[kPaths][Rows];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if constexpr (Adaptive) {
        if (*adaptive_route_jobs >= 0) { return; }
    }
    constexpr int kRowBlocks = kHidden / Rows;
    const int total_work     = tokens * kRowBlocks;
    const int first_work =
        Adaptive ? static_cast<int>(blockIdx.x)
                 : static_cast<int>(blockIdx.y) * kRowBlocks + static_cast<int>(blockIdx.x);
    const int work_stride = Adaptive ? static_cast<int>(gridDim.x) : total_work;
    for (int work = first_work; work < total_work; work += work_stride) {
        const int token     = work / kRowBlocks;
        const int row_block = work - token * kRowBlocks;
        const int row_base  = row_block * Rows;
        const float* act =
            token_activations + static_cast<std::int64_t>(token) * kPaths * kIntermediate;
        if (warp < kTopK) {
            const int expert = token_ids[token * kTopK + warp];
            const int block  = slot_of_expert != nullptr ? slot_of_expert[expert] : expert;
            float dot[Rows];
            const float route_weight = token_alpha[token * kTopK + warp];
            float weight             = route_weight;
            if (block >= 0) {
                dot_fp32_rows<RoutedCodec, Rows>(routed_codes, routed_high, routed_scales,
                                                 block * kHidden + row_base,
                                                 act + static_cast<std::int64_t>(warp) * kIntermediate,
                                                 0, kIntermediate / RoutedCodec::kGroupK, dot);
                if (routed_down_scale != nullptr) { weight *= routed_down_scale[block]; }
            } else {
                for (int r = 0; r < Rows; ++r) { dot[r] = 0.0f; }
            }
            if (lane == 0) {
#pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    float path = weight * dot[row];
                    if (adapters != nullptr && block >= 0) {
                        // The base path as a base round has it; the down delta on top, weighted by the
                        // routing weight alone (sparse_moe_d4_nine_warp_kernel, exact form).
                        const int bank   = 4 + 3 * expert;
                        const int* slot  = adapter_slot + token * slot_stride;
                        const float delta = moe_lora_expand(
                            adapters, bank, slot, row_base + row,
                            lora_low + static_cast<std::int64_t>(token) * 2 * kPaths * kMoeLoraMaxRank +
                                warp * kMoeLoraMaxRank);
                        if (moe_lora_affine(adapters, bank, slot, row_base + row)) {
                            const float base = routed_down_scale != nullptr ? dot[row] * routed_down_scale[block] : dot[row];
                            path = route_weight * moe_lora_adjust_exact(adapters, bank, slot, row_base + row, base + delta);
                        } else if (delta != 0.0F) {
                            path += route_weight * delta;
                        }
                    }
                    paths[warp][row] = path;
                }
            }
        } else if constexpr (kHasShared) {
            float dot[Rows];
            if (shared_output) {
                for (int row = 0; row < Rows; ++row) {
                    dot[row] = __bfloat162float(shared_output[
                        static_cast<std::int64_t>(token) * kHidden + row_base + row]);
                }
            } else {
                dot_fp32_rows<W8Codec, Rows>(shared_codes, nullptr, shared_scales, row_base,
                    act + static_cast<std::int64_t>(kTopK) * kIntermediate, 0,
                    kIntermediate / W8Codec::kGroupK, dot);
            }
            if (lane == 0) {
#pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    paths[kTopK][row] = shared_scale[token] * dot[row];
                }
            }
        }
        __syncthreads();
        if (warp == 0 && lane < Rows) {
            __nv_bfloat16* output =
                destination + static_cast<std::int64_t>(token) * kHidden + row_base + lane;
            float value = __bfloat162float(*output);
#pragma unroll
            for (int path = 0; path < kPaths; ++path) { value += paths[path][lane]; }
            *output = __float2bfloat16_rn(value);
        }
        if constexpr (Adaptive) { __syncthreads(); }
    }
}

// ---------------------------------------------------------------------------------------------
// The expert-major small-T round. The per-path kernels above read a routed expert's rows once per
// (token, path); a round's verify tokens are consecutive positions of a few sequences and share
// most of their experts (measured on Swift-1.5 Flash-Next with real text: 82 distinct experts for
// 160 paths at four sequences x 4 verify tokens, 129 for 320 at eight), and those kernels run
// near the memory bandwidth their path reads need. Here the round's paths are grouped by expert
// and each distinct expert's gate/up rows are read and decoded once for its (token, slot) entries
// (dot_two_rows_tokens: every entry in dot_two_rows's own order), writing the per-path
// activations the per-token down kernel then reads -- the per-path kernels' bits.
// ---------------------------------------------------------------------------------------------

// groups: [0] distinct experts n; [1, 1 + A) the experts, ascending; [1 + A, 2 + 2A) the entry
// offsets (n + 1 used); [2 + 2A, 2 + 3A) the entries, path = token * kTopK + slot, A = paths.
__global__ void __launch_bounds__(512) sparse_moe_expert_groups_kernel(
    const int* __restrict__ token_ids, int paths, int* __restrict__ groups) {
    __shared__ int count[kExperts];
    __shared__ int cursor[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    for (int e = tid; e < kExperts; e += 512) { count[e] = 0; }
    __syncthreads();
    for (int p = tid; p < paths; p += 512) { atomicAdd(&count[token_ids[p]], 1); }
    __syncthreads();
    int* experts = groups + 1;
    int* offsets = groups + 1 + paths;
    int* entries = groups + 2 + 2 * paths;
    if (tid == 0) {
        int n = 0, running = 0;
        for (int e = 0; e < kExperts; ++e) {
            if (count[e] == 0) { continue; }
            experts[n] = e;
            offsets[n] = running;
            cursor[e]  = running;
            running += count[e];
            ++n;
        }
        offsets[n] = running;
        groups[0]  = n;
    }
    __syncthreads();
    for (int p = tid; p < paths; p += 512) {
        entries[atomicAdd(&cursor[token_ids[p]], 1)] = p;
    }
}

// dot_two_rows's packed-word8 loop (the GGML codecs') for up to N tokens of one expert: a lane's
// eight weights of each row are decoded once per group step and multiplied into every token's
// sums, each token in exactly the order dot_two_rows takes it alone -- the same bits per token.
template <class Codec, int K, int N>
__device__ __forceinline__ void dot_two_rows_tokens(const std::uint8_t* codes, const std::uint8_t* high,
                                                    const std::uint8_t* scales, int row0, int row1,
                                                    const __nv_bfloat16* x, int x_stride, int n,
                                                    float (&result0)[N], float (&result1)[N]) {
    static_assert(Codec::kPackedWord8 && !Codec::kD3PackedWord8 && !kWideRows<Codec, K, 2>);
    constexpr int kGroups        = kStoredGroups<Codec, K>;
    constexpr int kLanesPerGroup = Codec::kGroupK / 8;
    constexpr int kGroupsPerWarp = 32 / kLanesPerGroup;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int lane_group    = lane / kLanesPerGroup;
    const int lane_in_group = lane % kLanesPerGroup;
    constexpr int last_group = K / Codec::kGroupK;
    float acc0[N], acc1[N];
#pragma unroll
    for (int t = 0; t < N; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
#pragma unroll
    for (int group_base = 0; group_base < last_group; group_base += kGroupsPerWarp) {
        const int group = group_base + lane_group;
        if (group >= last_group) { break; }
        const std::int64_t index0 = static_cast<std::int64_t>(row0) * kGroups + group;
        const std::int64_t index1 = static_cast<std::int64_t>(row1) * kGroups + group;
        float weights0[8];
        float weights1[8];
        Codec::load_eight(codes, high, scales, index0, lane_in_group, weights0);
        Codec::load_eight(codes, high, scales, index1, lane_in_group, weights1);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t >= n) { break; }
            const uint4 input = load_vec<uint4>(x + t * x_stride + group * Codec::kGroupK + lane_in_group * 8);
            const float2 x0   = bf16x2_bits_to_float2(input.x);
            const float2 x1   = bf16x2_bits_to_float2(input.y);
            const float2 x2   = bf16x2_bits_to_float2(input.z);
            const float2 x3   = bf16x2_bits_to_float2(input.w);
            const float values[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                acc0[t] = fmaf(weights0[item], values[item], acc0[t]);
                acc1[t] = fmaf(weights1[item], values[item], acc1[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        if (t >= n) { break; }
        result0[t] = warp_reduce_sum(acc0[t]);
        result1[t] = warp_reduce_sum(acc1[t]);
    }
}

// Gate/up: block (Rows rows, distinct expert), a warp a row; the expert's entries kChunk at a
// time, their tokens staged, each row's weights decoded once for all of them.
template <class RoutedCodec, int Rows>
__global__ void __launch_bounds__(256) sparse_moe_d3_expert_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ groups, int paths,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales, const float* __restrict__ routed_gate_up_scale,
    float* __restrict__ token_activations) {
    constexpr int kChunk = 4;
    __shared__ __align__(16) __nv_bfloat16 x_shared[kChunk][kHidden];
    const int index = static_cast<int>(blockIdx.y);
    if (index >= groups[0]) { return; }
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int expert   = groups[1 + index];
    const int begin    = groups[1 + paths + index];
    const int end      = groups[1 + paths + index + 1];
    const int* entries = groups + 2 + 2 * paths;
    const int row_base = expert * (2 * kIntermediate);
    const int j0       = static_cast<int>(blockIdx.x) * Rows;
    for (int c0 = begin; c0 < end; c0 += kChunk) {
        const int count = min(kChunk, end - c0);
        for (int v = tid; v < count * (kHidden / 8); v += 256) {
            const int c = v / (kHidden / 8), vector = v - c * (kHidden / 8);
            const int token = entries[c0 + c] / kTopK;
            store_vec(&x_shared[c][vector * 8],
                      load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + vector * 8));
        }
        __syncthreads();
        for (int r = warp; r < Rows; r += 8) {
            const int j = j0 + r;
            float first[kChunk], second[kChunk];
            dot_two_rows_tokens<RoutedCodec, kHidden, kChunk>(routed_codes, routed_high, routed_scales,
                                                              row_base + j, row_base + kIntermediate + j,
                                                              x_shared[0], kHidden, count, first, second);
#pragma unroll
            for (int c = 0; c < kChunk; ++c) {
                if (c >= count) { break; }
                float gate = 0.0f, up = 0.0f;
                (RoutedCodec::kGateRowsFirst ? gate : up)  = first[c];
                (RoutedCodec::kGateRowsFirst ? up : gate)  = second[c];
                float& f = RoutedCodec::kGateRowsFirst ? gate : up;
                float& sc = RoutedCodec::kGateRowsFirst ? up : gate;
                if (routed_gate_up_scale != nullptr) {
                    f *= routed_gate_up_scale[expert * 2];
                    sc *= routed_gate_up_scale[expert * 2 + 1];
                }
                if (lane == 0) {
                    const int path = entries[c0 + c], token = path / kTopK, slot = path - token * kTopK;
                    token_activations[(static_cast<std::int64_t>(token) * kPaths + slot) * kIntermediate + j] =
                        gated_clamped(gate, up, kSwigluLimit, kActivation);
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// Adapter rounds, expert-major. An adapter-bound round runs on the per-path kernels above at
// every width (the vendored runner carries no LoRA with FP4 experts), and they read a routed
// expert's rows once per (token, path): a prefill chunk read its experts' weights once per token.
// Here a wide adapter round's paths are grouped by expert, and each tile of an expert's entries
// reads the expert's rows once into registers for all of them. Every (token, path, row) value is
// the per-path kernels' own: the same dot (WideRowsTokens is WideRows::dot per input), the same
// LoRA expand and adjust, the same epilogue, and the down projection's paths added to the
// residual by one combine in path order, as sparse_moe_d4_nine_warp_kernel adds them. Routing,
// the round hook and the low-rank inputs are the per-path launches'; the router's adapter is
// moe_lora_router_low/apply_kernel, moe_lora_router_kernel's arithmetic without its per-row repeat.
// On an RTX 5090 (35B-A3B NVFP4, rank-16 adapter on every expert, 4,096-token prefill chunks) a
// card's adapter prefill went from 1,522 to 4,617 tok/s, outputs and captured routing unchanged.
// ---------------------------------------------------------------------------------------------

/// The per-path down kernel's rows per warp, which the expert-major one keeps: the shape of a
/// row's dot (WideRows<Codec, kIntermediate, kD4Rows>) is part of its bits.
constexpr int kD4Rows = kIntermediate <= 512 ? 4 : kIntermediate <= 1024 ? 2 : 1;
constexpr int kAdapterChunk = 8;
constexpr int kAdapterWarps = 8;

/// How the expert-major kernels stage an input of K values for a wide codec: in its chunks of
/// kWideValues values, the chunk stride padded by 16 bytes where the chunk is an even number of
/// 16-byte words. WideRows gives lane i chunk (step * 32 + i) or (i % kChunks), so unpadded 64- or
/// 128-byte chunks put the eight lanes of one 16-byte shared-memory phase on the same four banks;
/// an odd stride in 16-byte words spreads them over all 32.
template <class Codec, class T, int K>
struct AdapterStaging {
    static constexpr int kChunkBytes = Codec::kWideValues * static_cast<int>(sizeof(T));
    static_assert(kChunkBytes % 16 == 0);
    static constexpr int kStride = (kChunkBytes / 16) % 2 == 0 ? Codec::kWideValues + 16 / static_cast<int>(sizeof(T))
                                                                : Codec::kWideValues;
    static constexpr int kSize = K / Codec::kWideValues * kStride;
    __device__ static __forceinline__ int at(int k) {
        return k / Codec::kWideValues * kStride + k % Codec::kWideValues;
    }
};

template <class RoutedCodec, class DownCodec>
inline constexpr bool kAdapterGroupedCodecs =
    kWideRows<RoutedCodec, kHidden, 2> && kWideRows<DownCodec, kIntermediate, kD4Rows> &&
    kWideRows<W8Codec, kHidden, 2> && kWideRows<W8Codec, kIntermediate, kD4Rows> &&
    kHidden % (kAdapterWarps * kD4Rows) == 0 && kIntermediate % kAdapterWarps == 0 &&
    kAdapterChunk * kD4Rows <= 32 &&
    kAdapterChunk * AdapterStaging<RoutedCodec, __nv_bfloat16, kHidden>::kSize * 2 <= 48 * 1024 &&
    kAdapterChunk * AdapterStaging<W8Codec, __nv_bfloat16, kHidden>::kSize * 2 <= 48 * 1024 &&
    kAdapterChunk * AdapterStaging<DownCodec, float, kIntermediate>::kSize * 4 <= 48 * 1024 &&
    kAdapterChunk * AdapterStaging<W8Codec, float, kIntermediate>::kSize * 4 <= 48 * 1024;
using AdapterGateUpCodec = Nvfp4CodecFor<kHidden / 16>;
using AdapterDownCodec   = Nvfp4CodecFor<kIntermediate / 16>;

/// sparse_moe_adapter_routed_tiles, as the kernels read it.
__host__ __device__ constexpr int adapter_routed_tiles(int paths) {
    return (paths < kExperts ? paths : kExperts) + paths / kSparseMoeAdapterTile;
}
static_assert(adapter_routed_tiles(8 * kSparseMoeAdapterSlice) ==
              sparse_moe_adapter_routed_tiles(8 * kSparseMoeAdapterSlice, kExperts));

// groups: [0] routed tiles n; [1, 1 + 3T) the tiles (expert, begin, end) over the entries,
// T = adapter_routed_tiles(paths); [1 + 3T, 1 + 3T + paths) the entries sorted by
// expert, path = token * kTopK + slot. An expert's entries are in no particular order: each is
// computed on its own.
__global__ void __launch_bounds__(1024) sparse_moe_adapter_groups_kernel(
    const int* __restrict__ ids, int paths, int* __restrict__ groups) {
    __shared__ int count[kExperts];
    __shared__ int cursor[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    for (int e = tid; e < kExperts; e += 1024) { count[e] = 0; }
    __syncthreads();
    for (int p = tid; p < paths; p += 1024) { atomicAdd(&count[ids[p]], 1); }
    __syncthreads();
    int* tiles   = groups + 1;
    int* entries = groups + 1 + 3 * adapter_routed_tiles(paths);
    if (tid == 0) {
        int n = 0, running = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int c = count[e];
            if (c == 0) { continue; }
            cursor[e] = running;
            for (int b = 0; b < c; b += kSparseMoeAdapterTile) {
                tiles[3 * n]     = e;
                tiles[3 * n + 1] = running + b;
                tiles[3 * n + 2] = running + min(b + kSparseMoeAdapterTile, c);
                ++n;
            }
            running += c;
        }
        groups[0] = n;
    }
    __syncthreads();
    for (int p = tid; p < paths; p += 1024) { entries[atomicAdd(&cursor[ids[p]], 1)] = p; }
}

// A tile's expert and entries: routed tiles from the list, shared ones (Shared) a run of
// consecutive tokens. False for a routed block past the round's tiles.
template <bool Shared>
__device__ __forceinline__ bool adapter_tile(const int* groups, int paths, int tokens, int& expert,
                                             int& begin, int& end, const int*& entries) {
    const int tile = static_cast<int>(blockIdx.y);
    if constexpr (Shared) {
        expert  = kExperts;
        begin   = tile * kSparseMoeAdapterTile;
        end     = min(begin + kSparseMoeAdapterTile, tokens);
        entries = nullptr;
        return true;
    } else {
        if (tile >= groups[0]) { return false; }
        expert  = groups[1 + 3 * tile];
        begin   = groups[2 + 3 * tile];
        end     = groups[3 + 3 * tile];
        entries = groups + 1 + 3 * adapter_routed_tiles(paths);
        return true;
    }
}

// Gate/up: block (kAdapterWarps intermediate rows j, tile), a warp a row j and both its rows,
// the tile's tokens staged kAdapterChunk at a time. The epilogue -- gate/up scale, LoRA expand and
// adjust, SwiGLU -- is sparse_moe_d3_nine_warp_kernel's lane-0 one, a lane per (token, half).
template <class Codec, bool Shared>
__global__ void __launch_bounds__(kAdapterWarps * 32, Shared ? 1 : 2) sparse_moe_d3_adapter_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ groups, int paths, int tokens,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const float* __restrict__ gate_up_scale, float* __restrict__ act, const LoraBank* adapters,
    const int* adapter_slot, const float* lora_low, int slot_stride) {
    using Staging = AdapterStaging<Codec, __nv_bfloat16, kHidden>;
    __shared__ __align__(16) __nv_bfloat16 x_shared[kAdapterChunk][Staging::kSize];
    int expert, begin, end;
    const int* entries;
    if (!adapter_tile<Shared>(groups, paths, tokens, expert, begin, end, entries)) { return; }
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int j   = static_cast<int>(blockIdx.x) * kAdapterWarps + warp;
    using Tokens  = WideRowsTokens<Codec, kHidden, 2>;
    uint4 packed[Tokens::Wide::kLoads];
    std::uint32_t scale_bits[Tokens::Wide::kLoads];
    Tokens::Wide::load(codes, scales, (Shared ? 0 : expert * 2 * kIntermediate) + j, kIntermediate,
                       packed, scale_bits);
    for (int c0 = begin; c0 < end; c0 += kAdapterChunk) {
        const int count = min(kAdapterChunk, end - c0);
        for (int v = tid; v < count * (kHidden / 8); v += kAdapterWarps * 32) {
            const int c = v / (kHidden / 8), vector = v - c * (kHidden / 8);
            const int token = Shared ? c0 + c : entries[c0 + c] / kTopK;
            store_vec(&x_shared[c][Staging::at(vector * 8)],
                      load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + vector * 8));
        }
        __syncthreads();
        float rows[kAdapterChunk][2];
        Tokens::template dot<kAdapterChunk>(
            packed, scale_bits,
            [&](int t, int k, float (&values)[8]) { SharedBf16Input{x_shared[t] + Staging::at(k) - k}(k, values); },
            count, rows);
        // Lane (half * kAdapterChunk + t) takes token t's gate (half 0) or up (half 1).
        const int t = lane % kAdapterChunk, half = lane / kAdapterChunk;
        float row0 = 0.0f, row1 = 0.0f;
#pragma unroll
        for (int c = 0; c < kAdapterChunk; ++c) {
            const float r0 = __shfl_sync(kFullWarpMask, rows[c][0], 0);
            const float r1 = __shfl_sync(kFullWarpMask, rows[c][1], 0);
            if (t == c) { row0 = r0; row1 = r1; }
        }
        int token = 0, path = kTopK;
        if (t < count) {
            if constexpr (Shared) {
                token = c0 + t;
            } else {
                const int entry = entries[c0 + t];
                token = entry / kTopK;
                path  = entry - token * kTopK;
            }
        }
        float value = 0.0f;
        if (half < 2 && t < count) {
            float gate, up;
            if constexpr (Shared) {
                gate = row0;
                up   = row1;
            } else {
                if (gate_up_scale != nullptr) {
                    row0 *= gate_up_scale[expert * 2];
                    row1 *= gate_up_scale[expert * 2 + 1];
                }
                gate = Codec::kGateRowsFirst ? row0 : row1;
                up   = Codec::kGateRowsFirst ? row1 : row0;
            }
            const int* slot = adapter_slot + token * slot_stride;
            const int bank  = 2 + half + 3 * expert;
            value = half == 0 ? gate : up;
            value += moe_lora_expand(adapters, bank, slot, j,
                                     lora_low + static_cast<std::int64_t>(token) * 2 * kPaths * kMoeLoraMaxRank +
                                         (path * 2 + half) * kMoeLoraMaxRank);
            value = moe_lora_adjust(adapters, bank, slot, j, value);
        }
        const float up_value = __shfl_down_sync(kFullWarpMask, value, kAdapterChunk);
        if (half == 0 && t < count) {
            act[static_cast<std::int64_t>(token) * kDecodeScratch + path * kIntermediate + j] =
                gated_clamped(value, up_value, kSwigluLimit, kActivation);
        }
        __syncthreads();
    }
}

// Down: block (kAdapterWarps x kD4Rows output rows, tile), a warp kD4Rows rows, the tile's
// activations staged kAdapterChunk at a time. The epilogue is sparse_moe_d4_nine_warp_kernel's,
// a lane per (token, row); each path's value lands in `partials` for the combine.
template <class Codec, bool Shared>
__global__ void __launch_bounds__(kAdapterWarps * 32) sparse_moe_d4_adapter_kernel(
    const int* __restrict__ groups, int paths, int tokens, const float* __restrict__ alpha,
    const float* __restrict__ shared_scale, const float* __restrict__ act,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const float* __restrict__ down_scale, float* __restrict__ partials, const LoraBank* adapters,
    const int* adapter_slot, const float* lora_low, int slot_stride) {
    using Staging = AdapterStaging<Codec, float, kIntermediate>;
    __shared__ __align__(16) float act_shared[kAdapterChunk][Staging::kSize];
    int expert, begin, end;
    const int* entries;
    if (!adapter_tile<Shared>(groups, paths, tokens, expert, begin, end, entries)) { return; }
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * kAdapterWarps + warp) * kD4Rows;
    using Tokens       = WideRowsTokens<Codec, kIntermediate, kD4Rows>;
    uint4 packed[Tokens::Wide::kLoads];
    std::uint32_t scale_bits[Tokens::Wide::kLoads];
    Tokens::Wide::load(codes, scales, (Shared ? 0 : expert * kHidden) + row_base, 1, packed, scale_bits);
    for (int c0 = begin; c0 < end; c0 += kAdapterChunk) {
        const int count = min(kAdapterChunk, end - c0);
        for (int v = tid; v < count * (kIntermediate / 4); v += kAdapterWarps * 32) {
            const int c = v / (kIntermediate / 4), vector = v - c * (kIntermediate / 4);
            int token, path;
            if constexpr (Shared) {
                token = c0 + c;
                path  = kTopK;
            } else {
                const int entry = entries[c0 + c];
                token = entry / kTopK;
                path  = entry - token * kTopK;
            }
            store_vec(&act_shared[c][Staging::at(vector * 4)],
                      load_vec<float4>(act + static_cast<std::int64_t>(token) * kDecodeScratch +
                                       path * kIntermediate + vector * 4));
        }
        __syncthreads();
        float rows[kAdapterChunk][kD4Rows];
        Tokens::template dot<kAdapterChunk>(
            packed, scale_bits,
            [&](int t, int k, float (&values)[8]) { GlobalF32Input{act_shared[t] + Staging::at(k) - k}(k, values); },
            count, rows);
        // Lane (t * kD4Rows + r) takes token t's row r.
        const int t = lane / kD4Rows, r = lane % kD4Rows;
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < kAdapterChunk; ++c) {
#pragma unroll
            for (int q = 0; q < kD4Rows; ++q) {
                const float value = __shfl_sync(kFullWarpMask, rows[c][q], 0);
                if (t == c && r == q) { dot = value; }
            }
        }
        if (t < count) {
            int token, path;
            if constexpr (Shared) {
                token = c0 + t;
                path  = kTopK;
            } else {
                const int entry = entries[c0 + t];
                token = entry / kTopK;
                path  = entry - token * kTopK;
                if (down_scale != nullptr) { dot *= down_scale[expert]; }
            }
            const int* slot = adapter_slot + token * slot_stride;
            const int bank  = 4 + 3 * expert;
            const int row   = row_base + r;
            dot += moe_lora_expand(adapters, bank, slot, row,
                                   lora_low + static_cast<std::int64_t>(token) * 2 * kPaths * kMoeLoraMaxRank +
                                       path * kMoeLoraMaxRank);
            dot = moe_lora_adjust(adapters, bank, slot, row, dot);
            const float weight = Shared ? shared_scale[token] : alpha[token * kTopK + path];
            partials[(static_cast<std::int64_t>(token) * kPaths + path) * kHidden + row] = weight * dot;
        }
        __syncthreads();
    }
}

// The residual plus every path's partial in path order, as the per-path down kernel adds them.
__global__ void sparse_moe_adapter_combine_kernel(const float* __restrict__ partials,
                                                  __nv_bfloat16* __restrict__ destination) {
    const int token = static_cast<int>(blockIdx.y);
    const int row   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= kHidden) { return; }
    const std::int64_t at = static_cast<std::int64_t>(token) * kHidden + row;
    float value = __bfloat162float(destination[at]);
#pragma unroll
    for (int path = 0; path < kPaths; ++path) {
        value += partials[(static_cast<std::int64_t>(token) * kPaths + path) * kHidden + row];
    }
    destination[at] = __float2bfloat16_rn(value);
}

// Whether an adapter round takes the expert-major kernels: wide enough and allocated for them,
// NVFP4 routed experts (the profile whose wide rounds otherwise leave our kernels), every expert
// resident and the shared expert's weights ours.
bool adapter_grouped(const Tensor& x, const PreparedSparseMoeWeights& weights,
                     const SparseMoeDecodeWorkspace& workspace, const LoraBank* adapters) {
    if (adapters == nullptr || workspace.adapter_groups.data == nullptr ||
        workspace.adapter_partials.data == nullptr || x.ne[1] < kSparseMoeAdapterGroupedMin ||
        weights.slot_of_expert != nullptr || weights.routed_gate_up.qtype != QType::NVFP4 ||
        weights.routed_down.qtype != QType::NVFP4) {
        return false;
    }
    if constexpr (kHasShared) {
        if (weights.shared_output.data != nullptr || weights.shared_gate_up.qdata == nullptr ||
            weights.shared_down.qdata == nullptr) {
            return false;
        }
    }
    return kAdapterGroupedCodecs<AdapterGateUpCodec, AdapterDownCodec>;
}

std::int32_t adapter_shared_tiles(std::int32_t tokens) {
    return (tokens + kSparseMoeAdapterTile - 1) / kSparseMoeAdapterTile;
}

void launch_d3_adapter(const Tensor& x, const PreparedSparseMoeWeights& weights,
                       const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                       const LoraBank* adapters, const int* adapter_slot) {
    if constexpr (kAdapterGroupedCodecs<AdapterGateUpCodec, AdapterDownCodec>) {
        const std::int32_t tokens = x.ne[1];
        const std::int32_t paths  = tokens * kTopK;
        auto* groups              = static_cast<int*>(workspace.adapter_groups.data);
        sparse_moe_adapter_groups_kernel<<<1, 1024, 0, stream>>>(
            static_cast<const int*>(workspace.ids.data), paths, groups);
        CUDA_CHECK(cudaGetLastError());
        const auto* input = static_cast<const __nv_bfloat16*>(x.data);
        auto* act         = static_cast<float*>(workspace.scratch.data);
        const auto* low   = static_cast<const float*>(workspace.lora_low.data);
        sparse_moe_d3_adapter_kernel<AdapterGateUpCodec, false>
            <<<dim3(kIntermediate / kAdapterWarps, adapter_routed_tiles(paths)),
               kAdapterWarps * 32, 0, stream>>>(
                input, groups, paths, tokens,
                static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata),
                static_cast<const std::uint8_t*>(weights.routed_gate_up.scales),
                weights.routed_gate_up_scale, act, adapters, adapter_slot, low, workspace.slot_stride);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (kHasShared) {
            sparse_moe_d3_adapter_kernel<W8Codec, true>
                <<<dim3(kIntermediate / kAdapterWarps, adapter_shared_tiles(tokens)), kAdapterWarps * 32,
                   0, stream>>>(input, groups, paths, tokens,
                                static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata),
                                static_cast<const std::uint8_t*>(weights.shared_gate_up.scales), nullptr,
                                act, adapters, adapter_slot, low, workspace.slot_stride);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        (void)x; (void)weights; (void)workspace; (void)stream; (void)adapters; (void)adapter_slot;
        throw std::logic_error("sparse_moe: no expert-major adapter kernels for this geometry");
    }
}

void launch_d4_adapter(const PreparedSparseMoeWeights& weights, Tensor& destination,
                       const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                       const LoraBank* adapters, const int* adapter_slot) {
    if constexpr (kAdapterGroupedCodecs<AdapterGateUpCodec, AdapterDownCodec>) {
        const std::int32_t tokens = destination.ne[1];
        const std::int32_t paths  = tokens * kTopK;
        const auto* groups        = static_cast<const int*>(workspace.adapter_groups.data);
        const auto* alpha         = static_cast<const float*>(workspace.alpha.data);
        const auto* shared_scale  = static_cast<const float*>(workspace.shared_scale.data);
        const auto* act           = static_cast<const float*>(workspace.scratch.data);
        const auto* low           = static_cast<const float*>(workspace.lora_low.data);
        auto* partials            = static_cast<float*>(workspace.adapter_partials.data);
        constexpr int kRowBlocks  = kHidden / (kAdapterWarps * kD4Rows);
        sparse_moe_d4_adapter_kernel<AdapterDownCodec, false>
            <<<dim3(kRowBlocks, adapter_routed_tiles(paths)), kAdapterWarps * 32, 0,
               stream>>>(groups, paths, tokens, alpha, shared_scale, act,
                         static_cast<const std::uint8_t*>(weights.routed_down.qdata),
                         static_cast<const std::uint8_t*>(weights.routed_down.scales),
                         weights.routed_down_scale, partials, adapters, adapter_slot, low,
                         workspace.slot_stride);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (kHasShared) {
            sparse_moe_d4_adapter_kernel<W8Codec, true>
                <<<dim3(kRowBlocks, adapter_shared_tiles(tokens)), kAdapterWarps * 32, 0, stream>>>(
                    groups, paths, tokens, alpha, shared_scale, act,
                    static_cast<const std::uint8_t*>(weights.shared_down.qdata),
                    static_cast<const std::uint8_t*>(weights.shared_down.scales), nullptr, partials,
                    adapters, adapter_slot, low, workspace.slot_stride);
            CUDA_CHECK(cudaGetLastError());
        }
        sparse_moe_adapter_combine_kernel<<<dim3((kHidden + 255) / 256, tokens), 256, 0, stream>>>(
            partials, static_cast<__nv_bfloat16*>(destination.data));
        CUDA_CHECK(cudaGetLastError());
    } else {
        (void)weights; (void)destination; (void)workspace; (void)stream; (void)adapters; (void)adapter_slot;
        throw std::logic_error("sparse_moe: no expert-major adapter kernels for this geometry");
    }
}

void launch_d1(const Tensor& x, const Weight& router_shared_gate,
               const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream) {
    sparse_moe_d1_kernel<<<dim3(kRouterRows, x.ne[1]), kD1Warps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(router_shared_gate.qdata),
        static_cast<float*>(workspace.scratch.data));
    CUDA_CHECK(cudaGetLastError());
}

template <class Codec>
void launch_d3_dependent_codec(const Tensor& x, const PreparedSparseMoeWeights& weights,
                               const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                               const LoraBank* adapters = nullptr, const int* adapter_slot = nullptr) {
    const auto* input         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ids           = static_cast<const int*>(workspace.ids.data);
    auto* act                 = static_cast<float*>(workspace.scratch.data);
    const auto* routed_codes  = static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata);
    const auto* routed_high   = static_cast<const std::uint8_t*>(weights.routed_gate_up.qhigh);
    const auto* routed_scales = static_cast<const std::uint8_t*>(weights.routed_gate_up.scales);
    const auto* shared_codes  = weights.shared_output.data ? nullptr : static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata);
    const auto* shared_scales = static_cast<const std::uint8_t*>(weights.shared_gate_up.scales);
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(kIntermediate, x.ne[1]), dim3(kPaths * 32), 0, stream},
        sparse_moe_d3_nine_warp_kernel<Codec>,
        input, ids, routed_codes, routed_high, routed_scales, weights.slot_of_expert,
        weights.routed_gate_up_scale, shared_codes, shared_scales, act,
        adapters, adapter_slot, static_cast<const float*>(workspace.lora_low.data), workspace.slot_stride,
        weights.shared_output.data != nullptr));
}

// How long the routed expert kernels run (SUROGATE_SERVE_D3_PROBE=1). This is the whole of
// the work that could ever be overlapped with an expert miss-gather: everything earlier in the
// layer feeds the routing the gather depends on. Measuring it sizes that idea before anyone
// builds it.
struct D3Probe {
    static constexpr int kRing = 16;
    bool enabled = std::getenv("SUROGATE_SERVE_D3_PROBE") != nullptr;
    bool ready   = false;
    int slot     = 0;
    bool pending[kRing]{};
    cudaEvent_t before[kRing]{};
    cudaEvent_t after[kRing]{};
    double ms      = 0.0;
    long long runs = 0;
    long long reported = 0;

    void begin(cudaStream_t stream) {
        if (!enabled) { return; }
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone) {
            enabled = false;
            return;
        }
        if (!ready) {
            ready = true;
            for (int i = 0; i < kRing; ++i) {
                CUDA_CHECK(cudaEventCreate(&before[i]));
                CUDA_CHECK(cudaEventCreate(&after[i]));
            }
        }
        if (pending[slot]) {
            CUDA_CHECK(cudaEventSynchronize(after[slot]));
            float dt = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&dt, before[slot], after[slot]));
            ms += static_cast<double>(dt);
            ++runs;
            pending[slot] = false;
        }
        CUDA_CHECK(cudaEventRecord(before[slot], stream));
    }
    void end(cudaStream_t stream) {
        if (!enabled || !ready) { return; }
        CUDA_CHECK(cudaEventRecord(after[slot], stream));
        pending[slot] = true;
        slot          = (slot + 1) % kRing;
        if (runs >= reported + 512 && runs > 0) {
            reported = runs;
            std::fprintf(stderr,
                         "sparse_moe: routed expert kernels %.3f ms over %lld layers "
                         "(mean %.4f ms/layer)\n",
                         ms, runs, ms / static_cast<double>(runs));
        }
    }
};

inline D3Probe& d3_probe() {
    static D3Probe probe;
    return probe;
}

void launch_d2_d3(const Tensor& x, const PreparedSparseMoeWeights& weights, Tensor& destination,
                  const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                  const SparseMoeRoundHook* hook,
                  const LoraBank* adapters = nullptr, const int* adapter_slot = nullptr,
                  bool grouped = false) {
    const auto* scores = static_cast<const float*>(workspace.scratch.data);
    auto* ids          = static_cast<int*>(workspace.ids.data);
    auto* alpha        = static_cast<float*>(workspace.alpha.data);
    auto* shared_scale = static_cast<float*>(workspace.shared_scale.data);
    sparse_moe_d2_warp_kernel<<<dim3(1, x.ne[1]), 32, 0, stream>>>(scores, ids, alpha, shared_scale,
                                                   weights.router_bias,
                                                   weights.per_expert_scale);
    CUDA_CHECK(cudaGetLastError());
    // The round hook sees the final ids before the expert kernels; its launches sit between
    // D2 and D3 on the stream, so D3's programmatic wait resolves against them.
    if (hook != nullptr && hook->resolve != nullptr) {
        hook->resolve(hook->context, workspace.ids, workspace.alpha, x, destination, stream);
    }
    // Routing capture reads the final ids (after any correction resolve made above).
    if (hook != nullptr && hook->capture != nullptr) {
        hook->capture(hook->capture_context, workspace.ids, hook->capture_base,
                      static_cast<std::int32_t>(x.ne[1]), stream);
    }

    if (adapters) {
        moe_lora_low_kernel<<<dim3(moe_lora_rank_rows(workspace), 2 * kPaths, x.ne[1]), 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), nullptr, ids, adapters, adapter_slot,
            static_cast<float*>(workspace.lora_low.data), false, workspace.slot_stride, kDecodeScratch);
        CUDA_CHECK(cudaGetLastError());
    }
    if (grouped) {
        launch_d3_adapter(x, weights, workspace, stream, adapters, adapter_slot);
        return;
    }
    d3_probe().begin(stream);
    switch (weights.routed_gate_up.qtype) {
    case QType::Q4G64_F16S:
        launch_d3_dependent_codec<Q4Codec>(x, weights, workspace, stream, adapters, adapter_slot);
        break;
    case QType::W8G32_F16S:
        launch_d3_dependent_codec<W8Codec>(x, weights, workspace, stream, adapters, adapter_slot);
        break;
    case QType::NVFP4:
        launch_d3_dependent_codec<Nvfp4CodecFor<kHidden / 16>>(x, weights, workspace, stream, adapters, adapter_slot);
        break;
    case QType::FP8_E4M3FN_BLK128_F32S:
        if constexpr (kFp8BlockGeometry) {
            launch_d3_dependent_codec<Fp8GateUpCodec>(x, weights, workspace, stream, adapters, adapter_slot);
            break;
        }
        throw std::invalid_argument("sparse_moe: block-FP8 D3 needs 128-aligned widths");
#define SINFER_D3_DEP(NAME)                                                                        \
    case QType::NAME:                                                                              \
        launch_d3_dependent_codec<ggml::GgmlMoeCodec<ggml::GgmlType::NAME>>(x, weights, workspace,  \
                                                                            stream, adapters, adapter_slot); \
        break;
        SINFER_GGML_FOR_EACH_TYPE(SINFER_D3_DEP)
#undef SINFER_D3_DEP
    default:
        throw std::invalid_argument("sparse_moe: unsupported D3 codec");
    }
    d3_probe().end(stream);
}

template <class Codec>
void require_d4_codec_geometry() {
    // The packed D4 loop bounds its last warp step, so any group count works.
}

template <class Codec>
void launch_d4_dependent_codec(const PreparedSparseMoeWeights& weights, Tensor& destination,
                               const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                               const LoraBank* adapters = nullptr, const int* adapter_slot = nullptr) {
    require_d4_codec_geometry<Codec>();
    const auto* ids           = static_cast<const int*>(workspace.ids.data);
    const auto* alpha         = static_cast<const float*>(workspace.alpha.data);
    const auto* shared_scale  = static_cast<const float*>(workspace.shared_scale.data);
    const auto* act           = static_cast<const float*>(workspace.scratch.data);
    const auto* routed_codes  = static_cast<const std::uint8_t*>(weights.routed_down.qdata);
    const auto* routed_high   = static_cast<const std::uint8_t*>(weights.routed_down.qhigh);
    const auto* routed_scales = static_cast<const std::uint8_t*>(weights.routed_down.scales);
    const auto* shared_codes  = static_cast<const std::uint8_t*>(weights.shared_down.qdata);
    const auto* shared_scales = static_cast<const std::uint8_t*>(weights.shared_down.scales);
    auto* output              = static_cast<__nv_bfloat16*>(destination.data);
    // Output rows one warp carries for a single token. A warp re-reads its path's activation
    // slice once per row it owns, and a block pays its barrier and epilogue once per block, so
    // short rows want several per warp: four at FFN 512 was 12 % off D4, one at FFN 2048
    // was the best of the three there. Measured on a 5090, cold, over Q4_K/Q5_K/Q6_K.
    static_assert(kHidden % kD4Rows == 0);
    CUDA_CHECK(pdl::launch_dependent({dim3(kHidden / kD4Rows, destination.ne[1]), dim3(kPaths * 32), 0, stream},
                                     sparse_moe_d4_nine_warp_kernel<Codec, kD4Rows>, ids, alpha,
                                     shared_scale, act, routed_codes, routed_high, routed_scales,
                                     weights.slot_of_expert, weights.routed_down_scale,
                                     shared_codes, shared_scales, static_cast<const __nv_bfloat16*>(weights.shared_output.data),
                                     output, adapters, adapter_slot,
                                     static_cast<const float*>(workspace.lora_low.data), workspace.slot_stride));
}

void launch_d4_dependent(const PreparedSparseMoeWeights& weights, Tensor& destination,
                         const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                               const LoraBank* adapters = nullptr, const int* adapter_slot = nullptr) {
    switch (weights.routed_down.qtype) {
    case QType::Q5G64_F16S:
        launch_d4_dependent_codec<Q5Codec>(weights, destination, workspace, stream, adapters, adapter_slot);
        return;
    case QType::Q6G64_F16S:
        launch_d4_dependent_codec<Q6Codec>(weights, destination, workspace, stream, adapters, adapter_slot);
        return;
#define SINFER_D4_DEP(NAME)                                                                        \
    case QType::NAME:                                                                              \
        launch_d4_dependent_codec<ggml::GgmlMoeCodec<ggml::GgmlType::NAME>>(weights, destination,   \
                                                                            workspace, stream, adapters, adapter_slot);     \
        return;
        SINFER_GGML_FOR_EACH_TYPE(SINFER_D4_DEP)
#undef SINFER_D4_DEP
    case QType::W8G32_F16S:
        launch_d4_dependent_codec<W8Codec>(weights, destination, workspace, stream, adapters, adapter_slot);
        return;
    case QType::NVFP4:
        launch_d4_dependent_codec<Nvfp4CodecFor<kIntermediate / 16>>(weights, destination,
                                                                     workspace, stream, adapters, adapter_slot);
        return;
    case QType::FP8_E4M3FN_BLK128_F32S:
        if constexpr (kFp8BlockGeometry) {
            launch_d4_dependent_codec<Fp8DownCodec>(weights, destination, workspace, stream, adapters,
                                                    adapter_slot);
            return;
        }
        throw std::invalid_argument("sparse_moe: block-FP8 D4 needs 128-aligned widths");
    default:
        throw std::invalid_argument("sparse_moe: unsupported D4 codec");
    }
}

// A small-T adapter round (SparseMoeRoutedAdapters::small_t_low set), else nullptr.
inline const SparseMoeRoutedAdapters* small_t_adapters(const PreparedSparseMoeWeights& weights) {
    const SparseMoeRoutedAdapters& adapters = weights.routed_adapters;
    return adapters.banks != nullptr && adapters.small_t_low != nullptr ? &adapters : nullptr;
}

inline unsigned small_t_lora_rank_rows(const SparseMoeRoutedAdapters& adapters) {
    return static_cast<unsigned>(std::clamp(adapters.rank, 1, kMoeLoraMaxRank));
}

template <class Codec, int PathsPerBlock, bool Adaptive>
void launch_d3_small_t_paths(const Tensor& x, const PreparedSparseMoeWeights& weights, const int* token_ids,
                             float* token_activations, std::int32_t tokens, cudaStream_t stream,
                             const int* adaptive_route_jobs) {
    constexpr int kPathBlocks = kPaths / PathsPerBlock;
    const SparseMoeRoutedAdapters* adapters = small_t_adapters(weights);
    const auto* input         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* routed_codes  = static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata);
    const auto* routed_high   = static_cast<const std::uint8_t*>(weights.routed_gate_up.qhigh);
    const auto* routed_scales = static_cast<const std::uint8_t*>(weights.routed_gate_up.scales);
    const auto* shared_codes  = weights.shared_output.data ? nullptr : static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata);
    const auto* shared_scales = static_cast<const std::uint8_t*>(weights.shared_gate_up.scales);
    if constexpr (Adaptive) {
        if (adapters != nullptr) { throw std::logic_error("sparse_moe: an adaptive small-T round carries no adapter"); }
        sparse_moe_d3_path_tiled_kernel<Codec, PathsPerBlock, true>
            <<<kAdaptiveD3Blocks, PathsPerBlock * 32, 0, stream>>>(
                input, token_ids, routed_codes, routed_high, routed_scales,
                weights.slot_of_expert, weights.routed_gate_up_scale, shared_codes, shared_scales,
                token_activations, tokens, adaptive_route_jobs, nullptr, nullptr, nullptr, 0);
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(kIntermediate, tokens * kPathBlocks), dim3(PathsPerBlock * 32), 0, stream},
            sparse_moe_d3_path_tiled_kernel<Codec, PathsPerBlock, false>, input, token_ids,
            routed_codes, routed_high, routed_scales, weights.slot_of_expert,
            weights.routed_gate_up_scale, shared_codes, shared_scales, token_activations, tokens,
            static_cast<const int*>(nullptr), adapters ? adapters->banks : nullptr,
            adapters ? adapters->slots : nullptr, static_cast<const float*>(adapters ? adapters->small_t_low : nullptr),
            adapters ? adapters->slot_stride : 0));
    }
}

template <class Codec, bool Adaptive>
void launch_d3_small_t_codec(const Tensor& x, const PreparedSparseMoeWeights& weights, const int* token_ids,
                             float* token_activations, std::int32_t tokens,
                             SparseMoeSmallTD3Schedule schedule, cudaStream_t stream,
                             const int* adaptive_route_jobs) {
    switch (schedule) {
    case SparseMoeSmallTD3Schedule::Paths1:
        launch_d3_small_t_paths<Codec, 1, Adaptive>(x, weights, token_ids, token_activations,
                                                    tokens, stream, adaptive_route_jobs);
        return;
    case SparseMoeSmallTD3Schedule::Paths3:
        // Three paths per CTA needs the path count divisible by three; otherwise every path
        // of the token shares one CTA.
        if constexpr (kPaths % 3 == 0) {
            launch_d3_small_t_paths<Codec, 3, Adaptive>(x, weights, token_ids,
                                                        token_activations, tokens, stream,
                                                        adaptive_route_jobs);
        } else {
            launch_d3_small_t_paths<Codec, kPaths, Adaptive>(x, weights, token_ids,
                                                                token_activations, tokens,
                                                                stream, adaptive_route_jobs);
        }
        return;
    case SparseMoeSmallTD3Schedule::PathsAll:
        launch_d3_small_t_paths<Codec, kPaths, Adaptive>(x, weights, token_ids,
                                                            token_activations, tokens, stream,
                                                            adaptive_route_jobs);
        return;
    }
    throw std::logic_error("sparse_moe: unknown small-T D3 schedule");
}

template <class Codec, int Rows, bool Adaptive>
void launch_d4_small_t_rows(const PreparedSparseMoeWeights& weights, Tensor& destination,
                            const int* token_ids, const float* token_alpha,
                            const float* shared_scale, const float* token_activations,
                            std::int32_t tokens, cudaStream_t stream,
                            const int* adaptive_route_jobs) {
    require_d4_codec_geometry<Codec>();
    const SparseMoeRoutedAdapters* adapters = Adaptive ? nullptr : small_t_adapters(weights);
    const dim3 grid = Adaptive ? dim3(kAdaptiveD4Blocks) : dim3(kHidden / Rows, tokens);
    sparse_moe_d4_token_kernel<Codec, Rows, Adaptive><<<grid, kPaths * 32, 0, stream>>>(
        token_ids, token_alpha, shared_scale, token_activations,
        static_cast<const std::uint8_t*>(weights.routed_down.qdata),
        static_cast<const std::uint8_t*>(weights.routed_down.qhigh),
        static_cast<const std::uint8_t*>(weights.routed_down.scales), weights.slot_of_expert,
        weights.routed_down_scale, static_cast<const std::uint8_t*>(weights.shared_down.qdata),
        static_cast<const std::uint8_t*>(weights.shared_down.scales),
        static_cast<const __nv_bfloat16*>(weights.shared_output.data),
        static_cast<__nv_bfloat16*>(destination.data), tokens, adaptive_route_jobs,
        adapters ? adapters->banks : nullptr, adapters ? adapters->slots : nullptr,
        adapters ? adapters->small_t_low : nullptr, adapters ? adapters->slot_stride : 0);
    CUDA_CHECK(cudaGetLastError());
}

template <class Codec, bool Adaptive>
void launch_d4_small_t_codec(const PreparedSparseMoeWeights& weights, Tensor& destination,
                             const int* token_ids, const float* token_alpha,
                             const float* shared_scale, const float* token_activations,
                             std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                             cudaStream_t stream, const int* adaptive_route_jobs) {
    switch (schedule) {
    case SparseMoeSmallTD4Schedule::Rows1:
        launch_d4_small_t_rows<Codec, 1, Adaptive>(weights, destination, token_ids, token_alpha,
                                                   shared_scale, token_activations, tokens, stream,
                                                   adaptive_route_jobs);
        return;
    case SparseMoeSmallTD4Schedule::Rows2:
        launch_d4_small_t_rows<Codec, 2, Adaptive>(weights, destination, token_ids, token_alpha,
                                                   shared_scale, token_activations, tokens, stream,
                                                   adaptive_route_jobs);
        return;
    case SparseMoeSmallTD4Schedule::Rows4:
        launch_d4_small_t_rows<Codec, 4, Adaptive>(weights, destination, token_ids, token_alpha,
                                                   shared_scale, token_activations, tokens, stream,
                                                   adaptive_route_jobs);
        return;
    }
    throw std::logic_error("sparse_moe: unknown small-T D4 schedule");
}

template <class Codec, int Rows>
void launch_d3_expert(const Tensor& x, const PreparedSparseMoeWeights& weights, const int* groups,
                      std::int32_t paths, float* token_activations, cudaStream_t stream) {
    const dim3 grid(kIntermediate / Rows, std::min<std::int32_t>(paths, kExperts));
    sparse_moe_d3_expert_kernel<Codec, Rows><<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), groups, paths,
        static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata),
        static_cast<const std::uint8_t*>(weights.routed_gate_up.qhigh),
        static_cast<const std::uint8_t*>(weights.routed_gate_up.scales), weights.routed_gate_up_scale,
        token_activations);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void decode_launch_d4_small_t(const PreparedSparseMoeWeights& weights, Tensor& destination,
                              const int* token_ids, const float* token_alpha,
                              const float* shared_scale, const float* token_activations,
                              std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                              cudaStream_t stream, const int* adaptive_route_jobs);

// The expert-major small-T round (see sparse_moe_expert_groups_kernel) for a GGML routed pair with
// no expert slot pool and the shared expert, where there is one, already computed; false when the
// round does not qualify and the per-path kernels must run.
bool decode_launch_expert_major(const Tensor& x, const PreparedSparseMoeWeights& weights,
                                Tensor& destination, const int* token_ids, const float* token_alpha,
                                const float* shared_scale, float* token_activations, int* groups,
                                std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                                cudaStream_t stream) {
    if (tokens < 2 || weights.slot_of_expert != nullptr || groups == nullptr ||
        !ggml::is_ggml_qtype(weights.routed_gate_up.qtype) ||
        !ggml::is_ggml_qtype(weights.routed_down.qtype)) {
        return false;
    }
    if constexpr (kHasShared) {
        if (weights.shared_output.data == nullptr) { return false; }
    }
    if constexpr (kHidden % (4 * 8) != 0 || kIntermediate % 8 != 0) {
        return false;
    } else {
    const std::int32_t paths = tokens * kTopK;
    sparse_moe_expert_groups_kernel<<<1, 512, 0, stream>>>(token_ids, paths, groups);
    CUDA_CHECK(cudaGetLastError());
    bool launched = false;
    switch (weights.routed_gate_up.qtype) {
#define SINFER_D3_EXPERT(NAME)                                                                      \
    case QType::NAME:                                                                               \
        launch_d3_expert<ggml::GgmlMoeCodec<ggml::GgmlType::NAME>, 8>(x, weights, groups, paths,    \
                                                                      token_activations, stream);   \
        launched = true;                                                                            \
        break;
        SINFER_GGML_FOR_EACH_TYPE(SINFER_D3_EXPERT)
#undef SINFER_D3_EXPERT
    default: break;
    }
    if (!launched) { throw std::logic_error("sparse_moe: expert-major gate/up codec mismatch"); }
    // The down projection stays per (token, path) (sparse_moe_d4_token_kernel): S25 measured the
    // expert-major down kernel slower than it (468 against 426 us a layer at 16 tokens), while
    // the expert-major gate/up took the per-path one's 793 to 537. It reads the activations the
    // gate/up wrote, in the per-path kernels' layout, and sums the paths in the same order.
    decode_launch_d4_small_t(weights, destination, token_ids, token_alpha, shared_scale,
                             token_activations, tokens, schedule, stream, nullptr);
    return true;
    }
}

// SUROGATE_SERVE_MOE_ROUTE_STATS=<seconds>: how many distinct experts a small-T round's paths
// name, against the paths themselves, by round width -- what an expert-major round would read
// once where the per-path kernels read each path's weights. The counting kernel is recorded into
// captured decode graphs like any other, so replays count too; the totals (cumulative) print to
// stderr from an eager round at most every that many seconds. Off (and free) unless set.
// Static device memory: no allocation, which a first call inside a graph capture could not make.
__device__ unsigned long long g_route_stats[64 * 3];

__global__ void sparse_moe_route_stats_kernel(const int* __restrict__ token_ids, int tokens) {
    unsigned long long* counters = g_route_stats;
    constexpr int kWords = (kExperts + 31) / 32;
    __shared__ unsigned seen[kWords];
    for (int i = static_cast<int>(threadIdx.x); i < kWords; i += static_cast<int>(blockDim.x)) {
        seen[i] = 0u;
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < tokens * kTopK; i += static_cast<int>(blockDim.x)) {
        const int expert = token_ids[i];
        if (expert >= 0 && expert < kExperts) { atomicOr(&seen[expert >> 5], 1u << (expert & 31)); }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int distinct = 0;
        for (int i = 0; i < kWords; ++i) { distinct += __popc(seen[i]); }
        const int bucket = tokens < 63 ? tokens : 63;
        atomicAdd(&counters[bucket * 3 + 0], 1ull);
        atomicAdd(&counters[bucket * 3 + 1], static_cast<unsigned long long>(distinct));
        atomicAdd(&counters[bucket * 3 + 2], static_cast<unsigned long long>(tokens) * kTopK);
    }
}

inline void sparse_moe_route_stats(const int* token_ids, std::int32_t tokens, cudaStream_t stream) {
    static const long every = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_MOE_ROUTE_STATS");
        return raw != nullptr ? std::strtol(raw, nullptr, 10) : 0L;
    }();
    if (every <= 0 || tokens <= 0) { return; }
    sparse_moe_route_stats_kernel<<<1, 256, 0, stream>>>(token_ids, tokens);
    CUDA_CHECK(cudaGetLastError());
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) { return; }
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(every)) { return; }
    last = now;
    unsigned long long host[64 * 3];
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpyFromSymbol(host, g_route_stats, sizeof(host)));
    for (int t = 1; t < 64; ++t) {
        const unsigned long long rounds = host[t * 3];
        if (rounds == 0) { continue; }
        std::fprintf(stderr, "moe route stats: width %d%s rounds %llu distinct/round %.1f paths/round %.1f\n",
                     t, t == 63 ? "+" : "", rounds, static_cast<double>(host[t * 3 + 1]) / rounds,
                     static_cast<double>(host[t * 3 + 2]) / rounds);
    }
}

void decode_launch_d3_small_t(const Tensor& x, const PreparedSparseMoeWeights& weights,
                              const int* token_ids, float* token_activations, std::int32_t tokens,
                              SparseMoeSmallTD3Schedule schedule, cudaStream_t stream,
                              const int* adaptive_route_jobs) {
    if (adaptive_route_jobs == nullptr) { sparse_moe_route_stats(token_ids, tokens, stream); }
    if (const SparseMoeRoutedAdapters* adapters = small_t_adapters(weights)) {
        // A small-T adapter round: the gate/up low-rank inputs, as launch_d2_d3 takes them.
        if (adaptive_route_jobs != nullptr) {
            throw std::logic_error("sparse_moe: an adaptive small-T round carries no adapter");
        }
        moe_lora_low_kernel<<<dim3(small_t_lora_rank_rows(*adapters), 2 * kPaths, tokens), 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), nullptr, token_ids, adapters->banks, adapters->slots,
            adapters->small_t_low, false, adapters->slot_stride, 0);
        CUDA_CHECK(cudaGetLastError());
    }
    switch (weights.routed_gate_up.qtype) {
    case QType::Q4G64_F16S:
        if (adaptive_route_jobs == nullptr) {
            launch_d3_small_t_codec<Q4Codec, false>(x, weights, token_ids, token_activations,
                                                    tokens, schedule, stream, nullptr);
        } else {
            launch_d3_small_t_codec<Q4Codec, true>(x, weights, token_ids, token_activations, tokens,
                                                   schedule, stream, adaptive_route_jobs);
        }
        return;
    case QType::W8G32_F16S:
        launch_d3_small_t_codec<W8Codec, false>(x, weights, token_ids, token_activations, tokens,
                                                schedule, stream, nullptr);
        return;
    case QType::FP8_E4M3FN_BLK128_F32S:
        if constexpr (kFp8BlockGeometry) {
            launch_d3_small_t_codec<Fp8GateUpCodec, false>(x, weights, token_ids, token_activations,
                                                           tokens, schedule, stream, nullptr);
            return;
        }
        throw std::invalid_argument("sparse_moe: block-FP8 small-T D3 needs 128-aligned widths");
#define SINFER_D3_SMALL(NAME)                                                                      \
    case QType::NAME:                                                                              \
        launch_d3_small_t_codec<ggml::GgmlMoeCodec<ggml::GgmlType::NAME>, false>(                  \
            x, weights, token_ids, token_activations, tokens, schedule, stream, nullptr);           \
        return;
        SINFER_GGML_FOR_EACH_TYPE(SINFER_D3_SMALL)
#undef SINFER_D3_SMALL
    case QType::NVFP4:
        if (adaptive_route_jobs == nullptr) {
            launch_d3_small_t_codec<Nvfp4CodecFor<kHidden / 16>, false>(
                x, weights, token_ids, token_activations, tokens, schedule, stream, nullptr);
        } else {
            launch_d3_small_t_codec<Nvfp4CodecFor<kHidden / 16>, true>(
                x, weights, token_ids, token_activations, tokens, schedule, stream,
                adaptive_route_jobs);
        }
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported small-T D3 codec");
    }
}

void decode_launch_d4_small_t(const PreparedSparseMoeWeights& weights, Tensor& destination,
                              const int* token_ids, const float* token_alpha,
                              const float* shared_scale, const float* token_activations,
                              std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                              cudaStream_t stream, const int* adaptive_route_jobs) {
    if (const SparseMoeRoutedAdapters* adapters = small_t_adapters(weights)) {
        // As D3: an adaptive round would drop the down deltas, so it never carries an adapter.
        if (adaptive_route_jobs != nullptr) {
            throw std::logic_error("sparse_moe: an adaptive small-T round carries no adapter");
        }
        // The down projection's low-rank inputs from the round's activations (decode_launch's).
        moe_lora_low_kernel<<<dim3(small_t_lora_rank_rows(*adapters), kPaths, tokens), 32, 0, stream>>>(
            nullptr, token_activations, token_ids, adapters->banks, adapters->slots, adapters->small_t_low,
            true, adapters->slot_stride, kPaths * kIntermediate);
        CUDA_CHECK(cudaGetLastError());
    }
    switch (weights.routed_down.qtype) {
    case QType::Q5G64_F16S:
        if (adaptive_route_jobs == nullptr) {
            launch_d4_small_t_codec<Q5Codec, false>(weights, destination, token_ids, token_alpha,
                                                    shared_scale, token_activations, tokens,
                                                    schedule, stream, nullptr);
        } else {
            launch_d4_small_t_codec<Q5Codec, true>(weights, destination, token_ids, token_alpha,
                                                   shared_scale, token_activations, tokens,
                                                   schedule, stream, adaptive_route_jobs);
        }
        return;
    case QType::Q6G64_F16S:
        if (adaptive_route_jobs == nullptr) {
            launch_d4_small_t_codec<Q6Codec, false>(weights, destination, token_ids, token_alpha,
                                                    shared_scale, token_activations, tokens,
                                                    schedule, stream, nullptr);
        } else {
            launch_d4_small_t_codec<Q6Codec, true>(weights, destination, token_ids, token_alpha,
                                                   shared_scale, token_activations, tokens,
                                                   schedule, stream, adaptive_route_jobs);
        }
        return;
    case QType::W8G32_F16S:
        launch_d4_small_t_codec<W8Codec, false>(weights, destination, token_ids, token_alpha,
                                                shared_scale, token_activations, tokens, schedule,
                                                stream, nullptr);
        return;
    case QType::FP8_E4M3FN_BLK128_F32S:
        if constexpr (kFp8BlockGeometry) {
            launch_d4_small_t_codec<Fp8DownCodec, false>(weights, destination, token_ids, token_alpha,
                                                         shared_scale, token_activations, tokens,
                                                         schedule, stream, nullptr);
            return;
        }
        throw std::invalid_argument("sparse_moe: block-FP8 small-T D4 needs 128-aligned widths");
#define SINFER_D4_SMALL(NAME)                                                                      \
    case QType::NAME:                                                                              \
        launch_d4_small_t_codec<ggml::GgmlMoeCodec<ggml::GgmlType::NAME>, false>(                  \
            weights, destination, token_ids, token_alpha, shared_scale, token_activations, tokens,  \
            schedule, stream, nullptr);                                                             \
        return;
        SINFER_GGML_FOR_EACH_TYPE(SINFER_D4_SMALL)
#undef SINFER_D4_SMALL
    case QType::NVFP4:
        if (adaptive_route_jobs == nullptr) {
            launch_d4_small_t_codec<Nvfp4CodecFor<kIntermediate / 16>, false>(
                weights, destination, token_ids, token_alpha, shared_scale, token_activations,
                tokens, schedule, stream, nullptr);
        } else {
            launch_d4_small_t_codec<Nvfp4CodecFor<kIntermediate / 16>, true>(
                weights, destination, token_ids, token_alpha, shared_scale, token_activations,
                tokens, schedule, stream, adaptive_route_jobs);
        }
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported small-T D4 codec");
    }
}

// Every mixture here but Gemma 4 projects the router and the experts from the same tokens, and
// passes the same tensor twice. Gemma 4 does not: its router reads the post-attention residual
// normalised with no weight and scaled by a learned per-channel vector, its experts the same
// residual through `pre_feedforward_layernorm_2`. Two projections of one token.
void decode_launch(const Tensor& x, const Tensor& router_x, const PreparedSparseMoeWeights& weights,
                   Tensor& destination, const SparseMoeDecodeWorkspace& workspace,
                   cudaStream_t stream, const SparseMoeRoundHook* hook,
                   const LoraBank* adapters, const int* adapter_slot) {
    launch_d1(router_x, weights.router_shared_gate, workspace, stream);
    const bool grouped = adapter_grouped(x, weights, workspace, adapters);
    if (grouped) {
        moe_lora_router_low_kernel<<<dim3(moe_lora_rank_rows(workspace), 2, x.ne[1]), 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(router_x.data), adapters, adapter_slot,
            static_cast<float*>(workspace.lora_low.data), workspace.slot_stride);
        CUDA_CHECK(cudaGetLastError());
        moe_lora_router_apply_kernel<<<dim3((kRouterRows + 127) / 128, x.ne[1]), 128, 0, stream>>>(
            adapters, adapter_slot, static_cast<const float*>(workspace.lora_low.data),
            static_cast<float*>(workspace.scratch.data), workspace.slot_stride);
        CUDA_CHECK(cudaGetLastError());
    } else if (adapters) {
        moe_lora_router_kernel<<<dim3(kRouterRows, x.ne[1]), 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(router_x.data), adapters, adapter_slot,
            static_cast<float*>(workspace.scratch.data), workspace.slot_stride);
        CUDA_CHECK(cudaGetLastError());
    }
    launch_d2_d3(x, weights, destination, workspace, stream, hook, adapters, adapter_slot, grouped);
    if (adapters) {
        moe_lora_low_kernel<<<dim3(moe_lora_rank_rows(workspace), kPaths, x.ne[1]), 32, 0, stream>>>(
            nullptr, static_cast<const float*>(workspace.scratch.data),
            static_cast<const int*>(workspace.ids.data), adapters, adapter_slot,
            static_cast<float*>(workspace.lora_low.data), true, workspace.slot_stride, kDecodeScratch);
        CUDA_CHECK(cudaGetLastError());
    }
    if (grouped) {
        launch_d4_adapter(weights, destination, workspace, stream, adapters, adapter_slot);
        return;
    }
    launch_d4_dependent(weights, destination, workspace, stream, adapters, adapter_slot);
}
