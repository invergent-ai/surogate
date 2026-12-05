#pragma once

// Packed FP4 K/V cache rows (`--kv-cache-dtype fp4`), for checkpoints trained to read their K/V
// after an FP4 round trip (geometry.kv_fp4_round_trip; api/ops/kv_fp4_round_trip.h).
//
// A cache row -- one token's values of one KV head, D of them -- is D/2 bytes of E2M1 codes (two a
// byte, value 2j in the low nibble of byte j) followed by D/16 bytes of E4M3 scales, one per block
// of 16 values: 144 bytes for a 256-wide head instead of 512. The plane keeps the BF16 plane's
// page / head / slot order, rows of kGqaKvFp4RowBytes<D> bytes in place of D values, so a kernel
// that addresses the BF16 plane by element offset (gqa_cache_index, paged_kv_element_offset)
// finds the row as offset / D and the column as offset % D.
//
// The values a cache receives have been through the round trip already: every block is E2M1
// values times one E4M3 scale. The encoder recovers such a pair EXACTLY (gqa_kv_fp4_encode16), so
// decoding returns the BF16 bits that were appended, and a kernel that widens the codes into its
// shared tiles computes what it computes over a BF16 cache of the same values.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace sinfer::ops {

/// The cache storage tag for packed FP4 rows (a kernel's CacheT). One byte, so a plane pointer
/// of this type is a byte pointer.
struct GqaKvFp4 {
    std::uint8_t byte;
};

template <typename T>
struct GqaKvIsFp4 {
    static constexpr bool value = false;
};
template <>
struct GqaKvIsFp4<GqaKvFp4> {
    static constexpr bool value = true;
};

inline constexpr int kGqaKvFp4Block = 16;

/// The geometries whose kernels are built over packed FP4 rows: the checkpoints trained with the
/// K/V FP4 round trip (Qwen4-35B-A3B: 16 query heads over 2 KV heads of 256, trunk and draft head).
/// Every other geometry refuses the cache by name rather than compiling kernels nobody serves.
template <typename Geometry>
inline constexpr bool kGqaKvFp4Served =
    Geometry::HeadDim == 256 && Geometry::QHeads == 16 && Geometry::KVHeads == 2;

template <typename Geometry>
[[noreturn]] inline void gqa_kv_fp4_refuse() {
    throw std::invalid_argument(
        "gqa_attention: a packed FP4 KV cache is served for 16 query heads over 2 KV heads of "
        "256, not " + std::to_string(Geometry::QHeads) + " over " +
        std::to_string(Geometry::KVHeads) + " of " + std::to_string(Geometry::HeadDim));
}

/// Bytes of one cache row of `D` values: the codes, then the block scales.
template <int D>
inline constexpr int kGqaKvFp4RowBytes = D / 2 + D / kGqaKvFp4Block;

__host__ __device__ constexpr std::int64_t gqa_kv_fp4_row_bytes(std::int64_t head_dim) {
    return head_dim / 2 + head_dim / kGqaKvFp4Block;
}

namespace fp4kv {

__host__ __device__ __forceinline__ float div_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

__host__ __device__ __forceinline__ float mul_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    volatile float product = a * b; // no contraction into a neighbouring add
    return product;
#endif
}

__host__ __device__ __forceinline__ float uint_as_float(std::uint32_t bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

/// Whether `x` carries the sign bit (-0 included).
__host__ __device__ __forceinline__ bool negative(float x) {
#ifdef __CUDA_ARCH__
    return (__float_as_uint(x) >> 31) != 0U;
#else
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits >> 31) != 0U;
#endif
}

/// An E2M1 code's value: bit 3 the sign, bits 0-2 the magnitude 0, 0.5, 1, 1.5, 2, 3, 4, 6. Code 8 is -0: the
/// round trip writes -0 for a negative value that rounds to zero, and the cache keeps that bit too.
__host__ __device__ __forceinline__ float e2m1(unsigned code) {
    const unsigned m = code & 7U;
    const std::uint32_t bits =
        m == 0U ? 0U
                : (m == 1U ? 0x3F000000U : ((((m >> 1) + 126U) << 23) | ((m & 1U) << 22)));
    return uint_as_float(bits | ((code & 8U) != 0U ? 0x80000000U : 0U));
}

/// The magnitude code of an exact E2M1 magnitude, or -1.
__host__ __device__ __forceinline__ int e2m1_magnitude_code(float m) {
    if (m == 0.0F) { return 0; }
    if (m == 0.5F) { return 1; }
    if (m == 1.0F) { return 2; }
    if (m == 1.5F) { return 3; }
    if (m == 2.0F) { return 4; }
    if (m == 3.0F) { return 5; }
    if (m == 4.0F) { return 6; }
    if (m == 6.0F) { return 7; }
    return -1;
}

__host__ __device__ __forceinline__ float e4m3(std::uint8_t byte) {
    __nv_fp8_e4m3 value;
    value.__x = byte;
    return static_cast<float>(value);
}

__host__ __device__ __forceinline__ std::uint8_t e4m3_code(float x) {
    return static_cast<std::uint8_t>(__nv_fp8_e4m3(x).__x); // round to nearest even, saturating
}

/// The largest E2M1 magnitude a block may hold, most likely first: 6, 4, 3, 2, 1.5, 1, 0.5.
__host__ __device__ __forceinline__ float largest_candidate(int c) {
    switch (c) {
    case 0: return 6.0F;
    case 1: return 4.0F;
    case 2: return 3.0F;
    case 3: return 2.0F;
    case 4: return 1.5F;
    case 5: return 1.0F;
    default: return 0.5F;
    }
}

/// The magnitude code of the E2M1 value nearest `q` (q >= 0; past 6 it is 6).
__host__ __device__ __forceinline__ int e2m1_nearest_code(float q) {
    // Midpoints 0.25 0.75 1.25 1.75 2.5 3.5 5 between 0 0.5 1 1.5 2 3 4 6.
    return (q > 0.25F) + (q > 0.75F) + (q > 1.25F) + (q > 1.75F) + (q > 2.5F) + (q > 3.5F) + (q > 5.0F);
}

/// Codes of `x` under scale `s`, if every value is an E2M1 value times `s` exactly.
///
/// `s` is always an E4M3 value here (the caller keeps only candidates that are), so for an E2M1
/// value v the product v * s is exact in FP32 (2 + 4 significant bits): a magnitude m is v * s
/// exactly iff mul_rn(v, s) == m, and then div_rn(m, s) == v. Each value's candidate v is
/// therefore taken as the E2M1 value nearest m * (1 / s) -- within a few ulps of m / s, far from
/// any midpoint when m / s is an E2M1 value -- and kept only if mul_rn(v, s) == m: the codes and
/// the verdict the exact quotient gave, without sixteen IEEE divisions (inside the decode
/// attention kernel, at its register budget, those cost ~60 us a call on a GB10).
__host__ __device__ __forceinline__ bool try_scale(const float (&x)[kGqaKvFp4Block], float s,
                                                   std::uint8_t (&codes)[kGqaKvFp4Block / 2]) {
#pragma unroll
    for (int i = 0; i < kGqaKvFp4Block / 2; ++i) { codes[i] = 0; }
    const float inverse = 1.0F / s;
#pragma unroll
    for (int i = 0; i < kGqaKvFp4Block; ++i) {
        const float magnitude = fabsf(x[i]);
        const int code        = e2m1_nearest_code(magnitude * inverse);
        if (code < 0 || mul_rn(e2m1(static_cast<unsigned>(code)), s) != magnitude) { return false; }
        const unsigned signed_code = static_cast<unsigned>(code) | (fp4kv::negative(x[i]) ? 8U : 0U);
        codes[i / 2] |= static_cast<std::uint8_t>(signed_code << (4 * (i & 1)));
    }
    return true;
}

} // namespace fp4kv

/**
 * One block of 16 values to E2M1 codes and an E4M3 scale.
 *
 * Values that came out of the K/V round trip (ops::kv_fp4_round_trip) are E2M1 values times the
 * block's E4M3 scale s, so the block's largest magnitude is q * s for q one of 6, 4, 3, 2, 1.5, 1,
 * 0.5 (6 except where the scale was clamped or subnormal). The scale taken is amax / q for the
 * first q of those that gives an E4M3 value under which every value of the block is an E2M1 value
 * exactly; the round trip's own scale is among the candidates, so such a scale always exists and
 * decoding gives back every value bit for bit, -0 included (a block holding a NaN decodes to
 * the canonical NaN, not its payload). A block of zeros is scale 0 and zero codes
 * (with the sign bit of a -0).
 *
 * Anything else (the round trip switched off) falls back to the round trip's own quantizer, which
 * then is a lossy cache; the serving layer refuses that configuration.
 */
__host__ __device__ __forceinline__ void gqa_kv_fp4_encode16(const float (&x)[kGqaKvFp4Block],
                                                             std::uint8_t (&codes)[kGqaKvFp4Block / 2],
                                                             std::uint8_t& scale_code) {
    float amax = 0.0F;
    bool nan   = false;
#pragma unroll
    for (int i = 0; i < kGqaKvFp4Block; ++i) {
        amax = fmaxf(amax, fabsf(x[i]));
        nan  = nan || x[i] != x[i];
    }
    if (nan) {
        // The round trip makes a block with a NaN all NaN: the E4M3 NaN scale decodes every code
        // of the block to NaN.
#pragma unroll
        for (int i = 0; i < kGqaKvFp4Block / 2; ++i) { codes[i] = 0; }
        scale_code = 0x7F;
        return;
    }
    if (amax == 0.0F) {
#pragma unroll
        for (int i = 0; i < kGqaKvFp4Block / 2; ++i) { codes[i] = 0; }
#pragma unroll
        for (int i = 0; i < kGqaKvFp4Block; ++i) {
            codes[i / 2] |= static_cast<std::uint8_t>((fp4kv::negative(x[i]) ? 8U : 0U) << (4 * (i & 1)));
        }
        scale_code = 0;
        return;
    }
#pragma unroll 1
    for (int c = 0; c < 7; ++c) {
        const float s = fp4kv::div_rn(amax, fp4kv::largest_candidate(c));
        const std::uint8_t code = fp4kv::e4m3_code(s);
        if (fp4kv::e4m3(code) != s) { continue; }
        if (fp4kv::try_scale(x, s, codes)) {
            scale_code = code;
            return;
        }
    }
    // Not round-tripped values: the round trip's quantizer (api/ops/kv_fp4_round_trip.h).
    constexpr float kSixth = static_cast<float>(1.0 / 6.0);
    float scale = fminf(fmaxf(fp4kv::mul_rn(amax, kSixth), 0x1p-9F), 448.0F);
    scale_code  = fp4kv::e4m3_code(scale);
    scale       = fp4kv::e4m3(scale_code);
#pragma unroll
    for (int i = 0; i < kGqaKvFp4Block / 2; ++i) { codes[i] = 0; }
#pragma unroll
    for (int i = 0; i < kGqaKvFp4Block; ++i) {
        float s          = fp4kv::div_rn(x[i], scale);
        s                = fminf(fmaxf(s, -6.0F), 6.0F);
        const float mag  = fabsf(s);
        const float step = mag < 2.0F ? 0.5F : (mag < 4.0F ? 1.0F : 2.0F);
        const float q    = rintf(mag / step) * step;
        const int code   = fp4kv::e2m1_magnitude_code(q);
        // The round trip's sign follows s, so a negative value rounding to zero is -0.
        const unsigned signed_code = static_cast<unsigned>(code < 0 ? 0 : code) | (s < 0.0F ? 8U : 0U);
        codes[i / 2] |= static_cast<std::uint8_t>(signed_code << (4 * (i & 1)));
    }
}

/// The value of code `i` (0..15) of a block under `scale`, as the round trip computes it.
__host__ __device__ __forceinline__ float gqa_kv_fp4_value(const std::uint8_t* codes, int i,
                                                           float scale) {
    const unsigned code = (codes[i / 2] >> (4 * (i & 1))) & 15U;
    return fp4kv::mul_rn(fp4kv::e2m1(code), scale);
}

/// Byte offset of the row holding element `element` of the BF16-shaped plane (rows of D values).
template <int D>
__host__ __device__ __forceinline__ std::int64_t gqa_kv_fp4_row_offset(std::int64_t element) {
    return (element / D) * kGqaKvFp4RowBytes<D>;
}

/// Eight codes (four bytes of a row, value 2j in the low nibble of byte j) under their block's
/// E4M3 scale byte, widened to BF16 exactly as the round trip rounds them: int4 of eight bf16.
/// Every reader of packed rows widens through this, from global or from shared memory.
/// Each byte's two codes become their E2M1 values by the hardware conversion (cvt.rn.f16x2.e2m1x2,
/// low nibble first; every E2M1 value, -0 included, is an f16 value), then the product with the
/// scale and the BF16 packing are the reference's (gqa_kv_fp4_widen8_reference, which decodes the
/// codes with integer arithmetic): the same bits for every (byte, scale) pair -- the widening was
/// most of the prompt kernel's time over a packed cache.
__device__ __forceinline__ int4 gqa_kv_fp4_widen8(std::uint32_t codes, std::uint8_t scale_byte) {
    const float scale = fp4kv::e4m3(scale_byte);
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 pair = __nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((codes >> (8 * i)) & 0xFFU), __NV_E2M1);
        const float2 values = __half22float2(pair);
        packed[i] = pack_bf16x2(__fmul_rn(values.x, scale), __fmul_rn(values.y, scale));
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

/// gqa_kv_fp4_widen8 with the codes decoded by integer arithmetic (fp4kv::e2m1): the reference the
/// test holds the hardware conversion to, for every (byte, scale) pair.
__device__ __forceinline__ int4 gqa_kv_fp4_widen8_reference(std::uint32_t codes,
                                                            std::uint8_t scale_byte) {
    const float scale = fp4kv::e4m3(scale_byte);
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = __fmul_rn(fp4kv::e2m1((codes >> (8 * i)) & 15U), scale);
        const float hi = __fmul_rn(fp4kv::e2m1((codes >> (8 * i + 4)) & 15U), scale);
        packed[i]      = pack_bf16x2(lo, hi);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

/// Eight values from column `element % D` (a multiple of 8) of a packed plane, widened to BF16
/// exactly as the round trip rounds them: int4 of eight bf16.
template <int D>
__device__ __forceinline__ int4 gqa_kv_fp4_dequant8(const GqaKvFp4* plane, std::int64_t element) {
    static_assert(D % kGqaKvFp4Block == 0);
    const auto* row = reinterpret_cast<const std::uint8_t*>(plane) + gqa_kv_fp4_row_offset<D>(element);
    const int d     = static_cast<int>(element % D);
    return gqa_kv_fp4_widen8(*reinterpret_cast<const std::uint32_t*>(row + d / 2),
                             row[D / 2 + d / kGqaKvFp4Block]);
}

/// Encode 16 BF16 values (`src16`, 16-byte aligned) into the block at column `element % D` (a
/// multiple of 16) of a packed plane.
template <int D>
__device__ __forceinline__ void gqa_kv_fp4_store16(GqaKvFp4* plane, std::int64_t element,
                                                   const __nv_bfloat16* src16) {
    static_assert(D % kGqaKvFp4Block == 0);
    const int4 lo = load_vec<int4>(src16);
    const int4 hi = load_vec<int4>(src16 + 8);
    const auto* lo_values = reinterpret_cast<const __nv_bfloat16*>(&lo);
    const auto* hi_values = reinterpret_cast<const __nv_bfloat16*>(&hi);
    float x[kGqaKvFp4Block];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i]     = __bfloat162float(lo_values[i]);
        x[i + 8] = __bfloat162float(hi_values[i]);
    }
    std::uint8_t codes[kGqaKvFp4Block / 2];
    std::uint8_t scale = 0;
    gqa_kv_fp4_encode16(x, codes, scale);
    auto* row   = reinterpret_cast<std::uint8_t*>(plane) + gqa_kv_fp4_row_offset<D>(element);
    const int d = static_cast<int>(element % D);
    // Rows of a 64-wide head are 36 bytes: 4-byte stores keep every width aligned.
    std::uint32_t words[2];
    std::memcpy(words, codes, sizeof(words));
    *reinterpret_cast<std::uint32_t*>(row + d / 2)     = words[0];
    *reinterpret_cast<std::uint32_t*>(row + d / 2 + 4) = words[1];
    row[D / 2 + d / kGqaKvFp4Block] = scale;
}

} // namespace sinfer::ops
