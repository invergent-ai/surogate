#pragma once
// The 4-bit tile format shared by the certified head's proxy (inkling_cert_head.cu) and the drafter's 4-bit linears
// (ops/linear/w8/w8_q4.cu).
//
// 16-row x 64-column tiles, row blocks outer, k tiles inner. A tile is 512 bytes of int4 codes in m16n8k16
// A-fragment order -- lane L's 16 bytes [16 L, 16 L + 16), word s (the k16 step) holding fragment register r's two
// values at bits 4 r (element 0) and 16 + 4 r (element 1), code = q + 8, q in [-7, 7] -- then 64 scale bytes,
// [row][k16 step]. A scale byte c is 0 (scale 0) or (1 + (c & 7) / 8) * 2^((c >> 3) + ebias), ebias one per matrix:
// four significant bits, so q * scale has at most seven and the decoded weight is exact in BF16.

#include <cuda_bf16.h>

#include <cstdint>

namespace sinfer::ops::q4 {

constexpr int kTile      = 576;
constexpr int kCodeBytes = 512;

/// The smallest scale code whose value is >= v (v > 0), clamped to the code range.
__device__ __forceinline__ int scale_code_up(float v, int ebias) {
    if (!(v > 0.0F)) { return 0; }
    int x         = 0;
    const float f = frexpf(v, &x); // v = f 2^x, f in [0.5, 1)
    int m         = static_cast<int>(ceilf((2.0F * f - 1.0F) * 8.0F));
    int e         = x - 1;
    if (m >= 8) {
        m = 0;
        e += 1;
    }
    int code_e = e - ebias;
    if (code_e < 1) { return 1 << 3; } // the smallest scale, still >= v
    if (code_e > 31) {
        code_e = 31;
        m      = 7;
    }
    return (code_e << 3) | m;
}

__device__ __forceinline__ float scale_value(int code, int ebias) {
    return code == 0 ? 0.0F : ldexpf(static_cast<float>(8 + (code & 7)), (code >> 3) + ebias - 3);
}

/// floor(log2(amax / 7)) of a group with amax > 0: a matrix's ebias is the maximum of these minus 30.
__device__ __forceinline__ int group_exponent(float amax) {
    int x = 0;
    (void)frexpf(amax / 7.0F, &x);
    return x - 1;
}

/// Quantises one row's 16 values of k16 step `s` (row `ri16` of the 16-row tile): the scale (best of five
/// candidates by squared error) into the tile, the codes into `words` (lane ri16 & 7's four words of step s), and
/// adds |w - p|^2, |w|^2, |p|^2 into sums.
__device__ __forceinline__ void quantize_group(const float (&v)[16], int ebias, std::uint8_t* tile, int ri16, int s,
                                               unsigned (&words)[4], double (&sums)[3]) {
    float amax = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) { amax = fmaxf(amax, fabsf(v[j])); }
    int best_code   = 0;
    double best_err = 0.0;
    bool have       = false;
    const float tries[5] = {1.0F, 0.95F, 0.9F, 0.85F, 0.8F};
    for (int f = 0; f < 5 && amax > 0.0F; ++f) {
        const int code = scale_code_up(amax / 7.0F * tries[f], ebias);
        const float sv = scale_value(code, ebias);
        double err     = 0.0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float q  = fminf(7.0F, fmaxf(-7.0F, rintf(v[j] / sv)));
            const double d = static_cast<double>(v[j]) - static_cast<double>(q) * sv;
            err += d * d;
        }
        if (!have || err < best_err) {
            have      = true;
            best_err  = err;
            best_code = code;
        }
    }
    const float sv = scale_value(best_code, ebias);
    const int h    = ri16 >= 8 ? 1 : 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float q  = sv > 0.0F ? fminf(7.0F, fmaxf(-7.0F, rintf(v[j] / sv))) : 0.0F;
        const double p = static_cast<double>(q) * sv;
        const double d = static_cast<double>(v[j]) - p;
        sums[0] += d * d;
        sums[1] += static_cast<double>(v[j]) * v[j];
        sums[2] += p * p;
        const unsigned code = static_cast<unsigned>(static_cast<int>(q) + 8);
        const int r = h + ((j >= 8) ? 2 : 0), e = j & 1, lane_j = (j & 7) >> 1;
        words[lane_j] |= code << ((e ? 16 : 0) + 4 * r);
    }
    tile[kCodeBytes + ri16 * 4 + s] = static_cast<std::uint8_t>(best_code);
}

/// Lane (ri & 7) * 4 + j's word s of the tile, for j in 0..3 (both rows ri and ri + 8 written into `words`).
__device__ __forceinline__ void store_words(std::uint8_t* tile, int ri, int s, const unsigned (&words)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) { *reinterpret_cast<unsigned*>(tile + ((ri & 7) * 4 + j) * 16 + s * 4) = words[j]; }
}

__device__ __forceinline__ unsigned word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

/// The BF16 bits of a scale code, in both halves.
__device__ __forceinline__ unsigned scale_pair(unsigned code, int ebias) {
    const unsigned bits =
        code == 0U ? 0U : ((static_cast<unsigned>((code >> 3) + ebias + 127) & 0xffU) << 7) | ((code & 7U) << 4);
    return bits | (bits << 16);
}

/// Fragment register r of a lane's word: its two decoded weights, exact in BF16.
__device__ __forceinline__ unsigned decode_pair(unsigned word, int r, unsigned scale) {
    const unsigned v = ((word >> (4 * r)) & 0x000F000FU) | 0x43004300U; // bf16 128 + code, both halves
    const __nv_bfloat162 q =
        __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&v),
                __halves2bfloat162(__ushort_as_bfloat16(0x4308), __ushort_as_bfloat16(0x4308)));
    const __nv_bfloat162 p = __hmul2(q, *reinterpret_cast<const __nv_bfloat162*>(&scale));
    return *reinterpret_cast<const unsigned*>(&p);
}

} // namespace sinfer::ops::q4
