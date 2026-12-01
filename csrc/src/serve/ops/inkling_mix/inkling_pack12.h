#pragma once
// A lossless 12-bit copy of a BF16 weight for the inkling2 invariant GEMM at decode widths
// (SUROGATE_SERVE_INKLING_PACK12=1).
//
// A BF16 value is sign | 8-bit exponent | 7-bit mantissa. Within a row of Inkling-2-Mini's dense
// projections and LM head all but ~0.01% of the nonzero values have exponents within 14 of the row's
// largest (`base`), so a value is stored as a byte (sign << 7 | mantissa) and a nibble (0 keeps exponent 0
// -- zero, subnormal; c in 1..15 is exponent base - 15 + c). The rest are outliers: nibble 0, and their
// BF16 bits in a per-tile list the kernel patches in after the decode. The decode reproduces every bit.
//
// Layout: 16-row x 64-column tiles, row blocks outer, k tiles inner; a tile is 1024 bytes of codes then
// 512 of nibbles, both in m16n8k16 A-fragment order: lane L's 32 values are bytes [32 L, 32 L + 32), in
// (k16 step s, fragment register r, element e) order, s * 8 + r * 2 + e; its nibbles bytes [16 L, 16 L +
// 16) of the second part, one per (s, r), even element low. A warp streams a tile with three 16-byte loads
// a lane, no shared memory. The GEMM runs the BF16 kernel's MMA chain on the decoded fragments: a packed
// launch writes the same bits as the BF16 one, from 75% of the weight bytes.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops {

struct Pack12View {
    const std::uint8_t* tiles     = nullptr; ///< [row blocks][k / 64] x 1536 bytes
    const std::uint8_t* base      = nullptr; ///< [row blocks * 16], padding rows 0
    const std::int32_t* tile_ptr  = nullptr; ///< [row blocks * k / 64 + 1] into outliers
    const std::uint32_t* outliers = nullptr; ///< BF16 bits << 16 | lane << 5 | s << 3 | r << 1 | e
};

/// Whether SUROGATE_SERVE_INKLING_PACK12=1.
[[nodiscard]] bool inkling_pack12_enabled() noexcept;

/// The packed copy of the BF16 [rows, k] matrix at `weight`, made on first use: packing allocates and
/// synchronises `stream`, so it happens only outside stream capture (the eager warm rounds before the
/// graphs are captured); a capture that meets an unpacked matrix gets false and keeps the BF16 kernel.
[[nodiscard]] bool inkling_pack12_get(const void* weight, std::int32_t rows, std::int32_t k, cudaStream_t stream,
                                      Pack12View& out);

/// Total bytes of every packed copy.
[[nodiscard]] std::size_t inkling_pack12_bytes() noexcept;

} // namespace sinfer::ops
