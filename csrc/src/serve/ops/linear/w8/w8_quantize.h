#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

/// Bytes the row-split W8G32_F16S planes of a [rows, k] matrix occupy: the code plane (k padded
/// to 128 columns, one byte a value), then at the next 256-byte boundary one binary16 scale per
/// 32 values. The artifact's row-split-k128-v1 geometry for this format, spelled for a copy made
/// at runtime.
[[nodiscard]] std::size_t w8_rowsplit_bytes(std::int32_t rows, std::int32_t k);
/// Where the scale plane starts in those bytes.
[[nodiscard]] std::size_t w8_rowsplit_scale_offset(std::int32_t rows, std::int32_t k);

/// Quantizes a contiguous BF16 [rows, k] matrix (row-major, `k` values a row) into the W8G32_F16S
/// row-split planes at `out`: per 32 values, scale = absmax / 127 rounded to binary16, codes =
/// round(x / scale) clamped to [-127, 127]. `k` must be a multiple of 32; `out` must hold
/// w8_rowsplit_bytes(rows, k). Padding columns and the alignment gap are zeroed.
void w8_rowsplit_quantize_bf16(const void* source, std::int32_t rows, std::int32_t k, void* out,
                               cudaStream_t stream);

} // namespace sinfer::ops::detail
