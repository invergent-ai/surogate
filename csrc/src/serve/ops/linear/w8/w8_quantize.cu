#include "ops/linear/w8/w8_quantize.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

constexpr std::size_t kGroup          = 32;
constexpr std::size_t kKAlignment     = 128;
constexpr std::size_t kPlaneAlignment = 256;

constexpr std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

/// One warp per group of 32: each lane one value, a warp max for the scale.
__global__ void w8_rowsplit_quantize_kernel(const __nv_bfloat16* __restrict__ source,
                                            std::uint8_t* __restrict__ codes,
                                            std::uint8_t* __restrict__ scales,
                                            const std::int32_t k, const std::int32_t groups_per_row,
                                            const std::int32_t padded_groups_per_row,
                                            const std::int64_t groups) {
    const std::int64_t group = static_cast<std::int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (group >= groups) { return; }
    const std::int64_t row    = group / groups_per_row;
    const std::int64_t column = group % groups_per_row;
    const int lane            = static_cast<int>(threadIdx.x);
    const float value =
        __bfloat162float(source[row * k + column * static_cast<std::int64_t>(kGroup) + lane]);
    float amax = fabsf(value);
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
    }
    const __half scale_half = __float2half_rn(amax / 127.0F);
    const float scale       = __half2float(scale_half);
    int code                = 0;
    if (scale > 0.0F) {
        code = __float2int_rn(value / scale);
        code = code > 127 ? 127 : (code < -127 ? -127 : code);
    }
    const std::int64_t destination = row * padded_groups_per_row + column;
    codes[destination * static_cast<std::int64_t>(kGroup) + lane] =
        static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
    if (lane == 0) { *reinterpret_cast<__half*>(scales + destination * 2) = scale_half; }
}

} // namespace

std::size_t w8_rowsplit_scale_offset(std::int32_t rows, std::int32_t k) {
    const std::size_t padded_groups =
        static_cast<std::size_t>(rows) * (align_up(static_cast<std::size_t>(k), kKAlignment) / kGroup);
    return align_up(padded_groups * kGroup, kPlaneAlignment);
}

std::size_t w8_rowsplit_bytes(std::int32_t rows, std::int32_t k) {
    const std::size_t padded_groups =
        static_cast<std::size_t>(rows) * (align_up(static_cast<std::size_t>(k), kKAlignment) / kGroup);
    return w8_rowsplit_scale_offset(rows, k) + padded_groups * 2;
}

void w8_rowsplit_quantize_bf16(const void* source, std::int32_t rows, std::int32_t k, void* out,
                               cudaStream_t stream) {
    if (source == nullptr || out == nullptr || rows <= 0 || k <= 0 || (k % kGroup) != 0) {
        throw std::invalid_argument("w8 quantize: [rows, k] with k a multiple of 32");
    }
    const std::size_t groups_per_row = static_cast<std::size_t>(k) / kGroup;
    const std::size_t padded_groups_per_row =
        align_up(static_cast<std::size_t>(k), kKAlignment) / kGroup;
    const std::size_t groups = static_cast<std::size_t>(rows) * groups_per_row;
    CUDA_CHECK(cudaMemsetAsync(out, 0, w8_rowsplit_bytes(rows, k), stream));
    auto* bytes = static_cast<std::uint8_t*>(out);
    const dim3 block(kGroup, 8);
    const dim3 grid(static_cast<unsigned>((groups + 7) / 8));
    w8_rowsplit_quantize_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(source), bytes, bytes + w8_rowsplit_scale_offset(rows, k),
        k, static_cast<std::int32_t>(groups_per_row),
        static_cast<std::int32_t>(padded_groups_per_row), static_cast<std::int64_t>(groups));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
