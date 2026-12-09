#include "kernels/value_head.h"
#include "utilities/dtype.h"
#include "utilities/utils.h"
#include <cuda_bf16.h>
#include <stdexcept>

namespace {
constexpr int kWarp = 32;
constexpr int kRowsPerBlock = 8;  // one warp per row

template<typename T>
__global__ void value_forward_kernel(float* out, const T* x, const float* w, long rows, long columns, float scale) {
    const long row = static_cast<long>(blockIdx.x) * kRowsPerBlock + threadIdx.y;
    if (row >= rows) return;
    const T* xr = x + row * columns;
    float sum = 0.0f;
    for (long c = threadIdx.x; c < columns; c += kWarp)
        sum += static_cast<float>(xr[c]) * w[c];
    for (int offset = kWarp / 2; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (threadIdx.x == 0) out[row] = scale * sum;
}

template<typename T>
__global__ void value_dx_kernel(T* dx, const float* dv, const float* w, long rows, long columns) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * columns) return;
    dx[i] = static_cast<T>(dv[i / columns] * w[i % columns]);
}

template<typename T>
__global__ void value_dw_kernel(float* dw, const float* dv, const T* x, long rows, long columns) {
    const long c = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= columns) return;
    float sum = 0.0f;
    for (long row = 0; row < rows; ++row) {
        const float g = dv[row];
        if (g != 0.0f) sum += g * static_cast<float>(x[row * columns + c]);
    }
    dw[c] += sum;
}
}  // namespace

void value_head_forward(float* out, const Tensor& x, const float* w, long rows, long columns, cudaStream_t stream,
                        float scale) {
    if (rows <= 0) return;
    const dim3 block(kWarp, kRowsPerBlock);
    const auto grid = static_cast<unsigned>((rows + kRowsPerBlock - 1) / kRowsPerBlock);
    if (x.DType == ETensorDType::BF16) {
        value_forward_kernel<nv_bfloat16><<<grid, block, 0, stream>>>(out, x.get<nv_bfloat16>(), w, rows, columns, scale);
    } else if (x.DType == ETensorDType::FP32) {
        value_forward_kernel<float><<<grid, block, 0, stream>>>(out, x.get<float>(), w, rows, columns, scale);
    } else {
        throw std::runtime_error("value_head_forward: hidden state must be BF16 or FP32");
    }
    CUDA_CHECK(cudaGetLastError());
}

void value_head_backward(Tensor* dx, float* dw, const float* dv, const Tensor& x, const float* w, long rows, long columns,
                         cudaStream_t stream) {
    if (rows <= 0) return;
    if (dx) {
        const auto grid = static_cast<unsigned>((rows * columns + 255) / 256);
        if (dx->DType == ETensorDType::BF16) {
            value_dx_kernel<nv_bfloat16><<<grid, 256, 0, stream>>>(dx->get<nv_bfloat16>(), dv, w, rows, columns);
        } else if (dx->DType == ETensorDType::FP32) {
            value_dx_kernel<float><<<grid, 256, 0, stream>>>(dx->get<float>(), dv, w, rows, columns);
        } else {
            throw std::runtime_error("value_head_backward: the hidden-state gradient must be BF16 or FP32");
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (dw) {
        const auto grid = static_cast<unsigned>((columns + 255) / 256);
        if (x.DType == ETensorDType::BF16) {
            value_dw_kernel<nv_bfloat16><<<grid, 256, 0, stream>>>(dw, dv, x.get<nv_bfloat16>(), rows, columns);
        } else if (x.DType == ETensorDType::FP32) {
            value_dw_kernel<float><<<grid, 256, 0, stream>>>(dw, dv, x.get<float>(), rows, columns);
        } else {
            throw std::runtime_error("value_head_backward: hidden state must be BF16 or FP32");
        }
        CUDA_CHECK(cudaGetLastError());
    }
}
