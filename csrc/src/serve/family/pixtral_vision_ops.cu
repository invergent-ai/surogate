#include "family/pixtral_vision_ops.h"
#include "core/device.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <stdexcept>

namespace sinfer::family {
namespace {
__global__ void pixtral_rope(const int* positions, const float* table, int side, __nv_bfloat16* q, __nv_bfloat16* k,
                             int dim, int heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * heads * (dim / 2)) { return; }
    const int pair = i % (dim / 2), th = i / (dim / 2), token = th / heads;
    const int axis = pair < dim / 4 ? 0 : 1; // rows on the first quarter of the head's pairs, columns on the rest
    const int position = positions[axis * tokens + token];
    const float* cs = table + (static_cast<long long>(pair) * side + position) * 2;
    const float c = cs[0], s = cs[1];
    const int at = th * dim + 2 * pair;
    for (int which = 0; which < 2; ++which) {
        __nv_bfloat16* x = which ? k : q;
        const float re = __bfloat162float(x[at]), im = __bfloat162float(x[at + 1]);
        x[at]     = __float2bfloat16_rn(__fsub_rn(__fmul_rn(re, c), __fmul_rn(im, s)));
        x[at + 1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(re, s), __fmul_rn(im, c)));
    }
}

bool bf16_contiguous(const Tensor& t) { return t.dtype == DType::BF16 && t.is_contiguous() && t.data != nullptr; }
} // namespace

void pixtral_vision_rope(const Tensor& positions, const Tensor& table, int side, Tensor& q, Tensor& k,
                         cudaStream_t stream) {
    if (!bf16_contiguous(q) || !bf16_contiguous(k) || !std::equal(q.ne, q.ne + 4, k.ne) || q.ne[0] % 4 ||
        q.ne[0] <= 0 || q.ne[1] <= 0 || q.ne[2] <= 0 || q.ne[3] != 1 || positions.dtype != DType::I32 ||
        positions.numel() != 2LL * q.ne[2] || table.dtype != DType::FP32 ||
        table.numel() != static_cast<long long>(q.ne[0] / 2) * side * 2) {
        throw std::invalid_argument("pixtral_vision_rope: invalid operands");
    }
    const int dim = q.ne[0], heads = q.ne[1], tokens = q.ne[2];
    const long long total = static_cast<long long>(tokens) * heads * (dim / 2);
    constexpr int threads = 256;
    pixtral_rope<<<static_cast<unsigned>((total + threads - 1) / threads), threads, 0, stream>>>(
        static_cast<const int*>(positions.data), static_cast<const float*>(table.data), side,
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data), dim, heads, tokens);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace sinfer::family
