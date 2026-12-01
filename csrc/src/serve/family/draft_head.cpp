#include "family/draft_head.h"

#include "core/device.h"
#include "ops/linear/w8/w8_quantize.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sinfer::family {
namespace {

void skip(const char* why) {
    std::fprintf(stderr, "engine: SUROGATE_SERVE_DFLASH_DRAFT_HEAD=w8 has no effect: %s; the drafter "
                         "reads the BF16 head\n", why);
}

} // namespace

DraftHeadW8::~DraftHeadW8() {
    if (storage == nullptr) { return; }
    int current = 0;
    if (cudaGetDevice(&current) == cudaSuccess && current != device) { (void)cudaSetDevice(device); }
    (void)cudaFree(storage);
    if (current != device) { (void)cudaSetDevice(current); }
}

bool draft_head_w8_requested() noexcept {
    const char* raw = std::getenv("SUROGATE_SERVE_DFLASH_DRAFT_HEAD");
    return raw != nullptr && std::strcmp(raw, "w8") == 0;
}

std::shared_ptr<const DraftHeadW8> prepare_draft_head_w8(const Weight& head, cudaStream_t stream) {
    if (head.qtype != QType::BF16_CTRL || head.layout != QuantLayout::Contiguous ||
        head.qdata == nullptr || head.n <= 0 || head.k <= 0 || (head.k % 128) != 0) {
        skip("the output head is not contiguous BF16 with k a multiple of 128");
        return nullptr;
    }
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, head.qdata) != cudaSuccess ||
        (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged)) {
        (void)cudaGetLastError();
        skip("the output head is not device-resident");
        return nullptr;
    }
    auto out = std::make_shared<DraftHeadW8>();
    CUDA_CHECK(cudaGetDevice(&out->device));
    out->bytes = ops::detail::w8_rowsplit_bytes(head.n, head.k);
    if (cudaMalloc(&out->storage, out->bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        out->storage = nullptr;
        skip("the copy does not fit in device memory");
        return nullptr;
    }
    // The loader's uploads may still be in flight on its own streams (vision_fp8.cpp).
    CUDA_CHECK(cudaDeviceSynchronize());
    ops::detail::w8_rowsplit_quantize_bf16(head.qdata, head.n, head.k, out->storage, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto* bytes = static_cast<const std::byte*>(out->storage);
    Weight& w         = out->weight;
    w.payload         = bytes;
    w.payload_bytes   = out->bytes;
    w.qtype           = QType::W8G32_F16S;
    w.layout          = QuantLayout::RowSplit;
    w.group_size      = 32;
    w.qdata           = bytes;
    w.scales          = bytes + ops::detail::w8_rowsplit_scale_offset(head.n, head.k);
    w.n               = head.n;
    w.k               = head.k;
    w.group           = 32;
    w.scale_dtype     = DType::FP16;
    w.ndim            = 2;
    w.shape[0]        = head.n;
    w.shape[1]        = head.k;
    w.padded_shape[0] = head.n;
    w.padded_shape[1] = (head.k + 127) / 128 * 128;
    std::fprintf(stderr, "engine: the DFlash drafter reads a W8G32 copy of the output head "
                         "(%d x %d, %.1f MiB beside the BF16 one)\n",
                 head.n, head.k, static_cast<double>(out->bytes) / (1024.0 * 1024.0));
    return out;
}

} // namespace sinfer::family
