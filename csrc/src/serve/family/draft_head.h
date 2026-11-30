#pragma once
// An 8-bit copy of the output head that only the DFlash drafter reads.
//
// A DFlash 2 round projects every draft position through the target's full output head to pick
// the selector's candidates. On Inkling-2-Mini that head is BF16 [201024, 2304], 0.93 GB read
// once a round: about 5 ms of a 42 ms step on a DGX Spark. The drafter only proposes; the
// target verifies every draft against its own BF16 head, so what the drafter reads changes
// which drafts are offered, never which tokens are emitted. A W8G32_F16S copy (int8 codes, one
// binary16 scale per 32 values; about half the bytes) is therefore lossless for the output.
//
// Off unless SUROGATE_SERVE_DFLASH_DRAFT_HEAD=w8.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace sinfer::family {

struct DraftHeadW8 {
    Weight weight;
    void* storage     = nullptr;
    std::size_t bytes = 0;
    int device        = 0;
    DraftHeadW8() = default;
    DraftHeadW8(const DraftHeadW8&)            = delete;
    DraftHeadW8& operator=(const DraftHeadW8&) = delete;
    ~DraftHeadW8();
};

/// Whether SUROGATE_SERVE_DFLASH_DRAFT_HEAD asks for the W8 copy.
[[nodiscard]] bool draft_head_w8_requested() noexcept;

/// Quantizes `head` (device-resident contiguous BF16) into a W8G32_F16S copy on the current
/// device. Returns null, after saying why on stderr, when the head is not that or the copy does
/// not fit.
[[nodiscard]] std::shared_ptr<const DraftHeadW8> prepare_draft_head_w8(const Weight& head,
                                                                       cudaStream_t stream);

} // namespace sinfer::family
