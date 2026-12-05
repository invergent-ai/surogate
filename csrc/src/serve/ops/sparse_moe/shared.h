#pragma once

#include "api/ops/lora.h"
#include "api/ops/sparse_moe.h"

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

inline bool native_shared(const SparseMoeWeights& weights) {
    return weights.shared_down.qdata != nullptr &&
           (weights.shared_gate_up.qtype != QType::W8G32_F16S ||
            weights.shared_down.qtype != QType::W8G32_F16S);
}

/// A routed adapter round on the W4A4 (TRT-LLM) expert route: what the prefill family hands the
/// runner's adapter hook (ops/sparse_moe/trtllm/trtllm_moe_lora.h). Empty (`banks` null) for a
/// base round and for every other route. Transient state, like `shared_output`.
struct SparseMoeRoutedAdapters {
    const LoraBank* banks     = nullptr; ///< the mixture's bank table
    const std::int32_t* slots = nullptr; ///< per token (stride 1) or the uniform cell (stride 0)
    std::int32_t slot_stride  = 0;
    std::int32_t slot_count   = 1;
    std::int32_t rank         = 0;
    void* scratch             = nullptr; ///< LoraStore::moe_scratch
    std::size_t scratch_bytes = 0;
    /// A small-T adapter round (a W4A16 round of two or more columns below the runner's crossover): the
    /// round's low-rank inputs, FP32 [2 * paths * kMoeLoraMaxRank, tokens] (SparseMoeSmallTWorkspace::
    /// lora_low). Set only by that path; the small-T kernels add the routed deltas when it is.
    float* small_t_low        = nullptr;
};

// Native shared experts use the general GGML projections. The routing kernels still
// own their sigmoid gate and combine, using this ungated BF16 result in place of
// their fused W8 projection. This is transient state, never an artifact weight.
struct PreparedSparseMoeWeights : SparseMoeWeights {
    Tensor shared_output{};
    SparseMoeRoutedAdapters routed_adapters{};

    PreparedSparseMoeWeights(const SparseMoeWeights& weights) : SparseMoeWeights(weights) {}

    PreparedSparseMoeWeights slice(std::int32_t offset, std::int32_t tokens) const {
        auto out = *this;
        if (shared_output.data) { out.shared_output = shared_output.slice(1, offset, tokens); }
        if (out.routed_adapters.slots != nullptr && out.routed_adapters.slot_stride != 0) {
            out.routed_adapters.slots += static_cast<std::ptrdiff_t>(offset) * out.routed_adapters.slot_stride;
        }
        return out;
    }
};

} // namespace sinfer::ops::detail
