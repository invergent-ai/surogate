#pragma once

// Routed LoRA on the TRT-LLM (W4A4) expert route: the deltas the runner's adapter hook adds
// between its GEMMs (trtllm_moe.h, RoutedAdapterHook).
//
// For every routed path (token t, expert e) of a token whose adapter slot is s:
//   fc1 product [up; gate] += [B_up · A_up · x_t ; B_gate · A_gate · x_t]      (before the SiLU)
//   down product           += B_down · A_down · bf16(silu(gate) * up)          (before the top-k sum)
// with A, B the bank table's slot-s matrices of expert e (alpha / r folded into A). The base GEMMs
// keep reading the runner's FP4-quantised inputs; the deltas read the BF16 ones, the arithmetic
// a trainer that emulates the runner uses for its adapter path. The low-rank intermediates are
// rounded to BF16 (as the Marlin route's), and a delta that comes out exactly zero is not added,
// so an all-zero adapter leaves every bit of the product -- and so of the round -- as a base round
// computes it.
//
// Runs on the runner's own permuted rows, which are already grouped by expert: one CUDA block per
// 64-row tile of one expert's rows, so an expert's A and B are read once per tile.

#include "api/ops/lora.h"
#include "ops/sparse_moe/trtllm/trtllm_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail::trtllm_moe {

/// The ranks the kernels serve: multiples of 8 up to 32 (a store's --max-lora-rank).
inline constexpr std::int32_t kAdapterMaxRank = 32;

/// One layer's routed adapter as a round sees it; the hook's context.
struct RoutedAdapterCall {
    /// The mixture's bank table (LoraStore::bank_table): [2 + 3 * expert + {gate, up, down}].
    const LoraBank* banks = nullptr;
    /// Per-token adapter slot (stride 1, the round's columns) or the round's uniform cell
    /// (stride 0). A token whose slot is negative, or another slot, takes no delta of this one.
    const std::int32_t* slots = nullptr;
    std::int32_t slot_stride  = 0;
    std::int32_t slot_count   = 1;
    std::int32_t rank         = 0; ///< every bank's rank: the store's max rank
    /// The runner's input, BF16 [tokens][hidden]: the gate/up deltas read it.
    const __nv_bfloat16* x     = nullptr;
    std::int32_t hidden        = 0;
    std::int32_t intermediate  = 0;
    std::int32_t experts       = 0;
    /// Device scratch of at least adapter_scratch_bytes(rows, experts, rank) for the round's rows.
    void* scratch              = nullptr;
    std::size_t scratch_bytes  = 0;
};

/// Scratch a call over `rows` routed paths needs: the BF16 low-rank intermediates and the tile map.
[[nodiscard]] std::size_t adapter_scratch_bytes(std::int64_t rows, std::int32_t experts,
                                                std::int32_t rank);

/// Throws std::invalid_argument for a call the kernels cannot serve (rank, widths, scratch).
void validate_adapter_call(const RoutedAdapterCall& call, std::int64_t rows);

/// The hook's two halves; `context` is a RoutedAdapterCall.
void adapter_fc1(void* context, const AdapterRows& rows, __nv_bfloat16* product, cudaStream_t stream);
void adapter_fc2(void* context, const AdapterRows& rows, __nv_bfloat16* product, cudaStream_t stream);

[[nodiscard]] inline RoutedAdapterHook adapter_hook(RoutedAdapterCall& call) {
    return RoutedAdapterHook{&adapter_fc1, &adapter_fc2, &call};
}

} // namespace sinfer::ops::detail::trtllm_moe
