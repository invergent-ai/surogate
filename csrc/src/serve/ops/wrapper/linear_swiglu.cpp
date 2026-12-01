#include "api/ops/linear_swiglu.h"
#include "api/ops/silu_mul.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/ggml/ggml_swiglu.h"
#include "ops/linear/fp8_block/fp8_block.h"

#include "api/ops/linear.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/marlin/marlin_plane.h"

#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "ops/linear/w8/w8_q4.h"
#include "ops/linear_swiglu/w8/w8_linear_swiglu_plan.h"
#include "ops/linear_swiglu/w8/w8_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/w8a8/w8a8_linear_swiglu.h"

#include <string>
#include <cstdint>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace sinfer::ops {

namespace {
// A parent split by row range straight into its outputs: the K-quants, block-scaled FP8 and
// BF16 (one contiguous plane, cuBLASLt) all project any range, so the fused ops need no
// registered shape for them. An unquantised checkpoint's gate/up reaches this as BF16.
bool row_projectable(QType qtype) {
    return qtype == QType::BF16_CTRL || detail::ggml::is_ggml_qtype(qtype) ||
           detail::fp8_block::is_fp8_block_qtype(qtype);
}
std::size_t row_projectable_workspace_capacity_bytes(QType qtype, std::int32_t rows, std::int32_t k,
                                                     std::int32_t max_tokens) {
    if (qtype == QType::BF16_CTRL) { return 0; } // cuBLASLt takes nothing from the arena
    return detail::fp8_block::is_fp8_block_qtype(qtype)
               ? detail::fp8_block::linear_workspace_capacity_bytes(rows, k, max_tokens)
               : detail::ggml::ggml_linear_workspace_capacity_bytes(rows, k, max_tokens);
}
} // namespace
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear_swiglu: invalid compute policy");
}

} // namespace

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, LinearPolicy policy,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens || (gate_up_rows % 2) != 0) {
        throw std::invalid_argument("linear_swiglu workspace: invalid profile or token interval");
    }
    if (row_projectable(qtype)) {
        // gate and up projected into two [M, T] BF16 planes, then silu_mul.
        const std::size_t half = static_cast<std::size_t>(gate_up_rows / 2) * max_tokens * sizeof(std::uint16_t);
        return 2 * (half + 256) +
               row_projectable_workspace_capacity_bytes(qtype, gate_up_rows / 2, input_rows, max_tokens);
    }
    if (qtype == QType::W8G32_F16S) {
        if (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA8) {
            throw std::invalid_argument("linear_swiglu workspace: W8 admits A16 or A8");
        }
        // The general fused FP32 route is workspace-free.
        if (!detail::w8_linear_swiglu_admits({gate_up_rows, gate_up_rows / 2, input_rows, input_rows, min_tokens}) ||
            !detail::w8_linear_swiglu_admits({gate_up_rows, gate_up_rows / 2, input_rows, input_rows, max_tokens})) {
            if (gate_up_rows <= 0 || input_rows <= 0 || input_rows % 32 != 0) {
                throw std::invalid_argument("linear_swiglu workspace: invalid W8 dimensions");
            }
            return 0;
        }
        // surogate vendor patch (PATCHES.md #17): under AllowA8 the large-T
        // band runs the W8A8-int IMMA path (per-token int8 activations),
        // which needs quantized-activation and gemm-buffer workspace.
        if (policy == LinearPolicy::AllowA8 && max_tokens >= detail::kW8A8MinTokens) {
            return detail::w8a8_linear_swiglu_workspace_bytes(gate_up_rows, input_rows,
                                                              max_tokens);
        }
        return 0;
    }
    if (qtype == QType::Q4G64_F16S) {
        if (policy != LinearPolicy::A16Only) {
            throw std::invalid_argument("linear_swiglu workspace: Q4 admits only A16");
        }
        return detail::q4_linear_swiglu_capacity_workspace_bytes(
            gate_up_rows, gate_up_rows / 2, input_rows, input_rows, min_tokens, max_tokens);
    }
    if (qtype == QType::NVFP4 && gate_up_rows == 34816 && input_rows == 5120) {
        return detail::nvfp4_linear_swiglu_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    }
    if (qtype == QType::NVFP4 && detail::is_nvfp4_generic_problem(gate_up_rows, input_rows)) {
        // GEMM into a BF16 [gate_up_rows, T] plane, then silu_mul folds it (#84).
        return static_cast<std::size_t>(gate_up_rows) * static_cast<std::size_t>(max_tokens) * 2 +
               256 +
               linear_workspace_capacity_bytes(qtype, gate_up_rows, input_rows, policy, min_tokens,
                                               max_tokens);
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16S && gate_up_rows == 34816 && input_rows == 5120) {
        // A weight with adopted Marlin residency (PATCHES.md #60) is served by
        // Marlin at every T, and above the decode band Marlin writes the fused
        // [gate_up_rows, T] parent into the workspace rather than the fixed
        // scratch. That buffer has to be in the plan: it is ~70 MB at prefill
        // width for the 27B, and a workspace that is short of it throws
        // std::bad_alloc during warmup rather than falling back, because an
        // adopted weight has no fallback.
        return detail::fp8_linear_swiglu_workspace_capacity_bytes(policy, min_tokens, max_tokens) +
               detail::marlin_fused_parent_bytes(gate_up_rows, max_tokens);
    }
    throw std::invalid_argument("linear_swiglu workspace: unsupported weight format");
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    return linear_swiglu_workspace_capacity_bytes(qtype, gate_up_rows, input_rows,
                                                  LinearPolicy::A16Only, min_tokens, max_tokens);
}

std::size_t linear_swiglu_workspace_capacity_bytes(
    QType gate_qtype, QType up_qtype, std::int32_t gate_up_rows, std::int32_t input_rows,
    LinearPolicy policy, std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_policy(policy);
    if (gate_up_rows <= 0 || gate_up_rows % 2) {
        throw std::invalid_argument("linear_swiglu workspace: invalid parent row count");
    }
    if (detail::ggml::is_ggml_qtype(gate_qtype) && detail::ggml::is_ggml_qtype(up_qtype)) {
        return detail::ggml::swiglu_workspace_capacity_bytes(
            detail::ggml::ggml_type_for(gate_qtype), detail::ggml::ggml_type_for(up_qtype),
            gate_up_rows / 2, input_rows, min_tokens, max_tokens);
    }
    if (gate_qtype != up_qtype) {
        throw std::invalid_argument("linear_swiglu workspace: explicit mixed halves require GGML formats");
    }
    return linear_swiglu_workspace_capacity_bytes(gate_qtype, gate_up_rows, input_rows,
                                                  policy, min_tokens, max_tokens);
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream) {
    validate_policy(policy);
    if (row_projectable(gate_up_weight.qtype)) {
        const std::int32_t rows = gate_up_weight.n / 2;
        const std::int32_t t    = x.ne[1];
        if ((gate_up_weight.n % 2) != 0 || out.ne[0] != rows || out.ne[1] != t) {
            throw std::invalid_argument("linear_swiglu: a row-projected gate_up parent must be [2M, k] with out [M, T]");
        }
        if (detail::ggml::ggml_swiglu(x, gate_up_weight, out, ws, stream)) { return; }
        auto scope  = ws.scope();
        if (detail::fp8_block::is_fp8_block_qtype(gate_up_weight.qtype)) {
            // Block FP8: one GEMM over the whole parent, [gate; up] per token, which silu_mul
            // reads as two strided halves. Two launches of half the rows each left SMs idle on a
            // decode round, and the packed plane is the size the two halves took.
            Tensor packed = ws.alloc(DType::BF16, {2 * rows, t});
            detail::fp8_block::linear(x, gate_up_weight, packed, &ws, stream);
            silu_mul(packed.slice(0, 0, rows), packed.slice(0, rows, rows), out, stream);
            return;
        }
        Tensor gate = ws.alloc(DType::BF16, {rows, t});
        Tensor up   = ws.alloc(DType::BF16, {rows, t});
        linear_projections(x, {{gate_up_weight, gate, LinearPolicy::A16Only, 0},
                              {gate_up_weight, up, LinearPolicy::A16Only, rows}}, &ws, stream);
        silu_mul(gate, up, out, stream);
        return;
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear_swiglu: x/out must be BF16");
    }
    const std::int32_t t = x.ne[1];
    if (gate_up_weight.qtype == QType::W8G32_F16S &&
        !detail::w8_linear_swiglu_admits({gate_up_weight.n, gate_up_weight.n / 2,
                                        gate_up_weight.k, gate_up_weight.padded_shape[1], t})) {
        if (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA8) {
            throw std::invalid_argument("linear_swiglu: W8 admits A16 or A8");
        }
        if (gate_up_weight.n <= 0 || (gate_up_weight.n % 2) != 0 ||
            out.ne[0] != gate_up_weight.n / 2 || out.ne[1] != t ||
            out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous() || out.data == nullptr) {
            throw std::invalid_argument("linear_swiglu: expected out [gate_up_rows/2,T]");
        }
        const auto& w = gate_up_weight;
        if (t <= 0 || x.ne[0] != w.k || x.ne[2] != 1 || x.ne[3] != 1 ||
            !x.is_contiguous() || !aligned_to(x.data, 16) || !aligned_to(out.data, 16) ||
            w.k <= 0 || w.k % 32 != 0 || w.layout != QuantLayout::RowSplit ||
            w.scale_dtype != DType::FP16 || w.group_size != 32 || w.group != 32 ||
            w.ndim != 2 || w.shape[0] != w.n || w.shape[1] != w.k ||
            w.padded_shape[0] != w.n || w.padded_shape[1] != w.k ||
            w.qhigh != nullptr || w.high_plane_bytes != 0 ||
            !aligned_to(w.qdata, 16) || !aligned_to(w.scales, 2)) {
            throw std::invalid_argument("linear_swiglu: invalid W8 input or row-split weight");
        }
        // A drafter parent with a 4-bit copy (SUROGATE_SERVE_DFLASH_Q4=1) at a decode width.
        if (t <= 8 && detail::w8_q4_swiglu_launch(x, w, out, stream)) { return; }
        if (detail::w8_linear_swiglu_runtime_mma(x, w, out, stream)) { return; }
        detail::w8_linear_swiglu_generic_launch(x, w, out, stream);
        return;
    }
    // The fused route's registered shapes, and which stored format each one may arrive in.
    // These were seven booleans named after the checkpoints they came from, each testing the
    // same five numbers, and three more disjunctions further down deciding the route from
    // them. One list says both things once, and registering a shape is one line.
    struct FusedShape {
        std::int32_t input_rows;
        std::int32_t gate_up_rows;
        bool q4;             ///< Q4G64 row-split
        bool w8;             ///< W8G32 row-split
        bool nvfp4_native;   ///< NVFP4 through the shape's own geometry
        bool nvfp4_generic;  ///< NVFP4 through the generic GEMM-then-fold route (#84)
        bool fp8;            ///< row-scaled FP8, via Marlin
    };
    static constexpr std::array<FusedShape, 7> kFusedShapes{{
        {5120, 34816, true, false, true, false, true},    // Qwen3.5-27B
        {2048, 12288, false, true, false, true, false},   // Qwen3.5/3.6
        {1024, 7168, false, true, false, true, false},    // Qwen3.5-0.8B
        {2560, 18432, false, true, false, true, false},   // Qwen3.5-4B
        {1024, 6144, false, true, false, false, false},   // Qwen3-0.6B
        {2048, 11264, false, true, false, false, false},  // TinyLlama-1.1B
        {2048, 16384, false, true, false, false, false},  // LFM2-1.2B
    }};
    const auto matched = std::find_if(
        kFusedShapes.begin(), kFusedShapes.end(), [&](const FusedShape& shape) {
            return x.ne[0] == shape.input_rows && out.ne[0] == shape.gate_up_rows / 2 &&
                   gate_up_weight.n == shape.gate_up_rows &&
                   gate_up_weight.k == shape.input_rows &&
                   gate_up_weight.padded_shape[0] == shape.gate_up_rows &&
                   gate_up_weight.padded_shape[1] == shape.input_rows;
        });
    if (t <= 0 || x.ne[2] != 1 || x.ne[3] != 1 || out.ne[1] != t || out.ne[2] != 1 ||
        out.ne[3] != 1 || matched == kFusedShapes.end()) {
        throw std::invalid_argument(
            "linear_swiglu: invalid tensor shape (x " + std::to_string(x.ne[0]) + "x" +
            std::to_string(x.ne[1]) + ", out " + std::to_string(out.ne[0]) + "x" +
            std::to_string(out.ne[1]) + ", gate_up n " + std::to_string(gate_up_weight.n) + " k " +
            std::to_string(gate_up_weight.k) + ", padded " +
            std::to_string(gate_up_weight.padded_shape[0]) + "x" +
            std::to_string(gate_up_weight.padded_shape[1]) + ")");
    }

    const bool common_row_split =
        gate_up_weight.layout == QuantLayout::RowSplit &&
        gate_up_weight.scale_dtype == DType::FP16 && gate_up_weight.ndim == 2 &&
        gate_up_weight.shape[0] == gate_up_weight.n &&
        gate_up_weight.shape[1] == gate_up_weight.k && gate_up_weight.qdata != nullptr &&
        gate_up_weight.scales != nullptr;
    const bool q4_weight = matched->q4 && gate_up_weight.qtype == QType::Q4G64_F16S &&
                           gate_up_weight.group_size == 64 && gate_up_weight.group == 64 &&
                           common_row_split;
    const bool w8_weight = matched->w8 && gate_up_weight.qtype == QType::W8G32_F16S &&
                           gate_up_weight.group_size == 32 && gate_up_weight.group == 32 &&
                           gate_up_weight.qhigh == nullptr &&
                           gate_up_weight.high_plane_bytes == 0 && common_row_split;
    const bool nvfp4_weight =
        gate_up_weight.qtype == QType::NVFP4 &&
        (matched->nvfp4_native ||
         // outside the 27B geometry: GEMM into a BF16 plane, then fold (#84)
         (matched->nvfp4_generic &&
          detail::is_nvfp4_generic_problem(gate_up_weight.n, gate_up_weight.k)));
    const bool fp8_weight = matched->fp8 && gate_up_weight.qtype == QType::FP8_E4M3FN_ROW_BF16S;
    if (!q4_weight && !w8_weight && !nvfp4_weight && !fp8_weight) {
        throw std::invalid_argument("linear_swiglu: unsupported weight");
    }

    if (fp8_weight) {
        // Adopted residency (PATCHES.md #60): Marlin is the only route that can
        // read these bytes, at any T, and a decline must throw.
        (void)detail::marlin_fp8_maybe_adopt(gate_up_weight, stream);
        if (gate_up_weight.layout == QuantLayout::MarlinTiles) {
            const detail::MarlinScratch adopted =
                detail::marlin_fp8_scratch_for(gate_up_weight, stream);
            void* wide = adopted.gemm_out != nullptr && t <= detail::marlin_fixed_m()
                             ? adopted.gemm_out
                             : detail::marlin_fused_parent(
                                   static_cast<std::size_t>(gate_up_weight.n) *
                                       static_cast<std::size_t>(t) * 2,
                                   stream);
            if (wide == nullptr) {
                throw std::invalid_argument("linear_swiglu: no staging for a Marlin-tile weight");
            }
            Tensor fused(wide, DType::BF16, {gate_up_weight.n, t});
            if (!detail::marlin_fp8_run(x, gate_up_weight, fused, stream)) {
                throw std::invalid_argument(
                    "linear_swiglu: weight holds Marlin tiles but Marlin declined");
            }
            const std::int32_t half = gate_up_weight.n / 2;
            Tensor gate             = fused.slice(0, 0, half);
            Tensor up               = fused.slice(0, half, half);
            silu_mul(gate, up, out, stream);
            return;
        }
        (void)detail::validate_fp8_weight(gate_up_weight, "fp8 linear_swiglu");
        // Marlin band (PATCHES.md #38): the 27B's largest decode GEMM.
        if (t >= detail::marlin_min_band_tokens() && t <= detail::marlin_fixed_m()) {
            const detail::MarlinScratch scratch =
                detail::marlin_fp8_scratch_for(gate_up_weight, stream);
            if (scratch.gemm_out != nullptr) {
                Tensor fused(scratch.gemm_out, DType::BF16, {gate_up_weight.n, t});
                if (detail::marlin_fp8_run(x, gate_up_weight, fused, stream)) {
                    const std::int32_t half = gate_up_weight.n / 2;
                    Tensor gate = fused.slice(0, 0, half);
                    Tensor up   = fused.slice(0, half, half);
                    silu_mul(gate, up, out, stream);
                    return;
                }
            }
        }
        detail::fp8_linear_swiglu_dispatch(x, gate_up_weight, out, policy, ws, stream);
        return;
    }

    if (nvfp4_weight) {
        (void)detail::validate_nvfp4_weight(gate_up_weight, "nvfp4 linear_swiglu");
        if (!matched->nvfp4_native) {
            auto scope = ws.scope();
            Tensor fused = ws.alloc(DType::BF16, {gate_up_weight.n, t}, 256);
            linear(x, gate_up_weight, fused, policy, ws, stream);
            const std::int32_t half = gate_up_weight.n / 2;
            Tensor gate             = fused.slice(0, 0, half);
            Tensor up               = fused.slice(0, half, half);
            silu_mul(gate, up, out, stream);
            return;
        }
        detail::nvfp4_linear_swiglu_dispatch(x, gate_up_weight, out, policy, ws, stream);
        return;
    }

    if (policy != LinearPolicy::A16Only && !(w8_weight && policy == LinearPolicy::AllowA8)) {
        throw std::invalid_argument("linear_swiglu: Q4 admits only A16; W8 admits A16 or A8");
    }
    if (!aligned_to(gate_up_weight.qdata, 16) ||
        !aligned_to(gate_up_weight.scales, w8_weight ? 16 : 4)) {
        throw std::invalid_argument("linear_swiglu: required code/scale alignment is missing");
    }

    if (w8_weight) {
        // Marlin band (PATCHES.md #33): gate_up is the largest decode GEMM;
        // the vendored kernel runs it 2.2x faster and silu_mul then folds
        // the [2*out, T] result down.
        if (t >= detail::marlin_min_band_tokens() && t <= detail::marlin_fixed_m()) {
            const detail::MarlinScratch scratch =
                detail::marlin_scratch_for(gate_up_weight, stream);
            if (scratch.gemm_out != nullptr) {
                Tensor fused(scratch.gemm_out, DType::BF16, {gate_up_weight.n, t});
                if (detail::marlin_w8_run(x, gate_up_weight, fused, stream)) {
                    const std::int32_t half = gate_up_weight.n / 2;
                    Tensor gate = fused.slice(0, 0, half);
                    Tensor up   = fused.slice(0, half, half);
                    silu_mul(gate, up, out, stream);
                    return;
                }
            }
        }
        // surogate vendor patch (PATCHES.md #17): AllowA8 large-T prefill runs
        // the W8A8-int IMMA path; decode and small T stay on the A16 kernels.
        if (policy == LinearPolicy::AllowA8 && t >= detail::kW8A8MinTokens) {
            detail::w8a8_linear_swiglu_dispatch(x, gate_up_weight, out, ws, stream);
        } else {
            detail::w8_linear_swiglu_dispatch(x, gate_up_weight, out, stream);
        }
    } else {
        detail::q4_linear_swiglu_dispatch(x, gate_up_weight, out, ws, stream);
    }
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, WorkspaceArena& ws,
                   cudaStream_t stream) {
    linear_swiglu(x, gate_up_weight, out, LinearPolicy::A16Only, ws, stream);
}

bool linear_swiglu_preactivation_delta_admits(const Tensor& x, const Weight& gate_up_weight, const Tensor& out,
                                              LinearPolicy policy) {
    // Exactly linear_swiglu's W8 branch: the same admission and checks.
    const auto& w        = gate_up_weight;
    const std::int32_t t = x.ne[1];
    if (row_projectable(w.qtype) || w.qtype != QType::W8G32_F16S ||
        detail::w8_linear_swiglu_admits({w.n, w.n / 2, w.k, w.padded_shape[1], t})) {
        return false;
    }
    if (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA8) { return false; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return false; }
    if (w.n <= 0 || (w.n % 2) != 0 || out.ne[0] != w.n / 2 || out.ne[1] != t || out.ne[2] != 1 ||
        out.ne[3] != 1 || !out.is_contiguous() || out.data == nullptr) {
        return false;
    }
    if (t <= 0 || x.ne[0] != w.k || x.ne[2] != 1 || x.ne[3] != 1 || !x.is_contiguous() ||
        !aligned_to(x.data, 16) || !aligned_to(out.data, 16) || w.k <= 0 || w.k % 32 != 0 ||
        w.layout != QuantLayout::RowSplit || w.scale_dtype != DType::FP16 || w.group_size != 32 ||
        w.group != 32 || w.ndim != 2 || w.shape[0] != w.n || w.shape[1] != w.k ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qhigh != nullptr ||
        w.high_plane_bytes != 0 || !aligned_to(w.qdata, 16) || !aligned_to(w.scales, 2)) {
        return false;
    }
    return true;
}

bool linear_swiglu_preactivation_delta(const Tensor& x, const Weight& gate_up_weight, const Tensor& delta,
                                       Tensor& out, LinearPolicy policy, cudaStream_t stream) {
    const auto& w = gate_up_weight;
    if (!linear_swiglu_preactivation_delta_admits(x, w, out, policy)) { return false; }
    if (delta.dtype != DType::BF16 || delta.data == nullptr || delta.ne[0] != w.n || delta.ne[1] != x.ne[1] ||
        !delta.is_contiguous()) {
        return false;
    }
    const auto* d = static_cast<const __nv_bfloat16*>(delta.data);
    if (detail::w8_linear_swiglu_runtime_mma_delta(x, w, out, d, stream)) { return true; }
    detail::w8_linear_swiglu_generic_delta_launch(x, w, out, d, stream);
    return true;
}

} // namespace sinfer::ops
