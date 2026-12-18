// NemoChonk-Nano Variant: the residual hooks, the LM head, the state declaration and the refusing leaves; the
// instantiation of the family runtime over this Variant.

#include "targets/nemochonk/impl/variant.h"
#include "targets/nemochonk/impl/kernels.h"

#include "api/ops/inkling_mix.h"
#include "core/device.h"
#include "family/impl/runtime/target_support.h"

#include <stdexcept>
#include <string>
#include <vector>

#define SINFER_FAMILY_VARIANT    ::sinfer::targets::nemochonk::detail::Variant
#define SINFER_FAMILY_RUNTIME_NS nemochonk_runtime
#include "family/impl/runtime/instantiate.h"
#include "family/impl/runtime/unrunnable_leaves.h"

namespace sinfer::targets::nemochonk::detail {
namespace {

using C = TextConfig;

[[noreturn]] void no_family_loop(const char* leaf) {
    throw std::logic_error(std::string("nemochonk: ") + leaf +
                           " is a leaf of the family layer loop, which this target never runs (visit_schedule)");
}
[[noreturn]] void no_linear(const char* leaf) {
    throw std::logic_error(std::string("nemochonk: the GDP blocks run in run_visits, not the family's GDN leaves (") +
                           leaf + ")");
}
[[noreturn]] void no_spec(const char* leaf) {
    throw std::logic_error(std::string("nemochonk: no draft head is served yet (") + leaf + ")");
}

const load::Weights& weights_of(const RuntimeModelView& model) {
    const BlockPayload* p = !model.full_layers.empty() ? &model.full_layers.front().projection
                            : !model.gdn_layers.empty() ? &model.gdn_layers.front().projection
                                                        : nullptr;
    if (p == nullptr || p->model == nullptr || p->model->weights == nullptr) {
        throw std::logic_error("nemochonk: the model view carries no blocks");
    }
    return *p->model->weights;
}

} // namespace

SINFER_FAMILY_UNRUNNABLE_LEAVES(no_linear, no_spec)

std::vector<GraphExecutionProfile> Variant::ordinary_graph_profiles(std::uint32_t capacity) {
    return family::graph_profiles_through(capacity - 1, {2047, 16383, 131071});
}

std::vector<GraphExecutionProfile> Variant::mtp_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window) {
    // The ordinary bands, shifted by the draft window as qwen4exp's are: a verify writes the window's keys before
    // the head reads them.
    if (draft_window == 0 || capacity == 0) { return {}; }
    std::vector<std::uint32_t> ends;
    for (const std::uint32_t visible_end : {2048U, 16384U, 131072U}) {
        if (visible_end >= 2 * draft_window) { ends.push_back(visible_end - 2 * draft_window); }
    }
    return family::graph_profiles_through(capacity - 1, ends);
}

std::vector<GraphExecutionProfile> Variant::dflash_graph_profiles(std::uint32_t, std::uint32_t, std::uint32_t) {
    return {};
}

LinearAttentionStatePoolSpec Variant::visit_state_spec(const family::TextGeometry& geometry, std::int32_t slots) {
    if (geometry.layers != C::layers) { throw std::logic_error("nemochonk: the served geometry is not the block one"); }
    std::int32_t gdp = 0;
    for (std::int32_t layer = 0; layer < geometry.layers; ++layer) { gdp += !geometry.layer_attends(layer); }
    LinearAttentionStatePoolSpec spec;
    spec.layers         = static_cast<std::uint32_t>(gdp);
    spec.conv_channels  = C::gdp_conv_rows;
    spec.conv_width     = C::gdp_conv_kernel - 1;
    spec.conv_dtype     = DType::BF16;
    spec.key_head_dim   = 2 * C::gdp_key_dim; // FP32 [128] as two BF16 words each
    spec.value_head_dim = C::gdp_value_dim;
    spec.value_heads    = C::gdp_heads;
    spec.slot_count     = slots;
    return spec;
}

void Variant::embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual, WorkspaceArena&,
                             cudaStream_t stream) {
    if (residual.ne[0] != C::residual) { throw std::logic_error("nemochonk: the residual is not [3 x 3072, T]"); }
    kernels::embed_streams(static_cast<const std::int32_t*>(ids.data), static_cast<std::int32_t>(ids.numel()),
                           model.token_embedding.qdata, C::hidden, C::streams, residual.data,
                           residual.nb[1] / 2, stream);
}

void Variant::scatter_visual(const ModelView&, const Tensor& visual, const Tensor& indices, Tensor& residual,
                             cudaStream_t stream) {
    if (visual.dtype != DType::BF16 || visual.ne[0] != C::hidden || !visual.is_contiguous() ||
        indices.dtype != DType::I32 || indices.numel() != visual.ne[1] || residual.ne[0] != C::residual) {
        throw std::logic_error("nemochonk: visual columns are BF16 [3072, V] into the [3 x 3072, T] residual");
    }
    kernels::scatter_streams(visual.data, visual.ne[1], static_cast<const std::int32_t*>(indices.data), C::hidden,
                             C::streams, residual.data, residual.nb[1] / 2, stream);
}

void Variant::final_residual_mix(const ModelView& model, const Tensor& residual, Tensor& hidden, WorkspaceArena&,
                                 cudaStream_t stream) {
    const load::Weights& w = weights_of(model);
    const std::int32_t T   = residual.ne[1];
    if (hidden.ne[0] != C::hidden || !hidden.is_contiguous()) {
        throw std::logic_error("nemochonk: the final hidden is a contiguous [3072, T] plane");
    }
    kernels::read_norm(residual.data, residual.nb[1] / 2, T, C::hidden, C::streams, w.readout, w.final_norm,
                       C::rms_epsilon, hidden.data, stream);
}

void Variant::lm_head(const ModelView& model, const Tensor& hidden, Tensor& logits, cudaStream_t stream) {
    if (logits.dtype != DType::FP32 || logits.ne[0] != C::output_rows || hidden.ne[0] != C::hidden ||
        logits.ne[1] * logits.ne[2] != hidden.ne[1] * hidden.ne[2]) {
        throw std::logic_error("nemochonk: the LM head writes FP32 [262144, T] logits from a [3072, T] hidden");
    }
    const std::int32_t tokens = hidden.ne[1] * hidden.ne[2];
    const Weight& head        = model.output_head;
    if (head.qtype == QType::W8G32_F16S) {
        if (head.layout != QuantLayout::RowSplit || head.padded_shape[1] != C::hidden) {
            throw std::logic_error("nemochonk: a W8 LM head must be row-split and unpadded");
        }
        kernels::w8_head_fp32(hidden.data, C::hidden, tokens, head.qdata, head.scales, C::output_rows, C::hidden,
                              static_cast<float*>(logits.data), C::output_rows, stream);
        return;
    }
    ops::inkling_gemm_inv(model.output_head.qdata, C::output_rows, C::hidden, hidden.data, tokens, logits.data,
                          DType::FP32, C::output_rows, {}, nullptr, 0, stream);
}

void Variant::prepare_lm_head(std::int32_t) {}

// ---- leaves of the family layer loop (never reached: visit_schedule replaces the loop) ----

void Variant::attention_projection(const Tensor&, const FullAttentionProjectionWeights&, Tensor&, Tensor&, Tensor&,
                                   Tensor&, family::TextPhase, WorkspaceArena&, cudaStream_t) {
    no_family_loop("attention_projection");
}

void Variant::attention_output_projection(const Tensor&, const Weight&, Tensor&, family::TextPhase, WorkspaceArena&,
                                          cudaStream_t) {
    no_family_loop("attention_output_projection");
}

void Variant::post_mixer(const Tensor&, const PostMixerWeights&, Tensor&, family::TextPhase, WorkspaceArena&,
                         cudaStream_t) {
    no_family_loop("post_mixer");
}

std::size_t Variant::attention_projection_workspace_capacity_bytes(const family::TextGeometry&, WeightsProfile,
                                                                   family::TextPhase, std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::attention_output_projection_workspace_capacity_bytes(const family::TextGeometry&, WeightsProfile,
                                                                          family::TextPhase, std::int32_t,
                                                                          std::int32_t) {
    return 0;
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(const family::TextGeometry&, WeightsProfile,
                                                         family::TextPhase, std::int32_t, std::int32_t) {
    return 0;
}

} // namespace sinfer::targets::nemochonk::detail
