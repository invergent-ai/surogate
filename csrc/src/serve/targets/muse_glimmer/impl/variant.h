#pragma once
#include "targets/gemma3/impl/variant.h"

namespace sinfer::targets::muse_glimmer::detail {
struct Variant : gemma3_270m::detail::Variant {
    struct DFlashConfig { static constexpr bool supported = true; };
    static constexpr bool supports_dflash = true;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = 15;
    static std::vector<GraphExecutionProfile> dflash_graph_profiles(std::uint32_t capacity,
        std::uint32_t draft_window, std::uint32_t batch_size = 1);
    static constexpr bool attention_output_gate    = true;
    static constexpr bool norm_unit_offset         = false;
    static constexpr bool one_dimensional_rope     = true;
    // 1.5's `max_position_embeddings`; 1.0's GGUF declares its own (131072) through
    // `geometry.max_context`, which the planner reads alongside this cap.
    static constexpr std::uint32_t maximum_context = 1048576;

    // The sandwich norms' inputs. 1.0's GGUF stores `1 + w` (llama.cpp folds it), 1.5's
    // safetensors release stores `w`; `geometry.norm_unit_offset` says which, and the payloads
    // carry it so the offset is added in FP32 inside the norm rather than rounded into BF16.
    static void attention_norm(const Tensor& residual, const FullAttentionProjectionWeights& weights,
                               Tensor& hidden, WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer_norm(const Tensor& residual, const PostMixerWeights& weights,
                                Tensor& hidden, WorkspaceArena& workspace, cudaStream_t stream);
    static void embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual,
                               WorkspaceArena& workspace, cudaStream_t stream);
    static void attention_projection(const Tensor& hidden,
                                     const FullAttentionProjectionWeights& weights, Tensor& query,
                                     Tensor& gate, Tensor& key, Tensor& value,
                                     family::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    static void attention_output_projection(const Tensor& attention, const Weight& weight,
                                            const FullAttentionProjectionWeights& weights,
                                            Tensor& residual, family::TextPhase phase,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                           family::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
};
} // namespace sinfer::targets::muse_glimmer::detail
