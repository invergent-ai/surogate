#pragma once

#include <api/targets/qwen4exp/package.h>
#include <api/family/runtime.h>
#include <api/family/text_geometry.h>

#include "api/ops/gated_rmsnorm.h"
#include "core/arena.h"
#include "core/ngram_ple_state.h"
#include "core/tensor.h"
#include "targets/qwen4exp/impl/config.h"
#include "targets/qwen4exp/impl/load/bindings.h"
#include "family/impl/runtime/prologue_columns.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sinfer::targets::qwen4exp::detail {

using GraphExecutionProfile = family::GraphExecutionProfile;

// The closed leaves of the shared family runtime for Qwen3.8-Flash-Next. The residual the
// family hands in is the four-stream hyper-connection residual; the norm hooks mix it into a
// block input and remember the inject gates, the output projections scatter the block output
// back, and the layer prologue adds the n-gram memory at its layer.
ops::SparseMoeGeometry moe_geometry(const family::TextGeometry& geometry);

struct Variant {
    using WeightsProfile                 = detail::WeightsProfile;
    using TextConfig                     = detail::TextConfig;
    using VisionConfig                   = detail::VisionConfig;
    using DFlashConfig                   = detail::DFlashConfig;
    using ModelView                      = detail::RuntimeModelView;
    using FullAttentionProjectionWeights = detail::AttentionProjectionPayload;
    using GdnProjectionWeights           = detail::GdnProjectionPayload;
    using PostMixerWeights               = detail::SparseMoePayload;
    using MtpAttentionProjectionWeights  = detail::AttentionProjectionPayload;
    using MtpPostMixerWeights            = detail::SparseMoePayload;
    using VisionWeights                  = family::VisionWeights;
    using GraphExecutionProfile          = detail::GraphExecutionProfile;

    static constexpr float attention_scale                     = kAttentionScale;
    static constexpr float gdn_scale                           = kGdnScale;
    // The GDN output gate is a logistic sigmoid (`output_gate_type: sigmoid`), not SiLU.
    static constexpr ops::GatedRmsGate gdn_output_gate         = ops::GatedRmsGate::Sigmoid;
    static constexpr std::uint32_t prefill_chunk_alignment     = kPrefillChunkAlignment;
    static constexpr std::uint32_t maximum_mtp_draft_tokens    = kMaximumMtpDraftTokens;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = kMaximumDFlashDraftTokens;
    static constexpr std::uint32_t maximum_context             = kNativeContext;
    // QSA indexer (phase 4): the cache carries one BF16 plane of this width per full-attention
    // layer, and the selection engages only past TextConfig::dense_exact_context.
    static constexpr bool has_qsa_indexer = true;
    // MTP engines replay the prefill graphs and pack staged prompts (family::mtp_prompt_graphs_default) for the
    // checkpoint this was validated on: Qwen4-35B-A3B, whose K/V read through the FP4 round trip. Other checkpoints
    // of this target (Qwen3.8-Flash-Next) keep eager, single-lane MTP prefill.
    [[nodiscard]] static constexpr bool mtp_prompt_graphs(const family::TextGeometry& geometry) noexcept {
        return geometry.kv_fp4_round_trip != 0;
    }
    static constexpr bool supports_dflash                      = DFlashConfig::supported;
    // RadixArk's Qwen4-35B-A3B-Dflash2 attends causally inside the draft block (`is_causal: true`).
    static constexpr bool dflash_causal_local                  = true;
    /// The DFlash feature of target layer L: the block input of layer L + 1, i.e. that layer's
    /// hyper-connection mix of the residual after L, the tensor its mixer (attention or GDN)
    /// reads. Exactly one of `full` / `gdn` (layer L + 1's projection payload) is set. The mix
    /// keeps its inject gates in workspace, so the mix and combine of the layers around it are
    /// untouched.
    static void dflash_feature(const FullAttentionProjectionWeights* full,
                               const GdnProjectionWeights* gdn, const Tensor& residual,
                               Tensor& feature, WorkspaceArena& workspace, cudaStream_t stream);

    [[nodiscard]] static std::vector<GraphExecutionProfile>
    ordinary_graph_profiles(std::uint32_t capacity);
    [[nodiscard]] static std::vector<GraphExecutionProfile>
    mtp_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window);
    [[nodiscard]] static std::vector<GraphExecutionProfile>
    dflash_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window,
                          std::uint32_t batch_size);

    // --- residual hooks (ResidualHooks<Variant> probes for these) ---
    static void embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual,
                               WorkspaceArena& workspace, cudaStream_t stream);
    static void scatter_visual(const ModelView& model, const Tensor& visual, const Tensor& indices,
                                Tensor& residual, cudaStream_t stream);
    static void final_residual_mix(const ModelView& model, const Tensor& residual, Tensor& hidden,
                                   WorkspaceArena& workspace, cudaStream_t stream);
    static void attention_norm(const Tensor& residual, const FullAttentionProjectionWeights& weights,
                               Tensor& hidden, WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer_norm(const Tensor& residual, const PostMixerWeights& weights,
                                Tensor& hidden, WorkspaceArena& workspace, cudaStream_t stream);
    /// Creates the device scratch the mix/combine pair shares and the expert cache of the
    /// current device (`family::ExpertCache`, configured by the package); call before any
    /// graph capture.
    static void prewarm_device_scratch(const family::TextGeometry& geometry);
    /// With `--cpu-moe-share auto`, hands the first banked mixture layer to the expert cache's
    /// rate measurement (`ExpertCache::prepare_split`). Called by create_program before the
    /// graphs are captured; a no-op otherwise.
    static void prepare_expert_split(const ModelView& model);
    static constexpr bool has_layer_prologue = true;
    // 48 layers, a four-stream residual, the PLE nodes and (with the CPU split) the host-round
    // nodes per layer: the decode graphs measure 15.7-21.4 MiB per lane at 16 lanes and 31.4 MiB
    // per lane at 32 (the wider lanes cost more) against the family's 12.
    static constexpr std::size_t ordinary_graph_allowance_per_lane_bytes = 48ULL * 1024ULL * 1024ULL;
    // Parity probe: dumps family-loop intermediates under SUROGATE_SERVE_DUMP_RESIDUAL.
    static void debug_probe(const char* tag, const Tensor& tensor, std::int32_t layer_count, cudaStream_t stream);
    [[nodiscard]] static NgramPleStatePoolSpec ple_state_spec(const family::TextGeometry& geometry, std::int32_t slot_count);
    static void layer_prologue(const ModelView& model, int layer, Tensor& residual,
                               const family::detail::PrologueColumns& columns,
                               NgramPleStatePool* ple_state, WorkspaceArena& workspace,
                               cudaStream_t stream);
    [[nodiscard]] static std::size_t layer_prologue_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first,
                                                                             std::int32_t last);

    // --- projections ---
    static void attention_projection(const Tensor& hidden,
                                     const FullAttentionProjectionWeights& weights, Tensor& query,
                                     Tensor& gate, Tensor& key, Tensor& value,
                                     family::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    static void attention_output_projection(const Tensor& attention, const Weight& weight,
                                            Tensor& residual, family::TextPhase phase,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_attention_projection(const Tensor& hidden,
                                         const MtpAttentionProjectionWeights& weights,
                                         Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                         WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_kv_projection(const Tensor& hidden,
                                  const MtpAttentionProjectionWeights& weights, Tensor& key,
                                  Tensor& value, WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_q_gate_projection(const Tensor& hidden,
                                      const MtpAttentionProjectionWeights& weights, Tensor& query,
                                      Tensor& gate, WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection(const Tensor& hidden, const GdnProjectionWeights& weights,
                                     Tensor& qkv, Tensor& output_gate, family::TextPhase phase,
                                     WorkspaceArena& workspace, cudaStream_t stream);
    static void
    gdn_input_projection_snapshot(const Tensor& hidden, const GdnProjectionWeights& weights,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_slot,
                                  const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& output_gate, family::TextPhase phase,
                                  WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection_record(
        const Tensor& hidden, const GdnProjectionWeights& weights, const Tensor& conv_weight,
        const Tensor& conv_states, const Tensor& valid_columns, const Tensor& initial_slots,
        Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& output_gate,
        family::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_output_projection(const Tensor& hidden, const Weight& weight, Tensor& residual,
                                      family::TextPhase phase, WorkspaceArena& workspace,
                                      cudaStream_t stream);
    /// The short-convolution mixer's input: RMSNorm the residual, then one projection that
    /// yields B, C and x stacked. Only a target whose `linear_mixer` is `ShortConv` runs it;
    /// the rest refuse, exactly as a dense target refuses the delta net's leaves.
    static void short_conv_projection(const Tensor& residual, const Tensor& norm_weight, float eps,
                                      const GdnProjectionWeights& weights, Tensor& bcx,
                                      family::TextPhase phase, WorkspaceArena& workspace,
                                      cudaStream_t stream);
    static void gdn_norm_control_projection(const Tensor& residual, const Tensor& norm_weight,
                                            float eps, const GdnProjectionWeights& weights,
                                            Tensor& hidden, Tensor& g, Tensor& beta,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                           family::TextPhase phase, WorkspaceArena& workspace,
                           cudaStream_t stream);
    static void mtp_post_mixer(const Tensor& hidden, const MtpPostMixerWeights& weights,
                               Tensor& residual, WorkspaceArena& workspace, cudaStream_t stream);

    // --- NextN draft head ---
    //
    // The head's block is a trunk full-attention block, so the family runs it with the trunk's
    // own mixer rather than a second program. What is the head's own is the fold on the way in
    // and the collapse on the way out, and those are these two.
    //
    // Declaring this tells the family to take that route: the fixed Qwen3.5-shaped draft tail
    // does not describe this architecture, whose residual is four streams wide.
    static constexpr bool mtp_block_is_trunk_layer = true;

    /// residual = eh_proj( concat( embedding_norm(embedding), hidden_norm(hidden) ) ), per
    /// stream. `embedding` is [hidden, T]; `hidden` and `residual` are the wide residual
    /// [residual, T]. eh_proj holds the checkpoint's fc_embedding and fc_hidden side by side,
    /// so one matmul over the pair is fc_embedding@e + fc_hidden@h. The streams stay distinct
    /// through it -- pooling them first is exactly what the residual exists to avoid.
    static void mtp_fold(const ModelView& model, const Tensor& embedding,
                         const Tensor& hidden, Tensor& residual, WorkspaceArena& workspace,
                         cudaStream_t stream);
    /// The head's own mixer collapses the streams into the width the LM head reads. It stands
    /// in for the output norm this architecture does not have.
    static void mtp_collapse(const ModelView& model, const Tensor& residual, Tensor& hidden,
                             WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_select_attention_column(std::int32_t column);
    /// The head's block, for the family to run.
    [[nodiscard]] static const detail::FullAttentionWeights& mtp_block(const ModelView& model);
    [[nodiscard]] static std::size_t
    mtp_fold_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first,
                                      std::int32_t last);
    [[nodiscard]] static std::size_t
    mtp_collapse_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first,
                                          std::int32_t last);

    // --- workspace capacities ---
    [[nodiscard]] static std::size_t
    mtp_attention_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_kv_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first,
                                                                                std::int32_t last);
    [[nodiscard]] static std::size_t
    mtp_q_gate_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, WeightsProfile weights_profile,
                                                  family::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_output_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, WeightsProfile weights_profile,
                                                         family::TextPhase phase,
                                                         std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_input_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, WeightsProfile weights_profile,
                                                  family::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_snapshot_workspace_capacity_bytes(const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase, std::int32_t batch_size,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_record_workspace_capacity_bytes(const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase, std::int32_t batch_size,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_output_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, WeightsProfile weights_profile,
                                                   family::TextPhase phase, std::int32_t first,
                                                   std::int32_t last);
    [[nodiscard]] static std::size_t
    short_conv_projection_workspace_capacity_bytes(const family::TextGeometry& geometry,
                                                   WeightsProfile weights_profile,
                                                   family::TextPhase phase, std::int32_t first,
                                                   std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_norm_control_projection_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    post_mixer_workspace_capacity_bytes(const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
                                        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_post_mixer_workspace_capacity_bytes(const family::TextGeometry& geometry, std::int32_t first,
                                                                             std::int32_t last);
};

} // namespace sinfer::targets::qwen4exp::detail
