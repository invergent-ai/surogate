#pragma once

// NemoChonk-Nano's Variant: the compile-time data and leaves the family runtime is instantiated over. The family's
// layer loop never runs for this target: `visit_schedule` hands every round to `run_visits` (forward.cpp), which walks
// the 40 blocks over the 3-stream wide residual. The per-layer leaves the runtime template names are declared because
// the template names them; each refuses (variant.cpp).

#include "api/ops/inkling_mix.h"
#include "targets/nemochonk/impl/config.h"
#include "targets/nemochonk/impl/model.h"
#include "family/impl/runtime/visit_round.h"

#include <span>
#include <api/family/runtime.h>
#include <api/family/text_geometry.h>
#include "core/linear_attention_state.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sinfer::targets::nemochonk::detail {

using GraphExecutionProfile = family::GraphExecutionProfile;

struct Variant {
    using WeightsProfile                 = detail::WeightsProfile;
    using TextConfig                     = detail::TextConfig;
    using VisionConfig                   = detail::VisionConfig;
    using DFlashConfig                   = detail::DFlashConfig;
    using ModelView                      = detail::RuntimeModelView;
    using FullAttentionProjectionWeights = detail::BlockPayload;
    using GdnProjectionWeights           = detail::BlockPayload;
    using PostMixerWeights               = detail::BlockPayload;
    using MtpAttentionProjectionWeights  = detail::BlockPayload;
    using MtpPostMixerWeights            = detail::BlockPayload;
    using VisionWeights                  = family::VisionWeights;
    using GraphExecutionProfile          = detail::GraphExecutionProfile;

    static constexpr float attention_scale                     = kAttentionScale;
    static constexpr float gdn_scale                           = kGdnScale;
    static constexpr std::uint32_t prefill_chunk_alignment     = kPrefillChunkAlignment;
    static constexpr std::uint32_t maximum_mtp_draft_tokens    = kMaximumMtpDraftTokens;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = kMaximumDFlashDraftTokens;
    static constexpr std::uint32_t maximum_context             = kNativeContext;
    static constexpr bool supports_dflash                      = DFlashConfig::supported;
    static constexpr bool norm_unit_offset                     = false;
    static constexpr bool applies_rotary                       = false;

    // ---- the visit schedule (family/impl/runtime/visit_round.h): one visit per block ----
    static constexpr bool visit_schedule = true;
    /// The LM head's logits stay FP32 (`unemb_logits_in_fp32`).
    static constexpr bool logits_fp32 = true;
    /// DSA: the KV pool carries a BF16 indexer-key plane (geometry.indexer_head_dim) beside every attention layer's
    /// K/V, the MTP plane's too (dsa.h).
    static constexpr bool has_dsa_indexer = true;
    /// MTP verification of untruncated sampled rows (temperature, no top-k / top-p: the served default) on the split
    /// accept routes (family::split_accept_routes): the wide kernel's one CTA per row took ~1-2 ms a round over the
    /// 262144-token vocabulary.
    static constexpr bool split_accept_routes = true;

    static void run_visits(const ModelView& model, family::VisitRound& round);
    /// The MTP draft head, run whole (family/impl/runtime/visit_round.h MtpVisitCall); the family MTP leaves stay
    /// unrunnable.
    static void mtp_forward_visit(const ModelView& model, const family::MtpVisitCall& call);
    [[nodiscard]] static std::size_t mtp_visit_workspace_capacity_bytes(const family::TextGeometry& geometry,
                                                                        std::int32_t batch, std::int32_t width,
                                                                        std::uint32_t max_visible_keys);
    /// Scratch for visit_fold (the commit-time GDP replay).
    [[nodiscard]] static std::size_t visit_target_state_bytes();
    /// At a speculative commit, in place of the Inkling conv fold: every row's GDP state (conv + recurrent) advances
    /// by its `committed` accepted columns, replayed from the verify round's recorded in_proj columns; a verify
    /// leaves the state from before the round in its slot (kernels::Lanes::persist).
    static void visit_fold(const ModelView& model, std::span<const ops::InklingConvFoldRow> rows,
                           const family::VisitRecords& records, LinearAttentionStatePool& pool, void* target_state,
                           cudaStream_t stream);
    [[nodiscard]] static std::size_t visit_workspace_capacity_bytes(const family::TextGeometry& geometry,
                                                                    family::TextPhase phase,
                                                                    std::int32_t batch_size,
                                                                    std::int32_t max_width,
                                                                    std::int32_t max_columns,
                                                                    std::uint32_t max_visible_keys,
                                                                    bool lora_enabled);
    /// One state layer per GDP block: the BF16 conv history [16896, 3] and the FP32 recurrent state [128, 64, 24]
    /// (declared to the pool as BF16 [256, 64, 24], the same bytes: the pool stores BF16 recurrent images only).
    [[nodiscard]] static LinearAttentionStatePoolSpec visit_state_spec(const family::TextGeometry& geometry,
                                                                     std::int32_t slots);

    // ---- residual hooks ----
    /// x[:, t] = three copies of embed[ids[t]].
    static void embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual,
                               WorkspaceArena& workspace, cudaStream_t stream);
    /// Visual embeddings replace the token embedding of their columns in all three streams (vLLM repeats
    /// inputs_embeds, image rows included, across the streams).
    static void scatter_visual(const ModelView& model, const Tensor& visual, const Tensor& indices, Tensor& residual,
                               cudaStream_t stream);
    /// hidden = final_norm(read(readout, streams)).
    static void final_residual_mix(const ModelView& model, const Tensor& residual, Tensor& hidden,
                                   WorkspaceArena& workspace, cudaStream_t stream);
    /// logits FP32 [262144, T] = hidden . output^T in FP32.
    static void lm_head(const ModelView& model, const Tensor& hidden, Tensor& logits, cudaStream_t stream);
    static void prepare_lm_head(std::int32_t max_columns);

    // ---- closed leaves the runtime template names; each refuses (no family layer loop runs) ----
    static void attention_projection(const Tensor& hidden, const FullAttentionProjectionWeights& weights,
                                     Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                     family::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
    static void attention_output_projection(const Tensor& attention, const Weight& weight, Tensor& residual,
                                            family::TextPhase phase, WorkspaceArena& workspace,
                                            cudaStream_t stream);
    static void mtp_attention_projection(const Tensor& hidden, const MtpAttentionProjectionWeights& weights,
                                         Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                         WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_kv_projection(const Tensor& hidden, const MtpAttentionProjectionWeights& weights,
                                  Tensor& key, Tensor& value, WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_q_gate_projection(const Tensor& hidden, const MtpAttentionProjectionWeights& weights,
                                      Tensor& query, Tensor& gate, WorkspaceArena& workspace,
                                      cudaStream_t stream);
    static void gdn_input_projection(const Tensor& hidden, const GdnProjectionWeights& weights, Tensor& qkv,
                                     Tensor& output_gate, family::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    static void gdn_input_projection_snapshot(const Tensor& hidden, const GdnProjectionWeights& weights,
                                              const Tensor& conv_weight, Tensor& conv_states,
                                              const Tensor& valid_columns, const Tensor& initial_slot,
                                              const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
                                              Tensor& value, Tensor& output_gate, family::TextPhase phase,
                                              WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection_record(const Tensor& hidden, const GdnProjectionWeights& weights,
                                            const Tensor& conv_weight, const Tensor& conv_states,
                                            const Tensor& valid_columns, const Tensor& initial_slots,
                                            Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                            Tensor& output_gate, family::TextPhase phase,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_output_projection(const Tensor& hidden, const Weight& weight, Tensor& residual,
                                      family::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
    static void short_conv_projection(const Tensor& residual, const Tensor& norm_weight, float eps,
                                      const GdnProjectionWeights& weights, Tensor& bcx, family::TextPhase phase,
                                      WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_norm_control_projection(const Tensor& residual, const Tensor& norm_weight, float eps,
                                            const GdnProjectionWeights& weights, Tensor& hidden, Tensor& g,
                                            Tensor& beta, WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                           family::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_post_mixer(const Tensor& hidden, const MtpPostMixerWeights& weights, Tensor& residual,
                               WorkspaceArena& workspace, cudaStream_t stream);

    [[nodiscard]] static std::size_t mtp_attention_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_kv_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_q_gate_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t attention_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t attention_output_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_snapshot_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t batch_size, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_record_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t batch_size, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_output_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t short_conv_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_norm_control_projection_workspace_capacity_bytes(
        const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t post_mixer_workspace_capacity_bytes(
        const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase phase,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_post_mixer_workspace_capacity_bytes(
        const family::TextGeometry& geometry, std::int32_t first, std::int32_t last);

    [[nodiscard]] static std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity);
    [[nodiscard]] static std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                                               std::uint32_t draft_window);
    [[nodiscard]] static std::vector<GraphExecutionProfile>
    dflash_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window, std::uint32_t batch_size);
};

} // namespace sinfer::targets::nemochonk::detail
