#pragma once

// Inkling-2-Mini's Variant: the compile-time data and leaves the family runtime is instantiated over
// (DESIGN-target.md 1). The family's layer loop never runs for this target: `visit_schedule` makes every
// TextContext loop hand its round to `run_visits`, which walks the 48 visits of `visits.h` over the
// AttnRes stack held in the residual (7 slots x 2304 per column). The GDN, MTP and per-layer leaves the
// runtime template names are declared because the template names them; each refuses (variant.cpp).

#include "targets/inkling2/impl/config.h"
#include "targets/inkling2/impl/model.h"
#include "family/impl/runtime/visit_round.h"
#include "family/impl/runtime/dspark_round.h"

#include <api/family/runtime.h>
#include <api/family/text_geometry.h>
#include "core/linear_attention_state.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace sinfer::targets::inkling2::detail {

using GraphExecutionProfile = family::GraphExecutionProfile;

struct Variant {
    using WeightsProfile                 = detail::WeightsProfile;
    using TextConfig                     = detail::TextConfig;
    using VisionConfig                   = detail::VisionConfig;
    using DFlashConfig                   = detail::DFlashConfig;
    using ModelView                      = detail::RuntimeModelView;
    using FullAttentionProjectionWeights = detail::VisitPayload;
    using GdnProjectionWeights           = detail::NoGdnPayload;
    using PostMixerWeights               = detail::MoePayload;
    using MtpAttentionProjectionWeights  = detail::VisitPayload;
    using MtpPostMixerWeights            = detail::MoePayload;
    using VisionWeights                  = family::VisionWeights;
    using GraphExecutionProfile          = detail::GraphExecutionProfile;

    static constexpr float attention_scale                     = kAttentionScale;
    static constexpr float gdn_scale                           = kGdnScale;
    static constexpr std::uint32_t prefill_chunk_alignment     = kPrefillChunkAlignment;
    static constexpr std::uint32_t maximum_mtp_draft_tokens    = kMaximumMtpDraftTokens;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = kMaximumDFlashDraftTokens;
    static constexpr std::uint32_t maximum_context             = kNativeContext;
    static constexpr bool supports_dflash                      = DFlashConfig::supported;
    /// Plain RMSNorm weights (`y = x * rstd * w`), never `1 + w`.
    static constexpr bool norm_unit_offset = false;
    static constexpr bool applies_rotary   = false;

    // ---- the visit schedule (family/impl/runtime/visit_round.h) ----
    static constexpr bool visit_schedule = true;
    /// Logits stay FP32 after the softcap (the reference's head_dtype float32).
    static constexpr bool logits_fp32 = true;
    /// `--kv-cache-dtype auto` resolves to FP8 e4m3 (unit scale) for this target.
    static constexpr bool kv_storage_fp8_default = true;

    /// Runs visits [round.first_visit, round.last_visit) over the round (DESIGN-target.md 1.2 / 1.4).
    static void run_visits(const ModelView& model, family::VisitRound& round);
    /// Workspace one `run_visits` call needs at the widest round of the phase.
    /// Persistent state for the compute stream: the MoE op's `InklingMoeOptions::state` (zeroed once by the program).
    [[nodiscard]] static std::size_t visit_target_state_bytes();
    [[nodiscard]] static std::size_t visit_workspace_capacity_bytes(const family::TextGeometry& geometry,
                                                                    family::TextPhase phase,
                                                                    std::int32_t batch_size,
                                                                    std::int32_t max_width,
                                                                    std::int32_t max_columns,
                                                                    std::uint32_t max_visible_keys,
                                                                    bool lora_enabled);
    /// The conv state: one "state layer" per visit, [K 1024 | V 1024 | attn 2304 | mlp 2304] x 3 taps.
    [[nodiscard]] static LinearAttentionStatePoolSpec visit_state_spec(const family::TextGeometry& geometry,
                                                                     std::int32_t slots);
    /// The KV plane windows (the window-bounded KV hook): 1,024 for the 40 local visits, 0 for the 8 global ones.
    [[nodiscard]] static std::vector<std::int32_t> kv_layer_windows(const family::TextGeometry& geometry);

    // ---- DSpark (family/impl/runtime/dspark_round.h, impl/dspark.cpp): the drafter through the DFlash
    // runtime; its draft KV = text-pool planes 48 / 49 / 50 (draft layers 0 / 1 / 2) when geometry.dflash is set ----
    static constexpr bool dspark_drafter              = true;
    /// Measured DSpark round graph (262,144 x 8 lanes: 20 MiB for 8 exact-b graphs at k = 7, 80 MiB for the
    /// 32 of --spec-adaptive = 2.5 MiB each; 2.0 MiB at 1 lane): 8 MiB per class (3.2x margin) instead of
    /// the family's 64 / 96 MiB.
    static constexpr std::uint64_t dflash_graph_allowance_per_class_bytes = 8ULL * 1024ULL * 1024ULL;
    static constexpr std::uint32_t dspark_first_plane = TextConfig::layers;
    /// {1032, 0, 1032} (block-anchored local windows, the global draft layer) under `--speculative dflash`, else {}.
    [[nodiscard]] static std::vector<std::int32_t> extra_kv_planes(const family::TextGeometry& geometry,
                                                                   const family::StartupFeatures& features);
    static void dspark_append(const ModelView& model, const family::DSparkRuntime& runtime,
                              const family::DSparkAppendArgs& args);
    static void dspark_propose(const ModelView& model, const family::DSparkRuntime& runtime,
                               const family::DSparkProposeArgs& args);
    [[nodiscard]] static std::size_t dspark_append_workspace_bytes(std::int32_t columns);
    /// The content kind a lane is writing, from the last content marker of the current model message: 0 tool-call
    /// JSON, 1 message structure, 2 thinking (also: no marker within 4,096 tokens), 3 answer text.
    [[nodiscard]] static std::uint8_t dspark_content_kind(std::span<const TokenId> ledger);
    /// The draft cap of a lane under --spec-adaptive. stats == nullptr (the default policy "static"): per content kind
    /// (a CPU k-policy study) -- tool-call JSON 7, structure 7, thinking 3, text 2. Otherwise (opt-in policy "lane"):
    /// the window of {0, 1, 2, 3, 7} with the most tokens per unit of 1-stream round time at this request's own
    /// acceptance on the kind (family::DSparkLaneStats).
    [[nodiscard]] static std::uint32_t dspark_draft_cap(std::span<const TokenId> ledger,
                                                        const family::DSparkLaneStats* stats = nullptr);
    [[nodiscard]] static std::size_t dspark_propose_workspace_bytes(std::int32_t batch, std::uint32_t max_visible_keys);

    /// A DFlash checkpoint drafter's block rows (family dflash_impl.h): BF16 [2304, T] = embed_norm(embed[ids]), the
    /// target's own input rows (SGLang's Inkling get_input_embeddings folds the norm in). Measured on
    /// incoai/Inkling-2-Mini-DFlash2: 6.8 tokens / round with the norm, 1.02 with the bare rows.
    /// SUROGATE_SERVE_INKLING_DFLASH_EMBED=raw takes the bare table rows (A/B only).
    static void dflash_block_embedding(const ModelView& model, const Tensor& ids, Tensor& out, cudaStream_t stream);

    // ---- residual hooks (ResidualHooks<Variant>) ----
    /// Slot 0 of the stack = embed_norm(embed[ids]); the other slots are written by the visits.
    static void embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual,
                               WorkspaceArena& workspace, cudaStream_t stream);
    /// Visual embeddings replace slot 0 (the normalized token embedding) of their columns, as vLLM's
    /// _merge_multimodal_embeddings replaces embed_norm(embed[ids]); slots 1-6 are the visits'.
    static void scatter_visual(const ModelView& model, const Tensor& visual, const Tensor& indices, Tensor& residual,
                               cudaStream_t stream);
    /// The final output mix: AttnRes over slots [0, 1, 2, 3] + slot 6 with the output query and the final norm.
    static void final_residual_mix(const ModelView& model, const Tensor& residual, Tensor& hidden,
                                   WorkspaceArena& workspace, cudaStream_t stream);
    /// logits FP32 [output_rows, T] = softcap30(hidden . unembed^T) in fp32 (`inkling_lm_head`).
    static void lm_head(const ModelView& model, const Tensor& hidden, Tensor& logits, cudaStream_t stream);
    static void prepare_lm_head(std::int32_t max_columns);
    /// The DFlash drafter's full-vocabulary head through the LM head's 4-bit proxy (BF16 [output_rows, T], before
    /// the softcap, as ops::linear writes it): SUROGATE_SERVE_DFLASH_DRAFT_HEAD=int4. False: the caller's linear.
    static bool draft_head_logits(const ModelView& model, const Tensor& hidden, Tensor& logits, cudaStream_t stream);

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

} // namespace sinfer::targets::inkling2::detail
