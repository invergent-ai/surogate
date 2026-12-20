#pragma once

// NemoChonk-Nano weight bindings: the artifact objects of surogate/serve/convert/nemochonk/convert.py, bound per
// block, and the device views the forward reads.

#include "targets/nemochonk/impl/config.h"
#include "targets/nemochonk/impl/kernels.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/typed_binding.h"
#include "core/tensor.h"

#include <api/family/frontend_resources.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sinfer::targets::nemochonk::load {

enum class Mixer : std::uint8_t { Gdp, Mqa };
enum class Ffn : std::uint8_t { None, Dense, Moe };

/// `nemochonk/config.json`: the block schedule the converter wrote.
struct BlockSchedule {
    Mixer mixer = Mixer::Gdp;
    Ffn ffn     = Ffn::None;
};
[[nodiscard]] std::vector<BlockSchedule> parse_schedule(std::span<const std::byte> json);

struct ExpertBankPlan {
    artifact::ObjectHandle bank;
    artifact::ObjectHandle second;
};

/// What one engine keeps on its device. A whole-model engine keeps every object; a pipeline stage keeps its own blocks
/// and the globals its place in the pipeline needs. Everything else is validated only (it costs the device nothing).
struct BindOptions {
    std::int32_t first_block = 0;                   ///< resident blocks [first_block, last_block)
    std::int32_t last_block  = detail::TextConfig::layers;
    std::int32_t stage_last  = detail::TextConfig::layers; ///< the stage's own end (last_block stops at the depth)
    bool embedding  = true; ///< text/embedding
    bool head       = true; ///< text/output_head, text/final_norm, text/readout
    bool mtp        = true; ///< mtp/* (when the artifact carries the head)
    bool draft_head = true; ///< text/draft_head + its token ids (when the artifact carries them)
};

/// The placement of the engine that runs blocks [first, last) of the 40 (0 / 0: the whole model, one card).
///  - The blocks in the range are resident, up to `depth` (the served depth, 40 unless the parity-only
///    SUROGATE_SERVE_NEMO_DEPTH truncates the model; blocks at or past it are validated only and never run).
///  - The stage holding the last block holds the LM head, the final norm and the stream read-out, and, under
///    --spec mtp, the MTP head.
///  - The embedding is on the first stage, and also on the last one under --spec mtp: the MTP head embeds the
///    tokens it drafts from.
/// Throws on a range outside 0..40 or a depth outside 1..40.
[[nodiscard]] BindOptions stage_bind_options(std::int32_t first, std::int32_t last, bool mtp,
                                             std::int32_t depth = detail::TextConfig::layers);

struct BlockPlan {
    BlockSchedule kind;
    bool resident = true;         ///< on this engine's device (a pipeline stage's own block), else validated only
    std::int32_t mixer_index = 0; ///< GDP ordinal (state layer) or attention ordinal (KV plane)
    artifact::ObjectHandle attn_read, attn_write, attn_retention, attn_norm;
    // GDP
    std::optional<artifact::LinearBinding> gdp_in, gdp_wo;
    std::int32_t gdp_in_rows = 0; // stored in_proj rows (C::gdp_in_rows, or C::gdp_in_stored padded)
    artifact::ObjectHandle gdp_conv, gdp_a_log, gdp_dt_bias, gdp_o_norm;
    // MQA + its DSA indexer (LayerNorm'd query projection, key projection, per-head weights, key LayerNorm)
    std::optional<artifact::LinearBinding> wqkv, wo;
    std::optional<artifact::LinearBinding> ix_wq, ix_wk, ix_weights;
    artifact::ObjectHandle ix_q_norm, ix_q_norm_bias, ix_k_norm, ix_k_norm_bias;
    // FFN
    artifact::ObjectHandle ffn_read, ffn_write, ffn_retention, ffn_norm;
    std::optional<artifact::LinearBinding> w1, w2;                                   // dense
    artifact::ObjectHandle shortcut_read, shortcut_norm, router_bias, latent_norm;    // MoE
    std::optional<artifact::LinearBinding> gate, latent_down, latent_up, shared_w1, shared_w2;
    ExpertBankPlan experts_w1, experts_w2;
};

/// The MTP draft head (`mtp/*`): one MQA + shortcut-MoE layer on a single residual stream (no wide reads/writes),
/// fed by fc([norm_e(embed(token)); norm_h(h)]) and closed by `norm`.
struct MtpPlan {
    BlockPlan block;
    artifact::LinearBinding fc;
    artifact::ObjectHandle norm_e, norm_h, norm;
};

struct BindingPlan {
    BindOptions options;
    std::vector<BlockPlan> blocks;
    std::optional<MtpPlan> mtp; ///< when the artifact carries the head and this engine keeps it
    /// The shortlist draft head (text/draft_head [draft_vocab, 3072] + its token ids), when the artifact carries it.
    std::optional<artifact::LinearBinding> draft_head;
    artifact::ObjectHandle draft_ids;
    std::int32_t draft_vocab = 0;
    artifact::LinearBinding embedding, output_head;
    artifact::ObjectHandle final_norm, readout;
    artifact::ObjectHandle config, params;
    family::FrontendResourcePlan frontend;
};

[[nodiscard]] BindingPlan bind_artifact(artifact::Binder& binder, const BindOptions& options = {});

struct BlockWeights {
    BlockSchedule kind;
    bool resident            = true; ///< false: another stage's block (or past the served depth); its views are empty
    std::int32_t index       = 0;
    std::int32_t mixer_index = 0;
    const void* attn_read      = nullptr;
    const void* attn_write     = nullptr;
    const void* attn_retention = nullptr;
    const void* attn_norm      = nullptr;
    // GDP
    Weight gdp_in, gdp_wo;
    const void* gdp_conv    = nullptr;
    const void* gdp_a_log   = nullptr;
    const void* gdp_dt_bias = nullptr;
    const void* gdp_o_norm  = nullptr;
    // MQA
    Weight wqkv, wo;
    // DSA indexer: q = wq . LayerNorm(x) [4 x 128], k = LayerNorm(wk . x) [128], head weights = weights . x [4]
    Weight ix_wq, ix_wk, ix_weights;
    const void* ix_q_norm      = nullptr;
    const void* ix_q_norm_bias = nullptr;
    const void* ix_k_norm      = nullptr;
    const void* ix_k_norm_bias = nullptr;
    // FFN
    const void* ffn_read      = nullptr;
    const void* ffn_write     = nullptr;
    const void* ffn_retention = nullptr;
    const void* ffn_norm      = nullptr;
    Weight w1, w2;
    const void* shortcut_read = nullptr;
    const void* shortcut_norm = nullptr;
    const float* router_bias  = nullptr;
    const void* latent_norm   = nullptr;
    Weight gate, latent_down, latent_up, shared_w1, shared_w2;
    kernels::Nvfp4Bank experts_w1, experts_w2;
};

struct MtpWeights {
    BlockWeights block; ///< attn_norm / wqkv / wo / ffn_norm / shortcut_norm and the MoE; no wide-residual vectors
    Weight fc;          ///< [3072, 6144]
    const void* norm_e = nullptr;
    const void* norm_h = nullptr;
    const void* norm   = nullptr;
};

struct Weights {
    std::vector<BlockWeights> blocks; ///< all 40; only this engine's own are resident
    /// The resident blocks [first_block, last_block); empty when a stage lies past the served depth.
    std::int32_t first_block = 0;
    std::int32_t last_block  = 0;
    std::int32_t stage_last  = 0; ///< the stage's end: the round's last visit

    bool has_embedding = false;
    bool has_head      = false;
    Weight embedding, output_head; ///< empty unless has_embedding / has_head
    const void* final_norm = nullptr;
    const void* readout    = nullptr;
    std::int32_t gdp_blocks = 0; ///< resident blocks of each mixer
    std::int32_t mqa_blocks = 0;
    std::optional<MtpWeights> mtp;
    std::optional<Weight> draft_head;
    const std::int32_t* draft_ids = nullptr;
    std::int32_t draft_vocab      = 0;
};

[[nodiscard]] Weights load_weights(const BindingPlan& plan, const artifact::MaterializedArtifact& m);

} // namespace sinfer::targets::nemochonk::load
