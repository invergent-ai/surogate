#pragma once

// NemoChonk-Nano (Mistral 5 Nano, vLLM `mistral_large5`) compile-time constants. The served geometry counts BLOCKS:
// 40 of them, each one mixer (32 gated delta product, 8 sparse MQA) plus the FFN that follows it in the checkpoint's
// hybrid_layer_pattern (4 dense, 28 MoE, 8 none). The residual is 3 wide streams of 3072.

#include <api/family/vision.h>

#include <cstdint>

namespace sinfer::targets::nemochonk::detail {

struct TextConfig {
    static constexpr int hidden      = 3072;
    static constexpr int streams     = 3;
    static constexpr int residual    = streams * hidden;
    static constexpr int layers      = 40; ///< blocks
    static constexpr int gdp_blocks  = 32; ///< state layers (one per GDP block)
    static constexpr int fold_columns = 64; ///< columns of one commit-time GDP replay chunk
    static constexpr int output_rows = 262144;
    static constexpr int query_heads = 16;
    static constexpr int kv_heads    = 1;
    static constexpr int head_dim    = 256;
    static constexpr int q_rows      = query_heads * head_dim;           // 4096
    static constexpr int qkv_rows    = q_rows + 2 * kv_heads * head_dim; // 4608
    // DSA lightning indexer (params.json dsa): per query 4 heads of 128 (LayerNorm'd input), one 128-wide key per
    // token (LayerNorm'd), score = sum_h w_h relu(q_h . k), keys and queries in e4m3 with a power-of-two scale each
    // (dsa.fp8_indexer), the top 2048 positions attended.
    static constexpr int ix_heads    = 4;
    static constexpr int ix_head_dim = 128;
    static constexpr int ix_top_k    = 2048;
    static constexpr float ix_eps    = 1e-6F;
    // gated delta product
    static constexpr int gdp_heads       = 24;
    static constexpr int gdp_key_dim     = 128;
    static constexpr int gdp_value_dim   = 64;
    static constexpr int gdp_householder = 3;
    static constexpr int gdp_conv_kernel = 4;
    static constexpr int gdp_q_rows      = gdp_heads * gdp_key_dim;                   // 3072
    static constexpr int gdp_k_rows      = gdp_heads * gdp_householder * gdp_key_dim; // 9216
    static constexpr int gdp_v_rows      = gdp_heads * gdp_householder * gdp_value_dim; // 4608
    static constexpr int gdp_conv_rows   = gdp_q_rows + gdp_k_rows + gdp_v_rows;      // 16896
    static constexpr int gdp_gate_row    = gdp_conv_rows;                             // output gate [1536]
    static constexpr int gdp_out_rows    = gdp_heads * gdp_value_dim;                 // 1536
    static constexpr int gdp_decay_row   = gdp_gate_row + gdp_out_rows;               // 18432
    static constexpr int gdp_beta_row    = gdp_decay_row + gdp_heads;                 // 18456
    static constexpr int gdp_in_rows     = gdp_beta_row + gdp_heads * gdp_householder; // 18528
    /// The converter stores in_proj with zero rows up to a multiple of 64 (18560): the W8 MMA routes need whole 64s,
    /// and 18528 rows kept SIMT at every width (984 us at 16 columns against 339). Older artifacts keep 18528; the
    /// projection's column stride is the stored row count, the visit records always use this one.
    static constexpr int gdp_in_stored   = (gdp_in_rows + 63) / 64 * 64;               // 18560
    // FFNs
    static constexpr int dense_intermediate = 12288;
    static constexpr int experts            = 512;
    static constexpr int experts_per_token  = 10;
    static constexpr int expert_hidden      = 4096;
    static constexpr int latent             = 768;
    static constexpr int shared_hidden      = 4096;
    static constexpr float routed_scale     = 3.16F;
    static constexpr float clamp            = 16.0F;
    static constexpr float max_forget       = 0.1F;
    static constexpr float rms_epsilon      = 1.0e-5F;
};
static_assert(TextConfig::gdp_in_rows == 18528);

struct VisionConfig : family::VisionBackboneConfig {
    static constexpr int output_hidden = TextConfig::hidden;
};

struct DFlashConfig {
    static constexpr bool supported = false;
};

inline constexpr float kAttentionScale                   = 0.0625F;               // 256^-0.5
inline constexpr float kGdnScale                         = 0.08838834764831845F;  // 128^-0.5
inline constexpr std::uint32_t kPrefillChunkAlignment    = 64;
inline constexpr std::uint32_t kMaximumMtpDraftTokens    = 3; ///< params.json mtp.depth
inline constexpr std::uint32_t kMaximumDFlashDraftTokens = 0;
inline constexpr std::uint32_t kNativeContext            = 1048576;

/// LoRA ports of a GDP block's fused in-projection (gdp_in: wqkv | wo_gate | w_decay | w_beta rows), one bank each; every
/// other projection takes port 0 of its own weight, MQA's fused wqkv ports 0 / 1 / 2 (wq / wk / wv).
inline constexpr std::int32_t kGdpQkvPort   = 0;
inline constexpr std::int32_t kGdpGatePort  = 1;
inline constexpr std::int32_t kGdpDecayPort = 2;
inline constexpr std::int32_t kGdpBetaPort  = 3;

} // namespace sinfer::targets::nemochonk::detail
