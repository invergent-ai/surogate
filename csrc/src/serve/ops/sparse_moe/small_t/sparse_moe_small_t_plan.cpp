#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"

#include "core/device.h"
#include "core/layout.h"

#include <stdexcept>
#include <cstdlib>
#include <atomic>

namespace sinfer::ops::detail {

bool sparse_moe_uses_small_t(std::int32_t tokens) noexcept {
    return tokens >= kSparseMoeSmallTMin && tokens <= kSparseMoeSmallTMax;
}

namespace {
std::atomic<int> expert_major_override{0};
} // namespace

bool sparse_moe_expert_major_enabled() noexcept {
    const int forced = expert_major_override.load(std::memory_order_relaxed);
    if (forced != 0) { return forced > 0; }
    static const bool enabled = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_MOE_EXPERT_MAJOR");
        return raw == nullptr || raw[0] != '0';
    }();
    return enabled;
}

void sparse_moe_set_expert_major_override(int mode) noexcept {
    expert_major_override.store(mode, std::memory_order_relaxed);
}

namespace {
std::atomic<long> expert_major_round_count{0};
} // namespace

long sparse_moe_expert_major_rounds() noexcept {
    return expert_major_round_count.load(std::memory_order_relaxed);
}

void sparse_moe_count_expert_major_round() noexcept {
    expert_major_round_count.fetch_add(1, std::memory_order_relaxed);
}

std::size_t sparse_moe_small_t_workspace_bytes(const SparseMoeGeometry& geometry,
                                               std::int32_t tokens, bool adapters) {
    if (!sparse_moe_uses_small_t(tokens)) {
        throw std::invalid_argument("sparse_moe small-T: tokens must be in [2,46]");
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_sparse_moe_small_t_workspace(layout, geometry, tokens, adapters);
    return layout.peak_bytes(1);
}

SparseMoeSmallTPlan resolve_sparse_moe_small_t_plan(const SparseMoeGeometry& geometry,
                                                    std::int32_t tokens, QType routed_gate_up,
                                                    QType routed_down) {
    if (!sparse_moe_uses_small_t(tokens)) {
        throw std::invalid_argument("sparse_moe small-T: unsupported token count");
    }
    const bool main_profile =
        routed_gate_up == QType::Q4G64_F16S &&
        (routed_down == QType::Q5G64_F16S || routed_down == QType::Q6G64_F16S);
    const bool w8_profile =
        routed_gate_up == QType::W8G32_F16S && routed_down == QType::W8G32_F16S;
    const bool nvfp4_profile = routed_gate_up == QType::NVFP4 && routed_down == QType::NVFP4;
    // A GGML K-quant decodes eight consecutive values per lane, the same shape W8 and NVFP4 use,
    // so it runs the generic schedules rather than the three-path split, which is Q4/Q5-specific.
    // Every GGML block format the codec decodes, which is the whole set the artifact can
    // store: the seam addresses a block and a lane within it, so a 32-value block is four
    // lanes where a superblock is thirty-two.
    const auto is_ggml_k = [](QType qtype) { return detail::ggml::is_ggml_qtype(qtype); };
    const bool ggml_k_profile = is_ggml_k(routed_gate_up) && is_ggml_k(routed_down);
    const bool fp8_profile    = sparse_moe_routed_fp8_profile(routed_gate_up, routed_down);
    if (!main_profile && !w8_profile && !nvfp4_profile && !ggml_k_profile && !fp8_profile) {
        throw std::invalid_argument("sparse_moe small-T: unsupported routed codec profile");
    }
    SparseMoeSmallTPlan plan{tokens, sparse_moe_small_t_workspace_bytes(geometry, tokens)};
    if (nvfp4_profile) {
        // NVFP4 has no three-path split kernel (that schedule is Q4/Q5-specific), so it takes
        // the same generic schedules W8 uses: one CTA per path when the round is narrow, all
        // paths in one CTA once there are enough tokens to fill it. A device with few SMs fills
        // with all-path CTAs from two tokens: on a GB10 (48 SMs, Qwen4-35B-A3B's experts, cold
        // L2) a three-token gate/up took 106 us as one CTA per path and 89 us as one CTA per
        // token (T=2: 82 / 73, T=5: 157 / 120), the same bits -- each path's dot is computed
        // alike either way.
        static const int sm_count = current_device_sm_count(0);
        const bool few_sms        = sm_count > 0 && sm_count < 96;
        plan.d3_schedule = tokens <= 5 && !few_sms ? SparseMoeSmallTD3Schedule::Paths1
                                                   : SparseMoeSmallTD3Schedule::PathsAll;
        plan.d4_schedule =
            tokens <= 2 ? SparseMoeSmallTD4Schedule::Rows1 : SparseMoeSmallTD4Schedule::Rows4;
        return plan;
    }
    if (ggml_k_profile) {
        plan.d3_schedule = tokens <= 5 ? SparseMoeSmallTD3Schedule::Paths1
                                       : SparseMoeSmallTD3Schedule::PathsAll;
        plan.d4_schedule =
            tokens <= 8 ? SparseMoeSmallTD4Schedule::Rows1 : SparseMoeSmallTD4Schedule::Rows4;
        return plan;
    }
    if (w8_profile || fp8_profile) {
        // PathsAll puts every routed path and the shared path in one CTA; Paths1 gives each
        // its own CTA. Both exist for every geometry, unlike the three-path split.
        plan.d3_schedule = tokens <= 5 ? SparseMoeSmallTD3Schedule::Paths1
                                       : SparseMoeSmallTD3Schedule::PathsAll;
        plan.d4_schedule =
            tokens <= 8 ? SparseMoeSmallTD4Schedule::Rows1 : SparseMoeSmallTD4Schedule::Rows4;
        return plan;
    }
    plan.d3_schedule = SparseMoeSmallTD3Schedule::Paths3;
    if (routed_down == QType::Q5G64_F16S) {
        plan.d4_schedule = tokens <= 2   ? SparseMoeSmallTD4Schedule::Rows1
                           : tokens <= 5 ? SparseMoeSmallTD4Schedule::Rows2
                                         : SparseMoeSmallTD4Schedule::Rows4;
    } else {
        plan.d4_schedule = tokens <= 2    ? SparseMoeSmallTD4Schedule::Rows1
                           : tokens <= 11 ? SparseMoeSmallTD4Schedule::Rows2
                                          : SparseMoeSmallTD4Schedule::Rows4;
    }
    return plan;
}

} // namespace sinfer::ops::detail
