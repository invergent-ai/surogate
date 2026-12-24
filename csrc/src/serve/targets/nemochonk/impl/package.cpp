// NemoChonk-Nano package: the registry's questions for the `nemochonk` artifact.

#include <api/targets/nemochonk/package.h>
#include <api/family/frontend_resources.h>
#include <api/family/prepared_prompt.h>
#include <api/family/startup_features.h>

#include "api/ops/lora_store.h"
#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "family/impl/lora_bind.h"
#include "targets/nemochonk/impl/model.h"
#include "targets/nemochonk/impl/variant.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sinfer::targets::nemochonk::detail {

SINFER_TARGET_LOAD_PIMPL();

} // namespace sinfer::targets::nemochonk::detail

namespace sinfer::targets::nemochonk {
namespace {

/// The release card: temperature 1.0, top_p 1.0, min_p 0.005 (reasoning effort is a prompt setting, not a mode).
constexpr ModelSamplingDefaults kNemoDefaults{
    .thinking     = {.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F,
                     .presence_penalty = 0.0F, .frequency_penalty = 0.0F},
    .non_thinking = {.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F,
                     .presence_penalty = 0.0F, .frequency_penalty = 0.0F},
};

/// SUROGATE_SERVE_NEMO_DEPTH=<N> (parity work only): serve the first N blocks, the LM head reading the residual after
/// block N - 1; the other blocks are validated only and never run. It makes a model that fits one card out of one
/// that does not, so that a pipeline split can be checked token for token against the single-card engine.
std::int32_t served_depth() {
    const char* raw = std::getenv("SUROGATE_SERVE_NEMO_DEPTH");
    if (raw == nullptr || *raw == '\0') { return detail::TextConfig::layers; }
    char* end         = nullptr;
    const long depth  = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || depth < 1 || depth > detail::TextConfig::layers) {
        throw std::invalid_argument("SUROGATE_SERVE_NEMO_DEPTH must be a block count in 1.." +
                                    std::to_string(detail::TextConfig::layers));
    }
    static const bool announced = [depth] {
        std::fprintf(stderr, "nemochonk: WARNING SUROGATE_SERVE_NEMO_DEPTH=%ld serves the first %ld of %d blocks "
                             "(parity checks only; the output is not the model's)\n",
                     depth, depth, detail::TextConfig::layers);
        return true;
    }();
    (void)announced;
    return static_cast<std::int32_t>(depth);
}

/// The release's sublayers of each block: `layers.<m>.*` names the mixer sublayer, a dense FFN its own sublayer
/// `layers.<f>.ffn.*` (f = m + 1), an MoE FFN the mixer's (f = m) -- the names the trainer exports adapters under
/// (csrc/src/runtime/dsl/dsl_model.cpp, nemochonk_lora_module_names).
struct Sublayers {
    int mixer      = -1;
    int ffn        = -1;
    char kind_mixer = 0;   ///< 'M' GDP, '*' MQA
    char kind_ffn   = 0;   ///< '-' dense, 'E' MoE, 0 none
};
std::vector<Sublayers> release_sublayers() {
    constexpr std::string_view kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    std::vector<Sublayers> out;
    for (std::size_t i = 0; i < kPattern.size(); ++i) {
        const char c = kPattern[i];
        if (c == 'M' || c == '*') {
            out.push_back({static_cast<int>(i), -1, c, 0});
        } else if (c == '-' || c == 'E') {
            out.back().ffn      = c == '-' ? static_cast<int>(i) : out.back().mixer;
            out.back().kind_ffn = c;
        }
    }
    return out;
}

/// Adapter bindings under the trainer's export names, for this engine's resident blocks (a pipeline stage binds its own;
/// the store is per device). Every bank is plain LoRA (A and B; alpha / r folded into A by the store). GDP: one fused
/// in-projection, four banks over its row ranges (kGdpQkvPort ..); MQA: wq / wk / wv over the fused wqkv (ports 0..2),
/// wo; FFNs: w1 / w2, the shared expert, the latent projections; the routed experts: a bank table keyed on the w1
/// codes, (w1, w2) per expert, which forward.cpp's expert kernels read. Frozen, no bank: the router, the DSA indexer,
/// the norms and wide-residual vectors, the embedding, the head and the MTP block.
void bind_lora(const detail::LoadedModelData& data, const EngineOptions& options) {
    if (!options.lora_enable && options.lora_payloads.empty()) { return; }
    using C       = detail::TextConfig;
    using Binding = ops::LoraStore::ModuleBinding;
    ops::LoraStore& store = ops::lora_store_for_current_device();
    family::configure_lora_store(store, options);
    const std::int32_t expert_rank = static_cast<std::int32_t>(options.lora_max_expert_rank);
    if (expert_rank < 0 || expert_rank > store.max_rank()) {
        throw std::invalid_argument("nemochonk expert LoRA: --max-expert-lora-rank must lie in [0, --max-lora-rank]");
    }
    if ((expert_rank > 0 ? expert_rank : store.max_rank()) > kernels::kMaxExpertLoraRank) {
        throw std::invalid_argument("nemochonk expert LoRA supports an expert rank up to " +
                                    std::to_string(kernels::kMaxExpertLoraRank) +
                                    " (--max-lora-rank, or --max-expert-lora-rank when it is set)");
    }
    const std::vector<Sublayers> sub = release_sublayers();
    if (sub.size() != data.weights.blocks.size()) {
        throw std::logic_error("nemochonk: the release pattern and the loaded blocks disagree");
    }
    for (const load::BlockWeights& b : data.weights.blocks) {
        if (!b.resident) { continue; }
        const Sublayers& sl = sub.at(static_cast<std::size_t>(b.index));
        const int m = sl.mixer;
        const int f = sl.ffn;
        // The names come from the release pattern: refuse a loaded block whose kind the pattern does not give it.
        const bool mixer_ok = (sl.kind_mixer == 'M') == (b.kind.mixer == load::Mixer::Gdp);
        const bool ffn_ok   = sl.kind_ffn == '-' ? b.kind.ffn == load::Ffn::Dense
                            : sl.kind_ffn == 'E' ? b.kind.ffn == load::Ffn::Moe
                                                 : b.kind.ffn == load::Ffn::None;
        if (!mixer_ok || !ffn_ok) {
            throw std::logic_error("nemochonk LoRA: block " + std::to_string(b.index) +
                                   " does not match the release pattern the adapter names come from");
        }
        const std::string a = "attention.";
        if (b.kind.mixer == load::Mixer::Gdp) {
            store.register_module(m, a + "wqkv", {b.gdp_in.qdata, detail::kGdpQkvPort, C::hidden, C::gdp_conv_rows});
            store.register_module(m, a + "wo_gate", {b.gdp_in.qdata, detail::kGdpGatePort, C::hidden, C::gdp_out_rows});
            store.register_module(m, a + "w_decay", {b.gdp_in.qdata, detail::kGdpDecayPort, C::hidden, C::gdp_heads});
            store.register_module(m, a + "w_beta", {b.gdp_in.qdata, detail::kGdpBetaPort, C::hidden,
                                                    C::gdp_heads * C::gdp_householder});
            store.register_module(m, a + "wo", {b.gdp_wo.qdata, 0, C::gdp_out_rows, C::hidden});
        } else {
            store.register_module(m, a + "wq", {b.wqkv.qdata, 0, C::hidden, C::q_rows});
            store.register_module(m, a + "wk", {b.wqkv.qdata, 1, C::hidden, C::head_dim});
            store.register_module(m, a + "wv", {b.wqkv.qdata, 2, C::hidden, C::head_dim});
            store.register_module(m, a + "wo", {b.wo.qdata, 0, C::q_rows, C::hidden});
        }
        if (b.kind.ffn == load::Ffn::Dense) {
            store.register_module(f, "ffn.ffn.w1", {b.w1.qdata, 0, C::hidden, C::dense_intermediate});
            store.register_module(f, "ffn.ffn.w2", {b.w2.qdata, 0, C::dense_intermediate, C::hidden});
        } else if (b.kind.ffn == load::Ffn::Moe) {
            store.register_module(f, "routed_expert_down_proj", {b.latent_down.qdata, 0, C::hidden, C::latent});
            store.register_module(f, "routed_expert_up_proj", {b.latent_up.qdata, 0, C::latent, C::hidden});
            store.register_module(f, "shared_experts.w1", {b.shared_w1.qdata, 0, C::hidden, C::shared_hidden});
            store.register_module(f, "shared_experts.w2", {b.shared_w2.qdata, 0, C::shared_hidden, C::hidden});
            const void* key = b.experts_w1.codes;
            std::vector<Binding> table;
            table.reserve(2 * static_cast<std::size_t>(C::experts));
            for (std::int32_t e = 0; e < C::experts; ++e) {
                Binding w1{key, 2 * e, C::latent, C::expert_hidden};
                Binding w2{key, 2 * e + 1, C::expert_hidden, C::latent};
                w1.rank = w2.rank = expert_rank; // 0: the store's max_rank; the expert kernels read each bank's rank
                const std::string prefix = "experts." + std::to_string(e) + ".";
                store.register_module(f, prefix + "w1", w1);
                store.register_module(f, prefix + "w2", w2);
                table.push_back(w1);
                table.push_back(w2);
            }
            store.register_bank_table(key, table);
        }
    }
    family::finish_lora_bind(store, options);
}

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kNemoDefaults; }
    throw std::runtime_error("model '" + std::string(model) + "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

std::uint32_t Package::maximum_context() noexcept { return detail::Variant::maximum_context; }

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.architecture != target_key || (identity.weights_id != "release-bf16-trunk+nvfp4-experts" &&
                                                  identity.weights_id != "w8-trunk+nvfp4-experts")) {
        throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                                 "' is not supported by target '" + std::string(target_key) + "'");
    }
    return WeightsProfile::Bf16TrunkNvfp4Experts;
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options, WeightsProfile weights_profile) {
    // A pipeline stage runs blocks [first, last) of the 40 and keeps only those and the globals its place needs
    // (load::stage_bind_options); the family hands the 3-stream residual across each boundary.
    const bool stage = options.pipeline_stage_first != 0 || options.pipeline_stage_last != 0;
    if (stage && options.enable_vision) {
        throw std::invalid_argument(
            "nemochonk: images are served on one card only; drop --vision to split the model over --devices");
    }
    if (options.host_moe_layers != 0 || options.resident_layer_limit().has_value() || options.offload_vision ||
        options.offload_embeddings || options.offload_output_head) {
        throw std::invalid_argument("nemochonk: host-memory offload (--host-moe-layers, --gpu-layers, --offload-*) is "
                                    "not served for this model; use more cards in --devices");
    }
    if (options.speculative.backend != SpeculativeBackend::None && options.speculative.backend != SpeculativeBackend::Mtp) {
        throw std::invalid_argument("nemochonk: only --spec mtp is served");
    }
    detail::ArtifactLoadPlan plan;
    load::BindOptions bind = load::stage_bind_options(options.pipeline_stage_first, options.pipeline_stage_last,
                                                      options.speculative.backend == SpeculativeBackend::Mtp,
                                                      served_depth());
    bind.draft_head        = family::startup_features(options).optimized_proposal();
    plan.bindings.plan     = load::bind_artifact(binder, bind);
    family::bind_pixtral_vision(binder, plan.bindings.vision, detail::TextConfig::hidden, options.enable_vision);
    plan.bindings.geometry = detail::served_geometry(binder.reader());
    // The MTP head attends over its own KV plane: one layer, the trunk's MQA shape (1 KV head x 256).
    if (options.speculative.backend == SpeculativeBackend::Mtp && plan.bindings.geometry.mtp_layers != 1) {
        throw std::invalid_argument("nemochonk: --spec mtp needs an artifact with the mtp/* head (convert it again)");
    }
    plan.bindings.features = family::startup_features(options);
    plan.materialization   = binder.finish();
    return LoadPlan(std::make_unique<LoadPlan::Impl>(weights_profile, std::move(plan)));
}

SINFER_TARGET_CONSTRUCT_LOADED_MODEL();

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    bind_lora(model.impl_->data, options);
    return family::make_frontend(model.impl_->data.frontend,
                                 family::FrontendOptions{
                                     .vision_enabled           = model.impl_->data.runtime.features.vision,
                                     .max_context              = options.max_context,
                                     .media_cache_bytes        = options.media_cache_bytes,
                                     .media_live_bytes         = options.media_live_bytes,
                                     .media_preprocess_threads = options.media_preprocess_threads,
                                     .chat_template_override   = options.chat_template_override,
                                     .registered_tokenizer     = false,
                                 });
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                                                        WeightsProfile weights_profile,
                                                        const family::TextGeometry& geometry,
                                                        const family::VisionGeometry& vision_geometry) {
    return family::make_sequence_planner<detail::Variant>(device, options, weights_profile, geometry, vision_geometry);
}

family::TextGeometry Package::declared_geometry(const artifact::Reader& reader) {
    return detail::served_geometry(reader);
}

std::unique_ptr<Package::Program> Package::create_program(const LoadedModel& model, SequencePlan&& plan,
                                                          DeviceContext& device) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    return family::create_program<detail::Variant>(model.impl_->data.runtime, model.impl_->weights_profile,
                                                   std::move(plan), device);
}

} // namespace sinfer::targets::nemochonk
