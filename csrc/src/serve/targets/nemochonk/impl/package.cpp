// NemoChonk-Nano package: the registry's questions for the `nemochonk` artifact.

#include <api/targets/nemochonk/package.h>
#include <api/family/frontend_resources.h>
#include <api/family/prepared_prompt.h>
#include <api/family/startup_features.h>

#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "targets/nemochonk/impl/model.h"
#include "targets/nemochonk/impl/variant.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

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
