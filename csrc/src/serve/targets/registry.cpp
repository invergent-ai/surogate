#include "api/family/rope_scaling.h"
#include "runtime/engine/pipeline_partition.h"
#include "runtime/engine/pipeline_kv_share.h"
#include <algorithm>
#include <optional>
#include <api/family/text_geometry.h>
#include "family/impl/frontend/vision_item_bound.h"
#include "family/impl/moe/expert_cache.h"

#include "targets/registry.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_footprint.h"
#include "core/engine_context.h"
#include "core/elastic_kv_region.h"
#include "core/memory_trace.h"
#include "core/paged_kv_cache.h"
#include "core/unified_memory.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/marlin/marlin_plane.h"
#include "ops/linear/w8a8/w8fp8_plane.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/contract/sampling.h"
#include "targets/qwen4exp/impl/config.h"

#include <chrono>
#include <cstdio>
#include <limits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <exception>
#include <thread>
#include <variant>
#include <utility>
#include <vector>

namespace sinfer::targets {
namespace {

using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".sinfer") {
        throw std::invalid_argument("SInfer accepts only .sinfer artifacts");
    }
    // max_context == 0 is the automatic request: the largest context the device's free memory
    // allows, resolved per target in construct_registered / construct_pipeline.

    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

artifact::LoadProgress artifact_progress(const LoadProgress& progress) {
    return artifact::LoadProgress{.callback = progress.callback};
}

// What this process may still allocate on the current device: its free memory, and under
// --gpu-memory-limit-mib no more than the limit less what the process already holds. Every
// sizing decision below reads free memory through this.
std::size_t current_free_device_bytes() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(device_mem_get_info(&free_bytes, &total_bytes)); // a sticky CUDA error surfaces here
    return std::min(free_bytes, device_budget_free_bytes(device));
}

std::size_t runtime_bytes_after_planned_weights(std::uint64_t weight_bytes) {
    const std::size_t free_bytes = current_free_device_bytes();
    if (weight_bytes > free_bytes) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        const std::size_t limit = device_memory_limit(device);
        throw std::invalid_argument(
            "model weights require " + std::to_string(weight_bytes) +
            " bytes of device memory, but only " + std::to_string(free_bytes) + " bytes are " +
            (limit != 0 ? "left within --gpu-memory-limit-mib " + std::to_string(limit >> 20)
                        : std::string("free")) +
            " before loading weights");
    }
    return free_bytes - static_cast<std::size_t>(weight_bytes);
}

std::size_t subtract_saturating(std::size_t value, std::size_t amount) noexcept {
    return value > amount ? value - amount : 0;
}

// Under --gpu-memory-limit-mib an explicit cache size keeps the same headroom an automatic one
// does: lazily grown workspaces and graph captures come on top of the reservation, and the
// limit covers them too. Without a limit an explicit size stays exactly what it was.
std::size_t explicit_capacity_headroom(int device, const KvCapacityPolicy& policy) {
    return device_memory_limit(device) != 0 && policy.mode == KvCapacityMode::Explicit
               ? kDefaultKvCapacityHeadroomBytes
               : 0;
}

// On a GPU that shares the host's memory, what this process's own host side grows by after the
// KV cache is sized: the warm-ups load each round's kernels and the captures build its graphs.
// On a DGX Spark that came to 2.4-2.6 GiB of resident set for Surogate3.7-35B-A3B and
// Qwen3.8-Flash-Next alike (2026-10-09). It comes out of the same memory the device allocates
// from, so an automatic cache sized without it took it from the host reserve: full, it left
// the host about 7 of its 8 GiB. Charged to an automatic cache only, as an explicit size is the
// operator's own; SUROGATE_UNIFIED_MEMORY_STARTUP_MIB replaces the 2.5 GiB.
std::size_t startup_host_growth_bytes(int device, const KvCapacityPolicy& policy) {
    if (policy.mode != KvCapacityMode::Automatic || !device_is_integrated(device)) { return 0; }
    static const std::size_t bytes = [] {
        if (const char* raw = std::getenv("SUROGATE_UNIFIED_MEMORY_STARTUP_MIB");
            raw != nullptr && *raw != '\0') {
            char* end                    = nullptr;
            const unsigned long long mib = std::strtoull(raw, &end, 10);
            if (end != raw && *end == '\0') { return static_cast<std::size_t>(mib) << 20; }
            std::fprintf(stderr,
                         "SUROGATE_UNIFIED_MEMORY_STARTUP_MIB=%s is not a whole number of MiB; "
                         "keeping 2560\n",
                         raw);
        }
        return std::size_t{2560} << 20;
    }();
    return bytes;
}

// resolve_kv_capacity, with the limit named in its refusal.
runtime::KvCapacityResolution resolve_kv_capacity_within_limit(int device,
                                                               const KvCapacityPolicy& policy,
                                                               const runtime::SequenceCapacityCurve& curve,
                                                               std::size_t available) {
    try {
        return runtime::resolve_kv_capacity(
            policy, curve, subtract_saturating(available, explicit_capacity_headroom(device, policy)));
    } catch (const std::invalid_argument& error) {
        const std::size_t limit = device_memory_limit(device);
        if (limit == 0) { throw; }
        throw std::invalid_argument(std::string(error.what()) + " (within --gpu-memory-limit-mib " +
                                    std::to_string(limit >> 20) + ", less " +
                                    std::to_string(kDefaultKvCapacityHeadroomBytes >> 20) +
                                    " MiB of headroom)");
    }
}

// The FP8/FP4 and Marlin residencies derive a second, repacked copy of every
// W8 weight they adopt. Those copies are allocated lazily -- during graph
// warmup, or on first use when graphs are off -- which is after the KV cache
// has already been sized and committed. A sizing policy blind to them spends
// the whole card on KV and leaves the derivations to fail: with graphs on that
// surfaced as an out-of-memory during capture, and with --enforce-eager as
// silently corrupted output, because a failed derivation is reported by
// returning a null plane that callers still read through.
//
// Project the footprint from the resident weights rather than a flat constant.
// Only W8-format tensors are ever derived, so an artifact resident in NVFP4 or
// FP8 projects nothing and keeps the capacity it had, and a new architecture
// inherits the reserve from its weight formats without naming itself here.
} // namespace

std::size_t projected_derived_residency_bytes(const artifact::Binder& binder,
                                              const artifact::MaterializationPlan& plan,
                                              ops::LinearPolicy policy) {
    if (!ops::detail::w8fp8_plane_enabled() && !ops::detail::marlin_plane_enabled()) { return 0; }
    // Every derivation below serves an A8 or A4 compute profile; a target whose policy admits
    // only A16 never asks for one and derives nothing from its W8 weights.
    if (policy == ops::LinearPolicy::A16Only) { return 0; }
    std::uint64_t w8_bytes = 0;
    for (const artifact::DeviceMaterialization& object : plan.device_objects) {
        const auto& descriptor = binder.descriptor(object.object);
        const auto* tensor     = std::get_if<artifact::TensorDescriptor>(&descriptor);
        if (tensor != nullptr && tensor->format == artifact::NumericFormat::W8G32_F16S) {
            w8_bytes += object.bytes;
        }
    }
    // Measured on the 4B (4.80 GiB of W8 weights): 2,774 MiB of FP8/FP4 planes
    // plus 4,086 MiB of Marlin tiles, 1.40x the resident bytes. Adoption is
    // partial and profile-dependent, so round up rather than restate each
    // predicate here -- under-reserving corrupts output, over-reserving only
    // costs cache.
    return static_cast<std::size_t>(w8_bytes + w8_bytes / 2U);
}

std::size_t projected_load_staging_bytes(const artifact::Binder& binder,
                                         const artifact::MaterializationPlan& plan) {
    const artifact::Reader& reader = binder.reader();
    std::uint64_t staged           = 0;
    std::uint64_t largest          = 0;
    for (const artifact::DeviceMaterialization& object : plan.device_objects) {
        const auto& descriptor = reader.objects().at(object.object.index);
        const auto* tensor     = std::get_if<artifact::TensorDescriptor>(&descriptor);
        if (tensor == nullptr || tensor->transform == artifact::PayloadTransform::None) { continue; }
        std::uint64_t object_bytes = 0;
        for (const artifact::PayloadRun& run : reader.runs(descriptor)) { object_bytes += run.bytes; }
        staged += object_bytes;
        largest = std::max(largest, object_bytes);
    }
    // The load holds a wave at a time, not the sum: at most the cap, and never less than the
    // one object that has to fit whole (`artifact::kLoadStagingCapBytes`, and the wave
    // partition in the materializer, which this must agree with).
    return static_cast<std::size_t>(
        std::max(largest, std::min<std::uint64_t>(artifact::kLoadStagingCapBytes, staged)));
}

namespace {

/// The linear policy a target declares, or the conservative one for a target that says nothing.
template <class Target>
constexpr ops::LinearPolicy target_linear_policy() {
    if constexpr (requires { Target::linear_policy; }) {
        return Target::linear_policy;
    } else {
        return ops::LinearPolicy::AllowA4;
    }
}

/// Device bytes a target derives at load beside its materialized weights that projected_derived_residency_bytes cannot
/// see (inkling2: the DSpark drafter's derived buffers under --speculative dflash; M7 review). 0 for a target that
/// declares nothing -- every other target's sizing is unchanged.
template <class Target>
std::size_t target_extra_derived_bytes(const EngineOptions& options) {
    if constexpr (requires { Target::extra_derived_residency_bytes(options); }) {
        return Target::extra_derived_residency_bytes(options);
    } else {
        (void)options;
        return 0;
    }
}

} // namespace

namespace {

// `max_context = 0` asks for the largest context the device can hold. The per-request ceiling
// sizes the KV floor (one sequence at full length must fit) and the block tables; the pool
// itself is then grown by `resolve_kv_capacity`. The byte stride per page does not depend on
// the ceiling, so one probe plan gives the slope, and the candidate is verified by planning at
// it — the ceiling also moves the workspace and graph reservations a little, so a candidate
// that does not fit is halved until it does.
inline constexpr std::uint32_t kAutoContextProbe = 2048;

std::uint32_t context_prefill(std::uint32_t requested, std::uint32_t context) {
    return std::min(requested, std::max(128U, context / 128U * 128U));
}


/// An MTP or DFlash run that chose no proposal head drafts with the artifact's shortlist head
/// when it carries one. Each draft then reads that head (131,072 rows at 4 bits on
/// Qwen3.5-family NVFP4 exports) instead of the whole output head (248,320 rows at 8 bits).
/// The target verifies every draft either way, so greedy output is unchanged and sampled
/// output keeps the target's distribution. On a DGX Spark it took ~11 ms from every MTP round
/// of Qwen3.8-27B at the same acceptance, +10% decode at 1 and 8 users and +6% at 16; a DFlash
/// round scores all its drafts at once, 56 rows at eight lanes, which the full head served in
/// two passes of 5.5 ms. --full-head-draft opts out.
EngineOptions with_resolved_proposal_head(const EngineOptions& options, const artifact::Reader& reader) {
    if ((options.speculative.backend != SpeculativeBackend::Mtp &&
         options.speculative.backend != SpeculativeBackend::DFlash) ||
        options.speculative.proposal_head_explicit ||
        options.speculative.proposal_head != ProposalHead::Full ||
        reader.find("text/draft_head") == nullptr) {
        return options;
    }
    EngineOptions resolved              = options;
    resolved.speculative.proposal_head = ProposalHead::Optimized;
    std::fprintf(stderr, "engine: %s drafts with the artifact's shortlist head "
                         "(--full-head-draft drafts with the full output head)\n",
                 options.speculative.backend == SpeculativeBackend::DFlash ? "DFlash" : "MTP");
    return resolved;
}

family::VisionGeometry declared_vision_geometry(const artifact::Reader& reader) {
    if (reader.vision_geometry().empty()) { return family::VisionGeometry{}; }
    family::VisionGeometry g = family::VisionGeometry::resolved(reader.vision_geometry());
    // A Qwen-VL tower declares no image limit: the planner sizes its encode for the largest image
    // this artifact's pixel processor makes (layouts_impl.h planned_vision_item_tokens), not for the
    // request's 32,768 merged tokens. Planning only: the loaded model's tower keeps the declared
    // geometry, and a larger video item is refused by the request plan's workspace check. Only for
    // the checkpoint this was checked on (Qwen4-35B-A3B: qwen4exp with the K/V FP4 round trip); other
    // Qwen-VL towers, Qwen3.8-Flash-Next's included, keep the 32,768 plan.
    constexpr std::string_view kImageConfig = "frontend/preprocessor_config.json";
    constexpr std::string_view kVideoConfig = "frontend/video_preprocessor_config.json";
    const auto round_trip = reader.geometry().find("kv_fp4_round_trip");
    const bool checked = reader.identity().model_id == "qwen4exp" && round_trip != reader.geometry().end() &&
                         round_trip->second == 1.0;
    if (checked &&
        !g.muse_glimmer && !g.inkling && !g.gemma_version && !g.siglip2 && !g.encoder_free &&
        g.max_image_tokens == 0 && reader.find(kImageConfig) != nullptr &&
        reader.find(kVideoConfig) != nullptr) {
        const auto text = [&](std::string_view name) {
            const auto bytes = reader.payload(name).data;
            return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        };
        const std::uint64_t largest =
            family::qwen_vl_largest_image_tokens(text(kImageConfig), text(kVideoConfig));
        if (largest > 0 && largest <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
            g.max_image_tokens = static_cast<std::int32_t>(largest);
        }
    }
    return g;
}

/// The dimensions to plan against: the target's declared geometry with --rope-scaling laid over
/// it. YaRN reaches the rotation through the target's own bindings (plan_load), so only a target
/// that lays it there takes the flag; any other refuses it rather than plan a context its
/// rotation was never extended to.
template <class Target>
family::TextGeometry served_geometry(const artifact::Reader& reader, const EngineOptions& options) {
    family::TextGeometry geometry = Target::declared_geometry(reader);
    if (options.rope_scaling.factor != 0.0F) {
        const std::string_view key(Target::target_key);
        if (key != "qwen3_5_moe" && key != "qwen4exp") {
            throw std::invalid_argument(
                "--rope-scaling: YaRN is served by the qwen3_5_moe and qwen4exp targets only, not " +
                std::string(Target::target_key));
        }
        family::apply_rope_scaling(geometry, options);
    }
    return geometry;
}

template <class Target>
std::uint32_t resolve_automatic_context(DeviceContext& device, const EngineOptions& options,
                                        typename Target::WeightsProfile weights_profile,
                                        const family::TextGeometry& geometry,
                                        std::size_t budget_bytes,
                                        const family::VisionGeometry& vision_geometry) {
    if (geometry.max_context <= 0) { throw std::invalid_argument("checkpoint context capacity is required"); }
    const std::uint32_t native = static_cast<std::uint32_t>(geometry.max_context);
    if (options.kv_capacity.mode == KvCapacityMode::Explicit) {
        // The operator fixed the pool: one sequence may use all of it, nothing more.
        const std::uint32_t fixed =
            std::min(native, std::max<std::uint32_t>(options.kv_capacity.explicit_tokens, 1));
        std::fprintf(stderr, "engine: max context %u tokens (the fixed KV pool, native %u)\n",
                     fixed, native);
        return fixed;
    }
    const std::size_t headroom = options.kv_capacity.automatic_headroom_bytes;
    const auto plan_at         = [&](std::uint32_t context) {
        EngineOptions probe   = options;
        probe.offload_planning_only = true;
        probe.max_context     = context;
        probe.prefill_chunk   = context_prefill(options.prefill_chunk, context);
        return Target::make_sequence_planner(device, probe, weights_profile, geometry, vision_geometry)
            .capacity_curve();
    };

    const auto minimum_context = std::min(native, kAutoContextProbe);
    const runtime::SequenceCapacityCurve probe = plan_at(minimum_context);
    std::uint32_t candidate                    = native;
    if (budget_bytes > headroom + probe.minimum_device_reservation_bytes &&
        probe.bytes_per_additional_main_page_group > 0) {
        const std::size_t spare =
            budget_bytes - headroom - probe.minimum_device_reservation_bytes;
        const std::uint64_t pages =
            static_cast<std::uint64_t>(probe.minimum_main_page_groups) +
            spare / probe.bytes_per_additional_main_page_group;
        candidate = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(native, pages * probe.main_page_tokens));
    }
    candidate = std::max(candidate, minimum_context);
    for (int attempt = 0; attempt < 8 && candidate > minimum_context; ++attempt) {
        const runtime::SequenceCapacityCurve curve = plan_at(candidate);
        if (curve.minimum_device_reservation_bytes + headroom <= budget_bytes) { break; }
        candidate = std::max(minimum_context, candidate / 2);
    }
    std::fprintf(stderr, "engine: max context auto-resolved to %u tokens (native %u)\n", candidate,
                 native);
    return candidate;
}

template <class Target, class Loaded, class Instance>
ConstructedTarget construct_registered(const EngineOptions& options, DeviceContext& device,
                                       artifact::Reader& reader, Clock::time_point load_start,
                                       std::string_view target_key) {
    struct ContextBinding {
        ops::EngineOpsContext* previous;
        explicit ContextBinding(ops::EngineOpsContext* context)
            : previous(const_cast<ops::EngineOpsContext*>(
                  static_cast<const ops::EngineOpsContext*>(ops::current_ops_owner()))) {
            ops::bind_ops_context(context);
        }
        ~ContextBinding() { ops::bind_ops_context(previous); }
    } context_binding(options.ops_context);
    const auto& identity                          = reader.identity();
    const auto weights_profile                    = Target::resolve_weights(identity);
    // The dimensions to plan and bind against: this target's compiled config with whatever
    // the artifact declares laid over it.
    const family::TextGeometry geometry            = served_geometry<Target>(reader, options);
    const auto generation = reader.payload("frontend/generation_config.json").data;
    const ModelSamplingDefaults sampling_defaults = runtime::load_sampling_defaults(
        Target::sampling_defaults(Target::model_id),
        {reinterpret_cast<const char*>(generation.data()), generation.size()});

    if (options.host_moe_layers == EngineOptions::kHostMoeLayersAuto) {
        if (geometry.experts <= 0) {
            throw std::invalid_argument("--host-moe-layers applies to MoE models only");
        }
        std::string last_error;
        for (std::uint32_t count = 0; count <= static_cast<std::uint32_t>(geometry.layers); ++count) {
            EngineOptions candidate = options;
            candidate.host_moe_layers = count;
            candidate.offload_planning_only = true;
            try {
                artifact::Binder probe(reader);
                auto plan = Target::plan_load(probe, candidate, weights_profile);
                const auto budget = subtract_saturating(
                    runtime_bytes_after_planned_weights(plan.materialization().device_capacity_bytes),
                    projected_derived_residency_bytes(probe, plan.materialization(),
                                                       target_linear_policy<Target>()) +
                        target_extra_derived_bytes<Target>(candidate) + family::ExpertCache::pool_floor());
                if (candidate.max_context == 0) {
                    candidate.max_context = std::min<std::uint32_t>(geometry.max_context,
                        candidate.kv_capacity.mode == KvCapacityMode::Explicit
                            ? candidate.kv_capacity.explicit_tokens : kAutoContextProbe);
                }
                candidate.prefill_chunk = context_prefill(candidate.prefill_chunk, candidate.max_context);
                const auto curve = Target::make_sequence_planner(device, candidate, weights_profile,
                    geometry, declared_vision_geometry(reader)).capacity_curve();
                (void)runtime::resolve_kv_capacity(candidate.kv_capacity, curve, budget);
            } catch (const std::exception& error) {
                last_error = error.what();
                continue;
            }
            candidate = options;
            candidate.host_moe_layers = count;
            std::fprintf(stderr, "engine: host MoE offload auto-resolved to %u layers\n", count);
            return construct_registered<Target, Loaded, Instance>(candidate, device, reader,
                                                                  load_start, target_key);
        }
        throw std::invalid_argument("--host-moe-layers auto cannot fit this model: " + last_error);
    }

    artifact::Binder binder(reader);
    auto load_plan = Target::plan_load(binder, options, weights_profile);
    const std::size_t derived_residency_bytes =
        projected_derived_residency_bytes(binder, load_plan.materialization(),
                                          target_linear_policy<Target>());
    // A target's own load-time derived buffers (target_extra_derived_bytes) exist once the model is constructed, so the
    // final sizing's free-memory reading already holds them: they are booked in the PREFLIGHT only (auto context, the
    // host-MoE probe), never subtracted again from the final reading.
    const std::size_t preflight_extra_derived_bytes = target_extra_derived_bytes<Target>(options);
    const std::size_t startup_host_bytes = startup_host_growth_bytes(device.device, options.kv_capacity);
    if (startup_host_bytes != 0) {
        std::fprintf(stderr,
                     "engine: KV sizing leaves %zu MiB for startup's own host memory (the GPU "
                     "shares system memory)\n",
                     startup_host_bytes >> 20);
    }
    const std::size_t preflight_runtime_bytes = subtract_saturating(
        runtime_bytes_after_planned_weights(options.borrowed_weights.empty()
            ? load_plan.materialization().device_capacity_bytes : 0),
        derived_residency_bytes + preflight_extra_derived_bytes + startup_host_bytes);
    if (const std::size_t limit = device_memory_limit(device.device); limit != 0) {
        // The load also holds staging for the objects it rearranges; under a limit it must fit
        // beside the weights, or the limit is exceeded before serving even starts.
        const std::uint64_t weights = options.borrowed_weights.empty()
                                          ? load_plan.materialization().device_capacity_bytes
                                          : 0;
        const std::size_t staging = projected_load_staging_bytes(binder, load_plan.materialization());
        const std::size_t budget  = current_free_device_bytes();
        if (weights + staging > budget) {
            throw std::invalid_argument(
                "loading needs " + std::to_string(weights >> 20) + " MiB of weights and up to " +
                std::to_string(staging >> 20) + " MiB of staging, but only " +
                std::to_string(budget >> 20) + " MiB are left within --gpu-memory-limit-mib " +
                std::to_string(limit >> 20));
        }
    }
    EngineOptions effective = options;
    if (effective.max_context == 0) {
        effective.max_context = resolve_automatic_context<Target>(
            device, options, weights_profile, geometry, preflight_runtime_bytes, declared_vision_geometry(reader));
        effective.prefill_chunk = context_prefill(options.prefill_chunk, effective.max_context);
    }
    if (effective.elastic_kv_overcommit) { effective.elastic_kv = true; }
    auto sequence_planner =
        Target::make_sequence_planner(device, effective, weights_profile, geometry, declared_vision_geometry(reader));
    const runtime::SequenceCapacityCurve curve = sequence_planner.capacity_curve();
    // Overcommit: the physical cap is a guaranteed floor of one full-context request; every
    // page past it is entitled through the device gate at admission. An automatic policy
    // must not size the floor to what is free, or the first engine would guarantee itself
    // everything and the sharing would never start.
    const KvCapacityPolicy kv_policy =
        effective.elastic_kv_overcommit && effective.kv_capacity.mode == KvCapacityMode::Automatic
            ? KvCapacityPolicy::explicit_capacity(effective.max_context)
            : effective.kv_capacity;
    (void)resolve_kv_capacity_within_limit(
        device.device, kv_policy, curve,
        subtract_saturating(preflight_runtime_bytes, elastic_kv_unmapped_commitment(device.device)));

    auto progress     = artifact_progress(options.load_progress);
    auto materialized = artifact::materialize(reader, load_plan.materialization(), device,
                                              progress.callback ? &progress : nullptr,
                                              options.borrowed_weights);
    const artifact::MaterializationStats stats = materialized.stats();

    auto model = Target::construct_loaded_model(std::move(load_plan), std::move(materialized));
    device.synchronize();
    // The frontend's construction binds the adapter directory (make_frontend -> bind_lora) and
    // allocates its banks: every --max-loras slot at --max-lora-rank on every adaptable module,
    // 2.7 GiB for one rank-16 slot on the experts of a 35B-A3B. They are built here, before the
    // KV is sized, and free memory is read on both sides of them; kv_sizing_free_bytes says which
    // reading the capacity is sized against (runtime/engine/kv_capacity.h).
    const std::size_t free_before_adapter_banks = current_free_device_bytes();
    auto loaded = std::make_unique<Loaded>(std::move(model), effective);
    device.synchronize();
    const std::size_t free_after_adapter_banks = current_free_device_bytes();
    const std::size_t sizing_free_bytes = runtime::kv_sizing_free_bytes(
        kv_policy, effective.speculative.backend, free_before_adapter_banks, free_after_adapter_banks,
        curve.graph_allowance_bytes);
    if (memory_trace_enabled()) {
        std::fprintf(stderr,
                     "mem-trace sizing: derived planes projected %zu MiB, adapter banks %zu MiB "
                     "(%s), elastic KV unmapped elsewhere %zu MiB\n",
                     derived_residency_bytes >> 20,
                     subtract_saturating(free_before_adapter_banks, free_after_adapter_banks) >> 20,
                     sizing_free_bytes == free_after_adapter_banks ? "counted" : "not counted",
                     elastic_kv_unmapped_commitment(device.device) >> 20);
        trace_memory_phase("weights and adapter banks loaded");
    }
    // Elastic pools on this device have mapped only what they use so far; what they may still
    // map is not free for this engine's cap, or two engines would fill against each other.
    runtime::KvCapacityResolution capacity_resolution = resolve_kv_capacity_within_limit(
        device.device, kv_policy, curve,
        subtract_saturating(
            subtract_saturating(sizing_free_bytes, derived_residency_bytes + startup_host_bytes),
            elastic_kv_unmapped_commitment(device.device)));
    auto sequence_plan = std::move(sequence_planner).finalize(capacity_resolution.main_page_groups);
    if (sequence_plan.device_reservation_bytes() != capacity_resolution.runtime_reservation_bytes ||
        sequence_plan.kv_capacity() != capacity_resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized target plan");
    }
    // The runtime reservation -- KV cache pages, round state, the workspaces -- is one large
    // allocation and the graphs are planned against it, so this is the last quiet stretch of a
    // load. Say what it is before it happens, for the same reason the expert pool does.
    const std::uint64_t reserved = sequence_plan.device_reservation_bytes();
    if (options.load_progress.callback) {
        options.load_progress.callback("runtime reservation", 0, reserved);
    }
    auto instance = std::make_unique<Instance>(std::move(loaded), capacity_resolution,
                                               std::move(sequence_plan), device);
    // Closed after the synchronise, not before it: the barrier drains the uploads and the
    // bank's page registration, which is several more seconds that belong to this phase
    // rather than to the silence after it.
    device.synchronize();
    if (options.load_progress.callback) {
        options.load_progress.callback("runtime reservation", reserved, reserved);
    }
    instance->kv_capacity_resolution.available_after_startup_bytes = current_free_device_bytes();
    if (memory_trace_enabled()) {
        std::fprintf(stderr,
                     "mem-trace startup: runtime plan %zu MiB, of which KV still unmapped %zu "
                     "MiB; derived planes w8 %zu MiB, marlin %zu MiB, ggml scratch %zu MiB\n",
                     static_cast<std::size_t>(reserved >> 20),
                     elastic_kv_unmapped_commitment(device.device) >> 20,
                     ops::detail::w8_derived_plane_bytes() >> 20,
                     ops::detail::marlin_plane_bytes() >> 20,
                     ops::detail::ggml::scratch_bytes() >> 20);
        trace_memory_phase("startup done");
    }

    LoadSummary summary;
    summary.target               = std::string(target_key);
    summary.model_id             = identity.model_id;
    summary.weights_id           = identity.weights_id;
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.file_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.tensor_count         = stats.tensor_count;
    summary.resource_count       = stats.resource_count;
    return ConstructedTarget{.active               = ActiveTarget(std::move(instance)),
                             .load                 = std::move(summary),
                             .sampling_defaults    = sampling_defaults,
                             .resolved_max_context = effective.max_context};
}

} // namespace










ConstructedTarget construct_target(const EngineOptions& requested, DeviceContext& device) {
    validate_options(requested);
    const auto load_start = Clock::now();

    artifact::Reader reader(requested.artifact_path);
    const EngineOptions options = with_resolved_proposal_head(requested, reader);
    const auto& identity = reader.identity();
    if (options.gemma_image_tokens &&
        (!options.enable_vision || identity.architecture != "gemma4_moe" ||
         !reader.vision_geometry().contains("max_image_tokens") ||
         reader.vision_geometry().at("max_image_tokens") < options.gemma_image_tokens)) {
        throw std::invalid_argument("--gemma-image-tokens requires a Gemma 4 mixture with vision and a sufficient image budget");
    }
    if (identity.architecture.empty()) {
        throw std::invalid_argument("artifact has no resolved architecture; rebuild the serving cache");
    }
    // Every package answers the same two questions -- do you serve this checkpoint, and what
    // do you call yourself when you do -- so adding a target is one line here.
    const auto dispatch = [&]<class Target, class Loaded, class Instance>(
                              std::optional<ConstructedTarget>& out) {
        if (out.has_value()) { return; }
        if constexpr (requires { Target::accepts_architecture(identity.architecture); }) {
            if (!Target::accepts_architecture(identity.architecture)) { return; }
        } else if (identity.architecture != Target::target_key) { return; }
        out = construct_registered<Target, Loaded, Instance>(
            options, device, reader, load_start,
            Target::target_key);
    };
    std::optional<ConstructedTarget> constructed;
    dispatch.template operator()<Gemma3, LoadedGemma3, Gemma3Instance>(constructed);
    dispatch.template operator()<MuseGlimmer, LoadedMuseGlimmer, MuseGlimmerInstance>(constructed);
    dispatch.template operator()<Gemma4, LoadedGemma4, Gemma4Instance>(constructed);
    dispatch.template operator()<Gemma4E, LoadedGemma4E, Gemma4EInstance>(constructed);
    dispatch.template operator()<Gemma4Moe, LoadedGemma4Moe, Gemma4MoeInstance>(constructed);
    dispatch.template operator()<Glm5Next, LoadedGlm5Next, Glm5NextInstance>(constructed);
    dispatch.template operator()<Lfm2, LoadedLfm2, Lfm2Instance>(constructed);
    dispatch.template operator()<Llama, LoadedLlama, LlamaInstance>(constructed);
    dispatch.template operator()<Spark, LoadedSpark, SparkInstance>(constructed);
    dispatch.template operator()<Qwen3Dense, LoadedQwen3Dense, Qwen3DenseInstance>(constructed);
    dispatch.template operator()<Qwen3Moe, LoadedQwen3Moe, Qwen3MoeInstance>(constructed);
    dispatch.template operator()<Qwen3_5, LoadedQwen3_5, Qwen3_5Instance>(constructed);
    dispatch.template operator()<Qwen3_5Moe, LoadedQwen3_5Moe, Qwen3_5MoeInstance>(constructed);
    dispatch.template operator()<Qwen38FlashNext, LoadedQwen38FlashNext,
                                 Qwen38FlashNextInstance>(constructed);
    dispatch.template operator()<Inkling2, LoadedInkling2, Inkling2Instance>(constructed);
    dispatch.template operator()<NemoChonk, LoadedNemoChonk, NemoChonkInstance>(constructed);
    if (constructed.has_value()) { return std::move(*constructed); }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' has no registered target for this device");
}

// A pipeline stage holds only its own layers, so its free memory differs from a whole-model
// run; the ceiling and the pool are shared across the stages, which is what keeps every stage's
// block tables and KV floor identical.
//
// They are resolved against the *tightest* stage, not the first. Every stage holds the same
// number of KV tokens but only its own layers' cache, and a split by layer count does not split
// the bytes evenly: GLM-5.3-Flash's first stage carries the three leading dense layers and the
// embedding where its last carries six mixture layers and the LM head -- 10.6 GiB against
// 26.1 GiB. Sizing the pool to what stage 0 has spare hands the heaviest stage one it cannot
// afford, and the refusal lands after every stage has already uploaded its weights.
//
// The preflight uploads nothing: planning reads the artifact's directory and asks the driver
// for free memory.
// Layers are not the same size. GLM-5.3-Flash's first three are dense (a 12,288-wide FFN) and
// its other forty-two carry a 288-expert mixture, so splitting 45 layers eight ways by *count*
// puts 10.6 GiB on the first card and 26.4 GiB on the last -- and since every stage must hold
// the same number of KV tokens, the pool the whole pipeline gets is what that last card can
// afford. Balancing the bytes instead is worth several GiB of pool on exactly the stage that
// decides it.
//
// What a layer weighs comes from the target itself: planning the range [0, k) for every k and
// differencing gives each layer's marginal bytes, with the per-stage constants (the embedding,
// the LM head) cancelling out. Planning reads the artifact's directory and uploads nothing.
// The boundaries then minimise the heaviest stage, which is the quantity that binds.
template <class Target>
std::vector<int> balanced_stage_bounds(const EngineOptions& options, artifact::Reader& reader,
                                       int layers, int stage_count) {
    const auto weights_profile = Target::resolve_weights(reader.identity());
    const auto planned = [&](int first, int last) {
        EngineOptions probe        = options;
        probe.pipeline_stage_first = first;
        probe.pipeline_stage_last  = last;
        // Weigh a layer by what it *is*, not by what an offload policy would leave of it:
        // planning with offload on makes every mixture layer look like its norms, and the
        // boundaries then balance nothing. Offload trims the stages this split leaves tight,
        // which is the other half of the same decision and comes after it.
        probe.host_moe_layers      = 0;
        probe.gpu_layers           = 0;
        artifact::Binder binder(reader);
        return Target::plan_load(binder, probe, weights_profile)
            .materialization()
            .device_capacity_bytes;
    };

    std::vector<std::uint64_t> marginal(static_cast<std::size_t>(layers), 0);
    if constexpr (requires { Target::pipeline_weighs_one_layer_stages; }) {
        // A target that places its globals by a stage's place in the pipeline, not on every stage
        // (NemoChonk-Nano: the embedding on the first stage and again on the one running the MTP
        // head, which embeds its drafts), is weighed one layer at a time, each as a stage of its
        // own: prefix differences would cancel that second copy against the first stage's, and
        // the last stage would come out the heaviest by exactly it. What every stage holds alike
        // is taken out of each layer, so it does not weigh a long stage more than a short one.
        static_assert(Target::pipeline_weighs_one_layer_stages);
        std::uint64_t shared = 0;
        if (layers >= 4) {
            const std::uint64_t one = planned(1, 2), two = planned(2, 3), both = planned(1, 3);
            shared = one + two > both ? one + two - both : 0;
        }
        for (int l = 0; l < layers; ++l) {
            const std::uint64_t alone             = planned(l, l + 1);
            marginal[static_cast<std::size_t>(l)] = alone > shared ? alone - shared : 0;
        }
    } else {
        std::uint64_t previous = planned(0, 1);
        marginal[0]            = previous;
        for (int l = 1; l < layers; ++l) {
            const std::uint64_t through = planned(0, l + 1);
            // A layer cannot weigh less than nothing; if a target's planning is not monotone in the
            // range, fall back to an even share rather than inventing a negative.
            marginal[static_cast<std::size_t>(l)] = through > previous ? through - previous : 0;
            previous                              = through;
        }
    }
    const auto geometry = Target::declared_geometry(reader);
    std::vector<int> sources(static_cast<std::size_t>(layers));
    for (int layer = 0; layer < layers; ++layer) {
        sources[layer] = layer;
        if (!geometry.layer_attends(layer) || geometry.layer_owns_kv(layer)) { continue; }
        for (int earlier = layer - 1; earlier >= 0; --earlier) {
            if (geometry.layer_attends(earlier) && geometry.layer_owns_kv(earlier) &&
                geometry.layer_is_windowed(earlier) == geometry.layer_is_windowed(layer)) {
                sources[layer] = earlier;
                break;
            }
        }
        if (sources[layer] == layer) {
            throw std::invalid_argument("shared-KV layer has no preceding source");
        }
    }
    return runtime::pipeline_partition(marginal, sources, stage_count);
}

template <class Target>
struct StagePreflight {
    std::uint32_t max_context = 0;
    /// Window KV: the real KV tokens every stage holds with every lane charged (the shared pool), and
    /// each stage's own capacity: that pool plus its lanes' window charge (pipeline_kv_share.h).
    std::uint32_t kv_tokens   = 0;
    std::vector<std::uint32_t> stage_kv_tokens;
    /// Mixture layers each stage moves to host memory. Preserve explicit counts; under
    /// `auto`, select the least each stage needs because the stages are not equally tight.
    std::vector<std::uint32_t> host_moe;
};

/// What one stage can hold as planned. Planning uploads nothing.
struct StageFit {
    std::size_t budget_bytes = 0;
    std::uint32_t kv_tokens  = 0;
    /// Window KV: the curve the stage resolved (pages, its minimum) and its per-lane window charge.
    runtime::PipelineStageKvFit pages{};
    /// What this stage counts against the run's need (runtime::pipeline_stage_held_tokens): the tokens left for KV when
    /// every lane holds its window charge, or the capacity itself when it is explicit.
    [[nodiscard]] std::uint64_t held_tokens(std::uint32_t lanes, bool explicit_capacity) const noexcept {
        return runtime::pipeline_stage_held_tokens(kv_tokens, pages, lanes, explicit_capacity);
    }
};

template <class Target>
StageFit stage_fit(artifact::Reader& reader, const EngineOptions& stage,
                   typename Target::WeightsProfile weights_profile,
                   const family::TextGeometry& geometry, DeviceContext& probe,
                   std::uint32_t max_context) {
    EngineOptions sized = stage;
    sized.offload_planning_only = true;
    artifact::Binder binder(reader);
    auto plan = Target::plan_load(binder, sized, weights_profile);
    StageFit fit{};
    // + the target's own load-time derived buffers on this stage (inkling2: the DSpark drafter on the stage holding the
    // last visit; 0 elsewhere and for every target that declares none -- M8b review)
    fit.budget_bytes = subtract_saturating(
        runtime_bytes_after_planned_weights(plan.materialization().device_capacity_bytes),
        projected_derived_residency_bytes(binder, plan.materialization(),
                                          target_linear_policy<Target>()) +
            target_extra_derived_bytes<Target>(stage));
    // A stage that banks experts needs a pool beside its KV, and the pool sizes itself from
    // what the weights and the runtime leave: a fit that ignored it offloaded one layer,
    // fit the KV exactly, and left the bank a pool of nothing (which a Q4 bank refuses).
    fit.budget_bytes = subtract_saturating(fit.budget_bytes, family::ExpertCache::pool_floor());
    if (max_context == 0) { return fit; }
    sized.max_context   = max_context;
    sized.prefill_chunk = context_prefill(stage.prefill_chunk, max_context);
    if (sized.elastic_kv_overcommit) { sized.elastic_kv = true; }
    const runtime::SequenceCapacityCurve curve =
        Target::make_sequence_planner(probe, sized, weights_profile, geometry, declared_vision_geometry(reader)).capacity_curve();
    const KvCapacityPolicy policy =
        sized.elastic_kv_overcommit && sized.kv_capacity.mode == KvCapacityMode::Automatic
            ? KvCapacityPolicy::explicit_capacity(sized.max_context)
            : sized.kv_capacity;
    fit.kv_tokens = runtime::resolve_kv_capacity(
                        policy, curve,
                        subtract_saturating(fit.budget_bytes,
                                            elastic_kv_unmapped_commitment(probe.device)))
                        .resolved_tokens;
    fit.pages = runtime::PipelineStageKvFit{
        .resolved_pages = fit.kv_tokens / curve.main_page_tokens,
        .minimum_pages  = curve.minimum_main_page_groups,
        .charge_pages   = curve.window_lane_charge_pages,
        .page_tokens    = curve.main_page_tokens,
    };
    return fit;
}

template <class Target>
StagePreflight<Target>
preflight_pipeline(const EngineOptions& options, artifact::Reader& reader,
                   const std::vector<EngineOptions>& stage_options) {
    const auto weights_profile          = Target::resolve_weights(reader.identity());
    const family::TextGeometry geometry = served_geometry<Target>(reader, options);
    const auto count                    = stage_options.size();

    StagePreflight<Target> out{};
    out.host_moe.assign(count, options.host_moe_layers == EngineOptions::kHostMoeLayersAuto
                                   ? 0 : options.host_moe_layers);
    for (std::size_t s = 0; s < count; ++s) {
        DeviceContext probe(stage_options[s].device);
        const StageFit fit =
            stage_fit<Target>(reader, stage_options[s], weights_profile, geometry, probe, 0);
        if (options.max_context != 0) { continue; }
        EngineOptions planning = stage_options[s];
        planning.offload_planning_only = true;
        const std::uint32_t resolved = resolve_automatic_context<Target>(
            probe, planning, weights_profile, geometry, fit.budget_bytes, declared_vision_geometry(reader));
        out.max_context = out.max_context == 0 ? resolved : std::min(out.max_context, resolved);
    }
    if (options.max_context != 0) { out.max_context = options.max_context; }

    // The ceiling is shared, so every stage plans the same curve shape; what differs is what a
    // token costs on each (its own layers) and what each has spare.
    //
    // Under `auto` a stage that cannot hold the pool this run needs moves its own mixture layers
    // to host memory, one at a time, until it can. What the run needs is the KV for its lanes at
    // the resolved ceiling. A stage that already holds that offloads nothing -- which on an
    // uneven split is most of them, and is the whole point: a layer moved off a card that had
    // room costs PCIe on every token it serves and buys nothing.
    const bool automatic = options.host_moe_layers == EngineOptions::kHostMoeLayersAuto;
    // What a stage must hold: every lane at the ceiling under an automatic KV capacity, and
    // under an explicit one exactly that -- an explicit capacity never resolves to more, so
    // measuring it against the product offloaded every mixture layer of every stage.
    const std::uint64_t wanted = std::min<std::uint64_t>(
        static_cast<std::uint64_t>(options.max_concurrency) *
            static_cast<std::uint64_t>(out.max_context),
        options.kv_capacity.mode == KvCapacityMode::Explicit
            ? static_cast<std::uint64_t>(options.kv_capacity.explicit_tokens)
            : std::numeric_limits<std::uint64_t>::max());
    std::vector<runtime::PipelineStageKvFit> fits;
    fits.reserve(count);
    for (std::size_t s = 0; s < count; ++s) {
        DeviceContext probe(stage_options[s].device);
        EngineOptions stage = stage_options[s];
        if (automatic) { stage.host_moe_layers = 0; }
        // A stage that cannot hold even the minimum pool does not return a small number, it
        // refuses -- which under `auto` is one more reason to offload a layer, not an error.
        static const bool trace = std::getenv("SUROGATE_SERVE_PIPELINE_TRACE") != nullptr;
        const auto fit_or_zero = [&](const EngineOptions& candidate) {
            try {
                const StageFit fit = stage_fit<Target>(reader, candidate, weights_profile,
                                                       geometry, probe, out.max_context);
                if (trace) {
                    std::fprintf(stderr,
                                 "pipeline-trace: stage %zu host_moe_layers=%u fits: budget %.2f "
                                 "GiB after weights, %u KV tokens (%.2f GiB free now)\n",
                                 s, candidate.host_moe_layers,
                                 static_cast<double>(fit.budget_bytes) / (1024.0 * 1024.0 * 1024.0),
                                 fit.kv_tokens,
                                 static_cast<double>(current_free_device_bytes()) /
                                     (1024.0 * 1024.0 * 1024.0));
                }
                return fit;
            } catch (const std::invalid_argument& error) {
                if (trace) {
                    std::fprintf(stderr, "pipeline-trace: stage %zu host_moe_layers=%u refused: %s\n",
                                 s, candidate.host_moe_layers, error.what());
                }
                return StageFit{};
            }
        };
        StageFit fit = automatic ? fit_or_zero(stage)
                                 : stage_fit<Target>(reader, stage, weights_profile, geometry,
                                                     probe, out.max_context);
        if (automatic) {
            const auto layers = static_cast<std::uint32_t>(stage.pipeline_stage_last -
                                                           stage.pipeline_stage_first);
            // Real KV (window-bounded): a window class's per-lane charge holds no tokens of the context. An
            // explicit capacity is compared as it stands (pipeline_stage_held_tokens).
            const bool explicit_capacity = options.kv_capacity.mode == KvCapacityMode::Explicit;
            while (fit.held_tokens(options.max_concurrency, explicit_capacity) < wanted &&
                   stage.host_moe_layers < layers) {
                ++stage.host_moe_layers;
                fit = fit_or_zero(stage);
            }
            if (fit.kv_tokens == 0) {
                throw std::invalid_argument(
                    "pipeline stage " + std::to_string(s) +
                    " cannot fit the requested context even after offloading all its experts; "
                    "reduce --max-model-len or the runtime memory requirements");
            }
            out.host_moe[s] = stage.host_moe_layers;
            if (stage.host_moe_layers != 0) {
                std::fprintf(stderr,
                             "pipeline: stage %zu offloads %u mixture layer(s) to host memory so "
                             "the pipeline can hold %llu KV tokens\n",
                             s, stage.host_moe_layers,
                             static_cast<unsigned long long>(wanted));
            }
        }
        fits.push_back(fit.pages);
    }
    // Window KV: the stages share real KV, and each holds that plus its own lanes' window charge.
    const runtime::PipelineKvShare share = runtime::share_pipeline_kv(fits, options.max_concurrency);
    out.kv_tokens = share.shared_pages * share.page_tokens;
    for (const std::uint32_t pages : share.stage_pages) {
        out.stage_kv_tokens.push_back(pages * share.page_tokens);
    }
    return out;
}

template <class Target, class Loaded, class Instance>
ConstructedTarget construct_pipeline(const EngineOptions& options, artifact::Reader& reader,
                                     Clock::time_point load_start, std::string_view target_key,
                                     int layers) {
    const int stage_count = static_cast<int>(options.devices.size());
    if (stage_count > layers) { throw std::invalid_argument("more pipeline stages than layers"); }
    std::vector<std::unique_ptr<DeviceContext>> devices;
    std::vector<std::unique_ptr<Instance>> stages;
    LoadSummary summary;
    ModelSamplingDefaults sampling_defaults{};
    std::uint32_t resolved_kv      = 0;
    std::vector<std::uint32_t> resolved_stage_kv; ///< window KV: each stage's own share (pipeline_kv_share.h)
    std::uint32_t resolved_context = 0;
    const std::vector<int> bounds = [&] {
        // A target whose layers are not additive per stage (Inkling-2's looped core) names its own cut.
        if constexpr (requires { Target::pipeline_stage_bounds(stage_count); }) {
            return Target::pipeline_stage_bounds(stage_count);
        } else {
            return balanced_stage_bounds<Target>(options, reader, layers, stage_count);
        }
    }();
    std::vector<std::uint32_t> stage_host_moe;
    const auto vision_metadata = reader.vision_geometry();
    const auto image_tokens =
        options.enable_vision && vision_metadata.contains("attention_mode") &&
                vision_metadata.at("attention_mode") > 0
            ? static_cast<std::uint32_t>(vision_metadata.at("max_image_tokens"))
            : 0U;
    const auto pipeline_prefill =
        std::max(options.prefill_chunk, ((image_tokens + 127U) / 128U) * 128U);
    const auto stage_options_for = [&](int s) {
        EngineOptions stage_options             = options;
        stage_options.device                    = options.devices[static_cast<std::size_t>(s)];
        stage_options.pipeline_stage_first      = bounds[static_cast<std::size_t>(s)];
        stage_options.pipeline_stage_last       = bounds[static_cast<std::size_t>(s) + 1];
        stage_options.pipeline_import_pinned    = nullptr; // each stage owns its import buffer
        stage_options.cpu_moe_pool_per_socket   = std::getenv("SUROGATE_SERVE_CPU_MOE_POOL_SHARED") == nullptr;
        // The widest residual a stage exports: a prefill chunk beside the decode lanes, or a
        // verify's draft window plus one per lane.
        stage_options.pipeline_boundary_columns =
            std::max(pipeline_prefill + decode_batch_capacity(options.max_concurrency) + 128,
                     decode_batch_capacity(options.max_concurrency) *
                             (options.speculative.draft_tokens + 1) +
                         128);
        // Zero until the preflight below has run, and then the shared values every stage --
        // stage 0 included -- is built with.
        if (!resolved_stage_kv.empty()) {
            // Window KV: the preflight sized the shared pool under auto (elastic window class);
            // the stage keeps that planning (EngineOptions::kv_capacity_resolved_automatically).
            stage_options.kv_capacity_resolved_automatically =
                options.kv_capacity.mode == KvCapacityMode::Automatic;
            stage_options.kv_capacity   = KvCapacityPolicy::explicit_capacity(
                resolved_stage_kv[static_cast<std::size_t>(s)]);
            stage_options.max_context   = resolved_context;
            stage_options.prefill_chunk   = context_prefill(pipeline_prefill, resolved_context);
            stage_options.host_moe_layers = stage_host_moe.empty()
                                                ? stage_options.host_moe_layers
                                                : stage_host_moe[static_cast<std::size_t>(s)];
        }
        return stage_options;
    };

    {
        std::vector<EngineOptions> probe_options;
        probe_options.reserve(static_cast<std::size_t>(stage_count));
        for (int s = 0; s < stage_count; ++s) { probe_options.push_back(stage_options_for(s)); }
        const StagePreflight<Target> shared =
            preflight_pipeline<Target>(options, reader, probe_options);
        resolved_context = shared.max_context;
        resolved_kv       = shared.kv_tokens;
        resolved_stage_kv = shared.stage_kv_tokens;
        stage_host_moe    = shared.host_moe;
        std::string per_stage;
        for (const std::uint32_t tokens : resolved_stage_kv) {
            per_stage += (per_stage.empty() ? "" : " / ") + std::to_string(tokens);
        }
        std::fprintf(stderr,
                     "pipeline: %d stages, max context %u tokens, KV pool %u tokens "
                     "(the tightest stage's; stage capacities with their window charges %s)\n",
                     stage_count, resolved_context, resolved_kv, per_stage.c_str());
    }

    // Stage 0 first, alone: the concurrent constructions below inherit whatever globals it
    // configures.
    devices.resize(static_cast<std::size_t>(stage_count));
    stages.resize(static_cast<std::size_t>(stage_count));
    {
        devices[0] = std::make_unique<DeviceContext>(options.devices[0]);
        const EngineOptions stage_options = stage_options_for(0);
        ConstructedTarget stage = construct_registered<Target, Loaded, Instance>(
            stage_options, *devices[0], reader, load_start, target_key);
        stages[0].reset(std::get<std::unique_ptr<Instance>>(stage.active).release());
        sampling_defaults = stage.sampling_defaults;
        summary           = std::move(stage.load);
        std::fprintf(stderr, "pipeline: stage 0 on device %d, layers [%d, %d)\n",
                     stage_options.device, stage_options.pipeline_stage_first,
                     stage_options.pipeline_stage_last);
    }

    // The remaining stages construct concurrently, one thread per card: their uploads, program
    // builds and graph captures touch disjoint devices, the artifact reader is stateless
    // (mmap + offset pread), and every configure_* global the constructors write is
    // mutex-guarded. A worker makes its own DeviceContext, whose constructor binds that
    // thread's current CUDA device. Startup drops from the sum of the stages to roughly
    // stage 0 plus the slowest remaining stage (~2 min -> ~35 s on 8 cards).
    // SUROGATE_SERVE_PIPELINE_SERIAL_CONSTRUCT=1 restores the one-at-a-time order.
    if (stage_count > 1) {
        const bool serial = std::getenv("SUROGATE_SERVE_PIPELINE_SERIAL_CONSTRUCT") != nullptr;
        std::vector<ConstructedTarget> results(static_cast<std::size_t>(stage_count));
        std::vector<std::exception_ptr> failures(static_cast<std::size_t>(stage_count));
        const auto construct_stage = [&](int s) {
            try {
                devices[static_cast<std::size_t>(s)] =
                    std::make_unique<DeviceContext>(options.devices[static_cast<std::size_t>(s)]);
                results[static_cast<std::size_t>(s)] = construct_registered<Target, Loaded, Instance>(
                    stage_options_for(s), *devices[static_cast<std::size_t>(s)], reader, load_start,
                    target_key);
            } catch (...) {
                failures[static_cast<std::size_t>(s)] = std::current_exception();
            }
        };
        if (serial) {
            for (int s = 1; s < stage_count; ++s) { construct_stage(s); }
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<std::size_t>(stage_count) - 1);
            for (int s = 1; s < stage_count; ++s) { workers.emplace_back(construct_stage, s); }
            for (std::thread& worker : workers) { worker.join(); }
        }
        for (int s = 1; s < stage_count; ++s) {
            if (failures[static_cast<std::size_t>(s)]) {
                std::rethrow_exception(failures[static_cast<std::size_t>(s)]);
            }
            ConstructedTarget& stage = results[static_cast<std::size_t>(s)];
            stages[static_cast<std::size_t>(s)].reset(
                std::get<std::unique_ptr<Instance>>(stage.active).release());
            summary.artifact_bytes_read += stage.load.artifact_bytes_read;
            summary.host_to_device_bytes += stage.load.host_to_device_bytes;
            std::fprintf(stderr, "pipeline: stage %d on device %d, layers [%d, %d)\n", s,
                         options.devices[static_cast<std::size_t>(s)],
                         bounds[static_cast<std::size_t>(s)],
                         bounds[static_cast<std::size_t>(s) + 1]);
        }
        // The serial loop left the last stage's device current; keep that post-condition.
        CUDA_CHECK(cudaSetDevice(devices.back()->device));
    }
    summary.load_seconds = std::chrono::duration<double>(Clock::now() - load_start).count();
    auto pipeline = std::make_unique<runtime::PipelineInstance<Instance>>(std::move(devices), std::move(stages));
    return ConstructedTarget{.active               = ActiveTarget(std::move(pipeline)),
                             .load                 = std::move(summary),
                             .sampling_defaults    = sampling_defaults,
                             .resolved_max_context = resolved_context != 0 ? resolved_context
                                                                          : options.max_context};
}

ConstructedTarget construct_pipeline_target(const EngineOptions& requested) {
    validate_options(requested);
    if (requested.devices.size() < 2) {
        throw std::invalid_argument("pipeline parallelism needs at least two devices");
    }
    const auto load_start = Clock::now();
    artifact::Reader reader(requested.artifact_path);
    const EngineOptions options = with_resolved_proposal_head(requested, reader);
    const auto& identity = reader.identity();
    if (options.gemma_image_tokens &&
        (!options.enable_vision || identity.architecture != "gemma4_moe" ||
         !reader.vision_geometry().contains("max_image_tokens") ||
         reader.vision_geometry().at("max_image_tokens") < options.gemma_image_tokens)) {
        throw std::invalid_argument("--gemma-image-tokens requires a Gemma 4 mixture with vision and a sufficient image budget");
    }
    if (identity.architecture.empty()) {
        throw std::invalid_argument("artifact has no resolved architecture; rebuild the serving cache");
    }
    const auto dispatch = [&]<class Target, class Loaded, class Instance>(
                              std::optional<ConstructedTarget>& out) {
        if (out.has_value()) { return; }
        if constexpr (requires { Target::accepts_architecture(identity.architecture); }) {
            if (!Target::accepts_architecture(identity.architecture)) { return; }
        } else if (identity.architecture != Target::target_key) { return; }
        out = construct_pipeline<Target, Loaded, Instance>(
            options, reader, load_start,
            Target::target_key,
            Target::declared_geometry(reader).layers);
    };
    std::optional<ConstructedTarget> constructed;
    dispatch.template operator()<Gemma3, LoadedGemma3, Gemma3Instance>(constructed);
    dispatch.template operator()<MuseGlimmer, LoadedMuseGlimmer, MuseGlimmerInstance>(constructed);
    dispatch.template operator()<Gemma4, LoadedGemma4, Gemma4Instance>(constructed);
    dispatch.template operator()<Gemma4E, LoadedGemma4E, Gemma4EInstance>(constructed);
    dispatch.template operator()<Gemma4Moe, LoadedGemma4Moe, Gemma4MoeInstance>(constructed);
    dispatch.template operator()<Lfm2, LoadedLfm2, Lfm2Instance>(constructed);
    dispatch.template operator()<Llama, LoadedLlama, LlamaInstance>(constructed);
    dispatch.template operator()<Spark, LoadedSpark, SparkInstance>(constructed);
    dispatch.template operator()<Qwen3Dense, LoadedQwen3Dense, Qwen3DenseInstance>(constructed);
    dispatch.template operator()<Qwen3Moe, LoadedQwen3Moe, Qwen3MoeInstance>(constructed);
    dispatch.template operator()<Glm5Next, LoadedGlm5Next, Glm5NextInstance>(constructed);
    dispatch.template operator()<Qwen38FlashNext, LoadedQwen38FlashNext,
                                 Qwen38FlashNextInstance>(constructed);
    dispatch.template operator()<Qwen3_5, LoadedQwen3_5, Qwen3_5Instance>(constructed);
    dispatch.template operator()<Qwen3_5Moe, LoadedQwen3_5Moe, Qwen3_5MoeInstance>(constructed);
    // Inkling-2: the stages split the 48 visits (2-card design).
    dispatch.template operator()<Inkling2, LoadedInkling2, Inkling2Instance>(constructed);
    // NemoChonk-Nano: the stages split the 40 blocks, balanced by their bytes.
    dispatch.template operator()<NemoChonk, LoadedNemoChonk, NemoChonkInstance>(constructed);
    if (constructed.has_value()) { return std::move(*constructed); }
    throw std::runtime_error("pipeline parallelism is not wired for artifact '" + identity.model_id + "'");
}

} // namespace sinfer::targets
