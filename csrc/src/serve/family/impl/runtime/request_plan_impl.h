#include "family/impl/runtime/instance.h"
#include "family/impl/runtime/prefill_graph.h"
#include "family/impl/runtime/program.h"
#include "runtime/generation/readout_policy.h"
#include "runtime/engine/kv_admission_policy.h"
#include <cstdlib>

#include "family/impl/runtime/schedule.h"
#include "family/impl/runtime/dspark_round.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {
namespace {

void validate_sampling(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty) ||
        !std::isfinite(sampling.repetition_penalty)) {
        throw InvalidRequest("sampling parameters must be finite");
    }
    // Zero would divide a positive logit by nothing; a negative one would flip the
    // sign of every seen token, which is not a penalty.
    if (sampling.repetition_penalty <= 0.0F) {
        throw InvalidRequest("repetition_penalty must be positive");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw InvalidRequest("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw InvalidRequest("min_p must be in [0,1]");
    }
}

ops::SamplingConfig translate_sampling(const ResolvedSamplingParameters& source) {
    ops::SamplingConfig out;
    out.temperature       = source.temperature;
    out.top_k             = source.top_k;
    out.top_p             = source.top_p;
    out.min_p             = source.min_p;
    out.presence_penalty  = source.presence_penalty;
    out.frequency_penalty = source.frequency_penalty;
    out.repetition_penalty = source.repetition_penalty;
    out.seed              = source.seed;
    out.token_counts      = nullptr;
    return out;
}

std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    return 1U + (tokens - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

std::uint64_t projected_service_work(const runtime::RequestPlanSummary& summary,
                                     std::uint32_t reuse_base, std::uint32_t prefill_chunk,
                                     std::size_t prefill_splits) noexcept {
    const std::uint32_t suffix = summary.prompt_tokens - reuse_base;
    const std::uint64_t prefill_units =
        suffix == 0
            ? 1ULL
            : 1ULL + (static_cast<std::uint64_t>(suffix) - 1ULL) / prefill_chunk + prefill_splits;
    const std::uint64_t decode_units =
        summary.effective_output_tokens == 0 ? 0ULL : summary.effective_output_tokens - 1ULL;
    return prefill_units + decode_units;
}

std::uint64_t projected_vision_work(const family::VisionGeometry& vision, std::int32_t text_layers,
                                    std::size_t items) noexcept {
    const auto encoder_slices = (std::uint64_t(vision.layers) + 1 + family::kVisionEncodeStepsPerSlice) /
                                family::kVisionEncodeStepsPerSlice;
    const auto extra_text_slices = vision.attention_mode
        ? (std::uint64_t(text_layers) - 1) / schedule::kImageTextLayersPerSlice : 0;
    return items * (encoder_slices + extra_text_slices);
}

} // namespace

RequestBasePlan
ProgramImplCore::plan_request_base(const PreparedPromptData& prompt,
                                   const runtime::ResolvedExecutionOptions& options) {
    if (prompt.token_ids.empty()) { throw InvalidRequest("prompt must contain tokens"); }
    if (prompt.token_ids.size() > capacity) {
        throw InvalidRequest("prompt exceeds configured context capacity");
    }
    if (prompt.token_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("prompt token count exceeds uint32");
    }
    for (const TokenId id : prompt.token_ids) {
        if (id < 0 || id >= cfg.token_domain) {
            throw InvalidRequest("prompt contains token outside the 248077-token domain");
        }
    }
    if (prompt.token_types.size() != prompt.token_ids.size() ||
        prompt.positions.size() != 3ULL * prompt.token_ids.size()) {
        throw std::invalid_argument("prepared prompt token metadata has an invalid shape");
    }
    if (prompt.has_media() != !prompt.media_payloads.empty() ||
        prompt.media_payloads.size() != prompt.vision_items.size()) {
        throw std::invalid_argument("prepared prompt media payload is incomplete");
    }
    for (std::size_t i = 0; i < prompt.media_payloads.size(); ++i) {
        if (!prompt.media_payloads[i] ||
            prompt.media_payloads[i]->patch_elements !=
                prompt.vision_items[i].patch_count * static_cast<std::size_t>(model.vision_geometry.patch_dim)) {
            throw std::invalid_argument("prepared prompt media item payload has an invalid shape");
        }
    }
    if (prompt.has_media() && !vision_enabled) {
        throw InvalidRequest("Vision is disabled for this Engine");
    }
    validate_sampling(options.sampling);
    for (const auto& [token, bias] : options.sampling.logit_bias) {
        if (token < 0 || token >= cfg.token_domain || !std::isfinite(bias) || bias < -100.0F || bias > 100.0F) {
            throw InvalidRequest("logit_bias token is outside the model vocabulary or value is outside [-100,100]");
        }
    }

    auto base                             = std::make_unique<RequestBasePlanImpl>();
    base->summary.prompt_tokens           = static_cast<std::uint32_t>(prompt.token_ids.size());
    base->summary.requested_output_tokens = options.requested_output_tokens;
    const std::uint32_t capacity_output =
        capacity - base->summary.prompt_tokens + static_cast<std::uint32_t>(1);
    base->summary.effective_output_tokens =
        std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                               ? FinishReason::OutputLimit
                                               : FinishReason::ContextCapacity;
    base->summary.transient_alignment    = 1;
    base->summary.transient_bytes        = 0;
    base->sampling                       = translate_sampling(options.sampling);
    base->sampling.top_logprobs = options.top_logprobs;
    if (options.reply_phase.armed) {
        if (options.reply_phase.close < 0 || options.reply_phase.close >= cfg.token_domain) {
            throw std::invalid_argument("reply-phase close token is outside the token domain");
        }
        base->reply = options.reply_phase;
    }
    base->logit_bias                     = options.sampling.logit_bias;
    base->constraint                     = options.constraint;
    if (options.next_token_candidates.size() > 256 ||
        std::any_of(options.next_token_candidates.begin(), options.next_token_candidates.end(),
                    [&](TokenId id) { return id < 0 || id >= cfg.token_domain; })) {
        throw InvalidRequest("invalid candidate token readout");
    }
    base->next_token_candidates = options.next_token_candidates;
    base->cache_prompt = options.cache_prompt;
    base->gpu_prefix = options.gpu_prefix;
    base->save_gpu_prefix = options.save_gpu_prefix;
    const bool gpu_prefix_readout = bool(options.gpu_prefix || options.save_gpu_prefix);
    base->target_only = runtime::target_only_readout(speculative_backend, options);
    if (gpu_prefix_readout && (prompt.has_media() || options.requested_output_tokens != 1)) {
        throw InvalidRequest("GPU prefix readout requires one-token text requests");
    }
    if (gpu_prefix_readout && window_paging()) {
        // An image keeps its lane's window pages, and up to 1,025 images cannot be held by the
        // window class's fixed size (DESIGN-window-kv.md 4.3).
        throw InvalidRequest("GPU prefix readouts are not supported with window-bounded KV "
                             "(SUROGATE_SERVE_KV_WINDOW_PAGING=0 turns it off)");
    }
    prune_gpu_prefixes();
    drop_stale_adapter_prefixes();
    if (gpu_prefix_readout) {
        if (options.gpu_prefix) {
            const auto found = gpu_prefixes.find(options.gpu_prefix.get());
            // Deliberately not an `InvalidRequest`: the key is well formed and the caller is
            // holding it, so this says the image is gone from *this* engine -- captured
            // elsewhere, or dropped with the program. Nothing the caller sends fixes it, so it
            // must not come back as a 4xx that blames them.
            if (found == gpu_prefixes.end()) throw std::invalid_argument("GPU prefix is unavailable in this engine");
            base->gpu_storage = found->second->storage;
        } else {
            const auto slots = options.save_gpu_prefix->state_slots;
            if (slots == 0 || slots > 1025) throw InvalidRequest("GPU prefix state capacity must be in [1,1025]");
            std::size_t bytes = 0;
            for (const auto& t : prefix_state_tensors(sequences.front(), false, false))
                bytes = (bytes + 255) / 256 * 256 + t.bytes();
            bytes = (bytes + 255) / 256 * 256;
            try { base->gpu_storage = std::make_shared<GpuPrefixStorage>(bytes, slots); }
            catch (const std::exception&) {
                throw RequestError(RequestErrorKind::Overloaded, "not enough GPU memory for parallel classification states");
            }
        }
        if (options.save_gpu_prefix && base->gpu_storage->free.empty())
            throw RequestError(RequestErrorKind::Overloaded, "GPU prefix state capacity exhausted");
    }
    base->prompt_logprobs = options.prompt_logprobs;
    base->top_logprobs = options.top_logprobs;
    base->capture_routing = options.capture_routing;
    base->allow_prefix_reuse = options.allow_prefix_reuse;
    if (shared_prefix_slots != 0 && options.allow_prefix_reuse && prompt.identity.reusable &&
        !prompt.has_media() && !base->target_only && !gpu_prefix_readout && options.prompt_logprobs < 0) {
        base->page_hashes = shared_prefix_hashes(prompt, options.lora_slot);
    }
    base->lora_slot                      = options.lora_slot;
    base->min_tokens                     = options.min_tokens;
    base->stop_barrier_count =
        std::min<std::uint32_t>(options.stop_barrier_count, ops::SamplingConfig::kMaxSuppressed);
    for (std::uint32_t i = 0; i < base->stop_barrier_count; ++i) {
        base->sampling.suppressed[i] = options.stop_barrier[i];
    }
    // Nothing has been produced yet, so the barrier is up for the prefill's own
    // token; the per-round staging lowers it once the request is long enough. A request
    // resumed after a preemption has produced its generated tokens already, and its prefill's
    // token is barred exactly when the decode step it stands for would have been.
    const bool resumed_past_minimum =
        options.resume && options.resume->generated_tokens >= base->min_tokens;
    base->sampling.suppressed_count =
        resumed_past_minimum ? 0 : static_cast<std::int32_t>(base->stop_barrier_count);
    // A prefill graph chunk writes its whole 128-rounded bucket, pad columns included,
    // so the request must own the pages that window can reach as well as its output
    // extent, or mapping the chunk lands outside the entitlement and the round dies.
    // The window is rounded from the chunk's cursor, not from zero: a prefix-reuse
    // follow-up or a rewrite-checkpoint restore starts at an arbitrary frontier, and
    // a chunk at cursor c reaches c + roundup128(prompt - c), which is at most
    // prompt + 127. Reserving to the rounded prompt alone assumed every chunk starts
    // 128-aligned, and a follow-up with a short output budget then killed the engine.
    const std::uint32_t graph_reach_tokens =
        PrefillGraphFamily::graph_prefill_reach(base->summary.prompt_tokens);
    // DSpark (dspark_round.h) writes its draft block's own K / V at [frontier, frontier + 8) of its text-pool planes
    // every round whatever k is: the reservation covers that block past the last output position. 0 elsewhere.
    const std::uint32_t draft_block_tokens =
        family::dspark_drafter<Variant>(cfg) && speculative_backend == SpeculativeBackend::DFlash
            ? static_cast<std::uint32_t>(cfg.dflash.block_size)
            : 0U;
    const std::uint32_t reserved_context_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        capacity,
        std::max<std::uint64_t>(
            static_cast<std::uint64_t>(base->summary.prompt_tokens) +
                (base->summary.effective_output_tokens == 0
                     ? 0U
                     : base->summary.effective_output_tokens - 1U) +
                draft_block_tokens,
            graph_reach_tokens)));
    base->text_kv_page_entitlement = pages_for_tokens(reserved_context_tokens);
    if (speculative_backend == SpeculativeBackend::Mtp) {
        const std::uint32_t mtp_tokens    = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(reserved_context_tokens) + draft_window - 1ULL));
        base->backend_kv_page_entitlement = pages_for_tokens(mtp_tokens);
    } else if (speculative_backend == SpeculativeBackend::DFlash &&
               cfg.dflash.local_layers < cfg.dflash.layers) {
        base->backend_kv_page_entitlement = pages_for_tokens(reserved_context_tokens);
    }
    if (base->target_only) { base->backend_kv_page_entitlement = 0; }
    base->text_kv_page_limit    = base->text_kv_page_entitlement;
    base->backend_kv_page_limit = base->backend_kv_page_entitlement;
    base->summary.reservation   = runtime::AdmissionResources{
          .active_lanes     = 1,
          .main_kv_pages    = base->text_kv_page_entitlement,
          .backend_kv_pages = base->backend_kv_page_entitlement,
    };
    // --kv-admission ondemand: the prompt and a headroom are entitled now, the rest a round at
    // a time (grow_lane_kv), up to the reservation above. A request whose state a recompute
    // cannot reproduce -- prompt scores, routing rows, target-only and GPU-prefix readouts --
    // keeps the whole reservation and is never preempted.
    if (options.resume &&
        (!kv_on_demand_ || options.resume->generated_tokens == 0 ||
         options.resume->generated_tokens >= base->summary.prompt_tokens)) {
        throw std::invalid_argument("resumed request does not describe its generated tokens");
    }
    base->resume = options.resume;
    // Window KV: a DSpark row whose tokens depend on its drafts (top_p < 1, top_k > 0, min_p, one-hot verification) keeps
    // its whole reservation and is never preempted, unless SUROGATE_SERVE_KV_TRUNCATED_ONDEMAND=1. true for other models.
    const bool recompute_allowed = [&] {
        if (!family::dspark_drafter<Variant>(cfg) || speculative_backend != SpeculativeBackend::DFlash) { return true; }
        static const bool truncated_on_demand = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_KV_TRUNCATED_ONDEMAND");
            return raw != nullptr && std::string_view(raw) == "1";
        }();
        // install_sampling's switch and the split routes' (the coupled verify is a split route)
        static const bool coupled = runtime::kv_dspark_verify_coupled(std::getenv("SUROGATE_SPEC_COUPLED"),
                                                                      std::getenv("SUROGATE_SPEC_EXACT_SPLIT"));
        // A reply-phase request is recomputed exactly only when both of its phases are.
        const bool reply_exact = !base->reply.armed ||
            runtime::kv_dspark_row_recomputes_exactly(base->reply.values.temperature, base->reply.values.top_k,
                                                      base->reply.values.top_p, base->reply.values.min_p, coupled);
        return truncated_on_demand ||
               (reply_exact &&
                runtime::kv_dspark_row_recomputes_exactly(base->sampling.temperature, base->sampling.top_k,
                                                          base->sampling.top_p, base->sampling.min_p, coupled));
    }();
    base->summary.on_demand_kv = kv_on_demand_ && !base->target_only && !gpu_prefix_readout &&
                                 options.prompt_logprobs < 0 &&
                                 !(options.capture_routing && routing_capture_enabled) &&
                                 options.next_token_candidates.empty() && !options.reserve_kv && recompute_allowed;
    if (options.resume && !base->summary.on_demand_kv) {
        throw std::invalid_argument("a request that cannot be recomputed was preempted");
    }
    if (base->summary.on_demand_kv) {
        const std::uint32_t admitted_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            reserved_context_tokens,
            std::max<std::uint64_t>(static_cast<std::uint64_t>(base->summary.prompt_tokens) +
                                        kv_admission.headroom_tokens,
                                    graph_reach_tokens)));
        base->text_kv_page_entitlement = pages_for_tokens(admitted_tokens);
        if (base->backend_kv_page_entitlement != 0) {
            const std::uint32_t backend_tokens =
                speculative_backend == SpeculativeBackend::Mtp
                    ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                          capacity, static_cast<std::uint64_t>(admitted_tokens) + draft_window - 1ULL))
                    : admitted_tokens;
            base->backend_kv_page_entitlement =
                std::min(base->backend_kv_page_limit, pages_for_tokens(backend_tokens));
        }
    }
    base->summary.admission = runtime::AdmissionResources{
        .active_lanes     = 1,
        .main_kv_pages    = base->text_kv_page_entitlement,
        .backend_kv_pages = base->backend_kv_page_entitlement,
    };
    if (prompt.has_media()) {
        // The tower these weights carry, which is what the encode will actually run.
        const family::VisionGeometry vision =
            schedule::bound_vision_geometry(model.vision_geometry, model.geometry);
        auto control = std::make_shared<family::VisionControl>(
            family::build_vision_control(prompt, vision.position_embeddings, vision.merge, vision.gemma_version == 4,
                                         vision.video_pool));
        std::size_t max_merged     = 0;
        std::uint32_t previous_end = 0;
        for (const family::VisionItemControl& item : control->items) {
            if (item.scatter_indices.empty()) {
                throw std::invalid_argument("vision item has no Text consumer columns");
            }
            const auto first = static_cast<std::uint32_t>(item.scatter_indices.front());
            const auto last  = static_cast<std::uint32_t>(item.scatter_indices.back());
            const std::uint32_t begin =
                speculative_backend == SpeculativeBackend::Mtp && first != 0 ? first - 1 : first;
            const std::uint32_t end = last + 1;
            if (begin < previous_end) {
                throw std::invalid_argument("vision item consumer spans overlap");
            }
            if (end > base->summary.prompt_tokens) {
                throw std::invalid_argument("vision item consumer span exceeds prompt");
            }
            if (schedule::VisionContext::workspace_bytes(vision, item) > work.capacity()) {
                throw std::invalid_argument("vision item exceeds the Program workspace envelope");
            }
            previous_end = end;
            max_merged   = std::max(max_merged, item.merged_count);
        }
        base->vision_transient_bytes =
            schedule::VisionContext::encoding_transient_bytes(vision, max_merged,
                vision.attention_mode ? std::size_t(std::min(prefill_chunk, base->summary.prompt_tokens)) * cfg.residual *
                    dtype_size(cfg.residual_dtype()) : 0);
        base->vision_control         = std::move(control);
    }

    if (prompt.identity.rewrite_checkpoint) {
        const RewriteCheckpointSpec candidate = *prompt.identity.rewrite_checkpoint;
        if (candidate.frontier == 0 || candidate.frontier > base->summary.prompt_tokens) {
            throw std::invalid_argument(
                "rewrite checkpoint frontier must lie at or inside the prompt frontier");
        }
        base->rewrite_checkpoint = candidate;
    }
    const std::size_t cold_prefill_splits =
        (base->vision_control != nullptr ? base->vision_control->items.size() : 0ULL) +
        (base->rewrite_checkpoint &&
                 base->rewrite_checkpoint->frontier < base->summary.prompt_tokens
             ? 1ULL
             : 0ULL);
    base->summary.service_work_quanta =
        projected_service_work(base->summary, 0, prefill_chunk, cold_prefill_splits) +
        projected_vision_work(model.vision_geometry, cfg.layers,
                              base->vision_control ? base->vision_control->items.size() : 0);
    return RequestBasePlan(std::move(base));
}

RequestPlan ProgramImplCore::plan_request_for_lane(std::uint32_t lane,
                                                   const PreparedPromptData& prompt,
                                                   const RequestBasePlan& base_plan) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (base_plan.impl_->gpu_prefix) {
        const auto it = gpu_prefixes.find(base_plan.impl_->gpu_prefix.get());
        // As above, and more so here: the base plan already found this image, so reaching this
        // means it left the engine between planning and admission. Engine state, not a bad
        // request -- `find_admission_lane`'s caller fails only this request, and the endpoint
        // must report that as an internal fault the caller may retry, not as a 4xx.
        if (it == gpu_prefixes.end()) throw std::invalid_argument("GPU prefix is unavailable in this engine");
        auto plan = plan_request_for_sequence(lane, it->second->state, prompt, base_plan);
        plan.impl_->device_prefix = it->second;
        return plan;
    }
    auto resident = plan_request_for_sequence(lane, sequences[lane], prompt, base_plan);
    if (base_plan.impl_->target_only) return resident;
    if (base_plan.impl_->allow_prefix_reuse && prompt.identity.reusable) {
        if (host_tier) { drain_host_losses(); }
        auto saved = archived_prefixes.match(prompt.token_ids, [&](const ArchivedSequence& value) {
            return plan_request_for_sequence(lane, value.state, prompt, base_plan, true)
                .summary().reusable_prompt_tokens;
        }, speculative_backend == SpeculativeBackend::None &&
           decoder->linear_attention.layer_count() == 0 && decoder->ple.empty() &&
           !window_paging(), prompt.identity.prefix_cache_scope); // a saved window exists at its frontiers only
        // A host-tier snapshot is usable only while the pool still holds every object of it (another
        // replica may have needed the room) and they are complete; the plan keeps them until done.
        std::shared_ptr<family::detail::HostKvPool::Lease> host_lease;
        if (saved && saved->tier) {
            host_lease = lease_host_snapshot(*saved);
            if (!host_lease) { saved.reset(); }
        }
        if (saved) {
            auto cached = plan_request_for_sequence(lane, saved->state, prompt, base_plan, true);
            if (saved && cached.summary().reusable_prompt_tokens > resident.summary().reusable_prompt_tokens) {
                cached.impl_->summary.host_restore = static_cast<bool>(saved->tier);
                cached.impl_->archived = std::move(saved);
                cached.impl_->host_lease = std::move(host_lease);
                resident = std::move(cached);
            }
        }
        const auto& hashes = base_plan.impl_->page_hashes;
        if (hashes && !shared_prefixes.empty()) {
            if (auto entry = find_shared_prefix(prompt, *hashes, base_plan.impl_->lora_slot);
                entry && entry->tokens > resident.summary().reusable_prompt_tokens &&
                (!window_paging() || entry->window)) {
                auto shared = plan_request_for_sequence(lane, entry->state, prompt, base_plan, true);
                if (shared.impl_->reuse == ReusePath::AppendAtFrontier &&
                    shared.impl_->reuse_base == entry->tokens) {
                    // The fork borrows the prefix's whole pages; the request owns the rest. The
                    // MTP head's are borrowed through `tokens - 1` (restore_shared_prefix).
                    shared.impl_->summary.admission.main_kv_pages -=
                        entry->tokens / static_cast<std::uint32_t>(kPagedKVPageSize);
                    if (entry->backend_pages) {
                        shared.impl_->summary.admission.backend_kv_pages -=
                            (entry->tokens - 1) / static_cast<std::uint32_t>(kPagedKVPageSize);
                    }
                    shared.impl_->shared_prefix = std::move(entry);
                    return shared;
                }
            }
        }
    }
    return resident;
}

RequestPlan ProgramImplCore::plan_request_for_sequence(std::uint32_t lane,
    const SequenceState& sequence, const PreparedPromptData& prompt,
    const RequestBasePlan& base_plan, bool archived) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    const RequestControl& request = requests[lane];
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        throw std::logic_error("cannot plan a request while Program is active or pending");
    }
    if (base_plan.impl_ == nullptr) { throw std::logic_error("request base plan is empty"); }
    const RequestBasePlanImpl& base = *base_plan.impl_;
    // What the request's adapter slot holds now: state computed under other bytes is not reused.
    const std::uint64_t lora_generation = adapter_kv_generation(base.lora_slot);

    auto plan                         = std::make_unique<RequestPlanImpl>();
    plan->summary                     = base.summary;
    plan->retain_prefix               = base.allow_prefix_reuse && prompt.identity.reusable;
    plan->next_token_candidates = base.next_token_candidates;
    plan->cache_prompt = base.cache_prompt;
    plan->target_only = base.target_only;
    plan->gpu_prefix = base.gpu_prefix;
    plan->save_gpu_prefix = base.save_gpu_prefix;
    plan->gpu_storage = base.gpu_storage;
    plan->prompt_logprobs = base.prompt_logprobs;
    plan->top_logprobs = base.top_logprobs;
    plan->capture_routing = base.capture_routing;
    plan->sampling                    = base.sampling;
    plan->logit_bias                   = base.logit_bias;
    plan->constraint                   = base.constraint;
    plan->text_kv_page_entitlement    = base.text_kv_page_entitlement;
    plan->backend_kv_page_entitlement = base.backend_kv_page_entitlement;
    plan->text_kv_page_limit          = base.text_kv_page_limit;
    plan->backend_kv_page_limit       = base.backend_kv_page_limit;
    plan->resume                      = base.resume;
    plan->lora_slot                   = base.lora_slot;
    plan->min_tokens                  = base.min_tokens;
    plan->stop_barrier_count          = base.stop_barrier_count;
    plan->reply                       = base.reply;
    plan->page_hashes                 = base.page_hashes;

    // Even a target-only readout may contain images. Plan its transient memory and
    // vision work before returning, just as for a generating request.
    const auto finish_plan = [&]() {
        if (base.vision_control != nullptr) {
            VisionPrefillPlan vision;
            vision.control = base.vision_control;
            vision.uses.reserve(base.vision_control->items.size());
            for (std::size_t index = 0; index < base.vision_control->items.size(); ++index) {
                const family::VisionItemControl& item = base.vision_control->items[index];
                const auto first          = static_cast<std::uint32_t>(item.scatter_indices.front());
                const auto last           = static_cast<std::uint32_t>(item.scatter_indices.back());
                const std::uint32_t begin = plan->prepare_mtp && first != 0 ? first - 1 : first;
                const std::uint32_t end   = last + 1;
                if (end <= plan->reuse_base) { continue; }
                vision.uses.push_back(VisionUseSpan{begin, end, static_cast<std::uint32_t>(index)});
            }
            if (!vision.uses.empty()) {
                plan->summary.transient_alignment = 256;
                plan->summary.transient_bytes     = base.vision_transient_bytes;
                plan->vision                      = std::move(vision);
            }
        }

        const std::size_t prefill_splits =
            (plan->vision ? plan->vision->uses.size() : 0ULL) +
            (plan->rewrite_checkpoint_capture &&
                     plan->rewrite_checkpoint_capture->frontier < plan->summary.prompt_tokens
                 ? 1ULL
                 : 0ULL);
        plan->summary.service_work_quanta =
            projected_service_work(plan->summary, plan->reuse_base, prefill_chunk, prefill_splits) +
            projected_vision_work(model.vision_geometry, cfg.layers,
                                  plan->vision ? plan->vision->uses.size() : 0);
        return RequestPlan(std::move(plan));
    };

    if (base.target_only) {
        if (base.gpu_prefix) {
            const auto frontier = sequence.execution_frontier;
            if (!sequence.target_only || !sequence.tail_hidden_valid || frontier > prompt.token_ids.size() ||
                !family::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity, frontier, base.lora_slot,
                                                lora_generation)) {
                throw std::invalid_argument("request does not extend its GPU prefix with the same adapter");
            }
            plan->reuse = ReusePath::AppendAtFrontier;
            plan->reuse_base = frontier;
            plan->summary.reusable_prompt_tokens = frontier;
            plan->summary.admission.main_kv_pages -= frontier / kPagedKVPageSize;
        }
        return finish_plan();
    }
    const bool same_scope = prompt.identity.prefix_cache_scope == sequence.prefix_identity.prefix_cache_scope();
    if (same_scope && !sequence.target_only && base.allow_prefix_reuse && prompt.identity.reusable && sequence.retained && !sequence.cached_scores.empty()) {
        const auto limit = std::min({prompt.token_ids.size(), sequence.ledger.size(), sequence.cached_scores.size()});
        const auto needed = std::min(cfg.token_domain, std::max(0, base.prompt_logprobs));
        std::uint32_t count = 1;
        while (count < limit && sequence.cached_scores[count].selected.token_id == prompt.token_ids[count] &&
               sequence.cached_scores[count].top.size() >= std::size_t(needed)) ++count;
        if (limit >= 1 && family::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity, count, base.lora_slot,
                                                         lora_generation)) {
            plan->reusable_scores = count;
        }
    }

    if (same_scope && !sequence.target_only && base.allow_prefix_reuse && prompt.identity.reusable && sequence.retained) {
        auto append_frontier = reusable_append_frontier(sequence);
        if (speculative_backend == SpeculativeBackend::None &&
            decoder->linear_attention.layer_count() == 0 && decoder->ple.empty()) {
            // Attention KV is reusable at any matching token boundary. If the
            // saved hidden belongs to a later token, replay the prompt's final
            // token to recover the correct head input.
            const auto limit = std::min({std::size_t(sequence.text_kv_valid),
                                         sequence.ledger.size(), prompt.token_ids.size()});
            std::uint32_t shared = 0;
            while (shared < limit && sequence.ledger[shared] == prompt.token_ids[shared]) { ++shared; }
            if (shared != sequence.execution_frontier || !sequence.tail_hidden_valid) {
                shared = std::min(shared, static_cast<std::uint32_t>(prompt.token_ids.size() - 1));
            }
            append_frontier = shared;
        }
        if (!sequence.tail_hidden_valid && append_frontier >= prompt.token_ids.size()) {
            append_frontier = static_cast<std::uint32_t>(prompt.token_ids.size() - 1);
        }
        const bool dflash_append_ready =
            speculative_backend != SpeculativeBackend::DFlash ||
            sequence.dflash_context_frontier == sequence.execution_frontier;
        // Window-bounded KV: a frontier whose window is gone is no append point; the checkpoint
        // below may still be one.
        const bool append_window_ready = window_reusable(sequence, append_frontier, archived);
        if (append_frontier != 0 && dflash_append_ready && append_window_ready &&
            family::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                            append_frontier, base.lora_slot, lora_generation)) {
            plan->reuse      = ReusePath::AppendAtFrontier;
            plan->reuse_base = append_frontier;
        } else if ((!archived || decoder->can_acquire_checkpoint(lane)) &&
                   sequence.rewrite_checkpoint.valid && sequence.rewrite_checkpoint.frontier != 0 &&
                   sequence.rewrite_checkpoint.frontier <= prompt.token_ids.size() &&
                   family::detail::prefix_matches(prompt, sequence.ledger,
                                                   sequence.prefix_identity,
                                                   sequence.rewrite_checkpoint.frontier,
                                                   base.lora_slot, lora_generation)) {
            plan->reuse      = restore_path(sequence.rewrite_checkpoint.kind);
            plan->reuse_base = sequence.rewrite_checkpoint.frontier;
        }
    }

    // A fork's borrowed pages are shared and read-only: a reuse that would rewind into them
    // starts over instead. The suffix's first write lands at `reuse_base`, so its page must be
    // owned (rounding up let a rewind into the last borrowed page through); an MTP bridge
    // rewrites the head's column at `reuse_base - 1`.
    if (plan->reuse != ReusePath::FullReset && sequence.kv && plan->reuse_base > 0 &&
        (plan->reuse_base / static_cast<std::uint32_t>(kPagedKVPageSize) <
             sequence.kv->text.borrowed_pages() ||
         (speculative_backend == SpeculativeBackend::Mtp && sequence.kv->backend &&
          (plan->reuse_base - 1) / static_cast<std::uint32_t>(kPagedKVPageSize) <
              sequence.kv->backend->borrowed_pages()))) {
        plan->reuse      = ReusePath::FullReset;
        plan->reuse_base = 0;
    }

    if (speculative_backend == SpeculativeBackend::Mtp) {
        const bool append_ready =
            plan->reuse == ReusePath::AppendAtFrontier && sequence.tail_hidden_valid &&
            decoder->mtp_cache() != nullptr &&
            (plan->reuse_base == 0 || sequence.mtp_kv_valid >= plan->reuse_base - 1);
        const bool checkpoint_ready = is_rewrite_checkpoint_restore(plan->reuse) &&
                                      decoder->mtp_cache() != nullptr && plan->reuse_base != 0 &&
                                      sequence.mtp_kv_valid >= plan->reuse_base - 1;
        if (plan->reuse != ReusePath::FullReset && !append_ready && !checkpoint_ready) {
            plan->reuse      = ReusePath::FullReset;
            plan->reuse_base = 0;
        }
    }

    if (is_rewrite_checkpoint_restore(plan->reuse) &&
        speculative_backend == SpeculativeBackend::DFlash &&
        (!dflash || (!archived && (!sequence.kv || (dflash->full && !sequence.kv->backend))) ||
         sequence.dflash_context_frontier < plan->reuse_base)) {
        plan->reuse      = ReusePath::FullReset;
        plan->reuse_base = 0;
    }

    // Dense KV can rewind to a shared prefix, but its retained final hidden
    // belongs to the old end. Replay the predecessor of a changed token when
    // its score is missing, rather than scoring it from that stale hidden.
    if (base.prompt_logprobs >= 0 && plan->reuse == ReusePath::AppendAtFrontier &&
        plan->reuse_base > 0 && plan->reuse_base < sequence.execution_frontier &&
        plan->reusable_scores == plan->reuse_base) {
        --plan->reuse_base;
    }

    // Missing scores before the retained frontier require prefill replay. Its
    // boundary token can be scored from the retained final hidden state.
    if (base.prompt_logprobs >= 0 && plan->reuse_base > 0 &&
        (plan->reusable_scores < plan->reuse_base ||
         (plan->reuse == ReusePath::AppendAtFrontier && !sequence.tail_hidden_valid &&
          plan->reusable_scores == plan->reuse_base))) {
        plan->reuse = ReusePath::FullReset;
        plan->reuse_base = 0;
    }

    // Window-bounded KV: whatever path was chosen must find its window there (a checkpoint whose
    // window was not kept, a saved state's inner prefix, the prompt-logprobs step back): otherwise start over.
    if (plan->reuse != ReusePath::FullReset && !window_reusable(sequence, plan->reuse_base, archived)) {
        plan->reuse      = ReusePath::FullReset;
        plan->reuse_base = 0;
    }

    // Snapshot storage follows the request's existing prefix-cache policy.
    static const std::optional<RewriteCheckpointSpec> kNoCheckpoint;
    const std::optional<RewriteCheckpointSpec>& desired =
        base.allow_prefix_reuse ? base.rewrite_checkpoint : kNoCheckpoint;
    const bool existing_checkpoint_matches =
        (!archived || decoder->can_acquire_checkpoint(lane)) &&
        desired && plan->reuse != ReusePath::FullReset && sequence.rewrite_checkpoint.valid &&
        sequence.rewrite_checkpoint.frontier == desired->frontier &&
        family::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                        desired->frontier, base.lora_slot, lora_generation);
    if (!desired) {
        plan->rewrite_checkpoint_action = RewriteCheckpointAction::Drop;
    } else if (existing_checkpoint_matches) {
        plan->rewrite_checkpoint_action = sequence.rewrite_checkpoint.kind == desired->kind
                                              ? RewriteCheckpointAction::KeepExisting
                                              : RewriteCheckpointAction::ReclassifyExisting;
    } else if (desired->frontier > plan->reuse_base) {
        // Deferral skips snapshot retention. Recurrent prefill still preserves
        // the boundary so cache policy cannot change its arithmetic.
        static const bool defer_capture = [] {
            const char* env = std::getenv("SUROGATE_SERVE_DEFER_REWRITE_CHECKPOINT");
            return env != nullptr && env[0] == '1';
        }();
        if (defer_capture) {
            plan->rewrite_checkpoint_action = RewriteCheckpointAction::DeferCapture;
        } else {
            plan->rewrite_checkpoint_action  = RewriteCheckpointAction::CaptureNew;
            plan->rewrite_checkpoint_capture = desired;
        }
    } else {
        // The selected continuation state is already past the desired boundary. It remains a
        // valid hit; do not replay an otherwise reusable prefix merely to materialize an older
        // auxiliary snapshot. A later request can still use the checkpoint currently retained.
        plan->rewrite_checkpoint_action = RewriteCheckpointAction::DeferCapture;
    }

    plan->summary.reusable_prompt_tokens = plan->reuse_base;
    // SUROGATE_SERVE_REUSE_TRACE=1: every non-FullReset plan, with enough identity to correlate
    // a later wrong answer with the reuse decision that produced it.
    static const bool reuse_trace = std::getenv("SUROGATE_SERVE_REUSE_TRACE") != nullptr;
    if (reuse_trace && plan->reuse != ReusePath::FullReset) {
        const auto head = [](const auto& tokens, std::size_t n) {
            std::string out;
            for (std::size_t i = 0; i < n && i < tokens.size(); ++i) {
                out += std::to_string(tokens[i]);
                out += ',';
            }
            return out;
        };
        std::fprintf(stderr,
                     "reuse-trace: plan lane %u path %d base %u frontier %u prompt %zu "
                     "prompt_head %s ledger_head %s\n",
                     lane, static_cast<int>(plan->reuse), plan->reuse_base,
                     sequence.execution_frontier, prompt.token_ids.size(),
                     head(prompt.token_ids, 6).c_str(), head(sequence.ledger, 6).c_str());
    }
    if (speculative_backend == SpeculativeBackend::Mtp) {
        if (plan->reuse == ReusePath::FullReset) {
            plan->prepare_mtp = true;
        } else if (plan->reuse == ReusePath::AppendAtFrontier) {
            plan->prepare_mtp = true;
            plan->mtp_bridge  = plan->reuse_base < plan->summary.prompt_tokens
                                    ? MtpBridgeMode::BeforeSuffix
                                    : MtpBridgeMode::AfterExactHit;
        } else if (is_rewrite_checkpoint_restore(plan->reuse)) {
            plan->prepare_mtp = true;
            plan->mtp_bridge  = plan->reuse_base < plan->summary.prompt_tokens
                                    ? MtpBridgeMode::BeforeSuffix
                                    : MtpBridgeMode::AfterExactHit;
        }
    }

    return finish_plan();
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
