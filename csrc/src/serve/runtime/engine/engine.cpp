#include "api/family/prepared_prompt.h"
#include "api/engine.h"

#include "core/device.h"
#include "core/device_footprint.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/thought_budget.h"
#include "runtime/contract/forced_tokens.h"
#include "runtime/contract/reply_phase.h"
#include "core/limits.h"
#include "runtime/contract/types.h"
#include "ops/linear/w8a8/w4fp4_plane.h"
#include "ops/linear/marlin/marlin_plane.h"
#include "ops/linear/w8a8/w8fp8_plane.h"
#include "api/ops/lora_store.h"
#include "core/engine_context.h"
#include "core/sleep.h"
#include "core/unified_memory.h"
#include "runtime/engine/concurrent_executor.h"
#include "targets/registry.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace sinfer {


namespace {

/// A reservation as Engine::reserve_submissions hands it out: the executor's places, and the
/// engine that owns that executor, kept alive while the caller holds them. The engine is
/// declared first, so the places go back before it can go. The executor only ever stores the
/// places themselves (resolve_request_options unwraps this), so no request keeps its own engine
/// alive.
struct EngineReservation final : SubmissionReservation {
    std::shared_ptr<void> engine;
    std::shared_ptr<SubmissionReservation> places;
    bool take() noexcept override { return places->take(); }
    void give_back() noexcept override { places->give_back(); }
    const void* issuer() const noexcept override { return places->issuer(); }
};

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    if (options.execution.prompt_logprobs < -1 || options.execution.prompt_logprobs > 20 ||
        options.execution.top_logprobs < -1 || options.execution.top_logprobs > 20) {
        throw std::invalid_argument("log-probability counts must be between 0 and 20");
    }
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    if (!options.execution.next_token_candidates.empty() && options.execution.requested_output_tokens != 1) {
        throw std::invalid_argument("candidate readout requires exactly one output token");
    }
    resolved.execution.next_token_candidates = std::move(options.execution.next_token_candidates);
    resolved.execution.cache_prompt = options.execution.cache_prompt;
    if ((options.execution.gpu_prefix || options.execution.save_gpu_prefix) &&
        options.execution.requested_output_tokens != 1) {
        throw std::invalid_argument("GPU prefix readout requires one output token");
    }
    resolved.execution.gpu_prefix = std::move(options.execution.gpu_prefix);
    resolved.execution.save_gpu_prefix = std::move(options.execution.save_gpu_prefix);
    resolved.execution.reservation     = std::move(options.execution.reservation);
    if (const auto* held = dynamic_cast<const EngineReservation*>(resolved.execution.reservation.get())) {
        resolved.execution.reservation = held->places;
    }
    resolved.execution.prompt_logprobs = options.execution.prompt_logprobs;
    resolved.execution.top_logprobs = options.execution.top_logprobs;
    resolved.execution.capture_routing = options.execution.capture_routing;
    resolved.execution.lora_slot               = options.execution.lora_slot;
    resolved.execution.min_tokens              = options.execution.min_tokens;
    resolved.execution.stop_barrier            = options.execution.stop_barrier;
    resolved.execution.stop_barrier_count      = options.execution.stop_barrier_count;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    return resolved;
}

std::string context_capacity_error(std::uint32_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

} // namespace

class PreparedPrompt::Impl {
public:
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         family::PreparedPrompt prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    family::PreparedPrompt value;
};

std::vector<TokenId> PreparedPrompt::token_ids() const {
    if (!impl_) { return {}; }
    return family::PreparedPromptAccess::view(impl_->value).token_ids;
}

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
    // One ConcurrentExecutor per target instance, derived from the registry's
    // own list so a new target needs no edit here.
    using Executor = runtime::ExecutorVariantFor<targets::ActiveTarget>;

    explicit Impl(EngineOptions engine_options)
        : options(with_memory_limit(normalized_device(std::move(engine_options)))),
          device(options.device) {
        if (!options.borrowed_weights.empty() && !options.devices.empty()) {
            throw std::invalid_argument("borrowed weights currently require a single device");
        }
        if (options.sleep_enable) {
            // Sleep frees GPU memory by moving a model to pinned host memory. On a GPU that
            // allocates from system memory (the DGX Spark's GB10, Jetson) that is the same RAM,
            // so a sleeping model would free nothing and hold its weights twice.
            const auto placement = options.devices.empty() ? std::vector<int>{options.device} : options.devices;
            for (int gpu : placement) {
                if (device_is_integrated(gpu)) {
                    throw std::invalid_argument(
                        "sleep mode is not available on GPU " + std::to_string(gpu) +
                        ": it shares the system's memory (DGX Spark, Jetson), so a sleeping model "
                        "would free none of it; start without --enable-sleep-mode");
                }
            }
        }
        // The engine's op-layer state home. Bound here so everything target
        // construction creates -- Marlin scratch and adoption, LoRA banks,
        // sleepable arenas (which record this as their owner) -- lands in THIS
        // engine's context; the executor's worker thread binds the same object,
        // so addresses captured into graphs now and used by rounds later agree.
        options.ops_context = &ops_context;
        auto* previous_context = const_cast<ops::EngineOpsContext*>(
            static_cast<const ops::EngineOpsContext*>(ops::current_ops_owner()));
        ops::bind_ops_context(&ops_context);
        struct ConstructionContextGuard {
            ops::EngineOpsContext* previous;
            ~ConstructionContextGuard() {
                set_sleepable_allocations(false);
                ops::bind_ops_context(previous);
            }
        } construction_context_guard{previous_context};
        // surogate vendor patch (PATCHES.md #20): the engine opts into the
        // derived FP8 prefill plane (op tests stay int8-exact by default;
        // SUROGATE_SERVE_FP8_PREFILL=0 vetoes).
        // Sleep mode: every owning DeviceArena constructed while this is set
        // becomes a VMM-backed sleepable region. Scoped to target construction
        // so arenas made elsewhere (tests, later tools) stay ordinary.
        set_sleepable_allocations(options.sleep_enable);
        ops::detail::w8fp8_plane_set_enabled(true);
        ops::detail::marlin_plane_set_enabled(true);
        ops::detail::marlin_set_fixed_m(static_cast<int>(decode_batch_capacity(options.max_concurrency)));
        // surogate vendor patch (PATCHES.md #21): NVFP4 prefill profile is
        // an explicit opt-in (quality class change).
        if (const char* mode = std::getenv("SUROGATE_SERVE_PREFILL_QUANT");
            mode != nullptr && std::string_view(mode) == "fp4") {
            if (fp4_tensor_cores(ops::detail::w8_device_compute_capability())) {
                ops::detail::w8_prefill_quant_set_mode(ops::detail::PrefillQuantMode::Fp4);
            } else {
                // NVFP4 needs the sm_120a block-scale tensor cores; explicit
                // requests degrade loudly, never silently.
                std::fprintf(stderr,
                             "surogate-serve: SUROGATE_SERVE_PREFILL_QUANT=fp4 requires an "
                             "sm_120 or sm_121 GPU (found CC %d.%d); falling back to the default "
                             "quant profile.\n",
                             ops::detail::w8_device_compute_capability() / 10,
                             ops::detail::w8_device_compute_capability() % 10);
            }
        }
        auto constructed = options.devices.size() > 1 ? targets::construct_pipeline_target(options)
                                                      : targets::construct_target(options, device);
        active            = std::move(constructed.active);
        load              = std::move(constructed.load);
        sampling_defaults = constructed.sampling_defaults;
        // An automatic context (max_context == 0) is resolved by the target against the device's
        // free memory; every consumer below — the executors, admission, the prompt ceiling —
        // must see the resolved value, not the request.
        if (constructed.resolved_max_context != 0) {
            options.max_context = constructed.resolved_max_context;
        }
        // Every arm of what used to be a twelve-way if-constexpr ladder here
        // built ConcurrentExecutor<Instance> from the instance it matched, so
        // the ladder only restated its own subject.
        executor = std::visit(
            [&](auto& target_ptr) -> Executor {
                using Instance =
                    typename std::remove_reference_t<decltype(target_ptr)>::element_type;
                return std::make_unique<runtime::ConcurrentExecutor<Instance>>(*target_ptr,
                                                                              options);
            },
            active);
    }

    ~Impl() noexcept {
        executor.emplace<std::monostate>();
        try {
            device.synchronize();
        } catch (...) {}
    }

    // A pipeline names its cards in `devices`; the engine's own context, its streams and
    // everything that reads `device` -- the log's environment, the worker's binding -- must
    // live on one of them. Left at the default, every pipeline put a context on card 0 whether
    // it ran there or not, which on a shared host is someone else's card.
    static EngineOptions normalized_device(EngineOptions options) {
        if (!options.devices.empty()) { options.device = options.devices.front(); }
        return options;
    }

    // Registers the per-device budget before anything is allocated, so every sizing decision
    // of the load reads free memory within it (core/device_footprint.h).
    static EngineOptions with_memory_limit(EngineOptions options) {
        if (options.gpu_memory_limit_bytes != 0) {
            set_device_memory_limit(options.device, options.gpu_memory_limit_bytes);
            for (const int device : options.devices) {
                set_device_memory_limit(device, options.gpu_memory_limit_bytes);
            }
        }
        return options;
    }

    // Declared first so it is destroyed last: the executor's teardown and the
    // arenas' teardown may still touch context-homed state.
    ops::EngineOpsContext ops_context;
    EngineOptions options;
    DeviceContext device;
    targets::ActiveTarget active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    Executor executor;
    bool memory_asleep = false;
};

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const SamplingMode sampling_mode =
        input.options.enable_thinking ? SamplingMode::Thinking : SamplingMode::NonThinking;
    return std::visit(
        [&](const auto& target_ptr) -> PreparedPrompt {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            auto prepared      = target_ptr->loaded->frontend.prepare(std::move(input), control);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > target_ptr->capacity) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    context_capacity_error(info.prompt_tokens, target_ptr->capacity), info);
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, sampling_mode, std::move(prepared)));
        },
        impl_->active);
}

PreparedPrompt Engine::prepare_text(std::string_view text, bool allow_prefix_identity) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& target_ptr) -> PreparedPrompt {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            auto prepared =
                target_ptr->loaded->frontend.prepare_text(text, allow_prefix_identity);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > target_ptr->capacity) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    context_capacity_error(info.prompt_tokens, target_ptr->capacity), info);
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            // A raw prompt has no reasoning turn to resume, so the session starts outside one.
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, SamplingMode::NonThinking, std::move(prepared)));
        },
        impl_->active);
}

bool Engine::supports_chat() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) -> bool {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.supports_chat();
        },
        impl_->active);
}

std::vector<std::pair<TokenId, std::string>> Engine::named_special_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) -> std::vector<std::pair<TokenId, std::string>> {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.named_special_tokens();
        },
        impl_->active);
}

std::optional<TokenId> Engine::token_id(std::string_view spelling) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& target_ptr) -> std::optional<TokenId> {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.token_id(spelling);
        },
        impl_->active);
}

std::size_t Engine::max_chars_per_token() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) -> std::size_t {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.max_chars_per_token();
        },
        impl_->active);
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& target_ptr) -> PreparedPrompt {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            auto prepared      = target_ptr->loaded->frontend.prepare_tokens(std::move(token_ids),
                                                                             allow_prefix_identity);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > target_ptr->capacity) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    context_capacity_error(info.prompt_tokens, target_ptr->capacity), info);
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, SamplingMode::Thinking, std::move(prepared)));
        },
        impl_->active);
}

std::vector<TokenId> Engine::encode_fragment(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([&](const auto& target) {
        return target->loaded->frontend.encode_fragment(text);
    }, impl_->active);
}

PreparedPrompt Engine::continue_prompt(const PreparedPrompt& prompt, std::span<const TokenId> suffix) const {
    if (!impl_ || !prompt.impl_) { throw std::logic_error("engine or prepared prompt is empty"); }
    const auto count = static_cast<std::uint64_t>(prompt.summary().prompt_tokens) + suffix.size();
    if (count > impl_->options.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded, "continued prompt exceeds Engine max_context");
    }
    auto prepared = prompt.impl_->value.with_suffix(suffix);
    auto summary = prepared.summary();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        summary, prompt.impl_->prepare, prompt.impl_->sampling_mode, std::move(prepared)));
}

PreparedPrompt Engine::continue_answer(const PreparedPrompt& prompt, std::span<const TokenId> continuation) const {
    if (!impl_ || !prompt.impl_) { throw std::logic_error("engine or prepared prompt is empty"); }
    const auto count = static_cast<std::uint64_t>(prompt.summary().prompt_tokens) + continuation.size();
    if (count > impl_->options.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded, "continued prompt exceeds Engine max_context");
    }
    auto prepared = prompt.impl_->value.with_answer_continuation(continuation);
    auto summary = prepared.summary();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        summary, prompt.impl_->prepare, prompt.impl_->sampling_mode, std::move(prepared)));
}

std::string Engine::reasoning_close() const {
    if (!impl_) { throw std::logic_error("Engine is moved from"); }
    return std::visit([](const auto& target) { return target->loaded->frontend.reasoning_close(); }, impl_->active);
}

std::vector<std::string> Engine::token_texts(std::span<const TokenId> ids) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& target_ptr) {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.token_texts(ids);
        },
        impl_->active);
}

std::vector<TokenId> Engine::default_stop_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) -> std::vector<TokenId> {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            const StopPolicy& policy = target_ptr->loaded->frontend.default_stop_policy();
            return policy.token_ids;
        },
        impl_->active);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& target_ptr) {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.count_tokens(std::move(input), control);
        },
        impl_->active);
}

PromptCapabilities Engine::prompt_capabilities() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.prompt_capabilities();
        },
        impl_->active);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                std::chrono::steady_clock::time_point pending_deadline,
                                std::shared_ptr<void> lifetime) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }

    const auto thinking_budget = options.execution.thinking_token_budget;
    if (!options.execution.prefix_cache_scope.empty()) {
        family::PreparedPromptAccess::set_prefix_cache_scope(prompt.impl_->value,
                                                              std::move(options.execution.prefix_cache_scope));
    }
    const std::string json_schema = options.execution.json_schema;
    // The answer's schema waits for the end of the reasoning the prompt opened (ExecutionOptions).
    const bool json_after_reasoning = options.execution.json_after_reasoning &&
        family::PreparedPromptAccess::view(prompt.impl_->value).starts_in_reasoning;
    const std::string tool_tag = options.execution.structural_tag;
    const std::vector<TokenId> forced_ids = options.execution.forced_token_ids;
    if (!json_schema.empty() && !tool_tag.empty()) { throw std::invalid_argument("conflicting output constraints"); }
    if ((!json_schema.empty() || !tool_tag.empty()) && (!options.stop.include_model_defaults || options.execution.min_tokens != 0 ||
        !options.stop.strings.empty() || !options.stop.token_ids.empty())) {
        throw std::invalid_argument("JSON constraints require model stop tokens, min_tokens=0, and no custom stops");
    }
    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options));
    std::visit([&](const auto& target) {
        target->loaded->frontend.validate_sampling_tokens(resolved_options.execution.sampling);
    }, impl_->active);
    if (!json_schema.empty()) {
        std::visit([&](const auto& target) {
            const auto& frontend = target->loaded->frontend;
            if (json_after_reasoning) {
                resolved_options.execution.constraint = frontend.compile_json_constraint_after_reasoning(json_schema);
            }
            if (!resolved_options.execution.constraint) {
                resolved_options.execution.constraint = frontend.compile_json_constraint(json_schema);
                // JSON from the first token is answer text, even under a reasoning region the prompt opened.
                resolved_options.output.structured = true;
            }
        }, impl_->active);
    }
    if (!tool_tag.empty()) {
        resolved_options.execution.constraint = std::visit([&](const auto& target) {
            return target->loaded->frontend.compile_tool_constraint(tool_tag);
        }, impl_->active);
    }
    if (!forced_ids.empty()) {
        // A measurement hook (runtime/contract/forced_tokens.h), off unless the server opted in.
        const char* enabled = std::getenv("SUROGATE_SERVE_DEBUG_FORCED_TOKENS");
        if (enabled == nullptr || std::string_view(enabled) != "1") {
            throw std::invalid_argument("debug_forced_token_ids needs SUROGATE_SERVE_DEBUG_FORCED_TOKENS=1");
        }
        if (resolved_options.execution.constraint || thinking_budget) {
            throw std::invalid_argument("debug_forced_token_ids cannot be combined with another output constraint");
        }
        resolved_options.execution.constraint = std::make_shared<ForcedTokens>(forced_ids);
    }
    if (thinking_budget) {
        const auto vocabulary = std::visit([](const auto& target) {
            return target->loaded->frontend.reply_phase_vocabulary();
        }, impl_->active);
        if (!vocabulary.open || !vocabulary.close || *vocabulary.open == *vocabulary.close ||
            *vocabulary.open < 0 || *vocabulary.close < 0 || vocabulary.model_opens || resolved_options.output.raw) {
            throw std::invalid_argument("thinking_token_budget requires a parsed, single-token thought span");
        }
        const auto& view = family::PreparedPromptAccess::view(prompt.impl_->value);
        const auto inside = view.starts_in_reasoning && !resolved_options.output.structured;
        if (*thinking_budget == 0 && inside) {
            throw std::invalid_argument("zero thinking_token_budget requires a prompt with thinking disabled");
        }
        // JSON constrained from token one has no thought spans. Otherwise the sampler and
        // output reader follow exactly the same control ids, including any later opener.
        if (!resolved_options.output.structured) {
            resolved_options.output.reasoning_delimiters = std::array{*vocabulary.open, *vocabulary.close};
        }
        resolved_options.execution.constraint = std::make_shared<ThoughtBudget>(
            resolved_options.execution.constraint, *vocabulary.open, *vocabulary.close,
            resolved_options.output.structured ? 0U : *thinking_budget, inside);
    }
    // Reply-phase sampler (SamplingOverrides::reply_*), after the constraints: runtime::plan_reply_phase decides. An
    // output that is answer from its first token -- structured from it, or the answer after a closed thought -- is
    // drawn with the reply values throughout; one that is or may be inside a thought keeps the request's own values
    // until it ends (the runtime switches, reply_phase.h); a prompt the chat path did not render is never folded.
    if (ResolvedSamplingParameters& sampling = resolved_options.execution.sampling; sampling.reply) {
        const auto& view = family::PreparedPromptAccess::view(prompt.impl_->value);
        const ReplyPhaseVocabulary vocabulary = std::visit([&](const auto& target) {
            return target->loaded->frontend.reply_phase_vocabulary();
        }, impl_->active);
        const runtime::PromptTail tail = view.uses_chat_template ? runtime::PromptTail::Unknown
                                                                  : runtime::prompt_tail(view.token_ids, vocabulary);
        const bool starts_in_thought = view.starts_in_reasoning || tail == runtime::PromptTail::InThought;
        const bool answer_from_first_token = view.answer_continuation || resolved_options.output.structured;
        switch (runtime::plan_reply_phase(vocabulary, starts_in_thought, view.uses_chat_template,
                                          answer_from_first_token, tail == runtime::PromptTail::AfterClose)) {
        case runtime::ReplyPhasePlan::Fold:
            sampling.temperature = sampling.reply->temperature;
            sampling.top_k       = sampling.reply->top_k;
            sampling.top_p       = sampling.reply->top_p;
            sampling.min_p       = sampling.reply->min_p;
            sampling.reply.reset();
            break;
        case runtime::ReplyPhasePlan::ArmThinking:
        case runtime::ReplyPhasePlan::ArmOpening: {
            auto& phase        = resolved_options.execution.reply_phase;
            phase.armed        = true;
            phase.state        = starts_in_thought || !vocabulary.model_opens ? runtime::ReplyPhase::State::Thinking
                                                                              : runtime::ReplyPhase::State::Opening;
            phase.close        = *vocabulary.close;
            phase.open         = vocabulary.open.value_or(-1);
            phase.headers      = vocabulary.headers;
            phase.values       = *sampling.reply;
            break;
        }
        case runtime::ReplyPhasePlan::Ignore: {
            static std::once_flag warned;
            std::call_once(warned, [] {
                std::fprintf(stderr, "reply-phase sampler: this model's thought has no single close token, or it "
                                     "opens its thought itself without a single opening token; reply_* values are "
                                     "not used\n");
            });
            sampling.reply.reset();
            break;
        }
        }
    }
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_capacity_error(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;

            GenerationResult wait(OutputSink*, const CancellationView& cancellation) {
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate;

        immediate.result.prompt                  = prompt_summary;
        immediate.result.finish_reason           = FinishReason::OutputLimit;
        immediate.result.timings.prepare_seconds = prepare_seconds;
        immediate.result.timings.total_seconds   = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& executor) -> GenerationHandle {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                auto submission = executor->submit(std::move(prompt.impl_->value), prompt_summary,
                                                   prepare_seconds, std::move(resolved_options),
                                                   pending_deadline, std::move(lifetime));
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->executor);
}

std::shared_ptr<SubmissionReservation> Engine::reserve_submissions(
    std::uint32_t count, std::chrono::steady_clock::time_point deadline,
    const CancellationView& cancellation) {
    if (!impl_) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& executor) -> std::shared_ptr<SubmissionReservation> {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                auto held    = std::make_shared<EngineReservation>();
                held->engine = impl_; // before the wait, which can be long
                held->places = executor->reserve(count, deadline, [&] { return cancellation.requested(); });
                return held;
            }
        },
        impl_->executor);
}

std::vector<GenerationHandle> Engine::submit_batch(std::vector<PreparedPrompt> prompts,
    std::vector<RequestOptions> options, std::chrono::steady_clock::time_point deadline,
    std::shared_ptr<void> lifetime) {
    if (!impl_ || prompts.empty() || prompts.size() != options.size())
        throw std::invalid_argument("invalid generation batch");
    return std::visit([&](auto& executor) -> std::vector<GenerationHandle> {
        using T = std::remove_cvref_t<decltype(executor)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            throw std::logic_error("engine executor unavailable");
        } else {
            // The rows join the queue together when the group closes, without waiting for the
            // round in flight (they are this group's alone: nothing else waits on it).
            auto group = executor->open_group();
            std::vector<GenerationHandle> handles;
            handles.reserve(prompts.size());
            for (std::size_t i = 0; i < prompts.size(); ++i)
                handles.push_back(submit(std::move(prompts[i]), std::move(options[i]), deadline, lifetime));
            return handles;
        }
    }, impl_->executor);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    return submit(std::move(prompt), std::move(options)).wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

void Engine::sleep_begin() {
    auto& impl = *impl_;
    if (!impl.options.sleep_enable) {
        throw std::logic_error("the engine was built without sleep_enable");
    }
    std::visit(
        [&](auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                executor->begin_sleep();
            }
        },
        impl.executor);
}

void Engine::sleep(bool allow_active) {
    auto& impl = *impl_;
    if (!impl.options.sleep_enable) {
        throw std::logic_error("the engine was built without sleep_enable");
    }
    std::visit(
        [&](auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                executor->set_asleep(true);
                auto paused = executor->pause_execution();
                if (!allow_active && !impl.memory_asleep && executor->any_active_lane()) {
                    executor->set_asleep(false);
                    throw std::logic_error(
                        "sleep requires a drained engine; requests are still in flight");
                }
                // With submissions refused and no active lanes, the worker loop
                // is parked on its queue wait; holding the execution mutex makes
                // that certain before touching memory.
                const auto participating = devices();
                // A pipeline may have several groups in flight when preempted. Quiesce every
                // stage before unmapping any stage's memory; its pinned handoff stays intact.
                for (int device : participating) {
                    CUDA_CHECK(cudaSetDevice(device));
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                std::size_t released = 0;
                for (int device : participating) {
                    released += sleep_device(device, &impl.ops_context);
                }
                impl.memory_asleep = true;
                std::fprintf(stderr, "engine: asleep, released %.2f GiB of device memory\n",
                             static_cast<double>(released) / (1024.0 * 1024.0 * 1024.0));
            }
        },
        impl.executor);
}

void Engine::wake() {
    auto& impl = *impl_;
    std::visit(
        [&](auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                if (!executor->asleep()) {
                    executor->set_asleep(false); // reopen admission after an abandoned drain
                    return;
                }
                auto paused = executor->pause_execution();
                executor->set_asleep(true);
                std::size_t mapped = 0;
                for (int device : devices()) {
                    mapped += wake_device(device, &impl.ops_context);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                std::fprintf(stderr, "engine: awake, restored %.2f GiB of device memory\n",
                             static_cast<double>(mapped) / (1024.0 * 1024.0 * 1024.0));
                impl.memory_asleep = false;
                executor->set_asleep(false);
            }
        },
        impl.executor);
}

void Engine::prepare_sleep_backup() {
    if (impl_->options.sleep_enable) { sleep_prepare_backups(&impl_->ops_context); }
}

std::size_t Engine::sleepable_bytes(int device) const {
    return sleep_owned_bytes(&impl_->ops_context, device);
}

std::vector<int> Engine::devices() const {
    auto out = impl_->options.devices;
    if (out.empty()) { out.push_back(impl_->device.device); }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

ops::LoraStoreSet& Engine::lora_stores() { return impl_->ops_context.slot<ops::LoraStoreSet>(); }

int Engine::device() const { return impl_->device.device; }

void Engine::shrink_kv() {
    const ScopedDevice on_engine_device(impl_->device.device, /*restore_always=*/true);
    std::visit(
        [](auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (!std::is_same_v<Executor, std::monostate>) { executor->shrink_kv(); }
        },
        impl_->executor);
}

double Engine::with_execution_paused(const std::function<void()>& fn) {
    const ScopedDevice on_engine_device(impl_->device.device, /*restore_always=*/true);
    return std::visit(
        [&](auto& executor) -> double {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                auto paused        = executor->pause_execution_promptly();
                const auto started = std::chrono::steady_clock::now();
                for (int device : devices()) {
                    CUDA_CHECK(cudaSetDevice(device));
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                CUDA_CHECK(cudaSetDevice(impl_->device.device));
                fn();
                return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            }
        },
        impl_->executor);
}

bool Engine::is_sleeping() const {
    return std::visit(
        [](auto& executor) -> bool {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                return false;
            } else {
                return executor->asleep();
            }
        },
        impl_->executor);
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> MemorySummary {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->memory_summary();
            }
        },
        impl_->executor);
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.media_cache_summary();
        },
        impl_->active);
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> RuntimeStats {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->runtime_stats();
            }
        },
        impl_->executor);
}

bool Engine::healthy() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& executor) -> bool {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                return false;
            } else {
                return executor->worker_alive();
            }
        },
        impl_->executor);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (!std::is_same_v<Executor, std::monostate>) {
                executor->reset_memory_peaks();
            }
        },
        impl_->executor);
}

} // namespace sinfer
