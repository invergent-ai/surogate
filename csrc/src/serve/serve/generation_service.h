#pragma once

// Product-side adapter between HTTP protocol requests and the public SInfer
// engine. It owns one Engine and keeps protocol concerns (aliases, usage,
// streaming callbacks, and tool-call parsing) outside the target package.

#include "api/engine.h"
#include "serve/decisions_schema.h"
#include "serve/lora_slots.h"
#include "serve/model_scheduler.h"
#include "serve/request.h"
#include "serve/serve_options.h"
#include "serve/vllm_qwen3_parser.h"
#include "family/impl/frontend/inkling_parse.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::serve {

struct ParallelDecodingRequest;
struct ParallelQuery;
struct RequestLifetime;
struct RequestCapacity;
// Runs after reserving ingress capacity; wake and preparation share this control.
using PreparationGate = std::function<void(const PreparationControl&)>;

struct GenerationMetrics {
    double prepare_seconds = 0.0;
    double ttft_seconds    = 0.0;
    double queue_seconds   = 0.0; ///< submitted to admitted on a lane
    double vision_seconds  = 0.0;
    double prefill_seconds = 0.0;
    double decode_seconds  = 0.0;
    double total_seconds   = 0.0;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint32_t speculative_draft_window    = 0;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    std::vector<std::uint64_t> speculative_rounds_per_draft_window;
    std::uint32_t prefix_cache_hit_tokens     = 0;
    sinfer::PrefixReusePath prefix_reuse_path = sinfer::PrefixReusePath::FullReset;
};

struct GenerationOutcome {
    std::string parallel_decoding_details;
    std::string text;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    /// Chat Completions: empty content is written as null, as vLLM writes a parser's empty content.
    bool content_null_if_empty = false;
    int prompt_tokens                  = 0;
    int completion_tokens              = 0;
    int reasoning_tokens               = 0;
    std::string unstreamed_content;
    /// Populated only when the request asked for them. `token_logprobs` is either
    /// empty or exactly as long as `completion_token_ids`.
    std::vector<sinfer::TokenId> prompt_token_ids;
    std::vector<sinfer::TokenId> completion_token_ids;
    std::vector<TokenScore> prompt_scores;
    std::vector<TokenScore> completion_scores;
    std::map<TokenId, std::string> score_texts;
    std::vector<float> token_logprobs;
    /// {first completion token index, adapter version} runs (GenerationResult::lora_versions).
    std::vector<std::array<std::uint32_t, 2>> lora_versions;
    /// Rollout Routing Replay (return_routed_experts): rows for sequence positions
    /// [routed_start, routed_start + n) -- prompt then completion -- of routed_layers x routed_top_k
    /// expert ids. Positions before routed_start came from the prefix cache and are not covered;
    /// the last generated token (never fed back through the model) has no row.
    std::vector<std::int16_t> routed_experts;
    std::uint32_t routed_start  = 0;
    std::uint32_t routed_layers = 0;
    std::uint32_t routed_top_k  = 0;
    bool include_routed_experts = false;
    /// The text of each completion token, so a probability names the token it
    /// belongs to. Filled only alongside `token_logprobs`.
    std::vector<std::string> token_texts;
    sinfer::FinishReason finish_reason = sinfer::FinishReason::OutputLimit;
    /// Chat Completions' finish_reason when a parser decided it itself, as vLLM's serving layer does for Inkling-2
    /// ("tool_calls" only for a reply that stopped with calls and no named tool_choice); empty = derived from
    /// finish_reason and tool_calls.
    std::string finish_reason_wire;
    /// Report reasoning_tokens in the usage (vLLM's completion_tokens_details), as vLLM does under a reasoning parser.
    bool report_reasoning_tokens = false;
    /// The stream already carried every tool call (StreamSink::on_tool_call_delta): the end of the stream sends none.
    bool tool_calls_streamed = false;
    std::string stop_sequence;
    GenerationMetrics metrics;
};

/// What a decisions request comes back with: one answer object per question, in request
/// order, and the tokens the engine actually prefilled to produce them.
struct DecisionsOutcome {
    OrderedJson answers;
    /// The shared prefix once plus every question's suffix (every full prompt for an
    /// image request, which shares no GPU state), and with order averaging on every mirrored
    /// reading's suffix likewise. With thinking on, also every thinking prompt
    /// and every thinking readout (prompt, thought and close token), all prefilled whole.
    int input_tokens  = 0;
    /// One readout token per question; with thinking on, also every thought token and one more
    /// readout token for each question that thought.
    int output_tokens = 0;
    std::size_t shared_prefix_tokens = 0;
    double prepare_seconds = 0.0;
    /// Every attempt's prefill time; `input_tokens` counts one attempt's tokens.
    double prefill_seconds = 0.0;
    /// The thoughts' generation time (thinking on only), wave by wave.
    double decode_seconds  = 0.0;
    double total_seconds   = 0.0;
    /// How many times the request ran (--decision-attempts): 1 unless an attempt returned
    /// non-finite option logits and was run again.
    std::uint32_t attempts = 1;
    /// Thinking (decisions_thinking.h): how many questions thought, the thought tokens
    /// their answers were read after (the sum of their `thinking.tokens`), and how many rounds
    /// the thinking took (above 1 when a thinking readout was non-finite and was thought again;
    /// 0 when nothing thought).
    std::size_t thinking_questions  = 0;
    int reasoning_tokens            = 0;
    std::uint32_t thinking_attempts = 0;
};

/// Whether a request's usage reports the thought's own tokens (GenerationResult::thought_tokens) on every reply: a
/// Qwen4 chat whose prompt the server renders natively, served with a reasoning parser. Not a raw completion, a
/// token-id prompt (its output session does not know the prompt opened a thought) or parallel field decoding.
[[nodiscard]] inline bool reports_thought_tokens(const sinfer::PromptCapabilities& capabilities,
                                                 const GenerationRequest& request, ReasoningFormat reasoning_format) {
    return capabilities.qwen4_native_chat && reasoning_format != ReasoningFormat::None &&
           !request.raw_prompt.has_value() && request.prompt_token_ids.empty() && !request.parallel_decoding;
}

/// The reasoning tokens a reply the output session split reports (Inkling-2's are counted by its own parser). A request
/// that reports_thought_tokens (`thought_count`) reports the thought's own tokens on every reply; any other reports
/// them under a thinking_token_budget only, counted as the budget counts them (closing markers included). The
/// Responses API writes `tokens` either way.
struct ReasoningUsage {
    int tokens  = 0;
    bool report = false;
};
[[nodiscard]] inline ReasoningUsage reasoning_usage(const sinfer::GenerationResult& result, bool has_reasoning_budget,
                                                    bool thought_count) {
    if (thought_count) { return {.tokens = static_cast<int>(result.thought_tokens), .report = true}; }
    return {.tokens = static_cast<int>(result.reasoning_tokens), .report = has_reasoning_budget};
}

/// The usage the Chat Completions, Completions and Anthropic Messages endpoints report.
[[nodiscard]] inline CompletionUsage completion_usage(const GenerationOutcome& outcome) {
    CompletionUsage usage = completion_usage(outcome.prompt_tokens, outcome.completion_tokens,
                                             outcome.metrics.prefix_cache_hit_tokens);
    if (outcome.report_reasoning_tokens) { usage.reasoning_tokens = outcome.reasoning_tokens; }
    return usage;
}

struct StreamSink {
    /// The prompt has been prefilled and `reused_prompt_tokens` of it came from the prefix
    /// cache. Called at most once, before the first content (see sinfer::OutputSink).
    std::function<void(std::uint32_t reused_prompt_tokens)> on_prompt_ready;
    std::function<void(const GenerationOutcome&)> on_scores;
    std::function<void(const std::string& delta_text)> on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    /// Tool calls as they are read (Inkling-2 streaming only; other models send their calls whole at the end). Set,
    /// the calls of an Inkling-2 reply go out here and GenerationOutcome::tool_calls_streamed says so.
    std::function<void(const std::vector<ToolCallDelta>& deltas)> on_tool_call_delta;
    std::function<bool()> is_cancelled;
};

void finalize_output_text(GenerationOutcome& outcome, ReasoningFormat format,
                          std::optional<std::size_t> streamed_content_bytes = std::nullopt);

// Translate Engine request failures into the shared protocol-neutral HTTP error contract.
ApiError request_error_to_api_error(const sinfer::RequestError& exception);

/// What answering after a thought the guard ended takes (--thinking-loop-guard, --thinking-answer-reserve;
/// StopPolicy::thinking_guard): the prompt as it was submitted, the request's options with the guard off, and its
/// adapter's lease, so the answer runs on the same adapter. `guard` is what the request was armed with.
struct ThinkingGuardContinuation {
    sinfer::PreparedPrompt prompt;
    sinfer::RequestOptions options;
    std::shared_ptr<void> adapter;
    sinfer::ThinkingGuard guard;
};

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its ingress/response lifetime reservation until the HTTP response is released and
// is consumed exactly once by run().
struct PreparedRequest {
    std::shared_ptr<ParallelDecodingRequest> parallel_decoding;
    sinfer::GenerationHandle generation;
    sinfer::ResolvedSamplingParameters sampling;
    double prepare_seconds     = 0.0;
    double acquisition_seconds = 0.0;
    PromptPreparationStats preparation;
    int prompt_tokens                      = 0;
    /// The output tokens this request may generate, as vLLM's sampling_params.max_tokens: the client's max_tokens,
    /// or the server default / the rest of the context without one (serve/vllm_max_tokens.h). The Responses API
    /// echoes it as max_output_tokens.
    int output_budget                      = 0;
    bool include_usage                     = false;
    bool tool_capable                      = false;
    bool constrained_tools                 = false;
    ToolChoice tool_choice;
    bool parallel_tool_calls               = true;
    std::vector<ToolDefinition> tools;
    std::size_t tool_name_max_length       = 64;
    bool enable_thinking                   = true;
    bool preserve_thinking                 = false;
    /// --thinking-retention: the assistant turns the prompt carries restored reasoning for, and the restored turns
    /// taken back again, oldest first, so the prompt leaves the request's output budget free.
    std::size_t thinking_restored          = 0;
    std::size_t thinking_dropped           = 0;
    /// What the client asked to be given back, and the prompt ids to give it.
    /// Snapshotted before the prompt is submitted, because submitting consumes it.
    int top_logprobs = 0;
    int prompt_logprobs = -1;
    bool want_logprobs    = false;
    bool return_token_ids = false;
    bool return_routed_experts = false;
    std::vector<sinfer::TokenId> prompt_token_ids;
    bool has_reasoning_budget = false;
    /// reports_thought_tokens: usage reports the thought's own tokens on every reply (reasoning_usage).
    bool report_thought_tokens = false;
    /// Set when the thinking guard is armed for this request (GenerationService::prepare says when).
    std::shared_ptr<ThinkingGuardContinuation> thinking_guard;
    /// Inkling-2: the request as vLLM's request model holds it (PromptCapabilities::inkling2_chat), for reading the
    /// reply back with vLLM's Inkling parser.
    std::shared_ptr<const sinfer::family::frontend_internal::inkling::ChatRequest> inkling_request;
    /// Inkling-2 streaming: the request's stop strings (the stream holds back what may be cut by one).
    std::vector<std::string> inkling_stop_strings;
    std::shared_ptr<RequestLifetime> lifetime;
};

class GenerationService : public ScheduledModel {
public:
    explicit GenerationService(ServeOptions options, LoadProgress load_progress = {});

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }
    /// The model renders its prompt from the chat-completions body itself (Inkling-2): the HTTP layer hands the body
    /// over whole and leaves its conversation fields unparsed (RequestLimits::raw_chat).
    [[nodiscard]] bool renders_raw_chat() const noexcept { return prompt_capabilities_.inkling2_chat; }
    /// The model renders its prompt natively from the chat-completions body (Qwen4): the HTTP layer hands the body over
    /// and parses the conversation fields leniently, for the reply side (RequestLimits::native_chat).
    [[nodiscard]] bool renders_native_chat() const noexcept { return prompt_capabilities_.qwen4_native_chat; }
    /// The bank slot for an adapter name, or -1 for the base model.
    [[nodiscard]] std::int32_t lora_slot(const std::string& name) const {
        return lora_slots_.find(name);
    }
    /// The resident adapter names, for /v1/models and model routing.
    [[nodiscard]] std::vector<std::string> lora_adapter_names() const {
        return lora_slots_.names();
    }
    /// What a request's prompt tokenises to, without generating anything. Ids the
    /// client supplied are returned as given -- they are already the answer.
    [[nodiscard]] std::vector<sinfer::TokenId> tokenize(const GenerationRequest& request,
        std::function<bool()> is_cancelled = {}, const PreparationGate& before_prepare = {});
    /// The text of each token id, for a tokenize response that asks for it.
    [[nodiscard]] std::vector<std::string> token_texts(const std::vector<sinfer::TokenId>& ids);
    /// The context this engine was configured for, which a stitching client needs
    /// to know before it decides a prompt is too long.
    [[nodiscard]] std::uint32_t max_context() const;

    /// Whether any stage of this engine has adapter bindings.
    [[nodiscard]] bool any_lora_bindings() const;
    /// Scrub a drained adapter slot on every store.
    void clear_lora_slot_everywhere(std::int32_t slot);

    /// How a load treats an adapter name that is already loaded.
    struct LoraLoadOptions {
        /// In place: the new bytes are staged on the host while the engine serves, then copied in
        /// at a round boundary; requests running on the adapter continue on the new one and new
        /// requests are never held (PipelineRL-style). Drained: admitted requests on the adapter
        /// finish first and new ones wait. Unset follows --lora-swap.
        std::optional<bool> in_place;
        /// The version the adapter's tokens report from now on (choice.lora_versions); unset is
        /// the previous version plus one.
        std::optional<std::uint32_t> version;
    };
    /// Load or replace a PEFT adapter (see LoraLoadOptions). Invalid payloads preserve the old
    /// adapter; RequestError reports a timeout before any bytes are changed. Returns a one-line
    /// account of what happened (the version, and for a swap how long the engine paused).
    std::string load_lora_adapter(const std::string& name, const std::string& path,
                                  const LoraLoadOptions& load = {});
    /// Drain admitted requests before removing the adapter and recycling its slot.
    void unload_lora_adapter(const std::string& name);

    [[nodiscard]] sinfer::LoadSummary load_summary() const { return engine_->load_summary(); }

    [[nodiscard]] sinfer::MemorySummary memory_summary() const { return engine_->memory_summary(); }

    [[nodiscard]] sinfer::RuntimeStats runtime_stats() const { return engine_->runtime_stats(); }

    /// False once the engine's worker has died (see `sinfer::Engine::healthy`).
    [[nodiscard]] bool healthy() const { return engine_->healthy(); }

    [[nodiscard]] sinfer::MediaCacheSummary media_cache_summary() const {
        return engine_->media_cache_summary();
    }

    [[nodiscard]] sinfer::ModelSamplingDefaults sampling_defaults() const {
        return engine_->sampling_defaults();
    }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
        std::function<bool()> is_cancelled = {}, const PreparationGate& before_prepare = {}) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
        std::function<bool()> is_cancelled = {}, const PreparationGate& before_prepare = {}) const;

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {});

    /// Answer a decisions request: render every question through the chat template with
    /// thinking off, verify each option label is one continuation token in context, prefill
    /// the shared prefix once and read each question's label logits at its first generated
    /// position, then answer from softmax(logits / T) with T the server's
    /// `--decision-temperature` (`resolve_decision_answers`). Throws ApiException for a
    /// refusal (400) or an engine failure.
    /// A request whose option logits come out non-finite is run again from scratch, up to
    /// `--decision-attempts` times in all; `on_retry` is given the number of the attempt about
    /// to start and why, before each run after the first. Non-finite logits are the only reason
    /// to run again: any other failure ends the request at once, as it always has.
    /// With thinking on (decisions_thinking.h) the one-pass answers above come first,
    /// unchanged; each question below the gate then thinks greedily within the budget
    /// and is read again after the thought's close token. The thinking questions of a request
    /// run together, in waves like the readouts. A thinking readout that is non-finite is
    /// thought again, the failed questions only, up to `--decision-attempts` rounds in all;
    /// `on_thinking_retry` is told why before each such round.
    /// With order averaging on (decisions_schema.h) every choice and noul question is also read
    /// with its options reversed, as one more row of the same readout on the same shared prefix,
    /// and answered from the mean of its two readings' distributions. The request parser refuses
    /// order averaging together with thinking.
    /// A decisions request whose `model` names a decision adapter (System 1.5; decisions_system15.h): every question's
    /// prompt in the adapter's protocol, answered by its heads, one question per paused round boundary. `mode` /
    /// `max_loops` (request extensions) choose the halting threshold and the pass bound.
    [[nodiscard]] DecisionsOutcome decide_system15(const DecisionsRequest& request, const std::string& mode,
                                                   int max_loops, std::function<bool()> is_cancelled = {});

    [[nodiscard]] DecisionsOutcome decide(const DecisionsRequest& request,
        std::function<bool()> is_cancelled = {}, const PreparationGate& before_prepare = {},
        const std::function<void(std::uint32_t attempt, const std::string& reason)>& on_retry = {},
        const std::function<void(const std::string& reason)>& on_thinking_retry = {});

    void warmup();

    /// Sleep level 1 (vLLM parity): refuse new work, wait for in-flight
    /// requests to finish, then release the model's VRAM with its state parked
    /// in host RAM. `wake_up` restores it; requests then run against
    /// byte-identical state. Both are idempotent.
    void sleep(bool preempt = false) override;
    void wake_up() override;
    [[nodiscard]] bool is_sleeping() const override { return engine_->is_sleeping(); }
    /// Return idle KV (prefix cache) so `resident_bytes` shrinks without sleeping.
    void shrink_kv() override { engine_->shrink_kv(); }
    /// Requests currently inside this service (admission-counted).
    [[nodiscard]] std::size_t active_requests() const override;
    [[nodiscard]] std::size_t resumable_requests() const override;
    void prepare_sleep_backup() override {
        std::lock_guard lock(adapter_memory_mutex_);
        engine_->prepare_sleep_backup();
    }
    /// Drain and release serving allocations while the trainer retains the base.
    void begin_shared_training();
    /// Publish a complete adapter from GPU tensors, then reopen generation.
    void publish_shared_adapter(const std::string& name, const std::vector<DeviceAdapterModule>& modules);
    /// This model's VRAM footprint while awake (sleepable regions).
    [[nodiscard]] std::size_t resident_bytes(int device = -1) const override {
        return engine_->sleepable_bytes(device);
    }
    [[nodiscard]] std::vector<int> devices() const override { return engine_->devices(); }

private:
    /// The request is read with vLLM's qwen3_coder parser (serve/vllm_qwen3_parser.h): it has tools, and the tool
    /// grammar did not write its calls.
    [[nodiscard]] bool vllm_qwen3_applies(const PreparedRequest& prepared) const;
    [[nodiscard]] vllm_qwen3::Result vllm_qwen3_parse(const PreparedRequest& prepared,
                                                      const sinfer::GenerationResult& result) const;
    /// What the served model's parser reads beyond vLLM 0.31's in its parameter values (Qwen4: null literals).
    [[nodiscard]] vllm_args::ArgumentReading qwen3_argument_reading() const;
    /// --system-prompt-append's text, empty when it is off (to_prompt_input's last argument).
    [[nodiscard]] std::string_view system_prompt_append() const noexcept {
        return options_.system_prompt_append ? std::string_view(*options_.system_prompt_append) : std::string_view{};
    }
    /// Render a chat request's prompt. With reasoning restored into it (--thinking-retention) the prompt must leave
    /// the request's output budget free: restored turns are taken back, oldest first, until it does, and with every
    /// one taken back it is the request as sent. `preserve_as_sent` is the request's own preserve_thinking, which
    /// `input` overrides while a restored completed turn needs it (completed_reasoning_needs_preserve).
    [[nodiscard]] sinfer::PreparedPrompt render_with_retention(sinfer::PromptInput input,
                                                               const GenerationRequest& request,
                                                               bool preserve_as_sent,
                                                               const PreparationControl& control,
                                                               PreparedRequest& prepared) const;
    /// Whether this template renders a completed turn's reasoning only under preserve_thinking: true for Qwen3.6's
    /// templates, false for one that always renders it (Surogate3.7's) or never can. Asked of the template once, by
    /// counting a probe conversation's tokens with and without reasoning.
    [[nodiscard]] bool completed_reasoning_needs_preserve() const;
    GenerationOutcome run_parallel(PreparedRequest& prepared, const StreamSink* sink,
                                    const std::function<bool()>& is_cancelled);
    /// A thought the guard ended (FinishReason::ThinkingGuard): close it with thinking_guard_close_ and generate the
    /// answer in what is left of the output budget, on the same stream; `result` becomes the whole reply. With no
    /// room left, or with the answer refused a queue place, the reply ends as the output limit would have ended it.
    void answer_after_thinking_guard(PreparedRequest& prepared, sinfer::GenerationResult& result,
                                     sinfer::OutputSink* sink, const sinfer::CancellationView& cancellation);

    /// One candidate-logit row per query, read at the first generated position.
    struct CandidateReadout {
        std::vector<std::vector<float>> logits;
        /// Tokens prefilled beyond what each query's parent (or the shared prefix) already
        /// covered: what the request is charged for on top of the prefix.
        int suffix_tokens      = 0;
        double prefill_seconds = 0.0;
    };
    /// Runs queries in waves of at most `max_concurrency` rows on the engine's normal
    /// scheduler. A query with a parent extends that parent's saved GPU state; a root query
    /// uses whatever `options.execution.gpu_prefix` names, or none. `make_prompt` builds the
    /// prompt for a query index; `options` is copied per row and given its candidates.
    /// Parallel constrained decoding and the decisions endpoint share this loop.
    /// How many candidate readouts read_candidates submits at once (a wave).
    [[nodiscard]] std::size_t candidate_wave_width() const;
    [[nodiscard]] CandidateReadout read_candidates(const std::vector<ParallelQuery>& queries,
        const std::function<sinfer::PreparedPrompt(std::size_t)>& make_prompt,
        const sinfer::RequestOptions& options, const std::shared_ptr<void>& adapter,
        std::chrono::steady_clock::time_point deadline, const sinfer::CancellationView& cancellation,
        const std::function<void()>& check, const char* cancelled_message);
    /// The tokenizer's single-token option codes, computed once on first use.
    [[nodiscard]] const std::vector<std::string>& decision_codes();
    [[nodiscard]] std::shared_ptr<RequestLifetime> acquire_request_lifetime() const;
    [[nodiscard]] std::shared_ptr<RequestLifetime> begin_request(
        const std::function<bool()>& is_cancelled, const PreparationGate& before_prepare) const;

    ServeOptions options_;
    LoraSlots lora_slots_;
    // Sleep/unmap and host uploads cannot access the adapter banks concurrently.
    mutable std::mutex adapter_memory_mutex_;
    std::unique_ptr<sinfer::Engine> engine_;
    sinfer::PromptCapabilities prompt_capabilities_;
    /// --tool-call-parser qwen3_coder (serve/vllm_qwen3_parser.h): the tokenizer facts the parser needs.
    std::optional<vllm_qwen3::Vocabulary> qwen3_vocabulary_;
    /// Inkling-2 (PromptCapabilities::inkling2_chat): the framing tokens and the special tokens vLLM's Inkling parser
    /// drops, for reading every reply back (family/impl/frontend/inkling_parse.h).
    std::optional<sinfer::family::frontend_internal::inkling::ParserVocabulary> inkling_vocabulary_;
    /// --thinking-loop-guard / --thinking-answer-reserve: the tokens that close a thought the guard ended -- a line
    /// saying the answer follows (thinking_guard_note_, which the stream shows as reasoning), the model's reasoning
    /// close marker and the answer separator -- and how many of them are still thought (all but the separator).
    /// Empty when the guard is off or the model has no single close token, which leaves the guard unarmed.
    std::vector<sinfer::TokenId> thinking_guard_close_;
    std::size_t thinking_guard_close_thought_ = 0;
    std::string thinking_guard_note_;
    std::shared_ptr<RequestCapacity> request_capacity_;
    bool shared_training_ = false; // guarded by request_capacity_->mutex
    std::mutex decision_codes_mutex_;
    std::optional<std::vector<std::string>> decision_codes_;
    mutable std::once_flag completed_reasoning_probe_;
    mutable bool completed_reasoning_needs_preserve_ = false;
};

} // namespace sinfer::serve
