#include "core/device.h"
#include "serve/decisions_system15.h"
#include <api/targets/inkling2/decision.h>
#include "serve/generation_service.h"
#include "api/ops/sparse_moe.h"
#include "serve/vllm_max_tokens.h"
#include "serve/vllm_qwen3_parser.h"
#include "family/impl/frontend/inkling_parse.h"
#include <set>

#include "product/media_acquire/acquire.h"
#include "serve/console_log.h"
#include "api/ops/lora_store.h"
#include "family/impl/frontend/digest.h"
#include "serve/lora_registry.h"
#include "serve/output_parsers.h"
#include "serve/tool_call_parser.h"
#include "serve/tool_constraints.h"
#include "serve/translate.h"
#include "serve/thinking_retention.h"
#include "serve/thinking_guard_close.h"
#include "serve/system_prompt_append.h"
#include "serve/parallel_decoding.h"
#include "serve/decisions_schema.h"
#include "serve/decisions_thinking.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <cstddef>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace sinfer::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    std::size_t awaiting_wake = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
        if (awaiting_wake) { --capacity->awaiting_wake; }
    }

    void finish_wake() {
        std::lock_guard lock(capacity->mutex);
        --capacity->awaiting_wake;
        awaiting_wake = false;
    }

    bool awaiting_wake = true;
    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

ApiError request_error_to_api_error(const sinfer::RequestError& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case sinfer::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case sinfer::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case sinfer::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case sinfer::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case sinfer::RequestErrorKind::Cancelled:
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case sinfer::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    }
    return error;
}

namespace {

/// The content identity of an adapter for KV tier keys (api/kv_tier.h): SHA-256 over every
/// module's geometry and tensors, so the same weights in any slot get the same keys and a slot
/// reloaded with other weights does not.
std::array<std::uint8_t, 16> adapter_kv_identity(const std::vector<sinfer::EngineOptions::LoraModulePayload>& payloads) {
    std::vector<std::uint8_t> summary;
    const auto add = [&](const void* data, std::size_t bytes) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        summary.insert(summary.end(), p, p + bytes);
    };
    const auto add_digest = [&](const void* data, std::size_t bytes) {
        const auto digest = sinfer::family::frontend_internal::sha256(
            std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(data), bytes));
        summary.insert(summary.end(), digest.begin(), digest.end());
    };
    for (const auto& payload : payloads) {
        add(&payload.layer, sizeof(payload.layer));
        add(payload.module.data(), payload.module.size());
        add(&payload.rank, sizeof(payload.rank));
        add(&payload.in_dim, sizeof(payload.in_dim));
        add(&payload.out_dim, sizeof(payload.out_dim));
        add(&payload.scale, sizeof(payload.scale));
        add_digest(payload.a.data(), payload.a.size() * sizeof(std::uint16_t));
        add_digest(payload.b.data(), payload.b.size() * sizeof(std::uint16_t));
        add_digest(payload.base_weight.data(), payload.base_weight.size() * sizeof(std::uint16_t));
        add_digest(payload.magnitude.data(), payload.magnitude.size() * sizeof(float));
        add_digest(payload.bias.data(), payload.bias.size() * sizeof(float));
        add_digest(payload.lora_bias.data(), payload.lora_bias.size() * sizeof(float));
    }
    const auto digest = sinfer::family::frontend_internal::sha256(std::span<const std::uint8_t>(summary));
    std::array<std::uint8_t, 16> out{};
    std::copy_n(digest.begin(), out.size(), out.begin());
    return out;
}

using Clock = std::chrono::steady_clock;

// How long an adapter update (load or unload) may wait for the adapter to stop
// being read. A request claims its adapter when it is ADMITTED rather than when
// it starts generating, so this bounds draining the whole admitted backlog, not
// one generation. `pending_timeout_ms` bounds something else entirely -- how long
// one request may wait for a lane -- and the two were the same number until
// sizing the pending hold to a training run pushed this past the admin client's
// own timeout, turning a normal drain into an opaque client-side disconnect.
// Zero keeps the old inheriting behaviour for anyone who has not set the flag.
Clock::time_point adapter_update_deadline(const ServeOptions& options) {
    const std::uint32_t timeout_ms = options.adapter_update_timeout_ms != 0
                                         ? options.adapter_update_timeout_ms
                                         : options.pending_timeout_ms;
    return Clock::now() + std::chrono::milliseconds(timeout_ms);
}

void validate_token_media(const GenerationRequest& request) {
    if (!request.prompt_token_ids.empty() && request.media_item_count() != 0) {
        throw ApiException(ApiError{
            .status = 400,
            .message = "tokens cannot be combined with images or video; send messages without tokens for vision input",
            .param = "tokens"});
    }
}

// Rollout Routing Replay: the engine records routing only when it was started with
// --capture-routing (which sets SUROGATE_SERVE_CAPTURE_ROUTING before the programs are built),
// and the rows come back with the finished request, not chunk by chunk.
void validate_routing_request(const GenerationRequest& request) {
    if (!request.return_routed_experts) { return; }
    const char* capture = std::getenv("SUROGATE_SERVE_CAPTURE_ROUTING");
    if (capture == nullptr || std::string_view(capture) != "1") {
        throw ApiException(ApiError{
            .status = 400,
            .message = "return_routed_experts needs a server started with --capture-routing",
            .param = "return_routed_experts"});
    }
    if (request.stream) {
        throw ApiException(ApiError{
            .status = 400,
            .message = "return_routed_experts is returned with the finished response; send stream: false",
            .param = "return_routed_experts"});
    }
}

// Inkling-2 images: the per-prompt count the serving layer checks before fetching any image (vLLM's default for
// --limit-mm-per-prompt). The frontend enforces its configured limit (FrontendOptions::image_limit_per_prompt) with
// vLLM's words; this bound only keeps an over-limit request from being fetched first.
constexpr std::uint64_t kInklingServiceImageLimit = 999;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const sinfer::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case sinfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case sinfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case sinfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case sinfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case sinfer::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception,
                                      const char* code = "invalid_media") {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during request preparation";
    throw ApiException(std::move(error));
}

sinfer::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    if (remaining_bytes == 0) {
        throw_media_error(sinfer::product::media_acquire::Error(
            sinfer::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    sinfer::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = sinfer::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const sinfer::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }

    remaining_bytes -= source_bytes.size();
    sinfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? sinfer::MediaKind::Image : sinfer::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case sinfer::product::media_acquire::SourceKind::Path:
    case sinfer::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case sinfer::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case sinfer::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes = std::move(source_bytes);
    return media;
}

[[noreturn]] void throw_request_error(const sinfer::RequestError& exception) {
    throw ApiException(request_error_to_api_error(exception));
}

[[noreturn]] void refuse(std::string message, std::string param, const char* code) {
    throw ApiException(ApiError{.status = 400, .message = std::move(message),
                                .param = std::move(param), .code = code});
}

/// Answer with a classified decisions fault, keeping an engine-internal detail out of the
/// response body and in the server log instead.
[[noreturn]] void throw_decisions_fault(DecisionsFault fault) {
    if (!fault.internal_detail.empty()) {
        write_console_log(ConsoleLogLevel::Error,
                          "decisions request failed inside the engine: " + fault.internal_detail);
    }
    throw ApiException(std::move(fault.error));
}

/// Run one interaction with the engine with the fault boundary drawn around it.
///
/// Everything inside is the engine's own thread, planner and scheduler working on the engine's
/// state. `ApiException` is this endpoint's own refusal (a cancellation, a queue timeout) and
/// `RequestError` is the engine's client-facing vocabulary, already mapped by
/// `request_error_to_api_error`; both pass through untouched. Anything else that comes out --
/// an `std::invalid_argument` from a scheduler invariant handed over by `fail_all`, a prefix
/// image that is no longer in this engine, a `std::logic_error` from a round -- is the
/// engine's fault and is reported as such rather than as a 400 against the caller. An
/// `InvalidRequest` raised by the planner is still the caller's and keeps its 400;
/// `classify_decisions_fault` is what decides.
template <class Fn>
decltype(auto) in_engine(Fn&& fn) {
    try {
        return fn();
    } catch (const ApiException&) {
        throw;
    } catch (const sinfer::RequestError&) {
        throw;
    } catch (const std::exception& cause) {
        throw_decisions_fault(classify_decisions_fault(cause, DecisionsFaultStage::Engine));
    }
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(sinfer::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

void populate_score_texts(Engine& engine, GenerationOutcome& outcome) {
    std::vector<TokenId> ids;
    for (const auto* scores : {&outcome.prompt_scores, &outcome.completion_scores}) {
        for (const auto& score : *scores) {
            if (score.selected.token_id >= 0) ids.push_back(score.selected.token_id);
            for (const auto& candidate : score.top) ids.push_back(candidate.token_id);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (!ids.empty()) {
        auto texts = engine.token_texts(ids);
        for (std::size_t i = 0; i < ids.size(); ++i) outcome.score_texts.emplace(ids[i], std::move(texts[i]));
    }
    for (const auto& score : outcome.completion_scores) {
        outcome.token_logprobs.push_back(score.selected.logprob);
        outcome.token_texts.push_back(outcome.score_texts.at(score.selected.token_id));
    }
}

class ServiceOutputSink final : public sinfer::OutputSink {
public:
    ServiceOutputSink(Engine& engine, const StreamSink& sink, bool filter_tool_calls, bool json_tools, bool muse_tools,
                      bool gemma_tools, bool qwen3_coder = false, bool mistral_tools = false)
        : engine_(&engine), sink_(&sink), filter_tool_calls_(filter_tool_calls), muse_tools_(muse_tools),
          tool_filter_(json_tools, muse_tools, gemma_tools, qwen3_coder, mistral_tools) {}

    void publish(sinfer::OutputDelta delta) override {
        if (inkling_) {
            // Inkling-2 reads its reply from the ids (OutputOptions::report_token_ids), as vLLM's parser does; the
            // engine's own channel text is not the reading and is not sent.
            if (!delta.token_ids.empty()) { send_inkling(inkling_->feed(engine_->token_texts(delta.token_ids))); }
            return;
        }
        if (delta.text.empty()) { return; }
        if (delta.channel == sinfer::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
        } else {
            std::string visible = (filter_tool_calls_ && (!muse_tools_ || delta.channel == OutputChannel::Tool))
                ? tool_filter_.feed(delta.text) : std::move(delta.text);
            publish_content(visible);
        }
    }

    void prompt_ready(std::uint32_t reused_prompt_tokens) override {
        if (sink_->on_prompt_ready) { sink_->on_prompt_ready(reused_prompt_tokens); }
    }

    void publish_scores(TokenScoreDelta delta) override {
        if (!sink_->on_scores) return;
        GenerationOutcome outcome;
        outcome.prompt_scores = std::move(delta.prompt);
        outcome.completion_scores = std::move(delta.completion);
        populate_score_texts(*engine_, outcome);
        sink_->on_scores(outcome);
    }

    std::size_t finish(bool is_tool_call_response) {
        if (filter_tool_calls_) { publish_content(tool_filter_.finish(is_tool_call_response || muse_tools_)); }
        return content_bytes_;
    }

    /// The content published so far.
    [[nodiscard]] const std::string& streamed_content() const noexcept { return streamed_; }

    /// Inkling-2: the reply streams as it is read (inkling::StreamParser over the generated ids): reasoning, content
    /// and tool calls go out as soon as the final reading of the whole reply can no longer change them, so the stream
    /// adds up to exactly the non-streamed message. finish_inkling() sends the rest of that reading and gives the
    /// calls the ids they were streamed with.
    void stream_inkling(const sinfer::family::frontend_internal::inkling::ChatRequest& request,
                        const sinfer::family::frontend_internal::inkling::ParserVocabulary& vocabulary,
                        std::vector<std::string> stop_strings) {
        inkling_ = std::make_unique<sinfer::family::frontend_internal::inkling::StreamParser>(request, vocabulary,
                                                                                            std::move(stop_strings));
    }
    /// Returns whether the calls went out through the stream (StreamSink::on_tool_call_delta).
    bool finish_inkling(const sinfer::family::frontend_internal::inkling::ParsedOutput& final,
                        std::vector<ToolCall>& calls) {
        if (!inkling_) { return false; }
        bool consistent = true;
        send_inkling(inkling_->finish(final, &consistent));
        if (!consistent) {
            write_console_log(ConsoleLogLevel::Error,
                              "inkling stream: a streamed piece is not part of the final reading of the reply");
        }
        for (std::size_t i = 0; i < calls.size(); ++i) {
            if (i < inkling_call_ids_.size() && !inkling_call_ids_[i].empty()) { calls[i].id = inkling_call_ids_[i]; }
        }
        return static_cast<bool>(sink_->on_tool_call_delta);
    }

    /// Ends the stream with `tail` as the rest of the content, instead of what the filter held back.
    std::size_t finish_with(const std::string& tail) {
        if (filter_tool_calls_) { tool_filter_.discard(); }
        publish_content(tail);
        return content_bytes_;
    }

private:
    void publish_content(const std::string& text) {
        if (text.empty() || !sink_->on_content) { return; }
        sink_->on_content(text);
        content_bytes_ += text.size();
        streamed_ += text;
    }

    void send_inkling(const sinfer::family::frontend_internal::inkling::StreamDelta& delta) {
        if (!delta.reasoning.empty() && sink_->on_reasoning) { sink_->on_reasoning(delta.reasoning); }
        publish_content(delta.content);
        if (delta.tool_calls.empty() || !sink_->on_tool_call_delta) { return; }
        std::vector<ToolCallDelta> calls;
        calls.reserve(delta.tool_calls.size());
        for (const auto& piece : delta.tool_calls) {
            ToolCallDelta call{.index = piece.index, .opens = piece.opens, .arguments = piece.arguments};
            if (piece.opens) {
                const auto at = static_cast<std::size_t>(piece.index);
                if (inkling_call_ids_.size() <= at) { inkling_call_ids_.resize(at + 1); }
                inkling_call_ids_[at] = new_tool_call_id();
                call.id   = inkling_call_ids_[at];
                call.name = piece.name;
            }
            calls.push_back(std::move(call));
        }
        sink_->on_tool_call_delta(calls);
    }

    Engine* engine_ = nullptr;
    const StreamSink* sink_ = nullptr;
    bool filter_tool_calls_ = false;
    std::unique_ptr<sinfer::family::frontend_internal::inkling::StreamParser> inkling_;
    std::vector<std::string> inkling_call_ids_;
    bool muse_tools_ = false;
    ToolCallStreamFilter tool_filter_;
    std::size_t content_bytes_ = 0;
    std::string streamed_;
};

/// The answer after a thought the guard ended goes on the request's own stream, whose prompt was reported ready
/// already (a stream hears that once).
class ContinuationOutputSink final : public sinfer::OutputSink {
public:
    explicit ContinuationOutputSink(sinfer::OutputSink& stream) : stream_(&stream) {}
    void publish(sinfer::OutputDelta delta) override { stream_->publish(std::move(delta)); }
    void publish_scores(TokenScoreDelta delta) override { stream_->publish_scores(std::move(delta)); }

private:
    sinfer::OutputSink* stream_ = nullptr;
};

} // namespace

void finalize_output_text(GenerationOutcome& outcome, ReasoningFormat format,
                          std::optional<std::size_t> streamed_content_bytes) {
    // The sink counts content bytes before reasoning is folded into the response.
    outcome.unstreamed_content.clear();
    if (streamed_content_bytes) {
        if (*streamed_content_bytes > outcome.text.size()) {
            throw std::logic_error("streamed content exceeds terminal content");
        }
        outcome.unstreamed_content = outcome.text.substr(*streamed_content_bytes);
    }
    auto split = split_reasoning(format, std::move(outcome.reasoning), std::move(outcome.text));
    outcome.reasoning = std::move(split.reasoning);
    outcome.text = std::move(split.content);
}

GenerationService::GenerationService(ServeOptions options, LoadProgress load_progress)
    : options_(std::move(options)), lora_slots_(options_.max_loras) {
    // The CLI refuses a bad calibration temperature, but options can be built in code too; a
    // bad one must stop the service here, before any weights load, rather than turn every
    // decisions request into a 500.
    if (!valid_decision_temperature(options_.decision_temperature)) {
        throw std::invalid_argument("decision temperature must be finite and greater than zero");
    }
    sinfer::EngineOptions engine_options;
    engine_options.artifact_path            = options_.artifact_path;
    for (const auto& a : options_.decision_adapters) { engine_options.decision_adapters.emplace_back(a.name, a.path); }
    engine_options.borrowed_weights         = options_.borrowed_weights;
    engine_options.device                   = options_.device;
    engine_options.devices                  = options_.devices;
    engine_options.max_context              = options_.max_context;
    engine_options.rope_scaling             = options_.rope_scaling;
    engine_options.kv_capacity              = options_.kv_capacity;
    engine_options.host_moe_layers          = options_.host_moe_layers;
    engine_options.gpu_layers               = options_.gpu_layers;
    engine_options.offload_vision = options_.offload_vision;
    engine_options.offload_embeddings = options_.offload_embeddings;
    engine_options.offload_output_head = options_.offload_output_head;
    engine_options.expert_slots             = options_.expert_slots;
    engine_options.host_expert_bank         = options_.host_expert_bank;
    engine_options.cpu_moe_share            = options_.cpu_moe_share;
    engine_options.cpu_moe_min_tokens       = options_.cpu_moe_min_tokens;
    engine_options.cpu_moe_prefill_share    = options_.cpu_moe_prefill_share;
    engine_options.max_concurrency          = options_.max_concurrency;
    engine_options.max_pending_requests     = options_.max_pending_requests;
    engine_options.pending_timeout_ms       = options_.pending_timeout_ms;
    engine_options.kv_admission             = options_.kv_admission;
    engine_options.prefill_chunk            = options_.prefill_chunk;
    engine_options.kv_cache                 = options_.kv_cache;
    engine_options.kv_cache_skip_layers     = options_.kv_cache_skip_layers;
    engine_options.elastic_kv               = options_.elastic_kv;
    engine_options.elastic_kv_overcommit    = options_.elastic_kv_overcommit;
    engine_options.gpu_memory_limit_bytes   = options_.gpu_memory_limit_bytes;
    engine_options.prefix_cache_host_bytes  = options_.prefix_cache_host_bytes;
    engine_options.enable_vision            = options_.enable_vision;
    engine_options.use_cuda_graph           = options_.use_cuda_graph;
    engine_options.speculative              = options_.speculative;
    engine_options.media_cache_bytes        = options_.media_cache_bytes;
    engine_options.media_live_bytes         = options_.media_live_bytes;
    engine_options.media_preprocess_threads = options_.media_preprocess_threads;
    engine_options.gemma_image_tokens       = options_.gemma_image_tokens;
    engine_options.chat_template_override   = options_.chat_template;
    engine_options.sleep_enable             = options_.enable_sleep_mode;
    // The adapter's tensors, decoded on the host. The target binds them to its own
    // weights; a module the target cannot place is refused there rather than
    // dropped, because a partly applied adapter is worse than none.
    std::vector<std::pair<std::int32_t, std::array<std::uint8_t, 16>>> startup_adapter_identities;
    if (options_.enable_lora) {
        // The engine prepares the adapter machinery even with no adapters named:
        // banks preallocated and the delta kernels captured, so adapters loaded
        // later through the runtime endpoints work under the graphs recorded at
        // startup.
        engine_options.lora_enable   = true;
        engine_options.lora_slots    = options_.max_loras;
        engine_options.lora_max_rank = options_.max_lora_rank;
        engine_options.lora_max_expert_rank = options_.max_expert_lora_rank;
        if (!options_.lora_modules.empty()) {
            LoraRegistry registry;
            std::vector<std::pair<std::string, std::string>> modules;
            for (const auto& module : options_.lora_modules) {
                modules.emplace_back(module.name, module.path);
            }
            registry.load(modules, options_.max_lora_rank);
            // Slots are assigned here, once, in the order the deployment named
            // them, and a request's adapter is turned into its slot index at
            // admission. The engine below never sees a name.
            for (const auto& [name, adapter] : registry.adapters()) {
                auto update = lora_slots_.update(name, Clock::time_point::max());
                std::vector<std::string> skipped;
                auto payloads = LoraRegistry::read_payloads(adapter, skipped);
                if (!skipped.empty()) {
                    throw std::invalid_argument(
                        "--lora-modules '" + name + "': module '" + skipped.front() +
                        "' is unsupported for serving adapters. Merge the adapter into its base checkpoint "
                        "with `surogate merge`, then convert and serve the merged checkpoint.");
                }
                startup_adapter_identities.emplace_back(update.slot(), adapter_kv_identity(payloads));
                for (auto& payload : payloads) {
                    payload.slot = update.slot();
                    engine_options.lora_payloads.push_back(std::move(payload));
                }
                update.commit();
            }
        }
    }
    engine_options.load_progress            = std::move(load_progress);
    const bool lora_requested = engine_options.lora_enable;
    std::vector<std::pair<int, std::string>> startup_adapter_modules;
    for (const auto& payload : engine_options.lora_payloads) {
        startup_adapter_modules.emplace_back(payload.layer, payload.module);
    }
    engine_              = std::make_unique<sinfer::Engine>(std::move(engine_options));
    // A decision adapter is taken by the target that serves it (inkling2 registers its runners at load); one the model
    // did not take must not be silently ignored.
    for (const auto& adapter : options_.decision_adapters) {
        if (!inkling2_decision::available(adapter.name)) {
            throw std::invalid_argument("--decision-adapter " + adapter.name + ": this model serves no decision adapters "
                                        "(an inkling2 base does)");
        }
    }
    for (const auto& [slot, identity] : startup_adapter_identities) {
        auto& stores = engine_->lora_stores();
        for (int device : stores.devices()) {
            if (ops::LoraStore* store = stores.peek(device)) { store->set_slot_identity(slot, identity); }
        }
    }
    // Only a target that binds adapters to its own weights can apply them, and most
    // do not yet. Without this check a request naming an adapter would be answered
    // by the base model on those targets -- served confidently, and wrong. The
    // directory is registered during load, so an empty one here means nothing can
    // bind, at startup or from the runtime endpoints.
    if (lora_requested && !any_lora_bindings()) {
        throw std::invalid_argument(
            "--enable-lora: this target does not apply adapters, so one would be loaded and "
            "silently ignored. Merge it into the checkpoint before conversion (`surogate merge`) "
            "to serve it here.");
    }
    for (const auto& [layer, module] : startup_adapter_modules) {
        auto& stores = engine_->lora_stores();
        bool found = false;
        for (int device : stores.devices()) { found |= stores.peek(device)->covers_layer(layer); }
        if (!found) {
            throw std::invalid_argument("adapter module '" + module +
                "' is absent from the served model. Check that the adapter matches the base model and enable --vision "
                "for vision adapters. For unsupported serving modules, use `surogate merge`, then convert and serve the merged checkpoint.");
        }
    }
    prompt_capabilities_ = engine_->prompt_capabilities();
    // --reasoning-effort is a default for every thinking request: a template that cannot take it would drop it for
    // all of them, so the server does not start.
    if (options_.reasoning_effort && !prompt_capabilities_.reasoning_effort.supports(*options_.reasoning_effort)) {
        throw std::invalid_argument("--reasoning-effort " +
                                    std::string(sinfer::reasoning_effort_name(*options_.reasoning_effort)) +
                                    " is not supported by the loaded chat template");
    }
    // Gemma 4 writes its calls in its own notation, which the default Qwen parser never finds: an
    // agent got every call back as prose. A vocabulary that spells Gemma 4's markers takes the
    // gemma4 parser unless --tool-call-parser named one.
    if (prompt_capabilities_.gemma4_tool_calls && !options_.tool_call_format_explicit) {
        options_.tool_call_format = ToolCallFormat::Gemma4;
    }
    // A Qwen3.5 / Qwen3.6 checkpoint is read with vLLM's own qwen3_coder parser unless told otherwise: the calls
    // vLLM returns as calls (any name, cut off or not) come back as calls here too (serve/vllm_qwen3_parser.h).
    if (prompt_capabilities_.qwen3_coder_tool_calls && !options_.tool_call_format_explicit) {
        options_.tool_call_format = ToolCallFormat::Qwen3Coder;
    }
    // A Mistral (tekken) checkpoint writes `[TOOL_CALLS]name[ARGS]{json}`: read with the mistral parser unless told
    // otherwise.
    if (prompt_capabilities_.mistral_tool_calls && !options_.tool_call_format_explicit) {
        options_.tool_call_format = ToolCallFormat::Mistral;
    }
    if (options_.tool_call_format == ToolCallFormat::Qwen3Coder &&
        options_.reasoning_format == ReasoningFormat::ThinkTags) {
        vllm_qwen3::Vocabulary vocabulary;
        for (const auto& special : engine_->named_special_tokens()) { vocabulary.special_tokens.push_back(special.second); }
        qwen3_vocabulary_ = std::move(vocabulary);
    }
    // Inkling-2 renders from the request body and every reply is read back with vLLM's Inkling parser.
    if (prompt_capabilities_.inkling2_chat) {
        namespace ink = sinfer::family::frontend_internal::inkling;
        const ink::SpecialTokens tokens = ink::SpecialTokens::resolve([this](std::string_view spelling) {
            const std::optional<sinfer::TokenId> id = engine_->token_id(spelling);
            return id ? std::optional<int>(static_cast<int>(*id)) : std::nullopt;
        });
        std::vector<std::string> named;
        for (const auto& special : engine_->named_special_tokens()) { named.push_back(special.second); }
        inkling_vocabulary_ = ink::ParserVocabulary::from(tokens, named);
    }
    // --thinking-loop-guard / --thinking-answer-reserve: a thought the guard ends is closed the way Qwen3's thinking
    // budget closes one (Qwen3 Technical Report, 2025, "thinking budget"): a transition sentence (Qwen3's, or
    // --thinking-guard-transition), the model's own close token and, for </think>, the blank line its answers start
    // after. A model with no single close token is served without it.
    if (options_.thinking_loop_guard || options_.thinking_answer_reserve != 0) {
        const std::string close_text = engine_->reasoning_close();
        const std::optional<sinfer::TokenId> close =
            close_text.empty() ? std::nullopt : engine_->token_id(close_text);
        if (close) {
            if (options_.thinking_guard_transition) {
                std::vector<std::string> spellings{close_text};
                for (const auto& special : engine_->named_special_tokens()) { spellings.push_back(special.second); }
                const std::vector<std::string_view> markers(spellings.begin(), spellings.end());
                check_thinking_guard_transition(*options_.thinking_guard_transition, markers);
            }
            // Inkling-2 opens every block after a thought with <|message_model|>: in 24,609 real
            // replies with a thinking block the model never ended right after it, and vLLM's own token counts
            // match that header before every block (measured on recorded sessions).
            const std::optional<sinfer::TokenId> header =
                inkling_vocabulary_ && close_text == "<|end_message|>"
                    ? std::optional<sinfer::TokenId>(inkling_vocabulary_->tokens.message_model)
                    : std::nullopt;
            const ThinkingGuardClose guard_close = thinking_guard_close(
                options_.thinking_guard_transition, close_text, *close, header,
                [this](std::string_view text) { return engine_->encode_fragment(text); });
            thinking_guard_note_          = guard_close.note;
            thinking_guard_close_         = guard_close.tokens;
            thinking_guard_close_thought_ = guard_close.reasoning_tokens;
            // The close's tokens come out of the room the answer is left (--thinking-answer-reserve).
            std::fprintf(stderr, "thinking-guard: a thought it ends closes with %zu tokens (%s transition)\n",
                         thinking_guard_close_.size(), options_.thinking_guard_transition ? "the server's" : "Qwen3's");
        } else {
            std::fprintf(stderr, "thinking-guard: this model has no single reasoning close token; the guard is off\n");
        }
    }
    if (options_.system_prompt_append) {
        std::fprintf(stderr, "system-prompt-append: %zu bytes added to every chat request's system prompt\n",
                     options_.system_prompt_append->size());
    }
    request_capacity_    = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
}

std::shared_ptr<RequestLifetime> GenerationService::acquire_request_lifetime() const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (shared_training_) {
            throw_request_error(sinfer::RequestError(RequestErrorKind::Overloaded,
                                                     "rollouts are paused for a training step"));
        }
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(sinfer::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
        ++request_capacity_->awaiting_wake;
    }
    try {
        return std::make_shared<RequestLifetime>(
            request_capacity_, started,
            started + std::chrono::milliseconds(options_.pending_timeout_ms));
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        --request_capacity_->awaiting_wake;
        throw;
    }
}

std::shared_ptr<RequestLifetime> GenerationService::begin_request(
    const std::function<bool()>& is_cancelled, const PreparationGate& before_prepare) const {
    auto lifetime = acquire_request_lifetime();
    check_preparation_control(lifetime->deadline, is_cancelled);
    try {
        if (before_prepare) {
            before_prepare(PreparationControl{
                .deadline = lifetime->deadline, .cancellation = CancellationView(is_cancelled)});
        }
    } catch (const sinfer::RequestError& error) { throw_request_error(error); }
    check_preparation_control(lifetime->deadline, is_cancelled);
    lifetime->finish_wake();
    return lifetime;
}

PreparedRequest GenerationService::prepare(const GenerationRequest& original,
                                           std::function<bool()> is_cancelled,
                                           const PreparationGate& before_prepare) const {
    std::optional<GenerationRequest> classification_request;
    std::vector<ParallelField> parallel_fields;
    if (original.parallel_decoding) {
        classification_request = original;
        auto& request = *classification_request;
        validate_parallel_request(request);
        parallel_fields = parse_parallel_schema(request.json_schema);
        ChatTurn instruction;
        instruction.role = ChatRole::User;
        ContentPart text;
        text.text = "Classify the conversation above according to this JSON schema. "
                    "Evaluate each property independently using its description and allowed values. "
                    "Complete only the requested JSON property, without explanations. Schema: " + request.json_schema;
        instruction.content.push_back(std::move(text));
        request.messages.push_back(std::move(instruction));
    }
    const auto& request = classification_request ? *classification_request : original;
    validate_token_media(request);
    // A base model has no chat template, so there is no turn structure to render this into.
    // Refused here rather than in each handler: every chat-shaped endpoint arrives through
    // this one path, and /v1/completions is the shape that does fit.
    if (!request.raw_prompt.has_value() && !engine_->supports_chat()) {
        ApiError error;
        error.message = "this model publishes no chat template, which is what a base model "
                        "looks like; ask it through /v1/completions instead";
        error.code    = "chat_not_supported";
        throw ApiException(std::move(error));
    }
    PreparedRequest prepared;
    if (inkling_vocabulary_ && !request.raw_prompt.has_value()) {
        if (!request.raw_chat_body) {
            throw ApiException(ApiError{
                .status  = 400,
                .message = "this model renders its prompt from the chat-completions request itself; ask it through "
                           "/v1/chat/completions",
                .code    = "endpoint_not_supported"});
        }
        try {
            prepared.inkling_request = std::make_shared<const sinfer::family::frontend_internal::inkling::ChatRequest>(
                sinfer::family::frontend_internal::inkling::parse_chat_request(
                    *request.raw_chat_body,
                    // Vision on: the frontend enforces the configured per-prompt count with vLLM's words; off: vLLM at
                    // image limit 0 ("At most 0 image(s) may be provided in one prompt.").
                    options_.enable_vision ? kInklingServiceImageLimit : 0));
        } catch (const std::invalid_argument& error) {
            throw ApiException(ApiError{.status = 400, .message = error.what()});
        }
    }
    sinfer::RequestOptions request_options = to_request_options(request, options_);
    if (prepared.inkling_request && request.stream) {
        // Inkling-2 streams by reading the generated ids as they come (ServiceOutputSink::stream_inkling).
        request_options.output.report_token_ids = true;
        for (const sinfer::StopString& stop : request_options.stop.strings) {
            prepared.inkling_stop_strings.push_back(stop.text);
        }
    }
    // A minimum length is honoured by barring the stop ids until it is reached, and
    // the round only knows numbers -- so resolve which ids those are here, where
    // the model's own stops and the request's are both in reach.
    request_options.execution.thinking_token_budget = request.thinking_token_budget;
    prepared.has_reasoning_budget = request.thinking_token_budget.has_value();
    prepared.report_thought_tokens = reports_thought_tokens(prompt_capabilities_, request, options_.reasoning_format);
    if (prepared.has_reasoning_budget && (request.parallel_decoding || !request.prompt_token_ids.empty())) {
        throw ApiException(ApiError{.status = 400, .message = "thinking_token_budget requires a rendered chat prompt",
                                    .param = "thinking_token_budget"});
    }
    if (prepared.has_reasoning_budget && options_.reasoning_format == ReasoningFormat::None) {
        throw ApiException(ApiError{.status = 400, .message = "thinking_token_budget requires a reasoning parser",
                                    .param = "thinking_token_budget"});
    }
    request_options.execution.prefix_cache_scope = request.prefix_cache_scope;
    request_options.execution.prompt_logprobs = request.prompt_logprobs;
    request_options.execution.top_logprobs = request.want_logprobs ? request.top_logprobs : -1;
    validate_routing_request(request);
    request_options.execution.capture_routing = request.return_routed_experts;
    request_options.execution.min_tokens = static_cast<std::uint32_t>(std::max(0, request.min_tokens));
    if (request.min_tokens > 0) {
        std::vector<sinfer::TokenId> barrier = engine_->default_stop_tokens();
        for (const sinfer::TokenId id : request_options.stop.token_ids) { barrier.push_back(id); }
        std::sort(barrier.begin(), barrier.end());
        barrier.erase(std::unique(barrier.begin(), barrier.end()), barrier.end());
        if (barrier.size() > request_options.execution.stop_barrier.size()) {
            throw ApiException(ApiError{
                .status  = 400,
                .message = "min_tokens needs every stop token barred, and this model has more of "
                           "them than the sampler can bar at once",
                .param   = "min_tokens"});
        }
        request_options.execution.stop_barrier_count = static_cast<std::uint32_t>(barrier.size());
        for (std::size_t i = 0; i < barrier.size(); ++i) {
            request_options.execution.stop_barrier[i] = barrier[i];
        }
    }
    prepared.include_usage                 = request.include_usage;
    // --enable-auto-tool-choice, vLLM's gate. Without it a request may still name a
    // function or demand one; what it may not do is leave the choice to the model,
    // because the deployment has not said the model's calls can be read back.
    if (!options_.enable_auto_tool_choice && !request.tools.empty() &&
        request.tool_choice.mode == ToolChoiceMode::Auto) {
        ApiError error;
        error.message = "tool_choice 'auto' needs the server started with "
                        "--enable-auto-tool-choice (and --tool-call-parser)";
        error.param   = "tool_choice";
        error.code    = "auto_tool_choice_disabled";
        throw ApiException(std::move(error));
    }
    prepared.tool_capable                  = request.uses_tools();
    prepared.tools                         = request.tools;
    prepared.tool_name_max_length          = request.tool_name_max_length;
    ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    if (request.parallel_decoding || request.thinking_token_budget == 0) { semantics.enable_thinking = false; }
    // --thinking-retention all: reasoning restored into a turn before the last user message reaches the prompt only
    // where the template renders completed turns' reasoning, which a Qwen3.6 template does under preserve_thinking.
    // A request that said nothing about it gets it; one that turned it off keeps it off.
    const bool preserve_as_sent = semantics.preserve_thinking;
    const auto& restored        = request.thinking_retention.restored;
    if (!semantics.preserve_thinking && !request.preserve_thinking.has_value() &&
        std::any_of(restored.begin(), restored.end(), [](const auto& turn) { return turn.completed_turn; }) &&
        completed_reasoning_needs_preserve()) {
        semantics.preserve_thinking = true;
    }
    request_options.execution.structural_tag = make_tool_constraint(request, options_.tool_call_format, semantics.enable_thinking);
    prepared.constrained_tools = !request_options.execution.structural_tag.empty();
    prepared.tool_choice = request.tool_choice;
    prepared.parallel_tool_calls = request.parallel_tool_calls;
    prepared.enable_thinking                   = semantics.enable_thinking;
    prepared.preserve_thinking                 = semantics.preserve_thinking;
    const bool request_has_media               = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    // vLLM refuses a max_tokens larger than the context before it renders the prompt.
    const bool vllm_max_tokens = options_.overlong_max_tokens == OverlongMaxTokens::Reject;
    const std::int64_t max_model_len = engine_->options().max_context;
    if (vllm_max_tokens) {
        if (std::optional<ApiError> error =
                vllm_max_tokens_above_context(max_tokens_query(request, max_model_len, 0, 0, 0))) {
            throw ApiException(std::move(*error));
        }
    }
    // The rest of vLLM's rule, once the prompt is measured (serve/vllm_max_tokens.h).
    const auto decide_max_tokens = [&](const sinfer::PromptSummary& summary) {
        return decide_vllm_max_tokens(max_tokens_query(request, max_model_len, summary.prompt_tokens,
                                                       static_cast<std::int64_t>(summary.prompt_characters),
                                                       static_cast<std::int64_t>(engine_->max_chars_per_token())));
    };
    prepared.lifetime = begin_request(is_cancelled, before_prepare);

    try {
        // Pin before preparation/submission, closing the race with replacement
        // and unload. The engine owns this lease through completion or cancellation.
        auto adapter = lora_slots_.acquire(request.lora_adapter, prepared.lifetime->deadline, is_cancelled);
        request_options.execution.lora_slot = adapter.slot;
        const auto acquisition_started = Clock::now();
        // Explicit tokens and raw text do not need structured message preparation.
        std::optional<sinfer::PromptInput> input;
        if (request.prompt_token_ids.empty() && !request.raw_prompt.has_value()) {
            std::size_t remaining_media_bytes =
                std::min(options_.max_request_bytes, sinfer::kMaximumPromptMediaBytes);
            input = to_prompt_input(
                request, semantics,
                [&](const ContentPart& part) {
                    return acquire_media(part, prepared.lifetime->deadline, is_cancelled, remaining_media_bytes);
                },
                system_prompt_append());
        }
        prepared.acquisition_seconds =
            std::chrono::duration<double>(Clock::now() - acquisition_started).count();
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
            .prefix_cache_scope = request.prefix_cache_scope,
        };
        // Ids given by the client win over anything the template would render: that
        // is the whole point of the token-in endpoint, and the messages are still
        // parsed above for the tools and the parser state they carry.
        sinfer::PreparedPrompt prompt;
        try {
            if (!request.prompt_token_ids.empty()) {
                try {
                    prompt = engine_->prepare_tokens(request.prompt_token_ids);
                } catch (const std::out_of_range& error) {
                    throw ApiException(ApiError{.status = 400, .message = error.what(), .param = "tokens"});
                }
            } else if (request.raw_prompt.has_value()) {
                prompt = engine_->prepare_text(*request.raw_prompt);
            } else {
                prompt = render_with_retention(std::move(*input), request, preserve_as_sent, control, prepared);
            }
        } catch (const sinfer::RequestError& error) {
            // A prompt longer than the context is refused by the engine as soon as it is measured; vLLM words
            // that refusal from the same measurements.
            if (vllm_max_tokens && error.kind() == sinfer::RequestErrorKind::ContextLengthExceeded &&
                error.prompt()) {
                if (MaxTokensDecision decision = decide_max_tokens(*error.prompt()); decision.error) {
                    throw ApiException(std::move(*decision.error));
                }
            }
            throw;
        }
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.preparation   = prompt.preparation_stats();
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        prepared.prompt_logprobs = request.prompt_logprobs;
        prepared.top_logprobs = request.top_logprobs;
        prepared.want_logprobs    = request.want_logprobs;
        prepared.return_token_ids = request.return_token_ids;
        prepared.return_routed_experts = request.return_routed_experts;
        // Read before the submit takes the prompt: these are the ids the model
        // actually sees, which is the thing a trainer must score against and is not
        // reliably reproducible by re-rendering the messages.
        if (request.return_token_ids) { prepared.prompt_token_ids = prompt.token_ids(); }
        // vLLM's rule for prompt + max_tokens against the context (serve/vllm_max_tokens.h): an explicit
        // max_tokens that does not fit is HTTP 400 here, before any GPU work; an absent one is the server
        // default capped to the rest of the context, or the whole rest without a server default.
        const std::int64_t rest_of_context =
            std::max<std::int64_t>(0, max_model_len - static_cast<std::int64_t>(prompt.summary().prompt_tokens));
        if (vllm_max_tokens) {
            MaxTokensDecision decision = decide_max_tokens(prompt.summary());
            if (decision.error) { throw ApiException(std::move(*decision.error)); }
            request_options.execution.requested_output_tokens = static_cast<std::uint32_t>(decision.budget);
            prepared.output_budget = static_cast<int>(decision.budget);
        } else {
            // --overlong-max-tokens cap: the request plan caps what is asked to the rest of the context. No
            // max_tokens and no --default-max-tokens asks for all of it.
            if (request.max_tokens <= 0) {
                request_options.execution.requested_output_tokens = static_cast<std::uint32_t>(max_model_len);
            }
            prepared.output_budget = static_cast<int>(std::min<std::int64_t>(
                request_options.execution.requested_output_tokens, rest_of_context));
        }
        if (request.parallel_decoding) {
            auto state = std::make_shared<ParallelDecodingRequest>();
            state->plan = compile_parallel_plan(std::move(parallel_fields),
                [&](std::string_view text) { return engine_->encode_fragment(text); });
            state->prefix = prompt.token_ids();
            for (const auto& query : state->plan.queries) {
                if (state->prefix.size() + query.suffix.size() + 1 > engine_->options().max_context) {
                    throw ApiException({.message="parallel_decoding field exceeds the model context limit", .param="response_format"});
                }
            }
            state->max_tokens = static_cast<std::size_t>(prepared.output_budget);
            // Reserve a conservative bound before doing GPU work: every possible
            // assembled result fits the client's requested completion budget.
            std::size_t bound = engine_->encode_fragment("{}").size();
            for (const auto& field : state->plan.fields) {
                std::size_t longest = 0;
                for (const auto& value : field.values)
                    longest = std::max(longest, engine_->encode_fragment(
                        nlohmann::json(field.name).dump() + ":" + value.dump() + ",").size());
                bound += longest;
            }
            if (bound > state->max_tokens) {
                throw ApiException({.message="max_tokens is too small for all parallel_decoding choices (need at least " +
                    std::to_string(bound) + ")", .param="max_tokens"});
            }
            state->adapter = adapter.lifetime;
            request_options.execution.json_schema.clear();
            request_options.execution.requested_output_tokens = 1;
            request_options.execution.cache_prompt = false;
            std::vector<bool> parents(state->plan.queries.size());
            for (const auto& query : state->plan.queries) if (query.parent >= 0) parents[query.parent] = true;
            const auto state_slots = 1U + static_cast<std::uint32_t>(std::count(parents.begin(), parents.end(), true));
            request_options.execution.save_gpu_prefix = std::make_shared<GpuPrefixKey>(GpuPrefixKey{state_slots});
            request_options.execution.allow_prefix_reuse = false;
            request_options.output.structured = true;
            auto& sampling = request_options.execution.sampling;
            sampling.top_k = 0;
            sampling.top_p = 1;
            sampling.min_p = 0;
            sampling.reply_temperature.reset();
            sampling.reply_top_k.reset();
            sampling.reply_top_p.reset();
            sampling.reply_min_p.reset();
            sampling.presence_penalty = 0;
            sampling.frequency_penalty = 0;
            sampling.repetition_penalty = 1;
            sampling.logit_bias.clear();
            // As a decision does (#14): the queue places the warm step and the readout waves will
            // need are taken before any GPU work, so the readouts are never refused after the
            // warm prefix has run.
            const auto places = static_cast<std::uint32_t>(std::max<std::size_t>(
                1, std::min(state->plan.queries.size(), candidate_wave_width())));
            request_options.execution.reservation = engine_->reserve_submissions(
                places, prepared.lifetime->deadline, CancellationView(is_cancelled));
            state->options = request_options;
            state->options.execution.gpu_prefix = request_options.execution.save_gpu_prefix;
            state->options.execution.save_gpu_prefix.reset();
            state->options.execution.allow_prefix_reuse = true;
            prepared.parallel_decoding = std::move(state);
        }
        // --thinking-loop-guard / --thinking-answer-reserve: armed for a chat request that thinks and whose reply
        // the answer's continuation reproduces as one generation would. Not for one asking for logprobs, token ids
        // or routed experts, whose numbers would span two generations, nor where the answer would have to resume
        // something mid-way (the tool grammar, a JSON schema, a minimum length, media), nor for parallel decoding.
        if (!request.thinking_token_budget && !thinking_guard_close_.empty() && prepared.enable_thinking && request.prompt_token_ids.empty() &&
            !request.raw_prompt.has_value() && !request.parallel_decoding && !prepared.constrained_tools &&
            request_options.execution.json_schema.empty() && request.min_tokens <= 0 && !request_has_media &&
            !request.want_logprobs && request.prompt_logprobs < 0 && !request.return_token_ids &&
            !request.return_routed_experts && prepared.output_budget > 0) {
            const auto budget = static_cast<std::uint32_t>(prepared.output_budget);
            sinfer::ThinkingGuard guard;
            guard.loop = options_.thinking_loop_guard;
            if (options_.thinking_answer_reserve != 0) {
                guard.token_limit = budget - std::min(options_.thinking_answer_reserve, budget / 4);
            }
            request_options.stop.thinking_guard = guard;
            auto continuation     = std::make_shared<ThinkingGuardContinuation>();
            continuation->prompt  = engine_->continue_prompt(prompt); // a copy: the submit takes `prompt`
            continuation->options = request_options;
            continuation->options.stop.thinking_guard = {};
            continuation->adapter   = adapter.lifetime;
            continuation->guard     = guard;
            prepared.thinking_guard = std::move(continuation);
        }
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              prepared.lifetime->deadline, std::move(adapter.lifetime));
        prepared.sampling   = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const sinfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
    return prepared;
}

sinfer::PreparedPrompt GenerationService::render_with_retention(sinfer::PromptInput input,
                                                                const GenerationRequest& request,
                                                                bool preserve_as_sent,
                                                                const PreparationControl& control,
                                                                PreparedRequest& prepared) const {
    const auto& restored = request.thinking_retention.restored;
    if (restored.empty()) { return engine_->prepare(std::move(input), control); }
    // The restored indices point into request.messages; a system turn inserted first by --system-prompt-append moves
    // every turn of the prompt input up by one.
    const std::size_t shift = restored_turn_shift(request, system_prompt_append());
    const std::int64_t limit =
        thinking_retention_prompt_limit(static_cast<std::int64_t>(engine_->options().max_context), request.max_tokens);
    std::vector<std::size_t> reasoning_tokens; // each restored turn's reasoning, measured at the first overflow
    std::size_t dropped = 0;
    const auto settle   = [&](sinfer::PreparedPrompt prompt) {
        prepared.thinking_restored = restored.size() - dropped;
        prepared.thinking_dropped  = dropped;
        prepared.preserve_thinking = input.options.preserve_thinking;
        return prompt;
    };
    for (;;) {
        std::int64_t measured = 0;
        try {
            // A copy: the restored reasoning may have to be taken back out and the prompt rendered again.
            sinfer::PreparedPrompt prompt = engine_->prepare(sinfer::PromptInput(input), control);
            measured                      = static_cast<std::int64_t>(prompt.summary().prompt_tokens);
            if (measured <= limit) { return settle(std::move(prompt)); }
        } catch (const sinfer::RequestError& error) {
            if (error.kind() != sinfer::RequestErrorKind::ContextLengthExceeded || !error.prompt()) { throw; }
            measured = static_cast<std::int64_t>(error.prompt()->prompt_tokens);
        }
        if (reasoning_tokens.empty()) {
            for (const auto& turn : restored) {
                reasoning_tokens.push_back(
                    engine_->encode_fragment(request.messages.at(turn.message).reasoning_content).size());
            }
        }
        const std::vector<std::size_t> remaining(reasoning_tokens.begin() + static_cast<std::ptrdiff_t>(dropped),
                                                 reasoning_tokens.end());
        const std::size_t drop = restored_turns_to_drop(measured, limit, remaining);
        for (std::size_t k = dropped; k < dropped + drop; ++k) {
            // Back to what the client sent: no reasoning, or the empty string it gave.
            sinfer::ChatMessage& message  = input.messages.at(restored[k].message + shift);
            message.reasoning_content.clear();
            message.has_reasoning_content = restored[k].had_reasoning_field;
        }
        dropped += drop;
        if (std::none_of(restored.begin() + static_cast<std::ptrdiff_t>(dropped), restored.end(),
                         [](const auto& turn) { return turn.completed_turn; })) {
            input.options.preserve_thinking = preserve_as_sent;
        }
        if (dropped == restored.size()) {
            // Every restored turn is back out: the request as it was sent, refused as it would have been.
            sinfer::PreparedPrompt prompt = engine_->prepare(sinfer::PromptInput(input), control);
            return settle(std::move(prompt));
        }
    }
}

bool GenerationService::completed_reasoning_needs_preserve() const {
    std::call_once(completed_reasoning_probe_, [this] {
        // user, assistant (+ reasoning), user: the assistant turn is a completed one.
        const auto tokens = [this](bool reasoning, bool preserve) {
            const auto message = [](ChatRole role, const char* text) {
                sinfer::ChatMessage result;
                result.role = role;
                sinfer::MessagePart part;
                part.text = text;
                result.parts.push_back(std::move(part));
                return result;
            };
            sinfer::PromptInput input;
            input.messages.push_back(message(ChatRole::User, "What is two plus two?"));
            sinfer::ChatMessage answer = message(ChatRole::Assistant, "Four.");
            if (reasoning) {
                answer.reasoning_content     = "The user asks for the sum of two and two, which is four.";
                answer.has_reasoning_content = true;
            }
            input.messages.push_back(std::move(answer));
            input.messages.push_back(message(ChatRole::User, "And three plus three?"));
            input.options.preserve_thinking = preserve;
            return engine_->count_tokens(std::move(input));
        };
        try {
            const bool renders_by_default = tokens(true, false) > tokens(false, false);
            const bool renders_preserved  = tokens(true, true) > tokens(false, true);
            completed_reasoning_needs_preserve_ = !renders_by_default && renders_preserved;
        } catch (const std::exception&) {
            // The template refuses preserve_thinking: completed turns' reasoning cannot be shown.
            completed_reasoning_needs_preserve_ = false;
        }
    });
    return completed_reasoning_needs_preserve_;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled,
                                           const PreparationGate& before_prepare) const {
    validate_token_media(request);
    if (inkling_vocabulary_ && request.raw_chat_body && !request.raw_chat_images.empty()) {
        // As prepare(): vLLM's renderer refuses an image request at image limit 0 in its own words, before the
        // vision gate below and before any image is fetched.
        try {
            (void)sinfer::family::frontend_internal::inkling::parse_chat_request(
                *request.raw_chat_body, options_.enable_vision ? kInklingServiceImageLimit : 0);
        } catch (const std::invalid_argument& error) {
            throw ApiException(ApiError{.status = 400, .message = error.what()});
        }
    }
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const auto lifetime = begin_request(is_cancelled, before_prepare);
    const auto deadline = lifetime->deadline;
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    try {
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, sinfer::kMaximumPromptMediaBytes);
        sinfer::PromptInput input = to_prompt_input(
            request, semantics,
            [&](const ContentPart& part) { return acquire_media(part, deadline, is_cancelled, remaining_media_bytes); },
            system_prompt_append());
        check_preparation_control(deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
            .prefix_cache_scope = request.prefix_cache_scope,
        };
        const int prompt_tokens =
            static_cast<int>(engine_->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const sinfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
}

vllm_args::ArgumentReading GenerationService::qwen3_argument_reading() const {
    return {.nullable_literals = prompt_capabilities_.qwen4_tool_arguments};
}

bool GenerationService::vllm_qwen3_applies(const PreparedRequest& prepared) const {
    return qwen3_vocabulary_.has_value() && !prepared.tools.empty() && !prepared.constrained_tools;
}

vllm_qwen3::Result GenerationService::vllm_qwen3_parse(const PreparedRequest& prepared,
                                                       const sinfer::GenerationResult& result) const {
    vllm_qwen3::Input input;
    const std::vector<std::string> bytes = engine_->token_texts(result.generated_token_ids);
    // vLLM's output.text: the stop token that ended the generation is not detokenized; a stop string ends it.
    std::size_t kept = bytes.size();
    if (result.finish_reason == sinfer::FinishReason::StopToken && kept != 0) { --kept; }
    std::string raw;
    for (std::size_t i = 0; i < kept; ++i) { raw += bytes[i]; }
    input.text = vllm_qwen3::output_text(raw);
    if (result.finish_reason == sinfer::FinishReason::StopString && !result.stop_sequence.empty()) {
        if (const std::size_t at = input.text.find(result.stop_sequence); at != std::string::npos) {
            input.text.resize(at);
        }
    }
    input.thinking            = prepared.enable_thinking;
    input.suppress_tool_calls = prepared.tool_choice.mode == ToolChoiceMode::None;
    input.arguments           = qwen3_argument_reading();
    vllm_qwen3::Result parsed = vllm_qwen3::parse(input, *qwen3_vocabulary_, prepared.tools);
    // SUROGATE_SERVE_TOOL_PARSE_TRACE=FILE: one JSON line per parsed generation -- the parser's input (token ids,
    // text, tools, tool_choice, thinking) and its result -- so the parse can be checked against vLLM's own parser
    // offline.
    static const char* trace_path = std::getenv("SUROGATE_SERVE_TOOL_PARSE_TRACE");
    if (trace_path != nullptr) {
        static std::mutex trace_mutex;
        static std::ofstream trace(trace_path, std::ios::app);
        nlohmann::json tools = nlohmann::json::array();
        for (const auto& tool : prepared.tools) {
            nlohmann::json parameters = nlohmann::json::parse(tool.parameters_json, nullptr, false);
            if (parameters.is_discarded()) { parameters = nullptr; }
            tools.push_back({{"type", "function"}, {"function", {{"name", tool.name}, {"parameters", parameters}}}});
        }
        const char* choice = prepared.tool_choice.mode == ToolChoiceMode::None       ? "none"
                             : prepared.tool_choice.mode == ToolChoiceMode::Required ? "required"
                             : prepared.tool_choice.mode == ToolChoiceMode::Named    ? "named"
                                                                                     : "auto";
        nlohmann::json calls = nlohmann::json::array();
        for (const auto& call : parsed.calls) { calls.push_back({{"name", call.name}, {"arguments", call.arguments}}); }
        const nlohmann::json line = {
            {"ids", result.generated_token_ids}, {"text", input.text}, {"tools", tools}, {"tool_choice", choice},
            {"thinking", input.thinking}, {"parallel_tool_calls", prepared.parallel_tool_calls},
            {"nullable_literals", input.arguments.nullable_literals}, // a Qwen4 reading, not vLLM 0.31's
            {"finish", static_cast<int>(result.finish_reason)},
            {"engine", {{"reasoning", parsed.reasoning ? nlohmann::json(*parsed.reasoning) : nlohmann::json(nullptr)},
                        {"content", parsed.content ? nlohmann::json(*parsed.content) : nlohmann::json(nullptr)},
                        {"calls", calls}}}};
        std::lock_guard lock(trace_mutex);
        trace << line.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
        trace.flush();
    }
    return parsed;
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    if (prepared.parallel_decoding) { return run_parallel(prepared, sink, is_cancelled); }
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) {
        output_sink = std::make_unique<ServiceOutputSink>(*engine_, *sink,
            prepared.tool_capable || vllm_qwen3_applies(prepared),
            options_.tool_call_format == ToolCallFormat::Llama3Json,
            options_.tool_call_format == ToolCallFormat::MuseAtem,
            options_.tool_call_format == ToolCallFormat::Gemma4,
            options_.tool_call_format == ToolCallFormat::Qwen3Coder,
            options_.tool_call_format == ToolCallFormat::Mistral);
        if (prepared.inkling_request && inkling_vocabulary_) {
            output_sink->stream_inkling(*prepared.inkling_request, *inkling_vocabulary_, prepared.inkling_stop_strings);
        }
    }
    sinfer::OutputSink* public_sink = output_sink.get();
    sinfer::CancellationView cancellation;
    if (is_cancelled || (sink != nullptr && sink->is_cancelled)) {
        cancellation = sinfer::CancellationView([external = std::move(is_cancelled), sink]() {
            return (external && external()) ||
                   (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });
    }

    sinfer::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
        if (result.finish_reason == sinfer::FinishReason::ThinkingGuard) {
            answer_after_thinking_guard(prepared, result, public_sink, cancellation);
        }
    } catch (const sinfer::RequestError& exception) { throw_request_error(exception); }
    GenerationOutcome outcome;
    outcome.text              = std::move(result.content);
    outcome.reasoning         = std::move(result.reasoning);
    outcome.prompt_tokens     = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens = static_cast<int>(result.generated_token_ids.size());
    const ReasoningUsage reasoning_count =
        reasoning_usage(result, prepared.has_reasoning_budget, prepared.report_thought_tokens);
    outcome.reasoning_tokens        = reasoning_count.tokens;
    outcome.report_reasoning_tokens = reasoning_count.report;
    outcome.finish_reason     = result.finish_reason;
    outcome.stop_sequence     = std::move(result.stop_sequence);
    if (prepared.return_token_ids) {
        outcome.prompt_token_ids     = std::move(prepared.prompt_token_ids);
        outcome.completion_token_ids = result.generated_token_ids;
    }
    outcome.prompt_scores = std::move(result.prompt_logprobs);
    outcome.completion_scores = std::move(result.completion_logprobs);
    outcome.lora_versions = std::move(result.lora_versions);
    if (prepared.return_routed_experts) {
        // The engine keeps one row per sequence position it ran: the prompt (prefix-cache
        // positions as -1) then every generated token fed back through the model -- all but the
        // last. The response covers [start, end): start skips the reused prefix, end is the last
        // row the engine has, never past prompt + completion.
        outcome.include_routed_experts = true;
        outcome.routed_layers          = result.routed_layers;
        outcome.routed_top_k           = result.routed_top_k;
        const std::size_t row_len =
            static_cast<std::size_t>(result.routed_layers) * result.routed_top_k;
        if (row_len > 0) {
            const std::size_t limit = static_cast<std::size_t>(outcome.prompt_tokens) +
                                      static_cast<std::size_t>(outcome.completion_tokens);
            const std::size_t end   = std::min(result.routed_experts.size() / row_len, limit);
            const std::size_t start = std::min<std::size_t>(result.reused_prompt_tokens, end);
            outcome.routed_start    = static_cast<std::uint32_t>(start);
            outcome.routed_experts.assign(result.routed_experts.begin() + start * row_len,
                                          result.routed_experts.begin() + end * row_len);
        }
    }
    populate_score_texts(*engine_, outcome);

    outcome.metrics.prepare_seconds = prepared.prepare_seconds;
    outcome.metrics.ttft_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.queue_seconds   = result.timings.queue_seconds;
    outcome.metrics.vision_seconds  = result.timings.vision_seconds;
    outcome.metrics.prefill_seconds = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds  = result.timings.decode_seconds;
    outcome.metrics.total_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_rounds_per_draft_window =
        std::move(result.speculative.rounds_per_draft_window);
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);

    // Inkling-2: vLLM's Inkling parser, exactly, on the generated token ids (family/impl/frontend/inkling_parse.h).
    if (prepared.inkling_request && inkling_vocabulary_ && outcome.finish_reason != sinfer::FinishReason::Cancelled) {
        namespace ink = sinfer::family::frontend_internal::inkling;
        const std::vector<std::string> bytes = engine_->token_texts(result.generated_token_ids);
        std::string text = ink::detokenize_output(std::span<const std::string>(bytes),
                                                  result.finish_reason == sinfer::FinishReason::StopToken);
        if (result.finish_reason == sinfer::FinishReason::StopString && !result.stop_sequence.empty()) {
            if (const std::size_t at = text.find(result.stop_sequence); at != std::string::npos) { text.resize(at); }
        }
        const char* engine_finish = "stop";
        switch (result.finish_reason) {
        case sinfer::FinishReason::OutputLimit:
        case sinfer::FinishReason::ContextCapacity:
        case sinfer::FinishReason::ThinkingGuard: engine_finish = "length"; break;
        default: break;
        }
        const ink::ParsedOutput parsed =
            ink::parse_output(text, *prepared.inkling_request, engine_finish, *inkling_vocabulary_);
        std::vector<ToolCall> calls;
        for (const ink::ParsedToolCall& call : parsed.tool_calls) {
            calls.push_back({.id = new_tool_call_id(), .name = call.name, .arguments_json = call.arguments});
        }
        std::vector<int> ids(result.generated_token_ids.begin(), result.generated_token_ids.end());
        outcome.reasoning_tokens      = ink::count_reasoning_tokens(ids, inkling_vocabulary_->tokens);
        outcome.tool_calls            = std::move(calls);
        outcome.content_null_if_empty = true;
        outcome.reasoning             = parsed.reasoning.value_or("");
        outcome.text                  = parsed.content.value_or("");
        outcome.finish_reason_wire    = parsed.finish_reason;
        outcome.report_reasoning_tokens = true;
        outcome.unstreamed_content.clear();
        if (output_sink) { outcome.tool_calls_streamed = output_sink->finish_inkling(parsed, outcome.tool_calls); }
        return outcome;
    }
    // vLLM 0.31's qwen3_coder parser, exactly, on the generated token ids (serve/vllm_qwen3_parser.h): every request
    // with tools, except calls the tool grammar wrote (tool_choice required / named, strict tools), which keep the
    // reading below.
    if (vllm_qwen3_applies(prepared) && outcome.finish_reason != sinfer::FinishReason::Cancelled) {
        // A budgeted reply has already been split on its control ids, across all spans.
        // Feed only the visible text into the tool parser, as the stream does.
        const vllm_qwen3::Result parsed = prepared.has_reasoning_budget
            ? vllm_qwen3::parse({.text = outcome.text, .thinking = false,
                                 .suppress_tool_calls = prepared.tool_choice.mode == ToolChoiceMode::None,
                                 .arguments = qwen3_argument_reading()},
                                *qwen3_vocabulary_, prepared.tools)
            : vllm_qwen3_parse(prepared, result);
        std::vector<ToolCall> calls;
        if (prepared.tool_capable) { // tool_choice "none": vLLM returns no calls (and the parser dropped their text)
            for (const auto& call : parsed.calls) {
                calls.push_back({.id = new_tool_call_id(), .name = call.name, .arguments_json = call.arguments});
            }
            if (!prepared.parallel_tool_calls && calls.size() > 1) { calls.resize(1); }
        }
        const bool is_tool_call_response = !calls.empty();
        outcome.tool_calls               = std::move(calls);
        outcome.content_null_if_empty    = true;
        std::string content              = parsed.content.value_or("");
        std::optional<std::size_t> streamed;
        if (output_sink) {
            // The content already streamed stays; what follows it in vLLM's content is streamed now. The stream
            // keeps the engine's start of content (no leading whitespace after the reasoning).
            const std::string& sent = output_sink->streamed_content();
            std::string_view target = content;
            if (!target.starts_with(sent)) {
                while (!target.empty() && std::isspace(static_cast<unsigned char>(target.front())) != 0) {
                    target.remove_prefix(1);
                }
            }
            const std::string tail = target.starts_with(sent) ? std::string(target.substr(sent.size())) : std::string();
            content  = sent + tail;
            streamed = output_sink->finish_with(tail);
        } else if (!prepared.has_reasoning_budget) {
            outcome.reasoning = parsed.reasoning.value_or("");
        }
        outcome.text = std::move(content);
        (void)is_tool_call_response;
        finalize_output_text(outcome, options_.reasoning_format, streamed);
        return outcome;
    }
    if (!prepared.tool_capable) { outcome.text += result.tool_content; }
    bool is_tool_call_response = false;
    if (prepared.tool_capable) {
        ParsedToolCalls parsed = parse_tool_calls(options_.tool_call_format,
            options_.tool_call_format == ToolCallFormat::MuseAtem ? result.tool_content : outcome.text,
                                                  prepared.tool_name_max_length, prepared.tools,
                                                  prepared.constrained_tools);
        if (options_.tool_call_format == ToolCallFormat::MuseAtem) { parsed.content = outcome.text; }
        if (!prepared.parallel_tool_calls && parsed.tool_calls.size() > 1) { parsed.tool_calls.resize(1); }
        if ((outcome.finish_reason != sinfer::FinishReason::StopToken &&
             outcome.finish_reason != sinfer::FinishReason::StopString) ||
            std::any_of(parsed.tool_calls.begin(), parsed.tool_calls.end(), [&](const ToolCall& call) {
                return std::none_of(prepared.tools.begin(), prepared.tools.end(),
                                    [&](const ToolDefinition& tool) { return tool.name == call.name; });
            })) {
            parsed = {};
            parsed.content = outcome.text;
        }
        if (prepared.constrained_tools && outcome.finish_reason == sinfer::FinishReason::StopToken) {
            for (const auto& call : parsed.tool_calls) {
                const auto tool = std::find_if(prepared.tools.begin(), prepared.tools.end(), [&](const auto& item) { return item.name == call.name; });
                if (tool == prepared.tools.end() || !tool_arguments_match_schema(*tool, call.arguments_json)) {
                    throw ApiException({.status=500, .type="server_error", .message="generated arguments failed validation for tool " + call.name, .code="tool_output_invalid"});
                }
            }
            const bool required = prepared.tool_choice.mode == ToolChoiceMode::Required || prepared.tool_choice.mode == ToolChoiceMode::Named;
            if ((required && parsed.tool_calls.empty()) ||
                (prepared.tool_choice.mode == ToolChoiceMode::Named &&
                 (parsed.tool_calls.size() != 1 || parsed.tool_calls.front().name != prepared.tool_choice.name))) {
                throw ApiException({.status=500, .type="server_error", .message="generated tool response violated the requested tool choice", .code="tool_output_invalid"});
            }
        }
        outcome.text           = std::move(parsed.content);
        is_tool_call_response  = parsed.is_tool_call_response;
        if (is_tool_call_response) { outcome.tool_calls = std::move(parsed.tool_calls); }
    }
    // --reasoning-parser reconciles what the frontend already split. `none` folds
    // the span back into the answer rather than dropping it.
    finalize_output_text(outcome, options_.reasoning_format,
        output_sink ? std::optional(output_sink->finish(is_tool_call_response)) : std::nullopt);
    return outcome;
}

void GenerationService::answer_after_thinking_guard(PreparedRequest& prepared, sinfer::GenerationResult& result,
                                                    sinfer::OutputSink* sink,
                                                    const sinfer::CancellationView& cancellation) {
    const std::shared_ptr<ThinkingGuardContinuation> context = prepared.thinking_guard;
    const std::size_t thought = result.generated_token_ids.size();
    const std::size_t used    = thought + thinking_guard_close_.size();
    // Until the answer is under way the reply is what the output limit would have left: the thought alone.
    result.finish_reason = sinfer::FinishReason::OutputLimit;
    if (context == nullptr || used >= static_cast<std::size_t>(std::max(0, prepared.output_budget))) { return; }
    const char* guard_reason =
        context->guard.token_limit != 0 && result.reasoning_tokens >= context->guard.token_limit ? "limit" : "loop";

    std::vector<sinfer::TokenId> tokens = result.generated_token_ids;
    tokens.insert(tokens.end(), thinking_guard_close_.begin(), thinking_guard_close_.end());
    const std::size_t tokens_in_prompt = context->prompt.summary().prompt_tokens + tokens.size();
    sinfer::RequestOptions options             = context->options;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(prepared.output_budget - used);
    sinfer::GenerationHandle answer;
    try {
        answer = engine_->submit(engine_->continue_answer(context->prompt, tokens), std::move(options),
                                 Clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms),
                                 context->adapter);
    } catch (const sinfer::RequestError& error) {
        std::fprintf(stderr, "thinking-guard: the answer after a %zu-token thought was refused (%s); the reply "
                             "ends with the thought\n", thought, error.what());
        return;
    }
    if (sink != nullptr) {
        sink->publish(sinfer::OutputDelta{.channel = sinfer::OutputChannel::Reasoning, .text = thinking_guard_note_});
        if (prepared.inkling_request) {
            // An Inkling-2 stream reads ids: the close the guard inserted is part of the reply it reads.
            sink->publish(sinfer::OutputDelta{.token_ids = thinking_guard_close_});
        }
    }
    std::optional<ContinuationOutputSink> stream;
    if (sink != nullptr) { stream.emplace(*sink); }
    sinfer::GenerationResult answered = answer.wait(stream ? &*stream : nullptr, cancellation);

    // One reply: the thought, the close and the answer, as one generation would have reported them.
    const std::size_t answer_tokens = answered.generated_token_ids.size();
    if (!result.token_logprobs.empty() || !answered.token_logprobs.empty()) {
        const float none = std::numeric_limits<float>::quiet_NaN();
        result.token_logprobs.resize(thought, none);
        result.token_logprobs.insert(result.token_logprobs.end(), thinking_guard_close_.size(), none);
        if (answered.token_logprobs.size() == answer_tokens) {
            result.token_logprobs.insert(result.token_logprobs.end(), answered.token_logprobs.begin(),
                                         answered.token_logprobs.end());
        } else {
            result.token_logprobs.insert(result.token_logprobs.end(), answer_tokens, none);
        }
    }
    // The answer's version runs follow the thought and the close it was continued from.
    for (auto run : answered.lora_versions) {
        run[0] += static_cast<std::uint32_t>(tokens.size());
        if (result.lora_versions.empty() || result.lora_versions.back()[1] != run[1]) {
            result.lora_versions.push_back(run);
        }
    }
    result.generated_token_ids = std::move(tokens);
    result.generated_token_ids.insert(result.generated_token_ids.end(), answered.generated_token_ids.begin(),
                                      answered.generated_token_ids.end());
    result.reasoning += thinking_guard_note_;
    result.reasoning += answered.reasoning;
    result.content += answered.content;
    result.tool_content += answered.tool_content;
    result.reasoning_tokens += static_cast<std::uint32_t>(thinking_guard_close_thought_) + answered.reasoning_tokens;
    // The note is part of the thought; the close token after it is not. thinking_guard_close_thought_ is at least 1
    // here: the guard is armed only when the constructor found a close token and pushed it after the note.
    result.thought_tokens += static_cast<std::uint32_t>(thinking_guard_close_thought_ - 1) + answered.thought_tokens;
    result.finish_reason = answered.finish_reason;
    result.stop_sequence = std::move(answered.stop_sequence);
    result.timings.queue_seconds += answered.timings.queue_seconds;
    result.timings.vision_seconds += answered.timings.vision_seconds;
    result.timings.prefill_seconds += answered.timings.prefill_seconds;
    result.timings.decode_seconds += answered.timings.decode_seconds;
    result.timings.total_seconds += std::max(0.0, answered.timings.total_seconds - answered.timings.prepare_seconds);
    result.speculative.rounds += answered.speculative.rounds;
    result.speculative.drafted_tokens += answered.speculative.drafted_tokens;
    result.speculative.accepted_tokens += answered.speculative.accepted_tokens;
    result.speculative.fallback_steps += answered.speculative.fallback_steps;
    const auto add = [](std::vector<std::uint64_t>& to, const std::vector<std::uint64_t>& from) {
        if (to.size() < from.size()) { to.resize(from.size(), 0); }
        for (std::size_t i = 0; i < from.size(); ++i) { to[i] += from[i]; }
    };
    add(result.speculative.accepted_per_position, answered.speculative.accepted_per_position);
    add(result.speculative.rounds_per_draft_window, answered.speculative.rounds_per_draft_window);
    std::fprintf(stderr,
                 "thinking-guard: closed a %zu-token thought (%s); answer %zu tokens, finish %s, %u of %zu prompt "
                 "tokens reused\n",
                 thought, guard_reason, answer_tokens, finish_reason_wire(result.finish_reason),
                 answered.reused_prompt_tokens, tokens_in_prompt);
}

GenerationOutcome GenerationService::run_parallel(PreparedRequest& prepared, const StreamSink* sink,
    const std::function<bool()>& external_cancelled) {
    auto state = std::move(prepared.parallel_decoding);
    const auto cancelled = [&] {
        return (external_cancelled && external_cancelled()) ||
               (sink && sink->is_cancelled && sink->is_cancelled());
    };
    const auto deadline = prepared.lifetime->deadline;
    const CancellationView cancellation([&] { return cancelled() || Clock::now() >= deadline; });
    const auto check = [&] { check_preparation_control(deadline, cancelled); };
    GenerationOutcome outcome;
    try {
        check();
        const auto warm = prepared.generation.wait(nullptr, cancellation);
        check();
        if (warm.finish_reason == FinishReason::Cancelled)
            throw RequestError(RequestErrorKind::Cancelled, "parallel decoding was cancelled");
        outcome.prompt_tokens = prepared.prompt_tokens;
        outcome.metrics.prefix_cache_hit_tokens = warm.reused_prompt_tokens;
        outcome.metrics.prefix_reuse_path = warm.prefix_reuse_path;
        outcome.metrics.prefill_seconds = warm.timings.prefill_seconds;
        state->options.execution.sampling.temperature = prepared.sampling.temperature;
        CandidateReadout readout = read_candidates(state->plan.queries,
            [&](std::size_t i) {
                auto tokens = state->prefix;
                const auto& suffix = state->plan.queries[i].suffix;
                tokens.insert(tokens.end(), suffix.begin(), suffix.end());
                return engine_->prepare_tokens(std::move(tokens));
            },
            state->options, state->adapter, deadline, cancellation, check, "parallel decoding was cancelled");
        outcome.prompt_tokens += readout.suffix_tokens;
        outcome.metrics.prefill_seconds += readout.prefill_seconds;
        check();
        auto classified = resolve_parallel_plan(state->plan, readout.logits, prepared.sampling.temperature);
        outcome.text = classified.content.dump();
        outcome.completion_tokens = static_cast<int>(engine_->encode_fragment(outcome.text).size());
        if (std::size_t(outcome.completion_tokens) > state->max_tokens)
            throw ApiException({.message="assembled parallel_decoding result exceeds max_tokens", .param="max_tokens"});
        outcome.parallel_decoding_details = nlohmann::json{
            {"fields", classified.fields}, {"temperature", prepared.sampling.temperature}}.dump();
        outcome.finish_reason = FinishReason::StopToken;
        outcome.metrics.prepare_seconds = prepared.prepare_seconds;
        outcome.metrics.total_seconds = std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        outcome.metrics.ttft_seconds = outcome.metrics.total_seconds;
        if (sink && sink->on_content) sink->on_content(outcome.text);
        return outcome;
    } catch (const RequestError& exception) { throw_request_error(exception); }
}

std::size_t GenerationService::candidate_wave_width() const {
    return std::max<std::size_t>(1, std::min<std::size_t>(64, options_.max_concurrency));
}

GenerationService::CandidateReadout GenerationService::read_candidates(
    const std::vector<ParallelQuery>& queries,
    const std::function<sinfer::PreparedPrompt(std::size_t)>& make_prompt,
    const sinfer::RequestOptions& options, const std::shared_ptr<void>& adapter,
    Clock::time_point deadline, const sinfer::CancellationView& cancellation,
    const std::function<void()>& check, const char* cancelled_message) {
    CandidateReadout readout;
    readout.logits.resize(queries.size());
    // Keep work bounded and share the normal scheduler with other requests.
    // A one-lane engine runs the same finite-choice computation serially.
    const auto width = candidate_wave_width();
    std::vector<std::vector<std::size_t>> children(queries.size());
    std::vector<std::size_t> remaining(queries.size());
    std::vector<std::shared_ptr<const GpuPrefixKey>> keys(queries.size());
    std::vector<std::size_t> ready;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const int parent = queries[i].parent;
        if (parent < 0) ready.push_back(i);
        else { children[parent].push_back(i); ++remaining[parent]; }
    }
    for (std::size_t start = 0; start < ready.size();) {
        const auto end = std::min(start + width, ready.size());
        std::vector<PreparedPrompt> prompts;
        std::vector<RequestOptions> batch;
        for (std::size_t j = start; j < end; ++j) {
            check();
            const auto i = ready[j];
            const auto& query = queries[i];
            auto opt = options;
            opt.execution.next_token_candidates = query.candidates;
            if (query.parent >= 0) opt.execution.gpu_prefix = keys[query.parent];
            if (!children[i].empty()) {
                keys[i] = std::make_shared<GpuPrefixKey>();
                opt.execution.save_gpu_prefix = keys[i];
            }
            prompts.push_back(make_prompt(i));
            batch.push_back(std::move(opt));
            const auto parent_suffix = query.parent >= 0 ? queries[query.parent].suffix.size() : 0;
            readout.suffix_tokens += static_cast<int>(query.suffix.size() - parent_suffix);
        }
        const auto batch_started = Clock::now();
        auto pending = engine_->submit_batch(std::move(prompts), std::move(batch), deadline, adapter);
        for (std::size_t j = start; j < end; ++j) {
            const auto i = ready[j];
            const auto result = pending[j - start].wait(nullptr, cancellation);
            check();
            if (result.finish_reason == FinishReason::Cancelled)
                throw RequestError(RequestErrorKind::Cancelled, cancelled_message);
            readout.logits[i] = result.next_token_logits;
            ready.insert(ready.end(), children[i].begin(), children[i].end());
            const auto parent = queries[i].parent;
            if (parent >= 0 && --remaining[parent] == 0) keys[parent].reset();
        }
        // Concurrent rows report overlapping time. Count the wave once.
        readout.prefill_seconds += std::chrono::duration<double>(Clock::now() - batch_started).count();
        start = end;
    }
    return readout;
}

const std::vector<std::string>& GenerationService::decision_codes() {
    std::lock_guard lock(decision_codes_mutex_);
    if (!decision_codes_) {
        decision_codes_ = decision_codebook(
            [&](std::string_view text) { return engine_->encode_fragment(text); },
            [&](TokenId id) {
                const std::array<TokenId, 1> ids{id};
                return engine_->token_texts(std::span<const TokenId>(ids.data(), ids.size())).front();
            });
    }
    return *decision_codes_;
}

DecisionsOutcome GenerationService::decide_system15(const DecisionsRequest& request, const std::string& mode,
                                                    int max_loops, std::function<bool()> is_cancelled) {
    const auto t0 = std::chrono::steady_clock::now();
    const inkling2_decision::Info info = inkling2_decision::info(request.model);
    const auto threshold_it = info.modes.find(mode);
    if (threshold_it == info.modes.end()) {
        ApiError error;
        error.message = "mode must be one of fast, balanced, strict, full";
        error.code    = "invalid_mode";
        error.param   = "mode";
        throw ApiException(std::move(error));
    }
    const int loops = max_loops > 0 ? std::min(max_loops, info.max_loops) : info.max_loops;
    if (!request.images.empty()) {
        ApiError error;
        error.message = "decision adapters read text states only";
        error.code    = "images_not_supported";
        throw ApiException(std::move(error));
    }
    std::vector<TokenId> markers;
    for (const std::string& spelling : info.special_tokens) {
        const std::optional<TokenId> id = engine_->token_id(spelling);
        if (!id) { throw std::runtime_error("decision adapter: the tokenizer has no " + spelling); }
        markers.push_back(*id);
    }
    const auto encode = [this](std::string_view text) { return engine_->encode_fragment(text); };
    const std::vector<TokenId> state = system15_state_tokens(request.state, encode, markers,
                                                             static_cast<std::size_t>(info.max_state_tokens));
    DecisionsOutcome outcome;
    outcome.answers = OrderedJson::object();
    const auto t_prepared = std::chrono::steady_clock::now();
    double run_seconds = 0.0;
    for (const DecisionQuestion& question : request.questions) {
        if (is_cancelled && is_cancelled()) { throw std::runtime_error("cancelled"); }
        const System15Prompt prompt = system15_question_prompt(state, question, encode, markers);
        if (static_cast<std::int32_t>(prompt.ids.size()) > info.max_tokens) {
            ApiError error;
            error.message = "a question's prompt has " + std::to_string(prompt.ids.size()) +
                            " tokens; this decision adapter takes at most " + std::to_string(info.max_tokens);
            error.code    = "context_length_exceeded";
            throw ApiException(std::move(error));
        }
        inkling2_decision::Question q;
        q.ids.assign(prompt.ids.begin(), prompt.ids.end());
        q.decide_idx = prompt.decide_idx;
        q.option_idx = prompt.option_idx;
        inkling2_decision::Result r;
        engine_->with_execution_paused([&] { r = inkling2_decision::run(request.model, q, threshold_it->second, loops); });
        run_seconds += r.seconds;
        OrderedJson answer = resolve_decision_answer(question, r.logits, r.temperature);
        OrderedJson ext    = OrderedJson::object();
        ext["loops_used"]      = r.loops_used;
        ext["confidence"]      = *std::max_element(r.probabilities.begin(), r.probabilities.end());
        ext["halt_score"]      = r.halt_score ? OrderedJson(*r.halt_score) : OrderedJson();
        ext["escalate_prob"]   = r.escalate_prob ? OrderedJson(*r.escalate_prob) : OrderedJson();
        ext["state_drift"]     = r.state_drift;
        const std::size_t best = static_cast<std::size_t>(
            std::max_element(r.probabilities.begin(), r.probabilities.end()) - r.probabilities.begin());
        ext["flipped_from_l1"] = r.loops_used > 1 && r.l1_pred >= 0 && static_cast<std::size_t>(r.l1_pred) != best;
        if (!r.aux.empty()) {
            static const char* kAux[3] = {"needs_multi_hop", "has_ambiguity_or_exception", "needs_calculation"};
            OrderedJson aux = OrderedJson::object();
            for (std::size_t i = 0; i < r.aux.size() && i < 3; ++i) { aux[kAux[i]] = r.aux[i]; }
            ext["aux_probes"] = std::move(aux);
        }
        if (!r.capture.empty()) { ext["capture"] = r.capture; }
        answer["system15"] = std::move(ext);
        outcome.answers[question.name] = std::move(answer);
        outcome.input_tokens += static_cast<int>(prompt.ids.size());
    }
    outcome.output_tokens   = static_cast<int>(request.questions.size());
    const auto t1           = std::chrono::steady_clock::now();
    outcome.prepare_seconds = std::chrono::duration<double>(t_prepared - t0).count();
    outcome.prefill_seconds = run_seconds;
    outcome.total_seconds   = std::chrono::duration<double>(t1 - t0).count();
    return outcome;
}

DecisionsOutcome GenerationService::decide(const DecisionsRequest& request,
                                           std::function<bool()> is_cancelled,
                                           const PreparationGate& before_prepare,
                                           const std::function<void(std::uint32_t, const std::string&)>& on_retry,
                                           const std::function<void(const std::string&)>& on_thinking_retry) {
    if (!engine_->supports_chat()) {
        ApiError error;
        error.message = "this model publishes no chat template, which is what a base model "
                        "looks like; decisions need one";
        error.code    = "chat_not_supported";
        throw ApiException(std::move(error));
    }
    if (!request.images.empty() && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    // Thinking off, spelled the way the chat endpoint spells it, so a template that cannot
    // be told is refused by the same rule. Every question is a fresh two-turn chat.
    GenerationRequest shape;
    shape.model           = request.model;
    shape.lora_adapter    = request.lora_adapter;
    shape.enable_thinking = false;
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(shape, options_, prompt_capabilities_);
    DecisionsOutcome outcome;
    const auto lifetime = begin_request(is_cancelled, before_prepare);
    const auto deadline = lifetime->deadline;
    const auto cancelled = [&] { return is_cancelled && is_cancelled(); };
    const CancellationView cancellation([&] { return cancelled() || Clock::now() >= deadline; });
    const auto check = [&] { check_preparation_control(deadline, is_cancelled); };
    try {
        auto adapter = lora_slots_.acquire(request.lora_adapter, deadline, is_cancelled);
        const PreparationControl control{
            .deadline = deadline, .cancellation = CancellationView(is_cancelled)};
        // Media are acquired once and handed to every question's prompt in order.
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, sinfer::kMaximumPromptMediaBytes);
        std::vector<sinfer::OwnedMedia> media;
        for (const ContentPart& part : request.images) {
            media.push_back(acquire_media(part, deadline, is_cancelled, remaining_media_bytes));
        }
        check();
        // `as` is the template's switches (thinking off for every v1 prompt; on for a thinking
        // prompt), `with` the preparation's deadline and cancellation.
        const auto prepare_chat_as = [&](const ResolvedPromptSemantics& as, const PreparationControl& with,
                                         std::string_view system, std::string user_text) {
            GenerationRequest turns = shape;
            ChatTurn system_turn;
            system_turn.role = ChatRole::System;
            system_turn.content.push_back(ContentPart{ContentKind::Text, std::string(system), "text"});
            ChatTurn user_turn;
            user_turn.role = ChatRole::User;
            for (const ContentPart& part : request.images) { user_turn.content.push_back(part); }
            user_turn.content.push_back(ContentPart{ContentKind::Text, std::move(user_text), "text"});
            turns.messages = {std::move(system_turn), std::move(user_turn)};
            std::size_t next_media = 0;
            sinfer::PromptInput input = to_prompt_input(
                turns, as, [&](const ContentPart&) { return media.at(next_media++); });
            return engine_->prepare(std::move(input), with);
        };
        const auto prepare_chat = [&](std::string_view system, std::string user_text) {
            return prepare_chat_as(semantics, control, system, std::move(user_text));
        };
        // The rendered text is read back from the ids (special tokens decode to their own
        // text, so this is the template's output); re-encoding it must give the ids back,
        // which is what makes "this text plus a label" the in-context tokenisation.
        const auto decode = [&](const std::vector<TokenId>& ids) {
            std::string text;
            for (const std::string& piece : engine_->token_texts(std::span<const TokenId>(ids))) {
                text += piece;
            }
            return text;
        };
        const auto encode = [&](std::string_view text) {
            return engine_->prepare_text(text, false).token_ids();
        };

        // One rendering of the state per system prompt, split at the question boundary
        // exactly as the reference does: everything before it is that variant's prefix.
        struct Variant {
            bool ready = false;
            std::string before;
            std::string after;
            std::vector<TokenId> prefix;
        };
        std::array<Variant, 2> variants;
        const auto variant_for = [&](bool extended) -> const Variant& {
            Variant& variant = variants[extended ? 1 : 0];
            if (variant.ready) { return variant; }
            const auto marked = prepare_chat(
                extended ? kDecisionExtendedSystemPrompt : kDecisionSystemPrompt,
                request.state_text + decision_boundary_marker());
            const std::string text    = decode(marked.token_ids());
            const std::string& marker = decision_boundary_marker();
            const auto at             = text.find(marker);
            if (at == std::string::npos || text.find(marker, at + marker.size()) != std::string::npos) {
                refuse("the chat template did not preserve the question boundary", "state",
                       "decisions_template_boundary");
            }
            variant.before = text.substr(0, at);
            variant.after  = text.substr(at + marker.size());
            variant.prefix = encode(variant.before);
            variant.ready  = true;
            return variant;
        };
        const bool any_extended = std::any_of(request.questions.begin(), request.questions.end(),
            [](const DecisionQuestion& question) { return question.extended(); });
        static const std::vector<std::string> no_codes;
        const std::vector<std::string>& codebook = any_extended ? decision_codes() : no_codes;

        struct Item {
            std::vector<TokenId> ids;
            std::vector<TokenId> candidates;
            const Variant* variant = nullptr;
            sinfer::PreparedPrompt prompt;
            // The rendering the prompt was prepared from: an attempt after the first prepares
            // it again, since the first attempt's engine consumed the prompt.
            std::string system;
            std::string user;
        };
        const bool with_images = !request.images.empty();
        const std::size_t max_context = engine_->options().max_context;
        // One readout row: the question's prompt, rendered and checked. `quoted` names it in a
        // refusal: `'name'` for a question as sent, with a note for its mirrored reading.
        const auto make_item = [&](const DecisionQuestion& question, const std::string& quoted) {
            const RenderedDecisionQuestion rendered = render_decision_question(question, codebook);
            const Variant& variant = variant_for(rendered.extended);
            sinfer::PreparedPrompt prompt = prepare_chat(rendered.system, request.state_text + rendered.branch);
            Item item;
            item.ids     = prompt.token_ids();
            item.variant = &variant;
            item.system  = std::string(rendered.system);
            item.user    = request.state_text + rendered.branch;
            if (item.ids.size() + 1 > max_context) {
                throw ApiException(ApiError{.status = 400,
                    .message = "question " + quoted + " renders to " + std::to_string(item.ids.size()) +
                               " tokens; with its answer that exceeds the model context of " + std::to_string(max_context),
                    .param = "questions", .code = "context_length_exceeded"});
            }
            const std::string text = decode(item.ids);
            if (encode(text) != item.ids) {
                refuse("question " + quoted + " renders to text that does not re-tokenise to the same ids, "
                       "so its option labels cannot be verified in context", "questions",
                       "decisions_tokenizer_roundtrip");
            }
            if (text != variant.before + rendered.branch + variant.after) {
                refuse("the chat template did not render question " + quoted +
                       " as a continuation of the shared state", "questions", "decisions_template_boundary");
            }
            std::set<TokenId> seen;
            for (const std::string& label : rendered.labels) {
                const std::vector<TokenId> appended = encode(text + label);
                if (appended.size() != item.ids.size() + 1 ||
                    !std::equal(item.ids.begin(), item.ids.end(), appended.begin())) {
                    refuse("label '" + label + "' of question " + quoted +
                           " is not a single continuation token for this template", "questions",
                           "decisions_label_tokenization");
                }
                if (!seen.insert(appended.back()).second) {
                    refuse("option labels of question " + quoted + " share a token", "questions",
                           "decisions_label_tokenization");
                }
                item.candidates.push_back(appended.back());
            }
            item.prompt = std::move(prompt);
            return item;
        };
        // Option-order averaging (decisions_schema.h): the mirrored readings come after every
        // question's own, in `decision_mirrored_questions` order, which is how the rows are paired
        // again after the readout. With it off there are none and the rows are v1's.
        const std::vector<std::size_t> mirrored =
            request.order_averaging ? decision_mirrored_questions(request) : std::vector<std::size_t>{};
        std::vector<Item> items;
        items.reserve(request.questions.size() + mirrored.size());
        for (const DecisionQuestion& question : request.questions) {
            check();
            items.push_back(make_item(question, "'" + question.name + "'"));
        }
        for (const std::size_t i : mirrored) {
            check();
            items.push_back(make_item(decision_mirrored_question(request.questions[i]),
                                      "'" + request.questions[i].name + "' (options reversed)"));
        }
        // The question a readout row answers, for the messages below.
        const auto row_name = [&](std::size_t row) {
            return row < request.questions.size()
                       ? request.questions[row].name
                       : request.questions[mirrored[row - request.questions.size()]].name + " (options reversed)";
        };

        // Thinking (decisions_thinking.h): what thinking needs of this model and request is
        // checked here, before any GPU work, so a request that cannot think is refused rather
        // than answered in one pass. With thinking off none of it runs.
        struct ThinkingSetup {
            ResolvedPromptSemantics semantics;
            TokenId close = -1;
            std::vector<TokenId> separator;
            /// The option letters as the model writes them after the close token: A, B, ..
            std::vector<TokenId> letters;
        };
        std::optional<ThinkingSetup> thinking;
        if (request.thinking) {
            if (!prompt_capabilities_.enable_thinking) {
                refuse("this model's chat template has no thinking switch, so it cannot think here",
                       "thinking", "decisions_thinking_not_supported");
            }
            // The close token and the letters after it, in context: the first question's prompt
            // text followed by the marker must tokenise to that prompt's ids and the marker's one
            // token, and the marker followed by each letter to that and the letter's one token.
            // What comes before a special token cannot change how the text after it tokenises, so
            // this holds after every thought.
            const std::vector<TokenId>& ids = items.front().ids;
            const std::string text          = decode(ids);
            const std::string close_text = engine_->reasoning_close();
            if (close_text != kDecisionThinkingClose && close_text != "</think>") {
                refuse("this model's reasoning format is not supported by decisions thinking",
                       "thinking", "decisions_thinking_not_supported");
            }
            const std::vector<TokenId> closed = encode(text + close_text);
            if (closed.size() != ids.size() + 1 || !std::equal(ids.begin(), ids.end(), closed.begin()) ||
                decode({closed.back()}) != close_text) {
                refuse("this model's tokenizer has no single '" + close_text +
                           "' token to close a thought with, so it cannot think here",
                       "thinking", "decisions_thinking_not_supported");
            }
            ThinkingSetup setup;
            setup.close = closed.back();
            // Qwen's assistant answer starts after a blank line following </think>.
            // Gemma's calibrated readout remains immediately after <channel|>.
            const std::string separator = close_text == "</think>" ? "\n\n" : "";
            const auto answer_prefix = encode(text + close_text + separator);
            if (answer_prefix.size() < closed.size() || !std::equal(closed.begin(), closed.end(), answer_prefix.begin())) {
                refuse("this model cannot tokenize the reasoning answer boundary",
                       "thinking", "decisions_thinking_not_supported");
            }
            setup.separator.assign(answer_prefix.begin() + static_cast<std::ptrdiff_t>(closed.size()), answer_prefix.end());
            std::size_t letters = 0;
            for (const DecisionQuestion& question : request.questions) {
                if (!question.extended()) { letters = std::max(letters, question.option_count()); }
            }
            std::set<TokenId> seen;
            for (std::size_t i = 0; i < letters; ++i) {
                const std::string label(1, static_cast<char>('A' + i));
                const std::vector<TokenId> appended = encode(text + close_text + separator + label);
                if (appended.size() != answer_prefix.size() + 1 ||
                    !std::equal(answer_prefix.begin(), answer_prefix.end(), appended.begin()) ||
                    !seen.insert(appended.back()).second) {
                    refuse("option letter '" + label + "' is not a single token after '" + close_text +
                               "' for this model, so it cannot think here",
                           "thinking", "decisions_thinking_not_supported");
                }
                setup.letters.push_back(appended.back());
            }
            // The template's thinking switch on, spelled as the chat endpoint spells
            // `chat_template_kwargs.enable_thinking: true`, which is how the reference asked.
            GenerationRequest thinking_shape = shape;
            thinking_shape.enable_thinking   = true;
            setup.semantics = resolve_prompt_semantics(thinking_shape, options_, prompt_capabilities_);
            thinking        = std::move(setup);
        }
        outcome.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - lifetime->started).count();

        // The queue places the decision will need are taken before any GPU work (#14): as many as
        // it ever has in the queue at once -- its shared prefix alone, then its questions in waves
        // (read_candidates) -- and each finished submission hands its place to the next. A busy
        // queue makes the decision wait for them here, until its deadline (then 503), rather than
        // refuse its questions after its shared prefix has run on the GPU. Only the client going
        // away cuts the wait short; the deadline is reserve's own. A mirrored reading
        // (order averaging) is a readout row like a question's own, so it is counted too.
        const auto places = static_cast<std::uint32_t>(std::max<std::size_t>(
            1, std::min(items.size(), candidate_wave_width())));
        const auto reservation = in_engine([&] {
            return engine_->reserve_submissions(places, deadline, CancellationView(is_cancelled));
        });

        // The readout ignores sampling; keep it neutral anyway so nothing else is asked of
        // the round than the candidate logits.
        sinfer::RequestOptions base;
        base.execution.requested_output_tokens = 1;
        base.execution.cache_prompt            = false;
        base.execution.allow_prefix_reuse      = false;
        base.execution.lora_slot               = adapter.slot;
        base.execution.sampling.temperature    = 1.0F;
        base.execution.sampling.top_k          = 0;
        base.execution.sampling.top_p          = 1.0F;
        base.execution.sampling.min_p          = 0.0F;
        base.execution.sampling.presence_penalty   = 0.0F;
        base.execution.sampling.frequency_penalty  = 0.0F;
        base.execution.sampling.repetition_penalty = 1.0F;
        base.output.structured                 = true;
        base.execution.reservation             = reservation;

        std::vector<ParallelQuery> queries;
        queries.reserve(items.size());
        std::vector<TokenId> prefix;
        std::size_t shared = 0;
        // The runtime keeps saved GPU prefix states for text prompts only, so an image request
        // shares nothing on the GPU; its questions run as their own prompts below.
        if (!with_images) {
            std::vector<std::vector<TokenId>> prefixes;
            std::vector<std::vector<TokenId>> full;
            for (const Item& item : items) {
                prefixes.push_back(item.variant->prefix);
                full.push_back(item.ids);
            }
            shared = decision_shared_prefix(prefixes, full);
            if (shared == 0) {
                refuse("the chat template yielded an empty shared prefix", "questions", "decisions_shared_prefix");
            }
            // The prefill floor (kDecisionMinPrefillTokens): give tokens back until each suffix
            // is at least that long, and share nothing when the prefix itself would be shorter.
            std::vector<std::size_t> lengths;
            for (const Item& item : items) { lengths.push_back(item.ids.size()); }
            shared = decision_shared_prefix_floor(shared, lengths);
            // One question has nothing to share with; the warm step would only cost. That holds
            // for a question and its mirrored reading (order averaging) too: two whole prompts in
            // one wave, rather than a serial warm step whose prefix may be little more than the
            // system prompt when the state is short and the question long.
            if (request.questions.size() == 1) { shared = 0; }
        }
        if (shared == 0) {
            // Each question is the full prompt a plain request would be, prefilled whole, with
            // the engine's prefix cache off so no earlier prompt can shorten the step.
            for (Item& item : items) {
                queries.push_back(ParallelQuery{.parent = -1, .suffix = item.ids, .candidates = item.candidates});
            }
        } else {
            prefix.assign(items.front().ids.begin(), items.front().ids.begin() + static_cast<std::ptrdiff_t>(shared));
            for (Item& item : items) {
                queries.push_back(ParallelQuery{.parent = -1,
                    .suffix = std::vector<TokenId>(item.ids.begin() + static_cast<std::ptrdiff_t>(shared), item.ids.end()),
                    .candidates = item.candidates});
            }
        }

        // One attempt runs the whole request on the GPU: the shared prefix (when there is one)
        // is prefilled and saved under a key of its own, and every question is read on it. A
        // model can return non-finite option logits for a row that is finite on another run
        // (2026-09-25: about one request per GPU-hour on RTX PRO 6000 servers, each fine when
        // sent again), so a failed attempt is run again, up to --decision-attempts in all.
        // Nothing of a failed attempt is reused: its prefix key is dropped with the attempt,
        // which releases the saved state and its KV pages before the next warm step is
        // planned, and the prompts are prepared again. The questions of every attempt are
        // prefilled with the prefix cache off, as the first attempt's are.
        const std::uint32_t attempts = std::max<std::uint32_t>(1, options_.decision_attempts);
        CandidateReadout readout;
        std::uint32_t attempt = 1;
        for (;; ++attempt) {
            sinfer::RequestOptions attempt_base = base;
            std::shared_ptr<GpuPrefixKey> key;
            std::function<sinfer::PreparedPrompt(std::size_t)> make_prompt;
            if (shared == 0) {
                make_prompt = [&](std::size_t i) {
                    if (attempt == 1) { return std::move(items[i].prompt); }
                    sinfer::PreparedPrompt prompt = prepare_chat(items[i].system, items[i].user);
                    if (prompt.token_ids() != items[i].ids) {
                        throw std::logic_error("a decisions question prepared again rendered to other tokens");
                    }
                    return prompt;
                };
            } else {
                // Prefill the shared prefix once and keep its GPU state; every question then
                // extends that state with its own suffix, exactly as parallel decoding does.
                key = std::make_shared<GpuPrefixKey>();
                sinfer::RequestOptions warm_options    = base;
                warm_options.execution.save_gpu_prefix = key;
                check();
                auto warm_prompt = engine_->prepare_tokens(prefix);
                auto warm = in_engine([&] {
                    return engine_->submit(std::move(warm_prompt), std::move(warm_options), deadline,
                                           adapter.lifetime);
                });
                const auto warm_result = in_engine([&] { return warm.wait(nullptr, cancellation); });
                check();
                if (warm_result.finish_reason == FinishReason::Cancelled) {
                    throw RequestError(RequestErrorKind::Cancelled, "decisions were cancelled");
                }
                outcome.prefill_seconds += warm_result.timings.prefill_seconds;
                attempt_base.execution.gpu_prefix         = key;
                attempt_base.execution.allow_prefix_reuse = true;
                make_prompt = [&](std::size_t i) {
                    auto tokens = prefix;
                    tokens.insert(tokens.end(), queries[i].suffix.begin(), queries[i].suffix.end());
                    return engine_->prepare_tokens(std::move(tokens));
                };
            }
            // `make_prompt` runs inside this: the tokens it hands the engine are this endpoint's
            // own rendering, not the caller's, so a refusal of them is a service fault too.
            readout = in_engine([&] {
                return read_candidates(queries, make_prompt, attempt_base, adapter.lifetime, deadline,
                                       cancellation, check, "decisions were cancelled");
            });
            check();
            outcome.prefill_seconds += readout.prefill_seconds;
            std::vector<std::size_t> nonfinite;
            for (std::size_t i = 0; i < readout.logits.size(); ++i) {
                if (std::any_of(readout.logits[i].begin(), readout.logits[i].end(),
                                [](float value) { return !std::isfinite(value); })) {
                    nonfinite.push_back(i);
                }
            }
            if (nonfinite.empty() || attempt >= attempts) { break; }
            if (on_retry) {
                std::string names;
                for (std::size_t k = 0; k < nonfinite.size() && k < 8; ++k) {
                    const std::string name = row_name(nonfinite[k]);
                    names += (k == 0 ? "" : ",") + (name.size() > 64 ? name.substr(0, 64) + "..." : name);
                }
                if (nonfinite.size() > 8) { names += ",..."; }
                on_retry(attempt + 1, "decisions attempt " + std::to_string(attempt) + " of " +
                                          std::to_string(attempts) + " returned non-finite logits for " +
                                          std::to_string(nonfinite.size()) + " of " +
                                          std::to_string(readout.logits.size()) +
                                          (mirrored.empty() ? " questions (" : " readings (") + names +
                                          "); running the request again from scratch");
            }
            // The attempt's key, options and prompts go out of scope here, before the next
            // attempt submits anything.
        }
        outcome.attempts             = attempt;
        outcome.shared_prefix_tokens = shared;
        outcome.input_tokens  = static_cast<int>(outcome.shared_prefix_tokens) + readout.suffix_tokens;
        outcome.output_tokens = static_cast<int>(request.questions.size());
        // Option-order averaging: each question that was also read mirrored is answered from the
        // mean of its two readings' distributions (decision_order_averaged_rows), which leaves one
        // row per question again. With it off nothing here runs and the rows are v1's.
        if (request.order_averaging) {
            readout.logits = decision_order_averaged_rows(request, std::move(readout.logits));
        }
        // Both routes above -- whole prompts, or suffixes on the shared GPU prefix -- and both
        // label schemes -- letters, or codebook codes past 26 options -- end in the same raw
        // candidate logits, one row per question. The server's calibration temperature is
        // applied here, once per row, and nowhere else.
        outcome.answers =
            resolve_decision_answers(request, readout.logits, options_.decision_temperature);

        // Thinking (decisions_thinking.h). Everything above is v1 and ran as it always does; each
        // question the gate lets through is now asked again with a thought.
        if (thinking) {
            struct Thinker {
                std::size_t question = 0;
                std::vector<TokenId> prompt;
                sinfer::PreparedPrompt prepared;
                std::size_t budget = 0;
                DecisionThought thought;
                std::vector<float> logits;
            };
            // A thought takes as long as it takes: like a chat generation it is bounded by the
            // client alone, not by the queue deadline the one-pass readout ran under. Every
            // preparation and submission below still gets the usual deadline for its own wait.
            const auto pending_timeout = std::chrono::milliseconds(options_.pending_timeout_ms);
            const auto check_client    = [&] {
                if (cancelled()) { throw_preparation_cancelled(); }
            };
            std::vector<Thinker> thinkers;
            for (std::size_t i = 0; i < request.questions.size(); ++i) {
                const DecisionQuestion& question = request.questions[i];
                const double confidence = decision_onepass_confidence(outcome.answers.at(question.name));
                if (!decision_should_think(question, confidence)) { continue; }
                check_client();
                const DecisionChat chat = decision_thinking_chat(request, question);
                const PreparationControl thinking_control{
                    .deadline = Clock::now() + pending_timeout, .cancellation = CancellationView(is_cancelled)};
                Thinker thinker;
                thinker.question = i;
                thinker.prepared = prepare_chat_as(thinking->semantics, thinking_control, chat.system, chat.user);
                thinker.prompt = thinker.prepared.token_ids();
                const auto budget = decision_thinking_budget(kDecisionThinkingBudget, thinker.prompt.size(), max_context,
                                                              1 + thinking->separator.size());
                // Not even an empty thought fits the context: the one-pass answer stands.
                if (!budget) { continue; }
                thinker.budget = *budget;
                thinkers.push_back(std::move(thinker));
            }

            // Greedy, as the reference; the close token ends a thought, and so does any stop
            // token of the model's own. Everything else is the readouts' neutral options (no
            // prefix cache, no sampling filters or penalties), which ignore sampling.
            sinfer::RequestOptions generation   = base;
            generation.execution.sampling.temperature = 0.0F;
            generation.stop.token_ids           = {thinking->close};
            generation.stop.include_model_defaults = true;
            const CancellationView client([&] { return cancelled(); });
            const std::size_t width = candidate_wave_width();
            std::vector<std::size_t> pending(thinkers.size());
            std::iota(pending.begin(), pending.end(), std::size_t{0});
            std::uint32_t round = 0;
            while (!pending.empty()) {
                ++round;
                // 1. The thoughts, a wave at a time.
                const auto generation_started = Clock::now();
                for (std::size_t start = 0; start < pending.size(); start += width) {
                    const std::size_t end = std::min(start + width, pending.size());
                    std::vector<sinfer::PreparedPrompt> prompts;
                    std::vector<sinfer::RequestOptions> rows;
                    for (std::size_t j = start; j < end; ++j) {
                        check_client();
                        const Thinker& thinker = thinkers[pending[j]];
                        prompts.push_back(engine_->continue_prompt(thinker.prepared));
                        sinfer::RequestOptions row = generation;
                        row.execution.requested_output_tokens = decision_thinking_generation_limit(thinker.budget);
                        rows.push_back(std::move(row));
                    }
                    auto handles = in_engine([&] {
                        return engine_->submit_batch(std::move(prompts), std::move(rows),
                                                     Clock::now() + pending_timeout, adapter.lifetime);
                    });
                    for (std::size_t j = start; j < end; ++j) {
                        const auto result = in_engine([&] { return handles[j - start].wait(nullptr, client); });
                        check_client();
                        if (result.finish_reason == FinishReason::Cancelled) {
                            throw RequestError(RequestErrorKind::Cancelled, "decisions were cancelled");
                        }
                        Thinker& thinker = thinkers[pending[j]];
                        thinker.thought  = decision_thought(result.generated_token_ids, thinking->close, thinker.budget);
                    }
                }
                outcome.decode_seconds += std::chrono::duration<double>(Clock::now() - generation_started).count();

                // 2. The readouts: each thought's prompt, thought and close token prefilled whole,
                //    the option letters read at the next position, as a one-pass readout is.
                std::vector<ParallelQuery> thought_queries;
                for (const std::size_t k : pending) {
                    const Thinker& thinker = thinkers[k];
                    const std::size_t options = request.questions[thinker.question].option_count();
                    thought_queries.push_back(ParallelQuery{
                        .parent     = -1,
                        .suffix     = decision_thinking_readout({}, thinker.thought, thinking->close, thinking->separator),
                        .candidates = std::vector<TokenId>(thinking->letters.begin(),
                                                           thinking->letters.begin() + static_cast<std::ptrdiff_t>(options))});
                }
                const auto readout_deadline = Clock::now() + pending_timeout;
                const CancellationView readout_cancellation(
                    [&] { return cancelled() || Clock::now() >= readout_deadline; });
                CandidateReadout thought_readout = in_engine([&] {
                    return read_candidates(
                        thought_queries,
                        [&](std::size_t k) {
                            return engine_->continue_prompt(thinkers[pending[k]].prepared, thought_queries[k].suffix);
                        }, base,
                        adapter.lifetime, readout_deadline, readout_cancellation,
                        [&] { check_preparation_control(readout_deadline, is_cancelled); }, "decisions were cancelled");
                });
                check_client();
                outcome.prefill_seconds += thought_readout.prefill_seconds;
                std::vector<std::size_t> nonfinite;
                for (std::size_t k = 0; k < pending.size(); ++k) {
                    Thinker& thinker = thinkers[pending[k]];
                    thinker.logits   = std::move(thought_readout.logits[k]);
                    if (std::any_of(thinker.logits.begin(), thinker.logits.end(),
                                    [](float value) { return !std::isfinite(value); })) {
                        nonfinite.push_back(pending[k]);
                    }
                }
                // After the last round a non-finite row is left for the answer to refuse (HTTP
                // 500, "model returned non-finite logits"), as a one-pass readout's is.
                if (nonfinite.empty() || round >= attempts) { break; }
                if (on_thinking_retry) {
                    std::string names;
                    for (std::size_t k = 0; k < nonfinite.size() && k < 8; ++k) {
                        const std::string& name = request.questions[thinkers[nonfinite[k]].question].name;
                        names += (k == 0 ? "" : ",") + (name.size() > 64 ? name.substr(0, 64) + "..." : name);
                    }
                    if (nonfinite.size() > 8) { names += ",..."; }
                    on_thinking_retry("decisions thinking round " + std::to_string(round) + " of " +
                                      std::to_string(attempts) + " returned non-finite logits for " +
                                      std::to_string(nonfinite.size()) + " of " + std::to_string(pending.size()) +
                                      " thinking questions (" + names + "); thinking again from scratch for those");
                }
                pending = std::move(nonfinite);
            }

            // 3. The answers: each thinking readout through v1's arithmetic at the server's
            //    calibration temperature, with the one-pass answer kept inside it.
            for (Thinker& thinker : thinkers) {
                const DecisionQuestion& question = request.questions[thinker.question];
                OrderedJson onepass              = std::move(outcome.answers.at(question.name));
                outcome.answers[question.name] =
                    decision_thinking_answer(question, thinker.logits, options_.decision_temperature, thinker.thought,
                                             std::move(onepass));
                const auto thought_tokens = static_cast<int>(thinker.thought.tokens.size());
                outcome.reasoning_tokens += thought_tokens;
                outcome.output_tokens += thought_tokens + 1;
                outcome.input_tokens += static_cast<int>(2 * thinker.prompt.size() + thinking->separator.size()) + thought_tokens + 1;
            }
            outcome.thinking_questions = thinkers.size();
            outcome.thinking_attempts  = round;
        }
        outcome.total_seconds =
            std::chrono::duration<double>(Clock::now() - lifetime->started).count();
        return outcome;
    } catch (const ApiException&) { throw; } catch (const sinfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        // Preparation only: everything the engine answers with goes through `in_engine` above,
        // which has already classified it. Media acquisition raises its own ApiException. What
        // is left is the chat template or the tokenizer refusing what the caller sent, which is
        // theirs -- so this keeps the 400 it has always had.
        throw_decisions_fault(
            classify_decisions_fault(exception, DecisionsFaultStage::Preparation));
    }
}

std::vector<sinfer::TokenId> GenerationService::tokenize(const GenerationRequest& request,
    std::function<bool()> is_cancelled, const PreparationGate& before_prepare) {
    validate_token_media(request);
    const auto lifetime = begin_request(is_cancelled, before_prepare);
    try {
        std::vector<sinfer::TokenId> ids;
        if (!request.prompt_token_ids.empty()) {
            ids = request.prompt_token_ids;
        } else if (request.raw_prompt.has_value()) {
            ids = engine_->prepare_text(*request.raw_prompt).token_ids();
        } else {
            const auto semantics = resolve_prompt_semantics(request, options_, prompt_capabilities_);
            std::size_t remaining_media_bytes =
                std::min(options_.max_request_bytes, sinfer::kMaximumPromptMediaBytes);
            auto input = to_prompt_input(
                request, semantics,
                [&](const ContentPart& part) {
                    return acquire_media(part, lifetime->deadline, is_cancelled, remaining_media_bytes);
                },
                system_prompt_append());
            ids = engine_->prepare(std::move(input), PreparationControl{
                .deadline = lifetime->deadline, .cancellation = CancellationView(is_cancelled),
                .prefix_cache_scope = request.prefix_cache_scope}).token_ids();
        }
        check_preparation_control(lifetime->deadline, is_cancelled);
        return ids;
    } catch (const ApiException&) { throw; } catch (const sinfer::RequestError& error) {
        throw_request_error(error);
    } catch (const std::invalid_argument& error) { throw_invalid_input(error); }
}

std::vector<std::string> GenerationService::token_texts(const std::vector<sinfer::TokenId>& ids) {
    if (ids.empty()) { return {}; }
    return engine_->token_texts(std::span<const sinfer::TokenId>(ids.data(), ids.size()));
}

std::uint32_t GenerationService::max_context() const {
    // The configured ceiling, not `memory_summary()`: that call takes the engine's
    // execution lock, and a tokenize request must not queue behind a round.
    return engine_->options().max_context;
}

bool GenerationService::any_lora_bindings() const {
    ops::LoraStoreSet& stores = engine_->lora_stores();
    for (int device : stores.devices()) {
        const ops::LoraStore* store = stores.peek(device);
        if (store != nullptr && store->has_bindings()) { return true; }
    }
    return false;
}

void GenerationService::clear_lora_slot_everywhere(std::int32_t slot) {
    ops::LoraStoreSet& stores = engine_->lora_stores();
    for (int device : stores.devices()) {
        if (ops::LoraStore* store = stores.peek(device); store != nullptr) {
            store->clear_slot(slot);
        }
    }
}

std::string GenerationService::load_lora_adapter(const std::string& name, const std::string& path,
                                                 const LoraLoadOptions& load) {
    if (!options_.borrowed_weights.empty()) {
        throw std::invalid_argument("shared GRPO adapters are published by the trainer");
    }
    if (!options_.enable_lora) {
        throw std::invalid_argument("the server was started without --enable-lora");
    }
    // Every upload below writes this engine's device memory from the caller's
    // thread, which is an HTTP handler and has bound no device of its own. Without
    // this the copies and the scrub resolve against whatever device that thread
    // was on, and an engine on any device but the first dies on the first load.
    const ScopedDevice on_engine_device(engine_->device());
    ops::LoraStoreSet& stores      = engine_->lora_stores();
    const std::vector<int> devices = stores.devices();
    if (!any_lora_bindings()) {
        throw std::invalid_argument("this target does not apply adapters");
    }
    // The banks live in the engine's sleepable estate now, so uploading into a
    // slept model would write into unmapped memory.
    if (engine_->is_sleeping()) {
        throw std::invalid_argument(
            "the model is asleep; wake it (POST /wake_up, or send it a request) before loading "
            "an adapter");
    }
    // Parse and validate outside the lock -- reading safetensors can take a
    // moment and requests resolving names must not wait on it.
    LoraRegistry registry;
    registry.load({{name, path}}, options_.max_lora_rank);
    const auto& adapters = registry.adapters();
    const auto found     = adapters.find(name);
    if (found == adapters.end()) {
        throw std::invalid_argument("adapter '" + name + "' did not load");
    }
    std::vector<std::string> skipped;
    auto payloads = LoraRegistry::read_payloads(found->second, skipped);
    const auto kv_identity = adapter_kv_identity(payloads);
    if (!skipped.empty()) {
        throw std::invalid_argument("module '" + skipped.front() +
                                    "' is unsupported for serving adapters. Merge the adapter into its base checkpoint "
                        "with `surogate merge`, then convert and serve the merged checkpoint.");
    }

    // The Marlin MoE route (--moe-route marlin) applies routed and shared expert deltas only.
    if (ops::sparse_moe_route() == ops::SparseMoeRoute::Marlin) {
        for (const auto& payload : payloads) {
            const std::string& m = payload.module;
            if (m == "mlp.gate" || m == "mlp.shared_expert_gate" || m == "router.proj" ||
                m == "feed_forward.router" || m == "feed_forward.gate") {
                throw std::invalid_argument("adapter '" + name + "': module '" + m +
                                            "' adapts the router, which --moe-route marlin does not serve");
            }
        }
    }
    // Validate every module before draining requests or changing a live adapter.
    // An incompatible replacement leaves the current policy untouched.
    for (const auto& payload : payloads) {
        bool applicable = false;
        for (int device : devices) {
            const ops::LoraStore* store = stores.peek(device);
            if (store == nullptr || !store->covers_layer(payload.layer)) { continue; }
            store->validate_module(payload.layer, payload.module, payload.a, payload.b,
                                   payload.rank, payload.in_dim, payload.out_dim, payload.scale);
            applicable = true;
        }
        if (!applicable) {
            throw std::invalid_argument("adapter '" + name + "': module '" + payload.module +
                "' names a layer absent from this model. Check that the adapter matches the base model and enable --vision "
                "for vision adapters. For unsupported serving modules, use `surogate merge`, then convert and serve the merged checkpoint.");
        }
    }
    {
        // DoRA normalization reads base weights; saved full matrices join the sleep estate.
        // Keep both mapped while staging, without holding this lock during request draining.
        std::lock_guard memory_lock(adapter_memory_mutex_);
        if (engine_->is_sleeping()) {
            throw std::invalid_argument("the model is asleep; wake it before loading an adapter");
        }
        for (int device : devices) {
            if (const auto* store = stores.peek(device)) { store->validate_payloads(payloads); }
        }
    }
    const bool loaded       = lora_slots_.find(name) >= 0;
    const auto next_version = [&](std::int32_t slot) {
        if (load.version) { return *load.version; }
        const ops::LoraStore* store = devices.empty() ? nullptr : stores.peek(devices.front());
        return loaded && store != nullptr ? store->slot_version(slot) + 1U : 1U;
    };
    if (load.in_place.value_or(options_.lora_swap_in_place) && loaded) {
        // In place: nothing waits for the adapter's requests. Stage every store's image while the
        // engine serves, then copy them in at one round boundary.
        auto swap       = lora_slots_.swap(name, adapter_update_deadline(options_));
        const auto slot = swap.slot();
        const auto t0   = std::chrono::steady_clock::now();
        std::vector<std::pair<ops::LoraStore*, std::unique_ptr<ops::LoraStore::StagedSlot>>> staged;
        std::size_t staged_bytes = 0;
        for (int device : devices) {
            ops::LoraStore* store = stores.peek(device);
            if (store == nullptr || !store->has_bindings()) { continue; }
            const ScopedDevice on_store(store->device() >= 0 ? store->device() : device);
            staged.emplace_back(store, store->stage_slot(slot, payloads));
            staged_bytes += staged.back().second->bytes();
        }
        const double staging_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const std::uint32_t version = next_version(slot);
        std::lock_guard memory_lock(adapter_memory_mutex_);
        if (engine_->is_sleeping()) {
            throw std::invalid_argument("the model is asleep; wake it before loading an adapter");
        }
        const double paused = engine_->with_execution_paused([&] {
            for (auto& [store, image] : staged) {
                store->commit_staged(*image);
                store->set_slot_identity(slot, kv_identity);
                store->set_slot_version(slot, version);
            }
        });
        // Requests in flight carry on under the new adapter (lora_versions records where). No
        // prefix computed before the swap is reused: commit_staged moved the slot's KV
        // generation, and the prefix caches key resident, archived, shared and host-tier state by
        // (slot, generation). They used to key it by the slot alone, so a prompt seen under the
        // old version was served the old version's KV and prompt scores after the swap.
        char line[256];
        std::snprintf(line, sizeof(line),
                      "swapped in place: version %u, engine paused %.1f ms, %.1f MiB staged in %.2f s",
                      version, paused * 1e3, static_cast<double>(staged_bytes) / (1024.0 * 1024.0),
                      staging_seconds);
        return line;
    }
    auto update = lora_slots_.update(name, adapter_update_deadline(options_));
    const auto slot = update.slot();
    const std::uint32_t version = next_version(slot);
    std::lock_guard memory_lock(adapter_memory_mutex_);
    if (engine_->is_sleeping()) {
        throw std::invalid_argument("the model is asleep; wake it before loading an adapter");
    }
    try {
        clear_lora_slot_everywhere(slot);
        for (const auto& payload : payloads) {
            for (int device : devices) {
                ops::LoraStore* store = stores.peek(device);
                if (store == nullptr || !store->covers_layer(payload.layer)) { continue; }
                store->set_payload(slot, payload);
            }
        }
        for (int device : devices) {
            if (ops::LoraStore* store = stores.peek(device)) {
                store->set_slot_identity(slot, kv_identity);
                store->set_slot_version(slot, version);
                store->set_active(true);
            }
        }
        // A recycled slot can have retained prefixes even when its old adapter
        // name differs. Invalidate before reopening admission for the new bytes.
        engine_->shrink_kv();
    } catch (...) {
        // Device failures cannot expose partially uploaded weights. All users of
        // the old slot have finished, so removing it cannot change their policy.
        update.commit(true);
        throw;
    }
    update.commit();
    return "loaded: version " + std::to_string(version);
}

void GenerationService::unload_lora_adapter(const std::string& name) {
    if (!options_.borrowed_weights.empty()) {
        throw std::invalid_argument("shared GRPO adapters are owned by the trainer");
    }
    auto update = lora_slots_.update(name, adapter_update_deadline(options_), true);
    std::lock_guard memory_lock(adapter_memory_mutex_);
    if (engine_->is_sleeping()) {
        throw std::invalid_argument("the model is asleep; wake it before unloading an adapter");
    }
    try {
        clear_lora_slot_everywhere(update.slot());
        engine_->shrink_kv();
    } catch (...) {
        update.commit(true);
        throw;
    }
    update.commit(true);
}

void GenerationService::sleep(bool preempt) {
    if (!options_.enable_sleep_mode) {
        throw std::invalid_argument("the server was started without --enable-sleep-mode");
    }
    // Refusing new submissions first turns the drain below into a bounded wait:
    // the engine rejects anything that arrives after this line.
    // (Engine::sleep is idempotent, so two racing sleeps are both fine.)
    {
        std::lock_guard lock(adapter_memory_mutex_);
        engine_->sleep_begin();
    }
    static const bool env_preempt = std::getenv("SUROGATE_SLEEP_PREEMPT") != nullptr;
    if (preempt || env_preempt) {
        // Preemptive: in-flight generations park mid-flight and resume,
        // byte-identical, after the next wake.
        std::lock_guard lock(adapter_memory_mutex_);
        engine_->sleep(/*allow_active=*/true);
        return;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (true) {
        {
            const std::lock_guard<std::mutex> lock(request_capacity_->mutex);
            // Wake waiters have not touched the engine yet and need the scheduler
            // worker to finish this eviction before they can proceed.
            if (request_capacity_->active == request_capacity_->awaiting_wake) { break; }
        }
        if (std::chrono::steady_clock::now() > deadline) {
            std::lock_guard lock(adapter_memory_mutex_);
            engine_->wake();
            throw std::runtime_error(
                "sleep timed out waiting for in-flight requests to finish; the model stays awake");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::lock_guard lock(adapter_memory_mutex_);
    engine_->sleep();
}

void GenerationService::wake_up() {
    // Shared training needs phase exclusion. Ordinary serving must leave admission
    // and lifetime release available while this potentially long copy is in progress.
    std::unique_lock phase_lock(request_capacity_->mutex, std::defer_lock);
    if (!options_.borrowed_weights.empty()) {
        phase_lock.lock();
        if (shared_training_) { throw std::logic_error("only the trainer can resume shared GRPO rollouts"); }
    }
    std::lock_guard memory_lock(adapter_memory_mutex_);
    engine_->wake();
}

void GenerationService::begin_shared_training() {
    if (options_.borrowed_weights.empty()) {
        throw std::logic_error("shared training requires borrowed base weights");
    }
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (shared_training_) { throw std::logic_error("already in the training phase"); }
        shared_training_ = true;
    }
    try {
        // Keep the worker running until admitted requests finish. sleep_begin()
        // parks active generations too, so it cannot precede this drain.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        while (active_requests() != 0) {
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("shared training timed out draining rollouts");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        engine_->sleep();
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        shared_training_ = false;
        throw;
    }
}

void GenerationService::publish_shared_adapter(const std::string& name,
                                                const std::vector<DeviceAdapterModule>& modules) {
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (!shared_training_ || request_capacity_->active != 0) {
            throw std::logic_error("publishing requires a drained training phase");
        }
    }
    if (name.empty() || modules.empty()) { throw std::invalid_argument("an adapter name and modules are required"); }
    auto& store = engine_->lora_stores().for_device(engine_->device());
    // Validate the complete update before waking or changing any adapter bytes.
    std::set<std::pair<int, std::string>> seen;
    for (const auto& module : modules) {
        store.validate_device_module(module);
        if (!seen.emplace(module.layer, module.module).second) {
            throw std::invalid_argument("duplicate adapter module");
        }
    }
    engine_->wake();
    store.clear_slot(0);
    for (const auto& module : modules) { store.set_device_module(0, module); }
    store.set_active(true);
    engine_->shrink_kv();
    lora_slots_.reset_to(name, 0);
    std::lock_guard lock(request_capacity_->mutex);
    shared_training_ = false;
}

std::size_t GenerationService::active_requests() const {
    const std::lock_guard<std::mutex> lock(request_capacity_->mutex);
    return request_capacity_->active;
}

std::size_t GenerationService::resumable_requests() const {
    const std::lock_guard lock(request_capacity_->mutex);
    return request_capacity_->active - request_capacity_->awaiting_wake;
}

void GenerationService::warmup() {
    try {
        GenerationRequest request;
        request.max_tokens     = 4;
        request.max_tokens_set = true;
        // A base model would refuse the chat shape, so warm it the way it will be asked.
        if (!engine_->supports_chat()) {
            request.raw_prompt = "hi";
            PreparedRequest base = prepare(request);
            run(base, nullptr);
            return;
        }
        ChatTurn turn;
        turn.role = ChatRole::User;
        ContentPart content;
        content.kind     = ContentKind::Text;
        content.text     = "hi";
        content.type_raw = "text";
        turn.content.push_back(std::move(content));
        request.messages.push_back(std::move(turn));
        request.max_tokens       = 4;
        request.max_tokens_set   = true;
        PreparedRequest prepared = prepare(request);
        run(prepared, nullptr);
    } catch (const std::exception& exception) {
        write_console_log(ConsoleLogLevel::Warning,
                          std::string("warmup failed (continuing): ") + exception.what());
    }
}

} // namespace sinfer::serve
