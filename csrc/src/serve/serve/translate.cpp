#include "serve/translate.h"

#include "serve/system_prompt_append.h"

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sinfer::serve {
namespace {

std::uint64_t random_seed() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng();
}

[[noreturn]] void invalid_sampling(std::string message, std::string param) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

[[noreturn]] void invalid_prompt_option(std::string message, std::string param, std::string code) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

sinfer::SamplingOverrides resolve_sampling_overrides(const SamplingParams& request,
                                                     const ServeOptions& server) {
    sinfer::SamplingOverrides sampling = server.sampling_overrides;
    if (request.temperature) { sampling.temperature = static_cast<float>(*request.temperature); }
    if (request.top_p) { sampling.top_p = static_cast<float>(*request.top_p); }
    // vLLM spells "do not truncate" as -1 and every RL rollout sends it. The engine
    // contract takes 0 for the same thing and refuses a negative, so the wire value
    // is normalised here rather than loosened there.
    if (request.top_k) {
        sampling.top_k = *request.top_k < 0 ? 0 : static_cast<std::int32_t>(*request.top_k);
    }
    if (request.min_p) { sampling.min_p = static_cast<float>(*request.min_p); }
    // Reply-phase sampler: a request's reply_* field replaces the server's --reply-* default of the same field.
    if (request.reply_temperature) { sampling.reply_temperature = static_cast<float>(*request.reply_temperature); }
    if (request.reply_top_p) { sampling.reply_top_p = static_cast<float>(*request.reply_top_p); }
    if (request.reply_top_k) {
        sampling.reply_top_k = *request.reply_top_k < 0 ? 0 : static_cast<std::int32_t>(*request.reply_top_k);
    }
    if (request.reply_min_p) { sampling.reply_min_p = static_cast<float>(*request.reply_min_p); }
    if (request.repetition_penalty) {
        sampling.repetition_penalty = static_cast<float>(*request.repetition_penalty);
    }
    if (request.presence_penalty) {
        sampling.presence_penalty = static_cast<float>(*request.presence_penalty);
    }
    if (request.frequency_penalty) {
        sampling.frequency_penalty = static_cast<float>(*request.frequency_penalty);
    }
    for (const auto& [token, bias] : request.logit_bias) {
        if (token < 0 || !std::isfinite(bias) || bias < -100.0 || bias > 100.0) {
            invalid_sampling("logit_bias requires nonnegative token ids and finite values in [-100,100]", "logit_bias");
        }
        sampling.logit_bias[token] = static_cast<float>(bias);
    }
    if (request.seed) {
        sampling.seed = *request.seed;
    } else if (server.sampling_overrides.seed) {
        sampling.seed = *server.sampling_overrides.seed;
    } else {
        sampling.seed = random_seed();
    }

    const auto finite = [](const std::optional<float>& value) {
        return !value || std::isfinite(*value);
    };
    if (!finite(sampling.temperature) || !finite(sampling.top_p) || !finite(sampling.min_p) ||
        !finite(sampling.presence_penalty) || !finite(sampling.frequency_penalty)) {
        invalid_sampling("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature && (*sampling.temperature < 0.0F || *sampling.temperature > 2.0F)) {
        invalid_sampling("temperature must be in [0,2]", "temperature");
    }
    if (sampling.top_p && (*sampling.top_p < 0.0F || *sampling.top_p > 1.0F)) {
        invalid_sampling("top_p must be in [0,1]", "top_p");
    }
    // A negative top_k is how vLLM spells "do not truncate", and every rollout an
    // RL trainer sends carries -1. Refusing it rejected the request outright; it
    // means the same thing zero does here, which the sampler reads as "no limit of
    // the caller's own".
    if (sampling.top_k && *sampling.top_k < -1) {
        invalid_sampling("top_k must be -1 (no limit) or nonnegative", "top_k");
    }
    if (sampling.min_p && (*sampling.min_p < 0.0F || *sampling.min_p > 1.0F)) {
        invalid_sampling("min_p must be in [0,1]", "min_p");
    }
    if (!finite(sampling.reply_temperature) || !finite(sampling.reply_top_p) || !finite(sampling.reply_min_p)) {
        invalid_sampling("reply sampling parameters must be finite", "sampling");
    }
    if (sampling.reply_temperature && (*sampling.reply_temperature < 0.0F || *sampling.reply_temperature > 2.0F)) {
        invalid_sampling("reply_temperature must be in [0,2]", "reply_temperature");
    }
    if (sampling.reply_top_p && (*sampling.reply_top_p < 0.0F || *sampling.reply_top_p > 1.0F)) {
        invalid_sampling("reply_top_p must be in [0,1]", "reply_top_p");
    }
    if (request.reply_top_k && *request.reply_top_k < -1) {
        invalid_sampling("reply_top_k must be -1 (no limit) or nonnegative", "reply_top_k");
    }
    if (sampling.reply_min_p && (*sampling.reply_min_p < 0.0F || *sampling.reply_min_p > 1.0F)) {
        invalid_sampling("reply_min_p must be in [0,1]", "reply_min_p");
    }
    if (sampling.presence_penalty &&
        (*sampling.presence_penalty < -2.0F || *sampling.presence_penalty > 2.0F)) {
        invalid_sampling("presence_penalty must be in [-2,2]", "presence_penalty");
    }
    if (sampling.frequency_penalty &&
        (*sampling.frequency_penalty < -2.0F || *sampling.frequency_penalty > 2.0F)) {
        invalid_sampling("frequency_penalty must be in [-2,2]", "frequency_penalty");
    }
    if (server.greedy) {
        sampling.temperature = 0.0F;
        if (sampling.has_reply()) { sampling.reply_temperature = 0.0F; }
    }
    return sampling;
}

/// The tools the prompt lists: every tool the request carries, whatever tool_choice says, as
/// vLLM renders them. tool_choice decides what the model may answer with -- the call parser and
/// constrained decoding enforce it -- not what it is told exists: a prompt that hid the other
/// tools under a named choice, or all of them under "none", was a different prompt from the one
/// the same request gets elsewhere.
std::vector<std::string> effective_tool_jsons(const GenerationRequest& request) {
    std::vector<std::string> tools;
    for (const ToolDefinition& tool : request.tools) { tools.push_back(tool.definition_json); }
    return tools;
}

/// The template's own vocabulary, for an error that says what to ask for instead of
/// only what not to. Empty when the loaded template chooses no effort at all.
std::string supported_efforts(const sinfer::ReasoningEffortCapabilities& capabilities) {
    std::string list;
    for (const sinfer::ReasoningEffort effort : sinfer::kReasoningEfforts) {
        if (!capabilities.supports(effort)) { continue; }
        if (!list.empty()) { list += ", "; }
        list += sinfer::reasoning_effort_name(effort);
    }
    return list;
}

/// The wire vocabulary and the template vocabulary are the same names. Which of them
/// a given template honours is its capabilities' business, checked below -- nothing
/// is remapped onto a neighbouring effort on the way, because a request for one
/// setting answered at another is the silent-wrong this path exists to prevent.
sinfer::ReasoningEffort to_template_effort(RequestedReasoningEffort requested) {
    switch (requested) {
    case RequestedReasoningEffort::Minimal:
        return sinfer::ReasoningEffort::Minimal;
    case RequestedReasoningEffort::Low:
        return sinfer::ReasoningEffort::Low;
    case RequestedReasoningEffort::Medium:
        return sinfer::ReasoningEffort::Medium;
    case RequestedReasoningEffort::High:
        return sinfer::ReasoningEffort::High;
    case RequestedReasoningEffort::XHigh:
        return sinfer::ReasoningEffort::XHigh;
    case RequestedReasoningEffort::Max:
        return sinfer::ReasoningEffort::Max;
    case RequestedReasoningEffort::None:
        break;
    }
    throw std::logic_error("reasoning effort 'none' names no template effort");
}

} // namespace

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& request,
                                                 const ServeOptions& server,
                                                 const sinfer::PromptCapabilities& capabilities) {
    ResolvedPromptSemantics result{
        .enable_thinking   = request.enable_thinking.value_or(
            server.enable_thinking.value_or(capabilities.thinking_by_default)),
        .reasoning_effort  = std::nullopt,
        .preserve_thinking = request.preserve_thinking.value_or(server.preserve_thinking ||
                                                                capabilities.preserve_thinking_by_default),
        .concatenate_text_parts = capabilities.concatenates_text_parts,
    };
    // Asking a template that always thinks, and carries no switch, to stop thinking.
    // It was accepted and dropped, and the answer came back with the reasoning in it;
    // saying so is the only honest answer. Asking such a template *to* think is not
    // refused -- it is already doing it.
    if (request.enable_thinking && !*request.enable_thinking && !capabilities.enable_thinking &&
        capabilities.reasoning_turn) {
        invalid_prompt_option("the loaded chat template always opens a reasoning turn and has no "
                              "switch to disable it",
                              request.enable_thinking_param, "thinking_toggle_not_supported");
    }
    if (!request.reasoning_effort) {
        // --reasoning-effort: a thinking request that names no effort gets the server's (checked against the
        // template at startup); one that does not think gets none, as the template would give it.
        if (result.enable_thinking && server.reasoning_effort &&
            capabilities.reasoning_effort.supports(*server.reasoning_effort)) {
            result.reasoning_effort = server.reasoning_effort;
        }
        return result;
    }

    const RequestedReasoningEffort requested = *request.reasoning_effort;
    const bool enables_thinking              = requested != RequestedReasoningEffort::None;
    if (request.enable_thinking && *request.enable_thinking != enables_thinking) {
        invalid_prompt_option("reasoning effort conflicts with enable_thinking",
                              request.reasoning_effort_param, "conflicting_template_option");
    }
    result.enable_thinking = enables_thinking;

    if (requested == RequestedReasoningEffort::None) {
        if (!capabilities.enable_thinking) {
            invalid_prompt_option("the loaded chat template cannot disable thinking",
                                  request.reasoning_effort_param, "reasoning_effort_not_supported");
        }
        return result;
    }

    result.reasoning_effort = to_template_effort(requested);
    if (!capabilities.reasoning_effort.supports(*result.reasoning_effort)) {
        const std::string accepted = supported_efforts(capabilities.reasoning_effort);
        invalid_prompt_option(
            "reasoning effort '" + std::string(requested_reasoning_effort_name(requested)) +
                "' is not supported by the loaded chat template" +
                (accepted.empty() ? std::string(", which chooses no reasoning effort")
                                  : ", which accepts " + accepted),
            request.reasoning_effort_param, "reasoning_effort_not_supported");
    }
    return result;
}

sinfer::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media,
                                    std::string_view system_prompt_append) {
    sinfer::PromptInput input;
    input.messages.reserve(request.messages.size() + 1);
    const auto translate_turn = [&](const ChatTurn& turn) {
        sinfer::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = turn.reasoning_content;
        message.has_reasoning_content = turn.has_reasoning_content || !turn.reasoning_content.empty();
        message.tool_call_id      = turn.tool_call_id;
        message.tool_calls.reserve(turn.tool_calls.size());
        for (const ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(sinfer::ToolCall{call.id, call.name, call.arguments_json});
        }

        for (const ContentPart& part : turn.content) {
            if (part.kind == ContentKind::Text) {
                // vLLM hands a template that iterates content parts the parts themselves, and
                // joins them with a newline only for one that takes a string. Tool results are
                // joined at the wire layer already, whichever the template is.
                if (!semantics.concatenate_text_parts && !message.parts.empty() && !part.text.empty() &&
                    message.parts.back().kind == sinfer::MessagePartKind::Text) {
                    sinfer::MessagePart newline;
                    newline.text = "\n";
                    message.parts.push_back(std::move(newline));
                }
                sinfer::MessagePart text;
                text.text = part.text;
                message.parts.push_back(std::move(text));
                continue;
            }
            if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) {
                if (!acquire_media) {
                    throw std::logic_error("media acquisition callback is not configured");
                }
                sinfer::MessagePart media;
                media.kind  = sinfer::MessagePartKind::Media;
                media.media = acquire_media(part);
                message.parts.push_back(std::move(media));
                continue;
            }

            ApiError error;
            error.message = "content type '" + part.type_raw + "' is not supported";
            error.param   = "messages";
            error.code    = "modality_not_supported";
            throw ApiException(std::move(error));
        }
        input.messages.push_back(std::move(message));
    };
    // --system-prompt-append: the turn that takes the text is translated from a changed copy (or a new system turn
    // goes first), so its parts are joined exactly as a client's own change would be; every other turn is read in
    // place.
    std::optional<std::size_t> target;
    std::optional<ChatTurn> changed;
    if (!system_prompt_append.empty() && system_prompt_append_changes_messages(request)) {
        target = first_system_turn(request.messages);
        if (target) {
            changed = with_system_prompt_appended(request.messages[*target], system_prompt_append);
        } else {
            translate_turn(system_prompt_turn(system_prompt_append));
        }
    }
    for (std::size_t index = 0; index < request.messages.size(); ++index) {
        translate_turn(target && index == *target ? *changed : request.messages[index]);
    }

    input.options.add_generation_prompt = request.add_generation_prompt.value_or(true);
    input.options.enable_thinking       = semantics.enable_thinking;
    input.options.reasoning_effort      = semantics.reasoning_effort;
    input.options.preserve_thinking     = semantics.preserve_thinking;
    input.options.add_vision_id         = false;
    input.options.tool_jsons            = effective_tool_jsons(request);
    input.options.raw_chat_request      = request.raw_chat_body;
    input.options.system_prompt_append  = std::string(system_prompt_append);
    if (request.raw_chat_body && !request.raw_chat_images.empty()) {
        if (!acquire_media) { throw std::logic_error("media acquisition callback is not configured"); }
        input.raw_chat_media.reserve(request.raw_chat_images.size());
        for (const ContentPart& part : request.raw_chat_images) {
            if (part.kind != ContentKind::Image) {  // a URL the chat parser could not take (collect_raw_chat_images)
                throw ApiException(ApiError{.status = 400, .message = part.text, .param = "messages", .code = "invalid_media"});
            }
            input.raw_chat_media.push_back(acquire_media(part));
        }
    }
    return input;
}

sinfer::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server) {
    sinfer::RequestOptions options;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(request.max_tokens);
    options.execution.allow_prefix_reuse      = server.allow_prefix_reuse;
    const bool constrained_tools = request.uses_tools() &&
        (request.tool_choice.mode != ToolChoiceMode::Auto ||
         std::any_of(request.tools.begin(), request.tools.end(), [](const ToolDefinition& tool) { return tool.strict; }));
    // Match vLLM: tool-derived constraints take precedence over response_format.
    options.execution.json_schema = constrained_tools ? std::string{} : request.json_schema;
    options.execution.forced_token_ids = request.debug_forced_token_ids;
    // vLLM's structured outputs wait for the end of the reasoning its reasoning parser reads: a thinking model
    // reasons first and answers in the schema. Without a parser the output is one text, constrained throughout.
    options.execution.json_after_reasoning = server.reasoning_format != ReasoningFormat::None;
    if (!options.execution.json_schema.empty() && (request.ignore_eos || request.min_tokens != 0 || !request.stop_strings.empty())) {
        invalid_sampling("JSON response formats require ignore_eos=false, min_tokens=0, and no custom stops", "response_format");
    }
    options.execution.sampling             = resolve_sampling_overrides(request.sampling, server);
    options.output.raw                     = false;
    // vLLM's qwen3_coder parser reads a request's tools' calls even under tool_choice "none" (to drop their text).
    options.output.preserve_special_tokens = request.uses_tools() || request.has_tool_history() ||
        (server.tool_call_format == ToolCallFormat::Qwen3Coder && !request.tools.empty());
    options.stop.include_model_defaults = !request.ignore_eos;
    options.stop.strings.reserve(request.stop_strings.size());
    for (const std::string& stop : request.stop_strings) {
        if (!stop.empty()) {
            options.stop.strings.push_back(
                sinfer::StopString{.text              = stop,
                                   .channel           = sinfer::OutputChannel::Content,
                                   .include_in_output = false});
        }
    }
    return options;
}

const char* finish_reason_wire(sinfer::FinishReason reason) {
    switch (reason) {
    case sinfer::FinishReason::OutputLimit:
    case sinfer::FinishReason::ContextCapacity:
    case sinfer::FinishReason::ThinkingGuard: // a thought ended with no room left to answer
        return "length";
    case sinfer::FinishReason::None:
    case sinfer::FinishReason::StopToken:
    case sinfer::FinishReason::StopString:
    case sinfer::FinishReason::Cancelled:
        return "stop";
    }
    return "stop";
}

ApiError cancelled_generation_error(bool shutting_down, bool client_gone) {
    ApiError error;
    if (shutting_down) {
        error.status  = 503;
        error.type    = "server_error";
        error.code    = "service_unavailable";
        error.message = "the server is shutting down; the request was cancelled before generation finished";
    } else if (client_gone) {
        error.status  = 499;
        error.type    = "request_cancelled";
        error.code    = "client_disconnected";
        error.message = "client disconnected";
    } else {
        error.status  = 500;
        error.type    = "internal_error";
        error.code    = "generation_cancelled";
        error.message = "the server cancelled the request before generation finished";
    }
    return error;
}

} // namespace sinfer::serve
