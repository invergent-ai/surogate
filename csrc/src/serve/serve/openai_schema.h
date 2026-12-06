#pragma once

// OpenAI wire-format layer: parses request JSON into the internal GenerationRequest
// and serializes internal results back into OpenAI Chat Completions bodies/chunks.
// This layer knows nothing about the engine; it only speaks the OpenAI schema.

#include "serve/request.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sinfer::serve {

// ApiError, ApiException, RequestLimits, and CompletionUsage are the wire-format
// independent request/error types; they live in request.h and are shared by the
// OpenAI and Anthropic schema layers.

// Parse an already-decoded JSON body into a GenerationRequest. The body is an ordered_json so the
// client's key order survives into the prompt (a nlohmann::json argument converts, sorted). Throws ApiException
// on malformed or unsupported requests (n>1, tools, non-text response_format, ...).
// Responses uses a flat json_schema format; Chat Completions nests its schema envelope.
std::string parse_json_response_format(const nlohmann::ordered_json& format, const std::string& param,
                                       bool flat_schema = false);

GenerationRequest parse_chat_completion_request(const nlohmann::ordered_json& body,
                                                const RequestLimits& limits);

/// `allow_effort_kwarg`: chat_template_kwargs.reasoning_effort is not refused (a natively rendered request reads it,
/// RequestLimits::native_chat).
std::optional<bool> parse_openai_preserve_thinking(const nlohmann::ordered_json& body, bool allow_effort_kwarg = false);
void parse_openai_enable_thinking(const nlohmann::ordered_json& body, GenerationRequest& out);

// Parse a /v1/completions body. The prompt is carried verbatim in
// `GenerationRequest::raw_prompt`; everything else -- sampling, stops, streaming, the token
// budget -- is the same request a chat call makes, so the two share one type.
GenerationRequest parse_completion_request(const nlohmann::ordered_json& body,
                                           const RequestLimits& limits);

/// Requested raw token probabilities and token strings for response serialization.
struct TokenDetail {
    std::size_t text_offset = 0;
    std::vector<sinfer::TokenId> prompt_token_ids;
    std::vector<sinfer::TokenId> completion_token_ids;
    std::vector<TokenScore> prompt_scores;
    std::vector<TokenScore> completion_scores;
    std::map<TokenId, std::string> score_texts;
    std::vector<float> logprobs;      ///< as long as `completion_token_ids`, or empty
    /// choice.lora_versions: [[first completion token index, adapter version], ...], written when
    /// the request ran on an adapter (one run, or more when it straddled an in-place swap).
    std::vector<std::array<std::uint32_t, 2>> lora_versions;
    std::vector<std::string> texts;   ///< the text of each completion token, or empty
    bool include_token_ids = false;
    bool include_logprobs  = false;
    /// Empty content is written as null (vLLM's parsers never return an empty string).
    bool null_empty_content = false;
    /// Rollout Routing Replay: choice.routed_experts = {"data": base64 of little-endian int16 in C
    /// order, "shape": [n, layers, top_k], "start": first covered sequence position, "dtype":
    /// "int16"} -- the vLLM convention verifiers parses ("data" must be the first key).
    bool include_routed_experts = false;
    std::vector<std::int16_t> routed_experts;
    std::uint32_t routed_start  = 0;
    std::uint32_t routed_layers = 0;
    std::uint32_t routed_top_k  = 0;
};

// Non-streaming /v1/completions body, and its streaming chunks. The shape differs from chat
// in more than a name: a choice carries `text` rather than a message, and there is no role.
std::string make_completion_response(const std::string& id, const std::string& model,
                                     std::int64_t created, const std::string& text,
                                     const char* finish_reason, const CompletionUsage& usage,
                                     const TokenDetail& detail = {});
std::string make_completion_chunk_text(const std::string& id, const std::string& model,
                                       std::int64_t created, const std::string& delta_text,
                                       bool include_usage);
std::string make_completion_chunk_final(const std::string& id, const std::string& model,
                                        std::int64_t created, const char* finish_reason,
                                        bool include_usage);
std::string make_completion_chunk_usage(const std::string& id, const std::string& model,
                                        std::int64_t created, const CompletionUsage& usage);
std::string make_completion_chunk_token_detail(const std::string& id, const std::string& model,
    std::int64_t created, const TokenDetail& detail, bool include_usage);
std::string new_completion_id();

// Non-streaming chat completion response body (JSON string). When `reasoning` is
// non-empty it is attached as `message.reasoning_content` (the DeepSeek/vLLM-style
// convention consumed by Chatbox, Open WebUI, etc.), leaving `content` = answer.
std::string make_chat_completion_response(const std::string& id, const std::string& model,
                                          std::int64_t created, const std::string& content,
                                          const std::string& reasoning, const char* finish_reason,
                                          const CompletionUsage& usage,
                                          const TokenDetail& detail = {});
std::string make_chat_completion_tool_response(const std::string& id, const std::string& model,
                                               std::int64_t created, const std::string& content,
                                               const std::string& reasoning,
                                               const std::vector<ToolCall>& tool_calls,
                                               const CompletionUsage& usage,
                                               const TokenDetail& detail = {},
                                               const char* finish_reason = "tool_calls");
std::string make_chat_chunk_token_detail(const std::string& id, const std::string& model,
                                         std::int64_t created, const TokenDetail& detail, bool include_usage);

// Streaming SSE event strings ("data: {...}\n\n"). The first chunk carries the
// assistant role; reasoning chunks carry `reasoning_content` deltas (the <think>
// block), content chunks carry `content` deltas; the final chunk carries the
// finish_reason with an empty delta. Per the OpenAI stream_options contract, when
// usage reporting is enabled every content-bearing chunk carries `usage: null`
// and a single dedicated usage chunk (empty choices) is emitted before [DONE];
// pass include_usage accordingly.
std::string make_chat_chunk_role(const std::string& id, const std::string& model,
                                 std::int64_t created, bool include_usage);
std::string make_chat_chunk_reasoning(const std::string& id, const std::string& model,
                                      std::int64_t created, const std::string& delta_text,
                                      bool include_usage);
std::string make_chat_chunk_content(const std::string& id, const std::string& model,
                                    std::int64_t created, const std::string& delta_text,
                                    bool include_usage);
std::string make_chat_chunk_tool_calls(const std::string& id, const std::string& model,
                                       std::int64_t created,
                                       const std::vector<ToolCall>& tool_calls, bool include_usage);
/// One chunk with streamed tool-call pieces (vLLM's DeltaToolCall shape): {"index", "id", "type", "function": {"name",
/// "arguments"}} on a call's first piece, {"index", "function": {"arguments"}} on the others.
std::string make_chat_chunk_tool_call_deltas(const std::string& id, const std::string& model, std::int64_t created,
                                             const std::vector<ToolCallDelta>& deltas, bool include_usage);
std::string make_chat_chunk_final(const std::string& id, const std::string& model,
                                  std::int64_t created, const char* finish_reason,
                                  bool include_usage, const std::string& parallel_decoding_details = {});
// Dedicated usage chunk: `choices: []` with the request's token usage. Emitted
// only when stream_options.include_usage is true.
std::string make_chat_chunk_usage(const std::string& id, const std::string& model,
                                  std::int64_t created, const CompletionUsage& usage);
std::string sse_done();

// /v1/models payloads. A nonzero `max_model_len` (the most tokens a request's prompt and output
// may take together) is listed as `max_model_len` and `context_length`.
std::string make_models_list(const std::string& model_id, std::int64_t created,
                             const std::vector<std::string>& adapters = {},
                             std::uint32_t max_model_len = 0);
std::string make_model_object(const std::string& model_id, std::int64_t created,
                              std::uint32_t max_model_len = 0);

// Error object body.
std::string make_error_body(const ApiError& error);

/// POST /tokenize: `count`, `max_model_len` and `tokens`; with `token_texts` (with_token_strings)
/// also `token_strs` and `token_bytes`, one entry per token. A token is bytes, not characters,
/// and can end inside a UTF-8 sequence: `token_strs` substitutes U+FFFD for bytes that are not
/// valid UTF-8 on their own, as a logprobs `token` does, and `token_bytes` carries each token's
/// exact bytes, as a logprobs `bytes` does.
std::string make_tokenize_response(const std::vector<sinfer::TokenId>& tokens, std::uint32_t max_model_len,
                                   const std::vector<std::string>* token_texts);

// Identifiers / timestamps.
std::string new_chat_completion_id();
std::int64_t unix_time_now();

} // namespace sinfer::serve
