#include "serve/openai_schema.h"

#include "serve/tool_definition.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

namespace sinfer::serve {
namespace {

using Json = nlohmann::json;
// Request bodies are read in the client's own key order: the tool schemas in them reach the prompt
// verbatim (template_tool_json), and a sorted map would reorder every object in them.
using OJson = nlohmann::ordered_json;

// Standard base64 with padding, for choice.routed_experts.
std::string routed_base64(const std::vector<std::uint8_t>& bytes) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const std::uint32_t v = (std::uint32_t(bytes[i]) << 16) | (std::uint32_t(bytes[i + 1]) << 8) | bytes[i + 2];
        out += {alphabet[v >> 18], alphabet[(v >> 12) & 63], alphabet[(v >> 6) & 63], alphabet[v & 63]};
    }
    if (i + 1 == bytes.size()) {
        const std::uint32_t v = std::uint32_t(bytes[i]) << 16;
        out += {alphabet[v >> 18], alphabet[(v >> 12) & 63], '=', '='};
    } else if (i + 2 == bytes.size()) {
        const std::uint32_t v = (std::uint32_t(bytes[i]) << 16) | (std::uint32_t(bytes[i + 1]) << 8);
        out += {alphabet[v >> 18], alphabet[(v >> 12) & 63], alphabet[(v >> 6) & 63], '='};
    }
    return out;
}

namespace {
/// Serialize a response body, substituting U+FFFD for any byte sequence that is
/// not valid UTF-8.
///
/// A token is a sequence of bytes, not a character: a Chinese character or an
/// emoji is spread over several, and generation stops on a token boundary rather
/// than a character one. So a completion truncated at max_tokens, and every
/// per-token string in a `logprobs` list, can end mid-character. nlohmann::json
/// throws on that, which turned a rollout into a 500 and lost the whole request --
/// 281 of them in one training run. The bytes themselves are not lost: a logprobs
/// entry carries them separately in `bytes`, which is what that field is for.
[[nodiscard]] std::string dump_lossy(const Json& payload) {
    return payload.dump(-1, ' ', false, Json::error_handler_t::replace);
}
} // namespace

[[noreturn]] void bad_request(std::string message, std::string param = {}, std::string code = {}) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

ChatRole parse_message_role(const std::string& role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "developer") { return ChatRole::Developer; }
    if (role == "user") { return ChatRole::User; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    if (role == "function") {
        bad_request("role 'function' is not supported yet", "messages", "unsupported_role");
    }
    bad_request("unsupported role: " + role, "messages", "unsupported_role");
}

const OJson& require_object(const OJson& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }
    return body;
}

bool get_bool(const OJson& obj, const char* key, bool fallback) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return fallback; }
    if (!obj.at(key).is_boolean()) { bad_request(std::string(key) + " must be a boolean", key); }
    return obj.at(key).get<bool>();
}

std::optional<double> get_number(const OJson& obj, const char* key) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_number()) { bad_request(std::string(key) + " must be a number", key); }
    return obj.at(key).get<double>();
}

std::optional<int> get_int(const OJson& obj, const char* key) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_number_integer()) {
        bad_request(std::string(key) + " must be an integer", key);
    }
    if (obj.at(key).is_number_unsigned()) {
        const std::uint64_t value = obj.at(key).get<std::uint64_t>();
        if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            bad_request(std::string(key) + " is out of range", key);
        }
        return static_cast<int>(value);
    }
    const std::int64_t value = obj.at(key).get<std::int64_t>();
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
        bad_request(std::string(key) + " is out of range", key);
    }
    return static_cast<int>(value);
}

// vLLM takes any integer for max_tokens and words its refusal with the value as sent
// (serve/vllm_max_tokens.h), so under that rule the field is read at 64 bits.
std::optional<std::int64_t> get_int64(const OJson& obj, const char* key) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_number_integer()) {
        bad_request(std::string(key) + " must be an integer", key);
    }
    if (obj.at(key).is_number_unsigned()) {
        const std::uint64_t value = obj.at(key).get<std::uint64_t>();
        if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            bad_request(std::string(key) + " is out of range", key);
        }
        return static_cast<std::int64_t>(value);
    }
    return obj.at(key).get<std::int64_t>();
}

// max_tokens / max_completion_tokens as the request spells it. Under vLLM's rule any integer is
// kept (the int field saturates; max_tokens_wide holds the value), and one below 1 is refused
// later, where vLLM refuses it.
void parse_max_tokens(const OJson& body, const char* key, const RequestLimits& limits,
                      GenerationRequest& out) {
    std::optional<std::int64_t> value;
    if (limits.vllm_max_tokens) {
        value = get_int64(body, key);
    } else if (const std::optional<int> narrow = get_int(body, key)) {
        value = *narrow;
    }
    if (!value) { return; }
    if (*value <= 0 && !limits.vllm_max_tokens) { bad_request("max_tokens must be positive", "max_tokens"); }
    out.max_tokens = static_cast<int>(std::clamp<std::int64_t>(*value, std::numeric_limits<int>::min(),
                                                               std::numeric_limits<int>::max()));
    if (out.max_tokens != *value) { out.max_tokens_wide = *value; }
    out.max_tokens_set   = true;
    out.max_tokens_param = key;
}

std::optional<std::uint64_t> get_u64(const OJson& obj, const char* key) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_number_integer()) {
        bad_request(std::string(key) + " must be a nonnegative integer", key);
    }
    if (obj.at(key).is_number_unsigned()) { return obj.at(key).get<std::uint64_t>(); }
    const std::int64_t value = obj.at(key).get<std::int64_t>();
    if (value < 0) { bad_request(std::string(key) + " must be nonnegative", key); }
    return static_cast<std::uint64_t>(value);
}

bool is_valid_function_name(const std::string& name) {
    if (name.empty() || name.size() > 64) { return false; }
    for (const unsigned char c : name) {
        if (std::isalnum(c) == 0 && c != '_' && c != '-' && c != '.') { return false; }
    }
    return true;
}

std::string require_function_name(const OJson& obj, const char* param) {
    if (!obj.contains("name") || !obj.at("name").is_string()) {
        bad_request("function name must be a string", param);
    }
    std::string name = obj.at("name").get<std::string>();
    if (!is_valid_function_name(name)) {
        bad_request("function name must match [A-Za-z0-9_.-]{1,64}", param);
    }
    return name;
}

/// A boolean the prompt carries only when the client sent it.
std::optional<bool> optional_flag(const OJson& obj, const char* key, const char* what) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    if (!obj.at(key).is_boolean()) { bad_request(std::string(what) + " must be a boolean", "tools"); }
    return obj.at(key).get<bool>();
}

bool has_tool_named(const GenerationRequest& req, const std::string& name) {
    for (const ToolDefinition& tool : req.tools) {
        if (tool.name == name) { return true; }
    }
    return false;
}

sinfer::product::media_acquire::Source parse_media_url(const OJson& part, const char* field) {
    if (!part.contains(field)) {
        bad_request(std::string(field) + " content part must contain " + field, "messages");
    }
    const OJson& value = part.at(field);
    std::string url;
    if (value.is_string()) {
        url = value.get<std::string>();
    } else if (value.is_object() && value.contains("url") && value.at("url").is_string()) {
        url = value.at("url").get<std::string>();
    } else {
        bad_request(std::string(field) + " must be a URL string or object containing url",
                    "messages");
    }
    if (url.empty()) { bad_request(std::string(field) + " URL must not be empty", "messages"); }
    sinfer::product::media_acquire::Source source;
    source.value = std::move(url);
    if (source.value.starts_with("data:")) {
        source.kind = sinfer::product::media_acquire::SourceKind::Data;
    } else if (source.value.starts_with("http://") || source.value.starts_with("https://")) {
        source.kind = sinfer::product::media_acquire::SourceKind::Url;
    } else {
        bad_request(std::string(field) + " must use HTTP(S) or a data URI", "messages");
    }
    return source;
}

void parse_content_parts(const OJson& content, ChatTurn& turn, std::size_t index) {
    if (content.is_string()) {
        turn.content.push_back(ContentPart{ContentKind::Text, content.get<std::string>(), "text"});
        return;
    }
    if (!content.is_array()) {
        bad_request("message " + std::to_string(index) + " content must be a string or array",
                    "messages");
    }
    for (const OJson& part : content) {
        if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
            bad_request("message " + std::to_string(index) +
                            " content parts must be objects with a string 'type'",
                        "messages");
        }
        const std::string type = part.at("type").get<std::string>();
        ContentPart out;
        out.type_raw = type;
        if (type == "text") {
            if (!part.contains("text") || !part.at("text").is_string()) {
                bad_request("text content part must contain a string 'text'", "messages");
            }
            out.kind = ContentKind::Text;
            out.text = part.at("text").get<std::string>();
        } else if (type == "image_url") {
            out.kind   = ContentKind::Image;
            out.source = parse_media_url(part, "image_url");
        } else if (type == "video_url") {
            out.kind   = ContentKind::Video;
            out.source = parse_media_url(part, "video_url");
        } else if (type == "input_audio") {
            out.kind = ContentKind::InputAudio;
        } else {
            out.kind = ContentKind::Unsupported;
        }
        turn.content.push_back(std::move(out));
    }
    if (turn.content.empty()) {
        bad_request("message " + std::to_string(index) + " content must not be empty", "messages");
    }
}

/// The image parts of a body the model's own renderer reads (RequestLimits::raw_chat; Inkling-2): their sources, in
/// message order and part order (vLLM's parse_chat_messages order), for the serving layer to acquire. Whether images
/// are allowed at all, and how many, is the renderer's call (vLLM's wording); everything else in the messages is left
/// to it too, so parts this does not recognise are skipped here.
void collect_raw_chat_images(const OJson& body, GenerationRequest& out) {
    if (!body.contains("messages") || !body.at("messages").is_array()) { return; }
    for (const OJson& message : body.at("messages")) {
        if (!message.is_object() || !message.contains("content") || !message.at("content").is_array()) { continue; }
        for (const OJson& part : message.at("content")) {
            if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) { continue; }
            const std::string& type = part.at("type").get_ref<const std::string&>();
            if (type != "image_url" && type != "input_image") { continue; }
            ContentPart image;
            image.kind     = ContentKind::Image;
            image.type_raw = type;
            try {
                image.source = parse_media_url(part, "image_url");
            } catch (const ApiException& error) {
                // Refused when its bytes are acquired (translate), after the renderer's own checks: vLLM refuses a
                // request with images at image limit 0 for the count, whatever the URL.
                image.kind = ContentKind::Unsupported;
                image.text = error.error().message;
            }
            out.raw_chat_images.push_back(std::move(image));
        }
    }
}

/// A tool result's text. Clients that speak in content parts (Claude Code, Cursor, agent SDKs)
/// send it as a list of text parts; vLLM joins those with newlines, so this does too.
std::string tool_message_text(const OJson& item, std::size_t index) {
    if (item.contains("content") && item.at("content").is_string()) {
        return item.at("content").get<std::string>();
    }
    if (!item.contains("content") || !item.at("content").is_array()) {
        bad_request("tool messages must contain string content or an array of text parts",
                    "messages");
    }
    std::string text;
    bool first = true;
    for (const OJson& part : item.at("content")) {
        if (!part.is_object() || !part.contains("type") || part.at("type") != "text" ||
            !part.contains("text") || !part.at("text").is_string()) {
            bad_request("tool message " + std::to_string(index) +
                            " content parts must be text parts with a string 'text'",
                        "messages");
        }
        if (!first) { text += '\n'; }
        text += part.at("text").get<std::string>();
        first = false;
    }
    return text;
}

std::vector<ToolCall> parse_assistant_tool_calls(const OJson& item, std::size_t index) {
    std::vector<ToolCall> calls;
    if (!item.contains("tool_calls") || item.at("tool_calls").is_null()) { return calls; }
    const OJson& tool_calls = item.at("tool_calls");
    if (!tool_calls.is_array() || tool_calls.empty()) {
        bad_request("assistant message " + std::to_string(index) +
                        " tool_calls must be a non-empty array",
                    "messages");
    }
    calls.reserve(tool_calls.size());
    for (std::size_t i = 0; i < tool_calls.size(); ++i) {
        const OJson& call = tool_calls.at(i);
        if (!call.is_object()) { bad_request("tool_calls entries must be objects", "messages"); }
        if (!call.contains("id") || !call.at("id").is_string() ||
            call.at("id").get<std::string>().empty()) {
            bad_request("tool_calls entries must contain a string id", "messages");
        }
        if (!call.contains("type") || !call.at("type").is_string() ||
            call.at("type").get<std::string>() != "function") {
            bad_request("only function tool_calls are supported", "messages",
                        "tool_type_not_supported");
        }
        if (!call.contains("function") || !call.at("function").is_object()) {
            bad_request("tool_calls entries must contain a function object", "messages");
        }
        const OJson& fn = call.at("function");
        ToolCall out;
        out.id   = call.at("id").get<std::string>();
        out.name = require_function_name(fn, "messages");
        if (!fn.contains("arguments") || !fn.at("arguments").is_string()) {
            bad_request("function tool_calls must contain string arguments", "messages");
        }
        out.arguments_json = fn.at("arguments").get<std::string>();
        const OJson parsed = OJson::parse(out.arguments_json, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
            bad_request("function tool_call arguments must be a JSON object string", "messages");
        }
        calls.push_back(std::move(out));
    }
    return calls;
}

void parse_messages(const OJson& body, GenerationRequest& out) {
    if (!body.contains("messages")) { bad_request("missing required field: messages", "messages"); }
    const OJson& messages = body.at("messages");
    if (!messages.is_array() || messages.empty()) {
        bad_request("messages must be a non-empty array", "messages");
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const OJson& item = messages.at(i);
        if (!item.is_object()) {
            bad_request("message " + std::to_string(i) + " must be an object", "messages");
        }
        if (!item.contains("role") || !item.at("role").is_string()) {
            bad_request("message " + std::to_string(i) + " must have a string role", "messages");
        }
        const std::string role     = item.at("role").get<std::string>();
        const ChatRole parsed_role = parse_message_role(role);
        if (item.contains("function_call") && !item.at("function_call").is_null()) {
            bad_request("message function_call is not supported", "messages",
                        "tools_not_supported");
        }
        ChatTurn turn;
        turn.role = parsed_role;
        if (parsed_role == ChatRole::Tool) {
            if (item.contains("tool_calls") && !item.at("tool_calls").is_null()) {
                bad_request("tool messages must not contain tool_calls", "messages");
            }
            if (!item.contains("tool_call_id") || !item.at("tool_call_id").is_string() ||
                item.at("tool_call_id").get<std::string>().empty()) {
                bad_request("tool messages must contain a string tool_call_id", "messages");
            }
            turn.tool_call_id = item.at("tool_call_id").get<std::string>();
            turn.content.push_back(
                ContentPart{ContentKind::Text, tool_message_text(item, i), "text"});
            out.messages.push_back(std::move(turn));
            continue;
        }
        if (item.contains("tool_call_id") && !item.at("tool_call_id").is_null()) {
            bad_request("tool_call_id is only valid on tool messages", "messages");
        }
        if (parsed_role == ChatRole::Assistant) {
            turn.tool_calls = parse_assistant_tool_calls(item, i);
            if (item.contains("content") && !item.at("content").is_null()) {
                parse_content_parts(item.at("content"), turn, i);
            } else if (turn.tool_calls.empty()) {
                bad_request("assistant message " + std::to_string(i) +
                                " must have content or tool_calls",
                            "messages");
            }
            // vLLM's own name for it is `reasoning` (what its responses carry), with
            // `reasoning_content` accepted as the older spelling; `reasoning` wins when both are
            // sent. A string that is present but empty is still passed on: the template then
            // renders an empty think block instead of splitting the content on `</think>`.
            for (const char* key : {"reasoning", "reasoning_content"}) {
                if (!item.contains(key) || item.at(key).is_null()) { continue; }
                if (!item.at(key).is_string()) {
                    bad_request("assistant message " + std::to_string(i) + " " + key +
                                    " must be a string",
                                "messages");
                }
                if (!turn.has_reasoning_content) {
                    turn.reasoning_content     = item.at(key).get<std::string>();
                    turn.has_reasoning_content = true;
                }
                if (!item.at(key).get_ref<const std::string&>().empty()) { turn.sent_reasoning_text = true; }
            }
            out.messages.push_back(std::move(turn));
            continue;
        }
        if (item.contains("tool_calls") && !item.at("tool_calls").is_null()) {
            bad_request("tool_calls are only valid on assistant messages", "messages");
        }
        if (!item.contains("content") || item.at("content").is_null()) {
            bad_request("message " + std::to_string(i) + " must have content", "messages");
        }
        parse_content_parts(item.at("content"), turn, i);
        out.messages.push_back(std::move(turn));
    }
}

void parse_tools(const OJson& body, GenerationRequest& out) {
    if (!body.contains("tools") || body.at("tools").is_null()) { return; }
    const OJson& tools = body.at("tools");
    if (!tools.is_array()) { bad_request("tools must be an array", "tools"); }
    out.tools.reserve(tools.size());
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const OJson& item = tools.at(i);
        if (!item.is_object()) { bad_request("tools entries must be objects", "tools"); }
        if (!item.contains("type") || !item.at("type").is_string()) {
            bad_request("tools entries must contain a string type", "tools");
        }
        if (item.at("type").get<std::string>() != "function") {
            bad_request("only function tools are supported", "tools", "tool_type_not_supported");
        }
        if (!item.contains("function") || !item.at("function").is_object()) {
            bad_request("function tools must contain a function object", "tools");
        }
        const OJson& fn = item.at("function");
        ToolDefinition tool;
        tool.name = require_function_name(fn, "tools");
        TemplateToolFields rendered{.name = tool.name};
        if (fn.contains("description") && !fn.at("description").is_null()) {
            if (!fn.at("description").is_string()) {
                bad_request("function description must be a string", "tools");
            }
            tool.description     = fn.at("description").get<std::string>();
            rendered.description = tool.description;
        }
        if (fn.contains("parameters") && !fn.at("parameters").is_null()) {
            if (!fn.at("parameters").is_object()) {
                bad_request("function parameters must be a JSON object", "tools");
            }
            rendered.parameters  = fn.at("parameters");
            tool.parameters_json = rendered.parameters.dump();
        } else {
            // What the call parser and constrained decoding read. The prompt shows what the
            // client sent, which is no schema at all.
            tool.parameters_json = R"({"type":"object","properties":{}})";
        }
        if (fn.contains("strict") && !fn.at("strict").is_null()) {
            if (!fn.at("strict").is_boolean()) {
                bad_request("function strict must be a boolean", "tools");
            }
            tool.strict     = fn.at("strict").get<bool>();
            tool.strict_set = true;
            rendered.strict = tool.strict;
        }
        rendered.defer_loading      = optional_flag(fn, "defer_loading", "function defer_loading");
        rendered.tool_defer_loading = optional_flag(item, "defer_loading", "tool defer_loading");
        tool.definition_json        = template_tool_json(rendered);
        out.tools.push_back(std::move(tool));
    }
}

void parse_tool_choice(const OJson& body, GenerationRequest& out) {
    if (!body.contains("tool_choice") || body.at("tool_choice").is_null()) { return; }
    const OJson& choice = body.at("tool_choice");
    if (choice.is_string()) {
        const std::string value = choice.get<std::string>();
        if (value == "none") {
            out.tool_choice.mode = ToolChoiceMode::None;
        } else if (value == "auto") {
            out.tool_choice.mode = ToolChoiceMode::Auto;
        } else if (value == "required") {
            out.tool_choice.mode = ToolChoiceMode::Required;
        } else {
            bad_request("tool_choice must be 'none', 'auto', 'required', or a function choice",
                        "tool_choice");
        }
    } else if (choice.is_object()) {
        if (!choice.contains("type") || !choice.at("type").is_string() ||
            choice.at("type").get<std::string>() != "function") {
            bad_request("only function tool_choice objects are supported", "tool_choice",
                        "tool_type_not_supported");
        }
        if (!choice.contains("function") || !choice.at("function").is_object()) {
            bad_request("function tool_choice must contain a function object", "tool_choice");
        }
        out.tool_choice.mode = ToolChoiceMode::Named;
        out.tool_choice.name = require_function_name(choice.at("function"), "tool_choice");
    } else {
        bad_request("tool_choice must be a string or object", "tool_choice");
    }
    if (out.tool_choice.mode != ToolChoiceMode::None && out.tools.empty()) {
        bad_request("tool_choice requires tools", "tool_choice");
    }
    if (out.tool_choice.mode == ToolChoiceMode::Named &&
        !has_tool_named(out, out.tool_choice.name)) {
        bad_request("tool_choice references unknown function: " + out.tool_choice.name,
                    "tool_choice");
    }
}

void parse_stop(const OJson& body, GenerationRequest& out, const RequestLimits& limits) {
    out.ignore_eos = get_bool(body, "ignore_eos", false);
    if (const std::optional<int> minimum = get_int(body, "min_tokens")) {
        // Under vLLM's max_tokens rule a negative one is refused where vLLM refuses it, after the
        // context checks (serve/vllm_max_tokens.h).
        if (*minimum < 0 && !limits.vllm_max_tokens) { bad_request("min_tokens must be nonnegative", "min_tokens"); }
        out.min_tokens = *minimum;
    }
    if (body.contains("logprobs") && !body.at("logprobs").is_null()) {
        out.want_logprobs = get_bool(body, "logprobs", false);
    }
    if (body.contains("return_routed_experts") && !body.at("return_routed_experts").is_null()) {
        out.return_routed_experts = get_bool(body, "return_routed_experts", false);
    }
    if (body.contains("return_token_ids") && !body.at("return_token_ids").is_null()) {
        out.return_token_ids = get_bool(body, "return_token_ids", false);
    }
    for (const auto* name : {"top_logprobs", "prompt_logprobs"}) {
        if (auto count = get_int(body, name)) {
            if (*count < 0 || *count > 20) bad_request(std::string(name) + " must be between 0 and 20", name);
            if (std::string_view(name) == "top_logprobs") {
                if (!out.want_logprobs && *count > 0) bad_request("top_logprobs requires logprobs: true", name);
                out.top_logprobs = *count;
            } else out.prompt_logprobs = *count;
        }
    }
    if (body.contains("add_generation_prompt") &&
        !body.at("add_generation_prompt").is_null()) {
        out.add_generation_prompt = get_bool(body, "add_generation_prompt", true);
    }
    if (body.contains("tokens") && !body.at("tokens").is_null()) {
        const OJson& tokens = body.at("tokens");
        if (!tokens.is_array()) { bad_request("tokens must be an array of integers", "tokens"); }
        out.prompt_token_ids.reserve(tokens.size());
        for (const OJson& item : tokens) {
            if (!item.is_number_integer()) {
                bad_request("tokens must be an array of integers", "tokens");
            }
            if ((!item.is_number_unsigned() && item.get<std::int64_t>() < 0) ||
                item.get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<sinfer::TokenId>::max())) {
                bad_request("tokens entries must be nonnegative 32-bit token IDs", "tokens");
            }
            out.prompt_token_ids.push_back(item.get<sinfer::TokenId>());
        }
        if (out.prompt_token_ids.empty()) { bad_request("tokens must not be empty", "tokens"); }
        if (out.media_item_count() != 0) {
            bad_request("tokens cannot be combined with images or video; send messages without tokens for vision input", "tokens");
        }
    }
    if (!body.contains("stop") || body.at("stop").is_null()) { return; }
    const OJson& stop = body.at("stop");
    if (stop.is_string()) {
        if (!stop.get<std::string>().empty()) {
            out.stop_strings.push_back(stop.get<std::string>());
        }
        return;
    }
    if (stop.is_array()) {
        for (const OJson& s : stop) {
            if (!s.is_string()) { bad_request("stop entries must be strings", "stop"); }
            if (!s.get<std::string>().empty()) { out.stop_strings.push_back(s.get<std::string>()); }
        }
        return;
    }
    bad_request("stop must be a string or array of strings", "stop");
}

void parse_sampling(const OJson& body, GenerationRequest& out) {
    SamplingParams& s   = out.sampling;
    s.temperature       = get_number(body, "temperature");
    s.top_p             = get_number(body, "top_p");
    s.top_k             = get_int(body, "top_k");
    s.min_p             = get_number(body, "min_p");
    s.repetition_penalty = get_number(body, "repetition_penalty");
    s.presence_penalty  = get_number(body, "presence_penalty");
    s.frequency_penalty = get_number(body, "frequency_penalty");
    s.seed              = get_u64(body, "seed");
    s.reply_temperature = get_number(body, "reply_temperature");
    s.reply_top_p       = get_number(body, "reply_top_p");
    s.reply_top_k       = get_int(body, "reply_top_k");
    s.reply_min_p       = get_number(body, "reply_min_p");
    if (body.contains("logit_bias") && !body.at("logit_bias").is_null()) {
        const OJson& bias = body.at("logit_bias");
        if (!bias.is_object()) { bad_request("logit_bias must be an object", "logit_bias"); }
        for (auto it = bias.begin(); it != bias.end(); ++it) {
            if (!it.value().is_number()) {
                bad_request("logit_bias values must be numbers", "logit_bias");
            }
            try {
                std::size_t consumed = 0;
                const int token = std::stoi(it.key(), &consumed);
                if (consumed != it.key().size() || token < 0 ||
                    it.key().find_first_not_of("0123456789") != std::string::npos) {
                    throw std::invalid_argument("invalid token id");
                }
                s.logit_bias.emplace(token, it.value().get<double>());
            } catch (const std::exception&) {
                bad_request("logit_bias keys must be integer token ids", "logit_bias");
            }
        }
    }
    if (const std::optional<int> n = get_int(body, "n")) {
        s.n = *n;
        if (s.n != 1) {
            ApiError error;
            error.message = "n>1 is not supported yet";
            error.param   = "n";
            error.code    = "n_not_supported";
            throw ApiException(std::move(error));
        }
    }
}

void parse_output_features(const OJson& body, GenerationRequest& out) {
    for (const char* key : {"functions", "function_call"}) {
        if (body.contains(key) && !body.at(key).is_null()) {
            ApiError error;
            error.message = std::string(key) + " is not supported yet";
            error.param   = key;
            error.code    = "tools_not_supported";
            throw ApiException(std::move(error));
        }
    }
    if (body.contains("response_format") && !body.at("response_format").is_null()) {
        out.json_schema = parse_json_response_format(body.at("response_format"), "response_format");
    }
    if (body.contains("debug_forced_token_ids") && !body.at("debug_forced_token_ids").is_null()) {
        const OJson& ids = body.at("debug_forced_token_ids");
        if (!ids.is_array()) {
            bad_request("debug_forced_token_ids must be an array of integers", "debug_forced_token_ids");
        }
        for (const OJson& item : ids) {
            if (!item.is_number_integer() || (!item.is_number_unsigned() && item.get<std::int64_t>() < 0) ||
                item.get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<sinfer::TokenId>::max())) {
                bad_request("debug_forced_token_ids entries must be nonnegative 32-bit token IDs",
                            "debug_forced_token_ids");
            }
            out.debug_forced_token_ids.push_back(item.get<sinfer::TokenId>());
        }
    }
}

Json completion_base_chunk(const std::string& id, const std::string& model,
                           std::int64_t created) {
    return Json{
        {"id", id}, {"object", "text_completion"}, {"created", created}, {"model", model}};
}

Json base_chunk(const std::string& id, const std::string& model, std::int64_t created) {
    return Json{
        {"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model}};
}

Json tool_calls_json(const std::vector<ToolCall>& tool_calls, bool include_index) {
    Json out = Json::array();
    for (std::size_t i = 0; i < tool_calls.size(); ++i) {
        const ToolCall& call = tool_calls[i];
        Json item            = {{"id", call.id},
                                {"type", "function"},
                                {"function", Json{{"name", call.name}, {"arguments", call.arguments_json}}}};
        if (include_index) { item["index"] = static_cast<int>(i); }
        out.push_back(std::move(item));
    }
    return out;
}

std::string sse_event(const Json& payload) { return "data: " + dump_lossy(payload) + "\n\n"; }

} // namespace

void parse_openai_enable_thinking(const OJson& body, GenerationRequest& out) {
    if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object() &&
        body.at("chat_template_kwargs").contains("enable_thinking") &&
        !body.at("chat_template_kwargs").at("enable_thinking").is_null()) {
        const OJson& value = body.at("chat_template_kwargs").at("enable_thinking");
        if (!value.is_boolean()) {
            bad_request("chat_template_kwargs.enable_thinking must be a boolean or null",
                        "chat_template_kwargs");
        }
        out.enable_thinking       = value.get<bool>();
        out.enable_thinking_param = "chat_template_kwargs.enable_thinking";
    }
}

std::optional<bool> parse_openai_preserve_thinking(const OJson& body, bool allow_effort_kwarg) {
    std::optional<bool> top_level;
    if (body.contains("preserve_thinking") && !body.at("preserve_thinking").is_null()) {
        if (!body.at("preserve_thinking").is_boolean()) {
            bad_request("preserve_thinking must be a boolean or null", "preserve_thinking");
        }
        top_level = body.at("preserve_thinking").get<bool>();
    }

    std::optional<bool> template_value;
    if (body.contains("chat_template_kwargs")) {
        const OJson& kwargs = body.at("chat_template_kwargs");
        if (!kwargs.is_object()) {
            bad_request("chat_template_kwargs must be an object", "chat_template_kwargs");
        }
        for (auto it = kwargs.begin(); it != kwargs.end(); ++it) {
            // `enable_thinking` is where every other server takes Qwen3's thinking
            // switch, and this engine has always had the switch -- it just read it
            // only from the top level, so a client that put it where the model card
            // says to got its whole request refused.
            if (it.key() != "preserve_thinking" && it.key() != "enable_thinking" &&
                !(allow_effort_kwarg && it.key() == "reasoning_effort") && !it.value().is_null()) {
                bad_request("chat_template_kwargs." + it.key() + " is not supported",
                            "chat_template_kwargs", "chat_template_option_not_supported");
            }
        }
        if (kwargs.contains("preserve_thinking") && !kwargs.at("preserve_thinking").is_null()) {
            if (!kwargs.at("preserve_thinking").is_boolean()) {
                bad_request("chat_template_kwargs.preserve_thinking must be a boolean or null",
                            "chat_template_kwargs");
            }
            template_value = kwargs.at("preserve_thinking").get<bool>();
        }
    }

    if (top_level && template_value && *top_level != *template_value) {
        bad_request("conflicting preserve_thinking values", "preserve_thinking",
                    "conflicting_template_option");
    }
    return template_value ? template_value : top_level;
}

void parse_openai_reasoning_effort(const OJson& body, GenerationRequest& out) {
    if (!body.contains("reasoning_effort") || body.at("reasoning_effort").is_null()) { return; }
    if (!body.at("reasoning_effort").is_string()) {
        bad_request("reasoning_effort must be a string or null", "reasoning_effort");
    }
    const std::string value = body.at("reasoning_effort").get<std::string>();
    const std::optional<RequestedReasoningEffort> effort = parse_requested_reasoning_effort(value);
    if (!effort) {
        bad_request("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or "
                    "max",
                    "reasoning_effort");
    }
    out.reasoning_effort       = *effort;
    out.reasoning_effort_param = "reasoning_effort";
}

// The prompt a /v1/completions body carries. OpenAI allows a string, a list of strings, a
// token list, or a list of token lists; the batch forms are one request per prompt, and this
// server answers one prompt per request, so a single-element list is accepted as the string it
// wraps and anything longer is refused rather than silently answering only the first.
std::string parse_completion_prompt(const OJson& body) {
    if (!body.contains("prompt")) { bad_request("missing required field: prompt", "prompt"); }
    const OJson& prompt = body.at("prompt");
    if (prompt.is_string()) { return prompt.get<std::string>(); }
    if (prompt.is_array()) {
        if (prompt.size() == 1 && prompt.front().is_string()) {
            return prompt.front().get<std::string>();
        }
        if (!prompt.empty() && prompt.front().is_number_integer()) {
            bad_request("prompt must be text; pre-tokenized prompts are not supported", "prompt",
                        "token_prompt_not_supported");
        }
        bad_request("prompt must be a string or a one-element list; this server answers one "
                    "prompt per request",
                    "prompt", "prompt_batch_not_supported");
    }
    bad_request("prompt must be a string", "prompt");
}

void reject_unsupported_completion_features(const OJson& body) {
    if (body.contains("parallel_decoding") && body["parallel_decoding"] != false) {
        bad_request("parallel_decoding is only available on chat completions", "parallel_decoding");
    }
    // Each of these changes what the response means, so answering without them would be
    // answering a different question than the one asked.
    for (const char* key : {"echo", "suffix", "best_of"}) {
        if (body.contains(key) && !body.at(key).is_null()) {
            const OJson& value = body.at(key);
            const bool inert  = (value.is_boolean() && !value.get<bool>()) ||
                               (value.is_number_integer() && value.get<int>() <= 1 &&
                                std::string_view(key) == "best_of");
            if (inert) { continue; }
            ApiError error;
            error.message = std::string(key) + " is not supported";
            error.param   = key;
            error.code    = "completion_option_not_supported";
            throw ApiException(std::move(error));
        }
    }
}

std::string parse_json_response_format(const OJson& format, const std::string& param, bool flat_schema) {
    if (!format.is_object() || !format.contains("type") || !format["type"].is_string()) {
        bad_request(param + " must contain a string type", param);
    }
    const auto type = format["type"].get<std::string>();
    if (type == "text") { return {}; }
    if (type == "json_object") { return R"({"type":"object"})"; }
    if (type != "json_schema") { bad_request(param + " type must be text, json_object, or json_schema", param); }
    if (!flat_schema && (!format.contains("json_schema") || !format["json_schema"].is_object())) {
        bad_request(param + ".json_schema must be an object", param);
    }
    const auto& spec = flat_schema ? format : format["json_schema"];
    if (!spec.contains("schema") || !(spec["schema"].is_object() || spec["schema"].is_boolean())) {
        bad_request(param + " schema must be an object or boolean", param);
    }
    if (spec.contains("strict") && !spec["strict"].is_boolean()) {
        bad_request(param + " strict must be boolean", param);
    }
    if (spec.contains("name") && (!spec["name"].is_string() || spec["name"].get<std::string>().empty())) {
        bad_request(param + " name must be a nonempty string", param);
    }
    return spec["schema"].dump();
}

namespace {

/// The tools of a natively rendered request whose list the strict checks refuse (RequestLimits::native_chat), for the
/// reply side only (the call parser's parameter types, tool constraints): read as Qwen4's encoder reads a tools list
/// (_normalize_tools) -- an entry's `function` object is the function whatever its `type`, an object without one is
/// the function itself -- and any non-empty string is a name. Entries this cannot name are left out here; the encoder
/// renders or refuses them itself.
void parse_native_tools(const OJson& body, GenerationRequest& out) {
    out.tools.clear();
    if (!body.contains("tools") || !body.at("tools").is_array()) { return; }
    for (const OJson& item : body.at("tools")) {
        if (!item.is_object()) { continue; }
        const OJson& fn = item.contains("function") && item.at("function").is_object() ? item.at("function") : item;
        if (!fn.contains("name") || !fn.at("name").is_string() || fn.at("name").get_ref<const std::string&>().empty()) {
            continue;
        }
        ToolDefinition tool;
        tool.name = fn.at("name").get<std::string>();
        TemplateToolFields rendered{.name = tool.name};
        if (fn.contains("description") && fn.at("description").is_string()) {
            tool.description     = fn.at("description").get<std::string>();
            rendered.description = tool.description;
        }
        if (fn.contains("parameters") && fn.at("parameters").is_object()) {
            rendered.parameters  = fn.at("parameters");
            tool.parameters_json = rendered.parameters.dump();
        } else {
            tool.parameters_json = R"({"type":"object","properties":{}})";
        }
        if (fn.contains("strict") && fn.at("strict").is_boolean()) {
            tool.strict     = fn.at("strict").get<bool>();
            tool.strict_set = true;
            rendered.strict = tool.strict;
        }
        tool.definition_json = template_tool_json(rendered);
        out.tools.push_back(std::move(tool));
    }
}

/// Whether a natively rendered body carries a media part (image_url, video_url, input_audio, or the encoder's
/// image / video / audio / audio_url spellings): media is prepared
/// from the parsed messages, so the strict message checks must pass for it.
bool native_body_has_media(const OJson& body) {
    if (!body.contains("messages") || !body.at("messages").is_array()) { return false; }
    for (const OJson& message : body.at("messages")) {
        if (!message.is_object() || !message.contains("content") || !message.at("content").is_array()) { continue; }
        for (const OJson& part : message.at("content")) {
            if (!part.is_object()) { continue; }
            const auto type = part.find("type");
            if (type == part.end() || !type->is_string()) { continue; }
            const std::string& name = type->get_ref<const std::string&>();
            if (name == "image_url" || name == "video_url" || name == "input_audio" || name == "image" ||
                name == "video" || name == "audio" || name == "audio_url") {
                return true;
            }
        }
    }
    return false;
}

/// chat_template_kwargs.reasoning_effort of a natively rendered request: the encoder's own keyword, which wins over
/// the top-level field (SGLang pops it into request.reasoning_effort). "off" is Qwen4's spelling of no thinking.
void parse_native_effort_kwarg(const OJson& body, GenerationRequest& out) {
    if (!body.contains("chat_template_kwargs") || !body.at("chat_template_kwargs").is_object()) { return; }
    const OJson& kwargs = body.at("chat_template_kwargs");
    if (!kwargs.contains("reasoning_effort") || kwargs.at("reasoning_effort").is_null()) { return; }
    if (!kwargs.at("reasoning_effort").is_string()) {
        bad_request("chat_template_kwargs.reasoning_effort must be a string or null", "chat_template_kwargs");
    }
    const std::string value = kwargs.at("reasoning_effort").get<std::string>();
    const std::optional<RequestedReasoningEffort> effort =
        value == "off" ? std::optional(RequestedReasoningEffort::None) : parse_requested_reasoning_effort(value);
    if (!effort) {
        bad_request("chat_template_kwargs.reasoning_effort must be one of xhigh, high, low or off",
                    "chat_template_kwargs");
    }
    out.reasoning_effort       = *effort;
    out.reasoning_effort_param = "chat_template_kwargs.reasoning_effort";
}

} // namespace

GenerationRequest parse_chat_completion_request(const OJson& body, const RequestLimits& limits) {
    require_object(body);
    GenerationRequest out;
    parse_output_features(body, out);
    if (const auto cap = get_int(body, "thinking_token_budget")) {
        if (*cap < 0) { bad_request("thinking_token_budget must be nonnegative", "thinking_token_budget"); }
        out.thinking_token_budget = static_cast<std::uint32_t>(*cap);
    }
    out.parallel_decoding = get_bool(body, "parallel_decoding", false);
    if (out.parallel_decoding && (!body.contains("response_format") ||
        !body["response_format"].is_object() || body["response_format"].value("type", "") != "json_schema")) {
        bad_request("parallel_decoding requires response_format.type=json_schema", "parallel_decoding");
    }
    if (!body.contains("model") || !body.at("model").is_string() ||
        body.at("model").get<std::string>().empty()) {
        bad_request("missing required field: model", "model");
    }
    out.model = body.at("model").get<std::string>();

    if (limits.native_chat && !limits.raw_chat) {
        // The renderer reads messages and tools from the body itself; what the strict checks refuse and the
        // checkpoint's encoder renders is not refused here (RequestLimits::native_chat).
        try {
            parse_tools(body, out);
        } catch (const ApiException&) {
            parse_native_tools(body, out);
        }
        parse_tool_choice(body, out);
        out.parallel_tool_calls = get_bool(body, "parallel_tool_calls", true);
        try {
            parse_messages(body, out);
        } catch (const ApiException&) {
            // Media parts are prepared from the parsed messages, so a body with media must parse; for text the
            // encoder reads the body itself.
            if (native_body_has_media(body)) { throw; }
            out.messages.clear();
        }
    } else if (!limits.raw_chat) {
        parse_tools(body, out);
        parse_tool_choice(body, out);
        out.parallel_tool_calls = get_bool(body, "parallel_tool_calls", true);
        parse_messages(body, out);
    } else {
        collect_raw_chat_images(body, out);
    }
    parse_stop(body, out, limits);
    parse_sampling(body, out);

    out.stream = get_bool(body, "stream", false);
    if (body.contains("stream_options") && !body.at("stream_options").is_null()) {
        if (!body.at("stream_options").is_object()) {
            bad_request("stream_options must be an object", "stream_options");
        }
        out.include_usage = get_bool(body.at("stream_options"), "include_usage", false);
    }
    if (!limits.raw_chat) {
        parse_openai_enable_thinking(body, out);
        if (body.contains("enable_thinking") && !body.at("enable_thinking").is_null()) {
            out.enable_thinking       = get_bool(body, "enable_thinking", false);
            out.enable_thinking_param = "enable_thinking";
        }
        parse_openai_reasoning_effort(body, out);
        if (limits.native_chat) { parse_native_effort_kwarg(body, out); }
        out.preserve_thinking = parse_openai_preserve_thinking(body, limits.native_chat);
    }

    parse_max_tokens(body, "max_completion_tokens", limits, out);
    if (!out.max_tokens_set) { parse_max_tokens(body, "max_tokens", limits, out); }
    if (!out.max_tokens_set) { out.max_tokens = limits.default_max_tokens; }
    return out;
}

static Json chat_completion_payload(const std::string& id, const std::string& model,
                                          std::int64_t created, const std::string& content,
                                          const std::string& reasoning, const char* finish_reason,
                                          const CompletionUsage& usage,
                                          const TokenDetail& detail) {
    Json message = {{"role", "assistant"},
                    {"content", content.empty() && detail.null_empty_content ? Json(nullptr) : Json(content)}};
    if (!reasoning.empty()) { message["reasoning_content"] = reasoning; }
    Json choice = {{"index", 0}, {"message", std::move(message)},
                   {"finish_reason", finish_reason}};
    if (detail.include_logprobs) {
        Json entries = Json::array();
        for (std::size_t i = 0; i < detail.logprobs.size(); ++i) {
            const std::string& text = i < detail.texts.size() ? detail.texts[i] : std::string{};
            // `bytes` carries the token exactly as the model emitted it. `token` is
            // the same bytes as a string and may not be valid UTF-8 on its own -- a
            // character wider than one byte is split across tokens -- so the dump
            // substitutes U+FFFD there while these stay exact.
            Json raw = Json::array();
            for (const unsigned char byte : text) { raw.push_back(static_cast<int>(byte)); }
            Json top = Json::array();
            if (i < detail.completion_scores.size()) {
                for (const auto& candidate : detail.completion_scores[i].top) {
                    const auto& candidate_text = detail.score_texts.at(candidate.token_id);
                    Json bytes = Json::array();
                    for (unsigned char byte : candidate_text) bytes.push_back(static_cast<int>(byte));
                    top.push_back({{"token", candidate_text}, {"logprob", candidate.logprob}, {"bytes", std::move(bytes)}});
                }
            }
            entries.push_back(Json{{"token", text},
                                   {"logprob", detail.logprobs[i]},
                                   {"bytes", std::move(raw)},
                                   {"top_logprobs", std::move(top)}});
        }
        choice["logprobs"] = Json{{"content", std::move(entries)}};
    }
    if (detail.include_token_ids) { choice["token_ids"] = detail.completion_token_ids; }
    if (!detail.lora_versions.empty()) { choice["lora_versions"] = detail.lora_versions; }
    if (detail.include_routed_experts) {
        // Rollout Routing Replay: little-endian int16 rows, C order [tokens, layers, top_k].
        const std::size_t row_len = static_cast<std::size_t>(detail.routed_layers) * detail.routed_top_k;
        const std::size_t tokens  = row_len == 0 ? 0 : detail.routed_experts.size() / row_len;
        std::vector<std::uint8_t> bytes(detail.routed_experts.size() * 2);
        for (std::size_t i = 0; i < detail.routed_experts.size(); ++i) {
            const auto value = static_cast<std::uint16_t>(detail.routed_experts[i]);
            bytes[2 * i]     = static_cast<std::uint8_t>(value & 0xFF);
            bytes[2 * i + 1] = static_cast<std::uint8_t>(value >> 8);
        }
        // Json is nlohmann::json (std::map keys, sorted): "data" serialises first, as verifiers'
        // raw-text parser requires ("routed_experts":{"data":"...).
        choice["routed_experts"] = Json{
            {"data", routed_base64(bytes)},
            {"shape", Json::array({tokens, detail.routed_layers, detail.routed_top_k})},
            {"start", detail.routed_start},
            {"dtype", "int16"}};
    }
    Json payload = {
        {"id", id},
        {"object", "chat.completion"},
        {"created", created},
        {"model", model},
        {"choices", Json::array({std::move(choice)})},
        {"usage", Json{{"prompt_tokens", usage.prompt_tokens},
                       {"completion_tokens", usage.completion_tokens},
                       {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
                       {"prompt_tokens_details", Json{{"cached_tokens", usage.cached_tokens}}}}}};
    if (usage.reasoning_tokens) {
        payload["usage"]["completion_tokens_details"] = Json{{"reasoning_tokens", *usage.reasoning_tokens}};
    }
    // The prompt's ids sit at the top level, where vLLM puts them, because they
    // belong to the request rather than to any one choice.
    if (detail.include_token_ids) { payload["prompt_token_ids"] = detail.prompt_token_ids; }
    if (!detail.prompt_scores.empty()) {
        Json scores = Json::array();
        for (const auto& score : detail.prompt_scores) {
            if (score.selected.token_id < 0) { scores.push_back(nullptr); continue; }
            Json candidates = Json::object();
            auto add = [&](const TokenLogprob& candidate) {
                candidates[std::to_string(candidate.token_id)] = {
                    {"logprob", candidate.logprob}, {"rank", candidate.rank},
                    {"decoded_token", detail.score_texts.at(candidate.token_id)}};
            };
            add(score.selected);
            for (const auto& candidate : score.top) add(candidate);
            scores.push_back(std::move(candidates));
        }
        payload["prompt_logprobs"] = std::move(scores);
    }
    return payload;
}

std::string make_chat_completion_response(const std::string& id, const std::string& model,
                                          std::int64_t created, const std::string& content,
                                          const std::string& reasoning, const char* finish_reason,
                                          const CompletionUsage& usage, const TokenDetail& detail) {
    return dump_lossy(chat_completion_payload(id, model, created, content, reasoning, finish_reason, usage, detail));
}

std::string make_chat_completion_tool_response(const std::string& id, const std::string& model,
                                               std::int64_t created, const std::string& content,
                                               const std::string& reasoning,
                                               const std::vector<ToolCall>& tool_calls,
                                               const CompletionUsage& usage, const TokenDetail& detail,
                                               const char* finish_reason) {
    Json payload = chat_completion_payload(id, model, created, content, reasoning, finish_reason, usage, detail);
    Json& message = payload["choices"][0]["message"];
    if (content.empty()) { message["content"] = nullptr; }
    message["tool_calls"] = tool_calls_json(tool_calls, false);
    return dump_lossy(payload);
}

std::string make_chat_chunk_token_detail(const std::string& id, const std::string& model,
                                         std::int64_t created, const TokenDetail& detail, bool include_usage) {
    Json payload = chat_completion_payload(id, model, created, "", "", "", {}, detail);
    payload["object"] = "chat.completion.chunk";
    Json& choice = payload["choices"][0];
    choice.erase("message");
    choice["delta"] = Json::object();
    choice["finish_reason"] = nullptr;
    payload.erase("usage");
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_role(const std::string& id, const std::string& model,
                                 std::int64_t created, bool include_usage) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array({Json{{"index", 0},
                                           {"delta", Json{{"role", "assistant"}, {"content", ""}}},
                                           {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_reasoning(const std::string& id, const std::string& model,
                                      std::int64_t created, const std::string& delta_text,
                                      bool include_usage) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array({Json{{"index", 0},
                                           {"delta", Json{{"reasoning_content", delta_text}}},
                                           {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_content(const std::string& id, const std::string& model,
                                    std::int64_t created, const std::string& delta_text,
                                    bool include_usage) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array(
        {Json{{"index", 0}, {"delta", Json{{"content", delta_text}}}, {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_tool_calls(const std::string& id, const std::string& model,
                                       std::int64_t created,
                                       const std::vector<ToolCall>& tool_calls,
                                       bool include_usage) {
    Json payload = base_chunk(id, model, created);
    payload["choices"] =
        Json::array({Json{{"index", 0},
                          {"delta", Json{{"tool_calls", tool_calls_json(tool_calls, true)}}},
                          {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_tool_call_deltas(const std::string& id, const std::string& model, std::int64_t created,
                                             const std::vector<ToolCallDelta>& deltas, bool include_usage) {
    Json calls = Json::array();
    for (const ToolCallDelta& delta : deltas) {
        Json item = Json::object();
        Json function = Json::object();
        if (delta.opens) {
            item["id"]       = delta.id;
            item["type"]     = "function";
            function["name"] = delta.name;
        }
        item["index"] = delta.index;
        if (delta.arguments) { function["arguments"] = *delta.arguments; }
        item["function"] = std::move(function);
        calls.push_back(std::move(item));
    }
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array(
        {Json{{"index", 0}, {"delta", Json{{"tool_calls", std::move(calls)}}}, {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_chat_chunk_final(const std::string& id, const std::string& model,
                                  std::int64_t created, const char* finish_reason,
                                  bool include_usage, const std::string& parallel_decoding_details) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array(
        {Json{{"index", 0}, {"delta", Json::object()}, {"finish_reason", finish_reason}}});
    if (include_usage) { payload["usage"] = nullptr; }
    if (!parallel_decoding_details.empty()) payload["parallel_decoding"] = Json::parse(parallel_decoding_details);
    return sse_event(payload);
}

std::string make_chat_chunk_usage(const std::string& id, const std::string& model,
                                  std::int64_t created, const CompletionUsage& usage) {
    Json payload       = base_chunk(id, model, created);
    payload["choices"] = Json::array();
    payload["usage"]   = Json{{"prompt_tokens", usage.prompt_tokens},
                              {"completion_tokens", usage.completion_tokens},
                              {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
                              {"prompt_tokens_details", Json{{"cached_tokens", usage.cached_tokens}}}};
    if (usage.reasoning_tokens) {
        payload["usage"]["completion_tokens_details"] = Json{{"reasoning_tokens", *usage.reasoning_tokens}};
    }
    return sse_event(payload);
}

std::string sse_done() { return "data: [DONE]\n\n"; }

namespace {
// The served context, under vLLM's name and OpenRouter's, so clients that size prompts from
// the listing find it whichever they read.
void add_context_fields(Json& model, std::uint32_t max_model_len) {
    if (max_model_len == 0) { return; }
    model["max_model_len"]  = max_model_len;
    model["context_length"] = max_model_len;
}
} // namespace

std::string make_models_list(const std::string& model_id, std::int64_t created,
                             const std::vector<std::string>& adapters, std::uint32_t max_model_len) {
    Json base = Json{{"id", model_id}, {"object", "model"}, {"created", created}, {"owned_by", "surogate"}};
    add_context_fields(base, max_model_len);
    Json data = Json::array({std::move(base)});
    // Adapters are selectable model ids, so they belong in the listing: a client
    // discovers what it may put in `model`, and an adapter that is loaded but
    // invisible here cannot be found by anything that enumerates first.
    for (const std::string& adapter : adapters) {
        Json entry = Json{{"id", adapter},
                          {"object", "model"},
                          {"created", created},
                          {"owned_by", "surogate"},
                          {"parent", model_id}};
        add_context_fields(entry, max_model_len);
        data.push_back(std::move(entry));
    }
    const Json payload = {{"object", "list"}, {"data", std::move(data)}};
    return dump_lossy(payload);
}

std::string make_model_object(const std::string& model_id, std::int64_t created,
                              std::uint32_t max_model_len) {
    Json payload = {
        {"id", model_id}, {"object", "model"}, {"created", created}, {"owned_by", "surogate"}};
    add_context_fields(payload, max_model_len);
    return dump_lossy(payload);
}

std::string make_error_body(const ApiError& error) {
    if (error.numeric_code != 0) {
        // vLLM's ErrorResponse.model_dump(): message, type, param, code (an int).
        OJson err     = {{"message", error.message}, {"type", error.type}};
        err["param"]  = error.param.empty() ? OJson(nullptr) : OJson(error.param);
        err["code"]   = error.numeric_code;
        return OJson{{"error", err}}.dump();
    }
    Json err     = {{"message", error.message}, {"type", error.type}};
    err["param"] = error.param.empty() ? Json(nullptr) : Json(error.param);
    err["code"]  = error.code.empty() ? Json(nullptr) : Json(error.code);
    return Json{{"error", err}}.dump();
}

std::string make_tokenize_response(const std::vector<sinfer::TokenId>& tokens, std::uint32_t max_model_len,
                                   const std::vector<std::string>* token_texts) {
    Json out{{"count", tokens.size()}, {"max_model_len", max_model_len}, {"tokens", tokens}};
    if (token_texts != nullptr) {
        Json bytes = Json::array();
        for (const std::string& text : *token_texts) {
            Json raw = Json::array();
            for (const unsigned char byte : text) { raw.push_back(static_cast<int>(byte)); }
            bytes.push_back(std::move(raw));
        }
        out["token_strs"]  = *token_texts;
        out["token_bytes"] = std::move(bytes);
    }
    return dump_lossy(out);
}

GenerationRequest parse_completion_request(const OJson& body, const RequestLimits& limits) {
    require_object(body);
    reject_unsupported_completion_features(body);

    GenerationRequest out;
    if (!body.contains("model") || !body.at("model").is_string() ||
        body.at("model").get<std::string>().empty()) {
        bad_request("missing required field: model", "model");
    }
    out.model      = body.at("model").get<std::string>();
    out.raw_prompt = parse_completion_prompt(body);

    OJson options = body;
    if (auto count = get_int(body, "logprobs")) {
        if (*count < 0 || *count > 20) bad_request("logprobs must be between 0 and 20", "logprobs");
        options["logprobs"] = true;
        options["top_logprobs"] = *count;
    }
    parse_stop(options, out, limits);
    parse_sampling(body, out);

    out.stream = get_bool(body, "stream", false);
    if (body.contains("stream_options") && !body.at("stream_options").is_null()) {
        if (!body.at("stream_options").is_object()) {
            bad_request("stream_options must be an object", "stream_options");
        }
        out.include_usage = get_bool(body.at("stream_options"), "include_usage", false);
    }

    parse_max_tokens(body, "max_tokens", limits, out);
    if (!out.max_tokens_set && limits.vllm_max_tokens) {
        // vLLM's CompletionRequest: max_tokens defaults to 16 (the OpenAI default), "max_tokens": null too
        // (completion/protocol.py:61 and normalize_null_max_tokens), and is then checked like a given value.
        out.max_tokens       = kVllmCompletionDefaultMaxTokens;
        out.max_tokens_set   = true;
        out.max_tokens_param = "max_tokens";
    }
    if (!out.max_tokens_set) { out.max_tokens = limits.default_max_tokens; }
    return out;
}

std::string make_completion_response(const std::string& id, const std::string& model,
                                     std::int64_t created, const std::string& text,
                                     const char* finish_reason, const CompletionUsage& usage, const TokenDetail& detail) {
    Json payload = {
        {"id", id},
        {"object", "text_completion"},
        {"created", created},
        {"model", model},
        {"choices", Json::array({Json{{"index", 0},
                                      {"text", text},
                                      {"logprobs", nullptr},
                                      {"finish_reason", finish_reason}}})},
        {"usage", Json{{"prompt_tokens", usage.prompt_tokens},
                       {"completion_tokens", usage.completion_tokens},
                       {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
                       {"prompt_tokens_details", Json{{"cached_tokens", usage.cached_tokens}}}}}};
    const Json chat = chat_completion_payload(id, model, created, "", "", "", {}, detail);
    if (chat.contains("prompt_logprobs")) payload["prompt_logprobs"] = chat["prompt_logprobs"];
    if (detail.include_token_ids) {
        payload["prompt_token_ids"] = detail.prompt_token_ids;
        payload["choices"][0]["token_ids"] = detail.completion_token_ids;
    }
    if (!detail.lora_versions.empty()) { payload["choices"][0]["lora_versions"] = detail.lora_versions; }
    // Rollout Routing Replay (return_routed_experts): the same choice.routed_experts object as the chat routes
    // ({"data", "shape" [n, layers, top_k], "start", "dtype" "int16"}). Absent unless requested.
    if (detail.include_routed_experts) { payload["choices"][0]["routed_experts"] = chat["choices"][0]["routed_experts"]; }
    if (detail.include_logprobs) {
        Json tokens = Json::array(), probabilities = Json::array(), top = Json::array(), offsets = Json::array();
        std::size_t offset = detail.text_offset;
        for (const auto& entry : chat["choices"][0]["logprobs"]["content"]) {
            tokens.push_back(entry["token"]);
            probabilities.push_back(entry["logprob"]);
            offsets.push_back(offset);
            const auto text = entry["token"].get<std::string>();
            for (unsigned char byte : text) offset += (byte & 0xc0) != 0x80;
            Json alternatives = Json::object();
            for (const auto& candidate : entry["top_logprobs"]) alternatives[candidate["token"].get<std::string>()] = candidate["logprob"];
            top.push_back(std::move(alternatives));
        }
        payload["choices"][0]["logprobs"] = {{"tokens", std::move(tokens)},
            {"token_logprobs", std::move(probabilities)}, {"top_logprobs", std::move(top)}, {"text_offset", std::move(offsets)}};
    }
    return dump_lossy(payload);
}

std::string make_completion_chunk_token_detail(const std::string& id, const std::string& model,
    std::int64_t created, const TokenDetail& detail, bool include_usage) {
    Json payload = Json::parse(make_completion_response(id, model, created, "", "", {}, detail));
    payload["choices"][0]["finish_reason"] = nullptr;
    payload.erase("usage");
    if (include_usage) payload["usage"] = nullptr;
    return sse_event(payload);
}

std::string make_completion_chunk_text(const std::string& id, const std::string& model,
                                       std::int64_t created, const std::string& delta_text,
                                       bool include_usage) {
    Json payload       = completion_base_chunk(id, model, created);
    payload["choices"] = Json::array({Json{{"index", 0},
                                           {"text", delta_text},
                                           {"logprobs", nullptr},
                                           {"finish_reason", nullptr}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_completion_chunk_final(const std::string& id, const std::string& model,
                                        std::int64_t created, const char* finish_reason,
                                        bool include_usage) {
    Json payload       = completion_base_chunk(id, model, created);
    payload["choices"] = Json::array({Json{{"index", 0},
                                           {"text", ""},
                                           {"logprobs", nullptr},
                                           {"finish_reason", finish_reason}}});
    if (include_usage) { payload["usage"] = nullptr; }
    return sse_event(payload);
}

std::string make_completion_chunk_usage(const std::string& id, const std::string& model,
                                        std::int64_t created, const CompletionUsage& usage) {
    Json payload       = completion_base_chunk(id, model, created);
    payload["choices"] = Json::array();
    payload["usage"]   = Json{{"prompt_tokens", usage.prompt_tokens},
                              {"completion_tokens", usage.completion_tokens},
                              {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
                              {"prompt_tokens_details", Json{{"cached_tokens", usage.cached_tokens}}}};
    return sse_event(payload);
}

std::string new_completion_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> dist;
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "%016llx", static_cast<unsigned long long>(dist(rng)));
    return "cmpl-" + std::string(buf.data());
}

std::string new_chat_completion_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> dist;
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "%016llx", static_cast<unsigned long long>(dist(rng)));
    return "chatcmpl-" + std::string(buf.data());
}

std::int64_t unix_time_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace sinfer::serve
