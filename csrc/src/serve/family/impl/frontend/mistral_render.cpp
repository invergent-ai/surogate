#include "family/impl/frontend/mistral_render.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace sinfer::family::frontend_internal::mistral {
namespace {

using inkling::py_json_dumps_unicode;
using inkling::py_json_loads;

constexpr std::string_view kMessageJoin = "\n\n"; // between merged messages (_msg_join_str)
constexpr std::string_view kChunkJoin   = "";     // between one message's text parts (V15 _chunk_join_str)

std::string type_name(const PyValue& value) {
    switch (value.kind) {
    case PyValue::Kind::Null: return "NoneType";
    case PyValue::Kind::Bool: return "bool";
    case PyValue::Kind::Int: return "int";
    case PyValue::Kind::Float: return "float";
    case PyValue::Kind::String: return "str";
    case PyValue::Kind::Array: return "list";
    case PyValue::Kind::Object: return "dict";
    }
    return "object";
}

enum class Role { System, User, Assistant, Tool };

/// A content piece after ChatCompletionRequest.from_openai: a TextChunk, a ThinkChunk or an ImageURLChunk.
struct Chunk {
    enum class Kind : std::uint8_t { Text, Think, Image } kind = Kind::Text;
    std::string text;
    bool closed = true;     // ThinkChunk.closed
    std::size_t image = 0;  // an ImageURLChunk's image: its index among the request's image parts (body order)
};

/// Message content: None, a str, or a list of chunks.
struct Content {
    enum class Kind { None, Text, Chunks } kind = Kind::None;
    std::string text;
    std::vector<Chunk> chunks;

    /// Python truthiness of the content (None, "" and [] are false).
    [[nodiscard]] bool truthy() const noexcept {
        return kind == Kind::Text ? !text.empty() : kind == Kind::Chunks ? !chunks.empty() : false;
    }
};

struct Call {
    std::string id;
    std::string name;
    std::string arguments; // normalised JSON text (InstructRequestNormalizer._normalize_json_content)
};

struct Message {
    Role role = Role::User;
    Content content;
    std::vector<Call> calls;
    bool has_calls = false; // tool_calls was a (possibly empty) list
    std::string tool_call_id;
    bool prefix = false;    // continue_final_message on the last assistant message
};

const std::string& require_string(const PyValue* value, const std::string& what) {
    if (value == nullptr || !value->is_string()) {
        throw RequestError(what + " must be a string, got " + (value == nullptr ? std::string("nothing") : type_name(*value)));
    }
    return value->text;
}

const char* role_label(Role role) {
    return role == Role::System ? "system" : role == Role::User ? "user" : role == Role::Assistant ? "assistant" : "tool";
}

/// BaseMessage._content_from_openai with the chunk types the role takes (MistralRequestValidatorV15). `images` counts
/// the request's image parts so far: each one is numbered in body order.
Content convert_content(const PyValue* raw, Role role, std::size_t& images) {
    Content out;
    if (raw == nullptr || raw->is_null()) { return out; }
    if (raw->is_string()) {
        out.kind = Content::Kind::Text;
        out.text = raw->text;
        return out;
    }
    if (!raw->is_array()) { throw RequestError("Unknown content type: " + type_name(*raw)); }
    out.kind = Content::Kind::Chunks;
    for (const PyValue& part : raw->items) {
        if (!part.is_object()) {
            throw RequestError("Content chunk must be a mapping, got " + type_name(part) + ".");
        }
        const PyValue* type = part.find("type");
        if (type == nullptr || type->is_null()) { throw RequestError("Content chunk must have a type field."); }
        if (!type->is_string()) { throw RequestError("Content chunk type must be a string."); }
        if (type->text == "text") {
            out.chunks.push_back(Chunk{.kind = Chunk::Kind::Text, .text = require_string(part.find("text"), "text")});
        } else if (type->text == "thinking") {
            if (role != Role::Assistant) {
                throw RequestError("ThinkChunk cannot be used in " + std::string(role_label(role)) + " message.");
            }
            Chunk chunk{.kind = Chunk::Kind::Think, .text = require_string(part.find("thinking"), "thinking")};
            if (const PyValue* closed = part.find("closed"); closed != nullptr && !closed->is_null()) {
                if (closed->kind != PyValue::Kind::Bool) { throw RequestError("closed must be a boolean"); }
                chunk.closed = closed->boolean;
            }
            out.chunks.push_back(std::move(chunk));
        } else if (type->text == "image_url") {
            // ImageURLChunk.from_openai, then the message models' validators: user and tool messages only.
            if (part.find("image_url") == nullptr) {
                throw RequestError("image_url must be provided for image_url chunks.");
            }
            if (role == Role::System || role == Role::Assistant) {
                throw RequestError("ImageURLChunk cannot be used in " + std::string(role_label(role)) + " message.");
            }
            out.chunks.push_back(Chunk{.kind = Chunk::Kind::Image, .image = images++});
        } else if (type->text == "image" || type->text == "input_audio" || type->text == "audio_url") {
            throw RequestError("content of type '" + type->text + "' is not supported for this model");
        } else {
            throw RequestError("'" + type->text + "' is not a valid ChunkTypes");  // ChunkTypes(value)
        }
    }
    return out;
}

/// json.loads(text) re-spelled by json.dumps(ensure_ascii=False), or nullopt where json.loads raises.
std::optional<std::string> respell_json(const std::string& text) {
    try {
        return py_json_dumps_unicode(py_json_loads(text));
    } catch (const RequestError&) { return std::nullopt; }
}

/// FunctionCall.arguments after its validator and _normalize_json_content: a dict is dumped, None is "{}", a str
/// that parses is re-spelled, any other str is kept.
std::string normalise_arguments(const PyValue* arguments) {
    if (arguments == nullptr || arguments->is_null()) { return "{}"; }
    if (arguments->is_object()) { return py_json_dumps_unicode(*arguments); }
    if (!arguments->is_string()) {
        throw RequestError("function.arguments must be a string, got " + type_name(*arguments));
    }
    if (arguments->text.empty()) { return "{}"; }
    return respell_json(arguments->text).value_or(arguments->text);
}

bool valid_function_name(std::string_view name) {
    if (name.empty() || name.size() > 64) { return false; }
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

Message convert_message(const PyValue& value, std::size_t& images) {
    if (!value.is_object()) { throw RequestError("message must be an object, got " + type_name(value)); }
    const PyValue* role_value = value.find("role");
    if (role_value == nullptr || !role_value->is_string()) { throw RequestError("message role must be a string"); }
    const std::string& role = role_value->text;
    Message out;
    // mistral_common knows no developer role; it carries what a system message does.
    if (role == "system" || role == "developer") {
        out.role = Role::System;
    } else if (role == "user") {
        out.role = Role::User;
    } else if (role == "assistant") {
        out.role = Role::Assistant;
    } else if (role == "tool") {
        out.role = Role::Tool;
    } else {
        throw RequestError("Unsupported message role: '" + role + "'");
    }
    if (out.role == Role::Assistant) {
        out.content = convert_content(value.find("content"), Role::Assistant, images);
        // AssistantMessage.from_openai: reasoning_content / reasoning become a leading closed ThinkChunk.
        const PyValue* reasoning_content = value.find("reasoning_content");
        const PyValue* reasoning         = value.find("reasoning");
        if (reasoning_content != nullptr && reasoning_content->is_null()) { reasoning_content = nullptr; }
        if (reasoning != nullptr && reasoning->is_null()) { reasoning = nullptr; }
        const PyValue* thinking = reasoning != nullptr ? reasoning : reasoning_content;
        if (reasoning != nullptr && reasoning_content != nullptr &&
            (!reasoning->is_string() || !reasoning_content->is_string() || reasoning->text != reasoning_content->text)) {
            throw RequestError("`reasoning_content` and `reasoning` should be equal.");
        }
        if (thinking != nullptr && thinking->truthy()) {
            const std::string text = require_string(thinking, "reasoning_content");
            if (out.content.kind == Content::Kind::Chunks &&
                std::any_of(out.content.chunks.begin(), out.content.chunks.end(),
                            [](const Chunk& c) { return c.kind == Chunk::Kind::Think; })) {
                throw RequestError("Message cannot have both thinking chunks in `content` and a top-level `reasoning` "
                                   "or `reasoning_content` field.");
            }
            Chunk chunk{.kind = Chunk::Kind::Think, .text = text};
            if (out.content.kind == Content::Kind::Text) {
                out.content.chunks = {std::move(chunk), Chunk{.kind = Chunk::Kind::Text, .text = out.content.text}};
                out.content.text.clear();
            } else {
                out.content.chunks.insert(out.content.chunks.begin(), std::move(chunk));
            }
            out.content.kind = Content::Kind::Chunks;
        }
        if (const PyValue* calls = value.find("tool_calls"); calls != nullptr && !calls->is_null()) {
            if (!calls->is_array()) { throw RequestError("tool_calls must be a list, got " + type_name(*calls)); }
            out.has_calls = true;
            for (const PyValue& call : calls->items) {
                if (!call.is_object()) { throw RequestError("tool call must be an object"); }
                const PyValue* function = call.find("function");
                if (function == nullptr || !function->is_object()) { throw RequestError("tool call needs a function"); }
                Call parsed;
                if (const PyValue* id = call.find("id"); id != nullptr && !id->is_null()) {
                    parsed.id = require_string(id, "tool call id");
                } else {
                    parsed.id = "null"; // ToolCall.id's default
                }
                parsed.name      = require_string(function->find("name"), "function.name");
                parsed.arguments = normalise_arguments(function->find("arguments"));
                out.calls.push_back(std::move(parsed));
            }
        }
        return out;
    }
    const PyValue* content = value.find("content");
    if (content == nullptr) {
        throw RequestError("content must be provided for " + std::string(role_label(out.role)) + " messages.");
    }
    if (out.role == Role::Tool) {
        const PyValue* id = value.find("tool_call_id");
        if (id == nullptr) { throw RequestError("tool_call_id must be provided for tool messages."); }
        if (!id->is_null()) { out.tool_call_id = require_string(id, "tool_call_id"); }
        if (content->is_null()) { throw RequestError("tool message content must be a string or a list"); }
    }
    if (out.role == Role::User && content->is_null()) { throw RequestError("user message content must be a string or a list"); }
    out.content = convert_content(content, out.role, images);
    return out;
}

/// _aggregate_content_chunks_impl: text from different messages joined with "\n\n", a message's own text parts with
/// "", empty text skipped, think and image chunks kept in place. Only text: a str.
Content aggregate(const std::vector<const Content*>& contents) {
    Content out;
    std::vector<Chunk> all;
    std::string current;
    bool has_current = false;
    const auto flush = [&] {
        if (has_current) {
            all.push_back(Chunk{.kind = Chunk::Kind::Text, .text = std::move(current)});
            current.clear();
            has_current = false;
        }
    };
    for (const Content* content : contents) {
        bool separate = has_current;
        if (!content->truthy()) { continue; }
        if (content->kind == Content::Kind::Text) {
            if (separate) { current += kMessageJoin; }
            current += content->text;
            has_current = true;
            continue;
        }
        for (const Chunk& chunk : content->chunks) {
            if (chunk.kind == Chunk::Kind::Text) {
                if (chunk.text.empty()) { continue; }
                if (has_current) { current += separate ? kMessageJoin : kChunkJoin; }
                current += chunk.text;
                has_current = true;
                separate    = false;
            } else {
                flush();
                all.push_back(chunk);
            }
        }
    }
    if (all.empty()) {
        out.kind = Content::Kind::Text;
        out.text = std::move(current);
        return out;
    }
    flush();
    out.kind   = Content::Kind::Chunks;
    out.chunks = std::move(all);
    return out;
}

/// InstructRequestNormalizerV15._aggregate_messages over the converted messages.
std::vector<Message> normalise(std::vector<Message> messages) {
    std::vector<Message> out;
    std::vector<std::string> latest_call_ids;
    std::size_t begin = 0;
    while (begin < messages.size()) {
        std::size_t end = begin + 1;
        while (end < messages.size() && messages[end].role == messages[begin].role) { ++end; }
        const Role role = messages[begin].role;
        if (role == Role::User || role == Role::Assistant) {
            std::vector<const Content*> contents;
            for (std::size_t i = begin; i < end; ++i) { contents.push_back(&messages[i].content); }
            Message merged;
            merged.role    = role;
            merged.content = aggregate(contents);
            for (std::size_t i = begin; i < end; ++i) {
                merged.has_calls = merged.has_calls || !messages[i].calls.empty();
                merged.prefix    = merged.prefix || messages[i].prefix;
                for (Call& call : messages[i].calls) { merged.calls.push_back(std::move(call)); }
            }
            if (role == Role::Assistant) {
                for (const Call& call : merged.calls) { latest_call_ids.push_back(call.id); }
            }
            out.push_back(std::move(merged));
        } else if (role == Role::System) {
            for (std::size_t i = begin; i < end; ++i) {
                Message system;
                system.role    = Role::System;
                system.content = aggregate({&messages[i].content});
                out.push_back(std::move(system));
            }
        } else {
            // Tool results keep their own text, ordered as the latest assistant turn's calls (then as sent).
            std::vector<Message> results;
            for (std::size_t i = begin; i < end; ++i) {
                Message result;
                result.role         = Role::Tool;
                result.content      = aggregate({&messages[i].content});
                result.tool_call_id = messages[i].tool_call_id;
                results.push_back(std::move(result));
            }
            std::map<std::string, std::size_t> call_index, result_index;
            for (std::size_t i = 0; i < latest_call_ids.size(); ++i) { call_index[latest_call_ids[i]] = i; }
            for (std::size_t i = 0; i < results.size(); ++i) { result_index[results[i].tool_call_id] = i; }
            constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
            std::stable_sort(results.begin(), results.end(), [&](const Message& a, const Message& b) {
                const auto key = [&](const Message& m) {
                    const std::string id = m.tool_call_id.empty() ? std::string("null") : m.tool_call_id;
                    const auto at        = call_index.find(id);
                    return std::pair(at == call_index.end() ? kNone : at->second, result_index.at(m.tool_call_id));
                };
                return key(a) < key(b);
            });
            for (Message& result : results) { out.push_back(std::move(result)); }
            latest_call_ids.clear();
        }
        begin = end;
    }
    return out;
}

const char* role_name(Role role) {
    switch (role) {
    case Role::System: return "system";
    case Role::User: return "user";
    case Role::Assistant: return "assistant";
    case Role::Tool: return "tool";
    }
    return "?";
}

/// MistralRequestValidatorV15 (test mode): the structural checks.
void validate(const std::vector<Message>& messages) {
    if (messages.empty()) { throw RequestError("Conversation must have at least one message"); }
    if (messages.size() == 1) {
        if (messages[0].role != Role::User && messages[0].role != Role::System) {
            throw RequestError("Conversation must start with a user message or system message");
        }
    } else if (messages[0].role == Role::Tool) {
        throw RequestError("Conversation must start with a user message or system message");
    }
    if (messages.size() > 1) {
        const Message& last = messages.back();
        if (last.role != Role::User && last.role != Role::Tool && !(last.role == Role::Assistant && last.prefix)) {
            throw RequestError(std::string("Expected last role User or Tool (or Assistant with prefix) for serving but got ") +
                               role_name(last.role));
        }
    }
    for (std::size_t i = 1; i < messages.size(); ++i) {
        const Role previous = messages[i - 1].role, current = messages[i].role;
        const bool ok = previous == Role::System    ? current != Role::Tool
                        : previous == Role::User    ? current != Role::Tool
                        : previous == Role::Assistant ? current != Role::System
                                                      : current != Role::System;
        if (!ok) {
            throw RequestError(std::string("Unexpected role '") + role_name(current) + "' after role '" +
                               role_name(previous) + "'");
        }
    }
    std::set<std::string> expected, observed;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const Message& message = messages[i];
        if (message.role == Role::Tool) {
            if (message.tool_call_id.empty() || message.tool_call_id == "null") {
                throw RequestError("Tool call id must be a non-empty string other than 'null'.");
            }
            if (observed.count(message.tool_call_id) != 0) { throw RequestError("Duplicate tool call id in tool results"); }
            if (expected.count(message.tool_call_id) == 0) { throw RequestError("Unexpected tool call id in tool results"); }
            observed.insert(message.tool_call_id);
        } else if (message.role == Role::Assistant) {
            if (expected.size() != observed.size()) {
                throw RequestError("Not the same number of function calls and responses");
            }
            expected.clear();
            observed.clear();
            if (!message.content.truthy() && message.calls.empty()) {
                throw RequestError("Assistant message must have either content or tool_calls, but not none.");
            }
            if (message.prefix && i + 1 != messages.size()) {
                throw RequestError("Assistant message with prefix True must be last message");
            }
            for (const Call& call : message.calls) {
                if (!valid_function_name(call.name)) {
                    throw RequestError("Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a "
                                       "maximum length of 64.");
                }
                if (call.id.empty() || call.id == "null") {
                    throw RequestError("Tool call id must be a non-empty string other than 'null'.");
                }
                if (expected.count(call.id) != 0) { throw RequestError("Duplicate tool call id in assistant message"); }
                expected.insert(call.id);
            }
        } else if (message.role == Role::System && message.content.kind == Content::Kind::None) {
            throw RequestError("System prompt must have content");
        }
    }
}

/// The tool list as Tool.model_dump(exclude={"function": {"strict"}}) writes it.
PyValue dump_tools(const PyValue& tools) {
    if (!tools.is_array()) { throw RequestError("tools must be a list, got " + type_name(tools)); }
    PyValue out = PyValue::array();
    for (const PyValue& tool : tools.items) {
        if (!tool.is_object()) { throw RequestError("tool must be an object, got " + type_name(tool)); }
        if (const PyValue* type = tool.find("type"); type != nullptr && !(type->is_string() && type->text == "function")) {
            throw RequestError("tool type must be 'function'");
        }
        const PyValue* function = tool.find("function");
        if (function == nullptr || !function->is_object()) { throw RequestError("tool.function must be an object"); }
        PyValue dumped = PyValue::object();
        dumped.set("name", PyValue::from_string(require_string(function->find("name"), "function.name")));
        const PyValue* description = function->find("description");
        dumped.set("description", PyValue::from_string(description == nullptr || description->is_null()
                                                           ? std::string()
                                                           : require_string(description, "function.description")));
        const PyValue* parameters = function->find("parameters");
        if (parameters != nullptr && !parameters->is_null() && !parameters->is_object()) {
            throw RequestError("function.parameters must be an object, got " + type_name(*parameters));
        }
        dumped.set("parameters", parameters == nullptr || parameters->is_null() ? PyValue::object() : *parameters);
        PyValue entry = PyValue::object();
        entry.set("type", PyValue::from_string("function"));
        entry.set("function", std::move(dumped));
        out.items.push_back(std::move(entry));
    }
    return out;
}

class Writer {
public:
    Writer(const TextEncoder& encode, const SpecialTokens& special, std::span<const ImageGrid> grids,
           std::vector<std::size_t>* image_order)
        : encode_(encode), special_(special), grids_(grids), image_order_(image_order) {}

    void token(int id) { ids_.push_back(id); }
    void text(std::string_view text) {
        if (text.empty()) { return; }
        const std::vector<int> ids = encode_(text);
        ids_.insert(ids_.end(), ids.begin(), ids.end());
    }
    /// _encode_content_chunks / a str content. `force_img_first`: _maybe_put_image_first -- text chunks then one image
    /// at the end write the image first (user and tool messages).
    void content(const Content& content, bool force_img_first = false) {
        if (content.kind == Content::Kind::Text) {
            text(content.text);
            return;
        }
        const std::vector<Chunk>& chunks = content.chunks;
        const bool image_first = force_img_first && chunks.size() >= 2 && chunks.back().kind == Chunk::Kind::Image &&
                                 std::all_of(chunks.begin(), chunks.end() - 1,
                                             [](const Chunk& c) { return c.kind == Chunk::Kind::Text; });
        if (image_first) { chunk(chunks.back()); }
        for (std::size_t i = 0; i + (image_first ? 1 : 0) < chunks.size(); ++i) { chunk(chunks[i]); }
    }
    std::vector<int> take() { return std::move(ids_); }

private:
    void chunk(const Chunk& chunk) {
        switch (chunk.kind) {
        case Chunk::Kind::Text: text(chunk.text); return;
        case Chunk::Kind::Think:
            token(special_.think);
            text(chunk.text);
            if (chunk.closed) { token(special_.think_end); }
            return;
        case Chunk::Kind::Image: {
            if (!special_.has_image_tokens()) { throw RequestError("images are not supported for this model"); }
            if (chunk.image >= grids_.size()) {
                throw RequestError("image " + std::to_string(chunk.image) + " of the request was not prepared");
            }
            const std::vector<int> tokens = image_tokens(grids_[chunk.image], special_);
            ids_.insert(ids_.end(), tokens.begin(), tokens.end());
            if (image_order_ != nullptr) { image_order_->push_back(chunk.image); }
            return;
        }
        }
    }

    const TextEncoder& encode_;
    const SpecialTokens& special_;
    std::span<const ImageGrid> grids_;
    std::vector<std::size_t>* image_order_;
    std::vector<int> ids_;
};

std::string_view trim_ascii(std::string_view text) {
    const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
    while (!text.empty() && space(text.front())) { text.remove_prefix(1); }
    while (!text.empty() && space(text.back())) { text.remove_suffix(1); }
    return text;
}

std::string_view rtrim_ascii(std::string_view text) {
    const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
    while (!text.empty() && space(text.back())) { text.remove_suffix(1); }
    return text;
}

constexpr std::string_view kToolCalls = "[TOOL_CALLS]";
constexpr std::string_view kArgs      = "[ARGS]";
constexpr std::string_view kCallId    = "[CALL_ID]";
constexpr std::string_view kThink     = "[THINK]";
constexpr std::string_view kThinkEnd  = "[/THINK]";

} // namespace

SpecialTokens SpecialTokens::resolve(const std::function<std::optional<int>(std::string_view)>& token_id) {
    SpecialTokens out;
    std::string missing;
    const auto need = [&](int& slot, std::string_view spelling) {
        const std::optional<int> id = token_id(spelling);
        if (!id) {
            if (!missing.empty()) { missing += ", "; }
            missing += spelling;
            return;
        }
        slot = *id;
    };
    need(out.bos, "<s>");
    need(out.eos, "</s>");
    need(out.inst, "[INST]");
    need(out.inst_end, "[/INST]");
    need(out.tools, "[AVAILABLE_TOOLS]");
    need(out.tools_end, "[/AVAILABLE_TOOLS]");
    need(out.tool_results, "[TOOL_RESULTS]");
    need(out.tool_results_end, "[/TOOL_RESULTS]");
    need(out.tool_calls, "[TOOL_CALLS]");
    need(out.args, "[ARGS]");
    need(out.system, "[SYSTEM_PROMPT]");
    need(out.system_end, "[/SYSTEM_PROMPT]");
    need(out.think, "[THINK]");
    need(out.think_end, "[/THINK]");
    need(out.settings, "[MODEL_SETTINGS]");
    need(out.settings_end, "[/MODEL_SETTINGS]");
    // Optional: a vocabulary without them takes no image.
    for (const auto& [slot, spelling] : {std::pair<int*, std::string_view>{&out.img, "[IMG]"},
                                         std::pair<int*, std::string_view>{&out.img_break, "[IMG_BREAK]"},
                                         std::pair<int*, std::string_view>{&out.img_end, "[IMG_END]"}}) {
        if (const std::optional<int> id = token_id(spelling)) { *slot = *id; }
    }
    if (!missing.empty()) { throw std::invalid_argument("vocabulary lacks the Mistral control tokens " + missing); }
    return out;
}

std::string effective_reasoning_effort(const EncodeOptions& options) {
    if (!options.reasoning_effort) { return "high"; } // model_settings_builder.reasoning_effort.default
    const std::string& effort = *options.reasoning_effort;
    if (effort != "low" && effort != "high" && effort != "max") {
        throw RequestError("reasoning_effort should be one of ['low', 'high', 'max'].");
    }
    return effort;
}

std::vector<int> image_tokens(const ImageGrid& grid, const SpecialTokens& special) {
    if (grid.width_tokens <= 0 || grid.height_tokens <= 0) { throw std::invalid_argument("empty image token grid"); }
    std::vector<int> out;
    out.reserve(static_cast<std::size_t>(grid.width_tokens + 1) * static_cast<std::size_t>(grid.height_tokens));
    for (int row = 0; row < grid.height_tokens; ++row) {
        out.insert(out.end(), static_cast<std::size_t>(grid.width_tokens), special.img);
        out.push_back(special.img_break);
    }
    out.back() = special.img_end;
    return out;
}

std::vector<std::size_t> find_image_placeholders(std::span<const int> ids, std::span<const ImageGrid> grids,
                                                 const SpecialTokens& special) {
    std::vector<std::size_t> found;
    if (grids.empty()) { return found; }
    found.reserve(grids.size());
    std::vector<int> pattern = image_tokens(grids[0], special);
    for (std::size_t start = 0; start < ids.size();) {
        if (start + pattern.size() <= ids.size() && std::equal(pattern.begin(), pattern.end(), ids.begin() + start)) {
            found.push_back(start);
            start += pattern.size();  // matches do not overlap
            if (found.size() == grids.size()) { return found; }
            pattern = image_tokens(grids[found.size()], special);
            continue;
        }
        ++start;
    }
    // PixtralMultiModalProcessor._validate_mm_placeholders, word for word.
    const std::string count = std::to_string(grids.size());
    throw RequestError("Expected there to be " + count + " prompt placeholders corresponding to " + count +
                       " image items, but instead found " + std::to_string(found.size()) +
                       " prompt placeholders! Make sure the implementation of `_apply_hf_processor_main` and "
                       "`_get_mm_fields_config` are consistent with each other.");
}

std::vector<int> render_chat(const PyValue& messages, const PyValue* tools, const EncodeOptions& options,
                             const TextEncoder& encode_text, const SpecialTokens& special,
                             std::span<const ImageGrid> image_grids, std::vector<std::size_t>* image_order) {
    if (!messages.is_array()) { throw RequestError("messages must be a list, got " + type_name(messages)); }
    const std::string effort = effective_reasoning_effort(options);
    std::vector<Message> converted;
    converted.reserve(messages.items.size());
    std::size_t images = 0;
    for (const PyValue& message : messages.items) { converted.push_back(convert_message(message, images)); }
    // continue_final_message: the last assistant message is a prefix (_map_continue_final_message).
    if (!options.add_generation_prompt && !converted.empty() && converted.back().role == Role::Assistant) {
        converted.back().prefix = true;
    }
    const std::vector<Message> request = normalise(std::move(converted));
    validate(request);
    std::optional<PyValue> tool_list;
    if (tools != nullptr && !tools->is_null()) { tool_list = dump_tools(*tools); }

    if (image_order != nullptr) { image_order->clear(); }
    Writer out(encode_text, special, image_grids, image_order);
    out.token(special.bos);
    const auto first_user = std::find_if(request.begin(), request.end(), [](const Message& m) { return m.role == Role::User; });
    for (auto it = request.begin(); it != request.end(); ++it) {
        const Message& message = *it;
        switch (message.role) {
        case Role::System:
            out.token(special.system);
            out.content(message.content, /*force_img_first=*/true);
            out.token(special.system_end);
            break;
        case Role::User:
            if (it == first_user) {
                // V13+: tools and settings go before the first user turn; an empty tool list writes no block.
                if (tool_list && !tool_list->items.empty()) {
                    out.token(special.tools);
                    out.text(py_json_dumps_unicode(*tool_list));
                    out.token(special.tools_end);
                }
                PyValue settings = PyValue::object();
                settings.set("reasoning_effort", PyValue::from_string(effort));
                out.token(special.settings);
                out.text(py_json_dumps_unicode(settings));
                out.token(special.settings_end);
            }
            out.token(special.inst);
            out.content(message.content, /*force_img_first=*/true);  // encode_chat_completion: always for user turns
            out.token(special.inst_end);
            break;
        case Role::Assistant:
            if (message.content.truthy()) {
                if (message.content.kind == Content::Kind::Text) {
                    // Only a prefix is continued by the model, so only its trailing spaces are stripped.
                    std::string_view text = message.content.text;
                    if (message.prefix) {
                        while (!text.empty() && text.back() == ' ') { text.remove_suffix(1); }
                    }
                    out.text(text);
                } else {
                    out.content(message.content);
                }
            }
            for (const Call& call : message.calls) {
                out.token(special.tool_calls);
                out.text(call.name);
                out.token(special.args);
                // _parse_json_content then json.dumps: a str that is not JSON is written as a JSON string.
                std::optional<std::string> arguments = respell_json(call.arguments);
                out.text(arguments ? *arguments : py_json_dumps_unicode(PyValue::from_string(call.arguments)));
            }
            if (!message.prefix) { out.token(special.eos); }
            break;
        case Role::Tool:
            out.token(special.tool_results);
            out.content(message.content, /*force_img_first=*/true);  // V13 encode_tool_message
            out.token(special.tool_results_end);
            break;
        }
    }
    return out.take();
}

ParsedToolCalls parse_tool_calls(std::string_view content) {
    ParsedToolCalls fallback;
    fallback.content = std::string(content);
    const std::size_t first = content.find(kToolCalls);
    if (first == std::string_view::npos) { return fallback; }

    ParsedToolCalls out;
    out.content = std::string(rtrim_ascii(content.substr(0, first)));
    std::size_t pos = first;
    while (pos != std::string_view::npos) {
        const std::size_t begin = pos + kToolCalls.size();
        const std::size_t next  = content.find(kToolCalls, begin);
        std::string_view body   = content.substr(begin, next == std::string_view::npos ? std::string_view::npos : next - begin);
        pos                     = next;
        // Repeated markers with nothing between them count as one.
        if (trim_ascii(body).empty()) { continue; }
        std::string_view name;
        std::string_view arguments;
        if (const std::size_t args = body.find(kArgs); args != std::string_view::npos) {
            name      = body.substr(0, args);
            arguments = body.substr(args + kArgs.size());
        } else if (const std::size_t brace = body.find('{'); brace != std::string_view::npos) {
            name      = body.substr(0, brace); // name{args}: the brace starts the arguments
            arguments = body.substr(brace);
        } else {
            return fallback;
        }
        if (const std::size_t id = name.find(kCallId); id != std::string_view::npos) { name = name.substr(0, id); }
        name      = trim_ascii(name);
        arguments = trim_ascii(arguments);
        if (name.empty() || name.find('[') != std::string_view::npos || name.find('{') != std::string_view::npos) {
            return fallback;
        }
        try {
            if (!py_json_loads(arguments).is_object()) { return fallback; }
        } catch (const RequestError&) { return fallback; }
        out.calls.push_back(ParsedCall{.name = std::string(name), .arguments = std::string(arguments)});
    }
    if (out.calls.empty()) { return fallback; }
    if (trim_ascii(out.content).empty()) { out.content.clear(); }
    return out;
}

ParsedReply parse_reply(std::string_view text) {
    ParsedReply out;
    std::string_view rest = text;
    if (rest.substr(0, kThink.size()) == kThink) {
        rest.remove_prefix(kThink.size());
        const std::size_t end = rest.find(kThinkEnd);
        out.reasoning = std::string(rest.substr(0, end));
        rest          = end == std::string_view::npos ? std::string_view{} : rest.substr(end + kThinkEnd.size());
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\n' || rest.front() == '\t' || rest.front() == '\r')) {
            rest.remove_prefix(1);
        }
    }
    ParsedToolCalls calls = parse_tool_calls(rest);
    out.content           = std::move(calls.content);
    out.calls             = std::move(calls.calls);
    return out;
}

} // namespace sinfer::family::frontend_internal::mistral
