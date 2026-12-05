#include "family/impl/frontend/qwen4_render.h"

#include <algorithm>
#include <map>
#include <utility>

namespace sinfer::family::frontend_internal::qwen4 {
namespace {

using inkling::py_json_dumps_unicode;
using inkling::py_json_loads;

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd   = "<|im_end|>";
constexpr std::string_view kThinkO  = "<think>";
constexpr std::string_view kThinkC  = "</think>";
constexpr std::string_view kToolO   = "<tool_call>";
constexpr std::string_view kToolC   = "</tool_call>";

// Python type names, for the reference's error texts.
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

// dict.get(key) on a value the reference calls .get on: anything but a dict raises AttributeError there.
const PyValue* get(const PyValue& object, std::string_view key) {
    if (!object.is_object()) {
        throw RequestError("'" + type_name(object) + "' object has no attribute 'get'");
    }
    return object.find(key);
}

// `x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)` (_as_text).
std::string as_text(const PyValue& value) {
    return value.is_string() ? value.text : py_json_dumps_unicode(value);
}

// A segment's text must be a str (Qwen4Tokenizer.tokenize_segment raises TypeError otherwise); empty text adds none.
void push(std::vector<Segment>& segments, std::string text, bool special) {
    if (text.empty()) { return; }
    segments.push_back({std::move(text), special});
}

void push_value(std::vector<Segment>& segments, const PyValue* value, bool special) {
    // `if not text: return` first: None, "", 0, False, [] and {} add nothing; any other non-str fails tokenizing.
    if (value == nullptr || !value->truthy()) { return; }
    if (!value->is_string()) {
        throw RequestError("text must be str, got " + type_name(*value));
    }
    push(segments, value->text, special);
}

std::string_view py_lstrip(std::string_view text) {
    const std::string_view stripped = inkling::py_strip(text);
    if (stripped.empty()) { return {}; }
    return text.substr(static_cast<std::size_t>(stripped.data() - text.data()));
}

// _render_content.
void render_content(std::vector<Segment>& segments, const PyValue* content) {
    if (content == nullptr || content->is_null()) { return; }
    if (content->is_string()) {
        push(segments, content->text, false);
        return;
    }
    if (content->is_array()) {
        for (const PyValue& part : content->items) {
            if (part.is_string()) {
                push(segments, part.text, false);
                continue;
            }
            const PyValue* type_value = get(part, "type");
            const std::string type    = type_value != nullptr && type_value->is_string() ? type_value->text : "";
            if (type_value != nullptr && type_value->is_string() && type == "text") {
                push_value(segments, part.find("text"), false);
            } else if (type == "image" || type == "image_url") {
                push(segments, "<|vision_start|><|image_pad|><|vision_end|>", true);
            } else if (type == "video" || type == "video_url") {
                push(segments, "<|vision_start|><|video_pad|><|vision_end|>", true);
            } else if (type == "audio" || type == "audio_url") {
                push(segments, "<|audio_start|><|audio_pad|><|audio_end|>", true);
            } else {
                throw RequestError("unsupported content part type: " +
                                   (type_value == nullptr ? std::string("None") : as_text(*type_value)));
            }
        }
        return;
    }
    push(segments, as_text(*content), false);
}

// _reasoning_to_text.
std::string reasoning_to_text(const PyValue* reasoning) {
    if (reasoning == nullptr || reasoning->is_null()) { return {}; }
    if (reasoning->is_string()) { return reasoning->text; }
    if (reasoning->is_array()) {
        std::string out;
        for (const PyValue& part : reasoning->items) {
            if (part.is_string()) {
                out += part.text;
            } else if (part.is_object()) {
                const PyValue* type = part.find("type");
                if (type == nullptr || type->is_null() || (type->is_string() && type->text == "text")) {
                    const PyValue* text = part.find("text");
                    if (text == nullptr) { continue; } // .get("text", "")
                    if (!text->is_string()) {          // "".join over a non-str
                        throw RequestError("sequence item: expected str instance, " + type_name(*text) + " found");
                    }
                    out += text->text;
                } else {
                    out += as_text(part);
                }
            } else {
                out += as_text(part);
            }
        }
        return out;
    }
    return as_text(*reasoning);
}

// _normalize_arguments (strict_arguments = True).
std::vector<std::pair<std::string, const PyValue*>> normalize_arguments(const PyValue* arguments, PyValue& holder) {
    std::vector<std::pair<std::string, const PyValue*>> pairs;
    if (arguments == nullptr || arguments->is_null()) { return pairs; }
    const PyValue* value = arguments;
    if (arguments->is_string()) {
        const std::string_view stripped = inkling::py_strip(arguments->text);
        if (stripped.empty()) { return pairs; }
        try {
            holder = py_json_loads(stripped);
        } catch (const RequestError&) {
            throw RequestError("tool arguments not valid JSON: " + py_json_dumps_unicode(*arguments));
        }
        value = &holder;
    }
    if (value->is_object()) {
        for (std::size_t i = 0; i < value->keys.size(); ++i) { pairs.emplace_back(value->keys[i], &value->items[i]); }
        return pairs;
    }
    if (value->is_array()) {
        for (const PyValue& item : value->items) {
            if (!item.is_object()) { throw RequestError("list argument element must be dict, got " + as_text(item)); }
            for (std::size_t i = 0; i < item.keys.size(); ++i) { pairs.emplace_back(item.keys[i], &item.items[i]); }
        }
        return pairs;
    }
    throw RequestError("unsupported arguments type: <class '" + type_name(*value) + "'>");
}

// _tool_call_segments.
void render_tool_call(std::vector<Segment>& segments, const PyValue& call) {
    const PyValue* function = call.is_object() ? call.find("function") : nullptr;
    const PyValue* name     = nullptr;
    const PyValue* args     = nullptr;
    if (function != nullptr && function->is_object()) {
        name = function->find("name");
        args = function->find("arguments");
    } else {
        name = get(call, "name");
        args = call.find("arguments");
    }
    std::string name_text;
    if (name != nullptr) {
        if (!name->is_string()) { throw RequestError("sequence item 1: expected str instance, " + type_name(*name) + " found"); }
        name_text = name->text;
    }
    PyValue holder;
    const auto pairs = normalize_arguments(args, holder);
    std::string body = "<function=" + name_text + ">\n";
    for (const auto& [key, value] : pairs) {
        body += "<parameter=" + key + ">\n" + as_text(*value) + "\n</parameter>\n";
    }
    body += "</function>\n";
    segments.push_back({std::string(kToolO) + "\n", true});
    segments.push_back({std::move(body), false});
    segments.push_back({std::string(kToolC), true});
}

// _render_assistant.
void render_assistant(std::vector<Segment>& segments, const PyValue& message) {
    push(segments, std::string(kImStart) + "assistant\n", true);
    std::vector<Segment> content;
    render_content(content, message.find("content"));
    // Outer data-text boundaries trimmed up to the first control segment (emptied segments dropped: they add no ids).
    for (Segment& segment : content) {
        if (segment.text.empty()) { continue; }
        if (segment.special) { break; }
        segment.text = std::string(py_lstrip(segment.text));
        if (!segment.text.empty()) { break; }
    }
    for (auto it = content.rbegin(); it != content.rend(); ++it) {
        if (it->text.empty()) { continue; }
        if (it->special) { break; }
        it->text = std::string(inkling::py_rstrip(it->text));
        if (!it->text.empty()) { break; }
    }
    push(segments, std::string(kThinkO), true);
    push(segments, std::string(inkling::py_strip(reasoning_to_text(message.find("reasoning_content")))), false);
    push(segments, std::string(kThinkC), true);
    for (Segment& segment : content) { push(segments, std::move(segment.text), segment.special); }
    if (const PyValue* calls = message.find("tool_calls"); calls != nullptr && calls->truthy()) {
        if (!calls->is_array()) { throw RequestError("tool_calls must be a list"); }
        for (const PyValue& call : calls->items) { render_tool_call(segments, call); }
    }
    push(segments, std::string(kImEnd), true);
    push(segments, "\n", true);
}

// str(x) for an id that is not a str: Python spells True / False / None and floats / ints as repr does, which
// json.dumps matches for numbers; booleans and None differ.
std::string py_str(const PyValue& value) {
    switch (value.kind) {
    case PyValue::Kind::String: return value.text;
    case PyValue::Kind::Bool: return value.boolean ? "True" : "False";
    case PyValue::Kind::Null: return "None";
    case PyValue::Kind::Int: return value.text;
    case PyValue::Kind::Float: return inkling::py_float_repr(value.number);
    default: return py_json_dumps_unicode(value); // containers: never a call id that matches
    }
}

// _tool_call_id_index: call id -> (1-based position, function name or null).
std::map<std::string, std::pair<int, const PyValue*>> tool_call_ids(const PyValue* calls) {
    std::map<std::string, std::pair<int, const PyValue*>> index;
    if (calls == nullptr || !calls->is_array()) { return index; }
    int position = 0;
    for (const PyValue& call : calls->items) {
        ++position;
        if (!call.is_object()) { continue; }
        const PyValue* id = call.find("id");
        if (id == nullptr || id->is_null()) { continue; }
        const std::string key = py_str(*id); // str(call_id)
        if (index.contains(key)) { continue; }
        const PyValue* function = call.find("function");
        const PyValue* name     = function != nullptr && function->is_object() ? function->find("name") : call.find("name");
        index.emplace(key, std::make_pair(position, name));
    }
    return index;
}

// _reorder_tool_results.
std::vector<PyValue> reorder_tool_results(const std::vector<PyValue>& messages) {
    std::vector<PyValue> out;
    std::map<std::string, std::pair<int, const PyValue*>> index;
    std::size_t i = 0;
    const std::size_t n = messages.size();
    const auto role_of = [](const PyValue& m) -> std::string {
        const PyValue* role = get(m, "role");
        return role != nullptr && role->is_string() ? role->text : "";
    };
    while (i < n) {
        const PyValue& m = messages[i];
        const std::string role = role_of(m);
        if (role == "assistant") {
            index = tool_call_ids(m.find("tool_calls"));
            out.push_back(m);
            ++i;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }
        struct Entry { int position; int offset; const PyValue* message; const PyValue* name; };
        std::vector<Entry> run;
        bool unresolved = false;
        int offset      = 0;
        while (i < n && role_of(messages[i]) == "tool") {
            const PyValue& tm = messages[i];
            const PyValue* cid = tm.find("tool_call_id");
            if (cid == nullptr) { cid = tm.find("id"); }
            const auto found = cid != nullptr && !cid->is_null() ? index.find(py_str(*cid)) : index.end();
            if (found == index.end()) {
                unresolved = true;
                run.push_back({0, offset, &tm, nullptr});
            } else {
                run.push_back({found->second.first, offset, &tm, found->second.second});
            }
            ++offset;
            ++i;
        }
        if (unresolved) {
            for (const Entry& e : run) { out.push_back(*e.message); }
            continue;
        }
        std::stable_sort(run.begin(), run.end(), [](const Entry& a, const Entry& b) {
            return a.position != b.position ? a.position < b.position : a.offset < b.offset;
        });
        for (const Entry& e : run) {
            PyValue resolved = *e.message;
            if (e.name != nullptr && !e.name->is_null()) {
                resolved.set("tool", *e.name);
                if (resolved.find("name") != nullptr) { resolved.set("name", *e.name); }
            }
            out.push_back(std::move(resolved));
        }
    }
    return out;
}

// _normalize_tools.
std::vector<PyValue> normalize_tools(const PyValue* tools) {
    std::vector<PyValue> out;
    if (tools == nullptr || !tools->truthy()) { return out; }
    if (!tools->is_array()) { throw RequestError("tools must be a list"); }
    for (const PyValue& t : tools->items) {
        if (!t.is_object()) { throw RequestError("unsupported tool spec: " + as_text(t)); }
        const PyValue* type     = t.find("type");
        const PyValue* function = t.find("function");
        if (type != nullptr && type->is_string() && type->text == "function" && function != nullptr) {
            out.push_back(t);
        } else if (function != nullptr) {
            PyValue wrapped = PyValue::object();
            wrapped.set("type", PyValue::from_string("function"));
            wrapped.set("function", *function);
            out.push_back(std::move(wrapped));
        } else {
            PyValue wrapped = PyValue::object();
            wrapped.set("type", PyValue::from_string("function"));
            wrapped.set("function", t);
            out.push_back(std::move(wrapped));
        }
    }
    return out;
}

void render_tools_block(std::vector<Segment>& segments, const std::vector<PyValue>& tools) {
    push(segments,
         "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
         true);
    for (const PyValue& tool : tools) {
        push(segments, py_json_dumps_unicode(tool), false);
        push(segments, "\n", true);
    }
    push(segments, "</tools>\n\nIf you choose to call a function, use exactly this format:\n", true);
    push(segments, std::string(kToolO) + "\n", true);
    push(segments,
         "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
         false);
    push(segments, std::string(kToolC), true);
}

void render_system(std::vector<Segment>& segments, const PyValue& message, const std::vector<PyValue>* tools) {
    push(segments, std::string(kImStart) + "system\n", true);
    std::vector<Segment> content;
    render_content(content, message.find("content"));
    const bool any_text = std::any_of(content.begin(), content.end(), [](const Segment& s) { return !s.text.empty(); });
    for (Segment& s : content) { segments.push_back(std::move(s)); }
    if (tools != nullptr && !tools->empty()) {
        if (any_text) { push(segments, "\n\n", true); }
        render_tools_block(segments, *tools);
    }
    push(segments, std::string(kImEnd) + "\n", true);
}

const std::vector<std::string> kRoles   = {"system", "user", "assistant", "tool"};
const std::vector<std::string> kEfforts = {"xhigh", "high", "low", "off"};

} // namespace

std::string effective_reasoning_effort(const EncodeOptions& options) {
    if (options.reasoning_effort &&
        std::find(kEfforts.begin(), kEfforts.end(), *options.reasoning_effort) == kEfforts.end()) {
        throw RequestError("unsupported reasoning_effort value: '" + *options.reasoning_effort +
                           "', expected one of ('xhigh', 'high', 'low', 'off')");
    }
    const std::string effort = options.reasoning_effort.value_or("");
    if (!options.enable_thinking.has_value()) { return effort.empty() ? "high" : effort; }
    if (!*options.enable_thinking) {
        if (effort.empty() || effort == "off") { return "off"; }
    } else {
        if (effort.empty()) { return "high"; }
        if (effort != "off") { return effort; }
    }
    throw RequestError("conflict thinking settings: enable_thinking=" +
                       std::string(*options.enable_thinking ? "True" : "False") + " reasoning_effort='" + effort + "' ");
}

std::vector<Segment> encode(const PyValue& messages, const PyValue* tools, const EncodeOptions& options) {
    const std::string effort = effective_reasoning_effort(options);
    if (!messages.is_array()) { throw RequestError("messages must be a list"); }
    // normalize_messages.
    std::vector<PyValue> msgs = messages.items;
    for (PyValue& m : msgs) {
        const PyValue* role = get(m, "role");
        if (role == nullptr) { throw RequestError("'role'"); } // m["role"] raises KeyError
        if (role->is_string() && role->text == "developer") { m.set("role", PyValue::from_string("system")); }
        role = m.find("role");
        if (!role->is_string() || std::find(kRoles.begin(), kRoles.end(), role->text) == kRoles.end()) {
            throw RequestError("unsupported message role: " + as_text(*role) +
                               ", expected ('system', 'user', 'assistant', 'tool')");
        }
        if (m.find("reasoning_content") == nullptr) {
            if (const PyValue* reasoning = m.find("reasoning")) {
                PyValue copy = *reasoning;
                m.set("reasoning_content", std::move(copy));
                m.erase("reasoning");
            }
        }
    }
    if (!options.preserve_thinking.value_or(true)) {
        std::ptrdiff_t last_user = -1;
        for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(msgs.size()) - 1; i >= 0; --i) {
            const PyValue* role = msgs[static_cast<std::size_t>(i)].find("role");
            if (role != nullptr && role->is_string() && role->text == "user") {
                last_user = i;
                break;
            }
        }
        for (std::ptrdiff_t i = 0; i < last_user; ++i) {
            PyValue& m = msgs[static_cast<std::size_t>(i)];
            if (m.find("role")->text == "assistant") { m.set("reasoning_content", PyValue::array()); }
        }
    }
    msgs = reorder_tool_results(msgs);

    std::vector<Segment> segments;
    const std::vector<PyValue> tools_norm = normalize_tools(tools);
    // Every effort level has its instruction: a leading system turn of its own.
    PyValue instruction = PyValue::object();
    instruction.set("role", PyValue::from_string("system"));
    instruction.set("content", PyValue::from_string("Reasoning effort is set to " + effort + "."));
    msgs.insert(msgs.begin(), std::move(instruction));
    // The tools go to the first message, a system turn (the instruction's).
    for (std::size_t i = 0; i < msgs.size(); ++i) {
        const PyValue& m = msgs[i];
        const std::string role = m.find("role")->text;
        if (role == "system") {
            render_system(segments, m, i == 0 && !tools_norm.empty() ? &tools_norm : nullptr);
        } else if (role == "user") {
            push(segments, std::string(kImStart) + "user\n", true);
            render_content(segments, m.find("content"));
            push(segments, std::string(kImEnd) + "\n", true);
        } else if (role == "assistant") {
            render_assistant(segments, m);
        } else {
            push(segments, std::string(kImStart) + "tool\n", true);
            render_content(segments, m.find("content"));
            push(segments, "\n" + std::string(kImEnd) + "\n", true);
        }
    }
    if (options.add_generation_prompt) {
        push(segments, std::string(kImStart) + "assistant\n", true);
        push(segments, std::string(kThinkO), true);
        if (effort == "off") { push(segments, std::string(kThinkC), true); }
    }
    return segments;
}

std::vector<int> segment_ids(const std::vector<Segment>& segments, const SegmentEncoder& encode_segment) {
    std::vector<int> ids;
    for (const Segment& segment : segments) {
        if (segment.text.empty()) { continue; }
        const std::vector<int> piece = encode_segment(segment.text, segment.special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    return ids;
}

} // namespace sinfer::family::frontend_internal::qwen4
