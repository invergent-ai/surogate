// Contract test for the OpenAI serving layer: request parsing (string + parts
// content, unsupported-feature rejection), response/chunk/models/error
// serialization shapes, and finish_reason mapping. This is the schema boundary
// consumed by external OpenAI clients.

#include "serve/generation_service.h"
#include "serve/openai_schema.h"
#include "serve/request.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using Json = nlohmann::json;
using namespace sinfer::serve;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

bool throws_api(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException&) { return true; } catch (...) {
        return false;
    }
    return false;
}

std::string api_code(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException& error) { return error.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

RequestLimits default_limits() {
    RequestLimits limits;
    limits.default_max_tokens = 512;
    return limits;
}

ServeOptions default_server() { return ServeOptions{}; }

sinfer::PromptCapabilities effort_capabilities() {
    sinfer::PromptCapabilities capabilities;
    capabilities.enable_thinking                 = true;
    capabilities.reasoning_effort.low            = true;
    capabilities.reasoning_effort.medium         = true;
    capabilities.reasoning_effort.xhigh          = true;
    capabilities.reasoning_effort.default_effort = sinfer::ReasoningEffort::XHigh;
    return capabilities;
}

sinfer::OwnedMedia fake_media(const ContentPart& part) {
    sinfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? sinfer::MediaKind::Image : sinfer::MediaKind::Video;
    media.bytes.push_back(0);
    media.media_type = part.source.media_type;
    return media;
}

sinfer::PromptInput translate(const GenerationRequest& req) {
    const ServeOptions server = default_server();
    return to_prompt_input(req, resolve_prompt_semantics(req, server, effort_capabilities()),
                           fake_media);
}

std::string joined_text(const sinfer::ChatMessage& message) {
    std::string text;
    for (const sinfer::MessagePart& part : message.parts) {
        if (part.kind == sinfer::MessagePartKind::Text) { text += part.text; }
    }
    return text;
}

// Strip "data: " prefix and trailing blank line from an SSE event, returning the
// parsed JSON payload.
Json parse_sse(const std::string& event) {
    const std::string prefix = "data: ";
    const std::string suffix = "\n\n";
    if (event.rfind(prefix, 0) != 0 || event.size() < prefix.size() + suffix.size()) {
        throw std::runtime_error("bad SSE framing: " + event);
    }
    const std::string json =
        event.substr(prefix.size(), event.size() - prefix.size() - suffix.size());
    return Json::parse(json);
}

int test_parse_string_content() {
    int failures                = 0;
    const Json body             = {{"model", "qwen3.6-27b"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.model == "qwen3.6-27b", "model parsed");
    failures += check(req.messages.size() == 1, "one message parsed");
    failures += check(req.messages[0].role == sinfer::ChatRole::User, "role parsed");
    failures += check(req.messages[0].content.size() == 1, "one content part");
    failures += check(req.messages[0].content[0].kind == ContentKind::Text, "text part kind");
    failures += check(req.messages[0].content[0].text == "hello", "text part content");
    failures += check(!req.stream, "stream defaults false");
    failures += check(req.max_tokens == 512, "max_tokens default applied");
    failures += check(!req.max_tokens_set, "max_tokens_set false when defaulted");
    return failures;
}

int test_preserve_thinking_options() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json kwargs                    = base;
    kwargs["chat_template_kwargs"] = Json{{"preserve_thinking", true}};
    const GenerationRequest kwargs_request =
        parse_chat_completion_request(kwargs, default_limits());
    failures += check(kwargs_request.preserve_thinking == true,
                      "chat_template_kwargs preserve_thinking parsed");
    failures += check(translate(kwargs_request).options.preserve_thinking,
                      "resolved preserve_thinking reached PromptInput");

    Json alias                 = base;
    alias["preserve_thinking"] = false;
    failures +=
        check(parse_chat_completion_request(alias, default_limits()).preserve_thinking == false,
              "top-level preserve_thinking alias parsed");

    Json same                 = kwargs;
    same["preserve_thinking"] = true;
    failures +=
        check(parse_chat_completion_request(same, default_limits()).preserve_thinking == true,
              "matching preserve_thinking values rejected");

    Json nulls                    = base;
    nulls["preserve_thinking"]    = nullptr;
    nulls["chat_template_kwargs"] = Json{{"preserve_thinking", nullptr}, {"future", nullptr}};
    failures +=
        check(!parse_chat_completion_request(nulls, default_limits()).preserve_thinking.has_value(),
              "null preserve_thinking did not remain omitted");

    Json conflict                 = kwargs;
    conflict["preserve_thinking"] = false;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(conflict, default_limits()); }),
              "conflicting preserve_thinking values accepted");

    Json bad_kwargs                    = base;
    bad_kwargs["chat_template_kwargs"] = true;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(bad_kwargs, default_limits()); }),
        "non-object chat_template_kwargs accepted");
    Json bad_value                    = base;
    bad_value["chat_template_kwargs"] = Json{{"preserve_thinking", "yes"}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_value, default_limits()); }),
              "non-boolean preserve_thinking accepted");
    Json unknown                    = base;
    unknown["chat_template_kwargs"] = Json{{"preserve_thinking", true}, {"foo", 1}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(unknown, default_limits()); }),
              "unknown non-null chat template option accepted");
    return failures;
}

int test_reasoning_effort() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json low                            = base;
    low["reasoning_effort"]             = "low";
    const GenerationRequest low_request = parse_chat_completion_request(low, default_limits());
    failures += check(low_request.reasoning_effort == RequestedReasoningEffort::Low,
                      "Chat Completions reasoning_effort was not parsed");
    const sinfer::PromptInput low_prompt = translate(low_request);
    failures += check(low_prompt.options.enable_thinking &&
                          low_prompt.options.reasoning_effort == sinfer::ReasoningEffort::Low,
                      "Chat Completions low effort did not reach PromptInput");

    Json none                = base;
    none["reasoning_effort"] = "none";
    const sinfer::PromptInput none_prompt =
        translate(parse_chat_completion_request(none, default_limits()));
    failures += check(!none_prompt.options.enable_thinking && !none_prompt.options.reasoning_effort,
                      "Chat Completions none effort did not disable thinking");

    for (const auto& [wire, expected] :
         std::array<std::pair<const char*, RequestedReasoningEffort>, 6>{
             {{"minimal", RequestedReasoningEffort::Minimal},
              {"medium", RequestedReasoningEffort::Medium},
              {"high", RequestedReasoningEffort::High},
              {"xhigh", RequestedReasoningEffort::XHigh},
              {"max", RequestedReasoningEffort::Max},
              {"none", RequestedReasoningEffort::None}}}) {
        Json body                = base;
        body["reasoning_effort"] = wire;
        failures += check(parse_chat_completion_request(body, default_limits()).reasoning_effort ==
                              expected,
                          std::string("Chat Completions did not accept protocol effort ") + wire);
    }

    Json high                            = base;
    high["reasoning_effort"]             = "high";
    const GenerationRequest high_request = parse_chat_completion_request(high, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(high_request, default_server(),
                                                         effort_capabilities());
                      }) == "reasoning_effort_not_supported",
                      "protocol-valid high effort was not rejected by template capability");

    sinfer::PromptCapabilities toggle_capabilities;
    toggle_capabilities.enable_thinking = true;
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(low_request, default_server(),
                                                         toggle_capabilities);
                      }) == "reasoning_effort_not_supported",
                      "reasoning effort was accepted without template support");

    Json conflict               = low;
    conflict["enable_thinking"] = false;
    const GenerationRequest conflicting_request =
        parse_chat_completion_request(conflict, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(conflicting_request, default_server(),
                                                         effort_capabilities());
                      }) == "conflicting_template_option",
                      "conflicting enable_thinking and reasoning_effort were accepted");

    Json invalid                = base;
    invalid["reasoning_effort"] = "ultra";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "unknown Chat Completions reasoning effort was accepted");
    invalid["reasoning_effort"] = 1;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "non-string Chat Completions reasoning effort was accepted");
    return failures;
}

/// A template whose effort vocabulary is not the Qwen family's. GLM-5.3-Flash's own
/// template names low and high and falls back to max, and always opens a reasoning
/// turn without offering a switch to close it.
sinfer::PromptCapabilities glm_capabilities() {
    sinfer::PromptCapabilities capabilities;
    capabilities.reasoning_turn = true;
    capabilities.reasoning_effort.low = true;
    capabilities.reasoning_effort.high = true;
    capabilities.reasoning_effort.max = true;
    capabilities.reasoning_effort.default_effort = sinfer::ReasoningEffort::Max;
    return capabilities;
}

int test_effort_vocabulary_is_the_templates() {
    const Json base = {{"model", "m"}, {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    const auto request_with = [&](const char* field, const Json& value) {
        Json body = base;
        body[field] = value;
        return parse_chat_completion_request(body, default_limits());
    };

    // The value the OpenAI vocabulary calls high, on a template that implements it.
    // It used to be refused for every model, because the engine only knew three names.
    const ResolvedPromptSemantics high =
        resolve_prompt_semantics(request_with("reasoning_effort", "high"), default_server(), glm_capabilities());
    int failures = check(high.reasoning_effort == sinfer::ReasoningEffort::High && high.enable_thinking,
                         "an effort this template implements was not resolved to it");
    const ResolvedPromptSemantics max =
        resolve_prompt_semantics(request_with("reasoning_effort", "max"), default_server(), glm_capabilities());
    failures += check(max.reasoning_effort == sinfer::ReasoningEffort::Max,
                      "a template's own default effort was not accepted by name");

    // A name from another template's vocabulary is refused, and the refusal says what
    // this one takes instead -- nothing is quietly served at a neighbouring effort.
    std::string message;
    try {
        (void)resolve_prompt_semantics(request_with("reasoning_effort", "xhigh"), default_server(), glm_capabilities());
    } catch (const ApiException& error) {
        message = error.error().message;
    }
    failures += check(message.find("accepts low, high, max") != std::string::npos,
                      "the refusal did not name the efforts this template accepts");

    // Thinking off, from a template that always thinks and carries no switch. It was
    // accepted and dropped, and the answer came back with the reasoning in it.
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(request_with("enable_thinking", false),
                                                         default_server(),
                                                         glm_capabilities());
                      }) == "thinking_toggle_not_supported",
                      "a thinking switch this template does not have was accepted and ignored");
    // Asking such a template to think is not an error: it already is.
    failures += check(
        api_code([&] {
            (void)resolve_prompt_semantics(request_with("enable_thinking", true), default_server(), glm_capabilities());
        }).empty(),
        "asking a template that always thinks to think was refused");
    // A template with no reasoning turn at all has nothing to disable, so the field
    // stays harmless there rather than becoming a new way to fail.
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(request_with("enable_thinking", false),
                                                         default_server(),
                                                         sinfer::PromptCapabilities{});
                      }).empty(),
                      "disabling thinking was refused by a template that never thinks");
    return failures;
}

// The tool a template is handed is the one vLLM hands it: {"type", "function": {"name",
// "description", "parameters"[, "strict"]}} in that order whatever order the client wrote, null
// for an absent description or schema, no strict the client did not send -- and the schema itself
// in the client's own key order. The parsed (sorted) map used to reorder every key alphabetically
// and add "strict": false.
int test_tool_definitions_render_as_vllm() {
    using OJson = nlohmann::ordered_json;
    int failures = 0;
    const OJson body = OJson::parse(R"({"model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
          {"function": {"parameters": {"type": "object", "required": ["zeta"],
                                       "properties": {"zeta": {"type": "string"}, "alpha": {"type": "number"}}},
                        "description": "d", "name": "f", "examples": [1]},
           "type": "function"},
          {"type": "function", "function": {"name": "bare"}},
          {"type": "function", "function": {"name": "s", "strict": true, "description": "x",
                                            "parameters": {"type": "object", "properties": {}}}}]})");
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.tools.size() == 3, "three tools parsed");
    failures += check(req.tools[0].definition_json ==
                          R"({"type":"function","function":{"name":"f","description":"d","parameters":)"
                          R"({"type":"object","required":["zeta"],"properties":{"zeta":{"type":"string"},)"
                          R"("alpha":{"type":"number"}}}}})",
                      "tool rendered in vLLM's key order, schema in the client's, extras dropped, no strict");
    failures += check(req.tools[1].definition_json ==
                          R"({"type":"function","function":{"name":"bare","description":null,"parameters":null}})",
                      "absent description and parameters render as null");
    failures += check(Json::parse(req.tools[1].parameters_json) ==
                          Json{{"type", "object"}, {"properties", Json::object()}},
                      "the call parser still gets an empty object schema");
    failures += check(req.tools[2].definition_json ==
                          R"({"type":"function","function":{"name":"s","description":"x","parameters":)"
                          R"({"type":"object","properties":{}},"strict":true}})",
                      "a strict the client sent is rendered after the schema");
    failures += check(req.tools[2].strict && req.tools[2].strict_set && !req.tools[0].strict_set,
                      "strict still drives constrained decoding");

    // tool_choice decides what the model may answer with, not what the prompt lists.
    for (const OJson& choice : {OJson("none"), OJson("required"),
                                OJson::parse(R"({"type": "function", "function": {"name": "bare"}})")}) {
        OJson with_choice          = body;
        with_choice["tool_choice"] = choice;
        const GenerationRequest chosen = parse_chat_completion_request(with_choice, default_limits());
        failures += check(translate(chosen).options.tool_jsons.size() == 3,
                          "every tool is in the prompt under tool_choice " + choice.dump());
    }
    return failures;
}

int test_reasoning_and_tool_content_forms() {
    using OJson = nlohmann::ordered_json;
    int failures = 0;
    const OJson body = OJson::parse(R"({"model": "m", "messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning": "new name"},
        {"role": "assistant", "content": "b", "reasoning": "wins", "reasoning_content": "loses"},
        {"role": "assistant", "content": "<think>x</think>c", "reasoning_content": ""},
        {"role": "assistant", "content": "d"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": "f", "arguments": "{\"z\": 1, \"a\": {\"y\": 2, \"b\": 3}}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": [{"type": "text", "text": "l1"}, {"type": "text", "text": "l2"}]},
        {"role": "user", "content": [{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}]}]})");
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages[1].reasoning_content == "new name" && req.messages[1].has_reasoning_content,
                      "vLLM's `reasoning` field is read");
    failures += check(req.messages[2].reasoning_content == "wins", "`reasoning` wins over reasoning_content");
    failures += check(req.messages[3].has_reasoning_content && req.messages[3].reasoning_content.empty(),
                      "an empty reasoning string is kept as given");
    failures += check(!req.messages[4].has_reasoning_content, "no reasoning is not an empty one");
    failures += check(req.messages[5].tool_calls[0].arguments_json == R"({"z": 1, "a": {"y": 2, "b": 3}})",
                      "history arguments kept as sent");
    failures += check(req.messages[6].content.size() == 1 && req.messages[6].content[0].text == "l1\nl2",
                      "tool result text parts joined with a newline, as vLLM does");
    const sinfer::PromptInput joined = translate(req);
    failures += check(joined.messages[3].has_reasoning_content, "reasoning presence reaches the frontend");
    failures += check(joined_text(joined.messages[7]) == "p1\np2",
                      "string-content templates get text parts joined by a newline");
    sinfer::PromptCapabilities concatenating;
    concatenating.concatenates_text_parts = true;
    const sinfer::PromptInput concatenated = to_prompt_input(
        req, resolve_prompt_semantics(req, default_server(), concatenating),
        [](const ContentPart&) -> sinfer::OwnedMedia { throw std::logic_error("no media"); });
    failures += check(joined_text(concatenated.messages[7]) == "p1p2",
                      "a template that iterates content parts gets them back to back");
    return failures;
}

int test_parse_parts_and_flatten() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{{"role", "user"},
                           {"content", Json::array({Json{{"type", "text"}, {"text", "a"}},
                                                    Json{{"type", "text"}, {"text", "b"}}})}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages[0].content.size() == 2, "two content parts");
    const sinfer::PromptInput prompt = translate(req);
    failures += check(prompt.messages.size() == 1, "flattened to one message");
    failures += check(joined_text(prompt.messages[0]) == "a\nb", "text parts joined");
    return failures;
}

int test_parse_media_in_translate() {
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{
             {"role", "user"},
             {"content",
              Json::array(
                  {Json{{"type", "image_url"},
                        {"image_url", Json{{"url", "data:image/png;base64,AA=="}}}},
                   Json{{"type", "video_url"},
                        {"video_url", Json{{"url", "https://example.test/clip.mp4"}}}}})}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const sinfer::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures += check(req.messages[0].content[0].kind == ContentKind::Image,
                      "image content kind preserved");
    failures += check(req.messages[0].content[0].source.kind ==
                          sinfer::product::media_acquire::SourceKind::Data,
                      "image data URI source preserved");
    failures += check(prompt.messages[0].parts[0].kind == sinfer::MessagePartKind::Media &&
                          prompt.messages[0].parts[0].media.kind == sinfer::MediaKind::Image,
                      "image translated to structured chat part");
    failures += check(req.messages[0].content[1].kind == ContentKind::Video,
                      "video content kind preserved");
    failures += check(req.messages[0].content[1].source.kind ==
                          sinfer::product::media_acquire::SourceKind::Url,
                      "video URL source preserved");
    failures += check(prompt.messages[0].parts[1].kind == sinfer::MessagePartKind::Media &&
                          prompt.messages[0].parts[1].media.kind == sinfer::MediaKind::Video,
                      "video translated to structured chat part");
    return failures;
}

int test_instruction_roles_preserved() {
    const Json body = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "developer"}, {"content", "be terse"}},
                                  Json{{"role", "user"}, {"content", "hi"}},
                                  Json{{"role", "system"}, {"content", "new context"}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const sinfer::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures +=
        check(req.messages.size() == 3 && req.messages[0].role == sinfer::ChatRole::Developer &&
                  req.messages[1].role == sinfer::ChatRole::User &&
                  req.messages[2].role == sinfer::ChatRole::System,
              "schema did not preserve ordered developer/system roles");
    failures += check(prompt.messages.size() == 3 &&
                          prompt.messages[0].role == sinfer::ChatRole::Developer &&
                          prompt.messages[1].role == sinfer::ChatRole::User &&
                          prompt.messages[2].role == sinfer::ChatRole::System,
                      "translation changed roles before target-specific lowering");
    return failures;
}

int test_reject_unsupported() {
    int failures    = 0;
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};

    Json n2 = base;
    n2["n"] = 2;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(n2, default_limits()); }),
              "n>1 rejected");

    Json custom_tool = base;
    custom_tool["tools"] =
        Json::array({Json{{"type", "custom"}, {"custom", Json{{"name", "search"}}}}});
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(custom_tool, default_limits()); }),
        "custom tools rejected");

    Json functions         = base;
    functions["functions"] = Json::array({Json::object()});
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(functions, default_limits()); }),
              "deprecated functions rejected");

    Json function_call             = base;
    function_call["function_call"] = "auto";
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_call, default_limits()); }),
        "deprecated function_call rejected");

    Json rf               = base;
    rf["response_format"] = Json{{"type", "json_object"}};
    failures +=
        check(parse_chat_completion_request(rf, default_limits()).json_schema == R"({"type":"object"})",
              "json response_format accepted");
    {
        const GenerationRequest json_request = parse_chat_completion_request(rf, default_limits());
        const sinfer::RequestOptions parsed  = to_request_options(json_request, default_server());
        failures += check(parsed.execution.json_schema == R"({"type":"object"})" &&
                              parsed.execution.json_after_reasoning,
                          "a JSON answer did not wait for the reasoning the reasoning parser splits off");
        ServeOptions unparsed     = default_server();
        unparsed.reasoning_format = ReasoningFormat::None;
        failures += check(!to_request_options(json_request, unparsed).execution.json_after_reasoning,
                          "without a reasoning parser the JSON was not constrained from the first token");
    }

    Json rf_text               = base;
    rf_text["response_format"] = Json{{"type", "text"}};
    bool text_ok               = true;
    try {
        (void)parse_chat_completion_request(rf_text, default_limits());
    } catch (...) { text_ok = false; }
    failures += check(text_ok, "text response_format accepted");

    Json no_model = {{"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(no_model, default_limits()); }),
              "missing model rejected");

    Json function_role = {
        {"model", "m"}, {"messages", Json::array({Json{{"role", "function"}, {"content", "x"}}})}};
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_role, default_limits()); }),
        "function role rejected");
    return failures;
}

int test_parse_function_tools_and_choices() {
    int failures = 0;
    const Json tool =
        Json{{"type", "function"},
             {"function",
              Json{{"name", "get_weather"},
                   {"description", "Fetch weather"},
                   {"parameters", Json{{"type", "object"},
                                       {"properties", Json{{"city", Json{{"type", "string"}}}}},
                                       {"required", Json::array({"city"})}}},
                   {"strict", true}}}};
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                       {"tools", Json::array({tool})}};

    GenerationRequest req = parse_chat_completion_request(base, default_limits());
    failures += check(req.tools.size() == 1, "one tool parsed");
    failures += check(req.tools[0].name == "get_weather", "tool name parsed");
    failures += check(req.tools[0].description == "Fetch weather", "tool description parsed");
    failures += check(req.tools[0].strict, "tool strict metadata parsed");
    failures += check(Json::parse(req.tools[0].parameters_json).at("required").at(0) == "city",
                      "tool parameters carried");
    failures += check(Json::parse(req.tools[0].definition_json).at("type") == "function",
                      "tool definition json carried");
    failures += check(req.tool_choice.mode == ToolChoiceMode::Auto, "default tool choice is auto");
    failures += check(req.uses_tools(), "tools enabled by default");
    failures += check(to_request_options(req, default_server()).output.preserve_special_tokens,
                      "active tools preserve special tokens in Engine output");

    Json none           = base;
    none["tool_choice"] = "none";
    req                 = parse_chat_completion_request(none, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::None, "tool_choice none parsed");
    failures += check(!req.uses_tools(), "tool_choice none disables tools");
    failures += check(!to_request_options(req, default_server()).output.preserve_special_tokens,
                      "disabled tools do not preserve special tokens");

    Json required           = base;
    required["tool_choice"] = "required";
    req                     = parse_chat_completion_request(required, default_limits());
    failures +=
        check(req.tool_choice.mode == ToolChoiceMode::Required, "tool_choice required parsed");

    Json named           = base;
    named["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "get_weather"}}}};
    req                  = parse_chat_completion_request(named, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::Named, "named tool_choice parsed");
    failures += check(req.tool_choice.name == "get_weather", "named tool_choice name parsed");

    Json unknown           = base;
    unknown["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "missing"}}}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(unknown, default_limits()); }),
              "unknown named tool_choice rejected");
    return failures;
}

int test_parse_tool_history_messages() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array(
             {Json{{"role", "user"}, {"content", "weather?"}},
              Json{{"role", "assistant"},
                   {"content", nullptr},
                   {"tool_calls",
                    Json::array({Json{{"id", "call_1"},
                                      {"type", "function"},
                                      {"function", Json{{"name", "get_weather"},
                                                        {"arguments", R"({"city":"Paris"})"}}}}})}},
              Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", R"({"temp":20})"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages.size() == 3, "tool history message count");
    failures += check(req.messages[1].tool_calls.size() == 1, "assistant tool call parsed");
    failures += check(req.messages[1].tool_calls[0].id == "call_1", "tool call id parsed");
    failures += check(req.messages[1].tool_calls[0].name == "get_weather", "tool call name parsed");
    failures += check(req.messages[1].tool_calls[0].arguments_json == R"({"city":"Paris"})",
                      "tool call arguments parsed");
    failures += check(req.messages[2].role == sinfer::ChatRole::Tool, "tool role parsed");
    failures += check(req.messages[2].tool_call_id == "call_1", "tool_call_id parsed");
    failures +=
        check(req.messages[2].content.at(0).text == R"({"temp":20})", "tool content parsed");
    failures += check(to_request_options(req, default_server()).output.preserve_special_tokens,
                      "tool history preserves special tokens in Engine output");

    Json bad_args                                                     = body;
    bad_args["messages"][1]["tool_calls"][0]["function"]["arguments"] = R"(["Paris"])";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_args, default_limits()); }),
              "non-object tool call arguments rejected");
    return failures;
}

int test_parse_stop_and_max_tokens() {
    int failures          = 0;
    Json body             = {{"model", "m"},
                             {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                             {"stop", Json::array({"</s>", "STOP"})},
                             {"max_completion_tokens", 42}};
    GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.stop_strings.size() == 2, "two stop strings");
    failures += check(req.stop_strings[0] == "</s>", "stop string 0");
    failures += check(req.max_tokens == 42 && req.max_tokens_set, "max_completion_tokens alias");
    const sinfer::RequestOptions options = to_request_options(req, default_server());
    failures += check(options.execution.requested_output_tokens == 42,
                      "max_completion_tokens reaches Engine options");
    failures += check(options.stop.strings.size() == 2 && options.stop.strings[0].text == "</s>" &&
                          options.stop.strings[1].text == "STOP",
                      "stop strings reach Engine options");

    Json single = {{"model", "m"},
                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                   {"stop", "END"}};
    req         = parse_chat_completion_request(single, default_limits());
    failures +=
        check(req.stop_strings.size() == 1 && req.stop_strings[0] == "END", "single stop string");
    return failures;
}

int test_prompt_token_bounds() {
    int failures = 0;
    for (bool chat : {false, true}) {
        Json body{{"model", "test"}, {"tokens", Json::array({0, 42, 2147483647})}};
        if (chat) { body["messages"] = Json::array({{{"role", "user"}, {"content", "hi"}}}); }
        else { body["prompt"] = "hi"; }
        const auto parse = [&] {
            return chat ? parse_chat_completion_request(body, default_limits()) : parse_completion_request(body, default_limits());
        };
        failures += check(parse().prompt_token_ids == std::vector<sinfer::TokenId>({0, 42, 2147483647}),
                          "representable token IDs are preserved");
        for (const auto& value : {Json(-1), Json(-2147483649LL), Json(2147483648LL),
                                  Json(4294967296ULL), Json(18446744073709551615ULL), Json(1.5), Json("1")}) {
            body["tokens"] = Json::array({value});
            try {
                (void)parse();
                failures += fail("invalid prompt token was accepted: " + value.dump());
            } catch (const ApiException& error) {
                failures += check(error.error().status == 400 && error.error().param == "tokens",
                                  "invalid prompt IDs report a tokens input error");
            }
        }
    }
    return failures;
}

int test_optional_field_types() {
    int failures = 0;
    for (bool chat : {false, true}) {
        Json base{{"model", "test"}};
        if (chat) { base["messages"] = Json::array({{{"role", "user"}, {"content", "hi"}}}); }
        else { base["prompt"] = "hi"; }
        const auto parse = [&](const Json& body) {
            return chat ? parse_chat_completion_request(body, default_limits()) : parse_completion_request(body, default_limits());
        };
        for (const auto* key : {"ignore_eos", "add_generation_prompt", "stream_options"}) {
            for (const auto& value : {Json("false"), Json(0), Json(1.5), Json::array(),
                                      std::string_view(key) == "stream_options" ? Json(false) : Json::object()}) {
                Json body = base;
                body[key] = value;
                try {
                    (void)parse(body);
                    failures += fail(std::string(key) + " accepted wrong type " + value.dump());
                } catch (const ApiException& error) {
                    failures += check(error.error().status == 400 && error.error().param == key,
                                      "wrong optional type returns a field-specific input error");
                }
            }
        }
        Json body = base;
        body["ignore_eos"] = body["add_generation_prompt"] = body["stream_options"] = nullptr;
        const auto defaults = parse(body);
        failures += check(!defaults.ignore_eos && !defaults.add_generation_prompt.has_value() &&
                          !defaults.include_usage, "null optional fields retain defaults");
        for (bool enabled : {false, true}) {
            body["ignore_eos"] = body["add_generation_prompt"] = enabled;
            body["stream_options"] = {{"include_usage", enabled}};
            const auto req = parse(body);
            failures += check(req.ignore_eos == enabled && req.add_generation_prompt == enabled &&
                              req.include_usage == enabled, "boolean options preserve their values");
        }
        body["stream_options"] = {{"include_usage", "true"}};
        failures += check(throws_api([&] { (void)parse(body); }), "include_usage still requires a boolean");
    }
    return failures;
}

int test_token_media_rejected() {
    int failures = 0;
    for (const auto* kind : {"image_url", "video_url"}) {
        Json body{{"model", "test"}, {"tokens", Json::array({1, 2})},
                  {"messages", Json::array({{{"role", "user"}, {"content", Json::array({
                      {{"type", kind}, {kind, {{"url", "https://example.invalid/media"}}}}
                  })}}})}};
        try {
            (void)parse_chat_completion_request(body, default_limits());
            failures += fail("token IDs with media must be refused");
        } catch (const ApiException& error) {
            failures += check(error.error().status == 400 && error.error().param == "tokens",
                              "mixed token/media input reports the tokens field");
        }
        body["messages"][0]["content"] = "text history";
        failures += check(parse_chat_completion_request(body, default_limits()).prompt_token_ids ==
                          std::vector<sinfer::TokenId>({1, 2}), "text history remains valid with tokens");
        body["messages"][0]["content"] = Json::array({
            {{"type", kind}, {kind, {{"url", "https://example.invalid/media"}}}}
        });
        body.erase("tokens");
        failures += check(parse_chat_completion_request(body, default_limits()).media_item_count() == 1,
                          "media remains valid without explicit tokens");
    }
    return failures;
}

int test_parse_sampling_carried() {
    int failures                = 0;
    const Json body             = {{"model", "m"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                                   {"temperature", 0.7},
                                   {"top_p", 0.9},
                                   {"seed", 123},
                                   {"logit_bias", Json{{"5", -1.5}}}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.sampling.temperature.has_value() && *req.sampling.temperature == 0.7,
                      "temperature carried");
    failures +=
        check(req.sampling.top_p.has_value() && *req.sampling.top_p == 0.9, "top_p carried");
    failures += check(req.sampling.seed.has_value() && *req.sampling.seed == 123u, "seed carried");
    failures +=
        check(req.sampling.logit_bias.count(5) == 1 && req.sampling.logit_bias.at(5) == -1.5,
              "logit_bias carried");
    const sinfer::RequestOptions options = to_request_options(req, default_server());
    failures += check(options.execution.sampling.temperature == 0.7F,
                      "temperature reaches Engine overrides");
    failures += check(options.execution.sampling.top_p == 0.9F, "top_p reaches Engine overrides");
    failures += check(options.execution.sampling.seed == 123u, "seed reaches Engine overrides");
    failures +=
        check(!options.execution.sampling.top_k && !options.execution.sampling.presence_penalty,
              "omitted request fields unexpectedly replaced model defaults");
    return failures;
}

// Rollout Routing Replay: the request flag parses, and choice.routed_experts has the shape
// verifiers 0.3.0 reads -- the literal text "routed_experts":{"data":" (data first, no spaces),
// little-endian int16 rows in C order, the covered range's first position as "start".
int test_routed_experts_wire() {
    int failures = 0;
    const Json body = {{"model", "m"}, {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                       {"return_routed_experts", true}};
    failures += check(parse_chat_completion_request(body, default_limits()).return_routed_experts,
                      "return_routed_experts parsed");
    const Json plain = {{"model", "m"}, {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}};
    failures += check(!parse_chat_completion_request(plain, default_limits()).return_routed_experts,
                      "return_routed_experts defaults false");

    CompletionUsage usage;
    usage.prompt_tokens     = 3;
    usage.completion_tokens = 2;
    TokenDetail detail;
    detail.include_routed_experts = true;
    detail.routed_layers          = 2;
    detail.routed_top_k           = 2;
    detail.routed_start           = 1;
    // Positions 1..3 (start 1, three rows), 2 layers x top-2: the values 0..11 with one -1 and a
    // value past 255 so both bytes of the little-endian int16 matter.
    detail.routed_experts = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, 300};
    const std::string text = make_chat_completion_response("id-r", "m", 1, "ok", "", "stop", usage, detail);
    failures += check(text.find("\"routed_experts\":{\"data\":\"") != std::string::npos,
                      "routed_experts serialises with data first and no spaces");
    const Json response = Json::parse(text);
    const Json& routed  = response["choices"][0]["routed_experts"];
    failures += check(routed["shape"] == Json::array({3, 2, 2}), "routed_experts shape [n, layers, top_k]");
    failures += check(routed["start"] == 1, "routed_experts start");
    failures += check(routed["dtype"] == "int16", "routed_experts dtype");
    // Decode the base64 by hand and check two values: index 0 (= 0) and the last (= 300 = 0x012C).
    const std::string data = routed["data"].get<std::string>();
    const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<unsigned char> bytes;
    for (std::size_t i = 0; i + 3 < data.size(); i += 4) {
        std::uint32_t v = 0;
        int pad = 0;
        for (int j = 0; j < 4; ++j) {
            const char c = data[i + j];
            if (c == '=') { v <<= 6; ++pad; } else { v = (v << 6) | static_cast<std::uint32_t>(alphabet.find(c)); }
        }
        bytes.push_back(static_cast<unsigned char>(v >> 16));
        if (pad < 2) bytes.push_back(static_cast<unsigned char>((v >> 8) & 0xFF));
        if (pad < 1) bytes.push_back(static_cast<unsigned char>(v & 0xFF));
    }
    failures += check(bytes.size() == 24, "routed_experts data holds 12 int16 values");
    if (bytes.size() == 24) {
        failures += check(bytes[0] == 0 && bytes[1] == 0, "first value 0");
        failures += check(bytes[20] == 0xFF && bytes[21] == 0xFF, "-1 is 0xFFFF");
        failures += check(bytes[22] == 0x2C && bytes[23] == 0x01, "300 little-endian");
    }
    const std::string without = make_chat_completion_response("id-p", "m", 1, "ok", "", "stop", usage);
    failures += check(without.find("routed_experts") == std::string::npos, "absent unless requested");

    // /v1/completions returns the same object (it was dropped there): the request flag parses, the choice carries the
    // chat route's routed_experts byte for byte, with the raw-text prefix verifiers reads; Inkling-2's shape
    // [n, 48, 8] int16; absent unless requested.
    const Json completion_body = {{"model", "m"}, {"prompt", "hi"}, {"return_routed_experts", true}};
    failures += check(parse_completion_request(completion_body, default_limits()).return_routed_experts,
                      "completions: return_routed_experts parsed");
    const std::string completion = make_completion_response("cmpl-r", "m", 1, "ok", "stop", usage, detail);
    failures += check(completion.find("\"routed_experts\":{\"data\":\"") != std::string::npos,
                      "completions: routed_experts serialises with data first and no spaces");
    const Json completion_json = Json::parse(completion);
    failures += check(completion_json["choices"][0].contains("routed_experts") &&
                          completion_json["choices"][0]["routed_experts"].dump() == routed.dump(),
                      "completions: routed_experts == the chat route's");
    TokenDetail inkling;
    inkling.include_routed_experts = true;
    inkling.routed_layers          = 48;
    inkling.routed_top_k           = 8;
    inkling.routed_start           = 5;
    inkling.routed_experts.resize(3 * 48 * 8);
    for (std::size_t i = 0; i < inkling.routed_experts.size(); ++i) {
        inkling.routed_experts[i] = static_cast<std::int16_t>(i % 256);
    }
    const Json inkling_json = Json::parse(make_completion_response("cmpl-i", "m", 1, "ok", "length", usage, inkling));
    const Json& inkling_routed = inkling_json["choices"][0]["routed_experts"];
    failures += check(inkling_routed["shape"] == Json::array({3, 48, 8}) && inkling_routed["dtype"] == "int16" &&
                          inkling_routed["start"] == 5 &&
                          inkling_routed["data"].get<std::string>().size() == (3 * 48 * 8 * 2 + 2) / 3 * 4,
                      "completions: Inkling-2 routed_experts [n, 48, 8] int16");
    const std::string completion_without = make_completion_response("cmpl-p", "m", 1, "ok", "stop", usage, {});
    failures += check(completion_without.find("routed_experts") == std::string::npos,
                      "completions: absent unless requested");
    return failures;
}

int test_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{10, 3};
    const Json j = Json::parse(
        make_chat_completion_response("id-1", "m", 111, "hello world", "", "stop", usage));
    failures += check(j.at("object") == "chat.completion", "response object");
    failures += check(j.at("id") == "id-1", "response id");
    failures +=
        check(j.at("choices").at(0).at("message").at("role") == "assistant", "assistant role");
    failures += check(j.at("choices").at(0).at("message").at("content") == "hello world",
                      "response content");
    // Empty reasoning must not emit the reasoning_content key at all.
    failures += check(!j.at("choices").at(0).at("message").contains("reasoning_content"),
                      "no reasoning_content when reasoning empty");
    failures +=
        check(j.at("choices").at(0).at("finish_reason") == "stop", "response finish_reason");
    failures += check(j.at("usage").at("prompt_tokens") == 10, "usage prompt_tokens");
    failures += check(j.at("usage").at("completion_tokens") == 3, "usage completion_tokens");
    failures += check(j.at("usage").at("total_tokens") == 13, "usage total_tokens");
    failures += check(j.at("usage").at("prompt_tokens_details") == Json{{"cached_tokens", 0}},
                      "usage prompt_tokens_details present with no cache hit");
    // Cached prompt tokens: prompt_tokens still counts the whole prompt; the cached part is
    // reported in prompt_tokens_details, on chat, completions and both streamed usage chunks.
    {
        const CompletionUsage cached{100, 5, 64};
        const Json want = Json{{"prompt_tokens", 100},
                               {"completion_tokens", 5},
                               {"total_tokens", 105},
                               {"prompt_tokens_details", Json{{"cached_tokens", 64}}}};
        failures += check(Json::parse(make_chat_completion_response("c", "m", 1, "x", "", "stop", cached))
                                  .at("usage") == want,
                          "chat usage with cached tokens");
        failures += check(Json::parse(make_completion_response("c", "m", 1, "x", "stop", cached, {}))
                                  .at("usage") == want,
                          "completions usage with cached tokens");
        failures += check(parse_sse(make_chat_chunk_usage("c", "m", 1, cached)).at("usage") == want,
                          "chat usage chunk with cached tokens");
        failures += check(parse_sse(make_completion_chunk_usage("c", "m", 1, cached)).at("usage") == want,
                          "completions usage chunk with cached tokens");
        // The cached part is the prefix-cache hit, clamped to the prompt.
        const CompletionUsage hit = completion_usage(100, 5, 64);
        failures += check(hit.prompt_tokens == 100 && hit.completion_tokens == 5 && hit.cached_tokens == 64,
                          "cache hit reported as is");
        failures += check(completion_usage(100, 5, 150).cached_tokens == 100, "cache hit clamped to the prompt");
        failures += check(completion_usage(100, 5, 0).cached_tokens == 0, "no hit, nothing cached");
        failures += check(completion_usage(0, 0, 7).cached_tokens == 0, "empty prompt, nothing cached");
    }

    // Non-empty reasoning is attached as message.reasoning_content, content stays answer-only.
    const Json jr = Json::parse(make_chat_completion_response("id-2", "m", 111, "the answer",
                                                              "let me think", "stop", usage));
    failures += check(jr.at("choices").at(0).at("message").at("content") == "the answer",
                      "reasoning response content is answer only");
    failures +=
        check(jr.at("choices").at(0).at("message").at("reasoning_content") == "let me think",
              "reasoning_content carried");
    return failures;
}

// usage.completion_tokens_details.reasoning_tokens (serve/generation_service.h reasoning_usage): a Qwen4 chat reports
// the thought's own tokens on every reply, in the response and in the streamed usage chunk; another model reports
// nothing without a thinking_token_budget and, under one, the budget's count, as before.
int test_reasoning_usage() {
    int failures = 0;
    sinfer::GenerationResult result;
    result.reasoning_tokens = 7; // six thought tokens and the `</think>` that closed them
    result.thought_tokens   = 6;
    const auto usage_of = [&](bool budget, bool thought_count) {
        GenerationOutcome outcome;
        outcome.prompt_tokens           = 10;
        outcome.completion_tokens       = 9;
        const ReasoningUsage reasoning  = reasoning_usage(result, budget, thought_count);
        outcome.reasoning_tokens        = reasoning.tokens;
        outcome.report_reasoning_tokens = reasoning.report;
        return completion_usage(outcome);
    };
    // The reasoning_tokens a usage object carries on the wire, -1 without completion_tokens_details.
    const auto wire = [](const Json& usage) {
        return usage.contains("completion_tokens_details")
                   ? usage.at("completion_tokens_details").at("reasoning_tokens").get<int>()
                   : -1;
    };
    const auto reported = [&](const CompletionUsage& usage) {
        const Json chat  = Json::parse(make_chat_completion_response("c", "m", 1, "answer", "thought", "stop", usage));
        const Json chunk = parse_sse(make_chat_chunk_usage("c", "m", 1, usage));
        const int chat_tokens = wire(chat.at("usage"));
        return chat_tokens == wire(chunk.at("usage")) ? chat_tokens : -2;
    };
    failures += check(reported(usage_of(false, true)) == 6, "Qwen4: the thought's tokens are not reported");
    failures += check(reported(usage_of(true, true)) == 6, "Qwen4 under a budget: not the thought's tokens");
    failures += check(reported(usage_of(false, false)) == -1, "another model reports reasoning tokens unasked");
    failures += check(reported(usage_of(true, false)) == 7, "another model's budget count changed");

    // Which requests report it: a Qwen4 chat the server renders, under a reasoning parser.
    sinfer::PromptCapabilities qwen4;
    qwen4.qwen4_native_chat = true;
    const sinfer::PromptCapabilities other; // any other model, or Qwen4 on its template path
    GenerationRequest chat;
    chat.messages.push_back(ChatTurn{});
    failures += check(reports_thought_tokens(qwen4, chat, ReasoningFormat::ThinkTags), "a Qwen4 chat does not report");
    failures += check(!reports_thought_tokens(other, chat, ReasoningFormat::ThinkTags), "another model reports");
    failures += check(!reports_thought_tokens(qwen4, chat, ReasoningFormat::None), "reported without a parser");
    GenerationRequest raw;
    raw.raw_prompt = "x";
    failures += check(!reports_thought_tokens(qwen4, raw, ReasoningFormat::ThinkTags), "a raw completion reports");
    GenerationRequest tokens = chat;
    tokens.prompt_token_ids  = {1, 2, 3};
    failures += check(!reports_thought_tokens(qwen4, tokens, ReasoningFormat::ThinkTags), "a token-id prompt reports");
    GenerationRequest parallel = chat;
    parallel.parallel_decoding = true;
    failures += check(!reports_thought_tokens(qwen4, parallel, ReasoningFormat::ThinkTags),
                      "parallel field decoding reports");
    return failures;
}

int test_tool_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{12, 6};
    const std::vector<ToolCall> calls = {
        ToolCall{"call_abc", "get_weather", R"({"city":"Paris"})"}};
    const Json j = Json::parse(
        make_chat_completion_tool_response("id-tool", "m", 222, "", "need weather", calls, usage));

    failures += check(j.at("object") == "chat.completion", "tool response object");
    const Json& choice = j.at("choices").at(0);
    failures += check(choice.at("finish_reason") == "tool_calls", "tool finish reason");
    const Json& message = choice.at("message");
    failures += check(message.at("role") == "assistant", "tool message role");
    failures += check(message.at("content").is_null(), "empty tool content is null");
    failures += check(message.at("reasoning_content") == "need weather", "tool reasoning carried");
    const Json& call = message.at("tool_calls").at(0);
    failures += check(call.at("id") == "call_abc", "tool call id");
    failures += check(call.at("type") == "function", "tool call type");
    failures += check(call.at("function").at("name") == "get_weather", "tool function name");
    failures += check(call.at("function").at("arguments") == R"({"city":"Paris"})",
                      "tool function arguments");
    failures += check(j.at("usage").at("total_tokens") == 18, "tool usage total");

    const Json with_content = Json::parse(make_chat_completion_tool_response(
        "id-tool-2", "m", 223, "Calling weather.", "", calls, usage));
    failures +=
        check(with_content.at("choices").at(0).at("message").at("content") == "Calling weather.",
              "tool content prefix carried");
    TokenDetail detail;
    detail.include_token_ids = detail.include_logprobs = true;
    detail.prompt_token_ids = {4, 5};
    detail.completion_token_ids = {6, 7};
    detail.logprobs = {-0.25f, -0.5f};
    detail.texts = {"<tool_call>", "</tool_call>"};
    const Json training = Json::parse(make_chat_completion_tool_response(
        "id-train", "m", 224, "", "", calls, usage, detail));
    failures += check(training["prompt_token_ids"] == Json::array({4, 5}), "tool prompt IDs retained");
    failures += check(training["choices"][0]["token_ids"] == Json::array({6, 7}), "tool completion IDs retained");
    failures += check(training["choices"][0]["logprobs"]["content"].size() == 2, "tool policy logprobs retained");
    const Json chunk = parse_sse(make_chat_chunk_token_detail("id-train", "m", 224, detail, false));
    failures += check(chunk["choices"][0]["token_ids"] == Json::array({6, 7}), "stream token IDs retained");
    failures += check(chunk["choices"][0]["logprobs"] == training["choices"][0]["logprobs"], "stream policy scores retained");
    failures += check(chunk["choices"][0]["delta"].empty() && chunk["choices"][0]["finish_reason"].is_null(), "detail chunk has no text or terminal reason");
    return failures;
}

int test_chunk_serialization() {
    int failures    = 0;
    const Json role = parse_sse(make_chat_chunk_role("id", "m", 1, false));
    failures += check(role.at("object") == "chat.completion.chunk", "chunk object");
    failures += check(role.at("choices").at(0).at("delta").at("role") == "assistant", "role delta");
    failures += check(!role.contains("usage"), "no usage key when include_usage=false");

    const Json content = parse_sse(make_chat_chunk_content("id", "m", 1, "tok", false));
    failures +=
        check(content.at("choices").at(0).at("delta").at("content") == "tok", "content delta");

    // Reasoning deltas carry reasoning_content (not content) so clients render them
    // as a separate thinking channel.
    const Json reasoning = parse_sse(make_chat_chunk_reasoning("id", "m", 1, "why", false));
    failures += check(reasoning.at("choices").at(0).at("delta").at("reasoning_content") == "why",
                      "reasoning delta");
    failures += check(!reasoning.at("choices").at(0).at("delta").contains("content"),
                      "reasoning delta has no content key");

    // When usage reporting is on, content-bearing chunks carry usage: null.
    const Json role_usage = parse_sse(make_chat_chunk_role("id", "m", 1, true));
    failures += check(role_usage.contains("usage") && role_usage.at("usage").is_null(),
                      "role usage null when include_usage=true");
    const Json content_usage = parse_sse(make_chat_chunk_content("id", "m", 1, "x", true));
    failures += check(content_usage.contains("usage") && content_usage.at("usage").is_null(),
                      "content usage null when include_usage=true");

    // Final chunk carries finish_reason with an empty delta and no usage stats.
    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "length", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "length",
                      "final finish_reason");
    failures += check(final_chunk.at("choices").at(0).at("delta").empty(), "final delta empty");
    failures += check(final_chunk.contains("usage") && final_chunk.at("usage").is_null(),
                      "final usage null (stats live on dedicated chunk)");

    const Json final_no_usage = parse_sse(make_chat_chunk_final("id", "m", 1, "stop", false));
    failures += check(!final_no_usage.contains("usage"), "no usage key when include_usage=false");

    // Dedicated usage chunk: empty choices, populated usage.
    const CompletionUsage usage{2, 5};
    const Json usage_chunk = parse_sse(make_chat_chunk_usage("id", "m", 1, usage));
    failures += check(usage_chunk.at("choices").is_array() && usage_chunk.at("choices").empty(),
                      "usage chunk has empty choices");
    failures +=
        check(usage_chunk.at("usage").at("prompt_tokens") == 2, "usage chunk prompt_tokens");
    failures += check(usage_chunk.at("usage").at("total_tokens") == 7, "usage chunk total");

    failures += check(sse_done() == "data: [DONE]\n\n", "done sentinel");
    return failures;
}

int test_tool_chunk_serialization() {
    int failures                      = 0;
    const std::vector<ToolCall> calls = {
        ToolCall{"call_abc", "get_weather", R"({"city":"Paris"})"}};
    const Json chunk = parse_sse(make_chat_chunk_tool_calls("id", "m", 1, calls, true));
    failures += check(chunk.at("object") == "chat.completion.chunk", "tool chunk object");
    const Json& delta = chunk.at("choices").at(0).at("delta");
    const Json& call  = delta.at("tool_calls").at(0);
    failures += check(call.at("index") == 0, "tool chunk index");
    failures += check(call.at("id") == "call_abc", "tool chunk id");
    failures += check(call.at("type") == "function", "tool chunk type");
    failures += check(call.at("function").at("name") == "get_weather", "tool chunk name");
    failures +=
        check(call.at("function").at("arguments") == R"({"city":"Paris"})", "tool chunk arguments");
    failures +=
        check(chunk.contains("usage") && chunk.at("usage").is_null(), "tool chunk usage null");

    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "tool_calls", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "tool_calls",
                      "tool final finish reason");
    return failures;
}

int test_models_and_error() {
    int failures    = 0;
    const Json list = Json::parse(make_models_list("qwen3.6-27b", 1));
    failures += check(list.at("object") == "list", "models list object");
    failures += check(list.at("data").at(0).at("id") == "qwen3.6-27b", "models list id");
    failures += check(list.at("data").at(0).at("object") == "model", "models list entry object");
    failures += check(list.at("data").at(0).at("owned_by") == "surogate", "models list owner");
    failures += check(!list.at("data").at(0).contains("max_model_len") &&
                          !list.at("data").at(0).contains("context_length"),
                      "models list without a context omits it");

    // The served context, on the model and on each adapter, under vLLM's and OpenRouter's names.
    const Json sized = Json::parse(make_models_list("qwen3.6-27b", 1, {"adapter-a"}, 1048576));
    for (const Json& entry : sized.at("data")) {
        failures += check(entry.at("max_model_len") == 1048576, "models list max_model_len");
        failures += check(entry.at("context_length") == 1048576, "models list context_length");
    }
    failures += check(sized.at("data").size() == 2 && sized.at("data").at(1).at("parent") == "qwen3.6-27b",
                      "models list adapter entry");

    const Json one = Json::parse(make_model_object("qwen3.6-27b", 1));
    failures += check(one.at("id") == "qwen3.6-27b" && one.at("object") == "model", "model object");
    failures += check(one.at("owned_by") == "surogate", "model owner");
    const Json one_sized = Json::parse(make_model_object("qwen3.6-27b", 1, 262144));
    failures += check(one_sized.at("max_model_len") == 262144 && one_sized.at("context_length") == 262144,
                      "model object context");

    ApiError error;
    error.status   = 400;
    error.type     = "invalid_request_error";
    error.message  = "bad";
    error.param    = "messages";
    const Json err = Json::parse(make_error_body(error));
    failures += check(err.at("error").at("message") == "bad", "error message");
    failures += check(err.at("error").at("type") == "invalid_request_error", "error type");
    failures += check(err.at("error").at("param") == "messages", "error param");
    failures += check(err.at("error").at("code").is_null(), "error code null when empty");
    return failures;
}

int test_finish_reason_wire() {
    int failures = 0;
    failures += check(std::string(finish_reason_wire(sinfer::FinishReason::StopToken)) == "stop",
                      "stop token wire");
    failures +=
        check(std::string(finish_reason_wire(sinfer::FinishReason::OutputLimit)) == "length",
              "output limit wire");
    failures += check(std::string(finish_reason_wire(sinfer::FinishReason::Cancelled)) == "stop",
                      "cancelled maps to stop");
    return failures;
}

// A generation the server cancelled is answered with an error, never a completion: a shutdown
// is retryable (503), a departed client keeps the 499 of a cancel during preparation, and any
// other cancel is the server's own (500). The body is the OpenAI error object.
int test_cancelled_generation_error() {
    int failures = 0;
    const ApiError shutdown = cancelled_generation_error(true, false);
    failures += check(shutdown.status == 503, "shutdown cancel status");
    failures += check(shutdown.code == "service_unavailable", "shutdown cancel code");
    failures += check(shutdown.type == "server_error", "shutdown cancel type");
    failures += check(cancelled_generation_error(true, true).status == 503,
                      "shutdown wins over a departed client");
    const ApiError gone = cancelled_generation_error(false, true);
    failures += check(gone.status == 499 && gone.code == "client_disconnected", "client cancel");
    const ApiError own = cancelled_generation_error(false, false);
    failures += check(own.status == 500 && own.code == "generation_cancelled", "server's own cancel");
    const Json body = Json::parse(make_error_body(shutdown));
    failures += check(body.at("error").at("code") == "service_unavailable", "shutdown error body code");
    failures += check(!body.at("error").at("message").get<std::string>().empty(), "shutdown error message");
    failures += check(!body.contains("choices"), "shutdown error carries no choices");
    return failures;
}

// /tokenize with token strings: a token that holds part of a UTF-8 sequence must not fail the
// response (nlohmann::json throws type_error.316 on such a string). The strings get U+FFFD for
// the incomplete bytes and token_bytes keeps them exactly.
int test_tokenize_response() {
    int failures = 0;
    const std::vector<sinfer::TokenId> ids{9707, 100, 101, 102};
    // "Hi", then U+4F60 (e4 bd a0) split over two tokens, then a lone continuation byte.
    const std::vector<std::string> texts{"Hi", "\xe4\xbd", "\xa0", "\x89"};
    std::string dumped;
    try {
        dumped = make_tokenize_response(ids, 4096, &texts);
    } catch (const std::exception& error) {
        return fail(std::string("tokenize response threw: ") + error.what());
    }
    const Json body = Json::parse(dumped);
    failures += check(body.at("count") == 4, "tokenize count");
    failures += check(body.at("max_model_len") == 4096, "tokenize max_model_len");
    failures += check(body.at("tokens") == Json(ids), "tokenize ids");
    const Json& strs = body.at("token_strs");
    failures += check(strs.size() == 4 && strs.at(0) == "Hi", "valid token string kept");
    failures += check(strs.at(1).get<std::string>().find("\xef\xbf\xbd") != std::string::npos,
                      "incomplete sequence replaced by U+FFFD");
    failures += check(strs.at(3) == "\xef\xbf\xbd", "lone continuation byte replaced by U+FFFD");
    const Json& bytes = body.at("token_bytes");
    failures += check(bytes.size() == 4, "one byte list per token");
    failures += check(bytes.at(0) == Json::array({72, 105}), "ascii token bytes");
    failures += check(bytes.at(1) == Json::array({0xe4, 0xbd}), "split character first bytes exact");
    failures += check(bytes.at(2) == Json::array({0xa0}), "split character last byte exact");
    failures += check(bytes.at(3) == Json::array({0x89}), "lone byte exact");
    const Json plain = Json::parse(make_tokenize_response(ids, 4096, nullptr));
    failures += check(!plain.contains("token_strs") && !plain.contains("token_bytes"),
                      "no token strings unless asked");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    {
        nlohmann::ordered_json body = {{"model", "test"}, {"messages", {{{"role", "user"}, {"content", "hello"}}}}};
        failures += check(!parse_chat_completion_request(body, default_limits()).thinking_token_budget, "absent budget");
        for (const int cap : {0, 1, 128, 3072}) {
            body["thinking_token_budget"] = cap;
            failures += check(parse_chat_completion_request(body, default_limits()).thinking_token_budget == cap,
                              "per-request budget did not round trip");
        }
        for (const auto& value : nlohmann::ordered_json::array({-1, 1.5, "4", 1ULL << 40})) {
            body["thinking_token_budget"] = value;
            failures += check(throws_api([&] { (void)parse_chat_completion_request(body, default_limits()); }),
                              "invalid budget accepted");
        }
    }
    failures += test_parse_string_content();
    failures += test_preserve_thinking_options();
    failures += test_reasoning_effort();
    failures += test_effort_vocabulary_is_the_templates();
    failures += test_parse_parts_and_flatten();
    failures += test_tool_definitions_render_as_vllm();
    failures += test_reasoning_and_tool_content_forms();
    failures += test_instruction_roles_preserved();
    failures += test_parse_media_in_translate();
    failures += test_reject_unsupported();
    failures += test_parse_function_tools_and_choices();
    failures += test_parse_tool_history_messages();
    failures += test_parse_stop_and_max_tokens();
    failures += test_prompt_token_bounds();
    failures += test_token_media_rejected();
    failures += test_optional_field_types();
    failures += test_parse_sampling_carried();
    failures += test_routed_experts_wire();
    failures += test_response_serialization();
    failures += test_reasoning_usage();
    failures += test_tool_response_serialization();
    failures += test_chunk_serialization();
    failures += test_tool_chunk_serialization();
    failures += test_models_and_error();
    failures += test_finish_reason_wire();
    failures += test_cancelled_generation_error();
    failures += test_tokenize_response();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
