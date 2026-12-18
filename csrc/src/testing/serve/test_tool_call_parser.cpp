#include "serve/output_parsers.h"
#include "serve/tool_call_parser.h"
#include "serve/tool_constraints.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace {

using Json = nlohmann::json;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

sinfer::serve::ToolDefinition tool(const std::string& name, const std::string& properties) {
    sinfer::serve::ToolDefinition out;
    out.name            = name;
    out.parameters_json = R"({"type":"object","properties":)" + properties + "}";
    return out;
}

int test_single_call() {
    const sinfer::serve::ParsedToolCallOutput parsed =
        sinfer::serve::parse_qwen_tool_call_output("Calling weather.\n"
                                                   "<tool_call>\n"
                                                   "<function=get_weather>\n"
                                                   "<parameter=city>\nParis\n</parameter>\n"
                                                   "<parameter=days>\n2\n</parameter>\n"
                                                   "</function>\n"
                                                   "</tool_call>",
                                                   64,
                                                   {tool("get_weather", R"({"city":{"type":"string"},"days":{"type":"integer"}})")});

    int failures = 0;
    failures += check(parsed.is_tool_call_response, "single call parsed as tool response");
    failures += check(parsed.content == "Calling weather.", "content prefix trimmed");
    failures += check(parsed.tool_calls.size() == 1, "one parsed call");
    failures += check(parsed.tool_calls[0].id.rfind("call_", 0) == 0, "generated call id prefix");
    failures += check(parsed.tool_calls[0].name == "get_weather", "function name parsed");
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args.at("city") == "Paris", "string parameter parsed");
    failures += check(args.at("days") == 2, "number parameter parsed");
    return failures;
}

// Arguments come back in the order the model wrote them, nested objects included, as vLLM returns
// them: the client sends them back in the next request's history, where they are rendered to the
// model as its own earlier call. A sorted map returned them alphabetically.
int test_arguments_keep_emission_order() {
    const sinfer::serve::ParsedToolCallOutput parsed = sinfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=create>\n"
        "<parameter=zeta>\nlast letter\n</parameter>\n"
        "<parameter=alpha>\n{\"y\": 1, \"b\": 2}\n</parameter>\n"
        "<parameter=mid>\n3\n</parameter>\n"
        "</function>\n</tool_call>",
        64, {tool("create", R"({"alpha":{"type":"object"},"mid":{"type":"integer"}})")});
    int failures = check(parsed.tool_calls.size() == 1, "one call parsed");
    if (failures != 0) { return failures; }
    // Serialised as vLLM serialises them (Python's json.dumps): ", " and ": " separators.
    failures += check(parsed.tool_calls[0].arguments_json == R"({"zeta": "last letter", "alpha": {"y": 1, "b": 2}, "mid": 3})",
                      "arguments reordered: " + parsed.tool_calls[0].arguments_json);
    return failures;
}

// Without a schema for a parameter, vLLM keeps its value as text; so does the engine.
int test_undeclared_values_stay_text() {
    const auto parsed = sinfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=f>\n<parameter=n>\n5\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>",
        64, {tool("f", R"({"b":{"type":"boolean"}})")});
    return check(parsed.tool_calls.size() == 1 && parsed.tool_calls[0].arguments_json == R"({"n": "5", "b": true})",
                 "undeclared parameter stays text");
}

int test_multiple_calls_and_json_values() {
    const sinfer::serve::ParsedToolCallOutput parsed = sinfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n"
        "<function=first>\n"
        "<parameter=payload>\n{\"ok\":true,\"items\":[1,2]}\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=second>\n"
        "<parameter=value>\nplain text\n</parameter>\n"
        "</function>\n"
        "</tool_call>",
        64, {tool("first", R"({"payload":{"type":"object"}})"), tool("second", R"({"value":{"type":"string"}})")});

    int failures = 0;
    failures += check(parsed.is_tool_call_response, "multiple calls parsed as tool response");
    failures += check(parsed.tool_calls.size() == 2, "two parsed calls");
    failures += check(parsed.tool_calls[0].name == "first", "first call name");
    failures += check(parsed.tool_calls[1].name == "second", "second call name");
    const Json first = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(first.at("payload").at("ok") == true, "object parameter bool");
    failures += check(first.at("payload").at("items").at(1) == 2, "object parameter array");
    const Json second = Json::parse(parsed.tool_calls[1].arguments_json);
    failures += check(second.at("value") == "plain text", "plain text parameter string");
    return failures;
}

int test_malformed_falls_back_to_text() {
    const std::string text = "<tool_call>\n<function=get_weather>\n";
    const sinfer::serve::ParsedToolCallOutput parsed =
        sinfer::serve::parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(!parsed.is_tool_call_response, "malformed xml is not tool response");
    failures += check(parsed.content == text, "malformed xml preserved as text");
    failures += check(parsed.tool_calls.empty(), "malformed xml has no calls");
    return failures;
}

int test_suffix_after_tool_preserves_content() {
    const std::string text = "<tool_call>\n"
                             "<function=get_weather>\n"
                             "<parameter=city>\nParis\n</parameter>\n"
                             "</function>\n"
                             "</tool_call>\n"
                             "extra answer";
    const sinfer::serve::ParsedToolCallOutput parsed =
        sinfer::serve::parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1, "call preserved with trailing text");
    failures += check(parsed.content == "\nextra answer", "trailing answer preserved separately");
    return failures;
}

int test_configured_name_limit() {
    const std::string name(128, 'a');
    const std::string text = "<tool_call>\n<function=" + name + ">\n</function>\n</tool_call>";

    const sinfer::serve::ParsedToolCallOutput anthropic =
        sinfer::serve::parse_qwen_tool_call_output(text, 128);
    const sinfer::serve::ParsedToolCallOutput openai =
        sinfer::serve::parse_qwen_tool_call_output(text, 64);
    const std::string too_long_text =
        "<tool_call>\n<function=" + std::string(129, 'a') + ">\n</function>\n</tool_call>";
    const sinfer::serve::ParsedToolCallOutput too_long =
        sinfer::serve::parse_qwen_tool_call_output(too_long_text, 128);

    int failures = 0;
    failures += check(anthropic.is_tool_call_response && anthropic.tool_calls.size() == 1 &&
                          anthropic.tool_calls[0].name == name,
                      "128-character name accepted with Anthropic limit");
    failures +=
        check(!openai.is_tool_call_response, "128-character name rejected with OpenAI limit");
    failures +=
        check(!too_long.is_tool_call_response, "129-character name rejected with Anthropic limit");
    return failures;
}

int test_incremental_filter_valid_tool() {
    sinfer::serve::ToolCallStreamFilter filter;
    std::string visible;
    visible += filter.feed("Calling weather.  \n<tool_");
    visible += filter.feed("call>\n<function=get_weather>");
    visible += filter.feed("\n</function>\n</tool_call>");
    visible += filter.finish(true);
    int failures = 0;
    failures += check(visible == "Calling weather.",
                      "valid tool filter did not stream the trimmed content prefix");
    failures +=
        check(filter.emitted_bytes() == visible.size(), "valid tool filter byte count mismatch");
    return failures;
}

int test_incremental_filter_fallback() {
    const std::string original = "prefix  \n<tool_call>\n<function=broken>";
    sinfer::serve::ToolCallStreamFilter malformed;
    std::string restored;
    restored += malformed.feed(original.substr(0, 10));
    restored += malformed.feed(original.substr(10));
    restored += malformed.finish(false);

    sinfer::serve::ToolCallStreamFilter normal;
    std::string ordinary;
    ordinary += normal.feed("ordinary text  ");
    ordinary += normal.finish(false);

    int failures = 0;
    failures += check(restored == original, "malformed tool filter fallback lost raw bytes");
    failures +=
        check(ordinary == "ordinary text  ", "ordinary filtered output lost trailing whitespace");
    return failures;
}

int test_checkpoint_json_and_schema_strings() {
    using sinfer::serve::parse_qwen_tool_call_output;
    sinfer::serve::ToolDefinition tool;
    tool.name = "files.write";
    tool.parameters_json = R"({"type":"object","properties":{"text":{"$ref":"#/$defs/Text"},"count":{"type":"integer"}},"$defs":{"Text":{"type":"string"}}})";
    const auto parsed = parse_qwen_tool_call_output(
        "<tool_call><function=files.write><parameter=text>\n  007\n\n</parameter>"
        "<parameter=count>\n3\n</parameter></function></tool_call>", 64, {tool});
    int failures = check(parsed.tool_calls.size() == 1, "namespaced function parsed");
    if (parsed.tool_calls.empty()) { return failures; }
    auto args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args["text"] == "  007\n" && args["count"] == 3, "schema preserves string bytes and numeric types");
    const auto json = parse_qwen_tool_call_output(
        R"(<tool_call>{"name":"files.write","arguments":{"text":"007","count":3}}</tool_call>)", 64, {tool});
    failures += check(json.tool_calls.size() == 1, "Qwen3/Hermes JSON accepted");
    if (!json.tool_calls.empty()) {
        args = Json::parse(json.tool_calls[0].arguments_json);
        failures += check(args["text"] == "007" && args["count"] == 3, "JSON types preserved");
    }
    const std::string duplicate = "<tool_call><function=f><parameter=x>1</parameter>"
                                  "<parameter=x>2</parameter></function></tool_call>";
    const auto repeated = parse_qwen_tool_call_output(duplicate, 64);
    failures += check(repeated.tool_calls.size() == 1 && repeated.tool_calls[0].arguments_json == R"({"x": "2"})",
                      "a repeated parameter keeps its last value, as vLLM's parser does");
    tool.parameters_json = R"({"properties":{"text":{"anyOf":[{"type":"string"},{"type":"null"}]}}})";
    const auto nullable = parse_qwen_tool_call_output(
        "<tool_call><function=files.write><parameter=text>123</parameter></function></tool_call>", 64, {tool});
    failures += check(nullable.tool_calls.size() == 1 &&
                      Json::parse(nullable.tool_calls[0].arguments_json)["text"] == "123",
                      "nullable string does not become a number");
    return failures;
}

} // namespace

int test_literal_schema_types() {
    using namespace sinfer::serve;
    int failures = 0;
    const auto verify = [&](const std::string& raw, const Json& property, const Json& expected) {
        ToolDefinition tool;
        tool.name = "pick";
        tool.strict = true;
        tool.strict_set = true;
        tool.parameters_json = Json{{"type", "object"}, {"properties", {{"code", property}}},
                                    {"required", Json::array({"code"})},
                                    {"$defs", {{"Code", {{"const", raw}}}}}}.dump();
        const std::string qwen = "<tool_call><function=pick><parameter=code>" + raw +
                                 "</parameter></function></tool_call>";
        const std::string spark = "<tool_call>pick<arg_key>code</arg_key><arg_value>" + raw +
                                  "</arg_value></tool_call>";
        // Strict, so generated under the tool grammar: the XML call keeps the schema's reading where vLLM's
        // conversion (which reads neither const nor $ref) would leave the schema.
        for (const auto& parsed : {parse_qwen_tool_call_output(qwen, 64, {tool}, true),
                                   parse_spark_tool_call_output(spark, 64, {tool})}) {
            failures += check(parsed.tool_calls.size() == 1, "literal-schema tool call parsed");
            if (parsed.tool_calls.empty()) { continue; }
            failures += check(Json::parse(parsed.tool_calls[0].arguments_json).at("code") == expected,
                              "XML argument changed the schema's literal type");
            failures += check(tool_arguments_match_schema(tool, parsed.tool_calls[0].arguments_json),
                              "XML argument must satisfy the literal schema");
        }
    };
    for (const auto* raw : {"123", "0", "true", "false", "null", "1.0"}) {
        verify(raw, {{"const", raw}}, raw);
        verify(raw, {{"enum", Json::array({raw, "other"})}}, raw);
        verify(raw, {{"$ref", "#/$defs/Code"}}, raw);
        verify(raw, {{"anyOf", Json::array({Json{{"const", raw}}, Json{{"const", 99}}})}}, raw);
        verify(raw, {{"type", Json::array({"string", "null"})}, {"enum", Json::array({raw})}}, raw);
    }
    verify("123", {{"enum", Json::array({"123", 456})}}, "123");
    verify("456", {{"enum", Json::array({"123", 456})}}, 456);
    verify("true", {{"const", true}}, true);
    verify("null", {{"enum", Json::array({"yes", nullptr})}}, nullptr);
    return failures;
}

// Gemma 4's own notation, as its chat template writes a call back (format_argument): strings in
// `<|"|>` marks, bare keys, nested objects and lists, Jinja's spelling of other scalars.
int test_gemma4_calls() {
    using namespace sinfer::serve;
    int failures = 0;
    ToolDefinition tool;
    tool.name = "files.write";
    tool.parameters_json = R"({"type":"object","properties":{"path":{"type":"string"},"code":{"type":"string"},"count":{"type":"integer"}}})";
    const auto parsed = parse_gemma4_tool_call_output(
        "Writing it.\n<|tool_call>call:files.write{code:007,count:3,flags:[true,None,1.5],"
        "meta:{note:<|\"|>a, {b}: c<tool_call|><|\"|>,tags:[<|\"|>x<|\"|>]},"
        "path:<|\"|>/tmp/a b.txt<|\"|>}<tool_call|><|tool_call>call:clock{}<tool_call|>",
        64, {tool});
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 2, "two Gemma 4 calls");
    failures += check(parsed.content == "Writing it.", "Gemma 4 content before the call kept");
    if (parsed.tool_calls.size() != 2) { return failures + 1; }
    failures += check(parsed.tool_calls[0].name == "files.write" && parsed.tool_calls[1].name == "clock",
                      "Gemma 4 call names");
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args["path"] == "/tmp/a b.txt", "quoted string argument");
    failures += check(args["code"] == "007" && args["count"] == 3, "bare scalars typed by the schema");
    failures += check(args["flags"] == Json::array({true, nullptr, 1.5}), "list of booleans, None and a number");
    failures += check(args["meta"] == Json{{"note", "a, {b}: c<tool_call|>"}, {"tags", Json::array({"x"})}},
                      "nested object whose string spells delimiters and the closing marker");
    failures += check(Json::parse(parsed.tool_calls[1].arguments_json) == Json::object(), "empty arguments");

    const auto quoted_keys = parse_gemma4_tool_call_output(
        "<|tool_call>call:files.write{<|\"|>path<|\"|>:<|\"|>a<|\"|>,count:\"2, not 3\"}<tool_call|>", 64);
    failures += check(quoted_keys.tool_calls.size() == 1 &&
                          Json::parse(quoted_keys.tool_calls[0].arguments_json) ==
                              Json{{"path", "a"}, {"count", "2, not 3"}},
                      "quoted keys and a JSON string the model wrote instead");

    for (const std::string malformed :
         {"<|tool_call>call:f{a:<|\"|>open}<tool_call|>", "<|tool_call>call:f{a:1",
          "<|tool_call>call:f{a:1,a:2}<tool_call|>", "<|tool_call>call:bad name{}<tool_call|>",
          "<|tool_call>f{a:1}<tool_call|>"}) {
        const auto fallback = parse_gemma4_tool_call_output(malformed, 64);
        failures += check(!fallback.is_tool_call_response && fallback.content == malformed,
                          "malformed Gemma 4 call stays visible: " + malformed);
    }
    failures += check(parse_gemma4_tool_call_output("call:f{a:1}", 64).tool_calls.empty(),
                      "a call without its markers is prose");

    const std::string streamed = "Sure.  \n<|tool_call>call:clock{}<tool_call|>";
    for (std::size_t split = 0; split <= streamed.size(); ++split) {
        ToolCallStreamFilter filter(false, false, true);
        std::string visible = filter.feed(std::string_view(streamed).substr(0, split));
        visible += filter.feed(std::string_view(streamed).substr(split));
        visible += filter.finish(true);
        failures += check(visible == "Sure.", "Gemma 4 call leaked through split streaming");
    }
    return failures;
}

// Mistral (tekken v11+): `[TOOL_CALLS]name[ARGS]{json}` per call, as NemoChonk-Nano writes them (golden vLLM output).
int test_mistral_calls() {
    using namespace sinfer::serve;
    int failures = 0;
    const auto single = parse_mistral_tool_call_output("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Cluj\"}", 64);
    failures += check(single.is_tool_call_response && single.tool_calls.size() == 1 &&
                          single.tool_calls[0].name == "get_weather" &&
                          single.tool_calls[0].arguments_json == "{\"city\": \"Cluj\"}" && single.content.empty(),
                      "one Mistral call, arguments as written");
    const auto two = parse_tool_calls(ToolCallFormat::Mistral,
                                      "Checking both.\n[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Cluj\"}"
                                      "[TOOL_CALLS]get_time[ARGS] {\"tz\": \"Europe/Bucharest\"} ",
                                      64);
    failures += check(two.is_tool_call_response && two.tool_calls.size() == 2 && two.content == "Checking both." &&
                          two.tool_calls[1].name == "get_time" &&
                          Json::parse(two.tool_calls[1].arguments_json) == Json{{"tz", "Europe/Bucharest"}},
                      "parallel Mistral calls after content");
    const auto braced = parse_mistral_tool_call_output("[TOOL_CALLS]clock{}", 64);
    failures += check(braced.tool_calls.size() == 1 && braced.tool_calls[0].name == "clock" &&
                          braced.tool_calls[0].arguments_json == "{}",
                      "name{args} without [ARGS]");
    for (const std::string malformed : {"[TOOL_CALLS]f[ARGS]{\"a\": ", "[TOOL_CALLS][ARGS]{}", "[TOOL_CALLS]f[ARGS][1]",
                                        "[TOOL_CALLS]bad name[ARGS]{}", "[TOOL_CALLS]f"}) {
        const auto fallback = parse_mistral_tool_call_output(malformed, 64);
        failures += check(!fallback.is_tool_call_response && fallback.content == malformed,
                          "malformed Mistral call stays visible: " + malformed);
    }
    failures += check(parse_mistral_tool_call_output("get_weather{\"city\": \"Cluj\"}", 64).tool_calls.empty(),
                      "a call without [TOOL_CALLS] is prose");
    failures += check(parse_tool_call_format("mistral") == ToolCallFormat::Mistral, "mistral parser name");

    const std::string streamed = "Sure.  \n[TOOL_CALLS]clock[ARGS]{}";
    for (std::size_t split = 0; split <= streamed.size(); ++split) {
        ToolCallStreamFilter filter(false, false, false, false, true);
        std::string visible = filter.feed(std::string_view(streamed).substr(0, split));
        visible += filter.feed(std::string_view(streamed).substr(split));
        visible += filter.finish(true);
        failures += check(visible == "Sure.", "Mistral call leaked through split streaming");
    }
    return failures;
}

int main() {
    int failures = 0;
    failures += test_mistral_calls();
    failures += test_arguments_keep_emission_order();
    failures += test_undeclared_values_stay_text();
    failures += test_gemma4_calls();
    failures += test_single_call();
    failures += test_multiple_calls_and_json_values();
    failures += test_malformed_falls_back_to_text();
    failures += test_suffix_after_tool_preserves_content();
    failures += test_configured_name_limit();
    failures += test_incremental_filter_valid_tool();
    failures += test_incremental_filter_fallback();
    failures += test_checkpoint_json_and_schema_strings();
    failures += test_literal_schema_types();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
