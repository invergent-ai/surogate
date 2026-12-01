// Inkling-2 tool-call parser: a JSON null in a call's arguments stays null whatever type the tool schema declares
// (CPU only; no model or vectors needed).
//
// vLLM's ParserEngine._coerce_value re-reads every non-string scalar as its JSON text and lets the schema type it;
// for a schema whose types include string but not null / object / array (plain string, string enum, string items,
// anyOf with string) that kept the text, so the model's null became the STRING "null" while an integer
// parameter of the same call kept its null (e.g. {"flight_date": "null", "seats": null}). The parser now keeps
// nulls; a quoted "null" the model wrote is still a string; every other coercion is unchanged.
//
// Usage: sinfer_inkling_tool_nulls_test

#include "family/impl/frontend/inkling_parse.h"
#include "family/impl/frontend/inkling_render.h"

#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ink = sinfer::family::frontend_internal::inkling;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what, const std::string& got = {}) {
    std::printf("%-78s %s%s%s\n", what.c_str(), ok ? "PASS" : "FAIL", ok ? "" : "  got ", ok ? "" : got.c_str());
    if (!ok) { ++g_failures; }
}

ink::ParserVocabulary vocabulary() {
    static const std::vector<std::string> kSpellings = {
        "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>",
        "<|content_image|>", "<|content_model_end_sampling|>", "<|content_thinking|>", "<|content_tool_error|>",
        "<|content_xml|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|end_message|>"};
    const ink::SpecialTokens tokens = ink::SpecialTokens::resolve([](std::string_view s) -> std::optional<int> {
        for (std::size_t i = 0; i < kSpellings.size(); ++i) {
            if (kSpellings[i] == s) { return 200000 + static_cast<int>(i); }
        }
        return std::nullopt;
    });
    return ink::ParserVocabulary::from(tokens, kSpellings);
}

// A tool schema as clients often send it: nullable fields declared as a plain "string", one integer, a nested
// object and an array of strings, an enum, anyOf integer / string, a boolean, a number, an object, and a field whose
// schema allows null explicitly.
constexpr const char* kBody = R"({"model": "m", "messages": [{"role": "user", "content": "book"}], "tools": [
 {"type": "function", "function": {"name": "book", "description": "d", "parameters": {"type": "object", "properties": {
  "flight_date": {"type": "string"}, "seats": {"type": "integer"}, "note": {"type": "string"},
  "meta": {"type": "object", "properties": {"code": {"type": "string"}, "n": {"type": "integer"}}},
  "tags": {"type": "array", "items": {"type": "string"}}, "cls": {"enum": ["eco", "biz"]},
  "any": {"anyOf": [{"type": "integer"}, {"type": "string"}]}, "flag": {"type": "boolean"},
  "price": {"type": "number"}, "extra": {"type": "object"},
  "maybe": {"type": ["string", "null"]}}}}}]})";

std::string call_arguments(const std::string& args, const ink::ParserVocabulary& vocab, const ink::ChatRequest& request) {
    const std::string text = "<|message_model|><|content_thinking|>x<|end_message|><|message_model|>book"
                             "<|content_invoke_tool_json|>{\"name\":\"book\",\"args\":" + args + "}<|end_message|>";
    const ink::ParsedOutput out = ink::parse_output(text, request, "stop", vocab);
    return out.tool_calls.size() == 1 ? out.tool_calls[0].arguments : std::string("<no single call>");
}

} // namespace

int main() {
    const ink::ParserVocabulary vocab = vocabulary();
    const ink::ChatRequest request = ink::parse_chat_request(kBody);
    struct Case {
        const char* what;
        const char* args;
        const char* want;
    };
    const Case cases[] = {
        // The reported case: null for a plain-string field next to null for an integer field.
        {"null stays null for a string field (and an integer field)", R"({"flight_date":null,"seats":null})",
         R"({"flight_date":null,"seats":null})"},
        // Nulls inside a nested object, an array of strings, an enum: null.
        {"null stays null in a nested object / array / enum",
         R"({"meta":{"code":null,"n":"3"},"tags":[null,"a"],"cls":null})",
         R"({"meta": {"code": null, "n": 3}, "tags": [null, "a"], "cls": null})"},
        // anyOf with string (the third shape that turned null into "null"), and types that kept null before too.
        {"null stays null for anyOf integer / string, boolean, number, object",
         R"({"any":null,"flag":null,"price":null,"extra":null})", R"({"any":null,"flag":null,"price":null,"extra":null})"},
        // A quoted "null" the model wrote is a string: it stays the string "null" for a string field.
        {"a quoted \"null\" stays a string for a string field", R"({"note":"null","flight_date":"2026-12-01"})",
         R"({"note":"null","flight_date":"2026-12-01"})"},
        // Unchanged coercions: integer text -> integer (the whole object is re-serialised then), null kept beside it.
        {"other coercions unchanged (integer text -> integer), null kept beside",
         R"({"seats":"2","flight_date":null})", R"({"seats": 2, "flight_date": null})"},
        // A schema that allows null: null stays null; a quoted "null" becomes null as before (vLLM's rule: the type
        // list names null first).
        {"nullable field: null stays null, quoted \"null\" -> null as before", R"({"maybe":null,"seats":"1"})",
         R"({"maybe": null, "seats": 1})"},
        {"nullable field: quoted \"null\" -> null (unchanged rule)", R"({"maybe":"null"})", R"({"maybe": null})"},
    };
    for (const Case& c : cases) {
        const std::string got = call_arguments(c.args, vocab, request);
        check(got == c.want, c.what, got);
    }
    std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILURES");
    return g_failures == 0 ? 0 : 1;
}
