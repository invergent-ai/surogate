// --system-prompt-append (system_prompt_append.h): the file's text, trimmed, is appended after a blank line to the
// first system or developer message, or becomes a system message of its own; on a request's messages (to_prompt_input)
// and on a chat-completions body's messages as a body-reading renderer parses them (inkling_render.h), with everything
// else left as it was. The prompt input built with the text equals the one built from a request the client changed
// itself.
#include "family/impl/frontend/inkling_json.h"
#include "family/impl/frontend/inkling_render.h"
#include "serve/serve_options.h"
#include "serve/system_prompt_append.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace sinfer::serve;
using sinfer::ChatRole;
using Json = nlohmann::ordered_json;
namespace ink = sinfer::family::frontend_internal::inkling;

namespace {

int failures = 0;
void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

const std::string kText = "You are a test model.\nSay so when asked.";

ChatTurn turn(ChatRole role, std::vector<std::string> texts) {
    ChatTurn result;
    result.role = role;
    for (std::string& text : texts) {
        result.content.push_back(ContentPart{ContentKind::Text, std::move(text), "text"});
    }
    return result;
}

// A prompt input's messages as JSON: every field the renderer reads.
Json flat(const sinfer::PromptInput& input) {
    Json out = Json::array();
    for (const auto& message : input.messages) {
        Json parts = Json::array();
        for (const auto& part : message.parts) {
            parts.push_back(Json{{"kind", static_cast<int>(part.kind)}, {"text", part.text}});
        }
        Json calls = Json::array();
        for (const auto& call : message.tool_calls) {
            calls.push_back(Json{{"id", call.id}, {"name", call.name}, {"arguments", call.arguments_json}});
        }
        out.push_back(Json{{"role", static_cast<int>(message.role)}, {"parts", parts},
                           {"reasoning", message.reasoning_content}, {"has_reasoning", message.has_reasoning_content},
                           {"tool_call_id", message.tool_call_id}, {"tool_calls", calls}});
    }
    return out;
}

sinfer::PromptInput prompt_input(const GenerationRequest& request, bool concatenate, std::string_view append = {}) {
    ResolvedPromptSemantics semantics;
    semantics.concatenate_text_parts = concatenate;
    return to_prompt_input(request, semantics, MediaAcquirer{}, append);
}

// What a client does to its own request (written out here, independently of the server's helpers): the first system
// or developer message's last text part gets "\n\n" + text, else a system message holding the text goes first.
GenerationRequest client_change(GenerationRequest request) {
    for (ChatTurn& message : request.messages) {
        if (message.role != ChatRole::System && message.role != ChatRole::Developer) { continue; }
        for (auto part = message.content.rbegin(); part != message.content.rend(); ++part) {
            if (part->kind == ContentKind::Text) {
                part->text = part->text + "\n\n" + kText;
                return request;
            }
        }
        message.content.push_back(ContentPart{ContentKind::Text, "\n\n" + kText, "text"});
        return request;
    }
    ChatTurn system;
    system.role = ChatRole::System;
    system.content.push_back(ContentPart{ContentKind::Text, kText, "text"});
    request.messages.insert(request.messages.begin(), system);
    return request;
}

std::string write_file(const std::filesystem::path& dir, const std::string& name, const std::string& content) {
    const auto path = dir / name;
    std::ofstream(path, std::ios::binary) << content;
    return path.string();
}

void loading(const std::filesystem::path& dir) {
    // Leading and trailing ASCII whitespace go (a client's str.strip() of a file whose edges are ASCII whitespace);
    // inner newlines stay.
    expect(load_system_prompt_append(write_file(dir, "a.txt", "\n  " + kText + "\n\n")) == kText, "trimmed text");
    expect(load_system_prompt_append(write_file(dir, "b.txt", "Ești un model.\n")) == "Ești un model.", "UTF-8 text");
    for (const auto& [name, content] : std::vector<std::pair<std::string, std::string>>{
             {"blank.txt", " \n\t\n"}, {"empty.txt", ""}, {"latin1.txt", "Ce\xbat\xe3"},
             {"bom.txt", "\xEF\xBB\xBFHello"}, {"bom_inner.txt", " \n\xEF\xBB\xBFHello"},
             {"long.txt", std::string(kSystemPromptAppendMaxBytes + 1, 'x')},
             {"long_padded.txt", "x" + std::string(kSystemPromptAppendMaxBytes, ' ')}}) {
        bool refused = false;
        try { (void)load_system_prompt_append(write_file(dir, name, content)); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused, name + " was accepted");
    }
    for (const auto& path : {dir / "missing.txt", dir}) {
        bool refused = false;
        try { (void)load_system_prompt_append(path.string()); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused, path.string() + " (missing file or directory) was accepted");
    }
    const std::string max = std::string(kSystemPromptAppendMaxBytes, 'y');
    expect(load_system_prompt_append(write_file(dir, "max.txt", max)) == max, "a file of the maximum size");

    // The serve option: unset by default; set, it holds the trimmed text.
    const auto parse = [](std::vector<std::string> args) {
        std::vector<char*> argv;
        for (std::string& arg : args) { argv.push_back(arg.data()); }
        return parse_serve_options(static_cast<int>(argv.size()), argv.data());
    };
    expect(!parse({"sinfer-serve", "model.sinfer"}).system_prompt_append.has_value(), "the option should be unset");
    const auto set = parse({"sinfer-serve", "model.sinfer", "--system-prompt-append", (dir / "a.txt").string()});
    expect(set.system_prompt_append == std::optional<std::string>(kText), "--system-prompt-append was not read");
}

void helpers() {
    // The target turn: the first system or developer turn, wherever it is.
    expect(!first_system_turn({turn(ChatRole::User, {"Hi"})}), "no system turn");
    expect(first_system_turn({turn(ChatRole::User, {"Hi"}), turn(ChatRole::Developer, {"D"}),
                              turn(ChatRole::System, {"S"})}) == std::optional<std::size_t>(1),
           "the first system or developer turn");

    // Its changed copy: the last text part gets the text; a turn without text gets a text part.
    const ChatTurn two = with_system_prompt_appended(turn(ChatRole::System, {"Be brief.", "Be kind."}), kText);
    expect(two.content.size() == 2 && two.content[0].text == "Be brief." &&
               two.content[1].text == "Be kind.\n\n" + kText,
           "the last text part gets the text");
    const ChatTurn none = with_system_prompt_appended(turn(ChatRole::System, {}), kText);
    expect(none.content.size() == 1 && none.content[0].kind == ContentKind::Text &&
               none.content[0].text == "\n\n" + kText,
           "a turn without text gets a text part");
    const ChatTurn inserted = system_prompt_turn(kText);
    expect(inserted.role == ChatRole::System && inserted.content.size() == 1 && inserted.content[0].text == kText,
           "the inserted system turn holds the text alone");

    // Insertion: only when the messages have no system or developer turn and are not left empty next to a body.
    GenerationRequest request;
    request.messages = {turn(ChatRole::User, {"Hi"})};
    expect(system_prompt_append_inserts(request), "a request without a system turn gets one inserted");
    request.messages.insert(request.messages.begin(), turn(ChatRole::Developer, {"D"}));
    expect(!system_prompt_append_inserts(request), "a request with a developer turn gets no insertion");
    GenerationRequest body_only;
    body_only.raw_chat_body = std::make_shared<const std::string>(R"({"messages":[]})");
    expect(!system_prompt_append_changes_messages(body_only) && !system_prompt_append_inserts(body_only),
           "empty messages next to a body are left alone");
}

void same_as_client() {
    // The prompt input built with the text equals the one built from the request the client changed itself, under
    // both text-part joining rules. The case that matters is an empty last text part: the joining puts a newline
    // before the client's non-empty part, which an append to the already joined parts would miss.
    std::vector<std::vector<ChatTurn>> cases = {
        {turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"A"}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"A", ""}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"A", "B"}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"", ""}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::Developer, {"A", ""}), turn(ChatRole::User, {"Hi"}), turn(ChatRole::System, {"Later"})},
        {turn(ChatRole::User, {"Hi"}), turn(ChatRole::System, {"Mid"}), turn(ChatRole::User, {"And?"})},
    };
    ChatTurn assistant = turn(ChatRole::Assistant, {""});
    assistant.reasoning_content = "think";
    assistant.has_reasoning_content = true;
    assistant.tool_calls.push_back(ToolCall{"c1", "f", "{}"});
    ChatTurn tool = turn(ChatRole::Tool, {"ok"});
    tool.tool_call_id = "c1";
    cases.push_back({turn(ChatRole::User, {"Hi"}), assistant, tool, turn(ChatRole::User, {"And?"})});
    cases.push_back({turn(ChatRole::System, {"S"}), turn(ChatRole::User, {"Hi"}), assistant, tool});
    for (std::size_t i = 0; i < cases.size(); ++i) {
        for (const bool concatenate : {false, true}) {
            GenerationRequest request;
            request.messages = cases[i];
            const Json server = flat(prompt_input(request, concatenate, kText));
            const Json client = flat(prompt_input(client_change(request), concatenate));
            expect(server == client, "case " + std::to_string(i) + (concatenate ? " (concatenated parts)" : "") +
                                         ": " + server.dump() + " != " + client.dump());
        }
    }
}

void requests() {
    // Restored-reasoning indices (--thinking-retention) point into the request's messages; with a system turn
    // inserted, the prompt input's turn is one further (what render_with_retention adds).
    GenerationRequest request;
    ChatTurn answer = turn(ChatRole::Assistant, {"Hello"});
    answer.reasoning_content = "restored";
    request.messages = {turn(ChatRole::User, {"Hi"}), answer, turn(ChatRole::User, {"?"})};
    request.thinking_retention.restored.push_back({.message = 1, .had_reasoning_field = false, .completed_turn = true});
    const sinfer::PromptInput input = prompt_input(request, false, kText);
    const std::size_t shift = restored_turn_shift(request, kText);
    expect(shift == 1 && input.messages.size() == 4 &&
               input.messages.at(request.thinking_retention.restored[0].message + shift).reasoning_content ==
                   "restored",
           "a restored index plus the insertion lands on its turn");
    expect(restored_turn_shift(request, {}) == 0, "without the text nothing moves");
    expect(request.messages.size() == 3, "the request itself is left as it was");
    request.messages.insert(request.messages.begin(), turn(ChatRole::System, {"S"}));
    expect(restored_turn_shift(request, kText) == 0, "an appended system turn moves nothing");

    // A body: handed over as sent, the text in the options for the renderer; the messages next to it get it too.
    // Empty messages next to a body (the renderer reads the body) stay empty.
    const Json body = {{"model", "m"}, {"messages", Json::array({Json{{"role", "user"}, {"content", "Hi"}}})}};
    GenerationRequest with_body;
    with_body.messages = {turn(ChatRole::User, {"Hi"})};
    with_body.raw_chat_body = std::make_shared<const std::string>(body.dump());
    const sinfer::PromptInput both = prompt_input(with_body, false, kText);
    expect(both.options.raw_chat_request == with_body.raw_chat_body && both.options.system_prompt_append == kText &&
               both.messages.size() == 2 && both.messages[0].parts[0].text == kText,
           "a body goes as sent with the text beside it; the messages get it");
    with_body.messages.clear();
    const sinfer::PromptInput lenient = prompt_input(with_body, false, kText);
    expect(lenient.messages.empty() && lenient.options.system_prompt_append == kText,
           "empty messages next to a body stay empty");
    expect(prompt_input(with_body, false).options.system_prompt_append.empty(), "without the text the option is empty");
}

// The body's messages as a body-reading renderer gets them, with the text applied (inkling_render.h).
Json applied(const Json& messages) {
    ink::PyValue value = ink::py_json_loads(messages.dump());
    ink::append_system_prompt(value, kText);
    return Json::parse(ink::py_json_dumps(value));
}

void bodies() {
    // No system message: inserted first; every other message as sent.
    Json plain = Json::array({Json{{"role", "user"}, {"content", "Hi"}}});
    Json expected = plain;
    expected.insert(expected.begin(), Json{{"role", "system"}, {"content", kText}});
    expect(applied(plain) == expected, "a system message is inserted");

    // A string system content gets "\n\n" + text, exactly as a client's `system + "\n\n" + text`.
    const Json call = {{"id", "c1"}, {"type", "function"}, {"function", Json{{"name", "f"}, {"arguments", "{}"}}}};
    Json multi = Json::array({Json{{"role", "system"}, {"content", "Be brief."}},
                              Json{{"role", "user"}, {"content", "Hi"}},
                              Json{{"role", "assistant"}, {"content", ""}, {"reasoning_content", "think"},
                                   {"tool_calls", Json::array({call})}},
                              Json{{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "ok"}},
                              Json{{"role", "system"}, {"content", "Later."}}});
    expected = multi;
    expected[0]["content"] = "Be brief.\n\n" + kText;
    expect(applied(multi) == expected,
           "the first system content gets the text; turns, tool calls and later systems not");
    Json mid = Json::array({Json{{"role", "user"}, {"content", "Hi"}}, Json{{"role", "system"}, {"content", "Mid."}}});
    expected = mid;
    expected[1]["content"] = "Mid.\n\n" + kText;
    expect(applied(mid) == expected, "a mid-conversation first system message gets it");

    // Developer, list content (last text part, or a new part), null or absent content.
    Json developer = Json::array({Json{{"role", "developer"}, {"content", "Use tools."}}});
    expect(applied(developer)[0]["content"] == "Use tools.\n\n" + kText, "a developer message gets it");
    Json parts = Json::array({Json{{"role", "system"},
                                   {"content", Json::array({Json{{"type", "text"}, {"text", "A"}},
                                                            Json{{"type", "text"}, {"text", "B"}},
                                                            Json{{"type", "image_url"}, {"image_url", "x"}}})}}});
    expected = parts;
    expected[0]["content"][1]["text"] = "B\n\n" + kText;
    expect(applied(parts) == expected, "the last text part gets the text");
    // What the renderers read as text: a string element, an "input_text" or untyped part with a string text.
    Json string_part = Json::array({Json{{"role", "system"}, {"content", Json::array({"A", Json{{"type", "image_url"},
                                                                                             {"image_url", "x"}}})}}});
    expected = string_part;
    expected[0]["content"][0] = "A\n\n" + kText;
    expect(applied(string_part) == expected, "a string part gets the text");
    for (const Json& part : {Json{{"type", "input_text"}, {"text", "A"}}, Json{{"text", "A"}},
                             Json{{"type", nullptr}, {"text", "A"}}}) {
        Json typed = Json::array({Json{{"role", "system"}, {"content", Json::array({part})}}});
        expected = typed;
        expected[0]["content"][0]["text"] = "A\n\n" + kText;
        expect(applied(typed) == expected, "a text part " + part.dump() + " gets the text");
    }
    Json no_text = Json::array({Json{{"role", "system"}, {"content", Json::array()}}});
    expected = no_text;
    expected[0]["content"].push_back(Json{{"type", "text"}, {"text", "\n\n" + kText}});
    expect(applied(no_text) == expected, "a list without text gets a text part");
    expect(applied(Json::array({Json{{"role", "system"}, {"content", nullptr}}}))[0]["content"] == "\n\n" + kText,
           "a null content counts as empty");
    expect(applied(Json::array({Json{{"role", "system"}}}))[0]["content"] == "\n\n" + kText,
           "an absent content counts as empty");

    // A content of another type is refused (a renderer would otherwise serve it without the text); messages that
    // are not a list are left for the renderer to refuse.
    for (const Json& content : {Json(3), Json(true), Json{{"text", "x"}}}) {
        bool refused = false;
        try {
            (void)applied(Json::array({Json{{"role", "system"}, {"content", content}}}));
        } catch (const ink::RequestError&) { refused = true; }
        expect(refused, "a system content of type " + std::string(content.type_name()) + " is refused");
    }
    ink::PyValue not_a_list = ink::PyValue::from_string("x");
    ink::append_system_prompt(not_a_list, kText);
    expect(not_a_list.is_string() && not_a_list.text == "x", "messages that are not a list are left alone");

    // Every other value of the message as json.loads gives it, exact: escapes, big integers, float spellings.
    const std::string sent =
        R"([{"role":"system","content":"caf\u00e9 \ud83d\ude00","n":18446744073709551616,"t":1e2,"p":0.1}])";
    ink::PyValue value = ink::py_json_loads(sent);
    ink::append_system_prompt(value, kText);
    ink::PyValue reference = ink::py_json_loads(sent);
    reference.items[0].find("content")->text += "\n\n" + kText;
    expect(ink::py_json_dumps(value) == ink::py_json_dumps(reference), "the other values are kept exactly");

    // The Inkling-2 renderer's parse applies it to its messages.
    const std::string request = R"({"messages":[{"role":"user","content":"Hi"}]})";
    const ink::ChatRequest parsed = ink::parse_chat_request(request, 0, kText);
    expect(parsed.messages.items.size() == 2 && parsed.messages.items[0].find("content")->text == kText,
           "the Inkling-2 request parse inserts the system message");
    expect(ink::parse_chat_request(request).messages.items.size() == 1, "without the text the parse is as before");
}

} // namespace

int main() {
    const auto dir =
        std::filesystem::temp_directory_path() / ("sinfer_system_prompt_append_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    loading(dir);
    helpers();
    same_as_client();
    requests();
    bodies();
    std::filesystem::remove_all(dir);
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "sinfer_system_prompt_append_test: PASS\n";
    return 0;
}
