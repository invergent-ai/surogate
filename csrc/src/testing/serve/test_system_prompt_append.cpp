// --system-prompt-append (system_prompt_append.h): the file's text, trimmed, is appended after a blank line to the
// first system or developer message, or becomes a system message of its own; on a request's messages and on a
// chat-completions body alike, with everything else in the request left as it was. The prompt input built from the
// changed request equals the one built from a request the client changed itself.
#include "serve/serve_options.h"
#include "serve/system_prompt_append.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace sinfer::serve;
using sinfer::ChatRole;
using Json = nlohmann::ordered_json;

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

// A prompt input as text: role, then every part (kind and text), one message per line.
std::string flat(const sinfer::PromptInput& input) {
    std::string out;
    for (const auto& message : input.messages) {
        out += std::to_string(static_cast<int>(message.role)) + ":";
        for (const auto& part : message.parts) {
            out += "[" + std::to_string(static_cast<int>(part.kind)) + "]" + part.text + "|";
        }
        out += message.reasoning_content + "\n";
    }
    return out;
}

sinfer::PromptInput prompt_input(const GenerationRequest& request, bool concatenate) {
    ResolvedPromptSemantics semantics;
    semantics.concatenate_text_parts = concatenate;
    return to_prompt_input(request, semantics, MediaAcquirer{});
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
             {"bom.txt", "\xEF\xBB\xBFHello"}, {"long.txt", std::string(kSystemPromptAppendMaxBytes + 1, 'x')},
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

void messages() {
    // No system message: one is inserted first, holding the text alone.
    std::vector<ChatTurn> plain = {turn(ChatRole::User, {"Hi"})};
    expect(append_system_prompt(plain, kText), "an insertion is reported");
    expect(plain.size() == 2 && plain[0].role == ChatRole::System && plain[0].content.size() == 1 &&
               plain[0].content[0].text == kText && plain[1].content[0].text == "Hi",
           "a system message is inserted first");

    // The first system message gets "\n\n" + text on its last text part; a later one is left alone.
    std::vector<ChatTurn> two = {turn(ChatRole::User, {"Hi"}), turn(ChatRole::System, {"Be brief.", "Be kind."}),
                                 turn(ChatRole::System, {"Second."})};
    expect(!append_system_prompt(two, kText), "an append is not an insertion");
    expect(two.size() == 3 && two[1].content[0].text == "Be brief." &&
               two[1].content[1].text == "Be kind.\n\n" + kText && two[2].content[0].text == "Second.",
           "the first system message's last text part gets the text");

    // A developer message counts as a system message.
    std::vector<ChatTurn> developer = {turn(ChatRole::Developer, {"Use tools."}), turn(ChatRole::User, {"Hi"})};
    (void)append_system_prompt(developer, kText);
    expect(developer.size() == 2 && developer[0].content[0].text == "Use tools.\n\n" + kText,
           "a developer message gets the text");

    // A system message with no text part gets one.
    std::vector<ChatTurn> empty = {turn(ChatRole::System, {})};
    (void)append_system_prompt(empty, kText);
    expect(empty.size() == 1 && empty[0].content.size() == 1 && empty[0].content[0].kind == ContentKind::Text &&
               empty[0].content[0].text == "\n\n" + kText,
           "a system message without text gets a text part");
}

void same_as_client() {
    // The prompt input of the changed request equals the one of a request the client changed itself, under both
    // text-part joining rules; the case that matters is an empty last text part (the joining adds a newline before
    // the client's non-empty part, which an append to the already joined parts would miss).
    const auto client = [](GenerationRequest request) {
        for (ChatTurn& message : request.messages) {
            if (message.role != ChatRole::System && message.role != ChatRole::Developer) { continue; }
            for (auto part = message.content.rbegin(); part != message.content.rend(); ++part) {
                if (part->kind == ContentKind::Text) {
                    part->text += "\n\n" + kText;
                    return request;
                }
            }
        }
        request.messages.insert(request.messages.begin(), turn(ChatRole::System, {kText}));
        return request;
    };
    std::vector<std::vector<ChatTurn>> cases = {
        {turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"A"}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"A", ""}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"A", "B"}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::System, {"", ""}), turn(ChatRole::User, {"Hi"})},
        {turn(ChatRole::Developer, {"A", ""}), turn(ChatRole::User, {"Hi"}), turn(ChatRole::System, {"Later"})},
    };
    ChatTurn assistant = turn(ChatRole::Assistant, {""});
    assistant.reasoning_content = "think";
    assistant.tool_calls.push_back(ToolCall{"c1", "f", "{}"});
    ChatTurn tool = turn(ChatRole::Tool, {"ok"});
    tool.tool_call_id = "c1";
    cases.push_back({turn(ChatRole::User, {"Hi"}), assistant, tool, turn(ChatRole::User, {"And?"})});
    for (std::size_t i = 0; i < cases.size(); ++i) {
        for (const bool concatenate : {false, true}) {
            GenerationRequest request;
            request.messages = cases[i];
            expect(flat(prompt_input(with_system_prompt_append(request, kText), concatenate)) ==
                       flat(prompt_input(client(request), concatenate)),
                   "case " + std::to_string(i) + (concatenate ? " (concatenated parts)" : " (joined parts)") +
                       ": the prompt input differs from the client's");
        }
    }
}

void requests() {
    // Restored-reasoning indices (--thinking-retention) follow their messages when a system message is inserted.
    GenerationRequest request;
    request.messages = {turn(ChatRole::User, {"Hi"}), turn(ChatRole::Assistant, {"Hello"}),
                        turn(ChatRole::User, {"?"})};
    request.thinking_retention.restored.push_back({.message = 1, .had_reasoning_field = false, .completed_turn = true});
    const GenerationRequest inserted = with_system_prompt_append(request, kText);
    expect(inserted.messages.size() == 4 && inserted.thinking_retention.restored.at(0).message == 2 &&
               inserted.messages.at(2).role == ChatRole::Assistant,
           "a restored index moves with its message");
    expect(request.messages.size() == 3 && request.thinking_retention.restored.at(0).message == 1,
           "the request itself is left as it was");
    request.messages.insert(request.messages.begin(), turn(ChatRole::System, {"S"}));
    request.thinking_retention.restored[0].message = 2;
    expect(with_system_prompt_append(request, kText).thinking_retention.restored.at(0).message == 2,
           "an append moves no index");

    // A body and messages: both get it. Empty messages next to a body (the renderer reads the body) stay empty.
    const Json body = {{"model", "m"}, {"messages", Json::array({Json{{"role", "user"}, {"content", "Hi"}}})}};
    GenerationRequest with_body;
    with_body.messages = {turn(ChatRole::User, {"Hi"})};
    with_body.raw_chat_body = std::make_shared<const std::string>(body.dump());
    const GenerationRequest both = with_system_prompt_append(with_body, kText);
    expect(Json::parse(*both.raw_chat_body)["messages"][0]["content"] == kText && both.messages.size() == 2 &&
               both.messages[0].content[0].text == kText && *with_body.raw_chat_body == body.dump(),
           "a request gets it in its body and its messages");
    with_body.messages.clear();
    const GenerationRequest lenient = with_system_prompt_append(with_body, kText);
    expect(lenient.messages.empty() && Json::parse(*lenient.raw_chat_body)["messages"].size() == 2,
           "empty messages next to a body stay empty");
}

void bodies() {
    const auto applied = [](const Json& body) { return Json::parse(append_system_prompt_to_body(body.dump(), kText)); };
    const Json tools = Json::array({Json{{"type", "function"},
                                         {"function", Json{{"name", "f"}, {"parameters", Json{{"type", "object"}}}}}}});

    // No system message: inserted first; every other field, and the key order, as sent.
    Json plain = {{"model", "m"}, {"messages", Json::array({Json{{"role", "user"}, {"content", "Hi"}}})},
                  {"tools", tools}, {"temperature", 0.7}, {"chat_template_kwargs", Json{{"preserve_thinking", true}}}};
    Json expected = plain;
    expected["messages"].insert(expected["messages"].begin(), Json{{"role", "system"}, {"content", kText}});
    expect(applied(plain) == expected, "a system message is inserted into the body");
    expect(applied(plain).dump() == expected.dump(), "the body keeps its key order");

    // A string system content gets "\n\n" + text, exactly as a client's `system + "\n\n" + text`.
    const Json call = {{"id", "c1"}, {"type", "function"}, {"function", Json{{"name", "f"}, {"arguments", "{}"}}}};
    Json multi = {{"messages", Json::array({
                       Json{{"role", "system"}, {"content", "Be brief."}}, Json{{"role", "user"}, {"content", "Hi"}},
                       Json{{"role", "assistant"}, {"content", ""}, {"reasoning_content", "think"},
                            {"tool_calls", Json::array({call})}},
                       Json{{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "ok"}},
                       Json{{"role", "system"}, {"content", "Later."}}})}};
    expected = multi;
    expected["messages"][0]["content"] = "Be brief.\n\n" + kText;
    expect(applied(multi) == expected,
           "the first system content gets the text; turns, tool calls and later systems not");

    // Developer, list content (last text part, or a new part), null content.
    Json developer = {{"messages", Json::array({Json{{"role", "developer"}, {"content", "Use tools."}}})}};
    expect(applied(developer)["messages"][0]["content"] == "Use tools.\n\n" + kText, "a developer message gets it");
    Json parts = {{"messages", Json::array({Json{{"role", "system"},
                                                 {"content", Json::array({Json{{"type", "text"}, {"text", "A"}},
                                                                          Json{{"type", "text"}, {"text", "B"}}})}}})}};
    expected = parts;
    expected["messages"][0]["content"][1]["text"] = "B\n\n" + kText;
    expect(applied(parts) == expected, "the last text part gets the text");
    Json no_text = {{"messages", Json::array({Json{{"role", "system"}, {"content", Json::array()}}})}};
    expected = no_text;
    expected["messages"][0]["content"].push_back(Json{{"type", "text"}, {"text", "\n\n" + kText}});
    expect(applied(no_text) == expected, "a list without text gets a text part");
    Json null_content = {{"messages", Json::array({Json{{"role", "system"}, {"content", nullptr}}})}};
    expect(applied(null_content)["messages"][0]["content"] == "\n\n" + kText, "a null content counts as empty");

    // Left for the renderer to refuse: no messages list, a system content of another type.
    for (const Json& body : {Json{{"prompt", "x"}}, Json{{"messages", "x"}},
                             Json{{"messages", Json::array({Json{{"role", "system"}, {"content", 3}}})}}}) {
        expect(append_system_prompt_to_body(body.dump(), kText) == body.dump(), "an unusable body is returned as is");
    }

    // Values as sent: escapes, number forms, nested objects; only the system content changes.
    const std::string sent =
        R"({"messages":[{"role":"user","content":"caf\u00e9 \ud83d\ude00"}],"temperature":1e2,)"
        R"("top_p":0.10000000000000001,"seed":-9223372036854775808,"n":18446744073709551615,)"
        R"("logit_bias":{"12":-1.5},"stop":null})";
    Json value = Json::parse(sent);
    value["messages"].insert(value["messages"].begin(), Json{{"role", "system"}, {"content", kText}});
    expect(Json::parse(append_system_prompt_to_body(sent, kText)) == value, "the body's other values are kept");
}

} // namespace

int main() {
    const auto dir =
        std::filesystem::temp_directory_path() / ("sinfer_system_prompt_append_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    loading(dir);
    messages();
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
