// --system-prompt-append (system_prompt_append.h): the file's text, trimmed, is appended after a blank line to the
// first system or developer message, or becomes a system message of its own; on parsed messages and on a
// chat-completions body alike, with everything else in the request left as it was.
#include "serve/serve_options.h"
#include "serve/system_prompt_append.h"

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
using sinfer::ChatMessage;
using sinfer::ChatRole;
using sinfer::MessagePart;
using sinfer::MessagePartKind;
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

ChatMessage message(ChatRole role, std::vector<std::string> texts) {
    ChatMessage result;
    result.role = role;
    for (std::string& text : texts) {
        MessagePart part;
        part.text = std::move(text);
        result.parts.push_back(std::move(part));
    }
    return result;
}

std::string write_file(const std::filesystem::path& dir, const std::string& name, const std::string& content) {
    const auto path = dir / name;
    std::ofstream(path, std::ios::binary) << content;
    return path.string();
}

void loading(const std::filesystem::path& dir) {
    // Leading and trailing whitespace go (as a client's str.strip() of the file); inner newlines stay.
    expect(load_system_prompt_append(write_file(dir, "a.txt", "\n  " + kText + "\n\n")) == kText, "trimmed text");
    expect(load_system_prompt_append(write_file(dir, "b.txt", "Ești un model.\n")) == "Ești un model.", "UTF-8 text");
    for (const auto& [name, content] : std::vector<std::pair<std::string, std::string>>{
             {"blank.txt", " \n\t\n"}, {"empty.txt", ""}, {"latin1.txt", "Ce\xbat\xe3"},
             {"long.txt", std::string(kSystemPromptAppendMaxBytes + 1, 'x')}}) {
        bool refused = false;
        try { (void)load_system_prompt_append(write_file(dir, name, content)); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused, name + " was accepted");
    }
    bool refused = false;
    try { (void)load_system_prompt_append((dir / "missing.txt").string()); }
    catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "a missing file was accepted");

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

void parsed_messages() {
    // No system message: one is inserted first, holding the text alone.
    std::vector<ChatMessage> plain = {message(ChatRole::User, {"Hi"})};
    append_system_prompt(plain, kText);
    expect(plain.size() == 2 && plain[0].role == ChatRole::System && plain[0].parts.size() == 1 &&
               plain[0].parts[0].text == kText && plain[1].parts[0].text == "Hi",
           "a system message is inserted first");

    // The first system message gets "\n\n" + text on its last text part; a later one is left alone.
    std::vector<ChatMessage> two = {message(ChatRole::User, {"Hi"}), message(ChatRole::System, {"Be brief.", "Be kind."}),
                                    message(ChatRole::System, {"Second."})};
    append_system_prompt(two, kText);
    expect(two.size() == 3 && two[1].parts[0].text == "Be brief." && two[1].parts[1].text == "Be kind.\n\n" + kText &&
               two[2].parts[0].text == "Second.",
           "the first system message's last text part gets the text");

    // A developer message counts as a system message.
    std::vector<ChatMessage> developer = {message(ChatRole::Developer, {"Use tools."}), message(ChatRole::User, {"Hi"})};
    append_system_prompt(developer, kText);
    expect(developer.size() == 2 && developer[0].parts[0].text == "Use tools.\n\n" + kText,
           "a developer message gets the text");

    // A system message with no text part gets one.
    std::vector<ChatMessage> empty = {message(ChatRole::System, {})};
    append_system_prompt(empty, kText);
    expect(empty.size() == 1 && empty[0].parts.size() == 1 && empty[0].parts[0].kind == MessagePartKind::Text &&
               empty[0].parts[0].text == "\n\n" + kText,
           "a system message without text gets a text part");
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
    Json multi = {{"messages", Json::array({
                       Json{{"role", "system"}, {"content", "Be brief."}}, Json{{"role", "user"}, {"content", "Hi"}},
                       Json{{"role", "assistant"}, {"content", ""}, {"reasoning_content", "think"},
                            {"tool_calls", Json::array({Json{{"id", "c1"}, {"type", "function"},
                                                             {"function", Json{{"name", "f"}, {"arguments", "{}"}}}}})}},
                       Json{{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "ok"}},
                       Json{{"role", "system"}, {"content", "Later."}}})}};
    expected = multi;
    expected["messages"][0]["content"] = "Be brief.\n\n" + kText;
    expect(applied(multi) == expected, "the first system content gets the text; turns, tool calls and later systems not");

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

    // A prompt input with a body: both the body and the parsed messages get it; empty messages next to a body
    // (the native renderer's lenient parse) stay empty.
    sinfer::PromptInput input;
    input.messages = {message(ChatRole::User, {"Hi"})};
    input.options.raw_chat_request = std::make_shared<const std::string>(plain.dump());
    apply_system_prompt_append(input, kText);
    expect(Json::parse(*input.options.raw_chat_request)["messages"][0]["content"] == kText &&
               input.messages.size() == 2 && input.messages[0].parts[0].text == kText,
           "a prompt input gets it in its body and its messages");
    sinfer::PromptInput lenient;
    lenient.options.raw_chat_request = std::make_shared<const std::string>(plain.dump());
    apply_system_prompt_append(lenient, kText);
    expect(lenient.messages.empty(), "empty messages next to a body stay empty");
    sinfer::PromptInput parsed;
    parsed.messages = {message(ChatRole::User, {"Hi"})};
    apply_system_prompt_append(parsed, kText);
    expect(parsed.messages.size() == 2 && !parsed.options.raw_chat_request, "a prompt input without a body");
}

} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("sinfer_system_prompt_append_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    loading(dir);
    parsed_messages();
    bodies();
    std::filesystem::remove_all(dir);
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "sinfer_system_prompt_append_test: PASS\n";
    return 0;
}
