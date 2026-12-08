#include "serve/system_prompt_append.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace sinfer::serve {
namespace {

constexpr std::string_view kWhitespace = " \t\n\r\v\f";

[[nodiscard]] std::string separated(std::string_view text) { return "\n\n" + std::string(text); }

[[nodiscard]] bool is_system_role(const ChatRole role) {
    return role == ChatRole::System || role == ChatRole::Developer;
}

} // namespace

std::string load_system_prompt_append(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::invalid_argument("--system-prompt-append: cannot read " + path); }
    std::ostringstream content;
    content << file.rdbuf();
    if (file.bad()) { throw std::invalid_argument("--system-prompt-append: cannot read " + path); }
    const std::string raw = content.str();
    const std::size_t first = raw.find_first_not_of(kWhitespace);
    if (first == std::string::npos) { throw std::invalid_argument("--system-prompt-append: " + path + " is blank"); }
    const std::size_t last = raw.find_last_not_of(kWhitespace);
    std::string text = raw.substr(first, last - first + 1);
    if (text.size() > kSystemPromptAppendMaxBytes) {
        throw std::invalid_argument("--system-prompt-append: " + path + " is longer than " +
                                    std::to_string(kSystemPromptAppendMaxBytes) + " bytes");
    }
    try {
        (void)nlohmann::json(text).dump(); // the strict handler throws on ill-formed UTF-8
    } catch (const nlohmann::json::type_error&) {
        throw std::invalid_argument("--system-prompt-append: " + path + " is not UTF-8");
    }
    return text;
}

void append_system_prompt(std::vector<ChatMessage>& messages, std::string_view text) {
    for (ChatMessage& message : messages) {
        if (!is_system_role(message.role)) { continue; }
        for (auto part = message.parts.rbegin(); part != message.parts.rend(); ++part) {
            if (part->kind == MessagePartKind::Text) {
                part->text += separated(text);
                return;
            }
        }
        MessagePart part;
        part.text = separated(text);
        message.parts.push_back(std::move(part));
        return;
    }
    ChatMessage system;
    system.role = ChatRole::System;
    MessagePart part;
    part.text = std::string(text);
    system.parts.push_back(std::move(part));
    messages.insert(messages.begin(), std::move(system));
}

std::string append_system_prompt_to_body(const std::string& body, std::string_view text) {
    nlohmann::ordered_json json = nlohmann::ordered_json::parse(body);
    if (!json.is_object()) { return body; }
    const auto messages = json.find("messages");
    if (messages == json.end() || !messages->is_array()) { return body; }
    for (auto& message : *messages) {
        if (!message.is_object()) { continue; }
        const auto role = message.find("role");
        if (role == message.end() || !role->is_string()) { continue; }
        const std::string& name = role->get_ref<const std::string&>();
        if (name != "system" && name != "developer") { continue; }
        auto content = message.find("content");
        if (content == message.end() || content->is_null()) {
            message["content"] = separated(text);
        } else if (content->is_string()) {
            content->get_ref<std::string&>() += separated(text);
        } else if (content->is_array()) {
            bool appended = false;
            for (auto part = content->rbegin(); part != content->rend(); ++part) {
                if (!part->is_object()) { continue; }
                const auto type = part->find("type");
                const auto part_text = part->find("text");
                if (type != part->end() && type->is_string() && type->get_ref<const std::string&>() == "text" &&
                    part_text != part->end() && part_text->is_string()) {
                    part_text->get_ref<std::string&>() += separated(text);
                    appended = true;
                    break;
                }
            }
            if (!appended) { content->push_back({{"type", "text"}, {"text", separated(text)}}); }
        } else {
            return body;
        }
        return json.dump();
    }
    messages->insert(messages->begin(), nlohmann::ordered_json{{"role", "system"}, {"content", std::string(text)}});
    return json.dump();
}

void apply_system_prompt_append(PromptInput& input, std::string_view text) {
    if (input.options.raw_chat_request) {
        input.options.raw_chat_request =
            std::make_shared<const std::string>(append_system_prompt_to_body(*input.options.raw_chat_request, text));
        if (input.messages.empty()) { return; }
    }
    append_system_prompt(input.messages, text);
}

} // namespace sinfer::serve
