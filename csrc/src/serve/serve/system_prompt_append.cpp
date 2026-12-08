#include "serve/system_prompt_append.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace sinfer::serve {
namespace {

constexpr std::string_view kWhitespace = " \t\n\r\v\f";
constexpr std::string_view kByteOrderMark = "\xEF\xBB\xBF";

[[nodiscard]] std::string separated(std::string_view text) { return "\n\n" + std::string(text); }

[[nodiscard]] bool is_system_role(const ChatRole role) {
    return role == ChatRole::System || role == ChatRole::Developer;
}

} // namespace

std::string load_system_prompt_append(const std::string& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        throw std::invalid_argument("--system-prompt-append: " + path + " is not a readable file");
    }
    const auto size = std::filesystem::file_size(path, error);
    if (error) { throw std::invalid_argument("--system-prompt-append: cannot read " + path); }
    if (size > kSystemPromptAppendMaxBytes) {
        throw std::invalid_argument("--system-prompt-append: " + path + " is larger than " +
                                    std::to_string(kSystemPromptAppendMaxBytes) + " bytes");
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::invalid_argument("--system-prompt-append: cannot read " + path); }
    std::ostringstream content;
    content << file.rdbuf();
    if (file.bad()) { throw std::invalid_argument("--system-prompt-append: cannot read " + path); }
    const std::string raw = content.str();
    if (raw.size() != size) { throw std::invalid_argument("--system-prompt-append: cannot read all of " + path); }
    const std::size_t first = raw.find_first_not_of(kWhitespace);
    if (first == std::string::npos) { throw std::invalid_argument("--system-prompt-append: " + path + " is blank"); }
    const std::size_t last = raw.find_last_not_of(kWhitespace);
    std::string text = raw.substr(first, last - first + 1);
    if (raw.starts_with(kByteOrderMark) || text.starts_with(kByteOrderMark)) {
        throw std::invalid_argument("--system-prompt-append: " + path + " starts with a byte order mark");
    }
    try {
        (void)nlohmann::json(text).dump(); // the strict handler throws on ill-formed UTF-8
    } catch (const nlohmann::json::type_error&) {
        throw std::invalid_argument("--system-prompt-append: " + path + " is not UTF-8");
    }
    return text;
}

std::optional<std::size_t> first_system_turn(const std::vector<ChatTurn>& messages) {
    for (std::size_t index = 0; index < messages.size(); ++index) {
        if (is_system_role(messages[index].role)) { return index; }
    }
    return std::nullopt;
}

bool system_prompt_append_changes_messages(const GenerationRequest& request) {
    return !(request.raw_chat_body && request.messages.empty());
}

bool system_prompt_append_inserts(const GenerationRequest& request) {
    return system_prompt_append_changes_messages(request) && !first_system_turn(request.messages);
}

ChatTurn with_system_prompt_appended(const ChatTurn& turn, std::string_view text) {
    ChatTurn changed = turn;
    for (auto part = changed.content.rbegin(); part != changed.content.rend(); ++part) {
        if (part->kind == ContentKind::Text) {
            part->text += separated(text);
            return changed;
        }
    }
    changed.content.push_back(ContentPart{ContentKind::Text, separated(text), "text"});
    return changed;
}

ChatTurn system_prompt_turn(std::string_view text) {
    ChatTurn system;
    system.role = ChatRole::System;
    system.content.push_back(ContentPart{ContentKind::Text, std::string(text), "text"});
    return system;
}

std::size_t restored_turn_shift(const GenerationRequest& request, std::string_view text) {
    return !text.empty() && system_prompt_append_inserts(request) ? 1 : 0;
}

} // namespace sinfer::serve
