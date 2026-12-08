#pragma once

// --system-prompt-append PATH: an operator text added to the system prompt of every chat request the server
// renders. A request with a system or developer message gets "\n\n" + the text appended to the first such
// message's content; a request with neither gets a system message holding the text, first. The text is the file's
// with leading and trailing ASCII whitespace removed. to_prompt_input (translate.h) applies it while it builds the
// prompt input (chat completions and their token / tokenize routes, Responses, Anthropic Messages and their token
// counts): the turn that takes the text is translated from a changed copy, so its parts are joined as a client's own
// change would be, and the chat-completions body a native renderer reads gets the same change. The request itself is
// not changed. A request whose prompt is token ids or raw text (/v1/completions) is not changed, nor are the
// decision routes' own prompts.

#include "serve/request.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::serve {

inline constexpr std::size_t kSystemPromptAppendMaxBytes = 64 * 1024;

/// The text of --system-prompt-append: the file at `path` (a regular file of at most kSystemPromptAppendMaxBytes,
/// UTF-8 without a byte order mark), leading and trailing ASCII whitespace removed. Throws std::invalid_argument
/// otherwise, or when the text is blank.
[[nodiscard]] std::string load_system_prompt_append(const std::string& path);

/// The first system or developer turn of `messages`: the one that takes the text.
[[nodiscard]] std::optional<std::size_t> first_system_turn(const std::vector<ChatTurn>& messages);

/// Whether the text goes into the request's messages: not when they are left empty next to a chat-completions body
/// (the renderer reads the body, which gets the text instead).
[[nodiscard]] bool system_prompt_append_changes_messages(const GenerationRequest& request);

/// Whether the text comes as a system turn inserted first (every later turn's index moves up by one).
[[nodiscard]] bool system_prompt_append_inserts(const GenerationRequest& request);

/// A copy of `turn` with "\n\n" + `text` appended to its last text part (a new text part when it has none).
[[nodiscard]] ChatTurn with_system_prompt_appended(const ChatTurn& turn, std::string_view text);

/// A system turn holding `text` alone.
[[nodiscard]] ChatTurn system_prompt_turn(std::string_view text);

/// `text` added to a chat-completions body (JSON) the same way: the first system or developer entry of `messages`
/// gets "\n\n" + text appended to its content (a string; for a list of parts, the last text part, or a new text part
/// when it has none; a null or absent content counts as empty), or a system message holding `text` is inserted
/// first. A body without a `messages` list, or whose first system / developer content is of another type, is
/// returned unchanged, for the renderer to refuse as before. The body is otherwise the same JSON values, in the same
/// key order (an integer outside the 64-bit range comes back as a float).
[[nodiscard]] std::string append_system_prompt_to_body(const std::string& body, std::string_view text);

} // namespace sinfer::serve
