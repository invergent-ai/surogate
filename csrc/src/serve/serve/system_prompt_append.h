#pragma once

// --system-prompt-append PATH: an operator text added to the system prompt of every chat request the server
// renders. A request with a system or developer message gets "\n\n" + the text appended to the first such
// message's content; a request with neither gets a system message holding the text, first. The text is the file's
// with leading and trailing ASCII whitespace removed. The prompt is rendered from a copy of the request carrying the
// change (chat completions and their token / tokenize routes, Responses, Anthropic Messages and their token counts),
// so it goes through the same parsing and joining as a request a client changed itself: its parsed messages, and the
// chat-completions body a native renderer reads. A request whose prompt is token ids or raw text (/v1/completions)
// is not changed, nor are the decision routes' own prompts.

#include "serve/request.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::serve {

inline constexpr std::size_t kSystemPromptAppendMaxBytes = 64 * 1024;

/// The text of --system-prompt-append: the file at `path` (a regular file of at most kSystemPromptAppendMaxBytes,
/// UTF-8 without a byte order mark), leading and trailing ASCII whitespace removed. Throws std::invalid_argument
/// otherwise, or when the text is blank.
[[nodiscard]] std::string load_system_prompt_append(const std::string& path);

/// `text` added to a request's messages: appended ("\n\n" + text) to the first system or developer message's last
/// text part (a new text part when it has none), or a system message holding `text` inserted first. Returns whether
/// a message was inserted (every later message's index moves up by one).
bool append_system_prompt(std::vector<ChatTurn>& messages, std::string_view text);

/// `text` added to a chat-completions body (JSON) the same way: the first system or developer entry of `messages`
/// gets "\n\n" + text appended to its content (a string; for a list of parts, the last text part, or a new text part
/// when it has none; a null or absent content counts as empty), or a system message holding `text` is inserted
/// first. A body without a `messages` list, or whose first system / developer content is of another type, is
/// returned unchanged, for the renderer to refuse as before. The body is otherwise the same JSON values, in the same
/// key order (an integer outside the 64-bit range comes back as a float).
[[nodiscard]] std::string append_system_prompt_to_body(const std::string& body, std::string_view text);

/// A copy of `request` to render the prompt from: `text` added to its messages and to its chat-completions body (when
/// it has one). Messages left empty next to a body (the renderer reads the body) stay empty. When a system message is
/// inserted, the restored-reasoning indices (--thinking-retention) move with the messages they point to.
[[nodiscard]] GenerationRequest with_system_prompt_append(const GenerationRequest& request, std::string_view text);

} // namespace sinfer::serve
