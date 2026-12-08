#pragma once

// --system-prompt-append PATH: an operator text added to the system prompt of every chat request the server
// renders. A request with a system or developer message gets "\n\n" + the text appended to the first such
// message's content; a request with neither gets a system message holding the text, first. The text is the file's
// with leading and trailing ASCII whitespace removed. It is applied to the prompt input every chat route builds
// (chat completions and their token / tokenize routes, Responses, Anthropic Messages and their token counts), before
// the renderer: to the parsed messages, and to the chat-completions body a native renderer reads. A request whose
// prompt is token ids or raw text (/v1/completions) is not changed, nor are the decision routes' own prompts.

#include "api/types.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::serve {

inline constexpr std::size_t kSystemPromptAppendMaxBytes = 64 * 1024;

/// The text of --system-prompt-append: the file at `path`, leading and trailing ASCII whitespace removed. Throws
/// std::invalid_argument when the file cannot be read, is blank, is not UTF-8 or is longer than
/// kSystemPromptAppendMaxBytes.
[[nodiscard]] std::string load_system_prompt_append(const std::string& path);

/// `text` added to parsed messages: appended ("\n\n" + text) to the first system or developer message's last text
/// part (a new text part when it has none), or a system message holding `text` inserted first.
void append_system_prompt(std::vector<ChatMessage>& messages, std::string_view text);

/// `text` added to a chat-completions body (JSON) the same way: the first system or developer entry of `messages`
/// gets "\n\n" + text appended to its content (a string; for a list of parts, the last text part, or a new text part
/// when it has none; a null or absent content counts as empty), or a system message holding `text` is inserted
/// first. A body without a `messages` list, or whose first system / developer content is of another type, is
/// returned unchanged, for the renderer to refuse as before. The body is otherwise the same JSON (key order kept).
[[nodiscard]] std::string append_system_prompt_to_body(const std::string& body, std::string_view text);

/// Both of the above on a prompt input: its body (when it has one) and its messages (unless they are empty next to
/// a body, which the renderer reads instead).
void apply_system_prompt_append(PromptInput& input, std::string_view text);

} // namespace sinfer::serve
