#pragma once

// What the thinking guard (--thinking-loop-guard, --thinking-answer-reserve) writes when it ends a
// thought: a transition sentence, the model's close token and what the model writes between its own
// close and an answer. GenerationService answers after it on the same response. Model-free: the
// tokens come from the caller's encoder.

#include "api/types.h"

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::serve {

/// Qwen3's thinking-budget sentence (Qwen3 Technical Report, 2025, "thinking budget"): the transition
/// unless the server names its own (--thinking-guard-transition).
inline constexpr std::string_view kThinkingGuardDefaultTransition =
    "Considering the limited time by the user, I have to give the solution based on the thinking directly now.";

/// The longest transition the server takes, in bytes.
inline constexpr std::size_t kThinkingGuardTransitionMaxBytes = 1000;

/// Special-token spellings of the chat formats served here, refused in a transition before any model is
/// loaded: anything with <| or |> (Qwen's <|im_end|>, <|fim_*|>, <|vision_*|>, Inkling-2's <|end_message|>),
/// the think and tool markers, and the speech tags. The loaded model's named special tokens are refused at startup.
inline constexpr std::array<std::string_view, 10> kThinkingGuardKnownMarkers = {
    "<|", "|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<tts_", "</tts_"};

/// What closes a thought the guard ended.
struct ThinkingGuardClose {
    /// The end of the thought as the stream shows it: a blank line, the transition, a newline.
    std::string note;
    /// The note's tokens, the close token, then what the model writes before an answer.
    std::vector<TokenId> tokens;
    /// How many of `tokens` the reply counts as reasoning: the note's and the close token.
    std::size_t reasoning_tokens = 0;
};

/// The close for the server's transition (unset: Qwen3's sentence) and the model's close marker
/// `close_text`, whose token is `close`. After `</think>` comes the blank line Qwen answers start
/// after; after another close, `header` when the model opens every answer with one (Inkling-2's
/// <|message_model|> after <|end_message|>), else nothing.
[[nodiscard]] ThinkingGuardClose thinking_guard_close(
    const std::optional<std::string>& transition, std::string_view close_text, TokenId close,
    std::optional<TokenId> header, const std::function<std::vector<TokenId>(std::string_view)>& encode);

/// Refuses a transition that is blank, longer than kThinkingGuardTransitionMaxBytes, not UTF-8, or that
/// holds one of `markers`. The note is reasoning: a client that sends the reasoning back has it rendered
/// with the chat template, which reads a special token's spelling as that token (a </think> would close
/// the thought there, an <|im_end|> end the turn).
void check_thinking_guard_transition(std::string_view transition, std::span<const std::string_view> markers);

} // namespace sinfer::serve
