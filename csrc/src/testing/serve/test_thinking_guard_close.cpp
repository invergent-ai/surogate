// What the thinking guard writes when it ends a thought (thinking_guard_close.h): the transition once, as a line
// of its own after a blank line, then the model's close token, then what the model writes before an answer. The
// encoder here is a stand-in (one token per byte), so the checks are on the structure, not on a vocabulary.
#include "serve/thinking_guard_close.h"

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sinfer::serve;
using sinfer::TokenId;

namespace {

int failures = 0;
void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

constexpr TokenId kByteBase = 1000;
std::vector<TokenId> encode(std::string_view text) {
    std::vector<TokenId> ids;
    for (const unsigned char c : text) { ids.push_back(kByteBase + c); }
    return ids;
}
std::string decode(const std::vector<TokenId>& ids, std::size_t begin, std::size_t end) {
    std::string text;
    for (std::size_t i = begin; i < end; ++i) { text.push_back(static_cast<char>(ids[i] - kByteBase)); }
    return text;
}
std::size_t occurrences(const std::string& text, std::string_view what) {
    std::size_t count = 0;
    for (std::size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) { ++count; }
    return count;
}
bool refused(std::string_view transition, std::span<const std::string_view> markers = kThinkingGuardKnownMarkers) {
    try {
        check_thinking_guard_transition(transition, markers);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

/// The close as the server builds it, checked against the structure it must have: the note (a blank line, the
/// transition once, a newline), the close token once right after it, then `after`.
void check_close(const std::optional<std::string>& transition, std::string_view close_text, TokenId close,
                 std::optional<TokenId> header, const std::vector<TokenId>& after, const std::string& name) {
    const ThinkingGuardClose built = thinking_guard_close(transition, close_text, close, header, encode);
    const std::string text = transition ? *transition : std::string(kThinkingGuardDefaultTransition);
    const std::string note = "\n\n" + text + "\n";
    expect(built.note == note, name + ": the note is a blank line, the transition and a newline");
    expect(built.reasoning_tokens == note.size() + 1, name + ": the reasoning is the note's tokens and the close");
    expect(built.tokens.size() == note.size() + 1 + after.size(), name + ": note, close and what follows, nothing else");
    expect(decode(built.tokens, 0, note.size()) == note, name + ": the note's tokens are the encoder's");
    expect(occurrences(decode(built.tokens, 0, built.tokens.size()), text) == 1, name + ": the transition appears once");
    expect(std::count(built.tokens.begin(), built.tokens.end(), close) == 1 && built.tokens[note.size()] == close,
           name + ": the close token comes once, right after the note");
    expect(std::equal(after.begin(), after.end(), built.tokens.begin() + static_cast<std::ptrdiff_t>(note.size() + 1)),
           name + ": what the model writes after its close follows the close");
}

} // namespace

int main() {
    // Unset: Qwen3's sentence, exactly the note the guard always wrote, then </think> and the blank line.
    check_close(std::nullopt, "</think>", 7, std::nullopt, encode("\n\n"), "Qwen3's sentence before </think>");
    expect(thinking_guard_close(std::nullopt, "</think>", 7, std::nullopt, encode).note ==
               "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
               "directly now.\n",
           "the default note is the one the guard has always written");

    // A server's own transition takes its place, with the same structure.
    check_close(std::string("I have thought enough about this; I will take the next concrete step now."), "</think>", 7,
                std::nullopt, encode("\n\n"), "an act transition before </think>");
    // Inkling-2: <|end_message|>, then the header every answer opens with; no blank line.
    check_close(std::string("I will act on this now."), "<|end_message|>", 9, TokenId{42}, {42},
                "a transition before Inkling-2's close and header");
    // Another close with no header: nothing after it.
    check_close(std::nullopt, "<channel|>", 5, std::nullopt, {}, "a close with nothing after it");

    // Refused: nothing to say, too long, not UTF-8, or a special token that a reasoning sent back would be read as.
    expect(refused("") && refused("  \n\t"), "an empty or blank transition was accepted");
    expect(!refused(std::string(kThinkingGuardTransitionMaxBytes, 'a')) &&
               refused(std::string(kThinkingGuardTransitionMaxBytes + 1, 'a')),
           "the transition's length limit is not where it is documented");
    expect(refused("Done thinking.\xff") && !refused("Am terminat de g\xc3\xa2ndit."), "UTF-8 is not what is checked");
    for (const std::string_view marker : kThinkingGuardKnownMarkers) {
        expect(refused("Done thinking. " + std::string(marker)), "a transition holding " + std::string(marker) + " was accepted");
    }
    const std::array<std::string_view, 1> model_special = {"<|vision_start|>"};
    expect(refused("Look at <|vision_start|> next.", model_special) && !refused("Look at the picture next.", model_special),
           "the loaded model's own special tokens are not what is checked at startup");
    expect(!refused("I have thought enough about this; I will take the next concrete step now."),
           "the documented example was refused");

    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "thinking guard close: all checks passed\n";
    return 0;
}
