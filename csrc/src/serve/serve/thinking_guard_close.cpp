#include "serve/thinking_guard_close.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace sinfer::serve {

void check_thinking_guard_transition(std::string_view transition, std::span<const std::string_view> markers) {
    const bool blank = std::all_of(transition.begin(), transition.end(),
                                   [](unsigned char c) { return std::isspace(c) != 0; });
    if (blank) { throw std::invalid_argument("--thinking-guard-transition must not be empty or blank"); }
    if (transition.size() > kThinkingGuardTransitionMaxBytes) {
        throw std::invalid_argument("--thinking-guard-transition must be at most " +
                                    std::to_string(kThinkingGuardTransitionMaxBytes) + " bytes");
    }
    try {
        (void)nlohmann::json(std::string(transition)).dump(); // the strict handler throws on ill-formed UTF-8
    } catch (const nlohmann::json::type_error&) {
        throw std::invalid_argument("--thinking-guard-transition must be UTF-8");
    }
    for (const std::string_view marker : markers) {
        if (!marker.empty() && transition.find(marker) != std::string_view::npos) {
            throw std::invalid_argument("--thinking-guard-transition must not contain the special token " +
                                        std::string(marker) + ": a reasoning sent back would be read with it");
        }
    }
}

ThinkingGuardClose thinking_guard_close(const std::optional<std::string>& transition, std::string_view close_text,
                                        TokenId close, std::optional<TokenId> header,
                                        const std::function<std::vector<TokenId>(std::string_view)>& encode) {
    const std::string_view text = transition ? std::string_view(*transition) : kThinkingGuardDefaultTransition;
    ThinkingGuardClose result;
    result.note   = "\n\n" + std::string(text) + "\n";
    result.tokens = encode(result.note);
    result.tokens.push_back(close);
    result.reasoning_tokens = result.tokens.size();
    if (close_text == "</think>") {
        const std::vector<TokenId> separator = encode("\n\n");
        result.tokens.insert(result.tokens.end(), separator.begin(), separator.end());
    } else if (header) {
        result.tokens.push_back(*header);
    }
    return result;
}

} // namespace sinfer::serve
