// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OneFigma contributors

#include "runtime/contract/thought_budget.h"

#include <array>
#include <cassert>
#include <vector>

using namespace sinfer;

namespace {
constexpr TokenId open = 31, close = 32, word = 8;
constexpr std::size_t words = 2;

bool permits(std::span<const std::int32_t> mask, TokenId id) {
    return (static_cast<std::uint32_t>(mask[id / 32]) & (std::uint32_t{1} << (id % 32))) != 0;
}

void check_drafts(std::size_t depth) {
    // Probe a complete speculative burst. Once the first draft word is consumed,
    // its successor must close. The live state can still choose the early close.
    ThoughtBudgetState state(nullptr, open, close, 2, true);
    std::vector<TokenId> draft(depth, word);
    std::vector<std::int32_t> rows((depth + 1) * words);
    state.fill_draft_masks(draft, rows);
    assert(permits(std::span(rows).first(words), word));
    for (std::size_t i = 1; i <= depth; ++i) {
        const auto mask = std::span(rows).subspan(i * words, words);
        assert(permits(mask, close) && !permits(mask, word) && !permits(mask, open));
    }
    state.accept(close);
    state.accept(word);
    state.accept(open);
    assert(!state.try_accept(word));
    state.accept(close);
    assert(!state.try_accept(open));
    assert(state.try_accept(word));
}

class WordsOnly final : public TokenConstraintState {
public:
    void accept(TokenId id) override {
        if (!try_accept(id)) {
            throw std::invalid_argument("word required");
        }
    }
    bool try_accept(TokenId id) override {
        return id == word;
    }
    bool stopped() const override {
        return false;
    }
    std::unique_ptr<TokenConstraintState> fork() const override {
        return std::make_unique<WordsOnly>();
    }
    void fill(std::span<std::int32_t> mask) override {
        std::fill(mask.begin(), mask.end(), 0);
        mask[0] = 1 << word;
    }
};
}  // namespace

int main() {
    check_drafts(2);
    check_drafts(3);
    ThoughtBudgetState zero(nullptr, open, close, 0, false);
    assert(!zero.try_accept(open) && zero.try_accept(word));
    for (const auto cap : {1U, 2U, 128U, 3072U}) {
        ThoughtBudgetState budget(nullptr, open, close, cap, true);
        for (unsigned i = 1; i < cap; ++i) {
            budget.accept(word);
        }
        assert(!budget.try_accept(word));
        budget.accept(close);
        assert(!budget.try_accept(open) && budget.try_accept(word));
    }

    ThoughtBudgetState constrained(std::make_unique<WordsOnly>(), open, close, 1, true);
    std::array<std::int32_t, words> mask;
    bool conflict = false;
    try {
        constrained.fill(mask);
    } catch (const std::runtime_error&) {
        conflict = true;
    }
    assert(conflict && !constrained.try_accept(close));
}
