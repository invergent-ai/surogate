// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OneFigma contributors

#include "runtime/contract/thought_budget.h"

#include <array>
#include <cassert>
#include <vector>

using namespace sinfer;

namespace {
constexpr TokenId kOpen = 31, kClose = 32, kWord = 8;
constexpr std::size_t kWords = 2;

bool permits(std::span<const std::int32_t> mask, TokenId id) {
    return (static_cast<std::uint32_t>(mask[id / 32]) & (std::uint32_t{1} << (id % 32))) != 0;
}

void check_drafts(std::size_t depth) {
    // Probe a complete speculative burst. Once the first draft word is consumed,
    // its successor must close. The live state can still choose the early close.
    ThoughtBudgetState state(nullptr, kOpen, kClose, 2, true);
    std::vector<TokenId> draft(depth, kWord);
    std::vector<std::int32_t> rows((depth + 1) * kWords);
    state.fill_draft_masks(draft, rows);
    assert(permits(std::span(rows).first(kWords), kWord));
    for (std::size_t i = 1; i <= depth; ++i) {
        const auto mask = std::span(rows).subspan(i * kWords, kWords);
        assert(permits(mask, kClose) && !permits(mask, kWord) && !permits(mask, kOpen));
    }
    state.accept(kClose);
    state.accept(kWord);
    state.accept(kOpen);
    assert(!state.try_accept(kWord));
    state.accept(kClose);
    assert(!state.try_accept(kOpen));
    assert(state.try_accept(kWord));
}

class WordsOnly final : public TokenConstraintState {
public:
    void accept(TokenId id) override {
        if (!try_accept(id)) {
            throw std::invalid_argument("word required");
        }
    }
    bool try_accept(TokenId id) override {
        return id == kWord;
    }
    bool stopped() const override {
        return false;
    }
    std::unique_ptr<TokenConstraintState> fork() const override {
        return std::make_unique<WordsOnly>();
    }
    void fill(std::span<std::int32_t> mask) override {
        std::fill(mask.begin(), mask.end(), 0);
        mask[0] = 1 << kWord;
    }
};
}  // namespace

int main() {
    check_drafts(2);
    check_drafts(3);
    ThoughtBudgetState zero(nullptr, kOpen, kClose, 0, false);
    assert(!zero.try_accept(kOpen) && zero.try_accept(kWord));
    for (const auto cap : {1U, 2U, 128U, 3072U}) {
        ThoughtBudgetState budget(nullptr, kOpen, kClose, cap, true);
        for (unsigned i = 1; i < cap; ++i) {
            budget.accept(kWord);
        }
        assert(!budget.try_accept(kWord));
        budget.accept(kClose);
        assert(!budget.try_accept(kOpen) && budget.try_accept(kWord));
    }

    ThoughtBudgetState constrained(std::make_unique<WordsOnly>(), kOpen, kClose, 1, true);
    std::array<std::int32_t, kWords> mask;
    bool conflict = false;
    try {
        constrained.fill(mask);
    } catch (const std::runtime_error&) {
        conflict = true;
    }
    assert(conflict && !constrained.try_accept(kClose));
}
