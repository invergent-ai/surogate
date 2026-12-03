// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OneFigma contributors

#include "runtime/contract/thought_budget.h"

#include <array>
#include <cassert>
#include <span>
#include <string>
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

class OpenOnly final : public TokenConstraintState {
public:
    void accept(TokenId id) override {
        if (!try_accept(id)) {
            throw std::invalid_argument("opener required");
        }
    }
    bool try_accept(TokenId id) override { return id == kOpen; }
    bool stopped() const override { return false; }
    std::unique_ptr<TokenConstraintState> fork() const override { return std::make_unique<OpenOnly>(); }
    void fill(std::span<std::int32_t> mask) override {
        std::fill(mask.begin(), mask.end(), 0);
        mask[kOpen / 32] = static_cast<std::int32_t>(std::uint32_t{1} << (kOpen % 32));
    }
};

// The budget over the engine's own JSON grammars (byte vocabulary as in test_json_constraint):
// 256 stop, 257 the closer (spells nothing), 258 the separator, 259 an opener spelled "<t>".
void check_real_grammars() {
    constexpr TokenId stop = 256, closer = 257, separator = 258, opener = 259;
    std::vector<std::string> vocab(260);
    for (int i = 0; i < 256; ++i) { vocab[i] = std::string(1, static_cast<char>(i)); }
    vocab[separator] = "\n\n";
    vocab[opener]    = "<t>";
    JsonConstraintCompiler compiler(vocab, {stop});
    std::vector<std::int32_t> mask(9);

    // JSON after the prompt's thought: the closer is forced at the cap, and the answer's grammar
    // then governs the rest, the opener included, even with budget left.
    const auto after = compiler.compile_after(R"({"type":"string","enum":["<t>a"]})", closer);
    ThoughtBudget budget(after, opener, closer, 3, true);
    auto state = budget.create_state();
    state->fill(mask);
    assert(permits(mask, 'x') && permits(mask, closer));
    state->accept('a');
    state->accept('b');
    state->fill(mask);
    assert(permits(mask, closer) && !permits(mask, 'x') && !permits(mask, opener));
    assert(!state->try_accept('x'));
    state->accept(closer);
    state->accept('"');
    auto plain = after->create_state(); // the same grammar without the budget allows the opener here
    for (const TokenId token : {TokenId{'a'}, closer, TokenId{'"'}}) { plain->accept(token); }
    plain->fill(mask);
    assert(permits(mask, opener) && permits(mask, '<'));
    state->fill(mask);
    assert(!permits(mask, opener) && permits(mask, '<'));
    assert(!state->try_accept(opener));
    auto resumed = budget.create_state(); // replay before any fill, as after a preemption
    for (const TokenId token : {TokenId{'a'}, TokenId{'b'}, closer, TokenId{'"'}}) { resumed->accept(token); }
    for (unsigned char token : std::string("<t>a\"")) { state->accept(token); }
    state->accept(stop);
    assert(state->stopped());

    // A grammar that cannot close where the cap falls (JSON from its first token) yields.
    ThoughtBudget forced(compiler.compile(R"({"type":"object"})"), opener, closer, 1, true);
    auto object = forced.create_state();
    object->fill(mask);
    assert(permits(mask, '{') && !permits(mask, closer));
    assert(!object->try_accept(closer));
    object->accept('{');

    // Speculative columns follow the same rules: the cap closes the second column, and the
    // column after a refused draft repeats the last reachable mask.
    ThoughtBudget two(after, opener, closer, 2, true);
    auto drafting = two.create_state();
    std::vector<std::int32_t> columns(9 * 3);
    drafting->fill_draft_masks(std::vector<TokenId>{'a', 'a'}, columns);
    const auto column = [&](std::size_t i) { return std::span<const std::int32_t>(columns).subspan(i * 9, 9); };
    assert(permits(column(0), 'a') && permits(column(1), closer) && !permits(column(1), 'a'));
    assert(std::equal(column(1).begin(), column(1).end(), column(2).begin()));
    drafting->fill(mask);
    assert(permits(mask, 'x')); // drafts never advance the live state
}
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

    // A grammar that cannot take the closer at the boundary wins: no throw (a throw in the
    // decode loop stops the engine), its mask stands, and the thought runs on until it can close.
    ThoughtBudgetState constrained(std::make_unique<WordsOnly>(), kOpen, kClose, 1, true);
    std::array<std::int32_t, kWords> mask;
    constrained.fill(mask);
    assert(permits(mask, kWord) && !permits(mask, kClose));
    assert(!constrained.try_accept(kClose) && constrained.try_accept(kWord));

    // Outside a thought with the budget spent, an opener the grammar requires is not barred.
    ThoughtBudgetState opener_only(std::make_unique<OpenOnly>(), kOpen, kClose, 0, false);
    opener_only.fill(mask);
    assert(permits(mask, kOpen));
    opener_only.accept(kOpen);
    // A request resumed after preemption replays its tokens into a fresh state before any fill:
    // the opener the grammar required is accepted again.
    ThoughtBudgetState replay(std::make_unique<OpenOnly>(), kOpen, kClose, 0, false);
    replay.accept(kOpen);

    check_real_grammars();
}
