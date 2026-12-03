// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OneFigma contributors

#pragma once

#include "runtime/contract/constraint.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sinfer {

// Count the token that closes a thought, as OutputSession does. Opening tokens
// are sampled from the answer channel. A fork owns its count and its inner grammar.
//
// The state never refuses every token and never throws for a request's own output: a
// mask or accept failure inside the decode loop stops the whole engine, not one request.
// - Inside a thought with one token left, only the closer is allowed. When the inner
//   grammar cannot take the closer there, the grammar wins: its mask stands and the
//   thought continues until the grammar allows the closer.
// - Outside a thought, the opener is barred once the budget is spent, and always under an
//   inner grammar (a JSON schema or tool grammar governs the answer, so only the thought the
//   prompt opened is a thought). When the opener is the only token the grammar allows,
//   the grammar wins again.
// try_accept applies exactly the rules fill does, so a sampled token is always accepted.
class ThoughtBudgetState final : public TokenConstraintState {
public:
    ThoughtBudgetState(std::unique_ptr<TokenConstraintState> inner, TokenId open, TokenId close,
                       std::uint32_t remaining, bool inside, std::size_t words = 0)
        : inner_(std::move(inner)), open_(open), close_(close), remaining_(remaining),
          inside_(inside), words_(words) {}

    bool try_accept(TokenId token) override {
        if (inside_ && remaining_ <= 1 && token != close_ && inner_allows(close_)) return false;
        if (!inside_ && token == open_ && opener_barred() && inner_allows_other_than_open()) return false;
        if (inner_ && !inner_->try_accept(token)) return false;
        if (inside_ && remaining_) --remaining_;
        if (token == close_) inside_ = false;
        if (token == open_) inside_ = true;
        return true;
    }

    void accept(TokenId token) override {
        if (!try_accept(token))
            throw std::runtime_error("Sampler emitted token outside thinking budget");
    }

    bool stopped() const override { return inner_ && inner_->stopped(); }

    std::unique_ptr<TokenConstraintState> fork() const override {
        return std::make_unique<ThoughtBudgetState>(inner_ ? inner_->fork() : nullptr, open_,
                                                    close_, remaining_, inside_, words_);
    }

    void fill(std::span<std::int32_t> mask) override {
        words_ = mask.size();
        if (inner_)
            inner_->fill(mask);
        else
            std::fill(mask.begin(), mask.end(), -1);
        if (index(open_) >= mask.size() || index(close_) >= mask.size())
            throw std::logic_error("Thought delimiters outside vocabulary mask");
        if (inside_ && remaining_ <= 1) {
            if (permits(mask, close_)) {
                std::fill(mask.begin(), mask.end(), 0);
                mask[index(close_)] = static_cast<std::int32_t>(bit(close_));
            }
        } else if (!inside_ && opener_barred()) {
            const std::int32_t saved = mask[index(open_)];
            mask[index(open_)] &= static_cast<std::int32_t>(~bit(open_));
            if (std::all_of(mask.begin(), mask.end(), [](std::int32_t word) { return word == 0; }))
                mask[index(open_)] = saved;
        }
    }
private:
    static std::size_t index(TokenId id) { return static_cast<std::size_t>(id) / 32; }
    static std::uint32_t bit(TokenId id) { return std::uint32_t{1} << (id % 32); }
    static bool permits(std::span<const std::int32_t> mask, TokenId id) {
        return index(id) < mask.size() && (static_cast<std::uint32_t>(mask[index(id)]) & bit(id)) != 0;
    }
    bool opener_barred() const { return remaining_ == 0 || inner_ != nullptr; }
    // Probes run on a fork, at the budget boundary or for an opener only.
    bool inner_allows(TokenId token) const { return !inner_ || inner_->fork()->try_accept(token); }
    bool inner_allows_other_than_open() const {
        if (!inner_) return true;
        // Not filled yet: a resumed request replays tokens that were already sampled under a mask.
        if (words_ == 0) return false;
        std::vector<std::int32_t> mask(words_);
        inner_->fork()->fill(mask);
        if (index(open_) < mask.size()) mask[index(open_)] &= static_cast<std::int32_t>(~bit(open_));
        return std::any_of(mask.begin(), mask.end(), [](std::int32_t word) { return word != 0; });
    }

    std::unique_ptr<TokenConstraintState> inner_;
    TokenId open_, close_;
    std::uint32_t remaining_;
    bool inside_;
    std::size_t words_; // mask width seen by fill (0 before the first fill)
};

class ThoughtBudget final : public CompiledTokenConstraint {
public:
    ThoughtBudget(std::shared_ptr<const CompiledTokenConstraint> inner, TokenId open, TokenId close,
                  std::uint32_t cap, bool inside)
        : inner_(std::move(inner)), open_(open), close_(close), cap_(cap), inside_(inside) {}

    std::unique_ptr<TokenConstraintState> create_state() const override {
        return std::make_unique<ThoughtBudgetState>(inner_ ? inner_->create_state() : nullptr,
                                                    open_, close_, cap_, inside_);
    }
private:
    std::shared_ptr<const CompiledTokenConstraint> inner_;
    TokenId open_, close_;
    std::uint32_t cap_;
    bool inside_;
};

} // namespace sinfer
