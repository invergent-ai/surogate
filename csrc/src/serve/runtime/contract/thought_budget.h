// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OneFigma contributors

#pragma once

#include "runtime/contract/constraint.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sinfer {

// Count the token that closes a thought, as OutputSession does. Opening tokens
// are sampled from the answer channel. A fork owns its count and its inner grammar.
class ThoughtBudgetState final : public TokenConstraintState {
public:
    ThoughtBudgetState(std::unique_ptr<TokenConstraintState> inner, TokenId open, TokenId close,
                       std::uint32_t remaining, bool inside)
        : inner_(std::move(inner)), open_(open), close_(close), remaining_(remaining),
          inside_(inside) {}

    bool try_accept(TokenId token) override {
        if (inside_ && remaining_ <= 1 && token != close_) return false;
        if (token == open_ && remaining_ == 0) return false;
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
                                                    close_, remaining_, inside_);
    }

    void fill(std::span<std::int32_t> mask) override {
        if (inner_)
            inner_->fill(mask);
        else
            std::fill(mask.begin(), mask.end(), -1);
        auto index = [](TokenId id) { return static_cast<std::size_t>(id) / 32; };
        auto bit   = [](TokenId id) { return std::uint32_t{1} << (id % 32); };
        if (index(open_) >= mask.size() || index(close_) >= mask.size())
            throw std::logic_error("Thought delimiters outside vocabulary mask");
        if (inside_ && remaining_ <= 1) {
            if (!(static_cast<std::uint32_t>(mask[index(close_)]) & bit(close_)))
                throw std::runtime_error("Output grammar cannot close thought at its budget");
            std::fill(mask.begin(), mask.end(), 0);
            mask[index(close_)] = static_cast<std::int32_t>(bit(close_));
        } else if (remaining_ == 0) {
            mask[index(open_)] &= static_cast<std::int32_t>(~bit(open_));
        }
    }
private:
    std::unique_ptr<TokenConstraintState> inner_;
    TokenId open_, close_;
    std::uint32_t remaining_;
    bool inside_;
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
