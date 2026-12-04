#pragma once
#include "runtime/contract/constraint.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace sinfer {

/// A debug constraint (request field `debug_forced_token_ids`, SUROGATE_SERVE_DEBUG_FORCED_TOKENS=1): the output is
/// exactly the listed tokens, so a greedy request decodes a GIVEN continuation and reports, per token, the raw
/// log-probabilities of the round that computed it. Under speculative decoding the drafts are masked the same way
/// (fill_draft_masks), so every draft is the forced token and every verify round's columns hold known tokens: the
/// arithmetic of decode and verify rounds compared with a prefill of the same text, without a different path
/// following. Past the list every token is allowed (the request's max_tokens ends it there).
class ForcedTokensState final : public TokenConstraintState {
public:
    explicit ForcedTokensState(std::shared_ptr<const std::vector<TokenId>> ids, std::size_t next = 0)
        : ids_(std::move(ids)), next_(next) {}
    bool try_accept(TokenId token) override {
        if (next_ >= ids_->size()) { return true; }
        if (token != (*ids_)[next_]) { return false; }
        ++next_;
        return true;
    }
    // Never throws inside the decode loop: a token the mask did not allow still moves the list on.
    void accept(TokenId) override {
        if (next_ < ids_->size()) { ++next_; }
    }
    bool stopped() const override { return false; }
    std::unique_ptr<TokenConstraintState> fork() const override {
        return std::make_unique<ForcedTokensState>(ids_, next_);
    }
    void fill(std::span<std::int32_t> mask) override {
        if (next_ >= ids_->size()) {
            std::fill(mask.begin(), mask.end(), -1);
            return;
        }
        std::fill(mask.begin(), mask.end(), 0);
        const TokenId id = (*ids_)[next_];
        if (id >= 0 && static_cast<std::size_t>(id) / 32 < mask.size()) {
            mask[static_cast<std::size_t>(id) / 32] = static_cast<std::int32_t>(std::uint32_t{1} << (id % 32));
        } else {
            std::fill(mask.begin(), mask.end(), -1);
        }
    }

private:
    std::shared_ptr<const std::vector<TokenId>> ids_;
    std::size_t next_ = 0;
};

class ForcedTokens final : public CompiledTokenConstraint {
public:
    explicit ForcedTokens(std::vector<TokenId> ids)
        : ids_(std::make_shared<const std::vector<TokenId>>(std::move(ids))) {}
    [[nodiscard]] std::unique_ptr<TokenConstraintState> create_state() const override {
        return std::make_unique<ForcedTokensState>(ids_);
    }

private:
    std::shared_ptr<const std::vector<TokenId>> ids_;
};

} // namespace sinfer
