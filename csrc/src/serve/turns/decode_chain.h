// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The released streaming decode chain of Realtime1-Mini-ATD, in plain C++ (no Torch):
//   1. Aggregator: two-chunk event probability sums, a cooldown window and voice re-arming;
//   2. TurnStateMachine: turn grammar, confirmation of "eager" and the silence timeout;
//   3. ResetPolicy: quiet-boundary (soft) and context-limit (hard) context resets.
// Plus the "eager first" variant (`end=eager`): the model's own end of turn counts only after
// an "eager" (it then ends turns by confirmation or the silence timeout).
#pragma once
#include "config.h"

#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace sinfer::turns {

using Probs = std::array<double, kTurnClasses>;

bool is_background(int token);
bool is_voice(int token);
bool is_event(int token);

/// Python's round(x, 5) on a binary double: the correctly rounded 5-decimal value.
double round5(double x);

struct AggregatorParams {
    double theta = 0.6;
    double theta_ev = 0.2;
    int tol = 2;
    std::vector<int> voice_rearm{kEager};
    std::vector<std::pair<int, double>> label_theta;  // per-event threshold overrides
};

class Aggregator {
public:
    explicit Aggregator(AggregatorParams params = {});
    void reset();
    /// Raw token and its rounded 8-way probabilities -> aggregated token and the rule that
    /// changed it (nullptr when unchanged).
    std::pair<int, const char*> step(int token, const Probs& probs);

private:
    AggregatorParams params_;
    std::array<double, kTurnClasses> theta_{};
    int k_ = 0;
    std::optional<Probs> prev_;
    std::array<std::optional<int>, kTurnClasses> anchor_, ref_;
    std::array<bool, kTurnClasses> voice_since_{};
    bool is_open(int event, int k) const;
};

class TurnStateMachine {
public:
    TurnStateMachine(int k_confirm = 2, int max_silent_chunks = 6, int confirm_extra_chunks = 1,
                     bool eager_first = false);
    void reset();
    std::pair<int, const char*> step(int token);
    bool turn() const { return turn_; }
    bool pending() const { return pending_; }

private:
    int k_confirm_, max_silent_, confirm_extra_;
    bool eager_first_;
    bool turn_ = false, pending_ = false, voice_since_commit_ = false;
    int n_no_onset_ = 0, n_since_eager_ = 0;
    void commit();
    void arm();
};

struct ResetDue {
    const char* reason;  // "hard" or "quiet"
    int prefix;          // background token that starts the new context
    int ctx_chunks;
};

class ResetPolicy {
public:
    ResetPolicy(int hard_limit = 2000, int soft_limit = 906, int quiet_chunks = 6, int initial_state = kSilent);
    void reset(std::optional<int> initial_state = std::nullopt);
    std::optional<ResetDue> check_after_chunk(int raw_token, bool no_turn, int n_no_onset);
    int ctx_chunks = 0;  // public as in the reference: the preroll sets it

private:
    int hard_, soft_, quiet_, initial_;
    int last_background_;
};

/// The whole chain of one call: aggregator, state machine, reset policy and the counter of
/// chunks without speech that the reset policy reads.
struct ChainSettings {
    AggregatorParams aggregator;
    int k_confirm = 2, max_silent_chunks = 6, confirm_extra_chunks = 1;
    bool eager_first = false;  // end=eager
    int soft_reset_chunks = 906, hard_reset_chunks = 2000, reset_quiet_chunks = 6;
    int initial_state = kSilent;

    static ChainSettings released(const ModelConfig& config);
};

struct ChainResult {
    int raw, aggregated, decoded;
    const char* aggregator_rule;
    const char* state_machine_rule;
    std::optional<ResetDue> reset;
};

class DecodeChain {
public:
    explicit DecodeChain(const ChainSettings& settings);
    /// One session chunk: raw argmax token and rounded probabilities in.
    ChainResult step(int raw, const Probs& probs);
    /// Context reset (after a ResetDue): the aggregator and state machine restart only when no
    /// turn is open, as the reference's reset_context does.
    void on_context_reset(int prefix);
    ResetPolicy& reset_policy() { return reset_policy_; }
    const TurnStateMachine& state_machine() const { return state_machine_; }

private:
    Aggregator aggregator_;
    TurnStateMachine state_machine_;
    ResetPolicy reset_policy_;
    int n_no_onset_ = 0;
};

}  // namespace sinfer::turns
