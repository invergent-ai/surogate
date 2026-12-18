// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Rule for rule as the reference decode chain (decode_chain.py of the released model), so the
// same raw tokens and probabilities give the same decoded tokens, rules and resets.
#include "decode_chain.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace sinfer::turns {
namespace {

constexpr std::array<int, 5> kEvents = {kTaken, kBackchannel, kEager, kResumed, kEnd};

// CLASS_BACKGROUND: events map to the background they imply; backgrounds map to themselves.
int class_background(int token) {
    switch (token) {
    case kEnd:
    case kEager: return kSilent;
    case kTaken:
    case kResumed:
    case kBackchannel: return kSpeak;
    default: return token;
    }
}

}  // namespace

bool is_background(int t) { return t == kSilent || t == kSpeak || t == kThirdParty; }
bool is_voice(int t) { return t == kSpeak || t == kTaken || t == kResumed || t == kBackchannel; }
bool is_event(int t) { return t >= kTaken && t <= kEnd; }

double round5(double x) {
    // printf rounds the exact binary value correctly (ties to even), as Python's round does.
    char text[64];
    std::snprintf(text, sizeof text, "%.5f", x);
    return std::strtod(text, nullptr);
}

Aggregator::Aggregator(AggregatorParams params) : params_(std::move(params)) {
    auto check_theta = [](double t) {
        if (!(t > 0.0 && t <= 2.0)) throw std::invalid_argument("eager/event threshold must be in (0, 2]");
    };
    check_theta(params_.theta);
    if (!(params_.theta_ev > 0.0 && params_.theta_ev <= 1.0)) throw std::invalid_argument("theta_ev must be in (0, 1]");
    if (params_.tol < 0) throw std::invalid_argument("tol must be >= 0");
    for (int e : params_.voice_rearm) {
        if (!is_event(e)) throw std::invalid_argument("voice_rearm holds a non-event token");
    }
    theta_.fill(params_.theta);
    std::array<bool, kTurnClasses> seen{};
    for (const auto& [e, t] : params_.label_theta) {
        if (!is_event(e) || seen[e]) throw std::invalid_argument("label_theta needs distinct event tokens");
        check_theta(t);
        seen[e] = true;
        theta_[e] = t;
    }
    reset();
}

void Aggregator::reset() {
    k_ = 0;
    prev_.reset();
    anchor_.fill(std::nullopt);
    ref_.fill(std::nullopt);
    voice_since_.fill(false);
}

bool Aggregator::is_open(int e, int k) const {
    bool rearm = false;
    for (int r : params_.voice_rearm) rearm = rearm || r == e;
    return anchor_[e].has_value() && k - *ref_[e] <= params_.tol && !(rearm && voice_since_[e]);
}

std::pair<int, const char*> Aggregator::step(int token, const Probs& probs) {
    const int k = k_;
    int out = class_background(token);
    struct Candidate { double score, pk; int event; };
    std::optional<Candidate> best;
    // max((score, pk, name)): ties break on the larger probability, then the larger name.
    auto better = [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.pk != b.pk) return a.pk > b.pk;
        return std::strcmp(kTurnNames[a.event], kTurnNames[b.event]) > 0;
    };
    for (int e : kEvents) {
        const double pk = probs[e];
        const double score = pk + (prev_ ? (*prev_)[e] : 0.0);
        const bool open = is_open(e, k);
        if (score >= theta_[e] && !open) {
            const Candidate c{score, pk, e};
            if (!best || better(c, *best)) best = c;
        } else if (open && pk >= params_.theta_ev) {
            ref_[e] = k;
        }
    }
    if (best) {
        out = best->event;
        anchor_[out] = k;
        ref_[out] = k;
        voice_since_[out] = false;
    }
    if (is_voice(out)) {
        for (int e : kEvents) {
            if (anchor_[e].has_value() && k > *anchor_[e]) voice_since_[e] = true;
        }
    }
    prev_ = probs;
    k_ += 1;
    if (out == token) return {out, nullptr};
    return {out, is_event(out) ? "aggregator_fired" : "aggregator_suppressed"};
}

TurnStateMachine::TurnStateMachine(int k_confirm, int max_silent_chunks, int confirm_extra_chunks, bool eager_first)
    : k_confirm_(k_confirm), max_silent_(max_silent_chunks), confirm_extra_(confirm_extra_chunks),
      eager_first_(eager_first) {
    reset();
}

void TurnStateMachine::reset() {
    turn_ = pending_ = voice_since_commit_ = false;
    n_no_onset_ = n_since_eager_ = 0;
}

void TurnStateMachine::commit() {
    turn_ = pending_ = voice_since_commit_ = false;
    n_no_onset_ = n_since_eager_ = 0;
}

void TurnStateMachine::arm() {
    pending_ = true;
    n_since_eager_ = 0;
}

std::pair<int, const char*> TurnStateMachine::step(int token) {
    // end=eager: the model's own end of turn without a pending "eager" is read as silence.
    if (eager_first_ && token == kEnd && !pending_) token = kSilent;
    const bool voice = is_voice(token);
    if (voice) voice_since_commit_ = true;

    if (!turn_) {
        if (token == kTaken) {
            turn_ = true;
            n_no_onset_ = 0;
        } else if ((token == kEager || token == kEnd) && !voice_since_commit_) {
            return {kSilent, token == kEager ? "orphan_eager_dropped" : "orphan_turn_end_dropped"};
        } else if (token == kResumed) {
            turn_ = true;
            n_no_onset_ = 0;
            return {kSpeak, "resumed_on_no_turn_as_speak"};
        } else if (token == kEager || token == kEnd) {
            turn_ = true;
            if (token == kEager) arm();
            else commit();
        }
        return {token, nullptr};
    }

    if (pending_) {
        if (voice) {
            n_no_onset_ = 0;
            pending_ = false;
            if (token == kResumed) return {kResumed, nullptr};
            return {kResumed, "resumed_written"};
        }
        if (token == kEnd) {
            commit();
            return {token, nullptr};
        }
        n_since_eager_ += 1;
        n_no_onset_ += 1;
        if (n_since_eager_ >= k_confirm_ + confirm_extra_) {
            commit();
            return {kEnd, "eager_confirm_turn_end"};
        }
        if (token == kEager) return {kSilent, "duplicate_eager_masked"};
        return {token, nullptr};
    }

    if (token == kEager) {
        arm();
    } else if (token == kTaken || token == kBackchannel || token == kResumed) {
        n_no_onset_ = 0;
        return {kSpeak, "in_turn_event_masked"};
    } else if (token == kEnd) {
        commit();
    } else if (voice) {
        n_no_onset_ = 0;
    } else {
        n_no_onset_ += 1;
        if (max_silent_ != 0 && n_no_onset_ >= max_silent_) {
            commit();
            return {kEnd, "silence_timeout_turn_end"};
        }
    }
    return {token, nullptr};
}

ResetPolicy::ResetPolicy(int hard_limit, int soft_limit, int quiet_chunks, int initial_state)
    : hard_(hard_limit), soft_(soft_limit), quiet_(quiet_chunks), initial_(initial_state),
      last_background_(initial_state) {
    if (hard_limit <= soft_limit) throw std::invalid_argument("hard reset limit must exceed the soft limit");
    if (!is_background(initial_state)) throw std::invalid_argument("initial state must be a background token");
}

void ResetPolicy::reset(std::optional<int> initial_state) {
    ctx_chunks = 0;
    last_background_ = initial_state.value_or(initial_);
}

std::optional<ResetDue> ResetPolicy::check_after_chunk(int raw, bool no_turn, int n_no_onset) {
    if (is_background(raw)) last_background_ = raw;
    ctx_chunks += 1;
    const char* reason = nullptr;
    if (ctx_chunks >= hard_) reason = "hard";
    else if (ctx_chunks > soft_ && no_turn && n_no_onset >= quiet_) reason = "quiet";
    else return std::nullopt;
    ResetDue due{reason, last_background_, ctx_chunks};
    ctx_chunks = 0;
    return due;
}

ChainSettings ChainSettings::released(const ModelConfig& c) {
    ChainSettings s;
    s.aggregator.theta = c.theta;
    s.aggregator.theta_ev = c.theta_ev;
    s.aggregator.tol = c.tol;
    s.aggregator.voice_rearm = c.voice_rearm;
    s.k_confirm = c.k_confirm;
    s.max_silent_chunks = c.max_silent_chunks;
    s.confirm_extra_chunks = c.confirm_extra_chunks;
    s.soft_reset_chunks = c.soft_reset_chunks;
    s.hard_reset_chunks = c.hard_reset_chunks;
    s.reset_quiet_chunks = c.reset_quiet_chunks;
    return s;
}

DecodeChain::DecodeChain(const ChainSettings& s)
    : aggregator_(s.aggregator),
      state_machine_(s.k_confirm, s.max_silent_chunks, s.confirm_extra_chunks, s.eager_first),
      reset_policy_(s.hard_reset_chunks, s.soft_reset_chunks, s.reset_quiet_chunks, s.initial_state) {}

ChainResult DecodeChain::step(int raw, const Probs& probs) {
    ChainResult r{};
    r.raw = raw;
    std::tie(r.aggregated, r.aggregator_rule) = aggregator_.step(raw, probs);
    std::tie(r.decoded, r.state_machine_rule) = state_machine_.step(r.aggregated);
    n_no_onset_ = (is_voice(r.decoded) || r.decoded == kEnd) ? 0 : n_no_onset_ + 1;
    r.reset = reset_policy_.check_after_chunk(raw, !state_machine_.turn(), n_no_onset_);
    return r;
}

void DecodeChain::on_context_reset(int prefix) {
    reset_policy_.reset(prefix);
    if (!state_machine_.turn()) {
        aggregator_.reset();
        state_machine_.reset();
    }
}

}  // namespace sinfer::turns
