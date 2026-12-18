// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The turn-detection decode chain (serve/turns/decode_chain.h), rule by rule on written
// sequences. With SUROGATE_TURNS_GOLDEN set to a golden directory written by
// scripts/serve_turns_reference.py, every golden row is replayed as well: raw token and
// probabilities in; aggregated and decoded tokens, both rules and the resets must be equal.
#include "decode_chain.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using namespace sinfer::turns;
using json = nlohmann::json;

namespace {

int failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n"; \
            ++failures;                                                                  \
        }                                                                                \
    } while (0)

bool same_rule(const char* got, const char* want) {
    if (got == nullptr || want == nullptr) return got == want;
    return std::string(got) == want;
}

Probs probs_with(std::initializer_list<std::pair<int, double>> values) {
    Probs p{};
    double rest = 1.0;
    for (const auto& [i, v] : values) {
        p[i] = v;
        rest -= v;
    }
    p[kSilent] += rest;
    return p;
}

void test_round5() {
    CHECK(round5(0.015625) == 0.01562);   // exact binary tie: to even
    CHECK(round5(0.046875) == 0.04688);   // exact binary tie: to even
    CHECK(round5(0.123456789) == 0.12346);
    CHECK(round5(1.0) == 1.0);
    CHECK(round5(4e-6) == 0.0);
    CHECK(round5(6e-6) == 0.00001);
}

void test_aggregator() {
    {  // Two-chunk sum fires an event the raw argmax missed.
        Aggregator a;
        auto [t0, r0] = a.step(kSilent, probs_with({{kEager, 0.35}}));
        CHECK(t0 == kSilent && r0 == nullptr);
        auto [t1, r1] = a.step(kSilent, probs_with({{kEager, 0.3}}));
        CHECK(t1 == kEager && same_rule(r1, "aggregator_fired"));
    }
    {  // A raw event below the threshold is suppressed to its background.
        Aggregator a;
        auto [t, r] = a.step(kEnd, probs_with({{kEnd, 0.45}}));
        CHECK(t == kSilent && same_rule(r, "aggregator_suppressed"));
        Aggregator b;
        auto [u, s] = b.step(kTaken, probs_with({{kTaken, 0.4}}));
        CHECK(u == kSpeak && same_rule(s, "aggregator_suppressed"));
    }
    {  // A raw event above the threshold passes unchanged.
        Aggregator a;
        auto [t, r] = a.step(kTaken, probs_with({{kTaken, 0.9}}));
        CHECK(t == kTaken && r == nullptr);
    }
    {  // Cooldown: within tol chunks the same event cannot fire again; pk >= theta_ev extends it.
        Aggregator a;
        CHECK(a.step(kTaken, probs_with({{kTaken, 0.9}})).first == kTaken);       // k0 fires, ref 0
        CHECK(a.step(kTaken, probs_with({{kTaken, 0.9}})).first == kSpeak);       // k1 open, ref 1
        CHECK(a.step(kTaken, probs_with({{kTaken, 0.9}})).first == kSpeak);       // k2 open, ref 2
        CHECK(a.step(kSilent, probs_with({{kTaken, 0.1}})).first == kSilent);     // k3 open (3-2 <= 2), no refresh
        CHECK(a.step(kSilent, probs_with({{kTaken, 0.1}})).first == kSilent);     // k4 open (4-2 <= 2)
        auto [t, r] = a.step(kTaken, probs_with({{kTaken, 0.7}}));               // k5: 5-2 > 2, closed
        CHECK(t == kTaken && r == nullptr);
    }
    {  // Voice re-arms "eager": after a voice chunk it may fire again inside the window.
        Aggregator a;
        CHECK(a.step(kEager, probs_with({{kEager, 0.7}})).first == kEager);       // k0 fires
        CHECK(a.step(kSpeak, probs_with({{kSpeak, 0.9}})).first == kSpeak);       // k1 voice: re-armed
        auto [t, r] = a.step(kSilent, probs_with({{kEager, 0.65}}));             // k2: within tol, fires
        CHECK(t == kEager && same_rule(r, "aggregator_fired"));
    }
    {  // Without voice, "eager" stays in cooldown.
        Aggregator a;
        CHECK(a.step(kEager, probs_with({{kEager, 0.7}})).first == kEager);
        CHECK(a.step(kSilent, probs_with({{kEager, 0.5}})).first == kSilent);     // open, refreshes ref
        CHECK(a.step(kSilent, probs_with({{kEager, 0.5}})).first == kSilent);
    }
    {  // Ties: higher probability first, then the larger token name.
        Aggregator a;
        a.step(kSilent, probs_with({{kTaken, 0.25}, {kEnd, 0.25}}));
        auto [t, r] = a.step(kSilent, probs_with({{kTaken, 0.375}, {kEnd, 0.375}}));
        CHECK(t == kTaken && same_rule(r, "aggregator_fired"));  // "<|user_turn_taken|>" > "<|user_turn_end|>"
        Aggregator b;
        b.step(kSilent, probs_with({{kTaken, 0.25}, {kEnd, 0.375}}));
        auto [u, s] = b.step(kSilent, probs_with({{kTaken, 0.375}, {kEnd, 0.25}}));
        CHECK(u == kTaken);  // equal sums 0.625: the larger current probability wins
    }
    {  // Per-label threshold (eager 0.8) as end=eager deployments use.
        AggregatorParams p;
        p.label_theta = {{kEager, 0.8}};
        Aggregator a(p);
        CHECK(a.step(kEager, probs_with({{kEager, 0.75}})).first == kSilent);
        CHECK(a.step(kEager, probs_with({{kEager, 0.125}})).first == kEager);     // 0.125 + 0.75 >= 0.8
    }
}

void test_state_machine() {
    {  // Orphan events before any voice.
        TurnStateMachine m;
        auto [t, r] = m.step(kEager);
        CHECK(t == kSilent && same_rule(r, "orphan_eager_dropped"));
        auto [u, s] = m.step(kEnd);
        CHECK(u == kSilent && same_rule(s, "orphan_turn_end_dropped"));
    }
    {  // "resumed" without a turn is speech.
        TurnStateMachine m;
        auto [t, r] = m.step(kResumed);
        CHECK(t == kSpeak && same_rule(r, "resumed_on_no_turn_as_speak") && m.turn());
    }
    {  // Eager, then confirmation after 3 quiet chunks (k_confirm 2 + 1).
        TurnStateMachine m;
        CHECK(m.step(kTaken).first == kTaken && m.turn());
        CHECK(m.step(kEager).first == kEager && m.pending());
        CHECK(m.step(kSilent).first == kSilent);
        CHECK(m.step(kSilent).first == kSilent);
        auto [t, r] = m.step(kSilent);
        CHECK(t == kEnd && same_rule(r, "eager_confirm_turn_end") && !m.turn());
    }
    {  // A second eager while pending is masked; voice while pending is "resumed".
        TurnStateMachine m;
        m.step(kTaken);
        m.step(kEager);
        auto [t, r] = m.step(kEager);
        CHECK(t == kSilent && same_rule(r, "duplicate_eager_masked"));
        auto [u, s] = m.step(kSpeak);
        CHECK(u == kResumed && same_rule(s, "resumed_written") && !m.pending());
        m.step(kEager);
        auto [v, w] = m.step(kResumed);
        CHECK(v == kResumed && w == nullptr);
    }
    {  // The model's end while pending commits.
        TurnStateMachine m;
        m.step(kTaken);
        m.step(kEager);
        auto [t, r] = m.step(kEnd);
        CHECK(t == kEnd && r == nullptr && !m.turn());
    }
    {  // Events inside an open turn are speech.
        TurnStateMachine m;
        m.step(kTaken);
        for (int e : {kTaken, kBackchannel, kResumed}) {
            auto [t, r] = m.step(e);
            CHECK(t == kSpeak && same_rule(r, "in_turn_event_masked"));
        }
    }
    {  // Silence timeout: 6 chunks without voice end the turn.
        TurnStateMachine m;
        m.step(kTaken);
        for (int i = 0; i < 5; ++i) CHECK(m.step(kSilent).first == kSilent);
        auto [t, r] = m.step(kSilent);
        CHECK(t == kEnd && same_rule(r, "silence_timeout_turn_end") && !m.turn());
        TurnStateMachine off(2, 0, 1);  // max_silent_chunks 0 disables it
        off.step(kTaken);
        for (int i = 0; i < 20; ++i) CHECK(off.step(kSilent).first == kSilent);
        CHECK(off.turn());
    }
    {  // Voice resets the silence count.
        TurnStateMachine m;
        m.step(kTaken);
        for (int i = 0; i < 5; ++i) m.step(kSilent);
        m.step(kSpeak);
        for (int i = 0; i < 5; ++i) CHECK(m.step(kSilent).first == kSilent);
        CHECK(m.turn());
    }
    {  // A turn opened by an event after voice: eager arms, end commits at once.
        TurnStateMachine m;
        m.step(kSpeak);
        CHECK(m.step(kEager).first == kEager && m.turn() && m.pending());
        TurnStateMachine n;
        n.step(kSpeak);
        auto [t, r] = n.step(kEnd);
        CHECK(t == kEnd && r == nullptr && !n.turn());
    }
    {  // end=eager: the model's end counts only after an eager.
        TurnStateMachine m(2, 6, 1, /*eager_first=*/true);
        m.step(kTaken);
        auto [t, r] = m.step(kEnd);
        CHECK(t == kSilent && r == nullptr && m.turn());
        m.step(kEager);
        auto [u, s] = m.step(kEnd);
        CHECK(u == kEnd && s == nullptr && !m.turn());
        TurnStateMachine n(2, 6, 1, true);
        n.step(kSpeak);
        auto [v, w] = n.step(kEnd);  // read as silence: no orphan rule, no turn
        CHECK(v == kSilent && w == nullptr && !n.turn());
    }
}

void test_reset_policy() {
    {
        ResetPolicy p(5, 3, 2);
        CHECK(!p.check_after_chunk(kSpeak, false, 0));
        CHECK(!p.check_after_chunk(kTaken, false, 0));
        CHECK(!p.check_after_chunk(kThirdParty, false, 0));
        CHECK(!p.check_after_chunk(kEnd, false, 0));
        auto due = p.check_after_chunk(kEager, false, 0);
        CHECK(due && std::string(due->reason) == "hard" && due->prefix == kThirdParty && due->ctx_chunks == 5);
        CHECK(p.ctx_chunks == 0);
    }
    {
        ResetPolicy p(10, 3, 2);
        for (int i = 0; i < 3; ++i) CHECK(!p.check_after_chunk(kSilent, true, 5));
        CHECK(!p.check_after_chunk(kSilent, false, 5));  // a turn is open
        CHECK(!p.check_after_chunk(kSilent, true, 1));   // not quiet long enough
        auto due = p.check_after_chunk(kSpeak, true, 2);
        CHECK(due && std::string(due->reason) == "quiet" && due->prefix == kSpeak && due->ctx_chunks == 6);
    }
}

void test_chain_reset() {
    ChainSettings s;
    s.soft_reset_chunks = 2;
    s.hard_reset_chunks = 4;
    {  // With no turn open, a reset restarts the aggregator and state machine.
        DecodeChain c(s);
        for (int i = 0; i < 3; ++i) CHECK(!c.step(kSilent, probs_with({})).reset);
        auto r = c.step(kSilent, probs_with({}));
        CHECK(r.reset && std::string(r.reset->reason) == "hard");
        c.on_context_reset(r.reset->prefix);
        CHECK(c.reset_policy().ctx_chunks == 0);
    }
    {  // With a turn open, the turn survives the reset.
        DecodeChain c(s);
        c.step(kTaken, probs_with({{kTaken, 0.9}}));
        c.step(kSpeak, probs_with({{kSpeak, 0.9}}));
        c.step(kSpeak, probs_with({{kSpeak, 0.9}}));
        auto r = c.step(kSpeak, probs_with({{kSpeak, 0.9}}));
        CHECK(r.reset && std::string(r.reset->reason) == "hard" && r.reset->prefix == kSpeak);
        c.on_context_reset(r.reset->prefix);
        CHECK(c.state_machine().turn());
    }
}

int turn_index(const std::string& name) {
    for (int i = 0; i < kTurnClasses; ++i) {
        if (name == kTurnNames[i]) return i;
    }
    throw std::runtime_error("unknown token " + name);
}

const char* rule_or_null(const json& v) { return v.is_null() ? nullptr : v.get_ref<const std::string&>().c_str(); }

// Replays one golden rows.jsonl through the chain the golden run used.
void replay(const std::filesystem::path& dir, const json& input, const json& defaults, bool wrapper, double eager) {
    ChainSettings s;
    s.aggregator.theta = defaults.value("theta", 0.6);
    s.aggregator.theta_ev = defaults.value("theta_ev", 0.2);
    s.aggregator.tol = defaults.value("tol", 2);
    s.k_confirm = defaults.value("k_confirm", 2);
    s.max_silent_chunks = defaults.value("max_silent_chunks", 6);
    s.confirm_extra_chunks = defaults.value("confirm_extra_chunks", 1);
    s.soft_reset_chunks = input["soft_reset_chunks"].is_null() ? defaults.value("soft_reset_chunks", 906)
                                                               : input["soft_reset_chunks"].get<int>();
    s.hard_reset_chunks = input["hard_reset_chunks"].is_null() ? defaults.value("hard_reset_chunks", 2000)
                                                               : input["hard_reset_chunks"].get<int>();
    s.reset_quiet_chunks = defaults.value("reset_quiet_chunks", 6);
    if (wrapper) {
        s.aggregator.label_theta = {{kEager, eager}};
        s.eager_first = true;
    }
    DecodeChain chain(s);
    chain.reset_policy().ctx_chunks = input["preroll_chunks"].get<int>();
    std::ifstream in(dir / "rows.jsonl");
    std::string line;
    int rows = 0, bad = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const json row = json::parse(line);
        Probs p{};
        for (const auto& [name, v] : row["probs"].items()) p[turn_index(name)] = v.get<double>();
        const ChainResult r = chain.step(turn_index(row["raw"]), p);
        const bool ok = r.aggregated == turn_index(row["aggregated"]) && r.decoded == turn_index(row["decoded"]) &&
                        same_rule(r.aggregator_rule, rule_or_null(row["aggregator_rule"])) &&
                        same_rule(r.state_machine_rule, rule_or_null(row["state_machine_rule"])) &&
                        same_rule(r.reset ? r.reset->reason : nullptr, rule_or_null(row["reset_reason"]));
        if (!ok && bad++ < 5) {
            std::cerr << dir.string() << " chunk " << row["chunk"] << ": golden " << row.dump() << "\n";
        }
        if (r.reset) chain.on_context_reset(r.reset->prefix);
        ++rows;
    }
    std::cout << "replay " << dir.filename().string() << " (" << dir.parent_path().filename().string()
              << "): " << rows << " rows, " << bad << " differ\n";
    CHECK(rows > 0);
    CHECK(bad == 0);
}

void test_golden(const std::filesystem::path& golden) {
    std::ifstream in(golden / "manifest.json");
    const json manifest = json::parse(in);
    const json defaults = manifest.value("decode_defaults", json::object());
    const double eager = manifest.value("wrapper_eager_theta", 0.8);
    int dirs = 0;
    for (const auto& pass : std::filesystem::directory_iterator(golden)) {
        if (!pass.is_directory()) continue;
        for (const auto& run : std::filesystem::directory_iterator(pass.path())) {
            const std::string name = run.path().filename().string();
            const auto split = name.rfind("__");
            if (split == std::string::npos || !std::filesystem::exists(run.path() / "rows.jsonl")) continue;
            const std::string input = name.substr(0, split), chain = name.substr(split + 2);
            replay(run.path(), manifest["inputs"].at(input), defaults, chain == "wrapper", eager);
            ++dirs;
        }
    }
    CHECK(dirs > 0);
}

}  // namespace

int main() {
    try {
        test_round5();
        test_aggregator();
        test_state_machine();
        test_reset_policy();
        test_chain_reset();
        if (const char* golden = std::getenv("SUROGATE_TURNS_GOLDEN"); golden != nullptr && *golden) {
            test_golden(golden);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "turns decode chain: ok\n";
    return 0;
}
