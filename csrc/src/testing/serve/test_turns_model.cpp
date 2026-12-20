// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// Turn-detection stage parity on a GPU against the golden data written by
// scripts/serve_turns_reference.py. Needs SUROGATE_TURNS_GOLDEN, SUROGATE_TURNS_MODEL (the
// checkpoint directory) and a CUDA device (SUROGATE_TURNS_DEVICE, default 0); exits 77 without.
//
// Gates (bf16-aware):
//   golden data            made with the torch code paths (no fla, causal_conv1d or flash_attn)
//   static tables          LM inv_freq exact; token ids equal the reference tokenizer's
//   encoder                4 kept rows of every chunk: rel L2 <= 1e-2, cosine >= 0.9999
//   LM streamed            golden embeddings of every chunk: logits within 0.20, probs 0.05; final
//                          norm and every layer at the selected chunks rel L2 <= 1e-2; KV exact;
//                          DeltaNet conv and recurrent states at the snapshot chunk rel L2 <= 1e-2
//   LM single step         from the KV + GDN snapshot: every layer and the final norm rel L2
//                          <= 1e-2, logits within 0.125
//   end to end             PCM in random pieces: raw / aggregated / decoded tokens, rules,
//                          resets and events (type, at) exact, except listed chunks. Calls with
//                          `playing` changes are cut at chunk boundaries; the others are fed in
//                          pieces of up to 2.5 s, so one piece can complete several chunks
//   model fixtures         the released fixtures (examples/) at their default tolerance
//   calls sharing steps    1, 7 and 32 calls streamed at once (in step, and staggered),
//                          their chunks run in shared steps: the end-to-end gate per call; the
//                          logit and probability differences from the golden data are logged; a
//                          staggered run has calls that switch between steps of one call and of
//                          several (the GDN states pass between the chunked and recurrent forms)
//   preroll start          a call started from the shared preroll state: its slot state and its
//                          first 50 chunks equal the call that ran its preroll, bit for bit; with
//                          another preroll length or initial state, the start is not used
//   CUDA graphs            replay equals the eager step bit for bit (outputs and contexts) at
//                          every batch size 1..32; the calls-sharing-steps runs and the long
//                          context again with graphs: the same gates, and outputs equal eager.
//                          Reported: the memory of steps of up to 1..32 calls, eager and with graphs
// The golden pass "sdpa" is the gate; "default" is reported. When the golden data was made with
// the PyTorch release linked here, encoder rows, logits and probabilities must be bit-exact. Golden
// data from another release is held to the gates above; its cuDNN can pick other algorithms for
// the encoder's BF16 convolutions, whose rounding differences can exceed the encoder gate
// (docs/inference/turns.md, "Parity with the reference"). Bit-exactness is a property of the
// GPU and libraries the golden data and the test ran on: another GPU can pick other kernels.
#include "graphs.h"
#include "session.h"
#include "turns_golden.h"

#include <ATen/DeviceAccelerator.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/version.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <tuple>

using namespace sinfer::turns;
using namespace turns_golden;

namespace {

constexpr double kEncRelL2 = 1e-2, kEncCos = 0.9999;
constexpr double kStepRelL2 = 1e-2, kStepLogit = 0.125;
constexpr double kStreamLogit = 0.20, kStreamProb = 0.05;
constexpr double kFixtureProb = 0.05, kFixtureLogit = 0.20;

// Calls that share steps: their GEMMs see other calls' rows, whose kernels round differently, so
// a call's chunks may differ from the golden data in three near-tie classes; every other chunk
// must be exact, and no event may be added or lost over the call. These runs are deterministic,
// so their differences are too. Calls run alone: none.
//
// Logit near-ties, listed below by "<run> <pass>/<input>__<chain>" and session chunk: the golden
// top-2 logit gap is <= kNearTieGap there (the test checks it), and the chunk may differ in any
// token. The chunk after a listed one that differed, listed too, may differ only in the decode
// chain's rule fields, whose state it inherits. (The WebSocket test finds these chunks from the
// golden data instead: its steps depend on timing.)
//
// Threshold near-ties, found in the golden data (not listed): the score of an event class is
// within kThresholdTie of its threshold (see event_margin). Raw tokens stay unchanged; the event
// that the aggregator fires for that class comes at the near-tie chunk or the next one, so it may
// move by exactly one chunk either way; the two chunks may differ in their aggregated and decoded
// tokens and rule fields. A turn end at a threshold near-tie may also move further, within the same
// silent run (see same_silent_run).
//
// kThresholdTie, the near-tie width, is fixed: the largest drift measured on 2026-12-19, before
// the paged attention kernel, of an event class's aggregator score from the reference's in any
// configuration but BF16 alone (B = 1, exact), by the FP8 K/V stage (four 1,990-chunk calls and the
// golden calls, RTX 5090, torch 2.11): BF16 in steps of one against steps of two 0.0637, BF16
// B = 32 staggered against alone 0.0599, FP8 against BF16 0.0537, FP8 in shared steps against BF16
// alone 0.0612; rounded up. The largest drift is one chunk of tens of thousands, and any change in
// the last bits of a step of several calls draws it anew, so that stage reports it without gating
// it, and gates the body of the drift instead (kDriftP999, kDriftP99) and, strictly, the events.
constexpr double kNearTieGap = 0.25, kThresholdTie = 0.0638;
// The drift's body: its 99.9th and 99th percentiles for each comparison of the FP8 K/V stage, at
// most these. Set on 2026-12-19 from that day's measurements on an RTX 5090 with torch 2.11, with the
// paged attention kernel and before it (p99.9 0.0306 to 0.0329, p99 0.0082 to 0.0165), plus a
// margin. With the delta rule kernel too (2026-12-20, same card and torch): p99.9 0.0305 to 0.0347,
// the largest for FP8 in shared steps against BF16 alone, and p99 0.0068 to 0.0170. Another GPU
// architecture or library release rounds differently and can move them.
constexpr double kDriftP999 = 0.035, kDriftP99 = 0.02;
const std::set<std::pair<std::string, int64_t>> kListedChunks = {
    // background_third_party / background_user_silent, top-2 gap 0.125 (no event either way).
    {"B=32 in step sdpa/ro_call__released", 26},
    {"B=32 in step sdpa/ro_call__wrapper", 26},
    {"B=32 staggered sdpa/ro_call__released", 26},
    {"B=32 staggered sdpa/ro_call__wrapper", 26},
};

const std::map<std::string, std::string> kFixtures = {
    {"fish_preroll4", "reference_chunks_preroll4.jsonl"},
    {"fish_preroll0", "reference_chunks_preroll0.jsonl"},
    {"fish_multiturn", "reference_chunks_multiturn_reset.jsonl"},
};

int failures = 0;
// The golden data came from the PyTorch release this test links against: every stage must then
// match bit for bit.
bool same_torch = false;

void gate(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
    if (!ok) ++failures;
}

std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3g", v);
    return b;
}

int turn_index(const std::string& name) {
    for (int i = 0; i < kTurnClasses; ++i) {
        if (name == kTurnNames[i]) return i;
    }
    throw std::runtime_error("unknown token " + name);
}

const char* event_name(int token) {
    switch (token) {
    case kTaken: return "taken";
    case kBackchannel: return "backchannel";
    case kEager: return "eager";
    case kResumed: return "resumed";
    case kEnd: return "end";
    default: return nullptr;
    }
}

std::string rule_text(const char* r) { return r == nullptr ? "null" : r; }
std::string json_rule(const json& v) { return v.is_null() ? "null" : v.get<std::string>(); }

// Two runs' chunk outputs are the same, bit for bit.
bool same_output(const ChunkOutput& a, const ChunkOutput& b) {
    const auto reset = [](const ChainResult& c) {
        return c.reset ? rule_text(c.reset->reason) + "/" + std::to_string(c.reset->prefix) : std::string("none");
    };
    return a.chunk == b.chunk && a.engine_chunk == b.engine_chunk && a.ctx_chunk == b.ctx_chunk && a.at == b.at &&
           a.playing == b.playing && a.step.logits == b.step.logits && a.step.probs == b.step.probs &&
           a.step.raw == b.step.raw && a.step.finite == b.step.finite && a.chain.raw == b.chain.raw &&
           a.chain.aggregated == b.chain.aggregated && a.chain.decoded == b.chain.decoded &&
           rule_text(a.chain.aggregator_rule) == rule_text(b.chain.aggregator_rule) &&
           rule_text(a.chain.state_machine_rule) == rule_text(b.chain.state_machine_rule) && reset(a.chain) == reset(b.chain);
}

// The calls' outputs of two runs: how many chunks differ (a missing or extra chunk counts).
int count_differ(const std::vector<std::vector<ChunkOutput>>& a, const std::vector<std::vector<ChunkOutput>>& b,
                 std::size_t* chunks) {
    int differ = 0;
    *chunks = 0;
    for (std::size_t c = 0; c < std::max(a.size(), b.size()); ++c) {
        const std::size_t na = c < a.size() ? a[c].size() : 0, nb = c < b.size() ? b[c].size() : 0;
        for (std::size_t k = 0; k < std::max(na, nb); ++k) {
            ++*chunks;
            differ += k >= na || k >= nb || !same_output(a[c][k], b[c][k]);
        }
    }
    return differ;
}

// Two tensors hold the same bits (at::equal does not take e4m3).
bool same_bits(const at::Tensor& a, const at::Tensor& b) {
    if (a.defined() != b.defined()) return false;
    if (!a.defined()) return true;
    if (a.scalar_type() != b.scalar_type() || a.sizes() != b.sizes()) return false;
    if (a.scalar_type() == at::kFloat8_e4m3fn)
        return at::equal(a.contiguous().view(at::kByte), b.contiguous().view(at::kByte));
    return at::equal(a, b);
}

// Every tensor of two contexts' states is equal (K/V, as stored, over the first `tokens` positions).
bool same_state(const LmState& a, const LmState& b, int64_t tokens) {
    bool same = a.length == b.length;
    for (std::size_t i = 0; i < a.conv.size(); ++i)
        same = same && at::equal(a.conv[i], b.conv[i]) && at::equal(a.rec[i], b.rec[i]);
    for (int i = 0; same && tokens > 0 && i < kAttentionLayers; ++i) {
        for (bool values : {false, true}) {
            same = same && same_bits(cached_kv(a, i, values, tokens), cached_kv(b, i, values, tokens)) &&
                   same_bits(cached_kv_scales(a, i, values, tokens), cached_kv_scales(b, i, values, tokens));
        }
    }
    return same;
}

// Fills a pool's every state tensor and K/V block with `value`: what a slot held before.
void fill_pool(LmPool& pool, double value) {
    for (auto* group : {&pool.conv, &pool.rec, &pool.k, &pool.v})
        for (at::Tensor& t : *group) t.fill_(value);
}

SessionSettings settings_for(const Model& model, const json& input, bool wrapper, double eager) {
    SessionSettings s;
    s.chain = ChainSettings::released(model.config());
    if (!input.at("soft_reset_chunks").is_null()) s.chain.soft_reset_chunks = input["soft_reset_chunks"].get<int>();
    if (!input.at("hard_reset_chunks").is_null()) s.chain.hard_reset_chunks = input["hard_reset_chunks"].get<int>();
    if (wrapper) {
        s.chain.aggregator.label_theta = {{kEager, eager}};
        s.chain.eager_first = true;
    }
    s.preroll_chunks = input.at("preroll_chunks").get<int>();
    return s;
}

// Streams a call through a Session in random pieces, `playing` sent before the piece that
// completes each chunk. Returns the outputs and the step times in ms.
std::vector<ChunkOutput> run_call(const Model& model, const SessionSettings& settings, const std::vector<int16_t>& pcm,
                                  const std::vector<bool>& playing, uint32_t seed, std::vector<double>* step_ms) {
    LmState state = model.lm().new_state(int64_t(settings.chain.hard_reset_chunks) * kTokensPerChunk);
    Session session(model, settings, state);
    std::mt19937 rng(seed);
    // A call whose `playing` never changes needs no cut at chunk boundaries: its pieces of up to
    // 2.5 s complete several chunks at once.
    const bool cut = std::find(playing.begin(), playing.end(), true) != playing.end();
    std::uniform_int_distribution<int> size(1, cut ? 6000 : 40000);
    std::vector<ChunkOutput> out;
    auto drain = [&]() {
        while (session.due()) {
            const auto t0 = std::chrono::steady_clock::now();
            auto r = session.step();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (r) {
                out.push_back(*r);
                if (step_ms) step_ms->push_back(ms);
            }
        }
    };
    drain();
    std::size_t at = 0;
    int64_t next_chunk = 0;
    while (at < pcm.size()) {
        std::size_t n = std::min<std::size_t>(size(rng), pcm.size() - at);
        const int64_t boundary = chunk_available_at_samples(next_chunk);
        if (cut && int64_t(at) < boundary && int64_t(at + n) >= boundary) {
            n = std::size_t(boundary - int64_t(at));  // this piece completes chunk next_chunk
            if (std::size_t(next_chunk) < playing.size()) session.set_playing(playing[next_chunk]);
            ++next_chunk;
        }
        session.append_pcm16(pcm.data() + at, n);
        at += n;
        drain();
    }
    return out;
}

double top2_gap(const json& logits) {
    std::vector<double> v;
    for (const auto& [k, x] : logits.items()) v.push_back(x.get<double>());
    std::sort(v.rbegin(), v.rend());
    return v.size() > 1 ? v[0] - v[1] : 1e9;
}

// How close golden row k's score for event class e comes to its threshold. The score adds the
// previous row's probability, except at the first row; after a row with a context reset the
// aggregator may have forgotten it, so both scores count there.
double event_margin(const std::vector<json>& rows, std::size_t k, const AggregatorParams& agg, int e) {
    const json* prev = k > 0 ? &rows[k - 1] : nullptr;
    const bool after_reset = prev && !prev->value("reset_reason", json()).is_null();
    double theta = agg.theta;
    for (const auto& [event, t] : agg.label_theta)
        if (event == e) theta = t;
    const double p = rows[k]["probs"][kTurnNames[e]].get<double>();
    double m = 1e9;
    if (!prev || after_reset) m = std::min(m, std::abs(p - theta));
    if (prev) m = std::min(m, std::abs(p + (*prev)["probs"][kTurnNames[e]].get<double>() - theta));
    return m;
}

// The smallest event_margin over the event classes, each at its own threshold.
double score_margin(const std::vector<json>& rows, std::size_t k, const AggregatorParams& agg) {
    double m = 1e9;
    for (int e = kTaken; e <= kEnd; ++e) m = std::min(m, event_margin(rows, k, agg, e));
    return m;
}

// The "same silent run" near-tie class. The decode chain ends a turn either with the model's own end
// (the aggregator fires `end`) or with the state machine's timer: the silence timeout, after
// max_silent_chunks chunks without voice, or, with an eager end pending, its confirmation
// k_confirm + confirm_extra_chunks chunks after it. When the model's end score is within
// kThresholdTie of its threshold inside a silent run that the timer ends, a near-tie decides which
// of the two ends the turn: the end may come at chunk lo in one run and at the timer's chunk hi in
// the other. same_silent_run decides it from the reference alone, for a reference end at ref_at and
// a run's end at run_at: either the reference ends the turn later with its timer and the run earlier,
// or the reference earlier with the model's end and the run later; the reference's end score at lo
// is within kThresholdTie of the threshold; the reference has no voice from lo to hi and no context
// reset before hi; and hi is the chunk where the reference's timer ends the turn: its last voice
// before lo plus max_silent_chunks, or, with an eager end pending at lo, that eager's chunk plus
// k_confirm + confirm_extra_chunks (so hi - lo is at most max_silent_chunks - 1, or 2 as released).
// The caller checks the rest: the run's end at run_at and not at ref_at, no other event of either
// from lo to hi, raw tokens unchanged there except at logit near-ties, and no event added or lost.
// The WebSocket test applies the same rule (test_turns_websocket.py). A moved end also moves the
// chain's count of chunks without speech, so a quiet context reset can move with it; the comparisons
// then fail on the reset (no call in the tests reaches one).
struct ChainChunk {
    int aggregated = kSilent, decoded = kSilent;
    std::string state_machine_rule = "null";
    bool reset = false;        // a context reset after the chunk
    double end_margin = 1e9;  // how close the end score comes to its threshold (event_margin)
};

std::vector<ChainChunk> chain_chunks(const std::vector<json>& rows, const AggregatorParams& agg) {
    std::vector<ChainChunk> out(rows.size());
    for (std::size_t k = 0; k < rows.size(); ++k) {
        out[k].aggregated = turn_index(rows[k]["aggregated"]);
        out[k].decoded = turn_index(rows[k]["decoded"]);
        out[k].state_machine_rule = json_rule(rows[k]["state_machine_rule"]);
        out[k].reset = !rows[k].value("reset_reason", json()).is_null();
        out[k].end_margin = event_margin(rows, k, agg, kEnd);
    }
    return out;
}

std::size_t silent_run_reach(const ChainSettings& s) {
    return std::size_t(std::max({0, s.max_silent_chunks - 1, s.k_confirm + s.confirm_extra_chunks - 1}));
}

bool same_silent_run(const std::vector<ChainChunk>& ref, std::size_t ref_at, std::size_t run_at, const ChainSettings& s) {
    if (ref_at >= ref.size() || run_at >= ref.size() || ref_at == run_at || ref[ref_at].decoded != kEnd) return false;
    const std::string& rule = ref[ref_at].state_machine_rule;
    const bool timeout = rule == "silence_timeout_turn_end", confirm = rule == "eager_confirm_turn_end";
    const bool model_end = ref[ref_at].aggregated == kEnd && rule == "null";
    if (run_at < ref_at ? !(timeout || confirm) : !model_end) return false;
    const std::size_t lo = std::min(ref_at, run_at), hi = std::max(ref_at, run_at);
    if (ref[lo].end_margin > kThresholdTie) return false;
    for (std::size_t j = lo; j <= hi; ++j)
        if (is_voice(ref[j].aggregated) || (j < hi && ref[j].reset)) return false;
    // The reference's state at lo: an eager end pending (its last voice, decoded eager or decoded end
    // before lo is an eager) or its last voice. A decoded end or a context reset first: no timer runs.
    std::optional<std::size_t> eager_at, voice_at;
    for (std::size_t j = lo; j-- > 0;) {
        if (ref[j].reset || ref[j].decoded == kEnd) return false;
        if (is_voice(ref[j].aggregated)) {
            voice_at = j;
            break;
        }
        if (ref[j].decoded == kEager) {
            eager_at = j;
            break;
        }
    }
    if (eager_at ? timeout : (confirm || !voice_at || s.max_silent_chunks <= 0)) return false;
    const std::size_t timer = eager_at ? *eager_at + std::size_t(s.k_confirm + s.confirm_extra_chunks)
                                       : *voice_at + std::size_t(s.max_silent_chunks);
    return hi == timer;
}

struct RowCompare {
    int bad = 0, listed = 0, threshold_ties = 0, moved = 0, silent_run = 0;
    double max_logit = 0, max_prob = 0;
};

// same_silent_run on made-up rows, on the CPU: the WebSocket test checks the same cases with the
// same rows (test_same_silent_run_rule), so the two implementations of the rule agree. Voice at
// chunks 0-2, silence after; the model's end score 0.5865 at 5, 0.0135 under the threshold 0.6; the
// silence timeout ends the turn at 8.
void silent_run_rule_check() {
    const auto row = [](int agg, int dec, const char* rule, double p_end) {
        json probs = json::object();
        for (int i = 0; i < kTurnClasses; ++i) probs[kTurnNames[i]] = 0.0;
        probs[kTurnNames[kEnd]] = p_end;
        return json{{"aggregated", kTurnNames[agg]}, {"decoded", kTurnNames[dec]},
                    {"state_machine_rule", rule != nullptr ? json(rule) : json()}, {"reset_reason", json()},
                    {"probs", probs}};
    };
    const double p_end[] = {0, 0, 0, 0.01, 0.3, 0.2865, 0.05, 0.01, 0.01, 0, 0, 0, 0};
    const auto base = [&]() {
        std::vector<json> rows;
        for (int k = 0; k < 13; ++k) rows.push_back(row(k < 3 ? kSpeak : kSilent, k < 3 ? kSpeak : kSilent, nullptr, p_end[k]));
        rows[8] = row(kSilent, kEnd, "silence_timeout_turn_end", p_end[8]);
        return rows;
    };
    ChainSettings s;  // as released: max_silent_chunks 6, k_confirm 2, confirm_extra_chunks 1, theta 0.6
    const auto fits = [&](const std::vector<json>& rows, std::size_t ref_at, std::size_t run_at) {
        return same_silent_run(chain_chunks(rows, s.aggregator), ref_at, run_at, s);
    };
    auto far = base();  // the end score at 5 is 0.52: no near-tie
    far[5]["probs"][kTurnNames[kEnd]] = 0.22;
    auto voiced = base();
    voiced[6]["aggregated"] = kTurnNames[kSpeak];
    auto reset = base();
    reset[6]["reset_reason"] = "soft";
    auto reverse = base();  // the model's end at 5 in the reference
    reverse[5] = row(kEnd, kEnd, nullptr, p_end[5]);
    reverse[8] = row(kSilent, kSilent, nullptr, p_end[8]);
    auto pending = base();  // an eager end at 4, confirmed at 7
    pending[4] = row(kEager, kEager, nullptr, p_end[4]);
    pending[7] = row(kSilent, kEnd, "eager_confirm_turn_end", p_end[7]);
    pending[8] = row(kSilent, kSilent, nullptr, p_end[8]);
    auto pending_late = pending;  // confirmed at 8 instead: 3 chunks from 5
    pending_late[7] = row(kSilent, kSilent, nullptr, p_end[7]);
    pending_late[8] = row(kSilent, kEnd, "eager_confirm_turn_end", p_end[8]);
    auto timeout_pending = base();  // the timeout with an eager end pending: not the state machine's
    timeout_pending[4] = row(kEager, kEager, nullptr, p_end[4]);
    auto early = base();  // the near-tie at 3: 5 chunks from the timeout
    early[3]["probs"][kTurnNames[kEnd]] = 0.5865;
    auto too_early = early;  // and at 2, after voice to 1: the timeout would come at 7, not 8
    too_early[2] = row(kSilent, kSilent, nullptr, 0.5865);
    auto tie_at_timer = base();  // a near-tie at the timeout itself; the run's end comes later
    tie_at_timer[8]["probs"][kTurnNames[kEnd]] = 0.59;
    auto reverse_early = reverse;  // a near-tie at 3 too; the run's end comes earlier
    reverse_early[3]["probs"][kTurnNames[kEnd]] = 0.5865;
    auto reverse_pending = base();  // the model's end at 5 with an eager end pending from 4
    reverse_pending[4] = row(kEager, kEager, nullptr, p_end[4]);
    reverse_pending[5] = row(kEnd, kEnd, nullptr, p_end[5]);
    reverse_pending[8] = row(kSilent, kSilent, nullptr, p_end[8]);
    auto reset_before = base();  // a context reset after chunk 3
    reset_before[3]["reset_reason"] = "soft";
    const bool ok = fits(base(), 8, 5) && fits(early, 8, 3) && !fits(too_early, 8, 2) && !fits(base(), 8, 6) &&
                    !fits(tie_at_timer, 8, 10) && !fits(reverse, 5, 7) && !fits(reverse_early, 5, 3) &&
                    fits(reverse_pending, 5, 7) && !fits(reverse_pending, 5, 8) && !fits(reset_before, 8, 5) &&
                    !fits(far, 8, 5) &&
                    !fits(voiced, 8, 5) && !fits(reset, 8, 5) && fits(reverse, 5, 8) && !fits(reverse, 5, 11) &&
                    !fits(reverse, 8, 5) && fits(pending, 7, 5) && !fits(pending_late, 8, 5) &&
                    !fits(timeout_pending, 8, 5);
    gate(ok, "same silent run rule on made-up rows: a near-tie moves the end to or from the timer's chunk; a "
             "margin of 0.08, voice, a reset, another chunk or the wrong direction does not");
}

// A call's outputs against its golden rows: tokens, rules, resets and events must match except
// in the near-tie classes above (`shared`: the call shared its steps); the largest logit and
// probability differences, and the counts of threshold near-ties and of events that moved.
RowCompare compare_rows(const std::string& label, const std::vector<ChunkOutput>& out, const std::vector<json>& rows,
                        const ChainSettings& chain, bool shared) {
    const AggregatorParams& agg = chain.aggregator;
    RowCompare c;
    const std::size_t n = std::min(out.size(), rows.size());
    const auto event_out = [&](std::size_t k) { return rule_text(event_name(out[k].chain.decoded)); };
    const auto event_golden = [&](std::size_t k) { return json_rule(rows[k]["event"]); };
    // Per chunk: every field the same; the same but the decode chain's rule fields; the same raw
    // token, reset and clock.
    std::vector<char> same(n), same_but_rules(n), same_raw(n), explained(n);
    int events_out = 0, events_golden = 0;
    for (std::size_t k = 0; k < n; ++k) {
        const ChunkOutput& r = out[k];
        const json& g = rows[k];
        for (int i = 0; i < kTurnClasses; ++i) {
            // rows.jsonl holds the logits rounded to 5 decimals, as the reference writes them.
            c.max_logit =
                std::max(c.max_logit, std::abs(round5(r.step.logits[i]) - g["logits"][kTurnNames[i]].get<double>()));
            c.max_prob = std::max(c.max_prob, std::abs(r.step.probs[i] - g["probs"][kTurnNames[i]].get<double>()));
        }
        same_raw[k] = r.chain.raw == turn_index(g["raw"]) &&
                      rule_text(r.chain.reset ? r.chain.reset->reason : nullptr) == json_rule(g["reset_reason"]) &&
                      r.at == g["at"].get<double>() && r.engine_chunk == g["engine_chunk"].get<int64_t>() &&
                      r.ctx_chunk == g["ctx_chunk"].get<int64_t>();
        same_but_rules[k] = same_raw[k] && r.chain.aggregated == turn_index(g["aggregated"]) &&
                            r.chain.decoded == turn_index(g["decoded"]) && event_out(k) == event_golden(k);
        same[k] = same_but_rules[k] && rule_text(r.chain.aggregator_rule) == json_rule(g["aggregator_rule"]) &&
                  rule_text(r.chain.state_machine_rule) == json_rule(g["state_machine_rule"]);
        events_out += event_out(k) != "null";
        events_golden += event_golden(k) != "null";
    }
    const auto show = [&](std::size_t k, const char* note) {
        const ChunkOutput& r = out[k];
        const json& g = rows[k];
        std::cout << "  " << label << " chunk " << k << note << ": got raw " << kTurnNames[r.chain.raw] << " agg "
                  << kTurnNames[r.chain.aggregated] << " dec " << kTurnNames[r.chain.decoded] << " event "
                  << event_out(k) << " rules " << rule_text(r.chain.aggregator_rule) << "/"
                  << rule_text(r.chain.state_machine_rule) << "; golden " << g["raw"] << " " << g["aggregated"] << " "
                  << g["decoded"] << " event " << event_golden(k) << " margins: top2 " << fmt(top2_gap(g["logits"]))
                  << " score-theta " << fmt(score_margin(rows, k, agg)) << std::endl;
    };
    // Threshold near-ties: chunks t and t + 1 with their raw tokens, resets and clock unchanged,
    // and one event, the same, in both the golden data and the output, at the other chunk, fired
    // by the aggregator for a class whose score is within kThresholdTie of its threshold at t.
    if (shared) {
        for (std::size_t t = 0; t < n; ++t) {
            if (score_margin(rows, t, agg) > kThresholdTie) continue;
            ++c.threshold_ties;
            if (t + 1 >= n || explained[t] || (same[t] && same[t + 1]) || !same_raw[t] || !same_raw[t + 1]) continue;
            const std::string g0 = event_golden(t), g1 = event_golden(t + 1), o0 = event_out(t), o1 = event_out(t + 1);
            const bool later = g0 != "null" && g1 == "null" && o0 == "null" && o1 == g0;
            const bool earlier = g0 == "null" && g1 != "null" && o0 == g1 && o1 == "null";
            if (!later && !earlier) continue;
            const std::size_t fired_golden = later ? t : t + 1, fired_out = later ? t + 1 : t;
            const int e = turn_index(rows[fired_golden]["aggregated"]);
            if (e < kTaken || e > kEnd || out[fired_out].chain.aggregated != e ||
                event_margin(rows, t, agg, e) > kThresholdTie)
                continue;
            explained[t] = explained[t + 1] = 1;
            ++c.moved;
            show(t, later ? " (threshold near-tie; its event one chunk later)"
                          : " (threshold near-tie; its event one chunk earlier)");
            show(t + 1, " (after the threshold near-tie)");
        }
        // Turn ends moved within the same silent run: chunks lo .. hi, raw tokens, resets and clock
        // unchanged, the golden end at one and the output's at the other.
        const std::vector<ChainChunk> ref = chain_chunks(rows, agg);
        const std::size_t reach = silent_run_reach(chain);
        for (std::size_t k = 0; k < n; ++k) {
            if (event_golden(k) != "end" || event_out(k) == "end" || explained[k]) continue;
            for (std::size_t j = k >= reach ? k - reach : 0; j <= k + reach && j < n; ++j) {
                const std::size_t lo = std::min(j, k), hi = std::max(j, k);
                if (hi == lo || event_out(j) != "end" || event_golden(j) != "null") continue;
                bool fits = same_silent_run(ref, k, j, chain);
                for (std::size_t i = lo; fits && i <= hi; ++i)
                    fits = same_raw[i] && !explained[i] && (i == j || event_out(i) == "null") &&
                           (i == k || event_golden(i) == "null");
                if (!fits) continue;
                for (std::size_t i = lo; i <= hi; ++i) explained[i] = 1;
                ++c.silent_run;
                show(j, (" (turn end moved " + std::to_string(hi - lo) + " chunks within a silent run; golden end at " +
                         std::to_string(k) + ", " + json_rule(rows[k]["state_machine_rule"]) + ")")
                            .c_str());
                break;
            }
        }
    }
    // Listed logit near-ties, and the chunk after one that differed.
    bool previous_tie = false;  // chunk k-1 differed, and is a listed logit near-tie
    for (std::size_t k = 0; k < n; ++k) {
        if (same[k] || explained[k]) {
            previous_tie = false;
            continue;
        }
        const bool listed = kListedChunks.count({label, int64_t(k)}) != 0;
        const bool near_tie = top2_gap(rows[k]["logits"]) <= kNearTieGap;
        const bool follows = previous_tie && same_but_rules[k];
        const bool is_listed = listed && (near_tie || follows);
        previous_tie = is_listed && near_tie;
        if (listed && !is_listed)
            std::cout << "  " << label << " chunk " << k << " is listed but neither a near-tie nor after one" << std::endl;
        (is_listed ? c.listed : c.bad) += 1;
        if (c.bad + c.listed <= 8) show(k, is_listed ? " (listed)" : "");
    }
    // No event added or lost over the call.
    if (events_out != events_golden) {
        ++c.bad;
        std::cout << "  " << label << ": " << events_out << " events, the golden data " << events_golden << std::endl;
    }
    return c;
}

void end_to_end(const Model& model, const std::string& label, const json& input, const std::vector<json>& rows,
                const std::vector<int16_t>& pcm, bool wrapper, double eager, std::vector<double>* step_ms) {
    const SessionSettings settings = settings_for(model, input, wrapper, eager);
    const auto out = run_call(model, settings, pcm, playing_chunks(input), 20261218u, step_ms);
    const RowCompare c = compare_rows(label, out, rows, settings.chain, false);
    gate(out.size() == rows.size() && c.bad == 0 && (!same_torch || (c.max_logit == 0 && c.max_prob == 0)),
         "end to end " + label + ": " + std::to_string(out.size()) + "/" + std::to_string(rows.size()) +
             " chunks, " + std::to_string(c.bad) + " differ, " + std::to_string(c.listed) + " listed; logits max " +
             fmt(c.max_logit) + ", probs max " + fmt(c.max_prob));
}

// One golden call for the batched runs.
struct GoldenCall {
    std::string label;
    SessionSettings settings;
    std::vector<int16_t> pcm;
    std::vector<bool> playing;
    std::vector<json> rows;
};

// `calls` golden calls (cycling through `golden`) streamed at once in 40 ms ticks, call c starting
// `phase(c)` samples after the first, every due chunk run in shared steps of at most `max_batch`
// calls, in the order the calls became due. Each call's outputs are held to the end-to-end gate
// (tokens, rules, resets and events exact except listed chunks); the logit and probability
// differences from the golden data (= from the call run alone, when the golden PyTorch is this
// one) are logged as the batch's variance.
//
// `dtype` and `blocks` set the pool's K/V storage and size (-1: every call's whole context). With
// `gated` false the run is not held to the golden data: kv_fp8_fidelity compares its FP8 and BF16
// runs with each other.
std::vector<std::vector<ChunkOutput>> batched(const Model& model, const std::vector<GoldenCall>& golden, int calls,
                                              int max_batch, const std::function<int64_t(int)>& phase,
                                              const std::string& name, bool graphs,
                                              KvDtype dtype = KvDtype::BFloat16, int64_t blocks = -1,
                                              bool gated = true) {
    // The earlier runs' cached blocks go first: a capture cannot release them.
    at::accelerator::emptyCache();
    LmPool pool = model.lm().new_pool(calls, int64_t(kMaxChunks) * kTokensPerChunk, dtype, blocks);
    // Captured on this pool (leaving its slots' contents unspecified: each call starts fresh).
    std::unique_ptr<StepGraphs> step_graphs = graphs ? std::make_unique<StepGraphs>(model, pool, max_batch) : nullptr;
    int replayed = 0;
    struct Live {
        const GoldenCall* g = nullptr;
        LmState state;
        std::unique_ptr<Session> session;
        int64_t start = 0, fed = 0, next_chunk = 0;
        std::vector<ChunkOutput> out;
        int last_kind = 0, switches = 0;  // its last step: 1 of one call, 2 of several; changes between them
    };
    std::vector<Live> live(static_cast<std::size_t>(calls));
    for (int c = 0; c < calls; ++c) {
        Live& l = live[std::size_t(c)];
        l.g = &golden[std::size_t(c) % golden.size()];
        l.state = pool_state(pool, c);
        l.start = phase(c);
    }
    std::vector<int> sizes;
    int mixed = 0;  // steps with fresh and continuing contexts together
    // Runs every due chunk: each step takes at most one chunk per call, the calls in the order
    // they were found due.
    const auto drain = [&]() {
        for (;;) {
            std::vector<Live*> due;
            for (Live& l : live)
                if (l.session && l.session->due()) due.push_back(&l);
            if (due.empty()) return;
            for (std::size_t at = 0; at < due.size(); at += std::size_t(max_batch)) {
                const std::size_t end = std::min(due.size(), at + std::size_t(max_batch));
                std::vector<StepInput> inputs;
                for (std::size_t i = at; i < end; ++i) inputs.push_back(due[i]->session->begin());
                int fresh = 0;
                for (const StepInput& in : inputs) fresh += in.state->length == 0;
                mixed += fresh > 0 && fresh < int(inputs.size());
                replayed += step_graphs != nullptr && step_graphs->covers(inputs);
                const auto outs = model.run_batch(inputs, nullptr, step_graphs.get());
                sizes.push_back(int(end - at));
                const int kind = end - at == 1 ? 1 : 2;
                for (std::size_t i = at; i < end; ++i) {
                    due[i]->switches += due[i]->last_kind != 0 && due[i]->last_kind != kind;
                    due[i]->last_kind = kind;
                }
                for (std::size_t i = at; i < end; ++i) {
                    if (auto r = due[i]->session->finish(outs[i - at])) due[i]->out.push_back(*r);
                }
            }
        }
    };
    constexpr int64_t kTick = 640;
    for (int64_t clock = 0;; clock += kTick) {
        bool feeding = false;
        for (Live& l : live) {
            if (clock < l.start) {
                feeding = true;
                continue;
            }
            if (!l.session) l.session = std::make_unique<Session>(model, l.g->settings, l.state);
            const int64_t target = std::min<int64_t>(clock - l.start + kTick, int64_t(l.g->pcm.size()));
            while (l.fed < target) {
                int64_t n = target - l.fed;
                const int64_t boundary = chunk_available_at_samples(l.next_chunk);
                if (l.fed < boundary && l.fed + n >= boundary) {
                    // `playing` is sent before the piece that completes each chunk.
                    n = boundary - l.fed;
                    if (std::size_t(l.next_chunk) < l.g->playing.size())
                        l.session->set_playing(l.g->playing[std::size_t(l.next_chunk)]);
                    ++l.next_chunk;
                }
                l.session->append_pcm16(l.g->pcm.data() + l.fed, std::size_t(n));
                l.fed += n;
            }
            feeding = feeding || l.fed < int64_t(l.g->pcm.size());
        }
        drain();
        if (!feeding) break;
    }
    if (!gated) {
        std::vector<std::vector<ChunkOutput>> outs;
        for (Live& l : live) outs.push_back(std::move(l.out));
        return outs;
    }
    int bad = 0, listed = 0, threshold_ties = 0, moved = 0, silent_run = 0, short_calls = 0, switching = 0;
    double max_logit = 0, max_prob = 0;
    std::size_t chunks = 0;
    for (Live& l : live) {
        switching += l.switches > 0;
        const RowCompare c =
            compare_rows(name + " " + l.g->label, l.out, l.g->rows, l.g->settings.chain, max_batch > 1);
        bad += c.bad;
        listed += c.listed;
        threshold_ties += c.threshold_ties;
        moved += c.moved;
        silent_run += c.silent_run;
        max_logit = std::max(max_logit, c.max_logit);
        max_prob = std::max(max_prob, c.max_prob);
        short_calls += l.out.size() != l.g->rows.size();
        chunks += l.out.size();
    }
    double mean = 0;
    int largest = 0;
    for (int b : sizes) mean += b, largest = std::max(largest, b);
    mean /= std::max<std::size_t>(1, sizes.size());
    // Steps of one call are the end-to-end path: exact when the golden PyTorch is this one. A
    // staggered run must have mixed fresh and continuing contexts in a step, and calls whose
    // states passed between steps of one call and steps of several.
    const bool exact = largest > 1 || !same_torch || (max_logit == 0 && max_prob == 0);
    const bool staggered = calls > 1 && max_batch > 1 && name.find("staggered") != std::string::npos;
    const bool mixes = !staggered || (mixed > 0 && switching > 0);
    // With graphs, most steps must replay them (a call's first step, a fresh context, does not).
    const bool replays = !graphs || replayed * 2 > int(sizes.size());
    gate(short_calls == 0 && bad == 0 && exact && mixes && replays,
         "batched " + name + (graphs ? " (CUDA graphs: " + std::to_string(replayed) + " steps replayed)" : "") +
             ": " + std::to_string(calls) + " calls, " + std::to_string(chunks) + " chunks in " +
             std::to_string(sizes.size()) + " steps (mean " + fmt(mean) + ", largest " + std::to_string(largest) +
             " calls, " + std::to_string(mixed) + " mixing fresh and continuing contexts; " + std::to_string(switching) +
             " calls switching between steps of one call and of several); " + std::to_string(bad) +
             " differ, " + std::to_string(listed) + " listed; " + std::to_string(threshold_ties) +
             " threshold near-ties, " + std::to_string(moved) + " events moved one chunk, " +
             std::to_string(silent_run) + " turn ends within a silent run; batch invariance: logits max " +
             fmt(max_logit) + ", probs max " + fmt(max_prob) + " from the golden data");
    std::vector<std::vector<ChunkOutput>> outs;
    for (Live& l : live) outs.push_back(std::move(l.out));
    return outs;
}

// A context longer than any golden call's: one call's audio, repeated, to 1,500 chunks (12,032
// tokens; the hard reset at kMaxChunks and no soft reset, so no reset), run alone on the one-call
// path and, as a second copy, in steps of two calls with other audio that starts kLate chunks
// later, so the two rows hold contexts of other lengths, and its first step mixes a fresh context
// with a continuing one. The copy takes row 0 and row 1 in turn. Steps of several calls attend
// through the folded GEMMs, so this holds that path to the one-call path where the cache is long:
// the contexts must reach the length and stay equal, the raw tokens must agree except at near-ties
// (top-2 gap <= kNearTieGap alone), and the logits and probabilities stay within the streaming
// bounds. The LM's input does not depend on the raw tokens, so a near-tie flip leaves both contexts
// equal.
std::vector<std::vector<ChunkOutput>> long_context(const Model& model, const GoldenCall& g, bool graphs) {
    constexpr int64_t kChunks = 1500, kLate = 40;
    SessionSettings settings = g.settings;
    settings.chain.hard_reset_chunks = kMaxChunks;
    settings.chain.soft_reset_chunks = kMaxChunks - 1;
    std::vector<int16_t> pcm;
    while (int64_t(pcm.size()) < (kChunks + 8) * kChunkSamples) pcm.insert(pcm.end(), g.pcm.begin(), g.pcm.end());
    const int64_t shift = int64_t(kChunkSamples) * 5 / 2;  // the other call hears the audio 0.8 s on
    at::accelerator::emptyCache();
    LmPool pool = model.lm().new_pool(3, int64_t(kMaxChunks) * kTokensPerChunk);
    std::unique_ptr<StepGraphs> step_graphs = graphs ? std::make_unique<StepGraphs>(model, pool, 2) : nullptr;
    LmState alone_state = pool_state(pool, 0), paired_state = pool_state(pool, 1), other_state = pool_state(pool, 2);
    Session alone(model, settings, alone_state), paired(model, settings, paired_state);
    std::unique_ptr<Session> other;
    std::vector<ChunkOutput> a, b;
    int differ = 0, near = 0, two = 0, steps = 0, mixed = 0;
    bool diverged = false, finite = true;
    double max_logit = 0, max_prob = 0;
    int64_t longest = 0;
    for (int64_t fed = 0; int64_t(a.size()) < kChunks && fed + kChunkSamples <= int64_t(pcm.size()) - shift;
         fed += kChunkSamples) {
        alone.append_pcm16(pcm.data() + fed, kChunkSamples);
        paired.append_pcm16(pcm.data() + fed, kChunkSamples);
        if (fed >= kLate * kChunkSamples) {
            if (!other) other = std::make_unique<Session>(model, settings, other_state);
            other->append_pcm16(pcm.data() + fed + shift, kChunkSamples);
        }
        while (alone.due()) {
            const auto out = model.run_batch({alone.begin()}, nullptr, step_graphs.get());
            finite = finite && out[0].finite;
            if (auto r = alone.finish(out[0])) a.push_back(*r);
        }
        while (paired.due() || (other && other->due())) {
            std::vector<Session*> due;
            for (Session* s : {&paired, other.get()})
                if (s != nullptr && s->due()) due.push_back(s);
            if (due.size() == 2 && steps % 2 == 1) std::swap(due[0], due[1]);
            ++steps;
            std::vector<StepInput> inputs;
            for (Session* s : due) inputs.push_back(s->begin());
            two += inputs.size() == 2;
            mixed += inputs.size() == 2 && (inputs[0].state->length == 0) != (inputs[1].state->length == 0);
            const auto outs = model.run_batch(inputs, nullptr, step_graphs.get());
            for (std::size_t i = 0; i < due.size(); ++i) {
                finite = finite && outs[i].finite;
                auto r = due[i]->finish(outs[i]);
                if (r && due[i] == &paired) b.push_back(*r);
            }
        }
    }
    for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
        const ChunkOutput &x = a[k], &y = b[k];
        longest = std::max(longest, x.ctx_chunk + 1);
        for (int i = 0; i < kTurnClasses; ++i) {
            max_logit = std::max(max_logit, std::abs(x.step.logits[i] - y.step.logits[i]));
            max_prob = std::max(max_prob, std::abs(x.step.probs[i] - y.step.probs[i]));
        }
        if (x.chain.reset.has_value() != y.chain.reset.has_value() || x.ctx_chunk != y.ctx_chunk) diverged = true;
        if (x.step.raw != y.step.raw) {
            std::array<double, kTurnClasses> v = x.step.logits;
            std::sort(v.rbegin(), v.rend());
            (v[0] - v[1] <= kNearTieGap ? near : differ) += 1;
        }
    }
    gate(a.size() == std::size_t(kChunks) && b.size() == a.size() && longest >= kChunks &&
             two >= kChunks - kLate - 8 && mixed > 0 && finite && differ == 0 && !diverged &&
             max_logit <= kStreamLogit &&
             max_prob <= kStreamProb,
         "long context " + g.label + (graphs ? " (CUDA graphs)" : "") + ": " + std::to_string(a.size()) +
             " chunks, contexts to " +
             std::to_string(longest * kTokensPerChunk) + " tokens, alone and in steps of two calls (" +
             std::to_string(two) + " of " + std::to_string(steps) + ", " + std::to_string(mixed) +
             " mixing fresh and continuing contexts); raw tokens: " + std::to_string(differ) +
             " differ outside near-ties, " + std::to_string(near) + " at near-ties" +
             (diverged ? ", contexts DIVERGED" : "") + "; logits max " + fmt(max_logit) + ", probs max " +
             fmt(max_prob));
    return {a, b};
}

// FP8 K/V against BF16 K/V: the same calls run with either storage, and the FP8 run's chunks held
// to the BF16 run's: the golden calls alone, four long calls in steps of two, and 32 golden calls in
// shared steps. The long calls also run switching between steps of one and steps of two, with
// either storage, held to BF16 alone by the same gates. Over the golden calls and the long calls,
// the top token of at most 0.15 % of the chunks may differ (Fish's figure for its server: at most
// 0.15 %); in every run, no event may be
// added or lost except at a near-tie of either run: a top-2 logit gap within kNearTieGap at the
// chunk, or an event class's score within kThresholdTie of its threshold there or at the chunk
// before (an event one chunk earlier or later there counts as moved, and a turn end within the
// same silent run, see same_silent_run, as matched). Reported: the event
// precision and recall of either run against the golden events (an event matches the same event
// at the same chunk or one chunk off), and of the FP8 run against the BF16 run.
constexpr double kFp8Disagreement = 0.0015;

double out_top2_gap(const ChunkOutput& o) {
    std::array<double, kTurnClasses> v = o.step.logits;
    std::sort(v.rbegin(), v.rend());
    return v[0] - v[1];
}

// event_margin for a run's chunk k.
double out_event_margin(const std::vector<ChunkOutput>& out, std::size_t k, const AggregatorParams& agg, int e) {
    const ChunkOutput* prev = k > 0 ? &out[k - 1] : nullptr;
    const bool after_reset = prev && prev->chain.reset.has_value();
    double theta = agg.theta;
    for (const auto& [event, t] : agg.label_theta)
        if (event == e) theta = t;
    const double p = out[k].step.probs[std::size_t(e)];
    double m = 1e9;
    if (!prev || after_reset) m = std::min(m, std::abs(p - theta));
    if (prev) m = std::min(m, std::abs(p + prev->step.probs[std::size_t(e)] - theta));
    return m;
}

bool is_event(int token) { return token >= kTaken && token <= kEnd; }

std::vector<ChainChunk> chain_chunks(const std::vector<ChunkOutput>& run, const AggregatorParams& agg) {
    std::vector<ChainChunk> out(run.size());
    for (std::size_t k = 0; k < run.size(); ++k) {
        out[k].aggregated = run[k].chain.aggregated;
        out[k].decoded = run[k].chain.decoded;
        out[k].state_machine_rule = rule_text(run[k].chain.state_machine_rule);
        out[k].reset = run[k].chain.reset.has_value();
        out[k].end_margin = out_event_margin(run, k, agg, kEnd);
    }
    return out;
}

struct Fidelity {
    // top tokens: compared, at near-ties in bf16 (the base rate), differing, of them at near-ties
    std::size_t chunks = 0, near_ties = 0, differ = 0, differ_near = 0;
    std::size_t events_ref = 0, events_x = 0, matched = 0, moved = 0, near = 0, bad = 0;
    // turn ends matched within the same silent run (same_silent_run), and their moves in chunks
    std::vector<std::size_t> silent_run;
    void add(const Fidelity& o) {
        chunks += o.chunks, near_ties += o.near_ties, differ += o.differ, differ_near += o.differ_near, events_ref += o.events_ref;
        events_x += o.events_x, matched += o.matched, moved += o.moved, near += o.near, bad += o.bad;
        silent_run.insert(silent_run.end(), o.silent_run.begin(), o.silent_run.end());
    }
};

// Chunks `from` .. `to` (exclusive) of `x` (FP8) against `ref` (BF16). With `notes`, each event
// added or lost outside near-ties, and each turn end matched within a silent run, is described
// there; `outside` gets the chunk and class of each event added, lost or moved one chunk outside
// near-ties.
Fidelity agree(const std::vector<ChunkOutput>& ref, const std::vector<ChunkOutput>& x, const ChainSettings& chain,
               std::size_t from = 0, std::size_t to = std::numeric_limits<std::size_t>::max(),
               std::vector<std::string>* notes = nullptr, const std::string& label = "",
               std::vector<std::pair<std::size_t, int>>* outside = nullptr) {
    const AggregatorParams& agg = chain.aggregator;
    const std::vector<ChainChunk> ref_chain = chain_chunks(ref, agg);
    Fidelity f;
    const std::size_t n = std::min({ref.size(), x.size(), to});
    const auto near_tie = [&](std::size_t k) {
        for (std::size_t j = k > 0 ? k - 1 : 0; j <= k && j < n; ++j) {
            for (int e = kTaken; e <= kEnd; ++e)
                if (out_event_margin(ref, j, agg, e) <= kThresholdTie || out_event_margin(x, j, agg, e) <= kThresholdTie)
                    return true;
        }
        return out_top2_gap(ref[k]) <= kNearTieGap || out_top2_gap(x[k]) <= kNearTieGap;
    };
    const auto min_margin = [&](const std::vector<ChunkOutput>& out, std::size_t j) {
        double m = 1e9;
        for (int e = kTaken; e <= kEnd; ++e) m = std::min(m, out_event_margin(out, j, agg, e));
        return m;
    };
    const auto note = [&](std::size_t k, const char* what) {
        if (outside != nullptr) {
            const int e = is_event(ref[k].chain.decoded) ? ref[k].chain.decoded : x[k].chain.decoded;
            outside->push_back({k, e});
        }
        if (notes == nullptr) return;
        std::string text = label + " chunk " + std::to_string(k) + ": event " + what + " outside near-ties;";
        std::size_t diverged = k;
        while (diverged > from && (ref[diverged].step.raw != x[diverged].step.raw ||
                                   ref[diverged].chain.decoded != x[diverged].chain.decoded || diverged == k))
            --diverged;
        text += " outputs equal up to chunk " + std::to_string(diverged) + ";";
        for (std::size_t j = (k >= 6 ? k - 6 : 0); j < std::min(n, k + 3); ++j)
            text += " [" + std::to_string(j) + " raw " + std::to_string(ref[j].step.raw) + "/" +
                    std::to_string(x[j].step.raw) + " dec " + rule_text(event_name(ref[j].chain.decoded)) + "/" +
                    rule_text(event_name(x[j].chain.decoded)) + " gap " + fmt(out_top2_gap(ref[j])) + "/" +
                    fmt(out_top2_gap(x[j])) + " margin " + fmt(min_margin(ref, j)) + "/" + fmt(min_margin(x, j)) + "]";
        notes->push_back(text);
    };
    std::vector<char> used(n);
    for (std::size_t k = from; k < n; ++k) {
        ++f.chunks;
        f.near_ties += out_top2_gap(ref[k]) <= kNearTieGap;
        if (ref[k].step.raw != x[k].step.raw) {
            ++f.differ;
            f.differ_near += out_top2_gap(ref[k]) <= kNearTieGap;
        }
        f.events_ref += is_event(ref[k].chain.decoded);
        f.events_x += is_event(x[k].chain.decoded);
    }
    for (std::size_t k = from; k < n; ++k) {
        const int e = ref[k].chain.decoded;
        if (!is_event(e)) continue;
        if (x[k].chain.decoded == e && !used[k]) {
            used[k] = 1;
            ++f.matched;
            continue;
        }
        bool found = false;
        for (std::size_t j : {k - 1, k + 1}) {
            if (j < from || j >= n || used[j] || x[j].chain.decoded != e) continue;
            used[j] = 1;
            found = true;
            ++f.matched;
            ++f.moved;
            if (!near_tie(std::min(j, k) + 1) && !near_tie(std::min(j, k))) {
                ++f.bad;
                note(k, "moved");
            }
            break;
        }
        if (found) continue;
        // A turn end within the same silent run, the raw tokens over the move unchanged or logit near-ties.
        const std::size_t reach = silent_run_reach(chain);
        for (std::size_t j = k >= reach ? k - reach : 0; !found && j <= k + reach && j < n; ++j) {
            const std::size_t lo = std::min(j, k), hi = std::max(j, k);
            if (hi == lo || j < from || used[j] || x[j].chain.decoded != kEnd || ref[j].chain.decoded == kEnd ||
                !same_silent_run(ref_chain, k, j, chain))
                continue;
            bool raw_same = true;  // and no other event of either run from lo to hi
            for (std::size_t i = lo; raw_same && i <= hi; ++i)
                raw_same = (ref[i].step.raw == x[i].step.raw || out_top2_gap(ref[i]) <= kNearTieGap ||
                            out_top2_gap(x[i]) <= kNearTieGap) &&
                           (i == j || !is_event(x[i].chain.decoded)) && (i == k || !is_event(ref[i].chain.decoded));
            if (!raw_same) continue;
            used[j] = 1;
            found = true;
            ++f.matched;
            f.silent_run.push_back(hi - lo);
            if (notes != nullptr)
                notes->push_back(label + " chunk " + std::to_string(k) + ": turn end " + (j < k ? "earlier" : "later") +
                                 " by " + std::to_string(hi - lo) + " chunks, at " + std::to_string(j) +
                                 ", within a silent run (reference: " + ref_chain[k].state_machine_rule + ")");
        }
        if (found) continue;
        if (near_tie(k)) ++f.near;  // lost
        else {
            ++f.bad;
            note(k, "lost");
        }
    }
    for (std::size_t k = from; k < n; ++k) {
        if (!is_event(x[k].chain.decoded) || used[k]) continue;
        if (near_tie(k)) ++f.near;  // added
        else {
            ++f.bad;
            note(k, "added");
        }
    }
    return f;
}

// Precision and recall of a run's events against the golden rows' (same event, same chunk or one off).
std::size_t golden_matches(const std::vector<ChunkOutput>& out, const std::vector<json>& rows,
                           std::size_t* golden_events, std::size_t* out_events) {
    const std::size_t n = std::min(out.size(), rows.size());
    std::vector<int> g(n, -1);
    for (std::size_t k = 0; k < n; ++k) {
        const std::string ev = json_rule(rows[k]["event"]);
        for (int e = kTaken; e <= kEnd; ++e)
            if (ev == rule_text(event_name(e))) g[k] = e;
    }
    std::vector<char> used(n);
    std::size_t matched = 0;
    for (std::size_t k = 0; k < n; ++k) {
        *golden_events += g[k] >= 0;
        *out_events += is_event(out[k].chain.decoded);
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (g[k] < 0) continue;
        for (std::size_t j : {k, k - 1, k + 1}) {
            if (j >= n || used[j] || out[j].chain.decoded != g[k]) continue;
            used[j] = 1;
            ++matched;
            break;
        }
    }
    return matched;
}

std::string pct(double part, double whole) { return fmt(whole > 0 ? 100.0 * part / whole : 0.0) + " %"; }

// Two long calls: the golden recordings end to end, in order and reversed, starting from
// recording 0 (`shift` 0) or from another, to kLongChunks chunks (the hard reset at kMaxChunks, no
// soft reset), run with CUDA graphs in steps of two calls, each in steps of its own (`one`), or
// switching between the two (`switching`: runs of 1 to 24 chunks either way, drawn with a fixed
// seed), so that each call's GDN and K/V states pass between steps of one call and steps of two.
constexpr int64_t kLongChunks = kMaxChunks - 10;
enum class LongSteps { two, one, switching };

std::vector<std::vector<ChunkOutput>> long_pair(const Model& model, const std::vector<GoldenCall>& golden, KvDtype dtype,
                                                std::size_t shift, LongSteps steps = LongSteps::two) {
    SessionSettings settings = golden.front().settings;
    settings.chain.hard_reset_chunks = kMaxChunks;
    settings.chain.soft_reset_chunks = kMaxChunks - 1;
    std::array<std::vector<int16_t>, 2> pcm;
    for (int c = 0; c < 2; ++c) {
        while (int64_t(pcm[c].size()) < (kLongChunks + 8) * kChunkSamples) {
            for (std::size_t i = 0; i < golden.size(); i += 2) {  // each recording once
                const std::size_t at = (i + 2 * shift) % golden.size();
                const GoldenCall& g = golden[c == 0 ? at : golden.size() - 1 - at];
                pcm[c].insert(pcm[c].end(), g.pcm.begin(), g.pcm.end());
            }
        }
    }
    at::accelerator::emptyCache();
    LmPool pool = model.lm().new_pool(2, int64_t(kMaxChunks) * kTokensPerChunk, dtype);
    StepGraphs step_graphs(model, pool, 2);
    std::array<LmState, 2> states = {pool_state(pool, 0), pool_state(pool, 1)};
    std::array<std::unique_ptr<Session>, 2> sessions;
    std::vector<std::vector<ChunkOutput>> out(2);
    for (int c = 0; c < 2; ++c) sessions[c] = std::make_unique<Session>(model, settings, states[c]);
    std::mt19937 rng(20261220u + unsigned(shift));
    std::uniform_int_distribution<int> run_length(1, 24);
    bool together = true;
    int64_t run_end = 0;
    for (int64_t fed = 0; int64_t(out[0].size()) < kLongChunks; fed += kChunkSamples) {
        for (int c = 0; c < 2; ++c) sessions[c]->append_pcm16(pcm[c].data() + fed, kChunkSamples);
        if (steps == LongSteps::switching && fed / kChunkSamples >= run_end) {
            together = !together;
            run_end = fed / kChunkSamples + run_length(rng);
        }
        for (;;) {
            std::vector<int> due;
            for (int c = 0; c < 2; ++c)
                if (sessions[c]->due()) due.push_back(c);
            if (due.empty()) break;
            if (steps == LongSteps::one || (steps == LongSteps::switching && !together)) {  // each call in steps of its own
                for (int c : due) {
                    const auto outs = model.run_batch({sessions[c]->begin()}, nullptr, &step_graphs);
                    if (auto r = sessions[c]->finish(outs[0])) out[std::size_t(c)].push_back(*r);
                }
                continue;
            }
            std::vector<StepInput> inputs;
            for (int c : due) inputs.push_back(sessions[c]->begin());
            const auto outs = model.run_batch(inputs, nullptr, &step_graphs);
            for (std::size_t i = 0; i < due.size(); ++i)
                if (auto r = sessions[due[i]]->finish(outs[i])) out[std::size_t(due[i])].push_back(*r);
        }
    }
    return out;
}

// How far a run's aggregator scores drift from a reference run's: per chunk and event class,
// |score - reference score|, the score being the class's probability plus the previous chunk's
// (alone at a call's first chunk), as the aggregator compares with its threshold. After a context
// reset the aggregator may or may not have kept the previous chunk's: the larger of both drifts.
void add_drift(std::vector<double>& drift, const std::vector<ChunkOutput>& ref, const std::vector<ChunkOutput>& x) {
    const std::size_t n = std::min(ref.size(), x.size());
    for (std::size_t k = 0; k < n; ++k) {
        const bool after_reset = k > 0 && ref[k - 1].chain.reset.has_value();
        if (k > 0 && after_reset != x[k - 1].chain.reset.has_value()) continue;  // contexts reset apart
        for (int e = kTaken; e <= kEnd; ++e) {
            const std::size_t i = std::size_t(e);
            const double alone = std::abs(x[k].step.probs[i] - ref[k].step.probs[i]);
            const double summed = k == 0 ? alone
                                         : std::abs(x[k].step.probs[i] + x[k - 1].step.probs[i] -
                                                    ref[k].step.probs[i] - ref[k - 1].step.probs[i]);
            drift.push_back(after_reset ? std::max(alone, summed) : summed);
        }
    }
}

double drift_at(std::vector<double> drift, double q) {
    if (drift.empty()) return 0.0;
    std::sort(drift.begin(), drift.end());
    return drift[std::min(drift.size() - 1, std::size_t(q * double(drift.size())))];
}

std::string drift_text(std::vector<double> drift) {
    if (drift.empty()) return "none";
    std::sort(drift.begin(), drift.end());
    const auto above = drift.end() - std::upper_bound(drift.begin(), drift.end(), kThresholdTie);
    return "max " + fmt(drift.back()) + " (reported), p99.9 " + fmt(drift_at(drift, 0.999)) + ", p99 " +
           fmt(drift_at(drift, 0.99)) + ", p50 " + fmt(drift_at(drift, 0.5)) + "; " + std::to_string(above) + " of " +
           std::to_string(drift.size()) + " above " + fmt(kThresholdTie);
}

// A class's score in each run, chunks k - 6 .. k + 3, against its threshold.
std::string score_trace(const std::vector<const std::vector<ChunkOutput>*>& runs, std::size_t k, int e,
                        const AggregatorParams& agg) {
    double theta = agg.theta;
    for (const auto& [event, t] : agg.label_theta)
        if (event == e) theta = t;
    std::string text = rule_text(event_name(e)) + " score - theta " + fmt(theta) + ", per run:";
    for (std::size_t j = (k >= 6 ? k - 6 : 0); j < k + 4; ++j) {
        text += " [" + std::to_string(j);
        for (const auto* run : runs) {
            if (j >= run->size()) continue;
            const auto& o = *run;
            const bool fresh = j == 0 || o[j - 1].chain.reset.has_value();
            const double score = o[j].step.probs[std::size_t(e)] + (fresh ? 0.0 : o[j - 1].step.probs[std::size_t(e)]);
            text += " " + fmt(score - theta) + (o[j].chain.decoded == e ? "*" : "");
        }
        text += "]";
    }
    return text;
}

void kv_fp8_fidelity(const Model& model, const std::vector<GoldenCall>& golden) {
    const auto in_step = [](int) { return int64_t(0); };
    // The golden calls alone: steps of one call, each call's pool blocks for its own context.
    int64_t blocks = 0;
    for (const GoldenCall& g : golden)
        blocks += kv_blocks_for((int64_t(g.rows.size()) + g.settings.preroll_chunks + 1) * kTokensPerChunk);
    const int n = int(golden.size());
    const auto alone_bf16 =
        batched(model, golden, n, 1, in_step, "fp8 reference, alone", true, KvDtype::BFloat16, blocks, false);
    const auto alone_fp8 = batched(model, golden, n, 1, in_step, "fp8, alone", true, KvDtype::Fp8E4M3, blocks, false);
    // 32 calls in shared steps, staggered.
    std::mt19937 rng(20261219u);
    std::uniform_int_distribution<int64_t> chunks_late(0, 23), within_tick(0, 639);
    std::vector<int64_t> phases;
    for (int c = 0; c < 32; ++c) phases.push_back(chunks_late(rng) * kChunkSamples + within_tick(rng));
    int64_t shared_blocks = 0;
    for (int c = 0; c < 32; ++c) {
        const GoldenCall& g = golden[std::size_t(c) % golden.size()];
        shared_blocks += kv_blocks_for((int64_t(g.rows.size()) + g.settings.preroll_chunks + 1) * kTokensPerChunk);
    }
    const auto staggered = [&](int c) { return phases[std::size_t(c)]; };
    const auto shared_bf16 = batched(model, golden, 32, 32, staggered, "fp8 reference, B=32 staggered", true,
                                     KvDtype::BFloat16, shared_blocks, false);
    const auto shared_fp8 = batched(model, golden, 32, 32, staggered, "fp8, B=32 staggered", true, KvDtype::Fp8E4M3,
                                    shared_blocks, false);
    std::vector<std::vector<ChunkOutput>> long_bf16, long_fp8, long_alone, switch_bf16, switch_fp8;
    for (std::size_t shift : {std::size_t(0), golden.size() / 4}) {
        for (auto& out : long_pair(model, golden, KvDtype::BFloat16, shift)) long_bf16.push_back(std::move(out));
        for (auto& out : long_pair(model, golden, KvDtype::Fp8E4M3, shift)) long_fp8.push_back(std::move(out));
        for (auto& out : long_pair(model, golden, KvDtype::BFloat16, shift, LongSteps::one))
            long_alone.push_back(std::move(out));
        for (auto& out : long_pair(model, golden, KvDtype::BFloat16, shift, LongSteps::switching))
            switch_bf16.push_back(std::move(out));
        for (auto& out : long_pair(model, golden, KvDtype::Fp8E4M3, shift, LongSteps::switching))
            switch_fp8.push_back(std::move(out));
    }

    Fidelity alone, shared, longer, first500, last500;
    std::vector<std::string> notes;
    std::size_t g_events = 0, bf16_events = 0, fp8_events = 0, bf16_matched = 0, fp8_matched = 0, g_events2 = 0;
    for (int c = 0; c < n; ++c) {
        const GoldenCall& g = golden[std::size_t(c)];
        alone.add(agree(alone_bf16[std::size_t(c)], alone_fp8[std::size_t(c)], g.settings.chain, 0,
                        std::numeric_limits<std::size_t>::max(), &notes, "alone " + g.label));
        bf16_matched += golden_matches(alone_bf16[std::size_t(c)], g.rows, &g_events, &bf16_events);
        fp8_matched += golden_matches(alone_fp8[std::size_t(c)], g.rows, &g_events2, &fp8_events);
    }
    for (int c = 0; c < 32; ++c) {
        const GoldenCall& g = golden[std::size_t(c) % golden.size()];
        shared.add(agree(shared_bf16[std::size_t(c)], shared_fp8[std::size_t(c)], g.settings.chain, 0,
                         std::numeric_limits<std::size_t>::max(), &notes, "shared " + g.label));
    }
    const ChainSettings& chain = golden.front().settings.chain;
    const AggregatorParams& agg = chain.aggregator;
    // The same long calls in BF16, each in steps of its own against steps of two: what batching alone
    // changes, the baseline for FP8's changes. And the aggregator scores' drift of either.
    // And the same long calls switching between steps of one and steps of two, against steps of one.
    Fidelity batching, both, switching;
    std::vector<std::string> batching_notes, traces;
    std::vector<double> drift_fp8, drift_batching, drift_both, drift_switch_bf16, drift_switch_fp8;
    for (std::size_t c = 0; c < long_bf16.size(); ++c) {
        std::vector<std::pair<std::size_t, int>> outside_fp8, outside_batching, outside_both, outside_switch_bf16,
            outside_switch_fp8;
        longer.add(agree(long_bf16[c], long_fp8[c], chain, 0, std::numeric_limits<std::size_t>::max(), &notes,
                         "long call " + std::to_string(c), &outside_fp8));
        first500.add(agree(long_bf16[c], long_fp8[c], chain, 0, 500));
        last500.add(agree(long_bf16[c], long_fp8[c], chain, std::size_t(kLongChunks) - 500));
        batching.add(agree(long_bf16[c], long_alone[c], chain, 0, std::numeric_limits<std::size_t>::max(),
                           &batching_notes, "long call " + std::to_string(c) + ", bf16 steps of one", &outside_batching));
        both.add(agree(long_alone[c], long_fp8[c], chain, 0, std::numeric_limits<std::size_t>::max(), &batching_notes,
                       "long call " + std::to_string(c) + ", fp8 steps of two against bf16 alone", &outside_both));
        switching.add(agree(long_alone[c], switch_bf16[c], chain, 0, std::numeric_limits<std::size_t>::max(),
                            &batching_notes, "long call " + std::to_string(c) + ", bf16 switching against bf16 alone",
                            &outside_switch_bf16));
        switching.add(agree(long_alone[c], switch_fp8[c], chain, 0, std::numeric_limits<std::size_t>::max(),
                            &batching_notes, "long call " + std::to_string(c) + ", fp8 switching against bf16 alone",
                            &outside_switch_fp8));
        add_drift(drift_fp8, long_bf16[c], long_fp8[c]);
        add_drift(drift_batching, long_bf16[c], long_alone[c]);
        add_drift(drift_both, long_alone[c], long_fp8[c]);  // FP8 in steps of two against BF16 alone
        add_drift(drift_switch_bf16, long_alone[c], switch_bf16[c]);
        add_drift(drift_switch_fp8, long_alone[c], switch_fp8[c]);
        for (const auto& [which, outside] : {std::pair{"fp8", &outside_fp8}, std::pair{"bf16 steps of one", &outside_batching},
                                             std::pair{"fp8 against bf16 alone", &outside_both},
                                             std::pair{"bf16 switching against bf16 alone", &outside_switch_bf16},
                                             std::pair{"fp8 switching against bf16 alone", &outside_switch_fp8}})
            for (const auto& [k, e] : *outside)
                traces.push_back("long call " + std::to_string(c) + " chunk " + std::to_string(k) + " (" + which +
                                 "), bf16 pairs / fp8 / bf16 alone / bf16 switching / fp8 switching, " +
                                 score_trace({&long_bf16[c], &long_fp8[c], &long_alone[c], &switch_bf16[c], &switch_fp8[c]},
                                             k, e, agg));
    }
    // The drift of either over the golden calls too: FP8 against BF16 alone and in shared steps of
    // 32, and BF16 in shared steps of 32 against alone.
    std::vector<double> drift_fp8_golden, drift_batching_golden;
    for (int c = 0; c < n; ++c) add_drift(drift_fp8_golden, alone_bf16[std::size_t(c)], alone_fp8[std::size_t(c)]);
    for (int c = 0; c < 32; ++c) {
        add_drift(drift_fp8_golden, shared_bf16[std::size_t(c)], shared_fp8[std::size_t(c)]);
        add_drift(drift_batching_golden, alone_bf16[std::size_t(c) % std::size_t(n)], shared_bf16[std::size_t(c)]);
        add_drift(drift_both, alone_bf16[std::size_t(c) % std::size_t(n)], shared_fp8[std::size_t(c)]);
        const GoldenCall& g = golden[std::size_t(c) % golden.size()];
        both.add(agree(alone_bf16[std::size_t(c) % std::size_t(n)], shared_fp8[std::size_t(c)], g.settings.chain, 0,
                       std::numeric_limits<std::size_t>::max(), &batching_notes, "fp8 B=32 against bf16 alone " + g.label));
    }
    const auto moves = [](const Fidelity& f) {
        std::string text;
        for (std::size_t m : f.silent_run) text += (text.empty() ? ": moved " : ", ") + std::to_string(m);
        return text + (text.empty() ? "" : " chunks");
    };
    const auto line = [&moves](const std::string& name, const Fidelity& f) {
        return name + ": " + std::to_string(f.differ) + " of " + std::to_string(f.chunks) + " chunks' top tokens differ (" +
               pct(double(f.differ), double(f.chunks)) + ", " + std::to_string(f.differ_near) + " at near-ties, which are " +
               pct(double(f.near_ties), double(f.chunks)) + " of the chunks); events " +
               std::to_string(f.events_x) + " (bf16 " + std::to_string(f.events_ref) + "), " + std::to_string(f.matched) +
               " matched (" + std::to_string(f.moved) + " one chunk off, " + std::to_string(f.silent_run.size()) +
               " turn ends within a silent run" + moves(f) + "), " + std::to_string(f.near) +
               " added or lost at near-ties, " + std::to_string(f.bad) + " outside them; precision " +
               pct(double(f.matched), double(f.events_x)) + ", recall " + pct(double(f.matched), double(f.events_ref)) +
               " against bf16";
    };
    for (const std::string& n : notes) std::cout << "  " << n << std::endl;
    for (const std::string& n : batching_notes) std::cout << "  " << n << std::endl;
    for (const std::string& t : traces) std::cout << "  " << t << " (* fired)" << std::endl;
    Fidelity gated = alone;
    gated.add(longer);
    std::cout << "  " << line("fp8 K/V, golden calls alone", alone) << std::endl;
    std::cout << "  " << line("fp8 K/V, 32 calls in shared steps", shared) << std::endl;
    std::cout << "  " << line("fp8 K/V, " + std::to_string(long_bf16.size()) + " calls of " + std::to_string(kLongChunks) +
                                      " chunks",
                              longer)
              << std::endl;
    std::cout << "  " << line("bf16 K/V in steps of one against steps of two, " + std::to_string(long_bf16.size()) +
                                      " calls of " + std::to_string(kLongChunks) + " chunks",
                              batching)
              << std::endl;
    std::cout << "  " << line("fp8 K/V in shared steps against bf16 alone, golden calls in steps of 32 and long calls "
                              "in steps of two",
                              both)
              << std::endl;
    std::cout << "  " << line("bf16 and fp8 K/V switching between steps of one and two against bf16 alone, " +
                                      std::to_string(long_bf16.size()) + " calls of " + std::to_string(kLongChunks) +
                                      " chunks",
                              switching)
              << std::endl;
    std::cout << "  aggregator score drift (per chunk and event class), long calls: fp8 against bf16: "
              << drift_text(drift_fp8) << "; bf16 in steps of one against steps of two: " << drift_text(drift_batching)
              << std::endl;
    std::cout << "  aggregator score drift, golden calls: fp8 against bf16 (alone and in shared steps of 32): "
              << drift_text(drift_fp8_golden) << "; bf16 in shared steps of 32 against alone: "
              << drift_text(drift_batching_golden) << std::endl;
    std::cout << "  aggregator score drift, fp8 in shared steps against bf16 alone (golden calls in steps of 32, long "
                 "calls in steps of two): "
              << drift_text(drift_both) << std::endl;
    std::cout << "  aggregator score drift, long calls switching between steps of one and two against bf16 alone: bf16 "
              << drift_text(drift_switch_bf16) << "; fp8 " << drift_text(drift_switch_fp8) << std::endl;
    std::cout << "  long calls, first 500 chunks: " << pct(double(first500.differ), double(first500.chunks))
              << " differ; last 500 chunks: " << pct(double(last500.differ), double(last500.chunks)) << " differ"
              << std::endl;
    std::cout << "  golden events " << g_events << ": bf16 K/V precision " << pct(double(bf16_matched), double(bf16_events))
              << ", recall " << pct(double(bf16_matched), double(g_events)) << "; fp8 K/V precision "
              << pct(double(fp8_matched), double(fp8_events)) << ", recall " << pct(double(fp8_matched), double(g_events))
              << std::endl;
    // The drift's body, per comparison (its largest value is reported above, not gated).
    for (const auto& [name, d] : {std::pair{"fp8 against bf16, long calls", &drift_fp8},
                                  std::pair{"bf16 steps of one against steps of two, long calls", &drift_batching},
                                  std::pair{"fp8 against bf16, golden calls", &drift_fp8_golden},
                                  std::pair{"bf16 B=32 against alone, golden calls", &drift_batching_golden},
                                  std::pair{"fp8 in shared steps against bf16 alone", &drift_both},
                                  std::pair{"bf16 switching steps against bf16 alone, long calls", &drift_switch_bf16},
                                  std::pair{"fp8 switching steps against bf16 alone, long calls", &drift_switch_fp8}}) {
        const double p999 = drift_at(*d, 0.999), p99 = drift_at(*d, 0.99);
        gate(!d->empty() && p999 <= kDriftP999 && p99 <= kDriftP99,
             std::string("aggregator score drift, ") + name + ": p99.9 " + fmt(p999) + " (at most " + fmt(kDriftP999) +
                 "), p99 " + fmt(p99) + " (at most " + fmt(kDriftP99) + ")");
    }
    // The events, strictly: the disagreement, and no event added, lost or moved outside the near-tie
    // classes in any comparison: FP8 against BF16 (alone, in shared steps, in steps of two), BF16 in
    // steps of one against two, FP8 in shared steps against BF16 alone, and BF16 and FP8 switching
    // between steps of one and two against BF16 alone.
    const double rate = double(gated.differ) / double(std::max<std::size_t>(1, gated.chunks));
    const std::size_t outside = gated.bad + shared.bad + batching.bad + both.bad + switching.bad;
    gate(gated.chunks > 0 && rate <= kFp8Disagreement && outside == 0,
         "fp8 K/V against bf16 K/V, golden calls alone and long calls: " + std::to_string(gated.differ) + " of " +
             std::to_string(gated.chunks) + " chunks' top tokens differ (" +
             pct(double(gated.differ), double(gated.chunks)) + ", at most " + pct(kFp8Disagreement, 1.0) + "); " +
             std::to_string(outside) + " events added, lost or moved outside the near-tie classes in any comparison: "
             "fp8 against bf16 alone, in shared steps and in steps of two, bf16 in steps of one against two, fp8 "
             "in shared steps against bf16 alone, and bf16 and fp8 switching between steps of one and two against bf16 "
             "alone");
}

// The reference's cached keys and values at its state snapshots, and how e4m3 holds them: their
// largest magnitudes, the share below e4m3's smallest normal (2^-6) and above its largest (448)
// as they are, and the relative error of the round trip with one scale of 1 and with the
// power-of-two scale per token and head that the fp8 cache uses. Reported.
void kv_scale_report(const std::vector<fs::path>& snapshots) {
    if (snapshots.empty()) return;
    for (const char* kind : {"k", "v"}) {
        double amax = 0, rel_unit = 0, rel_row = 0;
        int64_t values = 0, small = 0, large = 0;
        for (const fs::path& path : snapshots) {
            const Checkpoint st(path.string());
            for (int l = 0; l < kLayers; ++l) {
                if (!is_attention_layer(l)) continue;
                char name[24];
                std::snprintf(name, sizeof name, "layer%02d/%s", l, kind);
                if (!st.has(name)) continue;
                const at::Tensor x = st.tensor(name).to(at::kFloat);  // [1, 4, T, 256]
                const at::Tensor a = x.abs();
                amax = std::max(amax, a.max().item<double>());
                values += x.numel();
                small += at::logical_and(at::gt(a, 0), at::lt(a, std::ldexp(1.0, -6))).sum().item<int64_t>();
                large += at::gt(a, 448.0).sum().item<int64_t>();
                const at::Tensor unit = x.to(at::kFloat8_e4m3fn).to(at::kFloat);
                const at::Tensor row_max = a.amax(-1, true);
                at::Tensor sc = at::exp2(at::ceil(at::log2(at::clamp_min(at::div(row_max, 448.0), std::ldexp(1.0, -126)))));
                sc = at::where(at::gt(row_max, at::mul(sc, 448.0)), at::mul(sc, 2.0), sc);
                const at::Tensor row = at::mul(at::div(x, sc).to(at::kFloat8_e4m3fn).to(at::kFloat), sc);
                const double norm = x.norm().item<double>();
                rel_unit = std::max(rel_unit, (unit - x).norm().item<double>() / norm);
                rel_row = std::max(rel_row, (row - x).norm().item<double>() / norm);
            }
        }
        std::cout << "  cached " << (std::string(kind) == "k" ? "keys" : "values") << " at " << snapshots.size()
                  << " snapshots: max |x| " << fmt(amax) << ", " << pct(double(small), double(values))
                  << " below 2^-6 and " << pct(double(large), double(values))
                  << " above 448 as they are; e4m3 round trip, worst layer rel L2: scale 1 " << fmt(rel_unit)
                  << ", per-token power of two " << fmt(rel_row) << std::endl;
    }
}

// A call started from the shared preroll state against the same call running its preroll, both
// alone in their steps: the slot state where the start state ends (the started slot held other
// values before), then the first 50 session chunks and the states after them, bit for bit. A
// session with another preroll length computes its own preroll.
void preroll_start_check(const Model& model, const GoldenCall& g) {
    constexpr std::size_t kCompared = 50;
    const SessionSettings& settings = g.settings;
    const int64_t preroll = settings.preroll_chunks, hard = settings.chain.hard_reset_chunks;
    const auto start = Session::preroll_start(model, settings);
    if (start == nullptr || start->chunks != preroll - 1) {
        gate(false, "preroll start " + g.label + ": no start state of " + std::to_string(preroll - 1) + " chunks");
        return;
    }
    LmPool pool = model.lm().new_pool(4, hard * kTokensPerChunk);
    fill_pool(pool, 1.5);  // the start must replace whatever the slot held
    LmState alone_state = pool_state(pool, 0), started_state = pool_state(pool, 1);
    for (auto* group : {&alone_state.conv, &alone_state.rec})
        for (at::Tensor& t : *group) t.zero_();
    Session alone(model, settings, alone_state), started(model, settings, started_state, start.get());
    while (alone.due()) (void)alone.step();
    const int64_t tokens = start->chunks * kTokensPerChunk;
    const bool same_start = !started.due() && alone.engine_chunk() == start->chunks &&
                            started.engine_chunk() == start->chunks && alone.preroll_tokens() == started.preroll_tokens() &&
                            same_state(alone_state, started_state, tokens);
    // The call's audio up to each chunk's end, `playing` sent before the piece that completes it.
    std::vector<ChunkOutput> a, b;
    std::size_t fed = 0;
    for (int64_t chunk = 0; b.size() < kCompared && fed < g.pcm.size(); ++chunk) {
        const std::size_t end = std::min<std::size_t>(g.pcm.size(), std::size_t(chunk_available_at_samples(chunk)));
        const bool playing = std::size_t(chunk) < g.playing.size() && g.playing[std::size_t(chunk)];
        for (Session* s : {&alone, &started}) {
            s->set_playing(playing);
            s->append_pcm16(g.pcm.data() + fed, end - fed);
        }
        fed = end;
        while (alone.due())
            if (auto r = alone.step()) a.push_back(*r);
        while (started.due())
            if (auto r = started.step()) b.push_back(*r);
    }
    int differ = 0;
    for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) differ += !same_output(a[k], b[k]);
    const bool same_after = same_state(alone_state, started_state, alone_state.length);
    // Settings the start does not fit (another preroll length, another initial state): a session
    // given the start runs its own preroll, as one given none does. The two give the same outputs
    // and states over the call's first chunks; a wrongly used start would not.
    constexpr std::size_t kOwnChunks = 10;
    const auto computes_own = [&](const SessionSettings& other) {
        LmState with_state = pool_state(pool, 2), without_state = pool_state(pool, 3);
        struct Release {  // the slots' K/V blocks go back for the next check
            LmState& a;
            LmState& b;
            ~Release() {
                release_kv(a);
                release_kv(b);
            }
        } release{with_state, without_state};
        for (auto* group : {&without_state.conv, &without_state.rec})
            for (at::Tensor& t : *group) t.zero_();
        Session with(model, other, with_state, start.get()), without(model, other, without_state);
        // A session that ran or copied nothing yet: a used start would show here.
        if (with.engine_chunk() != 0 || with_state.length != 0 || !with.preroll_tokens().empty()) return false;
        std::vector<ChunkOutput> x, y;
        std::size_t at = 0;
        for (int64_t chunk = 0; y.size() < kOwnChunks && at < g.pcm.size(); ++chunk) {
            const std::size_t end = std::min<std::size_t>(g.pcm.size(), std::size_t(chunk_available_at_samples(chunk)));
            for (Session* s : {&with, &without}) s->append_pcm16(g.pcm.data() + at, end - at);
            at = end;
            while (with.due())
                if (auto r = with.step()) x.push_back(*r);
            while (without.due())
                if (auto r = without.step()) y.push_back(*r);
        }
        bool same = y.size() >= kOwnChunks && x.size() == y.size() && with.preroll_tokens() == without.preroll_tokens() &&
                    same_state(with_state, without_state, without_state.length);
        for (std::size_t k = 0; same && k < x.size(); ++k) same = same_output(x[k], y[k]);
        return same;
    };
    const auto checked = [&](const SessionSettings& other) {
        try {
            return computes_own(other);
        } catch (const std::exception& e) {
            std::cerr << "preroll start fallback: " << e.what() << '\n';
            return false;
        }
    };
    bool fallback = true;
    if (preroll + 1 < hard) {
        SessionSettings longer = settings;
        longer.preroll_chunks = int(preroll + 1);
        fallback = checked(longer);
    }
    SessionSettings other_start = settings;
    other_start.chain.initial_state = settings.chain.initial_state == kSilent ? kSpeak : kSilent;
    fallback = fallback && checked(other_start);
    gate(same_start && b.size() >= kCompared && a.size() == b.size() && differ == 0 && same_after && fallback,
         "preroll start " + g.label + ": " + std::to_string(start->chunks) + " of " + std::to_string(preroll) +
             " preroll chunks from the start state; slot state " + (same_start ? "equal" : "DIFFERS") +
             " (GDN states, K/V of " + std::to_string(tokens) + " tokens); first " + std::to_string(b.size()) +
             " chunks: " + std::to_string(differ) + " differ, states after them " +
             (same_after ? "equal" : "DIFFER") + "; another preroll length and another initial state " +
             (fallback ? "compute their own (" + std::to_string(kOwnChunks) + " chunks equal to a call without the start)"
                       : "DIFFER from a call without the start"));
}

// K/V block accounting of calls sharing a pool: two slots, three blocks, contexts of up to 80
// chunks (the quiet reset from 72). A context takes its second block at its 65th chunk and gives it
// back at its reset, keeping the first; a call whose context needs a block when none is free gets
// KvPoolEmpty, its context unchanged, and the other call goes on; CUDA graph capture gives back
// the blocks of its dry passes.
void kv_block_accounting(const Model& model, const GoldenCall& g) {
    SessionSettings settings = g.settings;
    settings.chain.soft_reset_chunks = 72;
    settings.chain.hard_reset_chunks = 80;
    std::vector<int16_t> pcm;
    while (pcm.size() < std::size_t(kSampleRate) * 120) pcm.insert(pcm.end(), g.pcm.begin(), g.pcm.end());
    LmPool pool = model.lm().new_pool(2, int64_t(80) * kTokensPerChunk, KvDtype::BFloat16, 3);
    const KvBlockList& list = *pool.free_blocks;
    LmState a = pool_state(pool, 0), b = pool_state(pool, 1);
    const OnExit release([&] {
        release_kv(a);
        release_kv(b);
    });
    struct Feed {
        Session& session;
        std::size_t at = 0;
        int64_t chunk = 0;
    };
    // The audio of the next session chunk, then every due step.
    const auto next = [&](Feed& f) {
        const std::size_t end = std::min(pcm.size(), std::size_t(chunk_available_at_samples(f.chunk++)));
        f.session.append_pcm16(pcm.data() + f.at, end - f.at);
        f.at = end;
        std::vector<ChunkOutput> out;
        while (f.session.due())
            if (auto r = f.session.step()) out.push_back(*r);
        return out;
    };
    Session first(model, settings, a), second(model, settings, b);
    Feed fa{first}, fb{second};
    std::size_t most = 0;
    bool reset = false, kept_first = false;
    for (int i = 0; i < 200 && !reset; ++i) {
        for (const ChunkOutput& r : next(fa)) {
            most = std::max(most, a.blocks.size());
            if (r.chain.reset && !reset) {
                reset = true;
                kept_first = a.blocks.size() == 1 && list.free() == 2;
            }
        }
    }
    gate(reset && most == 2 && kept_first,
         "K/V blocks: a context takes its second block past 64 chunks and gives it back at its reset, keeping the "
         "first (most " + std::to_string(most) + ", " + std::to_string(list.free()) + " of 3 free after the reset)");
    // The second call takes the last free block, then the first call's new context needs one.
    for (int i = 0; i < 200 && b.blocks.size() < 2; ++i) (void)next(fb);
    const bool second_grew = b.blocks.size() == 2 && list.free() == 0;
    bool full = false;
    int64_t length = -1;
    for (int i = 0; i < 200 && !full; ++i) {
        try {
            (void)next(fa);
        } catch (const KvPoolEmpty&) {
            full = true;
            length = a.length;
        }
    }
    bool second_reset = false;
    for (int i = 0; i < 200 && !second_reset; ++i)
        for (const ChunkOutput& r : next(fb)) second_reset = second_reset || r.chain.reset;
    gate(second_grew && full && length == kKvBlockTokens && a.blocks.size() == 1 && second_reset &&
             b.blocks.size() == 1 && list.free() == 1,
         "K/V blocks: a call whose context needs a block when none is free gets KvPoolEmpty at 64 chunks, holding "
         "its first block; the other call goes on to its reset");
    release_kv(a);
    release_kv(b);
    const bool all_back = list.free() == 3;
    LmPool graph_pool = model.lm().new_pool(4, 16 * kTokensPerChunk);
    bool graphs_back = false;
    {
        StepGraphs graphs(model, graph_pool, 4);
        graphs_back = graph_pool.free_blocks->free() == graph_pool.blocks;
    }
    gate(all_back && graphs_back, "K/V blocks: every block free once the calls end and after a CUDA graph capture");
}

// Reported, not gated: the device memory that steps of up to N calls keep on one stream, as the
// server's warm-up leaves it: continuing and fresh steps of N .. 1 calls, eagerly; and with CUDA
// graphs, captured first, their eager pass's cache released, then the same steps through them
// (whose eager work then takes the graphs' memory).
void graph_memory(const Model& model) {
    const auto reserved = [&] {
        return int64_t(at::accelerator::getDeviceStats(model.device().index()).reserved_bytes[0].current);
    };
    const ModelConfig& c = model.config();
    const std::array<int64_t, kTokensPerChunk> ids = {c.turn_slot, c.audio_start, c.audio_pad, c.audio_pad,
                                                      c.audio_pad, c.audio_pad, c.audio_end, c.idle};
    for (int most : {1, 2, 4, 8, 16, 32}) {
        LmPool pool = model.lm().new_pool(most, 16 * kTokensPerChunk);
        std::vector<LmState> states;
        for (int r = 0; r < most; ++r) states.push_back(pool_state(pool, r));
        const auto steps = [&](StepGraphs* graphs) {
            for (int batch = most; batch >= 1; --batch) {
                for (int64_t length : {int64_t(kTokensPerChunk), int64_t(0)}) {
                    std::vector<StepInput> in;
                    for (int r = 0; r < batch; ++r) {
                        states[std::size_t(r)].length = length;
                        in.push_back(StepInput{at::zeros({kMels, kWindowFrames}), ids, &states[std::size_t(r)]});
                    }
                    (void)model.run_batch(in, nullptr, graphs);
                }
            }
        };
        at::accelerator::emptyCache();
        int64_t base = reserved();
        steps(nullptr);
        const int64_t eager = reserved() - base;
        for (LmState& s : states) release_kv(s);  // the capture's dry pass takes a block a call
        at::accelerator::emptyCache();
        base = reserved();
        int64_t graphs = 0;
        {
            StepGraphs g(model, pool, most);
            at::accelerator::emptyCache();
            steps(&g);
            graphs = reserved() - base;
        }
        at::accelerator::emptyCache();
        std::cout << "  memory, steps of up to " << most << " calls: eager " << (eager >> 20) << " MiB, with "
                  << "CUDA graphs " << (graphs >> 20) << " MiB" << std::endl;
    }
}

// CUDA graph replay against the eager step at every batch size 1..32: the same inputs from the
// same contexts give the same logits, probabilities, GDN states and K/V, bit for bit. The
// contexts hold 1 to 6 chunks, so a step's attention cores see other lengths; a step with a fresh
// context replays the encoder only, and must match too.
void graph_sweep(const Model& model) {
    constexpr int kMax = 32;
    at::accelerator::emptyCache();
    LmPool pool = model.lm().new_pool(kMax, 64 * kTokensPerChunk);
    const auto t0 = std::chrono::steady_clock::now();
    StepGraphs graphs(model, pool, kMax);
    const double capture_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<LmState> states;
    for (int r = 0; r < kMax; ++r) states.push_back(pool_state(pool, r));
    const ModelConfig& c = model.config();
    at::manual_seed(20261218);
    const auto input = [&](int r) {
        LmState& s = states[std::size_t(r)];
        return StepInput{at::randn({kMels, kWindowFrames}),
                         {s.length == 0 ? c.turn_ids[kSilent] : c.turn_slot, c.audio_start, c.audio_pad, c.audio_pad,
                          c.audio_pad, c.audio_pad, c.audio_end, r % 2 ? c.playing : c.idle},
                         &s};
    };
    for (int r = 0; r < kMax; ++r) {
        states[std::size_t(r)].length = 0;
        for (int k = 0; k <= r % 6; ++k) (void)model.run_batch({input(r)});
    }
    std::vector<at::Tensor*> tensors;
    for (auto* group : {&pool.conv, &pool.rec, &pool.k, &pool.v})
        for (at::Tensor& t : *group) tensors.push_back(&t);
    const auto save = [&] {
        std::vector<at::Tensor> copy;
        for (at::Tensor* t : tensors) copy.push_back(t->clone());
        return copy;
    };
    const auto restore = [&](const std::vector<at::Tensor>& copy) {
        for (std::size_t i = 0; i < tensors.size(); ++i) tensors[i]->copy_(copy[i]);
    };
    // One step eagerly, then again from the same contexts with the graphs: equal outputs and states.
    const auto same_step = [&](const std::vector<StepInput>& in) {
        std::vector<int64_t> lengths;
        for (const StepInput& x : in) lengths.push_back(x.state->length);
        const auto before = save();
        const auto eager = model.run_batch(in);
        const auto eager_state = save();
        std::vector<int64_t> eager_lengths;
        for (const StepInput& x : in) eager_lengths.push_back(x.state->length);
        restore(before);
        for (std::size_t i = 0; i < in.size(); ++i) in[i].state->length = lengths[i];
        const auto replay = model.run_batch(in, nullptr, &graphs);
        bool same = eager.size() == replay.size();
        for (std::size_t i = 0; same && i < eager.size(); ++i) {
            same = eager[i].logits == replay[i].logits && eager[i].probs == replay[i].probs &&
                   eager[i].raw == replay[i].raw && in[i].state->length == eager_lengths[i];
        }
        for (std::size_t i = 0; same && i < tensors.size(); ++i) same = at::equal(*tensors[i], eager_state[i]);
        return same;
    };
    int differ = 0, uncovered = 0;
    for (int batch = 1; batch <= kMax; ++batch) {
        std::vector<StepInput> in;
        for (int r = 0; r < batch; ++r) in.push_back(input(r));
        uncovered += !graphs.covers(in);
        differ += !same_step(in);
    }
    // A step with a fresh context among continuing ones.
    std::vector<StepInput> in;
    states[2].length = 0;
    for (int r = 0; r < 5; ++r) in.push_back(input(r));
    const bool fresh = !graphs.covers(in) && graphs.has_encoder(5) && same_step(in);
    gate(differ == 0 && uncovered == 0 && fresh,
         "CUDA graphs: replay equals the eager step at 1.." + std::to_string(kMax) + " calls (outputs, GDN states, " +
             "K/V bit for bit): " + std::to_string(differ) + " sizes differ, " + std::to_string(uncovered) +
             " not covered; a step with a fresh context (encoder replayed) " + (fresh ? "equal" : "DIFFERS") +
             "; capture of 1.." + std::to_string(kMax) + " calls took " + fmt(capture_s) + " s");
}

void fixture(const Model& model, const fs::path& model_dir, const std::string& name, const json& input,
             const std::vector<int16_t>& pcm) {
    const auto it = kFixtures.find(name);
    if (it == kFixtures.end() || !fs::exists(model_dir / "examples" / it->second)) return;
    const auto rows = read_jsonl(model_dir / "examples" / it->second);
    const auto out = run_call(model, settings_for(model, input, false, 0.0), pcm, playing_chunks(input), 7u, nullptr);
    int mismatch = 0;
    double max_prob = 0, max_logit = 0;
    for (std::size_t k = 0; k < std::min(out.size(), rows.size()); ++k) {
        const ChunkOutput& r = out[k];
        const json& g = rows[k];
        char t_end[32];
        std::snprintf(t_end, sizeof t_end, "%.2f", (r.chunk + 1) * 0.32);
        const bool same = r.chunk == g["chunk"].get<int64_t>() && r.ctx_chunk == g["ctx_chunk"].get<int64_t>() &&
                          (r.playing ? "<|asst_playing|>" : "<|asst_idle|>") == g["state"].get<std::string>() &&
                          kTurnNames[r.chain.raw] == g["raw"].get<std::string>() &&
                          kTurnNames[r.chain.aggregated] == g["aggregated"].get<std::string>() &&
                          kTurnNames[r.chain.decoded] == g["decoded"].get<std::string>() &&
                          rule_text(r.chain.aggregator_rule) == json_rule(g["aggregator_rule"]) &&
                          rule_text(r.chain.state_machine_rule) == json_rule(g["state_machine_rule"]) &&
                          (!g.contains("engine_chunk") || r.engine_chunk == g["engine_chunk"].get<int64_t>()) &&
                          (!g.contains("reset_reason") ||
                           rule_text(r.chain.reset ? r.chain.reset->reason : nullptr) == json_rule(g["reset_reason"])) &&
                          std::abs(std::strtod(t_end, nullptr) - g["t_end_s"].get<double>()) <= 1e-6;
        mismatch += !same;
        for (int i = 0; i < kTurnClasses; ++i) {
            max_prob = std::max(max_prob, std::abs(r.step.probs[i] - g["probs"][kTurnNames[i]].get<double>()));
            max_logit = std::max(max_logit, std::abs(r.step.logits[i] - g["logits"][kTurnNames[i]].get<double>()));
        }
    }
    gate(out.size() == rows.size() && mismatch == 0 && max_prob <= kFixtureProb && max_logit <= kFixtureLogit,
         "fixture " + it->second + ": " + std::to_string(rows.size()) + " rows, " + std::to_string(mismatch) +
             " differ; probs max " + fmt(max_prob) + ", logits max " + fmt(max_logit));
}

}  // namespace

int main() {
    silent_run_rule_check();
    if (failures > 0) return 1;
    const char* golden_env = std::getenv("SUROGATE_TURNS_GOLDEN");
    const char* model_env = std::getenv("SUROGATE_TURNS_MODEL");
    const char* device_env = std::getenv("SUROGATE_TURNS_DEVICE");
    if (golden_env == nullptr || model_env == nullptr || !fs::exists(fs::path(golden_env) / "manifest.json") ||
        !fs::exists(fs::path(model_env) / "config.json")) {
        std::cout << "SUROGATE_TURNS_GOLDEN / SUROGATE_TURNS_MODEL not set: skipped\n";
        return 77;
    }
    const fs::path golden = golden_env, model_dir = model_env;
    try {
        at::Device device = at::kCPU;
        try {
            device = select_device(device_env != nullptr ? device_env : "0");
        } catch (const std::exception& e) {
            std::cout << "no CUDA: " << e.what() << "; skipped\n";
            return 77;
        }
        at::set_num_threads(2);
        // Every step on a stream of its own: CUDA graphs are captured on a non-default stream.
        const c10::Stream stream = c10::impl::VirtualGuardImpl(device.type()).getStreamFromGlobalPool(device);
        c10::StreamGuard on_stream(stream);
        // Diagnostics: SUROGATE_TURNS_CUDNN=benchmark|deterministic|off|limit<N> changes the cuDNN
        // settings after the server's own (pin_numerics); SUROGATE_TURNS_ONLY=<input> runs one input;
        // SUROGATE_TURNS_FP8_ONLY=1 runs, after the golden calls, only the FP8 K/V fidelity stage.
        const bool fp8_only = std::getenv("SUROGATE_TURNS_FP8_ONLY") != nullptr;
        const std::string cudnn = std::getenv("SUROGATE_TURNS_CUDNN") ? std::getenv("SUROGATE_TURNS_CUDNN") : "";
        const std::string only = std::getenv("SUROGATE_TURNS_ONLY") ? std::getenv("SUROGATE_TURNS_ONLY") : "";
        const auto t0 = std::chrono::steady_clock::now();
        const Model model(model_dir.string(), device);
        std::cout << "model loaded: " << fmt(model.weight_bytes() / 1e9) << " GB of weights in "
                  << fmt(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) << " s"
                  << std::endl;
        c10::InferenceMode guard;
        if (cudnn == "benchmark" || cudnn.rfind("limit", 0) == 0) at::globalContext().setBenchmarkCuDNN(true);
        if (cudnn == "deterministic") at::globalContext().setDeterministicCuDNN(true);
        if (cudnn == "off") at::globalContext().setUserEnabledCuDNN(false);
        if (cudnn.rfind("limit", 0) == 0) at::globalContext().setBenchmarkLimitCuDNN(std::stoi(cudnn.substr(5)));
        if (!cudnn.empty()) std::cout << "cuDNN setting: " << cudnn << std::endl;
        const json manifest = read_json(golden / "manifest.json");
        const std::string golden_torch = manifest.at("versions").at("torch").get<std::string>();
        same_torch = golden_torch.rfind(std::string(TORCH_VERSION) + "+", 0) == 0 || golden_torch == TORCH_VERSION;
        std::cout << "golden data: torch " << golden_torch << ", " << manifest["versions"].value("gpu", "?")
                  << "; this build: torch " << TORCH_VERSION
                  << (same_torch ? " (same release: bit-exact gates)" : " (another release: tolerance gates)")
                  << std::endl;
        const double eager = manifest.value("wrapper_eager_theta", 0.8);
        const Checkpoint statics((golden / "static.safetensors").string());
        const at::Tensor inv = LanguageModel::inv_freq(device).to(at::kCPU);
        gate(at::equal(inv, statics.tensor("lm_inv_freq")),
             "LM inv_freq exact (max abs " + fmt(compare(inv, statics.tensor("lm_inv_freq")).max_abs) + ")");
        // The port follows the reference's torch code paths; optional kernel packages would replace them.
        std::string kernels;
        for (const char* package : {"fla", "causal_conv1d", "flash_attn", "flash_attn_interface"}) {
            if (manifest["versions"]["packages_present"].value(package, true)) kernels += std::string(" ") + package;
        }
        gate(kernels.empty(), "golden data from the torch code paths" +
                                  (kernels.empty() ? std::string() : ": the reference image had" + kernels));
        // Token ids: the engine reads them from config.json, the reference from its tokenizer.
        {
            const ModelConfig& c = model.config();
            const auto ids = [](const at::Tensor& t) {
                const at::Tensor l = t.to(at::kLong).contiguous();
                return std::vector<int64_t>(l.data_ptr<int64_t>(), l.data_ptr<int64_t>() + l.numel());
            };
            const std::vector<int64_t> turn(c.turn_ids.begin(), c.turn_ids.end());
            const std::vector<int64_t> body = {c.audio_start, c.audio_pad, c.audio_pad, c.audio_pad, c.audio_pad,
                                               c.audio_end};
            const std::vector<int64_t> state = {c.idle, c.playing}, slot = {c.turn_slot};
            gate(ids(statics.tensor("turn_ids")) == turn && ids(statics.tensor("body_ids")) == body &&
                     ids(statics.tensor("state_ids")) == state && ids(statics.tensor("turn_slot_id")) == slot,
                 "token ids equal the reference tokenizer's (turn, audio body, state, turn slot)");
        }

        std::vector<double> step_ms;
        std::vector<GoldenCall> golden_calls;
        std::vector<fs::path> kv_snapshots;  // the gating pass's state snapshots
        for (const char* pass : {"sdpa", "default"}) {
            const bool gating = std::string(pass) == "sdpa" || !fs::exists(golden / "sdpa");
            const int failures_before = failures;
            if (!fs::exists(golden / pass)) continue;
            std::cout << "== pass " << pass << (gating ? " (gates)" : " (reported)") << std::endl;
            for (const auto& [name, input] : manifest.at("inputs").items()) {
                if (!only.empty() && name != only) continue;
                const fs::path dir = golden / pass / (name + "__released");
                if (!fs::exists(dir / "tensors.safetensors")) continue;
                const Checkpoint tensors((dir / "tensors.safetensors").string());
                const json chunks = read_json(dir / "chunks.json");
                const at::Tensor mel = tensors.tensor("mel");
                const int64_t n = mel.size(0);

                // Encoder: the 4 kept rows of every chunk; the stages of the selected chunks.
                double enc_rel = 0, enc_cos = 1;
                std::map<std::string, double> stage_rel;
                for (int64_t ec = 0; ec < n; ++ec) {
                    char sel[16];
                    std::snprintf(sel, sizeof sel, "/ec%04lld", (long long)ec);
                    const bool selected = tensors.has(std::string("enc_out") + sel);
                    EncoderTrace trace;
                    const at::Tensor rows = model.encoder().forward(mel[ec], selected ? &trace : nullptr);
                    const Stat s = compare(rows.slice(0, kEncFirstRow, kEncFirstRow + kAudioSlots),
                                           tensors.tensor("enc_sel")[ec]);
                    enc_rel = std::max(enc_rel, s.rel_l2);
                    enc_cos = std::min(enc_cos, s.cosine);
                    for (const auto& [stage, t] : trace.tensors) {
                        const std::string key = stage + sel;
                        if (tensors.has(key)) {
                            stage_rel[stage] = std::max(stage_rel[stage], compare(t, tensors.tensor(key)).rel_l2);
                        }
                    }
                }
                std::string stages;
                for (const auto& [stage, v] : stage_rel) stages += " " + stage + " " + fmt(v);
                std::cout << "  encoder stages " << name << " (rel L2, selected chunks):" << stages << std::endl;
                // The same stages from golden inputs part way: which part of the stack the drift comes from.
                for (const auto& [start_name, first] : {std::pair<std::string, int>{"enc_conv_out", 0},
                                                        {"enc_layer00", 1}, {"enc_layer15", 16}, {"enc_layer31", 32}}) {
                    std::map<std::string, double> rel;
                    for (int64_t ec = 0; ec < n; ++ec) {
                        char sel[16];
                        std::snprintf(sel, sizeof sel, "/ec%04lld", (long long)ec);
                        if (!tensors.has(start_name + sel)) continue;
                        EncoderTrace trace;
                        const at::Tensor start = tensors.tensor(start_name + sel, device).reshape({kEncRows, kEncDim});
                        (void)model.encoder().transformer(start, first, &trace);
                        for (const auto& [stage, t] : trace.tensors) {
                            if (tensors.has(stage + sel)) {
                                rel[stage] = std::max(rel[stage], compare(t, tensors.tensor(stage + sel)).rel_l2);
                            }
                        }
                    }
                    std::string line;
                    for (const auto& [stage, v] : rel) line += " " + stage + " " + fmt(v);
                    std::cout << "    from golden " << start_name << ":" << line << std::endl;
                }
                gate(enc_rel <= kEncRelL2 && enc_cos >= kEncCos && (!same_torch || enc_rel == 0), "encoder " + name + ": " + std::to_string(n) +
                                                                     " chunks, rel L2 max " + fmt(enc_rel) +
                                                                     ", cosine min " + fmt(enc_cos));

                // State snapshots of the reference (KV, and GDN state when the dump holds it).
                std::map<int64_t, fs::path> snapshots;
                for (const auto& entry : fs::directory_iterator(dir)) {
                    const std::string f = entry.path().filename().string();
                    if (f.rfind("state_ec", 0) == 0) snapshots[std::stoll(f.substr(8, 4))] = entry.path();
                    if (f.rfind("state_ec", 0) == 0 && gating) kv_snapshots.push_back(entry.path());
                }
                struct GdnCopy {
                    std::vector<at::Tensor> conv, rec;
                };
                std::map<int64_t, GdnCopy> gdn_at;

                // LM streamed on the golden embeddings; every layer at the selected chunks.
                {
                    LmState state = model.lm().new_state(int64_t(kMaxChunks) * kTokensPerChunk);
                    double max_logit = 0, max_prob = 0, norm_rel = 0, layer_rel = 0, kv_abs = 0;
                    double gdn_rel = 0, gdn_abs = 0;
                    int layers_compared = 0, gdn_compared = 0;
                    bool positions_ok = true;
                    int64_t ctx_start = 0;
                    for (int64_t ec = 0; ec < n; ++ec) {
                        const json& meta = chunks.at(ec);
                        if (meta["ctx_start_chunk"].get<int64_t>() != ctx_start) {
                            ctx_start = meta["ctx_start_chunk"].get<int64_t>();
                            state.length = 0;
                        }
                        positions_ok = positions_ok && state.length == meta["pos0"].get<int64_t>();
                        LmTrace trace;
                        const at::Tensor embeds = tensors.tensor("lm_in")[ec].to(device).unsqueeze(0);
                        const at::Tensor logits = model.lm().step(embeds, state, &trace);
                        const at::Tensor probs = at::softmax(logits, 0).to(at::kCPU);
                        const at::Tensor want = tensors.tensor("turn_logits")[ec];
                        max_logit = std::max(max_logit, compare(logits, want).max_abs);
                        for (int i = 0; i < kTurnClasses; ++i) {
                            max_prob = std::max(max_prob, std::abs(round5(probs[i].item<double>()) -
                                                                   meta["probs"][i].get<double>()));
                        }
                        norm_rel = std::max(norm_rel, compare(trace.tensors["lm_norm"][kTokensPerChunk - 1],
                                                              tensors.tensor("lm_norm_last")[ec]).rel_l2);
                        char sel[16];
                        std::snprintf(sel, sizeof sel, "/ec%04lld", (long long)ec);
                        for (const auto& [stage, t] : trace.tensors) {
                            if (!tensors.has(stage + sel)) continue;
                            layer_rel = std::max(layer_rel, compare(t, tensors.tensor(stage + sel)).rel_l2);
                            ++layers_compared;
                        }
                        if (const auto snap = snapshots.find(ec); snap != snapshots.end()) {
                            const Checkpoint st(snap->second.string());
                            for (int l = 0, att = 0, lin = 0; l < kLayers; ++l) {
                                char p[16];
                                std::snprintf(p, sizeof p, "layer%02d/", l);
                                if (!is_attention_layer(l)) {
                                    for (const char* part : {"conv", "rec"}) {
                                        if (!st.has(std::string(p) + part)) continue;
                                        const at::Tensor& mine = std::string(part) == "conv" ? state.conv[lin] : state.rec[lin];
                                        const Stat s = compare(mine, st.tensor(std::string(p) + part));
                                        gdn_rel = std::max(gdn_rel, s.rel_l2);
                                        gdn_abs = std::max(gdn_abs, s.max_abs);
                                        ++gdn_compared;
                                    }
                                    ++lin;
                                    continue;
                                }
                                const at::Tensor k = st.tensor(std::string(p) + "k");
                                kv_abs = std::max(kv_abs, compare(read_kv(state, att, false, state.length).unsqueeze(0).cpu(), k).max_abs);
                                kv_abs = std::max(kv_abs, compare(read_kv(state, att, true, state.length).unsqueeze(0).cpu(),
                                                                  st.tensor(std::string(p) + "v")).max_abs);
                                ++att;
                            }
                            GdnCopy copy;
                            for (std::size_t i = 0; i < state.conv.size(); ++i) {
                                copy.conv.push_back(state.conv[i].clone());
                                copy.rec.push_back(state.rec[i].clone());
                            }
                            gdn_at[ec] = std::move(copy);
                        }
                    }
                    gate(positions_ok, "LM positions " + name + " follow pos0 (" + std::to_string(n) + " chunks)");
                    gate(max_logit <= kStreamLogit && max_prob <= kStreamProb && norm_rel <= kStepRelL2 &&
                             (!same_torch || (max_logit == 0 && max_prob == 0 && norm_rel == 0)),
                         "LM streamed " + name + ": logits max " + fmt(max_logit) + ", probs max " + fmt(max_prob) +
                             ", final norm rel L2 max " + fmt(norm_rel));
                    gate(layers_compared > 0 && layer_rel <= kStepRelL2 && (!same_torch || layer_rel == 0),
                         "LM layers " + name + ": " + std::to_string(layers_compared) +
                             " layer outputs at the selected chunks, rel L2 max " + fmt(layer_rel));
                    if (!snapshots.empty()) {
                        gate(kv_abs <= 0.0, "LM KV " + name + " at the snapshot chunks: max abs " + fmt(kv_abs));
                    }
                    if (gdn_compared > 0) {
                        gate(gdn_rel <= kStepRelL2 && (!same_torch || gdn_abs == 0),
                             "LM DeltaNet states " + name + " at the snapshot chunks: " + std::to_string(gdn_compared) +
                                 " tensors, rel L2 max " + fmt(gdn_rel) + ", max abs " + fmt(gdn_abs));
                    }
                }

                // LM single step from the state snapshot: its KV, and its GDN state when the dump holds
                // it (older dumps hold KV only; then the GDN state is the streamed run's at that chunk).
                for (const auto& [snap, path] : snapshots) {
                    const int64_t ec = snap + 1;
                    const Checkpoint st(path.string());
                    LmState state = model.lm().new_state(int64_t(kMaxChunks) * kTokensPerChunk);
                    int lin = 0, att = 0;
                    bool golden_gdn = true;
                    for (int l = 0; l < kLayers; ++l) {
                        char p[16];
                        std::snprintf(p, sizeof p, "layer%02d/", l);
                        if (is_attention_layer(l)) {
                            const at::Tensor k = st.tensor(std::string(p) + "k", device);
                            if (!reserve_kv(state, k.size(2))) throw std::runtime_error("no K/V block for a snapshot");
                            write_kv(state, att, k, st.tensor(std::string(p) + "v", device), 0);
                            state.length = k.size(2);
                            ++att;
                        } else if (st.has(std::string(p) + "conv") && st.has(std::string(p) + "rec")) {
                            state.conv[lin].copy_(st.tensor(std::string(p) + "conv", device));
                            state.rec[lin].copy_(st.tensor(std::string(p) + "rec", device));
                            ++lin;
                        } else {
                            golden_gdn = false;
                            state.conv[lin].copy_(gdn_at.at(snap).conv[lin]);
                            state.rec[lin].copy_(gdn_at.at(snap).rec[lin]);
                            ++lin;
                        }
                    }
                    gate(state.length == chunks.at(ec)["pos0"].get<int64_t>(),
                         "snapshot " + path.filename().string() + " holds " + std::to_string(state.length) +
                             " tokens");
                    LmTrace trace;
                    const at::Tensor logits =
                        model.lm().step(tensors.tensor("lm_in")[ec].to(device).unsqueeze(0), state, &trace);
                    double worst = 0;
                    std::string worst_name;
                    int compared = 0;
                    char sel[16];
                    std::snprintf(sel, sizeof sel, "/ec%04lld", (long long)ec);
                    for (const auto& [stage, t] : trace.tensors) {
                        if (!tensors.has(stage + sel)) continue;
                        ++compared;
                        const double rel = compare(t, tensors.tensor(stage + sel)).rel_l2;
                        if (rel >= worst) worst = rel, worst_name = stage;
                    }
                    const double logit = compare(logits, tensors.tensor("turn_logits")[ec]).max_abs;
                    gate(compared == kLayers + 1 && worst <= kStepRelL2 && logit <= kStepLogit &&
                             (!same_torch || (worst == 0 && logit == 0)),
                         "LM single step " + name + " chunk " + std::to_string(ec) + " (GDN state " +
                             (golden_gdn ? "from the snapshot" : "from the streamed run") + "): " +
                             std::to_string(compared) + " outputs, rel L2 max " + fmt(worst) + " (" + worst_name +
                             "), logits max " + fmt(logit));
                }

                // End to end from PCM, and the model's own fixtures.
                const std::vector<int16_t> pcm = input_pcm(golden, model_dir, name, input);
                if (pcm.empty()) {
                    std::cout << "  skip end to end " << name << ": no input audio" << std::endl;
                    continue;
                }
                for (const auto& chain : input.at("chains")) {
                    const fs::path cdir = golden / pass / (name + "__" + chain.get<std::string>());
                    if (!fs::exists(cdir / "rows.jsonl")) continue;
                    const std::string label = std::string(pass) + "/" + name + "__" + chain.get<std::string>();
                    const auto rows = read_jsonl(cdir / "rows.jsonl");
                    const bool wrapper = chain == "wrapper";
                    end_to_end(model, label, input, rows, pcm, wrapper, eager, gating ? &step_ms : nullptr);
                    if (gating) {
                        golden_calls.push_back(GoldenCall{label, settings_for(model, input, wrapper, eager), pcm,
                                                          playing_chunks(input), rows});
                    }
                }
                if (gating) fixture(model, model_dir, name, input, pcm);
            }
            if (!gating) failures = failures_before;  // reported only
        }
        // Calls sharing steps: B = 1, 7 and 32, all calls in step (full batches of equal
        // contexts), and staggered: each call starts 0 to 23 chunks late, plus up to one 40 ms
        // tick, so steps join calls at other positions, with other contexts, and new calls'
        // fresh contexts with continuing ones.
        if (!golden_calls.empty() && fp8_only) {
            kv_fp8_fidelity(model, golden_calls);
        } else if (!golden_calls.empty()) {
            std::mt19937 rng(20261218u);
            std::uniform_int_distribution<int64_t> chunks_late(0, 23), within_tick(0, 639);
            std::vector<int64_t> phases;
            for (int c = 0; c < 32; ++c) phases.push_back(chunks_late(rng) * kChunkSamples + within_tick(rng));
            const auto staggered = [&](int c) { return phases[std::size_t(c)]; };
            const auto in_step = [](int) { return int64_t(0); };
            // Each run eagerly, then with CUDA graphs: the same gates, and the same outputs.
            const std::vector<std::tuple<int, std::function<int64_t(int)>, std::string>> runs = {
                {1, in_step, "B=1"},          {7, in_step, "B=7 in step"},   {7, staggered, "B=7 staggered"},
                {32, in_step, "B=32 in step"}, {32, staggered, "B=32 staggered"}};
            const auto same_as_eager = [&](const std::string& name, const auto& eager_out, const auto& graph_out) {
                std::size_t chunks = 0;
                const int differ = count_differ(eager_out, graph_out, &chunks);
                gate(differ == 0, "CUDA graphs = eager, " + name + ": " + std::to_string(chunks) + " chunks, " +
                                      std::to_string(differ) + " differ");
            };
            for (const auto& [b, phase, name] : runs) {
                const auto eager_out = batched(model, golden_calls, b, b, phase, name, false);
                const auto graph_out = batched(model, golden_calls, b, b, phase, name, true);
                same_as_eager("batched " + name, eager_out, graph_out);
            }
            const auto long_eager = long_context(model, golden_calls.front(), false);
            const auto long_graphs = long_context(model, golden_calls.front(), true);
            same_as_eager("long context", long_eager, long_graphs);
            graph_sweep(model);
            graph_memory(model);
            kv_block_accounting(model, *std::max_element(golden_calls.begin(), golden_calls.end(),
                                                         [](const GoldenCall& x, const GoldenCall& y) {
                                                             return x.pcm.size() < y.pcm.size();
                                                         }));
            const auto with_preroll = std::find_if(golden_calls.begin(), golden_calls.end(), [](const GoldenCall& g) {
                return g.settings.preroll_chunks >= 2 && g.rows.size() >= 50;
            });
            if (with_preroll != golden_calls.end()) preroll_start_check(model, *with_preroll);
            else gate(false, "preroll start: no golden call of 50 chunks has a preroll of two chunks or more");
            kv_scale_report(kv_snapshots);
            kv_fp8_fidelity(model, golden_calls);
        }
        if (!step_ms.empty()) {
            std::sort(step_ms.begin(), step_ms.end());
            double sum = 0;
            for (double v : step_ms) sum += v;
            std::cout << "step time (one call, chunk final to tokens): mean " << fmt(sum / step_ms.size())
                      << " ms, p50 " << fmt(step_ms[step_ms.size() / 2]) << " ms, p99 "
                      << fmt(step_ms[std::min(step_ms.size() - 1, step_ms.size() * 99 / 100)]) << " ms over "
                      << step_ms.size() << " chunks" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    std::cout << (failures ? "FAILED\n" : "turns model: ok\n");
    return failures ? 1 : 0;
}
