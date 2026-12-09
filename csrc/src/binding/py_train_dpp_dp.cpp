// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// dispatch-PP cross-pipeline data parallelism: several trainer processes (typically one per host) run the same
// dispatch-PP stage plan on their own rows of a step. GPU g of every pipeline holds the same stages, so a pair
// communicator per local GPU sums the LoRA gradients of the same layers before each optimizer apply. Every pipeline
// then applies the same update to the same adapters.

#include "py_train.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <fmt/format.h>

#include "runtime/dsl/dsl_model.h"
#include "runtime/lora/lora_grads_manager.h"
#include "runtime/lora/lora_weights_manager.h"
#include "runtime/training/model.h"
#include "utilities/comm.h"
#include "utilities/pair_comm.h"
#include "utilities/utils.h"

namespace {
using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Fnv {
    std::uint64_t h = 1469598103934665603ULL;
    void mix(std::uint64_t x) { h = (h ^ x) * 1099511628211ULL; }
    void mix_float(float f) {
        std::uint32_t b = 0;
        std::memcpy(&b, &f, sizeof(b));
        mix(b);
    }
    // Non-negative, so its negation is exact in the max / -max agreement check.
    [[nodiscard]] std::int64_t fact() const { return static_cast<std::int64_t>(h >> 2); }
};

// Everything in the optimizer configuration that shapes an update.
std::int64_t optimizer_fact(const optimizers::OptimizerConfig& c) {
    Fnv f;
    f.mix(static_cast<std::uint64_t>(c.type));
    for (float x : {c.learning_rate, c.weight_decay, c.grad_clip, c.adamw_beta1, c.adamw_beta2, c.adamw_epsilon,
                    c.muon_momentum, c.sgd_momentum, c.normuon_momentum, c.normuon_beta2, c.normuon_lr})
        f.mix_float(x);
    f.mix(c.sgd_nesterov ? 1 : 0);
    f.mix(c.normuon_cautious_wd ? 1 : 0);
    return f.fact();
}

// The init's pair communicators wait this long for the peers: the rendezvous has already brought them to the init.
constexpr double kInitTimeoutCapS = 600.0;
}  // namespace

std::exception_ptr MultiGPUPyTrainer::dpp_dp_try_work_(const std::function<void(sThreadContext& ctx)>& work,
                                                         int idx) {
    std::vector<std::exception_ptr> errors(mContexts.size());
    run_work(
        [&](sThreadContext& ctx) {
            try {
                work(ctx);
            } catch (...) {
                // An exception out of a worker ends the trainer's threads; a failed exchange with the peers must not.
                errors.at(static_cast<std::size_t>(ctx.Communicator->local_rank())) = std::current_exception();
            }
        },
        idx);
    for (auto& e : errors)
        if (e) return e;
    return nullptr;
}

void MultiGPUPyTrainer::dpp_dp_run_(const std::function<void(sThreadContext& ctx)>& work, int idx) {
    if (std::exception_ptr e = dpp_dp_try_work_(work, idx)) {
        dispatch_pp_dp_abort();
        std::rethrow_exception(e);
    }
}

MultiGPUPyTrainer::DppDpErrorGuard::DppDpErrorGuard(MultiGPUPyTrainer& trainer)
    : mTrainer(trainer), mActive(trainer.dispatch_pp_dp_active()), mUncaught(std::uncaught_exceptions()) {
    mTrainer.mDppDpRefusedTogether = false;
}

MultiGPUPyTrainer::DppDpErrorGuard::~DppDpErrorGuard() {
    if (!mActive || std::uncaught_exceptions() <= mUncaught) return;
    if (mTrainer.mDppDpRefusedTogether) {
        mTrainer.mDppDpRefusedTogether = false;
        return;
    }
    mTrainer.dispatch_pp_dp_abort();
}

void MultiGPUPyTrainer::dispatch_pp_dp_init(const std::vector<std::string>& nccl_ids,
                                            int rank,
                                            int size,
                                            double timeout_s,
                                            double barrier_timeout_s,
                                            const std::vector<int>& link_fds) {
    // Owned from here on: on any refusal below the sockets close, so the peers' init ends at once.
    auto link = std::make_shared<PeerLink>(link_fds);
    if (!mDppDp.empty()) {
        throw std::runtime_error("dispatch_pp_dp_init: cross-pipeline data parallelism is already set up");
    }
    const int ngpu = static_cast<int>(mContexts.size());
    if (size < 2 || rank < 0 || rank >= size) {
        throw std::invalid_argument(fmt::format("dispatch_pp_dp_init: pipeline {} of {}", rank, size));
    }
    if (static_cast<int>(nccl_ids.size()) != ngpu) {
        throw std::invalid_argument(
            fmt::format("dispatch_pp_dp_init: {} ids for {} local GPUs (one per GPU)", nccl_ids.size(), ngpu));
    }
    for (const auto& id : nccl_ids) {
        if (id.size() != 128) throw std::invalid_argument("dispatch_pp_dp_init: an NCCL id is 128 bytes");
    }
    // A refusal of this pipeline's own is not thrown before the communicators exist: the peers would wait in their
    // init until the timeout. It goes through the agreement exchange below, so every pipeline refuses at once.
    std::string refusal;
    if (mDppAccumOpen || !mDispatchPpPendingGrads.empty()) {
        refusal = "an optimizer step is open (zero_grads / apply_update) or a one-step-stale update is pending; set "
                  "up data parallelism between steps";
    }
    // The gradients summed are the LoRA arenas; full fine-tuning keeps its gradients elsewhere.
    bool lora = false;
    run_work(
        [&](sThreadContext& ctx) {
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            lora = model && model->lora_enabled();
        },
        0);
    if (!lora) {
        refusal = "cross-pipeline data parallelism sums LoRA gradients; this trainer has no LoRA adapters";
    }
    const double init_timeout = timeout_s > 0.0 ? std::min(timeout_s, kInitTimeoutCapS) : kInitTimeoutCapS;
    std::vector<std::unique_ptr<PairCommunicator>> comms(static_cast<std::size_t>(ngpu));
    auto fail = [&comms, &link](std::exception_ptr e) {
        // This pipeline's communicators and link go at once, so a peer waiting on them fails instead of timing out.
        for (auto& c : comms)
            if (c) c->abort();
        link->close_all();
        std::rethrow_exception(e);
    };
    if (std::exception_ptr e = dpp_dp_try_work_(
            [&](sThreadContext& ctx) {
                const int g = ctx.Communicator->local_rank();
                comms.at(static_cast<std::size_t>(g)) = std::make_unique<PairCommunicator>(
                    nccl_ids[static_cast<std::size_t>(g)].data(), rank, size, g, timeout_s, init_timeout, link);
            },
            -1)) {
        fail(e);
    }
    // Both sides must run the same thing: the same NCCL, GPU count, stage-local layout and gradient arenas.
    std::vector<std::string> mismatch(static_cast<std::size_t>(ngpu));
    std::vector<char> any_refused(static_cast<std::size_t>(ngpu), 0);
    std::exception_ptr facts_error = dpp_dp_try_work_([&](sThreadContext& ctx) {
        const int g = ctx.Communicator->local_rank();
        auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
        Tensor none{};
        const bool has_lora = model && model->lora_enabled();
        const Tensor& dense = has_lora ? model->lora_grads().dense_arena() : none;
        const Tensor& expert = has_lora ? model->lora_grads().expert_arena() : none;
        const std::int64_t layout =
            has_lora ? static_cast<std::int64_t>(model->lora_grads().layout_digest() >> 2) : -1;
        // The device decides the reduction grids (block counts follow the SM count): equal GPUs, equal bits.
        const cudaDeviceProp& prop = ctx.Model->get_run_state().DeviceProp;
        Fnv device;
        for (const char* c = prop.name; *c; ++c)
            device.mix(static_cast<unsigned char>(*c));
        device.mix(static_cast<std::uint64_t>(prop.major));
        device.mix(static_cast<std::uint64_t>(prop.minor));
        device.mix(static_cast<std::uint64_t>(prop.multiProcessorCount));
        const std::vector<std::pair<const char*, std::int64_t>> facts = {
            {"refused", refusal.empty() ? 0 : 1},
            {"NCCL version", PairCommunicator::nccl_version()},
            {"local GPUs", ngpu},
            {"stage-local LoRA", has_lora && model->lora_weights().stage_local() ? 1 : 0},
            {"dense gradient arena elements", dense.Data ? static_cast<std::int64_t>(dense.nelem()) : 0},
            {"expert gradient arena elements", expert.Data ? static_cast<std::int64_t>(expert.nelem()) : 0},
            {"dense gradient dtype", dense.Data ? static_cast<std::int64_t>(dense.DType) : -1},
            {"expert gradient dtype", expert.Data ? static_cast<std::int64_t>(expert.DType) : -1},
            {"LoRA gradient layout and scaling digest", layout},
            {"GPU model and SM count", device.fact()},
            {"liveness link", link->size() > 0 ? 1 : 0},
        };
        std::vector<std::int64_t> v;
        for (const auto& f : facts)
            v.push_back(f.second);
        for (const auto& f : facts)
            v.push_back(-f.second);
        cudaStream_t stream = ctx.Model->get_run_state().MainStream;
        comms.at(static_cast<std::size_t>(g))->all_reduce_max_host(v.data(), v.size(), stream, init_timeout);
        const std::size_t n = facts.size();
        any_refused[static_cast<std::size_t>(g)] = v[0] != 0 ? 1 : 0;
        for (std::size_t i = 1; i < n; ++i) {
            const std::int64_t hi = v[i];
            const std::int64_t lo = -v[n + i];
            if (hi != lo) {
                mismatch[static_cast<std::size_t>(g)] +=
                    fmt::format("{}: {} here, the pipelines range over [{}, {}]; ", facts[i].first, facts[i].second, lo,
                                hi);
            }
        }
    }, -1);
    if (facts_error) fail(facts_error);
    std::string all;
    for (int g = 0; g < ngpu; ++g) {
        if (!mismatch[static_cast<std::size_t>(g)].empty())
            all += fmt::format("GPU {}: {}", g, mismatch[static_cast<std::size_t>(g)]);
    }
    if (!refusal.empty() || any_refused[0] || !all.empty()) {
        for (auto& c : comms)
            if (c) c->abort();
        link->close_all();
        if (!refusal.empty()) throw std::runtime_error("dispatch_pp_dp_init: " + refusal);
        if (any_refused[0]) throw std::runtime_error("dispatch_pp_dp_init: another pipeline refused (see its error)");
        throw std::runtime_error("dispatch_pp_dp_init: the pipelines differ: " + all);
    }
    mDppDp = std::move(comms);
    mDppDpLink = std::move(link);
    mDppDpSeq = 0;
    const char* fault = std::getenv("SUROGATE_DPP_DP_TEST_FAULT");
    mDppDpTestFault = fault ? fault : "";
    if (!mDppDpTestFault.empty()) {
        std::fprintf(stderr, "dispatch_pp_dp_init: TEST FAULT HOOK ON (SUROGATE_DPP_DP_TEST_FAULT=%s): applies will fail\n",
                     mDppDpTestFault.c_str());
    }
    mDppDpRank = rank;
    mDppDpSize = size;
    mDppDpBarrierTimeoutS = barrier_timeout_s >= 0.0 ? barrier_timeout_s : 4.0 * std::max(0.0, timeout_s);
    mDppDpRefusedTogether = false;
}

void MultiGPUPyTrainer::dispatch_pp_dp_close() {
    if (mDppDp.empty()) return;
    if (mDppAccumOpen) {
        // Mid-step: this pipeline's accumulated rows never reach the peers. Drop them and leave at once; the peers'
        // next exchange fails instead of waiting.
        dispatch_pp_dp_abort();
        return;
    }
    run_work([&](sThreadContext& ctx) {
        auto& c = mDppDp.at(static_cast<std::size_t>(ctx.Communicator->local_rank()));
        if (c) c->destroy();
    });
    mDppDp.clear();
    if (mDppDpLink) mDppDpLink->close_all();
    mDppDpLink.reset();
    mDppDpRank = 0;
    mDppDpSize = 1;
}

void MultiGPUPyTrainer::dispatch_pp_dp_abort() noexcept {
    // Not collective and on the calling thread: used when this pipeline cannot finish a step the peers expect. The
    // pair communicators close, so every peer's next (or pending) exchange fails promptly; an open accumulation is
    // dropped (the next call must start a step with zero_grads=true).
    if (mDppDp.empty()) return;
    for (auto& c : mDppDp) {
        try {
            if (c) c->abort();
        } catch (...) {
            // Teardown on an error path: nothing left to do for this communicator.
        }
    }
    mDppDp.clear();
    if (mDppDpLink) mDppDpLink->close_all();  // the peers see it at once, whatever their NCCL transport
    mDppDpLink.reset();
    mDppDpRank = 0;
    mDppDpSize = 1;
    mDppAccumOpen = false;
    mDppAccumValidTokens = 0;
    mDppAccumLossSum = 0.0;
}

std::vector<double> MultiGPUPyTrainer::dispatch_pp_dp_allreduce(const std::vector<double>& values) {
    if (mDppDp.empty()) {
        throw std::runtime_error("dispatch_pp_dp_allreduce: cross-pipeline data parallelism is not set up");
    }
    DppDpErrorGuard dp_guard(*this);
    dpp_dp_header_(DppDpCall::Allreduce, static_cast<std::int64_t>(values.size()));
    std::vector<double> out = values;
    dpp_dp_run_(
        [&](sThreadContext& ctx) {
            mDppDp.at(0)->all_reduce_sum_host(out.data(), out.size(), ctx.Model->get_run_state().MainStream);
        },
        0);
    return out;
}

std::vector<std::uint64_t> MultiGPUPyTrainer::dispatch_pp_dp_check_sync(std::uint64_t extra_digest) {
    if (mDppDp.empty()) {
        throw std::runtime_error("dispatch_pp_dp_check_sync: cross-pipeline data parallelism is not set up");
    }
    DppDpErrorGuard dp_guard(*this);
    const int ngpu = static_cast<int>(mContexts.size());
    dpp_dp_header_(DppDpCall::CheckSync, ngpu);
    std::vector<std::uint64_t> mine(static_cast<std::size_t>(ngpu), 0);
    std::vector<std::vector<std::uint64_t>> theirs(static_cast<std::size_t>(ngpu));
    std::vector<std::uint64_t> extra_all;
    dpp_dp_run_(
        [&](sThreadContext& ctx) {
            const int g = ctx.Communicator->local_rank();
            auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
            if (!model) throw std::runtime_error("dispatch_pp_dp_check_sync: DSL model required");
            const std::uint64_t d = model->lora_state_digest();
            mine[static_cast<std::size_t>(g)] = d;
            theirs[static_cast<std::size_t>(g)] =
                mDppDp.at(static_cast<std::size_t>(g))->all_gather_host(d, ctx.Model->get_run_state().MainStream);
            if (g == 0) extra_all = mDppDp.at(0)->all_gather_host(extra_digest, ctx.Model->get_run_state().MainStream);
        },
        -1);
    std::string bad;
    for (int g = 0; g < ngpu; ++g) {
        const auto& all = theirs[static_cast<std::size_t>(g)];
        for (std::size_t p = 0; p < all.size(); ++p) {
            if (all[p] != mine[static_cast<std::size_t>(g)]) {
                bad += fmt::format("GPU {}: pipeline {} {:016x}, pipeline {} {:016x}; ", g, mDppDpRank,
                                   mine[static_cast<std::size_t>(g)], p, all[p]);
            }
        }
    }
    std::string bad_extra;
    for (std::size_t p = 0; p < extra_all.size(); ++p) {
        if (extra_all[p] != extra_digest) {
            bad_extra += fmt::format("pipeline {} {:016x}, pipeline {} {:016x}; ", mDppDpRank, extra_digest, p,
                                     extra_all[p]);
        }
    }
    // Every pipeline sees every digest, so all of them refuse together; data parallelism stays up (e.g. for a
    // checkpoint reload and a second check).
    if (!bad.empty() || !bad_extra.empty()) mDppDpRefusedTogether = true;
    if (!bad.empty()) {
        throw std::runtime_error("dispatch_pp_dp_check_sync: the pipelines' LoRA state differs: " + bad +
                                 (bad_extra.empty() ? "" : "and the caller's state (extra_digest): " + bad_extra));
    }
    if (!bad_extra.empty()) {
        throw std::runtime_error("dispatch_pp_dp_check_sync: the pipelines' caller state (extra_digest) differs: " +
                                 bad_extra);
    }
    return mine;
}

void MultiGPUPyTrainer::dpp_dp_step_totals_(double& loss_sum,
                                            long& valid_tokens,
                                            const std::vector<int>& los,
                                            const std::vector<int>& his,
                                            int step_idx,
                                            bool token_scale,
                                            const optimizers::OptimizerConfig& opt_config) {
    // Every pipeline must apply the same step: the same stage plan, step index, loss kind (built-in cross-entropy or
    // custom seeds; value-head mode on or off, i.e. a critic or an actor step) and optimizer configuration.
    Fnv f;  // over the stage ranges
    for (const auto* r : {&los, &his}) {
        f.mix(r->size());
        for (int x : *r)
            f.mix(static_cast<std::uint32_t>(x));
    }
    const std::vector<std::pair<const char*, std::int64_t>> named = {
        {"stage plan", f.fact()},
        {"step index", step_idx},
        {"built-in cross-entropy", token_scale ? 1 : 0},
        {"value-head mode", mValueHeadOn ? 1 : 0},
        {"optimizer configuration", optimizer_fact(opt_config)},
    };
    const std::size_t n = named.size();
    std::vector<std::int64_t> facts(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        facts[i] = named[i].second;
        facts[n + i] = -named[i].second;
    }
    double v[2] = {loss_sum, static_cast<double>(valid_tokens)};
    const auto t0 = Clock::now();
    run_work([](sThreadContext&) { CUDA_CHECK(cudaDeviceSynchronize()); }, 0);  // this step's own work first
    dpp_dp_header_(DppDpCall::Apply, 0);  // waits for the slowest pipeline: the barrier timeout
    dpp_dp_run_(
        [&](sThreadContext& ctx) {
            cudaStream_t stream = ctx.Model->get_run_state().MainStream;
            mDppDp.at(0)->all_reduce_max_host(facts.data(), facts.size(), stream);
            mDppDp.at(0)->all_reduce_sum_host(v, 2, stream);
        },
        0);
    mDppDpLastWaitS = seconds_since(t0);
    std::string differ;
    for (std::size_t i = 0; i < n; ++i) {
        if (facts[i] != -facts[n + i]) differ += std::string(differ.empty() ? "" : ", ") + named[i].first;
    }
    if (!differ.empty()) {
        // Every pipeline sees the same range of facts, so all refuse this apply together and nothing is updated.
        // The step's accumulated rows are dropped (the next call starts a step with zero_grads=true); data
        // parallelism stays up.
        mDppAccumOpen = false;
        mDppAccumValidTokens = 0;
        mDppAccumLossSum = 0.0;
        mDppDpRefusedTogether = true;
        throw std::runtime_error(fmt::format(
            "dispatch_pp_train_step_multigpu: the pipelines apply different steps ({} differ; here: step {}, "
            "built-in cross-entropy {}, value-head mode {}); every pipeline must call with the same stages, step "
            "index, loss kind, value-head mode and optimizer configuration",
            differ, step_idx, token_scale ? "on" : "off", mValueHeadOn ? "on" : "off"));
    }
    loss_sum = v[0];
    valid_tokens = std::lround(v[1]);
}

std::size_t MultiGPUPyTrainer::dpp_dp_sum_lora_grads_(sThreadContext& ctx) {
    auto* model = dynamic_cast<dsl::DslModel*>(ctx.Model.get());
    if (!model || !model->lora_enabled()) {
        throw std::runtime_error("dispatch-PP data parallelism: LoRA gradients required");
    }
    auto& pair = *mDppDp.at(static_cast<std::size_t>(ctx.Communicator->local_rank()));
    auto& grads = model->lora_grads();
    cudaStream_t stream = ctx.Model->get_run_state().MainStream;
    // The backward and the gradient collect may have used other streams: the arenas must be complete.
    CUDA_CHECK(cudaDeviceSynchronize());
    std::size_t bytes = 0;
    for (Tensor* arena : {&grads.dense_arena(), &grads.expert_arena()}) {
        if (!arena->Data || arena->nelem() == 0) continue;
        pair.all_reduce_sum(arena->Data, arena->nelem(), arena->DType, stream);
        bytes += arena->bytes();
    }
    return bytes;
}

void MultiGPUPyTrainer::dpp_dp_header_(DppDpCall kind, std::int64_t n) {
    const std::int64_t k = static_cast<std::int64_t>(kind);
    const std::int64_t seq = ++mDppDpSeq;
    std::int64_t h[6] = {k, n, seq, -k, -n, -seq};
    dpp_dp_run_(
        [&](sThreadContext& ctx) {
            // A fixed-size exchange whatever the call: pipelines out of step meet here and see it, instead of
            // pairing exchanges of different kinds or sizes. Waits for the slowest pipeline (barrier timeout).
            mDppDp.at(0)->all_reduce_max_host(h, 6, ctx.Model->get_run_state().MainStream, mDppDpBarrierTimeoutS);
        },
        0);
    if (h[0] != -h[3] || h[1] != -h[4] || h[2] != -h[5]) {
        // Every pipeline sees the same ranges, so all refuse. The callers' sequences differ: no later exchange can be
        // trusted to pair up, so data parallelism is torn down on every pipeline.
        const std::string msg = fmt::format(
            "cross-pipeline data parallelism: the pipelines' calls are out of step (here call {} of kind {} with size "
            "{}; over the pipelines: call {}..{}, kind {}..{}, size {}..{}; kinds: 1 apply, 2 dispatch_pp_dp_allreduce, "
            "3 check_sync); data parallelism torn down",
            seq, k, n, -h[5], h[2], -h[3], h[0], -h[4], h[1]);
        dispatch_pp_dp_abort();
        throw std::runtime_error(msg);
    }
}

void MultiGPUPyTrainer::dpp_dp_test_fault_after_sum_() const {
    if (mDppDpTestFault == "after_sum") {
        throw std::runtime_error("dispatch-PP data parallelism: test fault after the gradient sums "
                                 "(SUROGATE_DPP_DP_TEST_FAULT=after_sum)");
    }
}

void MultiGPUPyTrainer::dpp_dp_commit_(sThreadContext& ctx) {
    double ready = 1.0;
    mDppDp.at(0)->all_reduce_sum_host(&ready, 1, ctx.Model->get_run_state().MainStream);
    if (ready != static_cast<double>(mDppDpSize)) {
        throw std::runtime_error(fmt::format("dispatch-PP data parallelism: {} of {} pipelines committed the update",
                                             ready, mDppDpSize));
    }
}

void MultiGPUPyTrainer::dpp_dp_refuse_(const char* where) {
    if (mDppDp.empty()) return;
    dispatch_pp_dp_abort();  // the peers expect this pipeline's next apply: let their exchange fail now
    throw std::runtime_error(fmt::format("{}: not available under cross-pipeline data parallelism (its update would "
                                         "not be summed over the pipelines; data parallelism was torn down on this pipeline); use "
                                         "dispatch_pp_train_step_multigpu",
                                         where));
}
