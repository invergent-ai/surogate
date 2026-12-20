// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The calls' due chunks, run together in model steps (surogate-turns). Header only and free of
// the model, so that the scheduling is tested on the CPU with a stand-in step
// (testing/serve/test_turns_step_batcher.cpp).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sinfer::turns {

/// The calls' due chunks, run together: a step takes every chunk waiting when a step thread is
/// free, up to `max_batch`, in the order they became due. Each call has at most one chunk waiting
/// or running.
///
/// Steps run as jobs that `submit` queues on `threads` threads, in the order submitted and among
/// other jobs (a new call's start). At most one step job per thread is queued and not yet started:
/// a job takes every chunk waiting when it starts, so that keeps every thread busy. One job per
/// chunk would pile up under sustained load (a step runs many calls' chunks but uses up one job),
/// and a job queued behind the pile, such as a new call's start, would wait for all its steps.
///
/// No chunk waits for another chunk to arrive: a chunk that becomes due when every queued job has
/// started gets a job of its own, and a job that leaves chunks beyond `max_batch` queues one for
/// them. (Unless `submit` throws, which the server's worker does only when it cannot allocate: then
/// the chunk whose job failed is withdrawn and its caller gets the exception, but chunks left
/// beyond `max_batch`, or queued while that job was counted, wait for the next chunk's job.)
template <class In, class Out>
class StepBatcher {
public:
    /// Queues a job on a step thread.
    using Submit = std::function<void(std::function<void()>)>;
    /// Runs one step: an output for each input, in order.
    using Step = std::function<std::vector<Out>(const std::vector<In>&)>;

    StepBatcher(int threads, int max_batch, Submit submit, Step step)
        : threads_(threads), max_batch_(max_batch), submit_(std::move(submit)), step_(std::move(step)) {
        if (threads < 1 || max_batch < 1) throw std::invalid_argument("step batcher: threads and max batch must be >= 1");
    }
    StepBatcher(const StepBatcher&) = delete;
    StepBatcher& operator=(const StepBatcher&) = delete;

    /// Runs `input` in a step shared with the other calls' due chunks; blocks until it is done.
    Out run(const In& input) {
        auto waiting = std::make_shared<Waiting>(Waiting{input, {}});
        auto result = waiting->done.get_future();
        {
            std::lock_guard lock(mutex_);
            queue_.push_back(waiting);
        }
        try {
            schedule();
        } catch (...) {
            // No job could be queued: the chunk is withdrawn, unless a job has taken it already.
            std::lock_guard lock(mutex_);
            const auto it = std::find(queue_.begin(), queue_.end(), waiting);
            if (it != queue_.end()) {
                queue_.erase(it);
                throw;
            }
        }
        return result.get();
    }

    struct Stats {
        uint64_t steps = 0, chunks = 0;
        double seconds = 0;
        int largest = 0;
    };
    Stats stats() {
        std::lock_guard lock(mutex_);
        return stats_;
    }
    /// Chunks waiting for a step.
    std::size_t waiting() {
        std::lock_guard lock(mutex_);
        return queue_.size();
    }
    /// Step jobs queued and not yet started.
    int queued_jobs() {
        std::lock_guard lock(mutex_);
        return queued_jobs_;
    }

private:
    struct Waiting {
        In input;
        std::promise<Out> done;
    };
    // Queues a step job if a chunk waits and fewer jobs than threads are queued and not started.
    void schedule() {
        {
            std::lock_guard lock(mutex_);
            if (queue_.empty() || queued_jobs_ >= threads_) return;
            ++queued_jobs_;
        }
        try {
            submit_([this] { drain(); });
        } catch (...) {
            std::lock_guard lock(mutex_);
            --queued_jobs_;
            throw;
        }
    }
    void drain() {
        std::vector<std::shared_ptr<Waiting>> batch;
        {
            // The job starts: a chunk queued from now on finds one job fewer queued, and gets its own
            // if that leaves fewer than one per thread.
            std::lock_guard lock(mutex_);
            --queued_jobs_;
            while (!queue_.empty() && int(batch.size()) < max_batch_) {
                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            if (batch.empty()) return;
            ++stats_.steps;
            stats_.chunks += batch.size();
            stats_.largest = std::max(stats_.largest, int(batch.size()));
        }
        // Chunks beyond max_batch go to another job, for a free step thread. (If that job cannot be
        // queued, they go with the next chunk's; this batch runs either way.)
        try {
            schedule();
        } catch (...) {
        }
        const auto started = std::chrono::steady_clock::now();
        const auto count_time = [&] {
            std::lock_guard lock(mutex_);
            stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        };
        try {
            std::vector<In> inputs;
            inputs.reserve(batch.size());
            for (const auto& w : batch) inputs.push_back(w->input);
            std::vector<Out> outs = step_(inputs);
            if (outs.size() != batch.size()) throw std::logic_error("step batcher: a step returned a wrong number of outputs");
            count_time();
            for (std::size_t i = 0; i < batch.size(); ++i) batch[i]->done.set_value(std::move(outs[i]));
        } catch (...) {
            count_time();
            const auto error = std::current_exception();
            for (const auto& w : batch) w->done.set_exception(error);
        }
    }

    const int threads_;
    const int max_batch_;
    const Submit submit_;
    const Step step_;
    std::mutex mutex_;
    std::deque<std::shared_ptr<Waiting>> queue_;
    int queued_jobs_ = 0;  // step jobs queued and not yet started
    Stats stats_;
};

}  // namespace sinfer::turns
