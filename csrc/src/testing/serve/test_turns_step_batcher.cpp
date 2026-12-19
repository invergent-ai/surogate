// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The turn-detection server's step scheduling (serve/turns/step_batcher.h), with a stand-in step
// whose calls the test holds and releases one by one, on a worker like the server's (jobs run in
// the order submitted). No chunk waits for another chunk to arrive (a lost wakeup), at low load
// and at the --max-batch boundary; step jobs do not pile up in the worker's queue, so other jobs
// (a new call's start) are not queued behind them; and many calls get their own results. CPU only.
#include "step_batcher.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace sinfer::turns;
using namespace std::chrono_literals;

namespace {

int failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n"; \
            ++failures;                                                                  \
        }                                                                                \
    } while (0)

// A wait that times out ends the test: a chunk that never gets a step would hang it.
constexpr auto kTimeout = 10s;
[[noreturn]] void fail_now(const std::string& what) {
    std::cerr << "FAIL turn-detection step batcher: " << what << "\n";
    std::_Exit(1);
}

/// Runs jobs on `threads` threads in the order submitted, as the server's GpuWorker does. A test
/// joins it before its batcher goes: queued step jobs call into the batcher, as in the server.
class Worker {
public:
    explicit Worker(int threads) {
        for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { serve(); });
    }
    ~Worker() { join(); }
    /// Runs the jobs queued, then stops the threads.
    void join() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        for (auto& thread : threads_)
            if (thread.joinable()) thread.join();
    }
    void submit(std::function<void()> job) {
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(std::move(job));
            most_queued_ = std::max(most_queued_, jobs_.size());
        }
        ready_.notify_one();
    }
    /// The most jobs queued and not yet started at once.
    std::size_t most_queued() {
        std::lock_guard lock(mutex_);
        return most_queued_;
    }
    /// Jobs queued and not yet started.
    std::size_t queued() {
        std::lock_guard lock(mutex_);
        return jobs_.size();
    }
    /// Jobs started so far.
    std::size_t started() {
        std::lock_guard lock(mutex_);
        return started_;
    }
    int threads() const { return int(threads_.size()); }

private:
    void serve() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
                ++started_;
            }
            job();
        }
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> jobs_;
    std::size_t most_queued_ = 0, started_ = 0;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

/// A stand-in step: records each step's inputs and holds it until the test releases it (or
/// opens every step); answers input x with 10 x.
class HeldSteps {
public:
    std::vector<int> operator()(const std::vector<int>& inputs) {
        std::unique_lock lock(mutex_);
        const std::size_t index = started_.size();
        started_.push_back(inputs);
        changed_.notify_all();
        changed_.wait(lock, [&] { return open_ || released_.count(index) != 0; });
        std::vector<int> outputs;
        for (const int x : inputs) outputs.push_back(10 * x);
        return outputs;
    }
    /// Waits until `count` steps have started; their inputs.
    std::vector<std::vector<int>> wait_started(std::size_t count, const std::string& what) {
        std::unique_lock lock(mutex_);
        if (!changed_.wait_for(lock, kTimeout, [&] { return started_.size() >= count; })) fail_now(what);
        return started_;
    }
    std::vector<std::vector<int>> started() {
        std::lock_guard lock(mutex_);
        return started_;
    }
    void release(std::size_t index) {
        std::lock_guard lock(mutex_);
        released_[index] = true;
        changed_.notify_all();
    }
    void open() {
        std::lock_guard lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::vector<int>> started_;
    std::map<std::size_t, bool> released_;
    bool open_ = false;
};

using Batcher = StepBatcher<int, int>;

std::unique_ptr<Batcher> batcher_on(Worker& worker, int max_batch, HeldSteps& steps) {
    return std::make_unique<Batcher>(
        worker.threads(), max_batch, [&worker](std::function<void()> job) { worker.submit(std::move(job)); },
        [&steps](const std::vector<int>& inputs) { return steps(inputs); });
}

std::future<int> call(Batcher& batcher, int x) {
    return std::async(std::launch::async, [&batcher, x] { return batcher.run(x); });
}

void wait_waiting(Batcher& batcher, std::size_t count, const std::string& what) {
    const auto until = std::chrono::steady_clock::now() + kTimeout;
    while (batcher.waiting() != count) {
        if (std::chrono::steady_clock::now() > until) fail_now(what);
        std::this_thread::sleep_for(1ms);
    }
}

// A chunk's schedule() raises the count after the chunk is queued: wait for it.
void wait_queued_jobs(Batcher& batcher, int count, const std::string& what) {
    const auto until = std::chrono::steady_clock::now() + kTimeout;
    while (batcher.queued_jobs() != count) {
        if (std::chrono::steady_clock::now() > until) fail_now(what);
        std::this_thread::sleep_for(1ms);
    }
}

int result(std::future<int>& future, const std::string& what) {
    if (future.wait_for(kTimeout) != std::future_status::ready) fail_now(what);
    return future.get();
}

using Steps = std::vector<std::vector<int>>;

// One step thread, two calls: B's chunk becomes due while A's step runs, after it took its chunk.
// Nothing else arrives; B's chunk runs in the next step.
void test_lost_wakeup_one_thread() {
    Worker worker(1);
    HeldSteps steps;
    auto batcher = batcher_on(worker, 32, steps);
    auto a = call(*batcher, 1);
    steps.wait_started(1, "A's step did not start");
    auto b = call(*batcher, 2);
    wait_waiting(*batcher, 1, "B's chunk did not wait");
    wait_queued_jobs(*batcher, 1, "B's chunk queued no job behind A's step");
    steps.release(0);
    CHECK(result(a, "A's chunk did not finish") == 10);
    CHECK((steps.wait_started(2, "B's chunk got no step (lost wakeup, one thread)") == Steps{{1}, {2}}));
    steps.release(1);
    CHECK(result(b, "B's chunk did not finish") == 20);
    CHECK(batcher->stats().steps == 2);
    worker.join();
}

// Two step threads, two calls: A's next chunk becomes due while B's step runs on the other
// thread, after it took its chunk. It runs on the free thread at once, while B's step still runs.
void test_lost_wakeup_two_threads() {
    Worker worker(2);
    HeldSteps steps;
    auto batcher = batcher_on(worker, 32, steps);
    auto a1 = call(*batcher, 1);
    steps.wait_started(1, "A's first step did not start");
    auto b1 = call(*batcher, 2);
    steps.wait_started(2, "B's step did not start on the second thread");
    steps.release(0);
    CHECK(result(a1, "A's first chunk did not finish") == 10);
    auto a2 = call(*batcher, 3);
    CHECK((steps.wait_started(3, "A's next chunk got no step while B's ran (lost wakeup, two threads)") ==
           Steps{{1}, {2}, {3}}));
    steps.open();
    CHECK(result(a2, "A's next chunk did not finish") == 30);
    CHECK(result(b1, "B's chunk did not finish") == 20);
    CHECK(worker.most_queued() <= 2);
    worker.join();
}

// --max-batch 2, one step thread. While A's step runs, B, C and D become due: the next step takes
// B and C and queues a job for D. E becomes due during that step, after it took its chunks, and
// joins D; F becomes due during D and E's step and runs after it. No chunk waits for a later one.
void test_max_batch_boundary() {
    Worker worker(1);
    HeldSteps steps;
    auto batcher = batcher_on(worker, 2, steps);
    auto a = call(*batcher, 1);
    steps.wait_started(1, "A's step did not start");
    auto b = call(*batcher, 2);
    wait_waiting(*batcher, 1, "B's chunk did not wait");
    auto c = call(*batcher, 3);
    wait_waiting(*batcher, 2, "C's chunk did not wait");
    auto d = call(*batcher, 4);
    wait_waiting(*batcher, 3, "D's chunk did not wait");
    wait_queued_jobs(*batcher, 1, "B, C and D queued no job");
    CHECK(batcher->queued_jobs() == 1);  // one job for the three
    steps.release(0);
    CHECK((steps.wait_started(2, "B and C got no step") == Steps{{1}, {2, 3}}));
    wait_waiting(*batcher, 1, "D's chunk was not left for the next step");
    CHECK(batcher->queued_jobs() == 1);  // queued for D by the job that left it
    auto e = call(*batcher, 5);
    wait_waiting(*batcher, 2, "E's chunk did not wait");
    CHECK(batcher->queued_jobs() == 1);  // D's job takes E too
    steps.release(1);
    CHECK((steps.wait_started(3, "D got no step after the max-batch step (lost wakeup at the boundary)") ==
           Steps{{1}, {2, 3}, {4, 5}}));
    auto f = call(*batcher, 6);
    wait_waiting(*batcher, 1, "F's chunk did not wait");
    wait_queued_jobs(*batcher, 1, "F's chunk queued no job of its own (D and E's had started)");
    steps.release(2);
    CHECK((steps.wait_started(4, "F got no step after a full step (lost wakeup at the boundary)") ==
           Steps{{1}, {2, 3}, {4, 5}, {6}}));
    steps.open();
    CHECK(result(a, "A") == 10);
    CHECK(result(b, "B") == 20);
    CHECK(result(c, "C") == 30);
    CHECK(result(d, "D") == 40);
    CHECK(result(e, "E") == 50);
    CHECK(result(f, "F") == 60);
    CHECK(batcher->stats().largest == 2);
    worker.join();
}

// Twenty calls' chunks become due during one step: they queue one step job, not twenty, so a new
// call's start submitted after them is the third job to run (after A's step job and theirs).
void test_no_pile_up() {
    Worker worker(1);
    HeldSteps steps;
    auto batcher = batcher_on(worker, 32, steps);
    auto a = call(*batcher, 1);
    steps.wait_started(1, "A's step did not start");
    std::vector<std::future<int>> calls;
    for (int i = 0; i < 20; ++i) {
        calls.push_back(call(*batcher, 100 + i));
        wait_waiting(*batcher, std::size_t(i + 1), "a chunk did not wait");
    }
    wait_queued_jobs(*batcher, 1, "the twenty chunks queued no job");
    // The count rises before the job reaches the worker: wait for the job itself.
    const auto until = std::chrono::steady_clock::now() + kTimeout;
    while (worker.queued() != 1) {
        if (std::chrono::steady_clock::now() > until) fail_now("the twenty chunks' job did not reach the worker");
        std::this_thread::sleep_for(1ms);
    }
    CHECK(batcher->queued_jobs() == 1);
    CHECK(worker.most_queued() == 1);
    std::promise<std::size_t> start;
    worker.submit([&] { start.set_value(worker.started()); });
    steps.open();
    auto started = start.get_future();
    if (started.wait_for(kTimeout) != std::future_status::ready) fail_now("the call's start did not run");
    CHECK(started.get() == 3);  // A's step job, the twenty calls' step job, then the start
    CHECK(result(a, "A") == 10);
    for (int i = 0; i < 20; ++i) CHECK(result(calls[std::size_t(i)], "a call") == 10 * (100 + i));
    CHECK(batcher->stats().steps == 2);
    worker.join();
}

// A step that fails fails each of its calls; the next steps run.
void test_step_failure() {
    Worker worker(1);
    std::atomic<int> step_count{0};
    Batcher batcher(
        1, 32, [&worker](std::function<void()> job) { worker.submit(std::move(job)); },
        [&](const std::vector<int>& inputs) {
            if (step_count++ == 0) throw std::runtime_error("step failed");
            std::vector<int> outputs;
            for (const int x : inputs) outputs.push_back(10 * x);
            return outputs;
        });
    auto a = call(batcher, 1);
    if (a.wait_for(kTimeout) != std::future_status::ready) fail_now("the failed step's call did not end");
    bool threw = false;
    try {
        (void)a.get();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    auto b = call(batcher, 2);
    CHECK(result(b, "the next step did not run") == 20);
    worker.join();
}

// A job that cannot be queued: the chunk is withdrawn and the call learns of it.
void test_submit_failure() {
    std::atomic<bool> refuse{true};
    Worker worker(1);
    Batcher batcher(
        1, 32,
        [&](std::function<void()> job) {
            if (refuse) throw std::runtime_error("no job");
            worker.submit(std::move(job));
        },
        [](const std::vector<int>& inputs) { return inputs; });
    bool threw = false;
    try {
        (void)batcher.run(1);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(batcher.waiting() == 0);
    CHECK(batcher.queued_jobs() == 0);
    refuse = false;
    CHECK(batcher.run(2) == 2);
    worker.join();
}

// Calls each running many chunks back to back, with steps of random length: every chunk gets its
// own result, no step exceeds --max-batch, and at most one step job per thread is ever queued.
void test_many_calls(int threads, int max_batch) {
    constexpr int kCalls = 16, kChunks = 200;
    Worker worker(threads);
    std::atomic<uint64_t> seed{1};
    Batcher batcher(
        threads, max_batch, [&worker](std::function<void()> job) { worker.submit(std::move(job)); },
        [&](const std::vector<int>& inputs) {
            std::mt19937 random(uint32_t(seed++));
            std::this_thread::sleep_for(std::chrono::microseconds(random() % 300));
            std::vector<int> outputs;
            for (const int x : inputs) outputs.push_back(10 * x);
            return outputs;
        });
    std::vector<std::future<bool>> calls;
    for (int c = 0; c < kCalls; ++c)
        calls.push_back(std::async(std::launch::async, [&batcher, c] {
            bool right = true;
            for (int i = 0; i < kChunks; ++i) right = right && batcher.run(c * kChunks + i) == 10 * (c * kChunks + i);
            return right;
        }));
    for (auto& c : calls) {
        if (c.wait_for(60s) != std::future_status::ready) fail_now("a call's chunks did not all finish");
        CHECK(c.get());
    }
    const auto stats = batcher.stats();
    CHECK(stats.chunks == uint64_t(kCalls * kChunks));
    CHECK(stats.largest <= max_batch);
    CHECK(worker.most_queued() <= std::size_t(threads));
    worker.join();
}

}  // namespace

int main() {
    test_lost_wakeup_one_thread();
    test_lost_wakeup_two_threads();
    test_max_batch_boundary();
    test_no_pile_up();
    test_step_failure();
    test_submit_failure();
    test_many_calls(1, 32);
    test_many_calls(2, 5);
    test_many_calls(4, 3);
    if (failures != 0) {
        std::cerr << "FAIL turn-detection step batcher: " << failures << " checks\n";
        return 1;
    }
    std::cout << "PASS turn-detection step batcher\n";
    return 0;
}
