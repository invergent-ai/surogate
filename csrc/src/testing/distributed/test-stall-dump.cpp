// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Stall diagnostics of the worker threads (utilities/comm.h): the phase table each worker publishes, its dump, the
// age of the oldest non-idle phase, and the native backtrace a poked thread writes while a request is pending (once per
// request, from a thread blocked in a futex wait). CPU only.

#include <catch2/catch_test_macros.hpp>

#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "utilities/comm.h"

namespace {

std::string read_all(std::FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[4096];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    return out;
}

std::size_t count(const std::string& text, const std::string& needle) {
    std::size_t c = 0;
    for (std::size_t p = text.find(needle); p != std::string::npos; p = text.find(needle, p + 1)) ++c;
    return c;
}

}  // namespace

TEST_CASE("Worker phases are dumped with their stage, unit, window and age", "[stall-dump]") {
    using surogate::WorkerPhase;
    surogate::set_worker_phase(60, WorkerPhase::BackwardReforward, 3, 17, 2);
    surogate::set_worker_phase(61, WorkerPhase::SnapshotSave, 5, 9, 4);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    REQUIRE(surogate::oldest_worker_phase_age() >= 0.02);

    std::FILE* f = std::tmpfile();
    REQUIRE(f != nullptr);
    surogate::dump_worker_phases(f, "test dump");
    const std::string text = read_all(f);
    std::fclose(f);
    REQUIRE(text.find("[stall-dump] test dump; worker phases:") != std::string::npos);
    REQUIRE(text.find("worker 60 tid ") != std::string::npos);
    REQUIRE(text.find("backward-reforward stage 3 unit 17 window 2 for ") != std::string::npos);
    REQUIRE(text.find("worker 61 tid ") != std::string::npos);
    REQUIRE(text.find("chunk-snapshot-save stage 5 unit 9 window 4 for ") != std::string::npos);
    REQUIRE(text.find("worker 62 ") == std::string::npos);  // never reported: not listed

    // Idle workers do not count toward the oldest phase age.
    surogate::set_worker_phase(60, WorkerPhase::Idle);
    surogate::set_worker_phase(61, WorkerPhase::Idle);
    REQUIRE(surogate::oldest_worker_phase_age() < 0.02);
}

TEST_CASE("A poked worker writes its backtrace once per request", "[stall-dump]") {
    using surogate::WorkerPhase;
    surogate::install_poke_handler();
    std::mutex mu;
    std::condition_variable cv;
    bool go = false;
    std::atomic<int> parked{0};
    std::vector<long> tids(2, 0);
    std::vector<std::thread> workers;
    for (int i = 0; i < 2; ++i) {
        workers.emplace_back([&, i] {
            tids[static_cast<std::size_t>(i)] = static_cast<long>(::syscall(SYS_gettid));
            surogate::set_worker_phase(50 + i, WorkerPhase::BackwardUnit, i, 0, 0);
            std::unique_lock<std::mutex> lock(mu);
            parked.fetch_add(1);
            cv.wait(lock, [&] { return go; });  // a futex wait: the poke interrupts it, the predicate re-checks
        });
    }
    while (parked.load() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Capture fd 2 (the handler writes there directly).
    std::FILE* cap = std::tmpfile();
    REQUIRE(cap != nullptr);
    std::fflush(stderr);
    const int saved = ::dup(2);
    REQUIRE(::dup2(::fileno(cap), 2) >= 0);

    // No request pending: a poke writes nothing.
    for (auto& t : workers) pthread_kill(t.native_handle(), SIGUSR2);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    surogate::request_worker_backtraces();
    for (int round = 0; round < 2; ++round) {  // the second round answers nothing new
        for (auto& t : workers) pthread_kill(t.native_handle(), SIGUSR2);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    std::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    const std::string text = read_all(cap);
    std::fclose(cap);

    {
        std::lock_guard<std::mutex> lock(mu);
        go = true;
    }
    cv.notify_all();
    for (auto& t : workers) t.join();
    surogate::set_worker_phase(50, WorkerPhase::Idle);
    surogate::set_worker_phase(51, WorkerPhase::Idle);

    INFO(text);
    INFO("tids " << tids[0] << " " << tids[1]);
    REQUIRE(count(text, "[stall-dump] backtrace of thread ") == 2);
    for (long tid : tids) {
        REQUIRE(count(text, "[stall-dump] backtrace of thread " + std::to_string(tid) + ":\n") == 1);
    }
    // backtrace_symbols_fd writes at least one frame line per thread after its header.
    REQUIRE(text.size() > 2 * std::string("[stall-dump] backtrace of thread 0:\n").size() + 20);
}
