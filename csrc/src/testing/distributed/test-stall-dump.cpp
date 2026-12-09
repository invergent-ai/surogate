// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Stall diagnostics of the worker threads (utilities/comm.h): the phase table each worker publishes, its dump, the
// age of the oldest non-idle phase, and the native backtrace a poked thread writes while a request is pending (once per
// request and thread, from a thread blocked in a futex wait, whether or not it is in the phase table). CPU only.

#include <catch2/catch_test_macros.hpp>

#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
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

// True once no SIGUSR2 is pending for thread `tid` (the kernel has delivered it: its handler ran or is running).
bool usr2_delivered(long tid) {
    std::ifstream status("/proc/self/task/" + std::to_string(tid) + "/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("SigPnd:", 0) == 0) {
            const unsigned long long pending = std::stoull(line.substr(7), nullptr, 16);
            return (pending & (1ULL << (SIGUSR2 - 1))) == 0;
        }
    }
    return true;  // thread gone
}

// Polls `pred` every 5 ms until it holds or `seconds` pass.
template <class Pred>
bool wait_for(Pred pred, double seconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < end) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
}

}  // namespace

TEST_CASE("Worker phases are dumped with their stage, unit, window and age", "[stall-dump]") {
    using surogate::WorkerPhase;
    surogate::reset_worker_phases();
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

    // The idle guard restores Idle also when the scope is left by an exception.
    try {
        const surogate::WorkerPhaseIdleGuard guard{60};
        surogate::set_worker_phase(60, WorkerPhase::ForwardUnit, 1, 2, 3);
        throw std::runtime_error("work item failed");
    } catch (const std::runtime_error&) {
    }
    REQUIRE(surogate::oldest_worker_phase_age() < 0.02);

    // A reset clears the table: nothing is listed.
    surogate::reset_worker_phases();
    std::FILE* g = std::tmpfile();
    REQUIRE(g != nullptr);
    surogate::dump_worker_phases(g, "after reset");
    const std::string empty = read_all(g);
    std::fclose(g);
    REQUIRE(empty.find("worker 60 ") == std::string::npos);
    REQUIRE(empty.find("worker 61 ") == std::string::npos);
}

TEST_CASE("A poked thread writes its backtrace once per request", "[stall-dump]") {
    using surogate::WorkerPhase;
    surogate::reset_worker_phases();
    surogate::install_poke_handler();
    std::mutex mu;
    std::condition_variable cv;
    bool go = false;
    std::atomic<int> parked{0};
    constexpr int kThreads = 3;  // threads 0 and 1 report phases; thread 2 is not in the phase table
    std::vector<long> tids(kThreads, 0);
    std::vector<std::thread> workers;
    for (int i = 0; i < kThreads; ++i) {
        workers.emplace_back([&, i] {
            tids[static_cast<std::size_t>(i)] = static_cast<long>(::syscall(SYS_gettid));
            if (i < 2) surogate::set_worker_phase(50 + i, WorkerPhase::BackwardUnit, i, 0, 0);
            std::unique_lock<std::mutex> lock(mu);
            parked.fetch_add(1);
            cv.wait(lock, [&] { return go; });  // a futex wait: the poke interrupts it, the predicate re-checks
        });
    }
    REQUIRE(wait_for([&] { return parked.load() == kThreads; }, 10.0));

    auto poke_all = [&] {
        for (auto& t : workers) pthread_kill(t.native_handle(), SIGUSR2);
        return wait_for(
            [&] {
                for (long tid : tids)
                    if (!usr2_delivered(tid)) return false;
                return true;
            },
            10.0);
    };

    // Capture fd 2 (the handler writes there directly).
    std::FILE* cap = std::tmpfile();
    REQUIRE(cap != nullptr);
    std::fflush(stderr);
    const int saved = ::dup(2);
    REQUIRE(saved >= 0);
    REQUIRE(::dup2(::fileno(cap), 2) >= 0);
    auto captured = [&] {  // what fd 2 received so far (read through /proc: the FILE position stays untouched)
        std::ifstream in("/proc/self/fd/" + std::to_string(::fileno(cap)));
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };

    // No request pending: a poke writes nothing.
    const bool quiet_delivered = poke_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // a handler that was entered has returned
    const std::string quiet = captured();

    // A request: every poked thread writes one header and its frames; a second poke round adds nothing.
    surogate::request_worker_backtraces();
    const bool first_delivered = poke_all();
    const std::string head = "[stall-dump] backtrace of thread ";
    const bool all_written = wait_for([&] { return count(captured(), head) >= kThreads; }, 10.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the last frame lines
    const bool second_delivered = poke_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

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
    surogate::reset_worker_phases();

    INFO(text);
    REQUIRE(quiet_delivered);
    REQUIRE(first_delivered);
    REQUIRE(second_delivered);
    REQUIRE(quiet.empty());
    REQUIRE(all_written);
    REQUIRE(count(text, head) == static_cast<std::size_t>(kThreads));
    for (long tid : tids) {
        const std::string header = head + std::to_string(tid) + ":\n";
        REQUIRE(count(text, header) == 1);
        // backtrace_symbols_fd writes the frames right after the header (output serialised between threads):
        // the next line is a frame "<object>(<symbol>+<offset>) [<address>]" or "<object>(+<offset>)[<address>]".
        const std::size_t at = text.find(header) + header.size();
        const std::string next = text.substr(at, text.find('\n', at) - at);
        INFO(next);
        REQUIRE(next.find("[0x") != std::string::npos);
        REQUIRE(next.rfind("[stall-dump]", 0) == std::string::npos);
    }
}
