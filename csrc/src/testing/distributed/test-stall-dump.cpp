// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Stall diagnostics of the worker threads (utilities/comm.h): the phase table each worker publishes, its dump, the
// age of the oldest non-idle phase, and the native backtrace a poked thread writes while a request is pending (once per
// request and thread, from a thread blocked in a futex wait, whether or not it is in the phase table). CPU only.

#include <catch2/catch_test_macros.hpp>

#include <link.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <functional>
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
        std::this_thread::sleep_for(std::chrono::milliseconds(30));  // old enough to count if the guard did nothing
        REQUIRE(surogate::oldest_worker_phase_age() >= 0.02);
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
    // The cleanup runs also when a REQUIRE fails: fd 2 restored,
    // threads released and joined (a joinable std::thread must not be destroyed), request expired, table cleared.
    std::FILE* cap = nullptr;
    int saved = -1;
    struct Cleanup {
        std::function<void()> run;
        ~Cleanup() { run(); }
    } cleanup{[&] {
        if (saved >= 0) {
            std::fflush(stderr);
            ::dup2(saved, 2);
            ::close(saved);
            saved = -1;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            go = true;
        }
        cv.notify_all();
        for (auto& t : workers)
            if (t.joinable()) t.join();
        surogate::cancel_worker_backtraces();
        surogate::reset_worker_phases();
        if (cap != nullptr) std::fclose(cap);
        cap = nullptr;
    }};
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
    cap = std::tmpfile();
    REQUIRE(cap != nullptr);
    std::fflush(stderr);
    saved = ::dup(2);
    REQUIRE(saved >= 0);
    REQUIRE(::dup2(::fileno(cap), 2) >= 0);
    auto captured = [&] {  // what fd 2 received so far (read through /proc: the FILE position stays untouched)
        std::ifstream in("/proc/self/fd/" + std::to_string(::fileno(cap)));
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const std::string head = "[stall-dump] backtrace of thread ";

    // No request pending: a poke writes nothing (other libraries' threads may write to fd 2; none of it is ours).
    const bool quiet_delivered = poke_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // a handler that was entered has returned
    const std::string quiet = captured();

    // A request: every poked thread writes one header and its frames; a second poke round adds nothing.
    surogate::request_worker_backtraces();
    const bool first_delivered = poke_all();
    const bool all_written = wait_for([&] { return count(captured(), head) >= kThreads; }, 10.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the last frame lines
    const bool second_delivered = poke_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    // An expired request: a third round writes nothing either.
    surogate::cancel_worker_backtraces();
    const bool third_delivered = poke_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    std::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    saved = -1;
    const std::string text = read_all(cap);

    INFO(text);
    REQUIRE(quiet_delivered);
    REQUIRE(first_delivered);
    REQUIRE(second_delivered);
    REQUIRE(third_delivered);
    REQUIRE(quiet.find("[stall-dump]") == std::string::npos);
    REQUIRE(all_written);
    REQUIRE(count(text, head) == static_cast<std::size_t>(kThreads));
    for (long tid : tids) REQUIRE(count(text, head + std::to_string(tid) + ":\n") == 1);

    // Each thread's block is contiguous: its header, then only frame lines "<object>(+0x<offset>)[0x<pc>]" (or
    // "?[0x<pc>]") up to the next header; at least one frame per header. Interleaved output would break a line.
    std::vector<std::string> ours;
    {
        std::stringstream lines(text);
        std::string line;
        bool in_block = false;
        while (std::getline(lines, line)) {
            if (line.rfind(head, 0) == 0) {
                in_block = true;
                ours.push_back(line);
            } else if (in_block && line.rfind("[stall-dump]", 0) != 0 && line.find("[0x") != std::string::npos &&
                       line.back() == ']') {
                ours.push_back(line);
            } else {
                in_block = false;  // someone else's line
            }
        }
    }
    std::size_t frames = 0;
    for (std::size_t i = 0; i < ours.size(); ++i) {
        if (ours[i].rfind(head, 0) == 0) {
            INFO(ours[i]);
            REQUIRE(i + 1 < ours.size());
            REQUIRE(ours[i + 1].rfind(head, 0) != 0);  // a frame follows the header
        } else {
            ++frames;
            REQUIRE(count(ours[i], "[0x") == 1);  // one frame per line
        }
    }
    REQUIRE(frames >= static_cast<std::size_t>(kThreads));
    // The frames name their objects (_dl_find_object found them), not only "?[0x...]".
    std::size_t named = 0;
    for (const auto& line : ours) named += line.find("(+0x") != std::string::npos ? 1 : 0;
    REQUIRE(named >= static_cast<std::size_t>(kThreads));
}

namespace {
std::atomic<bool> g_in_iterate{false};
std::atomic<bool> g_leave_iterate{false};
int hold_loader_lock(struct dl_phdr_info*, std::size_t, void*) {
    // dl_iterate_phdr holds the loader's write lock while it runs this callback.
    g_in_iterate.store(true);
    while (!g_leave_iterate.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return 1;  // stop after the first object
}
}  // namespace

TEST_CASE("A poked thread writes its frames while another thread holds the loader's lock", "[stall-dump]") {
    // The helper holds the loader's write lock (dl_iterate_phdr). An unwinder or frame lookup that walks the objects
    // with dl_iterate_phdr would block here until the helper leaves the callback; the handler must not. (dladdr and
    // backtrace_symbols_fd take the other loader lock, dl_load_lock, which a test cannot hold without a library whose
    // constructor blocks; the handler calls neither.)
    surogate::reset_worker_phases();
    surogate::install_poke_handler();
    std::mutex mu;
    std::condition_variable cv;
    bool go = false;
    std::atomic<long> tid{0};
    std::FILE* cap = nullptr;
    int saved = -1;
    std::thread worker;
    std::thread holder;
    struct Cleanup {
        std::function<void()> run;
        ~Cleanup() { run(); }
    } cleanup{[&] {
        g_leave_iterate.store(true);
        if (holder.joinable()) holder.join();
        if (saved >= 0) {
            std::fflush(stderr);
            ::dup2(saved, 2);
            ::close(saved);
            saved = -1;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            go = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        surogate::cancel_worker_backtraces();
        surogate::reset_worker_phases();
        if (cap != nullptr) std::fclose(cap);
        cap = nullptr;
        g_in_iterate.store(false);
        g_leave_iterate.store(false);
    }};
    worker = std::thread([&] {
        tid.store(static_cast<long>(::syscall(SYS_gettid)));
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return go; });
    });
    REQUIRE(wait_for([&] { return tid.load() != 0; }, 10.0));
    cap = std::tmpfile();
    REQUIRE(cap != nullptr);
    std::fflush(stderr);
    saved = ::dup(2);
    REQUIRE(saved >= 0);
    REQUIRE(::dup2(::fileno(cap), 2) >= 0);

    holder = std::thread([] { ::dl_iterate_phdr(hold_loader_lock, nullptr); });
    const bool holding = wait_for([] { return g_in_iterate.load(); }, 10.0);
    surogate::request_worker_backtraces();
    pthread_kill(worker.native_handle(), SIGUSR2);
    const std::string header = "[stall-dump] backtrace of thread " + std::to_string(tid.load()) + ":\n";
    const bool written = wait_for(
        [&] {
            std::ifstream in("/proc/self/fd/" + std::to_string(::fileno(cap)));
            std::stringstream ss;
            ss << in.rdbuf();
            const std::string text = ss.str();
            const std::size_t at = text.find(header);
            return at != std::string::npos && text.find("]\n", at + header.size()) != std::string::npos;
        },
        5.0);
    g_leave_iterate.store(true);  // release the loader lock before any check can throw
    holder.join();
    std::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    saved = -1;
    const std::string text = read_all(cap);
    INFO(text);
    REQUIRE(holding);
    REQUIRE(written);
}
