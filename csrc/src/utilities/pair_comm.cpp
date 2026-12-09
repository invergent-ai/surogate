// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#include "pair_comm.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include <mutex>
#include <set>

#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cuda_runtime.h>
#include <fmt/core.h>
#include <nccl.h>

#include "comm.h"
#include "dtype.h"
#include "utils.h"

namespace {

using Clock = std::chrono::steady_clock;

ncclDataType_t nccl_dtype(ETensorDType dtype) {
    switch (dtype) {
        case ETensorDType::FP32: return ncclFloat32;
        case ETensorDType::BF16: return ncclBfloat16;
        case ETensorDType::FP16: return ncclFloat16;
        case ETensorDType::INT32: return ncclInt32;
        default: break;
    }
    throw std::invalid_argument("PairCommunicator: unsupported dtype for a sum");
}

bool expired(Clock::time_point start, double timeout_s) {
    return timeout_s > 0.0 && std::chrono::duration<double>(Clock::now() - start).count() > timeout_s;
}

/// Makes `device` current for the scope and restores the caller's device after (teardown runs on any thread).
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        if (cudaGetDevice(&mPrev) != cudaSuccess) mPrev = -1;
        if (mPrev != device) (void)cudaSetDevice(device);
    }
    ~DeviceScope() {
        if (mPrev >= 0) (void)cudaSetDevice(mPrev);
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int mPrev = -1;
};

// The waits poll the NCCL state every 0.5 ms; the link every this many polls (~10 ms).
constexpr int kLinkCheckEvery = 20;

// Every live PeerLink, so a fork() child drops its copies of their descriptors (a child that outlives its parent
// would otherwise keep the link open, and the peers would wait for their timeout). The registry mutex is held across
// fork (prepare / parent / child handlers), so the child sees a consistent set.
std::mutex& link_registry_mutex() {
    static std::mutex m;
    return m;
}
std::set<PeerLink*>& link_registry() {
    static std::set<PeerLink*> links;
    return links;
}
void register_fork_handlers_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        const int rc = pthread_atfork([] { link_registry_mutex().lock(); },
                       [] { link_registry_mutex().unlock(); },
                       [] {
                           for (PeerLink* l : link_registry())
                               l->forget_in_child();
                           link_registry_mutex().unlock();
                       });
        if (rc != 0) throw std::runtime_error("PeerLink: pthread_atfork failed");
    });
}

}  // namespace

PeerLink::PeerLink(std::vector<int> fds) : mFds(std::move(fds)) {
    for (int fd : mFds) {
        if (fd < 0) {
            // Owned from the start: the valid ones close, so the peers do not wait on a link that never starts.
            close_all();
            throw std::invalid_argument("PeerLink: invalid socket descriptor");
        }
    }
    try {
        register_fork_handlers_once();
        std::lock_guard<std::mutex> lock(link_registry_mutex());
        link_registry().insert(this);
    } catch (...) {
        close_all();  // the destructor does not run for a throwing constructor
        throw;
    }
}

PeerLink::~PeerLink() {
    close_all();
    std::lock_guard<std::mutex> lock(link_registry_mutex());
    link_registry().erase(this);
}

void PeerLink::forget_in_child() noexcept {
    mDead.store(true, std::memory_order_release);
    for (int& fd : mFds) {
        if (fd >= 0) {
            ::close(fd);  // close only: a shutdown would end the parent's connection too
            fd = -1;
        }
    }
}

bool PeerLink::alive() {
    if (mDead.load(std::memory_order_acquire)) return false;
    if (mFds.empty()) return true;
    std::vector<pollfd> p(mFds.size());
    for (std::size_t i = 0; i < mFds.size(); ++i)
        p[i] = pollfd{mFds[i], static_cast<short>(POLLIN | POLLRDHUP), 0};
    const int n = ::poll(p.data(), p.size(), 0);
    if (n < 0) {
        if (errno == EINTR) return true;
        mDead.store(true, std::memory_order_release);
        return false;
    }
    for (std::size_t i = 0; i < p.size(); ++i) {
        const short ev = p[i].revents;
        if (ev & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) {
            mDead.store(true, std::memory_order_release);
            return false;
        }
        if (ev & POLLIN) {
            // The link carries no data: readable means end of stream (0) or an error.
            char c = 0;
            const ssize_t r = ::recv(mFds[i], &c, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                mDead.store(true, std::memory_order_release);
                return false;
            }
        }
    }
    return true;
}

void PeerLink::close_all() noexcept {
    mDead.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lock(link_registry_mutex(), std::defer_lock);
    try {
        lock.lock();  // not while a fork copies the descriptor table
    } catch (...) {
    }
    for (int& fd : mFds) {
        if (fd >= 0) {
            ::shutdown(fd, SHUT_RDWR);
            ::close(fd);
            fd = -1;
        }
    }
}

void PairCommunicator::check_link(const char* what, int& countdown) {
    if (!mLink || --countdown > 0) return;
    countdown = kLinkCheckEvery;
    if (mLink->alive()) return;
    abort();
    throw std::runtime_error(fmt::format("PairCommunicator: {} on GPU {} (rank {} / {}): another pipeline left (its "
                                         "link to this one closed: it aborted, exited or the connection failed)",
                                         what, mDevice, mRank, mSize));
}

PairCommunicator::PairCommunicator(const void* nccl_id, int rank, int size, int device, double timeout_s,
                                   double init_timeout_s, std::shared_ptr<PeerLink> link)
    : mRank(rank), mSize(size), mDevice(device), mTimeout(timeout_s), mLink(std::move(link)) {
    if (size < 1 || rank < 0 || rank >= size) {
        throw std::invalid_argument(fmt::format("PairCommunicator: rank {} of size {}", rank, size));
    }
    CUDA_CHECK(cudaSetDevice(mDevice));
    ncclUniqueId id;
    std::memcpy(&id, nccl_id, sizeof(id));
    // Non-blocking: an absent peer ends in the timeout below instead of a hang inside the init.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.blocking = 0;
    ncclResult_t r = ncclCommInitRankConfig(&mComm, mSize, id, mRank, &config);
    if (r != ncclSuccess && r != ncclInProgress) {
        if (mComm) ncclCommAbort(mComm);
        mComm = nullptr;
        throw std::runtime_error(fmt::format("PairCommunicator: init failed: {}", ncclGetErrorString(r)));
    }
    const double init_timeout = init_timeout_s < 0.0 ? mTimeout : init_timeout_s;
    const auto start = Clock::now();
    int countdown = kLinkCheckEvery;
    while (true) {
        ncclResult_t state = ncclSuccess;
        ncclCommGetAsyncError(mComm, &state);
        if (state == ncclSuccess) break;
        check_link("init", countdown);
        if (state != ncclInProgress || expired(start, init_timeout)) {
            ncclCommAbort(mComm);
            mComm = nullptr;
            throw std::runtime_error(fmt::format(
                "PairCommunicator: init of rank {} / {} on GPU {} {} ({})", mRank, mSize, mDevice,
                state == ncclInProgress ? "timed out waiting for the peers" : "failed", ncclGetErrorString(state)));
        }
        ::surogate::tick_watchdog_heartbeat();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

PairCommunicator::~PairCommunicator() {
    abort();
}

int PairCommunicator::nccl_version() {
    int v = 0;
    ncclGetVersion(&v);
    return v;
}

void* PairCommunicator::scratch(std::size_t bytes) {
    if (bytes > mScratchBytes) {
        if (mScratch) CUDA_CHECK(cudaFree(mScratch));
        mScratch = nullptr;
        mScratchBytes = 0;
        CUDA_CHECK(cudaMalloc(&mScratch, bytes));
        mScratchBytes = bytes;
    }
    return mScratch;
}

void PairCommunicator::wait(cudaStream_t stream, const char* what, double timeout_s) {
    // An enqueue on a non-blocking communicator may still be in progress on the host side, then the stream runs it.
    const double timeout = timeout_s < 0.0 ? mTimeout : timeout_s;
    const auto start = Clock::now();
    int countdown = kLinkCheckEvery;
    while (true) {
        ncclResult_t state = ncclSuccess;
        ncclCommGetAsyncError(mComm, &state);
        if (state != ncclSuccess && state != ncclInProgress) {
            abort();
            throw std::runtime_error(fmt::format("PairCommunicator: {} failed on GPU {} (rank {} / {}): {}", what,
                                                 mDevice, mRank, mSize, ncclGetErrorString(state)));
        }
        if (state == ncclSuccess) {
            const cudaError_t q = cudaStreamQuery(stream);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) {
                abort();
                CUDA_CHECK(q);
            }
        }
        check_link(what, countdown);
        if (expired(start, timeout)) {
            abort();
            throw std::runtime_error(fmt::format(
                "PairCommunicator: {} on GPU {} (rank {} / {}) did not finish in {:.0f} s (peer gone or hung)", what,
                mDevice, mRank, mSize, timeout));
        }
        ::surogate::tick_watchdog_heartbeat();
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
}

void PairCommunicator::check_link_before(const char* what) {
    // A peer that left before this exchange starts may still complete it: over shared memory its last posted data
    // stays readable. Refuse to start. (A peer that leaves after finishing the exchange with us is not refused: the
    // waits only watch the link while the exchange is still running.)
    if (!mLink || mLink->alive()) return;
    abort();
    throw std::runtime_error(fmt::format("PairCommunicator: {} on GPU {} (rank {} / {}): another pipeline left before "
                                         "this exchange started (its link to this one closed)",
                                         what, mDevice, mRank, mSize));
}

void PairCommunicator::all_reduce_sum(void* data, std::size_t count, ETensorDType dtype, cudaStream_t stream) {
    if (!mComm) throw std::runtime_error("PairCommunicator: used after teardown");
    check_link_before("all-reduce");
    if (count == 0) return;
    const ncclResult_t r = ncclAllReduce(data, data, count, nccl_dtype(dtype), ncclSum, mComm, stream);
    if (r != ncclSuccess && r != ncclInProgress) {
        abort();
        throw std::runtime_error(fmt::format("PairCommunicator: all-reduce enqueue failed: {}", ncclGetErrorString(r)));
    }
    wait(stream, "all-reduce");
}

void PairCommunicator::all_reduce_sum_host(double* values, std::size_t n, cudaStream_t stream, double timeout_s) {
    if (!mComm) throw std::runtime_error("PairCommunicator: used after teardown");
    check_link_before("host all-reduce");
    if (n == 0) return;
    void* dev = scratch(n * sizeof(double));
    CUDA_CHECK(cudaMemcpyAsync(dev, values, n * sizeof(double), cudaMemcpyHostToDevice, stream));
    const ncclResult_t r = ncclAllReduce(dev, dev, n, ncclFloat64, ncclSum, mComm, stream);
    if (r != ncclSuccess && r != ncclInProgress) {
        abort();
        throw std::runtime_error(fmt::format("PairCommunicator: all-reduce enqueue failed: {}", ncclGetErrorString(r)));
    }
    wait(stream, "host all-reduce", timeout_s);
    CUDA_CHECK(cudaMemcpyAsync(values, dev, n * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void PairCommunicator::all_reduce_max_host(std::int64_t* values,
                                           std::size_t n,
                                           cudaStream_t stream,
                                           double timeout_s) {
    if (!mComm) throw std::runtime_error("PairCommunicator: used after teardown");
    check_link_before("host max all-reduce");
    if (n == 0) return;
    void* dev = scratch(n * sizeof(std::int64_t));
    CUDA_CHECK(cudaMemcpyAsync(dev, values, n * sizeof(std::int64_t), cudaMemcpyHostToDevice, stream));
    const ncclResult_t r = ncclAllReduce(dev, dev, n, ncclInt64, ncclMax, mComm, stream);
    if (r != ncclSuccess && r != ncclInProgress) {
        abort();
        throw std::runtime_error(fmt::format("PairCommunicator: all-reduce enqueue failed: {}", ncclGetErrorString(r)));
    }
    wait(stream, "host max all-reduce", timeout_s);
    CUDA_CHECK(cudaMemcpyAsync(values, dev, n * sizeof(std::int64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<std::uint64_t> PairCommunicator::all_gather_host(std::uint64_t value, cudaStream_t stream) {
    if (!mComm) throw std::runtime_error("PairCommunicator: used after teardown");
    check_link_before("all-gather");
    const std::size_t n = static_cast<std::size_t>(mSize);
    auto* dev = static_cast<std::uint64_t*>(scratch((n + 1) * sizeof(std::uint64_t)));
    CUDA_CHECK(cudaMemcpyAsync(dev + n, &value, sizeof(value), cudaMemcpyHostToDevice, stream));
    const ncclResult_t r = ncclAllGather(dev + n, dev, 1, ncclUint64, mComm, stream);
    if (r != ncclSuccess && r != ncclInProgress) {
        abort();
        throw std::runtime_error(fmt::format("PairCommunicator: all-gather enqueue failed: {}", ncclGetErrorString(r)));
    }
    wait(stream, "all-gather");
    std::vector<std::uint64_t> out(n);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, n * sizeof(std::uint64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

void PairCommunicator::destroy() {
    if (!mComm) return;
    DeviceScope scope(mDevice);
    ncclResult_t r = ncclCommFinalize(mComm);
    const auto start = Clock::now();
    while (r == ncclSuccess || r == ncclInProgress) {
        ncclResult_t state = ncclSuccess;
        ncclCommGetAsyncError(mComm, &state);
        if (state == ncclSuccess) break;
        // A peer that left (its link closed) will not finalize with us: abort instead of waiting out the limit.
        if (state != ncclInProgress || (mLink && !mLink->alive()) ||
            expired(start, mTimeout > 0.0 ? std::min(mTimeout, 120.0) : 120.0)) {
            r = state == ncclInProgress ? ncclSystemError : state;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (r == ncclSuccess || r == ncclInProgress) {
        ncclCommDestroy(mComm);
    } else {
        ncclCommAbort(mComm);
    }
    mComm = nullptr;
    if (mScratch) (void)cudaFree(mScratch);
    mScratch = nullptr;
    mScratchBytes = 0;
}

void PairCommunicator::abort() {
    if (!mComm && !mScratch) return;
    DeviceScope scope(mDevice);
    if (mComm) {
        ncclCommAbort(mComm);
        mComm = nullptr;
    }
    if (mScratch) {
        (void)cudaFree(mScratch);
        mScratch = nullptr;
        mScratchBytes = 0;
    }
}
