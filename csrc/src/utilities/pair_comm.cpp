// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//

#include "pair_comm.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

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

}  // namespace

PairCommunicator::PairCommunicator(const void* nccl_id, int rank, int size, int device, double timeout_s,
                                   double init_timeout_s)
    : mRank(rank), mSize(size), mDevice(device), mTimeout(timeout_s) {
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
    while (true) {
        ncclResult_t state = ncclSuccess;
        ncclCommGetAsyncError(mComm, &state);
        if (state == ncclSuccess) break;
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

void PairCommunicator::all_reduce_sum(void* data, std::size_t count, ETensorDType dtype, cudaStream_t stream) {
    if (!mComm) throw std::runtime_error("PairCommunicator: used after teardown");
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
        if (state != ncclInProgress || expired(start, mTimeout > 0.0 ? std::min(mTimeout, 120.0) : 120.0)) {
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
