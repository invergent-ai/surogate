// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The turn-detection server's slot sizing (serve/turns/placement.h): the bytes a pool of call
// slots takes from PyTorch's caching allocator, the budget under --gpu-memory-limit-mib, and how
// many slots fit with the 1024 MiB margin. CPU only.
#include "placement.h"

#include <iostream>

using namespace sinfer::turns;

namespace {

int failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n"; \
            ++failures;                                                                  \
        }                                                                                \
    } while (0)

void test_pool_bytes() {
    // One slot: 24 convolution states [8192, 4] bf16 (64 KiB) in one 2 MiB small segment, 24
    // recurrent states [32, 128, 128] fp32 (2 MiB) ten to a 20 MiB segment, 16 key and value
    // tensors [4, 16000, 256] bf16 (31.25 MiB) in 32 MiB segments of their own.
    CHECK(pool_bytes(1, 16000) == 2 * kMiB + 3 * 20 * kMiB + 16 * 32 * kMiB);
    // 4 slots: convolution states of 256 KiB, eight to a small segment; recurrent states of 8 MiB,
    // two to a 20 MiB segment; keys and values of 125 MiB, 126 MiB segments.
    CHECK(pool_bytes(4, 16000) == 3 * 2 * kMiB + 12 * 20 * kMiB + 16 * 126 * kMiB);
    // 26 slots: convolution states of 1.625 MiB, twelve to a 20 MiB segment; recurrent states of
    // 52 MiB and keys and values of 812.5 MiB in segments of their own (814 MiB).
    CHECK(pool_bytes(26, 16000) == 2 * 20 * kMiB + 24 * 52 * kMiB + 16 * 814 * kMiB);
    CHECK(pool_bytes(26, 16000) == 14312 * kMiB);
    for (int slots = 1; slots < 64; ++slots) CHECK(pool_bytes(slots, 16000) < pool_bytes(slots + 1, 16000));
    CHECK(pool_bytes(8, 8000) < pool_bytes(8, 16000));
}

void test_budget() {
    // No limit: the device's free memory.
    CHECK(budget_free(5000 * kMiB, 20000 * kMiB, 0) == 5000 * kMiB);
    // A limit: what is left of it, and never more than the device has free.
    CHECK(budget_free(20000 * kMiB, 9000 * kMiB, 12000 * kMiB) == 3000 * kMiB);
    CHECK(budget_free(1000 * kMiB, 9000 * kMiB, 12000 * kMiB) == 1000 * kMiB);
    CHECK(budget_free(20000 * kMiB, 13000 * kMiB, 12000 * kMiB) == 0);
}

void test_pool_slots_that_fit() {
    CHECK(pool_slots_that_fit(0, 16000, 256) == 0);
    CHECK(pool_slots_that_fit(kPlacementMargin, 16000, 256) == 0);
    CHECK(pool_slots_that_fit(kPlacementMargin + pool_bytes(1, 16000) - 1, 16000, 256) == 0);
    CHECK(pool_slots_that_fit(kPlacementMargin + pool_bytes(1, 16000), 16000, 256) == 1);
    CHECK(pool_slots_that_fit(kPlacementMargin + pool_bytes(26, 16000), 16000, 256) == 26);
    CHECK(pool_slots_that_fit(kPlacementMargin + pool_bytes(27, 16000) - 1, 16000, 256) == 26);
    CHECK(pool_slots_that_fit(kPlacementMargin + pool_bytes(26, 16000), 16000, 8) == 8);
}

}  // namespace

int main() {
    test_pool_bytes();
    test_budget();
    test_pool_slots_that_fit();
    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "PASS turn-detection placement\n";
    return 0;
}
