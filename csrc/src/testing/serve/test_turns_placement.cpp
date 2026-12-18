// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// The turn-detection server's slot sizing (serve/turns/placement.h): the bytes a call slot takes
// from PyTorch's caching allocator, the budget under --gpu-memory-limit-mib, and how many slots
// fit with the 1024 MiB margin. CPU only.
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

void test_allocator_bytes() {
    CHECK(allocator_bytes(1) == 512);
    CHECK(allocator_bytes(512) == 512);
    CHECK(allocator_bytes(513) == 1024);
    CHECK(allocator_bytes(64 * 1024) == 64 * 1024);          // small pool, shares 2 MiB segments
    CHECK(allocator_bytes(2 * kMiB) == 2 * kMiB);            // shares 20 MiB segments
    CHECK(allocator_bytes(10 * kMiB - 512) == 10 * kMiB - 512);
    CHECK(allocator_bytes(10 * kMiB) == 10 * kMiB);           // own segment, already 2 MiB aligned
    CHECK(allocator_bytes(32768000) == 32 * kMiB);            // own segment, rounded up to 2 MiB
}

void test_slot_bytes() {
    // 24 DeltaNet layers: conv [8192, 4] bf16 (64 KiB) and state [32, 128, 128] fp32 (2 MiB);
    // 8 attention layers: K and V [4, 16000, 256] bf16 (31.25 MiB, 32 MiB segments).
    CHECK(slot_bytes(16000) == 24 * (64 * 1024 + 2 * kMiB) + 16 * 32 * kMiB);
    CHECK(slot_bytes(16000) == std::size_t(561.5 * kMiB));
    CHECK(slot_bytes(8000) < slot_bytes(16000));
    CHECK(slot_bytes_bound(16000) == slot_bytes(16000) + 22 * kMiB);
}

void test_budget() {
    // No limit: the device's free memory.
    CHECK(budget_free(5000 * kMiB, 20000 * kMiB, 0) == 5000 * kMiB);
    // A limit: what is left of it, and never more than the device has free.
    CHECK(budget_free(20000 * kMiB, 9000 * kMiB, 12000 * kMiB) == 3000 * kMiB);
    CHECK(budget_free(1000 * kMiB, 9000 * kMiB, 12000 * kMiB) == 1000 * kMiB);
    CHECK(budget_free(20000 * kMiB, 13000 * kMiB, 12000 * kMiB) == 0);
}

void test_slots_that_fit() {
    const std::size_t slot = slot_bytes(16000);
    CHECK(slots_that_fit(0, slot) == 0);
    CHECK(slots_that_fit(kPlacementMargin, slot) == 0);
    CHECK(slots_that_fit(kPlacementMargin + slot - 1, slot) == 0);
    CHECK(slots_that_fit(kPlacementMargin + slot, slot) == 1);
    CHECK(slots_that_fit(kPlacementMargin + 10 * slot + 1, slot) == 10);
    CHECK(slots_that_fit(5 * kMiB, 0) == 0);
}

}  // namespace

int main() {
    test_allocator_bytes();
    test_slot_bytes();
    test_budget();
    test_slots_that_fit();
    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "PASS turn-detection placement\n";
    return 0;
}
