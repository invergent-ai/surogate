#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::runtime {
namespace {

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

void validate_curve(const SequenceCapacityCurve& curve) {
    if (curve.main_page_tokens == 0 || curve.minimum_main_page_groups == 0 ||
        curve.minimum_main_page_groups > curve.maximum_main_page_groups ||
        curve.minimum_device_reservation_bytes == 0) {
        throw std::invalid_argument("sequence capacity curve is invalid");
    }
    // A stage with no KV-owning layers can expand its page ledger without GPU payload.
}

std::uint32_t explicit_page_groups(const KvCapacityPolicy& policy,
                                   const SequenceCapacityCurve& curve) {
    if (policy.explicit_tokens == 0) {
        throw std::invalid_argument("explicit KV capacity must be positive");
    }
    const std::uint64_t pages =
        1ULL + (static_cast<std::uint64_t>(policy.explicit_tokens) - 1ULL) / curve.main_page_tokens;
    if (pages > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("explicit KV page count exceeds uint32");
    }
    return static_cast<std::uint32_t>(pages);
}

} // namespace

std::size_t minimum_kv_reservation_bytes(const KvCapacityPolicy& policy,
                                         const SequenceCapacityCurve& curve) {
    validate_curve(curve);
    if (policy.mode == KvCapacityMode::Automatic) {
        return checked_add(curve.minimum_device_reservation_bytes,
                           policy.automatic_headroom_bytes, "KV reservation overflows size_t");
    }
    return resolve_kv_capacity(policy, curve, std::numeric_limits<std::size_t>::max())
        .runtime_reservation_bytes;
}

std::size_t SequenceCapacityCurve::reservation_bytes(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::size_t additional =
        static_cast<std::size_t>(main_page_groups - minimum_main_page_groups);
    return checked_add(minimum_device_reservation_bytes,
                       checked_mul(additional, bytes_per_additional_main_page_group,
                                   "sequence capacity increment overflows size_t"),
                       "sequence capacity reservation overflows size_t");
}

std::uint32_t SequenceCapacityCurve::resolved_tokens(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::uint64_t tokens = static_cast<std::uint64_t>(main_page_groups) * main_page_tokens;
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("resolved KV token capacity exceeds uint32");
    }
    return static_cast<std::uint32_t>(tokens);
}

KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                         const SequenceCapacityCurve& curve,
                                         std::size_t available_runtime_bytes) {
    validate_curve(curve);

    std::uint32_t pages         = curve.minimum_main_page_groups;
    std::size_t capacity_budget = available_runtime_bytes;
    switch (policy.mode) {
    case KvCapacityMode::Explicit:
        if (policy.automatic_headroom_bytes != 0) {
            throw std::invalid_argument("explicit KV capacity must not carry automatic headroom");
        }
        pages = std::clamp(explicit_page_groups(policy, curve), curve.minimum_main_page_groups,
                            curve.maximum_main_page_groups);
        break;
    case KvCapacityMode::Automatic:
        if (available_runtime_bytes < policy.automatic_headroom_bytes) {
            throw std::invalid_argument(
                "automatic KV headroom requires " +
                std::to_string(policy.automatic_headroom_bytes) + " bytes, but only " +
                std::to_string(available_runtime_bytes) + " bytes are available after weights");
        }
        capacity_budget -= policy.automatic_headroom_bytes;
        if (capacity_budget < curve.minimum_device_reservation_bytes) {
            throw std::invalid_argument(
                "minimum Engine runtime reservation requires " +
                std::to_string(curve.minimum_device_reservation_bytes) + " bytes in addition to " +
                std::to_string(policy.automatic_headroom_bytes) +
                " bytes of automatic headroom, but only " +
                std::to_string(available_runtime_bytes) + " bytes are available after weights");
        }
        if (curve.bytes_per_additional_main_page_group == 0) {
            pages = curve.maximum_main_page_groups;
        } else if (curve.minimum_main_page_groups < curve.maximum_main_page_groups) {
            const std::size_t additional =
                (capacity_budget - curve.minimum_device_reservation_bytes) /
                curve.bytes_per_additional_main_page_group;
            const std::uint64_t candidate =
                static_cast<std::uint64_t>(curve.minimum_main_page_groups) + additional;
            pages = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(candidate, curve.maximum_main_page_groups));
        }
        break;
    default:
        throw std::invalid_argument("unknown KV capacity policy");
    }

    const std::size_t reservation = curve.reservation_bytes(pages);
    if (reservation > capacity_budget) {
        throw std::invalid_argument("requested Engine runtime reservation requires " +
                                    std::to_string(reservation) + " bytes, but only " +
                                    std::to_string(capacity_budget) +
                                    " bytes are available for runtime capacity");
    }

    return KvCapacityResolution{
        .mode                                 = policy.mode,
        .main_page_groups                     = pages,
        .maximum_main_page_groups             = curve.maximum_main_page_groups,
        .resolved_tokens                      = curve.resolved_tokens(pages),
        .minimum_runtime_reservation_bytes    = curve.minimum_device_reservation_bytes,
        .bytes_per_additional_main_page_group = curve.bytes_per_additional_main_page_group,
        .runtime_reservation_bytes            = reservation,
        .available_after_weights_bytes        = available_runtime_bytes,
        .automatic_headroom_bytes             = policy.automatic_headroom_bytes,
        .planned_slack_bytes                  = available_runtime_bytes - reservation,
    };
}

std::size_t kv_sizing_free_bytes(const KvCapacityPolicy& policy, SpeculativeBackend speculative,
                                 std::size_t free_before_adapter_banks, std::size_t free_after_adapter_banks,
                                 std::size_t mtp_graph_allowance_bytes) noexcept {
    // MTP keeps the old sizing as far as its graph allowance (82 MiB a lane per topology class) holds the banks: at
    // 32 lanes it did (the 35B-A3B: 2.56 GiB against 2.7 GiB of rank-16 banks, graphs using 0.3 GiB of it). At 8 lanes
    // it does not (Qwen4-35B-A3B: 656 MiB against ~2.4 GiB of rank-16 expert banks): the uncounted rest took the
    // headroom and more, and an armed engine refused to start at 131,072 / 262,144 tokens with FP4 K/V ("elastic kv
    // region: a cap of 4800 MiB does not fit ... with 4196 MiB free"). So the banks beyond the allowance count.
    // DFlash's allowance does not hold them at all: on Inkling-2-Mini it is 320 MiB at 8 lanes against about
    // 1.1 GiB of rank-16 banks, which then took the whole 1 GiB of headroom (out-of-memory diagnosis, F4).
    if (policy.mode != KvCapacityMode::Automatic) { return free_before_adapter_banks; }
    if (speculative != SpeculativeBackend::Mtp) { return free_after_adapter_banks; }
    const std::size_t banks =
        free_before_adapter_banks > free_after_adapter_banks ? free_before_adapter_banks - free_after_adapter_banks : 0;
    const std::size_t beyond_allowance = banks > mtp_graph_allowance_bytes ? banks - mtp_graph_allowance_bytes : 0;
    return free_before_adapter_banks - beyond_allowance;
}

} // namespace sinfer::runtime
