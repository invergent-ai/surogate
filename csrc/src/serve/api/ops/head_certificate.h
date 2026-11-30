#pragma once
// The round a target's LM head serves, for a head that may skip work its consumers will not read
// (inkling2: SUROGATE_SERVE_INKLING_CERT_HEAD=1, ops/inkling_mix/inkling_cert_head.h). A speculative verify sets it
// around the target forward: the device sampling configs of its rows and the token domain its argmax reads. Every
// other head call -- prefill tails, ordinary decode, readouts -- sees none and computes every logit.

#include "api/ops/sampling.h"

#include <cstdint>

namespace sinfer::ops {

struct HeadCertificate {
    const SamplingConfig* configs = nullptr; ///< device SamplingConfig[batch], read at kernel time
    std::int32_t domain           = 0;       ///< the vocabulary rows [0, domain) the round's argmax reads
    std::int32_t lanes            = 0;       ///< rows of `configs`; the head's columns are lane-major
    std::int32_t width            = 0;       ///< columns per lane
};

/// The calling thread's current certificate, or null.
[[nodiscard]] const HeadCertificate* head_certificate() noexcept;

class ScopedHeadCertificate {
public:
    ScopedHeadCertificate(const SamplingConfig* configs, std::int32_t domain, std::int32_t lanes,
                          std::int32_t width) noexcept;
    ~ScopedHeadCertificate();
    ScopedHeadCertificate(const ScopedHeadCertificate&)            = delete;
    ScopedHeadCertificate& operator=(const ScopedHeadCertificate&) = delete;

private:
    HeadCertificate current_;
    const HeadCertificate* previous_;
};

} // namespace sinfer::ops
