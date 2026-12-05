#pragma once

#include "api/types.h"

namespace sinfer::runtime {

// Decisions expose candidate logits after one target token. Their initial and final
// scoring passes cannot benefit from a drafter; the intervening thought is an ordinary
// multi-token generation and keeps speculation. GPU-prefix readouts already use this
// target-only route with every backend.
template <class Options>
bool dflash_candidate_readout(SpeculativeBackend backend, const Options& options) noexcept {
    return backend == SpeculativeBackend::DFlash && !options.gpu_prefix && !options.save_gpu_prefix &&
           options.requested_output_tokens == 1 && !options.next_token_candidates.empty();
}

template <class Options>
bool target_only_readout(SpeculativeBackend backend, const Options& options) noexcept {
    return options.gpu_prefix || options.save_gpu_prefix || dflash_candidate_readout(backend, options);
}

// Target-only prompts cannot share a speculative verification round. When both kinds
// of work are active, give their prefill-only pack a turn after a decode round, then
// return to decoding. The existing opt-in still controls packing drafter prefills.
// An MTP engine packs too when `pack_mtp` (family::mtp_packed_prefill: where the target declares mtp_prompt_graphs for
// the checkpoint, or SUROGATE_SERVE_MTP_PACKED_PREFILL=1): its prefill-only pack is
// the zero-verify-row mixed round MTP engines already run beside decoding, with the head aligned over every segment
// and each prompt finishing with its own zero-suffix step (the head's bridge and first proposal); the trunk's
// arithmetic is the pack an engine without the head computes.
inline bool can_pack_prefill_only(SpeculativeBackend backend, bool candidate_readout,
                                  bool pack_dflash, bool have_decoders,
                                  bool previous_unit_was_decode, bool pack_mtp = false) noexcept {
    const bool bypass = backend == SpeculativeBackend::DFlash && candidate_readout;
    const bool enabled = backend == SpeculativeBackend::None || bypass ||
                         (backend == SpeculativeBackend::DFlash && pack_dflash) ||
                         (backend == SpeculativeBackend::Mtp && pack_mtp);
    return enabled && (!have_decoders || (bypass && previous_unit_was_decode));
}

} // namespace sinfer::runtime
