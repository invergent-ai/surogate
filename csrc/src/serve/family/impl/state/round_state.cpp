#include <api/family/round_state.h>

#include <api/ops/gqa_attention.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace sinfer::family {
namespace {

constexpr std::size_t kArenaAlign = 256;

TensorRegion add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(label);
    }
    return static_cast<std::int32_t>(value);
}

void validate_spec(const RoundStateSpec& spec) {
    if (spec.enable_mtp && spec.enable_dflash) {
        throw std::invalid_argument("RoundState speculative extensions are mutually exclusive");
    }
    if (spec.hidden <= 0) { throw std::invalid_argument("RoundState hidden must be positive"); }
    if (spec.output_rows <= 0) {
        throw std::invalid_argument("RoundState output_rows must be positive");
    }
    if (spec.enable_mtp && spec.draft_window == 0) {
        throw std::invalid_argument("RoundState cannot enable MTP with an empty draft window");
    }
    if (spec.enable_mtp && spec.draft_window > kMtpDecodeMaximumDrafts) {
        throw std::invalid_argument("RoundState MTP draft window exceeds the decode frame domain");
    }
    if (spec.enable_dflash &&
        (spec.draft_window == 0 || spec.draft_window > kDFlashDecodeMaximumDrafts)) {
        throw std::invalid_argument(
            "RoundState DFlash draft window exceeds the decode frame domain");
    }
    if (spec.batch_capacity == 0 || spec.batch_capacity > kMaximumBatchColumns) {
        throw std::invalid_argument("RoundState batch capacity exceeds the GPU decode batch capacity");
    }
    (void)checked_i32(static_cast<std::uint64_t>(spec.draft_window) + 1ULL,
                      "RoundState draft window exceeds int32");
}

} // namespace

RoundStateLayout begin_round_state_layout(LayoutBuilder& builder, const RoundStateSpec& spec) {
    validate_spec(spec);
    RoundStateLayout layout;
    layout.spec = spec;
    // The ordinary frame carries every round that samples one token per lane: the ordinary
    // round, and the mixed round -- which runs under the draft head too, its decode lanes
    // one column each, so the frame exists there as well. DFlash never mixes.
    if (!spec.enable_dflash) {
        OrdinaryDecodeStateLayout& ordinary = layout.ordinary.emplace();
        ordinary.ingress =
            builder.add(sizeof(OrdinaryDecodeIngress), 256, "ordinary decode ingress");
        ordinary.egress = builder.add(sizeof(OrdinaryDecodeEgress), 256, "ordinary decode egress");
        ordinary.logits = add_tensor(
            builder, spec.logits_dtype,
            {spec.output_rows, checked_i32(spec.batch_capacity, "RoundState batch capacity")},
            "ordinary decode logits");
        ordinary.hidden =
            add_tensor(builder, DType::BF16,
                       {spec.hidden, checked_i32(spec.batch_capacity, "RoundState batch capacity")},
                       "ordinary decode hidden");
    }
    {
        MixedPrefillFinalizeLayout& finalize = layout.prefill_finalize;
        finalize.hidden    = add_tensor(builder, DType::BF16,
                                        {spec.hidden, kMaximumPrefillSegments},
                                        "mixed prefill finalize hidden");
        finalize.logits    = add_tensor(builder, spec.logits_dtype,
                                        {spec.output_rows, kMaximumPrefillSegments},
                                        "mixed prefill finalize logits");
        finalize.positions = add_tensor(builder, DType::I32, {kMaximumPrefillSegments},
                                        "mixed prefill finalize positions");
        finalize.rope_positions = add_tensor(builder, DType::I32, {kMaximumPrefillSegments},
                                             "mixed prefill finalize rope positions");
        finalize.tokens    = add_tensor(builder, DType::I32, {kMaximumPrefillSegments},
                                        "mixed prefill finalize tokens");
        finalize.sampling  = builder.add(sizeof(ops::SamplingConfig) * kMaximumPrefillSegments, 256,
                                         "mixed prefill finalize sampling");
    }
    layout.token      = add_tensor(builder, DType::I32, {1}, "step token");
    layout.logprob    = add_tensor(builder, DType::FP32, {1}, "step token logprob");
    layout.pos        = add_tensor(builder, DType::I32, {1}, "step position");
    layout.rope_pos   = add_tensor(builder, DType::I32, {1}, "step rope position");
    layout.rope_delta = add_tensor(builder, DType::I32, {1}, "step rope delta");
    layout.logits     = add_tensor(builder, spec.logits_dtype, {spec.output_rows, 1}, "step logits");
    layout.text_kv_table_row    = add_tensor(builder, DType::I32, {1}, "step Text KV table row");
    layout.backend_kv_table_row = add_tensor(builder, DType::I32, {1}, "step backend KV table row");
    layout.attention_metadata   = add_tensor(
        builder, DType::I32,
        {ops::GqaRoundMetadata::storage_ints(
            checked_i32(spec.batch_capacity, "RoundState batch capacity"))},
        "round attention metadata");
    return layout;
}

OrdinaryDecodeState::OrdinaryDecodeState(DeviceSpan backing,
                                         const OrdinaryDecodeStateLayout& layout,
                                         std::uint32_t batch_capacity) {
    if (batch_capacity == 0 || batch_capacity > kMaximumBatchColumns) {
        throw std::invalid_argument("ordinary decode batch capacity exceeds the GPU decode batch capacity");
    }
    static_assert(std::is_standard_layout_v<OrdinaryDecodeIngress>);
    static_assert(std::is_standard_layout_v<OrdinaryDecodeEgress>);

    ingress                   = layout.ingress.bind(backing);
    egress                    = layout.egress.bind(backing);
    const auto count          = static_cast<std::int32_t>(batch_capacity);
    const auto ingress_tensor = [&](std::size_t offset, DType dtype) {
        return Tensor(static_cast<unsigned char*>(ingress.data) + offset, dtype, {count});
    };
    tokens          = ingress_tensor(offsetof(OrdinaryDecodeIngress, tokens), DType::I32);
    cache_positions = ingress_tensor(offsetof(OrdinaryDecodeIngress, cache_positions), DType::I32);
    rope_positions  = ingress_tensor(offsetof(OrdinaryDecodeIngress, rope_positions), DType::I32);
    text_kv_table_rows =
        ingress_tensor(offsetof(OrdinaryDecodeIngress, text_kv_table_rows), DType::I32);
    lanes    = ingress_tensor(offsetof(OrdinaryDecodeIngress, lanes), DType::I32);
    lora_slots = ingress_tensor(offsetof(OrdinaryDecodeIngress, lora_slots), DType::I32);
    sampling = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const unsigned char*>(ingress.data) +
        offsetof(OrdinaryDecodeIngress, sampling));
    sampled_tokens = Tensor(static_cast<unsigned char*>(egress.data) +
                                offsetof(OrdinaryDecodeEgress, sampled_tokens),
                            DType::I32, {count});
    sampled_logprobs = Tensor(static_cast<unsigned char*>(egress.data) +
                                  offsetof(OrdinaryDecodeEgress, sampled_logprobs),
                              DType::FP32, {count});
    logits         = layout.logits.bind(backing);
    hidden         = layout.hidden.bind(backing);
}

void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout) {
    if (layout.complete) { throw std::logic_error("RoundState layout is already complete"); }
    validate_spec(layout.spec);
    const std::int32_t columns =
        checked_i32(static_cast<std::uint64_t>(layout.spec.draft_window) + 1ULL,
                    "RoundState columns exceed int32");
    const std::int32_t drafts = checked_i32(std::max<std::uint64_t>(1ULL, layout.spec.draft_window),
                                            "RoundState drafts exceed int32");
    const auto i32            = [&](std::int32_t count, const char* label) {
        return add_tensor(builder, DType::I32, {count}, label);
    };
    if (layout.spec.enable_mtp) {
        layout.mtp.emplace();
        const auto ar_steps =
            checked_i32(std::max<std::uint64_t>(1ULL, layout.spec.draft_window - 1ULL),
                        "RoundState MTP AR steps exceed int32");
        layout.mtp->position         = i32(1, "MTP prefill autoregressive position");
        layout.mtp->ar_hidden        = add_tensor(builder, DType::BF16, {layout.spec.hidden, 1},
                                                  "MTP prefill autoregressive hidden");
        layout.mtp->draft_tokens     = i32(drafts, "MTP prefill draft tokens");
        layout.mtp->target_input_ids = i32(columns, "MTP prefill target input ids");
        layout.mtp->target_positions = i32(columns, "MTP prefill target positions");

        layout.mtp_decode.emplace();
        MtpDecodeStateLayout& decode = *layout.mtp_decode;
        decode.ingress = builder.add(sizeof(MtpDecodeIngress), kArenaAlign, "MTP decode ingress");
        decode.egress  = builder.add(sizeof(MtpDecodeEgress), kArenaAlign, "MTP decode egress");
        const auto batch =
            checked_i32(layout.spec.batch_capacity, "RoundState MTP batch capacity exceeds int32");
        decode.lora_columns = add_tensor(builder, DType::I32, {columns, batch}, "speculative adapter columns");
        decode.verify_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode verify ids");
        decode.target_positions =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode target positions");
        decode.target_argmax =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode target argmax");
        decode.target_logits =
            add_tensor(builder, layout.spec.logits_dtype, {layout.spec.output_rows, columns, batch},
                       "MTP decode target logits");
        decode.target_hidden = add_tensor(
            builder, DType::BF16, {layout.spec.hidden, columns, batch}, "MTP decode target hidden");
        decode.target_continuation_hidden =
            add_tensor(builder, DType::BF16, {layout.spec.hidden, batch},
                       "MTP decode target continuation hidden");
        decode.proposal_logits = add_tensor(builder, DType::BF16, {layout.spec.output_rows, batch},
                                            "MTP decode proposal logits");
        decode.alignment_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode alignment ids");
        decode.alignment_hidden =
            add_tensor(builder, DType::BF16, {layout.spec.hidden, columns, batch},
                       "MTP decode alignment hidden");
        decode.ar_hidden = add_tensor(builder, DType::BF16, {layout.spec.hidden, batch},
                                      "MTP decode autoregressive hidden");
        decode.next_hidden =
            add_tensor(builder, DType::BF16, {layout.spec.hidden, batch}, "MTP decode next hidden");
        decode.ar_positions      = add_tensor(builder, DType::I32, {batch, ar_steps},
                                              "MTP decode autoregressive positions");
        decode.ar_rope_positions = add_tensor(builder, DType::I32, {batch, ar_steps},
                                              "MTP decode autoregressive rope positions");
        decode.ar_valid_columns  = add_tensor(builder, DType::I32, {batch, ar_steps},
                                              "MTP decode autoregressive valid columns");
    }
    if (layout.spec.enable_dflash) {
        layout.dflash_prefill.emplace().produced_count = i32(1, "DFlash prefill produced count");
        DFlashDecodeStateLayout& decode                = layout.dflash_decode.emplace();
        decode.ingress =
            builder.add(sizeof(DFlashDecodeIngress), kArenaAlign, "DFlash decode ingress");
        decode.egress =
            builder.add(sizeof(DFlashDecodeEgress), kArenaAlign, "DFlash decode egress");
        const auto batch = checked_i32(layout.spec.batch_capacity,
                                       "RoundState DFlash batch capacity exceeds int32");
        decode.proposal_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash proposal ids");
        decode.proposal_positions =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash proposal positions");
        decode.append_positions =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash append positions");
        decode.append_counts = add_tensor(builder, DType::I32, {batch}, "DFlash append counts");
        decode.draft_tokens =
            add_tensor(builder, DType::I32, {columns - 1, batch}, "DFlash proposal draft tokens");
        decode.lora_columns = add_tensor(builder, DType::I32, {columns, batch}, "speculative adapter columns");
        decode.verify_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash target verify ids");
        decode.target_argmax =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash target argmax");
        decode.target_logits =
            add_tensor(builder, layout.spec.logits_dtype, {layout.spec.output_rows, columns, batch},
                       "DFlash target logits");
        decode.target_hidden = add_tensor(
            builder, DType::BF16, {layout.spec.hidden, columns, batch}, "DFlash target hidden");
        decode.target_continuation_hidden = add_tensor(
            builder, DType::BF16, {layout.spec.hidden, batch}, "DFlash target continuation hidden");
    }
    layout.complete = true;
}

MtpPrefillState::MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout)
    : position(layout.position.bind(backing)), ar_hidden(layout.ar_hidden.bind(backing)),
      draft_tokens(layout.draft_tokens.bind(backing)),
      target_input_ids(layout.target_input_ids.bind(backing)),
      target_positions(layout.target_positions.bind(backing)) {}

DFlashPrefillState::DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout)
    : produced_count(layout.produced_count.bind(backing)) {}

MtpDecodeState::MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                               std::uint32_t batch_capacity, std::uint32_t draft_window) {
    if (batch_capacity == 0 || batch_capacity > kMaximumBatchColumns || draft_window == 0 ||
        draft_window > kMtpDecodeMaximumDrafts) {
        throw std::invalid_argument("MTP decode state dimensions are outside the supported domain");
    }
    static_assert(std::is_standard_layout_v<MtpDecodeIngress>);
    static_assert(std::is_standard_layout_v<MtpDecodeEgress>);
    const auto batch          = static_cast<std::int32_t>(batch_capacity);
    const auto drafts         = static_cast<std::int32_t>(draft_window);
    const auto width          = drafts + 1;
    const auto steps          = std::max(drafts - 1, 1);
    ingress                   = layout.ingress.bind(backing);
    egress                    = layout.egress.bind(backing);
    const auto ingress_tensor = [&](std::size_t offset, DType dtype,
                                    std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(ingress.data) + offset, dtype, shape);
    };
    const auto egress_tensor = [&](std::size_t offset, DType dtype,
                                   std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(egress.data) + offset, dtype, shape);
    };
    lora_slots = ingress_tensor(offsetof(MtpDecodeIngress, lora_slots), DType::I32, {batch});
    lora_columns = layout.lora_columns.bind(backing);
    anchors = ingress_tensor(offsetof(MtpDecodeIngress, anchors), DType::I32, {batch});
    base_frontiers =
        ingress_tensor(offsetof(MtpDecodeIngress, base_frontiers), DType::I32, {batch});
    remaining_budgets =
        ingress_tensor(offsetof(MtpDecodeIngress, remaining_budgets), DType::I32, {batch});
    current_extents =
        ingress_tensor(offsetof(MtpDecodeIngress, current_extents), DType::I32, {batch});
    target_valid_columns =
        ingress_tensor(offsetof(MtpDecodeIngress, target_valid_columns), DType::I32, {batch});
    current_drafts =
        ingress_tensor(offsetof(MtpDecodeIngress, current_drafts), DType::I32, {drafts, batch});
    target_rope_positions = ingress_tensor(offsetof(MtpDecodeIngress, target_rope_positions),
                                           DType::I32, {width, batch});
    text_kv_table_rows =
        ingress_tensor(offsetof(MtpDecodeIngress, text_kv_table_rows), DType::I32, {batch});
    mtp_kv_table_rows =
        ingress_tensor(offsetof(MtpDecodeIngress, mtp_kv_table_rows), DType::I32, {batch});
    lanes       = ingress_tensor(offsetof(MtpDecodeIngress, lanes), DType::I32, {batch});
    rope_deltas = ingress_tensor(offsetof(MtpDecodeIngress, rope_deltas), DType::I32, {batch});
    sampling    = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const unsigned char*>(ingress.data) + offsetof(MtpDecodeIngress, sampling));

    licensed_tokens =
        egress_tensor(offsetof(MtpDecodeEgress, licensed_tokens), DType::I32, {width, batch});
    licensed_counts =
        egress_tensor(offsetof(MtpDecodeEgress, licensed_counts), DType::I32, {batch});
    accepted_drafts =
        egress_tensor(offsetof(MtpDecodeEgress, accepted_drafts), DType::I32, {batch});
    next_drafts =
        egress_tensor(offsetof(MtpDecodeEgress, next_drafts), DType::I32, {batch, drafts});
    next_extents     = egress_tensor(offsetof(MtpDecodeEgress, next_extents), DType::I32, {batch});
    verify_ids       = layout.verify_ids.bind(backing);
    target_positions = layout.target_positions.bind(backing);
    target_argmax    = layout.target_argmax.bind(backing);
    target_logits    = layout.target_logits.bind(backing);
    target_hidden    = layout.target_hidden.bind(backing);
    target_continuation_hidden = layout.target_continuation_hidden.bind(backing);
    proposal_logits            = layout.proposal_logits.bind(backing);
    alignment_ids              = layout.alignment_ids.bind(backing);
    alignment_hidden           = layout.alignment_hidden.bind(backing);
    ar_hidden                  = layout.ar_hidden.bind(backing);
    next_hidden                = layout.next_hidden.bind(backing);
    ar_positions               = layout.ar_positions.bind(backing);
    ar_rope_positions          = layout.ar_rope_positions.bind(backing);
    ar_valid_columns           = layout.ar_valid_columns.bind(backing);
    if (ar_positions.ne[0] != batch || ar_positions.ne[1] != steps) {
        throw std::logic_error("MTP decode AR layout does not match its configured dimensions");
    }
}

void DFlashDecodeState::set_width(std::uint32_t width) {
    const auto w      = static_cast<std::int32_t>(width);
    const auto batch  = anchors.ne[0];
    const auto matrix = [w, batch](Tensor& t) { t = Tensor(t.data, t.dtype, {w, batch}); };
    matrix(target_rope_positions);
    matrix(licensed_tokens);
    matrix(proposal_ids);
    matrix(proposal_positions);
    matrix(verify_ids);
    matrix(target_argmax);
    draft_tokens = Tensor(draft_tokens.data, draft_tokens.dtype, {std::max(1, w - 1), batch});
    draft_confidence =
        Tensor(draft_confidence.data, draft_confidence.dtype, {std::max(1, w - 1), batch});
    target_logits =
        Tensor(target_logits.data, target_logits.dtype, {target_logits.ne[0], w, batch});
    target_hidden =
        Tensor(target_hidden.data, target_hidden.dtype, {target_hidden.ne[0], w, batch});
    // append_positions retains maximum width: the previous round can be wider.
}

DFlashDecodeState::DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                                     std::uint32_t batch_capacity, std::uint32_t draft_window) {
    if (batch_capacity == 0 || batch_capacity > kMaximumBatchColumns || draft_window == 0 ||
        draft_window > kDFlashDecodeMaximumDrafts) {
        throw std::invalid_argument(
            "DFlash decode state dimensions are outside the supported domain");
    }
    static_assert(std::is_standard_layout_v<DFlashDecodeIngress>);
    static_assert(std::is_standard_layout_v<DFlashDecodeEgress>);
    const auto batch          = static_cast<std::int32_t>(batch_capacity);
    const auto drafts         = static_cast<std::int32_t>(draft_window);
    const auto width          = drafts + 1;
    ingress                   = layout.ingress.bind(backing);
    egress                    = layout.egress.bind(backing);
    const auto ingress_tensor = [&](std::size_t offset, DType dtype,
                                    std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(ingress.data) + offset, dtype, shape);
    };
    const auto egress_tensor = [&](std::size_t offset, DType dtype,
                                   std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(egress.data) + offset, dtype, shape);
    };
    lora_slots = ingress_tensor(offsetof(DFlashDecodeIngress, lora_slots), DType::I32, {batch});
    lora_columns = layout.lora_columns.bind(backing);
    anchors = ingress_tensor(offsetof(DFlashDecodeIngress, anchors), DType::I32, {batch});
    execution_frontiers =
        ingress_tensor(offsetof(DFlashDecodeIngress, execution_frontiers), DType::I32, {batch});
    context_frontiers =
        ingress_tensor(offsetof(DFlashDecodeIngress, context_frontiers), DType::I32, {batch});
    proposal_extents =
        ingress_tensor(offsetof(DFlashDecodeIngress, proposal_extents), DType::I32, {batch});
    target_valid_columns =
        ingress_tensor(offsetof(DFlashDecodeIngress, target_valid_columns), DType::I32, {batch});
    target_rope_positions = ingress_tensor(offsetof(DFlashDecodeIngress, target_rope_positions),
                                           DType::I32, {width, batch});
    text_kv_table_rows =
        ingress_tensor(offsetof(DFlashDecodeIngress, text_kv_table_rows), DType::I32, {batch});
    dflash_kv_table_rows =
        ingress_tensor(offsetof(DFlashDecodeIngress, dflash_kv_table_rows), DType::I32, {batch});
    lanes    = ingress_tensor(offsetof(DFlashDecodeIngress, lanes), DType::I32, {batch});
    sampling = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const unsigned char*>(ingress.data) + offsetof(DFlashDecodeIngress, sampling));
    licensed_tokens =
        egress_tensor(offsetof(DFlashDecodeEgress, licensed_tokens), DType::I32, {width, batch});
    licensed_counts =
        egress_tensor(offsetof(DFlashDecodeEgress, licensed_counts), DType::I32, {batch});
    accepted_drafts =
        egress_tensor(offsetof(DFlashDecodeEgress, accepted_drafts), DType::I32, {batch});
    draft_confidence = egress_tensor(offsetof(DFlashDecodeEgress, draft_confidence), DType::FP32,
                                     {std::max(1, drafts), batch});
    proposal_ids               = layout.proposal_ids.bind(backing);
    proposal_positions         = layout.proposal_positions.bind(backing);
    append_positions           = layout.append_positions.bind(backing);
    append_counts              = layout.append_counts.bind(backing);
    draft_tokens               = layout.draft_tokens.bind(backing);
    verify_ids                 = layout.verify_ids.bind(backing);
    target_argmax              = layout.target_argmax.bind(backing);
    target_logits              = layout.target_logits.bind(backing);
    target_hidden              = layout.target_hidden.bind(backing);
    target_continuation_hidden = layout.target_continuation_hidden.bind(backing);
}

RoundState::RoundState(DeviceSpan backing, const RoundStateLayout& layout) {
    if (!layout.complete) { throw std::invalid_argument("RoundState layout is incomplete"); }
    if (layout.ordinary) {
        ordinary.emplace(backing, *layout.ordinary, layout.spec.batch_capacity);
    }
    {
        const MixedPrefillFinalizeLayout& fl = layout.prefill_finalize;
        prefill_finalize.hidden         = fl.hidden.bind(backing);
        prefill_finalize.logits         = fl.logits.bind(backing);
        prefill_finalize.positions      = fl.positions.bind(backing);
        prefill_finalize.rope_positions = fl.rope_positions.bind(backing);
        prefill_finalize.tokens         = fl.tokens.bind(backing);
        prefill_finalize.sampling =
            static_cast<ops::SamplingConfig*>(fl.sampling.bind(backing).data);
    }
    token                = layout.token.bind(backing);
    logprob              = layout.logprob.bind(backing);
    pos                  = layout.pos.bind(backing);
    rope_pos             = layout.rope_pos.bind(backing);
    rope_delta           = layout.rope_delta.bind(backing);
    logits               = layout.logits.bind(backing);
    text_kv_table_row    = layout.text_kv_table_row.bind(backing);
    backend_kv_table_row = layout.backend_kv_table_row.bind(backing);
    attention_metadata   = layout.attention_metadata.bind(backing);
    attention_metadata_rows = static_cast<std::int32_t>(layout.spec.batch_capacity);
    if (layout.mtp) { mtp.emplace(backing, *layout.mtp); }
    if (layout.dflash_prefill) { dflash_prefill.emplace(backing, *layout.dflash_prefill); }
    if (layout.mtp_decode) {
        mtp_decode.emplace(backing, *layout.mtp_decode, layout.spec.batch_capacity,
                           layout.spec.draft_window);
    }
    if (layout.dflash_decode) {
        dflash_decode.emplace(backing, *layout.dflash_decode, layout.spec.batch_capacity,
                              layout.spec.draft_window);
    }
}

} // namespace sinfer::family
