#pragma once

// Qwen4 (Qwen4-35B-A3B, `qwen4_moe`) chat encoding: the checkpoint's own protocol, token-exact.
//
// The release renders prompts in Python (encoding_qwen4.py, Qwen4ChatEncoder; its Jinja template is "for backward
// compatibility only"): the conversation becomes an ordered list of segments, each tokenized ON ITS OWN, with
// special-token matching on for protocol scaffolding (<|im_start|>role\n, <think>, <tool_call>, ...) and off for data
// (message text, reasoning, tool schemas, tool-call bodies). So BPE never merges across a segment boundary (an empty
// tool result renders "\n" + "\n" as two tokens, not one "\n\n"), and control-token spellings inside data stay text.
// This file ports Qwen4ChatEncoder.encode and its normalisations (thinking controls, roles, reasoning, tool-result
// order, tools, tool-call arguments) over Python-semantics JSON values (inkling_json.h: json.loads / json.dumps
// spellings byte for byte). Test: sinfer_qwen4_frontend_test over recorded vectors (ids from the reference encoder).

#include "family/impl/frontend/inkling_json.h"

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::family::frontend_internal::qwen4 {

using inkling::PyValue;
using inkling::RequestError;

/// One chunk of the rendered conversation (EncodeSegment): `special` = control tokens recognised in it.
struct Segment {
    std::string text;
    bool special = false;
};

/// Qwen4ChatEncoder.encode's keyword arguments. Unset = the reference's default (enable_thinking None,
/// reasoning_effort None -> "high", preserve_thinking True).
struct EncodeOptions {
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;
    std::optional<std::string> reasoning_effort;
    std::optional<bool> preserve_thinking;
};

/// normalize_thinking_controls: the effective reasoning effort ("xhigh", "high", "low" or "off"). Throws RequestError
/// where the reference raises (an unsupported effort, or a conflict such as enable_thinking=false with effort "high").
[[nodiscard]] std::string effective_reasoning_effort(const EncodeOptions& options);

/// Qwen4ChatEncoder.encode(messages, tools, ...): the segment list. `messages` is a JSON array of message objects,
/// `tools` a JSON array or null. Throws RequestError where the reference raises.
[[nodiscard]] std::vector<Segment> encode(const PyValue& messages, const PyValue* tools, const EncodeOptions& options);

/// Segment text -> ids; `special` = recognise control-token spellings (tiktoken allowed_special="all"), else none.
using SegmentEncoder = std::function<std::vector<int>(std::string_view text, bool special)>;

/// The segments' ids, each segment encoded on its own (Qwen4Tokenizer._encode_chat_segments).
[[nodiscard]] std::vector<int> segment_ids(const std::vector<Segment>& segments, const SegmentEncoder& encode);

} // namespace sinfer::family::frontend_internal::qwen4
