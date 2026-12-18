#pragma once

// Mistral (tekken, instruct tokenizer v15: NemoChonk-Nano / "Mistral 5 Nano") chat encoding, token-exact to
// mistral_common -- what vLLM's MistralTokenizer.apply_chat_template returns for the same request.
//
// The checkpoint ships no chat template: mistral_common writes the prompt as token ids, control tokens by id and text
// encoded on its own with no special-token matching (a user who types "[INST]" gets those characters):
//
//   <s> [SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]                        (a system message, where it stands)
//       [AVAILABLE_TOOLS]json tools[/AVAILABLE_TOOLS]             (before the FIRST user turn, with tools)
//       [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]   (before the first user turn, always)
//       [INST]user[/INST]
//       [THINK]reasoning[/THINK]answer[TOOL_CALLS]name[ARGS]{json}</s>   (an assistant turn)
//       [TOOL_RESULTS]result[/TOOL_RESULTS]                       (a tool turn)
//
// This file ports ChatCompletionRequest.from_openai, InstructRequestNormalizerV15 (consecutive same-role messages
// merged, "\n\n" between messages and "" between a message's text parts; tool results ordered as their calls; call
// arguments re-spelled by json.loads / json.dumps(ensure_ascii=False)), InstructTokenizerV15 and the structural checks
// of MistralRequestValidatorV15 (test mode) over Python-semantics JSON (inkling_json.h). Tool schemas are not validated
// against Draft 7 here. Test: sinfer_mistral_frontend_test over the golden renders (ids from vLLM / mistral_common).
//
// Images (Pixtral; ImageEncoder in mistral_common/tokens/tokenizers/image.py): an image part is an ImageURLChunk, allowed
// in user and tool messages ("ImageURLChunk cannot be used in system / assistant message." otherwise), kept in place by
// the normalizer (text around it coalesced as around a think chunk) and written as ([IMG] x w + [IMG_BREAK]) x h with the
// last token [IMG_END]; a message whose chunks are text then ONE image at the end writes that image first
// (_maybe_put_image_first). The grids come from the caller (pixtral_vision.h), one per image part in body order.
//
// The reply: the model opens its own thought, `[THINK]reasoning[/THINK]`, then answers with content or with calls
// `[TOOL_CALLS]name[ARGS]{json}` (one marker per call), and ends with </s>. parse_tool_calls reads the calls out of the
// content (the output session has already split the thought off; serve/tool_call_parser.cpp uses it).

#include "family/impl/frontend/inkling_json.h"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::family::frontend_internal::mistral {

using inkling::PyValue;
using inkling::RequestError;

/// The control tokens, resolved by spelling from the checkpoint's vocabulary (never hard-coded ids).
struct SpecialTokens {
    int bos              = -1;  // <s>
    int eos              = -1;  // </s>
    int inst             = -1;  // [INST]
    int inst_end         = -1;  // [/INST]
    int tools            = -1;  // [AVAILABLE_TOOLS]
    int tools_end        = -1;  // [/AVAILABLE_TOOLS]
    int tool_results     = -1;  // [TOOL_RESULTS]
    int tool_results_end = -1;  // [/TOOL_RESULTS]
    int tool_calls       = -1;  // [TOOL_CALLS]
    int args             = -1;  // [ARGS]
    int system           = -1;  // [SYSTEM_PROMPT]
    int system_end       = -1;  // [/SYSTEM_PROMPT]
    int think            = -1;  // [THINK]
    int think_end        = -1;  // [/THINK]
    int settings         = -1;  // [MODEL_SETTINGS]
    int settings_end     = -1;  // [/MODEL_SETTINGS]
    // The image tokens (ImageEncoder's SpecialImageIDs), -1 where the vocabulary has none: such a model takes no image.
    int img       = -1;  // [IMG]
    int img_break = -1;  // [IMG_BREAK]
    int img_end   = -1;  // [IMG_END]

    [[nodiscard]] bool has_image_tokens() const noexcept { return img >= 0 && img_break >= 0 && img_end >= 0; }

    /// Throws std::invalid_argument naming the protocol spellings the vocabulary lacks (the image tokens are optional).
    static SpecialTokens resolve(const std::function<std::optional<int>(std::string_view)>& token_id);
};

/// One image's token grid: width_tokens [IMG] per row, height_tokens rows (pixtral_vision.h TokenGrid).
struct ImageGrid {
    int width_tokens  = 0;
    int height_tokens = 0;
    friend bool operator==(const ImageGrid&, const ImageGrid&) = default;
};

/// ImageEncoder's tokens for one image: ([IMG] x width + [IMG_BREAK]) x height, the last one replaced by [IMG_END].
[[nodiscard]] std::vector<int> image_tokens(const ImageGrid& grid, const SpecialTokens& special);

/// The spellings a vocabulary must have, each as one special token, for this protocol to apply.
inline constexpr std::string_view kProtocolMarkers[] = {
    "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]"};

/// Text -> ids with special-token matching off and no BOS (tekken encode(text, bos=False, eos=False)).
using TextEncoder = std::function<std::vector<int>(std::string_view)>;

struct EncodeOptions {
    /// Unset: the checkpoint's model_settings_builder default, "high". Accepted: "low", "high", "max".
    std::optional<std::string> reasoning_effort;
    /// false: continue_final_message -- a last assistant message is a prefix the model continues (no </s>, trailing
    /// spaces stripped). true: the prompt is complete as it is (mistral_common adds no generation prompt).
    bool add_generation_prompt = true;
};

/// The effort the settings block states. Throws RequestError for an effort the checkpoint does not accept.
[[nodiscard]] std::string effective_reasoning_effort(const EncodeOptions& options);

/// The prompt ids for `messages` (a JSON array of OpenAI message objects) and `tools` (a JSON array or null), BOS first.
/// Throws RequestError where mistral_common refuses the request.
///
/// `image_grids[k]` is the grid of the k-th image_url part of `messages` in body order (message by message, part by part:
/// the order vLLM's chat parser loads the images in); an image part without one is refused. With `image_order`, the
/// body index of each image the prompt writes, in prompt order (tool results follow their calls, so images in tool
/// results can come out of body order).
[[nodiscard]] std::vector<int> render_chat(const PyValue& messages, const PyValue* tools, const EncodeOptions& options,
                                           const TextEncoder& encode_text, const SpecialTokens& special,
                                           std::span<const ImageGrid> image_grids = {},
                                           std::vector<std::size_t>* image_order = nullptr);

/// Where vLLM finds each image's placeholder in a rendered prompt (PixtralMultiModalProcessor._maybe_apply_prompt_updates
/// -> processing/processor.py _iter_placeholders): image k's tokens, from the grid vLLM computes from ITS image (after
/// EXIF transposition), searched left to right from the end of image k - 1's match. The start of each match, in image
/// order. Throws RequestError with vLLM's message when fewer than all are found (a grid that differs from the one the
/// prompt was rendered with: a rotating EXIF orientation).
[[nodiscard]] std::vector<std::size_t> find_image_placeholders(std::span<const int> ids,
                                                               std::span<const ImageGrid> grids,
                                                               const SpecialTokens& special);

/// One call read out of a reply: the name and the arguments as the model wrote them (a JSON object, trimmed).
struct ParsedCall {
    std::string name;
    std::string arguments;
};

struct ParsedToolCalls {
    /// The text before the first call (trailing whitespace dropped; empty when only whitespace), or the whole text
    /// when it holds no well-formed call.
    std::string content;
    std::vector<ParsedCall> calls;
};

/// Reads `[TOOL_CALLS]name[ARGS]{json}` calls out of a reply's content (decoded with special tokens kept). A name
/// followed directly by `{` (no [ARGS]) and a v11 `[CALL_ID]id` before [ARGS] are read too. Any malformed call --
/// an empty or invalid name, arguments that are not one JSON object -- makes the whole text content, with no calls.
[[nodiscard]] ParsedToolCalls parse_tool_calls(std::string_view content);

/// A whole reply as the serving layer reads it: the leading `[THINK]...[/THINK]` (an unclosed one runs to the end)
/// split off as reasoning, leading whitespace of the rest dropped, then parse_tool_calls on the rest. What the output
/// session and the tool-call parser produce together; for tests and tools.
struct ParsedReply {
    std::string reasoning;
    std::string content;
    std::vector<ParsedCall> calls;
};
[[nodiscard]] ParsedReply parse_reply(std::string_view text);

} // namespace sinfer::family::frontend_internal::mistral
