// Training encodes for Mistral tekken v15 checkpoints (NemoChonk-Nano / "Mistral 5 Nano"), which ship no chat template:
// the prompt is mistral_common's token-level encoding, which the serving engine ports in
// serve/family/impl/frontend/mistral_render.{h,cpp}. Training renders conversations with that same code, so the trained
// tokens are the served prompt's tokens by construction.
#pragma once

#include "tokenizer.h"

#include <string>
#include <vector>

namespace tokenizer {

/// A checkpoint the Mistral renderer serves: no chat template, and every protocol marker ([INST], [/INST], [THINK],
/// [/THINK], [TOOL_CALLS], [ARGS], [SYSTEM_PROMPT], [MODEL_SETTINGS], ...) spelled as one special token.
[[nodiscard]] bool is_mistral_v15(const Tokenizer& tok);

/// encode_for_training_json for such a checkpoint. The whole conversation is rendered by the engine's renderer (BOS
/// first; `variables.reasoning_effort` fills [MODEL_SETTINGS], default "high"); a final assistant message is written as
/// the served prompt continued by it (continue_final_message) plus the </s> that ends the turn, earlier ones as the
/// engine writes history. An assistant turn runs from the end of the render of the messages before it (which must be a
/// prefix of the whole) through its </s>; consecutive assistant messages, which the renderer merges, make the
/// conversation throw. Trainable per `strategy`: DEFAULT every assistant turn, LAST_ROUND the last one, THINKING_ONLY a
/// turn through its [/THINK], FINAL_ONLY after it (a turn without a thought trains nothing under either, as on the
/// template path), ALL every token. labels[0] is always -100.
[[nodiscard]] TrainingEncoded mistral_encode_for_training(const Tokenizer& tok, const std::string& messages_json,
                                                          const std::vector<std::string>& tool_jsons,
                                                          LossStrategy strategy, const ChatTemplateVariables& variables);

/// The batch form (multi-threaded). A conversation that fails comes back empty; the first failure's reason is printed
/// once.
[[nodiscard]] std::vector<TrainingEncoded> mistral_encode_for_training_batch(
    const Tokenizer& tok, const std::vector<Tokenizer::TrainingConversation>& batch, LossStrategy strategy,
    const ChatTemplateVariables& variables);

}  // namespace tokenizer
