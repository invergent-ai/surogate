#pragma once

#include "api/types.h"
#include "runtime/contract/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace sinfer::family {

inline constexpr std::size_t kTokenDomain = 248077;

struct FrontendOptions {
    bool vision_enabled                    = true;
    std::uint32_t max_context              = 2'048;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::uint32_t gemma_image_tokens = 0;
    /// Replaces the artifact's chat template when non-empty (--chat-template).
    std::string chat_template_override;
    /// Whether the artifact's tokenizer is one of the family's registered
    /// Qwen3.5/3.6 checkpoints, whose exact 248,077-token domain and Vision
    /// token IDs are then asserted. A target outside that family (a dense Qwen3,
    /// Llama or Gemma stack) clears this: its tokenizer is a different, smaller
    /// domain and has no Vision tokens at all, and asserting the family's would
    /// reject a correct artifact.
    bool registered_tokenizer = true;
    /// Inkling-2 only, read when vision_enabled: vLLM's per-prompt image count
    /// (--limit-mm-per-prompt, vLLM's default 999) and the per-image token cap (vLLM's encoder cache size, 4,096 at
    /// --max-num-batched-tokens 4096). Both refusals carry vLLM's words.
    std::uint32_t image_limit_per_prompt = 999;
    std::uint32_t max_image_tokens       = 4'096;
    /// Inkling-2 pixels: true = what vLLM's server feeds the encoder for a chat request (Pillow, EXIF transpose,
    /// alpha on white, a JPEG lacking EOI refused), false = vLLM's Inkling processor's own decode_image (no EXIF,
    /// alpha on a checkerboard, EOI appended), which vLLM's server never reaches for chat (measured on a running vLLM).
    bool image_decode_as_served = true;
};

struct FrontendResources;
struct PreparedPromptData;
class Frontend;
class FrontendTestAccess;
class PreparedPromptAccess;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;
    /// A deep copy (pipeline stages each start the same prompt on their own program).
    [[nodiscard]] PreparedPrompt clone() const;
    /// Copy the prompt with a text continuation, retaining media and its position axes.
    [[nodiscard]] PreparedPrompt with_suffix(std::span<const TokenId> suffix) const;
    /// The prompt continued by tokens the model generated after it -- the sequence its own
    /// decode built -- with positions as `with_suffix` and the prompt's identity (reuse,
    /// rewrite checkpoint) kept. A request preempted under --kv-admission ondemand resumes
    /// from this.
    [[nodiscard]] PreparedPrompt with_continuation(std::span<const TokenId> generated) const;
    /// with_continuation, for tokens that also close the prompt's thought: what is generated after
    /// them is read as the answer (StopPolicy::thinking_guard's continuation).
    [[nodiscard]] PreparedPrompt with_answer_continuation(std::span<const TokenId> tokens) const;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class FrontendTestAccess;
    friend class PreparedPromptAccess;
};

class PublishedOutput {
public:
    using iterator       = OutputDelta*;
    using const_iterator = const OutputDelta*;

    PublishedOutput()                                  = default;
    PublishedOutput(const PublishedOutput&)            = default;
    PublishedOutput& operator=(const PublishedOutput&) = default;
    PublishedOutput(PublishedOutput&& other) noexcept;
    PublishedOutput& operator=(PublishedOutput&& other) noexcept;

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] iterator begin() noexcept { return size_ > values_.size() ? overflow_.data() : values_.data(); }

    [[nodiscard]] const_iterator begin() const noexcept { return size_ > values_.size() ? overflow_.data() : values_.data(); }

    [[nodiscard]] iterator end() noexcept { return begin() + size_; }

    [[nodiscard]] const_iterator end() const noexcept { return begin() + size_; }

    [[nodiscard]] OutputDelta& back() noexcept { return begin()[size_ - 1]; }

    [[nodiscard]] const OutputDelta& back() const noexcept { return begin()[size_ - 1]; }

    void clear() noexcept;
    void push_back(OutputDelta value);

private:
    // Most rounds publish one or two spans without allocating. Model-opened
    // reasoning may alternate arbitrarily often, even within a single token.
    std::array<OutputDelta, 2> values_{};
    std::vector<OutputDelta> overflow_;
    std::size_t size_ = 0;
};

class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview() noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    /// The tokens read inside a thought, without the token that completes its close marker and without a stop token (a
    /// thought's own tokens where the marker is one token, as Qwen4's `</think>`). reasoning_tokens() counts each token
    /// read while a thought was open, the closing one included (what a thinking budget and the thinking guard use).
    [[nodiscard]] std::uint32_t thought_tokens() const noexcept;
    [[nodiscard]] std::string_view matched_stop_string() const noexcept;

private:
    class Impl;
    explicit OutputSession(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    /// A prompt served exactly as written, with no chat template applied.
    ///
    /// This is what `/v1/completions` sends and what a base model needs: a checkpoint that was
    /// never taught a turn structure has no template to render, and one that has a template
    /// still answers a raw continuation when asked for one. Tokenization is the tokenizer's
    /// own, so a SentencePiece checkpoint gets the leading BOS its encoder adds and a BPE one
    /// does not, matching what each produces on the chat path.
    [[nodiscard]] PreparedPrompt prepare_text(std::string_view text,
                                              bool allow_prefix_identity = true) const;
    /// Whether this artifact carries a chat template, and so whether the chat-shaped
    /// endpoints have anything to render with.
    [[nodiscard]] bool supports_chat() const noexcept;
    /// The tokenizer's longest token in code points (vLLM's max_chars_per_token).
    [[nodiscard]] std::size_t max_chars_per_token() const noexcept;
    /// transformers' `all_special_tokens` with their ids (Tokenizer::named_special_tokens).
    [[nodiscard]] std::vector<std::pair<TokenId, std::string>> named_special_tokens() const;
    /// The id of the token spelled exactly `spelling`, if the vocabulary has one.
    [[nodiscard]] std::optional<TokenId> token_id(std::string_view spelling) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] std::string reasoning_close() const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
                                                    const StopPolicy& caller_stop,
                                                    const OutputOptions& output = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    /// The text of each token id, one string per id.
    ///
    /// Per-token rather than per-sequence: a client that asks for probabilities is
    /// given one number per token and needs the token each belongs to. Decoding the
    /// ids together instead would merge them into one string, which is the right
    /// answer to a different question.
    void validate_sampling_tokens(const ResolvedSamplingParameters& sampling) const;
    [[nodiscard]] std::shared_ptr<const CompiledTokenConstraint> compile_json_constraint(
        const std::string& schema) const;
    /// The schema for the answer that follows a reasoning region a prompt opened: the region is the model's
    /// own until it writes its close token (JsonConstraintCompiler::compile_after). Null for a model that has
    /// no single close token, or whose reasoning is a message channel rather than a span.
    [[nodiscard]] std::shared_ptr<const CompiledTokenConstraint> compile_json_constraint_after_reasoning(
        const std::string& schema) const;
    [[nodiscard]] std::shared_ptr<const CompiledTokenConstraint> compile_tool_constraint(
        const std::string& structural_tag) const;
    /// Reply-phase sampler (SamplingOverrides::reply_*): where this model's thought opens and closes -- the close is
    /// the token the thinking guard and compile_json_constraint_after_reasoning use. No close for a model without a
    /// single close token, or whose reasoning is a message channel.
    [[nodiscard]] ReplyPhaseVocabulary reply_phase_vocabulary() const;
    /// Encode a continuation fragment without adding BOS or interpreting special tokens.
    [[nodiscard]] std::vector<TokenId> encode_fragment(std::string_view text) const;
    [[nodiscard]] std::vector<std::string> token_texts(std::span<const TokenId> ids) const;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend class FrontendTestAccess;
    friend Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);

} // namespace sinfer::family
