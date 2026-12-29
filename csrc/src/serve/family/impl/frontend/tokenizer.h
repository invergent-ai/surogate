#pragma once

#include "family/impl/frontend/chat_template.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sinfer::family::frontend_internal {

struct EncodeOptions {
    bool parse_added_tokens = true;
    bool add_bos = true;
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
    /// The chat template in force. The delegate renders it; a
    /// standalone template takes precedence over tokenizer_config.json's copy,
    /// which is the HF convention the project tokenizer implements.
    std::string_view chat_template_jinja;
    /// Set when the family reproduces no hand-written renderer for this template, so
    /// the artifact's own Jinja is the only thing that can render it. Rendering is
    /// independent of the encoding scheme: a BPE checkpoint carrying its own template
    /// -- what every GGUF is -- needs the renderer just as a SentencePiece one does.
    bool render_chat_template = false;
};

namespace project_delegate {
/// Opaque holder for the project tokenizer (csrc/src/tokenizer), so this header
/// does not drag its includes into every frontend translation unit. It is a BPE
/// tokenizer that also implements SentencePiece, and it owns the Jinja renderer.
struct Handle;
void destroy(Handle* handle);
struct Deleter {
    void operator()(Handle* handle) const { destroy(handle); }
};
} // namespace project_delegate

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    std::vector<int> encode(std::string_view text, EncodeOptions options = {}) const;
    /// encode() of a whole rendered prompt, reusing the ids of a recent one that opens with the
    /// same bytes. Everything before the last added token that starts at least the longest added
    /// token's length inside the shared bytes is taken from that prompt; only the rest is encoded.
    /// An ordinary span between added tokens encodes on its own, and the added-token scan reads no
    /// further ahead than its longest token, so the ids are exactly encode()'s. An agent re-sends
    /// its whole conversation every turn; this encodes what the turn appended. A SentencePiece
    /// checkpoint (encoded by the project tokenizer) and short texts take encode().
    std::vector<int> encode_reusing_prefix(std::string_view text, std::string_view scope = {}) const;
    std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    std::string decode_token_bytes(int id, bool skip_special_tokens = false) const;

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept {
        return default_stop_token_ids_;
    }

    /// True when this checkpoint's chat template is rendered by the project
    /// tokenizer from the artifact's own Jinja, rather than reproduced by the
    /// family's hand-written ChatML.
    [[nodiscard]] bool renders_chat_template() const noexcept;
    /// Renders the artifact's own Jinja template. Messages are (role, content), and
    /// the variables are what the request asked the template for -- each one left
    /// undefined unless the template was found to honour it.
    [[nodiscard]] std::string
    render_chat_template(const std::vector<std::pair<std::string, std::string>>& messages,
                         bool add_generation_prompt,
                         const ChatTemplateVariables& variables = {}) const;

    [[nodiscard]] std::string render_chat_template_json(
        const std::string& messages_json, const std::vector<std::string>& tool_jsons,
        bool add_generation_prompt, const ChatTemplateVariables& variables = {}) const;

    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return id_to_token_.size(); }
    [[nodiscard]] bool is_special_token(int id) const noexcept;
    /// Any added token, special or not (Qwen3.5's `<think>` is not special): text is split at added tokens before
    /// the model's own merges, so the ids before one do not depend on the text after it.
    [[nodiscard]] bool is_added_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;
    /// The longest token string in the vocabulary, added tokens included, in code points: what
    /// vLLM calls max_chars_per_token, max(len(t) for t in tokenizer.get_vocab()).
    [[nodiscard]] std::size_t max_chars_per_token() const noexcept { return max_chars_per_token_; }
    /// transformers' `all_special_tokens` (5.x): tokenizer_config.json's named tokens (bos, eos, unk, sep, pad,
    /// cls, mask) and its `extra_special_tokens` -- or, where it has none, `additional_special_tokens` -- with
    /// their ids. vLLM's parsers drop these from the output text (serve/vllm_qwen3_parser.h).
    [[nodiscard]] const std::vector<std::pair<int, std::string>>& named_special_tokens() const noexcept {
        return named_special_tokens_;
    }
    /// The id of a token spelled exactly `spelling` (an added token's content, or a vocabulary entry), if any.
    [[nodiscard]] std::optional<int> token_id(std::string_view spelling) const;

private:
    std::vector<std::string> id_to_token_;
    std::vector<bool> valid_token_ids_;
    std::unordered_map<std::string, int> vocab_token_to_id_;
    std::unordered_map<std::string, int> bpe_merge_ranks_;
    bool has_bpe_merges_ = true;
    bool ignore_merges_ = false;
    bool normalize_nfc_ = false;
    /// Ordered Split stages preceding ByteLevel, including single-stage rules.
    std::vector<std::string> split_patterns_;
    /// How many digits a pre-token may hold. Every checkpoint this family served until GLM-5.3
    /// declares `\p{N}` and takes one; GLM-5.3 declares `\p{N}{1,3}` and takes up to three,
    /// which is what makes "3,344" tokenise as `3` `,` `34` `4` rather than as five digits. It
    /// is read from the pre-tokenizer the artifact declares, not compiled in: the rule was the
    /// Qwen family's, and it was the splitter's name that said so.
    std::size_t max_digit_run_ = 1;
    std::vector<AddedToken> added_tokens_;
    struct AddedTokenNode {
        std::unordered_map<unsigned char, std::size_t> children;
        std::size_t token_index = std::string::npos;
    };
    // Immutable after load. Longest matches do not require scanning every token
    // sharing a prefix, including large sets of reserved image placeholders.
    std::vector<AddedTokenNode> added_token_trie_;
    std::vector<int> default_stop_token_ids_;
    int automatic_bos_id_ = -1;

    /// Set when this checkpoint uses the SentencePiece scheme, which the
    /// byte-level path above cannot represent. Encode and decode delegate to it;
    /// everything else -- the vocabulary, the added tokens, the stop ids -- is
    /// still read here, because the artifact contract is the same either way.
    std::unique_ptr<project_delegate::Handle, project_delegate::Deleter> delegate_;
    /// The delegate always renders when present; it encodes only for SentencePiece,
    /// so a BPE checkpoint keeps the encoder above and gains nothing but the renderer.
    bool delegate_encodes_ = false;
    // encode_reusing_prefix(): recent prompts' ids and where their added tokens start.
    struct PrefixCache;
    std::size_t longest_added_token_ = 0;
    std::size_t max_chars_per_token_ = 0;
    std::vector<std::pair<int, std::string>> named_special_tokens_;
    std::shared_ptr<PrefixCache> prefix_cache_;
    void append_ids_with_added_tokens(std::string_view text, std::vector<int>& ids,
                                      std::vector<std::uint32_t>* added_bytes,
                                      std::vector<std::uint32_t>* added_ids,
                                      std::size_t byte_base) const;
};

} // namespace sinfer::family::frontend_internal
