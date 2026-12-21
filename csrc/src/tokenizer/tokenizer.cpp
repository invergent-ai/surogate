// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// HuggingFace tokenizer.json loader with tiktoken-speed BPE.

#include "tokenizer.h"
#include "bpe.h"
#include "tok_profile.h"
#include "unicode.h"

#include <minja/minja.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>
#include <fmt/format.h>

// minja uses nlohmann::ordered_json as its 'json' type. We only use it for
// template rendering (small objects). For parsing the large tokenizer.json
// (10+ MB, 150k+ vocab entries) we use unordered nlohmann::json which is ~100x faster.
using json = nlohmann::ordered_json;  // for minja interop
using fast_json = nlohmann::json;     // for tokenizer.json parsing

namespace tokenizer {

// ============================================================================
// Byte-level encoding tables (GPT-2 style)
// Maps each byte 0-255 to a visible Unicode character.
// This is how HuggingFace BPE tokenizers with ByteLevel pre-tokenizer work:
// raw bytes are mapped to printable Unicode chars before BPE, then unmapped
// after decode. E.g. space (0x20) -> 'Ġ' (U+0120).
// ============================================================================

static std::vector<uint32_t> build_bytes_to_unicode() {
    std::vector<uint32_t> table(256);
    // Printable ASCII ranges that map to themselves
    int n = 0;
    for (int i = 0; i < 256; i++) {
        if ((i >= 0x21 && i <= 0x7E) || (i >= 0xA1 && i <= 0xAC) || (i >= 0xAE && i <= 0xFF)) {
            table[i] = static_cast<uint32_t>(i);
        } else {
            table[i] = static_cast<uint32_t>(256 + n);
            n++;
        }
    }
    return table;
}

static std::unordered_map<uint32_t, uint8_t> build_unicode_to_bytes() {
    auto fwd = build_bytes_to_unicode();
    std::unordered_map<uint32_t, uint8_t> rev;
    rev.reserve(256);
    for (int i = 0; i < 256; i++) {
        rev[fwd[i]] = static_cast<uint8_t>(i);
    }
    return rev;
}

// Convert a UTF-8 string (byte-level encoded) back to raw bytes.
static std::string byte_level_decode(const std::string& text) {
    static const auto unicode_to_byte = build_unicode_to_bytes();
    std::string result;
    result.reserve(text.size());
    auto cpts = unicode_cpts_from_utf8(text);
    for (uint32_t cp : cpts) {
        auto it = unicode_to_byte.find(cp);
        if (it != unicode_to_byte.end()) {
            result.push_back(static_cast<char>(it->second));
        } else {
            // Codepoint not in byte-level table; pass through as UTF-8
            result += unicode_cpt_to_utf8(cp);
        }
    }
    return result;
}

// Convert raw bytes to byte-level encoded UTF-8 string.
static std::string byte_level_encode(const std::string& text) {
    static const auto bytes_to_unicode = build_bytes_to_unicode();
    std::string result;
    result.reserve(text.size() * 2);
    for (unsigned char c : text) {
        result += unicode_cpt_to_utf8(bytes_to_unicode[c]);
    }
    return result;
}

// ============================================================================
// Tokenizer Implementation
// ============================================================================

struct Tokenizer::Impl {
    // BPE model
    Encoder encoder;                                         // byte_seq -> rank
    std::unordered_map<Rank, std::vector<uint8_t>> decoder;  // rank -> byte_seq
    EncoderLookup* encoder_lookup = nullptr;                 // fast lookup (no alloc)

    // Added tokens (ALL added tokens — matched before pre-tokenization during encode)
    std::unordered_map<std::string, Rank> added_tokens_encoder;  // text -> id
    std::unordered_map<Rank, std::string> added_tokens_decoder;  // id -> text (plain-text decode, no byte-level)
    struct AddedTokenNode {
        std::unordered_map<unsigned char, std::size_t> next;
        std::optional<Rank> id;
    };
    std::vector<AddedTokenNode> added_token_trie;

    void build_added_token_trie() {
        added_token_trie.emplace_back();
        for (const auto& [token, id] : added_tokens_encoder) {
            if (token.empty()) { throw std::runtime_error("Tokenizer: added tokens must not be empty"); }
            std::size_t node = 0;
            for (unsigned char byte : token) {
                const auto found = added_token_trie[node].next.find(byte);
                if (found != added_token_trie[node].next.end()) {
                    node = found->second;
                } else {
                    const auto child = added_token_trie.size();
                    added_token_trie[node].next.emplace(byte, child);
                    added_token_trie.emplace_back();
                    node = child;
                }
            }
            added_token_trie[node].id = id;
        }
    }

    // Special tokens (subset of added tokens with special=true)
    std::unordered_set<Rank> special_token_ids;

    // Pre-tokenizer regex patterns (from tokenizer.json)
    std::vector<std::string> pre_tokenizer_regex;

    // Whether byte-level pre-tokenizer is active
    bool byte_level = false;

    // SentencePiece scheme (Metaspace + byte fallback), as Llama 2, TinyLlama and
    // the Gemma family use. It is not the same BPE as the GPT-2 byte-level one:
    // there is no pre-tokenizer regex and no byte-level alphabet. The word mark
    // takes the place of a space, and what the merges cannot place is spelled one
    // raw byte at a time through the vocabulary's <0xNN> entries.
    //
    // The scheme is decided by the tokenizer.json, never by the architecture:
    // model_type "llama" covers both Llama 2, which is SentencePiece, and
    // Llama 3, which is byte-level, so keying on it would be wrong half the time.
    bool spm = false;
    std::string spm_replacement;              // the word mark, U+2581 in practice
    bool spm_prepend            = false;      // normalizer opens the text with one
    bool spm_strip_leading_space = false;     // decoder removes the one it added
    std::unordered_map<Rank, uint8_t> spm_byte_of_token;  // <0xNN> -> the byte
    // "left right" -> its position in the merges list. The byte-level path takes
    // the vocabulary id as the merge rank, which holds when ids were assigned in
    // merge order. A SentencePiece conversion orders ids by piece score instead,
    // so the two disagree -- "\xe2\x96\x81\xe2\x96\x81" sits at id 259 and would
    // be merged before pairs the training actually learned first. The merges list
    // is the authority here.
    std::unordered_map<std::string, int> spm_merge_rank;

    // Normalizer type
    enum class Normalizer {
        NONE,
        NFC,
        NFD,
        NFKC,
        NFKD
    } normalizer = Normalizer::NONE;

    // Well-known token IDs
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t pad_id = -1;
    int32_t unk_id = -1;

    // Total vocab size (regular + special)
    int32_t vocab_size_ = 0;

    // Named special tokens (e.g. "eos_token" -> "<|im_end|>")
    std::unordered_map<std::string, std::string> named_special_tokens;

    // Config flags
    bool add_bos = false;
    bool add_eos = false;

    // Chat template — raw Jinja AST (no capability probing overhead)
    std::shared_ptr<minja::TemplateNode> chat_tmpl_root;
    std::string bos_token_str;
    std::string eos_token_str;
    // Whether the template references strftime_now(); set from the template
    // source at load. When false we skip building the (allocating) callable +
    // capturing the clock on every render. Defaults false for templates with no
    // chat template at all (no render happens); the load sites set it per source.
    bool template_uses_strftime = false;

    ~Impl() {
        delete encoder_lookup;
    }

    // Render the chat template with the given messages and options.
    std::string render_chat_template(const nlohmann::ordered_json& messages,
                                     bool add_generation_prompt,
                                     const ChatTemplateVariables& variables = {},
                                     const std::vector<std::string>& tool_jsons = {}) const {
        if (!chat_tmpl_root) {
            throw std::runtime_error("No chat template loaded.");
        }
        auto ctx_json = json({
            {"messages", messages},
            {"add_generation_prompt", add_generation_prompt},
        });
        // Only define a variable when the caller asked for it. The templates gate
        // on `is defined`, so leaving one unset preserves the template's own
        // default -- which is the only correct rendering of a template that was
        // written elsewhere.
        if (variables.enable_thinking.has_value()) {
            ctx_json["enable_thinking"] = *variables.enable_thinking;
        }
        if (variables.reasoning_effort.has_value()) {
            ctx_json["reasoning_effort"] = *variables.reasoning_effort;
        }
        if (variables.preserve_thinking.has_value()) {
            ctx_json["preserve_thinking"] = *variables.preserve_thinking;
            ctx_json["clear_thinking"] = !*variables.preserve_thinking;
        }
        if (!tool_jsons.empty()) {
            ctx_json["tools"] = json::array();
            for (const auto& tool : tool_jsons) { ctx_json["tools"].push_back(json::parse(tool)); }
        }
        auto context = minja::Context::make(ctx_json);
        context->set("bos_token", bos_token_str);
        context->set("eos_token", eos_token_str);

        if (template_uses_strftime) {
            auto now = std::chrono::system_clock::now();
            context->set(
                "strftime_now",
                minja::Value::callable([now](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) {
                    args.expectArgs("strftime_now", {1, 1}, {0, 0});
                    auto fmt = args.args[0].get<std::string>();
                    auto t = std::chrono::system_clock::to_time_t(now);
                    auto lt = *std::localtime(&t);
                    std::ostringstream ss;
                    ss << std::put_time(&lt, fmt.c_str());
                    return ss.str();
                }));
        }

        TokTimer _t(tok_profile().render_walk_ns);
        return chat_tmpl_root->render(context);
    }

    // Render the first `count` messages without materializing a ChatMessage
    // subvector (the O(n²) copy the per-round training renders used to pay).
    std::string render_prefix(const std::vector<ChatMessage>& messages,
                              size_t count,
                              bool add_generation_prompt,
                              const ChatTemplateVariables& variables = {}) const {
        TokTimer _t(tok_profile().render_ns);
        if (tok_profile_enabled()) tok_profile().renders.fetch_add(1, std::memory_order_relaxed);
        nlohmann::ordered_json arr = nlohmann::ordered_json::array();
        for (size_t k = 0; k < count && k < messages.size(); ++k) {
            arr.push_back({{"role", messages[k].role}, {"content", messages[k].content}});
        }
        return render_chat_template(arr, add_generation_prompt, variables);
    }

    void build_lookup() {
        delete encoder_lookup;
        encoder_lookup = new EncoderLookup(encoder);
    }

    // Encode a single pre-tokenized piece (after regex split + byte-level encoding).
    // Returns token IDs.
    void encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
        auto key = std::vector<uint8_t>(piece.begin(), piece.end());
        auto it = encoder.find(key);
        if (it != encoder.end()) {
            out.push_back(static_cast<int32_t>(it->second));
            return;
        }
        // BPE merge — byte fallback inside EncoderLookup::get covers bytes
        // that only exist in the vocab as "<0xXX>" forms. Defense in depth:
        // any RANK_MAX that slips through here means the vocab doesn't have
        // a byte at all, which would silently land as -1 in input_ids and
        // crash the embedding kernel at runtime. Surface it at tokenize
        // time with a clear error instead.
        auto ranks = byte_pair_encode(reinterpret_cast<const uint8_t*>(piece.data()), piece.size(), *encoder_lookup);
        for (Rank r : ranks) {
            if (r == RANK_MAX) {
                std::string hex;
                for (size_t i = 0; i < piece.size() && i < 16; ++i) {
                    char buf[4];
                    std::snprintf(buf, sizeof(buf), "%02X ", static_cast<unsigned char>(piece[i]));
                    hex += buf;
                }
                throw std::runtime_error("Tokenizer::encode_piece: BPE produced an unresolvable byte sequence "
                                         "(piece_len=" +
                                         std::to_string(piece.size()) + ", hex=" + hex +
                                         "). Vocab is missing raw-byte and <0xXX> entries for at least one byte.");
            }
            out.push_back(static_cast<int32_t>(r));
        }
    }

    // Metaspace normalisation: open the text with the word mark, then let the
    // mark stand in for every space. This is what makes a word-initial piece
    // distinguishable from the same letters mid-word, which is the whole point
    // of the scheme.
    std::string spm_normalize(const std::string& text) const {
        std::string out;
        out.reserve(text.size() + spm_replacement.size());
        // Text that already opens with a space carries its own word mark once the
        // substitution below runs, so prepending a second one would encode a
        // space the caller never wrote. This is SentencePiece's dummy-prefix
        // suppression, and it is observable: " leading space" is "\xe2\x96\x81leading"
        // and not "\xe2\x96\x81\xe2\x96\x81leading".
        const bool opens_with_mark =
            text.rfind(' ', 0) == 0 ||
            (!spm_replacement.empty() && text.rfind(spm_replacement, 0) == 0);
        if (spm_prepend && !opens_with_mark) out += spm_replacement;
        for (char c : text) {
            if (c == ' ') {
                out += spm_replacement;
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    // SentencePiece BPE.
    //
    // The byte-level path seeds its merges with single BYTES, which is right when
    // every byte is itself a vocabulary entry. Here it is not: the word mark is
    // three bytes and no two of them form a token, so a byte-seeded merge can
    // never build "\xe2\x96\x81" and spells it as three byte-fallback ids
    // instead. Seed with whole characters, then merge by the same lowest-rank
    // rule.
    void spm_encode(const std::string& text, std::vector<int32_t>& out) const {
        // Symbols are spans of `text`, not copies. Every merge joins neighbours,
        // so a merged symbol is always a contiguous substring of the input and a
        // {begin, length} pair describes it for free.
        struct Symbol {
            std::int32_t prev;
            std::int32_t next;
            std::uint32_t begin;
            std::uint32_t length; // zero once merged away
        };
        std::vector<Symbol> symbols;
        for (size_t i = 0; i < text.size();) {
            const size_t len   = std::min(unicode_len_utf8(text[i]), text.size() - i);
            const auto index   = static_cast<std::int32_t>(symbols.size());
            symbols.push_back({index - 1, -1, static_cast<std::uint32_t>(i),
                               static_cast<std::uint32_t>(len)});
            if (index > 0) { symbols[static_cast<size_t>(index) - 1].next = index; }
            i += len;
        }
        if (symbols.empty()) return;

        const auto rank_of = [&](std::uint32_t begin, std::uint32_t length) -> std::optional<Rank> {
            const auto* first = reinterpret_cast<const uint8_t*>(text.data()) + begin;
            const std::vector<uint8_t> key(first, first + length);
            const auto found = encoder.find(key);
            if (found == encoder.end()) return std::nullopt;
            return found->second;
        };

        // The merge table is keyed on "left\0right". Building that key into one
        // reused buffer keeps the hot path free of allocation.
        std::string key;
        const auto merge_rank = [&](std::int32_t left, std::int32_t right) -> std::optional<int> {
            const Symbol& l = symbols[static_cast<size_t>(left)];
            const Symbol& r = symbols[static_cast<size_t>(right)];
            key.assign(text, l.begin, l.length);
            key.push_back('\x00');
            key.append(text, r.begin, r.length);
            const auto found = spm_merge_rank.find(key);
            if (found == spm_merge_rank.end()) return std::nullopt;
            return found->second;
        };

        // Merge the pair the training learned earliest, then only reconsider the
        // two pairs that merge created. Rescanning every pair after every merge
        // is what made this quadratic: an 8k-token prompt took ~29 s, against
        // ~30 ms for the same text through the reference tokenizer.
        //
        // Ties go to the leftmost pair, which is what a left-to-right scan for a
        // strictly smaller rank picked before; here the heap orders by rank and
        // then by position, which is the same choice.
        struct Candidate {
            int rank;
            std::uint32_t begin;
            std::int32_t left;
            std::int32_t right;
            std::uint32_t left_length;
            std::uint32_t right_length;
        };
        const auto later = [](const Candidate& a, const Candidate& b) {
            if (a.rank != b.rank) { return a.rank > b.rank; }
            return a.begin > b.begin;
        };
        std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> pending(later);

        const auto offer = [&](std::int32_t left, std::int32_t right) {
            if (left < 0 || right < 0) { return; }
            const auto rank = merge_rank(left, right);
            if (!rank.has_value()) { return; }
            const Symbol& l = symbols[static_cast<size_t>(left)];
            pending.push({*rank, l.begin, left, right, l.length,
                          symbols[static_cast<size_t>(right)].length});
        };
        for (std::int32_t i = 0; symbols[static_cast<size_t>(i)].next >= 0;
             i = symbols[static_cast<size_t>(i)].next) {
            offer(i, symbols[static_cast<size_t>(i)].next);
        }

        while (!pending.empty()) {
            const Candidate best = pending.top();
            pending.pop();
            Symbol& left = symbols[static_cast<size_t>(best.left)];
            Symbol& right = symbols[static_cast<size_t>(best.right)];
            // A candidate goes stale when either side has since been merged.
            // Checking the lengths it was queued with is enough to tell.
            if (left.next != best.right || left.length != best.left_length ||
                right.length != best.right_length || left.length == 0 || right.length == 0) {
                continue;
            }
            left.length += right.length;
            left.next = right.next;
            if (right.next >= 0) { symbols[static_cast<size_t>(right.next)].prev = best.left; }
            right.length = 0;
            offer(left.prev, best.left);
            offer(best.left, left.next);
        }

        for (std::int32_t i = 0; i >= 0; i = symbols[static_cast<size_t>(i)].next) {
            const Symbol& symbol = symbols[static_cast<size_t>(i)];
            const auto rank      = rank_of(symbol.begin, symbol.length);
            if (rank.has_value()) {
                out.push_back(static_cast<int32_t>(*rank));
                continue;
            }
            // What the merges could not place is spelled one raw byte at a time.
            for (std::uint32_t b = 0; b < symbol.length; ++b) {
                const auto byte = static_cast<unsigned char>(text[symbol.begin + b]);
                char named[7];
                std::snprintf(named, sizeof(named), "<0x%02X>", byte);
                const std::vector<uint8_t> key_bytes(named, named + std::strlen(named));
                const auto found = encoder.find(key_bytes);
                if (found == encoder.end()) {
                    throw std::runtime_error(
                        std::string("Tokenizer::encode: vocabulary defines no <0xNN> token for byte ") +
                        named);
                }
                out.push_back(static_cast<int32_t>(found->second));
            }
        }
    }

    // Encode ordinary text (no special token handling).
    std::vector<int32_t> encode_ordinary_impl(const std::string& text) const {
        std::vector<int32_t> result;
        if (text.empty()) return result;

        // SentencePiece has no pre-tokenizer: BPE runs over the whole normalised
        // chunk, and the vocabulary's keys are the pieces themselves rather than
        // a byte-level re-encoding of them.
        if (spm) {
            TokTimer _t(tok_profile().bpe_ns);
            spm_encode(spm_normalize(text), result);
            return result;
        }

        // Pre-tokenize: split by regex patterns.
        // unicode_regex_split already applies byte-level encoding (GPT-2 style)
        // to each piece, so the returned strings match the vocab keys directly.
        std::vector<std::string> pieces;
        {
            TokTimer _t(tok_profile().pretok_ns);
            pieces = unicode_regex_split(text, pre_tokenizer_regex);
        }

        {
            TokTimer _t(tok_profile().bpe_ns);
            for (const auto& piece : pieces) {
                encode_piece(piece, result);
            }
        }
        return result;
    }

    // Encode with added/special token handling.
    // Splits text around all added tokens (both special=true and special=false),
    // encodes the non-added-token parts with BPE, and emits added tokens as single IDs.
    std::vector<int32_t> encode_impl(const std::string& text, bool use_special) const {
        if (!use_special || added_tokens_encoder.empty()) {
            return encode_ordinary_impl(text);
        }

        std::vector<int32_t> result;

        // Leftmost match wins; at that position take the longest token. Walk
        // the immutable trie instead of searching the remaining prompt once
        // for every added token after each image placeholder.
        size_t pos = 0;
        size_t ordinary_begin = 0;
        while (pos < text.size()) {
            std::size_t node = 0, best_end = pos;
            std::optional<Rank> best_id;
            for (std::size_t end = pos; end < text.size(); ++end) {
                const auto found = added_token_trie[node].next.find(static_cast<unsigned char>(text[end]));
                if (found == added_token_trie[node].next.end()) { break; }
                node = found->second;
                if (added_token_trie[node].id) {
                    best_id = added_token_trie[node].id;
                    best_end = end + 1;
                }
            }
            if (!best_id) { ++pos; continue; }
            if (pos > ordinary_begin) {
                auto prefix = encode_ordinary_impl(text.substr(ordinary_begin, pos - ordinary_begin));
                result.insert(result.end(), prefix.begin(), prefix.end());
            }
            result.push_back(static_cast<int32_t>(*best_id));
            pos = ordinary_begin = best_end;
        }
        if (ordinary_begin < text.size()) {
            auto tail = encode_ordinary_impl(text.substr(ordinary_begin));
            result.insert(result.end(), tail.begin(), tail.end());
        }

        return result;
    }
};

// ============================================================================
// Public API
// ============================================================================

Tokenizer::Tokenizer()
    : impl_(std::make_unique<Impl>()) {
}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Tokenizer Tokenizer::from_pretrained(const std::string& model_dir) {
    namespace fs = std::filesystem;
    const auto dir = fs::path(model_dir);

    const auto slurp = [](const fs::path& path) -> std::string {
        if (!fs::exists(path)) return {};
        std::ifstream f(path);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };

    Sources sources;
    sources.tokenizer_json = slurp(dir / "tokenizer.json");
    if (sources.tokenizer_json.empty()) {
        throw std::runtime_error(fmt::format("tokenizer.json not found in {}", model_dir));
    }
    sources.model_config_json     = slurp(dir / "config.json");
    sources.tokenizer_config_json = slurp(dir / "tokenizer_config.json");
    sources.chat_template_jinja   = slurp(dir / "chat_template.jinja");
    return from_sources(sources);
}

Tokenizer Tokenizer::from_sources(const Sources& sources) {
    if (sources.tokenizer_json.empty()) {
        throw std::runtime_error("Tokenizer::from_sources: tokenizer_json is required");
    }

    // Parse tokenizer.json using fast (unordered) JSON — ~100x faster than ordered_json
    // for the 10+ MB file with 150k+ vocab entries.
    const fast_json data = fast_json::parse(sources.tokenizer_json);

    Tokenizer tok;
    auto& impl = *tok.impl_;

    // ---- Model (BPE) ----
    auto& model = data.at("model");
    std::string model_type = model.at("type");
    if (model_type != "BPE") {
        throw std::runtime_error(fmt::format("Unsupported tokenizer model type: {} (only BPE supported)", model_type));
    }

    // Load vocabulary: { "token_str": rank, ... }
    auto& vocab = model.at("vocab");
    impl.encoder.reserve(vocab.size());
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        std::string token_str = it.key();
        Rank rank = it.value().get<Rank>();
        std::vector<uint8_t> token_bytes(token_str.begin(), token_str.end());
        impl.encoder[token_bytes] = rank;
        impl.decoder[rank] = token_bytes;
    }

    // Load merges (for rank ordering validation — ranks are already in vocab).
    // In HuggingFace format, merges encode the training order.
    // The vocab already contains the correct rank for each token, so we don't
    // need to rebuild the merge table. The BPE algorithm uses encoder lookups
    // directly (tiktoken-style).
    // We do verify merge count for sanity.
    if (model.contains("merges") && model["merges"].is_array()) {
        size_t num_merges = model["merges"].size();
        (void)num_merges;  // Used only for sanity check if needed
    }

    impl.vocab_size_ = static_cast<int32_t>(impl.encoder.size());

    // ---- Normalizer ----
    if (data.contains("normalizer") && !data["normalizer"].is_null()) {
        auto& norm = data["normalizer"];
        std::string norm_type = norm.at("type");
        if (norm_type == "NFC")
            impl.normalizer = Impl::Normalizer::NFC;
        else if (norm_type == "NFD")
            impl.normalizer = Impl::Normalizer::NFD;
        else if (norm_type == "NFKC")
            impl.normalizer = Impl::Normalizer::NFKC;
        else if (norm_type == "NFKD")
            impl.normalizer = Impl::Normalizer::NFKD;
    }

    // ---- Detect ByteLevel from tokenizer.json ----
    // Check pre_tokenizer, post_processor, and decoder for ByteLevel.
    auto has_byte_level = [](const json& obj) -> bool {
        if (obj.is_null()) return false;
        if (obj.at("type") == "ByteLevel") return true;
        if (obj.at("type") == "Sequence" && obj.contains("pretokenizers")) {
            for (auto& sub : obj["pretokenizers"]) {
                if (sub.at("type") == "ByteLevel") return true;
            }
        }
        return false;
    };
    for (const auto& key : {"pre_tokenizer", "post_processor", "decoder"}) {
        if (data.contains(key) && !data[key].is_null()) {
            if (has_byte_level(data[key])) {
                impl.byte_level = true;
                break;
            }
        }
    }

    // ---- SentencePiece (Metaspace + byte fallback) ----
    // Read off the tokenizer.json rather than the architecture: model_type
    // "llama" is Llama 2 (SentencePiece) and Llama 3 (byte-level) both.
    std::function<void(const json&)> scan_normalizer = [&](const json& node) {
        if (!node.is_object() || !node.contains("type")) return;
        const std::string type = node.at("type").get<std::string>();
        if (type == "Sequence" && node.contains("normalizers")) {
            for (const auto& sub : node.at("normalizers")) scan_normalizer(sub);
            return;
        }
        if (type == "Prepend") {
            impl.spm_prepend = true;
            if (node.contains("prepend")) impl.spm_replacement = node.at("prepend").get<std::string>();
        } else if (type == "Replace" && node.contains("pattern") && node.contains("content")) {
            const auto& pattern = node.at("pattern");
            if (pattern.is_object() && pattern.contains("String") &&
                pattern.at("String").get<std::string>() == " ") {
                impl.spm_replacement = node.at("content").get<std::string>();
            }
        }
    };
    if (data.contains("normalizer") && !data["normalizer"].is_null()) {
        scan_normalizer(data["normalizer"]);
    }
    const bool declares_byte_fallback =
        data.contains("model") && data["model"].contains("byte_fallback") &&
        data["model"]["byte_fallback"].is_boolean() && data["model"]["byte_fallback"].get<bool>();
    if (!impl.spm_replacement.empty() || declares_byte_fallback) {
        impl.spm        = true;
        impl.byte_level = false;
        if (model.contains("merges") && model["merges"].is_array()) {
            int rank = 0;
            for (const auto& entry : model["merges"]) {
                std::string left;
                std::string right;
                if (entry.is_string()) {
                    const std::string pair = entry.get<std::string>();
                    const size_t gap       = pair.find(' ');
                    if (gap == std::string::npos) continue;
                    left  = pair.substr(0, gap);
                    right = pair.substr(gap + 1);
                } else if (entry.is_array() && entry.size() == 2) {
                    left  = entry[0].get<std::string>();
                    right = entry[1].get<std::string>();
                } else {
                    continue;
                }
                impl.spm_merge_rank.emplace(left + '\x00' + right, rank++);
            }
        }
        if (impl.spm_replacement.empty()) impl.spm_replacement = "\xe2\x96\x81";  // U+2581
        // A SentencePiece conversion states its prefix in the post-processor
        // rather than in tokenizer_config: TinyLlama sets no add_bos_token and
        // still opens every sequence with <s>. Reading only the config would
        // hand the model a prompt shape it never saw in training.
        if (data.contains("post_processor") && !data["post_processor"].is_null()) {
            const auto& post = data["post_processor"];
            if (post.value("type", std::string()) == "TemplateProcessing" &&
                post.contains("single") && post["single"].is_array() &&
                !post["single"].empty() && post["single"][0].contains("SpecialToken")) {
                impl.add_bos = true;
            }
        }
        // The decoder strips the space the Prepend put there.
        impl.spm_strip_leading_space = impl.spm_prepend;
        // <0xNN> -> the byte it stands for, so decode can spell it back out.
        for (const auto& [token, rank] : impl.encoder) {
            const std::string text(token.begin(), token.end());
            if (text.size() != 6 || text[0] != '<' || text[1] != '0' || text[2] != 'x' ||
                text[5] != '>') {
                continue;
            }
            const auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return -1;
            };
            const int hi = hex(text[3]);
            const int lo = hex(text[4]);
            if (hi < 0 || lo < 0) continue;
            impl.spm_byte_of_token[rank] = static_cast<uint8_t>(hi * 16 + lo);
        }
    }

    // ---- Pre-tokenizer: detect from model architecture (config.json) ----
    // Like llama.cpp, we use hard-coded regex patterns per architecture.
    // Each pattern has a matching hand-optimized C++ implementation in unicode.cpp,
    // so no regex engine is needed.
    std::string architecture;
    if (!sources.model_config_json.empty()) {
        const fast_json model_config = fast_json::parse(sources.model_config_json);
        architecture                 = model_config.value("model_type", "");
    }

    if (architecture == "qwen2" || architecture == "qwen3" || architecture == "qwen3_moe" ||
        architecture == "qwen3_vl" || architecture == "qwen3_vl_moe") {
        // Qwen2/3 family: single-digit number matching
        impl.pre_tokenizer_regex = {
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
            "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        };
    } else if (architecture == "qwen3_5" || architecture == "qwen3_5_moe") {
        // Qwen3.5: includes \p{M} (accent marks) in letter matching
        impl.pre_tokenizer_regex = {
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| "
            "?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        };
    } else if (architecture == "llama" || architecture == "smollm" || architecture == "smollm3" ||
               architecture == "mistral" || architecture == "gemma" || architecture == "gemma2" ||
               architecture == "phi3" || architecture == "chatglm") {
        // Llama3 family: 1-3 digit number matching
        impl.pre_tokenizer_regex = {
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| "
            "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        };
    } else if (architecture == "gpt_oss" || architecture == "gpt-oss") {
        // GPT-OSS family: case-aware OpenAI word splitting with 1-3 digit groups.
        impl.pre_tokenizer_regex = {
            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'"
            "ve|'m|'ll|'d)?|"
            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'"
            "ve|'m|'ll|'d)?|"
            "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        };
    } else if (architecture == "gpt2" || architecture == "gpt_bigcode") {
        // GPT-2 family
        impl.pre_tokenizer_regex = {
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
        };
    } else {
        // Unknown architecture: fall back to parsing regex from tokenizer.json
        if (data.contains("pre_tokenizer") && !data["pre_tokenizer"].is_null()) {
            auto& pre_tok = data["pre_tokenizer"];
            auto extract_regex = [&](const json& obj) {
                if (obj.at("type") == "Split" && obj.contains("pattern")) {
                    auto& pattern = obj["pattern"];
                    if (pattern.contains("Regex")) {
                        impl.pre_tokenizer_regex.push_back(pattern["Regex"].get<std::string>());
                    }
                }
            };
            if (pre_tok.at("type") == "Sequence") {
                for (auto& sub : pre_tok.at("pretokenizers")) {
                    extract_regex(sub);
                }
            } else {
                extract_regex(pre_tok);
            }
        }
        // If still empty, use GPT-2 default
        if (impl.pre_tokenizer_regex.empty()) {
            impl.pre_tokenizer_regex = {
                "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
            };
        }
    }

    // ---- Added tokens ----
    // ALL added tokens are matched before pre-tokenization during encode.
    // Only special=true tokens are flagged in special_token_ids (for is_special_token()).
    if (data.contains("added_tokens") && data["added_tokens"].is_array()) {
        for (auto& tok_obj : data["added_tokens"]) {
            std::string content = tok_obj.at("content").get<std::string>();
            Rank id = tok_obj.at("id").get<Rank>();
            bool is_special = tok_obj.value("special", false);

            // All added tokens get matched during encode and decoded as plain text.
            impl.added_tokens_encoder[content] = id;
            impl.added_tokens_decoder[id] = content;

            if (is_special) {
                impl.special_token_ids.insert(id);
            }

            // Also add to BPE encoder/decoder if not already present.
            std::vector<uint8_t> bytes(content.begin(), content.end());
            if (impl.encoder.find(bytes) == impl.encoder.end()) {
                impl.encoder[bytes] = id;
                impl.decoder[id] = bytes;
                impl.vocab_size_ = std::max(impl.vocab_size_, static_cast<int32_t>(id + 1));
            }
        }
    }

    // ---- Load tokenizer_config.json for extra metadata ----
    if (!sources.tokenizer_config_json.empty()) {
        const fast_json config = fast_json::parse(sources.tokenizer_config_json);

        // BOS/EOS/PAD token resolution
        auto resolve_token_id = [&](const fast_json& config, const std::string& key) -> int32_t {
            if (!config.contains(key) || config[key].is_null()) return -1;

            std::string token_str;
            if (config[key].is_string()) {
                token_str = config[key].get<std::string>();
            } else if (config[key].is_object() && config[key].contains("content")) {
                token_str = config[key]["content"].get<std::string>();
            } else {
                return -1;
            }

            // Store named special token
            impl.named_special_tokens[key] = token_str;

            // Look up in added tokens first
            auto it = impl.added_tokens_encoder.find(token_str);
            if (it != impl.added_tokens_encoder.end()) {
                return static_cast<int32_t>(it->second);
            }

            // Fall back to regular vocab
            std::vector<uint8_t> bytes(token_str.begin(), token_str.end());
            auto it2 = impl.encoder.find(bytes);
            if (it2 != impl.encoder.end()) {
                return static_cast<int32_t>(it2->second);
            }
            return -1;
        };

        impl.bos_id = resolve_token_id(config, "bos_token");
        impl.eos_id = resolve_token_id(config, "eos_token");
        impl.pad_id = resolve_token_id(config, "pad_token");
        if (config.contains("unk_token")) {
            impl.unk_id = resolve_token_id(config, "unk_token");
        }

        // Defaults to whatever the post-processor already established: a
        // SentencePiece conversion states its prefix there and says nothing here,
        // and reading the absent key as "false" would drop the BOS it asked for.
        impl.add_bos = config.value("add_bos_token", impl.add_bos);
        impl.add_eos = config.value("add_eos_token", false);

        // Load chat template (Jinja2 string) — parse directly, skip capability probing.
        // A standalone chat_template.jinja takes precedence (HF convention): some
        // checkpoints set the config field to "{% include 'chat_template.jinja' %}",
        // which minja cannot resolve.
        if (sources.chat_template_jinja.empty() && config.contains("chat_template") &&
            config["chat_template"].is_string()) {
            std::string tmpl_str = config["chat_template"].get<std::string>();
            impl.template_uses_strftime = tmpl_str.find("strftime_now") != std::string::npos;
            impl.chat_tmpl_root = minja::Parser::parse(tmpl_str,
                                                       {
                                                           /* .trim_blocks = */ true,
                                                           /* .lstrip_blocks = */ true,
                                                           /* .keep_trailing_newline = */ false,
                                                       });
            impl.bos_token_str =
                impl.named_special_tokens.count("bos_token") ? impl.named_special_tokens["bos_token"] : "";
            impl.eos_token_str =
                impl.named_special_tokens.count("eos_token") ? impl.named_special_tokens["eos_token"] : "";
        }
    }

    // If no chat template in tokenizer_config.json, check for chat_template.jinja file
    if (!impl.chat_tmpl_root) {
        if (!sources.chat_template_jinja.empty()) {
            const std::string tmpl_str = sources.chat_template_jinja;
            impl.template_uses_strftime = tmpl_str.find("strftime_now") != std::string::npos;
            impl.chat_tmpl_root = minja::Parser::parse(tmpl_str,
                                                       {
                                                           /* .trim_blocks = */ true,
                                                           /* .lstrip_blocks = */ true,
                                                           /* .keep_trailing_newline = */ false,
                                                       });
            impl.bos_token_str =
                impl.named_special_tokens.count("bos_token") ? impl.named_special_tokens["bos_token"] : "";
            impl.eos_token_str =
                impl.named_special_tokens.count("eos_token") ? impl.named_special_tokens["eos_token"] : "";
        }
    }

    // Base models often ship without a chat_template field.
    // Templates below are verified against llama.cpp's llm_chat_apply_template().
    if (!impl.chat_tmpl_root && !architecture.empty()) {
        std::string fallback_tmpl;

        if (architecture == "llama" || architecture == "smollm" || architecture == "smollm3") {
            fallback_tmpl = "{% for message in messages %}"
                            "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
                            "{{ message['content'] | trim }}<|eot_id|>"
                            "{% endfor %}"
                            "{% if add_generation_prompt %}"
                            "<|start_header_id|>assistant<|end_header_id|>\n\n"
                            "{% endif %}";
        } else if (architecture == "gemma4" || architecture == "gemma4_unified") {
            // Matches the official gemma-4 chat_template.jinja for plain text turns
            // (system passes through as a role; assistant renders as "model").
            fallback_tmpl = "{{ bos_token }}"
                            "{% for message in messages %}"
                            "<|turn>{{ 'model' if message['role'] == 'assistant' else message['role'] }}\n"
                            "{{ message['content'] | trim }}<turn|>\n"
                            "{% endfor %}"
                            "{% if add_generation_prompt %}"
                            "<|turn>model\n"
                            "{% endif %}";
        }

        if (!fallback_tmpl.empty()) {
            impl.template_uses_strftime = fallback_tmpl.find("strftime_now") != std::string::npos;
            impl.chat_tmpl_root = minja::Parser::parse(fallback_tmpl,
                                                       {
                                                           /* .trim_blocks = */ true,
                                                           /* .lstrip_blocks = */ true,
                                                           /* .keep_trailing_newline = */ false,
                                                       });
            impl.bos_token_str =
                impl.named_special_tokens.count("bos_token") ? impl.named_special_tokens["bos_token"] : "";
            impl.eos_token_str =
                impl.named_special_tokens.count("eos_token") ? impl.named_special_tokens["eos_token"] : "";
        }
    }

    // Build fast lookup table
    impl.build_lookup();
    impl.build_added_token_trie();

    return tok;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_special_tokens) const {
    auto result = impl_->encode_impl(text, /*use_special=*/true);
    if (add_special_tokens) {
        if (impl_->add_bos && impl_->bos_id >= 0) {
            result.insert(result.begin(), impl_->bos_id);
        }
        if (impl_->add_eos && impl_->eos_id >= 0) {
            result.push_back(impl_->eos_id);
        }
    }
    return result;
}

std::vector<int32_t> Tokenizer::encode_with_special_tokens(const std::string& text) const {
    return impl_->encode_impl(text, /*use_special=*/true);
}

std::vector<int32_t> Tokenizer::encode_ordinary(const std::string& text) const {
    return impl_->encode_ordinary_impl(text);
}

std::vector<std::vector<int32_t>> Tokenizer::encode_batch(const std::vector<std::string>& texts,
                                                          bool add_special_tokens) const {
    std::vector<std::vector<int32_t>> results(texts.size());

    // Parallel encode using std::thread for batches > 1
    if (texts.size() > 1) {
        unsigned num_threads = std::min(static_cast<unsigned>(texts.size()), std::thread::hardware_concurrency());
        if (num_threads < 2) num_threads = 1;

        if (num_threads > 1) {
            std::vector<std::thread> threads;
            threads.reserve(num_threads);
            std::atomic<size_t> next_idx{0};

            for (unsigned t = 0; t < num_threads; t++) {
                threads.emplace_back([&]() {
                    while (true) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= texts.size()) break;
                        results[i] = this->encode(texts[i], add_special_tokens);
                    }
                });
            }
            for (auto& th : threads)
                th.join();
            return results;
        }
    }

    // Sequential fallback
    for (size_t i = 0; i < texts.size(); i++) {
        results[i] = encode(texts[i], add_special_tokens);
    }
    return results;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids,
                              bool strip_leading_space) const {
    // Accumulate byte-level-encoded text in segments, decode each segment
    // when we hit a special token (which is stored as plain text, not byte-level).
    std::string result;
    std::string byte_level_buf;

    auto flush_byte_level = [&]() {
        if (!byte_level_buf.empty()) {
            if (impl_->byte_level) {
                result += byte_level_decode(byte_level_buf);
            } else {
                result += byte_level_buf;
            }
            byte_level_buf.clear();
        }
    };

    for (int32_t id : ids) {
        auto uid = static_cast<Rank>(id);

        // Check added tokens first — these are plain text, not byte-level encoded
        auto sit = impl_->added_tokens_decoder.find(uid);
        if (sit != impl_->added_tokens_decoder.end()) {
            flush_byte_level();
            result += sit->second;
            continue;
        }

        // A <0xNN> token stands for one raw byte, not for its own spelling.
        if (impl_->spm) {
            auto bit = impl_->spm_byte_of_token.find(uid);
            if (bit != impl_->spm_byte_of_token.end()) {
                byte_level_buf.push_back(static_cast<char>(bit->second));
                continue;
            }
        }

        // Regular token — byte-level encoded
        auto it = impl_->decoder.find(uid);
        if (it != impl_->decoder.end()) {
            byte_level_buf.append(reinterpret_cast<const char*>(it->second.data()), it->second.size());
        }
    }

    flush_byte_level();

    if (impl_->spm) {
        // Undo the normalizer: the word mark becomes a space again, and the one
        // the Prepend added comes back off.
        const std::string& mark = impl_->spm_replacement;
        std::string undone;
        undone.reserve(result.size());
        for (size_t i = 0; i < result.size();) {
            if (!mark.empty() && result.compare(i, mark.size(), mark) == 0) {
                undone.push_back(' ');
                i += mark.size();
            } else {
                undone.push_back(result[i]);
                ++i;
            }
        }
        if (strip_leading_space && impl_->spm_strip_leading_space && !undone.empty() &&
            undone.front() == ' ') {
            undone.erase(undone.begin());
        }
        result = std::move(undone);
    }
    return result;
}

bool Tokenizer::has_chat_template() const {
    return static_cast<bool>(impl_->chat_tmpl_root);
}

int32_t Tokenizer::encode_single_token(const std::string& token_bytes) const {
    std::vector<uint8_t> key(token_bytes.begin(), token_bytes.end());
    auto it = impl_->encoder.find(key);
    if (it != impl_->encoder.end()) {
        return static_cast<int32_t>(it->second);
    }
    // Check added tokens
    auto sit = impl_->added_tokens_encoder.find(token_bytes);
    if (sit != impl_->added_tokens_encoder.end()) {
        return static_cast<int32_t>(sit->second);
    }
    throw std::runtime_error(fmt::format("Token not found in vocabulary: '{}'", token_bytes));
}

std::string Tokenizer::decode_single_token(int32_t id) const {
    auto uid = static_cast<Rank>(id);

    auto sit = impl_->added_tokens_decoder.find(uid);
    if (sit != impl_->added_tokens_decoder.end()) {
        return sit->second;
    }

    auto it = impl_->decoder.find(uid);
    if (it != impl_->decoder.end()) {
        std::string raw(reinterpret_cast<const char*>(it->second.data()), it->second.size());
        if (impl_->byte_level) {
            return byte_level_decode(raw);
        }
        return raw;
    }
    throw std::runtime_error(fmt::format("Token ID {} not found in vocabulary", id));
}

int32_t Tokenizer::vocab_size() const {
    return impl_->vocab_size_;
}
bool Tokenizer::adds_bos() const {
    return impl_->add_bos && impl_->bos_id >= 0;
}

int32_t Tokenizer::bos_token_id() const {
    return impl_->bos_id;
}
int32_t Tokenizer::eos_token_id() const {
    return impl_->eos_id;
}
int32_t Tokenizer::pad_token_id() const {
    return impl_->pad_id;
}

bool Tokenizer::is_special_token(int32_t id) const {
    return impl_->special_token_ids.count(static_cast<Rank>(id)) > 0;
}

std::string Tokenizer::special_token(const std::string& name) const {
    auto it = impl_->named_special_tokens.find(name);
    if (it != impl_->named_special_tokens.end()) {
        return it->second;
    }
    return "";
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                           bool add_generation_prompt,
                                           std::optional<bool> enable_thinking) const {
    return apply_chat_template(messages,
                               add_generation_prompt,
                               ChatTemplateVariables{.enable_thinking = enable_thinking});
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                           bool add_generation_prompt,
                                           const ChatTemplateVariables& variables) const {
    return impl_->render_prefix(messages, messages.size(), add_generation_prompt, variables);
}

std::string Tokenizer::apply_chat_template_json(const std::string& messages_json,
                                                const std::vector<std::string>& tool_jsons,
                                                bool add_generation_prompt,
                                                const ChatTemplateVariables& variables) const {
    const auto messages = nlohmann::ordered_json::parse(messages_json);
    if (!messages.is_array()) { throw std::invalid_argument("chat messages must be a JSON array"); }
    return impl_->render_chat_template(messages, add_generation_prompt, variables, tool_jsons);
}

std::vector<int32_t> Tokenizer::apply_chat_template_and_encode(const std::vector<ChatMessage>& messages,
                                                               bool add_generation_prompt) const {
    std::string text = apply_chat_template(messages, add_generation_prompt);
    return encode_with_special_tokens(text);
}

// ============================================================================
// Training-aware encoding with loss masking
// ============================================================================

TrainingEncoded Tokenizer::encode_for_training(const std::vector<ChatMessage>& messages, LossStrategy strategy) const {
    nlohmann::ordered_json arr = nlohmann::ordered_json::array();
    for (const auto& m : messages) {
        arr.push_back({{"role", m.role}, {"content", m.content}});
    }
    return encode_for_training_json(arr.dump(), {}, strategy);
}

TrainingEncoded Tokenizer::encode_for_training_json(const std::string& messages_json,
                                                    const std::vector<std::string>& tool_jsons,
                                                    LossStrategy strategy,
                                                    const ChatTemplateVariables& variables) const {
    TokTimer _t(tok_profile().total_ns);
    if (tok_profile_enabled()) tok_profile().calls.fetch_add(1, std::memory_order_relaxed);

    TrainingEncoded result;
    const auto messages = nlohmann::ordered_json::parse(messages_json);
    if (!messages.is_array()) {
        throw std::invalid_argument("encode_for_training: chat messages must be a JSON array");
    }
    const std::size_t n = messages.size();
    if (n == 0) return result;
    if (!impl_->chat_tmpl_root) {
        throw std::runtime_error("No chat template loaded. Required for encode_for_training().");
    }

    auto role_of = [&](std::size_t i) -> std::string {
        const auto& m = messages[i];
        return m.contains("role") && m["role"].is_string() ? m["role"].get<std::string>() : std::string();
    };
    auto first = [&](std::size_t count) {
        nlohmann::ordered_json a = nlohmann::ordered_json::array();
        for (std::size_t k = 0; k < count; ++k)
            a.push_back(messages[k]);
        return a;
    };
    auto render = [&](const nlohmann::ordered_json& msgs, bool add_generation_prompt, const ChatTemplateVariables& v) {
        TokTimer _r(tok_profile().render_ns);
        if (tok_profile_enabled()) tok_profile().renders.fetch_add(1, std::memory_order_relaxed);
        return impl_->render_chat_template(msgs, add_generation_prompt, v, tool_jsons);
    };

    const std::string full = render(messages, false, variables);

    // Where message j's rendering ends inside `full`. A template may render a message
    // differently once a later user turn exists (Qwen3.5 drops the reasoning of every turn
    // before the last query), so when one follows, the prefix is rendered with it appended and
    // the bytes that user message adds are subtracted. The prefix must then agree with `full`.
    std::unordered_map<std::size_t, std::size_t> user_bytes;
    auto end_of = [&](std::size_t j) -> std::size_t {
        std::optional<std::size_t> next_user;
        for (std::size_t u = j + 1; u < n; ++u) {
            if (role_of(u) == "user") {
                next_user = u;
                break;
            }
        }
        std::string prefix;
        std::size_t end = 0;
        if (next_user) {
            const std::size_t u = *next_user;
            auto it = user_bytes.find(u);
            if (it == user_bytes.end()) {
                auto upto = first(u + 1);
                const std::size_t base = render(upto, false, variables).size();
                upto.push_back(messages[u]);
                const std::size_t with = render(upto, false, variables).size();
                if (with < base) {
                    throw std::runtime_error("encode_for_training: appending a user message shortened the rendering");
                }
                it = user_bytes.emplace(u, with - base).first;
            }
            auto head = first(j + 1);
            head.push_back(messages[u]);
            prefix = render(head, false, variables);
            if (prefix.size() < it->second) {
                throw std::runtime_error("encode_for_training: inconsistent user message rendering");
            }
            end = prefix.size() - it->second;
        } else {
            prefix = render(first(j + 1), false, variables);
            end = prefix.size();
            if (end > full.size() || full.compare(0, end, prefix, 0, end) != 0) {
                // A template may render the last message differently from the same message with
                // another after it (Qwen3 opens an empty think block only on the final turn).
                // Put an empty user turn after it and take that turn's own bytes back off.
                const nlohmann::ordered_json filler = {{"role", "user"}, {"content", ""}};
                auto head = first(j + 1);
                head.push_back(filler);
                prefix = render(head, false, variables);
                const std::size_t one = prefix.size();
                head.push_back(filler);
                const std::size_t two = render(head, false, variables).size();
                if (two < one || one < two - one) {
                    throw std::runtime_error("encode_for_training: inconsistent user message rendering");
                }
                end = one - (two - one);
            }
        }
        if (end > full.size() || full.compare(0, end, prefix, 0, end) != 0) {
            throw std::runtime_error("encode_for_training: the chat template renders the conversation up to message " +
                                     std::to_string(j) +
                                     " differently from the whole conversation; its turns "
                                     "cannot be located");
        }
        return end;
    };

    std::vector<std::size_t> assistants;
    for (std::size_t k = 0; k < n; ++k) {
        if (role_of(k) == "assistant") assistants.push_back(k);
    }
    if (assistants.empty()) return result;

    // The generation prompt a turn opens with, in its thinking and non-thinking forms
    // ("<|im_start|>assistant\n<think>\n" / "...<think>\n\n</think>\n\n" on Qwen3.x; the same
    // string twice on a template without a thinking switch), and the header they share.
    std::string gen_think, gen_plain;
    {
        const std::size_t k0 = assistants.front();
        const auto head = first(k0);
        ChatTemplateVariables think = variables, plain = variables;
        think.enable_thinking = true;
        plain.enable_thinking = false;
        gen_think = render(head, true, think);
        gen_plain = render(head, true, plain);
        const std::string base_think = render(head, false, think);
        const std::string base_plain = render(head, false, plain);
        if (gen_think.compare(0, base_think.size(), base_think) != 0 ||
            gen_plain.compare(0, base_plain.size(), base_plain) != 0) {
            throw std::runtime_error("encode_for_training: the generation prompt does not extend the rendering");
        }
        gen_think.erase(0, base_think.size());
        gen_plain.erase(0, base_plain.size());
    }
    // What a turn opens with when it is rendered as history (before a later user turn, where
    // Qwen3.5 drops the think block): found in a probe [user, assistant, user] as the text
    // between the first user turn and the assistant's content. Without it, the part both
    // generation prompts share (on Qwen3.5 that is the whole thinking prompt, which a history
    // turn does not start with).
    std::string gen_header;
    try {
        constexpr std::string_view probe = "SUROGATE_PROBE_4f1c";
        nlohmann::ordered_json convo = nlohmann::ordered_json::array();
        convo.push_back({{"role", "user"}, {"content", "u"}});
        const std::size_t user_end = render(convo, false, variables).size();
        convo.push_back({{"role", "assistant"}, {"content", std::string(probe)}});
        convo.push_back({{"role", "user"}, {"content", "v"}});
        const std::string rendered = render(convo, false, variables);
        const std::size_t at = rendered.find(probe, user_end);
        if (at != std::string::npos) gen_header = rendered.substr(user_end, at - user_end);
    } catch (const std::exception&) {
    }
    if (gen_header.empty()) {
        std::size_t header = 0;
        while (header < gen_think.size() && header < gen_plain.size() && gen_think[header] == gen_plain[header]) {
            ++header;
        }
        gen_header = gen_think.substr(0, header);
    }

    // Trainable byte spans of `full`.
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    std::unordered_map<std::size_t, std::size_t> ends;
    auto end_cached = [&](std::size_t j) {
        auto it = ends.find(j);
        if (it == ends.end()) it = ends.emplace(j, end_of(j)).first;
        return it->second;
    };
    for (std::size_t a = 0; a < assistants.size(); ++a) {
        const std::size_t k = assistants[a];
        const std::size_t turn_start = k == 0 ? 0 : end_cached(k - 1);
        const std::size_t turn_end = end_cached(k);
        if (turn_end < turn_start) {
            throw std::runtime_error("encode_for_training: turn boundaries out of order");
        }
        const std::string_view turn(full.data() + turn_start, turn_end - turn_start);
        std::size_t body = 0;
        if (!gen_plain.empty() && turn.starts_with(gen_plain)) {
            body = gen_plain.size();  // a closed empty think block is the prompt, not the answer
        } else if (turn.starts_with(gen_think)) {
            body = gen_think.size();
        } else if (turn.starts_with(gen_header)) {
            body = gen_header.size();
        } else {
            throw std::runtime_error("encode_for_training: assistant turn " + std::to_string(k) +
                                     " does not start with the generation prompt");
        }
        const std::size_t body_start = turn_start + body;
        const bool last = a + 1 == assistants.size();
        switch (strategy) {
            case LossStrategy::ALL: break;
            case LossStrategy::DEFAULT: spans.emplace_back(body_start, turn_end); break;
            case LossStrategy::LAST_ROUND:
                if (last) spans.emplace_back(body_start, turn_end);
                break;
            case LossStrategy::THINKING_ONLY:
            case LossStrategy::FINAL_ONLY: {
                constexpr std::string_view close_tag = "</think>";
                const std::size_t close = full.find(close_tag, body_start);
                if (close == std::string::npos || close + close_tag.size() > turn_end) break;
                const std::size_t close_end = close + close_tag.size();
                if (strategy == LossStrategy::THINKING_ONLY) {
                    spans.emplace_back(body_start, close_end);
                } else {
                    spans.emplace_back(close_end, turn_end);
                }
                break;
            }
        }
    }
    if (strategy == LossStrategy::ALL) spans.emplace_back(0, full.size());

    std::vector<char> trainable(full.size(), 0);
    for (const auto& [a, b] : spans) {
        std::fill(trainable.begin() + static_cast<std::ptrdiff_t>(a),
                  trainable.begin() + static_cast<std::ptrdiff_t>(b),
                  1);
    }

    // One tokenization of the whole text (the template's token ids, not a concatenation of
    // per-segment encodings), labelled by where each token starts. A tokenizer whose token
    // bytes do not reassemble the text (SentencePiece normalisation) falls back to encoding
    // the spans separately.
    result.input_ids = impl_->encode_impl(full, /*use_special=*/true);
    std::string reassembled;
    reassembled.reserve(full.size());
    std::vector<std::size_t> token_start(result.input_ids.size());
    for (std::size_t i = 0; i < result.input_ids.size(); ++i) {
        token_start[i] = reassembled.size();
        reassembled += decode_single_token(result.input_ids[i]);
    }
    if (reassembled == full) {
        result.labels.resize(result.input_ids.size());
        for (std::size_t i = 0; i < result.input_ids.size(); ++i) {
            result.labels[i] = trainable[token_start[i]] ? result.input_ids[i] : -100;
        }
    } else {
        result.input_ids.clear();
        std::size_t pos = 0;
        while (pos < full.size()) {
            std::size_t stop = pos + 1;
            while (stop < full.size() && trainable[stop] == trainable[pos])
                ++stop;
            const auto tokens = impl_->encode_impl(full.substr(pos, stop - pos), /*use_special=*/true);
            result.input_ids.insert(result.input_ids.end(), tokens.begin(), tokens.end());
            if (trainable[pos]) {
                result.labels.insert(result.labels.end(), tokens.begin(), tokens.end());
            } else {
                result.labels.insert(result.labels.end(), tokens.size(), -100);
            }
            pos = stop;
        }
    }

    // Never compute loss on the first token.
    if (!result.labels.empty()) {
        result.labels[0] = -100;
    }

    if (tok_profile_enabled()) {
        tok_profile().tokens.fetch_add(result.input_ids.size(), std::memory_order_relaxed);
    }
    return result;
}

// Thread-safe wrapper that catches exceptions per-example.
static void report_first_encoding_failure(const char* what) {
    static std::once_flag once;
    std::call_once(once, [&] {
        std::fprintf(stderr, "[surogate] encode_for_training: dropping a conversation: %s\n", what);
    });
}

static TrainingEncoded
encode_for_training_safe(const Tokenizer& tok, const std::vector<ChatMessage>& messages, LossStrategy strategy) {
    try {
        return tok.encode_for_training(messages, strategy);
    } catch (const std::exception& e) {
        report_first_encoding_failure(e.what());
        return TrainingEncoded{};  // empty = skipped
    } catch (...) {
        return TrainingEncoded{};  // empty = skipped
    }
}

static TrainingEncoded encode_for_training_json_safe(const Tokenizer& tok,
                                                     const Tokenizer::TrainingConversation& conversation,
                                                     LossStrategy strategy,
                                                     const ChatTemplateVariables& variables) {
    try {
        return tok.encode_for_training_json(conversation.messages_json, conversation.tool_jsons, strategy, variables);
    } catch (const std::exception& e) {
        report_first_encoding_failure(e.what());
        return TrainingEncoded{};
    } catch (...) {
        return TrainingEncoded{};
    }
}

std::vector<TrainingEncoded> Tokenizer::encode_for_training_batch(const std::vector<std::vector<ChatMessage>>& batch,
                                                                  LossStrategy strategy) const {
    std::vector<TrainingEncoded> results(batch.size());

    if (batch.size() > 1) {
        unsigned num_threads = std::min(static_cast<unsigned>(batch.size()), std::thread::hardware_concurrency());
        if (num_threads < 2) num_threads = 1;

        if (num_threads > 1) {
            std::vector<std::thread> threads;
            threads.reserve(num_threads);
            std::atomic<size_t> next_idx{0};

            for (unsigned t = 0; t < num_threads; t++) {
                threads.emplace_back([&]() {
                    while (true) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= batch.size()) break;
                        results[i] = encode_for_training_safe(*this, batch[i], strategy);
                    }
                });
            }
            for (auto& th : threads)
                th.join();
            return results;
        }
    }

    for (size_t i = 0; i < batch.size(); i++) {
        results[i] = encode_for_training_safe(*this, batch[i], strategy);
    }
    return results;
}

std::vector<TrainingEncoded> Tokenizer::encode_for_training_json_batch(const std::vector<TrainingConversation>& batch,
                                                                       LossStrategy strategy,
                                                                       const ChatTemplateVariables& variables) const {
    std::vector<TrainingEncoded> results(batch.size());
    const unsigned num_threads =
        std::max(1u, std::min(static_cast<unsigned>(batch.size()), std::thread::hardware_concurrency()));
    if (num_threads > 1) {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        std::atomic<size_t> next_idx{0};
        for (unsigned t = 0; t < num_threads; t++) {
            threads.emplace_back([&]() {
                while (true) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= batch.size()) break;
                    results[i] = encode_for_training_json_safe(*this, batch[i], strategy, variables);
                }
            });
        }
        for (auto& th : threads)
            th.join();
        return results;
    }
    for (size_t i = 0; i < batch.size(); i++) {
        results[i] = encode_for_training_json_safe(*this, batch[i], strategy, variables);
    }
    return results;
}

}  // namespace tokenizer
