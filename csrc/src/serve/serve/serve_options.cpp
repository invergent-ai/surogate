#include "serve/serve_options.h"

#include "serve/api_key_file.h"
#include "product/speculative_options.h"
#include "serve/decisions_schema.h"
#include "serve/thinking_retention.h"
#include "serve/thinking_guard_close.h"
#include "serve/system_prompt_append.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <optional>
#include <sstream>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <string_view>

namespace sinfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

/// --rope-scaling: Hugging Face's rope_scaling / rope_parameters object, as vLLM takes it, e.g.
/// {"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144}. Only YaRN is
/// served. The checkpoint's own rope keys may ride along (a pasted rope_parameters) and are
/// ignored; anything else is refused, so a misspelt key cannot silently mean the default.
EngineOptions::RopeScaling parse_rope_scaling(const std::string& text) {
    const auto json = nlohmann::json::parse(text, nullptr, false);
    if (!json.is_object()) { throw std::invalid_argument("--rope-scaling must be a JSON object"); }
    const std::string type = json.value("rope_type", json.value("type", std::string()));
    if (type != "yarn") {
        throw std::invalid_argument("--rope-scaling: only rope_type \"yarn\" is supported, got \"" + type + "\"");
    }
    const auto number = [&](const char* key, double fallback) {
        if (!json.contains(key)) { return fallback; }
        if (!json.at(key).is_number()) {
            throw std::invalid_argument(std::string("--rope-scaling: ") + key + " must be a number");
        }
        return json.at(key).get<double>();
    };
    EngineOptions::RopeScaling out;
    if (!json.contains("factor")) { throw std::invalid_argument("--rope-scaling: factor is required"); }
    out.factor = static_cast<float>(number("factor", 0.0));
    const double original = number("original_max_position_embeddings", 0.0);
    out.beta_fast        = static_cast<float>(number("beta_fast", 32.0));
    out.beta_slow        = static_cast<float>(number("beta_slow", 1.0));
    out.attention_factor = static_cast<float>(number("attention_factor", 0.0));
    if (!std::isfinite(out.factor) || out.factor <= 1.0F || original < 0.0 ||
        original > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        original != std::floor(original) || !(out.beta_fast > 0.0F) || !(out.beta_slow > 0.0F) ||
        out.attention_factor < 0.0F) {
        throw std::invalid_argument("--rope-scaling: factor must exceed 1; original_max_position_embeddings, "
                                    "beta_fast, beta_slow and attention_factor must be positive");
    }
    out.original_context = static_cast<std::uint32_t>(original);
    if (json.contains("truncate") && json.at("truncate") != true) {
        throw std::invalid_argument("--rope-scaling: only truncated correction dims (truncate=true) are served");
    }
    for (const auto& item : json.items()) {
        static constexpr std::string_view kKnown[] = {
            "rope_type", "type", "factor", "original_max_position_embeddings", "beta_fast",
            "beta_slow", "attention_factor", "truncate", "rope_theta", "partial_rotary_factor",
            "mrope_section", "mrope_interleaved"};
        if (std::find(std::begin(kKnown), std::end(kKnown), item.key()) == std::end(kKnown)) {
            throw std::invalid_argument("--rope-scaling: unsupported key \"" + item.key() + "\"");
        }
    }
    return out;
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

/// --decision-temperature: a finite number greater than zero, written in full. Out-of-range
/// text is refused rather than read as infinity, zero or a subnormal: `1e999` and `1e-400` set
/// ERANGE, and an exactly representable subnormal such as `0x1p-1074`, which does not, fails
/// `isnormal`.
double parse_decision_temperature(const char* text) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || errno == ERANGE || !std::isnormal(value) ||
        !valid_decision_temperature(value)) {
        throw std::invalid_argument(std::string("invalid decision-temperature: ") + text +
                                    " (a finite number greater than zero; 1 leaves decisions unchanged)");
    }
    return value;
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text < '0' || *text > '9') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_model_count(const std::string& text, const char* key, bool allow_zero = false) {
    const auto value = parse_u64(text.c_str(), key);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string("--model: invalid ") + key);
    }
    return static_cast<std::uint32_t>(value);
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    // "auto", also the default when the flag is absent, lets the target choose once
    // its geometry is known: bf16 for a pure-attention stack, e4m3 where
    // linear-attention layers carry it (KvCacheStorage::Auto has the measurements).
    // vLLM reads auto as the model's own dtype; ask for bf16 or fp8 by name to pin it.
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "auto") { return KvCacheStorage::Auto; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    // vLLM spells the e4m3 cache both ways and treats them as one setting.
    if (value == "fp8" || value == "fp8_e4m3") { return KvCacheStorage::Fp8E4M3; }
    // The model's own FP4 K/V packed; only for a checkpoint trained with the K/V FP4 round trip.
    if (value == "fp4") { return KvCacheStorage::Fp4E2M1; }
    // e5m2 trades mantissa for range that KV tensors do not use; the engine
    // stores e4m3 only, so name the difference rather than parse-failing.
    if (value == "fp8_e5m2") {
        throw std::invalid_argument("kv-cache-dtype fp8_e5m2 is not supported; this engine stores "
                                    "e4m3 (use fp8 or fp8_e4m3)");
    }
    throw std::invalid_argument("invalid kv-cache-dtype: " + value +
                                " (expected auto|bf16|fp8|fp8_e4m3|fp4|int8)");
}

std::vector<std::uint32_t> parse_kv_skip_layers(const char* text) {
    std::vector<std::uint32_t> layers;
    const std::string value(text);
    std::size_t begin = 0;
    while (begin <= value.size()) {
        const std::size_t comma = value.find(',', begin);
        const std::string item =
            value.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin);
        if (item.empty()) { throw std::invalid_argument("empty KV skip-layer index"); }
        {
            layers.push_back(static_cast<std::uint32_t>(
                parse_nonnegative_int(item.c_str(), "kv-cache-dtype-skip-layers")));
        }
        if (comma == std::string::npos) { break; }
        begin = comma + 1;
    }
    if (layers.empty()) {
        throw std::invalid_argument("--kv-cache-dtype-skip-layers needs at least one layer index");
    }
    std::sort(layers.begin(), layers.end());
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    return layers;
}

/// --thinking-retention-ttl: whole seconds, or a whole number of minutes, hours or days (`90s`, `30m`, `6h`, `2d`).
std::uint64_t parse_duration_seconds(const char* text, const char* label) {
    std::string value(text);
    std::uint64_t unit = 1;
    if (!value.empty()) {
        switch (value.back()) {
        case 's': unit = 1; value.pop_back(); break;
        case 'm': unit = 60; value.pop_back(); break;
        case 'h': unit = 3600; value.pop_back(); break;
        case 'd': unit = 86400; value.pop_back(); break;
        default: break;
        }
    }
    const std::uint64_t count = parse_u64(value.c_str(), label);
    if (count == 0 || count > std::numeric_limits<std::uint64_t>::max() / unit / 1000) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text +
                                    " (a positive number of seconds, or with an s, m, h or d suffix)");
    }
    return count * unit;
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.sinfer> [--host H] [--port N] [--api-key KEY|--api-key-file PATH] "
           "[--served-model-name ID] [--max-model-len N|auto] [--rope-scaling JSON] [--kv-capacity N|auto] [--gpu-layers "
           "N|all] [--host-moe-layers N|auto|all] [--expert-slots N] [--host-expert-bank "
           "auto|w8|q4] [--cpu-moe-share F|auto] [--cpu-moe-prefill-share F] [--cpu-moe-min-tokens "
           "N] "
           "[--max-num-seqs N] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--kv-admission reserve|ondemand] [--kv-admission-headroom N] "
           "[--kv-admission-watermark F] "
           "[--adapter-update-timeout-ms N] [--lora-swap in-place|drain] [--moe-route auto|hybrid|w4a16|marlin] "
           "[--max-num-batched-tokens N] [--log-stats-interval-ms N] [--device N] [--devices "
           "A,B,...] [--data-parallel] "
           "[--reasoning-parser NAME] [--tool-call-parser NAME] [--enable-auto-tool-choice] "
           "[--chat-template FILE] [--enable-prefix-caching|--no-enable-prefix-caching] "
           "[--max-request-mib N] [--media-cache-mib N] [--media-live-mib N] "
           "[--media-preprocess-threads N] "
           "[--request-log-jsonl FILE] "
           "[--rate-limit-rps R --rate-limit-burst N] [--max-inflight-requests N] "
           "[--max-thinking-requests N] [--max-image-requests N] "
           "[--kv-cache-dtype auto|bf16|fp8|fp8_e4m3|fp4|int8] [--kv-cache-dtype-skip-layers L,...] "
           "[--spec mtp|dflash --draft-tokens N] [--spec-max-lanes N|all] [--spec-adaptive] "
           "[--default-max-tokens N] [--overlong-max-tokens reject|cap] "
           "[--vision] [--vision-fp8] [--gemma-image-tokens 280|560|1120] [--offload-vision] [--offload-embeddings] [--offload-output-head] "
           "[--enforce-eager] [--no-prefix-reuse] [--batch-invariant] "
           "[--enable-sleep-mode] [--elastic-kv|--no-elastic-kv] [--elastic-kv-overcommit] "
           "[--gpu-memory-limit-mib N] [--prefix-cache-host-gb N] "
           "[--model name=path[,key=value...]] [--model-priority high|normal|low] "
           "[--enable-lora] [--lora-modules name=path,...] [--max-loras N] [--max-lora-rank N] [--max-expert-lora-rank N] "
           "[--capture-routing] "
           "[--lm-head-draft|--full-head-draft] [--thinking|--no-thinking] "
           "[--reasoning-effort minimal|low|medium|high|xhigh|max] [--preserve-thinking] "
           "[--thinking-retention off|loop|all] [--thinking-retention-mb N] [--thinking-retention-ttl T] "
           "[--thinking-loop-guard] [--thinking-answer-reserve N] [--thinking-guard-transition TEXT] "
           "[--system-prompt-append PATH] [--cors] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy] [--decision-temperature T] "
           "[--decision-attempts N] [--decision-adapter name=path] [--reply-temperature F] [--reply-top-p F] "
           "[--reply-top-k N] [--reply-min-p F]\n"
           "       --reply-temperature/--reply-top-p/--reply-top-k/--reply-min-p: defaults for the request fields\n"
           "         reply_temperature/... (reply-phase sampler): the answer after the model's thought closes is drawn\n"
           "         with them, the thought with the ordinary values. Not given (and not in the request): off.\n"
           "       serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints\n"
           "       --default-max-tokens N: without a max_tokens a request gets N, capped to the rest of the context;\n"
           "         not given, it gets the rest of the context (vLLM with no generation-config max_new_tokens).\n"
           "         /v1/completions without max_tokens gets 16, as in vLLM (--overlong-max-tokens reject)\n"
           "       --overlong-max-tokens reject (default) refuses prompt + max_tokens > context with HTTP 400\n"
           "         as vLLM does; cap caps max_tokens to the rest of the context instead\n"
           "       --max-request-mib defaults to 384 and is enforced before JSON parsing\n"
           "       --media-cache-mib defaults to 1024; 0 disables retained media reuse\n"
           "       --media-live-mib defaults to 2048 and bounds all live BF16 patch payloads\n"
           "       --media-preprocess-threads defaults to 0 (auto, at most 16 workers)\n"
           "       --request-log-jsonl appends full-precision server/request records\n"
           "       --trusted-prefix-scope requires a gateway-assigned prefix namespace on generation requests\n"
           "       --api-key-file reads the key from a file, keeping it off the command line\n"
           "       --openrouter-models-file PATH enables /openrouter/v1/models with an operator-supplied catalog\n"
           "       --served-model-name overrides the supplied model argument reported by the "
           "server\n"
           "       --log-stats-interval-ms defaults to 5000; 0 disables periodic throughput logs\n"
           "       --vision enables image/video input for a supported model\n"
           "       --vision-fp8 runs the vision tower's block projections in MXFP8 on a Blackwell\n"
           "         device (block-scaled FP8 at twice the BF16 rate; outputs change by FP8\n"
           "         rounding). The weights are quantized once at startup, beside the BF16 ones;\n"
           "         on a 12.x device an image of 3072+ patches also takes FP8 attention\n"
           "       --rope-scaling takes Hugging Face's rope_scaling object, e.g.\n"
           "         '{\"rope_type\":\"yarn\",\"factor\":4,\"original_max_position_embeddings\":262144}':\n"
           "         YaRN over the Qwen3.5/3.6 MoE rotation, extending the context to\n"
           "         original * factor\n"
           "       --kv-capacity auto leaves " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB of sizing headroom\n"
           "       --kv-admission ondemand (default) admits a request when its prompt and\n"
           "         --kv-admission-headroom tokens (256) fit, leaving --kv-admission-watermark of\n"
           "         the pool (0.01) free while others run, grows sequences a round at a time and,\n"
           "         when the pool runs short, preempts the running request that arrived last and\n"
           "         recomputes it later; reserve commits prompt + max_tokens at admission.\n"
           "         A DSpark engine (Inkling, --spec dflash) reserves unless ondemand is given explicitly.\n"
           "       --kv-cache-dtype defaults to auto: BF16 for attention-only models and on "
           "Hopper, FP8 for hybrids elsewhere.\n"
           "         fp8 and fp8_e4m3 select the same format. Skip-layer indices keep BF16.\n"
           "       --no-prefix-reuse disables compatible-prefix caching (enabled by default)\n"
           "       --batch-invariant makes each request's logits, log-probabilities and greedy\n"
           "         tokens independent of what else is batched with it (BF16 text models), at a\n"
           "         throughput cost. Implies --enforce-eager and --no-prefix-reuse; refuses --spec.\n"
           "       --no-elastic-kv reserves the full cache; --elastic-kv grows it with demand.\n"
           "       --prefix-cache-host-gb N keeps up to N GiB per GPU of conversations the KV cache\n"
           "                    has to give back in page-locked host RAM (allocated at startup), and\n"
           "                    resumes them with a host-to-device copy instead of a prefill; 0 keeps\n"
           "                    none. Unset: a 512 MiB archive of conversations another request displaced.\n"
           "       --gpu-memory-limit-mib N caps everything this server holds on each of its GPUs\n"
           "                    (weights, cache, workspaces, CUDA context); auto sizing fits in it\n"
           "       --elastic-kv-overcommit guarantees each model only its\n"
           "                    --kv-capacity (one full-context request when auto) and admits "
           "every\n"
           "                    page past that against the device's free memory, shared across "
           "models\n"
           "       --enable-sleep-mode adds POST /sleep and /wake_up: sleeping releases VRAM\n"
           "                           (weights and cache parked in host RAM), waking restores in "
           "~a second;\n"
           "                           not available on a GPU that shares system memory (DGX Spark)\n"
           "       --thinking and --no-thinking set the default thinking mode where the template\n"
           "         has a switch; without either, the template's own default holds (Qwen thinks,\n"
           "         Gemma 4 answers directly). Requests override it.\n"
           "       --reasoning-effort E sets the effort of a thinking request that names none (reasoning_effort\n"
           "         or chat_template_kwargs.reasoning_effort), where the template has efforts; without it, the\n"
           "         template's own default holds (Qwen4: high). Requests override it; one that turns thinking off\n"
           "         gets none. The loaded template must accept E. Not with --no-thinking.\n"
           "       --preserve-thinking retains closed-turn assistant reasoning in later prompts\n"
           "       --thinking-retention loop|all keeps the reasoning of each chat completion in RAM and puts it\n"
           "         back into a later request of the conversation whose assistant turn comes without it (agent\n"
           "         harnesses that resend only content and tool calls): loop for the turns after the last user\n"
           "         message, all for every turn. Off by default. Per tenant (API key) and model; an LRU of\n"
           "         --thinking-retention-mb (default 512) MiB whose entries expire --thinking-retention-ttl\n"
           "         (default 6h; seconds or an s/m/h/d suffix) after their last use. Restored reasoning never\n"
           "         pushes a prompt past the context less the request's max_tokens.\n"
           "       --thinking-loop-guard closes a thought that goes round in circles (90% of its last 2,048\n"
           "         tokens repeat 32-token runs it has written twice before), and --thinking-answer-reserve N one\n"
           "         that reaches the request's output budget less min(N, budget/4) tokens; the request then\n"
           "         answers in what is left of its budget, so a runaway thought does not end in an empty answer.\n"
           "         The thought ends with Qwen3's thinking-budget sentence, or with --thinking-guard-transition TEXT\n"
           "         (UTF-8, not blank, at most 1,000 bytes, no special-token spellings; every model of the server) instead,\n"
           "         then the close marker; its tokens come out of the room left for the answer.\n"
           "         Off by default. Not applied to requests for logprobs, token ids or routed experts, to the\n"
           "         tool grammar (tool_choice required or named, strict tools) or to parallel decoding.\n"
           "       --system-prompt-append PATH adds the file's text (a regular UTF-8 file of at most 64 KiB, no\n"
           "         byte order mark; leading and trailing ASCII whitespace removed; not blank) to every chat\n"
           "         request's system prompt, on every chat route and model:\n"
           "         appended after a blank line to the first system or developer message, or as a system message\n"
           "         of its own when there is none. Prompts sent as token ids or raw text are not changed. Off by\n"
           "         default.\n"
           "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --reasoning-parser selects how a reasoning span is recognised (default qwen3);\n"
           "         --tool-call-parser how a tool call is (default hermes; qwen3_coder -- vLLM's\n"
           "         own reading -- for a Qwen3.5 / Qwen3.6 checkpoint, gemma4 for a Gemma 4 vocabulary).\n"
           "         Both accept the vLLM names, and an unknown one is refused with the supported list.\n"
           "       --enable-auto-tool-choice permits tool_choice 'auto'; it needs a tool-call "
           "parser.\n"
           "       --chat-template replaces the artifact's Jinja template with one read from "
           "FILE.\n"
           "       --enable-prefix-caching is this engine's default; the flag is accepted for\n"
           "         command-line compatibility, and --no-enable-prefix-caching turns it off.\n"
           "       --devices A,B,... splits the model into one pipeline stage per GPU; with\n"
           "         --data-parallel each GPU runs a whole replica instead, all under one model id,\n"
           "         and requests are spread across them (a conversation stays on the replica that\n"
           "         holds its prefix). For a model that fits one GPU, --data-parallel is the\n"
           "         throughput layout; X-data-parallel-rank: N sends a request to replica N.\n"
           "       --gpu-layers N (aliases -ngl, --n-gpu-layers) keeps the first N decoder layers\n"
           "         on the GPU; 0 offloads them all, all keeps them resident.\n"
           "       --model adds a prepared model with optional device=N or devices=A:B:C,\n"
           "         kv-tokens, max-num-seqs, max-model-len, spec, draft-tokens, spec-max-lanes, "
           "spec-adaptive,\n"
           "         priority and lora overrides.\n"
           "       --enable-lora enables adapters; --lora-modules loads named adapters at "
           "startup.\n"
           "         --max-loras defaults to 1 and --max-lora-rank to 32 per model.\n"
           "         --max-expert-lora-rank N sizes the routed-expert banks apart from --max-lora-rank\n"
           "         (Inkling-2-Mini; 0 = --max-lora-rank).\n"
           "       --lora-swap in-place makes POST /v1/load_lora_adapter of a loaded name swap the\n"
           "         bytes at a round boundary: running requests continue on the new adapter and\n"
           "         none are held (the body's \"in_place\" overrides; drain is the default). Each\n"
           "         choice reports [[first token, version], ...] as lora_versions (\"version\" in\n"
           "         the load body sets it; default +1).\n"
           "       --capture-routing records every token's MoE expert ids for RL routing replay; a "
           "request asks\n"
           "         for them with \"return_routed_experts\": true. Works with --spec mtp (the\n"
           "         main model's routing for every accepted token); refuses DFlash.\n"
           "       --moe-route w4a16 runs routed NVFP4 experts on BF16-activation kernels at every\n"
           "         round width, so decode, verify and prefill log-probs agree (RL rollouts); auto\n"
           "         (default) takes the faster FP4-activation runner for rounds of 2+ columns;\n"
           "         hybrid takes it only for rounds of 47+ columns (prefill chunks) and runs\n"
           "         decode, verify and multi-request rounds of 1-46 columns on BF16 activations;\n"
           "         marlin rewrites the experts into Marlin tiles at load and serves every width\n"
           "         with BF16 activations on grouped tensor-core GEMMs.\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
           "       --decision-temperature T calibrates the decisions endpoint: every answer is read\n"
           "         from softmax(option logits / T). Default 1 (the model's own distribution);\n"
           "         T > 1 softens overconfident answers. Fit T on a held-out calibration split.\n"
           "       --decision-attempts N runs a decisions request up to N times (default 3, 1..16)\n"
           "         while its option logits come out non-finite; each attempt recomputes it from\n"
           "         scratch and logs a warning. 1 returns the error on the first failure.\n"
           "       --decision-adapter name=path (repeatable) serves a decision adapter (Inkling-2 System 1.5)\n"
           "         over the base model: a decisions request whose model is that name goes to it.\n";
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    bool default_max_tokens_explicit = false;
    std::optional<std::string> api_key;      // --api-key; the last one given wins
    std::optional<std::string> api_key_file; // --api-key-file; read once parsing is done
    bool kv_capacity_explicit        = false;
    bool max_context_explicit        = false;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--trusted-prefix-scope") {
            options.trusted_prefix_scope = true;
        } else if (arg == "--api-key") {
            api_key = require_value("--api-key");
        } else if (arg == "--api-key-file") {
            api_key_file = require_value("--api-key-file");
        } else if (arg == "--openrouter-models-file") {
            options.openrouter_models_file = require_value("--openrouter-models-file");
            if (options.openrouter_models_file.empty()) {
                throw std::invalid_argument("--openrouter-models-file must not be empty");
            }
        } else if (arg == "--served-model-name") {
            options.model_id_override = require_value("--served-model-name");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--served-model-name must not be empty");
            }
        } else if (arg == "--max-model-len") {
            const std::string text = require_value("--max-model-len");
            // `auto` (and the absence of the flag) means: fit the largest context the device's
            // free memory allows, up to what the weights were trained for.
            options.max_context =
                text == "auto" ? 0U
                               : static_cast<std::uint32_t>(
                                     parse_nonnegative_int(text.c_str(), "max-model-len"));
            max_context_explicit = true;
        } else if (arg == "--rope-scaling") {
            options.rope_scaling = parse_rope_scaling(require_value("--rope-scaling"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--host-expert-bank") {
            const std::string text = require_value("--host-expert-bank");
            if (text == "q4") {
                options.host_expert_bank = EngineOptions::HostExpertBank::Q4;
            } else if (text == "w8") {
                options.host_expert_bank = EngineOptions::HostExpertBank::W8;
            } else if (text == "auto") {
                options.host_expert_bank = EngineOptions::HostExpertBank::Auto;
            } else {
                throw std::invalid_argument("--host-expert-bank must be w8, q4 or auto");
            }
        } else if (arg == "--gpu-layers" || arg == "-ngl" || arg == "--n-gpu-layers") {
            const std::string spec = require_value(arg.c_str());
            options.gpu_layers =
                spec == "all" ? 0U
                              : static_cast<std::uint32_t>(
                                    parse_nonnegative_int(spec.c_str(), "gpu-layers"));
            if (spec != "all" && options.gpu_layers == 0) {
                options.gpu_layers = EngineOptions::kGpuLayersNone;
            }
        } else if (arg == "--host-moe-layers") {
            // `all` is the whole stack: a model far larger than the cards then loads with only
            // its routers, norms, attention and shared experts resident.
            const std::string spec = require_value("--host-moe-layers");
            options.host_moe_layers =
                spec == "all"  ? std::numeric_limits<std::uint32_t>::max()
                : spec == "auto" ? EngineOptions::kHostMoeLayersAuto
                                 : static_cast<std::uint32_t>(
                                       parse_nonnegative_int(spec.c_str(), "host-moe-layers"));
        } else if (arg == "--expert-slots") {
            options.expert_slots =
                static_cast<std::uint32_t>(parse_nonnegative_int(require_value("--expert-slots"), "expert-slots"));
        } else if (arg == "--cpu-moe-min-tokens") {
            options.cpu_moe_min_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--cpu-moe-min-tokens"), "cpu-moe-min-tokens"));
        } else if (arg == "--cpu-moe-share") {
            const char* text = require_value("--cpu-moe-share");
            if (std::string(text) == "auto") {
                options.cpu_moe_share = -1.0F; // measured at startup (bandwidth-matched)
            } else {
                options.cpu_moe_share = parse_float_in(text, "cpu-moe-share", 0.0F, 1.0F);
            }
        } else if (arg == "--cpu-moe-prefill-share") {
            options.cpu_moe_prefill_share = parse_float_in(
                require_value("--cpu-moe-prefill-share"), "cpu-moe-prefill-share", 0.0F, 1.0F);
        } else if (arg == "--max-num-seqs") {
            // vLLM's name for the same quantity: sequences run per iteration,
            // which here is the lane count. The engine speaks vLLM's option
            // vocabulary so a command line transfers directly and a benchmark
            // comparison is like-for-like without translation.
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-num-seqs"), "max-num-seqs"));
        } else if (arg == "--kv-admission") {
            const std::string mode = require_value("--kv-admission");
            if (mode == "reserve") {
                options.kv_admission.mode = KvAdmission::Reserve;
                options.kv_admission.explicit_on_demand = false;
            } else if (mode == "ondemand" || mode == "on-demand") {
                options.kv_admission.mode = KvAdmission::OnDemand;
                options.kv_admission.explicit_on_demand = true;
            } else {
                throw std::invalid_argument("--kv-admission must be reserve or ondemand");
            }
        } else if (arg == "--kv-admission-headroom") {
            options.kv_admission.headroom_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--kv-admission-headroom"), "kv-admission-headroom"));
        } else if (arg == "--kv-admission-watermark") {
            options.kv_admission.watermark = parse_float_in(
                require_value("--kv-admission-watermark"), "kv-admission-watermark", 0.0F, 0.5F);
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--rate-limit-rps") {
            options.rate_limit_rps = parse_float_in(require_value("--rate-limit-rps"),
                                                    "rate-limit-rps", 0.001F, 1000000.0F);
        } else if (arg == "--rate-limit-burst") {
            options.rate_limit_burst = parse_model_count(require_value("--rate-limit-burst"), "rate-limit-burst");
        } else if (arg == "--max-inflight-requests") {
            options.max_inflight_requests = parse_model_count(require_value("--max-inflight-requests"), "max-inflight-requests");
        } else if (arg == "--max-thinking-requests") {
            options.max_thinking_requests = parse_model_count(require_value("--max-thinking-requests"), "max-thinking-requests");
        } else if (arg == "--max-image-requests") {
            options.max_image_requests = parse_model_count(require_value("--max-image-requests"), "max-image-requests");
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--lora-swap") {
            const std::string mode = require_value("--lora-swap");
            if (mode == "in-place") {
                options.lora_swap_in_place = true;
            } else if (mode == "drain") {
                options.lora_swap_in_place = false;
            } else {
                throw std::invalid_argument("--lora-swap must be in-place or drain");
            }
        } else if (arg == "--adapter-update-timeout-ms") {
            options.adapter_update_timeout_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--adapter-update-timeout-ms"), "adapter-update-timeout-ms"));
        } else if (arg == "--max-num-batched-tokens") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-num-batched-tokens"), "max-num-batched-tokens"));
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--device") {
            options.device = parse_nonnegative_int(require_value("--device"), "device");
        } else if (arg == "--devices") {
            options.devices.clear();
            std::string list = require_value("--devices");
            std::size_t start = 0;
            while (start <= list.size()) {
                const std::size_t comma = list.find(',', start);
                const std::string item  = list.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (item.empty()) { throw std::invalid_argument("--devices contains an empty index"); }
                { options.devices.push_back(parse_nonnegative_int(item.c_str(), "devices")); }
                if (comma == std::string::npos) { break; }
                start = comma + 1;
            }
            if (!options.devices.empty()) { options.device = options.devices.front(); }
            if (options.devices.empty()) { throw std::invalid_argument("--devices needs at least one device"); }
            options.device = options.devices.front();
        } else if (arg == "--kv-cache-dtype") {
            options.kv_cache = parse_kv_dtype(require_value("--kv-cache-dtype"));
        } else if (arg == "--kv-cache-dtype-skip-layers") {
            options.kv_cache_skip_layers =
                parse_kv_skip_layers(require_value("--kv-cache-dtype-skip-layers"));
        } else if (arg == "--spec") {
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--spec-adaptive") {
            options.speculative.adaptive = true;
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--spec-max-lanes") {
            // The widest round that still verifies drafts; wider rounds run the head's narrow
            // round. "all" verifies at any width; unset takes the engine's default.
            const std::string spec = require_value("--spec-max-lanes");
            options.speculative.max_lanes =
                spec == "all" ? kSpeculateAtAnyWidth
                              : static_cast<std::uint32_t>(
                                    parse_nonnegative_int(spec.c_str(), "spec-max-lanes"));
        } else if (arg == "--overlong-max-tokens") {
            const std::string policy = require_value("--overlong-max-tokens");
            if (policy == "reject") {
                options.overlong_max_tokens = OverlongMaxTokens::Reject;
            } else if (policy == "cap") {
                options.overlong_max_tokens = OverlongMaxTokens::Cap;
            } else {
                throw std::invalid_argument("--overlong-max-tokens must be reject or cap");
            }
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--offload-vision") {
            options.offload_vision = true;
        } else if (arg == "--vision-fp8") {
            options.vision_fp8 = true;
        } else if (arg == "--offload-embeddings") {
            options.offload_embeddings = true;
        } else if (arg == "--offload-output-head") {
            options.offload_output_head = true;
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--gemma-image-tokens") {
            const int tokens = parse_nonnegative_int(require_value("--gemma-image-tokens"), "gemma-image-tokens");
            if (tokens != 280 && tokens != 560 && tokens != 1120) {
                throw std::invalid_argument("--gemma-image-tokens must be 280, 560 or 1120");
            }
            options.gemma_image_tokens = tokens;
        } else if (arg == "--elastic-kv") {
            options.elastic_kv = true; // the default; kept so older launch lines still parse
        } else if (arg == "--no-elastic-kv") {
            options.elastic_kv = false;
            options.elastic_kv_overcommit = false;
        } else if (arg == "--elastic-kv-overcommit") {
            options.elastic_kv            = true;
            options.elastic_kv_overcommit = true;
        } else if (arg == "--gpu-memory-limit-mib") {
            const int mib = parse_nonnegative_int(require_value("--gpu-memory-limit-mib"),
                                                  "gpu-memory-limit-mib");
            if (mib == 0) { throw std::invalid_argument("--gpu-memory-limit-mib must be positive"); }
            options.gpu_memory_limit_bytes = static_cast<std::size_t>(mib) << 20;
        } else if (arg == "--prefix-cache-host-gb") {
            const char* text = require_value("--prefix-cache-host-gb");
            char* end = nullptr;
            const double gib = std::strtod(text, &end);
            // A budget past 16 TiB is a typo, not a machine.
            if (end == text || *end != '\0' || !(gib >= 0.0) || !(gib <= 16384.0)) {
                throw std::invalid_argument(std::string("--prefix-cache-host-gb must be a number of GiB in [0, 16384], got ") + text);
            }
            options.prefix_cache_host_bytes = static_cast<std::size_t>(gib * static_cast<double>(1ULL << 30));
        } else if (arg == "--enforce-eager") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--moe-route") {
            const std::string route = require_value("--moe-route");
            if (route != "auto" && route != "hybrid" && route != "w4a16" && route != "marlin") {
                throw std::invalid_argument("--moe-route must be auto, hybrid, w4a16 or marlin");
            }
            options.moe_route = route;
        } else if (arg == "--batch-invariant") {
            options.batch_invariant = true;
        } else if (arg == "--enable-prefix-caching") {
            // vLLM's spelling for what this engine has done by default since it
            // shipped; accepted so a command line written for vLLM runs unchanged.
            options.allow_prefix_reuse = true;
        } else if (arg == "--no-enable-prefix-caching") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--reasoning-parser") {
            options.reasoning_format = parse_reasoning_format(require_value("--reasoning-parser"));
        } else if (arg == "--tool-call-parser") {
            options.tool_call_format = parse_tool_call_format(require_value("--tool-call-parser"));
            options.tool_call_format_explicit = true;
        } else if (arg == "--enable-auto-tool-choice") {
            options.enable_auto_tool_choice = true;
        } else if (arg == "--chat-template") {
            options.chat_template_path = require_value("--chat-template");
        } else if (arg == "--model-priority") {
            const std::string value = require_value("--model-priority");
            if (value == "high") {
                options.model_priority = ServeOptions::ModelPriority::High;
            } else if (value == "normal") {
                options.model_priority = ServeOptions::ModelPriority::Normal;
            } else if (value == "low") {
                options.model_priority = ServeOptions::ModelPriority::Low;
            } else {
                throw std::invalid_argument("--model-priority takes high, normal or low");
            }
        } else if (arg == "--model") {
            // --model name=path[,kv-tokens=N][,max-num-seqs=N][,max-model-len=N]
            const std::string value = require_value("--model");
            ServeOptions::ExtraModel extra;
            std::size_t cursor = 0;
            bool first         = true;
            bool draft_explicit = false;
            while (cursor <= value.size()) {
                const std::size_t comma = value.find(',', cursor);
                const std::string part =
                    value.substr(cursor, comma == std::string::npos ? std::string::npos
                                                                    : comma - cursor);
                const std::size_t eq = part.find('=');
                if (eq == std::string::npos) {
                    throw std::invalid_argument("--model expects name=path[,key=value...]");
                }
                const std::string key = part.substr(0, eq);
                const std::string val = part.substr(eq + 1);
                if (first) {
                    extra.name          = key;
                    extra.artifact_path = val;
                    first               = false;
                } else if (key == "device") {
                    if (extra.device || !extra.devices.empty()) {
                        throw std::invalid_argument("--model: specify device or devices only once");
                    }
                    extra.device = parse_nonnegative_int(val.c_str(), "model device");
                } else if (key == "devices") {
                    if (extra.device || !extra.devices.empty()) {
                        throw std::invalid_argument("--model: specify device or devices only once");
                    }
                    std::size_t begin = 0;
                    while (begin <= val.size()) {
                        const auto end = val.find(':', begin);
                        const auto item = val.substr(begin, end == std::string::npos ? end : end - begin);
                        const int device = parse_nonnegative_int(item.c_str(), "model devices");
                        if (std::find(extra.devices.begin(), extra.devices.end(), device) != extra.devices.end()) {
                            throw std::invalid_argument("--model: devices must contain distinct GPUs");
                        }
                        extra.devices.push_back(device);
                        if (end == std::string::npos) { break; }
                        begin = end + 1;
                    }
                } else if (key == "kv-tokens") {
                    extra.kv_tokens = parse_model_count(val, "kv-tokens");
                } else if (key == "max-num-seqs") {
                    extra.max_num_seqs = parse_model_count(val, "max-num-seqs");
                } else if (key == "max-model-len") {
                    extra.max_context = parse_model_count(val, "max-model-len");
                } else if (key == "spec") {
                    if (val == "mtp") {
                        extra.speculative.backend = SpeculativeBackend::Mtp;
                    } else if (val == "dflash") {
                        extra.speculative.backend = SpeculativeBackend::DFlash;
                    } else {
                        throw std::invalid_argument("--model: spec= takes mtp or dflash");
                    }
                } else if (key == "priority") {
                    if (val == "high") {
                        extra.priority = ServeOptions::ModelPriority::High;
                    } else if (val == "normal") {
                        extra.priority = ServeOptions::ModelPriority::Normal;
                    } else if (val == "low") {
                        extra.priority = ServeOptions::ModelPriority::Low;
                    } else {
                        throw std::invalid_argument("--model: priority= takes high, normal or low");
                    }
                } else if (key == "lora") {
                    const std::size_t colon = val.find(':');
                    if (colon == std::string::npos || colon == 0 || colon + 1 == val.size()) {
                        throw std::invalid_argument("--model: lora= takes name:path");
                    }
                    extra.lora.push_back({val.substr(0, colon), val.substr(colon + 1)});
                } else if (key == "spec-adaptive") {
                    if (val != "true" && val != "false") {
                        throw std::invalid_argument("--model: spec-adaptive takes true or false");
                    }
                    extra.speculative.adaptive = val == "true";
                } else if (key == "draft-tokens") {
                    extra.speculative.draft_tokens = parse_model_count(val, "draft-tokens");
                    draft_explicit = true;
                } else if (key == "spec-max-lanes") {
                    extra.speculative.max_lanes =
                        val == "all" ? kSpeculateAtAnyWidth
                                     : parse_model_count(val, "spec-max-lanes", true);
                } else {
                    throw std::invalid_argument("--model: unknown key '" + key +
                                                "' (device, devices, kv-tokens, max-num-seqs, "
                                                "max-model-len, spec, draft-tokens, "
                                                "spec-max-lanes, spec-adaptive, priority, lora)");
                }
                if (comma == std::string::npos) { break; }
                cursor = comma + 1;
            }
            if (extra.name.empty() || extra.artifact_path.empty()) {
                throw std::invalid_argument("--model expects name=path[,key=value...]");
            }
            if (!draft_explicit && extra.speculative.backend != SpeculativeBackend::None) {
                extra.speculative.draft_tokens = 3;
            }
            product::validate_speculative_cli_options(extra.speculative);
            options.extra_models.push_back(std::move(extra));
        } else if (arg == "--enable-sleep-mode") {
            options.enable_sleep_mode = true;
        } else if (arg == "--data-parallel") {
            options.data_parallel = true;
        } else if (arg == "--enable-lora") {
            options.enable_lora = true;
        } else if (arg == "--capture-routing") {
            options.capture_routing = true;
            // Read by every program at construction, before its graphs are captured.
            setenv("SUROGATE_SERVE_CAPTURE_ROUTING", "1", 1);
        } else if (arg == "--decision-adapter") {
            // `name=path`, repeatable: a decision adapter (inkling2 System 1.5) served over the base.
            const std::string entry = require_value("--decision-adapter");
            const std::size_t equals = entry.find('=');
            if (equals == std::string::npos || equals == 0 || equals + 1 >= entry.size()) {
                throw std::invalid_argument("--decision-adapter is name=path, got '" + entry + "'");
            }
            options.decision_adapters.push_back({entry.substr(0, equals), entry.substr(equals + 1)});
        } else if (arg == "--lora-modules") {
            // `name=path` entries, comma separated or repeated, as vLLM accepts them.
            std::string spec = require_value("--lora-modules");
            std::size_t begin = 0;
            while (begin <= spec.size()) {
                const std::size_t comma = spec.find(',', begin);
                const std::string entry =
                    spec.substr(begin, comma == std::string::npos ? std::string::npos
                                                                  : comma - begin);
                if (!entry.empty()) {
                    const std::size_t equals = entry.find('=');
                    if (equals == std::string::npos || equals == 0 ||
                        equals + 1 >= entry.size()) {
                        throw std::invalid_argument(
                            "--lora-modules entries are name=path, got '" + entry + "'");
                    }
                    options.lora_modules.push_back(
                        {entry.substr(0, equals), entry.substr(equals + 1)});
                }
                if (comma == std::string::npos) { break; }
                begin = comma + 1;
            }
        } else if (arg == "--max-loras") {
            options.max_loras = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-loras"), "max-loras"));
        } else if (arg == "--max-lora-rank") {
            options.max_lora_rank = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-lora-rank"), "max-lora-rank"));
        } else if (arg == "--max-expert-lora-rank") {
            options.max_expert_lora_rank = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-expert-lora-rank"), "max-expert-lora-rank"));
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head          = ProposalHead::Optimized;
            options.speculative.proposal_head_explicit = true;
        } else if (arg == "--full-head-draft") {
            options.speculative.proposal_head          = ProposalHead::Full;
            options.speculative.proposal_head_explicit = true;
        } else if (arg == "--thinking") {
            options.enable_thinking = true;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--reasoning-effort") {
            const std::string value = require_value("--reasoning-effort");
            const auto known = std::find_if(sinfer::kReasoningEfforts.begin(), sinfer::kReasoningEfforts.end(),
                                            [&](sinfer::ReasoningEffort effort) {
                                                return sinfer::reasoning_effort_name(effort) == value;
                                            });
            if (known == sinfer::kReasoningEfforts.end()) {
                throw std::invalid_argument("--reasoning-effort must be one of minimal, low, medium, high, xhigh or "
                                            "max, got '" + value + "'");
            }
            options.reasoning_effort = *known;
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--thinking-retention") {
            const std::optional<ThinkingRetentionMode> mode =
                parse_thinking_retention_mode(require_value("--thinking-retention"));
            if (!mode) { throw std::invalid_argument("--thinking-retention must be off, loop or all"); }
            options.thinking_retention = *mode;
        } else if (arg == "--thinking-retention-mb") {
            const std::uint64_t mib = parse_u64(require_value("--thinking-retention-mb"), "thinking-retention-mb");
            if (mib == 0 || mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
                throw std::invalid_argument("--thinking-retention-mb must be a positive number of MiB");
            }
            options.thinking_retention_bytes = static_cast<std::size_t>(mib) << 20;
        } else if (arg == "--thinking-retention-ttl") {
            options.thinking_retention_ttl_seconds =
                parse_duration_seconds(require_value("--thinking-retention-ttl"), "thinking-retention-ttl");
        } else if (arg == "--thinking-loop-guard") {
            options.thinking_loop_guard = true;
        } else if (arg == "--thinking-answer-reserve") {
            options.thinking_answer_reserve = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--thinking-answer-reserve"), "thinking-answer-reserve"));
        } else if (arg == "--thinking-guard-transition") {
            options.thinking_guard_transition = require_value("--thinking-guard-transition");
            check_thinking_guard_transition(*options.thinking_guard_transition, kThinkingGuardKnownMarkers);
        } else if (arg == "--system-prompt-append") {
            options.system_prompt_append = load_system_prompt_append(require_value("--system-prompt-append"));
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            options.sampling_overrides.top_k =
                parse_nonnegative_int(require_value("--top-k"), "top-k");
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--reply-temperature") {
            options.sampling_overrides.reply_temperature =
                parse_float_in(require_value("--reply-temperature"), "reply-temperature", 0.0f, 2.0f);
        } else if (arg == "--reply-top-p") {
            options.sampling_overrides.reply_top_p =
                parse_float_in(require_value("--reply-top-p"), "reply-top-p", 0.0f, 1.0f);
        } else if (arg == "--reply-top-k") {
            options.sampling_overrides.reply_top_k =
                parse_nonnegative_int(require_value("--reply-top-k"), "reply-top-k");
        } else if (arg == "--reply-min-p") {
            options.sampling_overrides.reply_min_p =
                parse_float_in(require_value("--reply-min-p"), "reply-min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--decision-attempts") {
            const auto attempts = parse_u64(require_value("--decision-attempts"), "decision-attempts");
            if (attempts < 1 || attempts > 16) {
                throw std::invalid_argument("invalid decision-attempts: " + std::to_string(attempts) +
                                            " (1..16; 1 turns retrying off)");
            }
            options.decision_attempts = static_cast<std::uint32_t>(attempts);
        } else if (arg == "--decision-temperature") {
            options.decision_temperature =
                parse_decision_temperature(require_value("--decision-temperature"));
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    options.api_key = resolve_api_key(api_key, api_key_file);
    if (options.trusted_prefix_scope && options.api_key.empty()) {
        throw std::invalid_argument("--trusted-prefix-scope requires an authenticated gateway connection");
    }
    if (options.trusted_prefix_scope && options.thinking_retention != ThinkingRetentionMode::Off) {
        throw std::invalid_argument("--trusted-prefix-scope requires --thinking-retention off");
    }
    if (!max_context_explicit) { options.max_context = 0; } // auto by default
    if (!options.devices.empty()) {
        // SUROGATE_SERVE_TEST_SHARED_DEVICES=1 (tests only): pipeline stages may share a GPU (cli/options.cpp too).
        const char* shared_raw = std::getenv("SUROGATE_SERVE_TEST_SHARED_DEVICES");
        const bool shared      = shared_raw != nullptr && std::string_view(shared_raw) == "1";
        for (std::size_t i = 0; i < options.devices.size() && !shared; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                if (options.devices[i] == options.devices[j]) {
                    throw std::invalid_argument("--devices must contain distinct GPUs");
                }
            }
        }
        options.device = options.devices.front();
    }
    if (options.data_parallel) {
        if (options.devices.size() < 2) {
            throw std::invalid_argument(
                "--data-parallel needs --devices with at least two GPUs (one replica on each)");
        }
        for (const auto& extra : options.extra_models) {
            // An extra without a placement inherits the primary's, which is several replicas
            // here and not one placement an extra could take.
            if (!extra.device && extra.devices.empty()) {
                throw std::invalid_argument("--model " + extra.name +
                                            ": give device= or devices= under --data-parallel");
            }
        }
        if (options.enable_sleep_mode && !options.extra_models.empty()) {
            // The multi-model scheduler parks and wakes whole models; it does not know replicas.
            throw std::invalid_argument(
                "--data-parallel with --enable-sleep-mode cannot also serve --model extras");
        }
    }
    if (!kv_capacity_explicit) {
        options.kv_capacity = options.max_context == 0
                                  ? KvCapacityPolicy::automatic(kDefaultKvCapacityHeadroomBytes)
                                  : KvCapacityPolicy::explicit_capacity(options.max_context);
    }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.vision_fp8 && !options.enable_vision) {
        throw std::invalid_argument("--vision-fp8 needs --vision");
    }
    if (options.elastic_kv_overcommit && !options.elastic_kv) {
        throw std::invalid_argument("--elastic-kv-overcommit needs the elastic pool; drop --no-elastic-kv");
    }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit && options.max_context != 0 &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-model-len");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        // Device state uses signed 32-bit lane indices; there is no fixed lane array.
        throw std::invalid_argument("--max-num-seqs must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    // A request may sit pending for the whole hold, and it claims the adapter
    // for that entire time, so an update that gives up sooner refuses reloads
    // that were only waiting on a busy queue.
    if (options.adapter_update_timeout_ms != 0 &&
        options.adapter_update_timeout_ms <= options.pending_timeout_ms) {
        throw std::invalid_argument("--adapter-update-timeout-ms must exceed --pending-timeout-ms (" +
                                    std::to_string(options.pending_timeout_ms) +
                                    "): a pending request holds the adapter claim an update waits on");
    }
    // vLLM couples these two: automatic tool choice needs a parser to read the
    // model's calls back, and enabling it without one produces a server that
    // accepts `tool_choice: "auto"` and can never satisfy it.
    if (options.enable_auto_tool_choice && options.tool_call_format == ToolCallFormat::None) {
        throw std::invalid_argument(
            "--enable-auto-tool-choice needs --tool-call-parser (supported: " +
            tool_call_parser_names() + ")");
    }
    if (!options.lora_modules.empty() && !options.enable_lora) {
        throw std::invalid_argument("--lora-modules needs --enable-lora");
    }
    {
        std::vector<std::string> names;
        for (const auto& extra : options.extra_models) {
            if (extra.max_num_seqs > kMaximumConcurrency) {
                throw std::invalid_argument("--model: max-num-seqs exceeds " +
                                            std::to_string(kMaximumConcurrency));
            }
            const auto context = extra.max_context != 0 ? extra.max_context : options.max_context;
            const auto kv = extra.kv_tokens != 0 ? extra.kv_tokens
                : options.kv_capacity.mode == KvCapacityMode::Explicit
                    ? options.kv_capacity.explicit_tokens : 0U;
            if (kv != 0 && context != 0 && kv < context) {
                throw std::invalid_argument("--model: cache capacity must cover max-model-len");
            }
            if (!extra.lora.empty() &&
                (options.max_loras == 0 || options.max_lora_rank == 0 ||
                 extra.lora.size() > options.max_loras)) {
                throw std::invalid_argument("--model: adapters exceed --max-loras or --max-lora-rank is zero");
            }
            if (extra.kv_tokens == 0 && !options.elastic_kv) {
                // With arena pools the split must be stated: an extra sized from whatever is
                // free would take the primary's headroom. Elastic pools commit only a cap
                // against a shared ledger, so automatic sizing is safe there.
                throw std::invalid_argument(
                    "--model " + extra.name +
                    ": kv-tokens=N is required under --no-elastic-kv -- with arena pools the "
                    "extras state their KV so the deployment's memory split is explicit");
            }
            for (const auto& seen : names) {
                if (seen == extra.name) {
                    throw std::invalid_argument("--model: duplicate name '" + extra.name + "'");
                }
            }
            names.push_back(extra.name);
        }
        // One flat namespace: a request selects by the single `model` string, so
        // every served id and every adapter name -- the primary's and each
        // extra's -- must be distinct. Served-id-vs-adapter collisions that
        // involve the primary's artifact identity are enforced at attach, where
        // that identity is known.
        std::vector<std::string> reserved = names;
        if (options.model_id_override) { reserved.push_back(*options.model_id_override); }
        for (const auto& module : options.lora_modules) { reserved.push_back(module.name); }
        for (const auto& extra : options.extra_models) {
            for (const auto& module : extra.lora) { reserved.push_back(module.name); }
        }
        std::sort(reserved.begin(), reserved.end());
        for (std::size_t i = 1; i < reserved.size(); ++i) {
            if (reserved[i] == reserved[i - 1]) {
                throw std::invalid_argument(
                    "'" + reserved[i] +
                    "' is used twice across model and adapter names; every name must be unique "
                    "because a request selects by the single `model` field");
            }
        }
    }
    if (options.enable_lora) {
        // Zero modules is a valid start: adapters can arrive later through
        // POST /v1/load_lora_adapter. The capacity flags still bound them.
        if (options.max_loras == 0) { throw std::invalid_argument("--max-loras must be positive"); }
        if (options.max_lora_rank == 0) {
            throw std::invalid_argument("--max-lora-rank must be positive");
        }
        if (options.max_expert_lora_rank > options.max_lora_rank) {
            throw std::invalid_argument("--max-expert-lora-rank must not exceed --max-lora-rank");
        }
        if (options.lora_modules.size() > options.max_loras) {
            throw std::invalid_argument("--lora-modules names " +
                                        std::to_string(options.lora_modules.size()) +
                                        " adapters but --max-loras is " +
                                        std::to_string(options.max_loras));
        }
        // Adapters run under CUDA graphs, the engine's normal serving mode. Three
        // capture defects were found and fixed on the way here, all one lesson:
        // once a round is captured, every choice the host used to make must reach
        // the kernels as data. The prefill graphs are captured with the delta
        // launches in them; a round writes its slot even when the slot is "none",
        // so a base request cannot inherit the previous request's adapter; and the
        // resident-prefix identity carries the slot its values were computed
        // under, so a request cannot resume on another adapter's cache.
        //
        // The bar for "working" is the engine's own graph mode, measured, not
        // assumed: plain base serving with no adapter loaded flips one near-tied
        // token run to run, so exact output hashes are not something graphs
        // provide with or without LoRA. What LoRA is held to: a B=0 adapter
        // reproduces exactly the base model's output set (isolation), a real
        // adapter's outputs sit outside it (application), and single-token
        // requests are as deterministic with an adapter as without one (no added
        // jitter). All three held over repeated runs.
        std::vector<std::string> seen;
        for (const auto& module : options.lora_modules) {
            if (std::find(seen.begin(), seen.end(), module.name) != seen.end()) {
                throw std::invalid_argument("--lora-modules repeats the name '" + module.name +
                                            "'; a request selects an adapter by name");
            }
            seen.push_back(module.name);
        }
    }
    if (!options.chat_template_path.empty()) {
        std::ifstream file(options.chat_template_path, std::ios::binary);
        if (!file) {
            throw std::invalid_argument("--chat-template: cannot read " +
                                        options.chat_template_path);
        }
        std::ostringstream buffer;
        buffer << file.rdbuf();
        options.chat_template = buffer.str();
        if (options.chat_template.empty()) {
            throw std::invalid_argument("--chat-template: " + options.chat_template_path +
                                        " is empty");
        }
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--max-num-batched-tokens must be a positive multiple of 128");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (options.batch_invariant) {
        // Speculative verification scores several positions per row and replays GDN state from
        // records; neither path is batch-invariant, so refuse rather than promise it.
        if (options.speculative.backend != SpeculativeBackend::None) {
            throw std::invalid_argument("--batch-invariant cannot be combined with --spec");
        }
        for (const auto& extra : options.extra_models) {
            if (extra.speculative.backend != SpeculativeBackend::None) {
                throw std::invalid_argument("--batch-invariant cannot be combined with a --model spec");
            }
        }
        // Captured graphs pad a prompt chunk to its bucket, which changes a recurrent layer's
        // kernel and chunking against the eager rounds a prompt takes when it shares them.
        options.use_cuda_graph = false;
        // A prefix hit continues from state another request left behind, so the answer would
        // depend on what was served before.
        options.allow_prefix_reuse = false;
    }
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    if (options.reasoning_effort && options.enable_thinking == false) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.thinking_guard_transition && !options.thinking_loop_guard && options.thinking_answer_reserve == 0) {
        throw std::invalid_argument("--thinking-guard-transition needs --thinking-loop-guard or --thinking-answer-reserve");
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (!options.artifact_path.empty()) { return options.artifact_path; }
    if (artifact_model_id.empty()) {
        throw std::logic_error("loaded artifact model_id must not be empty");
    }
    return std::string(artifact_model_id);
}

ServeOptions replica_options(const ServeOptions& primary, std::size_t replica) {
    if (!primary.data_parallel || replica >= primary.devices.size()) {
        throw std::logic_error("replica_options: no data-parallel replica " + std::to_string(replica));
    }
    ServeOptions out = primary;
    out.device = primary.devices[replica];
    out.devices.clear();
    out.data_parallel = false;
    out.extra_models.clear();
    return out;
}

ServeOptions extra_model_options(const ServeOptions& primary, const ServeOptions::ExtraModel& extra) {
    ServeOptions out = primary;
    out.artifact_path = extra.artifact_path;
    out.model_id_override = extra.name;
    out.extra_models.clear();
    out.data_parallel = false; // the primary's replicas; an extra is one engine
    if (extra.device) {
        out.device = *extra.device;
        out.devices.clear();
    } else if (!extra.devices.empty()) {
        out.devices = extra.devices;
        out.device = extra.devices.front();
    }
    if (extra.kv_tokens != 0) { out.kv_capacity = KvCapacityPolicy::explicit_capacity(extra.kv_tokens); }
    if (extra.max_num_seqs != 0) { out.max_concurrency = extra.max_num_seqs; }
    if (extra.max_context != 0) { out.max_context = extra.max_context; }
    out.enable_lora = primary.enable_lora || !extra.lora.empty();
    out.lora_modules = extra.lora;
    out.speculative = extra.speculative;
    out.model_priority = extra.priority;
    return out;
}

} // namespace sinfer::serve
