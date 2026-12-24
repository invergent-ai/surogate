#include "options.h"
#include "product/speculative_options.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace sinfer::cli {
namespace {

std::uint64_t parse_u64(const char* text, std::string_view label) {
    if (text == nullptr || *text < '0' || *text > '9') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_u32(const char* text, std::string_view label, bool allow_zero = false) {
    const std::uint64_t value = parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

int parse_device(const char* text) {
    const std::uint64_t value = parse_u64(text, "device");
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid device: ") + text);
    }
    return static_cast<int>(value);
}

float parse_float(const char* text, std::string_view label, float minimum, float maximum) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) ||
        value < static_cast<double>(minimum) || value > static_cast<double>(maximum)) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<float>(value);
}

KvCacheStorage parse_kv_cache(std::string_view text) {
    if (text == "auto") { return KvCacheStorage::Auto; }
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    if (text == "fp8" || text == "fp8_e4m3") { return KvCacheStorage::Fp8E4M3; }
    if (text == "fp4") { return KvCacheStorage::Fp4E2M1; }
    throw std::invalid_argument("invalid kv-dtype: " + std::string(text));
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    return KvCapacityPolicy::explicit_capacity(parse_u32(text, "kv-capacity"));
}

ReasoningEffort parse_reasoning_effort(std::string_view text) {
    // Every name any served template uses. Which of them the loaded artifact
    // honours is checked against that artifact once it is open, so a name is
    // refused here only when no template could mean it.
    for (const ReasoningEffort effort : kReasoningEfforts) {
        if (text == reasoning_effort_name(effort)) { return effort; }
    }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(text));
}

} // namespace

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.sinfer> (--prompt <text>|--messages <messages.json>)\n"
           "       [--max-context N|auto] [--kv-capacity N|auto] [--gpu-layers N|all] "
           "[--host-moe-layers N|auto|all] [--expert-slots N] [--host-expert-bank auto|w8|q4] "
           "[--cpu-moe-share F|auto] [--cpu-moe-prefill-share F] [--cpu-moe-min-tokens N] "
           "[--prefill-chunk N] [--max-new N]\n"
           "       [--device N] [--devices A,B,...]\n"
           "       [--kv-dtype auto|bf16|fp8|fp8_e4m3|int8] [--spec mtp|dflash --draft-tokens N] "
           "[--spec-max-lanes N|all] [--spec-adaptive]\n"
           "       [--lm-head-draft|--full-head-draft]\n"
           "       [--temperature F] [--top-p F] [--top-k N] [--min-p F]\n"
           "       [--reply-temperature F] [--reply-top-p F] [--reply-top-k N] [--reply-min-p F]\n"
           "       [--presence-penalty F] [--frequency-penalty F] [--seed N] [--greedy]\n"
           "       [--stop-token-id N]... [--stop <text>]... [--reasoning-stop <text>]...\n"
           "       [--raw-output] [--print-token-ids] [--no-thinking] [--prefill-warmup]\n"
           "       [--reasoning-effort minimal|low|medium|high|xhigh|max] [--vision] "
           "[--offload-vision] [--offload-embeddings] [--offload-output-head]\n"
           "       [--no-cuda-graph]\n"
           "\n"
           "Streams answer content to stdout and reasoning plus diagnostics to stderr.\n"
           "Structured message content accepts text, image/image_url, and video/video_url parts;\n"
           "media sources may be local paths, HTTP(S) URLs, or base64 data URIs.\n"
           "--vision enables image/video input for a supported model.\n"
           "--kv-capacity auto leaves " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB of sizing headroom.\n"
           "--gpu-layers aliases: -ngl, --n-gpu-layers. 0 offloads all decoder layers.\n"
           "Sampling defaults come from the loaded model and thinking mode; flags override "
           "individual fields.\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument(".sinfer model path is required"); }
    options.artifact_path     = argv[1];
    bool kv_capacity_explicit = false;
    bool max_context_explicit = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto value = [&](std::string_view flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };

        if (arg == "--prompt") {
            options.prompt = value(arg);
        } else if (arg == "--messages") {
            options.messages_path = value(arg);
        } else if (arg == "--max-new") {
            options.max_new = parse_u32(value(arg), "max-new");
        } else if (arg == "--max-context") {
            const std::string text = value(arg);
            options.max_context    = text == "auto" ? 0U : parse_u32(text.c_str(), "max-context");
            max_context_explicit   = true;
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(value(arg));
            kv_capacity_explicit = true;
        } else if (arg == "--host-expert-bank") {
            const std::string text = value(arg);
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
            const std::string spec = value(arg);
            options.gpu_layers = spec == "all" ? 0U
                                               : parse_u32(spec.c_str(), "gpu-layers", true);
            if (spec != "all" && options.gpu_layers == 0) {
                options.gpu_layers = EngineOptions::kGpuLayersNone;
            }
        } else if (arg == "--host-moe-layers") {
            const std::string spec = value(arg);
            options.host_moe_layers =
                spec == "all"    ? std::numeric_limits<std::uint32_t>::max()
                : spec == "auto" ? EngineOptions::kHostMoeLayersAuto
                                 : parse_u32(spec.c_str(), "host-moe-layers", true);
        } else if (arg == "--expert-slots") {
            options.expert_slots = parse_u32(value(arg), "expert-slots", true);
        } else if (arg == "--cpu-moe-min-tokens") {
            options.cpu_moe_min_tokens = parse_u32(value(arg), "cpu-moe-min-tokens", true);
        } else if (arg == "--cpu-moe-share") {
            const std::string text = value(arg);
            if (text == "auto") {
                options.cpu_moe_share = -1.0F; // measured at startup (bandwidth-matched)
            } else {
                options.cpu_moe_share = parse_float(text.c_str(), "cpu-moe-share", 0.0F, 1.0F);
            }
        } else if (arg == "--cpu-moe-prefill-share") {
            options.cpu_moe_prefill_share = parse_float(
                value(arg), "cpu-moe-prefill-share", 0.0F, 1.0F);
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_u32(value(arg), "prefill-chunk");
        } else if (arg == "--device") {
            options.device = parse_device(value(arg));
        } else if (arg == "--devices") {
            options.devices.clear();
            const std::string list = value(arg);
            std::size_t start = 0;
            while (start <= list.size()) {
                const std::size_t comma = list.find(',', start);
                const std::string item  = list.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (item.empty()) { throw std::invalid_argument("--devices contains an empty index"); }
                { options.devices.push_back(parse_device(item.c_str())); }
                if (comma == std::string::npos) { break; }
                start = comma + 1;
            }
            if (!options.devices.empty()) { options.device = options.devices.front(); }
            if (options.devices.empty()) { throw std::invalid_argument("--devices needs at least one device"); }
            options.device = options.devices.front();
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_cache(value(arg));
        } else if (arg == "--spec") {
            options.speculative.backend = product::parse_speculative_backend(value(arg));
        } else if (arg == "--spec-adaptive") {
            options.speculative.adaptive = true;
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = parse_u32(value(arg), "draft-tokens");
        } else if (arg == "--spec-max-lanes") {
            const std::string spec = value(arg);
            options.speculative.max_lanes =
                spec == "all" ? kSpeculateAtAnyWidth : parse_u32(spec.c_str(), "spec-max-lanes", true);
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head          = ProposalHead::Optimized;
            options.speculative.proposal_head_explicit = true;
        } else if (arg == "--full-head-draft") {
            options.speculative.proposal_head          = ProposalHead::Full;
            options.speculative.proposal_head_explicit = true;
        } else if (arg == "--raw-output") {
            options.raw_output = true;
        } else if (arg == "--print-token-ids") {
            options.print_token_ids = true;
        } else if (arg == "--prefill-warmup") {
            options.prefill_warmup = true;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(value(arg));
        } else if (arg == "--offload-vision") {
            options.offload_vision = true;
        } else if (arg == "--offload-embeddings") {
            options.offload_embeddings = true;
        } else if (arg == "--offload-output-head") {
            options.offload_output_head = true;
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--stop-token-id") {
            const std::uint32_t token = parse_u32(value(arg), "stop-token-id", true);
            if (token > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max())) {
                throw std::invalid_argument("--stop-token-id exceeds the token domain");
            }
            options.stop_token_ids.push_back(static_cast<TokenId>(token));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            std::string text = value(arg);
            if (text.empty()) {
                throw std::invalid_argument(std::string(arg) + " must not be empty");
            }
            options.stop_strings.push_back(StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? OutputChannel::Content : OutputChannel::Reasoning,
            });
        } else if (arg == "--temperature") {
            options.sampling.temperature = parse_float(value(arg), "temperature", 0.0F, 2.0F);
        } else if (arg == "--top-p") {
            options.sampling.top_p = parse_float(value(arg), "top-p", 0.0F, 1.0F);
        } else if (arg == "--top-k") {
            const std::uint32_t top_k = parse_u32(value(arg), "top-k", true);
            if (top_k > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("--top-k exceeds INT32_MAX");
            }
            options.sampling.top_k = static_cast<std::int32_t>(top_k);
        } else if (arg == "--min-p") {
            options.sampling.min_p = parse_float(value(arg), "min-p", 0.0F, 1.0F);
        } else if (arg == "--reply-temperature") {
            options.sampling.reply_temperature = parse_float(value(arg), "reply-temperature", 0.0F, 2.0F);
        } else if (arg == "--reply-top-p") {
            options.sampling.reply_top_p = parse_float(value(arg), "reply-top-p", 0.0F, 1.0F);
        } else if (arg == "--reply-top-k") {
            const std::uint32_t top_k = parse_u32(value(arg), "reply-top-k", true);
            if (top_k > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("--reply-top-k exceeds INT32_MAX");
            }
            options.sampling.reply_top_k = static_cast<std::int32_t>(top_k);
        } else if (arg == "--reply-min-p") {
            options.sampling.reply_min_p = parse_float(value(arg), "reply-min-p", 0.0F, 1.0F);
        } else if (arg == "--presence-penalty") {
            options.sampling.presence_penalty =
                parse_float(value(arg), "presence-penalty", -2.0F, 2.0F);
        } else if (arg == "--frequency-penalty") {
            options.sampling.frequency_penalty =
                parse_float(value(arg), "frequency-penalty", -2.0F, 2.0F);
        } else if (arg == "--seed") {
            options.sampling.seed = parse_u64(value(arg), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    if (!options.devices.empty()) {
        // SUROGATE_SERVE_TEST_SHARED_DEVICES=1 (tests only): stages may share a GPU -- a pipeline's stage logic proven on
        // one card (the inkling2 visit split) before two are free.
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
    if (!kv_capacity_explicit) {
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
    }

    const bool has_prompt   = !options.prompt.empty();
    const bool has_messages = !options.messages_path.empty();
    if (has_prompt == has_messages) {
        throw std::invalid_argument("pass exactly one of --prompt or --messages");
    }
    if (options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a multiple of 128");
    }
    if (!max_context_explicit) { options.max_context = 0; } // auto by default
    if (!kv_capacity_explicit && options.max_context == 0) {
        // An automatic context sizes the pool from free memory too; a fixed default pool would
        // silently cap it.
        options.kv_capacity = KvCapacityPolicy::automatic(kDefaultKvCapacityHeadroomBytes);
    }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit && options.max_context != 0 &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (!options.enable_thinking && options.reasoning_effort) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.greedy) {
        // As the server does: the answer of a reply-phase sampler is argmax too.
        options.sampling.temperature = 0.0F;
        if (options.sampling.has_reply()) { options.sampling.reply_temperature = 0.0F; }
    }
    return options;
}

} // namespace sinfer::cli
