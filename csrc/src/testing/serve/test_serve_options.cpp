#include "serve/decisions_schema.h"
#include "serve/api_key_file.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace sinfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

} // namespace

int main() {
    int failures = 0;

    const ServeOptions defaults = parse({"sinfer-serve", "model.sinfer"});
    failures += check(defaults.openrouter_models_file.empty(), "provider catalog should be opt-in");
    failures += check(parse({"sinfer-serve", "model.sinfer", "--openrouter-models-file", "catalog.json"})
                          .openrouter_models_file == "catalog.json", "provider catalog path not parsed");
    for (auto args : {std::vector<std::string>{"sinfer-serve", "model.sinfer", "--openrouter-models-file"},
                      std::vector<std::string>{"sinfer-serve", "model.sinfer", "--openrouter-models-file", ""}}) {
        bool rejected = false;
        try { (void)parse(args); } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "empty provider catalog path accepted");
    }
    {
        // --trusted-prefix-scope: off by default; it needs the gateway's API key and --thinking-retention off.
        failures += check(!defaults.trusted_prefix_scope, "trusted prefix scope should be opt-in");
        failures += check(parse({"sinfer-serve", "model.sinfer", "--trusted-prefix-scope", "--api-key", "k"})
                              .trusted_prefix_scope,
                          "--trusted-prefix-scope not parsed");
        for (auto args : {std::vector<std::string>{"sinfer-serve", "model.sinfer", "--trusted-prefix-scope"},
                          std::vector<std::string>{"sinfer-serve", "model.sinfer", "--trusted-prefix-scope", "--api-key",
                                                   "k", "--thinking-retention", "all"}}) {
            bool rejected = false;
            try { (void)parse(args); } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "--trusted-prefix-scope accepted without a key or with thinking retention");
        }
    }
    {
        // --max-expert-lora-rank: 0 by default (= --max-lora-rank), parsed, refused above --max-lora-rank.
        failures += check(defaults.max_expert_lora_rank == 0, "the expert LoRA rank should default to 0");
        const auto mixed = parse({"sinfer-serve", "model.sinfer", "--enable-lora", "--max-lora-rank", "64",
                                  "--max-expert-lora-rank", "16"});
        failures += check(mixed.max_lora_rank == 64 && mixed.max_expert_lora_rank == 16,
                          "--max-expert-lora-rank was not parsed");
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", "--enable-lora", "--max-lora-rank", "16",
                           "--max-expert-lora-rank", "32"}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an expert LoRA rank above --max-lora-rank was accepted");
    }
    {
        // --thinking-loop-guard / --thinking-answer-reserve: both off unless asked for.
        const auto guarded =
            parse({"sinfer-serve", "model.sinfer", "--thinking-loop-guard", "--thinking-answer-reserve", "4096"});
        failures += check(!defaults.thinking_loop_guard && defaults.thinking_answer_reserve == 0,
                          "the thinking guard should be opt-in");
        failures += check(guarded.thinking_loop_guard && guarded.thinking_answer_reserve == 4096,
                          "thinking guard options were not parsed");
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", "--thinking-answer-reserve", "-1"}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a negative answer reserve was accepted");
    }
    {
        // --thinking-guard-transition: unset by default (Qwen3's sentence), taken with a guard flag, refused when
        // blank or without a guard to write it.
        failures += check(!defaults.thinking_guard_transition.has_value(), "the guard transition should be unset");
        const auto worded = parse({"sinfer-serve", "model.sinfer", "--thinking-loop-guard", "--thinking-guard-transition",
                                   "I will take the next concrete step now."});
        failures += check(worded.thinking_guard_transition == std::optional<std::string>("I will take the next concrete step now."),
                          "--thinking-guard-transition was not parsed");
        for (const auto& args : std::vector<std::vector<std::string>>{
                 {"sinfer-serve", "model.sinfer", "--thinking-guard-transition", "Act now."},
                 {"sinfer-serve", "model.sinfer", "--thinking-answer-reserve", "4096", "--thinking-guard-transition", " "},
                 {"sinfer-serve", "model.sinfer", "--thinking-loop-guard", "--thinking-guard-transition", "Done.</think>"}}) {
            bool refused = false;
            try { (void)parse(args); }
            catch (const std::invalid_argument&) { refused = true; }
            failures += check(refused, "a guard transition without a guard, a blank one or one with a special token was accepted");
        }
    }
    for (const auto* tokens : {"280", "560", "1120"}) {
        const auto options = parse({"sinfer-serve", "model.sinfer", "--vision", "--gemma-image-tokens", tokens});
        failures += check(options.gemma_image_tokens == std::stoul(tokens), "image budget was not parsed");
    }
    for (const auto* tokens : {"0", "281", "2240", "-1"}) {
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", "--gemma-image-tokens", tokens}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid image budget accepted");
    }
    {
        const auto limits = parse({"sinfer-serve", "model.sinfer", "--rate-limit-rps", "12.5",
            "--rate-limit-burst", "16", "--max-inflight-requests", "16", "--max-thinking-requests", "2", "--max-image-requests", "4"});
        failures += check(defaults.rate_limit_rps == 0 && defaults.max_inflight_requests == 0 &&
            defaults.max_thinking_requests == 0, "admission limits should be opt-in");
        failures += check(limits.rate_limit_rps == 12.5 && limits.rate_limit_burst == 16 &&
            limits.max_inflight_requests == 16 && limits.max_thinking_requests == 2 && limits.max_image_requests == 4,
            "admission limit options were not parsed");
        for (const auto* flag : {"--rate-limit-rps", "--rate-limit-burst",
                                "--max-inflight-requests", "--max-thinking-requests", "--max-image-requests"}) {
            for (const auto* bad : {"0", "-1", "nan", "inf", "1x", ""}) {
                bool rejected = false;
                try { (void)parse({"sinfer-serve", "model.sinfer", flag, bad}); }
                catch (const std::invalid_argument&) { rejected = true; }
                failures += check(rejected, "invalid admission limit accepted");
            }
        }
    }

    // --gpu-memory-limit-mib (SUROGATE-CHANGES #8): MiB to bytes, carried to extra models,
    // positive only.
    failures += check(defaults.gpu_memory_limit_bytes == 0, "a GPU memory limit is set by default");
    {
        const ServeOptions limited = parse({"sinfer-serve", "model.sinfer", "--gpu-memory-limit-mib",
                                            "20000", "--model", "other=other.sinfer"});
        failures += check(limited.gpu_memory_limit_bytes == (std::size_t{20000} << 20),
                          "--gpu-memory-limit-mib was not read as MiB");
        failures += check(extra_model_options(limited, limited.extra_models.front())
                                  .gpu_memory_limit_bytes == limited.gpu_memory_limit_bytes,
                          "an extra model did not share the GPU memory limit");
        for (const char* bad : {"0", "-1", "12x", ""}) {
            bool rejected = false;
            try { (void)parse({"sinfer-serve", "model.sinfer", "--gpu-memory-limit-mib", bad}); }
            catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "an invalid --gpu-memory-limit-mib was accepted");
        }
    }

    // --api-key-file (SUROGATE-CHANGES #17): the key comes from the file, never the command line.
    {
        const auto write = [](const std::string& path, const std::string& text) {
            std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
        };
        const std::string dir = std::filesystem::temp_directory_path() /
                                ("sinfer-key-" + std::to_string(::getpid()));
        std::filesystem::create_directories(dir);
        const std::string file = dir + "/key";
        write(file, "  s3cret-key\n");
        std::filesystem::permissions(file, std::filesystem::perms::owner_read |
                                               std::filesystem::perms::owner_write);
        const ServeOptions keyed = parse({"sinfer-serve", "model.sinfer", "--api-key-file", file});
        failures += check(keyed.api_key == "s3cret-key", "--api-key-file did not read the key");
        write(file, "s3cret-key\r\n");
        failures += check(read_api_key_file(file) == "s3cret-key", "a CRLF line ending was kept");
        write(file, "\xEF\xBB\xBFs3cret-key\n");
        failures += check(read_api_key_file(file) == "s3cret-key", "a UTF-8 byte-order mark was kept");
        // A repeated --api-key keeps its last value, as before (a launcher's default, then the
        // user's own).
        failures += check(parse({"sinfer-serve", "model.sinfer", "--api-key", "a", "--api-key", "b"})
                                  .api_key == "b",
                          "a repeated --api-key did not keep the last value");
        failures += check(parse({"sinfer-serve", "model.sinfer", "--api-key", ""}).api_key.empty(),
                          "an empty --api-key no longer means no authentication");
        const auto refused = [&](std::vector<std::string> args) {
            try { (void)parse(std::move(args)); }
            catch (const std::invalid_argument& error) {
                // The message names the file, never the key.
                return std::string(error.what()).find("s3cret") == std::string::npos;
            }
            return false;
        };
        write(file, "s3cret-key\n");
        failures += check(refused({"sinfer-serve", "model.sinfer", "--api-key", "k", "--api-key-file", file}),
                          "--api-key and --api-key-file together were accepted");
        failures += check(refused({"sinfer-serve", "model.sinfer", "--api-key-file", file, "--api-key", ""}),
                          "--api-key-file and an empty --api-key together were accepted");
        failures += check(refused({"sinfer-serve", "model.sinfer", "--api-key-file", dir + "/missing"}),
                          "a missing key file was accepted");
        failures += check(refused({"sinfer-serve", "model.sinfer", "--api-key-file", ""}),
                          "an empty --api-key-file path was accepted");
        failures += check(refused({"sinfer-serve", "model.sinfer", "--api-key-file", dir}),
                          "a directory was accepted as a key file");
        for (const std::string& bad : {std::string(""), std::string(" \n\n"), std::string("s3cret one\n"),
                                       std::string("s3cret\nsecond\n"), std::string("s3cr\xC3\xA9t\n"),
                                       std::string(5000, 'k')}) {
            write(file, bad);
            failures += check(refused({"sinfer-serve", "model.sinfer", "--api-key-file", file}),
                              "an empty, oversized or malformed key file was accepted");
        }
        // The resolver the STT and TTS servers use: a key file given with an empty path is read
        // (and refused), never taken as "no key".
        write(file, "s3cret-key\n");
        failures += check(resolve_api_key(std::nullopt, std::nullopt).empty(), "no key was invented");
        failures += check(resolve_api_key(std::string("k"), std::nullopt) == "k", "--api-key was lost");
        failures += check(resolve_api_key(std::nullopt, file) == "s3cret-key", "the key file was not read");
        bool empty_path_refused = false;
        try { (void)resolve_api_key(std::nullopt, std::string()); }
        catch (const std::invalid_argument&) { empty_path_refused = true; }
        failures += check(empty_path_refused, "an empty key-file path left the server without a key");
        std::filesystem::remove_all(dir);
    }
    for (bool extra : {false, true}) {
        std::vector<std::string> args{"sinfer-serve", "model.sinfer", "--served-model-name", "tuned",
                                      "--enable-lora", "--lora-modules", "tuned=/adapters/tuned"};
        if (extra) { args.insert(args.end(), {"--model", "other=other.sinfer"}); }
        bool rejected = false;
        try { (void)parse(args); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "base model and adapter name collision was accepted");
    }
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    for (const auto* removed : {"--rewrite-checkpoints", "--no-rewrite-checkpoints"}) {
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", removed}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "removed checkpoint option was accepted");
    }
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.media_cache_bytes == sinfer::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == sinfer::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    // With no --max-model-len the context auto-resolves from free device memory
    // (1c76e237), so there is no fixed number for the KV pool to follow and it
    // auto-resolves with it. This used to assert Explicit(max_context), which was
    // the contract while max_context defaulted to a literal 8192.
    failures += check(defaults.max_context == 0, "max context does not default to auto");
    failures += check(defaults.kv_capacity.mode == sinfer::KvCapacityMode::Automatic &&
                          defaults.kv_capacity.automatic_headroom_bytes ==
                              sinfer::kDefaultKvCapacityHeadroomBytes,
                      "default KV capacity does not auto-resolve with the context");
    failures += check(defaults.speculative.backend == sinfer::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "model.sinfer",
                      "supplied model argument was not selected by default");

    const ServeOptions model_alias =
        parse({"sinfer-serve", "model.sinfer", "--served-model-name", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"sinfer-serve", "model.sinfer", "--served-model-name", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --served-model-name was accepted");

    const ServeOptions dflash = parse({"sinfer-serve", "model.sinfer", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == sinfer::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == sinfer::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");

    const auto dflash_vision = parse({"sinfer-serve",
                                      "model.sinfer",
                                      "--spec",
                                      "dflash",
                                      "--draft-tokens",
                                      "15",
                                      "--vision",
                                      "--kv-cache-dtype",
                                      "fp8",
                                      "--model",
                                      "other=other.sinfer,spec=dflash"});
    const auto extra_vision = sinfer::serve::extra_model_options(dflash_vision, dflash_vision.extra_models.front());
    failures += check(dflash_vision.enable_vision && extra_vision.enable_vision &&
                          extra_vision.speculative.backend == sinfer::SpeculativeBackend::DFlash,
                      "DFlash vision options were not preserved for every model");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"sinfer-serve", "model.sinfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const auto placed = parse({"sinfer-serve", "model.sinfer", "--devices", "2,3",
                               "--enable-sleep-mode", "--model", "other=other.sinfer,devices=5:6",
                               "--model", "replica=model.sinfer,device=7"});
    const auto other = sinfer::serve::extra_model_options(placed, placed.extra_models[0]);
    const auto replica = sinfer::serve::extra_model_options(placed, placed.extra_models[1]);
    failures += check(other.devices == std::vector<int>({5, 6}) && other.device == 5 &&
                          other.enable_sleep_mode && other.extra_models.empty() &&
                          replica.devices.empty() && replica.device == 7,
                      "extra model placement did not override the primary pipeline");
    const auto inherited_placement = parse({"sinfer-serve", "model.sinfer", "--devices", "2,3",
                                   "--model", "other=other.sinfer"});
    failures += check(sinfer::serve::extra_model_options(inherited_placement, inherited_placement.extra_models[0]).devices ==
                          inherited_placement.devices, "extra model did not inherit device placement");
    failures += check(!inherited_placement.data_parallel, "--devices alone did not keep the pipeline layout");

    // --data-parallel: one whole replica per listed GPU, each on its own card.
    const auto replicated = parse({"sinfer-serve", "model.sinfer", "--devices", "4,1,6", "--data-parallel",
                                   "--model", "other=other.sinfer,device=2"});
    failures += check(replicated.data_parallel && replicated.devices == std::vector<int>({4, 1, 6}),
                      "--data-parallel was not parsed");
    bool replicas_placed = true;
    for (std::size_t i = 0; i < replicated.devices.size(); ++i) {
        const auto replica_i = sinfer::serve::replica_options(replicated, i);
        replicas_placed &= replica_i.device == replicated.devices[i] && replica_i.devices.empty() &&
                           !replica_i.data_parallel && replica_i.extra_models.empty() &&
                           replica_i.model_id_override == replicated.model_id_override;
    }
    failures += check(replicas_placed, "a data-parallel replica was not placed alone on its GPU");
    failures += check(!sinfer::serve::extra_model_options(replicated, replicated.extra_models[0]).data_parallel,
                      "an extra model inherited --data-parallel");
    bool out_of_range = false;
    try { (void)sinfer::serve::replica_options(replicated, 3); } catch (const std::logic_error&) { out_of_range = true; }
    failures += check(out_of_range, "replica_options accepted a replica past the device list");
    for (const std::vector<std::string>& invalid : std::vector<std::vector<std::string>>{
             {"sinfer-serve", "model.sinfer", "--data-parallel"},
             {"sinfer-serve", "model.sinfer", "--devices", "0", "--data-parallel"},
             {"sinfer-serve", "model.sinfer", "--devices", "0,1", "--data-parallel", "--model", "x=m.sinfer"},
             {"sinfer-serve", "model.sinfer", "--devices", "0,1", "--data-parallel", "--enable-sleep-mode",
              "--model", "x=m.sinfer,device=2"}}) {
        bool rejected = false;
        try { (void)parse(invalid); } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid --data-parallel configuration was accepted");
    }
    failures += check(parse({"sinfer-serve", "model.sinfer", "--devices", "0,1", "--data-parallel",
                             "--enable-sleep-mode"}).data_parallel,
                      "--data-parallel with sleep mode and no extras was refused");
    for (bool enabled : {false, true}) {
        for (bool startup_adapter : {false, true}) {
            auto primary = defaults;
            primary.enable_lora = enabled;
            primary.max_loras = 4;
            primary.max_lora_rank = 16;
            primary.lora_modules = {{"primary-adapter", "/primary"}};
            ServeOptions::ExtraModel extra;
            extra.name = "extra";
            extra.artifact_path = "extra.sinfer";
            if (startup_adapter) { extra.lora = {{"extra-adapter", "/extra"}}; }
            const auto derived = extra_model_options(primary, extra);
            failures += check(derived.enable_lora == (enabled || startup_adapter),
                              "extra model discarded inherited LoRA capability");
            failures += check(derived.max_loras == 4 && derived.max_lora_rank == 16 &&
                              derived.lora_modules.size() == extra.lora.size(),
                              "extra model must inherit capacity without primary adapter weights");
        }
    }
    for (const auto* invalid : {"x=m.sinfer,devices=1:1", "x=m.sinfer,devices=1:",
                               "x=m.sinfer,device=-1", "x=m.sinfer,device=0,devices=1:2"}) {
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", "--model", invalid}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid extra-model GPU placement was accepted");
    }

    // --kv-admission (DESIGN-kv-admission.md): on demand by default, reserve on request.
    failures += check(defaults.kv_admission.mode == sinfer::KvAdmission::OnDemand &&
                          defaults.kv_admission.headroom_tokens == 256 &&
                          defaults.kv_admission.watermark == 0.01F,
                      "KV admission defaults are not ondemand / 256 / 0.01");
    {
        const ServeOptions kv = parse({"sinfer-serve", "model.sinfer", "--kv-admission", "reserve",
                                       "--kv-admission-headroom", "1024", "--kv-admission-watermark",
                                       "0.05"});
        failures += check(kv.kv_admission.mode == sinfer::KvAdmission::Reserve &&
                              kv.kv_admission.headroom_tokens == 1024 &&
                              kv.kv_admission.watermark == 0.05F,
                          "--kv-admission options did not reach serving options");
        failures += check(parse({"sinfer-serve", "model.sinfer", "--kv-admission", "ondemand"})
                                  .kv_admission.mode == sinfer::KvAdmission::OnDemand,
                          "--kv-admission ondemand not parsed");
        // Only an explicit ondemand opts a DSpark engine in; the default and reserve do not.
        failures += check(!defaults.kv_admission.explicit_on_demand && !kv.kv_admission.explicit_on_demand &&
                              parse({"sinfer-serve", "model.sinfer", "--kv-admission", "ondemand"})
                                  .kv_admission.explicit_on_demand &&
                              !parse({"sinfer-serve", "model.sinfer", "--kv-admission", "ondemand", "--kv-admission",
                                      "reserve"})
                                   .kv_admission.explicit_on_demand,
                          "explicit_on_demand does not follow the --kv-admission flag");
        for (auto args : {std::vector<std::string>{"sinfer-serve", "model.sinfer", "--kv-admission", "lazy"},
                          std::vector<std::string>{"sinfer-serve", "model.sinfer", "--kv-admission-watermark", "0.9"}}) {
            bool rejected = false;
            try { (void)parse(args); } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "an invalid --kv-admission option was accepted");
        }
    }

    const auto wide = parse({"sinfer-serve", "model.sinfer", "--max-num-seqs", "513",
                             "--model", "extra=other.sinfer,max-num-seqs=257"});
    failures += check(wide.max_concurrency == 513 && wide.extra_models.size() == 1 &&
                          wide.extra_models[0].max_num_seqs == 257,
                      "concurrency above 128 was rejected or truncated");

    const ServeOptions configured = parse({"sinfer-serve",
                                           "model.sinfer",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--max-num-seqs",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--max-model-len",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--preserve-thinking",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures +=
        check(configured.preserve_thinking, "--preserve-thinking did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-num-seqs did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == sinfer::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    const ServeOptions sampling =
        parse({"sinfer-serve", "model.sinfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "40", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 40 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");

    GenerationRequest request;
    request.max_tokens = 1;
    sinfer::PromptCapabilities prompt_capabilities;
    prompt_capabilities.enable_thinking = true;
    failures += check(to_request_options(request, defaults).execution.allow_prefix_reuse,
                      "default server policy did not reach Engine options");
    failures += check(!to_request_options(request, configured).execution.allow_prefix_reuse,
                      "disabled server policy did not reach Engine options");
    const sinfer::RequestOptions inherited_sampling = to_request_options(request, sampling);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling).execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    failures +=
        check(resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "server preserve-thinking default was not resolved");
    {
        // No flag: the template's own default. A flag overrides it, a request overrides both.
        failures += check(!defaults.enable_thinking, "the server should not fix a thinking default");
        sinfer::PromptCapabilities opt_in = prompt_capabilities;
        opt_in.thinking_by_default        = false;
        GenerationRequest plain;
        plain.max_tokens = 1;
        failures += check(!resolve_prompt_semantics(plain, defaults, opt_in).enable_thinking &&
                              resolve_prompt_semantics(plain, defaults, prompt_capabilities).enable_thinking,
                          "the template's default thinking mode was not kept");
        const auto on  = parse({"sinfer-serve", "model.sinfer", "--thinking"});
        const auto off = parse({"sinfer-serve", "model.sinfer", "--no-thinking"});
        failures += check(resolve_prompt_semantics(plain, on, opt_in).enable_thinking &&
                              !resolve_prompt_semantics(plain, off, prompt_capabilities).enable_thinking,
                          "--thinking / --no-thinking did not override the template's default");
        plain.enable_thinking = true;
        failures += check(resolve_prompt_semantics(plain, off, opt_in).enable_thinking,
                          "a request's enable_thinking did not win over --no-thinking");
    }
    {
        // --reasoning-effort: the effort of a thinking request that names none; a request's own effort wins, a
        // request that turns thinking off gets none, and the template's default holds without the flag.
        sinfer::PromptCapabilities qwen4 = prompt_capabilities;
        qwen4.thinking_by_default        = true;
        qwen4.reasoning_effort = sinfer::ReasoningEffortCapabilities{
            .low = true, .high = true, .xhigh = true, .default_effort = sinfer::ReasoningEffort::High};
        failures += check(!defaults.reasoning_effort, "the server should not fix a reasoning effort");
        const auto xhigh = parse({"sinfer-serve", "model.sinfer", "--reasoning-effort", "xhigh"});
        failures += check(xhigh.reasoning_effort == sinfer::ReasoningEffort::XHigh, "--reasoning-effort was not parsed");
        GenerationRequest plain;
        plain.max_tokens = 1;
        failures += check(!resolve_prompt_semantics(plain, defaults, qwen4).reasoning_effort,
                          "without --reasoning-effort a request was given an effort");
        failures += check(resolve_prompt_semantics(plain, xhigh, qwen4).reasoning_effort == sinfer::ReasoningEffort::XHigh,
                          "--reasoning-effort did not reach a request that names no effort");
        GenerationRequest asked = plain;
        asked.reasoning_effort  = RequestedReasoningEffort::Low;
        failures += check(resolve_prompt_semantics(asked, xhigh, qwen4).reasoning_effort == sinfer::ReasoningEffort::Low,
                          "a request's reasoning_effort did not win over --reasoning-effort");
        GenerationRequest off = plain;
        off.enable_thinking   = false;
        const auto off_semantics = resolve_prompt_semantics(off, xhigh, qwen4);
        failures += check(!off_semantics.enable_thinking && !off_semantics.reasoning_effort,
                          "a request that turns thinking off was given --reasoning-effort");
        GenerationRequest none = plain;
        none.reasoning_effort  = RequestedReasoningEffort::None;
        failures += check(!resolve_prompt_semantics(none, xhigh, qwen4).reasoning_effort,
                          "reasoning_effort none was given --reasoning-effort");
        bool rejected = false;
        try {
            (void)parse({"sinfer-serve", "model.sinfer", "--reasoning-effort", "huge"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--reasoning-effort accepted an unknown effort");
        rejected = false;
        try {
            (void)parse({"sinfer-serve", "model.sinfer", "--reasoning-effort", "xhigh", "--no-thinking"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--reasoning-effort was accepted with --no-thinking");
        failures += check(serve_usage_text("sinfer-serve").find("--reasoning-effort") != std::string::npos,
                          "serve help omits --reasoning-effort");
    }
    request.preserve_thinking = false;
    failures +=
        check(!resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "request preserve-thinking override did not win");

    failures +=
        check(serve_usage_text("sinfer-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    {
        // --batch-invariant is opt-in, and pins what it cannot keep invariant: captured graphs
        // (bucket-padded prompt chunks) and prefix reuse (state another request left behind).
        failures += check(!defaults.batch_invariant, "batch invariance should be opt-in");
        const auto invariant = parse({"sinfer-serve", "model.sinfer", "--batch-invariant"});
        failures += check(invariant.batch_invariant, "--batch-invariant was not parsed");
        failures += check(!invariant.use_cuda_graph, "--batch-invariant kept CUDA graphs");
        failures += check(!invariant.allow_prefix_reuse, "--batch-invariant kept prefix reuse");
        bool rejected = false;
        try {
            (void)parse({"sinfer-serve", "model.sinfer", "--batch-invariant", "--spec", "mtp",
                         "--draft-tokens", "3"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--batch-invariant accepted speculative decoding");
        failures +=
            check(serve_usage_text("sinfer-serve").find("--batch-invariant") != std::string::npos,
                  "serve help omits --batch-invariant");
    }
    failures +=
        check(serve_usage_text("sinfer-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures += check(serve_usage_text("sinfer-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("sinfer-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("sinfer-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("sinfer-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures +=
        check(serve_usage_text("sinfer-serve").find("supplied model argument") != std::string::npos,
              "serve help omits the model argument default");

    const ServeOptions inherited =
        parse({"sinfer-serve", "model.sinfer", "--max-model-len", "16384"});
    failures += check(inherited.kv_capacity.mode == sinfer::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-model-len");

    const ServeOptions automatic = parse({"sinfer-serve", "model.sinfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == sinfer::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              sinfer::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions logged = parse({"sinfer-serve", "model.sinfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("sinfer-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    // --decision-temperature: the decisions endpoint's calibration, a finite T > 0 kept as the
    // double that was typed, defaulting to 1 (the model's own distribution).
    failures += check(defaults.decision_temperature == kDecisionDefaultTemperature &&
                          defaults.decision_temperature == 1.0,
                      "decisions are calibrated by default");
    const ServeOptions calibrated =
        parse({"sinfer-serve", "model.sinfer", "--decision-temperature", "2.5"});
    failures += check(calibrated.decision_temperature == 2.5,
                      "--decision-temperature did not reach serving options");
    failures += check(parse({"sinfer-serve", "model.sinfer", "--decision-temperature", "0.3"})
                              .decision_temperature == 0.3,
                      "--decision-temperature was not kept at double precision");
    failures += check(parse({"sinfer-serve", "model.sinfer", "--decision-temperature", "1e-3"})
                                  .decision_temperature == 1e-3 &&
                              parse({"sinfer-serve", "model.sinfer", "--decision-temperature", "40"})
                                      .decision_temperature == 40.0,
                      "valid decision temperatures were refused");
    for (const char* bad : {"0", "0.0", "-0", "-1", "-2.5", "nan", "NaN", "inf", "-inf", "infinity",
                            "1e999", "1e-400", "1e-310", "0x1p-1074", "", "abc", "2.5x", "2,5", " "}) {
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", "--decision-temperature", bad}); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { std::cerr << "--decision-temperature accepted '" << bad << "'\n"; }
        failures += check(rejected, "an invalid --decision-temperature was accepted");
    }
    {
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", "--decision-temperature"}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--decision-temperature without a value was accepted");
    }
    // Server-wide: models added with --model answer decisions at the same temperature.
    const ServeOptions calibrated_multi = parse({"sinfer-serve", "model.sinfer", "--decision-temperature",
                                                 "2.5", "--model", "other=other.sinfer"});
    failures += check(extra_model_options(calibrated_multi, calibrated_multi.extra_models.front())
                              .decision_temperature == 2.5,
                      "an extra model did not inherit --decision-temperature");
    // It is not a sampling option: generation requests resolve exactly as without it.
    GenerationRequest generation;
    generation.max_tokens = 1;
    failures += check(to_request_options(generation, calibrated).execution.sampling.temperature ==
                              to_request_options(generation, defaults).execution.sampling.temperature &&
                          !calibrated.sampling_overrides.temperature && !calibrated.greedy,
                      "--decision-temperature changed generation sampling");
    failures += check(serve_usage_text("sinfer-serve").find("--decision-temperature") != std::string::npos,
                      "serve help omits --decision-temperature");

    // --decision-attempts: how many times a decisions request runs while its option logits come
    // out non-finite. Three by default; 1..16; an extra model inherits it.
    failures += check(defaults.decision_attempts == 3, "decisions are not tried three times by default");
    failures += check(parse({"sinfer-serve", "model.sinfer", "--decision-attempts", "1"}).decision_attempts == 1 &&
                          parse({"sinfer-serve", "model.sinfer", "--decision-attempts", "16"}).decision_attempts == 16,
                      "valid --decision-attempts were refused");
    for (const char* bad : {"0", "17", "-1", "", "abc", "3x", " "}) {
        bool rejected = false;
        try { (void)parse({"sinfer-serve", "model.sinfer", "--decision-attempts", bad}); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) { std::cerr << "--decision-attempts accepted '" << bad << "'\n"; }
        failures += check(rejected, "an invalid --decision-attempts was accepted");
    }
    const ServeOptions attempts_multi = parse({"sinfer-serve", "model.sinfer", "--decision-attempts", "5",
                                               "--model", "other=other.sinfer"});
    failures += check(extra_model_options(attempts_multi, attempts_multi.extra_models.front())
                              .decision_attempts == 5,
                      "an extra model did not inherit --decision-attempts");
    failures += check(serve_usage_text("sinfer-serve").find("--decision-attempts") != std::string::npos,
                      "serve help omits --decision-attempts");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
