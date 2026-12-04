#include "options.h"
#include "product/load_progress/load_progress.h"
#include "product/cuda_visibility/cuda_visibility.h"
#include "product/prompt_input/prompt_input.h"

#include "api/engine.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;

std::string format_seconds(double seconds) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(3) << seconds << " s";
    return output.str();
}

std::string format_rate(double tokens, double seconds) {
    if (tokens <= 0.0 || seconds <= 0.0) { return "n/a"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << tokens / seconds << " tok/s";
    return output.str();
}

std::string format_percent(std::uint64_t numerator, std::uint64_t denominator) {
    if (denominator == 0) { return "n/a"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2)
           << 100.0 * static_cast<double>(numerator) / static_cast<double>(denominator) << '%';
    return output.str();
}

std::string format_bytes(std::uint64_t bytes) {
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * kKiB;
    constexpr double kGiB = 1024.0 * kMiB;
    std::ostringstream output;
    output << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<std::uint64_t>(kGiB)) {
        output << static_cast<double>(bytes) / kGiB << " GiB";
    } else if (bytes >= static_cast<std::uint64_t>(kMiB)) {
        output << static_cast<double>(bytes) / kMiB << " MiB";
    } else if (bytes >= static_cast<std::uint64_t>(kKiB)) {
        output << static_cast<double>(bytes) / kKiB << " KiB";
    } else {
        output << bytes << " B";
    }
    return output.str();
}

std::string format_arena_used(const sinfer::ArenaMemorySummary& arena) {
    return format_bytes(arena.used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_arena_peak(const sinfer::ArenaMemorySummary& arena) {
    return format_bytes(arena.peak_used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_sampling(const sinfer::ResolvedSamplingParameters& sampling) {
    if (sampling.temperature <= 0.0F) { return "greedy (temperature 0)"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << "temp=" << sampling.temperature
           << " top_p=" << sampling.top_p << " top_k=" << sampling.top_k
           << " min_p=" << sampling.min_p << " presence=" << sampling.presence_penalty
           << " freq=" << sampling.frequency_penalty << " seed=" << sampling.seed;
    return output.str();
}

std::string format_finish(sinfer::FinishReason reason) {
    switch (reason) {
    case sinfer::FinishReason::None:
        return "none";
    case sinfer::FinishReason::OutputLimit:
        return "output-limit";
    case sinfer::FinishReason::ContextCapacity:
        return "context-capacity";
    case sinfer::FinishReason::StopToken:
        return "stop-token";
    case sinfer::FinishReason::StopString:
        return "stop-string";
    case sinfer::FinishReason::Cancelled:
        return "cancelled";
    case sinfer::FinishReason::ThinkingGuard:
        return "thinking-guard";
    }
    return "unknown";
}

std::string format_kv_cache(sinfer::KvCacheStorage storage) {
    switch (storage) {
    case sinfer::KvCacheStorage::BFloat16: return "bf16";
    case sinfer::KvCacheStorage::Fp8E4M3: return "fp8-e4m3";
    case sinfer::KvCacheStorage::Int8Group64: return "int8-group64";
    case sinfer::KvCacheStorage::Fp4E2M1: return "fp4-e2m1";
    default: return "auto";
    }
}

std::string format_kv_capacity_mode(sinfer::KvCapacityMode mode) {
    return mode == sinfer::KvCapacityMode::Automatic ? "auto" : "explicit";
}

void print_stage(std::string_view group, std::string_view detail, double seconds) {
    std::cerr << std::left << std::setw(12) << group << std::setw(26) << detail << std::right
              << std::setw(12) << format_seconds(seconds) << '\n';
}

void print_metric(std::string_view label, std::string_view value) {
    std::cerr << std::left << std::setw(12) << "summary" << std::setw(26) << label << value << '\n';
}

class StreamingSink final : public sinfer::OutputSink {
public:
    void publish(sinfer::OutputDelta delta) override {
        std::ostream& output =
            delta.channel == sinfer::OutputChannel::Reasoning ? std::cerr : std::cout;
        output << delta.text;
        output.flush();
        if (delta.channel == sinfer::OutputChannel::Reasoning) {
            reasoning_seen_ = reasoning_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { reasoning_ends_in_newline_ = delta.text.back() == '\n'; }
        } else {
            content_seen_ = content_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { content_ends_in_newline_ = delta.text.back() == '\n'; }
        }
    }

    void finish_streams() const {
        if (!content_seen_ || !content_ends_in_newline_) { std::cout << '\n'; }
        std::cout.flush();
        if (reasoning_seen_ && !reasoning_ends_in_newline_) { std::cerr << '\n'; }
    }

private:
    bool content_seen_              = false;
    bool content_ends_in_newline_   = false;
    bool reasoning_seen_            = false;
    bool reasoning_ends_in_newline_ = false;
};

void print_load_summary(const sinfer::LoadSummary& load, double wall_seconds) {
    print_stage("load", "engine construction", wall_seconds);
    print_stage("load", "artifact/materialize", load.load_seconds);
    print_stage("load", "host to device", load.upload_seconds);
    print_metric("target", load.target);
    print_metric("weights", load.weights_id);
    print_metric("artifact file read", format_bytes(load.artifact_bytes_read));
    print_metric("weight H2D", format_bytes(load.host_to_device_bytes));
    print_metric("pinned staging peak", format_bytes(load.peak_staging_bytes));
    print_metric("tensors/resources",
                 std::to_string(load.tensor_count) + " / " + std::to_string(load.resource_count));
}

void print_generation_summary(const sinfer::GenerationResult& result,
                              const sinfer::ResolvedSamplingParameters& sampling,
                              const sinfer::MemorySummary& memory) {
    print_stage("prepare", "render/preprocess", result.timings.prepare_seconds);
    print_stage("generate", "vision", result.timings.vision_seconds);
    print_stage("generate", "text prefill", result.timings.prefill_seconds);
    print_stage("generate", "decode", result.timings.decode_seconds);
    print_stage("generate", "total", result.timings.total_seconds);

    const std::size_t generated = result.generated_token_ids.size();
    const std::size_t decoded   = generated == 0 ? 0 : generated - 1;
    const double model_seconds  = result.timings.vision_seconds + result.timings.prefill_seconds +
                                 result.timings.decode_seconds;
    print_metric("sampling", format_sampling(sampling));
    print_metric("finish reason", format_finish(result.finish_reason));
    print_metric("prompt tokens", std::to_string(result.prompt.prompt_tokens));
    print_metric("reused prompt tokens", std::to_string(result.reused_prompt_tokens));
    print_metric("generated tokens", std::to_string(generated));
    print_metric("model elapsed", format_seconds(model_seconds));
    print_metric("prefill speed", format_rate(static_cast<double>(result.prompt.prompt_tokens),
                                              result.timings.prefill_seconds));
    print_metric("decode speed",
                 format_rate(static_cast<double>(decoded), result.timings.decode_seconds));
    print_metric("throughput (overall)",
                 format_rate(static_cast<double>(generated), model_seconds));

    const std::uint64_t reserved = static_cast<std::uint64_t>(memory.weights.capacity_bytes) +
                                   memory.runtime_reservation_bytes;
    print_metric("device", std::to_string(memory.device));
    print_metric("max context", std::to_string(memory.max_context));
    print_metric("KV capacity policy", format_kv_capacity_mode(memory.kv_capacity_mode));
    print_metric("KV capacity", std::to_string(memory.kv_capacity));
    print_metric("KV page groups", std::to_string(memory.kv_capacity_page_groups) + " / " +
                                       std::to_string(memory.kv_capacity_max_page_groups));
    print_metric("gpu weights used", format_arena_used(memory.weights));
    print_metric("gpu sequence used", format_arena_used(memory.sequence));
    print_metric("kv cache dtype", format_kv_cache(memory.kv_cache));
    print_metric("kv cache payload", format_bytes(memory.kv_payload_bytes));
    print_metric("gpu workspace peak", format_arena_peak(memory.workspace));
    print_metric("runtime reservation", format_bytes(memory.runtime_reservation_bytes));
    print_metric("free after weights", format_bytes(memory.available_after_weights_bytes));
    print_metric("free after startup", format_bytes(memory.available_after_startup_bytes));
    print_metric("KV capacity headroom", format_bytes(memory.kv_capacity_headroom_bytes));
    print_metric("planned slack", format_bytes(memory.planned_slack_bytes));
    print_metric("CUDA Graph memory", format_bytes(memory.cuda_graph_observed_bytes) + " / " +
                                          format_bytes(memory.cuda_graph_allowance_bytes));
    print_metric("planned device total", format_bytes(reserved));

    const sinfer::SpeculativeStats& speculative = result.speculative;
    if (speculative.enabled) {
        const std::string backend =
            speculative.backend == sinfer::SpeculativeBackend::DFlash ? "dflash" : "mtp";
        print_metric(backend + " draft window", std::to_string(speculative.draft_window));
        print_metric(backend + " rounds", std::to_string(speculative.rounds));
        print_metric(backend + " fallback steps", std::to_string(speculative.fallback_steps));
        print_metric(backend + " drafted tokens", std::to_string(speculative.drafted_tokens));
        print_metric(backend + " accepted tokens", std::to_string(speculative.accepted_tokens));
        print_metric(backend + " acceptance rate",
                     format_percent(speculative.accepted_tokens, speculative.drafted_tokens));
        if (speculative.rounds != 0) {
            std::ostringstream length;
            length << std::fixed << std::setprecision(2)
                   << 1.0 + static_cast<double>(speculative.accepted_tokens) /
                                static_cast<double>(speculative.rounds)
                   << " tok/round";
            print_metric(backend + " acceptance length", length.str());
        }
        if (!speculative.accepted_per_position.empty()) {
            std::ostringstream positions;
            for (std::size_t i = 0; i < speculative.accepted_per_position.size(); ++i) {
                if (i != 0) { positions << ','; }
                positions << speculative.accepted_per_position[i];
            }
            print_metric(backend + " accepted by pos", positions.str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const sinfer::cli::Options cli = sinfer::cli::parse_options(argc, argv);
        if (cli.help_requested) {
            std::cout << sinfer::cli::usage_text(argv[0]);
            return 0;
        }

        sinfer::PromptInput input =
            cli.messages_path.empty()
                ? sinfer::product::prompt_from_text(cli.prompt, cli.enable_thinking)
                : sinfer::product::prompt_from_messages(cli.messages_path, cli.enable_thinking,
                                                        cli.enable_vision);
        input.options.reasoning_effort = cli.reasoning_effort;

        sinfer::RequestOptions request;
        request.execution.sampling                = cli.sampling;
        request.execution.requested_output_tokens = cli.max_new;
        request.stop.token_ids                    = cli.stop_token_ids;
        request.stop.strings                      = cli.stop_strings;
        request.output.raw                        = cli.raw_output;

        std::cerr << "phase       detail                      elapsed/progress\n";
        sinfer::product::LoadProgressRenderer load_progress(
            std::cerr, sinfer::product::stderr_load_progress_options());
        sinfer::EngineOptions engine_options;
        engine_options.artifact_path  = cli.artifact_path;
        engine_options.device         = cli.device;
        engine_options.devices        = cli.devices;
        // Before the first CUDA call: the process sees only the cards it was given.
        if (const std::string narrowed = sinfer::product::narrow_cuda_visible_devices(
                engine_options.device, engine_options.devices);
            !narrowed.empty()) {
            std::cerr << narrowed << '\n';
        }
        engine_options.max_context    = cli.max_context;
        engine_options.kv_capacity    = cli.kv_capacity;
        engine_options.host_moe_layers = cli.host_moe_layers;
        engine_options.gpu_layers     = cli.gpu_layers;
        engine_options.offload_vision = cli.offload_vision;
        engine_options.offload_embeddings = cli.offload_embeddings;
        engine_options.offload_output_head = cli.offload_output_head;
        engine_options.expert_slots   = cli.expert_slots;
        engine_options.host_expert_bank    = cli.host_expert_bank;
        engine_options.cpu_moe_share  = cli.cpu_moe_share;
        engine_options.cpu_moe_min_tokens = cli.cpu_moe_min_tokens;
        engine_options.cpu_moe_prefill_share = cli.cpu_moe_prefill_share;
        engine_options.prefill_chunk  = cli.prefill_chunk;
        engine_options.kv_cache       = cli.kv_cache;
        engine_options.speculative    = cli.speculative;
        engine_options.enable_vision  = cli.enable_vision;
        engine_options.use_cuda_graph = cli.use_cuda_graph;
        engine_options.load_progress  = load_progress.callback();

        const auto load_started = Clock::now();
        sinfer::Engine engine(std::move(engine_options));
        const double load_wall = std::chrono::duration<double>(Clock::now() - load_started).count();
        print_load_summary(engine.load_summary(), load_wall);
        engine.reset_memory_peaks();

        // What this artifact's template accepts, asked of the artifact. Refusing here
        // names the alternatives; the request path would otherwise fail deeper, with
        // a message that could not list them.
        if (cli.reasoning_effort) {
            const sinfer::PromptCapabilities capabilities = engine.prompt_capabilities();
            if (!capabilities.reasoning_effort.supports(*cli.reasoning_effort)) {
                std::string accepted;
                for (const sinfer::ReasoningEffort effort : sinfer::kReasoningEfforts) {
                    if (!capabilities.reasoning_effort.supports(effort)) { continue; }
                    if (!accepted.empty()) { accepted += ", "; }
                    accepted += sinfer::reasoning_effort_name(effort);
                }
                throw std::invalid_argument(
                    "--reasoning-effort " +
                    std::string(sinfer::reasoning_effort_name(*cli.reasoning_effort)) +
                    ": this artifact's chat template " +
                    (accepted.empty() ? "chooses no reasoning effort" : "accepts " + accepted));
            }
        }

        // surogate vendor patch (PATCHES.md #20): a discarded warmup request
        // absorbs one-time lazy work (FP8 plane derivation) so the measured
        // request reflects steady serving state.
        if (cli.prefill_warmup) {
            // Warm the actual workload, whose prompt already obeys this model's context.
            sinfer::PromptInput warm_input = input;
            sinfer::RequestOptions warm_request;
            warm_request.execution.requested_output_tokens = 1;
            warm_request.execution.allow_prefix_reuse      = false;
            sinfer::GenerationHandle warm_generation =
                engine.submit(engine.prepare(std::move(warm_input)), std::move(warm_request));
            (void)warm_generation.wait(nullptr);
            engine.reset_memory_peaks();
            request.execution.allow_prefix_reuse = false;
        }

        sinfer::PreparedPrompt prompt = engine.prepare(std::move(input));

        StreamingSink sink;
        sinfer::GenerationHandle generation = engine.submit(std::move(prompt), std::move(request));
        const sinfer::ResolvedSamplingParameters sampling = generation.resolved_sampling();
        const sinfer::GenerationResult result             = generation.wait(&sink);
        sink.finish_streams();

        if (cli.print_token_ids) {
            std::cerr << std::left << std::setw(12) << "tokens" << std::setw(26) << "generated ids";
            for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
                if (i != 0) { std::cerr << ' '; }
                std::cerr << result.generated_token_ids[i];
            }
            std::cerr << '\n';
        }
        print_generation_summary(result, sampling, engine.memory_summary());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        std::cerr << sinfer::cli::usage_text(argv[0]);
        return 1;
    }
}
