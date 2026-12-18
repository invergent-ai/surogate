#pragma once
#include "api/shared_weights.h"
#include "core/limits.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <unordered_map>

namespace sinfer {

namespace ops {
class EngineOpsContext;
} // namespace ops

using TokenId = std::int32_t;

// Request lanes use signed 32-bit indices in device state. Storage is sized by the
// configured concurrency; GPU rounds have their own bounded batch capacity.
inline constexpr std::uint32_t kMaximumConcurrency = 0x7FFFFFFFU;

[[nodiscard]] constexpr std::uint32_t decode_batch_capacity(std::uint32_t active_sequences) noexcept {
    return active_sequences < static_cast<std::uint32_t>(kMaximumBatchColumns)
               ? active_sequences : static_cast<std::uint32_t>(kMaximumBatchColumns);
}
// Aggregate encoded image/video payload retained by one prompt, independent of item count.
inline constexpr std::size_t kMaximumPromptMediaBytes = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes  = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes   = 2ULL << 30;

enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Int8Group64,
    Fp8E4M3,
    /// The model's own FP4 K/V, packed: E2M1 codes and one E4M3 scale per 16 values in a row of
    /// D/2 + D/16 bytes (ops/kernel/gqa_attention_kv_fp4.cuh). Only for a checkpoint that reads its
    /// K/V after the FP4 round trip (geometry.kv_fp4_round_trip): its values are FP4 already, so
    /// the packed rows hold them exactly and attention computes what it computes over BF16 storage
    /// of them, at 0.28x the bytes. Never chosen by Auto.
    Fp4E2M1,
    /// Resolved per target once its geometry is known: BFloat16 where every layer is
    /// attention, Fp8E4M3 where linear-attention layers carry the stack. Measured on the
    /// perplexity gate (2026-09-04): e4m3's three mantissa bits put ~2 % of noise on every
    /// K and V, which a pure-attention Qwen3-0.6B pays as +1.5 % (Q4_K_M) and +2.6 %
    /// (IQ4_XS) of perplexity against llama.cpp's f16 cache -- both rows match llama.cpp
    /// once the cache is BF16 -- while a 3:1 GDN stack pays 0.4 % (27B) to nothing (35B,
    /// 0.8B) and keeps the halved cache.
    ///
    /// On Hopper (sm_90) it is BFloat16 for every stack. Prompt attention there runs
    /// FlashAttention-3 over either cache, so they prefill alike, but the BF16 one decodes faster
    /// and the 80 GB card holds it. Qwen3.6-35B-A3B-FP8 on one H100 (2026-10-06): 38.6k against
    /// 38.3k prompt tok/s (2,048-token prompts, 32 users), one stream 283 against 263 tok/s, 64
    /// users 2,563 against 2,506, wikitext-2 perplexity 6.371 against 6.367.
    Auto,
};

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

inline constexpr std::size_t kDefaultKvCapacityHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;

struct KvCapacityPolicy {
    KvCapacityMode mode                  = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens        = 2048;
    std::size_t automatic_headroom_bytes = 0;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens, 0};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy
    automatic(std::size_t headroom_bytes = kDefaultKvCapacityHeadroomBytes) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0, headroom_bytes};
    }
};

/// How a request's KV pages are committed (--kv-admission).
///
/// Reserve commits prompt + max_tokens at admission, so a request never needs a page it was not
/// promised; with an agentic default of 262,144 output tokens that is the whole context per
/// request, and a replica runs one request at a time. OnDemand commits the prompt and a small
/// headroom, grows each sequence a round at a time, and when the pool runs short preempts the
/// running request that arrived last and recomputes it later (DESIGN-kv-admission.md).
enum class KvAdmission : std::uint8_t {
    Reserve,
    OnDemand,
};

struct KvAdmissionOptions {
    KvAdmission mode               = KvAdmission::OnDemand;
    /// Set only by an explicit --kv-admission ondemand. A DSpark engine stays on Reserve without it
    /// (window-bounded KV): its recompute has not been shown on every route. No other engine reads it.
    bool explicit_on_demand        = false;
    /// Decode tokens a request is entitled to beyond its prompt when it is admitted.
    std::uint32_t headroom_tokens  = 256;
    /// Fraction of the KV pool an admission leaves free while other requests run, so their
    /// growth does not preempt at once (vLLM's watermark).
    float watermark                = 0.01F;
};

enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
};

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
};

// A GPU round's lanes. DFlash rounds used to stop at eight, leaving the rest of the active
// requests for later rounds; on the Spark that held a 32-user Gemma 4 26B-A4B to 8 verifying
// lanes a round, 18.4 tokens/s a user against vLLM's 34.0 with the same drafter (2026-10-11).
// `SUROGATE_SERVE_DFLASH_MAX_LANES` restores a cap.
[[nodiscard]] inline std::uint32_t decode_batch_capacity(
    std::uint32_t active_sequences, SpeculativeBackend backend) noexcept {
    const auto capacity = decode_batch_capacity(active_sequences);
    if (backend != SpeculativeBackend::DFlash) { return capacity; }
    static const std::uint32_t cap = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_DFLASH_MAX_LANES");
        const long value = raw == nullptr ? 0 : std::strtol(raw, nullptr, 10);
        return value > 0 ? static_cast<std::uint32_t>(value) : 0U;
    }();
    return cap > 0 && capacity > cap ? cap : capacity;
}

/// `SpeculativeOptions::max_lanes` meaning "verify at any width".
inline constexpr std::uint32_t kSpeculateAtAnyWidth = 0xFFFFFFFFu;
/// The width a round may reach and still verify drafts, when the run does not say. A verify
/// puts the draft window plus one columns per lane through every mixture layer, and each
/// column routes to its own experts: on a placement bound by expert bytes the head pays only
/// while the batch is narrow. Measured on GLM-5.3-Flash over eight cards (2026-09-07): +23 %
/// at one lane, break-even at two on the board's salted prompts, -47 % at sixteen. One lane,
/// then: the round where the head pays, and the only width at which two verifying flights can
/// never be in flight together on a pipeline.
inline constexpr std::uint32_t kDefaultSpeculationLanes = 1;
/// The default for a GPU of compute capability `sm`. On a DGX Spark (GB10, sm_121) decode is
/// bound by its 222 GiB/s of shared memory well past sixteen lanes, so a verify column costs
/// little and the head pays at every width. Measured there on real text (distinct passages,
/// 52-54% of drafts accepted, 2.6 tokens a round; 2026-10-09), against no MTP: the 35B-A3B
/// gained 27% at eight lanes and 18% at sixteen verifying at any width, and lost 2% and 12%
/// with one lane; Qwen3.8-Flash-Next gained 57% and 19%.
[[nodiscard]] constexpr std::uint32_t default_speculation_lanes(int sm) noexcept {
    return sm == 121 ? kSpeculateAtAnyWidth : kDefaultSpeculationLanes;
}

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    std::uint32_t draft_tokens = 0;
    ProposalHead proposal_head = ProposalHead::Full;
    /// Whether the run chose `proposal_head` (--lm-head-draft or --full-head-draft). An MTP run
    /// that did not drafts with the artifact's shortlist head when it carries one.
    bool proposal_head_explicit = false;
    /// Widest round (decode lanes in flight) that still verifies drafts; wider rounds run the
    /// head's narrow round -- one column per lane through the trunk, the head aligned and
    /// proposing as usual -- so a draft head never costs a throughput-bound batch. 0 takes
    /// `default_speculation_lanes()`; `kSpeculateAtAnyWidth` verifies always.
    std::uint32_t max_lanes = 0;
    /// Learn DFlash draft length from measured throughput; draft_tokens is the ceiling.
    bool adaptive = false;
};

struct LoadProgress {
    std::function<void(std::string_view phase, std::uint64_t done, std::uint64_t total)> callback;
};

struct EngineOptions {
    std::filesystem::path artifact_path;
    std::vector<BorrowedTensor> borrowed_weights;
    int device                         = 0;
    // Pipeline parallelism (phase 3): more than one device splits the model into that many
    // layer-range stages, one per device in this order (the first is also `device`).
    std::vector<int> devices;
    // Pipeline parallelism (phase 3): this engine instance runs layers [pipeline_stage_first,
    // pipeline_stage_last) of the model (0/0 = the whole model); a stage after the first reads
    // the residual from `pipeline_import_pinned` (the previous stage's export buffer, sized
    // for `pipeline_boundary_columns` columns) and a stage before the last exports its own.
    int pipeline_stage_first           = 0;
    int pipeline_stage_last            = 0;
    const void* pipeline_import_pinned = nullptr;
    std::uint32_t pipeline_boundary_columns = 0;
    // Host expert pools per NUMA node (each device's stage uses the pool of its socket) instead
    // of one pool over every core; set by the pipeline constructor.
    bool cpu_moe_pool_per_socket       = false;
    // Placement probes size a candidate without allocating its expert cache.
    bool offload_planning_only         = false;
    std::uint32_t max_context          = 2048; // Exact logical ceiling of each request.
    // --rope-scaling: YaRN laid over the checkpoint's rotation (Hugging Face rope_type "yarn").
    // `factor` 0 keeps the checkpoint's own; `original_context` 0 means the checkpoint's
    // max_context, and the served context may then reach original_context * factor;
    // `attention_factor` 0 means 0.1 * ln(factor) + 1.
    struct RopeScaling {
        float factor                  = 0.0F;
        std::uint32_t original_context = 0;
        float beta_fast               = 32.0F;
        float beta_slow               = 1.0F;
        float attention_factor        = 0.0F;
    };
    RopeScaling rope_scaling;
    // --chat-template: a Jinja template that replaces the artifact's. Empty keeps the
    // artifact's, which is the only one whose agreement with tokenizer_config.json the
    // loader can check -- an override is the operator taking that responsibility.
    std::string chat_template_override;

    /// One adapted projection, decoded to BF16 on the host by the serve layer.
    /// The target's binding code matches these by (layer, module) and hands them
    /// to the device store keyed by the base weight they adapt; nothing below the
    /// target needs to know PEFT's naming.
    struct LoraModulePayload {
        std::int32_t slot    = 0;     ///< bank slot this adapter occupies
        std::int32_t layer   = -1;    ///< text layer index parsed from the module name
        std::string module;           ///< "q_proj", "o_proj", ...
        std::int32_t rank    = 0;
        std::int32_t in_dim  = 0;
        std::int32_t out_dim = 0;
        float scale          = 1.0F;  ///< PEFT alpha/r
        std::vector<std::uint16_t> a; ///< [rank, in_dim] BF16
        std::vector<std::uint16_t> b; ///< [out_dim, rank] BF16
        mutable std::unordered_map<const void*, std::shared_ptr<void>> prepared_replacements;
        std::vector<std::uint16_t> base_weight; ///< optional saved embedding/head matrix, BF16
        std::vector<float> magnitude; ///< DoRA output-channel magnitudes
        std::vector<float> bias; ///< saved base bias, replacing the original
        std::vector<float> lora_bias; ///< LoRA B bias, scaled like B @ A
    };
    std::vector<LoraModulePayload> lora_payloads;
    /// Decision adapters (`--decision-adapter name=path`): System 1.5 heads models served over the base by the targets
    /// that take them (inkling2: api/targets/inkling2/decision.h). A target that takes none refuses a non-empty list.
    std::vector<std::pair<std::string, std::string>> decision_adapters;
    /// Bank geometry: how many adapters may be resident at once and the widest
    /// rank any of them may have. Every bank is padded to these, so they fix the
    /// launch geometry the projection hooks and a captured graph both need.
    std::uint32_t lora_slots    = 0;
    std::uint32_t lora_max_rank = 0;
    /// The routed-expert banks' rank where a target sizes them apart (Inkling-2-Mini); 0 = lora_max_rank.
    std::uint32_t lora_max_expert_rank = 0;
    /// Prepare the adapter machinery even with no adapters named: banks are
    /// preallocated and the delta kernels captured, so adapters loaded later
    /// through the runtime endpoints work under the graphs recorded at startup.
    bool lora_enable = false;
    /// Route the long-lived device arenas through VMM-backed regions so the
    /// engine can sleep (release VRAM, addresses stable) and wake fast.
    bool sleep_enable = false;
    /// The engine's op-layer state home (owned by the Engine; internal). The
    /// executor's worker thread binds it so op planes and adapter banks resolve
    /// per engine, which is what lets several engines share one process.
    ops::EngineOpsContext* ops_context = nullptr;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    // Storage of the pinned host expert bank. Q4G32AM (4-bit affine groups requantised from
    // the artifact's W8 at load) is 59 % of the bytes and near-exact for Q4_K-derived experts,
    // but needs the expert slot cache (the zero-copy kernels read W8 only) — so Auto picks Q4
    // exactly when `expert_slots > 0` and W8 otherwise; an explicit choice always wins (an
    // explicit Q4 without the slot cache is refused).
    enum class HostExpertBank : std::uint8_t { Auto, W8, Q4 };
    HostExpertBank host_expert_bank    = HostExpertBank::Auto;
    // Experts of this many mixture layers live in pinned, device-mapped host memory instead of
    // on the card, and the kernels read them zero-copy over PCIe. A whole-model figure: each
    // pipeline stage offloads the mixture layers it runs, counting from the first. 0 keeps
    // every expert resident; a number at or above the layer count offloads all of them. This is
    // what lets a model far larger than the cards load at all, at PCIe speed -- distinct from
    // `cpu_moe_share`, which is about where the arithmetic runs rather than where the bytes
    // live. Targets without a host bank refuse it rather than ignoring it.
    /// `--host-moe-layers auto`: let the pipeline constructor decide, per stage, the fewest
    /// mixture layers that stage must move to host memory for the run's lanes to fit. A stage
    /// that already fits offloads nothing, which is the point -- offloading a layer that did
    /// not need to move costs PCIe on every token it serves and buys nothing.
    static constexpr std::uint32_t kHostMoeLayersAuto = 0xFFFFFFFEU;
    std::uint32_t host_moe_layers      = 0;
    // Layers whose weights stay on the card, counted from the first, as llama.cpp's `-ngl`
    // counts them. Every later layer is read from pinned host memory in its entirety --
    // attention and norms as well as any mixture -- so this is the coarse dial and
    // `host_moe_layers` the surgical one. 0 means what it has always meant: every layer
    // resident. A dense layer on the host crosses PCIe for every byte on every token, where an
    // offloaded mixture crosses only the experts a token routes to, so prefer the latter where
    // a model has one.
    static constexpr std::uint32_t kGpuLayersNone = 0xFFFFFFFEU;
    std::uint32_t gpu_layers           = 0;
    bool offload_vision = false;
    bool offload_embeddings = false;
    bool offload_output_head = false;

    [[nodiscard]] std::optional<std::uint32_t> resident_layer_limit() const noexcept {
        if (gpu_layers == 0 || gpu_layers == 0xFFFFFFFFU) { return std::nullopt; }
        return gpu_layers == kGpuLayersNone ? 0U : gpu_layers;
    }
    // Expert slot cache for targets that stream MoE experts from the host: number of device
    // expert slots (0 = size automatically from free memory). Targets without a
    // host bank ignore it.
    std::uint32_t expert_slots         = 0;
    // Fraction [0,1] of a round's missing experts computed on the host instead of fetched into
    // the slot cache (0 = everything is fetched; -1 = measure host vs PCIe rates at startup and
    // match them). Requires offloaded experts and a device slot cache.
    float cpu_moe_share                = 0.0F;
    // Rounds narrower than this many columns keep every miss on the GPU (the host round-trip
    // costs more than it saves); 0 = the target's default.
    std::uint32_t cpu_moe_min_tokens   = 0;
    // Fraction [0,1] of a *prefill* round's missing experts computed on the host (batched
    // kernel). -1 = default: no CPU share during prefill; 0 explicitly disables it.
    // Requires offloaded experts and a device slot cache.
    float cpu_moe_prefill_share        = -1.0F;
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 1024;
    KvAdmissionOptions kv_admission;

    // Auto: e4m3 where linear-attention layers carry the stack -- it halves the
    // cache for the same token count (measured exactly 2x capacity on the 27B) at
    // a few percent of throughput, and the headroom it returns is what keeps large
    // lane counts off the memory cliff -- and BF16 where every layer is attention,
    // where e4m3 costs 1.5-2.6 % of perplexity (see KvCacheStorage::Auto).
    KvCacheStorage kv_cache            = KvCacheStorage::Auto;
    // Full-attention layer indices kept at the model dtype when kv_cache is
    // quantized. Linear-attention layers hold no KV planes, so they are never
    // candidates and need not be listed.
    std::vector<std::uint32_t> kv_cache_skip_layers;
    // The Main KV pool's planes are demand-mapped (core/elastic_kv_region.h): the pool keeps
    // its planned size as a virtual span and only the pages in use, plus a small reserve,
    // hold physical memory. On by default: throughput parity with the arena pool, measured
    // (design/INFERENCE.md, 2026-09-02); false puts the planes back in the arena.
    bool elastic_kv                    = true;
    // With elastic_kv: the pool's physical cap is a guaranteed floor (one full-context request
    // under automatic sizing) and every page past it is admitted through a device-wide gate
    // on free memory, so co-resident engines share the device's idle KV.
    bool elastic_kv_overcommit         = false;
    // Window KV: set by the pipeline on each stage when its explicit kv_capacity is the shared
    // resolution of `--kv-capacity auto` (construct_pipeline). The stage then plans as under auto
    // where that matters -- an elastic window class (layouts_impl.h kv_window_elastic) -- which is
    // what the preflight that resolved the shared capacity assumed. False everywhere else.
    bool kv_capacity_resolved_automatically = false;
    // Everything this process may hold on each of its devices -- weights, cache, workspaces
    // and the CUDA context -- in bytes; 0 = the whole card. Automatic sizing (KV capacity,
    // context, expert slots) reads free memory within this budget, and the elastic KV cache,
    // which never maps past its cap, then keeps the process inside it. Shared by every engine
    // in the process on a device (--gpu-memory-limit-mib).
    std::size_t gpu_memory_limit_bytes = 0;
    // --prefix-cache-host-gb: the host prefix tier's budget per GPU (per data-parallel replica,
    // per pipeline stage). Set, a retained conversation the KV pool takes back under pressure is
    // kept in that much page-locked host memory (allocated at startup) instead of being dropped,
    // and comes back with a host-to-device copy; 0 keeps nothing on the host. Unset keeps the
    // 512 MiB archive of conversations whose lane another request took.
    std::optional<std::size_t> prefix_cache_host_bytes;
    SpeculativeOptions speculative;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    // Zero selects a bounded worker count from the detected host concurrency.
    std::uint32_t media_preprocess_threads = 0;
    std::uint32_t gemma_image_tokens = 0; // 0: artifact default; Gemma 4: 280, 560 or 1120
    bool enable_vision                     = false;
    bool use_cuda_graph                    = true;
    LoadProgress load_progress;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    float repetition_penalty = 1.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Public request-side overrides. std::nullopt means "use the model/mode default";
// explicit zero remains a real override (including temperature=0 for exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<float> repetition_penalty;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
    std::unordered_map<TokenId, float> logit_bias;
    /// Reply-phase sampler (off unless one of these is set): the tokens a request generates after
    /// its thought has closed -- the answer -- are drawn with these values instead of the four
    /// above; the thought itself is drawn exactly as without them (same values, same random
    /// stream). A reply field left unset takes the request's own resolved value of that field.
    /// A request whose output does not open with a thought (the prompt opens none and the model
    /// does not open one itself) draws every token with them.
    std::optional<float> reply_temperature;
    std::optional<std::int32_t> reply_top_k;
    std::optional<float> reply_top_p;
    std::optional<float> reply_min_p;

    [[nodiscard]] bool has_reply() const noexcept {
        return reply_temperature || reply_top_k || reply_top_p || reply_min_p;
    }
};

/// What a model's vocabulary says about where its thought ends (Frontend::reply_phase_vocabulary).
struct ReplyPhaseVocabulary {
    /// The model writes its thought's opening marker itself (Inkling-2, Gemma 4), rather than the prompt opening it.
    bool model_opens = false;
    /// The single token that closes a thought (Inkling-2: <|end_message|>; Qwen: </think>), when there is one and the
    /// reasoning is a span rather than a message channel.
    std::optional<TokenId> close;
    /// The single token that opens a thought the model writes itself (Inkling-2: <|content_thinking|>).
    std::optional<TokenId> open;
    /// Tokens an output may start with before it shows whether it thinks (Inkling-2: <|message_model|>).
    std::array<TokenId, 2> headers{-1, -1};
};

/// The answer-phase values of SamplingOverrides::reply_*, resolved (SamplingOverrides).
struct ReplySamplingParameters {
    float temperature  = 0.0F;
    std::int32_t top_k = 0;
    float top_p        = 1.0F;
    float min_p        = 0.0F;
};

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    /// Multiplicative penalty on already-seen tokens; 1 disables it.
    float repetition_penalty = 1.0F;
    std::uint64_t seed      = 0;
    std::unordered_map<TokenId, float> logit_bias;
    /// The reply-phase values (SamplingOverrides::reply_*), or none: every token drawn with the above.
    std::optional<ReplySamplingParameters> reply;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
    Tool,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

/// Ends a thought that runs away (FinishReason::ThinkingGuard): once it is `token_limit` tokens
/// long (0: no limit), and, with `loop`, once it goes round in circles (ThinkingLoopDetector).
/// The round that trips it is accepted whole; the caller then closes the thought itself and asks
/// for the answer. A thought that closes in the same round is not ended.
struct ThinkingGuard {
    std::uint32_t token_limit = 0;
    bool loop                 = false;

    [[nodiscard]] bool active() const noexcept { return token_limit != 0 || loop; }
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
    ThinkingGuard thinking_guard;
};

class CompiledTokenConstraint;
// An engine-local immutable GPU frontier, retained while the caller holds this key.
struct GpuPrefixKey {
    // Bound GPU state storage once, before the shared prefill starts.
    std::uint32_t state_slots = 1;
};

/// Queue places taken ahead of the submissions that will use them (Engine::reserve_submissions).
/// A submission that names it takes one of its places instead of asking the queue again, and gives
/// it back to the reservation, not to the queue, when it completes; the places go back to the queue
/// when the last reference to the reservation goes (the submissions hold one).
class SubmissionReservation {
public:
    virtual ~SubmissionReservation() = default;
    /// Takes one place; false when none is left (the submission then asks the queue).
    [[nodiscard]] virtual bool take() noexcept = 0;
    /// Returns a place taken with take().
    virtual void give_back() noexcept = 0;
    /// The queue the places are in: a reservation from another engine is ignored.
    [[nodiscard]] virtual const void* issuer() const noexcept = 0;
};

struct ExecutionOptions {
    /// Cumulative maximum across single-token reasoning spans, including their closing tokens.
    std::optional<std::uint32_t> thinking_token_budget;
    /// Empty means unconstrained output; otherwise a JSON Schema for the generated text.
    std::string json_schema;
    /// With json_schema and a prompt that opened a reasoning region: the reasoning stays the model's own, the
    /// schema constrains the answer after the model's close token, and the output is split into the two as
    /// for free text (vLLM's structured outputs under a reasoning parser). Otherwise -- false, a prompt that
    /// opens no region, or a model with no single close token -- the schema constrains the output from its
    /// first token, all of it answer text.
    bool json_after_reasoning = false;
    /// Native tool-call delimiters and argument schemas; mutually exclusive with json_schema.
    std::string structural_tag;
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    /// One-step readout for 1..256 candidate tokens; requires requested_output_tokens=1.
    /// Values are raw logits in this order, independent of sampling filters and penalties.
    std::vector<TokenId> next_token_candidates;
    /// Debug (SUROGATE_SERVE_DEBUG_FORCED_TOKENS=1 only): the output is exactly these tokens
    /// (runtime/contract/forced_tokens.h); empty for every other request.
    std::vector<TokenId> forced_token_ids;
    /// Publish the completed prefix for reuse by other lanes, subject to cache capacity.
    bool cache_prompt = false;
    std::shared_ptr<const GpuPrefixKey> gpu_prefix;
    std::shared_ptr<const GpuPrefixKey> save_gpu_prefix;
    /// Queue capacity this submission was given in advance, if any.
    std::shared_ptr<SubmissionReservation> reservation;
    /// Number of raw full-vocabulary alternatives to return, 0..20; -1 disables scoring.
    int prompt_logprobs = -1;
    int top_logprobs = -1;
    /// Rollout Routing Replay: return the MoE expert ids each token was routed through
    /// (GenerationResult::routed_experts). Needs an engine started with routing capture.
    bool capture_routing = false;
    /// Opaque namespace selected by the authenticated caller of the native API.
    std::string prefix_cache_scope;
    bool allow_prefix_reuse               = true;
    /// Bank slot of the LoRA adapter this request selected, -1 for the base
    /// model. A slot rather than a name: the round stages an integer per lane,
    /// and every token of the batch may carry a different one.
    std::int32_t lora_slot = -1;
    /// The fewest tokens this request must produce before a stop token may be
    /// drawn, and the ids barred until it has. The caller resolves which ids those
    /// are -- the model's own stops, plus any the request added -- because the
    /// round only knows numbers.
    std::uint32_t min_tokens              = 0;
    std::array<TokenId, 4> stop_barrier{};
    std::uint32_t stop_barrier_count      = 0;
};

struct OutputOptions {
    bool structured = false; // generated JSON stays in content; stop tokens are still hidden
    bool raw                     = false;
    bool preserve_special_tokens = false;
    /// Each round also publishes the token ids it accepted (OutputDelta::token_ids), for a reader that parses the
    /// stream from ids (Inkling-2 streaming). Off for every other request: their deltas are unchanged.
    bool report_token_ids = false;
    /// Atomic open/close controls used by a per-request reasoning constraint.
    std::optional<std::array<TokenId, 2>> reasoning_delimiters;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
    /// The reasoning above was given, even if empty. A template is handed an empty string in that
    /// case and no reasoning at all otherwise, and the two render differently: Qwen's templates
    /// look for a `<think>` block in the content only when no reasoning was given.
    bool has_reasoning_content = false;
};

// The effort vocabulary a chat template may offer. It is the union of what the
// templates this engine serves accept, not one model's list: the Qwen family
// names low/medium/xhigh, GLM names low/high/max. Which of them a loaded
// template actually honours is `ReasoningEffortCapabilities`, derived from the
// template itself rather than assumed here.
enum class ReasoningEffort : std::uint8_t {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

inline constexpr std::array<ReasoningEffort, 6> kReasoningEfforts{
    ReasoningEffort::Minimal, ReasoningEffort::Low,   ReasoningEffort::Medium,
    ReasoningEffort::High,    ReasoningEffort::XHigh, ReasoningEffort::Max,
};

struct ReasoningEffortCapabilities {
    bool minimal = false;
    bool low     = false;
    bool medium  = false;
    bool high    = false;
    bool xhigh   = false;
    bool max     = false;
    std::optional<ReasoningEffort> default_effort;

    [[nodiscard]] constexpr bool supports(ReasoningEffort effort) const noexcept {
        switch (effort) {
        case ReasoningEffort::Minimal:
            return minimal;
        case ReasoningEffort::Low:
            return low;
        case ReasoningEffort::Medium:
            return medium;
        case ReasoningEffort::High:
            return high;
        case ReasoningEffort::XHigh:
            return xhigh;
        case ReasoningEffort::Max:
            return max;
        }
        return false;
    }

    constexpr void set(ReasoningEffort effort, bool supported) noexcept {
        switch (effort) {
        case ReasoningEffort::Minimal:
            minimal = supported;
            return;
        case ReasoningEffort::Low:
            low = supported;
            return;
        case ReasoningEffort::Medium:
            medium = supported;
            return;
        case ReasoningEffort::High:
            high = supported;
            return;
        case ReasoningEffort::XHigh:
            xhigh = supported;
            return;
        case ReasoningEffort::Max:
            max = supported;
            return;
        }
    }

    [[nodiscard]] constexpr bool any() const noexcept {
        return minimal || low || medium || high || xhigh || max;
    }
};

struct PromptCapabilities {
    /// The template carries a thinking switch this engine can drive. A template
    /// that always thinks, or never does, has none -- which is a different fact
    /// from whether it thinks, below.
    bool enable_thinking = false;
    /// The generation prompt opens a reasoning turn. Together with the switch
    /// above this separates "thinking can be turned off" from "thinking happens":
    /// GLM-5.3-Flash always opens one and offers no switch, so a request that
    /// asks for thinking off is refused rather than answered with thinking on.
    bool reasoning_turn = false;
    /// What the switch above is set to when nothing asks: a Jinja template's own render with
    /// `enable_thinking` left undefined. Qwen's templates think unless told not to; Gemma 4's
    /// answer directly unless asked to think. The hand-written templates think.
    bool thinking_by_default = true;
    ReasoningEffortCapabilities reasoning_effort;
    /// The vocabulary spells Gemma 4's tool-call markers (`<|tool_call>`, `<tool_call|>` and the
    /// `<|"|>` string quote) as special tokens: the server reads calls with the gemma4 parser
    /// unless told otherwise.
    bool gemma4_tool_calls = false;
    /// The vocabulary spells `<tool_call>` and `</tool_call>` as single tokens and the chat template asks for
    /// Qwen3-Coder's `<function=NAME><parameter=KEY>` calls (Qwen3.5 / Qwen3.6): served with vLLM's qwen3_coder
    /// parser unless told otherwise (serve/vllm_qwen3_parser.h).
    bool qwen3_coder_tool_calls = false;
    /// Mistral (tekken v11+, no chat template): the vocabulary spells [INST], [THINK], [TOOL_CALLS], [ARGS] and the
    /// other protocol markers as special tokens and the frontend renders the prompt natively
    /// (family/impl/frontend/mistral_render.h): calls `[TOOL_CALLS]name[ARGS]{json}` are read with the mistral
    /// tool-call parser unless told otherwise.
    bool mistral_tool_calls = false;
    /// Inkling-2: no chat template; the prompt is rendered token by token from the request body
    /// (PromptOptions::raw_chat_request, family/impl/frontend/inkling_render.h) and the reply is read back with vLLM's
    /// Inkling parser (inkling_parse.h), both token-exact to vLLM. Set when the vocabulary spells Inkling's framing
    /// tokens and the artifact carries no chat template.
    bool inkling2_chat = false;
    /// Qwen4 (Qwen4-35B-A3B): the prompt is rendered by a port of the checkpoint's own chat encoder
    /// (encoding_qwen4.py; family/impl/frontend/qwen4_render.h), segment by segment and token-exact to it -- from the
    /// chat-completions body as sent (PromptOptions::raw_chat_request) or, for the other APIs, from the parsed
    /// messages. The release's Jinja template is "for compatibility only": its flat string does not re-tokenize to the
    /// encoder's ids (an empty tool result, control-token spellings inside message text). The reply is read as for
    /// any `<think>` / qwen3_coder checkpoint. Set when the artifact's template is that compatibility template and the
    /// vocabulary spells the protocol tokens; SUROGATE_SERVE_QWEN4_NATIVE_CHAT=0 keeps the template path.
    bool qwen4_native_chat = false;
    /// Qwen4 (the release's compatibility template and protocol tokens, whatever renders the prompt): tool-call
    /// parameters are read with Qwen4's null literals (vllm_args::ArgumentReading::nullable_literals) -- `None` or
    /// `null` for a parameter whose schema admits null is null, as vLLM's qwen4 tool parser returns it.
    bool qwen4_tool_arguments = false;
    /// preserve_thinking when neither the request nor --preserve-thinking sets it: Qwen4's encoder keeps every
    /// completed turn's reasoning unless told not to (its preserve_thinking defaults to True).
    bool preserve_thinking_by_default = false;
    /// The template is handed a message's text parts as a list and writes them one after the other,
    /// as Qwen's `render_content` does -- so "a" and "b" render as "ab", which is what vLLM and
    /// transformers produce. Without it the parts are joined with a newline first, as vLLM does for
    /// a template that only takes string content.
    bool concatenates_text_parts = false;
};

struct PromptOptions {
    bool add_generation_prompt = true;
    bool enable_thinking       = true;
    std::optional<ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
    bool add_vision_id     = false;
    std::vector<std::string> tool_jsons;
    /// The chat-completions request body exactly as the client sent it, for a checkpoint that renders its prompt from
    /// the request itself rather than through a chat template (PromptCapabilities::inkling2_chat, qwen4_native_chat).
    /// Filled by the serving layer only for such a checkpoint; null for every other one, whose prompt is the messages
    /// above (a Qwen4 request without it -- Anthropic / Responses APIs -- is rendered natively from those messages).
    std::shared_ptr<const std::string> raw_chat_request;
    /// The server's --system-prompt-append text (empty: off). The serving layer adds it to `messages` itself; a
    /// renderer that reads raw_chat_request adds it to the body's messages as it parses them
    /// (inkling_render.h append_system_prompt), so the body is never copied for it.
    std::string system_prompt_append;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
    /// The images of `options.raw_chat_request` (Inkling-2 vision): their bytes, acquired by the serving
    /// layer from the body's image_url / input_image parts, in the body's order (message order, part order). Empty for
    /// every other checkpoint, whose media travel inside `messages`.
    std::vector<OwnedMedia> raw_chat_media;
};

struct PromptSummary {
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
    /// Unicode code points of the text the prompt was tokenized from: the rendered chat template,
    /// or a /v1/completions prompt as written. 0 for token ids, and for a media prompt whose
    /// template the processor renders itself. vLLM bounds this text by the context before it
    /// tokenizes it (serve/vllm_max_tokens.h), so the serving layer needs the same count.
    std::uint64_t prompt_characters = 0;
};

enum class RequestErrorKind : std::uint8_t {
    ContextLengthExceeded,
    MediaBudgetExceeded,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}
    /// A prompt refused for its length, with what it measured: the serving layer words the
    /// refusal from these (vLLM's message counts the prompt and the context).
    RequestError(RequestErrorKind kind, std::string message, PromptSummary prompt)
        : std::invalid_argument(std::move(message)), kind_(kind), prompt_(prompt) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }
    [[nodiscard]] const std::optional<PromptSummary>& prompt() const noexcept { return prompt_; }

private:
    RequestErrorKind kind_;
    std::optional<PromptSummary> prompt_;
};

/// The request is not acceptable: a prompt that does not fit, a token outside the domain, a
/// sampling parameter out of range, an option readout the target cannot take. The caller can
/// fix it by sending something else, so the fault is theirs.
///
/// The engine also raises bare `std::invalid_argument` for its own broken state -- a scheduler
/// invariant, a prefix image that is not in this engine, a prepared prompt whose metadata does
/// not describe itself. Those are the engine's fault and no caller can act on them. The two
/// used to be one type, so a handler had to blame the caller for both: an engine-internal
/// invariant came back as HTTP 400 against the request that happened to be in flight, and 4xx
/// is precisely what a client does not retry. Raising this type where the request really is at
/// fault is what lets a handler tell the two apart.
///
/// Derived from `std::invalid_argument` on purpose: every handler that catches the base type
/// keeps exactly the behaviour it had, and only a handler that wants the distinction asks for
/// it.
class InvalidRequest : public std::invalid_argument {
public:
    explicit InvalidRequest(std::string message) : std::invalid_argument(std::move(message)) {}
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
    /// StopPolicy::thinking_guard ended the thought; the request has not answered yet.
    ThinkingGuard,
};

struct TokenLogprob {
    TokenId token_id = -1;
    float logprob = std::numeric_limits<float>::quiet_NaN();
    std::int32_t rank = 0;
};

struct RawTokenScores {
    TokenLogprob selected;
    std::array<TokenLogprob, 20> top;
    std::int32_t count = 0;
};

struct TokenScore {
    TokenLogprob selected;
    std::vector<TokenLogprob> top;
};

struct TokenScoreDelta {
    std::size_t first_completion_token = 0;
    std::vector<TokenScore> prompt;
    std::vector<TokenScore> completion;
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
    std::optional<TokenScoreDelta> scores;
    /// OutputOptions::report_token_ids only: the generated tokens this round accepted, in order, without the stop
    /// token that ended the generation (carried by a delta of its own, `text` empty). Empty otherwise.
    std::vector<TokenId> token_ids;
};

class OutputSink {
public:
    virtual ~OutputSink()                   = default;
    virtual void publish(OutputDelta delta) = 0;
    virtual void publish_scores(TokenScoreDelta delta) {}
    /// The prompt has been prefilled; `reused_prompt_tokens` of it came from the prefix cache
    /// instead of being computed. Called at most once, before the first `publish`, on the
    /// consumer's thread -- so a protocol whose stream opens with usage (Anthropic's
    /// message_start) can report the real cache split. Not called for a request that ends
    /// before its prompt is prefilled.
    virtual void prompt_ready(std::uint32_t reused_prompt_tokens) {}
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to all host-side prompt preparation work. Empty values mean
// unbounded preparation.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
    /// Namespace of the account on whose behalf preprocessing runs.
    std::string prefix_cache_scope;
};

struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double queue_seconds       = 0.0; ///< submitted to admitted on a lane (the first admission)
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    double total_seconds       = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    std::vector<std::uint64_t> accepted_per_position;
    std::vector<std::uint64_t> rounds_per_draft_window;
};

enum class PrefixReusePath : std::uint8_t {
    FullReset,
    AppendAtFrontier,
    RestoreTurnCheckpoint,
    RestoreResponseCheckpoint,
    /// Resumed from a prompt prefix another conversation left on the GPU (reported only:
    /// the engine appends at that prefix's frontier).
    SharedPrefix,
};

struct GenerationResult {
    std::vector<float> next_token_logits;
    std::vector<TokenScore> prompt_logprobs;
    std::vector<TokenScore> completion_logprobs;
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    /// The log-probability of each generated token under the full vocabulary at
    /// the position that produced it, temperature-scaled the way the sampler saw
    /// it. Same length as `generated_token_ids`, or empty when nothing produced
    /// them; an individual entry is NaN when its route could not.
    std::vector<float> token_logprobs;
    /// The adapter version that ran the generated tokens, as runs {first token index, version}:
    /// an in-place adapter swap lands between rounds, so a request that straddles one has two runs.
    /// Empty for a request that selected no adapter.
    std::vector<std::array<std::uint32_t, 2>> lora_versions;
    std::string content;
    std::string reasoning;
    std::string tool_content;
    /// Every token read while a thought was open, its closing marker included (what a thinking budget counts).
    std::uint32_t reasoning_tokens     = 0;
    /// The tokens read inside a thought, without the token that completes its close marker and without a stop token
    /// (OutputSession::thought_tokens): the thought's own tokens where the markers are single tokens.
    std::uint32_t thought_tokens       = 0;
    FinishReason finish_reason         = FinishReason::None;
    std::string stop_sequence;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::FullReset;
    GenerationTimings timings;
    SpeculativeStats speculative;
    /// Rollout Routing Replay (ExecutionOptions::capture_routing): one row per sequence position --
    /// prompt positions first, then each generated token -- of routed_layers x routed_top_k
    /// expert ids, -1 where a token was not run (a reused prompt prefix, the last generated
    /// token). May be shorter than prompt + completion; missing trailing rows are -1.
    std::vector<std::int16_t> routed_experts;
    std::uint32_t routed_layers = 0;
    std::uint32_t routed_top_k  = 0;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    ArenaMemorySummary request_transient;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    std::size_t cuda_graph_allowance_bytes        = 0;
    std::size_t cuda_graph_observed_bytes         = 0;
    std::size_t kv_payload_bytes                  = 0;
    // Models with recurrent state: turn checkpoints the engine can hold at once, and the device
    // memory reserved for them (mapped only while a lane holds one).
    std::uint32_t conversation_checkpoints        = 0;
    std::size_t conversation_checkpoint_bytes     = 0;
    // Host prefix tier (--prefix-cache-host-gb): page-locked host memory this program holds for
    // conversation snapshots, allocated at startup (0 without the flag: the legacy 512 MiB
    // archive is allocated on first use).
    std::size_t host_prefix_cache_bytes           = 0;
};

/// Copy latencies of the host prefix tier, as a fixed-bucket histogram (milliseconds).
struct LatencyHistogram {
    static constexpr std::array<double, 12> kBoundsMs{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000};
    std::array<std::uint64_t, kBoundsMs.size() + 1> counts{}; ///< the last bucket is +Inf
    double sum_ms       = 0.0;
    std::uint64_t count = 0;
    void add(double ms) noexcept {
        std::size_t bucket = 0;
        while (bucket < kBoundsMs.size() && ms > kBoundsMs[bucket]) { ++bucket; }
        ++counts[bucket];
        sum_ms += ms;
        ++count;
    }
    void merge(const LatencyHistogram& other) noexcept {
        for (std::size_t i = 0; i < counts.size(); ++i) { counts[i] += other.counts[i]; }
        sum_ms += other.sum_ms;
        count += other.count;
    }
};

/// The prefix cache of one program (one GPU), host tier included. Counters are over the
/// program's life; the pool figures are the process's (one pool serves every replica).
struct HostKvStats {
    std::size_t capacity_bytes = 0;  ///< process pool (or the 512 MiB legacy archive of this program)
    std::size_t used_bytes     = 0;  ///< process pool bytes in use
    std::size_t budget_bytes   = 0;  ///< what this program added to the pool
    std::uint32_t entries      = 0;  ///< snapshots this program indexes now
    /// Retained lanes the KV pool took back under pressure: already on the host (free), copied
    /// at that moment, or dropped with no copy (no tier, no room).
    std::uint64_t spills_free   = 0;
    std::uint64_t spills        = 0;
    std::uint64_t dropped_lanes = 0;
    /// Snapshots written (any reason) and those of finished conversations copied in the
    /// background; snapshots that did not fit; bytes copied each way.
    std::uint64_t archived      = 0;
    std::uint64_t offloads      = 0;
    std::uint64_t refused       = 0;
    std::uint64_t offload_bytes = 0;
    std::uint64_t restore_bytes = 0;
    /// Requests that resumed from a host snapshot, and the prompt tokens they did not prefill.
    std::uint64_t restores        = 0;
    std::uint64_t restored_tokens = 0;
    /// Pool entries dropped for room (process-wide), snapshots a longer one of the same
    /// conversation replaced, and objects a snapshot found already stored (process-wide).
    std::uint64_t evictions      = 0;
    std::uint64_t superseded     = 0;
    std::uint64_t shared_objects = 0;
    /// Admitted requests and the prompt tokens they reused, by where the reused state was: a
    /// retained GPU lane, a shared GPU prefix, the host tier; and requests that reused nothing.
    std::uint64_t gpu_hit_requests = 0, shared_hit_requests = 0, host_hit_requests = 0, miss_requests = 0;
    std::uint64_t gpu_hit_tokens = 0, shared_hit_tokens = 0, host_hit_tokens = 0;
    LatencyHistogram offload_ms; ///< device-to-host, per snapshot
    LatencyHistogram restore_ms; ///< host-to-device, per restore
};

// Monotonic execution counters plus one boundary-consistent scheduler snapshot. Consumers derive
// interval throughput by subtracting two snapshots and dividing by their own monotonic wall time.
struct RuntimeStats {
    // Actual prompt tokens evaluated by prefill; resident prefix hits are excluded.
    std::uint64_t computed_prefill_tokens = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds         = 0;
    std::uint64_t decode_row_rounds     = 0;
    // Prefill rounds that packed several staged prompts with no lane decoding (#14), and the
    // prompts they advanced; over rounds it is the mean packing.
    std::uint64_t packed_prefill_rounds  = 0;
    std::uint64_t packed_prefill_prompts = 0;
    std::uint32_t running_requests      = 0;
    std::uint32_t prefilling_requests   = 0;
    std::uint32_t decode_ready_requests = 0;
    std::uint32_t waiting_requests      = 0;
    // Callers waiting for queue places before any of their request runs (a decision's
    // Engine::reserve_submissions, #14).
    std::uint32_t reserving_requests    = 0;
    std::uint32_t kv_pages_mapped       = 0; ///< pages physically resident (see PagedKVOccupancy)
    // Main KV pool physical occupancy, read on the executor thread at the boundary that published
    // this snapshot -- never by asking the engine, which would queue behind a whole round.
    // `kv_pages_in_use` is live demand; `kv_pages_resident_at_granule` is what a demand-mapped
    // (CUDA VMM) pool could not have released, a mapping granule staying resident while any one
    // of its pages is live.
    std::uint32_t kv_pages                     = 0;
    std::uint32_t kv_pages_entitled            = 0;
    std::uint32_t kv_pages_in_use              = 0;
    std::uint32_t kv_granule_pages             = 0;
    std::uint32_t kv_pages_resident_at_granule = 0;
    std::size_t kv_page_bytes                  = 0;
    // Elastic window class (M3-C) of the main pool; zero without one (see PagedKVOccupancy).
    std::uint32_t kv_window_mapped_pages       = 0;
    std::uint32_t kv_window_charged_pages      = 0;
    std::uint32_t kv_window_floor_pages        = 0;
    std::uint32_t kv_window_granule_pages      = 0;
    std::size_t kv_window_page_bytes           = 0;
    // Times the queue head could not be given a lane although the admission ledger found it
    // unblocked -- it is waiting on pages the ledger cannot attribute, most often KV still
    // committed to a retained GPU prefix. A benign retry, but a rising count means admission
    // is spending rounds on a head it cannot place, so it is worth a graph.
    std::uint64_t admission_unblocked_heads    = 0;
    // Rounds that ran out of device memory and were recovered from: their requests were failed
    // with a retryable error and the engine went on. A rising count means the card is too full
    // for the traffic (KV capacity, workspace or another process), not that anything crashed.
    std::uint64_t device_oom_rounds            = 0;
    // --kv-admission ondemand. Running requests preempted because the pool could not grow a
    // sequence, the KV tokens they dropped (recomputed when they resume), and the growth
    // requests the pool refused (each one led to idle-KV eviction or a preemption).
    std::uint64_t kv_preemptions               = 0;
    std::uint64_t kv_recomputed_tokens         = 0;
    std::uint64_t kv_growth_refusals           = 0;
    // Preempted requests waiting to resume (included in `waiting_requests`).
    std::uint32_t kv_preempted_waiting         = 0;
    // Pages admission may commit (an elastic pool's cap; else `kv_pages`), and whether this
    // engine admits on demand (1) or reserves prompt + max_tokens (0).
    std::uint32_t kv_capacity_pages            = 0;
    std::uint32_t kv_on_demand                 = 0;
    HostKvStats host_kv;
};

struct LoadSummary {
    std::string target;
    std::string model_id;
    std::string weights_id;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::size_t tensor_count           = 0;
    std::size_t resource_count         = 0;
};

} // namespace sinfer
