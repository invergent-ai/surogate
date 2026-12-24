#pragma once

// Resident adapters: PEFT tensors uploaded once into stacked banks, keyed by the
// base weight they adapt.
//
// The variant methods that run a projection do not take a layer index -- they
// take the layer's weights -- so a bank is keyed by the base weight's device
// pointer. Each layer's projection has its own, which makes the pointer a
// sufficient identity and leaves every projection signature unchanged.
//
// Every bank is padded to (slots, max_rank) -- or to its binding's own smaller rank
// (ModuleBinding::rank; Inkling's expert banks) -- so a shorter adapter is zero-padded
// rather than given a narrower bank. That costs a little memory -- a rank-8
// adapter in a rank-64 bank wastes seven eighths of its slot, and the slot is
// kilobytes -- and buys the thing that matters: one launch geometry regardless of
// which adapters a round happens to touch, which is what a CUDA graph can hold
// and what lets tokens of different adapters share a kernel.

#include "api/ops/lora.h"
#include "api/ops/lora_base.h"
#include "api/ops/position.h"
#include "api/shared_weights.h"
#include "core/arena.h"
#include "core/device.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <set>
#include <stdexcept>
#include <tuple>

namespace sinfer::ops {

/// Ports of a native BF16 shared expert's projections (Qwen4), keyed by the projection weights themselves:
/// gate and up on the fused [gate; up] weight, down on its own (ops::sparse_moe applies them).
inline constexpr std::int32_t kSharedExpertGatePort = 0;
inline constexpr std::int32_t kSharedExpertUpPort   = 1;
inline constexpr std::int32_t kSharedExpertDownPort = 0;


class LoraStore {
public:
    /// Reserves `slots` adapters of at most `max_rank` for every bank.
    void configure(std::int32_t slots, std::int32_t max_rank, std::int32_t max_tokens);

    /// Writes one adapter's A/B into `slot` of the bank for `base_key`, creating
    /// the bank on first use. `a` is [rank, in] and `b` is [out, rank] in host
    /// BF16; both are zero-padded up to the bank's rank (max_rank unless its binding names one). `scale` (PEFT's
    /// alpha/r) is folded into A here, once.
    /// `port` distinguishes outputs that share a base weight. q, k and v come out
    /// of one fused projection, so the weight pointer alone cannot say which of
    /// them an adapter belongs to; the pair can.
    void set_slot(const void* base_key, std::int32_t port, std::int32_t slot,
                  const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b,
                  std::int32_t rank, std::int32_t in_dim, std::int32_t out_dim, float scale);

    /// Where an adapter module lands on this model: the projection's bank key and
    /// which of its outputs, plus the shapes an adapter must have to fit it.
    struct ModuleBinding {
        const void* key   = nullptr;
        std::int32_t port = 0;
        std::int32_t in   = 0;
        std::int32_t out  = 0;
        // A checkpoint projection may fan out into several serving tensors.
        // Row i of this bank comes from offset + (i/group)*stride + i%group
        // of the checkpoint's B. Zero group/stride denotes contiguous rows.
        std::int32_t source_out = 0;
        std::int32_t row_offset = 0;
        std::int32_t row_group = 0;
        std::int32_t row_stride = 0;
        // This bank's rank: 0 = the store's max_rank (every target but Inkling's experts). A smaller
        // rank gives the bank (slots, rank) instead of (slots, max_rank), and an adapter module of a
        // larger rank is refused for it. ONLY kernels that read LoraBank::rank may see such a bank: today the
        // Inkling and NemoChonk expert kernels. The attention delta, Qwen's MoE and the generic hooks take store.max_rank()
        // as the rank and B's row stride, so their bindings must leave this 0.
        std::int32_t rank = 0;
        [[nodiscard]] std::int32_t checkpoint_out() const noexcept { return source_out ? source_out : out; }
        [[nodiscard]] std::int32_t source_row(std::int32_t i) const noexcept {
            return row_group ? row_offset + (i / row_group) * row_stride + i % row_group
                             : row_offset + i;
        }
    };

    /// Target startup registers where every adaptable module of every layer lives,
    /// and why the non-adaptable ones are refused. The directory is what makes
    /// loading target-agnostic afterwards: an adapter names "layers.7.down_proj"
    /// and the store knows the rest, whether the load happens at startup or from a
    /// runtime endpoint.
    void register_module(std::int32_t layer, std::string module, ModuleBinding binding);
    void register_base_weight(const Weight& weight);
    void register_base(const void* key, std::int32_t port, std::vector<LoraBaseView> base,
                       Tensor bias = {}, bool bias_in_output = false);
    /// A module refused on every layer (e.g. gate/up fused into SwiGLU).
    void register_refusal(std::string module, std::string reason);
    /// A module refused on one layer (e.g. attention names on a linear-attention layer).
    void register_layer_refusal(std::int32_t layer, std::string module, std::string reason);

    /// Creates the banks of every registered module that has none yet, zero-filled,
    /// on the device that is current when it is called.
    ///
    /// A pipeline calls this once per stage, with that stage's device current and
    /// that stage's layers freshly registered, so the banks of a layer land on the
    /// device that holds it. A single-device engine calls it once and nothing
    /// changes for it.
    ///
    /// Banks must all exist before the first round is captured, for two reasons
    /// with the same root. A captured graph records only the launches it sees, and
    /// the hooks launch only for projections that have a bank -- so a bank created
    /// later would leave every already-captured graph without its kernels, and a
    /// runtime-loaded adapter silently absent under graphs. And creation inserts
    /// into the map the hot-path find() reads without a lock, which is only safe
    /// while nothing serves. After the freeze, loading an adapter only writes into
    /// memory that already exists.
    void ensure_banks();
    /// A graph-stable device directory for projections selected by a device expert id.
    void register_bank_table(const void* key, const std::vector<ModuleBinding>& bindings);
    /// A mixture whose routed adapters run on the W4A4 (TRT-LLM) expert route asks for the scratch
    /// those rounds need (`moe_scratch`), before ensure_banks. Only such a mixture pays for it.
    void request_moe_scratch() {
        if (banks_built_) { throw std::logic_error("LoRA MoE scratch must be requested before capture"); }
        moe_scratch_requested_ = true;
    }
    /// Device scratch for a routed adapter round on the W4A4 expert route: the low-rank
    /// intermediates of every routed path and their tile map, sized by ensure_banks for rounds of
    /// up to the configured token count at top-k <= 16. Null unless requested, and when the store's
    /// rank is one that route does not serve. Graph-stable, like `scratch`.
    [[nodiscard]] void* moe_scratch() const noexcept { return moe_scratch_; }
    [[nodiscard]] std::size_t moe_scratch_bytes() const noexcept { return moe_scratch_bytes_; }
    [[nodiscard]] const LoraBank* bank_table(const void* key) const noexcept;
    [[nodiscard]] const LoraBank* host_bank_table(const void* key) const noexcept;
    struct AutoProjection { std::int32_t port = 0, offset = 0, rows = 0; };
    void register_auto(const void* key, AutoProjection projection);
    void register_replacement(const void* key, std::int32_t port);
    [[nodiscard]] const void* const* replacement_table(const void* key, std::int32_t port) const;
    [[nodiscard]] const std::vector<AutoProjection>* auto_projections(const void* key) const;
    [[nodiscard]] std::int32_t scratch_tokens() const noexcept { return scratch_tokens_; }

    /// Writes one adapter module into `slot`, resolving (layer, module) through
    /// the directory. Refusals and missing bindings throw with the module named.
    void set_module_slot(std::int32_t layer, const std::string& module, std::int32_t slot,
                         const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b,
                         std::int32_t rank, std::int32_t in_dim, std::int32_t out_dim, float scale,
                         const std::vector<float>& magnitude = {}, const std::vector<float>& bias = {},
                         const std::vector<float>& lora_bias = {}, const std::vector<std::uint16_t>& base_weight = {},
                         std::shared_ptr<DeviceArena> prepared_replacement = {});
    void validate_module(std::int32_t layer, const std::string& module,
                         const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b,
                         std::int32_t rank, std::int32_t in_dim, std::int32_t out_dim, float scale) const;
    template<class Payload>
    void validate_payloads(const std::vector<Payload>& payloads) const {
        std::set<std::tuple<std::int32_t, const void*, std::int32_t>> used;
        for (const auto& p : payloads) {
            if (!covers_layer(p.layer)) { continue; }
            validate_module(p.layer, p.module, p.a, p.b, p.rank, p.in_dim, p.out_dim, p.scale);
            auto staged = stage_replacement(p.layer, p.module, p.base_weight);
            (void)prepare_affine(p.layer, p.module, p.a, p.b, p.rank, p.scale,
                                  p.magnitude, p.bias, p.lora_bias, p.base_weight, staged);
            if (staged) { p.prepared_replacements[this] = std::move(staged); }
            for (const auto& part : module_parts(p.layer, p.module)) {
                if (!used.emplace(p.slot, part.key, part.port).second) {
                    throw std::invalid_argument("adapter modules overlap at '" + p.module + "'");
                }
            }
        }
    }
    template<class Payload>
    void set_payload(std::int32_t slot, const Payload& p) {
        std::shared_ptr<DeviceArena> staged;
        if (const auto it = p.prepared_replacements.find(this); it != p.prepared_replacements.end()) {
            staged = std::static_pointer_cast<DeviceArena>(it->second);
        }
        set_module_slot(p.layer, p.module, slot, p.a, p.b, p.rank, p.in_dim, p.out_dim, p.scale,
                         p.magnitude, p.bias, p.lora_bias, p.base_weight, std::move(staged));
        p.prepared_replacements.erase(this);
    }
    void validate_device_module(const DeviceAdapterModule& module) const;
    void set_device_module(std::int32_t slot, const DeviceAdapterModule& module);

    [[nodiscard]] bool has_bindings() const noexcept { return !directory_.empty(); }

    /// Whether the directory holds any module for this layer.
    ///
    /// Under pipeline parallelism a stage registers only the layers it holds, so
    /// this is how a startup payload is matched to the stage that can apply it:
    /// every stage is handed the whole `--lora-modules` list and each takes its
    /// own layers. A module name that is wrong on a layer this stage does hold
    /// still throws, which is the error worth keeping.
    [[nodiscard]] bool covers_layer(std::int32_t layer) const;

    /// Zeroes a slot across every bank, so a token selecting it adds nothing.
    /// The caller must first drain every request that can select this slot.
    void clear_slot(std::int32_t slot);

    /// One slot's next content, prepared on the host for an in-place swap: every bank the adapter
    /// covers as its padded A and B (alpha/r folded in, exactly as `set_slot` writes them), in pinned
    /// memory and in device-address order, so `commit_staged` moves the whole slot in a few large
    /// copies -- the banks are one arena, laid out back to back -- and clears the banks it does not
    /// cover. Staging reads the adapter and writes host memory only, so it runs while the engine
    /// serves; the commit is the part that needs the slot unread.
    class StagedSlot {
    public:
        StagedSlot() = default;
        ~StagedSlot();
        StagedSlot(const StagedSlot&)            = delete;
        StagedSlot& operator=(const StagedSlot&) = delete;
        /// Bytes the commit copies from the host.
        [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

    private:
        friend class LoraStore;
        struct Region {
            void* device       = nullptr;
            std::size_t offset = 0; ///< into the host image (copies only)
            std::size_t bytes  = 0;
        };
        std::int32_t slot_ = -1;
        void* host_        = nullptr;
        std::size_t bytes_ = 0;
        std::vector<Region> copies_;
        std::vector<Region> zeros_;
        /// Banks that keep a host mirror (`host_bank_table`), with where their new A and B sit in
        /// the image, or SIZE_MAX for a bank the adapter does not cover.
        struct Mirror {
            const void* weight = nullptr;
            std::int32_t port  = 0;
            std::size_t a      = 0;
            std::size_t b      = 0;
        };
        std::vector<Mirror> mirrors_;
    };
    /// One module of a staged adapter: what `set_module_slot` takes, for plain LoRA.
    struct StagedModule {
        std::int32_t layer = 0;
        const std::string* module          = nullptr;
        const std::vector<std::uint16_t>* a = nullptr;
        const std::vector<std::uint16_t>* b = nullptr;
        std::int32_t rank = 0, in_dim = 0, out_dim = 0;
        float scale = 1.0F;
    };
    /// Stages `payloads` (the modules this store covers) as `slot`'s next content. Plain LoRA only:
    /// a module with a DoRA magnitude, a bias or a base-weight replacement is refused with its name,
    /// and such an adapter loads the drained way.
    template<class Payload>
    [[nodiscard]] std::unique_ptr<StagedSlot> stage_slot(std::int32_t slot,
                                                         const std::vector<Payload>& payloads) const {
        std::vector<StagedModule> modules;
        for (const auto& p : payloads) {
            if (!covers_layer(p.layer)) { continue; }
            if (!p.magnitude.empty() || !p.bias.empty() || !p.lora_bias.empty() || !p.base_weight.empty()) {
                throw std::invalid_argument("in-place adapter swap: module '" + p.module +
                    "' carries a DoRA magnitude, a bias or a full weight; load it without in_place");
            }
            modules.push_back({p.layer, &p.module, &p.a, &p.b, p.rank, p.in_dim, p.out_dim, p.scale});
        }
        return stage_modules(slot, modules);
    }
    [[nodiscard]] std::unique_ptr<StagedSlot> stage_modules(std::int32_t slot,
                                                            const std::vector<StagedModule>& modules) const;
    /// Writes a staged slot into the banks: the covered banks' A and B from the image, the rest of
    /// the slot (uncovered banks, every affine row, replacement pointers) cleared, host mirrors
    /// refreshed. The caller guarantees nothing reads the slot meanwhile -- the engine paused
    /// between rounds. Synchronous: the banks hold the new adapter when it returns.
    void commit_staged(const StagedSlot& staged);

    /// What a slot holds, as a number its loader chose (0 until a load sets one). An in-place swap
    /// changes it between rounds only, so the version read when a round's tokens are appended is the
    /// one that round ran with.
    [[nodiscard]] std::uint32_t slot_version(std::int32_t slot) const noexcept;
    void set_slot_version(std::int32_t slot, std::uint32_t version) noexcept;

    /// A digest of the adapter's content in `slot` (zero when none is known), set by whoever
    /// loads it. The KV tier keys a conversation's host snapshots by it: a slot number names a
    /// different adapter after a swap, its content does not.
    void set_slot_identity(std::int32_t slot, const std::array<std::uint8_t, 16>& digest);
    [[nodiscard]] std::array<std::uint8_t, 16> slot_identity(std::int32_t slot) const;

    /// Which bytes of `slot` KV was computed under: a number that moves on every change of the
    /// slot's bytes -- a load, an in-place swap (commit_staged), an unload (clear_slot), a
    /// trainer-published module -- and is never reused within this store (0 until the first).
    /// The prefix caches key resident, archived and shared KV by (slot, generation), so KV
    /// computed under one adapter version is never served to a request running under another.
    /// The slot number alone cannot tell them apart: an in-place swap keeps it, and so does a
    /// caller-chosen `version`, which may repeat.
    [[nodiscard]] std::uint64_t slot_kv_generation(std::int32_t slot) const noexcept;
    /// Moves whenever any slot's generation does; only increases. Plans cached against the old
    /// value are made again.
    [[nodiscard]] std::uint64_t kv_generation_clock() const noexcept {
        return kv_clock_.load(std::memory_order_acquire);
    }

    /// The bank for a projection, or nullptr when it has none. Hot path.
    [[nodiscard]] const LoraBank* find(const void* base_key, std::int32_t port) const noexcept {
        const auto found = banks_.find(Key{base_key, port});
        return found == banks_.end() ? nullptr : &found->second.view;
    }

    /// Scratch for the intermediate `A · x`, sized once for the widest round the
    /// deployment allows. It belongs to the store rather than the round so its
    /// address never moves: a captured graph records it once and every replay
    /// writes the same buffer, which is what the per-call arena allocation this
    /// replaced could not promise.
    [[nodiscard]] Tensor scratch(std::int32_t tokens) const;

    /// Device cell holding the slot a uniform (prefill) round uses. It is memory
    /// rather than a launch argument so a captured prefill graph re-reads it on
    /// every replay instead of freezing the slot it was captured with.
    /// Read once per round by the schedule that publishes `LoraRound`, never per
    /// projection: the hook takes it from the round, so the store is off the hot
    /// path once the round is published.
    [[nodiscard]] const std::int32_t* uniform_cell() const noexcept { return uniform_cell_; }
    void write_uniform_slot(std::int32_t slot, cudaStream_t stream) const;

    [[nodiscard]] bool empty() const noexcept { return banks_.empty(); }
    /// True once any adapter machinery is live for this engine; the projection
    /// hooks read it to skip the lookup in the common case.
    [[nodiscard]] bool active() const noexcept { return active_.load(std::memory_order_relaxed); }
    void set_active(bool active) noexcept { active_.store(active, std::memory_order_relaxed); }
    [[nodiscard]] std::int32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::int32_t max_rank() const noexcept { return max_rank_; }
    /// The rank a binding's bank is built at (ModuleBinding::rank, or max_rank when it names none).
    [[nodiscard]] std::int32_t binding_rank(const ModuleBinding& binding) const noexcept {
        return binding.rank > 0 ? binding.rank : max_rank_;
    }
    /// The device this store's memory lives on, or -1 before anything is built.
    [[nodiscard]] int device() const noexcept { return device_; }
    /// Device bytes ensure_banks has allocated so far: every bank at every slot and its
    /// bank's rank, plus the round state.
    [[nodiscard]] std::size_t device_bytes() const noexcept;
    /// The calling thread's current CUDA device.
    [[nodiscard]] static int current_device();

    ~LoraStore();
    LoraStore()                            = default;
    LoraStore(const LoraStore&)            = delete;
    LoraStore& operator=(const LoraStore&) = delete;

private:
    struct Bank {
        LoraBank view;
        void* a  = nullptr;
        void* b  = nullptr;
        bool raw = false; ///< individually cudaMalloc'd (directory-less path); arena otherwise
        std::vector<std::uint16_t> host_a, host_b;
        void* affine = nullptr;
        std::vector<float> host_affine;
    };
    struct Key {
        const void* weight = nullptr;
        std::int32_t port  = 0;
        bool operator==(const Key& other) const noexcept {
            return weight == other.weight && port == other.port;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& key) const noexcept {
            return std::hash<const void*>{}(key.weight) ^ (static_cast<std::size_t>(key.port) << 1U);
        }
    };
    std::unordered_map<Key, Bank, KeyHash> banks_;
    struct Base { std::vector<LoraBaseView> parts; Tensor bias; bool bias_in_output = false; };
    std::unordered_map<const void*, Weight> base_weights_;
    std::unordered_map<Key, Base, KeyHash> bases_;
    [[nodiscard]] Base base_for(const ModuleBinding& binding) const;
    [[nodiscard]] std::vector<std::vector<float>> prepare_affine(std::int32_t layer,
        const std::string& module, const std::vector<std::uint16_t>& a,
        const std::vector<std::uint16_t>& b, std::int32_t rank, float scale,
        const std::vector<float>& magnitude, const std::vector<float>& bias,
        const std::vector<float>& lora_bias, const std::vector<std::uint16_t>& base_weight, std::shared_ptr<DeviceArena> prepared = {}) const;
    [[nodiscard]] std::shared_ptr<DeviceArena> stage_replacement(std::int32_t layer, const std::string& module,
        const std::vector<std::uint16_t>& weight) const;
    /// The arenas holding every bank plus the round state, allocated by
    /// ensure_banks. Each is an owning DeviceArena, so under sleep mode it joins
    /// the engine's sleepable estate as an Offload region: a slept model's
    /// adapters leave VRAM with it and come back byte-identical. There is one per
    /// ensure_banks call, and earlier ones are kept rather than replaced, so a
    /// second call cannot free the banks the first one handed out.
    std::vector<std::unique_ptr<DeviceArena>> storage_;

    /// The device every bank, the scratch and the cell of this store live on,
    /// learned from the thread that built them. Writes from another thread -- an
    /// adapter upload from an HTTP handler -- bind it first, because a copy
    /// resolves its destination against the current device, not against the
    /// pointer.
    int device_ = -1;
    void* scratch_              = nullptr;
    bool moe_scratch_requested_ = false;
    void* moe_scratch_          = nullptr;
    std::size_t moe_scratch_bytes_ = 0;
    std::int32_t* uniform_cell_ = nullptr;
    bool raw_round_state_       = false; ///< scratch/cell cudaMalloc'd (directory-less use)
    using ModuleParts = std::vector<ModuleBinding>;
    [[nodiscard]] const ModuleParts& module_parts(std::int32_t layer, const std::string& module) const;
    std::map<std::pair<std::int32_t, std::string>, ModuleParts> directory_;
    std::map<const void*, std::vector<ModuleBinding>> table_bindings_;
    std::map<const void*, const LoraBank*> tables_;
    std::map<const void*, std::vector<LoraBank>> host_tables_;
    std::unordered_map<const void*, std::vector<AutoProjection>> auto_;
    struct Replacement {
        void** table = nullptr;
        std::vector<std::shared_ptr<DeviceArena>> values;
    };
    std::unordered_map<Key, Replacement, KeyHash> replacements_;
    const void* owner_ = nullptr;
    std::map<std::string, std::string> refusals_;
    std::map<std::pair<std::int32_t, std::string>, std::string> layer_refusals_;
    /// True once ensure_banks has created any bank. It stops `set_slot` making
    /// one lazily afterwards, which would insert into the map the hot-path
    /// `find()` reads without a lock, and would leave already-captured graphs
    /// without the kernels for it.
    bool banks_built_ = false;
    std::int32_t scratch_tokens_ = 0;
    std::int32_t slots_    = 0;
    std::int32_t max_rank_ = 0;
    std::unique_ptr<std::atomic<std::uint32_t>[]> versions_;
    std::unique_ptr<std::atomic<std::uint64_t>[]> kv_generations_;
    std::atomic<std::uint64_t> kv_clock_{0};
    std::atomic<bool> active_{false};
    mutable std::mutex identity_mutex_;
    std::map<std::int32_t, std::array<std::uint8_t, 16>> identities_;
    void ensure_raw_round_state();
    /// The slot's bytes changed (or are about to): its KV generation moves (slot_kv_generation).
    void advance_kv_generation(std::int32_t slot) noexcept;
};

/// An engine's adapter stores, one per device.
///
/// A single-device engine has exactly one and nothing about it changes. A
/// pipeline has one per stage's device, and that separation is not a
/// convenience: the stages construct concurrently, one thread per card, and each
/// one registers its modules and builds its banks as it goes. Sharing a store
/// would put those inserts next to the lock-free `find()` another stage's graph
/// capture is already calling.
///
/// Lookup is a relaxed atomic load off a small array, because it happens once per
/// adapted projection. Only creation takes the lock, and only during construction.
class LoraStoreSet {
public:
    /// More than any single host holds, and the index is the CUDA ordinal.
    static constexpr int kMaxDevices = 16;

    /// The store for `device`, created on first use.
    [[nodiscard]] LoraStore& for_device(int device);
    /// The store for `device`, or nullptr if it has none. Never creates.
    [[nodiscard]] LoraStore* peek(int device) const noexcept;
    /// Every device that has a store, in ordinal order.
    [[nodiscard]] std::vector<int> devices() const;

    LoraStoreSet() = default;
    LoraStoreSet(const LoraStoreSet&)            = delete;
    LoraStoreSet& operator=(const LoraStoreSet&) = delete;

private:
    std::array<std::atomic<LoraStore*>, kMaxDevices> stores_{};
    std::vector<std::unique_ptr<LoraStore>> owned_;
    mutable std::mutex mutex_;
};

/// The store for the calling thread's current CUDA device, from the engine bound
/// to this thread (the process default serves single-engine paths and tools).
[[nodiscard]] LoraStore& lora_store_for_current_device();

/// The KV generation of `slot` in the current device's store (LoraStore::slot_kv_generation),
/// 0 for the base model (a negative slot) or where no store exists. Never creates a store.
[[nodiscard]] std::uint64_t lora_slot_kv_generation(std::int32_t slot) noexcept;
/// The current device's LoraStore::kv_generation_clock, 0 where no store exists.
[[nodiscard]] std::uint64_t lora_kv_generation_clock() noexcept;

/// True when any adapter is resident, so the projection hooks skip the lookup in
/// the common case. Re-read after a load or unload.
///
/// False on a thread that has a base round open (`ScopedLoraBaseRound`), whatever
/// the engine holds: that is the whole mechanism of a base round.
[[nodiscard]] bool lora_active();
void lora_set_active(bool active);

/// Whether this engine carries the adapter machinery at all -- `lora_active()`
/// without regard to a base round. The schedules ask this to decide whether a
/// round *can* be a base round; nothing on the projection path does.
[[nodiscard]] bool lora_enabled();

/// A base round: a round none of whose tokens selects an adapter, run exactly as
/// an engine started without adapters runs it.
///
/// Arming an engine for adapters is not free for the tokens that select none.
/// The delta kernels read a slot id and exit, which is cheap, but the *routes*
/// are chosen on the host: a bound projection leaves its fused kernel for the
/// one that materialises what a delta is added to, and a sparse-MoE round with
/// a bank table takes the per-token decode kernels at every width instead of
/// the small-T and prefill families. Those choices are made at launch -- and
/// frozen into a captured graph -- so no slot id read on the device can undo
/// them, and a deployment that enabled adapters paid for them on every round,
/// including the ones serving the base model (#262).
///
/// The host does know which rows of a round selected an adapter. When none did,
/// the schedule opens one of these around the launch: `lora_active()` answers
/// false on this thread, so every hook, `lora_bound` and round publication on
/// the path stands down together and the round takes the base routes. It is a
/// property of the launch, so graphs are captured per flavor and a replay is
/// only ever handed a round of the flavor it was captured for.
///
/// Thread-local for the reason `LoraRound` is: the hooks sit inside variant
/// methods whose signatures the family shares.
class ScopedLoraBaseRound {
public:
    explicit ScopedLoraBaseRound(bool base) noexcept;
    ~ScopedLoraBaseRound();
    ScopedLoraBaseRound(const ScopedLoraBaseRound&)            = delete;
    ScopedLoraBaseRound& operator=(const ScopedLoraBaseRound&) = delete;

private:
    bool previous_;
};
/// Whether the calling thread has a base round open.
[[nodiscard]] bool lora_base_round() noexcept;

/// The round's adapter selection, published by the decode schedule and read by
/// the projection hooks.
///
/// It is a thread-local rather than a parameter because the hooks sit inside
/// variant methods whose signatures the family shares; threading a round context
/// through all of them would change every target's interface to serve one
/// feature. Both tensors are frame-resident, so a captured graph records their
/// addresses once and replays against whatever the round wrote.
struct LoraRound {
    const Tensor* slots = nullptr; ///< I32 [tokens], -1 for base-model tokens
    /// One slot for every column, used when `slots` is null. A prefill chunk is
    /// exactly this: all of its columns belong to the request being prefilled, so
    /// a vector would hold one value repeated and need refilling per chunk.
    /// Set when the round is uniform; the value lives in the store's device cell.
    bool uniform = false;
    Tensor scratch;                ///< BF16, at least max_rank * tokens
    /// The device cell holding the uniform round's slot, on the device this round
    /// runs on. Carried here rather than looked up per projection so that a
    /// pipeline stage reads its own device's cell without the hook asking which
    /// device it is on.
    const std::int32_t* uniform_cell = nullptr;
    bool valid() const noexcept {
        return scratch.data != nullptr && (slots != nullptr || uniform);
    }
};
void lora_set_round(const LoraRound& round);
void lora_clear_round();
[[nodiscard]] const LoraRound& lora_current_round();

inline Tensor speculative_lora_columns(const Tensor& slots, const Tensor& storage,
                                      std::int32_t width, std::int32_t batch, cudaStream_t stream) {
    Tensor columns = storage.view({static_cast<std::int32_t>(storage.numel())}).slice(0, 0, width * batch);
    if (lora_active()) {
        CUDA_CHECK(cudaMemsetAsync(columns.data, 0, columns.bytes(), stream));
        for (std::int32_t row = 0; row < batch; ++row) {
            Tensor part = columns.slice(0, row * width, width);
            ops::offset_i32_positions(part, slots.slice(0, row, 1), part, stream);
        }
    }
    return columns;
}

// Own the selection view as well as restoring the enclosing round. Subprojections
// (an output head or MTP alignment) select only their columns of a mixed batch.
class ScopedLoraColumns {
public:
    explicit ScopedLoraColumns(Tensor slots) : slots_(slots), previous_(lora_current_round()) {
        if (!lora_active()) { return; }
        auto& store = lora_store_for_current_device();
        LoraRound round;
        round.slots = &slots_;
        round.scratch = store.scratch(slots_.ne[0]);
        round.uniform_cell = store.uniform_cell();
        if (round.scratch.data == nullptr) {
            throw std::logic_error("mixed adapter round exceeds configured scratch capacity");
        }
        lora_set_round(round);
        held_ = true;
    }
    ~ScopedLoraColumns() { if (held_) { lora_set_round(previous_); } }
    ScopedLoraColumns(const ScopedLoraColumns&) = delete;
    ScopedLoraColumns& operator=(const ScopedLoraColumns&) = delete;
private:
    Tensor slots_;
    LoraRound previous_;
    bool held_ = false;
};

inline constexpr int kLoraEmbeddingPort = 800;
inline constexpr int kLoraAutomaticPort = 810;
inline constexpr int kLoraBiasPort = 900;
void lora_auto_linear(const Weight& base, const Tensor& x, Tensor& out, cudaStream_t stream);
void lora_auto_bias(const Tensor& base_bias, Tensor& out, cudaStream_t stream);
void lora_auto_embedding(const Weight& base, const Tensor& ids, Tensor& out, cudaStream_t stream);

} // namespace sinfer::ops
