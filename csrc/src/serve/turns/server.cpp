// Copyright (c) 2026 Invergent SA. SPDX-License-Identifier: Apache-2.0
//
// surogate-turns: caller turn detection with Realtime1-Mini-ATD over one WebSocket per call.
// The client streams the caller's audio (binary PCM16) and says when the assistant is heard
// ({"playing": bool}); the server answers each decoded turn event as {"type", "at"}. Step
// threads, each on its own CUDA stream, run the calls' due chunks together in model steps,
// replaying CUDA graphs where they cover the step; a call holds one preallocated context slot,
// which starts from the preroll's shared start state.
#include "graphs.h"
#include "placement.h"
#include "session.h"
#include "weights.h"
#include "../serve/api_key_file.h"
#include "../serve/audio_http.h"
#include "../serve/audio_metrics.h"
#include "../serve/websocket.h"

#include <ATen/DeviceAccelerator.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <latch>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <type_traits>

namespace {
using namespace sinfer::turns;
using sinfer::serve::audio::error;
using sinfer::serve::audio::json;
using sinfer::serve::audio::response;

const char* usage =
    "surogate-turns MODEL_DIR [--host HOST] [--port PORT] [--device N]\n"
    "  --served-model-name NAME   public model ID\n"
    "  --api-key KEY              authenticate requests\n"
    "  --api-key-file PATH        read the key from a file, keeping it off the command line\n"
    "  --max-num-seqs N|auto      concurrent calls, 1..1024 (default 8); each holds its GDN state on the\n"
    "                             GPU and its context in K/V blocks the calls share. auto: as many as\n"
    "                             the blocks that fit hold at contexts of ages spread evenly up to the\n"
    "                             hard reset limit, with a margin\n"
    "  --kv-cache-dtype auto|fp8|bf16  attention K/V storage: e4m3 with a power-of-two scale per\n"
    "                             token and head, or bf16 (default auto: bf16)\n"
    "  --kv-blocks N              K/V blocks of 64 chunks the calls share (default: as many as fit, up\n"
    "                             to those that hold every call to the hard reset limit)\n"
    "  --gpu-memory-limit-mib N   cap everything this server holds on its GPU (weights, call slots,\n"
    "                             working buffers, CUDA context); 1024 MiB of it stay free\n"
    "  --eager-theta X            default eager threshold (default: the model's theta)\n"
    "  --end-rule model|eager     default end rule: the model's end, or an end only after an eager\n"
    "  --soft-reset-chunks N      quiet context reset after N chunks (default: the model's)\n"
    "  --hard-reset-chunks N      forced context reset after N chunks (default: the model's, at most 2000)\n"
    "  --preroll-chunks N         chunks of silence before the call's audio (default: the model's)\n"
    "  --threads N                CPU threads for the log-mel front end (default 2)\n"
    "  --max-batch N              calls one model step runs together, 1..256 (default 32)\n"
    "  --step-threads N           model steps run at once, 1..8, each on its own CUDA stream and taking\n"
    "                             every call with a chunk due, up to --max-batch (default 1)\n"
    "  --cuda-graphs on|off       replay the steps' fixed-shape parts as CUDA graphs, captured at startup\n"
    "                             for every step size (default on); same results\n"
    "surogate serve --turns MODEL prepares a Hugging Face checkpoint and starts this server.\n";

constexpr std::size_t kMaxMessageBytes = 320000;  // 10 s of PCM16
constexpr int kMaxCalls = 1024;                   // --max-num-seqs
/// The close code of a call whose context needed a K/V block when none was free.
constexpr uint16_t kCloseContextMemoryFull = 4429;

/// Runs model steps on `threads` threads, in the order submitted. Each thread has its own CUDA
/// stream from the pool. A job's result (or exception) is delivered only once the thread's stream
/// has finished the job's GPU work, so the call's next job may run on any thread, and a slot that a
/// failed call gives back is idle. A step launches the same kernels on any stream, so the results
/// do not depend on the thread.
class GpuWorker {
public:
    GpuWorker(int threads, const at::Device& device) {
        // Streams come from the calling thread: a bad device fails here, as an exception.
        c10::impl::VirtualGuardImpl impl(device.type());
        std::vector<c10::Stream> streams;
        for (int i = 0; i < threads; ++i) streams.push_back(impl.getStreamFromGlobalPool(device));
        for (const c10::Stream& stream : streams) threads_.emplace_back([this, stream] { run(stream); });
    }
    ~GpuWorker() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        for (auto& thread : threads_) thread.join();
    }
    GpuWorker(const GpuWorker&) = delete;
    GpuWorker& operator=(const GpuWorker&) = delete;

    template <class F>
    auto submit(F job) -> std::future<decltype(job())> {
        using R = decltype(job());
        // The future is ready once the thread's stream is idle, whether the job returned or threw.
        auto finished = [job = std::move(job)]() mutable -> R {
            try {
                if constexpr (std::is_void_v<R>) {
                    job();
                    current_stream_->synchronize();
                } else {
                    R result = job();
                    current_stream_->synchronize();
                    return result;
                }
            } catch (...) {
                try {
                    current_stream_->synchronize();
                } catch (...) {
                    // The job's own exception is the one to report.
                }
                throw;
            }
        };
        auto task = std::make_shared<std::packaged_task<R()>>(std::move(finished));
        auto result = task->get_future();
        {
            std::lock_guard lock(mutex_);
            jobs_.emplace_back([task] { (*task)(); });
        }
        ready_.notify_one();
        return result;
    }

private:
    void run(c10::Stream stream) {
        try {
            serve(stream);
        } catch (const std::exception& e) {
            // Only the stream setup can throw here (a job's exceptions go to its future). Without this
            // thread the server cannot keep its promises: stop it.
            std::cerr << "surogate-turns: step thread: " << e.what() << std::endl;
            std::quick_exit(1);
        }
    }
    void serve(const c10::Stream& stream) {
        c10::InferenceMode guard;
        c10::StreamGuard on_stream(stream);
        current_stream_ = &stream;
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            job();  // a packaged task: an exception reaches the caller through its future
        }
    }
    static inline thread_local const c10::Stream* current_stream_ = nullptr;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> jobs_;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

/// Each step thread's CUDA graphs, captured on its stream and replayed only by it.
class ThreadGraphs {
public:
    StepGraphs* mine() {
        std::lock_guard lock(mutex_);
        const auto it = graphs_.find(std::this_thread::get_id());
        return it == graphs_.end() ? nullptr : it->second.get();
    }
    /// Some thread has graphs (a context of fewer than two chunks gets none).
    bool any() {
        std::lock_guard lock(mutex_);
        return std::any_of(graphs_.begin(), graphs_.end(),
                           [](const auto& entry) { return entry.second != nullptr && entry.second->max_batch() > 0; });
    }
    /// The calling thread's graphs (none: drops them).
    void set_mine(std::unique_ptr<StepGraphs> graphs) {
        std::unique_ptr<StepGraphs> old;
        {
            std::lock_guard lock(mutex_);
            old = std::move(graphs_[std::this_thread::get_id()]);
            graphs_[std::this_thread::get_id()] = std::move(graphs);
        }
    }

private:
    std::mutex mutex_;
    std::map<std::thread::id, std::unique_ptr<StepGraphs>> graphs_;
};

// Graphs cover steps of up to this many calls, which the default --max-batch allows; larger steps
// run without them, in the graphs' memory. Each size's graphs take capture time and device memory.
constexpr int kGraphCalls = 32;

/// Captures this thread's CUDA graphs on `pool` for steps of 1 .. `rows` calls (at most
/// kGraphCalls), replacing its earlier ones, and releases the cached memory of the capture's
/// eager passes, so that the next thread's capture has it.
void capture_graphs(const Model& model, LmPool& pool, int rows, ThreadGraphs& graphs) {
    graphs.set_mine(nullptr);  // the old graphs' memory first
    at::accelerator::emptyCache();
    graphs.set_mine(std::make_unique<StepGraphs>(model, pool, std::min(rows, kGraphCalls)));
    at::accelerator::emptyCache();
}

/// The calls' context slots: one pool, allocated once at startup. A call takes a slot and its
/// context's first K/V block; it takes further blocks as its context grows and gives them back
/// when the context resets (Session), and all of them with the slot.
class Slots {
public:
    explicit Slots(std::unique_ptr<LmPool> pool) : pool_(std::move(pool)) {
        for (int64_t i = 0; i < pool_->slots; ++i) {
            states_.push_back(std::make_unique<LmState>(pool_state(*pool_, i)));
            free_.push_back(std::size_t(i));
        }
    }
    /// A free slot holding a K/V block; none when every slot is taken or (`no_block` set) no block
    /// is free.
    std::optional<std::size_t> take(bool& no_block) {
        std::lock_guard lock(mutex_);
        no_block = false;
        if (free_.empty()) return std::nullopt;
        const std::size_t slot = free_.front();
        LmState& state = *states_[slot];
        state.length = 0;
        if (!reserve_kv(state, kTokensPerChunk)) {
            no_block = true;
            return std::nullopt;
        }
        free_.pop_front();
        return slot;
    }
    void give_back(std::size_t slot) {
        std::lock_guard lock(mutex_);
        release_kv(*states_.at(slot));
        free_.push_back(slot);
    }
    std::size_t in_use() {
        std::lock_guard lock(mutex_);
        return states_.size() - free_.size();
    }
    LmState& state(std::size_t slot) { return *states_.at(slot); }
    const LmPool& pool() const { return *pool_; }

private:
    std::unique_ptr<LmPool> pool_;
    std::vector<std::unique_ptr<LmState>> states_;
    std::deque<std::size_t> free_;
    std::mutex mutex_;
};

/// The calls' due chunks, run together: a step takes every chunk waiting when a step thread is
/// free, up to --max-batch, in the order they became due. Each call has at most one chunk
/// waiting or running.
class StepBatcher {
public:
    StepBatcher(GpuWorker& gpu, const Model& model, int max_batch, ThreadGraphs* graphs)
        : gpu_(gpu), model_(model), max_batch_(max_batch), graphs_(graphs) {}

    /// Runs `input` in a step shared with the other calls' due chunks; blocks until it is done.
    StepOutput run(const StepInput& input) {
        auto waiting = std::make_shared<Waiting>(Waiting{input, {}});
        auto result = waiting->done.get_future();
        {
            std::lock_guard lock(mutex_);
            queue_.push_back(waiting);
        }
        // One step job per chunk: a job that finds the queue empty (an earlier job took its chunk)
        // does nothing.
        (void)gpu_.submit([this] { drain(); });
        return result.get();
    }

    struct Stats {
        uint64_t steps = 0, chunks = 0;
        double seconds = 0;
        int largest = 0;
    };
    Stats stats() {
        std::lock_guard lock(mutex_);
        return stats_;
    }

private:
    struct Waiting {
        StepInput input;
        std::promise<StepOutput> done;
    };
    void drain() {
        std::vector<std::shared_ptr<Waiting>> batch;
        {
            std::lock_guard lock(mutex_);
            while (!queue_.empty() && int(batch.size()) < max_batch_) {
                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            if (batch.empty()) return;
            ++stats_.steps;
            stats_.chunks += batch.size();
            stats_.largest = std::max(stats_.largest, int(batch.size()));
        }
        std::vector<StepInput> inputs;
        for (const auto& w : batch) inputs.push_back(w->input);
        const auto started = std::chrono::steady_clock::now();
        const auto count_time = [&] {
            std::lock_guard lock(mutex_);
            stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        };
        try {
            // Returns once the step's results are on the host, after every write to the calls'
            // contexts: a call's next chunk may run on another stream.
            const std::vector<StepOutput> outs =
                model_.run_batch(inputs, nullptr, graphs_ != nullptr ? graphs_->mine() : nullptr);
            count_time();
            for (std::size_t i = 0; i < batch.size(); ++i) batch[i]->done.set_value(outs[i]);
        } catch (...) {
            // The step's GPU work ends before its calls learn of the failure and give back their slots.
            auto error = std::current_exception();
            // Each call takes the K/V blocks of its chunk before the step (Session::begin): a step
            // that finds none free is a fault, and its calls are not closed as if their context
            // memory were full.
            try {
                std::rethrow_exception(error);
            } catch (const KvPoolEmpty&) {
                error = std::make_exception_ptr(std::logic_error("turns: a step needed K/V blocks its calls had not taken"));
            } catch (...) {
            }
            try {
                c10::impl::VirtualGuardImpl impl(model_.device().type());
                impl.getStream(model_.device()).synchronize();
            } catch (...) {
            }
            count_time();
            for (const auto& w : batch) w->done.set_exception(error);
        }
    }
    GpuWorker& gpu_;
    const Model& model_;
    const int max_batch_;
    ThreadGraphs* graphs_;
    std::mutex mutex_;
    std::deque<std::shared_ptr<Waiting>> queue_;
    Stats stats_;
};

std::string seconds_text(double seconds) {
    char text[32];
    std::snprintf(text, sizeof text, "%.6f", seconds);
    return text;
}

const char* event_type(int token) {
    switch (token) {
    case kTaken: return "taken";
    case kBackchannel: return "backchannel";
    case kEager: return "eager";
    case kResumed: return "resumed";
    case kEnd: return "end";
    default: return nullptr;
    }
}

int parse_int(const std::string& flag, const std::string& text) {
    int value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc() || end != text.data() + text.size()) throw std::invalid_argument(flag + " must be an integer");
    return value;
}

/// An eager threshold: a two-chunk probability sum, so in (0, 2].
std::optional<double> parse_theta(const std::string& text) {
    std::size_t used = 0;
    double value = 0;
    try {
        value = std::stod(text, &used);
    } catch (const std::exception&) {
        return std::nullopt;
    }
    if (used != text.size() || !(value > 0.0 && value <= 2.0)) return std::nullopt;
    return value;
}

struct CallPolicy {
    double eager = 0.6;
    bool end_after_eager = false;
    bool probs = false;
};

/// Runs on each step thread before calls are accepted, so that the kernels, cuDNN plans (cached
/// per thread) and library handles exist, and the working memory of every step is reserved in
/// this thread's stream pool: `rows` calls at the longest context, a step mixing fresh and
/// continuing calls, then a continuing and a fresh step at each batch size from `rows` down to 1
/// with `every_size` (the convolutions' plans depend on it), else at `rows` only. With `graphs`,
/// the steps replay this thread's graphs where they cover them (capture_graphs), as the calls'
/// steps will, and their eager work (the attention cores, the fresh contexts' steps) reserves its
/// memory in the graphs' pool (StepGraphs::with_memory). Leaves the slots as allocated, and
/// their K/V blocks free.
void warm_up(const Model& model, LmPool& pool, int rows, bool every_size, ThreadGraphs* graphs) {
    StepGraphs* mine = graphs != nullptr ? graphs->mine() : nullptr;
    const ModelConfig& c = model.config();
    std::vector<LmState> states;
    for (int r = 0; r < rows; ++r) states.push_back(pool_state(pool, pool.shared_rows ? 0 : r));
    const at::Tensor window = at::zeros({kMels, kWindowFrames});
    const std::array<int64_t, kTokensPerChunk> ids = {c.turn_slot, c.audio_start, c.audio_pad, c.audio_pad,
                                                      c.audio_pad, c.audio_pad, c.audio_end, c.idle};
    // A step of `size` calls whose row 0 holds `first` context tokens and the others `rest`.
    const auto run = [&](int size, int64_t first, int64_t rest) {
        std::vector<StepInput> inputs;
        for (int r = 0; r < size; ++r) {
            states[std::size_t(r)].length = r == 0 ? first : rest;
            inputs.push_back(StepInput{window, ids, &states[std::size_t(r)]});
        }
        (void)model.run_batch(inputs, nullptr, mine);
    };
    // Every row's context in the same K/V blocks, as many as one context can hold (their writes
    // race, nothing reads them): row 0's. They go back once, also if a step throws.
    const int64_t room = pool.shared_rows ? pool.blocks : pool.free_blocks->free();
    if (room < 1) throw KvPoolEmpty();
    const int64_t longest = std::min(pool.capacity, room * kKvBlockTokens) - kTokensPerChunk;
    const OnExit release([&] {
        for (int r = 1; r < rows; ++r) states[std::size_t(r)].blocks.clear();
        release_kv(states[0]);
    });
    if (!reserve_kv(states[0], longest + kTokensPerChunk)) throw KvPoolEmpty();
    for (int r = 1; r < rows; ++r) states[std::size_t(r)].blocks = states[0].blocks;
    // Largest first: the caching allocator splits the blocks a larger step freed for a smaller
    // one, while a larger step can't use a smaller one's blocks and would cache new ones.
    run(rows, longest, longest);
    if (rows > 1) run(rows, 0, kTokensPerChunk);        // fresh and continuing together
    for (int size = rows; size >= (every_size ? 1 : rows); --size) {
        run(size, kTokensPerChunk, kTokensPerChunk);    // continuing
        run(size, 0, 0);                                // fresh
    }
    for (at::Tensor& conv : pool.conv) conv.zero_();
    for (at::Tensor& rec : pool.rec) rec.zero_();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model_dir, host = "127.0.0.1", device_spec = "0", name, end_rule = "model";
        std::optional<std::string> key_flag, key_file;
        std::optional<double> eager_flag;
        std::optional<int> soft_flag, hard_flag, preroll_flag;
        int port = 8080, limit = 8, threads = 2, step_threads = 1, max_batch = 32;
        bool auto_slots = false, cuda_graphs = true;
        std::size_t memory_limit = 0;
        KvDtype kv_dtype = kDefaultKvDtype;
        int64_t kv_blocks = -1;  // as many as fit
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::cout << usage;
                return 0;
            }
            auto value = [&]() {
                if (++i >= argc) throw std::invalid_argument(arg + " needs a value");
                return std::string(argv[i]);
            };
            if (arg == "--host") host = value();
            else if (arg == "--port") port = parse_int(arg, value());
            else if (arg == "--device") device_spec = value();
            else if (arg == "--served-model-name") name = value();
            else if (arg == "--api-key") key_flag = value();
            else if (arg == "--api-key-file") key_file = value();
            else if (arg == "--max-num-seqs") {
                const std::string text = value();
                auto_slots = text == "auto";
                if (!auto_slots) limit = parse_int(arg, text);
            } else if (arg == "--gpu-memory-limit-mib") {
                const int mib = parse_int(arg, value());
                if (mib < 1) throw std::invalid_argument("--gpu-memory-limit-mib must be positive");
                memory_limit = std::size_t(mib) * kMiB;
            }
            else if (arg == "--kv-cache-dtype") {
                // The LLM server's names: fp8 and fp8_e4m3 are one setting, auto the server's choice.
                const std::string text = value();
                if (text == "bf16") kv_dtype = KvDtype::BFloat16;
                else if (text == "fp8" || text == "fp8_e4m3") kv_dtype = KvDtype::Fp8E4M3;
                else if (text == "auto") kv_dtype = kDefaultKvDtype;
                else throw std::invalid_argument("--kv-cache-dtype must be auto, fp8 (fp8_e4m3) or bf16");
            } else if (arg == "--kv-blocks") {
                kv_blocks = parse_int(arg, value());
                if (kv_blocks < 1) throw std::invalid_argument("--kv-blocks must be positive");
            }
            else if (arg == "--threads") threads = parse_int(arg, value());
            else if (arg == "--step-threads") step_threads = parse_int(arg, value());
            else if (arg == "--max-batch") max_batch = parse_int(arg, value());
            else if (arg == "--soft-reset-chunks") soft_flag = parse_int(arg, value());
            else if (arg == "--hard-reset-chunks") hard_flag = parse_int(arg, value());
            else if (arg == "--preroll-chunks") preroll_flag = parse_int(arg, value());
            else if (arg == "--end-rule") end_rule = value();
            else if (arg == "--cuda-graphs") {
                const std::string text = value();
                if (text != "on" && text != "off") throw std::invalid_argument("--cuda-graphs must be on or off");
                cuda_graphs = text == "on";
            }
            else if (arg == "--eager-theta") {
                eager_flag = parse_theta(value());
                if (!eager_flag) throw std::invalid_argument("--eager-theta must be a number in (0, 2]");
            } else if (!arg.starts_with('-') && model_dir.empty()) model_dir = arg;
            else throw std::invalid_argument("unknown option: " + arg);
        }
        if (model_dir.empty()) throw std::invalid_argument(usage);
        if (port < 1 || port > 65535) throw std::invalid_argument("--port must be in 1..65535");
        if (auto_slots) limit = kMaxCalls;
        if (limit < 1 || limit > kMaxCalls)
            throw std::invalid_argument("--max-num-seqs must be in 1.." + std::to_string(kMaxCalls) + " or auto");
        if (threads < 1 || threads > 256) throw std::invalid_argument("--threads must be in 1..256");
        if (step_threads < 1 || step_threads > 8) throw std::invalid_argument("--step-threads must be in 1..8");
        if (max_batch < 1 || max_batch > 256) throw std::invalid_argument("--max-batch must be in 1..256");
        if (end_rule != "model" && end_rule != "eager") throw std::invalid_argument("--end-rule must be model or eager");
        if (device_spec == "cpu") throw std::invalid_argument("surogate-turns needs a CUDA device");
        if (name.empty()) name = model_dir;
        const std::string key = sinfer::serve::resolve_api_key(key_flag, key_file);

        // The calls' settings, checked before the weights load.
        SessionSettings defaults;
        {
            const ModelConfig config = ModelConfig::load(model_dir);
            defaults.chain = ChainSettings::released(config);
            defaults.preroll_chunks = config.preroll_chunks;
        }
        if (soft_flag) defaults.chain.soft_reset_chunks = *soft_flag;
        if (hard_flag) defaults.chain.hard_reset_chunks = *hard_flag;
        if (preroll_flag) defaults.preroll_chunks = *preroll_flag;
        const int hard = defaults.chain.hard_reset_chunks;
        if (hard < 1 || hard > kMaxChunks)
            throw std::invalid_argument("--hard-reset-chunks must be in 1.." + std::to_string(kMaxChunks));
        // A value the user did not give is the model's: say which, so a lone --hard-reset-chunks
        // that falls below the model's soft limit is understood.
        const auto below_hard = [&](const char* flag, int value, bool given) {
            if (value >= 0 && value < hard) return;
            throw std::invalid_argument(std::string(flag) + " must be in 0.." + std::to_string(hard - 1) +
                                        " (below the hard reset limit, " + std::to_string(hard) + "); it is " +
                                        std::to_string(value) + (given ? "" : ", the model's default"));
        };
        below_hard("--soft-reset-chunks", defaults.chain.soft_reset_chunks, soft_flag.has_value());
        below_hard("--preroll-chunks", defaults.preroll_chunks, preroll_flag.has_value());

        at::set_num_threads(threads);
        at::set_num_interop_threads(1);
        const at::Device device = select_device(device_spec);
        const auto visible = c10::impl::VirtualGuardImpl(device.type()).deviceCount();
        if (device.index() >= visible) {
            throw std::invalid_argument("--device " + device_spec + ": " + std::to_string(visible) +
                                        " CUDA devices are visible");
        }
        pin_numerics();
        // A step never holds more calls than there are, and each call is in at most one step, so
        // threads beyond the number of calls would never run at the same time; they would only take
        // startup time and working memory.
        max_batch = std::min(max_batch, limit);
        step_threads = std::min(step_threads, limit);
        const auto mib = [](std::size_t bytes) { return std::to_string((bytes + kMiB / 2) / kMiB) + " MiB"; };
        const std::string within =
            memory_limit != 0 ? "within --gpu-memory-limit-mib " + std::to_string(memory_limit / kMiB)
                              : "in the device's free memory";
        if (memory_limit != 0) {
            // The weights alone must fit, with the CUDA context and the free margin: refuse before
            // loading them. Of the embedding table only a few rows are loaded.
            std::size_t weights = 0;
            {
                const Checkpoint checkpoint(model_dir);
                for (const auto& [tensor, entry] : checkpoint.entries())
                    if (tensor != kEmbedTable) weights += entry.bytes;
            }
            if (weights + kFallbackContext + kPlacementMargin > memory_limit)
                throw std::invalid_argument("--gpu-memory-limit-mib " + std::to_string(memory_limit / kMiB) +
                                            " is too small: the weights take " + mib(weights) +
                                            ", plus about 512 MiB for the CUDA context and 1024 MiB kept free");
        }
        const int64_t capacity = int64_t(hard) * kTokensPerChunk;
        // Declared before the step threads, so they are joined before the model and slots go.
        std::unique_ptr<Model> model;
        std::shared_ptr<const PrerollStart> preroll;
        std::unique_ptr<Slots> slots;
        std::unique_ptr<GpuMemory> memory;
        std::unique_ptr<LmPool> pool;
        // Declared before the step threads too: their queued step jobs call into it until they are joined.
        std::unique_ptr<StepBatcher> batcher;
        ThreadGraphs graphs;
        ThreadGraphs* const use_graphs = cuda_graphs ? &graphs : nullptr;
        GpuWorker gpu(step_threads, device);
        // Context pools are allocated on the device's default stream, which no step uses: the
        // working memory the warm-ups leave cached in each step thread's stream stays there for its
        // steps. A pool's states are zeroed there too; the steps that read them run on other
        // streams, so each allocation waits for its stream.
        const auto new_pool = [&](int64_t count, int64_t blocks) {
            const c10::Stream stream = c10::impl::VirtualGuardImpl(device.type()).getDefaultStream(device);
            c10::StreamGuard on_default(stream);
            auto made = std::make_unique<LmPool>(model->lm().new_pool(count, capacity, kv_dtype, blocks));
            stream.synchronize();
            return made;
        };
        // A job on every step thread in turn: a thread busy with its job cannot take another, so the
        // latch holds every job until each thread has one. The jobs then run one at a time: a
        // warm-up is its thread's first use of the GPU libraries.
        const auto on_every_thread = [&](const std::function<void()>& job) {
            std::latch started(step_threads);
            std::mutex one_at_a_time;
            std::vector<std::future<void>> done;
            for (int i = 0; i < step_threads; ++i) {
                done.push_back(gpu.submit([&] {
                    started.arrive_and_wait();
                    std::lock_guard lock(one_at_a_time);
                    job();
                }));
            }
            // Every job ends before the latch and the lock go out of scope, also if one failed.
            for (auto& d : done) d.wait();
            for (auto& d : done) d.get();
        };
        // With `with_graphs`: every thread captures first, so the warm-ups reserve only what the
        // steps still need, in the graphs' pool.
        const auto warm_every_thread = [&](int rows, bool with_graphs) {
            if (with_graphs) on_every_thread([&] { capture_graphs(*model, *pool, rows, graphs); });
            on_every_thread([&] { warm_up(*model, *pool, rows, true, with_graphs ? use_graphs : nullptr); });
        };
        // The graphs read the pool they were captured on: they go before it does.
        const auto drop_graphs = [&] {
            if (use_graphs != nullptr) on_every_thread([&] { graphs.set_mine(nullptr); });
        };
        const auto sample = [&] { return gpu.submit([&] { return memory->sample(); }).get(); };

        // 1. The weights, then the step threads' working memory, measured with a one-slot pool that
        // stands for every row of the largest step.
        GpuMemory::Sample loaded, warm;
        std::size_t scratch = 0;
        gpu.submit([&] {
               (void)at::empty({1}, at::TensorOptions().device(device));  // this thread's CUDA context
               memory = std::make_unique<GpuMemory>(device.index());
               model = std::make_unique<Model>(model_dir, device);
               at::accelerator::emptyCache();
               loaded = memory->sample();
               // The calls' shared start: the preroll's silent chunks, once. Its state is held as the
               // weights are; the GPU libraries its steps set up count as working memory, as the
               // first warm-up's do.
               preroll = Session::preroll_start(*model, defaults, kv_dtype);
               at::accelerator::emptyCache();
               // None with fewer than two preroll chunks.
               const std::size_t start_bytes =
                   preroll != nullptr ? pool_bytes(1, preroll->state.pool->blocks, kv_dtype) : 0;
               loaded.held += start_bytes;
               loaded.free -= std::min(loaded.free, start_bytes);
               if (budget_free(loaded.free, loaded.held, memory_limit) < kPlacementMargin)
                   throw std::invalid_argument("the weights, the CUDA context and the calls' start hold " +
                                               mib(loaded.held) + ", which leaves less than 1024 MiB free " + within);
               pool = new_pool(1, -1);
               pool->shared_rows = true;
               scratch = pool_bytes(1, pool->blocks, kv_dtype);
               // The first steps load PyTorch's lazily loaded libraries, which is not safe to do from
               // several threads at once: one warm-up runs alone first, and what it takes is what
               // each further step thread will take, checked before they take it. Steps that don't
               // fit are halved: smaller steps need less working memory. This search runs without
               // graphs: device memory that larger graphs took stays held after they are destroyed,
               // so the graphs are captured once the steps' size is settled (below).
               for (;;) {
                   warm_up(*model, *pool, max_batch, true, nullptr);
                   const auto first = memory->sample();
                   const std::size_t per_thread =
                       first.held > loaded.held + scratch ? first.held - loaded.held - scratch : 0;
                   if (budget_free(first.free, first.held, memory_limit) >=
                       std::size_t(step_threads - 1) * per_thread + kPlacementMargin)
                       break;
                   if (max_batch == 1)
                       throw std::invalid_argument(
                           "the weights and " + std::to_string(step_threads) + " step threads of one call a " +
                           "step need about " + mib(loaded.held + scratch + std::size_t(step_threads) * per_thread) +
                           " with one call slot, which leaves less than 1024 MiB free " + within +
                           "; fewer --step-threads need less");
                   max_batch = std::max(1, max_batch / 2);
                   at::accelerator::emptyCache();
               }
           }).get();
        if (step_threads > 1) warm_every_thread(max_batch, false);
        warm = sample();
        std::size_t working = warm.held > loaded.held + scratch ? warm.held - loaded.held - scratch : 0;

        // 2. The call slots: as many as asked and fit, in one pool, with the step threads' working
        // memory and 1024 MiB left over. The scratch pool goes first, and with it the working
        // memory the warm-ups cached, which the warm-ups below take again. What the GPU libraries
        // keep (workspaces, loaded kernels) stays held, and the room already excludes it.
        int fit = 0, fit_most = 0;  // fit_most: the most calls with a slot and a K/V block each
        int64_t fit_blocks = 0;
        const auto fit_slots = [&] {
            drop_graphs();
            gpu.submit([&] {
                   pool.reset();
                   at::accelerator::emptyCache();
                   const auto now = memory->sample();
                   const std::size_t room = budget_free(now.free, now.held, memory_limit);
                   const std::size_t cached = warm.held > scratch + now.held ? warm.held - scratch - now.held : 0;
                   const std::size_t free_room = room > cached ? room - cached : 0;
                   const PoolPlan plan = plan_pool(free_room, hard, kv_dtype, auto_slots ? 0 : limit, kv_blocks, limit);
                   fit = plan.slots;
                   fit_blocks = plan.blocks;
                   int low = 0, high = kMaxCalls;
                   while (low < high) {
                       const int mid = (low + high + 1) / 2;
                       if (plan_pool(free_room, hard, kv_dtype, mid, kv_blocks, mid).slots == mid) low = mid;
                       else high = mid - 1;
                   }
                   fit_most = low;
               }).get();
        };
        // Measures the step threads' working memory again, on a new scratch pool.
        const auto measure = [&](bool with_graphs) {
            gpu.submit([&] {
                   pool = new_pool(1, -1);
                   pool->shared_rows = true;
               }).get();
            warm_every_thread(max_batch, with_graphs);
            warm = sample();
            working = warm.held > loaded.held + scratch ? warm.held - loaded.held - scratch : 0;
            fit_slots();
        };
        fit_slots();
        if (fit < max_batch) {
            // No step can hold more calls than there are slots. Steps of `fit` calls (or one) need
            // less working memory than the steps measured, so measure theirs: more slots may fit,
            // which then share steps of at most that many calls.
            max_batch = std::max(fit, 1);
            measure(false);
        }
        if (use_graphs != nullptr) {
            // With the graphs of steps of that size, and the steps' eager work in their pool. If
            // fewer slots fit then, the steps shrink once more.
            measure(true);
            if (fit < max_batch) {
                max_batch = std::max(fit, 1);
                measure(true);
            }
        }
        const std::string per_call = "a call slot takes about " + mib(slot_state_bytes()) + " and its context " +
                                     mib(kv_block_bytes(kv_dtype)) + " per 64 chunks";
        if (fit < 1 && auto_slots)
            throw std::invalid_argument("no call fits " + within + ": the weights and " + std::to_string(step_threads) +
                                        " step threads of up to " + std::to_string(max_batch) +
                                        " calls a step hold about " + mib(warm.held - scratch) + "; " + per_call +
                                        (kv_blocks > 0 ? " (--kv-blocks " + std::to_string(kv_blocks) + ")" : "") +
                                        ", and 1024 MiB stay free");
        if (fit < 1 && kv_blocks > 0 && fit_most < 1)
            throw std::invalid_argument("--kv-blocks " + std::to_string(kv_blocks) + " does not fit " + within +
                                        " with one call slot: the weights and " + std::to_string(step_threads) +
                                        " step threads of up to " + std::to_string(max_batch) +
                                        " calls a step hold about " + mib(warm.held - scratch) + "; " + per_call +
                                        ", and 1024 MiB stay free");
        if (fit < 1) {
            throw std::invalid_argument("--max-num-seqs " + std::to_string(limit) +
                                        (kv_blocks > 0 ? " with --kv-blocks " + std::to_string(kv_blocks) : "") +
                                        " does not fit " + within + " with " + std::to_string(step_threads) +
                                        " step threads of up to " + std::to_string(max_batch) + " calls a step: at most " +
                                        std::to_string(fit_most) + " calls fit, each with its slot and one K/V block (" +
                                        per_call + "), and 1024 MiB stay free");
        }
        limit = fit;
        max_batch = std::min(max_batch, limit);
        // Every step thread stays, and is warmed up below: each takes steps.
        gpu.submit([&] { pool = new_pool(limit, fit_blocks); }).get();
        // 3. The warm-ups again, on the calls' pool: every batch size, every thread.
        warm_every_thread(max_batch, use_graphs != nullptr);
        GpuMemory::Sample held = sample();
        // Only memory taken elsewhere on the device during startup can bring the room below the
        // margin now.
        if (budget_free(held.free, held.held, memory_limit) < kPlacementMargin)
            throw std::runtime_error("after " + std::to_string(limit) + " call slots, less than 1024 MiB stay free " +
                                     within + " (another process took device memory during startup?); start " +
                                     "again, or give --max-num-seqs a number");
        slots = std::make_unique<Slots>(std::move(pool));
        batcher = std::make_unique<StepBatcher>(gpu, *model, max_batch, use_graphs);
        const CallPolicy server_policy{eager_flag.value_or(defaults.chain.aggregator.theta), end_rule == "eager", false};
        if (!held.attributed)
            std::cerr << "surogate-turns: NVML cannot attribute this process's GPU memory (" << memory->note()
                      << "); counting every allocation on the device since startup, plus 512 MiB for the CUDA "
                         "context\n";
        std::cerr << "surogate-turns: holds " << mib(held.held) << " on " << device
                  << (memory_limit != 0 ? " of --gpu-memory-limit-mib " + std::to_string(memory_limit / kMiB)
                                        : ", " + mib(held.free) + " of the device free")
                  << ": " << mib(model->weight_bytes()) << " of weights, " << limit << " call slots"
                  << (auto_slots ? " (auto)" : "") << " of up to " << defaults.chain.hard_reset_chunks
                  << " chunks sharing " << slots->pool().blocks << " K/V blocks of 64 chunks ("
                  << (kv_dtype == KvDtype::Fp8E4M3 ? "fp8" : "bf16") << ", "
                  << mib(std::size_t(slots->pool().blocks) * kv_block_bytes(kv_dtype)) << "), "
                  << step_threads << " step threads of up to " << max_batch << " calls (about " << mib(working)
                  << " of working memory" << (use_graphs != nullptr && graphs.any() ? ", with CUDA graphs" : "") << "); eager "
                  << server_policy.eager << ", end " << end_rule << '\n';
        if (const int64_t need = auto_blocks_needed(limit, hard); !auto_slots && slots->pool().blocks < need)
            std::cerr << "surogate-turns: warning: " << limit << " calls share " << slots->pool().blocks
                      << " K/V blocks, and calls of ages spread evenly up to the hard reset limit need about "
                      << need << " (the rule of --max-num-seqs auto): when the calls' contexts hold every block, "
                         "a call whose context grows is closed with code 4429\n";

        const int64_t kv_total = slots->pool().blocks;
        std::atomic<uint64_t> context_full{0};
        sinfer::serve::audio::Metrics metrics(
            name, {.streams      = true,
                   .streams_help = "Open turn-detection calls, from the accepted handshake until the connection closes.",
                   .audio_help   = "Seconds of caller audio received.",
                   .extra        = [&](const std::string& model_label) {
                       const auto st = batcher->stats();
                       return "# HELP surogate_turns_steps_total Model steps run.\n"
                              "# TYPE surogate_turns_steps_total counter\n"
                              "surogate_turns_steps_total{" + model_label + "} " + std::to_string(st.steps) + "\n"
                              "# HELP surogate_turns_step_calls_total Calls' chunks run in the steps (calls per step: "
                              "this over the steps).\n"
                              "# TYPE surogate_turns_step_calls_total counter\n"
                              "surogate_turns_step_calls_total{" + model_label + "} " + std::to_string(st.chunks) + "\n"
                              "# HELP surogate_turns_step_seconds_total Seconds the steps took, from a step thread "
                              "taking its calls to their results on the host, summed over the step threads.\n"
                              "# TYPE surogate_turns_step_seconds_total counter\n"
                              "surogate_turns_step_seconds_total{" + model_label + "} " + seconds_text(st.seconds) + "\n"
                              "# HELP surogate_turns_step_calls_max Most calls one step has run.\n"
                              "# TYPE surogate_turns_step_calls_max gauge\n"
                              "surogate_turns_step_calls_max{" + model_label + "} " + std::to_string(st.largest) + "\n"
                              "# HELP surogate_turns_kv_blocks K/V blocks of 64 chunks the calls share.\n"
                              "# TYPE surogate_turns_kv_blocks gauge\n"
                              "surogate_turns_kv_blocks{" + model_label + "} " + std::to_string(kv_total) + "\n"
                              "# HELP surogate_turns_kv_blocks_used K/V blocks the open calls hold.\n"
                              "# TYPE surogate_turns_kv_blocks_used gauge\n"
                              "surogate_turns_kv_blocks_used{" + model_label + "} " +
                              std::to_string(kv_total - slots->pool().free_blocks->free()) + "\n"
                              "# HELP surogate_turns_context_full_total Calls closed (code 4429) because their "
                              "context needed a K/V block when none was free.\n"
                              "# TYPE surogate_turns_context_full_total counter\n"
                              "surogate_turns_context_full_total{" + model_label + "} " +
                              std::to_string(context_full.load()) + "\n";
                   }});
        metrics.declare_endpoint("turns");
        httplib::Server server;
        sinfer::serve::audio::configure(server, key, 64 * 1024, &metrics);
        // A call holds an HTTP thread for its whole life: room for every call and as many requests.
        const size_t http_threads = std::max<size_t>(CPPHTTPLIB_THREAD_POOL_COUNT, 2 * size_t(limit) + 8);
        server.new_task_queue = [http_threads] { return new httplib::ThreadPool(http_threads); };
        server.Get("/health", [](const auto&, auto& r) { response(r, {{"status", "ok"}}); });
        server.Get("/v1/models", [&](const auto&, auto& r) {
            response(r, {{"object", "list"},
                         {"data", json::array({{{"id", name}, {"object", "model"}, {"owned_by", "surogate"}}})}});
        });
        metrics.serve(server, [&] { metrics.set_open_streams(slots->in_use()); });

        server.Get("/v1/audio/turns", [&](const httplib::Request& q, httplib::Response& r) {
            namespace ws = sinfer::serve::websocket;
            if (const auto problem = ws::handshake_error(q)) {
                error(r, problem->message + "; open a turn-detection call as a WebSocket", problem->status);
                ws::refuse_handshake(q, r);
                return;
            }
            CallPolicy policy = server_policy;
            if (q.has_param("eager")) {
                const auto theta = parse_theta(q.get_param_value("eager"));
                if (!theta) {
                    metrics.request_done("turns", false);
                    error(r, "eager must be a number in (0, 2]", 400);
                    return;
                }
                policy.eager = *theta;
            }
            if (q.has_param("end")) {
                const std::string end = q.get_param_value("end");
                if (end != "model" && end != "eager") {
                    metrics.request_done("turns", false);
                    error(r, "end must be model or eager", 400);
                    return;
                }
                policy.end_after_eager = end == "eager";
            }
            if (q.has_param("probs")) {
                const std::string probs = q.get_param_value("probs");
                if (probs != "0" && probs != "1") {
                    metrics.request_done("turns", false);
                    error(r, "probs must be 0 or 1", 400);
                    return;
                }
                policy.probs = probs == "1";
            }
            bool no_block = false;
            const auto slot = slots->take(no_block);
            if (!slot) {
                metrics.request_done("turns", false);
                // A free slot but no free K/V block: the open calls' contexts hold every block.
                error(r, no_block ? "context memory full" : "maximum concurrent calls reached", 429);
                return;
            }
            metrics.request_done("turns", true);
            metrics.set_open_streams(slots->in_use());
            // The slot is given back with the call, or with the response if the call never runs (the
            // client left during the handshake): whichever releases this last.
            const auto owner = std::shared_ptr<void>(nullptr, [&, slot = *slot](void*) {
                slots->give_back(slot);
                metrics.set_open_streams(slots->in_use());
            });
            ws::accept(q, r, [&, policy, owner, slot = *slot](httplib::Stream& connection) {
                const auto text = [](const json& message) {
                    return message.dump(-1, ' ', false, json::error_handler_t::replace);
                };
                const auto fail = [&](const std::string& message, uint16_t code) {
                    (void)ws::send(connection, ws::Opcode::Text,
                                   text({{"type", "error"}, {"error", {{"message", message}}}}));
                    ws::close(connection, code, message);
                };
                SessionSettings settings = defaults;
                if (policy.eager != settings.chain.aggregator.theta)
                    settings.chain.aggregator.label_theta = {{kEager, policy.eager}};
                settings.chain.eager_first = policy.end_after_eager;
                std::unique_ptr<Session> session;
                const auto send_output = [&](const ChunkOutput& o) {
                    if (policy.probs) {
                        json message = {{"type", "chunk"},
                                        {"chunk", o.chunk},
                                        {"at", o.at},
                                        {"playing", o.playing},
                                        {"raw", kTurnNames[o.chain.raw]},
                                        {"decoded", kTurnNames[o.chain.decoded]},
                                        {"probs", o.step.probs},
                                        {"reset", nullptr}};
                        if (o.chain.reset) message["reset"] = o.chain.reset->reason;
                        if (!ws::send(connection, ws::Opcode::Text, text(message))) return false;
                    }
                    if (const char* type = event_type(o.chain.decoded))
                        return ws::send(connection, ws::Opcode::Text, text({{"type", type}, {"at", o.at}}));
                    return true;
                };
                // Runs every due engine chunk, one GPU job each, so other calls' chunks interleave, and
                // answers each chunk as soon as it is done. False once the client can no longer be
                // reached: its remaining audio is not run.
                const auto run_due = [&]() {
                    while (session->due()) {
                        const StepInput input = session->begin();
                        StepOutput out;
                        try {
                            out = batcher->run(input);
                        } catch (...) {
                            session->abort();
                            throw;
                        }
                        const auto result = session->finish(out);
                        if (result && !send_output(*result)) return false;
                    }
                    return true;
                };
                try {
                    gpu.submit([&] {
                           session = std::make_unique<Session>(*model, settings, slots->state(slot), preroll.get());
                       }).get();
                    (void)run_due();  // the preroll's silent chunks the start state does not hold
                    if (!ws::send(connection, ws::Opcode::Text,
                                  text({{"type", "ready"},
                                        {"sample_rate", kSampleRate},
                                        {"channels", 1},
                                        {"encoding", "pcm_s16le"},
                                        {"model", name},
                                        {"eager", policy.eager},
                                        {"end", policy.end_after_eager ? "eager" : "model"}})))
                        return;
                    std::vector<int16_t> pcm;
                    for (;;) {
                        ws::Failure failure;
                        auto message = ws::receive(connection, kMaxMessageBytes, &failure);
                        if (!message) {
                            if (failure.code != 0) fail(failure.reason, failure.code);
                            else ws::close(connection, 1001, "connection lost or idle");
                            return;
                        }
                        if (message->opcode == ws::Opcode::Close) {
                            ws::close(connection, 1000);
                            return;
                        }
                        if (message->opcode == ws::Opcode::Text) {
                            const auto control = json::parse(message->payload, nullptr, false);
                            if (!control.is_object() || !control.contains("playing") ||
                                !control["playing"].is_boolean()) {
                                fail("send PCM16 audio as binary messages and {\"playing\": true|false} as text",
                                     1007);
                                return;
                            }
                            session->set_playing(control["playing"].get<bool>());
                            continue;
                        }
                        const std::string& body = message->payload;
                        if (body.size() % 2) {
                            fail("send whole little-endian PCM16 samples, at most 10 seconds per message", 1007);
                            return;
                        }
                        pcm.resize(body.size() / 2);
                        for (std::size_t i = 0; i < pcm.size(); ++i) {
                            pcm[i] = static_cast<int16_t>(uint16_t(static_cast<unsigned char>(body[2 * i])) |
                                                          uint16_t(static_cast<unsigned char>(body[2 * i + 1]) << 8));
                        }
                        session->append_pcm16(pcm.data(), pcm.size());
                        metrics.add_audio_seconds(double(pcm.size()) / kSampleRate);
                        if (!run_due()) return;
                    }
                } catch (const KvPoolEmpty&) {
                    // Its context grew and the calls' K/V blocks are all held: this call ends, the
                    // others go on.
                    ++context_full;
                    fail("context memory full", kCloseContextMemoryFull);
                } catch (const std::exception& e) {
                    // what() may carry a backtrace with source paths (c10::Error): logged, not sent.
                    std::cerr << "surogate-turns: call: " << e.what() << '\n';
                    fail("turn detection failed", 1011);
                }
            });
        });
        std::cerr << "surogate-turns: serving " << name << " on " << host << ':' << port
                  << " (Realtime1-Mini-ATD, built with Fish Audio)\n";
        if (!server.listen(host, port)) throw std::runtime_error("cannot bind turn-detection server");
    } catch (const std::exception& e) {
        std::cerr << "surogate-turns: " << e.what() << '\n';
        return 1;
    }
}
