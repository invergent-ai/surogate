#pragma once

// Configurable request scheduling and bounded batched decode execution for every backend.

#include "core/device_memory_error.h"
#include "core/engine_context.h"
#include "api/types.h"
#include "api/ops/lora_store.h"
#include "runtime/contract/types.h"
#include "runtime/engine/admission_policy.h"
#include "runtime/engine/kv_admission_policy.h"
#include "runtime/engine/request_memory.h"
#include "runtime/generation/generation_budget.h"
#include "runtime/generation/readout_policy.h"
#include "api/family/frontend.h"
#include "api/family/prepared_prompt.h"

#include <algorithm>
#include <numeric>
#include <array>
#include <bit>
#include <cassert>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/limits.h"
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>
#include <utility>
#include <vector>

namespace sinfer::runtime {

template <class Instance>
class ConcurrentExecutor {
    struct Request;
    friend struct ConcurrentExecutorTestAccess;

public:
    using Package  = typename Instance::Package;
    using Program  = typename Package::Program;
    using BasePlan = typename Package::RequestBasePlan;
    using Plan     = typename Package::RequestPlan;
    // Pipeline programs (runtime/engine/pipeline_instance.h) expose per-group rounds; the
    // worker loop then keeps several groups in flight across the stages (step C3).
    static constexpr bool kPipelined = requires(typename Package::Program& p) { p.tick(); p.group_count(); };
    // --kv-admission ondemand needs the program to grow lanes and hand back what a recompute
    // needs; a pipeline's stages do not, and keep the reservation at admission.
    static constexpr bool kOnDemandCapable =
        !kPipelined && requires(typename Package::Program& p, std::uint32_t lane,
                                const KvAdmissionOptions& options) {
            p.configure_kv_admission(options);
            p.kv_on_demand();
            p.grow_lane_kv(lane);
            p.capture_resume_state(lane);
            p.lane_kv_tokens(lane);
            p.kv_growth_refusals();
        };
    using Clock    = std::chrono::steady_clock;

    /// The KV pool takes a retained lane back: its conversation goes to the host prefix tier
    /// where the program has one (--prefix-cache-host-gb), else it is evicted.
    void take_back_retained_lane(std::uint32_t lane) noexcept {
        if constexpr (requires(typename Package::Program& p) { p.spill_retained_lane(std::uint32_t{}); }) {
            instance_.program->spill_retained_lane(lane);
        } else {
            instance_.program->evict_retained_lane(lane);
        }
    }

    /// Window KV: SUROGATE_SERVE_KV_IDLE_RELEASE=0 turns the two idle-KV releases below off (the
    /// behaviour before them: a short head with nothing running is refused, one whose second pass
    /// counted only shared prefixes is retried until it expires). A test / rollback switch.
    static bool idle_kv_release_enabled() noexcept {
        static const bool enabled = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_KV_IDLE_RELEASE");
            return raw == nullptr || std::strcmp(raw, "0") != 0;
        }();
        return enabled;
    }

    /// Window KV: the shared-prefix cache's entries go (pages a running or retained fork borrows stay
    /// with it), and every lane re-plans: a plan that forks a dropped entry would keep its pages.
    /// Returns false when this program has no shared-prefix cache.
    bool drop_shared_prefixes_for_admission() noexcept {
        if (!idle_kv_release_enabled()) { return false; }
        if constexpr (requires(typename Package::Program& p) { p.drop_shared_prefixes(); }) {
            instance_.program->drop_shared_prefixes();
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { invalidate_lane_plans(lane); }
            return true;
        } else {
            return false;
        }
    }

    /// Window KV: nothing runs (or nothing is active) and the queue head fits on no lane, not even
    /// after the other retained lanes go -- the second pass of find_admission_lane keeps the lane
    /// it would take with everything that lane borrows, and only evicting another lane dropped the
    /// shared prefixes. What still holds pages is idle KV: the shared prefixes and the retained
    /// lanes, the head's own candidate lane included (--max-num-seqs 1 refused every request that
    /// needed the pages its own retained conversation held). Gives back one piece -- the shared
    /// prefixes once per head, then the retained lane released longest ago, to the host tier
    /// where there is one -- and returns true; the head re-plans and tries again. False when
    /// nothing idle is left, and only then is the head refused.
    bool release_idle_kv_for_head(const std::shared_ptr<Request>& head) {
        if (!idle_kv_release_enabled()) { return false; }
        if (idle_release_head_ != head->id) {
            idle_release_head_ = head->id;
            if (drop_shared_prefixes_for_admission()) { return true; }
        }
        std::optional<std::uint32_t> oldest;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr && instance_.program->has_retained_lane(lane) &&
                (!oldest || lane_released_at_[lane] < lane_released_at_[*oldest])) {
                oldest = lane;
            }
        }
        if (!oldest) { return false; }
        take_back_retained_lane(*oldest);
        invalidate_lane_plans(*oldest);
        return true;
    }
    std::uint64_t idle_release_head_ = ~std::uint64_t{0}; ///< the head the shared prefixes last went for

    ConcurrentExecutor(Instance& instance, const EngineOptions& options)
        : instance_(instance), max_concurrency_(options.max_concurrency),
          max_round_rows_(decode_batch_capacity(options.max_concurrency, options.speculative.backend)),
          speculative_backend_(options.speculative.backend),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          admission_capacity_(instance.program->admission_capacity()) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            options.max_pending_requests == 0 || pending_timeout_.count() <= 0) {
            throw std::invalid_argument("concurrent executor bounds are invalid");
        }
        if (admission_capacity_.active_lanes != max_concurrency_ ||
            admission_capacity_.main_kv_pages == 0) {
            throw std::logic_error("target admission capacity does not match the Engine");
        }
        if constexpr (kOnDemandCapable) {
            instance.program->configure_kv_admission(options.kv_admission);
            kv_on_demand_ = instance.program->kv_on_demand();
            // Readable before the first round publishes (the server_start record is written at attach).
            published_stats_.kv_on_demand = kv_on_demand_ ? 1U : 0U;
        }
        kv_forced_preemption_ = parse_kv_forced_preemption(std::getenv("SUROGATE_SERVE_KV_FORCE_PREEMPT"));
        kv_media_limit_       = options.media_live_bytes / 2;
        {
            const char* why = options.kv_admission.mode == KvAdmission::Reserve ? "" :
                              kPipelined ? " (a pipeline reserves)" :
                              !kv_on_demand_ && options.speculative.backend == SpeculativeBackend::DFlash
                                  ? " (DFlash reserves)" : "";
            std::fprintf(stderr,
                         "kv-admission: %s%s (headroom %u tokens, watermark %.3f of %u pages)\n",
                         kv_on_demand_ ? "ondemand" : "reserve", why,
                         options.kv_admission.headroom_tokens, options.kv_admission.watermark,
                         admission_capacity_.main_kv_pages);
        }
        slots_.resize(max_concurrency_);
        kv_stalled_.assign(max_concurrency_, 0);
        lane_plan_versions_.resize(max_concurrency_);
        lane_released_at_.resize(max_concurrency_);
        cancellation_snapshot_.resize(max_concurrency_);
        ops_context_ = options.ops_context;
        // A thread's CUDA device is its own. Everything this engine owns was allocated on the
        // device the options name, so the thread that launches against it has to be on that
        // device too -- otherwise the launches go to whatever the process default is, which is
        // device 0, and only a run that asked for device 0 works by coincidence.
        device_ = options.devices.empty() ? options.device
                                          : options.devices.front();
        worker_ = std::thread([this] { worker_loop(); });
    }

    /// Refuse new submissions while asleep. The caller drains in-flight work
    /// first; holding the execution mutex during the transition guarantees the
    /// worker loop is parked, not mid-round.
    void set_asleep(bool asleep) {
        {
            std::lock_guard lock(queue_mutex_);
            asleep_ = asleep;
            accepting_ = !asleep;
        }
        queue_cv_.notify_all();
    }
    void begin_sleep() {
        std::lock_guard lock(queue_mutex_);
        accepting_ = false;
    }
    [[nodiscard]] bool asleep() const {
        std::lock_guard lock(queue_mutex_);
        return asleep_;
    }
    [[nodiscard]] std::unique_lock<std::mutex> pause_execution() {
        return std::unique_lock<std::mutex>(execution_mutex_);
    }
    /// pause_execution for a caller that must get in at the next round boundary even while the
    /// engine is busy (an in-place adapter swap): a worker that just let the lock go would
    /// otherwise take it again at once, round after round. The worker yields while one waits.
    [[nodiscard]] std::unique_lock<std::mutex> pause_execution_promptly() {
        pause_waiters_.fetch_add(1, std::memory_order_acq_rel);
        std::unique_lock<std::mutex> lock(execution_mutex_);
        pause_waiters_.fetch_sub(1, std::memory_order_acq_rel);
        return lock;
    }

    /// While a group is open on this thread, this executor's submissions are held back and join
    /// the queue together when it closes, in one step, so admission sees a batch (a decision's
    /// rows) whole and prefills its rows together. Pausing execution did that before, but a busy
    /// worker takes the execution lock again at once, so a submission that waited on it arrived
    /// only when the engine had gone idle -- one decision at a time (#14).
    class SubmissionGroup {
    public:
        explicit SubmissionGroup(ConcurrentExecutor& owner)
            : owner_(owner), previous_(std::exchange(open_group_, this)) {}
        ~SubmissionGroup() {
            assert(open_group_ == this && "submission groups close in the order they opened");
            open_group_ = previous_;
            owner_.enqueue_group(held_);
        }
        SubmissionGroup(const SubmissionGroup&)            = delete;
        SubmissionGroup& operator=(const SubmissionGroup&) = delete;

    private:
        friend class ConcurrentExecutor;
        ConcurrentExecutor& owner_;
        SubmissionGroup* previous_;
        std::vector<std::shared_ptr<Request>> held_;
    };
    [[nodiscard]] SubmissionGroup open_group() { return SubmissionGroup(*this); }
    /// Give back what idling holds: every retained (prefix-cache) lane is evicted, so an
    /// elastic pool's granules can go back. Runs between rounds; the scheduler calls it on an
    /// idle model before it would sleep one.
    void shrink_kv() {
        auto paused = pause_execution();
        // Adapter updates may drain only that adapter while other lanes remain
        // active. Archived state must be invalidated independently of idle lanes.
        instance_.program->evict_archived_prefixes();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr && instance_.program->has_retained_lane(lane)) {
                instance_.program->evict_retained_lane(lane);
                invalidate_lane_plans(lane);
            }
        }
        instance_.program->kv_settle();
    }
    [[nodiscard]] bool any_active_lane() const {
        std::lock_guard lock(queue_mutex_);
        if (!pending_.empty()) { return true; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) { return true; }
        }
        return false;
    }

    ~ConcurrentExecutor() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) { worker_.join(); }
    }

    ConcurrentExecutor(const ConcurrentExecutor&)            = delete;
    ConcurrentExecutor& operator=(const ConcurrentExecutor&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            ConcurrentExecutor* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(ConcurrentExecutor& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        ConcurrentExecutor* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class ConcurrentExecutor;
    };

    Submission submit(family::PreparedPrompt prompt, PromptSummary prompt_summary,
                      double prepare_seconds, ResolvedRequestOptions options,
                      Clock::time_point pending_deadline = {}, std::shared_ptr<void> lifetime = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        std::uint64_t request_id = 0;
        // A reserved place is already counted in outstanding_ (reserve()), and goes back to its
        // reservation rather than to the queue.
        const std::shared_ptr<SubmissionReservation> reservation =
            options.execution.reservation && options.execution.reservation->issuer() == this &&
                    options.execution.reservation->take()
                ? options.execution.reservation : nullptr;
        // Another executor's places, or none left: this request takes an ordinary place, and
        // keeps no reference to places it does not use.
        if (!reservation) { options.execution.reservation.reset(); }
        {
            std::lock_guard lock(queue_mutex_);
            if (!accepting_ || stopping_ || failed_) {
                if (reservation) { reservation->give_back(); }
                if (!accepting_) {
                    throw RequestError(RequestErrorKind::Unavailable,
                                       "the model is asleep; wake it with POST /wake_up");
                }
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (!reservation) {
                // The places the oldest waiting reservation needs are spoken for.
                const std::size_t spoken = reservation_waiters_.empty() ? 0 : reservation_waiters_.front().count;
                if (outstanding_ + spoken >= max_outstanding_) {
                    throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
                }
                ++outstanding_;
            }
            request_id = next_request_id_++;
        }

        std::shared_ptr<Request> request;
        bool grouped = false;
        try {
            auto output = instance_.loaded->frontend.make_output_session(prompt, options.stop,
                                                                         options.output);
            request = std::make_shared<Request>(request_id, std::move(prompt), std::move(output),
                                                prompt_summary, prepare_seconds, std::move(options),
                                                pending_deadline, submitted, std::move(lifetime));
            request->place = reservation;
            for (SubmissionGroup* group = open_group_; group != nullptr && !grouped; group = group->previous_) {
                if (&group->owner_ == this) {
                    group->held_.push_back(request); // joins the queue with its group
                    grouped = true;
                }
            }
        } catch (...) {
            if (reservation) { reservation->give_back(); } else { release_reserved_capacity(); }
            throw;
        }
        if (grouped) { return Submission(*this, std::move(request)); }
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                if (reservation) {
                    reservation->give_back();
                } else {
                    --outstanding_;
                }
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            pending_.push_back(request);
        }
        queue_cv_.notify_one();
        return Submission(*this, std::move(request));
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        MemorySummary out                      = instance_.program->memory_summary();
        out.request_transient                  = instance_.request_memory.summary();
        const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
        out.kv_capacity_mode                   = resolution.mode;
        out.kv_capacity_page_groups            = resolution.main_page_groups;
        out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
        out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
        out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
        out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
        out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
        out.kv_capacity_headroom_bytes         = resolution.automatic_headroom_bytes;
        out.planned_slack_bytes                = resolution.planned_slack_bytes;
        return out;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        RuntimeStats stats;
        {
            std::lock_guard lock(stats_mutex_);
            stats = published_stats_;
        }
        // Read live: callers wait in reserve() while the worker, which publishes, may be idle.
        std::lock_guard lock(queue_mutex_);
        stats.reserving_requests = static_cast<std::uint32_t>(reservation_waiters_.size());
        return stats;
    }

    /// False once the worker loop has ended on a fatal error: every request from then on is
    /// refused, so the server reports itself unhealthy and exits (see `Engine::healthy`).
    [[nodiscard]] bool worker_alive() const {
        std::lock_guard lock(queue_mutex_);
        return !failed_;
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
            instance_.request_memory.reset_peak();
        } catch (...) {}
    }

    /// Queue places taken for submissions that follow (Engine::reserve_submissions): a
    /// multi-question decision takes the places its rows will need before its shared prefix runs,
    /// so it never finds the queue full after that prefix has run on the GPU (#14). Waits for the
    /// places until `deadline`, or until `cancelled` says the caller has gone.
    [[nodiscard]] std::shared_ptr<SubmissionReservation>
    reserve(std::uint32_t count, Clock::time_point deadline, const std::function<bool()>& cancelled) {
        class Places final : public SubmissionReservation {
        public:
            explicit Places(ConcurrentExecutor& owner) : owner_(owner) {}
            // Every submission that took a place holds this reservation, so they have all
            // given their places back by now.
            ~Places() override {
                if (count_ != 0) { owner_.release_reserved_capacity(count_); }
            }
            /// The places are counted in outstanding_ from here on (under queue_mutex_).
            void grant(std::uint32_t count) noexcept {
                count_ = count;
                left_.store(count);
            }
            bool take() noexcept override {
                for (std::uint32_t left = left_.load(); left != 0;) {
                    if (left_.compare_exchange_weak(left, left - 1)) { return true; }
                }
                return false;
            }
            void give_back() noexcept override { left_.fetch_add(1); }
            const void* issuer() const noexcept override { return &owner_; }

        private:
            ConcurrentExecutor& owner_;
            std::uint32_t count_ = 0;
            std::atomic<std::uint32_t> left_{0};
        };
        if (count == 0 || count > max_outstanding_) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is too small");
        }
        // Allocated first, so nothing can fail between counting the places and handing them out.
        auto places = std::make_shared<Places>(*this);
        std::unique_lock lock(queue_mutex_);
        // First come, first served: only the oldest waiting reservation may take places, and the
        // places it waits for are spoken for (submit), so a stream of single requests cannot
        // starve it.
        const std::uint64_t ticket = next_reservation_ticket_++;
        reservation_waiters_.push_back(ReservationWaiter{ticket, count});
        struct Leave { // leaves the line on every exit, a timeout or a cancel included
            ConcurrentExecutor& owner;
            std::unique_lock<std::mutex>& lock;
            std::uint64_t ticket;
            ~Leave() {
                if (!lock.owns_lock()) { lock.lock(); }
                auto& line = owner.reservation_waiters_;
                line.erase(std::find_if(line.begin(), line.end(),
                                        [&](const ReservationWaiter& w) { return w.ticket == ticket; }));
                owner.places_cv_.notify_all();
            }
        };
        {
            const Leave leave{*this, lock, ticket};
            const auto granted = [&] {
                return reservation_waiters_.front().ticket == ticket && outstanding_ <= max_outstanding_ - count;
            };
            const auto closed = [&] { return !accepting_ || stopping_ || failed_; };
            for (;;) {
                if (!accepting_) {
                    throw RequestError(RequestErrorKind::Unavailable,
                                       "the model is asleep; wake it with POST /wake_up");
                }
                if (stopping_ || failed_) {
                    throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
                }
                if (granted()) { break; }
                if (Clock::now() >= deadline) {
                    throw RequestError(RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting for queue places");
                }
                lock.unlock(); // the caller's callback may take its own locks
                const bool gone = cancelled && cancelled();
                lock.lock();
                if (gone) { throw RequestError(RequestErrorKind::Cancelled, "inference request was cancelled"); }
                // Places freed while the callback ran are seen at once: the predicate is checked
                // before waiting.
                places_cv_.wait_for(lock, std::chrono::milliseconds(20), [&] { return granted() || closed(); });
            }
            outstanding_ += count;
            places->grant(count);
        }
        return places;
    }

private:
    void publish_runtime_stats() {
        RuntimeStats snapshot = cumulative_stats_;
        {
            std::lock_guard lock(queue_mutex_);
            snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
        }
        snapshot.prefilling_requests = static_cast<std::uint32_t>(prefill_lanes_.size());
        const auto kv                       = instance_.program->kv_occupancy();
        snapshot.kv_pages                   = kv.page_group_count;
        snapshot.kv_pages_entitled          = kv.entitled_pages;
        snapshot.kv_pages_in_use            = kv.pages_in_use;
        snapshot.kv_granule_pages           = kv.granule_pages;
        snapshot.kv_pages_resident_at_granule = kv.resident_pages_at_granule;
        snapshot.kv_pages_mapped            = kv.mapped_pages;
        snapshot.kv_page_bytes              = kv.page_bytes;
        snapshot.kv_window_mapped_pages     = kv.window_mapped_pages;
        snapshot.kv_window_charged_pages    = kv.window_charged_pages;
        snapshot.kv_window_floor_pages      = kv.window_floor_pages;
        snapshot.kv_window_granule_pages    = kv.window_granule_pages;
        snapshot.kv_window_page_bytes       = kv.window_page_bytes;
        snapshot.device_oom_rounds          = device_oom_rounds_;
        snapshot.kv_capacity_pages          = kv.capacity_pages;
        snapshot.kv_on_demand               = kv_on_demand_ ? 1U : 0U;
        if constexpr (kOnDemandCapable) {
            snapshot.kv_growth_refusals = instance_.program->kv_growth_refusals();
        }
        if constexpr (requires(const typename Package::Program& p) { p.host_kv_stats(); }) {
            snapshot.host_kv = instance_.program->host_kv_stats();
        }
        {
            std::lock_guard lock(queue_mutex_);
            for (const auto& waiting : pending_) {
                snapshot.kv_preempted_waiting += waiting->kv_preemptions != 0 ? 1U : 0U;
            }
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            ++snapshot.running_requests;
            if (slots_[lane]->decode_ready) { ++snapshot.decode_ready_requests; }
        }
        std::lock_guard lock(stats_mutex_);
        published_stats_ = snapshot;
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            ConcurrentExecutor* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        std::vector<OutputDelta> events;
        bool prompt_ready_sent = false;
        for (;;) {
            events.clear();
            bool done = false;
            std::optional<std::uint32_t> prompt_ready;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10),
                                     [&] { return request->done || !request->events.empty(); });
                events.swap(request->events);
                done         = request->done;
                prompt_ready = request->prompt_ready;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (prompt_ready && !prompt_ready_sent) {
                        prompt_ready_sent = true;
                        sink->prompt_ready(*prompt_ready);
                    }
                    for (OutputDelta& event : events) {
                        if (event.scores) sink->publish_scores(std::move(*event.scores));
                        else sink->publish(std::move(event));
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    queue_cv_.notify_one();
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        queue_cv_.notify_one();
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    queue_cv_.notify_one();
                }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    struct Request {
        Request(std::uint64_t request_identity, family::PreparedPrompt input,
                family::OutputSession output_session, PromptSummary summary,
                double frontend_seconds, ResolvedRequestOptions request_options,
                Clock::time_point limit, Clock::time_point submit_time, std::shared_ptr<void> execution_lifetime)
            : id(request_identity), prompt(std::move(input)), output(std::move(output_session)),
              prompt_summary(summary), prepare_seconds(frontend_seconds),
              options(std::move(request_options)), deadline(limit), submitted(submit_time),
              lifetime(std::move(execution_lifetime)) {}

        const std::uint64_t id;
        family::PreparedPrompt prompt;
        family::OutputSession output;
        PromptSummary prompt_summary;
        double prepare_seconds = 0.0;
        ResolvedRequestOptions options;
        Clock::time_point deadline;
        Clock::time_point submitted;
        std::optional<Clock::time_point> admitted; ///< first given a lane
        std::shared_ptr<void> lifetime;
        std::optional<Clock::time_point> first_token;
        std::optional<GenerationBudget> budget;
        std::optional<BeginSummary> begin;
        std::vector<TokenId> generated;
        /// One per entry of `generated`, from the round that sampled it. A route
        /// that does not produce them contributes nothing, so this is either empty
        /// or exactly as long as `generated` -- never partly filled, which would
        /// silently misalign a client reading the two together.
        std::vector<float> generated_logprobs;
        /// Runs of {first index into `generated`, adapter version}; see GenerationResult.
        std::vector<std::array<std::uint32_t, 2>> lora_versions;
        std::size_t scores_published = 0;
        bool prompt_scores_published = false;
        std::string content;
        std::string reasoning;
        std::string tool_content;
        std::optional<std::uint32_t> lane;
        std::atomic<bool> cancelled{false};
        bool decode_ready = false;
        /// The prompt's prefix-cache reuse, published under `mutex` when its prefill completes
        /// so the consumer thread can hand it to the sink before the first output.
        std::optional<std::uint32_t> prompt_ready;

        // --kv-admission ondemand. The prompt as it arrived, kept while the request may be
        // preempted (its media payloads too): a resume prefills it again followed by what was
        // generated. Times preempted, and the timings and speculative counts of the lanes it
        // ran on before, which its result adds up.
        bool kv_preemptable = false;
        std::optional<family::PreparedPrompt> kv_original_prompt;
        /// Bytes of prepared media `kv_original_prompt` keeps alive (they count against the
        /// frontend's --media-live-mib budget until the request completes).
        std::size_t kv_retained_media = 0;
        std::uint32_t kv_preemptions = 0;
        std::optional<GenerationTimings> kv_carried_timings;
        std::optional<SpeculativeStats> kv_carried_speculative;

        std::optional<BasePlan> base_plan;
        std::vector<std::optional<Plan>> lane_plans;
        std::vector<std::uint64_t> lane_plan_versions;
        AdmissionResources admission_resources;
        std::uint64_t remaining_service_work = 0;
        /// Prompt tokens its prefill has still to compute, and the size class it was staged in
        /// (`stage_prefill`).
        std::uint32_t prefill_remaining      = 0;
        std::uint32_t prefill_class          = 0;
        std::uint64_t backfill_epoch         = 0;
        BackfillClass backfill_class         = BackfillClass::None;

        std::mutex mutex;
        std::condition_variable cv;
        std::vector<OutputDelta> events;
        GenerationResult result;
        std::exception_ptr error;
        bool done              = false;
        bool consumer_released = false;
        bool capacity_released = false;
        /// The reservation this request's queue place came from, if any (Engine::reserve_submissions).
        std::shared_ptr<SubmissionReservation> place;
    };

    struct RoundMembership {
        std::array<std::uint32_t, kMaximumBatchColumns> lanes{};
        std::array<RoundBudget, kMaximumBatchColumns> budgets{};
        std::size_t size = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const RoundBudget> budget_span() const noexcept {
            return {budgets.data(), size};
        }
    };

    struct ActiveAdmissionSet {
        std::vector<ActiveAdmissionSnapshot> requests;
        std::size_t size = 0;

        [[nodiscard]] std::span<const ActiveAdmissionSnapshot> span() const noexcept {
            return {requests.data(), size};
        }
    };

    enum class AdmissionProgress : std::uint8_t {
        None,
        ControlProgress,
        RanGpuUnit,
    };

    struct LaneChoice {
        std::uint32_t lane  = 0;
        bool evict_retained = false;
    };

    void append_output(const std::shared_ptr<Request>& request,
                       family::PublishedOutput output) {
        if (output.empty()) { return; }
        {
            std::lock_guard lock(request->mutex);
            for (OutputDelta& delta : output) {
                std::string& full = delta.channel == OutputChannel::Reasoning ? request->reasoning
                    : delta.channel == OutputChannel::Tool ? request->tool_content : request->content;
                full += delta.text;
                request->events.push_back(std::move(delta));
            }
        }
        request->cv.notify_one();
    }

    void append_scores(const std::shared_ptr<Request>& request) {
        if (!request->lane || (request->options.execution.top_logprobs < 0 &&
                              request->options.execution.prompt_logprobs < 0)) return;
        if constexpr (requires { instance_.program->logprob_delta(*request->lane, 0, 0, false); }) {
            auto scores = instance_.program->logprob_delta(*request->lane, request->scores_published,
                request->generated.size(), !request->prompt_scores_published);
            request->scores_published = request->generated.size();
            request->prompt_scores_published = true;
            if (scores.prompt.empty() && scores.completion.empty()) return;
            {
                std::lock_guard lock(request->mutex);
                request->events.push_back(OutputDelta{.scores = std::move(scores)});
            }
            request->cv.notify_one();
        }
    }

    static inline thread_local SubmissionGroup* open_group_ = nullptr;

    /// A closing group's submissions join the queue in one step. The executor stopped or went to
    /// sleep meanwhile: they fail, as a submission to it would, and give their places back.
    void enqueue_group(std::vector<std::shared_ptr<Request>>& requests) noexcept {
        if (requests.empty()) { return; }
        bool refused = false;
        bool asleep  = false;
        {
            std::lock_guard lock(queue_mutex_);
            asleep  = !accepting_;
            refused = asleep || stopping_ || failed_;
            if (!refused) {
                for (auto& request : requests) { pending_.push_back(std::move(request)); }
            }
        }
        if (refused) {
            const char* why = asleep ? "the model is asleep; wake it with POST /wake_up"
                                     : "inference engine is unavailable";
            for (const auto& request : requests) {
                try {
                    complete_error(request, std::make_exception_ptr(
                                                RequestError(RequestErrorKind::Unavailable, why)));
                } catch (...) {}
            }
        }
        requests.clear();
        queue_cv_.notify_one();
    }

    void release_reserved_capacity(std::size_t places = 1) noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            outstanding_ -= std::min(outstanding_, places);
        }
        places_cv_.notify_all(); // reservations waiting for places (reserve)
    }

    /// Keep target-only readouts out of drafter prefill/verification rounds. Use the
    /// same policy as request planning, including plain and image decision readouts.
    bool is_readout(const Request& request) const noexcept {
        return target_only_readout(speculative_backend_, request.options.execution);
    }

    /// A finished request's place: back to its reservation, or to the queue.
    void release_request_capacity(const std::shared_ptr<Request>& request) noexcept {
        if (request->place) {
            request->place->give_back();
        } else {
            release_reserved_capacity();
        }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_request_capacity(request); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        // The worker has consumed/aborted the final GPU round. An abandoned
        // consumer must not release an adapter while that round still reads it.
        request->lifetime.reset();
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        request->base_plan.reset();
        // Per-lane alternatives are only needed while this request waits for admission.
        std::vector<std::optional<Plan>>{}.swap(request->lane_plans);
        std::vector<std::uint64_t>{}.swap(request->lane_plan_versions);
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        release_planning_state(request);
        release_kv_original_prompt(request);
        request->prompt = {};
        {
            std::lock_guard lock(request->mutex);
            if (request->done) { return; }
            request->error = std::move(error);
            request->done  = true;
        }
        if (mark_completed(request)) { release_request_capacity(request); }
        request->cv.notify_one();
    }

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        release_planning_state(request);
        release_kv_original_prompt(request);
        request->prompt = {};
        GenerationResult result;
        result.prompt                  = request->prompt_summary;
        result.generated_token_ids     = std::move(request->generated);
        result.token_logprobs          = std::move(request->generated_logprobs);
        result.lora_versions           = std::move(request->lora_versions);
        result.content                 = std::move(request->content);
        result.reasoning               = std::move(request->reasoning);
        result.tool_content            = std::move(request->tool_content);
        result.reasoning_tokens        = request->output.reasoning_tokens();
        result.thought_tokens          = request->output.thought_tokens();
        result.finish_reason           = reason;
        if (reason == FinishReason::StopString) {
            result.stop_sequence = request->output.matched_stop_string();
        }
        result.timings.prepare_seconds = request->prepare_seconds;
        if (request->begin) {
            result.reused_prompt_tokens = request->begin->reused_prompt_tokens;
            result.prefix_reuse_path    = request->begin->prefix_reuse_path;
        }
        if (request->lane) {
            result.timings = instance_.program->generation_timings_lane(*request->lane);
            result.timings.prepare_seconds = request->prepare_seconds;
            result.speculative = instance_.program->speculative_stats_lane(*request->lane);
            if (request->kv_carried_timings) {
                add_carried_timings(result.timings, *request->kv_carried_timings);
            }
            if (request->kv_carried_speculative) {
                add_carried_speculative(result.speculative, *request->kv_carried_speculative);
            }
            if constexpr (requires { instance_.program->collect_logprobs(*request->lane, result); }) {
                instance_.program->collect_logprobs(*request->lane, result);
            }
        }
        if (request->first_token) {
            result.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        if (request->admitted) {
            result.timings.queue_seconds =
                std::chrono::duration<double>(*request->admitted - request->submitted).count();
        }
        result.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        {
            std::lock_guard lock(request->mutex);
            if (request->done) { return; }
            request->result = std::move(result);
            request->done   = true;
        }
        if (mark_completed(request)) { release_request_capacity(request); }
        request->cv.notify_one();
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        (void)request->output.preview_terminal(FinishReason::Cancelled);
        append_output(request, request->output.commit_preview());
        complete_success(request, FinishReason::Cancelled);
    }

    /// Opens a version run at the request's next token when its adapter's version moved. Called
    /// in the worker iteration that appends the tokens of the round that just ran, which an
    /// in-place swap (it holds the execution lock) cannot split.
    static void note_lora_version(Request& request) {
        const std::int32_t slot = request.options.execution.lora_slot;
        if (slot < 0) { return; }
        const std::uint32_t version = ::sinfer::ops::lora_store_for_current_device().slot_version(slot);
        if (request.lora_versions.empty() || request.lora_versions.back()[1] != version) {
            request.lora_versions.push_back({static_cast<std::uint32_t>(request.generated.size()), version});
        }
    }

    bool resolve_round(const std::shared_ptr<Request>& request, TokenId token, float logprob,
                       bool cancel_at_boundary) {
        const std::uint32_t lane = *request->lane;
        if (cancel_at_boundary) {
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            instance_.program->abort_lane(lane);
            append_output(request, request->output.commit_preview());
            complete_success(request, FinishReason::Cancelled);
            return true;
        }

        const std::span<const TokenId> tokens(&token, 1);
        const OutputDecision decision = request->output.preview(
            tokens, request->budget->remaining(), request->budget->limit_reason());
        if (decision.accepted_tokens != 1) {
            throw std::logic_error("prefill output policy did not accept its licensed token");
        }
        note_lora_version(*request);
        request->generated.push_back(token);
        request->generated_logprobs.push_back(logprob);
        instance_.program->resolve_prefill_lane(lane, decision.finished());
        request->budget->commit(1);
        auto published = request->output.commit_preview();
        if (!request->first_token) { request->first_token = Clock::now(); }
        append_output(request, std::move(published));
        append_scores(request);
        if (decision.finished()) {
            complete_success(request, decision.finish_reason);
            return true;
        }
        return false;
    }

    void invalidate_lane_plans(std::uint32_t lane) noexcept { ++lane_plan_versions_[lane]; }

    void remove_completed_slot(std::uint32_t lane) {
        slots_[lane].reset();
        lane_released_at_[lane] = ++lane_release_clock_;
        invalidate_lane_plans(lane);
    }

    [[nodiscard]] static std::size_t prompt_media_bytes(const family::PreparedPrompt& prompt) {
        std::size_t bytes = 0;
        for (const auto& payload : family::PreparedPromptAccess::view(prompt).media_payloads) {
            if (payload) { bytes += payload->patch_elements * sizeof(std::uint16_t); }
        }
        return bytes;
    }

    void release_kv_original_prompt(const std::shared_ptr<Request>& request) noexcept {
        if (request->kv_retained_media != 0) {
            kv_media_retained_ -= std::min(kv_media_retained_, request->kv_retained_media);
            request->kv_retained_media = 0;
        }
        request->kv_original_prompt.reset();
    }

    static void add_carried_timings(GenerationTimings& into, const GenerationTimings& carried) noexcept {
        into.vision_seconds += carried.vision_seconds;
        into.prefill_seconds += carried.prefill_seconds;
        into.decode_seconds += carried.decode_seconds;
    }

    static void add_carried_speculative(SpeculativeStats& into, const SpeculativeStats& carried) {
        into.rounds += carried.rounds;
        into.drafted_tokens += carried.drafted_tokens;
        into.accepted_tokens += carried.accepted_tokens;
        into.fallback_steps += carried.fallback_steps;
        const auto add = [](std::vector<std::uint64_t>& to, const std::vector<std::uint64_t>& from) {
            if (to.size() < from.size()) { to.resize(from.size(), 0); }
            for (std::size_t i = 0; i < from.size(); ++i) { to[i] += from[i]; }
        };
        add(into.accepted_per_position, carried.accepted_per_position);
        add(into.rounds_per_draft_window, carried.rounds_per_draft_window);
    }

    // ---- --kv-admission ondemand (DESIGN-kv-admission.md) ------------------------------------

    /// Gives back one piece of idle KV for a lane that cannot grow: the retained prefix-cache lane
    /// released longest ago (spilled to the host tier when enabled; evicting it also drops the
    /// shared prefixes without touching host snapshots), or, with no lane retained, the shared
    /// prefixes and expired GPU prefixes alone, once per pass.
    bool release_idle_kv(bool& prefixes_dropped) {
        std::optional<std::uint32_t> oldest;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr && instance_.program->has_retained_lane(lane) &&
                (!oldest || lane_released_at_[lane] < lane_released_at_[*oldest])) {
                oldest = lane;
            }
        }
        if (oldest) {
            take_back_retained_lane(*oldest);
            invalidate_lane_plans(*oldest);
            prefixes_dropped = true;
            return true;
        }
        if (prefixes_dropped) { return false; }
        prefixes_dropped = true;
        if constexpr (requires(typename Package::Program& p) { p.drop_shared_prefixes(); }) {
            instance_.program->drop_shared_prefixes();
        } else {
            instance_.program->evict_archived_prefixes();
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { invalidate_lane_plans(lane); }
        return true;
    }

    /// Takes a running request off its lane and puts it back into the waiting queue, in arrival
    /// order (at the front: every waiting request arrived after it), with no admission deadline:
    /// it was admitted once. Its pages, its MTP head's pages and its recurrent state go with the
    /// lane; it resumes by prefilling its prompt followed by what it generated, and carries back
    /// what the program needs to go on exactly (KvResumeState).
    void preempt_lane(std::uint32_t lane, const char* why) {
        if constexpr (kOnDemandCapable) {
            const std::shared_ptr<Request> request = slots_[lane];
            if (request == nullptr || !request->kv_preemptable || !request->kv_original_prompt) {
                throw std::logic_error("preempted lane holds no recomputable request");
            }
            const std::uint32_t dropped   = instance_.program->lane_kv_tokens(lane);
            const std::size_t generated   = request->generated.size();
            std::shared_ptr<KvResumeState> state;
            if (generated != 0) {
                state                   = instance_.program->capture_resume_state(lane);
                state->generated_tokens = static_cast<std::uint32_t>(generated);
                GenerationTimings timings = instance_.program->generation_timings_lane(lane);
                SpeculativeStats speculative = instance_.program->speculative_stats_lane(lane);
                if (request->kv_carried_timings) { add_carried_timings(timings, *request->kv_carried_timings); }
                if (request->kv_carried_speculative) {
                    add_carried_speculative(speculative, *request->kv_carried_speculative);
                }
                request->kv_carried_timings     = timings;
                request->kv_carried_speculative = std::move(speculative);
            }
            instance_.program->abort_lane(lane);
            if (prefill_lanes_.contains(lane)) { release_prefill_owner(lane); }
            slots_[lane].reset();
            lane_released_at_[lane] = ++lane_release_clock_;
            invalidate_lane_plans(lane);

            request->lane.reset();
            request->decode_ready           = false;
            request->prefill_remaining      = 0;
            request->remaining_service_work = 0;
            request->admission_resources    = {};
            request->backfill_epoch         = 0;
            request->backfill_class         = BackfillClass::None;
            if (generated != 0) {
                request->prompt = request->kv_original_prompt->with_continuation(request->generated);
                request->options.execution.resume = std::move(state);
                request->options.execution.requested_output_tokens = request->budget->remaining();
            } else {
                // Preempted before its first token: it waits as it arrived.
                request->prompt = request->kv_original_prompt->clone();
                request->options.execution.resume.reset();
                request->budget.reset();
            }
            request->deadline = Clock::time_point::max();
            ++request->kv_preemptions;
            ++cumulative_stats_.kv_preemptions;
            cumulative_stats_.kv_recomputed_tokens += dropped;
            std::size_t waiting = 0;
            {
                std::lock_guard lock(queue_mutex_);
                std::vector<std::uint64_t> orders;
                orders.reserve(pending_.size());
                for (const auto& queued : pending_) { orders.push_back(queued->id); }
                const std::size_t at = kv_requeue_position(orders, request->id);
                pending_.insert(pending_.begin() + static_cast<std::ptrdiff_t>(at), request);
                waiting = pending_.size();
            }
            std::fprintf(stderr,
                         "kv-admission: preempted request %llu on lane %u (%s): %u KV tokens dropped, "
                         "%zu generated; %zu waiting, preemptions %llu\n",
                         static_cast<unsigned long long>(request->id), lane, why, dropped, generated,
                         waiting, static_cast<unsigned long long>(cumulative_stats_.kv_preemptions));
        } else {
            (void)lane;
            (void)why;
            throw std::logic_error("this engine cannot preempt");
        }
    }

    /// A lane that cannot grow with nothing left to give way, while the device gate is not what
    /// refused: the pages it needs are held by a GPU prefix image no lane owns.
    void fail_lane_kv(std::uint32_t lane) {
        const std::shared_ptr<Request> request = slots_[lane];
        instance_.program->abort_lane(lane);
        if (prefill_lanes_.contains(lane)) { release_prefill_owner(lane); }
        complete_error(request, std::make_exception_ptr(RequestError(
                                    RequestErrorKind::Overloaded,
                                    "insufficient KV capacity to continue while GPU prefixes are retained")));
        remove_completed_slot(lane);
    }

    /// Before each round: every decode-ready lane's entitlement covers what the round can write,
    /// growing oldest first; when the pool is short, idle KV goes, then the request that arrived
    /// last is preempted (kv_admission_policy.h).
    void ensure_decode_kv() {
        if constexpr (kOnDemandCapable) {
            std::fill(kv_stalled_.begin(), kv_stalled_.end(), 0);
            bool changed = false;
            if (kv_forced_preemption_.every != 0) {
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    const auto& request = slots_[lane];
                    if (request != nullptr && request->decode_ready && request->kv_preemptable &&
                        kv_forced_preemption_.due(request->generated.size(), request->kv_preemptions)) {
                        preempt_lane(lane, "forced by SUROGATE_SERVE_KV_FORCE_PREEMPT");
                        changed = true;
                    }
                }
            }
            std::vector<KvGrowthLane> lanes;
            bool growth = false;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr) { continue; }
                lanes.push_back(KvGrowthLane{.lane         = lane,
                                             .order        = request->id,
                                             .preemptable  = request->kv_preemptable,
                                             .needs_growth = request->decode_ready});
                growth = growth || request->decode_ready;
            }
            if (growth) {
                bool prefixes_dropped = false;
                std::uint32_t growing = 0;
                const KvGrowthHooks hooks{
                    .grow = [&](std::uint32_t lane) {
                        growing = lane;
                        return instance_.program->grow_lane_kv(lane);
                    },
                    .release_idle = [&] { return release_idle_kv(prefixes_dropped); },
                    .preempt =
                        [&](std::uint32_t lane) {
                            preempt_lane(lane, lane == growing ? "it could not grow and arrived last"
                                                               : "a request that arrived earlier needs its pages");
                        },
                };
                const KvGrowthOutcome outcome = ensure_kv_growth(std::move(lanes), hooks);
                changed = changed || !outcome.preempted.empty();
                bool all_stalled = !outcome.blocked.empty();
                for (const std::uint32_t lane : outcome.blocked) {
                    if (instance_.program->kv_under_pressure()) {
                        kv_stalled_[lane] = 1; // the device gate: memory comes back elsewhere
                    } else {
                        fail_lane_kv(lane);
                        changed = true;
                    }
                }
                for (std::uint32_t lane = 0; lane < max_concurrency_ && all_stalled; ++lane) {
                    all_stalled = slots_[lane] == nullptr || !slots_[lane]->decode_ready || kv_stalled_[lane] != 0;
                }
                if (all_stalled && prefill_lanes_.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
            if (changed) { publish_runtime_stats(); }
        }
    }

    void consume_service_work(const std::shared_ptr<Request>& request, std::uint64_t work) {
        if (work == 0) {
            throw std::logic_error("request service projection consumed zero quanta");
        }
        // Mixed-token rounds (PATCHES.md #30) legitimately take more steps
        // than the admission-time projection (smaller effective chunks plus
        // the zero-suffix finalize), so the projection saturates instead of
        // failing the engine.
        const std::uint64_t ceiling =
            request->remaining_service_work > 1 ? request->remaining_service_work - 1 : 0;
        request->remaining_service_work -= std::min<std::uint64_t>(work, ceiling);
    }

    [[nodiscard]] std::span<std::uint8_t> snapshot_cancellations() noexcept {
        auto& cancelled = cancellation_snapshot_;
        std::fill(cancelled.begin(), cancelled.end(), 0);
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    /// Stages an admitted prompt for prefill. Staged prompts share each round's window in order,
    /// so the one at the front takes all of it until it finishes; in arrival order a follow-up
    /// turn of a few thousand tokens then waited behind every new conversation's 100k-token
    /// prompt (141 s to its first token with eight agents on a DGX Spark, the prompts ahead of
    /// it ~35 s each). A prompt now goes ahead of the staged prompts in a larger size class,
    /// a class being a factor of four in tokens still to compute, and behind the rest, so
    /// prompts of similar size keep their arrival order and a long one waits only while much
    /// shorter ones are staged. SUROGATE_SERVE_PREFILL_ORDER=arrival keeps arrival order.
    /// Pipeline stages keep arrival order: every stage must run the same rounds.
    void stage_prefill(std::uint32_t lane) {
        static const bool kArrivalOrder = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_PREFILL_ORDER");
            return raw != nullptr && std::string(raw) == "arrival";
        }();
        Request& request = *slots_[lane];
        request.prefill_class =
            kPipelined || kArrivalOrder
                ? 0U
                : static_cast<std::uint32_t>(std::bit_width(request.prefill_remaining) / 2);
        std::size_t position = prefill_lanes_.size();
        for (std::size_t i = 0; i < prefill_lanes_.size(); ++i) {
            const auto& staged = slots_[prefill_lanes_.span()[i]];
            if (staged != nullptr && staged->prefill_class > request.prefill_class) {
                position = i;
                break;
            }
        }
        prefill_lanes_.insert(position, lane);
    }

    void release_prefill_owner(std::uint32_t lane) noexcept {
        prefill_lanes_.erase(lane);
        instance_.request_memory.deactivate_lane(lane);
    }

    void
    cancel_active_requests(std::span<const std::uint8_t> cancelled_at_boundary) {
        bool changed = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || !cancelled_at_boundary[lane]) { continue; }
            instance_.program->abort_lane(lane);
            if (prefill_lanes_.contains(lane)) {
                release_prefill_owner(lane);
            }
            complete_cancelled(request);
            remove_completed_slot(lane);
            changed = true;
        }
        if (changed) { publish_runtime_stats(); }
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    cancelled.push_back(*it);
                    it = pending_.erase(it);
                } else if (now >= (*it)->deadline) {
                    expired.push_back(*it);
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
        }
        if (protection_) {
            const auto removed_protected = [&](const std::shared_ptr<Request>& request) {
                return request->id == protection_->head_request_id;
            };
            if (std::any_of(cancelled.begin(), cancelled.end(), removed_protected) ||
                std::any_of(expired.begin(), expired.end(), removed_protected)) {
                protection_.reset();
            }
        }
        for (const auto& request : cancelled) { complete_cancelled(request); }
        for (const auto& request : expired) {
            complete_error(request, std::make_exception_ptr(RequestError(
                                        RequestErrorKind::QueueTimeout,
                                        "inference request expired while waiting for admission")));
        }
        if (!cancelled.empty() || !expired.empty()) { publish_runtime_stats(); }
        return have_pending;
    }

    [[nodiscard]] RoundMembership build_round_membership() const {
        RoundMembership membership;
        for (std::uint32_t offset = 0;
             offset < max_concurrency_ && membership.size < max_round_rows_; ++offset) {
            const auto lane = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(next_decode_lane_) + offset) % max_concurrency_);
            const auto& request = slots_[lane];
            if (request == nullptr || !request->decode_ready || kv_stalled_[lane] != 0) { continue; }
            if (!request->budget) {
                throw std::logic_error("decode-ready request has no generation budget");
            }
            membership.lanes[membership.size]   = lane;
            membership.budgets[membership.size] = request->budget->round_budget();
            ++membership.size;
        }
        return membership;
    }

    [[nodiscard]] ActiveAdmissionSet active_admission_set() const {
        ActiveAdmissionSet active;
        active.requests.resize(max_concurrency_);
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr) { continue; }
            if (request->admission_resources.active_lanes == 0 ||
                request->remaining_service_work == 0) {
                throw std::logic_error("active request has no admission accounting");
            }
            active.requests[active.size++] = ActiveAdmissionSnapshot{
                .request_id            = request->id,
                .resources             = request->admission_resources,
                .remaining_work_quanta = request->remaining_service_work,
                .backfill_epoch        = request->backfill_epoch,
                .backfill_class        = request->backfill_class,
            };
        }
        return active;
    }

    /// Pages the ledger can attribute to running requests. The pool's `entitled_pages` minus
    /// this is what admission cannot see -- retained GPU prefixes above all.
    [[nodiscard]] static std::uint32_t
    active_main_kv_pages(const ActiveAdmissionSet& active) noexcept {
        std::uint32_t pages = 0;
        for (const ActiveAdmissionSnapshot& request : active.span()) {
            pages += request.resources.main_kv_pages;
        }
        return pages;
    }

    void resolve_prefill_step(const std::shared_ptr<Request>& request,
                              const PrefillStepResult& step, bool cancel_at_boundary) {
        cumulative_stats_.computed_prefill_tokens += step.processed_prompt_tokens;
        request->prefill_remaining -= std::min(request->prefill_remaining, step.processed_prompt_tokens);
        consume_service_work(request, 1);
        if (cancel_at_boundary) {
            if (!request->lane) { throw std::logic_error("cancelled prefill has no request lane"); }
            const std::uint32_t lane = *request->lane;
            if (prefill_lanes_.contains(lane)) {
                release_prefill_owner(lane);
            }
            instance_.program->abort_lane(lane);
            complete_cancelled(request);
            remove_completed_slot(lane);
            return;
        }
        if (!step.complete) { return; }
        if (!request->lane) { throw std::logic_error("completed prefill has no request lane"); }
        if (prefill_lanes_.contains(*request->lane)) {
            release_prefill_owner(*request->lane);
        }
        // A request resumed after a preemption keeps what its first prefill reused: that is
        // what its prompt cost, and what its client was told.
        if (!request->begin) {
            request->begin = step.summary;
            std::lock_guard lock(request->mutex);
            request->prompt_ready = step.summary.reused_prompt_tokens;
        }
        if (step.round.tokens.size() != 1) {
            throw std::logic_error("prefill did not license exactly one token");
        }
        const float first_logprob =
            step.round.logprobs.empty() ? std::numeric_limits<float>::quiet_NaN()
                                        : step.round.logprobs.front();
        if (resolve_round(request, step.round.tokens.front(), first_logprob, false)) {
            remove_completed_slot(*request->lane);
        } else {
            request->decode_ready = true;
        }
    }

    /// One prefill step for one staged prompt: its next chunk, or, for a prompt already at its
    /// end, the zero-suffix step that samples its first token.
    void run_prefill_step(std::uint32_t lane) {
        if (!prefill_lanes_.contains(lane)) { throw std::logic_error("no request owns staged prefill"); }
        const auto request       = slots_[lane];
        if (request == nullptr || request->decode_ready) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        const PrefillStepResult step  = instance_.program->advance_prefill_lane(lane);
        const bool cancel_at_boundary = request->cancelled.load(std::memory_order_acquire);
        resolve_prefill_step(request, step, cancel_at_boundary);
        // A tower/layer slice made progress without consuming prompt tokens. Let the other
        // images reach their text stage too, so ready images can share the next packed round.
        if (!step.complete && step.processed_prompt_tokens == 0 &&
            instance_.request_memory.region(lane).data && prefill_lanes_.contains(lane)) {
            prefill_lanes_.erase(lane);
            prefill_lanes_.add(lane);
        }
        publish_runtime_stats();
    }

    [[nodiscard]] std::vector<std::shared_ptr<Request>> pending_snapshot() const {
        std::lock_guard lock(queue_mutex_);
        return {pending_.begin(), pending_.end()};
    }

    [[nodiscard]] bool erase_pending(const std::shared_ptr<Request>& request) {
        std::lock_guard lock(queue_mutex_);
        const auto it = std::find(pending_.begin(), pending_.end(), request);
        if (it == pending_.end()) { return false; }
        pending_.erase(it);
        return true;
    }

    void clear_protection_if_head(const std::shared_ptr<Request>& request) noexcept {
        if (protection_ && protection_->head_request_id == request->id) { protection_.reset(); }
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        // An image request admitted on demand keeps its prepared media for a recompute, and
        // that counts against the frontend's live-media budget until it completes: past half
        // of it, an image request takes its whole reservation instead and keeps nothing.
        if (!request->base_plan && kv_on_demand_ && request->kv_preemptions == 0 &&
            request->prompt) {
            const std::size_t media = prompt_media_bytes(request->prompt);
            request->options.execution.reserve_kv =
                media != 0 && kv_media_retained_ + media > kv_media_limit_;
        }
        if (!request->base_plan) {
            request->base_plan.emplace(
                instance_.program->plan_request_base(request->prompt, request->options.execution));
        }
        const RequestPlanSummary& summary = request->base_plan->summary();
        if (summary.admission.active_lanes != 1 || summary.service_work_quanta == 0) {
            throw std::logic_error("target request plan has invalid admission accounting");
        }
    }

    void ensure_lane_plan(const std::shared_ptr<Request>& request, std::uint32_t lane) {
        if (slots_[lane] != nullptr) { return; }
        if (request->lane_plans.empty()) {
            request->lane_plans.resize(max_concurrency_);
            request->lane_plan_versions.resize(max_concurrency_);
        }
        auto version = lane_plan_versions_[lane];
        if constexpr (requires { instance_.program->prefix_cache_revision(lane); }) {
            // Both counters only increase. A bounded snapshot cache can evict
            // another idle lane without changing its current KV allocation.
            version += instance_.program->prefix_cache_revision(lane);
        }
        if (request->lane_plan_versions[lane] == version &&
            request->lane_plans[lane]) {
            return;
        }
        request->lane_plans[lane].reset();
        request->lane_plans[lane].emplace(
            instance_.program->plan_request_for_lane(lane, request->prompt, *request->base_plan));
        request->lane_plan_versions[lane] = version;
    }

    /// SUROGATE_SERVE_ADMIT_TRACE=1: one line for each admission step that takes 5 ms or more.
    static void admit_trace_step(const char* step, std::uint64_t request_id,
                                 Clock::time_point since) {
        static const bool enabled = std::getenv("SUROGATE_SERVE_ADMIT_TRACE") != nullptr;
        if (!enabled) { return; }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        if (ms >= 5.0) {
            std::fprintf(stderr, "admit-trace: request %llu %s %.1f ms\n",
                         static_cast<unsigned long long>(request_id), step, ms);
        }
    }

    /// Window KV (SUROGATE_SERVE_KV_BLOCK_TRACE=1, diagnostics only): why the queue head is not
    /// admitted, one line each time the head, the pool's entitled pages or the running count
    /// changes -- the pool, and for each lane its plan's reuse and pages and the two lane tests --
    /// so a head that waits until it expires names what held it.
    void trace_blocked_head(const std::shared_ptr<Request>& head, const char* why) {
        static const bool enabled = std::getenv("SUROGATE_SERVE_KV_BLOCK_TRACE") != nullptr;
        if (!enabled || !head || !head->base_plan) { return; }
        const auto kv = instance_.program->kv_occupancy();
        std::uint32_t running = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { running += slots_[lane] != nullptr ? 1U : 0U; }
        const std::array<std::uint64_t, 3> key{head->id, kv.entitled_pages, running};
        if (key == last_block_trace_) { return; }
        last_block_trace_ = key;
        std::string lanes;
        char item[160];
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                std::snprintf(item, sizeof(item), " L%u:busy", lane);
            } else if (!head->lane_plans[lane]) {
                std::snprintf(item, sizeof(item), " L%u:%s,noplan", lane,
                              instance_.program->has_retained_lane(lane) ? "ret" : "free");
            } else {
                const auto& plan = *head->lane_plans[lane];
                std::snprintf(item, sizeof(item), " L%u:%s,reuse=%u%s,pages=%u,admit=%d,evict=%d", lane,
                              instance_.program->has_retained_lane(lane) ? "ret" : "free",
                              plan.summary().reusable_prompt_tokens, plan.summary().host_restore ? "(host)" : "",
                              plan.summary().admission.main_kv_pages,
                              int(instance_.program->can_admit_lane(lane, plan)),
                              int(instance_.program->can_admit_lane_after_retained_eviction(lane, plan)));
            }
            lanes += item;
        }
        std::fprintf(stderr,
                     "kv-block: head %llu %s: prompt %u reserve %u admission %u | pool entitled %u in_use %u "
                     "mapped %u capacity %u | running %u pressure %d transient %zu |%s\n",
                     static_cast<unsigned long long>(head->id), why, head->base_plan->summary().prompt_tokens,
                     head->base_plan->summary().reservation.main_kv_pages,
                     head->base_plan->summary().admission.main_kv_pages, kv.entitled_pages, kv.pages_in_use,
                     kv.mapped_pages, kv.capacity_pages, running, int(instance_.program->kv_under_pressure()),
                     instance_.request_memory.summary().used_bytes, lanes.c_str());
    }
    std::array<std::uint64_t, 3> last_block_trace_{};

    /// Among free lanes that reuse equally much of a request, the one whose loss costs least:
    /// a lane holding no retained prefix first, then the retained prefix released longest
    /// ago. Picking the lowest index instead handed a new conversation the lane another
    /// agent's conversation was retained on between its turns, and that agent's next turn
    /// then prefilled its whole context again.
    [[nodiscard]] bool cheaper_lane_to_take(std::uint32_t lane, std::uint32_t than) const {
        const bool lane_retained = instance_.program->has_retained_lane(lane);
        const bool than_retained = instance_.program->has_retained_lane(than);
        if (lane_retained != than_retained) { return !lane_retained; }
        return lane_released_at_[lane] < lane_released_at_[than];
    }

    [[nodiscard]] std::optional<LaneChoice>
    find_admission_lane(const std::shared_ptr<Request>& request) {
        std::optional<LaneChoice> selected;
        std::uint32_t selected_reuse = 0;
        // At equal reuse a lane that resumes in place beats a host-tier restore elsewhere (a copy
        // and a second set of pages for a conversation that is still here), then the cheaper lane.
        const auto restores = [&](std::uint32_t lane) {
            return request->lane_plans[lane] && request->lane_plans[lane]->summary().host_restore;
        };
        const auto better = [&](std::uint32_t lane, std::uint32_t reuse) {
            if (!selected || reuse > selected_reuse) { return true; }
            if (reuse < selected_reuse) { return false; }
            if (restores(lane) != restores(selected->lane)) { return !restores(lane); }
            return cheaper_lane_to_take(lane, selected->lane);
        };
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) { continue; }
            ensure_lane_plan(request, lane);
            const Plan& plan          = *request->lane_plans[lane];
            if (!instance_.request_memory.can_activate_lane(lane, plan.summary().transient_bytes,
                                                           plan.summary().transient_alignment)) { continue; }
            const std::uint32_t reuse = plan.summary().reusable_prompt_tokens;
            if (instance_.program->can_admit_lane(lane, plan) && better(lane, reuse)) {
                selected       = LaneChoice{.lane = lane};
                selected_reuse = reuse;
            }
        }
        if (selected) { return selected; }

        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) { continue; }
            ensure_lane_plan(request, lane);
            const Plan& plan          = *request->lane_plans[lane];
            if (!instance_.request_memory.can_activate_lane(lane, plan.summary().transient_bytes,
                                                           plan.summary().transient_alignment)) { continue; }
            const std::uint32_t reuse = plan.summary().reusable_prompt_tokens;
            if (instance_.program->can_admit_lane_after_retained_eviction(lane, plan) &&
                better(lane, reuse)) {
                selected = LaneChoice{
                    .lane           = lane,
                    .evict_retained = true,
                };
                selected_reuse = reuse;
            }
        }
        return selected;
    }

    [[nodiscard]] AdmissionProgress remove_pending_error(const std::shared_ptr<Request>& request,
                                                         std::exception_ptr error) {
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        clear_protection_if_head(request);
        complete_error(request, std::move(error));
        publish_runtime_stats();
        return AdmissionProgress::ControlProgress;
    }

    [[nodiscard]] AdmissionProgress admit_planned_request(const std::shared_ptr<Request>& request,
                                                          LaneChoice choice,
                                                          BackfillClass backfill_class,
                                                          std::uint64_t backfill_epoch) {
        if (Clock::now() >= request->deadline) {
            return remove_pending_error(
                request, std::make_exception_ptr(RequestError(
                             RequestErrorKind::QueueTimeout,
                             "inference request expired while waiting for admission")));
        }
        if (request->cancelled.load(std::memory_order_acquire)) {
            if (!erase_pending(request)) { return AdmissionProgress::None; }
            clear_protection_if_head(request);
            complete_cancelled(request);
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }

        const std::uint32_t lane = choice.lane;
        if (!request->lane_plans[lane]) {
            throw std::logic_error("selected admission lane has no request plan");
        }
        if (choice.evict_retained) {
            const auto evict_started = Clock::now();
            bool evicted = false;
            // Oldest-released retained prefixes go first.
            std::vector<std::uint32_t> eviction_order(max_concurrency_);
            std::iota(eviction_order.begin(), eviction_order.end(), 0U);
            std::stable_sort(eviction_order.begin(), eviction_order.end(),
                             [&](std::uint32_t a, std::uint32_t b) {
                                 return lane_released_at_[a] < lane_released_at_[b];
                             });
            for (std::size_t order = 0;
                 order < eviction_order.size() &&
                 !instance_.program->can_admit_lane(lane, *request->lane_plans[lane]);
                 ++order) {
                const std::uint32_t retained_lane = eviction_order[order];
                if (retained_lane != lane && slots_[retained_lane] == nullptr &&
                    instance_.program->has_retained_lane(retained_lane)) {
                    take_back_retained_lane(retained_lane);
                    invalidate_lane_plans(retained_lane);
                    evicted = true;
                }
            }
            admit_trace_step("evict retained lanes", request->id, evict_started);
            // Window KV: the second pass counted the shared prefixes no kept holder borrows as
            // reclaimable, but only evicting a lane dropped them (evict_retained_lane). With no
            // other lane retained -- every other lane running -- nothing went, and the head was
            // retried until it expired (measured: 8 x 64k, one stream never admitted).
            // Once per head, so a second pass that still disagrees cannot spin the admission loop.
            if (!evicted && idle_release_head_ != request->id &&
                !instance_.program->can_admit_lane(lane, *request->lane_plans[lane])) {
                idle_release_head_ = request->id;
                if (drop_shared_prefixes_for_admission()) {
                    trace_blocked_head(request, "dropped the shared prefixes, re-plans");
                    return AdmissionProgress::ControlProgress;
                }
            }
            if (!instance_.program->can_admit_lane(lane, *request->lane_plans[lane])) {
                // `can_admit_lane_after_retained_eviction` chose this lane by summing every
                // `sequences[other].retained && sequences[other].kv`, with no test on the
                // lane's slot; the loop above only evicts lanes whose slot is free, and gates
                // on `has_retained_lane`, which does not test `kv`. The two sets are therefore
                // not the same predicate, and a lane the sum counted can be one the loop
                // declines to free.
                //
                // Today they cannot actually disagree -- `sequence.retained` is set only under
                // `if (terminal)` (program_impl.h `resolve_pending_batch` and
                // `resolve_non_speculative_pending`), and the executor clears every terminal
                // lane's slot inside the same resolution call, before any admission runs, so
                // `retained` never coexists with an occupied slot at this point. That is a
                // reading of two files, not a proof, and it is exactly the shape of invariant
                // that a future prefix, checkpoint or pipeline path breaks quietly.
                //
                // So it is not fatal. Nothing has been taken yet: `erase_pending` is below,
                // the request is still at the front of the queue with its plans, and evicting
                // retained lanes is progress rather than damage. Re-plan this lane and let the
                // round boundary try again. Note what this does NOT do: `try_admit_one` returns
                // straight from here whenever a lane was found, so the `active.size == 0`
                // refusal is never reached on this path. If the pages genuinely never come
                // back, the head is retried until its own queue deadline and then failed with
                // `request_queue_timeout`, and the stuck pages are not reclaimed -- the engine
                // stays alive, which is the point, but the request is not refused early. Claim
                // control progress only when something was actually evicted, so a
                // disagreement that frees nothing cannot spin the admission loop.
                trace_blocked_head(request, evicted ? "evicted retained lanes, still short" : "eviction freed nothing");
                invalidate_lane_plans(lane);
                return evicted ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
            }
        }

        Plan selected_plan = std::move(*request->lane_plans[lane]);
        request->lane_plans[lane].reset();
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        if (!request->admitted) { request->admitted = Clock::now(); }
        release_planning_state(request);

        const RequestPlanSummary summary = selected_plan.summary();
        if (backfill_class == BackfillClass::Temporal) {
            if (!protection_ || protection_->epoch_id != backfill_epoch ||
                summary.service_work_quanta > protection_->temporal_credit) {
                throw std::logic_error("temporal backfill lost its protected credit");
            }
            protection_->temporal_credit -= summary.service_work_quanta;
        }
        clear_protection_if_head(request);

        const bool needs_prefill = summary.reusable_prompt_tokens < summary.prompt_tokens;
        bool target_started      = false;
        // With the deferred first chunk (#30) staging a prompt runs nothing on the GPU: say so, so
        // top_up_prefill_lanes and continuous admission (#41) go on staging the prompts that are
        // waiting, and one round can prefill them together (#14).
        bool ran_gpu_unit        = true;
        try {
            // A resumed request goes on with the budget, tokens and output it already has.
            if (!request->budget) {
                request->budget.emplace(summary.effective_output_tokens,
                                        summary.effective_limit_reason);
                request->generated.reserve(summary.effective_output_tokens);
            }
            request->kv_preemptable = kv_on_demand_ && summary.on_demand_kv;
            if (request->kv_preemptable && !request->kv_original_prompt) {
                request->kv_original_prompt.emplace(request->prompt.clone());
                request->kv_retained_media = prompt_media_bytes(request->prompt);
                kv_media_retained_ += request->kv_retained_media;
            }
            // SUROGATE_SERVE_KV_ADMIT_TRACE=1: one line per admission, in admission order -- what
            // a test reads to check first come, first served and the pages each request took.
            static const bool kv_admit_trace = std::getenv("SUROGATE_SERVE_KV_ADMIT_TRACE") != nullptr;
            if (kv_admit_trace) {
                std::fprintf(stderr,
                             "kv-admit: request %llu lane %u prompt %u reused %u pages %u/%u preemptions %u%s\n",
                             static_cast<unsigned long long>(request->id), lane, summary.prompt_tokens,
                             summary.reusable_prompt_tokens, summary.admission.main_kv_pages,
                             summary.reservation.main_kv_pages, request->kv_preemptions,
                             summary.on_demand_kv ? "" : " reserved");
            }
            request->lane                   = lane;
            request->admission_resources    = summary.admission;
            request->remaining_service_work = summary.service_work_quanta;
            request->prefill_remaining      = summary.prompt_tokens - summary.reusable_prompt_tokens;
            request->backfill_epoch         = backfill_epoch;
            request->backfill_class         = backfill_class;
            slots_[lane]                    = request;
            invalidate_lane_plans(lane);

            TransientRegion transient;
            if (needs_prefill) {
                if (summary.transient_bytes != 0) {
                    instance_.request_memory.activate_lane(lane, summary.transient_bytes, summary.transient_alignment);
                    transient = instance_.request_memory.region(lane);
                }
                stage_prefill(lane);
            }
            publish_runtime_stats();
            target_started                = true;
            const auto start_started      = Clock::now();
            const PrefillStepResult first = instance_.program->start_prefill_lane(
                lane, std::move(request->prompt), std::move(selected_plan), transient,
                /*defer_first_chunk=*/true);
            admit_trace_step("start prefill", request->id, start_started);
            if (!first.complete && !prefill_lanes_.contains(lane)) {
                // A fully cached prompt can still defer its first-token step (DFlash
                // pipeline stages do this to preserve execution order). Register it
                // even though there were no suffix tokens to reserve above.
                stage_prefill(lane);
            }
            const bool cancel_at_boundary = request->cancelled.load(std::memory_order_acquire);
            const bool ran = first.processed_prompt_tokens != 0 || first.complete;
            if (ran || cancel_at_boundary) {
                const auto resolve_started = Clock::now();
                resolve_prefill_step(request, first, cancel_at_boundary);
                admit_trace_step("resolve prefill step", request->id, resolve_started);
            }
            // New candidate readouts can be staged together in a DFlash engine.
            // Keep GPU-prefix admissions on their old route: changing their batch
            // width also changes the arithmetic of their batched full-vocabulary head.
            // An MTP engine stages its prompts together too: its verify round carries every
            // staged prompt's chunk (launch_mixed_round -> launch_mtp_round), so a burst of
            // arrivals shares one mixed round instead of taking a round each, which at 16
            // lanes on a DGX Spark held the last of a burst 1-3 s for its first token.
            // SUROGATE_SERVE_MTP_STAGE_TOGETHER=0 restores one prompt per pass.
            static const bool kMtpStagesTogether = [] {
                const char* value = std::getenv("SUROGATE_SERVE_MTP_STAGE_TOGETHER");
                return value == nullptr || std::string(value) != "0";
            }();
            const auto& execution = request->options.execution;
            const bool staged_together =
                speculative_backend_ == SpeculativeBackend::Mtp
                    ? kMtpStagesTogether && !execution.gpu_prefix && !execution.save_gpu_prefix
                    : dflash_candidate_readout(speculative_backend_, execution);
            ran_gpu_unit = ran || kPipelined ||
                           (speculative_backend_ != SpeculativeBackend::None && !staged_together);
            publish_runtime_stats();
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            if (target_started) { instance_.program->abort_lane(lane); }
            if (prefill_lanes_.contains(lane)) {
                release_prefill_owner(lane);
            }
            slots_[lane].reset();
            invalidate_lane_plans(lane);
            if (is_device_oom(error)) {
                // Survivable, and only this request asked for the memory: its lane is cleaned up
                // above, so it alone fails, in words a client retries, and the lanes decoding
                // beside it carry on.
                complete_error(request, device_oom_failure());
                if constexpr (!kPipelined) {
                    note_device_oom("admitting a request", error, 1);
                    relieve_device_memory();
                    return AdmissionProgress::RanGpuUnit;
                }
                throw;
            }
            complete_error(request, error);
            throw;
        }
        return ran_gpu_unit ? AdmissionProgress::RanGpuUnit : AdmissionProgress::ControlProgress;
    }

    AdmissionProgress try_admit_one() {
        bool control_progress = false;
        for (;;) {
            const std::vector<std::shared_ptr<Request>> queued = pending_snapshot();
            if (queued.empty()) {
                protection_.reset();
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }
            const std::shared_ptr<Request>& head = queued.front();
            if (protection_ && protection_->head_request_id != head->id) { protection_.reset(); }
            if (head->cancelled.load(std::memory_order_acquire)) {
                if (erase_pending(head)) {
                    clear_protection_if_head(head);
                    complete_cancelled(head);
                    publish_runtime_stats();
                    control_progress = true;
                }
                continue;
            }
            if (Clock::now() >= head->deadline) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::QueueTimeout,
                              "inference request expired while waiting for admission")));
                control_progress = true;
                continue;
            }

            try {
                const auto plan_started = Clock::now();
                ensure_base_plan(head);
                admit_trace_step("base plan", head->id, plan_started);
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            const RequestPlanSummary& head_base = head->base_plan->summary();
            // The whole reservation (prompt + output), also on demand: an admitted request can
            // then always finish alone, and one that never could is refused before it starts.
            if (!admission_resources_fit(head_base.reservation, admission_capacity_)) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::ContextLengthExceeded,
                              "request reservation exceeds Engine shared KV capacity")));
                control_progress = true;
                continue;
            }

            // Admission stages the prompt, and the staged set holds kMaximumMixedPrefills: fewer
            // than the lanes a server may run. A deferred admission is CPU-only, so continuous
            // admission would go on filling free lanes past it -- a burst of an RL eval's
            // hundreds of prompts after a weight swap did -- and the set's overflow killed the
            // worker. While it is full the head waits; the loop drains staged prompts first.
            if (prefill_lanes_.full()) {
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }

            std::optional<LaneChoice> head_lane;
            try {
                const auto find_started = Clock::now();
                head_lane = find_admission_lane(head);
                admit_trace_step("find lane", head->id, find_started);
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            if (head_lane) {
                return admit_planned_request(head, *head_lane, BackfillClass::None, 0);
            }
            // Elastic overcommit: the device gate, not the incumbents, refused the head. The
            // protection policy reasons on lanes and pages and would find the head unblocked;
            // the head simply waits for memory (retained lanes go back at the round boundary,
            // the other engines' reserves have been asked for) and retries next round.
            // The frozen media buffer is also outside the lane/page protection accounting.
            // Owners release their regions when prefill finishes; retry admission at that boundary.
            if (instance_.program->kv_under_pressure() || instance_.request_memory.summary().used_bytes != 0) {
                trace_blocked_head(head, "waits for device memory");
                static const bool pack_trace = std::getenv("SUROGATE_SERVE_PACK_TRACE") != nullptr;
                if (pack_trace) {
                    std::fprintf(stderr, "pack-trace: head %llu waits: kv_pressure=%d transient_bytes=%zu\n",
                                 static_cast<unsigned long long>(head->id),
                                 int(instance_.program->kv_under_pressure()), instance_.request_memory.summary().used_bytes);
                }
                protection_.reset();
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }

            if (kv_on_demand_) {
                // First come, first served: the head waits for its prompt's pages, and nothing
                // behind it goes first. Running requests finish or are preempted for it never;
                // they give their pages back as they complete.
                bool running = false;
                for (std::uint32_t lane = 0; lane < max_concurrency_ && !running; ++lane) {
                    running = slots_[lane] != nullptr;
                }
                if (!running && release_idle_kv_for_head(head)) {
                    trace_blocked_head(head, "released idle KV (on demand, nothing running), re-plans");
                    control_progress = true;
                    continue;
                }
                if (!running) {
                    trace_blocked_head(head, "refused (on demand, nothing running)");
                    (void)remove_pending_error(head, std::make_exception_ptr(RequestError(
                        RequestErrorKind::Overloaded, "insufficient KV capacity while GPU prefixes are retained")));
                    control_progress = true;
                    continue;
                }
                trace_blocked_head(head, "waits for running lanes (on demand)");
                protection_.reset();
                return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
            }
            const ActiveAdmissionSet active = active_admission_set();
            if (active.size == 0 && release_idle_kv_for_head(head)) {
                trace_blocked_head(head, "released idle KV (reserve, nothing active), re-plans");
                control_progress = true;
                continue;
            }
            if (active.size == 0) {
                trace_blocked_head(head, "refused (reserve, nothing active)");
                (void)remove_pending_error(head, std::make_exception_ptr(RequestError(
                    RequestErrorKind::Overloaded, "insufficient KV capacity while GPU prefixes are retained")));
                control_progress = true;
                continue;
            }
            if (!protection_) {
                std::optional<AdmissionProtection> protection = make_admission_protection(
                    next_protection_epoch_, head->id, head_base.admission, active.span(),
                    admission_capacity_);
                // A third category of the same kind as the two above, and the one the
                // neighbouring refusal names: the protection ledger reasons on lanes and
                // pages, and a retained GPU prefix holds committed KV pages that belong to
                // no lane and to no active request, so the ledger finds this head unblocked
                // while the pool has no room for it. There is nothing to protect it from;
                // leave the queue in order and retry at the round boundary, when completing
                // lanes and expiring prefixes give their pages back.
                if (!protection) {
                    // Counted, not only traced: a trace is readable by someone who already
                    // suspects this and restarts the server, while the counter reaches
                    // /metrics and the stats endpoint on a server that is already running.
                    ++cumulative_stats_.admission_unblocked_heads;
                    static const bool trace_admission =
                        std::getenv("SUROGATE_SERVE_ADMISSION_TRACE") != nullptr;
                    if (trace_admission) {
                        // Report what the pool was actually asked for. The lane plans differ
                        // from the base plan by the pages a GPU-prefix fork shares, which is
                        // exactly the quantity this condition turns on, so the base plan
                        // overstates the request by it. `entitled` is the other half of the
                        // story: the pages the pool has committed, including the ones held by
                        // a retained prefix that the ledger above cannot attribute.
                        std::uint32_t lane_pages = head_base.admission.main_kv_pages;
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            if (slots_[lane] != nullptr || lane >= head->lane_plans.size() ||
                                !head->lane_plans[lane]) {
                                continue;
                            }
                            lane_pages = std::min(
                                lane_pages,
                                head->lane_plans[lane]->summary().admission.main_kv_pages);
                        }
                        const auto kv = instance_.program->kv_occupancy();
                        std::fprintf(stderr,
                                     "admission-trace: head %llu unblocked by the lane/page "
                                     "ledger but refused a lane (active=%zu ledger=%u "
                                     "lane_pages=%u entitled=%u/%u unattributed=%d)\n",
                                     static_cast<unsigned long long>(head->id), active.size,
                                     head_base.admission.main_kv_pages, lane_pages,
                                     kv.entitled_pages, kv.capacity_pages,
                                     static_cast<int>(kv.entitled_pages) -
                                         static_cast<int>(active_main_kv_pages(active)));
                    }
                    protection_.reset();
                    return control_progress ? AdmissionProgress::ControlProgress
                                            : AdmissionProgress::None;
                }
                ++next_protection_epoch_;
                protection_.emplace(std::move(*protection));
            }
            if (protected_head_safe_without_temporal(*protection_, active.span(),
                                                     admission_capacity_)) {
                protection_->phase = ProtectionPhase::Drain;
            }
            if (protection_->phase == ProtectionPhase::Drain) {
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }

            const std::uint64_t frontier_distance =
                protection_frontier_distance(*protection_, active.span());
            for (std::size_t i = 1; i < queued.size(); ++i) {
                const std::shared_ptr<Request>& candidate = queued[i];
                if (candidate->cancelled.load(std::memory_order_acquire)) {
                    if (erase_pending(candidate)) {
                        complete_cancelled(candidate);
                        publish_runtime_stats();
                        control_progress = true;
                    }
                    continue;
                }
                if (Clock::now() >= candidate->deadline) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting for admission")));
                    control_progress = true;
                    continue;
                }

                try {
                    ensure_base_plan(candidate);
                } catch (...) {
                    (void)remove_pending_error(candidate, std::current_exception());
                    control_progress = true;
                    continue;
                }
                const RequestPlanSummary& candidate_base = candidate->base_plan->summary();
                if (!admission_resources_fit(candidate_base.admission, admission_capacity_)) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::ContextLengthExceeded,
                                       "request reservation exceeds Engine shared KV capacity")));
                    control_progress = true;
                    continue;
                }

                std::optional<LaneChoice> candidate_lane;
                try {
                    candidate_lane = find_admission_lane(candidate);
                } catch (...) {
                    (void)remove_pending_error(candidate, std::current_exception());
                    control_progress = true;
                    continue;
                }
                if (!candidate_lane) { continue; }
                const RequestPlanSummary& candidate_plan =
                    candidate->lane_plans[candidate_lane->lane]->summary();

                BackfillClass backfill = BackfillClass::None;
                if (persistent_backfill_is_safe(*protection_, active.span(),
                                                candidate_plan.admission, admission_capacity_)) {
                    backfill = BackfillClass::Persistent;
                } else if (candidate_plan.service_work_quanta <= frontier_distance &&
                           candidate_plan.service_work_quanta <= protection_->temporal_credit) {
                    backfill = BackfillClass::Temporal;
                }
                if (backfill != BackfillClass::None) {
                    return admit_planned_request(candidate, *candidate_lane, backfill,
                                                 protection_->epoch_id);
                }
            }
            return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
        }
    }

    // ---- Steady-state pipeline (step C3) ------------------------------------------------
    struct GroupMeta {
        RoundMembership membership;
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> staged{};
        std::size_t staged_count  = 0;
        std::uint32_t prefill_lane = 0;
        std::uint32_t next_lane    = 0;
        bool prefill_flight        = false;
        bool previous_prefill      = false;
    };
    std::vector<GroupMeta> group_meta_;

    void pipelined_iteration(bool have_pending) {
        auto& program = *instance_.program;
        const std::uint32_t groups = program.group_count();
        if (group_meta_.size() != groups) { group_meta_.resize(groups); }
        // M3-C: an elastic window class compacts between rounds, never under one in flight.
        if constexpr (requires { program.kv_round_boundary(); }) {
            bool idle = true;
            for (std::uint32_t g = 0; g < groups && idle; ++g) { idle = !program.group_in_flight(g); }
            if (idle) { program.kv_round_boundary(); }
        }
        // Admission is CPU-only (deferred first chunk) and stages the prompt into the mixed
        // prefill set; top_up admits while that set has room and a lane is free, which is
        // exactly the bound the set can hold.
        if (have_pending) {
            const auto t_admit = Clock::now();
            top_up_prefill_lanes();
            seg_timer_.admit += std::chrono::duration<double>(Clock::now() - t_admit).count();
            admit_trace_step("top-up admission pass (all steps)", 0, t_admit);
        }
        // The round's width, for a draft head deciding whether a verify pays: every lane that
        // is decode-ready, whichever group it rides in.
        {
            std::uint32_t decode_lanes = 0;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request != nullptr && request->decode_ready) { ++decode_lanes; }
            }
            program.set_round_width_hint(decode_lanes);
        }
        // Launch every idle group that has work.
        bool launched = false;
        for (std::uint32_t g = 0; g < groups; ++g) {
            // A group whose flight finished inside an earlier launch of this same loop is
            // handed back by the next tick; until then its lane is neither decode-ready nor
            // free of its prefill, and relaunching it would advance a step that already ran.
            if (program.group_in_flight(g) || program.group_finished_pending(g)) { continue; }
            GroupMeta& meta = group_meta_[g];
            meta.membership = RoundMembership{};
            for (std::uint32_t offset = 0;
                 offset < max_concurrency_ && meta.membership.size < max_round_rows_;
                 ++offset) {
                const auto lane = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(meta.next_lane) + offset) % max_concurrency_);
                if (lane % groups != g) { continue; }
                const auto& request = slots_[lane];
                if (request == nullptr || !request->decode_ready) { continue; }
                if (!request->budget) { throw std::logic_error("decode-ready request has no generation budget"); }
                meta.membership.lanes[meta.membership.size]   = lane;
                meta.membership.budgets[meta.membership.size] = request->budget->round_budget();
                ++meta.membership.size;
            }
            // Staged prompts of this group: any of them can take a lone prefill step; only the
            // ones the program can advance inside a mixed round ride with the decode lanes.
            meta.staged_count       = 0;
            std::uint32_t lone_lane = max_concurrency_;
            for (const std::uint32_t candidate : prefill_lanes_.span()) {
                if (candidate % groups != g) { continue; }
                const auto& owner = slots_[candidate];
                if (owner == nullptr || owner->decode_ready) { continue; }
                if (lone_lane == max_concurrency_) { lone_lane = candidate; }
                if (!program.mixed_round_supported(candidate, meta.membership.size)) { continue; }
                if (meta.staged_count > 0 && is_readout(*owner) != is_readout(*slots_[meta.staged[0]])) { continue; }
                meta.staged[meta.staged_count++] = candidate;
            }
            // Pipeline groups already divide the available prompts. A group may never reach
            // the single-device batch target, and clearing its staged set to wait also sent
            // it through the synchronous lone-prefill fallback below. Advance ready prompts
            // immediately through an asynchronous mixed flight, including a single prompt.
            meta.prefill_flight = false;
            if (meta.staged_count > 0 && !meta.membership.empty()) {
                meta.previous_prefill = false;
                last_round_ = LastRound{"mixed", static_cast<std::uint32_t>(meta.membership.size), meta.staged[0], last_round_.index + 1};
                program.launch_group_mixed(g, std::span<const std::uint32_t>(meta.staged.data(), meta.staged_count),
                                           meta.membership.lane_span(), meta.membership.budget_span());
                launched = true;
            } else if (lone_lane != max_concurrency_ &&
                       (meta.membership.empty() || !meta.previous_prefill)) {
                meta.previous_prefill = true;
                // Run a prompt separately when it cannot share a decode round.
                // Alternate with ready decode lanes so image encoding cannot starve them.
                static const bool zero_lane_mixed = std::getenv("SUROGATE_SERVE_PIPELINE_LONE_PREFILL") == nullptr;
                if (zero_lane_mixed && meta.staged_count > 0) {
                    last_round_ = LastRound{"mixed", 0, meta.staged[0], last_round_.index + 1};
                    program.launch_group_mixed(g, std::span<const std::uint32_t>(meta.staged.data(), meta.staged_count),
                                               std::span<const std::uint32_t>{}, std::span<const RoundBudget>{});
                    launched = true;
                    continue;
                }
                meta.staged_count   = 0;
                meta.prefill_lane   = lone_lane;
                meta.prefill_flight = true;
                last_round_ = LastRound{"prefill", 0, meta.prefill_lane, last_round_.index + 1};
                program.launch_group_prefill(g, meta.prefill_lane);
                launched = true;
            } else if (!meta.membership.empty()) {
                meta.previous_prefill = false;
                last_round_ = LastRound{"decode", static_cast<std::uint32_t>(meta.membership.size), 0, last_round_.index + 1};
                program.launch_group_decode(g, meta.membership.lane_span(), meta.membership.budget_span());
                launched = true;
            }
        }
        if (!program.any_in_flight() && !program.has_finished_pending()) {
            if (!launched) { std::this_thread::sleep_for(std::chrono::microseconds(200)); }
            return;
        }
        const auto t_round = Clock::now();
        const std::vector<std::uint32_t> finished = program.tick();
        seg_timer_.decode += std::chrono::duration<double>(Clock::now() - t_round).count();
        for (const std::uint32_t g : finished) {
            GroupMeta& meta = group_meta_[g];
            const auto& result = program.group_result(g);
            if (!meta.membership.empty() &&
                result.kind != std::remove_reference_t<decltype(program)>::FlightKind::Prefill) {
                meta.next_lane =
                    (meta.membership.lanes[meta.membership.size - 1] + 1U) % max_concurrency_;
            }
            switch (result.kind) {
            case std::remove_reference_t<decltype(program)>::FlightKind::Decode:
                process_decode_round(meta.membership, result.round);
                ++cumulative_stats_.decode_rounds;
                seg_timer_.decode_rounds += 1;
                break;
            case std::remove_reference_t<decltype(program)>::FlightKind::Mixed:
                process_decode_round(meta.membership, result.mixed.round);
                if (!meta.membership.empty()) ++cumulative_stats_.decode_rounds;
                seg_timer_.mixed_rounds += 1;
                for (std::size_t i = 0; i < result.mixed.prefill_count && i < meta.staged_count; ++i) {
                    const auto owner = slots_[meta.staged[i]];
                    if (owner == nullptr) { continue; }
                    const bool cancelled_now = owner->cancelled.load(std::memory_order_acquire);
                    resolve_prefill_step(owner, result.mixed.prefill_at(i), cancelled_now);
                }
                publish_runtime_stats();
                break;
            case std::remove_reference_t<decltype(program)>::FlightKind::Prefill: {
                const auto owner = slots_[meta.prefill_lane];
                if (owner != nullptr) {
                    const bool cancelled_now = owner->cancelled.load(std::memory_order_acquire);
                    resolve_prefill_step(owner, result.prefill, cancelled_now);
                }
                publish_runtime_stats();
                break;
            }
            }
        }
    }

    void run_decode_round(const RoundMembership& membership) {
        const std::span<const std::uint32_t> lanes = membership.lane_span();
        // Round chaining (PATCHES.md #32): burst pure-decode stretches, but
        // admission rides the round cadence (one attempt per GPU unit), so
        // the burst length must yield to admission: single rounds while a
        // prefill is staged or a lane is free, full bursts only on full lanes.
        //
        // A free lane takes single rounds whether or not a request waits yet:
        // one that arrived mid-burst waited out the rest of it, up to eight
        // rounds, before its prefill could start, and a closed-loop client's
        // next turn lands just after the burst that finished its last one
        // began. MEASURED (Qwen3-8B-FP8, one H100, 512-token prompts): TTFT
        // p50 52 -> 19 ms at two users, 30 -> 19-20 ms at three to sixteen,
        // the same decode tok/s in total (each stream's share of the round
        // time moves from waiting to decoding); one stream decodes as fast
        // (210 tok/s; Qwen3-0.6B 690 -> 685, Qwen3.5-0.8B 565 -> 563).
        // Under queue pressure: MEASURED (4B, 100 users, 90 s) free-lane
        // bursts of 1 -> 2,661 tok/s, 2 -> 2,174, 4 -> 1,708, with TTFT
        // 1.7 s / 3.3 s / 5.5 s: delaying a free lane's refill by even ONE
        // round costs far more than the host serial a burst amortises.
        // SUROGATE_SERVE_FREE_LANE_BURST repeats the measurement.
        static const std::uint32_t kFreeLaneBurst = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_FREE_LANE_BURST");
            return raw != nullptr ? static_cast<std::uint32_t>(std::max(1, std::atoi(raw))) : 1U;
        }();
        // SUROGATE_SERVE_BURST_CAP caps the full-lane burst (bisection knob:
        // the burst chains rounds device-side, and a mid-burst stop token makes
        // the resolution unwind — cap 1 removes that whole path).
        static const std::uint32_t kSaturatedBurst = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_BURST_CAP");
            return raw != nullptr ? static_cast<std::uint32_t>(std::max(1, std::atoi(raw))) : 8U;
        }();
        std::uint32_t burst_limit = kSaturatedBurst;
        if (!prefill_lanes_.empty()) {
            burst_limit = 1;
        } else {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] == nullptr) {
                    burst_limit = kFreeLaneBurst;
                    break;
                }
            }
        }
        instance_.program->set_round_burst_limit(burst_limit);
        const auto ready = std::count_if(
            slots_.begin(), slots_.end(),
            [](const auto& request) { return request && request->decode_ready; });
        instance_.program->set_round_width_hint(static_cast<std::uint32_t>(ready));
        const BatchedGeneratedRound round =
            instance_.program->decode_batch(lanes, membership.budget_span());
        process_decode_round(membership, round);
        ++cumulative_stats_.decode_rounds;
    }

    // Mixed-token round (PATCHES.md #30): one forward advances the staged
    // prefill by a chunk and produces one decode token per active lane.
    // Stage more prompts alongside the ones already waiting, so a single mixed round prefills
    // several at once (#80). Admission with a deferred first chunk is CPU-only, so this costs
    // nothing on the GPU; it stops as soon as an admission would run a unit or finds no work.
    void top_up_prefill_lanes() {
        while (!prefill_lanes_.full()) {
            {
                std::lock_guard lock(queue_mutex_);
                if (pending_.empty()) { return; }
            }
            bool lane_free = false;
            for (std::uint32_t lane = 0; lane < max_concurrency_ && !lane_free; ++lane) {
                lane_free = slots_[lane] == nullptr;
            }
            if (!lane_free) { return; }
            const std::size_t before = prefill_lanes_.size();
            if (try_admit_one() != AdmissionProgress::ControlProgress) { return; }
            if (prefill_lanes_.size() == before) { return; }
        }
    }

    /// A staged prompt with nothing left to compute (its last chunk ran in an earlier round),
    /// which only needs its first token sampled. SUROGATE_SERVE_EAGER_FINISH=0 leaves such
    /// prompts to the alternation with decode rounds, in staging order.
    [[nodiscard]] std::optional<std::uint32_t> staged_prompt_at_end() const {
        static const bool kEagerFinish = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_EAGER_FINISH");
            return raw == nullptr || std::string(raw) != "0";
        }();
        if (!kEagerFinish) { return std::nullopt; }
        for (const std::uint32_t lane : prefill_lanes_.span()) {
            const auto& owner = slots_[lane];
            if (owner != nullptr && !owner->decode_ready && owner->prefill_remaining == 0) {
                return lane;
            }
        }
        return std::nullopt;
    }

    /// Returns how many staged prompts the round advanced.
    std::size_t run_mixed_round(const RoundMembership& membership) {
        if (prefill_lanes_.empty()) { throw std::logic_error("no request owns staged prefill"); }
        const std::uint32_t lane = prefill_lanes_.front();
        const auto request       = slots_[lane];
        if (request == nullptr || request->decode_ready) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        const std::span<const std::uint32_t> lanes = membership.lane_span();
        // Only the prompts the program can still advance ride this round.
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> staged{};
        std::size_t staged_count = 0;
        for (const std::uint32_t candidate : prefill_lanes_.span()) {
            if (!instance_.program->mixed_round_supported(candidate, membership.size)) { continue; }
            const auto& owner = slots_[candidate];
            if (owner == nullptr || owner->decode_ready) { continue; }
            if (is_readout(*owner) != is_readout(*request)) { continue; }
            staged[staged_count++] = candidate;
        }
        if (staged_count == 0) { throw std::logic_error("mixed round has no advanceable prefill"); }
        const MixedRoundResult mixed = instance_.program->advance_prefill_mixed(
            std::span<const std::uint32_t>(staged.data(), staged_count), lanes,
            membership.budget_span());
        // What each decode lane got out of the round, for the decode share: a verify round
        // licenses several tokens per lane, an ordinary one exactly one.
        last_mixed_tokens_per_lane_ = 1.0;
        if (!lanes.empty() && mixed.round.row_counts.size() >= lanes.size()) {
            std::uint64_t licensed = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                licensed += static_cast<std::uint64_t>(std::max(mixed.round.row_counts[row], 1));
            }
            last_mixed_tokens_per_lane_ = static_cast<double>(licensed) / static_cast<double>(lanes.size());
        }
        process_decode_round(membership, mixed.round);
        if (!membership.empty()) ++cumulative_stats_.decode_rounds;
        // Resolve each staged prompt against its own result. resolve_prefill_step can retire a
        // lane and edit prefill_lanes_, so the lanes were captured before the round ran.
        for (std::size_t i = 0; i < mixed.prefill_count && i < staged_count; ++i) {
            const auto owner = slots_[staged[i]];
            if (owner == nullptr) { continue; }
            const bool cancelled_now = owner->cancelled.load(std::memory_order_acquire);
            resolve_prefill_step(owner, mixed.prefill_at(i), cancelled_now);
        }
        publish_runtime_stats();
        return mixed.prefill_count;
    }

    void process_decode_round(const RoundMembership& membership,
                              const BatchedGeneratedRound& round) {
        const std::span<const std::uint32_t> lanes = membership.lane_span();

        std::array<std::uint8_t, kMaximumBatchColumns> cancelled{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            cancelled[row] =
                slots_[lanes[row]]->cancelled.load(std::memory_order_acquire) ? 1U : 0U;
        }

        if (round.row_stride == 0 ||
            (!round.row_counts.empty() && round.row_counts.size() != lanes.size()) ||
            round.tokens.size() < static_cast<std::size_t>(round.row_stride) * lanes.size()) {
            throw std::logic_error("decode batch returned an invalid ragged layout");
        }

        const auto t_preview = Clock::now();
        std::array<std::uint32_t, kMaximumBatchColumns> accepted{};
        std::array<std::uint8_t, kMaximumBatchColumns> terminal{};
        std::array<FinishReason, kMaximumBatchColumns> finish_reasons{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            const auto& request      = slots_[lane];
            const std::uint32_t count =
                round.row_counts.empty() ? 1U : static_cast<std::uint32_t>(round.row_counts[row]);
            if (count == 0 || count > round.row_stride) {
                throw std::logic_error("decode batch returned an invalid licensed row extent");
            }
            const auto row_tokens =
                round.tokens.subspan(row * round.row_stride, static_cast<std::size_t>(count));
            if (cancelled[row]) {
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                accepted[row]       = 0;
                terminal[row]       = 1;
                finish_reasons[row] = FinishReason::Cancelled;
                continue;
            }
            OutputDecision decision{};
            try {
                decision = request->output.preview(row_tokens, request->budget->remaining(),
                                                   request->budget->limit_reason());
            } catch (const std::exception& error) {
                // Name the row before the worker dies: which lane, how deep, and
                // the token ids it just produced. Cheap, and it is what turned a
                // "mixed rounds corrupt sometimes" report into a root cause.
                std::string ids;
                for (const TokenId id : row_tokens) {
                    ids += std::to_string(id);
                    ids += ' ';
                }
                std::fprintf(stderr,
                             "decode round row %zu/%zu lane %u gen=%zu tokens=[ %s]: %s (%s)\n",
                             row, lanes.size(), lane, request->generated.size(), ids.c_str(),
                             error.what(),
                             instance_.program->last_mixed_round_description(row).c_str());
                std::fflush(stderr);
                // SUROGATE_SERVE_SURVIVE_CORRUPTION=1: a diagnostic mode that
                // fails only the corrupted request and keeps serving, so one
                // run collects many attributed events. Never a production
                // setting — a corrupted stream must be fatal by default.
                static const bool survive =
                    std::getenv("SUROGATE_SERVE_SURVIVE_CORRUPTION") != nullptr;
                if (!survive) { throw; }
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                accepted[row]       = 0;
                terminal[row]       = 1;
                finish_reasons[row] = FinishReason::Cancelled;
                cancelled[row]      = 1;
                continue;
            }
            if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                (!decision.finished() && decision.accepted_tokens != count)) {
                throw std::logic_error("output policy returned an invalid licensed prefix");
            }
            accepted[row]       = decision.accepted_tokens;
            terminal[row]       = decision.finished() ? 1 : 0;
            finish_reasons[row] = decision.finish_reason;
        }

        seg_timer_.preview += std::chrono::duration<double>(Clock::now() - t_preview).count();
        const auto t_resolve = Clock::now();
        if (!lanes.empty()) { // a zero-lane mixed round (pipelined prefill) has nothing to resolve
            instance_.program->resolve_pending_batch(
                lanes, std::span<const std::uint32_t>(accepted.data(), lanes.size()),
                std::span<const std::uint8_t>(terminal.data(), lanes.size()),
                std::span<const std::uint8_t>(cancelled.data(), lanes.size()));
        }
        seg_timer_.resolve += std::chrono::duration<double>(Clock::now() - t_resolve).count();

        const auto t_append = Clock::now();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            const auto& request      = slots_[lane];
            if (!cancelled[row]) {
                const auto row_tokens = round.tokens.subspan(
                    row * round.row_stride, static_cast<std::size_t>(accepted[row]));
                note_lora_version(*request);
                request->generated.insert(request->generated.end(), row_tokens.begin(),
                                          row_tokens.end());
                // A route without probabilities contributes NaN rather than nothing,
                // so the two vectors stay the same length and a client reading them
                // together cannot silently pair a token with another token's number.
                if (round.logprobs.size() >= round.tokens.size()) {
                    const auto row_logprobs = round.logprobs.subspan(
                        row * round.row_stride, static_cast<std::size_t>(accepted[row]));
                    request->generated_logprobs.insert(request->generated_logprobs.end(),
                                                       row_logprobs.begin(), row_logprobs.end());
                } else {
                    request->generated_logprobs.insert(request->generated_logprobs.end(),
                                                       accepted[row],
                                                       std::numeric_limits<float>::quiet_NaN());
                }
                request->budget->commit(accepted[row]);
                consume_service_work(request, accepted[row]);
            }
            auto published = request->output.commit_preview();
            if (!request->first_token && accepted[row] != 0) {
                request->first_token = Clock::now();
            }
            append_output(request, std::move(published));
            if (!cancelled[row]) append_scores(request);
            static const bool trace_rounds = std::getenv("SUROGATE_SERVE_ROUND_TRACE") != nullptr;
            if (trace_rounds && accepted[row] != 0) {
                std::fprintf(stderr, "round-trace: decode-commit lane=%u tokens=%u\n", lane, accepted[row]);
            }
            if (terminal[row]) {
                complete_success(request, finish_reasons[row]);
                remove_completed_slot(lane);
            }
        }
        seg_timer_.append += std::chrono::duration<double>(Clock::now() - t_append).count();
        if (!lanes.empty()) { next_decode_lane_ = (lanes.back() + 1U) % max_concurrency_; }
        cumulative_stats_.decode_row_rounds += lanes.size();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (!cancelled[row]) { cumulative_stats_.committed_decode_tokens += accepted[row]; }
        }
        const auto t_stats = Clock::now();
        publish_runtime_stats();
        seg_timer_.stats += std::chrono::duration<double>(Clock::now() - t_stats).count();
    }

    std::unique_lock<std::mutex> lock_awake_execution() {
        while (pause_waiters_.load(std::memory_order_acquire) > 0) { std::this_thread::yield(); }
        auto lock = pause_execution();
        // Sleep may have won the execution lock after this worker left the queue
        // wait. Recheck before touching program state or unmapped device memory.
        if (asleep()) { lock.unlock(); }
        return lock;
    }

    /// What the requests caught by an engine-wide failure are told.
    ///
    /// A fatal out of the worker loop belongs to the engine, not to whichever requests happened
    /// to be in flight when it fired, and handing them the raw internal exception made every
    /// protocol layer blame the caller for it: a scheduler invariant came back as HTTP 400 with
    /// the scheduler's own message (`decision-index-v1/out-full/logs/server-gpu0-8140.log`
    /// lines 515, 518, 519), and 4xx is exactly what no client retries. Every request submitted
    /// after this point is refused by `submit` with `Unavailable`; give the ones already here
    /// the same answer, so the whole outage reads as one retryable condition. The fatal's own
    /// text is not lost -- the worker prints it on its `engine worker loop fatal:` line before
    /// calling this. A `RequestError` is already the engine's client-facing vocabulary (this is
    /// also the shutdown path), so it is passed through untouched.
    [[nodiscard]] static bool is_device_oom(const std::exception_ptr& error) noexcept {
        if (!error) { return false; }
        try {
            std::rethrow_exception(error);
        } catch (const DeviceOutOfMemory&) {
            return true;
        } catch (...) {
            return false;
        }
    }

    /// What a request is told when its round ran out of device memory: the engine is still
    /// serving, so this is a capacity refusal (HTTP 429), which clients retry and OpenRouter does
    /// not count as downtime -- not the 503 of an engine that is gone.
    [[nodiscard]] static std::exception_ptr device_oom_failure() noexcept {
        return std::make_exception_ptr(RequestError(
            RequestErrorKind::Overloaded,
            "the GPU ran out of memory while serving this request; the engine is still serving "
            "and the request may be retried"));
    }

    /// A round could not get device memory (`DeviceOutOfMemory`: in practice the KV pool mapping
    /// a granule when demand outran the reserve, after it has already given back its free
    /// granules and tried again). The CUDA context is intact, so this is not the end of the
    /// worker: every request holding a lane fails with a retryable error and its lane is aborted,
    /// which returns its KV pages; the per-round state is reset; requests still queued stay
    /// queued; and the loop goes on. Every lane is failed, not only the one that asked for
    /// memory, because the round may have queued work for all of them before it stopped.
    ///
    /// Returns false when the device turns out not to be usable after all (a sticky error when
    /// draining it), in which case everything has been failed as a fatal would.
    bool recover_from_device_oom(const char* what) noexcept {
        std::size_t in_flight = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            in_flight += slots_[lane] != nullptr ? 1U : 0U;
        }
        std::fprintf(stderr,
                     "engine round #%llu (kind=%s batch=%u prefill_lane=%u lanes=%u) ran out of "
                     "device memory: %s; failing the %zu requests in flight with 429 and "
                     "continuing\n",
                     static_cast<unsigned long long>(last_round_.index), last_round_.kind,
                     last_round_.batch, last_round_.prefill_lane, max_concurrency_, what, in_flight);
        std::fflush(stderr);
        // Let whatever the round already queued finish before its lanes' pages are returned.
        const cudaError_t drained = cudaDeviceSynchronize();
        if (drained != cudaSuccess) {
            std::fprintf(stderr, "engine worker loop fatal: device unusable after out of memory: %s\n",
                         cudaGetErrorString(drained));
            fail_all(std::make_exception_ptr(std::runtime_error(cudaGetErrorString(drained))));
            return false;
        }
        const std::exception_ptr error = device_oom_failure();
        try {
            std::scoped_lock execution_lock(execution_mutex_);
            if (!prefill_lanes_.empty()) {
                instance_.request_memory.deactivate();
                prefill_lanes_.clear();
            }
            protection_.reset();
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) {
                    instance_.program->abort_lane(lane);
                    complete_error(slots_[lane], error);
                    slots_[lane].reset();
                    invalidate_lane_plans(lane);
                }
            }
            relieve_device_memory();
            ++device_oom_rounds_;
            publish_runtime_stats();
        } catch (...) {
            fail_all(std::current_exception());
            return false;
        }
        return true;
    }

    /// An out-of-memory that cost only the request being admitted (see try_admit): said once,
    /// counted with the rounds.
    void note_device_oom(const char* during, const std::exception_ptr& error,
                         std::size_t failed) noexcept {
        std::string what = "unknown";
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& exception) {
            what = exception.what();
        } catch (...) {
        }
        std::fprintf(stderr,
                     "engine ran out of device memory %s: %s; failing %zu request with 429 and "
                     "continuing\n",
                     during, what.c_str(), failed);
        std::fflush(stderr);
        ++device_oom_rounds_;
        publish_runtime_stats();
    }

    /// After an out-of-memory: give back what idle lanes hold (the prefix cache's retained
    /// lanes) so the next round has room, instead of meeting the same shortage again. The
    /// caller holds the execution lock. Best effort.
    void relieve_device_memory() noexcept {
        try {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] == nullptr && instance_.program->has_retained_lane(lane)) {
                    instance_.program->evict_retained_lane(lane);
                    invalidate_lane_plans(lane);
                }
            }
            instance_.program->kv_settle();
        } catch (...) {
        }
    }

    [[nodiscard]] static std::exception_ptr client_facing_failure(std::exception_ptr error) noexcept {
        if (!error) {
            return std::make_exception_ptr(
                RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable"));
        }
        try {
            std::rethrow_exception(error);
        } catch (const RequestError&) {
            return error;
        } catch (...) {
            return std::make_exception_ptr(RequestError(
                RequestErrorKind::Unavailable,
                "the inference engine failed while this request was in flight"));
        }
    }

    void fail_all(std::exception_ptr fatal) noexcept {
        const std::exception_ptr error = client_facing_failure(std::move(fatal));
        std::scoped_lock execution_lock(execution_mutex_);
        std::vector<std::shared_ptr<Request>> pending;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            pending.assign(pending_.begin(), pending_.end());
            pending_.clear();
        }
        if (!prefill_lanes_.empty()) {
            instance_.request_memory.deactivate();
            prefill_lanes_.clear();
        }
        protection_.reset();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                instance_.program->abort_lane(lane);
                complete_error(slots_[lane], error);
                slots_[lane].reset();
            }
        }
        for (const auto& request : pending) { complete_error(request, error); }
        publish_runtime_stats();
    }

    void worker_loop() noexcept {
        // This thread was born with the process default device, not the engine's.
        if (const cudaError_t selected = cudaSetDevice(device_); selected != cudaSuccess) {
            std::fprintf(stderr, "engine worker loop fatal: cudaSetDevice(%d): %s\n", device_,
                         cudaGetErrorString(selected));
            fail_all(std::make_exception_ptr(std::runtime_error(cudaGetErrorString(selected))));
            return;
        }
        // Every round this thread runs must resolve op-plane state (Marlin
        // scratch, LoRA banks) in this engine's context -- the same one target
        // construction bound, so captured-graph addresses and eager calls agree.
        if (ops_context_ != nullptr) { ops::bind_ops_context(ops_context_); }
        bool previous_unit_was_decode = false;
        for (;;) {
            {
                std::unique_lock lock(queue_mutex_);
                // Preemptive sleep parks the loop here between rounds even with
                // active lanes; their state is in the offloaded arenas and the
                // requests resume exactly where they stopped after wake.
                queue_cv_.wait(lock, [&] { return !asleep_ || stopping_; });
                if (!stopping_ && pending_.empty()) {
                    bool active = false;
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        active = active || slots_[lane] != nullptr;
                    }
                    if (!active) {
                        queue_cv_.wait(lock,
                                       [&] { return stopping_ || (!pending_.empty() && !asleep_); });
                    }
                } else if (!stopping_ && !pending_.empty()) {
                    // Requests waiting on the elastic overcommit gate with nothing running:
                    // memory comes back on other engines' round boundaries, not ours, so pace
                    // the retries instead of spinning through admission.
                    bool active = false;
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        active = active || slots_[lane] != nullptr;
                    }
                    if (!active && instance_.program->kv_under_pressure()) {
                        queue_cv_.wait_for(lock, std::chrono::milliseconds(5),
                                           [&] { return stopping_; });
                    }
                }
                if (const std::size_t gate = debug_admit_gate(); gate != 0 && !stopping_ && !pending_.empty()) {
                    bool active = false;
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        active = active || slots_[lane] != nullptr;
                    }
                    if (!active && pending_.size() < gate) {
                        queue_cv_.wait_for(lock, std::chrono::seconds(20),
                                           [&] { return stopping_ || pending_.size() >= gate; });
                    }
                }
                if (stopping_) {
                    lock.unlock();
                    fail_all(std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down")));
                    return;
                }
            }

            try {
                auto execution_lock = lock_awake_execution();
                if (!execution_lock.owns_lock()) { continue; }
                const auto seg_t0                = Clock::now();
                const bool have_pending          = expire_pending_requests();
                auto cancelled_at_boundary = snapshot_cancellations();
                if constexpr (kPipelined) {
                    // A lane whose group is mid-pipeline is cancelled at its group's boundary
                    // (the snapshot is retaken every iteration), never under an in-flight round.
                    for (std::uint32_t g = 0; g < group_meta_.size(); ++g) {
                        if (!instance_.program->group_in_flight(g)) { continue; }
                        const GroupMeta& meta = group_meta_[g];
                        for (std::size_t row = 0; row < meta.membership.size; ++row) {
                            cancelled_at_boundary[meta.membership.lanes[row]] = false;
                        }
                        for (std::size_t i = 0; i < meta.staged_count; ++i) { cancelled_at_boundary[meta.staged[i]] = false; }
                        if (meta.prefill_flight) { cancelled_at_boundary[meta.prefill_lane] = false; }
                    }
                }
                cancel_active_requests(cancelled_at_boundary);
                inject_worker_fault();
                // Host prefix tier: finished copies complete, and one finished conversation goes
                // to host memory while the copy stream is free, so evicting it later is free.
                if constexpr (requires(typename Package::Program& p) { p.background_offload(); }) {
                    instance_.program->background_offload();
                }
                if constexpr (kPipelined) {
                    seg_timer_.boundary += std::chrono::duration<double>(Clock::now() - seg_t0).count();
                    seg_timer_.maybe_report();
                    pipelined_iteration(have_pending);
                    continue;
                }
                // Elastic overcommit: a device short of KV asks every engine on it for its
                // prefix cache first. Retained lanes are the one thing an idle lane holds.
                if (instance_.program->kv_service_pressure()) {
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        if (slots_[lane] == nullptr && instance_.program->has_retained_lane(lane)) {
                            take_back_retained_lane(lane);
                            invalidate_lane_plans(lane);
                        }
                    }
                }
                if (kv_on_demand_) { ensure_decode_kv(); }
                const RoundMembership membership = build_round_membership();
                seg_timer_.boundary += std::chrono::duration<double>(Clock::now() - seg_t0).count();
                seg_timer_.maybe_report();

                if (!prefill_lanes_.empty()) {
                    top_up_prefill_lanes();
                    // A staged prompt whose last chunk has run waits only for the step that
                    // samples its first token off the tail hidden: the head over one column,
                    // no trunk. It ran as the fallback below, one per decode round, and only
                    // once it reached the front, which also kept every prompt behind it out of
                    // the mixed rounds. MEASURED (Gemma 4 26B-A4B + DFlash, DGX Spark, 32
                    // users, 512-token prompts): 3.5 prompts finished per mixed round, each
                    // behind a decode round of its own, so only 1.6 rounds a second carried
                    // prompts and 13 of 32 lanes sat staged for 2.0 s.
                    if (const auto finishing = staged_prompt_at_end()) {
                        const auto t_finish = Clock::now();
                        last_round_ = LastRound{"prefill", 0, *finishing, last_round_.index + 1};
                        run_prefill_step(*finishing);
                        seg_timer_.finish +=
                            std::chrono::duration<double>(Clock::now() - t_finish).count();
                        seg_timer_.finish_steps += 1;
                        continue;
                    }
                    // Let the staged set grow before spending a round on it (#88). Bounded, so
                    // a prompt whose neighbours never arrive still goes out promptly.
                    if (prefill_lanes_.size() < mixed_prefill_batch_target() &&
                        !prefill_lanes_.full() && !membership.empty() &&
                        deferred_mixed_rounds_ < mixed_prefill_batch_wait_rounds()) {
                        ++deferred_mixed_rounds_;
                        const auto t_decode = Clock::now();
                        last_round_         = LastRound{"decode",
                                                static_cast<std::uint32_t>(membership.size), 0,
                                                last_round_.index + 1};
                        run_decode_round(membership);
                        seg_timer_.decode +=
                            std::chrono::duration<double>(Clock::now() - t_decode).count();
                        seg_timer_.decode_rounds += 1;
                        previous_unit_was_decode = true;
                        continue;
                    }
                    deferred_mixed_rounds_ = 0;
                    // SUROGATE_SERVE_DFLASH_PACKED_PREFILL=1 lets a DFlash engine pack too: its
                    // zero-lane mixed round (the pipeline stages' prefill step) appends each
                    // prompt's target features to that prompt's own drafter context.
                    static const bool kPackDFlash = [] {
                        const char* value = std::getenv("SUROGATE_SERVE_DFLASH_PACKED_PREFILL");
                        return value != nullptr && std::string(value) == "1";
                    }();
                    // An MTP engine packs staged prompts where its target declares mtp_prompt_graphs for the checkpoint;
                    // SUROGATE_SERVE_MTP_PACKED_PREFILL=0 / 1 overrides (family::mtp_packed_prefill).
                    const bool kPackMtp = instance_.program->mtp_packs_prefill();
                    const bool candidate_readout = dflash_candidate_readout(
                        speculative_backend_, slots_[prefill_lanes_.front()]->options.execution);
                    if (can_pack_prefill_only(speculative_backend_, candidate_readout, kPackDFlash,
                                             !membership.empty(), previous_unit_was_decode, kPackMtp)) {
                        // Prefill the staged prompts without a decode row. A DFlash readout
                        // pack alternates with active reasoning instead of entering its verify
                        // round. Prefill the staged prompts together (#14), in
                        // admission order. The first staged prompt decides: one a packed round
                        // cannot take -- at its end, waiting for the step that samples its first
                        // token, or a shape mixed rounds do not support -- takes a step of its
                        // own; otherwise it and the staged prompts of its kind (generating,
                        // or target-only readouts) share a round. A prompt with no company keeps the
                        // single-lane path and its prefill graphs. An MTP engine of a target that declares
                        // mtp_prompt_graphs packs as well (the head aligned per segment; each prompt then
                        // finishes with its zero-suffix step); other MTP engines keep the single-lane path;
                        // DFlash keeps the single-lane path unless opted in: its packed shapes are not
                        // validated.
                        const std::uint32_t front = prefill_lanes_.front();
                        std::size_t packable = 0;
                        if (instance_.program->mixed_round_supported(front, 0)) {
                            for (const std::uint32_t lane : prefill_lanes_.span()) {
                                const auto& owner = slots_[lane];
                                if (owner != nullptr && !owner->decode_ready &&
                                    is_readout(*owner) == is_readout(*slots_[front]) &&
                                    instance_.program->mixed_round_supported(lane, 0)) {
                                    ++packable;
                                }
                            }
                        }
                        static const bool pack_trace = std::getenv("SUROGATE_SERVE_PACK_TRACE") != nullptr;
                        if (pack_trace) {
                            std::fprintf(stderr, "pack-trace: staged=%zu packable=%zu front=%u\n",
                                         prefill_lanes_.size(), packable, front);
                        }
                        if (packable >= 2) {
                            const auto t_packed = Clock::now();
                            last_round_ = LastRound{"packed", 0, front, last_round_.index + 1};
                            const std::size_t prompts = run_mixed_round(RoundMembership{});
                            seg_timer_.mixed +=
                                std::chrono::duration<double>(Clock::now() - t_packed).count();
                            seg_timer_.mixed_rounds += 1;
                            if (prompts >= 2) { // a long first prompt can take the whole window
                                cumulative_stats_.packed_prefill_rounds += 1;
                                cumulative_stats_.packed_prefill_prompts += prompts;
                            }
                        } else {
                            run_prefill_step(front);
                        }
                        previous_unit_was_decode = false;
                        continue;
                    }
                    const auto& first_prefill = slots_[prefill_lanes_.front()];
                    const bool field_batch = membership.empty() && prefill_lanes_.size() > 1 &&
                        first_prefill && first_prefill->options.execution.gpu_prefix;
                    if ((!membership.empty() || field_batch) &&
                        instance_.program->mixed_round_supported(prefill_lanes_.front(), membership.size)) {
                        if (!membership.empty() && decode_share_credit_s_ > 0.0) {
                            const auto t_decode = Clock::now();
                            last_round_ = LastRound{"decode",
                                                    static_cast<std::uint32_t>(membership.size), 0,
                                                    last_round_.index + 1};
                            run_decode_round(membership);
                            const double seconds =
                                std::chrono::duration<double>(Clock::now() - t_decode).count();
                            decode_share_credit_s_ -= seconds;
                            seg_timer_.decode += seconds;
                            seg_timer_.decode_rounds += 1;
                            previous_unit_was_decode = true;
                            continue;
                        }
                        const auto t_mixed = Clock::now();
                        last_round_ = LastRound{"mixed",
                                                static_cast<std::uint32_t>(membership.size),
                                                prefill_lanes_.front(), last_round_.index + 1};
                        run_mixed_round(membership);
                        const double mixed_seconds =
                            std::chrono::duration<double>(Clock::now() - t_mixed).count();
                        seg_timer_.mixed += mixed_seconds;
                        seg_timer_.mixed_rounds += 1;
                        if (!membership.empty() && decode_share() > 0.0 &&
                            mixed_seconds > kDecodeShareMinMixedRound * last_mixed_tokens_per_lane_) {
                            decode_share_credit_s_ = std::min(
                                kDecodeShareCreditCap,
                                decode_share_credit_s_ +
                                    mixed_seconds * decode_share() / (1.0 - decode_share()));
                        }
                        // The mixed round carried the decode batch, so the
                        // admission branch may run next (PATCHES.md #32).
                        previous_unit_was_decode = true;
                        continue;
                    }
                    if (!membership.empty() && !previous_unit_was_decode) {
                        const auto t_decode = Clock::now();
                        run_decode_round(membership);
                        seg_timer_.decode +=
                            std::chrono::duration<double>(Clock::now() - t_decode).count();
                        seg_timer_.decode_rounds += 1;
                        previous_unit_was_decode = true;
                    } else {
                        const auto t_prefill = Clock::now();
                        run_prefill_step(prefill_lanes_.front());
                        seg_timer_.prefill +=
                            std::chrono::duration<double>(Clock::now() - t_prefill).count();
                        seg_timer_.prefill_steps += 1;
                        previous_unit_was_decode = false;
                    }
                    continue;
                }
                decode_share_credit_s_ = 0.0;

                if (have_pending && (membership.empty() || previous_unit_was_decode)) {
                    const auto t_admit         = Clock::now();
                    AdmissionProgress progress = try_admit_one();
                    // Continuous admission (PATCHES.md #41): with the deferred
                    // first chunk (#30) an admission is CPU-only — it stages
                    // the prompt and leaves the prefill to a mixed round — so
                    // one admission per GPU unit needlessly rations lane
                    // refills and shows up as TTFT. Keep admitting while the
                    // queue holds work, lanes are free and no GPU unit ran.
                    if (progress == AdmissionProgress::ControlProgress) {
                        for (std::uint32_t extra = 1; extra < max_concurrency_; ++extra) {
                            bool lane_free = false;
                            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                                lane_free = lane_free || slots_[lane] == nullptr;
                            }
                            if (!lane_free) { break; }
                            {
                                std::lock_guard lock(queue_mutex_);
                                if (pending_.empty()) { break; }
                            }
                            const AdmissionProgress more = try_admit_one();
                            if (more == AdmissionProgress::None) { break; }
                            if (more == AdmissionProgress::RanGpuUnit) {
                                progress = more;
                                break;
                            }
                        }
                    }
                    seg_timer_.admit +=
                        std::chrono::duration<double>(Clock::now() - t_admit).count();
                    admit_trace_step("admission pass (all steps)", 0, t_admit);
                    if (progress == AdmissionProgress::RanGpuUnit) {
                        previous_unit_was_decode = false;
                        continue;
                    }
                    // Newly staged prompts go to a mixed round next, which carries the decode rows
                    // too, rather than waiting behind a decode round of their own.
                    if (progress == AdmissionProgress::ControlProgress &&
                        (membership.empty() || !prefill_lanes_.empty())) {
                        continue;
                    }
                }

                if (!membership.empty()) {
                    const auto t_decode = Clock::now();
                    last_round_ = LastRound{"decode",
                                            static_cast<std::uint32_t>(membership.size), 0,
                                            last_round_.index + 1};
                    run_decode_round(membership);
                    seg_timer_.decode +=
                        std::chrono::duration<double>(Clock::now() - t_decode).count();
                    seg_timer_.decode_rounds += 1;
                    previous_unit_was_decode = true;
                    continue;
                }
            } catch (const DeviceOutOfMemory& error) {
                if constexpr (kPipelined) {
                    // A pipelined engine has stage flights in flight on other devices, which this
                    // recovery does not unwind: still fatal there.
                    std::fprintf(stderr,
                                 "engine worker loop fatal: %s [last round #%llu kind=%s, pipelined]\n",
                                 error.what(), static_cast<unsigned long long>(last_round_.index),
                                 last_round_.kind);
                    fail_all(std::current_exception());
                    return;
                } else {
                    // Survivable: fail the round's requests, keep the queue, keep serving.
                    if (!recover_from_device_oom(error.what())) { return; }
                    previous_unit_was_decode = false;
                    continue;
                }
            } catch (const std::exception& error) {
                std::fprintf(stderr,
                             "engine worker loop fatal: %s [last round #%llu kind=%s batch=%u "
                             "prefill_lane=%u lanes=%u]\n",
                             error.what(), static_cast<unsigned long long>(last_round_.index),
                             last_round_.kind, last_round_.batch, last_round_.prefill_lane,
                             max_concurrency_);
                fail_all(std::current_exception());
                return;
            } catch (...) {
                std::fprintf(stderr, "engine worker loop fatal: unknown exception\n");
                fail_all(std::current_exception());
                return;
            }
        }
    }

    /// Fault injection for tests (SUROGATE_SERVE_FAULT_WORKER_FATAL=N): once N rounds have run,
    /// the next pass of the worker loop throws an error the worker cannot survive, so the
    /// dead-worker path (/health 503, the process exiting non-zero) can be exercised. Not for
    /// production use.
    void inject_worker_fault() const {
        static const unsigned long long target = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_FAULT_WORKER_FATAL");
            return raw == nullptr ? 0ULL : std::strtoull(raw, nullptr, 10);
        }();
        if (target != 0 && last_round_.index >= target) {
            throw std::runtime_error("injected worker fault (SUROGATE_SERVE_FAULT_WORKER_FATAL)");
        }
    }

    // Failure-path diagnostic (PATCHES.md #49): the wide-band corruption
    // surfaces as a bad token in the frontend, far from the round that
    // produced it. Recording each round's shape costs two stores and names
    // the producing path in the fatal line.
    struct LastRound {
        const char* kind  = "none";
        std::uint32_t batch = 0;
        std::uint32_t prefill_lane = 0;
        std::uint64_t index = 0;
    };
    LastRound last_round_;

    // Batched prefill (#88). A mixed round streams every touched expert once no matter how
    // many columns it carries, so on an MoE the per-prompt cost of prefill falls steeply with
    // width: the 35B's routed GEMMs measure 1.26 us per token at 640 columns and 0.65 at
    // 2,176. Waiting a few rounds to stage several prompts and prefilling them together is
    // therefore real work saved - unlike a dense model, where the column cost is flat and the
    // same trade is algebraically a no-op (see the 27B round-cost model in BENCHMARKS.md).
    //
    // A staged prompt is not decode-ready, so holding it back costs no decode throughput; it
    // costs that prompt's own latency, and only while the deferral bound allows.
    static std::size_t mixed_prefill_batch_target() {
        static const std::size_t target = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_PREFILL_BATCH");
            if (raw == nullptr || *raw == '\0') { return std::size_t{1}; }
            const long parsed = std::strtol(raw, nullptr, 10);
            if (parsed <= 1) { return std::size_t{1}; }
            return std::min(static_cast<std::size_t>(parsed), runtime::kMaximumMixedPrefills);
        }();
        return target;
    }

    /// Fraction of the time decoding sequences get to themselves while long prompts prefill. A
    /// mixed round gives each decoding sequence one token (an MTP verify round a few), and with
    /// a long prompt at a long context a mixed round takes most of a second (0.75 s with a
    /// 100k-token prompt on the 35B on a DGX Spark), so an agent's reply crawled at about
    /// 1.4 tok/s until every staged prompt was done. After each mixed round that carried decode
    /// rows and took longer than `kDecodeShareMinMixedRound` per token it gave each lane,
    /// decode-only rounds run for share / (1 - share) of its time; prompts keep the rest. A
    /// round whose lanes already decoded at 4 tok/s or more earns nothing: an ordinary mixed
    /// round under 0.25 s, or an MTP round that verified drafts beside the prompt and licensed
    /// ~2.7 tokens a lane, under ~0.7 s.
    /// SUROGATE_SERVE_DECODE_SHARE, in [0, 0.9]; 0 leaves every round mixed.
    static double decode_share() {
        static const double share = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_DECODE_SHARE");
            if (raw == nullptr || *raw == '\0') { return 0.25; }
            return std::clamp(std::strtod(raw, nullptr), 0.0, 0.9);
        }();
        return share;
    }

    /// Debug, for tests of batch composition (SUROGATE_SERVE_DEBUG_ADMIT_GATE=N, N >= 2; unset or < 2: off, no
    /// effect): while no lane holds a request, admission waits until N requests are pending (each wait at most
    /// 20 s), so a test's N requests are admitted in one pass and staged in arrival order -- the rounds they then
    /// share are fixed by their lengths, order and options, not by when their HTTP requests landed.
    static std::size_t debug_admit_gate() {
        static const std::size_t gate = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_DEBUG_ADMIT_GATE");
            if (raw == nullptr || *raw == '\0') { return std::size_t{0}; }
            const long parsed = std::strtol(raw, nullptr, 10);
            return parsed > 1 ? static_cast<std::size_t>(parsed) : std::size_t{0};
        }();
        return gate;
    }

    static std::uint32_t mixed_prefill_batch_wait_rounds() {
        static const std::uint32_t rounds = [] {
            const char* raw = std::getenv("SUROGATE_SERVE_PREFILL_BATCH_WAIT");
            if (raw == nullptr || *raw == '\0') { return std::uint32_t{8}; }
            const long parsed = std::strtol(raw, nullptr, 10);
            return parsed > 0 ? static_cast<std::uint32_t>(parsed) : std::uint32_t{8};
        }();
        return rounds;
    }

    std::uint32_t deferred_mixed_rounds_ = 0;
    /// Seconds of decode-only rounds still owed to the decoding sequences while prompts prefill
    /// (`decode_share`). Negative once a decode round overran it; cleared when nothing prefills.
    double decode_share_credit_s_ = 0.0;
    /// Mean tokens the last mixed round licensed per decode lane (1 for an ordinary round).
    double last_mixed_tokens_per_lane_ = 1.0;
    static constexpr double kDecodeShareCreditCap     = 2.0;
    static constexpr double kDecodeShareMinMixedRound = 0.25;

    struct SegmentTimer {
        bool enabled = std::getenv("SUROGATE_SERVE_ROUND_TIMING") != nullptr;
        double boundary = 0, admit = 0, mixed = 0, decode = 0, prefill = 0, finish = 0;
        double preview = 0, resolve = 0, append = 0, stats = 0;
        std::uint64_t mixed_rounds = 0, decode_rounds = 0, prefill_steps = 0, finish_steps = 0;
        std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
        void maybe_report() {
            if (!enabled) { return; }
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - last).count() < 5.0) { return; }
            std::fprintf(stderr,
                         "round-timing: boundary %.0fms admit %.0fms mixed %.0fms/%llu decode "
                         "%.0fms/%llu prefill %.0fms/%llu finish %.0fms/%llu | preview %.0fms "
                         "resolve %.0fms append %.0fms stats %.0fms (per 5s)\n",
                         boundary * 1e3, admit * 1e3, mixed * 1e3,
                         static_cast<unsigned long long>(mixed_rounds), decode * 1e3,
                         static_cast<unsigned long long>(decode_rounds), prefill * 1e3,
                         static_cast<unsigned long long>(prefill_steps), finish * 1e3,
                         static_cast<unsigned long long>(finish_steps), preview * 1e3,
                         resolve * 1e3, append * 1e3, stats * 1e3);
            boundary = admit = mixed = decode = prefill = finish = 0;
            preview = resolve = append = stats = 0;
            mixed_rounds = decode_rounds = prefill_steps = finish_steps = 0;
            last         = now;
        }
    };
    SegmentTimer seg_timer_;

    Instance& instance_;
    const std::uint32_t max_concurrency_;
    const std::uint32_t max_round_rows_;
    const SpeculativeBackend speculative_backend_;
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const AdmissionResources admission_capacity_;

    mutable std::mutex execution_mutex_;
    std::atomic<int> pause_waiters_{0};
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::condition_variable places_cv_; ///< with queue_mutex_: reserve() waits here for places
    struct ReservationWaiter {
        std::uint64_t ticket = 0;
        std::uint32_t count  = 0;
    };
    std::deque<ReservationWaiter> reservation_waiters_; ///< guarded by queue_mutex_, oldest first
    std::uint64_t next_reservation_ticket_ = 0;
    bool asleep_ = false; ///< guarded by queue_mutex_; set by sleep(), cleared by wake()
    bool accepting_ = true; ///< close admission while draining, before parking the worker
    // Declared before anything that holds a Request: a request's reserved places go back into it.
    std::size_t outstanding_       = 0;
    std::deque<std::shared_ptr<Request>> pending_;
    std::uint64_t next_request_id_ = 1;
    std::vector<std::shared_ptr<Request>> slots_;
    // Multi-prompt prefill (#80): several prompts can be staged at once and share a round.
    // The first one owns the round's card; the rest ride along as extra segments.
    class PrefillLaneSet {
      public:
        [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
        [[nodiscard]] std::size_t size() const noexcept { return size_; }
        [[nodiscard]] bool full() const noexcept { return size_ >= lanes_.size(); }
        [[nodiscard]] std::uint32_t front() const { return lanes_.at(0); }
        [[nodiscard]] std::span<const std::uint32_t> span() const noexcept {
            return std::span<const std::uint32_t>(lanes_.data(), size_);
        }
        [[nodiscard]] bool contains(std::uint32_t lane) const noexcept {
            return std::find(lanes_.begin(), lanes_.begin() + static_cast<std::ptrdiff_t>(size_),
                             lane) != lanes_.begin() + static_cast<std::ptrdiff_t>(size_);
        }
        void add(std::uint32_t lane) { insert(size_, lane); }
        void insert(std::size_t position, std::uint32_t lane) {
            if (full() || contains(lane) || position > size_) {
                throw std::logic_error("prefill lane set overflow");
            }
            for (std::size_t i = size_; i > position; --i) { lanes_[i] = lanes_[i - 1]; }
            lanes_[position] = lane;
            ++size_;
        }
        // Erasing keeps the order so the round's card owner stays stable.
        void erase(std::uint32_t lane) noexcept {
            for (std::size_t i = 0; i < size_; ++i) {
                if (lanes_[i] != lane) { continue; }
                for (std::size_t j = i + 1; j < size_; ++j) { lanes_[j - 1] = lanes_[j]; }
                --size_;
                return;
            }
        }
        void clear() noexcept { size_ = 0; }

      private:
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> lanes_{};
        std::size_t size_ = 0;
    };
    PrefillLaneSet prefill_lanes_;
    std::vector<std::uint64_t> lane_plan_versions_;
    /// When each lane last finished a request (a counter, not a time): the eviction order
    /// among retained lanes that a new request would reuse equally little of.
    std::vector<std::uint64_t> lane_released_at_;
    std::uint64_t lane_release_clock_ = 0;
    std::vector<std::uint8_t> cancellation_snapshot_;
    std::uint32_t next_decode_lane_ = 0;
    std::optional<AdmissionProtection> protection_;
    std::uint64_t next_protection_epoch_ = 1;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    bool stopping_ = false;
    bool failed_   = false;
    std::uint64_t device_oom_rounds_ = 0; ///< rounds recovered from out of device memory
    bool kv_on_demand_ = false;           ///< --kv-admission ondemand, where the program supports it
    /// Lanes the growth pass could not grow this round and that wait for the device gate.
    std::vector<std::uint8_t> kv_stalled_;
    KvForcedPreemption kv_forced_preemption_;
    std::size_t kv_media_limit_    = 0; ///< prepared media on-demand requests may keep (bytes)
    std::size_t kv_media_retained_ = 0; ///< prepared media they keep now
    ops::EngineOpsContext* ops_context_ = nullptr;
    int device_ = 0;
    std::thread worker_;
};

/// The executor variant matching a variant of target instances.
///
/// An engine holds whichever executor its loaded target needs, so the two
/// variants have to stay in step: one alternative each, in the same order, plus
/// the empty state an engine has before it constructs one. Writing the second
/// list out by hand meant that adding a target and forgetting this file gave a
/// std::get on the wrong alternative rather than a compile error, so it derives
/// from the first list instead.
template <class TargetVariant> struct ExecutorVariant;

template <class... Instances>
struct ExecutorVariant<std::variant<std::unique_ptr<Instances>...>> {
    using type =
        std::variant<std::monostate, std::unique_ptr<ConcurrentExecutor<Instances>>...>;
};

template <class TargetVariant>
using ExecutorVariantFor = typename ExecutorVariant<TargetVariant>::type;

} // namespace sinfer::runtime
