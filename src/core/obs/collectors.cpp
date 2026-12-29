#include "ninfer/obs/collectors.h"

#include "ninfer/obs/json_codec.h"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace ninfer::obs {
namespace {

using Counter = std::atomic<std::uint64_t>;
static_assert(Counter::is_always_lock_free);
constexpr auto relaxed = std::memory_order_relaxed;

// One writer, so the payload only needs atomic loads/stores, no locked RMW.
void add(Counter& counter, std::uint64_t delta) noexcept {
    counter.store(counter.load(relaxed) + delta, relaxed);
}

struct AtomicBucket {
    Counter steps{0};
    Counter rows{0};
    Counter prefill_rows{0};
    Counter decode_rows{0};
    Counter spec_rows{0};
    Counter input_tokens{0};
    Counter committed_tokens{0};
    Counter drafted_tokens{0};
    Counter accepted_tokens{0};
    Counter total_latency_ns{0};
    Counter busy_cadence_ns{0};
    Counter min_latency_ns{UINT64_MAX};
    Counter max_latency_ns{0};
    Counter steady_steps{0};
    Counter steady_tokens{0};
    Counter steady_ns{0};

    void update(const StepCommitRecord& r, std::uint64_t busy, std::uint64_t steady) noexcept {
        const auto latency = r.committed_ns - std::min(r.committed_ns, r.submitted_ns);
        add(steps, 1);
        add(rows, r.active_rows);
        add(prefill_rows, r.prefill_rows);
        add(decode_rows, r.decode_rows);
        add(spec_rows, r.spec_rows);
        add(input_tokens, r.input_tokens);
        add(committed_tokens, r.committed_decode_tokens);
        add(drafted_tokens, r.drafted_tokens);
        add(accepted_tokens, r.accepted_tokens);
        add(total_latency_ns, latency);
        add(busy_cadence_ns, busy);
        min_latency_ns.store(std::min(latency, min_latency_ns.load(relaxed)), relaxed);
        max_latency_ns.store(std::max(latency, max_latency_ns.load(relaxed)), relaxed);
        if (steady) {
            add(steady_steps, 1);
            add(steady_tokens, r.committed_decode_tokens);
            add(steady_ns, steady);
        }
    }

    StepBucketSnapshot read() const noexcept {
        StepBucketSnapshot out{};
        out.steps = steps.load(relaxed);
        if (!out.steps) return out;
        out.rows             = rows.load(relaxed);
        out.prefill_rows     = prefill_rows.load(relaxed);
        out.decode_rows      = decode_rows.load(relaxed);
        out.spec_rows        = spec_rows.load(relaxed);
        out.input_tokens     = input_tokens.load(relaxed);
        out.committed_tokens = committed_tokens.load(relaxed);
        out.drafted_tokens   = drafted_tokens.load(relaxed);
        out.accepted_tokens  = accepted_tokens.load(relaxed);
        out.total_latency_ns = total_latency_ns.load(relaxed);
        out.busy_cadence_ns  = busy_cadence_ns.load(relaxed);
        out.min_latency_ns   = min_latency_ns.load(relaxed);
        out.max_latency_ns   = max_latency_ns.load(relaxed);
        out.steady_steps     = steady_steps.load(relaxed);
        out.steady_tokens    = steady_tokens.load(relaxed);
        out.steady_ns        = steady_ns.load(relaxed);

        return out;
    }
};

struct StepTimingWindow {
    struct Sample {
        Counter begin{}, end{}, poll_commit{}, schedule_prep{}, control_wire{}, stage_launch{},
            gpu{}, min_gpu{};
    };

    std::array<Sample, kStepTimingWindowCapacity> ring{};
    Counter written{};
    std::uint64_t previous_done = 0; // writer only

    void record(const StepCommitRecord& r, bool interrupted) noexcept {
        const auto index = written.load(relaxed);
        auto& slot       = ring[index % ring.size()];
        // Preserve the preceding commit boundary even when it rolls out of the window.
        const bool consecutive = previous_done && !interrupted && previous_done <= r.committed_ns;
        slot.begin.store(consecutive ? previous_done : r.submitted_ns, relaxed);
        slot.end.store(r.committed_ns, relaxed);
        slot.poll_commit.store(r.timing.poll_commit_ns, relaxed);
        slot.schedule_prep.store(r.timing.schedule_prep_ns, relaxed);
        slot.control_wire.store(r.timing.control_wire_ns, relaxed);
        slot.stage_launch.store(r.timing.stage_launch_ns, relaxed);
        slot.gpu.store(r.timing.gpu_active_ns, relaxed);
        slot.min_gpu.store(r.timing.min_gpu_active_ns, relaxed);
        previous_done = r.committed_ns;
        written.store(index + 1, relaxed);
    }

    void read(std::vector<StepCommitRecord>& records) const {
        const auto n     = written.load(relaxed);
        const auto count = std::min<std::size_t>(n, ring.size());
        records.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& slot           = ring[(n - count + i) % ring.size()];
            auto& r                    = records[i];
            r.submitted_ns             = slot.begin.load(relaxed);
            r.committed_ns             = slot.end.load(relaxed);
            r.preemption_occurred      = i && records[i - 1].committed_ns != r.submitted_ns;
            r.timing.present           = true;
            r.timing.poll_commit_ns    = slot.poll_commit.load(relaxed);
            r.timing.schedule_prep_ns  = slot.schedule_prep.load(relaxed);
            r.timing.control_wire_ns   = slot.control_wire.load(relaxed);
            r.timing.stage_launch_ns   = slot.stage_launch.load(relaxed);
            r.timing.gpu_active_ns     = slot.gpu.load(relaxed);
            r.timing.min_gpu_active_ns = slot.min_gpu.load(relaxed);
        }
    }
};
} // namespace

struct StepMetricsTable::Storage {
    explicit Storage(std::uint32_t capacity) : by_batch(static_cast<std::size_t>(capacity) + 1) {}

    Counter seq{};
    std::array<AtomicBucket, 4> buckets{};
    std::vector<AtomicBucket> by_batch;
    std::array<Counter, kMaxSpecPositions> attempted{}, accepted{};
    StepTimingWindow timings{};
    std::uint64_t last_step_done_ns = 0;
    std::uint32_t last_pure_batch   = 0;
    bool preempted                  = false;

    std::uint64_t begin_write() noexcept {
        const auto s = seq.load(relaxed);
        seq.store(s + 1, relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        return s + 2;
    }
};

StepMetricsTable::StepMetricsTable(std::uint32_t capacity)
    : storage_(std::make_unique<Storage>(capacity)) {}

StepMetricsTable::~StepMetricsTable() = default;

void StepMetricsTable::notify_preemption() noexcept { storage_->preempted = true; }

void StepMetricsTable::notify_idle() noexcept {
    storage_->last_pure_batch       = 0;
    storage_->timings.previous_done = 0;
}

void StepMetricsTable::clear_timing_window() noexcept {
    auto& s         = *storage_;
    const auto next = s.begin_write();
    s.timings.written.store(0, relaxed);
    s.timings.previous_done = 0;
    s.seq.store(next, std::memory_order_release);
}

void StepMetricsTable::record_commit(const StepCommitRecord& r) noexcept {
    auto& s                = *storage_;
    const bool interrupted = std::exchange(s.preempted, false) || r.preemption_occurred;
    const bool decode      = r.kind == StepKind::Decode || r.kind == StepKind::SpeculativeVerify;
    const bool pure        = decode && r.pure_decode && !interrupted && r.active_rows;
    const auto start       = std::max(s.last_step_done_ns, r.submitted_ns);
    const auto busy        = r.committed_ns - std::min(r.committed_ns, start);
    const auto steady =
        pure && r.active_rows == s.last_pure_batch && r.committed_ns > s.last_step_done_ns
            ? r.committed_ns - s.last_step_done_ns
            : 0;
    s.last_step_done_ns = std::max(s.last_step_done_ns, r.committed_ns);
    s.last_pure_batch   = pure ? r.active_rows : 0;

    const auto next = s.begin_write();
    s.buckets[static_cast<std::size_t>(r.kind)].update(r, busy, steady);
    if (decode && r.active_rows && r.active_rows < s.by_batch.size())
        s.by_batch[r.active_rows].update(r, busy, steady);
    for (std::size_t i = 0; i < kMaxSpecPositions && r.spec_attempted_per_pos[i]; ++i) {
        // A draft reaching position i necessarily attempted every earlier position.
        add(s.attempted[i], r.spec_attempted_per_pos[i]);
        add(s.accepted[i], r.spec_accepted_per_pos[i]);
    }
    if (r.timing.present)
        s.timings.record(r, interrupted);
    else
        s.timings.previous_done = 0;
    s.seq.store(next, std::memory_order_release);
}

StepMetricsSnapshot StepMetricsTable::snapshot() const {
    const auto& s = *storage_;
    StepMetricsSnapshot out;
    std::vector<StepCommitRecord> samples;
    for (;;) {
        const auto seq = s.seq.load(std::memory_order_acquire);
        if (seq & 1U) continue;
        const auto read = [&](StepKind kind) {
            return s.buckets[static_cast<std::size_t>(kind)].read();
        };
        out.prefill            = read(StepKind::Prefill);
        out.decode             = read(StepKind::Decode);
        out.speculative_verify = read(StepKind::SpeculativeVerify);
        out.mixed              = read(StepKind::Mixed);
        out.decode_by_batch.clear();
        for (std::size_t b = 1; b < s.by_batch.size(); ++b) {
            if (s.by_batch[b].steps.load(relaxed))
                out.decode_by_batch.push_back(
                    {static_cast<std::uint32_t>(b), s.by_batch[b].read()});
        }
        for (std::size_t i = 0; i < kMaxSpecPositions; ++i)
            out.per_position[i] = {s.attempted[i].load(relaxed), s.accepted[i].load(relaxed)};
        s.timings.read(samples);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (seq == s.seq.load(relaxed)) break;
    }
    // Sort and compute percentiles only after the consistent read succeeds.
    if (!samples.empty()) out.timing = summarize_step_timings(samples);
    return out;
}

RollingWindow::RollingWindow(std::size_t capacity) : ring_(std::max<std::size_t>(2U, capacity)) {}

void RollingWindow::record(const WindowSample& sample) noexcept {
    ring_[head_] = sample;
    head_        = (head_ + 1U) % ring_.size();
    if (count_ < ring_.size()) ++count_;
}

WindowRates RollingWindow::rates(std::uint32_t horizon_seconds) const noexcept {
    WindowRates out{};
    if (count_ < 2U) return out;

    const std::size_t latest_idx = (head_ + ring_.size() - 1U) % ring_.size();
    const WindowSample& latest   = ring_[latest_idx];
    const std::uint64_t target_ns =
        static_cast<std::uint64_t>(std::max<std::uint32_t>(1U, horizon_seconds)) * 1'000'000'000ULL;

    // Walk backward to find the sample at or just before the start of the horizon.
    std::size_t base_idx = (head_ + ring_.size() - count_) % ring_.size();
    for (std::size_t back = 1U; back < count_; ++back) {
        const std::size_t idx = (head_ + ring_.size() - 1U - back) % ring_.size();
        base_idx              = idx;
        if (latest.monotonic_ns >= ring_[idx].monotonic_ns &&
            (latest.monotonic_ns - ring_[idx].monotonic_ns) >= target_ns) {
            break;
        }
    }

    const WindowSample& base = ring_[base_idx];
    if (latest.monotonic_ns <= base.monotonic_ns) return out;

    const double dt_s  = static_cast<double>(latest.monotonic_ns - base.monotonic_ns) / 1.0e9;
    out.window_seconds = dt_s;

    auto delta = [](std::uint64_t a, std::uint64_t b) -> std::uint64_t {
        return a >= b ? (a - b) : 0ULL;
    };

    const std::uint64_t d_prefill =
        delta(latest.computed_prefill_tokens, base.computed_prefill_tokens);
    const std::uint64_t d_reused = delta(latest.reused_prompt_tokens, base.reused_prompt_tokens);
    const std::uint64_t d_decode =
        delta(latest.committed_decode_tokens, base.committed_decode_tokens);
    const std::uint64_t d_steps   = delta(latest.decode_steps, base.decode_steps);
    const std::uint64_t d_rows    = delta(latest.decode_row_rounds, base.decode_row_rounds);
    const std::uint64_t d_busy_ns = delta(latest.decode_busy_ns, base.decode_busy_ns);
    const std::uint64_t d_prop    = delta(latest.spec_drafts_proposed, base.spec_drafts_proposed);
    const std::uint64_t d_acc     = delta(latest.spec_drafts_accepted, base.spec_drafts_accepted);
    const std::uint64_t d_srounds = delta(latest.spec_row_rounds, base.spec_row_rounds);

    out.prefill_tokens_per_second = static_cast<double>(d_prefill) / dt_s;
    out.decode_tokens_per_second  = static_cast<double>(d_decode) / dt_s;
    if (d_steps > 0U) {
        out.average_decode_batch = static_cast<double>(d_rows) / static_cast<double>(d_steps);
        out.step_cadence_ms =
            (static_cast<double>(d_busy_ns) / 1.0e6) / static_cast<double>(d_steps);
    }
    if (d_prop > 0U) {
        out.speculative_acceptance_rate = static_cast<double>(d_acc) / static_cast<double>(d_prop);
    }
    if (d_srounds > 0U) {
        out.tokens_per_round = 1.0 + static_cast<double>(d_acc) / static_cast<double>(d_srounds);
    } else if (d_rows > 0U) {
        out.tokens_per_round = static_cast<double>(d_decode) / static_cast<double>(d_rows);
    }
    if (d_prefill + d_reused > 0U) {
        out.prefix_cache_hit_ratio =
            static_cast<double>(d_reused) / static_cast<double>(d_prefill + d_reused);
    }
    return out;
}

namespace {

void trim_error(RequestRecord& record) {
    const auto bounded = bounded_error_message(record.error_message);
    if (bounded.size() < record.error_message.size()) record.error_message = std::string(bounded);
}

} // namespace

RequestLedger::RequestLedger(std::size_t capacity, std::size_t max_active)
    : max_active_(max_active), recent_(capacity) {}

bool RequestLedger::upsert_active(RequestRecord record) {
    trim_error(record);
    std::lock_guard lock(mutex_);
    if (max_active_ && active_.size() >= max_active_ && !active_.contains(record.request_id))
        return false;
    active_.insert_or_assign(record.request_id, std::move(record));
    return true;
}

bool RequestLedger::update_active(std::uint64_t id,
                                  const std::function<void(RequestRecord&)>& update) {
    std::lock_guard lock(mutex_);
    auto it = active_.find(id);
    if (it == active_.end()) return false;
    update(it->second);
    trim_error(it->second);
    return true;
}

void RequestLedger::append_finished(RequestRecord record) {
    if (recent_.empty()) return;
    trim_error(record);
    recent_[head_] = std::move(record);
    head_          = (head_ + 1) % recent_.size();
    count_         = std::min(count_ + 1, recent_.size());
}

void RequestLedger::complete_request(RequestRecord record) {
    std::lock_guard lock(mutex_);
    active_.erase(record.request_id);
    append_finished(std::move(record));
}

bool RequestLedger::complete_request(std::uint64_t id,
                                     const std::function<void(RequestRecord&)>& finish) {
    std::lock_guard lock(mutex_);
    auto it = active_.find(id);
    if (it == active_.end()) return false;
    finish(it->second);
    append_finished(std::move(it->second));
    active_.erase(it);
    return true;
}

RequestLedgerQueryResult RequestLedger::query(std::string_view state, std::size_t limit,
                                              std::string_view ingress) const {
    RequestLedgerQueryResult result;
    const bool all = state.empty() || state == "all";
    if (!all && state != "active" && state != "recent" && state != "failed")
        throw std::invalid_argument("Unknown request state filter");
    if (!limit) return result;
    auto matches = [ingress](const auto& r) {
        return ingress.empty() || ingress_name(r.ingress) == ingress;
    };
    {
        std::lock_guard lock(mutex_);
        if (all || state == "active") {
            for (const auto& [_, r] : active_)
                if (matches(r)) result.active.push_back(r);
        }
        if (state != "active") {
            for (std::size_t i = 0; i < count_ && result.recent.size() < limit; ++i) {
                const auto& r = recent_[(head_ + recent_.size() - 1 - i) % recent_.size()];
                if (matches(r) && (state != "failed" || r.phase == "failed"))
                    result.recent.push_back(r);
            }
        }
    }
    const auto n = std::min(limit, result.active.size());
    std::partial_sort(result.active.begin(), result.active.begin() + static_cast<std::ptrdiff_t>(n),
                      result.active.end(), [](const auto& a, const auto& b) {
                          return a.started_unix_ms != b.started_unix_ms
                                     ? a.started_unix_ms > b.started_unix_ms
                                     : a.request_id > b.request_id;
                      });
    result.active.resize(n);
    return result;
}

// Publish a complete immutable ring view with a single atomic replacement.
// Only the page containing the new event is copied. Concurrent readers keep
// their view while serializing a response, without holding up publication.
struct EventHub::Journal {
    struct Entry {
        ObsEvent event;
        std::string frame;
        std::uint64_t begin_byte;
    };

    static constexpr std::size_t kPageEntries = 32;
    using Page = std::array<std::shared_ptr<const Entry>, kPageEntries>;
    static_assert(kCapacity % kPageEntries == 0);

    struct View {
        std::array<std::shared_ptr<const Page>, kCapacity / kPageEntries> pages{};
        std::uint64_t latest   = 0;
        std::uint64_t end_byte = 0;

        const Entry& at(std::uint64_t seq) const noexcept {
            const auto index = (seq - 1) % kCapacity;
            return *(*pages[index / kPageEntries])[index % kPageEntries];
        }

        bool overflowed(std::uint64_t consumed) const noexcept {
            return latest > consumed && (latest - consumed > kQueueFrames ||
                                         end_byte - at(consumed + 1).begin_byte > kQueueBytes);
        }

        void append(ObsEvent& event) {
            const auto index = latest % kCapacity;
            auto& page       = pages[index / kPageEntries];
            auto updated     = page ? std::make_shared<Page>(*page) : std::make_shared<Page>();
            event.seq        = ++latest;
            auto entry = std::make_shared<Entry>(Entry{event, encode_event_sse(event), end_byte});
            end_byte += entry->frame.size();
            (*updated)[index % kPageEntries] = std::move(entry);
            page                             = std::move(updated);
        }
    };

    std::atomic<std::shared_ptr<const View>> current{std::make_shared<View>()};
};

EventHub::EventHub() : journal_(std::make_shared<Journal>()) {}

std::uint64_t EventHub::latest_seq() const noexcept { return journal_->current.load()->latest; }

bool EventHub::Subscription::closed() const noexcept {
    if (closed_.load(std::memory_order_acquire)) return true;
    auto journal = journal_.lock();
    if (!journal) return true;
    const auto view = journal->current.load();
    if (view->overflowed(consumed_.load(std::memory_order_acquire)))
        closed_.store(true, std::memory_order_release);
    return closed_.load(std::memory_order_acquire);
}

bool EventHub::Subscription::try_pop(std::string& frame) {
    if (closed_.load(std::memory_order_acquire)) return false;
    auto journal = journal_.lock();
    if (!journal) return false;
    const auto view     = journal->current.load();
    const auto consumed = consumed_.load(relaxed);
    if (view->overflowed(consumed)) {
        close();
        return false;
    }
    if (view->latest == consumed) return false;
    frame = view->at(consumed + 1).frame;
    consumed_.store(consumed + 1, std::memory_order_release);
    return true;
}

std::shared_ptr<EventHub::Subscription> EventHub::subscribe(std::uint64_t last_id,
                                                            std::size_t limit) {
    std::lock_guard lock(subscribe_mutex_);
    for (auto& weak : subscribers_) {
        if (auto current = weak.lock(); current && !current->closed()) continue;
        auto sub        = std::make_shared<Subscription>();
        const auto view = journal_->current.load();
        if (last_id && !limit) limit = kQueueFrames;
        // Replay the newest suffix fitting both queue limits, oldest first.
        auto start = view->latest;
        while (start > last_id && view->latest - start < std::min(limit, kQueueFrames) &&
               !view->overflowed(start - 1))
            --start;
        sub->journal_ = journal_;
        sub->consumed_.store(start, relaxed);
        weak = sub;
        return sub;
    }
    return {};
}

RecentEvents EventHub::recent_snapshot(std::size_t limit, std::uint64_t since) const {
    const auto view = journal_->current.load();
    RecentEvents result;
    result.latest_seq = view->latest;
    if (view->latest <= since) return result;
    const auto count = std::min<std::size_t>({view->latest - since, limit, kCapacity});
    result.events.reserve(count);
    for (auto i = view->latest - count; i < view->latest; ++i)
        result.events.push_back(view->at(i + 1).event);
    return result;
}

std::uint64_t EventHub::publish(ObsEvent event) {
    using namespace std::chrono;
    if (!event.timestamp_unix_ms)
        event.timestamp_unix_ms = static_cast<std::uint64_t>(
            duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
    if (!event.monotonic_ns)
        event.monotonic_ns = static_cast<std::uint64_t>(
            duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());

    auto previous = journal_->current.load();
    do {
        auto updated = std::make_shared<Journal::View>(*previous);
        updated->append(event);
        if (journal_->current.compare_exchange_strong(previous, std::move(updated)))
            return event.seq;
    } while (true);
}

std::uint64_t EventHub::publish_and_log(log::Level level, std::string_view component,
                                        std::string_view event, std::string_view pretty_msg,
                                        std::span<const log::Field> fields,
                                        const log::Context& ctx) {
    ObsEvent row;
    row.level       = log::level_name(level);
    row.component   = component;
    row.event       = event;
    row.message     = pretty_msg;
    row.fields_json = log::encode_fields_json(fields);
    row.trace_id    = ctx.trace_id;
    row.request_id  = ctx.request_id;
    const auto seq  = publish(std::move(row));
    log::emit_event(level, component, event, pretty_msg, fields, ctx);
    return seq;
}

} // namespace ninfer::obs
