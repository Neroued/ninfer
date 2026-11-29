#pragma once

#include "core/nvtx.h"
#include "ninfer/types.h"
#include "runtime/engine/request_record.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime {

enum class HostWorkClass : std::uint8_t {
    Decode,
    Prefill,
    Control,
};

using EngineHostPhase = RequestEngineHostPhase;

struct ActiveExposureEntry {
    std::shared_ptr<RequestHostTiming> timing;
    std::uint64_t request_id                      = 0;
    std::uint32_t lane                            = 0;
    bool decode                                   = false;
    std::optional<std::size_t>* completion_row    = nullptr;
    std::optional<std::size_t>* completion_index  = nullptr;
};

struct ActiveExposureSet {
    HostWorkClass work_class = HostWorkClass::Control;
    std::vector<ActiveExposureEntry> entries;
};

using ExposureSnapshot = std::shared_ptr<const ActiveExposureSet>;

struct HostPhaseMeasurement {
    using Clock = std::chrono::steady_clock;

    Clock::time_point started;
    std::uint64_t accounted_before = 0;
    ExposureSnapshot exposed;
};

struct CompletionExposure {
    ExposureSnapshot exposed;
    HostExposureClock first;
};

// Non-template host-side timing & exposure tracker owned by value inside EngineCore.
// Compiled once in ninfer_runtime_support rather than once per model template instantiation.
class HostExposureTracker {
public:
    using Clock = std::chrono::steady_clock;

    HostExposureTracker(RuntimeHostWorkStats& stats, std::uint32_t max_concurrency);

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept;
    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept;

    void set_resident(std::uint32_t lane, std::shared_ptr<RequestHostTiming> timing,
                      std::uint64_t request_id, std::optional<std::size_t>* completion_row,
                      std::optional<std::size_t>* completion_index) noexcept;
    void clear_resident(std::uint32_t lane) noexcept;

    [[nodiscard]] ExposureSnapshot active_exposure_set() const;
    [[nodiscard]] HostPhaseMeasurement begin_phase() const;
    [[nodiscard]] HostExposureClock exposure_clock() const noexcept;
    [[nodiscard]] RequestHostTiming
    request_timing(const RequestHostTiming& timing,
                   std::optional<std::size_t> completion_exposure_row) const noexcept;

    void set_work_class(HostWorkClass work_class,
                        std::span<const std::uint32_t> decode_lanes = {});
    void restore_work_class(const ActiveExposureSet& previous) noexcept;

    void finish_phase(const HostPhaseMeasurement& measurement, EngineHostPhase phase) noexcept;
    void record_call(CoordinatorCall call, std::uint64_t elapsed,
                     const ActiveExposureSet& exposed) noexcept;
    void finish_call(const HostPhaseMeasurement& measurement, CoordinatorCall call) noexcept;
    void record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::*invocation_member,
                       Clock::time_point started) noexcept;

    void begin_completion_exposure();

    template <class ReadyEndClockFn>
    void finish_completion_exposure(ReadyEndClockFn&& ready_end_clock) noexcept {
        if (!completion_exposure_) return;
        const auto last = exposure_clock();
        for (const auto& row : completion_exposure_->exposed->entries) {
            const auto end_clock =
                row.completion_index && *row.completion_index
                    ? ready_end_clock(**row.completion_index)
                    : std::optional<HostExposureClock>{};
            row.timing->expose_since(completion_exposure_->first, end_clock ? *end_clock : last,
                                     row.decode);
            if (row.completion_row) row.completion_row->reset();
        }
        completion_exposure_.reset();
    }

private:
    struct ResidentSlotRef {
        std::shared_ptr<RequestHostTiming> timing;
        std::uint64_t request_id                     = 0;
        std::optional<std::size_t>* completion_row   = nullptr;
        std::optional<std::size_t>* completion_index = nullptr;
    };

    void add_class_host_time(HostWorkClass work_class, std::uint64_t host_ns,
                             std::uint64_t scheduler_yield_ns) noexcept;
    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept;

    RuntimeHostWorkStats& stats_;
    std::uint32_t max_concurrency_ = 0;
    std::vector<ResidentSlotRef> resident_slots_;
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    HostWorkClass current_work_class_          = HostWorkClass::Control;
    std::vector<std::uint32_t> current_decode_lanes_;
    std::vector<std::uint64_t> current_decode_requests_;
    mutable ExposureSnapshot active_exposure_;
    std::optional<CompletionExposure> completion_exposure_;
};

class EnginePhaseScope {
public:
    EnginePhaseScope(HostExposureTracker& tracker, EngineHostPhase phase)
        : tracker_(tracker), phase_(phase), measurement_(tracker.begin_phase()) {
        range_.emplace(HostExposureTracker::phase_range_name(phase), nvtx::Category::Runtime);
    }

    ~EnginePhaseScope() { finish(); }

    EnginePhaseScope(const EnginePhaseScope&)            = delete;
    EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

    void pause_range() noexcept { range_.reset(); }

    void resume_range() noexcept {
        if (active_ && !range_) {
            range_.emplace(HostExposureTracker::phase_range_name(phase_), nvtx::Category::Runtime);
        }
    }

    void checkpoint() {
        if (!active_) { return; }
        tracker_.finish_phase(measurement_, phase_);
        active_      = false;
        measurement_ = tracker_.begin_phase();
        active_      = true;
    }

    void finish() noexcept {
        if (!active_) { return; }
        range_.reset();
        tracker_.finish_phase(measurement_, phase_);
        active_ = false;
    }

private:
    HostExposureTracker& tracker_;
    EngineHostPhase phase_;
    HostPhaseMeasurement measurement_;
    std::optional<nvtx::ScopedRange> range_;
    bool active_ = true;
};

class ExecutionCallScope {
public:
    explicit ExecutionCallScope(HostExposureTracker& tracker,
                                CoordinatorCall call = CoordinatorCall::Session)
        : tracker_(tracker), call_(call), measurement_(tracker.begin_phase()) {}

    ~ExecutionCallScope() noexcept { finish(); }

    ExecutionCallScope(const ExecutionCallScope&)            = delete;
    ExecutionCallScope& operator=(const ExecutionCallScope&) = delete;

    void finish() noexcept {
        if (!active_) { return; }
        tracker_.finish_call(measurement_, call_);
        active_ = false;
    }

private:
    HostExposureTracker& tracker_;
    CoordinatorCall call_;
    HostPhaseMeasurement measurement_;
    bool active_ = true;
};

} // namespace ninfer::runtime
