#include "runtime/engine/host_exposure.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::runtime {

HostExposureTracker::HostExposureTracker(RuntimeHostWorkStats& stats, std::uint32_t max_concurrency)
    : stats_(stats), max_concurrency_(max_concurrency), resident_slots_(max_concurrency),
      current_decode_requests_(max_concurrency) {
    current_decode_lanes_.reserve(max_concurrency);
}

nvtx::Name HostExposureTracker::phase_range_name(EngineHostPhase phase) noexcept {
    switch (phase) {
    case EngineHostPhase::Boundary:
        return nvtx::Name::EngineBoundary;
    case EngineHostPhase::CommitOutput:
        return nvtx::Name::EngineCommitOutput;
    case EngineHostPhase::Maintenance:
        return nvtx::Name::EngineMaintenance;
    }
    return nvtx::Name::EngineBoundary;
}

std::uint64_t HostExposureTracker::elapsed_ns(Clock::time_point started,
                                              Clock::time_point finished) noexcept {
    const auto count =
        std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
    return count > 0 ? static_cast<std::uint64_t>(count) : 0;
}

void HostExposureTracker::set_resident(std::uint32_t lane,
                                       std::shared_ptr<RequestHostTiming> timing,
                                       std::uint64_t request_id,
                                       std::optional<std::size_t>* completion_row,
                                       std::optional<std::size_t>* completion_index) noexcept {
    resident_slots_[lane] = {std::move(timing), request_id, completion_row, completion_index};
    active_exposure_.reset();
}

void HostExposureTracker::clear_resident(std::uint32_t lane) noexcept {
    resident_slots_[lane] = {};
    active_exposure_.reset();
}

ExposureSnapshot HostExposureTracker::active_exposure_set() const {
    if (completion_exposure_) return completion_exposure_->exposed;
    if (active_exposure_) return active_exposure_;
    auto result        = std::make_shared<ActiveExposureSet>();
    result->work_class = current_work_class_;
    result->entries.reserve(max_concurrency_);
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        const auto& slot = resident_slots_[lane];
        if (!slot.timing) continue;
        result->entries.push_back({slot.timing, slot.request_id, lane,
                                   current_work_class_ == HostWorkClass::Decode &&
                                       current_decode_requests_[lane] == slot.request_id,
                                   slot.completion_row, slot.completion_index});
    }
    active_exposure_ = std::move(result);
    return active_exposure_;
}

HostPhaseMeasurement HostExposureTracker::begin_phase() const {
    return HostPhaseMeasurement{
        .started          = Clock::now(),
        .accounted_before = worker_accounted_elapsed_ns_,
        .exposed          = active_exposure_set(),
    };
}

HostExposureClock HostExposureTracker::exposure_clock() const noexcept {
    return {{stats_.engine_boundary_ns, stats_.engine_commit_output_ns,
             stats_.engine_maintenance_ns},
            {stats_.session_call_ns, stats_.executor_poll_ns, stats_.executor_flush_ns,
             stats_.scheduler_yield_ns}};
}

RequestHostTiming HostExposureTracker::request_timing(
    const RequestHostTiming& timing,
    std::optional<std::size_t> completion_exposure_row) const noexcept {
    auto out = timing;
    if (completion_exposure_ && completion_exposure_row) {
        const auto& row = completion_exposure_->exposed->entries[*completion_exposure_row];
        out.expose_since(completion_exposure_->first, exposure_clock(), row.decode);
    }
    return out;
}

void HostExposureTracker::set_work_class(HostWorkClass work_class,
                                         std::span<const std::uint32_t> decode_lanes) {
    if (work_class != HostWorkClass::Decode && !decode_lanes.empty())
        throw std::logic_error("non-decode host work has decode members");
    bool unchanged = current_work_class_ == work_class &&
                     std::equal(current_decode_lanes_.begin(), current_decode_lanes_.end(),
                                decode_lanes.begin(), decode_lanes.end());
    for (auto lane : decode_lanes) {
        if (lane >= resident_slots_.size() || !resident_slots_[lane].timing)
            throw std::logic_error("decode host work has no resident member");
        unchanged &= current_decode_requests_[lane] == resident_slots_[lane].request_id;
    }
    if (unchanged) return;
    for (auto lane : current_decode_lanes_) current_decode_requests_[lane] = 0;
    current_decode_lanes_.assign(decode_lanes.begin(), decode_lanes.end());
    for (auto lane : current_decode_lanes_)
        current_decode_requests_[lane] = resident_slots_[lane].request_id;
    current_work_class_ = work_class;
    active_exposure_.reset();
}

void HostExposureTracker::restore_work_class(const ActiveExposureSet& previous) noexcept {
    for (auto lane : current_decode_lanes_) current_decode_requests_[lane] = 0;
    current_decode_lanes_.clear();
    for (const auto& entry : previous.entries) {
        if (!entry.decode) continue;
        current_decode_lanes_.push_back(entry.lane);
        current_decode_requests_[entry.lane] = entry.request_id;
    }
    current_work_class_ = previous.work_class;
    active_exposure_.reset();
}

void HostExposureTracker::add_class_host_time(HostWorkClass work_class, std::uint64_t host_ns,
                                              std::uint64_t scheduler_yield_ns) noexcept {
    switch (work_class) {
    case HostWorkClass::Decode:
        stats_.decode_host_ns += host_ns;
        stats_.decode_scheduler_yield_ns += scheduler_yield_ns;
        break;
    case HostWorkClass::Prefill:
        stats_.prefill_host_ns += host_ns;
        stats_.prefill_scheduler_yield_ns += scheduler_yield_ns;
        break;
    case HostWorkClass::Control:
        stats_.control_host_ns += host_ns;
        stats_.control_scheduler_yield_ns += scheduler_yield_ns;
        break;
    }
}

void HostExposureTracker::expose_engine_phase(const ActiveExposureSet& exposed,
                                              EngineHostPhase phase,
                                              std::uint64_t elapsed) noexcept {
    if (completion_exposure_ && completion_exposure_->exposed.get() == &exposed) return;
    for (const auto& exposure : exposed.entries)
        exposure.timing->expose_engine(phase, elapsed, exposure.decode);
}

void HostExposureTracker::finish_phase(const HostPhaseMeasurement& measurement,
                                       EngineHostPhase phase) noexcept {
    const std::uint64_t wall   = elapsed_ns(measurement.started, Clock::now());
    const std::uint64_t nested = worker_accounted_elapsed_ns_ - measurement.accounted_before;
    const std::uint64_t own    = wall > nested ? wall - nested : 0;
    switch (phase) {
    case EngineHostPhase::Boundary:
        stats_.engine_boundary_ns += own;
        break;
    case EngineHostPhase::CommitOutput:
        stats_.engine_commit_output_ns += own;
        break;
    case EngineHostPhase::Maintenance:
        stats_.engine_maintenance_ns += own;
        break;
    }
    add_class_host_time(measurement.exposed->work_class, own, 0);
    expose_engine_phase(*measurement.exposed, phase, own);
    worker_accounted_elapsed_ns_ += own;
}

void HostExposureTracker::record_call(CoordinatorCall call, std::uint64_t elapsed,
                                      const ActiveExposureSet& exposed) noexcept {
    switch (call) {
    case CoordinatorCall::Session:
        stats_.session_call_ns += elapsed;
        break;
    case CoordinatorCall::Poll:
        stats_.executor_poll_ns += elapsed;
        break;
    case CoordinatorCall::Flush:
        stats_.executor_flush_ns += elapsed;
        break;
    case CoordinatorCall::Yield:
        stats_.scheduler_yield_ns += elapsed;
        break;
    }
    const bool yielding = call == CoordinatorCall::Yield;
    add_class_host_time(exposed.work_class, yielding ? 0 : elapsed, yielding ? elapsed : 0);
    if (!completion_exposure_ || completion_exposure_->exposed.get() != &exposed)
        for (const auto& exposure : exposed.entries)
            exposure.timing->expose_call(call, elapsed, exposure.decode);
    worker_accounted_elapsed_ns_ += elapsed;
}

void HostExposureTracker::finish_call(const HostPhaseMeasurement& measurement,
                                      CoordinatorCall call) noexcept {
    const auto wall   = elapsed_ns(measurement.started, Clock::now());
    const auto nested = worker_accounted_elapsed_ns_ - measurement.accounted_before;
    record_call(call, wall > nested ? wall - nested : 0, *measurement.exposed);
}

void HostExposureTracker::record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                                        std::uint64_t RuntimeHostWorkStats::*invocation_member,
                                        Clock::time_point started) noexcept {
    stats_.*elapsed_member += elapsed_ns(started, Clock::now());
    ++(stats_.*invocation_member);
}

void HostExposureTracker::begin_completion_exposure() {
    if (completion_exposure_) return;
    completion_exposure_.emplace(CompletionExposure{active_exposure_set(), exposure_clock()});
    const auto& rows = completion_exposure_->exposed->entries;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].completion_row) *rows[i].completion_row = i;
    }
}

} // namespace ninfer::runtime
