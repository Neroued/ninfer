#include "runtime/executor/preparation.h"
#include "distributed/communication/preparation.h"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace ninfer::runtime {
namespace {
namespace dist = distributed;
namespace wire = dist::wire;

std::optional<std::size_t> read_local_host_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            std::uint64_t kib = 0;
            if (iss >> kib) return static_cast<std::size_t>(kib * 1024ULL);
        }
    }
    return std::nullopt;
}

void enter(dist::ExecutionGroup& group, std::span<const ContextCapacityResolution> capacities,
           std::uint32_t attempt, PreparationAction action,
           std::span<const wire::Bytes> reconfigure_payloads = {}) {
    if (action == PreparationAction::Reconfigure &&
        reconfigure_payloads.size() != group.topology().ranks.size())
        throw std::invalid_argument("reconfigure payload count differs from rank count");
    std::vector<dist::OutgoingMessage> messages;
    messages.reserve(group.topology().ranks.size());
    for (const auto& rank : group.topology().ranks) {
        const auto* capacity = capacities.empty() ? nullptr : &capacities[rank.rank];
        wire::Encoder out;
        out.u64(group.topology().plan);
        out.u32(attempt);
        out.u8(static_cast<std::uint8_t>(action));
        out.u64(capacity ? capacity->device_bytes : 0);
        out.u64(capacity ? capacity->control_reservation_bytes : 0);
        out.u64(capacity ? capacity->planned_slack_bytes : 0);
        if (action == PreparationAction::Reconfigure) out.bytes(reconfigure_payloads[rank.rank]);
        messages.push_back(
            {rank.rank, std::make_shared<const wire::Message>(wire::Message{
                            wire::Kind::Enter, group.epoch(), std::move(out).take()})});
    }
    if (!group.try_send(messages, distributed::Traffic::Continuation))
        throw std::runtime_error("preparation control queue is full");
}

std::vector<wire::Payload> receive(dist::ExecutionGroup& group, wire::Kind kind,
                                   std::chrono::milliseconds timeout) {
    std::vector<wire::Payload> result(group.topology().ranks.size());
    for (auto& message : group.receive_all(kind, timeout))
        result.at(message.peer) = std::move(message.message.payload);
    return result;
}

std::vector<RankPreparationReport> receive_reports(dist::ExecutionGroup& group,
                                                   std::uint32_t attempt,
                                                   std::chrono::milliseconds timeout) {
    std::vector<RankPreparationReport> reports;
    reports.reserve(group.topology().ranks.size());
    for (const auto& bytes : receive(group, wire::Kind::Prepared, timeout)) {
        wire::Decoder in(bytes);
        if (in.u64() != group.topology().plan || in.u32() != attempt)
            throw std::runtime_error("rank capacity belongs to another attempt");
        reports.push_back(decode_preparation_report(in));
        in.finish();
    }
    return reports;
}
} // namespace

void encode_preparation_request(wire::Encoder& out, const RankPreparationRequest& r) {
    out.u64(r.plan);
    out.u64(r.memory_headroom_bytes);
    out.bytes(r.model_payload);
}

RankPreparationRequest decode_preparation_request(wire::Decoder& in) {
    return {in.u64(), in.u64(), in.bytes()};
}

void encode_preparation_report(wire::Encoder& out, const RankPreparationReport& r) {
    const auto& plan = r.capacity.plan;
    out.u64(plan.fixed_device_bytes);
    out.u64(plan.fixed_host_bytes);
    out.u32(plan.records.size());
    for (const auto& record : plan.records) {
        out.u64(record.bytes);
        out.u64(record.alignment);
    }
    out.u32(plan.working_sets.size());
    for (const auto& set : plan.working_sets) {
        out.string(set.name);
        out.u32(set.records.size());
        for (const auto& record : set.records) {
            out.u32(record.record_class.index);
            out.u32(record.count);
        }
    }
    out.u64(plan.metadata.fixed_bytes);
    out.u64(plan.metadata.bytes_per_block);
    out.u32(plan.metadata.bytes_per_record.size());
    for (const auto bytes : plan.metadata.bytes_per_record) out.u64(bytes);
    out.u32(plan.reference.tokens_per_request);
    out.u32(plan.reference.request_count);
    out.u64(plan.reference.device_bytes);
    out.u64(r.capacity.available_bytes);
    out.u64(r.capacity.available_host_bytes);
    out.boolean(r.capacity.shared_physical_memory);
    out.u64(r.capacity.host_context_bytes);
    out.u64(r.weight_bytes);
    out.u64(r.host_weight_bytes);
    out.u64(r.staging_bytes);
    out.u64(r.read_bytes);
    out.u64(r.upload_bytes);
    out.f64(r.load_seconds);
    out.u64(r.device_objects);
    out.u64(r.host_objects);
    out.u64(r.free_after_weights_bytes);
    out.boolean(r.preparation_required);
    out.boolean(r.control_owner);
    out.string(r.hardware_class);
    out.string(r.cuda_sync_mode);
}

RankPreparationReport decode_preparation_report(wire::Decoder& in) {
    RankPreparationReport r;
    auto& plan              = r.capacity.plan;
    plan.fixed_device_bytes = in.u64();
    plan.fixed_host_bytes   = in.u64();
    plan.records.resize(in.u32());
    for (auto& record : plan.records) record = {in.u64(), in.u64()};
    plan.working_sets.resize(in.u32());
    for (auto& set : plan.working_sets) {
        set.name = in.string();
        set.records.resize(in.u32());
        for (auto& record : set.records) record = {{in.u32()}, in.u32()};
    }
    plan.metadata.fixed_bytes     = in.u64();
    plan.metadata.bytes_per_block = in.u64();
    plan.metadata.bytes_per_record.resize(in.u32());
    for (auto& bytes : plan.metadata.bytes_per_record) bytes = in.u64();
    plan.reference                    = {in.u32(), in.u32(), in.u64()};
    r.capacity.available_bytes        = in.u64();
    r.capacity.available_host_bytes   = in.u64();
    r.capacity.shared_physical_memory = in.boolean();
    r.capacity.host_context_bytes     = in.u64();
    r.weight_bytes                    = in.u64();
    r.host_weight_bytes               = in.u64();
    r.staging_bytes                   = in.u64();
    r.read_bytes                      = in.u64();
    r.upload_bytes                    = in.u64();
    r.load_seconds                    = in.f64();
    r.device_objects                  = in.u64();
    r.host_objects                    = in.u64();
    r.free_after_weights_bytes        = in.u64();
    r.preparation_required            = in.boolean();
    r.control_owner                   = in.boolean();
    r.hardware_class                  = in.string();
    r.cuda_sync_mode                  = in.string();
    return r;
}

Phase1Preparation prepare_group_phase1(dist::ExecutionGroup& group,
                                       std::span<const wire::Bytes> payloads,
                                       std::size_t memory_headroom_bytes,
                                       std::chrono::milliseconds timeout) {
    if (payloads.size() != group.topology().ranks.size())
        throw std::invalid_argument("preparation payload count differs from rank count");
    try {
        std::vector<dist::OutgoingMessage> requests;
        requests.reserve(group.topology().ranks.size());
        for (const auto& rank : group.topology().ranks) {
            wire::Encoder out;
            encode_preparation_request(
                out, {group.topology().plan, memory_headroom_bytes, payloads[rank.rank]});
            requests.push_back(
                {rank.rank, std::make_shared<const wire::Message>(wire::Message{
                                wire::Kind::Prepare, group.epoch(), std::move(out).take()})});
        }
        if (!group.try_send(requests))
            throw std::runtime_error("rank preparation payloads exceed control capacity");
        Phase1Preparation state;
        state.reports = receive_reports(group, 0, timeout);
        enter(group, {}, 0, PreparationAction::PrepareCommunication);
        dist::prepare_communication(group, timeout);
        // Unified physical memory sampling point: after immutable weights AND persistent comms.
        state.reports = receive_reports(group, 0, timeout);
        return state;
    } catch (const std::exception& error) {
        group.fail(error.what());
        throw;
    }
}

void release_group_phase2(dist::ExecutionGroup& group, Phase1Preparation& phase1,
                          std::chrono::milliseconds timeout,
                          std::span<const wire::Bytes> reconfigure_payloads) {
    const auto action =
        reconfigure_payloads.empty() ? PreparationAction::Release : PreparationAction::Reconfigure;
    enter(group, {}, phase1.attempt, action, reconfigure_payloads);
    ++phase1.attempt;
    if (!reconfigure_payloads.empty()) phase1.calibrated = false;
    phase1.reports = receive_reports(group, phase1.attempt, timeout);
}

GroupPreparation
prepare_group_phase2(dist::ExecutionGroup& group, Phase1Preparation& phase1,
                     ContextCapacityPolicy policy, std::chrono::milliseconds timeout,
                     ControlPreparation control,
                     std::optional<std::size_t> coordinator_host_available_bytes) {
    GroupPreparation result;
    result.reports = phase1.reports;
    std::string allocation_failure;
    const auto allocated = [&](std::uint32_t attempt, bool description) {
        bool success = true;
        if (description) result.layouts.clear();
        const auto replies = receive(group, wire::Kind::Allocated, timeout);
        for (std::size_t rank = 0; rank < replies.size(); ++rank) {
            const auto& bytes = replies[rank];
            wire::Decoder in(bytes);
            if (in.u64() != group.topology().plan || in.u32() != attempt)
                throw std::runtime_error("rank preparation response belongs to another attempt");
            const bool ready = in.boolean();
            success &= ready;
            const auto failure = in.string();
            if (!ready) allocation_failure = "rank " + std::to_string(rank) + ": " + failure;
            if (description) {
                const auto layout = in.bytes();
                result.layouts.emplace_back(wire::Bytes(layout.begin(), layout.end()));
            }
            in.finish();
        }
        return success;
    };

    try {
        for (std::uint32_t pass = 0; pass < 2; ++pass) {
            const auto attempt = phase1.attempt;
            result.reports     = phase1.reports;
            if (!phase1.calibrated &&
                std::any_of(result.reports.begin(), result.reports.end(),
                            [](const auto& report) { return report.preparation_required; })) {
                enter(group, result.capacities, attempt, PreparationAction::PrepareProbe);
                if (!allocated(attempt, false))
                    throw DeviceAllocationError(allocation_failure.c_str());
                enter(group, result.capacities, attempt, PreparationAction::Calibrate);
                phase1.reports = receive_reports(group, attempt, timeout);
                enter(group, result.capacities, attempt, PreparationAction::PrepareRebuildProbe);
                if (!allocated(attempt, false))
                    throw DeviceAllocationError(allocation_failure.c_str());
                enter(group, result.capacities, attempt, PreparationAction::CalibrateRebuild);
                phase1.reports    = receive_reports(group, attempt, timeout);
                phase1.calibrated = true;
                result.reports    = phase1.reports;
            }
            std::vector<RankCapacityOffer> offers;
            offers.reserve(result.reports.size());
            std::optional<std::size_t> control_owner;
            for (std::size_t rank = 0; rank < result.reports.size(); ++rank) {
                const auto& report = result.reports[rank];
                offers.push_back(report.capacity);
                if (report.control_owner) {
                    if (control_owner)
                        throw std::logic_error("Context directory has multiple memory owners");
                    control_owner = rank;
                }
            }
            const auto coord_host =
                control_owner ? std::nullopt
                              : (coordinator_host_available_bytes
                                     ? coordinator_host_available_bytes
                                     : read_local_host_available_bytes());
            result.capacities =
                resolve_group_context_capacity(policy, offers, control_owner, coord_host);
            enter(group, result.capacities, attempt, PreparationAction::Allocate);
            bool success = allocated(attempt, true);
            if (success) {
                enter(group, result.capacities, attempt, PreparationAction::PrepareExecution);
                success = allocated(attempt, true);
            }
            if (success) {
                if (control.prepare) control.prepare(result.layouts);
                enter(group, result.capacities, attempt, PreparationAction::CheckMemory);
                if (allocated(attempt, true)) {
                    result.attempt = attempt;
                    return result;
                }
            }
            if (pass == 1 || policy.mode == ContextCapacityMode::Explicit)
                throw ContextBudgetError(allocation_failure);
            if (control.release) control.release();
            release_group_phase2(group, phase1, timeout);
        }
        throw std::logic_error("preparation attempt exhausted");
    } catch (...) {
        if (control.release) control.release();
        throw;
    }
}

GroupPreparation
prepare_execution_group(dist::ExecutionGroup& group, std::span<const wire::Bytes> payloads,
                        ContextCapacityPolicy policy, std::size_t memory_headroom_bytes,
                        std::chrono::milliseconds timeout, ControlPreparation control) {
    try {
        auto phase1 = prepare_group_phase1(group, payloads, memory_headroom_bytes, timeout);
        return prepare_group_phase2(group, phase1, policy, timeout, std::move(control));
    } catch (const std::exception& error) {
        group.fail(error.what());
        throw;
    }
}

void activate_execution_group(dist::ExecutionGroup& group, const GroupPreparation& prepared,
                              std::chrono::milliseconds timeout) {
    try {
        enter(group, prepared.capacities, prepared.attempt, PreparationAction::Activate);
        for (const auto& bytes : receive(group, wire::Kind::Ready, timeout)) {
            wire::Decoder in(bytes);
            if (in.u64() != group.topology().plan || in.u32() != prepared.attempt)
                throw std::runtime_error("rank readiness belongs to another preparation attempt");
            in.finish();
        }
    } catch (const std::exception& error) {
        group.fail(error.what());
        throw;
    }
}
} // namespace ninfer::runtime
