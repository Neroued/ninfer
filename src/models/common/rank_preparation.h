#pragma once

#include "core/platform.h"
#include "models/common/graph_preparation.h"
#include "runtime/engine/context_capacity.h"
#include "runtime/executor/preparation.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::rank_preparation {

template <class Instance>
[[nodiscard]] runtime::RankPreparationReport
make_report(std::string_view model_label, const std::unique_ptr<Instance>& instance,
            const runtime::ContextCapacityPlan& capacity, const GraphMemorySummary& graph_memory,
            bool use_cuda_graph, bool control_owner, std::size_t available) {
    if (!instance)
        throw std::logic_error(std::string(model_label) +
                               " parameters have not been materialized");
    const auto& model  = *instance->model;
    const auto& s      = model.storage_stats();
    const auto reserve = graph_memory.rebuild_estimate_bytes;
    return {.capacity             = {capacity, available > reserve ? available - reserve : 0},
            .weight_bytes         = s.device_capacity_bytes + model.metadata_bytes(),
            .host_weight_bytes    = s.host_capacity_bytes,
            .staging_bytes        = s.peak_staging_bytes,
            .read_bytes           = s.read_bytes,
            .upload_bytes         = s.h2d_bytes,
            .load_seconds         = s.upload_seconds,
            .device_objects       = s.device_object_count,
            .host_objects         = s.host_object_count,
            .preparation_required = use_cuda_graph,
            .control_owner        = control_owner};
}

template <class ProbePtr>
void calibrate_probe(DeviceContext& device, ProbePtr& probe, GraphMemorySummary& graph_memory) {
    if (!probe) return;
    graph_memory = begin_graph_calibration(
        device, [&](GraphPreparationMode mode) { return probe->prepare_execution(mode); },
        [&] { probe->release_execution(); });
    probe.reset();
    device.synchronize();
}

template <class ProbePtr>
void calibrate_rebuild_probe(DeviceContext& device, ProbePtr& probe,
                             GraphMemorySummary& graph_memory) {
    if (!probe) return;
    complete_graph_calibration(
        graph_memory, device,
        [&](GraphPreparationMode mode) { return probe->prepare_execution(mode); },
        [&] { probe->release_execution(); });
    probe.reset();
    device.synchronize();
}

template <class Instance>
[[nodiscard]] runtime::ContextCapacityResolution
resolve_prepare_capacity(std::string_view model_label, const std::unique_ptr<Instance>& instance,
                         const runtime::ContextCapacityPlan& capacity_plan,
                         const GraphMemorySummary& graph_memory, bool control_owner,
                         runtime::ContextCapacity capacity, std::size_t available,
                         std::size_t available_host) {
    if (!instance || instance->program)
        throw std::logic_error(
            std::string(model_label) +
            " resource allocation requires weights and an empty resource slot");
    const auto reserve  = graph_memory.rebuild_estimate_bytes;
    available           = available > reserve ? available - reserve : 0;
    const auto reserved = capacity_plan.reservation_bytes(capacity);
    const auto control =
        control_owner && NINFER_SHARED_PHYSICAL_MEMORY ? capacity_plan.control_bytes(capacity) : 0;
    if (reserved > available || control > available - reserved) {
        const auto required = reserved + control;
        throw std::runtime_error(std::string(model_label) +
                                 " rank allocation budget exceeded: required " +
                                 std::to_string(required) + " bytes, available " +
                                 std::to_string(available) + " bytes, shortfall " +
                                 std::to_string(required - available) + " bytes");
    }
    return runtime::resolve_context_capacity(
        ContextCapacityPolicy::explicit_capacity(capacity.device_bytes), capacity_plan, available,
        available_host, NINFER_SHARED_PHYSICAL_MEMORY != 0, control_owner);
}

template <class Instance>
void release_program(std::unique_ptr<Instance>& instance, GraphMemorySummary& graph_memory) {
    if (instance && instance->program) {
        instance->program->drain();
        if (const auto graph = instance->program->resource_budget().graphs)
            graph_memory.rebuild_estimate_bytes =
                std::max(graph_memory.rebuild_estimate_bytes, graph->preparation_peak_bytes);
        instance->program.reset();
    }
}

template <class Description, class Program>
void populate_budget_and_observation(Description& out, const Program& program,
                                     const DeviceContext& device, std::uint32_t rank,
                                     const GraphMemorySummary& graph_memory, bool use_cuda_graph) {
    const auto& c            = program.plan().capacity;
    out.observation.rank     = rank;
    out.observation.hardware = device.properties().name;
    out.observation.memory   = program.observe_resources();

    out.budget = {.runtime_reservation_bytes         = c.runtime_reservation_bytes,
                  .minimum_runtime_reservation_bytes = c.minimum_runtime_reservation_bytes,
                  .context_capacity_bytes            = c.device_bytes,
                  .minimum_context_capacity_bytes    = c.minimum_device_bytes,
                  .context_control_budget_bytes      = c.control_reservation_bytes,
                  .available_after_weights_bytes     = c.available_after_weights_bytes,
                  .planned_slack_bytes               = c.planned_slack_bytes};
    if (use_cuda_graph) {
        auto observed     = program.resource_budget().graphs;
        out.budget.graphs = graph_memory;
        if (observed) {
            out.budget.graphs->preparation_increment_bytes = observed->preparation_increment_bytes;
            out.budget.graphs->preparation_peak_bytes      = observed->preparation_peak_bytes;
        }
    }
}

} // namespace ninfer::models::rank_preparation
