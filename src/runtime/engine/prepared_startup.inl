#pragma once
#include "runtime/engine/startup.inl"

namespace ninfer::runtime::detail {

// Native preparation owns weights, calibration and execution resources through activation.
// The same preparation contract serves local and distributed rank ownership.
template <class Setup>
BuiltModel<typename Setup::Types>
build_prepared_local_model(const artifact::Reader& reader, EngineOptions& options,
                           std::chrono::steady_clock::time_point start) {
    using Types              = typename Setup::Types;
    auto rank_reader         = open_local_rank_reader(options);
    const auto& local_reader = rank_reader ? *rank_reader : reader;
    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    Setup setup(reader, local_reader, options, Device::cuda(options.device));
    auto device            = initialize_local_device(options);
    auto preparation       = setup.preparation(local_reader, options, *device);
    const auto requirement = preparation->memory();
    const auto initial     = device_memory_snapshot(device->device());
    StartupMemoryBudget budget(initial, device_budget(initial.available_bytes()),
                               options.memory_headroom_bytes, requirement.host_reservation_bytes);
    const auto available = budget.planning_available(initial);
    if (requirement.weight_bytes > available ||
        (initial.shared_physical_memory &&
         requirement.host_weight_bytes > available - requirement.weight_bytes) ||
        requirement.host_weight_bytes > budget.available_host(initial))
        throw DeviceAllocationError("model weights exceed local resource budget",
                                    requirement.weight_bytes);
    binding.complete();
    auto frontend = initialize_local_frontend(setup, options);
    preparation->materialize();
    device->synchronize();
    const auto after_weights = device_memory_snapshot(device->device());
    const auto calibrate = [&] {
        StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaGraphCalibration);
        preparation->prepare_probe();
        preparation->calibrate();
        preparation->prepare_rebuild_probe();
        preparation->calibrate_rebuild();
        phase.complete();
    };
    bool narrow = setup.narrow_targets(options);
    std::optional<GraphMemorySummary> baseline_graphs;
    const auto select_baseline = [&] {
        narrow = false;
        preparation->release_resources();
        preparation->select_narrow_targets(false, baseline_graphs.value_or(GraphMemorySummary{}));
        device->synchronize();
        if (!baseline_graphs) calibrate();
    };
    if (preparation->report(budget.planning_available(after_weights)).preparation_required) {
        if (narrow) {
            preparation->select_narrow_targets(true);
            try {
                calibrate();
            } catch (const DeviceAllocationError&) { select_baseline(); }
        } else {
            calibrate();
        }
    }
    std::optional<typename Types::PreparedSession> session;
    ContextCapacityResolution capacity;
    std::size_t maximum_runtime = SIZE_MAX;
    const auto resolve = [&](const DeviceMemorySnapshot& snapshot, bool no_graphs = false) {
        const auto room = budget.planning_available(snapshot);
        const auto report = preparation->report(room);
        const auto offered = std::min(no_graphs ? room : report.capacity.available_bytes,
                                      maximum_runtime);
        return resolve_context_capacity(options.context_capacity, report.capacity.plan, offered,
                                        budget.available_host(snapshot), snapshot.shared_physical_memory);
    };
    const auto gated_capacity = [&](const DeviceMemorySnapshot& before) {
        auto value = resolve(before);
        if (!narrow || options.context_capacity.mode == ContextCapacityMode::Explicit ||
            preserves_context_capacity(value, resolve(before, true)))
            return value;

        const auto narrow_graphs = preparation->graph_memory();
        narrow = false;
        preparation->select_narrow_targets(false, baseline_graphs.value_or(GraphMemorySummary{}));
        if (!baseline_graphs) {
            calibrate();
            baseline_graphs = preparation->graph_memory();
        }
        const auto snapshot = device_memory_snapshot(device->device());
        const auto baseline = resolve(snapshot);
        preparation->select_narrow_targets(true, narrow_graphs);
        narrow = true;
        try {
            value = resolve(snapshot);
            if (preserves_context_capacity(value, baseline)) return value;
        } catch (const ContextBudgetError&) {}
        select_baseline();
        return baseline;
    };
    const auto prepare_description = [&] {
        StartupPhaseScope phase(options.startup_observer, StartupPhase::ProgramInitialize);
        for (unsigned attempt = 0; attempt < 2; ++attempt) {
            capacity = gated_capacity(device_memory_snapshot(device->device()));
            const auto before = device_memory_snapshot(device->device());
            std::optional<DeviceMemorySnapshot> ready;
            std::exception_ptr allocation_error;
            try {
                preparation->prepare({capacity.device_bytes}, budget.allocation_available(before),
                                                budget.available_host(before));
                preparation->prepare_execution();
                auto described = preparation->describe();
                session.emplace(
                    setup.session(described, options.context_cache.checkpoint_interval));
                device->synchronize();
                ready = device_memory_snapshot(device->device());
                if (budget.fits(*ready)) {
                    described.budget.limit_bytes            = budget.limit();
                    described.budget.headroom_bytes         = budget.headroom();
                    described.budget.host_reservation_bytes = budget.host_reservation();
                    described.budget.available_after_weights_bytes =
                        after_weights.available_bytes();
                    described.budget.available_after_startup_bytes = ready->available_bytes();
                    described.budget.retained_bytes =
                        budget.retained(before, requirement.weight_bytes);
                    described.budget.planned_slack_bytes   = capacity.planned_slack_bytes;
                    capacity.available_after_weights_bytes = after_weights.available_bytes();
                    capacity.available_after_startup_bytes = ready->available_bytes();
                    phase.complete();
                    return described;
                }
            } catch (const DeviceAllocationError&) { allocation_error = std::current_exception(); }
            std::string failure;
            if (ready) {
                const auto cost =
                    capacity.runtime_reservation_bytes +
                    (before.shared_physical_memory ? capacity.control_reservation_bytes : 0);
                maximum_runtime = budget.corrected_runtime_limit(*ready, cost);
                failure         = "prepared runtime exceeds startup budget by " +
                          std::to_string(budget.shortfall(*ready)) + " bytes";
            }
            session.reset();
            preparation->release_resources();
            device->synchronize();
            if (allocation_error) std::rethrow_exception(allocation_error);
            if (attempt == 1 || options.context_capacity.mode == ContextCapacityMode::Explicit)
                throw ContextBudgetError(failure);
        }
        throw DeviceAllocationError("prepared runtime exceeds local resource budget");
    };
    auto description = [&] {
        try {
            return prepare_description();
        } catch (const DeviceAllocationError&) {
            if (!narrow) throw;
        } catch (const ContextBudgetError&) {
            if (!narrow) throw;
        }
        select_baseline();
        maximum_runtime = SIZE_MAX;
        return prepare_description();
    }();
    options.prefill_chunk                     = description.shape.prefill_chunk;
    options.context_cache.host_capacity_bytes = 0;
    auto instance                             = std::move(*preparation).finish();
    const auto& weights                       = instance->model->storage_stats();
    const auto& definition                    = setup.definition()->resource_stats();
    LoadSummary load;
    load.artifact_bytes_read    = weights.read_bytes + definition.read_bytes;
    load.host_to_device_bytes   = weights.h2d_bytes;
    load.upload_seconds         = weights.upload_seconds;
    load.max_rank_staging_bytes = weights.peak_staging_bytes;
    StartupMemorySummary memory;
    memory.context_capacities     = {capacity};
    memory.device_budget_bytes    = budget.limit();
    memory.startup_retained_bytes = description.budget.retained_bytes;
    memory.rank_budgets           = {description.budget};
    auto worker = std::make_unique<RankWorker<Types>>(std::move(device), std::move(instance));
    return finalize_local_model(setup, std::move(worker), std::move(frontend), std::move(*session),
                                std::move(memory), std::move(load),
                                setup.prefill_signature(options.prefill_chunk), options, start);
}

} // namespace ninfer::runtime::detail
