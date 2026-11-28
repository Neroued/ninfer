#pragma once

#include "runtime/engine/startup.inl"
#include "runtime/executor/distributed_executor.h"
#include "runtime/executor/preparation.h"

#include <iostream>
#include <set>

namespace ninfer::runtime::detail {

template <class Setup>
BuiltModel<typename Setup::Types>
build_distributed_model(const artifact::Reader& reader, EngineOptions& options,
                        std::chrono::steady_clock::time_point start) {
    using Types       = typename Setup::Types;
    using Distributed = DistributedExecutor<typename Types::ExecutionTypes, typename Setup::Codec>;
    StartupPhaseScope plan(options.startup_observer, StartupPhase::TargetPlan);
    Setup setup(reader, options);
    plan.complete();
    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto frontend = setup.frontend(options);
    frontend_phase.complete();
    auto group = std::make_unique<distributed::ExecutionGroup>(
        *options.deployment, setup.topology(), options.startup_observer,
        [](auto rank, std::string_view message) {
            std::cerr << "[rank " << rank << "] " << message << '\n';
        });
    std::optional<typename Types::PreparedSession> session;
    const auto initial_narrow = [&] {
        if constexpr (requires { setup.narrow_targets(options); })
            return setup.narrow_targets(options);
        else
            return false;
    }();
    auto initial_requests = [&] {
        if constexpr (requires { setup.requests(options, initial_narrow); })
            return setup.requests(options, initial_narrow);
        else
            return setup.requests(options);
    }();
    // Two-phase zero-restart startup: Phase 1 loads immutable weights & prepares persistent comms
    // EXACTLY ONCE; all Phase-2 probes/reconfigurations run in-place via Release/Reconfigure.
    auto phase1 = prepare_group_phase1(*group, initial_requests, options.memory_headroom_bytes,
                                       std::chrono::minutes(30));
    const auto make_control = [&]() -> ControlPreparation {
        return {[&](auto descriptions) {
                    setup.resolve(descriptions, options);
                    session.emplace(setup.session());
                },
                [&] { session.reset(); }};
    };
    const auto run_phase2 = [&]() {
        return prepare_group_phase2(*group, phase1, options.context_capacity,
                                    std::chrono::minutes(30), make_control());
    };
    auto prepared = [&]() -> GroupPreparation {
        try {
            if constexpr (requires {
                              setup.narrow_targets(options);
                              setup.reconfigure_requests(options, false);
                          }) {
                if (!initial_narrow) return run_phase2();
                const auto requested    = options;
                const auto switch_mode  = [&](bool narrow) {
                    session.reset();
                    options = requested;
                    release_group_phase2(*group, phase1, std::chrono::minutes(30),
                                         setup.reconfigure_requests(options, narrow));
                };
                const auto try_phase2 = [&]() -> std::optional<GroupPreparation> {
                    try {
                        return run_phase2();
                    } catch (const DeviceAllocationError&) {
                    } catch (const distributed::RankDeviceAllocationError&) {
                    } catch (const ContextBudgetError&) {}
                    return {};
                };
                auto narrow = try_phase2();
                if (!narrow) {
                    switch_mode(false);
                    return run_phase2();
                }
                if (requested.context_capacity.mode == ContextCapacityMode::Explicit)
                    return std::move(*narrow);
                if (!narrow->attempt &&
                    preserves_group_context_capacity(
                        narrow->capacities,
                        group_baseline_capacity_upper_bound(narrow->reports,
                                                            setup.memory_budgets())))
                    return std::move(*narrow);

                switch_mode(false);
                auto baseline = run_phase2();
                if (!preserves_group_context_capacity(narrow->capacities, baseline.capacities))
                    return baseline;
                switch_mode(true);
                if (auto rebuilt = try_phase2()) {
                    if (preserves_group_context_capacity(rebuilt->capacities, baseline.capacities))
                        return std::move(*rebuilt);
                }
                switch_mode(false);
                return run_phase2();
            }
            return run_phase2();
        } catch (const std::exception& error) {
            session.reset();
            group->fail(error.what());
            throw;
        }
    }();
    setup.resolve(prepared.layouts, options);
    StartupMemorySummary memory;
    memory.rank_budgets       = setup.memory_budgets();
    memory.context_capacities = prepared.capacities;
    for (std::size_t rank = 0; rank < memory.context_capacities.size(); ++rank) {
        auto& capacity                         = memory.context_capacities[rank];
        const auto& budget                     = memory.rank_budgets.at(rank);
        capacity.available_after_weights_bytes = prepared.reports.at(rank).free_after_weights_bytes;
        capacity.available_after_startup_bytes = budget.available_after_startup_bytes;
    }
    LoadSummary load;
    load.architecture        = models::architecture_name(setup.architecture());
    load.model_name          = setup.definition()->info().name;
    load.prefill_signature   = setup.prefill_signature(options.prefill_chunk);
    load.artifact_bytes_read = setup.definition()->resource_stats().read_bytes;
    load.host_object_count   = setup.definition()->resource_stats().host_object_count;
    std::string hardware;
    for (const auto& report : prepared.reports) {
        load.artifact_bytes_read += report.read_bytes;
        load.host_to_device_bytes += report.upload_bytes;
        load.upload_seconds         = std::max(load.upload_seconds, report.load_seconds);
        load.max_rank_staging_bytes = std::max(load.max_rank_staging_bytes, report.staging_bytes);
        load.device_object_count += report.device_objects;
        load.host_object_count += report.host_objects;
        if (!hardware.empty()) hardware += "+";
        hardware += report.hardware_class;
    }
    load.cuda_sync_mode = prepared.reports.front().cuda_sync_mode;
    auto cost           = resolve_context_machine_cost({hardware, load.prefill_signature},
                                                       options.context_cost.preset_path);
    load.context_cost   = std::move(cost.summary);
    std::set<std::string> formats;
    for (const auto& weight : setup.definition()->weight_data())
        for (const auto& part : weight.view.parts)
            formats.emplace(artifact::format_name(part.parent->geometry.format));
    load.weight_formats.assign(formats.begin(), formats.end());
    load.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    if constexpr (requires {
                      setup.replica_session(std::uint32_t{0});
                      setup.replica_codec(std::uint32_t{0});
                  }) {
        if (setup.topology().replicas.size() > 1) {
            using ReplicaDistributed =
                DistributedExecutor<typename Types::ExecutionTypes, typename Setup::Codec,
                                    distributed::ReplicaGroup>;
            auto primary_codec = setup.replica_codec(0);
            group->reserve_control_capacity(protocol::control_transport_limits(
                primary_codec.control_budget(), setup.capacity(), setup.topology().ranks.size(),
                true));
            activate_execution_group(
                *group, prepared,
                std::chrono::milliseconds(options.deployment->connect_timeout_ms));
            const auto all_obs = setup.observations();
            std::vector<ReplicaInstanceSpec<Types>> specs;
            specs.reserve(setup.topology().replicas.size());
            for (const auto& rep : setup.topology().replicas) {
                auto rep_group = group->extract_replica(rep.replica_id);
                auto rep_codec = setup.replica_codec(rep.replica_id);
                auto rep_exec  = std::make_unique<ReplicaDistributed>(
                    std::move(rep_group), setup.capacity(), std::move(rep_codec),
                    options.max_concurrency, all_obs);
                const auto& domain = setup.topology().domain_of_replica(rep.replica_id);
                specs.push_back(ReplicaInstanceSpec<Types>{
                    .replica_id        = rep.replica_id,
                    .domain_id         = domain.domain_id,
                    .failure_domain_id = rep.failure_domain_id,
                    .coupled_ep        = domain.coupled_ep,
                    .pp_size           = rep.pp_size,
                    .executor          = std::move(rep_exec),
                    .prepared_session  = setup.replica_session(rep.replica_id)});
            }
            auto instance = std::make_unique<InferenceInstance<Types>>(
                setup.definition(), std::move(frontend), std::move(specs), std::move(memory));
            return {std::move(instance), std::move(load), std::move(cost.model)};
        }
    }

    auto codec = setup.codec();
    group->reserve_control_capacity(protocol::control_transport_limits(
        codec.control_budget(), setup.capacity(), setup.topology().ranks.size(), true));
    activate_execution_group(*group, prepared,
                             std::chrono::milliseconds(options.deployment->connect_timeout_ms));
    auto executor =
        std::make_unique<Distributed>(std::move(group), setup.capacity(), std::move(codec),
                                      options.max_concurrency, setup.observations());
    executor->bind_to_current_thread();
    auto instance = std::make_unique<InferenceInstance<Types>>(
        setup.definition(), std::move(frontend), std::move(executor), std::move(*session),
        std::move(memory));
    return {std::move(instance), std::move(load), std::move(cost.model)};
}

} // namespace ninfer::runtime::detail
