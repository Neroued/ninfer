#pragma once

namespace ninfer::models::session {

template <class Traits>
std::vector<PauseOption> SessionCore<Traits>::pause_options(SequenceHandle h) const {
    const auto& s = sequence(h);
    if (operation || execution_pending(h) ||
        (s.phase != Phase::Prefill && s.phase != Phase::Replay && s.phase != Phase::Active))
        return {};

    const auto& states = directory.states();
    const auto image   = s.continuation.image;
    const bool abort_writer =
        s.write_destination.valid() && states.can_abort_write(image, s.write_destination);
    ContextReleaseSet preparation_release;
    if (abort_writer) preparation_release.merge(directory.state_release(s.write_destination));
    if (s.capture && states.can_release(s.capture->destination))
        preparation_release.merge(directory.state_release(s.capture->destination));

    const auto build_resources = [&](runtime::PauseAction action) {
        ContextDemand demand;
        RelocationTargets relocation;
        if (action.kind == runtime::PauseKind::ReleaseAndReplay)
            return std::pair{std::move(demand), relocation};
        for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
            demand.add_growth(directory.pool(pool).histories(), s.histories[pool].handle(), 0);
        if constexpr (Traits::kSupportsPlacementConversion) {
            if (action.kind == runtime::PauseKind::Relocate) {
                relocation.state = demand.add_state({.count = 1, .variant = action.placement.value});
                const std::array target_placement{action.placement.value};
                for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
                    const auto f = Traits::pool_frontier(s.continuation.metadata, pool);
                    relocation.histories[pool] = demand.add_history(
                        pool, directory.pool(pool).histories().binding_demand(nullptr, 0, f, {},
                                                                              target_placement));
                }
            }
        }
        return std::pair{std::move(demand), relocation};
    };

    std::vector<PauseOption> result;
    if (s.request->can_checkpoint(s.continuation.metadata.main_frontier)) {
        result.push_back(
            {.action   = {runtime::PauseKind::KeepDevice, {}},
             .demand   = build_resources({runtime::PauseKind::KeepDevice, {}}).first,
             .released = preparation_release});
        if constexpr (Traits::kSupportsHostDemotion) {
            append_host_pause_option(s, preparation_release, abort_writer, result);
        }
    }

    ContextReleaseSet released = std::move(preparation_release);
    if (states.can_release(image) ||
        (abort_writer && !states.checkpoint_references(image) && states.source_pins(image) == 1))
        released.merge(directory.state_release(image));
    for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
        const auto& histories = directory.pool(pool).histories();
        const auto history    = s.histories[pool].handle();
        for (const auto page : histories.released_pages(history))
            released.merge(directory.page_release(page));
        const auto retired = histories.released_histories(history);
        released.histories.insert(released.histories.end(), retired.begin(), retired.end());
    }
    released.normalize();

    if constexpr (Traits::kSupportsPlacementConversion) {
        if (s.request->can_checkpoint(s.continuation.metadata.main_frontier)) {
            for (const auto target : placements_) {
                if (target == Traits::placement_of(s.continuation.metadata)) continue;
                auto [demand, _] = build_resources({runtime::PauseKind::Relocate, target});
                result.push_back({.action   = {runtime::PauseKind::Relocate, target},
                                  .demand   = std::move(demand),
                                  .released = released});
            }
        }
    }
    result.push_back(
        {.action = {runtime::PauseKind::ReleaseAndReplay, {}}, .released = std::move(released)});
    return result;
}

template <class Traits>
bool SessionCore<Traits>::pause_contributes(SequenceHandle h, const PauseOption& option,
                                            const ContextAssessment& assessment) const {
    const auto& s = sequence(h);
    if (assessment.metadata_contribution(option.released) ||
        directory.useful_release_bytes(option.released, assessment))
        return true;
    if constexpr (Traits::kSupportsHostDemotion) {
        if (s.capture && s.capture->host &&
            s.capture->host->contributes_to(assessment.placement, assessment.metadata_shortage))
            return true;
    }
    for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
        if (directory.pool(pool).histories().growth_contributes(
                s.histories[pool].handle(), assessment.placement, assessment.metadata_shortage))
            return true;
    return false;
}

template <class Traits>
bool SessionCore<Traits>::prepare_pause(SequenceHandle h, runtime::PauseAction action,
                                        std::span<const CheckpointHandle> victims) {
    if (operation || execution_pending(h)) return false;
    if (pause_reservation) throw std::logic_error("pause preparation is already owned");
    const auto options  = pause_options(h);
    const auto selected = std::find_if(options.begin(), options.end(),
                                       [&](const auto& option) { return option.action == action; });
    if (selected == options.end()) return false;
    for (auto victim : victims)
        if (!checkpoints.erasable(victim)) return false;
    const auto released = footprint(victims, true);
    auto& s             = sequence(h);
    s.capture.reset();
    s.capture_pending = false;

    ContextDemand demand;
    RelocationTargets relocation;
    context::HostDemandIds host_targets;
    if (action.kind != runtime::PauseKind::ReleaseAndReplay) {
        for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
            demand.add_growth(directory.pool(pool).histories(), s.histories[pool].handle(), 0);
        if constexpr (Traits::kSupportsPlacementConversion) {
            if (action.kind == runtime::PauseKind::Relocate) {
                relocation.state = demand.add_state({.count = 1, .variant = action.placement.value});
                const std::array target_placement{action.placement.value};
                for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
                    const auto f = Traits::pool_frontier(s.continuation.metadata, pool);
                    relocation.histories[pool] = demand.add_history(
                        pool, directory.pool(pool).histories().binding_demand(nullptr, 0, f, {},
                                                                              target_placement));
                }
            }
        }
        if constexpr (Traits::kSupportsHostDemotion) {
            if (action.kind == runtime::PauseKind::HostSnapshot) {
                if (!selected->host_write) return false;
                host_targets = demand.add_host(*selected->host_write);
            }
        }
    }

    const auto assessment = directory.assess(demand, released);
    if (!assessment.feasible()) return false;
    if (assessment.requires_maintenance() && (any_compute_active() || executor->has_pending_work()))
        return false;
    auto execution = executor->try_reserve(runtime::FrameKind::Context);
    if (!execution) return false;
    PreparedCheckpoint checkpoint;
    if (action.kind != runtime::PauseKind::ReleaseAndReplay) {
        checkpoint = prepare_checkpoint(sequence(h));
        if (!checkpoint.record.valid()) return false;
    }
    pause_reservation.emplace(PauseReservation{.sequence     = h,
                                               .action       = action,
                                               .demand       = std::move(demand),
                                               .relocation   = relocation,
                                               .host_targets = std::move(host_targets),
                                               .execution    = std::move(*execution),
                                               .checkpoint   = std::move(checkpoint)});
    return true;
}

template <class Traits>
bool SessionCore<Traits>::start_pause(SequenceHandle h, runtime::PauseAction action) {
    if (operation || execution_pending(h)) return false;
    if (!pause_reservation && !prepare_pause(h, action)) return false;
    if (pause_reservation->sequence != h || pause_reservation->action != action)
        throw std::logic_error("pause does not match its preparation");
    auto targets = directory.reserve(pause_reservation->demand);
    if (!targets) throw std::logic_error("prepared pause placement changed before reservation");
    auto execution        = std::move(pause_reservation->execution);
    auto checkpoint       = std::move(pause_reservation->checkpoint);
    const auto relocation = pause_reservation->relocation;
    auto host_targets     = std::move(pause_reservation->host_targets);
    pause_reservation.reset();
    auto& s       = sequence(h);
    auto paused   = std::make_unique<Suspended>();
    paused->owner = this;
    paused->core  = this;
    paused->frontier =
        s.phase == Phase::Replay ? s.replay_target : s.continuation.metadata.main_frontier;
    operation = std::make_unique<ContextOperation>(
        directory,
        PauseOperation{s.lane, std::move(paused), action, std::move(checkpoint), relocation,
                       std::move(host_targets)},
        std::move(execution));
    try {
        if (!targets.reservation->ready()) {
            operation->migration.discard();
            auto maintenance =
                directory.prepare_maintenance(std::move(*targets.reservation), targets.assessment);
            auto previous = std::move(operation);
            operation     = std::make_unique<ContextOperation>(std::move(maintenance),
                                                               std::move(previous->action),
                                                               std::move(previous->reservation));
            operation->preparing_resources = true;
        } else {
            prepare_pause_resources(*targets.reservation);
        }
        submit_context();
        return true;
    } catch (...) {
        cancel_operation();
        throw;
    }
}

template <class Traits>
bool SessionCore<Traits>::revoke_snapshot(ResumeState& state) noexcept {
    auto* suspended = suspended_of(&state);
    if (!suspended || suspended->owner != this || !suspended->snapshot) return false;
    if (!checkpoints.erase(*suspended->snapshot)) return false;
    suspended->snapshot.reset();
    return true;
}

template <class Traits>
void SessionCore<Traits>::prepare_pause_resources(context::ContextReservation& targets) {
    auto& pause = std::get<PauseOperation>(operation->action);
    auto& s     = *sequences[pause.lane];
    vision_window.revoke(member(s));
    s.capture.reset();
    s.capture_pending = false;
    s.recovery_peak   = 0;
    settle(s);
    if (s.phase == Phase::Replay) s.phase = s.resume_phase;
    if (pause.action.kind == runtime::PauseKind::ReleaseAndReplay) {
        clear(s);
    } else {
        pause.paused->snapshot =
            detach(s, runtime::CheckpointRole::Continuation, std::move(pause.checkpoint));
        if (!pause.paused->snapshot)
            throw std::logic_error("prepared pause lost its checkpoint reservation");
        checkpoints.at(*pause.paused->snapshot)
            .snapshot.set_use(context::ContextUse::Request,
                              pause.action.kind == runtime::PauseKind::HostSnapshot
                                  ? context::ContextMemory::Host
                                  : context::ContextMemory::Device);
    }
    s.prefix = {};
    resident_sequences.erase(s.id);
    pause.paused->sequence = std::move(sequences[pause.lane]);
    pause.paused->query =
        context::PrefixQuery(prefixes, s.request->domain, s.request->identity_view(s.ledger.view()));
    if constexpr (Traits::kSupportsPlacementConversion) {
        if (pause.action.kind == runtime::PauseKind::Relocate) {
            const auto& snapshot = checkpoints.at(*pause.paused->snapshot).snapshot;
            const auto from      = Traits::placement_of(snapshot.continuation().metadata).value;
            const auto to        = pause.action.placement.value;
            auto& migration      = operation->migration;
            migration.convert_state(snapshot.continuation().image, to,
                                    targets.take(pause.relocation.state),
                                    Traits::state_conversion(plan, from, to));
            const std::array target_placement{to};
            for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
                const auto& prefix = snapshot.prefix(pool);
                migration.add_binding(
                    pool,
                    directory.pool(pool).histories().prepare_conversion(
                        prefix, prefix.frontier(), prefix.frontier(), pause.lane,
                        targets.take(pause.relocation.histories[pool]), target_placement,
                        Traits::history_conversion(plan, pool, from, to,
                                                   prefix.frontier() % kPagedKVPageSize)));
            }
        }
    }
    if constexpr (Traits::kSupportsHostDemotion) {
        if (pause.paused->snapshot && pause.action.kind == runtime::PauseKind::HostSnapshot) {
            const auto d = demotion({&*pause.paused->snapshot, 1});
            if (d && !prepare_demotion(operation->migration, *d, targets, pause.host_targets))
                throw std::logic_error("prepared pause lost its reserved Host targets");
        }
    }
}

} // namespace ninfer::models::session
