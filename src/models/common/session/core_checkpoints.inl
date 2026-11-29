#pragma once

namespace ninfer::models::session {

template <class Traits>
typename SessionCore<Traits>::PreparedCheckpoint
SessionCore<Traits>::prepare_checkpoint(Sequence& s) {
    const auto frontier = s.continuation.metadata.main_frontier;
    if (!s.request->can_checkpoint(frontier)) return {};
    auto record = checkpoints.reserve_owned();
    if (!record.valid()) return {};
    ContextDemand demand;
    for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
        demand.add_growth(directory.pool(pool).histories(), s.histories[pool].handle(), 0);
    if (!directory.reserve(demand)) return {};
    auto identity = s.prefix.try_checkpoint(s.request->identity_view(s.ledger.view()), frontier);
    if (!identity) return {};
    return {std::move(record), std::move(identity)};
}

template <class Traits>
std::optional<CheckpointHandle> SessionCore<Traits>::detach(Sequence& s,
                                                            runtime::CheckpointRole role,
                                                            PreparedCheckpoint prepared) {
    if (!prepared.record.valid()) prepared = prepare_checkpoint(s);
    if (!prepared.record.valid()) return {};
    std::vector<context::HistoryPrefix> h_prefixes;
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool)
        h_prefixes.push_back(directory.pool(pool).histories().retain_prefix(
            s.histories[pool].handle(), Traits::pool_frontier(s.continuation.metadata, pool)));
    auto& states     = directory.states();
    const auto image = s.continuation.image;
    if (states.role(image) == context::StateRole::ActiveMutable) states.freeze(image);
    const auto record = prepared.record.publish(
        {Snapshot(states, s.continuation, std::move(h_prefixes), std::move(prepared.identity)),
         role});
    if (s.write_destination.valid()) {
        states.abort_write(image, s.write_destination);
        if (!states.release(s.write_destination))
            throw std::logic_error("unused state writer remains pinned");
        s.write_destination = {};
    }
    s.continuation.image = {};
    for (auto& history : s.histories) history.reset();
    return record;
}

template <class Traits>
std::optional<CapturePreparation>
SessionCore<Traits>::prepare_capture(SequenceHandle h, std::span<const CheckpointHandle> victims,
                                     runtime::CaptureStorage storage) {
    if constexpr (!Traits::kSupportsHostDemotion) {
        if (storage == runtime::CaptureStorage::Host)
            throw std::invalid_argument(std::string(Traits::kModelName) +
                                        " capture has no Host destination");
    }
    auto& s = sequence(h);
    if (directory.maintenance_pending()) return {};
    if ((!s.permit && !s.capture_pending) || !s.request->summary.publish_continuation) return {};
    if (s.recovery_peak) {
        s.capture.reset();
        while (s.next_capture < s.captures.size() &&
               s.captures[s.next_capture].frontier <= s.permitted_frontier)
            ++s.next_capture;
        return {};
    }
    if (s.capture)
        return CapturePreparation{.frontier = s.captures[s.next_capture].frontier,
                                  .reserved = true,
                                  .origin   = s.captures[s.next_capture].origin,
                                  .evidence = s.captures[s.next_capture].evidence};
    while (!s.capture_pending && s.next_capture < s.captures.size() &&
           s.captures[s.next_capture].frontier <= s.continuation.metadata.main_frontier)
        ++s.next_capture;
    const auto begin   = s.continuation.metadata.main_frontier;
    const auto& advice = s.request->context_cache();
    if (!s.capture_pending && s.phase == Phase::Prefill && advice.automatic_checkpoints &&
        s.permitted_frontier > s.last_intermediate_attempt) {
        const auto next = s.next_capture < s.captures.size()
                              ? std::optional{s.captures[s.next_capture].frontier}
                              : std::nullopt;
        const auto point =
            runtime::intermediate_capture(begin, s.permitted_frontier, s.last_saved, next,
                                          advice.semantic_boundaries, plan.checkpoint_interval);
        if (point && s.request->can_checkpoint(*point)) {
            s.captures.insert(s.captures.begin() + s.next_capture,
                              {*point,
                               {runtime::CheckpointRole::SharedPrefix},
                               runtime::CheckpointOrigin::Intermediate});
            s.last_intermediate_attempt = s.permitted_frontier;
        }
    }
    if (s.next_capture == s.captures.size()) return {};
    const auto& point = s.captures[s.next_capture];
    if (point.frontier > (s.capture_pending ? begin : s.permitted_frontier)) return {};
    auto ticket         = std::make_unique<CaptureReservation>();
    ticket->states      = &directory.states();
    ticket->checkpoints = &checkpoints;
    ticket->identity =
        s.prefix.try_checkpoint(s.request->identity_view(s.ledger.view()), point.frontier);
    if (!ticket->identity) return {};
    ticket->records.reserve(point.roles.size());
    for (const auto role : point.roles) {
        const auto record = checkpoints.reserve();
        if (!record) return {};
        ticket->records.emplace_back(*record, role);
    }
    if constexpr (Traits::kSupportsHostDemotion) {
        std::vector<CheckpointHandle> retired;
        std::optional<context::StateId> destination;
        if (victims.empty() && storage == runtime::CaptureStorage::Automatic) {
            destination = context::reserve_capture_destination(directory, ticket->host);
        } else {
            for (const auto victim : victims)
                if (!checkpoints.erasable(victim)) return {};
            const auto released = footprint(victims, true);
            ContextDemand demand;
            const bool host   = storage == runtime::CaptureStorage::Host;
            const auto target = demand.add_state(
                {.count         = 1,
                 .logical_count = 1,
                 .memory        = host ? context::ContextMemory::Host
                                       : context::ContextMemory::Device});
            const auto assessment = directory.assess(demand, released);
            if (!assessment.ready())
                return CapturePreparation{.frontier   = point.frontier,
                                          .assessment = directory.assess(demand),
                                          .host       = {.state_images = static_cast<std::uint32_t>(host)},
                                          .origin     = point.origin,
                                          .evidence   = point.evidence};
            for (const auto victim : victims) {
                if (!checkpoints.erase(victim))
                    throw std::logic_error("capture victim changed after its complete assessment");
                retired.push_back(victim);
            }
            auto reserved = directory.reserve(assessment.demand);
            if (!reserved || !reserved.reservation->ready())
                throw std::logic_error("capture placement changed after its complete assessment");
            auto records = reserved.reservation->take(target);
            if (host) {
                destination = directory.states().reserve_logical_destination(records);
                ticket->host.emplace(std::move(records));
            } else {
                destination = directory.states().reserve_destination(std::move(records));
            }
            if (!destination) throw std::logic_error("capture lost its reserved State descriptor");
        }
        if (!destination) {
            ContextDemand demand;
            demand.add_state({.count = 1});
            return CapturePreparation{.frontier   = point.frontier,
                                      .assessment = directory.assess(demand),
                                      .host       = {.state_images = 1},
                                      .origin     = point.origin,
                                      .evidence   = point.evidence};
        }
        ticket->destination = *destination;
        s.capture           = std::move(ticket);
        return CapturePreparation{.frontier       = point.frontier,
                                  .reserved       = true,
                                  .origin         = point.origin,
                                  .evidence       = point.evidence,
                                  .retired_points = std::move(retired)};
    } else {
        ContextDemand demand;
        const auto variant = Traits::state_variant(s.continuation.metadata);
        const auto target  = demand.add_state({.count = 1, .variant = variant});
        if (!victims.empty()) {
            for (const auto victim : victims)
                if (!checkpoints.erasable(victim)) return {};
            const auto assessment = directory.assess(demand, footprint(victims, true));
            if (!assessment.ready())
                return CapturePreparation{.frontier   = point.frontier,
                                          .assessment = directory.assess(demand),
                                          .origin     = point.origin,
                                          .evidence   = point.evidence};
            for (const auto victim : victims)
                if (!checkpoints.erase(victim))
                    throw std::logic_error("capture victim changed after its complete assessment");
        }
        auto reserved = directory.reserve(demand);
        if (!victims.empty() && (!reserved || !reserved.reservation->ready()))
            throw std::logic_error("capture placement changed after its complete assessment");
        if (!reserved || !reserved.reservation->ready()) {
            // The unused reservation may own an unsubmitted maintenance plan. Return
            // its original assessment after releasing that plan, not its temporary wait.
            reserved.reservation.reset();
            return CapturePreparation{.frontier   = point.frontier,
                                      .assessment = std::move(reserved.assessment),
                                      .origin     = point.origin,
                                      .evidence   = point.evidence};
        }
        ticket->destination = directory.states()
                                  .reserve_destination(reserved.reservation->take(target), variant)
                                  .value();
        s.capture = std::move(ticket);
        return CapturePreparation{.frontier       = point.frontier,
                                  .reserved       = true,
                                  .origin         = point.origin,
                                  .evidence       = point.evidence,
                                  .retired_points = {victims.begin(), victims.end()}};
    }
}

template <class Traits>
std::vector<std::uint32_t> SessionCore<Traits>::capture_frontiers(SequenceHandle h,
                                                                  std::uint32_t begin,
                                                                  std::uint32_t end) const {
    std::vector<std::uint32_t> result;
    const auto& points = sequence(h).captures;
    for (auto it = std::upper_bound(points.begin(), points.end(), begin,
                                    [](auto f, const auto& point) { return f < point.frontier; });
         it != points.end() && it->frontier <= end; ++it)
        result.push_back(it->frontier);
    return result;
}

template <class Traits>
bool SessionCore<Traits>::capture_is_shared(SequenceHandle h) const {
    const auto& s = sequence(h);
    if (s.next_capture >= s.captures.size()) return false;
    const auto& roles = s.captures[s.next_capture].roles;
    return roles.size() == 1 && roles.front() == runtime::CheckpointRole::SharedPrefix;
}

template <class Traits>
bool SessionCore<Traits>::capture_is_input(SequenceHandle h) const {
    const auto& s = sequence(h);
    if (s.next_capture >= s.captures.size()) return false;
    const auto& point = s.captures[s.next_capture];
    return (s.capture_pending || (s.permit && point.frontier <= s.permitted_frontier)) &&
           std::find(point.roles.begin(), point.roles.end(),
                     runtime::CheckpointRole::InputReplay) != point.roles.end();
}

template <class Traits>
bool SessionCore<Traits>::retry_capture(SequenceHandle h) {
    auto& s          = sequence(h);
    const auto retry = std::exchange(s.retry_frontier, {});
    if (!retry || s.capture || s.recovery_peak || !s.next_capture ||
        *retry != s.continuation.metadata.main_frontier ||
        s.captures[s.next_capture - 1].frontier != *retry)
        return false;
    --s.next_capture;
    s.capture_pending = true;
    return true;
}

template <class Traits>
std::vector<CheckpointHandle> SessionCore<Traits>::share_capture(SequenceHandle h,
                                                                 CheckpointHandle source) {
    auto& s = sequence(h);
    if (s.next_capture == s.captures.size() || !checkpoints.valid(source)) return {};
    const auto& point = s.captures[s.next_capture];
    const auto& prior = checkpoints.at(source);
    if (prior.frontier() != point.frontier ||
        Traits::placement_of(prior.snapshot.continuation().metadata) !=
            Traits::placement_of(s.continuation.metadata) ||
        prefixes.domain(prior.snapshot.input_prefix().id()) != s.request->domain ||
        !s.request->query.matches(prior.snapshot.input_prefix().id()))
        return {};
    if constexpr (Traits::kSupportsHostDemotion) {
        if (s.capture && directory.states().device_resident(s.capture->destination) &&
            !prior.snapshot.restore_requirements(directory).empty())
            return {};
    }
    std::unique_ptr<CaptureReservation> prepared;
    auto* ticket = s.capture.get();
    if (!ticket) {
        prepared              = std::make_unique<CaptureReservation>();
        prepared->states      = &directory.states();
        prepared->checkpoints = &checkpoints;
        ticket                = prepared.get();
        ticket->records.reserve(point.roles.size());
        for (const auto role : point.roles) {
            const auto record = checkpoints.reserve();
            if (!record) return {};
            ticket->records.emplace_back(*record, role);
        }
    }
    std::vector<Checkpoint> copies;
    std::vector<CheckpointHandle> result;
    copies.reserve(ticket->records.size());
    result.reserve(ticket->records.size());
    for (const auto& [record, role] : ticket->records) {
        copies.push_back({prior.snapshot, role, point.origin, point.evidence});
        result.push_back(record);
    }
    for (std::size_t i = 0; i < result.size(); ++i)
        checkpoints.publish(result[i], std::move(copies[i]));
    ticket->records.clear();
    skip_capture(h, runtime::CaptureSkip::Retained);
    return result;
}

template <class Traits>
void SessionCore<Traits>::skip_capture(SequenceHandle h, runtime::CaptureSkip reason) {
    auto& s = sequence(h);
    if (!s.capture_pending && reason == runtime::CaptureSkip::Unavailable &&
        s.next_capture < s.captures.size())
        s.retry_frontier = s.captures[s.next_capture].frontier;
    s.capture.reset();
    s.capture_pending = false;
    if (reason == runtime::CaptureSkip::Retained && s.next_capture < s.captures.size())
        s.last_saved = s.captures[s.next_capture].frontier;
    if (s.next_capture < s.captures.size()) ++s.next_capture;
}

template <class Traits>
bool SessionCore<Traits>::reclaim_capture_reservation(const ContextAssessment& assessment) {
    if (assessment.ready()) return false;
    for (auto& s : sequences) {
        if (!s || !s->capture || s->capture_pending) continue;
        s->capture.reset();
        return true;
    }
    return false;
}

template <class Traits>
runtime::ContextStart SessionCore<Traits>::start_capture(SequenceHandle h) {
    auto& s = sequence(h);
    if (!s.capture_pending) return runtime::ContextStart::Stale;
    if (!s.capture) {
        skip_capture(h);
        return runtime::ContextStart::Stale;
    }
    if (directory.maintenance_pending() || operation || execution_pending(h))
        return runtime::ContextStart::Deferred;
    if (s.write_destination.valid())
        throw std::logic_error("capture boundary has an unsettled state writer");
    auto execution = executor->try_reserve(runtime::FrameKind::Context);
    if (!execution) return runtime::ContextStart::Deferred;
    operation = std::make_unique<ContextOperation>(
        directory, CaptureOperation{s.lane, std::move(s.capture)}, std::move(*execution));
    auto& migration   = operation->migration;
    auto& tx          = std::get<CaptureOperation>(operation->action);
    auto& reservation = *tx.reservation;
    try {
        migration.own_state(reservation.destination);
        reservation.destination = {};
        std::vector<context::HistoryPrefix> h_prefixes;
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool)
            h_prefixes.push_back(directory.pool(pool).histories().retain_prefix(
                s.histories[pool].handle(), Traits::pool_frontier(s.continuation.metadata, pool)));
        if constexpr (Traits::kSupportsHostDemotion) {
            context::prepare_capture_state(migration, directory.states(), s.continuation.image,
                                           reservation.host);
            tx.snapshot.emplace(directory.states(), s.continuation, std::move(h_prefixes),
                                std::move(reservation.identity));
        } else {
            directory.states().freeze(s.continuation.image);
            tx.snapshot.emplace(directory.states(), s.continuation, std::move(h_prefixes),
                                std::move(reservation.identity));
            if constexpr (Traits::kSupportsPlacementConversion) {
                Traits::add_fork_state_groups(plan, migration, s.continuation.image);
            }
        }
        submit_context();
    } catch (...) {
        cancel_operation();
        throw;
    }
    return runtime::ContextStart::Started;
}

template <class Traits>
std::size_t SessionCore<Traits>::checkpoint_extent() const noexcept {
    return checkpoints.size();
}

template <class Traits>
std::uint64_t SessionCore<Traits>::checkpoint_catalog_revision() const noexcept {
    return checkpoints.revision();
}

template <class Traits>
std::vector<runtime::ContextTransferRequirement>
SessionCore<Traits>::checkpoint_restore_requirements(CheckpointHandle h) const {
    return checkpoints.at(h).snapshot.restore_requirements(directory);
}

template <class Traits>
bool SessionCore<Traits>::valid_checkpoint(CheckpointHandle h) const noexcept {
    return checkpoints.valid(h);
}

template <class Traits>
bool SessionCore<Traits>::release_checkpoint(CheckpointHandle h) noexcept {
    return checkpoints.erase(h);
}

template <class Traits>
CheckpointMetadata SessionCore<Traits>::checkpoint_metadata(CheckpointHandle h) const {
    const auto& c = checkpoints.at(h);
    return {.frontier  = c.frontier(),
            .role      = c.role,
            .leased    = checkpoints[h.index].pins != 0,
            .origin    = c.origin,
            .evidence  = c.evidence,
            .placement = Traits::placement_of(c.snapshot.continuation().metadata)};
}

template <class Traits>
PrefixKey SessionCore<Traits>::checkpoint_key(CheckpointHandle h) const {
    return checkpoints.at(h).snapshot.input_prefix().key();
}

template <class Traits>
std::uint32_t SessionCore<Traits>::prefix_domain() const noexcept {
    return Traits::prefix_domain(shape);
}

template <class Traits>
bool SessionCore<Traits>::checkpoint_matches(CheckpointHandle h,
                                             const RequestBasePlan& base) const {
    if (!valid_checkpoint(h) || !base.raw()->reuse) return false;
    const auto& c        = checkpoints.at(h);
    const auto& identity = c.snapshot.input_prefix();
    return prefixes.domain(identity.id()) == base.raw()->domain &&
           base.raw()->query.matches(identity.id());
}

template <class Traits>
std::uint32_t SessionCore<Traits>::checkpoint_recovery_frontier(CheckpointHandle h,
                                                                const RequestBasePlan& base,
                                                                std::uint32_t target) const {
    return checkpoint_matches(h, base) && checkpoints.at(h).frontier() <= target
               ? checkpoints.at(h).frontier()
               : 0;
}

} // namespace ninfer::models::session
