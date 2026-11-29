#pragma once

namespace ninfer::models::session {

template <class Traits>
std::vector<PlacementDescriptor> SessionCore<Traits>::placement_descriptions() const {
    return Traits::placement_descriptions(plan, placements_);
}

template <class Traits>
runtime::PlacementId SessionCore<Traits>::placement(SequenceHandle h) const {
    return Traits::placement_of(sequence(h).continuation.metadata);
}

template <class Traits>
std::uint64_t SessionCore<Traits>::load_tokens(SequenceHandle h) const {
    const auto& s = sequence(h);
    return std::max(s.request->summary.prompt_tokens, s.continuation.metadata.main_frontier);
}

template <class Traits>
bool SessionCore<Traits>::source_matches(const RequestBasePlan& base, CheckpointHandle h,
                                         const ResumeState* resume) const {
    if (!checkpoints.valid(h)) return false;
    const auto& checkpoint = checkpoints.at(h);
    const auto& identity   = checkpoint.snapshot.input_prefix();
    if (resume) {
        const auto* suspended = suspended_of(resume);
        if (!suspended || suspended->owner != this || !suspended->sequence ||
            suspended->sequence->request.get() != base.raw().get())
            throw std::invalid_argument("resume state belongs to another Session");
        const auto& previous = *suspended->sequence;
        return checkpoint.frontier() <= resume->frontier() &&
               prefixes.domain(identity.id()) == previous.request->domain &&
               suspended->query.matches(identity.id());
    }
    const auto& plan_ref = *base.raw();
    return plan_ref.reuse && prefixes.domain(identity.id()) == plan_ref.domain &&
           plan_ref.query.matches(identity.id());
}

template <class Traits>
std::optional<SourceCandidate>
SessionCore<Traits>::inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> h,
                                    bool consume, std::span<const CheckpointHandle> carried,
                                    std::span<const CheckpointHandle> retired,
                                    runtime::PlacementId target, const ResumeState* resume) const {
    if (target.value >= placements_.size())
        throw std::invalid_argument(std::string("invalid ") + Traits::kModelName + " placement");
    if (resume) {
        const auto* suspended = suspended_of(resume);
        if (!suspended || suspended->owner != this || !suspended->sequence ||
            suspended->sequence->request.get() != base.raw().get())
            throw std::invalid_argument("resume state belongs to another Session");
    }
    if (h && !source_matches(base, *h, resume)) return {};
    SourceCandidate out;
    out.checkpoint    = h;
    out.placement     = target;
    out.reused_tokens = h ? checkpoints.at(*h).frontier() : 0;
    const auto end    = resume ? resume->frontier() : base.summary().prompt_tokens;
    if (out.reused_tokens > end) return {};
    out.remaining_work = base.raw()->remaining_work(out.reused_tokens, end, shape.prefill_chunk,
                                                    plan.vision_max_features);
    if (h) {
        const auto& c           = checkpoints.at(*h);
        const auto image        = c.snapshot.continuation().image;
        const auto& states      = directory.states();
        const auto source_owner = Traits::placement_of(c.snapshot.continuation().metadata).value;
        const bool local        = source_owner == target.value;
        const bool own          = resume && resume->snapshot_handle() == h;
        out.consume_source      = local && (consume || own) && checkpoints[h->index].pins == 0 &&
                             states.can_recover_exclusively(image);
        if constexpr (Traits::kSupportsPlacementConversion) {
            out.transfers = local ? c.snapshot.restore_requirements(directory)
                                  : conversion_requirements(c.snapshot, target.value);
            if (local && !out.consume_source)
                Traits::append_fork_state_transfers(plan, out.transfers);
        } else {
            out.transfers = c.snapshot.restore_requirements(directory);
        }
        out.local_device =
            local && states.device_resident(image) &&
            std::none_of(out.transfers.begin(), out.transfers.end(), [](const auto& transfer) {
                return transfer.direction == runtime::ContextTransferDirection::HostToDevice;
            });
    }
    for (const auto point : carried)
        if ((!h || point != *h || !out.consume_source) && source_matches(base, point, resume) &&
            checkpoints.at(point).frontier() <= out.reused_tokens)
            out.private_points.push_back(point);
    for (const auto point : retired)
        if ((!h || point != *h) && valid_checkpoint(point) &&
            std::find(out.retired_points.begin(), out.retired_points.end(), point) ==
                out.retired_points.end())
            out.retired_points.push_back(point);
    if (h && Traits::placement_of(checkpoints.at(*h).snapshot.continuation().metadata) == target) {
        const auto& snapshot = checkpoints.at(*h).snapshot;
        std::vector<const Snapshot*> retired_snapshots;
        for (auto point : out.retired_points)
            retired_snapshots.push_back(&checkpoints.at(point).snapshot);
        if (out.consume_source) retired_snapshots.push_back(&snapshot);
        auto copies = snapshot.replay_requirements(directory, retired_snapshots);
        out.transfers.insert(out.transfers.end(), copies.begin(), copies.end());
    }
    return out;
}

template <class Traits>
typename SessionCore<Traits>::BindingPlan
SessionCore<Traits>::plan_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                  const SourceCandidate& candidate, const ResumeState* resume,
                                  ExecutionUnitKind resume_kind, std::uint32_t tokens) const {
    if (candidate.placement.value >= placements_.size())
        throw std::invalid_argument(std::string("invalid ") + Traits::kModelName + " placement");
    if (lane.value >= shape.max_concurrency || sequences[lane.value])
        throw std::logic_error("binding requires an empty lane");
    if (resume) {
        const auto* suspended = suspended_of(resume);
        if (!suspended || suspended->owner != this || !suspended->sequence ||
            suspended->sequence->request.get() != base.raw().get())
            throw std::invalid_argument("binding has an invalid resume owner");
    }
    BindingPlan binding_plan;
    const auto source = candidate.checkpoint;
    if (source && !source_matches(base, *source, resume)) {
        binding_plan.evaluation.source_valid = false;
        return binding_plan;
    }
    const bool own         = source && resume && resume->snapshot_handle() == source;
    const auto* checkpoint = source ? &checkpoints.at(*source) : nullptr;
    const auto frontier    = checkpoint ? checkpoint->frontier() : 0;
    const auto image       = checkpoint ? checkpoint->snapshot.continuation().image : Image{};
    const auto& states     = directory.states();
    const bool convert =
        Traits::kSupportsPlacementConversion && checkpoint &&
        Traits::placement_of(checkpoint->snapshot.continuation().metadata) != candidate.placement;
    const bool resident = checkpoint && states.device_resident(image);
    const bool consume  = !convert && checkpoint && (own || candidate.consume_source) &&
                         checkpoints[source->index].pins == 0 &&
                         states.can_recover_exclusively(image);
    const bool split = Traits::kSupportsHostDemotion && checkpoint && !consume && resident &&
                       states.host_resident(image) && !states.source_pins(image);
    const auto target = resume ? resume->frontier() : frontier;
    const auto requested_peak =
        resume ? std::uint64_t(target) + (resume_kind == ExecutionUnitKind::Decode ? 1U : tokens)
               : std::min<std::uint64_t>(base.summary().prompt_tokens,
                                         std::uint64_t(frontier) + shape.prefill_chunk);
    auto peak =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(requested_peak, shape.max_context));
    if (resume && resume_kind == ExecutionUnitKind::Prefill)
        peak = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            base.summary().prompt_tokens, std::uint64_t(target) + shape.prefill_chunk));
    Traits::limit_binding_peak(*this, base, resume != nullptr, resume_kind, target, peak);
    std::array<std::vector<const context::HistoryPrefix*>, 2> retired_prefixes;
    for (const auto point : candidate.retired_points) {
        if ((source && point == *source) ||
            std::find(binding_plan.retired.begin(), binding_plan.retired.end(), point) !=
                binding_plan.retired.end())
            continue;
        if (!checkpoints.erasable(point)) {
            binding_plan.evaluation.source_valid = false;
            return binding_plan;
        }
        binding_plan.retired.push_back(point);
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool)
            retired_prefixes[pool].push_back(&checkpoints.at(point).snapshot.prefix(pool));
    }
    if (consume)
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool)
            retired_prefixes[pool].push_back(&checkpoint->snapshot.prefix(pool));
    auto& action          = binding_plan.action;
    action.lane           = lane.value;
    action.placement      = candidate.placement;
    action.frontier       = frontier;
    action.target         = target;
    action.peak           = peak;
    action.request        = req_plan_ptr(base);
    action.source         = source;
    action.source_image   = image;
    action.consume_source = consume;
    if (!source) {
        action.state_action = StateBindingAction::Root;
    } else if (convert) {
        action.state_action = StateBindingAction::Convert;
    } else if (!resident) {
        action.state_action = StateBindingAction::Restore;
    } else if (consume) {
        action.state_action = StateBindingAction::Move;
    } else if (split) {
        action.state_action = StateBindingAction::Split;
    } else {
        action.state_action = StateBindingAction::Fork;
    }
    action.state_target = binding_plan.demand.add_state(
        {.count         = static_cast<std::uint32_t>(!resident || (!consume && !split)),
         .variant       = candidate.placement.value,
         .logical_count = static_cast<std::uint32_t>(convert || !source || !resident || !consume)});
    for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
        const auto* prefix           = checkpoint ? &checkpoint->snapshot.prefix(pool) : nullptr;
        const auto end               = Traits::pool_end(peak, pool);
        const auto& histories        = directory.pool(pool).histories();
        if constexpr (Traits::kSupportsPlacementConversion) {
            const std::array target_placement{candidate.placement.value};
            action.history_targets[pool] = binding_plan.demand.add_history(
                pool, convert ? histories.conversion_demand(*prefix, prefix->frontier(), end,
                                                            target_placement)
                              : histories.binding_demand(prefix, prefix ? prefix->frontier() : 0,
                                                         end, retired_prefixes[pool],
                                                         target_placement));
        } else {
            action.history_targets[pool] = binding_plan.demand.add_history(
                pool, histories.binding_demand(prefix, prefix ? prefix->frontier() : 0, end,
                                               retired_prefixes[pool]));
        }
    }
    binding_plan.evaluation.assessment =
        directory.assess(binding_plan.demand, footprint(binding_plan.retired, true));
    binding_plan.evaluation.capacity_possible = !binding_plan.evaluation.assessment.impossible();
    return binding_plan;
}

template <class Traits>
BindingEvaluation SessionCore<Traits>::assess_binding(const RequestBasePlan& base,
                                                      runtime::LaneId lane,
                                                      const SourceCandidate& candidate,
                                                      const ResumeState* resume,
                                                      ExecutionUnitKind kind,
                                                      std::uint32_t tokens) const {
    return plan_binding(base, lane, candidate, resume, kind, tokens).evaluation;
}

template <class Traits>
BindingReservation SessionCore<Traits>::start_binding(const RequestBasePlan& base,
                                                      runtime::LaneId lane,
                                                      const SourceCandidate& candidate,
                                                      ResumeState* resume,
                                                      ExecutionUnitKind resume_kind,
                                                      std::uint32_t tokens) {
    if (operation) throw std::logic_error("binding requires a free context transaction slot");
    auto binding_plan = plan_binding(base, lane, candidate, resume, resume_kind, tokens);
    BindingReservation result{.source_valid      = binding_plan.evaluation.source_valid,
                              .capacity_possible = binding_plan.evaluation.capacity_possible,
                              .assessment        = std::move(binding_plan.evaluation.assessment)};
    if (!result.source_valid || !result.assessment.feasible()) return result;
    if (result.assessment.requires_maintenance() &&
        (any_compute_active() || executor->has_pending_work())) {
        pending_maintenance = result.assessment;
        directory.request_maintenance();
        result.assessment.status = context::ContextAvailability::Waiting;
        return result;
    }
    auto reservation = executor->try_reserve(runtime::FrameKind::Context);
    if (!reservation) {
        result.assessment.status = context::ContextAvailability::Waiting;
        return result;
    }
    binding_plan.action.resume = resume;
    operation = std::make_unique<ContextOperation>(directory, std::move(binding_plan.action),
                                                   std::move(*reservation));
    auto& tx           = std::get<BindOperation>(operation->action);
    const auto source  = tx.source;
    const bool consume = tx.consume_source;
    try {
        if (source) tx.source_lease.emplace(checkpoints.lease(*source));
        tx.retired.reserve(binding_plan.retired.size() + 1);
        tx.carried.reserve(candidate.private_points.size());
        tx.clones.reserve(candidate.private_points.size());
        tx.carried_leases.reserve(candidate.private_points.size());
        for (const auto point : binding_plan.retired) {
            if (!checkpoints.erase(point))
                throw std::logic_error("binding retirement changed after its reservation");
            tx.retired.push_back(point);
        }
        auto storage = directory.reserve(binding_plan.demand);
        if (!storage)
            throw std::logic_error("binding placement changed after its accepted assessment");
        const bool own = source && resume && resume->snapshot_handle() == source;
        for (const auto point : candidate.private_points) {
            if (!checkpoints.valid(point) ||
                (source && point == *source && (tx.consume_source || own)))
                continue;
            if (point != source) tx.carried_leases.push_back(checkpoints.lease(point));
            if (candidate.take_private)
                tx.carried.push_back(point);
            else if (const auto clone = checkpoints.reserve())
                tx.clones.emplace_back(point, *clone);
        }
        if (!storage.reservation->ready()) {
            operation->migration.discard();
            auto maintenance = directory.prepare_maintenance(std::move(*storage.reservation),
                                                             storage.assessment);
            auto previous    = std::move(operation);
            operation        = std::make_unique<ContextOperation>(std::move(maintenance),
                                                                  std::move(previous->action),
                                                                  std::move(previous->reservation));
            operation->preparing_resources = true;
        } else {
            prepare_binding_resources(*storage.reservation);
        }
        submit_context();
        result.reserved       = true;
        result.retired_points = std::move(binding_plan.retired);
        if (consume) result.consumed_source = source;
        return result;
    } catch (...) {
        cancel_operation();
        throw;
    }
}

template <class Traits>
typename SessionCore<Traits>::ResidencyBinding
SessionCore<Traits>::context_binding(BindOperation& op) {
    auto binding = std::make_unique<Sequence>();
    auto& s      = *binding;
    if (op.resume) {
        const auto& previous        = *suspended_of(op.resume)->sequence;
        s.id                        = previous.id;
        s.epoch                     = previous.epoch;
        s.request                   = previous.request;
        s.ledger                    = previous.ledger;
        s.reused                    = previous.reused;
        s.resume_phase              = previous.phase;
        s.next_capture              = previous.next_capture;
        s.captures                  = previous.captures;
        s.last_saved                = previous.last_saved;
        s.last_intermediate_attempt = previous.last_intermediate_attempt;
        s.speculative               = previous.speculative;
        s.speculative_state         = previous.speculative_state;
    } else {
        s.id           = next_sequence++;
        s.epoch        = identity_generation;
        s.request      = op.request;
        s.ledger       = context::RequestLedger(op.request->prompt_token_ids());
        s.reused       = op.frontier;
        s.captures     = op.request->captures;
        s.last_saved   = op.frontier;
        s.resume_phase = Phase::Prefill;
        if (shape.draft_tokens) {
            s.speculative.backend      = cost_model.config().backend;
            s.speculative.enabled      = true;
            s.speculative.draft_window = shape.draft_tokens;
            s.speculative.attempted_per_position.resize(shape.draft_tokens);
            s.speculative.accepted_per_position.resize(shape.draft_tokens);
        }
    }
    s.lane = op.lane;
    s.ledger.reserve_output(s.request->summary.effective_output_tokens);
    s.prefix = context::PrefixBuilder(
        prefixes, s.request->domain,
        op.source ? checkpoints.at(*op.source).snapshot.input_prefix() : context::PrefixRef{});
    s.binding_generation = ++epochs[op.lane];
    s.phase              = op.target > op.frontier ? Phase::Replay : s.resume_phase;
    s.replay_target      = op.target;
    s.recovery_peak      = op.resume ? op.peak : 0;
    s.permitted_frontier = op.peak;
    if (op.source) {
        s.continuation.metadata = checkpoints.at(*op.source).snapshot.continuation().metadata;
    }
    Traits::init_metadata(model, s.continuation.metadata, !op.source, pool_count() > 1,
                          op.placement, *s.request);
    while (s.next_capture < s.captures.size() && s.captures[s.next_capture].frontier <= op.frontier)
        ++s.next_capture;

    const auto generated = s.ledger.generated();
    TokenCounts counts;
    const auto& sampling = s.request->sampling;
    if (sampling.presence_penalty || sampling.frequency_penalty)
        counts = count_builder.build(generated, Traits::public_tokens(model, plan));
    auto result = Traits::make_residency_binding(member(s), sampling, std::move(counts));
    op.binding  = std::move(binding);
    return result;
}

template <class Traits>
void SessionCore<Traits>::prepare_binding_resources(context::ContextReservation& reserved) {
    auto& bind             = std::get<BindOperation>(operation->action);
    auto& migration        = operation->migration;
    auto& states           = directory.states();
    const auto* checkpoint = bind.source ? &checkpoints.at(*bind.source) : nullptr;
    for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
        const auto* prefix = checkpoint ? &checkpoint->snapshot.prefix(pool) : nullptr;
        auto& histories    = directory.pool(pool).histories();
        const auto peak    = Traits::pool_end(bind.peak, pool);
        if constexpr (Traits::kSupportsPlacementConversion) {
            const std::array target_placement{bind.placement.value};
            if (bind.state_action == StateBindingAction::Convert) {
                const auto from =
                    Traits::placement_of(checkpoint->snapshot.continuation().metadata).value;
                migration.add_binding(
                    pool, histories.prepare_conversion(
                              *prefix, prefix->frontier(), peak, bind.lane,
                              reserved.take(bind.history_targets[pool]), target_placement,
                              Traits::history_conversion(plan, pool, from, bind.placement.value,
                                                         prefix->frontier() % kPagedKVPageSize)));
            } else {
                migration.add_binding(
                    pool, histories.prepare_binding(prefix, prefix ? prefix->frontier() : 0, peak,
                                                    bind.lane,
                                                    reserved.take(bind.history_targets[pool]),
                                                    bind.consume_source, target_placement));
            }
        } else {
            migration.add_binding(
                pool, histories.prepare_binding(prefix, prefix ? prefix->frontier() : 0, peak,
                                                bind.lane,
                                                reserved.take(bind.history_targets[pool]),
                                                bind.consume_source));
        }
    }
    if constexpr (Traits::kSupportsPlacementConversion) {
        if (bind.state_action == StateBindingAction::Convert) {
            const auto from =
                Traits::placement_of(checkpoint->snapshot.continuation().metadata).value;
            migration.convert_state(bind.source_image, bind.placement.value,
                                    reserved.take(bind.state_target),
                                    Traits::state_conversion(plan, from, bind.placement.value));
            return;
        }
    }
    if (bind.state_action == StateBindingAction::Move) return;
    if constexpr (Traits::kSupportsPlacementConversion) {
        const auto destination =
            states.reserve_destination(reserved.take(bind.state_target), bind.placement.value);
        if (!destination) throw std::logic_error("binding lost its State metadata reservation");
        migration.own_state(*destination);
        if (bind.state_action == StateBindingAction::Root) migration.clear_state();
        if (bind.state_action == StateBindingAction::Fork)
            Traits::add_fork_state_groups(plan, migration, bind.source_image);
    } else {
        const bool materialize = bind.state_action == StateBindingAction::Root ||
                                 bind.state_action == StateBindingAction::Fork;
        auto state_records     = reserved.take(bind.state_target);
        const auto destination = materialize ? states.reserve_destination(std::move(state_records))
                                             : states.reserve_logical_destination(state_records);
        if (!destination) throw std::logic_error("binding lost its State metadata reservation");
        migration.own_state(*destination);
        if (bind.state_action == StateBindingAction::Root) {
            migration.clear_state();
        } else if (bind.state_action == StateBindingAction::Restore) {
            auto transfer = states.reserve_host_to_device(bind.source_image, *destination,
                                                          std::move(state_records));
            if (!transfer) throw std::logic_error("binding lost its Host State source");
            migration.add_state_copy(std::move(*transfer), true);
        }
    }
}

template <class Traits>
std::vector<runtime::ContextTransferRequirement>
SessionCore<Traits>::conversion_requirements(const Snapshot& snapshot, std::uint32_t to) const {
    if constexpr (Traits::kSupportsPlacementConversion) {
        std::vector<std::uint32_t> frontiers;
        for (std::uint16_t pool = 0; pool < plan.caches.size(); ++pool)
            frontiers.push_back(snapshot.prefix(pool).frontier());
        return conversion_requirements(
            Traits::placement_of(snapshot.continuation().metadata).value, to, frontiers);
    } else {
        (void)snapshot;
        (void)to;
        return {};
    }
}

template <class Traits>
std::vector<runtime::ContextTransferRequirement>
SessionCore<Traits>::conversion_requirements(std::uint32_t from, std::uint32_t to,
                                             std::span<const std::uint32_t> frontiers) const {
    if constexpr (Traits::kSupportsPlacementConversion) {
        std::vector<runtime::ContextTransferRequirement> out;
        for (const auto& field : Traits::state_conversion(plan, from, to)) {
            const bool peer = field.source_rank != field.destination_rank;
            runtime::ContextTransferRequirement r;
            r.direction   = peer ? runtime::ContextTransferDirection::PeerDeviceToDevice
                                 : runtime::ContextTransferDirection::DeviceToDevice;
            r.image_count = 1;
            r.work        = {field.bytes, 1};
            r.rank        = field.source_rank;
            if (peer) r.peer = runtime::ContextPeerTransfer{field.source_rank, field.destination_rank};
            out.push_back(r);
        }
        for (std::uint16_t pool = 0; pool < plan.caches.size(); ++pool) {
            const auto f          = frontiers[pool];
            const auto& page      = plan.caches[pool];
            const auto full_pages = f / page.geometry.page_tokens;
            auto bytes            = full_pages * page.page_bytes;
            const auto ranges     = Traits::history_conversion(plan, pool, from, to,
                                                               f % page.geometry.page_tokens);
            for (const auto& range : ranges.partial_page) bytes += range.bytes;
            runtime::ContextTransferRequirement r;
            r.resource    = {runtime::KvPoolId{pool}};
            r.direction   = runtime::ContextTransferDirection::PeerDeviceToDevice;
            r.page_groups = context::kv_pages_for_frontier(f);
            r.work = {bytes, static_cast<std::uint32_t>(full_pages + ranges.partial_page.size())};
            r.rank = from;
            r.peer = runtime::ContextPeerTransfer{from, to};
            out.push_back(r);
        }
        return out;
    } else {
        (void)from;
        (void)to;
        (void)frontiers;
        return {};
    }
}

} // namespace ninfer::models::session
