#pragma once

namespace ninfer::models::session {

inline void populate_request_captures(
    RequestPlanBase& plan, const std::optional<models::frontend::RewriteCheckpointSpec>& rewrite,
    const models::frontend::PreparedContextCache& cache, std::uint32_t count) {
    if (!plan.reuse) return;
    const auto add = [&](std::uint32_t f, runtime::CheckpointRole role,
                         SharedCandidateEvidence evidence = SharedCandidateEvidence::None) {
        if (!f || f > count) throw std::invalid_argument("invalid capture frontier");
        if (!plan.can_checkpoint(f)) return;
        auto found = std::find_if(plan.captures.begin(), plan.captures.end(),
                                  [&](const auto& c) { return c.frontier == f; });
        if (found == plan.captures.end()) {
            plan.captures.push_back({f, {role}, runtime::CheckpointOrigin::Semantic, evidence});
        } else {
            found->evidence |= evidence;
            if (std::find(found->roles.begin(), found->roles.end(), role) == found->roles.end())
                found->roles.push_back(role);
        }
    };
    add(rewrite ? rewrite->recovery_frontier : count, runtime::CheckpointRole::InputReplay);
    for (const auto& o : cache.opportunities) {
        add(o.frontier,
            o.kind == PromptCacheMarkerKind::PrivateLongAnchor
                ? runtime::CheckpointRole::LongAnchor
                : runtime::CheckpointRole::SharedPrefix,
            o.evidence);
    }
    std::sort(plan.captures.begin(), plan.captures.end(),
              [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
}

template <class Traits>
SessionCore<Traits>::SessionCore(ModelContext model_context, SessionPlan prepared,
                                 std::unique_ptr<context::ContextDirectory> prepared_directory)
    : model(std::move(model_context)), plan(std::move(prepared)),
      cost_model(Traits::cost_model_config(model, plan)), shape(plan.shape),
      directory_owner(std::move(prepared_directory)), directory(*directory_owner),
      recovery_metadata(directory.metadata_budget(),
                        shape.purpose == EnginePurpose::Generation ? shape.max_concurrency : 0,
                        Traits::placement_count(plan), Traits::placement_count(plan)),
      checkpoints(Checkpoints::capacity_for_metadata(directory.metadata_budget().limit()),
                  directory.metadata_budget(), &recovery_index) {
    sequences.resize(shape.max_concurrency);
    resident_sequences.reserve(shape.max_concurrency);
    epochs.resize(shape.max_concurrency);
    if (shape.purpose == EnginePurpose::Generation) {
        const auto pub = Traits::public_tokens(model, plan);
        count_storage.acquire(TokenCountBuilder::capacity_bytes(pub));
        count_builder.prepare(pub);
    }
    releases.reserve(shape.max_concurrency);
    const auto num_placements = Traits::placement_count(plan);
    for (std::uint32_t i = 0; i < num_placements; ++i) placements_.push_back({i});
    for (std::uint16_t i = 0; i < pool_count(); ++i)
        pools.push_back({{i}, i == 0 ? "main" : Traits::kPool1Name});
}

template <class Traits>
SessionCore<Traits>::~SessionCore() {
    cleanup();
}

template <class Traits>
void SessionCore<Traits>::attach_executor(runtime::Executor<ExecutionTypes>& exec) {
    if (executor || !exec.epoch().value)
        throw std::invalid_argument(std::string("invalid prepared ") + Traits::kModelName +
                                    " Session");
    executor            = &exec;
    identity_generation = exec.epoch().value;
}

template <class Traits>
bool SessionCore<Traits>::valid(SequenceHandle h) const noexcept {
    const auto found = resident_sequences.find(h.value);
    return found != resident_sequences.end() && found->second->epoch == h.generation;
}

template <class Traits>
typename SessionCore<Traits>::Sequence& SessionCore<Traits>::sequence(SequenceHandle h) const {
    const auto found = resident_sequences.find(h.value);
    if (found != resident_sequences.end() && found->second->epoch == h.generation)
        return *found->second;
    throw std::logic_error(std::string("stale ") + Traits::kModelName + " sequence");
}

template <class Traits>
SequenceHandle SessionCore<Traits>::handle(const Sequence& s) const {
    return {s.id, s.epoch};
}

template <class Traits>
runtime::ExecutionMember SessionCore<Traits>::member(const Sequence& s) const {
    return {handle(s), {{s.lane}, s.binding_generation}};
}

template <class Traits>
StateBindings SessionCore<Traits>::selectors(const Sequence& s) const {
    StateBindings bindings;
    const auto variant = Traits::state_variant(s.continuation.metadata);
    for (const auto rank : directory.states().ranks(variant)) {
        bindings.emplace(rank, directory.states().selectors(
                                   s.continuation.image,
                                   s.write_destination.valid() ? s.write_destination
                                                               : s.continuation.image,
                                   rank));
    }
    return bindings;
}

template <class Traits>
ContextActions SessionCore<Traits>::actions(const context::ContextTransaction& transaction) const {
    ContextActions out;
    for (const auto& rank : plan.context.ranks) {
        if (!transaction.actions(rank.rank).empty())
            out.emplace(rank.rank, transaction.actions(rank.rank));
    }
    return out;
}

template <class Traits>
void SessionCore<Traits>::complete_write(Sequence& s) {
    const auto source      = s.continuation.image;
    const auto destination = s.write_destination.valid() ? s.write_destination : source;
    directory.states().complete_write(source, destination);
    s.continuation.image = destination;
    s.write_destination  = {};
}

template <class Traits>
void SessionCore<Traits>::release_residency(runtime::ResidencyId id) {
    if (!executor || executor->failed() || !id.generation) return;
    if (std::find(releases.begin(), releases.end(), id) == releases.end()) releases.push_back(id);
}

template <class Traits>
void SessionCore<Traits>::submit_releases() {
    if (operation || release_ticket || releases.empty() || executor->failed()) return;
    auto reservation = executor->try_reserve(runtime::FrameKind::Context);
    if (!reservation) return;
    Work work;
    ContextWork release;
    release.releases = std::move(releases);
    work.operation   = std::move(release);
    release_ticket   = executor->submit(std::move(*reservation), std::move(work));
}

template <class Traits>
void SessionCore<Traits>::clear(Sequence& s) noexcept {
    s.computing = false;
    if (const auto found = resident_sequences.find(s.id);
        found != resident_sequences.end() && found->second == &s)
        resident_sequences.erase(found);
    try {
        vision_window.revoke(member(s));
        release_residency(member(s).residency);
        s.capture.reset();
        s.prefix = {};
        for (auto& history : s.histories) history.reset();
        auto& states = directory.states();
        if (s.write_destination.valid()) {
            states.abort_write(s.continuation.image, s.write_destination);
            if (!states.release(s.write_destination)) std::terminate();
            s.write_destination = {};
        }
        if (states.valid(s.continuation.image) &&
            states.checkpoint_references(s.continuation.image) == 0 &&
            !states.release(s.continuation.image))
            std::terminate();
        s.continuation.image = {};
    } catch (...) { std::terminate(); }
}

template <class Traits>
void SessionCore<Traits>::cleanup() noexcept {
    if (!executor) return;
    pause_reservation.reset();
    pending_maintenance.reset();
    try {
        executor->drain();
    } catch (...) {
        // Rank teardown has attempted every reader stream before reporting a device failure.
    }
    try {
        for (auto& tx : computes) {
            if (!tx) continue;
            tx->context.fail_after_drain();
            if (tx->completion) tx->completion->fail_after_drain();
            tx.reset();
        }
        zero_source_tickets.clear();
        if (operation) operation->migration.fail_after_drain();
        cancel_operation();
        scoring.reset();
        for (auto& s : sequences) {
            if (s) clear(*s);
            s.reset();
        }
        vision_window = {};
        checkpoints.clear();
        events.clear();
        releases.clear();
        release_ticket.reset();
    } catch (...) { std::terminate(); }
}

template <class Traits>
RequestBasePlan
SessionCore<Traits>::plan_request(PreparedPrompt&& prompt,
                                  const runtime::ResolvedExecutionOptions& options) {
    return Traits::plan_request(*this, std::move(prompt), options);
}

template <class Traits>
speculative::CostModelSummary SessionCore<Traits>::speculative_cost_summary() const noexcept {
    return cost_model.summary();
}

template <class Traits>
std::vector<std::uint32_t> SessionCore<Traits>::decode_target_widths() const {
    const auto& routes = plan.decode_routes;
    return routes ? routes->target_widths() : std::vector<std::uint32_t>{};
}

template <class Traits>
speculative::CalibrationConstraints SessionCore<Traits>::calibration_constraints() const {
    return {.model           = cost_model.config(),
            .batches         = plan.batches.get(),
            .path            = Traits::decode_path(plan),
            .routes          = plan.decode_routes.get(),
            .max_concurrency = shape.max_concurrency,
            .max_context     = shape.max_context,
            .kv_page_tokens  = kPagedKVPageSize,
            .available_kv_pages =
                speculative::available_calibration_pages(directory, placement_descriptions())};
}

template <class Traits>
std::optional<speculative::CostQuery>
SessionCore<Traits>::decode_cost_query(runtime::ExecutionTicket ticket) const noexcept {
    const auto* active = find_compute(ticket);
    return active ? active->cost_query : std::nullopt;
}

template <class Traits>
void SessionCore<Traits>::fit_speculative_cost_model(
    std::span<const speculative::TimedCostAnchor> anchors, double elapsed_ms) {
    cost_model.fit(anchors, elapsed_ms);
}

template <class Traits>
std::uint32_t SessionCore<Traits>::decode_frontier(SequenceHandle h) const {
    return sequence(h).continuation.metadata.main_frontier;
}

template <class Traits>
bool SessionCore<Traits>::has_context_operation() const noexcept {
    return operation || pending_maintenance || release_ticket || !releases.empty();
}

template <class Traits>
bool SessionCore<Traits>::execution_pending(SequenceHandle h) const noexcept {
    const auto found = resident_sequences.find(h.value);
    return found != resident_sequences.end() && found->second->epoch == h.generation &&
           found->second->computing;
}

template <class Traits>
bool SessionCore<Traits>::context_blocks(SequenceHandle h) const noexcept {
    if (!valid(h)) return false;
    if (directory.maintenance_pending() || (operation && operation->preparing_resources))
        return true;
    if (!operation) return false;
    const auto& s = sequence(h);
    if (std::holds_alternative<BindOperation>(operation->action)) {
        for (std::uint32_t i = 0; i < pool_count(); ++i) {
            const auto* binding = operation->migration.binding(i);
            if (binding && binding->blocks_writer(s.histories[i].handle())) return true;
        }
    } else if (const auto* capture = std::get_if<CaptureOperation>(&operation->action)) {
        return capture->lane == s.lane;
    } else if (const auto* pause = std::get_if<PauseOperation>(&operation->action)) {
        return pause->lane == s.lane;
    } else if (const auto* demote = std::get_if<DemoteOperation>(&operation->action)) {
        if constexpr (Traits::kSupportsHostDemotion) {
            if (std::find(demote->plan->images.begin(), demote->plan->images.end(),
                          s.continuation.image) != demote->plan->images.end())
                return true;
            for (std::uint32_t i = 0; i < pool_count(); ++i) {
                const auto& pages     = demote->plan->pages[i];
                const auto& histories = directory.pool(i).histories();
                const auto count =
                    context::kv_pages_for_frontier(Traits::pool_frontier(s.continuation.metadata, i));
                for (std::uint32_t p_idx = 0; p_idx < count; ++p_idx)
                    if (std::find(pages.begin(), pages.end(),
                                  histories.logical_page(s.histories[i].handle(), p_idx)) !=
                        pages.end())
                        return true;
            }
        }
    }
    return false;
}

template <class Traits>
bool SessionCore<Traits>::recovery_pending(SequenceHandle h) const noexcept {
    return valid(h) && sequence(h).recovery_peak != 0;
}

template <class Traits>
void SessionCore<Traits>::cancel_context() {
    if (operation) operation->migration.cancel();
}

template <class Traits>
void SessionCore<Traits>::supply(runtime::ExecutionTicket ticket, runtime::DecisionInput&& input) {
    if (!find_compute(ticket))
        throw std::logic_error(std::string("decision input has no active ") + Traits::kModelName +
                               " execution");
    executor->supply(ticket, std::move(input));
}

template <class Traits>
std::optional<SessionEvent> SessionCore<Traits>::poll() {
    try {
        for (;;) {
            if (!events.empty()) {
                auto event = std::move(events.front());
                events.pop_front();
                return event;
            }
            if (pending_maintenance) (void)try_pending_maintenance();
            submit_releases();
            auto event = executor->poll();
            if (!event) return {};
            std::visit(
                [&](auto&& value) {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, runtime::ExecutionFailed>) {
                        throw std::runtime_error(value.message);
                    } else if constexpr (std::is_same_v<T, runtime::DecisionNeeded>) {
                        auto* tx = find_compute(value.ticket);
                        if (!tx)
                            throw std::logic_error(
                                "decision request belongs to another execution");
                        events.push_back({value.ticket, tx->members, std::move(value.request)});
                    } else if constexpr (std::is_same_v<T, runtime::DecisionConsumed>) {
                        auto* tx = find_compute(value.ticket);
                        if (!tx)
                            throw std::logic_error("decision upload belongs to another execution");
                        events.push_back({value.ticket, tx->members, std::move(value)});
                    } else if constexpr (std::is_same_v<T, runtime::ResultReady<ExecutionTypes>>) {
                        if (release_ticket == value.ticket) {
                            if (!std::holds_alternative<ContextResult>(value.result))
                                throw std::logic_error(
                                    "residency release returned a compute result");
                        } else if (operation && operation->ticket == value.ticket) {
                            operation->result.emplace(
                                std::get<ContextResult>(std::move(value.result)));
                        } else {
                            auto* tx = find_compute(value.ticket);
                            if (!tx)
                                throw std::logic_error("result belongs to another execution");
                            tx->observed_result = value.execution;
                            if (auto* score = std::get_if<ScoreResult>(&value.result))
                                finish_score(value.ticket, std::move(*score));
                            else
                                finish_result(value.ticket,
                                              std::get<ComputeResult>(std::move(value.result)));
                        }
                    } else if constexpr (std::is_same_v<T, runtime::DeviceRetired>) {
                        if (release_ticket == value.ticket) {
                            release_ticket.reset();
                            if (scoring && scoring->finishing) {
                                events.push_back({scoring->ticket,
                                                  {},
                                                  ScoreComplete{std::move(scoring->logprobs)}});
                                scoring.reset();
                            }
                        } else if (operation && operation->ticket == value.ticket) {
                            if (!operation->result)
                                throw std::logic_error("context retired without its result");
                            auto progress = complete_context();
                            if (!progress.complete) return;
                            if (scoring && !scoring->sequence) {
                                if (!progress.published || !progress.sequence)
                                    throw std::logic_error("scoring binding did not publish");
                                scoring->sequence = progress.sequence;
                                (void)submit_score();
                            } else {
                                events.push_back({value.ticket, {}, std::move(progress)});
                            }
                        } else if (find_compute(value.ticket)) {
                            retire_compute(value);
                        } else if (auto it = std::find(zero_source_tickets.begin(),
                                                       zero_source_tickets.end(), value.ticket);
                                   it != zero_source_tickets.end()) {
                            zero_source_tickets.erase(it);
                            events.push_back({value.ticket, {},
                                              runtime::ExecutionComplete{value.execution, 0}});
                        } else {
                            throw std::logic_error("retirement belongs to another execution");
                        }
                    }
                },
                std::move(*event));
        }
    } catch (const std::exception& error) {
        executor->fail(error.what());
        throw;
    }
}

template <class Traits>
std::optional<SequenceHandle> SessionCore<Traits>::prefill_continuation() const {
    const auto owner = vision_window.owner();
    if (owner && valid(owner->sequence)) return owner->sequence;
    return {};
}

template <class Traits>
void SessionCore<Traits>::yield_prefill(SequenceHandle h) {
    vision_window.revoke(member(sequence(h)));
}

template <class Traits>
runtime::PrefixId SessionCore<Traits>::checkpoint_prefix(CheckpointHandle h) const {
    return checkpoints.at(h).snapshot.input_prefix().id();
}

template <class Traits>
std::vector<runtime::PrefixId>
SessionCore<Traits>::matching_prefixes(const RequestBasePlan& base) const {
    return base.raw()->query.ancestors();
}

template <class Traits>
std::vector<runtime::PrefixRelation>
SessionCore<Traits>::recovery_relations(std::span<const runtime::PrefixId> ids) const {
    return prefixes.relations(ids);
}

template <class Traits>
bool SessionCore<Traits>::recovery_precedes(runtime::PrefixId a, std::uint32_t af,
                                            runtime::PrefixId b, std::uint32_t bf) const {
    return af <= bf && prefixes.valid(a) && prefixes.valid(b) && prefixes.is_prefix(a, b);
}

} // namespace ninfer::models::session
