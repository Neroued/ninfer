#pragma once

namespace ninfer::models::session {

template <class Traits>
std::uint32_t SessionCore<Traits>::window_end(const Sequence& s, std::uint32_t begin,
                                              std::uint32_t end) const {
    end = std::min(end, begin + shape.prefill_chunk);
    if (s.capture && s.next_capture < s.captures.size())
        end = std::min(end, s.captures[s.next_capture].frontier);
    if (s.request->vision && begin < s.request->summary.prompt_tokens && begin < end)
        end = vision_window.limit(member(s), s.request->vision->units, begin,
                                  std::min(end, s.request->summary.prompt_tokens),
                                  plan.vision_max_features);
    return end;
}

template <class Traits>
std::uint32_t SessionCore<Traits>::unit_end(const Sequence& s, ExecutionUnitKind kind,
                                            std::uint32_t tokens) const {
    const auto frontier = s.continuation.metadata.main_frontier;
    switch (kind) {
    case ExecutionUnitKind::Prefill: {
        const auto prompt = s.request->summary.prompt_tokens;
        const auto limit  = tokens ? frontier + std::min(tokens, prompt - frontier) : prompt;
        return window_end(s, frontier, limit);
    }
    case ExecutionUnitKind::Replay:
        return window_end(s, frontier, s.replay_target);
    case ExecutionUnitKind::Decode:
        return frontier + (frontier < shape.max_context ? 1U : 0U);
    case ExecutionUnitKind::Control:
        return std::min(shape.max_context, frontier + tokens);
    }
    throw std::logic_error("invalid execution unit");
}

template <class Traits>
void SessionCore<Traits>::settle(Sequence& s, context::ContextTransaction& transaction) {
    for (std::uint32_t i = 0; i < pool_count(); ++i) {
        const auto frontier = Traits::pool_frontier(s.continuation.metadata, i);
        const auto retained = Traits::pool_end(s.recovery_peak, i);
        directory.pool(i).histories().settle_growth(s.histories[i], frontier, retained,
                                                    transaction);
    }
    s.permit.reset();
}

template <class Traits>
void SessionCore<Traits>::settle(Sequence& s) {
    auto transaction = directory.begin_transaction();
    settle(s, transaction);
    transaction.prepare_actions();
    if (!actions(transaction).empty())
        throw std::logic_error("settlement outside execution changed a live mapping");
    transaction.mark_submitted();
    transaction.mark_completed();
    transaction.publish();
}

template <class Traits>
void SessionCore<Traits>::prepare_write(Sequence& s, std::uint32_t end,
                                        context::ContextTransaction& transaction) {
    if (s.write_destination.valid()) transaction.retain(directory.states(), s.continuation.image);
    for (std::uint32_t i = 0; i < pool_count(); ++i) {
        const auto begin = Traits::pool_frontier(s.continuation.metadata, i);
        directory.pool(i).histories().prepare_write(s.histories[i], begin, Traits::pool_end(end, i),
                                                    transaction);
    }
}

template <class Traits>
typename SessionCore<Traits>::ContinuationMetadata
SessionCore<Traits>::prepare_commit(Sequence& s, const WorkRow& row,
                                    std::span<const TokenId> inputs, bool retain_recovery,
                                    context::ContextTransaction& transaction) {
    auto metadata = s.continuation.metadata;
    Traits::update_metadata_on_commit(metadata, s, row, inputs, pool_count() > 1);
    const auto peak = retain_recovery ? s.recovery_peak : 0;
    for (std::uint32_t i = 0; i < pool_count(); ++i)
        directory.pool(i).histories().prepare_commit(
            s.histories[i], Traits::pool_frontier(metadata, i), Traits::pool_end(peak, i),
            transaction);
    return metadata;
}

template <class Traits>
void SessionCore<Traits>::adopt_commit(Sequence& s, const ContinuationMetadata& metadata,
                                       bool state_written, bool retain_recovery) noexcept {
    if (state_written) complete_write(s);
    s.continuation.metadata = metadata;
    if (!retain_recovery) s.recovery_peak = 0;
    s.permit.reset();
}

template <class Traits>
void SessionCore<Traits>::submit_compute(std::unique_ptr<ComputeTransaction> pending,
                                         runtime::ExecutionReservation reservation, Work work) {
    auto& tx = *pending;
    Traits::finalize_work_batch(work, *plan.batches);
    tx.context.prepare_actions();
    work.actions = actions(tx.context);
    tx.ticket    = executor->submit(std::move(reservation), std::move(work));
    for (auto h : tx.members) sequence(h).computing = true;
    tx.context.mark_submitted();
    if (tx.vision_id) vision_window.submitted(tx.vision_id, tx.ticket);
    (void)store_compute(std::move(pending));
}

template <class Traits>
runtime::PrefillBudgetPolicy SessionCore<Traits>::prefill_budget_policy() const noexcept {
    return {.max_tokens_global           = shape.prefill_chunk,
            .max_tokens_per_placement    = shape.prefill_chunk,
            .max_sequences_per_step      = shape.max_concurrency,
            .max_sequences_per_placement = shape.max_concurrency};
}

template <class Traits>
runtime::PrefillCandidateInfo SessionCore<Traits>::prefill_candidate(SequenceHandle h) const {
    const auto& s = sequence(h);
    if (s.phase != Phase::Prefill) throw std::logic_error("prefill candidate is outside prefill");
    const auto begin   = s.continuation.metadata.main_frontier;
    const auto prompt  = s.request->summary.prompt_tokens;
    const auto end     = unit_end(s, ExecutionUnitKind::Prefill, 0);
    const bool capture = s.capture && s.captures[s.next_capture].frontier == begin;
    const bool exclusive =
        s.request->vision && begin < end &&
        std::ranges::any_of(s.request->vision->units, [&](const models::vision::Unit& unit) {
            return unit.token_begin < end && begin < unit.end();
        });
    return {.placement         = Traits::placement_of(s.continuation.metadata),
            .remaining_tokens  = prompt - begin,
            .unit_max_tokens   = end - begin,
            .exclusive         = exclusive,
            .zero_token_sample = begin == prompt && !capture};
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_prefill(SequenceHandle h, bool constrained) {
    if (execution_pending(h)) return {};
    const runtime::PrefillGrant grant{prefill_candidate(h).unit_max_tokens, constrained};
    return start_prefill({&h, 1}, {&grant, 1});
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_prefill(std::span<const SequenceHandle> members,
                                   std::span<const runtime::PrefillGrant> grants,
                                   runtime::PrefillStepHints hints) {
    if (members.empty() || members.size() > shape.max_concurrency ||
        grants.size() != members.size())
        throw std::logic_error("invalid prefill membership");
    std::vector<std::uint32_t> ends;
    ends.reserve(members.size());
    const auto mark         = next_membership_mark();
    std::uint32_t remaining = shape.prefill_chunk;
    for (std::size_t b = 0; b < members.size(); ++b) {
        auto& s = sequence(members[b]);
        if (s.computing) return {};
        if (s.phase != Phase::Prefill || !s.permit ||
            s.permit->kind != ExecutionUnitKind::Prefill || s.capture_pending ||
            s.membership_mark == mark)
            throw std::logic_error("prefill has no distinct executable unit");
        s.membership_mark = mark;
        const auto info   = prefill_candidate(members[b]);
        const auto begin  = s.continuation.metadata.main_frontier;
        const auto tokens = std::min(grants[b].max_tokens, info.unit_max_tokens);
        const auto end    = std::min(s.permitted_frontier, begin + tokens);
        if ((info.exclusive && members.size() > 1) || (end == begin && !info.zero_token_sample))
            throw std::logic_error("prefill grant has no executable window");
        if (end - begin > remaining)
            throw std::logic_error("prefill grants exceed the token budget");
        remaining -= end - begin;
        ends.push_back(end);
    }
    auto reservation = executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    auto pending = std::make_unique<ComputeTransaction>(ComputeTransaction::Kind::Prefill,
                                                        directory);
    auto& tx     = *pending;
    try {
        tx.members.assign(members.begin(), members.end());
        tx.rows.reserve(members.size());
        SampleKind sample = SampleKind::None;
        std::optional<typename Traits::VisionWork> visual;
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s            = sequence(members[b]);
            const auto begin   = s.continuation.metadata.main_frontier;
            const auto end     = ends[b];
            const bool capture = s.capture && s.captures[s.next_capture].frontier == end;
            if (end > begin) prepare_write(s, end, tx.context);
            auto row              = Traits::build_work_row(*this, s, end - begin);
            row.sample            = end == s.request->summary.prompt_tokens && !capture;
            row.constrained       = row.sample && grants[b].constrained;
            row.sampling_position = end;
            if (row.sample) sample = SampleKind::FirstToken;
            tx.rows.push_back(std::move(row));
            if (auto v = Traits::prepare_visual(*this, s, begin, end)) {
                tx.vision_id = v->window.id;
                visual       = std::move(v);
            }
        }
        auto work = Traits::make_prefill_work(*this, tx.rows, sample, std::move(visual),
                                              members.size() == 1 ? &sequence(members[0]) : nullptr,
                                              ends[0], hints);
        submit_compute(std::move(pending), std::move(*reservation), std::move(work));
        return tx.ticket;
    } catch (const std::exception& error) {
        executor->fail(error.what());
        throw;
    }
}

template <class Traits>
std::optional<runtime::ExecutionTicket> SessionCore<Traits>::start_replay(SequenceHandle h) {
    auto& s = sequence(h);
    if (s.computing) return {};
    if (s.phase != Phase::Replay || !s.permit || s.capture_pending)
        throw std::logic_error("replay has no executable unit");
    const auto begin = s.continuation.metadata.main_frontier;
    const auto end   = window_end(s, begin, std::min(s.permitted_frontier, s.replay_target));
    if (end <= begin) throw std::logic_error("replay has no missing input window");
    auto reservation = executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    auto pending = std::make_unique<ComputeTransaction>(ComputeTransaction::Kind::Replay,
                                                        directory);
    auto& tx     = *pending;
    tx.members.push_back(h);
    try {
        if (end > begin) prepare_write(s, end, tx.context);
        tx.rows.push_back(Traits::build_work_row(*this, s, end - begin));
        auto visual = Traits::prepare_visual(*this, s, begin, end);
        if (visual) tx.vision_id = visual->window.id;
        auto work = Traits::make_replay_work(*this, tx.rows, std::move(visual), s, end);
        submit_compute(std::move(pending), std::move(*reservation), std::move(work));
        return tx.ticket;
    } catch (const std::exception& error) {
        executor->fail(error.what());
        throw;
    }
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_decode(std::span<const SequenceHandle> members,
                                  std::span<const runtime::RoundBudget> budgets,
                                  std::span<const std::uint8_t> constrained,
                                  runtime::DecodeStepHints hints) {
    speculative::DecodeRoundRequest req;
    req.budgets           = budgets;
    req.force_eager       = hints.force_eager;
    req.bucket_rows       = hints.bucket_rows;
    req.domain_max_tokens = hints.domain_max_tokens;
    req.mtp_rounds        = hints.mtp_rounds;
    req.mtp_max_tokens    = hints.mtp_max_tokens;
    req.vocab_slot_cols   = hints.vocab_slot_cols;
    req.vocab_mode        = hints.vocab_mode;
    req.max_draft_tokens  = hints.max_draft_tokens;
    return start_decode_round(members, req, constrained);
}

template <class Traits>
std::span<const std::uint32_t> SessionCore<Traits>::decode_graph_rows() const noexcept {
    return Traits::decode_graph_rows(plan);
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_decode_probe(std::span<const SequenceHandle> members,
                                        const speculative::RoundRoute& route,
                                        std::span<const std::uint32_t> extents,
                                        std::span<const std::uint8_t> constrained,
                                        bool record_online_cost) {
    return start_decode_round(
        members, {.extents = extents, .route = &route, .record_online_cost = record_online_cost},
        constrained);
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_decode_extents(std::span<const SequenceHandle> members,
                                          std::span<const std::uint32_t> extents,
                                          std::span<const std::uint8_t> constrained) {
    return start_decode_round(members, {.extents = extents}, constrained);
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_decode_round(std::span<const SequenceHandle> members,
                                        speculative::DecodeRoundRequest selection,
                                        std::span<const std::uint8_t> constrained) {
    if (members.empty() || members.size() > shape.max_concurrency ||
        !selection.valid_membership(members.size()) ||
        (!constrained.empty() && constrained.size() != members.size()))
        throw std::logic_error("invalid decode members");
    for (auto h : members)
        if (sequence(h).computing) return {};
    auto reservation = executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    auto pending  = std::make_unique<ComputeTransaction>(ComputeTransaction::Kind::Ordinary,
                                                         directory);
    auto& tx      = *pending;
    bool prepared = false;
    try {
        tx.members.assign(members.begin(), members.end());
        const bool adaptive_length =
            shape.draft_tokens && selection.uses_adaptive_length(shape.length_policy);
        const bool measure_cost =
            shape.draft_tokens && (adaptive_length || selection.budgets.empty());
        std::vector<speculative::RoundMember> limits;
        std::vector<speculative::AdaptiveRowInput> adaptive;
        std::vector<std::uint32_t> frontiers;
        limits.reserve(members.size());
        if (adaptive_length) adaptive.reserve(members.size());
        if (measure_cost) frontiers.reserve(members.size());
        std::vector<speculative::RowGrowth> growth(members.size());
        const auto mark      = next_membership_mark();
        const bool use_graph = Traits::use_decode_graph(plan, selection);
        const auto path      = use_graph ? Traits::decode_path(plan) : ExecutionPath::Eager;
        const auto* routes   = use_graph ? plan.decode_routes.get() : nullptr;
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s      = sequence(members[b]);
            const auto f = s.continuation.metadata.main_frontier;
            if (s.phase != Phase::Active || !s.permit ||
                s.permit->kind != ExecutionUnitKind::Decode || f >= shape.max_context ||
                s.permitted_frontier < f + 1 || s.ledger.size() != f + 1 ||
                s.membership_mark == mark)
                throw std::logic_error("decode row is not executable");
            s.membership_mark      = mark;
            const auto room        = shape.max_context - f - 1;
            const bool can_propose = Traits::can_propose_speculative(*this, f, room, path);
            const auto hard =
                can_propose ? std::min({shape.draft_tokens, room, selection.draft_budget(b)}) : 0U;
            limits.push_back({Traits::placement_of(s.continuation.metadata).value, hard, hard});
            if (measure_cost) frontiers.push_back(f);
            if (adaptive_length) adaptive.push_back({limits.back(), f, &s.speculative_state});
            if (hard) {
                growth[b].text.emplace(directory.pool(0).histories(), s.histories[0].handle(), f,
                                       f + 1);
                if (Traits::has_backend_growth(*this))
                    growth[b].backend.emplace(directory.pool(1).histories(),
                                              s.histories[1].handle(),
                                              Traits::pool_frontier(s.continuation.metadata, 1),
                                              Traits::pool_end(f + 1, 1));
            }
        }
        speculative::grant_windows(directory, growth, limits);
        for (std::size_t b = 0; b < adaptive.size(); ++b) adaptive[b].member = limits[b];
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s         = sequence(members[b]);
            auto row        = Traits::build_work_row(*this, s, 1);
            row.constrained = !constrained.empty() && constrained[b];
            tx.rows.push_back(std::move(row));
        }
        auto batch_ctx   = Traits::plan_decode_batch(*this, tx.rows, use_graph,
                                                     use_graph ? selection.bucket_rows : 0U);
        const auto bshape = Traits::batch_shape_of(batch_ctx);
        tx.round         = selection.select(shape.length_policy, bshape, path, routes, cost_model,
                                            limits, adaptive, shape.max_context);
        if (!tx.round) return {};
        if (shape.draft_tokens) {
            tx.could_speculate.reserve(limits.size());
            for (const auto& row : limits) tx.could_speculate.push_back(row.granted_limit > 0);
        }
        if (measure_cost)
            tx.cost_query = speculative::CostQuery::from_plan(cost_model.config().backend,
                                                              *tx.round, frontiers,
                                                              shape.max_context);
        tx.record_online_cost = selection.record_online_cost;
        prepared              = true;
        const auto extents    = tx.round->verify_drafts();
        for (std::size_t b = 0; b < members.size(); ++b) growth[b].prepare(extents[b]);
        for (auto& row : growth) row.adopt();
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s = sequence(members[b]);
            prepare_write(s, s.continuation.metadata.main_frontier + 1 + extents[b], tx.context);
        }
        auto geometry =
            shape.draft_tokens
                ? std::make_shared<const SpeculativeExecutionGeometry>(tx.round->geometry(path))
                : nullptr;
        const bool is_speculative = tx.round->route().width > 1;
        if (is_speculative) tx.kind = ComputeTransaction::Kind::Speculative;
        auto work = Traits::make_decode_work(tx.rows, is_speculative, extents, std::move(batch_ctx),
                                             std::move(geometry), use_graph, selection);
        submit_compute(std::move(pending), std::move(*reservation), std::move(work));
        return tx.ticket;
    } catch (const std::exception& error) {
        if (prepared) executor->fail(error.what());
        throw;
    }
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_control(std::span<const SequenceHandle> members,
                                   std::span<const TokenId> tokens, std::uint32_t stride) {
    const auto limit = Traits::control_token_limit(model, plan);
    if (members.empty() || members.size() > shape.max_concurrency || !stride || stride > limit ||
        tokens.size() != members.size() * stride)
        throw std::logic_error("invalid forced control window");
    const auto mark = next_membership_mark();
    for (std::size_t b = 0; b < members.size(); ++b) {
        auto& s = sequence(members[b]);
        if (s.computing) return {};
        if (s.membership_mark == mark) throw std::logic_error("duplicate control member");
        s.membership_mark = mark;
        if (s.phase != Phase::Active || !s.permit ||
            s.permit->kind != ExecutionUnitKind::Control ||
            s.ledger.size() != s.continuation.metadata.main_frontier + 1 ||
            s.continuation.metadata.main_frontier + stride > s.permitted_frontier)
            throw std::logic_error("forced control row is not executable");
    }
    const auto pub = Traits::public_tokens(model, plan);
    for (const auto id : tokens)
        if (id < 0 || std::uint32_t(id) >= pub)
            throw std::invalid_argument("forced token is outside vocabulary");
    auto reservation = executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    auto pending = std::make_unique<ComputeTransaction>(ComputeTransaction::Kind::Control,
                                                        directory);
    auto& tx     = *pending;
    tx.members.assign(members.begin(), members.end());
    try {
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s = sequence(members[b]);
            prepare_write(s, s.continuation.metadata.main_frontier + stride, tx.context);
            auto row               = Traits::build_work_row(*this, s, 1);
            const auto forced      = tokens.subspan(b * stride, stride);
            row.control_last_token = forced.back();
            row.ids.insert(row.ids.end(), forced.begin(), forced.end() - 1);
            Traits::clear_control_row_extras(row);
            tx.rows.push_back(std::move(row));
        }
        auto work = Traits::make_control_work(tx.rows);
        submit_compute(std::move(pending), std::move(*reservation), std::move(work));
        return tx.ticket;
    } catch (const std::exception& error) {
        executor->fail(error.what());
        throw;
    }
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_zero_source(bool auto_retire, std::uint32_t domain_max_tokens,
                                       std::uint32_t rounds, std::uint32_t mtp_rounds,
                                       std::uint32_t mtp_max_tokens, std::uint32_t vocab_slot_cols,
                                       std::uint8_t vocab_mode) {
    if constexpr (!Traits::kSupportsZeroSource) {
        (void)auto_retire;
        (void)domain_max_tokens;
        (void)rounds;
        (void)mtp_rounds;
        (void)mtp_max_tokens;
        (void)vocab_slot_cols;
        (void)vocab_mode;
        throw std::logic_error(std::string(Traits::kModelName) +
                               " does not support distributed ZeroSource steps");
    } else {
        auto reservation = executor->try_reserve(runtime::FrameKind::Compute);
        if (!reservation) return {};
        try {
            auto work = Traits::make_zero_source_work(auto_retire, domain_max_tokens,
                                                      std::max<std::uint32_t>(1U, rounds),
                                                      mtp_rounds, mtp_max_tokens, vocab_slot_cols,
                                                      vocab_mode);
            const auto ticket = executor->submit(std::move(*reservation), std::move(work));
            zero_source_tickets.push_back(ticket);
            return ticket;
        } catch (const std::exception& error) {
            executor->fail(error.what());
            throw;
        }
    }
}

template <class Traits>
ResourceReservation SessionCore<Traits>::reserve_units(std::span<const ExecutionUnit> units) {
    if (directory.maintenance_pending())
        return {.assessment = {.status = context::ContextAvailability::Waiting}};
    struct Need {
        Sequence* s       = nullptr;
        std::uint32_t end = 0;
        std::array<std::uint32_t, 2> additional{};
        std::array<context::ContextDemandId, 2> targets{};
        std::array<context::RecordReservation, 2> prepared{};
    };
    std::vector<Need> needed;
    needed.reserve(units.size());
    ContextDemand demand;
    const auto mark = next_membership_mark();
    for (const auto& unit : units) {
        auto& s = sequence(unit.sequence);
        if ((unit.kind == ExecutionUnitKind::Prefill || unit.kind == ExecutionUnitKind::Replay) &&
            unit_end(s, unit.kind, unit.tokens) == s.continuation.metadata.main_frontier &&
            s.continuation.metadata.main_frontier < s.request->summary.prompt_tokens)
            return {.status = runtime::UnitReservationStatus::ExecutionUnavailable};
        if (s.membership_mark == mark)
            throw std::logic_error("execution reservation repeats a sequence");
        s.membership_mark = mark;
        Need need{&s, std::max(s.recovery_peak, unit_end(s, unit.kind, unit.tokens))};
        if (need.end > shape.max_context) throw std::out_of_range("execution exceeds context");
        for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
            const auto& histories = directory.pool(pool).histories();
            const auto history    = s.histories[pool].handle();
            const auto begin      = Traits::pool_frontier(s.continuation.metadata, pool);
            const auto end        = Traits::pool_end(need.end, pool);
            const auto pages      = histories.write_pages(history, begin, end);
            const auto held       = histories.reserved_growth_pages(history);
            need.additional[pool] = pages > held ? pages - held : 0;
            need.targets[pool]    = demand.add_growth(histories, history, need.additional[pool]);
        }
        needed.push_back(std::move(need));
    }
    auto result = directory.reserve(demand);
    if (!result || !result.reservation->ready()) return {.assessment = result.assessment};
    for (auto& need : needed) {
        for (std::uint32_t pool = 0; pool < pool_count(); ++pool) {
            need.prepared[pool] = result.reservation->take(need.targets[pool]);
            if (need.additional[pool]) {
                directory.pool(pool).histories().prepare_growth(need.s->histories[pool].handle(),
                                                                need.prepared[pool]);
            }
        }
    }
    for (std::size_t i = 0; i < units.size(); ++i) {
        auto& s = *needed[i].s;
        for (std::uint32_t pool = 0; pool < pool_count(); ++pool)
            if (needed[i].additional[pool])
                directory.pool(pool).histories().adopt_growth(s.histories[pool].handle(),
                                                              std::move(needed[i].prepared[pool]));
        s.permit             = units[i];
        s.permitted_frontier = needed[i].end;
    }
    return {.status = runtime::UnitReservationStatus::Granted, .assessment = result.assessment};
}

template <class Traits>
void SessionCore<Traits>::release_units(std::span<const SequenceHandle> handles) noexcept {
    try {
        for (const auto h : handles)
            if (valid(h) && !execution_pending(h)) settle(sequence(h));
    } catch (...) { std::terminate(); }
}

template <class Traits>
std::optional<runtime::ExecutionTicket>
SessionCore<Traits>::start_score(PreparedPrompt&& prompt, std::uint32_t first_target) {
    if (shape.purpose != EnginePurpose::CausalScoring)
        throw std::logic_error("not a causal scoring Session");
    if (any_compute_active() || operation || scoring || release_ticket || !releases.empty())
        return {};
    runtime::ResolvedExecutionOptions options;
    options.allow_prefix_reuse = false;
    auto base                  = plan_request(std::move(prompt), options);
    if (!first_target || first_target >= base.summary().prompt_tokens)
        throw std::invalid_argument("invalid scoring target range");
    auto next          = std::make_unique<Scoring>();
    next->first_target = first_target;
    next->logprobs.reserve(base.summary().prompt_tokens - first_target);
    scoring = std::move(next);
    try {
        if (!start_binding(base, {0}, {})) {
            scoring.reset();
            return {};
        }
        scoring->ticket = *operation->ticket;
        return scoring->ticket;
    } catch (...) {
        scoring.reset();
        throw;
    }
}

template <class Traits>
bool SessionCore<Traits>::submit_score() {
    if (!scoring || !scoring->sequence || any_compute_active())
        throw std::logic_error("scoring continuation is unavailable");
    auto& s          = sequence(*scoring->sequence);
    const auto begin = s.continuation.metadata.main_frontier;
    const auto total = s.request->summary.prompt_tokens;
    if (begin + 1 >= total) {
        if (scoring->logprobs.size() != total - scoring->first_target)
            throw std::logic_error("scoring result omitted targets");
        const auto lane = s.lane;
        clear(s);
        sequences[lane].reset();
        scoring->sequence.reset();
        scoring->finishing = true;
        submit_releases();
        return true;
    }
    const auto end   = window_end(s, begin, total - 1);
    auto reservation = executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return false;
    auto pending = std::make_unique<ComputeTransaction>(ComputeTransaction::Kind::Score, directory);
    auto& tx     = *pending;
    tx.members.push_back(handle(s));
    try {
        const ExecutionUnit unit{handle(s), ExecutionUnitKind::Prefill, end - begin};
        if (!reserve_units({&unit, 1}))
            throw std::logic_error("scoring working set cannot reserve its execution chain");
        prepare_write(s, end, tx.context);
        auto row         = Traits::build_work_row(*this, s, end - begin);
        const auto first = std::min(end, std::max(begin, scoring->first_target - 1));
        std::vector<TokenId> targets;
        s.ledger.copy(first + 1, end + 1, targets);
        tx.rows.push_back(row);
        auto work = Traits::make_score_work(*this, std::move(row), std::move(targets),
                                            first - begin, tx.rows);
        submit_compute(std::move(pending), std::move(*reservation), std::move(work));
        return true;
    } catch (const std::exception& error) {
        executor->fail(error.what());
        throw;
    }
}

template <class Traits>
void SessionCore<Traits>::finish_score(runtime::ExecutionTicket ticket, ScoreResult result) {
    auto* tx_ptr = find_compute(ticket);
    if (!tx_ptr || !scoring || tx_ptr->kind != ComputeTransaction::Kind::Score ||
        tx_ptr->rows.size() != 1 || result.processed != tx_ptr->rows[0].ids.size())
        throw std::logic_error(std::string("invalid ") + Traits::kModelName + " score result");
    auto& tx         = *tx_ptr;
    auto& s          = sequence(tx.members[0]);
    const auto begin = tx.rows[0].main_frontier;
    const auto end   = begin + result.processed;
    const auto first = std::min(end, std::max(begin, scoring->first_target - 1));
    if (result.logprobs.size() != end - first)
        throw std::logic_error("score result has the wrong target extent");
    if (result.logprobs.size() > scoring->logprobs.capacity() - scoring->logprobs.size())
        throw std::logic_error("score result exceeds its prepared target capacity");
    tx.completion = std::make_unique<context::ContextTransaction>(directory);
    const auto completed =
        prepare_commit(s, tx.rows[0], tx.rows[0].ids, false, *tx.completion);
    tx.completion->prepare_actions();
    Commit commit;
    commit.rows.push_back({member(s), tx.rows[0].states, result.processed});
    commit.actions = actions(*tx.completion);
    (void)executor->commit(tx.ticket, std::move(commit));
    tx.completion->mark_submitted();
    tx.completion->adopt();
    adopt_commit(s, completed, result.processed != 0, false);
    scoring->logprobs.insert(scoring->logprobs.end(), result.logprobs.begin(),
                             result.logprobs.end());
    tx.committed = true;
}

} // namespace ninfer::models::session
