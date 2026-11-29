#pragma once

namespace ninfer::runtime {

template <class Instance>
void EngineCore<Instance>::commit_pending(PendingBatch&& pending, ComputeFlight flight) {
    const auto slot = flight.ticket.frame.index;
    if (slot >= retiring_flights_.size() || retiring_flights_[slot])
        throw std::logic_error("another model commit is still retiring");
    EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
    const auto lane_indices     = std::span<const std::uint32_t>(flight.lanes);
    const bool decode_round     = flight.kind == UnitKind::Decode;
    const std::size_t row_count = flight.requests.size();
    for (const auto& request : flight.requests)
        request->pending_execution = pending.execution_sample();
    if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
        (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
        pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
        (void)instance_.session->discard(std::move(pending));
        throw std::logic_error("pending batch returned an invalid ragged layout");
    }

    auto decisions = std::span(commit_decisions_).first(row_count);
    auto preview   = std::span(commit_preview_).first(row_count);
    auto sampled   = std::span(row_flags_).first(row_count);
    std::fill(decisions.begin(), decisions.end(), CommitDecision{});
    std::fill(preview.begin(), preview.end(), CommitPreview{});
    bool generated_staged         = false;
    const auto rollback_generated = [&]() {
        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request = flight.requests[row];
            if (request != nullptr) { request->output.discard_preview(); }
            if (generated_staged && request != nullptr &&
                request->generated.size() >= preview[row].generated_size) {
                request->generated.resize(preview[row].generated_size);
            }
        }
        generated_staged = false;
    };
    try {
        for (std::size_t row = 0; row < row_count; ++row) {
            const std::uint32_t lane = lane_indices[row];
            const auto& request      = flight.requests[row];
            if (request == nullptr || !request->sequence || !request->lane ||
                request->lane->value != lane || !request->budget ||
                request->sequence != flight.sequences[row] ||
                request->residency != flight.residencies[row]) {
                throw std::logic_error("pending row has no active Engine request");
            }
            if (decode_round) { ++request->host_timing.decode_rounds; }
            sampled[row] = pending.row_sampled(row);
            preview[row].cancelled =
                flight.cancelled[row] ||
                (!decode_round && request->cancelled.load(std::memory_order_acquire));
            preview[row].failed =
                sampled[row] && !preview[row].cancelled && pending.constraint_failed(row);
            const std::int32_t raw_count =
                pending.row_counts().empty() ? 1 : pending.row_counts()[row];
            if (raw_count < 0 || raw_count > static_cast<std::int32_t>(pending.row_stride()) ||
                sampled[row] != (raw_count != 0) || (decode_round && !sampled[row])) {
                throw std::logic_error("pending row has an invalid licensed extent");
            }
            const std::uint32_t count   = static_cast<std::uint32_t>(raw_count);
            const auto row_tokens       = pending.tokens().subspan(row * pending.row_stride(),
                                                                   static_cast<std::size_t>(count));
            preview[row].generated_size = request->generated.size();
            if (preview[row].failed) {
                decisions[row] = CommitDecision{.terminal = true, .failed = true};
                continue;
            }
            if (preview[row].cancelled) {
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                decisions[row] = CommitDecision{
                    .accepted_tokens = 0,
                    .terminal        = true,
                    .cancelled       = true,
                };
                preview[row].reason = FinishReason::Cancelled;
                continue;
            }
            if (!sampled[row]) continue;
            const OutputDecision decision = request->output.preview_model(
                row_tokens, request->budget->remaining(), request->budget->limit_reason());
            if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                (!decision.finished() && decision.accepted_tokens != count) ||
                (decision.finished() && decision.continuation != ContinuationAction::Decode)) {
                throw std::logic_error("output policy returned an invalid licensed prefix");
            }
            decisions[row] = CommitDecision{
                .accepted_tokens = decision.accepted_tokens,
                .terminal        = decision.finished(),
                .cancelled       = false,
            };
            preview[row].reason       = decision.finish_reason;
            preview[row].continuation = decision.continuation;
        }
        generated_staged = true;
        for (std::size_t row = 0; row < row_count; ++row) {
            const std::uint32_t accepted = decisions[row].accepted_tokens;
            if (accepted == 0) { continue; }
            const auto& request = flight.requests[row];
            if (request->generated.size() > request->generated.capacity() ||
                accepted > request->generated.capacity() - request->generated.size()) {
                throw std::logic_error("admission did not reserve generated-token capacity");
            }
            const auto first =
                pending.tokens().begin() + static_cast<std::ptrdiff_t>(row * pending.row_stride());
            request->generated.insert(request->generated.end(), first,
                                      first + static_cast<std::ptrdiff_t>(accepted));
        }
    } catch (...) {
        const std::exception_ptr error = std::current_exception();
        rollback_generated();
        const auto discarded = instance_.session->discard(std::move(pending));
        if (discarded.status != ConsumeStatus::Consumed) {
            throw std::logic_error("failed pending batch could not be discarded");
        }
        std::rethrow_exception(error);
    }

    std::optional<typename ModelContract::CommitResult> committed_storage;
    try {
        phase.pause_range();
        ExecutionCallScope program_call(*this);
        auto committed = instance_.session->commit(std::move(pending), decisions);
        program_call.finish();
        committed_storage.emplace(std::move(committed));
        phase.resume_range();
    } catch (...) {
        rollback_generated();
        throw;
    }
    generated_staged = false;
    auto& committed  = *committed_storage;
    if (committed.rows.size() != row_count) {
        throw std::logic_error("Runtime commit result is not row aligned");
    }
    for (std::size_t row = 0; row < row_count; ++row) {
        const CommitDisposition expected = preview[row].failed ? CommitDisposition::FailedReleased
                                           : preview[row].cancelled
                                               ? CommitDisposition::CancelledReleased
                                           : decisions[row].terminal ? CommitDisposition::Finishable
                                                                     : CommitDisposition::Active;
        if (committed.rows[row].disposition != expected) {
            throw std::logic_error("Runtime commit row disposition is invalid");
        }
        if (committed.rows[row].capture_ready &&
            (decode_round || expected != CommitDisposition::Active)) {
            throw std::logic_error("Runtime exposed a capture outside a committed Begin row");
        }
    }
    for (std::size_t row = 0; row < row_count; ++row) {
        const auto& request  = flight.requests[row];
        auto& observed       = request->speculative_stats;
        const auto& counters = committed.rows[row].speculative;
        cumulative_stats_.speculative_rounds += counters.rounds - observed.rounds;
        cumulative_stats_.speculative_proposed_tokens +=
            counters.proposed_tokens - observed.proposed_tokens;
        cumulative_stats_.speculative_draft_tokens +=
            counters.drafted_tokens - observed.drafted_tokens;
        cumulative_stats_.speculative_accepted_tokens +=
            counters.accepted_tokens - observed.accepted_tokens;
        cumulative_stats_.speculative_bypass_steps += counters.bypass_steps - observed.bypass_steps;
        cumulative_stats_.speculative_fallback_steps +=
            counters.fallback_steps - observed.fallback_steps;
        cumulative_stats_.speculative_committed_draft_tokens +=
            counters.committed_draft_tokens - observed.committed_draft_tokens;
        for (std::size_t i = 0; i < counters.attempted_per_position.size(); ++i) {
            cumulative_stats_.speculative_attempted_per_position.at(i) +=
                counters.attempted_per_position[i] - observed.attempted_per_position.at(i);
            cumulative_stats_.speculative_accepted_per_position.at(i) +=
                counters.accepted_per_position[i] - observed.accepted_per_position.at(i);
            observed.attempted_per_position[i] = counters.attempted_per_position[i];
            observed.accepted_per_position[i]  = counters.accepted_per_position[i];
        }
        observed.rounds                 = counters.rounds;
        observed.proposed_tokens        = counters.proposed_tokens;
        observed.drafted_tokens         = counters.drafted_tokens;
        observed.accepted_tokens        = counters.accepted_tokens;
        observed.bypass_steps           = counters.bypass_steps;
        observed.fallback_steps         = counters.fallback_steps;
        observed.committed_draft_tokens = counters.committed_draft_tokens;
        if (preview[row].cancelled || preview[row].failed) {
            request->speculative_stats = std::move(committed.rows[row].speculative);
        }
    }

    if (decode_round) {
        for (std::size_t row = 0; row < row_count; ++row) {
            if (!preview[row].cancelled) {
                cumulative_stats_.committed_decode_tokens += decisions[row].accepted_tokens;
                flight.requests[row]->committed_decode_tokens += decisions[row].accepted_tokens;
            }
        }
    }

    for (std::size_t row = 0; row < row_count; ++row) {
        const std::uint32_t lane     = lane_indices[row];
        const auto& request          = flight.requests[row];
        const std::uint32_t accepted = decisions[row].accepted_tokens;
        if (!decode_round && flight.progressed[row] && !preview[row].cancelled)
            publish_prompt_progress(request);
        if (preview[row].failed) {
            request->terminal_error     = std::make_exception_ptr(RequestError(
                RequestErrorKind::ConstraintDeadEnd, "grammar has no valid next token"));
            request->consumed_by_commit = true;
            request->model_state        = EngineRequestState::ModelFinished;
            continue;
        }
        if (!preview[row].cancelled) {
            if (sampled[row]) {
                flight.progressed[row] |= accepted != 0;
                request->budget->commit(accepted);
            }
            set_placement_load(*request, request->placement,
                               instance_.session->load_tokens(*request->sequence));
        }
        request->consumed_by_commit = preview[row].cancelled;
        update_recovery(request, preview[row].cancelled);
        if (!sampled[row] && !preview[row].cancelled) {
            if (committed.rows[row].capture_ready ||
                (!request->cancelled.load(std::memory_order_acquire) &&
                 instance_.session->retry_capture(*request->sequence))) {
                reserve_active_capture(request, EngineRequestState::Prefill);
            }
            if (!request->capture_pending) request->model_state = EngineRequestState::Prefill;
            continue;
        }
        auto published = request->output.commit_preview();
        auto timing    = record_committed_output(request, accepted);
        append_output(request, std::move(published), std::move(timing), &phase);
        if (request->output.output_error()) {
            if (committed.rows[row].capture_ready) {
                instance_.session->skip_capture(*request->sequence);
                committed.rows[row].capture_ready = false;
            }
            if (fail_output(request, lane)) continue;
        }
        if (!decode_round && !decisions[row].terminal && !committed.rows[row].capture_ready &&
            instance_.session->retry_capture(*request->sequence)) {
            committed.rows[row].capture_ready = true;
        }
        if (decisions[row].terminal) {
            request->model_state     = EngineRequestState::ModelFinished;
            request->terminal_reason = preview[row].reason;
        } else if (committed.rows[row].capture_ready) {
            if (!request->is_prefilling()) {
                throw std::logic_error("prompt-frontier capture lost its prefill owner");
            }
            const EngineRequestState post_capture_state =
                preview[row].continuation == ContinuationAction::ApplyTargetControl
                    ? EngineRequestState::ControlReady
                    : EngineRequestState::DecodeReady;
            reserve_active_capture(request, post_capture_state);
            committed.rows[row].capture_ready = false;
            if (!request->capture_pending) {
                request->model_state =
                    preview[row].continuation == ContinuationAction::ApplyTargetControl
                        ? EngineRequestState::ControlReady
                        : EngineRequestState::DecodeReady;
            }
        } else {
            request->model_state =
                preview[row].continuation == ContinuationAction::ApplyTargetControl
                    ? EngineRequestState::ControlReady
                    : EngineRequestState::DecodeReady;
        }
    }
    phase.finish();
    record_service(flight);
    retiring_flights_.at(flight.ticket.frame.index).emplace(std::move(flight));
}

template <class Instance>
void EngineCore<Instance>::resolve_prefill_progress(
    typename ModelContract::PrefillProgress&& progress, ComputeFlight flight) {
    EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
    if (progress.rows.size() != flight.requests.size() ||
        (progress.pending && progress.pending->row_count() != progress.rows.size())) {
        throw std::logic_error("prefill progress changed its frozen membership");
    }
    for (std::size_t row = 0; row < flight.requests.size(); ++row) {
        const auto& request = flight.requests[row];
        const auto& step    = progress.rows[row];
        ++request->host_timing.prefill_units;
        cumulative_stats_.computed_prefill_tokens += step.processed_prompt_tokens;
        if (!request->admitted_begin) {
            throw std::logic_error("prefill progress has no committed admission summary");
        }
        const auto& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens) {
            throw std::logic_error("admitted prefix exceeds its prompt");
        }
        const auto suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
        if (request->computed_prompt_tokens > suffix_tokens ||
            step.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
            throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
        }
        const auto computed_begin = begin.reused_prompt_tokens + request->computed_prompt_tokens;
        const auto computed_end   = computed_begin + step.processed_prompt_tokens;
        request->computed_prompt_tokens += step.processed_prompt_tokens;
        flight.progressed[row] = step.processed_prompt_tokens != 0;
        const bool cancelled   = request->cancelled.load(std::memory_order_acquire);
        if (!cancelled) {
            resources_.observe_committed(*request->base_plan, request->id, computed_begin,
                                         computed_end,
                                         instance_.session->capture_frontiers(
                                             *request->sequence, computed_begin, computed_end),
                                         request->continuation_owner);
        }
        if (flight.progressed[row]) {
            request->last_progress = Clock::now();
            if (!progress.pending) publish_prompt_progress(request);
        }
        if (step.complete != (progress.pending && progress.pending->row_sampled(row))) {
            throw std::logic_error("prefill completion differs from its sampled rows");
        }
        if (step.complete) {
            if (request->computed_prompt_tokens != suffix_tokens || step.summary != begin) {
                throw std::logic_error("completed prefill differs from committed admission");
            }
        } else if (!progress.pending) {
            if (step.capture_ready ||
                (!cancelled && instance_.session->retry_capture(*request->sequence))) {
                reserve_active_capture(request, EngineRequestState::Prefill);
            }
            update_recovery(request);
        }
    }
    if (progress.pending) {
        phase.finish();
        commit_pending(std::move(*progress.pending), std::move(flight));
    } else {
        record_service(flight);
    }
}

template <class Instance>
[[nodiscard]] typename EngineCore<Instance>::ComputeFlight
EngineCore<Instance>::freeze_members(std::span<const std::uint32_t> lanes, UnitKind kind) const {
    ComputeFlight flight;
    flight.kind = kind;
    flight.requests.reserve(lanes.size());
    flight.sequences.reserve(lanes.size());
    flight.residencies.reserve(lanes.size());
    flight.lanes.assign(lanes.begin(), lanes.end());
    flight.cancelled.reserve(lanes.size());
    flight.progressed.resize(lanes.size());
    for (const auto lane : lanes) {
        const auto& request = slots_.at(lane);
        if (!request || !request->sequence || !request->residency || !request->lane ||
            request->lane->value != lane) {
            throw std::logic_error("execution membership has no resident request");
        }
        flight.requests.push_back(request);
        flight.sequences.push_back(*request->sequence);
        flight.residencies.push_back(*request->residency);
        flight.cancelled.push_back(request->cancelled.load(std::memory_order_acquire));
    }
    return flight;
}

template <class Instance>
[[nodiscard]] bool EngineCore<Instance>::start_prefill(const PrefillMembership& membership,
                                                       std::uint32_t domain_max_tokens) {
    auto flight = freeze_members(membership.lanes,
                                 membership.is_replay ? UnitKind::Replay : UnitKind::Prefill);
    ExecutionCallScope call(*this);
    const auto ticket = [&]() {
        if (membership.is_replay)
            return instance_.session->start_replay(flight.sequences.front());
        if constexpr (requires {
                          instance_.session->start_prefill(flight.sequences, membership.grants,
                                                           domain_max_tokens);
                      }) {
            return instance_.session->start_prefill(flight.sequences, membership.grants,
                                                    domain_max_tokens);
        } else {
            (void)domain_max_tokens;
            return instance_.session->start_prefill(flight.sequences, membership.grants);
        }
    }();
    call.finish();
    if (!ticket) return false;
    flight.ticket = *ticket;
    for (const auto& member : flight.requests) member->execution_in_flight = true;
    for (const auto lane : flight.lanes) reserved_units_[lane].reset();
    scheduler_.prefill_executed(flight.lanes.front(), max_concurrency_);
    prefill_coalesce_waits_ = 0;
    last_coalesced_request_ = 0;
    if (host_hooks_.wall_tracker) {
        flight.wall_guard = ExecutionWallGuard(
            host_hooks_.wall_tracker,
            membership.is_replay ? ExecutionKind::Replay : ExecutionKind::Prefill);
    }
    active_flights_.at(flight.ticket.frame.index).emplace(std::move(flight));
    return true;
}

template <class Instance>
[[nodiscard]] bool EngineCore<Instance>::start_decode(const RoundMembership& membership,
                                                      bool force_eager, std::uint32_t bucket_rows,
                                                      std::uint32_t domain_max_tokens) {
    auto flight      = freeze_members(membership.lane_span(), UnitKind::Decode);
    auto constrained = std::span(row_flags_).first(flight.requests.size());
    for (std::size_t row = 0; row < flight.requests.size(); ++row) {
        constrained[row] = flight.requests[row]->output.constrained();
    }
    ExecutionCallScope call(*this);
    const auto ticket = [&]() {
        if constexpr (requires {
                          instance_.session->start_decode(
                              flight.sequences, membership.budget_span(), constrained, force_eager,
                              bucket_rows, domain_max_tokens);
                      }) {
            return instance_.session->start_decode(flight.sequences, membership.budget_span(),
                                                   constrained, force_eager, bucket_rows,
                                                   domain_max_tokens);
        } else {
            return instance_.session->start_decode(flight.sequences, membership.budget_span(),
                                                   constrained);
        }
    }();
    call.finish();
    if (!ticket) return false;
    flight.ticket = *ticket;
    for (const auto lane : flight.lanes) reserved_units_[lane].reset();
    for (const auto& member : flight.requests) member->execution_in_flight = true;
    if (host_hooks_.wall_tracker) {
        flight.wall_guard = ExecutionWallGuard(host_hooks_.wall_tracker, ExecutionKind::Decode);
    }
    active_flights_.at(flight.ticket.frame.index).emplace(std::move(flight));
    return true;
}

template <class Instance>
void EngineCore<Instance>::discard_control_preview(const ComputeFlight& flight) noexcept {
    for (std::size_t row = 0; row < flight.requests.size(); ++row) {
        const auto& request = flight.requests[row];
        request->output.discard_preview();
        if (row < flight.generated_sizes.size()) {
            request->generated.resize(flight.generated_sizes[row]);
        }
    }
}

template <class Instance>
[[nodiscard]] bool EngineCore<Instance>::start_control(const ControlMembership& membership) {
    if (membership.empty() || membership.row_stride == 0 ||
        membership.tokens.size() != membership.size() * membership.row_stride) {
        throw std::logic_error("thinking control membership is invalid");
    }
    auto flight           = freeze_members(membership.lane_span(), UnitKind::Control);
    flight.control_tokens = membership.tokens;
    flight.control_stride = membership.row_stride;
    flight.generated_sizes.reserve(flight.requests.size());
    for (const auto& request : flight.requests) {
        flight.generated_sizes.push_back(request->generated.size());
    }
    try {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        for (std::size_t row = 0; row < flight.requests.size(); ++row) {
            const auto& request = flight.requests[row];
            const auto tokens   = std::span<const TokenId>(flight.control_tokens)
                                    .subspan(row * flight.control_stride, flight.control_stride);
            const auto decision =
                request->output.preview_control(tokens, request->budget->remaining());
            if (decision.accepted_tokens != flight.control_stride || decision.finished() ||
                decision.continuation != ContinuationAction::Decode) {
                throw std::logic_error("target control preview returned an invalid decision");
            }
            if (tokens.size() > request->generated.capacity() - request->generated.size()) {
                throw std::logic_error("admission did not reserve control token capacity");
            }
            request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
        }
        phase.finish();
        ExecutionCallScope call(*this);
        const auto ticket = instance_.session->start_control(
            flight.sequences, flight.control_tokens, flight.control_stride);
        call.finish();
        if (!ticket) {
            discard_control_preview(flight);
            return false;
        }
        flight.ticket = *ticket;
    } catch (...) {
        discard_control_preview(flight);
        throw;
    }
    for (const auto lane : flight.lanes) {
        reserved_units_[lane].reset();
        control_executed_[lane] = true;
    }
    for (const auto& member : flight.requests) member->execution_in_flight = true;
    if (host_hooks_.wall_tracker) {
        flight.wall_guard = ExecutionWallGuard(host_hooks_.wall_tracker, ExecutionKind::Control);
    }
    active_flights_.at(flight.ticket.frame.index).emplace(std::move(flight));
    return true;
}

template <class Instance>
void EngineCore<Instance>::resolve_control(ComputeFlight& flight) {
    EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
    cumulative_stats_.committed_decode_tokens += flight.requests.size() * flight.control_stride;
    cumulative_stats_.injected_control_tokens += flight.requests.size() * flight.control_stride;
    for (std::size_t row = 0; row < flight.requests.size(); ++row) {
        const auto& request = flight.requests[row];
        ++request->host_timing.control_units;
        request->committed_decode_tokens += flight.control_stride;
        request->injected_control_tokens += flight.control_stride;
        request->budget->commit(flight.control_stride);
        flight.progressed[row] = flight.control_stride != 0;
        set_placement_load(*request, request->placement,
                           instance_.session->load_tokens(*request->sequence));
        auto timing = record_committed_output(request, flight.control_stride);
        append_output(request, request->output.commit_preview(), std::move(timing), &phase);
        if (fail_output(request, flight.lanes[row])) continue;
        update_recovery(request);
        request->model_state = EngineRequestState::DecodeReady;
    }
    record_service(flight);
}

template <class Instance>
void EngineCore<Instance>::supply_decision(ExecutionTicket ticket,
                                           const DecisionRequest& decision) {
    auto* active = find_active_flight(ticket);
    if (!active || decision.vocabulary == 0) {
        throw std::logic_error("decision input does not belong to an active execution");
    }
    DecisionInput input;
    input.stage = decision.stage;
    input.rows.reserve(decision.rows.size());
    auto seen = std::span(row_flags_).first(active->requests.size());
    std::fill(seen.begin(), seen.end(), 0);
    const std::size_t words_per_position = (std::size_t(decision.vocabulary) + 31) / 32;
    for (const auto& row : decision.rows) {
        if (row.member >= active->requests.size() || seen[row.member]) {
            throw std::logic_error("decision request has invalid compact membership");
        }
        seen[row.member]    = true;
        const auto& request = active->requests[row.member];
        if (!request->output.constrained()) {
            throw std::logic_error("decision requested a mask for an unconstrained row");
        }
        auto& result     = input.rows.emplace_back();
        result.member    = row.member;
        result.positions = static_cast<std::uint32_t>(row.drafts.size() + 1);
        result.words.resize(words_per_position * result.positions);
        result.dead_positions = request->output.grammar_masks(row.drafts, result.words);
    }
    ExecutionCallScope call(*this);
    instance_.session->supply(ticket, std::move(input));
    call.finish();
}

template <class Instance>
void EngineCore<Instance>::record_decision_upload(const DecisionConsumed& consumed) {
    auto* active = find_active_flight(consumed.ticket);
    if (!active) {
        throw std::logic_error("decision upload does not belong to an active execution");
    }
    for (const auto& row : consumed.rows) {
        if (row.member >= active->requests.size()) {
            throw std::logic_error("decision upload has invalid compact membership");
        }
        active->requests[row.member]->output.constraint_uploaded(row.bytes);
    }
}

template <class Instance>
[[nodiscard]] bool EngineCore<Instance>::poll_execution(HostPhaseMeasurement& boundary) {
    const bool context_was_pending = instance_.session->has_context_operation();
    const auto owner               = materializing_ ? materializing_->request : context_owner_;
    if (owner && owner->cancelled.load(std::memory_order_acquire) &&
        instance_.session->has_context_operation()) {
        instance_.session->cancel_context();
    }
    bool progressed = false;
    for (;;) {
        ExecutionCallScope call(*this, CoordinatorCall::Poll);
        auto event = instance_.session->poll();
        call.finish();
        if (!event) break;
        progressed = true;
        if (auto* decision = std::get_if<DecisionRequest>(&event->result)) {
            supply_decision(event->ticket, *decision);
            continue;
        }
        if (const auto* consumed = std::get_if<DecisionConsumed>(&event->result)) {
            record_decision_upload(*consumed);
            continue;
        }
        if (auto* context = std::get_if<typename ModelContract::ContextProgress>(&event->result)) {
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            const auto previous_work = active_exposure_set();
            set_host_work_class(HostWorkClass::Control);
            boundary = begin_host_phase();
            resolve_context_progress(std::move(*context), boundary);
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            restore_host_work_class(*previous_work);
            boundary = begin_host_phase();
            continue;
        }
        if (const auto* complete = std::get_if<ExecutionComplete>(&event->result)) {
            const auto slot     = event->ticket.frame.index;
            auto* retiring_slot = find_retiring_flight(event->ticket);
            auto* flight        = retiring_slot ? retiring_slot : find_active_flight(event->ticket);
            if (!flight) {
                // Lightweight auto-retire ZeroSource service steps have no ComputeFlight rows.
                if (complete->row_count == 0 && event->members.empty()) continue;
                throw std::logic_error("execution completion has no matching flight");
            }
            if (flight->sequences != event->members ||
                complete->row_count != flight->requests.size())
                throw std::logic_error("execution completion changed its frozen membership");
            if (flight->requests.empty()) {
                if (retiring_slot) retiring_flights_.at(slot).reset();
                else active_flights_.at(slot).reset();
                continue;
            }
            const auto kind = static_cast<std::size_t>(complete->sample.work.kind);
            for (const auto& request : flight->requests) {
                request->executions[kind].observe(complete->sample.latency);
                if (complete->sample.work.kind == ExecutionKind::Decode)
                    request->decode_by_batch[flight->requests.size()].observe(
                        complete->sample.latency);
                accumulate_gpu(request->max_rank_gpu, complete->sample.max_rank_gpu);
                request->pending_execution.reset();
                request->execution_in_flight = false;
            }
            flight->retired_ns = complete->sample.latency.total_ns;
            record_service(*flight);
            if (retiring_slot) retiring_flights_.at(slot).reset();
            continue;
        }
        const auto slot = event->ticket.frame.index;
        if (slot >= active_flights_.size() || !active_flights_[slot] ||
            active_flights_[slot]->ticket != event->ticket ||
            active_flights_[slot]->sequences != event->members) {
            throw std::logic_error("execution result changed its frozen membership");
        }
        auto flight = std::move(*active_flights_[slot]);
        active_flights_[slot].reset();
        set_host_work_class(flight.kind == UnitKind::Decode    ? HostWorkClass::Decode
                            : flight.kind == UnitKind::Control ? HostWorkClass::Control
                                                               : HostWorkClass::Prefill,
                            flight.kind == UnitKind::Decode
                                ? std::span<const std::uint32_t>(flight.lanes)
                                : std::span<const std::uint32_t>{});
        if (auto* pending = std::get_if<PendingBatch>(&event->result)) {
            commit_pending(std::move(*pending), std::move(flight));
        } else if (auto* prefill =
                       std::get_if<typename ModelContract::PrefillProgress>(&event->result)) {
            resolve_prefill_progress(std::move(*prefill), std::move(flight));
        } else if (auto* replay =
                       std::get_if<typename ModelContract::ReplayProgress>(&event->result)) {
            const auto& request = flight.requests.front();
            if (!request->recovery) throw std::logic_error("replay progress has no restoration");
            request->recovery->frontier = replay->frontier;
            if (replay->processed_tokens) request->last_progress = Clock::now();
            request->replayed_tokens += replay->processed_tokens;
            cumulative_stats_.replayed_tokens += replay->processed_tokens;
            if (replay->capture_ready) reserve_active_capture(request, EngineRequestState::Replay);
            if (replay->complete) {
                ++cumulative_stats_.replay_restores;
                ++request->replay_restores;
                request->model_state = request->resume_phase;
                observe_scheduling(request, GenerationSchedulingTransition::ReplayComplete);
            }
            update_recovery(request);
        } else if (std::holds_alternative<typename ModelContract::ControlComplete>(event->result)) {
            resolve_control(flight);
        } else {
            throw std::logic_error("generation Session emitted a scoring result");
        }
    }
    if (context_was_pending && !instance_.session->has_context_operation()) {
        request_admission_check();
        progressed = true;
    }
    return progressed;
}

template <class Instance>
[[nodiscard]] bool EngineCore<Instance>::execution_outstanding() const noexcept {
    return active_flight_count() != 0 || retiring_flight_count() != 0 ||
           instance_.session->has_context_operation() || instance_.executor->has_pending_work();
}

template <class Instance>
bool EngineCore<Instance>::compute_pending() const noexcept {
    if (active_flight_count() != 0 || retiring_flight_count() != 0) return true;
    return std::any_of(slots_.begin(), slots_.end(), [&](const auto& request) {
        return request && request->sequence &&
               instance_.session->execution_pending(*request->sequence);
    });
}

template <class Instance>
void EngineCore<Instance>::record_service(ComputeFlight& flight) noexcept {
    if (!flight.retired_ns || flight.service_accounted) return;
    if (flight.kind == UnitKind::Replay) {
        for (const auto& request : flight.requests)
            scheduler_.recovery_work(request->id, *flight.retired_ns);
        flight.service_accounted = true;
        return;
    }
    bool progressed = false;
    for (std::size_t row = 0; row < flight.requests.size(); ++row) {
        if (!flight.progressed[row]) continue;
        scheduler_.served(flight.requests[row]->id, *flight.retired_ns);
        progressed = true;
    }
    flight.service_accounted = progressed;
}

template <class Instance>
void EngineCore<Instance>::log_worker_failure(std::exception_ptr error) const noexcept {
    // Preserve the first cause before cleanup mutates membership or drains the executor.
    // Do not depend on a product-specific logger, or throw from the failure handler.
    const auto report = [&](const char* reason) {
        std::fprintf(stderr,
                     "NInfer worker failed: %s | cycle=%u progress_owner=%llu paused=%zu "
                     "context=%d compute=%u retiring=%u\n",
                     reason, static_cast<unsigned>(cycle_step_),
                     static_cast<unsigned long long>(scheduler_.progress_owner().value_or(0)),
                     paused_.size(), instance_.session->has_context_operation(),
                     active_flight_count(), retiring_flight_count());
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request)
                std::fprintf(stderr, "  request=%llu lane=%u state=%u recovery=%d\n",
                             static_cast<unsigned long long>(request->id), lane,
                             static_cast<unsigned>(request->model_state),
                             request->recovery_pending);
        }
    };
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& cause) { report(cause.what()); } catch (...) {
        report("non-standard exception");
    }
}

template <class Instance>
void EngineCore<Instance>::fail_all(std::exception_ptr error) noexcept {
    std::deque<std::shared_ptr<Request>> pending;
    std::unique_ptr<MeasurementRequest> measurement;
    {
        std::lock_guard lock(queue_mutex_);
        failed_ = true;
        try {
            if (error) std::rethrow_exception(error);
        } catch (const std::exception& cause) {
            if (failure_reason_.empty()) failure_reason_ = cause.what();
        } catch (...) {
            if (failure_reason_.empty()) failure_reason_ = "non-standard exception";
        }
        pending.swap(pending_);
        measurement = std::move(measurement_);
    }
    finish_completion_exposure();
    scheduler_ = Scheduling{};
    const std::shared_ptr<Request> materializing_request =
        materializing_ ? materializing_->request : nullptr;
    // Native retires all transfer readers before any external checkpoint owner is destroyed.
    instance_.session->fail_all_cleanup();
    for (auto& flight : active_flights_) {
        if (!flight) continue;
        if (flight->kind == UnitKind::Control) discard_control_preview(*flight);
        for (const auto& request : flight->requests) request->execution_in_flight = false;
        flight.reset();
    }
    for (auto& flight : retiring_flights_) {
        if (!flight) continue;
        for (const auto& request : flight->requests) request->execution_in_flight = false;
        flight.reset();
    }
    cycle_step_ = CycleStep::Boundary;
    materializing_.reset();
    admission_decision_.reset();
    for (auto& decision : capture_decisions_) { decision.reset(); }
    for (auto& decision : execution_decisions_) { decision.reset(); }
    for (auto& unit : reserved_units_) { unit.reset(); }
    context_owner_.reset();
    std::vector<std::shared_ptr<Request>> paused;
    paused.swap(paused_);
    const auto residents = slots_;
    const auto release   = [&](const std::shared_ptr<Request>& request) {
        if (!request) return;
        auto& completed = retain_completion(request);
        if (completed.ready) return;
        if (prepare_completion(request)) {
            record_completion(request, FinishReason::None, true);
            release_request(request);
        }
        completed.error = error;
        completed.ready = true;
    };
    for (const auto& request : paused) { release(request); }
    for (const auto& request : residents) { release(request); }
    release(materializing_request);
    for (const auto& request : pending) { release(request); }
    for (std::size_t i = 0; i < pending_completions_.size(); ++i)
        release(pending_completions_[i].request);
    resources_.release_all(*instance_.session);
    publish_runtime_stats();
    for (auto& completed : pending_completions_) {
        publish_completion(completed.request, std::move(completed.result),
                           std::move(completed.error));
        completed.request->completion_index.reset();
    }
    pending_completions_.clear();
    if (measurement) measurement->completion.set_exception(error);
    queue_cv_.notify_all();
}

template <class Instance>
void EngineCore<Instance>::emit_host_telemetry() {
    if (!host_hooks_.on_telemetry) return;
    ReplicaLoadTelemetry load;
    for (const auto& req : slots_) {
        if (!req) continue;
        ++load.active_requests;
        if (req->is_prefilling() && req->admitted_begin) {
            const auto suffix = req->admitted_begin->prompt_tokens -
                                req->admitted_begin->reused_prompt_tokens;
            if (suffix > req->computed_prompt_tokens)
                load.queued_prefill_tokens += suffix - req->computed_prompt_tokens;
        }
    }
    load.paused_waiting_restore = static_cast<std::uint32_t>(paused_.size());
    const auto usage            = instance_.session->physical_usage();
    std::uint64_t dev_cap = 0, dev_occ = 0, dev_pin = 0;
    std::uint64_t host_cap = 0, host_occ = 0, host_pin = 0;
    for (const auto& pool : usage.pools) {
        if (pool.domain == ContextMemoryDomain::Device) {
            dev_cap += pool.capacity_bytes;
            dev_occ += pool.live_bytes;
            dev_pin += pool.in_use_bytes;
        } else {
            host_cap += pool.capacity_bytes;
            host_occ += pool.live_bytes;
            host_pin += pool.in_use_bytes;
        }
    }
    load.backing.device.capacity_bytes = dev_cap;
    load.backing.device.used_bytes     = dev_occ;
    load.backing.device.pinned_bytes   = dev_pin;
    load.backing.host.capacity_bytes   = host_cap;
    load.backing.host.used_bytes       = host_occ;
    load.backing.host.pinned_bytes     = host_pin;
    context_plane::ReplicaPrefixSummary summary;
    summary.replica_id       = host_hooks_.replica_id;
    summary.catalog_revision = published_revision_;
    host_hooks_.on_telemetry(host_hooks_.replica_id, load, summary);
}

template <class Instance>
bool EngineCore<Instance>::poll_and_prepare() {
    if (failed()) return false;
    bool progressed = false;
    try {
        if (const auto* active = first_active_flight()) {
            set_host_work_class(active->kind == UnitKind::Decode    ? HostWorkClass::Decode
                                : active->kind == UnitKind::Control ? HostWorkClass::Control
                                                                    : HostWorkClass::Prefill,
                                active->kind == UnitKind::Decode
                                    ? std::span<const std::uint32_t>(active->lanes)
                                    : std::span<const std::uint32_t>{});
        }
        auto boundary = begin_host_phase();
        progressed    = poll_execution(boundary);
        finish_engine_phase(boundary, EngineHostPhase::Boundary);
        const auto revision = schedule_revision_.load(std::memory_order_acquire);
        if (revision != published_revision_) {
            publish_runtime_stats();
            emit_host_telemetry();
        }
        const bool schedule = progressed || revision != hosted_scheduled_revision_ ||
                              !execution_outstanding() || Clock::now() >= pending_deadline_ ||
                              (prefill_coalesce_waits_ && !materializing_);
        const bool can_begin =
            max_compute_flights_ == 1 ? !compute_pending() : (free_compute_slots() > 0);
        if (can_begin && schedule) {
            hosted_scheduled_revision_ = revision;
            set_host_work_class(HostWorkClass::Control);
            boundary = begin_host_phase();
            begin_cycle(boundary);
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            publish_runtime_stats();
            emit_host_telemetry();
        }
        {
            ExecutionCallScope call(*this, CoordinatorCall::Flush);
            instance_.executor->flush();
            call.finish();
        }
    } catch (...) {
        log_worker_failure(std::current_exception());
        fail_all(std::current_exception());
        return false;
    }
    return progressed;
}

template <class Instance>
domain::ReplicaStepOffer EngineCore<Instance>::collect_step_offer() const {
    domain::ReplicaStepOffer offer;
    offer.replica_id         = host_hooks_.replica_id;
    offer.free_compute_slots = free_compute_slots();
    offer.has_context_op_blocking_compute = instance_.session->has_context_operation();
    offer.stream_order_ready              = offer.free_compute_slots > 0;
    if (offer.free_compute_slots == 0) return offer;

    // Pure read-only inspection of runnable Control / Decode / Prefill / Replay lanes.
    domain::ControlOffer ctrl;
    domain::DecodeOffer dec;
    domain::PrefillOffer pref;
    domain::ReplayOffer rep;
    const auto prefill_policy = instance_.session->prefill_budget_policy();
    pref.max_chunk_tokens     = prefill_policy.max_tokens_global;
    pref.chunk_alignment      = prefill_policy.chunk_alignment;

    bool has_ready_prefill = false;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (!unit_runnable(lane)) continue;
        const auto& req = slots_[lane];
        if (!req || !req->sequence) continue;
        if (req->is_control_ready()) {
            ++ctrl.runnable_rows;
            ctrl.sequence_ids.push_back(req->id);
        } else if (req->is_decode_ready() && !control_executed_[lane]) {
            ++dec.runnable_rows;
            dec.sequence_ids.push_back(req->id);
            dec.max_draft_tokens = std::max(dec.max_draft_tokens, speculative_positions_);
        } else if (req->is_replaying()) {
            ++rep.runnable_rows;
            rep.sequence_ids.push_back(req->id);
        } else if (req->is_prefilling()) {
            const auto info = instance_.session->prefill_candidate(*req->sequence);
            has_ready_prefill = true;
            ++pref.runnable_sequences;
            pref.total_remaining_tokens += info.remaining_tokens;
            pref.exclusive_phase |= info.exclusive;
            pref.sequence_ids.push_back(req->id);
            pref.sequence_remaining_tokens.push_back(info.remaining_tokens);
        }
    }
    // reserve_resident_units() reserves only the primary prefill lane upfront; additional
    // non-exclusive resident-runnable prefill sequences are packed lazily inside schedule_prefill().
    // Include them in the PrefillOffer so DomainStepPlanner allocates full packed token budgets
    // instead of capping budget to a single sequence!
    if (has_ready_prefill && !pref.exclusive_phase && prefill_policy.max_sequences_per_step > 1) {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (unit_runnable(lane) || !resident_runnable(lane)) continue;
            const auto& req = slots_[lane];
            if (!req || !req->sequence || !req->is_prefilling()) continue;
            const auto info = instance_.session->prefill_candidate(*req->sequence);
            if (info.exclusive) continue;
            ++pref.runnable_sequences;
            pref.total_remaining_tokens += info.remaining_tokens;
            pref.sequence_ids.push_back(req->id);
            pref.sequence_remaining_tokens.push_back(info.remaining_tokens);
        }
    }
    if (ctrl.runnable_rows > 0) offer.control = std::move(ctrl);
    if (dec.runnable_rows > 0) {
        if constexpr (requires { instance_.session->decode_graph_rows(); }) {
            const auto rows = instance_.session->decode_graph_rows();
            dec.graph_buckets.assign(rows.begin(), rows.end());
        }
        offer.decode = std::move(dec);
    }
    if (pref.runnable_sequences > 0) offer.prefill = std::move(pref);
    if (rep.runnable_rows > 0) offer.replay = std::move(rep);
    return offer;
}

template <class Instance>
void EngineCore<Instance>::materialize_and_submit(const domain::ReplicaStepDecision& decision) {
    if (failed() || decision.mode == domain::StepMode::Idle) return;
    try {
        bool submitted = false;
        switch (decision.mode) {
        case domain::StepMode::Control: {
            auto& selected = control_membership_;
            scheduler_.build_control_membership(
                slots_, [&](std::uint32_t lane) { return unit_runnable(lane); }, selected);
            if (!selected.empty()) {
                set_host_work_class(HostWorkClass::Control);
                submitted = start_control(selected);
            }
            break;
        }
        case domain::StepMode::Decode: {
            const bool force_eager        = decision.coupled_ep && !decision.use_cuda_graph;
            const std::uint32_t bucket    = decision.use_cuda_graph ? decision.graph_bucket_rows : 0;
            const std::uint32_t dom_max   = decision.domain_max_tokens;
            const auto submit_slice = [&](const std::vector<std::uint64_t>* filter) {
                auto& selected = round_membership_;
                scheduler_.build_round_membership(
                    slots_,
                    [&](std::uint32_t lane) {
                        if (!unit_runnable(lane) || control_executed_[lane]) return false;
                        if (!filter) return true;
                        const auto id = slots_[lane]->id;
                        return std::find(filter->begin(), filter->end(), id) != filter->end();
                    },
                    selected);
                if (!selected.empty()) {
                    set_host_work_class(HostWorkClass::Decode, selected.lane_span());
                    return start_decode(selected, force_eager, bucket, dom_max);
                }
                return false;
            };
            if (!decision.micro_batches.empty()) {
                for (const auto& mb : decision.micro_batches) {
                    if (free_compute_slots() == 0) break;
                    submitted |= submit_slice(&mb.sequence_ids);
                }
            } else {
                submitted = submit_slice(nullptr);
            }
            break;
        }
        case domain::StepMode::Prefill:
        case domain::StepMode::Replay: {
            if (instance_.session->has_context_operation()) {
                auto boundary = begin_host_phase();
                (void)poll_execution(boundary);
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
            }
            set_host_work_class(HostWorkClass::Prefill);
            submitted =
                schedule_prefill(decision.prefill_token_budget, decision.domain_max_tokens);
            break;
        }
        case domain::StepMode::ZeroSource: {
            if constexpr (requires { instance_.session->start_zero_source(true); }) {
                ExecutionCallScope call(*this);
                const auto ticket = [&]() {
                    if constexpr (requires {
                                      instance_.session->start_zero_source(
                                          decision.auto_retire, decision.domain_max_tokens);
                                  }) {
                        return instance_.session->start_zero_source(decision.auto_retire,
                                                                    decision.domain_max_tokens);
                    } else {
                        return instance_.session->start_zero_source(decision.auto_retire);
                    }
                }();
                call.finish();
                if (ticket) {
                    ComputeFlight zf;
                    zf.ticket = *ticket;
                    zf.kind   = UnitKind::Decode;
                    if (decision.auto_retire) {
                        retiring_flights_.at(ticket->frame.index) = std::move(zf);
                    } else {
                        active_flights_.at(ticket->frame.index) = std::move(zf);
                    }
                    submitted = true;
                }
            }
            break;
        }
        case domain::StepMode::Idle:
            break;
        }
        // Coupled-EP liveness invariant: if this replica was scheduled to participate in a
        // collective step (Prefill/Decode/Control/Replay) and local materialization deferred
        // (e.g. a semantic capture started a context op), fall back to auto-retire ZeroSource so
        // peer replicas in the EP group NEVER deadlock waiting at the MoE collective!
        if (!submitted && decision.coupled_ep && decision.mode != domain::StepMode::Idle) {
            if constexpr (requires { instance_.session->start_zero_source(true); }) {
                ExecutionCallScope call(*this);
                const auto ticket = [&]() {
                    if constexpr (requires {
                                      instance_.session->start_zero_source(
                                          true, decision.domain_max_tokens);
                                  }) {
                        return instance_.session->start_zero_source(true,
                                                                    decision.domain_max_tokens);
                    } else {
                        return instance_.session->start_zero_source(true);
                    }
                }();
                call.finish();
                if (ticket) {
                    ComputeFlight zf;
                    zf.ticket = *ticket;
                    zf.kind   = UnitKind::Decode;
                    retiring_flights_.at(ticket->frame.index) = std::move(zf);
                    submitted                                 = true;
                }
            }
        }
        if (submitted) {
            publish_runtime_stats();
            emit_host_telemetry();
        }
        {
            ExecutionCallScope call(*this, CoordinatorCall::Flush);
            instance_.executor->flush();
            call.finish();
        }
    } catch (...) {
        log_worker_failure(std::current_exception());
        fail_all(std::current_exception());
    }
}

template <class Instance>
void EngineCore<Instance>::on_domain_failed(std::string_view reason) noexcept {
    {
        std::lock_guard lock(queue_mutex_);
        if (failure_reason_.empty()) failure_reason_ = std::string(reason);
    }
    fail_all(std::make_exception_ptr(
        RequestError(RequestErrorKind::Unavailable, std::string(reason))));
}

} // namespace ninfer::runtime
