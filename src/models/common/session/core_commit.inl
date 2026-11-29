#pragma once

namespace ninfer::models::session {

template <class Traits>
void SessionCore<Traits>::finish_result(runtime::ExecutionTicket ticket, ComputeResult result) {
    auto* tx_ptr = find_compute(ticket);
    if (!tx_ptr) throw std::logic_error("result belongs to another execution");
    auto& tx = *tx_ptr;
    if (result.rows.size() != tx.members.size())
        throw std::logic_error(std::string(Traits::kModelName) + " result changed its membership");
    tx.result.emplace(std::move(result));
    const bool prefill = tx.kind == ComputeTransaction::Kind::Prefill;
    PrefillProgress progress;
    if (prefill) progress.rows.reserve(tx.members.size());
    bool generated = false;
    const auto reached_dead_end = [](const RowResult& row) {
        const auto count   = row.tokens.size();
        const auto reached = count >= 32 ? UINT32_MAX : (std::uint32_t{1} << count) - 1;
        return (row.dead_positions & reached) != 0;
    };
    for (std::size_t b = 0; b < tx.members.size(); ++b) {
        const auto& row    = tx.result->rows[b];
        const bool sampled = !row.tokens.empty();
        generated |= sampled;
        if (prefill) {
            const auto& work = tx.rows[b];
            const auto& s    = sequence(tx.members[b]);
            const auto end   = work.main_frontier + row.processed;
            if (sampled != work.sample || (sampled && row.tokens.size() != 1))
                throw std::logic_error("prefill result changed its sampling rows");
            progress.rows.push_back({
                .summary                 = {s.request->summary.prompt_tokens, s.reused,
                            s.reused ? PrefixReusePath::Checkpoint : PrefixReusePath::Root},
                .processed_prompt_tokens = row.processed,
                .complete                = sampled,
                .capture_ready           = s.capture && s.captures[s.next_capture].frontier == end,
            });
        }
        if (tx.kind == ComputeTransaction::Kind::Speculative
                ? (row.drafts != tx.round->verify_drafts()[b] ||
                   row.processed != tx.round->verify_drafts()[b] + 1 ||
                   row.accepted_drafts > row.drafts || row.tokens.size() != row.accepted_drafts + 1)
                : (row.processed != tx.rows[b].ids.size()))
            throw std::logic_error(std::string(Traits::kModelName) +
                                   " result changed its input extent");
    }
    if (generated) {
        auto batch                         = PendingBatchAccess::make();
        PendingBatchAccess::ticket(batch)  = tx.ticket;
        PendingBatchAccess::members(batch) = tx.members;
        PendingBatchAccess::decode(batch)  = tx.kind != ComputeTransaction::Kind::Prefill;
        std::uint32_t stride               = 1;
        for (const auto& row : tx.result->rows)
            stride = std::max<std::uint32_t>(stride, static_cast<std::uint32_t>(row.tokens.size()));
        PendingBatchAccess::stride(batch)    = stride;
        PendingBatchAccess::execution(batch) = tx.observed_result;
        PendingBatchAccess::tokens(batch).resize(stride * tx.members.size());
        PendingBatchAccess::counts(batch).resize(tx.members.size());
        PendingBatchAccess::failed(batch).resize(tx.members.size());
        if (prefill) PendingBatchAccess::sampled(batch).resize(tx.members.size());
        for (std::size_t b = 0; b < tx.members.size(); ++b) {
            const auto& row    = tx.result->rows[b];
            const bool sampled = !row.tokens.empty();
            if (!prefill && !sampled) throw std::logic_error("decode has an empty sampled row");
            if (prefill) PendingBatchAccess::sampled(batch)[b] = sampled;
            PendingBatchAccess::counts(batch)[b] = static_cast<std::int32_t>(row.tokens.size());
            std::copy(row.tokens.begin(), row.tokens.end(),
                      PendingBatchAccess::tokens(batch).begin() + b * stride);
            PendingBatchAccess::failed(batch)[b] = reached_dead_end(row);
            sequence(tx.members[b]).phase        = Phase::Pending;
        }
        if (prefill) {
            progress.pending.emplace(std::move(batch));
            events.push_back({tx.ticket, tx.members, std::move(progress)});
        } else {
            events.push_back({tx.ticket, tx.members, std::move(batch)});
        }
        return;
    }

    tx.completion = std::make_unique<context::ContextTransaction>(directory);
    Commit commit;
    std::vector<ContinuationMetadata> completed(tx.members.size());
    std::vector<context::PrefixUpdate> prefix_updates(tx.members.size());
    commit.rows.reserve(tx.members.size());
    const bool retain_recovery = tx.kind == ComputeTransaction::Kind::Replay;
    for (std::size_t b = 0; b < tx.members.size(); ++b) {
        auto& s         = sequence(tx.members[b]);
        const auto& row = tx.result->rows[b];
        commit.rows.push_back({member(s), tx.rows[b].states, row.processed});
        if (tx.kind == ComputeTransaction::Kind::Control) s.ledger.prepare_append(tx.rows[b].ids.size());
        completed[b] = prepare_commit(s, tx.rows[b], tx.rows[b].ids, retain_recovery, *tx.completion);
        const auto staged = tx.kind == ComputeTransaction::Kind::Control
                                ? std::span<const TokenId>(tx.rows[b].ids).subspan(1)
                                : std::span<const TokenId>{};
        prefix_updates[b] = s.prefix.prepare(s.request->identity_view(s.ledger.view(staged)),
                                             completed[b].main_frontier);
    }
    if (prefill) {
        tx.event.emplace(SessionEvent{tx.ticket, tx.members, std::move(progress)});
    } else if (tx.kind == ComputeTransaction::Kind::Replay) {
        const auto& s = sequence(tx.members[0]);
        tx.event.emplace(SessionEvent{tx.ticket, tx.members,
                                      ReplayProgress{false, tx.result->rows[0].processed,
                                                     completed[0].main_frontier == s.replay_target,
                                                     completed[0].main_frontier}});
    } else if (tx.kind == ComputeTransaction::Kind::Control) {
        tx.event.emplace(SessionEvent{tx.ticket, tx.members, ControlComplete{}});
    } else {
        throw std::logic_error("decode completed without generated tokens");
    }
    tx.completion->prepare_actions();
    commit.actions = actions(*tx.completion);
    (void)executor->commit(tx.ticket, std::move(commit));
    tx.completion->mark_submitted();
    tx.completion->adopt();
    tx.committed = true;
    for (std::size_t b = 0; b < tx.members.size(); ++b) {
        auto& s = sequence(tx.members[b]);
        adopt_commit(s, completed[b], tx.result->rows[b].processed != 0, retain_recovery);
        if (tx.kind == ComputeTransaction::Kind::Prefill)
            s.capture_pending =
                s.capture && s.captures[s.next_capture].frontier == completed[b].main_frontier;
        if (tx.kind == ComputeTransaction::Kind::Control) {
            const auto& row   = tx.rows[b];
            const auto prefix = std::span<const TokenId>(row.ids).subspan(1);
            s.ledger.append(prefix);
            s.ledger.append({&*row.control_last_token, 1});
        }
        s.prefix.commit(std::move(prefix_updates[b]));
        if (tx.kind == ComputeTransaction::Kind::Replay &&
            s.continuation.metadata.main_frontier == s.replay_target)
            s.phase = s.resume_phase;
    }
}

template <class Traits>
void SessionCore<Traits>::retire_compute(const runtime::DeviceRetired& event) {
    auto* tx_ptr = find_compute(event.ticket);
    if (!tx_ptr) throw std::logic_error("retirement belongs to another execution");
    auto& tx = *tx_ptr;
    for (auto h : tx.members) sequence(h).computing = false;
    if (tx.vision_id) {
        const auto* window = vision_window.current();
        bool complete      = tx.discarded;
        if (window && valid(window->owner.sequence))
            complete |= sequence(window->owner.sequence).continuation.metadata.main_frontier >=
                        window->plan->consume_end;
        else
            complete = true;
        vision_window.consumed(tx.vision_id, complete);
        vision_window.retired(event.ticket);
    }
    tx.context.mark_completed();
    tx.context.publish();
    if (tx.completion) {
        tx.completion->mark_completed();
        tx.completion->publish();
    }
    if (tx.kind != ComputeTransaction::Kind::Score) {
        events.push_back(
            {tx.ticket, tx.members, runtime::ExecutionComplete{event.execution, tx.members.size()}});
    }
    if (tx.cost_query && tx.record_online_cost && !tx.discarded &&
        std::ranges::none_of(tx.decisions, [](const auto& d) { return d.cancelled || d.failed; }))
        cost_model.observe_retired_step(*tx.cost_query,
                                        double(event.execution.latency.total_ns) * 1.0e-6);
    for (std::size_t b = 0; b < tx.members.size(); ++b) {
        if (!tx.discarded &&
            (tx.decisions.empty() || (!tx.decisions[b].cancelled && !tx.decisions[b].failed)))
            continue;
        auto& s         = sequence(tx.members[b]);
        const auto lane = s.lane;
        clear(s);
        sequences[lane].reset();
    }
    if (tx.event) events.push_back(std::move(*tx.event));
    const bool score = tx.kind == ComputeTransaction::Kind::Score;
    clear_compute(event.ticket);
    if (score && scoring) (void)submit_score();
}

template <class Traits>
CommitResult SessionCore<Traits>::commit(PendingBatch&& batch,
                                         std::span<const runtime::CommitDecision> decisions) {
    auto* tx_ptr = find_compute(PendingBatchAccess::ticket(batch));
    if (!tx_ptr || PendingBatchAccess::members(batch) != tx_ptr->members || !tx_ptr->result ||
        tx_ptr->committed || decisions.size() != batch.row_count())
        throw std::logic_error(std::string("invalid pending ") + Traits::kModelName +
                               " transaction");
    auto& tx = *tx_ptr;
    for (std::size_t b = 0; b < decisions.size(); ++b) {
        const auto& decision = decisions[b];
        const auto produced  = tx.result->rows[b].tokens.size();
        if (!batch.row_sampled(b)) {
            if (decision.accepted_tokens || decision.failed ||
                decision.terminal != decision.cancelled)
                throw std::logic_error("invalid unsampled prefill decision");
            continue;
        }
        if ((decision.cancelled && decision.failed) ||
            (decision.failed && !batch.constraint_failed(b)) ||
            ((decision.cancelled || decision.failed)
                 ? (!decision.terminal || decision.accepted_tokens != 0)
                 : (!decision.accepted_tokens || decision.accepted_tokens > produced ||
                    (!decision.terminal && decision.accepted_tokens != produced) ||
                    batch.constraint_failed(b))))
            throw std::logic_error("invalid generated-prefix decision");
    }
    CommitResult result;
    result.rows.resize(decisions.size());
    std::vector<ContinuationMetadata> completed(decisions.size());
    std::vector<context::PrefixUpdate> prefix_updates(decisions.size());
    try {
        tx.decisions.assign(decisions.begin(), decisions.end());
        tx.completion = std::make_unique<context::ContextTransaction>(directory);
        Commit physical;
        physical.rows.reserve(decisions.size());
        for (std::size_t b = 0; b < decisions.size(); ++b) {
            auto& s              = sequence(tx.members[b]);
            const auto& decision = decisions[b];
            result.rows[b].speculative.attempted_per_position.reserve(
                s.speculative.attempted_per_position.size());
            result.rows[b].speculative.accepted_per_position.reserve(
                s.speculative.accepted_per_position.size());
            const auto physical_count = batch.row_sampled(b) || decision.cancelled
                                            ? decision.accepted_tokens
                                            : static_cast<std::uint32_t>(tx.rows[b].ids.size());
            physical.rows.push_back({member(s), tx.rows[b].states, physical_count,
                                     decision.terminal, decision.cancelled, decision.failed});
            if (decision.cancelled || decision.failed) continue;
            const auto count = decision.accepted_tokens;
            s.ledger.prepare_append(count);
            if (tx.kind == ComputeTransaction::Kind::Speculative) {
                std::vector<TokenId> verified_inputs;
                verified_inputs.reserve(count);
                verified_inputs.push_back(tx.rows[b].ids.front());
                if (count > 1) {
                    const auto accepted_drafts =
                        std::span<const TokenId>(tx.result->rows[b].tokens).first(count - 1);
                    verified_inputs.insert(verified_inputs.end(), accepted_drafts.begin(),
                                           accepted_drafts.end());
                }
                completed[b] =
                    prepare_commit(s, tx.rows[b], verified_inputs, false, *tx.completion);
            } else {
                completed[b] =
                    prepare_commit(s, tx.rows[b], tx.rows[b].ids, false, *tx.completion);
            }
        }
        for (std::size_t b = 0; b < decisions.size(); ++b) {
            if (decisions[b].cancelled || decisions[b].failed) continue;
            auto& s             = sequence(tx.members[b]);
            const auto accepted = std::span<const TokenId>(tx.result->rows[b].tokens)
                                      .first(decisions[b].accepted_tokens);
            prefix_updates[b] = s.prefix.prepare(s.request->identity_view(s.ledger.view(accepted)),
                                                 completed[b].main_frontier);
        }
        tx.completion->prepare_actions();
        physical.actions = actions(*tx.completion);
        (void)executor->commit(tx.ticket, std::move(physical));
        tx.completion->mark_submitted();
        tx.completion->adopt();
        tx.committed = true;
    } catch (const std::exception& error) {
        executor->fail(error.what());
        throw;
    }
    for (std::size_t b = 0; b < decisions.size(); ++b) {
        auto& s              = sequence(tx.members[b]);
        const auto& decision = decisions[b];
        auto& row            = result.rows[b];
        if (PendingBatchAccess::decode(batch) && shape.draft_tokens) {
            const auto& output = tx.result->rows[b];
            auto* feedback     = shape.length_policy == SpeculativeLengthPolicy::Adaptive
                                     ? &s.speculative_state
                                     : nullptr;
            speculative::record_speculative_commit(
                s.speculative, feedback, decision, tx.could_speculate[b], output.drafts,
                output.drafts, output.accepted_drafts, output.draft_confidences,
                output.target_top1_probability);
        }
        row.speculative = s.speculative;
        if (decision.cancelled || decision.failed) {
            row.disposition = decision.cancelled ? runtime::CommitDisposition::CancelledReleased
                                                 : runtime::CommitDisposition::FailedReleased;
        } else {
            adopt_commit(s, completed[b], tx.result->rows[b].processed != 0, false);
            if (tx.kind == ComputeTransaction::Kind::Prefill)
                s.capture_pending =
                    s.capture && s.captures[s.next_capture].frontier == completed[b].main_frontier;
            const auto tokens =
                std::span<const TokenId>(tx.result->rows[b].tokens).first(decision.accepted_tokens);
            s.ledger.append(tokens);
            s.prefix.commit(std::move(prefix_updates[b]));
            s.phase         = !batch.row_sampled(b) ? Phase::Prefill
                              : decision.terminal   ? Phase::Finished
                                                    : Phase::Active;
            row.disposition = decision.terminal ? runtime::CommitDisposition::Finishable
                                                : runtime::CommitDisposition::Active;
            result.rows[b].capture_ready = s.capture_pending;
        }
    }
    PendingBatchAccess::ticket(batch) = {};
    return result;
}

template <class Traits>
DiscardResult SessionCore<Traits>::discard(PendingBatch&& batch) noexcept {
    auto* tx = find_compute(PendingBatchAccess::ticket(batch));
    if (!tx || PendingBatchAccess::members(batch) != tx->members || tx->committed) return {};
    try {
        executor->discard(tx->ticket);
        tx->discarded                     = true;
        tx->committed                     = true;
        PendingBatchAccess::ticket(batch) = {};
        return {runtime::ConsumeStatus::Consumed, batch.row_count()};
    } catch (...) { return {}; }
}

template <class Traits>
FinishResult SessionCore<Traits>::finish(SequenceHandle h) {
    if (!valid(h) || execution_pending(h) || context_blocks(h)) return {};
    auto& s = sequence(h);
    if (s.phase != Phase::Finished) return {};
    FinishResult result{runtime::ConsumeStatus::Consumed, s.speculative, {}};
    if (s.request->summary.publish_continuation)
        result.checkpoint = detach(s, runtime::CheckpointRole::Continuation);
    const auto lane = s.lane;
    clear(s);
    sequences[lane].reset();
    return result;
}

template <class Traits>
AbortResult SessionCore<Traits>::abort(SequenceHandle h) {
    if (!valid(h) || execution_pending(h) || context_blocks(h)) return {};
    auto& s = sequence(h);
    AbortResult result{runtime::ConsumeStatus::Consumed, s.speculative};
    const auto lane = s.lane;
    clear(s);
    sequences[lane].reset();
    return result;
}

} // namespace ninfer::models::session
