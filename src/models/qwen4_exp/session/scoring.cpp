#include "models/qwen4_exp/session/internal.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp {

std::optional<runtime::ExecutionTicket> Session::start_score(qwen::PreparedPrompt&& prompt,
                                                             std::uint32_t first_target) {
    auto& p = *impl_;
    if (p.shape.purpose != EnginePurpose::CausalScoring)
        throw std::logic_error("not a causal scoring Session");
    if (p.any_compute_active() || p.operation || p.scoring || p.release_ticket ||
        !p.releases.empty())
        return {};
    runtime::ResolvedExecutionOptions options;
    options.allow_prefix_reuse = false;
    auto base                  = plan_request(std::move(prompt), options);
    if (!first_target || first_target >= base.summary().prompt_tokens)
        throw std::invalid_argument("invalid scoring target range");
    auto scoring          = std::make_unique<detail::Scoring>();
    scoring->first_target = first_target;
    scoring->logprobs.reserve(base.summary().prompt_tokens - first_target);
    p.scoring = std::move(scoring);
    try {
        if (!start_binding(base, {0}, {})) {
            p.scoring.reset();
            return {};
        }
        p.scoring->ticket = *p.operation->ticket;
        return p.scoring->ticket;
    } catch (...) {
        p.scoring.reset();
        throw;
    }
}

} // namespace ninfer::models::qwen4_exp

namespace ninfer::models::qwen4_exp::detail {

bool SessionImpl::submit_score() {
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
    const auto slot = reservation->frame().index;
    computes.at(slot) = std::make_unique<ComputeTransaction>(ComputeTransaction::Kind::Score, directory);
    auto& tx          = *computes[slot];
    tx.members.push_back(handle(s));
    try {
        const ExecutionUnit unit{handle(s), ExecutionUnitKind::Prefill, end - begin};
        if (!reserve_units({&unit, 1}))
            throw std::logic_error("scoring working set cannot reserve its execution chain");
        prepare_write(s, end, tx.context);
        ScoreWork work;
        work.row                 = work_row(s, end - begin);
        const auto first         = std::min(end, std::max(begin, scoring->first_target - 1));
        work.first_target_column = first - begin;
        s.ledger.copy(first + 1, end + 1, work.targets);
        work.shape = plan.batches->exact(1, 1);
        tx.rows.push_back(work.row);
        tx.context.prepare_actions();
        tx.ticket =
            executor->submit(std::move(*reservation), {actions(tx.context), std::move(work)});
        for (auto h : tx.members) sequence(h).computing = true;
        tx.context.mark_submitted();
        return true;
    } catch (const std::exception& error) {
        computes[slot].reset();
        executor->fail(error.what());
        throw;
    }
}

void SessionImpl::finish_score(runtime::ExecutionTicket ticket, ScoreResult result) {
    auto& tx = *computes.at(ticket.frame.index);
    if (!scoring || tx.kind != ComputeTransaction::Kind::Score || tx.rows.size() != 1 ||
        result.processed != tx.rows[0].ids.size())
        throw std::logic_error("invalid Qwen4Exp score result");
    auto& s          = sequence(tx.members[0]);
    const auto begin = tx.rows[0].main_frontier;
    const auto end   = begin + result.processed;
    const auto first = std::min(end, std::max(begin, scoring->first_target - 1));
    if (result.logprobs.size() != end - first)
        throw std::logic_error("score result has the wrong target extent");
    if (result.logprobs.size() > scoring->logprobs.capacity() - scoring->logprobs.size())
        throw std::logic_error("score result exceeds its prepared target capacity");
    tx.completion        = std::make_unique<context::ContextTransaction>(directory);
    const auto completed = prepare_commit(s, tx.rows[0], tx.rows[0].ids, false, *tx.completion);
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

} // namespace ninfer::models::qwen4_exp::detail
