#include "models/qwen4_exp/parallel/codec.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp {
namespace {
namespace wire = distributed::wire;

runtime::protocol::ControlBudget control_budget(const ModelDefinition& definition,
                                                const RankExecutionDescription& rank,
                                                const runtime::protocol::Scope& scope) {
    const auto& p               = rank.session;
    const auto& s               = p.shape;
    const std::size_t batch     = s.max_concurrency;
    const std::size_t positions = s.draft_tokens + 1;
    const WorkContract contract{
        s,
        definition.config().text.vocabulary,
        definition.resources().text.public_token_count,
        definition.options().mtp(),
        definition.options().vision,
        static_cast<std::uint32_t>(definition.resources().text.control_tokens->size()),
        p.batches,
        p.decode_routes};
    const auto payloads = contract.payload_capacity(scope.owners.size());
    // Generated tokens are bounded by speculative positions. Scoring emits
    // at most one prefill chunk; context observations are coalesced by resource/direction.
    const auto event = runtime::protocol::rank_execution_observation_capacity() + 96 +
                       std::max<std::size_t>({payloads.compute_result, batch * (64 + 4 * positions),
                                              4ULL * s.prefill_chunk + 64,
                                              40ULL * 3 * (p.context.pools.size() + 1)});
    wire::Encoder report;
    runtime::protocol::encode(report, rank.observation);
    return {payloads.compute_work,
            payloads.context_work,
            payloads.decision,
            payloads.commit,
            event,
            std::move(report).take().size()};
}

} // namespace

GroupExecutionPlan plan_group_execution(const ParallelPlan& parallel,
                                        std::span<const RankExecutionDescription> ranks) {
    return plan_group_execution(parallel, ranks, 0);
}

GroupExecutionPlan plan_group_execution(const ParallelPlan& parallel,
                                        std::span<const RankExecutionDescription> ranks,
                                        std::uint32_t replica_id) {
    if (ranks.empty() || ranks.size() != parallel.ranks.size())
        throw std::invalid_argument("Qwen4Exp execution descriptions omit a rank");
    const auto& rep = parallel.topology.replica(replica_id);
    if (rep.ranks.empty()) throw std::invalid_argument("Qwen4Exp replica has no ranks");
    const auto find_rank = [&](distributed::RankId id) -> const RankExecutionDescription& {
        for (const auto& entry : ranks)
            if (entry.observation.rank == id) return entry;
        if (id >= ranks.size())
            throw std::out_of_range("Qwen4Exp execution description rank out of range");
        return ranks[id];
    };
    const auto& first = find_rank(rep.ranks.front());
    GroupExecutionPlan plan{first.session, first.capacity};
    plan.session.context.ranks.clear();
    plan.session.context.state.layouts.front().parts.clear();
    plan.session.context.metadata_budget_bytes = 0;
    plan.session.vision_max_features           = 0;
    plan.session.vision_ranks                  = 0;
    for (auto& pool : plan.session.context.pools) pool.parts.clear();
    for (const auto global_rank : rep.ranks) {
        const auto& rank    = find_rank(global_rank);
        const auto& session = rank.session;
        if (session.shape != plan.session.shape || !session.batches || !plan.session.batches ||
            session.batches->spec() != plan.session.batches->spec() ||
            session.checkpoint_interval != plan.session.checkpoint_interval ||
            session.context.pools.size() != plan.session.context.pools.size())
            throw std::invalid_argument("Qwen4Exp rank execution semantics differ");
        if (session.vision_max_features) {
            if (plan.session.vision_max_features &&
                plan.session.vision_max_features != session.vision_max_features)
                throw std::invalid_argument("Qwen4Exp vision max features differ across stage-0 ranks");
            plan.session.vision_max_features = session.vision_max_features;
            plan.session.vision_ranks = std::max(plan.session.vision_ranks, session.vision_ranks);
        }
        if (session.decode_path == ExecutionPath::Mixed)
            plan.session.decode_path = ExecutionPath::Mixed;
        auto& context = plan.session.context;
        context.ranks.insert(context.ranks.end(), session.context.ranks.begin(),
                             session.context.ranks.end());
        const auto& local_state = session.context.state.layouts.front();
        if (session.context.state.layouts.size() != 1 || local_state.variant != 0)
            throw std::invalid_argument("Qwen4Exp State placement has an unexpected variant");
        auto& parts = context.state.layouts.front().parts;
        parts.insert(parts.end(), local_state.parts.begin(), local_state.parts.end());
        context.state.logical_capacity =
            std::max(context.state.logical_capacity, session.context.state.logical_capacity);
        context.metadata_budget_bytes += session.context.metadata_budget_bytes;
        for (std::size_t i = 0; i < context.pools.size(); ++i) {
            auto& pool        = context.pools[i];
            const auto& local = session.context.pools[i];
            if (pool.pool_id != local.pool_id || pool.page_capacity != local.page_capacity ||
                pool.table_rows != local.table_rows)
                throw std::invalid_argument("Qwen4Exp history geometry differs across ranks");
            pool.logical_pages = std::max(pool.logical_pages, local.logical_pages);
            pool.histories     = std::max(pool.histories, local.histories);
            pool.parts.insert(pool.parts.end(), local.parts.begin(), local.parts.end());
        }
        plan.capacity.compute_frames =
            std::min(plan.capacity.compute_frames, rank.capacity.compute_frames);
        plan.capacity.context_frames =
            std::min(plan.capacity.context_frames, rank.capacity.context_frames);
    }
    for (auto& pool : plan.session.context.pools)
        pool.histories = context::HistoryDirectory::capacity_for_metadata(
            plan.session.context.metadata_budget_bytes);
    return plan;
}

ExecutionCodec::ExecutionCodec(const ModelDefinition& definition,
                               const RankExecutionDescription& rank,
                               const distributed::ExecutionTopology& topology)
    : contract_{rank.session.shape,
                definition.config().text.vocabulary,
                definition.resources().text.public_token_count,
                definition.options().mtp(),
                definition.options().vision,
                static_cast<std::uint32_t>(definition.resources().text.control_tokens->size()),
                rank.session.batches,
                rank.session.decode_routes} {
    const auto& identity = topology.rank(rank.observation.rank);
    const auto& rep      = topology.replica_of(identity.rank);
    const auto stage0    = rep.stage_ranks(0);
    stage0_ranks_.assign(stage0.begin(), stage0.end());
    vision_transport_ = {identity.tp.rank, rep.tp_size, rep.replica_id,
                         contract_.vision ? rank.session.vision_max_features : 0U};
    scope_.result_owner  = rep.output_rank;
    scope_.owners        = rep.ranks;
    scope_.validate(topology);
    auto described = rank;
    described.observation.communication.clear();
    budget_ = qwen4_exp::control_budget(definition, described, scope_);
}

bool ExecutionCodec::is_auto_retire(const Work& work) const noexcept {
    if (const auto* z = std::get_if<ZeroSourceWork>(&work.operation)) return z->auto_retire;
    return false;
}

void ExecutionCodec::validate_work(const Work& work, runtime::FrameKind kind) const {
    contract_.validate(work, kind);
}

void ExecutionCodec::validate_decision(const Work& work, const runtime::DecisionRequest& request,
                                       const runtime::DecisionInput& input) const {
    contract_.validate(work, request, input);
}

void ExecutionCodec::validate_commit(const Work& work, const Result& result,
                                     const Commit& commit) const {
    contract_.validate(work, result, commit);
}

runtime::protocol::Scope ExecutionCodec::scope(const Work& work,
                                               const distributed::ExecutionTopology&) const {
    const auto* context = std::get_if<ContextWork>(&work.operation);
    if (!context || !context->bindings.empty() || !context->releases.empty()) return scope_;
    runtime::protocol::Scope scope;
    for (const auto& [rank, actions] : work.actions)
        if (!actions.empty()) scope.owners.push_back(rank);
    if (scope.owners.empty()) return scope_;
    scope.result_owner = scope.owners.front();
    return scope;
}

void ExecutionCodec::encode_work(wire::Encoder& out, const Work& work,
                                 distributed::RankId rank) const {
    const bool include_vision =
        std::find(stage0_ranks_.begin(), stage0_ranks_.end(), rank) != stage0_ranks_.end();
    qwen4_exp::encode_work(out, work, vision_transport_.bindings(), rank, include_vision);
}

Work ExecutionCodec::decode_work(wire::Decoder& in) const {
    return qwen4_exp::decode_work(in, vision_transport_.bindings());
}

void ExecutionCodec::encode_commit(wire::Encoder& out, const Commit& commit,
                                   distributed::RankId rank) const {
    qwen4_exp::encode_commit(out, commit, rank);
}

Commit ExecutionCodec::decode_commit(wire::Decoder& in) const {
    return qwen4_exp::decode_commit(in);
}

void ExecutionCodec::encode_result(wire::Encoder& out, const Result& result) const {
    qwen4_exp::encode_result(out, result);
}

Result ExecutionCodec::decode_result(wire::Decoder& in) const {
    return qwen4_exp::decode_result(in);
}

Result
ExecutionCodec::merge_context_results(const runtime::protocol::Scope& scope,
                                      const std::vector<std::optional<Result>>& results) const {
    ContextResult combined;
    for (auto rank : scope.owners) {
        const auto& local = std::get<ContextResult>(results.at(rank).value());
        for (const auto& transfer : local.transfers) {
            if (transfer.rank != rank)
                throw std::logic_error("Qwen4Exp transfer observation has a foreign rank");
            combined.transfers.push_back(transfer);
        }
    }
    return combined;
}

} // namespace ninfer::models::qwen4_exp
