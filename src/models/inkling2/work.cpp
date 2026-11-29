#include "models/inkling2/work.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace ninfer::models::inkling2 {
namespace {
constexpr const char* kPrefix = "Inkling2 work: ";

void require(bool value, const char* message) { work_detail::require(value, kPrefix, message); }
} // namespace

std::span<const WorkRow> work_rows(const Work& work) {
    if (const auto* f = std::get_if<ForwardWork>(&work.operation)) return f->rows;
    if (const auto* m = std::get_if<SpeculativeWork>(&work.operation)) return m->rows;
    if (const auto* s = std::get_if<ScoreWork>(&work.operation)) return {&s->row, 1};
    return {};
}

BatchPlan plan_batch(std::span<const WorkRow> rows, const BatchExecutionPlan& plan, bool decode) {
    return work_detail::plan_owner_batch(rows, plan, decode, 0U, kPrefix);
}

std::shared_ptr<const speculative::DecodeGraphRoutes>
make_decode_routes(const ExecutionShape& shape, const BatchExecutionPlan& batches) {
    if (batches.graph_shapes().empty()) return {};
    std::vector<std::uint32_t> widths;
    if (shape.narrow_dspark_targets) {
        for (const auto width : {2U, 4U})
            if (width <= shape.draft_tokens) widths.push_back(width);
        widths.push_back(shape.draft_tokens + 1);
    }
    return std::make_shared<const speculative::DecodeGraphRoutes>(batches, shape.speculative,
                                                                  shape.draft_tokens, widths);
}

const BatchPlan& work_batch(const Work& work) {
    return std::visit(
        [](const auto& operation) -> const BatchPlan& {
            if constexpr (std::is_same_v<std::decay_t<decltype(operation)>, ContextWork>)
                throw std::logic_error("Context work has no compute batch");
            else
                return operation.batch;
        },
        work.operation);
}

void prepare_batch(Work& work, const BatchExecutionPlan& plan) {
    std::visit(
        [&](auto& operation) {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (!std::is_same_v<T, ContextWork>) {
                const bool decode = [&] {
                    if constexpr (std::is_same_v<T, ForwardWork>)
                        return operation.kind == ForwardKind::Ordinary;
                    return std::is_same_v<T, SpeculativeWork>;
                }();
                operation.batch = plan_batch(work_rows(work), plan, decode);
            }
        },
        work.operation);
}

ExecutionWork ExecutionTypes::describe_work(const Work& work) {
    ExecutionWork out;
    if (const auto* f = std::get_if<ForwardWork>(&work.operation)) {
        out.speculative = f->speculative;
        out.kind        = f->kind == ForwardKind::Prefill   ? ExecutionKind::Prefill
                          : f->kind == ForwardKind::Replay  ? ExecutionKind::Replay
                          : f->kind == ForwardKind::Control ? ExecutionKind::Control
                                                            : ExecutionKind::Decode;
    } else if (std::holds_alternative<ScoreWork>(work.operation))
        out.kind = ExecutionKind::Score;
    const auto rows = work_rows(work);
    out.rows        = rows.size();
    for (const auto& row : rows) out.input_tokens += row.ids.size();
    out.scheduled_positions = out.input_tokens;
    if (const auto* m = std::get_if<SpeculativeWork>(&work.operation)) {
        out.speculative = m->speculative;
        out.kind        = ExecutionKind::Decode;
        for (auto n : m->draft_extents) out.scheduled_positions += n;
    }
    return out;
}

void WorkContract::validate(const Work& work, runtime::FrameKind kind) const {
    if (const auto* c = std::get_if<ContextWork>(&work.operation)) {
        work_detail::validate_context_work(*c, kind, shape.max_concurrency, public_tokens,
                                           shape.max_context, shape.purpose, kPrefix);
        return;
    }
    const auto* forward      = std::get_if<ForwardWork>(&work.operation);
    const auto* verification = std::get_if<SpeculativeWork>(&work.operation);
    const bool prefill       = forward && forward->kind == ForwardKind::Prefill;
    const bool control       = forward && forward->kind == ForwardKind::Control;
    const auto rows          = work_rows(work);
    require(kind == runtime::FrameKind::Compute && !rows.empty() &&
                rows.size() <= shape.max_concurrency,
            "compute frame extent");
    require(batches && batches->resident_capacity() == shape.max_concurrency &&
                batches->attention_owners() == ranks,
            "batch plan differs from prepared execution");
    const bool decode = verification || (forward && forward->kind == ForwardKind::Ordinary);
    const bool allow_graph =
        verification ? verification->allow_graph : (forward ? forward->allow_graph : true);
    require(work_batch(work) == plan_batch(rows, *batches, decode && allow_graph),
            "physical row plan differs from membership");
    const auto geometry =
        verification ? verification->speculative : (forward ? forward->speculative : nullptr);
    require(bool(geometry) == (decode && shape.draft_tokens),
            "missing or unexpected decode geometry");
    if (geometry) {
        const auto& g     = *geometry;
        const auto& batch = work_batch(work);
        const speculative::RoundRoute route{batch.shape, g.verify_width, g.mtp_steps,
                                            g.head_columns, g.graph_entry};
        route.validate(shape.speculative, shape.draft_tokens);
        require(!verification || verification->draft_extents.size() == rows.size(),
                "draft extents");
        std::vector<std::uint64_t> counts(ranks);
        std::uint64_t total = 0;
        std::uint32_t depth = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto v = verification ? verification->draft_extents[i] : 0U;
            counts[rows[i].attention_rank] += 1ULL + v;
            total += 1ULL + v;
            depth = std::max(v, depth);
        }
        require(route.covers(shape.speculative, depth) && bool(verification) == bool(depth) &&
                    g.physical_rows == batch.shape.rows &&
                    g.owner_rows == batch.shape.attention_rows && g.valid_target_tokens == total &&
                    g.owner_target_tokens == counts,
                "decode route differs from its members");
        const bool graph = allow_graph && !batches->graph_rows().empty();
        require(graph == g.graph_entry.has_value() &&
                    g.path == (graph ? ExecutionPath::Graph : ExecutionPath::Eager),
                "decode route differs from execution mode");
        if (graph) {
            require(bool(decode_routes), "decode graph catalog missing");
            const auto ready = decode_routes->at(batch.shape);
            require(std::ranges::find(ready, route) != ready.end(),
                    "decode graph route unavailable");
        }
    }

    std::set<std::pair<std::uint64_t, std::uint64_t>> sequences;
    std::unordered_set<std::uint32_t> lanes, main_tables, dspark_tables;
    for (const auto& r : rows) {
        require(r.control_last_token.has_value() == control, "control fields outside control work");
        work_detail::validate_member(r.member, shape.max_concurrency, kPrefix);
        require(r.states.size() == ranks && r.main_table.valid() && r.main_table.pool_id == 0,
                "incomplete context binding");
        require(shape.speculative == SpeculativeBackend::DSpark
                    ? (r.dspark_table.valid() && r.dspark_table.pool_id == 1 &&
                       r.dspark_frontier == r.main_frontier)
                    : !r.dspark_table.valid() && !r.dspark_frontier,
                "DSpark history binding");
        for (std::uint32_t rank = 0; rank < ranks; ++rank) {
            const auto found = r.states.find(rank);
            require(found != r.states.end() && found->second.source >= 0 &&
                        found->second.destination >= 0,
                    "invalid State selector");
        }
        require(r.main_frontier <= shape.max_context &&
                    r.ids.size() <= shape.max_context - r.main_frontier,
                "input exceeds context");
        work_detail::validate_tokens(r.ids, vocabulary, kPrefix);
        if (control && !r.ids.empty())
            work_detail::validate_tokens(std::span<const TokenId>(r.ids).subspan(1), public_tokens,
                                         kPrefix);
        if (r.control_last_token)
            work_detail::validate_tokens({&*r.control_last_token, 1}, public_tokens, kPrefix);
        require(sequences.emplace(r.member.sequence.value, r.member.sequence.generation).second &&
                    lanes.insert(r.member.residency.lane.value).second &&
                    main_tables.insert(r.main_table.index).second &&
                    (!r.dspark_frontier || dspark_tables.insert(r.dspark_table.index).second),
                "overlapping batch owners");
    }
    work_detail::validate_state_overlaps(rows, prefill, kPrefix);
    if (forward) {
        require(shape.purpose == EnginePurpose::Generation, "generation on scoring instance");
        const auto n = rows.front().ids.size();
        if (forward->visual) {
            const auto& use = forward->visual->window;
            require(vision_max_features && rows.size() == 1 && n && use.id && use.plan &&
                        work_detail::same_member(use.owner, rows.front().member) &&
                        (forward->kind == ForwardKind::Prefill ||
                         forward->kind == ForwardKind::Replay) &&
                        use.produce == bool(forward->visual->input),
                    "Vision work differs from its prepared window or owner");
            require(use.plan->features && use.plan->features <= vision_max_features &&
                        use.plan->consume_end <= shape.max_context,
                    "Vision window exceeds prepared capacity");
        }
        if (forward->kind == ForwardKind::Ordinary || control)
            for (const auto& r : rows) require(r.ids.size() == n, "unequal forward widths");
        switch (forward->kind) {
        case ForwardKind::Prefill: {
            std::uint64_t total = 0;
            bool sampled        = false;
            for (const auto& r : rows) {
                require(!r.ids.empty() || (r.sample && r.main_frontier), "empty prefill row");
                require(r.sample || !r.constrained, "constraint on unsampled prefill row");
                total += r.ids.size();
                sampled |= r.sample;
            }
            require(total <= shape.prefill_chunk &&
                        forward->sample == (sampled ? SampleKind::FirstToken : SampleKind::None),
                    "prefill extent or sampling kind");
            break;
        }
        case ForwardKind::Replay:
            require(rows.size() == 1 && n && n <= shape.prefill_chunk &&
                        forward->sample == SampleKind::None && !rows[0].sample,
                    "replay extent");
            break;
        case ForwardKind::Ordinary:
            require(n == 1 && n <= shape.prefill_chunk && forward->sample == SampleKind::NextToken,
                    "ordinary extent");
            break;
        case ForwardKind::Control:
            require(n && n <= control_token_limit && forward->sample == SampleKind::None,
                    "control extent");
            for (const auto& r : rows) require(!r.sample, "sampling on control row");
            break;
        default:
            require(false, "unknown forward kind");
        }
    } else if (verification) {
        require(shape.purpose == EnginePurpose::Generation && shape.draft_tokens &&
                    verification->draft_extents.size() == rows.size(),
                "speculative extent");
        const auto& g = *geometry;
        bool live     = false;
        for (std::size_t b = 0; b < rows.size(); ++b) {
            const auto k                 = verification->draft_extents[b];
            const auto context_remaining = shape.max_context - rows[b].main_frontier;
            require(
                rows[b].ids.size() == 1 && k <= shape.draft_tokens &&
                    (!k || g.path == ExecutionPath::Eager || g.head_columns < context_remaining) &&
                    k < context_remaining,
                "speculative verify window");
            live |= k != 0;
        }
        require(live, "speculative round has no proposals");
    } else {
        const auto& s = std::get<ScoreWork>(work.operation);
        require(shape.purpose == EnginePurpose::CausalScoring && !s.row.constrained &&
                    !s.row.ids.empty() && s.row.ids.size() <= shape.prefill_chunk &&
                    s.first_target_column <= s.row.ids.size() &&
                    s.targets.size() <= s.row.ids.size() - s.first_target_column,
                "scoring extent");
        work_detail::validate_tokens(s.targets, public_tokens, kPrefix);
    }
}

void WorkContract::validate(const Work& work, const runtime::DecisionRequest& request,
                            const runtime::DecisionInput& input) const {
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    const auto* spec    = std::get_if<SpeculativeWork>(&work.operation);
    work_detail::validate_decision_contract(
        work_rows(work), forward && forward->kind == ForwardKind::Prefill,
        spec ? std::span<const std::uint32_t>(spec->draft_extents)
             : std::span<const std::uint32_t>{},
        request, input, public_tokens, kPrefix);
}

void WorkContract::validate(const Work& work, const Result& result, const Commit& commit) const {
    const auto* computed = std::get_if<ComputeResult>(&result);
    const bool score     = std::holds_alternative<ScoreWork>(work.operation);
    require(score ? std::holds_alternative<ScoreResult>(result) : computed != nullptr,
            "result kind");
    validate_commit(
        work, computed ? std::span<const RowResult>(computed->rows) : std::span<const RowResult>{},
        commit);
}

void WorkContract::validate_commit(const Work& work, std::span<const RowResult> result,
                                   const Commit& commit) const {
    const auto* f = std::get_if<ForwardWork>(&work.operation);
    const auto* m = std::get_if<SpeculativeWork>(&work.operation);
    work_detail::CommitValidationOptions opt;
    opt.is_prefill    = f && f->kind == ForwardKind::Prefill;
    opt.is_scoring    = std::holds_alternative<ScoreWork>(work.operation);
    opt.sampled_step  = m || (f && f->sample != SampleKind::None);
    opt.top1_expected = f && f->sample == SampleKind::NextToken && shape.draft_tokens;
    work_detail::validate_commit_contract(
        work_rows(work),
        m ? std::span<const std::uint32_t>(m->draft_extents) : std::span<const std::uint32_t>{},
        result, commit, opt, kPrefix);
}

} // namespace ninfer::models::inkling2
