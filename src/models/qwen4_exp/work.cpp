#include "models/qwen4_exp/work.h"
#include "models/common/context/wire.h"
#include "models/common/vocabulary.h"
#include "runtime/executor/protocol.h"

#include <algorithm>
#include <set>
#include <type_traits>
#include <unordered_set>

namespace ninfer::models::qwen4_exp {
namespace {
constexpr const char* kPrefix = "Qwen4Exp work: ";
} // namespace

ExecutionWork ExecutionTypes::describe_work(const Work& work) {
    ExecutionWork result;
    std::visit(
        [&](const auto& op) {
            using T = std::decay_t<decltype(op)>;
            if constexpr (std::is_same_v<T, ForwardWork>) {
                result.speculative = op.speculative;
                result.kind        = op.kind == ForwardKind::Prefill   ? ExecutionKind::Prefill
                                     : op.kind == ForwardKind::Replay  ? ExecutionKind::Replay
                                     : op.kind == ForwardKind::Control ? ExecutionKind::Control
                                                                       : ExecutionKind::Decode;
                result.rows        = op.rows.size();
                for (const auto& row : op.rows) result.input_tokens += row.ids.size();
                result.scheduled_positions = result.input_tokens;
            } else if constexpr (std::is_same_v<T, MtpWork>) {
                result.speculative = op.speculative;
                result.kind        = ExecutionKind::Decode;
                result.rows = result.input_tokens = op.rows.size();
                for (const auto extent : op.draft_extents) result.scheduled_positions += extent + 1;
            } else if constexpr (std::is_same_v<T, ScoreWork>) {
                result.kind         = ExecutionKind::Score;
                result.rows         = 1;
                result.input_tokens = result.scheduled_positions = op.row.ids.size();
            } else if constexpr (std::is_same_v<T, ZeroSourceWork>) {
                result.kind         = ExecutionKind::Decode;
                result.rows         = 0;
                result.input_tokens = result.scheduled_positions = 0;
            }
        },
        work.operation);
    return result;
}

std::span<const WorkRow> work_rows(const Work& work) {
    return std::visit(
        [](const auto& operation) -> std::span<const WorkRow> {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (std::is_same_v<T, ForwardWork> || std::is_same_v<T, MtpWork>)
                return operation.rows;
            else if constexpr (std::is_same_v<T, ScoreWork>)
                return {&operation.row, 1};
            else
                return {};
        },
        work.operation);
}

const PhysicalBatchShape& work_shape(const Work& work) {
    return std::visit(
        [](const auto& operation) -> const PhysicalBatchShape& {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (std::is_same_v<T, ContextWork>)
                throw std::logic_error("Qwen4Exp Context work has no computation shape");
            else
                return operation.shape;
        },
        work.operation);
}

void plan_work_batch(Work& work, const BatchExecutionPlan& plan) {
    if (std::holds_alternative<ZeroSourceWork>(work.operation)) return;
    const auto count = work_rows(work).size();
    if (count > plan.resident_capacity())
        throw std::invalid_argument("Qwen4Exp work exceeds resident capacity");
    std::visit(
        [&](auto& operation) {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (!std::is_same_v<T, ContextWork>) {
                bool decode = std::is_same_v<T, MtpWork>;
                if constexpr (std::is_same_v<T, ForwardWork>)
                    decode = operation.kind == ForwardKind::Ordinary;
                if constexpr (std::is_same_v<T, MtpWork> || std::is_same_v<T, ForwardWork>) {
                    if (operation.speculative) {
                        operation.shape = {operation.speculative->physical_rows,
                                           operation.speculative->owner_rows};
                        return;
                    }
                    if (decode && operation.shape.rows >= count &&
                        operation.shape.attention_rows >= count)
                        return;
                }
                const auto rows = static_cast<std::uint32_t>(count);
                operation.shape = decode ? plan.decode(rows, rows) : plan.exact(rows, rows);
            }
        },
        work.operation);
}

runtime::WorkPayloadCapacity WorkContract::payload_capacity(std::uint32_t rank_count) const {
    const std::size_t batch = shape.max_concurrency, chunk = shape.prefill_chunk;
    const auto header       = runtime::protocol::envelope_capacity(rank_count);
    const std::size_t pools = shape.draft_tokens ? 2 : 1;
    const auto actions      = [&](std::size_t rows, std::size_t tokens) {
        return context::write_action_capacity(rows, pools, tokens);
    };
    const auto payload = [&](std::size_t rows, std::size_t span, std::size_t token_bytes) {
        return header + actions(rows, span) + 144 + rows * (204 + token_bytes);
    };
    const std::size_t width = shape.draft_tokens + 1;
    // Presence, physical width, proposal depth, path and optional graph entry.
    constexpr std::size_t route_bytes = 1 + 4 + 4 + 1 + 1 + 4;
    const auto work =
        std::max({payload(1, chunk, 20 * chunk),
                  header + context::ragged_write_action_capacity(batch, pools, chunk) + 136 +
                      batch * 208 + 20 * chunk,
                  payload(batch, width, 16) + route_bytes,
                  payload(batch, control_token_limit, 8ULL * control_token_limit)});
    const auto context = header + context::action_batch_capacity() + 128 + 88 +
                         TokenCounts::encoded_capacity(public_tokens) + 16 * batch;
    const auto decision = header + 12 + batch * (20 + 4 * width * ((public_tokens + 31ULL) / 32));
    const auto commit   = header + 64 + batch * (64 + 20 * rank_count) + actions(batch, width);
    const auto context_rows = sizeof(Work) + sizeof(ContextWork) + sizeof(ResidencyBinding) +
                              4ULL * public_tokens + batch * sizeof(runtime::ResidencyId);
    const auto actions_storage = context::action_batch_storage_capacity() + 128;
    return {work,
            context,
            decision,
            commit,
            context_rows + actions_storage,
            context_rows + rank_count * actions_storage,
            9 + batch * (33 + 4 * width + 4 * shape.draft_tokens)};
}

void WorkContract::validate(const Work& work, runtime::FrameKind kind) const {
    if (std::holds_alternative<ZeroSourceWork>(work.operation)) {
        if (kind != runtime::FrameKind::Compute)
            throw std::invalid_argument("Qwen4Exp ZeroSourceWork requires a Compute frame");
        return;
    }
    if (const auto* context_op = std::get_if<ContextWork>(&work.operation)) {
        work_detail::validate_context_work(*context_op, kind, shape.max_concurrency, public_tokens,
                                           shape.max_context, shape.purpose, kPrefix);
        return;
    }
    const auto rows     = work_rows(work);
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    const bool control  = forward && forward->kind == ForwardKind::Control;
    if (kind != runtime::FrameKind::Compute || rows.empty() || rows.size() > shape.max_concurrency)
        throw std::invalid_argument("Qwen4Exp compute shape differs from its reservation");
    if (!batches || batches->resident_capacity() != shape.max_concurrency ||
        batches->attention_owners() != 1)
        throw std::logic_error("Qwen4Exp work contract has no matching batch plan");
    const auto count  = static_cast<std::uint32_t>(rows.size());
    const bool decode = std::holds_alternative<MtpWork>(work.operation) ||
                        (forward && forward->kind == ForwardKind::Ordinary);
    const bool allow_graph = [&]() {
        if (const auto* m = std::get_if<MtpWork>(&work.operation)) return m->allow_graph;
        if (forward) return forward->allow_graph;
        return true;
    }();
    const bool effective_graph = shape.cuda_graph && allow_graph;
    const auto actual          = work_shape(work);
    const auto exact_shape     = batches->exact(count, count);
    const auto graph_shapes    = batches->graph_shapes();
    const bool valid_padded_graph =
        decode && effective_graph && actual.rows >= count && actual.attention_rows >= count &&
        std::binary_search(graph_shapes.begin(), graph_shapes.end(), actual);
    const auto expected = decode && effective_graph ? batches->decode(count, count) : exact_shape;
    if (actual != expected && !valid_padded_graph)
        throw std::invalid_argument("Qwen4Exp physical shape differs from prepared batch plan");
    const auto described = ExecutionTypes::describe_work(work);
    const auto& geometry = described.speculative;
    if (static_cast<bool>(geometry) != (decode && mtp && shape.draft_tokens))
        throw std::invalid_argument("Qwen4Exp speculative route does not match decode work");
    if (geometry) {
        const auto* proposal = std::get_if<MtpWork>(&work.operation);
        const auto& g        = *geometry;
        const auto depth     = proposal && !proposal->draft_extents.empty()
                                   ? *std::max_element(proposal->draft_extents.begin(),
                                                       proposal->draft_extents.end())
                                   : 0U;
        const speculative::RoundRoute route{{g.physical_rows, g.owner_rows},
                                            g.verify_width,
                                            g.mtp_steps,
                                            g.head_columns,
                                            g.graph_entry};
        route.validate(SpeculativeBackend::Mtp, shape.draft_tokens);
        const auto target = described.scheduled_positions;
        if ((proposal != nullptr) != (depth != 0) ||
            !route.covers(SpeculativeBackend::Mtp, depth) || route.shape != actual ||
            g.valid_target_tokens != target || g.owner_target_tokens.size() != 1 ||
            g.owner_target_tokens.front() != target ||
            effective_graph != route.graph_entry.has_value() ||
            (effective_graph ? (g.path != ExecutionPath::Graph && g.path != ExecutionPath::Mixed)
                             : g.path != ExecutionPath::Eager))
            throw std::invalid_argument("invalid Qwen4Exp speculative decode geometry");
        if (effective_graph) {
            if (!decode_routes) throw std::logic_error("Qwen4Exp Graph directory is missing");
            const auto ready = decode_routes->at(actual);
            if (std::ranges::find(ready, route) == ready.end())
                throw std::invalid_argument("Qwen4Exp speculative Graph route is not prepared");
        }
    }
    std::set<std::pair<std::uint64_t, std::uint64_t>> sequences;
    std::unordered_set<std::uint32_t> lanes, main_tables, mtp_tables;
    for (const auto& row : rows) {
        if (row.control_last_token.has_value() != control ||
            (control && !row.rope_positions.empty()))
            throw std::invalid_argument("Qwen4Exp control fields outside control work");
        work_detail::validate_member(row.member, shape.max_concurrency, kPrefix);
        if (row.states.empty() || !row.main_table.valid() || row.main_table.pool_id != 0)
            throw std::invalid_argument("Qwen4Exp work has invalid context selectors");
        if (mtp) {
            if (!row.mtp_table.valid() || row.mtp_table.pool_id != 1 ||
                row.mtp_frontier != (row.main_frontier ? row.main_frontier - 1 : 0))
                throw std::invalid_argument("Qwen4Exp work has an unaligned MTP history");
        } else if (row.mtp_table.valid() || row.mtp_frontier)
            throw std::invalid_argument("Qwen4Exp work refers to an absent MTP history");
        if (row.main_frontier > shape.max_context ||
            row.ids.size() > shape.max_context - row.main_frontier ||
            (!row.rope_positions.empty() && row.rope_positions.size() != 3 * row.ids.size()))
            throw std::invalid_argument("Qwen4Exp input window exceeds its shape");
        work_detail::validate_tokens(row.ids, vocabulary, kPrefix);
        if (control && !row.ids.empty())
            work_detail::validate_tokens(std::span<const TokenId>(row.ids).subspan(1),
                                         public_tokens, kPrefix);
        if (row.control_last_token)
            work_detail::validate_tokens({&*row.control_last_token, 1}, public_tokens, kPrefix);
        work_detail::validate_tokens(row.ple_raw_tail, vocabulary, kPrefix);
        for (auto position : row.rope_positions)
            if (position < 0) throw std::invalid_argument("negative Qwen4Exp RoPE position");
        if (mtp && row.main_frontier)
            for (auto position : row.previous_rope)
                if (position < 0)
                    throw std::invalid_argument("negative previous Qwen4Exp RoPE position");
        if (!sequences.emplace(row.member.sequence.value, row.member.sequence.generation).second ||
            !lanes.insert(row.member.residency.lane.value).second ||
            !main_tables.insert(row.main_table.index).second ||
            (mtp && !mtp_tables.insert(row.mtp_table.index).second))
            throw std::invalid_argument("Qwen4Exp batch rows have overlapping writes");
    }
    if (forward) {
        if (shape.purpose != EnginePurpose::Generation)
            throw std::invalid_argument("generation work is unavailable");
        const auto n = rows.front().ids.size();
        if (forward->kind != ForwardKind::Control && n > shape.prefill_chunk)
            throw std::invalid_argument("Qwen4Exp forward window exceeds its frame");
        if (forward->kind != ForwardKind::Prefill)
            for (const auto& row : rows)
                if (row.ids.size() != n)
                    throw std::invalid_argument("Qwen4Exp forward rows have different lengths");
        if (forward->visual) {
            const auto& use = forward->visual->window;
            if (!vision || rows.size() != 1 || !n || !use.id || !use.plan ||
                !work_detail::same_member(use.owner, rows.front().member) ||
                (forward->kind != ForwardKind::Prefill && forward->kind != ForwardKind::Replay) ||
                use.produce != bool(forward->visual->input))
                throw std::invalid_argument("Qwen4Exp Vision work differs from its window owner");
        }
        const bool sampling = forward->sample != SampleKind::None;
        switch (forward->kind) {
        case ForwardKind::Prefill: {
            std::size_t total = 0;
            bool any_sample   = false;
            for (const auto& row : rows) {
                total += row.ids.size();
                any_sample |= row.sample;
                if ((row.ids.empty() && (!row.sample || !row.main_frontier)) ||
                    (row.constrained && !row.sample))
                    throw std::invalid_argument("invalid Qwen4Exp prefill row");
            }
            work_detail::validate_state_overlaps(rows, true, kPrefix);
            if (total > shape.prefill_chunk ||
                forward->sample != (any_sample ? SampleKind::FirstToken : SampleKind::None))
                throw std::invalid_argument("invalid Qwen4Exp prefill work");
            break;
        }
        case ForwardKind::Replay:
            if (rows.size() != 1 || !n || sampling)
                throw std::invalid_argument("invalid Qwen4Exp replay work");
            break;
        case ForwardKind::Ordinary:
            if (n != 1 || forward->sample != SampleKind::NextToken)
                throw std::invalid_argument("invalid Qwen4Exp ordinary work");
            break;
        case ForwardKind::Control:
            if (!n || n > control_token_limit || sampling)
                throw std::invalid_argument("invalid Qwen4Exp control work");
            break;
        default:
            throw std::invalid_argument("invalid Qwen4Exp forward kind");
        }
        if (forward->sample != SampleKind::None && forward->sample != SampleKind::FirstToken &&
            forward->sample != SampleKind::NextToken)
            throw std::invalid_argument("invalid Qwen4Exp sample kind");
        if (forward->prefetch) {
            const auto& next = *forward->prefetch;
            work_detail::validate_member(next.member, shape.max_concurrency, kPrefix);
            if ((forward->kind != ForwardKind::Prefill && forward->kind != ForwardKind::Replay) ||
                !std::ranges::any_of(rows,
                                     [&](const WorkRow& row) {
                                         return work_detail::same_member(next.member, row.member) &&
                                                next.frontier == row.main_frontier + row.ids.size();
                                     }) ||
                next.ids.empty() || next.ids.size() > shape.prefill_chunk ||
                next.frontier > shape.max_context ||
                next.ids.size() > shape.max_context - next.frontier)
                throw std::invalid_argument("invalid Qwen4Exp PLE prefetch window");
            work_detail::validate_tokens(next.ids, vocabulary, kPrefix);
            work_detail::validate_tokens(next.raw_tail, vocabulary, kPrefix);
        }
    } else if (const auto* mtp_op = std::get_if<MtpWork>(&work.operation)) {
        if (shape.purpose != EnginePurpose::Generation || !mtp || !shape.draft_tokens ||
            mtp_op->draft_extents.size() != rows.size())
            throw std::invalid_argument("Qwen4Exp MTP work is unavailable");
        bool any = false;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto extent = mtp_op->draft_extents[i];
            if (rows[i].ids.size() != 1 || (extent && !rows[i].main_frontier) ||
                extent > shape.draft_tokens || extent >= shape.max_context - rows[i].main_frontier)
                throw std::invalid_argument("invalid Qwen4Exp MTP input extent");
            any |= extent != 0;
        }
        if (!any) throw std::invalid_argument("Qwen4Exp MTP work has no draft positions");
    } else {
        const auto& s = std::get<ScoreWork>(work.operation);
        if (shape.purpose != EnginePurpose::CausalScoring || s.row.ids.empty() ||
            s.row.ids.size() > shape.prefill_chunk || s.first_target_column > s.row.ids.size() ||
            s.targets.size() > s.row.ids.size() - s.first_target_column || s.row.constrained)
            throw std::invalid_argument("invalid Qwen4Exp scoring work");
        work_detail::validate_tokens(s.targets, public_tokens, kPrefix);
    }
}

void validate_decision_rows(const runtime::DecisionInput& input, std::uint32_t stage,
                            std::uint32_t vocabulary, std::span<const std::uint32_t> positions) {
    if (input.stage != stage) throw std::invalid_argument("Qwen4Exp decision stage differs");
    const auto words = (std::size_t(vocabulary) + 31) / 32;
    std::vector<std::uint8_t> seen(positions.size());
    for (const auto& row : input.rows) {
        if (row.member >= positions.size() || seen[row.member] || !positions[row.member] ||
            row.positions != positions[row.member] || row.words.size() != words * row.positions ||
            (row.positions < 32 && (row.dead_positions >> row.positions)))
            throw std::invalid_argument(
                "Qwen4Exp decision mask shape or membership is inconsistent");
        seen[row.member] = true;
    }
    for (std::size_t i = 0; i < positions.size(); ++i)
        if (bool(positions[i]) != seen[i])
            throw std::invalid_argument("Qwen4Exp decision omitted a member");
}

void WorkContract::validate(const Work& work, const runtime::DecisionRequest& request,
                            const runtime::DecisionInput& input) const {
    const auto* forward  = std::get_if<ForwardWork>(&work.operation);
    const auto* mtp_work = std::get_if<MtpWork>(&work.operation);
    work_detail::validate_decision_contract(
        work_rows(work), forward && forward->kind == ForwardKind::Prefill,
        mtp_work ? std::span<const std::uint32_t>(mtp_work->draft_extents)
                 : std::span<const std::uint32_t>{},
        request, input, public_tokens, kPrefix);
}

void WorkContract::validate(const Work& work, const Result& result, const Commit& commit) const {
    const auto* computed = std::get_if<ComputeResult>(&result);
    const bool scoring   = std::holds_alternative<ScoreWork>(work.operation);
    if ((scoring && !std::holds_alternative<ScoreResult>(result)) || (!scoring && !computed))
        throw std::logic_error("Qwen4Exp result kind differs from its work");
    validate_commit(
        work, computed ? std::span<const RowResult>(computed->rows) : std::span<const RowResult>{},
        commit);
}

void WorkContract::validate_commit(const Work& work, std::span<const RowResult> results,
                                   const Commit& commit) const {
    const auto* forward  = std::get_if<ForwardWork>(&work.operation);
    const auto* mtp_work = std::get_if<MtpWork>(&work.operation);
    work_detail::CommitValidationOptions opt;
    opt.is_prefill                   = forward && forward->kind == ForwardKind::Prefill;
    opt.is_scoring                   = std::holds_alternative<ScoreWork>(work.operation);
    opt.sampled_step                 = mtp_work || (forward && forward->sample != SampleKind::None);
    opt.top1_expected                = forward && forward->sample == SampleKind::NextToken &&
                                       shape.draft_tokens &&
                                       forward->vocab_mode !=
                                           static_cast<std::uint8_t>(CoupledVocabMode::Keys);
    opt.allow_speculative_dest_shift = true;
    opt.check_commit_state_overlaps  = true;
    opt.use_result_processed         = true;
    work_detail::validate_commit_contract(
        work_rows(work),
        mtp_work ? std::span<const std::uint32_t>(mtp_work->draft_extents)
                 : std::span<const std::uint32_t>{},
        results, commit, opt, kPrefix);
}

} // namespace ninfer::models::qwen4_exp
