#include "models/qwen4/work.h"
#include "models/common/context/wire.h"
#include "runtime/executor/protocol.h"

#include <algorithm>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <type_traits>

namespace ninfer::models::qwen4 {

std::shared_ptr<const speculative::DecodeGraphRoutes>
make_decode_routes(const ExecutionShape& shape, const BatchExecutionPlan& batches) {
    if (batches.graph_shapes().empty()) return {};
    const std::array narrow_widths{4U, shape.draft_tokens + 1};
    const auto widths = shape.narrow_dflash_targets ? std::span<const std::uint32_t>(narrow_widths)
                                                    : std::span<const std::uint32_t>{};
    return std::make_shared<const speculative::DecodeGraphRoutes>(batches, shape.speculative,
                                                                  shape.draft_tokens, widths);
}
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
            } else if constexpr (std::is_same_v<T, SpeculativeWork>) {
                result.speculative = op.speculative;
                result.kind        = ExecutionKind::Decode;
                result.rows = result.input_tokens = op.rows.size();
                for (const auto extent : op.draft_extents) result.scheduled_positions += extent + 1;
            } else if constexpr (std::is_same_v<T, ScoreWork>) {
                result.kind         = ExecutionKind::Score;
                result.rows         = 1;
                result.input_tokens = result.scheduled_positions = op.row.ids.size();
            }
        },
        work.operation);
    return result;
}

namespace {
bool same_member(const runtime::ExecutionMember& a, const runtime::ExecutionMember& b) {
    return a.sequence == b.sequence && a.residency == b.residency;
}

void member(const runtime::ExecutionMember& value, std::uint32_t lanes) {
    if (!value.sequence.value || !value.sequence.generation ||
        value.residency.lane.value >= lanes || !value.residency.generation)
        throw std::invalid_argument("invalid Qwen4 execution member");
}

void tokens(std::span<const TokenId> values, std::uint32_t vocabulary) {
    for (auto value : values)
        if (value < 0 || static_cast<std::uint32_t>(value) >= vocabulary)
            throw std::invalid_argument("Qwen4 token " + std::to_string(value) +
                                        " is outside vocabulary size " +
                                        std::to_string(vocabulary));
}
} // namespace

std::span<const WorkRow> work_rows(const Work& work) {
    return std::visit(
        [](const auto& operation) -> std::span<const WorkRow> {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (std::is_same_v<T, ForwardWork> || std::is_same_v<T, SpeculativeWork>)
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
                throw std::logic_error("Qwen4 Context work has no computation shape");
            else
                return operation.shape;
        },
        work.operation);
}

void plan_work_batch(Work& work, const BatchExecutionPlan& plan) {
    const auto count = work_rows(work).size();
    if (count > plan.resident_capacity())
        throw std::invalid_argument("Qwen4 work exceeds resident capacity");
    std::visit(
        [&](auto& operation) {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (!std::is_same_v<T, ContextWork>) {
                bool decode = std::is_same_v<T, SpeculativeWork>;
                if constexpr (std::is_same_v<T, ForwardWork>)
                    decode = operation.kind == ForwardKind::Ordinary;
                if constexpr (std::is_same_v<T, SpeculativeWork> ||
                              std::is_same_v<T, ForwardWork>) {
                    if (operation.speculative) {
                        operation.shape = {operation.speculative->physical_rows,
                                           operation.speculative->owner_rows};
                        return;
                    }
                }
                const auto rows = static_cast<std::uint32_t>(count);
                operation.shape = decode ? plan.decode(rows, rows) : plan.exact(rows, rows);
            }
        },
        work.operation);
}

const context::ContextActions& local_actions(const ContextActions& actions, std::uint32_t rank) {
    const auto found = actions.find(rank);
    static const context::ContextActions empty;
    return found == actions.end() ? empty : found->second;
}

runtime::WorkPayloadCapacity WorkContract::payload_capacity(std::uint32_t rank_count) const {
    const std::size_t batch = shape.max_concurrency, chunk = shape.prefill_chunk;
    const auto header       = runtime::protocol::envelope_capacity(rank_count);
    const std::size_t pools = mtp ? 2 : 1;
    const auto actions      = [&](std::size_t rows, std::size_t tokens) {
        return context::write_action_capacity(rows, pools, tokens);
    };
    const auto payload = [&](std::size_t rows, std::size_t span, std::size_t token_bytes) {
        return header + actions(rows, span) + 136 + rows * (206 + token_bytes);
    };
    const std::size_t width = shape.draft_tokens + 1;
    // Presence, target width, proposal geometry, path and optional graph entry.
    constexpr std::size_t route_bytes = 1 + 4 + 4 + 4 + 1 + 1 + 4;
    const auto work =
        std::max({payload(1, chunk, 20 * chunk),
                  header + context::ragged_write_action_capacity(batch, pools, chunk) + 136 +
                      batch * 210 + 20 * chunk,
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
    const auto rows     = work_rows(work);
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    const bool control  = forward && forward->kind == ForwardKind::Control;
    if (!std::holds_alternative<ContextWork>(work.operation)) {
        if (kind != runtime::FrameKind::Compute || rows.empty() ||
            rows.size() > shape.max_concurrency)
            throw std::invalid_argument("Qwen4 compute shape differs from its reservation");
        if (!batches || batches->resident_capacity() != shape.max_concurrency ||
            batches->attention_owners() != 1)
            throw std::logic_error("Qwen4 work contract has no matching batch plan");
        const auto count  = static_cast<std::uint32_t>(rows.size());
        const bool decode = std::holds_alternative<SpeculativeWork>(work.operation) ||
                            (forward && forward->kind == ForwardKind::Ordinary);
        const auto expected = decode ? batches->decode(count, count) : batches->exact(count, count);
        if (work_shape(work) != expected)
            throw std::invalid_argument("Qwen4 physical shape differs from prepared batch plan");
        const auto described = ExecutionTypes::describe_work(work);
        const auto& geometry = described.speculative;
        if (static_cast<bool>(geometry) != (decode && shape.draft_tokens))
            throw std::invalid_argument("Qwen4 speculative route does not match decode work");
        if (geometry) {
            const auto* proposal = std::get_if<SpeculativeWork>(&work.operation);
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
            route.validate(shape.speculative, shape.draft_tokens);
            const auto target = described.scheduled_positions;
            if ((proposal != nullptr) != (depth != 0) || !route.covers(shape.speculative, depth) ||
                route.shape != expected || g.valid_target_tokens != target ||
                g.owner_target_tokens.size() != 1 || g.owner_target_tokens.front() != target ||
                shape.cuda_graph != route.graph_entry.has_value() ||
                (shape.cuda_graph
                     ? (g.path != ExecutionPath::Graph && g.path != ExecutionPath::Mixed)
                     : g.path != ExecutionPath::Eager))
                throw std::invalid_argument("invalid Qwen4 speculative decode geometry");
            if (shape.cuda_graph) {
                if (!decode_routes) throw std::logic_error("Qwen4 Graph directory is missing");
                const auto ready = decode_routes->at(expected);
                if (std::ranges::find(ready, route) == ready.end())
                    throw std::invalid_argument("Qwen4 speculative Graph route is not prepared");
            }
        }
        std::set<std::pair<std::uint64_t, std::uint64_t>> sequences;
        std::unordered_set<std::uint32_t> lanes, main_tables, mtp_tables;
        for (std::size_t b = 0; b < rows.size(); ++b) {
            const auto& row = rows[b];
            if (row.control_last_token.has_value() != control ||
                (control && !row.rope_positions.empty()))
                throw std::invalid_argument("Qwen4 control fields outside control work");
            member(row.member, shape.max_concurrency);
            if (row.states.empty() || !row.main_table.valid() || row.main_table.pool_id != 0)
                throw std::invalid_argument("Qwen4 work has invalid context selectors");
            if (mtp) {
                if (!row.mtp_table.valid() || row.mtp_table.pool_id != 1 ||
                    row.mtp_frontier != (row.main_frontier ? row.main_frontier - 1 : 0))
                    throw std::invalid_argument("Qwen4 work has an unaligned MTP history");
            } else if (row.mtp_table.valid() || row.mtp_frontier)
                throw std::invalid_argument("Qwen4 work refers to an absent MTP history");
            if (row.main_frontier > shape.max_context ||
                row.ids.size() > shape.max_context - row.main_frontier ||
                (!row.rope_positions.empty() && row.rope_positions.size() != 3 * row.ids.size()))
                throw std::invalid_argument("Qwen4 input window exceeds its shape");
            tokens(row.ids, vocabulary);
            if (control && !row.ids.empty())
                tokens(std::span<const TokenId>(row.ids).subspan(1), public_tokens);
            if (row.control_last_token) tokens({&*row.control_last_token, 1}, public_tokens);
            if (row.ple_raw_tail) tokens(*row.ple_raw_tail, vocabulary);
            for (auto position : row.rope_positions)
                if (position < 0) throw std::invalid_argument("negative Qwen4 RoPE position");
            if (mtp && row.main_frontier)
                for (auto position : row.previous_rope)
                    if (position < 0)
                        throw std::invalid_argument("negative previous Qwen4 RoPE position");
            if (!sequences.emplace(row.member.sequence.value, row.member.sequence.generation)
                     .second ||
                !lanes.insert(row.member.residency.lane.value).second ||
                !main_tables.insert(row.main_table.index).second ||
                (mtp && !mtp_tables.insert(row.mtp_table.index).second))
                throw std::invalid_argument("Qwen4 batch rows have overlapping writes");
        }
    }
    std::visit(
        [&](const auto& operation) {
            using T = std::decay_t<decltype(operation)>;
            if constexpr (std::is_same_v<T, ForwardWork>) {
                if (shape.purpose != EnginePurpose::Generation)
                    throw std::invalid_argument("generation work is unavailable");
                const auto count = rows.front().ids.size();
                if (operation.kind != ForwardKind::Control && count > shape.prefill_chunk)
                    throw std::invalid_argument("Qwen4 forward window exceeds its frame");
                if (operation.kind != ForwardKind::Prefill)
                    for (const auto& row : rows)
                        if (row.ids.size() != count)
                            throw std::invalid_argument(
                                "Qwen4 forward rows have different lengths");
                if (operation.visual) {
                    const auto& use = operation.visual->window;
                    if (!vision || rows.size() != 1 || !count || !use.id || !use.plan ||
                        use.owner.sequence != rows.front().member.sequence ||
                        use.owner.residency != rows.front().member.residency ||
                        (operation.kind != ForwardKind::Prefill &&
                         operation.kind != ForwardKind::Replay) ||
                        use.produce != bool(operation.visual->input))
                        throw std::invalid_argument(
                            "Qwen4 Vision work differs from its window owner");
                }
                const bool sampling = operation.sample != SampleKind::None;
                switch (operation.kind) {
                case ForwardKind::Prefill: {
                    std::size_t total = 0;
                    bool any_sample   = false;
                    std::unordered_map<std::uint32_t, std::unordered_set<std::int64_t>> reads,
                        writes;
                    for (const auto& row : rows) {
                        const bool updates = !row.ids.empty();
                        total += row.ids.size();
                        any_sample |= row.sample;
                        if ((!updates && (!row.sample || !row.main_frontier)) ||
                            (row.constrained && !row.sample))
                            throw std::invalid_argument("invalid Qwen4 prefill row");
                        for (const auto& [rank, offsets] : row.states) {
                            auto& rank_reads  = reads[rank];
                            auto& rank_writes = writes[rank];
                            if (rank_writes.contains(offsets.source) ||
                                (updates && (rank_writes.contains(offsets.destination) ||
                                             rank_reads.contains(offsets.destination))))
                                throw std::invalid_argument(
                                    "Qwen4 prefill rows have overlapping State writes");
                            rank_reads.insert(offsets.source);
                            if (updates) rank_writes.insert(offsets.destination);
                        }
                    }
                    if (total > shape.prefill_chunk ||
                        operation.sample !=
                            (any_sample ? SampleKind::FirstToken : SampleKind::None))
                        throw std::invalid_argument("invalid Qwen4 prefill work");
                    break;
                }
                case ForwardKind::Replay:
                    if (rows.size() != 1 || !count || sampling)
                        throw std::invalid_argument("invalid Qwen4 replay work");
                    break;
                case ForwardKind::Ordinary:
                    if (count != 1 || operation.sample != SampleKind::NextToken)
                        throw std::invalid_argument("invalid Qwen4 ordinary work");
                    break;
                case ForwardKind::Control:
                    if (!count || count > control_token_limit || sampling)
                        throw std::invalid_argument("invalid Qwen4 control work");
                    break;
                default:
                    throw std::invalid_argument("invalid Qwen4 forward kind");
                }
                if (operation.sample != SampleKind::None &&
                    operation.sample != SampleKind::FirstToken &&
                    operation.sample != SampleKind::NextToken)
                    throw std::invalid_argument("invalid Qwen4 sample kind");
                if (operation.prefetch) {
                    const auto& next = *operation.prefetch;
                    member(next.member, shape.max_concurrency);
                    if ((operation.kind != ForwardKind::Prefill &&
                         operation.kind != ForwardKind::Replay) ||
                        !std::ranges::any_of(rows,
                                             [&](const WorkRow& row) {
                                                 return same_member(next.member, row.member) &&
                                                        next.frontier ==
                                                            row.main_frontier + row.ids.size();
                                             }) ||
                        next.ids.empty() || next.ids.size() > shape.prefill_chunk ||
                        next.frontier > shape.max_context ||
                        next.ids.size() > shape.max_context - next.frontier)
                        throw std::invalid_argument("invalid Qwen4 PLE prefetch window");
                    tokens(next.ids, vocabulary);
                    tokens(next.raw_tail, vocabulary);
                }
            } else if constexpr (std::is_same_v<T, SpeculativeWork>) {
                if (shape.purpose != EnginePurpose::Generation || !shape.draft_tokens ||
                    operation.draft_extents.size() != rows.size())
                    throw std::invalid_argument("Qwen4 speculative work is unavailable");
                bool any = false;
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    const auto extent = operation.draft_extents[i];
                    const auto frontier = rows[i].main_frontier;
                    const auto room =
                        frontier < shape.max_context ? shape.max_context - frontier - 1 : 0U;
                    if (rows[i].ids.size() != 1 || (extent && mtp && !frontier) ||
                        extent > std::min(room, shape.draft_tokens) ||
                        (extent && shape.speculative == SpeculativeBackend::DFlash2 &&
                         shape.draft_tokens > room))
                        throw std::invalid_argument("invalid Qwen4 speculative input extent");
                    any |= extent != 0;
                }
                if (!any)
                    throw std::invalid_argument("Qwen4 speculative work has no draft positions");
            } else if constexpr (std::is_same_v<T, ScoreWork>) {
                if (shape.purpose != EnginePurpose::CausalScoring || operation.row.ids.empty() ||
                    operation.row.ids.size() > shape.prefill_chunk ||
                    operation.first_target_column > operation.row.ids.size() ||
                    operation.targets.size() >
                        operation.row.ids.size() - operation.first_target_column ||
                    operation.row.constrained)
                    throw std::invalid_argument("invalid Qwen4 scoring work");
                tokens(operation.targets, public_tokens);
            } else {
                if (kind != runtime::FrameKind::Context || operation.bindings.size() > 1 ||
                    operation.releases.size() > shape.max_concurrency)
                    throw std::invalid_argument("invalid Qwen4 context reservation");
                std::vector<std::uint32_t> installed, released;
                std::vector<std::pair<std::uint64_t, std::uint64_t>> sequences;
                installed.reserve(operation.bindings.size());
                released.reserve(operation.releases.size());
                sequences.reserve(operation.bindings.size());
                for (auto residency : operation.releases) {
                    if (residency.lane.value >= shape.max_concurrency || !residency.generation)
                        throw std::invalid_argument("invalid Qwen4 residency release");
                    released.push_back(residency.lane.value);
                }
                for (const auto& binding : operation.bindings) {
                    member(binding.member, shape.max_concurrency);
                    installed.push_back(binding.member.residency.lane.value);
                    sequences.emplace_back(binding.member.sequence.value,
                                           binding.member.sequence.generation);
                    binding.counts.validate(public_tokens, shape.max_context);
                    if (shape.purpose != EnginePurpose::Generation && !binding.counts.empty())
                        throw std::invalid_argument("scoring residency has generation counts");
                }
                const auto distinct = [](auto& values) {
                    std::sort(values.begin(), values.end());
                    return std::adjacent_find(values.begin(), values.end()) == values.end();
                };
                if (!distinct(released) || !distinct(installed) || !distinct(sequences))
                    throw std::invalid_argument("duplicate Qwen4 residency mutation");
            }
        },
        work.operation);
}

void validate_decision_rows(const runtime::DecisionInput& input, std::uint32_t stage,
                            std::uint32_t vocabulary, std::span<const std::uint32_t> positions) {
    if (input.stage != stage) throw std::invalid_argument("Qwen4 decision stage differs");
    const auto words = (std::size_t(vocabulary) + 31) / 32;
    std::vector<std::uint8_t> seen(positions.size());
    for (const auto& row : input.rows) {
        if (row.member >= positions.size() || seen[row.member] || !positions[row.member] ||
            row.positions != positions[row.member] || row.words.size() != words * row.positions ||
            (row.positions < 32 && (row.dead_positions >> row.positions)))
            throw std::invalid_argument("Qwen4 decision mask shape or membership is inconsistent");
        seen[row.member] = true;
    }
    for (std::size_t i = 0; i < positions.size(); ++i)
        if (bool(positions[i]) != seen[i])
            throw std::invalid_argument("Qwen4 decision omitted a member");
}

void WorkContract::validate(const Work& work, const runtime::DecisionRequest& request,
                            const runtime::DecisionInput& input) const {
    const auto rows = work_rows(work);
    std::vector<std::uint32_t> positions(rows.size());
    const auto* proposal   = std::get_if<SpeculativeWork>(&work.operation);
    const auto* forward    = std::get_if<ForwardWork>(&work.operation);
    const bool prefill     = forward && forward->kind == ForwardKind::Prefill;
    const auto constrained = [&](std::size_t b) {
        return rows[b].constrained && (!prefill || rows[b].sample);
    };
    if (request.vocabulary != public_tokens)
        throw std::invalid_argument("Qwen4 decision request differs from its work");
    for (const auto& row : request.rows) {
        if (row.member >= rows.size() || !constrained(row.member) || positions[row.member])
            throw std::invalid_argument("Qwen4 decision request has an unexpected member");
        const auto verified = proposal ? proposal->draft_extents.at(row.member) : 0U;
        if (row.drafts.size() != verified)
            throw std::invalid_argument("Qwen4 grammar request differs from its verified prefix");
        positions[row.member] = verified + 1;
    }
    for (std::size_t i = 0; i < rows.size(); ++i)
        if (constrained(i) != bool(positions[i]))
            throw std::invalid_argument("incomplete Qwen4 decision request");
    validate_decision_rows(input, request.stage, public_tokens, {positions.data(), rows.size()});
}

void WorkContract::validate(const Work& work, const Result& result, const Commit& commit) const {
    const auto* computed = std::get_if<ComputeResult>(&result);
    const bool scoring   = std::holds_alternative<ScoreWork>(work.operation);
    if ((scoring && !std::holds_alternative<ScoreResult>(result)) || (!scoring && !computed))
        throw std::logic_error("Qwen4 result kind differs from its work");
    validate_commit(
        work, computed ? std::span<const RowResult>(computed->rows) : std::span<const RowResult>{},
        commit);
}

void WorkContract::validate_commit(const Work& work, std::span<const RowResult> results,
                                   const Commit& commit) const {
    const auto rows      = work_rows(work);
    const auto* forward  = std::get_if<ForwardWork>(&work.operation);
    const auto* proposal = std::get_if<SpeculativeWork>(&work.operation);
    const bool scoring   = std::holds_alternative<ScoreWork>(work.operation);
    const bool sampled   = proposal || (forward && forward->sample != SampleKind::None);
    const bool prefill   = forward && forward->kind == ForwardKind::Prefill;
    if (commit.rows.size() != rows.size() || (!scoring && results.size() != rows.size()))
        throw std::logic_error("Qwen4 commit rows differ from its result");
    std::unordered_map<std::uint32_t, std::unordered_set<std::int64_t>> reads, writes;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const auto& row    = commit.rows[b];
        const auto& source = rows[b];
        if (!same_member(row.member, source.member) || row.states.size() != source.states.size())
            throw std::logic_error("Qwen4 commit differs from its work");
        for (const auto& [rank, offsets] : row.states) {
            const auto previous = source.states.at(rank);
            if (offsets.source != previous.source ||
                (!proposal && offsets.destination != previous.destination))
                throw std::logic_error("Qwen4 commit changes its prepared State binding");
        }
        if (!scoring) {
            const auto& output = results[b];
            const auto drafts  = proposal ? proposal->draft_extents[b] : 0U;
            const bool top1 =
                forward && forward->sample == SampleKind::NextToken && shape.draft_tokens;
            const auto valid = [](float p) { return p >= 0.0f && p <= 1.0f; };
            if (output.drafts != drafts || output.draft_confidences.size() != drafts ||
                !std::ranges::all_of(output.draft_confidences, valid) ||
                output.target_top1_probability.has_value() != top1 ||
                (top1 && !valid(*output.target_top1_probability)))
                throw std::invalid_argument("Qwen4 result probabilities differ from its work");
        }
        if (proposal && (results[b].accepted_drafts > results[b].drafts ||
                         results[b].tokens.size() != std::uint64_t(results[b].accepted_drafts) + 1))
            throw std::invalid_argument("Qwen4 acceptance result differs from its verified prefix");
        if (prefill && results[b].tokens.size() != std::size_t(source.sample))
            throw std::invalid_argument("Qwen4 prefill result changed its sampling membership");
        if (prefill ? source.sample : sampled) {
            const auto& output  = results[b];
            const auto produced = output.tokens.size();
            const auto reached  = produced < 32 ? (std::uint32_t(1) << produced) - 1 : UINT32_MAX;
            const bool failed   = (output.dead_positions & reached) != 0;
            if ((row.cancelled && row.failed) || (row.failed && !failed) ||
                ((row.cancelled || row.failed)
                     ? (!row.terminal || row.accepted != 0)
                     : (!row.accepted || row.accepted > produced ||
                        (!row.terminal && row.accepted != produced) || failed)))
                throw std::invalid_argument("invalid Qwen4 generated-prefix commit");
        } else {
            const auto processed = scoring ? source.ids.size() : results[b].processed;
            if (row.failed ||
                (row.cancelled ? (!row.terminal || row.accepted != 0) : row.accepted != processed))
                throw std::invalid_argument("invalid Qwen4 processed-input commit");
        }
        for (const auto& [rank, offsets] : row.states) {
            auto& rank_reads  = reads[rank];
            auto& rank_writes = writes[rank];
            if (rank_writes.contains(offsets.destination) || rank_writes.contains(offsets.source) ||
                rank_reads.contains(offsets.destination))
                throw std::invalid_argument("Qwen4 commit rows have overlapping writes");
            rank_reads.insert(offsets.source);
            rank_writes.insert(offsets.destination);
        }
    }
}

} // namespace ninfer::models::qwen4
