#include "models/glm5next/wire.h"

#include "models/common/context/wire.h"
#include "models/common/parallel_wire.h"

#include <stdexcept>
#include <type_traits>

namespace ninfer::models::glm5next {
namespace {
using distributed::wire::Decoder;
using distributed::wire::Encoder;

void encode_row(Encoder& out, const WorkRow& r) {
    encode_execution_member(out, r.member);
    out.u64(r.states.size());
    for (const auto& [owner, state] : r.states) {
        out.u32(owner);
        encode_state_selectors(out, state);
    }
    encode_table_row(out, r.main_table);
    encode_table_row(out, r.mtp_table);
    out.u32(r.main_frontier);
    out.u32(r.mtp_frontier);
    out.u32(r.attention_rank);
    encode_int32_vec<TokenId>(out, r.ids);
    out.boolean(r.control_last_token.has_value());
    if (r.control_last_token) out.i32(*r.control_last_token);
    encode_sampling_parameters(out, r.sampling);
    out.u32(r.sampling_position);
    out.boolean(r.constrained);
    out.boolean(r.sample);
}

WorkRow decode_row(Decoder& in) {
    WorkRow r;
    r.member = decode_execution_member(in);
    for (auto count = in.count(20); count; --count) {
        const auto owner = in.u32();
        r.states.emplace(owner, decode_state_selectors(in));
    }
    r.main_table     = decode_table_row(in);
    r.mtp_table      = decode_table_row(in);
    r.main_frontier  = in.u32();
    r.mtp_frontier   = in.u32();
    r.attention_rank = in.u32();
    r.ids            = decode_int32_vec<TokenId>(in);
    if (in.boolean()) r.control_last_token = in.i32();
    r.sampling          = decode_sampling_parameters(in);
    r.sampling_position = in.u32();
    r.constrained       = in.boolean();
    r.sample            = in.boolean();
    return r;
}

void encode_rows(Encoder& out, const std::vector<WorkRow>& values) {
    out.u64(values.size());
    for (const auto& v : values) encode_row(out, v);
}

std::vector<WorkRow> decode_rows(Decoder& in) {
    std::vector<WorkRow> result(in.count(97));
    for (auto& value : result) value = decode_row(in);
    return result;
}

void encode_route(Encoder& out, const SpeculativeExecutionGeometry& g) {
    out.u32(g.verify_width);
    out.u32(g.mtp_steps);
    out.u32(g.head_columns);
    out.u8(static_cast<std::uint8_t>(g.path));
    out.boolean(g.graph_entry.has_value());
    if (g.graph_entry) out.u32(*g.graph_entry);
}

std::shared_ptr<const SpeculativeExecutionGeometry>
decode_route(Decoder& in, const BatchPlan& batch, std::span<const WorkRow> rows,
             std::span<const std::uint32_t> extents = {}) {
    if (!extents.empty() && extents.size() != rows.size())
        throw std::invalid_argument("GLM decode extents differ from membership");
    auto g           = std::make_shared<SpeculativeExecutionGeometry>();
    g->physical_rows = batch.shape.rows;
    g->owner_rows    = batch.shape.attention_rows;
    g->verify_width  = in.u32();
    g->mtp_steps     = in.u32();
    g->head_columns  = in.u32();
    g->path          = static_cast<ExecutionPath>(in.u8());
    if (in.boolean()) g->graph_entry = in.u32();
    g->owner_target_tokens.resize(batch.owners.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto n = 1ULL + (extents.empty() ? 0 : extents[i]);
        g->valid_target_tokens += n;
        g->owner_target_tokens.at(rows[i].attention_rank) += n;
    }
    return g;
}
} // namespace

void encode_work(Encoder& out, const Work& work, std::uint32_t rank) {
    out.u32(rank);
    context::encode_actions(out, local_actions(work.actions, rank));
    std::visit(
        [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, ForwardWork>) {
                out.u8(1);
                encode_batch_plan(out, v.batch);
                out.u8(static_cast<std::uint8_t>(v.kind));
                out.u8(static_cast<std::uint8_t>(v.sample));
                encode_rows(out, v.rows);
                out.boolean(bool(v.speculative));
                if (v.speculative) encode_route(out, *v.speculative);
                out.boolean(v.visual.has_value());
                if (v.visual) {
                    out.u64(v.visual->window.id);
                    out.boolean(v.visual->window.produce);
                }
                out.boolean(v.allow_graph);
                out.u32(v.domain_max_tokens);
                out.u32(v.mtp_rounds);
                out.u32(v.mtp_max_tokens);
                out.u32(v.vocab_slot_cols);
                out.u8(v.vocab_mode);
            } else if constexpr (std::is_same_v<T, SpeculativeWork>) {
                out.u8(2);
                encode_batch_plan(out, v.batch);
                encode_rows(out, v.rows);
                encode_int32_vec<std::uint32_t>(out, v.draft_extents);
                encode_route(out, *v.speculative);
                out.boolean(v.allow_graph);
                out.u32(v.domain_max_tokens);
                out.u32(v.mtp_rounds);
                out.u32(v.mtp_max_tokens);
                out.u32(v.vocab_slot_cols);
                out.u8(v.vocab_mode);
            } else if constexpr (std::is_same_v<T, ContextWork>) {
                out.u8(3);
                out.u64(v.bindings.size());
                for (const auto& binding : v.bindings) {
                    encode_execution_member(out, binding.member);
                    encode_token_counts(out, binding.counts);
                }
                out.u64(v.releases.size());
                for (auto id : v.releases) encode_residency(out, id);
            } else if constexpr (std::is_same_v<T, ScoreWork>) {
                out.u8(4);
                encode_batch_plan(out, v.batch);
                encode_row(out, v.row);
                encode_int32_vec<TokenId>(out, v.targets);
                out.u32(v.first_target_column);
            } else {
                out.u8(5);
                out.boolean(v.auto_retire);
                out.u32(v.domain_max_tokens);
                out.u32(v.rounds);
                out.u32(v.mtp_rounds);
                out.u32(v.mtp_max_tokens);
                out.u32(v.vocab_slot_cols);
                out.u8(v.vocab_mode);
            }
        },
        work.operation);
}

Work decode_work(Decoder& in, const VisionInputBindings& inputs) {
    Work work;
    const auto rank = in.u32();
    work.actions.emplace(rank, context::decode_actions(in));
    switch (in.u8()) {
    case 1: {
        ForwardWork v;
        v.batch  = decode_batch_plan(in);
        v.kind   = static_cast<ForwardKind>(in.u8());
        v.sample = static_cast<SampleKind>(in.u8());
        v.rows   = decode_rows(in);
        if (in.boolean()) v.speculative = decode_route(in, v.batch, v.rows);
        if (in.boolean()) {
            const auto id = in.u64();
            v.visual      = inputs.get(id, in.boolean());
        }
        v.allow_graph       = in.boolean();
        v.domain_max_tokens = in.u32();
        v.mtp_rounds        = in.u32();
        v.mtp_max_tokens    = in.u32();
        v.vocab_slot_cols   = in.u32();
        v.vocab_mode        = in.u8();
        work.operation      = std::move(v);
        break;
    }
    case 2: {
        SpeculativeWork v;
        v.batch             = decode_batch_plan(in);
        v.rows              = decode_rows(in);
        v.draft_extents     = decode_int32_vec<std::uint32_t>(in);
        v.speculative       = decode_route(in, v.batch, v.rows, v.draft_extents);
        v.allow_graph       = in.boolean();
        v.domain_max_tokens = in.u32();
        v.mtp_rounds        = in.u32();
        v.mtp_max_tokens    = in.u32();
        v.vocab_slot_cols   = in.u32();
        v.vocab_mode        = in.u8();
        work.operation      = std::move(v);
        break;
    }
    case 3: {
        ContextWork v;
        v.bindings.resize(in.count(36));
        for (auto& binding : v.bindings) {
            binding.member = decode_execution_member(in);
            binding.counts = decode_token_counts(in);
        }
        v.releases.resize(in.count(12));
        for (auto& id : v.releases) id = decode_residency(in);
        work.operation = std::move(v);
        break;
    }
    case 4: {
        ScoreWork v;
        v.batch               = decode_batch_plan(in);
        v.row                 = decode_row(in);
        v.targets             = decode_int32_vec<TokenId>(in);
        v.first_target_column = in.u32();
        work.operation        = std::move(v);
        break;
    }
    case 5: {
        ZeroSourceWork v;
        v.auto_retire       = in.boolean();
        v.domain_max_tokens = in.u32();
        v.rounds            = std::max<std::uint32_t>(1U, in.u32());
        v.mtp_rounds        = in.u32();
        v.mtp_max_tokens    = in.u32();
        v.vocab_slot_cols   = in.u32();
        v.vocab_mode        = in.u8();
        work.operation      = std::move(v);
        break;
    }
    default:
        throw std::invalid_argument("unknown GLM5Next work kind");
    }
    return work;
}

void encode_commit(Encoder& out, const Commit& commit, std::uint32_t rank) {
    out.u32(rank);
    out.u64(commit.rows.size());
    for (const auto& r : commit.rows) {
        encode_execution_member(out, r.member);
        out.u64(r.states.size());
        for (const auto& [owner, state] : r.states) {
            out.u32(owner);
            encode_state_selectors(out, state);
        }
        out.u32(r.accepted);
        out.boolean(r.terminal);
        out.boolean(r.cancelled);
        out.boolean(r.failed);
    }
    context::encode_actions(out, local_actions(commit.actions, rank));
}

Commit decode_commit(Decoder& in) {
    Commit result;
    const auto rank = in.u32();
    result.rows.resize(in.count(51));
    for (auto& r : result.rows) {
        r.member = decode_execution_member(in);
        for (auto count = in.count(20); count; --count) {
            const auto owner = in.u32();
            r.states.emplace(owner, decode_state_selectors(in));
        }
        r.accepted  = in.u32();
        r.terminal  = in.boolean();
        r.cancelled = in.boolean();
        r.failed    = in.boolean();
    }
    result.actions.emplace(rank, context::decode_actions(in));
    return result;
}

} // namespace ninfer::models::glm5next
