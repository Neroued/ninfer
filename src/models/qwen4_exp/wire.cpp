#include "models/qwen4_exp/wire.h"

#include "models/common/context/wire.h"
#include "models/common/parallel_wire.h"

#include <stdexcept>
#include <type_traits>

namespace ninfer::models::qwen4_exp {
namespace {
using distributed::wire::Decoder;
using distributed::wire::Encoder;

void encode_row(Encoder& out, const WorkRow& r, std::uint32_t rank) {
    encode_execution_member(out, r.member);
    encode_state_selectors(out, r.states.at(rank));
    encode_table_row(out, r.main_table);
    encode_table_row(out, r.mtp_table);
    out.u32(r.main_frontier);
    out.u32(r.mtp_frontier);
    out.i32(r.rope_delta);
    for (auto value : r.ple_raw_tail) out.i32(value);
    encode_int32_vec<TokenId>(out, r.ids);
    out.boolean(r.control_last_token.has_value());
    if (r.control_last_token) out.i32(*r.control_last_token);
    encode_int32_vec<std::int32_t>(out, r.rope_positions);
    for (auto value : r.previous_rope) out.i32(value);
    encode_sampling_parameters(out, r.sampling);
    out.u32(r.sampling_position);
    out.boolean(r.constrained);
    out.boolean(r.sample);
}

WorkRow decode_row(Decoder& in, std::uint32_t rank) {
    WorkRow r;
    r.member = decode_execution_member(in);
    r.states.emplace(rank, decode_state_selectors(in));
    r.main_table    = decode_table_row(in);
    r.mtp_table     = decode_table_row(in);
    r.main_frontier = in.u32();
    r.mtp_frontier  = in.u32();
    r.rope_delta    = in.i32();
    for (auto& value : r.ple_raw_tail) value = in.i32();
    r.ids = decode_int32_vec<TokenId>(in);
    if (in.boolean()) r.control_last_token = in.i32();
    r.rope_positions = decode_int32_vec<std::int32_t>(in);
    for (auto& value : r.previous_rope) value = in.i32();
    r.sampling          = decode_sampling_parameters(in);
    r.sampling_position = in.u32();
    r.constrained       = in.boolean();
    r.sample            = in.boolean();
    return r;
}

void encode_rows(Encoder& out, const std::vector<WorkRow>& values, std::uint32_t rank) {
    out.u64(values.size());
    for (const auto& v : values) encode_row(out, v, rank);
}

std::vector<WorkRow> decode_rows(Decoder& in, std::uint32_t rank) {
    std::vector<WorkRow> result(in.count(150));
    for (auto& value : result) value = decode_row(in, rank);
    return result;
}

void encode_route(Encoder& out, const SpeculativeExecutionGeometry& g) {
    out.u32(g.verify_width);
    out.u32(g.mtp_steps);
    out.u8(static_cast<std::uint8_t>(g.path));
    out.boolean(g.graph_entry.has_value());
    if (g.graph_entry) out.u32(*g.graph_entry);
}

std::shared_ptr<const SpeculativeExecutionGeometry>
decode_route(Decoder& in, PhysicalBatchShape shape, std::uint64_t positions) {
    auto g                 = std::make_shared<SpeculativeExecutionGeometry>();
    g->physical_rows       = shape.rows;
    g->owner_rows          = shape.attention_rows;
    g->valid_target_tokens = positions;
    g->owner_target_tokens = {positions};
    g->verify_width        = in.u32();
    g->mtp_steps           = in.u32();
    g->path                = static_cast<ExecutionPath>(in.u8());
    if (in.boolean()) g->graph_entry = in.u32();
    return g;
}
} // namespace

void encode_work(Encoder& out, const Work& work, const VisionInputBindings&, std::uint32_t rank,
                 bool include_vision) {
    out.u32(rank);
    context::encode_actions(out, local_actions(work.actions, rank));
    std::visit(
        [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, ForwardWork>) {
                out.u8(1);
                out.u32(v.shape.rows);
                out.u32(v.shape.attention_rows);
                out.u8(static_cast<std::uint8_t>(v.kind));
                out.u8(static_cast<std::uint8_t>(v.sample));
                out.boolean(v.allow_graph);
                out.u32(v.domain_max_tokens);
                out.u32(v.mtp_rounds);
                out.u32(v.mtp_max_tokens);
                out.u32(v.vocab_slot_cols);
                out.u8(v.vocab_mode);
                encode_rows(out, v.rows, rank);
                out.boolean(static_cast<bool>(v.speculative));
                if (v.speculative) encode_route(out, *v.speculative);
                const bool send_visual = include_vision && v.visual.has_value();
                out.boolean(send_visual);
                if (send_visual) {
                    out.u64(v.visual->window.id);
                    out.boolean(v.visual->window.produce);
                }
                out.boolean(v.prefetch.has_value());
                if (v.prefetch) {
                    encode_execution_member(out, v.prefetch->member);
                    out.u32(v.prefetch->frontier);
                    for (auto value : v.prefetch->raw_tail) out.i32(value);
                    encode_int32_vec<TokenId>(out, v.prefetch->ids);
                }
            } else if constexpr (std::is_same_v<T, MtpWork>) {
                out.u8(2);
                out.u32(v.shape.rows);
                out.u32(v.shape.attention_rows);
                out.boolean(v.allow_graph);
                out.u32(v.domain_max_tokens);
                out.u32(v.mtp_rounds);
                out.u32(v.mtp_max_tokens);
                out.u32(v.vocab_slot_cols);
                out.u8(v.vocab_mode);
                encode_rows(out, v.rows, rank);
                encode_int32_vec<std::uint32_t>(out, v.draft_extents);
                encode_route(out, *v.speculative);
            } else if constexpr (std::is_same_v<T, ContextWork>) {
                out.u8(3);
                out.u64(v.bindings.size());
                for (const auto& binding : v.bindings) {
                    encode_execution_member(out, binding.member);
                    encode_sampling_parameters(out, binding.sampling);
                    encode_token_counts(out, binding.counts);
                }
                out.u64(v.releases.size());
                for (auto id : v.releases) encode_residency(out, id);
            } else if constexpr (std::is_same_v<T, ScoreWork>) {
                out.u8(4);
                out.u32(v.shape.rows);
                out.u32(v.shape.attention_rows);
                encode_row(out, v.row, rank);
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
        v.shape             = {in.u32(), in.u32()};
        v.kind              = static_cast<ForwardKind>(in.u8());
        v.sample            = static_cast<SampleKind>(in.u8());
        v.allow_graph       = in.boolean();
        v.domain_max_tokens = in.u32();
        v.mtp_rounds        = in.u32();
        v.mtp_max_tokens    = in.u32();
        v.vocab_slot_cols   = in.u32();
        v.vocab_mode        = in.u8();
        v.rows              = decode_rows(in, rank);
        if (in.boolean()) v.speculative = decode_route(in, v.shape, v.rows.size());
        if (in.boolean()) {
            const auto id = in.u64();
            v.visual      = inputs.get(id, in.boolean());
        }
        if (in.boolean()) {
            v.prefetch.emplace();
            v.prefetch->member   = decode_execution_member(in);
            v.prefetch->frontier = in.u32();
            for (auto& value : v.prefetch->raw_tail) value = in.i32();
            v.prefetch->ids = decode_int32_vec<TokenId>(in);
        }
        work.operation = std::move(v);
        break;
    }
    case 2: {
        const PhysicalBatchShape shape{in.u32(), in.u32()};
        const bool allow_graph              = in.boolean();
        const std::uint32_t dom_max_tokens  = in.u32();
        const std::uint32_t mtp_rounds      = in.u32();
        const std::uint32_t mtp_max_tokens  = in.u32();
        const std::uint32_t vocab_slot_cols = in.u32();
        const std::uint8_t vocab_mode       = in.u8();
        MtpWork v{decode_rows(in, rank), decode_int32_vec<std::uint32_t>(in), shape};
        v.allow_graph       = allow_graph;
        v.domain_max_tokens = dom_max_tokens;
        v.mtp_rounds        = mtp_rounds;
        v.mtp_max_tokens    = mtp_max_tokens;
        v.vocab_slot_cols   = vocab_slot_cols;
        v.vocab_mode        = vocab_mode;
        std::uint64_t positions = v.rows.size();
        for (auto n : v.draft_extents) positions += n;
        v.speculative  = decode_route(in, shape, positions);
        work.operation = std::move(v);
        break;
    }
    case 3: {
        ContextWork v;
        v.bindings.resize(in.count(68));
        for (auto& binding : v.bindings) {
            binding.member   = decode_execution_member(in);
            binding.sampling = decode_sampling_parameters(in);
            binding.counts   = decode_token_counts(in);
        }
        v.releases.resize(in.count(12));
        for (auto& id : v.releases) id = decode_residency(in);
        work.operation = std::move(v);
        break;
    }
    case 4: {
        ScoreWork v;
        v.shape               = {in.u32(), in.u32()};
        v.row                 = decode_row(in, rank);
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
        work.operation      = v;
        break;
    }
    default:
        throw std::invalid_argument("unknown Qwen4Exp work kind");
    }
    return work;
}

void encode_commit(Encoder& out, const Commit& commit, std::uint32_t rank) {
    out.u32(rank);
    out.u64(commit.rows.size());
    for (const auto& r : commit.rows) {
        encode_execution_member(out, r.member);
        encode_state_selectors(out, r.states.at(rank));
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
    result.rows.resize(in.count(43));
    for (auto& r : result.rows) {
        r.member = decode_execution_member(in);
        r.states.emplace(rank, decode_state_selectors(in));
        r.accepted  = in.u32();
        r.terminal  = in.boolean();
        r.cancelled = in.boolean();
        r.failed    = in.boolean();
    }
    result.actions.emplace(rank, context::decode_actions(in));
    return result;
}

} // namespace ninfer::models::qwen4_exp
