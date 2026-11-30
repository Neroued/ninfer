#include "models/common/parallel_wire.h"

namespace ninfer::models {
namespace {
using distributed::wire::Encoder;
using distributed::wire::Decoder;

void shape(Encoder& out, const artifact::Shape& v) {
    out.u64(v.size());
    for (auto x : v) out.u64(x);
}

artifact::Shape shape(Decoder& in) {
    artifact::Shape v(in.count(8));
    for (auto& x : v) x = in.u64();
    return v;
}
} // namespace

void encode_residency(Encoder& out, runtime::ResidencyId id) {
    out.u32(id.lane.value);
    out.u64(id.generation);
}

runtime::ResidencyId decode_residency(Decoder& in) { return {{in.u32()}, in.u64()}; }

void encode_execution_member(Encoder& out, const runtime::ExecutionMember& m) {
    out.u64(m.sequence.value);
    out.u64(m.sequence.generation);
    encode_residency(out, m.residency);
}

runtime::ExecutionMember decode_execution_member(Decoder& in) {
    return {{in.u64(), in.u64()}, decode_residency(in)};
}

void encode_state_selectors(Encoder& out, context::StateSelectors s) {
    out.i64(s.source);
    out.i64(s.destination);
}

context::StateSelectors decode_state_selectors(Decoder& in) { return {in.i64(), in.i64()}; }

void encode_table_row(Encoder& out, context::TableRow s) {
    out.u32(s.pool_id);
    out.u32(s.index);
    out.u32(s.generation);
}

context::TableRow decode_table_row(Decoder& in) { return {in.u32(), in.u32(), in.u32()}; }

void encode_sampling_parameters(Encoder& out, const ResolvedSamplingParameters& p) {
    out.f32(p.temperature);
    out.i32(p.top_k);
    out.f32(p.top_p);
    out.f32(p.min_p);
    out.f32(p.presence_penalty);
    out.f32(p.frequency_penalty);
    out.u64(p.seed);
}

ResolvedSamplingParameters decode_sampling_parameters(Decoder& in) {
    return {in.f32(), in.i32(), in.f32(), in.f32(), in.f32(), in.f32(), in.u64()};
}

void encode_batch_plan(Encoder& out, const BatchPlan& plan) {
    out.u32(plan.shape.rows);
    out.u32(plan.shape.attention_rows);
    encode_int32_vec<std::uint32_t>(out, plan.members);
    out.u64(plan.owners.size());
    for (auto range : plan.owners) {
        out.u32(range.begin);
        out.u32(range.size);
    }
}

BatchPlan decode_batch_plan(Decoder& in) {
    BatchPlan plan;
    plan.shape   = {in.u32(), in.u32()};
    plan.members = decode_int32_vec<std::uint32_t>(in);
    plan.owners.resize(in.count(8));
    for (auto& range : plan.owners) range = {in.u32(), in.u32()};
    return plan;
}

void encode_result(Encoder& out, const Result& result) {
    std::visit(
        [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, ComputeResult>) {
                out.u8(1);
                out.u64(v.rows.size());
                for (const auto& r : v.rows) {
                    out.u32(r.processed);
                    out.u32(r.drafts);
                    out.u32(r.accepted_drafts);
                    encode_int32_vec<TokenId>(out, r.tokens);
                    out.u32(r.dead_positions);
                    out.u64(r.draft_confidences.size());
                    for (const auto value : r.draft_confidences) out.f32(value);
                    out.boolean(r.target_top1_probability.has_value());
                    if (r.target_top1_probability) out.f32(*r.target_top1_probability);
                }
            } else if constexpr (std::is_same_v<T, ContextResult>) {
                out.u8(2);
                out.u64(v.transfers.size());
                for (const auto& t : v.transfers) {
                    out.boolean(t.resource.pool.has_value());
                    if (t.resource.pool) out.u16(t.resource.pool->index);
                    out.u8(static_cast<std::uint8_t>(t.direction));
                    out.u32(t.image_count);
                    out.u32(t.page_groups);
                    out.u64(t.work.payload_bytes);
                    out.u32(t.work.copy_operations);
                    out.u64(t.elapsed_ns);
                    out.u32(t.rank);
                    out.boolean(t.peer.has_value());
                    if (t.peer) {
                        out.u32(t.peer->source_rank);
                        out.u32(t.peer->destination_rank);
                    }
                }
            } else {
                out.u8(3);
                out.u32(v.processed);
                out.u64(v.logprobs.size());
                for (auto value : v.logprobs) out.f32(value);
            }
        },
        result);
}

Result decode_result(Decoder& in) {
    switch (in.u8()) {
    case 1: {
        ComputeResult v;
        v.rows.resize(in.count(33));
        for (auto& r : v.rows) {
            r.processed       = in.u32();
            r.drafts          = in.u32();
            r.accepted_drafts = in.u32();
            r.tokens          = decode_int32_vec<TokenId>(in);
            r.dead_positions  = in.u32();
            r.draft_confidences.resize(in.count(4));
            for (auto& value : r.draft_confidences) value = in.f32();
            if (in.boolean()) r.target_top1_probability = in.f32();
        }
        return v;
    }
    case 2: {
        ContextResult v;
        v.transfers.resize(in.count(35));
        for (auto& t : v.transfers) {
            if (in.boolean()) t.resource.pool = runtime::KvPoolId{in.u16()};
            t.direction   = static_cast<runtime::ContextTransferDirection>(in.u8());
            t.image_count = in.u32();
            t.page_groups = in.u32();
            t.work        = {in.u64(), in.u32()};
            t.elapsed_ns  = in.u64();
            t.rank        = in.u32();
            if (in.boolean()) t.peer = runtime::ContextPeerTransfer{in.u32(), in.u32()};
        }
        return v;
    }
    case 3: {
        ScoreResult v;
        v.processed = in.u32();
        v.logprobs.resize(in.count(4));
        for (auto& value : v.logprobs) value = in.f32();
        return v;
    }
    default:
        throw std::invalid_argument("unknown execution result kind");
    }
}

void encode_batch_execution_spec(Encoder& out, const BatchExecutionSpec& spec) {
    out.u32(spec.resident_capacity);
    out.u32(spec.attention_owners);
    out.u64(spec.graph_rows.size());
    for (auto rows : spec.graph_rows) out.u32(rows);
}

BatchExecutionSpec decode_batch_execution_spec(Decoder& in) {
    BatchExecutionSpec spec;
    spec.resident_capacity = in.u32();
    spec.attention_owners  = in.u32();
    spec.graph_rows.resize(in.count(4));
    for (auto& rows : spec.graph_rows) rows = in.u32();
    return spec;
}

void encode_token_counts(Encoder& out, const TokenCounts& counts) {
    const auto& values = counts.storage();
    out.u8(static_cast<std::uint8_t>(values.index()));
    if (const auto* sparse = std::get_if<TokenCounts::Sparse>(&values)) {
        out.u64(sparse->size());
        for (auto [token, count] : *sparse) {
            out.i32(token);
            out.i32(count);
        }
    } else if (const auto* dense = std::get_if<TokenCounts::Dense>(&values)) {
        out.u64(dense->size());
        for (auto count : *dense) out.i32(count);
    }
}

TokenCounts decode_token_counts(Decoder& in) {
    switch (in.u8()) {
    case 0:
        return {};
    case 1: {
        TokenCounts::Sparse values(in.count(8));
        for (auto& value : values) value = {in.i32(), in.i32()};
        return TokenCounts(std::move(values));
    }
    case 2: {
        TokenCounts::Dense values(in.count(4));
        for (auto& value : values) value = in.i32();
        return TokenCounts(std::move(values));
    }
    default:
        throw std::invalid_argument("unknown token counts encoding");
    }
}

void encode_expert_partitions(Encoder& out, std::span<const ExpertPartition> partitions) {
    out.u64(partitions.size());
    for (const auto& bank : partitions) {
        out.u32(bank.intermediate.begin);
        out.u32(bank.intermediate.size);
        out.u64(bank.ids.size());
        for (auto id : bank.ids) out.u32(id);
    }
}

std::vector<ExpertPartition> decode_expert_partitions(Decoder& in) {
    std::vector<ExpertPartition> partitions(in.count(16));
    for (auto& bank : partitions) {
        bank.intermediate = {in.u32(), in.u32()};
        bank.ids.resize(in.count(4));
        for (auto& id : bank.ids) id = in.u32();
    }
    return partitions;
}

void encode_assemblies(Encoder& out, std::span<const ParameterAssembly> assemblies) {
    out.u64(assemblies.size());
    for (const auto& a : assemblies) {
        shape(out, a.shape);
        out.u64(a.slices.size());
        for (const auto& s : a.slices) {
            out.u64(s.parameter.index);
            out.u64(s.row);
            out.u64(s.column);
            out.u64(s.rows);
            out.u64(s.columns);
            out.u64(s.destination_row);
            out.u64(s.destination_column);
        }
        out.u64(a.bindings.size());
        for (const auto& b : a.bindings) {
            out.u64(b.parameter.index);
            shape(out, b.shape);
            out.u64(b.begin);
            out.u64(b.end);
        }
    }
}

std::vector<ParameterAssembly> decode_assemblies(Decoder& in) {
    std::vector<ParameterAssembly> assemblies;
    assemblies.resize(in.count(24));
    for (auto& a : assemblies) {
        a.shape = shape(in);
        a.slices.resize(in.count(56));
        for (auto& s : a.slices)
            s = {{in.u64()}, in.u64(), in.u64(), in.u64(), in.u64(), in.u64(), in.u64()};
        a.bindings.resize(in.count(32));
        for (auto& b : a.bindings) {
            b.parameter = {in.u64()};
            b.shape     = shape(in);
            b.begin     = in.u64();
            b.end       = in.u64();
        }
    }
    return assemblies;
}

void encode_rank_options(Encoder& out, const EngineOptions& o) {
    out.u8(static_cast<std::uint8_t>(o.purpose));
    out.u32(o.max_context);
    out.u32(o.max_concurrency);
    out.u32(o.prefill_chunk);
    out.u8(static_cast<std::uint8_t>(o.kv_cache));
    out.u8(static_cast<std::uint8_t>(o.swa_kv_cache));
    out.u8(static_cast<std::uint8_t>(o.linear_state_dtype));
    out.u8(static_cast<std::uint8_t>(o.ple_placement));
    out.u8(static_cast<std::uint8_t>(o.speculative.backend));
    out.u32(o.speculative.draft_tokens);
    out.u8(static_cast<std::uint8_t>(o.speculative.proposal_head));
    out.u8(static_cast<std::uint8_t>(o.speculative.length_policy));
    out.boolean(o.enable_vision);
    out.u64(o.vision_memory_budget_bytes);
    out.boolean(o.use_cuda_graph);
    out.boolean(o.observability.gpu_timing);
    out.boolean(o.context_cache.enabled);
    out.u32(o.context_cache.checkpoint_interval);
    out.boolean(o.context_cache.host_capacity_bytes.has_value());
    if (o.context_cache.host_capacity_bytes) out.u64(*o.context_cache.host_capacity_bytes);
    const std::string moe_backend =
        (o.deployment && !o.deployment->moe_backend.empty()) ? o.deployment->moe_backend : "auto";
    out.string(moe_backend);
}

EngineOptions decode_rank_options(Decoder& in) {
    EngineOptions o;
    o.purpose                           = static_cast<EnginePurpose>(in.u8());
    o.max_context                       = in.u32();
    o.max_concurrency                   = in.u32();
    o.prefill_chunk                     = in.u32();
    o.kv_cache                          = static_cast<KvCacheStorage>(in.u8());
    o.swa_kv_cache                      = static_cast<KvCacheStorage>(in.u8());
    o.linear_state_dtype                = static_cast<LinearStateDType>(in.u8());
    o.ple_placement                     = static_cast<PlePlacementPolicy>(in.u8());
    o.speculative.backend               = static_cast<SpeculativeBackend>(in.u8());
    o.speculative.draft_tokens          = in.u32();
    o.speculative.proposal_head         = static_cast<ProposalHead>(in.u8());
    o.speculative.length_policy         = static_cast<SpeculativeLengthPolicy>(in.u8());
    o.enable_vision                     = in.boolean();
    o.vision_memory_budget_bytes        = in.u64();
    o.use_cuda_graph                    = in.boolean();
    o.observability.gpu_timing          = in.boolean();
    o.context_cache.enabled             = in.boolean();
    o.context_cache.checkpoint_interval = in.u32();
    if (in.boolean())
        o.context_cache.host_capacity_bytes = in.u64();
    else
        o.context_cache.host_capacity_bytes.reset();
    if (const auto moe_backend = in.string(); !moe_backend.empty() && moe_backend != "auto")
        o.deployment.emplace().moe_backend = moe_backend;
    return o;
}

} // namespace ninfer::models
