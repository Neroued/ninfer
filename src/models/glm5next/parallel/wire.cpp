#include "models/glm5next/parallel/wire.h"

#include "models/common/context/wire.h"
#include "models/common/parallel_wire.h"
#include "runtime/executor/protocol.h"

namespace ninfer::models::glm5next {
using distributed::wire::Encoder;
using distributed::wire::Decoder;

void encode_rank_load(Encoder& out, const RankLoadRequest& request) {
    out.raw(request.artifact);
    const auto& p = request.rank;
    out.u32(p.rank);
    out.u32(p.world_size);
    out.u32(p.size);
    out.u32(p.tp_rank);
    out.u32(p.ep_rank);
    out.u32(p.ep_size);
    out.u32(p.dp_rank);
    out.u32(p.dp_size);
    out.u32(p.pp_rank);
    out.u32(p.pp_size);
    out.u32(p.adp_rank);
    out.u32(p.adp_size);
    out.u32(p.vocab_tp_rank);
    out.u32(p.vocab_tp_size);
    out.u32(p.mtp_ep_rank);
    out.u32(p.mtp_ep_size);
    out.u32(p.replica_id);
    out.u32(p.domain_id);
    out.u32(p.layer_begin);
    out.u32(p.layer_end);
    out.boolean(p.owns_embedding);
    out.boolean(p.owns_head);
    out.boolean(p.owns_vision);
    out.boolean(p.owns_mtp);
    out.boolean(p.owns_draft);
    for (auto r : {p.kda_heads, p.vocabulary, p.dense_intermediate, p.shared_intermediate}) {
        out.u32(r.begin);
        out.u32(r.size);
    }
    out.boolean(p.draft.has_value());
    if (p.draft)
        for (auto r : {p.draft->features, p.draft->query_heads, p.draft->key_value_heads,
                       p.draft->intermediate}) {
            out.u32(r.begin);
            out.u32(r.size);
        }
    encode_assemblies(out, p.assemblies);
    encode_expert_partitions(out, p.experts);
    encode_rank_options(out, request.options);
    encode_batch_execution_spec(out, request.batches);
    out.u8(static_cast<std::uint8_t>(request.index_format));
    out.u64(request.host_reservation_bytes);
    out.boolean(request.control_owner);
    out.boolean(request.narrow_dflash_targets);
}

RankLoadRequest decode_rank_load(Decoder& in) {
    RankLoadRequest request;
    const auto artifact = in.raw(request.artifact.size());
    std::copy(artifact.begin(), artifact.end(), request.artifact.begin());
    auto& p          = request.rank;
    p.rank           = in.u32();
    p.world_size     = in.u32();
    p.size           = in.u32();
    p.tp_rank        = in.u32();
    p.ep_rank        = in.u32();
    p.ep_size        = in.u32();
    p.dp_rank        = in.u32();
    p.dp_size        = in.u32();
    p.pp_rank        = in.u32();
    p.pp_size        = in.u32();
    p.adp_rank       = in.u32();
    p.adp_size       = in.u32();
    p.vocab_tp_rank  = in.u32();
    p.vocab_tp_size  = in.u32();
    p.mtp_ep_rank    = in.u32();
    p.mtp_ep_size    = in.u32();
    p.replica_id     = in.u32();
    p.domain_id      = in.u32();
    p.layer_begin    = in.u32();
    p.layer_end      = in.u32();
    p.owns_embedding = in.boolean();
    p.owns_head      = in.boolean();
    p.owns_vision    = in.boolean();
    p.owns_mtp       = in.boolean();
    p.owns_draft     = in.boolean();
    for (auto* r : {&p.kda_heads, &p.vocabulary, &p.dense_intermediate, &p.shared_intermediate})
        *r = {in.u32(), in.u32()};
    if (in.boolean()) {
        p.draft.emplace();
        for (auto* r : {&p.draft->features, &p.draft->query_heads, &p.draft->key_value_heads,
                        &p.draft->intermediate})
            *r = {in.u32(), in.u32()};
    }
    p.assemblies                   = decode_assemblies(in);
    p.experts                      = decode_expert_partitions(in);
    request.options                = decode_rank_options(in);
    request.batches                = decode_batch_execution_spec(in);
    request.index_format           = static_cast<KvCacheVectorFormat>(in.u8());
    request.host_reservation_bytes = in.u64();
    request.control_owner          = in.boolean();
    request.narrow_dflash_targets  = in.boolean();
    return request;
}

void encode(Encoder& out, const RankResourceDescription& r) {
    out.u32(r.rank);
    const auto& s = r.shape;
    for (auto n : {s.max_context, s.max_concurrency, s.prefill_chunk, s.draft_tokens}) out.u32(n);
    out.u8(static_cast<std::uint8_t>(s.kv_storage));
    out.u8(static_cast<std::uint8_t>(s.index_format));
    out.u8(static_cast<std::uint8_t>(s.purpose));
    out.boolean(s.context_cache);
    out.boolean(s.gpu_timing);
    out.u8(static_cast<std::uint8_t>(s.speculative));
    out.boolean(s.narrow_dflash_targets);
    out.u8(static_cast<std::uint8_t>(s.length_policy));
    out.u8(static_cast<std::uint8_t>(s.linear_state_dtype));
    encode_batch_execution_spec(out, r.batches);
    for (auto record : {r.state.common, r.state.owner}) {
        out.u64(record.bytes);
        out.u64(record.alignment);
    }
    for (auto n :
         {r.state.owner_fields.offset, r.state.owner_fields.bytes, r.state.owner_fields.alignment})
        out.u64(n);
    out.boolean(r.state.draft_context.has_value());
    if (r.state.draft_context)
        for (auto n : {r.state.draft_context->offset, r.state.draft_context->bytes,
                       r.state.draft_context->alignment})
            out.u64(n);
    context::encode_directory(out, r.context);
    runtime::protocol::encode(out, r.budget);
    runtime::protocol::encode(out, r.observation);
    out.u32(r.vision_max_features);
    out.u64(r.caches.size());
    for (const auto& cache : r.caches) {
        out.u32(cache.page_tokens);
        out.u64(cache.planes.size());
        for (const auto& plane : cache.planes) {
            out.u8(static_cast<std::uint8_t>(plane.dtype));
            out.i32(plane.leading_extent);
            out.i32(plane.head_extent);
            out.u64(plane.alignment);
            out.u32(plane.tokens_per_row);
        }
    }
}

RankResourceDescription decode_rank_resources(Decoder& in) {
    RankResourceDescription r;
    r.rank               = in.u32();
    r.shape              = {in.u32(),
                            in.u32(),
                            in.u32(),
                            in.u32(),
                            static_cast<KvCacheStorage>(in.u8()),
                            static_cast<KvCacheVectorFormat>(in.u8()),
                            static_cast<EnginePurpose>(in.u8()),
                            in.boolean(),
                            in.boolean(),
                            static_cast<SpeculativeBackend>(in.u8()),
                            in.boolean(),
                            static_cast<SpeculativeLengthPolicy>(in.u8()),
                            static_cast<LinearStateDType>(in.u8())};
    r.batches            = decode_batch_execution_spec(in);
    r.state.common       = {in.u64(), in.u64()};
    r.state.owner        = {in.u64(), in.u64()};
    r.state.owner_fields = {in.u64(), in.u64(), in.u64()};
    if (in.boolean()) r.state.draft_context = LayoutRegion{in.u64(), in.u64(), in.u64()};
    r.context             = context::decode_directory(in);
    r.budget              = runtime::protocol::memory_budget(in);
    r.observation         = runtime::protocol::rank_snapshot(in);
    r.vision_max_features = in.u32();
    r.caches.resize(in.count(12));
    for (auto& cache : r.caches) {
        cache.page_tokens = in.u32();
        cache.planes.resize(in.count(21));
        for (auto& plane : cache.planes) {
            plane.dtype          = static_cast<DType>(in.u8());
            plane.leading_extent = in.i32();
            plane.head_extent    = in.i32();
            plane.alignment      = in.u64();
            plane.tokens_per_row = in.u32();
        }
    }
    return r;
}

} // namespace ninfer::models::glm5next
