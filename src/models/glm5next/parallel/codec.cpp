#include "models/glm5next/parallel/codec.h"

#include <algorithm>

namespace ninfer::models::glm5next {
namespace wire = distributed::wire;

ExecutionCodec::ExecutionCodec(const ModelDefinition& definition,
                               const RankResourceDescription& rank,
                               const distributed::ExecutionTopology& topology)
    : contract_{rank.shape,
                std::make_shared<const BatchExecutionPlan>(rank.batches),
                definition.config().text.vocabulary,
                definition.resources().text.public_token_count,
                1,
                rank.vision_max_features,
                static_cast<std::uint32_t>(definition.resources().text.control_tokens->size()),
                {}} {
    const auto& identity = topology.rank(rank.rank);
    const auto& rep      = topology.replica_of(identity.rank);
    vision_transport_    = {identity.tp.rank, rep.tp_size, rep.replica_id,
                            rank.vision_max_features};
    contract_.ranks      = rep.tp_size;
    contract_.decode_routes = make_decode_routes(rank.shape, *contract_.batches);
    scope_.result_owner     = rep.output_rank;
    scope_.owners           = rep.ranks;
    scope_.validate(topology);
    rank_to_local_.assign(topology.ranks.size(), UINT32_MAX);
    for (auto global_rank : rep.ranks)
        rank_to_local_.at(global_rank) = topology.rank(global_rank).tp.rank;
    const std::size_t batch = rank.shape.max_concurrency;
    const auto local_ranks = rep.ranks.size(), pools = rank.context.pools.size();
    const auto payloads = contract_.payload_capacity(local_ranks);
    const auto width    = std::size_t(rank.shape.draft_tokens) + 1;
    const auto event =
        runtime::protocol::rank_execution_observation_capacity() + 128 +
        std::max<std::size_t>({payloads.compute_result, batch * (24 + 4 * width),
                               4ULL * rank.shape.prefill_chunk,
                               64ULL * 5 * (pools + 1) * local_ranks});
    auto snapshot = rank.observation;
    snapshot.physical_memory.emplace();
    snapshot.communication.clear();
    wire::Encoder report;
    runtime::protocol::encode(report, snapshot);
    budget_ = {payloads.compute_work,
               payloads.context_work,
               payloads.decision,
               payloads.commit,
               event,
               std::move(report).take().size()};
}

bool ExecutionCodec::is_auto_retire(const Work& work) const noexcept {
    if (const auto* z = std::get_if<ZeroSourceWork>(&work.operation)) return z->auto_retire;
    return false;
}

void ExecutionCodec::validate_work(const Work& w, runtime::FrameKind f) const {
    contract_.validate(w, f);
}

void ExecutionCodec::validate_decision(const Work& w, const runtime::DecisionRequest& r,
                                       const runtime::DecisionInput& i) const {
    contract_.validate(w, r, i);
}

void ExecutionCodec::validate_commit(const Work& w, const Result& r, const Commit& c) const {
    contract_.validate(w, r, c);
}

runtime::protocol::Scope ExecutionCodec::scope(const Work&,
                                               const distributed::ExecutionTopology&) const {
    return scope_;
}

void ExecutionCodec::encode_work(wire::Encoder& out, const Work& w, distributed::RankId r) const {
    const auto local = r < rank_to_local_.size() && rank_to_local_[r] != UINT32_MAX
                           ? rank_to_local_[r]
                           : r;
    glm5next::encode_work(out, w, local);
}

Work ExecutionCodec::decode_work(wire::Decoder& in) const {
    return glm5next::decode_work(in, vision_transport_.bindings());
}

void ExecutionCodec::encode_commit(wire::Encoder& out, const Commit& c,
                                   distributed::RankId r) const {
    const auto local = r < rank_to_local_.size() && rank_to_local_[r] != UINT32_MAX
                           ? rank_to_local_[r]
                           : r;
    glm5next::encode_commit(out, c, local);
}

Commit ExecutionCodec::decode_commit(wire::Decoder& in) const {
    return glm5next::decode_commit(in);
}

void ExecutionCodec::encode_result(wire::Encoder& out, const Result& r) const {
    glm5next::encode_result(out, r);
}

Result ExecutionCodec::decode_result(wire::Decoder& in) const {
    return glm5next::decode_result(in);
}

Result
ExecutionCodec::merge_context_results(const runtime::protocol::Scope& scope,
                                      const std::vector<std::optional<Result>>& results) const {
    ContextResult combined;
    for (auto rank : scope.owners) {
        const auto expected =
            rank < rank_to_local_.size() && rank_to_local_[rank] != UINT32_MAX
                ? rank_to_local_[rank]
                : rank;
        const auto& local = std::get<ContextResult>(results.at(rank).value());
        for (const auto& transfer : local.transfers) {
            if (transfer.rank != expected)
                throw std::logic_error("GLM transfer observation has a foreign rank");
            combined.transfers.push_back(transfer);
        }
    }
    return combined;
}
} // namespace ninfer::models::glm5next
