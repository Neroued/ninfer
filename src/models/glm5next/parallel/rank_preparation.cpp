#include "models/glm5next/startup.h"

#include "models/glm5next/parallel/codec.h"
#include "models/glm5next/parallel/wire.h"
#include "models/common/vocabulary.h"

#include <algorithm>

namespace ninfer::models::glm5next {
namespace {

RankLoadRequest request(std::span<const std::byte> payload,
                        const distributed::RankIdentity& identity,
                        const StartupObserver& observer) {
    distributed::wire::Decoder in(payload);
    auto r = decode_rank_load(in);
    in.finish();
    if (r.rank.rank != identity.rank || r.rank.size != identity.tp.size ||
        r.rank.tp_rank != identity.tp.rank || r.rank.ep_size != identity.ep.size ||
        r.rank.ep_rank != identity.ep.rank || r.rank.adp_size != identity.adp.size ||
        r.rank.adp_rank != identity.adp.rank || r.rank.vocab_tp_size != identity.vocab_tp.size ||
        r.rank.vocab_tp_rank != identity.vocab_tp.rank || r.rank.dp_size != identity.dp.size ||
        r.rank.dp_rank != identity.dp.rank || r.rank.pp_size != identity.pp.size ||
        r.rank.pp_rank != identity.pp.rank)
        throw std::invalid_argument("GLM5Next rank plan differs from worker identity");
    if (identity.pp.size != 1)
        throw std::invalid_argument("GLM5Next worker execution currently supports PP=1");
    r.options.startup_observer = observer;
    return r;
}

ContextCommunication context_group(const distributed::ExecutionTopology& topology,
                                   const distributed::RankIdentity& identity,
                                   distributed::CommunicationContext& communication) {
    if (identity.adp.size <= 1) return {};
    const auto gid = topology.role_group("context", identity.rank);
    if (!gid) throw std::invalid_argument("GLM5Next context group is absent");
    const auto& group = topology.group(*gid);
    return {&communication.group(group.id), group.members};
}

} // namespace

RankPreparation::RankPreparation(const artifact::Reader& reader, std::span<const std::byte> payload,
                                 const distributed::RankIdentity& identity, DeviceContext& device,
                                 const distributed::ExecutionTopology& topology,
                                 distributed::CommunicationContext& communication,
                                 const StartupObserver& observer)
    : RankPreparation(reader, request(payload, identity, observer), device,
                      context_group(topology, identity, communication)) {
    const auto& rep = topology.replica_of(identity.rank);
    const WorkContract contract{plan_.shape,
                                plan_.batches,
                                plan_.profile->config.text.vocabulary,
                                plan_.profile->public_tokens,
                                plan_.profile->local.size,
                                0,
                                plan_.profile->control_token_limit};
    memory_.host_reservation_bytes += runtime::protocol::work_payload_memory(
        contract.payload_capacity(rep.ranks.size()), {1, 1}, topology.ranks.size(), control_owner_);
    if (identity.tp.size > 1) {
        const auto gid = topology.role_group("tensor", identity.rank);
        if (!gid) throw std::invalid_argument("GLM5Next tensor group is absent");
        const auto& group = topology.group(*gid);
        binding_          = {&communication.group(group.id)};
    }
    if (identity.vocab_tp.size > 1) {
        const auto gid = topology.role_group("vocabulary", identity.rank);
        if (!gid) throw std::invalid_argument("GLM5Next vocabulary group is absent");
        vocab_binding_ = {&communication.group(*gid)};
    }
    if (identity.ep.size > identity.tp.size) {
        const auto gid = topology.role_group("expert", identity.rank);
        if (!gid) throw std::invalid_argument("GLM5Next expert group is absent");
        expert_group_ = &communication.group(*gid);
    }
}

ExecutionCodec RankPreparation::codec(const distributed::ExecutionTopology& topology) const {
    return ExecutionCodec(instance_->model->definition(), describe(), topology);
}

std::vector<distributed::GroupRequirements> RankPreparation::communication_requirements() const {
    using distributed::Collective;
    using distributed::Reduction;
    std::vector<distributed::GroupRequirements> result;
    const auto add_or_merge = [&](distributed::GroupRequirements req) {
        auto it = std::find_if(result.begin(), result.end(),
                               [&](const auto& existing) { return existing.group == req.group; });
        if (it == result.end()) {
            result.push_back(std::move(req));
            return;
        }
        it->collectives.insert(it->collectives.end(), req.collectives.begin(),
                               req.collectives.end());
        for (const auto& p : req.peers) {
            auto pit = std::find_if(it->peers.begin(), it->peers.end(),
                                    [&](const auto& ep) { return ep.peer == p.peer; });
            if (pit == it->peers.end()) {
                it->peers.push_back(p);
            } else {
                pit->send_bytes    = std::max(pit->send_bytes, p.send_bytes);
                pit->receive_bytes = std::max(pit->receive_bytes, p.receive_bytes);
            }
        }
        if (req.variable_all_to_all) {
            if (!it->variable_all_to_all) {
                it->variable_all_to_all = req.variable_all_to_all;
            } else {
                it->variable_all_to_all->max_peer_send_bytes =
                    std::max(it->variable_all_to_all->max_peer_send_bytes,
                             req.variable_all_to_all->max_peer_send_bytes);
                it->variable_all_to_all->max_peer_receive_bytes =
                    std::max(it->variable_all_to_all->max_peer_receive_bytes,
                             req.variable_all_to_all->max_peer_receive_bytes);
            }
        }
    };
    const auto& shape = plan_.shape;
    const auto hidden = std::size_t(plan_.profile->config.text.hidden);
    const auto batch  = std::size_t(shape.max_concurrency);
    const auto decode = batch * (shape.draft_tokens + 1);
    if (binding_.group) {
        distributed::GroupRequirements tensor{binding_.group->id(), {}, {}};
        auto& work            = tensor.collectives;
        const auto policy     = execution::sequence_parallel_policy(plan_.profile->local.size);
        const auto sequence   = policy.partition(dimension(shape.prefill_chunk), 0);
        const auto replicated = sequence.split() ? std::size_t(policy.minimum_columns - 1)
                                                 : std::size_t(shape.prefill_chunk);
        const auto columns    = std::max({batch, decode, replicated});
        work.push_back({Collective::AllReduce, DType::BF16, hidden, hidden * columns, hidden});
        if (sequence.split()) {
            const auto segment = hidden * std::size_t(sequence.segment);
            work.push_back({Collective::ReduceScatter, DType::BF16, hidden, segment, hidden});
            work.push_back({Collective::AllGather, DType::BF16, hidden, segment, hidden});
        }
        const auto broadcast_columns =
            std::size_t(policy.local_capacity(dimension(shape.prefill_chunk)));
        for (std::uint32_t root = 0; root < binding_.group->size(); ++root) {
            work.push_back({Collective::Broadcast, DType::BF16, hidden, hidden * broadcast_columns,
                            hidden, Reduction::Sum, root});
            if (plan_.workspace.vision)
                work.push_back({Collective::Broadcast, DType::BF16, hidden,
                                plan_.workspace.vision->output_bytes / dtype_size(DType::BF16),
                                hidden, Reduction::Sum, root});
        }
        if (shape.purpose == EnginePurpose::Generation) {
            work.push_back({Collective::AllGather, DType::BF16, hidden, hidden * decode, hidden});
            if (plan_.profile->draft) {
                const auto& p              = *plan_.profile->draft;
                const auto context_columns = std::max(
                    std::min(std::size_t(shape.prefill_chunk), std::size_t(p.context.capacity)),
                    decode);
                work.push_back({Collective::AllGather, DType::BF16,
                                std::size_t(p.feature_projection.n),
                                p.feature_projection.n * context_columns,
                                std::size_t(p.feature_projection.n)});
                if (sequence.split()) {
                    const auto feature =
                        hidden * plan_.profile->config.draft->target_layer_ids.size();
                    const auto retained =
                        std::min(std::size_t(shape.prefill_chunk), std::size_t(p.context.capacity));
                    for (std::uint32_t root = 0; root < binding_.group->size(); ++root)
                        work.push_back({Collective::Broadcast, DType::BF16, feature,
                                        feature * retained, feature, Reduction::Sum, root});
                }
                const auto k = std::size_t(plan_.profile->config.draft->dflash2->selector_top_k);
                work.push_back(
                    {Collective::AllGather, DType::I64, k, k * batch * shape.draft_tokens, k});
            }
        }
        add_or_merge(std::move(tensor));
    }
    if (vocab_binding_.group && vocab_binding_.group->size() > 1) {
        if (plan_.profile->local.vocab_tp_size <= plan_.profile->local.size) {
            distributed::GroupRequirements vocab_req{vocab_binding_.group->id(), {}, {}};
            auto& work = vocab_req.collectives;
            if (shape.purpose == EnginePurpose::Generation) {
                constexpr auto candidates = std::size_t(Vocabulary::candidates);
                work.push_back({Collective::AllGather, DType::I64, candidates, candidates * decode,
                                candidates});
                if (shape.draft_tokens) {
                    constexpr auto records = std::size_t(Vocabulary::candidates_with_lse);
                    work.push_back(
                        {Collective::AllGather, DType::U64, records, records * batch, records});
                }
                if (plan_.profile->mtp)
                    work.push_back({Collective::AllGather, DType::U64, Vocabulary::greedy_with_lse,
                                    Vocabulary::greedy_with_lse * batch,
                                    Vocabulary::greedy_with_lse});
            } else {
                work.push_back({Collective::AllGather, DType::FP32, 3,
                                3 * std::size_t(std::min(shape.prefill_chunk, 1024U)), 3});
            }
            add_or_merge(std::move(vocab_req));
        } else {
            const auto vtp   = plan_.profile->local.vocab_tp_size;
            const auto vocab = plan_.profile->config.text.vocabulary;
            const auto align = (vocab >= 128U * vtp && vocab % 128U == 0) ? 128U : 1U;
            CoupledVocabExecutor::Config vcfg;
            vcfg.hidden           = plan_.profile->config.text.hidden;
            vcfg.total_vocabulary = vocab;
            vcfg.max_slot_columns = static_cast<std::uint32_t>(decode);
            vcfg.shard_ranges.reserve(vtp);
            for (std::uint32_t r = 0; r < vtp; ++r)
                vcfg.shard_ranges.push_back(partition_vocabulary_range(vocab, vtp, r, align));
            add_or_merge(CoupledVocabExecutor::group_requirements(
                vocab_binding_.group->id(), plan_.profile->local.vocab_tp_rank, vcfg));
        }
    }
    if (peer_.group)
        add_or_merge(context::peer_communication_requirements(
            *peer_.group, plan_.peer_staging.front().bytes));
    if (expert_group_ && expert_group_->size() > 1 && plan_.distributed_moe)
        add_or_merge(moe::distributed_moe_group_requirements(
            expert_group_->id(), *plan_.distributed_moe, expert_group_->fabric_profile()));
    return result;
}

} // namespace ninfer::models::glm5next
