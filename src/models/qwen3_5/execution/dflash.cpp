#include "qwen3_5/execution/dflash.h"

#include "common/step_meta.h"

namespace ninfer::models::qwen3_5 {

common::dflash::DFlashBindings
bind_dflash(const Qwen35Config& config, const Qwen35ContextLayout& layout,
            const Qwen35Weights& weights, const model::ExecutionTopology& topo,
            model::RankId rank_id, const ParallelCommBindings& comm) {
    const auto& rank = topo.rank(rank_id);
    const std::uint32_t vtp_replicas =
        common::resolve_vtp_peer_replicas(topo, rank_id).distinct_dp_ranks.size();
    common::dflash::DFlashGeometry geometry{
        .hidden_size       = config.text.hidden_size,
        .vocab_size        = weights.token_domain(),
        .vocab_shard_begin = weights.vocab_shard_begin,
        .swa_capacity      = layout.dflash_swa_capacity,
        .swa_padded_cap    = layout.dflash_swa_padded_cap,
        .vtp_replicas      = vtp_replicas,
    };
    if (layout.dflash_swa_k_field_idx != UINT32_MAX &&
        layout.dflash_swa_v_field_idx != UINT32_MAX) {
        geometry.swa_k_field    = layout.state_field(layout.dflash_swa_k_field_idx);
        geometry.swa_v_field    = layout.state_field(layout.dflash_swa_v_field_idx);
        geometry.has_swa_fields = true;
    }
    return {
        .config           = config.dflash,
        .weights          = weights.dflash,
        .proposal         = weights.dflash_proposal,
        .token_embedding  = weights.mtp_token_embedding,
        .output_head      = weights.dflash_output_head,
        .geometry         = geometry,
        .tp_size          = rank.tp.size,
        .vtp_size         = rank.vocab_tp.size,
        .tp_group         = comm.tp_group,
        .vtp_group        = comm.vtp_group,
        .context_policies = weights.dflash_context_policies,
    };
}

} // namespace ninfer::models::qwen3_5
