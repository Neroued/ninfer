#include "qwen3_5/execution/dflash.h"

#include <algorithm>

namespace ninfer::models::qwen3_5 {

common::dflash::DFlashBindings bind_dflash(const Qwen35Config& config,
                                           const Qwen35ContextLayout& layout,
                                           const Qwen35Weights& weights,
                                           const model::RankIdentity& rank,
                                           const ParallelCommBindings& comm) {
    const std::uint32_t rep_stage = std::max(1U, rank.tp.size * rank.pcp.size);
    const std::uint32_t vtp_replicas =
        (rank.vocab_tp.size > rep_stage) ? (rank.vocab_tp.size / rep_stage) : 1U;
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
