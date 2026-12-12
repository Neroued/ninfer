#include "qwen3_5/execution/dflash.h"

namespace ninfer::models::qwen3_5 {

common::dflash::DFlashBindings bind_dflash(const Qwen35Config& config,
                                           const Qwen35ContextLayout& layout,
                                           const Qwen35Weights& weights,
                                           const model::RankIdentity& rank,
                                           const ParallelCommBindings& comm) {
    common::dflash::DFlashGeometry geometry{
        .hidden_size       = config.text.hidden_size,
        .vocab_size        = config.text.vocab_size,
        .vocab_shard_begin = weights.vocab_shard_begin,
        .swa_capacity      = layout.dflash_swa_capacity,
        .swa_padded_cap    = layout.dflash_swa_padded_cap,
    };
    if (layout.dflash_swa_k_field_idx != UINT32_MAX &&
        layout.dflash_swa_v_field_idx != UINT32_MAX) {
        geometry.swa_k_field    = layout.state_field(layout.dflash_swa_k_field_idx);
        geometry.swa_v_field    = layout.state_field(layout.dflash_swa_v_field_idx);
        geometry.has_swa_fields = true;
    }
    return {
        .config          = config.dflash,
        .weights         = weights.dflash,
        .proposal        = weights.proposal,
        .token_embedding = weights.mtp_token_embedding,
        .output_head     = weights.output_head,
        .geometry        = geometry,
        .tp_size         = rank.tp.size,
        .vtp_size        = rank.vocab_tp.size,
        .tp_group        = comm.tp_group,
        .vtp_group       = comm.vtp_group,
    };
}

} // namespace ninfer::models::qwen3_5
