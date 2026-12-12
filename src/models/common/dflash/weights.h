#pragma once

#include "common/dflash/config.h"
#include "common/parallel_weights.h"

#include <vector>

namespace ninfer::models::common::dflash {

struct DFlashLayerWeights {
    DraftLayerKind kind = DraftLayerKind::SlidingAttention;
    Tensor input_norm;
    Tensor post_attention_norm;
    ProjWeight qkv;
    Weight context_k; // Row slice of qkv for context_kv_materialize
    Weight context_v; // Row slice of qkv for context_kv_materialize
    Tensor query_norm;
    Tensor key_norm;
    ProjWeight output;
    DenseMlpWeights mlp;
    // DFlash2 dynamic grouped conv
    Tensor attn_conv_base;
    ProjWeight attn_conv_proj;
    Tensor mlp_conv_base;
    ProjWeight mlp_conv_proj;
};

struct DFlashWeights {
    bool loaded = false;
    bool is_v2  = false;
    ProjWeight feature_projection;
    Tensor context_norm;
    Tensor final_norm;
    std::vector<DFlashLayerWeights> layers;
    // DFlash2 candidate selector
    ProjWeight selector_hidden_proj;
    Weight selector_pred_codebook;
    Weight selector_succ_codebook;
};

struct ProposalHeadView {
    bool loaded  = false;
    bool indexed = false; // Only indexed heads remap local rows through proposal/token_ids.
    ProjWeight head;
    Tensor token_ids; // Device I32 [local_proposal_rows] if indexed, empty otherwise
};

} // namespace ninfer::models::common::dflash
