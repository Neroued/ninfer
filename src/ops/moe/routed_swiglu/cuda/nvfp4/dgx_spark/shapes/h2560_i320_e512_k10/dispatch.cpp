#include "ops/moe/routed_swiglu/cuda/dispatch.h"

namespace ninfer::ops::detail::moe_routed {
namespace {
Plan select_plan(const SwiGLUProfile&, int t, int shared_intermediate, bool fused_router) {
    Plan plan;
    plan.implementation = Implementation::BlockScaled;
    auto& p             = plan.block_scaled;
    p                   = {.format                  = QType::NVFP4,
                           .intermediate            = 320,
                           .gate_columns            = 64,
                           .down_columns            = 64,
                           .vector                  = t <= 3,
                           .atomic_output           = true,
                           .single_block_grouping   = t <= 64,
                           .column_major_down       = t >= 1024,
                           .preserve_balanced_down  = true,
                           .shared_algorithm        = t < 4 ? kernel::block_scaled::SharedAlgorithm::Vector
                                                            : kernel::block_scaled::SharedAlgorithm::Mma,
                           .shared_split_activation = shared_intermediate != 320 || t < 128,
                           .network_topk            = fused_router,
                           .shared_columns          = shared_intermediate == 320 && t >= 512 ? 64 : 32,
                           .queued_ctas_per_sm      = 6};
    using kernel::block_scaled::Nvfp4Pipeline;
    using kernel::block_scaled::Nvfp4CachePolicy;
    using kernel::block_scaled::Nvfp4Tuning;
    p.nvfp4 = {Nvfp4Pipeline::K512, Nvfp4CachePolicy::RetainInputs, 4};
    if (t > 4) {
        p.small_expert_limit = t <= 64 ? 4 : t <= 512 ? 16 : 128;
        if (t <= 64)
            p.medium = {.gate_columns = 16,
                        .down_columns = 16,
                        .max_load     = 64,
                        .tuning = {Nvfp4Pipeline::K256Deep, Nvfp4CachePolicy::BypassWeightL1, 0},
                        .queued_ctas_per_sm = 6};
        p.dense         = {.gate_columns       = t <= 512 ? 64 : 128,
                           .down_columns       = t <= 512 ? 64 : 128,
                           .tuning             = {Nvfp4Pipeline::K128, Nvfp4CachePolicy::Cached, 0},
                           .queued_ctas_per_sm = t <= 512 ? 6 : 2};
        p.group_columns = t <= 512 ? 64 : 128;
    }
    if (t >= 4 && t <= 16) {
        p.gate_columns = p.down_columns = p.group_columns = 16;
        p.small_expert_limit                              = 0;
        p.medium = p.large = p.dense = {};
    }
    if (t > 512) {
        p.down_columns          = 32;
        p.small_expert_limit    = 32;
        p.queued_ctas_per_sm    = 2;
        p.nvfp4.down_row_window = 8;
        p.pool_token_threshold  = (t + 1) / 2;
        p.medium                = {.gate_columns       = 64,
                                   .down_columns       = 128,
                                   .max_load           = 64,
                                   .tuning             = p.nvfp4,
                                   .queued_ctas_per_sm = 2};
        p.medium.down_tuning =
            Nvfp4Tuning{Nvfp4Pipeline::K256SingleStage, Nvfp4CachePolicy::StreamingAll, 1};
        p.large = {
            .gate_columns = 128, .down_columns = 128, .max_load = 128, .queued_ctas_per_sm = 2};
        p.large.tuning      = {Nvfp4Pipeline::K512, Nvfp4CachePolicy::StreamingAll, 1};
        p.large.down_tuning = p.medium.down_tuning;
        p.dense.down_tuning =
            Nvfp4Tuning{Nvfp4Pipeline::K256SingleStage, Nvfp4CachePolicy::StreamingAll, 1, 2};
    }
    if (t >= 4 && t <= 32) {
        p.nvfp4_down         = {Nvfp4Pipeline::K512, Nvfp4CachePolicy::Cached, 0};
        p.medium.down_tuning = p.nvfp4_down;
        p.dense.down_tuning  = p.nvfp4_down;
    }
    if (t >= 96) {
        p.pool_expert_limit       = t < 256 ? 10 : 20;
        p.pool_columns            = t < 256 ? 32 : 128;
        p.pool_row_window         = 4;
        p.pool_queued_ctas_per_sm = 3;
    }
    if (t >= 16) {
        p.shared_algorithm = kernel::block_scaled::SharedAlgorithm::Tma;
        p.shared_columns   = t < 160 ? 32 : t < 512 ? 64 : 128;
    }
    if (t >= 4 && t <= 32) {
        p.shared_algorithm = kernel::block_scaled::SharedAlgorithm::SplitK;
        p.shared_columns   = t <= 16 ? 16 : 32;
    }
    if (t >= 2048) {
        p.dense.tuning = {Nvfp4Pipeline::K256SingleStage,
                          t <= 2048 ? Nvfp4CachePolicy::Cached : Nvfp4CachePolicy::StreamingAll, 0,
                          2};
    }
    return plan;
}
} // namespace

const ShapePolicy& nvfp4_h2560_i320_e512_k10() {
    static constexpr int boundaries[]{4, 16, 17, 33, 65, 96, 128, 256, 512, 513, 1024};
    static const ShapePolicy policy{.select = select_plan, .allocation_boundaries = boundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed
