#include "ops/moe/routed_swiglu/cuda/dispatch.h"

namespace ninfer::ops::detail::moe_routed {
namespace {
using SharedAlgorithm = kernel::block_scaled::SharedAlgorithm;

Plan select_plan(const SwiGLUProfile&, int tokens, int shared_intermediate, bool fused_router) {
    Plan plan;
    plan.implementation = Implementation::BlockScaled;
    const int columns   = tokens <= 16 ? 8 : tokens <= 32 ? 16 : tokens <= 64 ? 32 : 64;
    plan.block_scaled   = {.format                 = QType::FP8_E4M3FN_BLOCK128X128_BF16,
                           .gate_columns           = tokens >= 257 ? 128 : columns,
                           .down_columns           = tokens >= 257 ? 128 : columns,
                           .vector                 = tokens <= 2,
                           .atomic_output          = tokens >= 128,
                           .single_block_grouping  = tokens <= 64,
                           .column_major_down      = tokens >= 3072,
                           .preserve_balanced_down = true,
                           .shared_algorithm =
                             tokens < 3 ? SharedAlgorithm::Vector : SharedAlgorithm::Mma,
                           .shared_split_activation = shared_intermediate != 320 || tokens < 128,
                           .network_topk            = fused_router,
                           .shared_columns =
                             (fused_router || shared_intermediate == 320) && tokens >= 512 ? 64 : 32,
                           .queued_ctas_per_sm = 6};
    return plan;
}
} // namespace

const ShapePolicy& fp8_h2560_i640_e512_k10() {
    static constexpr int boundaries[]{3, 17, 33, 65, 128, 257, 512, 3072};
    static const ShapePolicy policy{.select = select_plan, .allocation_boundaries = boundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed
