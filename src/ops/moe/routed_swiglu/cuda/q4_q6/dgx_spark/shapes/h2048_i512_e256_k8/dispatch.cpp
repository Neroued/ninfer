#include "ops/moe/routed_swiglu/cuda/dispatch.h"

#include <array>

namespace ninfer::ops::detail::moe_routed {
namespace {
constexpr int kGroupedFirst = 16;
constexpr std::array kAllocationBoundaries{2, kGroupedFirst, 768};

Plan select_plan(const SwiGLUProfile&, int tokens, int shared_intermediate, bool fused_router) {
    const bool shared = shared_intermediate != 0;
    Plan plan;
    plan.integer.grouped = tokens >= kGroupedFirst;
    plan.integer.token   = {.paths_per_block    = tokens == 1 ? (shared ? 9 : 8) : (shared ? 3 : 4),
                            .output_rows        = tokens <= 2    ? 1
                                                  : tokens <= 11 ? 2
                                                                 : 4,
                            .single_token       = tokens == 1,
                            .programmatic_input = fused_router};
    plan.integer.group   = {.columns            = tokens >= 768 ? 64 : 32,
                            .adaptive           = false,
                            .spread_numerator   = 7,
                            .spread_denominator = 4,
                            .queued_ctas_per_sm = 32,
                            .shared_columns     = 64,
                            .block_k            = 128};
    plan.integer.shared  = {.token   = {.paths_per_block    = 1,
                                        .output_rows        = tokens == 1 ? 1 : 4,
                                        .single_token       = tokens == 1,
                                        .programmatic_input = false},
                            .columns = tokens >= 16 ? 64 : 0};
    return plan;
}
} // namespace

const ShapePolicy& q4_q6_h2048_i512_e256_k8() {
    static const ShapePolicy policy{.select                = select_plan,
                                    .allocation_boundaries = kAllocationBoundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed
