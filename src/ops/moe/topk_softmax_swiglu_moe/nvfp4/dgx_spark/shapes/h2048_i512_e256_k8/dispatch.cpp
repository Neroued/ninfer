#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_i512_e256_k8.h"
#include "ops/moe/topk_softmax_route/dispatch.h"

namespace ninfer::ops::detail::moe_complete {
namespace {
Plan select_plan(int tokens, int, ExpertSubsetKind) {
    auto router         = moe_route::select_h2048_e256_k8(tokens);
    router.network_topk = true;
    return {.implementation = kernel::ExpertImplementation::Nvfp4H2048, .router = router};
}
} // namespace

const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static const ShapePolicy policy{.select = select_plan,
                                    .allocation_boundaries =
                                        kernel::nvfp4_h2048::kAllocationBoundaries,
                                    .all_slice_tokens    = 8192,
                                    .masked_slice_tokens = 8192};
    return policy;
}
} // namespace ninfer::ops::detail::moe_complete
