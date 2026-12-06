#include "ops/moe/routed_swiglu/cuda/dispatch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_i512_e256_k8.h"

namespace ninfer::ops::detail::moe_routed {
namespace {
Plan select_plan(const SwiGLUProfile&, int, int) {
    return {.implementation = Implementation::Nvfp4H2048};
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

} // namespace ninfer::ops::detail::moe_routed
