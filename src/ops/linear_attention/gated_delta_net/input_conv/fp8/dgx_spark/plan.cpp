#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {

int early_a8_upper_bound() { return 64; }

gdn_input::ConvPlan select_conv_plan(LinearPolicy policy, gdn_input::Batch batch) {
    using namespace gdn_input;
    if (batch.rows == 1 && batch.tokens <= kLastFusedTokens)
        return {{Compute::A16}, ConvKernel::Fp8Fused};
    const int columns = batch.columns();
    // The 64-column MXFP8 tile wins over the next A16 tile at 49..64. A16
    // recovers through 128 columns, before the wider MXFP8 tile takes over.
    const bool prefer_a8 = (columns > 48 && columns <= early_a8_upper_bound()) || columns > 128;
    const auto compute   = allows_a8(policy) && prefer_a8 ? Compute::A8 : Compute::A16;
    auto post            = ProjectedConvKernel::Sequential;
    if (batch.rows == 1 && batch.tokens >= 4)
        post = batch.tokens > 512 ? ProjectedConvKernel::TokenParallelSharded
                                  : ProjectedConvKernel::TokenParallel8;
    return {{compute}, ConvKernel::Materialized, post};
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
