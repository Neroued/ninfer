#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {

int early_a8_upper_bound() { return 0; }

gdn_input::ConvPlan select_conv_plan(LinearPolicy policy, gdn_input::Batch batch) {
    using namespace gdn_input;
    if (batch.rows == 1 && batch.tokens <= kLastFusedTokens)
        return {{Compute::A16}, ConvKernel::Fp8Fused};
    // A16 sliced-K remains competitive through 24 columns and avoids quantizing.
    const auto compute = allows_a8(policy) && batch.columns() > 24 ? Compute::A8 : Compute::A16;
    return {{compute},
            ConvKernel::Materialized,
            batch.tokens >= 4 ? ProjectedConvKernel::PairedTokenParallel
                              : ProjectedConvKernel::Sequential};
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
