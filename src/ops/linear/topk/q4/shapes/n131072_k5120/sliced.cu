#include "ops/linear/topk/q4/kernel/sliced.cuh"

namespace ninfer::ops::detail {

LinearTopKPlan select_topk_q4_n131072_k5120_sliced(int columns) {
    if (columns <= 8)
        return {launch_q4_topk_grouped<kLinearTopKHidden, 8, kLinearTopKMappedRows>,
                kLinearTopKGroupedRows};
    return {launch_q4_topk_grouped<kLinearTopKHidden, 16, kLinearTopKMappedRows>,
            kLinearTopKGroupedRows};
}
} // namespace ninfer::ops::detail
