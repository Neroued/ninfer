#include "ops/linear/topk/fp8/kernel/mma.cuh"

namespace ninfer::ops::detail {
LinearTopKPlan select_topk_fp8_n248320_k5120_mma(int columns) {
    if (columns <= 32) return {launch_fp8_topk_mma<5120, 32, 128>, 64};
    if (columns <= 40) return {launch_fp8_topk_mma<5120, 40, 128>, 64};
    if (columns <= 48) return {launch_fp8_topk_mma<5120, 48, 128>, 64};
    if (columns <= 64) return {launch_fp8_topk_mma<5120, 64, 128>, 64};
    if (columns <= 80) return {launch_fp8_topk_mma<5120, 80, 128>, 64};
    if (columns <= 88) return {launch_fp8_topk_mma<5120, 96, 128>, 64};
    if (columns <= 96) return {launch_fp8_topk_mma<5120, 96, 64>, 64};
    if (columns <= 112) return {launch_fp8_topk_mma<5120, 112, 64>, 64};
    if (columns <= 120) return {launch_fp8_topk_mma<5120, 120, 64>, 64};
    return {launch_fp8_topk_mma<5120, 128, 64>, 64};
}
} // namespace ninfer::ops::detail
