#include "ops/linear/topk/fp8/kernel/mma.cuh"

namespace ninfer::ops::detail {

LinearTopKPlan select_topk_fp8_n248320_k2048_mma(int columns) {
    if (columns <= 32) return {launch_fp8_topk_mma<2048, 32, 128>, kRowsPerProducer};
    if (columns <= 64) return {launch_fp8_topk_mma<2048, 64, 128>, kRowsPerProducer};
    if (columns <= 96) return {launch_fp8_topk_mma<2048, 96, 64>, kRowsPerProducer};
    if (columns <= 112) return {launch_fp8_topk_mma<2048, 112, 64>, kRowsPerProducer};
    return {launch_fp8_topk_mma<2048, 128, 64>, kRowsPerProducer};
}

} // namespace ninfer::ops::detail
