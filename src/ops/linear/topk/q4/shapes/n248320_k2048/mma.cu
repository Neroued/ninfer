#include "ops/linear/topk/q4/kernel/mma.cuh"

namespace ninfer::ops::detail {

LinearTopKPlan select_topk_q4_n248320_k2048_mma(int columns) {
    if (columns <= 32) return {launch_q4_topk_mma<2048, 32, 128>, kRowsPerProducer};
    if (columns <= 64) return {launch_q4_topk_mma<2048, 64, 128>, kRowsPerProducer};
    if (columns <= 96) return {launch_q4_topk_mma<2048, 96, 64>, kRowsPerProducer};
    if (columns <= 112) return {launch_q4_topk_mma<2048, 112, 64>, kRowsPerProducer};
    return {launch_q4_topk_mma<2048, 128, 64>, kRowsPerProducer};
}

} // namespace ninfer::ops::detail
