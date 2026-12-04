#include "ops/linear/topk/fp8/kernel/sliced.cuh"

namespace ninfer::ops::detail {

LinearTopKProducer select_topk_fp8_n248320_k2048_sliced(int columns) {
    if (columns <= 8) return launch_fp8_topk_sliced<2048, 8>;
    if (columns <= 16) return launch_fp8_topk_sliced<2048, 16>;
    return launch_fp8_topk_sliced<2048, 24>;
}

} // namespace ninfer::ops::detail
