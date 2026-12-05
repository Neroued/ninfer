#include "core/platform.h"
#include "ops/linear/topk/dispatch.h"
#include "ops/linear/topk/epilogue.cuh"
#include "ops/linear/kernels/q4/q4_a16_tma_prefetch.cuh"

namespace ninfer::ops::detail {
namespace {
using Large = Q4A16TmaPrefetchSchedule<128, 128, 64, 32, 1, 2048, 1>;
#if NINFER_TARGET_SPARK
using Tile48 = Q4A16TmaPrefetchSchedule<64, 48, 32, 16, 2, 2048, 1, 48>;
using Tile64 = Q4A16TmaPrefetchSchedule<128, 64, 64, 16, 2, 2048, 1, 48>;
#endif

template <class Schedule, class Epilogue>
void run(const Tensor& hidden, const Weight& head, const Tensor*,
         const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    const TopKHeadOutput out{static_cast<std::uint64_t*>(workspace.partial_keys.data), nullptr,
                             workspace.producer_groups, workspace.row_begin,
                             kLinearTopKFullValidRows};
    launch_q4_a16_tma_prefetch<Schedule>(q4_linear_operands(hidden, head), out, Epilogue{}, stream);
}
} // namespace

LinearTopKPlan select_topk_q4_n248320_k2048_large() {
#if NINFER_TARGET_SPARK
    constexpr int kRowsPerWindow = 24576;
#else
    constexpr int kRowsPerWindow = 8192;
#endif
    return {run<Large, TopKPanelEpilogue<64, true>>, Large::kBlockRows, kRowsPerWindow};
}
#if NINFER_TARGET_SPARK
LinearTopKPlan select_topk_q4_n248320_k2048_tma(int columns) {
    using Panel = TopKPanelEpilogue<32>;
    if (columns <= 48) return {run<Tile48, Panel>, Tile48::kBlockRows};
    return {run<Tile64, Panel>, Tile64::kBlockRows};
}
#endif
} // namespace ninfer::ops::detail
