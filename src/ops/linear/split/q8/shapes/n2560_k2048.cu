#include "ops/linear/split/dispatch.h"
#include "ops/linear/kernels/q8/q8_output_launch.cuh"

#include <algorithm>

namespace ninfer::ops::detail::linear_split {
namespace {
constexpr int kRows      = 2560;
constexpr int kInputRows = 2048;

template <int Columns, int MinBlocks, Q8ScaleAccess Scales = Q8ScaleAccess::Shared>
using Sliced = typename Q8A16SlicedKMmaSchedule<Columns, 8, 1, MinBlocks,
                                                Scales>::template with_problem<kInputRows, Columns>;

template <class Output>
void launch_routes(const Q8A16OutputLaunch<Output>& routes) {
    const int t = routes.operands.tokens;
    if (t == 1) return routes.template gemv<Q8A16GemvSchedule<8, 1, 2, kInputRows>>();
    if (t <= 4) return routes.template sliced<Sliced<8, 5, Q8ScaleAccess::Direct>>();
    if (t <= 8) return routes.template sliced<Sliced<8, 5>>();
    if (t <= 16) return routes.template sliced<Sliced<16, 4>>();
    if (t <= 32) return routes.template sliced<Sliced<32, 2>>();
    if (t <= 64)
        return routes.template grouped<Q8A16GroupedSlicedKMmaSchedule<
            64, 4, 2, 1, 2, kInputRows, Cache::cg, Cache::cg, false>>();
    if (t <= 96)
        return routes.template grouped<Q8A16GroupedSlicedKMmaSchedule<
            96, 2, 4, 1, 3, kInputRows, Cache::cg, Cache::cg, false>>();
    if (t <= 192) return routes.template mma<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>();
    routes.template mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
}

template <int First, int Second, int Third>
bool launch_fixed(const Q8LinearOperands& operands, std::span<const Tensor> outputs,
                  cudaStream_t stream) {
    if (!std::ranges::equal(outputs, kSplitRows<First, Second, Third>, {},
                            [](const Tensor& t) { return t.ne[0]; }))
        return false;
    const LinearBf16SegmentedOutput<First, Second, Third> output{
        static_cast<__nv_bfloat16*>(outputs[0].data), static_cast<__nv_bfloat16*>(outputs[1].data),
        static_cast<__nv_bfloat16*>(outputs[2].data)};
    launch_routes(Q8A16OutputLaunch<LinearBf16SegmentedOutput<First, Second, Third>>{
        operands, output, stream});
    return true;
}

struct SegmentedOutput {
    static constexpr int kMaxSegments = 8;
    LinearBf16SegmentOutput segments[kMaxSegments];

    __device__ __forceinline__ void store(int row, int token, float value) const {
#pragma unroll
        for (const auto& segment : segments) {
            if (row < segment.parent_row_begin + segment.rows) {
                segment.store(row, token, value);
                return;
            }
        }
    }
};

void launch_split(const Tensor& x, Weights weights, std::span<const Tensor> outputs, MemoryArena*,
                  cudaStream_t stream) {
    const auto operands = q8_linear_operands(x, weights.first);
    if (launch_fixed<2048, 256, 256>(operands, outputs, stream) ||
        launch_fixed<256, 256, 2048>(operands, outputs, stream))
        return;

    // Pass bounded groups of destinations by value so each launch writes directly to
    // its outputs. The local operand rows select the corresponding RowSplit planes.
    int row_begin = 0;
    while (!outputs.empty()) {
        SegmentedOutput output{};
        const auto count = std::min(outputs.size(), std::size_t{SegmentedOutput::kMaxSegments});
        auto slice       = operands;
        slice.codes += row_begin * kInputRows;
        slice.scales += row_begin * (kInputRows / 16);
        slice.rows = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& out    = outputs[i];
            output.segments[i] = {static_cast<__nv_bfloat16*>(out.data), out.ne[0], slice.rows};
            slice.rows += out.ne[0];
        }
        launch_routes(Q8A16OutputLaunch<SegmentedOutput>{slice, output, stream});
        row_begin += slice.rows;
        outputs = outputs.subspan(count);
    }
}
} // namespace

const SplitShape kQ8SplitN2560K2048{kRows, kInputRows, {}, launch_split};
} // namespace ninfer::ops::detail::linear_split
