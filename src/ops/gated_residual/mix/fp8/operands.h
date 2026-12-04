#pragma once
#include "ninfer/ops/gated_residual.h"
#include "core/layout.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include <cuda_bf16.h>

namespace ninfer::ops::detail::hc::mix::fp8 {
template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = 4, kTotal = Width * kStreams;
};

using Hc5120 = Geometry<5120, 640>;
using Hc2048 = Geometry<2048, 256>;

enum class Shape { H5120, H2048 };

struct Weights {
    const SingleProjectionWeight& down;
    const SingleProjectionWeight& up;
    const Weight* injection;
};

enum class DownSchedule {
    SplitVector,
    Vector,
    A16Mma,
    A16Split,
    A8Segmented,
    A8Thin,
    A8Medium,
    A8Wide,
    A8Bulk,
    A8Prefill
};

enum class UpSchedule { Thin, Medium, WideRows, WideTokens };
enum class UpEncoding { None, Row, Group };

struct Plan {
    DownSchedule down;
    UpEncoding up_encoding;
    UpSchedule up;
    int down_columns;

    bool down_a8() const { return down >= DownSchedule::A8Segmented; }

    bool up_a8() const { return up_encoding != UpEncoding::None; }

    bool grouped_up() const { return up_encoding == UpEncoding::Group; }
};

struct Scratch {
    __nv_bfloat16* u;
    Fp8A8Workspace encoded;
};

struct Layout {
    LayoutRegion u, codes, scales, partials;
    std::size_t bytes;
};

Plan plan(Shape shape, LinearPolicy down, LinearPolicy up, int columns);
Layout layout(Shape shape, int columns, Plan plan, bool injection);
std::size_t capacity(Shape shape, LinearPolicy down, LinearPolicy up, bool injection, int first,
                     int last);
void launch(Shape shape, Weights weights, const Tensor& z, Tensor& output, Tensor* injection,
            Scratch scratch, Plan plan, CudaExecutionView execution);
} // namespace ninfer::ops::detail::hc::mix::fp8
