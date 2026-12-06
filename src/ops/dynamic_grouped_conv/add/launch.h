#pragma once

#include "ops/dynamic_grouped_conv/operands.h"

namespace ninfer::ops::detail::dynamic_grouped_conv::add {
enum class Projection { TiledMma, MmaK128, SparkFused, SparkTma };

struct Plan {
    Projection projection;
    int tile_index;
    std::size_t workspace_bytes;
};

void launch(Plan plan, const Tensor& x, const Weight& projection, const Tensor& base,
            const Tensor& delta, Tensor& residual, Tensor& projected, cudaStream_t stream);

void launch_spark(Plan plan, const Tensor& x, const Weight& projection, const Tensor& base,
                  const Tensor& delta, Tensor& residual, Tensor& projected, cudaStream_t stream);
void launch_h2048_finish(const Tensor& projected, const Tensor& base, const Tensor& delta,
                         Tensor& residual, cudaStream_t stream);
} // namespace ninfer::ops::detail::dynamic_grouped_conv::add
