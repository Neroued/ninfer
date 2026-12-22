#pragma once

#include "common/residual/engram_operands.h"

#include <cuda_runtime.h>

namespace ninfer::ops::sm12x::residual::engram {

void launch_dequant(const Tensor& packed, Tensor& out, common::ValidatedEngramDequant shape,
                    cudaStream_t stream);

void launch_gated_residual(const Tensor& key, const Tensor& value, const Tensor& weight,
                           const Tensor& residual, const Tensor& mask, EngramGateParams params,
                           Tensor& out, common::ValidatedEngramGatedResidual shape,
                           cudaStream_t stream);

} // namespace ninfer::ops::sm12x::residual::engram
