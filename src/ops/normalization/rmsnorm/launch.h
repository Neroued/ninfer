#pragma once
#include "ops/normalization/rmsnorm/operands.h"
#include <cuda_runtime.h>

namespace ninfer::ops::detail::rmsnorm {
enum class Instance {
    D128Block128,
    D128Block256,
    D128Block512,
    D256,
    D2048,
    D5120,
    D10240,
    D2048Vector,
    D8192Vector,
    D20480Block512,
    D20480Block1024,
    Warp,
    WarpPrefetch,
    CtaMedium,
    CtaWide,
    CtaWidePrefetch,
    D1024Vector,
    D4096,
    D4096Vector,
    Generic
};

void launch(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps, Epilogue kind,
            Tensor& out, Tensor* inverse, Operands operands, Instance instance,
            cudaStream_t stream);
} // namespace ninfer::ops::detail::rmsnorm
