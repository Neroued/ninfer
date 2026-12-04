#pragma once

#include "core/layout.h"
#include "ops/gated_residual/operands.h"
#include "ninfer/ops/gated_residual.h"
#include "ops/common/host/operands.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"

#include <cuda_bf16.h>
#include <span>

namespace ninfer::ops::detail::hc::mix::fp8 {
struct Weights {
    const SingleProjectionWeight& down;
    const SingleProjectionWeight& up;
    const Weight* injection;
};

struct Scratch {
    __nv_bfloat16* u;
    Fp8A8Workspace encoded;
};

struct Layout {
    LayoutRegion u, codes, scales, partials;
    std::size_t bytes;
};

struct Workspace {
    MemoryArena& arena;
    std::span<const common::operand::Range> operands;

    MemorySpan reserve(std::size_t bytes) const;
    Scratch allocate(Layout layout) const;
};

struct FusedImplementation;

struct Implementation {
    int width, rank;
    std::size_t (*capacity)(LinearPolicy down, LinearPolicy up, bool injection, int first,
                            int last);
    void (*launch)(Weights, const Tensor&, Tensor&, Tensor*, Workspace, CudaExecutionView);
    const FusedImplementation* fused = nullptr;
};

struct FusedImplementation {
    std::size_t (*capacity)(LinearPolicy, LinearPolicy, bool, int, int);
    void (*launch)(Weights, hc::Operands, Tensor&, Tensor*, MemorySpan, CudaExecutionView);
};

void validate_mix(Weights, const Tensor&, MemoryArena&, Tensor&, Tensor*, CudaExecutionView,
                  common::operand::Range scratch, common::operand::Range updated);
const Implementation& implementation(LinearProfile down, LinearProfile up);
} // namespace ninfer::ops::detail::hc::mix::fp8
