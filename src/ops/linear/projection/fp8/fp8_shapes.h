#pragma once
#include "ops/linear/kernels/fp8/fp8_launch.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"

namespace ninfer::ops::detail {
struct Fp8LinearShape {
    std::int32_t n, k;
    Fp8Launch a16;
    void (*a8)(const Tensor&, const Weight&, Tensor&, Fp8A8Workspace, cudaStream_t);
    bool (*uses_a8)(std::int32_t min_tokens, std::int32_t max_tokens);
    std::size_t (*partial_capacity_bytes)(std::int32_t min_tokens,
                                          std::int32_t max_tokens) = nullptr;
};

extern const Fp8LinearShape kFp8N14336K5120;
extern const Fp8LinearShape kFp8N14976K5120;
extern const Fp8LinearShape kFp8N5120K5120;
extern const Fp8LinearShape kFp8N16384K5120;
extern const Fp8LinearShape kFp8N34816K5120;
extern const Fp8LinearShape kFp8N5120K6144;
extern const Fp8LinearShape kFp8N5120K17408;
extern const Fp8LinearShape kFp8N248320K5120;
extern const Fp8LinearShape kFp8N2048K2048;
extern const Fp8LinearShape kFp8N2048K4096;
extern const Fp8LinearShape kFp8N248320K2048;
} // namespace ninfer::ops::detail
