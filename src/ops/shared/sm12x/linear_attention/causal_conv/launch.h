#pragma once

#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ops/common/linear_attention/operands.h"
#include "ops/shared/sm12x/linear_attention/policy.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {

struct CausalConvOutputDesc {
    void* out0      = nullptr;
    void* out1      = nullptr;
    void* out2      = nullptr;
    std::int32_t c0 = 0;
    std::int32_t c1 = 0;
    std::int32_t c2 = 0;
    bool is_split   = false;
};

void launch_causal_conv_direct(const void* x, const void* weight, const void* state_in,
                               void* state_out, const CausalConvOutputDesc& out,
                               const common::ValidatedCausalConv& v, const TargetPolicy& policy,
                               cudaStream_t stream);

void launch_causal_conv_batched(const void* x, const void* weight, const std::byte* arena_base,
                                const std::int64_t* src_offsets, const std::int64_t* dst_offsets,
                                const std::int32_t* valid_columns, void* conv_record,
                                const CausalConvOutputDesc& out,
                                const common::ValidatedCausalConv& v, cudaStream_t stream);

void launch_causal_conv_ragged(const void* x, const void* weight, const std::int32_t* cu_seqlens,
                               const std::byte* arena_base, const std::int64_t* src_offsets,
                               const std::int64_t* dst_offsets, const CausalConvOutputDesc& out,
                               const common::ValidatedCausalConv& v, const TargetPolicy& policy,
                               cudaStream_t stream);

} // namespace ninfer::ops::sm12x::linear_attn
