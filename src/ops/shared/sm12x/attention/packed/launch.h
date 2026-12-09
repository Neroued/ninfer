#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/geometry.h"
#include "ops/common/attention/operands.h"
#include "ops/common/attention/planner.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

struct alignas(16) PackedAttentionTile {
    std::int32_t q0;
    std::int32_t begin;
    std::int32_t end;
    std::int32_t reserved;
};

static_assert(sizeof(PackedAttentionTile) == 16);

void launch_prepare_packed_tiles(const std::int32_t* cu_seqlens, std::int32_t segments,
                                 std::int32_t query_rows, PackedAttentionTile* tiles,
                                 std::int32_t max_tiles, std::int32_t tokens, cudaStream_t stream);

void launch_noncausal_d64(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& ops_desc,
                          AttentionHeadGeometry geometry, const PackedAttentionTile* tiles,
                          std::int32_t query_tiles, std::int32_t uniform_seg, std::int32_t tile_size,
                          bool causal, float* lse_out, Tensor& out, cudaStream_t stream);

void launch_noncausal_d72(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& ops_desc,
                          AttentionHeadGeometry geometry, const PackedAttentionTile* tiles,
                          std::int32_t query_tiles, std::int32_t uniform_seg, std::int32_t tile_size,
                          bool causal, float* lse_out, Tensor& out, cudaStream_t stream);

void launch_noncausal_general(const Tensor& q, const Tensor& k, const Tensor& v,
                              const common::ValidatedDenseOperands& ops_desc,
                              AttentionHeadGeometry geometry, const PackedAttentionTile* tiles,
                              std::int32_t query_tiles, std::int32_t uniform_seg, bool causal,
                              const AttentionMathOptions& opts, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::sm12x_attn
