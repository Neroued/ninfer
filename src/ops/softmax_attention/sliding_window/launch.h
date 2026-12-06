#pragma once

#include "ops/softmax_attention/sliding_window/plan.h"

namespace ninfer::ops::detail {

void launch_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     float scale, const ConstCyclicKVCacheLayerView& context,
                                     const SlidingWindowLaunchShape& plan, Tensor& partial_acc,
                                     Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                     cudaStream_t stream);

void launch_causal_sliding_window_attention(const Tensor& q, const Tensor& query_k,
                                            const Tensor& query_v, const Tensor& positions,
                                            const Tensor& valid_columns, float scale,
                                            const ConstCyclicKVCacheLayerView& context,
                                            const CausalSlidingWindowAttentionPlan& plan,
                                            Tensor& partial_acc, Tensor& partial_m,
                                            Tensor& partial_l, Tensor& out, cudaStream_t stream);

void launch_block_sliding_window_attention(const Tensor& q, const Tensor& query_k,
                                           const Tensor& query_v, const Tensor& context_lengths,
                                           const Tensor& valid_columns, float scale,
                                           const ConstCyclicKVCacheLayerView& context,
                                           const BlockSlidingWindowAttentionPlan& plan,
                                           Tensor& partial_acc, Tensor& partial_m,
                                           Tensor& partial_l, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
