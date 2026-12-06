#include "ops/softmax_attention/sliding_window/launch.h"

#include "core/device.h"
#include "ops/softmax_attention/kernels/context_query/group3_launch.cuh"
#include "ops/common/host/operands.h"
#include "ops/softmax_attention/kernels/context_query/cyclic.cuh"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

__global__ void sliding_window_attention_idle_kernel() {}

template <int Tokens, class Launch>
void dispatch_token_case(Launch&& launch) {
    constexpr int Warps = (Tokens + 3) / 4;
    launch.template operator()<Tokens, Warps>();
}

template <class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
#define NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(TOKENS)                                         \
    case TOKENS:                                                                                   \
        dispatch_token_case<TOKENS>(launch);                                                       \
        return
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(1);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(2);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(3);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(4);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(5);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(6);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(7);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(8);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(9);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(10);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(11);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(12);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(13);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(14);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(15);
        NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(16);
#undef NINFER_SLIDING_WINDOW_ATTENTION_TOKEN_CASE
    default:
        throw std::invalid_argument("sliding_window_attention: unsupported T");
    }
}

} // namespace

void launch_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     float scale, const ConstCyclicKVCacheLayerView& context,
                                     const SlidingWindowLaunchShape& plan, Tensor& partial_acc,
                                     Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                     cudaStream_t stream) {
    const bool direct = plan.split_capacity == 1;
    if ((plan.window != 2048 && plan.window != 4096) ||
        context.capacity != static_cast<std::uint32_t>(plan.window) ||
        (plan.reduce_warps != 1 && plan.reduce_warps != 4) || plan.split_capacity < 1 ||
        plan.split_capacity > kSlidingWindowMaxSplits)
        throw std::invalid_argument("sliding_window_attention: inconsistent plan");
    const auto geometry = [&]<int KVHeads>() {
        dispatch_tokens(plan.tokens, [&]<int Tokens, int Warps>() {
            constexpr int KeyBlock = 32;
            constexpr std::size_t SmemBytes =
                2u * KeyBlock * kContextQueryHeadDim * sizeof(__nv_bfloat16);
            // Window determines visibility and ring addressing, not the MMA storage layout.
            const auto partial = [&]<bool Direct>() {
                const dim3 grid(KVHeads, Direct ? 1 : plan.split_capacity, q.ne[3]);
                sliding_window_attention_split_partial_kernel<Tokens, Warps, KeyBlock, Direct,
                                                              KVHeads>
                    <<<grid, Warps * 32, SmemBytes, stream>>>(
                        static_cast<const __nv_bfloat16*>(q.data),
                        static_cast<const __nv_bfloat16*>(query_k.data),
                        static_cast<const __nv_bfloat16*>(query_v.data),
                        static_cast<const std::int32_t*>(positions.data),
                        static_cast<const std::int32_t*>(valid_columns.data),
                        static_cast<const std::int64_t*>(context.k.records.byte_offsets.data),
                        static_cast<const std::int64_t*>(context.v.records.byte_offsets.data),
                        common::operand::state_field_base<const __nv_bfloat16>(context.k),
                        common::operand::state_field_base<const __half>(context.v),
                        static_cast<int>(context.padded_capacity), plan.window - 1,
                        plan.max_context, Direct ? 1 : plan.split_capacity, scale,
                        static_cast<float*>(partial_acc.data), static_cast<float*>(partial_m.data),
                        static_cast<float*>(partial_l.data), static_cast<__nv_bfloat16*>(out.data));
                CUDA_CHECK(cudaGetLastError());
            };
            if (direct) {
                partial.template operator()<true>();
                // Preserve the reduction slot for graph updates.
                sliding_window_attention_idle_kernel<<<1, 1, 0, stream>>>();
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            partial.template operator()<false>();
            const auto reduce = [&]<int ReduceWarps>() {
                constexpr int Rows = KVHeads * kContextQueryGroup * Tokens;
                const dim3 grid((Rows + ReduceWarps - 1) / ReduceWarps, 1, q.ne[3]);
                sliding_window_attention_reduce_kernel<Tokens, KeyBlock, ReduceWarps, KVHeads>
                    <<<grid, ReduceWarps * 32, 0, stream>>>(
                        static_cast<const float*>(partial_acc.data),
                        static_cast<const float*>(partial_m.data),
                        static_cast<const float*>(partial_l.data),
                        static_cast<const std::int32_t*>(positions.data),
                        static_cast<const std::int32_t*>(valid_columns.data), plan.window - 1,
                        plan.max_context, plan.split_capacity,
                        static_cast<__nv_bfloat16*>(out.data));
                CUDA_CHECK(cudaGetLastError());
            };
            if (plan.reduce_warps == 4)
                reduce.template operator()<4>();
            else
                reduce.template operator()<1>();
        });
    };
    if (plan.geometry.kv_heads == 4)
        geometry.template operator()<4>();
    else
        geometry.template operator()<8>();
}

void launch_causal_sliding_window_attention(const Tensor& q, const Tensor& query_k,
                                            const Tensor& query_v, const Tensor& positions,
                                            const Tensor& valid_columns, float scale,
                                            const ConstCyclicKVCacheLayerView& context,
                                            const CausalSlidingWindowAttentionPlan& plan,
                                            Tensor& partial_acc, Tensor& partial_m,
                                            Tensor& partial_l, Tensor& out, cudaStream_t stream) {
    constexpr int KVHeads = 2;
    constexpr int Group   = 8;
    const auto launch     = [&]<int KeyBlock>() {
        dispatch_tokens(plan.tokens, [&]<int Tokens, int>() {
            constexpr int Warps             = std::min((Tokens + 1) / 2, KeyBlock / 8);
            constexpr int QueryTiles        = (Tokens * Group + Warps * 16 - 1) / (Warps * 16);
            constexpr std::size_t SmemBytes = 2u * KeyBlock * kContextQueryHeadDim * sizeof(__half);
            const dim3 grid(KVHeads * QueryTiles, plan.split_capacity, q.ne[3]);
            const auto* pos   = static_cast<const std::int32_t*>(positions.data);
            const auto* valid = static_cast<const std::int32_t*>(valid_columns.data);
            auto* acc         = static_cast<float*>(partial_acc.data);
            auto* m           = static_cast<float*>(partial_m.data);
            auto* l           = static_cast<float*>(partial_l.data);
            auto* output      = static_cast<__nv_bfloat16*>(out.data);
            sliding_window_attention_split_partial_kernel<Tokens, Warps, KeyBlock, false, KVHeads,
                                                              Group, true>
                <<<grid, Warps * 32, SmemBytes, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data),
                    static_cast<const __nv_bfloat16*>(query_k.data),
                    static_cast<const __nv_bfloat16*>(query_v.data), pos, valid,
                    static_cast<const std::int64_t*>(context.k.records.byte_offsets.data),
                    static_cast<const std::int64_t*>(context.v.records.byte_offsets.data),
                    common::operand::state_field_base<const __nv_bfloat16>(context.k),
                    common::operand::state_field_base<const __half>(context.v),
                    static_cast<int>(context.padded_capacity), plan.window - 1, plan.max_context,
                    plan.split_capacity, scale, acc, m, l, output);
            CUDA_CHECK(cudaGetLastError());

            const auto reduce = [&]<int ReduceWarps>() {
                constexpr int Rows = KVHeads * Group * Tokens;
                const dim3 reduce_grid((Rows + ReduceWarps - 1) / ReduceWarps, 1, q.ne[3]);
                sliding_window_attention_reduce_kernel<Tokens, KeyBlock, ReduceWarps, KVHeads,
                                                           kContextQueryMaxSplit, Group>
                    <<<reduce_grid, ReduceWarps * 32, 0, stream>>>(
                        acc, m, l, pos, valid, plan.window - 1, plan.max_context,
                        plan.split_capacity, output);
                CUDA_CHECK(cudaGetLastError());
            };
            if (plan.reduce_warps == 1)
                reduce.template operator()<1>();
            else
                reduce.template operator()<4>();
        });
    };
    if (plan.key_block == 16)
        launch.template operator()<16>();
    else
        launch.template operator()<32>();
}

void launch_block_sliding_window_attention(const Tensor& q, const Tensor& query_k,
                                           const Tensor& query_v, const Tensor& context_lengths,
                                           const Tensor& valid_columns, float scale,
                                           const ConstCyclicKVCacheLayerView& context,
                                           const BlockSlidingWindowAttentionPlan& plan,
                                           Tensor& partial_acc, Tensor& partial_m,
                                           Tensor& partial_l, Tensor& out, cudaStream_t stream) {
    Group3Arguments args{
        .q             = static_cast<const __nv_bfloat16*>(q.data),
        .query_k       = static_cast<const __nv_bfloat16*>(query_k.data),
        .query_v       = static_cast<const __nv_bfloat16*>(query_v.data),
        .lengths       = static_cast<const std::int32_t*>(context_lengths.data),
        .valid         = static_cast<const std::int32_t*>(valid_columns.data),
        .key_offsets   = static_cast<const std::int64_t*>(context.k.records.byte_offsets.data),
        .value_offsets = static_cast<const std::int64_t*>(context.v.records.byte_offsets.data),
        .context_k     = common::operand::state_field_base<const __nv_bfloat16>(context.k),
        .context_v     = common::operand::state_field_base<const __half>(context.v),
        .record_extent = static_cast<int>(context.padded_capacity),
        .window_mask   = plan.window - 1,
        .max_context   = plan.max_context,
        .splits        = plan.split_capacity,
        .tokens        = plan.tokens,
        .scale         = scale,
        .partial       = static_cast<__half*>(partial_acc.data),
        .maxima        = static_cast<float*>(partial_m.data),
        .normalizers   = static_cast<float*>(partial_l.data),
        .output        = static_cast<__nv_bfloat16*>(out.data),
    };
    launch_group3<false>(args, q.ne[3], plan.schedule, plan.reduce_warps, stream);
}

} // namespace ninfer::ops::detail
