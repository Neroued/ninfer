#include "ops/kv_cache/context_materialize/dispatch.h"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/kv_cache/context_materialize/projection.cuh"
#include "core/platform.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::ops::detail::context_kv {
namespace {

template <int Hidden, int KVHeads, int Rows, int Columns, int BlockK, int ColumnWarps>
void launch_mma(const Tensor& x, const Tensor& positions, const Tensor& counts,
                const int* token_to_seq, DeviceLayers layers,
                ContextKVMaterializeExecutionEnvelope envelope, const Tensor& scratch,
                cudaStream_t stream) {
    constexpr int bytes = sizeof(MaterializeStorage<Rows, Columns, BlockK>);
    constexpr auto kernel =
        context_kv_mma_kernel<Hidden, KVHeads, Rows, Columns, BlockK, ColumnWarps>;
    (void)common::prepare_shared<bytes, kernel, true>();
    kernel<<<dim3(KVHeads * kHeadDim / Rows, (envelope.max_count * x.ne[2] + Columns - 1) / Columns,
                  2 * kLayers),
             Rows / 16 * ColumnWarps * 32, bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const int*>(positions.data),
        static_cast<const int*>(counts.data), token_to_seq, layers,
        static_cast<float*>(scratch.data), x.ne[1], x.ne[2], envelope.min_count,
        envelope.max_count);
    CUDA_CHECK(cudaGetLastError());
}

template <int Hidden, int KVHeads, int Columns, int KWarps>
void launch_grouped(const Tensor& x, const Tensor& positions, const Tensor& counts,
                    const int* token_to_seq, DeviceLayers layers,
                    ContextKVMaterializeExecutionEnvelope envelope, const Tensor& scratch,
                    cudaStream_t stream) {
    using Schedule        = GroupedSchedule<Hidden, Columns, KWarps>;
    constexpr auto kernel = context_kv_grouped_kernel<Hidden, KVHeads, Columns, KWarps>;
    const int shared      = common::prepare_shared<Schedule::kSharedBytes, kernel>();
    kernel<<<dim3(KVHeads * kHeadDim / Schedule::kBlockRows,
                  (envelope.max_count * x.ne[2] + Columns - 1) / Columns, 2 * kLayers),
             Schedule::kThreads, shared, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const int*>(positions.data),
        static_cast<const int*>(counts.data), token_to_seq, layers,
        static_cast<float*>(scratch.data), x.ne[1], x.ne[2], envelope.min_count,
        envelope.max_count);
    CUDA_CHECK(cudaGetLastError());
}

template <int KVHeads, auto Projection, bool KeyPost>
void launch_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts,
    const Tensor* token_to_seq,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    const ContextKVMaterializeProfile& profile, ContextKVMaterializeExecutionEnvelope envelope,
    const Tensor& key_scratch, cudaStream_t stream) {
    const auto device_layers = make_device_layers(layers, profile);
    const auto* seq_ptr      = token_to_seq ? static_cast<const int*>(token_to_seq->data) : nullptr;
    Projection(context, positions, counts, seq_ptr, device_layers, envelope, key_scratch, stream);
    if constexpr (KeyPost) {
        context_kv_key_post_kernel<KVHeads>
            <<<dim3(envelope.max_count * context.ne[2], kLayers), KVHeads * 32, 0, stream>>>(
                static_cast<const float*>(key_scratch.data),
                static_cast<const int*>(positions.data), static_cast<const int*>(counts.data),
                seq_ptr, device_layers, context.ne[2], context.ne[1], envelope.min_count,
                envelope.max_count);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int Hidden, int KVHeads, int Rows, int Columns, int BlockK, int ColumnWarps>
constexpr auto mma_route(int last_column) {
    constexpr bool key_post = Rows < kHeadDim;
    return ContextKVMaterializeImplementation{
        last_column,
        launch_materialize<KVHeads, launch_mma<Hidden, KVHeads, Rows, Columns, BlockK, ColumnWarps>,
                           key_post>,
        key_post};
}

template <int Hidden, int KVHeads, int Columns, int KWarps = 8>
constexpr auto grouped_route(int last_column) {
    return ContextKVMaterializeImplementation{
        last_column,
        launch_materialize<KVHeads, launch_grouped<Hidden, KVHeads, Columns, KWarps>, true>, true};
}

constexpr std::array kQ8H5120{
    grouped_route<5120, 8, 16>(16),
    grouped_route<5120, 8, 24>(24),
    grouped_route<5120, 8, 16>(32),
    mma_route<5120, 8, 64, 32, 128, 2>(64),
    mma_route<5120, 8, 64, 80, 128, 5>(80),
    mma_route<5120, 8, 64, 96, 128, 6>(96),
#if NINFER_TARGET_SPARK
    mma_route<5120, 8, 128, 64, 128, 2>(INT32_MAX),
#else
    mma_route<5120, 8, 128, 64, 128, 2>(256), mma_route<5120, 8, 64, 64, 64, 2>(INT32_MAX),
#endif
};

constexpr std::array kQ8H2048{
#if NINFER_TARGET_SPARK
    grouped_route<2048, 2, 8>(24),
    grouped_route<2048, 2, 16, 4>(80),
    mma_route<2048, 2, 32, 32, 128, 2>(192),
    mma_route<2048, 2, 128, 64, 128, 2>(384),
    mma_route<2048, 2, 64, 64, 64, 2>(512),
    mma_route<2048, 2, 64, 32, 128, 2>(768),
    mma_route<2048, 2, 128, 128, 64, 2>(1024),
    mma_route<2048, 2, 64, 64, 64, 2>(1792),
    mma_route<2048, 2, 128, 128, 64, 2>(INT32_MAX),
#else
    grouped_route<2048, 2, 8>(24),           grouped_route<2048, 2, 16>(32),
    grouped_route<2048, 2, 16, 4>(80),       mma_route<2048, 2, 32, 32, 128, 2>(192),
    mma_route<2048, 2, 64, 32, 128, 2>(256), mma_route<2048, 2, 64, 64, 64, 2>(512),
    mma_route<2048, 2, 64, 32, 128, 2>(768), mma_route<2048, 2, 128, 128, 64, 2>(1024),
    mma_route<2048, 2, 64, 64, 64, 2>(1792), mma_route<2048, 2, 128, 128, 64, 2>(INT32_MAX),
#endif
};

} // namespace
} // namespace ninfer::ops::detail::context_kv

namespace ninfer::ops::detail {

ContextKVMaterializeSchedule
context_kv_materialize_schedule(const ContextKVMaterializeProfile& profile) {
    using namespace context_kv;
    if (profile.head_dim == kHeadDim && profile.capacity == kCapacity && profile.epsilon > 0 &&
        std::isfinite(profile.epsilon) && profile.theta > 0 && std::isfinite(profile.theta)) {
        if (profile.weight_type == QType::Q8_G32_FP16) {
            if (profile.hidden_size == 5120 && profile.kv_heads == 8) return kQ8H5120;
            if (profile.hidden_size == 2048 && profile.kv_heads == 2) return kQ8H2048;
        }
        if (profile.weight_type == QType::BF16 && profile.hidden_size == 4096 &&
            profile.kv_heads == 4)
            return bf16_context_kv_materialize_schedule();
    }
    throw std::invalid_argument("context_kv_materialize: unsupported mathematical profile");
}

} // namespace ninfer::ops::detail
