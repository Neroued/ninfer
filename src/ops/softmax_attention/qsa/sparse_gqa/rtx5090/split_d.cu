#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/split_d.cuh"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/merge.cuh"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage, bool Ragged>
void launch_split_d(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, SparseGqaLaunchPlan plan,
                    int queries, CudaExecutionView execution) {
    const auto grid = [&] {
        if constexpr (Ragged)
            if (a.adjacent_splits) return dim3(queries * a.kv_heads * a.splits);
        return dim3(queries * a.kv_heads, a.splits);
    }();
    const bool programmatic = plan.merge == SparseGqaMerge::DimensionPdl;
    constexpr bool native   = Storage == KvCacheStorage::BFloat16;
    constexpr bool fp8_key  = Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 ||
                             Storage == KvCacheStorage::Fp8KeyNvfp4Value;
    const auto kernel_for = [&]<int N, int Warps, int MinBlocks, SparseGqaLoad load> {
        constexpr bool reuse_key = !native && N == 64;
        constexpr auto kernel =
            sparse_gqa_split_d_kernel<Storage, N, Warps, load, MinBlocks, Ragged, reuse_key>;
        constexpr int bytes = sizeof(SparseGqaSplitDStorage<Storage, N, Warps, load, reuse_key>);
        const int shared    = common::prepare_shared<bytes, kernel, true>();
        kernel<<<grid, Warps * 32, shared, execution.stream()>>>(a, programmatic);
    };
    const auto submit = [&]<int N, int Warps, int MinBlocks> {
        if constexpr (native) {
            if (plan.load == SparseGqaLoad::Reused)
                kernel_for.template operator()<N, Warps, MinBlocks, SparseGqaLoad::Reused>();
            else
                kernel_for.template operator()<N, Warps, MinBlocks, SparseGqaLoad::Direct>();
        } else {
            kernel_for.template operator()<N, Warps, MinBlocks, SparseGqaLoad::Aliased>();
        }
    };
    const auto launch_producer = [&] {
        switch (plan.kernel) {
        case SparseGqaKernel::SplitD16:
            if constexpr (native || Storage == KvCacheStorage::Int8Group64 ||
                          Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0) {
                submit.template operator()<16, 2, 6>();
                return;
            }
            break;
        case SparseGqaKernel::SplitD32:
            if constexpr (native) {
                submit.template operator()<32, 2, 6>();
                return;
            }
            break;
        case SparseGqaKernel::SplitD32Sequence:
            if constexpr (!fp8_key) {
                submit.template operator()<32, 4, 4>();
                return;
            }
            break;
        case SparseGqaKernel::SplitD64:
            submit.template operator()<64, 4, 3>();
            return;
        case SparseGqaKernel::SplitD64Wide:
            if constexpr (fp8_key) {
                submit.template operator()<64, 8, 2>();
                return;
            }
            break;
        default:
            throw std::logic_error("qsa_sparse_gqa: expected a Split-D kernel");
        }
        throw std::logic_error("qsa_sparse_gqa: invalid Split-D kernel for KV storage");
    };
    launch_producer();
    CUDA_CHECK(cudaGetLastError());
    if constexpr (!Ragged) {
        if (programmatic)
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(queries * a.query_heads * (kSparseRotatedValue<Storage> ? 1 : 4)), dim3(128),
                 0, execution.stream()},
                sparse_gqa_dimension_merge_kernel<Storage>, a));
    }
}

template <KvCacheStorage Storage, bool Vector, bool Ragged>
void launch_split_d_fallback(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries,
                             CudaExecutionView execution) {
    constexpr auto load =
        kSparseQuantized<Storage> ? SparseGqaLoad::Aliased : SparseGqaLoad::Direct;
    constexpr auto tile      = sparse_gqa_fallback_tile(Storage);
    constexpr bool reuse_key = kSparseQuantized<Storage> && tile.rows == 64;
    constexpr auto kernel =
        sparse_gqa_split_d_kernel<Storage, tile.rows, tile.warps, load, tile.min_blocks, Ragged,
                                  reuse_key, Vector, true>;
    constexpr int bytes =
        sizeof(SparseGqaSplitDStorage<Storage, tile.rows, tile.warps, load, reuse_key>);
    const int shared = common::prepare_shared<bytes, kernel, true>();
    // Keep one KV head's pages resident across neighboring query CTAs.
    kernel<<<dim3(queries, a.splits, a.kv_heads), tile.warps * 32, shared, execution.stream()>>>(
        a, false);
}

#define FALLBACK(S, V, R)                                                                          \
    template void launch_split_d_fallback<KvCacheStorage::S, V, R>(                                \
        SparseGqaKernelArguments<EightHeadGeometry, R>, int, CudaExecutionView)
#define CODEC(S)                                                                                   \
    FALLBACK(S, true, true);                                                                       \
    FALLBACK(S, true, false);                                                                      \
    FALLBACK(S, false, true);                                                                      \
    FALLBACK(S, false, false)
CODEC(BFloat16);
CODEC(Int8Group64);
CODEC(Fp8E4m3fnGroup128Ue8m0);
CODEC(Nvfp4Group16);
CODEC(Fp8KeyNvfp4Value);
#undef CODEC
#undef FALLBACK

#define NINFER_INSTANTIATE_SPLIT_D(Storage)                                                        \
    template void launch_split_d<KvCacheStorage::Storage>(                                         \
        SparseGqaKernelArguments<EightHeadGeometry, false>, SparseGqaLaunchPlan, int,              \
        CudaExecutionView);                                                                        \
    template void launch_split_d<KvCacheStorage::Storage>(                                         \
        SparseGqaKernelArguments<EightHeadGeometry, true>, SparseGqaLaunchPlan, int,               \
        CudaExecutionView)

NINFER_INSTANTIATE_SPLIT_D(BFloat16);
NINFER_INSTANTIATE_SPLIT_D(Int8Group64);
NINFER_INSTANTIATE_SPLIT_D(Fp8E4m3fnGroup128Ue8m0);
NINFER_INSTANTIATE_SPLIT_D(Nvfp4Group16);
NINFER_INSTANTIATE_SPLIT_D(Fp8KeyNvfp4Value);

#undef NINFER_INSTANTIATE_SPLIT_D

} // namespace ninfer::ops::detail::qsa
