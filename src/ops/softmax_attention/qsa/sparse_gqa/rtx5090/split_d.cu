#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/launch_eight_head.h"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/split_d.cuh"

namespace ninfer::ops::detail::qsa {
namespace {

using EightHeadGeometry = HeadGeometry<16, 2>;
constexpr HeadCounts kEightHeads{EightHeadGeometry::query_heads, EightHeadGeometry::kv_heads};

template <KvCacheStorage Storage, bool Ragged>
void launch_split_d(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, SparseGqaPlan plan,
                    SparseGqaLaunchPlan launch, int queries, bool programmatic,
                    CudaExecutionView execution) {
    const auto grid = [&] {
        if constexpr (Ragged)
            if (a.adjacent_splits) return dim3(queries * kEightHeads.kv * a.splits);
        return dim3(queries * kEightHeads.kv, a.splits);
    }();
    const auto submit = [&]<int N, int Warps, int DimWarps, int MinBlocks> {
        constexpr bool quantized = kSparseQuantized<Storage>;
        constexpr auto load      = quantized ? SparseGqaLoad::Aliased : SparseGqaLoad::Reused;
        constexpr bool reuse_key = quantized && N == 64;
        constexpr auto kernel =
            sparse_gqa_split_d_kernel<Storage, N, Warps, DimWarps, true, load, EightHeadGeometry,
                                      MinBlocks, Ragged, reuse_key>;
        constexpr int bytes =
            sizeof(SparseGqaSplitDStorage<Storage, N, Warps, DimWarps, load, reuse_key>);
        const int shared = common::prepare_shared<bytes, kernel, true>();
        kernel<<<grid, Warps * 32, shared, execution.stream()>>>(a, programmatic);
    };
    if (plan.key_rows == 16) {
        submit.template operator()<16, 2, 2, 6>();
    } else if (plan.key_rows == 32) {
        if (launch.kernel == SparseGqaKernel::SplitDSequence)
            submit.template operator()<32, 4, 2, 4>();
        else
            submit.template operator()<32, 2, 2, 6>();
    } else {
        if constexpr (Storage == KvCacheStorage::Fp8KeyNvfp4Value && !Ragged) {
            if (launch.kernel == SparseGqaKernel::SplitDFour) {
                submit.template operator()<64, 4, 4, 3>();
                return;
            }
        }
        if constexpr (Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 ||
                      Storage == KvCacheStorage::Fp8KeyNvfp4Value) {
            // Four key stripes retain 16 resident warps when two packed tiles fit.
            if (queries >= 96) {
                submit.template operator()<64, 8, 2, 2>();
                return;
            }
        }
        submit.template operator()<64, 4, 2, 3>();
    }
}

template <KvCacheStorage Storage, bool Ragged>
void launch_merge(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, bool partial, int queries,
                  bool programmatic, CudaExecutionView execution) {
    const auto submit = [&](auto kernel, int blocks, int threads) {
        if (programmatic)
            CUDA_CHECK(pdl::launch_dependent({dim3(blocks), dim3(threads), 0, execution.stream()},
                                             kernel, a, true));
        else
            kernel<<<blocks, threads, 0, execution.stream()>>>(a, false);
    };
    const auto warp_rows = [&]<int Heads> {
        constexpr auto kernel =
            sparse_gqa_eight_head_merge_kernel<Storage, Heads, EightHeadGeometry, Ragged>;
        submit(kernel, queries * (kEightHeads.query / Heads), Heads * 32);
    };
    if (!partial) {
        submit(sparse_gqa_eight_head_merge_kernel<Storage, 1, EightHeadGeometry, Ragged>, 1, 32);
    } else if (queries >= 256) {
        warp_rows.template operator()<8>();
    } else if (programmatic) {
        submit(sparse_gqa_dimension_merge_kernel<Storage, 4, EightHeadGeometry, Ragged>,
               queries * kEightHeads.query, 128);
    } else {
        warp_rows.template operator()<4>();
    }
}

} // namespace

template <class Arguments>
void launch_sparse_gqa_eight_head(Arguments args, KvCacheStorage storage, SparseGqaPlan plan,
                                  SparseGqaLaunchPlan launch, int queries,
                                  CudaExecutionView execution) {
    constexpr bool Ragged = std::is_same_v<Arguments, RaggedSparseGqaArguments>;
    const bool split_d    = launch.kernel == SparseGqaKernel::SplitD ||
                         launch.kernel == SparseGqaKernel::SplitDSequence ||
                         launch.kernel == SparseGqaKernel::SplitDFour;
    const bool merge_node = Ragged ? plan.partial : plan.merge_node;
    const bool programmatic =
        !Ragged && merge_node && queries <= 16 &&
        (storage != KvCacheStorage::Int8Group64 || args.tokens == 1 || queries <= 8);
    if (!split_d && !programmatic) {
        launch_sparse_gqa_instance(args, storage, kEightHeads, plan, launch, queries, execution);
        return;
    }
    if (!split_d) {
        auto producer       = plan;
        producer.merge_node = producer.partial = false;
        launch_sparse_gqa_instance(args, storage, kEightHeads, producer, launch, queries,
                                   execution);
    }

    SparseGqaKernelArguments<EightHeadGeometry, Ragged> a{args};
    a.splits            = launch.splits;
    const auto dispatch = [&]<KvCacheStorage Storage> {
        if (split_d) launch_split_d<Storage>(a, plan, launch, queries, programmatic, execution);
        if (merge_node) launch_merge<Storage>(a, plan.partial, queries, programmatic, execution);
    };
    switch (storage) {
    case KvCacheStorage::BFloat16:
        dispatch.template operator()<KvCacheStorage::BFloat16>();
        break;
    case KvCacheStorage::Fp8E4m3fnGroup128Ue8m0:
        dispatch.template operator()<KvCacheStorage::Fp8E4m3fnGroup128Ue8m0>();
        break;
    case KvCacheStorage::Int8Group64:
        dispatch.template operator()<KvCacheStorage::Int8Group64>();
        break;
    case KvCacheStorage::Nvfp4Group16:
        dispatch.template operator()<KvCacheStorage::Nvfp4Group16>();
        break;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        dispatch.template operator()<KvCacheStorage::Fp8KeyNvfp4Value>();
        break;
    }
}

template void launch_sparse_gqa_eight_head(SparseGqaArguments, KvCacheStorage, SparseGqaPlan,
                                           SparseGqaLaunchPlan, int, CudaExecutionView);
template void launch_sparse_gqa_eight_head(RaggedSparseGqaArguments, KvCacheStorage, SparseGqaPlan,
                                           SparseGqaLaunchPlan, int, CudaExecutionView);

} // namespace ninfer::ops::detail::qsa
