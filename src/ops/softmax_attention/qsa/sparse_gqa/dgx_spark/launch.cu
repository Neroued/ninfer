#include "ops/softmax_attention/qsa/sparse_gqa/dgx_spark/plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/columns.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/dgx_spark/grouped.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/kernel.cuh"

namespace ninfer::ops::detail::qsa {
namespace {
template <KvCacheStorage Storage, bool Vector, SparseGqaLoad Load, int N, int Parts,
          int PrefixQueries = 0, bool ScaleTile = false, class Geometry, bool Ragged>
void launch_columns(SparseGqaKernelArguments<Geometry, Ragged> a, int queries,
                    cudaStream_t stream) {
    constexpr bool SharedScales =
        SparseGqaCodec<Storage, true>::format == KvCacheVectorFormat::Fp8E4m3fnGroup128Ue8m0 &&
        N == 16 && Parts == 2 && (PrefixQueries == 8 || ScaleTile) && Vector &&
        Load == SparseGqaLoad::Staged;
    constexpr auto kernel =
        sparse_gqa_columns_kernel<Storage, N, Parts, Vector, Load, PrefixQueries, SharedScales,
                                  Geometry, Ragged>;
    constexpr int bytes =
        sizeof(SparseGqaOutputTile<Storage, N, Parts, Vector, Load, SharedScales>);
    const int shared = common::prepare_shared<bytes, kernel, true>();
    a.key_rows       = N;
    kernel<<<dim3(queries * a.kv_heads, a.splits), Parts * 32, shared, stream>>>(a);
}

template <KvCacheStorage Storage, bool Vector, SparseGqaLoad Load, class Geometry, bool Ragged>
void launch_mma(SparseGqaKernelArguments<Geometry, Ragged> a, SparseGqaLaunchPlan plan, int queries,
                cudaStream_t stream, bool direct_short = false) {
    switch (plan.kernel) {
    case SparseGqaKernel::Columns16:
        if (direct_short)
            launch_columns<Storage, Vector, Load, 16, 2, 0, true>(a, queries, stream);
        else
            launch_columns<Storage, Vector, Load, 16, 2>(a, queries, stream);
        break;
    case SparseGqaKernel::Columns32:
        launch_columns<Storage, Vector, Load, 32, 2>(a, queries, stream);
        break;
    case SparseGqaKernel::Columns32Wide:
        launch_columns<Storage, Vector, Load, 32, 4>(a, queries, stream);
        break;
    case SparseGqaKernel::Sequence:
        sparse_gqa_mma_kernel<Storage, 32, 2, Vector, Load>
            <<<dim3(queries * a.kv_heads, a.splits), 64,
               sizeof(SparseGqaStorage<Storage, 32, 2, Load>), stream>>>(a);
        break;
    case SparseGqaKernel::SplitD:
        throw std::logic_error("qsa_sparse_gqa: split-D requires ratio-8 geometry");
    }
}

template <KvCacheStorage Storage, bool Vector, class Geometry, bool Ragged>
void launch(const SparseGqaInput<Ragged>& arguments, SparseGqaPlan plan,
            SparseGqaLaunchPlan selected, int queries, CudaExecutionView execution) {
    SparseGqaKernelArguments<Geometry, Ragged> a{arguments};
    const auto stream = execution.stream();
    a.splits          = selected.splits;
    if constexpr (Geometry::counts == EightHeadGeometry::counts &&
                  (Storage == KvCacheStorage::BFloat16 ||
                   Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0)) {
        if (plan.instance == SparseGqaInstance::BlockUnion) {
            launch_block_union<Storage, Vector>(a, queries, execution);
            return;
        }
        if (selected.kernel == SparseGqaKernel::SplitD) {
            launch_split_d<Storage, Vector>(a, queries, execution);
            if (plan.partial || plan.merge_node)
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(plan.partial ? queries * 4 : 1), dim3(128), 0, stream},
                    sparse_gqa_merge_warp_kernel<Storage, 4, true, false, Geometry, Ragged>, a));
            return;
        }
    }
    // The merge must interpret the same sequence partition as the producing kernel.
    a.key_rows           = selected.kernel == SparseGqaKernel::Columns16 ? 16 : 32;
    constexpr bool Async = kSparseQuantized<Storage> && Vector;
    if (plan.instance == SparseGqaInstance::Grouped) {
        using Instance        = SparseGqaGroupedInstance<Storage, Geometry>;
        constexpr int Queries = Instance::kQueries, N = Instance::kKeyRows,
                      Parts = Instance::kParts, Warps = Instance::kWarps;
        constexpr auto load = Async ? SparseGqaLoad::Staged : SparseGqaLoad::Direct;
        if constexpr (Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 && Vector)
            launch_sparse_gqa_fp8_grouped(arguments, Geometry::counts, selected.splits, queries,
                                          execution);
        else {
            constexpr auto kernel = sparse_gqa_grouped_kernel<Storage, N, Parts, Queries, Vector,
                                                              load, Geometry, Ragged>;
            constexpr int bytes   = Instance::template shared_bytes<Vector, load>;
            const int shared      = common::prepare_shared<bytes, kernel, true>();
            auto prefix           = a;
            prefix.key_rows       = N;
            kernel<<<(queries + Queries - 1) / Queries * a.kv_heads, Warps * 32, shared, stream>>>(
                prefix);
        }
        // Device metadata gives each query to exactly one pass, including mixed histories
        // and partial groups. Both nodes remain present for every bucket.
        // The two passes remain selected only by Device metadata. Avoid a nearly
        // empty final residency wave in the sparse fallback's 16-key tile on GB10.
        if constexpr (Ragged && Storage == KvCacheStorage::BFloat16) {
            launch_columns<Storage, Vector, load, 32, 2, Queries>(a, queries, stream);
            return;
        } else if constexpr (Storage == KvCacheStorage::BFloat16) {
            const auto remainder = (queries * a.kv_heads) % (2 * execution.multiprocessor_count());
            if (a.kv_heads == 1 && remainder > 0 &&
                remainder <= execution.multiprocessor_count() / 2) {
                auto fallback     = a;
                fallback.key_rows = 32;
                launch_columns<Storage, Vector, load, 32, 2, Queries>(fallback, queries, stream);
                return;
            }
        }
        launch_columns<Storage, Vector, load, 16, 2, Queries>(a, queries, stream);
        return;
    }
    const bool direct_short =
        !plan.partial &&
        queries >= sparse_gqa_direct_queries(Geometry::counts, execution.multiprocessor_count());
    if constexpr (Async) {
        if (selected.load == SparseGqaLoad::InPlace)
            launch_mma<Storage, Vector, SparseGqaLoad::InPlace>(a, selected, queries, stream,
                                                                direct_short);
        else
            launch_mma<Storage, Vector, SparseGqaLoad::Staged>(a, selected, queries, stream,
                                                               direct_short);
    } else {
        launch_mma<Storage, Vector, SparseGqaLoad::Direct>(a, selected, queries, stream,
                                                           direct_short);
    }
    if (plan.partial || plan.merge_node) {
        const int blocks = plan.partial ? queries * a.query_heads : 1;
        sparse_gqa_merge_kernel<Storage><<<blocks, 128, 0, stream>>>(a);
    }
}
} // namespace

template <class Arguments>
void launch_sparse_gqa_instance(Arguments a, KvCacheStorage storage, HeadCounts heads,
                                ContextBucket bucket, SparseGqaPlan plan, int queries,
                                bool vector_cache, CudaExecutionView execution) {
    constexpr bool Ragged = std::is_same_v<Arguments, RaggedSparseGqaArguments>;
    if constexpr (Ragged) plan.merge_node = plan.partial;
    const auto selected =
        select_sparse_gqa_launch(storage, heads, bucket, plan,
                                 {a.tokens, Ragged ? 1 : a.batch, queries,
                                  execution.multiprocessor_count(), vector_cache, Ragged});
    const auto dispatch = [&]<KvCacheStorage Storage>() {
        dispatch_head_geometry(heads, [&]<class Geometry> {
            if (selected.vector_cache)
                launch<Storage, true, Geometry, Ragged>(a, plan, selected, queries, execution);
            else
                launch<Storage, false, Geometry, Ragged>(a, plan, selected, queries, execution);
        });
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
    default:
        break; // Validated by the public wrapper.
    }
}

template void launch_sparse_gqa_instance(SparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);
template void launch_sparse_gqa_instance(RaggedSparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);

} // namespace ninfer::ops::detail::qsa
