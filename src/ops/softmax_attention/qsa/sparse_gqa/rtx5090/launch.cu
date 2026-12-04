#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/plan.h"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/prefill.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/compact.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/compact_schedule.h"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/split_d.cuh"

namespace ninfer::ops::detail::qsa {
namespace {
template <KvCacheStorage Storage, class Geometry, bool Ragged>
void launch_merge(SparseGqaKernelArguments<Geometry, Ragged> a, SparseGqaMerge merge, int queries,
                  cudaStream_t stream) {
    switch (merge) {
    case SparseGqaMerge::None:
    case SparseGqaMerge::DimensionPdl: // Submitted with the Split-D producer.
        return;
    case SparseGqaMerge::Empty:
        // No partials were allocated. The merge tests the null pointer before any access.
        sparse_gqa_merge_kernel<Storage><<<1, 1, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Block:
        sparse_gqa_merge_kernel<Storage><<<queries * a.query_heads, 128, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Warp4:
        sparse_gqa_merge_warp_kernel<Storage, 4>
            <<<queries*((a.query_heads + 3) / 4), 128, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Warp8:
        sparse_gqa_merge_warp_kernel<Storage, 8>
            <<<queries*((a.query_heads + 7) / 8), 256, 0, stream>>>(a);
        return;
    }
}

template <KvCacheStorage Storage, bool VectorCache, class Geometry, bool Ragged>
void launch(const SparseGqaInput<Ragged>& arguments, SparseGqaPlan plan,
            SparseGqaLaunchPlan launch_plan, int queries, CudaExecutionView execution) {
    SparseGqaKernelArguments<Geometry, Ragged> a{arguments};
    constexpr int KvHeads = Geometry::kv_heads;
    a.splits              = launch_plan.splits;
    if constexpr (Ragged) a.adjacent_splits = launch_plan.adjacent_splits;
    const auto grid = [&](int groups) {
        if constexpr (Ragged) {
            if (a.adjacent_splits) return dim3(groups * a.kv_heads * a.splits);
        }
        return dim3(groups * a.kv_heads, a.splits);
    };
    constexpr bool Async = kSparseQuantized<Storage> && VectorCache;
    const auto compact = [&]<int N, int Warps, SparseGqaLoad Load, bool Prefix, bool Delay = false,
                             bool WarpAddresses = false>() {
        constexpr int resident = compact_launch_min_blocks(Storage, Geometry::counts, N, Prefix,
                                                           Load == SparseGqaLoad::Reused, Delay);
        constexpr auto kernel =
            sparse_gqa_compact_kernel<Storage, N, Warps, VectorCache, Load, Prefix, Delay, Geometry,
                                      resident, WarpAddresses, Ragged>;
        constexpr int bytes =
            sizeof(SparseGqaStorage<Storage, N, Warps, Load, SparseGqaWarpSplit::Sequence, 8>);
        const int shared     = common::prepare_shared<bytes, kernel, true>();
        constexpr int packet = SparseGqaCompactHeads<Geometry>::template queries<Warps>;
        const int groups     = Prefix ? (queries + packet - 1) / packet : queries;
        kernel<<<grid(groups), Warps * 32, shared, execution.stream()>>>(a, queries);
    };
    constexpr bool native  = Storage == KvCacheStorage::BFloat16;
    constexpr bool int8    = Storage == KvCacheStorage::Int8Group64;
    constexpr bool fp8     = Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
    constexpr bool fp8_key = fp8 || Storage == KvCacheStorage::Fp8KeyNvfp4Value;
    constexpr bool fp4     = Storage == KvCacheStorage::Nvfp4Group16;
    const auto submit      = [&]<int N, int Warps, bool Prefix, bool Delay = false>() {
        if constexpr (KvHeads == 4 && fp8 && VectorCache && N == 16 && !Prefix) {
            if (launch_plan.kernel == SparseGqaKernel::CompactWarpAddresses) {
                compact
                    .template operator()<N, Warps, SparseGqaLoad::Aliased, Prefix, Delay, true>();
                return;
            }
        }
        if constexpr (native) {
            if constexpr (KvHeads == 4 && Prefix) {
                if (launch_plan.load == SparseGqaLoad::Direct) {
                    compact.template operator()<N, Warps, SparseGqaLoad::Direct, Prefix, Delay>();
                    return;
                }
            }
            constexpr auto load =
                Geometry::ratio == 8 && N == 16 ? SparseGqaLoad::Direct : SparseGqaLoad::Reused;
            compact.template operator()<N, Warps, load, Prefix, Delay>();
        } else {
            if constexpr (!Prefix &&
                          ((KvHeads == 4 && N == 16) ||
                           (Geometry::ratio == 12 && KvHeads == 2 && N == 32 && !Delay))) {
                if (launch_plan.load == SparseGqaLoad::Reused) {
                    compact.template operator()<N, Warps, SparseGqaLoad::Reused, Prefix, Delay>();
                    return;
                }
            }
            compact.template operator()<N, Warps, SparseGqaLoad::Aliased, Prefix, Delay>();
        }
    };
    if constexpr (Geometry::ratio == 8) {
        switch (launch_plan.kernel) {
        case SparseGqaKernel::BlockUnion:
            launch_block_union<Storage, VectorCache>(a, queries, execution);
            break;
        case SparseGqaKernel::Compact:
            if (plan.instance == SparseGqaInstance::FullPrefix) {
                if (plan.key_rows == 32)
                    submit.template operator()<32, 2, true>();
                else
                    submit.template operator()<64, 4, true>();
                break;
            }
            if constexpr (!VectorCache || int8) {
                if constexpr (native || int8 || fp8) {
                    if (plan.key_rows == 16) {
                        submit.template operator()<16, 1, false>();
                        break;
                    }
                }
                submit.template operator()<64, 4, false>();
                break;
            }
            throw std::logic_error("qsa_sparse_gqa: invalid 16/2 compact kernel plan");
        case SparseGqaKernel::CompactLateSoftmax:
            if constexpr ((!VectorCache && !fp8_key) || int8) {
                submit.template operator()<32, 2, false, true>();
                break;
            }
            throw std::logic_error("qsa_sparse_gqa: invalid 16/2 late softmax kernel plan");
        case SparseGqaKernel::SplitD16:
        case SparseGqaKernel::SplitD32:
        case SparseGqaKernel::SplitD32Sequence:
        case SparseGqaKernel::SplitD64:
        case SparseGqaKernel::SplitD64Wide:
            if constexpr (VectorCache) {
                launch_split_d<Storage>(a, launch_plan, queries, execution);
                break;
            }
            [[fallthrough]];
        default:
            throw std::logic_error("qsa_sparse_gqa: invalid 16/2 kernel plan");
        }
    } else if constexpr (KvHeads == 4) {
        if (plan.instance == SparseGqaInstance::FullPrefix) {
            submit.template operator()<64, 4, true>();
        } else if constexpr (Storage == KvCacheStorage::BFloat16) {
            if (plan.key_rows == 32)
                submit.template operator()<32, 2, false>();
            else
                submit.template operator()<64, 4, false>();
        } else if (plan.key_rows == 64) {
            submit.template operator()<64, 4, false>();
        } else {
            submit.template operator()<16, 1, false>();
        }
    } else if constexpr (KvHeads == 2) {
        if (plan.instance == SparseGqaInstance::FullPrefix) {
            if constexpr (native) {
                if (plan.key_rows == 32) {
                    submit.template operator()<32, 4, true>();
                } else {
                    submit.template operator()<64, 8, true>();
                }
            } else {
                submit.template operator()<64, 8, true>();
            }
        } else {
            if constexpr (!native && !fp4) {
                if (plan.key_rows == 16) {
                    submit.template operator()<16, 2, false>();
                    launch_merge<Storage>(a, launch_plan.merge, queries, execution.stream());
                    return;
                }
            }
            if (launch_plan.kernel == SparseGqaKernel::CompactLateSoftmax)
                submit.template operator()<32, 2, false, true>();
            else
                submit.template operator()<32, 2, false>();
        }
    } else if (plan.instance == SparseGqaInstance::FullPrefix) {
        constexpr auto load = Async ? SparseGqaLoad::InPlace : SparseGqaLoad::Direct;
        constexpr auto kernel =
            sparse_gqa_all_select_kernel<Storage, 64, 4, VectorCache, load, Geometry, Ragged>;
        constexpr int bytes =
            (sizeof(SparseGqaStorage<Storage, 64, 4, load>) + 15) / 16 * 16 + 4 * 16 * 256 * 2;
        const int shared = common::prepare_shared<bytes, kernel, true>();
        kernel<<<(queries + 3) / 4 * a.kv_heads, 128, shared, execution.stream()>>>(a);
    } else if constexpr (Async) {
        if (launch_plan.load == SparseGqaLoad::InPlace)
            sparse_gqa_mma_kernel<Storage, 32, 2, VectorCache, SparseGqaLoad::InPlace>
                <<<grid(queries), 64,
                   sizeof(SparseGqaStorage<Storage, 32, 2, SparseGqaLoad::InPlace>),
                   execution.stream()>>>(a);
        else
            sparse_gqa_mma_kernel<Storage, 32, 2, VectorCache, SparseGqaLoad::Staged>
                <<<grid(queries), 64,
                   sizeof(SparseGqaStorage<Storage, 32, 2, SparseGqaLoad::Staged>),
                   execution.stream()>>>(a);
    } else {
        sparse_gqa_mma_kernel<Storage, 32, 2, VectorCache>
            <<<grid(queries), 64, sizeof(SparseGqaStorage<Storage, 32, 2>), execution.stream()>>>(
                a);
    }
    launch_merge<Storage>(a, launch_plan.merge, queries, execution.stream());
}

} // namespace

template <class Arguments>
void launch_sparse_gqa_instance(Arguments a, KvCacheStorage storage, HeadCounts heads,
                                ContextBucket bucket, SparseGqaPlan plan, int queries,
                                bool vector_cache, CudaExecutionView execution) {
    constexpr bool Ragged = std::is_same_v<Arguments, RaggedSparseGqaArguments>;
    const auto launch_plan =
        select_sparse_gqa_launch(storage, heads, bucket, plan,
                                 {a.tokens, Ragged ? 1 : a.batch, queries,
                                  execution.multiprocessor_count(), vector_cache, Ragged});
    const auto dispatch = [&]<KvCacheStorage Storage>() {
        dispatch_head_geometry(heads, [&]<class Geometry> {
            if (launch_plan.vector_cache)
                launch<Storage, true, Geometry, Ragged>(a, plan, launch_plan, queries, execution);
            else
                launch<Storage, false, Geometry, Ragged>(a, plan, launch_plan, queries, execution);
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
        throw std::invalid_argument("qsa_sparse_gqa: unsupported KV storage");
    }
}

template void launch_sparse_gqa_instance(SparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);
template void launch_sparse_gqa_instance(RaggedSparseGqaArguments, KvCacheStorage, HeadCounts,
                                         ContextBucket, SparseGqaPlan, int, bool,
                                         CudaExecutionView);

} // namespace ninfer::ops::detail::qsa
