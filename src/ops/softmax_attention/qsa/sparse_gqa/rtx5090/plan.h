#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {

struct SparseGqaFallbackTile {
    int rows, warps, min_blocks;
};

constexpr SparseGqaFallbackTile sparse_gqa_fallback_tile(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return {16, 2, 2};
    case KvCacheStorage::Nvfp4Group16:
        return {32, 4, 4};
    case KvCacheStorage::Int8Group64:
    case KvCacheStorage::Fp8E4m3fnGroup128Ue8m0:
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {64, 8, 2};
    }
    throw std::logic_error("qsa_sparse_gqa: unsupported fallback storage");
}

enum class SparseGqaKernel {
    BlockUnion,
    Compact,
    CompactLateSoftmax,
    CompactWarpAddresses,
    SplitD16,
    SplitD32,
    SplitD32Sequence,
    SplitD64,
    SplitD64Wide,
};

enum class SparseGqaMerge { None, Empty, Block, Warp4, Warp8, DimensionPdl };

struct SparseGqaLaunchPlan {
    SparseGqaLoad load;
    bool vector_cache;
    int splits;
    SparseGqaKernel kernel = SparseGqaKernel::Compact;
    SparseGqaMerge merge   = SparseGqaMerge::None;
    bool adjacent_splits   = false;
};

SparseGqaLaunchPlan select_sparse_gqa_launch(KvCacheStorage storage, HeadCounts heads,
                                             ContextBucket bucket, SparseGqaPlan plan,
                                             SparseGqaLaunchShape shape);

} // namespace ninfer::ops::detail::qsa
