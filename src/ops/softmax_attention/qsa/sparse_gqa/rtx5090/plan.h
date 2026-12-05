#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {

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
