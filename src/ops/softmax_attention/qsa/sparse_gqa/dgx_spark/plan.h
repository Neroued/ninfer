#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {

enum class SparseGqaKernel { Sequence, Columns16, Columns32, Columns32Wide };

struct SparseGqaLaunchPlan {
    SparseGqaLoad load;
    bool vector_cache;
    int splits;
    SparseGqaKernel kernel = SparseGqaKernel::Sequence;
};

SparseGqaLaunchPlan select_sparse_gqa_launch(KvCacheStorage storage, HeadCounts heads,
                                             ContextBucket bucket, SparseGqaPlan plan,
                                             SparseGqaLaunchShape shape);

} // namespace ninfer::ops::detail::qsa
