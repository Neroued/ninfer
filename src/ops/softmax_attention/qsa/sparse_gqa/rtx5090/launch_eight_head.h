#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {

template <class Arguments>
void launch_sparse_gqa_eight_head(Arguments arguments, KvCacheStorage storage, SparseGqaPlan plan,
                                  SparseGqaLaunchPlan launch, int queries,
                                  CudaExecutionView execution);

} // namespace ninfer::ops::detail::qsa
