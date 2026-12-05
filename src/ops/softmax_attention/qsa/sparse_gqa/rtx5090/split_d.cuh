#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa/split_d.cuh"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage, bool Ragged>
void launch_split_d(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, SparseGqaLaunchPlan plan,
                    int queries, CudaExecutionView execution);

} // namespace ninfer::ops::detail::qsa
