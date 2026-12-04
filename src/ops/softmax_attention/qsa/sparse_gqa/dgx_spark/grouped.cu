#include "ops/softmax_attention/qsa/sparse_gqa/dgx_spark/grouped.cuh"
#include "ops/common/host/launch.h"

namespace ninfer::ops::detail::qsa {
namespace {

template <class Geometry, bool Ragged>
void launch(const SparseGqaInput<Ragged>& arguments, int splits, int queries,
            CudaExecutionView execution) {
    constexpr auto Storage = KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
    constexpr auto Load    = SparseGqaLoad::Staged;
    using Instance         = SparseGqaGroupedInstance<Storage, Geometry>;
    constexpr auto kernel =
        sparse_gqa_grouped_kernel<Storage, Instance::kKeyRows, Instance::kParts, Instance::kQueries,
                                  true, Load, Geometry, Ragged>;
    constexpr int bytes   = Instance::template shared_bytes<true, Load>;
    const int shared      = common::prepare_shared<bytes, kernel, true>();
    SparseGqaKernelArguments<Geometry, Ragged> a{arguments};
    a.splits   = splits;
    a.key_rows = Instance::kKeyRows;
    kernel<<<common::div_up(queries, Instance::kQueries) * Geometry::kv_heads, Instance::kWarps * 32, shared,
             execution.stream()>>>(a);
}

} // namespace

template <class Arguments>
void launch_sparse_gqa_fp8_grouped(const Arguments& arguments, HeadCounts heads, int splits,
                                   int queries, CudaExecutionView execution) {
    constexpr bool Ragged = std::is_same_v<Arguments, RaggedSparseGqaArguments>;
    dispatch_head_geometry(heads, [&]<class Geometry> {
        launch<Geometry, Ragged>(arguments, splits, queries, execution);
    });
}

template void launch_sparse_gqa_fp8_grouped(const SparseGqaArguments&, HeadCounts, int, int,
                                            CudaExecutionView);
template void launch_sparse_gqa_fp8_grouped(const RaggedSparseGqaArguments&, HeadCounts, int, int,
                                            CudaExecutionView);

} // namespace ninfer::ops::detail::qsa
