#include "ops/softmax_attention/qsa/sparse_gqa/dgx_spark/plan.h"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/split_d.cuh"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage, bool Vector, bool Ragged>
void launch_split_d(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries,
                    CudaExecutionView execution) {
    constexpr auto tile = sparse_gqa_fallback_tile(Storage);
    constexpr auto load =
        kSparseQuantized<Storage> ? SparseGqaLoad::Aliased : SparseGqaLoad::Direct;
    constexpr auto kernel = sparse_gqa_split_d_kernel<Storage, tile.rows, tile.warps, load,
                                                      tile.min_blocks, Ragged, false, Vector>;
    constexpr int bytes =
        sizeof(SparseGqaSplitDStorage<Storage, tile.rows, tile.warps, load, false>);
    const int shared = common::prepare_shared<bytes, kernel, true>();
    kernel<<<dim3(queries * a.kv_heads, a.splits), tile.warps * 32, shared, execution.stream()>>>(
        a, false);
}

#define INSTANCE(Storage, Vector, Ragged)                                                          \
    template void launch_split_d<KvCacheStorage::Storage, Vector, Ragged>(                         \
        SparseGqaKernelArguments<EightHeadGeometry, Ragged>, int, CudaExecutionView)
#define STORAGE(Storage)                                                                           \
    INSTANCE(Storage, true, true);                                                                 \
    INSTANCE(Storage, true, false);                                                                \
    INSTANCE(Storage, false, true);                                                                \
    INSTANCE(Storage, false, false)
STORAGE(BFloat16);
STORAGE(Fp8E4m3fnGroup128Ue8m0);
#undef STORAGE
#undef INSTANCE

} // namespace ninfer::ops::detail::qsa
