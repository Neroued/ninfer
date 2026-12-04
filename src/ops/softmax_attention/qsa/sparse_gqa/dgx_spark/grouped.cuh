#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/grouped.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage, class Geometry>
struct SparseGqaGroupedInstance {
    static constexpr int kQueries = 8;
    static constexpr int kKeyRows = 32;
    static constexpr int kParts   = kSparseQuantized<Storage> ? 2 : 1;
    static constexpr int kWarps   = kQueries * Geometry::ratio / 16 * kParts;

    template <bool Vector, SparseGqaLoad Load>
    static constexpr int shared_bytes = std::max(
        (sizeof(SparseGqaGroupedTile<Storage, kKeyRows, kWarps, Vector, Load>) + 15) / 16 * 16 +
            kQueries * Geometry::ratio * 256 * sizeof(std::uint16_t),
        std::size_t(kQueries * Geometry::ratio * 256 * sizeof(float)));
};

template <class Arguments>
void launch_sparse_gqa_fp8_grouped(const Arguments& arguments, HeadCounts heads, int splits,
                                   int queries, CudaExecutionView execution);

} // namespace ninfer::ops::detail::qsa
