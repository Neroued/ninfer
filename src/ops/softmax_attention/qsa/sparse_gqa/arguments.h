#pragma once

#include "core/platform.h"
#include "ops/softmax_attention/qsa/geometry.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::qsa {

using EightHeadGeometry = HeadGeometry<16, 2>;

enum class SparseGqaWarpSplit { Sequence, Output };

enum class SparseGqaLoad { Direct, Staged, InPlace, Aliased, Reused };

struct SparseGqaPage {
    const std::uint8_t* data;
    std::int64_t row, head; // Byte strides within one record.
};

struct SparseGqaWork {
    int count, complete, size, tiles, splits;
};

// One descriptor covers eight adjacent queries. Each byte of membership selects
// the queries that consume the corresponding token of the four-token block.
struct SparseGqaUnionTile {
    static constexpr int queries = 8, capacity = 1280;
    static constexpr int dense = -2, fallback = -1, sub4 = -3;
    int count;
    unsigned live;
#if NINFER_TARGET_SPARK
    int sub_count[2];
#endif

    struct Block {
        int id;
        unsigned membership;
    };

#if NINFER_TARGET_SPARK
    Block blocks[2 * capacity];
#else
    Block blocks[capacity];
#endif
};

// Short rectangular calls tile within each request so odd verify widths can reuse KV.
__host__ __device__ constexpr int sparse_gqa_union_groups(int tokens) {
    return 1 + (tokens - 1) / SparseGqaUnionTile::queries;
}

__host__ __device__ constexpr bool sparse_gqa_union_rows(int tokens) {
    return tokens <= 2 * SparseGqaUnionTile::queries && tokens % SparseGqaUnionTile::queries != 0;
}

struct SparseGqaArguments {
    const __nv_bfloat16 *query, *gate;
    __nv_bfloat16* out;
    SparseGqaPage key, value, key_scale, value_scale;
    const int *positions, *valid, *table_rows;
    const std::int64_t* tables;
    const int *ids, *counts;
    std::int64_t table_stride;
    float *numerator, *maximum, *sum;
    int tokens, batch, splits, key_rows;
    std::int64_t begin;
    int min_split_tiles             = 1;
    bool direct_single              = false;
    SparseGqaUnionTile* union_tiles = nullptr;

    __device__ int table_row(std::int64_t q) const { return table_rows[q / tokens]; }

    __device__ bool same_segment(std::int64_t first, std::int64_t last) const {
        return first / tokens == (last - 1) / tokens;
    }

    __device__ std::int64_t packet_end(std::int64_t first, int count) const {
        const int b    = first / tokens;
        const auto end = std::int64_t(b) * tokens + valid[b];
        return first + count < end ? first + count : end;
    }

    __device__ SparseGqaWork work(std::int64_t query_id) const {
        const int b = int(query_id / tokens), t = int(query_id % tokens);
        if (t >= valid[b]) return {};
        return selected_work(query_id);
    }

    __device__ SparseGqaWork selected_work(std::int64_t query_id) const {
        const int p = positions[query_id], c = counts[query_id];
        const int n     = c * 4 + (p + 1) % 4;
        const int tiles = (n + key_rows - 1) / key_rows;
        int partitions  = tiles < splits ? tiles : splits;
        if (min_split_tiles > 1 && partitions > 1) {
            const int capacity = tiles / min_split_tiles;
            const int limit    = capacity > 0 ? capacity : 1;
            partitions         = limit < partitions ? limit : partitions;
        }
        return {c, (p + 1) / 4, n, tiles, partitions};
    }
};

struct RaggedSparseGqaArguments : SparseGqaArguments {
    const int* token_to_seq;
    int window_queries;
    bool adjacent_splits = false;

    __device__ int table_row(std::int64_t q) const { return table_rows[token_to_seq[q]]; }

    __device__ bool same_segment(std::int64_t first, std::int64_t last) const {
        return token_to_seq[first] == token_to_seq[last - 1];
    }

    __device__ std::int64_t packet_end(std::int64_t first, int count) const {
        const auto end = begin + window_queries;
        return first + count < end ? first + count : end;
    }

    __device__ SparseGqaWork work(std::int64_t query_id) const { return selected_work(query_id); }
};

template <bool Ragged>
using SparseGqaInput = std::conditional_t<Ragged, RaggedSparseGqaArguments, SparseGqaArguments>;

// Head geometry stays constant through the contraction and output address calculations.
template <class Geometry, bool Ragged = false>
struct SparseGqaKernelArguments : SparseGqaInput<Ragged> {
    static constexpr int kv_heads    = Geometry::kv_heads;
    static constexpr int query_heads = Geometry::query_heads;
    static constexpr int ratio       = Geometry::ratio;

    __host__ __device__ bool union_rows() const {
        return !Ragged && sparse_gqa_union_rows(this->tokens);
    }

    __device__ int union_start(int group) const {
        constexpr int width = SparseGqaUnionTile::queries;
        if (!union_rows()) return group * width;
        const int groups = sparse_gqa_union_groups(this->tokens);
        return group / groups * this->tokens + (group % groups) * width;
    }

    __device__ int union_group(int offset) const {
        constexpr int width = SparseGqaUnionTile::queries;
        if (!union_rows()) return offset / width;
        return offset / this->tokens * sparse_gqa_union_groups(this->tokens) +
               offset % this->tokens / width;
    }

    __device__ bool union_is_fallback(int offset) const {
        const int group  = union_group(offset);
        const auto& tile = this->union_tiles[group];
        if (tile.count == SparseGqaUnionTile::fallback) return true;
#if NINFER_TARGET_SPARK
        if (tile.count == SparseGqaUnionTile::sub4) {
            const int local = offset - union_start(group);
            return tile.sub_count[local >> 2] == SparseGqaUnionTile::fallback;
        }
#endif
        return false;
    }

    __device__ static unsigned group_query(unsigned x) { return x / Geometry::kv_heads; }

    __device__ static unsigned group_head(unsigned x) { return x % Geometry::kv_heads; }

    __device__ static unsigned head_query(unsigned x) { return x / Geometry::query_heads; }

    __device__ static unsigned head_index(unsigned x) { return x % Geometry::query_heads; }

    __device__ std::int64_t partial_row(std::int64_t q, int split, int h) const {
        if constexpr (Ragged)
            return (std::int64_t(split) * this->window_queries + q - this->begin) *
                       Geometry::query_heads +
                   h;
        return ((std::int64_t(split) * this->batch * this->tokens + q) * Geometry::query_heads + h);
    }
};

// Split-minor blocks keep the partitions of one query near each other in a resident wave.
template <bool Ragged, class Geometry>
__device__ __forceinline__ unsigned
sparse_gqa_group_block(const SparseGqaKernelArguments<Geometry, Ragged>& a, unsigned x) {
    if constexpr (Ragged)
        if (a.adjacent_splits) return x / a.splits;
    return x;
}

template <bool Ragged, class Geometry>
__device__ __forceinline__ int sparse_gqa_split(const SparseGqaKernelArguments<Geometry, Ragged>& a,
                                                unsigned x, unsigned y) {
    if constexpr (Ragged)
        if (a.adjacent_splits) return x % a.splits;
    return y;
}

template <int Queries, class Arguments>
__device__ __forceinline__ bool sparse_gqa_all_selected(const Arguments& a, std::int64_t first,
                                                        int count = Queries) {
    const auto total = std::int64_t(a.tokens) * a.batch;
    const auto last  = first + count < total ? first + count : total;
    if (!a.same_segment(first, last)) return false;
    for (auto q = first; q < last; ++q) {
        const auto work = a.work(q);
        if (work.count != work.complete) return false;
    }
    return true;
}

} // namespace ninfer::ops::detail::qsa
