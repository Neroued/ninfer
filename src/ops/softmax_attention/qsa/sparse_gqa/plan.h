#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/arguments.h"
#include "ninfer/ops/qsa.h"

namespace ninfer::ops::detail::qsa {

inline constexpr int kSparseGqaUnionWindow        = 4096;
inline constexpr std::uint32_t kMaxSelectedTokens = 512 * 4 + 3;

// Slabs bound grid.x. Scratch and output indexing stay global.
inline constexpr int kSparseGqaSlab              = 1 << 24;
inline constexpr int kSparseGqaPackedSkewQueries = 32;

std::int64_t sparse_gqa_direct_queries(HeadCounts heads, int sms);
enum class SparseGqaInstance { Mma, FullPrefix, Grouped, BlockUnion };

struct SparseGqaPlan {
    int key_rows, splits;
    SparseGqaInstance instance;
    bool partial;
    int natural_splits      = 0; // Optional partition count for naturally aligned cache loads.
    int min_split_tiles     = 1;
    bool direct_single      = false;
    bool delay_softmax      = false;
    bool merge_node         = false;
    bool reuse_buffer       = false;
    bool prefix_graph_slots = false;
};

inline int sparse_gqa_slab(SparseGqaPlan plan) {
    return plan.instance == SparseGqaInstance::BlockUnion ? kSparseGqaUnionWindow : kSparseGqaSlab;
}

SparseGqaPlan select_sparse_gqa_plan(KvCacheStorage storage, int tokens, int batch,
                                     HeadCounts heads, ContextBucket bucket, int sms);

// Packed windows are selected per contiguous run of short segments.
struct SparseGqaPackedWindows {
    static constexpr int kLongSegment = 128;
    int short_width;
    int long_width = short_width;

    int union_min_tokens            = 0;
    static constexpr int kUnionMean = 16;

    [[nodiscard]] bool use_union(int tokens, int segments) const {
        return union_min_tokens && tokens >= union_min_tokens &&
               tokens >= std::int64_t(segments) * kUnionMean;
    }

    [[nodiscard]] int limit(int tokens, int segments) const {
        return tokens >= std::int64_t(segments) * kLongSegment ? long_width : short_width;
    }
};

int sparse_gqa_long_direct_tokens(ContextBucket bucket);
SparseGqaPackedWindows sparse_gqa_packed_windows(KvCacheStorage storage, HeadCounts heads,
                                                 ContextBucket bucket, bool peeled_run = false);
SparseGqaPlan select_sparse_gqa_packed_window_plan(KvCacheStorage storage, int width,
                                                   int total_tokens, int segments, HeadCounts heads,
                                                   ContextBucket bucket, int sms);

struct SparseGqaLaunchShape {
    int tokens, batch, queries, sms;
    bool vector_cache;
    bool ragged = false;
};

std::uint64_t sparse_gqa_launch_signature(KvCacheStorage storage, HeadCounts heads,
                                          ContextBucket bucket, SparseGqaPlan plan,
                                          SparseGqaLaunchShape shape);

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
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {64, 8, 2};
    case KvCacheStorage::Fp8E4m3fnGroup128Ue8m0:
        return NINFER_TARGET_SPARK ? SparseGqaFallbackTile{32, 4, 3}
                                   : SparseGqaFallbackTile{64, 8, 2};
    }
    throw std::logic_error("qsa_sparse_gqa: unsupported fallback storage");
}

template <KvCacheStorage Storage, bool Vector, bool Ragged>
void launch_block_union(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries,
                        CudaExecutionView execution);

struct SparseGqaWorkspace {
    Tensor numerator, maximum, sum, union_tiles;
};

template <class Arguments>
void launch_sparse_gqa_instance(Arguments arguments, KvCacheStorage storage, HeadCounts heads,
                                ContextBucket bucket, SparseGqaPlan plan, int queries,
                                bool vector_cache, CudaExecutionView execution);

void launch_sparse_gqa(const Tensor& query, const Tensor& gate,
                       const ConstPagedKVBatchLayerView& cache, const QsaBatchView& batch,
                       const QsaBlockSelection& selected, ContextBucket bucket, SparseGqaPlan plan,
                       const SparseGqaWorkspace& scratch, Tensor& out, CudaExecutionView execution,
                       const Tensor* token_to_seq = nullptr, std::int64_t window_begin = 0,
                       int window_queries = 0);

} // namespace ninfer::ops::detail::qsa
