#pragma once

#include "common/attention/indexer_operands.h"
#include "common/target_hardware.h"
#include "ninfer/ops/attention/indexer.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {

struct IndexerTrackDeviceDesc {
    const std::uint8_t* arena_base = nullptr;
    const void* page_table         = nullptr;
    std::size_t key_data_off       = 0;
    std::size_t key_scale_off      = 0;
    std::uint32_t blocks_per_page  = 16;
    std::uint32_t max_pages        = 0;
    std::uint32_t cp_rank          = 0;
    std::uint32_t cp_size          = 1;
    bool host_direct               = false;
    bool is_fp8                    = false;
};

struct IndexerLaunchArgs {
    const void* index_query        = nullptr; // BF16 [D, H_I, Q_total]
    const void* head_weights       = nullptr; // optional BF16/FP32 [H_I, Q_total]
    const std::int32_t* positions  = nullptr; // I32 [Q_total]
    const std::int32_t* valid_cols = nullptr; // optional I32 [B] (batched)
    const std::int32_t* table_rows = nullptr; // I32 [num_seqs]
    const std::int32_t* cu_seqlens = nullptr; // optional I32 [num_seqs + 1] (ragged)
    std::int32_t* out_block_ids    = nullptr; // optional I32 [top_k, Q_total]
    std::int32_t* out_block_counts = nullptr; // optional I32 [Q_total]
    std::int32_t* selection_end    = nullptr;
    std::uint64_t* out_block_keys  = nullptr; // optional U64 [top_k, Q_total]; required when cp_size > 1
    std::uint8_t* prepared_query   = nullptr;
    float* coefficients            = nullptr;
    common::IndexerPlan* plan      = nullptr;
    common::IndexerTile* tiles     = nullptr;
    int* query_tile                = nullptr;
    std::uint64_t* ws_cands        = nullptr;
    std::size_t candidate_bytes    = 0;
    IndexerTrackDeviceDesc track{};
    SparseBlockIndexerGeometry geom{};
    std::int32_t tokens   = 0; // T (batched) or N (ragged)
    std::int32_t batch    = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs = 0; // B (batched) or S (ragged)
    int queries           = 0;
    int pool              = 0;
    int sm_count          = 0;
    bool is_ragged        = false;
    bool weights_fp32     = false;
    bool use_tree         = false;
};

void launch_sparse_block_indexer(IndexerLaunchArgs args, const common::ChipHardwareProfile& hw,
                                 int device, cudaStream_t stream);

struct TopkMergeLaunchArgs {
    const std::uint64_t* gathered_keys = nullptr; // U64 [top_k, Q, cp_size] or [top_k, T, B, cp_size]
    std::int32_t* out_block_ids        = nullptr; // I32 [top_k, Q]
    std::int32_t* out_block_counts     = nullptr; // I32 [Q]
    std::int32_t top_k                 = 0;
    std::int32_t queries               = 0;
    std::uint32_t blocks_per_page      = 16;
    std::uint32_t cp_rank              = 0;
    std::uint32_t cp_size              = 1;
};

void launch_sparse_block_topk_merge(TopkMergeLaunchArgs args, cudaStream_t stream);

} // namespace ninfer::ops::sm12x_attn
