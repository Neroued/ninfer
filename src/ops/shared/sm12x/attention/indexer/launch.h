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
    bool host_direct               = false;
    bool is_fp8                    = false;
};

struct IndexerLaunchArgs {
    const void* index_query      = nullptr; // BF16 [D, H_I, Q]
    const void* head_weights     = nullptr; // optional BF16/FP32 [H_I, Q]
    const std::int32_t* positions    = nullptr; // I32 [Q]
    const std::int32_t* valid_cols   = nullptr; // optional I32 [B] (batched)
    const std::int32_t* table_rows   = nullptr; // I32 [num_seqs]
    const std::int32_t* cu_seqlens   = nullptr; // optional I32 [num_seqs + 1] (ragged)
    std::int32_t* out_block_ids      = nullptr; // I32 [top_k, Q]
    std::int32_t* out_block_counts   = nullptr; // I32 [Q]
    std::uint64_t* ws_cands          = nullptr; // U64 [split_slots, top_k]
    std::int32_t* ws_counts          = nullptr; // I32 [split_slots]
    IndexerTrackDeviceDesc track{};
    SparseBlockIndexerGeometry geom{};
    std::int32_t tokens       = 0; // T (batched) or N (ragged)
    std::int32_t batch        = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs     = 0; // B (batched) or S (ragged)
    std::int32_t max_splits_q = 1; // static per-query split slots reserved in ws
    bool is_ragged            = false;
    bool weights_fp32         = false;
};

void launch_sparse_block_indexer(const IndexerLaunchArgs& args,
                                 const common::ChipHardwareProfile& hw, cudaStream_t stream);

} // namespace ninfer::ops::sm12x_attn
