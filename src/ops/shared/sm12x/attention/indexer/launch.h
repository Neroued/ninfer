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
    const void* index_query      = nullptr; // BF16 [D, H_I, Q_total]
    const void* head_weights     = nullptr; // optional BF16/FP32 [H_I, Q_total]
    const std::int32_t* positions    = nullptr; // I32 [Q_total]
    const std::int32_t* valid_cols   = nullptr; // optional I32 [B] (batched)
    const std::int32_t* table_rows   = nullptr; // I32 [num_seqs]
    const std::int32_t* cu_seqlens   = nullptr; // optional I32 [num_seqs + 1] (ragged)
    std::int32_t* out_block_ids      = nullptr; // I32 [top_k, Q_total]
    std::int32_t* out_block_counts   = nullptr; // I32 [Q_total]
    float* ws_scores                 = nullptr; // FP32 [q_win, slab_cols]
    std::uint64_t* ws_cands          = nullptr; // U64 [q_win, slab_parts, top_k]
    IndexerTrackDeviceDesc track{};
    SparseBlockIndexerGeometry geom{};
    std::int32_t tokens       = 0; // T (batched) or N (ragged)
    std::int32_t batch        = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs     = 0; // B (batched) or S (ragged)
    std::int32_t q_offset     = 0; // window start query index (0..Q_total)
    std::int32_t q_win        = 0; // queries in this window
    std::int32_t slab_cols    = 4096; // multiple of 4096, <= 65536
    std::int32_t slab_parts   = 1;    // slab_cols / 4096, in [1, 16]
    std::int32_t col_offset   = 0;    // streaming K-slab global block start (0, slab_cols, ...)
    bool is_ragged            = false;
    bool weights_fp32         = false;
};

void launch_sparse_block_indexer_slab(const IndexerLaunchArgs& args,
                                      const common::ChipHardwareProfile& hw, cudaStream_t stream);
void launch_sparse_block_indexer_finish(const IndexerLaunchArgs& args,
                                        const common::ChipHardwareProfile& hw, cudaStream_t stream);

} // namespace ninfer::ops::sm12x_attn
