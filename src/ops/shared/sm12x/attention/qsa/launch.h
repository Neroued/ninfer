#pragma once

#include "common/attention/qsa_operands.h"
#include "common/target_hardware.h"
#include "ninfer/ops/attention/qsa.h"
#include "shared/sm12x/attention/core/page_accessor.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {

struct QsaTailStateDeviceDesc {
    std::uint8_t* arena_base       = nullptr;
    const std::int64_t* src_offsets = nullptr;
    const std::int64_t* dst_offsets = nullptr;
    std::size_t raw_keys_off       = 0;
    std::size_t first_rope_off     = 0;
};

struct QsaIndexTrackWriteDesc {
    std::uint8_t* arena_base = nullptr;
    const void* page_table   = nullptr;
    std::size_t key_data_off = 0;
    std::uint32_t max_pages  = 0;
    bool host_direct         = false;
};

struct QsaPrepareLaunchArgs {
    const void* proj_query       = nullptr; // optional BF16 [256, Hq, Q]
    const void* proj_key         = nullptr; // BF16 [256, Hkv, Q]
    const void* proj_value       = nullptr; // BF16 [256, Hkv, Q]
    const void* proj_index_query = nullptr; // optional BF16 [128, 4, Q]
    const void* proj_index_key   = nullptr; // BF16 [128, Q]
    const void* query_norm       = nullptr; // optional BF16 [256]
    const void* key_norm         = nullptr; // BF16 [256]
    const void* index_query_norm = nullptr; // optional BF16 [128]
    const void* index_key_norm   = nullptr; // BF16 [128]
    void* out_query              = nullptr; // optional BF16 [256, Hq, Q] (may alias proj_query)
    void* out_index_query        = nullptr; // optional BF16 [128, 4, Q] (may alias proj_index_query)
    const std::int32_t* positions      = nullptr; // I32 [Q]
    const std::int32_t* valid_cols     = nullptr; // optional I32 [B]
    const std::int32_t* table_rows     = nullptr; // I32 [num_seqs]
    const std::int32_t* cu_seqlens     = nullptr; // optional I32 [num_seqs + 1]
    const std::int32_t* rope_positions = nullptr; // I32 [T, A, B] or [N, A]
    void* rec_raw_keys                 = nullptr; // optional BF16 [128, R, B] or [128, N]
    std::int32_t* rec_rope_positions   = nullptr; // optional I32 [3, R, B] or [3, N]
    const std::int32_t* rec_offsets    = nullptr; // optional I32 [B] (batched only)
    QsaTailStateDeviceDesc before{};
    PagedKvDeviceDesc main_desc{};
    QsaIndexTrackWriteDesc index_desc{};
    common::KvCodecKind main_codec = common::KvCodecKind::Bf16F16;
    context::KvQuantFormat k_quant = context::KvQuantFormat::None;
    context::KvQuantFormat v_quant = context::KvQuantFormat::None;
    bool hadamard_k                = false;
    bool hadamard_v                = false;
    bool v_is_f16                  = true;
    float rms_epsilon              = 1e-6F;
    float rope_theta               = 1e7F;
    std::int32_t query_heads       = 0;
    std::int32_t kv_heads          = 0;
    std::int32_t tokens            = 0; // T (batched) or N (ragged)
    std::int32_t batch             = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs          = 0; // B (batched) or S (ragged)
    std::int32_t rope_axes         = 1;
    std::int32_t record_cols       = 0;
    bool has_queries               = false;
    bool has_records               = false;
    bool is_ragged                 = false;
};

struct QsaTailExtractLaunchArgs {
    QsaTailStateDeviceDesc before{};
    QsaTailStateDeviceDesc after{};
    const void* rec_raw_keys           = nullptr; // BF16 [128, R, B] or [128, N]
    const std::int32_t* rec_rope_pos   = nullptr; // I32 [3, R, B] or [3, N]
    const std::int32_t* base_positions = nullptr; // I32 [B] (batched)
    const std::int32_t* record_valid   = nullptr; // I32 [B] (batched)
    const std::int32_t* accepted_cols  = nullptr; // I32 [B] (batched)
    const std::int32_t* live_rows      = nullptr; // optional I32 [B] (batched)
    const std::int32_t* cu_seqlens     = nullptr; // I32 [S + 1] (ragged)
    const std::int32_t* positions      = nullptr; // I32 [N] (ragged)
    std::int32_t num_seqs              = 0;
    std::int32_t record_cols           = 0;
    bool is_ragged                     = false;
};

struct QsaSparseGqaLaunchArgs {
    const void* query                = nullptr; // BF16 [256, Hq, Q]
    const void* output_gate          = nullptr; // BF16 [256, Hq, Q]
    void* out                        = nullptr; // BF16 [256, Hq, Q]
    const std::int32_t* positions    = nullptr; // I32 [Q]
    const std::int32_t* valid_cols   = nullptr; // optional I32 [B]
    const std::int32_t* table_rows   = nullptr; // I32 [num_seqs]
    const std::int32_t* cu_seqlens   = nullptr; // optional I32 [num_seqs + 1]
    const std::int32_t* block_ids    = nullptr; // I32 [top_k, Q]
    const std::int32_t* block_counts = nullptr; // I32 [Q]
    float* ws_acc                    = nullptr; // FP32 [slots, Hq, 256]
    float* ws_ml                     = nullptr; // FP32 [slots, Hq, 2]
    common::QsaScheduleHeader* hdr   = nullptr;
    common::QsaSplitRow* rows        = nullptr; // large decode batches
    int* workers                     = nullptr; // slot -> query for large batches
    void* ws_union_tiles             = nullptr;
    int* fallback_q_ids              = nullptr;
    int* union_counts                = nullptr; // effective merge depth per query
    PagedKvDeviceDesc main_desc{};
    AttentionHeadGeometry geom{};
    common::KvCodecKind codec      = common::KvCodecKind::Bf16F16;
    context::KvQuantFormat k_quant = context::KvQuantFormat::None;
    context::KvQuantFormat v_quant = context::KvQuantFormat::None;
    bool hadamard_k                = false;
    bool hadamard_v                = false;
    std::int32_t tokens            = 0; // T (batched) or N (ragged)
    std::int32_t batch             = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs          = 0;
    std::int32_t top_k             = kQsaSelectedBlocks;
    int max_tiles                  = 0;
    int union_splits               = 1;
    int pool_splits                = 0; // decode pool or ragged fallback pool
    bool is_ragged                 = false;
};

void launch_qsa_prepare(const QsaPrepareLaunchArgs& args, cudaStream_t stream);
void launch_qsa_tail_extract(const QsaTailExtractLaunchArgs& args, cudaStream_t stream);
void launch_qsa_sparse_gqa(const QsaSparseGqaLaunchArgs& args,
                           const common::ChipHardwareProfile& hw, int dev, cudaStream_t stream);

} // namespace ninfer::ops::sm12x_attn
