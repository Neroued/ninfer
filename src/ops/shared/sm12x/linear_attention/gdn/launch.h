#pragma once

#include "ninfer/ops/linear_attention/gdn.h"
#include "common/linear_attention/operands.h"
#include "common/linear_attention/planner.h"
#include "shared/sm12x/linear_attention/policy.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::linear_attn {

struct GdnKernelArgs {
    const void* q;
    const void* k;
    const void* v;
    const float* g;
    const float* beta;
    const void* state_in;  // direct mode tensor ptr, or arena_base + field_off in batched/ragged
    void* state_out;       // direct mode tensor ptr, or arena_base + field_off in batched/ragged
    const std::int64_t* src_offsets; // nullptr in direct mode
    const std::int64_t* dst_offsets; // nullptr in direct mode
    const std::int32_t* valid_columns;
    void* out;
    DType state_dtype;
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t width; // T (direct), W (batched), total_tokens (ragged)
    std::int32_t batch; // 1 (direct), B (batched), num_seqs (ragged)
    float scale;
    bool normalize_qk;
};

// Direct / Batched / Ragged-Short 16-lane Subgroup Recurrence
void launch_gdn_recurrent_direct(const GdnKernelArgs& args, const TargetPolicy& policy,
                                 cudaStream_t stream);
void launch_gdn_recurrent_batched(const GdnKernelArgs& args, const TargetPolicy& policy,
                                  cudaStream_t stream);
void launch_gdn_recurrent_ragged_short(const GdnKernelArgs& args,
                                       const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments,
                                       std::int32_t max_seqs, const TargetPolicy& policy,
                                       cudaStream_t stream);

// Chunked Prefill & Pure-Device Ragged Chunked (L2-windowed + Register-Direct + PDL)
void launch_gdn_build_ragged_index(const std::int32_t* cu_seqlens, std::int32_t num_seqs,
                                   std::int32_t first_chunked, common::RaggedChunkHeader* header,
                                   std::int32_t* short_segments,
                                   common::RaggedChunkEntry* chunked_entries, cudaStream_t stream);

void launch_gdn_chunked_single(const GdnKernelArgs& args,
                               const common::LinearChunkWorkspacePlan& ws_plan,
                               MemorySpan scratch, const TargetPolicy& policy, cudaStream_t stream);

void launch_gdn_chunked_ragged(const GdnKernelArgs& args, const std::int32_t* cu_seqlens,
                               const common::LinearChunkWorkspacePlan& ws_plan,
                               MemorySpan scratch, const TargetPolicy& policy, cudaStream_t stream);

// ReplaySSM Record & All-Layer Fold
void launch_gdn_replay_record(const GdnKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, const TargetPolicy& policy, cudaStream_t stream);

void launch_gdn_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v, const TargetPolicy& policy,
                                   cudaStream_t stream);

void launch_gdn_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v, const TargetPolicy& policy,
                                 cudaStream_t stream);

// Pure-BF16 Control & Control Projection Helpers
void launch_gdn_control(const void* a, const void* b, const float* a_log, const float* dt_bias,
                        float* g_out, float* beta_out, std::int32_t heads, std::int32_t tokens,
                        cudaStream_t stream);

void launch_gdn_control_proj(const void* x, const void* norm_weight, const void* a_weight,
                             const void* b_weight, const float* a_log, const float* dt_bias,
                             void* normalized_out, float* g_out, float* beta_out,
                             const common::ValidatedGdnControlProj& v, const TargetPolicy& policy,
                             int dev, cudaStream_t stream, const void* residual = nullptr,
                             void* residual_out = nullptr, bool pdl_dependent = false);

} // namespace ninfer::ops::sm12x::linear_attn
