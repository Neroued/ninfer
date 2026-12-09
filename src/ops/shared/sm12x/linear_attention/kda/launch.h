#pragma once

#include "ninfer/ops/linear_attention/kda.h"
#include "ops/common/linear_attention/operands.h"
#include "ops/common/linear_attention/planner.h"
#include "ops/shared/sm12x/linear_attention/policy.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::linear_attn {

struct KdaKernelArgs {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* beta;
    const float* a_log;
    const float* dt_bias;
    const void* state_in;
    void* state_out;
    const std::int64_t* src_offsets;
    const std::int64_t* dst_offsets;
    const std::int32_t* valid_columns;
    void* out;
    DType state_dtype;
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t width;
    std::int32_t batch;
    float lower_bound;
    float scale;
    bool normalize_qk;
};

void launch_kda_recurrent_direct(const KdaKernelArgs& args, const TargetPolicy& policy,
                                 cudaStream_t stream);
void launch_kda_recurrent_batched(const KdaKernelArgs& args, const TargetPolicy& policy,
                                  cudaStream_t stream);
void launch_kda_recurrent_ragged_short(const KdaKernelArgs& args,
                                       const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments,
                                       std::int32_t max_seqs, const TargetPolicy& policy,
                                       cudaStream_t stream);

void launch_kda_build_ragged_index(const std::int32_t* cu_seqlens, std::int32_t num_seqs,
                                   std::int32_t first_chunked, common::RaggedChunkHeader* header,
                                   std::int32_t* short_segments,
                                   common::RaggedChunkEntry* chunked_entries, cudaStream_t stream);

void launch_kda_chunked_single(const KdaKernelArgs& args,
                               const common::LinearChunkWorkspacePlan& ws_plan,
                               MemorySpan scratch, const TargetPolicy& policy, cudaStream_t stream);

void launch_kda_chunked_ragged(const KdaKernelArgs& args, const std::int32_t* cu_seqlens,
                               const common::LinearChunkWorkspacePlan& ws_plan,
                               MemorySpan scratch, const TargetPolicy& policy, cudaStream_t stream);

void launch_kda_replay_record(const KdaKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, const TargetPolicy& policy, cudaStream_t stream);

void launch_kda_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v, const TargetPolicy& policy,
                                   cudaStream_t stream);

void launch_kda_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v, const TargetPolicy& policy,
                                 cudaStream_t stream);

} // namespace ninfer::ops::sm12x::linear_attn
