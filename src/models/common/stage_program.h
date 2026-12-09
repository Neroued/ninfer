#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/comm/pipeline_link.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::common {

// Token slice descriptor shared across SP (Sequence Parallel) and ADP (Attention Data Parallel)
// boundaries so residual norm & attention lanes stay orthogonal to FFN/MoE.
struct TokenPartitionSlice {
    std::uint32_t rank         = 0;
    std::uint32_t size         = 1;
    std::uint32_t token_begin  = 0;
    std::uint32_t token_count  = 0;
    std::uint32_t total_tokens = 0;

    [[nodiscard]] bool is_zero_source() const noexcept { return token_count == 0U; }
};

class TokenPartition {
public:
    [[nodiscard]] static TokenPartitionSlice plan(std::uint32_t total_tokens, std::uint32_t rank,
                                                  std::uint32_t size) noexcept;

    static void all_gather_uniform(const Tensor& local_tokens, Tensor& global_tokens,
                                   comm::CollectiveGroup& group, const ExecutionView& exec);

    static void reduce_scatter_uniform(const Tensor& global_tokens, Tensor& local_tokens,
                                       comm::CollectiveGroup& group, const ExecutionView& exec);
};

enum class StageScheduleKind : std::uint8_t {
    OverlapFixedStep     = 0, // Overlap=1 double-flight fixed-step Decode / Prefill
    SpeculativeFourStage = 1, // Proposal -> DraftMask -> Verify/ReplayFold -> Commit
    PipelineDualFrontier = 2, // PP > 1 P+2 dual-frontier microbatch schedule
};

struct PipelineStageBindings {
    std::uint32_t pp_rank        = 0;
    std::uint32_t pp_size        = 1;
    comm::PpStageLink* prev_link = nullptr; // Non-null when pp_rank > 0
    comm::PpStageLink* next_link = nullptr; // Non-null when pp_rank + 1 < pp_size
};

// Lightweight platform-agnostic coordinator for Overlap=1 flights, 4-stage speculative transitions,
// and PP > 1 P+2 dual-frontier zero-bubble PpStageLink relays.
class StageProgramRuntime {
public:
    StageProgramRuntime() = default;
    StageProgramRuntime(StageScheduleKind kind, PipelineStageBindings pp);

    [[nodiscard]] StageScheduleKind kind() const noexcept { return kind_; }
    [[nodiscard]] bool is_first_stage() const noexcept { return pp_.pp_rank == 0U; }
    [[nodiscard]] bool is_last_stage() const noexcept { return pp_.pp_rank + 1U >= pp_.pp_size; }
    [[nodiscard]] std::uint32_t max_in_flight_frontiers() const noexcept;
    [[nodiscard]] std::uint32_t flight_slot_for(std::uint64_t step_or_microbatch_id) const noexcept;

    void recv_from_prev_stage(std::uint64_t microbatch_id, Tensor& hidden_dst,
                              const ExecutionView& pipeline_exec,
                              const ExecutionView& compute_exec);
    void send_to_next_stage(std::uint64_t microbatch_id, const Tensor& hidden_src,
                            const ExecutionView& compute_exec,
                            const ExecutionView& pipeline_exec);

    void recv_from_prev_stage_multi(std::uint64_t microbatch_id,
                                    std::span<const MemorySpan> dst_fields,
                                    const ExecutionView& pipeline_exec,
                                    const ExecutionView& compute_exec);
    void send_to_next_stage_multi(std::uint64_t microbatch_id,
                                  std::span<const ConstMemorySpan> src_fields,
                                  const ExecutionView& compute_exec,
                                  const ExecutionView& pipeline_exec);

private:
    StageScheduleKind kind_ = StageScheduleKind::OverlapFixedStep;
    PipelineStageBindings pp_{};
};

} // namespace ninfer::models::common
