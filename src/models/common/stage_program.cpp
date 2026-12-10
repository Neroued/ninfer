#include "models/common/stage_program.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::models::common {

TokenPartitionSlice TokenPartition::plan(std::uint32_t total_tokens, std::uint32_t rank,
                                         std::uint32_t size) noexcept {
    if (size <= 1U) { return TokenPartitionSlice{0U, 1U, 0U, total_tokens, total_tokens}; }
    const std::uint32_t base  = total_tokens / size;
    const std::uint32_t rem   = total_tokens % size;
    const std::uint32_t begin = rank * base + std::min(rank, rem);
    const std::uint32_t count = base + (rank < rem ? 1U : 0U);
    return TokenPartitionSlice{rank, size, begin, count, total_tokens};
}

void TokenPartition::all_gather_uniform(const Tensor& local_tokens, Tensor& global_tokens,
                                        comm::CollectiveGroup& group, const ExecutionView& exec) {
    if (local_tokens.dtype != global_tokens.dtype || local_tokens.ne[0] != global_tokens.ne[0]) {
        throw std::invalid_argument("TokenPartition::all_gather_uniform: dtype/hidden mismatch");
    }
    const std::size_t local_elems =
        static_cast<std::size_t>(local_tokens.ne[0]) * static_cast<std::size_t>(local_tokens.ne[1]);
    group.enqueue(
        {comm::Collective::AllGather, local_tokens.dtype, local_elems, comm::Reduction::Sum, 0},
        local_tokens.const_memory_span(), global_tokens.memory_span(), &exec);
}

void TokenPartition::reduce_scatter_uniform(const Tensor& global_tokens, Tensor& local_tokens,
                                            comm::CollectiveGroup& group,
                                            const ExecutionView& exec) {
    if (local_tokens.dtype != global_tokens.dtype || local_tokens.ne[0] != global_tokens.ne[0]) {
        throw std::invalid_argument("TokenPartition::reduce_scatter_uniform: dtype/hidden mismatch");
    }
    const std::size_t local_elems =
        static_cast<std::size_t>(local_tokens.ne[0]) * static_cast<std::size_t>(local_tokens.ne[1]);
    group.enqueue(
        {comm::Collective::ReduceScatter, local_tokens.dtype, local_elems, comm::Reduction::Sum, 0},
        global_tokens.const_memory_span(), local_tokens.memory_span(), &exec);
}

StageProgramRuntime::StageProgramRuntime(StageScheduleKind kind, PipelineStageBindings pp)
    : kind_(kind), pp_(pp) {
    if (pp_.pp_size == 0U || pp_.pp_rank >= pp_.pp_size) {
        throw std::invalid_argument("StageProgramRuntime: invalid pp_rank/pp_size");
    }
    if (pp_.pp_rank > 0U && pp_.prev_link == nullptr) {
        throw std::invalid_argument("StageProgramRuntime: prev_link required when pp_rank > 0");
    }
    if (pp_.pp_rank + 1U < pp_.pp_size && pp_.next_link == nullptr) {
        throw std::invalid_argument("StageProgramRuntime: next_link required when pp_rank + 1 < pp_size");
    }
}

std::uint32_t StageProgramRuntime::max_in_flight_frontiers() const noexcept {
    if (kind_ == StageScheduleKind::PipelineDualFrontier || pp_.pp_size > 1U) {
        return pp_.pp_size + 2U;
    }
    return 2U;
}

std::uint32_t
StageProgramRuntime::flight_slot_for(std::uint64_t step_or_microbatch_id) const noexcept {
    return static_cast<std::uint32_t>(step_or_microbatch_id % max_in_flight_frontiers());
}

void StageProgramRuntime::recv_from_prev_stage(std::uint64_t microbatch_id, Tensor& hidden_dst,
                                               const ExecutionView& pipeline_exec,
                                               const ExecutionView& compute_exec) {
    if (is_first_stage()) { return; }
    const std::uint32_t slot =
        static_cast<std::uint32_t>(microbatch_id % pp_.prev_link->num_slots());
    const std::array<MemorySpan, 1> fields{hidden_dst.memory_span()};
    pp_.prev_link->receive_packed(slot, fields, pipeline_exec, compute_exec);
}

void StageProgramRuntime::send_to_next_stage(std::uint64_t microbatch_id, const Tensor& hidden_src,
                                             const ExecutionView& compute_exec,
                                             const ExecutionView& pipeline_exec) {
    if (is_last_stage()) { return; }
    const std::uint32_t slot =
        static_cast<std::uint32_t>(microbatch_id % pp_.next_link->num_slots());
    const std::array<ConstMemorySpan, 1> fields{hidden_src.const_memory_span()};
    pp_.next_link->send_packed(slot, fields, compute_exec, pipeline_exec);
}

void StageProgramRuntime::recv_from_prev_stage_multi(std::uint64_t microbatch_id,
                                                     std::span<const MemorySpan> dst_fields,
                                                     const ExecutionView& pipeline_exec,
                                                     const ExecutionView& compute_exec) {
    if (is_first_stage()) { return; }
    const std::uint32_t slot =
        static_cast<std::uint32_t>(microbatch_id % pp_.prev_link->num_slots());
    pp_.prev_link->receive_packed(slot, dst_fields, pipeline_exec, compute_exec);
}

void StageProgramRuntime::send_to_next_stage_multi(std::uint64_t microbatch_id,
                                                   std::span<const ConstMemorySpan> src_fields,
                                                   const ExecutionView& compute_exec,
                                                   const ExecutionView& pipeline_exec) {
    if (is_last_stage()) { return; }
    const std::uint32_t slot =
        static_cast<std::uint32_t>(microbatch_id % pp_.next_link->num_slots());
    pp_.next_link->send_packed(slot, src_fields, compute_exec, pipeline_exec);
}

} // namespace ninfer::models::common
