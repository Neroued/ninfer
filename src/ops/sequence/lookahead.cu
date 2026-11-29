#include "ninfer/ops/lookahead.h"

#include <cuda_runtime.h>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__global__ void device_lookahead_init_kernel(LookaheadDeviceControl* ctrl,
                                             const std::int64_t* state_slot_a,
                                             const std::int64_t* state_slot_b,
                                             std::int64_t* state_src_offsets,
                                             std::int64_t* state_dst_offsets,
                                             std::uint32_t batch_rows, std::uint32_t max_context) {
    const std::uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0U) {
        ctrl->cursor       = 0U;
        ctrl->step_counter = 0U;
        ctrl->batch_rows   = batch_rows;
        ctrl->max_context  = max_context;
    }
    if (r < batch_rows && state_slot_a && state_slot_b && state_src_offsets && state_dst_offsets) {
        state_src_offsets[r] = state_slot_a[r];
        state_dst_offsets[r] = state_slot_b[r];
    }
}

__global__ void device_lookahead_publish_and_advance_kernel(
    LookaheadDeviceControl* ctrl, const std::int32_t* sampled_ids, const std::int32_t* live_rows,
    const std::int64_t* state_slot_a, const std::int64_t* state_slot_b, std::int32_t* input_ids,
    std::int32_t* positions, std::int32_t* rope_positions, std::uint32_t rope_axes,
    std::int64_t* state_src_offsets, std::int64_t* state_dst_offsets, std::int32_t* egress_ids,
    std::uint32_t* egress_steps, std::uint32_t batch_rows) {
    const std::uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    // Read cursor/step before mutating control struct (single block or block 0 updates ctrl after
    // ensuring all rows in single-CTA decode bucket read the same cursor; for B <= 1024 we run 1
    // CTA so __syncthreads() guarantees zero race between readers and ctrl flip!).
    const std::uint32_t slot       = ctrl->cursor & 1U;
    const std::uint32_t step       = ctrl->step_counter;
    const std::uint32_t next_slot  = slot ^ 1U;
    const std::int32_t max_pos     = ctrl->max_context > 0U
                                         ? static_cast<std::int32_t>(ctrl->max_context - 1U)
                                         : 0;

    for (std::uint32_t row = r; row < batch_rows; row += blockDim.x) {
        const std::int32_t tok = sampled_ids[row];
        if (egress_ids) egress_ids[std::size_t(slot) * batch_rows + row] = tok;

        const bool live = !live_rows || (live_rows[row] != 0);
        if (live) {
            input_ids[row] = tok;
            const std::int32_t cur_pos = positions[row];
            const bool can_inc         = (cur_pos < max_pos);
            positions[row]             = can_inc ? (cur_pos + 1) : cur_pos;
            if (rope_positions && rope_axes > 0U && can_inc) {
                for (std::uint32_t axis = 0U; axis < rope_axes; ++axis) {
                    rope_positions[std::size_t(axis) * batch_rows + row] += 1;
                }
            }
        }
        if (state_slot_a && state_slot_b && state_src_offsets && state_dst_offsets) {
            state_src_offsets[row] = (next_slot == 0U) ? state_slot_a[row] : state_slot_b[row];
            state_dst_offsets[row] = (next_slot == 0U) ? state_slot_b[row] : state_slot_a[row];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0U) {
        if (egress_steps) egress_steps[slot] = step;
        ctrl->cursor       = next_slot;
        ctrl->step_counter = step + 1U;
    }
}

} // namespace

void device_lookahead_init(LookaheadDeviceControl* ctrl, const std::int64_t* state_slot_a,
                           const std::int64_t* state_slot_b, std::int64_t* state_src_offsets,
                           std::int64_t* state_dst_offsets, std::uint32_t batch_rows,
                           std::uint32_t max_context, CudaExecutionView execution) {
    if (!ctrl || !batch_rows || !max_context)
        throw std::invalid_argument("device_lookahead_init: invalid parameters");
    const std::uint32_t threads = 256U;
    const std::uint32_t blocks  = (batch_rows + threads - 1U) / threads;
    device_lookahead_init_kernel<<<blocks, threads, 0, execution.stream()>>>(
        ctrl, state_slot_a, state_slot_b, state_src_offsets, state_dst_offsets, batch_rows,
        max_context);
    CUDA_CHECK(cudaGetLastError());
}

void device_lookahead_publish_and_advance(
    LookaheadDeviceControl* ctrl, const std::int32_t* sampled_ids, const std::int32_t* live_rows,
    const std::int64_t* state_slot_a, const std::int64_t* state_slot_b, std::int32_t* input_ids,
    std::int32_t* positions, std::int32_t* rope_positions, std::uint32_t rope_axes,
    std::int64_t* state_src_offsets, std::int64_t* state_dst_offsets, std::int32_t* egress_ids,
    std::uint32_t* egress_steps, std::uint32_t batch_rows, CudaExecutionView execution) {
    if (!ctrl || !sampled_ids || !input_ids || !positions || !batch_rows)
        throw std::invalid_argument("device_lookahead_publish_and_advance: invalid parameters");
    // Single cooperative CTA loops over batch_rows so __syncthreads() strictly serializes
    // row reads before flipping ctrl->cursor (100% race-free for any batch_rows, 1 launch!).
    const std::uint32_t threads = batch_rows <= 64U ? 64U : (batch_rows <= 256U ? 256U : 512U);
    device_lookahead_publish_and_advance_kernel<<<1, threads, 0, execution.stream()>>>(
        ctrl, sampled_ids, live_rows, state_slot_a, state_slot_b, input_ids, positions,
        rope_positions, rope_axes, state_src_offsets, state_dst_offsets, egress_ids, egress_steps,
        batch_rows);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
