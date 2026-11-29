#pragma once

#include "core/device.h"

#include <cstdint>

namespace ninfer::ops {

// Device-resident single-graph double-slot lookahead cursor (Depth=1).
// Lives at a fixed device address so ONE `cudaGraphExec_t` per bucket handles both even and odd
// lookahead steps without doubling CUDA Graph instantiations or VRAM footprint.
struct alignas(16) LookaheadDeviceControl {
    std::uint32_t cursor       = 0; // Active slot in {0, 1} for the step about to execute
    std::uint32_t step_counter = 0; // Monotonic step index published alongside egress
    std::uint32_t batch_rows   = 0; // Physical bucket row capacity B
    std::uint32_t max_context  = 0; // Exclusive context ceiling for safe position clamping
};
static_assert(sizeof(LookaheadDeviceControl) == 16);

// Initializes device lookahead control & binds step 0's recurrent state src=slot_a, dst=slot_b.
void device_lookahead_init(LookaheadDeviceControl* ctrl, const std::int64_t* state_slot_a,
                           const std::int64_t* state_slot_b, std::int64_t* state_src_offsets,
                           std::int64_t* state_dst_offsets, std::uint32_t batch_rows,
                           std::uint32_t max_context, CudaExecutionView execution);

// Tail kernel captured ONCE at the end of a Single-Graph Decode bucket (100% Graph-capturable,
// zero Host sync):
//  1. Publishes `sampled_ids[0..B-1]` into ping-pong `egress_ids[slot * B .. (slot + 1) * B - 1]`
//     and writes `egress_steps[slot] = ctrl->step_counter` (device or mapped pinned host memory).
//  2. Advances in-place for the next optimistic step (for rows with `live_rows[r] != 0`):
//       - `input_ids[r] = sampled_ids[r]`
//       - `positions[r] = min(positions[r] + 1, max_context - 1)`
//       - `rope_positions[axis * B + r] += 1` (optional, `rope_axes` in {0, 1, 3})
//  3. Alternates recurrent state slot offsets (`next_slot = slot ^ 1`):
//       - `state_src_offsets[r] = (next_slot == 0) ? state_slot_a[r] : state_slot_b[r]`
//       - `state_dst_offsets[r] = (next_slot == 0) ? state_slot_b[r] : state_slot_a[r]`
//     Guaranteeing that while optimistic step k+1 runs (writing slot_a), step k's finalized
//     recurrent state (in slot_b) stays 100% untouched for clean EOS rollback & checkpointing!
//  4. Flips `ctrl->cursor = next_slot` and increments `ctrl->step_counter += 1`.
void device_lookahead_publish_and_advance(
    LookaheadDeviceControl* ctrl, const std::int32_t* sampled_ids, const std::int32_t* live_rows,
    const std::int64_t* state_slot_a, const std::int64_t* state_slot_b, std::int32_t* input_ids,
    std::int32_t* positions, std::int32_t* rope_positions, std::uint32_t rope_axes,
    std::int64_t* state_src_offsets, std::int64_t* state_dst_offsets, std::int32_t* egress_ids,
    std::uint32_t* egress_steps, std::uint32_t batch_rows, CudaExecutionView execution);

} // namespace ninfer::ops
