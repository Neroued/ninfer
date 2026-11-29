#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ninfer::test::lookahead_sim {

namespace {

// Simulates a recurrent-state + token-producing Decode forward step inside a SINGLE captured
// CUDA Graph:
//  - Reads input_ids[r], positions[r], and recurrent state at state_pool + state_src_offsets[r].
//  - Writes updated recurrent state ONLY to state_pool + state_dst_offsets[r] (leaving the source
//    slot 100% read-only for EOS rollback!).
//  - Emits deterministic sampled_ids[r] = (live ? next_tok : 0), with optional EOS injection at a
//    target position on a target row.
__global__ void sim_recurrent_decode_kernel(
    const std::int32_t* input_ids, const std::int32_t* positions, const std::int32_t* live_rows,
    const std::int64_t* state_src_offsets, const std::int64_t* state_dst_offsets,
    std::byte* state_pool, std::int32_t* sampled_ids, std::uint32_t state_elems,
    std::uint32_t batch_rows, std::int32_t eos_row, std::int32_t eos_trigger_pos,
    std::int32_t eos_token_id) {
    const std::uint32_t r = blockIdx.x;
    if (r >= batch_rows) return;
    if (live_rows && live_rows[r] == 0) {
        if (threadIdx.x == 0U) sampled_ids[r] = 0;
        return;
    }
    const std::int32_t tok = input_ids[r];
    const std::int32_t pos = positions[r];
    const auto* src =
        reinterpret_cast<const std::uint32_t*>(state_pool + state_src_offsets[r]);
    auto* dst = reinterpret_cast<std::uint32_t*>(state_pool + state_dst_offsets[r]);
    for (std::uint32_t i = threadIdx.x; i < state_elems; i += blockDim.x) {
        // Deterministic invertible step evolution: new_state = prev_state * 31 + tok + pos + i
        dst[i] = src[i] * 31U + static_cast<std::uint32_t>(tok) + static_cast<std::uint32_t>(pos) +
                 i;
    }
    if (threadIdx.x == 0U) {
        if (static_cast<std::int32_t>(r) == eos_row && pos == eos_trigger_pos) {
            sampled_ids[r] = eos_token_id;
        } else {
            sampled_ids[r] = tok + 100 + pos;
        }
    }
}

} // namespace

void launch_sim_recurrent_decode(const std::int32_t* input_ids, const std::int32_t* positions,
                                 const std::int32_t* live_rows,
                                 const std::int64_t* state_src_offsets,
                                 const std::int64_t* state_dst_offsets, void* state_pool,
                                 std::int32_t* sampled_ids, std::uint32_t state_elems,
                                 std::uint32_t batch_rows, std::int32_t eos_row,
                                 std::int32_t eos_trigger_pos, std::int32_t eos_token_id,
                                 cudaStream_t stream) {
    sim_recurrent_decode_kernel<<<batch_rows, 64, 0, stream>>>(
        input_ids, positions, live_rows, state_src_offsets, state_dst_offsets,
        static_cast<std::byte*>(state_pool), sampled_ids, state_elems, batch_rows, eos_row,
        eos_trigger_pos, eos_token_id);
}

} // namespace ninfer::test::lookahead_sim
