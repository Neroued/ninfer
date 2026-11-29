#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/lookahead.h"
#include "runtime/engine/lookahead.h"

#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test::lookahead_sim {
void launch_sim_recurrent_decode(const std::int32_t* input_ids, const std::int32_t* positions,
                                 const std::int32_t* live_rows,
                                 const std::int64_t* state_src_offsets,
                                 const std::int64_t* state_dst_offsets, void* state_pool,
                                 std::int32_t* sampled_ids, std::uint32_t state_elems,
                                 std::uint32_t batch_rows, std::int32_t eos_row,
                                 std::int32_t eos_trigger_pos, std::int32_t eos_token_id,
                                 cudaStream_t stream);
} // namespace ninfer::test::lookahead_sim

namespace {
using namespace ninfer;
namespace sim = test::lookahead_sim;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

std::vector<std::uint32_t> evolve_state_cpu(const std::vector<std::uint32_t>& prev,
                                            std::int32_t tok, std::int32_t pos) {
    std::vector<std::uint32_t> out(prev.size());
    for (std::uint32_t i = 0; i < prev.size(); ++i)
        out[i] = prev[i] * 31U + static_cast<std::uint32_t>(tok) + static_cast<std::uint32_t>(pos) +
                 i;
    return out;
}

void run_single_graph_double_slot_lookahead_test(DeviceContext& device) {
    constexpr std::uint32_t kB          = 4;
    constexpr std::uint32_t kStateElems = 64;
    constexpr std::size_t kSlotBytes    = kStateElems * sizeof(std::uint32_t);
    constexpr std::uint32_t kMaxContext = 128;
    constexpr std::uint32_t kRopeAxes   = 3;
    constexpr std::int32_t kEosRow      = 1;
    constexpr std::int32_t kEosPos      = 24; // Row 1 starts at pos 20 -> hits EOS on step 4!
    constexpr std::int32_t kEosToken    = 9999;

    // Device buffers (fixed addresses across ALL steps -> STRICTLY 1 cudaGraphExec_t!).
    DeviceBuffer ctrl_d(device.device(), sizeof(ops::LookaheadDeviceControl));
    DeviceBuffer input_ids_d(device.device(), kB * sizeof(std::int32_t));
    DeviceBuffer positions_d(device.device(), kB * sizeof(std::int32_t));
    DeviceBuffer rope_d(device.device(), kRopeAxes * kB * sizeof(std::int32_t));
    DeviceBuffer live_d(device.device(), kB * sizeof(std::int32_t));
    DeviceBuffer sampled_d(device.device(), kB * sizeof(std::int32_t));
    DeviceBuffer slot_a_off_d(device.device(), kB * sizeof(std::int64_t));
    DeviceBuffer slot_b_off_d(device.device(), kB * sizeof(std::int64_t));
    DeviceBuffer src_off_d(device.device(), kB * sizeof(std::int64_t));
    DeviceBuffer dst_off_d(device.device(), kB * sizeof(std::int64_t));
    // 2 recurrent state slots per row: [row0_A, row0_B, row1_A, row1_B, ...]
    DeviceBuffer state_pool_d(device.device(), 2U * kB * kSlotBytes);

    // Ping-pong pinned host egress (mapped so the single Graph writes directly with 0 Host sync!).
    std::int32_t* host_egress_ids   = nullptr;
    std::uint32_t* host_egress_step = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_egress_ids, 2U * kB * sizeof(std::int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&host_egress_step, 2U * sizeof(std::uint32_t), cudaHostAllocMapped));
    std::int32_t* dev_egress_ids   = nullptr;
    std::uint32_t* dev_egress_step = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_egress_ids, host_egress_ids, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_egress_step, host_egress_step, 0));

    std::array<std::int64_t, kB> slot_a_h{}, slot_b_h{};
    for (std::uint32_t r = 0; r < kB; ++r) {
        slot_a_h[r] = static_cast<std::int64_t>((2U * r + 0U) * kSlotBytes);
        slot_b_h[r] = static_cast<std::int64_t>((2U * r + 1U) * kSlotBytes);
    }
    slot_a_off_d.copy_from_host(slot_a_h.data(), slot_a_off_d.size());
    slot_b_off_d.copy_from_host(slot_b_h.data(), slot_b_off_d.size());

    // Capture STRICTLY ONE cudaGraphExec_t for this bucket!
    auto cuda             = device.execution_view();
    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cuda.stream(), cudaStreamCaptureModeRelaxed));
    sim::launch_sim_recurrent_decode(
        static_cast<const std::int32_t*>(input_ids_d.data()),
        static_cast<const std::int32_t*>(positions_d.data()),
        static_cast<const std::int32_t*>(live_d.data()),
        static_cast<const std::int64_t*>(src_off_d.data()),
        static_cast<const std::int64_t*>(dst_off_d.data()), state_pool_d.data(),
        static_cast<std::int32_t*>(sampled_d.data()), kStateElems, kB, kEosRow, kEosPos, kEosToken,
        cuda.stream());
    ops::device_lookahead_publish_and_advance(
        static_cast<ops::LookaheadDeviceControl*>(ctrl_d.data()),
        static_cast<const std::int32_t*>(sampled_d.data()),
        static_cast<const std::int32_t*>(live_d.data()),
        static_cast<const std::int64_t*>(slot_a_off_d.data()),
        static_cast<const std::int64_t*>(slot_b_off_d.data()),
        static_cast<std::int32_t*>(input_ids_d.data()),
        static_cast<std::int32_t*>(positions_d.data()), static_cast<std::int32_t*>(rope_d.data()),
        kRopeAxes, static_cast<std::int64_t*>(src_off_d.data()),
        static_cast<std::int64_t*>(dst_off_d.data()), dev_egress_ids, dev_egress_step, kB, cuda);
    CUDA_CHECK(cudaStreamEndCapture(cuda.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, 0));

    // Per-slot completion events (ping-pong depth=1).
    std::array<cudaEvent_t, 2> slot_events{};
    for (auto& ev : slot_events) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));

    // === Phase 1: Bind initial batch (rows 0,1,2 live; row 3 padded inactive) ===
    std::array<std::int32_t, kB> init_ids{10, 20, 30, 0};
    std::array<std::int32_t, kB> init_pos{10, 20, 30, 0};
    std::array<std::int32_t, kB> init_live{1, 1, 1, 0};
    std::vector<std::int32_t> init_rope(kRopeAxes * kB, 0);
    for (std::uint32_t ax = 0; ax < kRopeAxes; ++ax)
        for (std::uint32_t r = 0; r < kB; ++r) init_rope[ax * kB + r] = init_pos[r] + int(ax);

    std::vector<std::uint32_t> pool_init(2U * kB * kStateElems, 0);
    std::array<std::vector<std::uint32_t>, kB> ref_state;
    for (std::uint32_t r = 0; r < kB; ++r) {
        ref_state[r].resize(kStateElems);
        for (std::uint32_t i = 0; i < kStateElems; ++i) {
            const std::uint32_t v                    = (r + 1U) * 1000U + i;
            ref_state[r][i]                          = v;
            pool_init[(2U * r + 0U) * kStateElems + i] = v; // SlotA initial state
        }
    }
    input_ids_d.copy_from_host(init_ids.data(), input_ids_d.size());
    positions_d.copy_from_host(init_pos.data(), positions_d.size());
    rope_d.copy_from_host(init_rope.data(), rope_d.size());
    live_d.copy_from_host(init_live.data(), live_d.size());
    state_pool_d.copy_from_host(pool_init.data(), state_pool_d.size());
    ops::device_lookahead_init(static_cast<ops::LookaheadDeviceControl*>(ctrl_d.data()),
                               static_cast<const std::int64_t*>(slot_a_off_d.data()),
                               static_cast<const std::int64_t*>(slot_b_off_d.data()),
                               static_cast<std::int64_t*>(src_off_d.data()),
                               static_cast<std::int64_t*>(dst_off_d.data()), kB, kMaxContext, cuda);
    device.synchronize();

    runtime::LookaheadPipeline pipe;
    std::vector<runtime::LookaheadRowState> pipe_rows(kB);
    for (std::uint32_t r = 0; r < kB; ++r) {
        pipe_rows[r] = {.request_id          = 1000 + r,
                        .kv_frontier         = static_cast<std::uint32_t>(init_pos[r]),
                        .kv_capacity         = 64,
                        .authoritative_state = runtime::RecurrentStateSlot::SlotA,
                        .stopped             = (init_live[r] == 0)};
    }
    pipe.bind_batch(/*sig=*/1, pipe_rows);

    std::array<std::int32_t, kB> ref_tok = init_ids;
    std::array<std::int32_t, kB> ref_pos = init_pos;
    std::vector<std::uint32_t> saved_row1_eos_state;
    std::uint64_t next_step = 0;

    // Prime step 0 (slot 0) AND immediately queue optimistic step 1 (slot 1) with ZERO Host sync!
    const auto launch_one = [&](std::uint64_t sig) {
        const auto f = pipe.record_launch(next_step++, sig, true);
        CUDA_CHECK(cudaGraphLaunch(gexec, cuda.stream()));
        CUDA_CHECK(cudaEventRecord(slot_events[f.slot], cuda.stream()));
        return f;
    };

    std::deque<runtime::LookaheadFlight> launched;
    launched.push_back(launch_one(1)); // step 0 -> slot 0
    launched.push_back(launch_one(1)); // step 1 -> slot 1 (Depth=1 pipelined, ZERO sync!)

    bool hit_eos_rollback = false;
    while (!launched.empty()) {
        const auto oldest = launched.front();
        launched.pop_front();
        CUDA_CHECK(cudaEventSynchronize(slot_events[oldest.slot]));

        // Read published step & tokens from this flight's ping-pong host egress slot.
        const std::uint32_t pub_step = host_egress_step[oldest.slot];
        std::array<bool, kB> row_fin{};
        std::array<std::int32_t, kB> got_toks{};
        for (std::uint32_t r = 0; r < kB; ++r) {
            got_toks[r] = host_egress_ids[std::size_t(oldest.slot) * kB + r];
            if (init_live[r] && !pipe.rows()[r].stopped && got_toks[r] == kEosToken)
                row_fin[r] = true;
        }

        const auto outcome = pipe.complete_oldest(row_fin);
        if (outcome.discarded) {
            // Rolled-back optimistic step k+1: verify step k's finalized recurrent state for
            // row 1 is STILL BIT-FOR-BIT INTACT on GPU after step k+1 finished executing!
            std::vector<std::uint32_t> pool_got(2U * kB * kStateElems);
            state_pool_d.copy_to_host(pool_got.data(), pool_got.size() * sizeof(std::uint32_t));
            const auto auth_slot = pipe.rows()[kEosRow].authoritative_state;
            const std::size_t off =
                (2U * kEosRow + (auth_slot == runtime::RecurrentStateSlot::SlotB ? 1U : 0U)) *
                kStateElems;
            for (std::uint32_t i = 0; i < kStateElems; ++i) {
                require(pool_got[off + i] == saved_row1_eos_state[i],
                        "EOS rollback corrupted step-k recurrent state at elem " +
                            std::to_string(i));
            }
            std::cout << "EOS_ROLLBACK_RECURRENT_PRESERVED PASS (discarded step=" << outcome.step_id
                      << ", preserved row1 auth_slot="
                      << (auth_slot == runtime::RecurrentStateSlot::SlotB ? "SlotB" : "SlotA")
                      << " bit-for-bit)\n";
            hit_eos_rollback = true;
            break;
        }

        require(pub_step == outcome.step_id, "egress step counter mismatch");
        for (std::uint32_t r = 0; r < kB; ++r) {
            if (!init_live[r]) {
                require(got_toks[r] == 0, "inactive padded row must emit 0");
                continue;
            }
            const std::int32_t exp_tok =
                (int(r) == kEosRow && ref_pos[r] == kEosPos) ? kEosToken : (ref_tok[r] + 100 + ref_pos[r]);
            require(got_toks[r] == exp_tok,
                    "step " + std::to_string(outcome.step_id) + " row " + std::to_string(r) +
                        " token mismatch: got=" + std::to_string(got_toks[r]) +
                        " exp=" + std::to_string(exp_tok));
            ref_state[r] = evolve_state_cpu(ref_state[r], ref_tok[r], ref_pos[r]);
            ref_tok[r]   = exp_tok;
            ref_pos[r] += 1;
        }
        if (outcome.triggered_rollback) {
            saved_row1_eos_state = ref_state[kEosRow];
            // Do NOT launch another step while draining rolled-back optimistic step!
            require(!pipe.can_launch_next(1, true), "must block launches during EOS drain");
        } else if (pipe.can_launch_next(1, true)) {
            launched.push_back(launch_one(1));
        }
    }
    require(hit_eos_rollback && pipe.is_drained(),
            "expected EOS rollback + clean drain on single Graph");

    // === Phase 2: Dynamic batch mutation (replace row 1 + activate row 3) using SAME SINGLE Graph! ===
    init_ids  = {ref_tok[0], 77, ref_tok[2], 88};
    init_pos  = {ref_pos[0], 5, ref_pos[2], 3};
    init_live = {1, 1, 1, 1};
    input_ids_d.copy_from_host(init_ids.data(), input_ids_d.size());
    positions_d.copy_from_host(init_pos.data(), positions_d.size());
    live_d.copy_from_host(init_live.data(), live_d.size());
    ops::device_lookahead_init(static_cast<ops::LookaheadDeviceControl*>(ctrl_d.data()),
                               static_cast<const std::int64_t*>(slot_a_off_d.data()),
                               static_cast<const std::int64_t*>(slot_b_off_d.data()),
                               static_cast<std::int64_t*>(src_off_d.data()),
                               static_cast<std::int64_t*>(dst_off_d.data()), kB, kMaxContext, cuda);
    device.synchronize();

    std::vector<runtime::LookaheadRowState> rows2(kB);
    for (std::uint32_t r = 0; r < kB; ++r) {
        rows2[r] = {.request_id          = 2000 + r,
                    .kv_frontier         = static_cast<std::uint32_t>(init_pos[r]),
                    .kv_capacity         = 64,
                    .authoritative_state = runtime::RecurrentStateSlot::SlotA,
                    .stopped             = false};
    }
    pipe.bind_batch(/*sig=*/2, rows2);
    next_step = 0;
    ref_tok   = init_ids;
    ref_pos   = init_pos;

    launched.push_back(launch_one(2));
    launched.push_back(launch_one(2));
    for (int done = 0; done < 4; ++done) {
        const auto oldest = launched.front();
        launched.pop_front();
        CUDA_CHECK(cudaEventSynchronize(slot_events[oldest.slot]));
        const std::array<bool, kB> no_eos{false, false, false, false};
        const auto out = pipe.complete_oldest(no_eos);
        require(!out.discarded && host_egress_step[oldest.slot] == out.step_id,
                "re-primed dynamic-insert step mismatch");
        for (std::uint32_t r = 0; r < kB; ++r) {
            const std::int32_t got = host_egress_ids[std::size_t(oldest.slot) * kB + r];
            const std::int32_t exp = ref_tok[r] + 100 + ref_pos[r];
            require(got == exp, "re-primed step token mismatch");
            ref_tok[r] = exp;
            ref_pos[r] += 1;
        }
        if (done < 2) launched.push_back(launch_one(2));
    }
    require(pipe.is_drained(), "phase 2 cleanly drained");

    for (auto& ev : slot_events) CUDA_CHECK(cudaEventDestroy(ev));
    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaFreeHost(host_egress_ids));
    CUDA_CHECK(cudaFreeHost(host_egress_step));
    std::cout << "SINGLE_GRAPH_DOUBLE_SLOT_LOOKAHEAD PASS (1 cudaGraphExec_t, Depth=1 pipelined, EOS rollback + dynamic insert)\n";
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    try {
        DeviceContext device(0);
        run_single_graph_double_slot_lookahead_test(device);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
