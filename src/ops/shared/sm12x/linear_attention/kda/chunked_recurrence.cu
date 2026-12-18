#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/kda/launch.h"
#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear_attention/core/ragged_index.cuh"
#include "shared/sm12x/linear_attention/core/register_chunked.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::linear_attn {

void launch_kda_chunk_prepare_internal(const KdaKernelArgs& args, chunked::KdaChunk* kda_ws,
                                       std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
                                       bool ragged, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* ragged_header,
                                       const common::RaggedChunkEntry* ragged_entries,
                                       cudaStream_t stream);

namespace {

using chunked::kChunkSize;
using chunked::KdaChunk;
using chunked::KdaRecurrenceShared;
using chunked::KdaStage;
using chunked::kHeadDim;

template <int DV>
__device__ __forceinline__ void load_kda_stage_tma(KdaStage<DV>& stage, std::uint64_t* full_bar,
                                                   const KdaChunk* pkt,
                                                   const __nv_bfloat16* v_seg_base, int value_heads,
                                                   int seg_valid_tokens, int head, int value_start,
                                                   int seg_chunk, int lane) {
    constexpr std::uint32_t kPktBytes = static_cast<std::uint32_t>(sizeof(KdaChunk));
    // 1. Issue ONLY 1 contiguous 1D TMA bulk copy (14848B KdaChunk) from lane 0.
    if (lane == 0) {
        chunked::tma_load_1d(&stage.packet, pkt, kPktBytes, full_bar);
    }
    // 2. Simultaneously load stage.value across ALL 32 producer threads (1..4 uint4/thread).
    const int tok0               = seg_chunk * kChunkSize;
    const int valid_rows         = min(kChunkSize, max(0, seg_valid_tokens - tok0));
    constexpr int kRowVecs       = DV / 8;
    constexpr int kTotVecs       = kChunkSize * kRowVecs;
    const std::int64_t row_stride = static_cast<std::int64_t>(value_heads) * kHeadDim;
    const __nv_bfloat16* v_base =
        v_seg_base + (static_cast<std::int64_t>(tok0) * value_heads + head) * kHeadDim +
        value_start;
    auto* v_dst = reinterpret_cast<uint4*>(stage.value);
#pragma unroll
    for (int i = lane; i < kTotVecs; i += 32) {
        const int r   = i / kRowVecs;
        const int col = (i - r * kRowVecs) * 8;
        uint4 val{0, 0, 0, 0};
        if (r < valid_rows) {
            const auto* src = v_base + r * row_stride + col;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                         : "l"(src));
        }
        v_dst[i] = val;
    }
    if (lane == 0) {
        common::cta_mbarrier_arrive_expect_tx(full_bar, kPktBytes);
    } else {
        common::cta_mbarrier_arrive(full_bar);
    }
}

template <int DV, int Stages, bool Ragged, class StateT>
__global__ __launch_bounds__(
    (DV / 8 + 1) * 32,
    (DV >= 64
         ? 1
         : (Stages == 2
                ? 3
                : 2))) void kda_chunk_recurrence_kernel(const __grid_constant__ KdaKernelArgs args,
                                                        const KdaChunk* kda_ws,
                                                        std::int32_t win_chunk_begin,
                                                        std::int32_t win_chunk_count,
                                                        std::int32_t win_idx,
                                                        float* __restrict__ carry_base,
                                                        const std::int32_t* __restrict__ cu_seqlens,
                                                        const common::RaggedChunkHeader*
                                                            ragged_header,
                                                        const common::RaggedChunkEntry*
                                                            ragged_entries) {
    pdl::wait_for_dependencies();

    constexpr int kConsumers = DV / 8;
    constexpr int kThreads   = (kConsumers + 1) * 32;
    constexpr int kStripes   = kHeadDim / DV;

    extern __shared__ __align__(256) unsigned char sm_raw[];
    auto& sm = *reinterpret_cast<KdaRecurrenceShared<DV, Stages>*>(sm_raw);
    // The pipeline is idle during both transposes. Using all stages avoids
    // a block-wide rendezvous for each 16-row slice of the state.
    static_assert(sizeof(sm.stage) >= DV * 132 * sizeof(float));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int head        = static_cast<int>(blockIdx.x) / kStripes;
    const int value_start = (static_cast<int>(blockIdx.x) % kStripes) * DV;

    const int win_chunk_end = win_chunk_begin + win_chunk_count;
    int seg_count = 1, seg_idx = 0;
    if constexpr (Ragged) {
        // Every participating segment owns at least one chunk in this
        // window. Skip the finished prefix and bound the launch by the
        // number of chunks, including when one sequence spans many windows.
        if (win_chunk_begin >= ragged_header->total_chunks) { return; }
        const int n = ragged_header->num_chunked;
        const int first =
            win_chunk_begin == 0 ? 0 : find_ragged_chunk_index(ragged_entries, n, win_chunk_begin);
        seg_idx   = first + static_cast<int>(blockIdx.y);
        seg_count = min(n, first + win_chunk_count);
    }

    const std::int64_t head_elems = static_cast<std::int64_t>(head) * kHeadDim * kHeadDim;
    const std::int64_t state_slot_elems =
        static_cast<std::int64_t>(args.value_heads) * kHeadDim * kHeadDim;

    for (int item = seg_idx; item < seg_count; item += (Ragged ? static_cast<int>(gridDim.y) : 1)) {
        int seg_id          = 0;
        int seg_token_begin = 0;
        int seg_len         = args.width;
        int seg_first_chunk = 0;
        int seg_end_chunk   = (args.width + kChunkSize - 1) / kChunkSize;

        if constexpr (Ragged) {
            const auto entry = ragged_entries[item];
            seg_id           = entry.segment;
            seg_token_begin  = entry.token_begin;
            seg_len          = cu_seqlens[seg_id + 1] - seg_token_begin;
            seg_first_chunk  = entry.first_chunk;
            seg_end_chunk    = seg_first_chunk + entry.num_chunks;
        }

        const int c_begin = max(seg_first_chunk, win_chunk_begin);
        const int c_end   = min(seg_end_chunk, win_chunk_end);
        if (c_begin >= c_end) { continue; }
        const int num_chunks = c_end - c_begin;

        const bool starts_here = (c_begin == seg_first_chunk);
        const bool ends_here   = (c_end == seg_end_chunk);
        const bool carry_in    = (!starts_here) && (carry_base != nullptr);
        const bool carry_out   = (!ends_here) && (carry_base != nullptr);

        float state[8][4];
        auto* sm_tile = reinterpret_cast<float*>(&sm.stage[0]);
        if (carry_in) {
            const int carry_slot = Ragged ? (win_idx & 1) : 0;
            const float* c_ptr   = carry_base + carry_slot * state_slot_elems + head_elems;
            load_state_mma_coalesced<DV, kThreads, DV>(state, c_ptr, true, value_start, warp, lane,
                                                       tid, sm_tile);
        } else if (starts_here) {
            if constexpr (Ragged) {
                const std::int64_t soff = args.src_offsets[seg_id];
                const bool valid_src    = is_valid_state_offset(soff);
                const auto* src_ptr     = valid_src
                                              ? (reinterpret_cast<const StateT*>(
                                                     static_cast<const std::byte*>(args.state_in) +
                                                     soff) +
                                                 head_elems)
                                              : nullptr;
                load_state_mma_coalesced<DV, kThreads, DV>(state, src_ptr, valid_src, value_start,
                                                           warp, lane, tid, sm_tile);
            } else {
                const bool valid_src = (args.state_in != nullptr);
                const auto* src_ptr =
                    valid_src ? (static_cast<const StateT*>(args.state_in) + head_elems) : nullptr;
                load_state_mma_coalesced<DV, kThreads, DV>(state, src_ptr, valid_src, value_start,
                                                           warp, lane, tid, sm_tile);
            }
        } else {
            const StateT* src_ptr = nullptr;
            if constexpr (Ragged) {
                src_ptr = reinterpret_cast<const StateT*>(
                              static_cast<const std::byte*>(args.state_out) +
                              args.dst_offsets[seg_id]) +
                          head_elems;
            } else {
                src_ptr = static_cast<const StateT*>(args.state_out) + head_elems;
            }
            load_state_mma_coalesced<DV, kThreads, DV>(state, src_ptr, true, value_start, warp,
                                                       lane, tid, sm_tile);
        }

        if (tid == 0) {
#pragma unroll
            for (int j = 0; j < Stages; ++j) {
                common::cta_mbarrier_init(&sm.full[j], 32);
                common::cta_mbarrier_init(&sm.empty[j], kConsumers * 32);
            }
            common::cta_mbarrier_fence_init();
        }
        __syncthreads();

        const auto* v_seg = static_cast<const __nv_bfloat16*>(args.v) +
                            static_cast<std::int64_t>(seg_token_begin) * args.value_heads * kHeadDim;
        auto* out_seg = static_cast<__nv_bfloat16*>(args.out) +
                        static_cast<std::int64_t>(seg_token_begin) * args.value_heads * kHeadDim;

        const KdaChunk* pkt_base =
            kda_ws + static_cast<std::int64_t>(head) * win_chunk_count +
            (c_begin - win_chunk_begin);
        const int seg_chunk_offset = c_begin - seg_first_chunk;

        if (warp == kConsumers) {
            for (int ch = 0; ch < num_chunks; ++ch) {
                const int slot = ch % Stages;
                if (ch >= Stages) {
                    common::cta_mbarrier_wait(&sm.empty[slot], ((ch / Stages) - 1) & 1);
                }
                load_kda_stage_tma<DV>(sm.stage[slot], &sm.full[slot], pkt_base + ch, v_seg,
                                       args.value_heads, seg_len, head, value_start,
                                       seg_chunk_offset + ch, lane);
            }
        } else {
            for (int ch = 0; ch < num_chunks; ++ch) {
                const int slot = ch % Stages;
                common::cta_mbarrier_wait(&sm.full[slot], (ch / Stages) & 1);
                chunked::kda_consume_chunk<DV>(state, &sm.stage[slot], out_seg, args.value_heads,
                                               seg_len, args.scale, seg_chunk_offset + ch, head,
                                               value_start, warp, lane);
                common::cta_mbarrier_arrive(&sm.empty[slot]);
            }
        }

        __syncthreads();

        if (carry_out) {
            const int carry_slot = Ragged ? ((win_idx + 1) & 1) : 0;
            float* c_ptr         = carry_base + carry_slot * state_slot_elems + head_elems;
            store_state_mma_coalesced<DV, kThreads, false, DV>(state, c_ptr, value_start, warp,
                                                               lane, tid, sm_tile);
        } else {
            StateT* dst_ptr = nullptr;
            if constexpr (Ragged) {
                dst_ptr = reinterpret_cast<StateT*>(
                              static_cast<std::byte*>(args.state_out) +
                              args.dst_offsets[seg_id]) +
                          head_elems;
            } else {
                dst_ptr = static_cast<StateT*>(args.state_out) + head_elems;
            }
            // Multi-window FP32 recurrence reloads this destination in the
            // next window. Only BF16 ragged outputs have a separate FP32 carry.
            constexpr bool stream_out = Ragged && std::is_same_v<StateT, __nv_bfloat16>;
            store_state_mma_coalesced<DV, kThreads, stream_out, DV>(
                state, dst_ptr, value_start, warp, lane, tid, sm_tile);
        }
    }
}

template <int DV, int Stages, bool Ragged, class StateT>
void launch_kda_rec_kernel(dim3 grid, const KdaKernelArgs& args, const KdaChunk* kda_ws,
                           std::int32_t win_begin, std::int32_t win_count, std::int32_t win_idx,
                           float* carry_base, const std::int32_t* cu_seqlens,
                           const common::RaggedChunkHeader* ragged_header,
                           const common::RaggedChunkEntry* ragged_entries, int dev, cudaStream_t stream) {
    constexpr int kSmem = static_cast<int>(sizeof(KdaRecurrenceShared<DV, Stages>));
    constexpr int kThr  = (DV / 8 + 1) * 32;
    constexpr auto fn = &kda_chunk_recurrence_kernel<DV, Stages, Ragged, StateT>;
    common::prepare_shared<kSmem, fn>(dev);
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(kThr), static_cast<std::size_t>(kSmem), stream}, fn, args, kda_ws, win_begin,
        win_count, win_idx, carry_base, cu_seqlens, ragged_header, ragged_entries));
}

template <bool Ragged>
void dispatch_kda_recurrence(int value_tile, int stages, dim3 grid, const KdaKernelArgs& args,
                             const KdaChunk* kda_ws, std::int32_t win_begin, std::int32_t win_count,
                             std::int32_t win_idx, float* carry_base,
                             const std::int32_t* cu_seqlens,
                             const common::RaggedChunkHeader* ragged_header,
                             const common::RaggedChunkEntry* ragged_entries, int dev, cudaStream_t stream) {
    const auto d_state = [&]<int DV, int St>() {
        if (args.state_dtype == DType::BF16) {
            launch_kda_rec_kernel<DV, St, Ragged, __nv_bfloat16>(
                grid, args, kda_ws, win_begin, win_count, win_idx, carry_base, cu_seqlens,
                ragged_header, ragged_entries, dev, stream);
        } else {
            launch_kda_rec_kernel<DV, St, Ragged, float>(
                grid, args, kda_ws, win_begin, win_count, win_idx, carry_base, cu_seqlens,
                ragged_header, ragged_entries, dev, stream);
        }
    };
    const auto d_tile = [&]<int St>() {
        switch (value_tile) {
        case 64: d_state.template operator()<64, St>(); return;
        case 32: d_state.template operator()<32, St>(); return;
        case 16: d_state.template operator()<16, St>(); return;
        default: d_state.template operator()<8, St>(); return;
        }
    };
    if constexpr (!Ragged) {
        if (value_tile == 32 && win_count <= 2) {
            d_state.template operator()<32, 2>();
            return;
        }
    }
    if (stages <= 3) d_tile.template operator()<3>();
    else d_tile.template operator()<4>();
}

} // namespace

void launch_kda_chunked_single(const KdaKernelArgs& args,
                               const common::LinearChunkWorkspacePlan& ws_plan, MemorySpan scratch,
                               const TargetPolicy& policy, cudaStream_t stream) {
    auto* kda_ws = reinterpret_cast<KdaChunk*>(ws_plan.control_packets.bind(scratch).data);
    float* carry = ws_plan.carry_slots > 0
                       ? reinterpret_cast<float*>(ws_plan.fp32_carry.bind(scratch).data)
                       : nullptr;

    const int total_chunks = (args.width + kChunkSize - 1) / kChunkSize;
    const int value_tile =
        common::select_register_chunk_value_tile(args.value_heads, 1, policy.hw.sm_count, true);
    const dim3 rec_grid(static_cast<unsigned>(args.value_heads * (kHeadDim / value_tile)));

    int win_idx = 0;
    for (int win_begin = 0; win_begin < total_chunks; win_begin += ws_plan.window_chunks, ++win_idx) {
        const int win_count = std::min(ws_plan.window_chunks, total_chunks - win_begin);
        launch_kda_chunk_prepare_internal(args, kda_ws, win_begin, win_count, false, nullptr,
                                          nullptr, nullptr, stream);
        const int eff_stages = (value_tile <= 32) ? 3 : policy.kda_chunk_stages;
        dispatch_kda_recurrence<false>(value_tile, eff_stages, rec_grid, args, kda_ws,
                                       win_begin, win_count, win_idx, carry, nullptr, nullptr,
                                       nullptr, scratch.device_id, stream);
    }
}

void launch_kda_chunked_ragged(const KdaKernelArgs& args, const std::int32_t* cu_seqlens,
                               const common::LinearChunkWorkspacePlan& ws_plan, MemorySpan scratch,
                               const TargetPolicy& policy, cudaStream_t stream) {
    auto* kda_ws = reinterpret_cast<KdaChunk*>(ws_plan.control_packets.bind(scratch).data);
    float* carry = ws_plan.carry_slots > 0
                       ? reinterpret_cast<float*>(ws_plan.fp32_carry.bind(scratch).data)
                       : nullptr;
    auto* header =
        reinterpret_cast<common::RaggedChunkHeader*>(ws_plan.ragged_header.bind(scratch).data);
    auto* short_segs =
        reinterpret_cast<std::int32_t*>(ws_plan.short_segments.bind(scratch).data);
    auto* entries =
        reinterpret_cast<common::RaggedChunkEntry*>(ws_plan.chunked_entries.bind(scratch).data);

    launch_kda_build_ragged_index(cu_seqlens, args.batch, policy.kda_chunk.first_chunked_tokens,
                                  header, short_segs, entries, stream);

    launch_kda_recurrent_ragged_short(args, cu_seqlens, header, short_segs, args.batch, policy,
                                      stream);

    const int max_chunks = ws_plan.max_chunks;
    const int value_tile = common::select_register_chunk_value_tile(
        args.value_heads, std::min(args.batch, max_chunks), policy.hw.sm_count, true);
    const unsigned seg_grid =
        static_cast<unsigned>(std::min({args.batch, ws_plan.window_chunks, 65535}));
    const dim3 rec_grid(static_cast<unsigned>(args.value_heads * (kHeadDim / value_tile)), seg_grid);

    int win_idx = 0;
    for (int win_begin = 0; win_begin < max_chunks; win_begin += ws_plan.window_chunks, ++win_idx) {
        const int win_count = std::min(ws_plan.window_chunks, max_chunks - win_begin);
        launch_kda_chunk_prepare_internal(args, kda_ws, win_begin, win_count, true, cu_seqlens,
                                          header, entries, stream);
        const int eff_stages = (value_tile <= 32) ? 3 : policy.kda_chunk_stages;
        dispatch_kda_recurrence<true>(value_tile, eff_stages, rec_grid, args, kda_ws,
                                      win_begin, win_count, win_idx, carry, cu_seqlens, header,
                                      entries, scratch.device_id, stream);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
