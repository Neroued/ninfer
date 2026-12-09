#include "ops/shared/sm12x/linear_attention/gdn/launch.h"
#include "ninfer/core/pdl.cuh"
#include "ops/common/numeric/math.h"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/sm12x/linear_attention/core/ragged_index.cuh"
#include "ops/shared/sm12x/linear_attention/core/register_chunked.cuh"
#include "ops/shared/sm12x/linear_attention/core/state_io.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <atomic>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {

// Forward declaration from chunked_prepare.cu (same archive)
void launch_gdn_chunk_prepare_internal(const GdnKernelArgs& args, chunked::GdnQkChunk* qk_ws,
                                       chunked::GdnControlChunk* ctrl_ws,
                                       std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
                                       bool ragged, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* ragged_header,
                                       const common::RaggedChunkEntry* ragged_entries,
                                       cudaStream_t stream);

namespace {

using chunked::GdnControlChunk;
using chunked::GdnQkChunk;
using chunked::GdnRecurrenceShared;
using chunked::GdnStage;
using chunked::kChunkSize;
using chunked::kHeadDim;

template <int DV>
__device__ __forceinline__ void load_gdn_stage_tma(GdnStage<DV>& stage, std::uint64_t* full_bar,
                                                   const GdnQkChunk* qk_pkt,
                                                   const GdnControlChunk* ctrl_pkt,
                                                   const __nv_bfloat16* v_seg_base, int value_heads,
                                                   int seg_valid_tokens, int head, int value_start,
                                                   int seg_chunk, int lane) {
    constexpr std::uint32_t kPktBytes =
        static_cast<std::uint32_t>(sizeof(GdnQkChunk) + sizeof(GdnControlChunk));
    // 1. Issue ONLY 2 contiguous 1D TMA bulk copies (Qk + Control) from lane 0.
    if (lane == 0) {
        chunked::tma_load_1d(&stage.qk, qk_pkt, static_cast<std::uint32_t>(sizeof(GdnQkChunk)),
                             full_bar);
        chunked::tma_load_1d(&stage.control, ctrl_pkt,
                             static_cast<std::uint32_t>(sizeof(GdnControlChunk)), full_bar);
    }
    // 2. Simultaneously load stage.value across ALL 32 producer threads (1..4 uint4/thread),
    //    completely overlapped with the TMA transfer and strictly ordered before mbarrier arrive.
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

// Unified Warp-Specialized Register-Direct GDN Chunk Recurrence (Single-Seq & Pure-Device Ragged):
//   - Consumer Warps [0..DV/8) + Producer Warp (DV/8)
//   - Direct multi-thread mbarrier arrivals (0 racecheck hazards!)
//   - Coalesced 128-bit SMEM-transposed State load/store reusing sm.stage[0] (0 extra SMEM!)
//   - Supports FP32 carry buffers for multi-window BF16 sequences (zero extra quantization loss!)
template <int DV, int Stages, bool Ragged, class StateT>
__global__ __launch_bounds__((DV / 8 + 1) * 32, (DV >= 64 ? 1 : 2))
void gdn_chunk_recurrence_kernel(
    const __grid_constant__ GdnKernelArgs args, const GdnQkChunk* __restrict__ qk_ws,
    const GdnControlChunk* __restrict__ ctrl_ws, std::int32_t win_chunk_begin,
    std::int32_t win_chunk_count, std::int32_t win_idx, float* __restrict__ carry_base,
    const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* __restrict__ ragged_header,
    const common::RaggedChunkEntry* __restrict__ ragged_entries) {
    pdl::wait_for_dependencies();

    constexpr int kConsumers = DV / 8;
    constexpr int kThreads   = (kConsumers + 1) * 32;
    constexpr int kStripes   = kHeadDim / DV;

    extern __shared__ __align__(256) unsigned char sm_raw[];
    auto& sm = *reinterpret_cast<GdnRecurrenceShared<DV, Stages>*>(sm_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int head        = static_cast<int>(blockIdx.x) / kStripes;
    const int value_start = (static_cast<int>(blockIdx.x) % kStripes) * DV;
    const int group       = args.value_heads / args.qk_heads;
    const int qh          = head / group;
    const std::int64_t head_elems = static_cast<std::int64_t>(head) * kHeadDim * kHeadDim;
    const std::int64_t state_slot_elems =
        static_cast<std::int64_t>(args.value_heads) * kHeadDim * kHeadDim;

    int num_items = 1;
    if constexpr (Ragged) {
        num_items = ragged_header->num_chunked;
        if (num_items <= 0 || win_chunk_begin >= ragged_header->total_chunks) { return; }
    }

    const int win_chunk_end = win_chunk_begin + win_chunk_count;

    for (int item = (Ragged ? static_cast<int>(blockIdx.y) : 0); item < num_items;
         item += (Ragged ? static_cast<int>(gridDim.y) : 1)) {
        int seg_token_begin = 0;
        int seg_len         = args.width;
        int seg_first_chunk = 0;
        int seg_end_chunk   = (args.width + kChunkSize - 1) / kChunkSize;
        int seg_id          = 0;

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

        // 1. Coalesced 128-bit SMEM-transposed state load (reusing sm.stage[0] before mbarrier init!)
        float state[8][4];
        auto* sm_tile = reinterpret_cast<float*>(&sm.stage[0]);
        if (carry_in) {
            const int carry_slot = Ragged ? (win_idx & 1) : 0;
            const float* c_ptr   = carry_base + carry_slot * state_slot_elems + head_elems;
            load_state_mma_coalesced<DV, kThreads>(state, c_ptr, true, value_start, warp, lane, tid,
                                                   sm_tile);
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
                load_state_mma_coalesced<DV, kThreads>(state, src_ptr, valid_src, value_start, warp,
                                                       lane, tid, sm_tile);
            } else {
                const bool valid_src = (args.state_in != nullptr);
                const auto* src_ptr =
                    valid_src ? (static_cast<const StateT*>(args.state_in) + head_elems) : nullptr;
                load_state_mma_coalesced<DV, kThreads>(state, src_ptr, valid_src, value_start, warp,
                                                       lane, tid, sm_tile);
            }
        } else {
            // Multi-window FP32 carry lives directly in external state_out!
            const StateT* src_ptr = nullptr;
            if constexpr (Ragged) {
                src_ptr = reinterpret_cast<const StateT*>(
                              static_cast<const std::byte*>(args.state_out) +
                              args.dst_offsets[seg_id]) +
                          head_elems;
            } else {
                src_ptr = static_cast<const StateT*>(args.state_out) + head_elems;
            }
            load_state_mma_coalesced<DV, kThreads>(state, src_ptr, true, value_start, warp, lane,
                                                   tid, sm_tile);
        }

        // 2. Initialize mbarriers with full multi-thread counts (0 racecheck hazards!)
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

        const GdnQkChunk* qk_base =
            qk_ws + static_cast<std::int64_t>(qh) * win_chunk_count + (c_begin - win_chunk_begin);
        const GdnControlChunk* ctrl_base =
            ctrl_ws + static_cast<std::int64_t>(head) * win_chunk_count +
            (c_begin - win_chunk_begin);
        const int seg_chunk_offset = c_begin - seg_first_chunk;

        // 3. Warp-Specialized Producer / Consumer pipeline
        if (warp == kConsumers) {
            for (int ch = 0; ch < num_chunks; ++ch) {
                const int slot = ch % Stages;
                if (ch >= Stages) {
                    common::cta_mbarrier_wait(&sm.empty[slot], ((ch / Stages) - 1) & 1);
                }
                load_gdn_stage_tma<DV>(sm.stage[slot], &sm.full[slot], qk_base + ch, ctrl_base + ch,
                                       v_seg, args.value_heads, seg_len, head, value_start,
                                       seg_chunk_offset + ch, lane);
            }
        } else {
            for (int ch = 0; ch < num_chunks; ++ch) {
                const int slot = ch % Stages;
                common::cta_mbarrier_wait(&sm.full[slot], (ch / Stages) & 1);
                chunked::gdn_consume_chunk<DV>(state, &sm.stage[slot], out_seg, args.value_heads,
                                               seg_len, args.scale, seg_chunk_offset + ch, head,
                                               value_start, warp, lane);
                common::cta_mbarrier_arrive(&sm.empty[slot]);
            }
        }

        // Wait for both producer and consumers before reusing sm.stage[0] for coalesced store!
        __syncthreads();

        // 4. Coalesced 128-bit SMEM-transposed state store
        if (carry_out) {
            const int carry_slot = Ragged ? ((win_idx + 1) & 1) : 0;
            float* c_ptr         = carry_base + carry_slot * state_slot_elems + head_elems;
            store_state_mma_coalesced<DV, kThreads, false>(state, c_ptr, value_start, warp, lane,
                                                           tid, sm_tile);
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
            store_state_mma_coalesced<DV, kThreads, Ragged>(state, dst_ptr, value_start, warp, lane,
                                                            tid, sm_tile);
        }
    }
}

template <int SharedBytes>
void opt_in_smem_once(const void* kernel, std::atomic<std::uint64_t>& mask_atom) {
    if constexpr (SharedBytes > 48 * 1024) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        const std::uint64_t bit = (device >= 0 && device < 64) ? (std::uint64_t{1} << device) : 0;
        if ((mask_atom.load(std::memory_order_acquire) & bit) == 0) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            SharedBytes));
            if (bit) { mask_atom.fetch_or(bit, std::memory_order_release); }
        }
    }
}

template <int DV, int Stages, bool Ragged, class StateT>
void launch_gdn_rec_kernel(dim3 grid, const GdnKernelArgs& args, const GdnQkChunk* qk_ws,
                           const GdnControlChunk* ctrl_ws, std::int32_t win_begin,
                           std::int32_t win_count, std::int32_t win_idx, float* carry_base,
                           const std::int32_t* cu_seqlens,
                           const common::RaggedChunkHeader* ragged_header,
                           const common::RaggedChunkEntry* ragged_entries, cudaStream_t stream) {
    constexpr int kSmem    = static_cast<int>(sizeof(GdnRecurrenceShared<DV, Stages>));
    constexpr int kThreads = (DV / 8 + 1) * 32;
    static std::atomic<std::uint64_t> configured{0};
    auto* fn = &gdn_chunk_recurrence_kernel<DV, Stages, Ragged, StateT>;
    opt_in_smem_once<kSmem>(reinterpret_cast<const void*>(fn), configured);
    CUDA_CHECK(pdl::launch_dependent({grid, dim3(kThreads), kSmem, stream}, fn, args, qk_ws,
                                     ctrl_ws, win_begin, win_count, win_idx, carry_base, cu_seqlens,
                                     ragged_header, ragged_entries));
}

template <bool Ragged>
void dispatch_gdn_recurrence(int value_tile, int stages, dim3 grid, const GdnKernelArgs& args,
                             const GdnQkChunk* qk_ws, const GdnControlChunk* ctrl_ws,
                             std::int32_t win_begin, std::int32_t win_count, std::int32_t win_idx,
                             float* carry_base, const std::int32_t* cu_seqlens,
                             const common::RaggedChunkHeader* ragged_header,
                             const common::RaggedChunkEntry* ragged_entries, cudaStream_t stream) {
    const auto d_state = [&]<int DV, int St>() {
        if (args.state_dtype == DType::BF16) {
            launch_gdn_rec_kernel<DV, St, Ragged, __nv_bfloat16>(
                grid, args, qk_ws, ctrl_ws, win_begin, win_count, win_idx, carry_base, cu_seqlens,
                ragged_header, ragged_entries, stream);
        } else {
            launch_gdn_rec_kernel<DV, St, Ragged, float>(
                grid, args, qk_ws, ctrl_ws, win_begin, win_count, win_idx, carry_base, cu_seqlens,
                ragged_header, ragged_entries, stream);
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
    if (stages <= 3) d_tile.template operator()<3>();
    else d_tile.template operator()<4>();
}

} // namespace

void launch_gdn_chunked_single(const GdnKernelArgs& args,
                               const common::LinearChunkWorkspacePlan& ws_plan, MemorySpan scratch,
                               const TargetPolicy& policy, cudaStream_t stream) {
    auto* qk_ws   = reinterpret_cast<GdnQkChunk*>(ws_plan.qk_packets.bind(scratch).data);
    auto* ctrl_ws = reinterpret_cast<GdnControlChunk*>(ws_plan.control_packets.bind(scratch).data);
    float* carry = ws_plan.carry_slots > 0
                       ? reinterpret_cast<float*>(ws_plan.fp32_carry.bind(scratch).data)
                       : nullptr;

    const int total_chunks = (args.width + kChunkSize - 1) / kChunkSize;
    const int value_tile =
        common::select_register_chunk_value_tile(args.value_heads, 1, policy.hw.sm_count, false);
    const dim3 rec_grid(static_cast<unsigned>(args.value_heads * (kHeadDim / value_tile)));

    int win_idx = 0;
    for (int win_begin = 0; win_begin < total_chunks; win_begin += ws_plan.window_chunks, ++win_idx) {
        const int win_count = std::min(ws_plan.window_chunks, total_chunks - win_begin);
        launch_gdn_chunk_prepare_internal(args, qk_ws, ctrl_ws, win_begin, win_count, false,
                                          nullptr, nullptr, nullptr, stream);
        dispatch_gdn_recurrence<false>(value_tile, policy.chunk_stages, rec_grid, args, qk_ws,
                                       ctrl_ws, win_begin, win_count, win_idx, carry, nullptr,
                                       nullptr, nullptr, stream);
    }
}

void launch_gdn_chunked_ragged(const GdnKernelArgs& args, const std::int32_t* cu_seqlens,
                               const common::LinearChunkWorkspacePlan& ws_plan, MemorySpan scratch,
                               const TargetPolicy& policy, cudaStream_t stream) {
    auto* qk_ws   = reinterpret_cast<GdnQkChunk*>(ws_plan.qk_packets.bind(scratch).data);
    auto* ctrl_ws = reinterpret_cast<GdnControlChunk*>(ws_plan.control_packets.bind(scratch).data);
    float* carry = ws_plan.carry_slots > 0
                       ? reinterpret_cast<float*>(ws_plan.fp32_carry.bind(scratch).data)
                       : nullptr;
    auto* header =
        reinterpret_cast<common::RaggedChunkHeader*>(ws_plan.ragged_header.bind(scratch).data);
    auto* short_segs =
        reinterpret_cast<std::int32_t*>(ws_plan.short_segments.bind(scratch).data);
    auto* entries =
        reinterpret_cast<common::RaggedChunkEntry*>(ws_plan.chunked_entries.bind(scratch).data);

    // 1. Build pure-Device ragged index (triggers PDL dependents!)
    launch_gdn_build_ragged_index(cu_seqlens, args.batch, policy.gdn_chunk.first_chunked_tokens,
                                  header, short_segs, entries, stream);

    // 2. Run short segments via 16-lane Subgroup recurrent kernel (early-exits if num_short == 0!)
    launch_gdn_recurrent_ragged_short(args, cu_seqlens, header, short_segs, args.batch, policy,
                                      stream);

    // 3. Run L2-resident windowed Register-Direct Chunked Prefill (pure Device bounds!)
    const int max_chunks = ws_plan.max_chunks;
    const int value_tile = common::select_register_chunk_value_tile(
        args.value_heads, std::min(args.batch, max_chunks), policy.hw.sm_count, false);
    const unsigned seg_grid = static_cast<unsigned>(std::min(args.batch, 65535));
    const dim3 rec_grid(static_cast<unsigned>(args.value_heads * (kHeadDim / value_tile)), seg_grid);

    int win_idx = 0;
    for (int win_begin = 0; win_begin < max_chunks; win_begin += ws_plan.window_chunks, ++win_idx) {
        const int win_count = std::min(ws_plan.window_chunks, max_chunks - win_begin);
        launch_gdn_chunk_prepare_internal(args, qk_ws, ctrl_ws, win_begin, win_count, true,
                                          cu_seqlens, header, entries, stream);
        dispatch_gdn_recurrence<true>(value_tile, policy.chunk_stages, rec_grid, args, qk_ws,
                                      ctrl_ws, win_begin, win_count, win_idx, carry, cu_seqlens,
                                      header, entries, stream);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
