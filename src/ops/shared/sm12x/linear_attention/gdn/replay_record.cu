#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/gdn/launch.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

template <int BlockDv, int Cap>
struct alignas(16) GdnRecordWindow {
    __nv_bfloat16 key[Cap][128];
    __nv_bfloat16 query[Cap][128];
    __nv_bfloat16 value[Cap][BlockDv];
    float gate[Cap];
    float beta[Cap];
};

template <class StateT>
__device__ __forceinline__ void load_state_16lane_rec(float (&dst)[8], const StateT* row_ptr,
                                                      int slane) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        load_state_8_pol<StateLoadPolicy::NoAllocL1>(dst, row_ptr + slane * 8);
    } else {
        float a[4], b[4];
        load_state_4<StateLoadPolicy::NoAllocL1>(a, row_ptr + slane * 4);
        load_state_4<StateLoadPolicy::NoAllocL1>(b, row_ptr + slane * 4 + 64);
        dst[0] = a[0]; dst[1] = a[1]; dst[2] = a[2]; dst[3] = a[3];
        dst[4] = b[0]; dst[5] = b[1]; dst[6] = b[2]; dst[7] = b[3];
    }
}

template <class StateT, bool StreamingRec>
__device__ __forceinline__ void
load_key_and_record_16lane(float (&key)[8], const __nv_bfloat16* sm_row, __nv_bfloat16* key_rec_row,
                           bool write_key, int slane) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        const uint4 bits = load_bf16_8(key, sm_row + slane * 8);
        if (write_key) {
            if constexpr (StreamingRec) store_uint4_streaming(key_rec_row + slane * 8, bits);
            else common::store_vec(key_rec_row + slane * 8, bits);
        }
    } else {
        float a[4], b[4];
        const uint2 b0 = load_bf16_4(a, sm_row + slane * 4);
        const uint2 b1 = load_bf16_4(b, sm_row + slane * 4 + 64);
        key[0] = a[0]; key[1] = a[1]; key[2] = a[2]; key[3] = a[3];
        key[4] = b[0]; key[5] = b[1]; key[6] = b[2]; key[7] = b[3];
        if (write_key) {
            common::store_vec(key_rec_row + slane * 4, b0);
            common::store_vec(key_rec_row + slane * 4 + 64, b1);
        }
    }
}

template <class StateT>
__device__ __forceinline__ void load_query_16lane_rec(float (&q)[8], const __nv_bfloat16* sm_row,
                                                      int slane) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        load_bf16_8(q, sm_row + slane * 8);
    } else {
        float a[4], b[4];
        load_bf16_4(a, sm_row + slane * 4);
        load_bf16_4(b, sm_row + slane * 4 + 64);
        q[0] = a[0]; q[1] = a[1]; q[2] = a[2]; q[3] = a[3];
        q[4] = b[0]; q[5] = b[1]; q[6] = b[2]; q[7] = b[3];
    }
}

template <int Warps, int RowsPerSub, int WinCap, bool Normalize, bool StreamingRec, bool GrpGrid,
          class StateT>
__global__ __launch_bounds__(Warps * 32, 2) void gdn_replay_record_kernel(
    const __grid_constant__ GdnKernelArgs args, __nv_bfloat16* __restrict__ key_record,
    float* __restrict__ delta_record, float* __restrict__ alpha_record,
    common::FastDivisorU31 div_arg, int batch_begin) {
    constexpr int kBlockDv = Warps * 2 * RowsPerSub;
    constexpr int kTiles   = 128 / kBlockDv;
    constexpr int kThreads = Warps * 32;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int sub    = lane >> 4;
    const int slane  = lane & 15;

    const int group = args.value_heads / args.qk_heads;
    int head = 0, qh = 0, g_idx = 0, tile = 0, b = 0;
    if constexpr (GrpGrid) {
        g_idx        = static_cast<int>(blockIdx.x) / kTiles;
        tile         = static_cast<int>(blockIdx.x) % kTiles;
        const int by = static_cast<int>(blockIdx.y);
        b            = batch_begin + static_cast<int>(div_arg.divide(by));
        qh           = by - (b - batch_begin) * args.qk_heads;
        head         = qh * group + g_idx;
    } else {
        head  = static_cast<int>(blockIdx.x);
        b     = batch_begin + static_cast<int>(blockIdx.y);
        tile  = static_cast<int>(blockIdx.z);
        qh    = static_cast<int>(div_arg.divide(head));
        g_idx = head - qh * group;
    }
    const int dv_tile_base = tile * kBlockDv;
    const int warp_dv_base = dv_tile_base + warp * (2 * RowsPerSub);
    const int dv_row       = warp_dv_base + sub * RowsPerSub;

    const int valid          = args.valid_columns ? args.valid_columns[b] : args.width;
    const std::int64_t col0  = static_cast<std::int64_t>(b) * args.width;
    auto* out_p              = static_cast<__nv_bfloat16*>(args.out);
    if (valid <= 0) {
        for (int t = 0; t < args.width; ++t) {
            const std::int64_t vo = ((col0 + t) * args.value_heads + head) * 128;
            if (lane == 0) {
                if constexpr (RowsPerSub == 1)
                    common::store_vec(out_p + vo + warp_dv_base, std::uint32_t{0});
                else
                    common::store_vec(out_p + vo + warp_dv_base, uint2{0, 0});
            }
        }
        return;
    }

    __shared__ GdnRecordWindow<kBlockDv, WinCap> sm;

    const auto* q_p  = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p  = static_cast<const __nv_bfloat16*>(args.k);
    const auto* v_p  = static_cast<const __nv_bfloat16*>(args.v);

    // Prefetch first token window via cp.async overlapped with 128-bit State load!
    const int first_win = min(valid, WinCap);
    for (int i = tid; i < first_win * 16; i += kThreads) {
        const int t  = i >> 4;
        const int c8 = (i & 15) << 3;
        const std::int64_t qo = ((col0 + t) * args.qk_heads + qh) * 128 + c8;
        common::cp_async<16, Cache::ca>(&sm.key[t][c8], k_p + qo);
        common::cp_async<16, Cache::ca>(&sm.query[t][c8], q_p + qo);
    }
    constexpr int kValVecs = kBlockDv / 8;
    for (int i = tid; i < first_win * kValVecs; i += kThreads) {
        const int t  = i / kValVecs;
        const int c8 = (i % kValVecs) << 3;
        const std::int64_t vo = ((col0 + t) * args.value_heads + head) * 128 + dv_tile_base + c8;
        common::cp_async<16, Cache::ca>(&sm.value[t][c8], v_p + vo);
    }
    if (tid < first_win) {
        const std::int64_t go = (col0 + tid) * args.value_heads + head;
        sm.gate[tid]          = args.g[go];
        sm.beta[tid]          = args.beta[go];
    }
    common::cp_commit();

    // Load read-only initial state S0 in parallel with cp.async (coalesced 128B for FP32 & BF16!)
    const std::int64_t soff = args.src_offsets[b];
    const bool valid_src    = is_valid_state_offset(soff);
    float state[RowsPerSub][8];
    if (valid_src) {
        const auto* st = reinterpret_cast<const StateT*>(
                             static_cast<const std::byte*>(args.state_in) + soff) +
                         static_cast<std::int64_t>(head) * 128 * 128;
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            load_state_16lane_rec(state[r], st + (dv_row + r) * 128, slane);
        }
    } else {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
#pragma unroll
            for (int c = 0; c < 8; ++c) { state[r][c] = 0.0F; }
        }
    }

    const bool write_key   = (tile == 0 && g_idx == 0 && warp == 0 && sub == 0);
    const bool write_alpha = (tile == 0 && tid == 0);

    for (int t_base = 0; t_base < valid; t_base += WinCap) {
        const int win_len = min(WinCap, valid - t_base);
        if (t_base > 0) {
            for (int i = tid; i < win_len * 16; i += kThreads) {
                const int t  = i >> 4;
                const int c8 = (i & 15) << 3;
                const std::int64_t qo = ((col0 + t_base + t) * args.qk_heads + qh) * 128 + c8;
                common::cp_async<16, Cache::ca>(&sm.key[t][c8], k_p + qo);
                common::cp_async<16, Cache::ca>(&sm.query[t][c8], q_p + qo);
            }
            for (int i = tid; i < win_len * kValVecs; i += kThreads) {
                const int t  = i / kValVecs;
                const int c8 = (i % kValVecs) << 3;
                const std::int64_t vo =
                    ((col0 + t_base + t) * args.value_heads + head) * 128 + dv_tile_base + c8;
                common::cp_async<16, Cache::ca>(&sm.value[t][c8], v_p + vo);
            }
            if (tid < win_len) {
                const std::int64_t go = (col0 + t_base + tid) * args.value_heads + head;
                sm.gate[tid]          = args.g[go];
                sm.beta[tid]          = args.beta[go];
            }
            common::cp_commit();
        }
        common::cp_wait<0>();
        __syncthreads();

        for (int t = 0; t < win_len; ++t) {
            const std::int64_t tc = col0 + t_base + t;
            const std::int64_t vo = (tc * args.value_heads + head) * 128;
            const std::int64_t qo = (tc * args.qk_heads + qh) * 128;

            float key[8];
            load_key_and_record_16lane<StateT, StreamingRec>(key, sm.key[t], key_record + qo,
                                                             write_key, slane);
            if constexpr (Normalize) {
                float sum = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) { sum = fmaf(key[c], key[c], sum); }
                sum             = common::warp_sum<16>(sum);
                const float inv = rsqrtf(sum + common::kLinearQkL2NormEps);
#pragma unroll
                for (int c = 0; c < 8; ++c) { key[c] *= inv; }
            }

            const float alpha = expf(sm.gate[t]);
            const float bv    = sm.beta[t];
            if (write_alpha) { alpha_record[tc * args.value_heads + head] = alpha; }

            float deltas[RowsPerSub];
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                const float val = __bfloat162float(sm.value[t][dv_row - dv_tile_base + r]);
                float dot       = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) { dot = fmaf(state[r][c], key[c], dot); }
                dot       = common::warp_sum<16>(dot);
                deltas[r] = bv * (val - alpha * dot);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    state[r][c] = fmaf(deltas[r], key[c], alpha * state[r][c]);
                }
            }

            // Coalesced write of delta_record (cached when L2-resident, streaming otherwise)
            if constexpr (RowsPerSub == 1) {
                const float d_hi = __shfl_xor_sync(common::kFullWarpMask, deltas[0], 16);
                if (lane == 0) {
                    common::store_vec(delta_record + vo + warp_dv_base, make_float2(deltas[0], d_hi));
                }
            } else {
                const float d2 = __shfl_xor_sync(common::kFullWarpMask, deltas[0], 16);
                const float d3 = __shfl_xor_sync(common::kFullWarpMask, deltas[1], 16);
                if (lane == 0) {
                    const float4 dv = make_float4(deltas[0], deltas[1], d2, d3);
                    if constexpr (StreamingRec)
                        store_float4_streaming(delta_record + vo + warp_dv_base, dv);
                    else
                        common::store_vec(delta_record + vo + warp_dv_base, dv);
                }
            }

            float query[8];
            load_query_16lane_rec<StateT>(query, sm.query[t], slane);
            if constexpr (Normalize) {
                float sum = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) { sum = fmaf(query[c], query[c], sum); }
                sum             = common::warp_sum<16>(sum);
                const float inv = rsqrtf(sum + common::kLinearQkL2NormEps);
#pragma unroll
                for (int c = 0; c < 8; ++c) { query[c] *= inv; }
            }

            float o_vals[RowsPerSub];
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                float dot = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) { dot = fmaf(state[r][c], query[c], dot); }
                o_vals[r] = common::warp_sum<16>(dot);
            }
            if constexpr (RowsPerSub == 1) {
                const float o_hi = __shfl_xor_sync(common::kFullWarpMask, o_vals[0], 16);
                if (lane == 0) {
                    common::store_vec(out_p + vo + warp_dv_base,
                                      __floats2bfloat162_rn(o_vals[0] * args.scale,
                                                            o_hi * args.scale));
                }
            } else {
                const std::uint32_t p0 =
                    common::pack_bf16x2(o_vals[0] * args.scale, o_vals[1] * args.scale);
                const std::uint32_t p1 = __shfl_xor_sync(common::kFullWarpMask, p0, 16);
                if (lane == 0) { common::store_vec(out_p + vo + warp_dv_base, uint2{p0, p1}); }
            }
        }
        if (t_base + WinCap < valid) { __syncthreads(); }
    }

    for (int t = valid; t < args.width; ++t) {
        const std::int64_t vo = ((col0 + t) * args.value_heads + head) * 128;
        if (lane == 0) {
            if constexpr (RowsPerSub == 1)
                common::store_vec(out_p + vo + warp_dv_base, std::uint32_t{0});
            else
                common::store_vec(out_p + vo + warp_dv_base, uint2{0, 0});
        }
    }
}

} // namespace

void launch_gdn_replay_record(const GdnKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, const TargetPolicy& policy,
                              cudaStream_t stream) {
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * args.batch;
    const bool narrow = (total_heads * 8 < static_cast<std::int64_t>(policy.hw.sm_count) * 3);
    const auto qk_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(args.qk_heads));
    const int group   = args.value_heads / args.qk_heads;
    const auto group_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
    const std::size_t rec_bytes =
        static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(args.width) * 128ULL * 4ULL;
    const bool streaming_rec = (rec_bytes > policy.hw.l2_bytes / 2ULL);
    const bool use_grp_grid  = !(policy.hw.sm_count <= 64 && args.batch < 16);

    const auto submit = [&]<int Warps, int RowsPerSub, int WinCap, bool Norm, bool StreamRec,
                            bool GrpGrid, class StateT>() {
        constexpr int kTiles = 128 / (Warps * 2 * RowsPerSub);
        if constexpr (GrpGrid) {
            const int max_b_per_step = std::max(1, 65535 / args.qk_heads);
            for (int b0 = 0; b0 < args.batch; b0 += max_b_per_step) {
                const int nb = std::min(max_b_per_step, args.batch - b0);
                const dim3 grid(static_cast<unsigned>(group * kTiles),
                                static_cast<unsigned>(nb * args.qk_heads));
                gdn_replay_record_kernel<Warps, RowsPerSub, WinCap, Norm, StreamRec, true, StateT>
                    <<<grid, Warps * 32, 0, stream>>>(
                        args, static_cast<__nv_bfloat16*>(key_record), delta_record, alpha_record,
                        qk_div, b0);
            }
        } else {
            for (int b0 = 0; b0 < args.batch; b0 += 65535) {
                const int nb = std::min(65535, args.batch - b0);
                const dim3 grid(static_cast<unsigned>(args.value_heads), static_cast<unsigned>(nb),
                                static_cast<unsigned>(kTiles));
                gdn_replay_record_kernel<Warps, RowsPerSub, WinCap, Norm, StreamRec, false, StateT>
                    <<<grid, Warps * 32, 0, stream>>>(
                        args, static_cast<__nv_bfloat16*>(key_record), delta_record, alpha_record,
                        group_div, b0);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    };
    const auto d_state = [&]<int W, int R, int C, bool N, bool S, bool G>() {
        if (args.state_dtype == DType::BF16)
            submit.template operator()<W, R, C, N, S, G, __nv_bfloat16>();
        else
            submit.template operator()<W, R, C, N, S, G, float>();
    };
    const auto d_grid = [&]<int W, int R, int C, bool N, bool S>() {
        if (use_grp_grid) d_state.template operator()<W, R, C, N, S, true>();
        else d_state.template operator()<W, R, C, N, S, false>();
    };
    const auto d_stream = [&]<int W, int R, int C, bool N>() {
        if (streaming_rec) d_grid.template operator()<W, R, C, N, true>();
        else d_grid.template operator()<W, R, C, N, false>();
    };
    const auto d_norm = [&]<int W, int R, int C>() {
        if (args.normalize_qk) d_stream.template operator()<W, R, C, true>();
        else d_stream.template operator()<W, R, C, false>();
    };
    const auto d_cap = [&]<int W, int R>() {
        if (args.width <= 4) d_norm.template operator()<W, R, 4>();
        else if (args.width <= 8) d_norm.template operator()<W, R, 8>();
        else d_norm.template operator()<W, R, 16>();
    };
    if (narrow) d_cap.template operator()<4, 1>();
    else d_cap.template operator()<4, 2>();
}

} // namespace ninfer::ops::sm12x::linear_attn
