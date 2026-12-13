#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/gdn/launch.h"
#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

template <int Lanes, int Cols, bool Normalize>
__device__ __forceinline__ void normalize_qk_pair(float (&k)[Cols], float (&q)[Cols], int slane) {
    if constexpr (Normalize) {
        float ks = 0.0F;
        float qs = 0.0F;
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            ks = fmaf(k[i], k[i], ks);
            qs = fmaf(q[i], q[i], qs);
        }
#pragma unroll
        for (int off = Lanes / 2; off > 0; off >>= 1) {
            ks += __shfl_down_sync(common::kFullWarpMask, ks, off, Lanes);
            qs += __shfl_down_sync(common::kFullWarpMask, qs, off, Lanes);
        }
        float inv_k = (slane == 0) ? rsqrtf(ks + common::kLinearQkL2NormEps) : 0.0F;
        float inv_q = (slane == 0) ? rsqrtf(qs + common::kLinearQkL2NormEps) : 0.0F;
        inv_k       = __shfl_sync(common::kFullWarpMask, inv_k, 0, Lanes);
        inv_q       = __shfl_sync(common::kFullWarpMask, inv_q, 0, Lanes);
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            k[i] *= inv_k;
            q[i] *= inv_q;
        }
    }
}

template <int Lanes, int Cols, bool Normalize>
__device__ __forceinline__ void normalize_qk_lanes(float (&x)[Cols], int slane) {
    if constexpr (Normalize) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < Cols; ++i) { sum = fmaf(x[i], x[i], sum); }
#pragma unroll
        for (int off = Lanes / 2; off > 0; off >>= 1) {
            sum += __shfl_down_sync(common::kFullWarpMask, sum, off, Lanes);
        }
        float inv = (slane == 0) ? rsqrtf(sum + common::kLinearQkL2NormEps) : 0.0F;
        inv       = __shfl_sync(common::kFullWarpMask, inv, 0, Lanes);
#pragma unroll
        for (int i = 0; i < Cols; ++i) { x[i] *= inv; }
    }
}

// ============================================================================
// 1. 32-Lane (Cols=4, 16B LDG.128/STG.128 for FP32)
//    Hoists k, q, v, g, beta ahead of state loads; keeps transition & readout
//    separate so nvcc interleaves all 4 SHFL.BFLY trees in parallel!
// ============================================================================
template <int RowsPerWarp, bool Normalize, bool Streaming, bool SingleToken, class StateT>
__device__ __forceinline__ void run_gdn_seq_32(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, const StateT* src_state, bool valid_src, StateT* dst_state,
    __nv_bfloat16* __restrict__ out, std::int64_t col_base, int valid, int qk_heads,
    int value_heads, int qh, int head, float scale, int lane, int warp_dv_base) {
    constexpr StateLoadPolicy kLoadPol =
        Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
    const int col = lane * 4;

    if constexpr (SingleToken) {
        const std::int64_t qk_o = (col_base * qk_heads + qh) * 128;
        const std::int64_t v_o  = (col_base * value_heads + head) * 128;
        const std::int64_t gb_o = col_base * value_heads + head;

        // Issue ALL DRAM loads (k, q, g, beta, v, state) upfront to overlap HBM latency!
        float key[4];
        float query[4];
        load_bf16_4(key, k + qk_o + col);
        load_bf16_4(query, q + qk_o + col);
        const float g_raw   = g[gb_o];
        const float bv      = beta[gb_o];
        const float v_local = (lane < RowsPerWarp) ? __bfloat162float(v[v_o + warp_dv_base + lane])
                                                   : 0.0F;

        __align__(16) float state[RowsPerWarp][4];
        if (valid_src) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                load_state_4<kLoadPol>(state[r], src_state + (warp_dv_base + r) * 128 + col);
            }
        } else {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) { state[r][c] = 0.0F; }
            }
        }

        // Compute interleaved Q/K L2 norms & uniform expf(g) while state loads are in flight!
        normalize_qk_pair<32, 4, Normalize>(key, query, lane);
        const float alpha = expf(g_raw);

        // Compute all 4 k-dots first -> 4x interleaved SHFL.BFLY ILP!
        float kdots[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 4; ++c) { dot = fmaf(state[r][c], key[c], dot); }
            kdots[r] = common::warp_sum<32>(dot);
        }

        // Update all 4 rows and compute all 4 q-dots -> 4x interleaved SHFL.BFLY ILP!
        float odots[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float val   = __shfl_sync(common::kFullWarpMask, v_local, r);
            const float delta = bv * (val - alpha * kdots[r]);
            float odot        = 0.0F;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float st = fmaf(delta, key[c], alpha * state[r][c]);
                state[r][c]    = st;
                odot           = fmaf(st, query[c], odot);
            }
            odots[r] = odot;
        }
        float o_local = 0.0F;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float d = common::warp_sum<32>(odots[r]);
            if (lane == r) { o_local = d; }
        }
        if (lane < RowsPerWarp) {
            out[v_o + warp_dv_base + lane] = __float2bfloat16_rn(o_local * scale);
        }

#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            store_state_4<Streaming>(dst_state + (warp_dv_base + r) * 128 + col, state[r]);
        }
        return;
    }

    __align__(16) float state[RowsPerWarp][4];
    if (valid_src) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            load_state_4<kLoadPol>(state[r], src_state + (warp_dv_base + r) * 128 + col);
        }
    } else {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) { state[r][c] = 0.0F; }
        }
    }

    for (int t = 0; t < valid; ++t) {
        const std::int64_t tc   = col_base + t;
        const std::int64_t qk_o = (tc * qk_heads + qh) * 128;
        const std::int64_t v_o  = (tc * value_heads + head) * 128;
        const std::int64_t gb_o = tc * value_heads + head;

        float key[4];
        load_bf16_4(key, k + qk_o + col);
        normalize_qk_lanes<32, 4, Normalize>(key, lane);

        float alpha = (lane == 0) ? expf(g[gb_o]) : 0.0F;
        alpha       = __shfl_sync(common::kFullWarpMask, alpha, 0);
        const float bv      = beta[gb_o];
        const float v_local = (lane < RowsPerWarp) ? __bfloat162float(v[v_o + warp_dv_base + lane])
                                                   : 0.0F;

#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 4; ++c) { dot = fmaf(state[r][c], key[c], dot); }
            dot               = common::warp_sum<32>(dot);
            const float val   = __shfl_sync(common::kFullWarpMask, v_local, r);
            const float delta = bv * (val - alpha * dot);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                state[r][c] = fmaf(delta, key[c], alpha * state[r][c]);
            }
        }

        float query[4];
        load_bf16_4(query, q + qk_o + col);
        normalize_qk_lanes<32, 4, Normalize>(query, lane);

        float o_local = 0.0F;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 4; ++c) { dot = fmaf(state[r][c], query[c], dot); }
            dot = common::warp_sum<32>(dot);
            if (lane == r) { o_local = dot; }
        }
        if (lane < RowsPerWarp) {
            out[v_o + warp_dv_base + lane] = __float2bfloat16_rn(o_local * scale);
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        store_state_4<Streaming>(dst_state + (warp_dv_base + r) * 128 + col, state[r]);
    }
}

// Coalesced 8-element state/QK access for 16-lane subgroups:
// - BF16: 16B uint4 at slane*8 (256 contiguous bytes per 16 lanes, zero gaps).
// - FP32: two 16B float4 at slane*4 and slane*4+64 (two 256B contiguous chunks,
//         avoiding the 16B strided gaps of slane*8 + {0,4} on LPDDR5X/GDDR7!).
template <class StateT>
__device__ __forceinline__ void load_bf16_16lane(float (&dst)[8], const __nv_bfloat16* base,
                                                 int slane) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        load_bf16_8(dst, base + slane * 8);
    } else {
        float a[4], b[4];
        load_bf16_4(a, base + slane * 4);
        load_bf16_4(b, base + slane * 4 + 64);
        dst[0] = a[0]; dst[1] = a[1]; dst[2] = a[2]; dst[3] = a[3];
        dst[4] = b[0]; dst[5] = b[1]; dst[6] = b[2]; dst[7] = b[3];
    }
}

template <StateLoadPolicy LoadPol, class StateT>
__device__ __forceinline__ void load_state_16lane(float (&dst)[8], const StateT* row_ptr,
                                                  int slane) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        load_state_8_pol<LoadPol>(dst, row_ptr + slane * 8);
    } else {
        float a[4], b[4];
        load_state_4<LoadPol>(a, row_ptr + slane * 4);
        load_state_4<LoadPol>(b, row_ptr + slane * 4 + 64);
        dst[0] = a[0]; dst[1] = a[1]; dst[2] = a[2]; dst[3] = a[3];
        dst[4] = b[0]; dst[5] = b[1]; dst[6] = b[2]; dst[7] = b[3];
    }
}

template <bool Streaming, class StateT>
__device__ __forceinline__ void store_state_16lane(StateT* row_ptr, const float (&src)[8],
                                                   int slane) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        store_state_8<Streaming>(row_ptr + slane * 8, src);
    } else {
        const float a[4]{src[0], src[1], src[2], src[3]};
        const float b[4]{src[4], src[5], src[6], src[7]};
        store_state_4<Streaming>(row_ptr + slane * 4, a);
        store_state_4<Streaming>(row_ptr + slane * 4 + 64, b);
    }
}

// ============================================================================
// 2. 16-Lane Subgroup (Cols=8, 16B LDG.128/STG.128 for BF16 + optional cp.async
//    SMEM Prefetch for LPDDR5X / Spark!)
// ============================================================================
template <int RowsPerSub, bool Normalize, bool Streaming, bool SingleToken, bool Prefetch,
          class StateT>
__device__ __forceinline__ void run_gdn_seq_16(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, const StateT* src_state, bool valid_src, StateT* dst_state,
    __nv_bfloat16* __restrict__ out, std::int64_t col_base, int valid, int qk_heads,
    int value_heads, int qh, int head, float scale, int tid, int slane, int dv_row,
    int tile_dv_base) {
    constexpr StateLoadPolicy kLoadPol =
        Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
    constexpr int kBlockDv = 4 * 2 * RowsPerSub;

    __shared__ __align__(16) __nv_bfloat16 sm_k[Prefetch ? 128 : 1];
    __shared__ __align__(16) __nv_bfloat16 sm_q[Prefetch ? 128 : 1];
    __shared__ __align__(16) __nv_bfloat16 sm_v[Prefetch ? kBlockDv : 1];
    __shared__ float sm_gb[Prefetch ? 2 : 1];

    if constexpr (SingleToken) {
        const std::int64_t qk_o = (col_base * qk_heads + qh) * 128;
        const std::int64_t v_o  = (col_base * value_heads + head) * 128;
        const std::int64_t gb_o = col_base * value_heads + head;

        float key[8];
        float query[8];
        float g_raw   = 0.0F;
        float bv      = 0.0F;
        float v_local = 0.0F;

        if constexpr (Prefetch) {
            if (tid < 16) {
                common::cp_async<16, Cache::cg>(sm_k + tid * 8, k + qk_o + tid * 8);
                common::cp_async<16, Cache::cg>(sm_q + tid * 8, q + qk_o + tid * 8);
            }
            if (tid < (kBlockDv / 8)) {
                common::cp_async<16, Cache::cg>(sm_v + tid * 8, v + v_o + tile_dv_base + tid * 8);
            }
            if (tid == 0) {
                sm_gb[0] = expf(g[gb_o]);
                sm_gb[1] = beta[gb_o];
            }
            common::cp_commit();
        } else {
            load_bf16_16lane<StateT>(key, k + qk_o, slane);
            load_bf16_16lane<StateT>(query, q + qk_o, slane);
            g_raw   = g[gb_o];
            bv      = beta[gb_o];
            v_local = (slane < RowsPerSub) ? __bfloat162float(v[v_o + dv_row + slane]) : 0.0F;
        }

        __align__(16) float state[RowsPerSub][8];
        if (valid_src) {
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                load_state_16lane<kLoadPol>(state[r], src_state + (dv_row + r) * 128, slane);
            }
        } else {
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
#pragma unroll
                for (int c = 0; c < 8; ++c) { state[r][c] = 0.0F; }
            }
        }

        float alpha = 0.0F;
        if constexpr (Prefetch) {
            common::cp_wait<0>();
            __syncthreads();
            load_bf16_16lane<StateT>(key, sm_k, slane);
            load_bf16_16lane<StateT>(query, sm_q, slane);
            alpha = sm_gb[0];
            bv    = sm_gb[1];
            if (slane < RowsPerSub) {
                v_local = __bfloat162float(sm_v[(dv_row - tile_dv_base) + slane]);
            }
        } else {
            alpha = expf(g_raw);
        }

        normalize_qk_pair<16, 8, Normalize>(key, query, slane);

        float kdots[RowsPerSub];
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { dot = fmaf(state[r][c], key[c], dot); }
            kdots[r] = common::warp_sum<16>(dot);
        }

        float odots[RowsPerSub];
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            const float val   = __shfl_sync(common::kFullWarpMask, v_local, r, 16);
            const float delta = bv * (val - alpha * kdots[r]);
            float odot        = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float st = fmaf(delta, key[c], alpha * state[r][c]);
                state[r][c]    = st;
                odot           = fmaf(st, query[c], odot);
            }
            odots[r] = odot;
        }
        float o_local = 0.0F;
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            const float d = common::warp_sum<16>(odots[r]);
            if (slane == r) { o_local = d; }
        }
        if (slane < RowsPerSub) {
            out[v_o + dv_row + slane] = __float2bfloat16_rn(o_local * scale);
        }

#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            store_state_16lane<Streaming>(dst_state + (dv_row + r) * 128, state[r], slane);
        }
        return;
    }

    __align__(16) float state[RowsPerSub][8];
    if (valid_src) {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            load_state_16lane<kLoadPol>(state[r], src_state + (dv_row + r) * 128, slane);
        }
    } else {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
#pragma unroll
            for (int c = 0; c < 8; ++c) { state[r][c] = 0.0F; }
        }
    }

    for (int t = 0; t < valid; ++t) {
        const std::int64_t tc   = col_base + t;
        const std::int64_t qk_o = (tc * qk_heads + qh) * 128;
        const std::int64_t v_o  = (tc * value_heads + head) * 128;
        const std::int64_t gb_o = tc * value_heads + head;

        float key[8];
        load_bf16_16lane<StateT>(key, k + qk_o, slane);
        normalize_qk_lanes<16, 8, Normalize>(key, slane);

        float alpha = (slane == 0) ? expf(g[gb_o]) : 0.0F;
        alpha       = __shfl_sync(common::kFullWarpMask, alpha, 0, 16);
        const float bv = beta[gb_o];
        const float v_local =
            (slane < RowsPerSub) ? __bfloat162float(v[v_o + dv_row + slane]) : 0.0F;

#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { dot = fmaf(state[r][c], key[c], dot); }
            dot               = common::warp_sum<16>(dot);
            const float val   = __shfl_sync(common::kFullWarpMask, v_local, r, 16);
            const float delta = bv * (val - alpha * dot);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                state[r][c] = fmaf(delta, key[c], alpha * state[r][c]);
            }
        }

        float query[8];
        load_bf16_16lane<StateT>(query, q + qk_o, slane);
        normalize_qk_lanes<16, 8, Normalize>(query, slane);

        float o_local = 0.0F;
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { dot = fmaf(state[r][c], query[c], dot); }
            dot = common::warp_sum<16>(dot);
            if (slane == r) { o_local = dot; }
        }
        if (slane < RowsPerSub) {
            out[v_o + dv_row + slane] = __float2bfloat16_rn(o_local * scale);
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        store_state_16lane<Streaming>(dst_state + (dv_row + r) * 128, state[r], slane);
    }
}

template <int Lanes, int RowsPerSub, bool Batched, bool Normalize, bool Streaming, bool SingleToken,
          bool Prefetch, bool GroupTiles, class StateT>
__global__ __launch_bounds__(128, 2) void gdn_recurrent_kernel(
    const __grid_constant__ GdnKernelArgs args, common::FastDivisorU31 fast_div, int batch_begin) {
    constexpr int kWarps    = 4;
    constexpr int kSubsPerW = 32 / Lanes;
    constexpr int kBlockDv  = kWarps * kSubsPerW * RowsPerSub;
    constexpr int kTiles    = 128 / kBlockDv;

    const int lane  = static_cast<int>(threadIdx.x);
    const int warp  = static_cast<int>(threadIdx.y);
    const int tid   = warp * 32 + lane;
    const int sub   = (Lanes == 16) ? (lane >> 4) : 0;
    const int slane = lane & (Lanes - 1);

    int head = 0;
    int qh   = 0;
    int b    = 0;
    int tile = 0;
    if constexpr (!GroupTiles) {
        head = static_cast<int>(blockIdx.x);
        b    = Batched ? (batch_begin + static_cast<int>(blockIdx.y)) : 0;
        tile = static_cast<int>(blockIdx.z);
        qh   = static_cast<int>(fast_div.divide(static_cast<std::uint32_t>(head)));
    } else {
        const int group = args.value_heads / args.qk_heads;
        const int g_idx = static_cast<int>(blockIdx.x) / kTiles;
        tile            = static_cast<int>(blockIdx.x) % kTiles;
        const int by    = static_cast<int>(blockIdx.y);
        b               = Batched ? (batch_begin + static_cast<int>(fast_div.divide(by))) : 0;
        qh              = Batched ? (by - (b - batch_begin) * args.qk_heads) : by;
        head            = qh * group + g_idx;
    }

    const int tile_dv_base = tile * kBlockDv;
    const int dv_row       = tile_dv_base + (warp * kSubsPerW + sub) * RowsPerSub;

    const std::int64_t col_base =
        SingleToken ? static_cast<std::int64_t>(b) : (static_cast<std::int64_t>(b) * args.width);
    const int valid = (Batched && args.valid_columns) ? args.valid_columns[b]
                                                      : (SingleToken ? 1 : args.width);
    auto* out_p     = static_cast<__nv_bfloat16*>(args.out);

    if (valid <= 0) {
        if (slane < RowsPerSub) {
            if constexpr (SingleToken) {
                const std::int64_t v_o      = (col_base * args.value_heads + head) * 128;
                out_p[v_o + dv_row + slane] = __float2bfloat16(0.0F);
            } else {
                for (int t = 0; t < args.width; ++t) {
                    const std::int64_t v_o      = ((col_base + t) * args.value_heads + head) * 128;
                    out_p[v_o + dv_row + slane] = __float2bfloat16(0.0F);
                }
            }
        }
        return;
    }

    const StateT* src_state       = nullptr;
    bool valid_src                = false;
    StateT* dst_state             = nullptr;
    const std::int64_t head_elems = static_cast<std::int64_t>(head) * 128 * 128;
    if constexpr (Batched) {
        const std::int64_t soff = args.src_offsets[b];
        valid_src               = is_valid_state_offset(soff);
        if (valid_src) {
            src_state = reinterpret_cast<const StateT*>(
                            static_cast<const std::byte*>(args.state_in) + soff) +
                        head_elems;
        }
        const std::int64_t doff = args.dst_offsets[b];
        dst_state = reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) +
                    head_elems;
    } else {
        valid_src = (args.state_in != nullptr);
        if (valid_src) { src_state = static_cast<const StateT*>(args.state_in) + head_elems; }
        dst_state = static_cast<StateT*>(args.state_out) + head_elems;
    }

    if constexpr (Lanes == 32) {
        run_gdn_seq_32<RowsPerSub, Normalize, Streaming, SingleToken>(
            static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
            static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
            dst_state, out_p, col_base, valid, args.qk_heads, args.value_heads, qh, head,
            args.scale, lane, dv_row);
    } else {
        run_gdn_seq_16<RowsPerSub, Normalize, Streaming, SingleToken, Prefetch>(
            static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
            static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
            dst_state, out_p, col_base, valid, args.qk_heads, args.value_heads, qh, head,
            args.scale, tid, slane, dv_row, tile_dv_base);
    }

    if constexpr (!SingleToken) {
        if (slane < RowsPerSub) {
            for (int t = valid; t < args.width; ++t) {
                const std::int64_t v_o      = ((col_base + t) * args.value_heads + head) * 128;
                out_p[v_o + dv_row + slane] = __float2bfloat16(0.0F);
            }
        }
    }
}

template <int Lanes, int RowsPerSub, bool Normalize, bool Streaming, class StateT>
__global__ __launch_bounds__(128, 2) void gdn_recurrent_ragged_short_kernel(
    const __grid_constant__ GdnKernelArgs args, const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* __restrict__ header,
    const std::int32_t* __restrict__ short_segments, common::FastDivisorU31 group_div) {
    if (header != nullptr) { pdl::wait_for_dependencies(); }
    const int num_short = (header != nullptr) ? header->num_short : args.batch;
    if (num_short <= 0) { return; }

    constexpr int kWarps    = 4;
    constexpr int kSubsPerW = 32 / Lanes;
    constexpr int kBlockDv  = kWarps * kSubsPerW * RowsPerSub;
    const int lane          = static_cast<int>(threadIdx.x);
    const int warp          = static_cast<int>(threadIdx.y);
    const int tid           = warp * 32 + lane;
    const int sub           = (Lanes == 16) ? (lane >> 4) : 0;
    const int slane         = lane & (Lanes - 1);

    const int head         = static_cast<int>(blockIdx.x);
    const int tile         = static_cast<int>(blockIdx.z);
    const int qh           = static_cast<int>(group_div.divide(static_cast<std::uint32_t>(head)));
    const int tile_dv_base = tile * kBlockDv;
    const int dv_row       = tile_dv_base + (warp * kSubsPerW + sub) * RowsPerSub;

    for (int idx = static_cast<int>(blockIdx.y); idx < num_short;
         idx += static_cast<int>(gridDim.y)) {
        const int seg   = (short_segments != nullptr) ? short_segments[idx] : idx;
        const int begin = cu_seqlens[seg];
        const int len   = cu_seqlens[seg + 1] - begin;

        const std::int64_t head_elems = static_cast<std::int64_t>(head) * 128 * 128;
        const std::int64_t soff       = args.src_offsets[seg];
        const std::int64_t doff       = args.dst_offsets[seg];
        if (!is_valid_state_offset(doff)) { continue; }
        const bool valid_src          = is_valid_state_offset(soff);
        const StateT* src_state       = valid_src
                                            ? (reinterpret_cast<const StateT*>(
                                                   static_cast<const std::byte*>(args.state_in) +
                                                   soff) +
                                               head_elems)
                                            : nullptr;
        StateT* dst_state =
            reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) + head_elems;
        if (len <= 0) {
            const bool same_slot = valid_src && (args.state_in == args.state_out) && (soff == doff);
            if (!same_slot) {
                if constexpr (Lanes == 32) {
                    const int col = lane * 4;
                    float st[4]{};
                    for (int r = 0; r < RowsPerSub; ++r) {
                        if (valid_src) {
                            load_state_4<StateLoadPolicy::Cached>(
                                st, src_state + (dv_row + r) * 128 + col);
                        }
                        store_state_4<Streaming>(dst_state + (dv_row + r) * 128 + col, st);
                    }
                } else {
                    const int col = slane * 8;
                    float st[8]{};
                    for (int r = 0; r < RowsPerSub; ++r) {
                        if (valid_src) {
                            load_state_8_pol<StateLoadPolicy::Cached>(
                                st, src_state + (dv_row + r) * 128 + col);
                        }
                        store_state_8<Streaming>(dst_state + (dv_row + r) * 128 + col, st);
                    }
                }
            }
            continue;
        }

        if constexpr (Lanes == 32) {
            run_gdn_seq_32<RowsPerSub, Normalize, Streaming, false>(
                static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
                static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
                dst_state, static_cast<__nv_bfloat16*>(args.out), begin, len, args.qk_heads,
                args.value_heads, qh, head, args.scale, lane, dv_row);
        } else {
            run_gdn_seq_16<RowsPerSub, Normalize, Streaming, false, false>(
                static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
                static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
                dst_state, static_cast<__nv_bfloat16*>(args.out), begin, len, args.qk_heads,
                args.value_heads, qh, head, args.scale, tid, slane, dv_row, tile_dv_base);
        }
    }
}

template <bool Batched>
void launch_gdn_recurrent_impl(const GdnKernelArgs& args, const TargetPolicy& policy,
                               cudaStream_t stream) {
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * args.batch;
    const bool narrow              = (total_heads * 8 < static_cast<std::int64_t>(policy.hw.sm_count));
    const std::size_t state_bytes  = static_cast<std::size_t>(total_heads) * 128ULL * 128ULL *
                                     dtype_size(args.state_dtype);
    const bool streaming = (state_bytes * 2 >
                            static_cast<std::size_t>(static_cast<double>(policy.hw.l2_bytes) * 0.85));
    const bool is_lpddr   = (policy.hw.sm_count <= 64);
    const bool use_grp_tiles = is_lpddr && (args.batch == 1 || args.batch >= 16);
    const bool single_tok = (args.width == 1);
    const int group       = args.value_heads / args.qk_heads;
    const auto group_div  = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
    const auto qk_div     = common::FastDivisorU31::make(static_cast<std::uint32_t>(args.qk_heads));
    const bool use_lane16 = is_lpddr || (args.state_dtype == DType::BF16 && streaming);
    const bool aligned16  = ((reinterpret_cast<std::uintptr_t>(args.q) |
                              reinterpret_cast<std::uintptr_t>(args.k) |
                              reinterpret_cast<std::uintptr_t>(args.v)) &
                             15U) == 0U;
    const bool prefetch   = is_lpddr && single_tok && aligned16;
    const dim3 block(32, 4, 1);

    const auto dispatch_shape = [&]<int Lanes, int RowsPerSub, bool Norm, bool Stream, bool Single,
                                    bool Pref, bool GrpTiles, class StateT>() {
        constexpr int kBlockDv = 4 * (32 / Lanes) * RowsPerSub;
        constexpr int kTiles   = 128 / kBlockDv;
        if constexpr (!GrpTiles) {
            for (int b0 = 0; b0 < args.batch; b0 += 65535) {
                const int nb = std::min(65535, args.batch - b0);
                const dim3 grid(static_cast<unsigned>(args.value_heads), static_cast<unsigned>(nb),
                                static_cast<unsigned>(kTiles));
                gdn_recurrent_kernel<Lanes, RowsPerSub, Batched, Norm, Stream, Single, Pref, false,
                                     StateT><<<grid, block, 0, stream>>>(args, group_div, b0);
            }
        } else {
            const int max_b = std::max(1, 65535 / args.qk_heads);
            for (int b0 = 0; b0 < args.batch; b0 += max_b) {
                const int nb = std::min(max_b, args.batch - b0);
                const dim3 grid(static_cast<unsigned>(group * kTiles),
                                static_cast<unsigned>(nb * args.qk_heads));
                gdn_recurrent_kernel<Lanes, RowsPerSub, Batched, Norm, Stream, Single, Pref, true,
                                     StateT><<<grid, block, 0, stream>>>(args, qk_div, b0);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    };

    const auto d_state = [&]<int L, int R, bool N, bool S, bool ST, bool P, bool G>() {
        if (args.state_dtype == DType::BF16)
            dispatch_shape.template operator()<L, R, N, S, ST, P, G, __nv_bfloat16>();
        else
            dispatch_shape.template operator()<L, R, N, S, ST, P, G, float>();
    };
    const auto d_grp = [&]<int L, int R, bool N, bool S, bool ST, bool P>() {
        if constexpr (L == 16) {
            if (use_grp_tiles) d_state.template operator()<L, R, N, S, ST, P, true>();
            else d_state.template operator()<L, R, N, S, ST, P, false>();
        } else {
            d_state.template operator()<L, R, N, S, ST, P, false>();
        }
    };
    const auto d_pref = [&]<int L, int R, bool N, bool S, bool ST>() {
        if constexpr (L == 16 && ST) {
            if (prefetch) d_grp.template operator()<L, R, N, S, ST, true>();
            else d_grp.template operator()<L, R, N, S, ST, false>();
        } else {
            d_grp.template operator()<L, R, N, S, ST, false>();
        }
    };
    const auto d_single = [&]<int L, int R, bool N, bool S>() {
        if (single_tok) d_pref.template operator()<L, R, N, S, true>();
        else d_pref.template operator()<L, R, N, S, false>();
    };
    const auto d_stream = [&]<int L, int R, bool N>() {
        if (streaming) d_single.template operator()<L, R, N, true>();
        else d_single.template operator()<L, R, N, false>();
    };
    const auto d_norm = [&]<int L, int R>() {
        if (args.normalize_qk) d_stream.template operator()<L, R, true>();
        else d_stream.template operator()<L, R, false>();
    };
    if (use_lane16) {
        if (narrow) d_norm.template operator()<16, 1>();
        else d_norm.template operator()<16, 2>();
    } else {
        if (narrow) d_norm.template operator()<32, 2>();
        else d_norm.template operator()<32, 4>();
    }
}

} // namespace

void launch_gdn_recurrent_direct(const GdnKernelArgs& args, const TargetPolicy& policy,
                                 cudaStream_t stream) {
    launch_gdn_recurrent_impl<false>(args, policy, stream);
}

void launch_gdn_recurrent_batched(const GdnKernelArgs& args, const TargetPolicy& policy,
                                  cudaStream_t stream) {
    launch_gdn_recurrent_impl<true>(args, policy, stream);
}

void launch_gdn_recurrent_ragged_short(const GdnKernelArgs& args, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments, std::int32_t max_seqs,
                                       const TargetPolicy& policy, cudaStream_t stream) {
    const int group       = args.value_heads / args.qk_heads;
    const auto group_div  = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
    const unsigned grid_y = static_cast<unsigned>(std::min<std::int64_t>(65535, max_seqs));
    const bool use_lane16 = (args.state_dtype == DType::BF16) || (policy.hw.sm_count <= 64);

    const std::size_t state_bytes = static_cast<std::size_t>(args.value_heads) * max_seqs *
                                    128ULL * 128ULL * dtype_size(args.state_dtype);
    const bool streaming = (state_bytes * 2 >
                            static_cast<std::size_t>(static_cast<double>(policy.hw.l2_bytes) * 0.85));
    const dim3 block(32, 4, 1);

    const auto submit = [&]<int Lanes, int Rows, bool Norm, bool Stream, class StateT>() {
        constexpr int kTiles = 128 / (4 * (32 / Lanes) * Rows);
        const dim3 grid(static_cast<unsigned>(args.value_heads), grid_y,
                        static_cast<unsigned>(kTiles));
        if (header != nullptr) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, block, 0, stream},
                gdn_recurrent_ragged_short_kernel<Lanes, Rows, Norm, Stream, StateT>, args,
                cu_seqlens, header, short_segments, group_div));
        } else {
            gdn_recurrent_ragged_short_kernel<Lanes, Rows, Norm, Stream, StateT>
                <<<grid, block, 0, stream>>>(args, cu_seqlens, nullptr, nullptr, group_div);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto d_stream = [&]<int L, int R, bool N, class StateT>() {
        if (streaming) submit.template operator()<L, R, N, true, StateT>();
        else submit.template operator()<L, R, N, false, StateT>();
    };
    const auto d_norm = [&]<int L, int R, class StateT>() {
        if (args.normalize_qk) d_stream.template operator()<L, R, true, StateT>();
        else d_stream.template operator()<L, R, false, StateT>();
    };
    if (args.state_dtype == DType::BF16) {
        d_norm.template operator()<16, 2, __nv_bfloat16>();
    } else if (use_lane16) {
        d_norm.template operator()<16, 2, float>();
    } else {
        d_norm.template operator()<32, 4, float>();
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
