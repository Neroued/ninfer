#pragma once

#include "ninfer/ops/linear_attention/types.h"
#include "common/linear_attention/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cfloat>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::linear_attn {

inline constexpr int kFoldTileWidth   = 16;
inline constexpr int kMaxHostFoldRows = 64;

struct HostFoldRows {
    LinearReplayFoldRow rows[kMaxHostFoldRows];
};

struct DeviceFoldRows {
    const std::int64_t* src_offsets;
    const std::int64_t* dst_offsets;
    const std::int32_t* commit_columns;
};

__device__ __forceinline__ LinearReplayFoldRow load_fold_row(const HostFoldRows& r, int b) {
    return r.rows[b];
}

__device__ __forceinline__ LinearReplayFoldRow load_fold_row(const DeviceFoldRows& r, int b) {
    const std::int32_t c = r.commit_columns[b];
    if (c <= 0) { return {kInvalidStateOffset, kInvalidStateOffset, 0}; }
    return {r.src_offsets[b], r.dst_offsets[b], c};
}

template <class StateT>
struct LinearFoldArgs {
    const __nv_bfloat16* key_record;
    const float* delta_record;
    const float* alpha_record;
    const __nv_bfloat16* conv_record;
    std::byte* arena_base;
    std::size_t recurrent_offset_bytes;
    std::size_t recurrent_layer_stride;
    std::size_t conv_offset_bytes;
    std::size_t conv_layer_stride;
    int layers;
    int qk_heads;
    int value_heads;
    common::FastDivisorU31 group_div;
    int conv_channels;
    int width;
    int record_capacity;
    int record_row_begin;
    int layer_begin;
    int batch_begin;
    bool normalize_qk;
};

template <bool Streaming, class StateT>
__device__ __forceinline__ float4 load_fold_row4(const StateT* base, int dv, int col) {
    constexpr StateLoadPolicy kPol =
        Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
    float vals[4];
    load_state_4<kPol>(vals, base + dv * 128 + col);
    return make_float4(vals[0], vals[1], vals[2], vals[3]);
}

template <bool Streaming, class StateT>
__device__ __forceinline__ void store_fold_row4(StateT* base, int dv, int col, float4 v) {
    const float vals[4]{v.x, v.y, v.z, v.w};
    store_state_4<Streaming>(base + dv * 128 + col, vals);
}

__device__ __forceinline__ float4 scale_f4(float4 s, float4 d) {
    return make_float4(s.x * d.x, s.y * d.y, s.z * d.z, s.w * d.w);
}

__device__ __forceinline__ float4 scale_f4_scalar(float4 s, float d) {
    return make_float4(s.x * d, s.y * d, s.z * d, s.w * d);
}

__device__ __forceinline__ float4 fma_outer(float4 acc, float delta, float4 key) {
    return make_float4(fmaf(delta, key.x, acc.x), fmaf(delta, key.y, acc.y),
                       fmaf(delta, key.z, acc.z), fmaf(delta, key.w, acc.w));
}

__device__ __forceinline__ float4 apply_seq(float4 acc, float alpha, float delta, float4 key) {
    return make_float4(fmaf(alpha, acc.x, delta * key.x), fmaf(alpha, acc.y, delta * key.y),
                       fmaf(alpha, acc.z, delta * key.z), fmaf(alpha, acc.w, delta * key.w));
}

template <bool ConvVec8, class StateT>
__device__ __forceinline__ void publish_conv_tail3(const LinearFoldArgs<StateT>& a,
                                                   const LinearReplayFoldRow& row,
                                                   std::int64_t column, int layer, int stripe,
                                                   int num_stripes, int lane) {
    if (a.conv_channels <= 0 || a.conv_record == nullptr) { return; }
    const std::int64_t C      = static_cast<std::int64_t>(a.conv_channels);
    const bool valid_src      = is_valid_state_offset(row.source_offset);
    const auto* conv_src      = valid_src
                                    ? reinterpret_cast<const __nv_bfloat16*>(
                                          a.arena_base + row.source_offset + a.conv_offset_bytes +
                                          static_cast<std::size_t>(layer) * a.conv_layer_stride)
                                    : nullptr;
    auto* conv_dst            = reinterpret_cast<__nv_bfloat16*>(
        a.arena_base + row.destination_offset + a.conv_offset_bytes +
        static_cast<std::size_t>(layer) * a.conv_layer_stride);
    const auto* rec           = a.conv_record + column * C;
    const std::int32_t commit = row.commit_columns;

    if constexpr (ConvVec8) {
        constexpr std::int64_t kVec = 8;
        const std::int64_t stride   = static_cast<std::int64_t>(num_stripes) * 32 * kVec;
        for (std::int64_t c = (static_cast<std::int64_t>(stripe) * 32 + lane) * kVec; c < C;
             c += stride) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const std::int32_t idx = commit + i;
                uint4 v{0, 0, 0, 0};
                if (idx < 3) {
                    if (valid_src) { v = common::load_vec<uint4>(conv_src + idx * C + c); }
                } else {
                    v = common::load_vec<uint4>(rec + static_cast<std::int64_t>(idx - 3) * C + c);
                }
                common::store_vec(conv_dst + i * C + c, v);
            }
        }
    } else {
        const std::int64_t stride = static_cast<std::int64_t>(num_stripes) * 32;
        for (std::int64_t c = static_cast<std::int64_t>(stripe) * 32 + lane; c < C; c += stride) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const std::int32_t idx = commit + i;
                __nv_bfloat16 v        = __float2bfloat16(0.0F);
                if (idx < 3) {
                    if (valid_src) { v = conv_src[idx * C + c]; }
                } else {
                    v = rec[static_cast<std::int64_t>(idx - 3) * C + c];
                }
                conv_dst[i * C + c] = v;
            }
        }
    }
}

template <int Warps, int RowsPerPass, bool IsKda, bool Sequential, bool ValidSrc, bool Streaming,
          class StateT>
__device__ __forceinline__ void fold_window_sweep(
    float4 (&initial)[RowsPerPass], const float (&sm_delta)[kFoldTileWidth][128],
    const float (&sm_scaled_key)[kFoldTileWidth][128], const float* sm_alpha,
    float4 decay_v, const StateT* cur_src, StateT* dst_state, int warp, int col, int tile_w) {
#pragma unroll 1
    for (int base = warp; base < 128; base += Warps * RowsPerPass) {
        float4 next[RowsPerPass];
        const bool has_next = (base + Warps * RowsPerPass < 128);
        if constexpr (ValidSrc) {
            if (has_next) {
#pragma unroll
                for (int r = 0; r < RowsPerPass; ++r) {
                    next[r] = load_fold_row4<Streaming>(cur_src, base + (RowsPerPass + r) * Warps,
                                                        col);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) { next[r] = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }
        }

        float4 acc[RowsPerPass];
#pragma unroll
        for (int r = 0; r < RowsPerPass; ++r) {
            if constexpr (Sequential) {
                acc[r] = initial[r];
            } else if constexpr (IsKda) {
                acc[r] = scale_f4(initial[r], decay_v);
            } else {
                acc[r] = scale_f4_scalar(initial[r], decay_v.x);
            }
        }

        for (int t = 0; t < tile_w; ++t) {
            const float4 key = common::load_vec<float4>(sm_scaled_key[t] + col);
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) {
                const float delta = sm_delta[t][base + r * Warps];
                if constexpr (Sequential) {
                    acc[r] = apply_seq(acc[r], sm_alpha[t], delta, key);
                } else {
                    acc[r] = fma_outer(acc[r], delta, key);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < RowsPerPass; ++r) {
            store_fold_row4<Streaming>(dst_state, base + r * Warps, col, acc[r]);
            if (has_next) { initial[r] = next[r]; }
        }
    }
}

// ============================================================================
// Unified GDN & KDA All-Layer Streaming Fold Kernel (32-lane x 4-col):
//   - 8 warps, 32 lanes/row, 4 elems/lane (16B LDG.128/STG.128 for FP32)
//   - Specialized on ConvVec8, NormalizeQK, Streaming to eliminate dead branches
// ============================================================================
template <bool IsKda, int Warps, int RowsPerPass, bool MultiTile, bool ConvVec8, bool NormalizeQK,
          bool Streaming, class StateT, class Rows>
__global__ __launch_bounds__(Warps * 32, 4) void linear_replay_fold_kernel(
    const __grid_constant__ LinearFoldArgs<StateT> a, const __grid_constant__ Rows rows) {
    static_assert(128 % (Warps * RowsPerPass) == 0);

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int col   = lane * 4;
    const int head  = static_cast<int>(blockIdx.x);
    const int layer = a.layer_begin + static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z);

    const LinearReplayFoldRow row = load_fold_row(rows, batch);
    const int commit              = row.commit_columns;
    if (commit <= 0) { return; }

    const int qhead         = static_cast<int>(a.group_div.divide(static_cast<std::uint32_t>(head)));
    const std::int64_t col0 = (static_cast<std::int64_t>(layer) * a.record_capacity +
                               a.record_row_begin + a.batch_begin + batch) *
                              a.width;
    const bool valid_src = is_valid_state_offset(row.source_offset);
    const StateT* src_state =
        valid_src ? (reinterpret_cast<const StateT*>(a.arena_base + row.source_offset +
                                                     a.recurrent_offset_bytes +
                                                     static_cast<std::size_t>(layer) *
                                                         a.recurrent_layer_stride) +
                     static_cast<std::int64_t>(head) * 128 * 128)
                  : nullptr;
    StateT* dst_state =
        reinterpret_cast<StateT*>(a.arena_base + row.destination_offset +
                                  a.recurrent_offset_bytes +
                                  static_cast<std::size_t>(layer) * a.recurrent_layer_stride) +
        static_cast<std::int64_t>(head) * 128 * 128;

    __shared__ __align__(16) float sm_delta[kFoldTileWidth][128];
    __shared__ __align__(16) float sm_scaled_key[kFoldTileWidth][128];
    __shared__ __align__(16) float sm_total_decay[IsKda ? 128 : 1];
    __shared__ float sm_alpha_scalar[IsKda ? 1 : kFoldTileWidth];
    __shared__ float sm_suffix_scalar[IsKda ? 1 : kFoldTileWidth];
    __shared__ bool sm_fallback;

    if (commit == 1) {
        if (warp == 0) {
            const std::int64_t ko = (col0 * a.qk_heads + qhead) * 128;
            const std::int64_t vo = (col0 * a.value_heads + head) * 128;
            float kv[4];
            common::load_bf16x4(kv, a.key_record + ko + col);
            float inv = 1.0F;
            if constexpr (NormalizeQK) {
                float s = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
                for (int o = 16; o > 0; o >>= 1) { s += __shfl_down_sync(common::kFullWarpMask, s, o); }
                inv = __shfl_sync(common::kFullWarpMask,
                                  lane == 0 ? rsqrtf(s + common::kLinearQkL2NormEps) : 0.0F, 0);
            }
            common::store_vec(sm_scaled_key[0] + col,
                              make_float4(kv[0] * inv, kv[1] * inv, kv[2] * inv, kv[3] * inv));
            common::cp_async<16, Cache::cg>(sm_delta[0] + col, a.delta_record + vo + col);
            if constexpr (IsKda) {
                common::cp_async<16, Cache::cg>(sm_total_decay + col, a.alpha_record + vo + col);
            } else {
                if (lane == 0) { sm_total_decay[0] = a.alpha_record[col0 * a.value_heads + head]; }
            }
            common::cp_commit();
            common::cp_wait<0>();
        }

        float4 initial[RowsPerPass];
        if (valid_src) {
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) {
                initial[r] = load_fold_row4<Streaming>(src_state, warp + r * Warps, col);
            }
        } else {
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) { initial[r] = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }
        }
        __syncthreads();

        const float4 key = common::load_vec<float4>(sm_scaled_key[0] + col);
        const float4 decay_v = IsKda ? common::load_vec<float4>(sm_total_decay + col)
                                     : make_float4(sm_total_decay[0], sm_total_decay[0],
                                                   sm_total_decay[0], sm_total_decay[0]);
        if (valid_src) {
#pragma unroll 1
            for (int base = warp; base < 128; base += Warps * RowsPerPass) {
#pragma unroll
                for (int r = 0; r < RowsPerPass; ++r) {
                    const int dv     = base + r * Warps;
                    const float4 sc  = IsKda ? scale_f4(initial[r], decay_v)
                                             : scale_f4_scalar(initial[r], decay_v.x);
                    const float4 res = fma_outer(sc, sm_delta[0][dv], key);
                    if (dv + Warps * RowsPerPass < 128) {
                        initial[r] = load_fold_row4<Streaming>(src_state, dv + Warps * RowsPerPass,
                                                               col);
                    }
                    store_fold_row4<Streaming>(dst_state, dv, col, res);
                }
            }
        } else {
#pragma unroll 1
            for (int base = warp; base < 128; base += Warps * RowsPerPass) {
#pragma unroll
                for (int r = 0; r < RowsPerPass; ++r) {
                    const int dv     = base + r * Warps;
                    const float d    = sm_delta[0][dv];
                    const float4 res = make_float4(d * key.x, d * key.y, d * key.z, d * key.w);
                    store_fold_row4<Streaming>(dst_state, dv, col, res);
                }
            }
        }
        if (warp == 0) {
            publish_conv_tail3<ConvVec8>(a, row, col0, layer, head, a.value_heads, lane);
        }
        return;
    }

    auto run_tile = [&](int t_base, int tile_w, const StateT* cur_src, bool cur_valid) {
        for (int t = warp; t < tile_w; t += Warps) {
            const std::int64_t vo = ((col0 + t_base + t) * a.value_heads + head) * 128;
            common::cp_async<16, Cache::cg>(sm_delta[t] + col, a.delta_record + vo + col);
        }
        if constexpr (IsKda) {
            for (int t = warp; t < tile_w; t += Warps) {
                const std::int64_t vo = ((col0 + t_base + t) * a.value_heads + head) * 128;
                common::cp_async<16, Cache::cg>(sm_scaled_key[t] + col, a.alpha_record + vo + col);
            }
        }
        common::cp_commit();

        if constexpr (!IsKda) {
            if (warp == 0) {
                const float al =
                    lane < tile_w ? a.alpha_record[(col0 + t_base + lane) * a.value_heads + head]
                                  : 1.0F;
                if (lane < tile_w) { sm_alpha_scalar[lane] = al; }
                float decay   = 1.0F;
                bool fallback = false;
                for (int t = tile_w - 1; t >= 0; --t) {
                    if (lane == t) { sm_suffix_scalar[t] = decay; }
                    const float at   = __shfl_sync(common::kFullWarpMask, al, t);
                    const float prod = decay * at;
                    fallback |= !isfinite(prod) || (prod < FLT_MIN && decay > 0.0F && at > 0.0F);
                    decay = prod;
                }
                if (lane == 0) {
                    sm_total_decay[0] = decay;
                    sm_fallback       = fallback;
                }
            }
        }

        float4 initial[RowsPerPass];
        if (cur_valid) {
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) {
                initial[r] = load_fold_row4<Streaming>(cur_src, warp + r * Warps, col);
            }
        } else {
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) {
                initial[r] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            }
        }

        if constexpr (IsKda) {
            common::cp_wait<0>();
            __syncthreads();
            if (tid < 128) {
                float decay = 1.0F;
                for (int t = tile_w - 1; t >= 0; --t) {
                    const float al        = sm_scaled_key[t][tid];
                    sm_scaled_key[t][tid] = decay;
                    decay *= al;
                }
                sm_total_decay[tid] = decay;
            }
            __syncthreads();
            for (int t = warp; t < tile_w; t += Warps) {
                const std::int64_t ko = ((col0 + t_base + t) * a.qk_heads + qhead) * 128;
                float kv[4];
                common::load_bf16x4(kv, a.key_record + ko + col);
                float inv = 1.0F;
                if constexpr (NormalizeQK) {
                    float s = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
                    for (int o = 16; o > 0; o >>= 1) { s += __shfl_down_sync(common::kFullWarpMask, s, o); }
                    inv = __shfl_sync(common::kFullWarpMask,
                                      lane == 0 ? rsqrtf(s + common::kLinearQkL2NormEps) : 0.0F, 0);
                }
                const float4 suf = common::load_vec<float4>(sm_scaled_key[t] + col);
                common::store_vec(
                    sm_scaled_key[t] + col,
                    make_float4(kv[0] * inv * suf.x, kv[1] * inv * suf.y, kv[2] * inv * suf.z,
                                kv[3] * inv * suf.w));
            }
            __syncthreads();
            const float4 decay_v = common::load_vec<float4>(sm_total_decay + col);
            if (cur_valid) {
                fold_window_sweep<Warps, RowsPerPass, true, false, true, Streaming>(
                    initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src, dst_state,
                    warp, col, tile_w);
            } else {
                fold_window_sweep<Warps, RowsPerPass, true, false, false, Streaming>(
                    initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src, dst_state,
                    warp, col, tile_w);
            }
        } else {
            __syncthreads();
            const bool fallback = sm_fallback;
            for (int t = warp; t < tile_w; t += Warps) {
                const std::int64_t ko = ((col0 + t_base + t) * a.qk_heads + qhead) * 128;
                float kv[4];
                common::load_bf16x4(kv, a.key_record + ko + col);
                float inv = 1.0F;
                if constexpr (NormalizeQK) {
                    float s = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
                    for (int o = 16; o > 0; o >>= 1) { s += __shfl_down_sync(common::kFullWarpMask, s, o); }
                    inv = __shfl_sync(common::kFullWarpMask,
                                      lane == 0 ? rsqrtf(s + common::kLinearQkL2NormEps) : 0.0F, 0);
                }
                const float scale_k = inv * (fallback ? 1.0F : sm_suffix_scalar[t]);
                common::store_vec(sm_scaled_key[t] + col,
                                  make_float4(kv[0] * scale_k, kv[1] * scale_k, kv[2] * scale_k,
                                              kv[3] * scale_k));
            }
            common::cp_wait<0>();
            __syncthreads();
            const float d0       = sm_total_decay[0];
            const float4 decay_v = make_float4(d0, d0, d0, d0);
            if (cur_valid) {
                if (fallback) {
                    fold_window_sweep<Warps, RowsPerPass, false, true, true, Streaming>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                } else {
                    fold_window_sweep<Warps, RowsPerPass, false, false, true, Streaming>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                }
            } else {
                if (fallback) {
                    fold_window_sweep<Warps, RowsPerPass, false, true, false, Streaming>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                } else {
                    fold_window_sweep<Warps, RowsPerPass, false, false, false, Streaming>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                }
            }
        }
    };

    if constexpr (!MultiTile) {
        run_tile(0, commit, src_state, valid_src);
    } else {
        for (int t_base = 0; t_base < commit; t_base += kFoldTileWidth) {
            const int tile_w      = min(kFoldTileWidth, commit - t_base);
            const bool first_tile = (t_base == 0);
            const bool last_tile  = (t_base + tile_w >= commit);
            run_tile(t_base, tile_w, first_tile ? src_state : dst_state,
                     first_tile ? valid_src : true);
            if (!last_tile) { __syncthreads(); }
        }
    }

    if (warp == 0) {
        publish_conv_tail3<ConvVec8>(a, row, col0, layer, head, a.value_heads, lane);
    }
}

// ============================================================================
// LPDDR5X Single-Pass 8-Lane Subgroup Register-Resident GDN Fold (DGX Spark):
//   - Each thread holds float4 state[4] (16 cols of 1 row) in registers across ALL commit tiles
//   - Single DRAM read + single DRAM write per state element (plain cached loads/stores!)
// ============================================================================
template <bool Sequential, int TileRows>
__device__ __forceinline__ void fold_subgroup_sweep(
    float4 (&state)[4], const float (&sm_delta)[kFoldTileWidth][TileRows],
    const float (&sm_scaled_key)[kFoldTileWidth][128], const float (&sm_alpha)[kFoldTileWidth],
    float total_decay, int subgroup, int lane, int tile_w) {
    if constexpr (!Sequential) {
#pragma unroll
        for (int p = 0; p < 4; ++p) { state[p] = scale_f4_scalar(state[p], total_decay); }
    }
    for (int t = 0; t < tile_w; ++t) {
        const float delta = sm_delta[t][subgroup];
        const float al    = Sequential ? sm_alpha[t] : 1.0F;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float4 key = common::load_vec<float4>(sm_scaled_key[t] + (p * 8 + lane) * 4);
            if constexpr (Sequential) {
                state[p] = apply_seq(state[p], al, delta, key);
            } else {
                state[p] = fma_outer(state[p], delta, key);
            }
        }
    }
}

template <int Tiles, bool MultiTile, bool ConvVec8, bool NormalizeQK, class StateT, class Rows>
__global__ __launch_bounds__((128 / Tiles) * 8, 2) void gdn_subgroup_fold_kernel(
    const __grid_constant__ LinearFoldArgs<StateT> a, const __grid_constant__ Rows rows) {
    constexpr int kFoldLanes = 8;
    constexpr int kTileRows  = 128 / Tiles;
    constexpr int kVectors   = 32 / kFoldLanes; // 4

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & (kFoldLanes - 1);
    const int subgroup = tid / kFoldLanes;
    const int head     = static_cast<int>(blockIdx.x) / Tiles;
    const int tile     = static_cast<int>(blockIdx.x) % Tiles;
    const int batch    = static_cast<int>(blockIdx.y);
    const int layer    = a.layer_begin + static_cast<int>(blockIdx.z);

    const LinearReplayFoldRow row = load_fold_row(rows, batch);
    const int commit              = row.commit_columns;
    if (commit <= 0) { return; }

    const int qhead         = static_cast<int>(a.group_div.divide(static_cast<std::uint32_t>(head)));
    const std::int64_t col0 = (static_cast<std::int64_t>(layer) * a.record_capacity +
                               a.record_row_begin + a.batch_begin + batch) *
                              a.width;
    const int dv_row     = tile * kTileRows + subgroup;
    const bool valid_src = is_valid_state_offset(row.source_offset);
    const StateT* src_row =
        valid_src ? (reinterpret_cast<const StateT*>(a.arena_base + row.source_offset +
                                                     a.recurrent_offset_bytes +
                                                     static_cast<std::size_t>(layer) *
                                                         a.recurrent_layer_stride) +
                     (static_cast<std::int64_t>(head) * 128 + dv_row) * 128)
                  : nullptr;

    __shared__ __align__(16) float sm_delta[kFoldTileWidth][kTileRows];
    __shared__ __align__(16) float sm_scaled_key[kFoldTileWidth][128];
    __shared__ float sm_alpha[kFoldTileWidth];
    __shared__ float sm_suffix[kFoldTileWidth];
    __shared__ float sm_total_decay;
    __shared__ bool sm_fallback;

    float4 state[kVectors];
    if constexpr (!MultiTile) {
        if (tid < commit * (kTileRows / 4)) {
            const int t           = tid / (kTileRows / 4);
            const int col         = (tid % (kTileRows / 4)) * 4;
            const std::int64_t vo = ((col0 + t) * a.value_heads + head) * 128;
            common::cp_async<16, Cache::cg>(sm_delta[t] + col,
                                            a.delta_record + vo + tile * kTileRows + col);
        }
        common::cp_commit();

        if (valid_src) {
#pragma unroll
            for (int p = 0; p < kVectors; ++p) {
                float v[4];
                load_state_4<StateLoadPolicy::Cached>(v, src_row + (p * kFoldLanes + lane) * 4);
                state[p] = make_float4(v[0], v[1], v[2], v[3]);
            }
        } else {
#pragma unroll
            for (int p = 0; p < kVectors; ++p) { state[p] = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }
        }

        if (tid < 32) {
            const float al =
                tid < commit ? a.alpha_record[(col0 + tid) * a.value_heads + head] : 1.0F;
            if (tid < commit) { sm_alpha[tid] = al; }
            float decay   = 1.0F;
            bool fallback = false;
            for (int t = commit - 1; t >= 0; --t) {
                if (tid == t) { sm_suffix[t] = decay; }
                const float at   = __shfl_sync(common::kFullWarpMask, al, t);
                const float prod = decay * at;
                fallback |= !isfinite(prod) || (prod < FLT_MIN && decay > 0.0F && at > 0.0F);
                decay = prod;
            }
            if (tid == 0) {
                sm_total_decay = decay;
                sm_fallback    = fallback;
            }
        }

        if (subgroup < commit) {
            const std::int64_t ko = ((col0 + subgroup) * a.qk_heads + qhead) * 128;
            float4 keys[kVectors];
            float sum = 0.0F;
#pragma unroll
            for (int p = 0; p < kVectors; ++p) {
                float raw[4];
                common::load_bf16x4(raw, a.key_record + ko + (p * kFoldLanes + lane) * 4);
                keys[p] = make_float4(raw[0], raw[1], raw[2], raw[3]);
                if constexpr (NormalizeQK) {
                    sum = fmaf(raw[0], raw[0],
                               fmaf(raw[1], raw[1], fmaf(raw[2], raw[2], fmaf(raw[3], raw[3], sum))));
                }
            }
            float inv = 1.0F;
            if constexpr (NormalizeQK) {
                const unsigned mask = 0xffU << ((subgroup % kVectors) * kFoldLanes);
#pragma unroll
                for (int off = kFoldLanes / 2; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(mask, sum, off, kFoldLanes);
                }
                inv = rsqrtf(sum + common::kLinearQkL2NormEps);
            }
#pragma unroll
            for (int p = 0; p < kVectors; ++p) {
                common::store_vec(sm_scaled_key[subgroup] + (p * kFoldLanes + lane) * 4,
                                  scale_f4_scalar(keys[p], inv));
            }
        }
        common::cp_wait<0>();
        __syncthreads();

        const bool fallback = sm_fallback;
        if (!fallback && commit > 1) {
            if (subgroup < commit) {
                const float suffix = sm_suffix[subgroup];
#pragma unroll
                for (int p = 0; p < kVectors; ++p) {
                    auto* kp = sm_scaled_key[subgroup] + (p * kFoldLanes + lane) * 4;
                    common::store_vec(kp, scale_f4_scalar(common::load_vec<float4>(kp), suffix));
                }
            }
            __syncthreads();
        }

        if (fallback) {
            fold_subgroup_sweep<true, kTileRows>(state, sm_delta, sm_scaled_key, sm_alpha,
                                                 sm_total_decay, subgroup, lane, commit);
        } else {
            fold_subgroup_sweep<false, kTileRows>(state, sm_delta, sm_scaled_key, sm_alpha,
                                                  sm_total_decay, subgroup, lane, commit);
        }
    } else {
        if (valid_src) {
#pragma unroll
            for (int p = 0; p < kVectors; ++p) {
                float v[4];
                load_state_4<StateLoadPolicy::Cached>(v, src_row + (p * kFoldLanes + lane) * 4);
                state[p] = make_float4(v[0], v[1], v[2], v[3]);
            }
        } else {
#pragma unroll
            for (int p = 0; p < kVectors; ++p) { state[p] = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }
        }
        for (int t_base = 0; t_base < commit; t_base += kFoldTileWidth) {
            const int tile_w = min(kFoldTileWidth, commit - t_base);
            if (tid < tile_w * (kTileRows / 4)) {
                const int t           = tid / (kTileRows / 4);
                const int col         = (tid % (kTileRows / 4)) * 4;
                const std::int64_t vo = ((col0 + t_base + t) * a.value_heads + head) * 128;
                common::cp_async<16, Cache::cg>(sm_delta[t] + col,
                                                a.delta_record + vo + tile * kTileRows + col);
            }
            common::cp_commit();
            if (tid < 32) {
                const float al = tid < tile_w
                                     ? a.alpha_record[(col0 + t_base + tid) * a.value_heads + head]
                                     : 1.0F;
                if (tid < tile_w) { sm_alpha[tid] = al; }
                float decay   = 1.0F;
                bool fallback = false;
                for (int t = tile_w - 1; t >= 0; --t) {
                    if (tid == t) { sm_suffix[t] = decay; }
                    const float at   = __shfl_sync(common::kFullWarpMask, al, t);
                    const float prod = decay * at;
                    fallback |= !isfinite(prod) || (prod < FLT_MIN && decay > 0.0F && at > 0.0F);
                    decay = prod;
                }
                if (tid == 0) {
                    sm_total_decay = decay;
                    sm_fallback    = fallback;
                }
            }
            if (subgroup < tile_w) {
                const std::int64_t ko = ((col0 + t_base + subgroup) * a.qk_heads + qhead) * 128;
                float4 keys[kVectors];
                float sum = 0.0F;
#pragma unroll
                for (int p = 0; p < kVectors; ++p) {
                    float raw[4];
                    common::load_bf16x4(raw, a.key_record + ko + (p * kFoldLanes + lane) * 4);
                    keys[p] = make_float4(raw[0], raw[1], raw[2], raw[3]);
                    if constexpr (NormalizeQK) {
                        sum = fmaf(
                            raw[0], raw[0],
                            fmaf(raw[1], raw[1], fmaf(raw[2], raw[2], fmaf(raw[3], raw[3], sum))));
                    }
                }
                float inv = 1.0F;
                if constexpr (NormalizeQK) {
                    const unsigned mask = 0xffU << ((subgroup % kVectors) * kFoldLanes);
#pragma unroll
                    for (int off = kFoldLanes / 2; off > 0; off >>= 1) {
                        sum += __shfl_xor_sync(mask, sum, off, kFoldLanes);
                    }
                    inv = rsqrtf(sum + common::kLinearQkL2NormEps);
                }
#pragma unroll
                for (int p = 0; p < kVectors; ++p) {
                    common::store_vec(sm_scaled_key[subgroup] + (p * kFoldLanes + lane) * 4,
                                      scale_f4_scalar(keys[p], inv));
                }
            }
            common::cp_wait<0>();
            __syncthreads();
            const bool fallback = sm_fallback;
            if (!fallback && tile_w > 1) {
                if (subgroup < tile_w) {
                    const float suffix = sm_suffix[subgroup];
#pragma unroll
                    for (int p = 0; p < kVectors; ++p) {
                        auto* kp = sm_scaled_key[subgroup] + (p * kFoldLanes + lane) * 4;
                        common::store_vec(kp, scale_f4_scalar(common::load_vec<float4>(kp), suffix));
                    }
                }
                __syncthreads();
            }
            if (fallback) {
                fold_subgroup_sweep<true, kTileRows>(state, sm_delta, sm_scaled_key, sm_alpha,
                                                     sm_total_decay, subgroup, lane, tile_w);
            } else {
                fold_subgroup_sweep<false, kTileRows>(state, sm_delta, sm_scaled_key, sm_alpha,
                                                      sm_total_decay, subgroup, lane, tile_w);
            }
            if (t_base + tile_w < commit) { __syncthreads(); }
        }
    }

    StateT* dst_row =
        reinterpret_cast<StateT*>(a.arena_base + row.destination_offset +
                                  a.recurrent_offset_bytes +
                                  static_cast<std::size_t>(layer) * a.recurrent_layer_stride) +
        (static_cast<std::int64_t>(head) * 128 + dv_row) * 128;
#pragma unroll
    for (int p = 0; p < kVectors; ++p) {
        const float v[4]{state[p].x, state[p].y, state[p].z, state[p].w};
        store_state_4<false>(dst_row + (p * kFoldLanes + lane) * 4, v);
    }
    if (tid < 32 && tile == 0) {
        publish_conv_tail3<ConvVec8>(a, row, col0, layer, head, a.value_heads, tid);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
