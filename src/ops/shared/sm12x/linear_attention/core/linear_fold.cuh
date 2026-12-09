#pragma once

#include "ninfer/ops/linear_attention/types.h"
#include "ops/common/linear_attention/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/linear_attention/core/state_io.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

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

template <class StateT>
__device__ __forceinline__ float4 load_fold_row4(const StateT* base, int dv, int col) {
    if constexpr (std::is_same_v<StateT, float>) {
        return common::load_state_float4_l2_retained(base + dv * 128 + col);
    } else {
        float vals[4];
        load_state_4<StateLoadPolicy::L2Retained>(vals, base + dv * 128 + col);
        return make_float4(vals[0], vals[1], vals[2], vals[3]);
    }
}

template <class StateT>
__device__ __forceinline__ void store_fold_row4(StateT* base, int dv, int col, float4 v) {
    if constexpr (std::is_same_v<StateT, float>) {
        common::store_state_float4_streaming(base + dv * 128 + col, v);
    } else {
        const float vals[4]{v.x, v.y, v.z, v.w};
        store_state_4<true>(base + dv * 128 + col, vals);
    }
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

template <class StateT>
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

    if ((C & 7LL) == 0LL && ((reinterpret_cast<std::uintptr_t>(conv_dst) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(rec) & 15U) == 0U) &&
        (!valid_src || (reinterpret_cast<std::uintptr_t>(conv_src) & 15U) == 0U)) {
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

template <int Warps, int RowsPerPass, bool IsKda, bool Sequential, bool ValidSrc, class StateT>
__device__ __forceinline__ void fold_window_sweep(
    float4 (&initial)[RowsPerPass], const float (&sm_delta)[kFoldTileWidth][128],
    const float (&sm_scaled_key)[kFoldTileWidth][128], const float (&sm_alpha)[kFoldTileWidth],
    float4 decay_v, const StateT* cur_src, StateT* dst_state, int warp, int col, int tile_w) {
#pragma unroll 1
    for (int base = warp; base < 128; base += Warps * RowsPerPass) {
        float4 next[RowsPerPass];
        const bool has_next = (base + Warps * RowsPerPass < 128);
        if constexpr (ValidSrc) {
            if (has_next) {
#pragma unroll
                for (int r = 0; r < RowsPerPass; ++r) {
                    next[r] = load_fold_row4(cur_src, base + (RowsPerPass + r) * Warps, col);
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
            store_fold_row4(dst_state, base + r * Warps, col, acc[r]);
            if (has_next) { initial[r] = next[r]; }
        }
    }
}

// ============================================================================
// Unified GDN & KDA All-Layer Streaming Fold Kernel:
//   - 8 warps, 32 lanes/row, 4 elems/lane (1 contiguous row/warp, RowsPerPass=4!)
//   - Dedicated commit == 1 zero-loop fast path (1 barrier, key stays in regs!)
//   - Hoisted zero-branch fold_window_sweep for multi-commit windows!
// ============================================================================
template <bool IsKda, int Warps, int RowsPerPass, class StateT, class Rows>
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
    __shared__ __align__(16) float sm_total_decay[IsKda ? 128 : 4];
    __shared__ float sm_alpha_scalar[kFoldTileWidth];
    __shared__ float sm_suffix_scalar[kFoldTileWidth];
    __shared__ bool sm_fallback;

    // Fast path for commit == 1 (most frequent single-step commit!):
    // Single barrier, zero suffix/fallback logic, key held in registers across all rows!
    if (commit == 1) {
        if (warp == 0) {
            const std::int64_t ko = (col0 * a.qk_heads + qhead) * 128;
            const std::int64_t vo = (col0 * a.value_heads + head) * 128;
            float kv[4];
            common::load_bf16x4(kv, a.key_record + ko + col);
            float inv = 1.0F;
            if (a.normalize_qk) {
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
                initial[r] = load_fold_row4(src_state, warp + r * Warps, col);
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
                        initial[r] = load_fold_row4(src_state, dv + Warps * RowsPerPass, col);
                    }
                    store_fold_row4(dst_state, dv, col, res);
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
                    store_fold_row4(dst_state, dv, col, res);
                }
            }
        }
        if (warp == 0) {
            publish_conv_tail3(a, row, col0, layer, head, a.value_heads, lane);
        }
        return;
    }

    // General multi-commit path (tiled in 16-token windows, arbitrary commit >= 2).
    for (int t_base = 0; t_base < commit; t_base += kFoldTileWidth) {
        const int tile_w      = min(kFoldTileWidth, commit - t_base);
        const bool first_tile = (t_base == 0);
        const bool last_tile  = (t_base + tile_w >= commit);
        const StateT* cur_src = first_tile ? src_state : dst_state;
        const bool cur_valid  = first_tile ? valid_src : true;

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
                initial[r] = load_fold_row4(cur_src, warp + r * Warps, col);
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
                if (a.normalize_qk) {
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
                fold_window_sweep<Warps, RowsPerPass, true, false, true>(
                    initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src, dst_state,
                    warp, col, tile_w);
            } else {
                fold_window_sweep<Warps, RowsPerPass, true, false, false>(
                    initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src, dst_state,
                    warp, col, tile_w);
            }
        } else {
            // Overlap key load & norm with cp.async delta copy (only need decay barrier first!).
            __syncthreads();
            const bool fallback = sm_fallback;
            for (int t = warp; t < tile_w; t += Warps) {
                const std::int64_t ko = ((col0 + t_base + t) * a.qk_heads + qhead) * 128;
                float kv[4];
                common::load_bf16x4(kv, a.key_record + ko + col);
                float inv = 1.0F;
                if (a.normalize_qk) {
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
                    fold_window_sweep<Warps, RowsPerPass, false, true, true>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                } else {
                    fold_window_sweep<Warps, RowsPerPass, false, false, true>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                }
            } else {
                if (fallback) {
                    fold_window_sweep<Warps, RowsPerPass, false, true, false>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                } else {
                    fold_window_sweep<Warps, RowsPerPass, false, false, false>(
                        initial, sm_delta, sm_scaled_key, sm_alpha_scalar, decay_v, cur_src,
                        dst_state, warp, col, tile_w);
                }
            }
        }
        if (!last_tile) { __syncthreads(); }
    }

    if (warp == 0) {
        publish_conv_tail3(a, row, col0, layer, head, a.value_heads, lane);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
