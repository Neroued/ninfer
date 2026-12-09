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

inline constexpr int kFoldTileWidth    = 16;
inline constexpr int kMaxHostFoldRows  = 64;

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

// Fully parameterized all-layer fold arguments (ZERO hardcoded model whitelists!).
template <class StateT>
struct LinearFoldArgs {
    const __nv_bfloat16* key_record;
    const float* delta_record;
    const float* alpha_record;
    const __nv_bfloat16* conv_record; // nullptr when conv_channels == 0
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

// Shared conv tail-3 publication executed inside warp 0 of the fold CTA grid (0 extra launch).
// Partitioned cleanly across (value_heads * tiles_per_head) CTAs per layer.
template <class StateT>
__device__ __forceinline__ void publish_conv_tail3(const LinearFoldArgs<StateT>& a,
                                                   const LinearReplayFoldRow& row,
                                                   std::int64_t column, int layer, int stripe,
                                                   int num_stripes, int lane) {
    if (a.conv_channels <= 0 || a.conv_record == nullptr) { return; }
    const std::int64_t C       = static_cast<std::int64_t>(a.conv_channels);
    const bool valid_src       = is_valid_state_offset(row.source_offset);
    const auto* conv_src       = valid_src
                                     ? reinterpret_cast<const __nv_bfloat16*>(
                                           a.arena_base + row.source_offset + a.conv_offset_bytes +
                                           static_cast<std::size_t>(layer) * a.conv_layer_stride)
                                     : nullptr;
    auto* conv_dst             = reinterpret_cast<__nv_bfloat16*>(
        a.arena_base + row.destination_offset + a.conv_offset_bytes +
        static_cast<std::size_t>(layer) * a.conv_layer_stride);
    const auto* rec            = a.conv_record + column * C;
    const std::int32_t commit  = row.commit_columns;

    // 128-bit vectorized path when channels % 8 == 0 (all production models); scalar fallback otherwise.
    if ((C & 7LL) == 0LL && ((reinterpret_cast<std::uintptr_t>(conv_dst) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(rec) & 15U) == 0U) &&
        (!valid_src || (reinterpret_cast<std::uintptr_t>(conv_src) & 15U) == 0U)) {
        constexpr std::int64_t kVec = 8;
        const std::int64_t stride   = static_cast<std::int64_t>(num_stripes) * 32 * kVec;
        for (std::int64_t c = (static_cast<std::int64_t>(stripe) * 32 + lane) * kVec; c < C;
             c += stride) {
            // Left shift in order i=0,1,2 preserves source words before in-place overwrite.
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

// ============================================================================
// Unified GDN & KDA All-Layer Streaming Fold Kernel:
//   - IsKda == false: scalar alpha[t] per head (with extreme-decay sequential fallback)
//   - IsKda == true:  per-key-dim alpha[t][0..127] (with per-channel suffix product)
//   - StateT == float:        32 lanes/row, 4 floats/lane = 16B LDG.128/STG.128, double-buffered!
//   - StateT == __nv_bfloat16: 16 lanes/row, 8 bf16/lane  = 16B LDG.128/STG.128, double-buffered!
// Supports arbitrary commit_columns >= 0 (tiled in 16-token chunks), arbitrary (L, Hqk, Hv, C),
// and zero-init source (src_offset == kInvalidStateOffset).
// ============================================================================
template <bool IsKda, int Warps, int RowsPerPass, class StateT, class Rows>
__global__ __launch_bounds__(Warps * 32, 4) void linear_replay_fold_kernel(
    const __grid_constant__ LinearFoldArgs<StateT> a, const __grid_constant__ Rows rows) {
    constexpr int kLanes = std::is_same_v<StateT, __nv_bfloat16> ? 16 : 32;
    constexpr int kCols  = 128 / kLanes; // 8 for BF16 (16B!), 4 for FP32 (16B!)
    constexpr int kSubgroupsPerWarp = 32 / kLanes; // 2 for BF16, 1 for FP32
    constexpr int kSubgroups        = Warps * kSubgroupsPerWarp;
    static_assert(128 % (kSubgroups * RowsPerPass) == 0);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int wlane    = tid & 31;
    const int lane     = tid & (kLanes - 1);
    const int subgroup = tid / kLanes;
    const int col      = lane * kCols;

    const int head  = static_cast<int>(blockIdx.x);
    const int layer = a.layer_begin + static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z);

    const LinearReplayFoldRow row = load_fold_row(rows, batch);
    const int commit              = row.commit_columns;
    if (commit <= 0) { return; }

    const int qhead          = static_cast<int>(a.group_div.divide(static_cast<std::uint32_t>(head)));
    const std::int64_t col0  = (static_cast<std::int64_t>(layer) * a.record_capacity +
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

    auto store_row = [&](StateT* base, int dv, const float (&src)[kCols]) {
        if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
            store_state_8<true>(base + dv * 128 + col, src);
        } else {
            common::store_state_float4_streaming(base + dv * 128 + col,
                                                 make_float4(src[0], src[1], src[2], src[3]));
        }
    };

    // Process commit in 16-token tiles (for commit <= 16, exactly 1 tile -> 1 pass over state!).
    for (int t_base = 0; t_base < commit; t_base += kFoldTileWidth) {
        const int tile_w      = min(kFoldTileWidth, commit - t_base);
        const bool first_tile = (t_base == 0);
        const bool last_tile  = (t_base + tile_w >= commit);
        const StateT* cur_src = first_tile ? src_state : dst_state;
        const bool cur_valid  = first_tile ? valid_src : true;

        // 1. Stage delta[tile_w][128] via cp.async
        for (int t = warp; t < tile_w; t += Warps) {
            const std::int64_t vo = ((col0 + t_base + t) * a.value_heads + head) * 128;
            common::cp_async<16, Cache::cg>(sm_delta[t] + wlane * 4, a.delta_record + vo + wlane * 4);
        }
        if constexpr (IsKda) {
            // Stage alpha[tile_w][128] into sm_scaled_key temporarily to build suffix products.
            for (int t = warp; t < tile_w; t += Warps) {
                const std::int64_t vo = ((col0 + t_base + t) * a.value_heads + head) * 128;
                common::cp_async<16, Cache::cg>(sm_scaled_key[t] + wlane * 4,
                                                a.alpha_record + vo + wlane * 4);
            }
        }
        common::cp_commit();

        // 2. While cp.async runs, compute decays (GDN) and prefetch first RowsPerPass state rows!
        if constexpr (!IsKda) {
            if (warp == 0) {
                const float al =
                    wlane < tile_w
                        ? a.alpha_record[(col0 + t_base + wlane) * a.value_heads + head]
                        : 1.0F;
                if (wlane < tile_w) { sm_alpha_scalar[wlane] = al; }
                float decay   = 1.0F;
                bool fallback = false;
                for (int t = tile_w - 1; t >= 0; --t) {
                    if (wlane == t) { sm_suffix_scalar[t] = decay; }
                    const float at   = __shfl_sync(common::kFullWarpMask, al, t);
                    const float prod = decay * at;
                    fallback |= !isfinite(prod) || (prod < FLT_MIN && decay > 0.0F && at > 0.0F);
                    decay = prod;
                }
                if (wlane == 0) {
                    sm_total_decay[0] = decay;
                    sm_fallback       = fallback;
                }
            }
        }

        float initial[RowsPerPass][kCols];
        if (cur_valid) {
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) {
                const int dv = subgroup + r * kSubgroups;
                if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
                    load_state_8_pol<StateLoadPolicy::L2Retained>(initial[r], cur_src + dv * 128 + col);
                } else {
                    const float4 v = common::load_state_float4_l2_retained(cur_src + dv * 128 + col);
                    initial[r][0] = v.x; initial[r][1] = v.y;
                    initial[r][2] = v.z; initial[r][3] = v.w;
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) {
#pragma unroll
                for (int c = 0; c < kCols; ++c) { initial[r][c] = 0.0F; }
            }
        }

        common::cp_wait<0>();
        __syncthreads();

        // 3. Build normalized & suffix-scaled keys in sm_scaled_key[tile_w][128].
        if constexpr (IsKda) {
            // Compute per-channel suffix product in-place over sm_scaled_key[0..tile_w)[0..127]
            if (tid < 128) {
                float decay = 1.0F;
                for (int t = tile_w - 1; t >= 0; --t) {
                    const float al       = sm_scaled_key[t][tid];
                    sm_scaled_key[t][tid] = decay;
                    decay *= al;
                }
                sm_total_decay[tid] = decay;
            }
            __syncthreads();
            for (int t = warp; t < tile_w; t += Warps) {
                const std::int64_t ko = ((col0 + t_base + t) * a.qk_heads + qhead) * 128;
                float kv[4];
                common::load_bf16x4(kv, a.key_record + ko + wlane * 4);
                float inv = 1.0F;
                if (a.normalize_qk) {
                    float s = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
                    s       = common::warp_sum<32>(s);
                    inv     = rsqrtf(s + common::kLinearQkL2NormEps);
                }
                const float4 suf = common::load_vec<float4>(sm_scaled_key[t] + wlane * 4);
                common::store_vec(
                    sm_scaled_key[t] + wlane * 4,
                    make_float4(kv[0] * inv * suf.x, kv[1] * inv * suf.y,
                                kv[2] * inv * suf.z, kv[3] * inv * suf.w));
            }
            __syncthreads();
        } else {
            const bool fallback = sm_fallback;
            for (int t = warp; t < tile_w; t += Warps) {
                const std::int64_t ko = ((col0 + t_base + t) * a.qk_heads + qhead) * 128;
                float kv[4];
                common::load_bf16x4(kv, a.key_record + ko + wlane * 4);
                float inv = 1.0F;
                if (a.normalize_qk) {
                    float s = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
                    s       = common::warp_sum<32>(s);
                    inv     = rsqrtf(s + common::kLinearQkL2NormEps);
                }
                const float scale_k = inv * (fallback ? 1.0F : sm_suffix_scalar[t]);
                common::store_vec(sm_scaled_key[t] + wlane * 4,
                                  make_float4(kv[0] * scale_k, kv[1] * scale_k, kv[2] * scale_k,
                                              kv[3] * scale_k));
            }
            __syncthreads();
        }

        // 4. Double-buffered streaming sweep over all 128 value rows!
        float decay_vec[kCols];
        if constexpr (IsKda) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) { decay_vec[c] = sm_total_decay[col + c]; }
        } else {
            const float d0 = sm_total_decay[0];
#pragma unroll
            for (int c = 0; c < kCols; ++c) { decay_vec[c] = d0; }
        }
        const bool seq_fallback = (!IsKda) && sm_fallback;

#pragma unroll 1
        for (int base = subgroup; base < 128; base += kSubgroups * RowsPerPass) {
            float next[RowsPerPass][kCols];
            const bool has_next = (base + kSubgroups * RowsPerPass < 128);
            if (has_next && cur_valid) {
#pragma unroll
                for (int r = 0; r < RowsPerPass; ++r) {
                    const int dv_next = base + (RowsPerPass + r) * kSubgroups;
                    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
                        load_state_8_pol<StateLoadPolicy::L2Retained>(next[r], cur_src + dv_next * 128 + col);
                    } else {
                        const float4 v =
                            common::load_state_float4_l2_retained(cur_src + dv_next * 128 + col);
                        next[r][0] = v.x; next[r][1] = v.y;
                        next[r][2] = v.z; next[r][3] = v.w;
                    }
                }
            } else if (has_next) {
#pragma unroll
                for (int r = 0; r < RowsPerPass; ++r) {
#pragma unroll
                    for (int c = 0; c < kCols; ++c) { next[r][c] = 0.0F; }
                }
            }

            if (!seq_fallback) {
#pragma unroll
                for (int r = 0; r < RowsPerPass; ++r) {
#pragma unroll
                    for (int c = 0; c < kCols; ++c) { initial[r][c] *= decay_vec[c]; }
                }
                for (int t = 0; t < tile_w; ++t) {
                    float kv[kCols];
                    if constexpr (kCols == 8) {
                        const float4 k0 = common::load_vec<float4>(sm_scaled_key[t] + col);
                        const float4 k1 = common::load_vec<float4>(sm_scaled_key[t] + col + 4);
                        kv[0] = k0.x; kv[1] = k0.y; kv[2] = k0.z; kv[3] = k0.w;
                        kv[4] = k1.x; kv[5] = k1.y; kv[6] = k1.z; kv[7] = k1.w;
                    } else {
                        const float4 k0 = common::load_vec<float4>(sm_scaled_key[t] + col);
                        kv[0] = k0.x; kv[1] = k0.y; kv[2] = k0.z; kv[3] = k0.w;
                    }
#pragma unroll
                    for (int r = 0; r < RowsPerPass; ++r) {
                        const float delta = sm_delta[t][base + r * kSubgroups];
#pragma unroll
                        for (int c = 0; c < kCols; ++c) {
                            initial[r][c] = fmaf(delta, kv[c], initial[r][c]);
                        }
                    }
                }
            } else {
                for (int t = 0; t < tile_w; ++t) {
                    const float at = sm_alpha_scalar[t];
                    float kv[kCols];
                    if constexpr (kCols == 8) {
                        const float4 k0 = common::load_vec<float4>(sm_scaled_key[t] + col);
                        const float4 k1 = common::load_vec<float4>(sm_scaled_key[t] + col + 4);
                        kv[0] = k0.x; kv[1] = k0.y; kv[2] = k0.z; kv[3] = k0.w;
                        kv[4] = k1.x; kv[5] = k1.y; kv[6] = k1.z; kv[7] = k1.w;
                    } else {
                        const float4 k0 = common::load_vec<float4>(sm_scaled_key[t] + col);
                        kv[0] = k0.x; kv[1] = k0.y; kv[2] = k0.z; kv[3] = k0.w;
                    }
#pragma unroll
                    for (int r = 0; r < RowsPerPass; ++r) {
                        const float delta = sm_delta[t][base + r * kSubgroups];
#pragma unroll
                        for (int c = 0; c < kCols; ++c) {
                            initial[r][c] = fmaf(at, initial[r][c], delta * kv[c]);
                        }
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < RowsPerPass; ++r) {
                store_row(dst_state, base + r * kSubgroups, initial[r]);
                if (has_next) {
#pragma unroll
                    for (int c = 0; c < kCols; ++c) { initial[r][c] = next[r][c]; }
                }
            }
        }
        if (!last_tile) { __syncthreads(); }
    }

    if (warp == 0) {
        publish_conv_tail3(a, row, col0, layer, head, a.value_heads, wlane);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
