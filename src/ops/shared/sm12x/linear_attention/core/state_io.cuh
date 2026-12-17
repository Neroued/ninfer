#pragma once

#include "ninfer/context/types.h"
#include "common/linear_attention/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::linear_attn {

inline constexpr std::int64_t kInvalidStateOffset =
    static_cast<std::int64_t>(context::kInvalidByteOffset);

__device__ __forceinline__ bool is_valid_state_offset(std::int64_t off) noexcept {
    return off != kInvalidStateOffset;
}

enum class StateLoadPolicy : int {
    Cached     = 0, // Standard L1/L2 cached load (optimal when working set fits in L2)
    L2Retained = 1, // ld.global.cg.L2::cache_hint(evict_last): retains line in L2 for in-place RMW
    NoAllocL1  = 2, // ld.global.L1::no_allocate: bypasses L1 for pure read-only sweeps
};

// 128-bit coalesced load of 4 consecutive state elements (16B for FP32, 8B for BF16).
template <StateLoadPolicy LoadPol, class StateT>
__device__ __forceinline__ void load_state_4(float (&dst)[4], const StateT* ptr) {
    if constexpr (std::is_same_v<StateT, float>) {
        float4 v;
        if constexpr (LoadPol == StateLoadPolicy::L2Retained) {
            v = common::load_state_float4_l2_retained(ptr);
        } else if constexpr (LoadPol == StateLoadPolicy::NoAllocL1) {
            asm volatile("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "l"(ptr));
        } else {
            v = common::load_vec<float4>(ptr);
        }
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        uint2 v;
        if constexpr (LoadPol == StateLoadPolicy::L2Retained) {
            const std::uint64_t pol = common::l2_retained_policy();
            asm volatile("ld.global.cg.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(v.x), "=r"(v.y)
                         : "l"(ptr), "l"(pol));
        } else if constexpr (LoadPol == StateLoadPolicy::NoAllocL1) {
            asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                         : "=r"(v.x), "=r"(v.y)
                         : "l"(ptr));
        } else {
            v = common::load_vec<uint2>(ptr);
        }
        const float2 p0 = common::bf16x2_bits_to_float2(v.x);
        const float2 p1 = common::bf16x2_bits_to_float2(v.y);
        dst[0] = p0.x; dst[1] = p0.y; dst[2] = p1.x; dst[3] = p1.y;
    }
}

// 128-bit coalesced store of 4 consecutive state elements (16B for FP32, 8B for BF16).
template <bool Streaming, class StateT>
__device__ __forceinline__ void store_state_4(StateT* ptr, const float (&src)[4]) {
    if constexpr (std::is_same_v<StateT, float>) {
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr), "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3])
                         : "memory");
        } else {
            common::store_vec(ptr, make_float4(src[0], src[1], src[2], src[3]));
        }
    } else {
        const uint2 v{common::pack_bf16x2(src[0], src[1]), common::pack_bf16x2(src[2], src[3])};
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                         :
                         : "l"(ptr), "r"(v.x), "r"(v.y)
                         : "memory");
        } else {
            common::store_vec(ptr, v);
        }
    }
}

// 128-bit coalesced load of 8 consecutive state elements (16B single LDG.128 for BF16,
// 32B dual LDG.128 for FP32).
template <StateLoadPolicy LoadPol, class StateT>
__device__ __forceinline__ void load_state_8_pol(float (&dst)[8], const StateT* ptr) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        uint4 v;
        if constexpr (LoadPol == StateLoadPolicy::L2Retained) {
            const std::uint64_t pol = common::l2_retained_policy();
            asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr), "l"(pol));
        } else if constexpr (LoadPol == StateLoadPolicy::NoAllocL1) {
            asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr));
        } else {
            v = common::load_vec<uint4>(ptr);
        }
        const float2 p0 = common::bf16x2_bits_to_float2(v.x);
        const float2 p1 = common::bf16x2_bits_to_float2(v.y);
        const float2 p2 = common::bf16x2_bits_to_float2(v.z);
        const float2 p3 = common::bf16x2_bits_to_float2(v.w);
        dst[0] = p0.x; dst[1] = p0.y;
        dst[2] = p1.x; dst[3] = p1.y;
        dst[4] = p2.x; dst[5] = p2.y;
        dst[6] = p3.x; dst[7] = p3.y;
    } else {
        float a[4], b[4];
        load_state_4<LoadPol>(a, ptr);
        load_state_4<LoadPol>(b, ptr + 4);
        dst[0] = a[0]; dst[1] = a[1]; dst[2] = a[2]; dst[3] = a[3];
        dst[4] = b[0]; dst[5] = b[1]; dst[6] = b[2]; dst[7] = b[3];
    }
}

template <bool NoAllocL1, class StateT>
__device__ __forceinline__ void load_state_8(float (&dst)[8], const StateT* ptr) {
    load_state_8_pol<NoAllocL1 ? StateLoadPolicy::NoAllocL1 : StateLoadPolicy::Cached>(dst, ptr);
}

// 128-bit coalesced store of 8 consecutive state elements (16B for BF16, 32B dual-issue for FP32).
template <bool Streaming, class StateT>
__device__ __forceinline__ void store_state_8(StateT* ptr, const float (&src)[8]) {
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        const uint4 v{
            common::pack_bf16x2(src[0], src[1]),
            common::pack_bf16x2(src[2], src[3]),
            common::pack_bf16x2(src[4], src[5]),
            common::pack_bf16x2(src[6], src[7]),
        };
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                         : "memory");
        } else {
            common::store_vec(ptr, v);
        }
    } else {
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr), "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3])
                         : "memory");
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr + 4), "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7])
                         : "memory");
        } else {
            common::store_vec(ptr, make_float4(src[0], src[1], src[2], src[3]));
            common::store_vec(ptr + 4, make_float4(src[4], src[5], src[6], src[7]));
        }
    }
}

// 128-bit load of 8 consecutive BF16 values into float[8] (+ raw uint4 bits for exact record write).
__device__ __forceinline__ uint4 load_bf16_8(float (&dst)[8], const __nv_bfloat16* ptr) {
    const uint4 v   = common::load_vec<uint4>(ptr);
    const float2 p0 = common::bf16x2_bits_to_float2(v.x);
    const float2 p1 = common::bf16x2_bits_to_float2(v.y);
    const float2 p2 = common::bf16x2_bits_to_float2(v.z);
    const float2 p3 = common::bf16x2_bits_to_float2(v.w);
    dst[0] = p0.x; dst[1] = p0.y;
    dst[2] = p1.x; dst[3] = p1.y;
    dst[4] = p2.x; dst[5] = p2.y;
    dst[6] = p3.x; dst[7] = p3.y;
    return v;
}

// 64-bit load of 4 consecutive BF16 values into float[4].
__device__ __forceinline__ uint2 load_bf16_4(float (&dst)[4], const __nv_bfloat16* ptr) {
    const uint2 v   = common::load_vec<uint2>(ptr);
    const float2 p0 = common::bf16x2_bits_to_float2(v.x);
    const float2 p1 = common::bf16x2_bits_to_float2(v.y);
    dst[0] = p0.x; dst[1] = p0.y;
    dst[2] = p1.x; dst[3] = p1.y;
    return v;
}

__device__ __forceinline__ void store_uint4_streaming(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void store_float4_streaming(float* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

// Coalesced 128-bit load of [DV, 128] external state into MMA S^T[key, value] register layout
// across consumer warps (warp w owns value cols [w*8 .. w*8+7], all 128 keys), reusing
// an already-allocated TileRows x 132 float scratch region in sm.stage with
// zero bank conflicts (stride = 132 floats per row).
template <int DV, int kThreads, int TileRows = 16, class StateT,
          StateLoadPolicy LoadPol = StateLoadPolicy::Cached>
__device__ __forceinline__ void
load_state_mma_coalesced(float (&state)[8][4], const StateT* state_in, bool valid_src,
                         int value_start, int warp, int lane, int tid, float* sm_tile) {
    constexpr int kConsumers = DV / 8;
    constexpr int kStride    = 132;
    constexpr int kTileRows  = DV < TileRows ? DV : TileRows;
    if (!valid_src) {
        if (warp < kConsumers) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                state[mi][0] = 0.0F;
                state[mi][1] = 0.0F;
                state[mi][2] = 0.0F;
                state[mi][3] = 0.0F;
            }
        }
        return;
    }
    const int g = lane / 4;
    const int t = lane & 3;
    for (int v_blk = 0; v_blk < DV; v_blk += kTileRows) {
        constexpr int kVecs = kTileRows * 16;
        for (int idx = tid; idx < kVecs; idx += kThreads) {
            const int r   = idx >> 4;
            const int col = (idx & 15) << 3;
            float vals[8];
            load_state_8_pol<LoadPol>(vals, state_in + (value_start + v_blk + r) * 128 + col);
            float* dst = sm_tile + r * kStride + col;
            common::store_vec(dst, make_float4(vals[0], vals[1], vals[2], vals[3]));
            common::store_vec(dst + 4, make_float4(vals[4], vals[5], vals[6], vals[7]));
        }
        __syncthreads();
        if (warp < kConsumers) {
            const int local_v = warp * 8 - v_blk;
            if (local_v >= 0 && local_v < kTileRows) {
                const int vr = local_v + 2 * t;
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const int key = mi * 16 + g;
                    state[mi][0]  = sm_tile[vr * kStride + key];
                    state[mi][1]  = sm_tile[(vr + 1) * kStride + key];
                    state[mi][2]  = sm_tile[vr * kStride + key + 8];
                    state[mi][3]  = sm_tile[(vr + 1) * kStride + key + 8];
                }
            }
        }
        __syncthreads();
    }
}

// Inverse of load_state_mma_coalesced: MMA registers -> SMEM transpose -> 128-bit coalesced store.
template <int DV, int kThreads, bool Streaming, int TileRows = 16, class StateT>
__device__ __forceinline__ void
store_state_mma_coalesced(const float (&state)[8][4], StateT* state_out, int value_start, int warp,
                          int lane, int tid, float* sm_tile) {
    constexpr int kConsumers = DV / 8;
    constexpr int kStride    = 132;
    constexpr int kTileRows  = DV < TileRows ? DV : TileRows;
    const int g              = lane / 4;
    const int t              = lane & 3;
    for (int v_blk = 0; v_blk < DV; v_blk += kTileRows) {
        if (warp < kConsumers) {
            const int local_v = warp * 8 - v_blk;
            if (local_v >= 0 && local_v < kTileRows) {
                const int vr = local_v + 2 * t;
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const int key                         = mi * 16 + g;
                    sm_tile[vr * kStride + key]           = state[mi][0];
                    sm_tile[(vr + 1) * kStride + key]     = state[mi][1];
                    sm_tile[vr * kStride + key + 8]       = state[mi][2];
                    sm_tile[(vr + 1) * kStride + key + 8] = state[mi][3];
                }
            }
        }
        __syncthreads();
        constexpr int kVecs = kTileRows * 16;
        for (int idx = tid; idx < kVecs; idx += kThreads) {
            const int r      = idx >> 4;
            const int col    = (idx & 15) << 3;
            const float* src = sm_tile + r * kStride + col;
            const float4 lo  = common::load_vec<float4>(src);
            const float4 hi  = common::load_vec<float4>(src + 4);
            const float vals[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            store_state_8<Streaming>(state_out + (value_start + v_blk + r) * 128 + col, vals);
        }
        __syncthreads();
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
