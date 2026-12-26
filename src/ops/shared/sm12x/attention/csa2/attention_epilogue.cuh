#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x_attn::csa2 {

inline constexpr int kMaxHostInvRopePairs = 64; // Covers rope_dim <= 128 (DeepSeek-V4.1 uses 64)
inline constexpr float kInvRopeTwoPiF     = 6.2831853071795864769F;
inline constexpr double kInvRopeInvTwoPiD = 0.15915494309189533577;
inline constexpr float kInvRopeInvTwoPiHi = 0.15915493667125701904F;
inline constexpr float kInvRopeInvTwoPiLo = 6.420638316725852e-9F;

inline constexpr std::uint8_t kCsa2PktNone     = 0U;
inline constexpr std::uint8_t kCsa2PktFp8Row   = 1U;
inline constexpr std::uint8_t kCsa2PktMxfp8    = 2U;
inline constexpr std::uint8_t kCsa2PktFp8Block = 3U;

// Cody-Waite FP32 double-word phase reduction exact up to |pos| = 16M (covers pos = 1M with <1e-6 rad
// error and ZERO FP64 instructions). Always computes conjugate (inverse == true) rotation:
//   x0' = x0 * cos - x1 * (-sin) = x0 * cos + x1 * sin  (with cs.y = -sin * attn_scale)
//   x1' = x1 * cos + x0 * (-sin) = x1 * cos - x0 * sin
template <class ArgsT>
__device__ __forceinline__ float2 compute_inv_rope_cs(const ArgsT& a, int pos, int pair) {
    const float fp = static_cast<float>(pos);
    float reduced  = 0.0F;
    if (a.rope_use_host_freq && pair < kMaxHostInvRopePairs) {
        const float hi   = a.rope_freq_2pi_hi[pair];
        const float lo   = a.rope_freq_2pi_lo[pair];
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kInvRopeTwoPiF;
    } else if (a.rope_inv_freq != nullptr) {
        const float freq = a.rope_inv_freq[pair];
        const float hi   = freq * kInvRopeInvTwoPiHi;
        const float lo   = fmaf(freq, kInvRopeInvTwoPiLo, fmaf(freq, kInvRopeInvTwoPiHi, -hi));
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kInvRopeTwoPiF;
    } else {
        const double freq =
            exp(-static_cast<double>(a.rope_log_theta) *
                (2.0 * static_cast<double>(pair) / static_cast<double>(a.rope_dim)));
        const double ang = static_cast<double>(pos) * freq;
        reduced = static_cast<float>(ang - rint(ang * kInvRopeInvTwoPiD) * 6.2831853071795864769);
    }
    float s = 0.0F, c = 1.0F;
    __sincosf(reduced, &s, &c);
    return make_float2(c * a.rope_attn_scale, -s * a.rope_attn_scale);
}

template <class ArgsT>
__device__ __forceinline__ void populate_inv_rope_smem(const ArgsT& a, int q_idx,
                                                       float2* rope_cs_smem, int tid, int threads) {
    if (a.rope_dim <= 0) { return; }
    const int half_r = a.rope_dim >> 1;
    const int qpos   = a.positions[q_idx];
    for (int pair = tid; pair < half_r; pair += threads) {
        rope_cs_smem[pair] = compute_inv_rope_cs(a, qpos, pair);
    }
}

__device__ __forceinline__ void apply_inv_rope_pair(float& x0, float& x1, float2 cs) {
    const float r0 = fmaf(x0, cs.x, -x1 * cs.y);
    const float r1 = fmaf(x1, cs.x, x0 * cs.y);
    x0             = r0;
    x1             = r1;
}

__device__ __forceinline__ void store_u32_streaming(void* dst, unsigned v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst), "r"(v) : "memory");
}

__device__ __forceinline__ void store_u64_streaming(void* dst, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void store_u128_streaming(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w)
                 : "memory");
}

// Zero-fill an empty/inert output slice across BF16 out, optional pkt_bf16, lse_out, and quantized
// out_packet (exact 0 codes and matching zero-row scale convention: 0.0F for Fp8Row/Fp8Block, 127
// for Mxfp8).
template <int HeadGroups, int Threads, class ArgsT>
__device__ __forceinline__ void write_empty_row_d512(const ArgsT& a, int q_idx, int head_base,
                                                     int split, bool is_live, int tid) {
    constexpr int kHeads = 16 * HeadGroups;
    if (a.splits == 1) {
        const bool has_sink = is_live && (a.attn_sink != nullptr);
        if (a.out != nullptr) {
            for (int i = tid; i < kHeads * 64; i += Threads) {
                const int h = i >> 6;
                const int d = (i & 63) << 3;
                common::store_vec(
                    a.out + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
        }
        if (a.pkt_bf16 != nullptr) {
            for (int i = tid; i < kHeads * 64; i += Threads) {
                const int h = i >> 6;
                const int d = (i & 63) << 3;
                common::store_vec(
                    a.pkt_bf16 +
                        (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
        }
        if (a.pkt_kind != kCsa2PktNone) {
            for (int i = tid; i < kHeads * 32; i += Threads) {
                const int h = i >> 5;
                const int d = (i & 31) << 4;
                common::store_vec(
                    a.pkt_codes +
                        (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
            if (a.pkt_kind == kCsa2PktFp8Row) {
                if (tid < kHeads) {
                    const int h = head_base + tid;
                    if ((h % a.pkt_heads_per_tok) == 0) {
                        const std::int64_t pkt_tok =
                            static_cast<std::int64_t>(q_idx) * a.pkt_groups +
                            (h / a.pkt_heads_per_tok);
                        static_cast<float*>(a.pkt_scales)[pkt_tok] = 0.0F;
                    }
                }
            } else if (a.pkt_kind == kCsa2PktMxfp8) {
                for (int i = tid; i < kHeads * 16; i += Threads) {
                    const int h = head_base + (i >> 4);
                    const int g = i & 15;
                    static_cast<std::uint8_t*>(a.pkt_scales)
                        [(static_cast<std::int64_t>(q_idx) * a.query_heads + h) * 16 + g] = 127U;
                }
            } else if (a.pkt_kind == kCsa2PktFp8Block) {
                for (int i = tid; i < kHeads * 4; i += Threads) {
                    const int h        = head_base + (i >> 2);
                    const int b4       = i & 3;
                    const int pkt_tok  = q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
                    const int kb       = (h % a.pkt_heads_per_tok) * 4 + b4;
                    static_cast<float*>(a.pkt_scales)[static_cast<std::int64_t>(kb) * a.pkt_tokens +
                                                      pkt_tok] = 0.0F;
                }
            }
        }
        if (a.lse_out != nullptr && tid < kHeads) {
            const int h = head_base + tid;
            a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + h] =
                has_sink ? a.attn_sink[h] : kNegInf;
        }
    } else if (tid < kHeads) {
        const int h = head_base + tid;
        a.partial_lse[(static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads + h] =
            kNegInf;
    }
}

// ============================================================================
// Register-in-place Epilogue for Layout A (`csa2_attention_mma_d512_kernel`):
//   acc[n][2*j], acc[n][2*j+1] hold consecutive dims (d, d+1) at:
//     d = part * DPerPart + n * 8 + col * 2,  for n in [0, PvNSteps), j in {0, 1}.
//   Zero inner-loop registers/SMEM/occupancy overhead; reuses dyn_shared[0..] after KV loop.
// ============================================================================
template <int HeadGroups, int Parts, int PvNSteps, class ArgsT, class SyncFn>
__device__ __forceinline__ void emit_mma_epilogue_layout_a(
    const ArgsT& a, float (&acc)[PvNSteps][4], const float* s_alpha, unsigned char* dyn_shared,
    int ep_q_idx, int ep_first_head, int ep_split, int group, int part, int row, int col,
    SyncFn&& heads_sync) {
    constexpr int DPerPart = 512 / Parts;
    const auto* rope_cs    = reinterpret_cast<const float2*>(dyn_shared);

    if (a.splits > 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h     = ep_first_head + row + j * 8;
            const float inv = s_alpha[group * 16 + row + j * 8];
            const std::int64_t prow =
                (static_cast<std::int64_t>(ep_q_idx) * a.splits + ep_split) * a.query_heads + h;
            __nv_bfloat16* dst_row = a.partial_o + prow * 512;
#pragma unroll
            for (int n = 0; n < PvNSteps; ++n) {
                const unsigned p0  = common::pack_bf16x2(acc[n][2 * j] * inv, acc[n][2 * j + 1] * inv);
                const unsigned p1  = __shfl_xor_sync(0xffffffffU, p0, 1);
                if ((col & 1) == 0) {
                    const int d = part * DPerPart + n * 8 + col * 2;
                    store_u64_streaming(dst_row + d, make_uint2(p0, p1));
                }
            }
        }
        return;
    }

    // 1. Apply softmax inv scale + optional in-register tail inverse_rope in-place on `acc`.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float inv = s_alpha[group * 16 + row + j * 8];
#pragma unroll
        for (int n = 0; n < PvNSteps; ++n) {
            float x0    = acc[n][2 * j] * inv;
            float x1    = acc[n][2 * j + 1] * inv;
            const int d = part * DPerPart + n * 8 + col * 2;
            if (a.rope_dim > 0 && d >= a.rope_offset) {
                apply_inv_rope_pair(x0, x1, rope_cs[(d - a.rope_offset) >> 1]);
            }
            acc[n][2 * j]     = x0;
            acc[n][2 * j + 1] = x1;
        }
    }

    // 2. Write BF16 output(s) when requested (coalesced 64-bit streaming stores!).
    if (a.out != nullptr || a.pkt_bf16 != nullptr) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = ep_first_head + row + j * 8;
            const std::int64_t row_off =
                (static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h) * 512;
#pragma unroll
            for (int n = 0; n < PvNSteps; ++n) {
                const unsigned p0 = common::pack_bf16x2(acc[n][2 * j], acc[n][2 * j + 1]);
                const unsigned p1 = __shfl_xor_sync(0xffffffffU, p0, 1);
                if ((col & 1) == 0) {
                    const int d = part * DPerPart + n * 8 + col * 2;
                    if (a.out != nullptr) { store_u64_streaming(a.out + row_off + d, make_uint2(p0, p1)); }
                    if (a.pkt_bf16 != nullptr) {
                        store_u64_streaming(a.pkt_bf16 + row_off + d, make_uint2(p0, p1));
                    }
                }
            }
        }
    }

    // 3. Optional fused quantized ActivationPacket emission directly from registers!
    if (a.pkt_kind == kCsa2PktNone) { return; }

    if (a.pkt_kind == kCsa2PktMxfp8) {
        // 32 consecutive elements = 4 consecutive `n` tiles x 4 `col` lanes (0 SMEM, 0 barriers!).
        auto* sc_out = static_cast<std::uint8_t*>(a.pkt_scales);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = ep_first_head + row + j * 8;
            const std::int64_t row_idx =
                static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
#pragma unroll
            for (int g = 0; g < PvNSteps; g += 4) {
                float amax = 0.0F;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    amax = fmaxf(amax, fmaxf(fabsf(acc[g + k][2 * j]), fabsf(acc[g + k][2 * j + 1])));
                }
                amax = common::warp_max<4>(amax);
                const auto sc = common::fp8_ue8m0_scale(amax);
                const int d0  = part * DPerPart + g * 8;
                if (col == 0) { sc_out[row_idx * 16 + (d0 >> 5)] = sc.scale; }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::uint32_t c2 = common::fp8_quant_code2(
                        acc[g + k][2 * j], acc[g + k][2 * j + 1], sc.inverse_scale);
                    const std::uint32_t c2_hi = __shfl_xor_sync(0xffffffffU, c2, 1);
                    if ((col & 1) == 0) {
                        const int d = d0 + k * 8 + col * 2;
                        store_u32_streaming(a.pkt_codes + row_idx * 512 + d, c2 | (c2_hi << 16));
                    }
                }
            }
        }
        return;
    }

    if (a.pkt_kind == kCsa2PktFp8Block) {
        // 128 consecutive elements = 16 consecutive `n` tiles x 4 `col` lanes (0 SMEM, 0 barriers!).
        auto* sc_out = static_cast<float*>(a.pkt_scales);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h            = ep_first_head + row + j * 8;
            const std::int64_t row_idx = static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
            const int pkt_tok      = ep_q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
            const int h_in_pkt     = h % a.pkt_heads_per_tok;
#pragma unroll
            for (int blk = 0; blk < PvNSteps; blk += 16) {
                float amax = 0.0F;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    amax =
                        fmaxf(amax, fmaxf(fabsf(acc[blk + k][2 * j]), fabsf(acc[blk + k][2 * j + 1])));
                }
                amax              = common::warp_max<4>(amax);
                const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
                const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
                const int d0      = part * DPerPart + blk * 8;
                if (col == 0) {
                    const int kb = h_in_pkt * 4 + (d0 >> 7);
                    sc_out[static_cast<std::int64_t>(kb) * a.pkt_tokens + pkt_tok] = scale;
                }
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const std::uint32_t c2 = common::fp8_quant_code2(
                        acc[blk + k][2 * j], acc[blk + k][2 * j + 1], inv_s);
                    const std::uint32_t c2_hi = __shfl_xor_sync(0xffffffffU, c2, 1);
                    if ((col & 1) == 0) {
                        const int d = d0 + k * 8 + col * 2;
                        store_u32_streaming(a.pkt_codes + row_idx * 512 + d, c2 | (c2_hi << 16));
                    }
                }
            }
        }
        return;
    }

    // kCsa2PktFp8Row: per-packet-token FP32 scale over `pkt_heads_per_tok * 512` elements!
    auto* smem_hmax = reinterpret_cast<float*>(dyn_shared + 2048); // disjoint from rope_cs & s_alpha!
    auto* sc_out    = static_cast<float*>(a.pkt_scales);

    if (a.pkt_heads_per_tok == 8) {
        // Fast path for DeepSeek-V4.1 wo_a (K_g = 4096 = 8 heads = exact half of 16-head HeadGroup!)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float amax = 0.0F;
#pragma unroll
            for (int n = 0; n < PvNSteps; ++n) {
                amax = fmaxf(amax, fmaxf(fabsf(acc[n][2 * j]), fabsf(acc[n][2 * j + 1])));
            }
            amax = common::warp_max<32>(amax);
            if (row == 0 && col == 0) { smem_hmax[(group * 2 + j) * Parts + part] = amax; }
        }
        heads_sync();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float amax = smem_hmax[(group * 2 + j) * Parts + 0];
#pragma unroll
            for (int p = 1; p < Parts; ++p) {
                amax = fmaxf(amax, smem_hmax[(group * 2 + j) * Parts + p]);
            }
            const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
            const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
            const int h       = ep_first_head + row + j * 8;
            const std::int64_t row_idx =
                static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
            if (part == 0 && row == 0 && col == 0) {
                const std::int64_t pkt_tok =
                    static_cast<std::int64_t>(ep_q_idx) * a.pkt_groups + (h >> 3);
                sc_out[pkt_tok] = scale;
            }
#pragma unroll
            for (int n = 0; n < PvNSteps; ++n) {
                const std::uint32_t c2 =
                    common::fp8_quant_code2(acc[n][2 * j], acc[n][2 * j + 1], inv_s);
                const std::uint32_t c2_hi = __shfl_xor_sync(0xffffffffU, c2, 1);
                if ((col & 1) == 0) {
                    const int d = part * DPerPart + n * 8 + col * 2;
                    store_u32_streaming(a.pkt_codes + row_idx * 512 + d, c2 | (c2_hi << 16));
                }
            }
        }
        return;
    }

    // General Fp8Row path for any pkt_heads_per_tok dividing 16 * HeadGroups
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float amax = 0.0F;
#pragma unroll
        for (int n = 0; n < PvNSteps; ++n) {
            amax = fmaxf(amax, fmaxf(fabsf(acc[n][2 * j]), fabsf(acc[n][2 * j + 1])));
        }
        amax = common::warp_max<4>(amax);
        if (col == 0) { smem_hmax[(group * 16 + row + j * 8) * Parts + part] = amax; }
    }
    if (a.pkt_heads_per_tok <= 16) { heads_sync(); }
    else { __syncthreads(); }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h_local  = group * 16 + row + j * 8;
        const int pkt_base = (h_local / a.pkt_heads_per_tok) * a.pkt_heads_per_tok;
        float amax         = 0.0F;
        for (int hh = 0; hh < a.pkt_heads_per_tok; ++hh) {
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                amax = fmaxf(amax, smem_hmax[(pkt_base + hh) * Parts + p]);
            }
        }
        const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
        const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
        const int h       = ep_first_head + row + j * 8;
        const std::int64_t row_idx = static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
        if (part == 0 && col == 0 && (h_local == pkt_base)) {
            const std::int64_t pkt_tok = static_cast<std::int64_t>(ep_q_idx) * a.pkt_groups +
                                         (h / a.pkt_heads_per_tok);
            sc_out[pkt_tok] = scale;
        }
#pragma unroll
        for (int n = 0; n < PvNSteps; ++n) {
            const std::uint32_t c2 =
                common::fp8_quant_code2(acc[n][2 * j], acc[n][2 * j + 1], inv_s);
            const std::uint32_t c2_hi = __shfl_xor_sync(0xffffffffU, c2, 1);
            if ((col & 1) == 0) {
                const int d = part * DPerPart + n * 8 + col * 2;
                store_u32_streaming(a.pkt_codes + row_idx * 512 + d, c2 | (c2_hi << 16));
            }
        }
    }
}

// ============================================================================
// Register-in-place Epilogue for Layout B (`Parts == 4` or `Parts == 2`):
//   For n in [0, NPairs), j in {0, 1} (`DPerPart = 512 / Parts`, `NPairs = DPerPart / 16`):
//     d = part * DPerPart + n * 16 + col * 4
//     (d+0, d+1) = (acc[2*n][2*j],   acc[2*n+1][2*j])
//     (d+2, d+3) = (acc[2*n][2*j+1], acc[2*n+1][2*j+1])
//   Produces contiguous 8B BF16 (`uint2`) and 4B FP8 (`uint32_t`) streaming stores!
// ============================================================================
template <int HeadGroups, int Parts = 4, class ArgsT, class SyncFn>
__device__ __forceinline__ void emit_mma_epilogue_layout_b(
    const ArgsT& a, float (&acc)[64 / Parts][4], const float* s_alpha, unsigned char* dyn_shared,
    int ep_q_idx, int ep_first_head, int ep_split, int group, int part, int row, int col,
    SyncFn&& heads_sync) {
    static_assert(Parts == 2 || Parts == 4);
    constexpr int DPerPart = 512 / Parts;
    constexpr int NPairs   = DPerPart / 16; // 8 for Parts=4, 16 for Parts=2
    const auto* rope_cs    = reinterpret_cast<const float2*>(dyn_shared);

    if (a.splits > 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h     = ep_first_head + row + j * 8;
            const float inv = s_alpha[group * 16 + row + j * 8];
            __nv_bfloat16* dst_row =
                a.partial_o +
                ((static_cast<std::int64_t>(ep_q_idx) * a.splits + ep_split) * a.query_heads + h) *
                    512;
#pragma unroll
            for (int n = 0; n < NPairs; ++n) {
                const int d = part * DPerPart + n * 16 + col * 4;
                const unsigned lo =
                    common::pack_bf16x2(acc[2 * n][2 * j] * inv, acc[2 * n + 1][2 * j] * inv);
                const unsigned hi = common::pack_bf16x2(acc[2 * n][2 * j + 1] * inv,
                                                        acc[2 * n + 1][2 * j + 1] * inv);
                common::store_vec(dst_row + d, make_uint2(lo, hi));
            }
        }
        return;
    }

    // 1. Apply softmax inv scale + optional in-register tail inverse_rope in-place on `acc`.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float inv = s_alpha[group * 16 + row + j * 8];
#pragma unroll
        for (int n = 0; n < NPairs; ++n) {
            float x0    = acc[2 * n][2 * j] * inv;
            float x1    = acc[2 * n + 1][2 * j] * inv;
            float x2    = acc[2 * n][2 * j + 1] * inv;
            float x3    = acc[2 * n + 1][2 * j + 1] * inv;
            const int d = part * DPerPart + n * 16 + col * 4;
            if (a.rope_dim > 0) {
                if (d >= a.rope_offset) {
                    apply_inv_rope_pair(x0, x1, rope_cs[(d - a.rope_offset) >> 1]);
                }
                if (d + 2 >= a.rope_offset) {
                    apply_inv_rope_pair(x2, x3, rope_cs[(d + 2 - a.rope_offset) >> 1]);
                }
            }
            acc[2 * n][2 * j]         = x0;
            acc[2 * n + 1][2 * j]     = x1;
            acc[2 * n][2 * j + 1]     = x2;
            acc[2 * n + 1][2 * j + 1] = x3;
        }
    }

    // 2. Write BF16 output(s) when requested (skipped when a.out == nullptr!).
    if (a.out != nullptr || a.pkt_bf16 != nullptr) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = ep_first_head + row + j * 8;
            const std::int64_t row_off =
                (static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h) * 512;
#pragma unroll
            for (int n = 0; n < NPairs; ++n) {
                const int d       = part * DPerPart + n * 16 + col * 4;
                const unsigned lo = common::pack_bf16x2(acc[2 * n][2 * j], acc[2 * n + 1][2 * j]);
                const unsigned hi =
                    common::pack_bf16x2(acc[2 * n][2 * j + 1], acc[2 * n + 1][2 * j + 1]);
                if (a.out != nullptr) { store_u64_streaming(a.out + row_off + d, make_uint2(lo, hi)); }
                if (a.pkt_bf16 != nullptr) {
                    store_u64_streaming(a.pkt_bf16 + row_off + d, make_uint2(lo, hi));
                }
            }
        }
    }

    if (a.pkt_kind == kCsa2PktNone) { return; }

    // 3. Fused quantized ActivationPacket emission directly from registers!
    if (a.pkt_kind == kCsa2PktMxfp8) {
        // 32 consecutive elements = pair (n = 2*g, 2*g+1) across 4 `col` lanes!
        auto* sc_out = static_cast<std::uint8_t*>(a.pkt_scales);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = ep_first_head + row + j * 8;
            const std::int64_t row_idx =
                static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
#pragma unroll
            for (int g = 0; g < NPairs / 2; ++g) {
                const int n0 = 2 * g;
                const int n1 = 2 * g + 1;
                float amax   = fmaxf(
                    fmaxf(fmaxf(fabsf(acc[2 * n0][2 * j]), fabsf(acc[2 * n0 + 1][2 * j])),
                          fmaxf(fabsf(acc[2 * n0][2 * j + 1]), fabsf(acc[2 * n0 + 1][2 * j + 1]))),
                    fmaxf(fmaxf(fabsf(acc[2 * n1][2 * j]), fabsf(acc[2 * n1 + 1][2 * j])),
                          fmaxf(fabsf(acc[2 * n1][2 * j + 1]), fabsf(acc[2 * n1 + 1][2 * j + 1]))));
                amax          = common::warp_max<4>(amax);
                const auto sc = common::fp8_ue8m0_scale(amax);
                const int d0  = part * DPerPart + g * 32;
                if (col == 0) { sc_out[row_idx * 16 + (d0 >> 5)] = sc.scale; }
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int n = n0 + k;
                    const int d = part * DPerPart + n * 16 + col * 4;
                    const std::uint32_t lo =
                        common::fp8_quant_code2(acc[2 * n][2 * j], acc[2 * n + 1][2 * j],
                                                sc.inverse_scale);
                    const std::uint32_t hi =
                        common::fp8_quant_code2(acc[2 * n][2 * j + 1], acc[2 * n + 1][2 * j + 1],
                                                sc.inverse_scale);
                    store_u32_streaming(a.pkt_codes + row_idx * 512 + d, lo | (hi << 16));
                }
            }
        }
        return;
    }

    if (a.pkt_kind == kCsa2PktFp8Block) {
        // Each 128-element sub-block (8 pairs) == 1 Fp8Block! (0 SMEM, 0 barriers!)
        auto* sc_out            = static_cast<float*>(a.pkt_scales);
        constexpr int kBlksPart = NPairs / 8; // 1 for Parts=4, 2 for Parts=2
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h            = ep_first_head + row + j * 8;
            const std::int64_t row_idx = static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
            const int pkt_tok      = ep_q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
#pragma unroll
            for (int sb = 0; sb < kBlksPart; ++sb) {
                const int kb = (h % a.pkt_heads_per_tok) * 4 + part * kBlksPart + sb;
                float amax   = 0.0F;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int nn = sb * 8 + n;
                    amax         = fmaxf(
                        amax,
                        fmaxf(fmaxf(fabsf(acc[2 * nn][2 * j]), fabsf(acc[2 * nn + 1][2 * j])),
                              fmaxf(fabsf(acc[2 * nn][2 * j + 1]),
                                    fabsf(acc[2 * nn + 1][2 * j + 1]))));
                }
                amax              = common::warp_max<4>(amax);
                const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
                const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
                if (col == 0) {
                    sc_out[static_cast<std::int64_t>(kb) * a.pkt_tokens + pkt_tok] = scale;
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int nn = sb * 8 + n;
                    const int d  = part * DPerPart + nn * 16 + col * 4;
                    const std::uint32_t lo =
                        common::fp8_quant_code2(acc[2 * nn][2 * j], acc[2 * nn + 1][2 * j], inv_s);
                    const std::uint32_t hi = common::fp8_quant_code2(
                        acc[2 * nn][2 * j + 1], acc[2 * nn + 1][2 * j + 1], inv_s);
                    store_u32_streaming(a.pkt_codes + row_idx * 512 + d, lo | (hi << 16));
                }
            }
        }
        return;
    }

    // kCsa2PktFp8Row
    auto* smem_hmax = reinterpret_cast<float*>(dyn_shared + 2048);
    auto* sc_out    = static_cast<float*>(a.pkt_scales);

    if (a.pkt_heads_per_tok == 8) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float amax = 0.0F;
#pragma unroll
            for (int n = 0; n < NPairs; ++n) {
                amax = fmaxf(
                    amax,
                    fmaxf(fmaxf(fabsf(acc[2 * n][2 * j]), fabsf(acc[2 * n + 1][2 * j])),
                          fmaxf(fabsf(acc[2 * n][2 * j + 1]), fabsf(acc[2 * n + 1][2 * j + 1]))));
            }
            amax = common::warp_max<32>(amax);
            if (row == 0 && col == 0) { smem_hmax[(group * 2 + j) * Parts + part] = amax; }
        }
        heads_sync();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float amax = smem_hmax[(group * 2 + j) * Parts + 0];
#pragma unroll
            for (int p = 1; p < Parts; ++p) {
                amax = fmaxf(amax, smem_hmax[(group * 2 + j) * Parts + p]);
            }
            const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
            const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
            const int h       = ep_first_head + row + j * 8;
            const std::int64_t row_idx =
                static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
            if (part == 0 && row == 0 && col == 0) {
                const std::int64_t pkt_tok =
                    static_cast<std::int64_t>(ep_q_idx) * a.pkt_groups + (h >> 3);
                sc_out[pkt_tok] = scale;
            }
#pragma unroll
            for (int n = 0; n < NPairs; ++n) {
                const int d = part * DPerPart + n * 16 + col * 4;
                const std::uint32_t lo =
                    common::fp8_quant_code2(acc[2 * n][2 * j], acc[2 * n + 1][2 * j], inv_s);
                const std::uint32_t hi =
                    common::fp8_quant_code2(acc[2 * n][2 * j + 1], acc[2 * n + 1][2 * j + 1], inv_s);
                store_u32_streaming(a.pkt_codes + row_idx * 512 + d, lo | (hi << 16));
            }
        }
        return;
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float amax = 0.0F;
#pragma unroll
        for (int n = 0; n < NPairs; ++n) {
            amax = fmaxf(
                amax,
                fmaxf(fmaxf(fabsf(acc[2 * n][2 * j]), fabsf(acc[2 * n + 1][2 * j])),
                      fmaxf(fabsf(acc[2 * n][2 * j + 1]), fabsf(acc[2 * n + 1][2 * j + 1]))));
        }
        amax = common::warp_max<4>(amax);
        if (col == 0) { smem_hmax[(group * 16 + row + j * 8) * Parts + part] = amax; }
    }
    if (a.pkt_heads_per_tok <= 16) { heads_sync(); }
    else { __syncthreads(); }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h_local  = group * 16 + row + j * 8;
        const int pkt_base = (h_local / a.pkt_heads_per_tok) * a.pkt_heads_per_tok;
        float amax         = 0.0F;
        for (int hh = 0; hh < a.pkt_heads_per_tok; ++hh) {
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                amax = fmaxf(amax, smem_hmax[(pkt_base + hh) * Parts + p]);
            }
        }
        const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
        const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
        const int h       = ep_first_head + row + j * 8;
        const std::int64_t row_idx = static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h;
        if (part == 0 && col == 0 && (h_local == pkt_base)) {
            const std::int64_t pkt_tok = static_cast<std::int64_t>(ep_q_idx) * a.pkt_groups +
                                         (h / a.pkt_heads_per_tok);
            sc_out[pkt_tok] = scale;
        }
#pragma unroll
        for (int n = 0; n < NPairs; ++n) {
            const int d = part * DPerPart + n * 16 + col * 4;
            const std::uint32_t lo =
                common::fp8_quant_code2(acc[2 * n][2 * j], acc[2 * n + 1][2 * j], inv_s);
            const std::uint32_t hi =
                common::fp8_quant_code2(acc[2 * n][2 * j + 1], acc[2 * n + 1][2 * j + 1], inv_s);
            store_u32_streaming(a.pkt_codes + row_idx * 512 + d, lo | (hi << 16));
        }
    }
}

} // namespace ninfer::ops::sm12x_attn::csa2
