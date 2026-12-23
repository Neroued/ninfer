#pragma once

#include "ninfer/ops/moe/types.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/moe/core/activation.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe::exl3 {

// Exact EXL3 mul1 codebook constants (bit-exact to reference.cpp decode_exl3_mul1_code_f32):
//   x        = code * 0x83DCD12Du
//   byte_sum = sum of 4 unsigned bytes of x  (in [0, 1020])
//   h        = fp16(0x6400 + byte_sum)       (exact integer 1024 + byte_sum in [1024, 2044])
//   q        = fma(h, fp16(0x1EEE), fp16(0xC931))
inline constexpr std::uint32_t kMul1Multiplier = 0x83DCD12DU;
inline constexpr std::uint32_t kMul1Fp16Base   = 0x6400U;
// fp16(0x1EEE) = 1774 / 262144 = 0.00676727294921875f (exact)
inline constexpr float kMul1InvScale = 1774.0F / 262144.0F;
// fp16(0xC931) = -1329 / 128 = -10.3828125f (exact)
inline constexpr float kMul1Bias = -1329.0F / 128.0F;

// INT8 direct quantization of mul1:
//   s = ((byte_sum + 2) >> 2) - 128  in [-128, +127] (zero clamping)
//   E[byte_sum | s] = 4 * (s + 128) - 0.5 = 4 * s + 511.5
//   q ~= (4 * kMul1InvScale) * s + ((1024 + 511.5) * kMul1InvScale + kMul1Bias)
inline constexpr float kMul1Int8Scale = 4.0F * kMul1InvScale;
inline constexpr float kMul1Int8Bias  = 1535.5F * kMul1InvScale + kMul1Bias;

inline constexpr float kInvSqrt128 = 0.08838834764831845F; // 1 / sqrt(128)
inline constexpr float kSqrt128    = 11.313708498984761F;  // sqrt(128)

// Exact 32-bit unsigned byte-sum + constant using hardware DP4A.U8.U8.
__device__ __forceinline__ std::uint32_t dp4a_u8_sum(std::uint32_t x, std::uint32_t acc) {
    std::uint32_t out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(0x01010101U), "r"(acc));
    return out;
}

// Exact 32-bit unsigned byte-sum * 64 + acc using hardware DP4A.U8.U8.
// With acc = 514U << 6, byte 1 directly holds (((byte_sum + 2) >> 2) - 128) & 0xFF (0 shift, 0 XOR).
__device__ __forceinline__ std::uint32_t dp4a_u8_sum_shl6(std::uint32_t x, std::uint32_t acc) {
    std::uint32_t out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(0x40404040U), "r"(acc));
    return out;
}

// Bit-field extract (width = 16 bits at bit position pos).
__device__ __forceinline__ std::uint32_t bfe16(std::uint32_t v, std::uint32_t pos) {
    std::uint32_t out;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(out) : "r"(v), "r"(pos));
    return out;
}

// Zero-bank-conflict XOR swizzle for 32-byte-row SMEM (int8 [R, 32]):
// Flips the 16-byte half on rows 4..7 so every 8-row matrix hits 32 distinct banks on ldmatrix/STS.
__device__ __forceinline__ int swz_s8_32(int row, int byte_col) {
    return byte_col ^ (((row >> 2) & 1) << 4);
}

// Zero-bank-conflict XOR swizzle for FP32 128-element epilogue transpose [cols, 128].
// Keeps 4-float (16B) vector alignment intact for both scalar MMA scatter and float4 FWHT load!
__device__ __forceinline__ int swz_out_f32(int col, int row) {
    return row ^ ((col & 7) << 2);
}

// Decode two 16-bit EXL3 codes into one raw half2 (1024 + byte_sum) with deferred affine.
__device__ __forceinline__ std::uint32_t decode_mul1_raw_f16x2(std::uint32_t c0, std::uint32_t c1) {
    const std::uint32_t h0 = dp4a_u8_sum(c0 * kMul1Multiplier, kMul1Fp16Base);
    const std::uint32_t h1 = dp4a_u8_sum(c1 * kMul1Multiplier, kMul1Fp16Base);
    return __byte_perm(h0, h1, 0x5410U);
}

// Decode four 16-bit EXL3 codes into four signed int8 packed in one uint32_t (unbiased round).
// Bit-exact to (((byte_sum + 2) >> 2) ^ 0x80): (byte_sum + 514) << 6 places the exact signed int8
// in byte 1, saving 4 right-shifts and 1 XOR per 4 weights.
__device__ __forceinline__ std::uint32_t decode_mul1_s8x4(std::uint32_t c0, std::uint32_t c1,
                                                          std::uint32_t c2, std::uint32_t c3) {
    constexpr std::uint32_t kAcc = 514U << 6;
    const std::uint32_t d0       = dp4a_u8_sum_shl6(c0 * kMul1Multiplier, kAcc);
    const std::uint32_t d1       = dp4a_u8_sum_shl6(c1 * kMul1Multiplier, kAcc);
    const std::uint32_t d2       = dp4a_u8_sum_shl6(c2 * kMul1Multiplier, kAcc);
    const std::uint32_t d3       = dp4a_u8_sum_shl6(c3 * kMul1Multiplier, kAcc);
    const std::uint32_t p01      = __byte_perm(d0, d1, 0x7651U);
    const std::uint32_t p23      = __byte_perm(d2, d3, 0x7651U);
    return __byte_perm(p01, p23, 0x5410U);
}

// Involution swapping bits 0 and 1 within each 4-lane quad (0->0, 1->2, 2->1, 3->3).
// Extracting EXL3 tiles for virtual lane `lane_swap_mma_s8(lane)` lets a single shfl_xor(..., 2)
// land weights DIRECTLY in mma.m16n8k32.row.col.s32.s8.s8.s32 Operand A registers with ZERO SMEM!
__device__ __forceinline__ int lane_swap_mma_s8(int lane) {
    return (lane & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);
}

__device__ __forceinline__ int b4_prv_lane_mma_s8(int lane) {
    return lane_swap_mma_s8((lane_swap_mma_s8(lane) - 1) & 31);
}

// Precomputed per-lane shuffle/shift indices for B3 tile extraction (loop-invariant).
struct B3LanePlan {
    int idx0;
    int idx1;
    int shift;

    __device__ __forceinline__ static B3LanePlan make(int lane) {
        const int p   = lane >> 2;
        const int rem = lane & 3;
        int i0        = 3 * p + 23 + (rem == 0 ? 0 : (rem == 1 ? 1 : 2));
        if (i0 >= 24) { i0 -= 24; }
        const int i1 = (i0 + 1 == 24) ? 0 : (i0 + 1);
        const int sh = (rem == 3) ? 0 : ((rem + 1) << 3);
        return {i0, i1, sh};
    }
};

__device__ __forceinline__ void decode_b3_ab_to_codes(std::uint32_t a, std::uint32_t b, int shift,
                                                      std::uint32_t (&c)[8]) {
    const std::uint32_t lo   = __funnelshift_r(b, a, shift);
    const std::uint32_t hi   = a >> shift;
    const std::uint32_t hi18 = __funnelshift_r(lo, hi, 18);
    c[0]                     = bfe16(hi18, 3);
    c[1]                     = hi18 & 0xFFFFU;
    c[2]                     = bfe16(lo, 15);
    c[3]                     = bfe16(lo, 12);
    c[4]                     = bfe16(lo, 9);
    c[5]                     = bfe16(lo, 6);
    c[6]                     = bfe16(lo, 3);
    c[7]                     = lo & 0xFFFFU;
}

__device__ __forceinline__ void decode_b2_cur_prv_to_codes(std::uint32_t cur, std::uint32_t prv,
                                                           int lane, std::uint32_t (&c)[8]) {
    const std::uint32_t w = (lane & 1) ? cur : __funnelshift_r(cur, prv, 16);
    c[0]                  = bfe16(w, 14);
    c[1]                  = bfe16(w, 12);
    c[2]                  = bfe16(w, 10);
    c[3]                  = bfe16(w, 8);
    c[4]                  = bfe16(w, 6);
    c[5]                  = bfe16(w, 4);
    c[6]                  = bfe16(w, 2);
    c[7]                  = w & 0xFFFFU;
}

// Extract the 8 16-bit EXL3 trellis codes owned by `lane` from one 16x16 tile.
// Tile size: Bits * 8 uint32 words = Bits * 32 bytes (B2: 64B, B3: 96B, B4: 128B).
template <int Bits>
__device__ __forceinline__ void extract_tile_codes(std::uint32_t raw_word, int lane,
                                                   const B3LanePlan& b3, std::uint32_t (&c)[8]) {
    if constexpr (Bits == 2) {
        const int half          = lane >> 1;
        const std::uint32_t cur = __shfl_sync(0xFFFFFFFFU, raw_word, half);
        const std::uint32_t prv = __shfl_sync(0xFFFFFFFFU, raw_word, (half - 1) & 15);
        decode_b2_cur_prv_to_codes(cur, prv, lane, c);
    } else if constexpr (Bits == 3) {
        const std::uint32_t a = __shfl_sync(0xFFFFFFFFU, raw_word, b3.idx0);
        const std::uint32_t b = __shfl_sync(0xFFFFFFFFU, raw_word, b3.idx1);
        decode_b3_ab_to_codes(a, b, b3.shift, c);
    } else {
        static_assert(Bits == 4);
        const std::uint32_t cur  = raw_word;
        const std::uint32_t prv  = __shfl_sync(0xFFFFFFFFU, cur, (lane - 1) & 31);
        const std::uint32_t hi20 = __funnelshift_r(cur, prv, 20);
        c[0]                     = bfe16(hi20, 8);
        c[1]                     = bfe16(hi20, 4);
        c[2]                     = hi20 & 0xFFFFU;
        c[3]                     = cur >> 16;
        c[4]                     = bfe16(cur, 12);
        c[5]                     = bfe16(cur, 8);
        c[6]                     = bfe16(cur, 4);
        c[7]                     = cur & 0xFFFFU;
    }
}

// Extract 8 EXL3 codes for virtual lane `ls = lane_swap_mma_s8(lane)`.
// For Bits==2/3 raw_word is loaded at standard `lane`; for Bits==4 raw_word is loaded at `ls`.
template <int Bits>
__device__ __forceinline__ void extract_tile_codes_mma_s8(std::uint32_t raw_word, int ls,
                                                          int b4_prv_lane, const B3LanePlan& b3_sw,
                                                          std::uint32_t (&c)[8]) {
    if constexpr (Bits == 2) {
        const int half          = ls >> 1;
        const std::uint32_t cur = __shfl_sync(0xFFFFFFFFU, raw_word, half);
        const std::uint32_t prv = __shfl_sync(0xFFFFFFFFU, raw_word, (half - 1) & 15);
        decode_b2_cur_prv_to_codes(cur, prv, ls, c);
    } else if constexpr (Bits == 3) {
        const std::uint32_t a = __shfl_sync(0xFFFFFFFFU, raw_word, b3_sw.idx0);
        const std::uint32_t b = __shfl_sync(0xFFFFFFFFU, raw_word, b3_sw.idx1);
        decode_b3_ab_to_codes(a, b, b3_sw.shift, c);
    } else {
        static_assert(Bits == 4);
        const std::uint32_t cur  = raw_word;
        const std::uint32_t prv  = __shfl_sync(0xFFFFFFFFU, cur, b4_prv_lane);
        const std::uint32_t hi20 = __funnelshift_r(cur, prv, 20);
        c[0]                     = bfe16(hi20, 8);
        c[1]                     = bfe16(hi20, 4);
        c[2]                     = hi20 & 0xFFFFU;
        c[3]                     = cur >> 16;
        c[4]                     = bfe16(cur, 12);
        c[5]                     = bfe16(cur, 8);
        c[6]                     = bfe16(cur, 4);
        c[7]                     = cur & 0xFFFFU;
    }
}

// Streaming / cached / L2-hinted single-word loads.
__device__ __forceinline__ std::uint32_t ld_u32_cs(const std::uint32_t* p) {
    std::uint32_t w;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(w) : "l"(p));
    return w;
}

__device__ __forceinline__ std::uint32_t ld_u32_hint(const std::uint32_t* p, std::uint64_t policy) {
    std::uint32_t w;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(w) : "l"(p), "l"(policy));
    return w;
}

template <bool Streaming>
__device__ __forceinline__ std::uint32_t ld_u32(const std::uint32_t* p) {
    if constexpr (Streaming) { return ld_u32_cs(p); }
    else { return __ldg(p); }
}

// Streaming load of one 16x16 EXL3 tile (64B/96B/128B).
template <int Bits>
__device__ __forceinline__ std::uint32_t load_tile_word_cs(const std::uint32_t* tile_ptr, int lane) {
    constexpr int kWords = Bits * 8;
    return (lane < kWords) ? ld_u32_cs(tile_ptr + lane) : 0U;
}

template <int Bits>
__device__ __forceinline__ std::uint32_t load_tile_word_ca(const std::uint32_t* tile_ptr, int lane) {
    constexpr int kWords = Bits * 8;
    return (lane < kWords) ? __ldg(tile_ptr + lane) : 0U;
}

// Extract one of 2 contiguous B2 tiles packed into a single full-warp 128B load (raw_pair).
template <int Half>
__device__ __forceinline__ void extract_b2_pair_tile(std::uint32_t raw_pair, int lane,
                                                     std::uint32_t (&c)[8]) {
    const int half          = lane >> 1;
    const int base          = Half * 16;
    const std::uint32_t cur = __shfl_sync(0xFFFFFFFFU, raw_pair, base + half);
    const std::uint32_t prv = __shfl_sync(0xFFFFFFFFU, raw_pair, base + ((half - 1) & 15));
    decode_b2_cur_prv_to_codes(cur, prv, lane, c);
}

// Extract one of 4 contiguous B3 tiles (384B = 96 u32 words) packed into 3 full-warp 128B loads.
template <int TIdx>
__device__ __forceinline__ void extract_b3_quad_tile(std::uint32_t w0, std::uint32_t w1,
                                                     std::uint32_t w2, const B3LanePlan& b3,
                                                     std::uint32_t (&c)[8]) {
    std::uint32_t a, b;
    if constexpr (TIdx == 0) {
        a = __shfl_sync(0xFFFFFFFFU, w0, b3.idx0);
        b = __shfl_sync(0xFFFFFFFFU, w0, b3.idx1);
    } else if constexpr (TIdx == 1) {
        const std::uint32_t a0 = __shfl_sync(0xFFFFFFFFU, w0, (b3.idx0 + 24) & 31);
        const std::uint32_t a1 = __shfl_sync(0xFFFFFFFFU, w1, (b3.idx0 - 8) & 31);
        a                      = (b3.idx0 < 8) ? a0 : a1;
        const std::uint32_t b0 = __shfl_sync(0xFFFFFFFFU, w0, (b3.idx1 + 24) & 31);
        const std::uint32_t b1 = __shfl_sync(0xFFFFFFFFU, w1, (b3.idx1 - 8) & 31);
        b                      = (b3.idx1 < 8) ? b0 : b1;
    } else if constexpr (TIdx == 2) {
        const std::uint32_t a0 = __shfl_sync(0xFFFFFFFFU, w1, (b3.idx0 + 16) & 31);
        const std::uint32_t a1 = __shfl_sync(0xFFFFFFFFU, w2, (b3.idx0 - 16) & 31);
        a                      = (b3.idx0 < 16) ? a0 : a1;
        const std::uint32_t b0 = __shfl_sync(0xFFFFFFFFU, w1, (b3.idx1 + 16) & 31);
        const std::uint32_t b1 = __shfl_sync(0xFFFFFFFFU, w2, (b3.idx1 - 16) & 31);
        b                      = (b3.idx1 < 16) ? b0 : b1;
    } else {
        static_assert(TIdx == 3);
        a = __shfl_sync(0xFFFFFFFFU, w2, b3.idx0 + 8);
        b = __shfl_sync(0xFFFFFFFFU, w2, b3.idx1 + 8);
    }
    decode_b3_ab_to_codes(a, b, b3.shift, c);
}

// Convert extracted 8 codes directly into mma.m16n8k16 Operand A registers {a0, a1, a2, a3}.
__device__ __forceinline__ void codes_to_mma_f16_a(const std::uint32_t (&c)[8], unsigned& a0,
                                                   unsigned& a1, unsigned& a2, unsigned& a3) {
    a0 = decode_mul1_raw_f16x2(c[0], c[1]);
    a1 = decode_mul1_raw_f16x2(c[4], c[5]);
    a2 = decode_mul1_raw_f16x2(c[2], c[3]);
    a3 = decode_mul1_raw_f16x2(c[6], c[7]);
}

// Decode one 16x16 EXL3 tile directly into mma.m16n8k16 Operand A registers {a0, a1, a2, a3}.
template <int Bits>
__device__ __forceinline__ void decode_tile_to_mma_f16_a(std::uint32_t raw_word, int lane,
                                                         const B3LanePlan& b3, unsigned& a0,
                                                         unsigned& a1, unsigned& a2, unsigned& a3) {
    std::uint32_t c[8];
    extract_tile_codes<Bits>(raw_word, lane, b3, c);
    codes_to_mma_f16_a(c, a0, a1, a2, a3);
}

// Decode one 16x16 tile's extracted codes (for virtual lane `lane_swap_mma_s8(lane)`) directly into
// one half of mma.m16n8k32.row.col.s32.s8.s8.s32 Operand A: {a0, a1} (k=0..15) or {a2, a3} (k=16..31).
// Decoding one tile at a time halves live code register pressure (8 regs instead of 16)!
__device__ __forceinline__ void codes_half_to_mma_s8_a(const std::uint32_t (&c)[8], int lane,
                                                       unsigned& a_lo, unsigned& a_hi) {
    const bool hi_tid      = ((lane & 2) != 0);
    const std::uint32_t p0 = decode_mul1_s8x4(c[0], c[1], c[2], c[3]);
    const std::uint32_t p1 = decode_mul1_s8x4(c[4], c[5], c[6], c[7]);
    const std::uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFU, p0, 2);
    const std::uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFU, p1, 2);
    a_lo = hi_tid ? __byte_perm(q0, p0, 0x7632U) : __byte_perm(p0, q0, 0x5410U);
    a_hi = hi_tid ? __byte_perm(q1, p1, 0x7632U) : __byte_perm(p1, q1, 0x5410U);
}

__device__ __forceinline__ void codes_pair_to_mma_s8_a(const std::uint32_t (&c0)[8],
                                                       const std::uint32_t (&c1)[8], int lane,
                                                       unsigned& a0, unsigned& a1, unsigned& a2,
                                                       unsigned& a3) {
    codes_half_to_mma_s8_a(c0, lane, a0, a1);
    codes_half_to_mma_s8_a(c1, lane, a2, a3);
}

// Compute tile pointer in Exl3TileNMajor or Exl3TileKMajor layout.
template <int Bits, bool NMajor>
__device__ __forceinline__ const std::uint32_t* exl3_tile_ptr(const std::byte* base, int nt, int kt,
                                                              int n_tiles, int k_tiles) {
    const std::size_t idx = NMajor
                                ? (static_cast<std::size_t>(nt) * k_tiles + kt)
                                : (static_cast<std::size_t>(kt) * n_tiles + nt);
    return reinterpret_cast<const std::uint32_t*>(base + idx * static_cast<std::size_t>(32 * Bits));
}

// Load 4 consecutive K-tiles (kt_base..kt_base+3) in 128B-aligned coalesced batches for NMajor
// (PackedB3=true for bandwidth-bound FP16 and register-direct INT8 kernels).
template <int Bits, bool NMajor, bool Streaming, bool PackedB3 = true>
struct QuadTileBatch {
    std::uint32_t w[4]; // B2 NMajor uses w[0..1], B3 NMajor Packed uses w[0..2], else w[0..3]

    __device__ __forceinline__ void load(const std::byte* base, int nt, int kt_base, int n_tiles,
                                         int k_tiles, int lane) {
        if constexpr (NMajor && Bits == 2) {
            const auto* p0 = exl3_tile_ptr<2, true>(base, nt, kt_base, n_tiles, k_tiles);
            w[0]           = ld_u32<Streaming>(p0 + lane);
            w[1]           = ld_u32<Streaming>(p0 + 32 + lane);
        } else if constexpr (NMajor && Bits == 3 && PackedB3) {
            const auto* p0 = exl3_tile_ptr<3, true>(base, nt, kt_base, n_tiles, k_tiles);
            w[0]           = ld_u32<Streaming>(p0 + lane);
            w[1]           = ld_u32<Streaming>(p0 + 32 + lane);
            w[2]           = ld_u32<Streaming>(p0 + 64 + lane);
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const auto* pt = exl3_tile_ptr<Bits, NMajor>(base, nt, kt_base + t, n_tiles, k_tiles);
                if constexpr (Streaming) { w[t] = load_tile_word_cs<Bits>(pt, lane); }
                else { w[t] = load_tile_word_ca<Bits>(pt, lane); }
            }
        }
    }

    // Streaming (ld.cs) or cached (__ldg) load for register-direct INT8 MMA (B4 loaded at `ls`).
    __device__ __forceinline__ void load_mma_s8(const std::byte* base, int nt, int kt_base,
                                                int n_tiles, int k_tiles, int lane, int ls,
                                                bool cache_weights) {
        if constexpr (NMajor && Bits == 2) {
            const auto* p0 = exl3_tile_ptr<2, true>(base, nt, kt_base, n_tiles, k_tiles);
            if (cache_weights) {
                w[0] = __ldg(p0 + lane);
                w[1] = __ldg(p0 + 32 + lane);
            } else {
                w[0] = ld_u32_cs(p0 + lane);
                w[1] = ld_u32_cs(p0 + 32 + lane);
            }
        } else if constexpr (NMajor && Bits == 3 && PackedB3) {
            const auto* p0 = exl3_tile_ptr<3, true>(base, nt, kt_base, n_tiles, k_tiles);
            if (cache_weights) {
                w[0] = __ldg(p0 + lane);
                w[1] = __ldg(p0 + 32 + lane);
                w[2] = __ldg(p0 + 64 + lane);
            } else {
                w[0] = ld_u32_cs(p0 + lane);
                w[1] = ld_u32_cs(p0 + 32 + lane);
                w[2] = ld_u32_cs(p0 + 64 + lane);
            }
        } else {
            constexpr int kWords = Bits * 8;
            const int l_eff      = (Bits == 4) ? ls : lane;
            if (cache_weights) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const auto* pt =
                        exl3_tile_ptr<Bits, NMajor>(base, nt, kt_base + t, n_tiles, k_tiles);
                    w[t] = (l_eff < kWords) ? __ldg(pt + l_eff) : 0U;
                }
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const auto* pt =
                        exl3_tile_ptr<Bits, NMajor>(base, nt, kt_base + t, n_tiles, k_tiles);
                    w[t] = (l_eff < kWords) ? ld_u32_cs(pt + l_eff) : 0U;
                }
            }
        }
    }

    template <int TIdx>
    __device__ __forceinline__ void extract(int lane, const B3LanePlan& b3,
                                            std::uint32_t (&c)[8]) const {
        if constexpr (NMajor && Bits == 2) {
            extract_b2_pair_tile<TIdx & 1>(w[TIdx >> 1], lane, c);
        } else if constexpr (NMajor && Bits == 3 && PackedB3) {
            extract_b3_quad_tile<TIdx>(w[0], w[1], w[2], b3, c);
        } else {
            extract_tile_codes<Bits>(w[TIdx], lane, b3, c);
        }
    }

    template <int TIdx>
    __device__ __forceinline__ void extract_mma_s8(int ls, int b4_prv_lane,
                                                   const B3LanePlan& b3_sw,
                                                   std::uint32_t (&c)[8]) const {
        if constexpr (NMajor && Bits == 2) {
            extract_b2_pair_tile<TIdx & 1>(w[TIdx >> 1], ls, c);
        } else if constexpr (NMajor && Bits == 3 && PackedB3) {
            extract_b3_quad_tile<TIdx>(w[0], w[1], w[2], b3_sw, c);
        } else {
            extract_tile_codes_mma_s8<Bits>(w[TIdx], ls, b4_prv_lane, b3_sw, c);
        }
    }
};

// Inline runtime activation evaluation (used only in 128-row epilogue, 100% uniform across CTA).
__device__ __forceinline__ float eval_exl3_activation(const MoeActivationSpec& spec, float gate,
                                                      float up) {
    switch (spec.kind) {
    case MoeActivationKind::SwiGlu:
        return SwiGluAct{}(gate, up);
    case MoeActivationKind::ClampedSwiGlu:
        return ClampedSwiGluAct{spec.clamp_limit}(gate, up);
    case MoeActivationKind::SoftcappedSwiGlu: {
        const float gc = spec.gate_softcap;
        const float uc = spec.up_softcap;
        const float cg = SoftcappedSwiGluAct::apply_cap(gate, gc, 1.0F / gc);
        const float cu = SoftcappedSwiGluAct::apply_cap(up, uc, 1.0F / uc);
        const float z   = common::exp2_approx(-fabsf(gate) * common::kLog2E);
        const float sig = (gate >= 0.0F ? 1.0F : z) * common::rcp_approx_ftz(1.0F + z);
        return (cg * sig) * cu;
    }
    case MoeActivationKind::GeGlu:
        return GeGluAct{}(gate, up);
    case MoeActivationKind::Relu2:
        return Relu2Act{}(gate, up);
    }
    return 0.0F;
}

} // namespace ninfer::ops::sm12x::moe::exl3
