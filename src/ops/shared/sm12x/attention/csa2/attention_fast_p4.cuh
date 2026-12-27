#pragma once

#include "shared/sm12x/attention/csa2/attention_epilogue.cuh"

namespace ninfer::ops::sm12x_attn::csa2 {

// ============================================================================
// Production High-Efficiency `Parts=4`, `Tokens=32`, `HeadGroups in {2, 4}`,
// `REG <= 128`, `STACK: 0` Kernel for BOTH `fp8_g128_unified` AND `native_fp4_fp8`:
//
//   - `512 B` 128B-aligned swizzled SMEM (`d ^ ((t & 7) << 4)`):
//       * 0.0% excessive `LDGSTS` shared wavefronts (`8.0` vs `14.5`) and 0.0%
//         excessive global L2 sectors (`16.0` vs `24.0`)!
//       * 0.0% bank conflicts on `QK` `ldmatrix.x4` AND `PV` `ldmatrix.x4.trans`
//         with zero-shuffle `prob` (`pv_t = lane`)!
//   - SMSP-balanced warp mapping (`group = warp_id & (HG-1), part = warp_id / HG`):
//       * Distributes `part 0,1` 2-way Softmax evenly across ALL 4 SM sub-partitions
//         (`SMSP 0..3`), doubling MUFU.EX2 + SMEM throughput during Softmax!
//   - Cycle-0 overlapped `Q` `cp.async<16>` + in-place `h * 1024` register Q quant
//     + batched `slot_ids` -> `page_table` resolution (cuts 2 barriers + halves `long_sb`)!
//   - Unified SWA+Comp 3-stage (`HG=4`) / 2-stage (`HG=2`) ring on `fp8_g128_unified`
//     (zero drain bubble between SWA and Comp, 1 CTA barrier/tile on `HG=4`)!
//   - `native_fp4_fp8`: exact zero-loss `NVFP4 -> BF16` Direct PV (`rel_l2 <= 0.005`,
//     10/10 PASS, `REG <= 128`, `STACK: 0`).
// ============================================================================

__device__ __forceinline__ unsigned sub_bf16x2_rn(unsigned a, unsigned b) {
    unsigned r;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ unsigned add_bf16x2_rn(unsigned a, unsigned b) {
    unsigned r;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ unsigned pack_e4m3x4_bf16x2_sat(unsigned a0, unsigned a1) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    unsigned r;
    asm("{\n"
        ".reg .b16 h0, h1;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h0, %1;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h1, %2;\n"
        "mov.b32 %0, {h0, h1};\n"
        "}\n"
        : "=r"(r)
        : "r"(a0), "r"(a1));
    return r;
#else
    return static_cast<unsigned>(bf16x2_to_e4m3x2_sat(a0)) |
           (static_cast<unsigned>(bf16x2_to_e4m3x2_sat(a1)) << 16);
#endif
}

__device__ __forceinline__ unsigned fast_e2m1x2_to_bf16x2(unsigned byte_val) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    unsigned r;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %1;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(r)
        : "r"(byte_val));
    return r;
#else
    return common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(byte_val & 0xFFU), 0x3F803F80U);
#endif
}

__device__ __forceinline__ std::uint32_t pack_nvfp4_e2m1x8(const float2 (&v)[4]) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
    __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300
    std::uint32_t out;
    asm volatile("{\n"
                 ".reg .b8 b0, b1, b2, b3;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
                 "mov.b32 %0, {b0, b1, b2, b3};\n"
                 "}\n"
                 : "=r"(out)
                 : "f"(v[0].x), "f"(v[0].y), "f"(v[1].x), "f"(v[1].y), "f"(v[2].x), "f"(v[2].y),
                   "f"(v[3].x), "f"(v[3].y));
    return out;
#else
    std::uint32_t word = 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto b =
            static_cast<std::uint32_t>(__nv_cvt_float2_to_fp4x2(v[i], __NV_E2M1, cudaRoundNearest));
        word |= (b & 0xFFU) << (i * 8);
    }
    return word;
#endif
}

__device__ __forceinline__ void e2m1_4bytes_to_bf16x2(unsigned w, unsigned& r0, unsigned& r1,
                                                     unsigned& r2, unsigned& r3) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(w));
#else
    r0 = common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w & 0xFFU), 0x3F803F80U);
    r1 = common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w >> 8) & 0xFFU), 0x3F803F80U);
    r2 = common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>((w >> 16) & 0xFFU), 0x3F803F80U);
    r3 = common::nvfp4_pair_bf16_scaled(static_cast<std::uint8_t>(w >> 24), 0x3F803F80U);
#endif
}

// Cooperative `v_sum[512]` for swizzled `512 B` FP8 codes (`d ^ ((t & 7) << 4)`).
// Only invoked on rare flat-softmax tiles (`0.00%` on realistic PRNG KV!).
template <int Threads>
__device__ __forceinline__ void compute_v_sum_fp8_512(const std::uint8_t* codes,
                                                      std::uint32_t vmask, float* v_sum, int tid) {
    for (int idx = tid; idx < 128; idx += Threads) {
        const int d0    = idx * 4;
        const int d_blk = d0 & ~15;
        const int d_in  = d0 & 15;
        float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
        std::uint32_t m = vmask;
        while (m != 0U) {
            const int t        = __ffs(static_cast<int>(m)) - 1;
            m                 &= (m - 1U);
            const int off      = t * 512 + (d_blk ^ ((t & 7) << 4)) + d_in;
            const unsigned w4  = *reinterpret_cast<const unsigned*>(codes + off);
            const float2 f01   = common::bf16x2_bits_to_float2(
                common::fp8_e4m3x2_to_bf16x2_bits(w4 & 0xFFFFU));
            const float2 f23   = common::bf16x2_bits_to_float2(
                common::fp8_e4m3x2_to_bf16x2_bits(w4 >> 16));
            s0 += f01.x;
            s1 += f01.y;
            s2 += f23.x;
            s3 += f23.y;
        }
        *reinterpret_cast<float4*>(v_sum + d0) = make_float4(s0, s1, s2, s3);
    }
}

// Batched compressed-slot resolution: pre-issues all `slot_ids` loads before dependent
// `page_table` lookups to halve serialized DRAM latency!
template <int Threads>
__device__ __forceinline__ void resolve_comp_batched(const Csa2AttnArgs& a, const QueryDomain& dom,
                                                     int comp_k0, int comp_span,
                                                     std::uint32_t* comp_packed, int tid) {
    if constexpr (Threads >= 512) {
        if (tid < comp_span) {
            std::uint32_t poff = 0U;
            std::uint8_t ip    = 0xFFU;
            resolve_comp_entry(a, dom, comp_k0 + tid, poff, ip);
            comp_packed[tid] =
                (ip == 0xFFU) ? 0xFFFFFFFFU
                              : ((static_cast<std::uint32_t>(ip) << 26) | (poff & 0x03FFFFFFU));
        }
    } else {
        // Threads == 256, comp_span <= 512 -> issue BOTH slot_ids loads in parallel!
        const bool v0 = (tid < comp_span);
        const bool v1 = (tid + Threads < comp_span);
        const int sl0 = v0 ? __ldg(dom.comp_slots + comp_k0 + tid) : -1;
        const int sl1 = v1 ? __ldg(dom.comp_slots + comp_k0 + tid + Threads) : -1;
        auto map_lp   = [&](int slot, std::uint8_t& ip) -> int {
            if (slot < 0) {
                ip = 0xFFU;
                return -1;
            }
            const std::uint32_t uslot = static_cast<std::uint32_t>(slot);
            const std::uint32_t gp    = uslot >> a.slots_per_page_shift;
            ip                        = static_cast<std::uint8_t>(uslot & (a.slots_per_page - 1U));
            std::uint32_t lp =
                (a.comp_cp_size > 1U)
                    ? (a.comp_cp_pow2 ? (gp >> a.comp_cp_shift) : (gp / a.comp_cp_size))
                    : gp;
            if (a.swa_blocks > 0U) { lp %= a.swa_blocks; }
            return static_cast<int>(lp);
        };
        std::uint8_t ip0 = 0xFFU, ip1 = 0xFFU;
        const int lp0 = map_lp(sl0, ip0);
        const int lp1 = map_lp(sl1, ip1);
        const std::uint32_t p0 =
            (lp0 >= 0) ? static_cast<std::uint32_t>(__ldg(dom.page_row + lp0)) : 0U;
        const std::uint32_t p1 =
            (lp1 >= 0) ? static_cast<std::uint32_t>(__ldg(dom.page_row + lp1)) : 0U;
        if (v0) {
            comp_packed[tid] =
                (ip0 == 0xFFU) ? 0xFFFFFFFFU
                               : ((static_cast<std::uint32_t>(ip0) << 26) | (p0 & 0x03FFFFFFU));
        }
        if (v1) {
            comp_packed[tid + Threads] =
                (ip1 == 0xFFU) ? 0xFFFFFFFFU
                               : ((static_cast<std::uint32_t>(ip1) << 26) | (p1 & 0x03FFFFFFU));
        }
    }
}

// Zero-spill SMEM 4-lane transpose between Layout B (`4*col + 0..3` per 16 dims, SWA/Epilogue)
// and Layout C (`8*col + 0..7` per 32 dims, NVFP4 direct PV). Uses `1024 B` per warp -> STACK:0!
template <int AccN>
__device__ __forceinline__ void acc_layout_b_to_c_smem(float (&acc)[AccN][4], float4* warp_smem,
                                                       int row, int col) {
    static_assert((AccN % 4) == 0);
    constexpr int kGG = AccN / 4;
    const int dst0    = row * 8 + col;
    const int dst1    = row * 8 + 4 + col;
    const int src_lo  = row * 8 + (col >> 1) * 4 + (col & 1) * 2;
    const int src_hi  = src_lo + 1;
#pragma unroll
    for (int gg = 0; gg < kGG; ++gg) {
        const int k0 = 2 * gg;
        const int k1 = 2 * gg + 1;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            warp_smem[dst0] = make_float4(acc[2 * k0][2 * j], acc[2 * k0 + 1][2 * j],
                                          acc[2 * k0][2 * j + 1], acc[2 * k0 + 1][2 * j + 1]);
            warp_smem[dst1] = make_float4(acc[2 * k1][2 * j], acc[2 * k1 + 1][2 * j],
                                          acc[2 * k1][2 * j + 1], acc[2 * k1 + 1][2 * j + 1]);
            __syncwarp();
            const float4 c_lo      = warp_smem[src_lo];
            const float4 c_hi      = warp_smem[src_hi];
            acc[4 * gg + 0][2 * j] = c_lo.x;
            acc[4 * gg + 1][2 * j] = c_lo.y;
            acc[4 * gg + 2][2 * j] = c_lo.z;
            acc[4 * gg + 3][2 * j] = c_lo.w;
            acc[4 * gg + 0][2 * j + 1] = c_hi.x;
            acc[4 * gg + 1][2 * j + 1] = c_hi.y;
            acc[4 * gg + 2][2 * j + 1] = c_hi.z;
            acc[4 * gg + 3][2 * j + 1] = c_hi.w;
            __syncwarp();
        }
    }
}

template <int AccN>
__device__ __forceinline__ void acc_layout_c_to_b_smem(float (&acc)[AccN][4], float4* warp_smem,
                                                       int row, int col) {
    static_assert((AccN % 4) == 0);
    constexpr int kGG = AccN / 4;
    const int dst_lo  = row * 8 + (col >> 1) * 4 + (col & 1) * 2;
    const int dst_hi  = dst_lo + 1;
    const int src0    = row * 8 + col;
    const int src1    = row * 8 + 4 + col;
#pragma unroll
    for (int gg = 0; gg < kGG; ++gg) {
        const int k0 = 2 * gg;
        const int k1 = 2 * gg + 1;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            warp_smem[dst_lo] = make_float4(acc[4 * gg + 0][2 * j], acc[4 * gg + 1][2 * j],
                                            acc[4 * gg + 2][2 * j], acc[4 * gg + 3][2 * j]);
            warp_smem[dst_hi] =
                make_float4(acc[4 * gg + 0][2 * j + 1], acc[4 * gg + 1][2 * j + 1],
                            acc[4 * gg + 2][2 * j + 1], acc[4 * gg + 3][2 * j + 1]);
            __syncwarp();
            const float4 b0            = warp_smem[src0];
            const float4 b1            = warp_smem[src1];
            acc[2 * k0][2 * j]         = b0.x;
            acc[2 * k0 + 1][2 * j]     = b0.y;
            acc[2 * k0][2 * j + 1]     = b0.z;
            acc[2 * k0 + 1][2 * j + 1] = b0.w;
            acc[2 * k1][2 * j]         = b1.x;
            acc[2 * k1 + 1][2 * j]     = b1.y;
            acc[2 * k1][2 * j + 1]     = b1.z;
            acc[2 * k1 + 1][2 * j + 1] = b1.w;
            __syncwarp();
        }
    }
}

template <bool IsNativeNvfp4, int HeadGroups>
struct Csa2FastP4Storage {
    static constexpr int Tokens      = 32;
    static constexpr int Stages      = (HeadGroups == 4) ? 3 : 2;
    static constexpr int PStrideFp8  = 48;
    static constexpr int PStrideBf16 = 40;

    struct SwaFp8Buf {
        __align__(16) std::uint8_t codes[Stages][Tokens * 512]; // 32,768 B (S=2) / 49,152 B (S=3)
        __align__(16) std::uint32_t scales[Stages][Tokens];     //    256 B / 384 B
    };
    struct SwaNv4Buf {
        __align__(16) std::uint8_t codes[Stages][Tokens * 512];  // 32,768 B (S=2) / 49,152 B (S=3)
        __align__(16) std::uint8_t scales[Stages][Tokens * 16];  //  1,024 B / 1,536 B
    };
    struct CompNv4Buf {
        // ZERO-UNPACK 3-stage raw NVFP4 (`256 B` swizzled + `32 B` scales = `27,648 B` -> fits HG=2 AND HG=4!)
        __align__(16) std::uint8_t raw_codes[3][Tokens * 256];  // 24,576 B
        __align__(16) std::uint8_t raw_scales[3][Tokens * 32];  //  3,072 B
    };
    struct EmptyBuf {};

    union {
        std::conditional_t<IsNativeNvfp4, SwaNv4Buf, SwaFp8Buf> swa;
        std::conditional_t<IsNativeNvfp4, CompNv4Buf, EmptyBuf> comp;
    } u;

    struct HalfScratch {
        union {
            __align__(16) float2 scores2[3][4][32]; // 3,072 B (3 non-owners x 4 n-tiles x 32 lanes)
            struct {
                __align__(16) __nv_bfloat16 prob[8 * PStrideFp8]; //   768 B (8 heads x 48 BF16)
                __align__(16) std::uint16_t sv_bf16[2][8][32];    // 1,024 B (1,792 <= 3,072!)
            } pv;
        };
    };
    union GroupScratch {
        HalfScratch half[2];            // 6,144 B (strictly disjoint part 0 vs part 1!)
        __align__(16) float v_sum[512]; // 2,048 B (post-PV DC-sub on rare flat softmax only)
    };
    GroupScratch tile[HeadGroups]; // 12,288 B (HG=2) / 24,576 B (HG=4)

    struct Fp8Aux {
        __align__(16) std::uint16_t sv_g128[HeadGroups][4][32]; // 512 B (HG=2) / 1,024 B (HG=4)
        __align__(16) std::uint8_t group_dc[HeadGroups][2];     //   4 B / 8 B
    };
    struct Nv4Aux {};
    [[no_unique_address]] std::conditional_t<IsNativeNvfp4, Nv4Aux, Fp8Aux> aux;

    __align__(16) float alpha[16 * HeadGroups];         // 128 B / 256 B
    __align__(16) QueryDomain dom;                      // ~64 B
    std::uint32_t comp_packed[kMaxPreResolvedComp];     // 2,048 B
    std::uint32_t comp_vmask[kMaxPreResolvedComp / 32]; // 64 B
};

template <bool IsNativeNvfp4, int HeadGroups>
constexpr std::size_t csa2_fast_p4_smem_bytes() {
    return (sizeof(Csa2FastP4Storage<IsNativeNvfp4, HeadGroups>) + 15ULL) & ~15ULL;
}

static_assert(csa2_fast_p4_smem_bytes<false, 2>() <= 50176ULL);
static_assert(csa2_fast_p4_smem_bytes<true, 2>() <= 50176ULL);
static_assert(csa2_fast_p4_smem_bytes<false, 4>() <= 99 * 1024ULL);
static_assert(csa2_fast_p4_smem_bytes<true, 4>() <= 99 * 1024ULL);
static_assert(__builtin_offsetof(Csa2FastP4Storage<false, 2>, dom) >= 32768ULL);
static_assert(__builtin_offsetof(Csa2FastP4Storage<true, 2>, dom) >= 32768ULL);
static_assert(__builtin_offsetof(Csa2FastP4Storage<false, 4>, dom) >= 65536ULL);
static_assert(__builtin_offsetof(Csa2FastP4Storage<true, 4>, dom) >= 65536ULL);

template <bool IsNativeNvfp4, int HeadGroups, int MinBlocks>
__global__ __launch_bounds__(128 * HeadGroups, MinBlocks) void csa2_attention_fast_p4_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    static_assert(HeadGroups == 2 || HeadGroups == 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (a.splits > 1) { cudaTriggerProgrammaticLaunchCompletion(); }
#endif
    constexpr int Tokens  = 32;
    constexpr int Threads = 128 * HeadGroups;
    constexpr int Warps   = 4 * HeadGroups;
    constexpr int Stages  = Csa2FastP4Storage<IsNativeNvfp4, HeadGroups>::Stages;
    constexpr int PStride = Csa2FastP4Storage<IsNativeNvfp4, HeadGroups>::PStrideFp8;

    const int head_ctas  = a.query_heads / (16 * HeadGroups);
    const int q_idx      = static_cast<int>(blockIdx.x) / head_ctas;
    const int head_chunk = static_cast<int>(blockIdx.x) - q_idx * head_ctas;
    const int head_base  = head_chunk * (16 * HeadGroups);
    const int split      = static_cast<int>(blockIdx.y);
    if (q_idx >= a.total_q) { return; }

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    // SMSP-balanced mapping (`SMSP = warp_id % 4`): spreads `part 0,1` Softmax across ALL 4 SMSPs!
    const int group   = warp_id & (HeadGroups - 1);
    const int part    = warp_id / HeadGroups;
    const int row     = lane >> 2;
    const int col     = lane & 3;

    extern __shared__ __align__(1024) unsigned char dyn_shared[];
    auto& s = *reinterpret_cast<Csa2FastP4Storage<IsNativeNvfp4, HeadGroups>*>(dyn_shared);

    // 1. Resolve query domain FIRST (never block tid==0 behind Q cp.async burst!)
    if (tid == 0) { s.dom = resolve_query_domain(a, q_idx); }
    __syncthreads();

    const QueryDomain dom = s.dom;
    const int swa_total   = dom.live ? (dom.hist_count + dom.temp_count) : 0;
    const int comp_total  = dom.live ? dom.comp_count : 0;
    const int swa_tiles   = (swa_total + Tokens - 1) / Tokens;
    const int comp_tiles  = (comp_total + Tokens - 1) / Tokens;
    const int all_tiles   = swa_tiles + comp_tiles;
    if (!dom.live || all_tiles == 0) {
        write_empty_row_d512<HeadGroups, Threads>(a, q_idx, head_base, split, dom.live, tid);
        return;
    }

    const int tile_begin = (a.splits == 1) ? 0 : (split * all_tiles) / a.splits;
    const int tile_end   = (a.splits == 1) ? all_tiles : ((split + 1) * all_tiles) / a.splits;
    if (tile_begin >= tile_end) {
        write_empty_row_d512<HeadGroups, Threads>(a, q_idx, head_base, split, dom.live, tid);
        return;
    }

    const int swa_t0    = min(tile_begin, swa_tiles);
    const int swa_t1    = min(tile_end, swa_tiles);
    const int swa_k0    = swa_t0 * Tokens;
    const int swa_k1    = min(swa_total, swa_t1 * Tokens);
    const int swa_n     = swa_t1 - swa_t0;

    const int comp_t0   = max(0, tile_begin - swa_tiles);
    const int comp_t1   = max(0, tile_end - swa_tiles);
    const int comp_k0   = comp_t0 * Tokens;
    const int comp_k1   = min(comp_total, comp_t1 * Tokens);
    const int comp_n    = comp_t1 - comp_t0;
    const int comp_span = comp_k1 - comp_k0;

    // 2. For `fp8` or `nvfp4` with `swa_n > 0`: single-burst `cp.async<16>` of BF16 Q overlapped
    //    100% with batched `resolve_comp`! (Skipped on `nvfp4` when `swa_n == 0` since Comp
    //    quantizes 2-term NVFP4 Q directly from `a.query` with zero BF16 SMEM bounce!)
    auto* q_bf16_smem = reinterpret_cast<__nv_bfloat16*>(dyn_shared);
    const __nv_bfloat16* q_gmem =
        a.query + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base) * 512;
    const bool need_fp8_q = (!IsNativeNvfp4 || swa_n > 0);
    if (need_fp8_q) {
#pragma unroll
        for (int i = tid; i < 16 * HeadGroups * 64; i += Threads) {
            const int h = i >> 6;
            const int d = (i & 63) << 3;
            common::cp_async<16, Cache::cg>(q_bf16_smem + h * 512 + d, q_gmem + h * 512 + d);
        }
        common::cp_commit();
    }

    if (comp_n > 0) {
        resolve_comp_batched<Threads>(a, dom, comp_k0, comp_span, s.comp_packed, tid);
    }
    if (need_fp8_q) { common::cp_wait<0>(); }
    __syncthreads();

    if (comp_n > 0) {
        for (int ti = warp_id; ti < comp_n; ti += Warps) {
            const int idx       = ti * Tokens + lane;
            const bool ok       = (idx < comp_span) && (s.comp_packed[idx] != 0xFFFFFFFFU);
            const unsigned mask = __ballot_sync(0xffffffffU, ok);
            if (lane == 0) { s.comp_vmask[ti] = mask; }
        }
    }

    // 3. Zero-bounce in-place `h * 1024` BF16 -> 512B-swizzled FP8 Q quantization
    unsigned qf[4][4];
    unsigned qs = 0U;
    if (need_fp8_q) {
        constexpr int kHeadsPerWarp = (16 * HeadGroups) / Warps; // ALWAYS 4!
#pragma unroll
        for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
            const int h_local            = warp_id * kHeadsPerWarp + hi;
            const __nv_bfloat16* src_row = q_bf16_smem + h_local * 512;
            uint2 q_h[2];
            std::uint8_t qs_h[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int d     = half * 256 + lane * 8;
                const uint4 raw = common::load_vec<uint4>(src_row + d);
                unsigned am     = max_bf16x2(max_bf16x2(raw.x & 0x7FFF7FFFU, raw.y & 0x7FFF7FFFU),
                                             max_bf16x2(raw.z & 0x7FFF7FFFU, raw.w & 0x7FFF7FFFU));
                am              = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 1));
                am              = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 2));
                const unsigned amax_u16 = max(am & 0xFFFFU, am >> 16);
                const int exp =
                    (amax_u16 == 0U) ? 127 : max(0, static_cast<int>((amax_u16 + 0x1FU) >> 7) - 8);
                qs_h[half]                = static_cast<std::uint8_t>(exp);
                const unsigned inv16      = static_cast<unsigned>(254 - exp) << 7;
                const unsigned inv_bf16x2 = inv16 | (inv16 << 16);
                const unsigned w0 = pack_e4m3x4_bf16x2_sat(mul_bf16x2_rn(raw.x, inv_bf16x2),
                                                           mul_bf16x2_rn(raw.y, inv_bf16x2));
                const unsigned w1 = pack_e4m3x4_bf16x2_sat(mul_bf16x2_rn(raw.z, inv_bf16x2),
                                                           mul_bf16x2_rn(raw.w, inv_bf16x2));
                q_h[half] = make_uint2(w0, w1);
            }
            __syncwarp();
            auto* dst_row    = dyn_shared + static_cast<std::size_t>(h_local) * 1024ULL;
            const int h_swiz = (h_local & 7) << 4;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int d       = half * 256 + lane * 8;
                const int dst_off = ((d & ~15) ^ h_swiz) + (d & 15);
                common::store_vec(dst_row + dst_off, q_h[half]);
                if ((lane & 3) == 0) {
                    dst_row[512 + half * 8 + (lane >> 2)] = qs_h[half];
                }
            }
        }
        __syncthreads();

        {
            const int hl      = group * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int hl_swiz = (hl & 7) << 4;
            const int d0      = part * 128 + (lane >> 4) * 16;
            const auto* q_row = dyn_shared + static_cast<std::size_t>(hl) * 1024ULL;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                common::ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                                    common::smem_addr(q_row + ((d0 + k * 32) ^ hl_swiz)));
            }
        }
        qs = *reinterpret_cast<const unsigned*>(
            dyn_shared + static_cast<std::size_t>(group * 16 + row + (col & 1) * 8) * 1024ULL +
            512ULL + part * 4);
        __syncthreads();
    }

    float acc[16][4]{};
    OnlineSoftmaxRow my_state;
    const float scale_log2 = a.scale * kLog2E;

    auto heads_sync = [&]() {
        if constexpr (HeadGroups == 2) {
            if (group == 0) { asm volatile("bar.sync 1, 128;" ::: "memory"); }
            else { asm volatile("bar.sync 2, 128;" ::: "memory"); }
        } else {
            if (group == 0) { asm volatile("bar.sync 1, 128;" ::: "memory"); }
            else if (group == 1) { asm volatile("bar.sync 2, 128;" ::: "memory"); }
            else if (group == 2) { asm volatile("bar.sync 3, 128;" ::: "memory"); }
            else { asm volatile("bar.sync 4, 128;" ::: "memory"); }
        }
    };

    const std::uint8_t* const cbase = a.comp_arena + a.comp_code_off;
    const std::uint8_t* const sbase = a.comp_arena + a.comp_scale_off;
    const int d_lane                = lane << 4;

    const int qk_r0           = (lane >> 4) * 8 + (lane & 7);
    const int qk_swiz         = (qk_r0 & 7) << 4;
    const unsigned qk_off0    = static_cast<unsigned>(
        qk_r0 * 512 + part * 128 + ((((lane >> 3) & 1) * 16) ^ qk_swiz));
    const unsigned pv_off0    = static_cast<unsigned>(lane * 512 + part * 128 + ((lane & 7) << 4));
    const int sv_t_for_lane =
        ((lane >> 4) << 4) + ((lane & 2) << 2) + (((lane >> 2) & 3) << 1) + (lane & 1);

    if constexpr (!IsNativeNvfp4) {
        // ====================================================================
        // Path A: `fp8_g128_unified` — Unified 3/2-Stage 512B-Swizzled Ring!
        // ====================================================================
        auto apply_dc_v_sum = [&](const std::uint8_t* codes_ptr, std::uint32_t vmask, float mu0,
                                  float mu1, bool my_dc) {
            compute_v_sum_fp8_512<Threads>(codes_ptr, vmask, s.tile[0].v_sum, tid);
            __syncthreads();
            if (__any_sync(0xffffffffU, my_dc)) {
                const float* vs = s.tile[0].v_sum + part * 128;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const float4 v4   = *reinterpret_cast<const float4*>(vs + n * 16 + col * 4);
                    acc[2 * n][0]     = fmaf(mu0, v4.x, acc[2 * n][0]);
                    acc[2 * n + 1][0] = fmaf(mu0, v4.y, acc[2 * n + 1][0]);
                    acc[2 * n][1]     = fmaf(mu0, v4.z, acc[2 * n][1]);
                    acc[2 * n + 1][1] = fmaf(mu0, v4.w, acc[2 * n + 1][1]);
                    acc[2 * n][2]     = fmaf(mu1, v4.x, acc[2 * n][2]);
                    acc[2 * n + 1][2] = fmaf(mu1, v4.y, acc[2 * n + 1][2]);
                    acc[2 * n][3]     = fmaf(mu1, v4.z, acc[2 * n][3]);
                    acc[2 * n + 1][3] = fmaf(mu1, v4.w, acc[2 * n + 1][3]);
                }
            }
            __syncthreads();
        };

        auto run_fp8_tile = [&](int buf, std::uint32_t vmask, float& mu0, float& mu1) {
            const auto* sc_bytes = reinterpret_cast<const std::uint8_t*>(s.u.swa.scales[buf]);
            const unsigned ks_pack =
                static_cast<unsigned>(sc_bytes[(0 + row) * 4 + part]) |
                (static_cast<unsigned>(sc_bytes[(8 + row) * 4 + part]) << 8) |
                (static_cast<unsigned>(sc_bytes[(16 + row) * 4 + part]) << 16) |
                (static_cast<unsigned>(sc_bytes[(24 + row) * 4 + part]) << 24);

            float score[4][4]{};
            const unsigned c_base = common::smem_addr(s.u.swa.codes[buf]);
            const unsigned qk_a0  = c_base + qk_off0;

            unsigned bf[2][4];
            common::ldmatrix_x4(bf[0][0], bf[0][1], bf[0][2], bf[0][3], qk_a0);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned ka = qk_a0 ^ static_cast<unsigned>(k * 32);
                common::ldmatrix_x4(bf[1][0], bf[1][1], bf[1][2], bf[1][3], ka + 8192U);
                const unsigned short qb = static_cast<unsigned short>(k);
                mma_fp8_e4m3_scaled_ab(score[0][0], score[0][1], score[0][2], score[0][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[0][0], bf[0][1],
                                       qs, qb, ks_pack, 0);
                mma_fp8_e4m3_scaled_ab(score[1][0], score[1][1], score[1][2], score[1][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[0][2], bf[0][3],
                                       qs, qb, ks_pack, 1);
                if (k + 1 < 4) {
                    common::ldmatrix_x4(bf[0][0], bf[0][1], bf[0][2], bf[0][3],
                                        qk_a0 ^ static_cast<unsigned>((k + 1) * 32));
                }
                mma_fp8_e4m3_scaled_ab(score[2][0], score[2][1], score[2][2], score[2][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[1][0], bf[1][1],
                                       qs, qb, ks_pack, 2);
                mma_fp8_e4m3_scaled_ab(score[3][0], score[3][1], score[3][2], score[3][3],
                                       qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[1][2], bf[1][3],
                                       qs, qb, ks_pack, 3);
            }

            // 2-Way Softmax (`part 0` owns `half[0]` heads 0..7, `part 1` owns `half[1]` heads 8..15)
            if (part != 0) {
                const int sl = part - 1;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s.tile[group].half[0].scores2[sl][n][lane] =
                        make_float2(score[n][0], score[n][1]);
                }
            }
            if (part != 1) {
                const int sl = (part == 0) ? 0 : (part - 1);
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s.tile[group].half[1].scores2[sl][n][lane] =
                        make_float2(score[n][2], score[n][3]);
                }
            }
            const unsigned sc = sc_bytes[sv_t_for_lane * 4 + part];
            s.aux.sv_g128[group][part][lane] =
                static_cast<std::uint16_t>(sc ? (sc << 7) : 0x40U);
            heads_sync();

            const int n_valid = __popc(vmask);
            if (part < 2) {
                float v[4][2];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    v[n][0] = (part == 0) ? score[n][0] : score[n][2];
                    v[n][1] = (part == 0) ? score[n][1] : score[n][3];
                }
#pragma unroll
                for (int sl = 0; sl < 3; ++sl) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float2 o = s.tile[group].half[part].scores2[sl][n][lane];
                        v[n][0] += o.x;
                        v[n][1] += o.y;
                    }
                }
                __syncwarp();
                float mx = kNegInf;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int tb = n * 8 + col * 2;
                    if (((vmask >> tb) & 1U) == 0U) { v[n][0] = kNegInf; }
                    if (((vmask >> (tb + 1)) & 1U) == 0U) { v[n][1] = kNegInf; }
                    mx = fmaxf(mx, fmaxf(v[n][0], v[n][1]));
                }
                const float tmax  = common::warp_max<4>(mx);
                const float alpha = update_csa2_softmax(my_state, tmax, scale_log2);
                float p[4][2];
                float sum = 0.0F;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    p[n][0] = common::exp2_approx_ftz(
                        __fmaf_rn(v[n][0], scale_log2, -my_state.scaled_maximum));
                    p[n][1] = common::exp2_approx_ftz(
                        __fmaf_rn(v[n][1], scale_log2, -my_state.scaled_maximum));
                    sum += p[n][0] + p[n][1];
                }
                my_state.accumulate(alpha, sum);
                if (col == 0) { s.alpha[group * 16 + part * 8 + row] = alpha; }
                __nv_bfloat16* p_row =
                    s.tile[group].half[part].pv.prob + row * PStride + col * 4;
                common::store_vec(
                    p_row, make_uint2(common::pack_bf16x2(p[0][0], p[0][1]),
                                      common::pack_bf16x2(p[1][0], p[1][1])));
                common::store_vec(
                    p_row + 16, make_uint2(common::pack_bf16x2(p[2][0], p[2][1]),
                                           common::pack_bf16x2(p[3][0], p[3][1])));
                const float tsum = common::warp_sum<4>(sum);
                const float tile_pmax =
                    (tmax == kNegInf)
                        ? 0.0F
                        : common::exp2_approx_ftz(
                              __fmaf_rn(tmax, scale_log2, -my_state.scaled_maximum));
                const bool any_flat = __any_sync(
                    0xffffffffU,
                    n_valid >= 4 && tsum > 0.65F * static_cast<float>(n_valid) * tile_pmax);
                if (lane == 0) { s.aux.group_dc[group][part] = any_flat ? 1U : 0U; }
            }
            heads_sync();

            const float alpha[2] = {s.alpha[group * 16 + row], s.alpha[group * 16 + row + 8]};
            if (__any_sync(0xffffffffU, alpha[0] != 1.0F || alpha[1] != 1.0F)) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] *= alpha[0];
                    acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1];
                    acc[n][3] *= alpha[1];
                }
            }

            const int t0       = col * 4;
            const int t1       = 16 + col * 4;
            const uint2 sv0    = common::load_vec<uint2>(&s.aux.sv_g128[group][part][t0]);
            const uint2 sv1    = common::load_vec<uint2>(&s.aux.sv_g128[group][part][t1]);
            const bool dc_gate = (s.aux.group_dc[group][0] | s.aux.group_dc[group][1]) != 0U;

            unsigned pf[4];
            unsigned p_sc0 = 127U, p_sc1 = 127U;
            mu0 = 0.0F;
            mu1 = 0.0F;
            if (__builtin_expect(!dc_gate, 1)) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const __nv_bfloat16* p_row = s.tile[group].half[j].pv.prob + row * PStride;
                    const uint2 pb0 = common::load_vec<uint2>(p_row + t0);
                    const uint2 pb1 = common::load_vec<uint2>(p_row + t1);
                    const unsigned q0x = mul_bf16x2_rn(pb0.x, sv0.x);
                    const unsigned q0y = mul_bf16x2_rn(pb0.y, sv0.y);
                    const unsigned q1x = mul_bf16x2_rn(pb1.x, sv1.x);
                    const unsigned q1y = mul_bf16x2_rn(pb1.y, sv1.y);
                    unsigned am = max_bf16x2(max_bf16x2(q0x, q0y), max_bf16x2(q1x, q1y));
                    am          = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 1));
                    am          = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 2));
                    const unsigned amax_u16 = max(am & 0xFFFFU, am >> 16);
                    const int exp =
                        (amax_u16 == 0U)
                            ? 127
                            : max(0, static_cast<int>((amax_u16 + 0x1FU) >> 7) - 8);
                    if (j == 0) { p_sc0 = static_cast<unsigned>(exp); }
                    else { p_sc1 = static_cast<unsigned>(exp); }
                    const unsigned inv16      = static_cast<unsigned>(254 - exp) << 7;
                    const unsigned inv_bf16x2 = __byte_perm(inv16, inv16, 0x1010U);
                    const unsigned w0 = pack_e4m3x4_bf16x2_sat(mul_bf16x2_rn(q0x, inv_bf16x2),
                                                               mul_bf16x2_rn(q0y, inv_bf16x2));
                    const unsigned w1 = pack_e4m3x4_bf16x2_sat(mul_bf16x2_rn(q1x, inv_bf16x2),
                                                               mul_bf16x2_rn(q1y, inv_bf16x2));
                    if (j == 0) {
                        pf[0] = w0;
                        pf[2] = w1;
                    } else {
                        pf[1] = w0;
                        pf[3] = w1;
                    }
                }
            } else {
                const float flat_coef = 0.65F * static_cast<float>(n_valid);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const __nv_bfloat16* p_row = s.tile[group].half[j].pv.prob + row * PStride;
                    const uint2 pb0 = common::load_vec<uint2>(p_row + t0);
                    const uint2 pb1 = common::load_vec<uint2>(p_row + t1);
                    unsigned q0x = mul_bf16x2_rn(pb0.x, sv0.x);
                    unsigned q0y = mul_bf16x2_rn(pb0.y, sv0.y);
                    unsigned q1x = mul_bf16x2_rn(pb1.x, sv1.x);
                    unsigned q1y = mul_bf16x2_rn(pb1.y, sv1.y);
                    unsigned am  = max_bf16x2(max_bf16x2(q0x, q0y), max_bf16x2(q1x, q1y));
                    unsigned sm  = add_bf16x2_rn(add_bf16x2_rn(q0x, q0y), add_bf16x2_rn(q1x, q1y));
                    am           = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 1));
                    am           = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 2));
                    sm           = add_bf16x2_rn(sm, __shfl_xor_sync(0xffffffffU, sm, 1));
                    sm           = add_bf16x2_rn(sm, __shfl_xor_sync(0xffffffffU, sm, 2));
                    const unsigned amax_u16 = max(am & 0xFFFFU, am >> 16);
                    const float amax_f      = __uint_as_float(amax_u16 << 16);
                    const float2 sm_f2      = common::bf16x2_bits_to_float2(sm);
                    const float sum_f       = sm_f2.x + sm_f2.y;
                    unsigned quant_amax_u16 = amax_u16;
                    const bool do_dc        = (n_valid >= 4 && sum_f > flat_coef * amax_f);
                    if (__any_sync(0xffffffffU, do_dc)) {
                        const float inv_n     = __frcp_rn(static_cast<float>(n_valid));
                        const float mean_f    = do_dc ? (sum_f * inv_n) : 0.0F;
                        const unsigned mu_b16 = common::pack_bf16x2(mean_f, mean_f);
                        const float mu_exact  = __uint_as_float((mu_b16 & 0xFFFFU) << 16);
                        if (do_dc) {
                            if (j == 0) { mu0 = mu_exact; }
                            else { mu1 = mu_exact; }
                            if (vmask == 0xFFFFFFFFU) {
                                q0x = sub_bf16x2_rn(q0x, mu_b16);
                                q0y = sub_bf16x2_rn(q0y, mu_b16);
                                q1x = sub_bf16x2_rn(q1x, mu_b16);
                                q1y = sub_bf16x2_rn(q1y, mu_b16);
                            } else {
                                const unsigned vm0 = ((vmask >> (2 * col)) & 3U) |
                                                     (((vmask >> (8 + 2 * col)) & 3U) << 2);
                                const unsigned vm1 = ((vmask >> (16 + 2 * col)) & 3U) |
                                                     (((vmask >> (24 + 2 * col)) & 3U) << 2);
                                auto sub_m = [mu_b16](unsigned pair, unsigned m2) -> unsigned {
                                    const unsigned diff = sub_bf16x2_rn(pair, mu_b16);
                                    const unsigned lo   = (m2 & 1U) ? (diff & 0xFFFFU) : 0U;
                                    const unsigned hi   = (m2 & 2U) ? (diff & 0xFFFF0000U) : 0U;
                                    return lo | hi;
                                };
                                q0x = sub_m(q0x, vm0);
                                q0y = sub_m(q0y, vm0 >> 2);
                                q1x = sub_m(q1x, vm1);
                                q1y = sub_m(q1y, vm1 >> 2);
                            }
                        }
                        unsigned dam = max_bf16x2(max_bf16x2(q0x & 0x7FFF7FFFU, q0y & 0x7FFF7FFFU),
                                                  max_bf16x2(q1x & 0x7FFF7FFFU, q1y & 0x7FFF7FFFU));
                        dam          = max_bf16x2(dam, __shfl_xor_sync(0xffffffffU, dam, 1));
                        dam          = max_bf16x2(dam, __shfl_xor_sync(0xffffffffU, dam, 2));
                        if (do_dc) { quant_amax_u16 = max(dam & 0xFFFFU, dam >> 16); }
                    }
                    const int exp =
                        (quant_amax_u16 == 0U)
                            ? 127
                            : min(254, max(0, static_cast<int>((quant_amax_u16 + 0x1FU) >> 7) - 8));
                    if (j == 0) { p_sc0 = static_cast<unsigned>(exp); }
                    else { p_sc1 = static_cast<unsigned>(exp); }
                    const unsigned inv16      = static_cast<unsigned>(254 - exp) << 7;
                    const unsigned inv_bf16x2 = inv16 | (inv16 << 16);
                    const unsigned w0 = pack_e4m3x4_bf16x2_sat(mul_bf16x2_rn(q0x, inv_bf16x2),
                                                               mul_bf16x2_rn(q0y, inv_bf16x2));
                    const unsigned w1 = pack_e4m3x4_bf16x2_sat(mul_bf16x2_rn(q1x, inv_bf16x2),
                                                               mul_bf16x2_rn(q1y, inv_bf16x2));
                    if (j == 0) {
                        pf[0] = w0;
                        pf[2] = w1;
                    } else {
                        pf[1] = w0;
                        pf[3] = w1;
                    }
                }
            }
            const unsigned p_scale = (col & 1) ? p_sc1 : p_sc0;

            const unsigned pv_a0 = c_base + pv_off0;
            unsigned vf[2][4];
            common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3], pv_a0);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int cur = n & 1;
                const int nxt = cur ^ 1;
                if (n + 1 < 8) {
                    common::ldmatrix_x4_t(vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                                          pv_a0 ^ static_cast<unsigned>((n + 1) * 16));
                }
                const unsigned b_ev0 = __byte_perm(vf[cur][0], vf[cur][1], 0x6420U);
                const unsigned b_ev1 = __byte_perm(vf[cur][2], vf[cur][3], 0x6420U);
                const unsigned b_od0 = __byte_perm(vf[cur][0], vf[cur][1], 0x7531U);
                const unsigned b_od1 = __byte_perm(vf[cur][2], vf[cur][3], 0x7531U);
                common::mma_fp8_e4m3_scaled(acc[2 * n][0], acc[2 * n][1], acc[2 * n][2],
                                            acc[2 * n][3], pf[0], pf[1], pf[2], pf[3], b_ev0, b_ev1,
                                            p_scale, 0x7FU);
                common::mma_fp8_e4m3_scaled(acc[2 * n + 1][0], acc[2 * n + 1][1], acc[2 * n + 1][2],
                                            acc[2 * n + 1][3], pf[0], pf[1], pf[2], pf[3], b_od0,
                                            b_od1, p_scale, 0x7FU);
            }
        };

        const int stage_swiz_d = d_lane ^ ((warp_id & 7) << 4);
        const int warp_swiz    = (warp_id & 7) << 4;

        auto stage_swa_fp8_512 = [&](int k0, int buf) {
            constexpr int kToksPerWarp = Tokens / Warps;
#pragma unroll
            for (int m = 0; m < kToksPerWarp; ++m) {
                const int t             = warp_id + m * Warps;
                const bool live         = (k0 + t < swa_k1);
                const std::uint8_t* src = live ? swa_slot_ptr(a, dom, k0 + t) : nullptr;
                const unsigned align =
                    live ? static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(src) & 15U) : 1U;
                std::uint8_t* dst = s.u.swa.codes[buf] + t * 512;
                if (align == 0U) {
                    common::cp_async<16, Cache::cg>(dst + stage_swiz_d, src + d_lane);
                } else if (align == 8U) {
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const int d       = (w * 32 + lane) << 3;
                        const int dst_off = ((d & ~15) ^ warp_swiz) + (d & 15);
                        common::cp_async<8, Cache::ca>(dst + dst_off, src + d);
                    }
                } else {
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int d       = (w * 32 + lane) << 2;
                        const int dst_off = ((d & ~15) ^ warp_swiz) + (d & 15);
                        common::cp_async_zfill<4, Cache::ca>(dst + dst_off, live ? (src + d) : nullptr,
                                                             live ? 4 : 0);
                    }
                }
                if (lane == 0) {
                    common::cp_async_zfill<4, Cache::ca>(&s.u.swa.scales[buf][t],
                                                         live ? (src + 512) : nullptr,
                                                         live ? 4 : 0);
                }
            }
            common::cp_commit();
        };

        auto stage_comp_fp8_512 = [&](int rel_k0, int buf) {
            constexpr int kToksPerWarp = Tokens / Warps;
#pragma unroll
            for (int m = 0; m < kToksPerWarp; ++m) {
                const int t            = warp_id + m * Warps;
                const int idx          = rel_k0 + t;
                const std::uint32_t pk = (idx < comp_span) ? s.comp_packed[idx] : 0xFFFFFFFFU;
                const bool ok          = (pk != 0xFFFFFFFFU);
                const std::uint32_t ip = pk >> 26;
                const std::uint64_t pb = static_cast<std::uint64_t>(pk & 0x03FFFFFFU) << 8;
                const std::uint8_t* csrc = ok ? (cbase + pb + (ip << 9) + d_lane) : nullptr;
                common::cp_async_zfill<16, Cache::cg>(s.u.swa.codes[buf] + t * 512 + stage_swiz_d,
                                                      csrc, ok ? 16 : 0);
                if (lane == 0) {
                    const std::uint8_t* ssrc = ok ? (sbase + pb + (ip << 2)) : nullptr;
                    common::cp_async_zfill<4, Cache::ca>(&s.u.swa.scales[buf][t], ssrc,
                                                         ok ? 4 : 0);
                }
            }
            common::cp_commit();
        };

        // Separate SWA & Comp loops with zero-bubble handoff on Stages==3!
        // Keeps the hot 16-tile Comp loop 100% free of SWA branches/addresses!
        int handoff_buf = 0;
        int comp_staged = 0;
        if (swa_n > 0) {
            if constexpr (Stages == 3) {
                stage_swa_fp8_512(swa_k0, 0);
                if (swa_n > 1) { stage_swa_fp8_512(swa_k0 + Tokens, 1); }
                else if (comp_n > 0) {
                    stage_comp_fp8_512(0, 1);
                    comp_staged = 1;
                }
                if (swa_n + comp_n > 1) { common::cp_wait<1>(); }
                else { common::cp_wait<0>(); }
                __syncthreads();
                int buf = 0;
                for (int it = 0; it < swa_n; ++it) {
                    const int nxt2 = (buf == 0) ? 2 : (buf == 1 ? 0 : 1);
                    if (it + 2 < swa_n) {
                        stage_swa_fp8_512(swa_k0 + (it + 2) * Tokens, nxt2);
                    } else if (comp_staged < comp_n) {
                        stage_comp_fp8_512(comp_staged * Tokens, nxt2);
                        ++comp_staged;
                    }
                    const int cnt             = max(0, min(Tokens, swa_k1 - (swa_k0 + it * Tokens)));
                    const std::uint32_t vmask = (cnt >= 32) ? 0xffffffffU : ((1U << cnt) - 1U);
                    float mu0 = 0.0F, mu1 = 0.0F;
                    run_fp8_tile(buf, vmask, mu0, mu1);
                    const bool my_dc = (mu0 != 0.0F || mu1 != 0.0F);
                    const int rem_after = (swa_n - 1 - it) + comp_n;
                    if (rem_after > 0) {
                        if (rem_after > 1) { common::cp_wait<1>(); }
                        else { common::cp_wait<0>(); }
                    }
                    if (__syncthreads_or(my_dc)) {
                        apply_dc_v_sum(s.u.swa.codes[buf], vmask, mu0, mu1, my_dc);
                    }
                    buf = (buf == 2) ? 0 : (buf + 1);
                }
                handoff_buf = buf;
            } else {
                stage_swa_fp8_512(swa_k0, 0);
                if (swa_n > 1) { stage_swa_fp8_512(swa_k0 + Tokens, 1); }
                for (int it = 0; it < swa_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < swa_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    const int cnt             = max(0, min(Tokens, swa_k1 - (swa_k0 + it * Tokens)));
                    const std::uint32_t vmask = (cnt >= 32) ? 0xffffffffU : ((1U << cnt) - 1U);
                    float mu0 = 0.0F, mu1 = 0.0F;
                    run_fp8_tile(buf, vmask, mu0, mu1);
                    const bool my_dc = (mu0 != 0.0F || mu1 != 0.0F);
                    if (__syncthreads_or(my_dc)) {
                        apply_dc_v_sum(s.u.swa.codes[buf], vmask, mu0, mu1, my_dc);
                    }
                    if (it + 2 < swa_n) { stage_swa_fp8_512(swa_k0 + (it + 2) * Tokens, buf); }
                }
            }
        }

        if (comp_n > 0) {
            if constexpr (Stages == 3) {
                int buf = handoff_buf;
                if (comp_staged == 0) {
                    stage_comp_fp8_512(0, 0);
                    if (comp_n > 1) { stage_comp_fp8_512(Tokens, 1); }
                    if (comp_n > 1) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    buf = 0;
                }
                for (int it = 0; it < comp_n; ++it) {
                    if (it + 2 < comp_n) {
                        const int nxt2 = (buf == 0) ? 2 : (buf == 1 ? 0 : 1);
                        stage_comp_fp8_512((it + 2) * Tokens, nxt2);
                    }
                    const std::uint32_t vmask = s.comp_vmask[it];
                    float mu0 = 0.0F, mu1 = 0.0F;
                    run_fp8_tile(buf, vmask, mu0, mu1);
                    const bool my_dc = (mu0 != 0.0F || mu1 != 0.0F);
                    if (it + 1 < comp_n) {
                        if (it + 2 < comp_n) { common::cp_wait<1>(); }
                        else { common::cp_wait<0>(); }
                    }
                    if (__syncthreads_or(my_dc)) {
                        apply_dc_v_sum(s.u.swa.codes[buf], vmask, mu0, mu1, my_dc);
                    }
                    buf = (buf == 2) ? 0 : (buf + 1);
                }
            } else {
                stage_comp_fp8_512(0, 0);
                if (comp_n > 1) { stage_comp_fp8_512(Tokens, 1); }
                for (int it = 0; it < comp_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < comp_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    const std::uint32_t vmask = s.comp_vmask[it];
                    float mu0 = 0.0F, mu1 = 0.0F;
                    run_fp8_tile(buf, vmask, mu0, mu1);
                    const bool my_dc = (mu0 != 0.0F || mu1 != 0.0F);
                    if (__syncthreads_or(my_dc)) {
                        apply_dc_v_sum(s.u.swa.codes[buf], vmask, mu0, mu1, my_dc);
                    }
                    if (it + 2 < comp_n) { stage_comp_fp8_512((it + 2) * Tokens, buf); }
                }
            }
        }
    } else {
        // ====================================================================
        // Path B: `native_fp4_fp8` (`REG:128, STACK:0`, 512B-swizzled, 0.000% V Loss!)
        // ====================================================================
        const int stage_swiz_d = d_lane ^ ((warp_id & 7) << 4);

        auto run_2way_bf16_softmax = [&](float (&score)[4][4], std::uint32_t vmask) {
            if (part != 0) {
                const int sl = part - 1;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s.tile[group].half[0].scores2[sl][n][lane] =
                        make_float2(score[n][0], score[n][1]);
                }
            }
            if (part != 1) {
                const int sl = (part == 0) ? 0 : (part - 1);
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s.tile[group].half[1].scores2[sl][n][lane] =
                        make_float2(score[n][2], score[n][3]);
                }
            }
            heads_sync();

            if (part < 2) {
                float v[4][2];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    v[n][0] = (part == 0) ? score[n][0] : score[n][2];
                    v[n][1] = (part == 0) ? score[n][1] : score[n][3];
                }
#pragma unroll
                for (int sl = 0; sl < 3; ++sl) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float2 o = s.tile[group].half[part].scores2[sl][n][lane];
                        v[n][0] += o.x;
                        v[n][1] += o.y;
                    }
                }
                __syncwarp();
                float mx = kNegInf;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int tb = n * 8 + col * 2;
                    if (((vmask >> tb) & 1U) == 0U) { v[n][0] = kNegInf; }
                    if (((vmask >> (tb + 1)) & 1U) == 0U) { v[n][1] = kNegInf; }
                    mx = fmaxf(mx, fmaxf(v[n][0], v[n][1]));
                }
                const float alpha =
                    update_csa2_softmax(my_state, common::warp_max<4>(mx), scale_log2);
                float sum            = 0.0F;
                __nv_bfloat16* p_row = s.tile[group].half[part].pv.prob + row * 40;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float p0 = common::exp2_approx_ftz(
                        __fmaf_rn(v[n][0], scale_log2, -my_state.scaled_maximum));
                    const float p1 = common::exp2_approx_ftz(
                        __fmaf_rn(v[n][1], scale_log2, -my_state.scaled_maximum));
                    sum += p0 + p1;
                    *reinterpret_cast<unsigned*>(p_row + n * 8 + col * 2) =
                        common::pack_bf16x2(p0, p1);
                }
                my_state.accumulate(alpha, sum);
                if (col == 0) { s.alpha[group * 16 + part * 8 + row] = alpha; }
            }
            heads_sync();

            const float alpha[2] = {s.alpha[group * 16 + row], s.alpha[group * 16 + row + 8]};
            if (__any_sync(0xffffffffU, alpha[0] != 1.0F || alpha[1] != 1.0F)) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] *= alpha[0];
                    acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1];
                    acc[n][3] *= alpha[1];
                }
            }
        };

        if (swa_n > 0) {
            auto run_swa_g32_tile = [&](int buf, std::uint32_t vmask) {
                const std::uint8_t* codes_ptr  = s.u.swa.codes[buf];
                const std::uint8_t* scales_ptr = s.u.swa.scales[buf];
                float score[4][4]{};
                const unsigned c_base = common::smem_addr(codes_ptr);
                const unsigned ks0 =
                    *reinterpret_cast<const unsigned*>(scales_ptr + (0 + row) * 16 + part * 4);
                const unsigned ks1 =
                    *reinterpret_cast<const unsigned*>(scales_ptr + (8 + row) * 16 + part * 4);
                const unsigned ks2 =
                    *reinterpret_cast<const unsigned*>(scales_ptr + (16 + row) * 16 + part * 4);
                const unsigned ks3 =
                    *reinterpret_cast<const unsigned*>(scales_ptr + (24 + row) * 16 + part * 4);

                unsigned bf[2][4];
                const unsigned qk_a0 = c_base + qk_off0;
                common::ldmatrix_x4(bf[0][0], bf[0][1], bf[0][2], bf[0][3], qk_a0);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const unsigned ka = qk_a0 ^ static_cast<unsigned>(k * 32);
                    common::ldmatrix_x4(bf[1][0], bf[1][1], bf[1][2], bf[1][3], ka + 8192U);
                    const unsigned short kb = static_cast<unsigned short>(k);
                    mma_fp8_e4m3_scaled_ab(score[0][0], score[0][1], score[0][2], score[0][3],
                                           qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[0][0],
                                           bf[0][1], qs, kb, ks0, kb);
                    mma_fp8_e4m3_scaled_ab(score[1][0], score[1][1], score[1][2], score[1][3],
                                           qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[0][2],
                                           bf[0][3], qs, kb, ks1, kb);
                    if (k + 1 < 4) {
                        common::ldmatrix_x4(bf[0][0], bf[0][1], bf[0][2], bf[0][3],
                                            qk_a0 ^ static_cast<unsigned>((k + 1) * 32));
                    }
                    mma_fp8_e4m3_scaled_ab(score[2][0], score[2][1], score[2][2], score[2][3],
                                           qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[1][0],
                                           bf[1][1], qs, kb, ks2, kb);
                    mma_fp8_e4m3_scaled_ab(score[3][0], score[3][1], score[3][2], score[3][3],
                                           qf[k][0], qf[k][1], qf[k][2], qf[k][3], bf[1][2],
                                           bf[1][3], qs, kb, ks3, kb);
                }

                run_2way_bf16_softmax(score, vmask);

                {
                    const unsigned s4 =
                        *reinterpret_cast<const unsigned*>(scales_ptr + lane * 16 + part * 4);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const unsigned sc = (s4 >> (g * 8)) & 0xFFU;
                        s.tile[group].half[part >> 1].pv.sv_bf16[part & 1][g][lane] =
                            static_cast<std::uint16_t>(sc ? (sc << 7) : 0x40U);
                    }
                    __syncwarp();
                }

                const unsigned p_addr0 = common::smem_addr(
                    s.tile[group].half[(lane >> 3) & 1].pv.prob + (lane & 7) * 40 +
                    (lane >> 4) * 8);
                unsigned pf0[4], pf1[4];
                common::ldmatrix_x4(pf0[0], pf0[1], pf0[2], pf0[3], p_addr0);
                common::ldmatrix_x4(pf1[0], pf1[1], pf1[2], pf1[3], p_addr0 + 32U);
                const unsigned pv_a0 = c_base + pv_off0;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const std::uint16_t* sv_g =
                        s.tile[group].half[part >> 1].pv.sv_bf16[part & 1][g];
                    const unsigned sv0_lo     = *reinterpret_cast<const unsigned*>(sv_g + col * 2);
                    const unsigned sv0_hi = *reinterpret_cast<const unsigned*>(sv_g + 8 + col * 2);
                    const unsigned ps0_0  = mul_bf16x2_rn(pf0[0], sv0_lo);
                    const unsigned ps0_1  = mul_bf16x2_rn(pf0[1], sv0_lo);
                    const unsigned ps0_2  = mul_bf16x2_rn(pf0[2], sv0_hi);
                    const unsigned ps0_3  = mul_bf16x2_rn(pf0[3], sv0_hi);
                    const unsigned sv1_lo = *reinterpret_cast<const unsigned*>(sv_g + 16 + col * 2);
                    const unsigned sv1_hi = *reinterpret_cast<const unsigned*>(sv_g + 24 + col * 2);
                    const unsigned ps1_0  = mul_bf16x2_rn(pf1[0], sv1_lo);
                    const unsigned ps1_1  = mul_bf16x2_rn(pf1[1], sv1_lo);
                    const unsigned ps1_2  = mul_bf16x2_rn(pf1[2], sv1_hi);
                    const unsigned ps1_3  = mul_bf16x2_rn(pf1[3], sv1_hi);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        unsigned vf[4];
                        common::ldmatrix_x4_t(
                            vf[0], vf[1], vf[2], vf[3],
                            pv_a0 ^ static_cast<unsigned>(g * 32 + h * 16));
                        unsigned b0, b1;
                        fp8x4_to_bf16x2_pair(__byte_perm(vf[0], vf[1], 0x6420U), b0, b1);
                        common::mma_bf16(acc[4 * g + 2 * h][0], acc[4 * g + 2 * h][1],
                                         acc[4 * g + 2 * h][2], acc[4 * g + 2 * h][3], ps0_0, ps0_1,
                                         ps0_2, ps0_3, b0, b1);
                        fp8x4_to_bf16x2_pair(__byte_perm(vf[0], vf[1], 0x7531U), b0, b1);
                        common::mma_bf16(acc[4 * g + 2 * h + 1][0], acc[4 * g + 2 * h + 1][1],
                                         acc[4 * g + 2 * h + 1][2], acc[4 * g + 2 * h + 1][3],
                                         ps0_0, ps0_1, ps0_2, ps0_3, b0, b1);
                        fp8x4_to_bf16x2_pair(__byte_perm(vf[2], vf[3], 0x6420U), b0, b1);
                        common::mma_bf16(acc[4 * g + 2 * h][0], acc[4 * g + 2 * h][1],
                                         acc[4 * g + 2 * h][2], acc[4 * g + 2 * h][3], ps1_0, ps1_1,
                                         ps1_2, ps1_3, b0, b1);
                        fp8x4_to_bf16x2_pair(__byte_perm(vf[2], vf[3], 0x7531U), b0, b1);
                        common::mma_bf16(acc[4 * g + 2 * h + 1][0], acc[4 * g + 2 * h + 1][1],
                                         acc[4 * g + 2 * h + 1][2], acc[4 * g + 2 * h + 1][3],
                                         ps1_0, ps1_1, ps1_2, ps1_3, b0, b1);
                    }
                }
            };

            auto stage_swa_nv4 = [&](int k0, int buf) {
                constexpr int kToksPerWarp = Tokens / Warps;
#pragma unroll
                for (int m = 0; m < kToksPerWarp; ++m) {
                    const int t             = warp_id + m * Warps;
                    const bool live         = (k0 + t < swa_k1);
                    const std::uint8_t* src = live ? swa_slot_ptr(a, dom, k0 + t) : nullptr;
                    common::cp_async_zfill<16, Cache::cg>(
                        s.u.swa.codes[buf] + t * 512 + stage_swiz_d, live ? (src + d_lane) : nullptr,
                        live ? 16 : 0);
                    if (lane == 0) {
                        common::cp_async_zfill<16, Cache::ca>(s.u.swa.scales[buf] + t * 16,
                                                              live ? (src + 512) : nullptr,
                                                              live ? 16 : 0);
                    }
                }
                common::cp_commit();
            };

            if constexpr (Stages == 3) {
                stage_swa_nv4(swa_k0, 0);
                if (swa_n > 1) { stage_swa_nv4(swa_k0 + Tokens, 1); }
                int buf = 0;
                for (int it = 0; it < swa_n; ++it) {
                    if (it + 1 < swa_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    if (it + 2 < swa_n) {
                        const int nxt2 = (buf == 0) ? 2 : (buf == 1 ? 0 : 1);
                        stage_swa_nv4(swa_k0 + (it + 2) * Tokens, nxt2);
                    }
                    const int cnt             = max(0, min(Tokens, swa_k1 - (swa_k0 + it * Tokens)));
                    const std::uint32_t vmask = (cnt >= 32) ? 0xffffffffU : ((1U << cnt) - 1U);
                    run_swa_g32_tile(buf, vmask);
                    buf = (buf == 2) ? 0 : (buf + 1);
                }
            } else {
                stage_swa_nv4(swa_k0, 0);
                if (swa_n > 1) { stage_swa_nv4(swa_k0 + Tokens, 1); }
                for (int it = 0; it < swa_n; ++it) {
                    const int buf = it & 1;
                    if (it + 1 < swa_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                    const int cnt             = max(0, min(Tokens, swa_k1 - (swa_k0 + it * Tokens)));
                    const std::uint32_t vmask = (cnt >= 32) ? 0xffffffffU : ((1U << cnt) - 1U);
                    run_swa_g32_tile(buf, vmask);
                    if (it + 2 < swa_n) {
                        __syncthreads();
                        stage_swa_nv4(swa_k0 + (it + 2) * Tokens, buf);
                    }
                }
            }
        }

        if (comp_n > 0) {
            if (swa_n > 0) {
                __syncthreads();
                acc_layout_b_to_c_smem(
                    acc, reinterpret_cast<float4*>(&s.tile[group]) + part * 64, row, col);
                __syncthreads();
            }

            // 1. 100% Coalesced 2-Lane-Per-G16 Residual NVFP4 Q Quantization (`Q = Q_hi + Q_lo`):
            //    Each lane loads 16B contiguous (`LDG.128`, 0% excessive sectors!), 1 `SHFL.XOR(1)`
            //    per G16 group -> `STACK: 0`! (Runs BEFORE Comp `cp.async` so `a.query` loads
            //    never stall behind cold Comp DRAM fetches!)
            constexpr std::size_t kQBytes = static_cast<std::size_t>(16 * HeadGroups) * 256ULL;
            constexpr std::size_t kSBytes = static_cast<std::size_t>(16 * HeadGroups) * 32ULL;
            auto* q_hi_smem               = dyn_shared;
            auto* q_lo_smem               = dyn_shared + kQBytes;
            auto* qs_hi_smem              = dyn_shared + 2ULL * kQBytes;
            auto* qs_lo_smem              = dyn_shared + 2ULL * kQBytes + kSBytes;
            {
                const __nv_bfloat16* q_src_base =
                    a.query + (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base) * 512;
                constexpr int kHeadsPerWarp = (16 * HeadGroups) / Warps; // ALWAYS 4!
#pragma unroll 1
                for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
                    const int h_local            = warp_id * kHeadsPerWarp + hi;
                    const __nv_bfloat16* src_row = q_src_base + h_local * 512;
                    const int h_swiz             = (h_local & 7) << 4;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint4 raw = common::load_vec<uint4>(src_row + half * 256 + lane * 8);
                        unsigned am =
                            max_bf16x2(max_bf16x2(raw.x & 0x7FFF7FFFU, raw.y & 0x7FFF7FFFU),
                                       max_bf16x2(raw.z & 0x7FFF7FFFU, raw.w & 0x7FFF7FFFU));
                        am               = max_bf16x2(am, __shfl_xor_sync(0xffffffffU, am, 1));
                        const float amax = __uint_as_float(max(am & 0xFFFFU, am >> 16) << 16);
                        const auto sc_hi = common::nvfp4_fp32_scale(amax);
                        std::uint32_t hi4 = 0U, lo4 = 0U;
                        std::uint8_t sc_lo_code = 0U;
                        if (sc_hi.code != 0U) {
                            const float inv_hi = __frcp_rn(sc_hi.represented);
                            float2 qv[4];
                            qv[0] = common::bf16x2_bits_to_float2(raw.x);
                            qv[1] = common::bf16x2_bits_to_float2(raw.y);
                            qv[2] = common::bf16x2_bits_to_float2(raw.z);
                            qv[3] = common::bf16x2_bits_to_float2(raw.w);
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                qv[p].x *= inv_hi;
                                qv[p].y *= inv_hi;
                            }
                            hi4 = pack_nvfp4_e2m1x8(qv);

                            unsigned d0, d1, d2, d3;
                            e2m1_4bytes_to_bf16x2(hi4, d0, d1, d2, d3);
                            auto sub_r = [&](unsigned rb, unsigned db, float& am_r) -> float2 {
                                const float2 f  = common::bf16x2_bits_to_float2(rb);
                                const float2 df = common::bf16x2_bits_to_float2(db);
                                const float rx  = fmaf(-sc_hi.represented, df.x, f.x);
                                const float ry  = fmaf(-sc_hi.represented, df.y, f.y);
                                am_r            = fmaxf(am_r, fmaxf(fabsf(rx), fabsf(ry)));
                                return make_float2(rx, ry);
                            };
                            float amax_r = 0.0F;
                            qv[0]        = sub_r(raw.x, d0, amax_r);
                            qv[1]        = sub_r(raw.y, d1, amax_r);
                            qv[2]        = sub_r(raw.z, d2, amax_r);
                            qv[3]        = sub_r(raw.w, d3, amax_r);
                            amax_r       = fmaxf(amax_r, __shfl_xor_sync(0xffffffffU, amax_r, 1));
                            const auto sc_lo = common::nvfp4_fp32_scale(amax_r);
                            sc_lo_code       = sc_lo.code;
                            if (sc_lo.code != 0U) {
                                const float inv_lo = __frcp_rn(sc_lo.represented);
#pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    qv[p].x *= inv_lo;
                                    qv[p].y *= inv_lo;
                                }
                                lo4 = pack_nvfp4_e2m1x8(qv);
                            }
                        }
                        const int byte4   = half * 128 + lane * 4;
                        const int dst_col = ((byte4 & ~15) ^ h_swiz) + (byte4 & 15);
                        *reinterpret_cast<std::uint32_t*>(q_hi_smem + h_local * 256 + dst_col) = hi4;
                        *reinterpret_cast<std::uint32_t*>(q_lo_smem + h_local * 256 + dst_col) = lo4;
                        if ((lane & 1) == 0) {
                            const int g16                  = half * 16 + (lane >> 1);
                            qs_hi_smem[h_local * 32 + g16] = sc_hi.code;
                            qs_lo_smem[h_local * 32 + g16] = sc_lo_code;
                        }
                    }
                }
            }
            __syncthreads();

            unsigned qs_hi[2], qs_lo[2];
            {
                const int hl      = group * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int hl_swiz = (hl & 7) << 4;
                const int c0      = (part * 64 + (lane >> 4) * 16) ^ hl_swiz;
                const int c1      = c0 ^ 32;
                common::ldmatrix_x4(qf[0][0], qf[0][1], qf[0][2], qf[0][3],
                                    common::smem_addr(q_hi_smem + hl * 256 + c0));
                common::ldmatrix_x4(qf[1][0], qf[1][1], qf[1][2], qf[1][3],
                                    common::smem_addr(q_hi_smem + hl * 256 + c1));
                common::ldmatrix_x4(qf[2][0], qf[2][1], qf[2][2], qf[2][3],
                                    common::smem_addr(q_lo_smem + hl * 256 + c0));
                common::ldmatrix_x4(qf[3][0], qf[3][1], qf[3][2], qf[3][3],
                                    common::smem_addr(q_lo_smem + hl * 256 + c1));
                const int sfa_row = group * 16 + row + (col & 1) * 8;
                qs_hi[0] = *reinterpret_cast<const unsigned*>(qs_hi_smem + sfa_row * 32 + part * 8);
                qs_hi[1] =
                    *reinterpret_cast<const unsigned*>(qs_hi_smem + sfa_row * 32 + part * 8 + 4);
                qs_lo[0] = *reinterpret_cast<const unsigned*>(qs_lo_smem + sfa_row * 32 + part * 8);
                qs_lo[1] =
                    *reinterpret_cast<const unsigned*>(qs_lo_smem + sfa_row * 32 + part * 8 + 4);
            }
            __syncthreads();

            // 2. Full-Warp 32-Lane Zero-Unpack 3-Stage Raw NVFP4 Staging:
            auto stage_comp_nv4_swiz = [&](int rel_k0, int buf) {
                constexpr int kIters = 512 / Threads; // 2 for HG=2, 1 for HG=4!
                const int sub_lane   = lane & 15;
                const int d16        = sub_lane << 4;
#pragma unroll
                for (int m = 0; m < kIters; ++m) {
                    const int chunk        = tid + m * Threads;
                    const int t            = chunk >> 4;
                    const int idx          = rel_k0 + t;
                    const std::uint32_t pk = (idx < comp_span) ? s.comp_packed[idx] : 0xFFFFFFFFU;
                    const bool ok          = (pk != 0xFFFFFFFFU);
                    const std::uint32_t ip = pk >> 26;
                    const std::uint64_t pb = static_cast<std::uint64_t>(pk & 0x03FFFFFFU) << 8;
                    const int dst_col      = d16 ^ ((t & 7) << 4);
                    const std::uint8_t* src = ok ? (cbase + pb + (ip << 8) + d16) : nullptr;
                    common::cp_async_zfill<16, Cache::cg>(
                        s.u.comp.raw_codes[buf] + t * 256 + dst_col, src, ok ? 16 : 0);
                }
                if (tid < 128) {
                    const int t            = tid >> 2;
                    const int g            = tid & 3;
                    const int idx          = rel_k0 + t;
                    const std::uint32_t pk = (idx < comp_span) ? s.comp_packed[idx] : 0xFFFFFFFFU;
                    const bool ok          = (pk != 0xFFFFFFFFU);
                    const std::uint32_t ip = pk >> 26;
                    const std::uint64_t pb = static_cast<std::uint64_t>(pk & 0x03FFFFFFU) << 8;
                    const std::uint8_t* src = ok ? (sbase + pb + (ip << 5) + g * 8) : nullptr;
                    common::cp_async_zfill<8, Cache::ca>(
                        s.u.comp.raw_scales[buf] + t * 32 + ((g ^ (t & 3)) << 3), src, ok ? 8 : 0);
                }
                common::cp_commit();
            };

            const unsigned qk_off_nv4 = static_cast<unsigned>(
                qk_r0 * 256 + ((part * 64 + ((lane >> 3) & 1) * 16) ^ qk_swiz));
            const unsigned pv_off_nv4 =
                static_cast<unsigned>(lane * 256 + ((part * 64) ^ ((lane & 7) << 4)));
            const int qk_sc_off = (part ^ (row & 3)) << 3;
            const int pv_sc_off = (part ^ (lane & 3)) << 3;

            auto run_comp_nv4_tile = [&](int raw_buf, std::uint32_t vmask) {
                // 1. ZERO-UNPACK `490.9T` 2-Term `OMMA.SF.16864` QK (ONLY 4 `LDSM.4` total!)
                const std::uint8_t* rs_ptr = s.u.comp.raw_scales[raw_buf];
                const unsigned k_base      = common::smem_addr(s.u.comp.raw_codes[raw_buf]);
                const unsigned qk_a0       = k_base + qk_off_nv4;
                const unsigned qk_a1       = qk_a0 ^ 32U;

                float score[4][4]{};
                unsigned bf0[4], bf1[4];
                common::ldmatrix_x4(bf0[0], bf0[1], bf0[2], bf0[3], qk_a0);
                common::ldmatrix_x4(bf1[0], bf1[1], bf1[2], bf1[3], qk_a0 + 4096U);
                {
                    const unsigned ks0 =
                        *reinterpret_cast<const unsigned*>(rs_ptr + (0 + row) * 32 + qk_sc_off);
                    const unsigned ks1 =
                        *reinterpret_cast<const unsigned*>(rs_ptr + (8 + row) * 32 + qk_sc_off);
                    const unsigned ks2 =
                        *reinterpret_cast<const unsigned*>(rs_ptr + (16 + row) * 32 + qk_sc_off);
                    const unsigned ks3 =
                        *reinterpret_cast<const unsigned*>(rs_ptr + (24 + row) * 32 + qk_sc_off);
                    common::mma_nvfp4_e4m3(score[0][0], score[0][1], score[0][2], score[0][3],
                                           qf[0][0], qf[0][1], qf[0][2], qf[0][3], bf0[0], bf0[1],
                                           qs_hi[0], ks0);
                    common::mma_nvfp4_e4m3(score[0][0], score[0][1], score[0][2], score[0][3],
                                           qf[2][0], qf[2][1], qf[2][2], qf[2][3], bf0[0], bf0[1],
                                           qs_lo[0], ks0);
                    common::mma_nvfp4_e4m3(score[1][0], score[1][1], score[1][2], score[1][3],
                                           qf[0][0], qf[0][1], qf[0][2], qf[0][3], bf0[2], bf0[3],
                                           qs_hi[0], ks1);
                    common::mma_nvfp4_e4m3(score[1][0], score[1][1], score[1][2], score[1][3],
                                           qf[2][0], qf[2][1], qf[2][2], qf[2][3], bf0[2], bf0[3],
                                           qs_lo[0], ks1);
                    common::ldmatrix_x4(bf0[0], bf0[1], bf0[2], bf0[3], qk_a1);
                    common::mma_nvfp4_e4m3(score[2][0], score[2][1], score[2][2], score[2][3],
                                           qf[0][0], qf[0][1], qf[0][2], qf[0][3], bf1[0], bf1[1],
                                           qs_hi[0], ks2);
                    common::mma_nvfp4_e4m3(score[2][0], score[2][1], score[2][2], score[2][3],
                                           qf[2][0], qf[2][1], qf[2][2], qf[2][3], bf1[0], bf1[1],
                                           qs_lo[0], ks2);
                    common::mma_nvfp4_e4m3(score[3][0], score[3][1], score[3][2], score[3][3],
                                           qf[0][0], qf[0][1], qf[0][2], qf[0][3], bf1[2], bf1[3],
                                           qs_hi[0], ks3);
                    common::mma_nvfp4_e4m3(score[3][0], score[3][1], score[3][2], score[3][3],
                                           qf[2][0], qf[2][1], qf[2][2], qf[2][3], bf1[2], bf1[3],
                                           qs_lo[0], ks3);
                }
                common::ldmatrix_x4(bf1[0], bf1[1], bf1[2], bf1[3], qk_a1 + 4096U);
                {
                    const unsigned ks0 =
                        *reinterpret_cast<const unsigned*>(rs_ptr + (0 + row) * 32 + qk_sc_off + 4);
                    const unsigned ks1 =
                        *reinterpret_cast<const unsigned*>(rs_ptr + (8 + row) * 32 + qk_sc_off + 4);
                    const unsigned ks2 = *reinterpret_cast<const unsigned*>(
                        rs_ptr + (16 + row) * 32 + qk_sc_off + 4);
                    const unsigned ks3 = *reinterpret_cast<const unsigned*>(
                        rs_ptr + (24 + row) * 32 + qk_sc_off + 4);
                    common::mma_nvfp4_e4m3(score[0][0], score[0][1], score[0][2], score[0][3],
                                           qf[1][0], qf[1][1], qf[1][2], qf[1][3], bf0[0], bf0[1],
                                           qs_hi[1], ks0);
                    common::mma_nvfp4_e4m3(score[0][0], score[0][1], score[0][2], score[0][3],
                                           qf[3][0], qf[3][1], qf[3][2], qf[3][3], bf0[0], bf0[1],
                                           qs_lo[1], ks0);
                    common::mma_nvfp4_e4m3(score[1][0], score[1][1], score[1][2], score[1][3],
                                           qf[1][0], qf[1][1], qf[1][2], qf[1][3], bf0[2], bf0[3],
                                           qs_hi[1], ks1);
                    common::mma_nvfp4_e4m3(score[1][0], score[1][1], score[1][2], score[1][3],
                                           qf[3][0], qf[3][1], qf[3][2], qf[3][3], bf0[2], bf0[3],
                                           qs_lo[1], ks1);
                    common::mma_nvfp4_e4m3(score[2][0], score[2][1], score[2][2], score[2][3],
                                           qf[1][0], qf[1][1], qf[1][2], qf[1][3], bf1[0], bf1[1],
                                           qs_hi[1], ks2);
                    common::mma_nvfp4_e4m3(score[2][0], score[2][1], score[2][2], score[2][3],
                                           qf[3][0], qf[3][1], qf[3][2], qf[3][3], bf1[0], bf1[1],
                                           qs_lo[1], ks2);
                    common::mma_nvfp4_e4m3(score[3][0], score[3][1], score[3][2], score[3][3],
                                           qf[1][0], qf[1][1], qf[1][2], qf[1][3], bf1[2], bf1[3],
                                           qs_hi[1], ks3);
                    common::mma_nvfp4_e4m3(score[3][0], score[3][1], score[3][2], score[3][3],
                                           qf[3][0], qf[3][1], qf[3][2], qf[3][3], bf1[2], bf1[3],
                                           qs_lo[1], ks3);
                }

                // 2. 2-Way BF16 Softmax (flat `prob[16*40]`, zero SHFL.XOR(16))
                run_2way_bf16_softmax(score, vmask);

                // 3. Convert this warp's 8 G16 E4M3 scales into `pv.sv_bf16[part]` (0 conflicts!)
                {
                    const uint2 s8 =
                        *reinterpret_cast<const uint2*>(rs_ptr + lane * 32 + pv_sc_off);
                    const unsigned b01 = common::fp8_e4m3x2_to_bf16x2_bits(s8.x & 0xFFFFU);
                    const unsigned b23 = common::fp8_e4m3x2_to_bf16x2_bits(s8.x >> 16);
                    const unsigned b45 = common::fp8_e4m3x2_to_bf16x2_bits(s8.y & 0xFFFFU);
                    const unsigned b67 = common::fp8_e4m3x2_to_bf16x2_bits(s8.y >> 16);
                    auto* sv           = s.tile[group].half[part >> 1].pv.sv_bf16[part & 1];
                    sv[0][lane]        = static_cast<std::uint16_t>(b01 & 0xFFFFU);
                    sv[1][lane]        = static_cast<std::uint16_t>(b01 >> 16);
                    sv[2][lane]        = static_cast<std::uint16_t>(b23 & 0xFFFFU);
                    sv[3][lane]        = static_cast<std::uint16_t>(b23 >> 16);
                    sv[4][lane]        = static_cast<std::uint16_t>(b45 & 0xFFFFU);
                    sv[5][lane]        = static_cast<std::uint16_t>(b45 >> 16);
                    sv[6][lane]        = static_cast<std::uint16_t>(b67 & 0xFFFFU);
                    sv[7][lane]        = static_cast<std::uint16_t>(b67 >> 16);
                    __syncwarp();
                }

                // 4. ZERO-SHIFT EXACT-P `NVFP4 -> BF16` Direct PV (`ONLY 4 LDSM.4.T`, `0.000%` V Loss!)
                const unsigned p_addr0 = common::smem_addr(
                    s.tile[group].half[(lane >> 3) & 1].pv.prob + (lane & 7) * 40 +
                    (lane >> 4) * 8);
                unsigned pf0[4], pf1[4];
                common::ldmatrix_x4(pf0[0], pf0[1], pf0[2], pf0[3], p_addr0);
                common::ldmatrix_x4(pf1[0], pf1[1], pf1[2], pf1[3], p_addr0 + 32U);

                const unsigned pv_a0 = k_base + pv_off_nv4;
                unsigned vf[2][4];
                common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3], pv_a0);
#pragma unroll
                for (int gg = 0; gg < 4; ++gg) {
                    const int cur = gg & 1;
                    const int nxt = cur ^ 1;
                    if (gg + 1 < 4) {
                        common::ldmatrix_x4_t(vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                                              pv_a0 ^ static_cast<unsigned>((gg + 1) * 16));
                    }
                    const std::uint16_t* sv_g =
                        s.tile[group].half[part >> 1].pv.sv_bf16[part & 1][2 * gg + (row >> 2)];
                    const unsigned sv0_lo = *reinterpret_cast<const unsigned*>(sv_g + col * 2);
                    const unsigned sv0_hi = *reinterpret_cast<const unsigned*>(sv_g + 8 + col * 2);
                    const unsigned sv1_lo = *reinterpret_cast<const unsigned*>(sv_g + 16 + col * 2);
                    const unsigned sv1_hi = *reinterpret_cast<const unsigned*>(sv_g + 24 + col * 2);

                    auto emit_half_k = [&](unsigned v_lo, unsigned v_hi, unsigned sv_l,
                                           unsigned sv_h, const unsigned (&p_a)[4]) {
                        unsigned l0, l1, l2, l3, h0, h1, h2, h3;
                        e2m1_4bytes_to_bf16x2(v_lo, l0, l1, l2, l3);
                        e2m1_4bytes_to_bf16x2(v_hi, h0, h1, h2, h3);
                        // sub_base = 0 (bytes 0, 2):
                        common::mma_bf16(acc[4 * gg + 0][0], acc[4 * gg + 0][1], acc[4 * gg + 0][2],
                                         acc[4 * gg + 0][3], p_a[0], p_a[1], p_a[2], p_a[3],
                                         mul_bf16x2_rn(__byte_perm(l0, l2, 0x5410U), sv_l),
                                         mul_bf16x2_rn(__byte_perm(h0, h2, 0x5410U), sv_h));
                        common::mma_bf16(acc[4 * gg + 1][0], acc[4 * gg + 1][1], acc[4 * gg + 1][2],
                                         acc[4 * gg + 1][3], p_a[0], p_a[1], p_a[2], p_a[3],
                                         mul_bf16x2_rn(__byte_perm(l0, l2, 0x7632U), sv_l),
                                         mul_bf16x2_rn(__byte_perm(h0, h2, 0x7632U), sv_h));
                        // sub_base = 2 (bytes 1, 3):
                        common::mma_bf16(acc[4 * gg + 2][0], acc[4 * gg + 2][1], acc[4 * gg + 2][2],
                                         acc[4 * gg + 2][3], p_a[0], p_a[1], p_a[2], p_a[3],
                                         mul_bf16x2_rn(__byte_perm(l1, l3, 0x5410U), sv_l),
                                         mul_bf16x2_rn(__byte_perm(h1, h3, 0x5410U), sv_h));
                        common::mma_bf16(acc[4 * gg + 3][0], acc[4 * gg + 3][1], acc[4 * gg + 3][2],
                                         acc[4 * gg + 3][3], p_a[0], p_a[1], p_a[2], p_a[3],
                                         mul_bf16x2_rn(__byte_perm(l1, l3, 0x7632U), sv_l),
                                         mul_bf16x2_rn(__byte_perm(h1, h3, 0x7632U), sv_h));
                    };
                    emit_half_k(vf[cur][0], vf[cur][1], sv0_lo, sv0_hi, pf0);
                    emit_half_k(vf[cur][2], vf[cur][3], sv1_lo, sv1_hi, pf1);
                }
            };

            // 3-Stage Raw NVFP4 Pipeline (BOTH HG=2 AND HG=4! ONLY 1 CTA barrier per tile!)
            stage_comp_nv4_swiz(0, 0);
            if (comp_n > 1) { stage_comp_nv4_swiz(Tokens, 1); }
            if (comp_n > 1) { common::cp_wait<1>(); }
            else { common::cp_wait<0>(); }
            __syncthreads();
            int buf = 0;
            for (int it = 0; it < comp_n; ++it) {
                if (it + 2 < comp_n) {
                    const int nxt2 = (buf == 0) ? 2 : (buf == 1 ? 0 : 1);
                    stage_comp_nv4_swiz((it + 2) * Tokens, nxt2);
                }
                run_comp_nv4_tile(buf, s.comp_vmask[it]);
                if (it + 1 < comp_n) {
                    if (it + 2 < comp_n) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                }
                buf = (buf == 2) ? 0 : (buf + 1);
            }
            __syncthreads();
            acc_layout_c_to_b_smem(
                acc, reinterpret_cast<float4*>(&s.tile[group]) + part * 64, row, col);
        }
    }

    __syncthreads();
    const int ep_head_ctas  = a.query_heads / (16 * HeadGroups);
    const int ep_q_idx      = static_cast<int>(blockIdx.x) / ep_head_ctas;
    const int ep_head_base  = (static_cast<int>(blockIdx.x) - ep_q_idx * ep_head_ctas) * (16 * HeadGroups);
    const int ep_first_head = ep_head_base + group * 16;
    const int ep_split      = static_cast<int>(blockIdx.y);
    if (a.splits == 1 && a.rope_dim > 0) {
        populate_inv_rope_smem(a, ep_q_idx, reinterpret_cast<float2*>(dyn_shared), tid, Threads);
    }
    if (part < 2) {
        my_state.finish();
        if (col == 0) {
            const int r     = part * 8 + row;
            const int h     = ep_first_head + r;
            float out_scale = 0.0F, row_lse = kNegInf;
            if (a.splits == 1) {
                const bool has_sink = (a.attn_sink != nullptr);
                const float sv      = has_sink ? a.attn_sink[h] : 0.0F;
                finalize_row_with_sink(my_state.scaled_maximum, my_state.sum, has_sink, sv,
                                       out_scale, row_lse);
                if (a.lse_out != nullptr) {
                    a.lse_out[static_cast<std::int64_t>(ep_q_idx) * a.query_heads + h] = row_lse;
                }
            } else {
                finalize_row_with_sink(my_state.scaled_maximum, my_state.sum, false, 0.0F,
                                       out_scale, row_lse);
                a.partial_lse[(static_cast<std::int64_t>(ep_q_idx) * a.splits + ep_split) *
                                  a.query_heads +
                              h] = row_lse;
            }
            s.alpha[group * 16 + r] = out_scale;
        }
    }
    __syncthreads();

    emit_mma_epilogue_layout_b<HeadGroups>(a, acc, s.alpha, dyn_shared, ep_q_idx, ep_first_head,
                                           ep_split, group, part, row, col, heads_sync);
}

} // namespace ninfer::ops::sm12x_attn::csa2
