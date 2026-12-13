#include "shared/sm12x/attention/qsa/launch.h"

#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/core/hadamard.cuh"
#include "shared/sm12x/attention/core/kv_codec.cuh"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {
namespace {

constexpr float kQsaScaleLog2E = 1.4426950408889634074F / 16.0F; // log2(e) / sqrt(256)

// Union tile descriptor for Prefill (T >= 8): ~12 KB per 8-query tile, O(1) independent of L!
struct QsaUnionTile {
    static constexpr int kUnionLimit   = 1024;
    static constexpr int kSubLimit     = 768;
    static constexpr int kMaxIds       = 1536; // 2 * kSubLimit
    static constexpr int kKindEmpty    = 0;
    static constexpr int kKindUnion8   = 2;
    static constexpr int kKindSub4     = 3;
    static constexpr int kKindFallback = 4;

    std::int32_t kind         = kKindEmpty;
    std::int32_t count        = 0; // Union8 blocks or Dense max_tokens
    std::int32_t sub_count[2] = {0, 0};
    std::uint32_t live_mask   = 0;
    std::int32_t table_row    = 0;
    std::int32_t q_start      = 0;
    std::int32_t q_count      = 0;
    std::int32_t ids[kMaxIds];
    std::uint32_t masks[kMaxIds];
};
static_assert(sizeof(QsaUnionTile) <= common::kQsaUnionTileMaxBytes);

__device__ __forceinline__ int locate_ragged_seq_gqa(const std::int32_t* cu_seqlens, int num_seqs,
                                                     int q) {
    int lo = 0;
    int hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecUsesF16Q() {
    return Codec != common::KvCodecKind::Bf16F16 && Codec != common::KvCodecKind::Bf16Bf16;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecUsesF16V() {
    return Codec != common::KvCodecKind::Bf16Bf16;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecHadK() {
    return Codec != common::KvCodecKind::Bf16F16 && Codec != common::KvCodecKind::Bf16Bf16;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecHadV() {
    return Codec == common::KvCodecKind::Nvfp4G16 || Codec == common::KvCodecKind::K8V4;
}

template <common::KvCodecKind Codec>
__device__ __forceinline__ void qsa_mma_qk(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                           unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    if constexpr (kCodecUsesF16Q<Codec>()) {
        common::mma_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    } else {
        common::mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
}

template <common::KvCodecKind Codec>
__device__ __forceinline__ void qsa_mma_pv(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                           unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    if constexpr (kCodecUsesF16V<Codec>()) {
        common::mma_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    } else {
        common::mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
}

template <common::KvCodecKind Codec>
__device__ __forceinline__ std::uint32_t qsa_pack_p(float lo, float hi) {
    if constexpr (kCodecUsesF16V<Codec>()) {
        return common::pack_f16x2(lo, hi);
    } else {
        return common::pack_bf16x2(lo, hi);
    }
}

// Stage 1 query head (256 dims) into XOR-swizzled SMEM row `dst_row` (BF16 or FP16 depending on Codec),
// applying H256/16 Hadamard when kCodecHadK<Codec>() is true. Full warp collaborates!
template <common::KvCodecKind Codec>
__device__ __forceinline__ void prepare_q_head_to_smem_warp(const __nv_bfloat16* src_q,
                                                            std::uint16_t* dst_row, int lane) {
    const uint4 raw = common::load_vec<uint4>(src_q + lane * 8);
    float vals[8];
    const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
    const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
    const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
    const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
    vals[0] = p0.x; vals[1] = p0.y; vals[2] = p1.x; vals[3] = p1.y;
    vals[4] = p2.x; vals[5] = p2.y; vals[6] = p3.x; vals[7] = p3.y;

    if constexpr (kCodecHadK<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }

    uint4 packed;
    if constexpr (kCodecUsesF16Q<Codec>()) {
        packed = make_uint4(common::pack_f16x2(vals[0], vals[1]),
                            common::pack_f16x2(vals[2], vals[3]),
                            common::pack_f16x2(vals[4], vals[5]),
                            common::pack_f16x2(vals[6], vals[7]));
    } else {
        packed = raw; // Unquantized K has no Hadamard -> exact BF16 copy!
    }
    // Note: row swizzle applied by caller via swizzle_xor_64(row, lane*8)!
    common::store_vec(dst_row, packed);
}

// ============================================================================
// Aliased cp.async<16, cg> KV Staging + Register-Scale SMEM Expand Helpers
//   - All 6 codecs (Bf16F16, Bf16Bf16, Int8G64, Fp8G128, Nvfp4G16, K8V4)
//   - Quantized codecs: raw codes staged via 16B cp.async into kv_raw while
//     MMA consumes kv_dec (100% DRAM/compute overlap, 0B SMEM for FP8/Int8 scales!).
//   - Unquantized codecs: 16B cp.async directly into XOR-swizzled kv_dec.
// ============================================================================
template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecQuantized() {
    return Codec != common::KvCodecKind::Bf16F16 && Codec != common::KvCodecKind::Bf16Bf16;
}

template <common::KvCodecKind Codec, bool IsValue>
__host__ __device__ constexpr bool kPlaneIsFp8() {
    return (Codec == common::KvCodecKind::Fp8G128) ||
           (Codec == common::KvCodecKind::K8V4 && !IsValue);
}

template <common::KvCodecKind Codec, bool IsValue>
__host__ __device__ constexpr bool kPlaneIsNvfp4() {
    return (Codec == common::KvCodecKind::Nvfp4G16) ||
           (Codec == common::KvCodecKind::K8V4 && IsValue);
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr int qsa_kv_raw_bytes(int N) {
    if constexpr (!kCodecQuantized<Codec>()) {
        return 0;
    } else if constexpr (Codec == common::KvCodecKind::Nvfp4G16) {
        return N * (128 + 16);
    } else {
        return N * 256; // Covers FP8 (256B), Int8 (256B), and K8V4 (max(256, 144) = 256B)
    }
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr int qsa_kv_scale_smem_bytes(int N) {
    if constexpr (Codec == common::KvCodecKind::Fp8G128 || Codec == common::KvCodecKind::K8V4) {
        return N * 2; // 1 byte UE8M0 per 128-elem half-row (64B for N=32, 128B for N=64)
    } else if constexpr (Codec == common::KvCodecKind::Int8G64) {
        return N * 4 * static_cast<int>(sizeof(__half)); // 256B for N=32, 512B for N=64
    } else {
        return 0;
    }
}

template <common::KvCodecKind Codec, int N, bool IsValue, int kThreads = 256>
__device__ __forceinline__ void qsa_stage_kv_async(
    const QsaSparseGqaLaunchArgs& a, int hkv, const std::uint8_t* const* page_ptrs,
    const std::uint16_t* tok0_arr, const std::uint8_t* row_mask_or_len, bool is_union_mask,
    std::uint16_t* kv_dec_dst, std::uint8_t* kv_raw_dst, void* sm_sc, int tid) {
    constexpr int kD            = 256;
    const std::size_t data_off  = IsValue ? a.main_desc.v_data_off : a.main_desc.k_data_off;
    const std::size_t scale_off = IsValue ? a.main_desc.v_scale_off : a.main_desc.k_scale_off;
    const std::uint32_t bt      = a.main_desc.block_tokens;
    const void* dummy_src       = a.main_desc.arena_base;

    auto row_is_valid = [&](int row) -> bool {
        const int bi  = row >> 2;
        const int sub = row & 3;
        if (page_ptrs[bi] == nullptr) { return false; }
        if (is_union_mask) {
            const std::uint32_t m =
                (reinterpret_cast<const std::uint32_t*>(row_mask_or_len)[bi] >> (sub * 8)) & 0xffU;
            return m != 0U;
        }
        return sub < static_cast<int>(row_mask_or_len[bi]);
    };

    if constexpr (!kCodecQuantized<Codec>()) {
        constexpr int kVecs = N * (kD / 8); // N * 32
#pragma unroll
        for (int i = tid; i < kVecs; i += kThreads) {
            const int row  = i >> 5;
            const int col8 = (i & 31) * 8;
            const bool ok  = row_is_valid(row);
            auto* dst      = kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8);
            const void* sp = dummy_src;
            if (ok) {
                const int bi = row >> 2;
                const std::size_t sr =
                    static_cast<std::size_t>(hkv) * bt +
                    (static_cast<std::uint32_t>(tok0_arr[bi]) + static_cast<std::uint32_t>(row & 3));
                sp = page_ptrs[bi] + data_off + (sr * kD + col8) * 2U;
            }
            common::cp_async_zfill<16, Cache::cg>(dst, sp, ok ? 16 : 0);
        }
    } else if constexpr (kPlaneIsFp8<Codec, IsValue>()) {
        constexpr int kVecs = N * (kD / 16); // N * 16
#pragma unroll
        for (int i = tid; i < kVecs; i += kThreads) {
            const int row   = i >> 4;
            const int col16 = (i & 15) * 16;
            const bool ok   = row_is_valid(row);
            const void* sp  = dummy_src;
            if (ok) {
                const int bi = row >> 2;
                const std::size_t sr =
                    static_cast<std::size_t>(hkv) * bt +
                    (static_cast<std::uint32_t>(tok0_arr[bi]) + static_cast<std::uint32_t>(row & 3));
                sp = page_ptrs[bi] + data_off + sr * kD + col16;
            }
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + row * kD + col16, sp, ok ? 16 : 0);
        }
        for (int s_i = tid; s_i < N * 2; s_i += kThreads) {
            const int row  = s_i >> 1;
            const int half = s_i & 1;
            std::uint8_t s = 127U;
            if (row_is_valid(row)) {
                const int bi = row >> 2;
                const std::size_t sr =
                    static_cast<std::size_t>(hkv) * bt +
                    (static_cast<std::uint32_t>(tok0_arr[bi]) + static_cast<std::uint32_t>(row & 3));
                s = __ldg(page_ptrs[bi] + scale_off + sr * 2U + static_cast<std::size_t>(half));
            }
            static_cast<std::uint8_t*>(sm_sc)[s_i] = s;
        }
    } else if constexpr (kPlaneIsNvfp4<Codec, IsValue>()) {
        constexpr int kVecs = N * (kD / 32); // N * 8
#pragma unroll
        for (int i = tid; i < kVecs; i += kThreads) {
            const int row   = i >> 3;
            const int off16 = (i & 7) * 16;
            const bool ok   = row_is_valid(row);
            const void* sp  = dummy_src;
            if (ok) {
                const int bi = row >> 2;
                const std::size_t sr =
                    static_cast<std::size_t>(hkv) * bt +
                    (static_cast<std::uint32_t>(tok0_arr[bi]) + static_cast<std::uint32_t>(row & 3));
                sp = page_ptrs[bi] + data_off + sr * 128U + off16;
            }
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + row * 128 + off16, sp, ok ? 16 : 0);
        }
        for (int s_i = tid; s_i < N; s_i += kThreads) {
            const int row  = s_i;
            const bool ok  = row_is_valid(row);
            const void* sp = dummy_src;
            if (ok) {
                const int bi = row >> 2;
                const std::size_t sr =
                    static_cast<std::size_t>(hkv) * bt +
                    (static_cast<std::uint32_t>(tok0_arr[bi]) + static_cast<std::uint32_t>(row & 3));
                sp = page_ptrs[bi] + scale_off + sr * 16U;
            }
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + N * 128 + row * 16, sp, ok ? 16 : 0);
        }
    } else {
        constexpr int kVecs = N * (kD / 16);
#pragma unroll
        for (int i = tid; i < kVecs; i += kThreads) {
            const int row   = i >> 4;
            const int col16 = (i & 15) * 16;
            const bool ok   = row_is_valid(row);
            const void* sp  = dummy_src;
            if (ok) {
                const int bi = row >> 2;
                const std::size_t sr =
                    static_cast<std::size_t>(hkv) * bt +
                    (static_cast<std::uint32_t>(tok0_arr[bi]) + static_cast<std::uint32_t>(row & 3));
                sp = page_ptrs[bi] + data_off + sr * kD + col16;
            }
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + row * kD + col16, sp, ok ? 16 : 0);
        }
        for (int s_i = tid; s_i < N * 4; s_i += kThreads) {
            const int row = s_i >> 2;
            const int g64 = s_i & 3;
            __half s      = __float2half_rn(0.0F);
            if (row_is_valid(row)) {
                const int bi = row >> 2;
                const std::size_t sr =
                    static_cast<std::size_t>(hkv) * bt +
                    (static_cast<std::uint32_t>(tok0_arr[bi]) + static_cast<std::uint32_t>(row & 3));
                const auto* sc_ptr = reinterpret_cast<const __half*>(page_ptrs[bi] + scale_off);
                s                  = __ldg(sc_ptr + sr * 4U + static_cast<std::size_t>(g64));
            }
            static_cast<__half*>(sm_sc)[s_i] = s;
        }
    }
    common::cp_commit();
}

template <common::KvCodecKind Codec, int N, bool IsValue, int kThreads = 256>
__device__ __forceinline__ void qsa_expand_kv_from_raw(
    const std::uint8_t* kv_raw_src, std::uint16_t* kv_dec_dst, const void* sm_sc, int tid) {
    if constexpr (!kCodecQuantized<Codec>()) {
        return;
    } else if constexpr (kPlaneIsFp8<Codec, IsValue>()) {
        constexpr int kD     = 256;
        constexpr int kWarps = kThreads / 32;
        const int warp       = tid >> 5;
        const int lane       = tid & 31;
        const int half       = lane >> 4;
        const int col8       = lane * 8;
        const auto* sc_u8    = static_cast<const std::uint8_t*>(sm_sc);

        bool fast_ok = true;
        for (int s_i = tid; s_i < N * 2; s_i += kThreads) {
            const int s = static_cast<int>(sc_u8[s_i]);
            fast_ok     = fast_ok && (s >= 103) && (s <= 142);
        }
        const bool all_fast = (__syncthreads_and(fast_ok ? 1 : 0) != 0);
        if (all_fast) {
#pragma unroll
            for (int row = warp; row < N; row += kWarps) {
                const int sc_i    = static_cast<int>(sc_u8[row * 2 + half]);
                const __half mult = __float2half_rn(__uint_as_float(static_cast<unsigned>(sc_i) << 23));
                const int4 dec    = common::fp8_dequant_f16x8_scaled(kv_raw_src + row * kD + col8, mult);
                common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
            }
        } else {
#pragma unroll
            for (int row = warp; row < N; row += kWarps) {
                const int sc_i    = static_cast<int>(sc_u8[row * 2 + half]);
                const int primary = min(142, max(113, sc_i));
                const __half first =
                    __ushort_as_half(static_cast<unsigned short>((primary - 112) << 10));
                int4 dec = common::fp8_dequant_f16x8_scaled(kv_raw_src + row * kD + col8, first);
                if (sc_i != primary) {
                    const int residual = min(15, max(-24, sc_i - primary));
                    const __half sec =
                        __float2half_rn(__uint_as_float(static_cast<unsigned>(residual + 127) << 23));
                    const __half2 res_mul = __halves2half2(sec, sec);
                    auto* pairs           = reinterpret_cast<__half2*>(&dec);
#pragma unroll
                    for (int p = 0; p < 4; ++p) { pairs[p] = __hmul2(pairs[p], res_mul); }
                }
                common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
            }
        }
    } else if constexpr (kPlaneIsNvfp4<Codec, IsValue>()) {
        constexpr int kD    = 256;
        constexpr int kVecs = N * (kD / 8);
        const auto* sc_base = kv_raw_src + N * 128;
#pragma unroll
        for (int i = tid; i < kVecs; i += kThreads) {
            const int row         = i >> 5;
            const int col8        = (i & 31) * 8;
            const std::uint8_t sc = sc_base[row * 16 + (col8 >> 4)];
            const int4 dec =
                common::nvfp4_dequant_f16x8(kv_raw_src + row * 128 + (col8 >> 1), sc);
            common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
        }
    } else {
        constexpr int kD     = 256;
        constexpr int kWarps = kThreads / 32;
        const int warp       = tid >> 5;
        const int lane       = tid & 31;
        const int g64        = lane >> 3;
        const int col8       = lane * 8;
        const auto* sc_f16   = static_cast<const __half*>(sm_sc);
#pragma unroll
        for (int row = warp; row < N; row += kWarps) {
            const int4 dec = common::int8_dequant_f16x8(
                reinterpret_cast<const std::int8_t*>(kv_raw_src + row * kD + col8),
                sc_f16[row * 4 + g64]);
            common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
        }
    }
}

// ============================================================================
// REGIME 1: 64-Thread 4-CTA/SM Zero-Spill Transposed Compact MMA Kernel
//   Computes QK = K * Q^T (m16n8k16) and PV = V^T * P (m16n8k16) across FULL D=256
//   per warp in acc[16][4] (64 regs) — ZERO Split-D, ZERO SMEM meta/scales, <= 24.0 KiB!
//   - G <= 8:  64 threads = 2 SeqWarps x 1 HeadPacket, kN=32 (1 tile/warp), 4 CTAs/SM
//   - G == 12: 64 threads = 1 SeqWarp  x 2 HeadPackets (6h each), kN=32 (2 tiles/warp),
//              4 CTAs/SM (680 concurrent CTAs on 5090, 192 on Spark, ZERO cross-warp merge!)
// ============================================================================
template <common::KvCodecKind Codec>
constexpr int qsa_compact_smem_bytes() {
    // Quantized: kv_dec (16 KiB) + kv_raw (8 KiB or 4.5 KiB) = <= 24,576 B (EXACT 4 CTAs/SM!).
    // Unquantized: kv_dec (16 KiB) + 256 B red_ml = 16,640 B (4+ CTAs/SM!).
    return kCodecQuantized<Codec>()
               ? (32 * 256 * static_cast<int>(sizeof(std::uint16_t)) + qsa_kv_raw_bytes<Codec>(32))
               : (32 * 256 * static_cast<int>(sizeof(std::uint16_t)) + 256);
}

struct CompactMetaReg {
    const std::uint8_t* ptr = nullptr;
    std::uint16_t tok0      = 0U;
    std::uint8_t len        = 0U;
};

struct CompactScaleReg {
    std::uint8_t fp8_sc = 127U;
    unsigned int8_h2    = 0U;
};

template <common::KvCodecKind Codec, bool IsValue>
__device__ __forceinline__ CompactScaleReg qsa_stage_kv_async_64(
    const QsaSparseGqaLaunchArgs& a, int hkv, CompactMetaReg meta, std::uint16_t* kv_dec_dst,
    std::uint8_t* kv_raw_dst, int tid) {
    constexpr int kN            = 32;
    constexpr int kD            = 256;
    const std::size_t data_off  = IsValue ? a.main_desc.v_data_off : a.main_desc.k_data_off;
    const std::size_t scale_off = IsValue ? a.main_desc.v_scale_off : a.main_desc.k_scale_off;
    const std::uint32_t bt      = a.main_desc.block_tokens;
    const void* dummy_src       = a.main_desc.arena_base;

    const auto meta_ptr_u  = reinterpret_cast<std::uintptr_t>(meta.ptr);
    const auto meta_tok_u  = static_cast<std::uint32_t>(meta.tok0);
    const int meta_len_i   = static_cast<int>(meta.len);

    auto fetch_row_src = [&](int row, const std::uint8_t*& pg_out, std::size_t& sr_out) -> bool {
        const int bi  = row >> 2;
        const int sub = row & 3;
        const auto p  = __shfl_sync(0xffffffffU, meta_ptr_u, bi);
        const auto t0 = __shfl_sync(0xffffffffU, meta_tok_u, bi);
        const int bl  = __shfl_sync(0xffffffffU, meta_len_i, bi);
        pg_out        = reinterpret_cast<const std::uint8_t*>(p);
        sr_out        = static_cast<std::size_t>(hkv) * bt + (t0 + static_cast<std::uint32_t>(sub));
        return (pg_out != nullptr) && (sub < bl);
    };

    CompactScaleReg rsc{};

    if constexpr (!kCodecQuantized<Codec>()) {
        constexpr int kVecs = kN * (kD / 8); // 1024 = 16 * 64
#pragma unroll
        for (int i = tid; i < kVecs; i += 64) {
            const int row  = i >> 5;
            const int col8 = (i & 31) * 8;
            const std::uint8_t* pg = nullptr;
            std::size_t sr         = 0;
            const bool ok          = fetch_row_src(row, pg, sr);
            auto* dst              = kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8);
            const void* sp         = ok ? (pg + data_off + (sr * kD + col8) * 2U) : dummy_src;
            common::cp_async_zfill<16, Cache::cg>(dst, sp, ok ? 16 : 0);
        }
    } else if constexpr (kPlaneIsFp8<Codec, IsValue>()) {
        constexpr int kVecs = kN * (kD / 16); // 512 = 8 * 64
#pragma unroll
        for (int i = tid; i < kVecs; i += 64) {
            const int row   = i >> 4;
            const int col16 = (i & 15) * 16;
            const std::uint8_t* pg = nullptr;
            std::size_t sr         = 0;
            const bool ok          = fetch_row_src(row, pg, sr);
            const void* sp         = ok ? (pg + data_off + sr * kD + col16) : dummy_src;
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + row * kD + col16, sp, ok ? 16 : 0);
        }
        // Warp 0 holds rows 0..15 scales (2 per row = 32 lanes), Warp 1 holds rows 16..31!
        const int s_row        = tid >> 1;
        const int s_half       = tid & 1;
        const std::uint8_t* pg = nullptr;
        std::size_t sr         = 0;
        if (fetch_row_src(s_row, pg, sr)) {
            rsc.fp8_sc = __ldg(pg + scale_off + sr * 2U + static_cast<std::size_t>(s_half));
        }
    } else if constexpr (kPlaneIsNvfp4<Codec, IsValue>()) {
        constexpr int kVecs = kN * (kD / 32); // 256 = 4 * 64
#pragma unroll
        for (int i = tid; i < kVecs; i += 64) {
            const int row   = i >> 3;
            const int off16 = (i & 7) * 16;
            const std::uint8_t* pg = nullptr;
            std::size_t sr         = 0;
            const bool ok          = fetch_row_src(row, pg, sr);
            const void* sp         = ok ? (pg + data_off + sr * 128U + off16) : dummy_src;
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + row * 128 + off16, sp, ok ? 16 : 0);
        }
        if (tid < kN) {
            const int row          = tid;
            const std::uint8_t* pg = nullptr;
            std::size_t sr         = 0;
            const bool ok          = fetch_row_src(row, pg, sr);
            const void* sp         = ok ? (pg + scale_off + sr * 16U) : dummy_src;
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + kN * 128 + row * 16, sp,
                                                  ok ? 16 : 0);
        }
    } else {
        constexpr int kVecs = kN * (kD / 16); // 512 = 8 * 64
#pragma unroll
        for (int i = tid; i < kVecs; i += 64) {
            const int row   = i >> 4;
            const int col16 = (i & 15) * 16;
            const std::uint8_t* pg = nullptr;
            std::size_t sr         = 0;
            const bool ok          = fetch_row_src(row, pg, sr);
            const void* sp         = ok ? (pg + data_off + sr * kD + col16) : dummy_src;
            common::cp_async_zfill<16, Cache::cg>(kv_raw_dst + row * kD + col16, sp, ok ? 16 : 0);
        }
        const int s_row        = tid >> 1;
        const int s_pair       = tid & 1;
        const std::uint8_t* pg = nullptr;
        std::size_t sr         = 0;
        if (fetch_row_src(s_row, pg, sr)) {
            const auto* sc_ptr = reinterpret_cast<const unsigned*>(pg + scale_off);
            rsc.int8_h2        = __ldg(sc_ptr + sr * 2U + static_cast<std::size_t>(s_pair));
        }
    }
    common::cp_commit();
    return rsc;
}

template <common::KvCodecKind Codec, bool IsValue>
__device__ __forceinline__ void qsa_expand_kv_from_raw_64(
    const std::uint8_t* kv_raw_src, std::uint16_t* kv_dec_dst, CompactScaleReg rsc, int tid) {
    constexpr int kN = 32;
    constexpr int kD = 256;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int col8   = lane * 8;
    if constexpr (!kCodecQuantized<Codec>()) {
        return;
    } else if constexpr (kPlaneIsFp8<Codec, IsValue>()) {
        const int half      = lane >> 4;
        const int my_sc     = static_cast<int>(rsc.fp8_sc);
        const bool fast_ok  = (my_sc >= 103) && (my_sc <= 142);
        const bool all_fast = (__syncthreads_and(fast_ok ? 1 : 0) != 0);
        if (all_fast) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int row     = warp * 16 + r;
                const int sc_i    = __shfl_sync(0xffffffffU, my_sc, r * 2 + half);
                const __half mult = __float2half_rn(__uint_as_float(static_cast<unsigned>(sc_i) << 23));
                const int4 dec    = common::fp8_dequant_f16x8_scaled(kv_raw_src + row * kD + col8, mult);
                common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int row     = warp * 16 + r;
                const int sc_i    = __shfl_sync(0xffffffffU, my_sc, r * 2 + half);
                const int primary = min(142, max(113, sc_i));
                const __half first =
                    __ushort_as_half(static_cast<unsigned short>((primary - 112) << 10));
                int4 dec = common::fp8_dequant_f16x8_scaled(kv_raw_src + row * kD + col8, first);
                if (sc_i != primary) {
                    const int residual = min(15, max(-24, sc_i - primary));
                    const __half sec =
                        __float2half_rn(__uint_as_float(static_cast<unsigned>(residual + 127) << 23));
                    const __half2 res_mul = __halves2half2(sec, sec);
                    auto* pairs           = reinterpret_cast<__half2*>(&dec);
#pragma unroll
                    for (int p = 0; p < 4; ++p) { pairs[p] = __hmul2(pairs[p], res_mul); }
                }
                common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
            }
        }
    } else if constexpr (kPlaneIsNvfp4<Codec, IsValue>()) {
        const auto* sc_base = kv_raw_src + kN * 128;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int row         = warp * 16 + r;
            const std::uint8_t sc = sc_base[row * 16 + (col8 >> 4)];
            const int4 dec =
                common::nvfp4_dequant_f16x8(kv_raw_src + row * 128 + (col8 >> 1), sc);
            common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
        }
    } else {
        const int g64   = lane >> 3;
        const int pair  = g64 >> 1;
        const int sub_h = g64 & 1;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int row       = warp * 16 + r;
            const unsigned h2_b = __shfl_sync(0xffffffffU, rsc.int8_h2, r * 2 + pair);
            const __half sc     = __ushort_as_half(
                static_cast<unsigned short>(sub_h ? (h2_b >> 16) : (h2_b & 0xffffU)));
            const int4 dec = common::int8_dequant_f16x8(
                reinterpret_cast<const std::int8_t*>(kv_raw_src + row * kD + col8), sc);
            common::store_vec(kv_dec_dst + row * kD + common::swizzle_xor_64(row, col8), dec);
        }
    }
}

template <common::KvCodecKind Codec, int G, bool IsRagged, bool OnlyFallback>
__global__ __launch_bounds__(64, 4) void qsa_sparse_gqa_compact_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    static_assert(G == 4 || G == 6 || G == 8 || G == 12);
    constexpr int kHeadPackets   = (G <= 8) ? 1 : 2;
    constexpr int kPacketHeads   = G / kHeadPackets; // 4, 6, 8, or 6
    constexpr int kSeqWarps      = (G <= 8) ? 2 : 1;
    constexpr int kTiles         = (G <= 8) ? 1 : 2; // 16-key MMA tiles per warp per step
    constexpr int kWarps         = 2;                // 64 threads ALWAYS
    constexpr int kThreads       = 64;
    constexpr int kN             = 32;               // 8 blocks x 4 tokens
    constexpr int kBlocksPerTile = 8;
    constexpr int kD             = 256;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int seq_w = (kSeqWarps == 1) ? 0 : warp;
    const int pkt   = (kHeadPackets == 1) ? 0 : warp;
    const int gid   = lane >> 2; // 0..7
    const int lid   = lane & 3;  // 0..3

    const int Q = a.is_ragged ? a.tokens : (a.tokens * a.batch);
    int q       = 0;
    int hkv     = 0;
    int split   = 0;
    if constexpr (OnlyFallback) {
        const int sp_stride = a.max_splits_q;
        const int qh_pair   = static_cast<int>(blockIdx.x) / sp_stride;
        split               = static_cast<int>(blockIdx.x) - qh_pair * sp_stride;
        q                   = qh_pair / a.geom.kv_heads;
        hkv                 = qh_pair - q * a.geom.kv_heads;
        const auto* tiles   = static_cast<const QsaUnionTile*>(a.ws_union_tiles);
        int tile_idx        = 0;
        if constexpr (IsRagged) {
            tile_idx = q >> 3;
        } else {
            const int b = q / a.tokens;
            const int t = q - b * a.tokens;
            tile_idx    = b * ((a.tokens + 7) >> 3) + (t >> 3);
        }
        if (tiles[tile_idx].kind != QsaUnionTile::kKindFallback) { return; }
    } else {
        const int qh_pair = static_cast<int>(blockIdx.x) / a.max_splits_q;
        split             = static_cast<int>(blockIdx.x) - qh_pair * a.max_splits_q;
        q                 = qh_pair / a.geom.kv_heads;
        hkv               = qh_pair - q * a.geom.kv_heads;
    }
    if (q >= Q || hkv >= a.geom.kv_heads) { return; }

    int seg = 0;
    if constexpr (IsRagged) {
        seg = locate_ragged_seq_gqa(a.cu_seqlens, a.num_seqs, q);
    } else {
        seg         = q / a.tokens;
        const int t = q - seg * a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) {
            if (a.max_splits_q > 1 && split == 0 && tid == 0) {
                for (int h = 0; h < G; ++h) {
                    const std::int64_t slot0 =
                        (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads +
                        hkv * G + h;
                    a.ws_ml[slot0 * 2 + 1] = -1.0F;
                }
            }
            return;
        }
    }

    const int pos      = a.positions[q];
    const int first_qh = hkv * G;
    if (pos < 0) {
        if (split == 0) {
            auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                       (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;
            for (int i = tid; i < G * (kD / 8); i += kThreads) {
                common::store_vec(ob + i * 8, make_uint4(0, 0, 0, 0));
            }
            if (a.max_splits_q > 1 && tid < G) {
                const std::int64_t slot0 =
                    (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads +
                    first_qh + tid;
                a.ws_ml[slot0 * 2 + 1] = -1.0F;
            }
        }
        return;
    }

    const int C        = (pos + 1) / 4;
    const int tail_len = (pos + 1) & 3;
    const int bcnt     = min(a.top_k, min(C, a.block_counts[q]));
    const int total_b  = bcnt + (tail_len > 0 ? 1 : 0);
    const int n_splits = a.max_splits_q;
    const int eff_splits =
        (OnlyFallback || n_splits <= 1)
            ? n_splits
            : ((total_b <= 16) ? 1 : min(n_splits, (total_b + 15) / 16));
    if (split >= eff_splits) {
        if (n_splits > 1 && tid == 0) { pdl::trigger_dependents(); }
        return;
    }

    const int blk_begin = (eff_splits > 1) ? ((split * total_b) / eff_splits) : 0;
    const int blk_end   = (eff_splits > 1) ? (((split + 1) * total_b) / eff_splits) : total_b;

    if (blk_begin >= blk_end) {
        if (n_splits > 1) {
            if (tid < G) {
                const std::int64_t slot =
                    (static_cast<std::int64_t>(q) * n_splits + split) * a.geom.query_heads +
                    first_qh + tid;
                a.ws_ml[slot * 2 + 0] = -CUDART_INF_F;
                a.ws_ml[slot * 2 + 1] = 0.0F;
            }
            if (tid == 0) { pdl::trigger_dependents(); }
        } else {
            auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                       (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;
            for (int i = tid; i < G * (kD / 8); i += kThreads) {
                common::store_vec(ob + i * 8, make_uint4(0, 0, 0, 0));
            }
        }
        return;
    }

    extern __shared__ __align__(128) unsigned char smem[];
    auto* kv_dec = reinterpret_cast<std::uint16_t*>(smem);
    auto* kv_raw = smem + kN * kD * sizeof(std::uint16_t);

    // Stage Q into temporary kv_dec (<= 8 KiB) and load transposed Matrix-B qf[16][2]
    for (int r = warp; r < kHeadPackets * 8; r += kWarps) {
        const int p      = r >> 3;
        const int h_in_p = r & 7;
        auto* dst        = kv_dec + r * kD + common::swizzle_xor_64(r, lane * 8);
        if (h_in_p < kPacketHeads) {
            const int h = p * kPacketHeads + h_in_p;
            const auto* q_in =
                static_cast<const __nv_bfloat16*>(a.query) +
                (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh + h) * kD;
            prepare_q_head_to_smem_warp<Codec>(q_in, dst, lane);
        } else {
            common::store_vec(dst, make_uint4(0, 0, 0, 0));
        }
    }
    __syncthreads();

    unsigned qf[16][2];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int r = pkt * 8 + (lane & 7);
        const int d = ks * 16 + ((lane >> 3) & 1) * 8;
        common::ldmatrix_x2(qf[ks][0], qf[ks][1],
                            common::smem_addr(kv_dec + r * kD + common::swizzle_xor_64(r, d)));
    }
    __syncthreads();

    const int table_row         = a.table_rows[seg];
    const std::int32_t* my_bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;

    // 100% register-resident tile metadata (lanes 0..7 in each warp, ZERO SMEM, ZERO barrier!)
    auto resolve_meta_reg = [&](int b_base) -> CompactMetaReg {
        CompactMetaReg m{};
        if (lane < kBlocksPerTile) {
            const int nb = min(kBlocksPerTile, blk_end - b_base);
            if (lane < nb) {
                const int idx                = b_base + lane;
                const bool is_tail           = (idx == bcnt);
                const int g_blk              = is_tail ? C : __ldg(my_bids + idx);
                const std::uint32_t p0_tok   = static_cast<std::uint32_t>(g_blk) * 4U;
                const std::uint32_t page_idx = p0_tok >> a.main_desc.page_shift;
                const std::uint64_t pg_off =
                    resolve_logical_page_offset_any(a.main_desc, table_row, page_idx);
                m.ptr  = (pg_off != context::kInvalidByteOffset)
                             ? (a.main_desc.arena_base + pg_off)
                             : nullptr;
                m.tok0 = static_cast<std::uint16_t>(p0_tok & a.main_desc.page_mask);
                m.len  = static_cast<std::uint8_t>(is_tail ? tail_len : 4);
            }
        }
        return m;
    };

    float acc[16][4]{};
    float m_head[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_head[2] = {0.0F, 0.0F};

    CompactMetaReg cur_meta{};
    CompactScaleReg k_sc{};
    if (blk_begin < blk_end) {
        cur_meta = resolve_meta_reg(blk_begin);
        k_sc = qsa_stage_kv_async_64<Codec, false>(a, hkv, cur_meta, kv_dec, kv_raw, tid);
    }

    const int src_lane      = lid * 8 + (gid >> 1);
    const unsigned sel_perm = (gid & 1) ? 0x7632U : 0x5410U;

    for (int b0 = blk_begin; b0 < blk_end; b0 += kBlocksPerTile) {
        common::cp_wait<0>();
        __syncthreads();
        if constexpr (kCodecQuantized<Codec>()) {
            qsa_expand_kv_from_raw_64<Codec, false>(kv_raw, kv_dec, k_sc, tid);
            __syncthreads();
        }
        CompactScaleReg v_sc{};
        if constexpr (kCodecQuantized<Codec>()) {
            v_sc = qsa_stage_kv_async_64<Codec, true>(a, hkv, cur_meta, kv_dec, kv_raw, tid);
        }
        CompactMetaReg nxt_meta{};
        if (b0 + kBlocksPerTile < blk_end) { nxt_meta = resolve_meta_reg(b0 + kBlocksPerTile); }

        // Compute K * Q^T across kTiles (2 tiles = 32 keys for G==12, 1 tile = 16 keys for G<=8)
        float sc[kTiles][4]{};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
#pragma unroll
            for (int kt = 0; kt < kTiles; ++kt) {
                const int r = (seq_w * kTiles + kt) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = ks * 16 + (lane >> 4) * 8;
                unsigned kf[4];
                common::ldmatrix_x4(
                    kf[0], kf[1], kf[2], kf[3],
                    common::smem_addr(kv_dec + r * kD + common::swizzle_xor_64(r, d)));
                qsa_mma_qk<Codec>(sc[kt][0], sc[kt][1], sc[kt][2], sc[kt][3], kf[0], kf[1], kf[2],
                                  kf[3], qf[ks][0], qf[ks][1]);
            }
        }

        const auto cur_ptr_u = reinterpret_cast<std::uintptr_t>(cur_meta.ptr);
        const int cur_len_i  = static_cast<int>(cur_meta.len);
        float tmax[2]        = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int kt = 0; kt < kTiles; ++kt) {
            const int k0   = (seq_w * kTiles + kt) * 16 + gid;
            const int k1   = k0 + 8;
            const auto p0u = __shfl_sync(0xffffffffU, cur_ptr_u, k0 >> 2);
            const int l0i  = __shfl_sync(0xffffffffU, cur_len_i, k0 >> 2);
            const auto p1u = __shfl_sync(0xffffffffU, cur_ptr_u, k1 >> 2);
            const int l1i  = __shfl_sync(0xffffffffU, cur_len_i, k1 >> 2);
            const bool v0  = (p0u != 0U) && ((k0 & 3) < l0i);
            const bool v1  = (p1u != 0U) && ((k1 & 3) < l1i);
            if (!v0) {
                sc[kt][0] = -CUDART_INF_F;
                sc[kt][1] = -CUDART_INF_F;
            }
            if (!v1) {
                sc[kt][2] = -CUDART_INF_F;
                sc[kt][3] = -CUDART_INF_F;
            }
            tmax[0] = fmaxf(tmax[0], fmaxf(sc[kt][0], sc[kt][2]));
            tmax[1] = fmaxf(tmax[1], fmaxf(sc[kt][1], sc[kt][3]));
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffU, tmax[j], 4));
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffU, tmax[j], 8));
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffU, tmax[j], 16));
        }

        float alpha[2] = {1.0F, 1.0F};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (tmax[j] > m_head[j]) {
                alpha[j]  = (m_head[j] == -CUDART_INF_F)
                                ? 0.0F
                                : exp2f((m_head[j] - tmax[j]) * kQsaScaleLog2E);
                m_head[j] = tmax[j];
                l_head[j] *= alpha[j];
            }
        }

        float psum[2] = {0.0F, 0.0F};
        unsigned pf[kTiles][2];
#pragma unroll
        for (int kt = 0; kt < kTiles; ++kt) {
            const float p0 =
                (sc[kt][0] > -1e30F) ? exp2f((sc[kt][0] - m_head[0]) * kQsaScaleLog2E) : 0.0F;
            const float p1 =
                (sc[kt][1] > -1e30F) ? exp2f((sc[kt][1] - m_head[1]) * kQsaScaleLog2E) : 0.0F;
            const float p2 =
                (sc[kt][2] > -1e30F) ? exp2f((sc[kt][2] - m_head[0]) * kQsaScaleLog2E) : 0.0F;
            const float p3 =
                (sc[kt][3] > -1e30F) ? exp2f((sc[kt][3] - m_head[1]) * kQsaScaleLog2E) : 0.0F;
            psum[0] += p0 + p2;
            psum[1] += p1 + p3;
            const unsigned pk0 = qsa_pack_p<Codec>(p0, p1);
            const unsigned pk1 = qsa_pack_p<Codec>(p2, p3);
            pf[kt][0]          = __byte_perm(__shfl_sync(0xffffffffU, pk0, src_lane),
                                             __shfl_sync(0xffffffffU, pk0, src_lane + 4), sel_perm);
            pf[kt][1]          = __byte_perm(__shfl_sync(0xffffffffU, pk1, src_lane),
                                             __shfl_sync(0xffffffffU, pk1, src_lane + 4), sel_perm);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            psum[j] += __shfl_xor_sync(0xffffffffU, psum[j], 4);
            psum[j] += __shfl_xor_sync(0xffffffffU, psum[j], 8);
            psum[j] += __shfl_xor_sync(0xffffffffU, psum[j], 16);
            l_head[j] += psum[j];
        }

        if constexpr (kCodecQuantized<Codec>()) {
            common::cp_wait<0>();
            __syncthreads();
            qsa_expand_kv_from_raw_64<Codec, true>(kv_raw, kv_dec, v_sc, tid);
            __syncthreads();
            if (b0 + kBlocksPerTile < blk_end) {
                k_sc = qsa_stage_kv_async_64<Codec, false>(a, hkv, nxt_meta, kv_dec, kv_raw, tid);
            }
        } else {
            __syncthreads();
            (void)qsa_stage_kv_async_64<Codec, true>(a, hkv, cur_meta, kv_dec, kv_raw, tid);
            common::cp_wait<0>();
            __syncthreads();
        }

#pragma unroll
        for (int n = 0; n < 16; ++n) {
            acc[n][0] *= alpha[0];
            acc[n][1] *= alpha[1];
            acc[n][2] *= alpha[0];
            acc[n][3] *= alpha[1];
#pragma unroll
            for (int kt = 0; kt < kTiles; ++kt) {
                const int r = (seq_w * kTiles + kt) * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                unsigned vf[4];
                common::ldmatrix_x4_t(
                    vf[0], vf[1], vf[2], vf[3],
                    common::smem_addr(kv_dec + r * kD + common::swizzle_xor_64(r, d)));
                qsa_mma_pv<Codec>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[0], vf[1], vf[2],
                                  vf[3], pf[kt][0], pf[kt][1]);
            }
        }

        if constexpr (!kCodecQuantized<Codec>()) {
            __syncthreads();
            if (b0 + kBlocksPerTile < blk_end) {
                (void)qsa_stage_kv_async_64<Codec, false>(a, hkv, nxt_meta, kv_dec, kv_raw, tid);
            }
        }
        cur_meta = nxt_meta;
    }

    // Epilogue in dead kv_dec (16 KiB):
    //   - G == 12 (kSeqWarps == 1): 12 heads * 256 * 4B = 12 KiB, 1 single pass, ZERO cross-warp merge!
    //   - G <= 8  (kSeqWarps == 2): 2 * G * 256 * 4B <= 16 KiB, 1 single pass + 2-warp merge!
    auto* red_acc = reinterpret_cast<float*>(smem);
    __syncthreads();

    if constexpr (kSeqWarps == 1) {
        // G == 12: each warp already owns final (acc, m_head, l_head) for its 6 heads!
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h_in_p = lid * 2 + j;
            if (h_in_p < kPacketHeads) {
                const int h = pkt * kPacketHeads + h_in_p;
                if (n_splits > 1) {
                    if (gid == 0) {
                        const std::int64_t slot =
                            (static_cast<std::int64_t>(q) * n_splits + split) * a.geom.query_heads +
                            first_qh + h;
                        a.ws_ml[slot * 2 + 0] = m_head[j];
                        a.ws_ml[slot * 2 + 1] = l_head[j];
                    }
                    float* dst = red_acc + h * kD;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        dst[n * 16 + gid]     = acc[n][j];
                        dst[n * 16 + gid + 8] = acc[n][j + 2];
                    }
                } else {
                    const float inv_l = (l_head[j] > 0.0F) ? (1.0F / l_head[j]) : 0.0F;
                    float* dst        = red_acc + h * kD;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        dst[n * 16 + gid]     = acc[n][j] * inv_l;
                        dst[n * 16 + gid + 8] = acc[n][j + 2] * inv_l;
                    }
                }
            }
        }
        __syncthreads();

        const int d0 = lane * 8;
        for (int h = warp; h < G; h += kWarps) {
            const int qh_id = first_qh + h;
            const float* sp = red_acc + h * kD + d0;
            const float4 a0 = common::load_vec<float4>(sp);
            const float4 a1 = common::load_vec<float4>(sp + 4);
            if (n_splits > 1) {
                const std::int64_t slot =
                    (static_cast<std::int64_t>(q) * n_splits + split) * a.geom.query_heads + qh_id;
                float* dst = a.ws_acc + slot * kD + d0;
                common::store_vec(dst, a0);
                common::store_vec(dst + 4, a1);
            } else {
                float vals[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                if constexpr (kCodecHadV<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }
                const auto* gate =
                    static_cast<const __nv_bfloat16*>(a.output_gate) +
                    (static_cast<std::int64_t>(q) * a.geom.query_heads + qh_id) * kD + d0;
                const uint4 graw = common::load_vec<uint4>(gate);
                const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                vals[0] *= common::sigmoid(g0.x);
                vals[1] *= common::sigmoid(g0.y);
                vals[2] *= common::sigmoid(g1.x);
                vals[3] *= common::sigmoid(g1.y);
                vals[4] *= common::sigmoid(g2.x);
                vals[5] *= common::sigmoid(g2.y);
                vals[6] *= common::sigmoid(g3.x);
                vals[7] *= common::sigmoid(g3.y);
                auto* out = static_cast<__nv_bfloat16*>(a.out) +
                            (static_cast<std::int64_t>(q) * a.geom.query_heads + qh_id) * kD + d0;
                common::store_vec(out, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                  common::pack_bf16x2(vals[2], vals[3]),
                                                  common::pack_bf16x2(vals[4], vals[5]),
                                                  common::pack_bf16x2(vals[6], vals[7])));
            }
        }
    } else {
        // G <= 8: 2 SeqWarps -> 2 * G * 1 KiB <= 16 KiB red_acc + 128 B red_ml at smem + 16384!
        auto* red_ml = reinterpret_cast<float*>(smem + kN * kD * sizeof(std::uint16_t));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = lid * 2 + j;
            if (h < G) {
                if (gid == 0) {
                    red_ml[(seq_w * G + h) * 2 + 0] = m_head[j];
                    red_ml[(seq_w * G + h) * 2 + 1] = l_head[j];
                }
                float* dst = red_acc + (seq_w * G + h) * kD;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    dst[n * 16 + gid]     = acc[n][j];
                    dst[n * 16 + gid + 8] = acc[n][j + 2];
                }
            }
        }
        __syncthreads();

        const int d0 = lane * 8;
        for (int h = warp; h < G; h += kWarps) {
            const int qh_id  = first_qh + h;
            const float m0   = red_ml[(0 * G + h) * 2 + 0];
            const float l0   = red_ml[(0 * G + h) * 2 + 1];
            const float m1   = red_ml[(1 * G + h) * 2 + 0];
            const float l1   = red_ml[(1 * G + h) * 2 + 1];
            float m_all      = -CUDART_INF_F;
            if (l0 > 0.0F) { m_all = fmaxf(m_all, m0); }
            if (l1 > 0.0F) { m_all = fmaxf(m_all, m1); }
            float vals[8]{};
            float l_all = 0.0F;
            if (l0 > 0.0F && m_all > -1e30F) {
                const float w   = exp2f((m0 - m_all) * kQsaScaleLog2E);
                l_all += w * l0;
                const float* sp = red_acc + (0 * G + h) * kD + d0;
                const float4 a0 = common::load_vec<float4>(sp);
                const float4 a1 = common::load_vec<float4>(sp + 4);
                vals[0]         = fmaf(w, a0.x, vals[0]);
                vals[1]         = fmaf(w, a0.y, vals[1]);
                vals[2]         = fmaf(w, a0.z, vals[2]);
                vals[3]         = fmaf(w, a0.w, vals[3]);
                vals[4]         = fmaf(w, a1.x, vals[4]);
                vals[5]         = fmaf(w, a1.y, vals[5]);
                vals[6]         = fmaf(w, a1.z, vals[6]);
                vals[7]         = fmaf(w, a1.w, vals[7]);
            }
            if (l1 > 0.0F && m_all > -1e30F) {
                const float w   = exp2f((m1 - m_all) * kQsaScaleLog2E);
                l_all += w * l1;
                const float* sp = red_acc + (1 * G + h) * kD + d0;
                const float4 a0 = common::load_vec<float4>(sp);
                const float4 a1 = common::load_vec<float4>(sp + 4);
                vals[0]         = fmaf(w, a0.x, vals[0]);
                vals[1]         = fmaf(w, a0.y, vals[1]);
                vals[2]         = fmaf(w, a0.z, vals[2]);
                vals[3]         = fmaf(w, a0.w, vals[3]);
                vals[4]         = fmaf(w, a1.x, vals[4]);
                vals[5]         = fmaf(w, a1.y, vals[5]);
                vals[6]         = fmaf(w, a1.z, vals[6]);
                vals[7]         = fmaf(w, a1.w, vals[7]);
            }
            if (n_splits > 1) {
                const std::int64_t slot =
                    (static_cast<std::int64_t>(q) * n_splits + split) * a.geom.query_heads + qh_id;
                float* dst = a.ws_acc + slot * kD + d0;
                common::store_vec(dst, make_float4(vals[0], vals[1], vals[2], vals[3]));
                common::store_vec(dst + 4, make_float4(vals[4], vals[5], vals[6], vals[7]));
                if (lane == 0) {
                    a.ws_ml[slot * 2 + 0] = m_all;
                    a.ws_ml[slot * 2 + 1] = l_all;
                }
            } else {
                const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
                if constexpr (kCodecHadV<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }
                const auto* gate =
                    static_cast<const __nv_bfloat16*>(a.output_gate) +
                    (static_cast<std::int64_t>(q) * a.geom.query_heads + qh_id) * kD + d0;
                const uint4 graw = common::load_vec<uint4>(gate);
                const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                vals[0] *= common::sigmoid(g0.x);
                vals[1] *= common::sigmoid(g0.y);
                vals[2] *= common::sigmoid(g1.x);
                vals[3] *= common::sigmoid(g1.y);
                vals[4] *= common::sigmoid(g2.x);
                vals[5] *= common::sigmoid(g2.y);
                vals[6] *= common::sigmoid(g3.x);
                vals[7] *= common::sigmoid(g3.y);
                auto* out = static_cast<__nv_bfloat16*>(a.out) +
                            (static_cast<std::int64_t>(q) * a.geom.query_heads + qh_id) * kD + d0;
                common::store_vec(out, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                  common::pack_bf16x2(vals[2], vals[3]),
                                                  common::pack_bf16x2(vals[4], vals[5]),
                                                  common::pack_bf16x2(vals[6], vals[7])));
            }
        }
    }

    if (n_splits > 1 && tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// REGIME 1A-WIDE: Split-D (DimWarps=2) Kernel for G == 8 (Hq/Hkv == 8)
//   Splits D=256 across 2 warps (qf[8][2], acc[8][4]) to halve register pressure
//   (~112 regs -> 2-4 CTAs/SM = 16 warps/SM) and reuses dead kv_dec for partial
//   QK score exchange (<= 48.5 KiB SMEM even at N=64 FP8 -> 2 CTAs/SM!).
//   - Warps=4, N=32: Decode/short-Q (T=1..8) and small-SM random fallback
//   - Warps=8, N=64: Large-SM random prefill fallback (OnlyFallback=true)
// ============================================================================
template <common::KvCodecKind Codec, int N>
__host__ __device__ constexpr int qsa_split_d_smem_bytes() {
    constexpr int kDecBytes = N * 256 * static_cast<int>(sizeof(std::uint16_t));
    constexpr int kMlBytes  = (N / 16) * 8 * 2 * static_cast<int>(sizeof(float)); // SeqWarps * G * 2
    constexpr int kTail     = qsa_kv_raw_bytes<Codec>(N) + qsa_kv_scale_smem_bytes<Codec>(N);
    return kDecBytes + (kTail > kMlBytes ? kTail : kMlBytes);
}

template <common::KvCodecKind Codec, int Warps, int N, bool IsRagged, bool OnlyFallback>
__global__ __launch_bounds__(Warps * 32, (Warps == 8) ? 2 : 3) void qsa_sparse_gqa_split_d_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    static_assert(Warps == 4 || Warps == 8);
    static_assert((Warps == 4 && N == 32) || (Warps == 8 && N == 64));
    constexpr int G              = 8;
    constexpr int kDimWarps      = 2;
    constexpr int kSeqWarps      = Warps / kDimWarps; // 2 or 4
    constexpr int kThreads       = Warps * 32;
    constexpr int kBlocksPerTile = N / 4; // 8 or 16
    constexpr int kD             = 256;
    constexpr int kHalfD         = 128;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int seq_w  = warp >> 1; // 0..kSeqWarps-1
    const int slice  = warp & 1;  // 0: d=0..127, 1: d=128..255
    const int d_base = slice * kHalfD;
    const int gid    = lane >> 2;
    const int lid    = lane & 3;

    const int Q = a.is_ragged ? a.tokens : (a.tokens * a.batch);
    int q       = 0;
    int hkv     = 0;
    int split   = 0;
    if constexpr (OnlyFallback) {
        const int sp_stride = a.max_splits_q;
        const int qh_pair   = static_cast<int>(blockIdx.x) / sp_stride;
        split               = static_cast<int>(blockIdx.x) - qh_pair * sp_stride;
        q                   = qh_pair / a.geom.kv_heads;
        hkv                 = qh_pair - q * a.geom.kv_heads;
        const auto* tiles   = static_cast<const QsaUnionTile*>(a.ws_union_tiles);
        int tile_idx        = 0;
        if constexpr (IsRagged) {
            tile_idx = q >> 3;
        } else {
            const int b = q / a.tokens;
            const int t = q - b * a.tokens;
            tile_idx    = b * ((a.tokens + 7) >> 3) + (t >> 3);
        }
        if (tiles[tile_idx].kind != QsaUnionTile::kKindFallback) { return; }
    } else {
        const int qh_pair = static_cast<int>(blockIdx.x) / a.max_splits_q;
        split             = static_cast<int>(blockIdx.x) - qh_pair * a.max_splits_q;
        q                 = qh_pair / a.geom.kv_heads;
        hkv               = qh_pair - q * a.geom.kv_heads;
    }
    if (q >= Q || hkv >= a.geom.kv_heads) { return; }

    int seg = 0;
    if constexpr (IsRagged) {
        seg = locate_ragged_seq_gqa(a.cu_seqlens, a.num_seqs, q);
    } else {
        seg         = q / a.tokens;
        const int t = q - seg * a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) {
            if (a.max_splits_q > 1 && split == 0 && tid == 0) {
                for (int h = 0; h < G; ++h) {
                    const std::int64_t slot0 =
                        (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads +
                        hkv * G + h;
                    a.ws_ml[slot0 * 2 + 1] = -1.0F;
                }
            }
            if (a.max_splits_q > 1 && tid == 0) { pdl::trigger_dependents(); }
            return;
        }
    }

    const int pos      = a.positions[q];
    const int first_qh = hkv * G;
    if (pos < 0) {
        if (split == 0) {
            auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                       (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;
            for (int i = tid; i < G * (kD / 8); i += kThreads) {
                common::store_vec(ob + i * 8, make_uint4(0, 0, 0, 0));
            }
            if (a.max_splits_q > 1 && tid < G) {
                const std::int64_t slot0 =
                    (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads +
                    first_qh + tid;
                a.ws_ml[slot0 * 2 + 1] = -1.0F;
            }
        }
        if (a.max_splits_q > 1 && tid == 0) { pdl::trigger_dependents(); }
        return;
    }

    const int C        = (pos + 1) / 4;
    const int tail_len = (pos + 1) & 3;
    const int bcnt     = min(a.top_k, min(C, a.block_counts[q]));
    const int total_b  = bcnt + (tail_len > 0 ? 1 : 0);
    const int n_splits = a.max_splits_q;
    const int min_blk  = (n_splits > 32) ? 8 : 16;
    const int eff_splits =
        (OnlyFallback || n_splits <= 1)
            ? n_splits
            : ((total_b <= min_blk) ? 1 : min(n_splits, (total_b + min_blk - 1) / min_blk));
    if (split >= eff_splits) {
        if (n_splits > 1 && tid == 0) { pdl::trigger_dependents(); }
        return;
    }

    const int blk_begin = (eff_splits > 1) ? ((split * total_b) / eff_splits) : 0;
    const int blk_end   = (eff_splits > 1) ? (((split + 1) * total_b) / eff_splits) : total_b;
    if (blk_begin >= blk_end) {
        if (n_splits > 1) {
            if (tid < G) {
                const std::int64_t slot =
                    (static_cast<std::int64_t>(q) * n_splits + split) * a.geom.query_heads +
                    first_qh + tid;
                a.ws_ml[slot * 2 + 0] = -CUDART_INF_F;
                a.ws_ml[slot * 2 + 1] = 0.0F;
            }
            if (tid == 0) { pdl::trigger_dependents(); }
        } else {
            auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                       (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;
            for (int i = tid; i < G * (kD / 8); i += kThreads) {
                common::store_vec(ob + i * 8, make_uint4(0, 0, 0, 0));
            }
        }
        return;
    }

    extern __shared__ __align__(128) unsigned char smem[];
    auto* kv_dec = reinterpret_cast<std::uint16_t*>(smem);
    auto* kv_raw = smem + N * kD * sizeof(std::uint16_t);
    auto* sm_sc  = kv_raw + qsa_kv_raw_bytes<Codec>(N);

    __shared__ const std::uint8_t* sm_ptrs[2][kBlocksPerTile];
    __shared__ std::uint16_t sm_tok0[2][kBlocksPerTile];
    __shared__ std::uint8_t sm_lens[2][kBlocksPerTile];

    // Stage 8 query heads into kv_dec[0..7] and load half-D transposed Matrix-B qf[8][2]
    for (int h = warp; h < G; h += Warps) {
        const auto* q_in =
            static_cast<const __nv_bfloat16*>(a.query) +
            (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh + h) * kD;
        auto* dst = kv_dec + h * kD + common::swizzle_xor_64(h, lane * 8);
        prepare_q_head_to_smem_warp<Codec>(q_in, dst, lane);
    }
    __syncthreads();

    unsigned qf[8][2];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int r = lane & 7;
        const int d = d_base + ks * 16 + ((lane >> 3) & 1) * 8;
        common::ldmatrix_x2(qf[ks][0], qf[ks][1],
                            common::smem_addr(kv_dec + r * kD + common::swizzle_xor_64(r, d)));
    }
    __syncthreads();

    const int table_row         = a.table_rows[seg];
    const std::int32_t* my_bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;

    auto resolve_meta = [&](int slot, int b_base) {
        if (tid < kBlocksPerTile) {
            const int nb = min(kBlocksPerTile, blk_end - b_base);
            if (tid < nb) {
                const int idx                = b_base + tid;
                const bool is_tail           = (idx == bcnt);
                const int g_blk              = is_tail ? C : __ldg(my_bids + idx);
                const std::uint32_t p0_tok   = static_cast<std::uint32_t>(g_blk) * 4U;
                const std::uint32_t page_idx = p0_tok >> a.main_desc.page_shift;
                const std::uint64_t pg_off =
                    resolve_logical_page_offset_any(a.main_desc, table_row, page_idx);
                sm_ptrs[slot][tid] = (pg_off != context::kInvalidByteOffset)
                                         ? (a.main_desc.arena_base + pg_off)
                                         : nullptr;
                sm_tok0[slot][tid] = static_cast<std::uint16_t>(p0_tok & a.main_desc.page_mask);
                sm_lens[slot][tid] = static_cast<std::uint8_t>(is_tail ? tail_len : 4);
            } else {
                sm_ptrs[slot][tid] = nullptr;
                sm_tok0[slot][tid] = 0U;
                sm_lens[slot][tid] = 0U;
            }
        }
    };

    float acc[8][4]{};
    float m_head[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_head[2] = {0.0F, 0.0F};

    int cur_slot = 0;
    resolve_meta(cur_slot, blk_begin);
    __syncthreads();
    qsa_stage_kv_async<Codec, N, false, kThreads>(
        a, hkv, sm_ptrs[cur_slot], sm_tok0[cur_slot], sm_lens[cur_slot], false, kv_dec, kv_raw,
        sm_sc, tid);

    const int src_lane      = lid * 8 + (gid >> 1);
    const unsigned sel_perm = (gid & 1) ? 0x7632U : 0x5410U;

    for (int b0 = blk_begin; b0 < blk_end; b0 += kBlocksPerTile) {
        const int nxt_slot = cur_slot ^ 1;
        const bool has_nxt = (b0 + kBlocksPerTile < blk_end);

        common::cp_wait<0>();
        __syncthreads();
        if constexpr (kCodecQuantized<Codec>()) {
            qsa_expand_kv_from_raw<Codec, N, false, kThreads>(kv_raw, kv_dec, sm_sc, tid);
            __syncthreads();
            qsa_stage_kv_async<Codec, N, true, kThreads>(
                a, hkv, sm_ptrs[cur_slot], sm_tok0[cur_slot], sm_lens[cur_slot], false, kv_dec,
                kv_raw, sm_sc, tid);
        }
        if (has_nxt) { resolve_meta(nxt_slot, b0 + kBlocksPerTile); }

        // Half-D QK MMA: each DimWarp computes 128 dims (ks=0..7)
        float sc[4]{};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int r = seq_w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d = d_base + ks * 16 + (lane >> 4) * 8;
            unsigned kf[4];
            common::ldmatrix_x4(kf[0], kf[1], kf[2], kf[3],
                                common::smem_addr(kv_dec + r * kD + common::swizzle_xor_64(r, d)));
            qsa_mma_qk<Codec>(sc[0], sc[1], sc[2], sc[3], kf[0], kf[1], kf[2], kf[3], qf[ks][0],
                              qf[ks][1]);
        }

        // Reuse dead kv_dec (first 4 KiB) to sum partial QK scores across the 2 DimWarps!
        __syncthreads();
        auto* sm_scores = reinterpret_cast<float4*>(kv_dec);
        sm_scores[warp * 32 + lane] = make_float4(sc[0], sc[1], sc[2], sc[3]);
        __syncthreads();
        const float4 partner = sm_scores[(warp ^ 1) * 32 + lane];
        sc[0] += partner.x;
        sc[1] += partner.y;
        sc[2] += partner.z;
        sc[3] += partner.w;

        // Validity mask & online softmax (identical across both DimWarps of each seq_w!)
        const int k0  = seq_w * 16 + gid;
        const int k1  = k0 + 8;
        const bool v0 = (sm_ptrs[cur_slot][k0 >> 2] != nullptr) &&
                        ((k0 & 3) < static_cast<int>(sm_lens[cur_slot][k0 >> 2]));
        const bool v1 = (sm_ptrs[cur_slot][k1 >> 2] != nullptr) &&
                        ((k1 & 3) < static_cast<int>(sm_lens[cur_slot][k1 >> 2]));
        if (!v0) {
            sc[0] = -CUDART_INF_F;
            sc[1] = -CUDART_INF_F;
        }
        if (!v1) {
            sc[2] = -CUDART_INF_F;
            sc[3] = -CUDART_INF_F;
        }
        float tmax[2] = {fmaxf(sc[0], sc[2]), fmaxf(sc[1], sc[3])};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffU, tmax[j], 4));
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffU, tmax[j], 8));
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffU, tmax[j], 16));
        }

        float alpha[2] = {1.0F, 1.0F};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (tmax[j] > m_head[j]) {
                alpha[j]  = (m_head[j] == -CUDART_INF_F)
                                ? 0.0F
                                : exp2f((m_head[j] - tmax[j]) * kQsaScaleLog2E);
                m_head[j] = tmax[j];
                l_head[j] *= alpha[j];
            }
        }

        const float p0     = (sc[0] > -1e30F) ? exp2f((sc[0] - m_head[0]) * kQsaScaleLog2E) : 0.0F;
        const float p1     = (sc[1] > -1e30F) ? exp2f((sc[1] - m_head[1]) * kQsaScaleLog2E) : 0.0F;
        const float p2     = (sc[2] > -1e30F) ? exp2f((sc[2] - m_head[0]) * kQsaScaleLog2E) : 0.0F;
        const float p3     = (sc[3] > -1e30F) ? exp2f((sc[3] - m_head[1]) * kQsaScaleLog2E) : 0.0F;
        float psum[2]      = {p0 + p2, p1 + p3};
        const unsigned pk0 = qsa_pack_p<Codec>(p0, p1);
        const unsigned pk1 = qsa_pack_p<Codec>(p2, p3);
        const unsigned pf0 = __byte_perm(__shfl_sync(0xffffffffU, pk0, src_lane),
                                         __shfl_sync(0xffffffffU, pk0, src_lane + 4), sel_perm);
        const unsigned pf1 = __byte_perm(__shfl_sync(0xffffffffU, pk1, src_lane),
                                         __shfl_sync(0xffffffffU, pk1, src_lane + 4), sel_perm);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            psum[j] += __shfl_xor_sync(0xffffffffU, psum[j], 4);
            psum[j] += __shfl_xor_sync(0xffffffffU, psum[j], 8);
            psum[j] += __shfl_xor_sync(0xffffffffU, psum[j], 16);
            l_head[j] += psum[j];
        }

        if constexpr (kCodecQuantized<Codec>()) {
            common::cp_wait<0>();
            __syncthreads();
            qsa_expand_kv_from_raw<Codec, N, true, kThreads>(kv_raw, kv_dec, sm_sc, tid);
            __syncthreads();
            if (has_nxt) {
                qsa_stage_kv_async<Codec, N, false, kThreads>(
                    a, hkv, sm_ptrs[nxt_slot], sm_tok0[nxt_slot], sm_lens[nxt_slot], false, kv_dec,
                    kv_raw, sm_sc, tid);
            }
        } else {
            __syncthreads();
            qsa_stage_kv_async<Codec, N, true, kThreads>(
                a, hkv, sm_ptrs[cur_slot], sm_tok0[cur_slot], sm_lens[cur_slot], false, kv_dec,
                kv_raw, sm_sc, tid);
            common::cp_wait<0>();
            __syncthreads();
        }

        // Half-D PV MMA: each DimWarp owns 8 output tiles (128 dims)
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] *= alpha[0];
            acc[n][1] *= alpha[1];
            acc[n][2] *= alpha[0];
            acc[n][3] *= alpha[1];
            const int r = seq_w * 16 + (lane & 7) + (lane >> 4) * 8;
            const int d = d_base + n * 16 + ((lane >> 3) & 1) * 8;
            unsigned vf[4];
            common::ldmatrix_x4_t(
                vf[0], vf[1], vf[2], vf[3],
                common::smem_addr(kv_dec + r * kD + common::swizzle_xor_64(r, d)));
            qsa_mma_pv<Codec>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[0], vf[1], vf[2],
                              vf[3], pf0, pf1);
        }

        if constexpr (!kCodecQuantized<Codec>()) {
            __syncthreads();
            if (has_nxt) {
                qsa_stage_kv_async<Codec, N, false, kThreads>(
                    a, hkv, sm_ptrs[nxt_slot], sm_tok0[nxt_slot], sm_lens[nxt_slot], false, kv_dec,
                    kv_raw, sm_sc, tid);
            }
        }
        cur_slot = nxt_slot;
    }

    // Epilogue in dead kv_dec (kSeqWarps * 8 * 256 * 4 == N * 256 * 2 bytes exact!)
    auto* red_acc = reinterpret_cast<float*>(smem);
    auto* red_ml  = reinterpret_cast<float*>(smem + N * kD * sizeof(std::uint16_t));
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h = lid * 2 + j;
        if (slice == 0 && gid == 0) {
            red_ml[(seq_w * G + h) * 2 + 0] = m_head[j];
            red_ml[(seq_w * G + h) * 2 + 1] = l_head[j];
        }
        float* dst = red_acc + (seq_w * G + h) * kD + d_base;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            dst[n * 16 + gid]     = acc[n][j];
            dst[n * 16 + gid + 8] = acc[n][j + 2];
        }
    }
    __syncthreads();

    const int d0 = lane * 8;
    for (int h = warp; h < G; h += Warps) {
        const int qh_id = first_qh + h;
        float m_all     = -CUDART_INF_F;
#pragma unroll
        for (int sw = 0; sw < kSeqWarps; ++sw) {
            const float ls = red_ml[(sw * G + h) * 2 + 1];
            if (ls > 0.0F) { m_all = fmaxf(m_all, red_ml[(sw * G + h) * 2 + 0]); }
        }
        float vals[8]{};
        float l_all = 0.0F;
#pragma unroll
        for (int sw = 0; sw < kSeqWarps; ++sw) {
            const float ms = red_ml[(sw * G + h) * 2 + 0];
            const float ls = red_ml[(sw * G + h) * 2 + 1];
            if (ls > 0.0F && m_all > -1e30F) {
                const float w   = exp2f((ms - m_all) * kQsaScaleLog2E);
                l_all += w * ls;
                const float* sp = red_acc + (sw * G + h) * kD + d0;
                const float4 a0 = common::load_vec<float4>(sp);
                const float4 a1 = common::load_vec<float4>(sp + 4);
                vals[0]         = fmaf(w, a0.x, vals[0]);
                vals[1]         = fmaf(w, a0.y, vals[1]);
                vals[2]         = fmaf(w, a0.z, vals[2]);
                vals[3]         = fmaf(w, a0.w, vals[3]);
                vals[4]         = fmaf(w, a1.x, vals[4]);
                vals[5]         = fmaf(w, a1.y, vals[5]);
                vals[6]         = fmaf(w, a1.z, vals[6]);
                vals[7]         = fmaf(w, a1.w, vals[7]);
            }
        }
        if (n_splits > 1) {
            const std::int64_t slot =
                (static_cast<std::int64_t>(q) * n_splits + split) * a.geom.query_heads + qh_id;
            float* dst = a.ws_acc + slot * kD + d0;
            common::store_vec(dst, make_float4(vals[0], vals[1], vals[2], vals[3]));
            common::store_vec(dst + 4, make_float4(vals[4], vals[5], vals[6], vals[7]));
            if (lane == 0) {
                a.ws_ml[slot * 2 + 0] = m_all;
                a.ws_ml[slot * 2 + 1] = l_all;
            }
        } else {
            const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
            if constexpr (kCodecHadV<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }
            const auto* gate =
                static_cast<const __nv_bfloat16*>(a.output_gate) +
                (static_cast<std::int64_t>(q) * a.geom.query_heads + qh_id) * kD + d0;
            const uint4 graw = common::load_vec<uint4>(gate);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
            vals[0] *= common::sigmoid(g0.x);
            vals[1] *= common::sigmoid(g0.y);
            vals[2] *= common::sigmoid(g1.x);
            vals[3] *= common::sigmoid(g1.y);
            vals[4] *= common::sigmoid(g2.x);
            vals[5] *= common::sigmoid(g2.y);
            vals[6] *= common::sigmoid(g3.x);
            vals[7] *= common::sigmoid(g3.y);
            auto* out = static_cast<__nv_bfloat16*>(a.out) +
                        (static_cast<std::int64_t>(q) * a.geom.query_heads + qh_id) * kD + d0;
            common::store_vec(out, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                              common::pack_bf16x2(vals[2], vals[3]),
                                              common::pack_bf16x2(vals[4], vals[5]),
                                              common::pack_bf16x2(vals[6], vals[7])));
        }
    }

    if (n_splits > 1 && tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// REGIME 1B: PDL-Chained Split Merge + Hadamard-V + Sigmoid Gate
//   - Standard 1-warp-per-(q,h) merge for large Q
//   - Dimension-parallel 4-warp merge (4 blocks/head for !HadV, 1 block/head for HadV)
//     for small Q (up to 16x higher merge parallelism on decode!)
// ============================================================================
template <bool IsUnionSplit, bool HadV>
__global__ __launch_bounds__(128) void qsa_sparse_gqa_dim_merge_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    constexpr int kD = 256;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qh_idx = static_cast<int>(blockIdx.x);
    const int q      = qh_idx / a.geom.query_heads;
    const int h      = qh_idx % a.geom.query_heads;

    pdl::wait_for_dependencies();

    const std::int64_t slot0 =
        (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads + h;
    if (a.ws_ml[slot0 * 2 + 1] < 0.0F) { return; }

    int eff_splits = a.max_splits_q;
    if constexpr (!IsUnionSplit) {
        const int pos        = a.positions[q];
        const int C          = (pos >= 0) ? ((pos + 1) / 4) : 0;
        const int tail_len   = (pos >= 0) ? ((pos + 1) - 4 * C) : 0;
        const int blk_cnt    = min(a.top_k, max(0, a.block_counts[q]));
        const int total_blks = blk_cnt + (tail_len > 0 ? 1 : 0);
        const int min_blk    = (a.max_splits_q > 32) ? 8 : 16;
        eff_splits = (total_blks <= min_blk) ? 1 : min(a.max_splits_q, (total_blks + min_blk - 1) / min_blk);
    }

    // All 4 warps compute global m_all across eff_splits in parallel via warp_max + SMEM
    float m_local = -CUDART_INF_F;
    for (int sp = tid; sp < eff_splits; sp += 128) {
        const std::int64_t slot = slot0 + static_cast<std::int64_t>(sp) * a.geom.query_heads;
        if (a.ws_ml[slot * 2 + 1] > 0.0F) { m_local = fmaxf(m_local, a.ws_ml[slot * 2 + 0]); }
    }
    m_local = common::warp_max(m_local);
    __shared__ float sm_m[4];
    if (lane == 0) { sm_m[warp] = m_local; }
    __syncthreads();
    const float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));

    if constexpr (!HadV) {
        // 4 blocks per head, each block handles 64 dims (2 dims per lane); 4 warps split sp!
        const int d0 = static_cast<int>(blockIdx.y) * 64 + lane * 2;
        float v0 = 0.0F, v1 = 0.0F, l_part = 0.0F;
        for (int sp = warp; sp < eff_splits; sp += 4) {
            const std::int64_t slot = slot0 + static_cast<std::int64_t>(sp) * a.geom.query_heads;
            const float ls          = a.ws_ml[slot * 2 + 1];
            if (ls > 0.0F && m_all > -1e30F) {
                const float w   = exp2f((a.ws_ml[slot * 2 + 0] - m_all) * kQsaScaleLog2E);
                l_part += w * ls;
                const float2 a2 = common::load_vec<float2>(a.ws_acc + slot * kD + d0);
                v0              = fmaf(w, a2.x, v0);
                v1              = fmaf(w, a2.y, v1);
            }
        }
        __shared__ float sm_v0[4][32];
        __shared__ float sm_v1[4][32];
        __shared__ float sm_l[4];
        sm_v0[warp][lane] = v0;
        sm_v1[warp][lane] = v1;
        if (lane == 0) { sm_l[warp] = l_part; }
        __syncthreads();
        if (warp == 0) {
            const float l_all = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
            const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
            float r0          = (sm_v0[0][lane] + sm_v0[1][lane] + sm_v0[2][lane] + sm_v0[3][lane]) * inv_l;
            float r1          = (sm_v1[0][lane] + sm_v1[1][lane] + sm_v1[2][lane] + sm_v1[3][lane]) * inv_l;
            const auto* gate  = static_cast<const __nv_bfloat16*>(a.output_gate) +
                                static_cast<std::int64_t>(qh_idx) * kD + d0;
            const std::uint32_t graw = *reinterpret_cast<const std::uint32_t*>(gate);
            const float2 g2          = common::bf16x2_bits_to_float2(graw);
            r0 *= common::sigmoid(g2.x);
            r1 *= common::sigmoid(g2.y);
            auto* out = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(qh_idx) * kD + d0;
            *reinterpret_cast<std::uint32_t*>(out) = common::pack_bf16x2(r0, r1);
        }
    } else {
        // 1 block per head (4 warps split sp across 256 dims), reduce in SMEM, warp 0 Hadamard + gate!
        const int d0  = lane * 8;
        float vals[8]{};
        float l_part = 0.0F;
        for (int sp = warp; sp < eff_splits; sp += 4) {
            const std::int64_t slot = slot0 + static_cast<std::int64_t>(sp) * a.geom.query_heads;
            const float ls          = a.ws_ml[slot * 2 + 1];
            if (ls > 0.0F && m_all > -1e30F) {
                const float w   = exp2f((a.ws_ml[slot * 2 + 0] - m_all) * kQsaScaleLog2E);
                l_part += w * ls;
                const float4 a0 = common::load_vec<float4>(a.ws_acc + slot * kD + d0);
                const float4 a1 = common::load_vec<float4>(a.ws_acc + slot * kD + d0 + 4);
                vals[0]         = fmaf(w, a0.x, vals[0]);
                vals[1]         = fmaf(w, a0.y, vals[1]);
                vals[2]         = fmaf(w, a0.z, vals[2]);
                vals[3]         = fmaf(w, a0.w, vals[3]);
                vals[4]         = fmaf(w, a1.x, vals[4]);
                vals[5]         = fmaf(w, a1.y, vals[5]);
                vals[6]         = fmaf(w, a1.z, vals[6]);
                vals[7]         = fmaf(w, a1.w, vals[7]);
            }
        }
        __shared__ float sm_acc[4][kD];
        __shared__ float sm_l[4];
        common::store_vec(sm_acc[warp] + d0, make_float4(vals[0], vals[1], vals[2], vals[3]));
        common::store_vec(sm_acc[warp] + d0 + 4, make_float4(vals[4], vals[5], vals[6], vals[7]));
        if (lane == 0) { sm_l[warp] = l_part; }
        __syncthreads();
        if (warp == 0) {
            const float l_all = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
            const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float4 b0 = common::load_vec<float4>(sm_acc[w] + d0);
                const float4 b1 = common::load_vec<float4>(sm_acc[w] + d0 + 4);
                vals[0] += b0.x; vals[1] += b0.y; vals[2] += b0.z; vals[3] += b0.w;
                vals[4] += b1.x; vals[5] += b1.y; vals[6] += b1.z; vals[7] += b1.w;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
            hadamard_d256_warp_contiguous(vals, lane);
            const auto* gate = static_cast<const __nv_bfloat16*>(a.output_gate) +
                               static_cast<std::int64_t>(qh_idx) * kD + d0;
            const uint4 graw = common::load_vec<uint4>(gate);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
            vals[0] *= common::sigmoid(g0.x);
            vals[1] *= common::sigmoid(g0.y);
            vals[2] *= common::sigmoid(g1.x);
            vals[3] *= common::sigmoid(g1.y);
            vals[4] *= common::sigmoid(g2.x);
            vals[5] *= common::sigmoid(g2.y);
            vals[6] *= common::sigmoid(g3.x);
            vals[7] *= common::sigmoid(g3.y);
            auto* out = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(qh_idx) * kD + d0;
            common::store_vec(out, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                              common::pack_bf16x2(vals[2], vals[3]),
                                              common::pack_bf16x2(vals[4], vals[5]),
                                              common::pack_bf16x2(vals[6], vals[7])));
        }
    }
}

template <bool IsUnionSplit>
__global__ __launch_bounds__(32) void qsa_sparse_gqa_merge_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    constexpr int kD = 256;
    const int lane   = static_cast<int>(threadIdx.x);
    const int qh_idx = static_cast<int>(blockIdx.x);
    const int q      = qh_idx / a.geom.query_heads;
    const int h      = qh_idx % a.geom.query_heads;

    pdl::wait_for_dependencies();

    const std::int64_t slot0 =
        (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads + h;
    if (a.ws_ml[slot0 * 2 + 1] < 0.0F) { return; }

    int eff_splits = a.max_splits_q;
    if constexpr (!IsUnionSplit) {
        const int pos        = a.positions[q];
        const int C          = (pos >= 0) ? ((pos + 1) / 4) : 0;
        const int tail_len   = (pos >= 0) ? ((pos + 1) - 4 * C) : 0;
        const int blk_cnt    = min(a.top_k, max(0, a.block_counts[q]));
        const int total_blks = blk_cnt + (tail_len > 0 ? 1 : 0);
        const int min_blk    = (a.max_splits_q > 32) ? 8 : 16;
        eff_splits = (total_blks <= min_blk) ? 1 : min(a.max_splits_q, (total_blks + min_blk - 1) / min_blk);
    }

    float m_all = -CUDART_INF_F;
    for (int sp = 0; sp < eff_splits; ++sp) {
        const std::int64_t slot = slot0 + static_cast<std::int64_t>(sp) * a.geom.query_heads;
        if (a.ws_ml[slot * 2 + 1] > 0.0F) { m_all = fmaxf(m_all, a.ws_ml[slot * 2 + 0]); }
    }

    float vals[8]{};
    float l_all  = 0.0F;
    const int d0 = lane * 8;
    for (int sp = 0; sp < eff_splits; ++sp) {
        const std::int64_t slot = slot0 + static_cast<std::int64_t>(sp) * a.geom.query_heads;
        const float ls          = a.ws_ml[slot * 2 + 1];
        if (ls > 0.0F && m_all > -1e30F) {
            const float w   = exp2f((a.ws_ml[slot * 2 + 0] - m_all) * kQsaScaleLog2E);
            l_all += w * ls;
            const float4 a0 = common::load_vec<float4>(a.ws_acc + slot * kD + d0);
            const float4 a1 = common::load_vec<float4>(a.ws_acc + slot * kD + d0 + 4);
            vals[0]         = fmaf(w, a0.x, vals[0]);
            vals[1]         = fmaf(w, a0.y, vals[1]);
            vals[2]         = fmaf(w, a0.z, vals[2]);
            vals[3]         = fmaf(w, a0.w, vals[3]);
            vals[4]         = fmaf(w, a1.x, vals[4]);
            vals[5]         = fmaf(w, a1.y, vals[5]);
            vals[6]         = fmaf(w, a1.z, vals[6]);
            vals[7]         = fmaf(w, a1.w, vals[7]);
        }
    }

    const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
    if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }

    const auto* gate = static_cast<const __nv_bfloat16*>(a.output_gate) +
                       static_cast<std::int64_t>(qh_idx) * kD + d0;
    const uint4 graw = common::load_vec<uint4>(gate);
    const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
    const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
    const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
    const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
    vals[0] *= common::sigmoid(g0.x);
    vals[1] *= common::sigmoid(g0.y);
    vals[2] *= common::sigmoid(g1.x);
    vals[3] *= common::sigmoid(g1.y);
    vals[4] *= common::sigmoid(g2.x);
    vals[5] *= common::sigmoid(g2.y);
    vals[6] *= common::sigmoid(g3.x);
    vals[7] *= common::sigmoid(g3.y);

    auto* out = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(qh_idx) * kD + d0;
    common::store_vec(out, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                      common::pack_bf16x2(vals[2], vals[3]),
                                      common::pack_bf16x2(vals[4], vals[5]),
                                      common::pack_bf16x2(vals[6], vals[7])));
}

// ============================================================================
// REGIME 2: Prefill Double-Buffered union8 / sub4 / dense MMA Pipeline
//   Kernel 2A: Classify each 8-query tile on device (Graph-safe, zero ContextBucket!)
//   Kernel 2B: 8-warp (1 warp per query) double-buffered K<->V MMA with 8x KV reuse!
// ============================================================================
template <bool IsRagged>
__global__ __launch_bounds__(256) void qsa_classify_union_tiles_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    constexpr int kSlots = 2048;
    const int tid        = static_cast<int>(threadIdx.x);
    const int m          = tid >> 5;
    const int lane       = tid & 31;
    const int tile_idx   = static_cast<int>(blockIdx.x);
    auto& tile           = static_cast<QsaUnionTile*>(a.ws_union_tiles)[tile_idx];

    int q_start = 0;
    int q_count = 0;
    int seg     = 0;
    bool cross_seg = false;
    if constexpr (!IsRagged) {
        const int tiles_per_b = (a.tokens + 7) / 8;
        seg                   = tile_idx / tiles_per_b;
        const int t0          = (tile_idx % tiles_per_b) * 8;
        const int lim =
            (a.valid_cols != nullptr) ? min(a.tokens, max(0, a.valid_cols[seg])) : a.tokens;
        q_start = seg * a.tokens + t0;
        q_count = max(0, min(8, lim - t0));
    } else {
        q_start = tile_idx * 8;
        q_count = max(0, min(8, a.tokens - q_start));
        if (q_count > 0) {
            seg = locate_ragged_seq_gqa(a.cu_seqlens, a.num_seqs, q_start);
            if (q_start + q_count > a.cu_seqlens[seg + 1]) { cross_seg = true; }
        }
    }

    if (tid == 0) {
        tile.q_start   = q_start;
        tile.q_count   = q_count;
        tile.table_row = (q_count > 0 && !cross_seg) ? a.table_rows[seg] : 0;
        tile.live_mask = 0;
        tile.count     = 0;
        tile.sub_count[0] = 0;
        tile.sub_count[1] = 0;
    }
    if (cross_seg) {
        if (tid == 0) { tile.kind = QsaUnionTile::kKindFallback; }
        if (tid == 0) { pdl::trigger_dependents(); }
        return;
    }

    const bool my_live = (m < q_count) && (a.positions[q_start + m] >= 0);
    const int pos      = my_live ? a.positions[q_start + m] : -1;
    const int C        = my_live ? ((pos + 1) / 4) : 0;
    const int tail_len = my_live ? ((pos + 1) - 4 * C) : 0;
    const int bcnt     = my_live ? min(a.top_k, max(0, a.block_counts[q_start + m])) : 0;

    const unsigned any_live = __syncthreads_or(my_live ? 1 : 0);
    if (!any_live) {
        if (tid == 0) {
            tile.kind = QsaUnionTile::kKindEmpty;
            pdl::trigger_dependents();
        }
        return;
    }

    // Check Dense fast path: every live query has bcnt == C and pos + 1 <= 2048 and standard blocks 0..C-1?
    // Wait: to be 100% safe even if caller passes custom block_ids with bcnt == C, only take Dense
    // when block_ids are NOT permuted OR just run Union8 (which takes ~1 us and is ALWAYS exact for any block_ids!).
    // Wait: Union8 handles C <= 512 trivially in 1 hash pass AND verifies exact block_ids! Let's run Union8 -> Sub4 -> Fallback!

    __shared__ int h_ids[kSlots];
    __shared__ unsigned h_masks[kSlots];
    __shared__ int h_used;
    __shared__ int h_written;
    __shared__ unsigned s_live_mask;

    const auto clear_hash = [&]() {
        for (int i = tid; i < kSlots; i += 256) {
            h_ids[i]   = -1;
            h_masks[i] = 0U;
        }
        if (tid == 0) {
            h_used    = 0;
            h_written = 0;
        }
        __syncthreads();
    };

    if (tid == 0) { s_live_mask = 0U; }
    clear_hash();
    if (lane == 0 && my_live) { atomicOr(&s_live_mask, 1U << m); }
    __syncthreads();
    if (tid == 0) { tile.live_mask = s_live_mask; }

    const std::int32_t* my_bids =
        my_live ? (a.block_ids + static_cast<std::int64_t>(q_start + m) * a.top_k) : nullptr;
    const int my_total = bcnt + (tail_len > 0 ? 1 : 0);

    bool overflow = false;
    for (int base = 0; base < a.top_k + 1; base += 32) {
        const int i = base + lane;
        if (my_live && i < my_total) {
            const bool is_tail  = (i == bcnt);
            const int id        = is_tail ? C : __ldg(my_bids + i);
            const unsigned mask = (0x01010101U << m) &
                                  (is_tail ? (~0U >> ((4 - tail_len) * 8)) : ~0U);
            unsigned slot = (static_cast<unsigned>(id) * 2654435761U) >> 21;
            for (;;) {
                const int prior = atomicCAS(&h_ids[slot], -1, id);
                if (prior == -1 || prior == id) {
                    if (prior == -1) { atomicAdd(&h_used, 1); }
                    atomicOr(&h_masks[slot], mask);
                    break;
                }
                slot = (slot + 1U) & (kSlots - 1U);
            }
        }
        __syncthreads();
        if (h_used > QsaUnionTile::kUnionLimit) {
            overflow = true;
            break;
        }
        __syncthreads();
    }

    if (!overflow) {
        for (int i = tid; i < kSlots; i += 256) {
            const int id = h_ids[i];
            if (id != -1) {
                const int dst    = atomicAdd(&h_written, 1);
                tile.ids[dst]    = id;
                tile.masks[dst]  = h_masks[i];
            }
        }
        __syncthreads();
        if (tid == 0) {
            tile.kind  = QsaUnionTile::kKindUnion8;
            tile.count = h_written;
            pdl::trigger_dependents();
        }
        return;
    }

    // Try Sub4 (2 independent 4-query halves, each <= kSubLimit = 768 blocks!)
    bool sub_ok = (q_count > 4);
    if (sub_ok) {
        for (int half = 0; half < 2; ++half) {
            clear_hash();
            const bool in_half = my_live && ((m >> 2) == half);
            const int m_sub    = m & 3;
            bool h_over        = false;
            for (int base = 0; base < a.top_k + 1; base += 32) {
                const int i = base + lane;
                if (in_half && i < my_total) {
                    const bool is_tail  = (i == bcnt);
                    const int id        = is_tail ? C : __ldg(my_bids + i);
                    const unsigned mask = (0x01010101U << m_sub) &
                                          (is_tail ? (~0U >> ((4 - tail_len) * 8)) : ~0U);
                    unsigned slot = (static_cast<unsigned>(id) * 2654435761U) >> 21;
                    for (;;) {
                        const int prior = atomicCAS(&h_ids[slot], -1, id);
                        if (prior == -1 || prior == id) {
                            if (prior == -1) { atomicAdd(&h_used, 1); }
                            atomicOr(&h_masks[slot], mask);
                            break;
                        }
                        slot = (slot + 1U) & (kSlots - 1U);
                    }
                }
                __syncthreads();
                if (h_used > QsaUnionTile::kSubLimit) {
                    h_over = true;
                    break;
                }
                __syncthreads();
            }
            if (h_over) {
                sub_ok = false;
                break;
            }
            const int off = half * QsaUnionTile::kSubLimit;
            for (int i = tid; i < kSlots; i += 256) {
                const int id = h_ids[i];
                if (id != -1) {
                    const int dst         = atomicAdd(&h_written, 1);
                    tile.ids[off + dst]   = id;
                    tile.masks[off + dst] = h_masks[i];
                }
            }
            __syncthreads();
            if (tid == 0) { tile.sub_count[half] = h_written; }
            __syncthreads();
        }
    }

    if (tid == 0) {
        tile.kind = sub_ok ? QsaUnionTile::kKindSub4 : QsaUnionTile::kKindFallback;
        pdl::trigger_dependents();
    }
}

// ============================================================================
// Kernel 2B: Zero-Spill Full-8-Query Prefill Union MMA Kernel
//   - G <= 8: 256 threads (4 query-pairs x 2 D-slices), 2 CTAs/SM (<= 48.5 KiB SMEM),
//             ks=0..3 in qf[4][4] registers + ks=4..7 in 16 KiB q_smem_hi!
//   - G == 12: 512 threads (8 queries x 2 D-slices), 1 CTA/SM (16 warps/SM, <= 96.5 KiB),
//              all 96 Q rows in 48 KiB q_smem -> 0 Q registers, 1x union KV load!
//   - Zero register spills (STACK=0), bank-conflict-free FP8/Int8 SMEM expand.
// ============================================================================
template <common::KvCodecKind Codec, int G>
__host__ __device__ constexpr int qsa_union_smem_bytes() {
    constexpr bool kPack2Q = (G <= 8);
    if constexpr (kPack2Q) {
        return 16384 + 16384 +
               (kCodecQuantized<Codec>()
                    ? (qsa_kv_raw_bytes<Codec>(32) + 256 + qsa_kv_scale_smem_bytes<Codec>(32))
                    : (16384 + 256));
    } else {
        return 49152 + 32768 +
               (kCodecQuantized<Codec>()
                    ? (qsa_kv_raw_bytes<Codec>(32) + 256 + qsa_kv_scale_smem_bytes<Codec>(32))
                    : (16384 + 256));
    }
}

template <common::KvCodecKind Codec, int G>
__global__ __launch_bounds__((G <= 8) ? 256 : 512, (G <= 8) ? 2 : 1) void qsa_prefill_union_mma_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    static_assert(G == 4 || G == 6 || G == 8 || G == 12);
    constexpr bool kPack2Q = (G <= 8);
    constexpr int kThreads = kPack2Q ? 256 : 512;
    constexpr int kWarps   = kThreads / 32;
    constexpr int kN       = 32; // 8 blocks x 4 tokens
    constexpr int kD       = 256;
    constexpr int kHalfD   = 128;
    constexpr int kQkNt    = kN / 8;     // 4 N-tiles
    constexpr int kPvKs    = kN / 16;    // 2 K-steps
    constexpr int kPvNt    = kHalfD / 8; // 16 N-tiles per DimWarp
    constexpr int kRegKs   = kPack2Q ? 4 : 0;

    pdl::wait_for_dependencies();

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = warp >> 1; // 0..3 (G<=8) or 0..7 (G==12)
    const int slice    = warp & 1;  // 0: d=0..127, 1: d=128..255
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int s_idx    = static_cast<int>(blockIdx.z);
    const int split_u  = static_cast<int>(gridDim.z);
    const int first_qh = hkv * G;

    const auto& tile = static_cast<const QsaUnionTile*>(a.ws_union_tiles)[tile_idx];
    if (tile.kind == QsaUnionTile::kKindFallback) { return; }

    const int q_lo_idx = kPack2Q ? (2 * qp) : qp;
    const int q_hi_idx = kPack2Q ? (2 * qp + 1) : qp;
    const int q_lo_abs = tile.q_start + q_lo_idx;
    const int q_hi_abs = tile.q_start + q_hi_idx;

    const int tile_span = a.is_ragged
                              ? min(8, a.tokens - tile.q_start)
                              : min(8, a.tokens - (tile.q_start % a.tokens));

    if (tile.kind == QsaUnionTile::kKindEmpty) {
        if (s_idx == 0) {
            for (int m = 0; m < tile_span; ++m) {
                const int q_abs = tile.q_start + m;
                if (m < tile.q_count) {
                    auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                               (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh) *
                                   kD;
                    for (int i = tid; i < G * (kD / 8); i += kThreads) {
                        common::store_vec(ob + i * 8, make_uint4(0, 0, 0, 0));
                    }
                }
                if (split_u > 1 && tid < G) {
                    const std::int64_t slot0 =
                        (static_cast<std::int64_t>(q_abs) * a.max_splits_q) * a.geom.query_heads +
                        first_qh + tid;
                    a.ws_ml[slot0 * 2 + 1] = -1.0F;
                }
            }
        }
        return;
    }

    const bool live_lo = ((tile.live_mask >> q_lo_idx) & 1U) != 0U;
    const bool live_hi = kPack2Q ? (((tile.live_mask >> q_hi_idx) & 1U) != 0U) : live_lo;

    if (s_idx == 0) {
        for (int m = warp; m < tile_span; m += kWarps) {
            if (m >= tile.q_count || (((tile.live_mask >> m) & 1U) == 0U)) {
                const int q_abs = tile.q_start + m;
                if (m < tile.q_count) {
                    auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                               (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh) *
                                   kD;
                    for (int h = 0; h < G; ++h) {
                        common::store_vec(ob + h * kD + lane * 8, make_uint4(0, 0, 0, 0));
                    }
                }
                if (split_u > 1 && lane < G) {
                    const std::int64_t slot0 =
                        (static_cast<std::int64_t>(q_abs) * a.max_splits_q) * a.geom.query_heads +
                        first_qh + lane;
                    a.ws_ml[slot0 * 2 + 1] = -1.0F;
                }
            }
        }
    }

    extern __shared__ __align__(128) unsigned char smem[];

    auto* q_smem              = reinterpret_cast<std::uint16_t*>(smem);
    constexpr int kKvDecOff   = kPack2Q ? 16384 : 49152;
    constexpr int kScoreBytes = kPack2Q ? 16384 : 32768;
    auto* kv_dec0             = reinterpret_cast<std::uint16_t*>(smem + kKvDecOff);
    auto* kv_raw              = smem + kKvDecOff + kScoreBytes;
    auto* kv_dec1             = kCodecQuantized<Codec>()
                                    ? kv_dec0
                                    : reinterpret_cast<std::uint16_t*>(smem + kKvDecOff + kScoreBytes);
    auto* meta_base           = kCodecQuantized<Codec>()
                                    ? (kv_raw + qsa_kv_raw_bytes<Codec>(kN))
                                    : (smem + kKvDecOff + kScoreBytes + kN * kD * sizeof(std::uint16_t));
    auto* page_ptrs_all       = reinterpret_cast<const std::uint8_t**>(meta_base);
    auto* tok0_all            = reinterpret_cast<std::uint16_t*>(page_ptrs_all + 16);
    auto* mask_all            = reinterpret_cast<std::uint32_t*>(tok0_all + 16);
    void* sm_sc               = meta_base + 256;

    unsigned qf[(kRegKs > 0) ? kRegKs : 1][4];
    if constexpr (kPack2Q) {
        auto* q_lo_stage = kv_dec0; // 16 KiB temporary for ks=0..3
        auto* q_hi_smem  = q_smem;  // 16 KiB resident for ks=4..7
        const int sl_w   = lane >> 4;
        const int col_sl = (lane & 15) * 8;
        const bool is_hi = (col_sl >= 64);
        const int c64    = is_hi ? (col_sl - 64) : col_sl;

        for (int row = warp; row < 64; row += kWarps) {
            const int pair    = row >> 4;
            const int local_r = row & 15;
            const int m       = pair * 2 + (local_r >> 3);
            const int h       = local_r & 7;
            const bool valid  = (h < G) && (((tile.live_mask >> m) & 1U) != 0U);
            uint4 packed      = make_uint4(0, 0, 0, 0);
            if (valid) {
                const int q_abs = tile.q_start + m;
                const auto* qp_ptr =
                    static_cast<const __nv_bfloat16*>(a.query) +
                    (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh + h) * kD;
                const uint4 raw = common::load_vec<uint4>(qp_ptr + lane * 8);
                if constexpr (kCodecHadK<Codec>() || kCodecUsesF16Q<Codec>()) {
                    float vals[8];
                    const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
                    vals[0] = p0.x; vals[1] = p0.y; vals[2] = p1.x; vals[3] = p1.y;
                    vals[4] = p2.x; vals[5] = p2.y; vals[6] = p3.x; vals[7] = p3.y;
                    if constexpr (kCodecHadK<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }
                    packed = make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                        common::pack_f16x2(vals[2], vals[3]),
                                        common::pack_f16x2(vals[4], vals[5]),
                                        common::pack_f16x2(vals[6], vals[7]));
                } else {
                    packed = raw;
                }
            }
            auto* dst = (is_hi ? q_hi_smem : q_lo_stage) + (sl_w * 64 + row) * 64 +
                        common::swizzle_xor_64(row, c64);
            common::store_vec(dst, packed);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kRegKs; ++ks) {
            const int r    = qp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d_lo = ks * 16 + (lane >> 4) * 8;
            common::ldmatrix_x4(
                qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                common::smem_addr(q_lo_stage + (slice * 64 + r) * 64 +
                                  common::swizzle_xor_64(r, d_lo)));
        }
        __syncthreads();
    } else {
        for (int row = warp; row < 96; row += kWarps) {
            const int m      = row / 12;
            const int h      = row - m * 12;
            const bool valid = ((tile.live_mask >> m) & 1U) != 0U;
            auto* dst        = q_smem + row * kD + common::swizzle_xor_64(row, lane * 8);
            if (valid) {
                const int q_abs = tile.q_start + m;
                const auto* qp_ptr =
                    static_cast<const __nv_bfloat16*>(a.query) +
                    (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh + h) * kD;
                prepare_q_head_to_smem_warp<Codec>(qp_ptr, dst, lane);
            } else {
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
        }
        __syncthreads();
    }

    const int q_row_ldm = kPack2Q ? (qp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8)
                                  : (qp * 12 + min((lane & 7) + ((lane >> 3) & 1) * 8, 11));

    const bool is_sub4   = (tile.kind == QsaUnionTile::kKindSub4);
    const int num_passes = is_sub4 ? 2 : 1;

    for (int pass = 0; pass < num_passes; ++pass) {
        const int list_off   = is_sub4 ? (pass * QsaUnionTile::kSubLimit) : 0;
        const int list_cnt   = is_sub4 ? tile.sub_count[pass] : tile.count;
        const bool pass_owns = (!is_sub4) || ((q_lo_idx >> 2) == pass);
        const bool act_lo    = pass_owns && live_lo;
        const bool act_hi    = pass_owns && live_hi;
        const int bit_lo     = is_sub4 ? (q_lo_idx & 3) : q_lo_idx;
        const int bit_hi     = is_sub4 ? (q_hi_idx & 3) : q_hi_idx;

        const int blk_begin = (split_u > 1) ? ((s_idx * list_cnt) / split_u) : 0;
        const int blk_end   = (split_u > 1) ? (((s_idx + 1) * list_cnt) / split_u) : list_cnt;

        float acc[kPvNt][4]{};
        float m_row[2] = {-CUDART_INF_F, -CUDART_INF_F};
        float l_row[2] = {0.0F, 0.0F};

        auto resolve_u_meta = [&](int buf, int b_base) {
            if (tid < 8) {
                const int nb = min(8, blk_end - b_base);
                auto** p_arr = page_ptrs_all + buf * 8;
                auto* t_arr  = tok0_all + buf * 8;
                auto* m_arr  = mask_all + buf * 8;
                if (tid < nb) {
                    const int g_blk              = tile.ids[list_off + b_base + tid];
                    const std::uint32_t p0_tok   = static_cast<std::uint32_t>(g_blk) * 4U;
                    const std::uint32_t page_idx = p0_tok >> a.main_desc.page_shift;
                    const std::uint64_t pg_off =
                        resolve_logical_page_offset_any(a.main_desc, tile.table_row, page_idx);
                    p_arr[tid] = (pg_off != context::kInvalidByteOffset)
                                     ? (a.main_desc.arena_base + pg_off)
                                     : nullptr;
                    t_arr[tid] = static_cast<std::uint16_t>(p0_tok & a.main_desc.page_mask);
                    m_arr[tid] = tile.masks[list_off + b_base + tid];
                } else {
                    p_arr[tid] = nullptr;
                    t_arr[tid] = 0U;
                    m_arr[tid] = 0U;
                }
            }
        };

        int cur_buf = 0;
        if (blk_begin < blk_end) {
            resolve_u_meta(0, blk_begin);
            __syncthreads();
            qsa_stage_kv_async<Codec, kN, false, kThreads>(
                a, hkv, page_ptrs_all, tok0_all, reinterpret_cast<const std::uint8_t*>(mask_all),
                true, kv_dec0, kv_raw, sm_sc, tid);
        }

        for (int b0 = blk_begin; b0 < blk_end; b0 += 8) {
            const auto* p_cur = page_ptrs_all + cur_buf * 8;
            const auto* t_cur = tok0_all + cur_buf * 8;
            const auto* m_cur = mask_all + cur_buf * 8;

            common::cp_wait<0>();
            __syncthreads();
            if constexpr (kCodecQuantized<Codec>()) {
                qsa_expand_kv_from_raw<Codec, kN, false, kThreads>(kv_raw, kv_dec0, sm_sc, tid);
                __syncthreads();
            }

            qsa_stage_kv_async<Codec, kN, true, kThreads>(
                a, hkv, p_cur, t_cur, reinterpret_cast<const std::uint8_t*>(m_cur), true, kv_dec1,
                kv_raw, sm_sc, tid);
            if (b0 + 8 < blk_end) { resolve_u_meta(cur_buf ^ 1, b0 + 8); }

            auto* score_smem = reinterpret_cast<float*>(kv_dec0);
            {
                float part_s[kQkNt][4]{};
                if (act_lo || act_hi) {
#pragma unroll
                    for (int ks = 0; ks < kHalfD / 16; ++ks) {
                        unsigned qa0, qa1, qa2, qa3;
                        if constexpr (kPack2Q) {
                            if (ks < kRegKs) {
                                qa0 = qf[ks][0];
                                qa1 = qf[ks][1];
                                qa2 = qf[ks][2];
                                qa3 = qf[ks][3];
                            } else {
                                const int d_hi = (ks - kRegKs) * 16 + (lane >> 4) * 8;
                                common::ldmatrix_x4(
                                    qa0, qa1, qa2, qa3,
                                    common::smem_addr(q_smem + (slice * 64 + q_row_ldm) * 64 +
                                                      common::swizzle_xor_64(q_row_ldm, d_hi)));
                            }
                        } else {
                            const int qd = slice * kHalfD + ks * 16 + (lane >> 4) * 8;
                            common::ldmatrix_x4(
                                qa0, qa1, qa2, qa3,
                                common::smem_addr(q_smem + q_row_ldm * kD +
                                                  common::swizzle_xor_64(q_row_ldm, qd)));
                        }
#pragma unroll
                        for (int nt = 0; nt < kQkNt; ++nt) {
                            const int row = nt * 8 + (lane & 7);
                            const int kd  = slice * kHalfD + ks * 16 + ((lane >> 3) & 1) * 8;
                            unsigned b0_f, b1_f;
                            common::ldmatrix_x2(
                                b0_f, b1_f,
                                common::smem_addr(kv_dec0 + row * kD +
                                                  common::swizzle_xor_64(row, kd)));
                            qsa_mma_qk<Codec>(part_s[nt][0], part_s[nt][1], part_s[nt][2],
                                              part_s[nt][3], qa0, qa1, qa2, qa3, b0_f, b1_f);
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int nt = 0; nt < kQkNt; ++nt) {
                    float* sp = score_smem + (((qp * 2 + slice) * kQkNt + nt) * 32 + lane) * 4;
                    common::store_vec(sp, make_float4(part_s[nt][0], part_s[nt][1], part_s[nt][2],
                                                      part_s[nt][3]));
                }
            }
            __syncthreads();

            unsigned pf[kPvKs][4]{};
            if (act_lo || act_hi) {
                float tmax[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
                for (int nt = 0; nt < kQkNt; ++nt) {
                    const float* mine =
                        score_smem + (((qp * 2 + slice) * kQkNt + nt) * 32 + lane) * 4;
                    const float* partner =
                        score_smem + (((qp * 2 + (1 - slice)) * kQkNt + nt) * 32 + lane) * 4;
                    const float4 mv        = common::load_vec<float4>(mine);
                    const float4 ov        = common::load_vec<float4>(partner);
                    float s0               = mv.x + ov.x;
                    float s1               = mv.y + ov.y;
                    float s2               = mv.z + ov.z;
                    float s3               = mv.w + ov.w;
                    const int col0         = nt * 8 + (lane & 3) * 2;
                    const int col1         = col0 + 1;
                    const std::uint32_t m0 = m_cur[col0 >> 2] >> ((col0 & 3) * 8);
                    const std::uint32_t m1 = m_cur[col1 >> 2] >> ((col1 & 3) * 8);
                    const bool v0_lo       = act_lo && (((m0 >> bit_lo) & 1U) != 0U);
                    const bool v1_lo       = act_lo && (((m1 >> bit_lo) & 1U) != 0U);
                    const bool v0_hi       = act_hi && (((m0 >> bit_hi) & 1U) != 0U);
                    const bool v1_hi       = act_hi && (((m1 >> bit_hi) & 1U) != 0U);
                    if (!v0_lo) { s0 = -CUDART_INF_F; }
                    if (!v1_lo) { s1 = -CUDART_INF_F; }
                    if (!v0_hi) { s2 = -CUDART_INF_F; }
                    if (!v1_hi) { s3 = -CUDART_INF_F; }
                    tmax[0] = fmaxf(tmax[0], fmaxf(s0, s1));
                    tmax[1] = fmaxf(tmax[1], fmaxf(s2, s3));
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffU, tmax[r], 1));
                    tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffU, tmax[r], 2));
                }
                float alpha[2] = {1.0F, 1.0F};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (tmax[r] > m_row[r]) {
                        alpha[r] = (m_row[r] == -CUDART_INF_F)
                                       ? 0.0F
                                       : exp2f((m_row[r] - tmax[r]) * kQsaScaleLog2E);
                        m_row[r] = tmax[r];
                        l_row[r] *= alpha[r];
                    }
                }
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) {
                    acc[n][0] *= alpha[0];
                    acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1];
                    acc[n][3] *= alpha[1];
                }
                float psum[2] = {0.0F, 0.0F};
#pragma unroll
                for (int nt = 0; nt < kQkNt; ++nt) {
                    const float* mine =
                        score_smem + (((qp * 2 + slice) * kQkNt + nt) * 32 + lane) * 4;
                    const float* partner =
                        score_smem + (((qp * 2 + (1 - slice)) * kQkNt + nt) * 32 + lane) * 4;
                    const float4 mv        = common::load_vec<float4>(mine);
                    const float4 ov        = common::load_vec<float4>(partner);
                    const int col0         = nt * 8 + (lane & 3) * 2;
                    const int col1         = col0 + 1;
                    const std::uint32_t m0 = m_cur[col0 >> 2] >> ((col0 & 3) * 8);
                    const std::uint32_t m1 = m_cur[col1 >> 2] >> ((col1 & 3) * 8);
                    const bool v0_lo       = act_lo && (((m0 >> bit_lo) & 1U) != 0U);
                    const bool v1_lo       = act_lo && (((m1 >> bit_lo) & 1U) != 0U);
                    const bool v0_hi       = act_hi && (((m0 >> bit_hi) & 1U) != 0U);
                    const bool v1_hi       = act_hi && (((m1 >> bit_hi) & 1U) != 0U);
                    const float p0 = v0_lo ? exp2f((mv.x + ov.x - m_row[0]) * kQsaScaleLog2E) : 0.0F;
                    const float p1 = v1_lo ? exp2f((mv.y + ov.y - m_row[0]) * kQsaScaleLog2E) : 0.0F;
                    const float p2 = v0_hi ? exp2f((mv.z + ov.z - m_row[1]) * kQsaScaleLog2E) : 0.0F;
                    const float p3 = v1_hi ? exp2f((mv.w + ov.w - m_row[1]) * kQsaScaleLog2E) : 0.0F;
                    psum[0] += p0 + p1;
                    psum[1] += p2 + p3;
                    pf[nt >> 1][(nt & 1) * 2 + 0] = qsa_pack_p<Codec>(p0, p1);
                    pf[nt >> 1][(nt & 1) * 2 + 1] = qsa_pack_p<Codec>(p2, p3);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    psum[r] += __shfl_xor_sync(0xffffffffU, psum[r], 1);
                    psum[r] += __shfl_xor_sync(0xffffffffU, psum[r], 2);
                    l_row[r] += psum[r];
                }
            }

            common::cp_wait<0>();
            __syncthreads();
            if constexpr (kCodecQuantized<Codec>()) {
                qsa_expand_kv_from_raw<Codec, kN, true, kThreads>(kv_raw, kv_dec0, sm_sc, tid);
                __syncthreads();
            }
            if (b0 + 8 < blk_end) {
                const int nxt = cur_buf ^ 1;
                qsa_stage_kv_async<Codec, kN, false, kThreads>(
                    a, hkv, page_ptrs_all + nxt * 8, tok0_all + nxt * 8,
                    reinterpret_cast<const std::uint8_t*>(mask_all + nxt * 8), true, kv_dec0,
                    kv_raw, sm_sc, tid);
            }

            if (act_lo || act_hi) {
                const auto* v_src = kv_dec1;
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) {
#pragma unroll
                    for (int ks = 0; ks < kPvKs; ++ks) {
                        const int row = ks * 16 + (lane & 15);
                        const int d   = slice * kHalfD + n * 8;
                        unsigned v0, v1;
                        common::ldmatrix_x2_t(
                            v0, v1,
                            common::smem_addr(v_src + row * kD + common::swizzle_xor_64(row, d)));
                        qsa_mma_pv<Codec>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[ks][0],
                                          pf[ks][1], pf[ks][2], pf[ks][3], v0, v1);
                    }
                }
            }
            cur_buf ^= 1;
        }

        const int r0 = lane >> 2;
        if (split_u > 1) {
            auto write_split_row = [&](int q_abs, int h, int row_half, float m_v, float l_v) {
                const std::int64_t slot =
                    (static_cast<std::int64_t>(q_abs) * a.max_splits_q + s_idx) *
                        a.geom.query_heads +
                    first_qh + h;
                float* dst = a.ws_acc + slot * kD;
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) {
                    const int d = slice * kHalfD + n * 8 + (lane & 3) * 2;
                    dst[d + 0]  = acc[n][row_half * 2 + 0];
                    dst[d + 1]  = acc[n][row_half * 2 + 1];
                }
                if (slice == 0 && (lane & 3) == 0) {
                    a.ws_ml[slot * 2 + 0] = m_v;
                    a.ws_ml[slot * 2 + 1] = l_v;
                }
            };
            if (act_lo && r0 < G) { write_split_row(q_lo_abs, r0, 0, m_row[0], l_row[0]); }
            if constexpr (kPack2Q) {
                if (act_hi && r0 < G) { write_split_row(q_hi_abs, r0, 1, m_row[1], l_row[1]); }
            } else {
                const int r1 = r0 + 8;
                if (act_hi && r1 < G) { write_split_row(q_lo_abs, r1, 1, m_row[1], l_row[1]); }
            }
            if (num_passes == 2 && pass == 0) { __syncthreads(); }
        } else if constexpr (!kCodecHadV<Codec>()) {
            const float inv0 = (l_row[0] > 0.0F) ? (1.0F / l_row[0]) : 0.0F;
            const float inv1 = (l_row[1] > 0.0F) ? (1.0F / l_row[1]) : 0.0F;
            auto write_direct_row = [&](int q_abs, int h, int row_half, float inv_l) {
                const auto* gb =
                    static_cast<const __nv_bfloat16*>(a.output_gate) +
                    (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh + h) * kD;
                auto* ob =
                    static_cast<__nv_bfloat16*>(a.out) +
                    (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh + h) * kD;
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) {
                    const int d     = slice * kHalfD + n * 8 + (lane & 3) * 2;
                    const float2 gf = __bfloat1622float2(common::load_vec<__nv_bfloat162>(gb + d));
                    const float o0  = acc[n][row_half * 2 + 0] * inv_l * common::sigmoid(gf.x);
                    const float o1  = acc[n][row_half * 2 + 1] * inv_l * common::sigmoid(gf.y);
                    common::store_vec(ob + d, __floats2bfloat162_rn(o0, o1));
                }
            };
            if (act_lo && r0 < G) { write_direct_row(q_lo_abs, r0, 0, inv0); }
            if constexpr (kPack2Q) {
                if (act_hi && r0 < G) { write_direct_row(q_hi_abs, r0, 1, inv1); }
            } else {
                const int r1 = r0 + 8;
                if (act_hi && r1 < G) { write_direct_row(q_lo_abs, r1, 1, inv1); }
            }
            if (num_passes == 2 && pass == 0) { __syncthreads(); }
        } else {
            constexpr int kHeadChunk = kPack2Q ? 2 : 4; // G<=8: 8*2*1KB = 16KB; G==12: 8*4*1KB = 32KB!
            auto* epil_scratch       = reinterpret_cast<float*>(kv_dec0);
            const float inv0         = (l_row[0] > 0.0F) ? (1.0F / l_row[0]) : 0.0F;
            const float inv1         = (l_row[1] > 0.0F) ? (1.0F / l_row[1]) : 0.0F;

            for (int hb = 0; hb < G; hb += kHeadChunk) {
                const int hc = min(kHeadChunk, G - hb);
                __syncthreads();
                if (act_lo && r0 >= hb && r0 < hb + hc) {
                    float* sp = epil_scratch + (q_lo_idx * kHeadChunk + (r0 - hb)) * kD;
#pragma unroll
                    for (int n = 0; n < kPvNt; ++n) {
                        const int d = slice * kHalfD + n * 8 + (lane & 3) * 2;
                        sp[d + 0]   = acc[n][0] * inv0;
                        sp[d + 1]   = acc[n][1] * inv0;
                    }
                }
                if constexpr (kPack2Q) {
                    if (act_hi && r0 >= hb && r0 < hb + hc) {
                        float* sp = epil_scratch + (q_hi_idx * kHeadChunk + (r0 - hb)) * kD;
#pragma unroll
                        for (int n = 0; n < kPvNt; ++n) {
                            const int d = slice * kHalfD + n * 8 + (lane & 3) * 2;
                            sp[d + 0]   = acc[n][2] * inv1;
                            sp[d + 1]   = acc[n][3] * inv1;
                        }
                    }
                } else {
                    const int r1 = r0 + 8;
                    if (act_hi && r1 >= hb && r1 < hb + hc) {
                        float* sp = epil_scratch + (q_lo_idx * kHeadChunk + (r1 - hb)) * kD;
#pragma unroll
                        for (int n = 0; n < kPvNt; ++n) {
                            const int d = slice * kHalfD + n * 8 + (lane & 3) * 2;
                            sp[d + 0]   = acc[n][2] * inv1;
                            sp[d + 1]   = acc[n][3] * inv1;
                        }
                    }
                }
                __syncthreads();
                if constexpr (kPack2Q) {
                    const int my_m  = warp;
                    const bool my_l = ((!is_sub4) || ((my_m >> 2) == pass)) &&
                                      (((tile.live_mask >> my_m) & 1U) != 0U);
                    if (my_l) {
                        const int q_abs = tile.q_start + my_m;
                        const auto* gb =
                            static_cast<const __nv_bfloat16*>(a.output_gate) +
                            (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh) * kD;
                        auto* ob =
                            static_cast<__nv_bfloat16*>(a.out) +
                            (static_cast<std::int64_t>(q_abs) * a.geom.query_heads + first_qh) * kD;
                        const int d0 = lane * 8;
                        for (int hi = 0; hi < hc; ++hi) {
                            const int h_abs = hb + hi;
                            const float* sp = epil_scratch + (my_m * kHeadChunk + hi) * kD + d0;
                            const float4 a0 = common::load_vec<float4>(sp);
                            const float4 a1 = common::load_vec<float4>(sp + 4);
                            float vals[8]   = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                            hadamard_d256_warp_contiguous(vals, lane);
                            const uint4 graw = common::load_vec<uint4>(gb + h_abs * kD + d0);
                            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                            vals[0] *= common::sigmoid(g0.x);
                            vals[1] *= common::sigmoid(g0.y);
                            vals[2] *= common::sigmoid(g1.x);
                            vals[3] *= common::sigmoid(g1.y);
                            vals[4] *= common::sigmoid(g2.x);
                            vals[5] *= common::sigmoid(g2.y);
                            vals[6] *= common::sigmoid(g3.x);
                            vals[7] *= common::sigmoid(g3.y);
                            common::store_vec(
                                ob + h_abs * kD + d0,
                                make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                           common::pack_bf16x2(vals[2], vals[3]),
                                           common::pack_bf16x2(vals[4], vals[5]),
                                           common::pack_bf16x2(vals[6], vals[7])));
                        }
                    }
                } else {
                    if (act_lo) {
                        const auto* gb =
                            static_cast<const __nv_bfloat16*>(a.output_gate) +
                            (static_cast<std::int64_t>(q_lo_abs) * a.geom.query_heads + first_qh) *
                                kD;
                        auto* ob =
                            static_cast<__nv_bfloat16*>(a.out) +
                            (static_cast<std::int64_t>(q_lo_abs) * a.geom.query_heads + first_qh) *
                                kD;
                        const int d0 = lane * 8;
                        for (int hi = slice; hi < hc; hi += 2) {
                            const int h_abs = hb + hi;
                            const float* sp = epil_scratch + (qp * kHeadChunk + hi) * kD + d0;
                            const float4 a0 = common::load_vec<float4>(sp);
                            const float4 a1 = common::load_vec<float4>(sp + 4);
                            float vals[8]   = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                            hadamard_d256_warp_contiguous(vals, lane);
                            const uint4 graw = common::load_vec<uint4>(gb + h_abs * kD + d0);
                            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                            vals[0] *= common::sigmoid(g0.x);
                            vals[1] *= common::sigmoid(g0.y);
                            vals[2] *= common::sigmoid(g1.x);
                            vals[3] *= common::sigmoid(g1.y);
                            vals[4] *= common::sigmoid(g2.x);
                            vals[5] *= common::sigmoid(g2.y);
                            vals[6] *= common::sigmoid(g3.x);
                            vals[7] *= common::sigmoid(g3.y);
                            common::store_vec(
                                ob + h_abs * kD + d0,
                                make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                           common::pack_bf16x2(vals[2], vals[3]),
                                           common::pack_bf16x2(vals[4], vals[5]),
                                           common::pack_bf16x2(vals[6], vals[7])));
                        }
                    }
                }
            }
            if (num_passes == 2 && pass == 0) { __syncthreads(); }
        }
    }

    if (split_u > 1 && tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// REGIME 3: Universal Generic Fallback (arbitrary Hq % Hkv == 0, all 6 KV codecs!)
//   1 warp (32 lanes) per (q, h_q). Zero ceilings, zero supports_*()!
// ============================================================================
template <bool IsRagged>
__global__ __launch_bounds__(32) void qsa_sparse_gqa_generic_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    constexpr int kD = 256;
    const int lane   = static_cast<int>(threadIdx.x);
    const int qh_idx = static_cast<int>(blockIdx.x);
    const int q      = qh_idx / a.geom.query_heads;
    const int h      = qh_idx % a.geom.query_heads;
    const int G      = a.geom.query_heads / a.geom.kv_heads;
    const int hkv    = h / G;

    int seg   = 0;
    bool live = true;
    if constexpr (!IsRagged) {
        seg = q / a.tokens;
        const int t = q % a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) { live = false; }
    } else {
        seg = locate_ragged_seq_gqa(a.cu_seqlens, a.num_seqs, q);
    }

    auto* out = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(qh_idx) * kD;
    if (!live) {
        for (int c = 0; c < 8; ++c) { out[c * 32 + lane] = __float2bfloat16_rn(0.0F); }
        return;
    }

    const int pos = a.positions[q];
    if (pos < 0) {
        for (int c = 0; c < 8; ++c) { out[c * 32 + lane] = __float2bfloat16_rn(0.0F); }
        return;
    }

    // Load Q in contiguous lane*8 layout so hadamard_d256_warp_contiguous works directly, then store in SMEM!
    __shared__ float q_s[kD];
    __shared__ float acc_s[kD];
    {
        const auto* q_in = static_cast<const __nv_bfloat16*>(a.query) +
                           static_cast<std::int64_t>(qh_idx) * kD;
        const uint4 raw = common::load_vec<uint4>(q_in + lane * 8);
        float qv[8];
        const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
        qv[0] = p0.x; qv[1] = p0.y; qv[2] = p1.x; qv[3] = p1.y;
        qv[4] = p2.x; qv[5] = p2.y; qv[6] = p3.x; qv[7] = p3.y;
        if (a.hadamard_k) { hadamard_d256_warp_contiguous(qv, lane); }
        common::store_vec(q_s + lane * 8, make_float4(qv[0], qv[1], qv[2], qv[3]));
        common::store_vec(q_s + lane * 8 + 4, make_float4(qv[4], qv[5], qv[6], qv[7]));
    }
    __syncwarp();

    // Stride-32 layout matching kv_load_decoded_warp: c=0..7 -> d = c*32 + lane
    float q_reg[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { q_reg[c] = q_s[c * 32 + lane]; }

    float acc[8]{};
    float m_max = -CUDART_INF_F;
    float l_sum = 0.0F;

    const int C                = (pos + 1) / 4;
    const int tail_len         = (pos + 1) - 4 * C;
    const int blk_cnt          = min(a.top_k, max(0, a.block_counts[q]));
    const int total_blks       = blk_cnt + (tail_len > 0 ? 1 : 0);
    const std::int32_t trow    = a.table_rows[seg];
    const std::int32_t* q_bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;

    for (int bi = 0; bi < total_blks; ++bi) {
        const bool is_tail           = (bi == blk_cnt);
        const int g_blk              = is_tail ? C : __ldg(q_bids + bi);
        const int sub_end            = is_tail ? tail_len : 4;
        const std::uint32_t p0_tok   = static_cast<std::uint32_t>(g_blk) * 4U;
        const std::uint32_t page_idx = p0_tok >> a.main_desc.page_shift;
        const std::uint64_t pg_off =
            resolve_logical_page_offset_any(a.main_desc, trow, page_idx);
        if (pg_off == context::kInvalidByteOffset) { continue; }
        const std::uint8_t* pg  = a.main_desc.arena_base + pg_off;
        const std::uint32_t tp0 = p0_tok & a.main_desc.page_mask;

        for (int sub = 0; sub < sub_end; ++sub) {
            float k_dec[8];
            kv_load_decoded_warp(pg, a.main_desc.k_data_off, a.main_desc.k_scale_off, a.k_quant,
                                 /*v_is_f16=*/false, kD, hkv, tp0 + static_cast<std::uint32_t>(sub),
                                 a.main_desc.block_tokens, lane, k_dec);
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { dot = fmaf(q_reg[c], k_dec[c], dot); }
            dot = common::warp_sum(dot);

            float alpha = 1.0F;
            if (dot > m_max) {
                alpha = (m_max == -CUDART_INF_F) ? 0.0F : exp2f((m_max - dot) * kQsaScaleLog2E);
                m_max = dot;
                l_sum *= alpha;
#pragma unroll
                for (int c = 0; c < 8; ++c) { acc[c] *= alpha; }
            }
            const float w = exp2f((dot - m_max) * kQsaScaleLog2E);
            l_sum += w;

            float v_dec[8];
            kv_load_decoded_warp(pg, a.main_desc.v_data_off, a.main_desc.v_scale_off, a.v_quant,
                                 a.main_desc.v_is_f16, kD, hkv,
                                 tp0 + static_cast<std::uint32_t>(sub), a.main_desc.block_tokens,
                                 lane, v_dec);
#pragma unroll
            for (int c = 0; c < 8; ++c) { acc[c] = fmaf(w, v_dec[c], acc[c]); }
        }
    }

    const float inv_l = (l_sum > 0.0F) ? (1.0F / l_sum) : 0.0F;
#pragma unroll
    for (int c = 0; c < 8; ++c) { acc_s[c * 32 + lane] = acc[c] * inv_l; }
    __syncwarp();

    const int d0    = lane * 8;
    const float4 a0 = common::load_vec<float4>(acc_s + d0);
    const float4 a1 = common::load_vec<float4>(acc_s + d0 + 4);
    float vals[8]   = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }

    const auto* gate = static_cast<const __nv_bfloat16*>(a.output_gate) +
                       static_cast<std::int64_t>(qh_idx) * kD + d0;
    const uint4 graw = common::load_vec<uint4>(gate);
    const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
    const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
    const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
    const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
    vals[0] *= common::sigmoid(g0.x);
    vals[1] *= common::sigmoid(g0.y);
    vals[2] *= common::sigmoid(g1.x);
    vals[3] *= common::sigmoid(g1.y);
    vals[4] *= common::sigmoid(g2.x);
    vals[5] *= common::sigmoid(g2.y);
    vals[6] *= common::sigmoid(g3.x);
    vals[7] *= common::sigmoid(g3.y);

    common::store_vec(out + d0, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                           common::pack_bf16x2(vals[2], vals[3]),
                                           common::pack_bf16x2(vals[4], vals[5]),
                                           common::pack_bf16x2(vals[6], vals[7])));
}

// Dispatch helpers over Codec x G in {4, 6, 8, 12}
template <common::KvCodecKind Codec, int G>
void launch_qsa_fast_impl(const QsaSparseGqaLaunchArgs& args,
                          const common::ChipHardwareProfile& hw, int dev, cudaStream_t stream) {
    const int Q              = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    constexpr int kCompactSm = qsa_compact_smem_bytes<Codec>();
    constexpr int kCompactCt = 4;

    const bool use_union_prefill = (args.tokens >= 8 && args.ws_union_tiles != nullptr);
    if (use_union_prefill) {
        const int num_tiles = args.is_ragged
                                  ? common::div_up(args.tokens, 8)
                                  : (args.batch * common::div_up(args.tokens, 8));
        constexpr int kUnionThreads = (G <= 8) ? 256 : 512;
        constexpr int kUnionMinCtas = (G <= 8) ? 2 : 1;
        constexpr int kUnionSmem    = qsa_union_smem_bytes<Codec, G>();
        const int base_ctas         = num_tiles * args.geom.kv_heads;
        const int want_su           = std::max(1, (hw.sm_count * kUnionMinCtas) / std::max(1, base_ctas));
        const int split_u =
            (args.max_splits_q > 1 && base_ctas < hw.sm_count * kUnionMinCtas)
                ? std::clamp(want_su, 1, std::min(args.max_splits_q, 16))
                : 1;

        QsaSparseGqaLaunchArgs la = args;
        la.max_splits_q           = split_u;

        if (la.is_ragged) {
            qsa_classify_union_tiles_kernel<true><<<num_tiles, 256, 0, stream>>>(la);
        } else {
            qsa_classify_union_tiles_kernel<false><<<num_tiles, 256, 0, stream>>>(la);
        }
        CUDA_CHECK(cudaGetLastError());

        constexpr auto kUnion = qsa_prefill_union_mma_kernel<Codec, G>;
        const int u_smem      = common::prepare_shared<kUnionSmem, kUnion, true>(dev);
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(num_tiles), static_cast<unsigned>(la.geom.kv_heads),
                  static_cast<unsigned>(split_u)),
             dim3(static_cast<unsigned>(kUnionThreads)), static_cast<std::size_t>(u_smem), stream},
            kUnion, la));

        const int fb_grid = Q * la.geom.kv_heads * split_u;
        if constexpr (G == 8) {
            // Wide Split-D fallback: 8-warp N=64 on large SM (>= 64), 4-warp N=32 on compact SM
            if (hw.sm_count > 64) {
                constexpr int kSdSmem = qsa_split_d_smem_bytes<Codec, 64>();
                if (la.is_ragged) {
                    constexpr auto kFb = qsa_sparse_gqa_split_d_kernel<Codec, 8, 64, true, true>;
                    const int f_smem   = common::prepare_shared<kSdSmem, kFb, true>(dev);
                    kFb<<<fb_grid, 256, static_cast<std::size_t>(f_smem), stream>>>(la);
                } else {
                    constexpr auto kFb = qsa_sparse_gqa_split_d_kernel<Codec, 8, 64, false, true>;
                    const int f_smem   = common::prepare_shared<kSdSmem, kFb, true>(dev);
                    kFb<<<fb_grid, 256, static_cast<std::size_t>(f_smem), stream>>>(la);
                }
            } else {
                constexpr int kSdSmem = qsa_split_d_smem_bytes<Codec, 32>();
                if (la.is_ragged) {
                    constexpr auto kFb = qsa_sparse_gqa_split_d_kernel<Codec, 4, 32, true, true>;
                    const int f_smem   = common::prepare_shared<kSdSmem, kFb, true>(dev);
                    kFb<<<fb_grid, 128, static_cast<std::size_t>(f_smem), stream>>>(la);
                } else {
                    constexpr auto kFb = qsa_sparse_gqa_split_d_kernel<Codec, 4, 32, false, true>;
                    const int f_smem   = common::prepare_shared<kSdSmem, kFb, true>(dev);
                    kFb<<<fb_grid, 128, static_cast<std::size_t>(f_smem), stream>>>(la);
                }
            }
        } else {
            if (la.is_ragged) {
                constexpr auto kFb = qsa_sparse_gqa_compact_kernel<Codec, G, true, true>;
                const int f_smem   = common::prepare_shared<kCompactSm, kFb, true>(dev);
                kFb<<<fb_grid, 64, static_cast<std::size_t>(f_smem), stream>>>(la);
            } else {
                constexpr auto kFb = qsa_sparse_gqa_compact_kernel<Codec, G, false, true>;
                const int f_smem   = common::prepare_shared<kCompactSm, kFb, true>(dev);
                kFb<<<fb_grid, 64, static_cast<std::size_t>(f_smem), stream>>>(la);
            }
        }
        CUDA_CHECK(cudaGetLastError());

        if (split_u > 1) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(Q * la.geom.query_heads)), dim3(32), 0, stream},
                qsa_sparse_gqa_merge_kernel<true>, la));
        }
        return;
    }

    QsaSparseGqaLaunchArgs la = args;
    const int base_q          = std::max(1, Q * args.geom.kv_heads);
    if constexpr (G == 8) {
        if (args.max_splits_q > 1) {
            int want = 1;
            if (hw.sm_count <= 64) {
                // Compact SM (e.g. Spark 48 SM): exact wave fit at T=1 (24 splits=48 CTAs),
                // 3 waves at T=8 (9 splits=144 CTAs).
                const int waves = (Q == 1) ? 1 : 3;
                want            = std::max(1, (hw.sm_count * waves) / base_q);
            } else {
                // Large SM (e.g. 5090 170 SM): BF16 uses 64 splits at T=1 (128 CTAs), quant 32.
                if (Q == 1) {
                    want = kCodecQuantized<Codec>() ? 32 : 64;
                } else {
                    want = std::max(1, (hw.sm_count * 2) / base_q);
                }
            }
            la.max_splits_q = std::clamp(want, 1, args.max_splits_q);
        }

        const int grid        = Q * la.geom.kv_heads * la.max_splits_q;
        constexpr int kSdSmem = qsa_split_d_smem_bytes<Codec, 32>();
        if (la.is_ragged) {
            constexpr auto k = qsa_sparse_gqa_split_d_kernel<Codec, 4, 32, true, false>;
            const int smem_b = common::prepare_shared<kSdSmem, k, true>(dev);
            k<<<grid, 128, static_cast<std::size_t>(smem_b), stream>>>(la);
        } else {
            constexpr auto k = qsa_sparse_gqa_split_d_kernel<Codec, 4, 32, false, false>;
            const int smem_b = common::prepare_shared<kSdSmem, k, true>(dev);
            k<<<grid, 128, static_cast<std::size_t>(smem_b), stream>>>(la);
        }
        CUDA_CHECK(cudaGetLastError());

        if (la.max_splits_q > 1) {
            const int total_qh = Q * la.geom.query_heads;
            if (total_qh <= hw.sm_count * 2) {
                if constexpr (kCodecHadV<Codec>()) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {dim3(static_cast<unsigned>(total_qh)), dim3(128), 0, stream},
                        qsa_sparse_gqa_dim_merge_kernel<false, true>, la));
                } else {
                    CUDA_CHECK(pdl::launch_dependent(
                        {dim3(static_cast<unsigned>(total_qh), 4U), dim3(128), 0, stream},
                        qsa_sparse_gqa_dim_merge_kernel<false, false>, la));
                }
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(total_qh)), dim3(32), 0, stream},
                    qsa_sparse_gqa_merge_kernel<false>, la));
            }
        }
        return;
    }

    if (args.max_splits_q > 1) {
        const int wave_splits = (hw.sm_count * kCompactCt) / base_q;
        la.max_splits_q       = std::clamp(wave_splits, 1, args.max_splits_q);
    }

    const int grid = Q * la.geom.kv_heads * la.max_splits_q;
    if (la.is_ragged) {
        constexpr auto k = qsa_sparse_gqa_compact_kernel<Codec, G, true, false>;
        const int smem_b = common::prepare_shared<kCompactSm, k, true>(dev);
        k<<<grid, 64, static_cast<std::size_t>(smem_b), stream>>>(la);
    } else {
        constexpr auto k = qsa_sparse_gqa_compact_kernel<Codec, G, false, false>;
        const int smem_b = common::prepare_shared<kCompactSm, k, true>(dev);
        k<<<grid, 64, static_cast<std::size_t>(smem_b), stream>>>(la);
    }
    CUDA_CHECK(cudaGetLastError());

    if (la.max_splits_q > 1) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(Q * la.geom.query_heads)), dim3(32), 0, stream},
            qsa_sparse_gqa_merge_kernel<false>, la));
    }
}

template <common::KvCodecKind Codec>
void dispatch_qsa_ratio(const QsaSparseGqaLaunchArgs& args,
                        const common::ChipHardwareProfile& hw, int dev, cudaStream_t stream) {
    const int G = args.geom.query_heads / args.geom.kv_heads;
    switch (G) {
    case 4:  launch_qsa_fast_impl<Codec, 4>(args, hw, dev, stream); return;
    case 6:  launch_qsa_fast_impl<Codec, 6>(args, hw, dev, stream); return;
    case 8:  launch_qsa_fast_impl<Codec, 8>(args, hw, dev, stream); return;
    case 12: launch_qsa_fast_impl<Codec, 12>(args, hw, dev, stream); return;
    default: break;
    }
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (args.is_ragged) {
        qsa_sparse_gqa_generic_kernel<true><<<Q * args.geom.query_heads, 32, 0, stream>>>(args);
    } else {
        qsa_sparse_gqa_generic_kernel<false><<<Q * args.geom.query_heads, 32, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_qsa_sparse_gqa(const QsaSparseGqaLaunchArgs& args,
                           const common::ChipHardwareProfile& hw, int dev, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (Q <= 0) { return; }
    switch (args.codec) {
    case common::KvCodecKind::Bf16F16:  dispatch_qsa_ratio<common::KvCodecKind::Bf16F16>(args, hw, dev, stream); return;
    case common::KvCodecKind::Bf16Bf16: dispatch_qsa_ratio<common::KvCodecKind::Bf16Bf16>(args, hw, dev, stream); return;
    case common::KvCodecKind::Int8G64:  dispatch_qsa_ratio<common::KvCodecKind::Int8G64>(args, hw, dev, stream); return;
    case common::KvCodecKind::Fp8G128:  dispatch_qsa_ratio<common::KvCodecKind::Fp8G128>(args, hw, dev, stream); return;
    case common::KvCodecKind::Nvfp4G16: dispatch_qsa_ratio<common::KvCodecKind::Nvfp4G16>(args, hw, dev, stream); return;
    case common::KvCodecKind::K8V4:     dispatch_qsa_ratio<common::KvCodecKind::K8V4>(args, hw, dev, stream); return;
    }
    throw std::invalid_argument("qsa_sparse_gqa: unknown KV codec");
}

} // namespace ninfer::ops::sm12x_attn
