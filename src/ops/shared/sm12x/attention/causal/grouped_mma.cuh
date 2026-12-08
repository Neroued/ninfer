#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/attention/causal/launch.h"
#include "ops/shared/sm12x/attention/core/hadamard.cuh"
#include "ops/shared/sm12x/attention/core/kv_codec.cuh"
#include "ops/shared/sm12x/attention/core/softmax.cuh"
#include "ops/shared/sm12x/attention/core/split_pool_dev.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

__device__ __forceinline__ int causal_seq_valid(const CausalBatchedLaunchArgs& args, int b) {
    return args.valid != nullptr ? args.valid[b] : args.width;
}

__device__ __forceinline__ int causal_seq_visible_tiles(const CausalBatchedLaunchArgs& args, int b) {
    const int v = causal_seq_valid(args, b);
    if (v <= 0) { return 0; }
    const std::int32_t* p = args.pos + static_cast<std::int64_t>(b) * args.width;
    const int p_first     = p[0];
    const int p_last      = p[v - 1];
    const int k_begin     = (args.mod.sliding_window > 0U &&
                             p_first + 1 > static_cast<int>(args.mod.sliding_window))
                                ? (p_first + 1 - static_cast<int>(args.mod.sliding_window))
                                : 0;
    const int visible = max(0, (p_last + 1) - k_begin);
    return (visible + args.split.key_tile - 1) / args.split.key_tile;
}

__device__ __forceinline__ std::int64_t causal_partial_row(int slot, int tok, int q_head, int width,
                                                           int q_heads) {
    return (static_cast<std::int64_t>(slot) * width + tok) * q_heads + q_head;
}

template <common::KvCodecKind Codec, int D, bool PagedSwa>
__device__ __forceinline__ void inline_append_row_warp(
    const CausalBatchedLaunchArgs& args, int b, int tok, int kv_head, int table_row, int pos,
    int lane) {
    const std::uint32_t lp  = static_cast<std::uint32_t>(pos) >> args.paged.page_shift;
    const std::uint32_t tip = static_cast<std::uint32_t>(pos) & args.paged.page_mask;
    const std::uint64_t poff =
        resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, lp);
    if (poff == context::kInvalidByteOffset) { return; }

    std::uint8_t* page_ptr = args.paged.arena_base + poff;
    const std::int64_t in_off =
        ((static_cast<std::int64_t>(b) * args.width + tok) * args.geom.kv_heads + kv_head) * D;
    constexpr auto kq = (Codec == common::KvCodecKind::Int8G64)
                            ? context::KvQuantFormat::Int8Group64F16
                            : ((Codec == common::KvCodecKind::Fp8G128 ||
                                Codec == common::KvCodecKind::K8V4)
                                   ? context::KvQuantFormat::Fp8Group128Ue8m0
                                   : (Codec == common::KvCodecKind::Nvfp4G16
                                          ? context::KvQuantFormat::Nvfp4Group16Ue4m3
                                          : context::KvQuantFormat::None));
    constexpr auto vq = (Codec == common::KvCodecKind::Int8G64)
                            ? context::KvQuantFormat::Int8Group64F16
                            : (Codec == common::KvCodecKind::Fp8G128
                                   ? context::KvQuantFormat::Fp8Group128Ue8m0
                                   : ((Codec == common::KvCodecKind::Nvfp4G16 ||
                                       Codec == common::KvCodecKind::K8V4)
                                          ? context::KvQuantFormat::Nvfp4Group16Ue4m3
                                          : context::KvQuantFormat::None));
    constexpr bool v_f16 = (Codec == common::KvCodecKind::Bf16F16);
    kv_write_plane_warp(args.k_in + in_off, page_ptr, args.paged.k_data_off, args.paged.k_scale_off,
                        kq, false, args.mod.hadamard_k, D, kv_head, tip, args.paged.block_tokens,
                        lane);
    kv_write_plane_warp(args.v_in + in_off, page_ptr, args.paged.v_data_off, args.paged.v_scale_off,
                        vq, v_f16, args.mod.hadamard_v, D, kv_head, tip, args.paged.block_tokens,
                        lane);
}

template <common::KvCodecKind Codec, int D>
struct GroupedRawSmemLayout {
    static constexpr bool kIsQuant =
        (Codec != common::KvCodecKind::Bf16F16 && Codec != common::KvCodecKind::Bf16Bf16);
    static constexpr int kKRowBytes =
        (Codec == common::KvCodecKind::Nvfp4G16) ? (D / 2) : (kIsQuant ? D : D * 2);
    static constexpr int kVRowBytes =
        (Codec == common::KvCodecKind::Nvfp4G16 || Codec == common::KvCodecKind::K8V4)
            ? (D / 2)
            : (kIsQuant ? D : D * 2);
    static constexpr int kKScaleRowBytes =
        (Codec == common::KvCodecKind::Int8G64)
            ? ((D / 64) * 2)
            : ((Codec == common::KvCodecKind::Fp8G128 || Codec == common::KvCodecKind::K8V4)
                   ? (D / 128)
                   : ((Codec == common::KvCodecKind::Nvfp4G16) ? (D / 16) : 0));
    static constexpr int kVScaleRowBytes =
        (Codec == common::KvCodecKind::Int8G64)
            ? ((D / 64) * 2)
            : ((Codec == common::KvCodecKind::Fp8G128)
                   ? (D / 128)
                   : ((Codec == common::KvCodecKind::Nvfp4G16 || Codec == common::KvCodecKind::K8V4)
                          ? (D / 16)
                          : 0));
};

// 100% non-blocking cp.async.cg raw KV + scale staging (ZERO synchronous DRAM stalls!).
template <common::KvCodecKind Codec, int D, int Bc, int Threads, bool IsValue, bool PagedSwa>
__device__ __forceinline__ void stage_raw_kv_tile_async(
    std::uint8_t* __restrict__ raw_dst, std::uint8_t* __restrict__ sc_dst,
    std::uint16_t* __restrict__ direct_f16_dst, const PagedKvDeviceDesc& paged,
    std::int32_t table_row, int kv_head, int tile_k0, int p_last, int tid) {
    using Lay                = GroupedRawSmemLayout<Codec, D>;
    constexpr int RowB       = IsValue ? Lay::kVRowBytes : Lay::kKRowBytes;
    constexpr int ScRowB     = IsValue ? Lay::kVScaleRowBytes : Lay::kKScaleRowBytes;
    constexpr int VecsPerRow = RowB / 16;
    const int vcnt           = max(0, min(p_last + 1, tile_k0 + Bc) - tile_k0);
    const std::uint32_t p0   = static_cast<std::uint32_t>(tile_k0) >> paged.page_shift;
    const std::uint32_t p_last_tile =
        vcnt > 0 ? (static_cast<std::uint32_t>(tile_k0 + vcnt - 1) >> paged.page_shift) : p0;
    const std::uint64_t poff0 = resolve_local_page_offset<false, PagedSwa>(paged, table_row, p0);
    const std::uint64_t poff1 =
        (p_last_tile > p0)
            ? resolve_local_page_offset<false, PagedSwa>(paged, table_row, p0 + 1U)
            : poff0;
    const std::uint64_t poff2 =
        (p_last_tile > p0 + 1U)
            ? resolve_local_page_offset<false, PagedSwa>(paged, table_row, p0 + 2U)
            : poff1;

    const std::size_t data_off  = IsValue ? paged.v_data_off : paged.k_data_off;
    const std::size_t scale_off = IsValue ? paged.v_scale_off : paged.k_scale_off;
    const bool single_page      = (p_last_tile == p0);
    const std::uint32_t tip0    = static_cast<std::uint32_t>(tile_k0) & paged.page_mask;

    if (single_page) {
        // Fast single-page path (99%+ of tiles!): zero per-row page lookup!
        const std::size_t srow0 = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip0;
        const std::uint8_t* page_data = paged.arena_base + poff0 + data_off + srow0 * RowB;
        for (int chunk = tid; chunk < Bc * VecsPerRow; chunk += Threads) {
            const int r   = chunk / VecsPerRow;
            const int v   = chunk - r * VecsPerRow;
            const bool ok = r < vcnt;
            const std::uint8_t* src = page_data + (ok ? r : 0) * RowB + v * 16;
            if constexpr (!Lay::kIsQuant) {
                const int d = v * 8;
                common::cp_async_zfill<16, Cache::cg>(
                    &direct_f16_dst[r * D + common::swizzle_xor_64(r, d)], src, ok ? 16 : 0);
            } else {
                common::cp_async_zfill<16, Cache::cg>(raw_dst + r * RowB + v * 16, src,
                                                      ok ? 16 : 0);
            }
        }
        if constexpr (Lay::kIsQuant && ScRowB > 0) {
            const std::uint8_t* page_sc = paged.arena_base + poff0 + scale_off + srow0 * ScRowB;
            constexpr int TotalScBytes  = Bc * ScRowB;
            constexpr int ScChunks16    = TotalScBytes / 16;
            if constexpr (ScChunks16 > 0 && (TotalScBytes % 16) == 0) {
                // 100% coalesced 128-bit cp.async.cg for scales when aligned to 16B!
                const bool aligned16 = ((srow0 * ScRowB) & 15U) == 0U;
                if (aligned16) {
                    const int valid_bytes = vcnt * ScRowB;
                    for (int c = tid; c < ScChunks16; c += Threads) {
                        const int boff = c * 16;
                        const int src_b = max(0, min(16, valid_bytes - boff));
                        common::cp_async_zfill<16, Cache::cg>(sc_dst + boff, page_sc + boff, src_b);
                    }
                } else {
                    for (int r = tid; r < Bc; r += Threads) {
                        const bool ok = r < vcnt;
                        if constexpr (ScRowB == 16) {
                            common::cp_async_zfill<16, Cache::cg>(sc_dst + r * 16,
                                                                  page_sc + (ok ? r : 0) * 16,
                                                                  ok ? 16 : 0);
                        } else if constexpr (ScRowB == 8) {
                            common::cp_async_zfill<8, Cache::ca>(sc_dst + r * 8,
                                                                 page_sc + (ok ? r : 0) * 8,
                                                                 ok ? 8 : 0);
                        } else if constexpr (ScRowB == 2) {
                            *reinterpret_cast<std::uint16_t*>(sc_dst + r * 2) =
                                ok ? __ldg(reinterpret_cast<const std::uint16_t*>(page_sc + r * 2))
                                   : std::uint16_t{0};
                        } else {
                            sc_dst[r] = ok ? __ldg(page_sc + r) : std::uint8_t{0};
                        }
                    }
                }
            }
        }
    } else {
        // Multi-page straddling tile (unaligned SWA window boundary or block_tokens < Bc)
        for (int chunk = tid; chunk < Bc * VecsPerRow; chunk += Threads) {
            const int r   = chunk / VecsPerRow;
            const int v   = chunk - r * VecsPerRow;
            const bool ok = r < vcnt;
            const int kp  = ok ? (tile_k0 + r) : tile_k0;
            const std::uint32_t lp  = static_cast<std::uint32_t>(kp) >> paged.page_shift;
            const std::uint32_t tip = static_cast<std::uint32_t>(kp) & paged.page_mask;
            const std::uint64_t poff = (lp == p0) ? poff0 : ((lp == p0 + 1U) ? poff1 : poff2);
            const std::size_t srow   = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
            const std::uint8_t* src  = paged.arena_base + poff + data_off + srow * RowB + v * 16;
            if constexpr (!Lay::kIsQuant) {
                const int d = v * 8;
                common::cp_async_zfill<16, Cache::cg>(
                    &direct_f16_dst[r * D + common::swizzle_xor_64(r, d)], src, ok ? 16 : 0);
            } else {
                common::cp_async_zfill<16, Cache::cg>(raw_dst + r * RowB + v * 16, src,
                                                      ok ? 16 : 0);
            }
        }
        if constexpr (Lay::kIsQuant && ScRowB > 0) {
            for (int r = tid; r < Bc; r += Threads) {
                const bool ok           = r < vcnt;
                const int kp            = ok ? (tile_k0 + r) : tile_k0;
                const std::uint32_t lp  = static_cast<std::uint32_t>(kp) >> paged.page_shift;
                const std::uint32_t tip = static_cast<std::uint32_t>(kp) & paged.page_mask;
                const std::uint64_t poff = (lp == p0) ? poff0 : ((lp == p0 + 1U) ? poff1 : poff2);
                const std::size_t srow   = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
                const std::uint8_t* src  = paged.arena_base + poff + scale_off + srow * ScRowB;
                if constexpr (ScRowB == 16) {
                    common::cp_async_zfill<16, Cache::cg>(sc_dst + r * 16, src, ok ? 16 : 0);
                } else if constexpr (ScRowB == 8) {
                    common::cp_async_zfill<8, Cache::ca>(sc_dst + r * 8, src, ok ? 8 : 0);
                } else if constexpr (ScRowB == 2) {
                    *reinterpret_cast<std::uint16_t*>(sc_dst + r * 2) =
                        ok ? __ldg(reinterpret_cast<const std::uint16_t*>(src)) : std::uint16_t{0};
                } else {
                    sc_dst[r] = ok ? __ldg(src) : std::uint8_t{0};
                }
            }
        }
    }
    common::cp_commit();
}

template <common::KvCodecKind Codec, int D, int Bc, int Threads, bool IsValue>
__device__ __forceinline__ void dequant_raw_smem_to_f16(
    const std::uint8_t* __restrict__ raw_src, const std::uint8_t* __restrict__ sc_src,
    std::uint16_t* __restrict__ f16_dst, int tid) {
    using Lay = GroupedRawSmemLayout<Codec, D>;
    if constexpr (!Lay::kIsQuant) { return; }

    constexpr bool IsNvfp4 =
        (Codec == common::KvCodecKind::Nvfp4G16 || (Codec == common::KvCodecKind::K8V4 && IsValue));
    constexpr bool IsFp8 =
        (Codec == common::KvCodecKind::Fp8G128 || (Codec == common::KvCodecKind::K8V4 && !IsValue));

    if constexpr (IsNvfp4) {
        constexpr int GroupsPerRow = D / 16;
        for (int g = tid; g < Bc * GroupsPerRow; g += Threads) {
            const int r  = g / GroupsPerRow;
            const int gr = g - r * GroupsPerRow;
            const int d0 = gr * 16;
            const auto v = common::nvfp4_dequant_f16x16(raw_src + r * (D / 2) + gr * 8,
                                                        sc_src[r * GroupsPerRow + gr]);
            common::store_vec(&f16_dst[r * D + common::swizzle_xor_64(r, d0)], v.lo);
            common::store_vec(&f16_dst[r * D + common::swizzle_xor_64(r, d0 + 8)], v.hi);
        }
    } else if constexpr (IsFp8) {
        constexpr int VecsPerRow = D / 8;
        constexpr int ScPerRow   = D / 128;
        for (int c = tid; c < Bc * VecsPerRow; c += Threads) {
            const int r           = c / VecsPerRow;
            const int d0          = (c - r * VecsPerRow) * 8;
            const std::uint8_t sc = sc_src[r * ScPerRow + (d0 >> 7)];
            int4 out_v;
            if (__builtin_expect(sc >= 113U && sc <= 142U, 1)) {
                const __half h = __ushort_as_half(static_cast<unsigned short>((int(sc) - 112) << 10));
                out_v          = common::fp8_dequant_f16x8_scaled(raw_src + r * D + d0, h);
            } else {
                out_v = common::fp8_dequant_f16x8(raw_src + r * D + d0, sc);
            }
            common::store_vec(&f16_dst[r * D + common::swizzle_xor_64(r, d0)], out_v);
        }
    } else { // Int8G64
        constexpr int VecsPerRow = D / 8;
        constexpr int ScPerRow   = D / 64;
        const auto* sc_h         = reinterpret_cast<const __half*>(sc_src);
        for (int c = tid; c < Bc * VecsPerRow; c += Threads) {
            const int r     = c / VecsPerRow;
            const int d0    = (c - r * VecsPerRow) * 8;
            const __half sc = sc_h[r * ScPerRow + (d0 >> 6)];
            common::store_vec(&f16_dst[r * D + common::swizzle_xor_64(r, d0)],
                              common::int8_dequant_f16x8(
                                  reinterpret_cast<const std::int8_t*>(raw_src) + r * D + d0, sc));
        }
    }
}

// High-throughput SM12x Persistent Split-KV GroupedMMA Causal Attention Kernel.
// - DWarps == 2 (for D=256 Quantized Decode Br=16): 4 warps = 128 threads, each warp owns half of D
//   for PV -> HALF accumulator registers, 2x dequant throughput, 2 CTAs/SM = 8 warps/SM!
// - Br == 128 (8 warps = 256 threads): single-pass KV read for verify W=11..21 (zero 2x DRAM cliff!).
template <common::KvCodecKind Codec, int D, int GroupSize, int Br, int Bc, int KVWarps, int DWarps,
          bool PagedSwa, bool InlineAppend>
__launch_bounds__((Br / 16) * KVWarps * DWarps * 32, (Br == 128 ? 1 : 2)) __global__
    void causal_grouped_mma_kernel(CausalBatchedLaunchArgs args, int q_tiles_per_head) {
    static_assert(D == 128 || D == 256);
    static_assert(Br == 16 || Br == 32 || Br == 64 || Br == 128);
    static_assert(Bc == 32);
    static_assert(KVWarps == 1 || KVWarps == 2);
    static_assert(DWarps == 1 || (DWarps == 2 && D == 256 && Br == 16));
    constexpr int QWarps      = Br / 16;
    constexpr int Warps       = QWarps * KVWarps * DWarps;
    constexpr int Threads     = Warps * 32;
    constexpr int KeysPerWarp = Bc / KVWarps; // 16 or 32
    constexpr int QKNt        = KeysPerWarp / 8;
    constexpr int QKKs        = D / 16;
    constexpr int PVCols      = D / DWarps;   // 128 or 256
    constexpr int PVNt        = PVCols / 8;   // 16 or 32
    constexpr int PVKs        = KeysPerWarp / 16;
    constexpr int RowBytes    = D * 2;
    constexpr bool UseF16Mma  = (Codec != common::KvCodecKind::Bf16F16 &&
                                 Codec != common::KvCodecKind::Bf16Bf16);
    constexpr bool ValueIsF16 = (Codec != common::KvCodecKind::Bf16Bf16);
    constexpr unsigned kFull  = 0xffffffffU;
    using Lay                 = GroupedRawSmemLayout<Codec, D>;

    const int worker_id = static_cast<int>(blockIdx.x);
    const int y_id      = static_cast<int>(blockIdx.y);
    const int kv_head   = y_id / q_tiles_per_head;
    const int q_tile    = y_id - kv_head * q_tiles_per_head;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int q_warp    = warp / (KVWarps * DWarps);
    const int rem_w     = warp - q_warp * (KVWarps * DWarps);
    const int kv_warp   = rem_w % KVWarps;
    const int d_warp    = rem_w / KVWarps;
    const int pv_n0     = d_warp * PVNt;

    __shared__ DeviceSplitPoolSmem pool_smem;
    common::SequenceSplitSlice slice{};
    if (!args.split.uses_partials) {
        if (worker_id >= args.batch) { return; }
        slice.batch        = worker_id;
        slice.local_split  = 0;
        slice.num_splits   = 1;
        slice.partial_base = worker_id;
        slice.tile_begin   = 0;
        slice.tile_end     = causal_seq_visible_tiles(args, worker_id);
    } else {
        populate_split_pool_smem(pool_smem, args.split, args.batch, tid,
                                 [&](int b) { return causal_seq_visible_tiles(args, b); });
        slice = common::resolve_pool_worker(pool_smem.tiles, pool_smem.splits, pool_smem.offsets,
                                            args.batch, worker_id);
        if (slice.batch < 0) {
            ninfer::pdl::trigger_dependents();
            return;
        }
    }

    const int b         = slice.batch;
    const int valid     = causal_seq_valid(args, b);
    const int width     = args.width;
    const int q_heads   = args.geom.query_heads;
    const int row_count = width * GroupSize;
    const int row_base  = q_tile * Br;

    const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * width * q_heads * D;
    const __nv_bfloat16* q_ptr     = args.q + q_batch_off;
    __nv_bfloat16* out_ptr         = args.out + q_batch_off;
    float* lse_ptr =
        args.mod.lse_out != nullptr
            ? (args.mod.lse_out + static_cast<std::int64_t>(b) * width * q_heads)
            : nullptr;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = warp; r < Br; r += Warps) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok = gr / GroupSize;
                const int qh  = kv_head * GroupSize + (gr - tok * GroupSize);
                __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const std::int32_t* bpos = args.pos + static_cast<std::int64_t>(b) * width;
    const int p_first        = bpos[0];
    const int p_last         = bpos[valid - 1];
    const int k_begin =
        (args.mod.sliding_window > 0U && p_first + 1 > static_cast<int>(args.mod.sliding_window))
            ? (p_first + 1 - static_cast<int>(args.mod.sliding_window))
            : 0;
    const int total_vis          = (p_last + 1) - k_begin;
    const int total_tiles        = (total_vis + Bc - 1) / Bc;
    const int t0                 = slice.tile_begin;
    const int t1                 = min(slice.tile_end, total_tiles);
    const std::int32_t table_row = args.tbl_rows[b];

    if constexpr (InlineAppend) {
        const int split_k0 = k_begin + t0 * Bc;
        const int split_k1 = (slice.local_split + 1 == slice.num_splits)
                                 ? (p_last + 1)
                                 : min(p_last + 1, k_begin + t1 * Bc);
        for (int tok = warp; tok < valid; tok += Warps) {
            const int pos = bpos[tok];
            if (pos >= split_k0 && pos < split_k1) {
                inline_append_row_warp<Codec, D, PagedSwa>(args, b, tok, kv_head, table_row, pos,
                                                           lane);
            }
        }
        __syncthreads();
    }

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    std::uint16_t* k_s = reinterpret_cast<std::uint16_t*>(smem_raw);
    std::uint16_t* v_s = Lay::kIsQuant ? k_s : (k_s + Bc * D);
    constexpr std::size_t kBaseBytes =
        (Lay::kIsQuant ? 1U : 2U) * static_cast<std::size_t>(Bc) * D * 2;
    std::uint8_t* raw_k = smem_raw + kBaseBytes;
    std::uint8_t* raw_v = raw_k + Bc * Lay::kKRowBytes;
    std::uint8_t* sc_k  = raw_v + Bc * Lay::kVRowBytes;
    std::uint8_t* sc_v  = sc_k + ((Bc * Lay::kKScaleRowBytes + 15) & ~15);

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int warp_r0  = q_warp * 16;

    // 1. Stage Q into smem_raw (in 64-row waves when Br==128 so SMEM stays <= 32 KiB!) -> af_q
    unsigned af_q[QKKs][4];
    constexpr int QStageRows = (Br > 64) ? 64 : Br;
    constexpr int QPasses    = Br / QStageRows; // 1 or 2
    for (int qp = 0; qp < QPasses; ++qp) {
        const int r_off = qp * QStageRows;
        for (int r = warp; r < QStageRows; r += Warps) {
            const int gr    = row_base + r_off + r;
            const int tok   = gr < row_count ? (gr / GroupSize) : width;
            const int qh    = gr < row_count ? (kv_head * GroupSize + (gr - tok * GroupSize)) : 0;
            const bool live = (gr < row_count) && (tok < valid);
            if constexpr (D == 256) {
                float vals[8];
                if (live) {
                    const __nv_bfloat16* src =
                        q_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + lane * 8;
                    const uint4 raw = common::load_vec<uint4>(src);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
                    vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
                    if (args.mod.hadamard_k) { hadamard_d256_warp_contiguous(vals, lane); }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0F; }
                }
                const int d        = lane * 8;
                std::uint16_t* dst = &k_s[r * D + common::swizzle_xor_64(r, d)];
                if constexpr (UseF16Mma) {
                    common::store_vec(dst, make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                                      common::pack_f16x2(vals[2], vals[3]),
                                                      common::pack_f16x2(vals[4], vals[5]),
                                                      common::pack_f16x2(vals[6], vals[7])));
                } else {
                    common::store_vec(dst, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                      common::pack_bf16x2(vals[2], vals[3]),
                                                      common::pack_bf16x2(vals[4], vals[5]),
                                                      common::pack_bf16x2(vals[6], vals[7])));
                }
            } else {
                for (int c = lane; c < D / 8; c += 32) {
                    const int d        = c * 8;
                    std::uint16_t* dst = &k_s[r * D + common::swizzle_xor_64(r, d)];
                    if (live) {
                        const __nv_bfloat16* src =
                            q_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + d;
                        if constexpr (UseF16Mma) {
                            common::store_vec(dst, bf16x8_to_f16x8(common::load_vec<int4>(src)));
                        } else {
                            common::store_vec(dst, common::load_vec<int4>(src));
                        }
                    } else {
                        common::store_vec(dst, make_int4(0, 0, 0, 0));
                    }
                }
            }
        }
        __syncthreads();
        if (warp_r0 >= r_off && warp_r0 < r_off + QStageRows) {
            const int local_r = (warp_r0 - r_off) + a_rowoff;
#pragma unroll
            for (int ks = 0; ks < QKKs; ++ks) {
                const int col = ks * 16 + a_coloff;
                common::ldmatrix_x4(
                    af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3],
                    common::smem_addr(&k_s[local_r * D + common::swizzle_xor_64(local_r, col)]));
            }
        }
        __syncthreads();
    }

    const int row0   = warp_r0 + gid;
    const int row1   = row0 + 8;
    const int gr0    = row_base + row0;
    const int gr1    = row_base + row1;
    const int tok0   = gr0 < row_count ? (gr0 / GroupSize) : width;
    const int tok1   = gr1 < row_count ? (gr1 / GroupSize) : width;
    const bool live0 = (gr0 < row_count) && (tok0 < valid);
    const bool live1 = (gr1 < row_count) && (tok1 < valid);
    const int qpos0  = live0 ? bpos[tok0] : -1;
    const int qpos1  = live1 ? bpos[tok1] : -1;
    const int qmin0  = (live0 && args.mod.sliding_window > 0U &&
                        qpos0 + 1 > static_cast<int>(args.mod.sliding_window))
                           ? (qpos0 + 1 - static_cast<int>(args.mod.sliding_window))
                           : 0;
    const int qmin1  = (live1 && args.mod.sliding_window > 0U &&
                        qpos1 + 1 > static_cast<int>(args.mod.sliding_window))
                           ? (qpos1 + 1 - static_cast<int>(args.mod.sliding_window))
                           : 0;

    const unsigned k_sbase = common::smem_addr(k_s + kv_warp * KeysPerWarp * D);
    const unsigned k_lane_base = k_sbase + static_cast<unsigned>(b_rin * RowBytes) +
                                 static_cast<unsigned>((lane >> 4) * 8 * RowBytes);
    const unsigned k_as    = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r     = static_cast<unsigned>(b_rin << 4);
    const unsigned v_sbase = common::smem_addr(v_s + kv_warp * KeysPerWarp * D);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                 static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as    = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r     = static_cast<unsigned>(b_rin << 4);

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;
    const float scale_l2 = args.mod.scale * common::kLog2E;

    if (t0 < t1) {
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
            raw_k, sc_k, k_s, args.paged, table_row, kv_head, k_begin + t0 * Bc, p_last, tid);
    }

    for (int tile_idx = t0; tile_idx < t1; ++tile_idx) {
        const int tile_k0 = k_begin + tile_idx * Bc;

        common::cp_wait<0>();
        __syncthreads();
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, true, PagedSwa>(
            raw_v, sc_v, v_s, args.paged, table_row, kv_head, tile_k0, p_last, tid);

        if constexpr (Lay::kIsQuant) {
            dequant_raw_smem_to_f16<Codec, D, Bc, Threads, false>(raw_k, sc_k, k_s, tid);
            __syncthreads();
        }

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
#pragma unroll
        for (int ks = 0; ks < QKKs; ++ks) {
            const unsigned ck = static_cast<unsigned>(ks << 5);
            unsigned bf[QKNt][2];
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                common::ldmatrix_x4(
                    bf[nt2][0], bf[nt2][1], bf[nt2 + 1][0], bf[nt2 + 1][1],
                    common::swizzle_xor_address(
                        k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes), ck, k_as, k_r));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                if constexpr (UseF16Mma) {
                    common::mma_f16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                    af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3], bf[nt][0],
                                    bf[nt][1]);
                } else {
                    common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                     af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3], bf[nt][0],
                                     bf[nt][1]);
                }
            }
        }

        common::cp_wait<0>();
        __syncthreads();
        if (tile_idx + 1 < t1) {
            stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
                raw_k, sc_k, k_s, args.paged, table_row, kv_head, k_begin + (tile_idx + 1) * Bc,
                p_last, tid);
        }

        if constexpr (Lay::kIsQuant) {
            dequant_raw_smem_to_f16<Codec, D, Bc, Threads, true>(raw_v, sc_v, v_s, tid);
            __syncthreads();
        }

        const int warp_k0 = tile_k0 + kv_warp * KeysPerWarp;
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int ka    = warp_k0 + nt * 8 + lid * 2;
            const int kb    = ka + 1;
            const bool ok00 = live0 && (ka >= qmin0 && ka <= qpos0);
            const bool ok01 = live0 && (kb >= qmin0 && kb <= qpos0);
            const bool ok10 = live1 && (ka >= qmin1 && ka <= qpos1);
            const bool ok11 = live1 && (kb >= qmin1 && kb <= qpos1);
            score[nt][0] = ok00 ? score[nt][0] : -CUDART_INF_F;
            score[nt][1] = ok01 ? score[nt][1] : -CUDART_INF_F;
            score[nt][2] = ok10 ? score[nt][2] : -CUDART_INF_F;
            score[nt][3] = ok11 ? score[nt][3] : -CUDART_INF_F;
            bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = common::warp_max<4>(bm0, kFull);
        bm1 = common::warp_max<4>(bm1, kFull);

        const float next_m0 = fmaxf(m0, bm0);
        const float next_m1 = fmaxf(m1, bm1);
        const float nm0_l2  = isfinite(next_m0) ? (next_m0 * scale_l2) : 0.0F;
        const float nm1_l2  = isfinite(next_m1) ? (next_m1 * scale_l2) : 0.0F;
        const float alpha0  = (isfinite(m0) && isfinite(next_m0))
                                  ? common::exp2_approx(__fmaf_rn(m0, scale_l2, -nm0_l2))
                                  : 0.0F;
        const float alpha1  = (isfinite(m1) && isfinite(next_m1))
                                  ? common::exp2_approx(__fmaf_rn(m1, scale_l2, -nm1_l2))
                                  : 0.0F;

        unsigned p_frag[PVKs][4];
        float bsum0 = 0.0F, bsum1 = 0.0F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = isfinite(score[nt][0])
                                  ? common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_l2))
                                  : 0.0F;
            const float p01 = isfinite(score[nt][1])
                                  ? common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_l2))
                                  : 0.0F;
            const float p10 = isfinite(score[nt][2])
                                  ? common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_l2))
                                  : 0.0F;
            const float p11 = isfinite(score[nt][3])
                                  ? common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_l2))
                                  : 0.0F;
            bsum0 += p00 + p01;
            bsum1 += p10 + p11;
            const int pk = nt >> 1;
            if constexpr (ValueIsF16) {
                p_frag[pk][(nt & 1) * 2]     = common::pack_f16x2(p00, p01);
                p_frag[pk][(nt & 1) * 2 + 1] = common::pack_f16x2(p10, p11);
            } else {
                p_frag[pk][(nt & 1) * 2]     = common::pack_bf16x2(p00, p01);
                p_frag[pk][(nt & 1) * 2 + 1] = common::pack_bf16x2(p10, p11);
            }
        }
        l0 = __fmaf_rn(l0, alpha0, bsum0);
        l1 = __fmaf_rn(l1, alpha1, bsum1);
        m0 = next_m0;
        m1 = next_m1;

        if (alpha0 != 1.0F) {
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
            }
        }
        if (alpha1 != 1.0F) {
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

#pragma unroll
        for (int ks = 0; ks < PVKs; ++ks) {
            const unsigned v_row_base = v_lane_base + static_cast<unsigned>(ks * 16 * RowBytes);
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                unsigned vb0 = 0, vb1 = 0;
                common::ldmatrix_x2_t(
                    vb0, vb1,
                    common::swizzle_xor_address(v_row_base, static_cast<unsigned>((pv_n0 + n) * 16),
                                                v_as, v_r));
                if constexpr (ValueIsF16) {
                    common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p_frag[ks][0],
                                    p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                } else {
                    common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p_frag[ks][0],
                                     p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                }
            }
        }
        __syncthreads();
    }

    m0 = isfinite(m0) ? (m0 * args.mod.scale) : -CUDART_INF_F;
    m1 = isfinite(m1) ? (m1 * args.mod.scale) : -CUDART_INF_F;
    l0 = common::warp_sum<4>(l0, kFull);
    l1 = common::warp_sum<4>(l1, kFull);

    if constexpr (KVWarps > 1) {
        float* s_acc = reinterpret_cast<float*>(smem_raw);
        __shared__ float s_m[KVWarps][Br];
        __shared__ float s_l[KVWarps][Br];
        if (lid == 0 && d_warp == 0) {
            s_m[kv_warp][row0] = m0;
            s_m[kv_warp][row1] = m1;
            s_l[kv_warp][row0] = l0;
            s_l[kv_warp][row1] = l1;
        }
        auto dump_kv = [&](int r, int half_idx) {
            float* dst = s_acc + (kv_warp * Br + r) * D + pv_n0 * 8;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const float v0 = (half_idx == 0) ? acc[n][0] : acc[n][2];
                const float v1 = (half_idx == 0) ? acc[n][1] : acc[n][3];
                common::store_vec(dst + n * 8 + lid * 2, make_float2(v0, v1));
            }
        };
        dump_kv(row0, 0);
        dump_kv(row1, 1);
        __syncthreads();

        for (int r = warp; r < Br; r += Warps) {
            const int gr = row_base + r;
            if (gr >= row_count) { break; }
            const int tok              = gr / GroupSize;
            const int qh               = kv_head * GroupSize + (gr - tok * GroupSize);
            const bool live            = tok < valid;
            const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;
            if (!live) {
                if (slice.num_splits == 1) {
                    __nv_bfloat16* dst = out_ptr + row_off * D;
                    for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                    if (lse_ptr != nullptr && lane == 0) { lse_ptr[row_off] = -CUDART_INF_F; }
                }
                continue;
            }
            const float mg  = fmaxf(s_m[0][r], s_m[1][r]);
            const float w0  = (s_l[0][r] > 0.0F && isfinite(s_m[0][r])) ? __expf(s_m[0][r] - mg) : 0.0F;
            const float w1  = (s_l[1][r] > 0.0F && isfinite(s_m[1][r])) ? __expf(s_m[1][r] - mg) : 0.0F;
            const float lg  = w0 * s_l[0][r] + w1 * s_l[1][r];
            const float* a0 = s_acc + r * D;
            const float* a1 = s_acc + (Br + r) * D;

            if (slice.num_splits == 1) {
                const float inv_l  = lg > 0.0F ? (1.0F / lg) : 0.0F;
                __nv_bfloat16* dst = out_ptr + row_off * D;
                if constexpr (D == 256) {
                    float vals[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int d = lane * 8 + i;
                        vals[i]     = (w0 * a0[d] + w1 * a1[d]) * inv_l;
                    }
                    if (args.mod.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
                    common::store_vec(dst + lane * 8,
                                      make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                 common::pack_bf16x2(vals[2], vals[3]),
                                                 common::pack_bf16x2(vals[4], vals[5]),
                                                 common::pack_bf16x2(vals[6], vals[7])));
                } else {
                    for (int d = lane; d < D; d += 32) {
                        dst[d] = __float2bfloat16_rn((w0 * a0[d] + w1 * a1[d]) * inv_l);
                    }
                }
                if (lse_ptr != nullptr && lane == 0) { lse_ptr[row_off] = natural_lse(mg, lg); }
            } else {
                const int slot          = slice.partial_base + slice.local_split;
                const std::int64_t prow = causal_partial_row(slot, tok, qh, width, q_heads);
                float* pdst             = args.partials.acc + prow * D;
                for (int d = lane; d < D; d += 32) { pdst[d] = w0 * a0[d] + w1 * a1[d]; }
                if (lane == 0) {
                    args.partials.m[prow] = mg;
                    args.partials.l[prow] = lg;
                }
            }
        }
    } else {
        // KVWarps == 1, DWarps == 1: each warp owns 16 rows directly!
        if (slice.num_splits == 1 && args.mod.hadamard_v && D == 256) {
            float* s_acc = reinterpret_cast<float*>(smem_raw);
            constexpr int WaveRows = 32;
            for (int wv = 0; wv < Br / WaveRows; ++wv) {
                const int w_lo = wv * 2;
                const int w_hi = w_lo + 2;
                if (warp >= w_lo && warp < w_hi) {
                    const int local_r0 = (warp - w_lo) * 16 + gid;
                    auto dump = [&](int lr, float inv_l, int hidx) {
                        float* dst = s_acc + lr * 256;
#pragma unroll
                        for (int n = 0; n < 32; ++n) {
                            const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                            const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                            common::store_vec(dst + n * 8 + lid * 2, make_float2(v0, v1));
                        }
                    };
                    dump(local_r0, l0 > 0.0F ? (1.0F / l0) : 0.0F, 0);
                    dump(local_r0 + 8, l1 > 0.0F ? (1.0F / l1) : 0.0F, 1);
                }
                __syncthreads();
                for (int lr = warp; lr < WaveRows; lr += Warps) {
                    const int gr = row_base + wv * WaveRows + lr;
                    if (gr >= row_count) { break; }
                    const int tok              = gr / GroupSize;
                    const int qh               = kv_head * GroupSize + (gr - tok * GroupSize);
                    const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;
                    __nv_bfloat16* dst         = out_ptr + row_off * 256;
                    if (tok >= valid) {
                        common::store_vec(dst + lane * 8, make_uint4(0, 0, 0, 0));
                        continue;
                    }
                    const float* src = s_acc + lr * 256 + lane * 8;
                    const float4 lo  = common::load_vec<float4>(src);
                    const float4 hi  = common::load_vec<float4>(src + 4);
                    float vals[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    hadamard_d256_warp_contiguous(vals, lane);
                    common::store_vec(dst + lane * 8,
                                      make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                 common::pack_bf16x2(vals[2], vals[3]),
                                                 common::pack_bf16x2(vals[4], vals[5]),
                                                 common::pack_bf16x2(vals[6], vals[7])));
                }
                __syncthreads();
            }
            if (lse_ptr != nullptr && lid == 0) {
                if (gr0 < row_count) {
                    const int qh0 = kv_head * GroupSize + (gr0 - tok0 * GroupSize);
                    lse_ptr[static_cast<std::int64_t>(tok0) * q_heads + qh0] =
                        live0 ? natural_lse(m0, l0) : -CUDART_INF_F;
                }
                if (gr1 < row_count) {
                    const int qh1 = kv_head * GroupSize + (gr1 - tok1 * GroupSize);
                    lse_ptr[static_cast<std::int64_t>(tok1) * q_heads + qh1] =
                        live1 ? natural_lse(m1, l1) : -CUDART_INF_F;
                }
            }
        } else {
            auto emit_row = [&](int gr, int tok, bool live, float m, float l, int hidx) {
                if (gr >= row_count) { return; }
                const int qh               = kv_head * GroupSize + (gr - tok * GroupSize);
                const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;
                if (slice.num_splits == 1) {
                    __nv_bfloat16* dst = out_ptr + row_off * D;
                    if (!live) {
#pragma unroll
                        for (int n = 0; n < PVNt; ++n) {
                            common::store_vec(dst + n * 8 + lid * 2, static_cast<std::uint32_t>(0));
                        }
                        if (lse_ptr != nullptr && lid == 0) { lse_ptr[row_off] = -CUDART_INF_F; }
                        return;
                    }
                    const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                        const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                        common::store_vec(dst + n * 8 + lid * 2, common::pack_bf16x2(v0, v1));
                    }
                    if (lse_ptr != nullptr && lid == 0) { lse_ptr[row_off] = natural_lse(m, l); }
                } else {
                    if (!live) { return; }
                    const int slot          = slice.partial_base + slice.local_split;
                    const std::int64_t prow = causal_partial_row(slot, tok, qh, width, q_heads);
                    float* pdst             = args.partials.acc + prow * D;
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        const float v0 = (hidx == 0) ? acc[n][0] : acc[n][2];
                        const float v1 = (hidx == 0) ? acc[n][1] : acc[n][3];
                        common::store_vec(pdst + n * 8 + lid * 2, make_float2(v0, v1));
                    }
                    if (lid == 0) {
                        args.partials.m[prow] = m;
                        args.partials.l[prow] = l;
                    }
                }
            };
            emit_row(gr0, tok0, live0, m0, l0, 0);
            emit_row(gr1, tok1, live1, m1, l1, 1);
        }
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
}

template <common::KvCodecKind Codec, int D, int GroupSize>
inline void launch_causal_grouped_for_dg(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int rows = args.width * GroupSize;
    const bool swa = args.paged.swa_blocks > 0U;
    using Lay      = GroupedRawSmemLayout<Codec, D>;

    auto run_sched = [&]<int Br, int Bc, int KVWarps, int DWarps>() {
        const int qtiles         = common::div_up(rows, Br);
        const bool inline_append = (args.k_in != nullptr) && (qtiles == 1);
        if (args.k_in != nullptr && !inline_append) {
            launch_causal_append_batched(args, stream);
        }
        constexpr int Threads      = (Br / 16) * KVWarps * DWarps * 32;
        constexpr std::size_t kv_b = (Lay::kIsQuant ? 1U : 2U) * static_cast<std::size_t>(Bc) * D * 2;
        constexpr std::size_t raw_b =
            Lay::kIsQuant
                ? (static_cast<std::size_t>(Bc) * (Lay::kKRowBytes + Lay::kVRowBytes) +
                   ((Bc * Lay::kKScaleRowBytes + 15) & ~15) +
                   ((Bc * Lay::kVScaleRowBytes + 15) & ~15))
                : 0U;
        constexpr std::size_t q_b  = static_cast<std::size_t>(Br > 64 ? 64 : Br) * D * 2;
        constexpr std::size_t mg_b =
            KVWarps > 1 ? (static_cast<std::size_t>(KVWarps) * Br * D * sizeof(float)) : 0U;
        constexpr std::size_t smem =
            (kv_b + raw_b > q_b ? (kv_b + raw_b > mg_b ? kv_b + raw_b : mg_b)
                                : (q_b > mg_b ? q_b : mg_b));

        const dim3 grid(static_cast<unsigned>(args.split.pool_splits),
                        static_cast<unsigned>(args.geom.kv_heads * qtiles), 1U);
        auto launch_fn = [&]<bool SwaB, bool InlB>() {
            auto* fn =
                causal_grouped_mma_kernel<Codec, D, GroupSize, Br, Bc, KVWarps, DWarps, SwaB, InlB>;
            if constexpr (smem > 48 * 1024) {
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem)));
            }
            fn<<<grid, Threads, smem, stream>>>(args, qtiles);
        };
        if (swa) {
            if (inline_append) { launch_fn.template operator()<true, true>(); }
            else { launch_fn.template operator()<true, false>(); }
        } else {
            if (inline_append) { launch_fn.template operator()<false, true>(); }
            else { launch_fn.template operator()<false, false>(); }
        }
        CUDA_CHECK(cudaGetLastError());
        if (args.split.uses_partials) {
            launch_causal_batched_merge(args, qtiles, Br, false, stream);
        }
    };

    if (rows <= 16) {
        if constexpr (Lay::kIsQuant && D == 256) {
            // 4-warp D-split Quantized Decode (128 threads, half PV regs, 2x dequant, 2 CTAs/SM!)
            run_sched.template operator()<16, 32, 2, 2>();
        } else {
            run_sched.template operator()<16, 32, 2, 1>();
        }
    } else {
        run_sched.template operator()<64, 32, 1, 1>();
    }
}

} // namespace ninfer::ops::sm12x_attn
