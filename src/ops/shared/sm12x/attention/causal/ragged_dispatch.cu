#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/sm12x/attention/causal/grouped_mma.cuh"
#include "ops/shared/sm12x/attention/causal/tiled_mma.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {

struct alignas(16) RaggedTileDesc {
    std::int32_t q_start; // global token index of tile start (< 0 => inert)
    std::int32_t seq_end; // exclusive global token end of this segment
    std::int32_t tbl_row; // L3 table row
    std::int32_t reserved;
};

struct alignas(16) RaggedShortSegDesc {
    std::int32_t q_start;
    std::int32_t seq_len; // 1..16
    std::int32_t tbl_row;
    std::int32_t vis_tiles; // visible KV tiles (Bc=32)
};

struct alignas(16) RaggedPlanHeader {
    std::int32_t num_short;
    std::int32_t num_long_tiles;
    std::int32_t max_short_len;
    std::int32_t reserved;
};

static_assert(sizeof(RaggedTileDesc) == 16);
static_assert(sizeof(RaggedShortSegDesc) == 16);

// Partition ragged segments on GPU into:
//   - short_segs[0..num_short): segments with 1 <= len <= 16 (routed to Split-KV GroupedMMA!)
//   - long_tiles[0..num_long):  Br=64 tiles of segments with len > 16 (routed to 2-stage TiledMMA!)
// If split_short == false (Tier-2 general path), all segments go into long_tiles (tile_rows=16).
__global__ void build_ragged_plan_kernel(
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ positions, int num_seqs, int total_tokens, int long_tile_rows,
    std::uint32_t sliding_window, bool split_short, RaggedPlanHeader* __restrict__ hdr,
    RaggedShortSegDesc* __restrict__ short_segs, int max_short,
    RaggedTileDesc* __restrict__ long_tiles, int max_long) {
    __shared__ int s_short;
    __shared__ int s_long;
    __shared__ int s_max_slen;
    if (threadIdx.x == 0) {
        s_short    = 0;
        s_long     = 0;
        s_max_slen = 0;
    }
    for (int t = static_cast<int>(threadIdx.x); t < max_long; t += static_cast<int>(blockDim.x)) {
        long_tiles[t] = {-1, 0, 0, 0};
    }
    __syncthreads();

    for (int s = static_cast<int>(threadIdx.x); s < num_seqs; s += static_cast<int>(blockDim.x)) {
        const int begin = cu_seqlens[s];
        const int end   = cu_seqlens[s + 1];
        if (begin < 0 || end <= begin || end > total_tokens) { continue; }
        const int len = end - begin;
        const int tr  = table_rows[s];
        if (split_short && len <= 16 && s < max_short) {
            const int p0 = positions[begin];
            const int p1 = positions[end - 1];
            const int kb = (sliding_window > 0U && p0 + 1 > static_cast<int>(sliding_window))
                               ? (p0 + 1 - static_cast<int>(sliding_window))
                               : 0;
            const int vt   = max(0, (p1 + 1) - kb + 31) / 32;
            const int slot = atomicAdd(&s_short, 1);
            if (slot < max_short) { short_segs[slot] = {begin, len, tr, vt}; }
            atomicMax(&s_max_slen, len);
        } else {
            const int nt   = (len + long_tile_rows - 1) / long_tile_rows;
            const int base = atomicAdd(&s_long, nt);
            for (int i = 0; i < nt && (base + i) < max_long; ++i) {
                long_tiles[base + i] = {begin + i * long_tile_rows, end, tr, 0};
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        hdr->num_short      = min(s_short, max_short);
        hdr->num_long_tiles = min(s_long, max_long);
        hdr->max_short_len  = s_max_slen;
        hdr->reserved       = 0;
    }
}

// Persistent Split-KV Ragged GroupedMMA Kernel for short/decode/verify segments (len <= 16)!
// Solves skewed ragged batches (e.g. 1x64K + 15x512, multi-verify) with makespan-optimal Split-KV
// pool + 100% cp.async.cg 2-stage K/V overlap + GQA packing!
template <common::KvCodecKind Codec, int D, int GroupSize, bool PagedSwa>
__launch_bounds__(128, 1) __global__ void causal_ragged_short_grouped_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions,
    const RaggedPlanHeader* __restrict__ hdr, const RaggedShortSegDesc* __restrict__ short_segs,
    int q_heads, int kv_heads, int max_short_w, common::PersistentSplitConfig split_cfg,
    PagedKvDeviceDesc paged, DeviceMathModifiers mod, CausalPartialView partials,
    __nv_bfloat16* __restrict__ out) {
    constexpr int Br         = 64;
    constexpr int Bc         = 32;
    constexpr int Warps      = 4;
    constexpr int Threads    = 128;
    constexpr int QKNt       = Bc / 8;  // 4
    constexpr int QKKs       = D / 16;  // 8 or 16
    constexpr int PVNt       = D / 8;   // 16 or 32
    constexpr int PVKs       = Bc / 16; // 2
    constexpr int RowBytes   = D * 2;
    constexpr bool UseF16Mma = (Codec != common::KvCodecKind::Bf16F16 &&
                                Codec != common::KvCodecKind::Bf16Bf16);
    constexpr bool ValueIsF16 = (Codec != common::KvCodecKind::Bf16Bf16);
    constexpr unsigned kFull  = 0xffffffffU;
    using Lay                 = GroupedRawSmemLayout<Codec, D>;

    const int n_short = hdr->num_short;
    if (n_short <= 0) {
        if (split_cfg.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const int worker_id = static_cast<int>(blockIdx.x);
    const int y_id      = static_cast<int>(blockIdx.y);
    const int q_tiles   = max(1, (hdr->max_short_len * GroupSize + Br - 1) / Br);
    const int kv_head   = y_id / q_tiles;
    const int q_tile    = y_id - kv_head * q_tiles;
    if (kv_head >= kv_heads) {
        if (split_cfg.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ DeviceSplitPoolSmem pool_smem;
    populate_split_pool_smem(pool_smem, split_cfg, n_short, tid,
                             [&](int idx) { return short_segs[idx].vis_tiles; });
    const auto slice = common::resolve_pool_worker(pool_smem.tiles, pool_smem.splits,
                                                   pool_smem.offsets, n_short, worker_id);
    if (slice.batch < 0) {
        if (split_cfg.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const RaggedShortSegDesc seg = short_segs[slice.batch];
    const int row_count          = seg.seq_len * GroupSize;
    const int row_base           = q_tile * Br;
    if (row_base >= row_count) {
        if (split_cfg.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const std::int32_t* bpos = positions + seg.q_start;
    const int p_first        = bpos[0];
    const int p_last         = bpos[seg.seq_len - 1];
    const int k_begin =
        (mod.sliding_window > 0U && p_first + 1 > static_cast<int>(mod.sliding_window))
            ? (p_first + 1 - static_cast<int>(mod.sliding_window))
            : 0;
    const int total_tiles = (p_last + 1 - k_begin + Bc - 1) / Bc;
    const int t0          = slice.tile_begin;
    const int t1          = min(slice.tile_end, total_tiles);

    // SMEM: q_s (Br*D*2 = 32 KiB) + k_s (16 KiB) + v_s (16 KiB) [+ raw_k/raw_v/sc <= 18 KiB] <= 82 KiB!
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    std::uint16_t* q_s  = reinterpret_cast<std::uint16_t*>(smem_raw);
    std::uint16_t* k_s  = q_s + Br * D;
    std::uint16_t* v_s  = Lay::kIsQuant ? k_s : (k_s + Bc * D);
    std::uint8_t* raw_k = reinterpret_cast<std::uint8_t*>(k_s + Bc * D);
    std::uint8_t* raw_v = raw_k + Bc * Lay::kKRowBytes;
    std::uint8_t* sc_k  = raw_v + Bc * Lay::kVRowBytes;
    std::uint8_t* sc_v  = sc_k + ((Bc * Lay::kKScaleRowBytes + 15) & ~15);

    // Stage Q into q_s (resident across key loop -> zero af_q register spill!)
    for (int r = warp; r < Br; r += Warps) {
        const int gr    = row_base + r;
        const bool live = gr < row_count;
        const int tok   = live ? (gr / GroupSize) : 0;
        const int qh    = live ? (kv_head * GroupSize + (gr - tok * GroupSize)) : 0;
        if constexpr (D == 256) {
            float vals[8];
            if (live) {
                const __nv_bfloat16* src =
                    q + (static_cast<std::int64_t>(seg.q_start + tok) * q_heads + qh) * D +
                    lane * 8;
                const uint4 raw = common::load_vec<uint4>(src);
                const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
                vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
                if (mod.hadamard_k) { hadamard_d256_warp_contiguous(vals, lane); }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] = 0.0F; }
            }
            const int d        = lane * 8;
            std::uint16_t* dst = &q_s[r * D + common::swizzle_xor_64(r, d)];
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
                std::uint16_t* dst = &q_s[r * D + common::swizzle_xor_64(r, d)];
                if (live) {
                    const __nv_bfloat16* src =
                        q + (static_cast<std::int64_t>(seg.q_start + tok) * q_heads + qh) * D + d;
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

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int warp_r0  = warp * 16;

    const unsigned q_sbase     = common::smem_addr(q_s);
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>((warp_r0 + a_rowoff) * RowBytes);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    const unsigned k_sbase     = common::smem_addr(k_s);
    const unsigned k_lane_base = k_sbase + static_cast<unsigned>(b_rin * RowBytes) +
                                 static_cast<unsigned>((lane >> 4) * 8 * RowBytes);
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);
    const unsigned v_sbase     = common::smem_addr(v_s);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                 static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>(b_rin << 4);

    const int row0   = warp_r0 + gid;
    const int row1   = row0 + 8;
    const int gr0    = row_base + row0;
    const int gr1    = row_base + row1;
    const bool live0 = gr0 < row_count;
    const bool live1 = gr1 < row_count;
    const int tok0   = live0 ? (gr0 / GroupSize) : 0;
    const int tok1   = live1 ? (gr1 / GroupSize) : 0;
    const int qpos0  = live0 ? bpos[tok0] : -1;
    const int qpos1  = live1 ? bpos[tok1] : -1;
    const int qmin0  = (live0 && mod.sliding_window > 0U &&
                        qpos0 + 1 > static_cast<int>(mod.sliding_window))
                           ? (qpos0 + 1 - static_cast<int>(mod.sliding_window))
                           : 0;
    const int qmin1  = (live1 && mod.sliding_window > 0U &&
                        qpos1 + 1 > static_cast<int>(mod.sliding_window))
                           ? (qpos1 + 1 - static_cast<int>(mod.sliding_window))
                           : 0;

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;
    const float scale_l2 = mod.scale * common::kLog2E;

    if (t0 < t1) {
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
            raw_k, sc_k, k_s, paged, seg.tbl_row, kv_head, k_begin + t0 * Bc, p_last, tid);
    }

    for (int tile_idx = t0; tile_idx < t1; ++tile_idx) {
        const int tile_k0 = k_begin + tile_idx * Bc;
        common::cp_wait<0>();
        __syncthreads();
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, true, PagedSwa>(
            raw_v, sc_v, v_s, paged, seg.tbl_row, kv_head, tile_k0, p_last, tid);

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
            unsigned af0, af1, af2, af3;
            common::ldmatrix_x4(af0, af1, af2, af3,
                                common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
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
                    common::mma_f16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af0,
                                    af1, af2, af3, bf[nt][0], bf[nt][1]);
                } else {
                    common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af0,
                                     af1, af2, af3, bf[nt][0], bf[nt][1]);
                }
            }
        }

        common::cp_wait<0>();
        __syncthreads();
        if (tile_idx + 1 < t1) {
            stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
                raw_k, sc_k, k_s, paged, seg.tbl_row, kv_head, k_begin + (tile_idx + 1) * Bc,
                p_last, tid);
        }

        if constexpr (Lay::kIsQuant) {
            dequant_raw_smem_to_f16<Codec, D, Bc, Threads, true>(raw_v, sc_v, v_s, tid);
            __syncthreads();
        }

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int ka    = tile_k0 + nt * 8 + lid * 2;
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
            for (int n2 = 0; n2 < PVNt; n2 += 2) {
                unsigned vb0 = 0, vb1 = 0, vb2 = 0, vb3 = 0;
                common::ldmatrix_x4_t(
                    vb0, vb1, vb2, vb3,
                    common::swizzle_xor_address(v_row_base, static_cast<unsigned>(n2 * 16), v_as,
                                                v_r));
                if constexpr (ValueIsF16) {
                    common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[ks][0],
                                    p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                    common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2,
                                    vb3);
                } else {
                    common::mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[ks][0],
                                     p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                    common::mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                     p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                                     vb2, vb3);
                }
            }
        }
        __syncthreads();
    }

    m0 = isfinite(m0) ? (m0 * mod.scale) : -CUDART_INF_F;
    m1 = isfinite(m1) ? (m1 * mod.scale) : -CUDART_INF_F;
    l0 = common::warp_sum<4>(l0, kFull);
    l1 = common::warp_sum<4>(l1, kFull);

    if (slice.num_splits == 1 && mod.hadamard_v && D == 256) {
        float* s_acc = reinterpret_cast<float*>(smem_raw); // 64*256*4 = 64 KiB <= smem!
        auto dump = [&](int r, float inv_l, int hidx) {
            float* dst = s_acc + r * 256;
#pragma unroll
            for (int n = 0; n < 32; ++n) {
                const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                common::store_vec(dst + n * 8 + lid * 2, make_float2(v0, v1));
            }
        };
        dump(row0, l0 > 0.0F ? (1.0F / l0) : 0.0F, 0);
        dump(row1, l1 > 0.0F ? (1.0F / l1) : 0.0F, 1);
        __syncthreads();
        for (int r = warp; r < Br; r += Warps) {
            const int gr = row_base + r;
            if (gr >= row_count) { break; }
            const int tok    = gr / GroupSize;
            const int qh     = kv_head * GroupSize + (gr - tok * GroupSize);
            const float* src = s_acc + r * 256 + lane * 8;
            const float4 lo  = common::load_vec<float4>(src);
            const float4 hi  = common::load_vec<float4>(src + 4);
            float vals[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            hadamard_d256_warp_contiguous(vals, lane);
            __nv_bfloat16* dst =
                out + (static_cast<std::int64_t>(seg.q_start + tok) * q_heads + qh) * 256;
            common::store_vec(dst + lane * 8, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                         common::pack_bf16x2(vals[2], vals[3]),
                                                         common::pack_bf16x2(vals[4], vals[5]),
                                                         common::pack_bf16x2(vals[6], vals[7])));
        }
        if (mod.lse_out != nullptr && lid == 0) {
            if (live0) {
                const int qh0 = kv_head * GroupSize + (gr0 - tok0 * GroupSize);
                mod.lse_out[static_cast<std::int64_t>(seg.q_start + tok0) * q_heads + qh0] =
                    natural_lse(m0, l0);
            }
            if (live1) {
                const int qh1 = kv_head * GroupSize + (gr1 - tok1 * GroupSize);
                mod.lse_out[static_cast<std::int64_t>(seg.q_start + tok1) * q_heads + qh1] =
                    natural_lse(m1, l1);
            }
        }
    } else {
        auto emit = [&](int gr, int tok, bool live, float m, float l, int hidx) {
            if (!live) { return; }
            const int qh = kv_head * GroupSize + (gr - tok * GroupSize);
            if (slice.num_splits == 1) {
                const std::int64_t g_row = static_cast<std::int64_t>(seg.q_start + tok) * q_heads + qh;
                __nv_bfloat16* dst       = out + g_row * D;
                const float inv_l        = l > 0.0F ? (1.0F / l) : 0.0F;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                    const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                    common::store_vec(dst + n * 8 + lid * 2, common::pack_bf16x2(v0, v1));
                }
                if (mod.lse_out != nullptr && lid == 0) { mod.lse_out[g_row] = natural_lse(m, l); }
            } else {
                const int slot = slice.partial_base + slice.local_split;
                const std::int64_t prow =
                    causal_partial_row(slot, tok, qh, max_short_w, q_heads);
                float* pdst = partials.acc + prow * D;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const float v0 = (hidx == 0) ? acc[n][0] : acc[n][2];
                    const float v1 = (hidx == 0) ? acc[n][1] : acc[n][3];
                    common::store_vec(pdst + n * 8 + lid * 2, make_float2(v0, v1));
                }
                if (lid == 0) {
                    partials.m[prow] = m;
                    partials.l[prow] = l;
                }
            }
        };
        emit(gr0, tok0, live0, m0, l0, 0);
        emit(gr1, tok1, live1, m1, l1, 1);
    }

    if (split_cfg.uses_partials) { ninfer::pdl::trigger_dependents(); }
}

// Parallel PDL-dependent Merge Kernel for ragged short segments!
// Grid: (q_heads, max_short_seqs * max_short_w, 1), Block: 128 (4 warps split-parallel per row!)
__launch_bounds__(128, 2) __global__ void causal_ragged_short_merge_kernel(
    const RaggedPlanHeader* __restrict__ hdr, const RaggedShortSegDesc* __restrict__ short_segs,
    int D, int q_heads, int max_short_w, common::PersistentSplitConfig split_cfg,
    DeviceMathModifiers mod, CausalPartialView partials, __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps = 4;
    const int n_short    = hdr->num_short;
    if (n_short <= 0) { return; }

    const int qh = static_cast<int>(blockIdx.x);
    const int st = static_cast<int>(blockIdx.y);
    const int s  = st / max_short_w;
    const int t  = st - s * max_short_w;
    if (s >= n_short) { return; }
    const RaggedShortSegDesc seg = short_segs[s];
    if (t >= seg.seq_len) { return; }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ DeviceSplitPoolSmem pool_smem;
    populate_split_pool_smem(pool_smem, split_cfg, n_short, tid,
                             [&](int idx) { return short_segs[idx].vis_tiles; });
    const int num_splits   = pool_smem.splits[s];
    const int partial_base = pool_smem.offsets[s];
    if (num_splits <= 1) { return; }

    ninfer::pdl::wait_for_dependencies();

    float w_m = -CUDART_INF_F;
    for (int sp = warp; sp < num_splits; sp += kWarps) {
        const std::int64_t prow = causal_partial_row(partial_base + sp, t, qh, max_short_w, q_heads);
        w_m                     = fmaxf(w_m, partials.m[prow]);
    }
    __shared__ float s_wm[kWarps];
    __shared__ float s_wl[kWarps];
    __shared__ float s_wacc[kWarps * 256];
    if (lane == 0) { s_wm[warp] = w_m; }
    __syncthreads();
    const float m_global = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));

    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { acc[c] = 0.0F; }
    float l_part = 0.0F;
    for (int sp = warp; sp < num_splits; sp += kWarps) {
        const std::int64_t prow = causal_partial_row(partial_base + sp, t, qh, max_short_w, q_heads);
        const float ms          = partials.m[prow];
        const float ls          = partials.l[prow];
        if (!(ls > 0.0F && isfinite(ms))) { continue; }
        const float w    = __expf(ms - m_global);
        l_part           = fmaf(ls, w, l_part);
        const float* src = partials.acc + prow * D;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            if (d < D) { acc[c] = fmaf(src[d], w, acc[c]); }
        }
    }
    if (lane == 0) { s_wl[warp] = l_part; }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = c * 32 + lane;
        if (d < D) { s_wacc[warp * 256 + d] = acc[c]; }
    }
    __syncthreads();

    const float l_global     = s_wl[0] + s_wl[1] + s_wl[2] + s_wl[3];
    const float inv_l        = l_global > 0.0F ? (1.0F / l_global) : 0.0F;
    const std::int64_t g_row = static_cast<std::int64_t>(seg.q_start + t) * q_heads + qh;
    __nv_bfloat16* dst       = out + g_row * D;

    if (D == 256 && mod.hadamard_v) {
        if (warp == 0) {
            float vals[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane * 8 + i;
                vals[i] =
                    (s_wacc[d] + s_wacc[256 + d] + s_wacc[512 + d] + s_wacc[768 + d]) * inv_l;
            }
            hadamard_d256_warp_contiguous(vals, lane);
            common::store_vec(dst + lane * 8, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                         common::pack_bf16x2(vals[2], vals[3]),
                                                         common::pack_bf16x2(vals[4], vals[5]),
                                                         common::pack_bf16x2(vals[6], vals[7])));
        }
    } else {
        for (int d = tid; d < D; d += 128) {
            const float val =
                (s_wacc[d] + s_wacc[256 + d] + s_wacc[512 + d] + s_wacc[768 + d]) * inv_l;
            dst[d] = __float2bfloat16_rn(val);
        }
    }
    if (mod.lse_out != nullptr && tid == 0) { mod.lse_out[g_row] = natural_lse(m_global, l_global); }
}

// High-throughput 2-stage pipelined SM12x Ragged TiledMMA (Br=64, Bc=64, 4 warps) for long segments!
template <common::KvCodecKind Codec, int D, bool PagedSwa>
__launch_bounds__(128, 1) __global__ void causal_ragged_tiled_mma_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions,
    const RaggedTileDesc* __restrict__ tiles, int q_heads, int kv_heads, PagedKvDeviceDesc paged,
    DeviceMathModifiers mod, __nv_bfloat16* __restrict__ out) {
    constexpr int Br         = 64;
    constexpr int Bc         = 64;
    constexpr int Warps      = 4;
    constexpr int Threads    = 128;
    constexpr int QKNt       = Bc / 8;
    constexpr int QKKs       = D / 16;
    constexpr int PVNt       = D / 8;
    constexpr int PVKs       = Bc / 16;
    constexpr int RowBytes   = D * 2;
    constexpr bool UseF16Mma = (Codec != common::KvCodecKind::Bf16F16 &&
                                Codec != common::KvCodecKind::Bf16Bf16);
    constexpr bool ValueIsF16 = (Codec != common::KvCodecKind::Bf16Bf16);
    constexpr unsigned kFull  = 0xffffffffU;
    using Lay                 = GroupedRawSmemLayout<Codec, D>;

    const RaggedTileDesc td = tiles[blockIdx.x];
    if (td.q_start < 0) { return; }

    const int q_head    = static_cast<int>(blockIdx.y);
    const int kv_head   = q_head / (q_heads / kv_heads);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int q0        = td.q_start;
    const int tile_rows = min(Br, td.seq_end - q0);

    const int p_min = positions[q0];
    const int p_max = positions[q0 + tile_rows - 1];
    const int k_begin =
        (mod.sliding_window > 0U && p_min + 1 > static_cast<int>(mod.sliding_window))
            ? (p_min + 1 - static_cast<int>(mod.sliding_window))
            : 0;
    const int key_blocks = ((p_max + 1) - k_begin + Bc - 1) / Bc;

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    std::uint16_t* q_s  = reinterpret_cast<std::uint16_t*>(smem_raw);
    std::uint16_t* k_s  = q_s + Br * D;
    std::uint16_t* v_s  = Lay::kIsQuant ? k_s : (k_s + Bc * D);
    std::uint8_t* raw_k = reinterpret_cast<std::uint8_t*>(k_s + Bc * D);
    std::uint8_t* raw_v = raw_k + Bc * Lay::kKRowBytes;
    std::uint8_t* sc_k  = raw_v + Bc * Lay::kVRowBytes;
    std::uint8_t* sc_v  = sc_k + ((Bc * Lay::kKScaleRowBytes + 15) & ~15);

    if constexpr (!UseF16Mma) {
        if (D == 256 && mod.hadamard_k) {
            for (int r = warp; r < Br; r += Warps) {
                float vals[8];
                if (r < tile_rows) {
                    const __nv_bfloat16* src =
                        q + (static_cast<std::int64_t>(q0 + r) * q_heads + q_head) * D + lane * 8;
                    const uint4 raw = common::load_vec<uint4>(src);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
                    vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
                    hadamard_d256_warp_contiguous(vals, lane);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0F; }
                }
                const int d = lane * 8;
                common::store_vec(&q_s[r * D + common::swizzle_xor_64(r, d)],
                                  make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                             common::pack_bf16x2(vals[2], vals[3]),
                                             common::pack_bf16x2(vals[4], vals[5]),
                                             common::pack_bf16x2(vals[6], vals[7])));
            }
        } else {
            constexpr int VecPerRow = D / 8;
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int r   = chunk / VecPerRow;
                const int d   = (chunk - r * VecPerRow) * 8;
                const bool ok = r < tile_rows;
                const __nv_bfloat16* src =
                    q + (static_cast<std::int64_t>(q0 + (ok ? r : 0)) * q_heads + q_head) * D + d;
                common::cp_async_zfill<16, Cache::cg>(&q_s[r * D + common::swizzle_xor_64(r, d)],
                                                      src, ok ? 16 : 0);
            }
            common::cp_commit();
        }
    } else {
        for (int r = warp; r < Br; r += Warps) {
            const bool live = r < tile_rows;
            if constexpr (D == 256) {
                float vals[8];
                if (live) {
                    const __nv_bfloat16* src =
                        q + (static_cast<std::int64_t>(q0 + r) * q_heads + q_head) * D + lane * 8;
                    const uint4 raw = common::load_vec<uint4>(src);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
                    vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
                    if (mod.hadamard_k) { hadamard_d256_warp_contiguous(vals, lane); }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0F; }
                }
                const int d = lane * 8;
                common::store_vec(&q_s[r * D + common::swizzle_xor_64(r, d)],
                                  make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                             common::pack_f16x2(vals[2], vals[3]),
                                             common::pack_f16x2(vals[4], vals[5]),
                                             common::pack_f16x2(vals[6], vals[7])));
            } else {
                for (int c = lane; c < D / 8; c += 32) {
                    const int d        = c * 8;
                    std::uint16_t* dst = &q_s[r * D + common::swizzle_xor_64(r, d)];
                    if (live) {
                        const __nv_bfloat16* src =
                            q + (static_cast<std::int64_t>(q0 + r) * q_heads + q_head) * D + d;
                        common::store_vec(dst, bf16x8_to_f16x8(common::load_vec<int4>(src)));
                    } else {
                        common::store_vec(dst, make_int4(0, 0, 0, 0));
                    }
                }
            }
        }
    }

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int warp_r0  = warp * 16;

    const unsigned q_sbase     = common::smem_addr(q_s);
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>((warp_r0 + a_rowoff) * RowBytes);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    const unsigned k_sbase     = common::smem_addr(k_s);
    const unsigned k_lane_base = k_sbase + static_cast<unsigned>(b_rin * RowBytes) +
                                 static_cast<unsigned>((lane >> 4) * 8 * RowBytes);
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);
    const unsigned v_sbase     = common::smem_addr(v_s);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                 static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>(b_rin << 4);

    const int row0   = warp_r0 + gid;
    const int row1   = row0 + 8;
    const bool live0 = row0 < tile_rows;
    const bool live1 = row1 < tile_rows;
    const int qpos0  = live0 ? positions[q0 + row0] : -1;
    const int qpos1  = live1 ? positions[q0 + row1] : -1;
    const int qmin0  = (live0 && mod.sliding_window > 0U &&
                        qpos0 + 1 > static_cast<int>(mod.sliding_window))
                           ? (qpos0 + 1 - static_cast<int>(mod.sliding_window))
                           : 0;
    const int qmin1  = (live1 && mod.sliding_window > 0U &&
                        qpos1 + 1 > static_cast<int>(mod.sliding_window))
                           ? (qpos1 + 1 - static_cast<int>(mod.sliding_window))
                           : 0;

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;
    const float scale_l2 = mod.scale * common::kLog2E;

    if (key_blocks > 0) {
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
            raw_k, sc_k, k_s, paged, td.tbl_row, kv_head, k_begin, p_max, tid);
    }

    auto run_step = [&]<bool FullTile>(int kb) {
        const int tile_k0 = k_begin + kb * Bc;
        common::cp_wait<0>();
        __syncthreads();
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, true, PagedSwa>(
            raw_v, sc_v, v_s, paged, td.tbl_row, kv_head, tile_k0, p_max, tid);

        if constexpr (Lay::kIsQuant) {
            dequant_raw_smem_to_f16<Codec, D, Bc, Threads, false>(raw_k, sc_k, k_s, tid);
            __syncthreads();
        }

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        common::ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            common::swizzle_xor_address(q_lane_base, 0U, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
            common::ldmatrix_x4(
                bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                common::swizzle_xor_address(k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes),
                                            0U, k_as, k_r));
        }
#pragma unroll
        for (int ks = 0; ks < QKKs; ++ks) {
            const int cur = ks & 1;
            const int nxt = cur ^ 1;
            if (ks + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((ks + 1) << 5);
                common::ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    common::ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        common::swizzle_xor_address(
                            k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes), ck, k_as,
                            k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                if constexpr (UseF16Mma) {
                    common::mma_f16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                    af[cur][0], af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0],
                                    bf[cur][nt][1]);
                } else {
                    common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                     af[cur][0], af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0],
                                     bf[cur][nt][1]);
                }
            }
        }

        common::cp_wait<0>();
        __syncthreads();
        if (kb + 1 < key_blocks) {
            stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
                raw_k, sc_k, k_s, paged, td.tbl_row, kv_head, k_begin + (kb + 1) * Bc, p_max, tid);
        }

        if constexpr (Lay::kIsQuant) {
            dequant_raw_smem_to_f16<Codec, D, Bc, Threads, true>(raw_v, sc_v, v_s, tid);
            __syncthreads();
        }

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int ka    = tile_k0 + nt * 8 + lid * 2;
                const int kb_c  = ka + 1;
                const bool ok00 = live0 && (ka >= qmin0 && ka <= qpos0);
                const bool ok01 = live0 && (kb_c >= qmin0 && kb_c <= qpos0);
                const bool ok10 = live1 && (ka >= qmin1 && ka <= qpos1);
                const bool ok11 = live1 && (kb_c >= qmin1 && kb_c <= qpos1);
                score[nt][0] = ok00 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] = ok01 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] = ok10 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] = ok11 ? score[nt][3] : -CUDART_INF_F;
                bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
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
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_l2));
                const float p01 = common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_l2));
                const float p10 = common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_l2));
                const float p11 = common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_l2));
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
        } else {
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
            for (int n2 = 0; n2 < PVNt; n2 += 2) {
                unsigned vb0 = 0, vb1 = 0, vb2 = 0, vb3 = 0;
                common::ldmatrix_x4_t(
                    vb0, vb1, vb2, vb3,
                    common::swizzle_xor_address(v_row_base, static_cast<unsigned>(n2 * 16), v_as,
                                                v_r));
                if constexpr (ValueIsF16) {
                    common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[ks][0],
                                    p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                    common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2,
                                    vb3);
                } else {
                    common::mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[ks][0],
                                     p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                    common::mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                     p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                                     vb2, vb3);
                }
            }
        }
        __syncthreads();
    };

    const int q_kmin_max =
        (mod.sliding_window > 0U && p_max + 1 > static_cast<int>(mod.sliding_window))
            ? (p_max + 1 - static_cast<int>(mod.sliding_window))
            : 0;
    const int full_lo = max(0, (q_kmin_max - k_begin + Bc - 1) / Bc);
    const int full_hi = (tile_rows == Br) ? min(key_blocks, (p_min + 1 - k_begin) / Bc) : 0;

    if (full_lo < full_hi) {
        for (int kb = 0; kb < full_lo; ++kb) { run_step.template operator()<false>(kb); }
        for (int kb = full_lo; kb < full_hi; ++kb) { run_step.template operator()<true>(kb); }
        for (int kb = full_hi; kb < key_blocks; ++kb) { run_step.template operator()<false>(kb); }
    } else {
        for (int kb = 0; kb < key_blocks; ++kb) { run_step.template operator()<false>(kb); }
    }

    m0 = isfinite(m0) ? (m0 * mod.scale) : -CUDART_INF_F;
    m1 = isfinite(m1) ? (m1 * mod.scale) : -CUDART_INF_F;
    l0 = common::warp_sum<4>(l0, kFull);
    l1 = common::warp_sum<4>(l1, kFull);

    if (mod.hadamard_v && D == 256) {
        float* s_acc = reinterpret_cast<float*>(smem_raw);
        auto dump = [&](int r, float inv_l, int hidx) {
            float* dst = s_acc + r * 256;
#pragma unroll
            for (int n = 0; n < 32; ++n) {
                const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                common::store_vec(dst + n * 8 + lid * 2, make_float2(v0, v1));
            }
        };
        dump(row0, l0 > 0.0F ? (1.0F / l0) : 0.0F, 0);
        dump(row1, l1 > 0.0F ? (1.0F / l1) : 0.0F, 1);
        __syncthreads();
        for (int r = warp; r < tile_rows; r += Warps) {
            const int tok    = q0 + r;
            const float* src = s_acc + r * 256 + lane * 8;
            const float4 lo  = common::load_vec<float4>(src);
            const float4 hi  = common::load_vec<float4>(src + 4);
            float vals[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            hadamard_d256_warp_contiguous(vals, lane);
            __nv_bfloat16* dst = out + (static_cast<std::int64_t>(tok) * q_heads + q_head) * 256;
            common::store_vec(dst + lane * 8, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                         common::pack_bf16x2(vals[2], vals[3]),
                                                         common::pack_bf16x2(vals[4], vals[5]),
                                                         common::pack_bf16x2(vals[6], vals[7])));
        }
        if (mod.lse_out != nullptr && lid == 0) {
            if (live0) { mod.lse_out[static_cast<std::int64_t>(q0 + row0) * q_heads + q_head] = natural_lse(m0, l0); }
            if (live1) { mod.lse_out[static_cast<std::int64_t>(q0 + row1) * q_heads + q_head] = natural_lse(m1, l1); }
        }
    } else {
        auto write_row = [&](int r, bool live, float m, float l, int hidx) {
            if (!live) { return; }
            const int tok      = q0 + r;
            const float inv_l  = l > 0.0F ? (1.0F / l) : 0.0F;
            __nv_bfloat16* dst = out + (static_cast<std::int64_t>(tok) * q_heads + q_head) * D;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                common::store_vec(dst + n * 8 + lid * 2, common::pack_bf16x2(v0, v1));
            }
            if (mod.lse_out != nullptr && lid == 0) {
                mod.lse_out[static_cast<std::int64_t>(tok) * q_heads + q_head] = natural_lse(m, l);
            }
        };
        write_row(row0, live0, m0, l0, 0);
        write_row(row1, live1, m1, l1, 1);
    }
}

// Tier 2 General Ragged Warp Kernel (any D, GQA, HostDirect, CP, Softcap/Sinks/Gate, all 5 codecs)
__global__ void causal_ragged_general_warp_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions,
    const RaggedTileDesc* __restrict__ tiles, int D, int q_heads, int kv_heads,
    common::KvCodecKind codec, PagedKvDeviceDesc paged, DeviceMathModifiers mod,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps    = 4;
    const RaggedTileDesc td = tiles[blockIdx.x];
    if (td.q_start < 0) { return; }
    const int q_head  = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / (q_heads / kv_heads);
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    auto kq = context::KvQuantFormat::None;
    auto vq = context::KvQuantFormat::None;
    if (codec == common::KvCodecKind::Int8G64) {
        kq = vq = context::KvQuantFormat::Int8Group64F16;
    } else if (codec == common::KvCodecKind::Fp8G128) {
        kq = vq = context::KvQuantFormat::Fp8Group128Ue8m0;
    } else if (codec == common::KvCodecKind::Nvfp4G16) {
        kq = vq = context::KvQuantFormat::Nvfp4Group16Ue4m3;
    } else if (codec == common::KvCodecKind::K8V4) {
        kq = context::KvQuantFormat::Fp8Group128Ue8m0;
        vq = context::KvQuantFormat::Nvfp4Group16Ue4m3;
    }

    __shared__ float s_rot[kWarps * 256];
    for (int r = warp; r < 16; r += kWarps) {
        const int tok = td.q_start + r;
        if (tok >= td.seq_end) { break; }
        const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + q_head;
        const __nv_bfloat16* q_row = q + row_off * D;
        float q_reg[8], o_reg[8];
        if (D == 256 && mod.hadamard_k) {
            float tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { tmp[i] = __bfloat162float(q_row[lane * 8 + i]); }
            hadamard_d256_warp_contiguous(tmp, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) { s_rot[warp * 256 + lane * 8 + i] = tmp[i]; }
            __syncwarp();
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                q_reg[c] = s_rot[warp * 256 + c * 32 + lane];
                o_reg[c] = 0.0F;
            }
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                q_reg[c]    = d < D ? __bfloat162float(q_row[d]) : 0.0F;
                o_reg[c]    = 0.0F;
            }
        }

        float m        = load_sink_logit(mod, q_head);
        float l        = isfinite(m) ? 1.0F : 0.0F;
        const int qpos = positions[tok];
        const int qmin = (mod.sliding_window > 0U && qpos + 1 > static_cast<int>(mod.sliding_window))
                             ? (qpos + 1 - static_cast<int>(mod.sliding_window))
                             : 0;

        for (int kp = qmin; kp <= qpos; ++kp) {
            const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> paged.page_shift;
            const std::uint32_t tip  = static_cast<std::uint32_t>(kp) & paged.page_mask;
            const std::uint64_t poff = resolve_logical_page_offset_any(paged, td.tbl_row, lp);
            if (poff == context::kInvalidByteOffset) { continue; }
            const std::uint8_t* page_ptr = paged.arena_base + poff;
            float k_reg[8], v_reg[8];
            kv_load_decoded_warp(page_ptr, paged.k_data_off, paged.k_scale_off, kq, false, D,
                                 kv_head, tip, paged.block_tokens, lane, k_reg);
            kv_load_decoded_warp(page_ptr, paged.v_data_off, paged.v_scale_off, vq, paged.v_is_f16,
                                 D, kv_head, tip, paged.block_tokens, lane, v_reg);
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { dot = fmaf(q_reg[c], k_reg[c], dot); }
            dot                = common::warp_sum<32>(dot);
            const float s      = apply_softcap_if(dot * mod.scale, mod.logit_softcap);
            const float next_m = fmaxf(m, s);
            const float alpha  = isfinite(m) ? expf(m - next_m) : 0.0F;
            const float w      = expf(s - next_m);
            l                  = fmaf(l, alpha, w);
            m                  = next_m;
#pragma unroll
            for (int c = 0; c < 8; ++c) { o_reg[c] = fmaf(w, v_reg[c], o_reg[c] * alpha); }
        }

        const float inv_l         = l > 0.0F ? (1.0F / l) : 0.0F;
        __nv_bfloat16* dst        = out + row_off * D;
        const __nv_bfloat16* gptr = mod.output_gate != nullptr ? (mod.output_gate + row_off * D) : nullptr;
        if (D == 256 && mod.hadamard_v) {
#pragma unroll
            for (int c = 0; c < 8; ++c) { s_rot[warp * 256 + c * 32 + lane] = o_reg[c] * inv_l; }
            __syncwarp();
            float tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { tmp[i] = s_rot[warp * 256 + lane * 8 + i]; }
            hadamard_d256_warp_contiguous(tmp, lane);
            if (gptr != nullptr) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tmp[i] *= common::sigmoid(__bfloat162float(gptr[lane * 8 + i]));
                }
            }
            common::store_vec(dst + lane * 8, make_uint4(common::pack_bf16x2(tmp[0], tmp[1]),
                                                         common::pack_bf16x2(tmp[2], tmp[3]),
                                                         common::pack_bf16x2(tmp[4], tmp[5]),
                                                         common::pack_bf16x2(tmp[6], tmp[7])));
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    float val = o_reg[c] * inv_l;
                    if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
                    dst[d] = __float2bfloat16_rn(val);
                }
            }
        }
        if (mod.lse_out != nullptr && lane == 0) { mod.lse_out[row_off] = natural_lse(m, l); }
    }
}

} // namespace

void launch_causal_ragged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const RaggedBatchView& batch, AttentionHeadGeometry geom,
                                    const common::ValidatedCausalRaggedOperands& v_ops,
                                    const PagedKvDeviceDesc& paged, const DeviceMathModifiers& mod,
                                    std::int32_t sm_count, std::int32_t max_splits_per_seq,
                                    void* ws_ptr, std::size_t ws_bytes, Tensor& out,
                                    cudaStream_t stream) {
    if (v_ops.appends_kv) {
        launch_causal_append_ragged(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(batch.cu_seqlens.data),
            static_cast<const std::int32_t*>(batch.table_rows.data),
            static_cast<const std::int32_t*>(batch.positions.data), batch.num_seqs,
            batch.total_tokens, geom, v_ops.kv.codec, paged, mod.hadamard_k, mod.hadamard_v,
            stream);
    }

    const int g            = geom.group_size();
    const bool simple_math =
        mod.logit_softcap == 0.0F && mod.sinks == nullptr && mod.output_gate == nullptr;
    const bool can_mma = simple_math && !paged.host_direct && paged.cp_size == 1U &&
                         (geom.head_dim == 256 ||
                          (geom.head_dim == 128 &&
                           (v_ops.kv.codec == common::KvCodecKind::Bf16F16 ||
                            v_ops.kv.codec == common::KvCodecKind::Bf16Bf16 ||
                            v_ops.kv.codec == common::KvCodecKind::Fp8G128)));
    const bool can_short_grouped =
        can_mma && batch.num_seqs <= kMaxDynamicPoolBatch &&
        ((geom.head_dim == 256 && (g == 4 || g == 6 || g == 8)) ||
         (geom.head_dim == 128 && (g == 1 || g == 2 || g == 4 || g == 8)));

    const int long_tile_rows = can_mma ? 64 : 16;
    const int k_max = batch.num_seqs < batch.total_tokens ? batch.num_seqs : batch.total_tokens;
    const int max_long_tiles = k_max + (batch.total_tokens - k_max) / long_tile_rows;
    const int max_short_segs = can_short_grouped ? batch.num_seqs : 0;

    // Carve workspace: [RaggedPlanHeader | short_segs | long_tiles | split-KV partials]
    auto align_up = [](std::size_t n, std::size_t a) { return (n + a - 1U) & ~(a - 1U); };
    auto* ws_b    = static_cast<std::uint8_t*>(ws_ptr);
    std::size_t off = 0;
    auto* hdr       = reinterpret_cast<RaggedPlanHeader*>(ws_b + off);
    off             = align_up(off + sizeof(RaggedPlanHeader), 64U);
    auto* short_segs = reinterpret_cast<RaggedShortSegDesc*>(ws_b + off);
    off              = align_up(off + static_cast<std::size_t>(max_short_segs) * sizeof(RaggedShortSegDesc), 64U);
    auto* long_tiles = reinterpret_cast<RaggedTileDesc*>(ws_b + off);
    off              = align_up(off + static_cast<std::size_t>(max_long_tiles) * sizeof(RaggedTileDesc), 256U);

    // Compute Split-KV pool config for short segments that fits cleanly inside remaining workspace!
    const int max_short_w = std::min<int>(batch.max_seqlen > 0 ? batch.max_seqlen : 16, 16);
    const std::size_t rem_ws = (ws_bytes > off) ? (ws_bytes - off) : 0U;
    const std::size_t bytes_per_slot =
        static_cast<std::size_t>(max_short_w) * static_cast<std::size_t>(geom.query_heads) *
        (static_cast<std::size_t>(geom.head_dim) * sizeof(float) + 2 * sizeof(float));
    const int max_slots_fit =
        bytes_per_slot > 0 ? static_cast<int>(rem_ws / bytes_per_slot) : 0;

    const int short_qtiles = common::div_up(max_short_w * g, 64);
    const int desired_pool = common::compute_persistent_split_config(
        std::max(1, batch.num_seqs), geom.kv_heads, short_qtiles, std::max(1, sm_count),
        /*target_waves=*/2, std::max(1, max_splits_per_seq), /*min_tiles=*/2, /*key_tile=*/32)
                                 .pool_splits;
    const bool use_short_split =
        can_short_grouped && (max_slots_fit >= std::max(1, batch.num_seqs));
    const int pool_splits =
        use_short_split ? std::min(desired_pool, max_slots_fit) : 0;

    build_ragged_plan_kernel<<<1, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(batch.cu_seqlens.data),
        static_cast<const std::int32_t*>(batch.table_rows.data),
        static_cast<const std::int32_t*>(batch.positions.data), batch.num_seqs, batch.total_tokens,
        long_tile_rows, mod.sliding_window, use_short_split, hdr, short_segs, max_short_segs,
        long_tiles, max_long_tiles);
    CUDA_CHECK(cudaGetLastError());

    const auto* q_ptr  = static_cast<const __nv_bfloat16*>(q.data);
    const auto* pos_p  = static_cast<const std::int32_t*>(batch.positions.data);
    auto* out_ptr      = static_cast<__nv_bfloat16*>(out.data);
    const bool swa     = paged.swa_blocks > 0U;

    if (!can_mma) {
        const dim3 grid(static_cast<unsigned>(max_long_tiles),
                        static_cast<unsigned>(geom.query_heads), 1U);
        causal_ragged_general_warp_kernel<<<grid, 128, 0, stream>>>(
            q_ptr, pos_p, long_tiles, geom.head_dim, geom.query_heads, geom.kv_heads,
            v_ops.kv.codec, paged, mod, out_ptr);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // 1. Short segments (len <= 16) via Persistent Split-KV Ragged GroupedMMA + PDL Merge!
    if (use_short_split && pool_splits > 0) {
        const std::size_t rows_p = static_cast<std::size_t>(pool_splits) * max_short_w * geom.query_heads;
        const std::size_t acc_b  = align_up(rows_p * geom.head_dim * sizeof(float), 256U);
        const std::size_t ml_b   = align_up(rows_p * sizeof(float), 256U);
        CausalPartialView partials{};
        if (off + acc_b + 2 * ml_b <= ws_bytes) {
            partials.acc = reinterpret_cast<float*>(ws_b + off);
            partials.m   = reinterpret_cast<float*>(ws_b + off + acc_b);
            partials.l   = reinterpret_cast<float*>(ws_b + off + acc_b + ml_b);
        }
        common::PersistentSplitConfig scfg{};
        scfg.pool_splits         = pool_splits;
        scfg.max_splits_per_seq  = std::max(1, max_splits_per_seq);
        scfg.min_tiles_per_split = 2;
        scfg.key_tile            = 32;
        scfg.uses_partials       = (partials.acc != nullptr) && (pool_splits > 1);

        auto launch_short = [&]<common::KvCodecKind C, int D, int G>() {
            using Lay = GroupedRawSmemLayout<C, D>;
            constexpr std::size_t q_b  = static_cast<std::size_t>(64) * D * 2;
            constexpr std::size_t kv_b = (Lay::kIsQuant ? 1U : 2U) * static_cast<std::size_t>(32) * D * 2;
            constexpr std::size_t raw_b =
                Lay::kIsQuant
                    ? (static_cast<std::size_t>(32) * (Lay::kKRowBytes + Lay::kVRowBytes) +
                       ((32 * Lay::kKScaleRowBytes + 15) & ~15) +
                       ((32 * Lay::kVScaleRowBytes + 15) & ~15))
                    : 0U;
            constexpr std::size_t smem = (q_b + kv_b + raw_b > 64 * 1024) ? (q_b + kv_b + raw_b) : (64 * 1024);
            const dim3 grid(static_cast<unsigned>(pool_splits),
                            static_cast<unsigned>(geom.kv_heads * short_qtiles), 1U);
            if (swa) {
                auto* fn = causal_ragged_short_grouped_kernel<C, D, G, true>;
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem)));
                fn<<<grid, 128, smem, stream>>>(q_ptr, pos_p, hdr, short_segs, geom.query_heads,
                                                geom.kv_heads, max_short_w, scfg, paged, mod,
                                                partials, out_ptr);
            } else {
                auto* fn = causal_ragged_short_grouped_kernel<C, D, G, false>;
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem)));
                fn<<<grid, 128, smem, stream>>>(q_ptr, pos_p, hdr, short_segs, geom.query_heads,
                                                geom.kv_heads, max_short_w, scfg, paged, mod,
                                                partials, out_ptr);
            }
        };
        auto dispatch_short_c = [&]<common::KvCodecKind C>() {
            if (geom.head_dim == 256) {
                if (g == 4) { launch_short.template operator()<C, 256, 4>(); return; }
                if (g == 6) { launch_short.template operator()<C, 256, 6>(); return; }
                if (g == 8) { launch_short.template operator()<C, 256, 8>(); return; }
            } else {
                if (g == 1) { launch_short.template operator()<C, 128, 1>(); return; }
                if (g == 2) { launch_short.template operator()<C, 128, 2>(); return; }
                if (g == 4) { launch_short.template operator()<C, 128, 4>(); return; }
                if (g == 8) { launch_short.template operator()<C, 128, 8>(); return; }
            }
        };
        switch (v_ops.kv.codec) {
        case common::KvCodecKind::Bf16F16: dispatch_short_c.template operator()<common::KvCodecKind::Bf16F16>(); break;
        case common::KvCodecKind::Bf16Bf16: dispatch_short_c.template operator()<common::KvCodecKind::Bf16Bf16>(); break;
        case common::KvCodecKind::Int8G64: dispatch_short_c.template operator()<common::KvCodecKind::Int8G64>(); break;
        case common::KvCodecKind::Fp8G128: dispatch_short_c.template operator()<common::KvCodecKind::Fp8G128>(); break;
        case common::KvCodecKind::Nvfp4G16: dispatch_short_c.template operator()<common::KvCodecKind::Nvfp4G16>(); break;
        case common::KvCodecKind::K8V4: dispatch_short_c.template operator()<common::KvCodecKind::K8V4>(); break;
        }
        CUDA_CHECK(cudaGetLastError());

        if (scfg.uses_partials) {
            const ninfer::pdl::LaunchConfig mcfg{
                .grid = dim3(static_cast<unsigned>(geom.query_heads),
                             static_cast<unsigned>(batch.num_seqs * max_short_w), 1U),
                .block              = dim3(128U, 1U, 1U),
                .dynamic_smem_bytes = 0,
                .stream             = stream,
            };
            CUDA_CHECK(ninfer::pdl::launch_dependent(
                mcfg, causal_ragged_short_merge_kernel, hdr, short_segs, geom.head_dim,
                geom.query_heads, max_short_w, scfg, mod, partials, out_ptr));
        }
    }

    // 2. Long segments (len > 16) via 2-stage pipelined Ragged TiledMMA (no-op fast exit if none!)
    if (!use_short_split || batch.max_seqlen > 16 || batch.max_seqlen == 0) {
        auto launch_long = [&]<common::KvCodecKind C, int D>() {
            using Lay                  = GroupedRawSmemLayout<C, D>;
            constexpr std::size_t q_b  = static_cast<std::size_t>(64) * D * 2;
            constexpr std::size_t kv_b = (Lay::kIsQuant ? 1U : 2U) * static_cast<std::size_t>(64) * D * 2;
            constexpr std::size_t raw_b =
                Lay::kIsQuant
                    ? (static_cast<std::size_t>(64) * (Lay::kKRowBytes + Lay::kVRowBytes) +
                       ((64 * Lay::kKScaleRowBytes + 15) & ~15) +
                       ((64 * Lay::kVScaleRowBytes + 15) & ~15))
                    : 0U;
            constexpr std::size_t smem = q_b + kv_b + raw_b;
            const dim3 grid(static_cast<unsigned>(max_long_tiles),
                            static_cast<unsigned>(geom.query_heads), 1U);
            if (swa) {
                auto* fn = causal_ragged_tiled_mma_kernel<C, D, true>;
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem)));
                fn<<<grid, 128, smem, stream>>>(q_ptr, pos_p, long_tiles, geom.query_heads,
                                                geom.kv_heads, paged, mod, out_ptr);
            } else {
                auto* fn = causal_ragged_tiled_mma_kernel<C, D, false>;
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem)));
                fn<<<grid, 128, smem, stream>>>(q_ptr, pos_p, long_tiles, geom.query_heads,
                                                geom.kv_heads, paged, mod, out_ptr);
            }
            CUDA_CHECK(cudaGetLastError());
        };

        if (geom.head_dim == 256) {
            switch (v_ops.kv.codec) {
            case common::KvCodecKind::Bf16F16: launch_long.template operator()<common::KvCodecKind::Bf16F16, 256>(); return;
            case common::KvCodecKind::Bf16Bf16: launch_long.template operator()<common::KvCodecKind::Bf16Bf16, 256>(); return;
            case common::KvCodecKind::Int8G64: launch_long.template operator()<common::KvCodecKind::Int8G64, 256>(); return;
            case common::KvCodecKind::Fp8G128: launch_long.template operator()<common::KvCodecKind::Fp8G128, 256>(); return;
            case common::KvCodecKind::Nvfp4G16: launch_long.template operator()<common::KvCodecKind::Nvfp4G16, 256>(); return;
            case common::KvCodecKind::K8V4: launch_long.template operator()<common::KvCodecKind::K8V4, 256>(); return;
            }
        } else {
            switch (v_ops.kv.codec) {
            case common::KvCodecKind::Bf16F16: launch_long.template operator()<common::KvCodecKind::Bf16F16, 128>(); return;
            case common::KvCodecKind::Bf16Bf16: launch_long.template operator()<common::KvCodecKind::Bf16Bf16, 128>(); return;
            case common::KvCodecKind::Fp8G128: launch_long.template operator()<common::KvCodecKind::Fp8G128, 128>(); return;
            default: break;
            }
        }
    }
}

} // namespace ninfer::ops::sm12x_attn
