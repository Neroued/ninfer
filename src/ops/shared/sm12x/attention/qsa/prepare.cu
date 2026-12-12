#include "shared/sm12x/attention/qsa/launch.h"

#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/core/kv_codec.cuh"
#include "shared/sm12x/attention/core/page_accessor.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {
namespace {

__device__ __forceinline__ int locate_ragged_seq_prep(const std::int32_t* cu_seqlens, int num_seqs,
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

__device__ __forceinline__ std::uint8_t*
resolve_index_page_mut(const QsaIndexTrackWriteDesc& desc, std::int32_t table_row,
                       std::uint32_t logical_page) {
    if (logical_page >= desc.max_pages) { return nullptr; }
    const std::int64_t idx =
        static_cast<std::int64_t>(table_row) * static_cast<std::int64_t>(desc.max_pages) +
        logical_page;
    std::uint64_t off = context::kInvalidByteOffset;
    if (desc.host_direct) {
        off = static_cast<std::uint64_t>(
            __ldg(static_cast<const std::int64_t*>(desc.page_table) + idx));
    } else {
        const std::uint32_t raw =
            __ldg(static_cast<const std::uint32_t*>(desc.page_table) + idx);
        if (raw != context::PageOffset256::kInvalidRaw) { off = static_cast<std::uint64_t>(raw) << 8; }
    }
    if (off == context::kInvalidByteOffset) { return nullptr; }
    return desc.arena_base + off;
}

__device__ __forceinline__ std::int32_t
load_rope_coord(const QsaPrepareLaunchArgs& a, int b, int t, int q_flat, int axis) {
    const int ax = (a.rope_axes == 3) ? axis : 0;
    if (a.is_ragged) {
        return __ldg(a.rope_positions + static_cast<std::int64_t>(ax) * a.tokens + q_flat);
    }
    return __ldg(a.rope_positions +
                 (static_cast<std::int64_t>(b) * a.rope_axes + ax) * a.tokens + t);
}

struct QsaPrepareInvFreq {
    double inv[32];
};

__device__ __forceinline__ float2 mrope_sincos_from_freq(double freq, std::int32_t pos) {
    const double phase = static_cast<double>(pos) * freq;
    float s, c;
    if (fabs(phase) <= 2147483647.0) {
        constexpr double kInv2Pi = 0.15915494309189533577;
        constexpr double kTwoPi  = 6.2831853071795864769;
        const float red          = static_cast<float>(phase - nearbyint(phase * kInv2Pi) * kTwoPi);
        __sincosf(red, &s, &c);
    } else {
        double sd, cd;
        sincos(phase, &sd, &cd);
        s = static_cast<float>(sd);
        c = static_cast<float>(cd);
    }
    return make_float2(s, c);
}

// Overflow-safe warp RMSNorm inverse (matches reference_qsa_prepare_sequence_f64 & norm_rope.cuh)
template <int D>
__device__ __forceinline__ float warp_rms_inv(float (&x)[D / 32], float eps) {
    constexpr int kN = D / 32;
    float sum        = 0.0F;
#pragma unroll
    for (int j = 0; j < kN; ++j) { sum = fmaf(x[j], x[j], sum); }
    sum = common::warp_sum(sum);
    if (!isfinite(sum)) {
        float sc = 0.0F;
#pragma unroll
        for (int j = 0; j < kN; ++j) { sc = fmaxf(sc, fabsf(x[j])); }
        sc  = common::warp_max(sc);
        sum = 0.0F;
#pragma unroll
        for (int j = 0; j < kN; ++j) {
            x[j] /= sc;
            sum = fmaf(x[j], x[j], sum);
        }
        sum = common::warp_sum(sum);
        eps = (eps / sc) / sc;
    }
    const float var   = sum * (1.0F / static_cast<float>(D));
    const float denom = var + eps;
    if (!isfinite(denom)) {
        return rsqrtf(var * 0.5F + eps * 0.5F) * 0.7071067811865475244F;
    }
    return rsqrtf(denom);
}

// Offset RMSNorm + Interleaved 3D M-RoPE (rotary_dim=64, sections [11,11,10] -> axis = lane % 3)
// Operates in stride-32 warp layout: lane holds indices {lane + 32*j} so pair (lane, lane+32)
// is directly (x[0], x[1]) in registers — zero warp shuffles!
template <int D>
__device__ __forceinline__ void
warp_offset_rmsnorm_mrope(float (&x)[D / 32], const __nv_bfloat16* weight, float eps,
                          float2 sc, int lane) {
    constexpr int kN = D / 32;
    const float inv  = warp_rms_inv<D>(x, eps);
#pragma unroll
    for (int j = 0; j < kN; ++j) {
        const float w = __bfloat162float(__ldg(weight + lane + 32 * j));
        x[j]          = (x[j] * inv) * (1.0F + w);
    }
    const float a   = x[0];
    const float b   = x[1];
    x[0]            = a * sc.y - b * sc.x;
    x[1]            = b * sc.y + a * sc.x;
}

// ============================================================================
// KERNEL 1: Per-token Q / Index-Query / Main-KV / Raw-Records Prepare
//   1 CTA (256 threads = 8 warps) per token q. In-place safe for query & index_query!
// ============================================================================
template <bool HasQueries, bool HasRecords, bool IsRagged>
__global__ __launch_bounds__(256) void qsa_prepare_tokens_kernel(
    const __grid_constant__ QsaPrepareLaunchArgs a,
    const __grid_constant__ QsaPrepareInvFreq freq_tbl) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q    = static_cast<int>(blockIdx.x);

    int seg = 0;
    int t   = 0;
    if constexpr (!IsRagged) {
        seg = q / a.tokens;
        t   = q % a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) { return; }
    } else {
        seg = locate_ragged_seq_prep(a.cu_seqlens, a.num_seqs, q);
        t   = q - a.cu_seqlens[seg];
    }

    const int pos = a.positions[q];
    if (pos < 0) { return; }

    const std::int32_t rho[3] = {
        load_rope_coord(a, seg, t, q, 0),
        load_rope_coord(a, seg, t, q, 1),
        load_rope_coord(a, seg, t, q, 2),
    };
    // Compute M-RoPE (sin, cos) ONCE per token (shared by Q, IQ, and K across all heads!)
    const float2 sc = mrope_sincos_from_freq(freq_tbl.inv[lane], rho[lane % 3]);

    // SMEM staging buffer for K/V warp writes into kv_write_plane_warp (8 warps x 256 BF16 = 4 KB)
    __shared__ __align__(16) __nv_bfloat16 kv_smem[8][256];

    // 1. Queries: BF16 [256, Hq, Q] (in-place safe: loads full head before storing)
    if constexpr (HasQueries) {
        const auto* q_in = static_cast<const __nv_bfloat16*>(a.proj_query) +
                           static_cast<std::int64_t>(q) * a.query_heads * 256;
        auto* q_out = static_cast<__nv_bfloat16*>(a.out_query) +
                      static_cast<std::int64_t>(q) * a.query_heads * 256;
        const auto* q_w = static_cast<const __nv_bfloat16*>(a.query_norm);
        for (int h = warp; h < a.query_heads; h += 8) {
            float x[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { x[j] = __bfloat162float(q_in[h * 256 + lane + 32 * j]); }
            warp_offset_rmsnorm_mrope<256>(x, q_w, a.rms_epsilon, sc, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) { q_out[h * 256 + lane + 32 * j] = __float2bfloat16_rn(x[j]); }
        }

        // 2. Index Queries: BF16 [128, 4, Q] (warps 0..3)
        if (warp < kQsaIndexHeads) {
            const auto* iq_in = static_cast<const __nv_bfloat16*>(a.proj_index_query) +
                                (static_cast<std::int64_t>(q) * kQsaIndexHeads + warp) * 128;
            auto* iq_out = static_cast<__nv_bfloat16*>(a.out_index_query) +
                           (static_cast<std::int64_t>(q) * kQsaIndexHeads + warp) * 128;
            const auto* iq_w = static_cast<const __nv_bfloat16*>(a.index_query_norm);
            float x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { x[j] = __bfloat162float(iq_in[lane + 32 * j]); }
            warp_offset_rmsnorm_mrope<128>(x, iq_w, a.rms_epsilon, sc, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) { iq_out[lane + 32 * j] = __float2bfloat16_rn(x[j]); }
        }
    }

    // 3. Main KV: K norm + M-RoPE + codec write, V codec write (all 6 codecs + Hadamard!)
    const std::int32_t table_row = a.table_rows[seg];
    const std::uint32_t page_idx = static_cast<std::uint32_t>(pos) >> a.main_desc.page_shift;
    const std::uint32_t tok_in_p = static_cast<std::uint32_t>(pos) & a.main_desc.page_mask;
    const std::uint64_t pg_off   = resolve_logical_page_offset_any(a.main_desc, table_row, page_idx);
    if (pg_off != context::kInvalidByteOffset) {
        std::uint8_t* page_ptr = a.main_desc.arena_base + pg_off;
        const auto* k_in = static_cast<const __nv_bfloat16*>(a.proj_key) +
                           static_cast<std::int64_t>(q) * a.kv_heads * 256;
        const auto* v_in = static_cast<const __nv_bfloat16*>(a.proj_value) +
                           static_cast<std::int64_t>(q) * a.kv_heads * 256;
        const auto* k_w = static_cast<const __nv_bfloat16*>(a.key_norm);

        for (int h = warp; h < a.kv_heads; h += 8) {
            float x[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { x[j] = __bfloat162float(k_in[h * 256 + lane + 32 * j]); }
            warp_offset_rmsnorm_mrope<256>(x, k_w, a.rms_epsilon, sc, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) { kv_smem[warp][lane + 32 * j] = __float2bfloat16_rn(x[j]); }
            __syncwarp();
            kv_write_plane_warp(kv_smem[warp], page_ptr, a.main_desc.k_data_off,
                                a.main_desc.k_scale_off, a.k_quant, /*store_as_f16=*/false,
                                a.hadamard_k, 256, h, tok_in_p, a.main_desc.block_tokens, lane);
            kv_write_plane_warp(v_in + h * 256, page_ptr, a.main_desc.v_data_off,
                                a.main_desc.v_scale_off, a.v_quant, a.v_is_f16, a.hadamard_v, 256,
                                h, tok_in_p, a.main_desc.block_tokens, lane);
        }
    }

    // 4. Optional Raw Records capture for speculative verify tail_extract
    if constexpr (HasRecords) {
        if (warp == 7) {
            const auto* ik_src = static_cast<const __nv_bfloat16*>(a.proj_index_key) +
                                 static_cast<std::int64_t>(q) * 128;
            std::int64_t dst_col = q;
            if constexpr (!IsRagged) {
                const int off = (a.rec_offsets != nullptr) ? a.rec_offsets[seg] : 0;
                const int col = off + t;
                if (col < 0 || col >= a.record_cols) { return; }
                dst_col = static_cast<std::int64_t>(seg) * a.record_cols + col;
            }
            auto* rec_k = static_cast<__nv_bfloat16*>(a.rec_raw_keys) + dst_col * 128;
            common::store_vec(rec_k + lane * 4, common::load_vec<uint2>(ik_src + lane * 4));
            if (lane < 3) { a.rec_rope_positions[dst_col * 3 + lane] = rho[lane]; }
        }
    }
}

// ============================================================================
// KERNEL 2: 4-Token Compressed Index Key Pooling + Offset RMSNorm + M-RoPE + Paged Write
//   1 CTA per sequence (256 threads = 8 warps), each warp completes 1 4-token block g!
//   Bit-exact with reference_qsa_prepare_sequence_f64 (BF16 mean before RMSNorm!).
// ============================================================================
template <bool IsRagged>
__global__ __launch_bounds__(256) void qsa_prepare_index_blocks_kernel(
    const __grid_constant__ QsaPrepareLaunchArgs a,
    const __grid_constant__ QsaPrepareInvFreq freq_tbl, int blocks_grid) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seg  = static_cast<int>(blockIdx.x) / blocks_grid;
    const int tile = static_cast<int>(blockIdx.x) % blocks_grid;

    int seq_start = 0;
    int U         = 0;
    if constexpr (!IsRagged) {
        seq_start = seg * a.tokens;
        U         = (a.valid_cols != nullptr) ? min(a.tokens, max(0, a.valid_cols[seg])) : a.tokens;
    } else {
        seq_start = a.cu_seqlens[seg];
        U         = a.cu_seqlens[seg + 1] - seq_start;
    }
    if (U <= 0) { return; }

    const int F0 = a.positions[seq_start];
    if (F0 < 0) { return; }
    const int g_begin = F0 / 4;
    const int g_end   = (F0 + U) / 4;
    const int nb      = g_end - g_begin;
    if (nb <= 0) { return; }

    const std::int64_t src_off = a.before.src_offsets[seg];
    const bool has_before      = (src_off != static_cast<std::int64_t>(context::kInvalidByteOffset));
    const __nv_bfloat16* before_raw =
        has_before
            ? reinterpret_cast<const __nv_bfloat16*>(a.before.arena_base + src_off +
                                                     a.before.raw_keys_off)
            : nullptr;
    const std::int32_t* before_rope =
        has_before ? reinterpret_cast<const std::int32_t*>(a.before.arena_base + src_off +
                                                           a.before.first_rope_off)
                   : nullptr;

    const auto* proj_ik     = static_cast<const __nv_bfloat16*>(a.proj_index_key);
    const auto* ik_w        = static_cast<const __nv_bfloat16*>(a.index_key_norm);
    const int before_base   = F0 - (F0 % 4);
    const std::int32_t trow = a.table_rows[seg];

    const double lane_freq = freq_tbl.inv[lane];
    const int bi_start     = tile * 8 + warp;
    if (bi_start >= nb) { return; }
    const int bi_stride = blocks_grid * 8;
    for (int bi = bi_start; bi < nb; bi += bi_stride) {
        const int g  = g_begin + bi;
        const int p0 = g * 4;
        std::int32_t rho[3];
#pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            if (p0 < F0) {
                rho[ax] = has_before ? before_rope[ax] : 0;
            } else {
                const int dt = p0 - F0;
                rho[ax]      = load_rope_coord(a, seg, dt, seq_start + dt, ax);
            }
        }

        // Mean of 4 raw keys rounded to BF16 BEFORE offset RMSNorm (exact contract!)
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            float acc   = 0.0F;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int p = p0 + k;
                float val   = 0.0F;
                if (p < F0) {
                    if (has_before) {
                        val = __bfloat162float(before_raw[(p - before_base) * 128 + d]);
                    }
                } else {
                    val = __bfloat162float(proj_ik[(static_cast<std::int64_t>(seq_start) + (p - F0)) * 128 + d]);
                }
                acc += val;
            }
            x[j] = __bfloat162float(__float2bfloat16_rn(acc * 0.25F));
        }

        const float2 sc = mrope_sincos_from_freq(lane_freq, rho[lane % 3]);
        warp_offset_rmsnorm_mrope<128>(x, ik_w, a.rms_epsilon, sc, lane);

        // Write 128 BF16 into index_track physical page (16 blocks per 64-tok page)
        const std::uint32_t page_idx = static_cast<std::uint32_t>(g) >> 4;
        const std::uint32_t slot     = static_cast<std::uint32_t>(g) & 15U;
        std::uint8_t* pg             = resolve_index_page_mut(a.index_desc, trow, page_idx);
        if (pg != nullptr) {
            auto* dst = reinterpret_cast<__nv_bfloat16*>(pg + a.index_desc.key_data_off) +
                        static_cast<std::size_t>(slot) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) { dst[lane + 32 * j] = __float2bfloat16_rn(x[j]); }
        }
    }
}

} // namespace

void launch_qsa_prepare(const QsaPrepareLaunchArgs& args, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (Q <= 0) { return; }

    QsaPrepareInvFreq freq_tbl{};
    const double theta = static_cast<double>(args.rope_theta);
    for (int i = 0; i < 32; ++i) {
        freq_tbl.inv[i] = std::pow(theta, -2.0 * static_cast<double>(i) / 64.0);
    }

    const auto dispatch_tok = [&]<bool HasQ, bool HasRec, bool Rag>() {
        qsa_prepare_tokens_kernel<HasQ, HasRec, Rag><<<Q, 256, 0, stream>>>(args, freq_tbl);
        CUDA_CHECK(cudaGetLastError());
    };
    if (args.has_queries) {
        if (args.has_records) {
            if (args.is_ragged) { dispatch_tok.template operator()<true, true, true>(); }
            else                { dispatch_tok.template operator()<true, true, false>(); }
        } else {
            if (args.is_ragged) { dispatch_tok.template operator()<true, false, true>(); }
            else                { dispatch_tok.template operator()<true, false, false>(); }
        }
    } else {
        if (args.has_records) {
            if (args.is_ragged) { dispatch_tok.template operator()<false, true, true>(); }
            else                { dispatch_tok.template operator()<false, true, false>(); }
        } else {
            if (args.is_ragged) { dispatch_tok.template operator()<false, false, true>(); }
            else                { dispatch_tok.template operator()<false, false, false>(); }
        }
    }

    if (args.num_seqs > 0) {
        const int max_nb = (args.tokens + 3) / 4;
        int blocks_grid  = (max_nb + 7) / 8;
        if (blocks_grid < 1) { blocks_grid = 1; }
        if (args.is_ragged && args.num_seqs > 1) {
            const int cap = std::max(1, 2048 / args.num_seqs);
            if (blocks_grid > cap) { blocks_grid = cap; }
        }
        const unsigned total_ctas = static_cast<unsigned>(args.num_seqs * blocks_grid);
        if (args.is_ragged) {
            qsa_prepare_index_blocks_kernel<true>
                <<<total_ctas, 256, 0, stream>>>(args, freq_tbl, blocks_grid);
        } else {
            qsa_prepare_index_blocks_kernel<false>
                <<<total_ctas, 256, 0, stream>>>(args, freq_tbl, blocks_grid);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x_attn
