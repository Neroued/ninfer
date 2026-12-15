#include "shared/sm12x/attention/qsa/launch.h"

#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "shared/cuda/primitives/convert.cuh"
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

template <bool BoundedPhase>
__device__ __forceinline__ float2 mrope_sincos_from_freq(double freq, std::int32_t pos) {
    const double phase = static_cast<double>(pos) * freq;
    float s, c;
    if constexpr (BoundedPhase) {
        constexpr double kInv2Pi = 0.15915494309189533577;
        constexpr double kTwoPi  = 6.2831853071795864769;
        const float red          = static_cast<float>(phase - nearbyint(phase * kInv2Pi) * kTwoPi);
        __sincosf(red, &s, &c);
    } else {
        if (fabs(phase) <= 2147483647.0) {
            constexpr double kInv2Pi = 0.15915494309189533577;
            constexpr double kTwoPi  = 6.2831853071795864769;
            const float red = static_cast<float>(phase - nearbyint(phase * kInv2Pi) * kTwoPi);
            __sincosf(red, &s, &c);
        } else {
            double sd, cd;
            sincos(phase, &sd, &cd);
            s = static_cast<float>(sd);
            c = static_cast<float>(cd);
        }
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

// Coalesced 128-bit (D=256) / 64-bit (D=128) vectorized Offset RMSNorm + Interleaved 3D M-RoPE.
// Lane holds contiguous [lane*N .. lane*N+N-1]; rotary pair (d, d+32) maps to lane ^ (32/N).
template <int D, bool Vec16>
__device__ __forceinline__ void
vector_norm_rotate(const __nv_bfloat16* input, const __nv_bfloat16* weight, float eps,
                   const float2* coeffs, int lane, float (&x)[D / 32]) {
    static_assert(D == 128 || D == 256);
    constexpr int kN = D / 32;
    if constexpr (Vec16) {
        if constexpr (kN == 8) {
            const uint4 a   = __ldg(reinterpret_cast<const uint4*>(input) + lane);
            const float2 f0 = common::bf16x2_bits_to_float2(a.x);
            const float2 f1 = common::bf16x2_bits_to_float2(a.y);
            const float2 f2 = common::bf16x2_bits_to_float2(a.z);
            const float2 f3 = common::bf16x2_bits_to_float2(a.w);
            x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
            x[4] = f2.x; x[5] = f2.y; x[6] = f3.x; x[7] = f3.y;
        } else {
            const uint2 a   = __ldg(reinterpret_cast<const uint2*>(input) + lane);
            const float2 f0 = common::bf16x2_bits_to_float2(a.x);
            const float2 f1 = common::bf16x2_bits_to_float2(a.y);
            x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kN; ++j) { x[j] = __bfloat162float(__ldg(input + lane * kN + j)); }
    }

    float w[kN];
    if constexpr (Vec16) {
        if constexpr (kN == 8) {
            const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(weight) + lane);
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            w[0] = w0.x; w[1] = w0.y; w[2] = w1.x; w[3] = w1.y;
            w[4] = w2.x; w[5] = w2.y; w[6] = w3.x; w[7] = w3.y;
        } else {
            const uint2 wv  = __ldg(reinterpret_cast<const uint2*>(weight) + lane);
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            w[0] = w0.x; w[1] = w0.y; w[2] = w1.x; w[3] = w1.y;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kN; ++j) { w[j] = __bfloat162float(__ldg(weight + lane * kN + j)); }
    }

    const float inv = warp_rms_inv<D>(x, eps);
#pragma unroll
    for (int j = 0; j < kN; ++j) { x[j] = (x[j] * inv) * (1.0F + w[j]); }

#pragma unroll
    for (int j = 0; j < kN; ++j) {
        const float mate = __shfl_xor_sync(common::kFullWarpMask, x[j], 32 / kN);
        if (lane * kN < 64) {
            const float2 sc = coeffs[(lane * kN + j) & 31];
            x[j]            = x[j] * sc.y + (lane * kN < 32 ? -mate * sc.x : mate * sc.x);
        }
    }
}

template <int D, bool Vec16>
__device__ __forceinline__ void
store_vector_head(const float (&x)[D / 32], __nv_bfloat16* output, int lane) {
    constexpr int kN = D / 32;
    if constexpr (Vec16) {
        if constexpr (kN == 8) {
            common::store_vec(output + lane * 8,
                              make_uint4(common::pack_bf16x2(x[0], x[1]),
                                         common::pack_bf16x2(x[2], x[3]),
                                         common::pack_bf16x2(x[4], x[5]),
                                         common::pack_bf16x2(x[6], x[7])));
        } else {
            common::store_vec(output + lane * 4,
                              make_uint2(common::pack_bf16x2(x[0], x[1]),
                                         common::pack_bf16x2(x[2], x[3])));
        }
    } else {
#pragma unroll
        for (int j = 0; j < kN; ++j) { output[lane * kN + j] = __float2bfloat16_rn(x[j]); }
    }
}

template <bool BoundedPhase, bool IsRagged, bool Vec16>
__device__ __forceinline__ void
prepare_pool_warp(const QsaPrepareLaunchArgs& a, const QsaPrepareInvFreq& freq_tbl, int seg,
                  int seq_start, int pos, int lane) {
    if ((pos & 3) != 3 || a.num_seqs <= 0) { return; }
    const int F0 = a.positions[seq_start];
    if (F0 < 0) { return; }

    const int g                = pos >> 2;
    const int p0               = pos - 3;
    const std::int64_t src_off = a.before.src_offsets[seg];
    const bool has_before = (src_off != static_cast<std::int64_t>(context::kInvalidByteOffset));
    const __nv_bfloat16* before_raw =
        has_before ? reinterpret_cast<const __nv_bfloat16*>(a.before.arena_base + src_off +
                                                            a.before.raw_keys_off)
                   : nullptr;
    const std::int32_t* before_rope =
        has_before ? reinterpret_cast<const std::int32_t*>(a.before.arena_base + src_off +
                                                           a.before.first_rope_off)
                   : nullptr;
    const auto* proj_ik     = static_cast<const __nv_bfloat16*>(a.proj_index_key);
    const auto* ik_w        = static_cast<const __nv_bfloat16*>(a.index_key_norm);
    const int before_base   = F0 - (F0 & 3);
    const std::int32_t trow = a.table_rows[seg];

    const int ax = lane % 3;
    const std::int32_t rho_ax =
        (p0 < F0) ? (has_before ? __ldg(before_rope + ax) : 0)
                  : load_rope_coord(a, seg, p0 - F0, seq_start + (p0 - F0), ax);
    const float2 my_sc = mrope_sincos_from_freq<BoundedPhase>(freq_tbl.inv[lane], rho_ax);

    // Mean of 4 raw keys rounded to BF16 BEFORE offset RMSNorm (exact contract!)
    float acc[4]{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = p0 + k;
        const __nv_bfloat16* src = nullptr;
        if (p < F0) {
            if (has_before) { src = before_raw + (p - before_base) * 128; }
        } else {
            src = proj_ik + (static_cast<std::int64_t>(seq_start) + (p - F0)) * 128;
        }
        if (src != nullptr) {
            if constexpr (Vec16) {
                const uint2 v   = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                const float2 f0 = common::bf16x2_bits_to_float2(v.x);
                const float2 f1 = common::bf16x2_bits_to_float2(v.y);
                acc[0] += f0.x;
                acc[1] += f0.y;
                acc[2] += f1.x;
                acc[3] += f1.y;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[j] += __bfloat162float(__ldg(src + lane * 4 + j)); }
            }
        }
    }

    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { x[j] = __bfloat162float(__float2bfloat16_rn(acc[j] * 0.25F)); }

    const float inv = warp_rms_inv<128>(x, a.rms_epsilon);
    if constexpr (Vec16) {
        const uint2 wv  = __ldg(reinterpret_cast<const uint2*>(ik_w) + lane);
        const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
        const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
        x[0] = (x[0] * inv) * (1.0F + w0.x);
        x[1] = (x[1] * inv) * (1.0F + w0.y);
        x[2] = (x[2] * inv) * (1.0F + w1.x);
        x[3] = (x[3] * inv) * (1.0F + w1.y);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = (x[j] * inv) * (1.0F + __bfloat162float(__ldg(ik_w + lane * 4 + j)));
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float mate = __shfl_xor_sync(common::kFullWarpMask, x[j], 8);
        const int idx    = (lane * 4 + j) & 31;
        const float sc_x = __shfl_sync(common::kFullWarpMask, my_sc.x, idx);
        const float sc_y = __shfl_sync(common::kFullWarpMask, my_sc.y, idx);
        if (lane * 4 < 64) {
            x[j] = x[j] * sc_y + (lane * 4 < 32 ? -mate * sc_x : mate * sc_x);
        }
    }

    const std::uint32_t page_idx = static_cast<std::uint32_t>(g) >> 4;
    const std::uint32_t slot     = static_cast<std::uint32_t>(g) & 15U;
    std::uint8_t* pg             = resolve_index_page_mut(a.index_desc, trow, page_idx);
    if (pg != nullptr) {
        auto* dst = reinterpret_cast<__nv_bfloat16*>(pg + a.index_desc.key_data_off) +
                    static_cast<std::size_t>(slot) * 128;
        common::store_vec(dst + lane * 4, make_uint2(common::pack_bf16x2(x[0], x[1]),
                                                     common::pack_bf16x2(x[2], x[3])));
    }
}

// ============================================================================
// SINGLE-KERNEL ROLE-PARALLEL QSA PREPARE:
//   Each warp owns 1 head or role (Q heads, 4 IQ heads, KV heads, or raw_task).
//   Tokens split across `groups` CTAs of `Warps` warps (4 for small Q, 8 for large Q),
//   computing M-RoPE sin/cos ONCE per CTA (warp 0 -> SMEM) and pooling 4-token index
//   blocks inline on the `raw_task` warp when `(pos & 3) == 3` — ZERO second kernel!
// ============================================================================
template <int Warps, bool HasQueries, bool HasRecords, bool IsRagged, bool BoundedPhase,
          bool Vec16>
__global__ __launch_bounds__(Warps * 32) void qsa_prepare_role_kernel(
    const __grid_constant__ QsaPrepareLaunchArgs a,
    const __grid_constant__ QsaPrepareInvFreq freq_tbl, int groups) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int q     = static_cast<int>(blockIdx.x) / groups;
    const int group = static_cast<int>(blockIdx.x) % groups;
    const int task  = group * Warps + warp;

    const int key_task = HasQueries ? (a.query_heads + kQsaIndexHeads) : 0;
    const int raw_task = key_task + a.kv_heads;
    if (group * Warps > raw_task) { return; }

    int seg       = 0;
    int t         = 0;
    int seq_start = 0;
    if constexpr (!IsRagged) {
        seg       = q / a.tokens;
        t         = q - seg * a.tokens;
        seq_start = seg * a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) {
            if constexpr (HasQueries) {
                if (task < a.query_heads) {
                    const auto h = static_cast<std::int64_t>(q) * a.query_heads + task;
                    const float zeros[8]{};
                    store_vector_head<256, Vec16>(
                        zeros, static_cast<__nv_bfloat16*>(a.out_query) + h * 256, lane);
                } else if (task < key_task) {
                    const auto h = static_cast<std::int64_t>(q) * kQsaIndexHeads + task - a.query_heads;
                    const float zeros[4]{};
                    store_vector_head<128, Vec16>(
                        zeros, static_cast<__nv_bfloat16*>(a.out_index_query) + h * 128, lane);
                }
            }
            return;
        }
    } else {
        seg       = locate_ragged_seq_prep(a.cu_seqlens, a.num_seqs, q);
        seq_start = a.cu_seqlens[seg];
        t         = q - seq_start;
    }

    const int pos = a.positions[q];
    if (pos < 0) { return; }

    __shared__ float2 coeff_s[32];
    __shared__ __align__(16) __nv_bfloat16 kv_smem[Warps][256];

    const bool need_coeff = (group * Warps < raw_task);
    if (need_coeff) {
        if (tid < 32) {
            const std::int32_t rho = load_rope_coord(a, seg, t, q, lane % 3);
            coeff_s[lane]          = mrope_sincos_from_freq<BoundedPhase>(freq_tbl.inv[lane], rho);
        }
        __syncthreads();
    }

    if constexpr (HasQueries) {
        if (task < a.query_heads) {
            const std::int64_t off = (static_cast<std::int64_t>(q) * a.query_heads + task) * 256;
            const auto* q_in       = static_cast<const __nv_bfloat16*>(a.proj_query) + off;
            auto* q_out            = static_cast<__nv_bfloat16*>(a.out_query) + off;
            const auto* q_w        = static_cast<const __nv_bfloat16*>(a.query_norm);
            float x[8];
            vector_norm_rotate<256, Vec16>(q_in, q_w, a.rms_epsilon, coeff_s, lane, x);
            store_vector_head<256, Vec16>(x, q_out, lane);
            return;
        }
        if (task < key_task) {
            const int ih           = task - a.query_heads;
            const std::int64_t off = (static_cast<std::int64_t>(q) * kQsaIndexHeads + ih) * 128;
            const auto* iq_in      = static_cast<const __nv_bfloat16*>(a.proj_index_query) + off;
            auto* iq_out           = static_cast<__nv_bfloat16*>(a.out_index_query) + off;
            const auto* iq_w       = static_cast<const __nv_bfloat16*>(a.index_query_norm);
            float x[4];
            vector_norm_rotate<128, Vec16>(iq_in, iq_w, a.rms_epsilon, coeff_s, lane, x);
            store_vector_head<128, Vec16>(x, iq_out, lane);
            return;
        }
    }

    if (task < raw_task) {
        const int h                  = task - key_task;
        const std::int32_t table_row = a.table_rows[seg];
        const std::uint32_t page_idx = static_cast<std::uint32_t>(pos) >> a.main_desc.page_shift;
        const std::uint32_t tok_in_p = static_cast<std::uint32_t>(pos) & a.main_desc.page_mask;
        const std::uint64_t pg_off =
            resolve_logical_page_offset_any(a.main_desc, table_row, page_idx);
        if (pg_off != context::kInvalidByteOffset) {
            std::uint8_t* page_ptr = a.main_desc.arena_base + pg_off;
            const std::int64_t off = (static_cast<std::int64_t>(q) * a.kv_heads + h) * 256;
            const auto* k_in       = static_cast<const __nv_bfloat16*>(a.proj_key) + off;
            const auto* v_in       = static_cast<const __nv_bfloat16*>(a.proj_value) + off;
            const auto* k_w        = static_cast<const __nv_bfloat16*>(a.key_norm);
            float x[8];
            vector_norm_rotate<256, Vec16>(k_in, k_w, a.rms_epsilon, coeff_s, lane, x);
            store_vector_head<256, true>(x, kv_smem[warp], lane);
            __syncwarp();
            kv_write_plane_warp(kv_smem[warp], page_ptr, a.main_desc.k_data_off,
                                a.main_desc.k_scale_off, a.k_quant, /*store_as_f16=*/false,
                                a.hadamard_k, 256, h, tok_in_p, a.main_desc.block_tokens, lane);
            kv_write_plane_warp(v_in, page_ptr, a.main_desc.v_data_off, a.main_desc.v_scale_off,
                                a.v_quant, a.v_is_f16, a.hadamard_v, 256, h, tok_in_p,
                                a.main_desc.block_tokens, lane);
        }
        return;
    }

    if (task == raw_task) {
        prepare_pool_warp<BoundedPhase, IsRagged, Vec16>(a, freq_tbl, seg, seq_start, pos, lane);
        if constexpr (HasRecords) {
            std::int64_t dst_col = q;
            if constexpr (!IsRagged) {
                const int off = (a.rec_offsets != nullptr) ? a.rec_offsets[seg] : 0;
                const int col = off + t;
                if (col < 0 || col >= a.record_cols) { return; }
                dst_col = static_cast<std::int64_t>(seg) * a.record_cols + col;
            }
            const auto* ik_src = static_cast<const __nv_bfloat16*>(a.proj_index_key) +
                                 static_cast<std::int64_t>(q) * 128;
            auto* rec_k = static_cast<__nv_bfloat16*>(a.rec_raw_keys) + dst_col * 128;
            common::store_vec(rec_k + lane * 4, common::load_vec<uint2>(ik_src + lane * 4));
            if (lane < 3) {
                a.rec_rope_positions[dst_col * 3 + lane] = load_rope_coord(a, seg, t, q, lane);
            }
        }
    }
}

const QsaPrepareInvFreq& get_cached_inv_freq(float rope_theta) {
    thread_local float cached_theta = -1.0F;
    thread_local QsaPrepareInvFreq cached{};
    if (cached_theta != rope_theta) {
        const double theta = static_cast<double>(rope_theta);
        for (int i = 0; i < 32; ++i) {
            cached.inv[i] = std::pow(theta, -2.0 * static_cast<double>(i) / 64.0);
        }
        cached_theta = rope_theta;
    }
    return cached;
}

bool ptr_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

} // namespace

void launch_qsa_prepare(const QsaPrepareLaunchArgs& args, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (Q <= 0) { return; }

    const QsaPrepareInvFreq& freq_tbl = get_cached_inv_freq(args.rope_theta);
    const bool bounded_phase          = (args.rope_theta >= 1.0F);
    const bool vec16 =
        ptr_aligned16(args.proj_key) && ptr_aligned16(args.key_norm) &&
        ptr_aligned16(args.proj_index_key) && ptr_aligned16(args.index_key_norm) &&
        (!args.has_queries || (ptr_aligned16(args.proj_query) && ptr_aligned16(args.out_query) &&
                               ptr_aligned16(args.query_norm) &&
                               ptr_aligned16(args.proj_index_query) &&
                               ptr_aligned16(args.out_index_query) &&
                               ptr_aligned16(args.index_query_norm)));

    const int total_tasks = (args.has_queries ? (args.query_heads + kQsaIndexHeads) : 0) +
                            args.kv_heads + 1;
    const bool use_w8 = (Q >= 256 && total_tasks >= 8);

    const auto dispatch_final = [&]<int Warps, bool HasQ, bool HasRec, bool Rag, bool Bnd,
                                    bool V16>() {
        const int groups = (total_tasks + Warps - 1) / Warps;
        const unsigned grid = static_cast<unsigned>(Q * groups);
        qsa_prepare_role_kernel<Warps, HasQ, HasRec, Rag, Bnd, V16>
            <<<grid, Warps * 32, 0, stream>>>(args, freq_tbl, groups);
        CUDA_CHECK(cudaGetLastError());
    };
    const auto dispatch_v = [&]<int Warps, bool HasQ, bool HasRec, bool Rag>() {
        if (bounded_phase && vec16) {
            dispatch_final.template operator()<Warps, HasQ, HasRec, Rag, true, true>();
        } else {
            dispatch_final.template operator()<Warps, HasQ, HasRec, Rag, false, false>();
        }
    };
    const auto dispatch_q = [&]<int Warps>() {
        if (args.has_queries) {
            if (args.has_records) {
                if (args.is_ragged) { dispatch_v.template operator()<Warps, true, true, true>(); }
                else                { dispatch_v.template operator()<Warps, true, true, false>(); }
            } else {
                if (args.is_ragged) { dispatch_v.template operator()<Warps, true, false, true>(); }
                else                { dispatch_v.template operator()<Warps, true, false, false>(); }
            }
        } else {
            if (args.has_records) {
                if (args.is_ragged) { dispatch_v.template operator()<Warps, false, true, true>(); }
                else                { dispatch_v.template operator()<Warps, false, true, false>(); }
            } else {
                if (args.is_ragged) { dispatch_v.template operator()<Warps, false, false, true>(); }
                else                { dispatch_v.template operator()<Warps, false, false, false>(); }
            }
        }
    };
    if (use_w8) { dispatch_q.template operator()<8>(); }
    else        { dispatch_q.template operator()<4>(); }
}

} // namespace ninfer::ops::sm12x_attn
