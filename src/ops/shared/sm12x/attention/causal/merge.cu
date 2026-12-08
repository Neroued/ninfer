#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/sm12x/attention/causal/grouped_mma.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {

__device__ __forceinline__ void append_one_kv_row_warp(
    const __nv_bfloat16* __restrict__ k_row, const __nv_bfloat16* __restrict__ v_row, int D,
    int kv_head, std::uint32_t tip, std::uint32_t block_tokens, common::KvCodecKind codec,
    const PagedKvDeviceDesc& paged, std::uint64_t poff, bool had_k, bool had_v, int lane) {
    std::uint8_t* page_ptr = paged.arena_base + poff;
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
    kv_write_plane_warp(k_row, page_ptr, paged.k_data_off, paged.k_scale_off, kq, false, had_k, D,
                        kv_head, tip, block_tokens, lane);
    kv_write_plane_warp(v_row, page_ptr, paged.v_data_off, paged.v_scale_off, vq, paged.v_is_f16,
                        had_v, D, kv_head, tip, block_tokens, lane);
}

__global__ void causal_append_batched_kernel(CausalBatchedLaunchArgs args) {
    const int unit  = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int b     = static_cast<int>(blockIdx.y);
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int kv_h  = args.geom.kv_heads;
    const int width = args.width;
    const int valid = causal_seq_valid(args, b);
    if (unit >= width * kv_h) { return; }
    const int tok = unit / kv_h;
    const int h   = unit - tok * kv_h;
    if (tok >= valid) { return; }

    const int pos = args.pos[static_cast<std::int64_t>(b) * width + tok];
    if (pos < 0) { return; }
    const std::uint32_t lp   = static_cast<std::uint32_t>(pos) >> args.paged.page_shift;
    const std::uint32_t tip  = static_cast<std::uint32_t>(pos) & args.paged.page_mask;
    const std::uint64_t poff = resolve_logical_page_offset_any(args.paged, args.tbl_rows[b], lp);
    if (poff == context::kInvalidByteOffset) { return; }

    const int D = args.geom.head_dim;
    const std::int64_t off =
        ((static_cast<std::int64_t>(b) * width + tok) * kv_h + h) * D;
    append_one_kv_row_warp(args.k_in + off, args.v_in + off, D, h, tip, args.paged.block_tokens,
                           args.codec, args.paged, poff, args.mod.hadamard_k, args.mod.hadamard_v,
                           lane);
}

__global__ void causal_append_ragged_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ positions, int num_seqs, int total_tokens, int D, int kv_heads,
    common::KvCodecKind codec, PagedKvDeviceDesc paged, bool had_k, bool had_v) {
    const std::int64_t unit =
        static_cast<std::int64_t>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (unit >= static_cast<std::int64_t>(total_tokens) * kv_heads) { return; }
    const int tok = static_cast<int>(unit / kv_heads);
    const int h   = static_cast<int>(unit - static_cast<std::int64_t>(tok) * kv_heads);

    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= tok) { lo = mid; }
        else { hi = mid; }
    }
    const int pos = positions[tok];
    if (pos < 0) { return; }
    const std::uint32_t lp   = static_cast<std::uint32_t>(pos) >> paged.page_shift;
    const std::uint32_t tip  = static_cast<std::uint32_t>(pos) & paged.page_mask;
    const std::uint64_t poff = resolve_logical_page_offset_any(paged, table_rows[lo], lp);
    if (poff == context::kInvalidByteOffset) { return; }

    const std::int64_t off = (static_cast<std::int64_t>(tok) * kv_heads + h) * D;
    append_one_kv_row_warp(k + off, v + off, D, h, tip, paged.block_tokens, codec, paged, poff,
                           had_k, had_v, lane);
}

// Adaptive PDL-dependent partial merge kernel for causal_paged_attention (batched):
// - SplitParallel == true  (total_rows <= 512): 4 warps cooperate over splits for 1 (qh, tok, b) row.
// - SplitParallel == false (total_rows >  512): 4 warps each own 1 (qh, tok) row (4x fewer CTAs!).
template <bool SplitParallel>
__launch_bounds__(128, 2) __global__ void causal_batched_merge_kernel(CausalBatchedLaunchArgs args,
                                                                      bool tiled_mode) {
    constexpr int kWarps = 4;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int D          = args.geom.head_dim;
    const int q_heads    = args.geom.query_heads;
    const int width      = args.width;

    __shared__ DeviceSplitPoolSmem pool_smem;
    if (!tiled_mode) {
        populate_split_pool_smem(pool_smem, args.split, args.batch, tid,
                                 [&](int idx) { return causal_seq_visible_tiles(args, idx); });
    }

    auto get_splits = [&](int b, int& num_splits, int& partial_base) {
        if (tiled_mode) {
            const int tiles = causal_seq_visible_tiles(args, 0);
            num_splits      = max(
                1, min(args.split.pool_splits, tiles / max(1, args.split.min_tiles_per_split)));
            partial_base = 0;
        } else {
            num_splits   = pool_smem.splits[b];
            partial_base = pool_smem.offsets[b];
        }
    };

    if constexpr (SplitParallel) {
        const int qh    = static_cast<int>(blockIdx.x);
        const int bt    = static_cast<int>(blockIdx.y);
        const int b     = bt / width;
        const int tok   = bt - b * width;
        const int valid = causal_seq_valid(args, b);

        const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * width * q_heads * D;
        const std::int64_t row_off     = static_cast<std::int64_t>(tok) * q_heads + qh;
        __nv_bfloat16* dst             = args.out + q_batch_off + row_off * D;
        const __nv_bfloat16* gptr =
            args.mod.output_gate != nullptr ? (args.mod.output_gate + q_batch_off + row_off * D)
                                            : nullptr;
        float* lse_ptr =
            args.mod.lse_out != nullptr
                ? (args.mod.lse_out + static_cast<std::int64_t>(b) * width * q_heads + row_off)
                : nullptr;

        if (valid <= 0 || tok >= valid) {
            for (int d = tid; d < D; d += 128) { dst[d] = __float2bfloat16_rn(0.0F); }
            if (lse_ptr != nullptr && tid == 0) { *lse_ptr = -CUDART_INF_F; }
            return;
        }
        int num_splits = 1, partial_base = 0;
        get_splits(b, num_splits, partial_base);
        if (num_splits <= 1) { return; }

        ninfer::pdl::wait_for_dependencies();

        float w_m = -CUDART_INF_F;
        for (int s = warp; s < num_splits; s += kWarps) {
            const std::int64_t prow = causal_partial_row(partial_base + s, tok, qh, width, q_heads);
            w_m                     = fmaxf(w_m, args.partials.m[prow]);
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
        for (int s = warp; s < num_splits; s += kWarps) {
            const std::int64_t prow = causal_partial_row(partial_base + s, tok, qh, width, q_heads);
            const float ms          = args.partials.m[prow];
            const float ls          = args.partials.l[prow];
            if (!(ls > 0.0F && isfinite(ms))) { continue; }
            const float w    = __expf(ms - m_global);
            l_part           = fmaf(ls, w, l_part);
            const float* src = args.partials.acc + prow * D;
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

        const float l_global = s_wl[0] + s_wl[1] + s_wl[2] + s_wl[3];
        const float inv_l    = l_global > 0.0F ? (1.0F / l_global) : 0.0F;
        if (D == 256 && args.mod.hadamard_v) {
            if (warp == 0) {
                float vals[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = lane * 8 + i;
                    vals[i] =
                        (s_wacc[d] + s_wacc[256 + d] + s_wacc[512 + d] + s_wacc[768 + d]) * inv_l;
                }
                hadamard_d256_warp_contiguous(vals, lane);
                if (gptr != nullptr) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        vals[i] *= common::sigmoid(__bfloat162float(gptr[lane * 8 + i]));
                    }
                }
                common::store_vec(dst + lane * 8,
                                  make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                             common::pack_bf16x2(vals[2], vals[3]),
                                             common::pack_bf16x2(vals[4], vals[5]),
                                             common::pack_bf16x2(vals[6], vals[7])));
            }
        } else {
            for (int d = tid; d < D; d += 128) {
                float val =
                    (s_wacc[d] + s_wacc[256 + d] + s_wacc[512 + d] + s_wacc[768 + d]) * inv_l;
                if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
                dst[d] = __float2bfloat16_rn(val);
            }
        }
        if (lse_ptr != nullptr && tid == 0) { *lse_ptr = natural_lse(m_global, l_global); }
    } else {
        const int b     = static_cast<int>(blockIdx.y);
        const int valid = causal_seq_valid(args, b);
        int num_splits = 1, partial_base = 0;
        get_splits(b, num_splits, partial_base);
        if (valid > 0 && num_splits <= 1) { return; }

        const int row_id  = static_cast<int>(blockIdx.x) * kWarps + warp;
        const int total_r = width * q_heads;
        if (row_id >= total_r) { return; }
        const int tok = row_id / q_heads;
        const int qh  = row_id - tok * q_heads;

        const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * total_r * D;
        __nv_bfloat16* dst             = args.out + q_batch_off + static_cast<std::int64_t>(row_id) * D;
        const __nv_bfloat16* gptr =
            args.mod.output_gate != nullptr
                ? (args.mod.output_gate + q_batch_off + static_cast<std::int64_t>(row_id) * D)
                : nullptr;
        float* lse_ptr =
            args.mod.lse_out != nullptr
                ? (args.mod.lse_out + static_cast<std::int64_t>(b) * total_r + row_id)
                : nullptr;

        if (valid <= 0 || tok >= valid) {
            for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
            if (lse_ptr != nullptr && lane == 0) { *lse_ptr = -CUDART_INF_F; }
            return;
        }

        ninfer::pdl::wait_for_dependencies();

        float m_global = -CUDART_INF_F;
        for (int s = 0; s < num_splits; ++s) {
            const std::int64_t prow = causal_partial_row(partial_base + s, tok, qh, width, q_heads);
            m_global                = fmaxf(m_global, args.partials.m[prow]);
        }
        float acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) { acc[c] = 0.0F; }
        float l_global = 0.0F;
        if (D == 256 && args.mod.hadamard_v) {
            for (int s = 0; s < num_splits; ++s) {
                const std::int64_t prow =
                    causal_partial_row(partial_base + s, tok, qh, width, q_heads);
                const float ms = args.partials.m[prow];
                const float ls = args.partials.l[prow];
                if (!(ls > 0.0F && isfinite(ms))) { continue; }
                const float w    = __expf(ms - m_global);
                l_global         = fmaf(ls, w, l_global);
                const float* src = args.partials.acc + prow * 256 + lane * 8;
                const float4 lo  = common::load_vec<float4>(src);
                const float4 hi  = common::load_vec<float4>(src + 4);
                acc[0] = fmaf(lo.x, w, acc[0]); acc[1] = fmaf(lo.y, w, acc[1]);
                acc[2] = fmaf(lo.z, w, acc[2]); acc[3] = fmaf(lo.w, w, acc[3]);
                acc[4] = fmaf(hi.x, w, acc[4]); acc[5] = fmaf(hi.y, w, acc[5]);
                acc[6] = fmaf(hi.z, w, acc[6]); acc[7] = fmaf(hi.w, w, acc[7]);
            }
            const float inv_l = l_global > 0.0F ? (1.0F / l_global) : 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[i] *= inv_l; }
            hadamard_d256_warp_contiguous(acc, lane);
            if (gptr != nullptr) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] *= common::sigmoid(__bfloat162float(gptr[lane * 8 + i]));
                }
            }
            common::store_vec(dst + lane * 8,
                              make_uint4(common::pack_bf16x2(acc[0], acc[1]),
                                         common::pack_bf16x2(acc[2], acc[3]),
                                         common::pack_bf16x2(acc[4], acc[5]),
                                         common::pack_bf16x2(acc[6], acc[7])));
        } else {
            for (int s = 0; s < num_splits; ++s) {
                const std::int64_t prow =
                    causal_partial_row(partial_base + s, tok, qh, width, q_heads);
                const float ms = args.partials.m[prow];
                const float ls = args.partials.l[prow];
                if (!(ls > 0.0F && isfinite(ms))) { continue; }
                const float w    = __expf(ms - m_global);
                l_global         = fmaf(ls, w, l_global);
                const float* src = args.partials.acc + prow * D;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { acc[c] = fmaf(src[d], w, acc[c]); }
                }
            }
            const float inv_l = l_global > 0.0F ? (1.0F / l_global) : 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    float val = acc[c] * inv_l;
                    if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
                    dst[d] = __float2bfloat16_rn(val);
                }
            }
        }
        if (lse_ptr != nullptr && lane == 0) { *lse_ptr = natural_lse(m_global, l_global); }
    }
}

} // namespace

void launch_causal_append_batched(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int units  = args.width * args.geom.kv_heads;
    const int blocks = common::div_up(units, 8);
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(args.batch), 1U);
    causal_append_batched_kernel<<<grid, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void launch_causal_append_ragged(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 const std::int32_t* cu_seqlens, const std::int32_t* table_rows,
                                 const std::int32_t* positions, std::int32_t num_seqs,
                                 std::int32_t total_tokens, AttentionHeadGeometry geom,
                                 common::KvCodecKind codec, const PagedKvDeviceDesc& paged,
                                 bool hadamard_k, bool hadamard_v, cudaStream_t stream) {
    const std::int64_t units = static_cast<std::int64_t>(total_tokens) * geom.kv_heads;
    const unsigned blocks    = static_cast<unsigned>((units + 7) / 8);
    causal_append_ragged_kernel<<<blocks, 256, 0, stream>>>(
        k, v, cu_seqlens, table_rows, positions, num_seqs, total_tokens, geom.head_dim,
        geom.kv_heads, codec, paged, hadamard_k, hadamard_v);
    CUDA_CHECK(cudaGetLastError());
}

void launch_causal_batched_merge(const CausalBatchedLaunchArgs& args, std::int32_t, std::int32_t,
                                 bool tiled_mode, cudaStream_t stream) {
    const std::int64_t total_rows =
        static_cast<std::int64_t>(args.batch) * args.width * args.geom.query_heads;
    if (total_rows <= 512) {
        const ninfer::pdl::LaunchConfig cfg{
            .grid = dim3(static_cast<unsigned>(args.geom.query_heads),
                         static_cast<unsigned>(args.batch * args.width), 1U),
            .block              = dim3(128U, 1U, 1U),
            .dynamic_smem_bytes = 0,
            .stream             = stream,
        };
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, causal_batched_merge_kernel<true>, args,
                                                 tiled_mode));
    } else {
        const unsigned gx =
            static_cast<unsigned>(common::div_up(args.width * args.geom.query_heads, 4));
        const ninfer::pdl::LaunchConfig cfg{
            .grid               = dim3(gx, static_cast<unsigned>(args.batch), 1U),
            .block              = dim3(128U, 1U, 1U),
            .dynamic_smem_bytes = 0,
            .stream             = stream,
        };
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, causal_batched_merge_kernel<false>, args,
                                                 tiled_mode));
    }
}

} // namespace ninfer::ops::sm12x_attn
