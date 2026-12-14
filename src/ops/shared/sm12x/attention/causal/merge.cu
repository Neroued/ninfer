#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/sm12x/attention/causal/common_dev.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {
struct CausalVisibility {
    __device__ int batch(const CausalBatchedLaunchArgs& a) const {
        return a.ragged_short ? a.ragged_hdr[0] : a.batch;
    }

    __device__ int tiles(const CausalBatchedLaunchArgs& a, int b) const {
        // Decode has one contiguous position per row. Issue both metadata
        // reads independently, without indexing positions by valid_columns.
        if (a.width == 1 && !a.ragged_short && !a.mod.sliding_window) {
            const int pos = a.pos[b];
            return a.valid && !a.valid[b] ? 0 : 1 + pos / a.split.key_tile;
        }
        return causal_seq_visible_tiles(a, b);
    }

    __device__ int padded(const CausalBatchedLaunchArgs& a, int b) const {
        return a.valid && a.valid[b] < a.width;
    }
};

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
    ninfer::pdl::trigger_dependents();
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

} // namespace

void launch_split_pool(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    build_split_pool(args, CausalVisibility{}, stream);
    CUDA_CHECK(cudaGetLastError());
}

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


// ============================================================================
// Ultra-Fast 256-Thread 4-Way Split-Parallel float4 Stateless-Warp PDL Merge
// - For D=256 (64 float4s = 2 warps): 4 groups of 64 threads reduce 4 splits
//   concurrently with 128-bit LDG.E.128 loads, cutting B=1 85-split Merge from
//   14.4 us down to ~3 us!
// ============================================================================
namespace {

template <bool Log2Max>
__launch_bounds__(256) __global__
    void causal_stateless_merge_kernel(CausalBatchedLaunchArgs args) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = 8;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qh           = static_cast<int>(blockIdx.x);
    const int bt           = static_cast<int>(blockIdx.y + blockIdx.z * gridDim.y);
    const int width        = args.width;
    const int q_heads      = args.geom.query_heads;
    const int D            = args.geom.head_dim;
    const int b            = bt / width;
    const int tok          = bt - b * width;
    const int eff_batch    = args.ragged_short != nullptr ? args.ragged_hdr[0] : args.batch;
    if (eff_batch > kMaxDynamicPoolBatch && !args.split_plan->any_split &&
        !args.split_plan->any_padding) {
        return;
    }
    if (qh >= q_heads || b >= eff_batch || tok >= width) { return; }

    const int valid = causal_seq_valid(args, b);
    if (valid <= 0 || tok >= valid) {
        if (args.ragged_short == nullptr) {
            const std::int64_t row_off =
        (static_cast<std::int64_t>(causal_seq_q_start(args, b)) + tok) * q_heads + qh;
            if (tid < D) { args.out[row_off * D + tid] = __float2bfloat16_rn(0.0F); }
            if (args.mod.lse_out != nullptr && tid == 0) { args.mod.lse_out[row_off] = -CUDART_INF_F; }
        }
        return;
    }

    __shared__ int s_info[2]; // {num_splits, partial_base}
    if (eff_batch == 1 && args.split.uses_partials) {
        if (tid == 0) {
            const int tt = causal_seq_visible_tiles(args, 0);
            int ns       = 0;
            if (tt > 0) {
                const int by_t = tt / args.split.min_tiles_per_split;
                int c          = by_t < 1 ? 1 : by_t;
                if (c > args.split.max_splits_per_seq) { c = args.split.max_splits_per_seq; }
                ns = c < args.split.pool_splits ? c : args.split.pool_splits;
                if (ns < 1) { ns = 1; }
            }
            s_info[0] = ns;
            s_info[1] = 0;
        }
    } else if (eff_batch <= kMaxDynamicPoolBatch && args.split.uses_partials) {
        if (warp == 0) {
            const auto pool = compute_warp_split_pool(
                args.split, eff_batch, [&](int bi) { return causal_seq_visible_tiles(args, bi); });
            const auto r = pool.row(b);
            if (lane == 0) {
                s_info[0] = r.count;
                s_info[1] = r.offset;
            }
        }
    } else {
        if (tid == 0) {
            const auto r = args.split_plan->rows()[b];
            s_info[0]    = r.count;
            s_info[1]    = r.offset;
        }
    }
    __syncthreads();
    const int num_splits   = s_info[0];
    const int partial_base = s_info[1];
    if (num_splits <= 1) { return; }

    ninfer::pdl::wait_for_dependencies();

    __shared__ float s_weights[kThreads];
    __shared__ float s_wreduce[kWarps];
    __shared__ float s_scalars[2];
    __shared__ float s_gacc[4 * 256]; // 4 KiB for 4-way split-parallel float4 reduction

    float ms = -CUDART_INF_F;
    float ls = 0.0F;
    if (tid < num_splits) {
        const std::int64_t prow = causal_partial_row(partial_base + tid, tok, qh, width, q_heads);
        ms                      = args.partials.m[prow];
        ls                      = args.partials.l[prow];
    }
    float wm = common::warp_max(ms);
    if (lane == 0) { s_wreduce[warp] = wm; }
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < kWarps) ? s_wreduce[lane] : -CUDART_INF_F;
        bm       = common::warp_max(bm);
        if (lane == 0) { s_scalars[0] = bm; }
    }
    __syncthreads();
    const float m_global = s_scalars[0];

    float w = 0.0F;
    if (tid < num_splits && ls > 0.0F && isfinite(ms)) {
        w = Log2Max ? common::exp2_approx(ms - m_global) : __expf(ms - m_global);
    }
    s_weights[tid] = w;
    float wl       = common::warp_sum(ls * w);
    if (lane == 0) { s_wreduce[warp] = wl; }
    __syncthreads();
    if (warp == 0) {
        float bl = (lane < kWarps) ? s_wreduce[lane] : 0.0F;
        bl       = common::warp_sum(bl);
        if (lane == 0) { s_scalars[1] = bl; }
    }
    __syncthreads();

    const float l_global       = s_scalars[1];
    const float inv_l          = l_global > 0.0F ? __frcp_rn(l_global) : 0.0F;
    const std::int64_t row_off =
        (static_cast<std::int64_t>(causal_seq_q_start(args, b)) + tok) * q_heads + qh;
    __nv_bfloat16* dst         = args.out + row_off * D;
    const __nv_bfloat16* gptr =
        args.mod.output_gate != nullptr ? (args.mod.output_gate + row_off * D) : nullptr;
    float* lse_ptr = args.mod.lse_out != nullptr ? (args.mod.lse_out + row_off) : nullptr;

    if (D == 256) {
        // 4 groups x 64 threads, each thread owns float4 (4 contiguous D elements -> 256 floats/group)
        const int grp  = tid >> 6;  // 0..3
        const int vec4 = tid & 63;  // 0..63 -> d = vec4 * 4
        const int d4   = vec4 * 4;
        float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
        const std::int64_t base_prow = causal_partial_row(partial_base, tok, qh, width, q_heads);
        const std::int64_t stride_el = static_cast<std::int64_t>(width) * q_heads * 256;
        const float* base_ptr        = args.partials.acc + base_prow * 256 + d4;

        for (int s = grp; s < num_splits; s += 4) {
            const float ws = s_weights[s];
            if (ws != 0.0F) {
                const float4 v = *reinterpret_cast<const float4*>(base_ptr + s * stride_el);
                acc.x          = __fmaf_rn(v.x, ws, acc.x);
                acc.y          = __fmaf_rn(v.y, ws, acc.y);
                acc.z          = __fmaf_rn(v.z, ws, acc.z);
                acc.w          = __fmaf_rn(v.w, ws, acc.w);
            }
        }
        *reinterpret_cast<float4*>(s_gacc + grp * 256 + d4) = acc;
        __syncthreads();

        if (args.mod.hadamard_v) {
            if (warp == 0) {
                float vals[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = lane * 8 + i;
                    vals[i] =
                        (s_gacc[d] + s_gacc[256 + d] + s_gacc[512 + d] + s_gacc[768 + d]) * inv_l;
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
            // 128 threads write bf16x2 (coalesced 32-bit stores, full D=256)
            if (tid < 128) {
                const int d0 = tid * 2;
                float v0 =
                    (s_gacc[d0] + s_gacc[256 + d0] + s_gacc[512 + d0] + s_gacc[768 + d0]) * inv_l;
                float v1 = (s_gacc[d0 + 1] + s_gacc[256 + d0 + 1] + s_gacc[512 + d0 + 1] +
                            s_gacc[768 + d0 + 1]) *
                           inv_l;
                if (gptr != nullptr) {
                    const float2 gf = common::bf16x2_bits_to_float2(
                        *reinterpret_cast<const unsigned*>(gptr + d0));
                    v0 *= common::sigmoid(gf.x);
                    v1 *= common::sigmoid(gf.y);
                }
                *reinterpret_cast<unsigned*>(dst + d0) = common::pack_bf16x2(v0, v1);
            }
        }
    } else if (tid < D) {
        float acc = 0.0F;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = s_weights[s];
            if (ws != 0.0F) {
                const std::int64_t prow =
                    causal_partial_row(partial_base + s, tok, qh, width, q_heads);
                acc = __fmaf_rn(args.partials.acc[prow * D + tid], ws, acc);
            }
        }
        float val = acc * inv_l;
        if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[tid])); }
        dst[tid] = __float2bfloat16_rn(val);
    }
    if (lse_ptr != nullptr && tid == 0) {
        *lse_ptr = Log2Max ? natural_lse_from_log2(m_global, l_global)
                           : natural_lse(m_global, l_global);
    }
}

// High-Occupancy Vectorized Tiled Merge:
// - 256 threads = 8 warps; each warp independently reduces 1 (qh, tok) row with ZERO __syncthreads()
//   and ZERO SMEM!
// - Grid = (q_heads, div_up(width, 8)) -> e.g. 24 * 64 = 1,536 CTAs (9 waves) on W=512!
// - Exits in ~5 ns if num_splits <= 1 (zero PDL wait, zero DRAM traffic on P=0!).
// - Uses 128-bit float4 LDG.E.128 + STG.E.128 and register-only Hadamard for D=256!
template <bool Log2Max>
__launch_bounds__(256) __global__
    void causal_tiled_merge_kernel(CausalBatchedLaunchArgs args, int q_tile) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int qh      = static_cast<int>(blockIdx.x);
    const int width   = args.width;
    const int q_heads = args.geom.query_heads;
    const int D       = args.geom.head_dim;
    if (qh >= q_heads) { return; }

    int tok = 0, q0 = 0, q1 = 0, num_splits = 0, partial_base = 0;
    int partial_width = width;
    if (args.ragged_long != nullptr) {
        if (!args.ragged_hdr[3]) { return; }
        const int blocks_per_tile = q_tile >> 3;
        const int tile_idx        = static_cast<int>(blockIdx.y) / blocks_per_tile;
        const int local_t         = (static_cast<int>(blockIdx.y) - tile_idx * blocks_per_tile) * 8 + warp;
        if (tile_idx >= args.ragged_hdr[4]) { return; }
        const auto desc = args.ragged_long[args.ragged_long[tile_idx].merge_tile];
        num_splits      = desc.num_splits;
        partial_base    = desc.partial_base;
        partial_width   = q_tile;
        q0  = desc.q_start;
        q1  = min(q0 + q_tile, desc.seq_end);
        tok = q0 + local_t;
        if (tok >= q1) { return; }
    } else {
        const int live = causal_seq_valid(args, 0);
        tok            = static_cast<int>(blockIdx.y) * 8 + warp;
        if (tok >= live) { return; }
        const int q_block = tok / q_tile;
        q0                = q_block * q_tile;
        q1                = min(q0 + q_tile, live);
        const int base_p  = args.pos[0];
        const int bc      = args.split.key_tile;
        const int window  = static_cast<int>(args.mod.sliding_window);
        const int k_begin = window ? max(0, base_p + q0 + 1 - window) & ~(bc - 1) : 0;
        const int blocks  = common::div_up(base_p + q1 - k_begin, bc);
        num_splits        = min(args.split.pool_splits, blocks / args.split.min_tiles_per_split);
    }
    const int ptok = args.ragged_long ? tok - q0 : tok;
    if (num_splits <= 1) { return; }

    ninfer::pdl::wait_for_dependencies();

    // TiledMma num_splits <= 32: each lane loads one split's (m, l) in registers!
    float ms = -CUDART_INF_F;
    float ls = 0.0F;
    if (lane < num_splits) {
        const std::int64_t prow =
            causal_partial_row(partial_base + lane, ptok, qh, partial_width, q_heads);
        ms                      = args.partials.m[prow];
        ls                      = args.partials.l[prow];
    }
    const float m_global = common::warp_max(ms);
    float w_lane         = 0.0F;
    if (lane < num_splits && ls > 0.0F && isfinite(ms)) {
        w_lane = Log2Max ? common::exp2_approx(ms - m_global) : __expf(ms - m_global);
    }
    const float l_global = common::warp_sum(ls * w_lane);
    const float inv_l    = l_global > 0.0F ? __frcp_rn(l_global) : 0.0F;

    const std::int64_t row_off   = static_cast<std::int64_t>(tok) * q_heads + qh;
    const std::int64_t stride_el = static_cast<std::int64_t>(partial_width) * q_heads * D;
    __nv_bfloat16* dst           = args.out + row_off * D;
    const __nv_bfloat16* gptr =
        args.mod.output_gate != nullptr ? (args.mod.output_gate + row_off * D) : nullptr;

    if (D == 256) {
        const float* base_ptr =
            args.partials.acc +
            causal_partial_row(partial_base, ptok, qh, partial_width, q_heads) * 256 + lane * 8;
        float vals[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (int s = 0; s < num_splits; ++s) {
            const float ws = __shfl_sync(0xffffffffU, w_lane, s);
            if (ws != 0.0F) {
                const float* sp = base_ptr + static_cast<std::int64_t>(s) * stride_el;
                const float4 lo = common::load_vec<float4>(sp);
                const float4 hi = common::load_vec<float4>(sp + 4);
                vals[0] = __fmaf_rn(lo.x, ws, vals[0]);
                vals[1] = __fmaf_rn(lo.y, ws, vals[1]);
                vals[2] = __fmaf_rn(lo.z, ws, vals[2]);
                vals[3] = __fmaf_rn(lo.w, ws, vals[3]);
                vals[4] = __fmaf_rn(hi.x, ws, vals[4]);
                vals[5] = __fmaf_rn(hi.y, ws, vals[5]);
                vals[6] = __fmaf_rn(hi.z, ws, vals[6]);
                vals[7] = __fmaf_rn(hi.w, ws, vals[7]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
        if (args.mod.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
        if (gptr != nullptr) {
            const uint4 graw = common::load_vec<uint4>(gptr + lane * 8);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
            vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
            vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
            vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
            vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
        }
        common::store_vec(dst + lane * 8,
                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                     common::pack_bf16x2(vals[2], vals[3]),
                                     common::pack_bf16x2(vals[4], vals[5]),
                                     common::pack_bf16x2(vals[6], vals[7])));
    } else if (D == 128) {
        const float* base_ptr =
            args.partials.acc +
            causal_partial_row(partial_base, ptok, qh, partial_width, q_heads) * 128 + lane * 4;
        float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
        for (int s = 0; s < num_splits; ++s) {
            const float ws = __shfl_sync(0xffffffffU, w_lane, s);
            if (ws != 0.0F) {
                const float4 v =
                    common::load_vec<float4>(base_ptr + static_cast<std::int64_t>(s) * stride_el);
                acc.x = __fmaf_rn(v.x, ws, acc.x);
                acc.y = __fmaf_rn(v.y, ws, acc.y);
                acc.z = __fmaf_rn(v.z, ws, acc.z);
                acc.w = __fmaf_rn(v.w, ws, acc.w);
            }
        }
        float v0 = acc.x * inv_l, v1 = acc.y * inv_l, v2 = acc.z * inv_l, v3 = acc.w * inv_l;
        if (gptr != nullptr) {
            const uint2 graw = *reinterpret_cast<const uint2*>(gptr + lane * 4);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            v0 *= common::sigmoid(g0.x); v1 *= common::sigmoid(g0.y);
            v2 *= common::sigmoid(g1.x); v3 *= common::sigmoid(g1.y);
        }
        *reinterpret_cast<uint2*>(dst + lane * 4) =
            make_uint2(common::pack_bf16x2(v0, v1), common::pack_bf16x2(v2, v3));
    } else {
        for (int d = lane; d < D; d += 32) {
            float acc = 0.0F;
            for (int s = 0; s < num_splits; ++s) {
                const float ws = __shfl_sync(0xffffffffU, w_lane, s);
                if (ws != 0.0F) {
                    const std::int64_t prow =
                        causal_partial_row(partial_base + s, ptok, qh, partial_width, q_heads);
                    acc = __fmaf_rn(args.partials.acc[prow * D + d], ws, acc);
                }
            }
            float val = acc * inv_l;
            if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
            dst[d] = __float2bfloat16_rn(val);
        }
    }
    if (args.mod.lse_out != nullptr && lane == 0) {
        args.mod.lse_out[row_off] =
            Log2Max ? natural_lse_from_log2(m_global, l_global)
                    : natural_lse(m_global, l_global);
    }
}

} // namespace

void launch_causal_stateless_merge(const CausalBatchedLaunchArgs& args, bool log2_max,
                                   cudaStream_t stream) {
    const int rows = args.width * args.batch;
    const dim3 grid(static_cast<unsigned>(args.geom.query_heads),
                    static_cast<unsigned>(rows <= 65535 ? rows : args.width),
                    static_cast<unsigned>(rows <= 65535 ? 1 : args.batch));
    const ninfer::pdl::LaunchConfig cfg{grid, dim3(256), 0, stream};
    if (log2_max) {
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, causal_stateless_merge_kernel<true>, args));
    } else {
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, causal_stateless_merge_kernel<false>, args));
    }
}

void launch_causal_tiled_merge(const CausalBatchedLaunchArgs& args, int q_tile, bool log2_max,
                               cudaStream_t stream) {
    const unsigned gy = args.ragged_long != nullptr
                            ? static_cast<unsigned>(args.ragged_max_merges * (q_tile >> 3))
                            : static_cast<unsigned>(common::div_up(args.width, 8));
    const dim3 grid(static_cast<unsigned>(args.geom.query_heads), gy);
    const ninfer::pdl::LaunchConfig cfg{grid, dim3(256), 0, stream};
    if (log2_max) {
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, causal_tiled_merge_kernel<true>, args, q_tile));
    } else {
        CUDA_CHECK(
            ninfer::pdl::launch_dependent(cfg, causal_tiled_merge_kernel<false>, args, q_tile));
    }
}

} // namespace ninfer::ops::sm12x_attn
