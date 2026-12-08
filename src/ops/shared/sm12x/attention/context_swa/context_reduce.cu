#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/sm12x/attention/context_swa/context_query_mma.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {

// Fast adaptive PDL-dependent partial merge kernel for context_query & cyclic_swa:
// - SplitParallel == true  (small B*T*Hq): 4 warps/CTA cooperate over splits for ONE (qh, tok, b) row.
// - SplitParallel == false (large B*T*Hq): 4 warps/CTA each own ONE (qh, tok) row (4x fewer CTAs,
//   runs populate_split_pool_smem once per 4 rows instead of once per row!).
template <bool SplitParallel>
__launch_bounds__(128, 2) __global__ void context_swa_reduce_kernel(ContextSwaLaunchArgs args) {
    constexpr int kWarps = 4;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int D          = args.geom.head_dim;
    const int q_heads    = args.geom.query_heads;
    const int tokens     = args.tokens;

    __shared__ DeviceSplitPoolSmem pool_smem;
    populate_split_pool_smem(pool_smem, args.split, args.batch, tid,
                             [&](int idx) { return seq_visible_tile_count(args, idx); });

    if constexpr (SplitParallel) {
        const int qh  = static_cast<int>(blockIdx.x);
        const int bt  = static_cast<int>(blockIdx.y);
        const int b   = bt / tokens;
        const int tok = bt - b * tokens;
        const int valid = args.valid[b];

        const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * tokens * q_heads * D;
        const std::int64_t row_off     = static_cast<std::int64_t>(tok) * q_heads + qh;
        __nv_bfloat16* dst             = args.out + q_batch_off + row_off * D;
        const __nv_bfloat16* gptr =
            args.mod.output_gate != nullptr ? (args.mod.output_gate + q_batch_off + row_off * D)
                                            : nullptr;
        float* lse_ptr =
            args.mod.lse_out != nullptr
                ? (args.mod.lse_out + static_cast<std::int64_t>(b) * tokens * q_heads + row_off)
                : nullptr;

        if (valid <= 0 || tok >= valid) {
            for (int d = tid; d < D; d += 128) { dst[d] = __float2bfloat16_rn(0.0F); }
            if (lse_ptr != nullptr && tid == 0) { *lse_ptr = -CUDART_INF_F; }
            return;
        }
        const int num_splits   = pool_smem.splits[b];
        const int partial_base = pool_smem.offsets[b];
        if (num_splits <= 1) { return; }

        ninfer::pdl::wait_for_dependencies();

        float w_m = -CUDART_INF_F;
        for (int s = warp; s < num_splits; s += kWarps) {
            const std::int64_t prow = partial_row_index(partial_base + s, tok, qh, tokens, q_heads);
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
            const std::int64_t prow = partial_row_index(partial_base + s, tok, qh, tokens, q_heads);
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
        for (int d = tid; d < D; d += 128) {
            float val = (s_wacc[d] + s_wacc[256 + d] + s_wacc[512 + d] + s_wacc[768 + d]) * inv_l;
            if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
            dst[d] = __float2bfloat16_rn(val);
        }
        if (lse_ptr != nullptr && tid == 0) { *lse_ptr = natural_lse(m_global, l_global); }
    } else {
        // 4 warps/CTA -> 4 output rows per CTA!
        const int b          = static_cast<int>(blockIdx.y);
        const int valid      = args.valid[b];
        const int num_splits = pool_smem.splits[b];
        const int base_split = pool_smem.offsets[b];
        if (valid > 0 && num_splits <= 1) { return; }

        const int row_id    = static_cast<int>(blockIdx.x) * kWarps + warp;
        const int total_r   = tokens * q_heads;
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
            const std::int64_t prow = partial_row_index(base_split + s, tok, qh, tokens, q_heads);
            m_global                = fmaxf(m_global, args.partials.m[prow]);
        }
        float acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) { acc[c] = 0.0F; }
        float l_global = 0.0F;
        for (int s = 0; s < num_splits; ++s) {
            const std::int64_t prow = partial_row_index(base_split + s, tok, qh, tokens, q_heads);
            const float ms          = args.partials.m[prow];
            const float ls          = args.partials.l[prow];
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
        if (lse_ptr != nullptr && lane == 0) { *lse_ptr = natural_lse(m_global, l_global); }
    }
}

} // namespace

void launch_context_swa_reduce(const ContextSwaLaunchArgs& args, std::int32_t, std::int32_t,
                               cudaStream_t stream) {
    const std::int64_t total_rows =
        static_cast<std::int64_t>(args.batch) * args.tokens * args.geom.query_heads;
    if (total_rows <= 512) {
        const ninfer::pdl::LaunchConfig cfg{
            .grid = dim3(static_cast<unsigned>(args.geom.query_heads),
                         static_cast<unsigned>(args.batch * args.tokens), 1U),
            .block              = dim3(128U, 1U, 1U),
            .dynamic_smem_bytes = 0,
            .stream             = stream,
        };
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, context_swa_reduce_kernel<true>, args));
    } else {
        const unsigned gx = static_cast<unsigned>(common::div_up(args.tokens * args.geom.query_heads, 4));
        const ninfer::pdl::LaunchConfig cfg{
            .grid               = dim3(gx, static_cast<unsigned>(args.batch), 1U),
            .block              = dim3(128U, 1U, 1U),
            .dynamic_smem_bytes = 0,
            .stream             = stream,
        };
        CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, context_swa_reduce_kernel<false>, args));
    }
}

} // namespace ninfer::ops::sm12x_attn
