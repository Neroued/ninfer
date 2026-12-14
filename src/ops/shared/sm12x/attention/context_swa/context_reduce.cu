#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/sm12x/attention/context_swa/context_query_mma.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {
struct ContextVisibility {
    __device__ int batch(const ContextSwaLaunchArgs& a) const { return a.batch; }

    __device__ int tiles(const ContextSwaLaunchArgs& a, int b) const {
        return seq_visible_tile_count(a, b);
    }

    __device__ int padded(const ContextSwaLaunchArgs& a, int b) const {
        return a.valid[b] < a.tokens;
    }
};

__device__ __forceinline__ void resolve_reduce_seq_splits(const ContextSwaLaunchArgs& args, int b,
                                                          int warp, int lane, int& num_splits,
                                                          int& partial_base, int (&s_bo)[2]) {
    if (args.batch == 1) {
        const int total = seq_visible_tile_count(args, 0);
        if (total <= 0) {
            num_splits   = 1;
            partial_base = 0;
            return;
        }
        const int by_t = total / max(1, args.split.min_tiles_per_split);
        int cap        = by_t < 1 ? 1 : by_t;
        if (cap > args.split.max_splits_per_seq) { cap = args.split.max_splits_per_seq; }
        num_splits   = cap < args.split.pool_splits ? cap : args.split.pool_splits;
        partial_base = 0;
        return;
    }
    if (args.batch <= kMaxDynamicPoolBatch) {
        if (warp == 0) {
            const auto pool = compute_warp_split_pool(
                args.split, args.batch, [&](int bi) { return seq_visible_tile_count(args, bi); });
            const auto r = pool.row(b);
            if (lane == 0) {
                s_bo[0] = r.count;
                s_bo[1] = r.offset;
            }
        }
        __syncthreads();
        num_splits   = s_bo[0];
        partial_base = s_bo[1];
        return;
    }
    const auto r = args.split_plan->rows()[b];
    num_splits   = r.count;
    partial_base = r.offset;
}

template <bool Log2Max>
__device__ __forceinline__ float exp_delta(float ms, float mg) {
    if constexpr (Log2Max) {
        return common::exp2_approx(ms - mg);
    } else {
        return __expf(ms - mg);
    }
}

template <bool Log2Max>
__device__ __forceinline__ float finish_lse(float mg, float lg) {
    if constexpr (Log2Max) {
        return (isfinite(mg) && lg > 0.0F) ? (mg * 0.6931471805599453F + __logf(lg))
                                           : -CUDART_INF_F;
    } else {
        return natural_lse(mg, lg);
    }
}

// Contiguous split-innermost D==128 PDL reducer:
//   partials layout: [tokens * q_heads, pool_splits] for m/l, [tokens * q_heads, pool_splits, 128]
//   for acc (normalized FP16 when Log2Max == true).
//   Every row's splits occupy a single 100% contiguous L2 stream:
//     - m & l: 1-2 coalesced 128B cache lines (vs 42 scattered lines!) + register-cached (1 read!)
//     - acc:   256 B/split contiguous stream -> full L2 hardware prefetcher saturation!
template <bool SplitParallel, bool Log2Max>
__launch_bounds__(128, 4) __global__ void context_swa_reduce_d128_kernel(
    ContextSwaLaunchArgs args) {
    if (args.split_plan && !args.split_plan->any_split && !args.split_plan->any_padding) { return; }
    constexpr int kWarps      = 4;
    constexpr int D           = 128;
    constexpr int kMaxCachedS = 128;
    constexpr unsigned kFull  = 0xffffffffU;
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid >> 5;
    const int lane            = tid & 31;
    const int q_heads         = args.geom.query_heads;
    const int tokens          = args.tokens;
    const int total_r         = tokens * q_heads;
    const int ps              = args.split.pool_splits;

    __shared__ int s_bo[2];

    if constexpr (SplitParallel) {
        const int b      = static_cast<int>(blockIdx.y);
        const int row_id = static_cast<int>(blockIdx.x);
        if (row_id >= total_r) { return; }
        const int tok   = row_id / q_heads;
        const int valid = args.valid[b];

        const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * total_r * D;
        __nv_bfloat16* dst             = args.out + q_batch_off + static_cast<std::int64_t>(row_id) * D;
        float* lse_ptr =
            args.mod.lse_out != nullptr
                ? (args.mod.lse_out + static_cast<std::int64_t>(b) * total_r + row_id)
                : nullptr;

        int num_splits = 1, base_split = 0;
        resolve_reduce_seq_splits(args, b, warp, lane, num_splits, base_split, s_bo);
        if (valid > 0 && num_splits <= 1) { return; }

        ninfer::pdl::wait_for_dependencies();

        if (valid <= 0 || tok >= valid) {
            if (warp == 0) {
                common::store_vec(dst + lane * 4, make_uint2(0U, 0U));
                if (lse_ptr != nullptr && lane == 0) { *lse_ptr = -CUDART_INF_F; }
            }
            return;
        }

        const std::int64_t base_prow = static_cast<std::int64_t>(row_id) * ps + base_split;
        const float* m_row           = args.partials.m + base_prow;
        const float* l_row           = args.partials.l + base_prow;

        __shared__ float s_w[kMaxCachedS];
        __shared__ float s_mg;
        __shared__ float s_lg;
        __shared__ float4 s_wacc[kWarps][32];

        if (warp == 0) {
            // Single coalesced load of m & l into registers (zero second global read!)
            float ms_r[2] = {-CUDART_INF_F, -CUDART_INF_F};
            float ls_r[2] = {0.0F, 0.0F};
            float local_m = -CUDART_INF_F;
            if (num_splits <= 64) {
                if (lane < num_splits) {
                    ms_r[0] = m_row[lane];
                    ls_r[0] = l_row[lane];
                    local_m = ms_r[0];
                }
                if (lane + 32 < num_splits) {
                    ms_r[1] = m_row[lane + 32];
                    ls_r[1] = l_row[lane + 32];
                    local_m = fmaxf(local_m, ms_r[1]);
                }
            } else {
                for (int s = lane; s < num_splits; s += 32) {
                    local_m = fmaxf(local_m, m_row[s]);
                }
            }
            const float mg = common::warp_max<32>(local_m, kFull);
            float local_l  = 0.0F;
            if (num_splits <= 64) {
                if (lane < num_splits) {
                    const float e =
                        (ls_r[0] > 0.0F && isfinite(ms_r[0])) ? exp_delta<Log2Max>(ms_r[0], mg) : 0.0F;
                    local_l   = fmaf(ls_r[0], e, local_l);
                    s_w[lane] = Log2Max ? (ls_r[0] * e) : e;
                }
                if (lane + 32 < num_splits) {
                    const float e =
                        (ls_r[1] > 0.0F && isfinite(ms_r[1])) ? exp_delta<Log2Max>(ms_r[1], mg) : 0.0F;
                    local_l        = fmaf(ls_r[1], e, local_l);
                    s_w[lane + 32] = Log2Max ? (ls_r[1] * e) : e;
                }
            } else {
                for (int s = lane; s < num_splits; s += 32) {
                    const float ms = m_row[s];
                    const float ls = l_row[s];
                    const float e  = (ls > 0.0F && isfinite(ms)) ? exp_delta<Log2Max>(ms, mg) : 0.0F;
                    local_l        = fmaf(ls, e, local_l);
                    if (s < kMaxCachedS) { s_w[s] = Log2Max ? (ls * e) : e; }
                }
            }
            const float lg = common::warp_sum<32>(local_l, kFull);
            if (lane == 0) {
                s_mg = mg;
                s_lg = lg;
            }
        }
        __syncthreads();

        const float mg    = s_mg;
        const float lg    = s_lg;
        const float inv_l = lg > 0.0F ? __frcp_rn(lg) : 0.0F;
        float4 acc        = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        if constexpr (Log2Max) {
            const __half* base_h =
                reinterpret_cast<const __half*>(args.partials.acc) + base_prow * D + lane * 4;
            for (int s = warp; s < num_splits; s += kWarps) {
                const float w = (s < kMaxCachedS) ? s_w[s] : [&]() {
                    const float ms = m_row[s];
                    const float ls = l_row[s];
                    return (ls > 0.0F && isfinite(ms)) ? (ls * exp_delta<true>(ms, mg)) : 0.0F;
                }();
                if (w > 0.0F) {
                    const uint2 raw = common::load_vec<uint2>(base_h + s * D);
                    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                    acc.x           = fmaf(lo.x, w, acc.x);
                    acc.y           = fmaf(lo.y, w, acc.y);
                    acc.z           = fmaf(hi.x, w, acc.z);
                    acc.w           = fmaf(hi.y, w, acc.w);
                }
            }
        } else {
            const float* base_f = args.partials.acc + base_prow * D + lane * 4;
            for (int s = warp; s < num_splits; s += kWarps) {
                const float w = (s < kMaxCachedS) ? s_w[s] : [&]() {
                    const float ms = m_row[s];
                    const float ls = l_row[s];
                    return (ls > 0.0F && isfinite(ms)) ? exp_delta<false>(ms, mg) : 0.0F;
                }();
                if (w > 0.0F) {
                    const float4 v = common::load_vec<float4>(base_f + s * D);
                    acc.x          = fmaf(v.x, w, acc.x);
                    acc.y          = fmaf(v.y, w, acc.y);
                    acc.z          = fmaf(v.z, w, acc.z);
                    acc.w          = fmaf(v.w, w, acc.w);
                }
            }
        }
        s_wacc[warp][lane] = acc;
        __syncthreads();

        if (warp == 0) {
            const float4 a1 = s_wacc[1][lane];
            const float4 a2 = s_wacc[2][lane];
            const float4 a3 = s_wacc[3][lane];
            float v0        = (acc.x + a1.x + a2.x + a3.x) * inv_l;
            float v1        = (acc.y + a1.y + a2.y + a3.y) * inv_l;
            float v2        = (acc.z + a1.z + a2.z + a3.z) * inv_l;
            float v3        = (acc.w + a1.w + a2.w + a3.w) * inv_l;
            if (args.mod.output_gate != nullptr) {
                const __nv_bfloat16* gp =
                    args.mod.output_gate + q_batch_off + static_cast<std::int64_t>(row_id) * D +
                    lane * 4;
                v0 *= common::sigmoid(__bfloat162float(gp[0]));
                v1 *= common::sigmoid(__bfloat162float(gp[1]));
                v2 *= common::sigmoid(__bfloat162float(gp[2]));
                v3 *= common::sigmoid(__bfloat162float(gp[3]));
            }
            common::store_vec(dst + lane * 4,
                              make_uint2(common::pack_bf16x2(v0, v1), common::pack_bf16x2(v2, v3)));
            if (lse_ptr != nullptr && lane == 0) { *lse_ptr = finish_lse<Log2Max>(mg, lg); }
        }
    } else {
        // 4 warps/CTA -> 4 independent output rows/CTA, ZERO __syncthreads()!
        const int b     = static_cast<int>(blockIdx.y);
        const int valid = args.valid[b];
        int num_splits = 1, base_split = 0;
        resolve_reduce_seq_splits(args, b, warp, lane, num_splits, base_split, s_bo);
        if (valid > 0 && num_splits <= 1) { return; }

        const int row_id = static_cast<int>(blockIdx.x) * kWarps + warp;
        if (row_id >= total_r) { return; }
        const int tok = row_id / q_heads;

        const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * total_r * D;
        __nv_bfloat16* dst             = args.out + q_batch_off + static_cast<std::int64_t>(row_id) * D;
        float* lse_ptr =
            args.mod.lse_out != nullptr
                ? (args.mod.lse_out + static_cast<std::int64_t>(b) * total_r + row_id)
                : nullptr;

        ninfer::pdl::wait_for_dependencies();

        if (valid <= 0 || tok >= valid) {
            common::store_vec(dst + lane * 4, make_uint2(0U, 0U));
            if (lse_ptr != nullptr && lane == 0) { *lse_ptr = -CUDART_INF_F; }
            return;
        }

        const std::int64_t base_prow = static_cast<std::int64_t>(row_id) * ps + base_split;
        const float* m_row           = args.partials.m + base_prow;
        const float* l_row           = args.partials.l + base_prow;

        __shared__ float s_w[kWarps][64];
        float ms_r[2] = {-CUDART_INF_F, -CUDART_INF_F};
        float ls_r[2] = {0.0F, 0.0F};
        float local_m = -CUDART_INF_F;
        if (num_splits <= 64) {
            if (lane < num_splits) {
                ms_r[0] = m_row[lane];
                ls_r[0] = l_row[lane];
                local_m = ms_r[0];
            }
            if (lane + 32 < num_splits) {
                ms_r[1] = m_row[lane + 32];
                ls_r[1] = l_row[lane + 32];
                local_m = fmaxf(local_m, ms_r[1]);
            }
        } else {
            for (int s = lane; s < num_splits; s += 32) { local_m = fmaxf(local_m, m_row[s]); }
        }
        const float m_global = common::warp_max<32>(local_m, kFull);
        float local_l        = 0.0F;
        if (num_splits <= 64) {
            if (lane < num_splits) {
                const float e = (ls_r[0] > 0.0F && isfinite(ms_r[0]))
                                    ? exp_delta<Log2Max>(ms_r[0], m_global)
                                    : 0.0F;
                local_l         = fmaf(ls_r[0], e, local_l);
                s_w[warp][lane] = Log2Max ? (ls_r[0] * e) : e;
            }
            if (lane + 32 < num_splits) {
                const float e = (ls_r[1] > 0.0F && isfinite(ms_r[1]))
                                    ? exp_delta<Log2Max>(ms_r[1], m_global)
                                    : 0.0F;
                local_l              = fmaf(ls_r[1], e, local_l);
                s_w[warp][lane + 32] = Log2Max ? (ls_r[1] * e) : e;
            }
        } else {
            for (int s = lane; s < num_splits; s += 32) {
                const float ms = m_row[s];
                const float ls = l_row[s];
                const float e  = (ls > 0.0F && isfinite(ms)) ? exp_delta<Log2Max>(ms, m_global) : 0.0F;
                local_l        = fmaf(ls, e, local_l);
                if (s < 64) { s_w[warp][s] = Log2Max ? (ls * e) : e; }
            }
        }
        const float l_global = common::warp_sum<32>(local_l, kFull);
        __syncwarp(kFull);

        float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        if constexpr (Log2Max) {
            const __half* base_h =
                reinterpret_cast<const __half*>(args.partials.acc) + base_prow * D + lane * 4;
            for (int s = 0; s < num_splits; ++s) {
                const float w = (s < 64) ? s_w[warp][s] : [&]() {
                    const float ms = m_row[s];
                    const float ls = l_row[s];
                    return (ls > 0.0F && isfinite(ms)) ? (ls * exp_delta<true>(ms, m_global)) : 0.0F;
                }();
                if (w > 0.0F) {
                    const uint2 raw = common::load_vec<uint2>(base_h + s * D);
                    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                    acc.x           = fmaf(lo.x, w, acc.x);
                    acc.y           = fmaf(lo.y, w, acc.y);
                    acc.z           = fmaf(hi.x, w, acc.z);
                    acc.w           = fmaf(hi.y, w, acc.w);
                }
            }
        } else {
            const float* base_f = args.partials.acc + base_prow * D + lane * 4;
            for (int s = 0; s < num_splits; ++s) {
                const float w = (s < 64) ? s_w[warp][s] : [&]() {
                    const float ms = m_row[s];
                    const float ls = l_row[s];
                    return (ls > 0.0F && isfinite(ms)) ? exp_delta<false>(ms, m_global) : 0.0F;
                }();
                if (w > 0.0F) {
                    const float4 v = common::load_vec<float4>(base_f + s * D);
                    acc.x          = fmaf(v.x, w, acc.x);
                    acc.y          = fmaf(v.y, w, acc.y);
                    acc.z          = fmaf(v.z, w, acc.z);
                    acc.w          = fmaf(v.w, w, acc.w);
                }
            }
        }
        const float inv_l = l_global > 0.0F ? __frcp_rn(l_global) : 0.0F;
        float v0          = acc.x * inv_l;
        float v1          = acc.y * inv_l;
        float v2          = acc.z * inv_l;
        float v3          = acc.w * inv_l;
        if (args.mod.output_gate != nullptr) {
            const __nv_bfloat16* gp =
                args.mod.output_gate + q_batch_off + static_cast<std::int64_t>(row_id) * D +
                lane * 4;
            v0 *= common::sigmoid(__bfloat162float(gp[0]));
            v1 *= common::sigmoid(__bfloat162float(gp[1]));
            v2 *= common::sigmoid(__bfloat162float(gp[2]));
            v3 *= common::sigmoid(__bfloat162float(gp[3]));
        }
        common::store_vec(dst + lane * 4,
                          make_uint2(common::pack_bf16x2(v0, v1), common::pack_bf16x2(v2, v3)));
        if (lse_ptr != nullptr && lane == 0) { *lse_ptr = finish_lse<Log2Max>(m_global, l_global); }
    }
}

// Arbitrary-D fallback reducer for Tier-2 general_warp_kernel (D in [16, 256]).
__global__ void context_swa_reduce_general_kernel(ContextSwaLaunchArgs args) {
    if (args.split_plan && !args.split_plan->any_split && !args.split_plan->any_padding) { return; }
    constexpr int kWarps = 4;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int D          = args.geom.head_dim;
    const int q_heads    = args.geom.query_heads;
    const int tokens     = args.tokens;
    const int b          = static_cast<int>(blockIdx.y);
    const int valid      = args.valid[b];

    __shared__ int s_bo[2];
    int num_splits = 1, base_split = 0;
    resolve_reduce_seq_splits(args, b, warp, lane, num_splits, base_split, s_bo);
    if (valid > 0 && num_splits <= 1) { return; }

    const int row_id  = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int total_r = tokens * q_heads;
    if (row_id >= total_r) { return; }
    const int tok = row_id / q_heads;
    const int qh  = row_id - tok * q_heads;

    const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * total_r * D;
    __nv_bfloat16* dst             = args.out + q_batch_off + static_cast<std::int64_t>(row_id) * D;
    const __nv_bfloat16* gptr =
        args.mod.output_gate != nullptr
            ? (args.mod.output_gate + q_batch_off + static_cast<std::int64_t>(row_id) * D)
            : nullptr;
    float* lse_ptr = args.mod.lse_out != nullptr
                         ? (args.mod.lse_out + static_cast<std::int64_t>(b) * total_r + row_id)
                         : nullptr;

    ninfer::pdl::wait_for_dependencies();

    if (valid <= 0 || tok >= valid) {
        for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
        if (lse_ptr != nullptr && lane == 0) { *lse_ptr = -CUDART_INF_F; }
        return;
    }

    const int ps = args.split.pool_splits;
    float m_global = -CUDART_INF_F;
    for (int s = 0; s < num_splits; ++s) {
        const std::int64_t prow = partial_row_index(base_split + s, tok, qh, tokens, q_heads, ps);
        m_global                = fmaxf(m_global, args.partials.m[prow]);
    }
    float acc[8]   = {};
    float l_global = 0.0F;
    for (int s = 0; s < num_splits; ++s) {
        const std::int64_t prow = partial_row_index(base_split + s, tok, qh, tokens, q_heads, ps);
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

} // namespace

void launch_split_pool(const ContextSwaLaunchArgs& args, cudaStream_t stream) {
    build_split_pool(args, ContextVisibility{}, stream);
    CUDA_CHECK(cudaGetLastError());
}

void launch_context_swa_reduce(const ContextSwaLaunchArgs& args, std::int32_t, std::int32_t,
                               bool log2_max, cudaStream_t stream) {
    if (args.geom.head_dim == 128) {
        const std::int64_t total_rows =
            static_cast<std::int64_t>(args.batch) * args.tokens * args.geom.query_heads;
        if (total_rows <= 512) {
            const ninfer::pdl::LaunchConfig cfg{
                .grid = dim3(static_cast<unsigned>(args.tokens * args.geom.query_heads),
                             static_cast<unsigned>(args.batch), 1U),
                .block              = dim3(128U, 1U, 1U),
                .dynamic_smem_bytes = 0,
                .stream             = stream,
            };
            if (log2_max) {
                CUDA_CHECK(ninfer::pdl::launch_dependent(
                    cfg, context_swa_reduce_d128_kernel<true, true>, args));
            } else {
                CUDA_CHECK(ninfer::pdl::launch_dependent(
                    cfg, context_swa_reduce_d128_kernel<true, false>, args));
            }
        } else {
            const unsigned gx =
                static_cast<unsigned>(common::div_up(args.tokens * args.geom.query_heads, 4));
            const ninfer::pdl::LaunchConfig cfg{
                .grid               = dim3(gx, static_cast<unsigned>(args.batch), 1U),
                .block              = dim3(128U, 1U, 1U),
                .dynamic_smem_bytes = 0,
                .stream             = stream,
            };
            if (log2_max) {
                CUDA_CHECK(ninfer::pdl::launch_dependent(
                    cfg, context_swa_reduce_d128_kernel<false, true>, args));
            } else {
                CUDA_CHECK(ninfer::pdl::launch_dependent(
                    cfg, context_swa_reduce_d128_kernel<false, false>, args));
            }
        }
        return;
    }

    const unsigned gx =
        static_cast<unsigned>(common::div_up(args.tokens * args.geom.query_heads, 4));
    const ninfer::pdl::LaunchConfig cfg{
        .grid               = dim3(gx, static_cast<unsigned>(args.batch), 1U),
        .block              = dim3(128U, 1U, 1U),
        .dynamic_smem_bytes = 0,
        .stream             = stream,
    };
    CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, context_swa_reduce_general_kernel, args));
}

} // namespace ninfer::ops::sm12x_attn
