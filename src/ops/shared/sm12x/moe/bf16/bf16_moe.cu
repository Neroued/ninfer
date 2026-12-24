#include "cuda_bridge.h"
#include "shared/sm12x/moe/bf16/launch.h"

#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::moe {
namespace {

__device__ __forceinline__ float dot8_bf16_cs(const __nv_bfloat16* w, const __nv_bfloat16* x) {
    const uint4 wv  = common::streaming_load(reinterpret_cast<const uint4*>(w));
    const uint4 xv  = common::load_vec<uint4>(x);
    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
    const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
    const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
    const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
    const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
    float s         = fmaf(w0.x, x0.x, 0.0F);
    s               = fmaf(w0.y, x0.y, s);
    s               = fmaf(w1.x, x1.x, s);
    s               = fmaf(w1.y, x1.y, s);
    s               = fmaf(w2.x, x2.x, s);
    s               = fmaf(w2.y, x2.y, s);
    s               = fmaf(w3.x, x3.x, s);
    return fmaf(w3.y, x3.y, s);
}

// Small-M Direct-Route BF16 GateUp + Activation kernel:
// 1 warp per output intermediate index i (4 warps/CTA = 4 rows/CTA), grid = (ceil(I/4), K, T).
// Reads x once for both gate[i] and up[i], fuses Act(gate, up), writes BF16 mid[assign, I].
template <class Act>
__global__ void bf16_direct_gate_up_kernel(const __nv_bfloat16* __restrict__ x,
                                           ExpertMatrixDeviceView gate_up_bank,
                                           const std::int32_t* __restrict__ route_ids,
                                           DeviceSubset subset, DeviceValidity validity,
                                           MoeHitCounter hit_counter, Act act,
                                           __nv_bfloat16* __restrict__ mid_bf16,
                                           std::int32_t hidden, std::int32_t intermediate,
                                           std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = blockIdx.z;
    const std::int32_t j = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const std::int32_t i = blockIdx.x * 4 + warp;
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    if (t >= tokens || i >= intermediate) { return; }
    if (!validity.is_valid(t, tokens)) { return; }

    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (hit_counter.base && blockIdx.x == 0 && threadIdx.x == 0) {
        const std::uint32_t bank_idx = hit_counter.bank_dev ? (*hit_counter.bank_dev & 1U) : 0U;
        atomicAdd(hit_counter.base + static_cast<std::size_t>(bank_idx) * hit_counter.bank_stride + e,
                  1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const auto mat = resolve_expert_matrix(gate_up_bank, e);
    if (!mat.valid) { return; }

    const auto* wbase      = reinterpret_cast<const __nv_bfloat16*>(mat.codes);
    const auto* w_gate     = wbase + static_cast<std::int64_t>(i) * hidden;
    const auto* w_up       = wbase + static_cast<std::int64_t>(intermediate + i) * hidden;
    const auto* xt         = x + static_cast<std::int64_t>(t) * hidden;

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    for (int k = lane * 8; k < hidden; k += 32 * 8) {
        const uint4 xv  = common::load_vec<uint4>(xt + k);
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);

        const uint4 gv  = common::load_vec<uint4>(w_gate + k);
        const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
        const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
        const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
        const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
        g_acc = fmaf(g0.x, x0.x, g_acc);
        g_acc = fmaf(g0.y, x0.y, g_acc);
        g_acc = fmaf(g1.x, x1.x, g_acc);
        g_acc = fmaf(g1.y, x1.y, g_acc);
        g_acc = fmaf(g2.x, x2.x, g_acc);
        g_acc = fmaf(g2.y, x2.y, g_acc);
        g_acc = fmaf(g3.x, x3.x, g_acc);
        g_acc = fmaf(g3.y, x3.y, g_acc);

        const uint4 uv  = common::load_vec<uint4>(w_up + k);
        const float2 u0 = common::bf16x2_bits_to_float2(uv.x);
        const float2 u1 = common::bf16x2_bits_to_float2(uv.y);
        const float2 u2 = common::bf16x2_bits_to_float2(uv.z);
        const float2 u3 = common::bf16x2_bits_to_float2(uv.w);
        u_acc = fmaf(u0.x, x0.x, u_acc);
        u_acc = fmaf(u0.y, x0.y, u_acc);
        u_acc = fmaf(u1.x, x1.x, u_acc);
        u_acc = fmaf(u1.y, x1.y, u_acc);
        u_acc = fmaf(u2.x, x2.x, u_acc);
        u_acc = fmaf(u2.y, x2.y, u_acc);
        u_acc = fmaf(u3.x, x3.x, u_acc);
        u_acc = fmaf(u3.y, x3.y, u_acc);
    }
    g_acc = common::warp_reduce_sum(g_acc);
    u_acc = common::warp_reduce_sum(u_acc);
    if (lane == 0) {
        mid_bf16[static_cast<std::int64_t>(a) * intermediate + i] =
            __float2bfloat16_rn(act(g_acc, u_acc));
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

// Small-M Direct-Route Fused BF16 Down + Combine + Shared + Residual + Output (2-launch PDL).
// 8 warps = 256 threads, Rows = 8 output rows per CTA. Each warp accumulates assigned routes.
template <int Rows = 8>
__global__ void bf16_direct_down_fused_kernel(
    const __nv_bfloat16* mid_bf16, ExpertMatrixDeviceView down_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    pdl::wait_for_dependencies();

    constexpr int kWarps = 8;
    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t    = blockIdx.y;
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    if (t >= tokens) { return; }

    if (!validity.is_valid(t, tokens)) {
        store_inactive_tile<Rows>(t, hidden, residual, out, out_dtype, epilogue);
        return;
    }

    float acc[Rows] = {};
    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(down_bank, e);
        if (!mat.valid) { continue; }

        const float w_coeff = route_weights[a];
        const auto* mrow    = mid_bf16 + static_cast<std::int64_t>(a) * intermediate;
        const auto* wbase   = reinterpret_cast<const __nv_bfloat16*>(mat.codes);

        float local_sum[Rows] = {};
        for (int k = lane * 8; k < intermediate; k += 32 * 8) {
            const uint4 xv  = common::load_vec<uint4>(mrow + k);
            const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
            const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
            const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
            const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const std::int32_t h = row0 + r;
                if (h < hidden) {
                    const uint4 wv = common::streaming_load(
                        reinterpret_cast<const uint4*>(wbase + static_cast<std::int64_t>(h) * intermediate + k));
                    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                    float s         = local_sum[r];
                    s               = fmaf(w0.x, x0.x, s);
                    s               = fmaf(w0.y, x0.y, s);
                    s               = fmaf(w1.x, x1.x, s);
                    s               = fmaf(w1.y, x1.y, s);
                    s               = fmaf(w2.x, x2.x, s);
                    s               = fmaf(w2.y, x2.y, s);
                    s               = fmaf(w3.x, x3.x, s);
                    s               = fmaf(w3.y, x3.y, s);
                    local_sum[r]    = s;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = fmaf(w_coeff, common::warp_reduce_sum(local_sum[r]), acc[r]);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) { s_partial[warp][r] = acc[r]; }
    }
    __syncthreads();

    if (threadIdx.x < Rows) {
        const std::int32_t h = row0 + threadIdx.x;
        if (h < hidden) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += s_partial[w][threadIdx.x]; }
            const std::size_t idx = static_cast<std::size_t>(t) * hidden + h;
            if (shared_out != nullptr) {
                const float sc = shared_coeff ? shared_coeff[t] : 1.0F;
                sum = fmaf(sc, __bfloat162float(shared_out[idx]), sum);
            }
            if (epilogue == MoeEpilogue::AddResidual) {
                const void* res_src = residual ? residual : out;
                const float rv =
                    (out_dtype == DType::BF16)
                        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(res_src)[idx])
                        : reinterpret_cast<const float*>(res_src)[idx];
                sum += rv;
            }
            if (out_dtype == DType::BF16) {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
            } else {
                reinterpret_cast<float*>(out)[idx] = sum;
            }
        }
    }
}

// High-Throughput BF16 Tensor Core MMA Shared Expert GateUp + Activation (2-stage cp.async)
template <class Act, int BN = 64>
__global__ __launch_bounds__(128, 2) void bf16_shared_gate_up_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_gu, Act act,
    DeviceValidity validity, __nv_bfloat16* __restrict__ mid_bf16, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens) {
    constexpr int BM_HALF  = 32;
    constexpr int BK       = 64;
    constexpr int kStages  = 2;
    constexpr int kThreads = 128;

    __shared__ __align__(16) __nv_bfloat16 sWg[kStages][BM_HALF * BK];
    __shared__ __align__(16) __nv_bfloat16 sWu[kStages][BM_HALF * BK];
    __shared__ __align__(16) __nv_bfloat16 sX[kStages][BN * BK];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int i0     = static_cast<int>(blockIdx.x) * BM_HALF;
    const int token0 = static_cast<int>(blockIdx.y) * BN;

    const int wm      = warp & 1;
    const int wn      = warp >> 1;
    constexpr int kNT = (BN / 2) / 8;

    float g_acc[kNT][4] = {};
    float u_acc[kNT][4] = {};

    const int k_tiles = hidden / BK;
    // Pack per-column load predicates into one register once, outside the K pipeline.
    constexpr int kLoads        = BN * (BK / 8) / kThreads;
    const std::int32_t live_cap = validity.live_tokens(tokens);
    std::uint32_t live_mask     = 0U;
    if (!validity.valid_columns) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int tt = token0 + ((tid + i * kThreads) >> 3);
            if (tt < live_cap) { live_mask |= (1U << i); }
        }
    } else {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int tt = token0 + ((tid + i * kThreads) >> 3);
            if (tt < live_cap && validity.column_valid(tt)) { live_mask |= (1U << i); }
        }
    }
    auto stage_inputs = [&](int stage, int kt) {
        const int k0 = kt * BK;
        for (int item = tid; item < BM_HALF * (BK / 8); item += kThreads) {
            const int r  = item >> 3;
            const int k8 = item & 7;
            const int gr = i0 + r;
            const int ur = gr + intermediate;
            const int sw = common::swizzle_xor_64(r, k8 * 8);
            common::cp_async_zfill<16, Cache::cg>(
                &sWg[stage][r * BK + sw],
                w_gu + static_cast<std::int64_t>(gr < intermediate ? gr : 0) * hidden + k0 + k8 * 8,
                (gr < intermediate) ? 16 : 0);
            common::cp_async_zfill<16, Cache::cg>(
                &sWu[stage][r * BK + sw],
                w_gu + static_cast<std::int64_t>(gr < intermediate ? ur : 0) * hidden + k0 + k8 * 8,
                (gr < intermediate) ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int item = tid + i * kThreads;
            const int c  = item >> 3;
            const int k8 = item & 7;
            const int tt = token0 + c;
            const int sw = common::swizzle_xor_64(c, k8 * 8);
            common::cp_async_zfill<16, Cache::cg>(
                &sX[stage][c * BK + sw],
                x + static_cast<std::int64_t>(tt < tokens ? tt : 0) * hidden + k0 + k8 * 8,
                (live_mask & (1U << i)) ? 16 : 0);
        }
    };

#pragma unroll
    for (int st = 0; st < kStages; ++st) {
        if (st < k_tiles) { stage_inputs(st, st); }
        common::cp_commit();
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        common::cp_wait<kStages - 1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < BK / 16; ++ki) {
            unsigned gf[4], uf[4];
            const int ar  = wm * 16 + a_rowoff;
            const int ac  = ki * 16 + a_coloff;
            const int asw = common::swizzle_xor_64(ar, ac);
            common::ldmatrix_x4(gf[0], gf[1], gf[2], gf[3], common::smem_addr(&sWg[stage][ar * BK + asw]));
            common::ldmatrix_x4(uf[0], uf[1], uf[2], uf[3], common::smem_addr(&sWu[stage][ar * BK + asw]));
#pragma unroll
            for (int n = 0; n < kNT; ++n) {
                unsigned bf[2];
                const int br = (wn * kNT + n) * 8 + b_rin;
                const int bc = ki * 16 + b_koff;
                common::ldmatrix_x2(bf[0], bf[1],
                                    common::smem_addr(&sX[stage][br * BK + common::swizzle_xor_64(br, bc)]));
                common::mma_bf16(g_acc[n][0], g_acc[n][1], g_acc[n][2], g_acc[n][3],
                                 gf[0], gf[1], gf[2], gf[3], bf[0], bf[1]);
                common::mma_bf16(u_acc[n][0], u_acc[n][1], u_acc[n][2], u_acc[n][3],
                                 uf[0], uf[1], uf[2], uf[3], bf[0], bf[1]);
            }
        }
        __syncthreads();
        const int next = kt + kStages;
        if (next < k_tiles) { stage_inputs(stage, next); }
        common::cp_commit();
    }
    common::cp_wait<0>();

#pragma unroll
    for (int n = 0; n < kNT; ++n) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int row = i0 + wm * 16 + (lane >> 2) + (v >> 1) * 8;
            const int col = token0 + (wn * kNT + n) * 8 + (lane & 3) * 2 + (v & 1);
            if (row < intermediate && col < tokens) {
                const float val = validity.is_valid(col, tokens) ? act(g_acc[n][v], u_acc[n][v]) : 0.0F;
                mid_bf16[static_cast<std::int64_t>(col) * intermediate + row] = __float2bfloat16_rn(val);
            }
        }
    }
}

// High-Throughput BF16 Tensor Core MMA Shared Expert Down (BM=64, BN=32/64, BK=64, 2-stage cp.async)
template <int BN = 64>
__global__ __launch_bounds__(128, 2) void bf16_shared_down_mma_kernel(
    const __nv_bfloat16* __restrict__ mid_bf16, const __nv_bfloat16* __restrict__ w_dn,
    DeviceValidity validity, __nv_bfloat16* __restrict__ out_bf16, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens) {
    constexpr int BM       = 64;
    constexpr int BK       = 64;
    constexpr int kStages  = 2;
    constexpr int kThreads = 128;
    constexpr int kMT      = 2;
    constexpr int kNT      = (BN / 2) / 8;

    __shared__ __align__(16) __nv_bfloat16 sW[kStages][BM * BK];
    __shared__ __align__(16) __nv_bfloat16 sX[kStages][BN * BK];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int h0     = static_cast<int>(blockIdx.x) * BM;
    const int token0 = static_cast<int>(blockIdx.y) * BN;
    const int wm     = warp & 1;
    const int wn     = warp >> 1;

    float acc[kMT][kNT][4] = {};
    const int k_tiles      = intermediate / BK;

    auto stage_inputs = [&](int stage, int kt) {
        const int k0 = kt * BK;
        for (int item = tid; item < BM * (BK / 8); item += kThreads) {
            const int r  = item >> 3;
            const int k8 = item & 7;
            const int hr = h0 + r;
            common::cp_async_zfill<16, Cache::cg>(
                &sW[stage][r * BK + common::swizzle_xor_64(r, k8 * 8)],
                w_dn + static_cast<std::int64_t>(hr < hidden ? hr : 0) * intermediate + k0 + k8 * 8,
                (hr < hidden) ? 16 : 0);
        }
        for (int item = tid; item < BN * (BK / 8); item += kThreads) {
            const int c  = item >> 3;
            const int k8 = item & 7;
            const int tt = token0 + c;
            common::cp_async_zfill<16, Cache::cg>(
                &sX[stage][c * BK + common::swizzle_xor_64(c, k8 * 8)],
                mid_bf16 + static_cast<std::int64_t>(tt < tokens ? tt : 0) * intermediate + k0 + k8 * 8,
                (tt < tokens) ? 16 : 0);
        }
    };

#pragma unroll
    for (int st = 0; st < kStages; ++st) {
        if (st < k_tiles) { stage_inputs(st, st); }
        common::cp_commit();
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        common::cp_wait<kStages - 1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < BK / 16; ++ki) {
            unsigned af[kMT][4];
#pragma unroll
            for (int m = 0; m < kMT; ++m) {
                const int ar = (wm * kMT + m) * 16 + a_rowoff;
                const int ac = ki * 16 + a_coloff;
                common::ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3],
                                    common::smem_addr(&sW[stage][ar * BK + common::swizzle_xor_64(ar, ac)]));
            }
#pragma unroll
            for (int n = 0; n < kNT; ++n) {
                unsigned bf[2];
                const int br = (wn * kNT + n) * 8 + b_rin;
                const int bc = ki * 16 + b_koff;
                common::ldmatrix_x2(bf[0], bf[1],
                                    common::smem_addr(&sX[stage][br * BK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                for (int m = 0; m < kMT; ++m) {
                    common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                     af[m][0], af[m][1], af[m][2], af[m][3], bf[0], bf[1]);
                }
            }
        }
        __syncthreads();
        const int next = kt + kStages;
        if (next < k_tiles) { stage_inputs(stage, next); }
        common::cp_commit();
    }
    common::cp_wait<0>();

#pragma unroll
    for (int m = 0; m < kMT; ++m) {
#pragma unroll
        for (int n = 0; n < kNT; ++n) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int row = h0 + (wm * kMT + m) * 16 + (lane >> 2) + (v >> 1) * 8;
                const int col = token0 + (wn * kNT + n) * 8 + (lane & 3) * 2 + (v & 1);
                if (row < hidden && col < tokens) {
                    const float val = validity.is_valid(col, tokens) ? acc[m][n][v] : 0.0F;
                    out_bf16[static_cast<std::int64_t>(col) * hidden + row] = __float2bfloat16_rn(val);
                }
            }
        }
    }
}

// Persistent Grouped BF16 MMA GateUp + Fused Activation (m16n8k16, TileM=64, TileN=TileN, TileK=64).
// Each CTA processes (job, row_tile) where row_tile covers 64 gate rows + 64 up rows in lockstep
// against the SAME staged x tile, fusing Act(gate, up) in registers before storing BF16 mid!
template <int TileN, class Act>
__global__ void bf16_grouped_gate_up_mma_kernel(const __nv_bfloat16* __restrict__ x,
                                                ExpertMatrixDeviceView gate_up_bank,
                                                GroupedRoutingBuffers grp, Act act,
                                                __nv_bfloat16* __restrict__ mid_bf16,
                                                std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kBM      = 64;
    constexpr int kBK      = 64;
    constexpr int kThreads = 128; // 4 warps: wm in [0,2) (32 rows), wn in [0,2) (TileN/2 cols)
    constexpr int kWarpN   = TileN / 2;
    constexpr int kNSteps  = kWarpN / 8;

    __shared__ __align__(16) __nv_bfloat16 sGate[2][kBM][kBK + 8];
    __shared__ __align__(16) __nv_bfloat16 sUp[2][kBM][kBK + 8];
    __shared__ __align__(16) __nv_bfloat16 sX[2][TileN][kBK + 8];
    __shared__ std::int32_t s_toks[TileN];

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int wm       = warp >> 1;
    const int wn       = warp & 1;
    const int num_jobs = grp.meta[0];
    const int r_tiles  = (intermediate + kBM - 1) / kBM;
    const int total    = num_jobs * r_tiles;
    const int k_tiles  = (hidden + kBK - 1) / kBK;

    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        const int job    = task / r_tiles;
        const int r_tile = task % r_tiles;
        const int row0   = r_tile * kBM;
        const int expert = grp.job_experts[job];
        const int start  = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(gate_up_bank, expert);
        if (!mat.valid) { continue; }
        const auto* wbase = reinterpret_cast<const __nv_bfloat16*>(mat.codes);

        if (tid < TileN) {
            s_toks[tid] = (tid < count) ? grp.sorted_tokens[start + tid] : -1;
        }
        __syncthreads();

        auto stage = [&](int st, int k0) {
            for (int idx = tid; idx < kBM * (kBK / 8); idx += kThreads) {
                const int r   = idx / (kBK / 8);
                const int c   = (idx % (kBK / 8)) * 8;
                const int gr  = row0 + r;
                const bool ok = (gr < intermediate) && (k0 + c < hidden);
                common::cp_async_zfill<16, Cache::cg>(
                    &sGate[st][r][c], wbase + static_cast<std::int64_t>(gr) * hidden + k0 + c,
                    ok ? 16 : 0);
                common::cp_async_zfill<16, Cache::cg>(
                    &sUp[st][r][c],
                    wbase + static_cast<std::int64_t>(intermediate + gr) * hidden + k0 + c,
                    ok ? 16 : 0);
            }
            for (int idx = tid; idx < TileN * (kBK / 8); idx += kThreads) {
                const int n   = idx / (kBK / 8);
                const int c   = (idx % (kBK / 8)) * 8;
                const int gt  = s_toks[n];
                const bool ok = (gt >= 0) && (k0 + c < hidden);
                common::cp_async_zfill<16, Cache::ca>(
                    &sX[st][n][c], x + static_cast<std::int64_t>(ok ? gt : 0) * hidden + k0 + c,
                    ok ? 16 : 0);
            }
            common::cp_commit();
        };

        stage(0, 0);
        if (k_tiles > 1) { stage(1, kBK); }

        float acc_g[2][kNSteps][4] = {};
        float acc_u[2][kNSteps][4] = {};

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int st = kt & 1;
            if (kt + 1 < k_tiles) {
                common::cp_wait<1>();
            } else {
                common::cp_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < kBK; ks += 16) {
                unsigned b_frag[kNSteps][2];
#pragma unroll
                for (int ni = 0; ni < kNSteps; ++ni) {
                    const int nb = wn * kWarpN + ni * 8;
                    common::ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                                        common::smem_addr(&sX[st][nb + (lane & 7)][ks + ((lane >> 3) & 1) * 8]));
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int mb = wm * 32 + mi * 16;
                    unsigned ag[4], au[4];
                    common::ldmatrix_x4(ag[0], ag[1], ag[2], ag[3],
                                        common::smem_addr(&sGate[st][mb + (lane & 15)][ks + ((lane >> 4) & 1) * 8]));
                    common::ldmatrix_x4(au[0], au[1], au[2], au[3],
                                        common::smem_addr(&sUp[st][mb + (lane & 15)][ks + ((lane >> 4) & 1) * 8]));
#pragma unroll
                    for (int ni = 0; ni < kNSteps; ++ni) {
                        common::mma_bf16(acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2],
                                         acc_g[mi][ni][3], ag[0], ag[1], ag[2], ag[3],
                                         b_frag[ni][0], b_frag[ni][1]);
                        common::mma_bf16(acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2],
                                         acc_u[mi][ni][3], au[0], au[1], au[2], au[3],
                                         b_frag[ni][0], b_frag[ni][1]);
                    }
                }
            }
            __syncthreads();
            if (kt + 2 < k_tiles) { stage(st, (kt + 2) * kBK); }
        }

        const int r_in = lane >> 2;
        const int c_in = (lane & 3) * 2;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = row0 + wm * 32 + mi * 16 + r_in;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < kNSteps; ++ni) {
                const int c0 = wn * kWarpN + ni * 8 + c_in;
                const int c1 = c0 + 1;
                if (c0 < count) {
                    const std::int64_t base = static_cast<std::int64_t>(start + c0) * intermediate;
                    if (r0 < intermediate)
                        mid_bf16[base + r0] = __float2bfloat16_rn(act(acc_g[mi][ni][0], acc_u[mi][ni][0]));
                    if (r1 < intermediate)
                        mid_bf16[base + r1] = __float2bfloat16_rn(act(acc_g[mi][ni][2], acc_u[mi][ni][2]));
                }
                if (c1 < count) {
                    const std::int64_t base = static_cast<std::int64_t>(start + c1) * intermediate;
                    if (r0 < intermediate)
                        mid_bf16[base + r0] = __float2bfloat16_rn(act(acc_g[mi][ni][1], acc_u[mi][ni][1]));
                    if (r1 < intermediate)
                        mid_bf16[base + r1] = __float2bfloat16_rn(act(acc_g[mi][ni][3], acc_u[mi][ni][3]));
                }
            }
        }
        __syncthreads();
    }
}

// Persistent Grouped BF16 MMA Down projection: writes deterministic contributions OR atomic routed_sum.
template <int TileN, bool Atomic>
__global__ void bf16_grouped_down_mma_kernel(const __nv_bfloat16* __restrict__ mid_bf16,
                                             ExpertMatrixDeviceView down_bank,
                                             GroupedRoutingBuffers grp,
                                             float* __restrict__ dst_buf, std::int32_t hidden,
                                             std::int32_t intermediate) {
    constexpr int kBM      = 64;
    constexpr int kBK      = 64;
    constexpr int kThreads = 128;
    constexpr int kWarpN   = TileN / 2;
    constexpr int kNSteps  = kWarpN / 8;

    __shared__ __align__(16) __nv_bfloat16 sW[2][kBM][kBK + 8];
    __shared__ __align__(16) __nv_bfloat16 sM[2][TileN][kBK + 8];
    __shared__ std::int32_t s_dst_idx[TileN];
    __shared__ float s_weights[TileN];

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int wm       = warp >> 1;
    const int wn       = warp & 1;
    const int num_jobs = grp.meta[0];
    const int r_tiles  = (hidden + kBM - 1) / kBM;
    const int total    = num_jobs * r_tiles;
    const int k_tiles  = (intermediate + kBK - 1) / kBK;

    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        const int job    = task / r_tiles;
        const int r_tile = task % r_tiles;
        const int row0   = r_tile * kBM;
        const int expert = grp.job_experts[job];
        const int start  = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(down_bank, expert);
        if (!mat.valid) {
            if constexpr (!Atomic) {
                for (int idx = tid; idx < count * kBM; idx += kThreads) {
                    const int n = idx / kBM;
                    const int m = idx % kBM;
                    const int r = row0 + m;
                    if (r < hidden) {
                        const int a = grp.sorted_assign[start + n];
                        dst_buf[static_cast<std::int64_t>(a) * hidden + r] = 0.0F;
                    }
                }
            }
            continue;
        }
        const auto* wbase = reinterpret_cast<const __nv_bfloat16*>(mat.codes);

        if (tid < TileN) {
            if (tid < count) {
                s_dst_idx[tid] = Atomic ? grp.sorted_tokens[start + tid] : grp.sorted_assign[start + tid];
                s_weights[tid] = grp.sorted_weights[start + tid];
            } else {
                s_dst_idx[tid] = -1;
                s_weights[tid] = 0.0F;
            }
        }
        __syncthreads();

        auto stage = [&](int st, int k0) {
            for (int idx = tid; idx < kBM * (kBK / 8); idx += kThreads) {
                const int r   = idx / (kBK / 8);
                const int c   = (idx % (kBK / 8)) * 8;
                const int gr  = row0 + r;
                const bool ok = (gr < hidden) && (k0 + c < intermediate);
                common::cp_async_zfill<16, Cache::cg>(
                    &sW[st][r][c], wbase + static_cast<std::int64_t>(gr) * intermediate + k0 + c,
                    ok ? 16 : 0);
            }
            for (int idx = tid; idx < TileN * (kBK / 8); idx += kThreads) {
                const int n   = idx / (kBK / 8);
                const int c   = (idx % (kBK / 8)) * 8;
                const bool ok = (n < count) && (k0 + c < intermediate);
                common::cp_async_zfill<16, Cache::ca>(
                    &sM[st][n][c],
                    mid_bf16 + static_cast<std::int64_t>(ok ? (start + n) : 0) * intermediate + k0 + c,
                    ok ? 16 : 0);
            }
            common::cp_commit();
        };

        stage(0, 0);
        if (k_tiles > 1) { stage(1, kBK); }

        float acc[2][kNSteps][4] = {};

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int st = kt & 1;
            if (kt + 1 < k_tiles) {
                common::cp_wait<1>();
            } else {
                common::cp_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < kBK; ks += 16) {
                unsigned b_frag[kNSteps][2];
#pragma unroll
                for (int ni = 0; ni < kNSteps; ++ni) {
                    const int nb = wn * kWarpN + ni * 8;
                    common::ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                                        common::smem_addr(&sM[st][nb + (lane & 7)][ks + ((lane >> 3) & 1) * 8]));
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int mb = wm * 32 + mi * 16;
                    unsigned aw[4];
                    common::ldmatrix_x4(aw[0], aw[1], aw[2], aw[3],
                                        common::smem_addr(&sW[st][mb + (lane & 15)][ks + ((lane >> 4) & 1) * 8]));
#pragma unroll
                    for (int ni = 0; ni < kNSteps; ++ni) {
                        common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                         acc[mi][ni][3], aw[0], aw[1], aw[2], aw[3],
                                         b_frag[ni][0], b_frag[ni][1]);
                    }
                }
            }
            __syncthreads();
            if (kt + 2 < k_tiles) { stage(st, (kt + 2) * kBK); }
        }

        const int r_in = lane >> 2;
        const int c_in = (lane & 3) * 2;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = row0 + wm * 32 + mi * 16 + r_in;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < kNSteps; ++ni) {
                const int c0 = wn * kWarpN + ni * 8 + c_in;
                const int c1 = c0 + 1;
                if (c0 < count) {
                    const std::int64_t base = static_cast<std::int64_t>(s_dst_idx[c0]) * hidden;
                    if constexpr (Atomic) {
                        const float w = s_weights[c0];
                        if (r0 < hidden) atomicAdd(dst_buf + base + r0, w * acc[mi][ni][0]);
                        if (r1 < hidden) atomicAdd(dst_buf + base + r1, w * acc[mi][ni][2]);
                    } else {
                        if (r0 < hidden) dst_buf[base + r0] = acc[mi][ni][0];
                        if (r1 < hidden) dst_buf[base + r1] = acc[mi][ni][2];
                    }
                }
                if (c1 < count) {
                    const std::int64_t base = static_cast<std::int64_t>(s_dst_idx[c1]) * hidden;
                    if constexpr (Atomic) {
                        const float w = s_weights[c1];
                        if (r0 < hidden) atomicAdd(dst_buf + base + r0, w * acc[mi][ni][1]);
                        if (r1 < hidden) atomicAdd(dst_buf + base + r1, w * acc[mi][ni][3]);
                    } else {
                        if (r0 < hidden) dst_buf[base + r0] = acc[mi][ni][1];
                        if (r1 < hidden) dst_buf[base + r1] = acc[mi][ni][3];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Single-expert BF16 Shared FFN GateUp + Act & Down kernels (works for arbitrary H, I_s, T).
template <class Act>
__global__ void bf16_shared_gate_up_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ w_gu, Act act,
                                           DeviceValidity validity,
                                           __nv_bfloat16* __restrict__ mid_bf16,
                                           std::int32_t hidden, std::int32_t intermediate,
                                           std::int32_t tokens) {
    const std::int32_t t = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const std::int32_t i = blockIdx.x * 4 + warp;
    if (t >= tokens || i >= intermediate || !validity.is_valid(t, tokens)) { return; }

    const auto* w_gate = w_gu + static_cast<std::int64_t>(i) * hidden;
    const auto* w_up   = w_gu + static_cast<std::int64_t>(intermediate + i) * hidden;
    const auto* xt     = x + static_cast<std::int64_t>(t) * hidden;

    float g = 0.0F, u = 0.0F;
    for (int k = lane * 8; k < hidden; k += 32 * 8) {
        const uint4 xv  = common::load_vec<uint4>(xt + k);
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);

        const uint4 gv  = common::load_vec<uint4>(w_gate + k);
        const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
        const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
        const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
        const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
        g = fmaf(g0.x, x0.x, g); g = fmaf(g0.y, x0.y, g);
        g = fmaf(g1.x, x1.x, g); g = fmaf(g1.y, x1.y, g);
        g = fmaf(g2.x, x2.x, g); g = fmaf(g2.y, x2.y, g);
        g = fmaf(g3.x, x3.x, g); g = fmaf(g3.y, x3.y, g);

        const uint4 uv  = common::load_vec<uint4>(w_up + k);
        const float2 u0 = common::bf16x2_bits_to_float2(uv.x);
        const float2 u1 = common::bf16x2_bits_to_float2(uv.y);
        const float2 u2 = common::bf16x2_bits_to_float2(uv.z);
        const float2 u3 = common::bf16x2_bits_to_float2(uv.w);
        u = fmaf(u0.x, x0.x, u); u = fmaf(u0.y, x0.y, u);
        u = fmaf(u1.x, x1.x, u); u = fmaf(u1.y, x1.y, u);
        u = fmaf(u2.x, x2.x, u); u = fmaf(u2.y, x2.y, u);
        u = fmaf(u3.x, x3.x, u); u = fmaf(u3.y, x3.y, u);
    }
    g = common::warp_reduce_sum(g);
    u = common::warp_reduce_sum(u);
    if (lane == 0) {
        mid_bf16[static_cast<std::int64_t>(t) * intermediate + i] = __float2bfloat16_rn(act(g, u));
    }
}

__global__ void bf16_shared_down_kernel(const __nv_bfloat16* __restrict__ mid_bf16,
                                        const __nv_bfloat16* __restrict__ w_down,
                                        DeviceValidity validity,
                                        __nv_bfloat16* __restrict__ out_bf16, std::int32_t hidden,
                                        std::int32_t intermediate, std::int32_t tokens) {
    const std::int32_t t = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const std::int32_t h = blockIdx.x * 4 + warp;
    if (t >= tokens || h >= hidden) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (lane == 0) { out_bf16[static_cast<std::int64_t>(t) * hidden + h] = __float2bfloat16(0.0F); }
        return;
    }
    const auto* wrow = w_down + static_cast<std::int64_t>(h) * intermediate;
    const auto* mt   = mid_bf16 + static_cast<std::int64_t>(t) * intermediate;
    float acc        = 0.0F;
    for (int k = lane * 8; k < intermediate; k += 32 * 8) {
        acc += dot8_bf16_cs(wrow + k, mt + k);
    }
    acc = common::warp_reduce_sum(acc);
    if (lane == 0) {
        out_bf16[static_cast<std::int64_t>(t) * hidden + h] = __float2bfloat16_rn(acc);
    }
}


template <int MaxT, class Act>
__global__ __launch_bounds__(128, 6) void bf16_shared_gate_up_multi_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_gu, Act act,
    DeviceValidity validity, __nv_bfloat16* __restrict__ mid_bf16, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens) {
    // 1 CTA = 1 intermediate row; 4 warps (128 threads) split K for full SM occupancy on 170-SM GPUs
    // while reading W_gate and W_up ONCE across all MaxT tokens (preserving DRAM bandwidth on Spark).
    const std::int32_t t0    = static_cast<std::int32_t>(blockIdx.y) * MaxT;
    const std::int32_t count = min(MaxT, tokens - t0);
    const std::int32_t i     = static_cast<std::int32_t>(blockIdx.x);
    if (count <= 0 || i >= intermediate) { return; }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    bool tok_ok[MaxT];
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        tok_ok[c] = (c < count) && validity.is_valid(t0 + c, tokens);
    }

    const auto* w_gate = w_gu + static_cast<std::int64_t>(i) * hidden;
    const auto* w_up   = w_gu + static_cast<std::int64_t>(intermediate + i) * hidden;

    float g[MaxT]{}, u[MaxT]{};
    for (int k = threadIdx.x * 8; k < hidden; k += 128 * 8) {
        const uint4 gv  = common::load_vec<uint4>(w_gate + k);
        const uint4 uv  = common::load_vec<uint4>(w_up + k);
        const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
        const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
        const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
        const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
        const float2 u0 = common::bf16x2_bits_to_float2(uv.x);
        const float2 u1 = common::bf16x2_bits_to_float2(uv.y);
        const float2 u2 = common::bf16x2_bits_to_float2(uv.z);
        const float2 u3 = common::bf16x2_bits_to_float2(uv.w);
#pragma unroll
        for (int c = 0; c < MaxT; ++c) {
            if (tok_ok[c]) {
                const uint4 xv  = common::load_vec<uint4>(x + static_cast<std::int64_t>(t0 + c) * hidden + k);
                const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                g[c] = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, g[c]));
                g[c] = fmaf(g1.x, x1.x, fmaf(g1.y, x1.y, g[c]));
                g[c] = fmaf(g2.x, x2.x, fmaf(g2.y, x2.y, g[c]));
                g[c] = fmaf(g3.x, x3.x, fmaf(g3.y, x3.y, g[c]));
                u[c] = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, u[c]));
                u[c] = fmaf(u1.x, x1.x, fmaf(u1.y, x1.y, u[c]));
                u[c] = fmaf(u2.x, x2.x, fmaf(u2.y, x2.y, u[c]));
                u[c] = fmaf(u3.x, x3.x, fmaf(u3.y, x3.y, u[c]));
            }
        }
    }

    __shared__ float sm_g[4][MaxT];
    __shared__ float sm_u[4][MaxT];
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        if (tok_ok[c]) {
            const float gw = common::warp_reduce_sum(g[c]);
            const float uw = common::warp_reduce_sum(u[c]);
            if (lane == 0) {
                sm_g[warp][c] = gw;
                sm_u[warp][c] = uw;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < MaxT && tok_ok[lane]) {
        const float ga = sm_g[0][lane] + sm_g[1][lane] + sm_g[2][lane] + sm_g[3][lane];
        const float ua = sm_u[0][lane] + sm_u[1][lane] + sm_u[2][lane] + sm_u[3][lane];
        mid_bf16[static_cast<std::int64_t>(t0 + lane) * intermediate + i] =
            __float2bfloat16_rn(act(ga, ua));
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <int MaxT>
__global__ __launch_bounds__(128, 6) void bf16_shared_down_multi_kernel(
    const __nv_bfloat16* mid_bf16, const __nv_bfloat16* __restrict__ w_dn,
    DeviceValidity validity, __nv_bfloat16* __restrict__ out_bf16, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens) {
    // 1 CTA = 2 output rows; 2 warps per row split K (64 threads * 8 = 512 elements/step),
    // prefetching up to 512 elements of W_down BEFORE PDL wait!
    const std::int32_t t0    = static_cast<std::int32_t>(blockIdx.y) * MaxT;
    const std::int32_t count = min(MaxT, tokens - t0);
    if (count <= 0) { return; }

    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int row_local  = warp >> 1; // 0 or 1
    const int k_subwarp  = warp & 1;  // 0 or 1
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x) * 2 + row_local;
    if (h >= hidden) { return; }

    bool tok_ok[MaxT];
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        tok_ok[c] = (c < count) && validity.is_valid(t0 + c, tokens);
    }

    const int k0      = (k_subwarp * 32 + lane) * 8;
    const auto* w_row = w_dn + static_cast<std::int64_t>(h) * intermediate;
    uint4 w_pref{};
    if (k0 < intermediate) {
        w_pref = common::load_vec<uint4>(w_row + k0);
    }
    pdl::wait_for_dependencies();

    float acc[MaxT]{};
    for (int k = k0; k < intermediate; k += 64 * 8) {
        const uint4 wv =
            (k == k0) ? w_pref
                      : common::load_vec<uint4>(w_row + k);
        const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
        const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
        const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
        const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
        for (int c = 0; c < MaxT; ++c) {
            if (tok_ok[c]) {
                const uint4 mv = common::load_vec<uint4>(
                    mid_bf16 + static_cast<std::int64_t>(t0 + c) * intermediate + k);
                const float2 m0 = common::bf16x2_bits_to_float2(mv.x);
                const float2 m1 = common::bf16x2_bits_to_float2(mv.y);
                const float2 m2 = common::bf16x2_bits_to_float2(mv.z);
                const float2 m3 = common::bf16x2_bits_to_float2(mv.w);
                acc[c] = fmaf(w0.x, m0.x, fmaf(w0.y, m0.y, acc[c]));
                acc[c] = fmaf(w1.x, m1.x, fmaf(w1.y, m1.y, acc[c]));
                acc[c] = fmaf(w2.x, m2.x, fmaf(w2.y, m2.y, acc[c]));
                acc[c] = fmaf(w3.x, m3.x, fmaf(w3.y, m3.y, acc[c]));
            }
        }
    }

    __shared__ float sm_acc[2][2][MaxT];
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        if (tok_ok[c]) {
            const float sum = common::warp_reduce_sum(acc[c]);
            if (lane == 0) { sm_acc[row_local][k_subwarp][c] = sum; }
        }
    }
    __syncthreads();
    if (k_subwarp == 0 && lane < MaxT && tok_ok[lane]) {
        const float sum = sm_acc[row_local][0][lane] + sm_acc[row_local][1][lane];
        out_bf16[static_cast<std::int64_t>(t0 + lane) * hidden + h] =
            __float2bfloat16_rn(sum);
    }
}

} // namespace

void launch_bf16_routed_moe(const __nv_bfloat16* x, std::int32_t tokens,
                            const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                            const std::int32_t* route_ids, const float* route_weights,
                            DeviceSubset subset, DeviceValidity validity,
                            MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                            const float* shared_coeff, const void* residual, void* out,
                            DType out_dtype, MoeEpilogue epilogue, const Bf16MoeScratch& scratch,
                            int sm_count, int small_t_limit, int atomic_t_thresh,
                            int grouped_tile_n, cudaStream_t stream) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    const std::int32_t K = spec.top_k;

    if (tokens <= small_t_limit) {
        // Direct-Route Decode fast path (zero grouping kernel!)
        const dim3 gu_grid((I + 3) / 4, K, tokens);
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            bf16_direct_gate_up_kernel<<<gu_grid, 128, 0, stream>>>(
                x, bank.gate_up, route_ids, subset, validity, hit_counter, act, scratch.mid_bf16, H,
                I, tokens, K);
        });
        CUDA_CHECK(cudaGetLastError());

        const dim3 dn_grid((H + 7) / 8, tokens);
        CUDA_CHECK(pdl::launch_dependent(pdl::LaunchConfig{dn_grid, dim3(256), 0, stream},
                                         bf16_direct_down_fused_kernel<8>, scratch.mid_bf16,
                                         bank.down, route_ids, route_weights, subset, validity,
                                         shared_out, shared_coeff, residual, out, out_dtype,
                                         epilogue, H, I, tokens, K));
        return;
    }

    // Medium / Large-M Grouped BF16 MMA
    const int tile_n = (grouped_tile_n >= 64) ? 64 : 32;
    launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, K, tile_n, subset, validity,
                        hit_counter, scratch.grp, stream);

    const bool use_atomic = (tokens >= atomic_t_thresh);
    const int blocks      = std::max(sm_count * 4, 64);

    if (tile_n == 64) {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            bf16_grouped_gate_up_mma_kernel<64><<<blocks, 128, 0, stream>>>(
                x, bank.gate_up, scratch.grp, act, scratch.mid_bf16, H, I);
        });
    } else {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            bf16_grouped_gate_up_mma_kernel<32><<<blocks, 128, 0, stream>>>(
                x, bank.gate_up, scratch.grp, act, scratch.mid_bf16, H, I);
        });
    }
    CUDA_CHECK(cudaGetLastError());

    if (use_atomic) {
        launch_zero_fp32_buffer(scratch.routed_sum, static_cast<std::size_t>(tokens) * H, stream);
        if (tile_n == 64) {
            bf16_grouped_down_mma_kernel<64, true><<<blocks, 128, 0, stream>>>(
                scratch.mid_bf16, bank.down, scratch.grp, scratch.routed_sum, H, I);
        } else {
            bf16_grouped_down_mma_kernel<32, true><<<blocks, 128, 0, stream>>>(
                scratch.mid_bf16, bank.down, scratch.grp, scratch.routed_sum, H, I);
        }
        CUDA_CHECK(cudaGetLastError());
        launch_finalize_routed_sum(scratch.routed_sum, shared_out, shared_coeff, residual, out,
                                   out_dtype, epilogue, validity, H, tokens, stream);
    } else {
        if (tile_n == 64) {
            bf16_grouped_down_mma_kernel<64, false><<<blocks, 128, 0, stream>>>(
                scratch.mid_bf16, bank.down, scratch.grp, scratch.contributions, H, I);
        } else {
            bf16_grouped_down_mma_kernel<32, false><<<blocks, 128, 0, stream>>>(
                scratch.mid_bf16, bank.down, scratch.grp, scratch.contributions, H, I);
        }
        CUDA_CHECK(cudaGetLastError());
        launch_combine_contributions(scratch.contributions, route_ids, route_weights, subset,
                                     shared_out, shared_coeff, residual, out, out_dtype, epilogue,
                                     validity, H, tokens, K, stream);
    }
}

void launch_bf16_shared_expert(const __nv_bfloat16* x, std::int32_t tokens,
                               const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                               DeviceValidity validity, __nv_bfloat16* mid_bf16,
                               __nv_bfloat16* out_bf16, cudaStream_t stream) {
    const auto* w_gu = static_cast<const __nv_bfloat16*>(weights.gate_up.qdata ? weights.gate_up.qdata
                                                                               : weights.gate_up.payload);
    const auto* w_dn = static_cast<const __nv_bfloat16*>(weights.down.qdata ? weights.down.qdata
                                                                            : weights.down.payload);
    if (tokens > 8 && (spec.hidden % 64 == 0) && (spec.intermediate % 64 == 0)) {
        if (tokens <= 64) {
            const dim3 gu_grid((spec.intermediate + 31) / 32, (tokens + 31) / 32);
            dispatch_moe_activation(spec.activation, [&](auto act) {
                bf16_shared_gate_up_mma_kernel<decltype(act), 32><<<gu_grid, 128, 0, stream>>>(
                    x, w_gu, act, validity, mid_bf16, spec.hidden, spec.intermediate, tokens);
            });
            CUDA_CHECK(cudaGetLastError());
            const dim3 dn_grid((spec.hidden + 63) / 64, (tokens + 31) / 32);
            bf16_shared_down_mma_kernel<32><<<dn_grid, 128, 0, stream>>>(
                mid_bf16, w_dn, validity, out_bf16, spec.hidden, spec.intermediate, tokens);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const dim3 gu_grid((spec.intermediate + 31) / 32, (tokens + 63) / 64);
            dispatch_moe_activation(spec.activation, [&](auto act) {
                bf16_shared_gate_up_mma_kernel<decltype(act), 64><<<gu_grid, 128, 0, stream>>>(
                    x, w_gu, act, validity, mid_bf16, spec.hidden, spec.intermediate, tokens);
            });
            CUDA_CHECK(cudaGetLastError());
            const dim3 dn_grid((spec.hidden + 63) / 64, (tokens + 63) / 64);
            bf16_shared_down_mma_kernel<64><<<dn_grid, 128, 0, stream>>>(
                mid_bf16, w_dn, validity, out_bf16, spec.hidden, spec.intermediate, tokens);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    if ((spec.hidden & 7) == 0 && (spec.intermediate & 7) == 0) {
        auto go = [&]<int MaxT>() {
            const dim3 gu_grid(spec.intermediate, (tokens + MaxT - 1) / MaxT);
            dispatch_moe_activation(spec.activation, [&](auto act) {
                bf16_shared_gate_up_multi_kernel<MaxT><<<gu_grid, 128, 0, stream>>>(
                    x, w_gu, act, validity, mid_bf16, spec.hidden, spec.intermediate, tokens);
            });
            CUDA_CHECK(cudaGetLastError());
            const dim3 dn_grid((spec.hidden + 1) / 2, (tokens + MaxT - 1) / MaxT);
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dn_grid, dim3(128), 0, stream},
                bf16_shared_down_multi_kernel<MaxT>, mid_bf16, w_dn, validity, out_bf16,
                spec.hidden, spec.intermediate, tokens));
        };
        if (tokens <= 1) go.template operator()<1>();
        else if (tokens <= 2) go.template operator()<2>();
        else if (tokens <= 4) go.template operator()<4>();
        else go.template operator()<8>();
        return;
    }
    const dim3 gu_grid((spec.intermediate + 3) / 4, tokens);
    dispatch_moe_activation(spec.activation, [&](auto act) {
        bf16_shared_gate_up_kernel<<<gu_grid, 128, 0, stream>>>(
            x, w_gu, act, validity, mid_bf16, spec.hidden, spec.intermediate, tokens);
    });
    CUDA_CHECK(cudaGetLastError());
    const dim3 dn_grid((spec.hidden + 3) / 4, tokens);
    bf16_shared_down_kernel<<<dn_grid, 128, 0, stream>>>(
        mid_bf16, w_dn, validity, out_bf16, spec.hidden, spec.intermediate, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
