#include "cuda_bridge.h"
#include "ninfer/ops/normalization.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/packet_emit.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__device__ __forceinline__ float silu_dev(float g) {
    const float e = __expf(-fabsf(g));
    return g >= 0.0F ? __fdividef(g, 1.0F + e) : __fdividef(g * e, 1.0F + e);
}

__device__ __forceinline__ float sigmoid_dev(float g) {
    const float e = __expf(-fabsf(g));
    return g >= 0.0F ? __fdividef(1.0F, 1.0F + e) : __fdividef(e, 1.0F + e);
}

// GateMode: 0 = None, 1 = SiLU, 2 = Sigmoid
template <bool UnitOffset, int GateMode>
__device__ __forceinline__ float apply_norm_epilogue(float x, float inv, float w, float g) {
    const float gain = UnitOffset ? (1.0F + w) : w;
    float y          = x * inv * gain;
    if constexpr (GateMode == 1) {
        y *= silu_dev(g);
    } else if constexpr (GateMode == 2) {
        y *= sigmoid_dev(g);
    }
    return y;
}

template <bool Fp32Weight>
__device__ __forceinline__ float load_weight_scalar(const void* w, int idx) {
    if constexpr (Fp32Weight) {
        return static_cast<const float*>(w)[idx];
    } else {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(w)[idx]);
    }
}

template <bool Fp32Weight>
__device__ __forceinline__ float2 load_weight_pair(const void* w, int pair_idx) {
    if constexpr (Fp32Weight) {
        return reinterpret_cast<const float2*>(w)[pair_idx];
    } else {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(w)[pair_idx]);
    }
}

template <bool Fp32Weight>
__device__ __forceinline__ void load_weight_vec8(const void* w, int vec_idx, float (&dst)[8]) {
    if constexpr (Fp32Weight) {
        const float4 a = reinterpret_cast<const float4*>(w)[vec_idx * 2];
        const float4 b = reinterpret_cast<const float4*>(w)[vec_idx * 2 + 1];
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else {
        const uint4 raw = reinterpret_cast<const uint4*>(w)[vec_idx];
        const float2 a  = common::bf16x2_bits_to_float2(raw.x);
        const float2 b  = common::bf16x2_bits_to_float2(raw.y);
        const float2 c  = common::bf16x2_bits_to_float2(raw.z);
        const float2 d  = common::bf16x2_bits_to_float2(raw.w);
        dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;
        dst[4] = c.x; dst[5] = c.y; dst[6] = d.x; dst[7] = d.y;
    }
}

// -----------------------------------------------------------------------------
// 1. RMSNorm fast paths: Warp-per-row (D <= 256) + Vec128 CTA (D <= 32768) + Generic
// -----------------------------------------------------------------------------
// residual_out can overwrite x or residual. Each thread reads its own
// elements before the write and uses the rounded sum for normalization.
template <bool UnitOffset, bool Fp32Weight, bool HasRes, int GateMode, bool SaveInv>
__launch_bounds__(128) __global__
    void rmsnorm_warp_bf16x2_kernel(const __nv_bfloat162* x,
                                    const void* __restrict__ weight,
                                    const __nv_bfloat162* residual,
                                    __nv_bfloat162* residual_out,
                                    const __nv_bfloat162* __restrict__ gate,
                                    __nv_bfloat162* __restrict__ out, float* __restrict__ inv_out,
                                    int d, std::int64_t rows, float eps) {
    constexpr int kWarpsPerBlock = 4;
    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const int pairs             = d >> 1;
    const std::int64_t row_base = row * pairs;
    float2 vals[4];
    float sum = 0.0F;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pair = lane + k * 32;
        if (pair < pairs) {
            float2 xf = __bfloat1622float2(x[row_base + pair]);
            if constexpr (HasRes) {
                const float2 rf        = __bfloat1622float2(residual[row_base + pair]);
                const __nv_bfloat162 r = __floats2bfloat162_rn(xf.x + rf.x, xf.y + rf.y);
                residual_out[row_base + pair] = r;
                xf                            = __bfloat1622float2(r);
            }
            vals[k] = xf;
            sum     = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sum));
        }
    }
    sum       = common::warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(d) + eps) : 0.0F;
    inv       = __shfl_sync(common::kFullWarpMask, inv, 0);
    if constexpr (SaveInv) {
        if (lane == 0) { inv_out[row] = inv; }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pair = lane + k * 32;
        if (pair < pairs) {
            const float2 wf = load_weight_pair<Fp32Weight>(weight, pair);
            float2 gf{0.0F, 0.0F};
            if constexpr (GateMode != 0) { gf = __bfloat1622float2(gate[row_base + pair]); }
            out[row_base + pair] = __floats2bfloat162_rn(
                apply_norm_epilogue<UnitOffset, GateMode>(vals[k].x, inv, wf.x, gf.x),
                apply_norm_epilogue<UnitOffset, GateMode>(vals[k].y, inv, wf.y, gf.y));
        }
    }
}

template <int Block, int MaxVecs, bool UnitOffset, bool Fp32Weight, bool HasRes, int GateMode,
          bool SaveInv>
__launch_bounds__(Block) __global__
    void rmsnorm_vec8_cta_kernel(const uint4* x_in, const void* __restrict__ weight,
                                 const uint4* res_in, uint4* res_out,
                                 const uint4* __restrict__ gate, uint4* __restrict__ out,
                                 float* __restrict__ inv_out, int d, float inv_d,
                                 std::int64_t rows, float eps) {
    constexpr int kWarps     = Block / 32;
    constexpr int kReduceW   = (kWarps <= 8) ? 8 : (kWarps <= 16) ? 16 : 32;
    constexpr bool kOverW    = (!HasRes && MaxVecs <= 2);
    const int tid            = static_cast<int>(threadIdx.x);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    const int vecs_per_row   = d >> 3;
    __shared__ float warp_sums[kWarps];

    for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::int64_t row_base = row * vecs_per_row;
        uint4 cached[MaxVecs];
        uint4 w_bf16_ov[kOverW && !Fp32Weight ? MaxVecs : 1]{};
        float4 w_f32_ov_a[kOverW && Fp32Weight ? MaxVecs : 1]{};
        float4 w_f32_ov_b[kOverW && Fp32Weight ? MaxVecs : 1]{};
        float sum = 0.0F;
#pragma unroll
        for (int k = 0; k < MaxVecs; ++k) {
            const int v = tid + k * Block;
            if (v < vecs_per_row) {
                uint4 xv = x_in[row_base + v];
                if constexpr (kOverW) {
                    if constexpr (Fp32Weight) {
                        w_f32_ov_a[k] = __ldg(reinterpret_cast<const float4*>(weight) + v * 2);
                        w_f32_ov_b[k] = __ldg(reinterpret_cast<const float4*>(weight) + v * 2 + 1);
                    } else {
                        w_bf16_ov[k] = __ldg(reinterpret_cast<const uint4*>(weight) + v);
                    }
                }
                if constexpr (HasRes) {
                    const uint4 rv = res_in[row_base + v];
                    auto add2      = [](std::uint32_t a, std::uint32_t b) {
                        const float2 af = common::bf16x2_bits_to_float2(a);
                        const float2 bf = common::bf16x2_bits_to_float2(b);
                        return common::pack_bf16x2(af.x + bf.x, af.y + bf.y);
                    };
                    xv                    = make_uint4(add2(xv.x, rv.x), add2(xv.y, rv.y),
                                                       add2(xv.z, rv.z), add2(xv.w, rv.w));
                    res_out[row_base + v] = xv;
                }
                cached[k]       = xv;
                const float2 f0 = common::bf16x2_bits_to_float2(xv.x);
                const float2 f1 = common::bf16x2_bits_to_float2(xv.y);
                const float2 f2 = common::bf16x2_bits_to_float2(xv.z);
                const float2 f3 = common::bf16x2_bits_to_float2(xv.w);
                sum             = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sum));
                sum             = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum));
                sum             = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sum));
                sum             = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sum));
            }
        }
        // Single-barrier reduction: every warp reduces warp_sums locally -> zero second __syncthreads()!
        sum = common::warp_reduce_sum(sum);
        if (lane == 0) { warp_sums[warp] = sum; }
        __syncthreads();
        float total = (lane < kWarps) ? warp_sums[lane] : 0.0F;
        total       = common::warp_reduce_sum<kReduceW>(total);
        const float inv =
            rsqrtf(fmaf(__shfl_sync(common::kFullWarpMask, total, 0), inv_d, eps));
        if constexpr (SaveInv) {
            if (tid == 0) { inv_out[row] = inv; }
        }
#pragma unroll
        for (int k = 0; k < MaxVecs; ++k) {
            const int v = tid + k * Block;
            if (v < vecs_per_row) {
                const uint4 xv = cached[k];
                float w[8];
                if constexpr (kOverW) {
                    if constexpr (Fp32Weight) {
                        w[0] = w_f32_ov_a[k].x; w[1] = w_f32_ov_a[k].y;
                        w[2] = w_f32_ov_a[k].z; w[3] = w_f32_ov_a[k].w;
                        w[4] = w_f32_ov_b[k].x; w[5] = w_f32_ov_b[k].y;
                        w[6] = w_f32_ov_b[k].z; w[7] = w_f32_ov_b[k].w;
                    } else {
                        const float2 a = common::bf16x2_bits_to_float2(w_bf16_ov[k].x);
                        const float2 b = common::bf16x2_bits_to_float2(w_bf16_ov[k].y);
                        const float2 c = common::bf16x2_bits_to_float2(w_bf16_ov[k].z);
                        const float2 e = common::bf16x2_bits_to_float2(w_bf16_ov[k].w);
                        w[0] = a.x; w[1] = a.y; w[2] = b.x; w[3] = b.y;
                        w[4] = c.x; w[5] = c.y; w[6] = e.x; w[7] = e.y;
                    }
                } else {
                    load_weight_vec8<Fp32Weight>(weight, v, w);
                }
                const float2 f0 = common::bf16x2_bits_to_float2(xv.x);
                const float2 f1 = common::bf16x2_bits_to_float2(xv.y);
                const float2 f2 = common::bf16x2_bits_to_float2(xv.z);
                const float2 f3 = common::bf16x2_bits_to_float2(xv.w);
                float g[8]{};
                if constexpr (GateMode != 0) {
                    const uint4 gv  = gate[row_base + v];
                    const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
                    const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
                    const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
                    const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
                    g[0] = g0.x; g[1] = g0.y; g[2] = g1.x; g[3] = g1.y;
                    g[4] = g2.x; g[5] = g2.y; g[6] = g3.x; g[7] = g3.y;
                }
                out[row_base + v] = make_uint4(
                    common::pack_bf16x2(apply_norm_epilogue<UnitOffset, GateMode>(f0.x, inv, w[0], g[0]),
                                        apply_norm_epilogue<UnitOffset, GateMode>(f0.y, inv, w[1], g[1])),
                    common::pack_bf16x2(apply_norm_epilogue<UnitOffset, GateMode>(f1.x, inv, w[2], g[2]),
                                        apply_norm_epilogue<UnitOffset, GateMode>(f1.y, inv, w[3], g[3])),
                    common::pack_bf16x2(apply_norm_epilogue<UnitOffset, GateMode>(f2.x, inv, w[4], g[4]),
                                        apply_norm_epilogue<UnitOffset, GateMode>(f2.y, inv, w[5], g[5])),
                    common::pack_bf16x2(apply_norm_epilogue<UnitOffset, GateMode>(f3.x, inv, w[6], g[6]),
                                        apply_norm_epilogue<UnitOffset, GateMode>(f3.y, inv, w[7], g[7])));
            }
        }
        if (row + gridDim.x < rows) { __syncthreads(); }
    }
}

// Each warp finishes the same eight-way reduction. The caller supplies
// fresh storage per reduction until the next block barrier.
__device__ __forceinline__ float broadcast_sum_256(float value, float* sums) {
    const int lane = threadIdx.x & 31;
    value          = common::warp_reduce_sum(value);
    if (lane == 0) { sums[threadIdx.x >> 5] = value; }
    __syncthreads();
    return common::warp_sum<8>(sums[lane & 7]);
}

template <bool UnitOffset, bool Fp32Weight, bool HasRes, int GateMode, bool SaveInv,
          bool ReplaceX, bool ReplaceResidual>
__global__ void rmsnorm_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                       const void* __restrict__ weight,
                                       const __nv_bfloat16* __restrict__ residual,
                                       __nv_bfloat16* __restrict__ residual_out,
                                       const __nv_bfloat16* __restrict__ gate,
                                       __nv_bfloat16* __restrict__ out,
                                       float* __restrict__ inv_out, int d, std::int64_t rows,
                                       float eps) {
    // In the strided loop, retain independent loads across iterations.
    // An overwritten input is read only through the read/write pointer.
    const auto* input = ReplaceX ? residual_out : x;
    const auto* skip  = ReplaceResidual ? residual_out : residual;
    __shared__ float warp_sums[8];
    for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::int64_t base = row * d;
        float sum               = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            __nv_bfloat16 xv = input[base + i];
            if constexpr (HasRes) {
                xv                   = __float2bfloat16_rn(__bfloat162float(xv) +
                                                           __bfloat162float(skip[base + i]));
                residual_out[base + i] = xv;
            }
            const float xf = __bfloat162float(xv);
            sum            = fmaf(xf, xf, sum);
        }
        const float inv = rsqrtf(broadcast_sum_256(sum, warp_sums) / static_cast<float>(d) + eps);
        if constexpr (SaveInv) {
            if (threadIdx.x == 0) { inv_out[row] = inv; }
        }
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float xf = __bfloat162float(HasRes ? residual_out[base + i] : input[base + i]);
            const float wf = load_weight_scalar<Fp32Weight>(weight, i);
            const float gf = GateMode != 0 ? __bfloat162float(gate[base + i]) : 0.0F;
            out[base + i]  = __float2bfloat16_rn(
                apply_norm_epilogue<UnitOffset, GateMode>(xf, inv, wf, gf));
        }
        if (row + gridDim.x < rows) { __syncthreads(); }
    }
}

template <bool UnitOffset, bool Fp32Weight, bool HasRes, int GateMode, bool SaveInv>
void dispatch_rmsnorm_impl(const Tensor& x, const Tensor& weight, const Tensor* residual,
                           Tensor* residual_out, const Tensor* gate, Tensor& out, Tensor* inv_out,
                           float eps, cudaStream_t stream) {
    const int d             = x.ne[0];
    const std::int64_t rows = common::tensor_outer_rows(x);
    if (d == 0 || rows == 0) { return; }

    const auto* xp  = static_cast<const __nv_bfloat16*>(x.data);
    const auto* rp  = HasRes ? static_cast<const __nv_bfloat16*>(residual->data) : nullptr;
    auto* rop       = HasRes ? static_cast<__nv_bfloat16*>(residual_out->data) : nullptr;
    const auto* gp  = GateMode != 0 ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr;
    auto* op        = static_cast<__nv_bfloat16*>(out.data);
    auto* ip        = SaveInv ? static_cast<float*>(inv_out->data) : nullptr;

    const bool align4 = common::is_aligned_ptr(xp, 4) && common::is_aligned_ptr(op, 4) &&
                        common::is_aligned_ptr(weight.data, Fp32Weight ? 8 : 4) &&
                        (!HasRes || (common::is_aligned_ptr(rp, 4) && common::is_aligned_ptr(rop, 4))) &&
                        (GateMode == 0 || common::is_aligned_ptr(gp, 4));
    if (d <= 256 && (d % 2) == 0 && align4) {
        const unsigned blocks = static_cast<unsigned>((rows + 3) / 4);
        rmsnorm_warp_bf16x2_kernel<UnitOffset, Fp32Weight, HasRes, GateMode, SaveInv>
            <<<blocks, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(xp), weight.data,
                reinterpret_cast<const __nv_bfloat162*>(rp),
                reinterpret_cast<__nv_bfloat162*>(rop),
                reinterpret_cast<const __nv_bfloat162*>(gp),
                reinterpret_cast<__nv_bfloat162*>(op), ip, d, rows, eps);
        return;
    }

    const bool align16 =
        (d % 8) == 0 && common::is_aligned_ptr(xp, 16) && common::is_aligned_ptr(op, 16) &&
        common::is_aligned_ptr(weight.data, 16) &&
        (!HasRes || (common::is_aligned_ptr(rp, 16) && common::is_aligned_ptr(rop, 16))) &&
        (GateMode == 0 || common::is_aligned_ptr(gp, 16));
    const unsigned grid  = static_cast<unsigned>(std::min<std::int64_t>(rows, 65535));
    const float inv_d    = 1.0F / static_cast<float>(d);
    const auto launch_v8 = [&]<int Block, int MaxVecs>() {
        rmsnorm_vec8_cta_kernel<Block, MaxVecs, UnitOffset, Fp32Weight, HasRes, GateMode, SaveInv>
            <<<grid, Block, 0, stream>>>(
                reinterpret_cast<const uint4*>(xp), weight.data,
                reinterpret_cast<const uint4*>(rp), reinterpret_cast<uint4*>(rop),
                reinterpret_cast<const uint4*>(gp), reinterpret_cast<uint4*>(op), ip, d, inv_d,
                rows, eps);
    };
    if (align16 && d <= 2048) {
        launch_v8.template operator()<256, 1>();
        return;
    }
    if (align16 && d <= 4096) {
        launch_v8.template operator()<512, 1>();
        return;
    }
    if (align16 && d == 5120) {
        launch_v8.template operator()<320, 2>();
        return;
    }
    if (align16 && d <= 8192) {
        launch_v8.template operator()<512, 2>();
        return;
    }
    if (align16 && d <= 16384) {
        launch_v8.template operator()<512, 4>();
        return;
    }
    if (align16 && d <= 32768) {
        launch_v8.template operator()<512, 8>();
        return;
    }
    auto launch_generic = [&]<bool ReplaceX, bool ReplaceResidual>() {
        rmsnorm_generic_kernel<UnitOffset, Fp32Weight, HasRes, GateMode, SaveInv, ReplaceX,
                               ReplaceResidual><<<grid, 256, 0, stream>>>(
            ReplaceX ? nullptr : xp, weight.data, ReplaceResidual ? nullptr : rp, rop, gp, op,
            ip, d, rows, eps);
    };
    if constexpr (HasRes) {
        if (xp == rop && rp == rop) { return launch_generic.template operator()<true, true>(); }
        if (xp == rop) { return launch_generic.template operator()<true, false>(); }
        if (rp == rop) { return launch_generic.template operator()<false, true>(); }
    }
    launch_generic.template operator()<false, false>();
}

// -----------------------------------------------------------------------------
// 2. Unified Single-Pass Fused RMSNorm [+ Residual] [+ Gate] -> ActivationPacket
//    PktMode: 0 = FP8_ROW_A8, 1 = MXFP8_A8, 2 = FP8_BLOCK_A8, 3 = NVFP4_RowMajor,
//             4 = NVFP4_Tiled128, 5 = NVFP4_Tiled256
// -----------------------------------------------------------------------------
template <int PktMode, bool WriteBf16, bool UnitOffset, bool Fp32Weight, bool HasRes, int GateMode,
          bool SaveInv>
__launch_bounds__(256, 2) __global__ void rmsnorm_to_packet_kernel(
    const uint4* x, const void* __restrict__ weight,
    const uint4* residual, uint4* residual_out,
    const uint4* __restrict__ gate, std::uint8_t* __restrict__ codes, void* __restrict__ scales,
    uint4* __restrict__ bf16_out, float* __restrict__ inv_out, int k, int tokens, float eps,
    float nvfp4_input_scale) {
    __shared__ float warp_sums[8];
    __shared__ float inv_shared;
    __shared__ float token_scale_shared;

    const int token        = static_cast<int>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int vecs_per_row = k >> 3; // 8 elements per uint4
    const std::int64_t row_vec_base = static_cast<std::int64_t>(token) * vecs_per_row;

    // Pass 1: compute sum of squares (and optional fused residual_add).
    // Static compile-time unroll over kMaxCache=4 guarantees x_cache stays in registers (0 local spill!).
    constexpr int kMaxCache  = 4;
    const int total_iter_all = (vecs_per_row + 255) / 256;
    const bool use_reg_cache = (total_iter_all <= kMaxCache);
    uint4 x_cache[kMaxCache];
    float sum_sq = 0.0F;
    auto process_x = [&](int v) -> uint4 {
        uint4 xv = x[row_vec_base + v];
        if constexpr (HasRes) {
            const uint4 rv = residual[row_vec_base + v];
            auto add2      = [](std::uint32_t a, std::uint32_t b) {
                const float2 af = common::bf16x2_bits_to_float2(a);
                const float2 bf = common::bf16x2_bits_to_float2(b);
                return common::pack_bf16x2(af.x + bf.x, af.y + bf.y);
            };
            xv = make_uint4(add2(xv.x, rv.x), add2(xv.y, rv.y), add2(xv.z, rv.z),
                            add2(xv.w, rv.w));
            residual_out[row_vec_base + v] = xv;
        }
        const float2 f0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 f1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 f2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 f3 = common::bf16x2_bits_to_float2(xv.w);
        sum_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sum_sq));
        sum_sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum_sq));
        sum_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sum_sq));
        sum_sq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sum_sq));
        return xv;
    };
    if (use_reg_cache) {
#pragma unroll
        for (int iter = 0; iter < kMaxCache; ++iter) {
            const int v = iter * 256 + tid;
            if (v < vecs_per_row) { x_cache[iter] = process_x(v); }
        }
    } else {
        for (int iter = 0; iter < total_iter_all; ++iter) {
            const int v = iter * 256 + tid;
            if (v < vecs_per_row) { (void)process_x(v); }
        }
    }
    const float block_sum = common::block_reduce_sum<256>(sum_sq, warp_sums);
    if (tid == 0) {
        const float inv = rsqrtf(block_sum / static_cast<float>(k) + eps);
        inv_shared      = inv;
        if constexpr (SaveInv) { inv_out[token] = inv; }
    }
    __syncthreads();
    const float inv    = inv_shared;
    const uint4* x_src = HasRes ? residual_out : x;

    auto compute_vec8_val = [&](uint4 xv, int v, float (&vals)[8]) {
        float w[8];
        load_weight_vec8<Fp32Weight>(weight, v, w);
        const float2 f0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 f1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 f2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 f3 = common::bf16x2_bits_to_float2(xv.w);
        float g[8]{};
        if constexpr (GateMode != 0) {
            const uint4 gv  = gate[row_vec_base + v];
            const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
            const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
            const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
            const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
            g[0] = g0.x; g[1] = g0.y; g[2] = g1.x; g[3] = g1.y;
            g[4] = g2.x; g[5] = g2.y; g[6] = g3.x; g[7] = g3.y;
        }
        vals[0] = apply_norm_epilogue<UnitOffset, GateMode>(f0.x, inv, w[0], g[0]);
        vals[1] = apply_norm_epilogue<UnitOffset, GateMode>(f0.y, inv, w[1], g[1]);
        vals[2] = apply_norm_epilogue<UnitOffset, GateMode>(f1.x, inv, w[2], g[2]);
        vals[3] = apply_norm_epilogue<UnitOffset, GateMode>(f1.y, inv, w[3], g[3]);
        vals[4] = apply_norm_epilogue<UnitOffset, GateMode>(f2.x, inv, w[4], g[4]);
        vals[5] = apply_norm_epilogue<UnitOffset, GateMode>(f2.y, inv, w[5], g[5]);
        vals[6] = apply_norm_epilogue<UnitOffset, GateMode>(f3.x, inv, w[6], g[6]);
        vals[7] = apply_norm_epilogue<UnitOffset, GateMode>(f3.y, inv, w[7], g[7]);
    };
    auto load_x_cached = [&](int iter, int v) -> uint4 {
        if (!use_reg_cache) { return x_src[row_vec_base + v]; }
        if (iter == 0) { return x_cache[0]; }
        if (iter == 1) { return x_cache[1]; }
        if (iter == 2) { return x_cache[2]; }
        return x_cache[3];
    };
    auto compute_vec8 = [&](int v, float (&vals)[8]) {
        compute_vec8_val(load_x_cached(v >> 8, v), v, vals);
    };

    if constexpr (PktMode == 0) {
        // FP8_ROW_A8: zero val_cache local spill! x_cache[0..3] stays 100% in registers
        // and weights stay L1-resident; recompute norm in Pass 3 with 0 extra regs & 0 HBM traffic.
        float amax = 0.0F;
        auto run_amax = [&](uint4 xv, int v) {
            float vals[8];
            compute_vec8_val(xv, v, vals);
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(vals[j])); }
            if constexpr (WriteBf16) {
                bf16_out[row_vec_base + v] = make_uint4(
                    common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                    common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
            }
        };
        if (use_reg_cache) {
#pragma unroll
            for (int iter = 0; iter < kMaxCache; ++iter) {
                const int v = iter * 256 + tid;
                if (v < vecs_per_row) { run_amax(x_cache[iter], v); }
            }
        } else {
            for (int iter = 0; iter < total_iter_all; ++iter) {
                const int v = iter * 256 + tid;
                if (v < vecs_per_row) { run_amax(x_src[row_vec_base + v], v); }
            }
        }
        amax = common::warp_max(amax);
        if (lane == 0) { warp_sums[warp] = amax; }
        __syncthreads();
        if (warp == 0) {
            amax = lane < 8 ? warp_sums[lane] : 0.0F;
            amax = common::warp_max(amax);
            if (lane == 0) {
                token_scale_shared = amax > 0.0F ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
            }
        }
        __syncthreads();
        const float sc     = token_scale_shared;
        const float inv_sc = sc > 0.0F ? 1.0F / sc : 0.0F;
        auto* c_vec        = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);
        auto emit_fp8      = [&](uint4 xv, int v) {
            float vals[8];
            compute_vec8_val(xv, v, vals);
            const std::uint32_t q0 = __nv_cvt_float2_to_fp8x2(make_float2(vals[0] * inv_sc, vals[1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t q1 = __nv_cvt_float2_to_fp8x2(make_float2(vals[2] * inv_sc, vals[3] * inv_sc), __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t q2 = __nv_cvt_float2_to_fp8x2(make_float2(vals[4] * inv_sc, vals[5] * inv_sc), __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t q3 = __nv_cvt_float2_to_fp8x2(make_float2(vals[6] * inv_sc, vals[7] * inv_sc), __NV_SATFINITE, __NV_E4M3);
            c_vec[v] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
        };
        if (use_reg_cache) {
#pragma unroll
            for (int iter = 0; iter < kMaxCache; ++iter) {
                const int v = iter * 256 + tid;
                if (v < vecs_per_row) { emit_fp8(x_cache[iter], v); }
            }
        } else {
            for (int iter = 0; iter < total_iter_all; ++iter) {
                const int v = iter * 256 + tid;
                if (v < vecs_per_row) { emit_fp8(x_src[row_vec_base + v], v); }
            }
        }
        if (tid == 0) { static_cast<float*>(scales)[token] = sc; }
    } else if constexpr (PktMode == 1) {
        // MXFP8_A8: 4 consecutive threads = 1 32-element group (100% coalesced, single pass!)
        const int part       = tid & 3;
        auto* c_vec          = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);
        auto* s_out          = static_cast<std::uint8_t*>(scales) +
                               static_cast<std::int64_t>(token) * (k / 32);
        const int total_iter = (vecs_per_row + 255) / 256;
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            float amax = 0.0F;
            if (valid) {
                compute_vec8(v, vals);
#pragma unroll
                for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(vals[j])); }
                if constexpr (WriteBf16) {
                    bf16_out[row_vec_base + v] = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 4));
            if (valid) {
                const auto sc = common::fp8_ue8m0_scale(amax);
                unsigned q[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    q[p] = common::fp8_quant_code2(vals[2 * p], vals[2 * p + 1], sc.inverse_scale);
                }
                c_vec[v] = make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16));
                if (part == 0) { s_out[v >> 2] = sc.scale; }
            }
        }
    } else if constexpr (PktMode == 2) {
        // FP8_BLOCK_A8: 16 consecutive threads (half-warp) = 1 128-element K-block
        const int sublane    = tid & 15;
        auto* c_vec          = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);
        auto* s_out          = static_cast<float*>(scales);
        const int total_iter = (vecs_per_row + 255) / 256;
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            float amax = 0.0F;
            if (valid) {
                compute_vec8(v, vals);
#pragma unroll
                for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(vals[j])); }
                if constexpr (WriteBf16) {
                    bf16_out[row_vec_base + v] = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 16));
            if (valid) {
                const float sc     = amax > 0.0F ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
                const float inv_sc = sc > 0.0F ? 1.0F / sc : 0.0F;
                const std::uint32_t q0 = __nv_cvt_float2_to_fp8x2(make_float2(vals[0] * inv_sc, vals[1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q1 = __nv_cvt_float2_to_fp8x2(make_float2(vals[2] * inv_sc, vals[3] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q2 = __nv_cvt_float2_to_fp8x2(make_float2(vals[4] * inv_sc, vals[5] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q3 = __nv_cvt_float2_to_fp8x2(make_float2(vals[6] * inv_sc, vals[7] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                c_vec[v] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
                if (sublane == 0) {
                    const int kb = v >> 4;
                    s_out[static_cast<std::int64_t>(kb) * tokens + token] = sc;
                }
            }
        }
    } else {
        // NVFP4_A4 (PktMode 3=RowMajor, 4=Tiled128, 5=Tiled256):
        // 2 consecutive threads = 1 16-element group -> 1-step butterfly max + coalesced uint32_t store!
        const int half       = tid & 1;
        const int groups_per_row = k >> 4;
        auto* c_u32 = reinterpret_cast<std::uint32_t*>(
            codes + static_cast<std::int64_t>(token) * (k >> 1));
        auto* s_out          = static_cast<std::uint8_t*>(scales);
        const int total_iter = (vecs_per_row + 255) / 256;
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            float amax = 0.0F;
            if (valid) {
                compute_vec8(v, vals);
#pragma unroll
                for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(vals[j])); }
                if constexpr (WriteBf16) {
                    bf16_out[row_vec_base + v] = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 2));
            if (valid) {
                const std::uint8_t sc = common::nvfp4_activation_scale(amax, nvfp4_input_scale);
                std::uint32_t packed  = 0;
                if (sc != 0) {
                    const float dec = common::decode_e4m3(sc);
                    const std::uint8_t b0 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[0], vals[1]), nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    const std::uint8_t b1 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[2], vals[3]), nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    const std::uint8_t b2 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[4], vals[5]), nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    const std::uint8_t b3 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[6], vals[7]), nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    packed = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 8) |
                             (static_cast<std::uint32_t>(b2) << 16) |
                             (static_cast<std::uint32_t>(b3) << 24);
                }
                c_u32[v] = packed;
                if (half == 0) {
                    const int group = v >> 1;
                    if constexpr (PktMode == 4) {
                        s_out[cuda_detail::nvfp4_tiled_scale_offset<128>(token, group, groups_per_row)] = sc;
                    } else if constexpr (PktMode == 5) {
                        s_out[cuda_detail::nvfp4_tiled_scale_offset<256>(token, group, groups_per_row)] = sc;
                    } else {
                        s_out[static_cast<std::int64_t>(token) * groups_per_row + group] = sc;
                    }
                }
            }
        }
    }
}


template <int PktMode, int GateMode, int HeadVecs>
__launch_bounds__(256, 2) __global__ void head_rmsnorm_to_packet_kernel(
    const uint4* __restrict__ x, const void* __restrict__ weight, const uint4* __restrict__ gate,
    std::uint8_t* __restrict__ codes, void* __restrict__ scales, uint4* __restrict__ bf16_out,
    int k, int tokens, float eps, float nvfp4_input_scale, bool unit_offset, bool fp32_weight) {
    __shared__ float warp_sums[8];
    __shared__ float token_scale_shared;

    const int token                 = static_cast<int>(blockIdx.x);
    const int tid                   = static_cast<int>(threadIdx.x);
    const int lane                  = tid & 31;
    const int warp                  = tid >> 5;
    const int vecs_per_row          = k >> 3;
    const int total_iter            = (vecs_per_row + 255) / 256;
    const std::int64_t row_vec_base = static_cast<std::int64_t>(token) * vecs_per_row;
    constexpr float kInvHeadDim     = 1.0F / static_cast<float>(HeadVecs * 8);

    auto compute_head_vec8 = [&](int v, bool valid, float (&vals)[8]) {
        float f[8]{};
        float ss = 0.0F;
        if (valid) {
            const uint4 xv  = x[row_vec_base + v];
            const float2 f0 = common::bf16x2_bits_to_float2(xv.x);
            const float2 f1 = common::bf16x2_bits_to_float2(xv.y);
            const float2 f2 = common::bf16x2_bits_to_float2(xv.z);
            const float2 f3 = common::bf16x2_bits_to_float2(xv.w);
            f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
            f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
            ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss));
            ss = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss));
            ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
            ss = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss));
        }
        if constexpr (HeadVecs >= 32) { ss += __shfl_xor_sync(0xffffffffU, ss, 16, HeadVecs); }
        if constexpr (HeadVecs >= 16) { ss += __shfl_xor_sync(0xffffffffU, ss, 8, HeadVecs); }
        if constexpr (HeadVecs >= 8) { ss += __shfl_xor_sync(0xffffffffU, ss, 4, HeadVecs); }
        ss += __shfl_xor_sync(0xffffffffU, ss, 2, HeadVecs);
        ss += __shfl_xor_sync(0xffffffffU, ss, 1, HeadVecs);
        if (valid) {
            const float inv = rsqrtf(ss * kInvHeadDim + eps);
            float w[8];
            if (fp32_weight) { load_weight_vec8<true>(weight, v & (HeadVecs - 1), w); }
            else { load_weight_vec8<false>(weight, v & (HeadVecs - 1), w); }
            float g[8]{};
            if constexpr (GateMode != 0) {
                const uint4 gv  = gate[row_vec_base + v];
                const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
                const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
                const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
                const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
                g[0] = g0.x; g[1] = g0.y; g[2] = g1.x; g[3] = g1.y;
                g[4] = g2.x; g[5] = g2.y; g[6] = g3.x; g[7] = g3.y;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vals[j] = unit_offset ? apply_norm_epilogue<true, GateMode>(f[j], inv, w[j], g[j])
                                      : apply_norm_epilogue<false, GateMode>(f[j], inv, w[j], g[j]);
            }
        }
    };

    if constexpr (PktMode == 0) {
        const bool use_reg_cache = (total_iter <= 4);
        float val_cache[4][8];
        float amax = 0.0F;
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            compute_head_vec8(v, valid, vals);
            if (valid) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    amax = fmaxf(amax, fabsf(vals[j]));
                    if (use_reg_cache) { val_cache[iter][j] = vals[j]; }
                }
                if (bf16_out != nullptr) {
                    bf16_out[row_vec_base + v] = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                }
            }
        }
        amax = common::warp_max(amax);
        if (lane == 0) { warp_sums[warp] = amax; }
        __syncthreads();
        if (warp == 0) {
            amax = lane < 8 ? warp_sums[lane] : 0.0F;
            amax = common::warp_max(amax);
            if (lane == 0) {
                token_scale_shared = amax > 0.0F ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
            }
        }
        __syncthreads();
        const float sc     = token_scale_shared;
        const float inv_sc = sc > 0.0F ? 1.0F / sc : 0.0F;
        auto* c_vec        = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            if (use_reg_cache) {
                if (valid) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { vals[j] = val_cache[iter][j]; }
                }
            } else {
                compute_head_vec8(v, valid, vals);
            }
            if (valid) {
                const std::uint32_t q0 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[0] * inv_sc, vals[1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q1 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[2] * inv_sc, vals[3] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[4] * inv_sc, vals[5] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q3 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[6] * inv_sc, vals[7] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                c_vec[v] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
            }
        }
        if (tid == 0) { static_cast<float*>(scales)[token] = sc; }
    } else if constexpr (PktMode == 1) {
        const int part = tid & 3;
        auto* c_vec    = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);
        auto* s_out =
            static_cast<std::uint8_t*>(scales) + static_cast<std::int64_t>(token) * (k / 32);
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            compute_head_vec8(v, valid, vals);
            float amax = 0.0F;
            if (valid) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(vals[j])); }
                if (bf16_out != nullptr) {
                    bf16_out[row_vec_base + v] = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 4));
            if (valid) {
                const auto sc = common::fp8_ue8m0_scale(amax);
                unsigned q[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    q[p] = common::fp8_quant_code2(vals[2 * p], vals[2 * p + 1], sc.inverse_scale);
                }
                c_vec[v] = make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16));
                if (part == 0) { s_out[v >> 2] = sc.scale; }
            }
        }
    } else if constexpr (PktMode == 2) {
        const int sublane = tid & 15;
        auto* c_vec       = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);
        auto* s_out       = static_cast<float*>(scales);
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            compute_head_vec8(v, valid, vals);
            float amax = 0.0F;
            if (valid) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(vals[j])); }
                if (bf16_out != nullptr) {
                    bf16_out[row_vec_base + v] = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 16));
            if (valid) {
                const float sc     = amax > 0.0F ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
                const float inv_sc = sc > 0.0F ? 1.0F / sc : 0.0F;
                const std::uint32_t q0 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[0] * inv_sc, vals[1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q1 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[2] * inv_sc, vals[3] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[4] * inv_sc, vals[5] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t q3 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[6] * inv_sc, vals[7] * inv_sc), __NV_SATFINITE, __NV_E4M3);
                c_vec[v] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
                if (sublane == 0) {
                    const int kb = v >> 4;
                    s_out[static_cast<std::int64_t>(kb) * tokens + token] = sc;
                }
            }
        }
    } else {
        const int half           = tid & 1;
        const int groups_per_row = k >> 4;
        auto* c_u32 = reinterpret_cast<std::uint32_t*>(
            codes + static_cast<std::int64_t>(token) * (k >> 1));
        auto* s_out = static_cast<std::uint8_t*>(scales);
        for (int iter = 0; iter < total_iter; ++iter) {
            const int v      = iter * 256 + tid;
            const bool valid = v < vecs_per_row;
            float vals[8]{};
            compute_head_vec8(v, valid, vals);
            float amax = 0.0F;
            if (valid) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(vals[j])); }
                if (bf16_out != nullptr) {
                    bf16_out[row_vec_base + v] = make_uint4(
                        common::pack_bf16x2(vals[0], vals[1]), common::pack_bf16x2(vals[2], vals[3]),
                        common::pack_bf16x2(vals[4], vals[5]), common::pack_bf16x2(vals[6], vals[7]));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 2));
            if (valid) {
                const std::uint8_t sc = common::nvfp4_activation_scale(amax, nvfp4_input_scale);
                std::uint32_t packed  = 0;
                if (sc != 0) {
                    const float dec = common::decode_e4m3(sc);
                    const std::uint8_t b0 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[0], vals[1]),
                                                        nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    const std::uint8_t b1 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[2], vals[3]),
                                                        nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    const std::uint8_t b2 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[4], vals[5]),
                                                        nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    const std::uint8_t b3 = __nv_cvt_float2_to_fp4x2(
                        common::nvfp4_activation_values(make_float2(vals[6], vals[7]),
                                                        nvfp4_input_scale, dec),
                        __NV_E2M1, cudaRoundNearest);
                    packed = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 8) |
                             (static_cast<std::uint32_t>(b2) << 16) |
                             (static_cast<std::uint32_t>(b3) << 24);
                }
                c_u32[v] = packed;
                if (half == 0) {
                    const int group = v >> 1;
                    if constexpr (PktMode == 4) {
                        s_out[cuda_detail::nvfp4_tiled_scale_offset<128>(token, group,
                                                                         groups_per_row)] = sc;
                    } else if constexpr (PktMode == 5) {
                        s_out[cuda_detail::nvfp4_tiled_scale_offset<256>(token, group,
                                                                         groups_per_row)] = sc;
                    } else {
                        s_out[static_cast<std::int64_t>(token) * groups_per_row + group] = sc;
                    }
                }
            }
        }
    }
}

template <int GateMode>
void rmsnorm_to_packet_impl(const Tensor& x, const Tensor& weight, const Tensor* gate,
                            const ActivationPacketPlan& plan, ActivationPacket& out_packet,
                            const ExecutionView& exec, const RmsNormOptions& opts,
                            const char* op_name) {
    if (!exec.valid()) { throw std::invalid_argument(std::string(op_name) + ": invalid ExecutionView"); }
    if (x.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": x must be [K, T] or [D_head, H, T]");
    }
    const auto head_width = static_cast<std::int64_t>(x.ne[0]) * x.ne[1];
    const bool is_head_norm =
        (x.ne[2] > 1) ||
        (out_packet.k > 0 && x.ne[0] != out_packet.k && head_width == out_packet.k);
    if (!is_head_norm && x.ne[2] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": x must be 2D [K, T] or 3D [D_head, H, T]");
    }
    const int head_dim = is_head_norm ? x.ne[0] : 0;
    const int k        = is_head_norm ? static_cast<int>(head_width) : x.ne[0];
    const int tokens   = is_head_norm ? x.ne[2] : x.ne[1];
    auto bound         = out_packet;
    const auto tgt = cuda_detail::bind_fused_packet_target(plan, bound, k, tokens, opts.write_bf16,
                                                           exec.device_id(), op_name);
    Tensor bf16_target = is_head_norm && tgt.bf16_out
                             ? bound.bf16_view.view({x.ne[0], x.ne[1], tokens})
                             : bound.bf16_view;

    if (tgt.runtime_kind == common::kPktTagBf16Alias ||
        tgt.runtime_kind == common::kPktTagBf16Copy) {
        if constexpr (GateMode == 0) {
            rmsnorm(x, weight, bf16_target, exec, opts);
        } else {
            gated_rmsnorm(x, weight, *gate, bf16_target,
                          GateMode == 1 ? NormGateKind::SiLU : NormGateKind::Sigmoid, exec, opts);
        }
        out_packet = bound;
        return;
    }

    common::validate_rmsnorm(x, weight, tgt.bf16_out ? &bf16_target : nullptr, gate, opts,
                             exec.device_id(), op_name);
    int pkt_mode = -1;
    if (tgt.runtime_kind == common::kPktTagFp8RowA8) pkt_mode = 0;
    else if (tgt.runtime_kind == common::kPktTagMxfp8A8) pkt_mode = 1;
    else if (tgt.runtime_kind == common::kPktTagFp8BlockA8) pkt_mode = 2;
    else if (tgt.runtime_kind == cuda_detail::kPktTagNvfp4RowMajor) pkt_mode = 3;
    else if (tgt.runtime_kind == cuda_detail::kPktTagNvfp4Tiled128) pkt_mode = 4;
    else if (tgt.runtime_kind == cuda_detail::kPktTagNvfp4Tiled256) pkt_mode = 5;
    else throw std::invalid_argument(std::string(op_name) + ": unsupported packet encoding tag");

    const bool write_bf16 = tgt.bf16_out != nullptr;
    const bool fp32_w     = weight.dtype == DType::FP32;
    const bool has_res    = opts.residual != nullptr;
    const bool save_inv   = opts.inv_rms_out != nullptr;

    if (is_head_norm) {
        if (opts.residual != nullptr || opts.inv_rms_out != nullptr) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": per-head 3D mode does not support residual or inv_rms_out");
        }
        if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": per-head 3D mode requires head_dim in {64, 128, 256}");
        }
        const bool fp32_w = weight.dtype == DType::FP32;
        auto launch_h = [&]<int PM, int HV>() {
            head_rmsnorm_to_packet_kernel<PM, GateMode, HV>
                <<<static_cast<unsigned>(tokens), 256, 0, cuda_stream_of(exec)>>>(
                    static_cast<const uint4*>(x.data), weight.data,
                    GateMode != 0 ? static_cast<const uint4*>(gate->data) : nullptr, tgt.codes,
                    tgt.scales, reinterpret_cast<uint4*>(tgt.bf16_out), k, tokens, opts.epsilon,
                    tgt.nvfp4_input_scale, opts.unit_offset, fp32_w);
        };
        auto dh = [&]<int PM>() {
            if (head_dim == 64) launch_h.template operator()<PM, 8>();
            else if (head_dim == 128) launch_h.template operator()<PM, 16>();
            else launch_h.template operator()<PM, 32>();
        };
        switch (pkt_mode) {
        case 0: dh.template operator()<0>(); break;
        case 1: dh.template operator()<1>(); break;
        case 2: dh.template operator()<2>(); break;
        case 3: dh.template operator()<3>(); break;
        case 4: dh.template operator()<4>(); break;
        case 5: dh.template operator()<5>(); break;
        default: break;
        }
        if (cuda_detail::is_nvfp4_packet_kind(tgt.runtime_kind)) {
            cuda_detail::zero_nvfp4_pad_scales(tgt.runtime_kind,
                                               static_cast<std::uint8_t*>(tgt.scales), tokens,
                                               tgt.padded_tokens, k, cuda_stream_of(exec));
        }
        CUDA_CHECK(cudaGetLastError());
        out_packet = bound;
        return;
    }

    auto launch = [&]<int PM, bool WB, bool UO, bool FW, bool HR, bool SI>() {
        rmsnorm_to_packet_kernel<PM, WB, UO, FW, HR, GateMode, SI>
            <<<static_cast<unsigned>(tokens), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(x.data), weight.data,
                HR ? static_cast<const uint4*>(opts.residual->data) : nullptr,
                HR ? static_cast<uint4*>(opts.residual_out->data) : nullptr,
                GateMode != 0 ? static_cast<const uint4*>(gate->data) : nullptr,
                tgt.codes, tgt.scales, WB ? reinterpret_cast<uint4*>(tgt.bf16_out) : nullptr,
                SI ? static_cast<float*>(opts.inv_rms_out->data) : nullptr, k, tokens, opts.epsilon,
                tgt.nvfp4_input_scale);
    };
    auto dispatch_flags = [&]<int PM>() {
        auto d2 = [&]<bool WB, bool UO, bool FW>() {
            if (has_res && save_inv) launch.template operator()<PM, WB, UO, FW, true, true>();
            else if (has_res) launch.template operator()<PM, WB, UO, FW, true, false>();
            else if (save_inv) launch.template operator()<PM, WB, UO, FW, false, true>();
            else launch.template operator()<PM, WB, UO, FW, false, false>();
        };
        if (write_bf16) {
            if (opts.unit_offset) {
                if (fp32_w) d2.template operator()<true, true, true>();
                else d2.template operator()<true, true, false>();
            } else {
                if (fp32_w) d2.template operator()<true, false, true>();
                else d2.template operator()<true, false, false>();
            }
        } else {
            if (opts.unit_offset) {
                if (fp32_w) d2.template operator()<false, true, true>();
                else d2.template operator()<false, true, false>();
            } else {
                if (fp32_w) d2.template operator()<false, false, true>();
                else d2.template operator()<false, false, false>();
            }
        }
    };
    switch (pkt_mode) {
    case 0: dispatch_flags.template operator()<0>(); break;
    case 1: dispatch_flags.template operator()<1>(); break;
    case 2: dispatch_flags.template operator()<2>(); break;
    case 3: dispatch_flags.template operator()<3>(); break;
    case 4: dispatch_flags.template operator()<4>(); break;
    case 5: dispatch_flags.template operator()<5>(); break;
    default: break;
    }
    if (cuda_detail::is_nvfp4_packet_kind(tgt.runtime_kind)) {
        cuda_detail::zero_nvfp4_pad_scales(tgt.runtime_kind, static_cast<std::uint8_t*>(tgt.scales),
                                           tokens, tgt.padded_tokens, k, cuda_stream_of(exec));
    }
    CUDA_CHECK(cudaGetLastError());
    out_packet = bound;
}

// -----------------------------------------------------------------------------
// 3. LayerNorm (+ optional scaled_residual_add fusion) & L2Norm
// -----------------------------------------------------------------------------
template <bool Fp32W, bool HasBias, bool Fp32B, bool HasRes, bool HasGam, bool Fp32Gam,
          bool InPlace>
__global__ void layer_norm_kernel(const __nv_bfloat16* __restrict__ x,
                                  const void* __restrict__ weight, const void* __restrict__ bias,
                                  const __nv_bfloat16* __restrict__ residual,
                                  const void* __restrict__ res_gamma,
                                  __nv_bfloat16* __restrict__ residual_out,
                                  __nv_bfloat16* __restrict__ out, int d, std::int64_t rows,
                                  float eps) {
    const auto* skip = InPlace ? residual_out : residual;
    __shared__ float sum_buf[8], var_buf[8];
    for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::int64_t base = row * d;
        float sum               = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            __nv_bfloat16 xv = x[base + i];
            if constexpr (HasRes) {
                float upd = __bfloat162float(xv);
                if constexpr (HasGam) {
                    const float g = load_weight_scalar<Fp32Gam>(res_gamma, i);
                    upd           = __bfloat162float(__float2bfloat16_rn(upd * g));
                }
                xv                     = __float2bfloat16_rn(__bfloat162float(skip[base + i]) + upd);
                residual_out[base + i] = xv;
            }
            sum += __bfloat162float(xv);
        }
        const float mean = broadcast_sum_256(sum, sum_buf) / static_cast<float>(d);

        float var_sum = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float xv   = __bfloat162float(HasRes ? residual_out[base + i] : x[base + i]);
            const float diff = xv - mean;
            var_sum          = fmaf(diff, diff, var_sum);
        }
        const float inv = rsqrtf(broadcast_sum_256(var_sum, var_buf) / static_cast<float>(d) + eps);

        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float xv = __bfloat162float(HasRes ? residual_out[base + i] : x[base + i]);
            const float wf = load_weight_scalar<Fp32W>(weight, i);
            float y        = (xv - mean) * inv * wf;
            if constexpr (HasBias) { y += load_weight_scalar<Fp32B>(bias, i); }
            out[base + i] = __float2bfloat16_rn(y);
        }
        if (row + gridDim.x < rows) { __syncthreads(); }
    }
}

__launch_bounds__(128) __global__
    void l2norm_warp_bf16x2_kernel(const __nv_bfloat162* __restrict__ x,
                                   __nv_bfloat162* __restrict__ out, int d, std::int64_t rows,
                                   float eps) {
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * 4 + warp;
    if (row >= rows) { return; }
    const int pairs             = d >> 1;
    const std::int64_t row_base = row * pairs;
    float2 vals[4];
    float sum = 0.0F;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pair = lane + k * 32;
        if (pair < pairs) {
            vals[k] = __bfloat1622float2(x[row_base + pair]);
            sum     = fmaf(vals[k].x, vals[k].x, fmaf(vals[k].y, vals[k].y, sum));
        }
    }
    sum       = common::warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum + eps) : 0.0F;
    inv       = __shfl_sync(common::kFullWarpMask, inv, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pair = lane + k * 32;
        if (pair < pairs) {
            out[row_base + pair] = __floats2bfloat162_rn(vals[k].x * inv, vals[k].y * inv);
        }
    }
}

__global__ void l2norm_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                      __nv_bfloat16* __restrict__ out, int d, std::int64_t rows,
                                      float eps) {
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::int64_t base = row * d;
        float sum               = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float v = __bfloat162float(x[base + i]);
            sum           = fmaf(v, v, sum);
        }
        const float total = common::block_reduce_sum<256>(sum, warp_sums);
        if (threadIdx.x == 0) { inv_s = rsqrtf(total + eps); }
        __syncthreads();
        const float inv = inv_s;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            out[base + i] = __float2bfloat16_rn(__bfloat162float(x[base + i]) * inv);
        }
        if (row + gridDim.x < rows) { __syncthreads(); }
    }
}

// -----------------------------------------------------------------------------
// 4. Structural Multi-Tensor Fusions (100% dimension-generalized)
// -----------------------------------------------------------------------------
template <bool UnitOffset, bool Fp32W>
__global__ void rmsnorm_pack_tail_kernel(const __nv_bfloat16* __restrict__ input,
                                         const void* __restrict__ weight,
                                         __nv_bfloat16* __restrict__ output, int d, int w, int g,
                                         int b_count, float eps) {
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const std::int64_t total_out_cols = static_cast<std::int64_t>(g) * b_count;
    for (std::int64_t col = blockIdx.x; col < total_out_cols; col += gridDim.x) {
        const int b            = static_cast<int>(col / g);
        const int tail_i       = static_cast<int>(col - static_cast<std::int64_t>(b) * g) + 1;
        const std::int64_t in_col = static_cast<std::int64_t>(b) * w + tail_i;
        const auto* src        = input + in_col * d;
        auto* dst              = output + col * d;
        float sum              = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float v = __bfloat162float(src[i]);
            sum           = fmaf(v, v, sum);
        }
        const float total = common::block_reduce_sum<256>(sum, warp_sums);
        if (threadIdx.x == 0) { inv_s = rsqrtf(total / static_cast<float>(d) + eps); }
        __syncthreads();
        const float inv = inv_s;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float wf = load_weight_scalar<Fp32W>(weight, i);
            dst[i]         = __float2bfloat16_rn(
                apply_norm_epilogue<UnitOffset, 0>(__bfloat162float(src[i]), inv, wf, 0.0F));
        }
        if (col + gridDim.x < total_out_cols) { __syncthreads(); }
    }
}

template <int Block, bool UnitOffset, bool Lookup>
__global__ __launch_bounds__(Block) void paired_rmsnorm_vec8_kernel(
    const uint4* emb, const uint4* hid, const uint4* emb_w, const uint4* hid_w,
    const std::int32_t* enabled, uint4* __restrict__ out, float eps, const int* ids, int vocab) {
    constexpr int vectors = 4096 / 8;
    constexpr int count   = vectors / Block;
    constexpr int warps   = Block / 32;
    const int tid         = threadIdx.x;
    const int col         = blockIdx.x / 2;
    const bool is_emb     = (blockIdx.x & 1) == 0;
    const int src_row     = Lookup && is_emb ? ids[col] : col;
    const auto* weight    = is_emb ? emb_w : hid_w;
    auto* dst             = out + std::int64_t(blockIdx.x) * vectors;

    if (is_emb && (!enabled[col] ||
                   (Lookup && static_cast<unsigned>(src_row) >= static_cast<unsigned>(vocab)))) {
#pragma unroll
        for (int i = 0; i < count; ++i) { dst[tid + i * Block] = {}; }
        return;
    }
    const auto* src = (is_emb ? emb : hid) + std::int64_t(src_row) * vectors;
    uint4 x[count], w[count];
#pragma unroll
    for (int i = 0; i < count; ++i) {
        x[i] = src[tid + i * Block];
        w[i] = weight[tid + i * Block];
    }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < count; ++i) {
        const unsigned bits[]{x[i].x, x[i].y, x[i].z, x[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto v = common::bf16x2_bits_to_float2(bits[j]);
            sum          = fmaf(v.x, v.x, fmaf(v.y, v.y, sum));
        }
    }
    __shared__ float partial[warps];
    sum = common::warp_reduce_sum(sum);
    if ((tid & 31) == 0) { partial[tid >> 5] = sum; }
    __syncthreads();
    const float total = common::warp_sum<warps>(partial[tid & (warps - 1)]);
    const float inv   = rsqrtf(total / 4096.0F + eps);
    auto scale        = [&](unsigned xb, unsigned wb) {
        const auto v = common::bf16x2_bits_to_float2(xb);
        const auto g = common::bf16x2_bits_to_float2(wb);
        return common::pack_bf16x2(v.x * (UnitOffset ? 1.0F + g.x : g.x) * inv,
                                          v.y * (UnitOffset ? 1.0F + g.y : g.y) * inv);
    };
#pragma unroll
    for (int i = 0; i < count; ++i) {
        dst[tid + i * Block] = make_uint4(scale(x[i].x, w[i].x), scale(x[i].y, w[i].y),
                                          scale(x[i].z, w[i].z), scale(x[i].w, w[i].w));
    }
}

template <bool Fp32EW, bool Fp32HW, bool UnitOffset, bool Lookup>
__global__ void paired_rmsnorm_concat_kernel(const __nv_bfloat16* __restrict__ emb,
                                             const __nv_bfloat16* __restrict__ hid,
                                             const void* __restrict__ emb_w,
                                             const void* __restrict__ hid_w,
                                             const std::int32_t* __restrict__ enabled,
                                             __nv_bfloat16* __restrict__ out, int d, int m,
                                             float eps, const int* ids, int vocab) {
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const std::int64_t total_halves = static_cast<std::int64_t>(m) * 2;
    for (std::int64_t idx = blockIdx.x; idx < total_halves; idx += gridDim.x) {
        const bool is_emb = (idx & 1) == 0;
        const int col     = static_cast<int>(idx >> 1);
        auto* dst         = out + static_cast<std::int64_t>(col) * (2 * d) + (is_emb ? 0 : d);
        const int src_row = Lookup && is_emb ? ids[col] : col;
        if (is_emb && (!enabled[col] ||
                       (Lookup && static_cast<unsigned>(src_row) >= static_cast<unsigned>(vocab)))) {
            for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
                dst[i] = __float2bfloat16_rn(0.0F);
            }
            if (idx + gridDim.x < total_halves) { __syncthreads(); }
            continue;
        }
        const auto* src = (is_emb ? emb : hid) + static_cast<std::int64_t>(src_row) * d;
        float sum       = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float v = __bfloat162float(src[i]);
            sum           = fmaf(v, v, sum);
        }
        const float total = common::block_reduce_sum<256>(sum, warp_sums);
        if (threadIdx.x == 0) { inv_s = rsqrtf(total / static_cast<float>(d) + eps); }
        __syncthreads();
        const float inv = inv_s;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            const float raw_w = is_emb ? load_weight_scalar<Fp32EW>(emb_w, i)
                                       : load_weight_scalar<Fp32HW>(hid_w, i);
            const float wf    = UnitOffset ? (1.0F + raw_w) : raw_w;
            dst[i]         = __float2bfloat16_rn(__bfloat162float(src[i]) * inv * wf);
        }
        if (idx + gridDim.x < total_halves) { __syncthreads(); }
    }
}

template <bool Fp32W>
__global__ void rmsnorm_gathered_features_kernel(const __nv_bfloat16* __restrict__ gathered,
                                                 const void* __restrict__ gamma,
                                                 __nv_bfloat16* __restrict__ out, int d_local,
                                                 int m, int ranks, float eps) {
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const int d_full             = d_local * ranks;
    const std::int64_t rank_str  = static_cast<std::int64_t>(d_local) * m;
    for (int col = static_cast<int>(blockIdx.x); col < m; col += static_cast<int>(gridDim.x)) {
        float sum = 0.0F;
        for (int h = static_cast<int>(threadIdx.x); h < d_full; h += 256) {
            const int r = h / d_local;
            const int d = h - r * d_local;
            const float v =
                __bfloat162float(gathered[r * rank_str + static_cast<std::int64_t>(col) * d_local + d]);
            sum = fmaf(v, v, sum);
        }
        const float total = common::block_reduce_sum<256>(sum, warp_sums);
        if (threadIdx.x == 0) { inv_s = rsqrtf(total / static_cast<float>(d_full) + eps); }
        __syncthreads();
        const float inv = inv_s;
        auto* dst       = out + static_cast<std::int64_t>(col) * d_full;
        for (int h = static_cast<int>(threadIdx.x); h < d_full; h += 256) {
            const int r   = h / d_local;
            const int d   = h - r * d_local;
            const float v = __bfloat162float(
                gathered[r * rank_str + static_cast<std::int64_t>(col) * d_local + d]);
            const float wf = load_weight_scalar<Fp32W>(gamma, h);
            dst[h]         = __float2bfloat16_rn(v * inv * wf);
        }
        if (col + static_cast<int>(gridDim.x) < m) { __syncthreads(); }
    }
}

template <bool Fp32Alpha, bool Fp32W>
__global__ void weighted_sum_rmsnorm_kernel(const __nv_bfloat16* __restrict__ inputs,
                                            const void* __restrict__ alphas,
                                            const void* __restrict__ weight,
                                            __nv_bfloat16* __restrict__ out, int d, int k_taps,
                                            int m, float eps) {
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const std::int64_t col_stride = static_cast<std::int64_t>(d) * k_taps;
    for (int col = static_cast<int>(blockIdx.x); col < m; col += static_cast<int>(gridDim.x)) {
        const auto* col_in = inputs + static_cast<std::int64_t>(col) * col_stride;
        float sum_sq       = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            float mixed = 0.0F;
            for (int t = 0; t < k_taps; ++t) {
                const float a = load_weight_scalar<Fp32Alpha>(alphas, t);
                mixed += a * __bfloat162float(col_in[static_cast<std::int64_t>(t) * d + i]);
            }
            sum_sq = fmaf(mixed, mixed, sum_sq);
        }
        const float total = common::block_reduce_sum<256>(sum_sq, warp_sums);
        if (threadIdx.x == 0) { inv_s = rsqrtf(total / static_cast<float>(d) + eps); }
        __syncthreads();
        const float inv = inv_s;
        auto* dst       = out + static_cast<std::int64_t>(col) * d;
        for (int i = static_cast<int>(threadIdx.x); i < d; i += 256) {
            float mixed = 0.0F;
            for (int t = 0; t < k_taps; ++t) {
                const float a = load_weight_scalar<Fp32Alpha>(alphas, t);
                mixed += a * __bfloat162float(col_in[static_cast<std::int64_t>(t) * d + i]);
            }
            const float wf = load_weight_scalar<Fp32W>(weight, i);
            dst[i]         = __float2bfloat16_rn(mixed * inv * wf);
        }
        if (col + static_cast<int>(gridDim.x) < m) { __syncthreads(); }
    }
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, const ExecutionView& exec,
             RmsNormOptions opts) {
    if (!exec.valid()) { throw std::invalid_argument("rmsnorm: invalid ExecutionView"); }
    common::validate_rmsnorm(x, weight, &out, nullptr, opts, exec.device_id(), "rmsnorm");
    const bool fp32_w   = weight.dtype == DType::FP32;
    const bool has_res  = opts.residual != nullptr;
    const bool save_inv = opts.inv_rms_out != nullptr;

    auto dispatch = [&]<bool UO, bool FW>() {
        if (has_res && save_inv) {
            dispatch_rmsnorm_impl<UO, FW, true, 0, true>(x, weight, opts.residual, opts.residual_out,
                                                         nullptr, out, opts.inv_rms_out, opts.epsilon,
                                                         cuda_stream_of(exec));
        } else if (has_res) {
            dispatch_rmsnorm_impl<UO, FW, true, 0, false>(x, weight, opts.residual, opts.residual_out,
                                                          nullptr, out, nullptr, opts.epsilon,
                                                          cuda_stream_of(exec));
        } else if (save_inv) {
            dispatch_rmsnorm_impl<UO, FW, false, 0, true>(x, weight, nullptr, nullptr, nullptr, out,
                                                          opts.inv_rms_out, opts.epsilon,
                                                          cuda_stream_of(exec));
        } else {
            dispatch_rmsnorm_impl<UO, FW, false, 0, false>(x, weight, nullptr, nullptr, nullptr, out,
                                                           nullptr, opts.epsilon, cuda_stream_of(exec));
        }
    };
    if (opts.unit_offset) {
        if (fp32_w) dispatch.template operator()<true, true>();
        else dispatch.template operator()<true, false>();
    } else {
        if (fp32_w) dispatch.template operator()<false, true>();
        else dispatch.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_to_packet(const Tensor& x, const Tensor& weight, const ActivationPacketPlan& plan,
                       ActivationPacket& out_packet, const ExecutionView& exec,
                       RmsNormOptions opts) {
    rmsnorm_to_packet_impl<0>(x, weight, nullptr, plan, out_packet, exec, opts,
                              "rmsnorm_to_packet");
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& gate, Tensor& out,
                   NormGateKind gate_kind, const ExecutionView& exec, RmsNormOptions opts) {
    if (!exec.valid()) { throw std::invalid_argument("gated_rmsnorm: invalid ExecutionView"); }
    common::validate_rmsnorm(x, weight, &out, &gate, opts, exec.device_id(), "gated_rmsnorm");
    const bool fp32_w   = weight.dtype == DType::FP32;
    const bool has_res  = opts.residual != nullptr;
    const bool save_inv = opts.inv_rms_out != nullptr;

    auto dispatch = [&]<bool UO, bool FW, int GM>() {
        if (has_res && save_inv) {
            dispatch_rmsnorm_impl<UO, FW, true, GM, true>(x, weight, opts.residual, opts.residual_out,
                                                          &gate, out, opts.inv_rms_out, opts.epsilon,
                                                          cuda_stream_of(exec));
        } else if (has_res) {
            dispatch_rmsnorm_impl<UO, FW, true, GM, false>(x, weight, opts.residual, opts.residual_out,
                                                           &gate, out, nullptr, opts.epsilon,
                                                           cuda_stream_of(exec));
        } else if (save_inv) {
            dispatch_rmsnorm_impl<UO, FW, false, GM, true>(x, weight, nullptr, nullptr, &gate, out,
                                                           opts.inv_rms_out, opts.epsilon,
                                                           cuda_stream_of(exec));
        } else {
            dispatch_rmsnorm_impl<UO, FW, false, GM, false>(x, weight, nullptr, nullptr, &gate, out,
                                                            nullptr, opts.epsilon, cuda_stream_of(exec));
        }
    };
    auto dispatch_gm = [&]<int GM>() {
        if (opts.unit_offset) {
            if (fp32_w) dispatch.template operator()<true, true, GM>();
            else dispatch.template operator()<true, false, GM>();
        } else {
            if (fp32_w) dispatch.template operator()<false, true, GM>();
            else dispatch.template operator()<false, false, GM>();
        }
    };
    if (gate_kind == NormGateKind::SiLU) dispatch_gm.template operator()<1>();
    else dispatch_gm.template operator()<2>();
    CUDA_CHECK(cudaGetLastError());
}

void gated_rmsnorm_to_packet(const Tensor& x, const Tensor& weight, const Tensor& gate,
                             NormGateKind gate_kind, const ActivationPacketPlan& plan,
                             ActivationPacket& out_packet, const ExecutionView& exec,
                             RmsNormOptions opts) {
    if (gate_kind == NormGateKind::SiLU) {
        rmsnorm_to_packet_impl<1>(x, weight, &gate, plan, out_packet, exec, opts,
                                  "gated_rmsnorm_to_packet");
    } else {
        rmsnorm_to_packet_impl<2>(x, weight, &gate, plan, out_packet, exec, opts,
                                  "gated_rmsnorm_to_packet");
    }
}

void layer_norm(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& out,
                const ExecutionView& exec, LayerNormOptions opts) {
    if (!exec.valid()) { throw std::invalid_argument("layer_norm: invalid ExecutionView"); }
    common::validate_layer_norm(x, weight, bias, out, opts, exec.device_id());
    const int d             = x.ne[0];
    const std::int64_t rows = common::tensor_outer_rows(x);
    if (d == 0 || rows == 0) { return; }

    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(rows, 65535));
    const bool fp32_w   = weight.dtype == DType::FP32;
    const bool has_b    = bias != nullptr;
    const bool fp32_b   = has_b && bias->dtype == DType::FP32;
    const bool has_r    = opts.residual != nullptr;
    const bool has_g    = has_r && opts.residual_gamma != nullptr;
    const bool fp32_g   = has_g && opts.residual_gamma->dtype == DType::FP32;

    auto launch = [&]<bool FW, bool HB, bool FB, bool HR, bool HG, bool FG>() {
        auto submit = [&]<bool InPlace>() {
            layer_norm_kernel<FW, HB, FB, HR, HG, FG, InPlace><<<grid, 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(x.data), weight.data, HB ? bias->data : nullptr,
                HR && !InPlace ? static_cast<const __nv_bfloat16*>(opts.residual->data) : nullptr,
                HG ? opts.residual_gamma->data : nullptr,
                HR ? static_cast<__nv_bfloat16*>(opts.residual_out->data) : nullptr,
                static_cast<__nv_bfloat16*>(out.data), d, rows, opts.epsilon);
        };
        if constexpr (HR) {
            if (opts.residual->data == opts.residual_out->data) {
                return submit.template operator()<true>();
            }
        }
        submit.template operator()<false>();
    };
    auto d_res = [&]<bool FW, bool HB, bool FB>() {
        if (!has_r) launch.template operator()<FW, HB, FB, false, false, false>();
        else if (!has_g) launch.template operator()<FW, HB, FB, true, false, false>();
        else if (fp32_g) launch.template operator()<FW, HB, FB, true, true, true>();
        else launch.template operator()<FW, HB, FB, true, true, false>();
    };
    auto d_bias = [&]<bool FW>() {
        if (!has_b) d_res.template operator()<FW, false, false>();
        else if (fp32_b) d_res.template operator()<FW, true, true>();
        else d_res.template operator()<FW, true, false>();
    };
    if (fp32_w) d_bias.template operator()<true>();
    else d_bias.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

void l2norm(const Tensor& x, float epsilon, Tensor& out, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("l2norm: invalid ExecutionView"); }
    common::validate_l2norm(x, epsilon, out, exec.device_id());
    const int d             = x.ne[0];
    const std::int64_t rows = common::tensor_outer_rows(x);
    if (d == 0 || rows == 0) { return; }
    if (d <= 256 && (d % 2) == 0 && common::is_aligned_ptr(x.data, 4) &&
        common::is_aligned_ptr(out.data, 4)) {
        const unsigned blocks = static_cast<unsigned>((rows + 3) / 4);
        l2norm_warp_bf16x2_kernel<<<blocks, 128, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat162*>(x.data), static_cast<__nv_bfloat162*>(out.data), d,
            rows, epsilon);
    } else {
        const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(rows, 65535));
        l2norm_generic_kernel<<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), d,
            rows, epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_pack_tail(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output,
                       const ExecutionView& exec, bool unit_offset) {
    if (!exec.valid()) { throw std::invalid_argument("rmsnorm_pack_tail: invalid ExecutionView"); }
    common::check_positive_finite(epsilon, "epsilon", "rmsnorm_pack_tail");
    common::check_contiguous_dtype(input, DType::BF16, "input", exec.device_id(),
                                   "rmsnorm_pack_tail", false);
    if (weight.dtype != DType::BF16 && weight.dtype != DType::FP32) {
        throw std::invalid_argument("rmsnorm_pack_tail: weight must be BF16 or FP32");
    }
    common::check_device_tensor(weight, "weight", exec.device_id(), "rmsnorm_pack_tail", false);
    common::check_contiguous_dtype(output, DType::BF16, "output", exec.device_id(),
                                   "rmsnorm_pack_tail", false);
    if (input.ne[3] != 1 || output.ne[2] != 1 || output.ne[3] != 1 || weight.ne[1] != 1 ||
        weight.ne[0] != input.ne[0] || output.ne[0] != input.ne[0] || input.ne[1] < 2 ||
        input.ne[2] <= 0 || (output.ne[1] % input.ne[2]) != 0) {
        throw std::invalid_argument("rmsnorm_pack_tail: invalid geometry");
    }
    const int d = input.ne[0];
    const int w = input.ne[1];
    const int b = input.ne[2];
    const int g = output.ne[1] / b;
    if (g < 1 || g >= w) {
        throw std::invalid_argument("rmsnorm_pack_tail: g must satisfy 1 <= g < W");
    }
    common::check_disjoint(input, output, "input and output", "rmsnorm_pack_tail");
    common::check_disjoint(weight, output, "weight and output", "rmsnorm_pack_tail");
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(static_cast<std::int64_t>(g) * b, 65535));
    const bool fp32_w   = weight.dtype == DType::FP32;
    if (unit_offset && fp32_w) {
        rmsnorm_pack_tail_kernel<true, true><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(input.data), weight.data,
            static_cast<__nv_bfloat16*>(output.data), d, w, g, b, epsilon);
    } else if (unit_offset) {
        rmsnorm_pack_tail_kernel<true, false><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(input.data), weight.data,
            static_cast<__nv_bfloat16*>(output.data), d, w, g, b, epsilon);
    } else if (fp32_w) {
        rmsnorm_pack_tail_kernel<false, true><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(input.data), weight.data,
            static_cast<__nv_bfloat16*>(output.data), d, w, g, b, epsilon);
    } else {
        rmsnorm_pack_tail_kernel<false, false><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(input.data), weight.data,
            static_cast<__nv_bfloat16*>(output.data), d, w, g, b, epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Lookup>
static void paired_rmsnorm_impl(const Tensor& ids, const Tensor& embedding, const Tensor& hidden,
                                const Tensor& embedding_weight, const Tensor& hidden_weight,
                                const Tensor& embedding_enabled, float epsilon, Tensor& out,
                                const ExecutionView& exec, bool unit_offset) {
    if (!exec.valid()) {
        throw std::invalid_argument("paired_rmsnorm_concat: invalid ExecutionView");
    }
    common::check_positive_finite(epsilon, "epsilon", "paired_rmsnorm_concat");
    if constexpr (Lookup) {
        common::check_contiguous_dtype(ids, DType::I32, "ids", exec.device_id(),
                                       "embedding_paired_rmsnorm_concat");
        if (ids.ne[0] != hidden.ne[1] || ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1) {
            throw std::invalid_argument("embedding_paired_rmsnorm_concat: ids must be [M]");
        }
        common::check_disjoint(ids, out, "ids and out", "embedding_paired_rmsnorm_concat");
    }
    const auto* indices = static_cast<const int*>(ids.data);
    const int vocab = embedding.ne[1];
    common::check_contiguous_dtype(embedding, DType::BF16, "embedding", exec.device_id(),
                                   "paired_rmsnorm_concat");
    common::check_contiguous_dtype(hidden, DType::BF16, "hidden", exec.device_id(),
                                   "paired_rmsnorm_concat");
    common::check_contiguous_dtype(embedding_enabled, DType::I32, "embedding_enabled",
                                   exec.device_id(), "paired_rmsnorm_concat");
    common::check_contiguous_dtype(out, DType::BF16, "out", exec.device_id(),
                                   "paired_rmsnorm_concat");
    if ((embedding_weight.dtype != DType::BF16 && embedding_weight.dtype != DType::FP32) ||
        (hidden_weight.dtype != DType::BF16 && hidden_weight.dtype != DType::FP32)) {
        throw std::invalid_argument("paired_rmsnorm_concat: weights must be BF16 or FP32");
    }
    common::check_device_tensor(embedding_weight, "embedding_weight", exec.device_id(),
                                "paired_rmsnorm_concat", false);
    common::check_device_tensor(hidden_weight, "hidden_weight", exec.device_id(),
                                "paired_rmsnorm_concat", false);
    const int d = embedding.ne[0];
    const int m = hidden.ne[1];
    if (d <= 0 || embedding.ne[0] != hidden.ne[0] ||
        (!Lookup && embedding.ne[1] != hidden.ne[1]) || hidden.ne[2] != 1 || hidden.ne[3] != 1 ||
        embedding.ne[2] != 1 ||
        embedding.ne[3] != 1 || out.ne[0] != 2 * d || out.ne[1] != m || out.ne[2] != 1 ||
        out.ne[3] != 1 || embedding_weight.ne[0] != d || hidden_weight.ne[0] != d ||
        embedding_enabled.ne[0] != m || embedding_enabled.ne[1] != 1) {
        throw std::invalid_argument("paired_rmsnorm_concat: shape mismatch");
    }
    common::check_disjoint(out, embedding, "out and embedding", "paired_rmsnorm_concat");
    common::check_disjoint(out, hidden, "out and hidden", "paired_rmsnorm_concat");
    common::check_disjoint(out, embedding_weight, "out and embedding_weight", "paired_rmsnorm_concat");
    common::check_disjoint(out, hidden_weight, "out and hidden_weight", "paired_rmsnorm_concat");
    common::check_disjoint(out, embedding_enabled, "out and embedding_enabled", "paired_rmsnorm_concat");
    if (m == 0) { return; }

    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(static_cast<std::int64_t>(m) * 2, 65535));
    const bool ew_f32   = embedding_weight.dtype == DType::FP32;
    const bool hw_f32   = hidden_weight.dtype == DType::FP32;
    if (d == 4096 && !ew_f32 && !hw_f32 && m <= INT_MAX / 2 &&
        common::is_aligned_ptr(embedding.data, 16) && common::is_aligned_ptr(hidden.data, 16) &&
        common::is_aligned_ptr(embedding_weight.data, 16) &&
        common::is_aligned_ptr(hidden_weight.data, 16) && common::is_aligned_ptr(out.data, 16)) {
        auto launch = [&]<int Block, bool UnitOffset>() {
            paired_rmsnorm_vec8_kernel<Block, UnitOffset, Lookup>
                <<<2 * m, Block, 0, cuda_stream_of(exec)>>>(
                    static_cast<const uint4*>(embedding.data),
                    static_cast<const uint4*>(hidden.data),
                    static_cast<const uint4*>(embedding_weight.data),
                    static_cast<const uint4*>(hidden_weight.data),
                    static_cast<const std::int32_t*>(embedding_enabled.data),
                    static_cast<uint4*>(out.data), epsilon, indices, vocab);
        };
        auto dispatch = [&]<bool UnitOffset>() {
            if ((m >= 16 && m <= 32) || m >= 1024) {
                launch.template operator()<512, UnitOffset>();
            } else {
                launch.template operator()<256, UnitOffset>();
            }
        };
        if (unit_offset) {
            dispatch.template operator()<true>();
        } else {
            dispatch.template operator()<false>();
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto run = [&]<bool Fp32EW, bool Fp32HW>() {
        if (unit_offset) {
            paired_rmsnorm_concat_kernel<Fp32EW, Fp32HW, true, Lookup><<<grid, 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(embedding.data),
                static_cast<const __nv_bfloat16*>(hidden.data), embedding_weight.data,
                hidden_weight.data, static_cast<const std::int32_t*>(embedding_enabled.data),
                static_cast<__nv_bfloat16*>(out.data), d, m, epsilon, indices, vocab);
        } else {
            paired_rmsnorm_concat_kernel<Fp32EW, Fp32HW, false, Lookup><<<grid, 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(embedding.data),
                static_cast<const __nv_bfloat16*>(hidden.data), embedding_weight.data,
                hidden_weight.data, static_cast<const std::int32_t*>(embedding_enabled.data),
                static_cast<__nv_bfloat16*>(out.data), d, m, epsilon, indices, vocab);
        }
    };
    if (ew_f32 && hw_f32) { run.template operator()<true, true>(); }
    else if (ew_f32) { run.template operator()<true, false>(); }
    else if (hw_f32) { run.template operator()<false, true>(); }
    else { run.template operator()<false, false>(); }
    CUDA_CHECK(cudaGetLastError());
}

void paired_rmsnorm_concat(const Tensor& embedding, const Tensor& hidden,
                           const Tensor& embedding_weight, const Tensor& hidden_weight,
                           const Tensor& embedding_enabled, float epsilon, Tensor& out,
                           const ExecutionView& exec, bool unit_offset) {
    paired_rmsnorm_impl<false>({}, embedding, hidden, embedding_weight, hidden_weight,
                               embedding_enabled, epsilon, out, exec, unit_offset);
}

void embedding_paired_rmsnorm_concat(const Tensor& ids, const Weight& token_embedding,
                                     const Tensor& hidden, const Tensor& embedding_weight,
                                     const Tensor& hidden_weight, const Tensor& positions,
                                     float epsilon, Tensor& out, const ExecutionView& exec,
                                     bool unit_offset) {
    if (token_embedding.qtype != QType::BF16 || token_embedding.layout != QuantLayout::Contiguous ||
        token_embedding.n <= 0) {
        throw std::invalid_argument("embedding_paired_rmsnorm_concat: expected a dense BF16 table");
    }
    const Tensor table(const_cast<void*>(token_embedding.qdata), token_embedding.memory_kind,
                       token_embedding.device_id, DType::BF16, {token_embedding.k, token_embedding.n});
    paired_rmsnorm_impl<true>(ids, table, hidden, embedding_weight, hidden_weight, positions, epsilon,
                              out, exec, unit_offset);
}

void rmsnorm_gathered_features(const Tensor& gathered, const Tensor& gamma, float epsilon,
                               Tensor& out, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("rmsnorm_gathered_features: invalid ExecutionView");
    }
    common::check_positive_finite(epsilon, "epsilon", "rmsnorm_gathered_features");
    common::check_contiguous_dtype(gathered, DType::BF16, "gathered", exec.device_id(),
                                   "rmsnorm_gathered_features", false);
    if (gamma.dtype != DType::BF16 && gamma.dtype != DType::FP32) {
        throw std::invalid_argument("rmsnorm_gathered_features: gamma must be BF16 or FP32");
    }
    common::check_device_tensor(gamma, "gamma", exec.device_id(), "rmsnorm_gathered_features", false);
    common::check_contiguous_dtype(out, DType::BF16, "out", exec.device_id(),
                                   "rmsnorm_gathered_features", false);
    const int d_local = gathered.ne[0];
    const int m       = gathered.ne[1];
    const int ranks   = gathered.ne[2];
    const int d_full  = d_local * ranks;
    if (gathered.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 || gamma.ne[1] != 1 ||
        out.ne[0] != d_full || out.ne[1] != m || gamma.ne[0] != d_full) {
        throw std::invalid_argument("rmsnorm_gathered_features: shape mismatch");
    }
    common::check_disjoint(gathered, out, "gathered and out", "rmsnorm_gathered_features");
    common::check_disjoint(gamma, out, "gamma and out", "rmsnorm_gathered_features");
    const unsigned grid = static_cast<unsigned>(std::min<int>(m, 65535));
    if (gamma.dtype == DType::FP32) {
        rmsnorm_gathered_features_kernel<true><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(gathered.data), gamma.data,
            static_cast<__nv_bfloat16*>(out.data), d_local, m, ranks, epsilon);
    } else {
        rmsnorm_gathered_features_kernel<false><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(gathered.data), gamma.data,
            static_cast<__nv_bfloat16*>(out.data), d_local, m, ranks, epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

void weighted_sum_rmsnorm(const Tensor& inputs, const Tensor& alphas, const Tensor& weight,
                          float epsilon, Tensor& out, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("weighted_sum_rmsnorm: invalid ExecutionView"); }
    common::check_positive_finite(epsilon, "epsilon", "weighted_sum_rmsnorm");
    common::check_contiguous_dtype(inputs, DType::BF16, "inputs", exec.device_id(),
                                   "weighted_sum_rmsnorm");
    common::check_contiguous_dtype(out, DType::BF16, "out", exec.device_id(),
                                   "weighted_sum_rmsnorm");
    if ((alphas.dtype != DType::BF16 && alphas.dtype != DType::FP32) ||
        (weight.dtype != DType::BF16 && weight.dtype != DType::FP32)) {
        throw std::invalid_argument("weighted_sum_rmsnorm: alphas and weight must be BF16 or FP32");
    }
    common::check_device_tensor(alphas, "alphas", exec.device_id(), "weighted_sum_rmsnorm", false);
    common::check_device_tensor(weight, "weight", exec.device_id(), "weighted_sum_rmsnorm", false);
    const int d = inputs.ne[0];
    const int k = inputs.ne[1];
    const int m = inputs.ne[2];
    if (d <= 0 || k < 1 || inputs.ne[3] != 1 || out.ne[0] != d || out.ne[1] != m ||
        out.ne[2] != 1 || out.ne[3] != 1 || alphas.ne[0] != k || alphas.ne[1] != 1 ||
        weight.ne[0] != d || weight.ne[1] != 1) {
        throw std::invalid_argument("weighted_sum_rmsnorm: shape mismatch");
    }
    common::check_disjoint(out, inputs, "out and inputs", "weighted_sum_rmsnorm");
    common::check_disjoint(out, alphas, "out and alphas", "weighted_sum_rmsnorm");
    common::check_disjoint(out, weight, "out and weight", "weighted_sum_rmsnorm");
    if (m == 0) { return; }

    const unsigned grid = static_cast<unsigned>(std::min<int>(m, 65535));
    const bool a_f32    = alphas.dtype == DType::FP32;
    const bool w_f32    = weight.dtype == DType::FP32;
    if (a_f32 && w_f32) {
        weighted_sum_rmsnorm_kernel<true, true><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(inputs.data), alphas.data, weight.data,
            static_cast<__nv_bfloat16*>(out.data), d, k, m, epsilon);
    } else if (a_f32) {
        weighted_sum_rmsnorm_kernel<true, false><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(inputs.data), alphas.data, weight.data,
            static_cast<__nv_bfloat16*>(out.data), d, k, m, epsilon);
    } else if (w_f32) {
        weighted_sum_rmsnorm_kernel<false, true><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(inputs.data), alphas.data, weight.data,
            static_cast<__nv_bfloat16*>(out.data), d, k, m, epsilon);
    } else {
        weighted_sum_rmsnorm_kernel<false, false><<<grid, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(inputs.data), alphas.data, weight.data,
            static_cast<__nv_bfloat16*>(out.data), d, k, m, epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
