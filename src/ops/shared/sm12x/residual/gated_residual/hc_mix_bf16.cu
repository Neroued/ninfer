#include "shared/sm12x/residual/gated_residual/hc_common.cuh"
#include "shared/sm12x/residual/gated_residual/launch.h"

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::residual::hc {
namespace {

constexpr int kRegimeAMaxM  = 2;
constexpr int kTmaCrossover = 3;

__device__ __forceinline__ __nv_bfloat16 hc_bf16_norm_scalar(__nv_bfloat16 val, __nv_bfloat16 gain,
                                                             float inv) {
    return __float2bfloat16_rn(__bfloat162float(val) * inv * (1.0F + __bfloat162float(gain)));
}

template <bool Unit>
__device__ __forceinline__ __nv_bfloat16 hc_bf16_upd_scalar(__nv_bfloat16 res, __nv_bfloat16 blk,
                                                            float coeff) {
    const float r = __bfloat162float(res);
    const float b = __bfloat162float(blk);
    return __float2bfloat16_rn(Unit ? (r + b) : fmaf(coeff, b, r));
}

inline int choose_bf16_down_split_k(const common::ChipHardwareProfile& hw, int sm, int H, int R,
                                    int BT, int BR, int BK) noexcept {
    // On compact-SM LPDDR5X (Spark), M >= 321 saturates SMs at sk=1 (zero partial traffic & k2b).
    if (hw.sm_count <= 64 && sm >= 321) { return 1; }
    const int k_tiles    = (H * kStreams) / BK;
    const int base_tiles = ((R + BR - 1) / BR) * ((sm + BT - 1) / BT);
    const int target_sk  = std::max(1, (hw.sm_count * 2 + base_tiles - 1) / std::max(base_tiles, 1));
    const int max_sk_k   = std::max(1, k_tiles / 2);
    const std::size_t bytes_per_sk = static_cast<std::size_t>(sm) * static_cast<std::size_t>(R) * 4U;
    const int max_sk_l2 =
        std::max(1, static_cast<int>((hw.l2_bytes / 4U) / std::max<std::size_t>(bytes_per_sk, 1U)));
    int sk = std::min({target_sk, max_sk_k, max_sk_l2, 32});
    // Snap down to exact divisor of k_tiles so every split executes balanced K-steps (zero stragglers).
    while (sk > 1 && (k_tiles % sk) != 0) { --sk; }
    return sk;
}

// ============================================================================
// REGIME A (M = 1..4): 2-Kernel PDL Bandwidth-Limit BF16 Pipeline
// ============================================================================

struct Bf16VecDownArgs {
    const __nv_bfloat16* input;
    const __nv_bfloat16* block;
    const float* injection;
    const __nv_bfloat16* norm_weight;
    __nv_bfloat16* updated;
    const __nv_bfloat16* down_w;
    const __nv_bfloat16* inject_w;
    float* partials; // [M, 4, R + (HasInject ? 4 : 0)]
    float* inverses; // [M, 4]
    int M;
    float epsilon;
    bool pdl_wait;
};

template <int H, int R, int MCap, bool Combine, bool Unit, bool InPlace, bool HasInject>
__global__ __launch_bounds__(256) void hc_bf16_k1_down_vec(
    const __grid_constant__ Bf16VecDownArgs a) {
    constexpr int kK         = H * kStreams;
    constexpr int kStride    = R + (HasInject ? kStreams : 0);
    constexpr int kTotalRows = R + (HasInject ? kStreams : 0);
    constexpr int kItersW    = H / 256;
    constexpr int kPreload   = kItersW < 4 ? kItersW : 4;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int s     = static_cast<int>(blockIdx.x) & 3;
    const int group = static_cast<int>(blockIdx.x) >> 2;
    const int row   = group * 8 + warp;

    if (tid == 0) { pdl::trigger_dependents(); }

    uint4 w_pre[kPreload]{};
    if (row < kTotalRows) {
        const __nv_bfloat16* w_row =
            (row < R) ? (a.down_w + static_cast<std::int64_t>(row) * kK + s * H)
                      : (a.inject_w + static_cast<std::int64_t>(row - R) * kK + s * H);
#pragma unroll
        for (int it = 0; it < kPreload; ++it) {
            w_pre[it] = common::load_ldg<uint4>(w_row + (it * 32 + lane) * 8);
        }
    }

    if (a.pdl_wait) { pdl::wait_for_dependencies(); }

    __shared__ __align__(16) __nv_bfloat16 z_smem[MCap][H];
    __shared__ float sums[8];
    __shared__ float inv_s;

    const int vecs = H / 8;
    for (int m = 0; m < a.M; ++m) {
        const std::int64_t row_idx = static_cast<std::int64_t>(m) * kStreams + s;
        const auto* in_ptr         = reinterpret_cast<const uint4*>(a.input) + row_idx * vecs;
        if constexpr (Combine) {
            const float coeff   = Unit ? 1.0F : a.injection[row_idx];
            const auto* blk_ptr = reinterpret_cast<const uint4*>(a.block) +
                                  static_cast<std::int64_t>(m) * vecs;
            auto* upd_ptr = reinterpret_cast<uint4*>(a.updated) + row_idx * vecs;
            float ss      = 0.0F;
            for (int v = tid; v < vecs; v += 256) {
                const uint4 rbits = in_ptr[v];
                auto pack         = common::load_vec<common::Bf16x8Pack>(&rbits);
                const uint4 bbits = blk_ptr[v];
                const auto bpack  = common::load_vec<common::Bf16x8Pack>(&bbits);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    pack.pair[p]   = hc_update_pair<Unit>(pack.pair[p], bpack.pair[p], coeff);
                    const float2 x = __bfloat1622float2(pack.pair[p]);
                    ss             = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
                }
                const uint4 packed = common::load_vec<uint4>(&pack);
                reinterpret_cast<uint4*>(&z_smem[m][0])[v] = packed;
                if constexpr (!InPlace) {
                    if (group == 0) { store_uint4_retained(upd_ptr + v, packed); }
                }
            }
            ss = common::block_reduce_sum<256>(ss, sums);
            if (tid == 0) {
                const float inv = rsqrtf(ss * (1.0F / H) + a.epsilon);
                inv_s           = inv;
                if (group == 0) { a.inverses[row_idx] = inv; }
            }
            __syncthreads();
            const float inv   = inv_s;
            const auto* w_ptr = reinterpret_cast<const uint4*>(a.norm_weight) +
                                static_cast<std::int64_t>(s) * vecs;
            for (int v = tid; v < vecs; v += 256) {
                const uint4 rbits = reinterpret_cast<const uint4*>(&z_smem[m][0])[v];
                const auto rpack  = common::load_vec<common::Bf16x8Pack>(&rbits);
                const uint4 wbits = w_ptr[v];
                const auto wpack  = common::load_vec<common::Bf16x8Pack>(&wbits);
                common::Bf16x8Pack out;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    out.pair[p] = hc_normalize_pair(rpack.pair[p], wpack.pair[p], inv);
                }
                reinterpret_cast<uint4*>(&z_smem[m][0])[v] = common::load_vec<uint4>(&out);
            }
        } else {
            for (int v = tid; v < vecs; v += 256) {
                reinterpret_cast<uint4*>(&z_smem[m][0])[v] = in_ptr[v];
            }
        }
        __syncthreads();
    }

    if (row >= kTotalRows) { return; }

    const __nv_bfloat16* w_row =
        (row < R) ? (a.down_w + static_cast<std::int64_t>(row) * kK + s * H)
                  : (a.inject_w + static_cast<std::int64_t>(row - R) * kK + s * H);
    float acc[MCap]{};
#pragma unroll
    for (int it = 0; it < kItersW; ++it) {
        const uint4 wb = (it < kPreload)
                             ? w_pre[it]
                             : common::load_ldg<uint4>(w_row + (it * 32 + lane) * 8);
        const auto wp  = common::load_vec<common::Bf16x8Pack>(&wb);
        float2 wf[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) { wf[p] = __bfloat1622float2(wp.pair[p]); }
        const int k0 = (it * 32 + lane) * 8;
#pragma unroll
        for (int m = 0; m < MCap; ++m) {
            if (m < a.M) {
                const uint4 zb = common::load_vec<uint4>(&z_smem[m][k0]);
                const auto zp  = common::load_vec<common::Bf16x8Pack>(&zb);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 v = __bfloat1622float2(zp.pair[p]);
                    acc[m]         = fmaf(wf[p].x, v.x, fmaf(wf[p].y, v.y, acc[m]));
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MCap; ++m) {
        if (m < a.M) {
            const float sum = common::warp_reduce_sum(acc[m]);
            if (lane == 0) {
                a.partials[(static_cast<std::int64_t>(m) * kStreams + s) * kStride + row] = sum;
            }
        }
    }
}

struct Bf16VecUpArgs {
    const float* partials;
    const __nv_bfloat16* up_w;
    const __nv_bfloat16* residual_or_norm;
    const __nv_bfloat16* block;
    const float* prev_injection;
    const __nv_bfloat16* norm_weight;
    const float* inverses;
    __nv_bfloat16* updated;
    __nv_bfloat16* x_out;
    float* next_injection;
    int M;
};

template <int H, int R, int MCap, bool Combine, bool Unit, bool InPlace, bool HasInject>
__global__ __launch_bounds__(256) void hc_bf16_k2_reduce_up_vec(
    const __grid_constant__ Bf16VecUpArgs a) {
    constexpr int kStride    = R + (HasInject ? kStreams : 0);
    constexpr int kU4PerLane = R / 64;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int stream  = lane >> 3;
    const int chunk   = lane & 7;
    const int feature = static_cast<int>(blockIdx.x) * 8 + warp;
    const int w_idx   = stream * H + feature;

    const __nv_bfloat16* row_w = a.up_w + static_cast<std::int64_t>(w_idx) * R + chunk * 8;
    uint4 cur_w                = common::load_ldg<uint4>(row_w);
    const __nv_bfloat16 gain_v =
        (Combine && chunk == 0) ? a.norm_weight[w_idx] : __float2bfloat16_rn(0.0F);

    __shared__ __align__(16) float latent[MCap][R];

    pdl::wait_for_dependencies();

    for (int m = 0; m < a.M; ++m) {
        const float* pbase = a.partials + static_cast<std::int64_t>(m) * 4 * kStride;
        for (int r = tid; r < R; r += 256) {
            const float sum = pbase[r] + pbase[kStride + r] + pbase[2 * kStride + r] +
                              pbase[3 * kStride + r];
            latent[m][r] = common::silu(sum * 0.25F);
        }
        if (HasInject && blockIdx.x == 0 && tid < kStreams) {
            const int r     = R + tid;
            const float sum = pbase[r] + pbase[kStride + r] + pbase[2 * kStride + r] +
                              pbase[3 * kStride + r];
            a.next_injection[m * kStreams + tid] = 2.0F * common::sigmoid(sum * 0.25F);
        }
    }
    __syncthreads();

    float acc0[MCap]{};
    float acc1[MCap]{};
#pragma unroll 1
    for (int c = 0; c < kU4PerLane; ++c) {
        const uint4 wb = cur_w;
        if (c + 1 < kU4PerLane) { cur_w = common::load_ldg<uint4>(row_w + (c + 1) * 64); }
        const auto wp = common::load_vec<common::Bf16x8Pack>(&wb);
        float2 wf[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) { wf[p] = __bfloat1622float2(wp.pair[p]); }
        const int r_off = c * 64 + chunk * 8;
#pragma unroll
        for (int m = 0; m < MCap; ++m) {
            if (m < a.M) {
                const float* lp = &latent[m][r_off];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 uv = common::load_vec<float2>(lp + p * 2);
                    acc0[m]         = fmaf(wf[p].x, uv.x, acc0[m]);
                    acc1[m]         = fmaf(wf[p].y, uv.y, acc1[m]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MCap; ++m) {
        if (m >= a.M) { break; }
        const float dot = common::warp_reduce_sum<8>(acc0[m] + acc1[m]);

        float contrib = 0.0F;
        if (chunk == 0) {
            const std::int64_t z_off = static_cast<std::int64_t>(m) * 4 * H + w_idx;
            __nv_bfloat16 val        = a.residual_or_norm[z_off];
            if constexpr (Combine) {
                if constexpr (InPlace) {
                    const float coeff = Unit ? 1.0F : a.prev_injection[m * kStreams + stream];
                    val               = hc_bf16_upd_scalar<Unit>(
                        val, a.block[static_cast<std::int64_t>(m) * H + feature], coeff);
                    a.updated[z_off] = val;
                }
                val = hc_bf16_norm_scalar(val, gain_v, a.inverses[m * kStreams + stream]);
            }
            contrib = common::sigmoid(dot) * __bfloat162float(val);
        }
        contrib += __shfl_down_sync(0xFFFFFFFFU, contrib, 16);
        contrib += __shfl_down_sync(0xFFFFFFFFU, contrib, 8);
        if (lane == 0) {
            a.x_out[static_cast<std::int64_t>(m) * H + feature] =
                __float2bfloat16_rn(contrib * 0.25F);
        }
    }
}

// ============================================================================
// REGIME C (M >= 5): L2-Slabbed Split-K BF16 TMA Pipeline (PDL-chained!)
//   Kernel 1 : hc_bf16_k1_norm_inject (combine + res' + L2 normalized + next_injection)
//   Kernel 2 : hc_bf16_k2_down_tma_splitk (2D TMA Split-K saturating ALL SMs!)
//   Kernel 2b: hc_bf16_k2b_reduce_silu (L2 partials -> SiLU(0.25*u) -> L2 latent)
//   Kernel 3 : hc_bf16_k3_up_tma_folded (4D Striped TMA BT=16/32/64 + FoldStreams -> x_out)
// ============================================================================

template <int H, bool Combine, bool Unit, bool InPlace, bool HasInject>
__global__ __launch_bounds__(256) void hc_bf16_k1_norm_inject_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ block_output,
    const float* __restrict__ prev_injection, const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ inject_w, __nv_bfloat16* __restrict__ updated,
    __nv_bfloat16* __restrict__ normalized, float* __restrict__ next_injection, float epsilon) {
    constexpr int kK        = H * kStreams;
    constexpr int kStreamTh = 64;
    constexpr int kSlots    = H / (kStreamTh * 8);
    static_assert(H % (kStreamTh * 8) == 0);

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int stream       = tid / kStreamTh;
    const int local        = tid % kStreamTh;
    const std::int64_t m   = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t row = m * kStreams + stream;

    if (tid == 0) { pdl::trigger_dependents(); }

    common::Bf16x8Pack vals[kSlots];
    __shared__ float sums[8];
    __shared__ float inv_s[kStreams];
    __shared__ float dots[kStreams][8];

    if constexpr (Combine) {
        const float coeff   = Unit ? 1.0F : prev_injection[row];
        const auto* in_ptr  = reinterpret_cast<const uint4*>(input) + row * (H / 8);
        const auto* blk_ptr = reinterpret_cast<const uint4*>(block_output) + m * (H / 8);
        auto* upd_ptr       = reinterpret_cast<uint4*>(updated) + row * (H / 8);
        float ss            = 0.0F;
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            const int v       = local + i * kStreamTh;
            const uint4 rbits = InPlace ? in_ptr[v] : common::streaming_load(in_ptr + v);
            auto pack         = common::load_vec<common::Bf16x8Pack>(&rbits);
            const uint4 bbits = blk_ptr[v];
            const auto bpack  = common::load_vec<common::Bf16x8Pack>(&bbits);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                pack.pair[p]   = hc_update_pair<Unit>(pack.pair[p], bpack.pair[p], coeff);
                const float2 x = __bfloat1622float2(pack.pair[p]);
                ss             = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
            }
            vals[i] = pack;
            store_uint4_streaming(upd_ptr + v, common::load_vec<uint4>(&pack));
        }
        ss = common::warp_reduce_sum(ss);
        if (lane == 0) { sums[warp] = ss; }
        __syncthreads();
        if (local == 0) {
            inv_s[stream] = rsqrtf((sums[warp] + sums[warp + 1]) * (1.0F / H) + epsilon);
        }
        __syncthreads();
    } else {
        const auto* in_ptr = reinterpret_cast<const uint4*>(input) + row * (H / 8);
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            const int v = local + i * kStreamTh;
            vals[i]     = common::load_vec<common::Bf16x8Pack>(in_ptr + v);
        }
    }

    const float inv = Combine ? inv_s[stream] : 1.0F;
    float dot[kStreams]{};
    auto* norm_ptr = Combine ? (reinterpret_cast<uint4*>(normalized) + row * (H / 8)) : nullptr;
#pragma unroll
    for (int i = 0; i < kSlots; ++i) {
        const int v = local + i * kStreamTh;
        const int k = stream * H + v * 8;
        float2 x[4];
        if constexpr (Combine) {
            const auto gain = common::load_vec<common::Bf16x8Pack>(norm_weight + k);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                vals[i].pair[p] = hc_normalize_pair(vals[i].pair[p], gain.pair[p], inv);
                x[p]            = __bfloat1622float2(vals[i].pair[p]);
            }
            store_uint4_retained(norm_ptr + v, common::load_vec<uint4>(&vals[i]));
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) { x[p] = __bfloat1622float2(vals[i].pair[p]); }
        }
#pragma unroll
        for (int sj = 0; sj < (HasInject ? kStreams : 0); ++sj) {
            const uint4 wb = common::load_ldg<uint4>(
                inject_w + static_cast<std::int64_t>(sj) * kK + k);
            const auto w   = common::load_vec<common::Bf16x8Pack>(&wb);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 y = __bfloat1622float2(w.pair[p]);
                dot[sj]        = fmaf(x[p].x, y.x, fmaf(x[p].y, y.y, dot[sj]));
            }
        }
    }

#pragma unroll
    for (int sj = 0; sj < (HasInject ? kStreams : 0); ++sj) {
        const float d = common::warp_reduce_sum(dot[sj]);
        if (lane == 0) { dots[sj][warp] = d; }
    }
    __syncthreads();
    if (HasInject && warp < kStreams) {
        const float d = common::warp_reduce_sum(lane < 8 ? dots[warp][lane] : 0.0F);
        if (lane == 0) {
            next_injection[m * kStreams + warp] = 2.0F * common::sigmoid(d * 0.25F);
        }
    }
}

struct alignas(128) Bf16TmaDescs {
    CUtensorMap w_map;
    CUtensorMap x_map;
    CUtensorMap inj_map;
};

inline CUtensorMap make_bf16_tma_2d(const __nv_bfloat16* ptr, int rows, int k, int box_rows,
                                    int box_k) {
    CUtensorMap desc{};
    const std::uint64_t dims[2]{static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(rows)};
    const std::uint64_t strides[1]{static_cast<std::uint64_t>(k) * 2U};
    const std::uint32_t box[2]{static_cast<std::uint32_t>(box_k),
                               static_cast<std::uint32_t>(box_rows)};
    const std::uint32_t elem_strides[2]{1, 1};
    const auto st = cuTensorMapEncodeTiled(
        &desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<__nv_bfloat16*>(ptr), dims, strides,
        box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("BF16 2D TMA map failed: ") + (name ? name : "err"));
    }
    return desc;
}

inline CUtensorMap make_bf16_striped_up_tma_4d(const __nv_bfloat16* ptr, int H, int R,
                                               int box_features, int box_k) {
    CUtensorMap desc{};
    const std::uint64_t dims[4]{64, static_cast<std::uint64_t>(R / 64),
                                static_cast<std::uint64_t>(H), kStreams};
    const std::uint64_t strides[3]{128, static_cast<std::uint64_t>(R) * 2U,
                                   static_cast<std::uint64_t>(H) * R * 2U};
    const std::uint32_t box[4]{64, static_cast<std::uint32_t>(box_k / 64),
                               static_cast<std::uint32_t>(box_features), kStreams};
    const std::uint32_t elem_strides[4]{1, 1, 1, 1};
    const auto st = cuTensorMapEncodeTiled(
        &desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<__nv_bfloat16*>(ptr), dims, strides,
        box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("BF16 4D striped TMA map failed: ") +
                                 (name ? name : "err"));
    }
    return desc;
}

__device__ __forceinline__ int bf16_tma_swizzle_col(int row, int col) {
    return col ^ ((row & 7) << 3);
}

// Kernel 2: L2-Resident Split-K 2D TMA BF16 Down (predicated BR + optional fused inject_w tile!).
template <int R, int BR, int BT, int WarpsR, int WarpsT, int Stages, int MinBlocks = 2,
          bool FusedInject = false>
__global__ __launch_bounds__((WarpsR * WarpsT + 1) * 32, MinBlocks) void hc_bf16_k2_down_tma_splitk_kernel(
    const __grid_constant__ Bf16TmaDescs maps, float* __restrict__ partials,
    __nv_bfloat16* __restrict__ direct_latent, float* __restrict__ inj_partials,
    float* __restrict__ direct_injection, int K, int M, int sk) {
    constexpr int kBK            = 64;
    constexpr int kConsumerWarps = WarpsR * WarpsT;
    constexpr int kWarpR         = BR / WarpsR;
    constexpr int kWarpT         = BT / WarpsT;
    constexpr int kMmaR          = kWarpR / 16;
    constexpr int kMmaT          = kWarpT / 8;
    constexpr int kOpBytes          = Stages * (BR + BT) * kBK * 2;
    constexpr int kOpAligned        = (kOpBytes + 127) / 128 * 128;
    constexpr int kDownRTiles       = (R + BR - 1) / BR;
    constexpr int kHalfR            = BR / 2;
    constexpr bool kTailHalf        = ((R % BR) == kHalfR) && (kHalfR >= 16);
    constexpr bool kPackInjectInTail = FusedInject && kTailHalf;
    constexpr int kTotalRTiles      = kDownRTiles + ((FusedInject && !kPackInjectInTail) ? 1 : 0);
    static_assert(kWarpR % 16 == 0 && kWarpT % 8 == 0);

    const int tid      = static_cast<int>(threadIdx.x);
    const int t_tiles  = (M + BT - 1) / BT;
    const int base     = kTotalRTiles * t_tiles;
    const int part     = static_cast<int>(blockIdx.x) / base;
    const int tile_id  = static_cast<int>(blockIdx.x) % base;
    const int r_tile   = tile_id % kTotalRTiles;
    const int t_tile   = tile_id / kTotalRTiles;
    const bool is_inj  = FusedInject && !kPackInjectInTail && (r_tile == kDownRTiles);
    const bool is_tail = kTailHalf && (r_tile == kDownRTiles - 1);
    const int row0     = is_inj ? 0 : (r_tile * BR);
    const int tok0     = t_tile * BT;
    const int total_kt = K / kBK;
    const int kt_begin = (part * total_kt) / sk;
    const int kt_end   = ((part + 1) * total_kt) / sk;
    const int k_steps  = kt_end - kt_begin;
    if (k_steps <= 0) { return; }

    extern __shared__ __align__(128) unsigned char smem[];
    auto* a_buf = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* b_buf = a_buf + Stages * BR * kBK;
    auto* full  = reinterpret_cast<std::uint64_t*>(smem + kOpAligned);
    auto* empty = full + Stages;

    if (tid == 0) {
#pragma unroll
        for (int st = 0; st < Stages; ++st) {
            common::cta_mbarrier_init(full + st, 1);
            common::cta_mbarrier_init(empty + st, kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (tid < 32) {
        if (tid == 0) {
            if constexpr (kTailHalf) {
                const int w_rows = is_tail ? (kHalfR + (kPackInjectInTail ? 16 : 0)) : BR;
                const int tx     = (w_rows + BT) * kBK * 2;
                common::cta_mbarrier_arrive_expect_tx(full + 0, tx);
                common::tma_load_2d(a_buf, &maps.w_map, kt_begin * kBK, row0, full + 0);
                if (!is_tail) {
                    common::tma_load_2d(a_buf + kHalfR * kBK, &maps.w_map, kt_begin * kBK,
                                        row0 + kHalfR, full + 0);
                } else if constexpr (kPackInjectInTail) {
                    common::tma_load_2d(a_buf + kHalfR * kBK, &maps.inj_map, kt_begin * kBK, 0,
                                        full + 0);
                }
                pdl::wait_for_dependencies();
                common::tma_load_2d(b_buf, &maps.x_map, kt_begin * kBK, tok0, full + 0);
                for (int kt = 1; kt < k_steps; ++kt) {
                    const int st = kt % Stages;
                    common::cta_mbarrier_wait(empty + st, 1U ^ ((kt / Stages) & 1U));
                    common::cta_mbarrier_arrive_expect_tx(full + st, tx);
                    common::tma_load_2d(a_buf + st * BR * kBK, &maps.w_map, (kt_begin + kt) * kBK,
                                        row0, full + st);
                    if (!is_tail) {
                        common::tma_load_2d(a_buf + (st * BR + kHalfR) * kBK, &maps.w_map,
                                            (kt_begin + kt) * kBK, row0 + kHalfR, full + st);
                    } else if constexpr (kPackInjectInTail) {
                        common::tma_load_2d(a_buf + (st * BR + kHalfR) * kBK, &maps.inj_map,
                                            (kt_begin + kt) * kBK, 0, full + st);
                    }
                    common::tma_load_2d(b_buf + st * BT * kBK, &maps.x_map, (kt_begin + kt) * kBK,
                                        tok0, full + st);
                }
            } else {
                const CUtensorMap* amap = is_inj ? &maps.inj_map : &maps.w_map;
                // Prefetch Stage-0 weight tile BEFORE PDL wait on Kernel 1!
                common::cta_mbarrier_arrive_expect_tx(full + 0, (BR + BT) * kBK * 2);
                common::tma_load_2d(a_buf, amap, kt_begin * kBK, row0, full + 0);
                pdl::wait_for_dependencies();
                common::tma_load_2d(b_buf, &maps.x_map, kt_begin * kBK, tok0, full + 0);
                for (int kt = 1; kt < k_steps; ++kt) {
                    const int st = kt % Stages;
                    common::cta_mbarrier_wait(empty + st, 1U ^ ((kt / Stages) & 1U));
                    common::cta_mbarrier_arrive_expect_tx(full + st, (BR + BT) * kBK * 2);
                    common::tma_load_2d(a_buf + st * BR * kBK, amap, (kt_begin + kt) * kBK, row0,
                                        full + st);
                    common::tma_load_2d(b_buf + st * BT * kBK, &maps.x_map, (kt_begin + kt) * kBK,
                                        tok0, full + st);
                }
            }
        }
        return;
    }

    const int c_warp = (tid - 32) >> 5;
    const int lane   = tid & 31;
    const int wr     = c_warp / WarpsT;
    const int wt     = c_warp % WarpsT;

    float acc[kMmaR][kMmaT][4]{};
    for (int kt = 0; kt < k_steps; ++kt) {
        const int st = kt % Stages;
        common::cta_mbarrier_wait(full + st, (kt / Stages) & 1U);
        const auto* as = a_buf + st * BR * kBK;
        const auto* bs = b_buf + st * BT * kBK;

#pragma unroll
        for (int step = 0; step < kBK / 16; ++step) {
            unsigned a_f[kMmaR][4];
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
                const int r = wr * kWarpR + mr * 16 + (lane & 15);
                const int k = step * 16 + ((lane >> 4) & 1) * 8;
                common::ldmatrix_x4(a_f[mr][0], a_f[mr][1], a_f[mr][2], a_f[mr][3],
                                    common::smem_addr(as + r * kBK + bf16_tma_swizzle_col(r, k)));
            }
            unsigned b_f[kMmaT][2];
#pragma unroll
            for (int mt = 0; mt < kMmaT; ++mt) {
                const int t = wt * kWarpT + mt * 8 + (lane & 7);
                const int k = step * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x2(b_f[mt][0], b_f[mt][1],
                                    common::smem_addr(bs + t * kBK + bf16_tma_swizzle_col(t, k)));
            }
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
#pragma unroll
                for (int mt = 0; mt < kMmaT; ++mt) {
                    auto& c = acc[mr][mt];
                    common::mma_bf16(c[0], c[1], c[2], c[3], a_f[mr][0], a_f[mr][1], a_f[mr][2],
                                     a_f[mr][3], b_f[mt][0], b_f[mt][1]);
                }
            }
        }
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + st); }
    }

    if (c_warp == 0 && lane == 0) { pdl::trigger_dependents(); }

    if constexpr (FusedInject) {
        if (is_inj) {
            if (wr == 0) {
                const int r0 = lane >> 2;
                if (r0 < kStreams) {
                    const std::int64_t p_base = static_cast<std::int64_t>(part) * M * kStreams;
#pragma unroll
                    for (int mt = 0; mt < kMmaT; ++mt) {
                        const int t0  = tok0 + wt * kWarpT + mt * 8 + 2 * (lane & 3);
                        const auto& c = acc[0][mt];
                        if (direct_injection != nullptr) {
                            if (t0 < M) {
                                direct_injection[static_cast<std::int64_t>(t0) * kStreams + r0] =
                                    2.0F * common::sigmoid(c[0] * 0.25F);
                            }
                            if (t0 + 1 < M) {
                                direct_injection[static_cast<std::int64_t>(t0 + 1) * kStreams + r0] =
                                    2.0F * common::sigmoid(c[1] * 0.25F);
                            }
                        } else {
                            if (t0 < M) {
                                inj_partials[p_base + static_cast<std::int64_t>(t0) * kStreams + r0] =
                                    c[0];
                            }
                            if (t0 + 1 < M) {
                                inj_partials[p_base +
                                             static_cast<std::int64_t>(t0 + 1) * kStreams + r0] =
                                    c[1];
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    if (direct_latent != nullptr) {
#pragma unroll
        for (int mr = 0; mr < kMmaR; ++mr) {
            const int r0 = row0 + wr * kWarpR + mr * 16 + (lane >> 2);
            const int r1 = r0 + 8;
#pragma unroll
            for (int mt = 0; mt < kMmaT; ++mt) {
                const int t0  = tok0 + wt * kWarpT + mt * 8 + 2 * (lane & 3);
                const auto& c = acc[mr][mt];
                if (t0 < M) {
                    if (r0 < R) {
                        direct_latent[static_cast<std::int64_t>(t0) * R + r0] =
                            __float2bfloat16_rn(common::silu(c[0] * 0.25F));
                    } else if constexpr (kPackInjectInTail) {
                        if (r0 < R + kStreams) {
                            direct_injection[static_cast<std::int64_t>(t0) * kStreams + (r0 - R)] =
                                2.0F * common::sigmoid(c[0] * 0.25F);
                        }
                    }
                    if (r1 < R) {
                        direct_latent[static_cast<std::int64_t>(t0) * R + r1] =
                            __float2bfloat16_rn(common::silu(c[2] * 0.25F));
                    }
                }
                if (t0 + 1 < M) {
                    if (r0 < R) {
                        direct_latent[static_cast<std::int64_t>(t0 + 1) * R + r0] =
                            __float2bfloat16_rn(common::silu(c[1] * 0.25F));
                    } else if constexpr (kPackInjectInTail) {
                        if (r0 < R + kStreams) {
                            direct_injection[static_cast<std::int64_t>(t0 + 1) * kStreams +
                                             (r0 - R)] = 2.0F * common::sigmoid(c[1] * 0.25F);
                        }
                    }
                    if (r1 < R) {
                        direct_latent[static_cast<std::int64_t>(t0 + 1) * R + r1] =
                            __float2bfloat16_rn(common::silu(c[3] * 0.25F));
                    }
                }
            }
        }
    } else {
        const std::int64_t p_base    = static_cast<std::int64_t>(part) * M * R;
        const std::int64_t inj_pbase = static_cast<std::int64_t>(part) * M * kStreams;
#pragma unroll
        for (int mr = 0; mr < kMmaR; ++mr) {
            const int r0 = row0 + wr * kWarpR + mr * 16 + (lane >> 2);
            const int r1 = r0 + 8;
#pragma unroll
            for (int mt = 0; mt < kMmaT; ++mt) {
                const int t0  = tok0 + wt * kWarpT + mt * 8 + 2 * (lane & 3);
                const auto& c = acc[mr][mt];
                if (t0 < M) {
                    if (r0 < R) { partials[p_base + static_cast<std::int64_t>(t0) * R + r0] = c[0]; }
                    else if constexpr (kPackInjectInTail) {
                        if (r0 < R + kStreams) {
                            inj_partials[inj_pbase + static_cast<std::int64_t>(t0) * kStreams +
                                         (r0 - R)] = c[0];
                        }
                    }
                    if (r1 < R) { partials[p_base + static_cast<std::int64_t>(t0) * R + r1] = c[2]; }
                }
                if (t0 + 1 < M) {
                    if (r0 < R) {
                        partials[p_base + static_cast<std::int64_t>(t0 + 1) * R + r0] = c[1];
                    } else if constexpr (kPackInjectInTail) {
                        if (r0 < R + kStreams) {
                            inj_partials[inj_pbase +
                                         static_cast<std::int64_t>(t0 + 1) * kStreams + (r0 - R)] =
                                c[1];
                        }
                    }
                    if (r1 < R) {
                        partials[p_base + static_cast<std::int64_t>(t0 + 1) * R + r1] = c[3];
                    }
                }
            }
        }
    }
}

// Kernel 2b: L2 Split-K Reduce + SiLU(0.25*u) -> L2-hot BF16 latent [R, M] (+ optional fused inject reduce).
template <int R, bool FusedInject = false>
__global__ __launch_bounds__(256) void hc_bf16_k2b_reduce_silu_kernel(
    const float* __restrict__ partials, __nv_bfloat16* __restrict__ latent,
    const float* __restrict__ inj_partials, float* __restrict__ next_injection, int M, int sk) {
    constexpr int kPairs     = R / 2;
    const int tid            = static_cast<int>(threadIdx.x);
    const int t              = static_cast<int>(blockIdx.x);
    const std::int64_t step  = static_cast<std::int64_t>(M) * R;
    const std::int64_t t_off = static_cast<std::int64_t>(t) * R;

    if (tid == 0) { pdl::trigger_dependents(); }
    pdl::wait_for_dependencies();

    for (int i = tid; i < kPairs; i += 256) {
        const int r = i * 2;
        float2 acc{0.0F, 0.0F};
        for (int p = 0; p < sk; ++p) {
            const float2 pv = common::load_vec<float2>(partials + static_cast<std::int64_t>(p) * step +
                                                       t_off + r);
            acc.x += pv.x;
            acc.y += pv.y;
        }
        common::store_vec(
            latent + t_off + r,
            __floats2bfloat162_rn(common::silu(acc.x * 0.25F), common::silu(acc.y * 0.25F)));
    }
    if constexpr (FusedInject) {
        if (tid < kStreams) {
            const std::int64_t istep = static_cast<std::int64_t>(M) * kStreams;
            const std::int64_t ioff  = static_cast<std::int64_t>(t) * kStreams + tid;
            float s                  = 0.0F;
            for (int p = 0; p < sk; ++p) { s += inj_partials[static_cast<std::int64_t>(p) * istep + ioff]; }
            next_injection[ioff] = 2.0F * common::sigmoid(s * 0.25F);
        }
    }
}

// Kernel 3: 4D Striped TMA BF16 Up + FoldStreams Mix (BT in {16, 32, 64}, F in {16, 32}).
template <int H, int R, int kF, int kBT, int WarpsT, int MinBlocks = 2>
__global__ __launch_bounds__((kStreams * WarpsT + 1) * 32, MinBlocks) void hc_bf16_k3_up_tma_folded_kernel(
    const __grid_constant__ Bf16TmaDescs maps, const __nv_bfloat16* __restrict__ normalized,
    __nv_bfloat16* __restrict__ x_out, int M) {
    constexpr int kBR            = kF * kStreams;
    constexpr int kBK            = 64;
    constexpr int kStages        = 2;
    constexpr int kConsumerWarps = kStreams * WarpsT;
    constexpr int kMmaR          = kF / 16;
    constexpr int kWarpT         = kBT / WarpsT;
    constexpr int kMmaT          = kWarpT / 8;
    constexpr int kSteps         = R / kBK;
    constexpr int kOpBytes       = kStages * (kBR + kBT) * kBK * 2;
    constexpr int kOpAligned     = (kOpBytes + 127) / 128 * 128;
    static_assert(H % kF == 0 && R % kBK == 0 && kF % 16 == 0 && kWarpT % 8 == 0);
    static_assert(kBR * kBT * static_cast<int>(sizeof(float)) <= kOpAligned);

    const int tid      = static_cast<int>(threadIdx.x);
    const int f_tiles     = H / kF;
    const int tok_tiles   = (M + kBT - 1) / kBT;
    constexpr int kGroupF = 8;
    const int g_id        = static_cast<int>(blockIdx.x) / (kGroupF * tok_tiles);
    const int first_f     = g_id * kGroupF;
    const int g_w         = min(kGroupF, f_tiles - first_f);
    const int in_g        = static_cast<int>(blockIdx.x) - g_id * kGroupF * tok_tiles;
    const int f_tile      = first_f + (in_g % g_w);
    const int tok_tile    = in_g / g_w;
    const int d0       = f_tile * kF;
    const int tok0     = tok_tile * kBT;

    extern __shared__ __align__(128) unsigned char smem[];
    auto* a_buf = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* b_buf = a_buf + kStages * kBR * kBK;
    auto* full  = reinterpret_cast<std::uint64_t*>(smem + kOpAligned);
    auto* empty = full + kStages;

    if (tid == 0) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            common::cta_mbarrier_init(full + st, 1);
            common::cta_mbarrier_init(empty + st, kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (tid < 32) {
        if (tid == 0) {
            // Prefetch Stage-0 W_up BEFORE PDL wait on Kernel 2b!
            common::cta_mbarrier_arrive_expect_tx(full + 0, (kBR + kBT) * kBK * 2);
            common::tma_load_4d(a_buf, &maps.w_map, 0, 0, d0, 0, full + 0);
            pdl::wait_for_dependencies();
            common::tma_load_2d(b_buf, &maps.x_map, 0, tok0, full + 0);
            for (int kt = 1; kt < kSteps; ++kt) {
                const int st = kt % kStages;
                common::cta_mbarrier_wait(empty + st, 1U ^ ((kt / kStages) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + st, (kBR + kBT) * kBK * 2);
                common::tma_load_4d(a_buf + st * kBR * kBK, &maps.w_map, 0, kt, d0, 0, full + st);
                common::tma_load_2d(b_buf + st * kBT * kBK, &maps.x_map, kt * kBK, tok0, full + st);
            }
        }
        // Idle producer warp prefetches normalized[tok0..tok0+kBT-1, 0..3, d0..d0+kF-1] into L2
        // completely overlapped with consumer Tensor Core MMA!
        for (int idx = tid; idx < kBT * kStreams; idx += 32) {
            const int lt = idx >> 2;
            const int st = idx & 3;
            const int t  = tok0 + lt;
            if (t < M) {
                const auto* ptr = normalized + (static_cast<std::int64_t>(t) * kStreams + st) * H + d0;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
            }
        }
        __syncthreads();
        __syncthreads();
        return;
    }

    const int c_warp = (tid - 32) >> 5;
    const int lane   = tid & 31;
    const int wr     = c_warp / WarpsT; // 0..3 == stream s!
    const int wt     = c_warp % WarpsT;

    float acc[kMmaR][kMmaT][4]{};
    for (int kt = 0; kt < kSteps; ++kt) {
        const int st = kt % kStages;
        common::cta_mbarrier_wait(full + st, (kt / kStages) & 1U);
        const auto* as = a_buf + st * kBR * kBK;
        const auto* bs = b_buf + st * kBT * kBK;

#pragma unroll
        for (int step = 0; step < kBK / 16; ++step) {
            unsigned a_f[kMmaR][4];
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
                const int r = wr * kF + mr * 16 + (lane & 15);
                const int k = step * 16 + ((lane >> 4) & 1) * 8;
                common::ldmatrix_x4(a_f[mr][0], a_f[mr][1], a_f[mr][2], a_f[mr][3],
                                    common::smem_addr(as + r * kBK + bf16_tma_swizzle_col(r, k)));
            }
            unsigned b_f[kMmaT][2];
#pragma unroll
            for (int mt = 0; mt < kMmaT; ++mt) {
                const int t = wt * kWarpT + mt * 8 + (lane & 7);
                const int k = step * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x2(b_f[mt][0], b_f[mt][1],
                                    common::smem_addr(bs + t * kBK + bf16_tma_swizzle_col(t, k)));
            }
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
#pragma unroll
                for (int mt = 0; mt < kMmaT; ++mt) {
                    auto& c = acc[mr][mt];
                    common::mma_bf16(c[0], c[1], c[2], c[3], a_f[mr][0], a_f[mr][1], a_f[mr][2],
                                     a_f[mr][3], b_f[mt][0], b_f[mt][1]);
                }
            }
        }
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + st); }
    }

    __syncthreads();
    auto* partial      = reinterpret_cast<float*>(smem);
    const int s        = wr;
    // Stage pure sigmoid(val) into SMEM first, then read normalized[t, s, d] 100% coalesced!
    const auto store_c = [&](int d_loc, int lt, float val) {
        if (tok0 + lt < M) { partial[lt * kBR + s * kF + d_loc] = common::sigmoid(val); }
    };
#pragma unroll
    for (int mr = 0; mr < kMmaR; ++mr) {
        const int d_lo = mr * 16 + (lane >> 2);
        const int d_hi = d_lo + 8;
#pragma unroll
        for (int mt = 0; mt < kMmaT; ++mt) {
            const int lt  = wt * kWarpT + mt * 8 + 2 * (lane & 3);
            const auto& c = acc[mr][mt];
            store_c(d_lo, lt, c[0]);
            store_c(d_lo, lt + 1, c[1]);
            store_c(d_hi, lt, c[2]);
            store_c(d_hi, lt + 1, c[3]);
        }
    }
    __syncthreads();

    // 128-bit vectorized epilogue (8 BF16s per thread -> 8x fewer LDG/STG ops!)
    constexpr int kFVec = kF / 8;
    const int c_tid     = tid - 32;
    for (int idx = c_tid; idx < kBT * kFVec; idx += kConsumerWarps * 32) {
        const int dv = idx % kFVec;
        const int lt = idx / kFVec;
        const int t  = tok0 + lt;
        if (t < M) {
            const int d_loc   = dv * 8;
            const int d_abs   = d0 + d_loc;
            const float* base = partial + lt * kBR + d_loc;
            float acc8[8]{};
#pragma unroll
            for (int st = 0; st < kStreams; ++st) {
                const uint4 zbits = common::load_vec<uint4>(
                    normalized + (static_cast<std::int64_t>(t) * kStreams + st) * H + d_abs);
                const auto zp     = common::load_vec<common::Bf16x8Pack>(&zbits);
                const float4 g0   = common::load_vec<float4>(base + st * kF);
                const float4 g1   = common::load_vec<float4>(base + st * kF + 4);
                const float2 z0   = __bfloat1622float2(zp.pair[0]);
                const float2 z1   = __bfloat1622float2(zp.pair[1]);
                const float2 z2   = __bfloat1622float2(zp.pair[2]);
                const float2 z3   = __bfloat1622float2(zp.pair[3]);
                acc8[0]           = fmaf(g0.x, z0.x, acc8[0]);
                acc8[1]           = fmaf(g0.y, z0.y, acc8[1]);
                acc8[2]           = fmaf(g0.z, z1.x, acc8[2]);
                acc8[3]           = fmaf(g0.w, z1.y, acc8[3]);
                acc8[4]           = fmaf(g1.x, z2.x, acc8[4]);
                acc8[5]           = fmaf(g1.y, z2.y, acc8[5]);
                acc8[6]           = fmaf(g1.z, z3.x, acc8[6]);
                acc8[7]           = fmaf(g1.w, z3.y, acc8[7]);
            }
            common::Bf16x8Pack out;
            out.pair[0] = __floats2bfloat162_rn(acc8[0] * 0.25F, acc8[1] * 0.25F);
            out.pair[1] = __floats2bfloat162_rn(acc8[2] * 0.25F, acc8[3] * 0.25F);
            out.pair[2] = __floats2bfloat162_rn(acc8[4] * 0.25F, acc8[5] * 0.25F);
            out.pair[3] = __floats2bfloat162_rn(acc8[6] * 0.25F, acc8[7] * 0.25F);
            common::store_vec(x_out + static_cast<std::int64_t>(t) * H + d_abs,
                              common::load_vec<uint4>(&out));
        }
    }
}

template <int H, int R, bool HasInject>
void launch_bf16_shape(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                       const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                       const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                       Tensor* updated_residual, Tensor& x_out, float* next_injection_out,
                       const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                       const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const int M          = v.tokens;
    const bool unit      = !v.has_injection;
    const bool in_place  = v.in_place_residual;
    const auto* down_w   = bf16_weight_ptr(weights.down);
    const auto* up_w     = bf16_weight_ptr(weights.up);
    const auto* inject_w = HasInject ? bf16_weight_ptr(*weights.inject) : nullptr;

    // Regime A: M = 1..4 -> 2-Kernel PDL Pipeline!
    if (M <= kRegimeAMaxM) {
        auto scope = workspace.scope();
        auto* partials = reinterpret_cast<float*>(
            workspace
                .alloc_bytes(static_cast<std::size_t>(M) * kStreams * (R + (HasInject ? kStreams : 0)) * sizeof(float),
                             256)
                .data);
        float* inv_buf =
            combine ? reinterpret_cast<float*>(
                          workspace
                              .alloc_bytes(static_cast<std::size_t>(M) * kStreams * sizeof(float), 256)
                              .data)
                    : nullptr;

        const Bf16VecDownArgs da{
            static_cast<const __nv_bfloat16*>(input_or_res.data),
            block_output ? static_cast<const __nv_bfloat16*>(block_output->data) : nullptr,
            (injection && injection->data) ? static_cast<const float*>(injection->data) : nullptr,
            next_norm_weight ? static_cast<const __nv_bfloat16*>(next_norm_weight->data) : nullptr,
            updated_residual ? static_cast<__nv_bfloat16*>(updated_residual->data) : nullptr,
            down_w,
            inject_w,
            partials,
            inv_buf,
            M,
            epsilon,
            opts.pdl_dependent,
        };
        const Bf16VecUpArgs ua{
            partials,
            up_w,
            (combine && !in_place) ? static_cast<const __nv_bfloat16*>(updated_residual->data)
                                   : static_cast<const __nv_bfloat16*>(input_or_res.data),
            block_output ? static_cast<const __nv_bfloat16*>(block_output->data) : nullptr,
            (injection && injection->data) ? static_cast<const float*>(injection->data) : nullptr,
            next_norm_weight ? static_cast<const __nv_bfloat16*>(next_norm_weight->data) : nullptr,
            inv_buf,
            updated_residual ? static_cast<__nv_bfloat16*>(updated_residual->data) : nullptr,
            static_cast<__nv_bfloat16*>(x_out.data),
            next_injection_out,
            M,
        };
        const dim3 grid1(((R + (HasInject ? kStreams : 0) + 7) / 8) * kStreams);
        const dim3 grid2(H / 8);

        const auto run_a = [&]<int MCap, bool Comb, bool Un, bool InP>() {
            if (opts.pdl_dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid1, dim3(256), 0, stream},
                    hc_bf16_k1_down_vec<H, R, MCap, Comb, Un, InP, HasInject>, da));
            } else {
                hc_bf16_k1_down_vec<H, R, MCap, Comb, Un, InP, HasInject><<<grid1, 256, 0, stream>>>(da);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(pdl::launch_dependent(
                {grid2, dim3(256), 0, stream},
                hc_bf16_k2_reduce_up_vec<H, R, MCap, Comb, Un, InP, HasInject>, ua));
        };
        const auto dispatch_a = [&]<int MCap>() {
            if (!combine) { run_a.template operator()<MCap, false, true, false>(); }
            else if (unit) {
                if (in_place) { run_a.template operator()<MCap, true, true, true>(); }
                else { run_a.template operator()<MCap, true, true, false>(); }
            } else {
                if (in_place) { run_a.template operator()<MCap, true, false, true>(); }
                else { run_a.template operator()<MCap, true, false, false>(); }
            }
        };
        if (M == 1) { dispatch_a.template operator()<1>(); }
        else if (M == 2) { dispatch_a.template operator()<2>(); }
        else { dispatch_a.template operator()<4>(); }
        return;
    }

    // Regime C: M >= 3 -> L2-Slabbed Split-K BF16 TMA Pipeline (PDL-chained)!
    // For standalone hc_mix (!combine && HasInject), fuse inject_w as an extra TMA r-tile in k2
    // so we completely skip the redundant k1 DRAM sweep of input [4*H, M]!
    const bool fuse_inject_in_k2 = !combine && HasInject;
    const int slab_max           = compute_hc_l2_slab(hw, H, R, /*fp8_a8=*/false);
    for (int off = 0; off < M;) {
        const int sm            = std::min(slab_max, M - off);
        auto scope              = workspace.scope();
        const bool spark_dir128 = (hw.sm_count <= 64 && sm >= 513 && R >= 256);
        const bool use_128      = (sm >= 512 && R >= 512 && (R % 128 == 0) && hw.sm_count > 64);
        const int d_bt =
            (sm <= 32) ? 16 : ((sm <= 128) ? 32 : (use_128 ? 128 : 64));
        const int d_br = (sm <= 32) ? 32 : ((use_128 || spark_dir128) ? 128 : 64);
        const int sk   = choose_bf16_down_split_k(hw, sm, H, R, d_bt, d_br, 64);

        auto* norm_buf = combine ? reinterpret_cast<__nv_bfloat16*>(
                                       workspace
                                           .alloc_bytes(static_cast<std::size_t>(sm) * kStreams * H *
                                                            2U,
                                                        256)
                                           .data)
                                 : nullptr;
        auto* partials = (sk > 1)
                             ? reinterpret_cast<float*>(
                                   workspace
                                       .alloc_bytes(static_cast<std::size_t>(sk) * sm * R *
                                                        sizeof(float),
                                                    256)
                                       .data)
                             : nullptr;
        auto* inj_partials = (fuse_inject_in_k2 && sk > 1)
                                 ? reinterpret_cast<float*>(
                                       workspace
                                           .alloc_bytes(static_cast<std::size_t>(sk) * sm *
                                                            kStreams * sizeof(float),
                                                        256)
                                           .data)
                                 : nullptr;
        auto* latent_buf = reinterpret_cast<__nv_bfloat16*>(
            workspace.alloc_bytes(static_cast<std::size_t>(sm) * R * 2U, 256).data);

        const auto* in_s  = static_cast<const __nv_bfloat16*>(input_or_res.data) +
                            static_cast<std::int64_t>(off) * kStreams * H;
        const auto* blk_s = block_output
                                ? (static_cast<const __nv_bfloat16*>(block_output->data) +
                                   static_cast<std::int64_t>(off) * H)
                                : nullptr;
        const auto* inj_s = (injection && injection->data)
                                ? (static_cast<const float*>(injection->data) +
                                   static_cast<std::int64_t>(off) * kStreams)
                                : nullptr;
        auto* upd_s       = updated_residual
                                ? (static_cast<__nv_bfloat16*>(updated_residual->data) +
                                   static_cast<std::int64_t>(off) * kStreams * H)
                                : nullptr;
        auto* x_s         = static_cast<__nv_bfloat16*>(x_out.data) +
                            static_cast<std::int64_t>(off) * H;
        auto* next_s = HasInject ? next_injection_out + static_cast<std::int64_t>(off) * kStreams : nullptr;
        const auto* gn_p  = next_norm_weight
                                ? static_cast<const __nv_bfloat16*>(next_norm_weight->data)
                                : nullptr;

        // Kernel 1: Combine + Norm + Inject (skipped completely for standalone hc_mix/hc_final!)
        if (combine) {
            const auto run_k1 = [&]<bool Un, bool InP>() {
                hc_bf16_k1_norm_inject_kernel<H, true, Un, InP, HasInject><<<sm, 256, 0, stream>>>(
                    in_s, blk_s, inj_s, gn_p, inject_w, upd_s, norm_buf, next_s, epsilon);
                CUDA_CHECK(cudaGetLastError());
            };
            if (unit) {
                if (in_place) { run_k1.template operator()<true, true>(); }
                else { run_k1.template operator()<true, false>(); }
            } else {
                if (in_place) { run_k1.template operator()<false, true>(); }
                else { run_k1.template operator()<false, false>(); }
            }
        }

        const auto* z_ptr = combine ? norm_buf : in_s;

        // Kernel 2: L2-Resident Split-K 2D TMA BF16 Down (+ fused inject_w tile when !combine && HasInject)
        {
            const auto launch_k2_impl = [&]<int BR, int BT, int WarpsR, int WarpsT, int Stages,
                                            int MinBlocks, bool FuseInj>() {
                constexpr int kOpA       = ((Stages * (BR + BT) * 64 * 2) + 127) / 128 * 128;
                constexpr int kSmem      = kOpA + 2 * Stages * static_cast<int>(sizeof(std::uint64_t));
                constexpr bool kTailHalf = ((R % BR) == (BR / 2)) && ((BR / 2) >= 16);
                constexpr bool kPackInj  = FuseInj && kTailHalf;
                constexpr auto kernel    = hc_bf16_k2_down_tma_splitk_kernel<
                    R, BR, BT, WarpsR, WarpsT, Stages, MinBlocks, FuseInj>;
                Bf16TmaDescs maps{
                    make_bf16_tma_2d(down_w, R, H * kStreams, kTailHalf ? (BR / 2) : BR, 64),
                    make_bf16_tma_2d(z_ptr, sm, H * kStreams, BT, 64),
                    {},
                };
                if constexpr (FuseInj) {
                    maps.inj_map =
                        make_bf16_tma_2d(inject_w, kStreams, H * kStreams, kPackInj ? 16 : BR, 64);
                }
                const int dyn_smem = common::prepare_shared<kSmem, kernel, true>(input_or_res.device_id);
                const int r_tiles  = (R + BR - 1) / BR + ((FuseInj && !kPackInj) ? 1 : 0);
                const int blocks   = sk * r_tiles * ((sm + BT - 1) / BT);
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(blocks), dim3((WarpsR * WarpsT + 1) * 32),
                     static_cast<std::size_t>(dyn_smem), stream},
                    kernel, maps, partials, (sk == 1 ? latent_buf : nullptr), inj_partials,
                    (FuseInj && sk == 1 ? next_s : nullptr), H * kStreams, sm, sk));
            };
            const auto launch_k2 = [&]<int BR, int BT, int WarpsR, int WarpsT, int Stages,
                                       int MinBlocks>() {
                if (fuse_inject_in_k2) {
                    launch_k2_impl.template operator()<BR, BT, WarpsR, WarpsT, Stages, MinBlocks, true>();
                } else {
                    launch_k2_impl.template operator()<BR, BT, WarpsR, WarpsT, Stages, MinBlocks, false>();
                }
            };
            if (sm <= 32) {
                launch_k2.template operator()<32, 16, 2, 1, 3, 2>();
            } else if (sm <= 128) {
                launch_k2.template operator()<64, 32, 2, 2, 3, 2>();
            } else if (use_128) {
                if constexpr (R % 128 == 0) {
                    launch_k2.template operator()<128, 128, 4, 2, 3, 1>();
                }
            } else if (spark_dir128) {
                // Predicated BR=128 BT=64 4-stage direct TMA on 48-SM Spark (matches v1 Direct128S4).
                launch_k2.template operator()<128, 64, 4, 2, 4, 1>();
            } else if (hw.sm_count <= 64 && sm >= 321) {
                // Deep 5-stage direct TMA pipeline hides LPDDR5X DRAM latency on 48-SM Spark.
                launch_k2.template operator()<64, 64, 2, 4, 5, 1>();
            } else {
                launch_k2.template operator()<64, 64, 2, 4, 3, 2>();
            }
        }

        if (sk > 1) {
            if (fuse_inject_in_k2) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(sm), dim3(256), 0, stream}, hc_bf16_k2b_reduce_silu_kernel<R, true>,
                    partials, latent_buf, inj_partials, next_s, sm, sk));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(sm), dim3(256), 0, stream}, hc_bf16_k2b_reduce_silu_kernel<R, false>,
                    partials, latent_buf, static_cast<const float*>(nullptr),
                    static_cast<float*>(nullptr), sm, sk));
            }
        }

        // Kernel 3: 4D Striped TMA BF16 Up + FoldStreams Mix -> x_s [H, sm]
        {
            const auto launch_k3 = [&]<int kF, int kBT, int WarpsT, int MinBlocks>() {
                constexpr int kBR   = kF * kStreams;
                constexpr int kOpA  = ((2 * (kBR + kBT) * 64 * 2) + 127) / 128 * 128;
                constexpr int kSmem = kOpA + 4 * static_cast<int>(sizeof(std::uint64_t));
                constexpr auto kernel =
                    hc_bf16_k3_up_tma_folded_kernel<H, R, kF, kBT, WarpsT, MinBlocks>;
                const Bf16TmaDescs maps{
                    make_bf16_striped_up_tma_4d(up_w, H, R, kF, 64),
                    make_bf16_tma_2d(latent_buf, sm, R, kBT, 64),
                    {},
                };
                const int dyn_smem = common::prepare_shared<kSmem, kernel, true>(input_or_res.device_id);
                const int blocks   = (H / kF) * ((sm + kBT - 1) / kBT);
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(blocks), dim3((kStreams * WarpsT + 1) * 32),
                     static_cast<std::size_t>(dyn_smem), stream},
                    kernel, maps, z_ptr, x_s, sm));
            };
            if (sm <= 32) {
                launch_k3.template operator()<16, 16, 1, 2>();
            } else if (sm <= 128) {
                launch_k3.template operator()<32, 32, 1, 2>();
            } else {
                launch_k3.template operator()<32, 64, 2, 2>();
            }
        }
        off += sm;
    }
}

} // namespace

bool is_bf16_fast_hc(const common::HcMixWeightView& w, std::int32_t H, std::int32_t R) noexcept {
    if (w.down.qtype != QType::BF16 || w.up.qtype != QType::BF16 ||
        (w.inject && w.inject->qtype != QType::BF16)) {
        return false;
    }
    return (H == 2048 && R == 256) || (H == 2560 && R == 320) || (H == 5120 && R == 640);
}

std::size_t hc_bf16_workspace_bytes(bool combine, bool has_inject, std::int32_t H, std::int32_t R,
                                    std::int32_t /*min_m*/, std::int32_t max_m, HcMixOptions /*opts*/,
                                    const common::ChipHardwareProfile& hw) {
    if (max_m <= 0) { return 0; }
    std::size_t peak = 0;

    // Regime A peak
    {
        const std::size_t m = static_cast<std::size_t>(std::min(max_m, kRegimeAMaxM));
        std::size_t bytes =
            common::align_up<256U>(m * kStreams * (static_cast<std::size_t>(R) + (has_inject ? kStreams : 0)) * 4U);
        if (combine) { bytes += common::align_up<256U>(m * kStreams * 4U); }
        peak = std::max(peak, bytes);
    }
    // Regime C peak (M >= 5)
    if (max_m >= kTmaCrossover) {
        const int slab_max  = compute_hc_l2_slab(hw, H, R, false);
        const auto check_sm = [&](int sm) {
            if (sm < kTmaCrossover) { return; }
            const bool spark_dir128 = (hw.sm_count <= 64 && sm >= 513 && R >= 256);
            const bool use_128      = (sm >= 512 && R >= 512 && (R % 128 == 0) && hw.sm_count > 64);
            const int d_bt          = (sm <= 32) ? 16 : ((sm <= 128) ? 32 : (use_128 ? 128 : 64));
            const int d_br          = (sm <= 32) ? 32 : ((use_128 || spark_dir128) ? 128 : 64);
            const int sk            = choose_bf16_down_split_k(hw, sm, H, R, d_bt, d_br, 64);
            std::size_t b           = common::align_up<256U>(static_cast<std::size_t>(sm) * R * 2U);
            if (sk > 1) {
                b += common::align_up<256U>(static_cast<std::size_t>(sk) * sm * R * 4U);
                if (!combine && has_inject) {
                    b += common::align_up<256U>(static_cast<std::size_t>(sk) * sm * kStreams * 4U);
                }
            }
            if (combine) {
                b += common::align_up<256U>(static_cast<std::size_t>(sm) * kStreams * H * 2U);
            }
            peak = std::max(peak, b);
        };
        const int hi = std::min(max_m, slab_max);
        check_sm(hi);
        for (int bnd : {32, 64, 128, 256, 320, 384, 512, 1024, 2048, 4096}) {
            if (bnd <= hi) { check_sm(bnd); }
        }
    }
    return peak;
}

void launch_hc_bf16(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                    const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                    const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                    Tensor* updated_residual, Tensor& x_out, float* next_injection_out,
                    const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                    const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const auto launch = [&]<int H, int R, bool HasInject>() {
        launch_bf16_shape<H, R, HasInject>(combine, input_or_res, block_output, injection,
                                              next_norm_weight, epsilon, weights, workspace,
                                              updated_residual, x_out, next_injection_out, v, opts,
                                              hw, stream);
    };
    const auto dispatch = [&]<int H, int R>() {
        if (weights.inject) { launch.template operator()<H, R, true>(); }
        else { launch.template operator()<H, R, false>(); }
    };
    if (v.hidden_size == 2048 && v.bottleneck == 256) {
        dispatch.template operator()<2048, 256>();
    } else if (v.hidden_size == 2560 && v.bottleneck == 320) {
        dispatch.template operator()<2560, 320>();
    } else if (v.hidden_size == 5120 && v.bottleneck == 640) {
        dispatch.template operator()<5120, 640>();
    } else {
        throw std::logic_error("launch_hc_bf16 called with unsupported geometry");
    }
}

} // namespace ninfer::ops::sm12x::residual::hc
