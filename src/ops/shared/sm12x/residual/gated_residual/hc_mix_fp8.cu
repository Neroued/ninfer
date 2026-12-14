#include "shared/sm12x/residual/gated_residual/hc_common.cuh"
#include "shared/sm12x/residual/gated_residual/launch.h"

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::residual::hc {
namespace {

constexpr int kRegimeAMaxM  = 2;
constexpr int kA8CrossoverM = 3;

__device__ __forceinline__ __nv_bfloat16 hc_normalize_scalar(__nv_bfloat16 val, __nv_bfloat16 gain,
                                                             float inv) {
    return __float2bfloat16_rn(__bfloat162float(val) * inv * (1.0F + __bfloat162float(gain)));
}

template <bool Unit>
__device__ __forceinline__ __nv_bfloat16 hc_update_scalar(__nv_bfloat16 res, __nv_bfloat16 blk,
                                                          float coeff) {
    const float r = __bfloat162float(res);
    const float b = __bfloat162float(blk);
    return __float2bfloat16_rn(Unit ? (r + b) : fmaf(coeff, b, r));
}

inline int choose_down_split_k(const common::ChipHardwareProfile& hw, int sm, int H, int R, int BT,
                               int BR, int BK) noexcept {
    const int k_tiles    = (H * kStreams) / BK;
    const int base_tiles = (R / BR) * ((sm + BT - 1) / BT);
    const int target_sk  = std::max(1, (hw.sm_count * 2 + base_tiles - 1) / std::max(base_tiles, 1));
    const int max_sk_k   = std::max(1, k_tiles / 2);
    const std::size_t bytes_per_sk = static_cast<std::size_t>(sm) * static_cast<std::size_t>(R) * 4U;
    const int max_sk_l2 =
        std::max(1, static_cast<int>((hw.l2_bytes / 4U) / std::max<std::size_t>(bytes_per_sk, 1U)));
    const int sk_cap = (sm <= 32) ? 16 : 32;
    int sk           = std::min({target_sk, max_sk_k, max_sk_l2, sk_cap});
    while (sk > 1 && (k_tiles % sk) != 0) { --sk; }
    return sk;
}

// ============================================================================
// REGIME A (M = 1..4): 2-Kernel PDL Bandwidth-Limit Pipeline
//   Zero normalized HBM buffer, zero latent HBM buffer, zero finish_down kernel.
// ============================================================================

struct VecDownArgs {
    const __nv_bfloat16* input;
    const __nv_bfloat16* block;
    const float* injection;
    const __nv_bfloat16* norm_weight;
    __nv_bfloat16* updated;
    const std::uint8_t* down_codes;
    const void* inject_weight;
    float* partials; // [M, 4, R + (HasInject ? 4 : 0)]
    float* inverses; // [M, 4]
    int M;
    float epsilon;
    bool pdl_wait;
};

template <int H, int R, int MCap, bool Combine, bool Unit, bool InPlace, bool InjectFp8, bool HasInject>
__global__ __launch_bounds__(256) void hc_fp8_k1_down_vec(const __grid_constant__ VecDownArgs a) {
    constexpr int kK         = H * kStreams;
    constexpr int kStride    = R + (HasInject ? kStreams : 0);
    constexpr int kTotalRows = R + (HasInject ? kStreams : 0);
    constexpr int kItersW    = H / 512;
    constexpr int kPreload   = kItersW < 4 ? kItersW : 4;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int s     = static_cast<int>(blockIdx.x) & 3;
    const int group = static_cast<int>(blockIdx.x) >> 2;
    const int row   = group * 8 + warp;

    if (tid == 0) { pdl::trigger_dependents(); }

    uint4 w_pre[kPreload]{};
    if (row < R) {
        const std::uint8_t* w_row =
            a.down_codes + static_cast<std::int64_t>(row) * kK + static_cast<std::int64_t>(s) * H;
#pragma unroll
        for (int it = 0; it < kPreload; ++it) {
            w_pre[it] = common::load_ldg<uint4>(w_row + (it * 32 + lane) * 16);
        }
    } else if constexpr (HasInject) {
        if (row < kTotalRows) {
            const int inj_row = row - R;
            if constexpr (InjectFp8) {
                const auto* w_row = static_cast<const std::uint8_t*>(a.inject_weight) +
                                    static_cast<std::int64_t>(inj_row) * kK +
                                    static_cast<std::int64_t>(s) * H;
#pragma unroll
                for (int it = 0; it < kPreload; ++it) {
                    w_pre[it] = common::load_ldg<uint4>(w_row + (it * 32 + lane) * 16);
                }
            } else {
                const auto* w_row = static_cast<const __nv_bfloat16*>(a.inject_weight) +
                                    static_cast<std::int64_t>(inj_row) * kK +
                                    static_cast<std::int64_t>(s) * H;
#pragma unroll
                for (int it = 0; it < kPreload; ++it) {
                    w_pre[it] = common::load_ldg<uint4>(w_row + (it * 32 + lane) * 8);
                }
            }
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

    float acc[MCap]{};
    if (row < R) {
        const std::uint8_t* w_row =
            a.down_codes + static_cast<std::int64_t>(row) * kK + static_cast<std::int64_t>(s) * H;
#pragma unroll
        for (int it = 0; it < kItersW; ++it) {
            const uint4 bytes = (it < kPreload)
                                    ? w_pre[it]
                                    : common::load_ldg<uint4>(w_row + (it * 32 + lane) * 16);
            const unsigned words[4]{bytes.x, bytes.y, bytes.z, bytes.w};
            float2 wf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wf[i] = common::fp8_code2_to_float2(
                    static_cast<std::uint16_t>(words[i >> 1] >> ((i & 1) * 16)));
            }
            const int k0 = (it * 32 + lane) * 16;
#pragma unroll
            for (int m = 0; m < MCap; ++m) {
                if (m < a.M) {
                    const uint4 z0 = common::load_vec<uint4>(&z_smem[m][k0]);
                    const uint4 z1 = common::load_vec<uint4>(&z_smem[m][k0 + 8]);
                    const auto zp0 = common::load_vec<common::Bf16x8Pack>(&z0);
                    const auto zp1 = common::load_vec<common::Bf16x8Pack>(&z1);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 v0 = __bfloat1622float2(zp0.pair[p]);
                        const float2 v1 = __bfloat1622float2(zp1.pair[p]);
                        acc[m] = fmaf(wf[p].x, v0.x, fmaf(wf[p].y, v0.y, acc[m]));
                        acc[m] = fmaf(wf[p + 4].x, v1.x, fmaf(wf[p + 4].y, v1.y, acc[m]));
                    }
                }
            }
        }
    } else {
        const int inj_row = row - R;
        if constexpr (InjectFp8) {
            const auto* w_row = static_cast<const std::uint8_t*>(a.inject_weight) +
                                static_cast<std::int64_t>(inj_row) * kK +
                                static_cast<std::int64_t>(s) * H;
#pragma unroll
            for (int it = 0; it < kItersW; ++it) {
                const uint4 bytes = (it < kPreload)
                                        ? w_pre[it]
                                        : common::load_ldg<uint4>(w_row + (it * 32 + lane) * 16);
                const unsigned words[4]{bytes.x, bytes.y, bytes.z, bytes.w};
                float2 wf[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    wf[i] = common::fp8_code2_to_float2(
                        static_cast<std::uint16_t>(words[i >> 1] >> ((i & 1) * 16)));
                }
                const int k0 = (it * 32 + lane) * 16;
#pragma unroll
                for (int m = 0; m < MCap; ++m) {
                    if (m < a.M) {
                        const uint4 z0 = common::load_vec<uint4>(&z_smem[m][k0]);
                        const uint4 z1 = common::load_vec<uint4>(&z_smem[m][k0 + 8]);
                        const auto zp0 = common::load_vec<common::Bf16x8Pack>(&z0);
                        const auto zp1 = common::load_vec<common::Bf16x8Pack>(&z1);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 v0 = __bfloat1622float2(zp0.pair[p]);
                            const float2 v1 = __bfloat1622float2(zp1.pair[p]);
                            acc[m] = fmaf(wf[p].x, v0.x, fmaf(wf[p].y, v0.y, acc[m]));
                            acc[m] = fmaf(wf[p + 4].x, v1.x, fmaf(wf[p + 4].y, v1.y, acc[m]));
                        }
                    }
                }
            }
        } else {
            const auto* w_row = static_cast<const __nv_bfloat16*>(a.inject_weight) +
                                static_cast<std::int64_t>(inj_row) * kK +
                                static_cast<std::int64_t>(s) * H;
            constexpr int kBf16Iters = H / 256;
            for (int it = 0; it < kBf16Iters; ++it) {
                const int k0   = (it * 32 + lane) * 8;
                const uint4 wb = (it < kPreload) ? w_pre[it] : common::load_ldg<uint4>(w_row + k0);
                const auto wp  = common::load_vec<common::Bf16x8Pack>(&wb);
                float2 wf[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) { wf[p] = __bfloat1622float2(wp.pair[p]); }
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


// Zero-SMEM 4*M-CTA combine+RMSNorm writing 40..160 KiB L2-hot norm_buf for H>=4096 M<=4!
// Each thread holds 1 uint4 (8 BF16) in registers across reduction (H/8 = 640 threads for H=5120).
template <int H, bool Unit, bool InPlace>
__global__ __launch_bounds__(H / 8) void hc_fp8_small_norm_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ block_output,
    const float* __restrict__ prev_injection, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ updated, __nv_bfloat16* __restrict__ norm_buf, float epsilon,
    bool pdl_wait) {
    constexpr int kThreads = H / 8;
    constexpr int kWarps   = kThreads / 32;
    static_assert(H % 256 == 0 && kThreads <= 1024);

    const int tid     = static_cast<int>(threadIdx.x);
    const int row_idx = static_cast<int>(blockIdx.x);
    const int m       = row_idx >> 2;
    const int s       = row_idx & 3;

    const auto* w_ptr = reinterpret_cast<const uint4*>(norm_weight) + static_cast<std::int64_t>(s) * kThreads;
    const uint4 wbits = common::load_ldg<uint4>(w_ptr + tid);

    if (pdl_wait) { pdl::wait_for_dependencies(); }

    const auto* in_ptr  = reinterpret_cast<const uint4*>(input) + static_cast<std::int64_t>(row_idx) * kThreads;
    const auto* blk_ptr = reinterpret_cast<const uint4*>(block_output) + static_cast<std::int64_t>(m) * kThreads;
    auto* upd_ptr       = reinterpret_cast<uint4*>(updated) + static_cast<std::int64_t>(row_idx) * kThreads;
    auto* nrm_ptr       = reinterpret_cast<uint4*>(norm_buf) + static_cast<std::int64_t>(row_idx) * kThreads;
    const float coeff   = Unit ? 1.0F : prev_injection[row_idx];

    __shared__ float sums[kWarps];
    __shared__ float inv_s;

    const uint4 rbits = in_ptr[tid];
    auto pack         = common::load_vec<common::Bf16x8Pack>(&rbits);
    const uint4 bbits = blk_ptr[tid];
    const auto bpack  = common::load_vec<common::Bf16x8Pack>(&bbits);
    float ss          = 0.0F;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        pack.pair[p]   = hc_update_pair<Unit>(pack.pair[p], bpack.pair[p], coeff);
        const float2 x = __bfloat1622float2(pack.pair[p]);
        ss             = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
    }
    upd_ptr[tid] = common::load_vec<uint4>(&pack);

    ss = common::block_reduce_sum<kThreads>(ss, sums);
    if (tid == 0) {
        inv_s = rsqrtf(ss * (1.0F / H) + epsilon);
        pdl::trigger_dependents();
    }
    __syncthreads();

    const float inv  = inv_s;
    const auto wpack = common::load_vec<common::Bf16x8Pack>(&wbits);
    common::Bf16x8Pack out;
#pragma unroll
    for (int p = 0; p < 4; ++p) { out.pair[p] = hc_normalize_pair(pack.pair[p], wpack.pair[p], inv); }
    store_uint4_retained(nrm_ptr + tid, common::load_vec<uint4>(&out));
}

// Zero-SMEM, 128-thread (4 rows/CTA), 644-CTA FP8 down_vec for H>=4096 M<=4!
template <int H, int R, int MCap, bool InjectFp8, bool HasInject>
__global__ __launch_bounds__(128, 4) void hc_fp8_k1_down_vec_nosmem(
    const __nv_bfloat16* __restrict__ norm_buf, const std::uint8_t* __restrict__ down_codes,
    const void* __restrict__ inject_weight, float* __restrict__ partials, int M, bool pdl_wait) {
    constexpr int kK         = H * kStreams;
    constexpr int kStride    = R + (HasInject ? kStreams : 0);
    constexpr int kTotalRows = R + (HasInject ? kStreams : 0);
    constexpr int kItersW    = H / 512;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int s     = static_cast<int>(blockIdx.x) & 3;
    const int group = static_cast<int>(blockIdx.x) >> 2;
    const int row   = group * 4 + warp;

    if (tid == 0) { pdl::trigger_dependents(); }
    if (row >= kTotalRows) { return; }

    uint4 cur_w = make_uint4(0U, 0U, 0U, 0U);
    if (row < R) {
        const std::uint8_t* w_row =
            down_codes + static_cast<std::int64_t>(row) * kK + static_cast<std::int64_t>(s) * H;
        cur_w = common::load_ldg<uint4>(w_row + lane * 16);
    } else if constexpr (HasInject) {
        const int inj_row = row - R;
        if constexpr (InjectFp8) {
            const auto* w_row = static_cast<const std::uint8_t*>(inject_weight) +
                                static_cast<std::int64_t>(inj_row) * kK +
                                static_cast<std::int64_t>(s) * H;
            cur_w = common::load_ldg<uint4>(w_row + lane * 16);
        } else {
            const auto* w_row = static_cast<const __nv_bfloat16*>(inject_weight) +
                                static_cast<std::int64_t>(inj_row) * kK +
                                static_cast<std::int64_t>(s) * H;
            cur_w = common::load_ldg<uint4>(w_row + lane * 8);
        }
    }

    if (pdl_wait) { pdl::wait_for_dependencies(); }

    float acc[MCap]{};
    if (row < R) {
        const std::uint8_t* w_row =
            down_codes + static_cast<std::int64_t>(row) * kK + static_cast<std::int64_t>(s) * H;
#pragma unroll 1
        for (int it = 0; it < kItersW; ++it) {
            const uint4 bytes = cur_w;
            if (it + 1 < kItersW) {
                cur_w = common::load_ldg<uint4>(w_row + ((it + 1) * 32 + lane) * 16);
            }
            const unsigned words[4]{bytes.x, bytes.y, bytes.z, bytes.w};
            float2 wf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wf[i] = common::fp8_code2_to_float2(
                    static_cast<std::uint16_t>(words[i >> 1] >> ((i & 1) * 16)));
            }
            const int k0 = (it * 32 + lane) * 16;
#pragma unroll
            for (int m = 0; m < MCap; ++m) {
                if (m < M) {
                    const __nv_bfloat16* zp =
                        norm_buf + (static_cast<std::int64_t>(m) * kStreams + s) * H + k0;
                    const uint4 z0 = common::load_ldg<uint4>(zp);
                    const uint4 z1 = common::load_ldg<uint4>(zp + 8);
                    const auto zp0 = common::load_vec<common::Bf16x8Pack>(&z0);
                    const auto zp1 = common::load_vec<common::Bf16x8Pack>(&z1);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 v0 = __bfloat1622float2(zp0.pair[p]);
                        const float2 v1 = __bfloat1622float2(zp1.pair[p]);
                        acc[m] = fmaf(wf[p].x, v0.x, fmaf(wf[p].y, v0.y, acc[m]));
                        acc[m] = fmaf(wf[p + 4].x, v1.x, fmaf(wf[p + 4].y, v1.y, acc[m]));
                    }
                }
            }
        }
    } else {
        const int inj_row = row - R;
        if constexpr (InjectFp8) {
            const auto* w_row = static_cast<const std::uint8_t*>(inject_weight) +
                                static_cast<std::int64_t>(inj_row) * kK +
                                static_cast<std::int64_t>(s) * H;
#pragma unroll 1
            for (int it = 0; it < kItersW; ++it) {
                const uint4 bytes = cur_w;
                if (it + 1 < kItersW) {
                    cur_w = common::load_ldg<uint4>(w_row + ((it + 1) * 32 + lane) * 16);
                }
                const unsigned words[4]{bytes.x, bytes.y, bytes.z, bytes.w};
                float2 wf[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    wf[i] = common::fp8_code2_to_float2(
                        static_cast<std::uint16_t>(words[i >> 1] >> ((i & 1) * 16)));
                }
                const int k0 = (it * 32 + lane) * 16;
#pragma unroll
                for (int m = 0; m < MCap; ++m) {
                    if (m < M) {
                        const __nv_bfloat16* zp =
                            norm_buf + (static_cast<std::int64_t>(m) * kStreams + s) * H + k0;
                        const uint4 z0 = common::load_ldg<uint4>(zp);
                        const uint4 z1 = common::load_ldg<uint4>(zp + 8);
                        const auto zp0 = common::load_vec<common::Bf16x8Pack>(&z0);
                        const auto zp1 = common::load_vec<common::Bf16x8Pack>(&z1);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 v0 = __bfloat1622float2(zp0.pair[p]);
                            const float2 v1 = __bfloat1622float2(zp1.pair[p]);
                            acc[m] = fmaf(wf[p].x, v0.x, fmaf(wf[p].y, v0.y, acc[m]));
                            acc[m] = fmaf(wf[p + 4].x, v1.x, fmaf(wf[p + 4].y, v1.y, acc[m]));
                        }
                    }
                }
            }
        } else {
            const auto* w_row = static_cast<const __nv_bfloat16*>(inject_weight) +
                                static_cast<std::int64_t>(inj_row) * kK +
                                static_cast<std::int64_t>(s) * H;
            constexpr int kBf16Iters = H / 256;
#pragma unroll 1
            for (int it = 0; it < kBf16Iters; ++it) {
                const uint4 wb = cur_w;
                if (it + 1 < kBf16Iters) {
                    cur_w = common::load_ldg<uint4>(w_row + ((it + 1) * 32 + lane) * 8);
                }
                const int k0  = (it * 32 + lane) * 8;
                const auto wp = common::load_vec<common::Bf16x8Pack>(&wb);
                float2 wf[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) { wf[p] = __bfloat1622float2(wp.pair[p]); }
#pragma unroll
                for (int m = 0; m < MCap; ++m) {
                    if (m < M) {
                        const __nv_bfloat16* zp =
                            norm_buf + (static_cast<std::int64_t>(m) * kStreams + s) * H + k0;
                        const uint4 zb = common::load_ldg<uint4>(zp);
                        const auto zp0 = common::load_vec<common::Bf16x8Pack>(&zb);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 v = __bfloat1622float2(zp0.pair[p]);
                            acc[m]         = fmaf(wf[p].x, v.x, fmaf(wf[p].y, v.y, acc[m]));
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MCap; ++m) {
        if (m < M) {
            const float sum = common::warp_reduce_sum(acc[m]);
            if (lane == 0) {
                partials[(static_cast<std::int64_t>(m) * kStreams + s) * kStride + row] = sum;
            }
        }
    }
}

struct VecUpArgs {
    const float* partials;
    const __nv_bfloat16* down_scales;
    const __nv_bfloat16* inject_scales;
    const std::uint8_t* up_codes;
    const __nv_bfloat16* up_scales;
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

template <int H, int R, int MCap, bool Combine, bool Unit, bool InPlace, bool InjectFp8, bool HasInject>
__global__ __launch_bounds__(256) void hc_fp8_k2_reduce_up_vec(const __grid_constant__ VecUpArgs a) {
    constexpr int kStride    = R + (HasInject ? kStreams : 0);
    constexpr int kU2PerLane = R / 64;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int stream  = lane >> 3;
    const int chunk   = lane & 7;
    const int feature = static_cast<int>(blockIdx.x) * 8 + warp;
    const int w_idx   = stream * H + feature;

    const std::uint8_t* row_w = a.up_codes + static_cast<std::int64_t>(w_idx) * R + chunk * 8;
    uint2 cur_w               = common::load_ldg<uint2>(row_w);
    const float up_sc = (chunk == 0) ? __bfloat162float(a.up_scales[w_idx]) : 0.0F;
    const __nv_bfloat16 gain_v =
        (Combine && chunk == 0) ? a.norm_weight[w_idx] : __float2bfloat16_rn(0.0F);

    __shared__ __align__(16) float latent[MCap][R];

    pdl::wait_for_dependencies();

    for (int m = 0; m < a.M; ++m) {
        const float* pbase = a.partials + static_cast<std::int64_t>(m) * 4 * kStride;
        for (int r = tid; r < R; r += 256) {
            const float sum = pbase[r] + pbase[kStride + r] + pbase[2 * kStride + r] +
                              pbase[3 * kStride + r];
            latent[m][r] = common::silu(sum * __bfloat162float(a.down_scales[r]) * 0.25F);
        }
        if (HasInject && blockIdx.x == 0 && tid < kStreams) {
            const int r     = R + tid;
            const float sum = pbase[r] + pbase[kStride + r] + pbase[2 * kStride + r] +
                              pbase[3 * kStride + r];
            const float sc = InjectFp8 ? __bfloat162float(a.inject_scales[tid]) : 1.0F;
            a.next_injection[m * kStreams + tid] = 2.0F * common::sigmoid(sum * sc * 0.25F);
        }
    }
    __syncthreads();

    float acc0[MCap]{};
    float acc1[MCap]{};
#pragma unroll 1
    for (int c = 0; c < kU2PerLane; ++c) {
        const uint2 wb = cur_w;
        if (c + 1 < kU2PerLane) { cur_w = common::load_ldg<uint2>(row_w + (c + 1) * 64); }
        const unsigned lo = wb.x;
        const unsigned hi = wb.y;
        const float2 f0   = common::fp8_code2_to_float2(static_cast<std::uint16_t>(lo));
        const float2 f1   = common::fp8_code2_to_float2(static_cast<std::uint16_t>(lo >> 16));
        const float2 f2   = common::fp8_code2_to_float2(static_cast<std::uint16_t>(hi));
        const float2 f3   = common::fp8_code2_to_float2(static_cast<std::uint16_t>(hi >> 16));
        const int r_off   = c * 64 + chunk * 8;
#pragma unroll
        for (int m = 0; m < MCap; ++m) {
            if (m < a.M) {
                const float* lp = &latent[m][r_off];
                const float2 u0 = common::load_vec<float2>(lp);
                const float2 u1 = common::load_vec<float2>(lp + 2);
                const float2 u2 = common::load_vec<float2>(lp + 4);
                const float2 u3 = common::load_vec<float2>(lp + 6);
                acc0[m] = fmaf(f0.x, u0.x, fmaf(f1.x, u1.x, fmaf(f2.x, u2.x, fmaf(f3.x, u3.x, acc0[m]))));
                acc1[m] = fmaf(f0.y, u0.y, fmaf(f1.y, u1.y, fmaf(f2.y, u2.y, fmaf(f3.y, u3.y, acc1[m]))));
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
                    val               = hc_update_scalar<Unit>(
                        val, a.block[static_cast<std::int64_t>(m) * H + feature], coeff);
                    a.updated[z_off] = val;
                }
                val = hc_normalize_scalar(val, gain_v, a.inverses[m * kStreams + stream]);
            }
            contrib = common::sigmoid(dot * up_sc) * __bfloat162float(val);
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
// REGIME B (A16Only for M >= 5): 3-Kernel A16 On-Demand Norm Pipeline
// ============================================================================

template <bool Unit, bool InPlace>
__global__ __launch_bounds__(256) void hc_combine_inverses_kernel(
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ block_output,
    const float* __restrict__ injection, __nv_bfloat16* __restrict__ updated,
    float* __restrict__ inverses, int H, int M, float epsilon) {
    const int tid           = static_cast<int>(threadIdx.x);
    const int vecs          = H / 8;
    const std::int64_t rows = static_cast<std::int64_t>(M) * kStreams;
    __shared__ float sums[8];
    for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::int64_t m = row / kStreams;
        const float coeff    = Unit ? 1.0F : injection[row];
        const auto* in_ptr   = reinterpret_cast<const uint4*>(residual) + row * vecs;
        const auto* blk_ptr  = reinterpret_cast<const uint4*>(block_output) + m * vecs;
        auto* out_ptr        = reinterpret_cast<uint4*>(updated) + row * vecs;
        float ss             = 0.0F;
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
            if constexpr (InPlace) {
                out_ptr[v] = packed;
            } else {
                store_uint4_retained(out_ptr + v, packed);
            }
        }
        ss = common::block_reduce_sum<256>(ss, sums);
        if (tid == 0) { inverses[row] = rsqrtf(ss / static_cast<float>(H) + epsilon); }
        __syncthreads();
    }
}

template <int H, int R, int Parts, int MT, bool Combine, bool InjectFp8, bool HasInject>
__global__ __launch_bounds__(128, 3) void hc_fp8_down_a16_ondemand_kernel(
    const __nv_bfloat16* __restrict__ res_or_norm, const __nv_bfloat16* __restrict__ gain,
    const float* __restrict__ inverses, const std::uint8_t* __restrict__ down_codes,
    const void* __restrict__ inject_weight, float* __restrict__ partials, int M) {
    constexpr int kTotal   = H * kStreams;
    constexpr int kRows    = 16;
    constexpr int kWarps   = 4;
    constexpr int kSegment = kTotal / Parts;
    constexpr int kStride  = R + (HasInject ? kStreams : 0);
    static_assert(kTotal % (Parts * kWarps * 16) == 0 && R % kRows == 0 && MT % 8 == 0);

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid == 0) { pdl::trigger_dependents(); }

    const int row     = static_cast<int>(blockIdx.x) * kRows + (lane >> 2);
    const bool inject = HasInject && (static_cast<int>(blockIdx.x) == R / kRows);
    const int token0  = static_cast<int>(blockIdx.y) * MT;
    const int token   = token0 + (lane >> 2);
    const int first   = static_cast<int>(blockIdx.z) * kSegment + warp * 16 + (lane & 3) * 2;

    float acc[MT / 8][4]{};
#pragma unroll 2
    for (int step = 0; step < kSegment / (kWarps * 16); ++step) {
        const int k      = first + step * kWarps * 16;
        const int stream = k / H;

        unsigned a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
        if (inject) {
            const int s_row = lane >> 2;
            if (s_row < kStreams) {
                if constexpr (InjectFp8) {
                    const auto* w = static_cast<const std::uint8_t*>(inject_weight) +
                                    static_cast<std::int64_t>(s_row) * kTotal + k;
                    a0 = common::fp8_e4m3x2_to_bf16x2_bits(common::load_ldg<std::uint16_t>(w));
                    a2 = common::fp8_e4m3x2_to_bf16x2_bits(common::load_ldg<std::uint16_t>(w + 8));
                } else {
                    const auto* w = static_cast<const __nv_bfloat16*>(inject_weight) +
                                    static_cast<std::int64_t>(s_row) * kTotal + k;
                    a0 = common::load_ldg<unsigned>(w);
                    a2 = common::load_ldg<unsigned>(w + 8);
                }
            }
        } else {
            const auto load_c = [&](int r, int i) {
                return common::fp8_e4m3x2_to_bf16x2_bits(common::load_ldg<std::uint16_t>(
                    down_codes + static_cast<std::int64_t>(r) * kTotal + i));
            };
            a0 = load_c(row, k);
            a1 = load_c(row + 8, k);
            a2 = load_c(row, k + 8);
            a3 = load_c(row + 8, k + 8);
        }

        __nv_bfloat162 g0{}, g1{};
        if constexpr (Combine) {
            g0 = common::load_ldg<__nv_bfloat162>(gain + k);
            g1 = common::load_ldg<__nv_bfloat162>(gain + k + 8);
        }

#pragma unroll
        for (int tile = 0; tile < MT / 8; ++tile) {
            const int t = token + tile * 8;
            unsigned b0 = 0U, b1 = 0U;
            if (t < M) {
                const auto* xp = res_or_norm + static_cast<std::int64_t>(t) * kTotal + k;
                if constexpr (Combine) {
                    const float inv = inverses[static_cast<std::int64_t>(t) * kStreams + stream];
                    const auto p0   = hc_normalize_pair(common::load_ldg<__nv_bfloat162>(xp), g0, inv);
                    const auto p1   = hc_normalize_pair(common::load_ldg<__nv_bfloat162>(xp + 8), g1, inv);
                    b0              = *reinterpret_cast<const unsigned*>(&p0);
                    b1              = *reinterpret_cast<const unsigned*>(&p1);
                } else {
                    b0 = common::load_ldg<unsigned>(xp);
                    b1 = common::load_ldg<unsigned>(xp + 8);
                }
            }
            auto& c = acc[tile];
            common::mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
        }
    }

    __shared__ float4 sums[kWarps][MT / 8][32];
#pragma unroll
    for (int tile = 0; tile < MT / 8; ++tile) {
        const auto& c          = acc[tile];
        sums[warp][tile][lane] = make_float4(c[0], c[1], c[2], c[3]);
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int tile = 0; tile < MT / 8; ++tile) {
            float4 out = sums[0][tile][lane];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                const float4 v = sums[w][tile][lane];
                out.x += v.x;
                out.y += v.y;
                out.z += v.z;
                out.w += v.w;
            }
            const int t           = token0 + tile * 8 + 2 * (lane & 3);
            const std::int64_t b0 = (static_cast<std::int64_t>(blockIdx.z) * M + t) * kStride + row;
            if ((!inject || (lane >> 2) < kStreams) && t < M) {
                partials[b0] = out.x;
                if (!inject) { partials[b0 + 8] = out.z; }
            }
            if ((!inject || (lane >> 2) < kStreams) && (t + 1) < M) {
                partials[b0 + kStride] = out.y;
                if (!inject) { partials[b0 + kStride + 8] = out.w; }
            }
        }
    }
}

template <int H, int R, int Parts, int MT, bool Combine, bool InjectFp8, bool HasInject>
__global__ __launch_bounds__(128, 3) void hc_fp8_up_a16_folded_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ inject_scales, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, const __nv_bfloat16* __restrict__ res_or_norm,
    const __nv_bfloat16* __restrict__ gain, const float* __restrict__ inverses,
    __nv_bfloat16* __restrict__ x_out, float* __restrict__ next_injection, int M) {
    constexpr int kStride = R + (HasInject ? kStreams : 0);
    constexpr int kF      = 16;
    static_assert(MT == 16 && R % 16 == 0);

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d0     = static_cast<int>(blockIdx.x) * kF;
    const int token0 = static_cast<int>(blockIdx.y) * MT;
    const int s      = warp;

    if (lane < 16) {
        common::prefetch_l2(up_codes, static_cast<std::size_t>(H) * kStreams * R,
                            static_cast<std::size_t>(s * H + d0 + lane) * R);
    }

    __shared__ __align__(16) __nv_bfloat16 latent[MT][R + 8];
    __shared__ float contrib[kStreams][kF][MT];

    pdl::wait_for_dependencies();

    const int total_lat = MT * R;
    for (int idx = tid; idx < total_lat; idx += 128) {
        const int lt     = idx / R;
        const int r      = idx % R;
        const int t      = token0 + lt;
        __nv_bfloat16 lv = __float2bfloat16_rn(0.0F);
        if (t < M) {
            float sum = 0.0F;
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                sum += partials[(static_cast<std::int64_t>(p) * M + t) * kStride + r];
            }
            lv = __float2bfloat16_rn(common::silu(sum * __bfloat162float(down_scales[r]) * 0.25F));
        }
        latent[lt][r] = lv;
    }
    if (HasInject && blockIdx.x == 0 && tid < MT * kStreams) {
        const int lt = tid / kStreams;
        const int sj = tid % kStreams;
        const int t  = token0 + lt;
        if (t < M) {
            float sum = 0.0F;
#pragma unroll
            for (int p = 0; p < Parts; ++p) {
                sum += partials[(static_cast<std::int64_t>(p) * M + t) * kStride + R + sj];
            }
            const float sc = InjectFp8 ? __bfloat162float(inject_scales[sj]) : 1.0F;
            next_injection[static_cast<std::int64_t>(t) * kStreams + sj] =
                2.0F * common::sigmoid(sum * sc * 0.25F);
        }
    }
    __syncthreads();

    const int row0 = s * H + d0 + (lane >> 2);
    const int colk = (lane & 3) * 2;
    float acc[2][4]{};
#pragma unroll 2
    for (int k = 0; k < R; k += 16) {
        const auto load_w = [&](int r, int i) {
            return common::fp8_e4m3x2_to_bf16x2_bits(
                common::load_ldg<std::uint16_t>(up_codes + static_cast<std::int64_t>(r) * R + i));
        };
        const unsigned a0 = load_w(row0, k + colk);
        const unsigned a1 = load_w(row0 + 8, k + colk);
        const unsigned a2 = load_w(row0, k + colk + 8);
        const unsigned a3 = load_w(row0 + 8, k + colk + 8);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int lt      = nt * 8 + (lane >> 2);
            const unsigned b0 = *reinterpret_cast<const unsigned*>(&latent[lt][k + colk]);
            const unsigned b1 = *reinterpret_cast<const unsigned*>(&latent[lt][k + colk + 8]);
            common::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
        }
    }

    const float sc0        = __bfloat162float(up_scales[row0]);
    const float sc1        = __bfloat162float(up_scales[row0 + 8]);
    const __nv_bfloat16 g0 = Combine ? gain[row0] : __float2bfloat16_rn(0.0F);
    const __nv_bfloat16 g1 = Combine ? gain[row0 + 8] : __float2bfloat16_rn(0.0F);
    const int d_lo         = lane >> 2;
    const int d_hi         = d_lo + 8;

    const auto emit = [&](int d_loc, int lt, float val, float sc, __nv_bfloat16 gn) {
        const int t = token0 + lt;
        if (t < M) {
            const std::int64_t z_off = static_cast<std::int64_t>(t) * 4 * H + s * H + d0 + d_loc;
            __nv_bfloat16 zv         = res_or_norm[z_off];
            if constexpr (Combine) {
                zv = hc_normalize_scalar(zv, gn, inverses[static_cast<std::int64_t>(t) * kStreams + s]);
            }
            contrib[s][d_loc][lt] = common::sigmoid(val * sc) * __bfloat162float(zv);
        }
    };

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int lt = nt * 8 + 2 * (lane & 3);
        emit(d_lo, lt, acc[nt][0], sc0, g0);
        emit(d_lo, lt + 1, acc[nt][1], sc0, g0);
        emit(d_hi, lt, acc[nt][2], sc1, g1);
        emit(d_hi, lt + 1, acc[nt][3], sc1, g1);
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx   = tid + i * 128;
        const int d_loc = idx & 15;
        const int lt    = idx >> 4;
        const int t     = token0 + lt;
        if (t < M) {
            const float sum = contrib[0][d_loc][lt] + contrib[1][d_loc][lt] +
                              contrib[2][d_loc][lt] + contrib[3][d_loc][lt];
            x_out[static_cast<std::int64_t>(t) * H + d0 + d_loc] = __float2bfloat16_rn(sum * 0.25F);
        }
    }
}

// ============================================================================
// REGIME C (M >= 5, AllowA8): L2-Slabbed Split-K FP8 A8 TMA Pipeline!
//   Kernel 1 : hc_fp8_k1_encode_inject (combine + res' + inv + inj + fp8_z) + PDL trigger
//   Kernel 2 : hc_fp8_k2_down_tma_splitk (L2-resident Split-K saturating ALL SMs!) + PDL trigger
//   Kernel 2b: hc_fp8_k2b_reduce_silu_quant (L2 partials -> SiLU + rowmax -> fp8_u) + PDL trigger
//   Kernel 3 : hc_fp8_k3_up_tma_folded (BT=16/32/64 generalized 2-stage ring TMA + FoldStreams)
// ============================================================================

template <int H, int Threads, bool Combine, bool Unit, bool InPlace, bool InjectFp8, bool HasInject,
          bool UsePdl = true>
__global__ __launch_bounds__(Threads) void hc_fp8_k1_encode_inject_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ block_output,
    const float* __restrict__ prev_injection, const __nv_bfloat16* __restrict__ norm_weight,
    const void* __restrict__ inject_weight, const __nv_bfloat16* __restrict__ inject_scales,
    __nv_bfloat16* __restrict__ updated, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, float* __restrict__ inverses, float* __restrict__ next_injection,
    float epsilon) {
    constexpr int kK        = H * kStreams;
    constexpr int kStreamTh = Threads / kStreams;
    constexpr int kWarps    = Threads / 32;
    constexpr int kWPerStr  = kStreamTh / 32;
    constexpr int kSlots    = H / (kStreamTh * 8);
    static_assert(H % (kStreamTh * 8) == 0);

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int stream       = tid / kStreamTh;
    const int local        = tid % kStreamTh;
    const std::int64_t m   = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t row = m * kStreams + stream;

    if constexpr (UsePdl) {
        if (tid == 0) { pdl::trigger_dependents(); }
    }

    common::Bf16x8Pack vals[kSlots];
    __shared__ float sums[kWarps];
    __shared__ float inv_s[kStreams];
    __shared__ float maxima[kWarps];
    __shared__ float dots[kStreams][kWarps];
    __shared__ float quant_s;

    if constexpr (Combine) {
        const float coeff   = Unit ? 1.0F : prev_injection[row];
        const auto* in_ptr  = reinterpret_cast<const uint4*>(input) + row * (H / 8);
        const auto* blk_ptr = reinterpret_cast<const uint4*>(block_output) + m * (H / 8);
        auto* upd_ptr       = reinterpret_cast<uint4*>(updated) + row * (H / 8);
        float ss            = 0.0F;
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            const int v       = local + i * kStreamTh;
            const uint4 rbits =
                (InPlace && UsePdl) ? in_ptr[v] : common::streaming_load(in_ptr + v);
            auto pack         = common::load_vec<common::Bf16x8Pack>(&rbits);
            const uint4 bbits = blk_ptr[v];
            const auto bpack  = common::load_vec<common::Bf16x8Pack>(&bbits);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                pack.pair[p]   = hc_update_pair<Unit>(pack.pair[p], bpack.pair[p], coeff);
                const float2 x = __bfloat1622float2(pack.pair[p]);
                ss             = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
            }
            vals[i]            = pack;
            const uint4 packed = common::load_vec<uint4>(&pack);
            // Retain updated_residual in L2 for immediate consumption by Kernel 3 (src_res = upd_s),
            // even when updated_residual aliases residual in-place.
            store_uint4_retained(upd_ptr + v, packed);
        }
        ss = common::warp_reduce_sum(ss);
        if (lane == 0) { sums[warp] = ss; }
        __syncthreads();
        if (local == 0) {
            float tot = 0.0F;
#pragma unroll
            for (int w = 0; w < kWPerStr; ++w) { tot += sums[warp + w]; }
            inverses[row] = inv_s[stream] = rsqrtf(tot * (1.0F / H) + epsilon);
        }
        __syncthreads();
    } else {
        const auto* in_ptr = reinterpret_cast<const uint4*>(input) + row * (H / 8);
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            const int v       = local + i * kStreamTh;
            const uint4 rbits =
                (InPlace && UsePdl) ? in_ptr[v] : common::streaming_load(in_ptr + v);
            vals[i]           = common::load_vec<common::Bf16x8Pack>(&rbits);
        }
    }

    const float inv = Combine ? inv_s[stream] : 1.0F;
    float max_v     = 0.0F;
    float dot[kStreams]{};
#pragma unroll
    for (int i = 0; i < kSlots; ++i) {
        const int k = stream * H + (local + i * kStreamTh) * 8;
        float2 x[4];
        if constexpr (Combine) {
            const auto gain = common::load_vec<common::Bf16x8Pack>(norm_weight + k);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                vals[i].pair[p] = hc_normalize_pair(vals[i].pair[p], gain.pair[p], inv);
                x[p]            = __bfloat1622float2(vals[i].pair[p]);
                max_v           = fmaxf(max_v, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                x[p]  = __bfloat1622float2(vals[i].pair[p]);
                max_v = fmaxf(max_v, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
            }
        }
#pragma unroll
        for (int sj = 0; sj < (HasInject ? kStreams : 0); ++sj) {
            if constexpr (InjectFp8) {
                const auto* wp  = static_cast<const std::uint8_t*>(inject_weight) +
                                  static_cast<std::int64_t>(sj) * kK + k;
                const uint2 raw = common::load_ldg<uint2>(wp);
                const float2 y0 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(raw.x));
                const float2 y1 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(raw.x >> 16));
                const float2 y2 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(raw.y));
                const float2 y3 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(raw.y >> 16));
                dot[sj] = fmaf(x[0].x, y0.x, fmaf(x[0].y, y0.y, dot[sj]));
                dot[sj] = fmaf(x[1].x, y1.x, fmaf(x[1].y, y1.y, dot[sj]));
                dot[sj] = fmaf(x[2].x, y2.x, fmaf(x[2].y, y2.y, dot[sj]));
                dot[sj] = fmaf(x[3].x, y3.x, fmaf(x[3].y, y3.y, dot[sj]));
            } else {
                const auto* wp = static_cast<const __nv_bfloat16*>(inject_weight) +
                                 static_cast<std::int64_t>(sj) * kK + k;
                const auto w = common::load_vec<common::Bf16x8Pack>(wp);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 y = __bfloat1622float2(w.pair[p]);
                    dot[sj]        = fmaf(x[p].x, y.x, fmaf(x[p].y, y.y, dot[sj]));
                }
            }
        }
    }

    max_v = common::warp_max(max_v);
    if (lane == 0) { maxima[warp] = max_v; }
#pragma unroll
    for (int sj = 0; sj < (HasInject ? kStreams : 0); ++sj) {
        const float d = common::warp_reduce_sum(dot[sj]);
        if (lane == 0) { dots[sj][warp] = d; }
    }
    __syncthreads();

    if (warp == 0) {
        const float top = common::warp_max(lane < kWarps ? maxima[lane] : 0.0F);
        if (lane == 0) { scales[m] = quant_s = top / 448.0F; }
    }
    if (HasInject && warp < kStreams) {
        const float d = common::warp_reduce_sum(lane < kWarps ? dots[warp][lane] : 0.0F);
        if (lane == 0) {
            const float sc = InjectFp8 ? __bfloat162float(inject_scales[warp]) : 1.0F;
            next_injection[m * kStreams + warp] = 2.0F * common::sigmoid(d * sc * 0.25F);
        }
    }
    __syncthreads();

    const float mult = quant_s > 0.0F ? (1.0F / quant_s) : 0.0F;
#pragma unroll
    for (int i = 0; i < kSlots; ++i) {
        alignas(8) std::uint16_t packed[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 v = __bfloat1622float2(vals[i].pair[p]);
            packed[p]      = __nv_cvt_float2_to_fp8x2(make_float2(v.x * mult, v.y * mult),
                                                      __NV_SATFINITE, __NV_E4M3);
        }
        common::store_vec(codes + row * H + (local + i * kStreamTh) * 8,
                          common::load_vec<uint2>(packed));
    }
}

template <int BK>
__device__ __forceinline__ int tma_fp8_swizzle_byte(int row, int logical_byte) {
    constexpr int kSegs = BK / 16;
    return logical_byte ^ ((((row * BK + logical_byte) >> 7) & (kSegs - 1)) << 4);
}

// Kernel 2: L2-Resident Split-K FP8 A8 TMA Down (saturates 100% of SMs from M=5 to M=2048!).
//   Prefetches Stage-0 weight tile BEFORE pdl::wait_for_dependencies() to overlap with Kernel 1!
template <int R, int BT, int BR, int WarpsT, int WarpsR, int Stages, int MinBlocks = 2>
__global__ __launch_bounds__((WarpsT * WarpsR + 1) * 32, MinBlocks) void hc_fp8_k2_down_tma_splitk_kernel(
    const __grid_constant__ fp8_row::Fp8TmaDescriptors maps, float* __restrict__ partials, int K,
    int M, int sk) {
    constexpr int kBK            = 128;
    constexpr int kConsumerWarps = WarpsT * WarpsR;
    constexpr int kProdThreads   = 32;
    constexpr int kWarpT         = BT / WarpsT;
    constexpr int kWarpR         = BR / WarpsR;
    constexpr int kMmaT          = kWarpT / 16;
    constexpr int kMmaR          = kWarpR / 8;
    constexpr int kOpBytes       = Stages * (BT + BR) * kBK;
    constexpr int kOpAligned     = (kOpBytes + 127) / 128 * 128;
    static_assert(R % BR == 0 && kWarpT % 16 == 0 && kWarpR % 8 == 0);

    const int tid     = static_cast<int>(threadIdx.x);
    const int r_tiles = R / BR;
    const int t_tiles = (M + BT - 1) / BT;
    const int base    = r_tiles * t_tiles;
    const int part    = static_cast<int>(blockIdx.x) / base;
    const int tile_id = static_cast<int>(blockIdx.x) % base;
    const int r_tile      = tile_id % r_tiles;
    const int t_tile      = tile_id / r_tiles;
    const int row0    = r_tile * BR;
    const int tok0    = t_tile * BT;

    const int total_kt = K / kBK;
    const int kt_begin = (part * total_kt) / sk;
    const int kt_end   = ((part + 1) * total_kt) / sk;
    const int k_steps  = kt_end - kt_begin;
    if (k_steps <= 0) { return; }

    extern __shared__ __align__(128) unsigned char smem[];
    auto* x_buf = smem;
    auto* w_buf = smem + Stages * BT * kBK;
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

    if (tid < kProdThreads) {
        if (tid == 0) {
            // Prefetch Stage-0 weights BEFORE PDL wait on Kernel 1!
            common::cta_mbarrier_arrive_expect_tx(full + 0, (BT + BR) * kBK);
            common::tma_load_2d(w_buf, &maps.weight, kt_begin * kBK, row0, full + 0);
            pdl::wait_for_dependencies();
            common::tma_load_2d(x_buf, &maps.activation, kt_begin * kBK, tok0, full + 0);
            for (int kt = 1; kt < k_steps; ++kt) {
                const int st = kt % Stages;
                common::cta_mbarrier_wait(empty + st, 1U ^ ((kt / Stages) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + st, (BT + BR) * kBK);
                common::tma_load_2d(x_buf + st * BT * kBK, &maps.activation, (kt_begin + kt) * kBK,
                                    tok0, full + st);
                common::tma_load_2d(w_buf + st * BR * kBK, &maps.weight, (kt_begin + kt) * kBK,
                                    row0, full + st);
            }
        }
        return;
    }

    const int c_warp = (tid - kProdThreads) >> 5;
    const int lane   = tid & 31;
    const int wt     = c_warp / WarpsR;
    const int wr     = c_warp % WarpsR;

    float acc[kMmaT][kMmaR][4]{};
    for (int kt = 0; kt < k_steps; ++kt) {
        const int st   = kt % Stages;
        const auto* xs = x_buf + st * BT * kBK;
        const auto* ws = w_buf + st * BR * kBK;
        common::cta_mbarrier_wait(full + st, (kt / Stages) & 1U);

#pragma unroll
        for (int step = 0; step < kBK / 32; ++step) {
            unsigned a_frag[kMmaT][4];
#pragma unroll
            for (int mt = 0; mt < kMmaT; ++mt) {
                const int r = wt * kWarpT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int k = step * 32 + (lane >> 4) * 16;
                common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                    common::smem_addr(xs + r * kBK + tma_fp8_swizzle_byte<kBK>(r, k)));
            }
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
                const int r = wr * kWarpR + mr * 8 + (lane & 7);
                const int k = step * 32 + ((lane >> 3) & 1) * 16;
                unsigned b0, b1;
                common::ldmatrix_x2(b0, b1,
                                    common::smem_addr(ws + r * kBK + tma_fp8_swizzle_byte<kBK>(r, k)));
#pragma unroll
                for (int mt = 0; mt < kMmaT; ++mt) {
                    auto& v = acc[mt][mr];
                    common::mma_fp8_e4m3(v[0], v[1], v[2], v[3], a_frag[mt][0], a_frag[mt][1],
                                         a_frag[mt][2], a_frag[mt][3], b0, b1);
                }
            }
        }
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + st); }
    }

    if (c_warp == 0 && lane == 0) { pdl::trigger_dependents(); }

    const std::int64_t p_base = static_cast<std::int64_t>(part) * M * R;
#pragma unroll
    for (int mt = 0; mt < kMmaT; ++mt) {
        const int t0 = tok0 + wt * kWarpT + mt * 16 + (lane >> 2);
        const int t1 = t0 + 8;
#pragma unroll
        for (int mr = 0; mr < kMmaR; ++mr) {
            const int r   = row0 + wr * kWarpR + mr * 8 + 2 * (lane & 3);
            const auto& v = acc[mt][mr];
            if (t0 < M) {
                common::store_vec(partials + p_base + static_cast<std::int64_t>(t0) * R + r,
                                  make_float2(v[0], v[1]));
            }
            if (t1 < M) {
                common::store_vec(partials + p_base + static_cast<std::int64_t>(t1) * R + r,
                                  make_float2(v[2], v[3]));
            }
        }
    }
}

// Kernel 2b: L2 Split-K Reduce + SiLU(0.25*u) + Single-CTA Row-Max + FP8 A8 Quant!
//   1 CTA per token, ZERO cluster sync, ~0.5-1.5 us in L2!
template <int R>
__global__ __launch_bounds__(256) void hc_fp8_k2b_reduce_silu_quant_kernel(
    const float* __restrict__ partials, const float* __restrict__ x_scales,
    const __nv_bfloat16* __restrict__ down_scales, std::uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales, int M, int sk) {
    constexpr int kPairs = R / 2;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int t          = static_cast<int>(blockIdx.x);

    if (tid == 0) { pdl::trigger_dependents(); }

    __shared__ float vals[R];
    __shared__ float warp_maxs[8];
    __shared__ float scale_s;

    pdl::wait_for_dependencies();

    const float xsc         = x_scales[t];
    const std::int64_t step = static_cast<std::int64_t>(M) * R;
    const std::int64_t t_off = static_cast<std::int64_t>(t) * R;

    float local_max = 0.0F;
    for (int i = tid; i < kPairs; i += 256) {
        const int r = i * 2;
        float2 acc{0.0F, 0.0F};
        for (int p = 0; p < sk; ++p) {
            const float2 pv = common::load_vec<float2>(partials + static_cast<std::int64_t>(p) * step +
                                                       t_off + r);
            acc.x += pv.x;
            acc.y += pv.y;
        }
        const float2 wsc = __bfloat1622float2(common::load_vec<__nv_bfloat162>(down_scales + r));
        const float u0   = common::silu(acc.x * xsc * wsc.x * 0.25F);
        const float u1   = common::silu(acc.y * xsc * wsc.y * 0.25F);
        common::store_vec(vals + r, make_float2(u0, u1));
        local_max = fmaxf(local_max, fmaxf(fabsf(u0), fabsf(u1)));
    }

    local_max = common::warp_max(local_max);
    if (lane == 0) { warp_maxs[warp] = local_max; }
    __syncthreads();

    if (warp == 0) {
        const float top = common::warp_max(lane < 8 ? warp_maxs[lane] : 0.0F);
        if (lane == 0) { out_scales[t] = scale_s = top / 448.0F; }
    }
    __syncthreads();

    const float inv = scale_s > 0.0F ? (1.0F / scale_s) : 0.0F;
    for (int i = tid; i < kPairs; i += 256) {
        const float2 uv = common::load_vec<float2>(vals + i * 2);
        reinterpret_cast<std::uint16_t*>(out_codes)[static_cast<std::int64_t>(t) * kPairs + i] =
            __nv_cvt_float2_to_fp8x2(make_float2(uv.x * inv, uv.y * inv), __NV_SATFINITE,
                                     __NV_E4M3);
    }
}

// Kernel 2-Cluster (R=256, large M): Full-K TMA Down + DSMEM Cluster Row-Max + SiLU + FP8 Quant!
// Eliminates global partials and Kernel 2b completely (3-kernel Regime C pipeline).
template <int R, int BT, int BR, int WarpsT, int WarpsR, int Stages, int MinBlocks = 2,
          bool UsePdl = true>
__global__ __launch_bounds__((WarpsT * WarpsR + 1) * 32, MinBlocks) void
hc_fp8_k2_down_tma_cluster_encode_kernel(const __grid_constant__ fp8_row::Fp8TmaDescriptors maps,
                                         const float* __restrict__ x_scales,
                                         const __nv_bfloat16* __restrict__ down_scales,
                                         std::uint8_t* __restrict__ out_codes,
                                         float* __restrict__ out_scales, int K, int M) {
    constexpr int kBK            = 128;
    constexpr int kConsumerWarps = WarpsT * WarpsR;
    constexpr int kTotalWarps    = kConsumerWarps + 1;
    constexpr int kTotalThreads  = kTotalWarps * 32;
    constexpr int kProdThreads   = 32;
    constexpr int kWarpT         = BT / WarpsT;
    constexpr int kWarpR         = BR / WarpsR;
    constexpr int kMmaT          = kWarpT / 16;
    constexpr int kMmaR          = kWarpR / 8;
    constexpr int kClusterSize   = R / BR;
    constexpr int kOpBytes       = Stages * (BT + BR) * kBK;
    constexpr int kOpAligned     = (kOpBytes + 127) / 128 * 128;
    static_assert(R % BR == 0 && kClusterSize == 4 && kWarpT % 16 == 0 && kWarpR % 8 == 0);
    static_assert(BR == 64 && (BT == 32 || BT == 64));
    static_assert((BT * BR + 2 * BT) * static_cast<int>(sizeof(float)) <= kOpAligned);

    const auto cluster = cooperative_groups::this_cluster();
    const int tid      = static_cast<int>(threadIdx.x);
    const int r_tile   = static_cast<int>(cluster.block_rank());
    const int t_tile   = static_cast<int>(blockIdx.x) / kClusterSize;
    const int row0     = r_tile * BR;
    const int tok0     = t_tile * BT;
    const int k_steps  = K / kBK;

    extern __shared__ __align__(128) unsigned char smem[];
    auto* x_buf = smem;
    auto* w_buf = smem + Stages * BT * kBK;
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

    float acc[kMmaT][kMmaR][4]{};
    if (tid < kProdThreads) {
        if (tid == 0) {
            common::cta_mbarrier_arrive_expect_tx(full + 0, (BT + BR) * kBK);
            common::tma_load_2d(w_buf, &maps.weight, 0, row0, full + 0);
            if constexpr (UsePdl) { pdl::wait_for_dependencies(); }
            common::tma_load_2d(x_buf, &maps.activation, 0, tok0, full + 0);
            for (int kt = 1; kt < k_steps; ++kt) {
                const int st = kt % Stages;
                if (kt >= Stages) {
                    common::cta_mbarrier_wait(empty + st, 1U ^ ((kt / Stages) & 1U));
                }
                common::cta_mbarrier_arrive_expect_tx(full + st, (BT + BR) * kBK);
                common::tma_load_2d(x_buf + st * BT * kBK, &maps.activation, kt * kBK, tok0,
                                    full + st);
                common::tma_load_2d(w_buf + st * BR * kBK, &maps.weight, kt * kBK, row0, full + st);
            }
        }
    } else {
        const int c_warp = (tid - kProdThreads) >> 5;
        const int lane   = tid & 31;
        const int wt     = c_warp / WarpsR;
        const int wr     = c_warp % WarpsR;

        auto load_frags = [&](const std::uint8_t* xs, const std::uint8_t* ws, int step,
                              unsigned (&af)[kMmaT][4], unsigned (&bf)[kMmaR][2]) {
#pragma unroll
            for (int mt = 0; mt < kMmaT; ++mt) {
                const int r = wt * kWarpT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int k = step * 32 + (lane >> 4) * 16;
                common::ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                    common::smem_addr(xs + r * kBK + tma_fp8_swizzle_byte<kBK>(r, k)));
            }
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
                const int r = wr * kWarpR + mr * 8 + (lane & 7);
                const int k = step * 32 + ((lane >> 3) & 1) * 16;
                common::ldmatrix_x2(bf[mr][0], bf[mr][1],
                                    common::smem_addr(ws + r * kBK + tma_fp8_swizzle_byte<kBK>(r, k)));
            }
        };

        for (int kt = 0; kt < k_steps; ++kt) {
            const int st   = kt % Stages;
            const auto* xs = x_buf + st * BT * kBK;
            const auto* ws = w_buf + st * BR * kBK;
            common::cta_mbarrier_wait(full + st, (kt / Stages) & 1U);

            unsigned a_frag[2][kMmaT][4];
            unsigned b_frag[2][kMmaR][2];
            load_frags(xs, ws, 0, a_frag[0], b_frag[0]);
#pragma unroll
            for (int step = 0; step < kBK / 32; ++step) {
                const int sl = step & 1;
                if (step + 1 < kBK / 32) {
                    load_frags(xs, ws, step + 1, a_frag[sl ^ 1], b_frag[sl ^ 1]);
                }
#pragma unroll
                for (int mt = 0; mt < kMmaT; ++mt) {
#pragma unroll
                    for (int mr = 0; mr < kMmaR; ++mr) {
                        auto& v = acc[mt][mr];
                        common::mma_fp8_e4m3(v[0], v[1], v[2], v[3], a_frag[sl][mt][0],
                                             a_frag[sl][mt][1], a_frag[sl][mt][2],
                                             a_frag[sl][mt][3], b_frag[sl][mr][0],
                                             b_frag[sl][mr][1]);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(empty + st); }
        }
    }

    // All warps (including producer) converge before reusing SMEM for epilogue.
    __syncthreads();

    auto* values     = reinterpret_cast<float*>(smem);
    auto* maxima     = values + BT * BR;
    auto* row_scales = maxima + BT;

    if (tid >= kProdThreads) {
        const int c_warp = (tid - kProdThreads) >> 5;
        const int lane   = tid & 31;
        const int wt     = c_warp / WarpsR;
        const int wr     = c_warp % WarpsR;
        float2 wsc[kMmaR];
#pragma unroll
        for (int mr = 0; mr < kMmaR; ++mr) {
            const int lr = wr * kWarpR + mr * 8 + 2 * (lane & 3);
            wsc[mr]      = __bfloat1622float2(common::load_vec<__nv_bfloat162>(down_scales + row0 + lr));
        }
#pragma unroll
        for (int mt = 0; mt < kMmaT; ++mt) {
            const int lt0    = wt * kWarpT + mt * 16 + (lane >> 2);
            const int lt1    = lt0 + 8;
            const int t0     = tok0 + lt0;
            const int t1     = tok0 + lt1;
            const float xsc0 = (t0 < M) ? x_scales[t0] : 0.0F;
            const float xsc1 = (t1 < M) ? x_scales[t1] : 0.0F;
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
                const int lr  = wr * kWarpR + mr * 8 + 2 * (lane & 3);
                const auto& v = acc[mt][mr];
                const float u0 = common::silu(v[0] * xsc0 * wsc[mr].x * 0.25F);
                const float u1 = common::silu(v[1] * xsc0 * wsc[mr].y * 0.25F);
                const float u2 = common::silu(v[2] * xsc1 * wsc[mr].x * 0.25F);
                const float u3 = common::silu(v[3] * xsc1 * wsc[mr].y * 0.25F);
                common::store_vec(values + lt0 * BR + lr, make_float2(u0, u1));
                common::store_vec(values + lt1 * BR + lr, make_float2(u2, u3));
            }
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int lt = warp; lt < BT; lt += kTotalWarps) {
        const float2 u = common::load_vec<float2>(values + lt * BR + lane * 2);
        const float m  = common::warp_max(fmaxf(fabsf(u.x), fabsf(u.y)));
        if (lane == 0) { maxima[lt] = m; }
    }
    cluster.sync();

    if (tid < BT) {
        float top = maxima[tid];
#pragma unroll
        for (int peer = 0; peer < kClusterSize; ++peer) {
            if (peer != r_tile) {
                top = fmaxf(top, cluster.map_shared_rank(maxima, peer)[tid]);
            }
        }
        const float sc  = top / 448.0F;
        row_scales[tid] = sc;
        if (r_tile == 0 && tok0 + tid < M) { out_scales[tok0 + tid] = sc; }
    }
    cluster.sync();

    if constexpr (UsePdl) {
        if (tid == 0) { pdl::trigger_dependents(); }
    }

    constexpr int kVecsPerRow = BR / 8;
    for (int idx = tid; idx < BT * kVecsPerRow; idx += kTotalThreads) {
        const int lt = idx / kVecsPerRow;
        const int t  = tok0 + lt;
        if (t >= M) { continue; }
        const int col   = (idx % kVecsPerRow) * 8;
        const float sc  = row_scales[lt];
        const float inv = sc > 0.0F ? (1.0F / sc) : 0.0F;
        const float* vp = values + lt * BR + col;
        const float2 u0 = common::load_vec<float2>(vp);
        const float2 u1 = common::load_vec<float2>(vp + 2);
        const float2 u2 = common::load_vec<float2>(vp + 4);
        const float2 u3 = common::load_vec<float2>(vp + 6);
        alignas(8) std::uint16_t packed[4];
        packed[0] = __nv_cvt_float2_to_fp8x2(make_float2(u0.x * inv, u0.y * inv), __NV_SATFINITE,
                                             __NV_E4M3);
        packed[1] = __nv_cvt_float2_to_fp8x2(make_float2(u1.x * inv, u1.y * inv), __NV_SATFINITE,
                                             __NV_E4M3);
        packed[2] = __nv_cvt_float2_to_fp8x2(make_float2(u2.x * inv, u2.y * inv), __NV_SATFINITE,
                                             __NV_E4M3);
        packed[3] = __nv_cvt_float2_to_fp8x2(make_float2(u3.x * inv, u3.y * inv), __NV_SATFINITE,
                                             __NV_E4M3);
        common::store_vec(out_codes + static_cast<std::int64_t>(t) * R + row0 + col,
                          common::load_vec<uint2>(packed));
    }
}

// Kernel 3: Generalized 2-Stage Ring TMA Up + Warp FoldStreams Mix (BT in {16,32,64}, BR in {64,128}).
template <int H, int R, int BT, int BR, int BK, int WarpsT, int WarpsR, bool Combine,
          int MinBlocks = 2, bool UsePdl = true, int GroupF = 8>
__global__ __launch_bounds__(WarpsT * WarpsR * 32, MinBlocks) void hc_fp8_k3_up_tma_folded_kernel(
    const __grid_constant__ fp8_row::Fp8TmaDescriptors maps, const float* __restrict__ u_scales,
    const __nv_bfloat16* __restrict__ w_scales, const __nv_bfloat16* __restrict__ res_or_norm,
    const __nv_bfloat16* __restrict__ gain, const float* __restrict__ inverses,
    __nv_bfloat16* __restrict__ x_out, int M) {
    constexpr int kF       = BR / kStreams; // 16 (BR=64, WarpsR=2) or 32 (BR=128, WarpsR=4)
    constexpr int kStages  = 2;
    constexpr int kSteps   = R / BK;
    constexpr int kWarpT   = BT / WarpsT;
    constexpr int kMmaT    = kWarpT / 16;
    constexpr int kThreads = WarpsT * WarpsR * 32;
    constexpr int kOpBytes = kStages * (BT + BR) * BK;
    static_assert(R % BK == 0 && (BK == 64 || BK == 128));
    static_assert(kF == WarpsR * 8 && kWarpT % 16 == 0 && H % kF == 0);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int wr       = warp % WarpsR;
    const int wt       = warp / WarpsR;
    const int f_tiles     = H / kF;
    const int tok_tiles   = (M + BT - 1) / BT;
    constexpr int kGroupF = GroupF;
    const int g_id        = static_cast<int>(blockIdx.x) / (kGroupF * tok_tiles);
    const int first_f     = g_id * kGroupF;
    const int g_w         = min(kGroupF, f_tiles - first_f);
    const int in_g        = static_cast<int>(blockIdx.x) - g_id * kGroupF * tok_tiles;
    const int f_tile      = first_f + (in_g % g_w);
    const int tok_tile    = in_g / g_w;
    const int first_d  = f_tile * kF;
    const int tok0     = tok_tile * BT;

    extern __shared__ __align__(128) unsigned char smem[];
    auto* x_buf = smem;
    auto* w_buf = smem + kStages * BT * BK;
    auto* full  = reinterpret_cast<std::uint64_t*>(smem + kOpBytes);
    auto* empty = full + kStages;

    if (tid == 0) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            common::cta_mbarrier_init(full + st, 1);
            common::cta_mbarrier_init(empty + st, kThreads / 32);
        }
        common::cta_mbarrier_fence_init();
        // Prefetch W_up Stage 0 & 1 BEFORE optional PDL wait on Kernel 2/2b!
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            common::cta_mbarrier_arrive_expect_tx(full + st, (BT + BR) * BK);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                common::tma_load_2d(w_buf + (st * BR + s * kF) * BK, &maps.weight, st * BK,
                                    s * H + first_d, full + st);
            }
        }
        if constexpr (UsePdl) { pdl::wait_for_dependencies(); }
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            common::tma_load_2d(x_buf + st * BT * BK, &maps.activation, st * BK, tok0, full + st);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < BT * kStreams; idx += kThreads) {
        const int lt = idx >> 2;
        const int st = idx & 3;
        const int t  = tok0 + lt;
        if (t < M) {
            const auto* ptr = res_or_norm + (static_cast<std::int64_t>(t) * kStreams + st) * H + first_d;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
        }
    }
    auto load_up_frags = [&](const std::uint8_t* xs, const std::uint8_t* ws, int step,
                             unsigned (&af)[kMmaT][4], unsigned (&bf)[kStreams][2]) {
#pragma unroll
        for (int mt = 0; mt < kMmaT; ++mt) {
            const int r = wt * kWarpT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int k = step * 32 + (lane >> 4) * 16;
            common::ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                common::smem_addr(xs + r * BK + tma_fp8_swizzle_byte<BK>(r, k)));
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int r = s * kF + wr * 8 + (lane & 7);
            const int k = step * 32 + ((lane >> 3) & 1) * 16;
            common::ldmatrix_x2(bf[s][0], bf[s][1],
                                common::smem_addr(ws + r * BK + tma_fp8_swizzle_byte<BK>(r, k)));
        }
    };
    float sum[kMmaT][kStreams][4]{};
    for (int kt = 0; kt < kSteps; ++kt) {
        const int st      = kt % kStages;
        const unsigned ph = static_cast<unsigned>((kt / kStages) & 1);
        common::cta_mbarrier_wait(full + st, ph);

        const auto* xs = x_buf + st * BT * BK;
        const auto* ws = w_buf + st * BR * BK;
        unsigned a_frag[2][kMmaT][4];
        unsigned b_frag[2][kStreams][2];
        load_up_frags(xs, ws, 0, a_frag[0], b_frag[0]);
#pragma unroll
        for (int step = 0; step < BK / 32; ++step) {
            const int sl = step & 1;
            if (step + 1 < BK / 32) {
                load_up_frags(xs, ws, step + 1, a_frag[sl ^ 1], b_frag[sl ^ 1]);
            }
#pragma unroll
            for (int mt = 0; mt < kMmaT; ++mt) {
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    auto& v = sum[mt][s];
                    common::mma_fp8_e4m3(v[0], v[1], v[2], v[3], a_frag[sl][mt][0],
                                         a_frag[sl][mt][1], a_frag[sl][mt][2], a_frag[sl][mt][3],
                                         b_frag[sl][s][0], b_frag[sl][s][1]);
                }
            }
        }

        if (kt + kStages < kSteps) {
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(empty + st); }
            if (tid == 0) {
                const int next_kt = kt + kStages;
                common::cta_mbarrier_wait(empty + st, ph);
                common::cta_mbarrier_arrive_expect_tx(full + st, (BT + BR) * BK);
                common::tma_load_2d(x_buf + st * BT * BK, &maps.activation, next_kt * BK, tok0,
                                    full + st);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    common::tma_load_2d(w_buf + (st * BR + s * kF) * BK, &maps.weight, next_kt * BK,
                                        s * H + first_d, full + st);
                }
            }
        }
    }

    // Coalesced 64B SMEM epilogue: stage sigmoid(g) in existing SMEM (zero extra bytes),
    // then read res_or_norm and write x_out with 32 consecutive lanes = 100% sector coalescing!
    constexpr int kChunkT = WarpsT * 16;
    static_assert(kChunkT * BR * static_cast<int>(sizeof(float)) <= kOpBytes);
    const int d_mma = first_d + wr * 8 + 2 * (lane & 3);
    float2 wsc[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wsc[s] = __bfloat1622float2(common::load_vec<__nv_bfloat162>(w_scales + s * H + d_mma));
    }
    auto* g_smem = reinterpret_cast<float*>(smem);

#pragma unroll
    for (int mt = 0; mt < kMmaT; ++mt) {
        __syncthreads();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int lt_local = wt * 16 + (lane >> 2) + half * 8;
            const int t        = tok0 + wt * kWarpT + mt * 16 + (lane >> 2) + half * 8;
            const float usc    = (t < M) ? u_scales[t] : 0.0F;
            const int d_loc    = wr * 8 + 2 * (lane & 3);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const int off   = (lt_local * kStreams + s) * kF + d_loc;
                g_smem[off]     = common::sigmoid(sum[mt][s][half * 2] * usc * wsc[s].x);
                g_smem[off + 1] = common::sigmoid(sum[mt][s][half * 2 + 1] * usc * wsc[s].y);
            }
        }
        __syncthreads();
        constexpr int kFVec = kF / 8;
        for (int idx = tid; idx < kChunkT * kFVec; idx += kThreads) {
            const int dv       = idx % kFVec;
            const int lt_local = idx / kFVec;
            const int t        = tok0 + (lt_local >> 4) * kWarpT + mt * 16 + (lt_local & 15);
            if (t >= M) { continue; }
            const int d_loc = dv * 8;
            const int d_abs = first_d + d_loc;
            float inv_v[kStreams];
            if constexpr (Combine) {
                const float4 iv =
                    common::load_vec<float4>(inverses + static_cast<std::int64_t>(t) * 4);
                inv_v[0] = iv.x;
                inv_v[1] = iv.y;
                inv_v[2] = iv.z;
                inv_v[3] = iv.w;
            }
            float acc8[8]{};
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint4 zbits = common::load_vec<uint4>(
                    res_or_norm + (static_cast<std::int64_t>(t) * kStreams + s) * H + d_abs);
                auto zp = common::load_vec<common::Bf16x8Pack>(&zbits);
                if constexpr (Combine) {
                    const uint4 gbits = common::load_vec<uint4>(gain + s * H + d_abs);
                    const auto gp     = common::load_vec<common::Bf16x8Pack>(&gbits);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        zp.pair[p] = hc_normalize_pair(zp.pair[p], gp.pair[p], inv_v[s]);
                    }
                }
                const float* gb = g_smem + (lt_local * kStreams + s) * kF + d_loc;
                const float4 g0 = common::load_vec<float4>(gb);
                const float4 g1 = common::load_vec<float4>(gb + 4);
                const float2 z0 = __bfloat1622float2(zp.pair[0]);
                const float2 z1 = __bfloat1622float2(zp.pair[1]);
                const float2 z2 = __bfloat1622float2(zp.pair[2]);
                const float2 z3 = __bfloat1622float2(zp.pair[3]);
                acc8[0]         = fmaf(g0.x, z0.x, acc8[0]);
                acc8[1]         = fmaf(g0.y, z0.y, acc8[1]);
                acc8[2]         = fmaf(g0.z, z1.x, acc8[2]);
                acc8[3]         = fmaf(g0.w, z1.y, acc8[3]);
                acc8[4]         = fmaf(g1.x, z2.x, acc8[4]);
                acc8[5]         = fmaf(g1.y, z2.y, acc8[5]);
                acc8[6]         = fmaf(g1.z, z3.x, acc8[6]);
                acc8[7]         = fmaf(g1.w, z3.y, acc8[7]);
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
void launch_fp8_shape(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                      const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                      const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                      Tensor* updated_residual, Tensor& x_out, float* next_injection_out,
                      const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                      const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const int M            = v.tokens;
    const bool unit        = !v.has_injection;
    const bool in_place    = v.in_place_residual;
    const bool inject_fp8  = HasInject && weights.inject->qtype == QType::FP8_E4M3FN_ROW_BF16;
    const auto* down_codes = fp8_codes_ptr(weights.down);
    const auto* down_sc    = fp8_scales_ptr(weights.down);
    const auto* up_codes   = fp8_codes_ptr(weights.up);
    const auto* up_sc      = fp8_scales_ptr(weights.up);
    const void* inj_w = !HasInject ? nullptr
                         : inject_fp8 ? static_cast<const void*>(fp8_codes_ptr(*weights.inject))
                                      : static_cast<const void*>(bf16_weight_ptr(*weights.inject));
    const auto* inj_sc = inject_fp8 ? fp8_scales_ptr(*weights.inject) : nullptr;

    // Regime A: M <= kRegimeAMaxM -> PDL Bandwidth-Limit Pipeline!
    if (M <= kRegimeAMaxM) {
        auto scope = workspace.scope();
        if constexpr (H >= 4096) {
            auto* partials = reinterpret_cast<float*>(
                workspace
                    .alloc_bytes(static_cast<std::size_t>(M) * kStreams * (R + (HasInject ? kStreams : 0)) *
                                     sizeof(float),
                                 256)
                    .data);
            __nv_bfloat16* norm_buf =
                combine ? reinterpret_cast<__nv_bfloat16*>(
                              workspace
                                  .alloc_bytes(static_cast<std::size_t>(M) * kStreams * H * 2U, 256)
                                  .data)
                        : nullptr;
            const auto* nrm_in =
                combine ? norm_buf : static_cast<const __nv_bfloat16*>(input_or_res.data);

            if (combine) {
                const dim3 g0(M * kStreams);
                const auto* in_p = static_cast<const __nv_bfloat16*>(input_or_res.data);
                const auto* bk_p = static_cast<const __nv_bfloat16*>(block_output->data);
                const auto* ij_p = (injection && injection->data)
                                       ? static_cast<const float*>(injection->data)
                                       : nullptr;
                const auto* nw_p = static_cast<const __nv_bfloat16*>(next_norm_weight->data);
                auto* upd_p      = static_cast<__nv_bfloat16*>(updated_residual->data);
                const auto run_n = [&]<bool Un, bool InP>() {
                    if (opts.pdl_dependent) {
                        CUDA_CHECK(pdl::launch_dependent(
                            {g0, dim3(H / 8), 0, stream}, hc_fp8_small_norm_kernel<H, Un, InP>, in_p,
                            bk_p, ij_p, nw_p, upd_p, norm_buf, epsilon, true));
                    } else {
                        hc_fp8_small_norm_kernel<H, Un, InP><<<g0, H / 8, 0, stream>>>(
                            in_p, bk_p, ij_p, nw_p, upd_p, norm_buf, epsilon, false);
                        CUDA_CHECK(cudaGetLastError());
                    }
                };
                if (unit) {
                    if (in_place) { run_n.template operator()<true, true>(); }
                    else { run_n.template operator()<true, false>(); }
                } else {
                    if (in_place) { run_n.template operator()<false, true>(); }
                    else { run_n.template operator()<false, false>(); }
                }
            }

            const VecUpArgs ua{
                partials,
                down_sc,
                inj_sc,
                up_codes,
                up_sc,
                nrm_in,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                static_cast<__nv_bfloat16*>(x_out.data),
                next_injection_out,
                M,
            };
            const dim3 grid1(((R + (HasInject ? kStreams : 0) + 3) / 4) * kStreams);
            const dim3 grid2(H / 8);
            const bool down_pdl = combine || opts.pdl_dependent;
            const auto run_wide = [&]<int MCap, bool InjF8>() {
                if (down_pdl) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid1, dim3(128), 0, stream},
                        hc_fp8_k1_down_vec_nosmem<H, R, MCap, HasInject && InjF8, HasInject>, nrm_in, down_codes, inj_w,
                        partials, M, true));
                } else {
                    hc_fp8_k1_down_vec_nosmem<H, R, MCap, HasInject && InjF8, HasInject><<<grid1, 128, 0, stream>>>(
                        nrm_in, down_codes, inj_w, partials, M, false);
                    CUDA_CHECK(cudaGetLastError());
                }
                CUDA_CHECK(pdl::launch_dependent(
                    {grid2, dim3(256), 0, stream},
                    hc_fp8_k2_reduce_up_vec<H, R, MCap, false, true, false, HasInject && InjF8, HasInject>, ua));
            };
            const auto disp_wide = [&]<int MCap>() {
                if (inject_fp8) { run_wide.template operator()<MCap, true>(); }
                else { run_wide.template operator()<MCap, false>(); }
            };
            if (M == 1) { disp_wide.template operator()<1>(); }
            else if (M == 2) { disp_wide.template operator()<2>(); }
            else { disp_wide.template operator()<4>(); }
            return;
        }
        const std::size_t p_bytes =
            static_cast<std::size_t>(M) * kStreams * (R + (HasInject ? kStreams : 0)) * sizeof(float);
        auto* partials = reinterpret_cast<float*>(workspace.alloc_bytes(p_bytes, 256).data);
        float* inv_buf = combine ? reinterpret_cast<float*>(
                                       workspace
                                           .alloc_bytes(static_cast<std::size_t>(M) * kStreams *
                                                            sizeof(float),
                                                        256)
                                           .data)
                                 : nullptr;

        const VecDownArgs da{
            static_cast<const __nv_bfloat16*>(input_or_res.data),
            block_output ? static_cast<const __nv_bfloat16*>(block_output->data) : nullptr,
            (injection && injection->data) ? static_cast<const float*>(injection->data) : nullptr,
            next_norm_weight ? static_cast<const __nv_bfloat16*>(next_norm_weight->data) : nullptr,
            updated_residual ? static_cast<__nv_bfloat16*>(updated_residual->data) : nullptr,
            down_codes,
            inj_w,
            partials,
            inv_buf,
            M,
            epsilon,
            opts.pdl_dependent,
        };
        const VecUpArgs ua{
            partials,
            down_sc,
            inj_sc,
            up_codes,
            up_sc,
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

        const auto run_a = [&]<int MCap, bool Comb, bool Un, bool InP, bool InjF8>() {
            if (opts.pdl_dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid1, dim3(256), 0, stream},
                    hc_fp8_k1_down_vec<H, R, MCap, Comb, Un, InP, HasInject && InjF8, HasInject>, da));
            } else {
                hc_fp8_k1_down_vec<H, R, MCap, Comb, Un, InP, HasInject && InjF8, HasInject>
                    <<<grid1, 256, 0, stream>>>(da);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(pdl::launch_dependent(
                {grid2, dim3(256), 0, stream},
                hc_fp8_k2_reduce_up_vec<H, R, MCap, Comb, Un, InP, HasInject && InjF8, HasInject>, ua));
        };
        const auto dispatch_flags = [&]<int MCap>() {
            if (!combine) {
                if (inject_fp8) { run_a.template operator()<MCap, false, true, false, true>(); }
                else { run_a.template operator()<MCap, false, true, false, false>(); }
            } else if (unit) {
                if (in_place) {
                    if (inject_fp8) { run_a.template operator()<MCap, true, true, true, true>(); }
                    else { run_a.template operator()<MCap, true, true, true, false>(); }
                } else {
                    if (inject_fp8) { run_a.template operator()<MCap, true, true, false, true>(); }
                    else { run_a.template operator()<MCap, true, true, false, false>(); }
                }
            } else {
                if (in_place) {
                    if (inject_fp8) { run_a.template operator()<MCap, true, false, true, true>(); }
                    else { run_a.template operator()<MCap, true, false, true, false>(); }
                } else {
                    if (inject_fp8) { run_a.template operator()<MCap, true, false, false, true>(); }
                    else { run_a.template operator()<MCap, true, false, false, false>(); }
                }
            }
        };
        if (M == 1) { dispatch_flags.template operator()<1>(); }
        else if (M == 2) { dispatch_flags.template operator()<2>(); }
        else { dispatch_flags.template operator()<4>(); }
        return;
    }

    // Regime B: A16Only -> 3-Kernel A16 On-Demand Norm!
    if (opts.policy != ActivationPolicy::AllowA8) {
        const int slab_max = compute_hc_l2_slab(hw, H, R, false);
        for (int off = 0; off < M;) {
            const int sm    = std::min(slab_max, M - off);
            auto scope      = workspace.scope();
            const int parts = (sm <= 32) ? 8 : 4;
            float* inv_buf  = combine ? reinterpret_cast<float*>(
                                           workspace
                                               .alloc_bytes(static_cast<std::size_t>(sm) * kStreams *
                                                                sizeof(float),
                                                            256)
                                               .data)
                                      : nullptr;
            auto* partials = reinterpret_cast<float*>(
                workspace
                    .alloc_bytes(static_cast<std::size_t>(parts) * sm * (R + (HasInject ? kStreams : 0)) * sizeof(float),
                                 256)
                    .data);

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

            if (combine) {
                const int blocks = std::min(sm * kStreams, hw.sm_count * 16);
                if (unit) {
                    if (in_place) {
                        hc_combine_inverses_kernel<true, true><<<blocks, 256, 0, stream>>>(
                            in_s, blk_s, nullptr, upd_s, inv_buf, H, sm, epsilon);
                    } else {
                        hc_combine_inverses_kernel<true, false><<<blocks, 256, 0, stream>>>(
                            in_s, blk_s, nullptr, upd_s, inv_buf, H, sm, epsilon);
                    }
                } else {
                    if (in_place) {
                        hc_combine_inverses_kernel<false, true><<<blocks, 256, 0, stream>>>(
                            in_s, blk_s, inj_s, upd_s, inv_buf, H, sm, epsilon);
                    } else {
                        hc_combine_inverses_kernel<false, false><<<blocks, 256, 0, stream>>>(
                            in_s, blk_s, inj_s, upd_s, inv_buf, H, sm, epsilon);
                    }
                }
                CUDA_CHECK(cudaGetLastError());
            }

            const auto* src_res = combine ? upd_s : in_s;
            const auto run_b    = [&]<int Parts, bool Comb, bool InjF8>() {
                constexpr int kMT = 16;
                const dim3 gd(R / 16 + int(HasInject), (sm + kMT - 1) / kMT, Parts);
                hc_fp8_down_a16_ondemand_kernel<H, R, Parts, kMT, Comb, HasInject && InjF8, HasInject>
                    <<<gd, 128, 0, stream>>>(src_res, gn_p, inv_buf, down_codes, inj_w, partials,
                                             sm);
                CUDA_CHECK(cudaGetLastError());
                const dim3 gu(H / 16, (sm + kMT - 1) / kMT);
                CUDA_CHECK(pdl::launch_dependent(
                    {gu, dim3(128), 0, stream},
                    hc_fp8_up_a16_folded_kernel<H, R, Parts, kMT, Comb, HasInject && InjF8, HasInject>, partials, down_sc,
                    inj_sc, up_codes, up_sc, src_res, gn_p, inv_buf, x_s, next_s, sm));
            };
            const auto dispatch_b = [&]<int Parts>() {
                if (combine) {
                    if (inject_fp8) { run_b.template operator()<Parts, true, true>(); }
                    else { run_b.template operator()<Parts, true, false>(); }
                } else {
                    if (inject_fp8) { run_b.template operator()<Parts, false, true>(); }
                    else { run_b.template operator()<Parts, false, false>(); }
                }
            };
            if (parts == 8) { dispatch_b.template operator()<8>(); }
            else { dispatch_b.template operator()<4>(); }
            off += sm;
        }
        return;
    }

    // Regime C: AllowA8 -> L2-Slabbed FP8 A8 TMA Pipeline (PDL-chained)!
    const int slab_max = compute_hc_l2_slab(hw, H, R, /*fp8_a8=*/true);
    for (int off = 0; off < M;) {
        const int sm = std::min(slab_max, M - off);
        auto scope   = workspace.scope();

        const bool use_cluster_fused =
            (R == 256) && ((hw.sm_count > 64 && sm >= 2048) || (hw.sm_count <= 64 && sm >= 192));
        const int d_bt = (sm <= 32) ? 16 : ((sm <= 128) ? 32 : ((sm >= 512 && R >= 512 && (R % 128 == 0)) ? 128 : 64));
        const int d_br = (sm <= 32) ? 32 : ((sm >= 512 && R >= 512 && (R % 128 == 0)) ? 128 : 64);
        const int sk   = use_cluster_fused ? 1 : choose_down_split_k(hw, sm, H, R, d_bt, d_br, 128);

        auto* fp8_z = reinterpret_cast<std::uint8_t*>(
            workspace.alloc_bytes(static_cast<std::size_t>(sm) * kStreams * H, 256).data);
        auto* fp8_z_sc = reinterpret_cast<float*>(
            workspace.alloc_bytes(static_cast<std::size_t>(sm) * sizeof(float), 256).data);
        float* partials = use_cluster_fused
                              ? nullptr
                              : reinterpret_cast<float*>(
                                    workspace
                                        .alloc_bytes(static_cast<std::size_t>(sk) * sm * R * sizeof(float),
                                                     256)
                                        .data);
        auto* fp8_u = reinterpret_cast<std::uint8_t*>(
            workspace.alloc_bytes(static_cast<std::size_t>(sm) * R, 256).data);
        auto* fp8_u_sc = reinterpret_cast<float*>(
            workspace.alloc_bytes(static_cast<std::size_t>(sm) * sizeof(float), 256).data);
        float* inv_buf = combine ? reinterpret_cast<float*>(
                                       workspace
                                           .alloc_bytes(static_cast<std::size_t>(sm) * kStreams *
                                                            sizeof(float),
                                                        256)
                                           .data)
                                 : nullptr;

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

        // On compact UMA GPUs (SM <= 64, e.g. GB10 48 SMs), PDL overlapping a 4-CTA cluster
        // kernel (k2_cluster) with 8-wave k1/k3 causes SM starvation and L2 thrashing.
        const bool use_slab_pdl = !use_cluster_fused || (hw.sm_count > 64);

        // Kernel 1: Combine + Norm + Inject + FP8 A8 Encode
        const auto run_k1 = [&]<int Threads, bool Comb, bool Un, bool InP, bool InjF8>() {
            if (use_slab_pdl) {
                hc_fp8_k1_encode_inject_kernel<H, Threads, Comb, Un, InP, HasInject && InjF8,
                                               HasInject, true>
                    <<<sm, Threads, 0, stream>>>(in_s, blk_s, inj_s, gn_p, inj_w, inj_sc, upd_s,
                                                 fp8_z, fp8_z_sc, inv_buf, next_s, epsilon);
            } else {
                hc_fp8_k1_encode_inject_kernel<H, Threads, Comb, Un, InP, HasInject && InjF8,
                                               HasInject, false>
                    <<<sm, Threads, 0, stream>>>(in_s, blk_s, inj_s, gn_p, inj_w, inj_sc, upd_s,
                                                 fp8_z, fp8_z_sc, inv_buf, next_s, epsilon);
            }
            CUDA_CHECK(cudaGetLastError());
        };
        const auto dispatch_k1_th = [&]<int Threads>() {
            if (!combine) {
                if (inject_fp8) { run_k1.template operator()<Threads, false, true, false, true>(); }
                else { run_k1.template operator()<Threads, false, true, false, false>(); }
            } else if (unit) {
                if (in_place) {
                    if (inject_fp8) { run_k1.template operator()<Threads, true, true, true, true>(); }
                    else { run_k1.template operator()<Threads, true, true, true, false>(); }
                } else {
                    if (inject_fp8) { run_k1.template operator()<Threads, true, true, false, true>(); }
                    else { run_k1.template operator()<Threads, true, true, false, false>(); }
                }
            } else {
                if (in_place) {
                    if (inject_fp8) { run_k1.template operator()<Threads, true, false, true, true>(); }
                    else { run_k1.template operator()<Threads, true, false, true, false>(); }
                } else {
                    if (inject_fp8) { run_k1.template operator()<Threads, true, false, false, true>(); }
                    else { run_k1.template operator()<Threads, true, false, false, false>(); }
                }
            }
        };
        if constexpr (H == 2048) {
            if (sm <= 64) {
                dispatch_k1_th.template operator()<1024>();
            } else if (sm <= 128) {
                dispatch_k1_th.template operator()<512>();
            } else {
                dispatch_k1_th.template operator()<256>();
            }
        } else if constexpr (H == 5120) {
            if (sm <= 128) {
                dispatch_k1_th.template operator()<640>();
            } else {
                dispatch_k1_th.template operator()<512>();
            }
        } else if constexpr (H % 1280 == 0) {
            if (sm <= 128) {
                dispatch_k1_th.template operator()<640>();
            } else {
                dispatch_k1_th.template operator()<256>();
            }
        } else {
            dispatch_k1_th.template operator()<256>();
        }

        // Kernel 2 (+ Kernel 2b unless Cluster-Fused): FP8 A8 TMA Down
        if (use_cluster_fused) {
            if constexpr (R == 256) {
                const auto launch_cluster =
                    [&]<int BT, int WarpsT, int WarpsR, int Stages, int MinB, bool UsePdl>() {
                        constexpr int kBR   = 64;
                        constexpr int kOpA  = ((Stages * (BT + kBR) * 128) + 127) / 128 * 128;
                        constexpr int kSmem = kOpA + 2 * Stages * static_cast<int>(sizeof(std::uint64_t));
                        constexpr auto kernel =
                            hc_fp8_k2_down_tma_cluster_encode_kernel<R, BT, kBR, WarpsT, WarpsR,
                                                                     Stages, MinB, UsePdl>;
                        const fp8_row::Fp8TmaDescriptors maps{
                            fp8_row::fp8_tma_map(fp8_z, sm, H * kStreams, BT, 128),
                            fp8_row::fp8_tma_map(down_codes, R, H * kStreams, kBR, 128),
                        };
                        const int dyn_smem =
                            common::prepare_shared<kSmem, kernel, true>(input_or_res.device_id);
                        const int blocks = 4 * ((sm + BT - 1) / BT);
                        cudaLaunchAttribute attrs[2]{};
                        attrs[0].id             = cudaLaunchAttributeClusterDimension;
                        attrs[0].val.clusterDim = {4U, 1U, 1U};
                        int num_attrs           = 1;
#if defined(NINFER_HAS_PDL) && NINFER_HAS_PDL && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                        if constexpr (UsePdl) {
                            attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                            attrs[1].val.programmaticStreamSerializationAllowed = 1;
                            num_attrs                                           = 2;
                        }
#endif
                        cudaLaunchConfig_t cfg{};
                        cfg.gridDim          = dim3(blocks);
                        cfg.blockDim         = dim3((WarpsT * WarpsR + 1) * 32);
                        cfg.dynamicSmemBytes = static_cast<std::size_t>(dyn_smem);
                        cfg.stream           = stream;
                        cfg.attrs            = attrs;
                        cfg.numAttrs         = num_attrs;
                        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, maps, fp8_z_sc, down_sc, fp8_u,
                                                      fp8_u_sc, H * kStreams, sm));
                    };
                if (hw.sm_count <= 64) {
                    if (sm <= 192) {
                        launch_cluster.template operator()<32, 2, 4, 3, 1, false>();
                    } else {
                        launch_cluster.template operator()<32, 2, 4, 4, 1, false>();
                    }
                } else {
                    launch_cluster.template operator()<64, 2, 2, 3, 2, true>();
                }
            }
        } else {
            const auto launch_k2 = [&]<int BT, int BR, int WarpsT, int WarpsR, int Stages, int MinBlocks>() {
                constexpr int kOpA    = ((Stages * (BT + BR) * 128) + 127) / 128 * 128;
                constexpr int kSmem   = kOpA + 2 * Stages * static_cast<int>(sizeof(std::uint64_t));
                constexpr auto kernel =
                    hc_fp8_k2_down_tma_splitk_kernel<R, BT, BR, WarpsT, WarpsR, Stages, MinBlocks>;
                const fp8_row::Fp8TmaDescriptors maps{
                    fp8_row::fp8_tma_map(fp8_z, sm, H * kStreams, BT, 128),
                    fp8_row::fp8_tma_map(down_codes, R, H * kStreams, BR, 128),
                };
                const int dyn_smem = common::prepare_shared<kSmem, kernel, true>(input_or_res.device_id);
                const int blocks   = sk * (R / BR) * ((sm + BT - 1) / BT);
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(blocks), dim3((WarpsT * WarpsR + 1) * 32),
                     static_cast<std::size_t>(dyn_smem), stream},
                    kernel, maps, partials, H * kStreams, sm, sk));
            };
            if (sm <= 32) {
                launch_k2.template operator()<16, 32, 1, 2, 3, 4>();
            } else if (sm <= 128) {
                launch_k2.template operator()<32, 64, 1, 4, 3, 2>();
            } else if (sm >= 512 && R >= 512 && (R % 128 == 0)) {
                if constexpr (R % 128 == 0) {
                    launch_k2.template operator()<128, 128, 2, 4, 3, 1>();
                }
            } else {
                launch_k2.template operator()<64, 64, 2, 4, 3, 2>();
            }

            // Kernel 2b: L2 Split-K Reduce + SiLU(0.25*u) + FP8 A8 Quant (PDL-dependent on Kernel 2)
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(sm), dim3(256), 0, stream}, hc_fp8_k2b_reduce_silu_quant_kernel<R>, partials,
                fp8_z_sc, down_sc, fp8_u, fp8_u_sc, sm, sk));
        }

        // Kernel 3: Generalized 2-Stage Ring TMA Up + Warp FoldStreams Mix
        {
            constexpr int kBK    = (R % 128 == 0) ? 128 : 64;
            const auto* src_res  = combine ? upd_s : in_s;
            const auto launch_k3 = [&]<int BT, int BR, int WarpsT, int WarpsR, bool Comb,
                                       int MinBlocks, bool UsePdl, int GroupF>() {
                constexpr int kF       = BR / kStreams;
                constexpr int kOpBytes = 2 * (BT + BR) * kBK;
                constexpr int kSmem    = kOpBytes + 4 * static_cast<int>(sizeof(std::uint64_t));
                constexpr auto kernel =
                    hc_fp8_k3_up_tma_folded_kernel<H, R, BT, BR, kBK, WarpsT, WarpsR, Comb,
                                                   MinBlocks, UsePdl, GroupF>;
                const fp8_row::Fp8TmaDescriptors maps{
                    fp8_row::fp8_tma_map(fp8_u, sm, R, BT, kBK),
                    fp8_row::fp8_tma_map(up_codes, H * kStreams, R, kF, kBK),
                };
                const int dyn_smem = common::prepare_shared<kSmem, kernel, true>(input_or_res.device_id);
                const int blocks   = (H / kF) * ((sm + BT - 1) / BT);
                if constexpr (UsePdl) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {dim3(blocks), dim3(WarpsT * WarpsR * 32), static_cast<std::size_t>(dyn_smem),
                         stream},
                        kernel, maps, fp8_u_sc, up_sc, src_res, gn_p, inv_buf, x_s, sm));
                } else {
                    kernel<<<dim3(blocks), dim3(WarpsT * WarpsR * 32), static_cast<std::size_t>(dyn_smem),
                             stream>>>(maps, fp8_u_sc, up_sc, src_res, gn_p, inv_buf, x_s, sm);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            const auto dispatch_k3 = [&]<bool Comb>() {
                if (sm <= 32) {
                    launch_k3.template operator()<16, 64, 1, 2, Comb, 4, true, 8>();
                } else if (sm <= 128 && !(R >= 512 && sm > 64)) {
                    launch_k3.template operator()<32, 128, 1, 4, Comb, 2, true, 8>();
                } else if (!use_slab_pdl) {
                    launch_k3.template operator()<64, 128, 2, 4, Comb, 2, false, 4>();
                } else {
                    launch_k3.template operator()<64, 128, 2, 4, Comb, 2, true, 8>();
                }
            };
            if (combine) { dispatch_k3.template operator()<true>(); }
            else { dispatch_k3.template operator()<false>(); }
        }
        off += sm;
    }
}

} // namespace

bool is_fp8_fast_hc(const common::HcMixWeightView& w, std::int32_t H, std::int32_t R) noexcept {
    if (w.down.qtype != QType::FP8_E4M3FN_ROW_BF16 || w.up.qtype != QType::FP8_E4M3FN_ROW_BF16) {
        return false;
    }
    if (w.inject && w.inject->qtype != QType::BF16 && w.inject->qtype != QType::FP8_E4M3FN_ROW_BF16) {
        return false;
    }
    return (H == 2048 && R == 256) || (H == 2560 && R == 320) || (H == 5120 && R == 640);
}

std::size_t hc_fp8_workspace_bytes(bool combine, bool has_inject, std::int32_t H, std::int32_t R,
                                   std::int32_t /*min_m*/, std::int32_t max_m, HcMixOptions opts,
                                   const common::ChipHardwareProfile& hw) {
    if (max_m <= 0) { return 0; }
    std::size_t peak = 0;

    const int regime_a_max = kRegimeAMaxM;
    const int a8_crossover = kA8CrossoverM;

    // Regime A peak
    {
        const std::size_t m = static_cast<std::size_t>(std::min(max_m, regime_a_max));
        std::size_t bytes =
            common::align_up<256U>(m * kStreams * (static_cast<std::size_t>(R) + (has_inject ? kStreams : 0)) * 4U);
        if (combine) {
            bytes += common::align_up<256U>(
                (H >= 4096) ? (m * kStreams * static_cast<std::size_t>(H) * 2U)
                            : (m * kStreams * 4U));
        }
        peak = std::max(peak, bytes);
    }
    // Regime B peak (A16Only)
    if (opts.policy != ActivationPolicy::AllowA8 && max_m > regime_a_max) {
        const int cap_b   = std::min(max_m, compute_hc_l2_slab(hw, H, R, false));
        const int parts   = (cap_b <= 32) ? 8 : 4;
        std::size_t bytes = common::align_up<256U>(
            static_cast<std::size_t>(parts) * cap_b * (static_cast<std::size_t>(R) + (has_inject ? kStreams : 0)) * 4U);
        if (combine) {
            bytes += common::align_up<256U>(static_cast<std::size_t>(cap_b) * kStreams * 4U);
        }
        if (cap_b > 32) {
            std::size_t b32 =
                common::align_up<256U>(8U * 32U * (static_cast<std::size_t>(R) + (has_inject ? kStreams : 0)) * 4U);
            if (combine) { b32 += common::align_up<256U>(32U * kStreams * 4U); }
            bytes = std::max(bytes, b32);
        }
        peak = std::max(peak, bytes);
    }
    // Regime C peak (AllowA8) — check slab_max and tile boundaries
    if (opts.policy == ActivationPolicy::AllowA8 && max_m >= a8_crossover) {
        const int slab_max  = compute_hc_l2_slab(hw, H, R, true);
        const auto check_sm = [&](int sm) {
            if (sm < a8_crossover) { return; }
            const bool use_cluster_fused =
            (R == 256) && ((hw.sm_count > 64 && sm >= 2048) || (hw.sm_count <= 64 && sm >= 192));
            const int d_bt = (sm <= 32) ? 16 : ((sm <= 128) ? 32 : ((sm >= 512 && R >= 512 && (R % 128 == 0)) ? 128 : 64));
            const int d_br = (sm <= 32) ? 32 : ((sm >= 512 && R >= 512 && (R % 128 == 0)) ? 128 : 64);
            const int sk   = use_cluster_fused ? 1 : choose_down_split_k(hw, sm, H, R, d_bt, d_br, 128);
            std::size_t b  = common::align_up<256U>(static_cast<std::size_t>(sm) * kStreams * H) +
                            common::align_up<256U>(static_cast<std::size_t>(sm) * 4U) +
                            common::align_up<256U>(static_cast<std::size_t>(sm) * R) +
                            common::align_up<256U>(static_cast<std::size_t>(sm) * 4U);
            if (!use_cluster_fused) {
                b += common::align_up<256U>(static_cast<std::size_t>(sk) * sm * R * 4U);
            }
            if (combine) { b += common::align_up<256U>(static_cast<std::size_t>(sm) * kStreams * 4U); }
            peak = std::max(peak, b);
        };
        const int hi = std::min(max_m, slab_max);
        check_sm(hi);
        for (int bnd : {32, 64, 128, 256, 384, 512, 1024, 2048, 4096}) {
            if (bnd <= hi) { check_sm(bnd); }
        }
    }
    return peak;
}

void launch_hc_fp8(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                   const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                   const common::HcMixWeightView& weights, WorkspaceArena& workspace, Tensor* updated_residual,
                   Tensor& x_out, float* next_injection_out,
                   const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                   const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const auto launch = [&]<int H, int R, bool HasInject>() {
        launch_fp8_shape<H, R, HasInject>(combine, input_or_res, block_output, injection,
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
        throw std::logic_error("launch_hc_fp8 called with unsupported geometry");
    }
}

} // namespace ninfer::ops::sm12x::residual::hc
