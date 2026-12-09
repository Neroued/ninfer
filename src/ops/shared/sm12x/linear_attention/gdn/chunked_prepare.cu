#include "ops/shared/sm12x/linear_attention/gdn/launch.h"
#include "ninfer/core/pdl.cuh"
#include "ops/common/numeric/math.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/linear_attention/core/ragged_index.cuh"
#include "ops/shared/sm12x/linear_attention/core/register_chunked.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

using chunked::control_fragment_index;
using chunked::GdnControlChunk;
using chunked::GdnQkChunk;
using chunked::kChunkSize;
using chunked::kHeadDim;
using chunked::vector_index;

// Compact SMEM layout (~18 KiB -> high CTA residency!).
// All 8 warps compute up to 8 value heads in parallel with zero per-head __syncthreads()!
struct alignas(256) GdnPrepareShared {
    GdnQkChunk qk;                    // 8192 B
    float query_scale[kChunkSize];    // 64 B
    float key_scale[kChunkSize];      // 64 B
    float kk[kChunkSize * kChunkSize];     // 1024 B
    float qk_dot[kChunkSize * kChunkSize]; // 1024 B
    float prefix[8][kChunkSize];      // 512 B
    float beta[8][kChunkSize];        // 512 B
    float lower[8][kChunkSize * kChunkSize]; // 8192 B
};

template <bool Normalize, bool Ragged>
__global__ __launch_bounds__(256, 3) void gdn_chunk_prepare_kernel(
    const __grid_constant__ GdnKernelArgs args, GdnQkChunk* __restrict__ qk_ws,
    GdnControlChunk* __restrict__ ctrl_ws, std::int32_t win_chunk_begin,
    std::int32_t win_chunk_count, const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* __restrict__ ragged_header,
    const common::RaggedChunkEntry* __restrict__ ragged_entries) {
    if constexpr (Ragged) { pdl::wait_for_dependencies(); }

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = lane >> 4;
    const int slane = lane & 15;

    const int qh          = static_cast<int>(blockIdx.x);
    const int local_chunk = static_cast<int>(blockIdx.y + blockIdx.z * gridDim.y);
    if (local_chunk >= win_chunk_count) { return; }

    int tok_start = 0;
    int tok_len   = 0;
    if constexpr (Ragged) {
        const int total_chunks = ragged_header->total_chunks;
        const int global_chunk = win_chunk_begin + local_chunk;
        if (global_chunk >= total_chunks) { return; }
        const auto entry      = find_ragged_chunk_entry(ragged_entries, ragged_header->num_chunked,
                                                        global_chunk);
        const int local_start = (global_chunk - entry.first_chunk) * kChunkSize;
        const int seg_len     = cu_seqlens[entry.segment + 1] - entry.token_begin;
        tok_start             = entry.token_begin + local_start;
        tok_len               = min(kChunkSize, seg_len - local_start);
    } else {
        const int global_chunk = win_chunk_begin + local_chunk;
        tok_start              = global_chunk * kChunkSize;
        if (tok_start >= args.width) { return; }
        tok_len = min(kChunkSize, args.width - tok_start);
    }

    __shared__ GdnPrepareShared sm;

    // 1. Load 16x128 Q & K once per Q/K head, apply lossless power-of-two L2 rescaling.
    const int row = tid >> 4;
    const int col = (tid & 15) << 3;
    const auto* q_p = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p = static_cast<const __nv_bfloat16*>(args.k);

    float q[8]{};
    float k[8]{};
    if (row < tok_len) {
        const std::int64_t qo =
            (static_cast<std::int64_t>(tok_start + row) * args.qk_heads + qh) * kHeadDim + col;
        const uint4 qp = common::load_vec<uint4>(q_p + qo);
        const uint4 kp = common::load_vec<uint4>(k_p + qo);
        const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = __bfloat162float(qb[i]);
            k[i] = __bfloat162float(kb[i]);
        }
    }
    if constexpr (Normalize) {
        float qs = 0.0F, ks = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = common::warp_sum<16>(qs);
        ks             = common::warp_sum<16>(ks);
        const float qi = rsqrtf(qs + common::kLinearQkL2NormEps);
        const float ki = rsqrtf(ks + common::kLinearQkL2NormEps);
        // Power-of-two scale keeps exact BF16 significands; fold mantissa losslessly in FP32!
        const auto pow2 = [](float inv) {
            return __uint_as_float(__float_as_uint(inv) & 0x7f800000U);
        };
        const auto mantissa = [](float inv) {
            return __uint_as_float((__float_as_uint(inv) & 0x007fffffU) | 0x3f800000U);
        };
        if (col == 0) {
            sm.query_scale[row] = mantissa(qi);
            sm.key_scale[row]   = mantissa(ki);
        }
        const float qp2 = pow2(qi);
        const float kp2 = pow2(ki);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= qp2;
            k[i] *= kp2;
        }
    } else if (col == 0) {
        sm.query_scale[row] = 1.0F;
        sm.key_scale[row]   = 1.0F;
    }

    uint4 qv, kv;
    auto* qw = reinterpret_cast<unsigned*>(&qv);
    auto* kw = reinterpret_cast<unsigned*>(&kv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qw[i] = common::pack_bf16x2(q[2 * i], q[2 * i + 1]);
        kw[i] = common::pack_bf16x2(k[2 * i], k[2 * i + 1]);
    }
    auto& qk_pkt  = qk_ws[static_cast<std::int64_t>(qh) * win_chunk_count + local_chunk];
    const int idx = vector_index(row, col);
    common::store_vec(sm.qk.q + idx, qv);
    common::store_vec(sm.qk.k + idx, kv);
    common::store_vec(qk_pkt.q + idx, qv);
    common::store_vec(qk_pkt.k + idx, kv);
    __syncthreads();

    // 2. Form both 16x16 Gram matrices once per Q/K head (4 warps in parallel).
    if (warp < 4) {
        const bool is_q = warp >= 2;
        const int c0    = (warp & 1) * 8;
        const auto* lhs = is_q ? sm.qk.q : sm.qk.k;
        float acc[4]{};
#pragma unroll
        for (int kk = 0; kk < kHeadDim; kk += 16) {
            unsigned af[4], bf[2];
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(lhs + vector_index(lane & 15, kk + (lane >> 4) * 8)));
            common::ldmatrix_x2(
                bf[0], bf[1],
                common::smem_addr(sm.qk.k +
                                  vector_index(c0 + (lane & 7), kk + ((lane >> 3) & 1) * 8)));
            common::mma_bf16(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3], bf[0],
                             bf[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = (lane >> 2) + (i >> 1) * 8;
            const int c = c0 + (lane & 3) * 2 + (i & 1);
            (is_q ? sm.qk_dot : sm.kk)[r * kChunkSize + c] =
                acc[i] * (is_q ? sm.query_scale[r] : sm.key_scale[r]) * sm.key_scale[c];
        }
    }
    __syncthreads();

    // 3. 8-Warp parallel per-value-head ControlChunk computation (zero per-head CTA barrier!).
    //    For G = 1, 2, 3, 4 (Qwen3.5/Qwen4), ALL heads finish in ONE single pass!
    const int group = args.value_heads / args.qk_heads;
    for (int base = 0; base < group; base += 8) {
        const int g_idx = base + warp;
        if (g_idx < group) {
            const int head = qh * group + g_idx;
            auto* ctrl     = ctrl_ws + static_cast<std::int64_t>(head) * win_chunk_count + local_chunk;

            // Prefix sum G_i over 16 lanes in sub == 0
            if (lane < kChunkSize) {
                const std::int64_t off =
                    static_cast<std::int64_t>(tok_start + (lane < tok_len ? lane : 0)) *
                        args.value_heads +
                    head;
                float gate           = (lane < tok_len) ? args.g[off] : 0.0F;
                sm.beta[warp][lane]  = (lane < tok_len) ? args.beta[off] : 0.0F;
#pragma unroll
                for (int stride = 1; stride < 16; stride <<= 1) {
                    const float prev = __shfl_up_sync(0xffffU, gate, stride, 16);
                    if (lane >= stride) { gate += prev; }
                }
                sm.prefix[warp][lane]   = gate;
                const float pref        = common::exp2_approx(gate * common::kLog2E);
                ctrl->prefix[lane]      = pref;
                ctrl->key_prefix[lane]  = pref * sm.key_scale[lane];
                ctrl->query_prefix[lane] = pref * sm.query_scale[lane];
                const float last        = __shfl_sync(0xffffU, gate, 15, 16);
                ctrl->suffix[lane] =
                    common::exp2_approx((last - gate) * common::kLog2E) * sm.key_scale[lane];
            }
            __syncwarp();

            // Build lower-triangular L and Mqk (32 lanes x 8 iters = 256 entries)
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int e = it * 32 + lane;
                const int r = e >> 4;
                const int c = e & 15;
                const float decay =
                    (r >= c) ? common::exp2_approx((sm.prefix[warp][r] - sm.prefix[warp][c]) *
                                                   common::kLog2E)
                             : 0.0F;
                sm.lower[warp][e] = (r > c) ? (sm.beta[warp][r] * sm.kk[e] * decay) : 0.0F;
                ctrl->mqk[control_fragment_index(r, c)] = sm.qk_dot[e] * decay;
            }
            __syncwarp();

            // Warp-local 16x16 lower-triangular inverse (I + L)^{-1} diag(beta)
            // Two 16-lane subgroups compute 8 rows each purely in registers!
            const unsigned mask16 = sub == 0 ? 0x0000ffffU : 0xffff0000U;
            const float beta_c    = sm.beta[warp][slane];
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = sub * 8 + it;
                float val   = (slane == r) ? 1.0F : 0.0F;
                for (int j = r; j > 0; --j) {
                    const float coeff = __shfl_sync(mask16, val, j, 16);
                    val               = fmaf(-coeff, sm.lower[warp][j * 16 + slane], val);
                }
                ctrl->solve[control_fragment_index(r, slane)] = val * beta_c;
            }
        }
        __syncwarp();
    }
    pdl::trigger_dependents();
}

} // namespace

void launch_gdn_build_ragged_index(const std::int32_t* cu_seqlens, std::int32_t num_seqs,
                                   std::int32_t first_chunked, common::RaggedChunkHeader* header,
                                   std::int32_t* short_segments,
                                   common::RaggedChunkEntry* chunked_entries, cudaStream_t stream) {
    launch_build_ragged_chunk_index(cu_seqlens, num_seqs, first_chunked, header, short_segments,
                                    chunked_entries, stream);
}

void launch_gdn_chunk_prepare_internal(const GdnKernelArgs& args, chunked::GdnQkChunk* qk_ws,
                                       chunked::GdnControlChunk* ctrl_ws,
                                       std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
                                       bool ragged, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* ragged_header,
                                       const common::RaggedChunkEntry* ragged_entries,
                                       cudaStream_t stream) {
    const int gy = std::min(win_chunk_count, 65535);
    const int gz = common::div_up(win_chunk_count, gy);
    const dim3 grid(static_cast<unsigned>(args.qk_heads), static_cast<unsigned>(gy),
                    static_cast<unsigned>(gz));
    if (ragged) {
        const auto submit = [&]<bool Norm>() {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(256), 0, stream}, gdn_chunk_prepare_kernel<Norm, true>, args, qk_ws,
                ctrl_ws, win_chunk_begin, win_chunk_count, cu_seqlens, ragged_header,
                ragged_entries));
        };
        if (args.normalize_qk) submit.template operator()<true>();
        else submit.template operator()<false>();
    } else {
        if (args.normalize_qk) {
            gdn_chunk_prepare_kernel<true, false><<<grid, 256, 0, stream>>>(
                args, qk_ws, ctrl_ws, win_chunk_begin, win_chunk_count, nullptr, nullptr, nullptr);
        } else {
            gdn_chunk_prepare_kernel<false, false><<<grid, 256, 0, stream>>>(
                args, qk_ws, ctrl_ws, win_chunk_begin, win_chunk_count, nullptr, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
