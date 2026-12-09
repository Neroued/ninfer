#include "ops/shared/sm12x/linear_attention/kda/launch.h"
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
using chunked::kChunkSize;
using chunked::KdaChunk;
using chunked::kHeadDim;
using chunked::vector_index;

struct alignas(256) KdaPrepareShared {
    KdaChunk packet;
    __nv_bfloat16 ki[kChunkSize * kHeadDim];
    float prefix[kChunkSize * kHeadDim];
    float last[kHeadDim];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

template <bool Normalize, bool Ragged>
__global__ __launch_bounds__(256, 3) void kda_chunk_prepare_kernel(
    const __grid_constant__ KdaKernelArgs args, KdaChunk* __restrict__ kda_ws,
    std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
    const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* __restrict__ ragged_header,
    const common::RaggedChunkEntry* __restrict__ ragged_entries) {
    if constexpr (Ragged) { pdl::wait_for_dependencies(); }

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = lane >> 4;
    const int slane = lane & 15;

    const int head        = static_cast<int>(blockIdx.x);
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

    __shared__ KdaPrepareShared sm;

    const int group = args.value_heads / args.qk_heads;
    const int qh    = head / group;
    const int row   = tid >> 4;
    const int col   = (tid & 15) << 3;

    const auto* q_p    = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p    = static_cast<const __nv_bfloat16*>(args.k);
    const auto* g_p    = static_cast<const __nv_bfloat16*>(args.g);
    const auto* beta_p = static_cast<const __nv_bfloat16*>(args.beta);

    float q[8]{};
    float k[8]{};
    float log2_a[8]{};
    if (row < tok_len) {
        const std::int64_t tc = static_cast<std::int64_t>(tok_start + row);
        const std::int64_t qo = (tc * args.qk_heads + qh) * kHeadDim + col;
        const std::int64_t go = (tc * args.value_heads + head) * kHeadDim + col;
        const uint4 qp        = common::load_vec<uint4>(q_p + qo);
        const uint4 kp        = common::load_vec<uint4>(k_p + qo);
        const uint4 gp        = common::load_vec<uint4>(g_p + go);
        const auto* qb        = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb        = reinterpret_cast<const __nv_bfloat16*>(&kp);
        const auto* gb        = reinterpret_cast<const __nv_bfloat16*>(&gp);
        const float4 db0      = common::load_vec<float4>(args.dt_bias + head * kHeadDim + col);
        const float4 db1      = common::load_vec<float4>(args.dt_bias + head * kHeadDim + col + 4);
        const float db[8]{db0.x, db0.y, db0.z, db0.w, db1.x, db1.y, db1.z, db1.w};
        const float a_scale   = expf(args.a_log[head]);
        const float lb_log2e  = args.lower_bound * common::kLog2E;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i]      = __bfloat162float(qb[i]);
            k[i]      = __bfloat162float(kb[i]);
            log2_a[i] = lb_log2e * common::sigmoid_approx(a_scale * (__bfloat162float(gb[i]) + db[i]));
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
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= qi;
            k[i] *= ki;
        }
    }

    common::store_vec(sm.prefix + row * kHeadDim + col,
                      make_float4(log2_a[0], log2_a[1], log2_a[2], log2_a[3]));
    common::store_vec(sm.prefix + row * kHeadDim + col + 4,
                      make_float4(log2_a[4], log2_a[5], log2_a[6], log2_a[7]));
    if (tid < kChunkSize) {
        const std::int64_t bo =
            static_cast<std::int64_t>(tok_start + (tid < tok_len ? tid : 0)) * args.value_heads +
            head;
        sm.beta[tid] = (tid < tok_len) ? common::sigmoid_approx(__bfloat162float(beta_p[bo])) : 0.0F;
    }
    __syncthreads();

    if (tid < kHeadDim) {
        float acc = 0.0F;
#pragma unroll
        for (int r = 0; r < kChunkSize; ++r) {
            acc += sm.prefix[r * kHeadDim + tid];
            sm.prefix[r * kHeadDim + tid] = acc;
        }
        sm.last[tid]         = acc;
        sm.packet.gamma[tid] = common::exp2_approx_ftz(acc);
    }
    __syncthreads();

    const float4 p0 = common::load_vec<float4>(sm.prefix + row * kHeadDim + col);
    const float4 p1 = common::load_vec<float4>(sm.prefix + row * kHeadDim + col + 4);
    const float4 l0 = common::load_vec<float4>(sm.last + col);
    const float4 l1 = common::load_vec<float4>(sm.last + col + 4);
    const float gp[8]{p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const float gl[8]{l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};

    uint4 kd_v, qd_v, ki_v, kr_v;
    auto* kdw = reinterpret_cast<unsigned*>(&kd_v);
    auto* qdw = reinterpret_cast<unsigned*>(&qd_v);
    auto* kiw = reinterpret_cast<unsigned*>(&ki_v);
    auto* krw = reinterpret_cast<unsigned*>(&kr_v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c0    = 2 * i;
        const int c1    = 2 * i + 1;
        const float d0  = common::exp2_approx_ftz(gp[c0]);
        const float d1  = common::exp2_approx_ftz(gp[c1]);
        const float id0 = common::exp2_approx_ftz(-gp[c0]);
        const float id1 = common::exp2_approx_ftz(-gp[c1]);
        const float r0  = common::exp2_approx_ftz(gl[c0] - gp[c0]);
        const float r1  = common::exp2_approx_ftz(gl[c1] - gp[c1]);
        kdw[i]          = common::pack_bf16x2(k[c0] * d0, k[c1] * d1);
        qdw[i]          = common::pack_bf16x2(q[c0] * d0, q[c1] * d1);
        kiw[i]          = common::pack_bf16x2(k[c0] * id0, k[c1] * id1);
        krw[i]          = common::pack_bf16x2(k[c0] * r0, k[c1] * r1);
    }
    const int idx = vector_index(row, col);
    common::store_vec(sm.packet.kd + idx, kd_v);
    common::store_vec(sm.packet.qd + idx, qd_v);
    common::store_vec(sm.ki + idx, ki_v);
    common::store_vec(sm.packet.kr + idx, kr_v);
    __syncthreads();

    if (warp < 4) {
        const bool is_q = (warp >= 2);
        const int c0    = (warp & 1) * 8;
        const auto* lhs = is_q ? sm.packet.qd : sm.packet.kd;
        float acc[4]{};
#pragma unroll
        for (int kk = 0; kk < kHeadDim; kk += 16) {
            unsigned af[4], bf[2];
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(lhs + vector_index(lane & 15, kk + (lane >> 4) * 8)));
            common::ldmatrix_x2(
                bf[0], bf[1],
                common::smem_addr(sm.ki +
                                  vector_index(c0 + (lane & 7), kk + ((lane >> 3) & 1) * 8)));
            common::mma_bf16(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3], bf[0],
                             bf[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = (lane >> 2) + (i >> 1) * 8;
            const int c = c0 + (lane & 3) * 2 + (i & 1);
            if (!is_q) {
                sm.lower[r * kChunkSize + c] = (r > c) ? (sm.beta[r] * acc[i]) : 0.0F;
            } else {
                sm.packet.mqk[control_fragment_index(r, c)] = (r >= c) ? acc[i] : 0.0F;
            }
        }
    }
    __syncthreads();

    const int inv_r       = tid >> 4;
    const unsigned mask16 = sub == 0 ? 0x0000ffffU : 0xffff0000U;
    float val             = (slane == inv_r) ? 1.0F : 0.0F;
    for (int j = inv_r; j > 0; --j) {
        const float coeff = __shfl_sync(mask16, val, j, 16);
        val               = fmaf(-coeff, sm.lower[j * kChunkSize + slane], val);
    }
    sm.packet.solve[control_fragment_index(inv_r, slane)] = val * sm.beta[slane];
    __syncthreads();

    auto* dst = reinterpret_cast<uint4*>(
        kda_ws + static_cast<std::int64_t>(head) * win_chunk_count + local_chunk);
    const auto* src = reinterpret_cast<const uint4*>(&sm.packet);
#pragma unroll
    for (int i = tid; i < static_cast<int>(sizeof(KdaChunk) / 16); i += 256) { dst[i] = src[i]; }

    pdl::trigger_dependents();
}

} // namespace

void launch_kda_build_ragged_index(const std::int32_t* cu_seqlens, std::int32_t num_seqs,
                                   std::int32_t first_chunked, common::RaggedChunkHeader* header,
                                   std::int32_t* short_segments,
                                   common::RaggedChunkEntry* chunked_entries, cudaStream_t stream) {
    launch_build_ragged_chunk_index(cu_seqlens, num_seqs, first_chunked, header, short_segments,
                                    chunked_entries, stream);
}

void launch_kda_chunk_prepare_internal(const KdaKernelArgs& args, chunked::KdaChunk* kda_ws,
                                       std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
                                       bool ragged, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* ragged_header,
                                       const common::RaggedChunkEntry* ragged_entries,
                                       cudaStream_t stream) {
    const int gy = std::min(win_chunk_count, 65535);
    const int gz = common::div_up(win_chunk_count, gy);
    const dim3 grid(static_cast<unsigned>(args.value_heads), static_cast<unsigned>(gy),
                    static_cast<unsigned>(gz));
    if (ragged) {
        const auto submit = [&]<bool Norm>() {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(256), 0, stream}, kda_chunk_prepare_kernel<Norm, true>, args, kda_ws,
                win_chunk_begin, win_chunk_count, cu_seqlens, ragged_header, ragged_entries));
        };
        if (args.normalize_qk) submit.template operator()<true>();
        else submit.template operator()<false>();
    } else {
        if (args.normalize_qk) {
            kda_chunk_prepare_kernel<true, false><<<grid, 256, 0, stream>>>(
                args, kda_ws, win_chunk_begin, win_chunk_count, nullptr, nullptr, nullptr);
        } else {
            kda_chunk_prepare_kernel<false, false><<<grid, 256, 0, stream>>>(
                args, kda_ws, win_chunk_begin, win_chunk_count, nullptr, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
