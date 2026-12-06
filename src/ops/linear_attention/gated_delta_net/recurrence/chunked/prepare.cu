#include "ops/linear_attention/gated_delta_net/recurrence/chunked/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/common/numeric/math.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/memory.cuh"

#include "ops/common/host/launch.h"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/packed.cuh"

#include "core/platform.h"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/chunk_prepare.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/plan.h"

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace {

#if NINFER_TARGET_SPARK
namespace staged {
struct PrepareShared {
    QkChunk qk;
    ControlChunk control;
    float prefix[kChunkSize];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

template <bool Normalize, class... Metadata>
__global__ __launch_bounds__(256,
                             2) void prepare_kernel(RecurrenceOperands args,
                                                    QkChunk* __restrict__ qk_workspace,
                                                    ControlChunk* __restrict__ control_workspace,
                                                    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed = sizeof...(Metadata) != 0;
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    int head, chunk, start, length;
    int packed_chunks = 0;
    if constexpr (Packed) {
        const auto& packed = (..., metadata);
        const unsigned c   = blockIdx.y + blockIdx.z * gridDim.y;
        if (c >= static_cast<unsigned>(packed.total_chunks)) return;
        const auto [s, first] = sequence_for_chunk(packed.index(), packed.chunked_segments, int(c));
        const int local_start = (int(c) - first) * kChunkSize;
        head                  = blockIdx.x;
        chunk                 = c;
        start                 = packed.segments.cu_seqlens[s] + local_start;
        length                = min(kChunkSize, packed.segments.lengths[s] - local_start);
        packed_chunks         = packed.total_chunks;
    } else {
        head   = blockIdx.x % args.value_heads;
        chunk  = blockIdx.x / args.value_heads;
        start  = chunk * kChunkSize;
        length = min(kChunkSize, args.tokens - start);
    }
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    const int row = tid / 16, col = (tid & 15) * 8;
    const auto qo =
        (static_cast<std::int64_t>(start + (Packed && row >= length ? 0 : row)) * args.qk_heads +
         qh) *
        kStateDim;

    float q[8]{}, k[8]{};
    if (row < length) {
        const uint4 qp = common::load_vec<uint4>(args.q + qo + col);
        const uint4 kp = common::load_vec<uint4>(args.k + qo + col);
        const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = __bfloat162float(qb[i]);
            k[i] = __bfloat162float(kb[i]);
        }
    }
    if constexpr (Normalize) {
        float qs = 0, ks = 0;
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = common::warp_sum<16>(qs);
        ks             = common::warp_sum<16>(ks);
        const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= qi;
            k[i] *= ki;
        }
    }
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm.qk.q[vector_index(row, col + i)] = __float2bfloat16_rn(q[i]);
        sm.qk.k[vector_index(row, col + i)] = __float2bfloat16_rn(k[i]);
    }
    if (tid < kChunkSize) {
        sm.control.key_prefix[tid]   = 0.F;
        sm.control.query_prefix[tid] = 0.F;
    }
    if (tid < kChunkSize) {
        const auto off = static_cast<std::int64_t>(start + (Packed && tid >= length ? 0 : tid)) *
                             args.value_heads +
                         head;
        float g      = tid < length ? args.g[off] : 0.0F;
        sm.beta[tid] = tid < length ? args.beta[off] : 0.0F;
#    pragma unroll
        for (int offset = 1; offset < kChunkSize; offset <<= 1) {
            const float previous = __shfl_up_sync(0xffffU, g, offset, kChunkSize);
            if (tid >= offset) g += previous;
        }
        sm.prefix[tid]         = g;
        sm.control.prefix[tid] = common::exp2_approx(g * common::kLog2E);
        const float last       = __shfl_sync(0xffffU, g, kChunkSize - 1, kChunkSize);
        sm.control.suffix[tid] = common::exp2_approx((last - g) * common::kLog2E);
    }
    __syncthreads();

    // Both products consume the same represented Q/K that recurrence will load.
    if (tid < 64) {
        const auto* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4]{};
#    pragma unroll
        for (int offset = 0; offset < kStateDim; offset += 16) {
            unsigned af[4];
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                   offset + (lane >> 4) * 8)));
#    pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned bf[2];
                common::ldmatrix_x2(
                    bf[0], bf[1],
                    common::smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7),
                                                             offset + ((lane >> 3) & 1) * 8)));
                common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2],
                                 af[3], bf[0], bf[1]);
            }
        }
#    pragma unroll
        for (int n = 0; n < 2; ++n) {
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8;
                const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                const float value =
                    r >= c ? acc[n][i] *
                                 common::exp2_approx((sm.prefix[r] - sm.prefix[c]) * common::kLog2E)
                           : 0.0F;
                if (tid < 32)
                    sm.lower[r * kChunkSize + c] = r > c ? sm.beta[r] * value : 0.0F;
                else
                    sm.control.mqk[square_index(r, c)] = value;
            }
        }
    }
    __syncthreads();
    if (tid < 32) {
        const int c = lane & 15;
#    pragma unroll
        for (int r = 0; r < kChunkSize; ++r) {
            float value = r == c ? 1.0F : 0.0F;
#    pragma unroll
            for (int j = 0; j < r; ++j)
                value = fmaf(-sm.lower[r * kChunkSize + j], sm.control.solve[square_index(j, c)],
                             value);
            if (lane < 16) sm.control.solve[square_index(r, c)] = value;
            __syncwarp();
        }
    }
    __syncthreads();
    sm.control.solve[square_index(row, tid & 15)] *= sm.beta[tid & 15];
    __syncthreads();

    const int chunks = Packed ? packed_chunks : chunk_count(args.tokens);
    auto* ctrl       = reinterpret_cast<uint4*>(control_workspace +
                                                static_cast<std::int64_t>(head) * chunks + chunk);
    const auto* src  = reinterpret_cast<const uint4*>(&sm.control);
    if (tid < sizeof(ControlChunk) / 16) ctrl[tid] = src[tid];
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#    pragma unroll
        for (int i = tid; i < sizeof(QkChunk) / 16; i += 256) dst[i] = data[i];
    }
}

} // namespace staged
#endif

template <bool Normalize, class... Metadata>
void launch_prepare_grid(bool direct, dim3 grid, const RecurrenceOperands& args, QkChunk* qk,
                         ControlChunk* control, cudaStream_t stream, const Metadata&... metadata) {
#if NINFER_TARGET_SPARK
    if (!direct) {
        staged::prepare_kernel<Normalize, Metadata...>
            <<<grid, 256, 0, stream>>>(args, qk, control, metadata...);
        return;
    }
#endif
    register_direct::prepare_kernel<Normalize, Metadata...>
        <<<grid, 256, 0, stream>>>(args, qk, control, metadata...);
}

constexpr int kScanThreads = 256;

__global__ void build_chunk_index_kernel(RaggedSegments segments, int first_chunked,
                                         ChunkIndexEntry* index) {
    build_chunk_index<kScanThreads>(segments, first_chunked, index);
}

} // namespace

void launch_build_chunk_index(RaggedSegments segments, int first_chunked, ChunkIndexEntry* index,
                              cudaStream_t stream) {
    build_chunk_index_kernel<<<1, kScanThreads, 0, stream>>>(segments, first_chunked, index);
    CUDA_CHECK(cudaGetLastError());
}

bool launch_mixed_prepare(const RecurrenceOperands& args, const PackedChunks& packed, QkChunk* qk,
                          ControlChunk* control, bool normalize_qk, cudaStream_t stream) {
    if (args.qk_heads == 16 && args.value_heads == 32) {
        constexpr int stripes = kStateDim / (8 * kDvPerWarp);
        const int extra       = (packed.segments.count - packed.chunked_segments) * stripes *
                          (args.value_heads / args.qk_heads);
        const int tasks = packed.total_chunks + extra;
        const int rows  = std::min(tasks, common::kCudaGridYLimit);
        const dim3 grid(args.qk_heads, rows, common::div_up(tasks, rows));
        const register_direct::MixedChunks mixed{
            packed, HeadMap::of(args.qk_heads, args.value_heads), static_cast<unsigned>(extra)};
        if (normalize_qk)
            register_direct::prepare_kernel<true, register_direct::MixedChunks>
                <<<grid, 256, 0, stream>>>(args, qk, control, mixed);
        else
            register_direct::prepare_kernel<false, register_direct::MixedChunks>
                <<<grid, 256, 0, stream>>>(args, qk, control, mixed);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    return false;
}

void launch_prepare_ragged(const RecurrenceOperands& args, const PackedChunks& packed, QkChunk* qk,
                           ControlChunk* control, bool normalize_qk, cudaStream_t stream) {
    const int rows    = std::min(packed.total_chunks, common::kCudaGridYLimit);
    const bool direct = uses_register_direct(args.qk_heads, args.value_heads);
    const dim3 grid(direct ? args.qk_heads : args.value_heads, rows,
                    common::div_up(packed.total_chunks, rows));
    if (normalize_qk)
        launch_prepare_grid<true>(direct, grid, args, qk, control, stream, packed);
    else
        launch_prepare_grid<false>(direct, grid, args, qk, control, stream, packed);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prepare(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                    bool normalize_qk, cudaStream_t stream) {
    const bool direct     = uses_register_direct(args.qk_heads, args.value_heads);
    const auto heads      = direct ? args.qk_heads : args.value_heads;
    const unsigned blocks = static_cast<unsigned>(std::int64_t(heads) * chunk_count(args.tokens));
    if (normalize_qk)
        launch_prepare_grid<true>(direct, blocks, args, qk, control, stream);
    else
        launch_prepare_grid<false>(direct, blocks, args, qk, control, stream);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gated_delta_net::chunked
