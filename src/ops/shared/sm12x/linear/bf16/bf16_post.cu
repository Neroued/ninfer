#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/candidates/candidates_common.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"

#include <algorithm>
#include <climits>

namespace ninfer::ops::sm12x {
namespace {
// ============================================================================
// Standalone Post-Projection SwiGLU & Candidates Reduction Kernels
// (Used when direct fused epilogue is unavailable or for non-aligned half_n)
// ============================================================================
__global__ void swiglu_from_gate_up_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                                            __nv_bfloat16* __restrict__ out,
                                                            std::int32_t half_n, std::int32_t tokens,
                                                            float clamp_limit) {
    const std::int32_t vec_n = half_n >> 3;
    const std::int32_t vi    = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t t     = static_cast<std::int32_t>(blockIdx.y);
    if (vi >= vec_n || t >= tokens) { return; }
    const std::int64_t g_off = (static_cast<std::int64_t>(t) * (2 * half_n) + (vi << 3)) >> 3;
    const std::int64_t u_off = g_off + vec_n;
    const std::int64_t o_off = static_cast<std::int64_t>(t) * vec_n + vi;
    const uint4 gv           = reinterpret_cast<const uint4*>(gate_up)[g_off];
    const uint4 uv           = reinterpret_cast<const uint4*>(gate_up)[u_off];
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf = __bfloat1622float2(g2[i]);
        const float2 uf = __bfloat1622float2(u2[i]);
        o2[i] = __floats2bfloat162_rn(swiglu_scalar(gf.x, uf.x, clamp_limit),
                                      swiglu_scalar(gf.y, uf.y, clamp_limit));
    }
    reinterpret_cast<uint4*>(out)[o_off] = ov;
}

__global__ void swiglu_from_gate_up_bf16_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                                       __nv_bfloat16* __restrict__ out,
                                                       std::int32_t half_n, std::int32_t tokens,
                                                       float clamp_limit) {
    const std::int64_t total = static_cast<std::int64_t>(half_n) * tokens;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int32_t t   = static_cast<std::int32_t>(idx / half_n);
        const std::int32_t row = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(t) * half_n);
        const std::int64_t base = static_cast<std::int64_t>(t) * (2 * half_n);
        const float g = __bfloat162float(gate_up[base + row]);
        const float u = __bfloat162float(gate_up[base + half_n + row]);
        out[static_cast<std::int64_t>(t) * half_n + row] =
            __float2bfloat16_rn(swiglu_scalar(g, u, clamp_limit));
    }
}

// Candidate reduction from BF16 or FP32 logits [N, T] -> I64 out_keys.
// One CTA per token for small/medium N, or striped 2-stage for huge vocab (248K).
__global__ void candidates_top1_lse_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int64_t* __restrict__ out_keys,
    std::int32_t rows, std::int32_t tokens, std::int32_t token_begin, std::int32_t token_domain,
    const std::int32_t* __restrict__ row_to_global_ids, bool with_lse) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const __nv_bfloat16* col = logits + static_cast<std::int64_t>(t) * rows;

    unsigned long long best_key = 0ULL;
    for (int r = static_cast<int>(threadIdx.x); r < rows; r += static_cast<int>(blockDim.x)) {
        const std::int32_t gid = row_to_global_ids ? row_to_global_ids[r] : (token_begin + r);
        if (!row_to_global_ids && gid >= token_domain) { continue; }
        if (gid == INT_MAX) { continue; }
        const float val = __bfloat162float(col[r]);
        const unsigned long long k =
            static_cast<unsigned long long>(common::score_id_order_key(val, gid));
        if (k > best_key) { best_key = k; }
    }

    __shared__ unsigned long long s_keys[32];
    const unsigned long long win = common::block_reduce_max_key(best_key, s_keys);

    if (!with_lse) {
        if (threadIdx.x == 0) { out_keys[t] = static_cast<std::int64_t>(win); }
        return;
    }

    __shared__ float max_score;
    if (threadIdx.x == 0) {
        max_score = win == 0 ? -CUDART_INF_F : common::score_from_order_key(win);
        out_keys[static_cast<std::int64_t>(t) * 2] = static_cast<std::int64_t>(win);
    }
    __syncthreads();
    const double global_max = max_score;
    if (isinf(global_max)) {
        if (threadIdx.x == 0) {
            out_keys[static_cast<std::int64_t>(t) * 2 + 1] = __double_as_longlong(global_max);
        }
        return;
    }

    __shared__ double s_vals[32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    double local_sum = 0.0;
    for (int r = static_cast<int>(threadIdx.x); r < rows; r += static_cast<int>(blockDim.x)) {
        const std::int32_t gid = row_to_global_ids ? row_to_global_ids[r] : (token_begin + r);
        if (!row_to_global_ids && gid >= token_domain) { continue; }
        if (gid == INT_MAX) { continue; }
        const double val = static_cast<double>(__bfloat162float(col[r]));
        if (!isnan(val)) { local_sum += exp(val - global_max); }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffffU, local_sum, offset);
    }
    if (lane == 0) { s_vals[warp] = local_sum; }
    __syncthreads();
    if (warp == 0) {
        double v = (lane < static_cast<int>(blockDim.x >> 5)) ? s_vals[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, offset);
        }
        if (lane == 0) {
            const double lse = global_max + log(v);
            out_keys[static_cast<std::int64_t>(t) * 2 + 1] = __double_as_longlong(lse);
        }
    }
}

__global__ void candidates_topk_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int64_t* __restrict__ out_keys,
    std::int32_t rows, std::int32_t tokens, std::int32_t k, std::int32_t token_begin,
    std::int32_t token_domain, const std::int32_t* __restrict__ row_to_global_ids) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const __nv_bfloat16* col = logits + static_cast<std::int64_t>(t) * rows;

    __shared__ unsigned long long s_keys[32];
    __shared__ unsigned long long s_selected[64];

    for (int rank = 0; rank < k; ++rank) {
        unsigned long long best = 0ULL;
        for (int r = static_cast<int>(threadIdx.x); r < rows; r += static_cast<int>(blockDim.x)) {
            const std::int32_t gid = row_to_global_ids ? row_to_global_ids[r] : (token_begin + r);
            if (!row_to_global_ids && gid >= token_domain) { continue; }
            if (gid == INT_MAX) { continue; }
            const unsigned long long key = static_cast<unsigned long long>(
                common::score_id_order_key(__bfloat162float(col[r]), gid));
            if (rank == 0 || key < s_selected[rank - 1]) {
                if (key > best) { best = key; }
            }
        }
        const unsigned long long win = common::block_reduce_max_key(best, s_keys);
        if (threadIdx.x == 0) {
            s_selected[rank] = win;
            out_keys[static_cast<std::int64_t>(t) * k + rank] = static_cast<std::int64_t>(win);
        }
        __syncthreads();
    }
}

// BF16 logits have only 16 significant order bits. Within a contiguous
// 2048-row chunk the remaining 16 bits can encode the local tie breaker.
// Each warp selects its own prefix with native 32-bit max reductions.
// A single CTA barrier then suffices to merge all eight prefixes.
__global__ void candidates_topk_compact_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int64_t* __restrict__ partials,
    int rows, int k, int token_begin, int token_domain) {
    constexpr int kChunk = 2048;
    constexpr int kWarps = 8;
    constexpr int kThreads = kWarps * 32;
    const int chunk = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int row0 = chunk * kChunk;
    const int count = min(kChunk, min(rows, token_domain - token_begin) - row0);
    const auto* col = logits + static_cast<std::int64_t>(t) * rows + row0;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    unsigned keys[kChunk / kThreads];
#pragma unroll
    for (int i = 0; i < kChunk / kThreads; ++i) {
        const int r = i * kThreads + tid;
        unsigned key = 0;
        if (r < count) {
            const float value = __bfloat162float(col[r]);
            if (!isnan(value)) {
                key = (common::ordered_score_bits(value) & 0xffff0000U) | (0xffffU - r);
            }
        }
        keys[i] = key;
    }
    unsigned chosen = 0;
    for (int rank = 0; rank < k; ++rank) {
        unsigned best = 0;
#pragma unroll
        for (auto key : keys) { best = max(best, key); }
        const unsigned winner = __reduce_max_sync(0xffffffffU, best);
        if (lane == rank) { chosen = winner; }
#pragma unroll
        for (auto& key : keys) {
            if (key == winner) { key = 0; }
        }
    }
    __shared__ std::uint64_t warp_keys[kWarps][32];
    std::uint64_t key = 0;
    if (chosen != 0) {
        // Negative scores are complemented by ordered_score_bits, so
        // their implicit low mantissa bits are ones in the order key.
        const unsigned bits = (chosen & 0xffff0000U) | ((chosen >> 31) ? 0U : 0xffffU);
        const unsigned id = token_begin + row0 + (0xffffU - (chosen & 0xffffU));
        key = (static_cast<std::uint64_t>(bits) << 32) | (0xffffffffU - id);
    }
    warp_keys[warp][lane] = key;
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            key = candidates::warp_bitonic_merge_sorted_desc_32(key, warp_keys[w][lane], lane);
        }
        if (lane < k) {
            const auto group = static_cast<std::int64_t>(t) * gridDim.x + chunk;
            partials[group * k + lane] = static_cast<std::int64_t>(key);
        }
    }
}

// 2-stage parallel register-cached Top-K for large vocabularies (e.g. N=248320):
// Stage 1: grid=(chunks, tokens), block=256, each chunk owns <=2048 rows (<=8 keys/thread in regs).
// Reads logits from global memory ONCE, then extracts top-k per chunk purely in registers.
__global__ void candidates_topk_stage1_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int64_t* __restrict__ partials,
    std::int32_t rows, std::int32_t tokens, std::int32_t k, std::int32_t chunks,
    std::int32_t token_begin, std::int32_t token_domain,
    const std::int32_t* __restrict__ row_to_global_ids) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || t >= tokens) { return; }

    const __nv_bfloat16* col = logits + static_cast<std::int64_t>(t) * rows;
    const int r_begin        = chunk * 2048;
    const int r_end          = min(rows, r_begin + 2048);

    unsigned long long my_keys[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r            = r_begin + i * 256 + static_cast<int>(threadIdx.x);
        unsigned long long key = 0ULL;
        if (r < r_end) {
            const std::int32_t gid = row_to_global_ids ? row_to_global_ids[r] : (token_begin + r);
            if (!((!row_to_global_ids && gid >= token_domain) || gid == INT_MAX)) {
                key = static_cast<unsigned long long>(
                    common::score_id_order_key(__bfloat162float(col[r]), gid));
            }
        }
        my_keys[i] = key;
    }

    __shared__ unsigned long long s_keys[32];
    __shared__ unsigned long long s_prev;
    std::int64_t* dst =
        partials + (static_cast<std::int64_t>(t) * chunks + chunk) * k;

    for (int rank = 0; rank < k; ++rank) {
        const unsigned long long bound = (rank == 0) ? ~0ULL : s_prev;
        unsigned long long best        = 0ULL;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned long long key = my_keys[i];
            if (key != 0ULL && (rank == 0 || key < bound) && key > best) { best = key; }
        }
        const unsigned long long win = common::block_reduce_max_key(best, s_keys);
        if (threadIdx.x == 0) {
            s_prev    = win;
            dst[rank] = static_cast<std::int64_t>(win);
        }
        __syncthreads();
    }
}

__global__ void candidates_topk_stage2_merge_kernel(
    const std::int64_t* __restrict__ partials, std::int64_t* __restrict__ out_keys,
    std::int32_t total_partials, std::int32_t tokens, std::int32_t k) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const std::int64_t* src = partials + static_cast<std::int64_t>(t) * total_partials;

    __shared__ unsigned long long s_keys[32];
    __shared__ unsigned long long s_prev;

    for (int rank = 0; rank < k; ++rank) {
        const unsigned long long bound = (rank == 0) ? ~0ULL : s_prev;
        unsigned long long best        = 0ULL;
        for (int i = static_cast<int>(threadIdx.x); i < total_partials;
             i += static_cast<int>(blockDim.x)) {
            const unsigned long long key = static_cast<unsigned long long>(src[i]);
            if (key != 0ULL && (rank == 0 || key < bound) && key > best) { best = key; }
        }
        const unsigned long long win = common::block_reduce_max_key(best, s_keys);
        if (threadIdx.x == 0) {
            s_prev = win;
            out_keys[static_cast<std::int64_t>(t) * k + rank] = static_cast<std::int64_t>(win);
        }
        __syncthreads();
    }
}


} // namespace
} // namespace ninfer::ops::sm12x

namespace ninfer::ops::sm12x::bf16 {

void launch_bf16_swiglu_post(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                             std::int32_t half_n, std::int32_t tokens, float clamp_limit,
                             cudaStream_t stream) {
    if ((half_n & 7) == 0 && tokens > 0 && tokens <= 65535) {
        const std::int32_t vec_n = half_n >> 3;
        const dim3 grid(static_cast<unsigned>((vec_n + 255) / 256), static_cast<unsigned>(tokens));
        swiglu_from_gate_up_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(gate_up, out, half_n, tokens,
                                                                       clamp_limit);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t total = static_cast<std::int64_t>(half_n) * tokens;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
    swiglu_from_gate_up_bf16_kernel<<<blocks, 256, 0, stream>>>(gate_up, out, half_n, tokens,
                                                                clamp_limit);
    CUDA_CHECK(cudaGetLastError());
}

void launch_bf16_candidates_post(const __nv_bfloat16* logits, std::int64_t* out_keys,
                                 std::int64_t* stage1_partials, std::int32_t rows,
                                 std::int32_t tokens, const CandidateSpec& spec,
                                 cudaStream_t stream) {
    const std::int32_t domain =
        spec.token_domain == 0 ? (spec.token_begin + rows) : spec.token_domain;
    const auto* id_map =
        spec.row_to_global_ids ? static_cast<const std::int32_t*>(spec.row_to_global_ids->data)
                               : nullptr;
    const unsigned grid = static_cast<unsigned>(tokens);
    if (spec.kind == CandidateKind::Top1WithLse ||
        (spec.kind == CandidateKind::Top1 && !(stage1_partials && rows > 4096))) {
        candidates_top1_lse_from_bf16_kernel<<<grid, 512, 0, stream>>>(
            logits, out_keys, rows, tokens, spec.token_begin, domain, id_map,
            spec.kind == CandidateKind::Top1WithLse);
    } else if (stage1_partials && rows > 4096) {
        const std::int32_t eff_k  = (spec.kind == CandidateKind::Top1) ? 1 : spec.k;
        const std::int32_t chunks = (rows + 2047) / 2048;
        common::for_each_token_slice(tokens, 1, [&](int offset, int count) {
            const auto token_offset = static_cast<std::int64_t>(offset);
            const dim3 g1(static_cast<unsigned>(chunks), static_cast<unsigned>(count));
            const auto* src = logits + token_offset * rows;
            auto* dst = stage1_partials + token_offset * chunks * eff_k;
            if (!id_map && eff_k >= 8 && eff_k <= 32) {
                candidates_topk_compact_kernel<<<g1, 256, 0, stream>>>(
                    src, dst, rows, eff_k, spec.token_begin, domain);
            } else {
                candidates_topk_stage1_bf16_kernel<<<g1, 256, 0, stream>>>(
                    src, dst, rows, count, eff_k, chunks, spec.token_begin, domain, id_map);
            }
            CUDA_CHECK(cudaGetLastError());
        });
        candidates_topk_stage2_merge_kernel<<<grid, 512, 0, stream>>>(
            stage1_partials, out_keys, chunks * eff_k, tokens, eff_k);
    } else {
        candidates_topk_from_bf16_kernel<<<grid, 512, 0, stream>>>(
            logits, out_keys, rows, tokens, spec.k, spec.token_begin, domain, id_map);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::bf16
