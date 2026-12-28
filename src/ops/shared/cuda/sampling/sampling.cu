#include "sampling_common.cuh"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/sampling.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {

using namespace common;

using namespace sampling_detail;

__global__ void reduce_top1_kernel(const unsigned long long* keys, const int* live, int* output,
                                   int batch, int ranks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    if (live && !live[b]) {
        output[b] = 0;
        return;
    }
    unsigned long long best = keys[b];
#pragma unroll 4
    for (int r = 1; r < ranks; ++r) best = max(best, keys[r * batch + b]);
    output[b] = ~static_cast<int>(best);
}

__device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                  SamplePurpose purpose, unsigned int sub = 0U) {
    unsigned long long key = seed;
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ULL));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(static_cast<std::int32_t>(purpose))) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1DULL));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0F / 16777216.0F);
}

// -----------------------------------------------------------------------------
// DFlash2 candidate_selector_path (one warp per candidate, R = 1..16)
// -----------------------------------------------------------------------------
constexpr int kPathCands = kSparseSpeculativeCandidates; // 16
constexpr int kPathRank  = 256;

__device__ void merge_gathered_16(const unsigned long long* keys, int steps, int batch, int ranks,
                                  int row, int step, int* out_ids, float* out_unary,
                                  int* global_merged_ids) {
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const auto col         = static_cast<std::int64_t>(row) * steps + step;
    const auto rank_span   = static_cast<std::int64_t>(batch) * steps * kPathCands;
    unsigned long long key = 0ULL;

    if (ranks == 1) {
        if (lane < kPathCands) { key = keys[col * kPathCands + lane]; }
    } else if (ranks == 2) {
        key            = lane < kPathCands ? keys[col * kPathCands + lane] : 0ULL;
        const int rev  = 31 - lane;
        const auto oth = rev < kPathCands ? keys[rank_span + col * kPathCands + rev] : 0ULL;
        key            = key > oth ? key : oth;
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) {
            const auto val = __shfl_xor_sync(0xffffffffU, key, dist);
            key            = (lane & dist) == 0 ? (key > val ? key : val) : (key < val ? key : val);
        }
    } else {
        const auto* list =
            lane < ranks ? keys + static_cast<std::int64_t>(lane) * rank_span + col * kPathCands
                         : nullptr;
        int cursor = 0;
        for (int c = 0; c < kPathCands; ++c) {
            const auto k         = (list && cursor < kPathCands) ? list[cursor] : 0ULL;
            const auto high      = static_cast<unsigned int>(k >> 32);
            const auto best_high = __reduce_max_sync(0xffffffffU, high);
            const auto low       = high == best_high ? static_cast<unsigned int>(k) : 0U;
            const auto best_low  = __reduce_max_sync(0xffffffffU, low);
            const auto best      = (static_cast<unsigned long long>(best_high) << 32) | best_low;
            if (!best) {
                if (lane == 0) {
                    out_ids[c]   = INT_MAX;
                    out_unary[c] = -CUDART_INF_F;
                }
                continue;
            }
            const auto owners = __ballot_sync(0xffffffffU, k == best);
            if (lane == __ffs(static_cast<int>(owners)) - 1) { ++cursor; }
            if (lane == 0) {
                out_ids[c]   = id_from_order_key(best);
                out_unary[c] = score_from_order_key(best);
            }
        }
        __syncwarp();
        if (lane < kPathCands && global_merged_ids) {
            global_merged_ids[col * kPathCands + lane] = out_ids[lane];
        }
        return;
    }

    if (lane < kPathCands) {
        const int id    = key ? id_from_order_key(key) : INT_MAX;
        out_ids[lane]   = id;
        out_unary[lane] = key ? score_from_order_key(key) : -CUDART_INF_F;
        if (global_merged_ids) { global_merged_ids[col * kPathCands + lane] = id; }
    }
}

__device__ int path_draw_rank(float edge, float temperature, float u, float* q, float* confidence) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    // Reduce the ordered bits in one warp instruction. Only the low half
    // of the warp contains candidates and participates in the distribution.
    const auto best =
        __reduce_max_sync(0xffffffffU, ordered_score_bits(fmaxf(edge, -CUDART_INF_F)));
    const float maximum = score_from_order_key(static_cast<std::uint64_t>(best) << 32);
    if (!isfinite(maximum)) {
        if (lane < kPathCands) { q[lane] = 0.0F; }
        if (confidence && lane == 0) { *confidence = 0.0F; }
        return -1;
    }
    if (!(temperature > 0.0F)) {
        if (confidence) {
            const float w    = isfinite(edge) ? __expf(edge - maximum) : 0.0F;
            const float mass = warp_sum<kPathCands>(w);
            if (lane == 0) { *confidence = 1.0F / mass; }
        }
        const unsigned winners = __ballot_sync(0xffffffffU, lane < kPathCands && edge == maximum);
        const int selected     = winners == 0U ? 0 : (__ffs(static_cast<int>(winners)) - 1);
        if (lane < kPathCands) { q[lane] = (lane == selected) ? 1.0F : 0.0F; }
        return selected;
    }
    const float weight =
        lane < kPathCands ? __expf(scaled_score_difference(edge, maximum, temperature)) : 0.0F;
    const float mass = warp_sum<kPathCands>(weight);
    if (confidence && lane == 0) { *confidence = 1.0F / mass; }
    const float prob = lane < kPathCands ? weight / mass : 0.0F;
    if (lane < kPathCands) { q[lane] = prob; }
    float cum = prob;
#pragma unroll
    for (int off = 1; off < kPathCands; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffU, cum, off);
        if (lane >= off) { cum += prev; }
    }
    const unsigned hits = __ballot_sync(0xffffffffU, lane < kPathCands && prob > 0.0F && u < cum);
    const unsigned pos  = __ballot_sync(0xffffffffU, lane < kPathCands && prob > 0.0F);
    return hits ? (__ffs(static_cast<int>(hits)) - 1) : (31 - __clz(static_cast<int>(pos)));
}

__device__ int path_draw_rank(float edge, float temperature, unsigned long long seed, int position,
                              float* q, float* confidence) {
    const float u = sampling_uniform(seed, position, SamplePurpose::DFlashProposal);
    return path_draw_rank(edge, temperature, u, q, confidence);
}

struct PathCodebook {
    const void* data;
    const __half* scales;
};

template <bool Q8>
struct CodebookChunk {
    using Pack = std::conditional_t<Q8, uint2, uint4>;
    Pack codes;
    float scale;

    __device__ static CodebookChunk load(PathCodebook table, int token, int lane) {
        const auto i     = static_cast<std::int64_t>(token) * 32 + lane;
        const auto codes = static_cast<const Pack*>(table.data)[i];
        if constexpr (Q8) {
            return {codes, __half2float(table.scales[i / 4])};
        } else {
            return {codes, 1.0F};
        }
    }

    __device__ __forceinline__ float value(int i) const {
        if constexpr (Q8) {
            const auto word = i < 4 ? codes.x : codes.y;
            return static_cast<float>(static_cast<std::int8_t>(word >> (8 * (i % 4)))) * scale;
        } else {
            return __bfloat162float(load_vec<Bf16Vector<8>>(&codes).word[i]);
        }
    }
};

// Each conditional draw uses only its position, seed and predecessor. Evaluate
// all predecessor alternatives independently, then follow the selected path.
// Only conditional probabilities and decisions leave the scoring CTA.
// One thread per candidate per step in the final walk. Outside this regime
// use the tiled direct path without reserving a batch-sized lattice.
constexpr int kPathMaxParallelSteps = 16;
constexpr int kPathMaxParallelBatch = 64;
constexpr int kPathMinParallelSteps = 4;

struct PathTransition {
    float probabilities[kPathCands];
    float confidence;
    int selected;
};

std::size_t path_transition_bytes(int min_steps, int max_steps, int min_batch, int max_batch) {
    if (min_batch > kPathMaxParallelBatch || min_steps > kPathMaxParallelSteps ||
        max_steps < kPathMinParallelSteps) {
        return 0;
    }
    return sizeof(PathTransition) * kPathCands * std::min(max_steps, kPathMaxParallelSteps) *
           std::min(max_batch, kPathMaxParallelBatch);
}

// One warp per successor. Short walks share a hidden/predecessor product
// across the CTA. Longer direct Q8 walks can form it in each warp instead.
template <bool Gathered, bool Q8, bool Single, bool WarpProduct>
__global__ __launch_bounds__(kPathCands * 32, 1) void candidate_selector_walk_kernel(
    const unsigned long long* __restrict__ keys, const int* __restrict__ in_ids,
    const float* __restrict__ in_unary, const __nv_bfloat16* __restrict__ hidden,
    const int* __restrict__ anchors, PathCodebook pred_cb, PathCodebook succ_cb,
    const int* __restrict__ base_positions, const SamplingRowDesc* __restrict__ configs,
    int* __restrict__ merged_ids, int* __restrict__ drafts, float* __restrict__ proposal_q,
    float* __restrict__ confidence, const int* __restrict__ live_rows, int step_count, int batch,
    int ranks) {
    const int steps = Single ? 1 : step_count;
    const int row   = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    if (live_rows && !live_rows[row]) {
        for (int s = 0; s < steps; ++s) {
            const auto col = static_cast<std::int64_t>(row) * steps + s;
            if (tid == 0) {
                drafts[col] = 0;
                if (confidence) { confidence[col] = 0.0F; }
            }
            if (tid < kPathCands) {
                proposal_q[col * kPathCands + tid] = 0.0F;
                if constexpr (Gathered) { merged_ids[col * kPathCands + tid] = 0; }
            }
        }
        return;
    }

    using Chunk = CodebookChunk<Q8>;
    __shared__ __align__(16) float product[WarpProduct ? 1 : kPathRank];
    __shared__ int step_ids[Gathered ? kPathCands : 1];
    __shared__ float step_unary[Gathered ? kPathCands : 1];
    __shared__ float edge[kPathCands];
    __shared__ int pred_token;

    const auto first        = static_cast<std::int64_t>(row) * steps;
    const float temperature = __ldg(&configs[row].temperature);
    const auto seed         = __ldg(&configs[row].seed);
    const int position      = __ldg(base_positions + row);
    const int anchor_tok    = __ldg(anchors + row);
    // The first predecessor is known before the candidate IDs arrive.
    auto quantized_feature = [&](int token) {
        const auto offset =
            static_cast<std::int64_t>(token == INT_MAX ? 0 : token) * kPathRank + tid;
        return static_cast<float>(static_cast<const std::int8_t*>(pred_cb.data)[offset]) *
               __half2float(pred_cb.scales[offset / 32]);
    };
    float anchor_feature = 0.0F;
    if constexpr (Q8 && Single) {
        if (tid < kPathRank) { anchor_feature = quantized_feature(anchor_tok); }
    }

    // Positions are independent of predecessor choices. Warp zero draws
    // the next 32 uniforms together and selects the current one by lane.
    float random = 0.0F;
    if constexpr (!Single) {
        if (tid == 0) { pred_token = anchor_tok; }
    }

#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        if (warp == 0 && (s & 31) == 0 && temperature > 0.0F) {
            random = sampling_uniform(seed, position + s + lane, SamplePurpose::DFlashProposal);
        }
        const auto col      = first + s;
        const int* ids_ptr  = nullptr;
        const float* un_ptr = nullptr;
        if constexpr (Gathered) {
            if (warp == 0) {
                merge_gathered_16(keys, steps, batch, ranks, row, s, step_ids, step_unary,
                                  merged_ids);
            }
            __syncthreads();
            ids_ptr = step_ids;
            un_ptr  = step_unary;
        } else {
            ids_ptr = in_ids + col * kPathCands;
            un_ptr  = in_unary + col * kPathCands;
        }

        // Overlap independent successor reads with the previous draw.
        const int rank_token = ids_ptr[lane & (kPathCands - 1)];
        const int cand_tok   = __shfl_sync(0xffffffffU, rank_token, warp);
        const int safe_tok   = cand_tok == INT_MAX ? 0 : cand_tok;
        const auto s_idx     = static_cast<std::int64_t>(safe_tok) * 32 + lane;
        const auto succ_pack =
            __ldg(static_cast<const typename Chunk::Pack*>(succ_cb.data) + s_idx);
        __half succ_scale_h{};
        if constexpr (Q8) {
            succ_scale_h =
                __ldg(succ_cb.scales + static_cast<std::int64_t>(safe_tok) * 8 + (lane >> 2));
        }
        const float un_val = (lane == 0) ? un_ptr[warp] : 0.0F;
        Bf16Vector<8> h_vec;
        float h = 0.0F;
        if constexpr (WarpProduct) {
            h_vec = Bf16Vector<8>::load(hidden + col * kPathRank + lane * 8);
        } else if (tid < kPathRank) {
            h = __bfloat162float(hidden[col * kPathRank + tid]);
        }

        // The gathered merge already synchronized the previous step.
        if constexpr (!Gathered && !Single) { __syncthreads(); }
        const int pred = Single ? anchor_tok : pred_token;
        if (pred < 0) {
            if (tid < kPathCands) { proposal_q[col * kPathCands + tid] = 0.0F; }
            if (tid == 0) {
                drafts[col] = 0;
                if (confidence) { confidence[col] = 0.0F; }
            }
            if constexpr (Gathered) { __syncthreads(); }
            continue;
        }
        float acc = 0.0F;
        if constexpr (WarpProduct) {
            // Each warp computes its own product to avoid a CTA barrier per step.
            const auto p = Chunk::load(pred_cb, pred == INT_MAX ? 0 : pred, lane);
            const Chunk succ{succ_pack, __half2float(succ_scale_h)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(p.value(j) * __bfloat162float(h_vec.word[j]), succ.value(j), acc);
            }
        } else {
            if (tid < kPathRank) {
                float value;
                if constexpr (Q8) {
                    value = Single ? anchor_feature : quantized_feature(pred);
                } else {
                    const auto offset =
                        static_cast<std::int64_t>(pred == INT_MAX ? 0 : pred) * kPathRank + tid;
                    value =
                        __bfloat162float(static_cast<const __nv_bfloat16*>(pred_cb.data)[offset]);
                }
                product[tid] = value * h;
            }
            __syncthreads();

            const auto* prod4 = reinterpret_cast<const float4*>(product) + lane * 2;
            const float4 p0   = prod4[0];
            const float4 p1   = prod4[1];
            if constexpr (Q8) {
                acc = fmaf(p0.x, static_cast<float>(static_cast<std::int8_t>(succ_pack.x)), acc);
                acc =
                    fmaf(p0.y, static_cast<float>(static_cast<std::int8_t>(succ_pack.x >> 8)), acc);
                acc = fmaf(p0.z, static_cast<float>(static_cast<std::int8_t>(succ_pack.x >> 16)),
                           acc);
                acc = fmaf(p0.w, static_cast<float>(static_cast<std::int8_t>(succ_pack.x >> 24)),
                           acc);
                acc = fmaf(p1.x, static_cast<float>(static_cast<std::int8_t>(succ_pack.y)), acc);
                acc =
                    fmaf(p1.y, static_cast<float>(static_cast<std::int8_t>(succ_pack.y >> 8)), acc);
                acc = fmaf(p1.z, static_cast<float>(static_cast<std::int8_t>(succ_pack.y >> 16)),
                           acc);
                acc = fmaf(p1.w, static_cast<float>(static_cast<std::int8_t>(succ_pack.y >> 24)),
                           acc);
                acc *= __half2float(succ_scale_h);
            } else {
                const float2 s0 = bf16x2_bits_to_float2(succ_pack.x);
                const float2 s1 = bf16x2_bits_to_float2(succ_pack.y);
                const float2 s2 = bf16x2_bits_to_float2(succ_pack.z);
                const float2 s3 = bf16x2_bits_to_float2(succ_pack.w);
                acc             = fmaf(p0.x, s0.x, acc);
                acc             = fmaf(p0.y, s0.y, acc);
                acc             = fmaf(p0.z, s1.x, acc);
                acc             = fmaf(p0.w, s1.y, acc);
                acc             = fmaf(p1.x, s2.x, acc);
                acc             = fmaf(p1.y, s2.y, acc);
                acc             = fmaf(p1.z, s3.x, acc);
                acc             = fmaf(p1.w, s3.y, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) { edge[warp] = (cand_tok == INT_MAX) ? -CUDART_INF_F : (un_val + acc); }
        __syncthreads();

        if (warp == 0) {
            const float score = lane < kPathCands ? edge[lane] : -CUDART_INF_F;
            const float u     = __shfl_sync(0xffffffffU, random, s & 31);
            const int sel     = path_draw_rank(score, temperature, u, proposal_q + col * kPathCands,
                                           confidence ? confidence + col : nullptr);
            const int chosen  = __shfl_sync(0xffffffffU, rank_token, sel & (kPathCands - 1));
            if (lane == 0) {
                drafts[col] = sel >= 0 ? chosen : 0;
                if constexpr (!Single) { pred_token = sel >= 0 ? chosen : -1; }
            }
        }
    }
}

template <bool Gathered, bool Q8>
__global__ __launch_bounds__(kPathCands * 32) void path_score_kernel(
    const unsigned long long* keys, const int* ids, const float* unary, int* merged,
    const __nv_bfloat16* hidden, const int* anchors, PathCodebook pred, PathCodebook succ,
    const int* live, int steps, int batch, int ranks, const int* positions,
    const SamplingRowDesc* configs, PathTransition* transitions) {
    const int col  = blockIdx.x;
    const int row  = col / steps;
    const int step = col % steps;
    const int tid  = threadIdx.x;
    if (live && !live[row]) {
        if (Gathered && tid < kPathCands) { merged[col * kPathCands + tid] = 0; }
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int prev, token;
    bool valid;
    float bias;
    if constexpr (Gathered) {
        // The preceding column may execute concurrently, so merge its keys
        // locally instead of reading a different CTA's output.
        __shared__ int local_ids[2][kPathCands];
        __shared__ float local_unary[2][kPathCands];
        if (warp == 0 || (warp == 1 && step > 0)) {
            merge_gathered_16(keys, steps, batch, ranks, row, step - warp, local_ids[warp],
                              local_unary[warp], warp == 0 ? merged : nullptr);
        }
        __syncthreads();
        prev  = step == 0 ? anchors[row] : local_ids[1][warp];
        token = local_ids[0][warp];
        valid = lane < kPathCands && local_ids[0][lane] != INT_MAX;
        bias  = valid ? local_unary[0][lane] : 0.0F;
    } else {
        prev            = step == 0 ? anchors[row] : ids[(col - 1) * kPathCands + warp];
        token           = ids[col * kPathCands + warp];
        const int index = col * kPathCands + lane;
        valid           = lane < kPathCands && ids[index] != INT_MAX;
        bias            = valid ? unary[index] : 0.0F;
    }
    using Chunk  = CodebookChunk<Q8>;
    const auto s = Chunk::load(succ, token == INT_MAX ? 0 : token, lane);
    // Each warp owns a predecessor, broadcasting the same eight features
    // against each successor. Reuse the compressed rows across all warps.
    __shared__ typename Chunk::Pack codes[kPathCands][32];
    __shared__ float scales[kPathCands][8];
    __shared__ float scores[kPathCands][kPathCands];
    codes[warp][lane] = s.codes;
    if (Q8 && lane % 4 == 0) { scales[warp][lane / 4] = s.scale; }
    float product[8];
    if (step > 0 || warp == 0) {
        const auto p = Chunk::load(pred, prev == INT_MAX ? 0 : prev, lane);
        const auto h = Bf16Vector<8>::load(hidden + col * kPathRank + lane * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) { product[i] = p.value(i) * __bfloat162float(h.word[i]); }
    }
    __syncthreads();
    if (step == 0 && warp > 0) { return; }
#pragma unroll
    for (int c = 0; c < kPathCands; ++c) {
        const Chunk chunk{codes[c][lane], Q8 ? scales[c][lane / 4] : 1.0F};
        float acc = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc = fmaf(product[i], chunk.value(i), acc); }
        acc = warp_reduce_sum(acc);
        if (lane == 0) { scores[warp][c] = acc; }
    }
    __syncwarp();
    const float score = valid ? scores[warp][lane] + bias : -CUDART_INF_F;
    auto& result      = transitions[col * kPathCands + warp];
    const int chosen =
        path_draw_rank(score, configs[row].temperature, configs[row].seed, positions[row] + step,
                       result.probabilities, &result.confidence);
    if (lane == 0) { result.selected = chosen; }
}

__global__ void path_walk_kernel(const int* ids, const PathTransition* transitions, int* drafts,
                                 float* q, float* confidence, const int* live, int steps) {
    const int row     = blockIdx.x;
    const int first   = row * steps;
    const int tid     = threadIdx.x;
    const bool active = !live || live[row];
    __shared__ int choices[kPathMaxParallelSteps][kPathCands];
    __shared__ int predecessor[kPathMaxParallelSteps];
    if (active && tid < steps * kPathCands) {
        choices[tid / kPathCands][tid % kPathCands] =
            transitions[first * kPathCands + tid].selected;
    }
    __syncthreads();
    if (tid == 0 && active) {
        int selected = 0;
        for (int s = 0; s < steps; ++s) {
            predecessor[s] = selected;
            selected       = selected >= 0 ? choices[s][selected] : -1;
        }
    }
    __syncthreads();
    if (tid < steps * kPathCands) {
        const int s    = tid / kPathCands;
        const int c    = tid % kPathCands;
        const int col  = first + s;
        const int prev = active ? predecessor[s] : -1;
        const bool ok  = active && prev >= 0 && transitions[col * kPathCands + prev].selected >= 0;
        if (ok) {
            const auto& result      = transitions[col * kPathCands + prev];
            q[col * kPathCands + c] = result.probabilities[c];
            if (c == 0) {
                drafts[col] = ids[col * kPathCands + result.selected];
                if (confidence) { confidence[col] = result.confidence; }
            }
        } else {
            q[col * kPathCands + c] = 0.0F;
            if (c == 0) {
                drafts[col] = 0;
                if (confidence) { confidence[col] = 0.0F; }
            }
        }
    }
}

void launch_selector_path_impl(bool gathered, const Tensor* keys, const Tensor* in_ids,
                               const Tensor* in_unary, const Tensor& projected_hidden,
                               const Tensor& anchors, const Weight& predecessor_codebook,
                               const Weight& successor_codebook, std::int32_t token_domain,
                               const Tensor& base_positions, const SamplingRowDesc* configs,
                               Tensor* merged_ids, Tensor& drafts, Tensor& proposal_q,
                               Tensor* confidence, const Tensor& live_rows,
                               WorkspaceArena& workspace, const ExecutionView& exec) {
    constexpr const char* kOp = "candidate_selector_path";
    if (!exec.valid()) {
        throw std::invalid_argument("candidate_selector_path: invalid ExecutionView");
    }
    if (!configs || !is_aligned_ptr(configs, alignof(SamplingRowDesc))) {
        throw std::invalid_argument("candidate_selector_path: invalid configs");
    }
    const auto dev = exec.device_id();
    check_contiguous_dtype(projected_hidden, DType::BF16, "projected_hidden", dev, kOp, false);
    const int steps = projected_hidden.ne[1];
    const int batch = projected_hidden.ne[2];
    if (projected_hidden.ne[0] != kPathRank || steps < 1 || batch < 1 ||
        projected_hidden.ne[3] != 1) {
        throw std::invalid_argument(
            "candidate_selector_path: projected_hidden must be BF16 [256, K, B]");
    }
    const auto codebook = [dev](const Weight& w) {
        const bool q8 = w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit &&
                        w.group == 32 && w.group_size == 32 && w.scale_dtype == DType::FP16 &&
                        w.scales && is_aligned_ptr(w.scales, 4);
        const bool bf16 = w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous;
        if ((!q8 && !bf16) || !is_device_memory(w.memory_kind) || w.device_id != dev || !w.qdata ||
            !is_aligned_ptr(w.qdata, 16) || w.qhigh || w.ndim != 2 || w.n < 1 || w.k != kPathRank ||
            w.shape[0] != w.n || w.shape[1] != w.k || w.padded_shape[0] != w.n ||
            w.padded_shape[1] != w.k) {
            throw std::invalid_argument("candidate_selector_path: invalid codebook weight");
        }
        return PathCodebook{w.qdata, q8 ? static_cast<const __half*>(w.scales) : nullptr};
    };
    const auto pred = codebook(predecessor_codebook);
    const auto succ = codebook(successor_codebook);
    if (predecessor_codebook.n != successor_codebook.n ||
        predecessor_codebook.qtype != successor_codebook.qtype || token_domain <= 0 ||
        token_domain > predecessor_codebook.n) {
        throw std::invalid_argument("candidate_selector_path: codebook type/shape/domain mismatch");
    }
    if (!is_aligned_ptr(projected_hidden.data, 16)) {
        throw std::invalid_argument(
            "candidate_selector_path: projected_hidden requires 16B alignment");
    }
    check_contiguous_dtype(anchors, DType::I32, "anchors", dev, kOp, false);
    check_contiguous_dtype(base_positions, DType::I32, "base_positions", dev, kOp, false);
    check_contiguous_dtype(drafts, DType::I32, "drafts", dev, kOp, false);
    check_contiguous_dtype(proposal_q, DType::FP32, "proposal_q", dev, kOp, false);
    if (anchors.ne[0] != batch || base_positions.ne[0] != batch || drafts.ne[0] != steps ||
        drafts.ne[1] != batch || proposal_q.ne[0] != kPathCands || proposal_q.ne[1] != steps ||
        proposal_q.ne[2] != batch) {
        throw std::invalid_argument("candidate_selector_path: operand shape mismatch");
    }
    if (confidence) {
        check_contiguous_dtype(*confidence, DType::FP32, "confidence", dev, kOp, false);
        if (confidence->ne[0] != steps || confidence->ne[1] != batch) {
            throw std::invalid_argument("candidate_selector_path: confidence shape mismatch");
        }
    }
    check_live_rows(live_rows, batch, dev, kOp);

    int ranks = 1;
    if (gathered) {
        check_contiguous_dtype(*keys, DType::I64, "keys", dev, kOp, false);
        check_contiguous_dtype(*merged_ids, DType::I32, "candidate_ids", dev, kOp, false);
        ranks = keys->ne[3];
        if (keys->ne[0] != kPathCands || keys->ne[1] != steps || keys->ne[2] != batch ||
            ranks < 1 || ranks > 16 || merged_ids->ne[0] != kPathCands ||
            merged_ids->ne[1] != steps || merged_ids->ne[2] != batch) {
            throw std::invalid_argument(
                "candidate_selector_path: gathered keys/candidate_ids mismatch");
        }
    } else {
        check_contiguous_dtype(*in_ids, DType::I32, "candidate_ids", dev, kOp, false);
        check_contiguous_dtype(*in_unary, DType::FP32, "unary_scores", dev, kOp, false);
        if (in_ids->ne[0] != kPathCands || in_ids->ne[1] != steps || in_ids->ne[2] != batch ||
            in_unary->ne[0] != kPathCands || in_unary->ne[1] != steps || in_unary->ne[2] != batch) {
            throw std::invalid_argument(
                "candidate_selector_path: candidate_ids/unary_scores mismatch");
        }
    }
    const auto launch = [&]<bool Gathered, bool Q8>() {
        const auto* packed =
            Gathered ? static_cast<const unsigned long long*>(keys->data) : nullptr;
        const auto* ids         = Gathered ? nullptr : static_cast<const int*>(in_ids->data);
        const auto* unary       = Gathered ? nullptr : static_cast<const float*>(in_unary->data);
        auto* merged            = Gathered ? static_cast<int*>(merged_ids->data) : nullptr;
        const auto* hidden      = static_cast<const __nv_bfloat16*>(projected_hidden.data);
        const auto* anchor      = static_cast<const int*>(anchors.data);
        const auto* positions   = static_cast<const int*>(base_positions.data);
        const auto* live        = static_cast<const int*>(live_rows.data);
        auto* tokens            = static_cast<int*>(drafts.data);
        auto* q                 = static_cast<float*>(proposal_q.data);
        auto* conf              = confidence ? static_cast<float*>(confidence->data) : nullptr;
        const auto stream       = cuda_stream_of(exec);
        const int sm_count      = common::cached_sm_count(dev);
        const auto bytes        = path_transition_bytes(steps, steps, batch, batch);
        const int lattice_limit = Gathered ? (steps > 5 ? 2 : 0) : (steps > 4 ? 7 : 0);
        const bool use_walk =
            bytes == 0 || (sm_count == 48 ? batch > lattice_limit : batch * 2 >= sm_count);
        if (use_walk) {
            auto walk = [&]<bool Single, bool WarpProduct = false>() {
                candidate_selector_walk_kernel<Gathered, Q8, Single, WarpProduct>
                    <<<batch, kPathCands * 32, 0, stream>>>(
                        packed, ids, unary, hidden, anchor, pred, succ, positions, configs, merged,
                        tokens, q, conf, live, steps, batch, ranks);
            };
            // Direct one-step proposals have no cross-warp predecessor dependency.
            if (!Gathered && steps == 1) {
                walk.template operator()<true>();
            } else if (!Gathered && Q8 && sm_count == 48 && steps >= 5) {
                walk.template operator()<false, true>();
            } else {
                walk.template operator()<false>();
            }
            return;
        }
        auto scope        = workspace.scope();
        const auto buffer = workspace.alloc_bytes(bytes);
        if (!is_device_memory(buffer.kind) || buffer.device_id != dev) {
            throw std::invalid_argument("candidate_selector_path: workspace device mismatch");
        }
        auto* transitions = reinterpret_cast<PathTransition*>(buffer.data);
        path_score_kernel<Gathered, Q8><<<steps * batch, kPathCands * 32, 0, stream>>>(
            packed, ids, unary, merged, hidden, anchor, pred, succ, live, steps, batch, ranks,
            positions, configs, transitions);
        CUDA_CHECK(cudaGetLastError());
        path_walk_kernel<<<batch, kPathCands * kPathMaxParallelSteps, 0, stream>>>(
            Gathered ? merged : ids, transitions, tokens, q, conf, live, steps);
    };
    const auto dispatch = [&]<bool Gathered>() {
        if (pred.scales) {
            launch.template operator()<Gathered, true>();
        } else {
            launch.template operator()<Gathered, false>();
        }
    };
    if (gathered) {
        dispatch.template operator()<true>();
    } else {
        dispatch.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void reduce_top1_candidates(const Tensor& candidates, const Tensor& live_rows, Tensor& output,
                            const ExecutionView& exec) {
    constexpr auto op = "reduce_top1_candidates";
    if (!exec.valid())
        throw std::invalid_argument("reduce_top1_candidates: invalid execution view");
    const int dev = exec.device_id();
    check_contiguous_dtype(candidates, DType::I64, "candidates", dev, op, false);
    check_contiguous_dtype(output, DType::I32, "output", dev, op, false);
    const int batch = candidates.ne[2], ranks = candidates.ne[3];
    if (candidates.ne[0] != 1 || candidates.ne[1] != 1 || batch <= 0 || ranks < 1 || ranks > 16 ||
        output.ne[0] != batch || output.numel() != batch) {
        throw std::invalid_argument("reduce_top1_candidates: incompatible shapes");
    }
    check_live_rows(live_rows, batch, dev, op);
    check_disjoint(output, candidates, "output and keys", op);
    reduce_top1_kernel<<<div_up(batch, 128), 128, 0, cuda_stream_of(exec)>>>(
        static_cast<const unsigned long long*>(candidates.data),
        static_cast<const int*>(live_rows.data), static_cast<int*>(output.data), batch, ranks);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t candidate_selector_path_workspace_capacity_bytes(CandidateSelectorInput input,
                                                             std::int32_t min_steps,
                                                             std::int32_t max_steps,
                                                             std::int32_t min_batch,
                                                             std::int32_t max_batch) {
    if (min_steps < 1 || max_steps < min_steps || min_batch < 1 || max_batch < min_batch) {
        throw std::invalid_argument(
            "candidate_selector_path_workspace_capacity_bytes: invalid range");
    }
    if (input != CandidateSelectorInput::Candidates &&
        input != CandidateSelectorInput::GatheredKeys) {
        throw std::invalid_argument(
            "candidate_selector_path_workspace_capacity_bytes: invalid input");
    }
    return path_transition_bytes(min_steps, max_steps, min_batch, max_batch);
}

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingRowDesc* configs, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec) {
    launch_selector_path_impl(false, nullptr, &candidate_ids, &unary_scores, projected_hidden,
                              anchors, predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, nullptr, drafts, proposal_q, nullptr,
                              live_rows, workspace, exec);
}

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingRowDesc* configs,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec) {
    launch_selector_path_impl(true, &keys, nullptr, nullptr, projected_hidden, anchors,
                              predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, &candidate_ids, drafts, proposal_q, nullptr,
                              live_rows, workspace, exec);
}

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingRowDesc* configs, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec) {
    launch_selector_path_impl(false, nullptr, &candidate_ids, &unary_scores, projected_hidden,
                              anchors, predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, nullptr, drafts, proposal_q, &confidence,
                              live_rows, workspace, exec);
}

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingRowDesc* configs,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec) {
    launch_selector_path_impl(true, &keys, nullptr, nullptr, projected_hidden, anchors,
                              predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, &candidate_ids, drafts, proposal_q,
                              &confidence, live_rows, workspace, exec);
}

} // namespace ninfer::ops
