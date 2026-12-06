#include "ninfer/ops/sampling.h"
#include "ops/sampling/kernels/distribution.cuh"
#include "ops/sampling/kernels/operands.h"

namespace ninfer::ops {
namespace {
using namespace sampling_detail;
using namespace common;

struct Support {
    float scores[kSamplerCandidateCap], probabilities[kSamplerCandidateCap];
    int ids[kSamplerCandidateCap], size;
};

__device__ __forceinline__ unsigned long long warp_max_key_16(unsigned long long key) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffU, key, offset);
        if (other > key) key = other;
    }
    return key;
}

template <bool RelativeLse = false>
__device__ void distribution(const unsigned long long* input, int cap, int tokens, int batch,
                             int ranks, int row, int col, const SamplingConfig& cfg, Support& s) {
    const int rank    = threadIdx.x & 31;
    const int width   = cap + RelativeLse;
    const auto* first = input + (std::int64_t(row) * tokens + col) * width;
    if (!(cfg.temperature > 0.0f)) {
        unsigned long long best = 0ULL;
        if (ranks == 1) {
            best = first[0];
        } else {
            const auto key =
                rank < ranks ? first[std::int64_t(rank) * batch * tokens * width] : 0ULL;
            best = warp_max_key_16(key);
        }
        if (rank == 0) {
            if (best) {
                s.size             = 1;
                s.scores[0]        = score_from_order_key(best);
                s.ids[0]           = id_from_order_key(best);
                s.probabilities[0] = 1.0f;
            } else {
                s.size = 0;
            }
        }
        __syncwarp();
        return;
    }

    const int limit = sampling_candidate_cap(cfg, kSamplerCandidateCap);
    unsigned long long lane_key = 0ULL;
    int count                   = 0;
    if (ranks <= 2) {
        auto key = rank < cap ? first[rank] : 0ULL;
        if (ranks == 2) {
            // Pad each sorted list to 32, reverse the second list, and take the
            // upper half of a 64-element bitonic merge. Only five shuffles remain.
            const int reverse = 31 - rank;
            const auto other =
                reverse < cap ? first[std::int64_t(batch) * tokens * width + reverse] : 0ULL;
            key = key > other ? key : other;
#pragma unroll
            for (int distance = 16; distance; distance /= 2) {
                const auto value = __shfl_xor_sync(0xffffffffU, key, distance);
                key              = (rank & distance) == 0 ? (key > value ? key : value)
                                                          : (key < value ? key : value);
            }
        }
        count    = __popc(__ballot_sync(0xffffffffU, rank < limit && key != 0));
        lane_key = key;
        if (rank < count) {
            s.scores[rank] = score_from_order_key(key);
            s.ids[rank]    = id_from_order_key(key);
        }
        if (rank == 0) s.size = count;
    } else {
        const auto* list = rank < ranks
                               ? input + ((std::int64_t(rank) * batch + row) * tokens + col) * width
                               : nullptr;
        int cursor = 0;
        for (; count < limit; ++count) {
            const auto key       = list && cursor < cap ? list[cursor] : 0ULL;
            const auto high      = static_cast<unsigned int>(key >> 32);
            const auto best_high = __reduce_max_sync(0xffffffffU, high);
            const auto low       = high == best_high ? static_cast<unsigned int>(key) : 0U;
            const auto best_low  = __reduce_max_sync(0xffffffffU, low);
            const auto best      = (static_cast<unsigned long long>(best_high) << 32) | best_low;
            if (!best) break;
            const auto owners = __ballot_sync(0xffffffffU, key == best);
            if (rank == __ffs(static_cast<int>(owners)) - 1) ++cursor;
            if (rank == 0) {
                s.scores[count] = score_from_order_key(best);
                s.ids[count]    = id_from_order_key(best);
            }
        }
        if (rank == 0) s.size = count;
        __syncwarp();
        count = s.size;
    }
    __syncwarp();
    if (!count) return;

    const float inv_temp = 1.0f / cfg.temperature;
    const float max_s    = ranks <= 2 ? __shfl_sync(0xffffffffU,
                                                    rank == 0 ? score_from_order_key(lane_key) : 0.0f,
                                                    0)
                                      : s.scores[0];
    const float m        = max_s * inv_temp;
    if (rank < count) {
        const float score = ranks <= 2 ? score_from_order_key(lane_key) : s.scores[rank];
        s.probabilities[rank] = __expf(score * inv_temp - m);
    }
    __syncwarp();
    if (rank == 0) sampling_finalize_support_weights(cfg, s.probabilities, &s.size, count);
    __syncwarp();
}

template <bool RelativeLse>
__global__ void sample_kernel(const unsigned long long* keys, int cap, int batch, int ranks,
                              const SamplingConfig* configs, const int* positions, int purpose,
                              int* output, const int* live, float* probabilities) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    if (live && !live[row]) {
        if (lane == 0) {
            output[row] = 0;
            if constexpr (RelativeLse) probabilities[row] = 0.0f;
        }
        return;
    }

    const int width = cap + RelativeLse;
    const bool greedy = !configs || !(configs[row].temperature > 0.0f);
    if (greedy) {
        if (ranks == 1) {
            if (lane == 0) {
                const auto* record = keys + std::int64_t(row) * width;
                const auto best    = record[0];
                output[row]        = best ? id_from_order_key(best) : -1;
                if constexpr (RelativeLse) {
                    probabilities[row] =
                        best ? 1.0f / __expf(__uint_as_float(static_cast<unsigned int>(record[cap])))
                             : 0.0f;
                }
            }
            return;
        }
        const auto* record =
            lane < ranks ? keys + (std::int64_t(lane) * batch + row) * width : nullptr;
        const auto rank_key = record ? record[0] : 0ULL;
        const auto best     = warp_max_key_16(rank_key);
        if constexpr (RelativeLse) {
            float mass = 0.0f;
            if (best && rank_key) {
                const float offset = scaled_score_difference(score_from_order_key(rank_key),
                                                             score_from_order_key(best), 1.0f);
                mass = __expf(offset + __uint_as_float(static_cast<unsigned int>(record[cap])));
            }
            mass = warp_reduce_sum(mass);
            if (lane == 0) probabilities[row] = best ? 1.0f / mass : 0.0f;
        }
        if (lane == 0) output[row] = best ? id_from_order_key(best) : -1;
        return;
    }

    __shared__ Support s;
    const auto cfg = configs[row];
    distribution<RelativeLse>(keys, cap, 1, batch, ranks, row, 0, cfg, s);
    if constexpr (RelativeLse) {
        float mass = 0.0f;
        if (s.size && lane < ranks) {
            const auto* record = keys + (std::int64_t(lane) * batch + row) * width;
            if (record[0]) {
                const float offset = scaled_score_difference(score_from_order_key(record[0]),
                                                             s.scores[0], cfg.temperature);
                mass = __expf(offset + __uint_as_float(static_cast<unsigned int>(record[cap])));
            }
        }
        mass = warp_reduce_sum(mass);
        if (lane == 0) probabilities[row] = s.size ? 1.0f / mass : 0.0f;
    }
    if (lane == 0) {
        output[row] = s.size ? sampling_pick_from_support(
                                   s.ids, s.probabilities, s.size, -1,
                                   sampling_uniform(cfg.seed, positions[row], purpose, 0))
                             : -1;
    }
}

__global__ void accept_kernel(const unsigned long long* keys, int cap, int drafts_count, int batch,
                              int ranks, const SamplingConfig* configs, TokenRows drafts,
                              const int* extents, const int* positions, int* licensed, int* counts,
                              const int* live) {
    const int row = blockIdx.x, col = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (live && !live[row]) {
        for (int c = threadIdx.x; c <= drafts_count; c += blockDim.x)
            licensed[std::int64_t(row) * (drafts_count + 1) + c] = 0;
        if (!threadIdx.x) counts[row] = 0;
        return;
    }
    const int extent = drafts.extent(extents[row], drafts_count), old_length = positions[row];
    const auto cfg = configs[row];
    __shared__ Support support[16];
    __shared__ int terminals[16];
    auto& s = support[col];
    if (col <= extent) {
        distribution(keys, cap, drafts_count + 1, batch, ranks, row, col, cfg, s);
        if (lane == 0) {
            if (!s.size) asm volatile("trap;");
            int terminal    = -1;
            const int draft = col < extent ? drafts[row][col] : -1;
            if (!(cfg.temperature > 0.0f)) {
                if (col == extent || draft != s.ids[0]) terminal = s.ids[0];
            } else if (col < extent) {
                float probability = 0;
                for (int j = 0; j < s.size; ++j)
                    if (s.ids[j] == draft) probability = s.probabilities[j];
                const float u = sampling_uniform(cfg.seed, old_length + col + 1,
                                                 kSamplePurposeSpeculativeAccept, 0);
                if (!(u < probability))
                    terminal = sampling_pick_from_support(
                        s.ids, s.probabilities, s.size, draft,
                        sampling_uniform(cfg.seed, old_length + col + 1,
                                         kSamplePurposeSpeculativeCorrection, 0));
            } else {
                terminal =
                    sampling_pick_from_support(s.ids, s.probabilities, s.size, -1,
                                               sampling_uniform(cfg.seed, old_length + col + 1,
                                                                kSamplePurposeSpeculativeBonus, 0));
            }
            terminals[col] = terminal;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int accepted = 0;
        while (accepted < extent && terminals[accepted] < 0) ++accepted;
        speculative_store_accept_result(drafts[row], drafts_count, row, accepted,
                                        terminals[accepted],
                                        licensed + std::int64_t(row) * (drafts_count + 1), counts);
    }
}

__device__ float cumulative_weight(float weight) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const float earlier = __shfl_up_sync(0xffffffffU, weight, offset);
        if (lane >= offset) weight += earlier;
    }
    return weight;
}

// Given a supplied path, acceptance events at each column are independent. One warp per
// column computes p and its event; a final warp chooses the first rejection. This bounds
// the critical path by a single Top-K merge instead of D serial distribution builds.
__global__ void accept_sparse_kernel(const unsigned long long* keys, int cap, int d, int batch,
                                     int ranks, const SamplingConfig* configs, TokenRows drafts,
                                     SparseProposalView proposal, const int* extents,
                                     const int* positions, int* licensed, int* counts,
                                     const int* live) {
    const int row = blockIdx.x, col = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (live && !live[row]) {
        for (int i = threadIdx.x; i <= d; i += blockDim.x)
            licensed[std::int64_t(row) * (d + 1) + i] = 0;
        if (!threadIdx.x) counts[row] = 0;
        return;
    }
    const int extent = drafts.extent(extents[row], d), position = positions[row];
    const auto cfg = configs[row];
    __shared__ Support supports[16];
    __shared__ int rejected[16], terminal[16];
    if (col <= extent) {
        auto& s = supports[col];
        distribution(keys, cap, d + 1, batch, ranks, row, col, cfg, s);
        if (!s.size) asm volatile("trap;");
        const int draft = col < extent ? drafts[row][col] : -1;
        bool reject     = false;
        int selected    = s.ids[0];
        if (!(cfg.temperature > 0.0f)) {
            reject = col < extent && draft != selected;
        } else {
            const int token = lane < s.size ? s.ids[lane] : INT_MAX;
            float weight    = lane < s.size ? s.probabilities[lane] : 0.0F;
            if (col < extent) {
                const float own_q = lane < 16 ? proposal.q.at(row, col)[lane] : 0.0F;
                const int own_id  = own_q > 0 ? proposal.ids.at(row, col)[lane] : INT_MAX;
                const float pd    = warp_sum(token == draft ? weight : 0.0F);
                const float qd    = warp_sum(own_id == draft ? own_q : 0.0F);
                const float u     = sampling_uniform(cfg.seed, position + col + 1,
                                                     kSamplePurposeSpeculativeAccept, 0);
                reject            = !(pd >= qd || u * qd < pd);
                if (reject) {
                    float qt = 0;
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const int id            = __shfl_sync(0xffffffffU, own_id, c);
                        const float probability = __shfl_sync(0xffffffffU, own_q, c);
                        if (token == id) qt = probability;
                    }
                    weight = fmaxf(weight - qt, 0.0F);
                }
            }
            if (reject || col == extent) {
                float cdf  = cumulative_weight(weight);
                float mass = __shfl_sync(0xffffffffU, cdf, 31);
                // Rounded p/q can differ by an ulp at every entry. A zero residual
                // then has no normalizable correction; use the target law.
                if (!(mass > 0)) {
                    weight = lane < s.size ? s.probabilities[lane] : 0.0F;
                    cdf    = cumulative_weight(weight);
                    mass   = __shfl_sync(0xffffffffU, cdf, 31);
                }
                const int purpose =
                    reject ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
                const float goal =
                    sampling_uniform(cfg.seed, position + col + 1, purpose, 0) * mass;
                const unsigned positive = __ballot_sync(0xffffffffU, weight > 0);
                const unsigned hits     = __ballot_sync(0xffffffffU, weight > 0 && goal < cdf);
                const int pick          = hits ? __ffs(hits) - 1 : 31 - __clz(positive);
                selected                = __shfl_sync(0xffffffffU, token, pick);
            }
        }
        if (lane == 0) {
            rejected[col] = reject;
            terminal[col] = selected;
        }
    }
    __syncthreads();
    if (col == 0) {
        const unsigned failures = __ballot_sync(0xffffffffU, lane < extent && rejected[lane]);
        const int accepted      = failures ? __ffs(failures) - 1 : extent;
        speculative_sparse_warp_store(drafts, d, row, accepted, terminal[accepted], licensed,
                                      counts);
    }
}

void check_keys(const Tensor& keys, const SamplingConfig* configs, const char* op, Device device,
                bool relative_lse = false, bool allow_null_configs = false) {
    const int cap = keys.ne[0] - relative_lse;
    if ((cap != 1 && cap != kSamplerCandidateCap) || keys.ne[1] < 1 || keys.ne[1] > 16 ||
        keys.ne[2] < 1 || keys.ne[3] < 1 || keys.ne[3] > 16)
        throw std::invalid_argument(std::string(op) + ": invalid candidates shape");
    if (!configs) {
        if (!allow_null_configs || cap != 1)
            throw std::invalid_argument(std::string(op) + ": invalid null configs");
    } else if (!operand::aligned(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument(std::string(op) + ": unaligned configs");
    }
    operand::tensor(keys, DType::I64, {keys.ne[0], keys.ne[1], keys.ne[2], keys.ne[3]}, 8, op,
                    "keys", device);
}

void check_live(const Tensor& live, int batch, const char* op, Device device) {
    if (live.data) operand::tensor(live, DType::I32, {batch}, 4, op, "live rows", device);
}

template <bool RelativeLse>
void sample_candidates(const Tensor& candidates, const SamplingConfig* configs,
                       const Tensor& logical_positions, int purpose, Tensor& output,
                       Tensor* probabilities, const Tensor& live_rows,
                       CudaExecutionView execution) {
    constexpr const char* op = "sample_vocabulary_candidates";
    check_keys(candidates, configs, op, execution.device(), RelativeLse,
               /*allow_null_configs=*/true);
    if (candidates.ne[1] != 1)
        throw std::invalid_argument("sample_vocabulary_candidates: expected T=1");
    const int batch = candidates.ne[2];
    check_live(live_rows, batch, op, execution.device());
    if (configs) {
        operand::tensor(logical_positions, DType::I32, {batch}, 4, op, "positions",
                        execution.device());
    } else if (logical_positions.data) {
        operand::tensor(logical_positions, DType::I32, {batch}, 4, op, "positions",
                        execution.device());
    }
    operand::tensor(output, DType::I32, {batch}, 4, op, "output", execution.device());
    if constexpr (RelativeLse) {
        operand::tensor(*probabilities, DType::FP32, {batch}, 4, op, "top1 probabilities",
                        execution.device());
        check_outputs({&output, probabilities}, {&candidates, &logical_positions, &live_rows},
                      configs, batch, op);
    } else {
        check_outputs({&output}, {&candidates, &logical_positions, &live_rows}, configs, batch, op);
    }
    sample_kernel<RelativeLse><<<batch, 32, 0, execution.stream()>>>(
        static_cast<const unsigned long long*>(candidates.data), candidates.ne[0] - RelativeLse,
        batch, candidates.ne[3], configs, static_cast<const int*>(logical_positions.data), purpose,
        static_cast<int*>(output.data), static_cast<const int*>(live_rows.data),
        RelativeLse ? static_cast<float*>(probabilities->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void sample_vocabulary_candidates(const Tensor& candidates, const SamplingConfig* configs,
                                  const Tensor& logical_positions, std::int32_t purpose,
                                  Tensor& output, Tensor top1_probabilities,
                                  const Tensor& live_rows, CudaExecutionView execution) {
    if (top1_probabilities.data)
        sample_candidates<true>(candidates, configs, logical_positions, purpose, output,
                                &top1_probabilities, live_rows, execution);
    else
        sample_candidates<false>(candidates, configs, logical_positions, purpose, output, nullptr,
                                 live_rows, execution);
}

void accept_vocabulary_candidates(const Tensor& keys, const SamplingConfig* configs,
                                  const Tensor& drafts, const Tensor& current_extents,
                                  const Tensor& base_positions, Tensor& licensed_tokens,
                                  Tensor& licensed_counts, const Tensor& live_rows,
                                  CudaExecutionView execution) {
    constexpr const char* op = "accept_vocabulary_candidates";
    check_keys(keys, configs, op, execution.device());
    const int d = keys.ne[1] - 1, batch = keys.ne[2];
    check_live(live_rows, batch, op, execution.device());
    if (d < 1) throw std::invalid_argument("accept_vocabulary_candidates: expected D>=1");
    operand::strided_tensor(drafts, DType::I32, {drafts.ne[0], batch}, 4, op, "drafts",
                            execution.device());
    operand::tensor(current_extents, DType::I32, {batch}, 4, op, "extents", execution.device());
    operand::tensor(base_positions, DType::I32, {batch}, 4, op, "base positions",
                    execution.device());
    operand::tensor(licensed_counts, DType::I32, {batch}, 4, op, "counts", execution.device());
    operand::tensor(licensed_tokens, DType::I32, {d + 1, batch}, 4, op, "licensed tokens",
                    execution.device());
    check_outputs({&licensed_tokens, &licensed_counts},
                  {&keys, &drafts, &current_extents, &base_positions, &live_rows}, configs, batch,
                  op);
    accept_kernel<<<batch, (d + 1) * 32, 0, execution.stream()>>>(
        static_cast<const unsigned long long*>(keys.data), keys.ne[0], d, batch, keys.ne[3],
        configs, token_rows(drafts), static_cast<const int*>(current_extents.data),
        static_cast<const int*>(base_positions.data), static_cast<int*>(licensed_tokens.data),
        static_cast<int*>(licensed_counts.data), static_cast<const int*>(live_rows.data));
    CUDA_CHECK(cudaGetLastError());
}

void accept_vocabulary_candidates_sparse(const Tensor& keys, const SamplingConfig* configs,
                                         const Tensor& drafts, const Tensor& candidate_ids,
                                         const Tensor& proposal_q, const Tensor& current_extents,
                                         const Tensor& base_positions, Tensor& licensed_tokens,
                                         Tensor& licensed_counts, const Tensor& live_rows,
                                         CudaExecutionView execution) {
    constexpr const char* op = "accept_vocabulary_candidates_sparse";
    check_keys(keys, configs, op, execution.device());
    const int d = keys.ne[1] - 1, batch = keys.ne[2];
    check_live(live_rows, batch, op, execution.device());
    if (d < 1) throw std::invalid_argument(std::string(op) + ": expected D>=1");
    operand::strided_tensor(drafts, DType::I32, {drafts.ne[0], batch}, 4, op, "drafts",
                            execution.device());
    if (drafts.ne[0] > 15)
        throw std::invalid_argument(std::string(op) + ": proposal width exceeds 15");
    sparse_candidate_plane(candidate_ids, DType::I32, drafts.ne[0], batch, op, "candidate IDs",
                           execution.device());
    sparse_candidate_plane(proposal_q, DType::FP32, drafts.ne[0], batch, op, "proposal q",
                           execution.device());
    operand::tensor(current_extents, DType::I32, {batch}, 4, op, "extents", execution.device());
    operand::tensor(base_positions, DType::I32, {batch}, 4, op, "positions", execution.device());
    operand::tensor(licensed_tokens, DType::I32, {d + 1, batch}, 4, op, "tokens",
                    execution.device());
    operand::tensor(licensed_counts, DType::I32, {batch}, 4, op, "counts", execution.device());
    check_outputs({&licensed_tokens, &licensed_counts},
                  {&keys, &drafts, &candidate_ids, &proposal_q, &current_extents, &base_positions,
                   &live_rows},
                  configs, batch, op);
    accept_sparse_kernel<<<batch, (d + 1) * 32, 0, execution.stream()>>>(
        static_cast<const unsigned long long*>(keys.data), keys.ne[0], d, batch, keys.ne[3],
        configs, token_rows(drafts), sparse_proposal(candidate_ids, proposal_q),
        static_cast<const int*>(current_extents.data), static_cast<const int*>(base_positions.data),
        static_cast<int*>(licensed_tokens.data), static_cast<int*>(licensed_counts.data),
        static_cast<const int*>(live_rows.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
