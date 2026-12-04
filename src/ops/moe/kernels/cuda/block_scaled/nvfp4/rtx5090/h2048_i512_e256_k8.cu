#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_i512_e256_k8.h"

#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_decode.cuh"
#include "ops/linear/swiglu/paired_output.cuh"
#include "ops/common/host/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/nvfp4/a16.cuh"
#include "ops/moe/kernels/cuda/block_scaled/grouping.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/compute.cuh"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

void launch_shared_gate(const Tensor&, const ScaledSwiGLUTerm&, const Storage&, CudaExecutionView);
void launch_shared_down(const Tensor&, const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&,
                        const Storage&, TokenValidity, CudaExecutionView);

void launch_decode_down(const ExpertMatrixDeviceView&, const ExpertRoutes&, ExpertSubset,
                        const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&, const Storage&,
                        TokenValidity, CudaExecutionView);

namespace {

constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
constexpr int kSmallBatchA4Experts = 192;

enum ExpertRoute { Vector, A16, A4, A4Wide };
namespace nvfp4 = block_scaled::nvfp4;
namespace a16   = grouped::nvfp4::a16;
namespace tma   = moe_routed::softcap::tma;

__device__ int inclusive_expert_scan(int value, int* totals) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int carry = __shfl_up_sync(0xffffffff, value, delta);
        if (lane >= delta) value += carry;
    }
    if (lane == 31) totals[warp] = value;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < E / 32 - 1; ++w)
        if (w < warp) value += totals[w];
    __syncthreads();
    return value;
}

__device__ void publish(grouped::Groups g, int count, int columns, int* selected, bool a4,
                        bool adaptive_vector, bool wide_a4) {
    __shared__ int scan[E / 32];
    const int expert = threadIdx.x;
    g.counts[expert] = count;
    block_scaled::publish_load_range<E>(g.load_range, count);
    const int end     = inclusive_expert_scan(count, scan);
    g.offsets[expert] = end - count;
    if (g.cursors) g.cursors[expert] = end - count;
    if (expert == E - 1) {
        g.offsets[E]     = end;
        const int active = g.load_range[2];
        // A broad population can amortize TMA even at low reuse. A narrow
        // population needs enough columns per expert to fill its MMA tiles.
        const bool broad       = end >= E || (adaptive_vector && active >= kSmallBatchA4Experts);
        const bool prefer_a4   = active && (end >= kMinimumA4Reuse * active || broad);
        const bool prefer_wide = wide_a4 && end >= kWideA4Reuse * active;
        *selected              = a4 && prefer_a4 ? (prefer_wide ? A4Wide : A4)
                                 : adaptive_vector && end * 2 < 3 * active ? Vector
                                                                           : A16;
    }
    if (wide_a4) {
        __syncthreads();
        if (*selected == A4Wide) columns = 128;
    }
    const int jobs    = (count + columns - 1) / columns;
    const int end_job = inclusive_expert_scan(jobs, scan);
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[end_job - jobs + j] = expert;
        g.job_columns[end_job - jobs + j] = j * columns;
    }
    if (expert == E - 1) *g.jobs = end_job;
}

__global__ void group_small(const int* ids, ExpertSubsetKind subset, const int* mask,
                            grouped::Groups g, int tokens, int columns, int* selected, bool a4,
                            int* packed_routes, bool programmatic) {
    __shared__ int counts[E], ranks[K * kSingleBlock];
    const int tid = threadIdx.x;
    counts[tid]   = 0;
    if (programmatic) pdl::wait_for_dependencies();
    __syncthreads();
    for (int a = tid; a < K * tokens; a += E) {
        const int expert = ids[a];
        ranks[a] = expert_in_subset(subset, mask, expert) ? atomicAdd(counts + expert, 1) : -1;
    }
    __syncthreads();
    publish(g, counts[tid], columns, selected, a4, true, false);
    __syncthreads();
    if (*selected == Vector) return;
    for (int a = tid; a < K * tokens; a += E) {
        int packed = -1;
        if (ranks[a] >= 0) {
            const int e           = ids[a];
            const int rank        = counts[e] == tokens ? a / K : ranks[a];
            packed                = g.offsets[e] + rank;
            g.assignments[packed] = a;
        }
        if (packed_routes) packed_routes[a] = packed;
    }
}

__global__ void count_routes(const int* ids, ExpertSubsetKind subset, const int* mask, int* counts,
                             int assignments) {
    __shared__ int local[E];
    local[threadIdx.x] = 0;
    __syncthreads();
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < assignments) {
        const int e = ids[a];
        if (expert_in_subset(subset, mask, e)) atomicAdd(local + e, 1);
    }
    __syncthreads();
    const int count = local[threadIdx.x];
    if (count) atomicAdd(counts + threadIdx.x, count);
}

__global__ void scan_routes(grouped::Groups g, int columns, int* selected, bool a4, bool wide_a4) {
    publish(g, g.counts[threadIdx.x], columns, selected, a4, false, wide_a4);
}

__global__ void pack_routes(const int* ids, ExpertSubsetKind subset, const int* mask,
                            grouped::Groups g, int tokens, int* packed_routes) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= K * tokens) return;
    const int e = ids[a];
    int packed  = -1;
    if (expert_in_subset(subset, mask, e)) {
        packed = g.counts[e] == tokens ? g.offsets[e] + a / K : atomicAdd(g.cursors + e, 1);
        g.assignments[packed] = a;
    }
    if (packed_routes) packed_routes[a] = packed;
}

__global__ void prepare_a4_input(const __nv_bfloat16* x, Storage s, float divisor, int tokens) {
    const int token = blockIdx.x, group = threadIdx.x;
    auto* sums = reinterpret_cast<float4*>(s.experts.routed_sum + token * H);
#pragma unroll
    for (int i = 0; i < 4; ++i) sums[group + i * (H / 16)] = {};
    if (*s.selected != A4 && *s.selected != A4Wide) return;
    const bool broadcast = s.experts.groups.load_range[0] == tokens;
    const auto q         = common::quantize_nvfp4_k16(x + token * H + group * 16, divisor);
    const auto store     = [&](int packed) {
        const int index = packed * (H / 16) + group;
        common::store_vec(s.experts.input_codes + index * 8, make_uint2(q.codes_lo, q.codes_hi));
        static_cast<std::uint8_t*>(s.experts.input_scales)[index] = q.scale;
    };
    if (broadcast) {
        store(token);
    } else {
#pragma unroll
        for (int slot = 0; slot < K; ++slot) {
            const int packed = s.packed_routes[token * K + slot];
            if (packed >= 0) store(packed);
        }
    }
}

template <class Output>
__global__ void finish(const float* routed, const float* shared, Output out, int elements) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const bool live = out.is_live(index / H);
    float value     = out.initial(index, live);
    if (routed) value += routed[index];
    if (shared) value += shared[index];
    out.store(index, value, live);
}

template <int Warps, bool Wait>
__global__ __launch_bounds__(Warps * 32,
                             2) void decode_vector_gate(const __nv_bfloat16* x,
                                                        ExpertMatrixDeviceView bank, const int* ids,
                                                        ExpertSubsetKind subset, const int* mask,
                                                        __nv_bfloat16* product) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!threadIdx.x) pdl::trigger_dependents();
    if constexpr (Wait) pdl::wait_for_dependencies();
    for (int task = blockIdx.x * Warps + warp; task < K * I; task += gridDim.x * Warps) {
        const int route = task / I, row = task % I;
        const int expert = ids[route];
        if (!expert_in_subset(subset, mask, expert)) continue;
        const auto weight = nvfp4::resolve<true>(bank, expert);
        float gate = 0, up = 0;
        if (weight.codes) {
            float gate_odd = 0, up_odd = 0;
#pragma unroll
            for (int group = lane * 2; group < H / 16; group += 64) {
                const auto g      = decode::load_pairs<H>(weight, row, group);
                const auto u      = decode::load_pairs<H>(weight, row + I, group);
                const auto* input = x + group * 16;
                const auto x0     = common::load_vec<uint4>(input);
                const auto x1     = common::load_vec<uint4>(input + 8);
                const auto x2     = common::load_vec<uint4>(input + 16);
                const auto x3     = common::load_vec<uint4>(input + 24);
                decode::dot_group<0>(g, x0, x1, gate, gate_odd);
                decode::dot_group<1>(g, x2, x3, gate, gate_odd);
                decode::dot_group<0>(u, x0, x1, up, up_odd);
                decode::dot_group<1>(u, x2, x3, up, up_odd);
            }
            gate = common::warp_reduce_sum(gate + gate_odd) / weight.divisor;
            up   = common::warp_reduce_sum(up + up_odd) / weight.divisor;
        }
        if (!lane) product[route * I + row] = __float2bfloat16_rn(common::silu(gate) * up);
    }
}

void launch_vector_gate(const Tensor& x, const ExpertMatrixDeviceView& bank, const int* ids,
                        ExpertSubset subset, const Storage& s, CudaExecutionView execution,
                        bool programmatic) {
    const auto stream = execution.stream();
    const auto* mask  = static_cast<const int*>(subset.mask.data);
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    if (s.selected) {
        // Bound the cost of the vector branch when routing selects grouped MMA.
        // Resident blocks stride over the remaining assignments in sparse batches.
        const int token_groups = x.ne[1] <= kShortLoad ? 1 : 2;
        nvfp4::vector_gate<I, H, K, false, true, true>
            <<<dim3(I / 4, K * token_groups), 128, 0, stream>>>(input, bank, ids, subset.kind, mask,
                                                                s.vector_product, s.selected,
                                                                Vector, x.ne[1] * K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr int warps = 8;
    const int grid      = std::min(K * I / warps, execution.multiprocessor_count() * 3);
    if (programmatic) {
        CUDA_CHECK(pdl::launch_dependent({grid, warps * 32, 0, stream},
                                         decode_vector_gate<warps, true>, input, bank, ids,
                                         subset.kind, mask, s.decode_product));
    } else {
        decode_vector_gate<warps, false><<<grid, warps * 32, 0, stream>>>(
            input, bank, ids, subset.kind, mask, s.decode_product);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Output>
void launch_vector(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                   ExpertSubset subset, const Storage& s, Output output,
                   CudaExecutionView execution, bool programmatic) {
    const auto stream        = execution.stream();
    const auto* ids          = static_cast<const int*>(routes.ids.data);
    const auto* mask         = static_cast<const int*>(subset.mask.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    launch_vector_gate(x, experts.bank.gate_up, ids, subset, s, execution, programmatic);
    if (s.selected) {
        const int token_groups = x.ne[1] <= kShortLoad ? 2 : 4;
        nvfp4::vector_down<I, 2, K, H, K, true, true>
            <<<dim3(H / 2, token_groups), 256, 0, stream>>>(
                s.vector_product, experts.bank.down, ids, coefficients, subset.kind, mask, output,
                s.selected, Vector, nvfp4::NoVectorShared{}, x.ne[1]);
    } else {
        decode::launch_down(s.decode_product, experts.bank.down, ids, coefficients, subset.kind,
                            mask, output, execution);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Gate, int Columns, int Rows, bool Compensated>
void launch_a16(const Tensor& x, const ExpertMatrixDeviceView& bank, int columns, int jobs,
                const float* coefficients, const Storage& s, CudaExecutionView execution,
                int minimum_load, int maximum_load) {
    constexpr int tile_rows = Gate ? Rows / 2 : Rows;
    const int subtiles      = common::div_up(std::min(columns, maximum_load), Columns);
    const int max_blocks    = jobs * ((Gate ? I : H) / tile_rows) * subtiles;
    const int blocks        = std::min(max_blocks, 6 * execution.multiprocessor_count());
    constexpr int k_step    = Compensated ? 128 : 64;
    using Schedule = a16::Schedule<I, Gate, Rows, Columns, k_step, 2, false, false, H, Compensated>;
    constexpr auto kernel = a16::grouped<I, Gate, Rows, Columns, k_step, 2, false, false, false, H,
                                         SwiGluProduct, true, Compensated>;
    const int shared      = common::prepare_shared<sizeof(a16::Tile<Schedule>), kernel>();
    kernel<<<blocks, Rows, shared, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), bank, s.experts.groups, s.experts.a16_product,
        nullptr, coefficients, s.experts.routed_sum, columns, SwiGluProduct{}, minimum_load,
        maximum_load, 0, grouped::Nvfp4A16Dispatch{}, s.selected, int(A16));
    CUDA_CHECK(cudaGetLastError());
}

void launch_grouped(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
                    const ExpertRoutes& routes, ExpertSubset subset, const Storage& s,
                    CudaExecutionView execution, bool programmatic) {
    const int tokens = x.ne[1], assignments = K * tokens, columns = job_columns(tokens);
    const auto stream        = execution.stream();
    const auto* ids          = static_cast<const int*>(routes.ids.data);
    const auto* mask         = static_cast<const int*>(subset.mask.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    const bool a4            = allow_a4(profile, tokens) && tma::supports_h2048(experts.bank);
    const bool wide_a4       = a4 && tokens >= kWideA4Tokens;
    const float gu           = a4 ? experts.activation_calibration.gate_up.scalar_divisor() : 0;
    const auto g             = s.experts.groups;
    if (tokens <= kSingleBlock) {
        if (programmatic) {
            CUDA_CHECK(pdl::launch_dependent({1, E, 0, stream}, group_small, ids, subset.kind, mask,
                                             g, tokens, columns, s.selected, a4,
                                             a4 ? s.packed_routes : nullptr, true));
        } else {
            group_small<<<1, E, 0, stream>>>(ids, subset.kind, mask, g, tokens, columns, s.selected,
                                             a4, a4 ? s.packed_routes : nullptr, false);
        }
    } else {
        CUDA_CHECK(cudaMemsetAsync(g.counts, 0, E * sizeof(int), stream));
        count_routes<<<(assignments + E - 1) / E, E, 0, stream>>>(ids, subset.kind, mask, g.counts,
                                                                  assignments);
        scan_routes<<<1, E, 0, stream>>>(g, columns, s.selected, a4, wide_a4);
        pack_routes<<<(assignments + E - 1) / E, E, 0, stream>>>(ids, subset.kind, mask, g, tokens,
                                                                 a4 ? s.packed_routes : nullptr);
    }
    if (a4) {
        prepare_a4_input<<<tokens, H / 16, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data),
                                                        s, gu, tokens);
    } else {
        CUDA_CHECK(cudaMemsetAsync(s.experts.routed_sum, 0, std::size_t(H) * tokens * sizeof(float),
                                   stream));
    }
    if (tokens <= kSingleBlock)
        launch_vector(x, experts, routes, subset, s, FloatContribution{s.experts.routed_sum},
                      execution, false);

    const int jobs       = assignments / columns + std::min(E, assignments);
    const auto a16_tiles = [&]<int Columns, int GateRows, bool Compensated>(int minimum,
                                                                            int maximum) {
        launch_a16<true, Columns, GateRows, Compensated>(
            x, experts.bank.gate_up, columns, jobs, coefficients, s, execution, minimum, maximum);
        launch_a16<false, Columns, 128, Compensated>(x, experts.bank.down, columns, jobs,
                                                     coefficients, s, execution, minimum, maximum);
    };
    if (a4 && tokens > kSingleBlock) {
        // The device only falls back with fewer than E active assignments.
        a16_tiles.template operator()<16, 64, true>(0, std::min(tokens, E - 1));
    } else {
        a16_tiles.template operator()<8, 64, true>(0, kShortLoad);
        if (tokens > kShortLoad)
            a16_tiles.template operator()<16, 64, true>(kShortLoad, kMediumLoad);
        if (tokens > kMediumLoad) {
            if (columns >= 64)
                a16_tiles.template operator()<64, 128, false>(kMediumLoad, tokens);
            else
                a16_tiles.template operator()<32, 128, false>(kMediumLoad, tokens);
        }
    }
    if (a4) {
        const float dn = experts.activation_calibration.down.scalar_divisor();
        // Below the population threshold, reuse alone bounds the active expert count.
        const int broad_limit = tokens <= kSingleBlock ? kSmallBatchA4Experts : E;
        const int a4_jobs     = assignments < broad_limit
                                    ? assignments / columns + assignments / kMinimumA4Reuse
                                    : jobs;
        const auto launch_tma = [&](int width, int max_jobs, ExpertRoute route) {
            tma::contract_h2048(true, width, experts.bank.gate_up, gu, dn, s.experts, coefficients,
                                max_jobs, tokens, s.selected, route, execution);
            tma::contract_h2048(false, width, experts.bank.down, dn, dn, s.experts, coefficients,
                                max_jobs, tokens, s.selected, route, execution);
        };
        launch_tma(columns, a4_jobs, A4);
        if (wide_a4) {
            const int wide_jobs = assignments / 128 + std::min(E, assignments / kWideA4Reuse);
            launch_tma(128, wide_jobs, A4Wide);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& s, TokenValidity validity,
            CudaExecutionView execution, bool programmatic, bool shared_prepared) {
    const bool fp8   = shared && shared->weights.gate_up.weight.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const int tokens = x.ne[1];
    if (subset.kind != ExpertSubsetKind::None) {
        if (tokens > kDecode) {
            launch_grouped(x, profile, experts, routes, subset, s, execution, programmatic);
        } else if (fp8) {
            if (!shared_prepared) launch_shared_gate(x, *shared, s, execution);
            launch_vector_gate(x, experts.bank.gate_up, static_cast<const int*>(routes.ids.data),
                               subset, s, execution, programmatic);
            launch_decode_down(experts.bank.down, routes, subset, *shared, mode, destination, s,
                               validity, execution);
            return;
        } else if (shared) {
            launch_vector(x, experts, routes, subset, s,
                          FloatContribution{s.experts.routed_sum, validity}, execution,
                          programmatic);
        } else {
            with_output(
                destination, mode,
                [&](auto output) {
                    launch_vector(x, experts, routes, subset, s, output, execution, programmatic);
                },
                validity);
            return;
        }
    }
    if (fp8) {
        if (!shared_prepared) launch_shared_gate(x, *shared, s, execution);
        launch_shared_down(x, *shared, mode, destination, s, validity, execution);
        return;
    }
    const float* shared_values = nullptr;
    if (shared) {
        auto scratch                  = s.shared_q8_output;
        auto shared_storage           = s.shared_q8;
        shared_storage.token_validity = validity;
        const groupwise_int::SharedPlan plan{
            .token   = {.paths_per_block = 1, .output_rows = 4, .single_token = tokens == 1},
            .columns = tokens >= kSharedMma ? 64 : 0};
        groupwise_int::launch_shared_swiglu(x, *shared, MoeEpilogue::Write, scratch, shared_storage,
                                            plan, execution);
        shared_values = static_cast<const float*>(scratch.data);
    }
    with_output(
        destination, mode,
        [&](auto output) {
            finish<<<(tokens * H + 255) / 256, 256, 0, execution.stream()>>>(
                s.experts.routed_sum, shared_values, output, tokens * H);
        },
        validity);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
