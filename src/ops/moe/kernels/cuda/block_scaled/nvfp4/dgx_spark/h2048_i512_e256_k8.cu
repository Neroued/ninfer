#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_i512_e256_k8.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_decode.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_activation.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_vector.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/tma.cuh"
#include "ops/moe/kernels/cuda/block_scaled/clamped/nvfp4/a16.cuh"
#include "ops/moe/kernels/cuda/block_scaled/grouping.cuh"
#include "ops/moe/kernels/cuda/output.cuh"
#include <cuda_fp8.h>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
constexpr int kHistogramAssignments = 1024;
namespace contraction               = block_scaled::nvfp4::tma;
namespace a16                       = grouped::nvfp4::a16;

__device__ void publish(grouped::Groups g, int count, int columns, int* selected) {
    __shared__ int scan[E / 32];
    const int expert = threadIdx.x;
    g.counts[expert] = count;
    block_scaled::publish_load_range<E>(g.load_range, count);
    const int end     = block_scaled::inclusive_expert_scan<E>(count, scan);
    g.offsets[expert] = g.cursors[expert] = end - count;
    if (expert == E - 1) g.offsets[E] = end;
    const int jobs    = (count + columns - 1) / columns;
    const int end_job = block_scaled::inclusive_expert_scan<E>(jobs, scan);
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[end_job - jobs + j] = expert;
        g.job_columns[end_job - jobs + j] = j * columns;
    }
    if (expert == E - 1) {
        *g.jobs = end_job;
        if (selected) *selected = g.load_range[1] >= kGroupedA4Load;
    }
}

struct SmallGrouping {
    int* selected;
    float* routed_sum;
    int tokens;
    bool clear_sum;

    __device__ void wait() const {}

    __device__ void publish_groups(grouped::Groups g, int count, int columns) const {
        publish(g, count, columns, selected);
        if (clear_sum) {
            auto* sums = reinterpret_cast<float4*>(routed_sum);
            for (int i = threadIdx.x; i < tokens * (H / 4); i += E) sums[i] = {};
        }
    }

    __device__ bool pack(grouped::Groups) const { return true; }
};

template <int Warps>
__global__ __launch_bounds__(Warps * 32, 3) void decode_vector_gate(
    const __nv_bfloat16* x, ExpertMatrixDeviceView bank, const int* ids, ExpertSubsetKind subset,
    const int* mask, __nv_bfloat16* product) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int task = blockIdx.x * Warps + warp; task < K * I; task += gridDim.x * Warps) {
        const int route = task / I, row = task % I;
        const int expert = ids[route];
        if (!expert_in_subset(subset, mask, expert)) continue;
        const auto weight = decode::nvfp4::resolve<true>(bank, expert);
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
        if (!lane) product[route * I + row] = __float2bfloat16_rn(ExpertProduct{}(gate, up));
    }
}

__global__ void count_routes(const int* ids, ExpertSubsetKind subset, const int* mask,
                             int* histograms, int assignments) {
    __shared__ int counts[E];
    const int tid = threadIdx.x, begin = blockIdx.x * kHistogramAssignments;
    counts[tid] = 0;
    __syncthreads();
    for (int a = begin + tid; a < min(begin + kHistogramAssignments, assignments); a += E) {
        const int e = ids[a];
        if (expert_in_subset(subset, mask, e)) atomicAdd(counts + e, 1);
    }
    __syncthreads();
    histograms[blockIdx.x * E + tid] = counts[tid];
}

__global__ void scan_routes(grouped::Groups g, const int* histograms, int tiles, int columns,
                            int* selected) {
    int count = 0;
    for (int i = 0; i < tiles; ++i) count += histograms[i * E + threadIdx.x];
    publish(g, count, columns, selected);
}

// Quantize each token once into a compact L2-resident NVFP4 buffer (tokens * H * 9/16),
// optionally also producing row-wise FP8 E4M3 activations for the shared expert in the
// same sweep, and clear routed_sum with streaming stores to avoid polluting L2.
__global__ void quantize_input(const __nv_bfloat16* x, grouped::Storage e, float divisor,
                               const int* selected, std::uint8_t* fp8_codes, float* fp8_scales) {
    const int token = blockIdx.x, group = threadIdx.x;
    auto* sums = reinterpret_cast<float4*>(e.routed_sum + std::int64_t(token) * H);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto* dst = sums + group + i * (H / 16);
        asm volatile("st.global.cs.v4.b32 [%0], {0,0,0,0};" ::"l"(dst) : "memory");
    }
    const __nv_bfloat16* src = x + std::int64_t(token) * H + group * 16;
    if (fp8_codes) {
        const auto lo = common::load_vec<uint4>(src);
        const auto hi = common::load_vec<uint4>(src + 8);
        const unsigned words[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float2 vals[8];
        float maximum = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = common::bf16x2_bits_to_float2(words[i]);
            maximum = fmaxf(maximum, fmaxf(fabsf(vals[i].x), fabsf(vals[i].y)));
        }
        maximum = common::warp_max(maximum);
        __shared__ float warp_maxima[4];
        __shared__ float token_inv;
        const int warp = group >> 5, lane = group & 31;
        if (lane == 0) warp_maxima[warp] = maximum;
        __syncthreads();
        if (warp == 0) {
            float m = lane < 4 ? warp_maxima[lane] : 0.0F;
            m       = common::warp_max(m);
            if (lane == 0) {
                const float scale = m > 0.0F ? m / 448.0F : 0.0F;
                fp8_scales[token] = scale;
                token_inv         = scale > 0.0F ? 1.0F / scale : 0.0F;
            }
        }
        __syncthreads();
        const float inv = token_inv;
        alignas(16) std::uint16_t packed[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            packed[i] = __nv_cvt_float2_to_fp8x2(make_float2(vals[i].x * inv, vals[i].y * inv),
                                                 __NV_SATFINITE, __NV_E4M3);
        common::store_vec(fp8_codes + std::int64_t(token) * H + group * 16,
                          common::load_vec<uint4>(packed));
    }
    if (selected && !*selected) return;
    const auto q    = common::quantize_nvfp4_k16(src, divisor);
    const int index = token * (H / 16) + group;
    common::store_vec(e.input_codes + index * 8, make_uint2(q.codes_lo, q.codes_hi));
    static_cast<std::uint8_t*>(e.input_scales)[index] = q.scale;
}

template <class Output>
__global__ void finish(const float* routed, Output out, int tokens) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * H) return;
    const int token = index / H;
    const bool live = out.is_live(token);
    out.store(index, out.initial(index, live) + (live ? routed[index] : 0.F), live);
}

__device__ __forceinline__ void decode_nvfp4_group(int2 codes, unsigned scale_code,
                                                     unsigned (&w)[8]) {
    const unsigned short scale_pair = static_cast<unsigned short>(scale_code * 257);
    unsigned scale;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(scale_pair));
    const unsigned words[2]{static_cast<unsigned>(codes.x), static_cast<unsigned>(codes.y)};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned code = (words[p >> 2] >> ((p & 3) * 8)) & 255;
        asm("{ .reg .b8 c;\n"
            "  cvt.u8.u32 c, %1;\n"
            "  cvt.rn.bf16x2.e2m1x2 %0, c;\n"
            "  mul.rn.bf16x2 %0, %0, %2; }"
            : "=r"(w[p])
            : "r"(code), "r"(scale));
    }
}

__device__ __forceinline__ void dot_nvfp4_decoded(const unsigned (&w)[8], uint4 x0, uint4 x1,
                                                  float& even, float& odd) {
    const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        asm("{ .reg .b16 a0,a1,b0,b1;\n"
            "  mov.b32 {a0,a1}, %2;\n"
            "  mov.b32 {b0,b1}, %3;\n"
            "  fma.rn.f32.bf16 %0, a0, b0, %0;\n"
            "  fma.rn.f32.bf16 %1, a1, b1, %1; }"
            : "+f"(even), "+f"(odd)
            : "r"(xv[p]), "r"(w[p]));
    }
}

template <int Warps, int MaxLoad>
__global__ __launch_bounds__(Warps * 32, 4) void grouped_vector_gate(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView bank, grouped::Groups groups,
    grouped::A16Product product, int maximum_load, const int* selected) {
    if (selected && *selected != 0) return;
    if (groups.load_range && groups.load_range[0] > maximum_load) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int jobs = *groups.jobs;
    for (int task = blockIdx.x * Warps + warp; task < jobs * I; task += gridDim.x * Warps) {
        const int job = task / I, row = task % I;
        const int expert = groups.job_experts[job];
        const int begin = groups.offsets[expert], end = groups.offsets[expert + 1];
        const int load = end - begin;
        if (load <= 0 || load > maximum_load) continue;
        const auto weight = decode::nvfp4::resolve<true>(bank, expert);
        if (!weight.codes) {
            if (!lane) {
                for (int c = 0; c < load; ++c)
                    a16::store_product<false, true>(product, std::int64_t(begin + c) * I + row, 0.F);
            }
            continue;
        }
        int toks[MaxLoad];
#pragma unroll
        for (int c = 0; c < MaxLoad; ++c)
            toks[c] = c < load ? groups.assignments[begin + c] / K : 0;
        // Issue all 4 contiguous 512B bursts for the entire H=2048 gate+up row together.
        const int g0_idx = lane * 2;
        const int g1_idx = g0_idx + 64;
        const auto g0    = decode::load_pairs<H>(weight, row, g0_idx);
        const auto u0    = decode::load_pairs<H>(weight, row + I, g0_idx);
        const auto g1    = decode::load_pairs<H>(weight, row, g1_idx);
        const auto u1    = decode::load_pairs<H>(weight, row + I, g1_idx);
        float gate_e[MaxLoad]{}, gate_o[MaxLoad]{}, up_e[MaxLoad]{}, up_o[MaxLoad]{};
        const auto contract_pair = [&](decode::GroupPair g, decode::GroupPair u, int base_group) {
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int col_off = (base_group + part) * 16;
                const int2 gc = part == 0 ? make_int2(g.codes.x, g.codes.y)
                                          : make_int2(g.codes.z, g.codes.w);
                const int2 uc = part == 0 ? make_int2(u.codes.x, u.codes.y)
                                          : make_int2(u.codes.z, u.codes.w);
                unsigned w[8];
                decode_nvfp4_group(gc, (g.scales >> (8 * part)) & 255, w);
#pragma unroll
                for (int c = 0; c < MaxLoad; ++c) {
                    if (c >= load) break;
                    const auto* xp = x + std::int64_t(toks[c]) * H + col_off;
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(xp),
                                      common::load_vec<uint4>(xp + 8), gate_e[c], gate_o[c]);
                }
                decode_nvfp4_group(uc, (u.scales >> (8 * part)) & 255, w);
#pragma unroll
                for (int c = 0; c < MaxLoad; ++c) {
                    if (c >= load) break;
                    const auto* xp = x + std::int64_t(toks[c]) * H + col_off;
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(xp),
                                      common::load_vec<uint4>(xp + 8), up_e[c], up_o[c]);
                }
            }
        };
        contract_pair(g0, u0, g0_idx);
        contract_pair(g1, u1, g1_idx);
        const float inv_div = 1.0F / weight.divisor;
#pragma unroll
        for (int c = 0; c < MaxLoad; ++c) {
            if (c >= load) break;
            const float g_val = common::warp_reduce_sum(gate_e[c] + gate_o[c]) * inv_div;
            const float u_val = common::warp_reduce_sum(up_e[c] + up_o[c]) * inv_div;
            if (!lane)
                a16::store_product<false, true>(product, std::int64_t(begin + c) * I + row,
                                                ExpertProduct{}(g_val, u_val));
        }
    }
}

template <int Warps, int MaxLoad, int RowsPerHalfWarp = 2>
__global__ __launch_bounds__(Warps * 32, 3) void grouped_vector_down(
    ExpertMatrixDeviceView bank, grouped::Groups groups, grouped::A16Product product,
    const float* __restrict__ coefficients, float* __restrict__ sum, int maximum_load,
    const int* selected) {
    if (selected && *selected != 0) return;
    if (groups.load_range && groups.load_range[0] > maximum_load) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = lane >> 4, sublane = lane & 15, group = sublane * 2;
    const int jobs = *groups.jobs;
    constexpr int kRowTiles = H / (2 * RowsPerHalfWarp);
    for (int task = blockIdx.x * Warps + warp; task < jobs * kRowTiles; task += gridDim.x * Warps) {
        const int job = task / kRowTiles, row_tile = task % kRowTiles;
        const int expert = groups.job_experts[job];
        const int begin = groups.offsets[expert], end = groups.offsets[expert + 1];
        const int load = end - begin;
        if (load <= 0 || load > maximum_load) continue;
        const auto weight = decode::nvfp4::resolve<true>(bank, expert);
        if (!weight.codes) continue;
        const int base_row = row_tile * (2 * RowsPerHalfWarp) + half;
        // Issue contiguous 256B weight bursts for all rows together for high DRAM MLP.
        decode::GroupPair encoded[RowsPerHalfWarp];
#pragma unroll
        for (int r = 0; r < RowsPerHalfWarp; ++r)
            encoded[r] = decode::load_pairs<I>(weight, base_row + r * 2, group);
        const float inv_div = 1.0F / weight.divisor;
        int asgn[MaxLoad];
        float coeff[MaxLoad];
#pragma unroll
        for (int c = 0; c < MaxLoad; ++c) {
            asgn[c]  = c < load ? groups.assignments[begin + c] : 0;
            coeff[c] = c < load ? coefficients[asgn[c]] * inv_div : 0.F;
        }
#pragma unroll
        for (int r = 0; r < RowsPerHalfWarp; ++r) {
            const int row = base_row + r * 2;
            float acc_e[MaxLoad]{}, acc_o[MaxLoad]{};
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int2 c_bits = part == 0 ? make_int2(encoded[r].codes.x, encoded[r].codes.y)
                                              : make_int2(encoded[r].codes.z, encoded[r].codes.w);
                unsigned w[8];
                decode_nvfp4_group(c_bits, (encoded[r].scales >> (8 * part)) & 255, w);
                const int col_off = (group + part) * 16;
#pragma unroll
                for (int c = 0; c < MaxLoad; ++c) {
                    if (c >= load) break;
                    const std::int64_t off = std::int64_t(begin + c) * I + col_off;
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(product.values + off),
                                      common::load_vec<uint4>(product.values + off + 8), acc_e[c],
                                      acc_o[c]);
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(product.residual + off),
                                      common::load_vec<uint4>(product.residual + off + 8), acc_e[c],
                                      acc_o[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < MaxLoad; ++c) {
                if (c >= load) break;
                const float dot = common::warp_sum<16>(acc_e[c] + acc_o[c]);
                if (!sublane)
                    atomicAdd(sum + std::int64_t(asgn[c] / K) * H + row, dot * coeff[c]);
            }
        }
    }
}

template <bool Gate, int Columns, int Rows, bool Compensated>
void project_a16(const Tensor& x, const ExpertMatrixDeviceView& bank, int columns, int jobs,
                 const float* coefficients, const grouped::Storage& s, CudaExecutionView execution,
                 int minimum_load, int maximum_load, const int* selected) {
    constexpr bool kRegisters = Gate && !Compensated;
    constexpr int kStep       = Compensated || kRegisters ? 128 : 64;
    using S = a16::Schedule<I, Gate, Rows, Columns, kStep, 2, false, kRegisters, H, Compensated>;
    constexpr auto kernel = a16::grouped<I, Gate, Rows, Columns, kStep, 2, false, false, kRegisters,
                                         H, ExpertProduct, true, Compensated, K, true>;
    const int subtiles    = common::div_up(std::min(columns, maximum_load), Columns);
    const int max_blocks  = (!Gate && Compensated && Columns == 8) ? 3 : 4;
    const int blocks      = std::min(jobs * ((Gate ? I : H) / S::feature_rows) * subtiles,
                                     max_blocks * execution.multiprocessor_count());
    const int shared      = common::prepare_shared<sizeof(a16::Tile<S>), kernel>();
    kernel<<<blocks, Rows, shared, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), bank, s.groups, s.a16_product, nullptr,
        coefficients, s.routed_sum, columns, ExpertProduct{}, minimum_load, maximum_load, 0,
        grouped::Nvfp4A16Dispatch{}, selected, 0);
}

template <int Columns>
void project_a4(const CudaSwiGLUExperts& experts, const grouped::Storage& s, const float* alpha,
                int jobs, int tokens, CudaExecutionView execution, const int* selected) {
    const float gu = experts.activation_calibration.gate_up.scalar_divisor();
    const float dn = experts.activation_calibration.down.scalar_divisor();
    if constexpr (Columns == 128) {
        // 16 consumer warps + 4 producer warps (setmaxnreg 32/112): 41.7% active warps,
        // 3-stage TMA pipeline, 4 row tiles (half input reads), L2-resident gather4 inputs.
        using Gate = contraction::Shape<H, I, K, ExpertProduct, true, true, 128, 128, 3, 4, 4, true,
                                        128, false, false, 1, true>;
        contraction::launch<Gate, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, 1>(
            experts.bank.gate_up, {nullptr, gu}, {nullptr, dn}, {}, s, alpha, jobs, tokens, true,
            execution, selected, 1);
        // For RowMajor prefill (tokens >= 2048), Step=256 issues 128B full-line TMA loads
        // in only 2 K-steps while keeping the 1 MiB L2 routed_sum slice hot with zero spills.
        if (tokens >= 2048) {
            using Down = contraction::Shape<H, I, K, ExpertProduct, true, false, 128, 64, 2, 2, 4,
                                            true, 256, true, true, 1, false>;
            contraction::launch<Down, CU_TENSOR_MAP_L2_PROMOTION_NONE, 1>(
                experts.bank.down, {nullptr, dn}, {nullptr, dn}, {}, s, alpha, jobs, tokens, false,
                execution, selected, 1);
            return;
        }
        using Down = contraction::Shape<H, I, K, ExpertProduct, true, false, 128, 64, 2, 2, 4,
                                        true, 128, true, false, 2, false>;
        contraction::launch<Down, CU_TENSOR_MAP_L2_PROMOTION_NONE, 2>(
            experts.bank.down, {nullptr, dn}, {nullptr, dn}, {}, s, alpha, jobs, tokens, false,
            execution, selected, 1);
        return;
    } else {
        constexpr int token_warps      = Columns / 16 > 4 ? 4 : Columns / 16;
        constexpr int down_token_warps = Columns > 32 ? 2 : 1;
        using Gate = contraction::Shape<H, I, K, ExpertProduct, true, true, Columns, 64, 3, 2,
                                        token_warps, true, 128, false, false, 2, true>;
        using Down = contraction::Shape<H, I, K, ExpertProduct, true, false, Columns, 128, 2, 4,
                                        down_token_warps, true, 128, true, false, 2, false>;
        contraction::launch<Gate, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, 2>(
            experts.bank.gate_up, {nullptr, gu}, {nullptr, dn}, {}, s, alpha, jobs, tokens, true,
            execution, selected, 1);
        contraction::launch<Down, CU_TENSOR_MAP_L2_PROMOTION_NONE, 2>(
            experts.bank.down, {nullptr, dn}, {nullptr, dn}, {}, s, alpha, jobs, tokens, false,
            execution, selected, 1);
    }
}

void launch_grouped(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                    ExpertSubset subset, const ScaledSwiGLUTerm* deferred_shared, const Storage& s,
                    CudaExecutionView execution) {
    const int tokens = x.ne[1], assignments = tokens * K;
    const int columns = job_columns(tokens), jobs = assignments / columns + E;
    const auto* ids   = static_cast<const int*>(routes.ids.data);
    const auto* mask  = static_cast<const int*>(subset.mask.data);
    const auto* alpha = static_cast<const float*>(routes.coefficients.data);
    const auto stream = execution.stream();
    const auto& e     = s.experts;
    const bool a4     = e.input_codes && contraction::affine(experts.bank.gate_up, H, 2 * I) &&
                    contraction::affine(experts.bank.down, I, H);
    const bool fuse_shared_fp8 =
        a4 && deferred_shared && shared_a8(tokens, deferred_shared->weights.gate_up.policy);
    auto* selected = a4 ? s.a4_selected : nullptr;
    if (tokens <= kSingleBlock) {
        block_scaled::group_small<E, K, kSingleBlock, false><<<1, E, 0, stream>>>(
            ids, subset.kind, mask, e.groups, tokens, columns, nullptr,
            SmallGrouping{selected, e.routed_sum, tokens, !a4});
    } else {
        const int tiles = common::div_up(assignments, kHistogramAssignments);
        count_routes<<<tiles, E, 0, stream>>>(ids, subset.kind, mask, s.histograms, assignments);
        scan_routes<<<1, E, 0, stream>>>(e.groups, s.histograms, tiles, columns, selected);
        block_scaled::pack_routes<K, false><<<common::div_up(assignments, E), E, 0, stream>>>(
            ids, subset.kind, mask, e.groups, tokens, nullptr);
    }
    if (a4) {
        const float gu = experts.activation_calibration.gate_up.scalar_divisor();
        quantize_input<<<tokens, H / 16, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), e, gu, selected,
            fuse_shared_fp8 ? s.shared_quantized.codes : nullptr,
            fuse_shared_fp8 ? s.shared_quantized.scales : nullptr);
        // Consume L2-hot shared FP8 codes before routed expert weights stream through L2.
        if (deferred_shared)
            launch_shared_gate(x, *deferred_shared, s, execution, fuse_shared_fp8);
        if (columns == 16)
            project_a4<16>(experts, e, alpha, jobs, tokens, execution, selected);
        else if (columns == 32)
            project_a4<32>(experts, e, alpha, jobs, tokens, execution, selected);
        else if (columns == 64)
            project_a4<64>(experts, e, alpha, jobs, tokens, execution, selected);
        else
            project_a4<128>(experts, e, alpha, jobs, tokens, execution, selected);
    } else {
        if (deferred_shared) launch_shared_gate(x, *deferred_shared, s, execution, false);
        if (tokens > kSingleBlock) {
            CUDA_CHECK(
                cudaMemsetAsync(e.routed_sum, 0, std::size_t(tokens) * H * sizeof(float), stream));
        }
    }
    // The grouping scan selects the precision on the device. Both launches
    // check the same flag before touching their aliased product storage.
    if (!a4 || selected) {
        const auto project = [&]<int C, int GateRows, bool Compensated>(int first, int last) {
            project_a16<true, C, GateRows, Compensated>(x, experts.bank.gate_up, columns, jobs,
                                                        alpha, e, execution, first, last, selected);
            project_a16<false, C, 128, Compensated>(x, experts.bank.down, columns, jobs, alpha, e,
                                                    execution, first, last, selected);
        };
        if (a16_compensated(tokens)) {
            constexpr int kGateWarps = 8, kDownWarps = 8, kVectorLoad = 2, kDownRows = 2;
            const int sms       = execution.multiprocessor_count();
            const int gate_grid = std::min(jobs * (I / kGateWarps), 4 * sms);
            const int down_grid = std::min(jobs * (H / (kDownWarps * 2 * kDownRows)), 3 * sms);
            grouped_vector_gate<kGateWarps, kVectorLoad><<<gate_grid, kGateWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), experts.bank.gate_up, e.groups,
                e.a16_product, kVectorLoad, selected);
            grouped_vector_down<kDownWarps, kVectorLoad, kDownRows>
                <<<down_grid, kDownWarps * 32, 0, stream>>>(experts.bank.down, e.groups,
                                                            e.a16_product, alpha, e.routed_sum,
                                                            kVectorLoad, selected);
            if (tokens > kVectorLoad) project.template operator()<8, 64, true>(kVectorLoad, 8);
            if (tokens > 8) project.template operator()<16, 64, true>(8, tokens);
        } else {
            project.template operator()<32, 128, false>(0, tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch(const Tensor& x, const SwiGLUProfile&, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& s, TokenValidity validity,
            CudaExecutionView execution, bool shared_prepared) {
    const int tokens    = x.ne[1];
    const auto stream   = execution.stream();
    const auto* ids     = static_cast<const int*>(routes.ids.data);
    const auto* mask    = static_cast<const int*>(subset.mask.data);
    const auto* alpha   = static_cast<const float*>(routes.coefficients.data);
    const auto finisher = [&](auto out) {
        finish<<<common::div_up(tokens * H, 256), 256, 0, stream>>>(s.experts.routed_sum, out,
                                                                    tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    const bool defer_shared =
        shared && !shared_prepared && subset.kind != ExpertSubsetKind::None && tokens != kDecode;
    if (shared && !shared_prepared && !defer_shared) launch_shared_gate(x, *shared, s, execution);
    if (subset.kind != ExpertSubsetKind::None) {
        if (tokens == kDecode) {
            constexpr int warps  = 8;
            const int grid       = std::min(K * I / warps, execution.multiprocessor_count() * 3);
            auto* decode_product = static_cast<__nv_bfloat16*>(s.decode_product);
            decode_vector_gate<warps><<<grid, warps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), experts.bank.gate_up, ids, subset.kind,
                mask, decode_product);
            CUDA_CHECK(cudaGetLastError());
            if (shared) {
                launch_decode_down(experts.bank.down, routes, subset, *shared, mode, destination, s,
                                   validity, execution);
            } else {
                with_output(
                    destination, mode,
                    [&](auto out) {
                        decode::launch_down(decode_product, experts.bank.down, ids, alpha,
                                            subset.kind, mask, out, execution);
                    },
                    validity);
            }
            return;
        }
        launch_grouped(x, experts, routes, subset, defer_shared ? shared : nullptr, s, execution);
    }
    if (shared) {
        launch_shared_down(x, *shared, mode, destination, s, validity, execution);
    } else {
        with_output(destination, mode, [&](auto out) { finisher(out); }, validity);
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
