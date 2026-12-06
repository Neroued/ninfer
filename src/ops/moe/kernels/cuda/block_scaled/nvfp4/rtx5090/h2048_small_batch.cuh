#pragma once

#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_decode.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_activation.cuh"
#include "ops/moe/kernels/cuda/block_scaled/grouping.cuh"
#include "ops/common/cuda/mma.cuh"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::small {

using decode::H;
using decode::I;
using decode::K;
constexpr int E = Shape::experts;

__device__ inline void compact(const int* ids, int tokens, SmallGroups groups) {
    __shared__ unsigned masks[E], slots[2][E];
    __shared__ int scan[E / 32];
    const int tid = threadIdx.x;
    masks[tid] = slots[0][tid] = slots[1][tid] = 0;
    __syncthreads();
    if (tid < tokens * K && ids[tid] >= 0) {
        const int expert = ids[tid], token = tid / K;
        atomicOr(masks + expert, 1u << token);
        atomicOr(&slots[token / 8][expert], unsigned(tid % K) << (3 * (token % 8)));
    }
    __syncthreads();
    const int end = block_scaled::inclusive_expert_scan<E>(masks[tid] != 0, scan);
    if (masks[tid]) groups.list[end - 1] = {tid, masks[tid], {slots[0][tid], slots[1][tid]}};
    if (tid == E - 1) *groups.count = end;
}

static __global__ void group_routes(const int* ids, int tokens, SmallGroups groups) {
    compact(ids, tokens, groups);
}

// The public routes have at most one slot per expert and token. The mask and
// packed three-bit slots keep every assignment for one expert in one vector load.
__device__ inline int assignment(SmallExpert group, int token) {
    return token * K + ((group.slots[token / 8] >> (3 * (token % 8))) & (K - 1));
}

// Each lane quad supplies a disjoint K64 segment. The eight diagonal MMA
// outputs are the partial dot products of two weight rows with one activation.
template <int Features>
struct PackedRowPair {
    static_assert(Features % 512 == 0);
    static constexpr int chunks = Features / 512;
    uint4 codes[chunks];
    unsigned scales[chunks];

    __device__ void load(decode::nvfp4::Matrix w, int first, int second) {
        const int lane = threadIdx.x % 32;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            const int k = i * 8 + lane / 4, col = k * 32 + (lane % 4) * 4;
            const auto* a = w.codes + first * (Features / 2) + col;
            const auto* b = w.codes + second * (Features / 2) + col;
            codes[i]      = {common::load_vec<unsigned>(a), common::load_vec<unsigned>(b),
                             common::load_vec<unsigned>(a + 16), common::load_vec<unsigned>(b + 16)};
            scales[i]     = common::load_vec<unsigned>(
                w.scales +
                common::nvfp4_scale_byte_offset(lane % 2 ? second : first, k * 4, Features));
        }
    }

    __device__ float2 dot(PackedRows input, int token) const {
        const int lane = threadIdx.x % 32, segment = lane / 4;
        float c[4]{};
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            const int k   = i * 8 + segment;
            const auto* b = input.codes + token * (Features / 2) + k * 32 + (lane % 4) * 4;
            const unsigned bs =
                common::load_vec<unsigned>(input.scales + token * (Features / 16) + k * 4);
            const auto a = codes[i];
            common::mma_nvfp4_e4m3(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w,
                                   common::load_vec<unsigned>(b),
                                   common::load_vec<unsigned>(b + 16), scales[i], bs);
        }
        float lo = (segment & 1) ? c[1] : c[0], hi = (segment & 1) ? c[3] : c[2];
        // The diagonal is in lanes 0,4,9,13,18,22,27,31.
#pragma unroll
        for (int delta : {4, 9, 18}) {
            lo += __shfl_xor_sync(0xffffffff, lo, delta);
            hi += __shfl_xor_sync(0xffffffff, hi, delta);
        }
        return {lo, hi};
    }
};

__device__ inline float rescale(float v, float factor, float weight, float input,
                                float coefficient = 1.F) {
    return isfinite(factor) && (factor != 0.F || coefficient == 0.F)
               ? v * factor
               : static_cast<float>(double(v) * coefficient / weight / input);
}

// A warp holds its pair of weight rows across all tokens in the group.
template <bool Packed>
__global__ __launch_bounds__(256, 2) void vector_gate(const __nv_bfloat16* x,
                                                      ExpertMatrixDeviceView bank,
                                                      SmallGroups groups, ExpertSubsetKind subset,
                                                      const int* mask, __nv_bfloat16* product,
                                                      PackedRows input, PackedRows packed_product,
                                                      float gu, float dn) {
    constexpr int warps = 8, rows = Packed ? 16 : 8;
    __shared__ float values[Packed ? kSmallBatch : 1][rows];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int count = *groups.count;
    for (int tile = blockIdx.x; tile < count * (I / rows); tile += gridDim.x) {
        const int first  = tile % (I / rows) * rows;
        const auto group = groups.list[tile / (I / rows)];
        if (!expert_in_subset(subset, mask, group.expert)) continue;
        const auto w = decode::nvfp4::resolve<true>(bank, group.expert);
#pragma unroll
        for (int panel = 0; panel < rows / warps; ++panel) {
            const int row = first + panel * warps + warp;
            PackedRowPair<H> packed;
            decode::GroupPair g[2], u[2];
            if (w.codes) {
                if constexpr (Packed)
                    packed.load(w, row, row + I);
                else {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        g[i] = decode::load_pairs<H>(w, row, lane * 2 + i * 64);
                        u[i] = decode::load_pairs<H>(w, row + I, lane * 2 + i * 64);
                    }
                }
            }
            for (unsigned live = group.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
                float v     = 0;
                if (w.codes) {
                    float gate, up;
                    if constexpr (Packed) {
                        const auto dot     = packed.dot(input, t);
                        const float factor = 1.F / (gu * w.divisor);
                        gate               = rescale(dot.x, factor, w.divisor, gu);
                        up                 = rescale(dot.y, factor, w.divisor, gu);
                    } else {
                        float ge = 0, go = 0, ue = 0, uo = 0;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const auto* in = x + t * H + (lane * 2 + i * 64) * 16;
                            const auto a   = common::load_vec<uint4>(in),
                                       b   = common::load_vec<uint4>(in + 8);
                            const auto c   = common::load_vec<uint4>(in + 16),
                                       d   = common::load_vec<uint4>(in + 24);
                            decode::dot_group<0>(g[i], a, b, ge, go);
                            decode::dot_group<1>(g[i], c, d, ge, go);
                            decode::dot_group<0>(u[i], a, b, ue, uo);
                            decode::dot_group<1>(u[i], c, d, ue, uo);
                        }
                        gate = common::warp_reduce_sum(ge + go) / w.divisor;
                        up   = common::warp_reduce_sum(ue + uo) / w.divisor;
                    }
                    v = ExpertProduct{}(gate, up);
                }
                if (!lane) {
                    if constexpr (Packed)
                        values[t][panel * warps + warp] = v;
                    else
                        product[assignment(group, t) * I + row] = __float2bfloat16_rn(v);
                }
            }
        }
        if constexpr (Packed) {
            __syncthreads();
            const int t = threadIdx.x / 8, pair = threadIdx.x % 8;
            const bool live      = t < kSmallBatch && ((group.tokens >> t) & 1);
            const unsigned peers = __ballot_sync(0xffffffff, live);
            if (live) {
                const auto v = common::load_vec<float2>(values[t] + pair * 2);
                float m      = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
                for (int d = 1; d < 8; d *= 2) m = fmaxf(m, __shfl_xor_sync(peers, m, d, 8));
                const auto q  = ExpertProduct{}.quantizer(dn);
                const auto sc = q.scale(m);
                const int a   = assignment(group, t);
                packed_product.codes[a * (I / 2) + first / 2 + pair] = q.pair(v, sc);
                if (!pair) packed_product.scales[a * (I / 16) + first / 16] = sc;
            }
            __syncthreads();
        }
    }
}

template <bool Packed, int Rows, int Stripes, class Output, class Shared>
__global__
__launch_bounds__((8 + 2 * !std::is_same_v<Shared, decode::NoShared>)*32 * Stripes,
                  1) void vector_down(const __nv_bfloat16* product, PackedRows packed_product,
                                      ExpertMatrixDeviceView bank, SmallGroups groups,
                                      const float* alpha, ExpertSubsetKind subset, const int* mask,
                                      int tokens, float divisor, Output out, Shared shared) {
    constexpr bool has_shared = !std::is_same_v<Shared, decode::NoShared>;
    __shared__ float partial[kSmallBatch * K][Rows], dense[has_shared ? kSmallBatch : 1][Rows];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first = blockIdx.x * Rows;
    for (int i = threadIdx.x; i < tokens * K * Rows; i += blockDim.x)
        partial[i / Rows][i % Rows] = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
    constexpr int stripe_rows = Rows / Stripes;
    const int stripe          = (warp / 8) * stripe_rows;
    if (warp < 8 * Stripes) {
        const int count = *groups.count;
        for (int i = warp % 8; i < count; i += 8) {
            const auto group = groups.list[i];
            if (!expert_in_subset(subset, mask, group.expert)) continue;
            const auto w = decode::nvfp4::resolve<true>(bank, group.expert);
            if (!w.codes) continue;
            PackedRowPair<I> packed[stripe_rows / 2];
            decode::GroupPair weights[stripe_rows / 2];
#pragma unroll
            for (int r = 0; r < stripe_rows; r += 2) {
                if constexpr (Packed)
                    packed[r / 2].load(w, first + stripe + r, first + stripe + r + 1);
                else
                    weights[r / 2] =
                        decode::load_pairs<I>(w, first + stripe + r + lane / 16, 2 * (lane % 16));
            }
            for (unsigned live = group.tokens; live; live &= live - 1) {
                const int a = assignment(group, __ffs(live) - 1);
                if constexpr (Packed) {
                    const float coefficient = alpha[a],
                                factor      = coefficient / (w.divisor * divisor);
#pragma unroll
                    for (int r = 0; r < stripe_rows; r += 2) {
                        const auto v = packed[r / 2].dot(packed_product, a);
                        if (!lane)
                            common::store_vec(
                                partial[a] + stripe + r,
                                make_float2(rescale(v.x, factor, w.divisor, divisor, coefficient),
                                            rescale(v.y, factor, w.divisor, divisor, coefficient)));
                    }
                } else {
                    const auto* in          = product + a * I + (lane % 16) * 32;
                    const auto x0           = common::load_vec<uint4>(in),
                               x1           = common::load_vec<uint4>(in + 8);
                    const auto x2           = common::load_vec<uint4>(in + 16),
                               x3           = common::load_vec<uint4>(in + 24);
                    const float coefficient = alpha[a] / w.divisor;
#pragma unroll
                    for (int r = 0; r < stripe_rows; r += 2) {
                        float e = 0, o = 0;
                        decode::dot_group<0>(weights[r / 2], x0, x1, e, o);
                        decode::dot_group<1>(weights[r / 2], x2, x3, e, o);
                        const float v = common::warp_sum<16>(e + o) * coefficient;
                        if (!(lane % 16)) partial[a][stripe + r + lane / 16] = v;
                    }
                }
            }
        }
    } else if constexpr (has_shared)
        shared.template batch<Rows, 2 * Stripes>(warp - 8 * Stripes, tokens, first, dense);
    __syncthreads();
    for (int i = threadIdx.x; i < tokens * Rows; i += blockDim.x) {
        const int t = i / Rows, r = i % Rows, index = t * H + first + r;
        const bool live = out.is_live(t);
        float v         = out.initial(index, live);
        if constexpr (has_shared) v += dense[t][r];
#pragma unroll
        for (int j = 0; j < K; ++j) v += partial[t * K + j][r];
        out.store(index, v, live);
    }
}
} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::small
