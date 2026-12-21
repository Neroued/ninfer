#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/kda/launch.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

// Produce each normalized key, query and gate once per CTA. A warp owns a
// token during preparation and a stripe of value rows during recurrence.
template <int Rows, int AdjacentTiles, class StateT>
__global__ __launch_bounds__(128, 2) void kda_record_four_kernel(
    const __grid_constant__ KdaKernelArgs a, __nv_bfloat16* keys, float* deltas, float* alphas,
    common::FastDivisorU31 group, int batch_begin) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / AdjacentTiles;
    const int tile = blockIdx.z * AdjacentTiles + blockIdx.x % AdjacentTiles;
    const int b      = batch_begin + blockIdx.y;
    const int qh     = group.divide(head);
    const int dk     = lane * 4;
    const int dv     = (tile * 4 + warp) * Rows;
    const auto first = std::int64_t(b) * a.width;
    const int valid  = a.valid_columns ? a.valid_columns[b] : a.width;
    auto* out        = static_cast<__nv_bfloat16*>(a.out);
    if (lane < Rows) {
        for (int t = valid; t < a.width; ++t) {
            out[((first + t) * a.value_heads + head) * 128 + dv + lane] = __float2bfloat16(0.F);
        }
    }
    if (!valid) { return; }

    float state[Rows][4]{};
    __shared__ float4 key[4][32], query[4][32], decay[4][32];
    __shared__ float values[4][128], beta[4];
    const float scale = expf(a.a_log[head]);
    const auto bias   = common::load_vec<float4>(a.dt_bias + head * 128 + dk);
    const float db[]{bias.x, bias.y, bias.z, bias.w};
    auto normalized = [&](const void* ptr, std::int64_t index) {
        float x[4];
        common::load_bf16x4(x, static_cast<const __nv_bfloat16*>(ptr) + index);
        const float sq  = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        const float inv = rsqrtf(common::warp_sum(sq) + common::kLinearQkL2NormEps);
        return make_float4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
    };
    for (int base = 0; base < valid; base += 4) {
        if (base + warp < valid) {
            const auto tc = first + base + warp;
            const auto qo = (tc * a.qk_heads + qh) * 128 + dk;
            const auto vo = (tc * a.value_heads + head) * 128 + dk;
            float gate[4], value[4];
            common::load_bf16x4(gate, static_cast<const __nv_bfloat16*>(a.g) + vo);
            common::load_bf16x4(value, static_cast<const __nv_bfloat16*>(a.v) + vo);
            key[warp][lane]   = normalized(a.k, qo);
            query[warp][lane] = normalized(a.q, qo);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gate[j] =
                    common::exp2_approx_ftz(a.lower_bound * common::kLog2E *
                                            common::sigmoid_approx(scale * (gate[j] + db[j])));
            }
            decay[warp][lane] = make_float4(gate[0], gate[1], gate[2], gate[3]);
            common::store_vec(values[warp] + dk,
                              make_float4(value[0], value[1], value[2], value[3]));
            if (tile == 0) {
                common::store_vec(alphas + vo, decay[warp][lane]);
                if (head == 0 || group.divide(head - 1) != qh) {
                    common::store_vec(keys + qo, common::load_vec<uint2>(
                                                     static_cast<const __nv_bfloat16*>(a.k) + qo));
                }
            }
            if (lane == 0) {
                beta[warp] = common::sigmoid_approx(__bfloat162float(
                    static_cast<const __nv_bfloat16*>(a.beta)[tc * a.value_heads + head]));
            }
        }
        // Issue the token reads before the larger state sweep. Each state
        // element is read once and remains in registers across record windows.
        if (base == 0 && is_valid_state_offset(a.src_offsets[b])) {
            constexpr auto load = std::is_same_v<StateT, float> ? StateLoadPolicy::Cached
                                                                 : StateLoadPolicy::NoAllocL1;
            const auto* src = reinterpret_cast<const StateT*>(
                static_cast<const std::byte*>(a.state_in) + a.src_offsets[b]);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                load_state_4<load>(state[r], src + (head * 128 + dv + r) * 128 + dk);
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (base + t >= valid) { break; }
            const auto k = key[t][lane], q = query[t][lane], g = decay[t][lane];
            const float kv[]{k.x, k.y, k.z, k.w}, qv[]{q.x, q.y, q.z, q.w},
                gv[]{g.x, g.y, g.z, g.w};
            float delta = 0.F, output = 0.F;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float pred = 0.F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    state[r][j] *= gv[j];
                    pred = fmaf(state[r][j], kv[j], pred);
                }
                const float d = beta[t] * (values[t][dv + r] - common::warp_sum(pred));
                float readout = 0.F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    state[r][j] = fmaf(d, kv[j], state[r][j]);
                    readout     = fmaf(state[r][j], qv[j], readout);
                }
                readout = common::warp_sum(readout);
                if (r == lane) {
                    delta  = d;
                    output = readout;
                }
            }
            if (lane < Rows) {
                const auto idx = ((first + base + t) * a.value_heads + head) * 128 + dv + lane;
                deltas[idx]    = delta;
                out[idx]       = __float2bfloat16(output * a.scale);
            }
        }
        if (base + 4 < valid) { __syncthreads(); }
    }
}

inline constexpr int kRecWinCap = 16;

template <int BlockDv, int Cap>
struct alignas(16) KdaRecordWindow {
    __nv_bfloat16 key[Cap][128];
    __nv_bfloat16 query[Cap][128];
    __nv_bfloat16 gate[Cap][128];
    __nv_bfloat16 value[Cap][BlockDv];
    float beta[Cap];
};

template <int Warps, int RowsPerSub, bool Normalize, class StateT>
__global__ __launch_bounds__(Warps * 32, 2) void kda_replay_record_kernel(
    const __grid_constant__ KdaKernelArgs args, __nv_bfloat16* __restrict__ key_record,
    float* __restrict__ delta_record, float* __restrict__ alpha_record,
    common::FastDivisorU31 qk_div, int batch_begin) {
    constexpr int kBlockDv = Warps * 2 * RowsPerSub;
    constexpr int kTiles   = 128 / kBlockDv;
    constexpr int kThreads = Warps * 32;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int sub          = lane >> 4;
    const int slane        = lane & 15;
    const int col          = slane * 8;

    const int group        = args.value_heads / args.qk_heads;
    const int g_idx        = static_cast<int>(blockIdx.x) / kTiles;
    const int tile         = static_cast<int>(blockIdx.x) % kTiles;
    const int by           = static_cast<int>(blockIdx.y);
    const int b            = batch_begin + static_cast<int>(qk_div.divide(by));
    const int qh           = by - (b - batch_begin) * args.qk_heads;
    const int head         = qh * group + g_idx;
    const int dv_tile_base = tile * kBlockDv;
    const int warp_dv_base = dv_tile_base + warp * (2 * RowsPerSub);
    const int dv_row       = warp_dv_base + sub * RowsPerSub;

    const int valid         = args.valid_columns ? args.valid_columns[b] : args.width;
    const std::int64_t col0 = static_cast<std::int64_t>(b) * args.width;
    auto* out_p             = static_cast<__nv_bfloat16*>(args.out);
    if (valid <= 0) {
        for (int t = 0; t < args.width; ++t) {
            const std::int64_t vo = ((col0 + t) * args.value_heads + head) * 128;
            if (lane == 0) {
                if constexpr (RowsPerSub == 1)
                    common::store_vec(out_p + vo + warp_dv_base, std::uint32_t{0});
                else
                    common::store_vec(out_p + vo + warp_dv_base, uint2{0, 0});
            }
        }
        return;
    }

    __shared__ KdaRecordWindow<kBlockDv, kRecWinCap> sm;

    const auto* q_p    = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p    = static_cast<const __nv_bfloat16*>(args.k);
    const auto* v_p    = static_cast<const __nv_bfloat16*>(args.v);
    const auto* g_p    = static_cast<const __nv_bfloat16*>(args.g);
    const auto* beta_p = static_cast<const __nv_bfloat16*>(args.beta);

    const int first_win    = min(valid, kRecWinCap);
    constexpr int kValVecs = kBlockDv / 8;
    for (int i = tid; i < first_win * 16; i += kThreads) {
        const int t           = i >> 4;
        const int c8          = (i & 15) << 3;
        const std::int64_t qo = ((col0 + t) * args.qk_heads + qh) * 128 + c8;
        const std::int64_t go = ((col0 + t) * args.value_heads + head) * 128 + c8;
        common::cp_async<16, Cache::ca>(&sm.key[t][c8], k_p + qo);
        common::cp_async<16, Cache::ca>(&sm.query[t][c8], q_p + qo);
        common::cp_async<16, Cache::ca>(&sm.gate[t][c8], g_p + go);
    }
    for (int i = tid; i < first_win * kValVecs; i += kThreads) {
        const int t           = i / kValVecs;
        const int c8          = (i % kValVecs) << 3;
        const std::int64_t vo = ((col0 + t) * args.value_heads + head) * 128 + dv_tile_base + c8;
        common::cp_async<16, Cache::ca>(&sm.value[t][c8], v_p + vo);
    }
    if (tid < first_win) {
        sm.beta[tid] = common::sigmoid_approx(
            __bfloat162float(beta_p[(col0 + tid) * args.value_heads + head]));
    }
    common::cp_commit();

    const std::int64_t soff = args.src_offsets[b];
    const bool valid_src    = is_valid_state_offset(soff);
    float state[RowsPerSub][8];
    if (valid_src) {
        const auto* st = reinterpret_cast<const StateT*>(
                             static_cast<const std::byte*>(args.state_in) + soff) +
                         static_cast<std::int64_t>(head) * 128 * 128;
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            load_state_8<true>(state[r], st + (dv_row + r) * 128 + col);
        }
    } else {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
#pragma unroll
            for (int c = 0; c < 8; ++c) { state[r][c] = 0.0F; }
        }
    }

    const float a_scale  = expf(args.a_log[head]);
    const float lb_log2e = args.lower_bound * common::kLog2E;
    const float4 db0     = common::load_vec<float4>(args.dt_bias + head * 128 + col);
    const float4 db1     = common::load_vec<float4>(args.dt_bias + head * 128 + col + 4);
    const float dt_b[8]{db0.x, db0.y, db0.z, db0.w, db1.x, db1.y, db1.z, db1.w};

    const bool write_key   = (tile == 0 && g_idx == 0 && warp == 0 && sub == 0);
    const bool write_alpha = (tile == 0 && warp == 0 && sub == 0);

    for (int t_base = 0; t_base < valid; t_base += kRecWinCap) {
        const int win_len = min(kRecWinCap, valid - t_base);
        if (t_base > 0) {
            for (int i = tid; i < win_len * 16; i += kThreads) {
                const int t           = i >> 4;
                const int c8          = (i & 15) << 3;
                const std::int64_t qo = ((col0 + t_base + t) * args.qk_heads + qh) * 128 + c8;
                const std::int64_t go = ((col0 + t_base + t) * args.value_heads + head) * 128 + c8;
                common::cp_async<16, Cache::ca>(&sm.key[t][c8], k_p + qo);
                common::cp_async<16, Cache::ca>(&sm.query[t][c8], q_p + qo);
                common::cp_async<16, Cache::ca>(&sm.gate[t][c8], g_p + go);
            }
            for (int i = tid; i < win_len * kValVecs; i += kThreads) {
                const int t  = i / kValVecs;
                const int c8 = (i % kValVecs) << 3;
                const std::int64_t vo =
                    ((col0 + t_base + t) * args.value_heads + head) * 128 + dv_tile_base + c8;
                common::cp_async<16, Cache::ca>(&sm.value[t][c8], v_p + vo);
            }
            if (tid < win_len) {
                sm.beta[tid] = common::sigmoid_approx(
                    __bfloat162float(beta_p[(col0 + t_base + tid) * args.value_heads + head]));
            }
            common::cp_commit();
        }
        common::cp_wait<0>();
        __syncthreads();

        for (int t = 0; t < win_len; ++t) {
            const std::int64_t tc = col0 + t_base + t;
            const std::int64_t vo = (tc * args.value_heads + head) * 128;

            float key[8];
            const uint4 key_bits = load_bf16_8(key, sm.key[t] + col);
            if (write_key) {
                const std::int64_t qo = (tc * args.qk_heads + qh) * 128 + col;
                store_uint4_streaming(key_record + qo, key_bits);
            }
            if constexpr (Normalize) {
                float sum = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) { sum = fmaf(key[c], key[c], sum); }
                sum             = common::warp_sum<16>(sum);
                const float inv = rsqrtf(sum + common::kLinearQkL2NormEps);
#pragma unroll
                for (int c = 0; c < 8; ++c) { key[c] *= inv; }
            }

            float gv[8];
            load_bf16_8(gv, sm.gate[t] + col);
            float alpha[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                alpha[c] = common::exp2_approx_ftz(
                    lb_log2e * common::sigmoid_approx(a_scale * (gv[c] + dt_b[c])));
            }
            if (write_alpha) {
                store_float4_streaming(alpha_record + vo + col,
                                       make_float4(alpha[0], alpha[1], alpha[2], alpha[3]));
                store_float4_streaming(alpha_record + vo + col + 4,
                                       make_float4(alpha[4], alpha[5], alpha[6], alpha[7]));
            }

            const float bv = sm.beta[t];
            float deltas[RowsPerSub];
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                const float val = __bfloat162float(sm.value[t][dv_row - dv_tile_base + r]);
                float dot       = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    state[r][c] *= alpha[c];
                    dot = fmaf(state[r][c], key[c], dot);
                }
                dot       = common::warp_sum<16>(dot);
                deltas[r] = bv * (val - dot);
#pragma unroll
                for (int c = 0; c < 8; ++c) { state[r][c] = fmaf(deltas[r], key[c], state[r][c]); }
            }

            if constexpr (RowsPerSub == 1) {
                const float d_hi = __shfl_xor_sync(common::kFullWarpMask, deltas[0], 16);
                if (lane == 0) {
                    common::store_vec(delta_record + vo + warp_dv_base,
                                      make_float2(deltas[0], d_hi));
                }
            } else {
                const float d2 = __shfl_xor_sync(common::kFullWarpMask, deltas[0], 16);
                const float d3 = __shfl_xor_sync(common::kFullWarpMask, deltas[1], 16);
                if (lane == 0) {
                    store_float4_streaming(delta_record + vo + warp_dv_base,
                                           make_float4(deltas[0], deltas[1], d2, d3));
                }
            }

            float query[8];
            load_bf16_8(query, sm.query[t] + col);
            if constexpr (Normalize) {
                float sum = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) { sum = fmaf(query[c], query[c], sum); }
                sum             = common::warp_sum<16>(sum);
                const float inv = rsqrtf(sum + common::kLinearQkL2NormEps);
#pragma unroll
                for (int c = 0; c < 8; ++c) { query[c] *= inv; }
            }

            float o_vals[RowsPerSub];
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                float dot = 0.0F;
#pragma unroll
                for (int c = 0; c < 8; ++c) { dot = fmaf(state[r][c], query[c], dot); }
                o_vals[r] = common::warp_sum<16>(dot);
            }
            if constexpr (RowsPerSub == 1) {
                const float o_hi = __shfl_xor_sync(common::kFullWarpMask, o_vals[0], 16);
                if (lane == 0) {
                    common::store_vec(out_p + vo + warp_dv_base,
                                      __floats2bfloat162_rn(o_vals[0] * args.scale,
                                                            o_hi * args.scale));
                }
            } else {
                const std::uint32_t p0 =
                    common::pack_bf16x2(o_vals[0] * args.scale, o_vals[1] * args.scale);
                const std::uint32_t p1 = __shfl_xor_sync(common::kFullWarpMask, p0, 16);
                if (lane == 0) { common::store_vec(out_p + vo + warp_dv_base, uint2{p0, p1}); }
            }
        }
        if (t_base + kRecWinCap < valid) { __syncthreads(); }
    }

    for (int t = valid; t < args.width; ++t) {
        const std::int64_t vo = ((col0 + t) * args.value_heads + head) * 128;
        if (lane == 0) {
            if constexpr (RowsPerSub == 1)
                common::store_vec(out_p + vo + warp_dv_base, std::uint32_t{0});
            else
                common::store_vec(out_p + vo + warp_dv_base, uint2{0, 0});
        }
    }
}

} // namespace

void launch_kda_replay_record(const KdaKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, const TargetPolicy& policy,
                              cudaStream_t stream) {
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * args.batch;
    const bool narrow = (total_heads * 8 < static_cast<std::int64_t>(policy.hw.sm_count) * 3);
    const auto qk_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(args.qk_heads));
    const int group   = args.value_heads / args.qk_heads;

    if (policy.hw.sm_count <= 64 && args.normalize_qk && args.width >= 2 &&
        (args.width <= 4 || args.value_heads <= 32 || (args.width <= 8 && total_heads <= 256))) {
        const auto div = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
        auto launch    = [&]<int Rows, int AdjacentTiles, class StateT>() {
            static_assert(32 % (Rows * AdjacentTiles) == 0);
            for (int b0 = 0; b0 < args.batch; b0 += 65535) {
                const dim3 grid(args.value_heads * AdjacentTiles, std::min(65535, args.batch - b0),
                                32 / (Rows * AdjacentTiles));
                kda_record_four_kernel<Rows, AdjacentTiles, StateT>
                    <<<grid, 128, 0, stream>>>(args, static_cast<__nv_bfloat16*>(key_record),
                                                  delta_record, alpha_record, div, b0);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        auto dispatch = [&]<int Rows>() {
            if (args.state_dtype == DType::BF16) {
                launch.template operator()<Rows, 1, __nv_bfloat16>();
            } else {
                launch.template operator()<Rows, 1, float>();
            }
        };
        // Group the four stripes of each head when a broad sweep would evict
        // its Q/K, gate and value columns before the next stripe uses them.
        // Smaller FP32 grids trade some reuse for independent state reads.
        if (args.width <= 8 && args.state_dtype == DType::FP32 && total_heads >= 512) {
            launch.template operator()<8, 4, float>();
        } else if (args.width <= 4 && args.state_dtype == DType::BF16 && total_heads >= 2048) {
            launch.template operator()<8, 4, __nv_bfloat16>();
        } else if (args.width <= 4 && args.state_dtype == DType::BF16 &&
                   args.value_heads <= 32 && total_heads >= 512) {
            // Pair stripes to reuse token columns while leaving two tile planes
            // for the smaller 32-head grids.
            launch.template operator()<8, 2, __nv_bfloat16>();
        } else if (args.width <= 4 && args.state_dtype == DType::FP32 && args.batch > 1 &&
                   total_heads >= 64) {
            // 92 regs (5 CTAs/SM, 0 spills) with paired stripes beats <2, 1, float>
            // (79 regs, 6 CTAs/SM) by halving redundant token-prep CTAs while keeping
            // >= 5 CTAs/SM saturated for total_heads >= 64 (e.g. GLM5Next TP=2 H=32, B>=2).
            launch.template operator()<4, 2, float>();
        } else if (args.state_dtype == DType::BF16 && args.value_heads <= 32 && args.batch > 1 &&
                   args.width <= 4) {
            // Keep 6-CTA/SM <2, 1, bf16> for compact-SM BF16 grids below total_heads=512;
            // FP32 uses <4, 2, float> above (or <4, 1, float> below) without instantiating
            // the shadowed <2, 1, float> kernel.
            launch.template operator()<2, 1, __nv_bfloat16>();
        } else if (args.value_heads <= 32 &&
                   (args.width >= 12 || (args.batch == 1 && args.width > 4))) {
            dispatch.template operator()<8>();
        } else {
            dispatch.template operator()<4>();
        }
        return;
    }

    const auto submit = [&]<int Warps, int RowsPerSub, bool Norm, class StateT>() {
        constexpr int kTiles     = 128 / (Warps * 2 * RowsPerSub);
        const int max_b_per_step = std::max(1, 65535 / args.qk_heads);
        for (int b0 = 0; b0 < args.batch; b0 += max_b_per_step) {
            const int nb = std::min(max_b_per_step, args.batch - b0);
            const dim3 grid(static_cast<unsigned>(group * kTiles),
                            static_cast<unsigned>(nb * args.qk_heads));
            kda_replay_record_kernel<Warps, RowsPerSub, Norm, StateT>
                <<<grid, Warps * 32, 0, stream>>>(
                    args, static_cast<__nv_bfloat16*>(key_record), delta_record, alpha_record,
                    qk_div, b0);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    const auto d_state = [&]<int W, int R, bool N>() {
        if (args.state_dtype == DType::BF16) submit.template operator()<W, R, N, __nv_bfloat16>();
        else submit.template operator()<W, R, N, float>();
    };
    const auto d_norm = [&]<int W, int R>() {
        if (args.normalize_qk) d_state.template operator()<W, R, true>();
        else d_state.template operator()<W, R, false>();
    };
    if (narrow) d_norm.template operator()<4, 1>();
    else d_norm.template operator()<4, 2>();
}

} // namespace ninfer::ops::sm12x::linear_attn
