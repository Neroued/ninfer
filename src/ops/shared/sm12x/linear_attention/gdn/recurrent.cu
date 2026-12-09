#include "ops/shared/sm12x/linear_attention/gdn/launch.h"
#include "ninfer/core/pdl.cuh"
#include "ops/common/numeric/math.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/linear_attention/core/state_io.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

inline constexpr int kLanes = 32;
inline constexpr int kCols  = 4; // 128 / 32 = 4 elems/lane -> low reg pressure, high occupancy!

template <bool Normalize>
__device__ __forceinline__ void normalize_qk_32(float (&x)[kCols]) {
    if constexpr (Normalize) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kCols; ++i) { sum = fmaf(x[i], x[i], sum); }
        sum             = common::warp_sum<kLanes>(sum);
        const float inv = rsqrtf(sum + common::kLinearQkL2NormEps);
#pragma unroll
        for (int i = 0; i < kCols; ++i) { x[i] *= inv; }
    }
}

template <int RowsPerWarp>
__device__ __forceinline__ void store_warp_out(__nv_bfloat16* out_row_base,
                                               const float (&o_vals)[RowsPerWarp], float scale,
                                               int lane, int warp_dv_base) {
    if (lane == 0) {
        if constexpr (RowsPerWarp == 2) {
            common::store_vec(out_row_base + warp_dv_base,
                              __floats2bfloat162_rn(o_vals[0] * scale, o_vals[1] * scale));
        } else {
            static_assert(RowsPerWarp == 4);
            const uint2 packed{
                common::pack_bf16x2(o_vals[0] * scale, o_vals[1] * scale),
                common::pack_bf16x2(o_vals[2] * scale, o_vals[3] * scale),
            };
            common::store_vec(out_row_base + warp_dv_base, packed);
        }
    }
}

template <int RowsPerWarp>
__device__ __forceinline__ void zero_warp_out(__nv_bfloat16* out_row_base, int lane,
                                              int warp_dv_base) {
    if (lane == 0) {
        if constexpr (RowsPerWarp == 2) {
            common::store_vec(out_row_base + warp_dv_base, std::uint32_t{0});
        } else {
            static_assert(RowsPerWarp == 4);
            common::store_vec(out_row_base + warp_dv_base, uint2{0, 0});
        }
    }
}

template <int RowsPerWarp, bool Normalize, bool Streaming, bool SingleToken, class StateT>
__device__ __forceinline__ void run_gdn_seq(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, const StateT* src_state, bool valid_src, StateT* dst_state,
    __nv_bfloat16* __restrict__ out, std::int64_t col_base, int valid, int qk_heads,
    int value_heads, int qh, int head, float scale, int lane, int warp_dv_base) {
    constexpr StateLoadPolicy kLoadPol =
        Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
    const int col = lane * kCols;

    float state[RowsPerWarp][kCols];
    if (valid_src) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            load_state_4<kLoadPol>(state[r], src_state + (warp_dv_base + r) * 128 + col);
        }
    } else {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) { state[r][c] = 0.0F; }
        }
    }

    auto step_one = [&](int t) {
        const std::int64_t tc   = col_base + t;
        const std::int64_t qk_o = (tc * qk_heads + qh) * 128;
        const std::int64_t v_o  = (tc * value_heads + head) * 128;
        const std::int64_t gb_o = tc * value_heads + head;

        float key[kCols];
        load_bf16_4(key, k + qk_o + col);
        normalize_qk_32<Normalize>(key);

        const float alpha = expf(g[gb_o]);
        const float bv    = beta[gb_o];

#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float val = __bfloat162float(v[v_o + warp_dv_base + r]);
            float dot       = 0.0F;
#pragma unroll
            for (int c = 0; c < kCols; ++c) { dot = fmaf(state[r][c], key[c], dot); }
            dot               = common::warp_sum<kLanes>(dot);
            const float delta = bv * (val - alpha * dot);
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
                state[r][c] = fmaf(delta, key[c], alpha * state[r][c]);
            }
        }

        float query[kCols];
        load_bf16_4(query, q + qk_o + col);
        normalize_qk_32<Normalize>(query);

        float o_vals[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < kCols; ++c) { dot = fmaf(state[r][c], query[c], dot); }
            o_vals[r] = common::warp_sum<kLanes>(dot);
        }
        store_warp_out<RowsPerWarp>(out + v_o, o_vals, scale, lane, warp_dv_base);
    };

    if constexpr (SingleToken) {
        step_one(0);
    } else {
        for (int t = 0; t < valid; ++t) { step_one(t); }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        store_state_4<Streaming>(dst_state + (warp_dv_base + r) * 128 + col, state[r]);
    }
}

template <int Warps, int RowsPerWarp, bool Batched, bool Normalize, bool Streaming,
          bool SingleToken, class StateT>
__global__ __launch_bounds__(Warps * 32, 4) void gdn_recurrent_kernel(
    const __grid_constant__ GdnKernelArgs args, common::FastDivisorU31 qk_div, int batch_begin) {
    constexpr int kBlockDv = Warps * RowsPerWarp;
    constexpr int kTiles   = 128 / kBlockDv;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;

    const int group        = args.value_heads / args.qk_heads;
    const int g_idx        = static_cast<int>(blockIdx.x) / kTiles;
    const int tile         = static_cast<int>(blockIdx.x) % kTiles;
    const int by           = static_cast<int>(blockIdx.y);
    const int b            = Batched ? (batch_begin + static_cast<int>(qk_div.divide(by))) : 0;
    const int qh           = Batched ? (by - (b - batch_begin) * args.qk_heads) : by;
    const int head         = qh * group + g_idx;
    const int warp_dv_base = tile * kBlockDv + warp * RowsPerWarp;

    const std::int64_t col_base =
        SingleToken ? static_cast<std::int64_t>(b) : (static_cast<std::int64_t>(b) * args.width);
    const int valid = (Batched && args.valid_columns) ? args.valid_columns[b]
                                                      : (SingleToken ? 1 : args.width);
    auto* out_p     = static_cast<__nv_bfloat16*>(args.out);

    if (valid <= 0) {
        if constexpr (SingleToken) {
            const std::int64_t v_o = (col_base * args.value_heads + head) * 128;
            zero_warp_out<RowsPerWarp>(out_p + v_o, lane, warp_dv_base);
        } else {
            for (int t = 0; t < args.width; ++t) {
                const std::int64_t v_o = ((col_base + t) * args.value_heads + head) * 128;
                zero_warp_out<RowsPerWarp>(out_p + v_o, lane, warp_dv_base);
            }
        }
        return;
    }

    const StateT* src_state       = nullptr;
    bool valid_src                = false;
    StateT* dst_state             = nullptr;
    const std::int64_t head_elems = static_cast<std::int64_t>(head) * 128 * 128;
    if constexpr (Batched) {
        const std::int64_t soff = args.src_offsets[b];
        valid_src               = is_valid_state_offset(soff);
        if (valid_src) {
            src_state = reinterpret_cast<const StateT*>(
                            static_cast<const std::byte*>(args.state_in) + soff) +
                        head_elems;
        }
        const std::int64_t doff = args.dst_offsets[b];
        dst_state = reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) +
                    head_elems;
    } else {
        valid_src = (args.state_in != nullptr);
        if (valid_src) { src_state = static_cast<const StateT*>(args.state_in) + head_elems; }
        dst_state = static_cast<StateT*>(args.state_out) + head_elems;
    }

    run_gdn_seq<RowsPerWarp, Normalize, Streaming, SingleToken>(
        static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
        static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
        dst_state, out_p, col_base, valid, args.qk_heads, args.value_heads, qh, head, args.scale,
        lane, warp_dv_base);

    if constexpr (!SingleToken) {
        for (int t = valid; t < args.width; ++t) {
            const std::int64_t v_o = ((col_base + t) * args.value_heads + head) * 128;
            zero_warp_out<RowsPerWarp>(out_p + v_o, lane, warp_dv_base);
        }
    }
}

template <int Warps, int RowsPerWarp, bool Normalize, bool Streaming, class StateT>
__global__ __launch_bounds__(Warps * 32, 4) void gdn_recurrent_ragged_short_kernel(
    const __grid_constant__ GdnKernelArgs args, const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* __restrict__ header,
    const std::int32_t* __restrict__ short_segments, common::FastDivisorU31 qk_div) {
    if (header != nullptr) { pdl::wait_for_dependencies(); }
    const int num_short = (header != nullptr) ? header->num_short : args.batch;
    if (num_short <= 0) { return; }

    constexpr int kBlockDv = Warps * RowsPerWarp;
    constexpr int kTiles   = 128 / kBlockDv;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;

    const int group        = args.value_heads / args.qk_heads;
    const int g_idx        = static_cast<int>(blockIdx.x) / kTiles;
    const int tile         = static_cast<int>(blockIdx.x) % kTiles;
    const int warp_dv_base = tile * kBlockDv + warp * RowsPerWarp;

    const int total_pairs = num_short * args.qk_heads;
    for (int pair = static_cast<int>(blockIdx.y); pair < total_pairs;
         pair += static_cast<int>(gridDim.y)) {
        const int idx   = static_cast<int>(qk_div.divide(pair));
        const int qh    = pair - idx * args.qk_heads;
        const int head  = qh * group + g_idx;
        const int seg   = (short_segments != nullptr) ? short_segments[idx] : idx;
        const int begin = cu_seqlens[seg];
        const int len   = cu_seqlens[seg + 1] - begin;

        const std::int64_t head_elems = static_cast<std::int64_t>(head) * 128 * 128;
        const std::int64_t soff       = args.src_offsets[seg];
        const std::int64_t doff       = args.dst_offsets[seg];
        const bool valid_src          = is_valid_state_offset(soff);
        const StateT* src_state       = valid_src
                                            ? (reinterpret_cast<const StateT*>(
                                                   static_cast<const std::byte*>(args.state_in) +
                                                   soff) +
                                               head_elems)
                                            : nullptr;
        StateT* dst_state =
            reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) + head_elems;
        if (len <= 0) {
            const bool same_slot = valid_src && (args.state_in == args.state_out) && (soff == doff);
            if (!same_slot) {
                const int col = lane * kCols;
                float st[kCols]{};
                for (int r = 0; r < RowsPerWarp; ++r) {
                    if (valid_src) {
                        load_state_4<StateLoadPolicy::Cached>(st,
                                                              src_state + (warp_dv_base + r) * 128 + col);
                    }
                    store_state_4<Streaming>(dst_state + (warp_dv_base + r) * 128 + col, st);
                }
            }
            continue;
        }

        run_gdn_seq<RowsPerWarp, Normalize, Streaming, false>(
            static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
            static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
            dst_state, static_cast<__nv_bfloat16*>(args.out), begin, len, args.qk_heads,
            args.value_heads, qh, head, args.scale, lane, warp_dv_base);
    }
}

template <bool Batched>
void launch_gdn_recurrent_impl(const GdnKernelArgs& args, const TargetPolicy& policy,
                               cudaStream_t stream) {
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * args.batch;
    const bool narrow              = (total_heads * 8 < static_cast<std::int64_t>(policy.hw.sm_count));
    const std::size_t state_bytes  = static_cast<std::size_t>(total_heads) * 128ULL * 128ULL *
                                     dtype_size(args.state_dtype);
    const bool streaming = (state_bytes * 2 >
                            static_cast<std::size_t>(static_cast<double>(policy.hw.l2_bytes) * 0.85));
    const bool single_tok = (args.width == 1);
    const auto qk_div     = common::FastDivisorU31::make(static_cast<std::uint32_t>(args.qk_heads));
    const int group       = args.value_heads / args.qk_heads;

    const auto dispatch_shape =
        [&]<int Warps, int RowsPerWarp, bool Norm, bool Stream, bool Single, class StateT>() {
            constexpr int kTiles       = 128 / (Warps * RowsPerWarp);
            const int max_b_per_launch = std::max(1, 65535 / args.qk_heads);
            for (int b0 = 0; b0 < args.batch; b0 += max_b_per_launch) {
                const int nb = std::min(max_b_per_launch, args.batch - b0);
                const dim3 grid(static_cast<unsigned>(group * kTiles),
                                static_cast<unsigned>(nb * args.qk_heads));
                gdn_recurrent_kernel<Warps, RowsPerWarp, Batched, Norm, Stream, Single, StateT>
                    <<<grid, Warps * 32, 0, stream>>>(args, qk_div, b0);
            }
            CUDA_CHECK(cudaGetLastError());
        };

    const auto d_state = [&]<int W, int R, bool N, bool S, bool ST>() {
        if (args.state_dtype == DType::BF16)
            dispatch_shape.template operator()<W, R, N, S, ST, __nv_bfloat16>();
        else
            dispatch_shape.template operator()<W, R, N, S, ST, float>();
    };
    const auto d_single = [&]<int W, int R, bool N, bool S>() {
        if (single_tok) d_state.template operator()<W, R, N, S, true>();
        else d_state.template operator()<W, R, N, S, false>();
    };
    const auto d_stream = [&]<int W, int R, bool N>() {
        if (streaming) d_single.template operator()<W, R, N, true>();
        else d_single.template operator()<W, R, N, false>();
    };
    const auto d_norm = [&]<int W, int R>() {
        if (args.normalize_qk) d_stream.template operator()<W, R, true>();
        else d_stream.template operator()<W, R, false>();
    };
    if (narrow) d_norm.template operator()<4, 2>();
    else d_norm.template operator()<4, 4>();
}

} // namespace

void launch_gdn_recurrent_direct(const GdnKernelArgs& args, const TargetPolicy& policy,
                                 cudaStream_t stream) {
    launch_gdn_recurrent_impl<false>(args, policy, stream);
}

void launch_gdn_recurrent_batched(const GdnKernelArgs& args, const TargetPolicy& policy,
                                  cudaStream_t stream) {
    launch_gdn_recurrent_impl<true>(args, policy, stream);
}

void launch_gdn_recurrent_ragged_short(const GdnKernelArgs& args, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments, std::int32_t max_seqs,
                                       const TargetPolicy& policy, cudaStream_t stream) {
    constexpr int kWarps = 4;
    constexpr int kRows  = 4; // BlockDv = 16 -> 8 tiles/head
    constexpr int kTiles = 128 / (kWarps * kRows);
    const int group      = args.value_heads / args.qk_heads;
    const auto qk_div    = common::FastDivisorU31::make(static_cast<std::uint32_t>(args.qk_heads));
    const unsigned grid_y = static_cast<unsigned>(
        std::min<std::int64_t>(65535, static_cast<std::int64_t>(max_seqs) * args.qk_heads));
    const dim3 grid(static_cast<unsigned>(group * kTiles), grid_y);

    const std::size_t state_bytes = static_cast<std::size_t>(args.value_heads) * max_seqs *
                                    128ULL * 128ULL * dtype_size(args.state_dtype);
    const bool streaming = (state_bytes * 2 >
                            static_cast<std::size_t>(static_cast<double>(policy.hw.l2_bytes) * 0.85));

    const auto submit = [&]<bool Norm, bool Stream, class StateT>() {
        if (header != nullptr) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(kWarps * 32), 0, stream},
                gdn_recurrent_ragged_short_kernel<kWarps, kRows, Norm, Stream, StateT>, args,
                cu_seqlens, header, short_segments, qk_div));
        } else {
            gdn_recurrent_ragged_short_kernel<kWarps, kRows, Norm, Stream, StateT>
                <<<grid, kWarps * 32, 0, stream>>>(args, cu_seqlens, nullptr, nullptr, qk_div);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto d_stream = [&]<bool N, class StateT>() {
        if (streaming) submit.template operator()<N, true, StateT>();
        else submit.template operator()<N, false, StateT>();
    };
    if (args.state_dtype == DType::BF16) {
        if (args.normalize_qk) d_stream.template operator()<true, __nv_bfloat16>();
        else d_stream.template operator()<false, __nv_bfloat16>();
    } else {
        if (args.normalize_qk) d_stream.template operator()<true, float>();
        else d_stream.template operator()<false, float>();
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
