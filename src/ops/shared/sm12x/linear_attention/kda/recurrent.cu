#include "ops/shared/sm12x/linear_attention/kda/launch.h"
#include "ninfer/core/pdl.cuh"
#include "ops/common/numeric/math.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/linear_attention/core/ragged_index.cuh"
#include "ops/shared/sm12x/linear_attention/core/state_io.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

enum class KdaRecMode : int {
    Direct      = 0,
    Batched     = 1,
    RaggedShort = 2,
};

template <int Warps, int RowsPerSub, bool Normalize, bool Streaming, KdaRecMode Mode, class StateT>
__global__ __launch_bounds__(Warps * 32, (RowsPerSub >= 4 ? 2 : 3))
void kda_recurrent_kernel(const __grid_constant__ KdaKernelArgs args,
                          common::FastDivisorU31 qk_div, int batch_begin,
                          const std::int32_t* __restrict__ cu_seqlens,
                          const common::RaggedChunkHeader* __restrict__ ragged_header,
                          const std::int32_t* __restrict__ short_segments) {
    if constexpr (Mode == KdaRecMode::RaggedShort) {
        if (ragged_header != nullptr) { pdl::wait_for_dependencies(); }
    }

    constexpr int kBlockDv = Warps * 2 * RowsPerSub;
    constexpr int kTiles   = 128 / kBlockDv;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = lane >> 4;
    const int slane = lane & 15;
    const int col   = slane * 8;

    const int group        = args.value_heads / args.qk_heads;
    const int g_idx        = static_cast<int>(blockIdx.x) / kTiles;
    const int tile         = static_cast<int>(blockIdx.x) % kTiles;
    const int by           = static_cast<int>(blockIdx.y);
    const int item_idx     = batch_begin + static_cast<int>(qk_div.divide(by));
    const int qh           = by - (item_idx - batch_begin) * args.qk_heads;
    const int head         = qh * group + g_idx;
    const int warp_dv_base = tile * kBlockDv + warp * (2 * RowsPerSub);
    const int dv_row       = warp_dv_base + sub * RowsPerSub;

    int seq_id           = 0;
    std::int64_t tok_col = 0;
    int valid_tokens     = 0;
    int total_width      = 0;

    if constexpr (Mode == KdaRecMode::Direct) {
        seq_id       = 0;
        tok_col      = 0;
        valid_tokens = args.width;
        total_width  = args.width;
    } else if constexpr (Mode == KdaRecMode::Batched) {
        seq_id       = item_idx;
        tok_col      = static_cast<std::int64_t>(seq_id) * args.width;
        valid_tokens = args.valid_columns ? args.valid_columns[seq_id] : args.width;
        total_width  = args.width;
    } else {
        if (ragged_header != nullptr) {
            if (item_idx >= ragged_header->num_short) { return; }
            seq_id = short_segments[item_idx];
        } else {
            seq_id = item_idx;
        }
        tok_col      = cu_seqlens[seq_id];
        valid_tokens = cu_seqlens[seq_id + 1] - static_cast<int>(tok_col);
        total_width  = valid_tokens;
    }

    const std::int64_t head_elems = static_cast<std::int64_t>(head) * 128 * 128;
    const StateT* src_ptr         = nullptr;
    StateT* dst_ptr               = nullptr;
    bool valid_src                = false;
    bool same_slot                = false;

    if constexpr (Mode == KdaRecMode::Direct) {
        valid_src = (args.state_in != nullptr);
        src_ptr   = valid_src ? (static_cast<const StateT*>(args.state_in) + head_elems) : nullptr;
        dst_ptr   = static_cast<StateT*>(args.state_out) + head_elems;
        same_slot = (args.state_in == args.state_out);
    } else {
        const std::int64_t soff = args.src_offsets[seq_id];
        const std::int64_t doff = args.dst_offsets[seq_id];
        valid_src               = is_valid_state_offset(soff);
        src_ptr = valid_src ? (reinterpret_cast<const StateT*>(
                                   static_cast<const std::byte*>(args.state_in) + soff) +
                               head_elems)
                            : nullptr;
        dst_ptr = reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) +
                  head_elems;
        same_slot = valid_src && (args.state_in == args.state_out) && (soff == doff);
    }

    auto* out_p = static_cast<__nv_bfloat16*>(args.out);
    if (valid_tokens <= 0) {
        if (!same_slot) {
            float st[8]{};
            for (int r = 0; r < RowsPerSub; ++r) {
                constexpr StateLoadPolicy kLP = Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
                if (valid_src) { load_state_8_pol<kLP>(st, src_ptr + (dv_row + r) * 128 + col); }
                store_state_8<Streaming>(dst_ptr + (dv_row + r) * 128 + col, st);
            }
        }
        if constexpr (Mode == KdaRecMode::Batched) {
            for (int t = 0; t < total_width; ++t) {
                const std::int64_t vo = ((tok_col + t) * args.value_heads + head) * 128;
                if (lane == 0) {
                    if constexpr (RowsPerSub == 1) {
                        common::store_vec(out_p + vo + warp_dv_base, std::uint32_t{0});
                    } else if constexpr (RowsPerSub == 2) {
                        common::store_vec(out_p + vo + warp_dv_base, uint2{0, 0});
                    } else {
                        common::store_vec(out_p + vo + warp_dv_base, uint4{0, 0, 0, 0});
                    }
                }
            }
        }
        return;
    }

    float state[RowsPerSub][8];
    if (valid_src) {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            constexpr StateLoadPolicy kLP = Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
            load_state_8_pol<kLP>(state[r], src_ptr + (dv_row + r) * 128 + col);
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

    const auto* q_p    = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p    = static_cast<const __nv_bfloat16*>(args.k);
    const auto* v_p    = static_cast<const __nv_bfloat16*>(args.v);
    const auto* g_p    = static_cast<const __nv_bfloat16*>(args.g);
    const auto* beta_p = static_cast<const __nv_bfloat16*>(args.beta);

    for (int t = 0; t < valid_tokens; ++t) {
        const std::int64_t tc = tok_col + t;
        const std::int64_t qo = (tc * args.qk_heads + qh) * 128 + col;
        const std::int64_t vo = (tc * args.value_heads + head) * 128;

        float qv[8], kv[8], gv[8];
        load_bf16_8(qv, q_p + qo);
        load_bf16_8(kv, k_p + qo);
        load_bf16_8(gv, g_p + vo + col);

        if constexpr (Normalize) {
            float qs = 0.0F, ks = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                qs = fmaf(qv[c], qv[c], qs);
                ks = fmaf(kv[c], kv[c], ks);
            }
            qs             = common::warp_sum<16>(qs);
            ks             = common::warp_sum<16>(ks);
            const float qi = rsqrtf(qs + common::kLinearQkL2NormEps);
            const float ki = rsqrtf(ks + common::kLinearQkL2NormEps);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                qv[c] *= qi;
                kv[c] *= ki;
            }
        }

        const float bv =
            common::sigmoid_approx(__bfloat162float(beta_p[tc * args.value_heads + head]));
        float alpha[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            alpha[c] = common::exp2_approx_ftz(
                lb_log2e * common::sigmoid_approx(a_scale * (gv[c] + dt_b[c])));
        }

        float o_vals[RowsPerSub];
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            const float val = __bfloat162float(v_p[vo + dv_row + r]);
            float dot       = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                state[r][c] *= alpha[c];
                dot = fmaf(state[r][c], kv[c], dot);
            }
            dot               = common::warp_sum<16>(dot);
            const float delta = bv * (val - dot);
            float odot        = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                state[r][c] = fmaf(delta, kv[c], state[r][c]);
                odot        = fmaf(state[r][c], qv[c], odot);
            }
            o_vals[r] = common::warp_sum<16>(odot) * args.scale;
        }

        if constexpr (RowsPerSub == 1) {
            const float o_hi = __shfl_xor_sync(common::kFullWarpMask, o_vals[0], 16);
            if (lane == 0) {
                common::store_vec(out_p + vo + warp_dv_base,
                                  __floats2bfloat162_rn(o_vals[0], o_hi));
            }
        } else if constexpr (RowsPerSub == 2) {
            const std::uint32_t p0 = common::pack_bf16x2(o_vals[0], o_vals[1]);
            const std::uint32_t p1 = __shfl_xor_sync(common::kFullWarpMask, p0, 16);
            if (lane == 0) { common::store_vec(out_p + vo + warp_dv_base, uint2{p0, p1}); }
        } else {
            const std::uint32_t p0 = common::pack_bf16x2(o_vals[0], o_vals[1]);
            const std::uint32_t p1 = common::pack_bf16x2(o_vals[2], o_vals[3]);
            const std::uint32_t p2 = __shfl_xor_sync(common::kFullWarpMask, p0, 16);
            const std::uint32_t p3 = __shfl_xor_sync(common::kFullWarpMask, p1, 16);
            if (lane == 0) {
                common::store_vec(out_p + vo + warp_dv_base, uint4{p0, p1, p2, p3});
            }
        }
    }

    if constexpr (Mode == KdaRecMode::Batched) {
        for (int t = valid_tokens; t < total_width; ++t) {
            const std::int64_t vo = ((tok_col + t) * args.value_heads + head) * 128;
            if (lane == 0) {
                if constexpr (RowsPerSub == 1) {
                    common::store_vec(out_p + vo + warp_dv_base, std::uint32_t{0});
                } else if constexpr (RowsPerSub == 2) {
                    common::store_vec(out_p + vo + warp_dv_base, uint2{0, 0});
                } else {
                    common::store_vec(out_p + vo + warp_dv_base, uint4{0, 0, 0, 0});
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        store_state_8<Streaming>(dst_ptr + (dv_row + r) * 128 + col, state[r]);
    }
}

template <KdaRecMode Mode>
void dispatch_kda_recurrent(const KdaKernelArgs& args, int max_items,
                            const std::int32_t* cu_seqlens,
                            const common::RaggedChunkHeader* header,
                            const std::int32_t* short_segments, const TargetPolicy& policy,
                            cudaStream_t stream) {
    if (max_items <= 0) { return; }
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * max_items;
    const std::int64_t sm          = policy.hw.sm_count;
    int rows_per_sub               = 2;
    if (total_heads * 8 < sm * 3) {
        rows_per_sub = 1;
    } else if (total_heads * 4 >= sm * 4 && args.width <= 4) {
        rows_per_sub = 4;
    }

    const std::size_t state_bytes = static_cast<std::size_t>(total_heads) * 128ULL * 128ULL *
                                    dtype_size(args.state_dtype);
    const bool streaming = (state_bytes * 2 >
                            static_cast<std::size_t>(static_cast<double>(policy.hw.l2_bytes) * 0.85));
    const auto qk_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(args.qk_heads));
    const int group   = args.value_heads / args.qk_heads;

    const auto submit = [&]<int RowsPerSub, bool Norm, bool Stream, class StateT>() {
        constexpr int kWarps     = 4;
        constexpr int kBlockDv   = kWarps * 2 * RowsPerSub;
        constexpr int kTiles     = 128 / kBlockDv;
        const int max_b_per_step = std::max(1, 65535 / args.qk_heads);
        for (int b0 = 0; b0 < max_items; b0 += max_b_per_step) {
            const int nb = std::min(max_b_per_step, max_items - b0);
            const dim3 grid(static_cast<unsigned>(group * kTiles),
                            static_cast<unsigned>(nb * args.qk_heads));
            if constexpr (Mode == KdaRecMode::RaggedShort) {
                if (header != nullptr) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid, dim3(kWarps * 32), 0, stream},
                        kda_recurrent_kernel<kWarps, RowsPerSub, Norm, Stream, Mode, StateT>, args,
                        qk_div, b0, cu_seqlens, header, short_segments));
                } else {
                    kda_recurrent_kernel<kWarps, RowsPerSub, Norm, Stream, Mode, StateT>
                        <<<grid, kWarps * 32, 0, stream>>>(args, qk_div, b0, cu_seqlens, nullptr,
                                                           nullptr);
                    CUDA_CHECK(cudaGetLastError());
                }
            } else {
                kda_recurrent_kernel<kWarps, RowsPerSub, Norm, Stream, Mode, StateT>
                    <<<grid, kWarps * 32, 0, stream>>>(args, qk_div, b0, cu_seqlens, header,
                                                       short_segments);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    };

    const auto d_stream = [&]<int R, bool N, class StateT>() {
        if (streaming) submit.template operator()<R, N, true, StateT>();
        else submit.template operator()<R, N, false, StateT>();
    };
    const auto d_state = [&]<int R, bool N>() {
        if (args.state_dtype == DType::BF16) d_stream.template operator()<R, N, __nv_bfloat16>();
        else d_stream.template operator()<R, N, float>();
    };
    const auto d_norm = [&]<int R>() {
        if (args.normalize_qk) d_state.template operator()<R, true>();
        else d_state.template operator()<R, false>();
    };
    if (rows_per_sub == 1) d_norm.template operator()<1>();
    else if (rows_per_sub == 4) d_norm.template operator()<4>();
    else d_norm.template operator()<2>();
}

} // namespace

void launch_kda_recurrent_direct(const KdaKernelArgs& args, const TargetPolicy& policy,
                                 cudaStream_t stream) {
    dispatch_kda_recurrent<KdaRecMode::Direct>(args, 1, nullptr, nullptr, nullptr, policy, stream);
}

void launch_kda_recurrent_batched(const KdaKernelArgs& args, const TargetPolicy& policy,
                                  cudaStream_t stream) {
    dispatch_kda_recurrent<KdaRecMode::Batched>(args, args.batch, nullptr, nullptr, nullptr, policy,
                                                stream);
}

void launch_kda_recurrent_ragged_short(const KdaKernelArgs& args, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments, std::int32_t max_seqs,
                                       const TargetPolicy& policy, cudaStream_t stream) {
    dispatch_kda_recurrent<KdaRecMode::RaggedShort>(args, max_seqs, cu_seqlens, header,
                                                    short_segments, policy, stream);
}

} // namespace ninfer::ops::sm12x::linear_attn
