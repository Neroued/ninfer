#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/kda/launch.h"
#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear_attention/core/ragged_index.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

enum class KdaRecMode : int {
    Direct      = 0,
    Batched     = 1,
    RaggedShort = 2,
    Decode      = 3,
};

template <int Warps, int RowsPerSub, bool Normalize, bool Streaming, KdaRecMode Mode, class StateT>
__global__ __launch_bounds__(Warps * 32, 3)
void kda_recurrent_kernel(const __grid_constant__ KdaKernelArgs args,
                          common::FastDivisorU31 group_div, int batch_begin,
                          const std::int32_t* __restrict__ cu_seqlens,
                          const common::RaggedChunkHeader* __restrict__ ragged_header,
                          const std::int32_t* __restrict__ short_segments) {
    if constexpr (Mode == KdaRecMode::RaggedShort) {
        if (ragged_header != nullptr) { pdl::wait_for_dependencies(); }
    }

    constexpr int kBlockDv = Warps * 2 * RowsPerSub;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = lane >> 4;
    const int slane = lane & 15;
    const int col   = slane * 8;

    // Stream contiguous state tiles of each head together to reuse token inputs.
    constexpr bool kAdjacent = Mode == KdaRecMode::Decode && Streaming;
    constexpr int kTiles     = 128 / kBlockDv;
    const int head         = static_cast<int>(blockIdx.x) / (kAdjacent ? kTiles : 1);
    const int item_idx     = batch_begin + static_cast<int>(blockIdx.y);
    const int tile         = kAdjacent ? static_cast<int>(blockIdx.x) % kTiles
                                       : static_cast<int>(blockIdx.z);
    const int qh           = static_cast<int>(group_div.divide(static_cast<std::uint32_t>(head)));
    const int warp_dv_base = tile * kBlockDv + warp * (2 * RowsPerSub);
    const int dv_row       = warp_dv_base + sub * RowsPerSub;

    auto* out_p = static_cast<__nv_bfloat16*>(args.out);
    int seq_id           = 0;
    std::int64_t tok_col = 0;
    int valid_tokens     = 0;

    if constexpr (Mode == KdaRecMode::Direct) {
        seq_id       = 0;
        tok_col      = 0;
        valid_tokens = args.width;
    } else if constexpr (Mode == KdaRecMode::Decode) {
        seq_id       = item_idx;
        tok_col      = seq_id;
        // A live decode row always has one token, including device-masked graph batches.
        if (args.valid_columns && args.valid_columns[seq_id] == 0) {
            if (slane < RowsPerSub) {
                const std::int64_t vo      = (tok_col * args.value_heads + head) * 128;
                out_p[vo + dv_row + slane] = __float2bfloat16(0.0F);
            }
            return;
        }
        valid_tokens = 1;
    } else if constexpr (Mode == KdaRecMode::Batched) {
        seq_id       = item_idx;
        tok_col      = static_cast<std::int64_t>(seq_id) * args.width;
        valid_tokens = args.valid_columns ? args.valid_columns[seq_id] : args.width;
    } else {
        if (ragged_header != nullptr) {
            if (item_idx >= ragged_header->num_short) { return; }
            seq_id = short_segments[item_idx];
        } else {
            seq_id = item_idx;
        }
        tok_col      = cu_seqlens[seq_id];
        valid_tokens = cu_seqlens[seq_id + 1] - static_cast<int>(tok_col);
    }

    const auto zero_tail = [&] {
        if (slane < RowsPerSub) {
            for (int t = valid_tokens; t < args.width; ++t) {
                const std::int64_t vo      = ((tok_col + t) * args.value_heads + head) * 128;
                out_p[vo + dv_row + slane] = __float2bfloat16(0.0F);
            }
        }
    };
    if constexpr (Mode == KdaRecMode::Batched) {
        // Inactive rows have no state binding, even when a destination slot exists.
        if (valid_tokens == 0) {
            zero_tail();
            return;
        }
    }

    const std::int64_t head_elems = static_cast<std::int64_t>(head) * 128 * 128;
    const StateT* src_ptr         = nullptr;
    StateT* dst_ptr               = nullptr;
    bool valid_src                = false;

    if constexpr (Mode == KdaRecMode::Direct) {
        valid_src = (args.state_in != nullptr);
        src_ptr   = valid_src ? (static_cast<const StateT*>(args.state_in) + head_elems) : nullptr;
        dst_ptr   = static_cast<StateT*>(args.state_out) + head_elems;
    } else {
        const std::int64_t soff = args.src_offsets[seq_id];
        const std::int64_t doff = args.dst_offsets[seq_id];
        if constexpr (Mode == KdaRecMode::RaggedShort) {
            if (!is_valid_state_offset(doff)) { return; }
        }
        valid_src = is_valid_state_offset(soff);
        src_ptr = valid_src ? (reinterpret_cast<const StateT*>(
                                   static_cast<const std::byte*>(args.state_in) + soff) +
                               head_elems)
                            : nullptr;
        dst_ptr = reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) +
                  head_elems;
        if constexpr (Mode == KdaRecMode::RaggedShort) {
            // Empty compact segments still publish the unchanged history on CoW.
            if (valid_tokens <= 0) {
                if (valid_src && args.state_in == args.state_out && soff == doff) { return; }
                float st[8]{};
                for (int r = 0; r < RowsPerSub; ++r) {
                    constexpr StateLoadPolicy kLP =
                        Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
                    if (valid_src) { load_state_8_pol<kLP>(st, src_ptr + (dv_row + r) * 128 + col); }
                    store_state_8<Streaming>(dst_ptr + (dv_row + r) * 128 + col, st);
                }
                return;
            }
        }
    }

    float state[RowsPerSub][8];
    if (valid_src) {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            constexpr StateLoadPolicy kLP =
                Streaming ? StateLoadPolicy::L2Retained : StateLoadPolicy::Cached;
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

        const float v_local =
            (slane < RowsPerSub) ? __bfloat162float(v_p[vo + dv_row + slane]) : 0.0F;

        float o_local = 0.0F;
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                state[r][c] *= alpha[c];
                dot = fmaf(state[r][c], kv[c], dot);
            }
            dot               = common::warp_sum<16>(dot);
            const float val   = __shfl_sync(common::kFullWarpMask, v_local, r, 16);
            const float delta = bv * (val - dot);
            float odot        = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                state[r][c] = fmaf(delta, kv[c], state[r][c]);
                odot        = fmaf(state[r][c], qv[c], odot);
            }
            odot = common::warp_sum<16>(odot);
            if (slane == r) { o_local = odot; }
        }
        if (slane < RowsPerSub) {
            out_p[vo + dv_row + slane] = __float2bfloat16_rn(o_local * args.scale);
        }
    }

    if constexpr (Mode == KdaRecMode::Batched) { zero_tail(); }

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

    const std::size_t state_bytes = static_cast<std::size_t>(total_heads) * 128ULL * 128ULL *
                                    dtype_size(args.state_dtype);
    const bool streaming = (state_bytes * 2 >
                            static_cast<std::size_t>(static_cast<double>(policy.hw.l2_bytes) * 0.85));
    // For L2-resident decode use smaller tiles to expose more independent state rows.
    const bool narrow = (Mode == KdaRecMode::Decode && !streaming) || total_heads * 8 < sm * 3;
    const int group      = args.value_heads / args.qk_heads;
    const auto group_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));

    const auto submit = [&]<int RowsPerSub, bool Norm, bool Stream, class StateT>() {
        constexpr int kWarps   = 4;
        constexpr int kBlockDv = kWarps * 2 * RowsPerSub;
        constexpr int kTiles   = 128 / kBlockDv;
        for (int b0 = 0; b0 < max_items; b0 += 65535) {
            const int nb = std::min(65535, max_items - b0);
            constexpr bool kAdjacent = Mode == KdaRecMode::Decode && Stream;
            const dim3 grid(static_cast<unsigned>(args.value_heads) * (kAdjacent ? kTiles : 1),
                            static_cast<unsigned>(nb), kAdjacent ? 1 : kTiles);
            if constexpr (Mode == KdaRecMode::RaggedShort) {
                if (header != nullptr) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid, dim3(kWarps * 32), 0, stream},
                        kda_recurrent_kernel<kWarps, RowsPerSub, Norm, Stream, Mode, StateT>, args,
                        group_div, b0, cu_seqlens, header, short_segments));
                } else {
                    kda_recurrent_kernel<kWarps, RowsPerSub, Norm, Stream, Mode, StateT>
                        <<<grid, kWarps * 32, 0, stream>>>(args, group_div, b0, cu_seqlens, nullptr,
                                                           nullptr);
                    CUDA_CHECK(cudaGetLastError());
                }
            } else {
                kda_recurrent_kernel<kWarps, RowsPerSub, Norm, Stream, Mode, StateT>
                    <<<grid, kWarps * 32, 0, stream>>>(args, group_div, b0, cu_seqlens, header,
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
    if (narrow) d_norm.template operator()<1>();
    else d_norm.template operator()<2>();
}

} // namespace

void launch_kda_recurrent_direct(const KdaKernelArgs& args, const TargetPolicy& policy,
                                 cudaStream_t stream) {
    dispatch_kda_recurrent<KdaRecMode::Direct>(args, 1, nullptr, nullptr, nullptr, policy, stream);
}

void launch_kda_recurrent_batched(const KdaKernelArgs& args, const TargetPolicy& policy,
                                  cudaStream_t stream) {
    if (args.width == 1) {
        dispatch_kda_recurrent<KdaRecMode::Decode>(args, args.batch, nullptr, nullptr, nullptr,
                                                   policy, stream);
    } else {
        dispatch_kda_recurrent<KdaRecMode::Batched>(args, args.batch, nullptr, nullptr, nullptr,
                                                    policy, stream);
    }
}

void launch_kda_recurrent_ragged_short(const KdaKernelArgs& args, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments, std::int32_t max_seqs,
                                       const TargetPolicy& policy, cudaStream_t stream) {
    dispatch_kda_recurrent<KdaRecMode::RaggedShort>(args, max_seqs, cu_seqlens, header,
                                                    short_segments, policy, stream);
}

} // namespace ninfer::ops::sm12x::linear_attn
