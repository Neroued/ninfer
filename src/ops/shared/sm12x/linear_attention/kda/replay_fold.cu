#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/kda/launch.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear_attention/core/linear_fold.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

// A cached BF16 stripe requests half as many state bytes as FP32.
// Give it another resident CTA to keep the memory pipeline occupied.
template <int Warps, StateLoadPolicy Load, class StateT>
inline constexpr int kFoldMinBlocks =
    Warps == 8 && Load == StateLoadPolicy::Cached && sizeof(StateT) == 2 ? 3 : 2;

// A CTA owns a stripe of the state. Keep it in FP32 registers through the
// entire commit, including commits spanning multiple record windows.
template <int Warps, StateLoadPolicy Load, bool NormalizeQK, class StateT, class Rows>
__global__
__launch_bounds__(Warps * 32, (kFoldMinBlocks<Warps, Load, StateT>)) void kda_fold_stripe_kernel(
    const __grid_constant__ LinearFoldArgs<StateT> a, const __grid_constant__ Rows rows,
    std::byte* recurrent) {
    constexpr int tile_rows = 4 * Warps;
    constexpr int tiles     = 128 / tile_rows;
    // Each per-token log decay is in [-5, 0]. A 16-column suffix
    // stays normal in FP32 even at exp(-80), without dividing by alpha.
    constexpr int window = kFoldTileWidth;
    static_assert(window == 16 && window % Warps == 0);
    const int lane          = threadIdx.x % 32;
    const int warp          = threadIdx.x / 32;
    const int head          = blockIdx.x / tiles;
    const int tile          = blockIdx.x % tiles;
    const int layer         = a.layer_begin + blockIdx.y;
    const int batch         = blockIdx.z;
    const auto row          = load_fold_row(rows, batch);
    const int count         = row.commit_columns;
    if (count == 0) { return; }

    const int qhead = a.group_div.divide(head);
    const int col   = lane * 4;
    const int dv    = tile * tile_rows + warp * 4;
    const auto first =
        (std::int64_t(layer) * a.record_capacity + a.record_row_begin + a.batch_begin + batch) *
        a.width;
    auto* base     = recurrent + layer * a.recurrent_layer_stride;
    const auto off = std::int64_t(head) * 128 * 128;
    auto* dst      = reinterpret_cast<StateT*>(base + row.destination_offset) + off;
    float4 state[4];
    // Issue the state loads inside each path. The one-column path can overlap
    // its key, decay and delta reads without keeping state live across the branch.
    auto load_state = [&] {
        if (is_valid_state_offset(row.source_offset)) {
            const auto* src = reinterpret_cast<const StateT*>(base + row.source_offset) + off;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float values[4];
                load_state_4<Load>(values, src + (dv + r) * 128 + col);
                state[r] = make_float4(values[0], values[1], values[2], values[3]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) { state[r] = {}; }
        }
    };

    auto load_key = [&](std::int64_t t) {
        float k[4];
        common::load_bf16x4(k, a.key_record + (t * a.qk_heads + qhead) * 128 + col);
        auto key = make_float4(k[0], k[1], k[2], k[3]);
        if constexpr (NormalizeQK) {
            const float sq = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
            key = scale_f4_scalar(key, rsqrtf(common::warp_sum(sq) + common::kLinearQkL2NormEps));
        }
        return key;
    };
    if (count == 1) {
        load_state();
        const auto vo = (first * a.value_heads + head) * 128;
        const auto decay = common::load_vec<float4>(a.alpha_record + vo + col);
        const float d    = lane < 4 ? a.delta_record[vo + dv + lane] : 0.0F;
        const auto key   = load_key(first);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float delta = __shfl_sync(common::kFullWarpMask, d, r);
            store_fold_row4<true>(dst, dv + r, col,
                                  fma_outer(scale_f4(state[r], decay), delta, key));
        }
    } else {
        load_state();
        __shared__ __align__(16) float keys[window][128];
        __shared__ __align__(16) float decay[128];
        __shared__ float4 deltas[window][Warps];
        auto add_column = [&](int j) {
            const auto k = common::load_vec<float4>(keys[j] + col);
            const auto d = deltas[j][warp];
            state[0]     = fma_outer(state[0], d.x, k);
            state[1]     = fma_outer(state[1], d.y, k);
            state[2]     = fma_outer(state[2], d.z, k);
            state[3]     = fma_outer(state[3], d.w, k);
        };
        auto apply_decay = [&]() {
            const auto scale = common::load_vec<float4>(decay + col);
#pragma unroll
            for (int r = 0; r < 4; ++r) { state[r] = scale_f4(state[r], scale); }
        };
        if (count <= 4) {
            // For a short commit each producer warp can compute the decay
            // suffix directly. Share it across the rows in the stripe and
            // rendezvous only once before the rank-one updates.
            if (warp < count) {
                const auto tc = first + warp;
                const auto vo = (tc * a.value_heads + head) * 128;
                if (lane < Warps) {
                    common::cp_async<16, Cache::cg>(&deltas[warp][lane],
                                                    a.delta_record + vo + tile * tile_rows + col);
                }
                common::cp_commit();
                const auto key = load_key(tc);
                float4 suffix  = make_float4(1.F, 1.F, 1.F, 1.F);
#pragma unroll
                for (int j = 3; j >= 1; --j) {
                    if (j < count && j > warp) {
                        const auto off_j = ((first + j) * a.value_heads + head) * 128;
                        suffix           = scale_f4(suffix,
                                                    common::load_vec<float4>(a.alpha_record + off_j + col));
                    }
                }
                common::store_vec(keys[warp] + col, scale_f4(key, suffix));
                if (warp == 0) {
                    common::store_vec(
                        decay + col,
                        scale_f4(suffix, common::load_vec<float4>(a.alpha_record + vo + col)));
                }
                common::cp_wait<0>();
            }
            __syncthreads();
            apply_decay();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < count) { add_column(j); }
            }
        } else {
            for (int t = 0; t < count; t += window) {
                const int n = min(window, count - t);
                // Stage alpha in the scaled-key buffer. Normalize the keys
                // in registers while the two record planes are in flight.
                float4 key[window / Warps];
#pragma unroll
                for (int i = 0; i < window / Warps; ++i) {
                    const int j = warp + i * Warps;
                    if (j < n) {
                        const auto vo = ((first + t + j) * a.value_heads + head) * 128;
                        common::cp_async<16, Cache::cg>(keys[j] + col, a.alpha_record + vo + col);
                        if (lane < Warps) {
                            common::cp_async<16, Cache::cg>(
                                &deltas[j][lane], a.delta_record + vo + tile * tile_rows + col);
                        }
                    }
                }
                common::cp_commit();
#pragma unroll
                for (int i = 0; i < window / Warps; ++i) {
                    const int j = warp + i * Warps;
                    if (j < n) { key[i] = load_key(first + t + j); }
                }
                common::cp_wait<0>();
                __syncthreads();

                // Exclusive suffix for each rank-one update. Only the
                // initial state is multiplied by the full window decay.
                const int channel = threadIdx.x;
                if (channel < 128) {
                    float suffix = 1.0F;
                    // The 512-thread variant has a tighter register budget.
#pragma unroll(Warps == 16 ? 1 : 4)
                    for (int j = n - 1; j >= 0; --j) {
                        const float alpha = keys[j][channel];
                        keys[j][channel]  = suffix;
                        suffix *= alpha;
                    }
                    decay[channel] = suffix;
                }
                __syncthreads();
#pragma unroll
                for (int i = 0; i < window / Warps; ++i) {
                    const int j = warp + i * Warps;
                    if (j < n) {
                        const auto suffix = common::load_vec<float4>(keys[j] + col);
                        common::store_vec(keys[j] + col, scale_f4(key[i], suffix));
                    }
                }
                __syncthreads();
                apply_decay();
#pragma unroll(Warps == 16 ? 1 : 4)
                for (int j = 0; j < n; ++j) { add_column(j); }
                if (t + window < count) { __syncthreads(); }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) { store_fold_row4<true>(dst, dv + r, col, state[r]); }
    }
    if (warp == 0) {
        const int stripe  = tile * a.value_heads + head;
        const int stripes = tiles * a.value_heads;
        if ((a.conv_channels & 7) == 0) {
            publish_conv_tail3<true>(a, row, first, layer, stripe, stripes, lane);
        } else {
            publish_conv_tail3<false>(a, row, first, layer, stripe, stripes, lane);
        }
    }
}

template <class StateT, class Rows>
void launch_kda_fold_typed(const LinearReplayRecordView& records,
                           const LinearStateAllLayersView& states, const Rows& rows, int batch,
                           int batch_begin, const common::ValidatedReplayFold& v,
                           const TargetPolicy& policy, cudaStream_t stream) {
    const auto planes = common::LinearReplayRecordAccess::planes(records);
    LinearFoldArgs<StateT> a{
        static_cast<const __nv_bfloat16*>(planes.key.data),
        static_cast<const float*>(planes.delta.data),
        static_cast<const float*>(planes.alpha.data),
        v.conv_channels > 0 ? static_cast<const __nv_bfloat16*>(records.conv.data) : nullptr,
        states.state.arena_base.data,
        v.recurrent_offset_bytes,
        v.recurrent_layer_stride,
        v.conv_offset_bytes,
        v.conv_layer_stride,
        v.layers,
        v.geometry.qk_heads,
        v.geometry.value_heads,
        common::FastDivisorU31::make(static_cast<std::uint32_t>(v.geometry.group_size())),
        v.conv_channels,
        v.width,
        v.record_capacity,
        v.record_row_begin,
        0,
        batch_begin,
        v.normalize_qk,
    };
    if (policy.fold_use_subgroup) {
        auto submit = [&]<int Warps, StateLoadPolicy Load>() {
            constexpr int tiles = 128 / (Warps * 4);
            auto* recurrent     = a.arena_base + a.recurrent_offset_bytes;
            for (int l0 = 0; l0 < v.layers; l0 += 65535) {
                a.layer_begin = l0;
                const dim3 grid(v.geometry.value_heads * tiles, std::min(65535, v.layers - l0),
                                batch);
                if (v.normalize_qk) {
                    kda_fold_stripe_kernel<Warps, Load, true>
                        <<<grid, Warps * 32, 0, stream>>>(a, rows, recurrent);
                } else {
                    kda_fold_stripe_kernel<Warps, Load, false>
                        <<<grid, Warps * 32, 0, stream>>>(a, rows, recurrent);
                }
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const auto groups = std::int64_t(v.layers) * batch * v.geometry.value_heads;
        if (v.geometry.value_heads < 32) {
            submit.template operator()<4, StateLoadPolicy::Cached>();
        } else if (v.layers == 1) {
            submit.template operator()<16, StateLoadPolicy::L2Retained>();
        } else if (groups <= 48 * policy.hw.sm_count) {
            // For short grids avoid allocating the one-use state lines in L1.
            // Cached loads give higher sustained throughput on larger grids.
            submit.template operator()<8, StateLoadPolicy::NoAllocL1>();
        } else {
            submit.template operator()<8, StateLoadPolicy::Cached>();
        }
        return;
    }
    constexpr int kWarps   = 8;
    const bool conv_vec8   = (v.conv_channels <= 0 || ((v.conv_channels & 7) == 0));
    const bool multi_tile  = (v.width > kFoldTileWidth);
    auto run_kda = [&]<bool MultiTile, bool ConvVec8, bool Norm>() {
        for (int l0 = 0; l0 < v.layers; l0 += 65535) {
            a.layer_begin = l0;
            const int nl  = std::min(65535, v.layers - l0);
            const dim3 grid(static_cast<unsigned>(v.geometry.value_heads), static_cast<unsigned>(nl),
                            static_cast<unsigned>(batch));
            linear_replay_fold_kernel<true, kWarps, 4, MultiTile, ConvVec8, Norm, true, StateT,
                                      Rows><<<grid, kWarps * 32, 0, stream>>>(a, rows);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    auto d_norm = [&]<bool MT, bool CV>() {
        if (v.normalize_qk) run_kda.template operator()<MT, CV, true>();
        else run_kda.template operator()<MT, CV, false>();
    };
    auto d_vec = [&]<bool MT>() {
        if (conv_vec8) d_norm.template operator()<MT, true>();
        else d_norm.template operator()<MT, false>();
    };
    if (multi_tile) d_vec.template operator()<true>();
    else d_vec.template operator()<false>();
}

} // namespace

void launch_kda_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v, const TargetPolicy& policy,
                                   cudaStream_t stream) {
    const auto* src_off = static_cast<const std::int64_t*>(states.state.src_offsets.data);
    const auto* dst_off = static_cast<const std::int64_t*>(states.state.dst_offsets.data);
    for (int b0 = 0; b0 < v.active_rows; b0 += 65535) {
        const int nb = std::min(65535, v.active_rows - b0);
        const DeviceFoldRows dr{src_off + b0, dst_off + b0, commit_columns + b0};
        if (v.state_dtype == DType::BF16)
            launch_kda_fold_typed<__nv_bfloat16>(records, states, dr, nb, b0, v, policy, stream);
        else
            launch_kda_fold_typed<float>(records, states, dr, nb, b0, v, policy, stream);
    }
}

void launch_kda_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v, const TargetPolicy& policy,
                                 cudaStream_t stream) {
    for (int b0 = 0; b0 < v.active_rows; b0 += kMaxHostFoldRows) {
        const int nb = std::min(kMaxHostFoldRows, v.active_rows - b0);
        HostFoldRows hr{};
        for (int i = 0; i < nb; ++i) { hr.rows[i] = rows[static_cast<std::size_t>(b0 + i)]; }
        if (v.state_dtype == DType::BF16)
            launch_kda_fold_typed<__nv_bfloat16>(records, states, hr, nb, b0, v, policy, stream);
        else
            launch_kda_fold_typed<float>(records, states, hr, nb, b0, v, policy, stream);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
