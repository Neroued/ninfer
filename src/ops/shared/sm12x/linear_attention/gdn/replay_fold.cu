#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/gdn/launch.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear_attention/core/linear_fold.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

template <class StateT, class Rows>
void launch_gdn_fold_typed(const LinearReplayRecordView& records,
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
    const bool conv_vec8  = (v.conv_channels <= 0 || ((v.conv_channels & 7) == 0));
    const bool multi_tile = (v.width > kFoldTileWidth);

    if (policy.fold_use_subgroup) {
        auto run_sub = [&]<int Tiles, bool MultiTile, bool ConvVec8, bool Norm>() {
            constexpr int kThreads = (128 / Tiles) * 8;
            for (int l0 = 0; l0 < v.layers; l0 += 65535) {
                a.layer_begin = l0;
                const int nl  = std::min(65535, v.layers - l0);
                const dim3 grid(static_cast<unsigned>(v.geometry.value_heads * Tiles),
                                static_cast<unsigned>(batch), static_cast<unsigned>(nl));
                gdn_subgroup_fold_kernel<Tiles, MultiTile, ConvVec8, Norm, StateT, Rows>
                    <<<grid, kThreads, 0, stream>>>(a, rows);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        auto d_norm = [&]<int Tiles, bool MultiTile, bool ConvVec8>() {
            if (v.normalize_qk) run_sub.template operator()<Tiles, MultiTile, ConvVec8, true>();
            else run_sub.template operator()<Tiles, MultiTile, ConvVec8, false>();
        };
        auto d_vec = [&]<int Tiles, bool MultiTile>() {
            if (conv_vec8) d_norm.template operator()<Tiles, MultiTile, true>();
            else d_norm.template operator()<Tiles, MultiTile, false>();
        };
        auto d_mt = [&]<int Tiles>() {
            if (multi_tile) d_vec.template operator()<Tiles, true>();
            else d_vec.template operator()<Tiles, false>();
        };
        if (std::is_same_v<StateT, __nv_bfloat16> && v.geometry.value_heads == 32) {
            d_mt.template operator()<2>();
        } else {
            d_mt.template operator()<4>();
        }
        return;
    }

    // High-BW GDDR7 (RTX 5090): 32-lane streaming fold (L2-retained read + streaming store)
    // for BOTH FP32 and BF16 -> zero local spills, full 4 CTAs/SM occupancy.
    constexpr int kWarps = 8;
    auto run_stream = [&]<int RowsPerPass, bool MultiTile, bool ConvVec8, bool Norm>() {
        for (int l0 = 0; l0 < v.layers; l0 += 65535) {
            a.layer_begin = l0;
            const int nl  = std::min(65535, v.layers - l0);
            const dim3 grid(static_cast<unsigned>(v.geometry.value_heads),
                            static_cast<unsigned>(nl), static_cast<unsigned>(batch));
            linear_replay_fold_kernel<false, kWarps, RowsPerPass, MultiTile, ConvVec8, Norm, true,
                                      StateT, Rows><<<grid, kWarps * 32, 0, stream>>>(a, rows);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    auto d_n = [&]<int R, bool MT, bool ConvVec8>() {
        if (v.normalize_qk) run_stream.template operator()<R, MT, ConvVec8, true>();
        else run_stream.template operator()<R, MT, ConvVec8, false>();
    };
    auto d_v = [&]<int R, bool MT>() {
        if (conv_vec8) d_n.template operator()<R, MT, true>();
        else d_n.template operator()<R, MT, false>();
    };
    auto d_mt = [&]<int R>() {
        if (multi_tile) d_v.template operator()<R, true>();
        else d_v.template operator()<R, false>();
    };
    if (v.geometry.value_heads <= 24) d_mt.template operator()<2>();
    else d_mt.template operator()<4>();
}

} // namespace

void launch_gdn_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v,
                                   const TargetPolicy& policy, cudaStream_t stream) {
    const auto* src_off = static_cast<const std::int64_t*>(states.state.src_offsets.data);
    const auto* dst_off = static_cast<const std::int64_t*>(states.state.dst_offsets.data);
    for (int b0 = 0; b0 < v.active_rows; b0 += 65535) {
        const int nb = std::min(65535, v.active_rows - b0);
        const DeviceFoldRows dr{src_off + b0, dst_off + b0, commit_columns + b0};
        if (v.state_dtype == DType::BF16)
            launch_gdn_fold_typed<__nv_bfloat16>(records, states, dr, nb, b0, v, policy, stream);
        else
            launch_gdn_fold_typed<float>(records, states, dr, nb, b0, v, policy, stream);
    }
}

void launch_gdn_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v,
                                 const TargetPolicy& policy, cudaStream_t stream) {
    for (int b0 = 0; b0 < v.active_rows; b0 += kMaxHostFoldRows) {
        const int nb = std::min(kMaxHostFoldRows, v.active_rows - b0);
        HostFoldRows hr{};
        for (int i = 0; i < nb; ++i) { hr.rows[i] = rows[static_cast<std::size_t>(b0 + i)]; }
        if (v.state_dtype == DType::BF16)
            launch_gdn_fold_typed<__nv_bfloat16>(records, states, hr, nb, b0, v, policy, stream);
        else
            launch_gdn_fold_typed<float>(records, states, hr, nb, b0, v, policy, stream);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
