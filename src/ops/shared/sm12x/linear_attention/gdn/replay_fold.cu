#include "ops/shared/sm12x/linear_attention/gdn/launch.h"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/sm12x/linear_attention/core/linear_fold.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

template <class StateT, class Rows>
void launch_gdn_fold_typed(const LinearReplayRecordView& records,
                           const LinearStateAllLayersView& states, const Rows& rows, int batch,
                           int batch_begin, const common::ValidatedReplayFold& v,
                           cudaStream_t stream) {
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
    constexpr int kWarps = 8;
    for (int l0 = 0; l0 < v.layers; l0 += 65535) {
        a.layer_begin   = l0;
        const int nl    = std::min(65535, v.layers - l0);
        const dim3 grid(static_cast<unsigned>(v.geometry.value_heads), static_cast<unsigned>(nl),
                        static_cast<unsigned>(batch));
        if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
            // BF16: 16 subgroups/CTA x 2 rows/pass = 32 rows/pass (4 passes over 128)
            linear_replay_fold_kernel<false, kWarps, 2, __nv_bfloat16, Rows>
                <<<grid, kWarps * 32, 0, stream>>>(a, rows);
        } else {
            // FP32: 8 warps/CTA x 4 rows/pass = 32 rows/pass (4 passes over 128)
            linear_replay_fold_kernel<false, kWarps, 4, float, Rows>
                <<<grid, kWarps * 32, 0, stream>>>(a, rows);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void launch_gdn_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v,
                                   const TargetPolicy& /*policy*/, cudaStream_t stream) {
    const auto* src_off = static_cast<const std::int64_t*>(states.state.src_offsets.data);
    const auto* dst_off = static_cast<const std::int64_t*>(states.state.dst_offsets.data);
    for (int b0 = 0; b0 < v.active_rows; b0 += 65535) {
        const int nb = std::min(65535, v.active_rows - b0);
        const DeviceFoldRows dr{src_off + b0, dst_off + b0, commit_columns + b0};
        if (v.state_dtype == DType::BF16)
            launch_gdn_fold_typed<__nv_bfloat16>(records, states, dr, nb, b0, v, stream);
        else
            launch_gdn_fold_typed<float>(records, states, dr, nb, b0, v, stream);
    }
}

void launch_gdn_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v,
                                 const TargetPolicy& /*policy*/, cudaStream_t stream) {
    for (int b0 = 0; b0 < v.active_rows; b0 += kMaxHostFoldRows) {
        const int nb = std::min(kMaxHostFoldRows, v.active_rows - b0);
        HostFoldRows hr{};
        for (int i = 0; i < nb; ++i) { hr.rows[i] = rows[static_cast<std::size_t>(b0 + i)]; }
        if (v.state_dtype == DType::BF16)
            launch_gdn_fold_typed<__nv_bfloat16>(records, states, hr, nb, b0, v, stream);
        else
            launch_gdn_fold_typed<float>(records, states, hr, nb, b0, v, stream);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
