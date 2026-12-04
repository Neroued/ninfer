#include "ops/linear_attention/gated_delta_net/input_conv/fp8/rtx5090/n12288_k2048.h"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
namespace {

using ConvGeometry = GdnConvGeometry<kValueRows>;

using WindowSchedule4 =
    Fp8A16SimtSchedule<8, 2, 16, 4, 1, Fp8SimtActivationAccess::SharedPhase, Fp8CodeCache::Default,
                       1, Fp8SimtBlockOrder::RowsContiguous, 1>;

template <int Tokens>
using WindowSchedulePacked =
    Fp8A16SimtSchedule<4, 4, 16, Tokens, 2, Fp8SimtActivationAccess::TokenPacked,
                       Fp8CodeCache::Default, 2, Fp8SimtBlockOrder::RowsContiguous, 3>;

template <int Tokens, class Publish>
void launch_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                  const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                  Tensor& query, Tensor& key, Tensor& value, Tensor& z, Publish publish,
                  cudaStream_t stream) {
    const auto operands = fp8_a16_operands(x, weight);
    const auto output   = make_gdn_conv_output<ConvGeometry, Tokens>(
        conv_weight, conv_states, valid_columns, query, key, value, z, publish);
    if constexpr (Tokens == 1) {
        using Schedule = Fp8A16GemvSchedule<8, 2, 16, 4, Fp8CodeCache::Default, 2, 3>;
        launch_fp8_a16_gemv<Fp8ScheduleInstance<Schedule, kInputRows>>(
            operands, output, GdnConvRowEpilogue<Tokens>{}, stream);
    } else {
        using Window =
            std::conditional_t<Tokens == 4, WindowSchedule4, WindowSchedulePacked<Tokens>>;
        using Schedule = Fp8ScheduleInstance<Window, kInputRows, Tokens, true>;
        launch_fp8_a16_simt<Schedule>(operands, output, GdnConvRowEpilogue<Tokens>{}, stream);
    }
}

template <class Launch>
void launch_window(int columns, Launch launch) {
    static_assert(kLastFusedTokens == 4);
    switch (columns) {
    case 2:
        return launch.template operator()<2>();
    case 3:
        return launch.template operator()<3>();
    case 4:
        return launch.template operator()<4>();
    default:
        throw std::logic_error("GDN FP8 fused window received an unplanned width");
    }
}

} // namespace

void launch_snapshot(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                     const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                     const gdn_input::HistoryDestination& destination, Tensor& query, Tensor& key,
                     Tensor& value, Tensor& z, cudaStream_t stream) {
    const auto publish = make_snapshot_history_publish(destination, ConvGeometry::channels);
    const auto launch  = [&]<int Tokens>() {
        launch_fused<Tokens>(x, weight, conv_weight, conv_states, valid_columns, query, key, value,
                              z, publish, stream);
    };
    if (x.ne[1] == 1) return launch.template operator()<1>();
    launch_window(x.ne[1], launch);
}

void launch_record(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                   const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                   Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                   cudaStream_t stream) {
    launch_window(x.ne[1], [&]<int Tokens>() {
        launch_fused<Tokens>(x, weight, conv_weight, conv_states, valid_columns, query, key, value,
                             z,
                             RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data),
                                                 ConvGeometry::channels, Tokens},
                             stream);
    });
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
