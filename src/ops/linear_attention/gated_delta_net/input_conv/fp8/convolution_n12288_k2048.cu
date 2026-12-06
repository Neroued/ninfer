#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include "ops/linear_attention/gated_delta_net/input_conv/fp8/control_launch.h"
#include "ops/linear_attention/gated_delta_net/input_conv/fp8/conv_window.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
namespace {

using ConvGeometry = GdnConvGeometry<kValueRows>;

template <int Tokens, class Publish>
void launch_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                  const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                  Tensor& query, Tensor& key, Tensor& value, Tensor& z, Publish publish,
                  cudaStream_t stream, Control control = {}) {
    const auto operands = fp8_a16_operands(x, weight);
    const auto output   = make_gdn_conv_output<ConvGeometry, Tokens>(
        conv_weight, conv_states, valid_columns, query, key, value, z, publish);
    if constexpr (Tokens <= 4) {
        if (control.weights) {
            conv_control_kernel<Tokens>
                <<<kProjectedRows / 16, 256, 0, stream>>>(operands, control, output);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    window::window_kernel<Tokens>
        <<<kProjectedRows / 16, window::kWarps * 32, 0, stream>>>(operands, control, output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Launch>
void launch_window(int columns, Launch launch) {
    switch (columns) {
    case 1:
        return launch.template operator()<1>();
    case 2:
        return launch.template operator()<2>();
    case 3:
        return launch.template operator()<3>();
    case 4:
        return launch.template operator()<4>();
    case 5:
        return launch.template operator()<5>();
    case 6:
        return launch.template operator()<6>();
#if NINFER_TARGET_SPARK
    case 7:
        return launch.template operator()<7>();
    case 8:
        return launch.template operator()<8>();
#endif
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

void launch_control(const Tensor& x, const Weight& weights, const Tensor& conv,
                    ConstStateFieldView source, GdnConvDestination destination, const Tensor& valid,
                    GdnConvOutputs out, const Weight& ctrl_weights, GdnConvControl ctrl,
                    cudaStream_t stream) {
    const Control c{static_cast<const __nv_bfloat16*>(ctrl_weights.qdata),
                    static_cast<const float*>(ctrl.a_log.data),
                    static_cast<const float*>(ctrl.dt_bias.data),
                    static_cast<float*>(ctrl.out.g.data), static_cast<float*>(ctrl.out.beta.data)};
    const auto run = [&]<int T>(auto publish) {
        launch_fused<T>(x, weights, conv, source, valid, out.query, out.key, out.value, out.z,
                        publish, stream, c);
    };
    if (auto* state = std::get_if<StateFieldView>(&destination)) {
        const gdn_input::HistoryDestination dst{
            state->records.storage.data,
            static_cast<const std::int64_t*>(state->records.byte_offsets.data), nullptr,
            state->field.tensor.region.offset, 0};
        return run.template operator()<1>(make_snapshot_history_publish(dst, kChannels));
    }
    const RecordColumnPublish publish{
        static_cast<__nv_bfloat16*>(std::get<Tensor>(destination).data), kChannels, x.ne[1]};
    launch_window(x.ne[1], [&]<int T>() { run.template operator()<T>(publish); });
}
} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
