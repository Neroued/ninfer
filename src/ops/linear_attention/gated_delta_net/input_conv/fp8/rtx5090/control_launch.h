#pragma once

#include "ninfer/ops/gdn_input_conv.h"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
void launch_control(const Tensor& x, const Weight& weights, const Tensor& conv,
                    ConstStateFieldView source, GdnConvDestination destination, const Tensor& valid,
                    GdnConvOutputs out, const Weight& ctrl_weights, GdnConvControl ctrl,
                    cudaStream_t stream);

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
