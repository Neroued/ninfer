#pragma once

#include "core/platform.h"
#include "ops/linear_attention/gated_delta_net/input_conv/fp8/launch.h"
#include "ops/linear_attention/gated_delta_net/input_conv/plan.h"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {

inline constexpr int kInputRows       = 2048;
inline constexpr int kProjectedRows   = 12288;
inline constexpr int kValueRows       = 4096;
inline constexpr int kChannels        = kProjectedRows - kValueRows;
inline constexpr int kLastFusedTokens = NINFER_TARGET_SPARK ? 8 : 6;

gdn_input::ConvPlan select_conv_plan(LinearPolicy policy, gdn_input::Batch batch);
int early_a8_upper_bound();

void launch_matrix(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                   cudaStream_t stream);
void launch_a8(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
               Fp8A8Workspace workspace, cudaStream_t stream);
void launch_snapshot(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                     const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                     const gdn_input::HistoryDestination& destination, Tensor& query, Tensor& key,
                     Tensor& value, Tensor& z, cudaStream_t stream);
void launch_record(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                   const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                   Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                   cudaStream_t stream);

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
