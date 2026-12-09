#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "ops/common/testing/linear/reference.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

// Pure FP64 activation evaluation for all MoeActivationKind variants.
[[nodiscard]] double eval_moe_activation_f64(const MoeActivationSpec& spec,
                                             double gate, double up) noexcept;

// Pure FP64 weight row decoder supporting every MoE QType & QuantLayout including
// BlockScaleM64K64 and Csf32.
void decode_moe_matrix_row_f64(const WeightParent& parent, std::uint64_t matrix_idx,
                               std::int32_t row, double* dst);

// Pure FP64 reference for route_tokens (TopKSoftmax / TopKSigmoid / GroupLimitedTopK).
void reference_route_tokens_f64(const std::uint16_t* x_bf16, std::int32_t tokens,
                                const MoeRoutingSpec& spec, const std::uint16_t* control_bf16,
                                const float* correction_bias, const std::int32_t* valid_columns,
                                std::int32_t tokens_per_row, std::uint32_t active_tokens,
                                std::vector<std::int32_t>& out_ids,
                                std::vector<float>& out_weights,
                                std::vector<float>* out_shared_gate = nullptr);

// Pure FP64 reference for routed_moe (supports All/None/MaskOnes/MaskZeros/BucketMask32,
// active_tokens, global_token_offset, expert_indices, Indexed offsets, Csf32, optional shared,
// optional residual, and logical hit counter).
struct HostMoeBankRef {
    const WeightParent* gate_up_parent       = nullptr;
    const WeightParent* down_parent          = nullptr;
    const std::uint32_t* expert_indices      = nullptr; // Optional [E] logical -> physical
    std::uint32_t experts                    = 0;
};

struct HostSharedExpertRef {
    SharedExpertKind kind             = SharedExpertKind::None;
    const WeightParent* gate_up       = nullptr;
    const WeightParent* down          = nullptr;
    const float* coefficients         = nullptr; // [T] when Scaled
    MoeActivationSpec activation{};
};

void reference_routed_moe_f64(const std::uint16_t* x_bf16, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const HostMoeBankRef& experts,
                              const std::int32_t* route_ids, const float* route_weights,
                              ExpertSubsetKind subset_kind, const std::uint32_t* subset_mask,
                              const HostSharedExpertRef& shared, MoeEpilogue epilogue,
                              const double* residual_f64, const std::int32_t* valid_columns,
                              std::int32_t tokens_per_row, std::uint32_t active_tokens,
                              std::uint32_t global_token_offset, std::vector<double>& out_f64,
                              std::vector<std::uint32_t>* out_hits = nullptr);

} // namespace ninfer::ops::common
