#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "common/testing/linear/reference.h"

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

// Pure FP64 reference for route_tokens (TopKSoftmax / TopKSigmoid / GroupLimitedTopK / TopKSqrtSoftplus).
void reference_route_tokens_f64(const std::uint16_t* x_bf16, std::int32_t tokens,
                                const MoeRoutingSpec& spec, const std::uint16_t* control_bf16,
                                const float* correction_bias, const std::int32_t* valid_columns,
                                std::int32_t tokens_per_row, std::uint32_t active_tokens,
                                std::vector<std::int32_t>& out_ids,
                                std::vector<float>& out_weights,
                                std::vector<float>* out_shared_gate      = nullptr,
                                const float* correction_bias_vl          = nullptr,
                                const std::uint8_t* image_token_mask     = nullptr);

// Pure CPU EXL3 mul1 codebook & 16x16 trellis tile reference (bit-exact to ExLlamaV3 codebook.cuh / exl3_dq.cuh).
[[nodiscard]] float decode_exl3_mul1_code_f32(std::uint16_t code) noexcept;

// Unpacks one 16x16 EXL3 mul1 tile (16*bits uint16 words) into row-major [16 (K), 16 (N)] FP64.
void decode_exl3_mul1_tile_f64(const std::uint16_t* tile_words, int bits, double* out_16x16);

// In-place normalized 128-point Walsh-Hadamard transform (H_128 / sqrt(128)) on each 128-element block.
void fwht_128_blocks_f64(std::span<double> values);

// Full EXL3 matrix reconstruction W[K, N] = diag(suh) * H_128(K) * Q * H_128(N) * diag(svh).
// Supports both Exl3TileKMajor ([K/16, N/16, 16*bits]) and Exl3TileNMajor ([N/16, K/16, 16*bits]).
void decode_exl3_matrix_f64(const std::uint16_t* trellis, const std::uint16_t* suh_fp16,
                            const std::uint16_t* svh_fp16, std::int32_t k_dim, std::int32_t n_dim,
                            int bits, QuantLayout layout, std::vector<double>& out_kn_f64);

// Pure FP64 reference for routed_moe (supports All/None/MaskOnes/MaskZeros/ReplicaGated,
// active_tokens, global_token_offset, expert_indices, Indexed offsets, Csf32, optional shared,
// optional residual, and logical hit counter).
struct HostMoeBankRef {
    const WeightParent* gate_up_parent       = nullptr;
    const WeightParent* down_parent          = nullptr;
    const std::uint32_t* expert_indices      = nullptr; // Optional [E] logical -> physical
    std::uint32_t experts                    = 0;
    const WeightParent* up_parent            = nullptr; // Optional separate w3 [E, I, H] (e.g. EXL3 dual suh)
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
                              std::vector<std::uint32_t>* out_hits = nullptr,
                              std::uint32_t global_active_tokens = 0);

} // namespace ninfer::ops::common
