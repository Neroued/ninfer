#pragma once

#include "ninfer/ops/residual/engram.h"

#include <cstdint>

namespace ninfer::ops::common {

struct ValidatedEngramDequant {
    std::int32_t num_hash_cols = 0;
    std::int32_t row_dim       = 0;
    std::int32_t row_bytes     = 0;
    std::int32_t tokens        = 0;
};

struct ValidatedEngramGatedResidual {
    std::int32_t hidden     = 0;
    std::int32_t streams    = 0;
    std::int32_t tokens     = 0;
    DType qk_weight_dtype   = DType::FP32;
    DType active_mask_dtype = DType::U8;
    bool has_active_mask    = false;
    bool in_place           = false;
};

[[nodiscard]] ValidatedEngramDequant validate_engram_mxfp8_dequant(
    const Tensor& packed_rows, std::int32_t num_hash_cols, std::int32_t row_dim,
    const Tensor& out_bf16, std::int32_t exec_device);

[[nodiscard]] ValidatedEngramGatedResidual validate_engram_gated_residual(
    const Tensor& key, const Tensor& value, const Tensor& qk_weight, const Tensor& residual,
    const Tensor& active_mask, EngramGateParams params, const Tensor& out,
    std::int32_t exec_device);

} // namespace ninfer::ops::common
