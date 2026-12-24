#pragma once

#include "common/target_hardware.h"

#include <array>

namespace ninfer::ops::common::sm12x_detail {

inline constexpr std::array<LinearFormatSupport, 11> kSm12xLinearFormats = {{
    {QType::BF16, QuantLayout::Contiguous},
    {QType::Q4_G64_FP16, QuantLayout::RowSplit},
    {QType::Q5_G64_FP16, QuantLayout::RowSplit},
    {QType::Q6_G64_FP16, QuantLayout::RowSplit},
    {QType::Q8_G32_FP16, QuantLayout::RowSplit},
    {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale},
    {QType::MXFP8, QuantLayout::RowGroupScale},
    {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128},
    {QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128},
    {QType::NVFP4, QuantLayout::BlockScaleK16M128x4},
    {QType::NVFP4_MUL, QuantLayout::BlockScaleK16M128x4},
}};

inline constexpr std::array<LinearFormatSupport, 20> kSm12xMoeFormats = {{
    {QType::BF16, QuantLayout::Contiguous},
    {QType::Q4_G64_FP16, QuantLayout::RowSplit},
    {QType::Q5_G64_FP16, QuantLayout::RowSplit},
    {QType::Q6_G64_FP16, QuantLayout::RowSplit},
    {QType::Q8_G32_FP16, QuantLayout::RowSplit},
    {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale},
    {QType::MXFP8, QuantLayout::RowGroupScale},
    {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128},
    {QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128},
    {QType::FP8_E4M3FN_BLOCK64X64_BF16, QuantLayout::BlockScaleM64K64},
    {QType::NVFP4, QuantLayout::BlockScaleK16M128x4},
    {QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4},
    {QType::NVFP4_MUL, QuantLayout::BatchedBlockScaleK16M128x4},
    {QType::NVFP4_MUL, QuantLayout::Csf32},
    {QType::EXL3_MUL1_B2, QuantLayout::Exl3TileNMajor},
    {QType::EXL3_MUL1_B2, QuantLayout::Exl3TileKMajor},
    {QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor},
    {QType::EXL3_MUL1_B3, QuantLayout::Exl3TileKMajor},
    {QType::EXL3_MUL1_B4, QuantLayout::Exl3TileNMajor},
    {QType::EXL3_MUL1_B4, QuantLayout::Exl3TileKMajor},
}};

inline constexpr std::array<QType, 4> kSm12xEmbeddingQTypes = {{
    QType::BF16,
    QType::Q8_G32_FP16,
    QType::Q6_G64_FP16,
    QType::FP8_E4M3FN_ROW_BF16,
}};

inline constexpr std::array<QType, 3> kSm12xKvMaterializeQTypes = {{
    QType::BF16,
    QType::Q8_G32_FP16,
    QType::FP8_E4M3FN_ROW_BF16,
}};

inline constexpr AttentionKvSupport kSm12xAttentionKvFormats[] = {
    {context::KvQuantFormat::None, context::KvQuantFormat::None},
    {context::KvQuantFormat::Int8Group64F16, context::KvQuantFormat::Int8Group64F16},
    {context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Fp8Group128Ue8m0},
    {context::KvQuantFormat::Nvfp4Group16Ue4m3, context::KvQuantFormat::Nvfp4Group16Ue4m3},
    {context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Nvfp4Group16Ue4m3},
};

inline constexpr TargetCapabilities kSm12xCapabilities{
    .linear_formats        = kSm12xLinearFormats,
    .moe_formats           = kSm12xMoeFormats,
    .embedding_qtypes      = kSm12xEmbeddingQTypes,
    .kv_materialize_qtypes = kSm12xKvMaterializeQTypes,
    .attention_kv_formats  = kSm12xAttentionKvFormats,
    .has_fused_bf16_swiglu = true,
    .has_sparse_attention  = true,
    .has_qsa_attention     = true,
    .has_hc_ple            = true,
};

} // namespace ninfer::ops::common::sm12x_detail
