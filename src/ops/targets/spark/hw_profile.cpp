#include "hw_profile.h"

#include <array>

namespace ninfer::ops::common {
namespace {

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

inline constexpr TargetCapabilities kSm12xCapabilities{
    .linear_formats        = kSm12xLinearFormats,
    .embedding_qtypes      = kSm12xEmbeddingQTypes,
    .kv_materialize_qtypes = kSm12xKvMaterializeQTypes,
    .has_fused_bf16_swiglu = true,
};

} // namespace

const ChipHardwareProfile& target_chip_profile(int /*device_id*/) noexcept {
    return target_hw::kChipProfile;
}

const TargetCapabilities& target_capabilities() noexcept {
    return kSm12xCapabilities;
}

} // namespace ninfer::ops::common
