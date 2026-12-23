#include "hw_profile.h"

#include <array>
#include <cuda_runtime_api.h>
#include <vector>
#include <exception>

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

} // namespace

const ChipHardwareProfile& target_chip_profile(int device_id) noexcept {
    static const auto profiles = [] {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) std::terminate();
        std::vector<ChipHardwareProfile> slots(count, target_hw::kChipProfile);
        for (int id = 0; id < count; ++id) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) std::terminate();
            auto& h = slots[id];
            if (prop.multiProcessorCount == 84) h = target_hw::kChip5080;
            if (prop.multiProcessorCount == 188) h = target_hw::kChipPro6000;
            if (h.sm_count == prop.multiProcessorCount) continue;
            int boost = 0;
            if (cudaDeviceGetAttribute(&boost, cudaDevAttrClockRate, id) != cudaSuccess)
                std::terminate();
            const double ghz   = boost / 1e6;
            const double ratio = prop.multiProcessorCount * ghz / (h.sm_count * h.sm_clock_ghz);
            h.sm_count         = prop.multiProcessorCount;
            h.sm_clock_ghz     = ghz;
            h.l2_bytes         = prop.l2CacheSize;
            h.l2_bw_gbps *= ratio;
            h.bf16_tflops *= ratio;
            h.fp8_tflops *= ratio;
            h.mxfp8_tflops *= ratio;
            h.fp4_tflops *= ratio;
            h.name = "sm12x_estimated";
        }
        return slots;
    }();
    return profiles[device_id];
}

const TargetCapabilities& target_capabilities() noexcept { return kSm12xCapabilities; }

} // namespace ninfer::ops::common
