#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/schema.h"

#include <array>
#include <utility>

namespace ninfer::artifact {
namespace {

constexpr std::array kFormats = {
    std::pair{QType::BF16, std::string_view{"bf16"}},
    std::pair{QType::FP32, std::string_view{"fp32"}},
    std::pair{QType::INT32, std::string_view{"int32"}},
    std::pair{QType::Q4_G64_FP16, std::string_view{"q4_g64_fp16"}},
    std::pair{QType::Q5_G64_FP16, std::string_view{"q5_g64_fp16"}},
    std::pair{QType::Q6_G64_FP16, std::string_view{"q6_g64_fp16"}},
    std::pair{QType::Q8_G32_FP16, std::string_view{"q8_g32_fp16"}},
    std::pair{QType::NVFP4, std::string_view{"nvfp4"}},
    std::pair{QType::NVFP4_MUL, std::string_view{"nvfp4_mul"}},
    std::pair{QType::MXFP8, std::string_view{"mxfp8"}},
    std::pair{QType::MXFP4, std::string_view{"mxfp4"}},
    std::pair{QType::FP8_E4M3FN_ROW_BF16, std::string_view{"fp8_e4m3fn_row_bf16"}},
    std::pair{QType::NF4_G16_E4M3FN, std::string_view{"nf4_g16_e4m3fn"}},
    std::pair{QType::FP8_E4M3FN_BLOCK128X128_BF16,
              std::string_view{"fp8_e4m3fn_block128x128_bf16"}},
    std::pair{QType::FP8_E4M3FN_BLOCK64X64_BF16,
              std::string_view{"fp8_e4m3fn_block64x64_bf16"}},
    std::pair{QType::FP8_E4M3FN_BLOCK128X128_FP32,
              std::string_view{"fp8_e4m3fn_block128x128_fp32"}},
    std::pair{QType::FP4_E2M1_G256_FP32, std::string_view{"fp4_e2m1_g256_fp32"}},
    std::pair{QType::INT8_ROW_FP32, std::string_view{"int8_row_fp32"}},
    std::pair{QType::INT4_ROW_FP32, std::string_view{"int4_row_fp32"}},
    std::pair{QType::INT4_G128_FP32, std::string_view{"int4_g128_fp32"}},
    std::pair{QType::INT4_G256_FP32, std::string_view{"int4_g256_fp32"}},
    std::pair{QType::EXL3_MUL1_B2, std::string_view{"exl3_mul1_b2"}},
    std::pair{QType::EXL3_MUL1_B3, std::string_view{"exl3_mul1_b3"}},
    std::pair{QType::EXL3_MUL1_B4, std::string_view{"exl3_mul1_b4"}},
};

constexpr std::array kLayouts = {
    std::pair{QuantLayout::Contiguous, std::string_view{"contiguous_le_v1"}},
    std::pair{QuantLayout::RowSplit, std::string_view{"row_split_k128_v1"}},
    std::pair{QuantLayout::RowScale, std::string_view{"row_scale_v1"}},
    std::pair{QuantLayout::RowPagedG16_4K, std::string_view{"row_paged_g16_4k_v1"}},
    std::pair{QuantLayout::BlockScaleK16M128x4, std::string_view{"block_scale_k16_m128x4_v1"}},
    std::pair{QuantLayout::BatchedBlockScaleK16M128x4,
              std::string_view{"batched_block_scale_k16_m128x4_v1"}},
    std::pair{QuantLayout::BlockScaleM128K128, std::string_view{"block_scale_m128_k128_v1"}},
    std::pair{QuantLayout::BlockScaleM64K64, std::string_view{"block_scale_m64_k64_v1"}},
    std::pair{QuantLayout::Csf32, std::string_view{"csf_32x2_v1"}},
    std::pair{QuantLayout::RowGroupScale, std::string_view{"row_group_scale_v1"}},
    std::pair{QuantLayout::Ix30KMajorPack32, std::string_view{"ix30_kmajor_pack32_v1"}},
    std::pair{QuantLayout::RowPagedG32_4K, std::string_view{"row_paged_g32_4k_v1"}},
    std::pair{QuantLayout::Exl3TileNMajor, std::string_view{"exl3_tile_nmajor_v1"}},
    std::pair{QuantLayout::Exl3TileKMajor, std::string_view{"exl3_tile_kmajor_v1"}},
    std::pair{QuantLayout::RowInterleavedMxfp8, std::string_view{"row_interleaved_mxfp8_v1"}},
};

} // namespace

QType parse_format(std::string_view name) {
    for (const auto& [format, spelling] : kFormats) {
        if (spelling == name) { return format; }
    }
    throw ArtifactError("unknown tensor format: " + std::string(name));
}

QuantLayout parse_layout(std::string_view name) {
    for (const auto& [layout, spelling] : kLayouts) {
        if (spelling == name) { return layout; }
    }
    throw ArtifactError("unknown tensor layout: " + std::string(name));
}

std::string_view format_name(QType format) noexcept {
    for (const auto& [value, spelling] : kFormats) {
        if (value == format) { return spelling; }
    }
    return {};
}

std::string_view layout_name(QuantLayout layout) noexcept {
    for (const auto& [value, spelling] : kLayouts) {
        if (value == layout) { return spelling; }
    }
    return {};
}

} // namespace ninfer::artifact
