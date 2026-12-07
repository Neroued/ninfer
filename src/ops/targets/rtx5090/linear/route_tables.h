#pragma once

#include "ops/shared/sm12x/linear/core/tier2_table.h"

#include <array>
#include <span>

namespace ninfer::ops::target_linear {

// Empirical Tier-2 zero-new-kernel route overrides for rtx5090 (74 interval entries).
// Every entry routes to an existing generic pool KernelId that beats Tier 3 by >2.5% on real hardware.
inline constexpr std::array kTier2Routes = std::to_array<sm12x::Tier2RouteEntry>({
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 48, 2560, 1024, 1024, 1041U, common::SplitKMode::Uniform, 4, common::RasterOrder::GroupedRows, 4}, // bf16_tma_32x128_k64
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 96, 2560, 512, 512, 1053U, common::SplitKMode::Uniform, 8, common::RasterOrder::GroupedRows, 4}, // bf16_tma_64x64_k64_s2
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 256, 5120, 256, 256, 1041U, common::SplitKMode::Uniform, 8, common::RasterOrder::GroupedRows, 4}, // bf16_tma_32x128_k64
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 256, 5120, 320, 320, 1043U, common::SplitKMode::Uniform, 8, common::RasterOrder::GroupedRows, 4}, // bf16_tma_64x64_k64
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 320, 10240, 2, 2, 1020U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // bf16_sliced_16x8_kw16
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 320, 10240, 32, 32, 1031U, common::SplitKMode::Uniform, 8, common::RasterOrder::GroupedRows, 4}, // bf16_cpasync_32x16_k64
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 324, 10240, 2, 4, 1020U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // bf16_sliced_16x8_kw16
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 1664, 2560, 16, 16, 1021U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_sliced_16x8_kw8
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 1664, 2560, 32, 32, 1025U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_sliced_32x16_kw4
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 2560, 4608, 64, 64, 1026U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_sliced_32x32_kw4
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 2560, 4608, 256, 256, 1047U, common::SplitKMode::Uniform, 2, common::RasterOrder::GroupedRows, 4}, // bf16_tma_64x128_k64
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 2560, 6144, 16, 16, 1022U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // bf16_sliced_16x16_kw8
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 2560, 6144, 64, 64, 1026U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_sliced_32x32_kw4
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 4608, 4608, 64, 64, 1042U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_tma_64x32_k64
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 4608, 4608, 128, 128, 1047U, common::SplitKMode::Uniform, 2, common::RasterOrder::RowFast, 1}, // bf16_tma_64x128_k64
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 5120, 6144, 48, 48, 1026U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_sliced_32x32_kw4
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 5120, 6144, 96, 96, 1048U, common::SplitKMode::Uniform, 2, common::RasterOrder::GroupedRows, 4}, // bf16_tma_128x48_k128
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 12800, 2560, 32, 32, 1026U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // bf16_sliced_32x32_kw4
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 13952, 2560, 16, 16, 1021U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_sliced_16x8_kw8
    {sm12x::LinearOpKind::Linear, QType::BF16, ActivationPolicy::A16Only, 13952, 2560, 32, 32, 1025U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // bf16_sliced_32x16_kw4
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 5120, 16, 16, 4022U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a16_sliced_t8_kw8
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 5120, 96, 128, 4053U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t64_r128_k128_s3
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 6144, 128, 128, 4053U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t64_r128_k128_s3
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 6144, 256, 256, 4062U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t128_r128_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 17408, 16, 16, 4026U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // fp8_row_a16_sliced_t16_kw8
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 17408, 192, 192, 4064U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // fp8_row_a8_tma_t192_r128_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 17408, 256, 256, 4062U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t128_r128_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 5120, 17408, 320, 320, 4064U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t192_r128_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 14336, 5120, 256, 256, 4055U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t96_r256_k128
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 14336, 5120, 512, 512, 4063U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t128_r256_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 14976, 5120, 64, 64, 4042U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_mma_t32_r64_k128
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 14976, 5120, 96, 128, 4052U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t64_r128_k128_s2
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 14976, 5120, 320, 320, 4062U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t128_r128_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 16384, 5120, 16, 16, 4025U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // fp8_row_a16_sliced_t16_kw4
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 16384, 5120, 96, 96, 4061U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t64_r128_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 16384, 5120, 192, 192, 4055U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t96_r256_k128
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 16384, 5120, 512, 512, 4062U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t128_r128_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 16384, 5120, 1024, 1024, 4063U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // fp8_row_a8_tma_t128_r256_sk
    {sm12x::LinearOpKind::Linear, QType::FP8_E4M3FN_ROW_BF16, ActivationPolicy::AllowA8, 34816, 5120, 512, 512, 4063U, common::SplitKMode::None, 1, common::RasterOrder::TokenFast, 1}, // fp8_row_a8_tma_t128_r256_sk
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 5120, 14336, 512, 512, 2055U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // nvfp4_a4_tma_t256_r128_k256_sk2
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 5120, 17408, 1, 1, 2004U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // nvfp4_a16_gemv_w4r4_v16_direct
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 5120, 17408, 2, 2, 2028U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // nvfp4_a16_sliced_t8_kw8_vec
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 5120, 17408, 512, 512, 2055U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // nvfp4_a4_tma_t256_r128_k256_sk2
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 14336, 5120, 2, 2, 2028U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // nvfp4_a16_sliced_t8_kw8_vec
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 28672, 5120, 96, 128, 2051U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // nvfp4_a4_tma_t128_r128_k256
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 34816, 5120, 2, 2, 2012U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // nvfp4_a16_simt_t2_w4r2
    {sm12x::LinearOpKind::Linear, QType::NVFP4, ActivationPolicy::AllowA4, 34816, 5120, 96, 128, 2051U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // nvfp4_a4_tma_t128_r128_k256
    {sm12x::LinearOpKind::Linear, QType::Q4_G64_FP16, ActivationPolicy::A16Only, 5120, 6144, 96, 96, 7061U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q4_tma_pref_32x48_k128
    {sm12x::LinearOpKind::Linear, QType::Q4_G64_FP16, ActivationPolicy::A16Only, 7168, 5120, 64, 64, 7042U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q4_mma_32x32_k128
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 1024, 5120, 4, 4, 8009U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q5_direct_r2_t4_w4
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 1024, 5120, 32, 32, 8023U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q5_sliced_16x16_w4
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 1024, 5120, 64, 64, 8025U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q5_sliced_16x32_w4
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 1024, 5120, 512, 512, 8028U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q5_sliced_32x32_w2
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 5120, 6144, 2, 2, 8004U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q5_direct_r1_t2_w2
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 5120, 17408, 2, 2, 8004U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q5_direct_r1_t2_w2
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 5120, 17408, 4, 4, 8008U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q5_direct_r2_t4_w2
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 6144, 5120, 2, 2, 8003U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q5_direct_r1_t2_w4
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 7168, 5120, 2, 2, 8003U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q5_direct_r1_t2_w4
    {sm12x::LinearOpKind::Linear, QType::Q5_G64_FP16, ActivationPolicy::A16Only, 7168, 5120, 256, 256, 8045U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q5_mma_64x128_k64
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 1024, 2048, 512, 512, 3066U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q8_tma_pref_32x64_k64
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 1024, 5120, 1, 1, 3003U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_gemv_r4_w4
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 2560, 6144, 16, 16, 3025U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t16_kw8
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 6144, 2560, 32, 32, 3032U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q8_grouped_t16_kw2
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 6144, 5120, 8, 8, 3024U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t16_kw4
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 6144, 5120, 32, 32, 3032U, common::SplitKMode::None, 1, common::RasterOrder::GroupedRows, 4}, // q8_grouped_t16_kw2
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 10240, 2560, 16, 16, 3025U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t16_kw8
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 10240, 2560, 32, 32, 3033U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_grouped_t32_kw2
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 14336, 5120, 16, 16, 3024U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t16_kw4
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 16384, 2560, 32, 32, 3030U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t40_kw4
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 34816, 5120, 16, 16, 3025U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t16_kw8
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 34816, 5120, 32, 32, 3028U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t32_kw4
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 248320, 5120, 16, 16, 3025U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_sliced_t16_kw8
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 248320, 5120, 32, 32, 3041U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_mma_32x32_k128
    {sm12x::LinearOpKind::Linear, QType::Q8_G32_FP16, ActivationPolicy::A16Only, 248320, 5120, 64, 64, 3045U, common::SplitKMode::None, 1, common::RasterOrder::RowFast, 1}, // q8_mma_64x64_k128
});

inline std::span<const sm12x::Tier2RouteEntry> tier2_routes() noexcept {
    return kTier2Routes;
}

} // namespace ninfer::ops::target_linear
