#pragma once

#include "common/target_hardware.h"

namespace ninfer::ops::target_hw {

// Measured cold traffic, resident L2 and dense MMA rates (GraphBody).
inline constexpr common::ChipHardwareProfile kChipProfile{
    .name                       = "rtx5090",
    .sm_count                   = 170,
    .l2_bytes                   = 96ULL << 20,
    .smem_per_sm_bytes          = 99ULL << 10,
    .dram_spec_gbps             = 1792.0,
    .hbm_bw_gbps                = 1787.85341648,
    .hbm_write_bw_gbps          = 1775.41370634,
    .l2_bw_gbps                 = 4599.01735673,
    .bf16_tflops                = 255.491548816,
    .fp8_tflops                 = 1018.47274923,
    .mxfp8_tflops               = 1018.47274923,
    .fp4_tflops                 = 2026.57281881,
    .sm_clock_ghz               = 2.94901222285,
    .launch_overhead_us         = 0.497646118134,
    .bf16_fp32_flops_per_sm_clk = 512,
    .bw_sat_curve               = {{{0.00588235294118, 0.0397367800105},
                                    {0.0117647058824, 0.0810978946598},
                                    {0.0235294117647, 0.163938430566},
                                    {0.0470588235294, 0.332188749541},
                                    {0.0764705882353, 0.531791899277},
                                    {0.117647058824, 0.773746671201},
                                    {0.164705882353, 0.949221065412},
                                    {0.223529411765, 0.987269834476},
                                    {0.288235294118, 0.992490713123},
                                    {0.364705882353, 0.993857235998},
                                    {0.447058823529, 0.987269834476},
                                    {0.541176470588, 1},
                                    {0.641176470588, 1},
                                    {0.752941176471, 0.994383741203},
                                    {0.870588235294, 1},
                                    {1, 1}}},
    .bw_sat_points              = 16,
    .pdl_overlap_frac           = 0.652482283817,
    .mixed_bw_gbps              = 1765.40326262,
};

// Nominal slots until independent sustained measurements are available.
inline constexpr common::ChipHardwareProfile kChip5080{
    .name                       = "rtx5080",
    .sm_count                   = 84,
    .l2_bytes                   = 64ULL << 20,
    .dram_spec_gbps             = 960,
    .hbm_bw_gbps                = 960,
    .l2_bw_gbps                 = 3200,
    .bf16_tflops                = 112.68,
    .fp8_tflops                 = 450.72,
    .mxfp8_tflops               = 450.72,
    .fp4_tflops                 = 901.44,
    .sm_clock_ghz               = 2.62,
    .launch_overhead_us         = .55,
    .bf16_fp32_flops_per_sm_clk = 512,
};
inline constexpr common::ChipHardwareProfile kChipPro6000{
    .name                       = "rtx_pro_6000",
    .sm_count                   = 188,
    .l2_bytes                   = 128ULL << 20,
    .dram_spec_gbps             = 1792,
    .hbm_bw_gbps                = 1792,
    .l2_bw_gbps                 = 7100,
    .bf16_tflops                = 503,
    .fp8_tflops                 = 1006,
    .mxfp8_tflops               = 1006,
    .fp4_tflops                 = 2012,
    .sm_clock_ghz               = 2.615,
    .launch_overhead_us         = .55,
    .bf16_fp32_flops_per_sm_clk = 1024,
};

} // namespace ninfer::ops::target_hw
