#pragma once

#include "common/target_hardware.h"

namespace ninfer::ops::target_hw {

// Measured on RTX 5090 (SM120a, 170 SMs, 96 MiB L2, 1783.5 GB/s sustained read, 237.9 TF BF16
// boost).
inline constexpr common::ChipHardwareProfile kChipProfile{
    .name                       = "rtx5090",
    .sm_count                   = 170,
    .l2_bytes                   = 96ULL << 20,
    .smem_per_sm_bytes          = 99ULL << 10,
    .dram_spec_gbps             = 1792.0,
    .hbm_bw_gbps                = 1785.0,
    .hbm_write_bw_gbps          = 1775.4,
    .l2_bw_gbps                 = 6500.0,
    .bw_sat_fraction            = 0.38,
    .bf16_tflops                = 240.0,
    .fp8_tflops                 = 960.0, // unit-scale MXFP8 MMA (4x BF16 boost peak)
    .mxfp8_tflops               = 960.0,
    .fp4_tflops                 = 1920.0, // NVFP4 MMA (8x BF16 boost peak)
    .sm_clock_ghz               = 2.65,
    .launch_overhead_us         = 0.498,
    .bf16_fp32_flops_per_sm_clk = 512,
    .bw_sat_curve               = {{{1.0 / 170, 0.039737},
                                    {2.0 / 170, 0.081098},
                                    {4.0 / 170, 0.163938},
                                    {8.0 / 170, 0.332189},
                                    {13.0 / 170, 0.531792},
                                    {20.0 / 170, 0.773747},
                                    {28.0 / 170, 0.949221},
                                    {38.0 / 170, 0.98727},
                                    {49.0 / 170, 0.992491},
                                    {62.0 / 170, 0.993857},
                                    {76.0 / 170, 0.98727},
                                    {92.0 / 170, 1.0},
                                    {109.0 / 170, 1.0},
                                    {128.0 / 170, 0.994384},
                                    {148.0 / 170, 1.0},
                                    {170.0 / 170, 1.0}}},
    .bw_sat_points              = 16,
    .pdl_overlap_frac           = 0.6525,
    .mixed_bw_gbps              = 1765.4,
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
