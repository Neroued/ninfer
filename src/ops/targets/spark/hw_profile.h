#pragma once

#include "common/target_hardware.h"

namespace ninfer::ops::target_hw {

// Measured cold traffic, resident L2 and dense MMA rates (GraphBody).
inline constexpr common::ChipHardwareProfile kChipProfile{
    .name                       = "dgx_spark",
    .sm_count                   = 48,
    .l2_bytes                   = 24ULL << 20,
    .smem_per_sm_bytes          = 99ULL << 10,
    .dram_spec_gbps             = 273.0,
    .hbm_bw_gbps                = 269.301537342,
    .hbm_write_bw_gbps          = 196.765558919,
    .l2_bw_gbps                 = 1510.1910499,
    .bf16_tflops                = 122.871719082,
    .fp8_tflops                 = 245.417347201,
    .mxfp8_tflops               = 245.417347201,
    .fp4_tflops                 = 490.937572518,
    .sm_clock_ghz               = 2.50212599213,
    .launch_overhead_us         = 0.532188969969,
    .bf16_fp32_flops_per_sm_clk = 1024,
    .bw_sat_curve               = {{{0.0208333333333, 0.202230085622},
                                    {0.0416666666667, 0.392484080738},
                                    {0.0625, 0.556559074684},
                                    {0.0833333333333, 0.678076952895},
                                    {0.125, 0.827234083473},
                                    {0.1875, 0.893495859465},
                                    {0.229166666667, 0.898806872984},
                                    {0.291666666667, 0.898742049403},
                                    {0.375, 0.896814280764},
                                    {0.458333333333, 0.891577767959},
                                    {0.541666666667, 0.891858587761},
                                    {0.645833333333, 0.893047538355},
                                    {0.75, 0.89113146412},
                                    {0.875, 0.887918150755},
                                    {1, 0.891271663886}}},
    .bw_sat_points              = 15,
    .pdl_overlap_frac           = 0.776721168875,
    .mixed_bw_gbps              = 223.927109193,
};

} // namespace ninfer::ops::target_hw
