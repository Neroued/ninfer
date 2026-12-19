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
    .hbm_bw_gbps                = 236.375381277,
    .hbm_write_bw_gbps          = 196.765558919,
    .l2_bw_gbps                 = 1510.1910499,
    .bf16_tflops                = 122.871719082,
    .fp8_tflops                 = 245.417347201,
    .mxfp8_tflops               = 245.417347201,
    .fp4_tflops                 = 490.937572518,
    .sm_clock_ghz               = 2.50212599213,
    .launch_overhead_us         = 0.532188969969,
    .bf16_fp32_flops_per_sm_clk = 1024,
    .bw_sat_curve               = {{{0.0208333333333, 0.230572831303},
                                    {0.0416666666667, 0.44921015943},
                                    {0.0625, 0.633423493695},
                                    {0.0833333333333, 0.78098837327},
                                    {0.125, 0.920344964206},
                                    {0.1875, 0.983292524399},
                                    {0.229166666667, 1},
                                    {0.291666666667, 1},
                                    {0.375, 1},
                                    {0.458333333333, 1},
                                    {0.541666666667, 1},
                                    {0.645833333333, 1},
                                    {0.75, 1},
                                    {0.875, 1},
                                    {1, 1}}},
    .bw_sat_points              = 15,
    .pdl_overlap_frac           = 0.776721168875,
    .mixed_bw_gbps              = 223.927109193,
};

} // namespace ninfer::ops::target_hw
