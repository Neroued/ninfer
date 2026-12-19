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
    // The one-CTA-per-SM probe measures the shape relative to its full-chip plateau.
    .bw_sat_curve               = {{{0.0208333333333, 0.22690061158263},
                                    {0.0416666666667, 0.44036414108213},
                                    {0.0625, 0.62445503120493},
                                    {0.0833333333333, 0.76079716249313},
                                    {0.125, 0.92815032384874},
                                    {0.1875, 1},
                                    {0.229166666667, 1},
                                    {0.291666666667, 1},
                                    {0.375, 1},
                                    {0.458333333333, 1},
                                    {0.541666666667, 1},
                                    {0.645833333333, 1},
                                    {0.75, 0.99984269693329},
                                    {0.875, 0.99623738387869},
                                    {1, 1}}},
    .bw_sat_points              = 15,
    .pdl_overlap_frac           = 0.776721168875,
    .mixed_bw_gbps              = 223.927109193,
};

} // namespace ninfer::ops::target_hw
