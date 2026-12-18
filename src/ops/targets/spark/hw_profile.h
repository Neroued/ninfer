#pragma once

#include "common/target_hardware.h"

namespace ninfer::ops::target_hw {

// Measured on DGX Spark GB10 (SM121a, 48 SMs, 24 MiB L2, 268.7 GB/s sustained read).
inline constexpr common::ChipHardwareProfile kChipProfile{
    .name                       = "dgx_spark",
    .sm_count                   = 48,
    .l2_bytes                   = 24ULL << 20,
    .smem_per_sm_bytes          = 99ULL << 10,
    .dram_spec_gbps             = 273.0,
    .hbm_bw_gbps                = 268.7,
    .l2_bw_gbps                 = 2500.0,
    .bw_sat_fraction            = 0.22,
    .bf16_tflops                = 125.89,
    .fp8_tflops                 = 249.75,
    .mxfp8_tflops               = 249.52,
    .fp4_tflops                 = 499.02,
    .sm_clock_ghz               = 2.56,
    .launch_overhead_us         = 0.55,
    .bf16_fp32_flops_per_sm_clk = 1024,
};

} // namespace ninfer::ops::target_hw
