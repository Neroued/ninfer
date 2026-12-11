#pragma once

#include "common/target_hardware.h"

namespace ninfer::ops::target_hw {

// Measured on RTX 5090 (SM120a, 170 SMs, 96 MiB L2, 1674.5 GB/s sustained read).
inline constexpr common::ChipHardwareProfile kChipProfile{
    .name               = "rtx5090",
    .sm_count           = 170,
    .l2_bytes           = 96ULL << 20,
    .smem_per_sm_bytes  = 99ULL << 10,
    .dram_spec_gbps     = 1792.0,
    .hbm_bw_gbps        = 1674.5,
    .l2_bw_gbps         = 6500.0,
    .bw_sat_fraction    = 0.38,
    .bf16_tflops        = 209.5,
    .fp8_tflops         = 838.0, // unit-scale MXFP8 MMA (kind::mxf8f6f4.block_scale)
    .mxfp8_tflops       = 838.0,
    .fp4_tflops         = 1676.0,
    .launch_overhead_us = 2.2,
};

} // namespace ninfer::ops::target_hw
