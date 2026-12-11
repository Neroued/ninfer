#pragma once

#include "common/target_hardware.h"

namespace ninfer::ops::target_hw {

// Measured on RTX 5090 (SM120a, 170 SMs, 96 MiB L2, 1783.5 GB/s sustained read, 237.9 TF BF16 boost).
inline constexpr common::ChipHardwareProfile kChipProfile{
    .name               = "rtx5090",
    .sm_count           = 170,
    .l2_bytes           = 96ULL << 20,
    .smem_per_sm_bytes  = 99ULL << 10,
    .dram_spec_gbps     = 1792.0,
    .hbm_bw_gbps        = 1785.0,
    .l2_bw_gbps         = 6500.0,
    .bw_sat_fraction    = 0.38,
    .bf16_tflops        = 240.0,
    .fp8_tflops         = 960.0, // unit-scale MXFP8 MMA (4x BF16 boost peak)
    .mxfp8_tflops       = 960.0,
    .fp4_tflops         = 1920.0, // NVFP4 MMA (8x BF16 boost peak)
    .launch_overhead_us = 0.55,
};

} // namespace ninfer::ops::target_hw
