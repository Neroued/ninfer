#pragma once

#include "ops/common/linear/cost_model.h"

namespace ninfer::ops::target_linear {

// Measured on RTX 5090 (SM120a, 170 SMs, 96 MiB L2, 1674.5 GB/s sustained read).
inline constexpr common::TargetHardwareProfile kHardwareProfile{
    .sm_count             = 170,
    .l2_bytes             = 96ULL << 20,
    .smem_per_sm_bytes    = 99ULL << 10,
    .hbm_bw_gbps          = 1674.5,
    .l2_bw_gbps           = 6500.0,
    .bw_sat_fraction      = 0.38,
    .bf16_tflops          = 209.5,
    .fp8_tflops           = 838.0, // unit-scale MXFP8 MMA (kind::mxf8f6f4.block_scale)
    .mxfp8_tflops         = 838.0,
    .fp4_tflops           = 1676.0,
    .launch_overhead_us   = 2.2,
    .quant_bw_efficiency  = 0.78,
    .reduce_bw_efficiency = 0.82,
};

} // namespace ninfer::ops::target_linear
