#pragma once

#include <cstddef>

namespace ninfer::ops::common {

// Pure chip physical hardware profile shared across ALL L1 op domains (linear, attention,
// linear_attention, moe, comm). Measured physical constants only; domain-specific empirical
// efficiencies live in targets/<target>/<domain>/policy.h.
struct ChipHardwareProfile {
    int sm_count                  = 1;
    std::size_t l2_bytes          = 16ULL << 20;
    std::size_t smem_per_sm_bytes = 99ULL << 10;
    double hbm_bw_gbps            = 1000.0;
    double l2_bw_gbps             = 4000.0;
    double bw_sat_fraction        = 0.35;
    double bf16_tflops            = 100.0;
    double fp8_tflops             = 200.0;
    double mxfp8_tflops           = 200.0;
    double fp4_tflops             = 400.0;
    double launch_overhead_us     = 3.0;
};

} // namespace ninfer::ops::common
