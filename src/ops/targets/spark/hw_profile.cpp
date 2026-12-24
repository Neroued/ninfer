#include "hw_profile.h"
#include "shared/sm12x/capabilities.h"

#include <cuda_runtime_api.h>
#include <exception>
#include <vector>

namespace ninfer::ops::common {

const ChipHardwareProfile& target_chip_profile(int device_id) noexcept {
    static const auto profiles = [] {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) std::terminate();
        std::vector<ChipHardwareProfile> slots(count, target_hw::kChipProfile);
        for (int id = 0; id < count; ++id) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) std::terminate();
            auto& h = slots[id];
            if (h.sm_count == prop.multiProcessorCount) continue;
            int boost = 0;
            if (cudaDeviceGetAttribute(&boost, cudaDevAttrClockRate, id) != cudaSuccess)
                std::terminate();
            const double ghz   = boost / 1e6;
            const double ratio = prop.multiProcessorCount * ghz / (h.sm_count * h.sm_clock_ghz);
            h.sm_count         = prop.multiProcessorCount;
            h.sm_clock_ghz     = ghz;
            h.l2_bytes         = prop.l2CacheSize;
            h.l2_bw_gbps *= ratio;
            h.bf16_tflops *= ratio;
            h.fp8_tflops *= ratio;
            h.mxfp8_tflops *= ratio;
            h.fp4_tflops *= ratio;
            h.name = "sm12x_estimated";
        }
        return slots;
    }();
    return profiles[device_id];
}

const TargetCapabilities& target_capabilities() noexcept {
    return sm12x_detail::kSm12xCapabilities;
}

} // namespace ninfer::ops::common
