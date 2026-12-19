#pragma once

#include "common/linear/routing_types.h"

#include <span>
#include <vector>

namespace ninfer::ops::sm12x {

struct Variant {
    bool full;
    common::SplitKMode split;
    common::EpilogueMask epilogue;
    bool group_w_ratios;
    bool tma_scales;
    bool partial_k = false;
    bool operator==(const Variant&) const = default;
};

struct Occupancy {
    Variant variant;
    int max_k;
    int blocks_per_sm;
    int static_bytes;
    int dynamic_bytes;
};

struct OccLadder {
    std::vector<Occupancy> steps;
    // Zero for kernels whose launch does not specialize the final K tile.
    int k_tile = 0;

    const Occupancy* find(Variant v, int k) const {
        if (k_tile) v.partial_k = k % k_tile != 0;
        for (const auto& step : steps)
            if (step.variant == v && k <= step.max_k) return &step;
        return nullptr;
    }
};

struct LaunchParams;
struct KernelDescriptor;
struct KernelEntry {
    const KernelDescriptor* descriptor;
    common::KernelMeta meta;
    bool packet_output;
    const char* name;
    int (*dynamic_smem_bytes)(int m, int n, int k) noexcept;
    OccLadder (*probe_occ_variants)();
    void (*launch_fn)(const LaunchParams&);
};

template<class Spec>
consteval KernelEntry make_kernel_entry() {
    static_assert(Spec::meta.split_row_granularity > 0);
    constexpr bool packet_output = [] {
        if constexpr (requires { Spec::packet_output; }) return Spec::packet_output;
        else return false;
    }();
    return {&Spec::desc, Spec::meta, packet_output, Spec::name, Spec::dynamic_smem_bytes,
            Spec::probe_occ_variants, Spec::launch};
}

struct DtypeLinearModule {
    std::span<const KernelEntry> linear, swiglu;
    std::span<const common::KernelCalibV2> calibration;
};

const DtypeLinearModule& get_bf16_module();
const DtypeLinearModule& get_fp8_row_module();
const DtypeLinearModule& get_fp8_block_module();
const DtypeLinearModule& get_nvfp4_module();
const DtypeLinearModule& get_mxfp8_module();
const DtypeLinearModule& get_q4_module();
const DtypeLinearModule& get_q5_module();
const DtypeLinearModule& get_q6_module();
const DtypeLinearModule& get_q8_module();

inline const DtypeLinearModule& module_for(QType type) {
    switch (type) {
    case QType::BF16: return get_bf16_module();
    case QType::FP8_E4M3FN_ROW_BF16: return get_fp8_row_module();
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: return get_fp8_block_module();
    case QType::NVFP4:
    case QType::NVFP4_MUL: return get_nvfp4_module();
    case QType::MXFP8: return get_mxfp8_module();
    case QType::Q4_G64_FP16: return get_q4_module();
    case QType::Q5_G64_FP16: return get_q5_module();
    case QType::Q6_G64_FP16: return get_q6_module();
    case QType::Q8_G32_FP16: return get_q8_module();
    default: throw std::invalid_argument("linear registry: unsupported dtype");
    }
}
} // namespace ninfer::ops::sm12x
