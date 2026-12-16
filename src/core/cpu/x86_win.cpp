// Windows implementation of the CPU feature probes that live in cpu/x86.cpp on
// GCC/Clang builds: MSVC has no __get_cpuid, __cpuid_count or the GCC xgetbv asm
// spelling, so cpuid reads go through <intrin.h> (__cpuid/__cpuidex/_xgetbv).
// The feature bit decoding is shared verbatim with the Linux kernel.

#include "core/cpu/system.h"

#include <intrin.h>

#include <cstring>

namespace ninfer {

CpuFeatures cpu_detail::usable_features(const FeatureRegisters& r) noexcept {
    CpuFeatures result;
    constexpr auto avx_state = (1U << 26) | (1U << 27) | (1U << 28);
    if ((r.leaf1_ecx & avx_state) != avx_state || (r.xcr0 & 0x6U) != 0x6U) return result;
    const auto add = [&](bool available, CpuFeature feature) {
        if (available) result.bits |= static_cast<std::uint32_t>(feature);
    };
    add(r.leaf1_ecx & (1U << 12), CpuFeature::Fma);
    add(r.leaf1_ecx & (1U << 29), CpuFeature::F16c);
    add(r.leaf7_0_ebx & (1U << 5), CpuFeature::Avx2);
    add(r.leaf7_1_eax & (1U << 4), CpuFeature::AvxVnni);
    if ((r.xcr0 & 0xe6U) != 0xe6U || !(r.leaf7_0_ebx & (1U << 16))) return result;
    add(true, CpuFeature::Avx512F);
    add(r.leaf7_0_ebx & (1U << 17), CpuFeature::Avx512Dq);
    add(r.leaf7_0_ebx & (1U << 30), CpuFeature::Avx512Bw);
    add(r.leaf7_0_ebx & (1U << 31), CpuFeature::Avx512Vl);
    add(r.leaf7_0_ecx & (1U << 11), CpuFeature::Avx512Vnni);
    add(r.leaf7_1_eax & (1U << 5), CpuFeature::Avx512Bf16);
    return result;
}

CpuFeatures current_cpu_features() noexcept {
    cpu_detail::FeatureRegisters state;
    int registers[4]{};
    __cpuid(registers, 0);
    const auto leaves = static_cast<std::uint32_t>(registers[0]);
    if (leaves >= 1) {
        __cpuid(registers, 1);
        state.leaf1_ecx = static_cast<std::uint32_t>(registers[2]);
        if ((state.leaf1_ecx & ((1U << 26) | (1U << 27))) == ((1U << 26) | (1U << 27)))
            state.xcr0 = static_cast<std::uint64_t>(_xgetbv(0));
    }
    if (leaves >= 7) {
        __cpuidex(registers, 7, 0);
        const auto max_subleaf = static_cast<std::uint32_t>(registers[0]);
        state.leaf7_0_ebx      = static_cast<std::uint32_t>(registers[1]);
        state.leaf7_0_ecx      = static_cast<std::uint32_t>(registers[2]);
        if (max_subleaf >= 1) {
            __cpuidex(registers, 7, 1);
            state.leaf7_1_eax = static_cast<std::uint32_t>(registers[0]);
        }
    }
    return cpu_detail::usable_features(state);
}

CpuIdentity current_cpu_identity() noexcept {
    CpuIdentity result;
    int registers[4]{};
    __cpuid(registers, 0);
    std::memcpy(result.vendor.data(), &registers[1], 4);
    std::memcpy(result.vendor.data() + 4, &registers[3], 4);
    std::memcpy(result.vendor.data() + 8, &registers[2], 4);
    if (static_cast<std::uint32_t>(registers[0]) < 1) return result;
    __cpuid(registers, 1);
    const auto eax     = static_cast<std::uint32_t>(registers[0]);
    const auto ecx     = static_cast<std::uint32_t>(registers[2]);
    const auto family  = (eax >> 8) & 15U;
    result.family      = family + (family == 15 ? (eax >> 20) & 255U : 0);
    result.model       = ((eax >> 4) & 15U) | ((family == 6 || family == 15) ? (eax >> 12) & 240U : 0);
    result.stepping    = eax & 15U;
    result.virtualized = (ecx & (1U << 31)) != 0;
    return result;
}

} // namespace ninfer