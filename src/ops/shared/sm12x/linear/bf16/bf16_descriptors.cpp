#include "common/target_hardware.h"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/core/schedule_host.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::bf16 {
namespace {

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr auto fixed_reduction(std::uint32_t id, const char* name, GemmKernelSpec spec,
                               int shared_bytes, int max_tokens, int min_tokens = 1) {
    auto d = make_kernel_descriptor(id, name, spec, shared_bytes, 1, 8, min_tokens, max_tokens,
                                    0.92, 0.6, 0.5);
    d.min_k         = d.max_k = spec.static_k;
    d.single_k_step = spec.static_k == spec.tile.k;
    return d;
}

inline constexpr auto kDefaultBf16Descriptors = std::to_array<sm12x::KernelDescriptor>({
    // GEMV (T=1, multi-row & intra-CTA multi-warp Split-K)
    make_kernel_descriptor(kBf16Gemv_R16_RPW4_KW1, "bf16_gemv_r16_rpw4_kw1", kSpecGemv_R16_RPW4_KW1, 0,  1, 8, 1, 1, 0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Gemv_R4_KW4_V8,    "bf16_gemv_r4_kw4_v8",    kSpecGemv_R4_KW4_V8,    64, 1, 8, 1, 1, 0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Gemv_R2_KW4_V8,    "bf16_gemv_r2_kw4_v8",    kSpecGemv_R2_KW4_V8,    32, 1, 8, 1, 1, 0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Gemv_R2_KW4_V16,   "bf16_gemv_r2_kw4_v16",   kSpecGemv_R2_KW4_V16,   32, 1, 8, 1, 1, 0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Gemv_R1_KW8_V8,    "bf16_gemv_r1_kw8_v8",    kSpecGemv_R1_KW8_V8,    32, 1, 8, 1, 1, 0.95, 0.25, 0.5),
    fixed_reduction(kBf16Gemv_R1_KW16_V8, "bf16_gemv_r1_kw16_v8", kSpecGemv_R1_KW16_V8, 64, 1),
    make_kernel_descriptor(kBf16Gemv_R1_KW16_Dyn,  "bf16_gemv_r1_kw16_dyn",  kSpecGemv_R1_KW16_Dyn,  64, 1, 8, 1, 1, 0.95, 0.25, 0.5),
    // SIMT (T=2..32, multi-row & intra-CTA multi-warp Split-K)
    make_kernel_descriptor(kBf16Simt_R1_T2_KW8,      "bf16_simt_r1_t2_kw8",      kSpecSimt_R1_T2_KW8,      64,  1, 8, 2, 2,  0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R1_T2_KW16,     "bf16_simt_r1_t2_kw16",     kSpecSimt_R1_T2_KW16,     128, 1, 8, 2, 2,  0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R16_RPW4_T2,    "bf16_simt_r16_rpw4_t2",    kSpecSimt_R16_RPW4_T2,    0,   1, 8, 2, 2,  0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R16_RPW4_T3,    "bf16_simt_r16_rpw4_t3",    kSpecSimt_R16_RPW4_T3,    0,   1, 8, 3, 3,  0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R16_RPW4_T4,    "bf16_simt_r16_rpw4_t4",    kSpecSimt_R16_RPW4_T4,    0,   1, 8, 4, 4,  0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R4_T2_KW2,      "bf16_simt_r4_t2_kw2",      kSpecSimt_R4_T2_KW2,      64,  1, 8, 2, 2,  0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R4_T4_KW2,      "bf16_simt_r4_t4_kw2",      kSpecSimt_R4_T4_KW2,      128, 1, 8, 3, 4,  0.94, 0.25, 0.5),
    fixed_reduction(kBf16Simt_R1_T8_KW8, "bf16_simt_r1_t8_kw8", kSpecSimt_R1_T8_KW8, 256, 8, 2),
    make_kernel_descriptor(kBf16Simt_R1_T4_KW8,      "bf16_simt_r1_t4_kw8",      kSpecSimt_R1_T4_KW8,      128, 1, 8, 3, 4,  0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R1_T4_KW16,     "bf16_simt_r1_t4_kw16",     kSpecSimt_R1_T4_KW16,     256, 1, 8, 3, 4,  0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R1_T8_KW8_Dyn,  "bf16_simt_r1_t8_kw8_dyn",  kSpecSimt_R1_T8_KW8_Dyn,  256, 1, 8, 2, 32, 0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R1_T8_KW16_Dyn, "bf16_simt_r1_t8_kw16_dyn", kSpecSimt_R1_T8_KW16_Dyn, 512, 1, 8, 2, 32, 0.94, 0.25, 0.5),
    // Sliced-K MMA (general T >= 1, no artificial walls!)
    make_kernel_descriptor(kBf16Sliced_16x8_KW16,     "bf16_sliced_16x8_kw16",     kSpecSliced_16x8_KW16,     98304, 1, 8, 1, kMaxT, 0.92, 0.58, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x8_KW8,      "bf16_sliced_16x8_kw8",      kSpecSliced_16x8_KW8,      49152, 1, 8, 1, kMaxT, 0.92, 0.58, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x16_KW8,     "bf16_sliced_16x16_kw8",     kSpecSliced_16x16_KW8,     65536, 1, 8, 1, kMaxT, 0.92, 0.64, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x16_KW4,     "bf16_sliced_16x16_kw4",     kSpecSliced_16x16_KW4,     65536, 1, 8, 1, kMaxT, 0.92, 0.64, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x16_KW4_K64, "bf16_sliced_16x16_kw4_k64", kSpecSliced_16x16_KW4_K64, 32768, 1, 8, 1, kMaxT, 0.93, 0.64, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x32_KW8,     "bf16_sliced_16x32_kw8",     kSpecSliced_16x32_KW8,     98304, 1, 8, 1, kMaxT, 0.91, 0.70, 0.9),
    make_kernel_descriptor(kBf16Sliced_32x8_KW4,      "bf16_sliced_32x8_kw4",      kSpecSliced_32x8_KW4,      40960, 1, 8, 1, kMaxT, 0.93, 0.58, 0.7),
    make_kernel_descriptor(kBf16Sliced_32x16_KW4,     "bf16_sliced_32x16_kw4",     kSpecSliced_32x16_KW4,     49152, 1, 8, 1, kMaxT, 0.93, 0.65, 0.8),
    make_kernel_descriptor(kBf16Sliced_32x32_KW4,     "bf16_sliced_32x32_kw4",     kSpecSliced_32x32_KW4,     65536, 1, 8, 1, kMaxT, 0.92, 0.72, 0.9),
    make_kernel_descriptor(kBf16Sliced_64x32_KW8,     "bf16_sliced_64x32_kw8",     kSpecSliced_64x32_KW8,     98304, 1, 8, 1, kMaxT, 0.92, 0.74, 1.0),
    fixed_reduction(kBf16Sliced_32x64_KW8, "bf16_sliced_32x64_kw8", kSpecSliced_32x64_KW8,
                    98304, 3 * kSpecSliced_32x64_KW8.tile.n, kSpecSliced_32x64_KW8.tile.n),
    // CpAsync MMA (universal alignment=1 fallback + deep-K + skinny-N Split-K)
    make_kernel_descriptor(kBf16CpAsync_16x16_K64,  "bf16_cpasync_16x16_k64",  kSpecCpAsync_16x16_K64,  12288, 1, 1,   1, kMaxT, 0.85, 0.55, 0.9),
    make_kernel_descriptor(kBf16CpAsync_32x16_K64,  "bf16_cpasync_32x16_k64",  kSpecCpAsync_32x16_K64,  18432, 1, 1,   1, kMaxT, 0.82, 0.60, 1.0),
    make_kernel_descriptor(kBf16CpAsync_32x32_K128, "bf16_cpasync_32x32_k128", kSpecCpAsync_32x32_K128, 49152, 1, 1,   1, kMaxT, 0.88, 0.70, 1.0),
    make_kernel_descriptor(kBf16CpAsync_32x64_K256, "bf16_cpasync_32x64_k256", kSpecCpAsync_32x64_K256, 98304, 1, 256, 1, kMaxT, 0.92, 0.78, 1.0),
    make_kernel_descriptor(kBf16CpAsync_64x32_K64,  "bf16_cpasync_64x32_k64",  kSpecCpAsync_64x32_K64,  36864, 1, 1,   1, kMaxT, 0.87, 0.74, 1.0),
    make_kernel_descriptor(kBf16CpAsync_64x64_K64,  "bf16_cpasync_64x64_k64",  kSpecCpAsync_64x64_K64,  49152, 1, 1,   1, kMaxT, 0.88, 0.78, 1.1),
    // TMA Warp-Specialized MMA (ALL ZERO SPILL, general T >= 1!)
    make_kernel_descriptor(kBf16Tma_16x8_K128,      "bf16_tma_16x8_k128",      kSpecTma_16x8_K128,      24640, 1, 128, 1, kMaxT, 0.94, 0.72, 0.8),
    make_kernel_descriptor(kBf16Tma_16x16_K128,     "bf16_tma_16x16_k128",     kSpecTma_16x16_K128,     24624, 1, 128, 1, kMaxT, 0.94, 0.78, 0.8),
    make_kernel_descriptor(kBf16Tma_32x32_K256,     "bf16_tma_32x32_k256",     kSpecTma_32x32_K256,     98352, 1, 256, 1, kMaxT, 0.91, 0.80, 1.0),
    make_kernel_descriptor(kBf16Tma_32x128_K64,     "bf16_tma_32x128_k64",     kSpecTma_32x128_K64,     40992, 1, 8,   1, kMaxT, 0.92, 0.88, 1.0),
    make_kernel_descriptor(kBf16Tma_32x256_K64,     "bf16_tma_32x256_k64",     kSpecTma_32x256_K64,     73760, 1, 8,   1, kMaxT, 0.92, 0.90, 1.1),
    make_kernel_descriptor(kBf16Tma_64x32_K64,      "bf16_tma_64x32_k64",      kSpecTma_64x32_K64,      36912, 1, 8,   1, kMaxT, 0.90, 0.78, 1.1),
    make_kernel_descriptor(kBf16Tma_48x64_K64,      "bf16_tma_48x64_k64",      kSpecTma_48x64_K64,      28704, 1, 8,   1, kMaxT, 0.92, 0.85, 1.1),
    make_kernel_descriptor(kBf16Tma_64x64_K64,      "bf16_tma_64x64_k64",      kSpecTma_64x64_K64,      49200, 1, 8,   1, kMaxT, 0.93, 0.86, 1.1),
    make_kernel_descriptor(kBf16Tma_64x64_K64_S2,   "bf16_tma_64x64_k64_s2",   kSpecTma_64x64_K64_S2,   32800, 1, 8,   1, kMaxT, 0.93, 0.88, 1.1),
    make_kernel_descriptor(kBf16Tma_64x64_K128,     "bf16_tma_64x64_k128",     kSpecTma_64x64_K128,     98352, 1, 128, 1, kMaxT, 0.92, 0.88, 1.1),
    make_kernel_descriptor(kBf16Tma_64x80_K64,      "bf16_tma_64x80_k64",      kSpecTma_64x80_K64,      36896, 1, 8,   1, kMaxT, 0.90, 0.86, 1.1),
    make_kernel_descriptor(kBf16Tma_64x96_K64,      "bf16_tma_64x96_k64",      kSpecTma_64x96_K64,      40992, 1, 8,   1, kMaxT, 0.90, 0.87, 1.1),
    make_kernel_descriptor(kBf16Tma_64x128_K64,     "bf16_tma_64x128_k64",     kSpecTma_64x128_K64,     49184, 1, 8,   1, kMaxT, 0.93, 0.92, 1.1),
    make_kernel_descriptor(kBf16Tma_128x64_K64_S2,  "bf16_tma_128x64_k64_s2",  kSpecTma_128x64_K64_S2,  49184, 1, 8,   1, kMaxT, 0.93, 0.92, 1.1),
    make_kernel_descriptor(kBf16Tma_128x64_K128,    "bf16_tma_128x64_k128",    kSpecTma_128x64_K128,    98336, 1, 128, 1, kMaxT, 0.92, 0.91, 1.1),
    make_kernel_descriptor(kBf16Tma_128x128_K64,    "bf16_tma_128x128_k64",    kSpecTma_128x128_K64,    98352, 1, 8,   1, kMaxT, 0.93, 0.95, 1.2),
    make_kernel_descriptor(kBf16Tma_160x128_K64,    "bf16_tma_160x128_k64",    kSpecTma_160x128_K64,    73760, 1, 8,   1, kMaxT, 0.94, 0.96, 1.2),
    make_kernel_descriptor(kBf16Tma_128x208_K64,    "bf16_tma_128x208_k64",    kSpecTma_128x208_K64,    86048, 1, 8,   1, kMaxT, 0.95, 0.96, 1.2),
    make_kernel_descriptor(kBf16Tma_256x128_K64,    "bf16_tma_256x128_k64",    kSpecTma_256x128_K64,    98336, 1, 8,   1, kMaxT, 0.93, 0.95, 1.2),
    make_kernel_descriptor(kBf16Tma_128x256_K64,    "bf16_tma_128x256_k64",    kSpecTma_128x256_K64,    98336, 1, 8,   1, kMaxT, 0.95, 0.95, 1.2),
    // TMA Register-B All-Compute (ZERO SPILL, high occupancy!)
    make_kernel_descriptor(kBf16TmaRegB_64x64_K64,   "bf16_tma_regb_64x64_k64",   kSpecTmaRegB_64x64_K64,   24600, 1, 8, 1, kMaxT, 0.92, 0.89, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_64x128_K64,  "bf16_tma_regb_64x128_k64",  kSpecTmaRegB_64x128_K64,  32792, 1, 8, 1, kMaxT, 0.92, 0.91, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_128x64_K64,  "bf16_tma_regb_128x64_k64",  kSpecTmaRegB_128x64_K64,  40984, 1, 8, 1, kMaxT, 0.92, 0.91, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_128x128_K64, "bf16_tma_regb_128x128_k64", kSpecTmaRegB_128x128_K64, 49176, 1, 8, 1, kMaxT, 0.91, 0.92, 1.1),
    // Persistent TMA (ZERO SPILL!)
    make_kernel_descriptor(kBf16PersistTma_64x128_K64,  "bf16_persist_tma_64x128_k64",  kSpecPersistTma_64x128_K64,  49184, 1, 8, 1, kMaxT, 0.92, 0.92, 1.1),
    make_kernel_descriptor(kBf16PersistTma_128x128_K64, "bf16_persist_tma_128x128_k64", kSpecPersistTma_128x128_K64, 98352, 1, 8, 1, kMaxT, 0.93, 0.95, 1.1),
});

// BF16 SwiGLU specialist pool (covering T=1 GEMV, T=2..4 SIMT,
// narrow/mid Sliced-K, universal align_k=1 CpAsync, and occ=2 / peak-compute paired TMA).
inline constexpr auto kBf16SwiGluDescriptors = std::to_array<sm12x::KernelDescriptor>({
    make_kernel_descriptor(kBf16Tma_128x64_K128,    "bf16_swiglu_tma_128x64_k128",    kSpecTma_128x64_K128,    98336, 128, 128, 1, kMaxT, 0.92, 0.91, 1.1),
    make_kernel_descriptor(kBf16Tma_64x80_K64,      "bf16_swiglu_tma_64x80_k64",      kSpecTma_64x80_K64,      36896, 64, 8,   1, kMaxT, 0.90, 0.86, 1.1),
    make_kernel_descriptor(kBf16Tma_64x96_K64,      "bf16_swiglu_tma_64x96_k64",      kSpecTma_64x96_K64,      40992, 64, 8,   1, kMaxT, 0.90, 0.87, 1.1),
    make_kernel_descriptor(kBf16Tma_64x64_K64_S2,   "bf16_swiglu_tma_64x64_k64_s2",   kSpecTma_64x64_K64_S2,   32800, 64, 8,   1, kMaxT, 0.93, 0.88, 1.1),
    make_kernel_descriptor(kBf16Tma_64x32_K64,      "bf16_swiglu_tma_64x32_k64",      kSpecTma_64x32_K64,      36912, 64, 8,   1, kMaxT, 0.90, 0.78, 1.1),
    make_kernel_descriptor(kBf16CpAsync_32x64_K256, "bf16_swiglu_cpasync_32x64_k256", kSpecCpAsync_32x64_K256, 98304, 32, 256, 1, kMaxT, 0.92, 0.78, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_128x64_K64,  "bf16_swiglu_tma_regb_128x64_k64",  kSpecTmaRegB_128x64_K64,  40984, 128, 8, 1, kMaxT, 0.92, 0.91, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_128x128_K64, "bf16_swiglu_tma_regb_128x128_k64", kSpecTmaRegB_128x128_K64, 49176, 128, 8, 1, kMaxT, 0.91, 0.92, 1.1),
    make_kernel_descriptor(kBf16Gemv_R2_KW4_V8,    "bf16_swiglu_gemv_r2_kw4_v8",    kSpecGemv_R2_KW4_V8,    0,     2, 8, 1, 1,     0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Gemv_R16_RPW4_KW1, "bf16_swiglu_gemv_r16_rpw4_kw1", kSpecGemv_R16_RPW4_KW1, 0,     2, 8, 1, 1,     0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R4_T4_KW2,    "bf16_swiglu_simt_r4_t4_kw2",    kSpecSimt_R4_T4_KW2,    0,     2, 8, 2, 4,     0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Sliced_16x8_KW8,   "bf16_swiglu_sliced_16x8_kw8",   kSpecSliced_16x8_KW8,   49152, 2, 8, 1, kMaxT, 0.92, 0.58, 0.8),
    make_kernel_descriptor(kBf16Sliced_32x16_KW4,  "bf16_swiglu_sliced_32x16_kw4",  kSpecSliced_32x16_KW4,  49152, 2, 8, 1, kMaxT, 0.93, 0.65, 0.8),
    make_kernel_descriptor(kBf16CpAsync_32x16_K64, "bf16_swiglu_cpasync_32x16_k64", kSpecCpAsync_32x16_K64, 18432, 32, 1, 1, kMaxT, 0.82, 0.60, 1.0),
    make_kernel_descriptor(kBf16Tma_64x128_K64,    "bf16_swiglu_tma_64x128_k64",    kSpecTma_64x128_K64,    49184, 64, 8, 1, kMaxT, 0.93, 0.92, 1.1),
    make_kernel_descriptor(kBf16Tma_128x128_K64,   "bf16_swiglu_tma_128x128_k64",   kSpecTma_128x128_K64,   98352, 128, 8, 1, kMaxT, 0.93, 0.95, 1.2),
});

OccLadder probe_bf16_swiglu_descriptor(const sm12x::KernelDescriptor& d) {
    alignas(256) static const std::uint8_t kDummy[512]{};
    const auto* dummy_bf16 = reinterpret_cast<const __nv_bfloat16*>(kDummy);
    auto* dummy_out        = const_cast<__nv_bfloat16*>(dummy_bf16);
    auto* dummy_f32        = const_cast<float*>(reinterpret_cast<const float*>(kDummy));

    const auto& hw = common::target_chip_profile();
    OccLadder out;
    const int m = common::round_up(256, std::lcm(d.bm, std::max<int>(2, d.align_m)));
    const bool gemv = d.archetype == KernelArchetype::Gemv || d.archetype == KernelArchetype::Simt;
    if (gemv) out.k_tile = d.bk;
    auto probe = [&](int k, bool partial_k) {
        for (bool full : {true, false}) {
            if (!full && d.bn == 1) { continue; }
            const int n = std::clamp(full ? d.bn : std::max(1, d.bn - 1), d.min_tokens, d.max_tokens);
            for (auto sk : {common::SplitKMode::None, common::SplitKMode::Uniform,
                            common::SplitKMode::TailWave}) {
                if (sk != common::SplitKMode::None && !(static_cast<int>(sk) & static_cast<int>(d.split_k_cap))) {
                    continue;
                }
                common::SplitKPlan split{};
                if (sk == common::SplitKMode::Uniform) { split = {sk, 2}; }
                if (sk == common::SplitKMode::TailWave) { split = {sk, 1, m / d.bm - 1, 1, 2}; }
                const auto sched = make_runtime_schedule(m, n, k, d.bm, d.bn, d.bk, {}, split);
                for (auto ep : {common::EpilogueMask::Pure, common::EpilogueMask::Bias}) {
                    HwOccInfo info{};
                    OccProbeScope scope(&info);
                    Bf16LaunchArgs a{
                        .x              = dummy_bf16,
                        .w              = dummy_bf16,
                        .out            = dummy_out,
                        .bias           = (ep == common::EpilogueMask::Bias) ? dummy_bf16 : nullptr,
                        .split_partials = (sk != common::SplitKMode::None) ? dummy_f32 : nullptr,
                        .m              = m,
                        .n              = n,
                        .k              = k,
                        .sched          = sched,
                        .sm_count       = hw.sm_count,
                    };
                    const float clamp = (ep == common::EpilogueMask::Bias) ? 1.0F : 0.0F;
                    (void)(dispatch_bf16_swiglu_small(d.id, a, clamp) ||
                           dispatch_bf16_swiglu_tma_a(d.id, a, clamp) ||
                           dispatch_bf16_swiglu_tma_b(d.id, a, clamp));
                    if (!info.probed) {
                        throw std::runtime_error(std::string("no swiglu occupancy for ") + d.name);
                    }
                    const Variant v{full, sk, ep, false, false, partial_k};
                    out.steps.push_back({v, d.max_k, info.max_blocks_per_sm, 0, info.dynamic_smem});
                }
            }
        }
    };
    probe(gemv ? d.bk : std::min(common::round_up(std::max<int>(1024, d.min_k), d.align_k), d.max_k),
          false);
    if (gemv && d.align_k < d.bk) probe(d.bk + d.align_k, true);
    return out;
}

template <std::size_t I>
struct Bf16SwiGluSpec {
    static constexpr auto& desc = kBf16SwiGluDescriptors[I];
    static constexpr auto meta  = [] {
        auto m          = detail::kernel_meta(QType::BF16, desc, 0, 0);
        m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
        return m;
    }();
    static constexpr auto name = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept { return desc.smem_bytes; }

    static OccLadder probe_occ_variants() { return probe_bf16_swiglu_descriptor(desc); }

    static void launch(const sm12x::LaunchParams& a) {
        sm12x::detail::launch_swiglu(desc, a);
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_bf16_descriptors() noexcept {
    return kDefaultBf16Descriptors;
}

} // namespace ninfer::ops::sm12x::bf16

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_bf16_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{
            make_kernel_entry<detail::DescriptorSpec<QType::BF16, bf16::kDefaultBf16Descriptors, I>>()...};
    }(std::make_index_sequence<bf16::kDefaultBf16Descriptors.size()>{});
    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<bf16::Bf16SwiGluSpec<I>>()...};
    }(std::make_index_sequence<bf16::kBf16SwiGluDescriptors.size()>{});
    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, bf16::kDefaultBf16Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            table[i].id = bf16::kDefaultBf16Descriptors[i].id;
        }
        return table;
    }();
    static constexpr DtypeLinearModule module{linear_entries, swiglu_entries, priors};
    return module;
}
} // namespace ninfer::ops::sm12x
