#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/core/schedule_host.h"
#include "shared/sm12x/linear/q5/q5_module_internal.h"
#include "shared/sm12x/linear/q5/q5_pool.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::sm12x::q5 {
namespace {

using common::ActivationPath;
using common::SplitKCapability;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              std::int32_t bm, std::int32_t bn, std::int32_t bk,
                              std::int32_t k_warps, std::int32_t occ, std::int32_t smem,
                              std::int32_t align_m, std::int32_t align_k, std::int32_t min_t,
                              std::int32_t max_t, double bw, double mma, double fix_us,
                              SplitKCapability sk_cap = SplitKCapability::None,
                              std::int32_t warps_per_cta = 0, bool supports_raster = false,
                              double occ_overlap_alpha = 0.55) {
    return KernelDescriptor{
        .id                = id,
        .name              = name,
        .archetype         = arch,
        .act_path          = ActivationPath::A16,
        .split_k_cap       = sk_cap,
        .bm                = bm,
        .bn                = bn,
        .bk                = bk,
        .k_warps           = k_warps,
        .min_blocks_per_sm = occ,
        .smem_bytes        = smem,
        .align_m           = align_m,
        .align_k           = align_k,
        .min_tokens        = min_t,
        .max_tokens        = max_t,
        .bw_efficiency     = bw,
        .mma_efficiency    = mma,
        .fixed_us          = fix_us,
        .occ_overlap_alpha = occ_overlap_alpha,
        .warps_per_cta     = warps_per_cta,
        .supports_raster   = supports_raster,
    };
}

constexpr std::array kDefaultQ5Descriptors = std::to_array<KernelDescriptor>({
    // Direct SIMT & GEMV (T=1..8, zero SMEM staging, SingleSegTileBind)
    mk(kQ5Direct_R1_T1_W4, "q5_direct_r1_t1_w4", KernelArchetype::Gemv, 1, 1, 1024, 4, 10, 0, 1, 8, 1, 1,  0.92, 0.01, 0.5, SplitKCapability::None, 4),
    mk(kQ5Direct_R1_T2_W4, "q5_direct_r1_t2_w4", KernelArchetype::Simt, 1, 2, 1024, 4, 10, 0, 1, 8, 2, 2,  0.91, 0.04, 0.6, SplitKCapability::None, 4),
    mk(kQ5Direct_R1_T2_W2, "q5_direct_r1_t2_w2", KernelArchetype::Simt, 1, 2, 1024, 2, 16, 0, 1, 8, 2, 2,  0.91, 0.04, 0.6, SplitKCapability::None, 2),
    mk(kQ5Direct_R1_T3_W4, "q5_direct_r1_t3_w4", KernelArchetype::Simt, 1, 3, 1024, 4, 10, 0, 1, 8, 3, 3,  0.91, 0.05, 0.6, SplitKCapability::None, 4),
    mk(kQ5Direct_R1_T3_W2, "q5_direct_r1_t3_w2", KernelArchetype::Simt, 1, 3, 1024, 2, 16, 0, 1, 8, 3, 3,  0.91, 0.05, 0.6, SplitKCapability::None, 2),
    mk(kQ5Direct_R2_T4_W2, "q5_direct_r2_t4_w2", KernelArchetype::Simt, 2, 4, 1024, 2, 4,  0, 1, 8, 2, 8,  0.91, 0.06, 0.6, SplitKCapability::None, 4),
    mk(kQ5Direct_R2_T4_W4, "q5_direct_r2_t4_w4", KernelArchetype::Simt, 2, 4, 1024, 4, 4,  0, 1, 8, 2, 8,  0.91, 0.06, 0.6, SplitKCapability::None, 8),
    mk(kQ5Direct_R2_T1_W4, "q5_direct_r2_t1_w4", KernelArchetype::Gemv, 2, 1, 1024, 4, 8,  0, 1, 8, 1, 1,  0.93, 0.01, 0.5, SplitKCapability::None, 4),
    mk(kQ5Direct_R4_T2_W4, "q5_direct_r4_t2_w4", KernelArchetype::Simt, 4, 2, 1024, 4, 6,  0, 1, 8, 2, 4,  0.92, 0.05, 0.6, SplitKCapability::None, 4),
    mk(kQ5Direct_R4_T4_W4, "q5_direct_r4_t4_w4", KernelArchetype::Simt, 4, 4, 1024, 4, 4,  0, 1, 8, 2, 8,  0.92, 0.08, 0.6, SplitKCapability::None, 4),
    mk(kQ5Direct_R4_T1_W4, "q5_direct_r4_t1_w4", KernelArchetype::Gemv, 4, 1, 1024, 4, 6,  0, 1, 8, 1, 1,  0.94, 0.01, 0.5, SplitKCapability::None, 4),
    mk(kQ5Direct_R4_T8_W4, "q5_direct_r4_t8_w4", KernelArchetype::Simt, 4, 8, 1024, 4, 4,  0, 1, 8, 4, 16, 0.90, 0.14, 0.6, SplitKCapability::None, 4),
    // Sliced-K MMA (I2F-free BF16 unpack, Uniform + TailWave Split-K, dynamic Raster, SingleSegTileBind)
    mk(kQ5Sliced_16x8_W4,     "q5_sliced_16x8_w4",     KernelArchetype::SlicedKMma, 16, 8,  256, 4, 2, 13568, 1, 8, 1, kMaxT, 0.91, 0.56, 0.7, SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_16x16_W2,    "q5_sliced_16x16_w2",    KernelArchetype::SlicedKMma, 16, 16, 128, 2, 2, 10880, 1, 8, 1, kMaxT, 0.91, 0.62, 0.8, SplitKCapability::Both, 2, true),
    mk(kQ5Sliced_16x16_W4,    "q5_sliced_16x16_w4",    KernelArchetype::SlicedKMma, 16, 16, 256, 4, 2, 21760, 1, 8, 1, kMaxT, 0.92, 0.66, 0.8, SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_16x24_W4,    "q5_sliced_16x24_w4",    KernelArchetype::SlicedKMma, 16, 24, 256, 4, 2, 29952, 1, 8, 1, kMaxT, 0.92, 0.68, 0.8, SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_16x32_W4,    "q5_sliced_16x32_w4",    KernelArchetype::SlicedKMma, 16, 32, 256, 4, 2, 38144, 1, 8, 1, kMaxT, 0.92, 0.72, 0.9, SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_32x16_W4,    "q5_sliced_32x16_w4",    KernelArchetype::SlicedKMma, 32, 16, 256, 4, 2, 27136, 1, 8, 1, kMaxT, 0.92, 0.68, 0.8, SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_32x24_W4_PW, "q5_sliced_32x24_w4_pw", KernelArchetype::SlicedKMma, 32, 24, 256, 4, 2, 35328, 1, 8, 17, 24,    0.92, 0.52, 1.0,  SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_32x32_W2,    "q5_sliced_32x32_w2",    KernelArchetype::SlicedKMma, 32, 32, 128, 2, 2, 21760, 1, 8, 1,  kMaxT, 0.92, 0.72, 0.9,  SplitKCapability::Both, 2, true),
    mk(kQ5Sliced_32x32_W4_S1, "q5_sliced_32x32_w4_s1", KernelArchetype::SlicedKMma, 32, 32, 256, 4, 2, 21760, 1, 8, 17, kMaxT, 0.93, 0.62, 0.9,  SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_32x32_W4_S2, "q5_sliced_32x32_w4_s2", KernelArchetype::SlicedKMma, 32, 32, 256, 4, 2, 43520, 1, 8, 1,  kMaxT, 0.92, 0.74, 0.9,  SplitKCapability::Both, 4, true),
    mk(kQ5Sliced_32x64_W2_S1, "q5_sliced_32x64_w2_s1", KernelArchetype::SlicedKMma, 32, 64, 128, 2, 2, 19072, 1, 8, 33, kMaxT, 0.90, 0.58, 1.0,  SplitKCapability::Both, 2, true),
    // CpAsync MMA (universal align_m=1, align_k=8 fallbacks for bm=32 & bm=64)
    mk(kQ5Mma_32x128_K64, "q5_mma_32x128_k64", KernelArchetype::CpAsyncMma, 32, 128, 64, 1, 2, 39680, 1, 8, 1, kMaxT, 0.85, 0.78, 1.4, SplitKCapability::None, 8, true),
    mk(kQ5Mma_64x128_K64, "q5_mma_64x128_k64", KernelArchetype::CpAsyncMma, 64, 128, 64, 1, 2, 47616, 1, 8, 1, kMaxT, 0.92, 0.87, 1.0, SplitKCapability::None, 4, true),
    // Native SM12x TMA Prefetch MMA (2D TMA codes+high + 2-stage cp.async scales,
    // BF16x2 decode, align_k=128, bk=128, dynamic Raster + Uniform & TailWave Split-K + SingleSeg)
    mk(kQ5TmaPref_32x32_K64,  "q5_tma_pref_32x32_k64",  KernelArchetype::TmaMma, 32,  32,  128, 1, 4, 18432, 32,  128, 1,  48,    0.82, 0.65, 1.4, SplitKCapability::Both, 4,  true),
    mk(kQ5TmaPref_32x48_K64,  "q5_tma_pref_32x48_k64",  KernelArchetype::TmaMma, 32,  48,  128, 1, 4, 22528, 32,  128, 1,  96,    0.94, 0.84, 1.0, SplitKCapability::Both, 6,  true),
    mk(kQ5TmaPref_32x64_K64,  "q5_tma_pref_32x64_k64",  KernelArchetype::TmaMma, 32,  64,  128, 1, 3, 26624, 32,  128, 1,  64,    0.96, 0.88, 1.0, SplitKCapability::Both, 4,  true),
    mk(kQ5TmaPref_32x128_K64, "q5_tma_pref_32x128_k64", KernelArchetype::TmaMma, 32,  128, 128, 1, 2, 43008, 32,  128, 65, kMaxT, 0.88, 0.82, 1.4, SplitKCapability::Both, 8,  true, 0.25),
    mk(kQ5TmaPref_64x32_K64,  "q5_tma_pref_64x32_k64",  KernelArchetype::TmaMma, 64,  32,  128, 1, 3, 27648, 64,  128, 17, 40,    0.92, 0.72, 1.2, SplitKCapability::Both, 4,  true),
    mk(kQ5TmaPref_64x48_K64,  "q5_tma_pref_64x48_k64",  KernelArchetype::TmaMma, 64,  48,  128, 1, 3, 31744, 64,  128, 33, 56,    0.90, 0.82, 2.2, SplitKCapability::Both, 6,  true),
    mk(kQ5TmaPref_64x64_K128, "q5_tma_pref_64x64_k128", KernelArchetype::TmaMma, 64,  64,  128, 1, 2, 44032, 64,  128, 1,  kMaxT, 0.94, 0.89, 1.0, SplitKCapability::Both, 8,  true),
    mk(kQ5TmaPref_64x96_K64,  "q5_tma_pref_64x96_k64",  KernelArchetype::TmaMma, 64,  96,  128, 1, 2, 44032, 64,  128, 1,  kMaxT, 0.95, 0.92, 1.0, SplitKCapability::Both, 8,  true),
    mk(kQ5TmaPref_64x128_K64, "q5_tma_pref_64x128_k64", KernelArchetype::TmaMma, 64,  128, 128, 1, 2, 48128, 64,  128, 1,  kMaxT, 0.96, 0.94, 1.0, SplitKCapability::Both, 8,  true),
    mk(kQ5TmaPref_64x256_K64, "q5_tma_pref_64x256_k64", KernelArchetype::TmaMma, 64,  256, 128, 1, 2, 48128, 64,  128, 1,  kMaxT, 0.96, 0.95, 1.0, SplitKCapability::Both, 8,  true),
    mk(kQ5TmaPref_128x96_K64, "q5_tma_pref_128x96_k64", KernelArchetype::TmaMma, 128, 96,  128, 1, 2, 43008, 128, 128, 1,  kMaxT, 0.95, 0.92, 1.0, SplitKCapability::Both, 8,  true),
});

// Independent curated 8-kernel Q5_G64_FP16 SwiGLU specialist pool.
constexpr std::array kQ5SwigluDescriptors = std::to_array<KernelDescriptor>({
    mk(kQ5Direct_R4_T1_W4,    "q5_swiglu_direct_r4_t1_w4", KernelArchetype::Gemv,       4,  1,   1024, 4, 6, 0,     2,  8,   1,  1,     0.94, 0.01, 0.5, SplitKCapability::None, 4, false),
    mk(kQ5Direct_R4_T2_W4,    "q5_swiglu_direct_r4_t2_w4", KernelArchetype::Simt,       4,  2,   1024, 4, 6, 0,     2,  8,   2,  2,     0.93, 0.05, 0.6, SplitKCapability::None, 4, false),
    mk(kQ5Direct_R4_T4_W4,    "q5_swiglu_direct_r4_t4_w4", KernelArchetype::Simt,       4,  4,   1024, 4, 4, 0,     2,  8,   3,  4,     0.92, 0.08, 0.6, SplitKCapability::None, 4, false),
    mk(kQ5Sliced_32x16_W4,    "q5_swiglu_sliced_32x16_w4", KernelArchetype::SlicedKMma, 32, 16,  256,  4, 2, 27136, 2,  8,   1,  kMaxT, 0.92, 0.68, 0.8, SplitKCapability::None, 4, true),
    mk(kQ5Sliced_32x32_W2,    "q5_swiglu_sliced_32x32_w2", KernelArchetype::SlicedKMma, 32, 32,  128,  2, 2, 21760, 2,  8,   1,  kMaxT, 0.92, 0.72, 0.9, SplitKCapability::None, 2, true),
    mk(kQ5TmaPref_32x48_K64,  "q5_swiglu_tma_32x48_k128",  KernelArchetype::TmaMma,     32, 48,  128,  1, 2, 38912, 32, 128, 33, 48,    0.94, 0.86, 1.0, SplitKCapability::None, 6, true),
    mk(kQ5TmaPref_32x64_K64,  "q5_swiglu_tma_32x64_k128",  KernelArchetype::TmaMma,     32, 64,  128,  1, 2, 47104, 32, 128, 49, 128,   0.96, 0.89, 1.0, SplitKCapability::None, 4, true),
    mk(kQ5TmaPref_64x128_K64, "q5_swiglu_tma_64x128_k64",  KernelArchetype::TmaMma,     64, 128, 128,  1, 2, 48128, 64, 128, 65, kMaxT, 0.96, 0.94, 1.0, SplitKCapability::None, 8, true),
});

sm12x::OccLadder probe_q5_linear_occ(std::uint32_t id) {
    if (id <= kQ5Direct_R4_T1_W4) { return probe_q5_small_occ(id); }
    if (id <= kQ5Sliced_32x64_W2_S1) { return probe_q5_sliced_occ(id); }
    if (id <= kQ5Mma_64x128_K64) { return probe_q5_mma_occ(id); }
    return probe_q5_tma_occ(id);
}

template <std::size_t I>
struct Q5LinearSpec {
    static constexpr auto& desc = kDefaultQ5Descriptors[I];
    static constexpr auto meta  = sm12x::detail::kernel_meta(QType::Q5_G64_FP16, desc, 0, 0);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return (desc.archetype == KernelArchetype::TmaMma) ? desc.smem_bytes : 0;
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_q5_linear_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        auto ws_scope    = a.workspace.scope();
        const auto sched = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk,
                                                 a.raster, a.split);
        float* partials  = nullptr;
        if (sched.split_k_mode != common::SplitKMode::None) {
            const std::size_t pbytes =
                split_k_partial_bytes(sched, a.w.n, a.tokens, desc.bm, desc.bn);
            if (pbytes > 0) {
                partials = reinterpret_cast<float*>(a.workspace.alloc_bytes(pbytes, 256).data);
            }
        }
        const Q5LaunchArgs args{
            .x              = a.x,
            .codes          = static_cast<const std::uint8_t*>(a.w.qdata),
            .high           = static_cast<const std::uint8_t*>(a.w.qhigh),
            .scales         = static_cast<const std::uint8_t*>(a.w.scales),
            .out            = a.output,
            .split          = a.segments,
            .is_split       = a.segments.count != 0,
            .bias           = a.bias,
            .residual       = a.residual,
            .residual_ld    = a.residual_ld,
            .rows           = a.w.n,
            .k              = a.w.k,
            .padded_k       = a.w.padded_shape[1],
            .tokens         = a.tokens,
            .device_id      = a.exec.device_id(),
            .stream         = cuda_stream_of(a.exec),
            .raster         = a.raster,
            .split_partials = partials,
            .sched          = sched,
        };
        const bool ok = dispatch_q5_small(desc.id, args) || dispatch_q5_sliced(desc.id, args) ||
                        dispatch_q5_mma(desc.id, args) || dispatch_q5_tma(desc.id, args);
        if (!ok) {
            throw std::logic_error("Q5 linear dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

constexpr common::KernelMeta make_swiglu_meta(const KernelDescriptor& d) {
    auto m          = sm12x::detail::kernel_meta(QType::Q5_G64_FP16, d, 0, 0);
    m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
    return m;
}

template <std::size_t I>
struct Q5SwigluSpec {
    static constexpr auto& desc = kQ5SwigluDescriptors[I];
    static constexpr auto meta  = make_swiglu_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return (desc.archetype == KernelArchetype::TmaMma) ? desc.smem_bytes : 0;
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_q5_swiglu_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        const auto sched = make_runtime_schedule(a.w.n / 2, a.tokens, a.w.k, desc.bm / 2, desc.bn,
                                                 desc.bk, a.raster, {});
        const Q5LaunchArgs args{
            .x         = a.x,
            .codes     = static_cast<const std::uint8_t*>(a.w.qdata),
            .high      = static_cast<const std::uint8_t*>(a.w.qhigh),
            .scales    = static_cast<const std::uint8_t*>(a.w.scales),
            .out       = a.output,
            .bias      = a.bias,
            .rows      = a.w.n,
            .k         = a.w.k,
            .padded_k  = a.w.padded_shape[1],
            .tokens    = a.tokens,
            .device_id = a.exec.device_id(),
            .stream    = cuda_stream_of(a.exec),
            .raster    = a.raster,
            .sched     = sched,
        };
        if (!dispatch_q5_swiglu(desc.id, args, 0.0F)) {
            throw std::logic_error("Q5 SwiGLU dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_q5_descriptors() noexcept {
    return kDefaultQ5Descriptors;
}

} // namespace ninfer::ops::sm12x::q5

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_q5_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q5::Q5LinearSpec<I>>()...};
    }(std::make_index_sequence<q5::kDefaultQ5Descriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q5::Q5SwigluSpec<I>>()...};
    }(std::make_index_sequence<q5::kQ5SwigluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, q5::kDefaultQ5Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& d     = q5::kDefaultQ5Descriptors[i];
            table[i].id       = d.id;
            table[i].bw_eff   = d.bw_efficiency;
            table[i].comp_eff = d.mma_efficiency;
            table[i].deq_eff  = 0.70;
            table[i].fixed_us = d.fixed_us;
        }
        return table;
    }();

    static constexpr DtypeLinearModule module{linear_entries, swiglu_entries, priors};
    return module;
}
} // namespace ninfer::ops::sm12x
