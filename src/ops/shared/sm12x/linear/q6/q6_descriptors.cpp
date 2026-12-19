#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/q6/q6_module_internal.h"
#include "shared/sm12x/linear/q6/q6_pool.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::sm12x::q6 {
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
                              std::int32_t warps = 4, bool raster = false) {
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
        .warps_per_cta     = warps,
        .supports_raster   = raster,
    };
}

constexpr std::array kDefaultQ6Descriptors = std::to_array<KernelDescriptor>({
    // Direct zero-SMEM register-reusing SIMT & Staged SIMT (8 kernels, T=1..16)
    mk(kQ6Simt_R8_T4,      "q6_simt_r8_t4",      KernelArchetype::Simt, 8, 4, 1024, 1, 1, 16384, 1, 128, 2,  8, 0.90, 0.05, 0.6, SplitKCapability::None, 4, false),
    mk(kQ6Direct_R1_T1_W4, "q6_direct_r1_t1_w4", KernelArchetype::Gemv, 1, 1, 1024, 4, 8,     0, 1, 128, 1,  1, 0.92, 0.01, 0.5, SplitKCapability::None, 4, false),
    mk(kQ6Direct_R2_T1_W4, "q6_direct_r2_t1_w4", KernelArchetype::Gemv, 2, 1, 1024, 4, 8,     0, 1, 128, 1,  1, 0.93, 0.01, 0.5, SplitKCapability::None, 4, false),
    mk(kQ6Direct_R2_T2_W4, "q6_direct_r2_t2_w4", KernelArchetype::Simt, 2, 2, 1024, 4, 8,     0, 1, 128, 2,  4, 0.92, 0.04, 0.6, SplitKCapability::None, 4, false),
    mk(kQ6Direct_R4_T2_W4, "q6_direct_r4_t2_w4", KernelArchetype::Simt, 4, 2, 1024, 4, 6,     0, 1, 128, 2,  4, 0.95, 0.05, 1.1, SplitKCapability::None, 4, false),
    mk(kQ6Direct_R4_T4_W4, "q6_direct_r4_t4_w4", KernelArchetype::Simt, 4, 4, 1024, 4, 4,     0, 1, 128, 2,  8, 0.92, 0.08, 0.6, SplitKCapability::None, 4, false),
    mk(kQ6Direct_R4_T1_W4, "q6_direct_r4_t1_w4", KernelArchetype::Gemv, 4, 1, 1024, 4, 6,     0, 1, 128, 1,  1, 0.94, 0.01, 0.5, SplitKCapability::None, 4, false),
    mk(kQ6Direct_R4_T8_W4, "q6_direct_r4_t8_w4", KernelArchetype::Simt, 4, 8, 1024, 4, 4,     0, 1, 128, 4, 16, 0.90, 0.14, 0.6, SplitKCapability::None, 4, false),

    // Sliced-K MMA (10 kernels, T=1..inf, align_m=1, align_k=128)
    mk(kQ6Sliced_16x8_W4,     "q6_sliced_16x8_w4",     KernelArchetype::SlicedKMma, 16,  8, 256, 4, 2, 16384, 1, 128,  1, kMaxT, 0.91, 0.56, 0.70, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_16x16_W4,    "q6_sliced_16x16_w4",    KernelArchetype::SlicedKMma, 16, 16, 256, 4, 4, 24576, 1, 128,  9, kMaxT, 0.74, 0.30, 0.90, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_16x24_W4,    "q6_sliced_16x24_w4",    KernelArchetype::SlicedKMma, 16, 24, 256, 4, 3, 32768, 1, 128,  1, kMaxT, 0.92, 0.68, 0.80, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_16x32_W4,    "q6_sliced_16x32_w4",    KernelArchetype::SlicedKMma, 16, 32, 256, 4, 2, 40960, 1, 128,  1, kMaxT, 0.92, 0.72, 0.90, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_32x16_W4,    "q6_sliced_32x16_w4",    KernelArchetype::SlicedKMma, 32, 16, 256, 4, 3, 29184, 1, 128,  1, kMaxT, 0.92, 0.68, 0.80, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_32x16_W4_S1, "q6_sliced_32x16_w4_s1", KernelArchetype::SlicedKMma, 32, 16, 256, 4, 4, 14592, 1, 128,  9, kMaxT, 0.82, 0.35, 0.85, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_32x24_W4_S1, "q6_sliced_32x24_w4_s1", KernelArchetype::SlicedKMma, 32, 24, 256, 4, 4, 18688, 1, 128, 17, kMaxT, 0.81, 0.42, 0.95, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_32x32_W4_S1, "q6_sliced_32x32_w4_s1", KernelArchetype::SlicedKMma, 32, 32, 256, 4, 3, 24576, 1, 128,  1, kMaxT, 0.92, 0.74, 0.90, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_32x32_W4_S2, "q6_sliced_32x32_w4_s2", KernelArchetype::SlicedKMma, 32, 32, 256, 4, 2, 45568, 1, 128,  1, kMaxT, 0.92, 0.74, 0.90, SplitKCapability::Uniform, 4, false),
    mk(kQ6Sliced_32x64_W2_S1, "q6_sliced_32x64_w2_s1", KernelArchetype::SlicedKMma, 32, 64, 128, 2, 4, 19584, 1, 128, 33, kMaxT, 0.84, 0.52, 0.95, SplitKCapability::Uniform, 2, false),

    // CpAsync MMA (2 universal align_m=1, align_k=128 fallbacks)
    mk(kQ6Mma_32x32_K64,  "q6_mma_32x32_k64",  KernelArchetype::CpAsyncMma, 32,  32, 64, 1, 6, 20480, 1, 128, 1, kMaxT, 0.55, 0.45, 1.50, SplitKCapability::None, 4, true),
    mk(kQ6Mma_64x128_K64, "q6_mma_64x128_k64", KernelArchetype::CpAsyncMma, 64, 128, 64, 1, 2, 48640, 1, 128, 1, kMaxT, 0.92, 0.88, 1.00, SplitKCapability::None, 4, true),

    // TMA Prefetch (15 kernels: runtime-K, dynamic Raster, Uniform + TailWave Split-K, bm=32/64/128)
    mk(kQ6TmaPref_32x32_K128,  "q6_tma_pref_32x32_k128",  KernelArchetype::TmaMma,  32,  32, 128, 1, 3, 29696,  32, 128,  1, kMaxT, 0.93, 0.84, 1.00, SplitKCapability::Both,  4, true),
    mk(kQ6TmaPref_32x40_K128,  "q6_tma_pref_32x40_k128",  KernelArchetype::TmaMma,  32,  40, 128, 1, 2, 33792,  32, 128, 33, kMaxT, 0.84, 0.63, 1.35, SplitKCapability::Both,  5, true),
    mk(kQ6TmaPref_32x48_K128,  "q6_tma_pref_32x48_k128",  KernelArchetype::TmaMma,  32,  48, 128, 1, 2, 37888,  32, 128,  1, kMaxT, 0.93, 0.86, 1.00, SplitKCapability::Both,  6, true),
    mk(kQ6TmaPref_32x56_K128,  "q6_tma_pref_32x56_k128",  KernelArchetype::TmaMma,  32,  56, 128, 1, 2, 41984,  32, 128, 49, kMaxT, 0.85, 0.74, 1.20, SplitKCapability::Both,  7, true),
    mk(kQ6TmaPref_32x64_K64,   "q6_tma_pref_32x64_k64",   KernelArchetype::TmaMma,  32,  64, 128, 1, 3, 25600,  32, 128,  1, kMaxT, 0.93, 0.87, 1.00, SplitKCapability::Both,  4, true),
    mk(kQ6TmaPref_32x128_K64,  "q6_tma_pref_32x128_k64",  KernelArchetype::TmaMma,  32, 128,  64, 1, 2, 39936,  32, 128, 65, kMaxT, 0.70, 0.85, 1.60, SplitKCapability::Both,  8, true),
    mk(kQ6TmaPref_64x32_K128,  "q6_tma_pref_64x32_k128",  KernelArchetype::TmaMma,  64,  32, 128, 1, 2, 41984,  64, 128, 25, kMaxT, 0.81, 0.62, 1.35, SplitKCapability::Both,  8, true),
    mk(kQ6TmaPref_64x40_K128,  "q6_tma_pref_64x40_k128",  KernelArchetype::TmaMma,  64,  40, 128, 1, 2, 46080,  64, 128, 33, kMaxT, 0.86, 0.73, 1.15, SplitKCapability::Both, 10, true),
    mk(kQ6TmaPref_64x48_K128,  "q6_tma_pref_64x48_k128",  KernelArchetype::TmaMma,  64,  48, 128, 1, 2, 50176,  64, 128, 41, kMaxT, 0.82, 0.70, 1.40, SplitKCapability::Both,  6, true),
    mk(kQ6TmaPref_64x56_K128,  "q6_tma_pref_64x56_k128",  KernelArchetype::TmaMma,  64,  56, 128, 1, 2, 39936,  64, 128, 49, kMaxT, 0.80, 0.72, 1.35, SplitKCapability::Both,  7, true),
    mk(kQ6TmaPref_64x64_K128,  "q6_tma_pref_64x64_k128",  KernelArchetype::TmaMma,  64,  64, 128, 1, 2, 41984,  64, 128,  1, kMaxT, 0.94, 0.89, 1.00, SplitKCapability::Both,  8, true),
    mk(kQ6TmaPref_64x96_K64,   "q6_tma_pref_64x96_k64",   KernelArchetype::TmaMma,  64,  96,  64, 1, 2, 37888,  64, 128,  1, kMaxT, 0.94, 0.90, 1.00, SplitKCapability::Both,  8, true),
    mk(kQ6TmaPref_64x128_K64,  "q6_tma_pref_64x128_k64",  KernelArchetype::TmaMma,  64, 128,  64, 1, 2, 46080,  64, 128,  1, kMaxT, 0.94, 0.92, 1.00, SplitKCapability::Both,  8, true),
    mk(kQ6TmaPref_64x256_K64,  "q6_tma_pref_64x256_k64",  KernelArchetype::TmaMma,  64, 256,  64, 1, 2, 46080,  64, 128,  1, kMaxT, 0.95, 0.94, 1.00, SplitKCapability::Both,  8, true),
    mk(kQ6TmaPref_128x128_K64, "q6_tma_pref_128x128_k64", KernelArchetype::TmaMma, 128, 128,  64, 1, 1, 58368, 128, 128, 65, kMaxT, 0.68, 0.80, 1.80, SplitKCapability::Both, 16, true),
});

// Independent curated 8-kernel Q6 SwiGLU specialist pool.
constexpr std::array kQ6SwigluDescriptors = std::to_array<KernelDescriptor>({
    mk(kQ6Direct_R2_T4_W4,    "q6_swiglu_direct_r2_t4_w4",    KernelArchetype::Simt,        2,   4, 1024, 4, 8,     0,  2, 128, 1,     8, 0.92, 0.08, 0.60, SplitKCapability::None, 4, false),
    mk(kQ6Sliced_16x8_W4,     "q6_swiglu_sliced_16x8_w4",     KernelArchetype::SlicedKMma, 16,   8,  256, 4, 5, 16384,  2, 128, 1, kMaxT, 0.91, 0.56, 0.70, SplitKCapability::None, 4, false),
    mk(kQ6Sliced_32x16_W4,    "q6_swiglu_sliced_32x16_w4",    KernelArchetype::SlicedKMma, 32,  16,  256, 4, 3, 29184,  2, 128, 9, kMaxT, 0.92, 0.68, 0.80, SplitKCapability::None, 4, false),
    mk(kQ6TmaPref_32x32_K128, "q6_swiglu_tma_pref_32x32_k128",KernelArchetype::TmaMma,     32,  32,  128, 1, 3, 29696, 32, 128, 1, kMaxT, 0.93, 0.84, 1.00, SplitKCapability::None, 4, true),
    mk(kQ6TmaPref_32x48_K128, "q6_swiglu_tma_pref_32x48_k128",KernelArchetype::TmaMma,     32,  48,  128, 1, 2, 37888, 32, 128, 1, kMaxT, 0.93, 0.86, 1.00, SplitKCapability::None, 6, true),
    mk(kQ6TmaPref_32x64_K64,  "q6_swiglu_tma_pref_32x64_k64", KernelArchetype::TmaMma,     32,  64,  128, 1, 3, 25600, 32, 128, 1, kMaxT, 0.93, 0.87, 1.00, SplitKCapability::None, 4, true),
    mk(kQ6TmaPref_64x64_K128, "q6_swiglu_tma_pref_64x64_k128",KernelArchetype::TmaMma,     64,  64,  128, 1, 2, 41984, 64, 128, 1, kMaxT, 0.94, 0.89, 1.00, SplitKCapability::None, 8, true),
    mk(kQ6TmaPref_64x128_K64, "q6_swiglu_tma_pref_64x128_k64",KernelArchetype::TmaMma,     64, 128,   64, 1, 2, 46080, 64, 128, 1, kMaxT, 0.94, 0.92, 1.00, SplitKCapability::None, 8, true),
});

constexpr common::KernelMeta make_linear_meta(const KernelDescriptor& d) {
    auto m               = sm12x::detail::kernel_meta(QType::Q6_G64_FP16, d, 0, 0);
    m.dynamic_smem_bytes = (d.archetype == KernelArchetype::TmaMma) ? d.smem_bytes : 0;
    return m;
}

constexpr common::KernelMeta make_swiglu_meta(const KernelDescriptor& d) {
    auto m               = sm12x::detail::kernel_meta(QType::Q6_G64_FP16, d, 0, 0);
    m.epilogue_mask      = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
    m.dynamic_smem_bytes = (d.archetype == KernelArchetype::TmaMma) ? d.smem_bytes : 0;
    return m;
}

template <std::size_t I>
struct Q6LinearSpec {
    static constexpr auto& desc = kDefaultQ6Descriptors[I];
    static constexpr auto meta  = make_linear_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return (desc.archetype == KernelArchetype::TmaMma) ? desc.smem_bytes : 0;
    }

    static sm12x::OccLadder probe_occ_variants() {
        switch (desc.archetype) {
        case KernelArchetype::Gemv:
        case KernelArchetype::Simt:
            return probe_q6_small_occ(desc.id);
        case KernelArchetype::SlicedKMma:
            return probe_q6_sliced_occ(desc.id);
        case KernelArchetype::CpAsyncMma:
            return probe_q6_mma_occ(desc.id);
        case KernelArchetype::TmaMma:
        case KernelArchetype::PersistentTmaMma:
            return probe_q6_tma_occ(desc.id);
        }
        throw std::logic_error("Q6 linear occ probe: unsupported archetype");
    }

    static void launch(const sm12x::LaunchParams& a) {
        auto ws_scope    = a.workspace.scope();
        const auto sched = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk,
                                                 a.raster, a.split);
        float* partials  = nullptr;
        if (sched.split_k_mode != common::SplitKMode::None) {
            const std::size_t pbytes =
                split_k_partial_bytes(sched, a.w.n, a.tokens, desc.bm, desc.bn);
            if (pbytes > 0 && a.workspace.remaining_bytes() >= common::align_up<256>(pbytes)) {
                partials = reinterpret_cast<float*>(a.workspace.alloc_bytes(pbytes, 256).data);
            }
        }
        const Q6LaunchArgs args{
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
        const bool ok = dispatch_q6_small(desc.id, args) || dispatch_q6_sliced(desc.id, args) ||
                        dispatch_q6_mma(desc.id, args) || dispatch_q6_tma(desc.id, args);
        if (!ok) {
            throw std::logic_error("Q6 linear dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

template <std::size_t I>
struct Q6SwigluSpec {
    static constexpr auto& desc = kQ6SwigluDescriptors[I];
    static constexpr auto meta  = make_swiglu_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return (desc.archetype == KernelArchetype::TmaMma) ? desc.smem_bytes : 0;
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_q6_swiglu_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        const auto sched = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk,
                                                 a.raster, {});
        const Q6LaunchArgs args{
            .x              = a.x,
            .codes          = static_cast<const std::uint8_t*>(a.w.qdata),
            .high           = static_cast<const std::uint8_t*>(a.w.qhigh),
            .scales         = static_cast<const std::uint8_t*>(a.w.scales),
            .out            = a.output,
            .bias           = a.bias,
            .rows           = a.w.n,
            .k              = a.w.k,
            .padded_k       = a.w.padded_shape[1],
            .tokens         = a.tokens,
            .device_id      = a.exec.device_id(),
            .stream         = cuda_stream_of(a.exec),
            .raster         = a.raster,
            .split_partials = nullptr,
            .sched          = sched,
        };
        if (!dispatch_q6_swiglu(desc.id, args, 0.0F)) {
            throw std::logic_error("Q6 SwiGLU dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_q6_descriptors() noexcept {
    return kDefaultQ6Descriptors;
}

} // namespace ninfer::ops::sm12x::q6

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_q6_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q6::Q6LinearSpec<I>>()...};
    }(std::make_index_sequence<q6::kDefaultQ6Descriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q6::Q6SwigluSpec<I>>()...};
    }(std::make_index_sequence<q6::kQ6SwigluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, q6::kDefaultQ6Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& d     = q6::kDefaultQ6Descriptors[i];
            table[i].id       = d.id;
            table[i].bw_eff   = d.bw_efficiency;
            table[i].comp_eff = d.mma_efficiency;
            table[i].fixed_us = d.fixed_us;
        }
        return table;
    }();

    static constexpr DtypeLinearModule module{linear_entries, swiglu_entries, priors};
    return module;
}
} // namespace ninfer::ops::sm12x
