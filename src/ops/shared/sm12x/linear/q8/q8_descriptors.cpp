#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/q8/q8_module_internal.h"
#include "shared/sm12x/linear/q8/q8_pool.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::sm12x::q8 {
namespace {

using common::ActivationPath;
using common::SplitKCapability;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              std::int32_t bm, std::int32_t bn, std::int32_t bk,
                              std::int32_t k_warps, std::int32_t warps_per_cta, std::int32_t occ,
                              std::int32_t smem, std::int32_t m_align, std::int32_t k_align,
                              std::int32_t min_k, std::int32_t min_t, std::int32_t max_t,
                              double eta_bw, double eta_tc, double overhead_us,
                              SplitKCapability sk_cap = SplitKCapability::None,
                              double occ_alpha = 0.55, double cta_lat = 0.0) {
    const bool raster =
        (arch == KernelArchetype::TmaMma || arch == KernelArchetype::PersistentTmaMma);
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
        .align_m           = m_align,
        .align_k           = k_align,
        .min_k             = min_k,
        .min_tokens        = min_t,
        .max_tokens        = max_t,
        .bw_efficiency     = eta_bw,
        .mma_efficiency    = eta_tc,
        .fixed_us          = overhead_us,
        .occ_overlap_alpha = occ_alpha,
        .warps_per_cta     = warps_per_cta,
        .cta_lat_ns_per_k  = cta_lat,
        .supports_raster   = raster,
    };
}

constexpr std::array kDefaultQ8Descriptors = std::to_array<KernelDescriptor>({
    // GEMV (T=1)
    mk(kQ8Gemv_R4_W2, "q8_gemv_r4_w2", KernelArchetype::Gemv, 4, 1, 256, 2, 8,  6, 0, 1, 8, 0, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ8Gemv_R4_W4, "q8_gemv_r4_w4", KernelArchetype::Gemv, 4, 1, 256, 4, 16, 3, 0, 1, 8, 0, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ8Gemv_R8_W1, "q8_gemv_r8_w1", KernelArchetype::Gemv, 8, 1, 256, 1, 8,  6, 0, 1, 8, 0, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ8Gemv_R2_W8, "q8_gemv_r2_w8", KernelArchetype::Gemv, 2, 1, 256, 8, 16, 3, 0, 1, 8, 0, 1, 1, 0.90, 0.01, 0.5),
    // SIMT (T=2..8)
    mk(kQ8Simt_R4_T2_W2, "q8_simt_r4_t2_w2", KernelArchetype::Simt, 4, 2, 512,  2, 8, 4, 8704,  1, 8, 0, 2, 4, 0.90, 0.04, 0.6),
    mk(kQ8Simt_R4_T4_W2, "q8_simt_r4_t4_w2", KernelArchetype::Simt, 4, 4, 512,  2, 8, 2, 8704,  1, 8, 0, 2, 8, 0.90, 0.05, 0.6),
    mk(kQ8Simt_R8_T4_W1, "q8_simt_r8_t4_w1", KernelArchetype::Simt, 8, 4, 1024, 1, 8, 2, 17408, 1, 8, 0, 2, 8, 0.90, 0.05, 0.6),
    // Sliced-K & Grouped Sliced-K MMA (T=1..inf; 3026 min_t=17 prevents T<=16 bloat; 3030 fills T=40)
    mk(kQ8Sliced_T8_KW4,   "q8_sliced_t8_kw4",   KernelArchetype::SlicedKMma, 16, 8,  256,  4,  4,  6, 8448,  1, 8, 0, 1,  kMaxT, 0.91,  0.55, 0.7),
    mk(kQ8Sliced_T8_KW8,   "q8_sliced_t8_kw8",   KernelArchetype::SlicedKMma, 16, 8,  512,  8,  8,  2, 33792, 1, 8, 0, 1,  kMaxT, 0.92,  0.58, 0.7),
    mk(kQ8Sliced_T8_KW16,  "q8_sliced_t8_kw16",  KernelArchetype::SlicedKMma, 16, 8,  1024, 16, 16, 1, 33792, 1, 8, 0, 1,  kMaxT, 0.92,  0.58, 0.7),
    mk(kQ8Sliced_T16_KW4,  "q8_sliced_t16_kw4",  KernelArchetype::SlicedKMma, 16, 16, 256,  4,  4,  3, 25088, 1, 8, 0, 2,  kMaxT, 0.92,  0.64, 0.8),
    mk(kQ8Sliced_T16_KW8,  "q8_sliced_t16_kw8",  KernelArchetype::SlicedKMma, 16, 16, 512,  8,  8,  2, 50176, 1, 8, 0, 2,  kMaxT, 0.93,  0.66, 0.8),
    mk(kQ8Sliced_T24_KW4,  "q8_sliced_t24_kw4",  KernelArchetype::SlicedKMma, 16, 24, 256,  4,  4,  4, 16640, 1, 8, 0, 17, kMaxT, 0.92,  0.68, 0.8),
    mk(kQ8Sliced_T32_KW4,  "q8_sliced_t32_kw4",  KernelArchetype::SlicedKMma, 16, 32, 256,  4,  4,  2, 41472, 1, 8, 0, 17, kMaxT, 0.92,  0.72, 0.9),
    // Keep warps_per_cta=4 on 3029 in v1 descriptor to match legacy rtx5090/pools.h calibration
    // (Q8LinearSpec::meta overrides warps_per_cta=8 for v2).
    mk(kQ8Sliced_T32_KW8,  "q8_sliced_t32_kw8",  KernelArchetype::SlicedKMma, 16, 32, 512,  8,  4,  2, 41472, 1, 8, 0, 17, kMaxT, 0.93,  0.74, 0.9),
    mk(kQ8Sliced_T40_KW4,  "q8_sliced_t40_kw4",  KernelArchetype::SlicedKMma, 16, 40, 256,  4,  4,  2, 49664, 1, 8, 0, 33, 40,    0.99,  0.95, 1.1, SplitKCapability::None, 0.55, 2.30),
    mk(kQ8Grouped_T16_KW2, "q8_grouped_t16_kw2", KernelArchetype::SlicedKMma, 16, 16, 128,  2,  4,  6, 20480, 1, 8, 0, 1,  kMaxT, 0.91,  0.62, 0.8),
    mk(kQ8Grouped_T32_KW2, "q8_grouped_t32_kw2", KernelArchetype::SlicedKMma, 16, 32, 128,  2,  4,  5, 18432, 1, 8, 0, 17, kMaxT, 0.91,  0.70, 0.9),
    // CpAsync MMA (universal fallback + padded-K)
    mk(kQ8Mma_Fallback_Pred, "q8_mma_fallback_pred", KernelArchetype::CpAsyncMma, 32, 32,  64,  1, 4, 6, 15360, 1, 8, 0, 1, kMaxT, 0.82, 0.62, 1.0),
    mk(kQ8Mma_32x32_K128,    "q8_mma_32x32_k128",    KernelArchetype::CpAsyncMma, 32, 32,  128, 1, 4, 3, 29184, 1, 8, 0, 1, kMaxT, 0.88, 0.72, 1.0),
    mk(kQ8Mma_64x128_K64,    "q8_mma_64x128_k64",    KernelArchetype::CpAsyncMma, 64, 128, 64,  1, 8, 2, 46080, 1, 8, 0, 1, kMaxT, 0.90, 0.84, 1.0),
    // TMA MMA (padding-free, K % (2*BK) == 0, rows % BM == 0)
    mk(kQ8Tma_32x64_K128, "q8_tma_32x64_k128", KernelArchetype::TmaMma, 32,  64,  128, 1, 8, 2, 50176, 32,  256, 256, 1,  kMaxT, 0.92,  0.82, 1.0),
    mk(kQ8Tma_64x32_K64,  "q8_tma_64x32_k64",  KernelArchetype::TmaMma, 64,  32,  64,  1, 4, 3, 25600, 64,  128, 128, 33, kMaxT, 0.945, 0.86, 0.9),
    mk(kQ8Tma_64x64_K64,  "q8_tma_64x64_k64",  KernelArchetype::TmaMma, 64,  64,  64,  1, 4, 2, 33792, 64,  128, 128, 1, kMaxT, 0.93, 0.84, 1.0),
    mk(kQ8Tma_64x64_K128, "q8_tma_64x64_k128", KernelArchetype::TmaMma, 64,  64,  128, 1, 4, 1, 66560, 64,  256, 256, 1, kMaxT, 0.93, 0.86, 1.0),
    mk(kQ8Tma_64x96_K64,  "q8_tma_64x96_k64",  KernelArchetype::TmaMma, 64,  96,  64,  1, 6, 2, 41984, 64,  128, 128, 1, kMaxT, 0.93, 0.86, 1.0),
    mk(kQ8Tma_64x128_K64, "q8_tma_64x128_k64", KernelArchetype::TmaMma, 64,  128, 64,  1, 8, 2, 50176, 64,  128, 128, 1, kMaxT, 0.94, 0.89, 1.0),
    mk(kQ8Tma_128x64_K64, "q8_tma_128x64_k64", KernelArchetype::TmaMma, 128, 64,  64,  1, 8, 2, 50176, 128, 128, 128, 1, kMaxT, 0.93, 0.87, 1.0),
    // TMA K32 & TMA Prefetch (Uniform + TailWave Split-K, dynamic Raster, _G2 preserved)
    mk(kQ8TmaK32_128x128_R8_Bias, "q8_tma_k32_128x128_r8_bias", KernelArchetype::TmaMma, 128, 128, 32, 1, 8, 2, 46080, 128, 32,  96,  1, kMaxT, 0.94, 0.94, 1.0, SplitKCapability::Both),
    mk(kQ8TmaK32Pref_128x128_R8,  "q8_tma_k32_pref_128x128_r8", KernelArchetype::TmaMma, 128, 128, 32, 1, 8, 2, 50176, 128, 128, 256, 1, kMaxT, 0.95, 0.95, 1.0, SplitKCapability::Both),
    mk(kQ8TmaPref_64x128_K64_G2,  "q8_tma_pref_64x128_k64_g2",  KernelArchetype::TmaMma, 64,  128, 64, 1, 8, 1, 58368, 64,  256, 256, 1, kMaxT, 0.94, 0.91, 1.0, SplitKCapability::Both),
    mk(kQ8TmaPref_32x64_K64,      "q8_tma_pref_32x64_k64",      KernelArchetype::TmaMma, 32,  64,  64, 1, 4, 3, 25600, 32,  128, 256, 1, kMaxT, 0.92, 0.86, 1.0, SplitKCapability::Both),
    mk(kQ8TmaPref_64x96_K64_G2,   "q8_tma_pref_64x96_k64_g2",   KernelArchetype::TmaMma, 64,  96,  64, 1, 4, 2, 50176, 64,  256, 256, 1, kMaxT, 0.95, 0.91, 1.0, SplitKCapability::Both),
    mk(kQ8TmaPref_64x128_K64,     "q8_tma_pref_64x128_k64",     KernelArchetype::TmaMma, 64,  128, 64, 1, 8, 2, 50176, 64,  128, 256, 1, kMaxT, 0.95, 0.93, 1.0, SplitKCapability::Both),
    mk(kQ8TmaPref_32x128_K64,     "q8_tma_pref_32x128_k64",     KernelArchetype::TmaMma, 32,  128, 64, 1, 8, 2, 41984, 32,  128, 256, 129, kMaxT, 0.99, 0.90, 2.40, SplitKCapability::Both, 0.40),
});

// Independent curated 8-kernel Q8 SwiGLU pool (3053 & 3056 also instantiate PacketOutput).
constexpr std::array kQ8SwigluDescriptors = std::to_array<KernelDescriptor>({
    mk(kQ8Sliced_T8_KW8,      "q8_swiglu_sliced_t8_kw8",       KernelArchetype::SlicedKMma, 16, 8,   512, 8, 8, 2, 33792, 16, 8,   0,   1,  8,     0.95, 0.60, 0.7),
    mk(kQ8Sliced_T16_KW4,     "q8_swiglu_sliced_t16_kw4",      KernelArchetype::SlicedKMma, 16, 16,  256, 4, 4, 3, 25088, 16, 8,   0,   1,  kMaxT, 0.95, 0.68, 0.7),
    mk(kQ8Sliced_T24_KW4,     "q8_swiglu_sliced_t24_kw4",      KernelArchetype::SlicedKMma, 16, 24,  256, 4, 4, 4, 16640, 16, 8,   0,   17, kMaxT, 0.95, 0.72, 0.8),
    mk(kQ8Sliced_T32_KW4,     "q8_swiglu_sliced_t32_kw4",      KernelArchetype::SlicedKMma, 16, 32,  256, 4, 4, 2, 41472, 16, 8,   0,   25, kMaxT, 0.95, 0.76, 0.9),
    mk(kQ8Mma_Fallback_Pred,  "q8_swiglu_mma_fallback_pred",   KernelArchetype::CpAsyncMma, 32, 32,  64,  1, 4, 6, 15360, 2,  8,   0,   1,  kMaxT, 0.82, 0.62, 1.0),
    mk(kQ8TmaPref_32x64_K64,  "q8_swiglu_tma_pref_32x64_k64",  KernelArchetype::TmaMma,     32, 64,  64,  1, 4, 3, 25600, 32, 128, 256, 1,  kMaxT, 0.94, 0.88, 1.0),
    mk(kQ8Tma_64x64_K64,      "q8_swiglu_tma_64x64_k64",       KernelArchetype::TmaMma,     64, 64,  64,  1, 4, 2, 33792, 64, 128, 128, 1,  kMaxT, 0.93, 0.88, 1.0),
    mk(kQ8Tma_64x128_K64,     "q8_swiglu_tma_64x128_k64",      KernelArchetype::TmaMma,     64, 128, 64,  1, 8, 2, 50176, 64, 128, 128, 1,  kMaxT, 0.95, 0.93, 1.0),
});

constexpr int q8_descriptor_dynamic_smem(const KernelDescriptor& d) noexcept {
    if (d.archetype == KernelArchetype::TmaMma ||
        d.archetype == KernelArchetype::PersistentTmaMma) {
        return d.smem_bytes;
    }
    return (d.smem_bytes > 48 * 1024) ? d.smem_bytes : 0;
}

sm12x::OccLadder probe_q8_linear_occ(std::uint32_t id) {
    if (id <= kQ8Simt_R8_T4_W1) { return probe_q8_small_occ(id); }
    if (id <= kQ8Grouped_T32_KW2) { return probe_q8_sliced_occ(id); }
    if (id <= kQ8Mma_64x128_K64) { return probe_q8_mma_occ(id); }
    if (id <= kQ8Tma_128x64_K64) { return probe_q8_tma_occ(id); }
    return probe_q8_tma_k32_pref_occ(id);
}

template <std::size_t I>
struct Q8LinearSpec {
    static constexpr auto& desc = kDefaultQ8Descriptors[I];
    static constexpr common::KernelMeta meta = [] {
        auto m = sm12x::detail::kernel_meta(QType::Q8_G32_FP16, desc, 0, 0);
        if constexpr (desc.id == kQ8Sliced_T32_KW8) { m.warps_per_cta = 8; }
        return m;
    }();
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return q8_descriptor_dynamic_smem(desc);
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_q8_linear_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        auto ws_scope = a.workspace.scope();
        const auto sched = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk,
                                                 a.raster, a.split);
        const std::size_t psz = split_k_partial_bytes(sched, a.w.n, a.tokens, desc.bm, desc.bn);
        float* partials =
            (psz > 0 && a.workspace.remaining_bytes() >= common::align_up<256>(psz))
                ? reinterpret_cast<float*>(a.workspace.alloc_bytes(psz, 256).data)
                : nullptr;
        const Q8LaunchArgs args{
            .x              = a.x,
            .codes          = static_cast<const std::uint8_t*>(a.w.qdata),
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
        const bool ok = dispatch_q8_small(desc.id, args) || dispatch_q8_sliced(desc.id, args) ||
                        dispatch_q8_mma(desc.id, args) || dispatch_q8_tma(desc.id, args) ||
                        dispatch_q8_tma_k32_pref(desc.id, args);
        if (!ok) {
            throw std::logic_error("Q8 linear dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

constexpr common::KernelMeta make_swiglu_meta(const KernelDescriptor& d) {
    auto m          = sm12x::detail::kernel_meta(QType::Q8_G32_FP16, d, 0, 0);
    m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
    return m;
}

template <std::size_t I>
struct Q8SwigluSpec {
    static constexpr auto& desc = kQ8SwigluDescriptors[I];
    static constexpr auto meta  = make_swiglu_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return q8_descriptor_dynamic_smem(desc);
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_q8_swiglu_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        const auto sched = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk,
                                                 a.raster, {});
        const Q8LaunchArgs args{
            .x              = a.x,
            .codes          = static_cast<const std::uint8_t*>(a.w.qdata),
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
        if (!dispatch_q8_swiglu(desc.id, args, 0.0F, nullptr)) {
            throw std::logic_error("Q8 SwiGLU dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_q8_descriptors() noexcept {
    return kDefaultQ8Descriptors;
}

} // namespace ninfer::ops::sm12x::q8

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_q8_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q8::Q8LinearSpec<I>>()...};
    }(std::make_index_sequence<q8::kDefaultQ8Descriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q8::Q8SwigluSpec<I>>()...};
    }(std::make_index_sequence<q8::kQ8SwigluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, q8::kDefaultQ8Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& d     = q8::kDefaultQ8Descriptors[i];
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
