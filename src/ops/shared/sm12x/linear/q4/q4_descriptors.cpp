#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/q4/q4_module_internal.h"
#include "shared/sm12x/linear/q4/q4_pool.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::q4 {
namespace {

using common::ActivationPath;
using common::SplitKCapability;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              std::int32_t bm, std::int32_t bn, std::int32_t bk,
                              std::int32_t k_warps, std::int32_t warps_per_cta, std::int32_t occ,
                              std::int32_t smem, std::int32_t align_m, std::int32_t align_k,
                              std::int32_t min_k, std::int32_t min_t, std::int32_t max_t,
                              double bw, double mma, double fix_us,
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
        .align_m           = align_m,
        .align_k           = align_k,
        .min_k             = min_k,
        .min_tokens        = min_t,
        .max_tokens        = max_t,
        .bw_efficiency     = bw,
        .mma_efficiency    = mma,
        .fixed_us          = fix_us,
        .occ_overlap_alpha = occ_alpha,
        .warps_per_cta     = warps_per_cta,
        .cta_lat_ns_per_k  = cta_lat,
        .supports_raster   = raster,
    };
}

constexpr std::array kDefaultQ4Descriptors = std::to_array<KernelDescriptor>({
    // GEMV (T=1)
    mk(kQ4Gemv_R4_W1, "q4_gemv_r4_w1", KernelArchetype::Gemv, 4, 1, 1024, 1, 4,  10, 4096, 1, 128, 0, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ4Gemv_R4_W4, "q4_gemv_r4_w4", KernelArchetype::Gemv, 4, 1, 512,  4, 16, 2,  8192, 1, 128, 0, 1, 1, 0.91, 0.01, 0.5),
    // Direct zero-SMEM register-reusing SIMT (T=1..8) & staged SIMT (T=2..6)
    mk(kQ4Direct_R1_T1_W4, "q4_direct_r1_t1_w4", KernelArchetype::Gemv, 1, 1, 1024, 4, 4, 12, 0,    1, 128, 0, 1, 1,  0.92, 0.01, 0.5),
    mk(kQ4Direct_R2_T1_W4, "q4_direct_r2_t1_w4", KernelArchetype::Gemv, 2, 1, 1024, 4, 4, 10, 0,    1, 128, 0, 1, 1,  0.93, 0.01, 0.5),
    mk(kQ4Direct_R2_T2_W4, "q4_direct_r2_t2_w4", KernelArchetype::Simt, 2, 2, 1024, 4, 4, 9,  0,    1, 128, 0, 2, 4,  0.92, 0.04, 0.6),
    mk(kQ4Direct_R4_T2_W4, "q4_direct_r4_t2_w4", KernelArchetype::Simt, 4, 2, 1024, 4, 4, 7,  0,    1, 128, 0, 2, 4,  0.92, 0.05, 0.6),
    mk(kQ4Direct_R4_T4_W4, "q4_direct_r4_t4_w4", KernelArchetype::Simt, 4, 4, 1024, 4, 4, 5,  0,    1, 128, 0, 2, 8,  0.92, 0.08, 0.6),
    mk(kQ4Direct_R4_T1_W4, "q4_direct_r4_t1_w4", KernelArchetype::Gemv, 4, 1, 1024, 4, 4, 8,  0,    1, 128, 0, 1, 1,  0.94, 0.01, 0.5),
    mk(kQ4Direct_R4_T8_W4, "q4_direct_r4_t8_w4", KernelArchetype::Simt, 4, 8, 1024, 4, 4, 4,  0,    1, 128, 0, 4, 16, 0.90, 0.14, 0.6),
    mk(kQ4Simt_R4_T2_W2,   "q4_simt_r4_t2_w2",   KernelArchetype::Simt, 4, 2, 1024, 2, 8, 3,  8192, 1, 128, 0, 2, 4,  0.90, 0.04, 0.6),
    mk(kQ4Simt_R4_T3_W2,   "q4_simt_r4_t3_w2",   KernelArchetype::Simt, 4, 3, 1024, 2, 8, 3,  8704, 1, 128, 0, 3, 6,  0.90, 0.06, 0.6),
    // Sliced-K MMA (T=5..inf; min_tokens prevents T=4/T=8 routing waste; 7032 closes bm=32,bn=64 gap)
    mk(kQ4Sliced_16x8_W4,     "q4_sliced_16x8_w4",     KernelArchetype::SlicedKMma, 16, 8,  256, 4, 4, 7, 16384, 1, 128, 0, 5,  kMaxT, 0.92, 0.56, 0.7, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x16_W2,    "q4_sliced_16x16_w2",    KernelArchetype::SlicedKMma, 16, 16, 128, 2, 2, 8, 12288, 1, 128, 0, 5,  kMaxT, 0.91, 0.62, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x16_W4,    "q4_sliced_16x16_w4",    KernelArchetype::SlicedKMma, 16, 16, 256, 4, 4, 4, 24576, 1, 128, 0, 5,  kMaxT, 0.92, 0.66, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x16_W8,    "q4_sliced_16x16_w8",    KernelArchetype::SlicedKMma, 16, 16, 512, 8, 8, 4, 24576, 1, 128, 0, 5,  kMaxT, 0.92, 0.68, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x32_W4,    "q4_sliced_16x32_w4",    KernelArchetype::SlicedKMma, 16, 32, 256, 4, 4, 2, 40960, 1, 128, 0, 17, kMaxT, 0.92, 0.72, 0.9, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x8_W4,     "q4_sliced_32x8_w4",     KernelArchetype::SlicedKMma, 32, 8,  256, 4, 4, 5, 20480, 1, 128, 0, 5,  kMaxT, 0.92, 0.60, 0.7, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x16_W4,    "q4_sliced_32x16_w4",    KernelArchetype::SlicedKMma, 32, 16, 256, 4, 4, 3, 28672, 1, 128, 0, 9,  kMaxT, 0.92, 0.68, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x16_W4_S1, "q4_sliced_32x16_w4_s1", KernelArchetype::SlicedKMma, 32, 16, 256, 4, 4, 6, 14336, 1, 128, 0, 9,  kMaxT, 0.92, 0.68, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x32_W2,    "q4_sliced_32x32_w2",    KernelArchetype::SlicedKMma, 32, 32, 128, 2, 2, 4, 24576, 1, 128, 0, 17, kMaxT, 0.92, 0.72, 0.9, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x32_W4,    "q4_sliced_32x32_w4",    KernelArchetype::SlicedKMma, 32, 32, 256, 4, 4, 2, 45056, 1, 128, 0, 17, kMaxT, 0.92, 0.74, 0.9, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x32_W4_S1, "q4_sliced_32x32_w4_s1", KernelArchetype::SlicedKMma, 32, 32, 256, 4, 4, 4, 22528, 1, 128, 0, 17, kMaxT, 0.92, 0.74, 0.9, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x64_W2,    "q4_sliced_32x64_w2",    KernelArchetype::SlicedKMma, 32, 64, 128, 2, 2, 4, 18560, 1, 128, 0, 33, kMaxT, 0.90, 0.76, 1.0, SplitKCapability::Uniform, 0.45),
    // CpAsync MMA (universal K % 128 == 0, align_m=1 fallback)
    mk(kQ4Mma_64x64_K64,  "q4_mma_64x64_k64",  KernelArchetype::CpAsyncMma, 64, 64,  64, 1, 8, 3, 28672, 1, 128, 0, 1, kMaxT, 0.90, 0.82, 1.0),
    mk(kQ4Mma_64x128_K64, "q4_mma_64x128_k64", KernelArchetype::CpAsyncMma, 64, 128, 64, 1, 4, 2, 45056, 1, 128, 0, 1, kMaxT, 0.91, 0.86, 1.0),
    // TMA Prefetch (dynamic Raster, Uniform + TailWave Split-K; _R16 duplicate removed)
    mk(kQ4TmaPref_32x24_K128,     "q4_tma_pref_32x24_k128",     KernelArchetype::TmaMma, 32,  24,  128, 1, 6, 3, 25600, 32,  256, 256, 16,  24,    0.89, 0.66, 1.45, SplitKCapability::Both, 0.40),
    mk(kQ4TmaPref_32x32_K128,     "q4_tma_pref_32x32_k128",     KernelArchetype::TmaMma, 32,  32,  128, 1, 4, 3, 29696, 32,  256, 256, 17,  kMaxT, 0.93, 0.84, 1.0,  SplitKCapability::Both),
    mk(kQ4TmaPref_32x48_K128,     "q4_tma_pref_32x48_k128",     KernelArchetype::TmaMma, 32,  48,  128, 1, 6, 2, 37888, 32,  256, 256, 33,  kMaxT, 0.93, 0.86, 1.0,  SplitKCapability::Both),
    mk(kQ4TmaPref_32x64_K64,      "q4_tma_pref_32x64_k64",      KernelArchetype::TmaMma, 32,  64,  64,  1, 4, 3, 25600, 32,  256, 256, 33,  kMaxT, 0.93, 0.87, 1.0,  SplitKCapability::Both),
    mk(kQ4TmaPref_32x128_K64,     "q4_tma_pref_32x128_k64",     KernelArchetype::TmaMma, 32,  128, 64,  1, 8, 2, 41984, 32,  256, 256, 65,  kMaxT, 0.94, 0.94, 1.40, SplitKCapability::Both, 0.55),
    mk(kQ4TmaPref_64x64_K128,     "q4_tma_pref_64x64_k128",     KernelArchetype::TmaMma, 64,  64,  128, 1, 8, 2, 41984, 64,  256, 256, 33,  kMaxT, 0.94, 0.89, 1.0,  SplitKCapability::Both),
    mk(kQ4TmaPref_64x96_K128,     "q4_tma_pref_64x96_k128",     KernelArchetype::TmaMma, 64,  96,  128, 1, 8, 2, 50176, 64,  256, 256, 49,  kMaxT, 0.94, 0.90, 1.0,  SplitKCapability::Both),
    mk(kQ4TmaPref_64x128_K64,     "q4_tma_pref_64x128_k64",     KernelArchetype::TmaMma, 64,  128, 64,  1, 8, 2, 46080, 64,  128, 256, 65,  kMaxT, 0.94, 0.92, 1.0,  SplitKCapability::Both),
    mk(kQ4TmaPref_128x96_K64,     "q4_tma_pref_128x96_k64",     KernelArchetype::TmaMma, 128, 96,  64,  1, 8, 2, 37888, 128, 128, 256, 49,  kMaxT, 0.94, 0.91, 1.0,  SplitKCapability::Both),
    mk(kQ4TmaPref_64x256_K64_R64, "q4_tma_pref_64x256_k64_r64", KernelArchetype::TmaMma, 64,  256, 64,  1, 8, 2, 46080, 64,  128, 256, 129, kMaxT, 0.95, 0.94, 1.0,  SplitKCapability::Both),
});

// Independent curated 8-kernel Q4 SwiGLU specialist pool.
constexpr std::array kQ4SwigluDescriptors = std::to_array<KernelDescriptor>({
    mk(kQ4Direct_R4_T2_W4,    "q4_swiglu_direct_r4_t2_w4",     KernelArchetype::Simt,       4,  2,   1024, 4, 4, 8, 0,     2,  128, 0,   1,   2,     0.94, 0.05, 0.6),
    mk(kQ4Sliced_16x8_W4,     "q4_swiglu_sliced_16x8_w4",      KernelArchetype::SlicedKMma, 16, 8,   256,  4, 4, 7, 16384, 2,  128, 0,   3,   8,     0.92, 0.56, 0.7),
    mk(kQ4Sliced_16x16_W2,    "q4_swiglu_sliced_16x16_w2",     KernelArchetype::SlicedKMma, 16, 16,  128,  2, 2, 8, 12288, 2,  128, 0,   5,   kMaxT, 0.92, 0.62, 0.8),
    mk(kQ4TmaPref_32x32_K128, "q4_swiglu_tma_pref_32x32_k128", KernelArchetype::TmaMma,     32, 32,  128,  1, 4, 3, 29696, 32, 256, 256, 17,  kMaxT, 0.94, 0.84, 1.0),
    mk(kQ4TmaPref_32x48_K128, "q4_swiglu_tma_pref_32x48_k128", KernelArchetype::TmaMma,     32, 48,  128,  1, 6, 2, 37888, 32, 256, 256, 33,  kMaxT, 0.93, 0.86, 1.0),
    mk(kQ4TmaPref_32x64_K64,  "q4_swiglu_tma_pref_32x64_k64",  KernelArchetype::TmaMma,     32, 64,  64,   1, 4, 3, 25600, 32, 256, 256, 33,  kMaxT, 0.94, 0.88, 1.0),
    mk(kQ4TmaPref_32x128_K64, "q4_swiglu_tma_pref_32x128_k64", KernelArchetype::TmaMma,     32, 128, 64,   1, 8, 2, 41984, 32, 256, 256, 65,  kMaxT, 0.94, 0.92, 1.0),
    mk(kQ4TmaPref_64x128_K64, "q4_swiglu_tma_pref_64x128_k64", KernelArchetype::TmaMma,     64, 128, 64,   1, 8, 2, 46080, 64, 128, 256, 65,  kMaxT, 0.95, 0.93, 1.0),
});

constexpr int q4_descriptor_dynamic_smem(const KernelDescriptor& d) noexcept {
    return (d.archetype == KernelArchetype::TmaMma ||
            d.archetype == KernelArchetype::PersistentTmaMma)
               ? d.smem_bytes
               : 0;
}

sm12x::OccLadder probe_q4_linear_occ(std::uint32_t id) {
    if (id <= kQ4Simt_R4_T3_W2) { return probe_q4_small_occ(id); }
    if (id <= kQ4Sliced_32x32_W4_S1) { return probe_q4_sliced_occ(id); }
    if (id <= kQ4Mma_64x128_K64) { return probe_q4_mma_occ(id); }
    return probe_q4_tma_occ(id);
}

template <std::size_t I>
struct Q4LinearSpec {
    static constexpr auto& desc = kDefaultQ4Descriptors[I];
    static constexpr auto meta  = sm12x::detail::kernel_meta(QType::Q4_G64_FP16, desc, 0, 0);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return q4_descriptor_dynamic_smem(desc);
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_q4_linear_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        auto ws_scope = a.workspace.scope();
        const auto sched = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk,
                                                 a.raster, a.split);
        const std::size_t psz = split_k_partial_bytes(sched, a.w.n, a.tokens, desc.bm, desc.bn);
        float* partials =
            (psz > 0 && a.workspace.remaining_bytes() >= common::align_up<256>(psz))
                ? reinterpret_cast<float*>(a.workspace.alloc_bytes(psz, 256).data)
                : nullptr;
        const Q4LaunchArgs args{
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
        const bool ok = dispatch_q4_small(desc.id, args) || dispatch_q4_sliced(desc.id, args) ||
                        dispatch_q4_mma(desc.id, args) || dispatch_q4_tma(desc.id, args);
        if (!ok) {
            throw std::logic_error("Q4 linear dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

constexpr common::KernelMeta make_swiglu_meta(const KernelDescriptor& d) {
    auto m          = sm12x::detail::kernel_meta(QType::Q4_G64_FP16, d, 0, 0);
    m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
    return m;
}

template <std::size_t I>
struct Q4SwigluSpec {
    static constexpr auto& desc = kQ4SwigluDescriptors[I];
    static constexpr auto meta  = make_swiglu_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept {
        return q4_descriptor_dynamic_smem(desc);
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_q4_swiglu_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        const auto sched = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk,
                                                 a.raster, {});
        const Q4LaunchArgs args{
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
        if (!dispatch_q4_swiglu(desc.id, args, 0.0F)) {
            throw std::logic_error("Q4 SwiGLU dispatch failed for id " + std::to_string(desc.id));
        }
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_q4_descriptors() noexcept {
    return kDefaultQ4Descriptors;
}

} // namespace ninfer::ops::sm12x::q4

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_q4_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q4::Q4LinearSpec<I>>()...};
    }(std::make_index_sequence<q4::kDefaultQ4Descriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<q4::Q4SwigluSpec<I>>()...};
    }(std::make_index_sequence<q4::kQ4SwigluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, q4::kDefaultQ4Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& d     = q4::kDefaultQ4Descriptors[i];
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
