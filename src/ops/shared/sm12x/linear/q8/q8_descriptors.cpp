#include "ops/shared/sm12x/linear/q8/q8_pool.cuh"

#include <array>

namespace ninfer::ops::sm12x::q8 {
namespace {

using common::ActivationPath;
using common::KernelArchetype;
using common::KernelDescriptor;

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              std::int32_t bm, std::int32_t bn, std::int32_t bk,
                              std::int32_t k_warps, std::int32_t occ, std::int32_t smem,
                              std::int32_t m_align, std::int32_t k_align, std::int32_t min_t,
                              std::int32_t max_t, double eta_bw, double eta_tc,
                              double overhead_us,
                              common::SplitKCapability sk_cap = common::SplitKCapability::None) {
    return KernelDescriptor{
        .id                    = id,
        .name                  = name,
        .archetype             = arch,
        .act_path              = ActivationPath::A16,
        .split_k_cap           = sk_cap,
        .bm                    = bm,
        .bn                    = bn,
        .bk                    = bk,
        .k_warps               = k_warps,
        .min_blocks_per_sm     = occ,
        .smem_bytes            = smem,
        .align_m               = m_align,
        .align_k               = k_align,
        .min_tokens            = min_t,
        .max_tokens            = max_t,
        .bw_efficiency         = eta_bw,
        .mma_efficiency        = eta_tc,
        .fixed_us              = overhead_us,
    };
}

constexpr std::int32_t kMaxT = 1000000000;

constexpr std::array kDefaultQ8Descriptors = std::to_array<KernelDescriptor>({
    // GEMV (T=1)
    mk(kQ8Gemv_R4_W1, "q8_gemv_r4_w1", KernelArchetype::Gemv, 4, 1, 256, 1, 2, 0, 1, 8, 1, 1, 0.90, 0.01, 0.5),
    mk(kQ8Gemv_R4_W2, "q8_gemv_r4_w2", KernelArchetype::Gemv, 4, 1, 256, 2, 2, 0, 1, 8, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ8Gemv_R4_W4, "q8_gemv_r4_w4", KernelArchetype::Gemv, 4, 1, 256, 4, 2, 0, 1, 8, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ8Gemv_R8_W1, "q8_gemv_r8_w1", KernelArchetype::Gemv, 8, 1, 256, 1, 2, 0, 1, 8, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ8Gemv_R2_W8, "q8_gemv_r2_w8", KernelArchetype::Gemv, 2, 1, 256, 8, 2, 0, 1, 8, 1, 1, 0.90, 0.01, 0.5),
    // SIMT (T=2..8)
    mk(kQ8Simt_R4_T2_W2, "q8_simt_r4_t2_w2", KernelArchetype::Simt, 4, 2, 512,  2, 2, 8704,  1, 8, 2, 4,  0.90, 0.04, 0.6),
    mk(kQ8Simt_R4_T4_W2, "q8_simt_r4_t4_w2", KernelArchetype::Simt, 4, 4, 512,  2, 2, 8704,  1, 8, 2, 8,  0.90, 0.05, 0.6),
    mk(kQ8Simt_R8_T4_W1, "q8_simt_r8_t4_w1", KernelArchetype::Simt, 8, 4, 1024, 1, 1, 17408, 1, 8, 2, 8,  0.90, 0.05, 0.6),
    mk(kQ8Simt_R8_T8_W1, "q8_simt_r8_t8_w1", KernelArchetype::Simt, 8, 8, 1024, 1, 1, 17408, 1, 8, 4, 16, 0.89, 0.07, 0.6),
    // Sliced-K & Grouped Sliced-K MMA (T=2..48)
    mk(kQ8Sliced_T8_KW4, "q8_sliced_t8_kw4", KernelArchetype::SlicedKMma, 16, 8, 256, 4, 1, 16384, 1, 8, 1, kMaxT, 0.91, 0.55, 0.7),
    mk(kQ8Sliced_T8_KW8, "q8_sliced_t8_kw8", KernelArchetype::SlicedKMma, 16, 8, 512, 8, 1, 32768, 1, 8, 1, kMaxT, 0.92, 0.58, 0.7),
    mk(kQ8Sliced_T8_KW16, "q8_sliced_t8_kw16", KernelArchetype::SlicedKMma, 16, 8, 1024, 16, 1, 32768, 1, 8, 1, kMaxT, 0.92, 0.58, 0.7),
    mk(kQ8Sliced_T16_KW4, "q8_sliced_t16_kw4", KernelArchetype::SlicedKMma, 16, 16, 256, 4, 1, 24576, 1, 8, 1, kMaxT, 0.92, 0.64, 0.8),
    mk(kQ8Sliced_T16_KW8, "q8_sliced_t16_kw8", KernelArchetype::SlicedKMma, 16, 16, 512, 8, 1, 49152, 1, 8, 1, kMaxT, 0.93, 0.66, 0.8),
    mk(kQ8Sliced_T24_KW4, "q8_sliced_t24_kw4", KernelArchetype::SlicedKMma, 16, 24, 256, 4, 1, 16384, 1, 8, 1, kMaxT, 0.92, 0.68, 0.8),
    mk(kQ8Sliced_T24_KW8, "q8_sliced_t24_kw8", KernelArchetype::SlicedKMma, 16, 24, 512, 8, 1, 32768, 1, 8, 1, kMaxT, 0.92, 0.70, 0.8),
    mk(kQ8Sliced_T32_KW4, "q8_sliced_t32_kw4", KernelArchetype::SlicedKMma, 16, 32, 256, 4, 1, 40960, 1, 8, 1, kMaxT, 0.92, 0.72, 0.9),
    mk(kQ8Sliced_T32_KW8, "q8_sliced_t32_kw8", KernelArchetype::SlicedKMma, 16, 32, 512, 8, 2, 40960, 1, 8, 1, kMaxT, 0.93, 0.74, 0.9),
    mk(kQ8Sliced_T40_KW4, "q8_sliced_t40_kw4", KernelArchetype::SlicedKMma, 16, 40, 256, 4, 1, 49152, 1, 8, 1, kMaxT, 0.91, 0.74, 0.9),
    mk(kQ8Sliced_T48_KW4, "q8_sliced_t48_kw4", KernelArchetype::SlicedKMma, 16, 48, 256, 4, 1, 28672, 1, 8, 1, kMaxT, 0.91, 0.75, 0.9),
    mk(kQ8Grouped_T16_KW2, "q8_grouped_t16_kw2", KernelArchetype::SlicedKMma, 16, 16, 128, 2, 1, 16384, 1, 8, 1, kMaxT, 0.91, 0.62, 0.8),
    mk(kQ8Grouped_T32_KW2, "q8_grouped_t32_kw2", KernelArchetype::SlicedKMma, 16, 32, 128, 2, 1, 16384, 1, 8, 1, kMaxT, 0.91, 0.70, 0.9),
    // CpAsync MMA (universal fallback + padded-K!)
    mk(kQ8Mma_Fallback_Pred, "q8_mma_fallback_pred", KernelArchetype::CpAsyncMma, 32, 32, 64, 1, 2, 15360, 1, 8, 1, kMaxT, 0.82, 0.62, 1.0),
    mk(kQ8Mma_32x32_K128, "q8_mma_32x32_k128", KernelArchetype::CpAsyncMma, 32, 32, 128, 1, 3, 29184, 1, 8, 1, kMaxT, 0.88, 0.72, 1.0),
    mk(kQ8Mma_32x64_K64, "q8_mma_32x64_k64", KernelArchetype::CpAsyncMma, 32, 64, 64, 1, 3, 23040, 1, 8, 1, kMaxT, 0.89, 0.76, 1.0),
    mk(kQ8Mma_48x64_K64, "q8_mma_48x64_k64", KernelArchetype::CpAsyncMma, 48, 64, 64, 1, 3, 26368, 1, 8, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kQ8Mma_64x48_K128, "q8_mma_64x48_k128", KernelArchetype::CpAsyncMma, 64, 48, 128, 1, 2, 37888, 1, 8, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kQ8Mma_64x64_K128, "q8_mma_64x64_k128", KernelArchetype::CpAsyncMma, 64, 64, 128, 1, 2, 41984, 1, 8, 1, kMaxT, 0.90, 0.80, 1.0),
    mk(kQ8Mma_64x96_K64, "q8_mma_64x96_k64", KernelArchetype::CpAsyncMma, 64, 96, 64, 1, 2, 37888, 1, 8, 1, kMaxT, 0.90, 0.82, 1.0),
    mk(kQ8Mma_64x128_K64, "q8_mma_64x128_k64", KernelArchetype::CpAsyncMma, 64, 128, 64, 1, 2, 46080, 1, 8, 1, kMaxT, 0.90, 0.84, 1.0),
    mk(kQ8Mma_128x64_K64, "q8_mma_128x64_k64", KernelArchetype::CpAsyncMma, 128, 64, 64, 1, 2, 43008, 1, 8, 1, kMaxT, 0.90, 0.82, 1.0),
    mk(kQ8Mma_128x80_K64, "q8_mma_128x80_k64", KernelArchetype::CpAsyncMma, 128, 80, 64, 1, 2, 47104, 1, 8, 1, kMaxT, 0.90, 0.83, 1.0),
    // TMA MMA (padding-free, K % (2*BK) == 0, rows % BM == 0)
    mk(kQ8Tma_32x64_K128, "q8_tma_32x64_k128", KernelArchetype::TmaMma, 32, 64, 128, 1, 2, 49152, 32, 256, 1, kMaxT, 0.92, 0.82, 1.0),
    mk(kQ8Tma_64x32_K64, "q8_tma_64x32_k64", KernelArchetype::TmaMma, 64, 32, 64, 1, 3, 25600, 64, 128, 1, kMaxT, 0.92, 0.80, 1.0),
    mk(kQ8Tma_64x64_K64, "q8_tma_64x64_k64", KernelArchetype::TmaMma, 64, 64, 64, 1, 3, 33792, 64, 128, 1, kMaxT, 0.93, 0.84, 1.0),
    mk(kQ8Tma_64x64_K128, "q8_tma_64x64_k128", KernelArchetype::TmaMma, 64, 64, 128, 1, 1, 66560, 64, 256, 1, kMaxT, 0.93, 0.86, 1.0),
    mk(kQ8Tma_64x96_K64, "q8_tma_64x96_k64", KernelArchetype::TmaMma, 64, 96, 64, 1, 2, 41984, 64, 128, 1, kMaxT, 0.93, 0.86, 1.0),
    mk(kQ8Tma_64x128_K64, "q8_tma_64x128_k64", KernelArchetype::TmaMma, 64, 128, 64, 1, 2, 50176, 64, 128, 1, kMaxT, 0.94, 0.89, 1.0),
    mk(kQ8Tma_64x128_K128, "q8_tma_64x128_k128", KernelArchetype::TmaMma, 64, 128, 128, 1, 1, 99328, 64, 256, 1, kMaxT, 0.94, 0.90, 1.1),
    mk(kQ8Tma_128x64_K64, "q8_tma_128x64_k64", KernelArchetype::TmaMma, 128, 64, 64, 1, 2, 50176, 128, 128, 1, kMaxT, 0.93, 0.87, 1.0),
    // TMA K32 & TMA Prefetch (128x128 @ 2 CTAs/SM, runtime-K!)
    mk(kQ8TmaK32_128x128_R8, "q8_tma_k32_128x128_r8", KernelArchetype::TmaMma, 128, 128, 32, 1, 2, 46080, 128, 128, 1, kMaxT, 0.94, 0.93, 1.0, common::SplitKCapability::Uniform),
    mk(kQ8TmaK32_128x128_R8_Bias, "q8_tma_k32_128x128_r8_bias", KernelArchetype::TmaMma, 128, 128, 32, 1, 2, 46080, 128, 128, 1, kMaxT, 0.94, 0.94, 1.0, common::SplitKCapability::Uniform),
    mk(kQ8TmaK32_128x128_R16_Bias, "q8_tma_k32_128x128_r16_bias", KernelArchetype::TmaMma, 128, 128, 32, 1, 2, 46080, 128, 128, 1, kMaxT, 0.94, 0.94, 1.0, common::SplitKCapability::Uniform),
    mk(kQ8TmaK32Pref_128x128_R8, "q8_tma_k32_pref_128x128_r8", KernelArchetype::TmaMma, 128, 128, 32, 1, 2, 50176, 128, 128, 1, kMaxT, 0.95, 0.95, 1.0, common::SplitKCapability::Uniform),
    mk(kQ8TmaPref_32x64_K64, "q8_tma_pref_32x64_k64", KernelArchetype::TmaMma, 32, 64, 64, 1, 4, 49152, 32, 256, 1, kMaxT, 0.94, 0.88, 1.0, common::SplitKCapability::Uniform),
    mk(kQ8TmaPref_64x96_K64_G2, "q8_tma_pref_64x96_k64_g2", KernelArchetype::TmaMma, 64, 96, 64, 1, 1, 65536, 64, 256, 1, kMaxT, 0.95, 0.91, 1.0, common::SplitKCapability::Uniform),
    mk(kQ8TmaPref_64x128_K64, "q8_tma_pref_64x128_k64", KernelArchetype::TmaMma, 64, 128, 64, 1, 2, 65536, 64, 256, 1, kMaxT, 0.95, 0.93, 1.0, common::SplitKCapability::Uniform),
    mk(kQ8TmaPref_64x128_K64_G2, "q8_tma_pref_64x128_k64_g2", KernelArchetype::TmaMma, 64, 128, 64, 1, 2, 50176, 64, 256, 1, kMaxT, 0.94, 0.91, 1.0, common::SplitKCapability::Uniform),
});

} // namespace

std::span<const common::KernelDescriptor> default_q8_descriptors() noexcept {
    return kDefaultQ8Descriptors;
}

} // namespace ninfer::ops::sm12x::q8
