#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/core/schedule_host.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_module_internal.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

using common::ActivationPath;
using common::SplitKCapability;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              ActivationPath path, std::int32_t bm, std::int32_t bn,
                              std::int32_t bk, std::int32_t k_warps, std::int32_t occ,
                              std::int32_t smem, std::int32_t m_align, std::int32_t k_align,
                              std::int32_t min_t, std::int32_t max_t, double eta_bw,
                              double eta_tc, double overhead_us, std::int32_t warps_per_cta = 0,
                              std::int32_t min_k = 0) {
    return KernelDescriptor{
        .id                    = id,
        .name                  = name,
        .archetype             = arch,
        .act_path              = path,
        .split_k_cap           = SplitKCapability::None,
        .bm                    = bm,
        .bn                    = bn,
        .bk                    = bk,
        .k_warps               = k_warps,
        .min_blocks_per_sm     = occ,
        .smem_bytes            = smem,
        .align_m               = m_align,
        .align_k               = k_align,
        .min_k                 = min_k,
        .min_tokens            = min_t,
        .max_tokens            = max_t,
        .bw_efficiency         = eta_bw,
        .mma_efficiency        = eta_tc,
        .fixed_us              = overhead_us,
        .fixed_split_k         = 1,
        .warps_per_cta         = warps_per_cta,
    };
}

constexpr std::array kDefaultNvfp4Descriptors = std::to_array<KernelDescriptor>({
    // A16 GEMV (T=1; StagedRaw -> split_row_granularity=128 & dyn_smem=bm*(k/16), Direct -> split_gran=bm)
    mk(kNvfp4A16Gemv_W4_R2_V16_Staged, "nvfp4_a16_gemv_w4r2_v16",        KernelArchetype::Gemv, ActivationPath::A16, 8,  1, 512,  1, 2, 2048, 128, 512, 1, 1, 0.90,  0.01, 0.50, 4),
    mk(kNvfp4A16Gemv_W8_R2_V16_Staged, "nvfp4_a16_gemv_w8r2_v16",        KernelArchetype::Gemv, ActivationPath::A16, 16, 1, 512,  1, 2, 4096, 128, 512, 1, 1, 0.91,  0.01, 0.50, 8),
    mk(kNvfp4A16Gemv_W4_R4_V16_Direct, "nvfp4_a16_gemv_w4r4_v16_direct", KernelArchetype::Gemv, ActivationPath::A16, 16, 1, 512,  1, 2, 0,    128, 512, 1, 1, 0.915, 0.01, 0.50, 4),
    mk(kNvfp4A16Gemv_W4_R2_V8_Direct,  "nvfp4_a16_gemv_w4r2_v8_direct",  KernelArchetype::Gemv, ActivationPath::A16, 8,  1, 256,  1, 2, 0,    128, 256, 1, 1, 0.88,  0.01, 0.50, 4),
    mk(kNvfp4A16Gemv_W8_R2_V16_Stream, "nvfp4_a16_gemv_w8r2_v16_stream", KernelArchetype::Gemv, ActivationPath::A16, 16, 1, 512,  1, 2, 4096, 128, 512, 1, 1, 0.91,  0.01, 0.50, 8),

    // A16 SIMT (T=2; StagedRaw -> split_gran=128 & dyn_smem=bm*(k/16), Direct -> split_gran=8)
    mk(kNvfp4A16Simt_T2_W8_R2_Shared,  "nvfp4_a16_simt_t2_w8r2",         KernelArchetype::Simt, ActivationPath::A16, 16, 2, 512,  1, 2, 4096, 128, 512, 2, 2, 0.90,  0.04, 0.60, 8),
    mk(kNvfp4A16Simt_T2_W4_R2_Packed,  "nvfp4_a16_simt_t2_w4r2_direct",  KernelArchetype::Simt, ActivationPath::A16, 8,  2, 512,  1, 2, 0,    128, 512, 2, 2, 0.915, 0.04, 0.60, 4),
    mk(kNvfp4A16Simt_T2_R4_W2_Staged,  "nvfp4_a16_simt_t2_r4w2_staged",  KernelArchetype::Simt, ActivationPath::A16, 16, 2, 512,  1, 2, 4096, 128, 512, 2, 2, 0.91,  0.04, 0.60, 4),

    // A16 Sliced-K MMA (T=1..inf, bm=16 -> split_gran=16)
    mk(kNvfp4A16Sliced_T8_KW16,        "nvfp4_a16_sliced_t8_kw16",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  1024, 16, 1, 51200, 128, 1024, 1, kMaxT, 0.91, 0.55, 0.70, 16),
    mk(kNvfp4A16Sliced_T8_KW8,         "nvfp4_a16_sliced_t8_kw8",        KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  8,  2, 25600, 128, 512,  1, kMaxT, 0.91, 0.55, 0.70, 8),
    mk(kNvfp4A16Sliced_T8_KW8_Vec,     "nvfp4_a16_sliced_t8_kw8_vec",    KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  8,  2, 25600, 128, 512,  1, kMaxT, 0.92, 0.56, 0.70, 8),
    mk(kNvfp4A16Sliced_T16_KW8,        "nvfp4_a16_sliced_t16_kw8",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 512,  8,  2, 41984, 128, 512,  1, kMaxT, 0.92, 0.62, 0.80, 8),
    mk(kNvfp4A16Sliced_T16_KW4,        "nvfp4_a16_sliced_t16_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 256,  4,  2, 20992, 128, 256,  1, kMaxT, 0.92, 0.58, 0.70, 4),
    mk(kNvfp4A16Sliced_T32_KW4,        "nvfp4_a16_sliced_t32_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 256,  4,  2, 37376, 128, 256,  1, kMaxT, 0.91, 0.68, 0.90, 4),

    // A16 MMA (RegisterWeights=true; 2031 is universal K % 64 == 0 & gcd=32 fallback + NVFP4_MUL large-T)
    mk(kNvfp4A16Mma_32x32_K64,         "nvfp4_a16_mma_32x32_k64_rw",     KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32,  64,  1, 2, 10496, 128, 64,  1, kMaxT, 0.89, 0.72, 1.00, 4),
    mk(kNvfp4A16Mma_32x32_K128_RegW,   "nvfp4_a16_mma_32x32_k128_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32,  128, 1, 2, 20992, 128, 128, 1, kMaxT, 0.90, 0.76, 1.00, 4),
    mk(kNvfp4A16Mma_64x24_K128_RegW,   "nvfp4_a16_mma_64x24_k128_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  24,  128, 1, 2, 21504, 128, 128, 1, kMaxT, 0.92, 0.78, 0.90, 4),
    mk(kNvfp4A16Mma_64x32_K128_RegW,   "nvfp4_a16_mma_64x32_k128_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  32,  128, 1, 2, 25600, 128, 128, 1, kMaxT, 0.90, 0.78, 1.00, 4),
    mk(kNvfp4A16Mma_64x64_K64,         "nvfp4_a16_mma_64x64_k64_rw",     KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  64,  1, 2, 20992, 128, 64,  1, kMaxT, 0.91, 0.82, 1.00, 4),
    mk(kNvfp4A16Mma_64x64_K128_RegW,   "nvfp4_a16_mma_64x64_k128_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  128, 1, 2, 41984, 128, 128, 1, kMaxT, 0.92, 0.85, 1.00, 8),
    mk(kNvfp4A16Mma_64x96_K64_RegW,    "nvfp4_a16_mma_64x96_k64_rw",     KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  96,  64,  1, 2, 29184, 128, 64,  1, kMaxT, 0.91, 0.86, 1.00, 4),
    mk(kNvfp4A16Mma_64x128_K64_RegW,   "nvfp4_a16_mma_64x128_k64_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  128, 64,  1, 2, 37376, 128, 64,  1, kMaxT, 0.92, 0.89, 1.10, 8),
    mk(kNvfp4A16Mma_128x128_K64_RegW,  "nvfp4_a16_mma_128x128_k64_rw8",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 128, 128, 64,  1, 2, 41984, 128, 64,  1, kMaxT, 0.93, 0.92, 1.10, 8),

    // A4 MMA (FP4 Tensor Core, RowMajor scales, PDL-chained; min_k = kBlockK * kStages)
    mk(kNvfp4A4Mma_T16_R64_K512,       "nvfp4_a4_mma_t16_r64_k512",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 64,  16,  512, 1, 2, 46080, 128, 512, 1, kMaxT, 0.87, 0.48, 1.00, 4, 1024),
    mk(kNvfp4A4Mma_T32_R128_K64,       "nvfp4_a4_mma_t32_r128_k64",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 32,  64,  1, 1, 11520, 128, 64,  1, kMaxT, 0.84, 0.54, 1.00, 8, 128),
    mk(kNvfp4A4Mma_T32_R128_K256,      "nvfp4_a4_mma_t32_r128_k256",     KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 32,  256, 1, 1, 46080, 128, 256, 1, kMaxT, 0.87, 0.58, 1.00, 8, 512),
    mk(kNvfp4A4Mma_T32_R64_K256,       "nvfp4_a4_mma_t32_r64_k256",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 64,  32,  256, 1, 2, 41472, 128, 256, 1, kMaxT, 0.88, 0.60, 1.00, 8, 768),
    mk(kNvfp4A4Mma_T64_R128_K128,      "nvfp4_a4_mma_t64_r128_k128",     KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 64,  128, 1, 1, 27648, 128, 128, 1, kMaxT, 0.86, 0.65, 1.10, 8, 256),
    mk(kNvfp4A4Mma_T64_R128_K256,      "nvfp4_a4_mma_t64_r128_k256",     KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 64,  256, 1, 1, 55296, 128, 256, 1, kMaxT, 0.89, 0.72, 1.10, 8, 512),
    mk(kNvfp4A4Mma_T64_R64_K256,       "nvfp4_a4_mma_t64_r64_k256",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 64,  64,  256, 1, 1, 55296, 128, 256, 1, kMaxT, 0.89, 0.72, 1.10, 8, 768),
    mk(kNvfp4A4Mma_T128_R128_K256_S2,  "nvfp4_a4_mma_t128_r128_k256_s2", KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 128, 256, 1, 1, 73728, 128, 256, 1, kMaxT, 0.90, 0.78, 1.20, 8, 512),

    // A4 TMA MMA (FP4 Tensor Core, RowMajor / Tiled128 / Tiled256 scales, K % 256 == 0,
    // L2_128B, unified RuntimeTileSchedule + Uniform & TailWave Split-K)
    []() constexpr { auto d = mk(kNvfp4A4Tma_T64_R64_K256,        "nvfp4_a4_tma_t64_r64_k256",        KernelArchetype::TmaMma, ActivationPath::A4, 64,  64,  256, 1, 3, 29792, 128, 256, 1,   128,   0.91, 0.84, 1.15, 5);  d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T64_R128_K256,       "nvfp4_a4_tma_t64_r128_k256",       KernelArchetype::TmaMma, ActivationPath::A4, 128, 64,  256, 1, 2, 42080, 128, 256, 1,   128,   0.92, 0.87, 1.20, 9);  d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T128_R128_K256_RM,   "nvfp4_a4_tma_t128_r128_k256_rm",   KernelArchetype::TmaMma, ActivationPath::A4, 128, 128, 256, 1, 1, 75888, 128, 256, 65,  128,   0.93, 0.91, 1.25, 9);  d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T128_R128_K256,      "nvfp4_a4_tma_t128_r128_k256",      KernelArchetype::TmaMma, ActivationPath::A4, 128, 128, 256, 1, 1, 75888, 128, 256, 65,  kMaxT, 0.93, 0.90, 1.28, 9);  d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T128_R64_K256,       "nvfp4_a4_tma_t128_r64_k256",       KernelArchetype::TmaMma, ActivationPath::A4, 64,  128, 256, 1, 2, 44128, 128, 256, 65,  kMaxT, 0.92, 0.56, 1.25, 9);  d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T128_R128_K256_T256, "nvfp4_a4_tma_t128_r128_k256_t256", KernelArchetype::TmaMma, ActivationPath::A4, 128, 128, 256, 1, 1, 75888, 128, 256, 256, kMaxT, 0.93, 0.91, 1.25, 9);  d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T256_R128_K256,      "nvfp4_a4_tma_t256_r128_k256",      KernelArchetype::TmaMma, ActivationPath::A4, 128, 256, 256, 1, 1, 85088, 128, 256, 129, kMaxT, 0.94, 0.94, 1.30, 12); d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T128_R256_K256,      "nvfp4_a4_tma_t128_r256_k256",      KernelArchetype::TmaMma, ActivationPath::A4, 256, 128, 256, 1, 1, 84064, 256, 256, 65,  kMaxT, 0.94, 0.94, 1.30, 12); d.split_k_cap = SplitKCapability::Both; d.supports_raster = true; return d; }(),
});

// Staged scales require 128-row alignment in each branch of a paired projection.
constexpr std::array kNvfp4SwigluDescriptors = std::to_array<KernelDescriptor>({
    mk(kNvfp4A4Mma_T64_R128_K256,      "nvfp4_swiglu_a4_mma_t64_r128_k256",     KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 64,  256, 1, 1, 55296, 128, 256, 1, kMaxT, 0.89, 0.72, 1.10, 8, 512),
    mk(kNvfp4A16Mma_64x24_K128_RegW,   "nvfp4_swiglu_a16_mma_64x24_k128_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  24,  128, 1, 2, 21504, 128, 128, 1, kMaxT, 0.92, 0.78, 0.90, 4),
    mk(kNvfp4A16Sliced_T8_KW8_Vec,     "nvfp4_swiglu_a16_sliced_t8_kw8_vec",    KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  8,  2, 25600, 128, 512,  1, kMaxT, 0.92, 0.56, 0.70, 8),
    mk(kNvfp4A16Simt_T2_W8_R2_Shared,  "nvfp4_swiglu_a16_simt_t2_w8r2",         KernelArchetype::Simt, ActivationPath::A16, 16, 2, 512,  1, 2, 4096, 256, 512, 2, 2, 0.90,  0.04, 0.60, 8),
    mk(kNvfp4A16Sliced_T32_KW4,        "nvfp4_swiglu_a16_sliced_t32_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 256,  4,  2, 37376, 128, 256,  1, kMaxT, 0.91, 0.68, 0.90, 4),
    mk(kNvfp4A16Mma_64x32_K128_RegW,   "nvfp4_swiglu_a16_mma_64x32_k128_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  32,  128, 1, 2, 25600, 128, 128, 1, kMaxT, 0.90, 0.78, 1.00, 4),
    mk(kNvfp4A16Gemv_W8_R2_V16_Staged, "nvfp4_swiglu_a16_gemv_w8r2_v16", KernelArchetype::Gemv,       ActivationPath::A16, 16,  1,   512, 1, 2, 4096,  256, 512, 1, 1,     0.91, 0.01, 0.50, 8),
    mk(kNvfp4A16Gemv_W4_R2_V8_Direct,  "nvfp4_swiglu_a16_gemv_w4r2_v8",  KernelArchetype::Gemv,       ActivationPath::A16, 8,   1,   256, 1, 2, 0,     128, 256, 1, 1,     0.88, 0.01, 0.50, 4),
    mk(kNvfp4SwigluSimt_T4_W4_R2,  "nvfp4_swiglu_a16_simt_t4_w4r2",  KernelArchetype::Simt,       ActivationPath::A16, 8,   4,   512, 1, 2, 0,     128, 512, 2, 4,     0.89, 0.05, 0.60, 4),
    mk(kNvfp4A16Sliced_T16_KW4,        "nvfp4_swiglu_a16_sliced_t16_kw4",KernelArchetype::SlicedKMma, ActivationPath::A16, 16,  16,  256, 4, 2, 20992, 128, 256, 1, kMaxT, 0.92, 0.58, 0.70, 4),
    mk(kNvfp4A16Mma_64x64_K64,         "nvfp4_swiglu_a16_mma_64x64_k64", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  64,  1, 2, 20992, 128, 64,  1, kMaxT, 0.91, 0.82, 1.00, 4),
    mk(kNvfp4A16Mma_64x128_K64_RegW,   "nvfp4_swiglu_a16_mma_64x128_k64_rw", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 128, 64, 1, 2, 37376, 64, 64, 1, kMaxT, 0.92, 0.89, 1.1, 8),
    mk(kNvfp4A16Mma_128x128_K64_RegW,  "nvfp4_swiglu_a16_mma_128x128_k64_rw", KernelArchetype::CpAsyncMma, ActivationPath::A16, 128, 128, 64, 1, 2, 41984, 128, 64, 1, kMaxT, 0.93, 0.92, 1.1, 8),
    mk(kNvfp4A4Mma_T64_R64_K256,       "nvfp4_swiglu_a4_mma_t64_r64_k256", KernelArchetype::CpAsyncMma, ActivationPath::A4, 64, 64, 256, 1, 1, 55296, 128, 256, 1, kMaxT, 0.89, 0.72, 1.1, 8, 768),
    mk(kNvfp4A4Mma_T64_R128_K128,      "nvfp4_swiglu_a4_mma_t64_r128",   KernelArchetype::CpAsyncMma, ActivationPath::A4,  128, 64,  128, 1, 1, 27648, 128, 128, 1, kMaxT, 0.86, 0.65, 1.10, 8, 256),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T128_R128_K256, "nvfp4_swiglu_a4_tma_t128_r128", KernelArchetype::TmaMma, ActivationPath::A4, 128, 128, 256, 1, 1, 79936, 128, 256, 1, kMaxT, 0.93, 0.90, 1.25, 9);  d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T256_R128_K256, "nvfp4_swiglu_a4_tma_t256_r128", KernelArchetype::TmaMma, ActivationPath::A4, 128, 256, 256, 1, 1, 88112, 128, 256, 1, kMaxT, 0.94, 0.94, 1.30, 12); d.supports_raster = true; return d; }(),
});

[[nodiscard]] bool packet_matches_nvfp4_layout(const ActivationPacket* pkt, const Weight& w,
                                               Nvfp4ScaleLayout needed) noexcept {
    if (!pkt || !pkt->opaque_storage.data || pkt->opaque_storage.bytes == 0) { return false; }
    const std::uint32_t kind = common::packet_tag_kind(pkt->opaque_encoding_tag);
    Nvfp4ScaleLayout pkt_layout{};
    if (kind == cuda_detail::kPktTagNvfp4RowMajor) pkt_layout = Nvfp4ScaleLayout::RowMajor;
    else if (kind == cuda_detail::kPktTagNvfp4Tiled128) pkt_layout = Nvfp4ScaleLayout::Tiled128;
    else if (kind == cuda_detail::kPktTagNvfp4Tiled256) pkt_layout = Nvfp4ScaleLayout::Tiled256;
    else return false;
    return pkt_layout == needed &&
           common::packet_tag_scale(pkt->opaque_encoding_tag) == w.input_scale;
}

[[nodiscard]] float nvfp4_alpha(const Weight& w, bool is_a4) noexcept {
    if (w.qtype == QType::NVFP4) {
        return is_a4 ? (1.0F / (w.input_scale * w.weight_scale)) : (1.0F / w.weight_scale);
    }
    return is_a4 ? (w.weight_scale / w.input_scale) : w.weight_scale;
}

template <std::size_t I>
struct Nvfp4LinearSpec {
    static constexpr auto& desc = kDefaultNvfp4Descriptors[I];
    static constexpr auto meta  = sm12x::detail::kernel_meta(QType::NVFP4, desc, 0, 0);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int k) noexcept {
        return sm12x::detail::kernel_meta(QType::NVFP4, desc, k, 0).dynamic_smem_bytes;
    }

    static sm12x::OccLadder probe_occ_variants() {
        if constexpr (desc.act_path == ActivationPath::A4) {
            if constexpr (desc.archetype == KernelArchetype::CpAsyncMma)
                return probe_nvfp4_a4_mma_occ(desc.id);
            return probe_nvfp4_a4_tma_occ(desc.id);
        }
        if constexpr (desc.archetype == KernelArchetype::CpAsyncMma)
            return probe_nvfp4_a16_mma_occ(desc.id);
        return probe_nvfp4_a16_small_occ(desc.id);
    }

    static void launch(const sm12x::LaunchParams& a) {
        auto ws_scope          = a.workspace.scope();
        const bool is_a4       = (desc.act_path == ActivationPath::A4);
        const auto a4_layout   = nvfp4_required_scale_layout(desc.id);
        const auto sched       = make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn,
                                                       desc.bk, a.raster, a.split);
        const std::size_t p_sz = split_k_partial_bytes(sched, a.w.n, a.tokens, desc.bm, desc.bn);

        Nvfp4A4Workspace a4_ws{};
        bool prequantized = false;
        if (is_a4) {
            if (packet_matches_nvfp4_layout(a.packet, a.w, a4_layout)) {
                a4_ws = bind_nvfp4_a4_packet_storage(a.packet->opaque_storage, a.tokens, a.w.k,
                                                     a4_layout);
                prequantized = true;
                if (p_sz > 0) {
                    a4_ws.partials =
                        reinterpret_cast<float*>(a.workspace.alloc_bytes(p_sz, 256).data);
                    a4_ws.partial_bytes = p_sz;
                }
            } else {
                a4_ws = allocate_nvfp4_a4_workspace(a.workspace, a.tokens, a.w.k, a4_layout, p_sz);
            }
        }

        const Nvfp4LaunchArgs args{
            .x               = a.x,
            .codes           = static_cast<const std::uint8_t*>(a.w.qdata),
            .scales          = static_cast<const std::uint8_t*>(a.w.scales),
            .out             = a.output,
            .split           = a.segments,
            .is_split        = a.segments.count != 0,
            .bias            = a.bias,
            .residual        = a.residual,
            .residual_ld     = a.residual_ld,
            .a4_ws           = a4_ws,
            .a4_layout       = a4_layout,
            .a4_prequantized = prequantized,
            .alpha           = nvfp4_alpha(a.w, is_a4),
            .input_scale     = a.w.input_scale,
            .m               = a.w.n,
            .n               = a.tokens,
            .k               = a.w.k,
            .device_id       = a.exec.device_id(),
            .stream          = cuda_stream_of(a.exec),
            .raster          = a.raster,
            .split_k         = a.split,
        };

        const bool ok = dispatch_nvfp4_a16_small(desc.id, args) ||
                        dispatch_nvfp4_a16_mma(desc.id, args) ||
                        dispatch_nvfp4_a4_mma(desc.id, args) ||
                        dispatch_nvfp4_a4_tma(desc.id, args);
        if (!ok) {
            throw std::logic_error("NVFP4 linear dispatch failed for id " +
                                   std::to_string(desc.id));
        }
    }
};

constexpr common::KernelMeta make_swiglu_meta(const KernelDescriptor& d) {
    auto m          = sm12x::detail::kernel_meta(QType::NVFP4, d, 0, 0);
    m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
    return m;
}

template <std::size_t I>
struct Nvfp4SwigluSpec {
    static constexpr auto& desc = kNvfp4SwigluDescriptors[I];
    static constexpr bool packet_output = desc.id == kNvfp4A4Mma_T64_R128_K128 ||
                                          desc.id == kNvfp4A4Tma_T128_R128_K256 ||
                                          desc.id == kNvfp4A4Tma_T256_R128_K256;
    static constexpr auto meta  = make_swiglu_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int k) noexcept {
        return sm12x::detail::kernel_meta(QType::NVFP4, desc, k, 0).dynamic_smem_bytes;
    }

    static sm12x::OccLadder probe_occ_variants() { return probe_nvfp4_swiglu_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        sm12x::detail::launch_swiglu(desc, a);
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_nvfp4_descriptors() noexcept {
    return kDefaultNvfp4Descriptors;
}

} // namespace ninfer::ops::sm12x::nvfp4

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_nvfp4_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<nvfp4::Nvfp4LinearSpec<I>>()...};
    }(std::make_index_sequence<nvfp4::kDefaultNvfp4Descriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<nvfp4::Nvfp4SwigluSpec<I>>()...};
    }(std::make_index_sequence<nvfp4::kNvfp4SwigluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, nvfp4::kDefaultNvfp4Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& d     = nvfp4::kDefaultNvfp4Descriptors[i];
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
