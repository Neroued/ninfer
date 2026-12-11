#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <array>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

using common::ActivationPath;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              ActivationPath path, std::int32_t bm, std::int32_t bn,
                              std::int32_t bk, std::int32_t k_warps, std::int32_t occ,
                              std::int32_t smem, std::int32_t m_align, std::int32_t k_align,
                              std::int32_t min_t, std::int32_t max_t, double eta_bw,
                              double eta_tc, double overhead_us, std::int32_t fixed_sk = 1,
                              std::int32_t min_k = 0) {
    return KernelDescriptor{
        .id                    = id,
        .name                  = name,
        .archetype             = arch,
        .act_path              = path,
        .split_k_cap           = common::SplitKCapability::None,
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
        .fixed_split_k         = fixed_sk,
    };
}

constexpr std::int32_t kMaxT = 1000000000;

constexpr std::array kDefaultNvfp4Descriptors = std::to_array<KernelDescriptor>({
    // A16 GEMV (T=1)
    mk(kNvfp4A16Gemv_W4_R2_V16_Staged, "nvfp4_a16_gemv_w4r2_v16",        KernelArchetype::Gemv, ActivationPath::A16, 2, 1, 512, 4, 2, 2048, 128, 512, 1, 1, 0.90, 0.01, 0.5),
    mk(kNvfp4A16Gemv_W8_R2_V16_Staged, "nvfp4_a16_gemv_w8r2_v16",        KernelArchetype::Gemv, ActivationPath::A16, 2, 1, 1024, 8, 2, 4096, 128, 1024, 1, 1, 0.91, 0.01, 0.5),
    mk(kNvfp4A16Gemv_W8_R4_V16_Staged, "nvfp4_a16_gemv_w8r4_v16",        KernelArchetype::Gemv, ActivationPath::A16, 4, 1, 1024, 8, 2, 8192, 128, 1024, 1, 1, 0.91, 0.01, 0.5),
    mk(kNvfp4A16Gemv_W4_R4_V16_Direct, "nvfp4_a16_gemv_w4r4_v16_direct", KernelArchetype::Gemv, ActivationPath::A16, 4, 1, 512, 4, 2, 0,    128, 512, 1, 1, 0.89, 0.01, 0.5),
    mk(kNvfp4A16Gemv_W4_R2_V8_Direct,  "nvfp4_a16_gemv_w4r2_v8_direct",  KernelArchetype::Gemv, ActivationPath::A16, 2, 1, 256, 4, 2, 0,    128, 256, 1, 1, 0.88, 0.01, 0.5),
    mk(kNvfp4A16Gemv_W8_R2_V16_Stream, "nvfp4_a16_gemv_w8r2_v16_stream", KernelArchetype::Gemv, ActivationPath::A16, 2, 1, 1024, 8, 2, 4096, 128, 1024, 1, 1, 0.91, 0.01, 0.5),
    // A16 SIMT (T=2..4)
    mk(kNvfp4A16Simt_T2_W8_R2_Shared,  "nvfp4_a16_simt_t2_w8r2",         KernelArchetype::Simt, ActivationPath::A16, 2, 2, 1024, 8, 1, 4096, 128, 1024, 2, 2, 0.90, 0.04, 0.6),
    mk(kNvfp4A16Simt_T2_W4_R2_Packed,  "nvfp4_a16_simt_t2_w4r2",         KernelArchetype::Simt, ActivationPath::A16, 2, 2, 512,  4, 1, 2048, 128, 512,  2, 2, 0.89, 0.04, 0.6),
    mk(kNvfp4A16Simt_T2_R4_W2_Staged,  "nvfp4_a16_simt_t2_r4w2_staged",  KernelArchetype::Simt, ActivationPath::A16, 4, 2, 512,  2, 1, 4096, 128, 512,  2, 2, 0.91, 0.04, 0.6),
    mk(kNvfp4A16Simt_T4_W8_R2_Shared,  "nvfp4_a16_simt_t4_w8r2",         KernelArchetype::Simt, ActivationPath::A16, 2, 4, 1024, 8, 1, 8192, 128, 1024, 2, 4, 0.90, 0.06, 0.6),
    mk(kNvfp4A16Simt_T4_W4_R2_Packed,  "nvfp4_a16_simt_t4_w4r2",         KernelArchetype::Simt, ActivationPath::A16, 2, 4, 512,  4, 1, 4096, 128, 512,  2, 4, 0.89, 0.06, 0.6),
    // A16 Sliced-K MMA (T=2..64)
    mk(kNvfp4A16Sliced_T8_KW16,   "nvfp4_a16_sliced_t8_kw16",   KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  1024, 16, 1, 49152, 128, 1024, 1, kMaxT, 0.91, 0.55, 0.7),
    mk(kNvfp4A16Sliced_T8_KW8,    "nvfp4_a16_sliced_t8_kw8",    KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  8,  2, 32768, 128, 512,  1, kMaxT, 0.91, 0.55, 0.7),
    mk(kNvfp4A16Sliced_T8_KW8_Vec,"nvfp4_a16_sliced_t8_kw8_vec",KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  8,  2, 32768, 128, 512,  1, kMaxT, 0.92, 0.56, 0.7),
    mk(kNvfp4A16Sliced_T16_KW16,  "nvfp4_a16_sliced_t16_kw16",  KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 1024, 16, 1, 65536, 128, 1024, 1, kMaxT, 0.91, 0.62, 0.8),
    mk(kNvfp4A16Sliced_T16_KW8,   "nvfp4_a16_sliced_t16_kw8",   KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 512,  8,  2, 40960, 128, 512,  1, kMaxT, 0.92, 0.62, 0.8),
    mk(kNvfp4A16Sliced_T16_KW4,        "nvfp4_a16_sliced_t16_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 256,  4, 2, 20992, 16, 256,  1, kMaxT,  0.94, 0.36, 0.7),
    mk(kNvfp4A16Sliced_T32_KW8,   "nvfp4_a16_sliced_t32_kw8",   KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 512,  8,  1, 65536, 128, 512,  1, kMaxT, 0.91, 0.68, 0.9),
    mk(kNvfp4A16Sliced_T32_KW4,   "nvfp4_a16_sliced_t32_kw4",   KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 256,  4,  2, 32768, 128, 256,  1, kMaxT, 0.91, 0.68, 0.9),
    mk(kNvfp4A16Sliced_T64_KW2,   "nvfp4_a16_sliced_t64_kw2",   KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 64, 128,  2,  2, 32768, 128, 128,  1, kMaxT, 0.90, 0.72, 1.0),
    // A16 MMA (RegisterWeights=true + universal K % 64 == 0 fallback + NVFP4_MUL large-T!)
    mk(kNvfp4A16Mma_32x32_K64,        "nvfp4_a16_mma_32x32_k64",       KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32,  64,  1, 2, 24576, 128, 64,  1, kMaxT, 0.86, 0.65, 1.0),
    mk(kNvfp4A16Mma_32x32_K128_RegW,  "nvfp4_a16_mma_32x32_k128_rw",   KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32,  128, 1, 2, 24576, 128, 128, 1, kMaxT, 0.90, 0.76, 1.0),
    mk(kNvfp4A16Mma_32x64_K128,       "nvfp4_a16_mma_32x64_k128",      KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  64,  128, 1, 3, 28672, 128, 128, 1, kMaxT, 0.89, 0.76, 1.0),
    mk(kNvfp4A16Mma_64x24_K128_RegW,  "nvfp4_a16_mma_64x24_k128_rw",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  24,  128, 1, 2, 32768, 64,  128, 1, kMaxT,   0.92, 0.78, 0.9),
    mk(kNvfp4A16Mma_64x32_K128_RegW,  "nvfp4_a16_mma_64x32_k128_rw",   KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  32,  128, 1, 2, 28672, 128, 128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kNvfp4A16Mma_64x64_K64,        "nvfp4_a16_mma_64x64_k64_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  64,  1, 2, 24576, 128, 64,  1, kMaxT, 0.91, 0.82, 1.0),
    mk(kNvfp4A16Mma_64x64_K128_RegW,  "nvfp4_a16_mma_64x64_k128_rw",   KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  128, 1, 2, 45056, 128, 128, 1, kMaxT, 0.92, 0.85, 1.0),
    mk(kNvfp4A16Mma_64x96_K64_RegW,   "nvfp4_a16_mma_64x96_k64_rw",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  96,  64,  1, 2, 32768, 128, 64,  1, kMaxT, 0.91, 0.86, 1.0),
    mk(kNvfp4A16Mma_64x128_K64_RegW,  "nvfp4_a16_mma_64x128_k64_rw",   KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  128, 64,  1, 2, 40960, 128, 64,  1, kMaxT, 0.92, 0.89, 1.1),
    mk(kNvfp4A16Mma_64x128_K64_RG8,   "nvfp4_a16_mma_64x128_k64_rg8",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  128, 64,  1, 2, 40960, 128, 64,  1, kMaxT, 0.92, 0.90, 1.1),
    mk(kNvfp4A16Mma_128x128_K64_RegW, "nvfp4_a16_mma_128x128_k64_rw8", KernelArchetype::CpAsyncMma, ActivationPath::A16, 128, 128, 64,  1, 2, 49152, 128, 64,  1, kMaxT, 0.93, 0.92, 1.1),
    // A4 MMA (FP4 Tensor Core, RowMajor scales, PDL-chained; min_k = kBlockK * kStages)
    mk(kNvfp4A4Mma_T16_R128_K256,      "nvfp4_a4_mma_t16_r128_k256",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 16,  256, 1, 1, 49152, 128, 256, 1, kMaxT,    0.85, 0.45, 1.0, 1, 512),
    mk(kNvfp4A4Mma_T16_R64_K512,       "nvfp4_a4_mma_t16_r64_k512",       KernelArchetype::CpAsyncMma, ActivationPath::A4, 64,  16,  512, 1, 2, 49152, 128, 512, 1, kMaxT,    0.87, 0.48, 1.0, 1, 1024),
    mk(kNvfp4A4Mma_T32_R128_K256,      "nvfp4_a4_mma_t32_r128_k256",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 32,  256, 1, 1, 57344, 128, 256, 1, kMaxT,    0.87, 0.58, 1.0, 1, 512),
    mk(kNvfp4A4Mma_T32_R64_K256,       "nvfp4_a4_mma_t32_r64_k256",       KernelArchetype::CpAsyncMma, ActivationPath::A4, 64,  32,  256, 1, 2, 49152, 128, 256, 1, kMaxT,    0.88, 0.60, 1.0, 1, 768),
    mk(kNvfp4A4Mma_T64_R128_K256,      "nvfp4_a4_mma_t64_r128_k256",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 64,  256, 1, 1, 65536, 128, 256, 1, kMaxT,   0.89, 0.72, 1.1, 1, 512),
    mk(kNvfp4A4Mma_T64_R64_K256,       "nvfp4_a4_mma_t64_r64_k256",       KernelArchetype::CpAsyncMma, ActivationPath::A4, 64,  64,  256, 1, 1, 57344, 128, 256, 1, kMaxT,   0.89, 0.72, 1.1, 1, 768),
    mk(kNvfp4A4Mma_T128_R128_K256_S2,  "nvfp4_a4_mma_t128_r128_k256_s2",  KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 128, 256, 1, 1, 81920, 128, 256, 1, kMaxT,   0.90, 0.78, 1.2, 1, 512),
    mk(kNvfp4A4Mma_T128_R128_K256_Res, "nvfp4_a4_mma_t128_r128_k256_res", KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 128, 256, 1, 2, 40960, 128, 256, 1, kMaxT,   0.91, 0.80, 1.1, 1, 256),
    mk(kNvfp4A4Mma_T32_R128_K64,       "nvfp4_a4_mma_t32_r128_k64",       KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 32,  64,  1, 1, 24576, 128, 64,  1, kMaxT, 0.84, 0.50, 1.0, 1, 128),
    mk(kNvfp4A4Mma_T64_R128_K128,      "nvfp4_a4_mma_t64_r128_k128",      KernelArchetype::CpAsyncMma, ActivationPath::A4, 128, 64,  128, 1, 1, 36864, 128, 128, 1, kMaxT, 0.86, 0.65, 1.1, 1, 256),
    // A4 TMA MMA (FP4 Tensor Core, Tiled128 / Tiled256 scales, K % 256 == 0, L2_128B)
    []() constexpr { auto d = mk(kNvfp4A4Tma_T128_R128_K256,     "nvfp4_a4_tma_t128_r128_k256",     KernelArchetype::TmaMma, ActivationPath::A4, 128, 128, 256, 1, 1, 98304, 128, 256,  1, kMaxT, 0.92, 0.86, 1.3); d.split_k_cap = common::SplitKCapability::Uniform; return d; }(),
    []() constexpr { auto d = mk(kNvfp4A4Tma_T256_R128_K256,     "nvfp4_a4_tma_t256_r128_k256",     KernelArchetype::TmaMma, ActivationPath::A4, 128, 256, 256, 1, 1, 98304, 128, 256,  1, kMaxT, 0.92, 0.92, 1.4); d.split_k_cap = common::SplitKCapability::Uniform; return d; }(),
    mk(kNvfp4A4Tma_T128_R128_K256_SK2, "nvfp4_a4_tma_t128_r128_k256_sk2", KernelArchetype::TmaMma, ActivationPath::A4, 128, 128, 256, 1, 1, 98304, 128, 512,  1, kMaxT,   0.90, 0.84, 2.2, 2),
    mk(kNvfp4A4Tma_T128_R128_K256_SK4, "nvfp4_a4_tma_t128_r128_k256_sk4", KernelArchetype::TmaMma, ActivationPath::A4, 128, 128, 256, 1, 1, 98304, 128, 1024, 1, kMaxT,   0.88, 0.82, 2.8, 4),
    mk(kNvfp4A4Tma_T256_R128_K256_SK2, "nvfp4_a4_tma_t256_r128_k256_sk2", KernelArchetype::TmaMma, ActivationPath::A4, 128, 256, 256, 1, 1, 98304, 128, 512,  1, kMaxT,   0.90, 0.90, 2.3, 2),
});

} // namespace

std::span<const sm12x::KernelDescriptor> default_nvfp4_descriptors() noexcept {
    return kDefaultNvfp4Descriptors;
}

} // namespace ninfer::ops::sm12x::nvfp4
