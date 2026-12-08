#include "ops/shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <array>
#include <limits>

namespace ninfer::ops::sm12x::mxfp8 {
namespace {

using common::ActivationPath;
using common::KernelArchetype;
using common::KernelDescriptor;
using common::SplitKCapability;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              ActivationPath path, std::int32_t bm, std::int32_t bn,
                              std::int32_t bk, std::int32_t k_warps, std::int32_t occ,
                              std::int32_t smem, std::int32_t align_m, std::int32_t align_k,
                              std::int32_t min_t, std::int32_t max_t, double bw, double mma, double fix_us,
                              SplitKCapability sk_cap = SplitKCapability::None) {
    return KernelDescriptor{
        .id                = id,
        .name              = name,
        .archetype         = arch,
        .act_path          = path,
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
    };
}

constexpr std::array kDefaultMxfp8Descriptors = std::to_array<KernelDescriptor>({
    // A16 SIMT (T=1..4)
    mk(kMxfp8A16Simt_T1_W8, "mxfp8_a16_simt_t1_w8", KernelArchetype::Gemv, ActivationPath::A16, 8, 1, 512, 1, 1, 0, 1, 32, 1, 1, 0.91, 0.01, 0.5),
    mk(kMxfp8A16Simt_T4_W8, "mxfp8_a16_simt_t4_w8", KernelArchetype::Simt, ActivationPath::A16, 8, 4, 512, 1, 1, 0, 1, 32, 2, 4, 0.90, 0.05, 0.6),
    // A16 Sliced-K MMA (T=1..32)
    mk(kMxfp8A16Sliced_8x1_KW16,     "mxfp8_a16_sliced_8x1_kw16",   KernelArchetype::SlicedKMma, ActivationPath::A16, 8,  1,  2048, 16, 2, 32768, 1, 128, 1, kMaxT,  0.91, 0.45, 0.7),
    mk(kMxfp8A16Sliced_8x2_KW8,      "mxfp8_a16_sliced_8x2_kw8",    KernelArchetype::SlicedKMma, ActivationPath::A16, 8,  2,  1024, 8,  1, 16384, 1, 128, 1, kMaxT,  0.91, 0.50, 0.7),
    mk(kMxfp8A16Sliced_8x4_KW8,      "mxfp8_a16_sliced_8x4_kw8",    KernelArchetype::SlicedKMma, ActivationPath::A16, 8,  4,  1024, 8,  1, 20480, 1, 128, 1, kMaxT, 0.92, 0.54, 0.7),
    mk(kMxfp8A16Sliced_8x4_KW8_K256, "mxfp8_a16_sliced_8x4_kw8_256",KernelArchetype::SlicedKMma, ActivationPath::A16, 8,  4,  2048, 8,  2, 40960, 1, 256, 1, kMaxT, 0.92, 0.56, 0.7),
    mk(kMxfp8A16Sliced_8x8_KW8,      "mxfp8_a16_sliced_8x8_kw8",    KernelArchetype::SlicedKMma, ActivationPath::A16, 8,  8,  1024, 8,  1, 28672, 1, 128, 1, kMaxT, 0.92, 0.58, 0.7),
    mk(kMxfp8A16Sliced_16x8_KW4,     "mxfp8_a16_sliced_16x8_kw4",   KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  4,  2, 24576, 1, 128, 1, kMaxT, 0.92, 0.62, 0.8),
    mk(kMxfp8A16Sliced_16x8_KW8,     "mxfp8_a16_sliced_16x8_kw8",   KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  1024, 8,  1, 36864, 1, 128, 1, kMaxT, 0.92, 0.64, 0.8),
    mk(kMxfp8A16Sliced_16x16_KW2,    "mxfp8_a16_sliced_16x16_kw2",  KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 256,  2,  2, 16384, 1, 128, 1, kMaxT, 0.92, 0.66, 0.8),
    mk(kMxfp8A16Sliced_16x16_KW4,    "mxfp8_a16_sliced_16x16_kw4",  KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 512,  4,  2, 32768, 1, 128, 1, kMaxT, 0.92, 0.68, 0.8),
    mk(kMxfp8A16Sliced_32x8_KW4,     "mxfp8_a16_sliced_32x8_kw4",   KernelArchetype::SlicedKMma, ActivationPath::A16, 32, 8,  512,  4,  2, 32768, 1, 128, 1, kMaxT, 0.92, 0.66, 0.8),
    mk(kMxfp8A16Sliced_32x16_KW4,    "mxfp8_a16_sliced_32x16_kw4",  KernelArchetype::SlicedKMma, ActivationPath::A16, 32, 16, 512,  4,  1, 32768, 1, 128, 1, kMaxT, 0.92, 0.70, 0.8),
    mk(kMxfp8A16Sliced_32x32_KW4,    "mxfp8_a16_sliced_32x32_kw4",  KernelArchetype::SlicedKMma, ActivationPath::A16, 32, 32, 512,  4,  1, 49152, 1, 128, 1, kMaxT, 0.91, 0.72, 0.9),
    // A16 MMA (universal fallback K % 128 == 0 + A16Only engine)
    mk(kMxfp8A16Mma_32x8_K128,   "mxfp8_a16_mma_32x8_k128",   KernelArchetype::CpAsyncMma, ActivationPath::A16, 32, 8,   128, 1, 2, 16384, 1, 128, 1, kMaxT,    0.89, 0.66, 0.9),
    mk(kMxfp8A16Mma_32x32_K128,  "mxfp8_a16_mma_32x32_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 32, 32,  128, 1, 2, 24576, 1, 128, 1, kMaxT, 0.90, 0.75, 1.0),
    mk(kMxfp8A16Mma_64x16_K128,  "mxfp8_a16_mma_64x16_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 16,  128, 1, 3, 24576, 1, 128, 1, kMaxT,    0.90, 0.74, 1.0),
    mk(kMxfp8A16Mma_64x32_K128,  "mxfp8_a16_mma_64x32_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 32,  128, 1, 2, 32768, 1, 128, 1, kMaxT, 0.91, 0.79, 1.0),
    mk(kMxfp8A16Mma_64x64_K128,  "mxfp8_a16_mma_64x64_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 64,  128, 1, 2, 49152, 1, 128, 1, kMaxT, 0.91, 0.83, 1.0),
    mk(kMxfp8A16Mma_64x128_K128, "mxfp8_a16_mma_64x128_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 128, 128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.91, 0.86, 1.1),
    // A8 MMA (MXFP8 Tensor Core)
    mk(kMxfp8A8Mma_32x8_K128,    "mxfp8_a8_mma_32x8_k128",    KernelArchetype::CpAsyncMma, ActivationPath::A8, 32,  8,   128, 1, 2, 12288, 1, 128, 1, kMaxT,    0.88, 0.55, 1.0),
    mk(kMxfp8A8Mma_32x32_K128,   "mxfp8_a8_mma_32x32_k128",   KernelArchetype::CpAsyncMma, ActivationPath::A8, 32,  32,  128, 1, 2, 16384, 1, 128, 1, kMaxT, 0.87, 0.62, 1.1),
    mk(kMxfp8A8Mma_64x64_K128,   "mxfp8_a8_mma_64x64_k128",   KernelArchetype::CpAsyncMma, ActivationPath::A8, 64,  64,  128, 1, 2, 32768, 1, 128, 1, kMaxT, 0.90, 0.76, 1.1),
    mk(kMxfp8A8Mma_64x128_K128,  "mxfp8_a8_mma_64x128_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A8, 64,  128, 128, 1, 1, 49152, 1, 128, 1, kMaxT, 0.91, 0.82, 1.1),
    mk(kMxfp8A8Mma_128x128_K128, "mxfp8_a8_mma_128x128_k128", KernelArchetype::CpAsyncMma, ActivationPath::A8, 128, 128, 128, 1, 1, 65536, 1, 128, 1, kMaxT, 0.91, 0.86, 1.2),
    // A8 TMA MMA (MXFP8 Tensor Core + UE8M0 TMA scales)
    mk(kMxfp8A8Tma_16x64_K256,      "mxfp8_a8_tma_16x64_k256",     KernelArchetype::TmaMma, ActivationPath::A8, 16,  64,  256, 1, 1, 49152, 1, 256, 1, kMaxT, 0.91, 0.72, 1.2, SplitKCapability::Both),
    mk(kMxfp8A8Tma_32x32_K256,      "mxfp8_a8_tma_32x32_k256",     KernelArchetype::TmaMma, ActivationPath::A8, 32,  32,  256, 1, 1, 40960, 1, 256, 1, kMaxT, 0.91, 0.72, 1.2, SplitKCapability::Both),
    mk(kMxfp8A8Tma_32x128_K256,     "mxfp8_a8_tma_32x128_k256",    KernelArchetype::TmaMma, ActivationPath::A8, 32,  128, 256, 1, 1, 81920, 1, 256, 1, kMaxT, 0.92, 0.82, 1.2, SplitKCapability::Both),
    mk(kMxfp8A8Tma_48x64_K256,      "mxfp8_a8_tma_48x64_k256",     KernelArchetype::TmaMma, ActivationPath::A8, 48,  64,  256, 1, 1, 65536, 1, 256, 1, kMaxT, 0.92, 0.82, 1.2, SplitKCapability::Both),
    mk(kMxfp8A8Tma_64x64_K128_S2,   "mxfp8_a8_tma_64x64_k128_s2",  KernelArchetype::TmaMma, ActivationPath::A8, 64,  64,  128, 1, 1, 40960, 1, 128, 1, kMaxT, 0.92, 0.84, 1.2, SplitKCapability::Both),
    mk(kMxfp8A8Tma_64x64_K128_S3,   "mxfp8_a8_tma_64x64_k128_s3",  KernelArchetype::TmaMma, ActivationPath::A8, 64,  64,  128, 1, 1, 57344, 1, 128, 1, kMaxT, 0.93, 0.85, 1.2, SplitKCapability::Both),
    mk(kMxfp8A8Tma_64x64_K256,      "mxfp8_a8_tma_64x64_k256",     KernelArchetype::TmaMma, ActivationPath::A8, 64,  64,  256, 1, 1, 81920, 1, 256, 1, kMaxT, 0.93, 0.86, 1.2, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_64x128_K128_S3,  "mxfp8_a8_tma_64x128_k128_s3", KernelArchetype::TmaMma, ActivationPath::A8, 64,  128, 128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.93, 0.89, 1.3, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_128x64_K128_S3,  "mxfp8_a8_tma_128x64_k128_s3", KernelArchetype::TmaMma, ActivationPath::A8, 128, 64,  128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.93, 0.89, 1.3, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_128x128_K128_S2, "mxfp8_a8_tma_128x128_k128_s2",KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.94, 0.92, 1.3, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_128x128_K128_RG8,"mxfp8_a8_tma_128x128_k128_rg8",KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.94, 0.92, 1.3, SplitKCapability::Both),
    mk(kMxfp8A8Tma_128x192_K128,    "mxfp8_a8_tma_128x192_k128",   KernelArchetype::TmaMma, ActivationPath::A8, 128, 192, 128, 1, 1, 90112, 1, 128, 1, kMaxT, 0.94, 0.93, 1.3, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_192x128_K128_RG2,"mxfp8_a8_tma_192x128_k128_rg2",KernelArchetype::TmaMma, ActivationPath::A8, 192, 128, 128, 1, 1, 90112, 1, 128, 1, kMaxT, 0.94, 0.94, 1.3, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_192x128_K128_RG8,"mxfp8_a8_tma_192x128_k128_rg8",KernelArchetype::TmaMma, ActivationPath::A8, 192, 128, 128, 1, 1, 90112, 1, 128, 1, kMaxT, 0.94, 0.94, 1.3, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_192x128_K128_RG4,"mxfp8_a8_tma_192x128_k128_rg4",KernelArchetype::TmaMma, ActivationPath::A8, 192, 128, 128, 1, 1, 90112, 1, 128, 1, kMaxT, 0.94, 0.95, 1.3, SplitKCapability::Uniform),
    mk(kMxfp8A8Tma_128x128_K128_S3_LDG, "mxfp8_a8_tma_128x128_k128_s3_ldg", KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 98352, 1, 128, 1, kMaxT, 0.94, 0.94, 1.3, SplitKCapability::Both),
    mk(kMxfp8A8Tma_256x96_K128_S2_LDG,  "mxfp8_a8_tma_256x96_k128_s2_ldg",  KernelArchetype::TmaMma, ActivationPath::A8, 256,  96, 128, 1, 1, 90144, 1, 128, 1, kMaxT, 0.95, 0.96, 1.3, SplitKCapability::Both),
    mk(kMxfp8A8Tma_96x256_K128_S2_LDG,  "mxfp8_a8_tma_96x256_k128_s2_ldg",  KernelArchetype::TmaMma, ActivationPath::A8,  96, 256, 128, 1, 1, 90144, 1, 128, 1, kMaxT, 0.95, 0.96, 1.3, SplitKCapability::Both),
    mk(kMxfp8A8Tma_192x128_K128_S2_LDG, "mxfp8_a8_tma_192x128_k128_s2_ldg", KernelArchetype::TmaMma, ActivationPath::A8, 192, 128, 128, 1, 1, 81952, 1, 128, 1, kMaxT, 0.95, 0.95, 1.3, SplitKCapability::Both),
    mk(kMxfp8A8Tma_128x192_K128_S2_LDG, "mxfp8_a8_tma_128x192_k128_s2_ldg", KernelArchetype::TmaMma, ActivationPath::A8, 128, 192, 128, 1, 1, 81952, 1, 128, 1, kMaxT, 0.95, 0.95, 1.3, SplitKCapability::Uniform),
});

} // namespace

std::span<const common::KernelDescriptor> default_mxfp8_descriptors() noexcept {
    return kDefaultMxfp8Descriptors;
}

} // namespace ninfer::ops::sm12x::mxfp8
