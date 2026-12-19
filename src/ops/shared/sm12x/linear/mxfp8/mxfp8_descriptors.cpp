#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_module_internal.h"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::sm12x::mxfp8 {
namespace {

using common::ActivationPath;
using common::SplitKCapability;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              ActivationPath path, std::int32_t bm, std::int32_t bn,
                              std::int32_t bk, std::int32_t k_warps, std::int32_t occ,
                              std::int32_t smem, std::int32_t align_m, std::int32_t align_k,
                              std::int32_t min_t, std::int32_t max_t, double bw, double mma,
                              double fix_us, SplitKCapability sk_cap = SplitKCapability::None,
                              std::int32_t warps = 0) {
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
        .warps_per_cta     = warps,
    };
}

constexpr std::array kDefaultMxfp8Descriptors = std::to_array<KernelDescriptor>({
    // A16 SIMT (T=1..4)
    mk(kMxfp8A16Simt_T1_W8, "mxfp8_a16_simt_t1_w8", KernelArchetype::Gemv, ActivationPath::A16, 8, 1, 512, 1, 1, 0, 1, 128, 1, 1, 0.91, 0.01, 0.5, SplitKCapability::None, 8),
    mk(kMxfp8A16Simt_T4_W8, "mxfp8_a16_simt_t4_w8", KernelArchetype::Simt, ActivationPath::A16, 8, 4, 512, 1, 1, 0, 1, 128, 2, 4, 0.90, 0.04, 0.6, SplitKCapability::None, 8),
    // A16 Sliced-K MMA (T=1..32)
    mk(kMxfp8A16Sliced_8x1_KW16,        "mxfp8_a16_sliced_8x1_kw16",       KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  1, 2048, 16, 2, 32768, 1, 128, 1, kMaxT, 0.91, 0.45, 0.7, SplitKCapability::None, 16),
    mk(kMxfp8A16Sliced_8x2_KW8,         "mxfp8_a16_sliced_8x2_kw8",        KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  2, 1024,  8, 3, 25088, 1, 128, 1, kMaxT, 0.92, 0.52, 0.7, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_8x2_KW8_K256,    "mxfp8_a16_sliced_8x2_kw8_256",    KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  2, 2048,  8, 3, 25088, 1, 256, 1, kMaxT, 0.92, 0.54, 0.7, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_8x4_KW8,         "mxfp8_a16_sliced_8x4_kw8",        KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  4, 1024,  8, 2, 33280, 1, 128, 1, kMaxT, 0.92, 0.55, 0.7, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_8x4_KW8_K256,    "mxfp8_a16_sliced_8x4_kw8_256",    KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  4, 2048,  8, 1, 66560, 1, 256, 1, kMaxT, 0.92, 0.56, 0.7, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_8x4_KW8_K256_S1, "mxfp8_a16_sliced_8x4_kw8_256_s1", KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  4, 2048,  8, 3, 33280, 1, 256, 1, kMaxT, 0.92, 0.56, 0.7, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_8x8_KW8_K256,    "mxfp8_a16_sliced_8x8_kw8_256",    KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  8, 2048,  8, 2, 49664, 1, 256, 1, kMaxT, 0.92, 0.58, 0.7, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_8x8_KW8,         "mxfp8_a16_sliced_8x8_kw8",        KernelArchetype::SlicedKMma, ActivationPath::A16,  8,  8, 1024,  8, 1, 28672, 1, 128, 1, kMaxT, 0.92, 0.58, 0.7, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_16x8_KW4,        "mxfp8_a16_sliced_16x8_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16,  8,  512,  4, 2, 24576, 1, 128, 1, kMaxT, 0.92, 0.62, 0.8, SplitKCapability::None,  4),
    mk(kMxfp8A16Sliced_16x8_KW8,        "mxfp8_a16_sliced_16x8_kw8",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16,  8, 1024,  8, 2, 33280, 1, 128, 1, kMaxT, 0.92, 0.63, 0.8, SplitKCapability::None,  8),
    mk(kMxfp8A16Sliced_16x16_KW2,       "mxfp8_a16_sliced_16x16_kw2",      KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16,  256,  2, 2, 16384, 1, 128, 1, kMaxT, 0.92, 0.66, 0.8, SplitKCapability::None,  2),
    mk(kMxfp8A16Sliced_16x16_KW4,       "mxfp8_a16_sliced_16x16_kw4",      KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16,  512,  4, 2, 32768, 1, 128, 1, kMaxT, 0.92, 0.68, 0.8, SplitKCapability::None,  4),
    mk(kMxfp8A16Sliced_32x8_KW4,        "mxfp8_a16_sliced_32x8_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 32,  8,  512,  4, 2, 32768, 1, 128, 1, kMaxT, 0.92, 0.66, 0.8, SplitKCapability::None,  4),
    mk(kMxfp8A16Sliced_32x16_KW4,       "mxfp8_a16_sliced_32x16_kw4",      KernelArchetype::SlicedKMma, ActivationPath::A16, 32, 16,  512,  4, 1, 32768, 1, 128, 1, kMaxT, 0.92, 0.70, 0.8, SplitKCapability::None,  4),
    mk(kMxfp8A16Sliced_32x32_KW4,       "mxfp8_a16_sliced_32x32_kw4",      KernelArchetype::SlicedKMma, ActivationPath::A16, 32, 32,  512,  4, 1, 49152, 1, 128, 1, kMaxT, 0.91, 0.72, 0.9, SplitKCapability::None,  4),
    // A16 MMA (universal fallback K % 128 == 0 + A16Only engine)
    mk(kMxfp8A16Mma_32x8_K128,   "mxfp8_a16_mma_32x8_k128",   KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,   8, 128, 1, 4, 20736, 1, 128, 1, kMaxT, 0.89, 0.68, 0.9, SplitKCapability::None, 2),
    mk(kMxfp8A16Mma_32x32_K128,  "mxfp8_a16_mma_32x32_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32, 128, 1, 2, 24576, 1, 128, 1, kMaxT, 0.90, 0.75, 1.0, SplitKCapability::None, 4),
    mk(kMxfp8A16Mma_64x16_K128,  "mxfp8_a16_mma_64x16_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  16, 128, 1, 1, 54016, 1, 128, 1, kMaxT, 0.90, 0.74, 1.0, SplitKCapability::None, 4),
    mk(kMxfp8A16Mma_64x32_K128,  "mxfp8_a16_mma_64x32_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  32, 128, 1, 2, 32768, 1, 128, 1, kMaxT, 0.91, 0.79, 1.0, SplitKCapability::None, 4),
    mk(kMxfp8A16Mma_64x64_K128,  "mxfp8_a16_mma_64x64_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64, 128, 1, 2, 49152, 1, 128, 1, kMaxT, 0.91, 0.83, 1.0, SplitKCapability::None, 8),
    mk(kMxfp8A16Mma_64x128_K128, "mxfp8_a16_mma_64x128_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 128, 128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.91, 0.86, 1.1, SplitKCapability::None, 8),
    // A8 MMA (MXFP8 Tensor Core, K % 128 == 0)
    mk(kMxfp8A8Mma_32x8_K128,  "mxfp8_a8_mma_32x8_k128",  KernelArchetype::CpAsyncMma, ActivationPath::A8, 32,  8, 128, 1, 2, 12288, 1, 128, 1, kMaxT, 0.88, 0.55, 1.0, SplitKCapability::None, 2),
    mk(kMxfp8A8Mma_32x32_K128, "mxfp8_a8_mma_32x32_k128", KernelArchetype::CpAsyncMma, ActivationPath::A8, 32, 32, 128, 1, 2, 16384, 1, 128, 1, kMaxT, 0.87, 0.62, 1.1, SplitKCapability::None, 4),
    mk(kMxfp8A8Mma_64x64_K128, "mxfp8_a8_mma_64x64_k128", KernelArchetype::CpAsyncMma, ActivationPath::A8, 64, 64, 128, 1, 1, 33792, 1, 128, 1, kMaxT, 0.89, 0.72, 1.1, SplitKCapability::None, 8),
    // A8 TMA MMA (MXFP8 Tensor Core + UE8M0 TMA / async cp.async / LDG scales; all support Both Split-K)
    mk(kMxfp8A8Tma_16x64_K256,         "mxfp8_a8_tma_16x64_k256",         KernelArchetype::TmaMma, ActivationPath::A8,  16,  64, 256, 1, 1, 49152, 1, 256, 1, kMaxT, 0.91, 0.72, 1.2, SplitKCapability::Both,  3),
    mk(kMxfp8A8Tma_32x32_K256,         "mxfp8_a8_tma_32x32_k256",         KernelArchetype::TmaMma, ActivationPath::A8,  32,  32, 256, 1, 1, 40960, 1, 256, 1, kMaxT, 0.91, 0.72, 1.2, SplitKCapability::Both,  5),
    mk(kMxfp8A8Tma_32x64_K128_S2,      "mxfp8_a8_tma_32x64_k128_s2",      KernelArchetype::TmaMma, ActivationPath::A8,  32,  64, 128, 1, 3, 27712, 1, 128, 1, kMaxT, 0.92, 0.82, 1.1, SplitKCapability::Both,  5),
    mk(kMxfp8A8Tma_32x128_K128_S2,     "mxfp8_a8_tma_32x128_k128_s2",     KernelArchetype::TmaMma, ActivationPath::A8,  32, 128, 128, 1, 2, 46144, 1, 128, 1, kMaxT, 0.93, 0.86, 1.1, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_32x128_K256,        "mxfp8_a8_tma_32x128_k256",        KernelArchetype::TmaMma, ActivationPath::A8,  32, 128, 256, 1, 1, 81920, 1, 256, 1, kMaxT, 0.92, 0.82, 1.2, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_48x64_K256,         "mxfp8_a8_tma_48x64_k256",         KernelArchetype::TmaMma, ActivationPath::A8,  48,  64, 256, 1, 1, 65536, 1, 256, 1, kMaxT, 0.92, 0.82, 1.2, SplitKCapability::Both,  7),
    mk(kMxfp8A8Tma_64x64_K128_S2,      "mxfp8_a8_tma_64x64_k128_s2",      KernelArchetype::TmaMma, ActivationPath::A8,  64,  64, 128, 1, 2, 40960, 1, 128, 1, kMaxT, 0.92, 0.84, 1.2, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_64x64_K128_S3,      "mxfp8_a8_tma_64x64_k128_s3",      KernelArchetype::TmaMma, ActivationPath::A8,  64,  64, 128, 1, 1, 57344, 1, 128, 1, kMaxT, 0.93, 0.85, 1.2, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_64x64_K256,         "mxfp8_a8_tma_64x64_k256",         KernelArchetype::TmaMma, ActivationPath::A8,  64,  64, 256, 1, 1, 69696, 1, 256, 1, kMaxT, 0.92, 0.87, 1.2, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_64x128_K128_S3,     "mxfp8_a8_tma_64x128_k128_s3",     KernelArchetype::TmaMma, ActivationPath::A8,  64, 128, 128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.93, 0.89, 1.3, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_128x64_K128_S3,     "mxfp8_a8_tma_128x64_k128_s3",     KernelArchetype::TmaMma, ActivationPath::A8, 128,  64, 128, 1, 1, 81920, 1, 128, 1, kMaxT, 0.93, 0.89, 1.3, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_128x128_K128_S2,    "mxfp8_a8_tma_128x128_k128_s2",    KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 73792, 1, 128, 1, kMaxT, 0.94, 0.93, 1.3, SplitKCapability::Both,  9),
    // Preserved async cp.async-scale 128x128 variant (no K % 512 TMA-scale restriction, RG8 raster).
    mk(kMxfp8A8Tma_128x128_K128_RG8,   "mxfp8_a8_tma_128x128_k128_rg8",   KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 67616, 1, 128, 1, kMaxT, 0.94, 0.92, 1.3, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_128x128_K128_W64,   "mxfp8_a8_tma_128x128_k128_w64",   KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 67616, 1, 128, 1, kMaxT, 0.93, 0.91, 1.3, SplitKCapability::Both,  5),
    mk(kMxfp8A8Tma_128x128_K128_S3_LDG,"mxfp8_a8_tma_128x128_k128_s3_ldg",KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 98352, 1, 128, 1, kMaxT, 0.88, 0.84, 1.4, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_128x192_K128,       "mxfp8_a8_tma_128x192_k128",       KernelArchetype::TmaMma, ActivationPath::A8, 128, 192, 128, 1, 1, 92224, 1, 128, 1, kMaxT, 0.94, 0.93, 1.3, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_128x192_K128_S2_LDG,"mxfp8_a8_tma_128x192_k128_s2_ldg",KernelArchetype::TmaMma, ActivationPath::A8, 128, 192, 128, 1, 1, 81952, 1, 128, 1, kMaxT, 0.88, 0.85, 1.4, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_192x128_K128,       "mxfp8_a8_tma_192x128_k128",       KernelArchetype::TmaMma, ActivationPath::A8, 192, 128, 128, 1, 1, 92224, 1, 128, 1, kMaxT, 0.94, 0.94, 1.3, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_192x128_K128_S2_LDG,"mxfp8_a8_tma_192x128_k128_s2_ldg",KernelArchetype::TmaMma, ActivationPath::A8, 192, 128, 128, 1, 1, 81952, 1, 128, 1, kMaxT, 0.88, 0.85, 1.4, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_256x96_K128_S2_LDG, "mxfp8_a8_tma_256x96_k128_s2_ldg", KernelArchetype::TmaMma, ActivationPath::A8, 256,  96, 128, 1, 1, 90144, 1, 128, 1, kMaxT, 0.88, 0.85, 1.4, SplitKCapability::Both,  9),
    mk(kMxfp8A8Tma_96x256_K128_S2_LDG, "mxfp8_a8_tma_96x256_k128_s2_ldg", KernelArchetype::TmaMma, ActivationPath::A8,  96, 256, 128, 1, 1, 90144, 1, 128, 1, kMaxT, 0.88, 0.85, 1.4, SplitKCapability::Both,  9),
    // Cooperative 8-warp (256-thread, 255-reg) BK=64 3-stage TMA MMA tiles (K % 128 == 0)
    mk(kMxfp8A8Tma_96x128_K64_S3,      "mxfp8_a8_tma_96x128_k64_s3",      KernelArchetype::TmaMma, ActivationPath::A8,  96, 128, 128, 1, 1, 50256, 1, 128, 1, kMaxT, 0.95, 0.96, 1.1, SplitKCapability::Both,  8),
    mk(kMxfp8A8Tma_128x128_K64_S3,     "mxfp8_a8_tma_128x128_k64_s3",     KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 57424, 1, 128, 1, kMaxT, 0.95, 0.97, 1.1, SplitKCapability::Both,  8),
    mk(kMxfp8A8Tma_256x128_K64_S3,     "mxfp8_a8_tma_256x128_k64_s3",     KernelArchetype::TmaMma, ActivationPath::A8, 256, 128, 128, 1, 1, 86096, 1, 128, 1, kMaxT, 0.95, 0.98, 1.2, SplitKCapability::Both,  8),
    mk(kMxfp8A8Tma_128x256_K64_S3,     "mxfp8_a8_tma_128x256_k64_s3",     KernelArchetype::TmaMma, ActivationPath::A8, 128, 256, 128, 1, 1, 86096, 1, 128, 1, kMaxT, 0.95, 0.98, 1.2, SplitKCapability::Both,  8),
});

// Only the large MMA and TMA packet producers instantiate packet epilogues.
constexpr std::array kMxfp8SwigluDescriptors = std::to_array<KernelDescriptor>({
    mk(kMxfp8A8Tma_64x64_K256,         "mxfp8_swiglu_a8_tma_64x64_k256",         KernelArchetype::TmaMma, ActivationPath::A8,  64,  64, 256, 1, 1, 69696, 64, 256, 1, kMaxT, 0.92, 0.87, 1.2, SplitKCapability::None,  9),
    mk(kMxfp8A8Tma_64x64_K128_S3,      "mxfp8_swiglu_a8_tma_64x64_k128_s3",      KernelArchetype::TmaMma, ActivationPath::A8,  64,  64, 128, 1, 1, 57344, 64, 128, 1, kMaxT, 0.93, 0.85, 1.2, SplitKCapability::None,  9),
    mk(kMxfp8A8Tma_32x32_K256,         "mxfp8_swiglu_a8_tma_32x32_k256",         KernelArchetype::TmaMma, ActivationPath::A8,  32,  32, 256, 1, 1, 40960, 32, 256, 1, kMaxT, 0.91, 0.72, 1.2, SplitKCapability::None,  5),
    mk(kMxfp8A16Sliced_32x32_KW4,       "mxfp8_swiglu_a16_sliced_32x32_kw4",      KernelArchetype::SlicedKMma, ActivationPath::A16, 32, 32,  512,  4, 1, 49152, 32, 128, 1, kMaxT, 0.91, 0.72, 0.9, SplitKCapability::None,  4),
    mk(kMxfp8A16Sliced_32x8_KW4,        "mxfp8_swiglu_a16_sliced_32x8_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 32,  8,  512,  4, 2, 32768, 32, 128, 1, kMaxT, 0.92, 0.66, 0.8, SplitKCapability::None,  4),
    mk(kMxfp8A16Sliced_16x8_KW4,        "mxfp8_swiglu_a16_sliced_16x8_kw4",       KernelArchetype::SlicedKMma, ActivationPath::A16, 16,  8,  512,  4, 2, 24576, 16, 128, 1, kMaxT, 0.92, 0.62, 0.8, SplitKCapability::None,  4),
    mk(kMxfp8A16Simt_T1_W8,         "mxfp8_swiglu_a16_simt_t1_w8",         KernelArchetype::Gemv,       ActivationPath::A16,   8,   1,  512, 1, 1,     0,   8, 128, 1,     1, 0.91, 0.01, 0.5, SplitKCapability::None, 8),
    mk(kMxfp8A16Sliced_8x4_KW8,     "mxfp8_swiglu_a16_sliced_8x4_kw8",     KernelArchetype::SlicedKMma, ActivationPath::A16,   8,   4, 1024, 8, 4, 16896,   8, 128, 1, kMaxT, 0.92, 0.55, 0.7, SplitKCapability::None, 8),
    mk(kMxfp8A16Sliced_16x16_KW4,   "mxfp8_swiglu_a16_sliced_16x16_kw4",   KernelArchetype::SlicedKMma, ActivationPath::A16,  16,  16,  512, 4, 2, 32768,  16, 128, 1, kMaxT, 0.92, 0.68, 0.8, SplitKCapability::None, 4),
    mk(kMxfp8A16Mma_64x32_K128,      "mxfp8_swiglu_a16_mma_64x32_k128",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 32, 128, 1, 2, 49664, 2, 128, 1, kMaxT, 0.91, 0.79, 1.0, SplitKCapability::None, 4),
    mk(kMxfp8A16Mma_64x64_K128,      "mxfp8_swiglu_a16_mma_64x64_k128",    KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 64, 128, 1, 1, 66048, 2, 128, 1, kMaxT, 0.91, 0.83, 1.0, SplitKCapability::None, 8),
    mk(kMxfp8A16Mma_64x128_K128,     "mxfp8_swiglu_a16_mma_64x128_k128",   KernelArchetype::CpAsyncMma, ActivationPath::A16, 64, 128, 128, 1, 1, 98816, 2, 128, 1, kMaxT, 0.91, 0.86, 1.1, SplitKCapability::None, 8),
    mk(kMxfp8A8Mma_64x64_K128,      "mxfp8_swiglu_a8_mma_64x64_k128",      KernelArchetype::CpAsyncMma, ActivationPath::A8,   64,  64,  128, 1, 2, 33792,  64, 128, 1, kMaxT, 0.91, 0.78, 1.0, SplitKCapability::None, 8),
    mk(kMxfp8A8Tma_64x64_K128_S2,   "mxfp8_swiglu_a8_tma_64x64_k128_s2",   KernelArchetype::TmaMma,     ActivationPath::A8,   64,  64,  128, 1, 2, 40960,  64, 128, 1, kMaxT, 0.92, 0.84, 1.2, SplitKCapability::None, 9),
    mk(kMxfp8A8Tma_64x128_K128_S3,  "mxfp8_swiglu_a8_tma_64x128_k128_s3",  KernelArchetype::TmaMma,     ActivationPath::A8,   64, 128,  128, 1, 1, 81920,  64, 128, 1, kMaxT, 0.93, 0.89, 1.3, SplitKCapability::None, 9),
    mk(kMxfp8A8Tma_128x128_K128_S2, "mxfp8_swiglu_a8_tma_128x128_k128_s2", KernelArchetype::TmaMma,     ActivationPath::A8,  128, 128,  128, 1, 1, 73792, 128, 128, 1, kMaxT, 0.94, 0.93, 1.3, SplitKCapability::None, 9),
    mk(kMxfp8A8Tma_192x128_K128,    "mxfp8_swiglu_a8_tma_192x128_k128",    KernelArchetype::TmaMma,     ActivationPath::A8,  192, 128,  128, 1, 1, 92224, 192, 128, 1, kMaxT, 0.94, 0.94, 1.3, SplitKCapability::None, 9),
});

sm12x::OccLadder probe_mxfp8_linear_occ(const KernelDescriptor& d) {
    sm12x::OccLadder out = sm12x::detail::probe_descriptor(QType::MXFP8, d);
    if (d.act_path != ActivationPath::A8 || d.archetype != KernelArchetype::TmaMma) { return out; }

    // Append TmaScales=true occupancy entries for Uniform and TailWave Split-K
    // (detail::probe_descriptor probes TmaScales=true only for SplitKMode::None).
    alignas(256) static const std::uint8_t kDummy[512]{};
    const auto* dummy_bf16 = reinterpret_cast<const __nv_bfloat16*>(kDummy);
    auto* dummy_out        = const_cast<__nv_bfloat16*>(dummy_bf16);
    const auto* dummy_u8   = kDummy;
    auto* dummy_f32        = const_cast<float*>(reinterpret_cast<const float*>(kDummy));
    const int m            = common::round_up(256, std::lcm(d.bm, d.align_m));

    for (bool full : {true, false}) {
        if (!full && d.bn == 1) { continue; }
        const int n = std::clamp(full ? d.bn : std::max(1, d.bn - 1), d.min_tokens, d.max_tokens);
        for (auto sk : {common::SplitKMode::Uniform, common::SplitKMode::TailWave}) {
            if (!(static_cast<int>(sk) & static_cast<int>(d.split_k_cap))) { continue; }
            common::SplitKPlan split{};
            if (sk == common::SplitKMode::Uniform) { split = {sk, 2}; }
            if (sk == common::SplitKMode::TailWave) { split = {sk, 1, m / d.bm - 1, 1, 2}; }
            const auto sched = make_runtime_schedule(m, n, 1024, d.bm, d.bn, d.bk, {}, split);
            for (auto ep : {common::EpilogueMask::Pure, common::EpilogueMask::Bias,
                            common::EpilogueMask::Residual, common::EpilogueMask::SingleSegSplit}) {
                sm12x::HwOccInfo info{};
                sm12x::OccProbeScope scope(&info);
                Mxfp8LaunchArgs a{};
                a.x              = dummy_bf16;
                a.codes          = dummy_u8;
                a.scales         = dummy_u8;
                a.out            = dummy_out;
                a.m              = m;
                a.n              = n;
                a.k              = 1024;
                a.a8_prequantized = true;
                a.a8_ws          = {const_cast<std::uint8_t*>(dummy_u8),
                                    const_cast<std::uint8_t*>(dummy_u8)};
                a.sched          = sched;
                a.split_partials = dummy_f32;
                if (ep == common::EpilogueMask::Bias) { a.bias = dummy_bf16; }
                if (ep == common::EpilogueMask::Residual) {
                    a.residual    = dummy_bf16;
                    a.residual_ld = m;
                }
                a.is_split = (ep == common::EpilogueMask::SingleSegSplit);
                (void)dispatch_mxfp8_a8_tma(d.id, a);
                if (!info.probed) {
                    throw std::runtime_error(std::string("no split-k tma_scales occupancy for ") +
                                             d.name);
                }
                out.steps.push_back({sm12x::Variant{full, sk, ep, false, true}, d.max_k,
                                     info.max_blocks_per_sm, 0, info.dynamic_smem});
            }
        }
    }
    return out;
}

template <std::size_t I>
struct Mxfp8LinearSpec {
    static constexpr auto& desc = kDefaultMxfp8Descriptors[I];
    static constexpr auto meta  = sm12x::detail::kernel_meta(QType::MXFP8, desc, 0, 0);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept { return desc.smem_bytes; }

    static sm12x::OccLadder probe_occ_variants() { return probe_mxfp8_linear_occ(desc); }

    static void launch(const sm12x::LaunchParams& a) {
        sm12x::detail::launch_engine_kernel(a.cfg, desc, a.split, a.raster, a.x, a.packet, a.w,
                                            a.output, a.segments.count != 0, a.segments, a.bias,
                                            a.residual, a.residual_ld, a.tokens, a.workspace,
                                            a.exec);
    }
};

constexpr common::KernelMeta make_swiglu_meta(const KernelDescriptor& d) {
    auto m          = sm12x::detail::kernel_meta(QType::MXFP8, d, 0, 0, true);
    m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
    return m;
}

template <std::size_t I>
struct Mxfp8SwigluSpec {
    static constexpr auto& desc = kMxfp8SwigluDescriptors[I];
    static constexpr bool packet_output = desc.id == kMxfp8A8Mma_64x64_K128 || desc.id == kMxfp8A8Tma_128x128_K128_S2 || desc.id == kMxfp8A8Tma_192x128_K128;
    static constexpr auto meta  = make_swiglu_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept { return desc.smem_bytes; }

    static sm12x::OccLadder probe_occ_variants() { return probe_mxfp8_swiglu_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        sm12x::detail::launch_swiglu(desc, a);
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_mxfp8_descriptors() noexcept {
    return kDefaultMxfp8Descriptors;
}

} // namespace ninfer::ops::sm12x::mxfp8

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_mxfp8_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<mxfp8::Mxfp8LinearSpec<I>>()...};
    }(std::make_index_sequence<mxfp8::kDefaultMxfp8Descriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<mxfp8::Mxfp8SwigluSpec<I>>()...};
    }(std::make_index_sequence<mxfp8::kMxfp8SwigluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, mxfp8::kDefaultMxfp8Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& d     = mxfp8::kDefaultMxfp8Descriptors[i];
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
