#include "ops/shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"

#include <array>
#include <limits>

namespace ninfer::ops::sm12x::fp8_block {
namespace {

using common::ActivationPath;
using common::KernelArchetype;
using common::KernelDescriptor;
using common::SplitKCapability;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              std::int32_t bm, std::int32_t bn, std::int32_t bk,
                              std::int32_t k_warps, std::int32_t occ, std::int32_t smem,
                              std::int32_t align_m, std::int32_t align_k, std::int32_t min_t,
                              std::int32_t max_t, double bw, double mma, double fix_us,
                              ActivationPath act_path = ActivationPath::A16,
                              SplitKCapability sk_cap = SplitKCapability::None) {
    return KernelDescriptor{
        .id                = id,
        .name              = name,
        .archetype         = arch,
        .act_path          = act_path,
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

constexpr std::array kDefaultFp8BlockDescriptors = std::to_array<KernelDescriptor>({
    // A16 SIMT (T=1..4)
    mk(kFp8BlockSimt_T1_W8, "fp8_block_simt_t1_w8", KernelArchetype::Gemv, 8, 1, 512, 1, 1, 0, 1, 128, 1, 1, 0.91, 0.01, 0.5),
    mk(kFp8BlockSimt_T2_W4, "fp8_block_simt_t2_w4", KernelArchetype::Simt, 4, 2, 512, 1, 1, 0, 1, 128, 2, 2, 0.90, 0.04, 0.6),
    mk(kFp8BlockSimt_T2_W8, "fp8_block_simt_t2_w8", KernelArchetype::Simt, 8, 2, 512, 1, 1, 0, 1, 128, 2, 2, 0.90, 0.04, 0.6),
    mk(kFp8BlockSimt_T4_W8, "fp8_block_simt_t4_w8", KernelArchetype::Simt, 8, 4, 512, 1, 1, 0, 1, 128, 2, 4, 0.90, 0.05, 0.6),
    // A16 Sliced-K MMA (T=1..32)
    mk(kFp8BlockSliced_8x2_KW16,    "fp8_block_sliced_8x2_kw16",   KernelArchetype::SlicedKMma, 8,  2,  2048, 16, 2, 32768, 1, 128, 1, kMaxT,  0.91, 0.50, 0.7),
    mk(kFp8BlockSliced_8x8_KW8_256, "fp8_block_sliced_8x8_kw8_256",KernelArchetype::SlicedKMma, 8,  8,  2048, 8,  1, 49152, 1, 256, 1, kMaxT, 0.92, 0.58, 0.7),
    mk(kFp8BlockSliced_16x8_KW4,    "fp8_block_sliced_16x8_kw4",   KernelArchetype::SlicedKMma, 16, 8,  512,  4,  2, 24576, 1, 128, 1, kMaxT, 0.92, 0.62, 0.8),
    mk(kFp8BlockSliced_16x8_KW8,    "fp8_block_sliced_16x8_kw8",   KernelArchetype::SlicedKMma, 16, 8,  1024, 8,  1, 36864, 1, 128, 1, kMaxT, 0.92, 0.64, 0.8),
    mk(kFp8BlockSliced_16x16_KW4,   "fp8_block_sliced_16x16_kw4",  KernelArchetype::SlicedKMma, 16, 16, 512,  4,  2, 32768, 1, 128, 1, kMaxT, 0.92, 0.68, 0.8),
    mk(kFp8BlockSliced_32x16_KW4,   "fp8_block_sliced_32x16_kw4",  KernelArchetype::SlicedKMma, 32, 16, 512,  4,  1, 32768, 1, 128, 1, kMaxT, 0.92, 0.70, 0.8),
    // A16 MMA (universal fallback K % 128 == 0)
    mk(kFp8BlockMma_16x16_K128,  "fp8_block_mma_16x16_k128",  KernelArchetype::CpAsyncMma, 16,  16, 128, 1, 2, 16384, 1, 128, 1, kMaxT,    0.88, 0.66, 0.9),
    mk(kFp8BlockMma_16x32_K128,  "fp8_block_mma_16x32_k128",  KernelArchetype::CpAsyncMma, 16,  32, 128, 1, 2, 24576, 1, 128, 1, kMaxT,    0.89, 0.72, 1.0),
    mk(kFp8BlockMma_32x16_K128,  "fp8_block_mma_32x16_k128",  KernelArchetype::CpAsyncMma, 32,  16, 128, 1, 2, 24576, 1, 128, 1, kMaxT,    0.89, 0.72, 1.0),
    mk(kFp8BlockMma_32x32_K128,  "fp8_block_mma_32x32_k128",  KernelArchetype::CpAsyncMma, 32,  32, 128, 1, 2, 24576, 1, 128, 1, kMaxT, 0.90, 0.76, 1.0),
    mk(kFp8BlockMma_48x32_K128,  "fp8_block_mma_48x32_k128",  KernelArchetype::CpAsyncMma, 48,  32, 128, 1, 2, 32768, 1, 128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kFp8BlockMma_48x64_K128,  "fp8_block_mma_48x64_k128",  KernelArchetype::CpAsyncMma, 48,  64, 128, 1, 2, 49152, 1, 128, 1, kMaxT, 0.91, 0.82, 1.0),
    mk(kFp8BlockMma_64x32_K128,  "fp8_block_mma_64x32_k128",  KernelArchetype::CpAsyncMma, 64,  32, 128, 1, 2, 32768, 1, 128, 1, kMaxT, 0.91, 0.80, 1.0),
    mk(kFp8BlockMma_64x64_K128,  "fp8_block_mma_64x64_k128",  KernelArchetype::CpAsyncMma, 64,  64, 128, 1, 2, 49152, 1, 128, 1, kMaxT, 0.91, 0.84, 1.0),
    mk(kFp8BlockMma_96x64_K128,  "fp8_block_mma_96x64_k128",  KernelArchetype::CpAsyncMma, 96,  64, 128, 1, 1, 65536, 1, 128, 1, kMaxT, 0.91, 0.85, 1.0),
    mk(kFp8BlockMma_128x64_K128, "fp8_block_mma_128x64_k128", KernelArchetype::CpAsyncMma, 128, 64, 128, 1, 1, 65536, 1, 128, 1, kMaxT, 0.91, 0.86, 1.0),
    // A16 TMA MMA (K % 128 == 0)
    mk(kFp8BlockTma_64x64_K128_RG8,   "fp8_block_tma_64x64_k128_rg8",   KernelArchetype::TmaMma, 64,  64,  128, 1, 1, 49152, 128, 128, 1, kMaxT, 0.93, 0.88, 1.1),
    mk(kFp8BlockTma_128x64_K128_RG8,  "fp8_block_tma_128x64_k128_rg8",  KernelArchetype::TmaMma, 128, 64,  128, 1, 1, 65536, 128, 128, 1, kMaxT, 0.93, 0.90, 1.1),
    mk(kFp8BlockTma_128x128_K64_S3,   "fp8_block_tma_128x128_k64_s3",   KernelArchetype::TmaMma, 128, 128, 64,  1, 1, 73728, 128, 128, 1, kMaxT, 0.94, 0.92, 1.1),
    mk(kFp8BlockTma_128x128_K128_RG2, "fp8_block_tma_128x128_k128_rg2", KernelArchetype::TmaMma, 128, 128, 128, 1, 1, 98304, 128, 128, 1, kMaxT, 0.94, 0.94, 1.2),
    mk(kFp8BlockTma_128x128_K128_RG8, "fp8_block_tma_128x128_k128_rg8", KernelArchetype::TmaMma, 128, 128, 128, 1, 1, 98304, 128, 128, 1, kMaxT, 0.94, 0.94, 1.2),
    // A8 FP8 TMA MMA (unit-scale MXFP8 MMA = 838 TF on 5090 / 250 TF on Spark, K % 128 == 0)
    mk(kFp8BlockA8Tma_64x32_K128_S3,   "fp8_block_a8_tma_64x32_k128_s3",   KernelArchetype::TmaMma,  64,  32, 128, 1, 2, 36912,  64, 128, 1, kMaxT, 0.90, 0.65, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_64x64_K128_S3,   "fp8_block_a8_tma_64x64_k128_s3",   KernelArchetype::TmaMma,  64,  64, 128, 1, 2, 49200,  64, 128, 1, kMaxT, 0.92, 0.72, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_128x64_K128_S2,  "fp8_block_a8_tma_128x64_k128_s2",  KernelArchetype::TmaMma, 128,  64, 128, 1, 2, 49184, 128, 128, 1, kMaxT, 0.93, 0.76, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_64x128_K128_S2,  "fp8_block_a8_tma_64x128_k128_s2",  KernelArchetype::TmaMma,  64, 128, 128, 1, 2, 49184,  64, 128, 1, kMaxT, 0.93, 0.76, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_128x128_K128_S2, "fp8_block_a8_tma_128x128_k128_s2", KernelArchetype::TmaMma, 128, 128, 128, 1, 1, 65568, 128, 128, 1, kMaxT, 0.94, 0.80, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_128x128_K128_S3, "fp8_block_a8_tma_128x128_k128_s3", KernelArchetype::TmaMma, 128, 128, 128, 1, 1, 98352, 128, 128, 1, kMaxT, 0.94, 0.82, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_192x96_K128_S2,  "fp8_block_a8_tma_192x96_k128_s2",  KernelArchetype::TmaMma, 192,  96, 128, 1, 1, 73760,  64, 128, 1, kMaxT, 0.95, 0.82, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_128x144_K128_S2, "fp8_block_a8_tma_128x144_k128_s2", KernelArchetype::TmaMma, 128, 144, 128, 1, 1, 69664, 128, 128, 1, kMaxT, 0.95, 0.82, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_192x128_K128_S2, "fp8_block_a8_tma_192x128_k128_s2", KernelArchetype::TmaMma, 192, 128, 128, 1, 1, 81952,  64, 128, 1, kMaxT, 0.95, 0.88, 1.0, ActivationPath::A8, SplitKCapability::Both),
    mk(kFp8BlockA8Tma_128x192_K128_S2, "fp8_block_a8_tma_128x192_k128_s2", KernelArchetype::TmaMma, 128, 192, 128, 1, 1, 81952,  64, 128, 1, kMaxT, 0.95, 0.88, 1.0, ActivationPath::A8, SplitKCapability::Both),
});

} // namespace

std::span<const common::KernelDescriptor> default_fp8_block_descriptors() noexcept {
    return kDefaultFp8BlockDescriptors;
}

} // namespace ninfer::ops::sm12x::fp8_block
