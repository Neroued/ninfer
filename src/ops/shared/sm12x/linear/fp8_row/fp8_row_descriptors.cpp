#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"

#include <array>
#include <limits>

namespace ninfer::ops::sm12x::fp8_row {
namespace {

using common::ActivationPath;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;
using common::SplitKCapability;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              ActivationPath path, std::int32_t bm, std::int32_t bn,
                              std::int32_t bk, std::int32_t k_warps, std::int32_t occ,
                              std::int32_t smem, std::int32_t align_m, std::int32_t align_k,
                              std::int32_t min_t, std::int32_t max_t, double bw, double mma,
                              double fix_us) {
    return KernelDescriptor{
        .id                = id,
        .name              = name,
        .archetype         = arch,
        .act_path          = path,
        .split_k_cap       = SplitKCapability::None,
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

constexpr std::array kDefaultFp8RowDescriptors = std::to_array<KernelDescriptor>({
    // A16 GEMV (T=1)
    []() constexpr { auto d = mk(kFp8RowA16Gemv_W2_R2_V8,         "fp8_row_a16_gemv_w2r2_v8",         KernelArchetype::Gemv, ActivationPath::A16, 4,  1, 256,  1, 4, 0,  4,  256,  1, 1, 0.99,  0.25, 0.45); d.warps_per_cta = 2;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16Gemv_W4_R2_V8,         "fp8_row_a16_gemv_w4r2_v8",         KernelArchetype::Gemv, ActivationPath::A16, 8,  1, 256,  1, 2, 0,  8,  256,  1, 1, 0.995, 0.25, 0.50); d.warps_per_cta = 4;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16SplitKGemv_R4_KW4_V8,  "fp8_row_a16_splitk_gemv_r4kw4_v8", KernelArchetype::Gemv, ActivationPath::A16, 4,  1, 1024, 4, 3, 64, 4,  1024, 1, 1, 0.995, 0.25, 0.25); d.warps_per_cta = 16; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16SplitKGemv_R4_KW2_V16, "fp8_row_a16_splitk_gemv_r4kw2_v16",KernelArchetype::Gemv, ActivationPath::A16, 4,  1, 1024, 2, 5, 32, 4,  1024, 1, 1, 0.995, 0.25, 0.30); d.warps_per_cta = 8;  return d; }(),
    // A16 SIMT (T=2..4)
    mk(kFp8RowA16Simt_T2_W4, "fp8_row_a16_simt_t2_w4", KernelArchetype::Simt, ActivationPath::A16, 8, 2, 512, 4, 1, 4096, 8, 512, 2, 2, 0.90, 0.04, 0.6),
    mk(kFp8RowA16Simt_T4_W4, "fp8_row_a16_simt_t4_w4", KernelArchetype::Simt, ActivationPath::A16, 8, 4, 512, 4, 1, 8192, 8, 512, 2, 4, 0.90, 0.05, 0.6),
    // A16 Sliced-K MMA (T=2..64; T8 stays 1-stage for residency, T16..T64 use 2-stage pipeline)
    mk(kFp8RowA16Sliced_T8_KW4,  "fp8_row_a16_sliced_t8_kw4",  KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  256,  4,  1, 16384, 16, 256,  1, kMaxT, 0.91, 0.55, 0.7),
    mk(kFp8RowA16Sliced_T8_KW8,  "fp8_row_a16_sliced_t8_kw8",  KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  8,  2, 32768, 16, 512,  1, kMaxT, 0.92, 0.58, 0.7),
    mk(kFp8RowA16Sliced_T8_KW16, "fp8_row_a16_sliced_t8_kw16", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  1024, 16, 1, 65536, 16, 1024, 1, kMaxT, 0.92, 0.58, 0.7),
    mk(kFp8RowA16Sliced_T16_KW2, "fp8_row_a16_sliced_t16_kw2", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 128,  2,  2, 12288, 16, 128,  1, kMaxT, 0.91, 0.62, 0.8),
    mk(kFp8RowA16Sliced_T16_KW4, "fp8_row_a16_sliced_t16_kw4", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 256,  4,  2, 24576, 16, 256,  1, kMaxT, 0.92, 0.65, 0.8),
    mk(kFp8RowA16Sliced_T16_KW8, "fp8_row_a16_sliced_t16_kw8", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 512,  8,  2, 49152, 16, 512,  1, kMaxT, 0.93, 0.66, 0.8),
    mk(kFp8RowA16Sliced_T32_KW4, "fp8_row_a16_sliced_t32_kw4", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 256,  4,  2, 40960, 16, 256,  1, kMaxT, 0.92, 0.72, 0.9),
    mk(kFp8RowA16Sliced_T32_KW8, "fp8_row_a16_sliced_t32_kw8", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 512,  8,  2, 65536, 16, 512,  1, kMaxT, 0.92, 0.74, 0.9),
    mk(kFp8RowA16Sliced_T64_KW2, "fp8_row_a16_sliced_t64_kw2", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 64, 128,  2,  2, 32768, 16, 128,  1, kMaxT, 0.91, 0.75, 0.9),
    // A16 MMA (universal fallback K % 64 == 0)
    mk(kFp8RowA16Mma_32x32_K64,  "fp8_row_a16_mma_32x32_k64",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32,  64,  1, 2, 16384, 32,  64,  1, kMaxT, 0.86, 0.68, 1.0),
    mk(kFp8RowA16Mma_32x64_K128, "fp8_row_a16_mma_32x64_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  64,  128, 1, 2, 40960, 32,  128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kFp8RowA16Mma_64x32_K128, "fp8_row_a16_mma_64x32_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  32,  128, 1, 2, 32768, 64,  128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kFp8RowA16Mma_64x64_K64,  "fp8_row_a16_mma_64x64_k64",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  64,  1, 2, 28672, 64,  64,  1, kMaxT, 0.90, 0.80, 1.0),
    mk(kFp8RowA16Mma_64x64_K128, "fp8_row_a16_mma_64x64_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  128, 1, 2, 57344, 64,  128, 1, kMaxT, 0.91, 0.82, 1.0),
    mk(kFp8RowA16Mma_64x96_K64,  "fp8_row_a16_mma_64x96_k64",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  96,  64,  1, 2, 36864, 64,  64,  1, kMaxT, 0.91, 0.84, 1.0),
    mk(kFp8RowA16Mma_64x96_K128, "fp8_row_a16_mma_64x96_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  96,  128, 1, 2, 49152, 64,  128, 1, kMaxT, 0.91, 0.85, 1.0),
    mk(kFp8RowA16Mma_64x128_K64, "fp8_row_a16_mma_64x128_k64", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  128, 64,  1, 2, 45056, 64,  64,  1, kMaxT, 0.91, 0.86, 1.0),
    mk(kFp8RowA16Mma_128x64_K64, "fp8_row_a16_mma_128x64_k64", KernelArchetype::CpAsyncMma, ActivationPath::A16, 128, 64,  64,  1, 2, 40960, 128, 64,  1, kMaxT, 0.91, 0.84, 1.0),
    // A8 MMA (FP8 Tensor Core)
    mk(kFp8RowA8Mma_T32_R64_K64,    "fp8_row_a8_mma_t32_r64_k64",   KernelArchetype::CpAsyncMma, ActivationPath::A8, 64,  32,  64,  1, 2, 16384, 64,  128, 1, kMaxT, 0.86, 0.58, 1.1),
    mk(kFp8RowA8Mma_T64_R128_K128,  "fp8_row_a8_mma_t64_r128_k128", KernelArchetype::CpAsyncMma, ActivationPath::A8, 128, 64,  128, 1, 1, 49152, 128, 256, 1, kMaxT, 0.90, 0.78, 1.1),
    // A8 TMA MMA (FP8 Tensor Core, generic Uniform + TailWave Split-K)
    []() constexpr { auto d = mk(kFp8RowA8Tma_T32_R64_K128,     "fp8_row_a8_tma_t32_r64_k128",    KernelArchetype::TmaMma, ActivationPath::A8, 64,  32,  128, 1, 2, 36864, 64,  128, 1, kMaxT, 0.91, 0.74, 1.2); d.split_k_cap = SplitKCapability::Uniform; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R128_K128_S2, "fp8_row_a8_tma_t64_r128_k128_s2",KernelArchetype::TmaMma, ActivationPath::A8, 128, 64,  128, 1, 1, 49152, 128, 128, 1, kMaxT, 0.92, 0.84, 1.2); d.split_k_cap = SplitKCapability::Both; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R128_K128_S3, "fp8_row_a8_tma_t64_r128_k128_s3",KernelArchetype::TmaMma, ActivationPath::A8, 128, 64,  128, 1, 1, 73728, 128, 128, 1, kMaxT, 0.93, 0.86, 1.2); d.split_k_cap = SplitKCapability::Both; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R128_K128,   "fp8_row_a8_tma_t128_r128_k128",  KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 98304, 128, 128, 1, kMaxT, 0.94, 0.92, 1.3); d.split_k_cap = SplitKCapability::Both; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R256_K128,   "fp8_row_a8_tma_t128_r256_k128",  KernelArchetype::TmaMma, ActivationPath::A8, 256, 128, 128, 1, 1, 98304, 256, 128, 1, kMaxT, 0.94, 0.93, 1.3); d.split_k_cap = SplitKCapability::Both; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T192_R128_K128,   "fp8_row_a8_tma_t192_r128_k128",  KernelArchetype::TmaMma, ActivationPath::A8, 128, 192, 128, 1, 1, 81920, 128, 128, 1, kMaxT, 0.94, 0.93, 1.3); d.split_k_cap = SplitKCapability::Both; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T256_R128_K128,   "fp8_row_a8_tma_t256_r128_k128",  KernelArchetype::TmaMma, ActivationPath::A8, 128, 256, 128, 1, 1, 98304, 128, 128, 1, kMaxT, 0.94, 0.94, 1.3); d.split_k_cap = SplitKCapability::Both; return d; }(),
    // A8 TMA Tail-Wave Split-K (runtime sm_count!)
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R128_SK,  "fp8_row_a8_tma_t64_r128_sk",  KernelArchetype::TmaMma, ActivationPath::A8, 128, 64,  128, 1, 1, 73728, 128, 256, 1, kMaxT, 0.92, 0.87, 1.8); d.internal_tail_split_k = true; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R128_SK, "fp8_row_a8_tma_t128_r128_sk", KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 98304, 128, 256, 1, kMaxT, 0.93, 0.92, 1.9); d.internal_tail_split_k = true; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R256_SK, "fp8_row_a8_tma_t128_r256_sk", KernelArchetype::TmaMma, ActivationPath::A8, 256, 128, 128, 1, 1, 98304, 256, 256, 1, kMaxT, 0.93, 0.93, 2.0); d.internal_tail_split_k = true; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T192_R128_SK, "fp8_row_a8_tma_t192_r128_sk", KernelArchetype::TmaMma, ActivationPath::A8, 128, 192, 128, 1, 1, 81920, 128, 256, 1, kMaxT, 0.93, 0.93, 2.0); d.internal_tail_split_k = true; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T256_R128_SK, "fp8_row_a8_tma_t256_r128_sk", KernelArchetype::TmaMma, ActivationPath::A8, 128, 256, 128, 1, 1, 98304, 128, 256, 1, kMaxT, 0.93, 0.94, 2.0); d.internal_tail_split_k = true; return d; }(),
});

} // namespace

std::span<const sm12x::KernelDescriptor> default_fp8_row_descriptors() noexcept {
    return kDefaultFp8RowDescriptors;
}

} // namespace ninfer::ops::sm12x::fp8_row

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_fp8_row_module() {
    return detail::bind_module<QType::FP8_E4M3FN_ROW_BF16, fp8_row::kDefaultFp8RowDescriptors>();
}
} // namespace ninfer::ops::sm12x
