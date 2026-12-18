#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/fp8_row/fp8_row_module_internal.h"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::sm12x::fp8_row {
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
    []() constexpr { auto d = mk(kFp8RowA16Gemv_W2_R2_V8,         "fp8_row_a16_gemv_w2r2_v8",          KernelArchetype::Gemv, ActivationPath::A16, 4,  1, 256,  1, 4, 0,  4, 256, 1, 1, 0.99,  0.25, 0.45); d.warps_per_cta = 2;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16Gemv_W4_R2_V8,         "fp8_row_a16_gemv_w4r2_v8",          KernelArchetype::Gemv, ActivationPath::A16, 8,  1, 256,  1, 2, 0,  8, 256, 1, 1, 0.995, 0.25, 0.50); d.warps_per_cta = 4;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16SplitKGemv_R4_KW4_V8,  "fp8_row_a16_splitk_gemv_r4kw4_v8",  KernelArchetype::Gemv, ActivationPath::A16, 4,  1, 1024, 4, 3, 64, 4, 256, 1, 1, 0.995, 0.25, 0.25); d.warps_per_cta = 16; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16SplitKGemv_R4_KW2_V16, "fp8_row_a16_splitk_gemv_r4kw2_v16", KernelArchetype::Gemv, ActivationPath::A16, 4,  1, 1024, 2, 5, 32, 4, 512, 1, 1, 0.995, 0.25, 0.30); d.warps_per_cta = 8;  return d; }(),
    // A16 SIMT (T=2..4)
    mk(kFp8RowA16Simt_T2_W4, "fp8_row_a16_simt_t2_w4", KernelArchetype::Simt, ActivationPath::A16, 8, 2, 512, 4, 1, 4096, 8, 512, 2, 2, 0.90, 0.04, 0.6),
    mk(kFp8RowA16Simt_T4_W4, "fp8_row_a16_simt_t4_w4", KernelArchetype::Simt, ActivationPath::A16, 8, 4, 512, 4, 1, 8192, 8, 512, 2, 4, 0.90, 0.05, 0.6),
    // A16 Sliced-K MMA (T=2..64; T8 stays 1-stage for residency, T16..T64 use 2-stage pipeline)
    mk(kFp8RowA16Sliced_T8_KW4,  "fp8_row_a16_sliced_t8_kw4",  KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  256,  4,  1, 16384, 16, 256,  1, kMaxT, 0.93, 0.58, 0.6),
    mk(kFp8RowA16Sliced_T8_KW8,  "fp8_row_a16_sliced_t8_kw8",  KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  512,  8,  2, 32768, 16, 512,  1, kMaxT, 0.91, 0.56, 0.8),
    mk(kFp8RowA16Sliced_T8_KW16, "fp8_row_a16_sliced_t8_kw16", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 8,  1024, 16, 1, 65536, 16, 1024, 1, kMaxT, 0.91, 0.56, 0.8),
    mk(kFp8RowA16Sliced_T16_KW2, "fp8_row_a16_sliced_t16_kw2", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 128,  2,  2, 12288, 16, 128,  1, kMaxT, 0.91, 0.62, 0.8),
    mk(kFp8RowA16Sliced_T16_KW4, "fp8_row_a16_sliced_t16_kw4", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 256,  4,  2, 24576, 16, 256,  1, kMaxT, 0.92, 0.65, 0.8),
    mk(kFp8RowA16Sliced_T16_KW8, "fp8_row_a16_sliced_t16_kw8", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 16, 512,  8,  2, 49152, 16, 512,  1, kMaxT, 0.93, 0.66, 0.8),
    mk(kFp8RowA16Sliced_T32_KW4, "fp8_row_a16_sliced_t32_kw4", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 256,  4,  2, 40960, 16, 256,  1, kMaxT, 0.72, 0.45, 1.8),
    mk(kFp8RowA16Sliced_T32_KW8, "fp8_row_a16_sliced_t32_kw8", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 32, 512,  8,  2, 65536, 16, 512,  1, kMaxT, 0.72, 0.45, 1.8),
    mk(kFp8RowA16Sliced_T64_KW2, "fp8_row_a16_sliced_t64_kw2", KernelArchetype::SlicedKMma, ActivationPath::A16, 16, 64, 128,  2,  2, 32768, 16, 128,  1, kMaxT, 0.72, 0.45, 1.8),
    // A16 MMA (4031 is universal align_m=1, K % 64 == 0 fallback)
    mk(kFp8RowA16Mma_32x32_K64,  "fp8_row_a16_mma_32x32_k64",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32,  64,  1, 2, 16384, 1,   64,  1, kMaxT, 0.86, 0.68, 1.0),
    mk(kFp8RowA16Mma_32x64_K128, "fp8_row_a16_mma_32x64_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  64,  128, 1, 2, 40960, 32,  128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kFp8RowA16Mma_64x32_K128, "fp8_row_a16_mma_64x32_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  32,  128, 1, 2, 32768, 64,  128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kFp8RowA16Mma_64x64_K64,  "fp8_row_a16_mma_64x64_k64",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  64,  1, 2, 28672, 64,  64,  1, kMaxT, 0.90, 0.80, 1.0),
    mk(kFp8RowA16Mma_64x64_K128, "fp8_row_a16_mma_64x64_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  64,  128, 1, 2, 57344, 64,  128, 1, kMaxT, 0.91, 0.82, 1.0),
    mk(kFp8RowA16Mma_64x96_K64,  "fp8_row_a16_mma_64x96_k64",  KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  96,  64,  1, 2, 36864, 64,  64,  1, kMaxT, 0.91, 0.84, 1.0),
    mk(kFp8RowA16Mma_64x96_K128, "fp8_row_a16_mma_64x96_k128", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  96,  128, 1, 2, 49152, 64,  128, 1, kMaxT, 0.91, 0.85, 1.0),
    mk(kFp8RowA16Mma_64x128_K64, "fp8_row_a16_mma_64x128_k64", KernelArchetype::CpAsyncMma, ActivationPath::A16, 64,  128, 64,  1, 2, 45056, 64,  64,  1, kMaxT, 0.91, 0.86, 1.0),
    mk(kFp8RowA16Mma_128x64_K64, "fp8_row_a16_mma_128x64_k64", KernelArchetype::CpAsyncMma, ActivationPath::A16, 128, 64,  64,  1, 2, 40960, 128, 64,  1, kMaxT, 0.91, 0.84, 1.0),
    // A8 MMA (FP8 Tensor Core)
    mk(kFp8RowA8Mma_T32_R64_K64,   "fp8_row_a8_mma_t32_r64_k64",   KernelArchetype::CpAsyncMma, ActivationPath::A8, 64,  32, 64,  1, 2, 16384, 64,  128, 1, kMaxT, 0.86, 0.58, 1.1),
    mk(kFp8RowA8Mma_T64_R128_K128, "fp8_row_a8_mma_t64_r128_k128", KernelArchetype::CpAsyncMma, ActivationPath::A8, 128, 64, 128, 1, 1, 49152, 128, 256, 1, kMaxT, 0.90, 0.78, 1.1),
    // A8 TMA MMA (FP8 Tensor Core, PredicatedRows align_m=1 + generic Uniform/TailWave Split-K)
    []() constexpr { auto d = mk(kFp8RowA8Tma_T256_R96_K128,    "fp8_row_a8_tma_t256_r96_k128",    KernelArchetype::TmaMma, ActivationPath::A8, 96,  256, 128, 1, 1, 90144, 1, 128, 129, kMaxT, 0.94,  0.95,  1.10); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 13; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T256_R32_K128,    "fp8_row_a8_tma_t256_r32_k128",    KernelArchetype::TmaMma, ActivationPath::A8, 32,  256, 128, 1, 1, 73760, 1, 128, 129, kMaxT, 0.93,  0.88,  1.20); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 5;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T256_R64_K128,    "fp8_row_a8_tma_t256_r64_k128",    KernelArchetype::TmaMma, ActivationPath::A8, 64,  256, 128, 1, 1, 81952, 1, 128, 129, kMaxT, 0.94,  0.92,  1.20); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 9;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R32_K128,    "fp8_row_a8_tma_t128_r32_k128",    KernelArchetype::TmaMma, ActivationPath::A8, 32,  128, 128, 1, 2, 40992, 1, 128, 1,   kMaxT, 0.92,  0.85,  1.15); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 3;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R64_K128,    "fp8_row_a8_tma_t128_r64_k128",    KernelArchetype::TmaMma, ActivationPath::A8, 64,  128, 128, 1, 2, 49184, 1, 128, 1,   kMaxT, 0.93,  0.89,  1.15); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 5;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T32_R32_K128,     "fp8_row_a8_tma_t32_r32_k128",     KernelArchetype::TmaMma, ActivationPath::A8, 32,  32,  128, 1, 3, 24624, 1, 128, 1,   64,    0.995, 0.980, 0.50); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 5;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R64_K128,     "fp8_row_a8_tma_t64_r64_k128",     KernelArchetype::TmaMma, ActivationPath::A8, 64,  64,  128, 1, 2, 49200, 1, 128, 1,   kMaxT, 0.93,  0.86,  1.10); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 5;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T32_R64_K128,     "fp8_row_a8_tma_t32_r64_k128",     KernelArchetype::TmaMma, ActivationPath::A8, 64,  32,  128, 1, 2, 36912, 1, 128, 1, kMaxT, 0.91, 0.75, 1.15); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 3;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R128_K128_S2, "fp8_row_a8_tma_t64_r128_k128_s2", KernelArchetype::TmaMma, ActivationPath::A8, 128, 64,  128, 1, 2, 49184, 1, 128, 1, kMaxT, 0.80, 0.74, 1.4);  d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 9;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R128_K128_S3, "fp8_row_a8_tma_t64_r128_k128_s3", KernelArchetype::TmaMma, ActivationPath::A8, 128, 64,  128, 1, 1, 73776, 1, 128, 1, kMaxT, 0.93, 0.87, 1.15); d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 9;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R128_K128,   "fp8_row_a8_tma_t128_r128_k128",   KernelArchetype::TmaMma, ActivationPath::A8, 128, 128, 128, 1, 1, 98352, 1, 128, 1, kMaxT, 0.94, 0.92, 1.3);  d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 9;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R256_K128,   "fp8_row_a8_tma_t128_r256_k128",   KernelArchetype::TmaMma, ActivationPath::A8, 256, 128, 128, 1, 1, 98336, 1, 128, 1, kMaxT, 0.94, 0.93, 1.3);  d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 9;  return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T192_R128_K128,   "fp8_row_a8_tma_t192_r128_k128",   KernelArchetype::TmaMma, ActivationPath::A8, 128, 192, 128, 1, 1, 81952, 1, 128, 1, kMaxT, 0.94, 0.93, 1.3);  d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 13; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T256_R128_K128,   "fp8_row_a8_tma_t256_r128_k128",   KernelArchetype::TmaMma, ActivationPath::A8, 128, 256, 128, 1, 1, 98336, 1, 128, 1, kMaxT, 0.94, 0.94, 1.3);  d.split_k_cap = SplitKCapability::Both; d.warps_per_cta = 9;  return d; }(),
});

// Independent curated 8-kernel SwiGLU pool (5-8 kernels; A8 TMA kernels include runtime sm_count
// Paired TailWave Split-K, and 4053/4056/4059 also support fused SwiGLU->Packet outputs).
constexpr std::array kFp8RowSwigluDescriptors = std::to_array<KernelDescriptor>({
    []() constexpr { auto d = mk(kFp8RowA16Gemv_W2_R2_V8,         "fp8_row_swiglu_a16_gemv_w2r2_v8",      KernelArchetype::Gemv,       ActivationPath::A16, 4,   1,   256, 1, 4, 0,     4,   256, 1, 1,     0.99, 0.25, 0.45); d.warps_per_cta = 2; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16Simt_T4_W4,            "fp8_row_swiglu_a16_simt_t4_w4",        KernelArchetype::Simt,       ActivationPath::A16, 8,   4,   512, 4, 1, 8192,  8,   512, 2, 4,     0.90, 0.05, 0.6);  d.warps_per_cta = 4; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16Sliced_T16_KW2,        "fp8_row_swiglu_a16_sliced_t16_kw2",    KernelArchetype::SlicedKMma, ActivationPath::A16, 16,  16,  128, 2, 2, 12288, 16,  128, 1, kMaxT, 0.91, 0.62, 0.8);  d.warps_per_cta = 2; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA16Mma_32x32_K64,         "fp8_row_swiglu_a16_mma_32x32_k64",     KernelArchetype::CpAsyncMma, ActivationPath::A16, 32,  32,  64,  1, 2, 16384, 32,  64,  1, kMaxT, 0.86, 0.68, 1.0);  d.warps_per_cta = 4; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R64_K128,       "fp8_row_swiglu_a8_tma_t64_r64_k128",   KernelArchetype::TmaMma,     ActivationPath::A8,  64,  64,  128, 1, 2, 49200, 64,  128, 1, kMaxT, 0.93, 0.85, 1.15); d.split_k_cap = SplitKCapability::TailWave; d.warps_per_cta = 5; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T64_R128_K128_S3,   "fp8_row_swiglu_a8_tma_t64_r128_k128",  KernelArchetype::TmaMma,     ActivationPath::A8,  128, 64,  128, 1, 1, 73776, 128, 128, 1, kMaxT, 0.93, 0.86, 1.2);  d.split_k_cap = SplitKCapability::TailWave; d.warps_per_cta = 9; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T128_R128_K128,     "fp8_row_swiglu_a8_tma_t128_r128_k128", KernelArchetype::TmaMma,     ActivationPath::A8,  128, 128, 128, 1, 1, 98352, 128, 128, 1, kMaxT, 0.94, 0.92, 1.3);  d.split_k_cap = SplitKCapability::TailWave; d.warps_per_cta = 9; d.supports_raster = true; return d; }(),
    []() constexpr { auto d = mk(kFp8RowA8Tma_T256_R128_K128,     "fp8_row_swiglu_a8_tma_t256_r128_k128", KernelArchetype::TmaMma,     ActivationPath::A8,  128, 256, 128, 1, 1, 98336, 128, 128, 1, kMaxT, 0.94, 0.94, 1.3);  d.split_k_cap = SplitKCapability::TailWave; d.warps_per_cta = 9; d.supports_raster = true; return d; }(),
});

sm12x::OccLadder probe_fp8_row_linear_occ(std::uint32_t id) {
    if (id <= kFp8RowA16Sliced_T64_KW2) { return probe_fp8_row_a16_small_occ(id); }
    if (id <= kFp8RowA16Mma_128x64_K64) { return probe_fp8_row_a16_mma_occ(id); }
    if (id <= kFp8RowA8Mma_T64_R128_K128) { return probe_fp8_row_a8_mma_occ(id); }
    return probe_fp8_row_a8_tma_occ(id);
}

template <std::size_t I>
struct Fp8RowLinearSpec {
    static constexpr auto& desc = kDefaultFp8RowDescriptors[I];
    static constexpr auto meta  = sm12x::detail::kernel_meta(QType::FP8_E4M3FN_ROW_BF16, desc, 0, 0);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept { return desc.smem_bytes; }

    static sm12x::OccLadder probe_occ_variants() { return probe_fp8_row_linear_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        sm12x::detail::launch_engine_kernel(a.cfg, desc, a.split, a.raster, a.x, a.packet, a.w,
                                            a.output, a.segments.count != 0, a.segments, a.bias,
                                            a.residual, a.residual_ld, a.tokens, a.workspace,
                                            a.exec);
    }
};

constexpr common::KernelMeta make_swiglu_meta(const KernelDescriptor& d) {
    auto m          = sm12x::detail::kernel_meta(QType::FP8_E4M3FN_ROW_BF16, d, 0, 0);
    m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
    return m;
}

template <std::size_t I>
struct Fp8RowSwigluSpec {
    static constexpr auto& desc = kFp8RowSwigluDescriptors[I];
    static constexpr auto meta  = make_swiglu_meta(desc);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int) noexcept { return desc.smem_bytes; }

    static sm12x::OccLadder probe_occ_variants() { return probe_fp8_row_swiglu_occ(desc.id); }

    static void launch(const sm12x::LaunchParams& a) {
        auto ws_scope    = a.workspace.scope();
        const bool is_a8 = (desc.act_path == ActivationPath::A8);
        Fp8A8Workspace a8_ws{};
        bool prequant = false;
        if (is_a8) {
            std::size_t psz = 0;
            if (a.split.mode == common::SplitKMode::TailWave) {
                psz = static_cast<std::size_t>(a.cfg.hw.sm_count) *
                      static_cast<std::size_t>(desc.bm) * static_cast<std::size_t>(desc.bn) *
                      sizeof(float);
            }
            if (a.packet && a.packet->opaque_storage.data &&
                common::packet_tag_kind(a.packet->opaque_encoding_tag) == common::kPktTagFp8RowA8) {
                a8_ws    = bind_fp8_a8_packet_storage(a.packet->opaque_storage, a.tokens, a.w.k);
                prequant = true;
                if (psz > 0 && a.workspace.remaining_bytes() >= psz + 256) {
                    a8_ws.partials =
                        reinterpret_cast<float*>(a.workspace.alloc_bytes(psz, 256).data);
                }
            } else {
                const std::size_t pkt_need = fp8_a8_packet_bytes(a.tokens, a.w.k);
                const std::size_t eff_psz =
                    (psz > 0 && a.workspace.remaining_bytes() >= pkt_need + psz + 512) ? psz : 0;
                a8_ws = allocate_fp8_a8_workspace(a.workspace, a.tokens, a.w.k, eff_psz);
            }
        }
        const Fp8RowLaunchArgs args{
            .x               = a.x,
            .codes           = static_cast<const std::uint8_t*>(a.w.qdata),
            .scales          = static_cast<const __nv_bfloat16*>(a.w.scales),
            .out             = a.output,
            .bias            = a.bias,
            .a8_ws           = a8_ws,
            .a8_prequantized = prequant,
            .m               = a.w.n,
            .n               = a.tokens,
            .k               = a.w.k,
            .sm_count        = a.cfg.hw.sm_count,
            .device_id       = a.exec.device_id(),
            .stream          = cuda_stream_of(a.exec),
            .raster          = a.raster,
        };
        if (!dispatch_fp8_row_swiglu(desc.id, args, 0.0F, nullptr)) {
            throw std::logic_error("FP8_ROW SwiGLU dispatch failed for id " +
                                   std::to_string(desc.id));
        }
    }
};

} // namespace

std::span<const sm12x::KernelDescriptor> default_fp8_row_descriptors() noexcept {
    return kDefaultFp8RowDescriptors;
}

} // namespace ninfer::ops::sm12x::fp8_row

namespace ninfer::ops::sm12x {
const DtypeLinearModule& get_fp8_row_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<fp8_row::Fp8RowLinearSpec<I>>()...};
    }(std::make_index_sequence<fp8_row::kDefaultFp8RowDescriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<fp8_row::Fp8RowSwigluSpec<I>>()...};
    }(std::make_index_sequence<fp8_row::kFp8RowSwigluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, fp8_row::kDefaultFp8RowDescriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& d      = fp8_row::kDefaultFp8RowDescriptors[i];
            table[i].id        = d.id;
            table[i].bw_eff    = d.bw_efficiency;
            table[i].comp_eff  = d.mma_efficiency;
            table[i].fixed_us  = d.fixed_us;
        }
        return table;
    }();

    static constexpr DtypeLinearModule module{linear_entries, swiglu_entries, priors};
    return module;
}
} // namespace ninfer::ops::sm12x
