#include "ops/shared/sm12x/linear/q4/q4_pool.cuh"

#include <array>
#include <limits>

namespace ninfer::ops::sm12x::q4 {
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
                              SplitKCapability sk_cap = SplitKCapability::None) {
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
        .min_tokens        = min_t,
        .max_tokens        = max_t,
        .bw_efficiency     = bw,
        .mma_efficiency    = mma,
        .fixed_us          = fix_us,
    };
}

constexpr std::array kDefaultQ4Descriptors = std::to_array<KernelDescriptor>({
    // GEMV (T=1)
    mk(kQ4Gemv_R4_W1, "q4_gemv_r4_w1", KernelArchetype::Gemv, 4, 1, 1024, 1, 1, 4096, 1, 128, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ4Gemv_R4_W4, "q4_gemv_r4_w4", KernelArchetype::Gemv, 4, 1, 512,  4, 1, 8192, 1, 128, 1, 1, 0.91, 0.01, 0.5),
    mk(kQ4Gemv_R1_W8, "q4_gemv_r1_w8", KernelArchetype::Gemv, 1, 1, 1024, 8, 1, 4096, 1, 128, 1, 1, 0.90, 0.01, 0.5),
    // SIMT (T=1..4)
    mk(kQ4Direct_R1_T1_W4, "q4_direct_r1_t1_w4", KernelArchetype::Gemv, 1, 1, 1024, 4, 8, 0, 1, 128, 1, 1, 0.92, 0.01, 0.5),
    mk(kQ4Direct_R2_T1_W4, "q4_direct_r2_t1_w4", KernelArchetype::Gemv, 2, 1, 1024, 4, 8, 0, 1, 128, 1, 1, 0.93, 0.01, 0.5),
    mk(kQ4Direct_R2_T2_W4, "q4_direct_r2_t2_w4", KernelArchetype::Simt, 2, 2, 1024, 4, 8, 0, 1, 128, 2, 4, 0.92, 0.04, 0.6),
    mk(kQ4Direct_R4_T2_W4, "q4_direct_r4_t2_w4", KernelArchetype::Simt, 4, 2, 1024, 4, 6, 0, 1, 128, 2, 4, 0.92, 0.05, 0.6),
    mk(kQ4Direct_R4_T4_W4, "q4_direct_r4_t4_w4", KernelArchetype::Simt, 4, 4, 1024, 4, 4, 0, 1, 128, 2, 8, 0.92, 0.08, 0.6),
    mk(kQ4Direct_R4_T1_W4, "q4_direct_r4_t1_w4", KernelArchetype::Gemv, 4, 1, 1024, 4, 6, 0, 1, 128, 1, 1, 0.94, 0.01, 0.5),
    mk(kQ4Direct_R4_T8_W4, "q4_direct_r4_t8_w4", KernelArchetype::Simt, 4, 8, 1024, 4, 4, 0, 1, 128, 4, 16, 0.90, 0.14, 0.6),
    mk(kQ4Simt_R4_T1_W2, "q4_simt_r4_t1_w2", KernelArchetype::Simt, 4, 1, 512,  2, 1, 4096, 1, 128, 1, 1, 0.90, 0.02, 0.6),
    mk(kQ4Simt_R4_T2_W2, "q4_simt_r4_t2_w2", KernelArchetype::Simt, 4, 2, 1024, 2, 1, 8192, 1, 128, 2, 4, 0.90, 0.04, 0.6),
    mk(kQ4Simt_R4_T4_W2, "q4_simt_r4_t4_w2", KernelArchetype::Simt, 4, 4, 512,  2, 1, 4096, 1, 128, 2, 8, 0.90, 0.05, 0.6),
    // Sliced-K MMA (T=2..64)
    mk(kQ4Sliced_16x8_W4, "q4_sliced_16x8_w4", KernelArchetype::SlicedKMma, 16, 8, 256, 4, 2, 16384, 1, 128, 1, kMaxT, 0.92, 0.56, 0.7, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x8_W8, "q4_sliced_16x8_w8", KernelArchetype::SlicedKMma, 16, 8, 512, 8, 2, 16384, 1, 128, 1, kMaxT, 0.92, 0.58, 0.7, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x16_W2, "q4_sliced_16x16_w2", KernelArchetype::SlicedKMma, 16, 16, 128, 2, 2, 12288, 1, 128, 1, kMaxT, 0.91, 0.62, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x16_W4, "q4_sliced_16x16_w4", KernelArchetype::SlicedKMma, 16, 16, 256, 4, 2, 24576, 1, 128, 1, kMaxT, 0.92, 0.66, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x16_W8, "q4_sliced_16x16_w8", KernelArchetype::SlicedKMma, 16, 16, 512, 8, 2, 24576, 1, 128, 1, kMaxT, 0.92, 0.68, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x24_W8, "q4_sliced_16x24_w8", KernelArchetype::SlicedKMma, 16, 24, 512, 8, 2, 32768, 1, 128, 1, kMaxT, 0.92, 0.70, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_16x32_W4, "q4_sliced_16x32_w4", KernelArchetype::SlicedKMma, 16, 32, 256, 4, 2, 40960, 1, 128, 1, kMaxT, 0.92, 0.72, 0.9, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x8_W4, "q4_sliced_32x8_w4", KernelArchetype::SlicedKMma, 32, 8, 256, 4, 2, 20480, 1, 128, 1, kMaxT, 0.92, 0.60, 0.7, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x16_W4, "q4_sliced_32x16_w4", KernelArchetype::SlicedKMma, 32, 16, 256, 4, 2, 28672, 1, 128, 1, kMaxT, 0.92, 0.68, 0.8, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x32_W2, "q4_sliced_32x32_w2", KernelArchetype::SlicedKMma, 32, 32, 128, 2, 2, 24576, 1, 128, 1, kMaxT, 0.92, 0.72, 0.9, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x32_W4, "q4_sliced_32x32_w4", KernelArchetype::SlicedKMma, 32, 32, 256, 4, 2, 45056, 1, 128, 1, kMaxT, 0.92, 0.74, 0.9, SplitKCapability::Uniform),
    mk(kQ4Sliced_32x64_W2, "q4_sliced_32x64_w2", KernelArchetype::SlicedKMma, 32, 64, 128, 2, 2, 24576, 1, 128, 1, kMaxT, 0.91, 0.75, 0.9, SplitKCapability::Uniform),
    // CpAsync MMA (universal K % 128 == 0 fallback)
    mk(kQ4Mma_32x32_K64, "q4_mma_32x32_k64", KernelArchetype::CpAsyncMma, 32, 32, 64, 1, 2, 20480, 1, 128, 1, kMaxT, 0.88, 0.72, 1.0),
    mk(kQ4Mma_32x32_K128, "q4_mma_32x32_k128", KernelArchetype::CpAsyncMma, 32, 32, 128, 1, 2, 28672, 1, 128, 1, kMaxT, 0.89, 0.76, 1.0),
    mk(kQ4Mma_32x64_K64, "q4_mma_32x64_k64", KernelArchetype::CpAsyncMma, 32, 64, 64, 1, 2, 32768, 1, 128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kQ4Mma_32x128_K64, "q4_mma_32x128_k64", KernelArchetype::CpAsyncMma, 32, 128, 64, 1, 2, 40960, 1, 128, 1, kMaxT, 0.90, 0.82, 1.0),
    mk(kQ4Mma_64x48_K64, "q4_mma_64x48_k64", KernelArchetype::CpAsyncMma, 64, 48, 64, 1, 2, 24576, 1, 128, 1, kMaxT, 0.90, 0.78, 1.0),
    mk(kQ4Mma_64x64_K64, "q4_mma_64x64_k64", KernelArchetype::CpAsyncMma, 64, 64, 64, 1, 2, 28672, 1, 128, 1, kMaxT, 0.90, 0.82, 1.0),
    mk(kQ4Mma_64x64_K128, "q4_mma_64x64_k128", KernelArchetype::CpAsyncMma, 64, 64, 128, 1, 2, 40960, 1, 128, 1, kMaxT, 0.91, 0.84, 1.0),
    mk(kQ4Mma_64x72_K64, "q4_mma_64x72_k64", KernelArchetype::CpAsyncMma, 64, 72, 64, 1, 2, 32768, 1, 128, 1, kMaxT, 0.90, 0.83, 1.0),
    mk(kQ4Mma_64x80_K64, "q4_mma_64x80_k64", KernelArchetype::CpAsyncMma, 64, 80, 64, 1, 1, 32768, 1, 128, 1, kMaxT, 0.90, 0.83, 1.0),
    mk(kQ4Mma_64x96_K64, "q4_mma_64x96_k64", KernelArchetype::CpAsyncMma, 64, 96, 64, 1, 1, 36864, 1, 128, 1, kMaxT, 0.91, 0.85, 1.0),
    mk(kQ4Mma_64x112_K64, "q4_mma_64x112_k64", KernelArchetype::CpAsyncMma, 64, 112, 64, 1, 1, 40960, 1, 128, 1, kMaxT, 0.91, 0.85, 1.0),
    mk(kQ4Mma_64x128_K64, "q4_mma_64x128_k64", KernelArchetype::CpAsyncMma, 64, 128, 64, 1, 1, 45056, 1, 128, 1, kMaxT, 0.91, 0.86, 1.0),
    // TMA Prefetch (runtime-K! K % 256 == 0, rows % BM == 0)
    mk(kQ4TmaPref_32x48_K128, "q4_tma_pref_32x48_k128", KernelArchetype::TmaMma, 32, 48, 128, 1, 2, 36864, 32, 256, 1, kMaxT, 0.93, 0.86, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_32x64_K64, "q4_tma_pref_32x64_k64", KernelArchetype::TmaMma, 32, 64, 64, 1, 3, 28672, 32, 256, 1, kMaxT, 0.93, 0.87, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_64x96_K128, "q4_tma_pref_64x96_k128", KernelArchetype::TmaMma, 64, 96, 128, 1, 2, 49152, 64, 256, 1, kMaxT, 0.94, 0.90, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_64x128_K64, "q4_tma_pref_64x128_k64", KernelArchetype::TmaMma, 64, 128, 64, 1, 2, 45056, 64, 256, 1, kMaxT, 0.94, 0.92, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_128x96_K64, "q4_tma_pref_128x96_k64", KernelArchetype::TmaMma, 128, 96, 64, 1, 2, 40960, 128, 256, 1, kMaxT, 0.94, 0.91, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_64x256_K64_R16, "q4_tma_pref_64x256_k64_r16", KernelArchetype::TmaMma, 64, 256, 64, 1, 2, 49152, 64, 256, 1, kMaxT, 0.95, 0.94, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_64x256_K64_R64, "q4_tma_pref_64x256_k64_r64", KernelArchetype::TmaMma, 64, 256, 64, 1, 2, 49152, 64, 256, 1, kMaxT, 0.95, 0.94, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_32x32_K128,      "q4_tma_pref_32x32_k128",      KernelArchetype::TmaMma, 32,  32,  128, 1, 3, 29696, 32,  256, 1, kMaxT, 0.93, 0.84, 1.0, SplitKCapability::Uniform),
    mk(kQ4TmaPref_64x64_K128,      "q4_tma_pref_64x64_k128",      KernelArchetype::TmaMma, 64,  64,  128, 1, 2, 41984, 64,  256, 1, kMaxT, 0.94, 0.89, 1.0, SplitKCapability::Uniform),
});

} // namespace

std::span<const common::KernelDescriptor> default_q4_descriptors() noexcept {
    return kDefaultQ4Descriptors;
}

} // namespace ninfer::ops::sm12x::q4
