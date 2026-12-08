#include "ops/shared/sm12x/linear/bf16/bf16_pool.cuh"

#include <array>
#include <limits>

namespace ninfer::ops::sm12x::bf16 {
namespace {

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

inline constexpr auto kDefaultBf16Descriptors = std::to_array<common::KernelDescriptor>({
    // GEMV (T=1 template specialization)
    make_kernel_descriptor(kBf16Gemv_R16_RPW4_KW1, "bf16_gemv_r16_rpw4_kw1", kSpecGemv_R16_RPW4_KW1, 0, 1, 8, 1, 1, 0.96, 0.25, 0.4),
    make_kernel_descriptor(kBf16Gemv_R16_RPW8_KW1, "bf16_gemv_r16_rpw8_kw1", kSpecGemv_R16_RPW8_KW1, 0, 1, 8, 1, 1, 0.96, 0.25, 0.4),
    make_kernel_descriptor(kBf16Gemv_R4_KW4_V8,    "bf16_gemv_r4_kw4_v8",    kSpecGemv_R4_KW4_V8,   64, 1, 8, 1, 1, 0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Gemv_R2_KW4_V8,    "bf16_gemv_r2_kw4_v8",    kSpecGemv_R2_KW4_V8,   32, 1, 8, 1, 1, 0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Gemv_R2_KW4_V16,   "bf16_gemv_r2_kw4_v16",   kSpecGemv_R2_KW4_V16,  32, 1, 8, 1, 1, 0.93, 0.25, 0.6),
    // SIMT (T=2..4 template specialization)
    make_kernel_descriptor(kBf16Simt_R16_RPW4_T2,  "bf16_simt_r16_rpw4_t2",  kSpecSimt_R16_RPW4_T2,  0, 1, 8, 2, 2, 0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R16_RPW4_T3,  "bf16_simt_r16_rpw4_t3",  kSpecSimt_R16_RPW4_T3,  0, 1, 8, 3, 3, 0.95, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R16_RPW4_T4,  "bf16_simt_r16_rpw4_t4",  kSpecSimt_R16_RPW4_T4,  0, 1, 8, 2, 4, 0.94, 0.25, 0.5),
    make_kernel_descriptor(kBf16Simt_R4_T2_KW2,    "bf16_simt_r4_t2_kw2",    kSpecSimt_R4_T2_KW2,   64, 1, 8, 2, 2, 0.91, 0.25, 0.6),
    make_kernel_descriptor(kBf16Simt_R4_T4_KW2,    "bf16_simt_r4_t4_kw2",    kSpecSimt_R4_T4_KW2,  128, 1, 8, 2, 4, 0.90, 0.25, 0.6),
    // Sliced-K MMA (general T >= 1, no artificial walls!)
    make_kernel_descriptor(kBf16Sliced_16x8_KW16,  "bf16_sliced_16x8_kw16",  kSpecSliced_16x8_KW16, 98304, 1, 8, 1, kMaxT, 0.92, 0.58, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x8_KW8,   "bf16_sliced_16x8_kw8",   kSpecSliced_16x8_KW8,  49152, 1, 8, 1, kMaxT, 0.92, 0.58, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x16_KW8,  "bf16_sliced_16x16_kw8",  kSpecSliced_16x16_KW8, 65536, 1, 8, 1, kMaxT, 0.92, 0.65, 0.8),
    make_kernel_descriptor(kBf16Sliced_16x32_KW8,  "bf16_sliced_16x32_kw8",  kSpecSliced_16x32_KW8, 98304, 1, 8, 1, kMaxT, 0.91, 0.70, 0.9),
    make_kernel_descriptor(kBf16Sliced_32x8_KW4,   "bf16_sliced_32x8_kw4",   kSpecSliced_32x8_KW4,  40960, 1, 8, 1, kMaxT, 0.93, 0.58, 0.7),
    make_kernel_descriptor(kBf16Sliced_32x16_KW4,  "bf16_sliced_32x16_kw4",  kSpecSliced_32x16_KW4, 49152, 1, 8, 1, kMaxT, 0.93, 0.65, 0.8),
    make_kernel_descriptor(kBf16Sliced_32x32_KW4,  "bf16_sliced_32x32_kw4",  kSpecSliced_32x32_KW4, 65536, 1, 8, 1, kMaxT, 0.92, 0.70, 0.9),
    make_kernel_descriptor(kBf16Sliced_64x32_KW8,  "bf16_sliced_64x32_kw8",  kSpecSliced_64x32_KW8, 98304, 1, 8, 1, kMaxT, 0.92, 0.74, 1.0),
    // CpAsync MMA (universal alignment=1 fallback + deep-K)
    make_kernel_descriptor(kBf16CpAsync_32x16_K64,  "bf16_cpasync_32x16_k64",  kSpecCpAsync_32x16_K64,  18432, 1, 1,   1, kMaxT, 0.82, 0.60, 1.0),
    make_kernel_descriptor(kBf16CpAsync_32x32_K128, "bf16_cpasync_32x32_k128", kSpecCpAsync_32x32_K128, 49152, 1, 1,   1, kMaxT, 0.88, 0.70, 1.0),
    make_kernel_descriptor(kBf16CpAsync_32x32_K192, "bf16_cpasync_32x32_k192", kSpecCpAsync_32x32_K192, 49152, 1, 192, 1, kMaxT, 0.90, 0.72, 1.0),
    make_kernel_descriptor(kBf16CpAsync_32x64_K256, "bf16_cpasync_32x64_k256", kSpecCpAsync_32x64_K256, 98304, 1, 256, 1, kMaxT, 0.92, 0.78, 1.0),
    make_kernel_descriptor(kBf16CpAsync_64x32_K64,  "bf16_cpasync_64x32_k64",  kSpecCpAsync_64x32_K64,  36864, 1, 1,   1, kMaxT, 0.87, 0.74, 1.0),
    make_kernel_descriptor(kBf16CpAsync_64x64_K64,  "bf16_cpasync_64x64_k64",  kSpecCpAsync_64x64_K64,  49152, 1, 1,   1, kMaxT, 0.88, 0.78, 1.1),
    // TMA Warp-Specialized MMA (ALL ZERO SPILL, general T >= 1!)
    make_kernel_descriptor(kBf16Tma_32x32_K256,   "bf16_tma_32x32_k256",   kSpecTma_32x32_K256,   98432, 1, 256, 1, kMaxT, 0.91, 0.78, 1.1),
    make_kernel_descriptor(kBf16Tma_32x128_K64,   "bf16_tma_32x128_k64",   kSpecTma_32x128_K64,   82048, 1, 8,   1, kMaxT, 0.91, 0.84, 1.1),
    make_kernel_descriptor(kBf16Tma_64x32_K64,    "bf16_tma_64x32_k64",    kSpecTma_64x32_K64,    36992, 1, 8,   1, kMaxT, 0.90, 0.78, 1.1),
    make_kernel_descriptor(kBf16Tma_64x64_K64,    "bf16_tma_64x64_k64",    kSpecTma_64x64_K64,    49280, 1, 8,   1, kMaxT, 0.93, 0.86, 1.1),
    make_kernel_descriptor(kBf16Tma_64x64_K64_S2, "bf16_tma_64x64_k64_s2", kSpecTma_64x64_K64_S2, 32896, 1, 8,   1, kMaxT, 0.93, 0.88, 1.1),
    make_kernel_descriptor(kBf16Tma_64x64_K128,   "bf16_tma_64x64_k128",   kSpecTma_64x64_K128,   65664, 1, 128, 1, kMaxT, 0.92, 0.88, 1.1),
    make_kernel_descriptor(kBf16Tma_64x80_K64,    "bf16_tma_64x80_k64",    kSpecTma_64x80_K64,    36992, 1, 8,   1, kMaxT, 0.90, 0.86, 1.1),
    make_kernel_descriptor(kBf16Tma_64x96_K64,    "bf16_tma_64x96_k64",    kSpecTma_64x96_K64,    41088, 1, 8,   1, kMaxT, 0.90, 0.87, 1.1),
    make_kernel_descriptor(kBf16Tma_64x128_K64,   "bf16_tma_64x128_k64",   kSpecTma_64x128_K64,   49280, 1, 8,   1, kMaxT, 0.93, 0.92, 1.1),
    make_kernel_descriptor(kBf16Tma_128x48_K128,  "bf16_tma_128x48_k128",  kSpecTma_128x48_K128,  90240, 1, 128, 1, kMaxT, 0.91, 0.88, 1.1),
    make_kernel_descriptor(kBf16Tma_128x64_K128,  "bf16_tma_128x64_k128",  kSpecTma_128x64_K128,  98432, 1, 128, 1, kMaxT, 0.92, 0.91, 1.1),
    make_kernel_descriptor(kBf16Tma_128x128_K64,  "bf16_tma_128x128_k64",  kSpecTma_128x128_K64,  98432, 1, 8,   1, kMaxT, 0.93, 0.95, 1.2),
    make_kernel_descriptor(kBf16Tma_256x128_K64,  "bf16_tma_256x128_k64",  kSpecTma_256x128_K64,  98432, 1, 8,   1, kMaxT, 0.95, 0.95, 1.2),
    make_kernel_descriptor(kBf16Tma_128x256_K64,  "bf16_tma_128x256_k64",  kSpecTma_128x256_K64,  98432, 1, 8,   1, kMaxT, 0.95, 0.95, 1.2),
    make_kernel_descriptor(kBf16Tma_192x128_K64,  "bf16_tma_192x128_k64",  kSpecTma_192x128_K64,  82048, 1, 8,   1, kMaxT, 0.95, 0.93, 1.2),
    // TMA Register-B All-Compute (ZERO SPILL, high occupancy!)
    make_kernel_descriptor(kBf16TmaRegB_64x64_K64,   "bf16_tma_regb_64x64_k64",   kSpecTmaRegB_64x64_K64,   24704, 1, 8, 1, kMaxT, 0.91, 0.86, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_64x128_K64,  "bf16_tma_regb_64x128_k64",  kSpecTmaRegB_64x128_K64,  32896, 1, 8, 1, kMaxT, 0.92, 0.91, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_128x64_K64,  "bf16_tma_regb_128x64_k64",  kSpecTmaRegB_128x64_K64,  41088, 1, 8, 1, kMaxT, 0.92, 0.90, 1.0),
    make_kernel_descriptor(kBf16TmaRegB_128x128_K64, "bf16_tma_regb_128x128_k64", kSpecTmaRegB_128x128_K64, 49280, 1, 8, 1, kMaxT, 0.91, 0.92, 1.1),
    // Persistent TMA (ZERO SPILL!)
    make_kernel_descriptor(kBf16PersistTma_64x128_K64,  "bf16_persist_tma_64x128_k64",  kSpecPersistTma_64x128_K64,  49280, 1, 8, 1, kMaxT, 0.92, 0.92, 1.1),
    make_kernel_descriptor(kBf16PersistTma_128x128_K64, "bf16_persist_tma_128x128_k64", kSpecPersistTma_128x128_K64, 98432, 1, 8, 1, kMaxT, 0.93, 0.95, 1.1),
});
} // namespace

std::span<const common::KernelDescriptor> default_bf16_descriptors() noexcept {
    return kDefaultBf16Descriptors;
}

} // namespace ninfer::ops::sm12x::bf16
