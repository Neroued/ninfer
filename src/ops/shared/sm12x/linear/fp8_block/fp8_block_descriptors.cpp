#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/module.h"
#include "shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::fp8_block {
namespace {

using common::ActivationPath;
using common::SplitKCapability;
using sm12x::KernelArchetype;
using sm12x::KernelDescriptor;

constexpr std::int32_t kMaxT = std::numeric_limits<std::int32_t>::max();

constexpr KernelDescriptor mk(std::uint32_t id, const char* name, KernelArchetype arch,
                              std::int32_t bm, std::int32_t bn, std::int32_t bk,
                              std::int32_t k_warps, std::int32_t occ, std::int32_t smem,
                              std::int32_t align_m, std::int32_t align_k, std::int32_t min_t,
                              std::int32_t max_t, double bw, double mma, double fix_us,
                              ActivationPath act_path = ActivationPath::A16,
                              SplitKCapability sk_cap = SplitKCapability::None,
                              bool supports_raster    = false) {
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
        .supports_raster   = supports_raster,
    };
}

// Complete 36-kernel linear pool (0 hidden compiled kernels):
//   4 A16 SIMT + 6 A16 Sliced-K + 10 A16 RegW MMA + 4 A16 TMA + 12 A8 TMA.
constexpr std::array kDefaultFp8BlockDescriptors = std::to_array<KernelDescriptor>({
    // A16 SIMT (T=1..4)
    mk(kFp8BlockSimt_T1_W8, "fp8_block_simt_t1_w8", KernelArchetype::Gemv, 8, 1, 512, 1, 1, 0, 1, 128, 1, 1, 0.91, 0.01, 0.5),
    mk(kFp8BlockSimt_T2_W4, "fp8_block_simt_t2_w4", KernelArchetype::Simt, 4, 2, 512, 1, 1, 0, 1, 128, 2, 2, 0.89, 0.03, 0.6),
    mk(kFp8BlockSimt_T2_W8, "fp8_block_simt_t2_w8", KernelArchetype::Simt, 8, 2, 512, 1, 1, 0, 1, 128, 2, 2, 0.90, 0.04, 0.6),
    mk(kFp8BlockSimt_T4_W8, "fp8_block_simt_t4_w8", KernelArchetype::Simt, 8, 4, 512, 1, 1, 0, 1, 128, 3, 4, 0.90, 0.08, 0.6),
    // A16 Sliced-K MMA (T=1..32)
    mk(kFp8BlockSliced_8x2_KW16,    "fp8_block_sliced_8x2_kw16",    KernelArchetype::SlicedKMma,  8,  2, 2048, 16, 2, 32768, 1, 128, 1, kMaxT, 0.91, 0.50, 0.7),
    mk(kFp8BlockSliced_8x8_KW8_256, "fp8_block_sliced_8x8_kw8_256", KernelArchetype::SlicedKMma,  8,  8, 2048,  8, 1, 49152, 1, 256, 1, kMaxT, 0.92, 0.58, 0.7),
    mk(kFp8BlockSliced_16x8_KW4,    "fp8_block_sliced_16x8_kw4",    KernelArchetype::SlicedKMma, 16,  8,  512,  4, 2, 24576, 1, 128, 1, kMaxT, 0.92, 0.62, 0.8),
    mk(kFp8BlockSliced_16x8_KW8,    "fp8_block_sliced_16x8_kw8",    KernelArchetype::SlicedKMma, 16,  8, 1024,  8, 1, 36864, 1, 128, 1, kMaxT, 0.92, 0.64, 0.8),
    mk(kFp8BlockSliced_16x16_KW4,   "fp8_block_sliced_16x16_kw4",   KernelArchetype::SlicedKMma, 16, 16,  512,  4, 2, 32768, 1, 128, 1, kMaxT, 0.92, 0.68, 0.8),
    mk(kFp8BlockSliced_32x16_KW4,   "fp8_block_sliced_32x16_kw4",   KernelArchetype::SlicedKMma, 32, 16,  512,  4, 1, 32768, 1, 128, 1, kMaxT, 0.92, 0.70, 0.8),
    // A16 RegW MMA (universal fallback K % 128 == 0, including 48x32 and 96x64)
    mk(kFp8BlockMma_16x16_K128,  "fp8_block_mma_16x16_k128",  KernelArchetype::CpAsyncMma,  16, 16, 128, 1, 2, 16384, 1, 128, 1, kMaxT, 0.88, 0.66, 0.9),
    mk(kFp8BlockMma_16x32_K128,  "fp8_block_mma_16x32_k128",  KernelArchetype::CpAsyncMma,  16, 32, 128, 1, 2, 24576, 1, 128, 1, kMaxT, 0.89, 0.72, 1.0),
    mk(kFp8BlockMma_32x16_K128,  "fp8_block_mma_32x16_k128",  KernelArchetype::CpAsyncMma,  32, 16, 128, 1, 2, 24576, 1, 128, 1, kMaxT, 0.89, 0.72, 1.0),
    mk(kFp8BlockMma_32x32_K128,  "fp8_block_mma_32x32_k128",  KernelArchetype::CpAsyncMma,  32, 32, 128, 1, 2, 24576, 1, 128, 1, kMaxT, 0.90, 0.76, 1.0),
    mk(kFp8BlockMma_48x32_K128,  "fp8_block_mma_48x32_k128",  KernelArchetype::CpAsyncMma,  48, 32, 128, 1, 2, 29056, 1, 128, 1, kMaxT, 0.91, 0.80, 1.0),
    mk(kFp8BlockMma_48x64_K128,  "fp8_block_mma_48x64_k128",  KernelArchetype::CpAsyncMma,  48, 64, 128, 1, 2, 49152, 1, 128, 1, kMaxT, 0.91, 0.82, 1.0),
    mk(kFp8BlockMma_64x32_K128,  "fp8_block_mma_64x32_k128",  KernelArchetype::CpAsyncMma,  64, 32, 128, 1, 2, 32768, 1, 128, 1, kMaxT, 0.91, 0.80, 1.0),
    mk(kFp8BlockMma_64x64_K128,  "fp8_block_mma_64x64_k128",  KernelArchetype::CpAsyncMma,  64, 64, 128, 1, 2, 49152, 1, 128, 1, kMaxT, 0.91, 0.84, 1.0),
    mk(kFp8BlockMma_96x64_K128,  "fp8_block_mma_96x64_k128",  KernelArchetype::CpAsyncMma,  96, 64, 128, 1, 1, 57344, 1, 128, 1, kMaxT, 0.92, 0.86, 1.1),
    mk(kFp8BlockMma_128x64_K128, "fp8_block_mma_128x64_k128", KernelArchetype::CpAsyncMma, 128, 64, 128, 1, 1, 65536, 1, 128, 1, kMaxT, 0.91, 0.86, 1.0),
    // A16 TMA MMA (K % 128 == 0, runtime dynamic Raster, SingleSegTileBind; static _RG2 duplicate removed)
    mk(kFp8BlockTma_64x64_K128_RG8,   "fp8_block_tma_64x64_k128_rg8",   KernelArchetype::TmaMma,  64,  64, 128, 1, 1, 49184, 128, 128, 1, kMaxT, 0.93, 0.88, 1.1, ActivationPath::A16, SplitKCapability::None, true),
    mk(kFp8BlockTma_128x64_K128_RG8,  "fp8_block_tma_128x64_k128_rg8",  KernelArchetype::TmaMma, 128,  64, 128, 1, 1, 65568, 128, 128, 1, kMaxT, 0.93, 0.90, 1.1, ActivationPath::A16, SplitKCapability::None, true),
    mk(kFp8BlockTma_128x128_K64_S3,   "fp8_block_tma_128x128_k64_s3",   KernelArchetype::TmaMma, 128, 128,  64, 1, 1, 73776, 128, 128, 1, kMaxT, 0.94, 0.92, 1.1, ActivationPath::A16, SplitKCapability::None, true),
    mk(kFp8BlockTma_128x128_K128_RG8, "fp8_block_tma_128x128_k128_rg8", KernelArchetype::TmaMma, 128, 128, 128, 1, 1, 98336, 128, 128, 1, kMaxT, 0.94, 0.94, 1.2, ActivationPath::A16, SplitKCapability::None, true),
    // A8 FP8 TMA MMA (unit-scale MXFP8 MMA, ping-pong tile_acc[2], runtime Raster + TailWave Split-K + SingleSegSplit)
    mk(kFp8BlockA8Tma_32x64_K128_S3,   "fp8_block_a8_tma_32x64_k128_s3",   KernelArchetype::TmaMma,  32,  64, 128, 1, 2, 36928,  32, 128, 1, kMaxT, 0.91, 0.74, 0.9, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_32x128_K128_S2,  "fp8_block_a8_tma_32x128_k128_s2",  KernelArchetype::TmaMma,  32, 128, 128, 1, 2, 41008,  32, 128, 1, kMaxT, 0.92, 0.78, 0.9, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_64x32_K128_S3,   "fp8_block_a8_tma_64x32_k128_s3",   KernelArchetype::TmaMma,  64,  32, 128, 1, 2, 36928,  64, 128, 1, kMaxT, 0.90, 0.72, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_64x64_K128_S3,   "fp8_block_a8_tma_64x64_k128_s3",   KernelArchetype::TmaMma,  64,  64, 128, 1, 2, 49216,  64, 128, 1, kMaxT, 0.92, 0.80, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_128x64_K128_S2,  "fp8_block_a8_tma_128x64_k128_s2",  KernelArchetype::TmaMma, 128,  64, 128, 1, 2, 49200, 128, 128, 1, kMaxT, 0.93, 0.82, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_64x128_K128_S2,  "fp8_block_a8_tma_64x128_k128_s2",  KernelArchetype::TmaMma,  64, 128, 128, 1, 2, 49200,  64, 128, 1, kMaxT, 0.93, 0.82, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_128x128_K128_S2, "fp8_block_a8_tma_128x128_k128_s2", KernelArchetype::TmaMma, 128, 128, 128, 1, 1, 65584, 128, 128, 1, kMaxT, 0.94, 0.90, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_128x128_K128_S3, "fp8_block_a8_tma_128x128_k128_s3", KernelArchetype::TmaMma, 128, 128, 128, 1, 1, 98368, 128, 128, 1, kMaxT, 0.95, 0.92, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_192x96_K128_S2,  "fp8_block_a8_tma_192x96_k128_s2",  KernelArchetype::TmaMma, 192,  96, 128, 1, 1, 73776,  64, 128, 1, kMaxT, 0.94, 0.72, 1.5, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_128x144_K128_S2, "fp8_block_a8_tma_128x144_k128_s2", KernelArchetype::TmaMma, 128, 144, 128, 1, 1, 69680, 128, 128, 1, kMaxT, 0.95, 0.86, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_192x128_K128_S2, "fp8_block_a8_tma_192x128_k128_s2", KernelArchetype::TmaMma, 192, 128, 128, 1, 1, 81968,  64, 128, 1, kMaxT, 0.95, 0.88, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
    mk(kFp8BlockA8Tma_128x192_K128_S2, "fp8_block_a8_tma_128x192_k128_s2", KernelArchetype::TmaMma, 128, 192, 128, 1, 1, 81968,  64, 128, 1, kMaxT, 0.95, 0.88, 1.0, ActivationPath::A8, SplitKCapability::Both, true),
});

// Streamlined 8-kernel SwiGLU specialist pool (covers T=1 decode to T=2048+ prefill, A16 & A8,
// including SwiGLU->Packet on TMA specialists 6045 / 6052 / 6055).
constexpr std::array kFp8BlockSwiGluDescriptors = std::to_array<KernelDescriptor>({
    mk(kFp8BlockSimt_T1_W8,            "fp8_block_swiglu_simt_t1_w8",            KernelArchetype::Gemv,       8,   1, 512, 1, 1,     0,   8, 128, 1,     1, 0.91, 0.01, 0.5),
    mk(kFp8BlockSliced_16x8_KW4,       "fp8_block_swiglu_sliced_16x8_kw4",       KernelArchetype::SlicedKMma, 16,  8, 512, 4, 2, 24576,  16, 128, 1, kMaxT, 0.92, 0.62, 0.8),
    mk(kFp8BlockSliced_32x16_KW4,      "fp8_block_swiglu_sliced_32x16_kw4",      KernelArchetype::SlicedKMma, 32, 16, 512, 4, 1, 32768,  32, 128, 1, kMaxT, 0.92, 0.70, 0.8),
    mk(kFp8BlockMma_64x32_K128,        "fp8_block_swiglu_mma_64x32_k128",        KernelArchetype::CpAsyncMma, 64, 32, 128, 1, 2, 32768,   2, 128, 1, kMaxT, 0.91, 0.80, 1.0),
    mk(kFp8BlockMma_64x64_K128,        "fp8_block_swiglu_mma_64x64_k128",        KernelArchetype::CpAsyncMma, 64, 64, 128, 1, 2, 49152,   2, 128, 1, kMaxT, 0.91, 0.84, 1.0),
    mk(kFp8BlockTma_128x128_K128_RG8,  "fp8_block_swiglu_tma_128x128_k128_rg8",  KernelArchetype::TmaMma,    128, 128, 128, 1, 1, 98336, 128, 128, 1, kMaxT, 0.94, 0.94, 1.2, ActivationPath::A16, SplitKCapability::None, true),
    mk(kFp8BlockA8Tma_64x64_K128_S3,   "fp8_block_swiglu_a8_tma_64x64_k128_s3",  KernelArchetype::TmaMma,     64,  64, 128, 1, 2, 49216,  64, 128, 1, kMaxT, 0.92, 0.80, 1.0, ActivationPath::A8,  SplitKCapability::None, true),
    mk(kFp8BlockA8Tma_128x128_K128_S2, "fp8_block_swiglu_a8_tma_128x128_k128_s2",KernelArchetype::TmaMma,    128, 128, 128, 1, 1, 65584, 128, 128, 1, kMaxT, 0.94, 0.90, 1.0, ActivationPath::A8,  SplitKCapability::None, true),
});

} // namespace

std::span<const sm12x::KernelDescriptor> default_fp8_block_descriptors() noexcept {
    return kDefaultFp8BlockDescriptors;
}

} // namespace ninfer::ops::sm12x::fp8_block

namespace ninfer::ops::sm12x {
namespace {

template <std::size_t I>
struct Fp8BlockSwiGluSpec {
    static constexpr auto& desc = fp8_block::kFp8BlockSwiGluDescriptors[I];
    static constexpr auto meta  = []() constexpr {
        auto m          = detail::kernel_meta(QType::FP8_E4M3FN_BLOCK128X128_FP32, desc, 0, 0);
        m.split_k_cap   = common::SplitKCapability::None;
        m.epilogue_mask = common::EpilogueMask::Pure | common::EpilogueMask::Bias;
        return m;
    }();
    static constexpr auto name = desc.name;

    static int dynamic_smem_bytes(int, int, int k) noexcept {
        return detail::kernel_meta(QType::FP8_E4M3FN_BLOCK128X128_FP32, desc, k, 0)
            .dynamic_smem_bytes;
    }

    static OccLadder probe_occ_variants() {
        return fp8_block::probe_fp8_block_swiglu_occ(desc);
    }

    static void launch(const LaunchParams& a) {
        auto ws_scope    = a.workspace.scope();
        const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
        fp8_block::Fp8BlockA8Workspace a8_ws{};
        bool prequant = false;
        if (is_a8) {
            if (a.packet && a.packet->opaque_storage.data &&
                common::packet_tag_kind(a.packet->opaque_encoding_tag) ==
                    common::kPktTagFp8BlockA8) {
                a8_ws = fp8_block::bind_fp8_block_a8_packet_storage(a.packet->opaque_storage,
                                                                    a.tokens, a.w.k);
                prequant = true;
            } else {
                a8_ws = fp8_block::allocate_fp8_block_a8_workspace(a.workspace, a.tokens, a.w.k);
            }
        }
        const auto sched =
            make_runtime_schedule(a.w.n, a.tokens, a.w.k, desc.bm, desc.bn, desc.bk, a.raster, {});
        const fp8_block::Fp8BlockLaunchArgs args{
            .x               = a.x,
            .codes           = static_cast<const std::uint8_t*>(a.w.qdata),
            .scales          = a.w.scales,
            .scale_is_bf16   = (a.w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16),
            .out             = a.output,
            .bias            = a.bias,
            .m               = a.w.n,
            .n               = a.tokens,
            .k               = a.w.k,
            .device_id       = a.exec.device_id(),
            .stream          = cuda_stream_of(a.exec),
            .a8_ws           = a8_ws,
            .a8_prequantized = prequant,
            .split_partials  = nullptr,
            .sched           = sched,
        };
        if (!fp8_block::dispatch_fp8_block_swiglu(desc.id, args, 0.0F, nullptr)) {
            throw std::logic_error("FP8_BLOCK SwiGLU dispatch: unknown kernel id " +
                                   std::to_string(desc.id));
        }
    }
};

} // namespace

const DtypeLinearModule& get_fp8_block_module() {
    static constexpr auto linear_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<
            detail::DescriptorSpec<QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                   fp8_block::kDefaultFp8BlockDescriptors, I>>()...};
    }(std::make_index_sequence<fp8_block::kDefaultFp8BlockDescriptors.size()>{});

    static constexpr auto swiglu_entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<Fp8BlockSwiGluSpec<I>>()...};
    }(std::make_index_sequence<fp8_block::kFp8BlockSwiGluDescriptors.size()>{});

    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, fp8_block::kDefaultFp8BlockDescriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) {
            table[i].id = fp8_block::kDefaultFp8BlockDescriptors[i].id;
        }
        return table;
    }();

    static constexpr DtypeLinearModule module{linear_entries, swiglu_entries, priors};
    return module;
}
} // namespace ninfer::ops::sm12x
