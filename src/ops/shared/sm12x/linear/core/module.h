#pragma once

#include "shared/sm12x/linear/core/registry.h"
#include "shared/sm12x/linear/fp8_common/native_raster.h"
#include "shared/sm12x/linear/core/sm12x_launch.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"

namespace ninfer::ops::sm12x {

struct LaunchParams {
    const TargetLinearConfig& cfg;
    common::SplitKPlan split;
    common::RasterPlan raster;
    const __nv_bfloat16* x;
    const ActivationPacket* packet;
    const Weight& w;
    __nv_bfloat16* output;
    const common::LinearSplitPlan& segments;
    const __nv_bfloat16* bias;
    const __nv_bfloat16* residual;
    int residual_ld;
    int tokens;
    WorkspaceArena& workspace;
    const ExecutionView& exec;
    float clamp_limit = 0;
    const SwiGluPacketDesc* output_packet = nullptr;
};

namespace detail {
void launch_swiglu(const KernelDescriptor& desc, const LaunchParams& a);


constexpr common::KernelMeta kernel_meta(QType qtype, const KernelDescriptor& d, int k, int sms,
                                         bool paired = false) {
    using namespace common;
    const bool staged = (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) &&
                        (d.id == nvfp4::kNvfp4A16Gemv_W4_R2_V16_Staged ||
                         d.id == nvfp4::kNvfp4A16Gemv_W8_R2_V16_Staged ||
                         d.id == nvfp4::kNvfp4A16Gemv_W8_R2_V16_Stream ||
                         d.id == nvfp4::kNvfp4A16Simt_T2_W8_R2_Shared ||
                         d.id == nvfp4::kNvfp4A16Simt_T2_R4_W2_Staged);
    ScaleLayout scale = ScaleLayout::None;
    if (d.act_path == ActivationPath::A4)
        scale = static_cast<ScaleLayout>(
            1 + static_cast<int>(nvfp4::nvfp4_required_scale_layout(d.id)));
    if (d.act_path == ActivationPath::A8)
        scale = qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::MXFP8
                    ? ScaleLayout::RowMajor
                    : ScaleLayout::Block128;
    constexpr CostPrototype prototypes[] = {
        CostPrototype::Memory, CostPrototype::Memory, CostPrototype::Hybrid,
        CostPrototype::Compute, CostPrototype::TmaCompute, CostPrototype::PersistentCompute};
    const auto prototype = prototypes[static_cast<unsigned>(d.archetype)];
    return {.id                    = d.id,
            .prototype             = prototype,
            .act_path              = d.act_path,
            .scale_layout          = scale,
            .bm                    = d.bm,
            .bn                    = d.bn,
            .bk                    = d.bk,
            .split_row_granularity = staged ? 128 : d.bm,
            .k_warps               = d.k_warps,
            .warps_per_cta         = d.warps_per_cta,
            .align_m               = d.align_m,
            .align_k               = d.align_k,
            .min_k                 = d.min_k,
            .max_k                 = d.max_k,
            .min_tokens            = d.min_tokens,
            .max_tokens            = d.max_tokens,
            .split_k_cap           = d.split_k_cap,
            .epilogue_mask = EpilogueMask::Pure | EpilogueMask::Bias | EpilogueMask::Residual |
                             EpilogueMask::SingleSegSplit,
            .supports_dynamic_raster = d.supports_raster && d.archetype >= KernelArchetype::CpAsyncMma &&
                (d.archetype >= KernelArchetype::TmaMma || qtype == QType::BF16 ||
                 qtype == QType::Q5_G64_FP16 || qtype == QType::Q6_G64_FP16),
            .is_short_k_unpipelined  = d.single_k_step,
            .fused_quantize          = d.fused_quantize,
            .dynamic_smem_bytes      = staged ? d.bm * (k / 16) : d.smem_bytes,
            .real_occ                = d.min_blocks_per_sm,
            .fixed_split_k           = d.fixed_split_k,
            .internal_partial_bytes  = qtype == QType::FP8_E4M3FN_ROW_BF16
                                           ? fp8_row::fp8_row_tma_split_partial_bytes(d.id, sms)
                                           : 0,
            .fixed_group_rows = static_cast<std::uint8_t>(fp8_native::fixed_row_group(
                qtype, prototype, d.act_path, d.bm, d.bn, paired, d.id)),
            .fixed_raster = fp8_native::fixed_raster_order(
                qtype, prototype, d.act_path, d.bm, d.bn, paired, d.id)};
}

OccLadder probe_descriptor(QType qtype, const KernelDescriptor& d);

template <QType Q, auto& Descriptors, std::size_t I>
struct DescriptorSpec {
    static constexpr auto& desc = Descriptors[I];
    static constexpr auto meta  = kernel_meta(Q, desc, 0, 0);
    static constexpr auto name  = desc.name;

    static int dynamic_smem_bytes(int, int, int k) noexcept {
        return kernel_meta(Q, desc, k, 0).dynamic_smem_bytes;
    }

    static OccLadder probe_occ_variants() { return probe_descriptor(Q, desc); }

    static void launch(const LaunchParams& a) {
        launch_engine_kernel(a.cfg, desc, a.split, a.raster, a.x, a.packet, a.w, a.output,
                             a.segments.count != 0, a.segments, a.bias, a.residual, a.residual_ld,
                             a.tokens, a.workspace, a.exec);
    }
};

template <QType Q, auto& Descriptors>
const DtypeLinearModule& bind_module() {
    static constexpr auto entries = []<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{make_kernel_entry<DescriptorSpec<Q, Descriptors, I>>()...};
    }(std::make_index_sequence<Descriptors.size()>{});
    static constexpr auto priors = [] {
        std::array<common::KernelCalibV2, Descriptors.size()> table{};
        for (std::size_t i = 0; i < table.size(); ++i) table[i].id = Descriptors[i].id;
        return table;
    }();
    static constexpr DtypeLinearModule module{entries, {}, priors};
    return module;
}
} // namespace detail
} // namespace ninfer::ops::sm12x
