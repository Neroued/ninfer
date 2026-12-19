#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "shared/sm12x/linear/core/sm12x_route.h"

#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/operands.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/candidates/candidates_pool.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_packet.h"

#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include "shared/sm12x/linear/core/module.h"
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x {

BoundModule bind_target_module(QType qtype, std::span<const common::KernelCalib> calibration,
                               std::span<const common::KernelCalib> swiglu_calibration) {
    const auto& module = module_for(qtype);
    auto bind          = [](std::span<const KernelEntry> entries,
                   std::span<const common::KernelCalib> fitted,
                   std::span<const common::KernelCalib> priors) {
        std::vector<BoundKernel> pool;
        pool.reserve(entries.size());
        for (const auto& entry : entries) {
            auto occ = entry.probe_occ_variants();
            if (occ.steps.empty())
                throw std::logic_error(std::string("missing occupancy for ") + entry.name);
            common::KernelCalib calib{entry.meta.id};
            for (const auto& row : priors)
                if (row.id == entry.meta.id) calib = row;
            for (const auto& row : fitted)
                if (row.id == entry.meta.id) calib = row;
            pool.push_back({&entry, std::move(occ), calib});
        }
        return pool;
    };
    return {bind(module.linear, calibration, module.calibration),
            bind(module.swiglu, swiglu_calibration, {})};
}

namespace detail {

using common::kPktTagBf16Alias;
using common::kPktTagBf16Copy;
using common::kPktTagFp8BlockA8;
using common::kPktTagFp8RowA8;
using common::kPktTagMxfp8A8;
using common::packet_tag_kind;
using common::packet_tag_scale;
using cuda_detail::kPktTagNvfp4Auto;
using cuda_detail::kPktTagNvfp4RowMajor;
using cuda_detail::kPktTagNvfp4Tiled128;
using cuda_detail::kPktTagNvfp4Tiled256;

namespace {

struct RouteCacheKey {
    const BoundKernel* pool_ptr = nullptr;
    std::size_t workspace_limit = 0;
    SwiGluPacketKind output{};
    int sm_count        = 0;
    std::int32_t m      = 0;
    std::int32_t n      = 0;
    std::int32_t k      = 0;
    std::uint8_t qtype  = 0;
    std::uint8_t layout = 0;
    std::uint8_t policy = 0;
    std::uint8_t flags  = 0;

    int split_bm_gcd = 0;
    common::ScaleLayout packet_layout{};
    bool operator==(const RouteCacheKey&) const noexcept = default;
};

struct RouteCacheSlot {
    RouteCacheKey key{};
    common::RouteDecision val{};
    bool valid = false;
};

[[nodiscard]] std::size_t hash_route_key(const RouteCacheKey& k) noexcept {
    std::uint64_t h = reinterpret_cast<std::uintptr_t>(k.pool_ptr);
    auto mix        = [&](std::uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<std::uint64_t>(k.workspace_limit));
    mix(static_cast<std::uint64_t>(k.sm_count));
    mix(static_cast<unsigned>(k.output));
    mix((static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.m)) << 32) |
        static_cast<std::uint32_t>(k.n));
    mix((static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.k)) << 32) |
        (static_cast<std::uint32_t>(k.qtype) << 24) | (static_cast<std::uint32_t>(k.layout) << 16) |
        (static_cast<std::uint32_t>(k.policy) << 8) | static_cast<std::uint32_t>(k.flags));
    mix((static_cast<std::uint64_t>(k.split_bm_gcd) << 8) | static_cast<unsigned>(k.packet_layout));
    return static_cast<std::size_t>(h ^ (h >> 33));
}

} // namespace

const BoundKernel* find_descriptor(std::span<const BoundKernel> pool, std::uint32_t id) noexcept {
    for (const auto& d : pool) {
        if (d.entry->meta.id == id) { return &d; }
    }
    return nullptr;
}

std::span<const BoundKernel> pool_for_qtype(const TargetLinearConfig& cfg, QType qtype,
                                            QuantLayout layout, common::ProjectionKind kind) {
    const auto pool = [kind](const BoundModule& module) -> std::span<const BoundKernel> {
        return kind == common::ProjectionKind::SwiGlu ? module.swiglu : module.linear;
    };
    switch (qtype) {
    case QType::BF16:
        if (layout != QuantLayout::Contiguous) {
            throw std::invalid_argument("BF16 linear requires QuantLayout::Contiguous");
        }
        return pool(cfg.bf16);
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (layout != QuantLayout::BlockScaleK16M128x4) {
            throw std::invalid_argument("NVFP4 linear requires QuantLayout::BlockScaleK16M128x4");
        }
        return pool(cfg.nvfp4);
    case QType::Q8_G32_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q8_G32_FP16 linear requires QuantLayout::RowSplit");
        }
        return pool(cfg.q8);
    case QType::FP8_E4M3FN_ROW_BF16:
        if (layout != QuantLayout::RowScale) {
            throw std::invalid_argument(
                "FP8_E4M3FN_ROW_BF16 linear requires QuantLayout::RowScale");
        }
        return pool(cfg.fp8_row);
    case QType::MXFP8:
        if (layout != QuantLayout::RowGroupScale) {
            throw std::invalid_argument("MXFP8 linear requires QuantLayout::RowGroupScale");
        }
        return pool(cfg.mxfp8);
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        if (layout != QuantLayout::BlockScaleM128K128) {
            throw std::invalid_argument(
                "FP8_E4M3FN_BLOCK128X128_FP32 requires QuantLayout::BlockScaleM128K128");
        }
        return pool(cfg.fp8_block);
    case QType::Q4_G64_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q4_G64_FP16 linear requires QuantLayout::RowSplit");
        }
        return pool(cfg.q4);
    case QType::Q5_G64_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q5_G64_FP16 linear requires QuantLayout::RowSplit");
        }
        return pool(cfg.q5);
    case QType::Q6_G64_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q6_G64_FP16 linear requires QuantLayout::RowSplit");
        }
        return pool(cfg.q6);
    default:
        throw std::invalid_argument("linear: unsupported QType on this target");
    }
}

ActivationPolicy effective_policy_for_weight(QType qtype, ActivationPolicy policy,
                                             float weight_input_scale) noexcept {
    if (qtype == QType::NVFP4_MUL && weight_input_scale <= 0.0F) {
        return ActivationPolicy::A16Only;
    }
    if (qtype == QType::NVFP4 && weight_input_scale <= 0.0F) { return ActivationPolicy::A16Only; }
    return policy;
}

bool packet_matches_nvfp4_a4(const ActivationPacket* pkt, const Weight& w,
                             nvfp4::Nvfp4ScaleLayout needed_layout) noexcept {
    if (!pkt || !pkt->opaque_storage.data || pkt->opaque_storage.bytes == 0) { return false; }
    const std::uint32_t kind = packet_tag_kind(pkt->opaque_encoding_tag);
    nvfp4::Nvfp4ScaleLayout pkt_layout{};
    if (kind == kPktTagNvfp4RowMajor)
        pkt_layout = nvfp4::Nvfp4ScaleLayout::RowMajor;
    else if (kind == kPktTagNvfp4Tiled128)
        pkt_layout = nvfp4::Nvfp4ScaleLayout::Tiled128;
    else if (kind == kPktTagNvfp4Tiled256)
        pkt_layout = nvfp4::Nvfp4ScaleLayout::Tiled256;
    else
        return false;
    if (pkt_layout != needed_layout) { return false; }
    const float pkt_scale = packet_tag_scale(pkt->opaque_encoding_tag);
    const float ref_scale = w.input_scale;
    return pkt_scale == ref_scale;
}

// The exact CTA variant is bound at initialization. Only aligned MXFP8 scale rows use TMA.
static common::KernelMeta variant_meta(const BoundKernel& kernel,
                                       const common::LinearProblemDesc& p, SplitKMode mode) {
    using enum common::EpilogueMask;
    auto d        = kernel.entry->meta;
    const auto ep = p.kind == common::ProjectionKind::Split ? SingleSegSplit
                    : p.has_residual                        ? Residual
                    : p.has_bias                            ? Bias
                                                            : Pure;
    const auto probe_ep = (mode == SplitKMode::Uniform) ? Pure : ep;
    const bool sliced =
        p.qtype == QType::Q8_G32_FP16 && d.prototype == common::CostPrototype::Hybrid;
    const bool gemv = p.qtype == QType::BF16 && d.prototype == common::CostPrototype::Memory;
    const bool full = (gemv || p.m % d.bm == 0) && (sliced ? p.k % d.bk == 0 : p.n % d.bn == 0);
    Variant variant{full, mode, probe_ep, bool(d.uses_group_w_ratios),
                    p.qtype == QType::MXFP8 && p.k % 512 == 0};
    const auto* step = kernel.occupancy.find(variant, p.k);
    if (!step && variant.tma_scales) {
        variant.tma_scales = false;
        step               = kernel.occupancy.find(variant, p.k);
    }
    if (step) {
        d.real_occ           = step->blocks_per_sm;
        d.static_smem_bytes  = step->static_bytes;
        d.dynamic_smem_bytes = step->dynamic_bytes;
    } else {
        d.real_occ = 0;
    }
    return d;
}

static bool packet_eligible(const KernelEntry& entry, const common::LinearProblemDesc& p,
                            SwiGluPacketKind output) {
    if (output == SwiGluPacketKind::None) return true;
    if (!entry.packet_output) return false;
    const int rows = p.m / 2;
    if (output == SwiGluPacketKind::Mxfp8) return rows % 32 == 0;
    if (output == SwiGluPacketKind::Nvfp4RowMajor) return rows % 16 == 0;
    return rows % 256 == 0 && p.qtype != QType::MXFP8 &&
           p.qtype != QType::FP8_E4M3FN_BLOCK128X128_FP32 &&
           p.qtype != QType::FP8_E4M3FN_BLOCK128X128_BF16;
}

template <class Emit>
void enumerate_kernel(const TargetLinearConfig& cfg, const common::LinearProblemDesc& p,
                      const BoundKernel& kernel, Emit emit, bool rasters = true) {
    const auto& d = kernel.entry->meta;
    if (p.n < d.min_tokens || p.n > d.max_tokens || p.k < d.min_k || p.k > d.max_k ||
        p.k % d.align_k || p.m % d.align_m)
        return;
    for (const auto mode : {SplitKMode::None, SplitKMode::Uniform, SplitKMode::TailWave}) {
        if (mode != SplitKMode::None && !(int(mode) & int(d.split_k_cap))) continue;
        const auto meta = variant_meta(kernel, p, mode);
        cost::enumerate(
            cfg.hw, p, meta, [&](const cost::Plan& plan) { emit(meta, plan); }, rasters, mode);
    }
}

template <class Emit>
common::RouteDecision rank(const TargetLinearConfig& cfg, const common::LinearProblemDesc& p,
                           std::span<const BoundKernel> pool, SwiGluPacketKind output, Emit emit,
                           bool all_rasters = false) {
    common::RouteDecision best{};
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const auto& kernel = pool[i];
        if (!packet_eligible(*kernel.entry, p, output)) continue;
        const auto path = cfg.path_measurements(p.qtype, kernel.entry->meta.scale_layout, cfg.hw);
        enumerate_kernel(cfg, p, kernel, [&](const common::KernelMeta& d, const cost::Plan& plan) {
            if (output != SwiGluPacketKind::None && plan.split.mode != SplitKMode::None) return;
            const double price =
                cost::evaluate(cfg.hw, p, d, kernel.calibration, plan, path).total_us;
            emit(*kernel.entry->descriptor, d, plan, price);
            if (all_rasters) {
                const auto chosen = cost::choose_raster(cfg.hw, p, d);
                if (plan.raster.order != chosen.order || plan.raster.group_size != chosen.group_size)
                    return;
            }
            if (price < best.est_us) best = {true, i, d.id, price, plan.split, plan.raster};
        }, all_rasters);
    }
    return best;
}

common::RouteDecision resolve_route(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout,
                                    std::int32_t m, std::int32_t n, std::int32_t k,
                                    ActivationPolicy policy, bool prequantized,
                                    std::size_t workspace_limit, common::ProjectionKind kind,
                                    bool has_bias, bool has_residual, bool has_bf16_input,
                                    int split_bm_gcd, common::ScaleLayout packet_layout,
                                    SwiGluPacketKind output, bool throw_on_miss) {
    const auto pool = pool_for_qtype(cfg, qtype, layout, kind);
    const RouteCacheKey key{
        .pool_ptr        = pool.data(),
        .workspace_limit = workspace_limit,
        .output          = output,
        .sm_count        = cfg.hw.sm_count,
        .m               = m,
        .n               = n,
        .k               = k,
        .qtype           = static_cast<std::uint8_t>(qtype),
        .layout          = static_cast<std::uint8_t>(layout),
        .policy          = static_cast<std::uint8_t>(policy),
        .flags           = static_cast<std::uint8_t>((prequantized ? 1U : 0U) |
                                                     (static_cast<unsigned>(kind) << 2) | (has_bias << 4) |
                                                     (has_residual << 5) | (has_bf16_input << 6)),
        .split_bm_gcd    = split_bm_gcd,
        .packet_layout   = packet_layout,
    };
    thread_local std::array<RouteCacheSlot, 64> cache{};
    auto& slot = cache[hash_route_key(key) & 63U];
    if (slot.valid && slot.key == key) {
        if (!slot.val.found && throw_on_miss && kind != common::ProjectionKind::SwiGlu)
            throw std::invalid_argument("linear: no eligible kernel in pool for requested geometry");
        return slot.val;
    }

    const common::LinearProblemDesc p{qtype,
                                      layout,
                                      m,
                                      n,
                                      k,
                                      policy,
                                      has_bias,
                                      has_residual,
                                      has_bf16_input,
                                      split_bm_gcd,
                                      packet_layout,
                                      prequantized,
                                      kind,
                                      workspace_limit};
    auto dec = rank(cfg, p, pool, output, [](const auto&...) {});
    if (!dec.found && throw_on_miss && kind != common::ProjectionKind::SwiGlu)
        throw std::invalid_argument("linear: no eligible kernel in pool for requested geometry");
    slot.key   = key;
    slot.val   = dec;
    slot.valid = true;
    return dec;
}

SwiGluPacketKind packet_kind_from_runtime_tag(std::uint32_t rt_kind) noexcept {
    if (rt_kind == kPktTagNvfp4RowMajor) return SwiGluPacketKind::Nvfp4RowMajor;
    if (rt_kind == kPktTagNvfp4Tiled128) return SwiGluPacketKind::Nvfp4Tiled128;
    if (rt_kind == kPktTagNvfp4Tiled256) return SwiGluPacketKind::Nvfp4Tiled256;
    if (rt_kind == kPktTagMxfp8A8) return SwiGluPacketKind::Mxfp8;
    return SwiGluPacketKind::None;
}

candidates::LinearRouteEstimate estimate_linear(const TargetLinearConfig& cfg, QType qtype,
                                                QuantLayout layout, int m, int n, int k,
                                                ActivationPolicy policy, bool has_bias) {
    const auto dec     = resolve_route(cfg, qtype, layout, m, n, k, policy, false, SIZE_MAX,
                                       common::ProjectionKind::Linear, has_bias);
    const auto& kernel = pool_for_qtype(cfg, qtype, layout)[dec.kernel_index];
    const common::LinearProblemDesc p{qtype, layout, m, n, k, policy, has_bias};
    return {dec.est_us, cost::workspace_bytes(p, kernel.entry->meta, dec.split_k)};
}

} // namespace detail

using namespace detail;
using common::kPktTagBf16Alias;
using common::kPktTagBf16Copy;
using common::kPktTagFp8BlockA8;
using common::kPktTagFp8RowA8;
using common::kPktTagMxfp8A8;
using common::packet_tag_kind;
using common::packet_tag_scale;
using cuda_detail::kPktTagNvfp4Auto;
using cuda_detail::kPktTagNvfp4RowMajor;
using cuda_detail::kPktTagNvfp4Tiled128;
using cuda_detail::kPktTagNvfp4Tiled256;

std::size_t sm12x_linear_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                         QuantLayout layout, std::int32_t n, std::int32_t k,
                                         ActivationPolicy policy, std::int32_t min_tokens,
                                         std::int32_t max_tokens, bool has_bias, bool has_residual,
                                         common::ProjectionKind kind, int split_bm_gcd,
                                         bool has_bf16_input) {
    common::validate_token_range(min_tokens, max_tokens, "linear_workspace_capacity_bytes");
    if (n <= 0 || k <= 0)
        throw std::invalid_argument("linear_workspace_capacity_bytes: invalid geometry");
    const auto pool = pool_for_qtype(cfg, qtype, layout, kind);
    const common::LinearProblemDesc p{.qtype          = qtype,
                                      .layout         = layout,
                                      .m              = n,
                                      .k              = k,
                                      .policy         = policy,
                                      .has_bias       = has_bias,
                                      .has_residual   = has_residual,
                                      .has_bf16_input = has_bf16_input,
                                      .split_bm_gcd   = split_bm_gcd,
                                      .prequantized   = !has_bf16_input,
                                      .kind           = kind};
    // Endpoints of each token tile cover full and predicated CTAs independently.
    // Workspace is monotone within each such interval at fixed K and occupancy.
    std::size_t peak = 0;
    auto probe       = p;
    int covered      = min_tokens - 1;
    for (const auto& kernel : pool) {
        const auto& d = kernel.entry->meta;
        const int end = std::min(max_tokens, d.max_tokens);
        for (int t = std::max(min_tokens, d.min_tokens); t <= end;) {
            const int right = std::min(common::round_up(t, d.bn), end);
            auto check      = [&](int tokens) {
                probe.n = tokens;
                enumerate_kernel(
                    cfg, probe, kernel,
                    [&](const auto&, const cost::Plan& plan) {
                        peak = std::max(peak, plan.workspace_bytes);
                        if (t <= covered + 1) covered = std::max(covered, tokens);
                    },
                    false);
            };
            if (right > t && right % d.bn == 0) check(right - 1);
            check(right);
            if (d.split_k_cap == SplitKCapability::None && d.fixed_split_k == 1 &&
                d.act_path == ActivationPath::A16 && covered >= max_tokens)
                break;
            t = right + 1;
        }
    }
    if (covered < max_tokens && kind != common::ProjectionKind::SwiGlu)
        throw std::invalid_argument("linear: no eligible kernel for token range");
    return peak;
}

std::size_t sm12x_linear_split_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                               QuantLayout layout,
                                               std::span<const std::int32_t> segment_rows,
                                               std::int32_t k, ActivationPolicy policy,
                                               std::int32_t min_tokens, std::int32_t max_tokens,
                                               bool has_bias) {
    const auto total_rows = common::validate_split_widths(segment_rows);
    int gcd               = 0;
    for (int rows : segment_rows) gcd = std::gcd(gcd, rows);
    return sm12x_linear_workspace_bytes(cfg, qtype, layout, total_rows, k, policy, min_tokens,
                                        max_tokens, has_bias, false, common::ProjectionKind::Split,
                                        gcd);
}

std::size_t sm12x_linear_swiglu_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                                QuantLayout layout, std::int32_t gate_up_rows,
                                                std::int32_t k, ActivationPolicy policy,
                                                std::int32_t min_tokens, std::int32_t max_tokens,
                                                bool has_bias) {
    common::validate_token_range(min_tokens, max_tokens, "linear_swiglu_workspace_capacity_bytes");
    if (gate_up_rows <= 0 || (gate_up_rows & 1) != 0 || k <= 0) {
        throw std::invalid_argument("linear_swiglu_workspace_capacity_bytes: invalid geometry");
    }
    // Keep the paired projection's scratch footprint. A two-pass path can compete
    // within this budget, or must be provisioned if there is no paired route.
    const auto pool  = pool_for_qtype(cfg, qtype, layout, common::ProjectionKind::SwiGlu);
    // Keep a full layer of partial tiles available on short projections.
    // Beyond that, a fused BF16 plan must use less than a quarter of the
    // gate/up materialization it avoids. Rank again within this budget so
    // an oversized tail never displaces a feasible smaller projection.
    std::size_t budget = SIZE_MAX;
    if (qtype == QType::BF16) {
        std::size_t tile_elements = 0;
        for (const auto& kernel : pool) {
            const auto& d = kernel.entry->meta;
            if (d.split_k_cap != SplitKCapability::None)
                tile_elements = std::max(tile_elements, std::size_t(d.bm) * d.bn);
        }
        const auto layer = tile_elements * sizeof(float) * cfg.hw.sm_count;
        const auto gate_up_bytes = std::size_t(gate_up_rows) * max_tokens * sizeof(std::uint16_t);
        budget = std::max(layer, (gate_up_bytes - 1) / 4);
    }
    std::size_t peak = 0;
    bool need_linear = false;
    auto consider    = [&](int t, common::ScaleLayout packet, bool bf16) {
        const bool packed = packet != common::ScaleLayout::None;
        const auto dec =
            resolve_route(cfg, qtype, layout, gate_up_rows, t, k, policy, packed, budget,
                             common::ProjectionKind::SwiGlu, has_bias, false, bf16, 0, packet);
        if (!dec.found) {
            need_linear = true;
            return;
        }
        const common::LinearProblemDesc p{qtype,
                                          layout,
                                          gate_up_rows,
                                          t,
                                          k,
                                          policy,
                                          has_bias,
                                          false,
                                          bf16,
                                          0,
                                          packet,
                                          packed,
                                          common::ProjectionKind::SwiGlu};
        peak =
            std::max(peak, cost::workspace_bytes(p, pool[dec.kernel_index].entry->meta, dec.split_k));
    };
    for (int t = min_tokens; t <= max_tokens; ++t) {
        consider(t, common::ScaleLayout::None, true);
        std::array<bool, static_cast<std::size_t>(common::ScaleLayout::Pack32G256) + 1> visited{};
        for (const auto& item : pool_for_qtype(cfg, qtype, layout)) {
            const auto& d = item.entry->meta;
            if (d.act_path == ActivationPath::A16 ||
                !common::policy_allows_path(policy, d.act_path) || t < d.min_tokens ||
                t > d.max_tokens || gate_up_rows % d.align_m || k % d.align_k ||
                visited[int(d.scale_layout)])
                continue;
            visited[int(d.scale_layout)] = true;
            consider(t, d.scale_layout, false);
            consider(t, d.scale_layout, true);
        }
    }
    if (need_linear) {
        const auto linear = sm12x_linear_workspace_bytes(
            cfg, qtype, layout, gate_up_rows, k, policy, min_tokens, max_tokens, has_bias, false);
        const auto tmp = common::align_up<256>(std::size_t(gate_up_rows) * max_tokens * 2);
        peak           = std::max(peak, tmp + linear);
    }
    return peak;
}

std::size_t sm12x_linear_swiglu_to_packet_workspace_bytes(
    const TargetLinearConfig& cfg, QType qtype, QuantLayout layout, std::int32_t gate_up_rows,
    std::int32_t k, const ActivationPacketPlan& out_plan, ActivationPolicy policy,
    std::int32_t min_tokens, std::int32_t max_tokens, bool has_bias) {
    common::validate_token_range(min_tokens, max_tokens,
                                 "linear_swiglu_to_packet_workspace_capacity_bytes");
    if (gate_up_rows <= 0 || (gate_up_rows & 1) != 0 || k <= 0) {
        throw std::invalid_argument(
            "linear_swiglu_to_packet_workspace_capacity_bytes: invalid geometry");
    }
    const std::int32_t half_n     = gate_up_rows / 2;
    const std::uint32_t plan_kind = packet_tag_kind(out_plan.opaque_encoding_tag);
    if (plan_kind == kPktTagBf16Alias || plan_kind == kPktTagBf16Copy) {
        return sm12x_linear_swiglu_workspace_bytes(cfg, qtype, layout, gate_up_rows, k, policy,
                                                   min_tokens, max_tokens, has_bias);
    }

    const auto sw = sm12x_linear_swiglu_workspace_bytes(cfg, qtype, layout, gate_up_rows, k, policy,
                                                        min_tokens, max_tokens, has_bias);
    return common::align_up<256>(std::size_t(half_n) * max_tokens * 2) +
           std::max(sw, out_plan.prepare_scratch_bytes);
}

std::size_t sm12x_linear_candidates_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                                    QuantLayout layout, std::int32_t n,
                                                    std::int32_t k, const CandidateSpec& spec,
                                                    ActivationPolicy policy,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens, bool has_bias) {
    common::validate_token_range(min_tokens, max_tokens,
                                 "linear_candidates_workspace_capacity_bytes");
    common::validate_candidate_spec(spec, n, MemoryKind::Device, 0, false);
    const bool opaque = (qtype == QType::MXFP8 || qtype == QType::FP8_E4M3FN_ROW_BF16) &&
                        common::policy_allows_path(policy, ActivationPath::A8);
    const auto linear_ws = sm12x_linear_workspace_bytes(cfg, qtype, layout, n, k, policy,
                                                        min_tokens, max_tokens, has_bias, false);
    return candidates::candidates_workspace_envelope_bytes(
        cfg.hw, qtype, layout, policy, n, k, spec, min_tokens, max_tokens,
        [&](int t) {
            auto est      = estimate_linear(cfg, qtype, layout, n, t, k, policy, has_bias);
            est.linear_ws = linear_ws;
            return est;
        },
        opaque, cfg.candidates_occ);
}

std::vector<common::tuning::PoolDescriptorInfo>
sm12x_dump_linear_pool_descriptors(const TargetLinearConfig& cfg) {
    struct Entry {
        const char* label;
        QType qtype;
        const BoundModule& module;
    };

    const Entry entries[] = {
        {"BF16", QType::BF16, cfg.bf16},
        {"FP8", QType::FP8_E4M3FN_ROW_BF16, cfg.fp8_row},
        {"NVFP4", QType::NVFP4, cfg.nvfp4},
        {"MXFP8", QType::MXFP8, cfg.mxfp8},
        {"FP8_BLOCK_FP32", QType::FP8_E4M3FN_BLOCK128X128_FP32, cfg.fp8_block},
        {"Q8", QType::Q8_G32_FP16, cfg.q8},
        {"Q4", QType::Q4_G64_FP16, cfg.q4},
        {"Q5", QType::Q5_G64_FP16, cfg.q5},
        {"Q6", QType::Q6_G64_FP16, cfg.q6},
    };
    std::vector<common::tuning::PoolDescriptorInfo> out;
    for (const auto& e : entries) {
        for (const auto& kernel : e.module.linear) {
            const auto& d = *kernel.entry->descriptor;
            common::tuning::PoolDescriptorInfo info{};
            info.qtype_name            = e.label;
            info.kernel_id             = d.id;
            info.name                  = d.name;
            info.archetype             = kernel_archetype_name(d.archetype);
            info.act_path              = d.act_path;
            info.bm                    = d.bm;
            info.bn                    = d.bn;
            info.bk                    = d.bk;
            info.k_warps               = d.k_warps;
            info.min_blocks            = d.min_blocks_per_sm;
            info.warps_per_cta         = d.warps_per_cta;
            info.align_m               = d.align_m;
            info.align_k               = d.align_k;
            info.min_k                 = d.min_k;
            info.max_k                 = d.max_k;
            info.min_tokens            = d.min_tokens;
            info.max_tokens            = d.max_tokens;
            info.split_k_cap           = d.split_k_cap;
            info.internal_tail_split_k = d.internal_tail_split_k;
            info.fixed_split_k         = d.fixed_split_k;
            info.fused_quantize        = d.fused_quantize;
            info.single_k_step         = d.single_k_step;
            const auto meta            = variant_meta(
                kernel,
                {.qtype = e.qtype, .m = d.bm, .n = d.bn, .k = std::clamp(1024, d.min_k, d.max_k)},
                SplitKMode::None);
            info.split_row_granularity = meta.split_row_granularity;
            info.dynamic_smem_bytes    = meta.dynamic_smem_bytes;
            info.real_occ              = meta.real_occ;
            info.scale_layout          = meta.scale_layout;
            info.epilogue_mask         = meta.epilogue_mask;
            info.uses_group_w_ratios   = meta.uses_group_w_ratios;
            if (const auto* sw = find_descriptor(e.module.swiglu, d.id)) {
                info.supports_swiglu     = true;
                info.supports_swiglu_pkt = sw->entry->packet_output;
            }
            out.push_back(std::move(info));
        }
    }
    return out;
}

std::vector<common::tuning::PoolCandidateInfo>
sm12x_inspect_linear_pool(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout,
                          std::int32_t n, std::int32_t k, std::int32_t tokens,
                          ActivationPolicy policy, bool has_bias, bool has_residual,
                          bool prequantized, common::ProjectionKind kind, bool has_bf16_input,
                          int split_bm_gcd, common::ScaleLayout packet_layout,
                          std::size_t workspace_limit) {
    const auto pool = pool_for_qtype(cfg, qtype, layout, kind);
    const common::LinearProblemDesc p{qtype,
                                      layout,
                                      n,
                                      tokens,
                                      k,
                                      policy,
                                      has_bias,
                                      has_residual,
                                      has_bf16_input,
                                      split_bm_gcd,
                                      packet_layout,
                                      prequantized,
                                      kind,
                                      workspace_limit};
    std::vector<common::tuning::PoolCandidateInfo> out;
    const auto best = rank(cfg, p, pool, SwiGluPacketKind::None,
                           [&](const KernelDescriptor& d, const common::KernelMeta& meta,
                               const cost::Plan& plan, double price) {
                               common::tuning::PoolCandidateInfo info{};
                               info.kernel_id             = d.id;
                               info.name                  = d.name;
                               info.archetype             = kernel_archetype_name(d.archetype);
                               info.act_path              = d.act_path;
                               info.bm                    = d.bm;
                               info.bn                    = d.bn;
                               info.bk                    = d.bk;
                               info.min_blocks            = d.min_blocks_per_sm;
                               info.warps_per_cta         = d.warps_per_cta;
                               info.meta                  = meta;
                               info.split_row_granularity = meta.split_row_granularity;
                               info.dynamic_smem_bytes    = meta.dynamic_smem_bytes;
                               info.real_occ              = meta.real_occ;
                               info.scale_layout          = meta.scale_layout;
                               info.epilogue_mask         = meta.epilogue_mask;
                               info.uses_group_w_ratios   = meta.uses_group_w_ratios;
                               info.split_k_cap           = meta.split_k_cap;
                               info.split_k               = plan.split;
                               info.raster                = plan.raster;
                               info.workspace_bytes       = plan.workspace_bytes;
                               info.est_us                = price;
                               out.push_back(std::move(info));
                           }, true);
    for (auto& candidate : out) {
        candidate.selected_by_heuristic = best.found && best.kernel_id == candidate.kernel_id &&
                                          best.split_k.mode == candidate.split_k.mode &&
                                          best.split_k.splits == candidate.split_k.splits &&
                                          best.split_k.split_ctas == candidate.split_k.split_ctas &&
                                          best.raster.order == candidate.raster.order &&
                                          best.raster.group_size == candidate.raster.group_size;
    }
    return out;
}

} // namespace ninfer::ops::sm12x
