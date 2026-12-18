#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "shared/sm12x/linear/core/sm12x_route.h"

#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/operands.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/candidates/candidates_pool.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"
#include "shared/sm12x/linear/q8/q8_pool.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"
#include "shared/sm12x/linear/q4/q4_pool.cuh"
#include "shared/sm12x/linear/q5/q5_pool.cuh"
#include "shared/sm12x/linear/q6/q6_pool.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_packet.h"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x {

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
    const KernelDescriptor* pool_ptr = nullptr;
    std::size_t pool_size            = 0;
    int sm_count                     = 0;
    std::int32_t m                   = 0;
    std::int32_t n                   = 0;
    std::int32_t k                   = 0;
    std::uint8_t qtype               = 0;
    std::uint8_t layout              = 0;
    std::uint8_t policy              = 0;
    std::uint8_t flags               = 0;

    bool operator==(const RouteCacheKey&) const noexcept = default;
};

struct RouteCacheSlot {
    RouteCacheKey key{};
    common::RouteDecision val{};
    bool valid = false;
};

[[nodiscard]] std::size_t hash_route_key(const RouteCacheKey& k) noexcept {
    std::uint64_t h = reinterpret_cast<std::uintptr_t>(k.pool_ptr);
    auto mix = [&](std::uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<std::uint64_t>(k.pool_size));
    mix(static_cast<std::uint64_t>(k.sm_count));
    mix((static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.m)) << 32) |
        static_cast<std::uint32_t>(k.n));
    mix((static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.k)) << 32) |
        (static_cast<std::uint32_t>(k.qtype) << 24) |
        (static_cast<std::uint32_t>(k.layout) << 16) |
        (static_cast<std::uint32_t>(k.policy) << 8) |
        static_cast<std::uint32_t>(k.flags));
    return static_cast<std::size_t>(h ^ (h >> 33));
}

} // namespace

const sm12x::KernelDescriptor* find_descriptor(std::span<const sm12x::KernelDescriptor> pool,
                                                std::uint32_t id) noexcept {
    for (const auto& d : pool) {
        if (d.id == id) { return &d; }
    }
    return nullptr;
}

std::span<const sm12x::KernelDescriptor> pool_for_qtype(const TargetLinearConfig& cfg,
                                                         QType qtype, QuantLayout layout) {
    switch (qtype) {
    case QType::BF16:
        if (layout != QuantLayout::Contiguous) {
            throw std::invalid_argument("BF16 linear requires QuantLayout::Contiguous");
        }
        return cfg.bf16_pool;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (layout != QuantLayout::BlockScaleK16M128x4) {
            throw std::invalid_argument("NVFP4 linear requires QuantLayout::BlockScaleK16M128x4");
        }
        return cfg.nvfp4_pool;
    case QType::Q8_G32_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q8_G32_FP16 linear requires QuantLayout::RowSplit");
        }
        return cfg.q8_pool;
    case QType::FP8_E4M3FN_ROW_BF16:
        if (layout != QuantLayout::RowScale) {
            throw std::invalid_argument("FP8_E4M3FN_ROW_BF16 linear requires QuantLayout::RowScale");
        }
        return cfg.fp8_row_pool;
    case QType::MXFP8:
        if (layout != QuantLayout::RowGroupScale) {
            throw std::invalid_argument("MXFP8 linear requires QuantLayout::RowGroupScale");
        }
        return cfg.mxfp8_pool;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        if (layout != QuantLayout::BlockScaleM128K128) {
            throw std::invalid_argument("FP8_E4M3FN_BLOCK128X128_FP32 requires QuantLayout::BlockScaleM128K128");
        }
        return cfg.fp8_block_pool;
    case QType::Q4_G64_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q4_G64_FP16 linear requires QuantLayout::RowSplit");
        }
        return cfg.q4_pool;
    case QType::Q5_G64_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q5_G64_FP16 linear requires QuantLayout::RowSplit");
        }
        return cfg.q5_pool;
    case QType::Q6_G64_FP16:
        if (layout != QuantLayout::RowSplit) {
            throw std::invalid_argument("Q6_G64_FP16 linear requires QuantLayout::RowSplit");
        }
        return cfg.q6_pool;
    default:
        throw std::invalid_argument("linear: unsupported QType on this target");
    }
}

ActivationPolicy effective_policy_for_weight(QType qtype, ActivationPolicy policy,
                                             float weight_input_scale) noexcept {
    if (qtype == QType::NVFP4_MUL && weight_input_scale <= 0.0F) {
        return ActivationPolicy::A16Only;
    }
    if (qtype == QType::NVFP4 && weight_input_scale <= 0.0F) {
        return ActivationPolicy::A16Only;
    }
    return policy;
}

std::size_t route_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                  const sm12x::KernelDescriptor& desc,
                                  const common::SplitKPlan& sk, const common::RasterPlan& rast,
                                  std::int32_t m, std::int32_t n, std::int32_t k,
                                  bool prequantized) {
    if (qtype == QType::BF16 || qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16 ||
        qtype == QType::Q6_G64_FP16 || qtype == QType::Q8_G32_FP16) {
        if (sk.mode == common::SplitKMode::None) { return 0; }
        const auto sched      = make_runtime_schedule(m, n, k, desc.bm, desc.bn, desc.bk, rast, sk);
        const std::size_t raw = split_k_partial_bytes(sched, m, n, desc.bm, desc.bn);
        return raw > 0 ? common::align_up<256>(raw) : 0;
    }
    if (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) {
        if (desc.act_path != common::ActivationPath::A4) { return 0; }
        const auto layout   = nvfp4::nvfp4_required_scale_layout(desc.id);
        const int fixed_p   = nvfp4::nvfp4_tma_split_partitions(desc.id);
        const int eff_parts = fixed_p > 1
                                  ? fixed_p
                                  : (sk.mode == common::SplitKMode::Uniform ? sk.splits : 1);
        std::size_t total   = 0;
        if (!prequantized) {
            total += common::align_up<256>(nvfp4::nvfp4_a4_code_bytes(n, k));
            total += common::align_up<256>(nvfp4::nvfp4_a4_scale_bytes(n, k, layout));
        }
        if (eff_parts > 1) {
            const int capped = std::min(eff_parts, std::max<int>(1, k / 256));
            total += common::align_up<256>(nvfp4::nvfp4_a4_split_k_partial_bytes(m, n, capped));
        }
        return total;
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        if (desc.act_path != common::ActivationPath::A8) { return 0; }
        std::size_t total = prequantized ? 0ULL : fp8_row::fp8_a8_packet_bytes(n, k);
        const std::size_t legacy_pb =
            fp8_row::fp8_row_tma_split_partial_bytes(desc.id, cfg.hw.sm_count);
        if (legacy_pb > 0) {
            total += common::align_up<256>(legacy_pb);
        } else if (sk.mode != common::SplitKMode::None) {
            const auto sched      = make_runtime_schedule(m, n, k, desc.bm, desc.bn, desc.bk, rast, sk);
            const std::size_t raw = split_k_partial_bytes(sched, m, n, desc.bm, desc.bn);
            if (raw > 0) { total += common::align_up<256>(raw); }
        }
        return total;
    }
    if (qtype == QType::MXFP8) {
        std::size_t total = 0;
        if (desc.act_path == common::ActivationPath::A8 && !prequantized) {
            total += mxfp8::mxfp8_a8_packet_bytes(n, k);
        }
        if (sk.mode != common::SplitKMode::None) {
            const auto sched      = make_runtime_schedule(m, n, k, desc.bm, desc.bn, desc.bk, rast, sk);
            const std::size_t raw = split_k_partial_bytes(sched, m, n, desc.bm, desc.bn);
            if (raw > 0) { total += common::align_up<256>(raw); }
        }
        return total;
    }
    if ((qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16)) {
        std::size_t total = 0;
        if (desc.act_path == common::ActivationPath::A8 && !prequantized) {
            total += fp8_block::fp8_block_a8_packet_bytes(n, k);
        }
        if (sk.mode != common::SplitKMode::None) {
            const auto sched      = make_runtime_schedule(m, n, k, desc.bm, desc.bn, desc.bk, rast, sk);
            const std::size_t raw = split_k_partial_bytes(sched, m, n, desc.bm, desc.bn);
            if (raw > 0) { total += common::align_up<256>(raw); }
        }
        return total;
    }
    return 0;
}

bool packet_matches_nvfp4_a4(const ActivationPacket* pkt, const Weight& w,
                             nvfp4::Nvfp4ScaleLayout needed_layout) noexcept {
    if (!pkt || !pkt->opaque_storage.data || pkt->opaque_storage.bytes == 0) { return false; }
    const std::uint32_t kind = packet_tag_kind(pkt->opaque_encoding_tag);
    nvfp4::Nvfp4ScaleLayout pkt_layout{};
    if (kind == kPktTagNvfp4RowMajor) pkt_layout = nvfp4::Nvfp4ScaleLayout::RowMajor;
    else if (kind == kPktTagNvfp4Tiled128) pkt_layout = nvfp4::Nvfp4ScaleLayout::Tiled128;
    else if (kind == kPktTagNvfp4Tiled256) pkt_layout = nvfp4::Nvfp4ScaleLayout::Tiled256;
    else return false;
    if (pkt_layout != needed_layout) { return false; }
    const float pkt_scale = packet_tag_scale(pkt->opaque_encoding_tag);
    const float ref_scale = w.input_scale;
    return pkt_scale == ref_scale;
}

// Short token strips reuse a full weight tile before moving on to
// another row. The grouped traversal reloads the tile after a long gap.
static common::RasterPlan projection_raster(const TargetLinearConfig& cfg,
                                            const KernelDescriptor& d, const ProblemDesc& p,
                                            common::RasterPlan fallback) {
    if (p.qtype != QType::BF16 || p.kind != common::ProjectionKind::Linear) { return fallback; }
    if (d.id == bf16::kBf16Sliced_32x64_KW8) { return {common::RasterOrder::TokenFast, 1}; }
    if (cfg.hw.rank_cold && p.k == 2048 && p.n >= 3 * d.bn && p.n <= 6 * d.bn &&
        (d.id == bf16::kBf16PersistTma_128x128_K64 || d.id == bf16::kBf16Tma_128x128_K64)) {
        return {common::RasterOrder::TokenFast, 1};
    }
    return fallback;
}

common::RouteDecision resolve_route(const TargetLinearConfig& cfg, QType qtype,
                                    QuantLayout layout, std::int32_t m, std::int32_t n,
                                    std::int32_t k, ActivationPolicy policy, bool prequantized,
                                    bool has_workspace, common::ProjectionKind kind) {
    const auto pool = pool_for_qtype(cfg, qtype, layout);
    const RouteCacheKey key{
        .pool_ptr  = pool.data(),
        .pool_size = pool.size(),
        .sm_count  = cfg.hw.sm_count,
        .m         = m,
        .n         = n,
        .k         = k,
        .qtype     = static_cast<std::uint8_t>(qtype),
        .layout    = static_cast<std::uint8_t>(layout),
        .policy    = static_cast<std::uint8_t>(policy),
        .flags     = static_cast<std::uint8_t>((prequantized ? 1U : 0U) | (has_workspace ? 2U : 0U) |
                                              (static_cast<unsigned>(kind) << 2)),
    };
    thread_local std::array<RouteCacheSlot, 64> cache{};
    auto& slot = cache[hash_route_key(key) & 63U];
    if (slot.valid && slot.key == key) { return slot.val; }

    const sm12x::ProblemDesc prob{
        .qtype         = qtype,
        .m             = m,
        .n             = n,
        .k             = k,
        .policy        = policy,
        .prequantized  = prequantized,
        .has_workspace = has_workspace,
        .allow_split_k = has_workspace,
        .kind          = kind,
    };

    auto dec = sm12x::select_best_generic_kernel(cfg.hw, pool, prob);
    if (!dec.found) {
        throw std::invalid_argument("linear: no eligible kernel in pool for requested geometry");
    }
    dec.raster = projection_raster(cfg, pool[dec.kernel_index], prob, dec.raster);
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

double swiglu_out_bytes_per_elem(SwiGluPacketKind pkind) noexcept {
    // The cost model counts gate and up rows. Each pair emits one value.
    switch (pkind) {
    case SwiGluPacketKind::Nvfp4RowMajor:
    case SwiGluPacketKind::Nvfp4Tiled128:
    case SwiGluPacketKind::Nvfp4Tiled256: return 0.5 * (0.5 + 1.0 / 16.0);
    case SwiGluPacketKind::Mxfp8: return 0.5 * (1.0 + 1.0 / 32.0);
    default: return 1.0;
    }
}

bool swiglu_qtype_allows_generic_split_k(QType qtype) noexcept {
    // NVFP4 A4 TMA Split-K and FP8_ROW A8 TMA TailWave Split-K are encoded directly as
    // fixed_split_k / internal_tail_split_k descriptors; BF16 supports fused Uniform & TailWave Split-K.
    return qtype == QType::BF16;
}

bool swiglu_kernel_supports_fused(QType qtype, const sm12x::KernelDescriptor& d,
                                  std::int32_t gate_up_rows, std::int32_t k,
                                  SwiGluPacketKind want_pkt) noexcept {
    const std::int32_t half_n = gate_up_rows / 2;
    (void)k;
    if (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) {
        if (d.id >= nvfp4::kNvfp4A4Tma_T128_R128_K256 &&
            d.id <= nvfp4::kNvfp4A4Tma_T256_R128_K256_SK2) {
            const int parts = nvfp4::nvfp4_tma_split_partitions(d.id);
            if (parts > 1) {
                return want_pkt == SwiGluPacketKind::None && (gate_up_rows % d.bm) == 0;
            }
            if ((half_n % 128) != 0) { return false; }
            if (want_pkt == SwiGluPacketKind::None ||
                want_pkt == SwiGluPacketKind::Nvfp4RowMajor ||
                want_pkt == SwiGluPacketKind::Mxfp8) {
                return true;
            }
            if (want_pkt == SwiGluPacketKind::Nvfp4Tiled128 ||
                want_pkt == SwiGluPacketKind::Nvfp4Tiled256) {
                return (half_n % 256) == 0;
            }
            return false;
        }
        if (d.act_path == common::ActivationPath::A4) {
            if ((gate_up_rows % d.bm) != 0) { return false; }
            if (want_pkt == SwiGluPacketKind::None ||
                want_pkt == SwiGluPacketKind::Nvfp4RowMajor ||
                want_pkt == SwiGluPacketKind::Mxfp8) {
                return true;
            }
            if (want_pkt == SwiGluPacketKind::Nvfp4Tiled128 ||
                want_pkt == SwiGluPacketKind::Nvfp4Tiled256) {
                return (half_n % 256) == 0;
            }
            return false;
        }
        if (d.archetype == sm12x::KernelArchetype::CpAsyncMma) {
            if ((gate_up_rows % d.bm) != 0) { return false; }
            if (want_pkt == SwiGluPacketKind::None) { return true; }
            return want_pkt == SwiGluPacketKind::Nvfp4RowMajor && ((d.bm / 2) % 16) == 0;
        }
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.archetype == sm12x::KernelArchetype::SlicedKMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        // GEMV / SIMT: StagedRaw schedules require half_n % 128 == 0; Direct schedules work for any align_m.
        const bool is_staged =
            d.id == nvfp4::kNvfp4A16Gemv_W4_R2_V16_Staged ||
            d.id == nvfp4::kNvfp4A16Gemv_W8_R2_V16_Staged ||
            d.id == nvfp4::kNvfp4A16Gemv_W8_R4_V16_Staged ||
            d.id == nvfp4::kNvfp4A16Gemv_W8_R2_V16_Stream ||
            d.id == nvfp4::kNvfp4A16Simt_T2_W8_R2_Shared ||
            d.id == nvfp4::kNvfp4A16Simt_T2_R4_W2_Staged ||
            d.id == nvfp4::kNvfp4A16Simt_T4_W8_R2_Shared;
        return is_staged ? ((half_n % 128) == 0) : ((half_n % 8) == 0);
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id == fp8_row::kFp8RowA16SplitKGemv_R4_KW4_V8 ||
            d.id == fp8_row::kFp8RowA16SplitKGemv_R4_KW2_V16) {
            return false;
        }
        return (gate_up_rows % d.bm) == 0;
    }
    if (qtype == QType::MXFP8) {
        if ((gate_up_rows % d.bm) != 0) { return false; }
        if (want_pkt == SwiGluPacketKind::None) { return true; }
        if (d.act_path != common::ActivationPath::A8) { return false; }
        if (want_pkt == SwiGluPacketKind::Mxfp8) { return ((d.bm / 2) % 32) == 0; }
        if (want_pkt == SwiGluPacketKind::Nvfp4RowMajor) { return ((d.bm / 2) % 16) == 0; }
        return false;
    }
    if ((qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16)) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        // The paired A16 fragment predicates the last eight-row group.
        if (d.archetype == sm12x::KernelArchetype::CpAsyncMma) { return true; }
        if (d.id == fp8_block::kFp8BlockA8Tma_192x96_K128_S2 ||
            d.id == fp8_block::kFp8BlockA8Tma_192x128_K128_S2) {
            return (gate_up_rows % d.bm) == 0 && (half_n % 32) == 0;
        }
        if (d.archetype == sm12x::KernelArchetype::TmaMma) {
            return (gate_up_rows % d.bm) == 0 && (gate_up_rows % 128) == 0 &&
                   (half_n % (d.bm / 2)) == 0;
        }
        return (gate_up_rows % d.bm) == 0;
    }
    if (qtype == QType::Q8_G32_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id == q8::kQ8Grouped_T16_KW2 || d.id == q8::kQ8Grouped_T32_KW2) { return false; }
        if (d.archetype == sm12x::KernelArchetype::TmaMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        if (d.archetype == sm12x::KernelArchetype::CpAsyncMma &&
            d.id != q8::kQ8Mma_Fallback_Pred) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::Q4_G64_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id == q4::kQ4Gemv_R1_W8) { return false; }
        if (d.archetype == sm12x::KernelArchetype::TmaMma ||
            d.archetype == sm12x::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::Q5_G64_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id >= q5::kQ5Direct_R1_T1_W4 && d.id <= q5::kQ5Direct_R1_T4_W2) { return false; }
        if (d.archetype == sm12x::KernelArchetype::TmaMma ||
            d.archetype == sm12x::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::Q6_G64_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.archetype == sm12x::KernelArchetype::TmaMma ||
            d.archetype == sm12x::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::BF16) {
        if (d.id == bf16::kBf16Sliced_32x64_KW8) { return false; }
        // A TMA gate needs whole 16-row fragments in each branch.
        if (d.archetype == sm12x::KernelArchetype::TmaMma && d.bm % 32 != 0) { return false; }
        // A one-row CTA cannot produce both halves of a fused gate.
        if (d.bm < 2) { return false; }
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.archetype == sm12x::KernelArchetype::TmaMma ||
            d.archetype == sm12x::KernelArchetype::PersistentTmaMma ||
            d.archetype == sm12x::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    return false;
}

std::size_t swiglu_route_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                         const sm12x::KernelDescriptor& desc,
                                         const common::SplitKPlan& sk,
                                         const common::RasterPlan& rast,
                                         std::int32_t gate_up_rows, std::int32_t tokens,
                                         std::int32_t k, bool prequantized) {
    const common::SplitKPlan eff_sk =
        swiglu_qtype_allows_generic_split_k(qtype) ? sk : common::SplitKPlan{};
    return route_workspace_bytes(cfg, qtype, desc, eff_sk, rast, gate_up_rows, tokens, k,
                                 prequantized);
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
                                         std::int32_t max_tokens, bool, bool,
                                         common::ProjectionKind kind) {
    common::validate_token_range(min_tokens, max_tokens, "linear_workspace_capacity_bytes");
    if (n <= 0 || k <= 0) {
        throw std::invalid_argument("linear_workspace_capacity_bytes: n and k must be > 0");
    }
    const auto pool = pool_for_qtype(cfg, qtype, layout);

    std::size_t peak = 0;
    const bool a4 = (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) &&
                    policy == ActivationPolicy::AllowA4;
    const bool a8 = (qtype == QType::FP8_E4M3FN_ROW_BF16 ||
                     (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) || qtype == QType::MXFP8) &&
                    common::policy_allows_path(policy, common::ActivationPath::A8);
    auto consider = [&](std::int64_t t) {
        if (t < min_tokens || t > max_tokens) { return; }
        auto consider_route = [&](bool prequantized) {
            const auto dec = resolve_route(cfg, qtype, layout, n,
                                           static_cast<std::int32_t>(t), k, policy, prequantized, true, kind);
            const auto& d = pool[dec.kernel_index];
            // A4 packets can require requantization when the selected scale layout differs.
            peak = std::max(peak, route_workspace_bytes(cfg, qtype, d, dec.split_k, dec.raster,
                                                        n, static_cast<std::int32_t>(t), k,
                                                        prequantized && !a4));
        };
        consider_route(false);
        if (a4 || a8) { consider_route(true); }
    };
    auto scan = [&](std::int64_t first, std::int64_t last) {
        for (auto t = first; t <= last; ++t) { consider(t); }
    };

    if (max_tokens - min_tokens <= 64) {
        scan(min_tokens, max_tokens);
        return peak;
    }

    // Probe range endpoints and each eligible descriptor's critical regime boundaries in O(|pool|),
    // then combine with the exact per-descriptor analytical upper bound below.
    consider(min_tokens);
    consider(max_tokens);

    // Packet sizes and fixed-partition workspace are monotonic in the token count.
    // Generic uniform Split-K fits below one wave, and tail-wave uses at most one
    // wave of tile-sized partials. Bound both independently of the selected routes.
    for (const auto& d : pool) {
        const auto first_t = std::max(min_tokens, d.min_tokens);
        const auto last_t  = std::min(max_tokens, d.max_tokens);
        if (first_t > last_t || n % d.align_m != 0 || k % d.align_k != 0 || k > d.max_k ||
            !common::policy_allows_path(policy, d.act_path)) {
            continue;
        }
        consider(first_t);
        consider(last_t);
        const auto packet_and_fixed =
            route_workspace_bytes(cfg, qtype, d, {}, {}, n, last_t, k, false);
        const auto kt         = common::div_up(k, d.bk);
        const auto tm         = common::div_up(n, d.bm);
        const auto wave_slots = sm12x::kernel_wave_slots(cfg.hw, d);
        std::size_t partials  = 0;
        if (d.split_k_cap == common::SplitKCapability::Uniform ||
            d.split_k_cap == common::SplitKCapability::Both) {
            const auto uniform_tile_cap =
                std::max<std::int32_t>(wave_slots - 1, 2 * cfg.hw.sm_count - 1);
            const auto uniform_last_t =
                std::min<std::int64_t>(last_t, static_cast<std::int64_t>(uniform_tile_cap / tm) * d.bn);
            if (uniform_last_t >= first_t) {
                consider(uniform_last_t);
                consider(uniform_last_t + 1);
                for (const auto splits : sm12x::kUniformSplitKParts) {
                    const bool k_ok = (kt >= 2 * splits) || (tm <= cfg.hw.sm_count / 2 && kt >= splits);
                    if (k_ok) {
                        partials = std::max(partials,
                            static_cast<std::size_t>(splits) * n * uniform_last_t * sizeof(float));
                    }
                }
            }
        }
        if ((d.split_k_cap == common::SplitKCapability::TailWave ||
             d.split_k_cap == common::SplitKCapability::Both) &&
            kt >= 2 && static_cast<std::int64_t>(tm) * common::div_up(last_t, d.bn) > wave_slots) {
            const auto tail_start_t =
                static_cast<std::int64_t>(common::div_up(wave_slots, tm)) * d.bn + 1;
            consider(tail_start_t);
            partials = std::max(partials, static_cast<std::size_t>(wave_slots) * d.bm * d.bn *
                                              sizeof(float));
        }
        peak = std::max(peak, packet_and_fixed + common::align_up<256>(partials));
    }
    return peak;
}

std::size_t sm12x_linear_split_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                               QuantLayout layout,
                                               std::span<const std::int32_t> segment_rows,
                                               std::int32_t k, ActivationPolicy policy,
                                               std::int32_t min_tokens, std::int32_t max_tokens,
                                               bool has_bias) {
    if (segment_rows.empty() || segment_rows.size() > common::kMaxLinearSplitSegments) {
        throw std::invalid_argument("linear_split_workspace_capacity_bytes: invalid segment count");
    }
    std::int32_t total_rows = 0;
    for (std::int32_t r : segment_rows) {
        if (r <= 0) {
            throw std::invalid_argument("linear_split_workspace_capacity_bytes: non-positive segment");
        }
        total_rows += r;
    }
    return sm12x_linear_workspace_bytes(cfg, qtype, layout, total_rows, k, policy, min_tokens,
                                        max_tokens, has_bias, false, common::ProjectionKind::Split);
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
    const auto pool = pool_for_qtype(cfg, qtype, layout);
    const bool a4   = (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) &&
                      policy == ActivationPolicy::AllowA4;
    const bool a8   = (qtype == QType::FP8_E4M3FN_ROW_BF16 ||
                       (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) || qtype == QType::MXFP8) &&
                      common::policy_allows_path(policy, common::ActivationPath::A8);
    const auto any_pred      = [](const sm12x::KernelDescriptor&) noexcept { return true; };
    const auto pkt_only_pred = [a4](const sm12x::KernelDescriptor& d) noexcept {
        return a4 ? (d.act_path == common::ActivationPath::A4)
                  : (d.act_path == common::ActivationPath::A8);
    };

    std::size_t peak      = 0;
    bool needs_2pass_any  = false;
    auto consider = [&](std::int64_t t64) {
        if (t64 < min_tokens || t64 > max_tokens) { return; }
        const auto t = static_cast<std::int32_t>(t64);
        auto check_mode = [&](bool preq, auto&& pred) {
            const auto dec = resolve_swiglu_route_pred(
                cfg, qtype, layout, gate_up_rows, t, k, policy, preq, true, SwiGluPacketKind::None,
                pred);
            if (!dec.found) {
                needs_2pass_any = true;
                return;
            }
            peak = std::max(peak, swiglu_route_workspace_bytes(
                                      cfg, qtype, pool[dec.kernel_index], dec.split_k, dec.raster,
                                      gate_up_rows, t, k, preq && !a4));
        };
        check_mode(false, any_pred);
        if (a4 || a8) {
            check_mode(true, any_pred);
            // A quantized-only ActivationPacket omits bf16_view, excluding A16 kernels at execution.
            check_mode(true, pkt_only_pred);
        }
    };

    if (max_tokens - min_tokens <= 1024) {
        for (std::int64_t t = min_tokens; t <= max_tokens; ++t) { consider(t); }
    } else {
        for (std::int64_t t = min_tokens; t <= static_cast<std::int64_t>(min_tokens) + 512; ++t) {
            consider(t);
        }
        for (std::int64_t t = max_tokens - 512; t <= max_tokens; ++t) { consider(t); }
        const std::int32_t probes[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
        for (std::int32_t t : probes) { consider(t); }
    }

    // A measured split may win between the workspace probes. The BF16
    // projection bound covers the fused uniform and tail-wave partials.
    if (qtype == QType::BF16 && max_tokens - min_tokens > 1024 && cfg.hw.rank_cold) {
        peak = std::max(peak, sm12x_linear_workspace_bytes(
            cfg, qtype, layout, gate_up_rows, k, policy, min_tokens, max_tokens, has_bias, false));
    }
    if (needs_2pass_any) {
        const std::size_t lin_ws = sm12x_linear_workspace_bytes(
            cfg, qtype, layout, gate_up_rows, k, policy, min_tokens, max_tokens, has_bias, false);
        const std::size_t tmp_out = common::align_up<256>(
            static_cast<std::size_t>(gate_up_rows) * static_cast<std::size_t>(max_tokens) * 2ULL);
        return std::max(peak, lin_ws + tmp_out);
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

    const auto pool = pool_for_qtype(cfg, qtype, layout);
    const bool a4   = (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) &&
                      policy == ActivationPolicy::AllowA4;
    const bool a8   = (qtype == QType::FP8_E4M3FN_ROW_BF16 ||
                       (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) || qtype == QType::MXFP8) &&
                      common::policy_allows_path(policy, common::ActivationPath::A8);
    const auto any_pred      = [](const sm12x::KernelDescriptor&) noexcept { return true; };
    const auto pkt_only_pred = [a4](const sm12x::KernelDescriptor& d) noexcept {
        return a4 ? (d.act_path == common::ActivationPath::A4)
                  : (d.act_path == common::ActivationPath::A8);
    };

    std::size_t peak         = 0;
    bool all_direct_packet   = true;
    auto consider = [&](std::int64_t t64) {
        if (t64 < min_tokens || t64 > max_tokens) { return; }
        const auto t = static_cast<std::int32_t>(t64);
        const std::uint32_t rt_kind =
            cuda_detail::is_nvfp4_packet_kind(plan_kind)
                ? cuda_detail::resolve_runtime_nvfp4_packet_kind(plan_kind, t, half_n)
                : plan_kind;
        const SwiGluPacketKind want_pkt = packet_kind_from_runtime_tag(rt_kind);
        if (want_pkt == SwiGluPacketKind::None) {
            all_direct_packet = false;
            return;
        }
        auto check_mode = [&](bool preq, auto&& pred) {
            const auto dec = resolve_swiglu_route_pred(cfg, qtype, layout, gate_up_rows, t, k,
                                                       policy, preq, true, want_pkt, pred);
            if (!dec.found) {
                all_direct_packet = false;
                return;
            }
            peak = std::max(peak, swiglu_route_workspace_bytes(
                                      cfg, qtype, pool[dec.kernel_index], dec.split_k, dec.raster,
                                      gate_up_rows, t, k, preq && !a4));
        };
        check_mode(false, any_pred);
        if (a4 || a8) {
            check_mode(true, any_pred);
            check_mode(true, pkt_only_pred);
        }
    };

    if (max_tokens - min_tokens <= 1024) {
        for (std::int64_t t = min_tokens; t <= max_tokens; ++t) { consider(t); }
    } else {
        for (std::int64_t t = min_tokens; t <= static_cast<std::int64_t>(min_tokens) + 512; ++t) {
            consider(t);
        }
        for (std::int64_t t = max_tokens - 512; t <= max_tokens; ++t) { consider(t); }
        const std::int32_t probes[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
        for (std::int32_t t : probes) { consider(t); }
    }

    if (all_direct_packet) { return peak; }

    const std::size_t sw_ws = sm12x_linear_swiglu_workspace_bytes(
        cfg, qtype, layout, gate_up_rows, k, policy, min_tokens, max_tokens, has_bias);
    const std::size_t mid_bf16 = common::align_up<256>(
        static_cast<std::size_t>(half_n) * static_cast<std::size_t>(max_tokens) * 2ULL);
    return std::max(peak, sw_ws + mid_bf16 + out_plan.prepare_scratch_bytes);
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
    const bool all_fused =
        candidates::can_fuse_linear_candidates(qtype, layout, n, k, spec, policy, min_tokens) &&
        candidates::can_fuse_linear_candidates(qtype, layout, n, k, spec, policy, max_tokens);
    // The partial buffer peaks at the end of either panel regime.
    const auto partial_bytes = [&](int t) {
        return candidates::can_fuse_linear_candidates(qtype, layout, n, k, spec, policy, t)
                   ? candidates::fused_candidates_workspace_bytes(qtype, k, n, t, spec)
                   : std::size_t{0};
    };
    const auto last_fused =
        std::min(max_tokens, candidates::candidate_token_limit(qtype, k, n, spec));
    auto fused_ws = last_fused >= min_tokens ? partial_bytes(last_fused) : 0;
    const int panel_limit = qtype == QType::Q4_G64_FP16 ? candidates::kQ4SlicedTokens
                                                       : candidates::kSmallPanelTokens;
    if (min_tokens <= panel_limit && max_tokens > panel_limit) {
        fused_ws = std::max(fused_ws, partial_bytes(panel_limit));
    }
    std::size_t lin_ws = 0;
    if (all_fused) {
        // Only an opaque A8 packet without a BF16 view can need logits
        // here. Its route may have stricter row alignment than the fused
        // producer. Never require that route for an ordinary BF16 input.
        if ((qtype != QType::MXFP8 && qtype != QType::FP8_E4M3FN_ROW_BF16) ||
            !common::policy_allows_path(policy, common::ActivationPath::A8)) {
            return fused_ws;
        }
        const auto pool = pool_for_qtype(cfg, qtype, layout);
        bool needs_logits = false;
        for (int t = min_tokens; t <= max_tokens; ++t) {
            const ProblemDesc prob{.qtype = qtype, .m = n, .n = t, .k = k, .policy = policy,
                                   .prequantized = true, .has_workspace = true, .allow_split_k = true};
            const auto dec = select_best_generic_kernel(cfg.hw, pool, prob);
            if (!dec.found || pool[dec.kernel_index].act_path != common::ActivationPath::A8) {
                continue;
            }
            needs_logits = true;
            lin_ws = std::max(lin_ws, route_workspace_bytes(cfg, qtype, pool[dec.kernel_index],
                                                            dec.split_k, dec.raster, n, t, k, true));
        }
        if (!needs_logits) { return fused_ws; }
    } else {
        lin_ws = sm12x_linear_workspace_bytes(cfg, qtype, layout, n, k, policy,
                                               min_tokens, max_tokens, has_bias, false);
    }
    const std::size_t logits = common::align_up<256>(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(max_tokens) * 2ULL);
    std::size_t topk_ws = 0;
    if ((spec.kind == CandidateKind::TopK || spec.kind == CandidateKind::Top1) && n > 4096) {
        const std::size_t chunks = static_cast<std::size_t>((n + 2047) / 2048);
        const std::size_t eff_k  = (spec.kind == CandidateKind::Top1) ? 1ULL : static_cast<std::size_t>(spec.k);
        topk_ws = common::align_up<256>(chunks * eff_k *
                                        static_cast<std::size_t>(max_tokens) * sizeof(std::int64_t));
    }
    return std::max(fused_ws, logits + std::max(lin_ws, topk_ws));
}

std::vector<common::tuning::PoolDescriptorInfo>
sm12x_dump_linear_pool_descriptors(const TargetLinearConfig& cfg) {
    struct Entry {
        const char* label;
        QType qtype;
        std::span<const sm12x::KernelDescriptor> pool;
    };
    const Entry entries[] = {
        {"BF16", QType::BF16, cfg.bf16_pool},
        {"FP8", QType::FP8_E4M3FN_ROW_BF16, cfg.fp8_row_pool},
        {"NVFP4", QType::NVFP4, cfg.nvfp4_pool},
        {"MXFP8", QType::MXFP8, cfg.mxfp8_pool},
        {"FP8_BLOCK_FP32", QType::FP8_E4M3FN_BLOCK128X128_FP32, cfg.fp8_block_pool},
        {"Q8", QType::Q8_G32_FP16, cfg.q8_pool},
        {"Q4", QType::Q4_G64_FP16, cfg.q4_pool},
        {"Q5", QType::Q5_G64_FP16, cfg.q5_pool},
        {"Q6", QType::Q6_G64_FP16, cfg.q6_pool},
    };
    std::vector<common::tuning::PoolDescriptorInfo> out;
    for (const auto& e : entries) {
        for (const auto& d : e.pool) {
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
            // Probe SwiGLU & SwiGLU-packet eligibility on a standard aligned geometry (10240x4096)
            info.supports_swiglu =
                swiglu_kernel_supports_fused(e.qtype, d, 10240, 4096, SwiGluPacketKind::None);
            info.supports_swiglu_pkt =
                swiglu_kernel_supports_fused(e.qtype, d, 10240, 4096, SwiGluPacketKind::Nvfp4RowMajor) ||
                swiglu_kernel_supports_fused(e.qtype, d, 10240, 4096, SwiGluPacketKind::Nvfp4Tiled128) ||
                swiglu_kernel_supports_fused(e.qtype, d, 10240, 4096, SwiGluPacketKind::Nvfp4Tiled256) ||
                swiglu_kernel_supports_fused(e.qtype, d, 10240, 4096, SwiGluPacketKind::Mxfp8);
            out.push_back(std::move(info));
        }
    }
    return out;
}

std::vector<common::tuning::PoolCandidateInfo>
sm12x_inspect_linear_pool(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout,
                          std::int32_t n, std::int32_t k, std::int32_t tokens,
                          ActivationPolicy policy, bool, bool, bool prequantized,
                          common::ProjectionKind kind) {
    const auto pool = pool_for_qtype(cfg, qtype, layout);
    sm12x::ProblemDesc prob{
        .qtype         = qtype,
        .m             = n,
        .n             = tokens,
        .k             = k,
        .policy        = policy,
        .prequantized  = prequantized,
        .has_workspace = true,
        .allow_split_k = kind != common::ProjectionKind::SwiGlu || swiglu_qtype_allows_generic_split_k(qtype),
        .kind          = kind,
        .out_bytes_per_elem = kind == common::ProjectionKind::SwiGlu
                                  ? swiglu_out_bytes_per_elem(SwiGluPacketKind::None)
                                  : 2.0,
    };
    const auto eligible = [&](const KernelDescriptor& d) {
        return kind != common::ProjectionKind::SwiGlu ||
               swiglu_kernel_supports_fused(qtype, d, n, k, SwiGluPacketKind::None);
    };
    const auto heur = select_best_generic_kernel(cfg.hw, pool, prob, eligible);

    std::vector<common::tuning::PoolCandidateInfo> out;
    out.reserve(pool.size());
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const auto& d = pool[i];
        if (!eligible(d)) { continue; }
        const auto ev = heur.found && heur.kernel_id == d.id
                            ? CostEvalResult{true, heur.est_us, heur.split_k, heur.raster}
                            : sm12x::evaluate_kernel_cost(cfg.hw, d, prob);
        if (!ev.eligible) { continue; }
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
        info.est_us                = ev.est_us;
        info.split_k_cap           = prob.allow_split_k ? d.split_k_cap : common::SplitKCapability::None;
        info.split_k               = ev.split_k;
        info.raster                = projection_raster(cfg, d, prob, ev.raster);
        info.workspace_bytes       = route_workspace_bytes(cfg, qtype, d, ev.split_k, ev.raster, n, tokens, k, false);
        info.selected_by_heuristic = (heur.found && heur.kernel_id == d.id);
        out.push_back(std::move(info));
    }
    return out;
}

} // namespace ninfer::ops::sm12x
