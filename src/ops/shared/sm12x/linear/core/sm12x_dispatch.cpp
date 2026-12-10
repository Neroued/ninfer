#include "shared/sm12x/linear/core/sm12x_dispatch.h"

#include "common/activation_packet_encoding.h"
#include "common/linear/cost_model.h"
#include "common/linear/operands.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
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
#include <bit>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x {
namespace {

using common::encode_packet_tag;
using common::kPktTagBf16Alias;
using common::kPktTagBf16Copy;
using common::kPktTagFp8BlockA8;
using common::kPktTagFp8RowA8;
using common::kPktTagMxfp8A8;
using common::kPktTagNvfp4RowMajor;
using common::kPktTagNvfp4Tiled128;
using common::kPktTagNvfp4Auto;
using common::kPktTagNvfp4Tiled256;
using common::packet_tag_kind;
using common::packet_tag_scale;

const common::KernelDescriptor* find_descriptor(std::span<const common::KernelDescriptor> pool,
                                                std::uint32_t id) noexcept {
    for (const auto& d : pool) {
        if (d.id == id) { return &d; }
    }
    return nullptr;
}

std::span<const common::KernelDescriptor> pool_for_qtype(const TargetLinearConfig& cfg,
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
                                  const common::KernelDescriptor& desc,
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
        const int parts     = nvfp4::nvfp4_tma_split_partitions(desc.id);
        std::size_t total   = 0;
        if (!prequantized) {
            total += common::align_up<256>(nvfp4::nvfp4_a4_code_bytes(n, k));
            total += common::align_up<256>(nvfp4::nvfp4_a4_scale_bytes(n, k, layout));
        }
        if (parts > 1) {
            total += common::align_up<256>(nvfp4::nvfp4_a4_split_k_partial_bytes(m, n, parts));
        }
        return total;
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        if (desc.act_path != common::ActivationPath::A8) { return 0; }
        std::size_t total = prequantized ? 0ULL : fp8_row::fp8_a8_packet_bytes(n, k);
        const std::size_t pb = fp8_row::fp8_row_tma_split_partial_bytes(desc.id, cfg.hw.sm_count);
        if (pb > 0) { total += common::align_up<256>(pb); }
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
    if (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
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

common::RouteDecision resolve_route(const TargetLinearConfig& cfg, LinearOpKind op, QType qtype,
                                    QuantLayout layout, std::int32_t m, std::int32_t n,
                                    std::int32_t k, ActivationPolicy policy, bool prequantized,
                                    bool has_workspace) {
    const auto pool = pool_for_qtype(cfg, qtype, layout);

    common::ProblemDesc prob{
        .qtype         = qtype,
        .m             = m,
        .n             = n,
        .k             = k,
        .policy        = policy,
        .prequantized  = prequantized,
        .has_workspace = has_workspace,
        .allow_split_k = has_workspace,
    };

    if (!common::tuning::is_tier3_only()) {
        if (const auto* t2 = lookup_tier2_route(cfg.tier2_routes, op, qtype, policy, m, k, n)) {
            if (const auto* desc = find_descriptor(pool, t2->kernel_id);
                desc && common::evaluate_kernel_cost(cfg.hw, *desc, prob).eligible) {
                common::RouteDecision dec{};
                dec.found        = true;
                dec.kernel_index = static_cast<std::size_t>(desc - pool.data());
                dec.kernel_id    = desc->id;
                dec.raster       = {t2->rast, t2->rast_group};
                if (t2->sk == common::SplitKMode::Uniform && has_workspace) {
                    dec.split_k.mode   = common::SplitKMode::Uniform;
                    dec.split_k.splits = t2->sk_splits;
                } else if (t2->sk == common::SplitKMode::TailWave && has_workspace) {
                    const int tm    = common::div_up(m, desc->bm);
                    const int tn    = common::div_up(n, desc->bn);
                    const int kt    = std::max(1, common::div_up(k, desc->bk));
                    const int slots = std::max(1, cfg.hw.sm_count * desc->min_blocks_per_sm);
                    dec.split_k     = common::compute_tail_wave_plan(tm * tn, slots, kt, 8);
                }
                return dec;
            }
        }
    }
    const auto dec = common::select_best_generic_kernel(cfg.hw, pool, prob);
    if (!dec.found) {
        throw std::invalid_argument("linear: no eligible kernel in pool for requested geometry");
    }
    return dec;
}

void launch_bf16_kernel_by_id(const TargetLinearConfig& cfg, const common::KernelDescriptor& desc,
                              const common::SplitKPlan& sk, const common::RasterPlan& rast,
                              const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                              bool is_split, const common::LinearSplitPlan& split_plan,
                              const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                              std::int32_t residual_ld, std::int32_t m, std::int32_t n,
                              std::int32_t k, WorkspaceArena& workspace,
                              const ExecutionView& exec) {
    auto ws_scope = workspace.scope();
    const auto sched = make_runtime_schedule(m, n, k, desc.bm, desc.bn, desc.bk, rast, sk);
    float* partials  = nullptr;
    if (sched.split_k_mode != common::SplitKMode::None) {
        const std::size_t pbytes = split_k_partial_bytes(sched, m, n, desc.bm, desc.bn);
        if (pbytes > 0) {
            partials = reinterpret_cast<float*>(workspace.alloc_bytes(pbytes, 256).data);
        }
    }

    bf16::Bf16LaunchArgs args{
        .x              = x,
        .w              = w,
        .out            = out,
        .split          = split_plan,
        .is_split       = is_split,
        .bias           = bias,
        .residual       = residual,
        .residual_ld    = residual_ld,
        .split_partials = partials,
        .m              = m,
        .n              = n,
        .k              = k,
        .sched          = sched,
        .sm_count       = cfg.hw.sm_count,
        .stream         = cuda_stream_of(exec),
    };

    const bool ok = bf16::dispatch_bf16_gemv(desc.id, args) ||
                    bf16::dispatch_bf16_simt(desc.id, args) ||
                    bf16::dispatch_bf16_sliced_k(desc.id, args) ||
                    bf16::dispatch_bf16_cpasync(desc.id, args) ||
                    bf16::dispatch_bf16_tma_warpspec(desc.id, args) ||
                    bf16::dispatch_bf16_tma_regb_persist(desc.id, args);
    if (!ok) {
        throw std::logic_error("BF16 dispatch: unknown kernel id " + std::to_string(desc.id));
    }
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

void launch_nvfp4_kernel_by_id(const common::KernelDescriptor& desc, const common::RasterPlan& rast,
                               const __nv_bfloat16* x_bf16,
                               const ActivationPacket* pkt, const Weight& w, __nv_bfloat16* out,
                               bool is_split, const common::LinearSplitPlan& split_plan,
                               const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                               std::int32_t residual_ld, std::int32_t n, WorkspaceArena& workspace,
                               const ExecutionView& exec) {
    auto ws_scope          = workspace.scope();
    const bool is_a4       = (desc.act_path == common::ActivationPath::A4);
    const auto a4_layout   = nvfp4::nvfp4_required_scale_layout(desc.id);
    const int split_parts  = nvfp4::nvfp4_tma_split_partitions(desc.id);
    const std::size_t p_sz = nvfp4::nvfp4_a4_split_k_partial_bytes(w.n, n, split_parts);

    nvfp4::Nvfp4A4Workspace a4_ws{};
    bool prequantized = false;
    if (is_a4) {
        if (packet_matches_nvfp4_a4(pkt, w, a4_layout)) {
            a4_ws        = nvfp4::bind_nvfp4_a4_packet_storage(pkt->opaque_storage, n, w.k, a4_layout);
            prequantized = true;
            if (p_sz > 0) {
                a4_ws.partials      = reinterpret_cast<float*>(workspace.alloc_bytes(p_sz, 256).data);
                a4_ws.partial_bytes = p_sz;
            }
        } else {
            a4_ws = nvfp4::allocate_nvfp4_a4_workspace(workspace, n, w.k, a4_layout, p_sz);
        }
    }

    float alpha = 1.0F;
    if (w.qtype == QType::NVFP4) {
        alpha = is_a4 ? (1.0F / (w.input_scale * w.weight_scale)) : (1.0F / w.weight_scale);
    } else { // NVFP4_MUL
        alpha = is_a4 ? (w.weight_scale / w.input_scale) : w.weight_scale;
    }

    nvfp4::Nvfp4LaunchArgs args{
        .x               = x_bf16,
        .codes           = static_cast<const std::uint8_t*>(w.qdata),
        .scales          = static_cast<const std::uint8_t*>(w.scales),
        .out             = out,
        .split           = split_plan,
        .is_split        = is_split,
        .bias            = bias,
        .residual        = residual,
        .residual_ld     = residual_ld,
        .a4_ws           = a4_ws,
        .a4_layout       = a4_layout,
        .a4_prequantized = prequantized,
        .alpha           = alpha,
        .input_scale     = w.input_scale,
        .m               = w.n,
        .n               = n,
        .k               = w.k,
        .stream          = cuda_stream_of(exec),
        .raster          = rast,
    };

    const bool ok = nvfp4::dispatch_nvfp4_a16_small(desc.id, args) ||
                    nvfp4::dispatch_nvfp4_a16_mma(desc.id, args) ||
                    nvfp4::dispatch_nvfp4_a4_mma(desc.id, args) ||
                    nvfp4::dispatch_nvfp4_a4_tma(desc.id, args);
    if (!ok) {
        throw std::logic_error("NVFP4 dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_q8_kernel_by_id(const common::KernelDescriptor& desc, const common::SplitKPlan& sk,
                            const common::RasterPlan& rast, const __nv_bfloat16* x_bf16,
                            const Weight& w, __nv_bfloat16* out, bool is_split,
                            const common::LinearSplitPlan& split_plan, const __nv_bfloat16* bias,
                            const __nv_bfloat16* residual, std::int32_t residual_ld,
                            std::int32_t n, WorkspaceArena& workspace, const ExecutionView& exec) {
    auto ws_scope         = workspace.scope();
    const auto sched      = make_runtime_schedule(w.n, n, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
    const std::size_t psz = split_k_partial_bytes(sched, w.n, n, desc.bm, desc.bn);
    float* partials =
        (psz > 0 && workspace.remaining_bytes() >= common::align_up<256>(psz))
            ? reinterpret_cast<float*>(workspace.alloc_bytes(psz, 256).data)
            : nullptr;
    const q8::Q8LaunchArgs args{
        .x              = x_bf16,
        .codes          = static_cast<const std::uint8_t*>(w.qdata),
        .scales         = static_cast<const std::uint8_t*>(w.scales),
        .out            = out,
        .split          = split_plan,
        .is_split       = is_split,
        .bias           = bias,
        .residual       = residual,
        .residual_ld    = residual_ld,
        .rows           = w.n,
        .k              = w.k,
        .padded_k       = w.padded_shape[1],
        .tokens         = n,
        .stream         = cuda_stream_of(exec),
        .raster         = rast,
        .split_partials = partials,
        .sched          = sched,
    };
    const bool ok = q8::dispatch_q8_small(desc.id, args) ||
                    q8::dispatch_q8_sliced(desc.id, args) ||
                    q8::dispatch_q8_mma(desc.id, args) ||
                    q8::dispatch_q8_tma(desc.id, args) ||
                    q8::dispatch_q8_tma_k32_pref(desc.id, args);
    if (!ok) {
        throw std::logic_error("Q8 dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_fp8_row_kernel_by_id(const TargetLinearConfig& cfg,
                                 const common::KernelDescriptor& desc, const common::RasterPlan& rast,
                                 const __nv_bfloat16* x_bf16,
                                 const ActivationPacket* pkt, const Weight& w, __nv_bfloat16* out,
                                 bool is_split, const common::LinearSplitPlan& split_plan,
                                 const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                                 std::int32_t residual_ld, std::int32_t n, WorkspaceArena& workspace,
                                 const ExecutionView& exec) {
    auto ws_scope    = workspace.scope();
    const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
    const std::size_t partial_bytes =
        is_a8 ? fp8_row::fp8_row_tma_split_partial_bytes(desc.id, cfg.hw.sm_count) : 0ULL;
    fp8_row::Fp8A8Workspace a8_ws{};
    bool prequant = false;
    if (is_a8) {
        if (pkt && pkt->opaque_storage.data &&
            packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagFp8RowA8) {
            a8_ws    = fp8_row::bind_fp8_a8_packet_storage(pkt->opaque_storage, n, w.k);
            prequant = true;
            if (partial_bytes > 0) {
                a8_ws.partials =
                    reinterpret_cast<float*>(workspace.alloc_bytes(partial_bytes, 256).data);
            }
        } else {
            a8_ws = fp8_row::allocate_fp8_a8_workspace(workspace, n, w.k, partial_bytes);
        }
    }
    const fp8_row::Fp8RowLaunchArgs args{
        .x               = x_bf16,
        .codes           = static_cast<const std::uint8_t*>(w.qdata),
        .scales          = static_cast<const __nv_bfloat16*>(w.scales),
        .out             = out,
        .split           = split_plan,
        .is_split        = is_split,
        .bias            = bias,
        .residual        = residual,
        .residual_ld     = residual_ld,
        .a8_ws           = a8_ws,
        .a8_prequantized = prequant,
        .m               = w.n,
        .n               = n,
        .k               = w.k,
        .sm_count        = cfg.hw.sm_count,
        .stream          = cuda_stream_of(exec),
        .raster          = rast,
    };
    const bool ok = fp8_row::dispatch_fp8_row_a16_small(desc.id, args) ||
                    fp8_row::dispatch_fp8_row_a16_mma(desc.id, args) ||
                    fp8_row::dispatch_fp8_row_a8_mma(desc.id, args) ||
                    fp8_row::dispatch_fp8_row_a8_tma(desc.id, args);
    if (!ok) {
        throw std::logic_error("FP8_ROW dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_mxfp8_kernel_by_id(const common::KernelDescriptor& desc, const common::SplitKPlan& sk,
                               const common::RasterPlan& rast, const __nv_bfloat16* x_bf16,
                               const ActivationPacket* pkt, const Weight& w, __nv_bfloat16* out,
                               bool is_split, const common::LinearSplitPlan& split_plan,
                               const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                               std::int32_t residual_ld, std::int32_t n, WorkspaceArena& workspace,
                               const ExecutionView& exec) {
    auto ws_scope    = workspace.scope();
    const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
    mxfp8::Mxfp8A8Workspace a8_ws{};
    bool prequant = false;
    if (is_a8) {
        if (pkt && pkt->opaque_storage.data &&
            packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagMxfp8A8) {
            a8_ws    = mxfp8::bind_mxfp8_a8_packet_storage(pkt->opaque_storage, n, w.k);
            prequant = true;
        } else {
            a8_ws = mxfp8::allocate_mxfp8_a8_workspace(workspace, n, w.k);
        }
    }
    const auto sched = make_runtime_schedule(w.n, n, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
    float* partials  = nullptr;
    if (sched.split_k_mode != common::SplitKMode::None) {
        const std::size_t pbytes = split_k_partial_bytes(sched, w.n, n, desc.bm, desc.bn);
        if (pbytes > 0) {
            partials = reinterpret_cast<float*>(workspace.alloc_bytes(pbytes, 256).data);
        }
    }
    const mxfp8::Mxfp8LaunchArgs args{
        .x               = x_bf16,
        .codes           = static_cast<const std::uint8_t*>(w.qdata),
        .scales          = static_cast<const std::uint8_t*>(w.scales),
        .out             = out,
        .split           = split_plan,
        .is_split        = is_split,
        .bias            = bias,
        .residual        = residual,
        .residual_ld     = residual_ld,
        .a8_ws           = a8_ws,
        .a8_prequantized = prequant,
        .m               = w.n,
        .n               = n,
        .k               = w.k,
        .stream          = cuda_stream_of(exec),
        .split_partials  = partials,
        .sched           = sched,
    };
    const bool ok = mxfp8::dispatch_mxfp8_a16(desc.id, args) ||
                    mxfp8::dispatch_mxfp8_a8_mma(desc.id, args) ||
                    mxfp8::dispatch_mxfp8_a8_tma(desc.id, args);
    if (!ok) {
        throw std::logic_error("MXFP8 dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_fp8_block_kernel_by_id(const common::KernelDescriptor& desc,
                                   const common::SplitKPlan& sk, const common::RasterPlan& rast,
                                   const __nv_bfloat16* x_bf16, const ActivationPacket* pkt,
                                   const Weight& w, __nv_bfloat16* out, bool is_split,
                                   const common::LinearSplitPlan& split_plan,
                                   const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                                   std::int32_t residual_ld, std::int32_t n,
                                   WorkspaceArena& workspace, const ExecutionView& exec) {
    auto ws_scope    = workspace.scope();
    const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
    fp8_block::Fp8BlockA8Workspace a8_ws{};
    bool prequant = false;
    if (is_a8) {
        if (pkt && pkt->opaque_storage.data &&
            packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagFp8BlockA8) {
            a8_ws    = fp8_block::bind_fp8_block_a8_packet_storage(pkt->opaque_storage, n, w.k);
            prequant = true;
        } else {
            a8_ws = fp8_block::allocate_fp8_block_a8_workspace(workspace, n, w.k);
        }
    }
    const auto sched = make_runtime_schedule(w.n, n, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
    float* partials  = nullptr;
    if (sched.split_k_mode != common::SplitKMode::None) {
        const std::size_t pbytes = split_k_partial_bytes(sched, w.n, n, desc.bm, desc.bn);
        if (pbytes > 0) {
            partials = reinterpret_cast<float*>(workspace.alloc_bytes(pbytes, 256).data);
        }
    }
    const fp8_block::Fp8BlockLaunchArgs args{
        .x               = x_bf16,
        .codes           = static_cast<const std::uint8_t*>(w.qdata),
        .scales          = static_cast<const float*>(w.scales),
        .out             = out,
        .split           = split_plan,
        .is_split        = is_split,
        .bias            = bias,
        .residual        = residual,
        .residual_ld     = residual_ld,
        .m               = w.n,
        .n               = n,
        .k               = w.k,
        .stream          = cuda_stream_of(exec),
        .a8_ws           = a8_ws,
        .a8_prequantized = prequant,
        .split_partials  = partials,
        .sched           = sched,
    };
    const bool ok = fp8_block::dispatch_fp8_block_a16(desc.id, args) ||
                    fp8_block::dispatch_fp8_block_tma(desc.id, args) ||
                    fp8_block::dispatch_fp8_block_a8_tma(desc.id, args);
    if (!ok) {
        throw std::logic_error("FP8_BLOCK dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_q4_kernel_by_id(const common::KernelDescriptor& desc, const common::SplitKPlan& sk,
                            const common::RasterPlan& rast, const __nv_bfloat16* x_bf16,
                            const Weight& w, __nv_bfloat16* out, bool is_split,
                            const common::LinearSplitPlan& split_plan, const __nv_bfloat16* bias,
                            const __nv_bfloat16* residual, std::int32_t residual_ld,
                            std::int32_t n, WorkspaceArena& workspace, const ExecutionView& exec) {
    auto ws_scope    = workspace.scope();
    const auto sched = make_runtime_schedule(w.n, n, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
    float* partials  = nullptr;
    if (sched.split_k_mode != common::SplitKMode::None) {
        const std::size_t pbytes = split_k_partial_bytes(sched, w.n, n, desc.bm, desc.bn);
        if (pbytes > 0) {
            partials = reinterpret_cast<float*>(workspace.alloc_bytes(pbytes, 256).data);
        }
    }
    const q4::Q4LaunchArgs args{
        .x              = x_bf16,
        .codes          = static_cast<const std::uint8_t*>(w.qdata),
        .scales         = static_cast<const std::uint8_t*>(w.scales),
        .out            = out,
        .split          = split_plan,
        .is_split       = is_split,
        .bias           = bias,
        .residual       = residual,
        .residual_ld    = residual_ld,
        .rows           = w.n,
        .k              = w.k,
        .padded_k       = w.padded_shape[1],
        .tokens         = n,
        .stream         = cuda_stream_of(exec),
        .raster         = rast,
        .split_partials = partials,
        .sched          = sched,
    };
    const bool ok = q4::dispatch_q4_small(desc.id, args) ||
                    q4::dispatch_q4_sliced(desc.id, args) ||
                    q4::dispatch_q4_mma(desc.id, args) ||
                    q4::dispatch_q4_tma(desc.id, args);
    if (!ok) { throw std::logic_error("Q4 dispatch: unknown kernel id " + std::to_string(desc.id)); }
}

void launch_q5_kernel_by_id(const common::KernelDescriptor& desc, const common::SplitKPlan& sk,
                            const common::RasterPlan& rast, const __nv_bfloat16* x_bf16,
                            const Weight& w, __nv_bfloat16* out, bool is_split,
                            const common::LinearSplitPlan& split_plan, const __nv_bfloat16* bias,
                            const __nv_bfloat16* residual, std::int32_t residual_ld,
                            std::int32_t n, WorkspaceArena& workspace, const ExecutionView& exec) {
    auto ws_scope    = workspace.scope();
    const auto sched = make_runtime_schedule(w.n, n, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
    float* partials  = nullptr;
    if (sched.split_k_mode != common::SplitKMode::None) {
        const std::size_t pbytes = split_k_partial_bytes(sched, w.n, n, desc.bm, desc.bn);
        if (pbytes > 0) {
            partials = reinterpret_cast<float*>(workspace.alloc_bytes(pbytes, 256).data);
        }
    }
    const q5::Q5LaunchArgs args{
        .x              = x_bf16,
        .codes          = static_cast<const std::uint8_t*>(w.qdata),
        .high           = static_cast<const std::uint8_t*>(w.qhigh),
        .scales         = static_cast<const std::uint8_t*>(w.scales),
        .out            = out,
        .split          = split_plan,
        .is_split       = is_split,
        .bias           = bias,
        .residual       = residual,
        .residual_ld    = residual_ld,
        .rows           = w.n,
        .k              = w.k,
        .padded_k       = w.padded_shape[1],
        .tokens         = n,
        .stream         = cuda_stream_of(exec),
        .raster         = rast,
        .split_partials = partials,
        .sched          = sched,
    };
    const bool ok = q5::dispatch_q5_small(desc.id, args) ||
                    q5::dispatch_q5_sliced(desc.id, args) ||
                    q5::dispatch_q5_mma(desc.id, args) ||
                    q5::dispatch_q5_tma(desc.id, args);
    if (!ok) { throw std::logic_error("Q5 dispatch: unknown kernel id " + std::to_string(desc.id)); }
}

void launch_q6_kernel_by_id(const common::KernelDescriptor& desc, const common::SplitKPlan& sk,
                            const common::RasterPlan& rast, const __nv_bfloat16* x_bf16,
                            const Weight& w, __nv_bfloat16* out, bool is_split,
                            const common::LinearSplitPlan& split_plan, const __nv_bfloat16* bias,
                            const __nv_bfloat16* residual, std::int32_t residual_ld,
                            std::int32_t n, WorkspaceArena& workspace, const ExecutionView& exec) {
    auto ws_scope    = workspace.scope();
    const auto sched = make_runtime_schedule(w.n, n, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
    float* partials  = nullptr;
    if (sched.split_k_mode != common::SplitKMode::None) {
        const std::size_t pbytes = split_k_partial_bytes(sched, w.n, n, desc.bm, desc.bn);
        if (pbytes > 0) {
            partials = reinterpret_cast<float*>(workspace.alloc_bytes(pbytes, 256).data);
        }
    }
    const q6::Q6LaunchArgs args{
        .x              = x_bf16,
        .codes          = static_cast<const std::uint8_t*>(w.qdata),
        .high           = static_cast<const std::uint8_t*>(w.qhigh),
        .scales         = static_cast<const std::uint8_t*>(w.scales),
        .out            = out,
        .split          = split_plan,
        .is_split       = is_split,
        .bias           = bias,
        .residual       = residual,
        .residual_ld    = residual_ld,
        .rows           = w.n,
        .k              = w.k,
        .padded_k       = w.padded_shape[1],
        .tokens         = n,
        .stream         = cuda_stream_of(exec),
        .raster         = rast,
        .split_partials = partials,
        .sched          = sched,
    };
    const bool ok = q6::dispatch_q6_small(desc.id, args) ||
                    q6::dispatch_q6_sliced(desc.id, args) ||
                    q6::dispatch_q6_mma(desc.id, args) ||
                    q6::dispatch_q6_tma(desc.id, args);
    if (!ok) { throw std::logic_error("Q6 dispatch: unknown kernel id " + std::to_string(desc.id)); }
}

void launch_engine_kernel(const TargetLinearConfig& cfg, const common::KernelDescriptor& desc,
                          const common::SplitKPlan& sk, const common::RasterPlan& rast,
                          const __nv_bfloat16* x_bf16, const ActivationPacket* pkt, const Weight& w,
                          __nv_bfloat16* out, bool is_split,
                          const common::LinearSplitPlan& split_plan, const __nv_bfloat16* bias,
                          const __nv_bfloat16* residual, std::int32_t residual_ld, std::int32_t n,
                          WorkspaceArena& workspace, const ExecutionView& exec) {
    if (w.qtype == QType::BF16) {
        launch_bf16_kernel_by_id(cfg, desc, sk, rast, x_bf16,
                                 static_cast<const __nv_bfloat16*>(w.qdata), out, is_split,
                                 split_plan, bias, residual, residual_ld, w.n, n, w.k, workspace,
                                 exec);
        return;
    }
    if (w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL) {
        launch_nvfp4_kernel_by_id(desc, rast, x_bf16, pkt, w, out, is_split, split_plan, bias, residual,
                                  residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::Q8_G32_FP16) {
        launch_q8_kernel_by_id(desc, sk, rast, x_bf16, w, out, is_split, split_plan, bias,
                               residual, residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        launch_fp8_row_kernel_by_id(cfg, desc, rast, x_bf16, pkt, w, out, is_split, split_plan, bias,
                                    residual, residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::MXFP8) {
        launch_mxfp8_kernel_by_id(desc, sk, rast, x_bf16, pkt, w, out, is_split, split_plan, bias,
                                  residual, residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
        launch_fp8_block_kernel_by_id(desc, sk, rast, x_bf16, pkt, w, out, is_split, split_plan,
                                      bias, residual, residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::Q4_G64_FP16) {
        launch_q4_kernel_by_id(desc, sk, rast, x_bf16, w, out, is_split, split_plan, bias, residual,
                               residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::Q5_G64_FP16) {
        launch_q5_kernel_by_id(desc, sk, rast, x_bf16, w, out, is_split, split_plan, bias, residual,
                               residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::Q6_G64_FP16) {
        launch_q6_kernel_by_id(desc, sk, rast, x_bf16, w, out, is_split, split_plan, bias, residual,
                               residual_ld, n, workspace, exec);
        return;
    }
    throw std::invalid_argument("linear: unsupported QType");
}

void execute_linear_common(const TargetLinearConfig& cfg, LinearOpKind op,
                           const __nv_bfloat16* x_bf16, const ActivationPacket* pkt,
                           const Weight& w, __nv_bfloat16* out, bool is_split,
                           const common::LinearSplitPlan& split_plan, const __nv_bfloat16* bias,
                           const __nv_bfloat16* residual, std::int32_t residual_ld, std::int32_t t,
                           ActivationPolicy policy, WorkspaceArena& workspace,
                           const ExecutionView& exec) {
    const auto eff_pol = effective_policy_for_weight(w.qtype, policy, w.input_scale);
    const auto pool    = pool_for_qtype(cfg, w.qtype, w.layout);
    const bool has_ws  = workspace.remaining_bytes() > 0;

    // Detect if ActivationPacket holds a ready prequantized A4 payload matching this weight
    bool pkt_has_a4 = false;
    if (pkt && pkt->opaque_storage.data && pkt->opaque_storage.bytes > 0) {
        const auto kind = packet_tag_kind(pkt->opaque_encoding_tag);
        if ((w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL) &&
            eff_pol == ActivationPolicy::AllowA4 &&
            (kind == kPktTagNvfp4RowMajor || kind == kPktTagNvfp4Tiled128 ||
             kind == kPktTagNvfp4Tiled256)) {
            const float pkt_scale = packet_tag_scale(pkt->opaque_encoding_tag);
            pkt_has_a4 = pkt_scale == w.input_scale;
        } else if (w.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                   (eff_pol == ActivationPolicy::AllowA8 || eff_pol == ActivationPolicy::AllowA4) &&
                   kind == kPktTagFp8RowA8) {
            pkt_has_a4 = true;
        } else if (w.qtype == QType::MXFP8 &&
                   (eff_pol == ActivationPolicy::AllowA8 || eff_pol == ActivationPolicy::AllowA4) &&
                   kind == kPktTagMxfp8A8) {
            pkt_has_a4 = true;
        } else if (w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 &&
                   (eff_pol == ActivationPolicy::AllowA8 || eff_pol == ActivationPolicy::AllowA4) &&
                   kind == kPktTagFp8BlockA8) {
            pkt_has_a4 = true;
        }
    }

    auto desc_uses_packet = [&](const common::KernelDescriptor& d) noexcept {
        return ((w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL) &&
                d.act_path == common::ActivationPath::A4 &&
                packet_matches_nvfp4_a4(pkt, w, nvfp4::nvfp4_required_scale_layout(d.id))) ||
               (w.qtype == QType::FP8_E4M3FN_ROW_BF16 && d.act_path == common::ActivationPath::A8 &&
                pkt && pkt->opaque_storage.data &&
                packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagFp8RowA8) ||
               (w.qtype == QType::MXFP8 && d.act_path == common::ActivationPath::A8 &&
                pkt && pkt->opaque_storage.data &&
                packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagMxfp8A8) ||
               (w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 &&
                d.act_path == common::ActivationPath::A8 && pkt && pkt->opaque_storage.data &&
                packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagFp8BlockA8);
    };

    auto dec = resolve_route(cfg, op, w.qtype, w.layout, w.n, t, w.k, eff_pol, pkt_has_a4, has_ws);
    if (route_workspace_bytes(cfg, w.qtype, pool[dec.kernel_index], dec.split_k, dec.raster, w.n, t,
                              w.k, desc_uses_packet(pool[dec.kernel_index])) >
        workspace.remaining_bytes()) {
        dec = resolve_route(cfg, op, w.qtype, w.layout, w.n, t, w.k, eff_pol, pkt_has_a4, false);
    }

    if (x_bf16 == nullptr && !desc_uses_packet(pool[dec.kernel_index])) {
        // Zero-BF16-roundtrip packet path: select the best eligible kernel that consumes the packet directly.
        const common::ProblemDesc prob{
            .qtype         = w.qtype,
            .m             = w.n,
            .n             = t,
            .k             = w.k,
            .policy        = eff_pol,
            .prequantized  = true,
            .has_workspace = has_ws,
            .allow_split_k = has_ws,
        };
        common::RouteDecision best{};
        best.est_us = 1e30;
        for (std::size_t idx = 0; idx < pool.size(); ++idx) {
            const auto& cand = pool[idx];
            if (!desc_uses_packet(cand)) { continue; }
            const auto ev = common::evaluate_kernel_cost(cfg.hw, cand, prob);
            if (!ev.eligible) { continue; }
            auto sk = ev.split_k;
            if (route_workspace_bytes(cfg, w.qtype, cand, sk, ev.raster, w.n, t, w.k, true) >
                workspace.remaining_bytes()) {
                sk = {};
                if (route_workspace_bytes(cfg, w.qtype, cand, sk, ev.raster, w.n, t, w.k, true) >
                    workspace.remaining_bytes()) {
                    continue;
                }
            }
            if (ev.est_us < best.est_us) {
                best.found        = true;
                best.kernel_index = idx;
                best.kernel_id    = cand.id;
                best.est_us       = ev.est_us;
                best.split_k      = sk;
                best.raster       = ev.raster;
            }
        }
        if (!best.found) {
            throw std::invalid_argument(
                "linear: ActivationPacket lacks bf16_view required by selected weight/geometry");
        }
        dec = best;
    }

    const auto& final_desc = pool[dec.kernel_index];
    launch_engine_kernel(cfg, final_desc, dec.split_k, dec.raster, x_bf16, pkt, w, out, is_split,
                         split_plan, bias, residual, residual_ld, t, workspace, exec);
}

} // namespace

ActivationPacketPlan sm12x_plan_activation_packet(const TargetLinearConfig& cfg,
                                                  std::span<const ActivationConsumerDesc> consumers,
                                                  std::int32_t min_tokens, std::int32_t max_tokens,
                                                  ActivationPacketPlanOptions opts) {
    common::validate_token_range(min_tokens, max_tokens, "plan_activation_packet");
    if (consumers.empty()) {
        throw std::invalid_argument("plan_activation_packet: consumers must not be empty");
    }
    const std::int32_t k = consumers[0].k;
    if (k <= 0) { throw std::invalid_argument("plan_activation_packet: consumer K must be > 0"); }

    enum class QuantKind : std::uint8_t { None, Nvfp4A4, Fp8RowA8, Mxfp8A8, Fp8BlockA8 };
    bool wants_nvfp4_a4     = false;
    bool wants_fp8_row_a8   = false;
    bool wants_mxfp8_a8     = false;
    bool wants_fp8_block_a8 = false;
    float nvfp4_act_scale   = 1.0F;
    bool all_same_quant     = true;
    QuantKind first_quant   = QuantKind::None;
    bool first_quant_set    = false;

    for (const auto& c : consumers) {
        if (c.k != k) {
            throw std::invalid_argument("plan_activation_packet: all consumers must share K");
        }
        if (c.n < 0) {
            throw std::invalid_argument("plan_activation_packet: consumer N must be >= 0");
        }
        (void)pool_for_qtype(cfg, c.weight_qtype, c.weight_layout);
        QuantKind qk = QuantKind::None;
        if ((c.weight_qtype == QType::NVFP4 || c.weight_qtype == QType::NVFP4_MUL) &&
            c.policy == ActivationPolicy::AllowA4 && (k % 64) == 0 && c.activation_scale > 0.0F) {
            wants_nvfp4_a4 = true;
            if (!first_quant_set) {
                nvfp4_act_scale = c.activation_scale;
            } else if (nvfp4_act_scale != c.activation_scale) {
                all_same_quant = false;
            }
            qk = QuantKind::Nvfp4A4;
        } else if (c.weight_qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 32) == 0) {
            wants_fp8_row_a8 = true;
            qk               = QuantKind::Fp8RowA8;
        } else if (c.weight_qtype == QType::MXFP8 &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 32) == 0) {
            wants_mxfp8_a8 = true;
            qk             = QuantKind::Mxfp8A8;
        } else if (c.weight_qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 128) == 0) {
            wants_fp8_block_a8 = true;
            qk                 = QuantKind::Fp8BlockA8;
        }
        if (!first_quant_set) {
            first_quant     = qk;
            first_quant_set = true;
        } else if (qk != first_quant) {
            all_same_quant = false;
        }
    }

    std::uint32_t chosen_nvfp4_tag = kPktTagNvfp4Auto;
    auto can_omit_bf16 = [&](QuantKind qk) -> bool {
        if (opts.require_bf16 || !all_same_quant || qk == QuantKind::None) { return false; }
        const std::int32_t fast_probes[] = {
            min_tokens, max_tokens, 1,   2,   4,   8,    9,    16,   17,   32,   33,
            64,         65,         96,  97,  128, 129,  192,  193,  256,  257,  384,
            385,        512,        513, 768, 769, 1024, 1025, 1536, 1537, 2048, 2049,
            4096};
        bool nvfp4_layout_set = false;
        nvfp4::Nvfp4ScaleLayout uniform_nvfp4_layout = nvfp4::Nvfp4ScaleLayout::RowMajor;
        for (const auto& c : consumers) {
            if (c.n <= 0) { return false; } // Unknown N cannot guarantee align_m or A4/A8 selection
            const auto pool = pool_for_qtype(cfg, c.weight_qtype, c.weight_layout);
            const auto eff_pol =
                effective_policy_for_weight(c.weight_qtype, c.policy, c.activation_scale);
            auto check_t = [&](std::int32_t t) -> bool {
                const auto dec = resolve_route(cfg, LinearOpKind::Linear, c.weight_qtype,
                                               c.weight_layout, c.n, t, k, eff_pol, true, true);
                const auto& d  = pool[dec.kernel_index];
                if (qk == QuantKind::Nvfp4A4) {
                    if (d.act_path != common::ActivationPath::A4) { return false; }
                    const auto req_layout = nvfp4::nvfp4_required_scale_layout(d.id);
                    if (!nvfp4_layout_set) {
                        uniform_nvfp4_layout = req_layout;
                        nvfp4_layout_set     = true;
                    } else if (req_layout != uniform_nvfp4_layout) {
                        return false;
                    }
                    return true;
                }
                return d.act_path == common::ActivationPath::A8;
            };
            for (const std::int32_t t : fast_probes) {
                if (t < min_tokens || t > max_tokens) { continue; }
                if (!check_t(t)) { return false; }
            }
            if (max_tokens - min_tokens <= 4096) {
                for (std::int32_t t = min_tokens + 1; t < max_tokens; ++t) {
                    if (!check_t(t)) { return false; }
                }
            } else {
                const std::int32_t head_end   = min_tokens + 512;
                const std::int32_t tail_begin = max_tokens - 512;
                for (std::int32_t t = min_tokens + 1; t <= head_end; ++t) {
                    if (!check_t(t)) { return false; }
                }
                for (std::int32_t t = head_end + 16; t < tail_begin; t += 16) {
                    if (!check_t(t)) { return false; }
                }
                for (std::int32_t t = tail_begin; t < max_tokens; ++t) {
                    if (!check_t(t)) { return false; }
                }
            }
        }
        if (qk == QuantKind::Nvfp4A4 && nvfp4_layout_set) {
            chosen_nvfp4_tag = (uniform_nvfp4_layout == nvfp4::Nvfp4ScaleLayout::Tiled256)
                                   ? kPktTagNvfp4Tiled256
                                   : (uniform_nvfp4_layout == nvfp4::Nvfp4ScaleLayout::Tiled128
                                          ? kPktTagNvfp4Tiled128
                                          : kPktTagNvfp4RowMajor);
        }
        return true;
    };

    ActivationPacketPlan plan{};
    plan.aliases_bf16 = opts.allow_alias_bf16;
    const std::size_t raw_bf16_bytes =
        opts.allow_alias_bf16
            ? 0ULL
            : common::align_up<256>(static_cast<std::size_t>(k) *
                                    static_cast<std::size_t>(max_tokens) * 2ULL);

    if (wants_nvfp4_a4) {
        plan.requires_bf16 = !can_omit_bf16(QuantKind::Nvfp4A4);
        const auto worst_layout =
            chosen_nvfp4_tag == kPktTagNvfp4RowMajor
                ? nvfp4::Nvfp4ScaleLayout::RowMajor
                : (chosen_nvfp4_tag == kPktTagNvfp4Tiled128
                       ? nvfp4::Nvfp4ScaleLayout::Tiled128
                       : ((k % 256 == 0) ? nvfp4::Nvfp4ScaleLayout::Tiled256
                                         : nvfp4::Nvfp4ScaleLayout::RowMajor));
        const std::size_t a4_bytes = nvfp4::nvfp4_a4_packet_bytes(max_tokens, k, worst_layout);
        plan.packet_bytes          = a4_bytes + (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag   = encode_packet_tag(chosen_nvfp4_tag, nvfp4_act_scale);
        return plan;
    }
    if (wants_fp8_row_a8) {
        plan.requires_bf16       = !can_omit_bf16(QuantKind::Fp8RowA8);
        plan.packet_bytes        = fp8_row::fp8_a8_packet_bytes(max_tokens, k) +
                                   (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagFp8RowA8);
        return plan;
    }
    if (wants_mxfp8_a8) {
        plan.requires_bf16       = !can_omit_bf16(QuantKind::Mxfp8A8);
        plan.packet_bytes        = mxfp8::mxfp8_a8_packet_bytes(max_tokens, k) +
                                   (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagMxfp8A8);
        return plan;
    }
    if (wants_fp8_block_a8) {
        plan.requires_bf16       = !can_omit_bf16(QuantKind::Fp8BlockA8);
        plan.packet_bytes        = fp8_block::fp8_block_a8_packet_bytes(max_tokens, k) +
                                   (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagFp8BlockA8);
        return plan;
    }

    plan.requires_bf16       = true;
    plan.packet_bytes        = raw_bf16_bytes;
    plan.opaque_encoding_tag = encode_packet_tag(opts.allow_alias_bf16 ? kPktTagBf16Alias : kPktTagBf16Copy);
    return plan;
}

void sm12x_prepare_activation_packet(const TargetLinearConfig&, const Tensor& x,
                                     const ActivationPacketPlan& plan, ActivationPacket& out,
                                     WorkspaceArena&, const ExecutionView& exec) {
    common::validate_bf16_matrix_2d(x, "x", "prepare_activation_packet");
    if (!exec.valid() || !is_device_memory(x.memory_kind) || x.device_id != exec.device_id()) {
        throw std::invalid_argument("prepare_activation_packet: invalid device or stream");
    }
    const std::int32_t k      = x.ne[0];
    const std::int32_t tokens = x.ne[1];
    out.k                     = k;
    out.tokens                = tokens;
    out.opaque_encoding_tag   = plan.opaque_encoding_tag;

    const auto kind = packet_tag_kind(plan.opaque_encoding_tag);
    if (common::is_nvfp4_packet_kind(kind)) {
        const std::uint32_t actual_kind =
            common::resolve_runtime_nvfp4_packet_kind(kind, tokens, k);
        const nvfp4::Nvfp4ScaleLayout layout =
            actual_kind == kPktTagNvfp4Tiled256
                ? nvfp4::Nvfp4ScaleLayout::Tiled256
                : (actual_kind == kPktTagNvfp4Tiled128 ? nvfp4::Nvfp4ScaleLayout::Tiled128
                                                       : nvfp4::Nvfp4ScaleLayout::RowMajor);
        const float scale          = packet_tag_scale(plan.opaque_encoding_tag);
        const std::size_t a4_bytes = nvfp4::nvfp4_a4_packet_bytes(tokens, k, layout);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a4_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient NVFP4 opaque_storage");
        }
        const auto a4_ws = nvfp4::bind_nvfp4_a4_packet_storage(out.opaque_storage, tokens, k, layout);
        nvfp4::launch_nvfp4_a4_quantize(static_cast<const __nv_bfloat16*>(x.data), tokens, k, scale,
                                        a4_ws, layout, cuda_stream_of(exec), false);
        out.opaque_encoding_tag = encode_packet_tag(actual_kind, scale);
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a4_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }
    if (kind == kPktTagFp8RowA8) {
        const std::size_t a8_bytes   = fp8_row::fp8_a8_packet_bytes(tokens, k);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a8_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient FP8_ROW opaque_storage");
        }
        const auto a8_ws = fp8_row::bind_fp8_a8_packet_storage(out.opaque_storage, tokens, k);
        fp8_row::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(x.data), tokens, k, a8_ws,
                                        cuda_stream_of(exec));
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a8_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }
    if (kind == kPktTagMxfp8A8) {
        const std::size_t a8_bytes   = mxfp8::mxfp8_a8_packet_bytes(tokens, k);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a8_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient MXFP8 opaque_storage");
        }
        const auto a8_ws = mxfp8::bind_mxfp8_a8_packet_storage(out.opaque_storage, tokens, k);
        mxfp8::launch_mxfp8_a8_quantize_bf16(static_cast<const __nv_bfloat16*>(x.data), k, tokens,
                                             a8_ws, cuda_stream_of(exec));
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a8_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }
    if (kind == kPktTagFp8BlockA8) {
        const std::size_t a8_bytes   = fp8_block::fp8_block_a8_packet_bytes(tokens, k);
        const std::size_t bf16_bytes =
            (plan.aliases_bf16 || !plan.requires_bf16) ? 0ULL : static_cast<std::size_t>(k) * tokens * 2ULL;
        if (!out.opaque_storage.data || out.opaque_storage.bytes < a8_bytes + bf16_bytes) {
            throw std::invalid_argument("prepare_activation_packet: insufficient FP8_BLOCK opaque_storage");
        }
        const auto a8_ws = fp8_block::bind_fp8_block_a8_packet_storage(out.opaque_storage, tokens, k);
        fp8_block::launch_fp8_block_a8_quantize(static_cast<const __nv_bfloat16*>(x.data), tokens, k,
                                                a8_ws, cuda_stream_of(exec));
        if (!plan.requires_bf16) {
            out.bf16_view = plan.aliases_bf16 ? x : Tensor{};
        } else if (plan.aliases_bf16) {
            out.bf16_view = x;
        } else {
            auto bf16_span = out.opaque_storage.subspan(a8_bytes, bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_span.data, x.data, bf16_bytes, cudaMemcpyDeviceToDevice,
                                       cuda_stream_of(exec)));
            out.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
        }
        return;
    }

    if (plan.aliases_bf16) {
        out.bf16_view = x;
        return;
    }
    const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens) * 2ULL;
    if (!out.opaque_storage.data || out.opaque_storage.bytes < bytes) {
        throw std::invalid_argument("prepare_activation_packet: insufficient opaque_storage");
    }
    CUDA_CHECK(cudaMemcpyAsync(out.opaque_storage.data, x.data, bytes, cudaMemcpyDeviceToDevice,
                               cuda_stream_of(exec)));
    out.bf16_view = Tensor(out.opaque_storage.subspan(0, bytes), DType::BF16, {k, tokens});
}

std::size_t sm12x_linear_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                         QuantLayout layout, std::int32_t n, std::int32_t k,
                                         ActivationPolicy policy, std::int32_t min_tokens,
                                         std::int32_t max_tokens, bool, bool) {
    common::validate_token_range(min_tokens, max_tokens, "linear_workspace_capacity_bytes");
    if (n <= 0 || k <= 0) {
        throw std::invalid_argument("linear_workspace_capacity_bytes: n and k must be > 0");
    }
    const auto pool = pool_for_qtype(cfg, qtype, layout);

    std::size_t peak = 0;
    const bool a4 = (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) &&
                    policy == ActivationPolicy::AllowA4;
    const bool a8 = (qtype == QType::FP8_E4M3FN_ROW_BF16 ||
                     qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::MXFP8) &&
                    common::policy_allows_path(policy, common::ActivationPath::A8);
    auto consider = [&](std::int64_t t) {
        if (t < min_tokens || t > max_tokens) { return; }
        auto consider_route = [&](bool prequantized) {
            const auto dec = resolve_route(cfg, LinearOpKind::Linear, qtype, layout, n,
                                           static_cast<std::int32_t>(t), k, policy, prequantized, true);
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

    if (max_tokens - min_tokens <= 1024) {
        scan(min_tokens, max_tokens);
        return peak;
    }

    scan(min_tokens, static_cast<std::int64_t>(min_tokens) + 512);
    scan(max_tokens - 512, max_tokens);
    std::vector<std::int32_t> split_tile_widths;
    for (const auto& d : pool) {
        if (d.split_k_cap != common::SplitKCapability::None || d.fixed_split_k > 1 ||
            d.internal_tail_split_k) {
            split_tile_widths.push_back(d.bn);
        }
    }
    std::sort(split_tile_widths.begin(), split_tile_widths.end());
    const auto last = std::unique(split_tile_widths.begin(), split_tile_widths.end());
    for (auto it = split_tile_widths.begin(); it != last; ++it) {
        const std::int64_t bn = *it;
        for (auto boundary = ((min_tokens - 1) / bn + 1) * bn;
             boundary <= static_cast<std::int64_t>(max_tokens) + 1; boundary += bn) {
            scan(boundary - 1, boundary + 1);
        }
    }

    // Packet sizes and fixed-partition workspace are monotonic in the token count.
    // Generic uniform Split-K fits below one wave, and tail-wave uses at most one
    // wave of tile-sized partials. Bound both independently of the selected routes.
    for (const auto& d : pool) {
        const auto first_t = std::max(min_tokens, d.min_tokens);
        const auto last_t = std::min(max_tokens, d.max_tokens);
        if (first_t > last_t || n % d.align_m != 0 || k % d.align_k != 0 || k > d.max_k ||
            !common::policy_allows_path(policy, d.act_path)) {
            continue;
        }
        const auto packet_and_fixed = route_workspace_bytes(cfg, qtype, d, {}, {}, n, max_tokens,
                                                            k, false);
        const auto kt = common::div_up(k, d.bk);
        const auto tm = common::div_up(n, d.bm);
        const auto wave_slots = common::kernel_wave_slots(cfg.hw, d);
        std::size_t partials = 0;
        if (d.split_k_cap == common::SplitKCapability::Uniform ||
            d.split_k_cap == common::SplitKCapability::Both) {
            const auto uniform_last_t =
                std::min<std::int64_t>(last_t, static_cast<std::int64_t>((wave_slots - 1) / tm) * d.bn);
            if (uniform_last_t >= first_t) {
                for (const auto splits : common::kUniformSplitKParts) {
                    if (kt >= 2 * splits) {
                        partials = static_cast<std::size_t>(splits) * n * uniform_last_t * sizeof(float);
                    }
                }
            }
        }
        if ((d.split_k_cap == common::SplitKCapability::TailWave ||
             d.split_k_cap == common::SplitKCapability::Both) &&
            kt >= 2 && static_cast<std::int64_t>(tm) * common::div_up(last_t, d.bn) > wave_slots) {
            partials = std::max(partials, static_cast<std::size_t>(wave_slots) * d.bm * d.bn *
                                              sizeof(float));
        }
        peak = std::max(peak, packet_and_fixed + common::align_up<256>(partials));
    }
    return peak;
}

void sm12x_linear(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w, Tensor& out,
                  ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                  LinearEpilogue epilogue) {
    if (!exec.valid()) { throw std::invalid_argument("linear: invalid ExecutionView"); }
    common::validate_linear_operands(x, w, out, epilogue, exec.device_id());
    execute_linear_common(
        cfg, LinearOpKind::Linear, static_cast<const __nv_bfloat16*>(x.data), nullptr, w,
        static_cast<__nv_bfloat16*>(out.data), false, {},
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr,
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr,
        epilogue.residual ? epilogue.residual->ne[0] : 0, x.ne[1], policy, workspace, exec);
}

void sm12x_linear_packet(const TargetLinearConfig& cfg, const ActivationPacket& x, const Weight& w,
                         Tensor& out, ActivationPolicy policy, WorkspaceArena& workspace,
                         const ExecutionView& exec, LinearEpilogue epilogue) {
    if (!exec.valid()) { throw std::invalid_argument("linear: invalid ExecutionView"); }
    common::validate_linear_packet_operands(x, w, out, epilogue, exec.device_id());
    execute_linear_common(
        cfg, LinearOpKind::Linear,
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr, &x, w,
        static_cast<__nv_bfloat16*>(out.data), false, {},
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr,
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr,
        epilogue.residual ? epilogue.residual->ne[0] : 0, x.tokens, policy, workspace, exec);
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
                                        max_tokens, has_bias, false);
}

void sm12x_linear_split(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w,
                        std::span<const SplitOutputSlice> outputs, ActivationPolicy policy,
                        WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_split: invalid ExecutionView"); }
    const auto split_plan =
        common::validate_linear_split_operands(x, w, outputs, bias, exec.device_id());
    execute_linear_common(
        cfg, LinearOpKind::Split, static_cast<const __nv_bfloat16*>(x.data), nullptr, w, nullptr,
        true, split_plan, bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, nullptr,
        0, x.ne[1], policy, workspace, exec);
}

void sm12x_linear_split_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                               const Weight& w, std::span<const SplitOutputSlice> outputs,
                               ActivationPolicy policy, WorkspaceArena& workspace,
                               const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_split: invalid ExecutionView"); }
    const auto split_plan =
        common::validate_linear_split_packet_operands(x, w, outputs, bias, exec.device_id());
    execute_linear_common(
        cfg, LinearOpKind::Split,
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr, &x, w,
        nullptr, true, split_plan, bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr,
        nullptr, 0, x.tokens, policy, workspace, exec);
}

namespace {

SwiGluPacketKind packet_kind_from_runtime_tag(std::uint32_t rt_kind) noexcept {
    if (rt_kind == kPktTagNvfp4RowMajor) return SwiGluPacketKind::Nvfp4RowMajor;
    if (rt_kind == kPktTagNvfp4Tiled128) return SwiGluPacketKind::Nvfp4Tiled128;
    if (rt_kind == kPktTagNvfp4Tiled256) return SwiGluPacketKind::Nvfp4Tiled256;
    if (rt_kind == kPktTagMxfp8A8) return SwiGluPacketKind::Mxfp8;
    return SwiGluPacketKind::None;
}

double swiglu_out_bytes_per_elem(SwiGluPacketKind pkind) noexcept {
    switch (pkind) {
    case SwiGluPacketKind::Nvfp4RowMajor:
    case SwiGluPacketKind::Nvfp4Tiled128:
    case SwiGluPacketKind::Nvfp4Tiled256: return 0.5 + 1.0 / 16.0;
    case SwiGluPacketKind::Mxfp8: return 1.0 + 1.0 / 32.0;
    default: return 2.0;
    }
}

bool swiglu_qtype_allows_generic_split_k(QType qtype) noexcept {
    // NVFP4 A4 TMA Split-K and FP8_ROW A8 TMA TailWave Split-K are encoded directly as
    // fixed_split_k / internal_tail_split_k descriptors; BF16 supports fused Uniform & TailWave Split-K.
    return qtype == QType::BF16;
}

bool swiglu_kernel_supports_fused(QType qtype, const common::KernelDescriptor& d,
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
        if (d.archetype == common::KernelArchetype::CpAsyncMma) {
            if ((gate_up_rows % d.bm) != 0) { return false; }
            if (want_pkt == SwiGluPacketKind::None) { return true; }
            return want_pkt == SwiGluPacketKind::Nvfp4RowMajor && ((d.bm / 2) % 16) == 0;
        }
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.archetype == common::KernelArchetype::SlicedKMma) {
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
    if (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id == fp8_block::kFp8BlockA8Tma_192x96_K128_S2 ||
            d.id == fp8_block::kFp8BlockA8Tma_192x128_K128_S2) {
            return (gate_up_rows % d.bm) == 0 && (half_n % 32) == 0;
        }
        if (d.archetype == common::KernelArchetype::TmaMma) {
            return (gate_up_rows % d.bm) == 0 && (gate_up_rows % 128) == 0 &&
                   (half_n % (d.bm / 2)) == 0;
        }
        return (gate_up_rows % d.bm) == 0;
    }
    if (qtype == QType::Q8_G32_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id == q8::kQ8Grouped_T16_KW2 || d.id == q8::kQ8Grouped_T32_KW2) { return false; }
        if (d.archetype == common::KernelArchetype::TmaMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        if (d.archetype == common::KernelArchetype::CpAsyncMma &&
            d.id != q8::kQ8Mma_Fallback_Pred) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::Q4_G64_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id == q4::kQ4Gemv_R1_W8) { return false; }
        if (d.archetype == common::KernelArchetype::TmaMma ||
            d.archetype == common::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::Q5_G64_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.id >= q5::kQ5Direct_R1_T1_W4 && d.id <= q5::kQ5Direct_R1_T4_W2) { return false; }
        if (d.archetype == common::KernelArchetype::TmaMma ||
            d.archetype == common::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::Q6_G64_FP16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.archetype == common::KernelArchetype::TmaMma ||
            d.archetype == common::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    if (qtype == QType::BF16) {
        if (want_pkt != SwiGluPacketKind::None) { return false; }
        if (d.archetype == common::KernelArchetype::TmaMma ||
            d.archetype == common::KernelArchetype::PersistentTmaMma ||
            d.archetype == common::KernelArchetype::CpAsyncMma) {
            return (gate_up_rows % d.bm) == 0;
        }
        return true;
    }
    return false;
}

std::size_t swiglu_route_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                         const common::KernelDescriptor& desc,
                                         const common::SplitKPlan& sk,
                                         const common::RasterPlan& rast,
                                         std::int32_t gate_up_rows, std::int32_t tokens,
                                         std::int32_t k, bool prequantized) {
    const common::SplitKPlan eff_sk =
        swiglu_qtype_allows_generic_split_k(qtype) ? sk : common::SplitKPlan{};
    return route_workspace_bytes(cfg, qtype, desc, eff_sk, rast, gate_up_rows, tokens, k,
                                 prequantized);
}

template <class Pred>
common::RouteDecision resolve_swiglu_route_pred(const TargetLinearConfig& cfg, QType qtype,
                                                QuantLayout layout, std::int32_t gate_up_rows,
                                                std::int32_t tokens, std::int32_t k,
                                                ActivationPolicy policy, bool prequantized,
                                                bool has_workspace, SwiGluPacketKind want_pkt,
                                                Pred&& extra_pred) {
    const auto pool = pool_for_qtype(cfg, qtype, layout);
    common::ProblemDesc prob{
        .qtype              = qtype,
        .m                  = gate_up_rows,
        .n                  = tokens,
        .k                  = k,
        .policy             = policy,
        .prequantized       = prequantized,
        .has_workspace      = has_workspace,
        .allow_split_k      = has_workspace && swiglu_qtype_allows_generic_split_k(qtype),
        .is_swiglu          = true,
        .out_bytes_per_elem = swiglu_out_bytes_per_elem(want_pkt),
    };

    if (!common::tuning::is_tier3_only() && want_pkt == SwiGluPacketKind::None) {
        const auto* t2 = lookup_tier2_route(cfg.tier2_routes, LinearOpKind::SwiGLU, qtype, policy,
                                            gate_up_rows, k, tokens);
        if (!t2) {
            t2 = lookup_tier2_route(cfg.tier2_routes, LinearOpKind::Linear, qtype, policy,
                                    gate_up_rows, k, tokens);
        }
        if (t2) {
            if (const auto* desc = find_descriptor(pool, t2->kernel_id);
                desc && swiglu_kernel_supports_fused(qtype, *desc, gate_up_rows, k, want_pkt) &&
                extra_pred(*desc) && common::evaluate_kernel_cost(cfg.hw, *desc, prob).eligible) {
                common::RouteDecision dec{};
                dec.found        = true;
                dec.kernel_index = static_cast<std::size_t>(desc - pool.data());
                dec.kernel_id    = desc->id;
                dec.raster       = common::RasterPlan{t2->rast, t2->rast_group};
                return dec;
            }
        }
    }

    common::RouteDecision best{};
    best.est_us = 1e30;
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const auto& d = pool[i];
        if (!swiglu_kernel_supports_fused(qtype, d, gate_up_rows, k, want_pkt)) { continue; }
        if (!extra_pred(d)) { continue; }
        const auto ev = common::evaluate_kernel_cost(cfg.hw, d, prob);
        if (!ev.eligible) { continue; }
        if (ev.est_us < best.est_us) {
            best.found        = true;
            best.kernel_index = i;
            best.kernel_id    = d.id;
            best.est_us       = ev.est_us;
            best.split_k      = swiglu_qtype_allows_generic_split_k(qtype) ? ev.split_k
                                                                            : common::SplitKPlan{};
            best.raster       = ev.raster;
        }
    }
    return best;
}

bool launch_fused_swiglu_kernel(const TargetLinearConfig& cfg, const common::KernelDescriptor& desc,
                                const common::SplitKPlan& sk, const common::RasterPlan& rast,
                                const __nv_bfloat16* x_bf16, const ActivationPacket* in_pkt,
                                const Weight& w, __nv_bfloat16* out_bf16, const __nv_bfloat16* bias,
                                float clamp_limit, const SwiGluPacketDesc* out_pkt, std::int32_t t,
                                WorkspaceArena& workspace, const ExecutionView& exec) {
    auto ws_scope = workspace.scope();
    if (w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL) {
        const bool is_a4      = (desc.act_path == common::ActivationPath::A4);
        const auto a4_layout  = nvfp4::nvfp4_required_scale_layout(desc.id);
        const int split_parts = nvfp4::nvfp4_tma_split_partitions(desc.id);
        const std::size_t psz = nvfp4::nvfp4_a4_split_k_partial_bytes(w.n, t, split_parts);
        nvfp4::Nvfp4A4Workspace a4_ws{};
        bool prequant = false;
        if (is_a4) {
            if (packet_matches_nvfp4_a4(in_pkt, w, a4_layout)) {
                a4_ws    = nvfp4::bind_nvfp4_a4_packet_storage(in_pkt->opaque_storage, t, w.k,
                                                               a4_layout);
                prequant = true;
                if (psz > 0) {
                    a4_ws.partials      = reinterpret_cast<float*>(workspace.alloc_bytes(psz, 256).data);
                    a4_ws.partial_bytes = psz;
                }
            } else {
                a4_ws = nvfp4::allocate_nvfp4_a4_workspace(workspace, t, w.k, a4_layout, psz);
            }
        }
        float alpha = 1.0F;
        if (w.qtype == QType::NVFP4) {
            alpha = is_a4 ? (1.0F / (w.input_scale * w.weight_scale)) : (1.0F / w.weight_scale);
        } else {
            alpha = is_a4 ? (w.weight_scale / w.input_scale) : w.weight_scale;
        }
        nvfp4::Nvfp4LaunchArgs args{
            .x               = x_bf16,
            .codes           = static_cast<const std::uint8_t*>(w.qdata),
            .scales          = static_cast<const std::uint8_t*>(w.scales),
            .out             = out_bf16,
            .bias            = bias,
            .a4_ws           = a4_ws,
            .a4_layout       = a4_layout,
            .a4_prequantized = prequant,
            .alpha           = alpha,
            .input_scale     = w.input_scale,
            .m               = w.n,
            .n               = t,
            .k               = w.k,
            .stream          = cuda_stream_of(exec),
            .raster          = rast,
        };
        return nvfp4::dispatch_nvfp4_swiglu(desc.id, args, clamp_limit, out_pkt);
    }
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
        const std::size_t psz =
            is_a8 ? fp8_row::fp8_row_tma_split_partial_bytes(desc.id, cfg.hw.sm_count) : 0ULL;
        fp8_row::Fp8A8Workspace a8_ws{};
        bool prequant = false;
        if (is_a8) {
            if (in_pkt && in_pkt->opaque_storage.data &&
                packet_tag_kind(in_pkt->opaque_encoding_tag) == kPktTagFp8RowA8) {
                a8_ws    = fp8_row::bind_fp8_a8_packet_storage(in_pkt->opaque_storage, t, w.k);
                prequant = true;
                if (psz > 0) {
                    a8_ws.partials =
                        reinterpret_cast<float*>(workspace.alloc_bytes(psz, 256).data);
                }
            } else {
                a8_ws = fp8_row::allocate_fp8_a8_workspace(workspace, t, w.k, psz);
            }
        }
        fp8_row::Fp8RowLaunchArgs args{
            .x               = x_bf16,
            .codes           = static_cast<const std::uint8_t*>(w.qdata),
            .scales          = static_cast<const __nv_bfloat16*>(w.scales),
            .out             = out_bf16,
            .bias            = bias,
            .a8_ws           = a8_ws,
            .a8_prequantized = prequant,
            .m               = w.n,
            .n               = t,
            .k               = w.k,
            .sm_count        = cfg.hw.sm_count,
            .stream          = cuda_stream_of(exec),
            .raster          = rast,
        };
        return fp8_row::dispatch_fp8_row_swiglu(desc.id, args, clamp_limit, out_pkt);
    }
    if (w.qtype == QType::MXFP8) {
        const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
        mxfp8::Mxfp8A8Workspace a8_ws{};
        bool prequant = false;
        if (is_a8) {
            if (in_pkt && in_pkt->opaque_storage.data &&
                packet_tag_kind(in_pkt->opaque_encoding_tag) == kPktTagMxfp8A8) {
                a8_ws    = mxfp8::bind_mxfp8_a8_packet_storage(in_pkt->opaque_storage, t, w.k);
                prequant = true;
            } else {
                a8_ws = mxfp8::allocate_mxfp8_a8_workspace(workspace, t, w.k);
            }
        }
        const auto sched = make_runtime_schedule(w.n, t, w.k, desc.bm, desc.bn, desc.bk, rast, {});
        mxfp8::Mxfp8LaunchArgs args{
            .x               = x_bf16,
            .codes           = static_cast<const std::uint8_t*>(w.qdata),
            .scales          = static_cast<const std::uint8_t*>(w.scales),
            .out             = out_bf16,
            .bias            = bias,
            .a8_ws           = a8_ws,
            .a8_prequantized = prequant,
            .m               = w.n,
            .n               = t,
            .k               = w.k,
            .stream          = cuda_stream_of(exec),
            .split_partials  = nullptr,
            .sched           = sched,
        };
        return mxfp8::dispatch_mxfp8_swiglu(desc.id, args, clamp_limit, out_pkt);
    }
    if (w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
        const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
        fp8_block::Fp8BlockA8Workspace a8_ws{};
        bool prequant = false;
        if (is_a8) {
            if (in_pkt && in_pkt->opaque_storage.data &&
                packet_tag_kind(in_pkt->opaque_encoding_tag) == kPktTagFp8BlockA8) {
                a8_ws    = fp8_block::bind_fp8_block_a8_packet_storage(in_pkt->opaque_storage, t, w.k);
                prequant = true;
            } else {
                a8_ws = fp8_block::allocate_fp8_block_a8_workspace(workspace, t, w.k);
            }
        }
        const auto sched = make_runtime_schedule(w.n, t, w.k, desc.bm, desc.bn, desc.bk, rast, {});
        fp8_block::Fp8BlockLaunchArgs args{
            .x               = x_bf16,
            .codes           = static_cast<const std::uint8_t*>(w.qdata),
            .scales          = static_cast<const float*>(w.scales),
            .out             = out_bf16,
            .bias            = bias,
            .m               = w.n,
            .n               = t,
            .k               = w.k,
            .stream          = cuda_stream_of(exec),
            .a8_ws           = a8_ws,
            .a8_prequantized = prequant,
            .split_partials  = nullptr,
            .sched           = sched,
        };
        return fp8_block::dispatch_fp8_block_swiglu(desc.id, args, clamp_limit, out_pkt);
    }
    if (w.qtype == QType::Q8_G32_FP16) {
        const auto sched = make_runtime_schedule(w.n, t, w.k, desc.bm, desc.bn, desc.bk, rast, {});
        q8::Q8LaunchArgs args{
            .x              = x_bf16,
            .codes          = static_cast<const std::uint8_t*>(w.qdata),
            .scales         = static_cast<const std::uint8_t*>(w.scales),
            .out            = out_bf16,
            .bias           = bias,
            .rows           = w.n,
            .k              = w.k,
            .padded_k       = w.padded_shape[1],
            .tokens         = t,
            .stream         = cuda_stream_of(exec),
            .raster         = rast,
            .split_partials = nullptr,
            .sched          = sched,
        };
        return q8::dispatch_q8_swiglu(desc.id, args, clamp_limit, out_pkt);
    }
    if (w.qtype == QType::Q4_G64_FP16) {
        const auto sched =
            make_runtime_schedule(w.n, t, w.k, desc.bm, desc.bn, desc.bk, rast, common::SplitKPlan{});
        const q4::Q4LaunchArgs args{
            .x              = x_bf16,
            .codes          = static_cast<const std::uint8_t*>(w.qdata),
            .scales         = static_cast<const std::uint8_t*>(w.scales),
            .out            = out_bf16,
            .bias           = bias,
            .rows           = w.n,
            .k              = w.k,
            .padded_k       = w.padded_shape[1],
            .tokens         = t,
            .stream         = cuda_stream_of(exec),
            .raster         = rast,
            .split_partials = nullptr,
            .sched          = sched,
        };
        return q4::dispatch_q4_swiglu(desc.id, args, clamp_limit);
    }
    if (w.qtype == QType::Q5_G64_FP16) {
        const auto sched =
            make_runtime_schedule(w.n, t, w.k, desc.bm, desc.bn, desc.bk, rast, common::SplitKPlan{});
        const q5::Q5LaunchArgs args{
            .x              = x_bf16,
            .codes          = static_cast<const std::uint8_t*>(w.qdata),
            .high           = static_cast<const std::uint8_t*>(w.qhigh),
            .scales         = static_cast<const std::uint8_t*>(w.scales),
            .out            = out_bf16,
            .bias           = bias,
            .rows           = w.n,
            .k              = w.k,
            .padded_k       = w.padded_shape[1],
            .tokens         = t,
            .stream         = cuda_stream_of(exec),
            .raster         = rast,
            .split_partials = nullptr,
            .sched          = sched,
        };
        return q5::dispatch_q5_swiglu(desc.id, args, clamp_limit);
    }
    if (w.qtype == QType::Q6_G64_FP16) {
        const auto sched =
            make_runtime_schedule(w.n, t, w.k, desc.bm, desc.bn, desc.bk, rast, common::SplitKPlan{});
        const q6::Q6LaunchArgs args{
            .x              = x_bf16,
            .codes          = static_cast<const std::uint8_t*>(w.qdata),
            .high           = static_cast<const std::uint8_t*>(w.qhigh),
            .scales         = static_cast<const std::uint8_t*>(w.scales),
            .out            = out_bf16,
            .bias           = bias,
            .rows           = w.n,
            .k              = w.k,
            .padded_k       = w.padded_shape[1],
            .tokens         = t,
            .stream         = cuda_stream_of(exec),
            .raster         = rast,
            .split_partials = nullptr,
            .sched          = sched,
        };
        return q6::dispatch_q6_swiglu(desc.id, args, clamp_limit);
    }
    if (w.qtype == QType::BF16) {
        const auto sched =
            make_runtime_schedule(w.n, t, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
        float* partials = nullptr;
        if (sched.split_k_mode != common::SplitKMode::None) {
            const std::size_t pbytes = split_k_partial_bytes(sched, w.n, t, desc.bm, desc.bn);
            if (pbytes > 0) {
                partials = reinterpret_cast<float*>(workspace.alloc_bytes(pbytes, 256).data);
            }
        }
        const bf16::Bf16LaunchArgs args{
            .x              = x_bf16,
            .w              = static_cast<const __nv_bfloat16*>(w.qdata),
            .out            = out_bf16,
            .bias           = bias,
            .split_partials = partials,
            .m              = w.n,
            .n              = t,
            .k              = w.k,
            .sched          = sched,
            .sm_count       = cfg.hw.sm_count,
            .stream         = cuda_stream_of(exec),
        };
        return bf16::dispatch_bf16_swiglu_small(desc.id, args, clamp_limit) ||
               bf16::dispatch_bf16_swiglu_tma_a(desc.id, args, clamp_limit) ||
               bf16::dispatch_bf16_swiglu_tma_b(desc.id, args, clamp_limit);
    }
    (void)sk;
    return false;
}

bool try_execute_fused_swiglu(const TargetLinearConfig& cfg, const __nv_bfloat16* x_bf16,
                              const ActivationPacket* in_pkt, const Weight& gate_up_w,
                              __nv_bfloat16* out_bf16, const SwiGluPacketDesc* out_pkt,
                              std::int32_t t, ActivationPolicy policy, WorkspaceArena& workspace,
                              const ExecutionView& exec, const Tensor* bias, float clamp_limit) {
    const auto eff_pol = effective_policy_for_weight(gate_up_w.qtype, policy, gate_up_w.input_scale);
    const auto pool    = pool_for_qtype(cfg, gate_up_w.qtype, gate_up_w.layout);
    const bool has_ws  = workspace.remaining_bytes() > 0;
    const SwiGluPacketKind want_pkt = out_pkt ? out_pkt->kind : SwiGluPacketKind::None;

    bool pkt_has_quant = false;
    if (in_pkt && in_pkt->opaque_storage.data && in_pkt->opaque_storage.bytes > 0) {
        const auto kind = packet_tag_kind(in_pkt->opaque_encoding_tag);
        if ((gate_up_w.qtype == QType::NVFP4 || gate_up_w.qtype == QType::NVFP4_MUL) &&
            eff_pol == ActivationPolicy::AllowA4 && common::is_nvfp4_packet_kind(kind)) {
            pkt_has_quant = (packet_tag_scale(in_pkt->opaque_encoding_tag) == gate_up_w.input_scale);
        } else if (gate_up_w.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                   common::policy_allows_path(eff_pol, common::ActivationPath::A8) &&
                   kind == kPktTagFp8RowA8) {
            pkt_has_quant = true;
        } else if (gate_up_w.qtype == QType::MXFP8 &&
                   common::policy_allows_path(eff_pol, common::ActivationPath::A8) &&
                   kind == kPktTagMxfp8A8) {
            pkt_has_quant = true;
        } else if (gate_up_w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 &&
                   common::policy_allows_path(eff_pol, common::ActivationPath::A8) &&
                   kind == kPktTagFp8BlockA8) {
            pkt_has_quant = true;
        }
    }

    auto desc_uses_in_packet = [&](const common::KernelDescriptor& d) noexcept {
        return ((gate_up_w.qtype == QType::NVFP4 || gate_up_w.qtype == QType::NVFP4_MUL) &&
                d.act_path == common::ActivationPath::A4 &&
                packet_matches_nvfp4_a4(in_pkt, gate_up_w,
                                        nvfp4::nvfp4_required_scale_layout(d.id))) ||
               (gate_up_w.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                d.act_path == common::ActivationPath::A8 && in_pkt &&
                in_pkt->opaque_storage.data &&
                packet_tag_kind(in_pkt->opaque_encoding_tag) == kPktTagFp8RowA8) ||
               (gate_up_w.qtype == QType::MXFP8 && d.act_path == common::ActivationPath::A8 &&
                in_pkt && in_pkt->opaque_storage.data &&
                packet_tag_kind(in_pkt->opaque_encoding_tag) == kPktTagMxfp8A8) ||
               (gate_up_w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 &&
                d.act_path == common::ActivationPath::A8 && in_pkt &&
                in_pkt->opaque_storage.data &&
                packet_tag_kind(in_pkt->opaque_encoding_tag) == kPktTagFp8BlockA8);
    };

    auto pred = [&](const common::KernelDescriptor& d) noexcept {
        if (x_bf16 == nullptr && !desc_uses_in_packet(d)) { return false; }
        return swiglu_route_workspace_bytes(cfg, gate_up_w.qtype, d, {}, {}, gate_up_w.n, t,
                                            gate_up_w.k, desc_uses_in_packet(d)) <=
               workspace.remaining_bytes();
    };

    auto dec = resolve_swiglu_route_pred(cfg, gate_up_w.qtype, gate_up_w.layout, gate_up_w.n, t,
                                         gate_up_w.k, eff_pol, pkt_has_quant, has_ws, want_pkt,
                                         pred);
    if (!dec.found) { return false; }
    return launch_fused_swiglu_kernel(
        cfg, pool[dec.kernel_index], dec.split_k, dec.raster, x_bf16, in_pkt, gate_up_w, out_bf16,
        bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, clamp_limit, out_pkt, t,
        workspace, exec);
}

void execute_linear_swiglu_to_packet_common(const TargetLinearConfig& cfg,
                                            const __nv_bfloat16* x_bf16,
                                            const ActivationPacket* in_pkt,
                                            const Weight& gate_up_w,
                                            const ActivationPacketPlan& out_plan,
                                            ActivationPacket& out_packet, std::int32_t t,
                                            ActivationPolicy policy, WorkspaceArena& workspace,
                                            const ExecutionView& exec, const Tensor* bias,
                                            float clamp_limit) {
    const std::int32_t half_n     = gate_up_w.n / 2;
    const std::uint32_t plan_kind = packet_tag_kind(out_plan.opaque_encoding_tag);
    std::uint32_t rt_kind         = plan_kind;
    float nvfp4_scale             = 1.0F;
    if (common::is_nvfp4_packet_kind(plan_kind)) {
        rt_kind     = common::resolve_runtime_nvfp4_packet_kind(plan_kind, t, half_n);
        nvfp4_scale = packet_tag_scale(out_plan.opaque_encoding_tag);
    }

    const bool is_bf16_only =
        (rt_kind == kPktTagBf16Alias || rt_kind == kPktTagBf16Copy);
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(half_n) * static_cast<std::size_t>(t) * 2ULL;

    if (is_bf16_only) {
        Tensor dst{};
        if (out_packet.bf16_view.data != nullptr) {
            dst = out_packet.bf16_view;
        } else if (out_packet.opaque_storage.data != nullptr &&
                   out_packet.opaque_storage.bytes >= bf16_bytes) {
            dst                  = Tensor(out_packet.opaque_storage.subspan(0, bf16_bytes),
                                          DType::BF16, {half_n, t});
            out_packet.bf16_view = dst;
        } else {
            throw std::invalid_argument(
                "linear_swiglu_to_packet: BF16 packet requires bf16_view or opaque_storage");
        }
        out_packet.k                   = half_n;
        out_packet.tokens              = t;
        out_packet.opaque_encoding_tag = encode_packet_tag(rt_kind);
        if (!try_execute_fused_swiglu(cfg, x_bf16, in_pkt, gate_up_w,
                                      static_cast<__nv_bfloat16*>(dst.data), nullptr, t, policy,
                                      workspace, exec, bias, clamp_limit)) {
            auto ws_scope = workspace.scope();
            Tensor tmp    = workspace.alloc_tensor(DType::BF16, {gate_up_w.n, t}, 256);
            execute_linear_common(
                cfg, LinearOpKind::Linear, x_bf16, in_pkt, gate_up_w,
                static_cast<__nv_bfloat16*>(tmp.data), false, {},
                bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, nullptr, 0, t,
                policy, workspace, exec);
            bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                          static_cast<__nv_bfloat16*>(dst.data), half_n, t,
                                          clamp_limit, cuda_stream_of(exec));
        }
        return;
    }

    const auto sub = common::compute_packet_subbuffers(rt_kind, t, half_n);
    if (!out_packet.opaque_storage.data || out_packet.opaque_storage.bytes < sub.quant_bytes) {
        throw std::invalid_argument("linear_swiglu_to_packet: insufficient opaque_storage");
    }

    const SwiGluPacketKind pkind = packet_kind_from_runtime_tag(rt_kind);
    if (pkind != SwiGluPacketKind::None) {
        __nv_bfloat16* opt_bf16 = nullptr;
        Tensor bound_bf16{};
        if (out_plan.requires_bf16) {
            if (out_packet.bf16_view.data != nullptr) {
                opt_bf16   = static_cast<__nv_bfloat16*>(out_packet.bf16_view.data);
                bound_bf16 = out_packet.bf16_view;
            } else if (out_packet.opaque_storage.bytes >= sub.quant_bytes + bf16_bytes) {
                auto bf16_span = out_packet.opaque_storage.subspan(sub.quant_bytes, bf16_bytes);
                opt_bf16       = reinterpret_cast<__nv_bfloat16*>(bf16_span.data);
                bound_bf16     = Tensor(bf16_span, DType::BF16, {half_n, t});
            } else {
                throw std::invalid_argument(
                    "linear_swiglu_to_packet: requires_bf16 but storage lacks BF16 room");
            }
        }
        const SwiGluPacketDesc pkt_desc{
            .kind          = pkind,
            .codes         = reinterpret_cast<std::uint8_t*>(out_packet.opaque_storage.data),
            .scales        = reinterpret_cast<std::uint8_t*>(
                out_packet.opaque_storage.subspan(sub.scale_offset, sub.scale_bytes).data),
            .opt_bf16      = opt_bf16,
            .half_rows     = half_n,
            .tokens        = t,
            .padded_tokens = sub.padded_tokens,
            .input_scale   = nvfp4_scale,
        };
        if (try_execute_fused_swiglu(cfg, x_bf16, in_pkt, gate_up_w, nullptr, &pkt_desc, t, policy,
                                     workspace, exec, bias, clamp_limit)) {
            out_packet.k                   = half_n;
            out_packet.tokens              = t;
            out_packet.opaque_encoding_tag = common::is_nvfp4_packet_kind(rt_kind)
                                                 ? encode_packet_tag(rt_kind, nvfp4_scale)
                                                 : encode_packet_tag(rt_kind);
            out_packet.bf16_view           = out_plan.requires_bf16 ? bound_bf16 : Tensor{};
            return;
        }
    }

    // Fallback: fused linear_swiglu -> mid BF16 + prepare_activation_packet
    auto ws_scope = workspace.scope();
    Tensor mid    = (out_plan.requires_bf16 && out_packet.bf16_view.data != nullptr)
                        ? out_packet.bf16_view
                        : workspace.alloc_tensor(DType::BF16, {half_n, t}, 256);
    if (!try_execute_fused_swiglu(cfg, x_bf16, in_pkt, gate_up_w,
                                  static_cast<__nv_bfloat16*>(mid.data), nullptr, t, policy,
                                  workspace, exec, bias, clamp_limit)) {
        Tensor tmp = workspace.alloc_tensor(DType::BF16, {gate_up_w.n, t}, 256);
        execute_linear_common(
            cfg, LinearOpKind::Linear, x_bf16, in_pkt, gate_up_w,
            static_cast<__nv_bfloat16*>(tmp.data), false, {},
            bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, nullptr, 0, t, policy,
            workspace, exec);
        bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                      static_cast<__nv_bfloat16*>(mid.data), half_n, t, clamp_limit,
                                      cuda_stream_of(exec));
    }
    sm12x_prepare_activation_packet(cfg, mid, out_plan, out_packet, workspace, exec);
}

} // namespace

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
                       qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::MXFP8) &&
                      common::policy_allows_path(policy, common::ActivationPath::A8);
    const auto any_pred = [](const common::KernelDescriptor&) noexcept { return true; };

    std::size_t peak      = 0;
    bool needs_2pass_any  = false;
    auto consider = [&](std::int64_t t64) {
        if (t64 < min_tokens || t64 > max_tokens) { return; }
        const auto t = static_cast<std::int32_t>(t64);
        auto check_mode = [&](bool preq) {
            const auto dec = resolve_swiglu_route_pred(
                cfg, qtype, layout, gate_up_rows, t, k, policy, preq, true, SwiGluPacketKind::None,
                any_pred);
            if (!dec.found) {
                needs_2pass_any = true;
                return;
            }
            peak = std::max(peak, swiglu_route_workspace_bytes(
                                      cfg, qtype, pool[dec.kernel_index], dec.split_k, dec.raster,
                                      gate_up_rows, t, k, preq && !a4));
        };
        check_mode(false);
        if (a4 || a8) { check_mode(true); }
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

    if (needs_2pass_any) {
        const std::size_t lin_ws = sm12x_linear_workspace_bytes(
            cfg, qtype, layout, gate_up_rows, k, policy, min_tokens, max_tokens, has_bias, false);
        const std::size_t tmp_out = common::align_up<256>(
            static_cast<std::size_t>(gate_up_rows) * static_cast<std::size_t>(max_tokens) * 2ULL);
        return std::max(peak, lin_ws + tmp_out);
    }
    return peak;
}

void sm12x_linear_swiglu(const TargetLinearConfig& cfg, const Tensor& x, const Weight& gate_up_w,
                         Tensor& out, ActivationPolicy policy, WorkspaceArena& workspace,
                         const ExecutionView& exec, const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu: invalid ExecutionView"); }
    common::validate_linear_swiglu_operands(x, gate_up_w, out, bias, clamp_limit, exec.device_id());
    const std::int32_t t      = x.ne[1];
    const std::int32_t half_n = gate_up_w.n / 2;
    if (try_execute_fused_swiglu(cfg, static_cast<const __nv_bfloat16*>(x.data), nullptr, gate_up_w,
                                 static_cast<__nv_bfloat16*>(out.data), nullptr, t, policy,
                                 workspace, exec, bias, clamp_limit)) {
        return;
    }
    auto ws_scope = workspace.scope();
    Tensor tmp    = workspace.alloc_tensor(DType::BF16, {gate_up_w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear(cfg, x, gate_up_w, tmp, policy, workspace, exec, ep);
    bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                  static_cast<__nv_bfloat16*>(out.data), half_n, t, clamp_limit,
                                  cuda_stream_of(exec));
}

void sm12x_linear_swiglu_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                const Weight& gate_up_w, Tensor& out, ActivationPolicy policy,
                                WorkspaceArena& workspace, const ExecutionView& exec,
                                const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu: invalid ExecutionView"); }
    common::validate_linear_swiglu_packet_operands(x, gate_up_w, out, bias, clamp_limit,
                                                   exec.device_id());
    const std::int32_t t      = x.tokens;
    const std::int32_t half_n = gate_up_w.n / 2;
    const auto* x_bf16 =
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr;
    if (try_execute_fused_swiglu(cfg, x_bf16, &x, gate_up_w, static_cast<__nv_bfloat16*>(out.data),
                                 nullptr, t, policy, workspace, exec, bias, clamp_limit)) {
        return;
    }
    auto ws_scope = workspace.scope();
    Tensor tmp    = workspace.alloc_tensor(DType::BF16, {gate_up_w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear_packet(cfg, x, gate_up_w, tmp, policy, workspace, exec, ep);
    bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                  static_cast<__nv_bfloat16*>(out.data), half_n, t, clamp_limit,
                                  cuda_stream_of(exec));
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
                       qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || qtype == QType::MXFP8) &&
                      common::policy_allows_path(policy, common::ActivationPath::A8);
    const auto any_pred = [](const common::KernelDescriptor&) noexcept { return true; };

    std::size_t peak         = 0;
    bool all_direct_packet   = true;
    auto consider = [&](std::int64_t t64) {
        if (t64 < min_tokens || t64 > max_tokens) { return; }
        const auto t = static_cast<std::int32_t>(t64);
        const std::uint32_t rt_kind =
            common::is_nvfp4_packet_kind(plan_kind)
                ? common::resolve_runtime_nvfp4_packet_kind(plan_kind, t, half_n)
                : plan_kind;
        const SwiGluPacketKind want_pkt = packet_kind_from_runtime_tag(rt_kind);
        if (want_pkt == SwiGluPacketKind::None) {
            all_direct_packet = false;
            return;
        }
        auto check_mode = [&](bool preq) {
            const auto dec = resolve_swiglu_route_pred(cfg, qtype, layout, gate_up_rows, t, k,
                                                       policy, preq, true, want_pkt, any_pred);
            if (!dec.found) {
                all_direct_packet = false;
                return;
            }
            peak = std::max(peak, swiglu_route_workspace_bytes(
                                      cfg, qtype, pool[dec.kernel_index], dec.split_k, dec.raster,
                                      gate_up_rows, t, k, preq && !a4));
        };
        check_mode(false);
        if (a4 || a8) { check_mode(true); }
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

void sm12x_linear_swiglu_to_packet(const TargetLinearConfig& cfg, const Tensor& x,
                                   const Weight& gate_up_w, const ActivationPacketPlan& out_plan,
                                   ActivationPacket& out_packet, ActivationPolicy policy,
                                   WorkspaceArena& workspace, const ExecutionView& exec,
                                   const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu_to_packet: invalid ExecutionView"); }
    common::validate_linear_swiglu_to_packet_operands(x, gate_up_w, out_plan, out_packet, bias,
                                                      clamp_limit, exec.device_id());
    execute_linear_swiglu_to_packet_common(cfg, static_cast<const __nv_bfloat16*>(x.data), nullptr,
                                           gate_up_w, out_plan, out_packet, x.ne[1], policy,
                                           workspace, exec, bias, clamp_limit);
}

void sm12x_linear_swiglu_packet_to_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                          const Weight& gate_up_w,
                                          const ActivationPacketPlan& out_plan,
                                          ActivationPacket& out_packet, ActivationPolicy policy,
                                          WorkspaceArena& workspace, const ExecutionView& exec,
                                          const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu_to_packet: invalid ExecutionView"); }
    common::validate_linear_swiglu_packet_to_packet_operands(x, gate_up_w, out_plan, out_packet,
                                                             bias, clamp_limit, exec.device_id());
    const auto* x_bf16 =
        x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr;
    execute_linear_swiglu_to_packet_common(cfg, x_bf16, &x, gate_up_w, out_plan, out_packet,
                                           x.tokens, policy, workspace, exec, bias, clamp_limit);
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
    const std::size_t lin_ws = sm12x_linear_workspace_bytes(cfg, qtype, layout, n, k, policy,
                                                            min_tokens, max_tokens, has_bias, false);
    const std::size_t logits = common::align_up<256>(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(max_tokens) * 2ULL);
    std::size_t topk_ws = 0;
    if ((spec.kind == CandidateKind::TopK || spec.kind == CandidateKind::Top1) && n > 4096) {
        const std::size_t chunks = static_cast<std::size_t>((n + 2047) / 2048);
        const std::size_t eff_k  = (spec.kind == CandidateKind::Top1) ? 1ULL : static_cast<std::size_t>(spec.k);
        topk_ws = common::align_up<256>(chunks * eff_k *
                                        static_cast<std::size_t>(max_tokens) * sizeof(std::int64_t));
    }
    return logits + std::max(lin_ws, topk_ws);
}

void sm12x_linear_candidates(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w,
                             Tensor& out_keys, const CandidateSpec& spec, ActivationPolicy policy,
                             WorkspaceArena& workspace, const ExecutionView& exec,
                             const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_candidates: invalid ExecutionView"); }
    common::validate_linear_candidates_operands(x, w, out_keys, spec, bias, exec.device_id());
    const std::int32_t t = x.ne[1];
    auto ws_scope        = workspace.scope();
    Tensor logits_tmp    = workspace.alloc_tensor(DType::BF16, {w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear(cfg, x, w, logits_tmp, policy, workspace, exec, ep);
    std::int64_t* partials = nullptr;
    if ((spec.kind == CandidateKind::TopK || spec.kind == CandidateKind::Top1) && w.n > 4096) {
        const std::size_t chunks = static_cast<std::size_t>((w.n + 2047) / 2048);
        const std::size_t eff_k  = (spec.kind == CandidateKind::Top1) ? 1ULL : static_cast<std::size_t>(spec.k);
        const std::size_t pbytes = chunks * eff_k *
                                   static_cast<std::size_t>(t) * sizeof(std::int64_t);
        partials = reinterpret_cast<std::int64_t*>(workspace.alloc_bytes(pbytes, 256).data);
    }
    bf16::launch_bf16_candidates_post(static_cast<const __nv_bfloat16*>(logits_tmp.data),
                                      static_cast<std::int64_t*>(out_keys.data), partials, w.n, t,
                                      spec, cuda_stream_of(exec));
}

void sm12x_linear_candidates_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                    const Weight& w, Tensor& out_keys, const CandidateSpec& spec,
                                    ActivationPolicy policy, WorkspaceArena& workspace,
                                    const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_candidates: invalid ExecutionView"); }
    common::validate_linear_candidates_packet_operands(x, w, out_keys, spec, bias,
                                                       exec.device_id());
    const std::int32_t t = x.tokens;
    auto ws_scope        = workspace.scope();
    Tensor logits_tmp    = workspace.alloc_tensor(DType::BF16, {w.n, t}, 256);
    LinearEpilogue ep{.bias = bias, .residual = nullptr};
    sm12x_linear_packet(cfg, x, w, logits_tmp, policy, workspace, exec, ep);
    std::int64_t* partials = nullptr;
    if ((spec.kind == CandidateKind::TopK || spec.kind == CandidateKind::Top1) && w.n > 4096) {
        const std::size_t chunks = static_cast<std::size_t>((w.n + 2047) / 2048);
        const std::size_t eff_k  = (spec.kind == CandidateKind::Top1) ? 1ULL : static_cast<std::size_t>(spec.k);
        const std::size_t pbytes = chunks * eff_k *
                                   static_cast<std::size_t>(t) * sizeof(std::int64_t);
        partials = reinterpret_cast<std::int64_t*>(workspace.alloc_bytes(pbytes, 256).data);
    }
    bf16::launch_bf16_candidates_post(static_cast<const __nv_bfloat16*>(logits_tmp.data),
                                      static_cast<std::int64_t*>(out_keys.data), partials, w.n, t,
                                      spec, cuda_stream_of(exec));
}

std::vector<common::tuning::PoolCandidateInfo>
sm12x_inspect_linear_pool(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout,
                          std::int32_t n, std::int32_t k, std::int32_t tokens,
                          ActivationPolicy policy, bool, bool) {
    const auto pool = pool_for_qtype(cfg, qtype, layout);
    common::ProblemDesc prob{
        .qtype         = qtype,
        .m             = n,
        .n             = tokens,
        .k             = k,
        .policy        = policy,
        .prequantized  = false,
        .has_workspace = true,
        .allow_split_k = true,
    };
    const auto heur = resolve_route(cfg, LinearOpKind::Linear, qtype, layout, n, tokens, k, policy, false, true);

    std::vector<common::tuning::PoolCandidateInfo> out;
    out.reserve(pool.size());
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const auto& d = pool[i];
        const auto ev = common::evaluate_kernel_cost(cfg.hw, d, prob);
        if (!ev.eligible) { continue; }
        common::tuning::PoolCandidateInfo info{};
        info.kernel_id             = d.id;
        info.name                  = d.name;
        info.archetype             = d.archetype;
        info.act_path              = d.act_path;
        info.bm                    = d.bm;
        info.bn                    = d.bn;
        info.bk                    = d.bk;
        info.min_blocks            = d.min_blocks_per_sm;
        info.est_us                = ev.est_us;
        info.split_k_cap           = d.split_k_cap;
        info.split_k               = ev.split_k;
        info.raster                = ev.raster;
        info.workspace_bytes       = route_workspace_bytes(cfg, qtype, d, ev.split_k, ev.raster, n, tokens, k, false);
        info.selected_by_heuristic = (heur.found && heur.kernel_id == d.id);
        out.push_back(std::move(info));
    }
    return out;
}

void sm12x_launch_linear_pool_candidate(const TargetLinearConfig& cfg, std::uint32_t kernel_id,
                                        const common::SplitKPlan& split_k,
                                        const common::RasterPlan& raster, const Tensor& x,
                                        const Weight& w, Tensor& out, ActivationPolicy,
                                        WorkspaceArena& workspace, const ExecutionView& exec,
                                        LinearEpilogue epilogue) {
    const auto pool = pool_for_qtype(cfg, w.qtype, w.layout);
    const auto* d   = find_descriptor(pool, kernel_id);
    if (!d) { throw std::invalid_argument("launch_linear_pool_candidate: unknown kernel_id"); }
    launch_engine_kernel(
        cfg, *d, split_k, raster, static_cast<const __nv_bfloat16*>(x.data), nullptr, w,
        static_cast<__nv_bfloat16*>(out.data), false, {},
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr,
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr,
        epilogue.residual ? epilogue.residual->ne[0] : 0, x.ne[1], workspace, exec);
}

} // namespace ninfer::ops::sm12x
