#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "shared/sm12x/linear/core/sm12x_route.h"

#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/sm12x/linear/core/cost_model.h"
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
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/core/sm12x_launch.h"
#include "shared/sm12x/linear/core/module.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x {

namespace mxfp8 {
bool dispatch_mxfp8_vector_split(std::uint32_t id, const Mxfp8LaunchArgs& a);
} // namespace mxfp8

namespace detail {

using common::encode_packet_tag;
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
void launch_bf16_kernel_by_id(const TargetLinearConfig& cfg, const sm12x::KernelDescriptor& desc,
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
        .device_id = exec.device_id(),
        .stream         = cuda_stream_of(exec),
    };

    // A large output competes with the activation stripe for cache. For
    // unsplit wide tiles, keep two thirds of L2 available for that stripe
    // and handle the final partial strip without a separate tiny launch.
    if ((desc.id == bf16::kBf16Tma_128x256_K64 || desc.id == bf16::kBf16Tma_256x128_K64) &&
        !is_split && !residual) {
        const auto l2 = cfg.hw.l2_bytes;
        const auto row_bytes = static_cast<std::size_t>(k) * sizeof(__nv_bfloat16);
        if (row_bytes * n >= l2 * 2 / 3 &&
            static_cast<std::size_t>(m) * n * sizeof(__nv_bfloat16) > l2 * 4) {
            const int tiles = static_cast<int>((l2 * 2 / 3) / (row_bytes * desc.bn));
            const int slab = std::max(1, tiles) * desc.bn;
            for (int first = 0; first < n;) {
                const int count = n - first < slab + desc.bn ? n - first : slab;
                args.x = x + static_cast<std::size_t>(first) * k;
                args.out = out + static_cast<std::size_t>(first) * m;
                args.n = count;
                args.sched = make_runtime_schedule(m, count, k, desc.bm, desc.bn, desc.bk,
                                                   {common::RasterOrder::TokenFast, 1}, {});
                bf16::dispatch_bf16_tma_warpspec(desc.id, args);
                first += count;
            }
            return;
        }
    }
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

void launch_nvfp4_kernel_by_id(const sm12x::KernelDescriptor& desc, const common::SplitKPlan& sk,
                               const common::RasterPlan& rast,
                               const __nv_bfloat16* x_bf16,
                               const ActivationPacket* pkt, const Weight& w, __nv_bfloat16* out,
                               bool is_split, const common::LinearSplitPlan& split_plan,
                               const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                               std::int32_t residual_ld, std::int32_t n, WorkspaceArena& workspace,
                               const ExecutionView& exec) {
    auto ws_scope          = workspace.scope();
    const bool is_a4       = (desc.act_path == common::ActivationPath::A4);
    const auto a4_layout   = nvfp4::nvfp4_required_scale_layout(desc.id);
    const int fixed_parts  = nvfp4::nvfp4_tma_split_partitions(desc.id);
    const int req_parts    = fixed_parts > 1
                                 ? fixed_parts
                                 : (sk.mode == common::SplitKMode::Uniform ? sk.splits : 1);
    const int eff_parts    = req_parts > 1 ? std::min(req_parts, std::max<int>(1, w.k / 256)) : 1;
    const std::size_t p_sz = nvfp4::nvfp4_a4_split_k_partial_bytes(w.n, n, eff_parts);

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
        .device_id = exec.device_id(),
        .stream          = cuda_stream_of(exec),
        .raster          = rast,
        .split_k         = sk,
    };

    const bool ok = nvfp4::dispatch_nvfp4_a16_small(desc.id, args) ||
                    nvfp4::dispatch_nvfp4_a16_mma(desc.id, args) ||
                    nvfp4::dispatch_nvfp4_a4_mma(desc.id, args) ||
                    nvfp4::dispatch_nvfp4_a4_tma(desc.id, args);
    if (!ok) {
        throw std::logic_error("NVFP4 dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_q8_kernel_by_id(const sm12x::KernelDescriptor& desc, const common::SplitKPlan& sk,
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
        .device_id = exec.device_id(),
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
                                 const sm12x::KernelDescriptor& desc, const common::SplitKPlan& sk,
                                 const common::RasterPlan& rast,
                                 const __nv_bfloat16* x_bf16,
                                 const ActivationPacket* pkt, const Weight& w, __nv_bfloat16* out,
                                 bool is_split, const common::LinearSplitPlan& split_plan,
                                 const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                                 std::int32_t residual_ld, std::int32_t n, WorkspaceArena& workspace,
                                 const ExecutionView& exec) {
    auto ws_scope    = workspace.scope();
    const bool is_a8 = (desc.act_path == common::ActivationPath::A8);
    const auto sched = make_runtime_schedule(w.n, n, w.k, desc.bm, desc.bn, desc.bk, rast, sk);
    std::size_t partial_bytes =
        is_a8 ? fp8_row::fp8_row_tma_split_partial_bytes(desc.id, cfg.hw.sm_count) : 0ULL;
    if (is_a8 && partial_bytes == 0 && sched.split_k_mode != common::SplitKMode::None) {
        partial_bytes = split_k_partial_bytes(sched, w.n, n, desc.bm, desc.bn);
    }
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
        .device_id = exec.device_id(),
        .stream          = cuda_stream_of(exec),
        .raster          = rast,
        .sched           = sched,
    };
    const bool ok = fp8_row::dispatch_fp8_row_a16_small(desc.id, args) ||
                    fp8_row::dispatch_fp8_row_a16_mma(desc.id, args) ||
                    fp8_row::dispatch_fp8_row_a8_mma(desc.id, args) ||
                    fp8_row::dispatch_fp8_row_a8_tma(desc.id, args);
    if (!ok) {
        throw std::logic_error("FP8_ROW dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_mxfp8_kernel_by_id(const sm12x::KernelDescriptor& desc, const common::SplitKPlan& sk,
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
        .device_id = exec.device_id(),
        .stream          = cuda_stream_of(exec),
        .split_partials  = partials,
        .sched           = sched,
    };
    const bool ok = mxfp8::dispatch_mxfp8_a16(desc.id, args) ||
                    mxfp8::dispatch_mxfp8_a8_mma(desc.id, args) ||
                    (is_split && mxfp8::dispatch_mxfp8_vector_split(desc.id, args)) ||
                    mxfp8::dispatch_mxfp8_a8_tma(desc.id, args);
    if (!ok) {
        throw std::logic_error("MXFP8 dispatch: unknown kernel id " + std::to_string(desc.id));
    }
}

void launch_fp8_block_kernel_by_id(const sm12x::KernelDescriptor& desc,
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
        .scales          = w.scales,
        .scale_is_bf16   = (w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16),
        .out             = out,
        .split           = split_plan,
        .is_split        = is_split,
        .bias            = bias,
        .residual        = residual,
        .residual_ld     = residual_ld,
        .m               = w.n,
        .n               = n,
        .k               = w.k,
        .device_id = exec.device_id(),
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

void launch_q4_kernel_by_id(const sm12x::KernelDescriptor& desc, const common::SplitKPlan& sk,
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
        .device_id = exec.device_id(),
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

void launch_q5_kernel_by_id(const sm12x::KernelDescriptor& desc, const common::SplitKPlan& sk,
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
        .device_id = exec.device_id(),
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

void launch_q6_kernel_by_id(const sm12x::KernelDescriptor& desc, const common::SplitKPlan& sk,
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
        .device_id = exec.device_id(),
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

bool launch_fused_swiglu_kernel(const TargetLinearConfig& cfg, const sm12x::KernelDescriptor& desc,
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
            .device_id = exec.device_id(),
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
            .device_id = exec.device_id(),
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
            .device_id = exec.device_id(),
            .stream          = cuda_stream_of(exec),
            .split_partials  = nullptr,
            .sched           = sched,
        };
        return mxfp8::dispatch_mxfp8_swiglu(desc.id, args, clamp_limit, out_pkt);
    }
    if ((w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16)) {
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
            .scales          = w.scales,
        .scale_is_bf16   = (w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16),
            .out             = out_bf16,
            .bias            = bias,
            .m               = w.n,
            .n               = t,
            .k               = w.k,
            .device_id = exec.device_id(),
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
            .device_id = exec.device_id(),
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
            .device_id = exec.device_id(),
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
            .device_id = exec.device_id(),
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
            .device_id = exec.device_id(),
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
            .device_id = exec.device_id(),
            .stream         = cuda_stream_of(exec),
        };
        return bf16::dispatch_bf16_swiglu_small(desc.id, args, clamp_limit) ||
               bf16::dispatch_bf16_swiglu_tma_a(desc.id, args, clamp_limit) ||
               bf16::dispatch_bf16_swiglu_tma_b(desc.id, args, clamp_limit);
    }
    (void)sk;
    return false;
}

} // namespace

void launch_engine_kernel(const TargetLinearConfig& cfg, const sm12x::KernelDescriptor& desc,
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
        launch_nvfp4_kernel_by_id(desc, sk, rast, x_bf16, pkt, w, out, is_split, split_plan, bias,
                                  residual, residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::Q8_G32_FP16) {
        launch_q8_kernel_by_id(desc, sk, rast, x_bf16, w, out, is_split, split_plan, bias,
                               residual, residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        launch_fp8_row_kernel_by_id(cfg, desc, sk, rast, x_bf16, pkt, w, out, is_split, split_plan,
                                    bias, residual, residual_ld, n, workspace, exec);
        return;
    }
    if (w.qtype == QType::MXFP8) {
        launch_mxfp8_kernel_by_id(desc, sk, rast, x_bf16, pkt, w, out, is_split, split_plan, bias,
                                  residual, residual_ld, n, workspace, exec);
        return;
    }
    if ((w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16)) {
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

void execute_linear_common(const TargetLinearConfig& cfg,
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
        } else if ((w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) &&
                   (eff_pol == ActivationPolicy::AllowA8 || eff_pol == ActivationPolicy::AllowA4) &&
                   kind == kPktTagFp8BlockA8) {
            pkt_has_a4 = true;
        }
    }

    auto desc_uses_packet = [&](const sm12x::KernelDescriptor& d) noexcept {
        return ((w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL) &&
                d.act_path == common::ActivationPath::A4 &&
                packet_matches_nvfp4_a4(pkt, w, nvfp4::nvfp4_required_scale_layout(d.id))) ||
               (w.qtype == QType::FP8_E4M3FN_ROW_BF16 && d.act_path == common::ActivationPath::A8 &&
                pkt && pkt->opaque_storage.data &&
                packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagFp8RowA8) ||
               (w.qtype == QType::MXFP8 && d.act_path == common::ActivationPath::A8 &&
                pkt && pkt->opaque_storage.data &&
                packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagMxfp8A8) ||
               ((w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) &&
                d.act_path == common::ActivationPath::A8 && pkt && pkt->opaque_storage.data &&
                packet_tag_kind(pkt->opaque_encoding_tag) == kPktTagFp8BlockA8);
    };

    const auto kind = is_split ? common::ProjectionKind::Split : common::ProjectionKind::Linear;
    int gcd         = 0;
    for (int i = 0; i < split_plan.count; ++i) gcd = std::gcd(gcd, split_plan.segments[i].rows);
    auto packet_layout = common::ScaleLayout::None;
    if (pkt_has_a4) {
        const auto tag = packet_tag_kind(pkt->opaque_encoding_tag);
        packet_layout  = tag == kPktTagNvfp4Tiled128   ? common::ScaleLayout::Tiled128
                         : tag == kPktTagNvfp4Tiled256 ? common::ScaleLayout::Tiled256
                         : tag == kPktTagFp8BlockA8    ? common::ScaleLayout::Block128
                                                       : common::ScaleLayout::RowMajor;
    }
    auto route = [&](bool space) {
        return resolve_route(cfg, w.qtype, w.layout, w.n, t, w.k, eff_pol, pkt_has_a4, space, kind,
                             bias, residual, x_bf16, gcd, packet_layout);
    };
    auto dec = route(has_ws);
    if (route_workspace_bytes(cfg, w.qtype, pool[dec.kernel_index], dec.split_k, dec.raster, w.n, t,
                              w.k, desc_uses_packet(pool[dec.kernel_index])) >
        workspace.remaining_bytes()) {
        dec = route(false);
    }

    const auto& entry = module_for(w.qtype).linear[dec.kernel_index];
    entry.launch_fn({cfg, dec.split_k, dec.raster, x_bf16, pkt, w, out, split_plan, bias, residual,
                     residual_ld, t, workspace, exec});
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
            eff_pol == ActivationPolicy::AllowA4 && cuda_detail::is_nvfp4_packet_kind(kind)) {
            pkt_has_quant = (packet_tag_scale(in_pkt->opaque_encoding_tag) == gate_up_w.input_scale);
        } else if (gate_up_w.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                   common::policy_allows_path(eff_pol, common::ActivationPath::A8) &&
                   kind == kPktTagFp8RowA8) {
            pkt_has_quant = true;
        } else if (gate_up_w.qtype == QType::MXFP8 &&
                   common::policy_allows_path(eff_pol, common::ActivationPath::A8) &&
                   kind == kPktTagMxfp8A8) {
            pkt_has_quant = true;
        } else if ((gate_up_w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || gate_up_w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) &&
                   common::policy_allows_path(eff_pol, common::ActivationPath::A8) &&
                   kind == kPktTagFp8BlockA8) {
            pkt_has_quant = true;
        }
    }

    auto desc_uses_in_packet = [&](const sm12x::KernelDescriptor& d) noexcept {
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
               ((gate_up_w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 || gate_up_w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) &&
                d.act_path == common::ActivationPath::A8 && in_pkt &&
                in_pkt->opaque_storage.data &&
                packet_tag_kind(in_pkt->opaque_encoding_tag) == kPktTagFp8BlockA8);
    };

    auto pred = [&](const sm12x::KernelDescriptor& d) noexcept {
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
    if (cuda_detail::is_nvfp4_packet_kind(plan_kind)) {
        rt_kind     = cuda_detail::resolve_runtime_nvfp4_packet_kind(plan_kind, t, half_n);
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
                cfg, x_bf16, in_pkt, gate_up_w,
                static_cast<__nv_bfloat16*>(tmp.data), false, {},
                bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, nullptr, 0, t,
                policy, workspace, exec);
            bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                          static_cast<__nv_bfloat16*>(dst.data), half_n, t,
                                          clamp_limit, cuda_stream_of(exec));
        }
        return;
    }

    const auto sub = cuda_detail::compute_cuda_packet_subbuffers(rt_kind, t, half_n);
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
            out_packet.opaque_encoding_tag = cuda_detail::is_nvfp4_packet_kind(rt_kind)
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
            cfg, x_bf16, in_pkt, gate_up_w,
            static_cast<__nv_bfloat16*>(tmp.data), false, {},
            bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr, nullptr, 0, t, policy,
            workspace, exec);
        bf16::launch_bf16_swiglu_post(static_cast<const __nv_bfloat16*>(tmp.data),
                                      static_cast<__nv_bfloat16*>(mid.data), half_n, t, clamp_limit,
                                      cuda_stream_of(exec));
    }
    sm12x_prepare_activation_packet(cfg, mid, out_plan, out_packet, workspace, exec);
}

} // namespace detail


HwOccInfo*& tls_occ_probe() noexcept {
    static thread_local HwOccInfo* g_probe = nullptr;
    return g_probe;
}

static HwOccInfo probe_shape(QType qtype, const KernelDescriptor& d, int sm_count, int k,
                             Variant v) {
    alignas(256) static const std::uint8_t kDummy[512]{};
    const auto* dummy_bf16 = reinterpret_cast<const __nv_bfloat16*>(kDummy);
    auto* dummy_out        = const_cast<__nv_bfloat16*>(dummy_bf16);
    const auto* dummy_u8   = kDummy;
    const auto* dummy_f32  = reinterpret_cast<const float*>(kDummy);

    HwOccInfo info{};
    OccProbeScope scope(&info);
    const int m = common::round_up(256, std::lcm(d.bm, d.align_m));
    const int n = std::clamp(v.full ? d.bn : std::max(1, d.bn - 1), d.min_tokens, d.max_tokens);
    common::SplitKPlan split{};
    if (v.split == SplitKMode::Uniform) split = {v.split, 2};
    if (v.split == SplitKMode::TailWave) split = {v.split, 1, m / d.bm - 1, 1, 2};
    const auto sched = make_runtime_schedule(m, n, k, d.bm, d.bn, d.bk, {}, split);
    auto bind        = [&](auto& a) {
        if (v.epilogue == common::EpilogueMask::Bias) a.bias = dummy_bf16;
        if (v.epilogue == common::EpilogueMask::Residual) {
            a.residual    = dummy_bf16;
            a.residual_ld = m;
        }
        a.is_split = v.epilogue == common::EpilogueMask::SingleSegSplit;
        if constexpr (requires { a.split_k; }) a.split_k = split;
        if constexpr (requires { a.split_partials; })
            if (v.split != SplitKMode::None) a.split_partials = const_cast<float*>(dummy_f32);
    };
    switch (qtype) {
    case QType::BF16: {
        bf16::Bf16LaunchArgs a{
            .x        = dummy_bf16,
            .w        = dummy_bf16,
            .out      = dummy_out,
            .m        = m,
            .n        = n,
            .k        = k,
            .sched    = sched,
            .sm_count = sm_count,
        };
        bind(a);
        (void)(bf16::dispatch_bf16_gemv(d.id, a) || bf16::dispatch_bf16_simt(d.id, a) ||
               bf16::dispatch_bf16_sliced_k(d.id, a) || bf16::dispatch_bf16_cpasync(d.id, a) ||
               bf16::dispatch_bf16_tma_warpspec(d.id, a) ||
               bf16::dispatch_bf16_tma_regb_persist(d.id, a));
        break;
            }
            case QType::NVFP4:
            case QType::NVFP4_MUL: {
                nvfp4::Nvfp4LaunchArgs a{};
                a.x = dummy_bf16; a.codes = dummy_u8; a.scales = dummy_u8; a.out = dummy_out;
                a.m = m; a.n = n; a.k = k; a.a4_prequantized = true;
                a.a4_ws.codes = const_cast<std::uint8_t*>(dummy_u8); a.a4_ws.scales = const_cast<std::uint8_t*>(dummy_u8);
                bind(a);
                (void)(nvfp4::dispatch_nvfp4_a16_small(d.id, a) ||
                       nvfp4::dispatch_nvfp4_a16_mma(d.id, a) ||
                       nvfp4::dispatch_nvfp4_a4_mma(d.id, a) ||
                       nvfp4::dispatch_nvfp4_a4_tma(d.id, a));
                break;
            }
            case QType::Q8_G32_FP16: {
                q8::Q8LaunchArgs a{};
                a.x = dummy_bf16; a.codes = dummy_u8; a.scales = dummy_u8; a.out = dummy_out;
                a.rows = m; a.k = k; a.padded_k = k; a.tokens = n; a.sched = sched;
                bind(a);
                (void)(q8::dispatch_q8_small(d.id, a) || q8::dispatch_q8_sliced(d.id, a) ||
                       q8::dispatch_q8_mma(d.id, a) || q8::dispatch_q8_tma(d.id, a) ||
                       q8::dispatch_q8_tma_k32_pref(d.id, a));
                break;
            }
            case QType::FP8_E4M3FN_ROW_BF16: {
                fp8_row::Fp8RowLaunchArgs a{};
                a.x = dummy_bf16; a.codes = dummy_u8; a.scales = dummy_bf16; a.out = dummy_out;
                a.m = m; a.n = n; a.k = k; a.a8_prequantized = true;
                a.a8_ws = {const_cast<std::uint8_t*>(dummy_u8), const_cast<float*>(dummy_f32), nullptr};
                a.sched = sched; a.sm_count = sm_count;
                bind(a);
                (void)(fp8_row::dispatch_fp8_row_a16_small(d.id, a) ||
                       fp8_row::dispatch_fp8_row_a16_mma(d.id, a) ||
                       fp8_row::dispatch_fp8_row_a8_mma(d.id, a) ||
                       fp8_row::dispatch_fp8_row_a8_tma(d.id, a));
                break;
            }
            case QType::MXFP8: {
                mxfp8::Mxfp8LaunchArgs a{};
                a.x = dummy_bf16; a.codes = dummy_u8; a.scales = dummy_u8; a.out = dummy_out;
                a.m = m; a.n = n; a.k = k; a.a8_prequantized = true;
                a.a8_ws = {const_cast<std::uint8_t*>(dummy_u8), const_cast<std::uint8_t*>(dummy_u8)};
                a.sched = sched;
                bind(a);
                (void)(mxfp8::dispatch_mxfp8_a16(d.id, a) || mxfp8::dispatch_mxfp8_a8_mma(d.id, a) ||
                       mxfp8::dispatch_mxfp8_a8_tma(d.id, a));
                break;
            }
            case QType::FP8_E4M3FN_BLOCK128X128_FP32:
            case QType::FP8_E4M3FN_BLOCK128X128_BF16: {
                fp8_block::Fp8BlockLaunchArgs a{};
                a.x = dummy_bf16; a.codes = dummy_u8; a.scales = dummy_f32; a.out = dummy_out;
                a.m = m; a.n = n; a.k = k; a.a8_prequantized = true;
                a.a8_ws = {const_cast<std::uint8_t*>(dummy_u8), const_cast<float*>(dummy_f32)};
                a.sched = sched;
                bind(a);
                (void)(fp8_block::dispatch_fp8_block_a16(d.id, a) ||
                       fp8_block::dispatch_fp8_block_tma(d.id, a) ||
                       fp8_block::dispatch_fp8_block_a8_tma(d.id, a));
                break;
            }
            case QType::Q4_G64_FP16: {
                q4::Q4LaunchArgs a{
                    .x = dummy_bf16, .codes = dummy_u8, .scales = dummy_u8, .out = dummy_out,
                    .rows = m, .k = k, .padded_k = k, .tokens = n, .sched = sched,
                };
                bind(a);
                (void)(q4::dispatch_q4_small(d.id, a) || q4::dispatch_q4_sliced(d.id, a) ||
                       q4::dispatch_q4_mma(d.id, a) || q4::dispatch_q4_tma(d.id, a));
                break;
            }
            case QType::Q5_G64_FP16: {
                q5::Q5LaunchArgs a{
                    .x = dummy_bf16, .codes = dummy_u8, .high = dummy_u8, .scales = dummy_u8,
                    .out = dummy_out, .rows = m, .k = k, .padded_k = k, .tokens = n, .sched = sched,
                };
                bind(a);
                (void)(q5::dispatch_q5_small(d.id, a) || q5::dispatch_q5_sliced(d.id, a) ||
                       q5::dispatch_q5_mma(d.id, a) || q5::dispatch_q5_tma(d.id, a));
                break;
            }
            case QType::Q6_G64_FP16: {
                q6::Q6LaunchArgs a{
                    .x = dummy_bf16, .codes = dummy_u8, .high = dummy_u8, .scales = dummy_u8,
                    .out = dummy_out, .rows = m, .k = k, .padded_k = k, .tokens = n, .sched = sched,
                };
                bind(a);
                (void)(q6::dispatch_q6_small(d.id, a) || q6::dispatch_q6_sliced(d.id, a) ||
                       q6::dispatch_q6_mma(d.id, a) || q6::dispatch_q6_tma(d.id, a));
                break;
            }
            default: break;
            }
            return info;
}

OccLadder detail::probe_descriptor(QType qtype, const KernelDescriptor& d) {
    OccLadder out;
    const auto& hw  = common::target_chip_profile();
    const auto meta = kernel_meta(qtype, d, 1024, hw.sm_count);
    const bool dynamic =
        kernel_meta(qtype, d, 2048, hw.sm_count).dynamic_smem_bytes != meta.dynamic_smem_bytes;
    const bool tiled = qtype == QType::MXFP8 && d.act_path == ActivationPath::A8 &&
                       d.archetype == KernelArchetype::TmaMma;
    for (bool full : {true, false}) {
        if (!full && d.bn == 1) continue;
        for (auto sk : {SplitKMode::None, SplitKMode::Uniform, SplitKMode::TailWave}) {
            if (sk != SplitKMode::None && !(int(sk) & int(d.split_k_cap))) continue;
            for (auto ep : {common::EpilogueMask::Pure, common::EpilogueMask::Bias,
                            common::EpilogueMask::Residual, common::EpilogueMask::SingleSegSplit}) {
                auto record = [&](int k, int end, bool scales) {
                    Variant v{full, sk, ep, false, scales};
                    const auto info = probe_shape(qtype, d, hw.sm_count, k, v);
                    if (!info.probed)
                        throw std::runtime_error(std::string("no occupancy for ") + d.name);
                    out.steps.push_back({v, end, info.max_blocks_per_sm, 0, info.dynamic_smem});
                };
                if (dynamic) {
                    const int max_k = std::min(d.max_k, int(hw.smem_per_sm_bytes * 16 / d.bm));
                    for (int k = common::round_up(std::max(1, d.min_k), d.align_k); k <= max_k;
                         k += d.align_k)
                        record(k, k, false);
                } else {
                    const int k = common::round_up(std::max(1024, d.min_k), d.align_k);
                    record(tiled ? 1024 + d.align_k : std::min(k, d.max_k), d.max_k, false);
                    if (tiled && sk == SplitKMode::None) record(1024, d.max_k, true);
                }
            }
        }
    }
    return out;
}

void sm12x_populate_pool_hw_occ(QType qtype, std::span<KernelDescriptor> pool,
                                int sm_count) noexcept {
    for (auto& d : pool) {
        if (d.archetype == KernelArchetype::Gemv || d.archetype == KernelArchetype::Simt) {
            d.supports_raster = false;
        } else if (qtype == QType::BF16) {
            d.supports_raster = true;
        } else if (qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::MXFP8 ||
                   qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
                   qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) {
            d.supports_raster = (d.archetype == KernelArchetype::TmaMma ||
                                 d.archetype == KernelArchetype::PersistentTmaMma) &&
                                d.act_path == common::ActivationPath::A8;
        } else if (qtype == QType::NVFP4 || qtype == QType::NVFP4_MUL) {
            d.supports_raster = (d.archetype == KernelArchetype::TmaMma ||
                                 d.archetype == KernelArchetype::PersistentTmaMma) &&
                                d.act_path == common::ActivationPath::A4;
        } else if (qtype == QType::Q8_G32_FP16 || qtype == QType::Q4_G64_FP16) {
            d.supports_raster = (d.archetype == KernelArchetype::TmaMma ||
                                 d.archetype == KernelArchetype::PersistentTmaMma);
        } else {
            d.supports_raster = (d.archetype == KernelArchetype::CpAsyncMma ||
                                 d.archetype == KernelArchetype::TmaMma ||
                                 d.archetype == KernelArchetype::PersistentTmaMma);
        }
        const int k = std::clamp(std::max(1024, d.align_k), d.min_k, d.max_k);
        const auto info =
            probe_shape(qtype, d, sm_count, k,
                        {true, SplitKMode::None, common::EpilogueMask::Pure, false, false});
        if (info.probed) {
            d.min_blocks_per_sm = info.max_blocks_per_sm;
            d.warps_per_cta     = info.warps_per_cta;
            if (info.dynamic_smem > 0) { d.smem_bytes = info.dynamic_smem; }
        }
    }
}

void sm12x_launch_derived_pool_candidate(const TargetLinearConfig& cfg,
                                   const common::tuning::PoolCandidateInfo& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, std::span<const SplitOutputSlice> split,
                                   ActivationPolicy policy, WorkspaceArena& workspace,
                                   const ExecutionView& exec, const Tensor* bias, float clamp_limit) {
    const auto pool = detail::pool_for_qtype(cfg, w.qtype, w.layout);
    const auto* d = detail::find_descriptor(pool, plan.kernel_id);
    if (!d || !common::policy_allows_path(policy, d->act_path)) {
        throw std::invalid_argument("invalid derived projection candidate");
    }
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    const auto* b = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    if (split.empty()) {
        common::validate_linear_swiglu_operands(x, w, out, bias, clamp_limit, exec.device_id());
        if (!detail::launch_fused_swiglu_kernel(cfg, *d, plan.split_k, plan.raster, input, nullptr, w,
                static_cast<__nv_bfloat16*>(out.data), b, clamp_limit, nullptr, x.ne[1], workspace, exec)) {
            throw std::invalid_argument("missing fused projection candidate");
        }
    } else {
        const auto outputs = common::validate_linear_split_operands(x, w, split, bias, exec.device_id());
        detail::launch_engine_kernel(cfg, *d, plan.split_k, plan.raster, input, nullptr, w, nullptr,
                                     true, outputs, b, nullptr, 0, x.ne[1], workspace, exec);
    }
}

void sm12x_launch_linear_pool_candidate(const TargetLinearConfig& cfg, std::uint32_t kernel_id,
                                        const common::SplitKPlan& split_k,
                                        const common::RasterPlan& raster, const Tensor& x,
                                        const Weight& w, Tensor& out, ActivationPolicy policy,
                                        WorkspaceArena& workspace, const ExecutionView& exec,
                                        LinearEpilogue epilogue,
                                        const ActivationPacket* prequantized_packet) {
    common::validate_linear_operands(x, w, out, epilogue, exec.device_id());
    const auto pool = detail::pool_for_qtype(cfg, w.qtype, w.layout);
    const auto* d   = detail::find_descriptor(pool, kernel_id);
    if (!d) { throw std::invalid_argument("launch_linear_pool_candidate: unknown kernel_id"); }
    const auto eff_pol = detail::effective_policy_for_weight(w.qtype, policy, w.input_scale);
    if (!common::policy_allows_path(eff_pol, d->act_path)) {
        throw std::invalid_argument("launch_linear_pool_candidate: policy disallows kernel act_path");
    }
    detail::launch_engine_kernel(
        cfg, *d, split_k, raster, static_cast<const __nv_bfloat16*>(x.data), prequantized_packet, w,
        static_cast<__nv_bfloat16*>(out.data), false, common::LinearSplitPlan{},
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr,
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr,
        epilogue.residual ? epilogue.residual->ne[0] : 0, x.ne[1], workspace, exec);
}

} // namespace ninfer::ops::sm12x
