#pragma once

#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "shared/cuda/primitives/packet_encoding.h"
#include "common/moe/operands.h"
#include "common/moe/planner.h"
#include "shared/sm12x/moe/bf16/launch.h"
#include "shared/sm12x/moe/nvfp4/launch.h"
#include "shared/sm12x/moe/fp8/launch.h"
#include "shared/sm12x/moe/groupwise_int/launch.h"
#include "shared/sm12x/moe/exl3/launch.h"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/moe/core/grouping.cuh"
#include "shared/sm12x/moe/routing/selection.h"
#include "shared/sm12x/moe/sm12x_dispatch.h"

#include <cuda_bf16.h>
#include <memory>
#include <vector>
#include <stdexcept>

namespace ninfer::ops {
namespace sm12x::moe {
void launch_shared_tma(const __nv_bfloat16* x, int tokens, const MoeFfnSpec& spec,
                       const SharedExpertWeights& weights, DeviceValidity validity,
                       __nv_bfloat16* out, WorkspaceArena& ws, int dev, cudaStream_t stream,
                       Fp8RowSharedEpilogue join);
} // namespace sm12x::moe

namespace {

using sm12x::moe::Bf16MoeScratch;
using sm12x::moe::Exl3MoeScratch;
using sm12x::moe::GroupedRoutingBuffers;
using sm12x::moe::Fp8MoeScratch;
using sm12x::moe::IntMoeScratch;
using sm12x::moe::Nvfp4MoeScratch;

struct PreQuantizedInput {
    std::uint32_t kind        = 0;
    const std::uint8_t* codes = nullptr;
    const void* scales        = nullptr;
    std::int32_t scale_stride      = 0;
    std::int32_t scale_tile_tokens = 0;
    std::int32_t fp8_group_k       = 0;
    float nvfp4_divisor            = 1.0F;
};

[[nodiscard]] inline int choose_grouped_tile_n(std::int32_t tokens, std::int32_t top_k,
                                               std::int32_t experts,
                                               bool compact_sm = false) noexcept {
    const std::int64_t avg =
        (static_cast<std::int64_t>(tokens) * top_k) / std::max<std::int64_t>(experts, 1);
    if (avg >= (compact_sm ? 32 : 48)) { return 128; }
    if (avg >= 16) { return 64; }
    if (avg >= 4) { return 32; }
    if (avg >= 1) { return 16; }
    return 8;
}

GroupedRoutingBuffers alloc_grouping_buffers(WorkspaceArena& ws, std::int32_t tokens,
                                             std::int32_t experts, std::int32_t top_k) {
    const auto A        = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    const auto max_jobs = (A / 8) + static_cast<std::size_t>(experts) + 32;
    GroupedRoutingBuffers g{};
    g.counts         = reinterpret_cast<std::int32_t*>(ws.alloc_bytes((experts + 1) * sizeof(std::int32_t)).data);
    g.offsets        = reinterpret_cast<std::int32_t*>(ws.alloc_bytes((experts + 1) * sizeof(std::int32_t)).data);
    g.cursors        = reinterpret_cast<std::int32_t*>(ws.alloc_bytes((experts + 1) * sizeof(std::int32_t)).data);
    g.sorted_assign  = reinterpret_cast<std::int32_t*>(ws.alloc_bytes(A * sizeof(std::int32_t)).data);
    g.sorted_tokens  = reinterpret_cast<std::int32_t*>(ws.alloc_bytes(A * sizeof(std::int32_t)).data);
    g.sorted_weights = reinterpret_cast<float*>(ws.alloc_bytes(A * sizeof(float)).data);
    g.job_experts    = reinterpret_cast<std::int32_t*>(ws.alloc_bytes(max_jobs * sizeof(std::int32_t)).data);
    g.job_starts     = reinterpret_cast<std::int32_t*>(ws.alloc_bytes(max_jobs * sizeof(std::int32_t)).data);
    g.job_counts     = reinterpret_cast<std::int32_t*>(ws.alloc_bytes(max_jobs * sizeof(std::int32_t)).data);
    g.meta           = reinterpret_cast<std::int32_t*>(ws.alloc_bytes(32 * sizeof(std::int32_t)).data);
    return g;
}

constexpr std::int32_t kConcurrentSharedMaxTokens = 256;

struct SharedJoinGuard {
    cudaStream_t main_stream = nullptr;
    cudaEvent_t join_event   = nullptr;
    bool joined              = true;

    [[nodiscard]] cudaEvent_t event() const noexcept { return joined ? nullptr : join_event; }

    void mark_joined() noexcept { joined = true; }

    void join() {
        if (!joined && join_event != nullptr) {
            joined = true;
            CUDA_CHECK(cudaStreamWaitEvent(main_stream, join_event, 0));
        }
    }

    ~SharedJoinGuard() noexcept {
        if (!joined && join_event != nullptr) {
            (void)cudaStreamWaitEvent(main_stream, join_event, 0);
        }
    }
};

bool can_fuse_int_q8_shared(const RoutedMoeSpec& spec, const SharedExpertSpec& shared_spec,
                            const SharedExpertTerm& shared, const __nv_bfloat16* x_bf16,
                            std::int32_t tokens, ExpertSubsetKind subset_kind) noexcept {
    const auto& pol = sm12x::moe::target_moe_policy();
    return (subset_kind != ExpertSubsetKind::None) && (shared.kind != SharedExpertKind::None) &&
           (x_bf16 != nullptr) && (tokens <= pol.int_small_t_limit) &&
           common::is_moe_int_qtype(spec.ffn.gate_up_qtype) &&
           common::is_moe_int_qtype(spec.ffn.down_qtype) &&
           (shared_spec.ffn.gate_up_qtype == QType::Q8_G32_FP16) &&
           (shared_spec.ffn.down_qtype == QType::Q8_G32_FP16) &&
           (shared_spec.ffn.intermediate == spec.ffn.intermediate) &&
           (shared_spec.ffn.activation == spec.ffn.activation);
}

bool use_mxfp8_shared(const MoeFfnSpec& ffn) {
    return ffn.gate_up_qtype == QType::MXFP8 && ffn.down_qtype == QType::MXFP8 &&
           ffn.gate_up_policy == ActivationPolicy::AllowA8 &&
           ffn.down_policy == ActivationPolicy::AllowA8 && ffn.hidden % 128 == 0 &&
           ffn.intermediate % 128 == 0 &&
           (ffn.activation.kind == MoeActivationKind::ClampedSwiGlu ||
            ffn.activation.kind == MoeActivationKind::SwiGlu);
}

bool use_fp8_block_shared(const MoeFfnSpec& ffn) {
    return common::is_moe_fp8_non_mx_qtype(ffn.gate_up_qtype) &&
           common::is_moe_fp8_non_mx_qtype(ffn.down_qtype) &&
           ffn.gate_up_layout == QuantLayout::BlockScaleM128K128 &&
           ffn.down_layout == QuantLayout::BlockScaleM128K128 && common::moe_requires_a16(ffn) &&
           ffn.hidden % 128 == 0 && ffn.intermediate % 128 == 0 &&
           (ffn.activation.kind == MoeActivationKind::ClampedSwiGlu ||
            ffn.activation.kind == MoeActivationKind::SwiGlu);
}

bool use_shared_down_join(const MoeFfnSpec& ffn, int tokens, sm12x::moe::DeviceValidity valid,
                          bool routed_force_a16 = false) {
    if (use_fp8_block_shared(ffn)) {
        const auto& pol = sm12x::moe::target_moe_policy();
        return pol.compact_sm_schedule || routed_force_a16;
    }
    if (use_mxfp8_shared(ffn)) { return tokens > 8; }
    return tokens > 96 && !valid.active_limit && !valid.valid_columns &&
           ffn.gate_up_qtype == QType::Q8_G32_FP16 && ffn.down_qtype == QType::Q8_G32_FP16 &&
           ffn.hidden % 128 == 0 && ffn.intermediate % 128 == 0 &&
           ffn.activation.kind == MoeActivationKind::ClampedSwiGlu;
}

bool grouped_nvfp4_a16(const MoeFfnSpec& ffn, int tokens) {
    return tokens > 1 && ffn.activation.kind == MoeActivationKind::ClampedSwiGlu &&
           ffn.hidden % 128 == 0 && ffn.intermediate % 128 == 0 &&
           (ffn.gate_up_layout == QuantLayout::Csf32) == (ffn.down_layout == QuantLayout::Csf32);
}

bool routed_produces_fp32_sum(const RoutedMoeSpec& spec, const ExpertActivationCalibration& cal,
                              const __nv_bfloat16* x_bf16, std::int32_t tokens,
                              const PreQuantizedInput& preq = {}) noexcept {
    const auto& pol         = sm12x::moe::target_moe_policy();
    const bool force_a16    = common::moe_requires_a16(spec.ffn);
    const bool atomic_sched = tokens >= pol.atomic_t_thresh || pol.compact_sm_schedule;
    if (common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_nvfp4_qtype(spec.ffn.down_qtype)) {
        const bool per_assignment = sm12x::moe::per_assignment_input(cal);
        const bool has_preq_a4 =
            (preq.kind == cuda_detail::kPktTagNvfp4RowMajor && preq.codes && preq.scales);
        const bool use_a16 =
            (x_bf16 != nullptr) &&
            (force_a16 || (!per_assignment && !has_preq_a4 && tokens <= pol.nvfp4_small_t_limit));
        return use_a16 ? grouped_nvfp4_a16(spec.ffn, tokens) : atomic_sched;
    }
    if ((common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) &&
         common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype)) ||
        (spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8)) {
        const bool is_mx = (spec.ffn.gate_up_qtype == QType::MXFP8);
        const bool has_preq_a8 =
            (preq.codes != nullptr && preq.scales != nullptr) &&
            (is_mx ? (preq.kind == common::kPktTagMxfp8A8)
                   : (preq.kind == common::kPktTagFp8BlockA8 ||
                      preq.kind == common::kPktTagFp8RowA8));
        const int eff_fp8_limit =
            is_mx ? std::min(pol.fp8_small_t_limit, 2) : pol.fp8_small_t_limit;
        const bool use_direct_a16 =
            (x_bf16 != nullptr) && (force_a16 || (!has_preq_a8 && tokens <= eff_fp8_limit));
        return !use_direct_a16 && atomic_sched;
    }
    if (sm12x::moe::is_exl3_qtype(spec.ffn.gate_up_qtype) &&
        sm12x::moe::is_exl3_qtype(spec.ffn.down_qtype)) {
        // When full routed_sum exceeds L2/3, EXL3 uses L2-pinned windowed down+finalize
        // (eliminating DRAM routed_sum zero + atomic RMW traffic), which is strictly faster than
        // deferring shared_down over a DRAM-resident full routed_sum.
        return (tokens > 8) &&
               !sm12x::moe::exl3_uses_l2_win_down(tokens, spec.ffn.hidden, pol.hw.l2_bytes, false);
    }
    return false;
}

void eval_shared_expert_body(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                             const SharedExpertSpec& spec, const SharedExpertTerm& term,
                             sm12x::moe::DeviceValidity validity, __nv_bfloat16* shared_out,
                             WorkspaceArena& ws, int device_id, cudaStream_t stream) {
    if (spec.ffn.gate_up_qtype == QType::BF16 && spec.ffn.down_qtype == QType::BF16) {
        auto* mid = reinterpret_cast<__nv_bfloat16*>(
            ws.alloc_bytes(static_cast<std::size_t>(tokens) * spec.ffn.intermediate *
                           sizeof(std::uint16_t))
                .data);
        sm12x::moe::launch_bf16_shared_expert(x_bf16, tokens, spec.ffn, term.weights, validity, mid,
                                              shared_out, stream);
        return;
    }
    if (common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) && common::is_moe_nvfp4_qtype(spec.ffn.down_qtype)) {
        const auto& pol     = sm12x::moe::target_moe_policy();
        const std::size_t T = static_cast<std::size_t>(tokens);
        const std::size_t H = static_cast<std::size_t>(spec.ffn.hidden);
        const std::size_t I = static_cast<std::size_t>(spec.ffn.intermediate);
        const int sh_small_lim = common::moe_requires_a16(spec.ffn)
                                     ? tokens
                                     : std::max(pol.nvfp4_small_t_limit, 8);
        if (tokens <= sh_small_lim) {
            auto* mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(T * I * sizeof(float)).data);
            sm12x::moe::launch_nvfp4_shared_expert(
                x_bf16, tokens, spec.ffn, term.weights, validity, mid_fp32, nullptr, nullptr,
                nullptr, nullptr, shared_out, sh_small_lim, stream);
        } else {
            const std::size_t in_ss  = ((H >> 4) + 7U) & ~7U;
            const std::size_t mid_ss = ((I >> 4) + 7U) & ~7U;
            auto* in_codes  = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * (H >> 1)).data);
            auto* in_scales = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * in_ss).data);
            auto* mid_codes = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * (I >> 1)).data);
            auto* mid_scales = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * mid_ss).data);
            sm12x::moe::launch_nvfp4_shared_expert(
                x_bf16, tokens, spec.ffn, term.weights, validity, nullptr, in_codes, in_scales,
                mid_codes, mid_scales, shared_out,
                pol.nvfp4_small_t_limit, stream);
        }
        return;
    }
    if ((common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) && common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype)) ||
        (spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8)) {
        const auto& pol     = sm12x::moe::target_moe_policy();
        const std::size_t T = static_cast<std::size_t>(tokens);
        const std::size_t H = static_cast<std::size_t>(spec.ffn.hidden);
        const std::size_t I = static_cast<std::size_t>(spec.ffn.intermediate);
        const bool is_mx    = (spec.ffn.gate_up_qtype == QType::MXFP8);
        const bool is_row   = (spec.ffn.gate_up_qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                               spec.ffn.down_qtype == QType::FP8_E4M3FN_ROW_BF16);
        if (use_mxfp8_shared(spec.ffn)) {
            sm12x::moe::launch_shared_tma(x_bf16, tokens, spec.ffn, term.weights, validity,
                                          shared_out, ws, device_id, stream, {});
            return;
        }
        const int sh_fp8_lim = is_row ? 4 : pol.fp8_small_t_limit;
        if (use_fp8_block_shared(spec.ffn) && (pol.compact_sm_schedule || tokens > 8)) {
            sm12x::moe::launch_fp8_shared_block_a16(x_bf16, tokens, spec.ffn, term.weights, validity,
                                                    shared_out, ws, device_id, stream, {});
            return;
        }
        if (common::moe_requires_a16(spec.ffn) || tokens <= sh_fp8_lim) {
            auto* mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(T * I * sizeof(float)).data);
            sm12x::moe::launch_fp8_shared_expert(x_bf16, tokens, spec.ffn, term.weights, validity,
                                                 mid_fp32, nullptr, nullptr, nullptr, nullptr,
                                                 shared_out, sh_fp8_lim, device_id, stream);
        } else {
            auto* in_codes = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * H).data);
            void* in_scales = ws.alloc_bytes(
                is_mx ? (T * (H >> 5)) : (T * (H >> 6) * sizeof(float))).data;
            auto* mid_codes = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * I).data);
            void* mid_scales = ws.alloc_bytes(
                is_mx ? (T * (I >> 5)) : (T * (I >> 6) * sizeof(float))).data;
            sm12x::moe::launch_fp8_shared_expert(x_bf16, tokens, spec.ffn, term.weights, validity,
                                                 nullptr, in_codes, in_scales, mid_codes,
                                                 mid_scales, shared_out, sh_fp8_lim,
                                                 device_id, stream);
        }
        return;
    }
    if (common::is_moe_int_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_int_qtype(spec.ffn.down_qtype)) {
        const auto& pol     = sm12x::moe::target_moe_policy();
        const std::size_t T = static_cast<std::size_t>(tokens);
        const std::size_t I = static_cast<std::size_t>(spec.ffn.intermediate);
        if (tokens > 2 && tokens <= 16 && pol.compact_sm_schedule &&
            spec.ffn.gate_up_qtype == QType::Q8_G32_FP16 &&
            spec.ffn.down_qtype == QType::Q8_G32_FP16 &&
            spec.ffn.activation.kind == MoeActivationKind::ClampedSwiGlu &&
            spec.ffn.hidden % 512 == 0 && I % 512 == 0 && !validity.active_limit &&
            !validity.valid_columns) {
            sm12x::moe::launch_shared_tma(x_bf16, tokens, spec.ffn, term.weights, validity,
                                          shared_out, ws, device_id, stream, {});
            return;
        }
        if (tokens <= pol.int_small_t_limit) {
            auto* mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(T * I * sizeof(float)).data);
            sm12x::moe::launch_int_shared_expert(x_bf16, tokens, spec.ffn, term.weights, validity,
                                                 mid_fp32, nullptr, shared_out,
                                                 pol.int_small_t_limit, stream);
        } else {
            auto* mid_bf16 = reinterpret_cast<__nv_bfloat16*>(
                ws.alloc_bytes(T * I * sizeof(std::uint16_t)).data);
            sm12x::moe::launch_int_shared_expert(x_bf16, tokens, spec.ffn, term.weights, validity,
                                                 nullptr, mid_bf16, shared_out,
                                                 pol.int_small_t_limit, stream);
        }
        return;
    }
    throw std::runtime_error("routed_moe: unsupported shared expert weight format");
}

const __nv_bfloat16* eval_shared_expert_if_present(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                                                   const SharedExpertSpec& spec,
                                                   const SharedExpertTerm& term,
                                                   sm12x::moe::DeviceValidity validity,
                                                   WorkspaceArena& ws,
                                                   const ExecutionView& exec) {
    if (term.kind == SharedExpertKind::None) { return nullptr; }
    auto* shared_out = reinterpret_cast<__nv_bfloat16*>(
        ws.alloc_bytes(static_cast<std::size_t>(tokens) * spec.ffn.hidden * sizeof(std::uint16_t))
            .data);
    // Reclaim shared-expert intermediate scratch before routed stage starts.
    auto tmp_scope = ws.scope();
    eval_shared_expert_body(x_bf16, tokens, spec, term, validity, shared_out, ws, exec.device_id(),
                            cuda_stream_of(exec));
    return shared_out;
}

const __nv_bfloat16* launch_shared_expert_concurrent(const __nv_bfloat16* x_bf16,
                                                     std::int32_t tokens,
                                                     const SharedExpertSpec& spec,
                                                     const SharedExpertTerm& term,
                                                     sm12x::moe::DeviceValidity validity,
                                                     WorkspaceArena& ws,
                                                     const ExecutionView& exec,
                                                     SharedJoinGuard& guard) {
    if (term.kind == SharedExpertKind::None) { return nullptr; }
    auto* shared_out = reinterpret_cast<__nv_bfloat16*>(
        ws.alloc_bytes(static_cast<std::size_t>(tokens) * spec.ffn.hidden * sizeof(std::uint16_t))
            .data);
    const auto main_s = cuda_stream_of(exec);
    const auto aux_s  = static_cast<cudaStream_t>(exec.aux_stream());
    const auto fork   = static_cast<cudaEvent_t>(exec.aux_fork_event());
    const auto join   = static_cast<cudaEvent_t>(exec.aux_join_event());
    if (!aux_s || !fork || !join) {
        guard.joined = true;
        eval_shared_expert_body(x_bf16, tokens, spec, term, validity, shared_out, ws,
                                exec.device_id(), main_s);
        return shared_out;
    }
    CUDA_CHECK(cudaEventRecord(fork, main_s));
    CUDA_CHECK(cudaStreamWaitEvent(aux_s, fork, 0));
    guard.main_stream = main_s;
    guard.join_event  = join;
    guard.joined      = false;
    try {
        eval_shared_expert_body(x_bf16, tokens, spec, term, validity, shared_out, ws,
                                exec.device_id(), aux_s);
    } catch (...) {
        (void)cudaEventRecord(join, aux_s);
        throw;
    }
    CUDA_CHECK(cudaEventRecord(join, aux_s));
    return shared_out;
}

void dispatch_routed_moe_core(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                              const std::int32_t* route_ids, const float* route_weights,
                              ExpertSubset subset, const SharedExpertSpec& shared_spec,
                              const SharedExpertTerm& shared, MoeEpilogue epilogue, Tensor& out,
                              WorkspaceArena& ws, const ExecutionView& exec,
                              const MoeExecOptions& opts, PreQuantizedInput preq = {},
                              bool wait_route_pdl = false,
                              const __nv_bfloat16* prelaunched_shared_out = nullptr,
                              SharedJoinGuard* prelaunched_shared_guard = nullptr) {
    const bool force_a16 = common::moe_requires_a16(spec.ffn);
    if (force_a16 && subset.kind != ExpertSubsetKind::None &&
        (common::is_moe_fp8_family_qtype(spec.ffn.gate_up_qtype) ||
         common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype)) &&
        (!x_bf16 || tokens > 65535)) {
        // Direct gate-up uses grid.z and the grouped finalizer uses grid.y.
        throw std::invalid_argument("routed_moe: A16 requires BF16 input and at most 65535 tokens");
    }
    const auto& pol     = sm12x::moe::target_moe_policy();
    const auto validity = sm12x::moe::make_device_validity(opts);
    const auto dsubset  = sm12x::moe::make_device_subset(subset, opts.global_token_offset, spec.experts);
    const bool fuse_int_q8_shared =
        can_fuse_int_q8_shared(spec, shared_spec, shared, x_bf16, tokens, subset.kind);
    SharedJoinGuard local_shared_guard{};
    SharedJoinGuard* active_shared_guard = prelaunched_shared_guard;
    const __nv_bfloat16* shared_out      = prelaunched_shared_out;
    const bool is_nvfp4_pair = common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) &&
                               common::is_moe_nvfp4_qtype(spec.ffn.down_qtype);
    // Delay shared down until a complete FP32 sum is available. The sum
    // outlives the packed routing arena, which is reused for the shared FFN.
    const bool atomic_schedule = tokens >= pol.atomic_t_thresh || pol.compact_sm_schedule;
    const bool fp8_pair        = common::is_moe_fp8_family_qtype(spec.ffn.gate_up_qtype) &&
                          common::is_moe_fp8_family_qtype(spec.ffn.down_qtype);
    const bool defer_shared_down =
        !shared_out && shared.kind != SharedExpertKind::None &&
        subset.kind != ExpertSubsetKind::None && x_bf16 && out.dtype == DType::BF16 &&
        use_shared_down_join(shared_spec.ffn, tokens, validity, force_a16) &&
        routed_produces_fp32_sum(spec, experts.calibration, x_bf16, tokens, preq);
    const bool defer_fused_fp8_shared =
        (shared_out == nullptr) && !fuse_int_q8_shared && (shared.kind != SharedExpertKind::None) &&
        (subset.kind != ExpertSubsetKind::None) && is_nvfp4_pair && !force_a16 &&
        (tokens > kConcurrentSharedMaxTokens) && (tokens >= pol.atomic_t_thresh) &&
        (out.dtype == DType::BF16) && (x_bf16 != nullptr) &&
        !common::moe_requires_a16(shared_spec.ffn) &&
        sm12x::moe::can_use_fp8_row_shared_tma(shared_spec.ffn, shared.weights);
    if (shared_out == nullptr && !fuse_int_q8_shared && !defer_fused_fp8_shared && !defer_shared_down &&
        shared.kind != SharedExpertKind::None) {
        wait_route_pdl = false;
        const bool is_exl3_pair = sm12x::moe::is_exl3_qtype(spec.ffn.gate_up_qtype) &&
                                  sm12x::moe::is_exl3_qtype(spec.ffn.down_qtype);
        if (subset.kind != ExpertSubsetKind::None && x_bf16 &&
            ((is_nvfp4_pair && tokens <= kConcurrentSharedMaxTokens) ||
             (is_exl3_pair && tokens <= kConcurrentSharedMaxTokens) ||
             (fp8_pair && tokens <= 16 && shared_spec.ffn.gate_up_qtype == QType::Q8_G32_FP16))) {
            shared_out = launch_shared_expert_concurrent(x_bf16, tokens, shared_spec, shared,
                                                         validity, ws, exec, local_shared_guard);
            active_shared_guard = &local_shared_guard;
        } else {
            shared_out = eval_shared_expert_if_present(x_bf16, tokens, shared_spec, shared,
                                                       validity, ws, exec);
        }
    }
    const float* shared_coeff =
        (shared.kind == SharedExpertKind::Scaled)
            ? static_cast<const float*>(shared.coefficients.data)
            : nullptr;
    const void* res_ptr = opts.aux_residual ? opts.aux_residual->data : nullptr;
    auto join_shared_down = [&](float* sum) {
        auto scope = ws.scope();
        const sm12x::moe::Fp8RowSharedEpilogue join{
            sum, shared_coeff, static_cast<const __nv_bfloat16*>(res_ptr),
            epilogue == MoeEpilogue::AddResidual};
        if (use_fp8_block_shared(shared_spec.ffn)) {
            sm12x::moe::launch_fp8_shared_block_a16(
                x_bf16, tokens, shared_spec.ffn, shared.weights, validity,
                static_cast<__nv_bfloat16*>(out.data), ws, exec.device_id(), cuda_stream_of(exec),
                join);
        } else {
            sm12x::moe::launch_shared_tma(
                x_bf16, tokens, shared_spec.ffn, shared.weights, validity,
                static_cast<__nv_bfloat16*>(out.data), ws, exec.device_id(), cuda_stream_of(exec),
                join);
        }
    };

    if (subset.kind == ExpertSubsetKind::None) {
        if (active_shared_guard) { active_shared_guard->join(); }
        sm12x::moe::launch_epilogue_only(shared_out, shared_coeff, res_ptr, out.data, out.dtype,
                                         epilogue, validity, spec.ffn.hidden, tokens,
                                         cuda_stream_of(exec));
        return;
    }

    if (spec.ffn.gate_up_qtype == QType::BF16 && spec.ffn.down_qtype == QType::BF16) {
        if (active_shared_guard) { active_shared_guard->join(); }
        const auto A = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(spec.top_k);
        Bf16MoeScratch sc{};
        sc.mid_bf16 = reinterpret_cast<__nv_bfloat16*>(
            ws.alloc_bytes(A * static_cast<std::size_t>(spec.ffn.intermediate) *
                           sizeof(std::uint16_t))
                .data);
        const bool use_atomic = (tokens >= pol.atomic_t_thresh && tokens > pol.bf16_small_t_limit);
        if (use_atomic) {
            sc.routed_sum = reinterpret_cast<float*>(
                ws.alloc_bytes(static_cast<std::size_t>(tokens) * spec.ffn.hidden * sizeof(float))
                    .data);
        } else {
            sc.contributions = reinterpret_cast<float*>(
                ws.alloc_bytes(A * static_cast<std::size_t>(spec.ffn.hidden) * sizeof(float)).data);
        }
        if (tokens > pol.bf16_small_t_limit) {
            sc.grp = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
        }
        const int tile_n =
            (tokens >= pol.large_t_thresh) ? pol.grouped_tile_n_large : pol.grouped_tile_n_medium;
        sm12x::moe::launch_bf16_routed_moe(
            x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
            opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue, sc,
            exec.multiprocessor_count(), pol.bf16_small_t_limit, pol.atomic_t_thresh, tile_n,
            cuda_stream_of(exec));
        return;
    }

    if (common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) && common::is_moe_nvfp4_qtype(spec.ffn.down_qtype)) {
        const auto A = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(spec.top_k);
        const bool per_assignment = sm12x::moe::per_assignment_input(experts.calibration);
        const bool has_preq_a4 =
            (preq.kind == cuda_detail::kPktTagNvfp4RowMajor && preq.codes && preq.scales);
        const bool use_a16 =
            (x_bf16 != nullptr) &&
            (force_a16 || (!per_assignment && !has_preq_a4 && tokens <= pol.nvfp4_small_t_limit));

        if (use_a16) {
            const auto mid_bytes = A * spec.ffn.intermediate * sizeof(float);
            if (grouped_nvfp4_a16(spec.ffn, tokens)) {
                auto* sum = reinterpret_cast<float*>(ws.alloc_bytes(
                    static_cast<std::size_t>(tokens) * spec.ffn.hidden * sizeof(float)).data);
                {
                    auto scope = ws.scope();
                    auto* mid  = reinterpret_cast<float*>(ws.alloc_bytes(mid_bytes).data);
                    auto grp   = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
                    sm12x::moe::launch_nvfp4_grouped_a16(
                        x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset,
                        validity, opts.hit_counter, grp, mid, sum, exec.multiprocessor_count(),
                        exec.device_id(), cuda_stream_of(exec), wait_route_pdl);
                }
                if (defer_shared_down) { return join_shared_down(sum); }
                if (active_shared_guard) { active_shared_guard->join(); }
                sm12x::moe::launch_finalize_routed_sum(
                    sum, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue, validity,
                    spec.ffn.hidden, tokens, cuda_stream_of(exec));
                return;
            }
            auto* mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(mid_bytes).data);
            sm12x::moe::launch_nvfp4_direct_decode(
                x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
                opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue,
                mid_fp32, pol.enable_decode_pdl, pol.compact_sm_schedule, cuda_stream_of(exec),
                wait_route_pdl, active_shared_guard ? active_shared_guard->event() : nullptr);
            if (active_shared_guard) { active_shared_guard->mark_joined(); }
            return;
        }

        Nvfp4MoeScratch sc{};
        const std::size_t H = static_cast<std::size_t>(spec.ffn.hidden);
        const std::size_t I = static_cast<std::size_t>(spec.ffn.intermediate);
        const bool use_atomic = atomic_schedule;
        if (use_atomic) {
            sc.routed_sum = reinterpret_cast<float*>(
                ws.alloc_bytes(static_cast<std::size_t>(tokens) * H * sizeof(float)).data);
        }
        const bool fuse_dual_quant = defer_fused_fp8_shared && !per_assignment && !has_preq_a4 &&
                                     (H >= 512U) && (H <= 4096U) && ((H % 512U) == 0U) &&
                                     (shared_spec.ffn.hidden == spec.ffn.hidden);
        std::uint8_t* sh_mid_codes = nullptr;
        float* sh_mid_scales       = nullptr;
        if (fuse_dual_quant) {
            const std::size_t T  = static_cast<std::size_t>(tokens);
            const std::size_t sI = static_cast<std::size_t>(shared_spec.ffn.intermediate);
            sh_mid_codes         = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * sI).data);
            sh_mid_scales =
                reinterpret_cast<float*>(ws.alloc_bytes(T * (sI >> 6) * sizeof(float)).data);
        }
        {
            auto routed_scope = ws.scope();
            sc.grp            = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
            std::int32_t dual_in_ss = 0;
            // Per-expert calibration bypasses the ordinary input codes.
            // Reuse their budget for the inverse permutation when enough
            // independent token blocks are available to fill the SMs.
            if (per_assignment && tokens >= exec.multiprocessor_count() &&
                spec.top_k <= spec.ffn.hidden / 8) {
                sc.grp.assign_to_packed = reinterpret_cast<std::int32_t*>(
                    ws.alloc_bytes(A * sizeof(std::int32_t)).data);
            }
            if (!per_assignment && !has_preq_a4) {
                const std::size_t in_ss = ((H >> 4) + 7U) & ~7U;
                dual_in_ss              = static_cast<std::int32_t>(in_ss);
                sc.in_codes             = reinterpret_cast<std::uint8_t*>(
                    ws.alloc_bytes(static_cast<std::size_t>(tokens) * (H >> 1)).data);
                sc.in_scales = reinterpret_cast<std::uint8_t*>(
                    ws.alloc_bytes(static_cast<std::size_t>(tokens) * in_ss).data);
            }
            if (fuse_dual_quant) {
                auto pre_sh_scope    = ws.scope();
                const std::size_t T  = static_cast<std::size_t>(tokens);
                auto* sh_in_codes    = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * H).data);
                auto* sh_in_scales   = reinterpret_cast<float*>(ws.alloc_bytes(T * sizeof(float)).data);
                sm12x::moe::launch_nvfp4_quantize_input(
                    x_bf16, tokens, spec.ffn.hidden, 0.0F, experts.calibration, validity,
                    sc.in_codes, sc.in_scales, dual_in_ss, sc.routed_sum, cuda_stream_of(exec),
                    false, sh_in_codes, sh_in_scales);
                // Consume L2-hot shared FP8 activations before routed experts stream through L2.
                (void)sm12x::moe::launch_fp8_row_shared_tma_gate_up(
                    x_bf16, tokens, shared_spec.ffn, shared.weights, validity, sh_in_codes,
                    sh_in_scales, sh_mid_codes, sh_mid_scales, exec.device_id(),
                    cuda_stream_of(exec), /*input_prequantized=*/true);
            }
            const std::size_t mid_ss = ((I >> 4) + 15U) & ~15U;
            sc.mid_codes             = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * (I >> 1)).data);
            sc.mid_scales            = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * mid_ss).data);
            if (per_assignment ||
                sm12x::moe::select_nvfp4_tma_cols(spec, experts.bank,
                                                   has_preq_a4 ? preq.scale_tile_tokens : 0, tokens,
                                                   use_atomic, pol.nvfp4_tma_min_avg_load,
                                                   pol.compact_sm_schedule) > 0) {
                const std::size_t g_ss = common::nvfp4_sorted_scale_stride(H);
                sc.gathered_codes =
                    reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * (H >> 1)).data);
                sc.gathered_scales =
                    reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * g_ss).data);
            }
            if (!use_atomic) {
                sc.contributions = reinterpret_cast<float*>(ws.alloc_bytes(A * H * sizeof(float)).data);
            }
            const int tile_n =
                choose_grouped_tile_n(tokens, spec.top_k, spec.experts, pol.compact_sm_schedule);
            const std::uint8_t* preq_c =
                has_preq_a4 ? preq.codes : (fuse_dual_quant ? sc.in_codes : nullptr);
            const std::uint8_t* preq_s =
                has_preq_a4 ? static_cast<const std::uint8_t*>(preq.scales)
                            : (fuse_dual_quant ? sc.in_scales : nullptr);
            const std::int32_t preq_ss =
                has_preq_a4 ? preq.scale_stride : (fuse_dual_quant ? dual_in_ss : 0);
            const std::int32_t preq_tt = has_preq_a4 ? preq.scale_tile_tokens : 0;
            const float preq_div       = has_preq_a4 ? preq.nvfp4_divisor : 0.0F;
            sm12x::moe::launch_nvfp4_grouped_mma(
                x_bf16, preq_c, preq_s, preq_ss, preq_tt, preq_div, tokens, spec, experts,
                route_ids, route_weights, dsubset, validity, opts.hit_counter, shared_out,
                shared_coeff, res_ptr, out.data, out.dtype, epilogue, sc,
                exec.multiprocessor_count(), pol.hw.l2_bytes, pol.grouped_waves_per_sm,
                pol.nvfp4_tma_min_avg_load, pol.compact_sm_schedule, tile_n, use_atomic,
                exec.device_id(), cuda_stream_of(exec),
                active_shared_guard ? active_shared_guard->event() : nullptr,
                wait_route_pdl && !fuse_dual_quant, defer_fused_fp8_shared || defer_shared_down,
                fuse_dual_quant);
            if (active_shared_guard) { active_shared_guard->mark_joined(); }
        }
        if (defer_shared_down) { return join_shared_down(sc.routed_sum); }
        if (defer_fused_fp8_shared) {
            const sm12x::moe::Fp8RowSharedEpilogue sh_ep{
                .routed_sum   = sc.routed_sum,
                .shared_coeff = shared_coeff,
                .residual     = static_cast<const __nv_bfloat16*>(res_ptr),
                .add_residual = (epilogue == MoeEpilogue::AddResidual),
            };
            if (fuse_dual_quant) {
                (void)sm12x::moe::launch_fp8_row_shared_tma_down(
                    tokens, shared_spec.ffn, shared.weights, validity, sh_mid_codes, sh_mid_scales,
                    static_cast<__nv_bfloat16*>(out.data), exec.device_id(), cuda_stream_of(exec),
                    sh_ep);
            } else {
                auto sh_scope        = ws.scope();
                const std::size_t T  = static_cast<std::size_t>(tokens);
                const std::size_t sH = static_cast<std::size_t>(shared_spec.ffn.hidden);
                const std::size_t sI = static_cast<std::size_t>(shared_spec.ffn.intermediate);
                auto* in_codes       = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * sH).data);
                auto* in_scales      = reinterpret_cast<float*>(ws.alloc_bytes(T * sizeof(float)).data);
                auto* mid_codes      = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * sI).data);
                auto* mid_scales =
                    reinterpret_cast<float*>(ws.alloc_bytes(T * (sI >> 6) * sizeof(float)).data);
                (void)sm12x::moe::launch_fp8_row_shared_tma(
                    x_bf16, tokens, shared_spec.ffn, shared.weights, validity, in_codes, in_scales,
                    mid_codes, mid_scales, static_cast<__nv_bfloat16*>(out.data), exec.device_id(),
                    cuda_stream_of(exec), sh_ep);
            }
        }
        return;
    }

    if ((common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) && common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype)) ||
        (spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8)) {
        // The shared scratch remains live until the first epilogue consuming it.
        const auto shared_ready = active_shared_guard ? active_shared_guard->event() : nullptr;
        const auto A     = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(spec.top_k);
        const bool is_mx = (spec.ffn.gate_up_qtype == QType::MXFP8);
        const bool has_preq_a8 =
            (preq.codes != nullptr && preq.scales != nullptr) &&
            (is_mx ? (preq.kind == common::kPktTagMxfp8A8)
                   : (preq.kind == common::kPktTagFp8BlockA8 || preq.kind == common::kPktTagFp8RowA8));
        const int eff_fp8_limit = is_mx ? std::min(pol.fp8_small_t_limit, 2) : pol.fp8_small_t_limit;
        const bool use_direct_a16 =
            (x_bf16 != nullptr) &&
            (force_a16 || (!has_preq_a8 && tokens <= eff_fp8_limit));

        if (use_direct_a16) {
            auto* mid_fp32 = reinterpret_cast<float*>(
                ws.alloc_bytes(A * static_cast<std::size_t>(spec.ffn.intermediate) * sizeof(float))
                    .data);
            sm12x::moe::launch_fp8_direct_decode(
                x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
                opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue,
                mid_fp32, pol.enable_decode_pdl, pol.compact_sm_schedule ? exec.multiprocessor_count() : 0,
                shared_ready, cuda_stream_of(exec));
            if (active_shared_guard) { active_shared_guard->mark_joined(); }
            return;
        }

        Fp8MoeScratch sc{};
        const std::size_t H = static_cast<std::size_t>(spec.ffn.hidden);
        const std::size_t I = static_cast<std::size_t>(spec.ffn.intermediate);
        const bool use_atomic = atomic_schedule;
        if (use_atomic) {
            sc.routed_sum = reinterpret_cast<float*>(
                ws.alloc_bytes(static_cast<std::size_t>(tokens) * H * sizeof(float)).data);
        } else {
            sc.contributions = reinterpret_cast<float*>(ws.alloc_bytes(A * H * sizeof(float)).data);
        }
        {
            auto scope = ws.scope();
            sc.grp = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
            if (!has_preq_a8) {
                sc.in_codes = reinterpret_cast<std::uint8_t*>(
                    ws.alloc_bytes(static_cast<std::size_t>(tokens) * H).data);
                sc.in_scales = ws.alloc_bytes(is_mx ? (static_cast<std::size_t>(tokens) * (H >> 5))
                                                    : (static_cast<std::size_t>(tokens) * (H >> 6) *
                                                       sizeof(float)))
                                   .data;
            }
            sc.mid_codes = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * I).data);
            sc.mid_scales =
                ws.alloc_bytes(is_mx ? (A * (I >> 5)) : (A * (I >> 6) * sizeof(float))).data;

            const int tile_n =
                choose_grouped_tile_n(tokens, spec.top_k, spec.experts, pol.compact_sm_schedule);
            sm12x::moe::launch_fp8_grouped_mma(
                x_bf16, has_preq_a8 ? preq.codes : nullptr, has_preq_a8 ? preq.scales : nullptr,
                has_preq_a8 ? preq.fp8_group_k : 0, tokens, spec, experts, route_ids, route_weights,
                dsubset, validity, opts.hit_counter, shared_out, shared_coeff, res_ptr,
                defer_shared_down ? nullptr : out.data, out.dtype, epilogue, sc,
                exec.multiprocessor_count(), pol.grouped_waves_per_sm, tile_n,
                pol.compact_sm_schedule, use_atomic, exec.device_id(), shared_ready,
                cuda_stream_of(exec));
            if (active_shared_guard) { active_shared_guard->mark_joined(); }
        }
        if (defer_shared_down) { join_shared_down(sc.routed_sum); }
        return;
    }

    if (common::is_moe_int_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_int_qtype(spec.ffn.down_qtype)) {
        if (active_shared_guard) {
            active_shared_guard->join();
            wait_route_pdl = false;
        }
        const auto A = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(spec.top_k);
        if (tokens <= pol.int_small_t_limit) {
            const std::size_t mid_paths =
                static_cast<std::size_t>(spec.top_k) + (fuse_int_q8_shared ? 1U : 0U);
            auto* mid_fp32 = reinterpret_cast<float*>(
                ws.alloc_bytes(static_cast<std::size_t>(tokens) * mid_paths *
                               static_cast<std::size_t>(spec.ffn.intermediate) * sizeof(float))
                    .data);
            sm12x::moe::launch_int_direct_decode(
                x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
                opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue,
                mid_fp32, cuda_stream_of(exec), fuse_int_q8_shared ? &shared.weights : nullptr,
                wait_route_pdl && pol.enable_decode_pdl);
            return;
        }
        IntMoeScratch sc{};
        sc.grp = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
        const std::size_t H = static_cast<std::size_t>(spec.ffn.hidden);
        const std::size_t I = static_cast<std::size_t>(spec.ffn.intermediate);
        sc.mid_bf16 = reinterpret_cast<__nv_bfloat16*>(
            ws.alloc_bytes(A * I * sizeof(std::uint16_t)).data);
        const bool use_atomic = (tokens >= pol.atomic_t_thresh);
        const std::size_t sum_bytes = static_cast<std::size_t>(tokens) * H * sizeof(float);
        const bool use_packed_bf16 =
            use_atomic && (pol.hw.l2_bytes > 0U) && (sum_bytes > (pol.hw.l2_bytes / 2U));
        if (use_packed_bf16) {
            sc.packed_contrib = reinterpret_cast<__nv_bfloat16*>(
                ws.alloc_bytes(A * H * sizeof(std::uint16_t)).data);
            sc.grp.assign_to_packed = reinterpret_cast<std::int32_t*>(
                ws.alloc_bytes(A * sizeof(std::int32_t)).data);
        } else if (use_atomic) {
            sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(sum_bytes).data);
        } else {
            sc.contributions = reinterpret_cast<float*>(ws.alloc_bytes(A * H * sizeof(float)).data);
        }
        const int tile_n =
            (tokens >= pol.large_t_thresh) ? pol.grouped_tile_n_large : pol.grouped_tile_n_medium;
        sm12x::moe::launch_int_grouped_mma(
            x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
            opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue, sc,
            exec.multiprocessor_count(), pol.grouped_waves_per_sm, pol.compact_sm_schedule,
            tile_n, use_atomic, exec.device_id(), cuda_stream_of(exec));
        return;
    }

    if (sm12x::moe::is_exl3_qtype(spec.ffn.gate_up_qtype) &&
        sm12x::moe::is_exl3_qtype(spec.ffn.down_qtype)) {
        const auto shared_ready = active_shared_guard ? active_shared_guard->event() : nullptr;
        const std::size_t A     = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(spec.top_k);
        const std::size_t H     = static_cast<std::size_t>(spec.ffn.hidden);
        const std::size_t I     = static_cast<std::size_t>(spec.ffn.intermediate);
        Exl3MoeScratch sc{};
        sc.routed_sum_bytes = static_cast<std::size_t>(tokens) * H * sizeof(float);
        if (defer_shared_down) {
            sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(sc.routed_sum_bytes).data);
        }
        {
            auto scope = ws.scope();
            sc.grp     = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
            sc.mid_had = reinterpret_cast<__half*>(ws.alloc_bytes(A * I * sizeof(__half)).data);
            if (!defer_shared_down) {
                // For tokens > 8, allocate one contiguous slab covering routed_sum (or only the
                // L2-pinned window + x_stage slice when windowed down+finalize is active) plus
                // optional compacted mid_s8 [A, I+16]. During GateUp (before routed_sum/mid_s8 are
                // used), GateUp reuses the whole slab!
                const bool l2_win =
                    sm12x::moe::exl3_uses_l2_win_down(tokens, spec.ffn.hidden, pol.hw.l2_bytes,
                                                      false);
                std::size_t rsum_need = sc.routed_sum_bytes;
                if (l2_win) {
                    const std::size_t win_blks = static_cast<std::size_t>(
                        sm12x::moe::exl3_l2_win_blks(tokens, spec.ffn.hidden, pol.hw.l2_bytes));
                    const std::size_t win_bytes =
                        win_blks * static_cast<std::size_t>(tokens) * 128U * sizeof(float);
                    const std::size_t l2_cap = (pol.hw.l2_bytes * 7U) / 12U;
                    rsum_need = std::max(win_bytes, std::min(sc.routed_sum_bytes, l2_cap));
                }
                const std::size_t avail = (ws.remaining_bytes() > 256U)
                                              ? ((ws.remaining_bytes() - 256U) & ~std::size_t{255U})
                                              : rsum_need;
                const std::size_t rsum_aligned = (rsum_need + 255U) & ~std::size_t{255U};
                const std::size_t mid_s8_need  = A * (I + 16U);
                const bool fit_mid_s8 =
                    (tokens > 8) && (avail >= rsum_aligned + mid_s8_need);
                const std::size_t base_need =
                    fit_mid_s8 ? (rsum_aligned + mid_s8_need) : rsum_need;
                const std::size_t alloc_b =
                    (tokens > 8)
                        ? std::max(base_need,
                                   std::min<std::size_t>(
                                       avail, std::max<std::size_t>(base_need,
                                                                    16U * 1024U * 1024U)))
                        : rsum_need;
                std::byte* slab  = ws.alloc_bytes(alloc_b).data;
                sc.routed_sum    = reinterpret_cast<float*>(slab);
                sc.x_stage       = slab;
                sc.x_stage_bytes = alloc_b;
                if (fit_mid_s8) {
                    sc.mid_s8       = slab + rsum_aligned;
                    sc.mid_s8_bytes = mid_s8_need;
                }
            }
            const std::size_t partial_gu_bytes = A * 2U * I * sizeof(float);
            const bool want_small_t =
                (tokens <= 8) && (ws.remaining_bytes() >= partial_gu_bytes + 512U);
            if (want_small_t) {
                sc.partial_gu = reinterpret_cast<float*>(ws.alloc_bytes(partial_gu_bytes).data);
            } else if (defer_shared_down && tokens > 8 &&
                       ws.remaining_bytes() > 512U) {
                const std::size_t avail       = (ws.remaining_bytes() - 256U) & ~std::size_t{255U};
                const std::size_t mid_s8_need = A * (I + 16U);
                const std::size_t want =
                    std::min<std::size_t>(avail, std::max<std::size_t>(mid_s8_need,
                                                                       16U * 1024U * 1024U));
                if (want >= sc.routed_sum_bytes || want >= mid_s8_need) {
                    std::byte* extra = ws.alloc_bytes(want).data;
                    if (want > sc.routed_sum_bytes) {
                        sc.x_stage       = extra;
                        sc.x_stage_bytes = want;
                    }
                    if (want >= mid_s8_need) {
                        sc.mid_s8       = extra;
                        sc.mid_s8_bytes = mid_s8_need;
                    }
                }
            }
            sm12x::moe::launch_exl3_routed_moe(
                x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
                opts.hit_counter, shared_out, shared_coeff, res_ptr,
                defer_shared_down ? nullptr : out.data, out.dtype, epilogue, sc,
                exec.multiprocessor_count(), pol.hw.l2_bytes, exec.device_id(), shared_ready,
                defer_shared_down, cuda_stream_of(exec));
            if (active_shared_guard) { active_shared_guard->mark_joined(); }
        }
        if (defer_shared_down) { join_shared_down(sc.routed_sum); }
        return;
    }

    throw std::runtime_error("routed_moe: unsupported expert weight format combination");
}

SharedExpertSpec infer_shared_spec(const SharedExpertTerm& term, std::int32_t hidden,
                                   const MoeActivationSpec& default_act) {
    SharedExpertSpec s{};
    s.kind = term.kind;
    if (term.kind != SharedExpertKind::None) {
        s.ffn.hidden         = hidden;
        s.ffn.intermediate   = term.weights.down.k;
        s.ffn.gate_up_qtype  = term.weights.gate_up.qtype;
        s.ffn.down_qtype     = term.weights.down.qtype;
        s.ffn.gate_up_layout = term.weights.gate_up.layout;
        s.ffn.down_layout    = term.weights.down.layout;
        s.ffn.gate_up_policy = term.gate_up_policy;
        s.ffn.down_policy    = term.down_policy;
        s.ffn.activation     = default_act;
    }
    return s;
}

void run_route_tokens_impl(const Tensor& x, const MoeRoutingSpec& spec,
                           const MoeRoutingInputs& weights, ExpertRoutes& routes,
                           Tensor* shared_coefficients, WorkspaceArena& workspace,
                           const ExecutionView& exec, const MoeExecOptions& opts,
                           bool trigger_pdl) {
    common::validate_routing_tensors(x, spec, weights, &routes, shared_coefficients,
                                     exec.device_id(), opts);
    const std::int32_t T = x.ne[1];
    const auto ctrl_rows =
        spec.experts + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);
    const auto padded_rows = common::moe_align_up(static_cast<std::size_t>(ctrl_rows), 16);
    const auto score_count = padded_rows * T * sm12x::moe::decode_partitions(spec, T);
    auto* scores = reinterpret_cast<float*>(workspace.alloc_bytes(score_count * sizeof(float)).data);
    float* sh_ptr =
        (spec.has_shared_gate && shared_coefficients)
            ? static_cast<float*>(shared_coefficients->data)
            : nullptr;
    sm12x::moe::launch_route_tokens(
        static_cast<const __nv_bfloat16*>(x.data), T, spec, weights,
        static_cast<std::int32_t*>(routes.ids.data), static_cast<float*>(routes.coefficients.data),
        sh_ptr, sm12x::moe::make_device_validity(opts), opts.read_ahead, opts.read_ahead_bytes,
        scores, exec.multiprocessor_count(), trigger_pdl,
        sm12x::moe::target_moe_policy().compact_sm_schedule, exec.device_id(), cuda_stream_of(exec));
}

SharedExpertSpec validate_routed_common(const Tensor* x_bf16, std::int32_t tokens,
                                        const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                                        const ExpertRoutes* routes, ExpertSubset subset,
                                        const SharedExpertTerm& shared, MoeEpilogue epilogue,
                                        const Tensor& out, const ExecutionView& exec,
                                        const MoeExecOptions& opts) {
    common::validate_moe_io_tensors(x_bf16, spec.ffn.hidden, tokens, out.dtype, epilogue, out, opts,
                                    true, exec.device_id());
    common::validate_moe_subset(subset, spec.experts, true, exec.device_id());
    common::validate_moe_hit_counter(opts.hit_counter, spec.experts);
    if (routes != nullptr && subset.kind != ExpertSubsetKind::None) {
        common::validate_moe_routes(*routes, spec.top_k, tokens, true, exec.device_id());
    }
    common::validate_moe_experts_device(experts, spec, subset.kind, exec.device_id());
    const auto shared_spec = infer_shared_spec(shared, spec.ffn.hidden, spec.ffn.activation);
    common::validate_shared_expert_spec(shared_spec, spec.ffn.hidden);
    common::validate_shared_expert_term(shared, shared_spec, tokens, exec.device_id());
    return shared_spec;
}

} // namespace

std::size_t route_tokens_workspace_capacity_bytes(const MoeRoutingSpec& spec,
                                                  std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    return common::plan_route_tokens_workspace_bytes(spec, min_tokens, max_tokens);
}

void route_tokens(const Tensor& x, const MoeRoutingSpec& spec, const MoeRoutingInputs& weights,
                  ExpertRoutes& routes, Tensor* shared_coefficients, WorkspaceArena& workspace,
                  const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("route_tokens: invalid ExecutionView"); }
    auto scope = workspace.scope();
    run_route_tokens_impl(x, spec, weights, routes, shared_coefficients, workspace, exec, opts,
                          false);
}

MoeTokenPacketPlan plan_moe_token_packet(const MoeRoutingSpec& routing,
                                         const RoutedMoeSpec& consumer, std::int32_t min_tokens,
                                         std::int32_t max_tokens) {
    return common::plan_moe_token_packet_common(routing, consumer, min_tokens, max_tokens);
}

void route_and_pack_tokens(const Tensor& x, const MoeRoutingSpec& routing,
                           const MoeRoutingInputs& weights, const MoeTokenPacketPlan& plan,
                           MoeTokenPacket& out_packet, Tensor* shared_coefficients,
                           WorkspaceArena& workspace, const ExecutionView& exec,
                           const MoeExecOptions& opts) {
    if (!exec.valid()) {
        throw std::invalid_argument("route_and_pack_tokens: invalid ExecutionView");
    }
    common::validate_routing_tensors(x, routing, weights, nullptr, shared_coefficients,
                                     exec.device_id(), opts);
    const std::int32_t T = x.ne[1];
    const auto layout =
        common::compute_moe_token_packet_layout(routing.hidden, routing.top_k,
                                                plan.opaque_encoding_tag);
    if (layout.bytes_per_token != plan.bytes_per_token) {
        throw std::invalid_argument("route_and_pack_tokens: plan disagrees with routing geometry");
    }
    if (out_packet.opaque_storage.bytes < layout.bytes_per_token * static_cast<std::size_t>(T) ||
        !out_packet.opaque_storage.data || !is_device_memory(out_packet.opaque_storage.kind)) {
        throw std::invalid_argument(
            "route_and_pack_tokens: out_packet.opaque_storage is missing or too small");
    }

    auto scope = workspace.scope();
    const auto ids_t =
        workspace.alloc_tensor(DType::I32, {routing.top_k, T});
    const auto wts_t =
        workspace.alloc_tensor(DType::FP32, {routing.top_k, T});
    ExpertRoutes tmp_routes{ids_t, wts_t};
    route_tokens(x, routing, weights, tmp_routes, shared_coefficients, workspace, exec, opts);

    sm12x::moe::launch_pack_token_packet(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::int32_t*>(ids_t.data),
        static_cast<const float*>(wts_t.data), T, routing.hidden, routing.top_k, layout, 1.0F,
        sm12x::moe::make_device_validity(opts), out_packet.opaque_storage.data, cuda_stream_of(exec));

    out_packet.bytes_per_token     = layout.bytes_per_token;
    out_packet.opaque_encoding_tag = layout.tag;
    out_packet.hidden              = routing.hidden;
    out_packet.top_k               = routing.top_k;
    out_packet.tokens              = T;
}

std::size_t routed_moe_workspace_capacity_bytes(const RoutedMoeSpec& spec,
                                                const SharedExpertSpec& shared,
                                                ExpertSubsetKind subset, DType output_dtype,
                                                MoeEpilogue epilogue, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    return common::plan_routed_moe_workspace_bytes(spec, shared, subset, output_dtype, epilogue,
                                                   min_tokens, max_tokens,
                                                   sm12x::moe::target_moe_policy().hw);
}

void routed_moe(const Tensor& x, const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                const ExpertRoutes& routes, ExpertSubset subset, const SharedExpertTerm& shared,
                MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("routed_moe: invalid ExecutionView"); }
    common::validate_routed_moe_spec(spec);
    const std::int32_t T = x.ne[1];
    const auto shared_spec = validate_routed_common(&x, T, spec, experts, &routes, subset, shared,
                                                    epilogue, out, exec, opts);

    auto scope = workspace.scope();
    dispatch_routed_moe_core(
        static_cast<const __nv_bfloat16*>(x.data), T, spec, experts,
        subset.kind != ExpertSubsetKind::None ? static_cast<const std::int32_t*>(routes.ids.data)
                                              : nullptr,
        subset.kind != ExpertSubsetKind::None ? static_cast<const float*>(routes.coefficients.data)
                                              : nullptr,
        subset, shared_spec, shared, epilogue, out, workspace, exec, opts);
}

void routed_moe(const ActivationPacket& x, const RoutedMoeSpec& spec,
                const MoeExpertsView& experts, const ExpertRoutes& routes, ExpertSubset subset,
                const SharedExpertTerm& shared, MoeEpilogue epilogue, Tensor& out,
                WorkspaceArena& workspace, const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("routed_moe(packet): invalid ExecutionView"); }
    common::validate_routed_moe_spec(spec);
    if (x.k != spec.ffn.hidden || x.tokens <= 0) {
        throw std::invalid_argument("routed_moe(packet): ActivationPacket geometry disagrees");
    }
    const std::int32_t T     = x.tokens;
    if (sm12x::moe::per_assignment_input(experts.calibration)) {
        if (!x.bf16_view.data || x.bf16_view.ne[1] != T) {
            throw std::invalid_argument("routed_moe: per-expert calibration requires original BF16 input");
        }
        routed_moe(x.bf16_view, spec, experts, routes, subset, shared, epilogue, out, workspace,
                   exec, opts);
        return;
    }
    const std::uint32_t kind = common::packet_tag_kind(x.opaque_encoding_tag);
    PreQuantizedInput preq{};
    if (x.opaque_storage.data != nullptr && cuda_detail::is_nvfp4_packet_kind(kind) &&
        common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) && common::is_moe_nvfp4_qtype(spec.ffn.down_qtype)) {
        const auto rt_kind = cuda_detail::resolve_runtime_nvfp4_packet_kind(kind, T, x.k);
        const auto sub     = cuda_detail::compute_cuda_packet_subbuffers(rt_kind, T, x.k);
        if (x.opaque_storage.bytes >= sub.quant_bytes) {
            preq.kind              = cuda_detail::kPktTagNvfp4RowMajor;
            preq.codes             = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) + sub.code_offset;
            preq.scales            = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) + sub.scale_offset;
            preq.scale_stride      = x.k >> 4;
            preq.scale_tile_tokens = (rt_kind == cuda_detail::kPktTagNvfp4Tiled256)
                                         ? 256
                                         : (rt_kind == cuda_detail::kPktTagNvfp4Tiled128 ? 128 : 0);
            preq.nvfp4_divisor     = common::packet_tag_scale(x.opaque_encoding_tag);
        }
    } else if (x.opaque_storage.data != nullptr &&
               (kind == common::kPktTagFp8BlockA8 || kind == common::kPktTagFp8RowA8) &&
               common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) &&
               common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype)) {
        const auto sub = cuda_detail::compute_cuda_packet_subbuffers(kind, T, x.k);
        if (x.opaque_storage.bytes >= sub.quant_bytes) {
            preq.kind        = kind;
            preq.codes       = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) + sub.code_offset;
            preq.scales      = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) + sub.scale_offset;
            // Fp8BlockA8 ActivationPackets store block-major [K/128, T] scales (negative = -T);
            // MoeTokenPacket unpacks token-major [T, K/128] scales (positive = +128).
            preq.fp8_group_k = (kind == common::kPktTagFp8BlockA8) ? -T : 0;
        }
    } else if (x.opaque_storage.data != nullptr && kind == common::kPktTagMxfp8A8 &&
               spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8) {
        const auto sub = cuda_detail::compute_cuda_packet_subbuffers(kind, T, x.k);
        if (x.opaque_storage.bytes >= sub.quant_bytes) {
            preq.kind        = common::kPktTagMxfp8A8;
            preq.codes       = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) + sub.code_offset;
            preq.scales      = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) + sub.scale_offset;
            preq.fp8_group_k = 32;
        }
    }
    if (preq.codes != nullptr && !common::moe_requires_a16(spec.ffn) &&
        (shared.kind == SharedExpertKind::None || x.bf16_view.data != nullptr)) {
        const auto shared_spec = validate_routed_common(
            x.bf16_view.data ? &x.bf16_view : nullptr, T, spec, experts, &routes, subset, shared,
            epilogue, out, exec, opts);
        auto scope = workspace.scope();
        dispatch_routed_moe_core(
            x.bf16_view.data ? static_cast<const __nv_bfloat16*>(x.bf16_view.data) : nullptr, T,
            spec, experts,
            subset.kind != ExpertSubsetKind::None
                ? static_cast<const std::int32_t*>(routes.ids.data)
                : nullptr,
            subset.kind != ExpertSubsetKind::None
                ? static_cast<const float*>(routes.coefficients.data)
                : nullptr,
            subset, shared_spec, shared, epilogue, out, workspace, exec, opts, preq);
        return;
    }
    if (x.bf16_view.data != nullptr) {
        routed_moe(x.bf16_view, spec, experts, routes, subset, shared, epilogue, out, workspace,
                   exec, opts);
        return;
    }
    throw std::invalid_argument(
        "routed_moe(ActivationPacket): incompatible opaque_encoding_tag without BF16 fallback");
}

void routed_moe(const MoeTokenPacket& packet, const RoutedMoeSpec& spec,
                const MoeExpertsView& experts, ExpertSubset subset, const SharedExpertTerm& shared,
                MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) {
        throw std::invalid_argument("routed_moe(MoeTokenPacket): invalid ExecutionView");
    }
    common::validate_routed_moe_spec(spec);
    if (packet.hidden != spec.ffn.hidden || packet.top_k != spec.top_k || packet.tokens <= 0 ||
        !packet.opaque_storage.data) {
        throw std::invalid_argument("routed_moe(MoeTokenPacket): packet geometry disagrees");
    }
    const std::int32_t T = packet.tokens;
    const auto layout =
        common::compute_moe_token_packet_layout(packet.hidden, packet.top_k,
                                                packet.opaque_encoding_tag);
    if (layout.bytes_per_token != packet.bytes_per_token ||
        packet.opaque_storage.bytes < layout.bytes_per_token * static_cast<std::size_t>(T)) {
        throw std::invalid_argument("routed_moe(MoeTokenPacket): corrupt packet layout/size");
    }
    if (layout.tag != common::kMoePacketTagBf16 &&
        (common::moe_requires_a16(spec.ffn) || sm12x::moe::per_assignment_input(experts.calibration))) {
        throw std::invalid_argument("routed_moe: activation policy requires a BF16 token packet");
    }
    const auto shared_spec = validate_routed_common(nullptr, T, spec, experts, nullptr, subset,
                                                    shared, epilogue, out, exec, opts);

    auto scope = workspace.scope();
    auto* ids  = reinterpret_cast<std::int32_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(T) * spec.top_k * sizeof(std::int32_t)).data);
    auto* wts = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(T) * spec.top_k * sizeof(float)).data);
    // route_and_pack_tokens encodes NVFP4 payloads with unit divisor (1.0F); consumers must decode
    // using the matching packet divisor rather than experts.calibration.gate_up_scalar.
    constexpr float nvfp4_div = 1.0F;
    const bool direct_nvfp4_pkt =
        (layout.tag == common::kMoePacketTagNvfp4) &&
        common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) && common::is_moe_nvfp4_qtype(spec.ffn.down_qtype);
    const bool direct_fp8_pkt =
        (layout.tag == common::kMoePacketTagFp8Group128) &&
        common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) && common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype);
    const bool direct_mxfp8_pkt =
        (layout.tag == common::kMoePacketTagMxfp8) &&
        spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8;
    const bool any_direct = direct_nvfp4_pkt || direct_fp8_pkt || direct_mxfp8_pkt;
    const bool need_bf16  = !any_direct || (shared.kind != SharedExpertKind::None);
    __nv_bfloat16* x_bf16 = need_bf16
        ? reinterpret_cast<__nv_bfloat16*>(
              workspace.alloc_bytes(static_cast<std::size_t>(T) * spec.ffn.hidden *
                                    sizeof(std::uint16_t))
                  .data)
        : nullptr;
    PreQuantizedInput preq{};
    std::uint8_t* qcodes = nullptr;
    void* qscales        = nullptr;
    const std::size_t H  = static_cast<std::size_t>(spec.ffn.hidden);
    if (direct_nvfp4_pkt) {
        qcodes  = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 1)).data);
        qscales = workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 4)).data;
        preq.kind          = cuda_detail::kPktTagNvfp4RowMajor;
        preq.codes         = qcodes;
        preq.scales        = qscales;
        preq.scale_stride  = spec.ffn.hidden >> 4;
        preq.nvfp4_divisor = nvfp4_div;
    } else if (direct_fp8_pkt) {
        qcodes  = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(T) * H).data);
        qscales = workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 7) * sizeof(float)).data;
        preq.kind        = common::kPktTagFp8BlockA8;
        preq.codes       = qcodes;
        preq.scales      = qscales;
        preq.fp8_group_k = 128;
    } else if (direct_mxfp8_pkt) {
        qcodes  = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(T) * H).data);
        qscales = workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 5)).data;
        preq.kind        = common::kPktTagMxfp8A8;
        preq.codes       = qcodes;
        preq.scales      = qscales;
        preq.fp8_group_k = 32;
    }
    sm12x::moe::launch_unpack_token_packet(packet.opaque_storage.data, T, spec.ffn.hidden,
                                           spec.top_k, layout, nvfp4_div, ids, wts, x_bf16, qcodes,
                                           qscales, cuda_stream_of(exec));

    dispatch_routed_moe_core(x_bf16, T, spec, experts, ids, wts, subset, shared_spec, shared,
                             epilogue, out, workspace, exec, opts, preq);
}

std::size_t fused_moe_workspace_capacity_bytes(const FusedMoeSpec& spec, ExpertSubsetKind subset,
                                               DType output_dtype, MoeEpilogue epilogue,
                                               std::int32_t min_tokens, std::int32_t max_tokens) {
    return common::plan_fused_moe_workspace_bytes(spec, subset, output_dtype, epilogue, min_tokens,
                                                  max_tokens, sm12x::moe::target_moe_policy().hw);
}

void fused_moe(const Tensor& x, const FusedMoeSpec& spec, const FusedMoeWeights& weights,
               ExpertSubset subset, MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
               const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("fused_moe: invalid ExecutionView"); }
    common::validate_fused_moe_spec(spec);
    const std::int32_t T = x.ne[1];
    common::validate_moe_io_tensors(&x, spec.routed.ffn.hidden, T, out.dtype, epilogue, out, opts,
                                    true, exec.device_id());
    common::validate_moe_subset(subset, spec.routed.experts, true, exec.device_id());
    common::validate_moe_hit_counter(opts.hit_counter, spec.routed.experts);
    common::validate_moe_experts_device(weights.routed, spec.routed, subset.kind, exec.device_id());

    auto scope = workspace.scope();

    Tensor shared_coeff_t{};
    if (spec.routing.has_shared_gate) {
        shared_coeff_t = workspace.alloc_tensor(DType::FP32, {T});
    }

    if (subset.kind == ExpertSubsetKind::None) {
        if (spec.routing.has_shared_gate) {
            auto rscope = workspace.scope();
            auto ids_t  = workspace.alloc_tensor(DType::I32, {spec.routing.top_k, T});
            auto wts_t  = workspace.alloc_tensor(DType::FP32, {spec.routing.top_k, T});
            ExpertRoutes dummy{ids_t, wts_t};
            run_route_tokens_impl(x, spec.routing, weights.routing, dummy, &shared_coeff_t,
                                  workspace, exec, opts, false);
        }
        SharedExpertTerm sh_term{spec.shared.kind, weights.shared, shared_coeff_t,
                                 spec.shared.ffn.gate_up_policy, spec.shared.ffn.down_policy};
        common::validate_shared_expert_term(sh_term, spec.shared, T, exec.device_id());
        dispatch_routed_moe_core(static_cast<const __nv_bfloat16*>(x.data), T, spec.routed,
                                 weights.routed, nullptr, nullptr, subset, spec.shared, sh_term,
                                 epilogue, out, workspace, exec, opts);
        return;
    }

    auto ids_t = workspace.alloc_tensor(DType::I32, {spec.routing.top_k, T});
    auto wts_t = workspace.alloc_tensor(DType::FP32, {spec.routing.top_k, T});
    ExpertRoutes routes{ids_t, wts_t};

    SharedExpertTerm sh_term{spec.shared.kind, weights.shared, shared_coeff_t,
                             spec.shared.ffn.gate_up_policy, spec.shared.ffn.down_policy};
    common::validate_shared_expert_term(sh_term, spec.shared, T, exec.device_id());

    const auto& pol          = sm12x::moe::target_moe_policy();
    const auto* x_bf16       = static_cast<const __nv_bfloat16*>(x.data);
    const bool fuse_int_q8   = can_fuse_int_q8_shared(spec.routed, spec.shared, sh_term, x_bf16, T,
                                                      subset.kind);
    const bool is_nvfp4_pair = common::is_moe_nvfp4_qtype(spec.routed.ffn.gate_up_qtype) &&
                               common::is_moe_nvfp4_qtype(spec.routed.ffn.down_qtype);
    const bool is_int_pair   = common::is_moe_int_qtype(spec.routed.ffn.gate_up_qtype) &&
                               common::is_moe_int_qtype(spec.routed.ffn.down_qtype);
    const auto validity = sm12x::moe::make_device_validity(opts);
    const bool will_defer_shared_down =
        (spec.shared.kind != SharedExpertKind::None) && (subset.kind != ExpertSubsetKind::None) &&
        (x_bf16 != nullptr) && (out.dtype == DType::BF16) &&
        use_shared_down_join(spec.shared.ffn, T, validity,
                             common::moe_requires_a16(spec.routed.ffn)) &&
        routed_produces_fp32_sum(spec.routed, weights.routed.calibration, x_bf16, T);
    SharedJoinGuard shared_guard{};
    const __nv_bfloat16* prelaunched_shared_out = nullptr;
    const bool overlap_shared =
        (spec.shared.kind != SharedExpertKind::None) && (T <= kConcurrentSharedMaxTokens) &&
        !fuse_int_q8 && !will_defer_shared_down;
    if (overlap_shared) {
        prelaunched_shared_out = launch_shared_expert_concurrent(
            x_bf16, T, spec.shared, sh_term, validity, workspace, exec, shared_guard);
    }

    // Arm routing -> routed PDL only when the routed path directly consumes it without intervening
    // main-stream work. Keep router logits scratch live in workspace across PDL overlap so
    // downstream overlapping kernels (e.g. nvfp4_quantize_input, fused Q8 shared) cannot alias it.
    const bool no_intervening_shared =
        (spec.shared.kind == SharedExpertKind::None) || overlap_shared || fuse_int_q8 ||
        will_defer_shared_down;
    const bool route_pdl =
        (is_nvfp4_pair && no_intervening_shared) ||
        (is_int_pair && (T <= pol.int_small_t_limit) && pol.enable_decode_pdl && !overlap_shared &&
         no_intervening_shared);
    if (route_pdl) {
        run_route_tokens_impl(x, spec.routing, weights.routing, routes,
                              spec.routing.has_shared_gate ? &shared_coeff_t : nullptr, workspace,
                              exec, opts, true);
    } else {
        auto rscope = workspace.scope();
        run_route_tokens_impl(x, spec.routing, weights.routing, routes,
                              spec.routing.has_shared_gate ? &shared_coeff_t : nullptr, workspace,
                              exec, opts, false);
    }

    dispatch_routed_moe_core(x_bf16, T, spec.routed, weights.routed,
                             static_cast<const std::int32_t*>(routes.ids.data),
                             static_cast<const float*>(routes.coefficients.data), subset,
                             spec.shared, sh_term, epilogue, out, workspace, exec, opts, {},
                             route_pdl, prelaunched_shared_out,
                             overlap_shared ? &shared_guard : nullptr);
}

} // namespace ninfer::ops
