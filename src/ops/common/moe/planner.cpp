#include "common/moe/planner.h"
#include "common/moe/operands.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::common {
namespace {

constexpr std::size_t kWsAlign = 256;

struct WorkspaceAccumulator {
    std::size_t bytes = 0;

    void add(std::size_t n) noexcept {
        if (n == 0) { return; }
        bytes = moe_align_up(bytes, kWsAlign) + moe_align_up(n, kWsAlign);
    }
};

struct SharedScratchBudget {
    std::size_t output_bytes = 0; // Persists across routed stage for epilogue fusion
    std::size_t temp_bytes   = 0; // Scoped inside eval_shared_expert_if_present (reclaimed before routed)
};

SharedScratchBudget shared_ffn_scratch_budget(const SharedExpertSpec& shared,
                                              std::int32_t tokens) noexcept {
    if (shared.kind == SharedExpertKind::None) { return {}; }
    const auto T = static_cast<std::size_t>(tokens);
    const auto H = static_cast<std::size_t>(shared.ffn.hidden);
    const auto I = static_cast<std::size_t>(shared.ffn.intermediate);
    WorkspaceAccumulator out_acc;
    out_acc.add(H * T * sizeof(std::uint16_t));

    // Temp scratch inside shared scope: either small-T mid_fp32 OR large-T quantized in/mid codes+scales.
    WorkspaceAccumulator small_tmp;
    small_tmp.add(I * T * sizeof(float));

    WorkspaceAccumulator large_tmp;
    large_tmp.add(H * T);                                 // in_codes (max 1B/elem for FP8/MXFP8/INT8)
    large_tmp.add(T * ((H + 15) / 16) * sizeof(float));   // in_scales (worst case)
    large_tmp.add(2 * I * T * sizeof(std::uint16_t));     // gate_up BF16 or mid_bf16 / mid_codes
    large_tmp.add(T * ((I + 15) / 16) * sizeof(float));   // mid_scales (worst case)
    large_tmp.add(T * sizeof(std::int32_t) * 2);          // optional INT8 x_sums

    WorkspaceAccumulator fp8_block_tmp;
    if (shared.ffn.gate_up_layout == QuantLayout::BlockScaleM128K128 ||
        shared.ffn.down_layout == QuantLayout::BlockScaleM128K128) {
        const std::size_t phys_T =
            (T <= 16)    ? T
            : (T <= 24)  ? moe_align_up(T, 8)
            : (T <= 32)  ? T
            : (T <= 128) ? moe_align_up(T, 32)
            : (T <= 192) ? moe_align_up(T, 64)
                         : moe_align_up(T, 128);
        if (T > 8) {
            fp8_block_tmp.add(T * H * sizeof(std::uint16_t)); // DeviceValidity BF16 staging
        }
        fp8_block_tmp.add(phys_T * I * sizeof(std::uint16_t));       // ScaledF16 product
        fp8_block_tmp.add(phys_T * ((I + 15) / 16) * sizeof(float)); // ScaledF16 group scales
    }

    return SharedScratchBudget{
        out_acc.bytes, std::max({small_tmp.bytes, large_tmp.bytes, fp8_block_tmp.bytes})};
}

} // namespace

MoeTokenPacketLayout compute_moe_token_packet_layout(std::int32_t hidden, std::int32_t top_k,
                                                     std::uint64_t tag) noexcept {
    MoeTokenPacketLayout l;
    l.tag        = tag;
    l.act_offset = 0;
    const auto h = static_cast<std::size_t>(hidden);
    const auto k = static_cast<std::size_t>(top_k);
    if (tag == kMoePacketTagFp8Group128) {
        l.act_bytes    = moe_align_up(h, 16);
        l.scale_offset = l.act_bytes;
        l.scale_bytes  = moe_align_up(((h + 127) / 128) * sizeof(float), 16);
    } else if (tag == kMoePacketTagFp8Row) {
        l.act_bytes    = moe_align_up(h, 16);
        l.scale_offset = l.act_bytes;
        l.scale_bytes  = 16; // float scale at +0 (padded to 16B)
    } else if (tag == kMoePacketTagInt8Row) {
        l.act_bytes    = moe_align_up(h, 16);
        l.scale_offset = l.act_bytes;
        l.scale_bytes  = 16; // float scale at +0, int32 x_sum at +4 (padded to 16B)
    } else if (tag == kMoePacketTagMxfp8) {
        l.act_bytes    = moe_align_up(h, 16);
        l.scale_offset = l.act_bytes;
        l.scale_bytes  = moe_align_up((h + 31) / 32, 16);
    } else if (tag == kMoePacketTagNvfp4) {
        l.act_bytes    = moe_align_up(h / 2, 16);
        l.scale_offset = l.act_bytes;
        l.scale_bytes  = moe_align_up(h / 16, 16);
    } else {
        l.tag          = kMoePacketTagBf16;
        l.act_bytes    = moe_align_up(h * sizeof(std::uint16_t), 16);
        l.scale_offset = l.act_bytes;
        l.scale_bytes  = 0;
    }
    l.weight_offset   = l.scale_offset + l.scale_bytes;
    l.id_offset       = l.weight_offset + k * sizeof(float);
    l.bytes_per_token = moe_align_up(l.id_offset + k * sizeof(std::int32_t), 64);
    return l;
}

bool moe_requires_a16(const MoeFfnSpec& ffn) noexcept {
    if (is_moe_nvfp4_qtype(ffn.gate_up_qtype)) {
        return ffn.gate_up_policy != ActivationPolicy::AllowA4 ||
               ffn.down_policy != ActivationPolicy::AllowA4;
    }
    return ffn.gate_up_policy == ActivationPolicy::A16Only ||
           ffn.down_policy == ActivationPolicy::A16Only;
}

std::uint64_t select_moe_token_packet_tag(const RoutedMoeSpec& consumer) noexcept {
    if (moe_requires_a16(consumer.ffn)) { return kMoePacketTagBf16; }
    const auto qt = consumer.ffn.gate_up_qtype;
    if (is_moe_fp8_non_mx_qtype(qt)) { return kMoePacketTagFp8Group128; }
    if (qt == QType::MXFP8) { return kMoePacketTagMxfp8; }
    if (is_moe_nvfp4_qtype(qt)) { return kMoePacketTagNvfp4; }
    if (is_moe_fp4_g256_qtype(qt)) { return kMoePacketTagFp8Row; }
    if (is_moe_int4_row_qtype(qt)) { return kMoePacketTagInt8Row; }
    return kMoePacketTagBf16;
}

std::size_t plan_route_tokens_workspace_bytes(const MoeRoutingSpec& spec,
                                              std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_moe_routing_spec(spec);
    validate_moe_token_interval(min_tokens, max_tokens);
    const std::int32_t ctrl_rows =
        spec.experts + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);
    const std::size_t padded_rows = moe_align_up(static_cast<std::size_t>(ctrl_rows), 16);
    WorkspaceAccumulator acc;
    // FP32 logits scratch [padded_rows, max_tokens] (used when T >= MMA threshold or multi-CTA split)
    // Plus up to 4x split-K partial scores for small-T token-tile router
    const std::size_t mma_bytes   = padded_rows * static_cast<std::size_t>(max_tokens) * sizeof(float);
    const std::size_t split_bytes = padded_rows * std::min<std::size_t>(max_tokens, 16) * 4 * sizeof(float);
    acc.add(std::max(mma_bytes, split_bytes));
    return acc.bytes;
}

MoeTokenPacketPlan plan_moe_token_packet_with_tag(const MoeRoutingSpec& routing,
                                                  const RoutedMoeSpec& consumer, std::uint64_t tag,
                                                  std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    validate_moe_routing_spec(routing);
    validate_routed_moe_spec(consumer);
    validate_moe_token_interval(min_tokens, max_tokens);
    if (routing.hidden != consumer.ffn.hidden || routing.experts != consumer.experts ||
        routing.top_k != consumer.top_k) {
        throw std::invalid_argument("plan_moe_token_packet: routing and consumer geometry disagree");
    }
    const auto layout = compute_moe_token_packet_layout(routing.hidden, routing.top_k, tag);
    WorkspaceAccumulator scratch;
    scratch.add(plan_route_tokens_workspace_bytes(routing, min_tokens, max_tokens));
    scratch.add(static_cast<std::size_t>(routing.top_k) * max_tokens * sizeof(std::int32_t));
    scratch.add(static_cast<std::size_t>(routing.top_k) * max_tokens * sizeof(float));
    return MoeTokenPacketPlan{
        .bytes_per_token       = layout.bytes_per_token,
        .prepare_scratch_bytes = scratch.bytes,
        .opaque_encoding_tag   = tag,
    };
}

MoeTokenPacketPlan plan_moe_token_packet_common(const MoeRoutingSpec& routing,
                                                const RoutedMoeSpec& consumer,
                                                std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    return plan_moe_token_packet_with_tag(routing, consumer, select_moe_token_packet_tag(consumer),
                                          min_tokens, max_tokens);
}

std::size_t plan_routed_moe_workspace_bytes(const RoutedMoeSpec& spec,
                                            const SharedExpertSpec& shared,
                                            ExpertSubsetKind subset, DType output_dtype,
                                            MoeEpilogue epilogue, std::int32_t min_tokens,
                                            std::int32_t max_tokens,
                                            const ChipHardwareProfile& hw) {
    validate_routed_moe_spec(spec);
    validate_shared_expert_spec(shared, spec.ffn.hidden);
    validate_moe_subset_kind(subset);
    validate_moe_output_epilogue(output_dtype, epilogue);
    validate_moe_token_interval(min_tokens, max_tokens);

    const auto T = static_cast<std::size_t>(max_tokens);
    const auto H = static_cast<std::size_t>(spec.ffn.hidden);
    const auto I = static_cast<std::size_t>(spec.ffn.intermediate);
    const auto E = static_cast<std::size_t>(spec.experts);
    const auto K = static_cast<std::size_t>(spec.top_k);
    const auto A = T * K; // max active assignments

    const auto sh = shared_ffn_scratch_budget(shared, max_tokens);
    if (subset == ExpertSubsetKind::None) {
        // MoeTokenPacket unpack staging remains live while shared expert executes.
        WorkspaceAccumulator pkt_acc;
        pkt_acc.add(A * sizeof(std::int32_t));
        pkt_acc.add(A * sizeof(float));
        pkt_acc.add(T * H * sizeof(std::uint16_t));
        const bool gu_a8_quant = is_moe_fp8_family_qtype(spec.ffn.gate_up_qtype) ||
                                 is_moe_fp4_g256_qtype(spec.ffn.gate_up_qtype) ||
                                 is_moe_int4_row_qtype(spec.ffn.gate_up_qtype);
        if (is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) || gu_a8_quant) {
            const std::size_t code_b =
                is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) ? (T * (H / 2)) : (T * H);
            pkt_acc.add(code_b);
            pkt_acc.add(T * ((H + 15) / 16) * sizeof(float));
        }
        return pkt_acc.bytes + sh.output_bytes + sh.temp_bytes;
    }

    WorkspaceAccumulator routed_acc;

    // 1. Grouping metadata: counts[E+1], offsets[E+1], cursors[E+1], sorted_{assign,tokens,weights}[A],
    //    job_{experts,starts,counts}[max_jobs], meta[32].
    const std::size_t max_jobs = (A / 8) + E + 32;
    routed_acc.add((E + 1) * sizeof(std::int32_t));
    routed_acc.add((E + 1) * sizeof(std::int32_t));
    routed_acc.add((E + 1) * sizeof(std::int32_t));
    routed_acc.add(A * sizeof(std::int32_t));
    routed_acc.add(A * sizeof(std::int32_t));
    routed_acc.add(A * sizeof(float));
    routed_acc.add(max_jobs * sizeof(std::int32_t));
    routed_acc.add(max_jobs * sizeof(std::int32_t));
    routed_acc.add(max_jobs * sizeof(std::int32_t));
    routed_acc.add(32 * sizeof(std::int32_t));

    // 2. Unpacked routes & BF16/quantized input staging (covers MoeTokenPacket unpack + SharedExpert
    //    simultaneous BF16 + quantized input staging, plus NVFP4 TMA sorted gather buffers).
    WorkspaceAccumulator pkt_prefix;
    pkt_prefix.add(A * sizeof(std::int32_t));      // optional unpacked route ids
    pkt_prefix.add(A * sizeof(float));             // optional unpacked route weights
    pkt_prefix.add(T * H * sizeof(std::uint16_t)); // optional unpacked BF16 x (for shared / BF16 fallback)
    const bool gu_a8_quant = is_moe_fp8_family_qtype(spec.ffn.gate_up_qtype) ||
                             is_moe_fp4_g256_qtype(spec.ffn.gate_up_qtype) ||
                             is_moe_int4_row_qtype(spec.ffn.gate_up_qtype);
    if (is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) || gu_a8_quant) {
        const std::size_t code_b = is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) ? (T * (H / 2)) : (T * H);
        pkt_prefix.add(code_b);                              // quantized input codes
        pkt_prefix.add(T * ((H + 15) / 16) * sizeof(float)); // worst-case input scales
        if (is_moe_int4_row_qtype(spec.ffn.gate_up_qtype)) {
            pkt_prefix.add(T * sizeof(std::int32_t));        // per-token INT8 x_sum
        }
    }
    routed_acc.add(pkt_prefix.bytes);
    if (is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype)) {
        // Calibration is bound at execution, so reserve all assignments even for non-TMA jobs.
        routed_acc.add(A * (H / 2));
        routed_acc.add(A * nvfp4_sorted_scale_stride(H));
    }

    // 3. Intermediate gate_up -> activation output [I, A].
    //    When A16Only is forced on NVFP4/FP8, direct-decode writes FP32 [I, A] for all T.
    const bool forced_a16_fp32 =
        moe_requires_a16(spec.ffn) &&
        (is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) || is_moe_fp8_family_qtype(spec.ffn.gate_up_qtype));
    const std::size_t mid_paths =
        K + ((shared.kind != SharedExpertKind::None && is_moe_int_qtype(spec.ffn.gate_up_qtype)) ? 1U : 0U);
    const std::size_t mid_bf16 = A * I * sizeof(std::uint16_t);
    const std::size_t mid_fp32 =
        forced_a16_fp32 ? (A * I * sizeof(float))
                        : (std::min<std::size_t>(T, 32) * mid_paths * I * sizeof(float));
    routed_acc.add(std::max(mid_bf16, mid_fp32));
    const bool dn_a8_quant = is_moe_fp8_family_qtype(spec.ffn.down_qtype) ||
                             is_moe_fp4_g256_qtype(spec.ffn.down_qtype) ||
                             is_moe_int4_row_qtype(spec.ffn.down_qtype);
    if (is_moe_nvfp4_qtype(spec.ffn.down_qtype) || dn_a8_quant) {
        routed_acc.add(A * ((I + 15) / 16) * sizeof(float)); // worst-case mid scales
        if (is_moe_int4_row_qtype(spec.ffn.down_qtype)) {
            routed_acc.add(A * sizeof(std::int32_t));        // per-assignment INT8 x_sum
        }
    }

    // 4. Reduction / combine buffer:
    //    Deterministic contributions [H, A] FP32 (T < atomic_t_thresh <= 64), atomic routed_sum [H, T] FP32,
    //    or contiguous packed BF16 contributions when int routed_sum exceeds half of L2.
    const std::size_t det_contrib = std::min<std::size_t>(T, 64) * K * H * sizeof(float);
    const std::size_t atomic_sum  = T * H * sizeof(float);
    const bool need_packed_bf16 =
        is_moe_int_qtype(spec.ffn.down_qtype) && (hw.l2_bytes > 0U) && (atomic_sum > (hw.l2_bytes / 2U));
    const std::size_t packed_bf16 =
        need_packed_bf16 ? (A * H * sizeof(std::uint16_t) + A * sizeof(std::int32_t) + kWsAlign) : 0U;
    routed_acc.add(std::max({det_contrib, atomic_sum, packed_bf16}));

    // 5. Shared output persists alongside routed stage; for tokens <= 256, shared expert may run
    //    concurrently on an auxiliary stream so reserve both shared temp and routed scratch.
    constexpr std::int32_t kConcurrentSharedMaxTokens = 256;
    const std::size_t sh_conc_tmp =
        (shared.kind != SharedExpertKind::None)
            ? shared_ffn_scratch_budget(shared, std::min(max_tokens, kConcurrentSharedMaxTokens))
                  .temp_bytes
            : 0U;
    const std::size_t sh_deferred =
        (shared.kind != SharedExpertKind::None)
            ? (pkt_prefix.bytes + moe_align_up(atomic_sum, kWsAlign) + kWsAlign + sh.temp_bytes)
            : 0U;
    // Dual-quantized deferred FP8 shared expert keeps only its quantized intermediate (mid_codes +
    // mid_scales) live alongside routed_acc; sh_out is not allocated in that mode.
    const std::size_t sh_live_mid =
        (shared.kind != SharedExpertKind::None)
            ? (moe_align_up(T * static_cast<std::size_t>(shared.ffn.intermediate), kWsAlign) +
               moe_align_up(T * ((static_cast<std::size_t>(shared.ffn.intermediate) + 63U) / 64U) *
                                sizeof(float),
                            kWsAlign))
            : 0U;
    return std::max(sh_deferred,
                    std::max(sh.output_bytes, sh_live_mid) +
                        std::max(sh.temp_bytes, sh_conc_tmp + routed_acc.bytes));
}

std::size_t plan_fused_moe_workspace_bytes(const FusedMoeSpec& spec, ExpertSubsetKind subset,
                                           DType output_dtype, MoeEpilogue epilogue,
                                           std::int32_t min_tokens, std::int32_t max_tokens,
                                           const ChipHardwareProfile& hw) {
    validate_fused_moe_spec(spec);
    validate_moe_subset_kind(subset);
    validate_moe_output_epilogue(output_dtype, epilogue);
    validate_moe_token_interval(min_tokens, max_tokens);

    if (subset == ExpertSubsetKind::None) {
        if (spec.shared.kind == SharedExpertKind::None && !spec.routing.has_shared_gate) { return 0; }
        WorkspaceAccumulator acc;
        std::size_t route_tmp = 0;
        if (spec.routing.has_shared_gate) {
            acc.add(static_cast<std::size_t>(max_tokens) * sizeof(float)); // persistent shared_coeff
            WorkspaceAccumulator r_acc;
            const auto TK = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(spec.routing.top_k);
            r_acc.add(TK * sizeof(std::int32_t));
            r_acc.add(TK * sizeof(float));
            r_acc.add(plan_route_tokens_workspace_bytes(spec.routing, min_tokens, max_tokens));
            route_tmp = r_acc.bytes;
        }
        const auto sh = shared_ffn_scratch_budget(spec.shared, max_tokens);
        acc.add(std::max(route_tmp, sh.output_bytes + sh.temp_bytes));
        return acc.bytes;
    }

    const auto T = static_cast<std::size_t>(max_tokens);
    const auto K = static_cast<std::size_t>(spec.routing.top_k);
    WorkspaceAccumulator acc;
    // Persistent routes + optional shared gate passed from routing stage to routed stage
    acc.add(T * K * sizeof(std::int32_t));
    acc.add(T * K * sizeof(float));
    if (spec.routing.has_shared_gate) {
        acc.add(T * sizeof(float));
    }
    const std::size_t route_scratch =
        plan_route_tokens_workspace_bytes(spec.routing, min_tokens, max_tokens);
    const std::size_t routed_scratch = plan_routed_moe_workspace_bytes(
        spec.routed, spec.shared, subset, output_dtype, epilogue, min_tokens, max_tokens, hw);
    // Router logits scratch may stay live across PDL handoff into routed_moe (including concurrent
    // shared expert scratch already accounted for inside routed_scratch), so keep them disjoint.
    acc.add(route_scratch);
    acc.add(routed_scratch);
    return acc.bytes;
}

std::size_t plan_cpu_routed_moe_workspace_bytes(const RoutedMoeSpec& spec, ExpertSubsetKind subset,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_routed_moe_spec(spec);
    validate_moe_subset_kind(subset);
    validate_moe_token_interval(min_tokens, max_tokens);
    if (subset == ExpertSubsetKind::None) { return 0; }
    const auto T = static_cast<std::size_t>(max_tokens);
    const auto H = static_cast<std::size_t>(spec.ffn.hidden);
    const auto I = static_cast<std::size_t>(spec.ffn.intermediate);
    const auto K = static_cast<std::size_t>(spec.top_k);
    const auto A = T * K;
    const auto E = static_cast<std::size_t>(spec.experts);
    // Max column-batched GateUp tasks: <= A + E (worst-case 1 task per active expert + A/4 batches).
    const std::size_t max_tasks = A;
    WorkspaceAccumulator acc;
    acc.add(T * H * sizeof(float));                       // x_f32
    acc.add(A * I * sizeof(float));                       // mid_f32
    acc.add((E + 1) * sizeof(std::int32_t));              // counts
    acc.add((E + 1) * sizeof(std::int32_t));              // offsets
    acc.add((E + 1) * sizeof(std::int32_t));              // cursors
    acc.add((E + 1) * sizeof(std::int32_t));              // active_exp
    acc.add(A * sizeof(std::int32_t));                    // sorted_tok
    acc.add(A * sizeof(float));                           // sorted_wt
    // Zero-heap host descriptors: gu_mats[E], dn_mats[E] (<= 128B/view), valid[E]*2, task_{ae,c0,cn}, tok_safe[T]
    constexpr std::size_t kMaxMatrixViewBytes = 128;
    acc.add(E * kMaxMatrixViewBytes);                     // gu_mats
    acc.add(E * kMaxMatrixViewBytes);                     // dn_mats
    acc.add(E * sizeof(std::uint8_t));                    // gu_valid
    acc.add(E * sizeof(std::uint8_t));                    // dn_valid
    acc.add(max_tasks * sizeof(std::int32_t));            // task_ae
    acc.add(max_tasks * sizeof(std::int32_t));            // task_c0
    acc.add(max_tasks * sizeof(std::int32_t));            // task_cn
    acc.add(T * sizeof(std::uint8_t));                    // tok_safe_u8
    return acc.bytes;
}

} // namespace ninfer::ops::common
