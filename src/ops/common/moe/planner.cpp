#include "ops/common/moe/planner.h"
#include "ops/common/moe/operands.h"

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

std::size_t shared_ffn_scratch_bytes(const SharedExpertSpec& shared, std::int32_t tokens) noexcept {
    if (shared.kind == SharedExpertKind::None) { return 0; }
    WorkspaceAccumulator acc;
    // Intermediate activated hidden [I_s, T] in FP32 or BF16 + optional quantized input/mid + output [H, T]
    acc.add(static_cast<std::size_t>(shared.ffn.intermediate) * tokens * sizeof(float));
    acc.add(static_cast<std::size_t>(shared.ffn.hidden) * tokens * sizeof(std::uint16_t));
    // Optional prequantized input/mid codes+scales
    acc.add(static_cast<std::size_t>(shared.ffn.hidden) * tokens * 2);
    acc.add(static_cast<std::size_t>(shared.ffn.intermediate) * tokens * 2);
    return acc.bytes;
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

std::uint64_t select_moe_token_packet_tag(const RoutedMoeSpec& consumer) noexcept {
    const auto qt  = consumer.ffn.gate_up_qtype;
    const auto pol = consumer.ffn.gate_up_policy;
    if ((qt == QType::FP8_E4M3FN_BLOCK128X128_BF16 || qt == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
         qt == QType::FP8_E4M3FN_BLOCK64X64_BF16 || qt == QType::FP8_E4M3FN_ROW_BF16) &&
        pol != ActivationPolicy::A16Only) {
        return kMoePacketTagFp8Group128;
    }
    if (qt == QType::MXFP8 && pol != ActivationPolicy::A16Only) {
        return kMoePacketTagMxfp8;
    }
    if ((qt == QType::NVFP4 || qt == QType::NVFP4_MUL) && pol == ActivationPolicy::AllowA4) {
        return kMoePacketTagNvfp4;
    }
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

MoeTokenPacketPlan plan_moe_token_packet_common(const MoeRoutingSpec& routing,
                                                const RoutedMoeSpec& consumer,
                                                std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    validate_moe_routing_spec(routing);
    validate_routed_moe_spec(consumer);
    validate_moe_token_interval(min_tokens, max_tokens);
    if (routing.hidden != consumer.ffn.hidden || routing.experts != consumer.experts ||
        routing.top_k != consumer.top_k) {
        throw std::invalid_argument("plan_moe_token_packet: routing and consumer geometry disagree");
    }
    const auto tag    = select_moe_token_packet_tag(consumer);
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

    if (subset == ExpertSubsetKind::None) {
        return shared_ffn_scratch_bytes(shared, max_tokens);
    }

    const auto T = static_cast<std::size_t>(max_tokens);
    const auto H = static_cast<std::size_t>(spec.ffn.hidden);
    const auto I = static_cast<std::size_t>(spec.ffn.intermediate);
    const auto E = static_cast<std::size_t>(spec.experts);
    const auto K = static_cast<std::size_t>(spec.top_k);
    const auto A = T * K; // max active assignments

    WorkspaceAccumulator acc;

    // 1. Grouping metadata: counts[E], offsets[E+1], cursors[E], assignments[A],
    //    token_ids[A], weights[A], job_experts[max_jobs], job_col_starts[max_jobs],
    //    job_col_counts[max_jobs], job_meta[16].
    //    For TileN >= 16, max_jobs <= A / 16 + E + 16.
    const std::size_t max_jobs = (A / 8) + E + 32;
    acc.add((E + 1) * sizeof(std::int32_t)); // counts
    acc.add((E + 1) * sizeof(std::int32_t)); // offsets
    acc.add((E + 1) * sizeof(std::int32_t)); // cursors
    acc.add(A * sizeof(std::int32_t));       // sorted_assign (orig k + t * K)
    acc.add(A * sizeof(std::int32_t));       // sorted_tokens
    acc.add(A * sizeof(float));              // sorted_weights
    acc.add(max_jobs * sizeof(std::int32_t)); // job_experts
    acc.add(max_jobs * sizeof(std::int32_t)); // job_starts
    acc.add(max_jobs * sizeof(std::int32_t)); // job_counts
    acc.add(32 * sizeof(std::int32_t));       // header counters (num_jobs, total_assign, min/max/active)

    // 2. Unpacked routes & BF16/quantized input staging (covers MoeTokenPacket unpack + A8/A4 quant)
    acc.add(A * sizeof(std::int32_t));               // optional unpacked route ids
    acc.add(A * sizeof(float));                      // optional unpacked route weights
    acc.add(T * H * sizeof(std::uint16_t));          // optional unpacked BF16 x (or A8/A4 input codes)
    acc.add(T * ((H + 15) / 16) * sizeof(float));    // worst-case input scales (FP32 per-128 or E4M3 per-16)
    if (spec.ffn.gate_up_qtype == QType::NVFP4 || spec.ffn.gate_up_qtype == QType::NVFP4_MUL) {
        acc.add(A * (H / 2));                        // TMA sorted input NVFP4 codes
        acc.add(A * moe_align_up((H + 15) / 16, 16));// TMA sorted input NVFP4 scales (16B aligned)
    }

    // 3. Intermediate gate_up -> activation output [I, A] (BF16 or quantized codes + scales)
    //    In A16/BF16/Q4-Q8 paths: BF16 [I, A] (or FP32 for small T <= 16 decode).
    //    In A8/A4 grouped MMA paths: quantized codes [I, A] + scales.
    const std::size_t mid_bf16  = A * I * sizeof(std::uint16_t);
    const std::size_t mid_fp32_small = std::min<std::size_t>(T, 32) * K * I * sizeof(float);
    acc.add(std::max(mid_bf16, mid_fp32_small));
    acc.add(A * ((I + 15) / 16) * sizeof(float)); // worst-case mid scales

    // 4. Reduction / combine buffer:
    //    Small/medium T: deterministic contributions [H, A] FP32 (up to T=64) or atomic routed_sum [H, T] FP32.
    //    For groupwise-int when routed_sum exceeds half of L2, contiguous packed BF16 contributions
    //    avoid scattered L2-thrashing atomics while cutting bandwidth 2x vs FP32 contributions.
    const std::size_t det_contrib = std::min<std::size_t>(T, 64) * K * H * sizeof(float);
    const std::size_t atomic_sum  = T * H * sizeof(float);
    const auto is_int_q = [](QType q) noexcept {
        return q == QType::Q4_G64_FP16 || q == QType::Q5_G64_FP16 ||
               q == QType::Q6_G64_FP16 || q == QType::Q8_G32_FP16;
    };
    const bool need_packed_bf16 =
        is_int_q(spec.ffn.down_qtype) && (hw.l2_bytes > 0U) && (atomic_sum > (hw.l2_bytes / 2U));
    const std::size_t packed_bf16 =
        need_packed_bf16 ? (A * H * sizeof(std::uint16_t) + A * sizeof(std::int32_t) + kWsAlign) : 0U;
    acc.add(std::max({det_contrib, atomic_sum, packed_bf16}));

    // 5. Shared expert scratch (disjoint or sequential)
    acc.add(shared_ffn_scratch_bytes(shared, max_tokens));

    return acc.bytes;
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
        if (spec.shared.kind == SharedExpertKind::None) { return 0; }
        WorkspaceAccumulator acc;
        if (spec.routing.has_shared_gate) {
            acc.add(static_cast<std::size_t>(max_tokens) * sizeof(float));
        }
        acc.add(shared_ffn_scratch_bytes(spec.shared, max_tokens));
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
    acc.add(std::max(route_scratch, routed_scratch));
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
    WorkspaceAccumulator acc;
    // FP32 converted input [H, T] + per-assignment intermediate [I, A] + output accum [H, T] + grouping
    acc.add(T * H * sizeof(float));
    acc.add(A * I * sizeof(float));
    acc.add(T * H * sizeof(float));
    acc.add(A * sizeof(std::int32_t) * 4);
    acc.add(static_cast<std::size_t>(spec.experts + 1) * sizeof(std::int32_t) * 4);
    return acc.bytes;
}

} // namespace ninfer::ops::common
