#pragma once

#include "ninfer/core/layout.h"
#include "ninfer/ops/linear_attention/types.h"
#include "common/linear_attention/operands.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {

// Pure-CPU byte sizes of SM12x Register-Direct chunk packets (exact 256B multiples).
inline constexpr std::size_t kGdnQkChunkBytes      = 8192;  // 2 * 16 * 128 * 2B
inline constexpr std::size_t kGdnControlChunkBytes = 2304;  // (2*16*16 + 4*16) * 4B
inline constexpr std::size_t kKdaChunkBytes        = 14848; // (3*16*128*2) + (128*4) + (2*16*16*4)

// Pure-Device ragged chunk metadata structs (shared host layout & GPU kernel ABI).
struct alignas(64) RaggedChunkHeader {
    std::int32_t num_short       = 0;
    std::int32_t num_chunked     = 0;
    std::int32_t total_chunks    = 0;
    std::int32_t max_chunked_len = 0;
};

struct alignas(16) RaggedChunkEntry {
    std::int32_t segment     = 0;
    std::int32_t first_chunk = 0;
    std::int32_t num_chunks  = 0;
    std::int32_t token_begin = 0;
};

struct LinearChunkPolicy {
    std::int32_t first_chunked_tokens = 16;   // Segments with length >= this take chunked path
    std::size_t l2_window_budget      = 0;    // Max chunk-packet bytes per L2-resident window
    std::int32_t min_window_chunks    = 4;
    std::int32_t max_window_chunks    = 256;
};

struct LinearChunkWorkspacePlan {
    std::int32_t window_chunks  = 0;
    std::int32_t max_chunks     = 0;
    bool needs_chunked          = false;
    bool needs_multi_window     = false;
    bool needs_fp32_carry       = false;
    std::int32_t carry_slots    = 0; // 0, 1 (single-seq), or 2 (ragged ping-pong)

    LayoutRegion qk_packets{};      // GDN only
    LayoutRegion control_packets{}; // GDN control packets, or KDA unified Chunk packets
    LayoutRegion fp32_carry{};      // Optional FP32 carry state across multi-window BF16 splits
    LayoutRegion ragged_header{};   // Ragged only: RaggedChunkHeader
    LayoutRegion short_segments{};  // Ragged only: int32[max_seqs]
    LayoutRegion chunked_entries{}; // Ragged only: RaggedChunkEntry[max_seqs]
    std::size_t total_bytes = 0;
};

[[nodiscard]] inline std::int32_t chunk_count_for_tokens(std::int32_t tokens) noexcept {
    return tokens > 0 ? div_up(tokens, kLinearChunkSize) : 0;
}

// Exact mathematically tight upper bound on total 16-token chunks across at most `num_seqs`
// ragged segments summing to `total_tokens`, where only segments of length >= `first_chunked`
// enter the chunked path. Monotonic in both `total_tokens` and `num_seqs`.
[[nodiscard]] inline std::int32_t max_ragged_chunks(std::int32_t total_tokens,
                                                    std::int32_t num_seqs,
                                                    std::int32_t first_chunked) noexcept {
    if (total_tokens < first_chunked || num_seqs <= 0 || first_chunked <= 0) { return 0; }
    const std::int64_t m_max =
        std::min<std::int64_t>(num_seqs, static_cast<std::int64_t>(total_tokens) / first_chunked);
    if (m_max <= 0) { return 0; }
    return static_cast<std::int32_t>(
        (static_cast<std::int64_t>(total_tokens) + m_max * (kLinearChunkSize - 1)) /
        kLinearChunkSize);
}

[[nodiscard]] inline std::size_t
bytes_per_chunk_for_kind(LinearReplayKind kind, LinearAttentionGeometry geom) noexcept {
    if (kind == LinearReplayKind::Gdn) {
        return static_cast<std::size_t>(geom.qk_heads) * kGdnQkChunkBytes +
               static_cast<std::size_t>(geom.value_heads) * kGdnControlChunkBytes;
    }
    return static_cast<std::size_t>(geom.value_heads) * kKdaChunkBytes;
}

[[nodiscard]] inline std::int32_t compute_l2_window_chunks(LinearReplayKind kind,
                                                           LinearAttentionGeometry geom,
                                                           const LinearChunkPolicy& policy) {
    const std::size_t per_chunk = bytes_per_chunk_for_kind(kind, geom);
    if (per_chunk == 0 || policy.l2_window_budget == 0) { return policy.max_window_chunks; }
    const std::size_t raw = policy.l2_window_budget / per_chunk;
    const auto clamped    = std::clamp<std::int64_t>(static_cast<std::int64_t>(raw),
                                                     policy.min_window_chunks,
                                                     policy.max_window_chunks);
    return static_cast<std::int32_t>(clamped);
}

[[nodiscard]] inline LinearChunkWorkspacePlan
plan_linear_chunk_workspace(LinearReplayKind kind, LinearAttentionGeometry geom,
                            std::int32_t max_tokens, std::int32_t max_seqs, bool is_ragged,
                            DType state_dtype, const LinearChunkPolicy& policy) {
    LinearChunkWorkspacePlan plan{};
    const std::int32_t total_chunks =
        is_ragged ? max_ragged_chunks(max_tokens, max_seqs, policy.first_chunked_tokens)
                  : (max_tokens >= policy.first_chunked_tokens ? chunk_count_for_tokens(max_tokens)
                                                               : 0);
    plan.max_chunks = total_chunks;
    if (total_chunks == 0) { return plan; }

    plan.needs_chunked     = true;
    const std::int32_t cap = compute_l2_window_chunks(kind, geom, policy);
    plan.window_chunks     = std::min(total_chunks, cap);
    plan.needs_multi_window = total_chunks > plan.window_chunks;
    plan.needs_fp32_carry   = plan.needs_multi_window && (state_dtype == DType::BF16);
    plan.carry_slots        = plan.needs_fp32_carry ? (is_ragged ? 2 : 1) : 0;

    LayoutBuilder builder;
    if (kind == LinearReplayKind::Gdn) {
        const std::size_t qk_bytes = static_cast<std::size_t>(geom.qk_heads) *
                                     static_cast<std::size_t>(plan.window_chunks) *
                                     kGdnQkChunkBytes;
        const std::size_t ctrl_bytes = static_cast<std::size_t>(geom.value_heads) *
                                       static_cast<std::size_t>(plan.window_chunks) *
                                       kGdnControlChunkBytes;
        plan.qk_packets      = builder.add(qk_bytes, 256, "gdn.qk_packets");
        plan.control_packets = builder.add(ctrl_bytes, 256, "gdn.ctrl_packets");
    } else {
        const std::size_t pkt_bytes = static_cast<std::size_t>(geom.value_heads) *
                                      static_cast<std::size_t>(plan.window_chunks) *
                                      kKdaChunkBytes;
        plan.control_packets = builder.add(pkt_bytes, 256, "kda.packets");
    }

    if (plan.carry_slots > 0) {
        const std::size_t one_state_fp32 = static_cast<std::size_t>(geom.value_heads) *
                                           static_cast<std::size_t>(geom.value_dim) *
                                           static_cast<std::size_t>(geom.key_dim) * sizeof(float);
        plan.fp32_carry = builder.add(static_cast<std::size_t>(plan.carry_slots) * one_state_fp32,
                                      256, "linear.fp32_carry");
    }

    if (is_ragged) {
        plan.ragged_header = builder.add(sizeof(RaggedChunkHeader), 64, "linear.ragged_header");
        plan.short_segments =
            builder.add(static_cast<std::size_t>(max_seqs) * sizeof(std::int32_t), 64,
                        "linear.short_segs");
        plan.chunked_entries =
            builder.add(static_cast<std::size_t>(max_seqs) * sizeof(RaggedChunkEntry), 64,
                        "linear.chunked_entries");
    }

    plan.total_bytes = builder.finish(256, "LinearChunkWorkspace");
    return plan;
}

// Target-agnostic physical value-tile selector for Register-Direct chunk recurrence (DV in {8,16,32,64}).
// Tail-latency SM wave model balancing CTA residency, Tensor Core throughput, and packet re-reads.
[[nodiscard]] inline std::int32_t
select_register_chunk_value_tile(std::int32_t value_heads, std::int32_t active_seqs,
                                 std::int32_t sm_count, bool is_kda,
                                 std::int32_t max_seq_chunks = 0,
                                 bool is_fp32_state = false) noexcept {
    const std::int64_t heads =
        static_cast<std::int64_t>(value_heads) * std::max<std::int32_t>(1, active_seqs);
    const std::int64_t sms = std::max<std::int64_t>(1, sm_count);
    (void)is_fp32_state;

    struct TileCost {
        std::int32_t dv;
        std::int32_t resident; // SMEM-limited resident CTAs/SM (DV=64 -> 1; DV<=32 -> 2)
        double one_ns;         // per-chunk service time with 1 CTA/SM
        double full_ns;        // per-chunk service time with 2 CTAs/SM sharing SM resources
    };
    const TileCost gdn_costs[4] = {
        {64, 1, 884.0, 884.0},
        {32, 2, 530.0, 912.0},
        {16, 2, 486.0, 812.0},
        {8,  2, 463.0, 621.0},
    };
    const TileCost kda_costs[4] = {
        {64, 1, 980.0, 980.0},
        {32, 2, 620.0, 1080.0},
        {16, 2, 580.0, 960.0},
        {8,  2, 560.0, 780.0},
    };
    const TileCost* table = is_kda ? kda_costs : gdn_costs;

    std::int32_t best_dv = 64;
    double best_cost     = 1e30;
    for (int i = 0; i < 4; ++i) {
        const TileCost& tc        = table[i];
        const std::int64_t blocks = heads * (128 / tc.dv);
        const std::int64_t cap    = sms * tc.resident;
        const std::int64_t waves  = blocks / cap;
        const std::int64_t rem    = blocks % cap;
        double cost               = static_cast<double>(waves) * tc.full_ns;
        if (rem > 0) {
            if (rem > sms) {
                const double frac =
                    static_cast<double>(rem - sms) / static_cast<double>(sms);
                cost += tc.one_ns + frac * (tc.full_ns - tc.one_ns);
            } else {
                cost += tc.one_ns;
            }
        }
        // Strict '<' preserves wider DV on ties to minimize packet re-read amplification.
        if (cost < best_cost) {
            best_cost = cost;
            best_dv   = tc.dv;
        }
    }
    // On high-SM GPUs with long sequences (T >= 1024 -> >= 64 chunks), DV=64 halves packet reloads
    // when DV=32 would spill past 1 CTA/SM.
    if (!is_kda && sms > 64 && max_seq_chunks >= 64 && best_dv == 32 && heads * 4 > sms) {
        return 64;
    }
    return best_dv;
}

// Default L2 window policy derived purely from ChipHardwareProfile (overridable per target).
[[nodiscard]] inline LinearChunkPolicy
default_chunk_policy(LinearReplayKind kind, const ChipHardwareProfile& hw) noexcept {
    LinearChunkPolicy p{};
    p.first_chunked_tokens = (kind == LinearReplayKind::Kda) ? 12 : 16;
    // Use ~60% of L2 for chunk packets so Prepare -> Recurrence packets stay L2-resident
    // while minimizing multi-window state reloads on long sequences.
    p.l2_window_budget  = static_cast<std::size_t>(static_cast<double>(hw.l2_bytes) * 0.60);
    p.min_window_chunks = 8;
    p.max_window_chunks = (kind == LinearReplayKind::Kda) ? 160 : 256;
    return p;
}

} // namespace ninfer::ops::common
