#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::eplb {

inline constexpr std::size_t kMaxSlotPlanes        = 12;
inline constexpr std::size_t kProbeAnchorCount     = 16;
inline constexpr std::uint32_t kCoactSampleTokens  = 4;
inline constexpr std::uint32_t kCoactTopExperts    = 64;
inline constexpr std::uint32_t kInvalidSlot        = UINT32_MAX;
inline constexpr std::uint8_t kReplicaAbsent       = 0xFFU;

inline constexpr std::array<std::uint32_t, kProbeAnchorCount> kProbeAnchors = {
    1U, 2U, 4U, 8U, 12U, 16U, 24U, 32U, 48U, 64U, 96U, 128U, 192U, 256U, 384U, 512U,
};

enum class EplbMode : std::uint8_t {
    Off  = 0,
    Auto = 1,
    On   = 2,
};

enum class EplbPoolMode : std::uint8_t {
    Auto      = 0,
    Unified   = 1,
    PdPrefill = 2,
    PdDecode  = 3,
};

struct EplbConfig {
    EplbMode mode                     = EplbMode::Off;
    EplbPoolMode pool_mode            = EplbPoolMode::Auto;
    // -1 = auto by pool_mode (Unified=2, PdPrefill=2, PdDecode=0); >=0 = explicit extra slots/rank.
    std::int32_t extra_slots_per_rank = -1;
    std::uint32_t slow_window_steps   = 128;
    std::uint32_t fast_window_steps   = 64;
    double drift_cosine_threshold     = 0.72;
    double ema_alpha_slow             = 0.55;
    double ema_alpha_drift            = 0.85;
    std::uint32_t max_moves_per_layer = 8;
    // <= 0 = auto (2.0 intra-node, 3.0 cross-node).
    double roi_factor                 = 0.0;
    std::uint32_t amort_horizon_steps = 256;
    std::size_t step_chunk_bytes      = std::size_t{2} << 20; // 2 MiB/step pacing
    std::string calib_cache_dir{};                            // Empty => ~/.cache/ninfer/eplb_calib
    bool enable_calibration           = true;
    // Optional explicit per-slot tax override in microseconds (<= 0 => auto from fabric profile).
    double slot_tax_us_override       = 0.0;

    [[nodiscard]] std::uint32_t resolved_extra_slots(ServingRole role) const noexcept {
        if (extra_slots_per_rank >= 0) {
            return static_cast<std::uint32_t>(extra_slots_per_rank);
        }
        const EplbPoolMode resolved = resolve_pool_mode(role);
        switch (resolved) {
        case EplbPoolMode::Unified:
        case EplbPoolMode::PdPrefill:
            return 2U;
        case EplbPoolMode::PdDecode:
        case EplbPoolMode::Auto:
            return 0U;
        }
        return 0U;
    }

    [[nodiscard]] EplbPoolMode resolve_pool_mode(ServingRole role) const noexcept {
        if (pool_mode != EplbPoolMode::Auto) { return pool_mode; }
        switch (role) {
        case ServingRole::PrefillOnly:
            return EplbPoolMode::PdPrefill;
        case ServingRole::DecodeOnly:
            return EplbPoolMode::PdDecode;
        case ServingRole::Unified:
            return EplbPoolMode::Unified;
        }
        return EplbPoolMode::Unified;
    }

    friend bool operator==(const EplbConfig&, const EplbConfig&) = default;
};

// Packed 8-byte per-expert header consumed by EpVarlenA2aMoeBackend dispatch kernels.
// Bit-exact t_wake_div8 matches local_replica_meta_dev so DenseAgRs and VarlenA2A are strictly bijective.
struct alignas(8) EplbA2aHeader {
    std::uint32_t owner_offset = 0; // Starting offset into a2a_owner_ranks_dev[]
    std::uint8_t max_r         = 1; // Total active+dormant replicas for logical expert e (>= 1)
    std::uint8_t flags         = 0; // Reserved (0)
    std::uint16_t t_wake_div8  = 0; // T_wake = uint32(t_wake_div8) << 3; 0 => always open
};
static_assert(sizeof(EplbA2aHeader) == 8);

// Non-owning device pointer view passed per MoE layer via comm::MoeDispatchInput::eplb_view.
// All pointers remain constant for the lifetime of the ModelInstance (zero CUDA Graph recapture).
struct MoeLayerEplbView {
    const std::uint32_t* local_replica_meta_dev   = nullptr; // Device U32[E] for ReplicaGated
    const EplbA2aHeader* a2a_route_header_dev     = nullptr; // Device EplbA2aHeader[E] for VarlenA2A
    const std::uint16_t* a2a_owner_ranks_dev      = nullptr; // Device U16[capacity] (EP rank ids)
    const std::uint32_t* global_active_tokens_dev = nullptr; // Device U32[1] step-level global tokens
    std::uint32_t num_global_experts              = 0;
    std::uint32_t owner_ranks_capacity            = 0;
    std::uint64_t epoch                           = 0;
    std::int32_t device_id                        = -1;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return num_global_experts > 0U && local_replica_meta_dev != nullptr &&
               a2a_route_header_dev != nullptr && a2a_owner_ranks_dev != nullptr &&
               global_active_tokens_dev != nullptr;
    }
};

// Bit-exact encoding/decoding helpers shared across GPU kernels, CPU reference, and L2 planner.
[[nodiscard]] constexpr std::uint16_t encode_t_wake_div8(std::uint32_t t_wake) noexcept {
    if (t_wake == 0U) { return 0U; }
    const std::uint32_t div8 = (t_wake + 7U) >> 3;
    return div8 > 0xFFFFU ? static_cast<std::uint16_t>(0xFFFFU)
                          : static_cast<std::uint16_t>(div8);
}

[[nodiscard]] constexpr std::uint32_t decode_t_wake(std::uint16_t t_wake_div8) noexcept {
    return static_cast<std::uint32_t>(t_wake_div8) << 3;
}

[[nodiscard]] constexpr std::uint32_t pack_replica_meta(std::uint8_t my_idx, std::uint8_t max_r,
                                                        std::uint32_t t_wake) noexcept {
    const std::uint32_t d8 = encode_t_wake_div8(t_wake);
    return static_cast<std::uint32_t>(my_idx) | (static_cast<std::uint32_t>(max_r) << 8) |
           (d8 << 16);
}

[[nodiscard]] constexpr std::uint32_t active_replica_count(std::uint32_t global_tokens,
                                                           std::uint32_t max_r,
                                                           std::uint32_t t_wake) noexcept {
    if (max_r <= 1U) { return 1U; }
    if (t_wake == 0U) { return max_r; }
    const std::uint32_t scaled = 1U + (global_tokens / t_wake);
    return scaled < max_r ? scaled : max_r;
}

// Immutable per-layer MoE signature used as the calibration deduplication and disk cache key.
struct MoeLayerSignature {
    QType gate_up_format                = QType::BF16;
    QuantLayout gate_up_layout          = QuantLayout::Contiguous;
    QType down_format                   = QType::BF16;
    QuantLayout down_layout             = QuantLayout::Contiguous;
    std::uint32_t prepared_storage_tag  = 0; // 0 = raw, nonzero = target panel tag
    std::uint32_t hidden_size           = 0;
    std::uint32_t local_inter_size      = 0; // intermediate_size / etp_size
    std::uint32_t global_experts        = 0;
    std::uint32_t top_k                 = 0;
    bool split_gate_up                  = false; // true for 3-matrix banks (w1 + w3 + w2, e.g. EXL3)
    bool has_matrix_scales              = false;
    std::size_t slot_bytes              = 0; // exact sum of all planes for 1 physical expert slot

    friend bool operator==(const MoeLayerSignature&, const MoeLayerSignature&) = default;
};

// One contiguous plane inside a physical expert slot (base + slot * slot_stride, exact_bytes).
struct ExpertSlotPlane {
    std::byte* base           = nullptr;
    std::uint64_t slot_stride = 0;
    std::size_t exact_bytes   = 0;
    MemoryKind memory_kind    = MemoryKind::Device;
    std::int32_t device_id    = -1;

    [[nodiscard]] std::byte* slot_ptr(std::uint32_t slot) const noexcept {
        return base + static_cast<std::size_t>(slot) * static_cast<std::size_t>(slot_stride);
    }
};

// Complete multi-plane mutable payload descriptor for 1 MoE layer on 1 EP rank.
// Covers gate_up (+ optional up) + down across codes / high / scales / matrix_scales.
struct ExpertSlotPayload {
    std::array<ExpertSlotPlane, kMaxSlotPlanes> planes{};
    std::uint32_t plane_count  = 0;
    std::uint32_t slot_count   = 0; // Total allocated physical slots on this rank (E_local + R)
    std::size_t slot_bytes     = 0; // Packed ExpertSlotPacket payload bytes (sum of exact_bytes)
    std::int32_t device_id     = -1;

    [[nodiscard]] bool valid() const noexcept {
        return plane_count > 0U && plane_count <= kMaxSlotPlanes && slot_count > 0U &&
               slot_bytes > 0U;
    }
};

// Calibrated per-signature MoE execution cost curve (in microseconds).
struct CalibratedCurve {
    std::array<double, kProbeAnchorCount> xs = {
        1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0,
    };
    std::array<double, kProbeAnchorCount> t_hat{};
    double t_fixed_0  = 0.0; // Base launch/fixed overhead (us)
    double alpha_T    = 0.0; // Linear per-step token coefficient (us/token)
    double beta_tail  = 0.0; // Tail-wave max-expert multiplier (>= 0)
    double n_knee     = 64.0;
    double tail_slope = 0.0; // Compute-bound extrapolation slope above xs.back() (us/token)
    double k_metro    = 0.0; // Probe B equal-token METRO slope floor (us/token)
    double n_split    = 128.0;

    // Adjacent latency differences can be zero at low occupancy. A monotone curve
    // with a positive tail still supplies a measured marginal cost at larger loads.
    [[nodiscard]] bool valid() const noexcept {
        return t_hat.front() >= 0.0 && t_hat.back() > 0.0 && n_split >= 1.0;
    }

    [[nodiscard]] double eval_expert(double n) const noexcept {
        if (n <= 0.0) { return 0.0; }
        if (n <= xs[0]) { return t_hat[0]; }
        if (n >= xs.back()) {
            return t_hat.back() + std::max(0.0, tail_slope) * (n - xs.back());
        }
        for (std::size_t i = 1; i < kProbeAnchorCount; ++i) {
            if (n <= xs[i]) {
                const double span = xs[i] - xs[i - 1];
                const double frac = span > 0.0 ? (n - xs[i - 1]) / span : 0.0;
                return t_hat[i - 1] + frac * (t_hat[i] - t_hat[i - 1]);
            }
        }
        return t_hat.back();
    }

    // Poisson conditional expectation cost C(r) = (1 - e^{-r}) * t_hat(r / (1 - e^{-r})).
    [[nodiscard]] double expected_expert_cost(double expected_hits) const noexcept {
        if (expected_hits <= 0.0) { return 0.0; }
        if (expected_hits < 1e-6) { return expected_hits * t_hat[0]; }
        const double p_active = -std::expm1(-expected_hits);
        const double cond_n   = expected_hits / p_active;
        return p_active * eval_expert(cond_n);
    }
};

// Complete logical <-> physical placement state of one MoE layer across all EP ranks.
struct EplbLayerPlacement {
    std::uint32_t layer_id             = 0;
    std::uint32_t ep_size              = 1;
    std::uint32_t num_global_experts   = 0;
    std::uint32_t extra_slots_per_rank = 0;
    std::uint64_t epoch                = 0;
    // Per logical expert e: ordered list of owning EP ranks (index 0 = primary, 1..m-1 = replicas).
    std::vector<std::vector<std::uint16_t>> expert_owners;
    // Per logical expert e: replica wake threshold T_wake (0 = always open, aligned to 8).
    std::vector<std::uint32_t> expert_t_wake;
    // Per EP rank r: physical slot -> logical expert ID (kInvalidSlot if slot is unused).
    // Slots [0 .. primary_slots(r)) strictly hold primary experts (Primary Slot Balance Invariant).
    // Slots [primary_slots(r) .. primary_slots(r) + extra_slots_per_rank) strictly hold replicas.
    std::vector<std::vector<std::uint32_t>> rank_slot_to_expert;
};

enum class EplbMoveKind : std::uint8_t {
    SwapPrimary  = 0, // Bidirectional 1-for-1 primary swap between (rank_a, slot_a) and (rank_b, slot_b)
    Replicate    = 1, // Unidirectional copy of logical_expert_a from (rank_a, slot_a) -> (rank_b, slot_b)
    EvictReplica = 2, // Zero-transfer metadata-only release of replica at (rank_b, slot_b)
};

struct EplbSlotMove {
    EplbMoveKind kind            = EplbMoveKind::SwapPrimary;
    std::uint32_t logical_expert_a = 0;
    std::uint16_t rank_a         = 0;
    std::uint32_t slot_a         = 0;
    std::uint32_t logical_expert_b = 0; // Used by SwapPrimary (expert leaving rank_b)
    std::uint16_t rank_b         = 0;
    std::uint32_t slot_b         = 0;

    friend bool operator==(const EplbSlotMove&, const EplbSlotMove&) = default;
};

// One atomic single-layer migration plan broadcast over ControlBus and executed in lockstep.
struct EplbMigrationPlan {
    std::uint64_t plan_id       = 0;
    std::uint32_t ep_group_id   = 0;
    std::uint32_t layer_id      = 0;
    std::uint64_t target_epoch  = 0;
    std::uint32_t transfer_slots = 0; // Count of physical slot transfers (Swap=2, Replicate=1, Evict=0)
    double expected_gain_us     = 0.0;
    std::vector<EplbSlotMove> moves;
    // Complete post-commit routing state for this layer so all ranks apply identically with zero drift.
    std::vector<std::vector<std::uint16_t>> next_expert_owners;
    std::vector<std::uint32_t> next_expert_t_wake;
    // Per EP rank r: updated slot -> logical expert mapping for this layer.
    std::vector<std::vector<std::uint32_t>> next_rank_slot_to_expert;

    [[nodiscard]] bool empty() const noexcept { return moves.empty(); }
};

// Piggybacked on CollectiveEnvelope so every rank in an ep_group acts in strict lockstep.
struct EplbStepDirective {
    std::uint32_t ep_group_id    = 0;
    std::uint64_t launch_plan_id = 0; // Non-zero when launch_plan is attached
    std::uint64_t commit_plan_id = 0; // Non-zero => atomically commit this ready plan before step
    std::uint64_t abort_plan_id  = 0; // Non-zero => discard this pending plan in lockstep
    bool has_launch_plan         = false;
    EplbMigrationPlan launch_plan{};
};

// Piggybacked on StepOutcome from every worker rank back to Leader.
struct EplbAckState {
    bool active                  = false;
    std::uint32_t ep_group_id    = 0;
    std::uint64_t ready_plan_id  = 0; // Non-zero when this rank's transfer for plan_id finished
    std::uint64_t failed_plan_id = 0; // Non-zero when this rank's transfer failed (triggers lockstep abort)
    bool has_proposed_plan       = false;
    EplbMigrationPlan proposed_plan{}; // Only emitted by ep_rank == 0 when a window yields a plan
};

struct EplbRuntimeStats {
    std::uint64_t steps_observed      = 0;
    std::uint64_t slow_windows        = 0;
    std::uint64_t fast_drifts         = 0;
    std::uint64_t plans_proposed      = 0;
    std::uint64_t plans_committed     = 0;
    std::uint64_t plans_aborted       = 0;
    std::uint64_t slots_transferred   = 0;
    std::uint64_t primary_swaps        = 0;
    std::uint64_t replicas_created     = 0;
    std::uint64_t replicas_evicted    = 0;
    std::uint64_t calib_cache_hits    = 0;
    std::uint64_t calib_cache_misses  = 0;
    double last_drift_cosine          = 1.0;
    double calibrated_slot_tax_us     = 0.0;
};

} // namespace ninfer::eplb
