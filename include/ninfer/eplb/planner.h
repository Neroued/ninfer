#pragma once

#include "ninfer/eplb/types.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::eplb {

// Raw measurement inputs fed into the black-box 3-probe curve fitter.
struct ProbeAObservations {
    std::vector<std::uint32_t> e_grid; // 5 equidistant active-expert counts derived from (local_E, K)
    // Row-major [e_grid.size()][kProbeAnchorCount] cold median latency in microseconds.
    std::vector<double> latency_us;
};

struct ProbeBObservation {
    std::uint32_t total_tokens   = 0;
    std::uint32_t active_experts = 0;
    double latency_us            = 0.0;
};

struct ProbeCObservation {
    std::uint32_t bg_experts = 0;
    std::uint32_t n_bg       = 0;
    std::uint32_t n_hot      = 0;
    double latency_us        = 0.0;
};

struct ThreeProbeMeasurements {
    ProbeAObservations probe_a;
    std::vector<ProbeBObservation> probe_b;
    std::vector<ProbeCObservation> probe_c;
    // Optional explicit top_k for Probe C METRO alignment (0 => infer from probe_a.e_grid.front()).
    std::uint32_t top_k = 0;
    // Global token count held constant across the expert sweep at each anchor.
    // Zero denotes minimally packed routes per observation.
    std::array<std::uint32_t, kProbeAnchorCount> probe_a_tokens{};
};

// Pure-CPU universal E_grid generator derived solely from (local_experts, top_k).
[[nodiscard]] std::vector<std::uint32_t>
build_probe_a_expert_grid(std::uint32_t local_experts, std::uint32_t top_k);

// Pure-CPU black-box 3-probe fitter:
//   Probe A: full-grid least-squares slope -> PAVA isotonic regression -> n_split (1.6x t(1))
//   Probe B: equal-total-token METRO slope floor
//   Probe C + A + B: 1/y relative-weighted NNLS for (t_fixed_0, alpha_T, beta_tail >= 0)
//   Tail extrapolation: PAVA-safe OLS slope above n_knee floored by k_metro.
[[nodiscard]] CalibratedCurve fit_three_probe_curve(const ThreeProbeMeasurements& data);

// Disk cache key & JSON persistence (~/.cache/ninfer/eplb_calib/<hex>.json).
struct CalibCacheKey {
    std::string gpu_sku_fingerprint;
    std::uint32_t ep_size         = 1;
    std::uint32_t etp_size        = 1;
    std::string moe_backend_name;
    MoeLayerSignature signature{};
    std::string kernel_build_fingerprint;
};

[[nodiscard]] std::string compute_calib_cache_hash(const CalibCacheKey& key);
[[nodiscard]] std::filesystem::path resolve_calib_cache_dir(std::string_view override_dir = {});
[[nodiscard]] std::optional<CalibratedCurve>
load_calibrated_curve(const std::filesystem::path& cache_dir, const CalibCacheKey& key);
bool save_calibrated_curve(const std::filesystem::path& cache_dir, const CalibCacheKey& key,
                           const CalibratedCurve& curve);

// Sparse Top-64 co-activation statistics for one MoE layer.
struct CoactivationTable {
    std::vector<std::uint32_t> top_experts; // Sorted hot expert IDs (<= kCoactTopExperts)
    // Row-major [top_experts.size()][top_experts.size()] symmetric pair frequency (0 on diagonal).
    std::vector<double> pair_weights;

    [[nodiscard]] bool empty() const noexcept { return top_experts.empty(); }
};

// Builds initial Primary-Slot-Invariant contiguous placement (each rank holds floor/ceil(E/P)
// primary experts in slots [0..primary_count) and kInvalidSlot in extra slots).
[[nodiscard]] EplbLayerPlacement make_initial_placement(std::uint32_t layer_id,
                                                        std::uint32_t num_global_experts,
                                                        std::uint32_t ep_size,
                                                        std::uint32_t extra_slots_per_rank);

// Validates all 5 hard invariants (Primary Slot Balance, valid rank/slot bounds, unique slots).
[[nodiscard]] bool validate_placement_invariants(const EplbLayerPlacement& placement,
                                                 std::string* error_out = nullptr);

// Evaluates full cluster predicted makespan: max_r (sum_{e in r} C(r_e/ak_e) + beta_tail * max C),
// strictly using the exact ReplicaGated active_replica_count(T_step, m_e, T_wake[e]).
[[nodiscard]] double evaluate_placement_makespan_us(const EplbLayerPlacement& placement,
                                                    const CalibratedCurve& curve,
                                                    std::span<const double> expert_probs,
                                                    double step_tokens,
                                                    std::vector<double>* rank_costs_out = nullptr);

// Full two-stage placement for Unified pool (Stage A: primary balance + co-activation + swap refine;
// Stage B: full-objective replica assignment gated by 0.85 * n_split & strict makespan decrease).
[[nodiscard]] EplbLayerPlacement
plan_unified_two_stage(const EplbLayerPlacement& base_shape, const CalibratedCurve& curve,
                       std::span<const double> decode_probs, double decode_tokens,
                       std::span<const double> peak_probs, double peak_tokens,
                       const CoactivationTable& coact = {});

// Makespan-verified SplitFirst placement for PD-Prefill pool (with CostR0 fallback guarantee).
[[nodiscard]] EplbLayerPlacement
plan_pd_prefill_verified(const EplbLayerPlacement& base_shape, const CalibratedCurve& curve,
                         std::span<const double> prefill_probs, double prefill_tokens,
                         const CoactivationTable& coact = {});

// Evict cold replicas without transfers, then match disjoint rank pairs for
// primary swaps or wake-gated replicas (including replacement in occupied slots).
// Choose the best round prefix by amortized makespan gain minus wire and unpack cost.
struct IncrementalPlanOptions {
    std::uint32_t max_moves           = UINT32_MAX; // Hard transfer-slot limit.
    std::uint32_t max_parallel_rounds = 2;
    double roi_factor              = 2.0;
    std::uint32_t amort_horizon    = 256;
    double slot_tax_us             = 40.0;
    bool allow_replication         = true;
    EplbPoolMode pool_mode         = EplbPoolMode::Unified;
    double peak_tokens_for_unified = 4096.0;
    double min_relative_gain       = 0.03;
    // Optional secondary regime for Unified mixed Decode+Prefill traffic:
    // combined makespan = (1 - secondary_weight) * makespan(step_tokens)
    //                   + secondary_weight       * makespan(secondary_tokens).
    std::span<const double> secondary_probs{}; // Empty reuses primary probabilities.
    double secondary_tokens        = 0.0;
    double secondary_weight        = 0.0;
};

struct IncrementalPlanResult {
    bool accepted                = false;
    double current_makespan_us   = 0.0;
    double proposed_makespan_us  = 0.0;
    double pure_gain_us          = 0.0;
    std::uint32_t evicted_count  = 0;
    EplbMigrationPlan plan{};
};

[[nodiscard]] IncrementalPlanResult
plan_incremental_bounded(const EplbLayerPlacement& current, const CalibratedCurve& curve,
                         std::span<const double> expert_probs, double step_tokens,
                         const IncrementalPlanOptions& opts,
                         const CoactivationTable& coact = {},
                         std::uint64_t next_plan_id = 1,
                         std::uint32_t ep_group_id  = 0);

// Follow the transfer channel's per-rank dependencies in plan order. Each round
// contains disjoint pairs and keeps both directions of a swap together.
struct TransferAction {
    std::uint16_t src_rank       = 0;
    std::uint32_t src_slot       = 0;
    std::uint16_t dst_rank       = 0;
    std::uint32_t dst_slot       = 0;
    std::uint32_t logical_expert = 0;
    bool is_swap_partner         = false;
};

struct TransferRound {
    std::vector<TransferAction> actions;
};

[[nodiscard]] std::vector<TransferRound> build_transfer_rounds(const EplbMigrationPlan& plan);

// Fast-ring domain drift detector: mean cosine similarity over the back 2/3 layers.
[[nodiscard]] double compute_back_two_thirds_cosine(
    std::span<const std::vector<double>> prev_layer_probs,
    std::span<const std::vector<double>> cur_layer_probs);

// Packs device routing tables (bit-exact across DenseAgRs and VarlenA2A).
struct PackedLayerRoutingTables {
    std::vector<std::uint32_t> logical_to_physical; // [E] (kInvalidSlot if absent on ep_rank)
    std::vector<std::uint32_t> local_replica_meta;  // [E] packed U32 for ReplicaGated
    std::vector<EplbA2aHeader> a2a_headers;         // [E] packed 8B headers for VarlenA2A
    std::vector<std::uint16_t> a2a_owner_ranks;     // [sum m_e] ordered EP ranks
};

[[nodiscard]] PackedLayerRoutingTables
pack_layer_routing_tables(const EplbLayerPlacement& placement, std::uint32_t ep_rank);

} // namespace ninfer::eplb
