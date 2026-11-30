#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ninfer {

enum class CommunicationPolicy : std::uint8_t { Nccl, Native, Auto };

// Controls Coordinator <-> Worker control-plane transport selection.
// Auto uses lock-free SHM rings + eventfd for same-node workers and TCP for cross-node workers.
enum class ControlTransportPolicy : std::uint8_t { Auto = 0, Tcp = 1, Shm = 2 };

// Execution role of a DP replica in unified or Prefill/Decode disaggregated deployments.
enum class ReplicaRole : std::uint8_t {
    Unified = 0,
    Prefill = 1,
    Decode  = 2,
};

// Controls expert parallelism for MTP draft layers when ep > tp (coupled domain).
enum class MtpExpertPolicy : std::uint8_t { Auto, ReplicaLocal, CoupledDomain };

// Configurable ClusterRouter joint cost-model weights & physical cost scales (ms).
struct ClusterRoutingOptions {
    double alpha_saved_prefill       = 1.0;
    double beta_queue_wait           = 1.0;
    double gamma_kv_pressure         = 1.0;
    double delta_ep_skew             = 1.0;
    double prefill_ms_per_token      = 0.01;
    double host_prefix_discount      = 0.70;
    double active_request_wait_ms    = 25.0;
    double load_convex_penalty_ms    = 120.0;
    double kv_pressure_scale_ms      = 80.0;
    double eviction_surcharge_ms     = 35.0;
    double ep_skew_ms_per_excess_req = 45.0;
    double hard_eviction_kv_threshold = 0.90;
    friend bool operator==(const ClusterRoutingOptions&,
                           const ClusterRoutingOptions&) noexcept = default;
};

// Configurable ExecutionDomain / DomainStepPlanner & WorkerLoop execution policies.
struct ClusterSchedulerOptions {
    // Maximum max_rows/min_rows skew before falling back from CUDA Graph to Eager in coupled EP.
    // <= 0.0 disables skew-induced Eager fallback (Graph-first mode: never kick Decode to Eager).
    double graph_pad_skew_threshold             = 4.0;
    std::uint32_t cross_replica_prefill_budget  = 512;
    std::uint32_t max_consecutive_prefill_steps = 1;
    std::uint32_t max_prefill_wait_steps        = 4;
    bool allow_cross_replica_hybrid_moe         = true;
    // Enables single-graph double-slot Decode async lookahead (depth = 1) when supported.
    bool enable_decode_lookahead                = false;
    // Event-driven WorkerLoop active-device spin polls before bounded fd ppoll.
    std::uint32_t worker_active_spin_polls      = 64;
    std::uint32_t worker_active_poll_us         = 50;
    friend bool operator==(const ClusterSchedulerOptions&,
                           const ClusterSchedulerOptions&) noexcept = default;
};

struct ParallelCoordinate {
    std::uint32_t rank = 0, size = 1;
    friend bool operator==(ParallelCoordinate, ParallelCoordinate) noexcept = default;
};

struct ParallelOptions {
    // dp counts full-model replicas; adp counts intra-TP attention DP owners (strictly adp | tp);
    // vocab_tp = 0 auto-resolves to tp, or may explicitly divide max(tp, ep) (e.g. vocab_tp = ep
    // for dp8+tp1+ep8).
    std::uint32_t tp = 1, ep = 1, dp = 1, pp = 1, adp = 1, vocab_tp = 0;
    MtpExpertPolicy mtp_expert_policy = MtpExpertPolicy::Auto;
    // Optional explicit per-stage layer counts for weighted pipeline partitioning (empty = balanced).
    std::vector<std::uint32_t> stage_layers;
    friend bool operator==(const ParallelOptions&, const ParallelOptions&) noexcept = default;
};

[[nodiscard]] inline std::uint32_t resolved_vocab_tp(const ParallelOptions& p) noexcept {
    return p.vocab_tp ? p.vocab_tp : p.tp;
}

[[nodiscard]] inline std::uint32_t resolved_mtp_ep(const ParallelOptions& p) noexcept {
    if (p.ep <= p.tp) return p.ep;
    return p.mtp_expert_policy == MtpExpertPolicy::ReplicaLocal ? p.tp : p.ep;
}

struct DeploymentNode {
    std::uint32_t id = 0;
    // Empty for the coordinator node; otherwise an OpenSSH destination.
    std::string ssh;
    std::filesystem::path worker;
    std::filesystem::path artifact;
    std::map<std::string, std::string, std::less<>> environment;
    // Optional high-speed interconnect domain (e.g. NVLink/switch fabric). When unset,
    // high-speed locality is scoped to the node itself.
    std::optional<std::uint32_t> interconnect_domain;
};

struct DeploymentRank {
    std::uint32_t rank = 0, node = 0;
    int device = 0;
    // Optional intra-node hierarchical locality hints (baseboard / switch domain & direct-link clique).
    std::uint32_t fabric_domain_id = 0;
    std::uint32_t local_clique_id  = 0;
};

struct DeploymentOptions {
    std::uint32_t coordinator_node = 0;
    std::string control_host;
    std::uint16_t control_port                       = 0;
    std::uint32_t connect_timeout_ms                 = 60'000;
    std::uint32_t shutdown_timeout_ms                = 30'000;
    ParallelOptions parallel;
    std::vector<DeploymentNode> nodes;
    std::vector<DeploymentRank> ranks;
    CommunicationPolicy communication_policy         = CommunicationPolicy::Auto;
    ControlTransportPolicy control_transport_policy  = ControlTransportPolicy::Auto;
    // Distributed MoE backend selector: "auto", "varlen_a2a", "dense_ag_rs", or any
    // runtime-registered custom backend name (e.g. "packed_fp8_ag_rs").
    std::string moe_backend                          = "auto";
    ClusterRoutingOptions routing;
    ClusterSchedulerOptions scheduler;
};

// Validates orthogonal parallel geometry arithmetic without assuming model-specific limits.
void validate_parallel_geometry(const ParallelOptions&, std::size_t world_size);

// Validates deployment identities, paths, references, and parallel arithmetic geometry.
// Model-specific capability limits are enforced by each model planner.
void validate_deployment(const DeploymentOptions&);

} // namespace ninfer
