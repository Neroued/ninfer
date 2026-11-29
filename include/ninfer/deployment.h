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

// Controls expert parallelism for MTP draft layers when ep > tp (coupled domain).
enum class MtpExpertPolicy : std::uint8_t { Auto, ReplicaLocal, CoupledDomain };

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
    std::uint16_t control_port               = 0;
    std::uint32_t connect_timeout_ms         = 60'000;
    std::uint32_t shutdown_timeout_ms        = 30'000;
    ParallelOptions parallel;
    std::vector<DeploymentNode> nodes;
    std::vector<DeploymentRank> ranks;
    CommunicationPolicy communication_policy = CommunicationPolicy::Auto;
};

// Validates orthogonal parallel geometry arithmetic without assuming model-specific limits.
void validate_parallel_geometry(const ParallelOptions&, std::size_t world_size);

// Validates deployment identities, paths, references, and parallel arithmetic geometry.
// Model-specific capability limits are enforced by each model planner.
void validate_deployment(const DeploymentOptions&);

} // namespace ninfer
