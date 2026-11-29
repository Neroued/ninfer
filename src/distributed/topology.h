#pragma once

#include "ninfer/deployment.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::distributed {

using RankId  = std::uint32_t;
using GroupId = std::uint32_t;

enum class GroupUsage : std::uint8_t { General, PeerExchange };

// Physical communicators must never be shared across streams that can enqueue concurrently.
enum class StreamDomain : std::uint8_t {
    Compute  = 0, // Primary compute stream (tensor, expert, attention, vocabulary, vision, ple)
    Transfer = 1, // Async transfer stream (context/KV migration)
    Pipeline = 2, // Dedicated stage-to-stage pipeline relay stream (PpStageLink)
};

enum class InterconnectTier : std::uint8_t {
    IntraDevice = 0, // Same rank
    IntraNode   = 1, // Same physical node
    IntraFabric = 2, // Distinct nodes sharing an explicit high-speed interconnect domain
    CrossNode   = 3, // Distinct nodes across network fabric
};

struct StageLayerRange {
    std::uint32_t begin = 0, end = 0;

    [[nodiscard]] std::uint32_t size() const noexcept { return end >= begin ? end - begin : 0; }
    friend bool operator==(StageLayerRange, StageLayerRange) noexcept = default;
};

struct GroupDescription {
    GroupId id = 0;
    std::vector<RankId> members;
    GroupUsage usage           = GroupUsage::General;
    StreamDomain stream_domain = StreamDomain::Compute;

    [[nodiscard]] std::uint32_t index(RankId rank) const;
    friend bool operator==(const GroupDescription&, const GroupDescription&) = default;
};

struct GroupFabricProfile {
    std::uint32_t fabric_domain_count = 1; // Distinct (node, fabric_domain_id) domains spanned
    std::uint32_t local_clique_count  = 1; // Distinct (node, fabric_domain_id, local_clique_id) cliques
    std::uint32_t compute_units       = 0; // Local device SM / CU count
    InterconnectTier worst_tier       = InterconnectTier::IntraDevice;
    double ag_rs_busbw_gbps           = 0.0; // Steady-state structured collective bus bandwidth
    double flat_a2a_busbw_gbps        = 0.0; // Steady-state flat A2A bus bandwidth
    bool supports_symmetric_window    = false;
    bool supports_device_varlen_a2a   = false;
    bool supports_zero_cu_ce          = false;

    [[nodiscard]] double a2a_to_ag_bw_ratio() const noexcept {
        return ag_rs_busbw_gbps > 0.0 ? flat_a2a_busbw_gbps / ag_rs_busbw_gbps : 1.0;
    }

    friend bool operator==(const GroupFabricProfile&, const GroupFabricProfile&) noexcept = default;
};

struct RankIdentity {
    RankId rank        = 0;
    std::uint32_t node = 0, local_rank = 0;
    int device = 0;
    ParallelCoordinate tp, ep, dp, pp, adp, vocab_tp;
    std::uint32_t interconnect_domain = 0;
    bool has_explicit_fabric          = false;
    // Intra-node hierarchical fabric locality (e.g. baseboard / switch domain and direct-link clique).
    std::uint32_t fabric_domain_id = 0;
    std::uint32_t local_clique_id  = 0;

    friend bool operator==(const RankIdentity&, const RankIdentity&) noexcept = default;
};

struct RoleGroup {
    std::string role;
    GroupId group = 0;
    friend bool operator==(const RoleGroup&, const RoleGroup&) = default;
};

// L1/L2 view of one full-model DP replica with an authoritative global <-> local bijection.
struct ReplicaTopology {
    std::uint32_t replica_id        = 0;
    std::uint32_t failure_domain_id = 0;
    std::uint32_t pp_size = 1, tp_size = 1, adp_size = 1, ep_size = 1, vocab_tp_size = 1;
    // Ordered in canonical replica-local order: local_index = pp_rank * tp_size + tp_rank.
    std::vector<RankId> ranks;
    RankId output_rank = 0;
    // Empty when model layer assignment has not been attached yet; otherwise length == pp_size.
    std::vector<StageLayerRange> stage_layers;

    [[nodiscard]] RankId global_rank(std::uint32_t local_index) const;
    [[nodiscard]] RankId global_rank(std::uint32_t pp_rank, std::uint32_t tp_rank) const;
    [[nodiscard]] std::uint32_t local_index(RankId global) const;
    [[nodiscard]] bool contains(RankId global) const noexcept;
    [[nodiscard]] std::span<const RankId> stage_ranks(std::uint32_t pp_rank) const;
    friend bool operator==(const ReplicaTopology&, const ReplicaTopology&) = default;
};

// Coupled execution & failure domain. Decoupled DP (ep <= tp) has 1 replica per domain;
// coupled EP (ep > tp) places the ep/tp replicas sharing expert groups into 1 domain.
struct ExecutionDomainTopology {
    std::uint32_t domain_id = 0;
    bool coupled_ep         = false;
    std::vector<std::uint32_t> replica_ids;
    std::vector<RankId> ranks;

    friend bool operator==(const ExecutionDomainTopology&, const ExecutionDomainTopology&) = default;
};

// Ordered physical groups are distinct from model roles. Several roles may share one physical
// group ONLY when (usage, stream_domain, members) match identically.
struct ExecutionTopology {
    std::uint64_t plan = 0;
    RankId output_rank = 0;
    std::vector<RankIdentity> ranks;
    std::vector<GroupDescription> groups;
    std::vector<RoleGroup> roles;
    std::vector<ReplicaTopology> replicas;
    std::vector<ExecutionDomainTopology> domains;

    void validate(const DeploymentOptions&) const;
    [[nodiscard]] const RankIdentity& rank(RankId) const;
    [[nodiscard]] const GroupDescription& group(GroupId) const;
    [[nodiscard]] const ReplicaTopology& replica(std::uint32_t replica_id) const;
    [[nodiscard]] const ReplicaTopology& replica_of(RankId) const;
    [[nodiscard]] const ExecutionDomainTopology& domain(std::uint32_t domain_id) const;
    [[nodiscard]] const ExecutionDomainTopology& domain_of_replica(std::uint32_t replica_id) const;
    [[nodiscard]] const ExecutionDomainTopology& domain_of_rank(RankId) const;

    // Deduplicates physical groups by (usage, stream_domain, members) and attaches role.
    GroupId add_role(std::string role, std::vector<RankId> members,
                     GroupUsage usage           = GroupUsage::General,
                     StreamDomain stream_domain = StreamDomain::Compute);
    [[nodiscard]] std::optional<GroupId> role_group(std::string_view role, RankId) const noexcept;
    [[nodiscard]] std::vector<GroupId> groups_for_rank(RankId) const;

    [[nodiscard]] InterconnectTier interconnect_tier(RankId a, RankId b) const;
    [[nodiscard]] InterconnectTier group_interconnect_tier(GroupId) const;
    [[nodiscard]] GroupFabricProfile
    group_fabric_profile(GroupId, std::uint32_t compute_units = 0) const;

    // Deterministic digest over ranks, replicas, stage layers, domains, groups, and roles.
    [[nodiscard]] std::uint64_t compute_digest() const noexcept;
};

// Builds a canonical four-layer cluster topology (ranks, replicas, failure/execution domains)
// from DeploymentOptions, aligning fast-interconnect groups (TP, ADP, intra-stage EP) on
// contiguous ranks. Does not attach communication roles; call add_role or add_standard_roles.
[[nodiscard]] ExecutionTopology
build_cluster_topology(const DeploymentOptions&,
                       std::span<const StageLayerRange> stage_layers = {});

struct StandardRoleOptions {
    bool include_tensor     = true;
    bool include_expert     = false;
    bool include_attention  = false;
    bool include_vocabulary = false;
    bool include_context    = false;
    bool include_pipeline   = false;
    bool include_vision     = false;
    bool include_ple        = false;
};

// Registers canonical communication roles with strict stream-domain isolation:
// - Compute stream: tensor, expert, attention, vocabulary, vision, ple
// - Transfer stream: context (PeerExchange)
// - Pipeline stream: pp_stage_<i>_to_<i+1> directed edges (PeerExchange)
void add_standard_roles(ExecutionTopology&, const StandardRoleOptions&);

[[nodiscard]] std::string process_name(const RankIdentity&);
[[nodiscard]] std::string rank_description(const RankIdentity&);

} // namespace ninfer::distributed
