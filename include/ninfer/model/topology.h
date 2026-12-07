#pragma once

#include "ninfer/hash.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::model {

using RankId  = std::uint32_t;
using GroupId = std::uint32_t;

enum class ParallelAxis : std::uint8_t {
    Dp,
    Pp,
    Tp,
    Cp,
    Ep,
    VocabTp,
};

struct ParallelCoordinate {
    std::uint32_t rank = 0;
    std::uint32_t size = 1;

    friend constexpr bool operator==(ParallelCoordinate, ParallelCoordinate) noexcept = default;
};

enum class LayerPhase : std::uint8_t {
    Both,
    PrefillOnly,
    DecodeOnly,
};

struct StageLayerRange {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;
    LayerPhase phase    = LayerPhase::Both;

    [[nodiscard]] constexpr std::uint32_t size() const noexcept {
        return end >= begin ? end - begin : 0;
    }

    [[nodiscard]] constexpr bool contains(std::uint32_t layer) const noexcept {
        return layer >= begin && layer < end;
    }

    friend constexpr bool operator==(StageLayerRange, StageLayerRange) noexcept = default;
};

enum class GroupUsage : std::uint8_t {
    General,
    PeerExchange,
};

struct GroupDescription {
    GroupId id = 0;
    std::vector<RankId> members;
    GroupUsage usage           = GroupUsage::General;
    StreamDomain stream_domain = StreamDomain::Compute;

    [[nodiscard]] std::uint32_t index(RankId rank) const;
    friend bool operator==(const GroupDescription&, const GroupDescription&) = default;
};

struct RoleGroup {
    std::string role;
    GroupId group = 0;

    friend bool operator==(const RoleGroup&, const RoleGroup&) = default;
};

struct RankIdentity {
    RankId rank = 0;
    Locality locality{};
    ParallelCoordinate dp;
    ParallelCoordinate pp;
    ParallelCoordinate tp;
    ParallelCoordinate cp;
    ParallelCoordinate ep;
    ParallelCoordinate vocab_tp;

    [[nodiscard]] ParallelCoordinate coordinate(ParallelAxis axis) const noexcept;
    friend bool operator==(const RankIdentity&, const RankIdentity&) noexcept = default;
};

struct ReplicaTopology {
    std::uint32_t replica_id = 0;
    std::uint32_t domain_id  = 0;
    std::uint32_t pp_size    = 1;
    std::uint32_t tp_size    = 1;
    std::uint32_t cp_size    = 1;
    std::vector<RankId> ranks;
    RankId output_rank = 0;
    std::vector<StageLayerRange> stage_layers;

    [[nodiscard]] RankId global_rank(std::uint32_t pp_rank, std::uint32_t cp_rank,
                                     std::uint32_t tp_rank) const;
    [[nodiscard]] bool contains(RankId rank) const noexcept;
    friend bool operator==(const ReplicaTopology&, const ReplicaTopology&) = default;
};

// One coupled execution & communication domain (1 engine instance = 1 domain).
// Decoupled DP places 1 replica per domain; coupled EP places the EP-sharing replicas together.
struct ExecutionDomainTopology {
    std::uint32_t domain_id = 0;
    bool coupled_ep         = false;
    bool coupled_vocab      = false;
    std::vector<std::uint32_t> replica_ids;
    std::vector<RankId> ranks;

    friend bool operator==(const ExecutionDomainTopology&,
                           const ExecutionDomainTopology&) = default;
};

struct ParallelConfig {
    std::uint32_t dp_size          = 1;
    std::uint32_t pp_size          = 1;
    std::uint32_t tp_size          = 1;
    std::uint32_t cp_size          = 1;
    std::uint32_t ep_size          = 1;
    std::uint32_t vocab_tp_size    = 1;
    std::uint32_t ranks_per_node   = 8;
    std::uint32_t ranks_per_clique = 8;
    // Optional explicit per-rank physical locality (length == world_size when provided).
    std::vector<Locality> rank_localities;
    // Optional explicit per-PP-stage layer assignment (length == pp_size when provided).
    std::vector<StageLayerRange> stage_layers;
};

struct StandardGroupOptions {
    bool include_tp            = true;
    bool include_cp            = true;
    bool include_ep            = true;
    bool include_vocab_tp      = true;
    bool include_transfer      = true;
    bool include_pipeline      = true;
    bool include_eplb_transfer = false;
};

struct ExecutionTopology {
    ParallelConfig config;
    std::vector<RankIdentity> ranks;
    std::vector<ReplicaTopology> replicas;
    std::vector<ExecutionDomainTopology> domains;
    std::vector<GroupDescription> groups;
    std::vector<RoleGroup> roles;
    Hash128 digest{};

    [[nodiscard]] std::uint32_t world_size() const noexcept {
        return static_cast<std::uint32_t>(ranks.size());
    }

    [[nodiscard]] const RankIdentity& rank(RankId id) const;
    [[nodiscard]] const GroupDescription& group(GroupId id) const;
    [[nodiscard]] const ReplicaTopology& replica(std::uint32_t replica_id) const;
    [[nodiscard]] const ExecutionDomainTopology& domain(std::uint32_t domain_id) const;

    // Deduplicates physical groups strictly by (usage, stream_domain, members).
    GroupId add_role(std::string role, std::vector<RankId> members,
                     GroupUsage usage           = GroupUsage::General,
                     StreamDomain stream_domain = StreamDomain::Compute);

    [[nodiscard]] std::optional<GroupId> role_group(std::string_view role,
                                                    RankId rank) const noexcept;
    [[nodiscard]] std::vector<GroupId> groups_for_rank(RankId rank) const;
    [[nodiscard]] Hash128 recompute_digest() const noexcept;
};

[[nodiscard]] ExecutionTopology build_topology(const ParallelConfig& config,
                                               StandardGroupOptions group_opts = {});

} // namespace ninfer::model
