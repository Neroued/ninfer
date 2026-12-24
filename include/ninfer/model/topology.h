#pragma once

#include "ninfer/hash.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <span>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::model {

using RankId  = std::uint32_t;
using GroupId = std::uint32_t;

enum class ParallelAxis : std::uint8_t {
    // Tier 1: Physical grid axes (world_size = dp * pp * pcp * tp)
    Dp,
    Pp,
    Pcp,
    Tp,
    // Tier 2: Stage-internal subsystem views (reuse existing ranks; never multiply world_size)
    Dcp,
    KvCp,
    Sp,
    Ep,
    Etp,
    // Output vocabulary only: projection rows, grammar masks and sampling/candidate
    // reductions. Input token tables are replicated on every consuming stage.
    VocabTp,
};

struct ParallelCoordinate {
    std::uint32_t rank = 0;
    std::uint32_t size = 1;

    friend constexpr bool operator==(ParallelCoordinate, ParallelCoordinate) noexcept = default;
};

struct StageLayerRange {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;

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

enum class GroupFabricProfile : std::uint8_t {
    Unknown,
    IntraNodeHighSpeed,
    IntraCliqueFabric,
    InterCliqueRdma,
    HostSharedMemory,
};

enum class DraftExpertPolicy : std::uint8_t {
    CoLocatedWithLastStage,
    ReplicatedAcrossDomain, // Repeat each routed EP/ETP shard across pipeline stages.
};

struct GroupDescription {
    GroupId id = 0;
    std::vector<RankId> members;
    GroupUsage usage           = GroupUsage::General;
    StreamDomain stream_domain = StreamDomain::Compute;
    GroupFabricProfile fabric  = GroupFabricProfile::Unknown;

    [[nodiscard]] std::uint32_t index(RankId rank) const;
    friend bool operator==(const GroupDescription&, const GroupDescription&) = default;
};

struct RoleGroup {
    std::string role;
    GroupId group = 0;

    friend bool operator==(const RoleGroup&, const RoleGroup&) = default;
};

struct RankIdentity {
    RankId rank              = 0;
    std::uint32_t local_rank = 0;
    std::uint32_t device_id  = 0;
    Locality locality{};
    // Tier 1 physical grid coordinates
    ParallelCoordinate dp;
    ParallelCoordinate pp;
    ParallelCoordinate pcp;
    ParallelCoordinate tp;
    // Tier 2 stage-internal subsystem coordinates
    ParallelCoordinate dcp;
    ParallelCoordinate kv_cp;
    ParallelCoordinate sp;
    ParallelCoordinate ep;
    ParallelCoordinate etp;
    ParallelCoordinate vocab_tp;

    [[nodiscard]] ParallelCoordinate coordinate(ParallelAxis axis) const noexcept;
    friend bool operator==(const RankIdentity&, const RankIdentity&) noexcept = default;
};

struct ReplicaTopology {
    std::uint32_t replica_id = 0;
    std::uint32_t domain_id  = 0;
    std::uint32_t pp_size    = 1;
    std::uint32_t pcp_size   = 1;
    std::uint32_t tp_size    = 1;
    std::uint32_t dcp_size   = 1;
    std::uint32_t kv_cp_size = 1;
    std::vector<RankId> ranks;
    RankId output_rank = 0;
    std::vector<StageLayerRange> stage_layers;

    [[nodiscard]] RankId global_rank(std::uint32_t pp_rank, std::uint32_t pcp_rank,
                                     std::uint32_t tp_rank) const;
    [[nodiscard]] bool contains(RankId rank) const noexcept;
    friend bool operator==(const ReplicaTopology&, const ReplicaTopology&) = default;
};

// One coupled execution & communication domain (1 engine instance = 1 domain).
// Decoupled DP places 1 replica per domain; coupled EP/VocabTP places sharing replicas together.
struct ExecutionDomainTopology {
    std::uint32_t domain_id = 0;
    bool coupled_ep         = false;
    bool coupled_vocab      = false;
    std::vector<std::uint32_t> replica_ids;
    std::vector<RankId> ranks;

    friend bool operator==(const ExecutionDomainTopology&,
                           const ExecutionDomainTopology&) = default;
};

// Two-Tier Orthogonal Parallelism Configuration:
//   Tier 1 (Physical Grid): world_size = dp_size * pp_size * pcp_size * tp_size
//   Tier 2 (Stage Views):   reuse ranks inside a stage without multiplying world_size:
//     - dcp_size | tp_size      => kv_cp_size = pcp_size * dcp_size
//     - sp_size  | (pcp * tp)
//     - (ep_size, etp_size): 2D MoE grid (etp_size == 0 => auto)
//     - vocab_tp_size (output heads only, 0 => tp_size)
struct ParallelConfig {
    // Tier 1: Physical grid
    std::uint32_t dp_size  = 1;
    std::uint32_t pp_size  = 1;
    std::uint32_t pcp_size = 1;
    std::uint32_t tp_size  = 1;

    // Tier 2: Stage-internal subsystem views
    std::uint32_t dcp_size      = 1;
    std::uint32_t sp_size       = 1;
    std::uint32_t ep_size       = 1;
    std::uint32_t etp_size      = 0; // 0 = auto: (ep<=tp && tp%ep==0) ? tp/ep : 1
    std::uint32_t vocab_tp_size = 1; // 0 = auto: tp_size

    // Physical placement & stage layout
    std::uint32_t ranks_per_node      = 8;
    std::uint32_t ranks_per_clique    = 8;
    DraftExpertPolicy draft_expert_policy = DraftExpertPolicy::CoLocatedWithLastStage;
    std::vector<Locality> rank_localities;
    std::vector<std::uint32_t> rank_device_ids;
    std::vector<StageLayerRange> stage_layers;

    [[nodiscard]] constexpr std::uint32_t resolved_kv_cp() const noexcept {
        return pcp_size * dcp_size;
    }

    [[nodiscard]] constexpr std::uint32_t resolved_etp() const noexcept {
        if (etp_size != 0U) return etp_size;
        if (ep_size == 0U || tp_size == 0U) return 0U;
        if (ep_size <= tp_size && (tp_size % ep_size) == 0U) return tp_size / ep_size;
        return 1U;
    }

    [[nodiscard]] constexpr std::uint32_t resolved_vocab_tp() const noexcept {
        return vocab_tp_size != 0U ? vocab_tp_size : tp_size;
    }

    friend bool operator==(const ParallelConfig&, const ParallelConfig&) = default;
};

struct StandardGroupOptions {
    bool include_tp            = true;
    bool include_pcp           = true;
    bool include_dcp           = true;
    bool include_kv_cp         = true;
    bool include_sp            = true;
    bool include_ep            = true;
    bool include_etp           = true;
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

    // O(1) rank -> replica / domain lookup.
    [[nodiscard]] std::uint32_t replica_of(RankId id) const;
    [[nodiscard]] std::uint32_t domain_of_rank(RankId id) const;

    // Deduplicates physical groups strictly by (usage, stream_domain, members).
    GroupId add_role(std::string role, std::vector<RankId> members,
                     GroupUsage usage           = GroupUsage::General,
                     StreamDomain stream_domain = StreamDomain::Compute,
                     GroupFabricProfile fabric  = GroupFabricProfile::Unknown);

    [[nodiscard]] std::optional<GroupId> role_group(std::string_view role,
                                                    RankId rank) const noexcept;
    [[nodiscard]] std::vector<GroupId> groups_for_rank(RankId rank) const;
    [[nodiscard]] Hash128 recompute_digest() const noexcept;

    friend bool operator==(const ExecutionTopology&, const ExecutionTopology&) = default;
};

[[nodiscard]] ExecutionTopology build_topology(const ParallelConfig& config,
                                               StandardGroupOptions group_opts = {});

// Model-agnostic exact minimax DP stage-layer partitioner for Pipeline Parallelism.
// Minimizes max_s(stage_cost[s]) across contiguous non-empty partitions of [0, L),
// where stage 0 adds `embed_cost` and stage pp_size-1 adds `head_cost`.
[[nodiscard]] std::vector<StageLayerRange>
plan_balanced_stage_layers(std::span<const double> layer_costs, double embed_cost,
                           double head_cost, std::uint32_t pp_size);

// Balance active prefill compute in units of one MoE layer. Each nonzero flag marks
// a dense layer. The active MoE width includes both selected and shared experts.
[[nodiscard]] std::vector<StageLayerRange>
plan_compute_balanced_stage_layers(std::span<const std::uint8_t> is_dense_layer,
                                   double dense_intermediate, double active_moe_intermediate,
                                   std::uint32_t pp_size, double embed_cost = 0.0,
                                   double head_cost = 0.15);

// Validates explicit PP stage_layers against actual model depth num_hidden_layers.
// No-op when stage_layers is empty; throws std::invalid_argument on any mismatch.
void validate_stage_layers(std::span<const StageLayerRange> stage_layers,
                           std::uint32_t pp_size, std::uint32_t num_hidden_layers);

// Exact topology-based classification of input replication across an EP group.
// Never uses arithmetic shortcuts (e.g. ep_size <= tp_size fails on DP2 x TP2 x EP2 x ETP2).
struct EpInputSharing {
    std::uint32_t shared_lanes   = 1;     // Members of ep_group sharing identical (dp, pcp, sp)
    std::uint32_t my_shared_lane = 0;     // Local rank index within [0, shared_lanes)
    bool fully_replicated        = false; // shared_lanes == ep_size (enables 0-AG + 1-AR)
    bool partially_replicated    = false; // 1 < shared_lanes < ep_size (TP-slice + TP AllGather)
};

[[nodiscard]] inline EpInputSharing
compute_ep_input_sharing_unsplit(const ExecutionTopology& topo, RankId rank,
                                 bool ignore_sp = true, bool ignore_pcp = false) {
    EpInputSharing out{};
    const auto& self = topo.rank(rank);
    if (self.ep.size <= 1U) { return out; }
    const auto ep_gid = topo.role_group("ep", rank);
    if (!ep_gid.has_value()) { return out; }
    const auto& members = topo.group(*ep_gid).members;
    std::uint32_t count = 0U;
    std::uint32_t my_ix = 0U;
    for (const RankId m : members) {
        const auto& mr = topo.rank(m);
        if (mr.dp.rank == self.dp.rank &&
            (ignore_pcp || mr.pcp.rank == self.pcp.rank) &&
            (ignore_sp || mr.sp.rank == self.sp.rank)) {
            if (m == rank) { my_ix = count; }
            ++count;
        }
    }
    out.shared_lanes         = (count > 1U) ? count : 1U;
    out.my_shared_lane       = my_ix;
    out.fully_replicated     = (out.shared_lanes == self.ep.size);
    out.partially_replicated = (out.shared_lanes > 1U && out.shared_lanes < self.ep.size);
    return out;
}

[[nodiscard]] inline EpInputSharing
compute_ep_input_sharing(const ExecutionTopology& topo, RankId rank) {
    return compute_ep_input_sharing_unsplit(topo, rank, /*ignore_sp=*/false, /*ignore_pcp=*/false);
}

} // namespace ninfer::model
