#include "ninfer/model/topology.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ninfer::model {
namespace {

void hash_u64(Hasher128& h, std::uint64_t v) noexcept { h.update(std::as_bytes(std::span(&v, 1))); }

void hash_coord(Hasher128& h, ParallelCoordinate c) noexcept {
    hash_u64(h, c.rank);
    hash_u64(h, c.size);
}

GroupFabricProfile infer_fabric_profile(const ExecutionTopology& topo,
                                        std::span<const RankId> members) noexcept {
    if (members.empty()) return GroupFabricProfile::Unknown;
    const auto& first = topo.ranks[members.front()].locality;
    bool same_node    = true;
    bool same_clique  = true;
    for (RankId r : members) {
        const auto& loc = topo.ranks[r].locality;
        if (loc.node_id != first.node_id) same_node = false;
        if (loc.clique_id != first.clique_id) same_clique = false;
    }
    if (same_node) return GroupFabricProfile::IntraNodeHighSpeed;
    if (same_clique) return GroupFabricProfile::IntraCliqueFabric;
    return GroupFabricProfile::InterCliqueRdma;
}

GroupId add_role_impl(ExecutionTopology& topo, std::string role, std::vector<RankId> members,
                      GroupUsage usage, StreamDomain stream_domain, GroupFabricProfile fabric,
                      bool update_digest) {
    if (role.empty()) throw std::invalid_argument("ExecutionTopology::add_role empty role");
    if (members.empty()) throw std::invalid_argument("ExecutionTopology::add_role empty members");
    for (RankId r : members) {
        if (r >= topo.ranks.size()) {
            throw std::out_of_range("ExecutionTopology::add_role member rank out of range");
        }
    }
    if (fabric == GroupFabricProfile::Unknown) {
        fabric = infer_fabric_profile(topo, members);
    }

    // Deduplicate physical groups ONLY when (usage, stream_domain, members) match identically.
    GroupId gid = static_cast<GroupId>(topo.groups.size());
    for (const auto& g : topo.groups) {
        if (g.usage == usage && g.stream_domain == stream_domain && g.members == members) {
            gid = g.id;
            break;
        }
    }
    if (gid == topo.groups.size()) {
        topo.groups.push_back(GroupDescription{gid, std::move(members), usage, stream_domain, fabric});
    }

    topo.roles.push_back(RoleGroup{std::move(role), gid});
    if (update_digest) topo.digest = topo.recompute_digest();
    return gid;
}

} // namespace

std::uint32_t GroupDescription::index(RankId rank) const {
    for (std::uint32_t i = 0; i < members.size(); ++i) {
        if (members[i] == rank) return i;
    }
    throw std::out_of_range("GroupDescription::index rank is not a member");
}

ParallelCoordinate RankIdentity::coordinate(ParallelAxis axis) const noexcept {
    switch (axis) {
    case ParallelAxis::Dp:
        return dp;
    case ParallelAxis::Pp:
        return pp;
    case ParallelAxis::Tp:
        return tp;
    case ParallelAxis::Cp:
        return cp;
    case ParallelAxis::Sp:
        return sp;
    case ParallelAxis::Ep:
        return ep;
    case ParallelAxis::VocabTp:
        return vocab_tp;
    }
    return {};
}

RankId ReplicaTopology::global_rank(std::uint32_t pp_rank, std::uint32_t cp_rank,
                                    std::uint32_t tp_rank) const {
    if (pp_rank >= pp_size || cp_rank >= cp_size || tp_rank >= tp_size) {
        throw std::out_of_range("ReplicaTopology::global_rank coordinate out of range");
    }
    const std::size_t idx =
        (static_cast<std::size_t>(pp_rank) * cp_size + cp_rank) * tp_size + tp_rank;
    return ranks.at(idx);
}

bool ReplicaTopology::contains(RankId rank) const noexcept {
    return std::ranges::find(ranks, rank) != ranks.end();
}

const RankIdentity& ExecutionTopology::rank(RankId id) const {
    if (id >= ranks.size()) throw std::out_of_range("ExecutionTopology::rank out of range");
    return ranks[id];
}

const GroupDescription& ExecutionTopology::group(GroupId id) const {
    if (id >= groups.size()) throw std::out_of_range("ExecutionTopology::group out of range");
    return groups[id];
}

const ReplicaTopology& ExecutionTopology::replica(std::uint32_t replica_id) const {
    if (replica_id >= replicas.size()) {
        throw std::out_of_range("ExecutionTopology::replica out of range");
    }
    return replicas[replica_id];
}

const ExecutionDomainTopology& ExecutionTopology::domain(std::uint32_t domain_id) const {
    if (domain_id >= domains.size()) {
        throw std::out_of_range("ExecutionTopology::domain out of range");
    }
    return domains[domain_id];
}

std::uint32_t ExecutionTopology::replica_of(RankId id) const {
    return rank(id).dp.rank;
}

std::uint32_t ExecutionTopology::domain_of_rank(RankId id) const {
    return replica(replica_of(id)).domain_id;
}

GroupId ExecutionTopology::add_role(std::string role, std::vector<RankId> members, GroupUsage usage,
                                    StreamDomain stream_domain, GroupFabricProfile fabric) {
    return add_role_impl(*this, std::move(role), std::move(members), usage, stream_domain, fabric,
                         /*update_digest=*/true);
}

std::optional<GroupId> ExecutionTopology::role_group(std::string_view role,
                                                     RankId rank) const noexcept {
    for (const auto& rg : roles) {
        if (rg.role != role) continue;
        const auto& members = groups[rg.group].members;
        if (std::ranges::find(members, rank) != members.end()) return rg.group;
    }
    return std::nullopt;
}

std::vector<GroupId> ExecutionTopology::groups_for_rank(RankId rank) const {
    std::vector<GroupId> out;
    for (const auto& g : groups) {
        if (std::ranges::find(g.members, rank) != g.members.end()) out.push_back(g.id);
    }
    return out;
}

Hash128 ExecutionTopology::recompute_digest() const noexcept {
    Hasher128 h(0x4e494e4645525450ULL); // "NINFERTP"
    hash_u64(h, 2);
    hash_u64(h, static_cast<std::uint64_t>(config.mtp_expert_policy));
    hash_u64(h, ranks.size());
    for (const auto& r : ranks) {
        hash_u64(h, r.rank);
        hash_u64(h, r.local_rank);
        hash_u64(h, r.device_id);
        hash_u64(h, r.locality.node_id);
        hash_u64(h, r.locality.domain_id);
        hash_u64(h, r.locality.clique_id);
        hash_u64(h, r.locality.numa_node);
        hash_coord(h, r.dp);
        hash_coord(h, r.pp);
        hash_coord(h, r.tp);
        hash_coord(h, r.cp);
        hash_coord(h, r.sp);
        hash_coord(h, r.ep);
        hash_coord(h, r.vocab_tp);
    }
    hash_u64(h, replicas.size());
    for (const auto& rep : replicas) {
        hash_u64(h, rep.replica_id);
        hash_u64(h, rep.domain_id);
        hash_u64(h, rep.stage_layers.size());
        for (const auto& sl : rep.stage_layers) {
            hash_u64(h, sl.begin);
            hash_u64(h, sl.end);
        }
    }
    hash_u64(h, groups.size());
    for (const auto& g : groups) {
        hash_u64(h, g.id);
        hash_u64(h, static_cast<std::uint64_t>(g.usage));
        hash_u64(h, static_cast<std::uint64_t>(g.stream_domain));
        hash_u64(h, static_cast<std::uint64_t>(g.fabric));
        hash_u64(h, g.members.size());
        for (RankId m : g.members) hash_u64(h, m);
    }
    hash_u64(h, roles.size());
    for (const auto& rg : roles) {
        hash_u64(h, rg.role.size());
        h.update(rg.role);
        hash_u64(h, rg.group);
    }
    return h.finish();
}

ExecutionTopology build_topology(const ParallelConfig& cfg, StandardGroupOptions group_opts) {
    if (cfg.dp_size == 0 || cfg.pp_size == 0 || cfg.tp_size == 0 || cfg.cp_size == 0 ||
        cfg.sp_size == 0 || cfg.ep_size == 0 || cfg.vocab_tp_size == 0) {
        throw std::invalid_argument("ParallelConfig all axis sizes must be positive");
    }

    const std::uint64_t stage_replica_ranks = static_cast<std::uint64_t>(cfg.tp_size) * cfg.cp_size;
    const std::uint64_t stage_world_ranks   = stage_replica_ranks * cfg.dp_size;
    const std::uint64_t world_size_u64      = stage_world_ranks * cfg.pp_size;
    if (world_size_u64 > 1'000'000ULL) {
        throw std::invalid_argument("ParallelConfig world size exceeds sanity bound");
    }
    const std::uint32_t world_size = static_cast<std::uint32_t>(world_size_u64);

    if ((stage_replica_ranks % cfg.sp_size) != 0) {
        throw std::invalid_argument("ParallelConfig sp_size must divide tp_size * cp_size");
    }
    if ((stage_world_ranks % cfg.ep_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig ep_size must divide dp_size * tp_size * cp_size");
    }
    if ((stage_world_ranks % cfg.vocab_tp_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig vocab_tp_size must divide dp_size * tp_size * cp_size");
    }

    // Strict coupled-domain alignment: ep_size / vocab_tp_size cannot straddle fractional replicas.
    const bool coupled_ep    = cfg.ep_size > stage_replica_ranks;
    const bool coupled_vocab = cfg.vocab_tp_size > stage_replica_ranks;
    if (coupled_ep) {
        if ((cfg.ep_size % stage_replica_ranks) != 0) {
            throw std::invalid_argument(
                "ParallelConfig coupled ep_size must be a multiple of tp_size * cp_size");
        }
    } else if ((stage_replica_ranks % cfg.ep_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig intra-replica ep_size must divide tp_size * cp_size");
    }
    if (coupled_vocab) {
        if ((cfg.vocab_tp_size % stage_replica_ranks) != 0) {
            throw std::invalid_argument(
                "ParallelConfig coupled vocab_tp_size must be a multiple of tp_size * cp_size");
        }
    } else if ((stage_replica_ranks % cfg.vocab_tp_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig intra-replica vocab_tp_size must divide tp_size * cp_size");
    }

    const std::uint32_t ep_replicas =
        coupled_ep ? static_cast<std::uint32_t>(cfg.ep_size / stage_replica_ranks) : 1U;
    const std::uint32_t vocab_replicas =
        coupled_vocab ? static_cast<std::uint32_t>(cfg.vocab_tp_size / stage_replica_ranks) : 1U;
    const std::uint64_t lcm_replicas = std::lcm<std::uint64_t>(ep_replicas, vocab_replicas);
    if (lcm_replicas > cfg.dp_size || (cfg.dp_size % lcm_replicas) != 0) {
        throw std::invalid_argument(
            "ParallelConfig dp_size must be divisible by lcm(ep_replicas, vocab_replicas)");
    }
    const std::uint32_t replicas_per_domain = static_cast<std::uint32_t>(lcm_replicas);
    const std::uint32_t num_domains         = cfg.dp_size / replicas_per_domain;

    if (!cfg.rank_localities.empty() && cfg.rank_localities.size() != world_size) {
        throw std::invalid_argument("ParallelConfig rank_localities length must equal world_size");
    }
    if (!cfg.rank_device_ids.empty() && cfg.rank_device_ids.size() != world_size) {
        throw std::invalid_argument("ParallelConfig rank_device_ids length must equal world_size");
    }
    if (!cfg.stage_layers.empty()) {
        if (cfg.stage_layers.size() != cfg.pp_size) {
            throw std::invalid_argument("ParallelConfig stage_layers length must equal pp_size");
        }
        std::uint32_t expected_begin = cfg.stage_layers.front().begin;
        for (const auto& sl : cfg.stage_layers) {
            if (sl.size() == 0 || sl.begin != expected_begin) {
                throw std::invalid_argument(
                    "ParallelConfig stage_layers must be non-empty and contiguous");
            }
            expected_begin = sl.end;
        }
    }

    ExecutionTopology topo;
    topo.config = cfg;
    topo.ranks.resize(world_size);

    const std::uint32_t rpn = cfg.ranks_per_node == 0 ? 1 : cfg.ranks_per_node;
    const std::uint32_t rpc = cfg.ranks_per_clique == 0 ? rpn : cfg.ranks_per_clique;
    const std::uint32_t domain_stage_ranks =
        replicas_per_domain * static_cast<std::uint32_t>(stage_replica_ranks);

    // Unified domain-outermost rank layout:
    //   rank = (((domain * pp_size + pp) * replicas_per_domain + local_dp) * cp_size + cp) * tp_size + tp
    // - Decoupled DP (replicas_per_domain == 1): dp is outermost -> each replica's pp*cp*tp stays
    //   contiguous on the same node.
    // - Coupled EP/VocabTP: each execution domain is contiguous, and within each (domain, pp) stage
    //   all coupled EP/VocabTP peers are contiguous.
    const auto rank_of = [&](std::uint32_t pp, std::uint32_t dp, std::uint32_t cp,
                             std::uint32_t tp) noexcept -> RankId {
        const std::uint32_t dom      = dp / replicas_per_domain;
        const std::uint32_t local_dp = dp % replicas_per_domain;
        return static_cast<RankId>(
            (((dom * cfg.pp_size + pp) * replicas_per_domain + local_dp) * cfg.cp_size + cp) *
                cfg.tp_size +
            tp);
    };

    for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
        for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
            const std::uint32_t dom      = dp / replicas_per_domain;
            const std::uint32_t local_dp = dp % replicas_per_domain;
            for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                    const RankId r                    = rank_of(pp, dp, cp, tp);
                    const std::uint32_t replica_local = cp * cfg.tp_size + tp;
                    const std::uint32_t domain_local =
                        local_dp * static_cast<std::uint32_t>(stage_replica_ranks) + replica_local;

                    RankIdentity id;
                    id.rank       = r;
                    id.local_rank = r % rpn;
                    id.device_id =
                        cfg.rank_device_ids.empty() ? id.local_rank : cfg.rank_device_ids[r];
                    id.dp       = {dp, cfg.dp_size};
                    id.pp       = {pp, cfg.pp_size};
                    id.tp       = {tp, cfg.tp_size};
                    id.cp       = {cp, cfg.cp_size};
                    id.sp       = {replica_local % cfg.sp_size, cfg.sp_size};
                    id.ep       = {domain_local % cfg.ep_size, cfg.ep_size};
                    id.vocab_tp = {domain_local % cfg.vocab_tp_size, cfg.vocab_tp_size};
                    if (!cfg.rank_localities.empty()) {
                        id.locality = cfg.rank_localities[r];
                    } else {
                        id.locality = Locality{r / rpn, dom, r / rpc, 0};
                    }
                    topo.ranks[r] = id;
                }
            }
        }
    }

    // When explicit physical localities are supplied, derive local_rank per physical node in
    // global-rank order (avoiding device aliasing when ranks on one node are non-contiguous).
    if (!cfg.rank_localities.empty()) {
        std::unordered_map<std::uint32_t, std::uint32_t> node_next_local;
        for (RankId r = 0; r < world_size; ++r) {
            auto& id      = topo.ranks[r];
            id.local_rank = node_next_local[id.locality.node_id]++;
            if (cfg.rank_device_ids.empty()) { id.device_id = id.local_rank; }
        }
    }

    topo.replicas.resize(cfg.dp_size);
    for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
        auto& rep        = topo.replicas[dp];
        rep.replica_id   = dp;
        rep.domain_id    = dp / replicas_per_domain;
        rep.pp_size      = cfg.pp_size;
        rep.tp_size      = cfg.tp_size;
        rep.cp_size      = cfg.cp_size;
        rep.stage_layers = cfg.stage_layers;
        rep.ranks.reserve(static_cast<std::size_t>(cfg.pp_size) * cfg.cp_size * cfg.tp_size);
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                    rep.ranks.push_back(rank_of(pp, dp, cp, tp));
                }
            }
        }
        rep.output_rank = rank_of(cfg.pp_size - 1, dp, 0, 0);
    }

    topo.domains.resize(num_domains);
    for (std::uint32_t d = 0; d < num_domains; ++d) {
        auto& dom         = topo.domains[d];
        dom.domain_id     = d;
        dom.coupled_ep    = coupled_ep;
        dom.coupled_vocab = coupled_vocab;
        for (std::uint32_t k = 0; k < replicas_per_domain; ++k) {
            const std::uint32_t rep_id = d * replicas_per_domain + k;
            dom.replica_ids.push_back(rep_id);
            for (RankId r : topo.replicas[rep_id].ranks) dom.ranks.push_back(r);
        }
        std::ranges::sort(dom.ranks);
    }

    // Attach standard stream-isolated communication groups (digest computed once at end).
    const auto add_std_role = [&](std::string role, std::vector<RankId> members, GroupUsage usage,
                                  StreamDomain domain) {
        (void)add_role_impl(topo, std::move(role), std::move(members), usage, domain,
                            GroupFabricProfile::Unknown, /*update_digest=*/false);
    };

    if (group_opts.include_tp && cfg.tp_size > 1) {
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                    std::vector<RankId> members;
                    members.reserve(cfg.tp_size);
                    for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                        members.push_back(rank_of(pp, dp, cp, tp));
                    }
                    add_std_role("tp", std::move(members), GroupUsage::General,
                                 StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_cp && cfg.cp_size > 1) {
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                    std::vector<RankId> members;
                    members.reserve(cfg.cp_size);
                    for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                        members.push_back(rank_of(pp, dp, cp, tp));
                    }
                    add_std_role("cp", std::move(members), GroupUsage::General,
                                 StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_sp && cfg.sp_size > 1) {
        const std::uint32_t sp_groups_per_rep =
            static_cast<std::uint32_t>(stage_replica_ranks / cfg.sp_size);
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t g = 0; g < sp_groups_per_rep; ++g) {
                    std::vector<RankId> members;
                    members.reserve(cfg.sp_size);
                    for (std::uint32_t i = 0; i < cfg.sp_size; ++i) {
                        const std::uint32_t loc = g * cfg.sp_size + i;
                        members.push_back(rank_of(pp, dp, loc / cfg.tp_size, loc % cfg.tp_size));
                    }
                    add_std_role("sp", std::move(members), GroupUsage::General,
                                 StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_ep && cfg.ep_size > 1) {
        const std::uint32_t ep_groups_per_dom_stage = domain_stage_ranks / cfg.ep_size;
        for (std::uint32_t d = 0; d < num_domains; ++d) {
            for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
                const std::uint32_t stage_base = (d * cfg.pp_size + pp) * domain_stage_ranks;
                for (std::uint32_t g = 0; g < ep_groups_per_dom_stage; ++g) {
                    std::vector<RankId> members;
                    members.reserve(cfg.ep_size);
                    const std::uint32_t base = stage_base + g * cfg.ep_size;
                    for (std::uint32_t i = 0; i < cfg.ep_size; ++i) members.push_back(base + i);
                    add_std_role("ep", std::move(members), GroupUsage::General,
                                 StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_vocab_tp && cfg.vocab_tp_size > 1) {
        const std::uint32_t v_groups_per_dom_stage = domain_stage_ranks / cfg.vocab_tp_size;
        for (std::uint32_t d = 0; d < num_domains; ++d) {
            for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
                const std::uint32_t stage_base = (d * cfg.pp_size + pp) * domain_stage_ranks;
                for (std::uint32_t g = 0; g < v_groups_per_dom_stage; ++g) {
                    std::vector<RankId> members;
                    members.reserve(cfg.vocab_tp_size);
                    const std::uint32_t base = stage_base + g * cfg.vocab_tp_size;
                    for (std::uint32_t i = 0; i < cfg.vocab_tp_size; ++i) {
                        members.push_back(base + i);
                    }
                    add_std_role("vocab_tp", std::move(members), GroupUsage::General,
                                 StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_transfer && world_size > 1) {
        for (const auto& rep : topo.replicas) {
            if (rep.ranks.size() > 1) {
                add_std_role("context_transfer", rep.ranks, GroupUsage::PeerExchange,
                             StreamDomain::Transfer);
            }
        }
    }

    if (group_opts.include_pipeline && cfg.pp_size > 1) {
        for (std::uint32_t pp = 0; pp + 1 < cfg.pp_size; ++pp) {
            const std::string role =
                "pp_stage_" + std::to_string(pp) + "_to_" + std::to_string(pp + 1);
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                    for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                        add_std_role(role, {rank_of(pp, dp, cp, tp), rank_of(pp + 1, dp, cp, tp)},
                                     GroupUsage::PeerExchange, StreamDomain::Pipeline);
                    }
                }
            }
        }
    }

    if (group_opts.include_eplb_transfer && cfg.ep_size > 1) {
        const std::uint32_t ep_groups_per_dom_stage = domain_stage_ranks / cfg.ep_size;
        for (std::uint32_t d = 0; d < num_domains; ++d) {
            for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
                const std::uint32_t stage_base = (d * cfg.pp_size + pp) * domain_stage_ranks;
                for (std::uint32_t g = 0; g < ep_groups_per_dom_stage; ++g) {
                    std::vector<RankId> members;
                    members.reserve(cfg.ep_size);
                    const std::uint32_t base = stage_base + g * cfg.ep_size;
                    for (std::uint32_t i = 0; i < cfg.ep_size; ++i) members.push_back(base + i);
                    add_std_role("eplb_transfer", std::move(members), GroupUsage::General,
                                 StreamDomain::Transfer);
                }
            }
        }
    }

    topo.digest = topo.recompute_digest();
    return topo;
}

} // namespace ninfer::model
