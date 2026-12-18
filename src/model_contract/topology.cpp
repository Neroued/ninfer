#include "ninfer/model/topology.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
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
    case ParallelAxis::Pcp:
        return pcp;
    case ParallelAxis::Tp:
        return tp;
    case ParallelAxis::Adp:
        return adp;
    case ParallelAxis::AttnTp:
        return attn_tp;
    case ParallelAxis::Dcp:
        return dcp;
    case ParallelAxis::KvCp:
        return kv_cp;
    case ParallelAxis::Sp:
        return sp;
    case ParallelAxis::Ep:
        return ep;
    case ParallelAxis::Etp:
        return etp;
    case ParallelAxis::VocabTp:
        return vocab_tp;
    }
    return {};
}

RankId ReplicaTopology::global_rank(std::uint32_t pp_rank, std::uint32_t pcp_rank,
                                    std::uint32_t tp_rank) const {
    if (pp_rank >= pp_size || pcp_rank >= pcp_size || tp_rank >= tp_size) {
        throw std::out_of_range("ReplicaTopology::global_rank coordinate out of range");
    }
    const std::size_t idx =
        (static_cast<std::size_t>(pp_rank) * pcp_size + pcp_rank) * tp_size + tp_rank;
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

std::uint32_t ExecutionTopology::replica_of(RankId id) const { return rank(id).dp.rank; }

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
        const auto& g = groups[rg.group];
        if (std::ranges::find(g.members, rank) != g.members.end()) return g.id;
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
    hash_u64(h, 3);                     // schema v3: two-tier 9-axis (PCP vs DCP, ADP, ETP)
    hash_u64(h, static_cast<std::uint64_t>(config.draft_expert_policy));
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
        hash_coord(h, r.pcp);
        hash_coord(h, r.tp);
        hash_coord(h, r.adp);
        hash_coord(h, r.attn_tp);
        hash_coord(h, r.dcp);
        hash_coord(h, r.kv_cp);
        hash_coord(h, r.sp);
        hash_coord(h, r.ep);
        hash_coord(h, r.etp);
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

ExecutionTopology build_topology(const ParallelConfig& raw_cfg, StandardGroupOptions group_opts) {
    ParallelConfig cfg = raw_cfg;

    if (cfg.dp_size == 0 || cfg.pp_size == 0 || cfg.pcp_size == 0 || cfg.tp_size == 0 ||
        cfg.adp_size == 0 || cfg.dcp_size == 0 || cfg.sp_size == 0 || cfg.ep_size == 0) {
        throw std::invalid_argument("ParallelConfig all explicit axis sizes must be positive");
    }

    const std::uint32_t etp_size      = cfg.resolved_etp();
    const std::uint32_t vocab_tp_size = cfg.resolved_vocab_tp();
    if (etp_size == 0 || vocab_tp_size == 0) {
        throw std::invalid_argument("ParallelConfig resolved etp_size/vocab_tp_size must be positive");
    }
    cfg.etp_size      = etp_size;
    cfg.vocab_tp_size = vocab_tp_size;

    const std::uint64_t stage_replica_ranks = static_cast<std::uint64_t>(cfg.tp_size) * cfg.pcp_size;
    const std::uint64_t stage_world_ranks   = stage_replica_ranks * cfg.dp_size;
    const std::uint64_t world_size_u64      = stage_world_ranks * cfg.pp_size;
    if (world_size_u64 > 1'000'000ULL) {
        throw std::invalid_argument("ParallelConfig world size exceeds sanity bound");
    }
    const std::uint32_t world_size = static_cast<std::uint32_t>(world_size_u64);

    // Tier 2 attention / KV divisibility checks.
    if ((cfg.tp_size % cfg.adp_size) != 0) {
        throw std::invalid_argument("ParallelConfig adp_size must divide tp_size");
    }
    const std::uint32_t attn_tp_size = cfg.tp_size / cfg.adp_size;
    if ((attn_tp_size % cfg.dcp_size) != 0) {
        throw std::invalid_argument("ParallelConfig dcp_size must divide attn_tp_size (tp_size / adp_size)");
    }
    const std::uint32_t kv_cp_size = cfg.pcp_size * cfg.dcp_size;

    if ((stage_replica_ranks % cfg.sp_size) != 0) {
        throw std::invalid_argument("ParallelConfig sp_size must divide pcp_size * tp_size");
    }

    // Tier 2 MoE 2D (ep x etp) divisibility & coupled-domain alignment checks.
    if (etp_size > cfg.tp_size || (cfg.tp_size % etp_size) != 0) {
        throw std::invalid_argument("ParallelConfig etp_size must divide tp_size");
    }
    const std::uint64_t ep_grid = static_cast<std::uint64_t>(cfg.ep_size) * etp_size;
    if (ep_grid > stage_world_ranks || (stage_world_ranks % ep_grid) != 0) {
        throw std::invalid_argument(
            "ParallelConfig ep_size * etp_size must divide dp_size * pcp_size * tp_size");
    }
    if ((stage_world_ranks % vocab_tp_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig vocab_tp_size must divide dp_size * pcp_size * tp_size");
    }

    const bool coupled_ep    = ep_grid > stage_replica_ranks;
    const bool coupled_vocab = vocab_tp_size > stage_replica_ranks;
    if (coupled_ep) {
        if ((ep_grid % stage_replica_ranks) != 0) {
            throw std::invalid_argument(
                "ParallelConfig coupled ep_size * etp_size must be a multiple of pcp_size * tp_size");
        }
    } else if ((stage_replica_ranks % ep_grid) != 0) {
        throw std::invalid_argument(
            "ParallelConfig intra-replica ep_size * etp_size must divide pcp_size * tp_size");
    }
    if (coupled_vocab) {
        if ((vocab_tp_size % stage_replica_ranks) != 0) {
            throw std::invalid_argument(
                "ParallelConfig coupled vocab_tp_size must be a multiple of pcp_size * tp_size");
        }
    } else if ((stage_replica_ranks % vocab_tp_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig intra-replica vocab_tp_size must divide pcp_size * tp_size");
    }

    const std::uint32_t ep_replicas =
        coupled_ep ? static_cast<std::uint32_t>(ep_grid / stage_replica_ranks) : 1U;
    const std::uint32_t vocab_replicas =
        coupled_vocab ? static_cast<std::uint32_t>(vocab_tp_size / stage_replica_ranks) : 1U;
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
        std::uint32_t expected_begin = 0;
        for (const auto& sl : cfg.stage_layers) {
            if (sl.size() == 0 || sl.begin != expected_begin) {
                throw std::invalid_argument(
                    "ParallelConfig stage_layers must be non-empty and contiguous");
            }
            expected_begin = sl.end;
        }
    }

    const std::uint32_t rpn = std::max(1U, cfg.ranks_per_node);
    const std::uint32_t rpc = std::max(rpn, cfg.ranks_per_clique);

    ExecutionTopology topo;
    topo.config = cfg;
    topo.ranks.resize(world_size);

    // Canonical rank ordering:
    //   rank = (((domain * pp_size + pp) * replicas_per_domain + local_dp) * pcp_size + pcp) * tp_size + tp
    // Decoupled DP keeps each replica's PP/PCP/TP ranks contiguous inside a physical node/clique,
    // while coupled DPxEP keeps same-stage coupled replicas contiguous for intra-node EP collectives.
    const auto rank_of = [&](std::uint32_t pp, std::uint32_t dp, std::uint32_t pcp,
                             std::uint32_t tp) -> RankId {
        const std::uint32_t dom      = dp / replicas_per_domain;
        const std::uint32_t local_dp = dp % replicas_per_domain;
        return static_cast<RankId>(
            (((dom * cfg.pp_size + pp) * replicas_per_domain + local_dp) * cfg.pcp_size + pcp) *
                cfg.tp_size +
            tp);
    };

    const std::uint32_t domain_stage_ranks =
        static_cast<std::uint32_t>(replicas_per_domain * stage_replica_ranks);

    for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
        for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
            const std::uint32_t local_dp = dp % replicas_per_domain;
            for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                    const RankId r = rank_of(pp, dp, pcp, tp);
                    const std::uint32_t replica_local = pcp * cfg.tp_size + tp;
                    const std::uint32_t domain_local =
                        local_dp * static_cast<std::uint32_t>(stage_replica_ranks) + replica_local;

                    const std::uint32_t adp_rank     = tp / attn_tp_size;
                    const std::uint32_t attn_tp_rank = tp % attn_tp_size;
                    const std::uint32_t dcp_rank     = attn_tp_rank % cfg.dcp_size;
                    const std::uint32_t kv_cp_rank   = pcp * cfg.dcp_size + dcp_rank;
                    const std::uint32_t etp_rank     = domain_local % etp_size;
                    const std::uint32_t ep_rank      = (domain_local / etp_size) % cfg.ep_size;

                    RankIdentity id;
                    id.rank       = r;
                    id.local_rank = r % rpn;
                    id.device_id =
                        cfg.rank_device_ids.empty() ? (r % rpn) : cfg.rank_device_ids[r];
                    if (cfg.rank_localities.empty()) {
                        const std::uint32_t dom = dp / replicas_per_domain;
                        id.locality = Locality{r / rpn, dom, r / rpc, 0};
                    } else {
                        id.locality = cfg.rank_localities[r];
                    }
                    id.dp       = {dp, cfg.dp_size};
                    id.pp       = {pp, cfg.pp_size};
                    id.pcp      = {pcp, cfg.pcp_size};
                    id.tp       = {tp, cfg.tp_size};
                    id.adp      = {adp_rank, cfg.adp_size};
                    id.attn_tp  = {attn_tp_rank, attn_tp_size};
                    id.dcp      = {dcp_rank, cfg.dcp_size};
                    id.kv_cp    = {kv_cp_rank, kv_cp_size};
                    id.sp       = {replica_local % cfg.sp_size, cfg.sp_size};
                    id.ep       = {ep_rank, cfg.ep_size};
                    id.etp      = {etp_rank, etp_size};
                    id.vocab_tp = {domain_local % vocab_tp_size, vocab_tp_size};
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

    topo.domains.resize(num_domains);
    for (std::uint32_t d = 0; d < num_domains; ++d) {
        auto& dom         = topo.domains[d];
        dom.domain_id     = d;
        dom.coupled_ep    = coupled_ep;
        dom.coupled_vocab = coupled_vocab;
        for (std::uint32_t k = 0; k < replicas_per_domain; ++k) {
            dom.replica_ids.push_back(d * replicas_per_domain + k);
        }
        const std::uint32_t base = d * cfg.pp_size * domain_stage_ranks;
        const std::uint32_t cnt  = cfg.pp_size * domain_stage_ranks;
        dom.ranks.reserve(cnt);
        for (std::uint32_t i = 0; i < cnt; ++i) dom.ranks.push_back(base + i);
    }

    topo.replicas.resize(cfg.dp_size);
    for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
        auto& rep        = topo.replicas[dp];
        rep.replica_id   = dp;
        rep.domain_id    = dp / replicas_per_domain;
        rep.pp_size      = cfg.pp_size;
        rep.pcp_size     = cfg.pcp_size;
        rep.tp_size      = cfg.tp_size;
        rep.dcp_size     = cfg.dcp_size;
        rep.kv_cp_size   = kv_cp_size;
        rep.stage_layers = cfg.stage_layers;
        rep.ranks.reserve(static_cast<std::size_t>(cfg.pp_size) * cfg.pcp_size * cfg.tp_size);
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                    rep.ranks.push_back(rank_of(pp, dp, pcp, tp));
                }
            }
        }
        rep.output_rank = rank_of(cfg.pp_size - 1, dp, 0, 0);
    }

    const auto add_std_role = [&](std::string role, std::vector<RankId> members, GroupUsage usage,
                                  StreamDomain domain) {
        (void)add_role_impl(topo, std::move(role), std::move(members), usage, domain,
                            GroupFabricProfile::Unknown, /*update_digest=*/false);
    };

    if (group_opts.include_tp && cfg.tp_size > 1) {
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                    std::vector<RankId> members;
                    members.reserve(cfg.tp_size);
                    for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                        members.push_back(rank_of(pp, dp, pcp, tp));
                    }
                    add_std_role("tp", std::move(members), GroupUsage::General,
                                 StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_attn_tp && attn_tp_size > 1) {
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                    for (std::uint32_t adp = 0; adp < cfg.adp_size; ++adp) {
                        std::vector<RankId> members;
                        members.reserve(attn_tp_size);
                        for (std::uint32_t a = 0; a < attn_tp_size; ++a) {
                            members.push_back(rank_of(pp, dp, pcp, adp * attn_tp_size + a));
                        }
                        add_std_role("attn_tp", std::move(members), GroupUsage::General,
                                     StreamDomain::Compute);
                    }
                }
            }
        }
    }

    if (group_opts.include_adp && cfg.adp_size > 1) {
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                    for (std::uint32_t a = 0; a < attn_tp_size; ++a) {
                        std::vector<RankId> members;
                        members.reserve(cfg.adp_size);
                        for (std::uint32_t adp = 0; adp < cfg.adp_size; ++adp) {
                            members.push_back(rank_of(pp, dp, pcp, adp * attn_tp_size + a));
                        }
                        add_std_role("adp", std::move(members), GroupUsage::General,
                                     StreamDomain::Compute);
                    }
                }
            }
        }
    }

    if (group_opts.include_pcp && cfg.pcp_size > 1) {
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                    std::vector<RankId> members;
                    members.reserve(cfg.pcp_size);
                    for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                        members.push_back(rank_of(pp, dp, pcp, tp));
                    }
                    add_std_role("pcp", std::move(members), GroupUsage::General,
                                 StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_dcp && cfg.dcp_size > 1) {
        const std::uint32_t dcp_groups_per_lane = attn_tp_size / cfg.dcp_size;
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                    for (std::uint32_t adp = 0; adp < cfg.adp_size; ++adp) {
                        for (std::uint32_t g = 0; g < dcp_groups_per_lane; ++g) {
                            std::vector<RankId> members;
                            members.reserve(cfg.dcp_size);
                            for (std::uint32_t d = 0; d < cfg.dcp_size; ++d) {
                                const std::uint32_t tp =
                                    adp * attn_tp_size + g * cfg.dcp_size + d;
                                members.push_back(rank_of(pp, dp, pcp, tp));
                            }
                            add_std_role("dcp", std::move(members), GroupUsage::General,
                                         StreamDomain::Compute);
                        }
                    }
                }
            }
        }
    }

    if (group_opts.include_kv_cp && kv_cp_size > 1) {
        const std::uint32_t dcp_groups_per_lane = attn_tp_size / cfg.dcp_size;
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t adp = 0; adp < cfg.adp_size; ++adp) {
                    for (std::uint32_t g = 0; g < dcp_groups_per_lane; ++g) {
                        std::vector<RankId> members;
                        members.reserve(kv_cp_size);
                        for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                            for (std::uint32_t d = 0; d < cfg.dcp_size; ++d) {
                                const std::uint32_t tp =
                                    adp * attn_tp_size + g * cfg.dcp_size + d;
                                members.push_back(rank_of(pp, dp, pcp, tp));
                            }
                        }
                        add_std_role("kv_cp", std::move(members), GroupUsage::General,
                                     StreamDomain::Compute);
                    }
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

    const std::uint32_t ep_grids_per_dom_stage =
        static_cast<std::uint32_t>(domain_stage_ranks / ep_grid);

    if (group_opts.include_ep && cfg.ep_size > 1) {
        for (std::uint32_t d = 0; d < num_domains; ++d) {
            for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
                const std::uint32_t stage_base = (d * cfg.pp_size + pp) * domain_stage_ranks;
                for (std::uint32_t g = 0; g < ep_grids_per_dom_stage; ++g) {
                    const std::uint32_t grid_base =
                        stage_base + g * static_cast<std::uint32_t>(ep_grid);
                    for (std::uint32_t et = 0; et < etp_size; ++et) {
                        std::vector<RankId> members;
                        members.reserve(cfg.ep_size);
                        for (std::uint32_t ep = 0; ep < cfg.ep_size; ++ep) {
                            members.push_back(grid_base + ep * etp_size + et);
                        }
                        add_std_role("ep", std::move(members), GroupUsage::General,
                                     StreamDomain::Compute);
                    }
                }
            }
        }
    }

    if (group_opts.include_etp && etp_size > 1) {
        for (std::uint32_t d = 0; d < num_domains; ++d) {
            for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
                const std::uint32_t stage_base = (d * cfg.pp_size + pp) * domain_stage_ranks;
                for (std::uint32_t g = 0; g < ep_grids_per_dom_stage; ++g) {
                    const std::uint32_t grid_base =
                        stage_base + g * static_cast<std::uint32_t>(ep_grid);
                    for (std::uint32_t ep = 0; ep < cfg.ep_size; ++ep) {
                        std::vector<RankId> members;
                        members.reserve(etp_size);
                        for (std::uint32_t et = 0; et < etp_size; ++et) {
                            members.push_back(grid_base + ep * etp_size + et);
                        }
                        add_std_role("etp", std::move(members), GroupUsage::General,
                                     StreamDomain::Compute);
                    }
                }
            }
        }
    }

    if (group_opts.include_vocab_tp && vocab_tp_size > 1) {
        const std::uint32_t v_groups_per_dom_stage = domain_stage_ranks / vocab_tp_size;
        for (std::uint32_t d = 0; d < num_domains; ++d) {
            for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
                const std::uint32_t stage_base = (d * cfg.pp_size + pp) * domain_stage_ranks;
                for (std::uint32_t g = 0; g < v_groups_per_dom_stage; ++g) {
                    std::vector<RankId> members;
                    members.reserve(vocab_tp_size);
                    const std::uint32_t base = stage_base + g * vocab_tp_size;
                    for (std::uint32_t i = 0; i < vocab_tp_size; ++i) {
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
                for (std::uint32_t pcp = 0; pcp < cfg.pcp_size; ++pcp) {
                    for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                        add_std_role(role, {rank_of(pp, dp, pcp, tp), rank_of(pp + 1, dp, pcp, tp)},
                                     GroupUsage::PeerExchange, StreamDomain::Pipeline);
                    }
                }
            }
        }
    }

    if (group_opts.include_eplb_transfer && cfg.ep_size > 1) {
        for (std::uint32_t d = 0; d < num_domains; ++d) {
            for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
                const std::uint32_t stage_base = (d * cfg.pp_size + pp) * domain_stage_ranks;
                for (std::uint32_t g = 0; g < ep_grids_per_dom_stage; ++g) {
                    const std::uint32_t grid_base =
                        stage_base + g * static_cast<std::uint32_t>(ep_grid);
                    for (std::uint32_t et = 0; et < etp_size; ++et) {
                        std::vector<RankId> members;
                        members.reserve(cfg.ep_size);
                        for (std::uint32_t ep = 0; ep < cfg.ep_size; ++ep) {
                            members.push_back(grid_base + ep * etp_size + et);
                        }
                        add_std_role("eplb_transfer", std::move(members), GroupUsage::PeerExchange,
                                     StreamDomain::Transfer);
                    }
                }
            }
        }
    }

    topo.digest = topo.recompute_digest();
    return topo;
}


void validate_stage_layers(std::span<const StageLayerRange> stage_layers,
                           std::uint32_t pp_size, std::uint32_t num_hidden_layers) {
    if (stage_layers.empty()) { return; }
    if (pp_size == 0U || stage_layers.size() != pp_size) {
        throw std::invalid_argument(
            "stage_layers count (" + std::to_string(stage_layers.size()) +
            ") must equal pp_size (" + std::to_string(pp_size) + ")");
    }
    if (num_hidden_layers == 0U) {
        throw std::invalid_argument("stage_layers requires num_hidden_layers >= 1");
    }
    std::uint32_t cursor = 0U;
    for (const auto& r : stage_layers) {
        if (r.begin != cursor || r.end <= r.begin || r.end > num_hidden_layers) {
            throw std::invalid_argument(
                "explicit stage_layers must be a valid contiguous non-empty partition of [0," +
                std::to_string(num_hidden_layers) + ")");
        }
        cursor = r.end;
    }
    if (cursor != num_hidden_layers) {
        throw std::invalid_argument(
            "explicit stage_layers covers [0," + std::to_string(cursor) +
            "), expected [0," + std::to_string(num_hidden_layers) + ")");
    }
}

std::vector<StageLayerRange>
plan_balanced_stage_layers(std::span<const double> layer_costs, double embed_cost,
                           double head_cost, std::uint32_t pp_size) {
    const std::uint32_t L = static_cast<std::uint32_t>(layer_costs.size());
    std::vector<StageLayerRange> out;
    if (pp_size == 0U || L == 0U) { return out; }
    if (pp_size == 1U) {
        out.push_back(StageLayerRange{0U, L});
        return out;
    }

    bool any_positive = false;
    for (double c : layer_costs) {
        if (c > 0.0) {
            any_positive = true;
            break;
        }
    }
    if (L < pp_size || !any_positive) {
        out.reserve(pp_size);
        std::uint32_t cur = 0U;
        for (std::uint32_t st = 0U; st < pp_size; ++st) {
            const std::uint32_t cnt = (L / pp_size) + (st < (L % pp_size) ? 1U : 0U);
            out.push_back(StageLayerRange{cur, cur + cnt});
            cur += cnt;
        }
        return out;
    }

    const double ec = std::max(0.0, embed_cost);
    const double hc = std::max(0.0, head_cost);
    std::vector<double> pref(static_cast<std::size_t>(L) + 1U, 0.0);
    for (std::uint32_t i = 0U; i < L; ++i) {
        pref[static_cast<std::size_t>(i) + 1U] =
            pref[static_cast<std::size_t>(i)] + std::max(0.0, layer_costs[i]);
    }

    const auto seg_cost = [&](std::uint32_t st, std::uint32_t b, std::uint32_t e) noexcept {
        double c = pref[e] - pref[b];
        if (st == 0U) { c += ec; }
        if (st + 1U == pp_size) { c += hc; }
        return c;
    };

    const double kInf    = 1e300;
    const std::size_t cols = static_cast<std::size_t>(L) + 1U;
    std::vector<double> dp((static_cast<std::size_t>(pp_size) + 1U) * cols, kInf);
    std::vector<std::uint32_t> par((static_cast<std::size_t>(pp_size) + 1U) * cols, 0U);
    dp[0U] = 0.0;

    for (std::uint32_t s = 1U; s <= pp_size; ++s) {
        const std::uint32_t e_min = s;
        const std::uint32_t e_max = L - (pp_size - s);
        for (std::uint32_t e = e_min; e <= e_max; ++e) {
            double best          = kInf;
            std::uint32_t best_b = s - 1U;
            for (std::uint32_t b = s - 1U; b < e; ++b) {
                const double prev = dp[static_cast<std::size_t>(s - 1U) * cols + b];
                const double cand = std::max(prev, seg_cost(s - 1U, b, e));
                if (cand < best - 1e-9) {
                    best   = cand;
                    best_b = b;
                }
            }
            dp[static_cast<std::size_t>(s) * cols + e]  = best;
            par[static_cast<std::size_t>(s) * cols + e] = best_b;
        }
    }

    out.resize(pp_size);
    std::uint32_t cur = L;
    for (std::uint32_t s = pp_size; s > 0U; --s) {
        const std::uint32_t b = par[static_cast<std::size_t>(s) * cols + cur];
        out[s - 1U]           = StageLayerRange{b, cur};
        cur                   = b;
    }
    return out;
}

} // namespace ninfer::model
