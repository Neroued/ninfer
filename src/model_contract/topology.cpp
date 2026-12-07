#include "ninfer/model/topology.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::model {
namespace {

void hash_u64(Hasher128& h, std::uint64_t v) noexcept { h.update(std::as_bytes(std::span(&v, 1))); }

void hash_coord(Hasher128& h, ParallelCoordinate c) noexcept {
    hash_u64(h, c.rank);
    hash_u64(h, c.size);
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

GroupId ExecutionTopology::add_role(std::string role, std::vector<RankId> members, GroupUsage usage,
                                    StreamDomain stream_domain) {
    if (role.empty()) throw std::invalid_argument("ExecutionTopology::add_role empty role");
    if (members.empty()) throw std::invalid_argument("ExecutionTopology::add_role empty members");
    for (RankId r : members) {
        if (r >= ranks.size()) {
            throw std::out_of_range("ExecutionTopology::add_role member rank out of range");
        }
    }

    // Deduplicate physical groups ONLY when (usage, stream_domain, members) match identically.
    GroupId gid = static_cast<GroupId>(groups.size());
    for (const auto& g : groups) {
        if (g.usage == usage && g.stream_domain == stream_domain && g.members == members) {
            gid = g.id;
            break;
        }
    }
    if (gid == groups.size()) {
        groups.push_back(GroupDescription{gid, std::move(members), usage, stream_domain});
    }

    roles.push_back(RoleGroup{std::move(role), gid});
    digest = recompute_digest();
    return gid;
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
    hash_u64(h, 1);
    hash_u64(h, ranks.size());
    for (const auto& r : ranks) {
        hash_u64(h, r.rank);
        hash_u64(h, r.locality.node_id);
        hash_u64(h, r.locality.domain_id);
        hash_u64(h, r.locality.clique_id);
        hash_coord(h, r.dp);
        hash_coord(h, r.pp);
        hash_coord(h, r.tp);
        hash_coord(h, r.cp);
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
            hash_u64(h, static_cast<std::uint64_t>(sl.phase));
        }
    }
    hash_u64(h, groups.size());
    for (const auto& g : groups) {
        hash_u64(h, g.id);
        hash_u64(h, static_cast<std::uint64_t>(g.usage));
        hash_u64(h, static_cast<std::uint64_t>(g.stream_domain));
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
        cfg.ep_size == 0 || cfg.vocab_tp_size == 0) {
        throw std::invalid_argument("ParallelConfig all axis sizes must be positive");
    }

    const std::uint64_t stage_replica_ranks = static_cast<std::uint64_t>(cfg.tp_size) * cfg.cp_size;
    const std::uint64_t stage_world_ranks   = stage_replica_ranks * cfg.dp_size;
    const std::uint64_t world_size_u64      = stage_world_ranks * cfg.pp_size;
    if (world_size_u64 > 1'000'000ULL) {
        throw std::invalid_argument("ParallelConfig world size exceeds sanity bound");
    }
    const std::uint32_t world_size = static_cast<std::uint32_t>(world_size_u64);

    if ((stage_world_ranks % cfg.ep_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig ep_size must divide dp_size * tp_size * cp_size");
    }
    if ((stage_world_ranks % cfg.vocab_tp_size) != 0) {
        throw std::invalid_argument(
            "ParallelConfig vocab_tp_size must divide dp_size * tp_size * cp_size");
    }
    if (!cfg.rank_localities.empty() && cfg.rank_localities.size() != world_size) {
        throw std::invalid_argument("ParallelConfig rank_localities length must equal world_size");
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

    // Canonical rank layout: ((pp * dp_size + dp) * cp_size + cp) * tp_size + tp.
    // Keeps TP, CP, and intra-stage EP peers contiguous on the same node/clique.
    const auto rank_of = [&](std::uint32_t pp, std::uint32_t dp, std::uint32_t cp,
                             std::uint32_t tp) noexcept -> RankId {
        return static_cast<RankId>(((pp * cfg.dp_size + dp) * cfg.cp_size + cp) * cfg.tp_size + tp);
    };

    for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
        for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
            for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                    const RankId r                  = rank_of(pp, dp, cp, tp);
                    const std::uint32_t stage_local = (dp * cfg.cp_size + cp) * cfg.tp_size + tp;
                    RankIdentity id;
                    id.rank     = r;
                    id.dp       = {dp, cfg.dp_size};
                    id.pp       = {pp, cfg.pp_size};
                    id.tp       = {tp, cfg.tp_size};
                    id.cp       = {cp, cfg.cp_size};
                    id.ep       = {stage_local % cfg.ep_size, cfg.ep_size};
                    id.vocab_tp = {stage_local % cfg.vocab_tp_size, cfg.vocab_tp_size};
                    if (!cfg.rank_localities.empty()) {
                        id.locality = cfg.rank_localities[r];
                    } else {
                        id.locality = Locality{r / rpn, 0, r / rpc};
                    }
                    topo.ranks[r] = id;
                }
            }
        }
    }

    // Build coupled execution domains.
    const bool coupled_ep    = cfg.ep_size > stage_replica_ranks;
    const bool coupled_vocab = cfg.vocab_tp_size > stage_replica_ranks;
    const std::uint32_t ep_replicas =
        coupled_ep ? static_cast<std::uint32_t>(cfg.ep_size / stage_replica_ranks) : 1U;
    const std::uint32_t vocab_replicas =
        coupled_vocab ? static_cast<std::uint32_t>(cfg.vocab_tp_size / stage_replica_ranks) : 1U;
    const std::uint32_t replicas_per_domain = std::max(ep_replicas, vocab_replicas);
    if ((cfg.dp_size % replicas_per_domain) != 0) {
        throw std::invalid_argument(
            "ParallelConfig dp_size must be divisible by coupled domain replica count");
    }
    const std::uint32_t num_domains = cfg.dp_size / replicas_per_domain;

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

    // Attach standard stream-isolated communication groups.
    if (group_opts.include_tp && cfg.tp_size > 1) {
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                    std::vector<RankId> members;
                    members.reserve(cfg.tp_size);
                    for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                        members.push_back(rank_of(pp, dp, cp, tp));
                    }
                    topo.add_role("tp", std::move(members), GroupUsage::General,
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
                    topo.add_role("cp", std::move(members), GroupUsage::General,
                                  StreamDomain::Compute);
                }
            }
        }
    }

    if (group_opts.include_ep && cfg.ep_size > 1) {
        const std::uint32_t ep_groups_per_stage =
            static_cast<std::uint32_t>(stage_world_ranks / cfg.ep_size);
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t g = 0; g < ep_groups_per_stage; ++g) {
                std::vector<RankId> members;
                members.reserve(cfg.ep_size);
                const std::uint32_t base =
                    pp * static_cast<std::uint32_t>(stage_world_ranks) + g * cfg.ep_size;
                for (std::uint32_t i = 0; i < cfg.ep_size; ++i) members.push_back(base + i);
                topo.add_role("ep", std::move(members), GroupUsage::General, StreamDomain::Compute);
            }
        }
    }

    if (group_opts.include_vocab_tp && cfg.vocab_tp_size > 1) {
        const std::uint32_t v_groups_per_stage =
            static_cast<std::uint32_t>(stage_world_ranks / cfg.vocab_tp_size);
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t g = 0; g < v_groups_per_stage; ++g) {
                std::vector<RankId> members;
                members.reserve(cfg.vocab_tp_size);
                const std::uint32_t base =
                    pp * static_cast<std::uint32_t>(stage_world_ranks) + g * cfg.vocab_tp_size;
                for (std::uint32_t i = 0; i < cfg.vocab_tp_size; ++i) members.push_back(base + i);
                topo.add_role("vocab_tp", std::move(members), GroupUsage::General,
                              StreamDomain::Compute);
            }
        }
    }

    // Transfer stream is strictly isolated from Compute stream even when members coincide.
    if (group_opts.include_transfer && world_size > 1) {
        for (const auto& rep : topo.replicas) {
            if (rep.ranks.size() > 1) {
                topo.add_role("context_transfer", rep.ranks, GroupUsage::PeerExchange,
                              StreamDomain::Transfer);
            }
        }
    }

    // Pipeline stream carries directed stage_i -> stage_{i+1} links.
    if (group_opts.include_pipeline && cfg.pp_size > 1) {
        for (std::uint32_t pp = 0; pp + 1 < cfg.pp_size; ++pp) {
            const std::string role =
                "pp_stage_" + std::to_string(pp) + "_to_" + std::to_string(pp + 1);
            for (std::uint32_t dp = 0; dp < cfg.dp_size; ++dp) {
                for (std::uint32_t cp = 0; cp < cfg.cp_size; ++cp) {
                    for (std::uint32_t tp = 0; tp < cfg.tp_size; ++tp) {
                        topo.add_role(role, {rank_of(pp, dp, cp, tp), rank_of(pp + 1, dp, cp, tp)},
                                      GroupUsage::PeerExchange, StreamDomain::Pipeline);
                    }
                }
            }
        }
    }

    if (group_opts.include_eplb_transfer && cfg.ep_size > 1) {
        const std::uint32_t ep_groups_per_stage =
            static_cast<std::uint32_t>(stage_world_ranks / cfg.ep_size);
        for (std::uint32_t pp = 0; pp < cfg.pp_size; ++pp) {
            for (std::uint32_t g = 0; g < ep_groups_per_stage; ++g) {
                std::vector<RankId> members;
                members.reserve(cfg.ep_size);
                for (std::uint32_t e = 0; e < cfg.ep_size; ++e) {
                    const std::uint32_t stage_local = g * cfg.ep_size + e;
                    const std::uint32_t tp          = stage_local % cfg.tp_size;
                    const std::uint32_t cp          = (stage_local / cfg.tp_size) % cfg.cp_size;
                    const std::uint32_t dp          = stage_local / (cfg.tp_size * cfg.cp_size);
                    members.push_back(rank_of(pp, dp, cp, tp));
                }
                topo.add_role("eplb_transfer", std::move(members), GroupUsage::General,
                              StreamDomain::Transfer);
            }
        }
    }

    topo.digest = topo.recompute_digest();
    return topo;
}

} // namespace ninfer::model
