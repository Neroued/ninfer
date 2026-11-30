#include "distributed/topology.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

namespace ninfer::distributed {
namespace {

void fnv_mix(std::uint64_t& hash, std::uint64_t value) noexcept {
    for (unsigned i = 0; i < 8; ++i) {
        hash ^= (value >> (i * 8)) & 0xffULL;
        hash *= 1099511628211ULL;
    }
}

void fnv_mix_string(std::uint64_t& hash, std::string_view value) noexcept {
    fnv_mix(hash, value.size());
    for (unsigned char c : value) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
}

} // namespace

std::uint32_t GroupDescription::index(RankId rank) const {
    const auto found = std::find(members.begin(), members.end(), rank);
    if (found == members.end()) throw std::invalid_argument("rank is not a group member");
    return static_cast<std::uint32_t>(found - members.begin());
}

RankId ReplicaTopology::global_rank(std::uint32_t local_index) const {
    if (local_index >= ranks.size())
        throw std::out_of_range("replica local rank index is out of range");
    return ranks[local_index];
}

RankId ReplicaTopology::global_rank(std::uint32_t pp_rank, std::uint32_t tp_rank) const {
    if (pp_rank >= pp_size || tp_rank >= tp_size)
        throw std::out_of_range("replica (pp, tp) coordinate is out of range");
    return global_rank(pp_rank * tp_size + tp_rank);
}

std::uint32_t ReplicaTopology::local_index(RankId global) const {
    const auto found = std::find(ranks.begin(), ranks.end(), global);
    if (found == ranks.end()) throw std::invalid_argument("rank does not belong to replica");
    return static_cast<std::uint32_t>(found - ranks.begin());
}

bool ReplicaTopology::contains(RankId global) const noexcept {
    return std::find(ranks.begin(), ranks.end(), global) != ranks.end();
}

std::span<const RankId> ReplicaTopology::stage_ranks(std::uint32_t pp_rank) const {
    if (pp_rank >= pp_size || static_cast<std::size_t>(pp_rank + 1) * tp_size > ranks.size())
        throw std::out_of_range("replica pipeline stage is out of range");
    return std::span<const RankId>(ranks).subspan(static_cast<std::size_t>(pp_rank) * tp_size,
                                                  tp_size);
}

const RankIdentity& ExecutionTopology::rank(RankId id) const {
    if (id >= ranks.size() || ranks[id].rank != id)
        throw std::invalid_argument("unknown topology rank");
    return ranks[id];
}

const GroupDescription& ExecutionTopology::group(GroupId id) const {
    const auto found = std::find_if(groups.begin(), groups.end(),
                                    [id](const auto& value) { return value.id == id; });
    if (found == groups.end()) throw std::invalid_argument("unknown communication group");
    return *found;
}

const ReplicaTopology& ExecutionTopology::replica(std::uint32_t replica_id) const {
    if (replica_id >= replicas.size() || replicas[replica_id].replica_id != replica_id)
        throw std::invalid_argument("unknown topology replica");
    return replicas[replica_id];
}

const ReplicaTopology& ExecutionTopology::replica_of(RankId id) const {
    return replica(rank(id).dp.rank);
}

const ExecutionDomainTopology& ExecutionTopology::domain(std::uint32_t domain_id) const {
    if (domain_id >= domains.size() || domains[domain_id].domain_id != domain_id)
        throw std::invalid_argument("unknown execution domain");
    return domains[domain_id];
}

const ExecutionDomainTopology&
ExecutionTopology::domain_of_replica(std::uint32_t replica_id) const {
    return domain(replica(replica_id).failure_domain_id);
}

const ExecutionDomainTopology& ExecutionTopology::domain_of_rank(RankId id) const {
    return domain_of_replica(rank(id).dp.rank);
}

GroupId ExecutionTopology::add_role(std::string role, std::vector<RankId> members, GroupUsage usage,
                                    StreamDomain stream_domain) {
    if (role.empty()) throw std::invalid_argument("empty communication role");
    if (members.empty()) throw std::invalid_argument("empty communication group members");
    if (usage != GroupUsage::General && usage != GroupUsage::PeerExchange)
        throw std::invalid_argument("invalid communication group usage");
    if (stream_domain > StreamDomain::Pipeline)
        throw std::invalid_argument("invalid communication stream domain");
    std::set<RankId> unique;
    for (auto member : members) {
        (void)rank(member);
        if (!unique.insert(member).second)
            throw std::invalid_argument("duplicate member in communication role");
    }
    for (const auto& existing_role : roles) {
        if (existing_role.role != role) continue;
        const auto& existing_members = group(existing_role.group).members;
        for (auto member : members)
            if (std::find(existing_members.begin(), existing_members.end(), member) !=
                existing_members.end())
                throw std::invalid_argument("rank already has a group for role " + role);
    }

    // Deduplicate physical group strictly by (usage, stream_domain, members).
    GroupId target_id = 0;
    bool found        = false;
    for (const auto& g : groups) {
        if (g.usage == usage && g.stream_domain == stream_domain && g.members == members) {
            target_id = g.id;
            found     = true;
            break;
        }
    }
    if (!found) {
        for (const auto& g : groups) target_id = std::max(target_id, g.id + 1);
        groups.push_back({target_id, std::move(members), usage, stream_domain});
    }
    roles.push_back({std::move(role), target_id});
    return target_id;
}

std::optional<GroupId> ExecutionTopology::role_group(std::string_view role,
                                                     RankId id) const noexcept {
    for (const auto& entry : roles) {
        if (entry.role != role) continue;
        const auto g = std::find_if(groups.begin(), groups.end(),
                                    [&](const auto& item) { return item.id == entry.group; });
        if (g == groups.end()) continue;
        if (std::find(g->members.begin(), g->members.end(), id) != g->members.end())
            return entry.group;
    }
    return std::nullopt;
}

std::vector<GroupId> ExecutionTopology::groups_for_rank(RankId id) const {
    (void)rank(id);
    std::vector<GroupId> out;
    for (const auto& g : groups)
        if (std::find(g.members.begin(), g.members.end(), id) != g.members.end())
            out.push_back(g.id);
    return out;
}

InterconnectTier ExecutionTopology::interconnect_tier(RankId a, RankId b) const {
    const auto& ra = rank(a);
    const auto& rb = rank(b);
    if (ra.rank == rb.rank) return InterconnectTier::IntraDevice;
    if (ra.node == rb.node) return InterconnectTier::IntraNode;
    if (ra.has_explicit_fabric && rb.has_explicit_fabric &&
        ra.interconnect_domain == rb.interconnect_domain)
        return InterconnectTier::IntraFabric;
    return InterconnectTier::CrossNode;
}

InterconnectTier ExecutionTopology::group_interconnect_tier(GroupId id) const {
    const auto& g = group(id);
    auto worst    = InterconnectTier::IntraDevice;
    for (std::size_t i = 0; i < g.members.size(); ++i)
        for (std::size_t j = i + 1; j < g.members.size(); ++j)
            worst = std::max(worst, interconnect_tier(g.members[i], g.members[j]));
    return worst;
}

GroupFabricProfile ExecutionTopology::group_fabric_profile(GroupId id,
                                                           std::uint32_t compute_units) const {
    const auto& g = group(id);
    GroupFabricProfile out;
    out.compute_units = compute_units;
    out.worst_tier    = group_interconnect_tier(id);
    std::set<std::pair<std::uint32_t, std::uint32_t>> domains_seen;
    std::set<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>> cliques_seen;
    for (auto member : g.members) {
        const auto& r = rank(member);
        domains_seen.emplace(r.node, r.fabric_domain_id);
        cliques_seen.emplace(r.node, r.fabric_domain_id, r.local_clique_id);
    }
    out.fabric_domain_count =
        static_cast<std::uint32_t>(std::max<std::size_t>(1, domains_seen.size()));
    out.local_clique_count =
        static_cast<std::uint32_t>(std::max<std::size_t>(1, cliques_seen.size()));
    return out;
}

std::uint64_t ExecutionTopology::compute_digest() const noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    fnv_mix(hash, output_rank);
    fnv_mix(hash, ranks.size());
    for (const auto& r : ranks) {
        fnv_mix(hash, r.rank);
        fnv_mix(hash, r.node);
        fnv_mix(hash, r.local_rank);
        fnv_mix(hash, static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.device)));
        for (const auto c : {r.tp, r.ep, r.dp, r.pp, r.adp, r.vocab_tp}) {
            fnv_mix(hash, c.rank);
            fnv_mix(hash, c.size);
        }
        fnv_mix(hash, r.interconnect_domain);
        fnv_mix(hash, r.has_explicit_fabric ? 1ULL : 0ULL);
        fnv_mix(hash, r.fabric_domain_id);
        fnv_mix(hash, r.local_clique_id);
    }
    fnv_mix(hash, groups.size());
    for (const auto& g : groups) {
        fnv_mix(hash, g.id);
        fnv_mix(hash, static_cast<std::uint64_t>(g.usage));
        fnv_mix(hash, static_cast<std::uint64_t>(g.stream_domain));
        fnv_mix(hash, g.members.size());
        for (auto member : g.members) fnv_mix(hash, member);
    }
    fnv_mix(hash, roles.size());
    for (const auto& role : roles) {
        fnv_mix_string(hash, role.role);
        fnv_mix(hash, role.group);
    }
    fnv_mix(hash, replicas.size());
    for (const auto& rep : replicas) {
        fnv_mix(hash, rep.replica_id);
        fnv_mix(hash, rep.failure_domain_id);
        fnv_mix(hash, rep.pp_size);
        fnv_mix(hash, rep.tp_size);
        fnv_mix(hash, rep.adp_size);
        fnv_mix(hash, rep.ep_size);
        fnv_mix(hash, rep.vocab_tp_size);
        fnv_mix(hash, rep.output_rank);
        fnv_mix(hash, rep.ranks.size());
        for (auto member : rep.ranks) fnv_mix(hash, member);
        fnv_mix(hash, rep.stage_layers.size());
        for (const auto& range : rep.stage_layers) {
            fnv_mix(hash, range.begin);
            fnv_mix(hash, range.end);
        }
    }
    fnv_mix(hash, domains.size());
    for (const auto& d : domains) {
        fnv_mix(hash, d.domain_id);
        fnv_mix(hash, d.coupled_ep ? 1ULL : 0ULL);
        fnv_mix(hash, d.replica_ids.size());
        for (auto rid : d.replica_ids) fnv_mix(hash, rid);
        fnv_mix(hash, d.ranks.size());
        for (auto member : d.ranks) fnv_mix(hash, member);
    }
    return hash ? hash : 1;
}

void ExecutionTopology::validate(const DeploymentOptions& deployment) const {
    validate_deployment(deployment);
    if (!plan || ranks.size() != deployment.ranks.size() || output_rank >= ranks.size())
        throw std::invalid_argument("invalid execution topology identity");
    std::map<std::uint32_t, const DeploymentNode*> node_by_id;
    for (const auto& node : deployment.nodes) node_by_id.emplace(node.id, &node);

    for (const auto& expected : deployment.ranks) {
        const auto& actual = rank(expected.rank);
        if (actual.node != expected.node || actual.device != expected.device ||
            actual.fabric_domain_id != expected.fabric_domain_id ||
            actual.local_clique_id != expected.local_clique_id)
            throw std::invalid_argument("topology differs from deployed rank placement");
        const auto local =
            std::count_if(deployment.ranks.begin(), deployment.ranks.end(), [&](const auto& r) {
                return r.node == actual.node && r.rank < actual.rank;
            });
        if (actual.local_rank != static_cast<std::uint32_t>(local))
            throw std::invalid_argument("topology has an invalid local rank");
        for (const auto coordinate :
             {actual.tp, actual.ep, actual.dp, actual.pp, actual.adp, actual.vocab_tp})
            if (!coordinate.size || coordinate.rank >= coordinate.size)
                throw std::invalid_argument("invalid parallel coordinate");
        const auto& p       = deployment.parallel;
        const auto exp_vtp  = resolved_vocab_tp(p);
        if (actual.tp.size != p.tp || actual.ep.size != p.ep || actual.dp.size != p.dp ||
            actual.pp.size != p.pp || actual.adp.size != p.adp || actual.vocab_tp.size != exp_vtp)
            throw std::invalid_argument("topology differs from requested parallel sizes");
        const auto* node = node_by_id.at(actual.node);
        if (actual.has_explicit_fabric != node->interconnect_domain.has_value())
            throw std::invalid_argument("topology fabric domain flag differs from deployment node");
        if (node->interconnect_domain && actual.interconnect_domain != *node->interconnect_domain)
            throw std::invalid_argument("topology interconnect domain differs from deployment node");
    }

    std::set<GroupId> ids;
    for (const auto& g : groups) {
        if (g.usage != GroupUsage::General && g.usage != GroupUsage::PeerExchange)
            throw std::invalid_argument("invalid communication group usage");
        if (g.stream_domain > StreamDomain::Pipeline)
            throw std::invalid_argument("invalid communication stream domain");
        if (g.members.empty() || !ids.insert(g.id).second)
            throw std::invalid_argument("empty or duplicate communication group");
        std::set<RankId> members;
        for (auto r : g.members)
            if (r >= ranks.size() || !members.insert(r).second)
                throw std::invalid_argument("invalid communication group membership");
    }

    std::map<std::string, std::set<RankId>> roles_by_rank;
    for (const auto& role : roles) {
        if (role.role.empty()) throw std::invalid_argument("empty communication role");
        for (auto r : group(role.group).members)
            if (!roles_by_rank[role.role].insert(r).second)
                throw std::invalid_argument("rank has multiple groups for one role");
    }

    if (!replicas.empty() || !domains.empty()) {
        const auto& p = deployment.parallel;
        if (replicas.size() != p.dp)
            throw std::invalid_argument("topology replica count differs from parallel.dp");
        const std::uint32_t expected_replicas_per_domain = p.ep > p.tp ? (p.ep / p.tp) : 1U;
        const std::uint32_t expected_domains             = p.dp / expected_replicas_per_domain;
        if (domains.size() != expected_domains)
            throw std::invalid_argument("topology domain count differs from failure-domain partition");

        std::set<RankId> covered_ranks;
        for (std::uint32_t rep_id = 0; rep_id < replicas.size(); ++rep_id) {
            const auto& rep = replicas[rep_id];
            if (rep.replica_id != rep_id || rep.pp_size != p.pp || rep.tp_size != p.tp ||
                rep.adp_size != p.adp || rep.ep_size != p.ep ||
                rep.vocab_tp_size != resolved_vocab_tp(p))
                throw std::invalid_argument("replica topology metadata mismatch");
            if (rep.ranks.size() != static_cast<std::size_t>(p.pp) * p.tp)
                throw std::invalid_argument("replica rank count differs from pp * tp");
            if (!rep.contains(rep.output_rank))
                throw std::invalid_argument("replica output rank is outside the replica");
            const auto& out_rank = rank(rep.output_rank);
            if (out_rank.pp.rank != p.pp - 1 || out_rank.tp.rank != 0)
                throw std::invalid_argument("replica output rank must be final stage tp_rank 0");
            for (std::uint32_t pp = 0; pp < p.pp; ++pp) {
                for (std::uint32_t tp = 0; tp < p.tp; ++tp) {
                    const auto global = rep.global_rank(pp, tp);
                    const auto& id    = rank(global);
                    if (id.dp.rank != rep_id || id.pp.rank != pp || id.tp.rank != tp)
                        throw std::invalid_argument(
                            "replica global <-> local rank bijection is inconsistent");
                    if (!covered_ranks.insert(global).second)
                        throw std::invalid_argument("rank appears in multiple replicas");
                }
            }
            if (!rep.stage_layers.empty()) {
                if (rep.stage_layers.size() != p.pp)
                    throw std::invalid_argument("replica stage_layers length differs from pp");
                std::uint32_t cursor = 0;
                for (const auto& range : rep.stage_layers) {
                    if (range.begin != cursor || range.end <= range.begin)
                        throw std::invalid_argument("stage_layers must form contiguous nonempty ranges");
                    cursor = range.end;
                }
            }
        }
        if (covered_ranks.size() != ranks.size())
            throw std::invalid_argument("replicas do not cover all ranks");

        std::set<std::uint32_t> covered_replicas;
        std::set<RankId> covered_domain_ranks;
        for (std::uint32_t dom_id = 0; dom_id < domains.size(); ++dom_id) {
            const auto& dom = domains[dom_id];
            if (dom.domain_id != dom_id || dom.coupled_ep != (p.ep > p.tp) ||
                dom.replica_ids.size() != expected_replicas_per_domain)
                throw std::invalid_argument("execution domain metadata mismatch");
            std::set<RankId> expected_ranks;
            for (auto rep_id : dom.replica_ids) {
                const auto& rep = replica(rep_id);
                if (rep.failure_domain_id != dom_id || !covered_replicas.insert(rep_id).second)
                    throw std::invalid_argument("replica domain assignment is inconsistent");
                for (auto r : rep.ranks) expected_ranks.insert(r);
            }
            std::set<RankId> actual_ranks(dom.ranks.begin(), dom.ranks.end());
            if (actual_ranks.size() != dom.ranks.size() || actual_ranks != expected_ranks)
                throw std::invalid_argument("domain ranks differ from member replicas");
            for (auto r : dom.ranks)
                if (!covered_domain_ranks.insert(r).second)
                    throw std::invalid_argument("rank appears in multiple execution domains");
        }
        if (covered_replicas.size() != replicas.size() ||
            covered_domain_ranks.size() != ranks.size())
            throw std::invalid_argument("execution domains do not partition all replicas and ranks");
    }
}

ExecutionTopology build_cluster_topology(const DeploymentOptions& deployment,
                                         std::span<const StageLayerRange> stage_layers) {
    validate_deployment(deployment);
    const auto& p = deployment.parallel;
    if (!stage_layers.empty()) {
        if (stage_layers.size() != p.pp)
            throw std::invalid_argument("stage_layers length differs from parallel.pp");
        std::uint32_t cursor = 0;
        for (const auto& range : stage_layers) {
            if (range.begin != cursor || range.end <= range.begin)
                throw std::invalid_argument("stage_layers must form contiguous nonempty ranges");
            cursor = range.end;
        }
    }

    std::map<std::uint32_t, const DeploymentNode*> node_by_id;
    for (const auto& node : deployment.nodes) node_by_id.emplace(node.id, &node);

    auto sorted_ranks = deployment.ranks;
    std::sort(sorted_ranks.begin(), sorted_ranks.end(),
              [](const auto& a, const auto& b) { return a.rank < b.rank; });

    ExecutionTopology topology;
    topology.ranks.resize(sorted_ranks.size());

    const bool coupled_ep                    = p.ep > p.tp;
    const std::uint32_t replicas_per_domain  = coupled_ep ? (p.ep / p.tp) : 1U;
    const std::uint32_t num_domains          = p.dp / replicas_per_domain;
    const std::uint32_t ranks_per_domain     = replicas_per_domain * p.pp * p.tp;
    const std::uint32_t tp_per_adp           = p.tp / p.adp;
    const std::uint32_t tp_per_intra_ep      = coupled_ep ? 1U : (p.tp / p.ep);
    const std::uint32_t vtp                  = resolved_vocab_tp(p);

    std::map<std::uint32_t, std::uint32_t> local_counter;
    for (const auto& dr : sorted_ranks) {
        const auto r = dr.rank;
        std::uint32_t dp_rank = 0, pp_rank = 0, tp_rank = 0, ep_rank = 0;
        if (!coupled_ep) {
            tp_rank = r % p.tp;
            pp_rank = (r / p.tp) % p.pp;
            dp_rank = r / (p.tp * p.pp);
            ep_rank = tp_rank / tp_per_intra_ep;
        } else {
            const auto dom_id   = r / ranks_per_domain;
            const auto in_dom   = r % ranks_per_domain;
            pp_rank             = in_dom / (replicas_per_domain * p.tp);
            const auto in_stage = in_dom % (replicas_per_domain * p.tp);
            const auto local_dp = in_stage / p.tp;
            tp_rank             = in_stage % p.tp;
            dp_rank             = dom_id * replicas_per_domain + local_dp;
            ep_rank             = in_stage;
        }
        const auto adp_rank      = tp_rank / tp_per_adp;
        const auto vocab_tp_rank =
            (vtp <= p.tp) ? (tp_rank / (p.tp / vtp)) : (ep_rank / (p.ep / vtp));
        const auto* node         = node_by_id.at(dr.node);

        RankIdentity id;
        id.rank                = r;
        id.node                = dr.node;
        id.local_rank          = local_counter[dr.node]++;
        id.device              = dr.device;
        id.tp                  = {tp_rank, p.tp};
        id.ep                  = {ep_rank, p.ep};
        id.dp                  = {dp_rank, p.dp};
        id.pp                  = {pp_rank, p.pp};
        id.adp                 = {adp_rank, p.adp};
        id.vocab_tp            = {vocab_tp_rank, vtp};
        id.has_explicit_fabric = node->interconnect_domain.has_value();
        id.interconnect_domain = node->interconnect_domain.value_or(node->id);
        id.fabric_domain_id    = dr.fabric_domain_id;
        id.local_clique_id     = dr.local_clique_id;
        topology.ranks[r]      = id;
    }

    topology.replicas.resize(p.dp);
    for (std::uint32_t dp = 0; dp < p.dp; ++dp) {
        auto& rep             = topology.replicas[dp];
        rep.replica_id        = dp;
        rep.failure_domain_id = dp / replicas_per_domain;
        rep.pp_size           = p.pp;
        rep.tp_size           = p.tp;
        rep.adp_size          = p.adp;
        rep.ep_size           = p.ep;
        rep.vocab_tp_size     = vtp;
        rep.ranks.resize(static_cast<std::size_t>(p.pp) * p.tp);
        if (!stage_layers.empty()) rep.stage_layers.assign(stage_layers.begin(), stage_layers.end());
    }
    for (const auto& id : topology.ranks) {
        auto& rep                                            = topology.replicas[id.dp.rank];
        rep.ranks[static_cast<std::size_t>(id.pp.rank) * p.tp + id.tp.rank] = id.rank;
    }
    for (auto& rep : topology.replicas) rep.output_rank = rep.global_rank(p.pp - 1, 0);
    topology.output_rank = topology.replicas.front().output_rank;

    topology.domains.resize(num_domains);
    for (std::uint32_t d = 0; d < num_domains; ++d) {
        auto& dom      = topology.domains[d];
        dom.domain_id  = d;
        dom.coupled_ep = coupled_ep;
        for (std::uint32_t offset = 0; offset < replicas_per_domain; ++offset) {
            const auto rep_id = d * replicas_per_domain + offset;
            dom.replica_ids.push_back(rep_id);
            for (auto r : topology.replicas[rep_id].ranks) dom.ranks.push_back(r);
        }
        std::sort(dom.ranks.begin(), dom.ranks.end());
    }

    topology.plan = topology.compute_digest();
    topology.validate(deployment);
    return topology;
}

void add_standard_roles(ExecutionTopology& topology, const StandardRoleOptions& options) {
    if (topology.replicas.empty())
        throw std::logic_error("add_standard_roles requires a populated cluster topology");

    const auto& rep0   = topology.replicas.front();
    const auto pp      = rep0.pp_size;
    const auto tp      = rep0.tp_size;
    const auto adp     = rep0.adp_size;
    const auto ep      = rep0.ep_size;
    const auto vtp     = rep0.vocab_tp_size;

    // 1. Per-(replica, stage) TP groups on Compute stream.
    if (tp > 1) {
        for (const auto& rep : topology.replicas) {
            for (std::uint32_t stage = 0; stage < pp; ++stage) {
                const auto span = rep.stage_ranks(stage);
                std::vector<RankId> members(span.begin(), span.end());
                if (options.include_tensor)
                    (void)topology.add_role("tensor", members, GroupUsage::General,
                                            StreamDomain::Compute);
                if (options.include_vision && stage == 0)
                    (void)topology.add_role("vision", members, GroupUsage::General,
                                            StreamDomain::Compute);
                if (options.include_ple)
                    (void)topology.add_role("ple", members, GroupUsage::General,
                                            StreamDomain::Compute);
                if (options.include_attention) {
                    const auto group_width = tp / adp;
                    if (group_width > 1) {
                        for (std::uint32_t a = 0; a < adp; ++a) {
                            std::vector<RankId> att(members.begin() + a * group_width,
                                                    members.begin() + (a + 1) * group_width);
                            (void)topology.add_role("attention", std::move(att),
                                                    GroupUsage::General, StreamDomain::Compute);
                        }
                    } else {
                        // adp == tp: attention collective (if any) spans TP members on Compute.
                        (void)topology.add_role("attention", members, GroupUsage::General,
                                                StreamDomain::Compute);
                    }
                }
                if (options.include_context && adp > 1) {
                    // Context migration runs on Transfer stream — strictly isolated from Compute.
                    (void)topology.add_role("context", members, GroupUsage::PeerExchange,
                                            StreamDomain::Transfer);
                }
            }
        }
    }

    // 1b. Vocabulary groups on final stage (pp - 1), decoupled from TP (deduplicates onto
    //     tensor/expert physical group automatically when members match!).
    if (options.include_vocabulary && vtp > 1) {
        const auto final_stage = pp - 1;
        if (vtp <= tp) {
            const auto slice_lanes = tp / vtp;
            for (const auto& rep : topology.replicas) {
                for (std::uint32_t lane = 0; lane < slice_lanes; ++lane) {
                    std::vector<RankId> members;
                    members.reserve(vtp);
                    for (std::uint32_t v = 0; v < vtp; ++v)
                        members.push_back(rep.global_rank(final_stage, v * slice_lanes + lane));
                    (void)topology.add_role("vocabulary", std::move(members), GroupUsage::General,
                                            StreamDomain::Compute);
                }
            }
        } else {
            // Cross-replica coupled-domain vocabulary sharding (e.g. dp=8, tp=1, ep=8, vocab_tp=8).
            const auto sub_groups = ep / vtp;
            for (const auto& dom : topology.domains) {
                std::vector<RankId> stage_members;
                stage_members.reserve(ep);
                for (auto rep_id : dom.replica_ids) {
                    const auto span = topology.replica(rep_id).stage_ranks(final_stage);
                    stage_members.insert(stage_members.end(), span.begin(), span.end());
                }
                for (std::uint32_t g = 0; g < sub_groups; ++g) {
                    std::vector<RankId> members;
                    members.reserve(vtp);
                    for (std::uint32_t v = 0; v < vtp; ++v)
                        members.push_back(stage_members[v * sub_groups + g]);
                    (void)topology.add_role("vocabulary", std::move(members), GroupUsage::General,
                                            StreamDomain::Compute);
                }
            }
        }
    }

    // 2. Expert groups (never cross PP stages) on Compute stream.
    if (options.include_expert && ep > 1) {
        if (ep <= tp) {
            // Intra-replica EP: ranks with equal (dp, pp, tp_rank % (tp / ep)) form an EP group.
            const auto slice_lanes = tp / ep;
            for (const auto& rep : topology.replicas) {
                for (std::uint32_t stage = 0; stage < pp; ++stage) {
                    for (std::uint32_t lane = 0; lane < slice_lanes; ++lane) {
                        std::vector<RankId> members;
                        members.reserve(ep);
                        for (std::uint32_t e = 0; e < ep; ++e)
                            members.push_back(rep.global_rank(stage, e * slice_lanes + lane));
                        (void)topology.add_role("expert", std::move(members), GroupUsage::General,
                                                StreamDomain::Compute);
                    }
                }
            }
        } else {
            // Cross-replica coupled EP: all ranks in the same (domain, stage) share one EP group.
            for (const auto& dom : topology.domains) {
                for (std::uint32_t stage = 0; stage < pp; ++stage) {
                    std::vector<RankId> members;
                    members.reserve(ep);
                    for (auto rep_id : dom.replica_ids) {
                        const auto span = topology.replica(rep_id).stage_ranks(stage);
                        members.insert(members.end(), span.begin(), span.end());
                    }
                    (void)topology.add_role("expert", std::move(members), GroupUsage::General,
                                            StreamDomain::Compute);
                }
            }
        }
    }

    // 3. Directed PP stage edges on Pipeline stream (isolated from Compute & Transfer).
    if (options.include_pipeline && pp > 1) {
        for (const auto& rep : topology.replicas) {
            for (std::uint32_t stage = 0; stage + 1 < pp; ++stage) {
                const std::string role =
                    "pp_stage_" + std::to_string(stage) + "_to_" + std::to_string(stage + 1);
                for (std::uint32_t lane = 0; lane < tp; ++lane) {
                    std::vector<RankId> edge{rep.global_rank(stage, lane),
                                             rep.global_rank(stage + 1, lane)};
                    (void)topology.add_role(role, std::move(edge), GroupUsage::PeerExchange,
                                            StreamDomain::Pipeline);
                }
            }
        }
    }

    topology.plan = topology.compute_digest();
}

std::string process_name(const RankIdentity& r) {
    std::string out = "ninfer-worker [r" + std::to_string(r.rank);
    if (r.dp.size > 1) out += " dp" + std::to_string(r.dp.rank);
    if (r.pp.size > 1) out += " pp" + std::to_string(r.pp.rank);
    if (r.tp.size > 1) out += " tp" + std::to_string(r.tp.rank);
    if (r.adp.size > 1) out += " adp" + std::to_string(r.adp.rank);
    if (r.ep.size > 1) out += " ep" + std::to_string(r.ep.rank);
    if (r.vocab_tp.size > std::max<std::uint32_t>(1U, r.tp.size))
        out += " vtp" + std::to_string(r.vocab_tp.rank);
    out += ']';
    return out;
}

std::string rank_description(const RankIdentity& r) {
    const auto coordinate = [](ParallelCoordinate c) {
        return std::to_string(c.rank) + "/" + std::to_string(c.size);
    };
    return "node=" + std::to_string(r.node) + " rank=" + std::to_string(r.rank) +
           " local=" + std::to_string(r.local_rank) + " cuda=" + std::to_string(r.device) +
           " | TP=" + coordinate(r.tp) + " EP=" + coordinate(r.ep) + " DP=" + coordinate(r.dp) +
           " PP=" + coordinate(r.pp) + " ADP=" + coordinate(r.adp) +
           " VTP=" + coordinate(r.vocab_tp);
}

} // namespace ninfer::distributed
