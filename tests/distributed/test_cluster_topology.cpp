#include "distributed/topology.h"
#if NINFER_ENABLE_DISTRIBUTED
#    include "distributed/wire.h"
#endif

#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
namespace dist = ninfer::distributed;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Fn>
void require_throws(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

DeploymentOptions make_deployment(ParallelOptions parallel, std::uint32_t nodes,
                                  std::uint32_t ranks_per_node,
                                  std::optional<std::uint32_t> explicit_fabric = std::nullopt) {
    DeploymentOptions d;
    d.coordinator_node = 0;
    d.control_host     = "127.0.0.1";
    d.parallel         = parallel;
    for (std::uint32_t n = 0; n < nodes; ++n) {
        DeploymentNode node;
        node.id                  = n;
        node.ssh                 = n == 0 ? "" : ("node" + std::to_string(n));
        node.worker              = "/opt/ninfer/ninfer-worker";
        node.artifact            = "/srv/models/model.ninfer";
        node.interconnect_domain = explicit_fabric;
        d.nodes.push_back(std::move(node));
    }
    std::uint32_t rank = 0;
    for (std::uint32_t n = 0; n < nodes; ++n) {
        for (std::uint32_t dev = 0; dev < ranks_per_node; ++dev) {
            d.ranks.push_back({rank++, n, static_cast<int>(dev)});
        }
    }
    return d;
}

void verify_wire_roundtrip(const DeploymentOptions& deployment,
                           const dist::ExecutionTopology& topology) {
#if NINFER_ENABLE_DISTRIBUTED
    dist::wire::Encoder out;
    dist::wire::encode(out, topology);
    const auto bytes = std::move(out).take();
    dist::wire::Decoder in(bytes);
    const auto decoded = dist::wire::decode_topology(in);
    in.finish();
    decoded.validate(deployment);
    require(decoded.plan == topology.plan && decoded.output_rank == topology.output_rank &&
                decoded.ranks == topology.ranks && decoded.groups == topology.groups &&
                decoded.roles == topology.roles && decoded.replicas == topology.replicas &&
                decoded.domains == topology.domains &&
                decoded.compute_digest() == topology.compute_digest(),
            "ExecutionTopology wire roundtrip lost fields or changed digest");
#else
    (void)deployment;
    (void)topology;
#endif
}

void test_8gpu_coupled_ep_and_stream_isolation() {
    // Flagship Decode: dp4 + tp2 + adp2 + ep8 on 1x8 node
    const auto dep = make_deployment({.tp = 2, .ep = 8, .dp = 4, .pp = 1, .adp = 2}, 1, 8);
    auto topo      = dist::build_cluster_topology(dep);
    dist::add_standard_roles(topo, {.include_tensor     = true,
                                    .include_expert     = true,
                                    .include_attention  = true,
                                    .include_vocabulary = true,
                                    .include_context    = true,
                                    .include_pipeline   = false,
                                    .include_vision     = true,
                                    .include_ple        = true});
    topo.validate(dep);

    require(topo.replicas.size() == 4, "dp4 must build 4 replicas");
    require(topo.domains.size() == 1 && topo.domains[0].coupled_ep &&
                topo.domains[0].replica_ids == std::vector<std::uint32_t>{0, 1, 2, 3},
            "dp4+tp2+ep8 must place all 4 replicas in 1 coupled execution domain");

    for (std::uint32_t dp = 0; dp < 4; ++dp) {
        const auto& rep = topo.replica(dp);
        require(rep.failure_domain_id == 0 && rep.ranks.size() == 2,
                "dp4+tp2 replica metadata mismatch");
        for (std::uint32_t tp = 0; tp < 2; ++tp) {
            const auto g = rep.global_rank(0, tp);
            require(rep.local_index(g) == tp, "global <-> local bijection broken");
            require(topo.rank(g).dp.rank == dp && topo.rank(g).tp.rank == tp &&
                        topo.rank(g).adp.rank == tp && topo.rank(g).ep.rank == dp * 2 + tp,
                    "dp4+tp2+adp2+ep8 coordinates mismatch");
        }
        // Check stream-domain isolation: tensor/vocabulary/ple/vision share Compute group,
        // context is strictly isolated onto Transfer stream!
        const auto r0      = rep.global_rank(0, 0);
        const auto tensor  = topo.role_group("tensor", r0);
        const auto vocab   = topo.role_group("vocabulary", r0);
        const auto ple     = topo.role_group("ple", r0);
        const auto vision  = topo.role_group("vision", r0);
        const auto context = topo.role_group("context", r0);
        const auto expert  = topo.role_group("expert", r0);
        require(tensor && vocab && ple && vision && context && expert,
                "expected all roles to be registered");
        require(*tensor == *vocab && *tensor == *ple && *tensor == *vision,
                "Compute-stream TP roles with identical members should share 1 physical group");
        require(*context != *tensor,
                "Transfer-stream context group MUST NOT share communicator with Compute tensor");
        require(topo.group(*tensor).stream_domain == dist::StreamDomain::Compute &&
                    topo.group(*context).stream_domain == dist::StreamDomain::Transfer &&
                    topo.group(*context).usage == dist::GroupUsage::PeerExchange,
                "stream_domain / usage mismatch");
        require(topo.group(*expert).members.size() == 8 &&
                    topo.group_interconnect_tier(*expert) == dist::InterconnectTier::IntraNode,
                "EP8 on 1x8 node must have 8 IntraNode members");
    }
    // Total unique physical groups: 4 TP Compute groups + 4 Context Transfer groups + 1 EP8 group = 9.
    require(topo.groups.size() == 9, "unexpected physical communicator count for dp4+tp2+adp2+ep8");
    verify_wire_roundtrip(dep, topo);
}

void test_16gpu_cross_node_locality_and_pp_dp() {
    // 1. 2x8 dp8+tp2+adp2+ep16
    {
        const auto dep = make_deployment({.tp = 2, .ep = 16, .dp = 8, .pp = 1, .adp = 2}, 2, 8);
        auto topo      = dist::build_cluster_topology(dep);
        dist::add_standard_roles(topo, {.include_tensor = true, .include_expert = true});
        topo.validate(dep);
        require(topo.replicas.size() == 8 && topo.domains.size() == 1 && topo.domains[0].coupled_ep,
                "dp8+tp2+ep16 domain layout mismatch");
        for (const auto& rep : topo.replicas) {
            const auto tg = topo.role_group("tensor", rep.global_rank(0, 0));
            require(tg && topo.group_interconnect_tier(*tg) == dist::InterconnectTier::IntraNode,
                    "every TP2 group in 2x8 dp8+tp2+ep16 must stay IntraNode");
        }
        const auto eg = topo.role_group("expert", 0);
        require(eg && topo.group(*eg).members.size() == 16 &&
                    topo.group_interconnect_tier(*eg) == dist::InterconnectTier::CrossNode,
                "EP16 across 2x8 nodes must be CrossNode");
        verify_wire_roundtrip(dep, topo);
    }

    // 2. 2x8 pp2+dp2+tp4 decoupled (ep=4) — must NOT reject pp > 1 && dp > 1!
    {
        const auto dep = make_deployment({.tp = 4, .ep = 4, .dp = 2, .pp = 2, .adp = 2}, 2, 8);
        const std::vector<dist::StageLayerRange> layers{{0, 32}, {32, 64}};
        auto topo = dist::build_cluster_topology(dep, layers);
        dist::add_standard_roles(topo, {.include_tensor     = true,
                                        .include_expert     = true,
                                        .include_attention  = true,
                                        .include_vocabulary = true,
                                        .include_context    = true,
                                        .include_pipeline   = true});
        topo.validate(dep);
        require(topo.replicas.size() == 2 && topo.domains.size() == 2 && !topo.domains[0].coupled_ep,
                "pp2+dp2+tp4+ep4 must yield 2 independent failure domains");
        for (std::uint32_t dp = 0; dp < 2; ++dp) {
            const auto& rep = topo.replica(dp);
            require(rep.stage_layers == layers && rep.output_rank == rep.global_rank(1, 0),
                    "pp2+dp2+tp4 stage_layers or output_rank mismatch");
            // Each replica sits cleanly on a single 8-GPU node!
            for (auto r : rep.ranks)
                require(topo.rank(r).node == dp,
                        "decoupled pp2+dp2+tp4 replica must stay on a single 8-GPU node");
            // Verify attention sub-groups for G = tp/adp = 2
            const auto a0 = topo.role_group("attention", rep.global_rank(0, 0));
            const auto a1 = topo.role_group("attention", rep.global_rank(0, 2));
            require(a0 && a1 && *a0 != *a1 && topo.group(*a0).members.size() == 2 &&
                        topo.group(*a1).members.size() == 2,
                    "tp4+adp2 attention group width must be G=2");
            // Verify PP edges are on StreamDomain::Pipeline
            const auto pp_edge = topo.role_group("pp_stage_0_to_1", rep.global_rank(0, 0));
            require(pp_edge &&
                        topo.group(*pp_edge).stream_domain == dist::StreamDomain::Pipeline &&
                        topo.group(*pp_edge).usage == dist::GroupUsage::PeerExchange &&
                        topo.group(*pp_edge).members ==
                            std::vector<dist::RankId>{rep.global_rank(0, 0), rep.global_rank(1, 0)},
                    "PP stage edge must be isolated on StreamDomain::Pipeline");
        }
        verify_wire_roundtrip(dep, topo);
    }

    // 3. 2x8 pp2+dp2+tp4 coupled (ep=8): Stage 0 on Node 0 (EP8 IntraNode), Stage 1 on Node 1!
    {
        const auto dep = make_deployment({.tp = 4, .ep = 8, .dp = 2, .pp = 2, .adp = 2}, 2, 8);
        auto topo      = dist::build_cluster_topology(dep);
        dist::add_standard_roles(
            topo, {.include_tensor = true, .include_expert = true, .include_pipeline = true});
        topo.validate(dep);
        require(topo.domains.size() == 1 && topo.domains[0].coupled_ep,
                "pp2+dp2+tp4+ep8 must be 1 coupled domain");
        const auto ep_stage0 = topo.role_group("expert", topo.replica(0).global_rank(0, 0));
        const auto ep_stage1 = topo.role_group("expert", topo.replica(0).global_rank(1, 0));
        require(ep_stage0 && ep_stage1 && *ep_stage0 != *ep_stage1,
                "EP must never cross PP stages");
        require(topo.group_interconnect_tier(*ep_stage0) == dist::InterconnectTier::IntraNode &&
                    topo.group_interconnect_tier(*ep_stage1) == dist::InterconnectTier::IntraNode,
                "Stage 0 and Stage 1 EP8 groups must each sit completely IntraNode");
        const auto pp_edge = topo.role_group("pp_stage_0_to_1", topo.replica(0).global_rank(0, 0));
        require(pp_edge &&
                    topo.group_interconnect_tier(*pp_edge) == dist::InterconnectTier::CrossNode,
                "PP edge between Node 0 and Node 1 must be CrossNode");
        verify_wire_roundtrip(dep, topo);
    }

    // 4. Explicit interconnect_domain yields IntraFabric across distinct nodes
    {
        const auto dep = make_deployment({.tp = 2, .ep = 2, .dp = 1, .pp = 1, .adp = 1}, 2, 1, 7);
        const auto topo = dist::build_cluster_topology(dep);
        require(topo.interconnect_tier(0, 1) == dist::InterconnectTier::IntraFabric,
                "explicit shared interconnect_domain must report IntraFabric");
        verify_wire_roundtrip(dep, topo);
    }
}

void test_dual_spark_and_negative_validation() {
    // Dual Spark anchor topologies: dp2+tp1+ep2, pp2+tp1, dp1+tp2+ep2, dp2+tp1+ep1
    for (const auto& p : std::vector<ParallelOptions>{
             {.tp = 1, .ep = 2, .dp = 2, .pp = 1, .adp = 1},
             {.tp = 1, .ep = 1, .dp = 1, .pp = 2, .adp = 1},
             {.tp = 2, .ep = 2, .dp = 1, .pp = 1, .adp = 2},
             {.tp = 1, .ep = 1, .dp = 2, .pp = 1, .adp = 1}}) {
        const auto dep = make_deployment(p, 2, 1);
        auto topo      = dist::build_cluster_topology(dep);
        dist::add_standard_roles(topo, {.include_tensor   = true,
                                        .include_expert   = true,
                                        .include_context  = true,
                                        .include_pipeline = true});
        topo.validate(dep);
        verify_wire_roundtrip(dep, topo);
    }

    // Digest sensitivity: changing stream_domain changes compute_digest()
    {
        const auto dep = make_deployment({.tp = 2, .ep = 2, .dp = 1, .pp = 1, .adp = 1}, 1, 2);
        auto a         = dist::build_cluster_topology(dep);
        auto b         = a;
        a.add_role("ctx", {0, 1}, dist::GroupUsage::PeerExchange, dist::StreamDomain::Compute);
        b.add_role("ctx", {0, 1}, dist::GroupUsage::PeerExchange, dist::StreamDomain::Transfer);
        require(a.compute_digest() != b.compute_digest(),
                "TopologyPlanDigest must reflect stream_domain differences");
    }

    // Negative parallel geometry checks
    require_throws([] { validate_parallel_geometry({.tp = 2, .ep = 1, .dp = 2, .pp = 1, .adp = 1}, 2); },
                   "world_size != dp*pp*tp must be rejected");
    require_throws([] { validate_parallel_geometry({.tp = 4, .ep = 1, .dp = 1, .pp = 1, .adp = 3}, 4); },
                   "tp % adp != 0 must be rejected");
    require_throws([] { validate_parallel_geometry({.tp = 2, .ep = 4, .dp = 1, .pp = 2, .adp = 1}, 4); },
                   "EP crossing PP stages must be rejected");
    require_throws([] { validate_parallel_geometry({.tp = 2, .ep = 3, .dp = 2, .pp = 1, .adp = 1}, 4); },
                   "non-divisor cross-replica EP must be rejected");
    require_throws([] { validate_parallel_geometry({.tp = 4, .ep = 3, .dp = 1, .pp = 1, .adp = 1}, 4); },
                   "non-divisor intra-replica EP must be rejected");
    require_throws(
        [] {
            validate_parallel_geometry(
                {.tp = 1, .ep = 1, .dp = 1, .pp = 2, .adp = 1, .stage_layers = {10, 10, 10}}, 2);
        },
        "stage_layers length != pp must be rejected");
    require_throws(
        [] {
            validate_parallel_geometry(
                {.tp = 1, .ep = 1, .dp = 1, .pp = 2, .adp = 1, .stage_layers = {10, 0}}, 2);
        },
        "zero stage_layers entry must be rejected");
}

void test_hierarchical_fabric_profile_and_weighted_stages() {
    // Single-node 16-GPU dual-baseboard (2 fabric domains x 2 4-GPU cliques = 4 cliques)
    // running 2x8 decoupled DP16+EP8: each EP8 group stays on 1 baseboard (fabric_domain_count=1,
    // local_clique_count=2), while a 16-rank EP16 group spans 2 baseboards and 4 cliques.
    auto dep16 = make_deployment({.tp = 1, .ep = 8, .dp = 16, .pp = 1, .adp = 1}, 1, 16);
    for (auto& r : dep16.ranks) {
        r.fabric_domain_id = r.rank / 8;
        r.local_clique_id  = (r.rank % 8) / 4;
    }
    auto topo = dist::build_cluster_topology(dep16);
    dist::add_standard_roles(topo, {.include_expert = true});
    topo.validate(dep16);
    require(topo.domains.size() == 2 && topo.domains[0].coupled_ep && topo.domains[1].coupled_ep,
            "16-GPU dp16+ep8 must form 2 decoupled 8-GPU domains");
    const auto ep0 = topo.role_group("expert", 0);
    const auto ep1 = topo.role_group("expert", 8);
    require(ep0 && ep1 && *ep0 != *ep1, "each 8-GPU domain must have its own EP8 group");
    const auto prof0 = topo.group_fabric_profile(*ep0, 20);
    require(prof0.fabric_domain_count == 1 && prof0.local_clique_count == 2 &&
                prof0.compute_units == 20 && prof0.worst_tier == dist::InterconnectTier::IntraNode,
            "single-baseboard EP8 fabric profile mismatch");
    verify_wire_roundtrip(dep16, topo);

    // 16-rank single EP16 group across both baseboards -> 2 fabric domains, 4 cliques.
    auto dep_ep16 = dep16;
    dep_ep16.parallel.ep = 16;
    auto topo16          = dist::build_cluster_topology(dep_ep16);
    dist::add_standard_roles(topo16, {.include_expert = true});
    const auto ep_all = topo16.role_group("expert", 0);
    require(ep_all.has_value(), "EP16 group missing");
    const auto prof_all = topo16.group_fabric_profile(*ep_all, 20);
    require(prof_all.fabric_domain_count == 2 && prof_all.local_clique_count == 4,
            "dual-baseboard EP16 fabric profile mismatch");
    verify_wire_roundtrip(dep_ep16, topo16);

    // Weighted stage_layers arithmetic validation.
    validate_parallel_geometry(
        {.tp = 1, .ep = 1, .dp = 1, .pp = 4, .adp = 1, .stage_layers = {10, 11, 11, 10}}, 4);
}

void test_orthogonal_vocab_tp_and_dp_ep_8_16() {
    // Primary 8-chip target topology: DP8 + TP1 + ADP1 + EP8 + Vocab_TP8
    // Crucially: when TP == 1, ADP MUST be 1 (no DP/ADP conflation), while Vocab_TP=8
    // is orthogonal and reuses the physical EP8 Compute group when sizes match.
    {
        const auto dep = make_deployment(
            {.tp = 1, .ep = 8, .dp = 8, .pp = 1, .adp = 1, .vocab_tp = 8}, 1, 8);
        auto topo = dist::build_cluster_topology(dep);
        dist::add_standard_roles(
            topo, {.include_tensor = true, .include_expert = true, .include_vocabulary = true});
        topo.validate(dep);
        require(topo.replicas.size() == 8 && topo.domains.size() == 1 && topo.domains[0].coupled_ep,
                "dp8+tp1+ep8+vocab_tp8 topology");
        require(!topo.role_group("tensor", 0).has_value(), "tp=1 has no tensor group");
        const auto ep_gid    = topo.role_group("expert", 0);
        const auto vocab_gid = topo.role_group("vocabulary", 0);
        require(ep_gid && vocab_gid && *ep_gid == *vocab_gid &&
                    topo.group(*vocab_gid).members.size() == 8,
                "vocab_tp=8 with ep=8 shares the single physical 8-rank Compute group");
        for (std::uint32_t r = 0; r < 8; ++r) {
            require(topo.rank(r).adp.size == 1 && topo.rank(r).vocab_tp.size == 8 &&
                        topo.rank(r).vocab_tp.rank == r,
                    "dp8+tp1+ep8+vocab_tp8 rank coordinates");
        }
        verify_wire_roundtrip(dep, topo);
    }

    // 16-chip 2x8 decoupled DP16 + TP1 + EP8 + Vocab_TP8
    {
        const auto dep = make_deployment(
            {.tp = 1, .ep = 8, .dp = 16, .pp = 1, .adp = 1, .vocab_tp = 8}, 2, 8);
        auto topo = dist::build_cluster_topology(dep);
        dist::add_standard_roles(topo, {.include_expert = true, .include_vocabulary = true});
        topo.validate(dep);
        require(topo.replicas.size() == 16 && topo.domains.size() == 2,
                "dp16+ep8+vocab_tp8 yields 2 decoupled 8-chip domains");
        const auto v0 = topo.role_group("vocabulary", 0);
        const auto v8 = topo.role_group("vocabulary", 8);
        require(v0 && v8 && *v0 != *v8 && topo.group(*v0).members.size() == 8 &&
                    topo.group(*v8).members.size() == 8,
                "each 8-chip domain gets its own IntraNode vocab_tp=8 group");
        verify_wire_roundtrip(dep, topo);
    }

    // Negative checks: ADP > 1 requires TP > 1; invalid vocab_tp rejected.
    require_throws(
        [] {
            validate_parallel_geometry({.tp = 1, .ep = 8, .dp = 8, .pp = 1, .adp = 8}, 8);
        },
        "adp > tp must be rejected (no ADP when TP=1)");
    require_throws(
        [] {
            validate_parallel_geometry(
                {.tp = 1, .ep = 8, .dp = 8, .pp = 1, .adp = 1, .vocab_tp = 3}, 8);
        },
        "vocab_tp not dividing max(tp, ep) must be rejected");
    require_throws(
        [] {
            validate_parallel_geometry(
                {.tp = 2, .ep = 2, .dp = 2, .pp = 1, .adp = 1, .vocab_tp = 4}, 4);
        },
        "vocab_tp > max(tp, ep) must be rejected");

    // MTP EP policy resolution: Auto/CoupledDomain => ep, ReplicaLocal => tp.
    const ParallelOptions p_auto{.tp = 1, .ep = 8, .dp = 8, .pp = 1, .adp = 1};
    auto p_local              = p_auto;
    p_local.mtp_expert_policy = MtpExpertPolicy::ReplicaLocal;
    require(resolved_mtp_ep(p_auto) == 8 && resolved_mtp_ep(p_local) == 1,
            "resolved_mtp_ep policy check");
}

} // namespace

int main() {
    try {
        test_8gpu_coupled_ep_and_stream_isolation();
        test_16gpu_cross_node_locality_and_pp_dp();
        test_dual_spark_and_negative_validation();
        test_hierarchical_fabric_profile_and_weighted_stages();
        test_orthogonal_vocab_tp_and_dp_ep_8_16();
        std::cout << "PASS cluster topology & stream-domain isolation\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
