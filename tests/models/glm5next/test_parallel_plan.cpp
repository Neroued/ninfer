#include "artifact/reader.h"
#include "distributed/topology.h"
#include "models/common/moe/distributed_moe.h"
#include "models/common/parallel.h"
#include "models/common/parallel_weights.h"
#include "models/glm5next/load.h"
#include "models/glm5next/parallel/plan.h"
#include "models/glm5next/work.h"

#if NINFER_ENABLE_DISTRIBUTED
#include "models/glm5next/parallel/wire.h"
#include "models/glm5next/wire.h"
#endif

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
namespace glm = models::glm5next;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

template <class Fn>
void require_throws(Fn&& fn, const std::string& msg) {
    try {
        fn();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("EXPECTED THROW: " + msg);
}

DeploymentOptions make_deployment(std::uint32_t dp, std::uint32_t pp, std::uint32_t tp,
                                  std::uint32_t ep, std::uint32_t adp) {
    DeploymentOptions d;
    d.control_host = "127.0.0.1";
    d.parallel     = {.tp = tp, .ep = ep, .dp = dp, .pp = pp, .adp = adp};
    const auto world = dp * pp * tp;
    for (std::uint32_t r = 0; r < world; ++r) {
        const auto node_id = r / 8U;
        if (d.nodes.size() <= node_id) {
            d.nodes.push_back({node_id, node_id == 0 ? std::string{} : "node" + std::to_string(node_id),
                               "/worker", "/model.ninfer", {}});
        }
        d.ranks.push_back({r, node_id, static_cast<int>(r % 8U)});
    }
    return d;
}

void test_zero_source_and_wire_contracts() {
    glm::Work work;
    work.operation  = glm::ZeroSourceWork{.auto_retire = true, .domain_max_tokens = 256};
    const auto desc = glm::ExecutionTypes::describe_work(work);
    require(desc.kind == ExecutionKind::Decode && desc.rows == 0 && desc.input_tokens == 0,
            "GLM5Next ZeroSourceWork description");

    glm::ExecutionShape shape;
    shape.max_context     = 4096;
    shape.max_concurrency = 4;
    shape.prefill_chunk   = 512;
    glm::WorkContract contract{shape, {}, 154880, 154880, 2, 0, 64, {}};
    contract.validate(work, runtime::FrameKind::Compute);
    require_throws([&] { contract.validate(work, runtime::FrameKind::Context); },
                   "GLM5Next ZeroSourceWork must reject Context frame");

#if NINFER_ENABLE_DISTRIBUTED
    {
        glm::VisionInputBindings empty_vision;
        distributed::wire::Encoder enc;
        glm::encode_work(enc, work, 0);
        auto bytes = std::move(enc).take();
        distributed::wire::Decoder dec(bytes);
        auto decoded = glm::decode_work(dec, empty_vision);
        dec.finish();
        const auto* z = std::get_if<glm::ZeroSourceWork>(&decoded.operation);
        require(z && z->auto_retire && z->domain_max_tokens == 256,
                "GLM5Next ZeroSourceWork wire roundtrip");
    }
    {
        glm::RankLoadRequest req;
        req.rank.rank           = 5;
        req.rank.world_size     = 8;
        req.rank.size           = 2;
        req.rank.tp_rank        = 1;
        req.rank.ep_rank        = 5;
        req.rank.ep_size        = 8;
        req.rank.dp_rank        = 2;
        req.rank.dp_size        = 4;
        req.rank.pp_rank        = 0;
        req.rank.pp_size        = 1;
        req.rank.adp_rank       = 1;
        req.rank.adp_size       = 2;
        req.rank.replica_id     = 2;
        req.rank.domain_id      = 0;
        req.rank.layer_begin    = 0;
        req.rank.layer_end      = 40;
        req.rank.owns_embedding = true;
        req.rank.owns_head      = true;
        req.rank.owns_vision    = true;
        req.rank.owns_mtp       = true;
        req.rank.owns_draft     = false;
        req.rank.vocabulary     = {77440, 77440};
        req.batches             = models::make_batch_execution_spec(4, 2, false);
        req.control_owner       = false;

        distributed::wire::Encoder enc;
        glm::encode_rank_load(enc, req);
        auto bytes = std::move(enc).take();
        distributed::wire::Decoder dec(bytes);
        auto out = glm::decode_rank_load(dec);
        dec.finish();
        require(out.rank.rank == 5 && out.rank.world_size == 8 && out.rank.size == 2 &&
                    out.rank.tp_rank == 1 && out.rank.ep_rank == 5 && out.rank.ep_size == 8 &&
                    out.rank.dp_rank == 2 && out.rank.dp_size == 4 && out.rank.pp_rank == 0 &&
                    out.rank.pp_size == 1 && out.rank.adp_rank == 1 && out.rank.adp_size == 2 &&
                    out.rank.replica_id == 2 && out.rank.domain_id == 0 &&
                    out.rank.layer_begin == 0 && out.rank.layer_end == 40 &&
                    out.rank.owns_embedding && out.rank.owns_head && out.rank.owns_vision &&
                    out.rank.owns_mtp && !out.rank.owns_draft &&
                    out.rank.vocabulary == models::IndexRange{77440, 77440},
                "GLM5Next RankLoadRequest wire roundtrip");
    }
#endif
}

void test_8_and_16_gpu_topology_and_vocab_invariants() {
    // 1. Real GLM-5.3-Flash vocabulary (154880) 128-aligned partitioning across TP2 / TP4 / TP8.
    for (std::uint32_t tp : {1U, 2U, 4U, 8U}) {
        std::vector<models::IndexRange> slices;
        for (std::uint32_t r = 0; r < tp; ++r) {
            const auto slice = models::partition_vocabulary_range(154880, tp, r, 128);
            require(slice.begin % 128 == 0 && slice.size > 0,
                    "128-aligned GLM vocab begin for TP=" + std::to_string(tp));
            if (r + 1 < tp) require(slice.size % 128 == 0, "interior vocab slice 128-aligned");
            slices.push_back(slice);
        }
        models::validate_vocabulary_partition(154880, slices, 128);
    }

    // 2. Expert placement table for real GLM-5.3-Flash (256 experts, intermediate 1536).
    glm::TextConfig glm_cfg;
    glm_cfg.moe.experts      = 256;
    glm_cfg.moe.intermediate = 1536;
    for (auto [ep, tp] :
         std::initializer_list<std::pair<std::uint32_t, std::uint32_t>>{
             {2, 2}, {8, 2}, {8, 4}, {8, 8}, {16, 2}}) {
        const auto table = glm::expert_placement_for_layer(glm_cfg, ep, tp, 0);
        models::validate_expert_placement(table);
        for (std::uint32_t er = 0; er < ep; ++er) {
            const auto part = models::expert_partition_for_rank(table, er);
            require(part.ids.size() == 256 / ep, "balanced expert partition count");
        }
    }

    // 3. Flagship 8-GPU & 16-GPU ClusterTopology + StreamDomain isolation matrix.
    struct Case {
        const char* name;
        std::uint32_t dp, pp, tp, ep, adp;
        bool coupled_ep;
        std::uint32_t expected_domains;
    };
    const std::vector<Case> cases = {
        {"dp4+tp2+adp2+ep8",   4, 1, 2,  8, 2, true,  1},
        {"dp2+tp4+adp2+ep8",   2, 1, 4,  8, 2, true,  1},
        {"dp8+tp2+adp2+ep16",  8, 1, 2, 16, 2, true,  1},
        {"dp4+tp2+adp2+ep2",   4, 1, 2,  2, 2, false, 4},
        {"pp2+tp4+adp2+ep4",   1, 2, 4,  4, 2, false, 1},
        {"pp4+tp2+adp2+ep2",   1, 4, 2,  2, 2, false, 1},
        {"pp2+tp8+adp2+ep8",   1, 2, 8,  8, 2, false, 1},
        {"pp2+dp2+tp4+adp2+ep4", 2, 2, 4, 4, 2, false, 2},
    };
    for (const auto& c : cases) {
        const auto dep = make_deployment(c.dp, c.pp, c.tp, c.ep, c.adp);
        std::vector<distributed::StageLayerRange> stages(c.pp);
        for (std::uint32_t s = 0; s < c.pp; ++s) {
            const auto r = models::partition_pipeline_layers(40, c.pp, s);
            stages[s]    = {r.begin, r.begin + r.size};
        }
        auto topo = distributed::build_cluster_topology(dep, stages);
        distributed::StandardRoleOptions opts;
        opts.include_tensor     = true;
        opts.include_expert     = true;
        opts.include_attention  = true;
        opts.include_vocabulary = true;
        opts.include_vision     = true;
        opts.include_context    = (c.adp > 1);
        opts.include_ple        = false;
        opts.include_pipeline   = (c.pp > 1);
        distributed::add_standard_roles(topo, opts);
        topo.validate(dep);

        require(topo.replicas.size() == c.dp, std::string(c.name) + ": replica count");
        require(topo.domains.size() == c.expected_domains, std::string(c.name) + ": domain count");
        for (const auto& dom : topo.domains)
            require(dom.coupled_ep == c.coupled_ep, std::string(c.name) + ": coupled_ep");

        // Verify strict StreamDomain isolation: context on Transfer, pipeline on Pipeline,
        // tensor/expert on Compute — NEVER merged onto one group!
        const auto tensor_gid = topo.role_group("tensor", 0);
        require(tensor_gid.has_value() &&
                    topo.group(*tensor_gid).stream_domain == distributed::StreamDomain::Compute,
                std::string(c.name) + ": tensor on Compute");
        if (c.adp > 1) {
            const auto ctx_gid = topo.role_group("context", 0);
            require(ctx_gid.has_value() && *ctx_gid != *tensor_gid &&
                        topo.group(*ctx_gid).stream_domain == distributed::StreamDomain::Transfer &&
                        topo.group(*ctx_gid).usage == distributed::GroupUsage::PeerExchange,
                    std::string(c.name) + ": context isolated on Transfer");
        }
        if (c.pp > 1) {
            const auto pp_gid = topo.role_group("pp_stage_0_to_1", 0);
            require(pp_gid.has_value() && *pp_gid != *tensor_gid &&
                        topo.group(*pp_gid).stream_domain == distributed::StreamDomain::Pipeline &&
                        topo.group(*pp_gid).usage == distributed::GroupUsage::PeerExchange,
                    std::string(c.name) + ": PP edge isolated on Pipeline");
        }
        if (c.ep > 1) {
            const auto ep_gid = topo.role_group("expert", 0);
            require(ep_gid.has_value() &&
                        topo.group(*ep_gid).members.size() == c.ep &&
                        topo.group(*ep_gid).stream_domain == distributed::StreamDomain::Compute,
                    std::string(c.name) + ": expert group size & Compute domain");
        }
    }

    // 4. Verify generalized DistributedMoeConfig (SigmoidBiased + UnscaledShared) memory,
    //    group requirements, and TP-lane token ownership split for DP2+TP2+ADP2+EP4 & DP4+TP2+ADP2+EP8.
    {
        glm::TextConfig flash_cfg;
        flash_cfg.hidden           = 4096;
        flash_cfg.moe.experts      = 288;
        flash_cfg.moe.top_k        = 8;
        flash_cfg.moe.intermediate = 2048;
        for (const std::uint32_t ep : {4U, 8U}) {
            const auto table = glm::expert_placement_for_layer(flash_cfg, ep, 2, 0);
            models::moe::DistributedMoeConfig sig_cfg{
                .hidden           = flash_cfg.hidden,
                .experts          = flash_cfg.moe.experts,
                .top_k            = flash_cfg.moe.top_k,
                .max_local_tokens = 1024,
                .router           = models::moe::DistributedMoeRouterKind::SigmoidBiased,
                .shared           = models::moe::DistributedMoeSharedKind::UnscaledShared,
                .geometry         = {.tp_rank  = 0,
                                     .tp_size  = 2,
                                     .adp_rank = 0,
                                     .adp_size = 1,
                                     .ep_rank  = 0,
                                     .ep_size  = ep,
                                     .dp_rank  = 0,
                                     .dp_size  = ep / 2U},
                .layer_placements = {table}};
            const auto sig_mem = models::moe::distributed_moe_memory_bytes(sig_cfg);
            require(sig_mem.device_bytes > 0 && sig_mem.host_bytes == 0,
                    "GLM5Next DistributedMoeConfig memory budget");

            // GatedShared with SigmoidBiased must be rejected.
            auto bad_cfg   = sig_cfg;
            bad_cfg.shared = models::moe::DistributedMoeSharedKind::GatedShared;
            require_throws([&] { (void)models::moe::distributed_moe_memory_bytes(bad_cfg); },
                           "SigmoidBiased must reject GatedShared");

            // Without shared expert must use strictly less persistent device memory.
            auto no_shared_cfg   = sig_cfg;
            no_shared_cfg.shared = models::moe::DistributedMoeSharedKind::None;
            const auto no_sh_mem = models::moe::distributed_moe_memory_bytes(no_shared_cfg);
            require(no_sh_mem.device_bytes < sig_mem.device_bytes,
                    "None shared skips shared_out backing");

            // TP2 ranks split tokens evenly (zero duplicate EP dispatch before TP reduce_output).
            models::moe::MoeDispatchPolicy p0(sig_cfg.geometry, table);
            auto g1    = sig_cfg.geometry;
            g1.tp_rank = 1;
            g1.ep_rank = 1;
            models::moe::MoeDispatchPolicy p1(g1, table);
            const auto s0 = p0.owned_tokens(37);
            const auto s1 = p1.owned_tokens(37);
            require(s0.begin == 0 && s0.count == 19 && s1.begin == 19 && s1.count == 18,
                    "TP2 token ownership partitions [0,37) cleanly without overlap");

#if NINFER_ENABLE_DISTRIBUTED
            const auto req = models::moe::distributed_moe_group_requirements({7}, sig_cfg);
            require(req.variable_all_to_all.has_value() &&
                        req.variable_all_to_all->max_peer_send_bytes > 0 &&
                        req.variable_all_to_all->max_peer_receive_bytes ==
                            req.variable_all_to_all->max_peer_send_bytes,
                    "GLM5Next expert group variable_all_to_all requirements");

            // Hardware without device varlen A2A selects DenseAgRs cleanly via GroupFabricProfile.
            distributed::GroupFabricProfile no_varlen_fabric{};
            no_varlen_fabric.supports_device_varlen_a2a = false;
            const auto agrs_req =
                models::moe::distributed_moe_group_requirements({7}, sig_cfg, no_varlen_fabric);
            require(!agrs_req.variable_all_to_all.has_value() &&
                        agrs_req.collectives.size() == 3 &&
                        agrs_req.collectives[0].operation == distributed::Collective::AllGather &&
                        agrs_req.collectives[1].operation == distributed::Collective::AllGather &&
                        agrs_req.collectives[1].dtype == DType::I32 &&
                        agrs_req.collectives[2].operation ==
                            distributed::Collective::ReduceScatter,
                    "DenseAgRs fabric fallback must request AllGather(BF16+I32) + ReduceScatter");
#endif
        }
    }
}

void test_synthetic_artifact_planning_and_omitted_weights(const std::filesystem::path& dir) {
    artifact::Reader reader(dir / "model.ninfer");
    const auto def_mtp = glm::read_definition(
        reader, models::LoadOptions{.vision      = true,
                                    .speculative = SpeculativeBackend::Mtp});
    const auto def_dflash = glm::read_definition(
        reader, models::LoadOptions{.vision      = true,
                                    .speculative = SpeculativeBackend::DFlash2});
    const auto& w = def_mtp->weights();

    // 1. PP2+TP1+DP1+EP1: verify strict three-state WeightOwnership::Omitted!
    {
        const auto plan = glm::plan_parallel(*def_mtp, make_deployment(1, 2, 1, 1, 1));
        require(plan.ranks.size() == 2 && plan.topology.replicas.size() == 1, "pp2+tp1 plan");
        const auto& r0 = plan.ranks[0];
        const auto& r1 = plan.ranks[1];
        require(r0.layer_begin == 0 && r0.layer_end == 1 && r0.owns_embedding && r0.owns_vision &&
                    !r0.owns_head && !r0.owns_mtp,
                "pp2 stage-0 ownership");
        require(r1.layer_begin == 1 && r1.layer_end == 2 && !r1.owns_embedding && !r1.owns_vision &&
                    r1.owns_head && r1.owns_mtp,
                "pp2 stage-1 ownership");

        auto load0 = glm::resolve_rank_load(reader, def_mtp, r0, Device::cuda(0));
        auto load1 = glm::resolve_rank_load(reader, def_mtp, r1, Device::cuda(0));
        const auto o0 = load0.weight_ownership();
        const auto o1 = load1.weight_ownership();

        // Stage 0 keeps embedding & vision & layer 0, strictly omits layer 1 & head & MTP.
        require(o0[w.text.embedding.index] == models::WeightOwnership::Whole, "s0 owns embedding");
        require(o0[w.vision->patch_embedding.index] == models::WeightOwnership::Whole,
                "s0 owns vision");
        require(o0[w.text.layers[0].input_norm.index] == models::WeightOwnership::Whole,
                "s0 owns layer 0");
        require(o0[w.text.layers[1].input_norm.index] == models::WeightOwnership::Omitted,
                "s0 omits layer 1");
        require(o0[w.text.head.index] == models::WeightOwnership::Omitted, "s0 omits head");
        require(o0[w.mtp->head.index] == models::WeightOwnership::Omitted, "s0 omits mtp head");

        // Stage 1 keeps layer 1 & head & MTP, strictly omits embedding & vision & layer 0.
        require(o1[w.text.embedding.index] == models::WeightOwnership::Omitted,
                "s1 omits embedding");
        require(o1[w.vision->patch_embedding.index] == models::WeightOwnership::Omitted,
                "s1 omits vision");
        require(o1[w.text.layers[0].input_norm.index] == models::WeightOwnership::Omitted,
                "s1 omits layer 0");
        require(o1[w.text.layers[1].input_norm.index] == models::WeightOwnership::Whole,
                "s1 owns layer 1");
        require(o1[w.text.head.index] == models::WeightOwnership::Whole, "s1 owns head");
        require(o1[w.mtp->head.index] == models::WeightOwnership::Whole, "s1 owns mtp head");

        // Verify omitted weights generate zero materialization storage for non-owned components.
        auto full_load =
            glm::resolve_rank_load(reader, def_mtp, glm::plan_single_rank(*def_mtp), Device::cuda(0));
        require(load0.materialization().device_capacity_bytes <
                    full_load.materialization().device_capacity_bytes &&
                    load1.materialization().device_capacity_bytes <
                        full_load.materialization().device_capacity_bytes,
                "PP2 stage device weight capacity strictly smaller than full model");
    }

    // 2. PP2 with DFlash2: verify stage-0 omits DFlash2 weights and stage-1 owns them.
    {
        const auto plan = glm::plan_parallel(*def_dflash, make_deployment(1, 2, 1, 1, 1));
        auto load0 = glm::resolve_rank_load(reader, def_dflash, plan.ranks[0], Device::cuda(0));
        auto load1 = glm::resolve_rank_load(reader, def_dflash, plan.ranks[1], Device::cuda(0));
        const auto& wd = def_dflash->weights();
        require(load0.weight_ownership()[wd.draft->feature_projection.index] ==
                    models::WeightOwnership::Omitted,
                "s0 omits DFlash2 draft");
        require(load1.weight_ownership()[wd.draft->feature_projection.index] ==
                    models::WeightOwnership::Whole,
                "s1 owns DFlash2 draft");
    }

    // 3. Decoupled DP2+TP2+ADP2+EP2 (4 ranks, 2 independent failure domains).
    {
        const auto plan = glm::plan_parallel(*def_mtp, make_deployment(2, 1, 2, 2, 2));
        require(plan.ranks.size() == 4 && plan.topology.replicas.size() == 2 &&
                    plan.topology.domains.size() == 2,
                "dp2+tp2+adp2+ep2 structure");
        require(!plan.topology.domains[0].coupled_ep && !plan.topology.domains[1].coupled_ep,
                "dp2+tp2+adp2+ep2 decoupled domains");
        for (const auto& r : plan.ranks) {
            const auto ctx_gid = plan.topology.role_group("context", r.rank);
            require(ctx_gid.has_value() &&
                        plan.topology.group(*ctx_gid).stream_domain ==
                            distributed::StreamDomain::Transfer,
                    "each replica has isolated Transfer context group");
            auto load = glm::resolve_rank_load(reader, def_mtp, r, Device::cuda(0));
            require(!load.materialization().tensors.empty(), "rank load resolves cleanly");
        }
    }

    // 4. Coupled DP2+TP1+ADP1+EP2 (2 ranks, 1 coupled-EP domain):
    //    - Auto/CoupledDomain: BOTH main MoE AND MTP MoE shard across EP=2 (halving MTP memory).
    //    - ReplicaLocal: main MoE shards across EP=2 while MTP stays replica-local (EP_mtp = TP = 1).
    {
        const auto dep_auto = make_deployment(2, 1, 1, 2, 1);
        const auto plan     = glm::plan_parallel(*def_mtp, dep_auto);
        require(plan.ranks.size() == 2 && plan.topology.replicas.size() == 2 &&
                    plan.topology.domains.size() == 1 && plan.topology.domains[0].coupled_ep,
                "dp2+tp1+adp1+ep2 coupled domain");
        const auto total_experts = def_mtp->config().text.moe.experts;
        for (const auto& r : plan.ranks) {
            const auto ep_gid = plan.topology.role_group("expert", r.rank);
            require(ep_gid.has_value() && plan.topology.group(*ep_gid).members.size() == 2,
                    "coupled EP2 expert group has 2 members");
            for (const auto& layer : w.text.layers) {
                if (const auto* m = std::get_if<glm::MoeWeights>(&layer.ffn)) {
                    require(r.experts.at(m->bank.index).ids.size() == total_experts / 2,
                            "main MoE layer sharded across EP2");
                }
            }
            require(r.mtp_ep_size == 2 &&
                        r.experts.at(w.mtp->moe.bank.index).ids.size() == total_experts / 2,
                    "MTP MoE layer shards across coupled EP=2 under Auto policy");
            auto load = glm::resolve_rank_load(reader, def_mtp, r, Device::cuda(0));
            require(!load.materialization().tensors.empty(), "coupled EP2 rank load resolves");
        }

        auto dep_local                       = dep_auto;
        dep_local.parallel.mtp_expert_policy = MtpExpertPolicy::ReplicaLocal;
        const auto plan_local                = glm::plan_parallel(*def_mtp, dep_local);
        for (const auto& r : plan_local.ranks) {
            require(r.mtp_ep_size == 1 &&
                        r.experts.at(w.mtp->moe.bank.index).ids.size() == total_experts,
                    "MTP MoE layer stays replica-local under ReplicaLocal policy");
        }
    }

    // 5. Target DP_N + TP1 + ADP1 + EP_N + Vocab_TP_N orthogonal geometry on synthetic artifact
    //    (synthetic artifact has 4 experts -> DP4+TP1+EP4+Vocab_TP4 exercises full orthogonal path).
    {
        const auto ep_n       = def_mtp->config().text.moe.experts;
        auto dep              = make_deployment(ep_n, 1, 1, ep_n, 1);
        dep.parallel.vocab_tp = ep_n;
        const auto plan       = glm::plan_parallel(*def_mtp, dep);
        require(plan.ranks.size() == ep_n && plan.topology.replicas.size() == ep_n &&
                    plan.topology.domains.size() == 1 && plan.topology.domains[0].coupled_ep,
                "dpN+tp1+epN+vocab_tpN structure");
        for (const auto& r : plan.ranks) {
            require(r.size == 1 && r.adp_size == 1 && r.ep_size == ep_n &&
                        r.vocab_tp_size == ep_n && r.mtp_ep_size == ep_n,
                    "dpN+tp1+epN+vocab_tpN orthogonal coordinates");
            require(!r.assemblies.empty(),
                    "vocab_tp > 1 with tp=1 must still emit sharded head assemblies");
            require(r.shared_intermediate.size == def_mtp->config().text.moe.shared_intermediate(),
                    "coupled EP keeps shared expert unsharded (zero redundant TP AllReduce)");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_zero_source_and_wire_contracts();
        test_8_and_16_gpu_topology_and_vocab_invariants();
        if (argc > 1) test_synthetic_artifact_planning_and_omitted_weights(argv[1]);
        std::cout << "ninfer_glm5next_parallel_plan_test PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
