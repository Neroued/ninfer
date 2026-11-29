#include "artifact/reader.h"
#include "models/common/parallel_weights.h"
#include "models/qwen4_exp/parallel/plan.h"
#include "models/qwen4_exp/parallel/weights.h"
#include "models/qwen4_exp/program/buffers.h"
#include "models/qwen4_exp/state/state_image.h"
#include "models/qwen4_exp/work.h"

#if NINFER_ENABLE_DISTRIBUTED
#include "models/qwen4_exp/parallel/wire.h"
#include "models/qwen4_exp/wire.h"
#endif

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
namespace q4 = models::qwen4_exp;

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
                                  std::uint32_t ep, std::uint32_t adp = 1) {
    DeploymentOptions d;
    d.control_host = "127.0.0.1";
    d.parallel     = {.tp = tp, .ep = ep, .dp = dp, .pp = pp, .adp = adp};
    const auto world = dp * pp * tp;
    for (std::uint32_t r = 0; r < world; ++r) {
        d.nodes.push_back({r, r == 0 ? std::string{} : "node" + std::to_string(r), "/worker",
                           "/model.ninfer", {}});
        d.ranks.push_back({r, r, 0});
    }
    return d;
}

void test_zero_source_and_stage_layouts() {
    q4::Work work;
    work.operation = q4::ZeroSourceWork{.auto_retire = true, .shape = {}};
    const auto desc = q4::ExecutionTypes::describe_work(work);
    require(desc.kind == ExecutionKind::Decode && desc.rows == 0 && desc.input_tokens == 0,
            "ZeroSourceWork description");

    q4::ExecutionShape shape;
    shape.max_context     = 4096;
    shape.max_concurrency = 4;
    shape.prefill_chunk   = 512;
    q4::WorkContract contract{shape, 248320, 248044, false, false, 64, {}, {}};
    contract.validate(work, runtime::FrameKind::Compute);
    require_throws([&] { contract.validate(work, runtime::FrameKind::Context); },
                   "ZeroSourceWork must reject Context frame");

#if NINFER_ENABLE_DISTRIBUTED
    {
        q4::VisionInputBindings empty_vision;
        distributed::wire::Encoder enc;
        q4::encode_work(enc, work, empty_vision, 0);
        auto bytes = std::move(enc).take();
        distributed::wire::Decoder dec(bytes);
        auto decoded = q4::decode_work(dec, empty_vision);
        dec.finish();
        const auto* z = std::get_if<q4::ZeroSourceWork>(&decoded.operation);
        require(z && z->auto_retire, "ZeroSourceWork wire roundtrip");
    }
    {
        q4::RankLoadRequest req;
        req.rank.rank          = 3;
        req.rank.world_size    = 8;
        req.rank.size          = 2;
        req.rank.tp_rank       = 1;
        req.rank.ep_rank       = 3;
        req.rank.ep_size       = 8;
        req.rank.dp_rank       = 1;
        req.rank.dp_size       = 2;
        req.rank.pp_rank       = 1;
        req.rank.pp_size       = 2;
        req.rank.replica_id    = 1;
        req.rank.domain_id     = 0;
        req.rank.layer_begin   = 30;
        req.rank.layer_end     = 60;
        req.rank.owns_embedding = false;
        req.rank.owns_ple      = false;
        req.rank.owns_head     = true;
        req.rank.owns_mtp      = false;
        req.rank.owns_vision   = false;
        req.rank.ple_placement = q4::ple::Placement::Device;
        req.rank.ple_sharded   = true;
        req.rank.vocabulary    = {124160, 124160};
        req.rank.ple_shards    = {64, 64};
        req.options.ple_placement = PlePlacementPolicy::DeviceSharded;
        req.batches               = models::make_batch_execution_spec(4, 1, false);
        req.control_owner         = false;

        distributed::wire::Encoder enc;
        q4::encode_rank_load(enc, req);
        auto bytes = std::move(enc).take();
        distributed::wire::Decoder dec(bytes);
        auto out = q4::decode_rank_load(dec);
        dec.finish();
        require(out.rank.rank == 3 && out.rank.world_size == 8 && out.rank.size == 2 &&
                    out.rank.tp_rank == 1 && out.rank.ep_rank == 3 && out.rank.ep_size == 8 &&
                    out.rank.dp_rank == 1 && out.rank.dp_size == 2 && out.rank.pp_rank == 1 &&
                    out.rank.pp_size == 2 && out.rank.replica_id == 1 && out.rank.domain_id == 0 &&
                    out.rank.layer_begin == 30 && out.rank.layer_end == 60 &&
                    !out.rank.owns_embedding && !out.rank.owns_ple && out.rank.owns_head &&
                    out.rank.ple_placement == q4::ple::Placement::Device && out.rank.ple_sharded &&
                    out.rank.vocabulary == models::IndexRange{124160, 124160} &&
                    out.rank.ple_shards == models::IndexRange{64, 64} &&
                    out.options.ple_placement == PlePlacementPolicy::DeviceSharded,
                "RankLoadRequest wire roundtrip");
    }
#endif

    // Verify stage-local buffer & state layouts omit non-owned fields and allocate PP staging.
    q4::Config cfg;
    cfg.text.hidden      = 2560;
    cfg.text.vocabulary  = 248320;
    cfg.text.max_context = 4096;
    cfg.text.hc          = {4, 160};
    cfg.text.gdn         = {16, 48, 128, 128, 4};
    cfg.text.qsa         = {24, 2, 256, 4, 128, 4, 512, 1e7F, 1, 64, {11, 11, 10}, true};
    cfg.text.ple         = {1, 128, 2500012, 248044, 2560, 3, 8, 160, 4, 3};
    EngineOptions opts;
    opts.max_concurrency = 2;
    opts.max_context     = 4096;
    opts.prefill_chunk   = 512;
    opts.use_cuda_graph  = false;

    LayoutBuilder b0;
    const auto buf_stage0 = q4::plan_buffers(
        b0, cfg, opts, 512, 248044, cfg.text.gdn, 0, 1, false,
        {.gdn_layers = 23, .qsa_layers = 7, .pp_rank = 0, .pp_size = 2,
         .owns_ple = true, .owns_head = false, .owns_mtp = false, .owns_vision = false});
    require(buf_stage0.pp_send_staging.has_value() && !buf_stage0.pp_recv_staging.has_value() &&
                !buf_stage0.logits.has_value() && !buf_stage0.sampled_ids.has_value() &&
                buf_stage0.ple_records.region.bytes > 0,
            "stage-0 PP buffer specialization");

    LayoutBuilder b1;
    const auto buf_stage1 = q4::plan_buffers(
        b1, cfg, opts, 512, 248044, cfg.text.gdn, 248320, 1, false,
        {.gdn_layers = 22, .qsa_layers = 8, .pp_rank = 1, .pp_size = 2,
         .owns_ple = false, .owns_head = true, .owns_mtp = false, .owns_vision = false});
    require(!buf_stage1.pp_send_staging.has_value() && buf_stage1.pp_recv_staging.has_value() &&
                buf_stage1.logits.has_value() && buf_stage1.sampled_ids.has_value() &&
                buf_stage1.ple_records.region.bytes == 0,
            "stage-1 PP buffer specialization");

    const auto state_s0 = q4::plan_state_image(
        cfg, cfg.text.gdn, opts.linear_state_dtype,
        {.gdn_layers = 23, .qsa_layers = 7, .owns_ple = true, .owns_head = false, .owns_mtp = false});
    const auto state_s1 = q4::plan_state_image(
        cfg, cfg.text.gdn, opts.linear_state_dtype,
        {.gdn_layers = 22, .qsa_layers = 8, .owns_ple = false, .owns_head = true, .owns_mtp = false});
    require(state_s0.ple_history.has_value() && !state_s0.sample_hidden.has_value() &&
                !state_s1.ple_history.has_value() && state_s1.sample_hidden.has_value() &&
                state_s0.images.image_bytes != state_s1.images.image_bytes,
            "stage-local state image specialization");
}

void test_real_model_planning(const std::filesystem::path& artifact_path) {
    artifact::Reader reader(artifact_path);
    const auto def_text = q4::read_definition(
        reader, models::LoadOptions{.vision = true, .speculative = SpeculativeBackend::None});
    const auto def_mtp = q4::read_definition(
        reader, models::LoadOptions{.vision = true, .speculative = SpeculativeBackend::Mtp});
    const auto total_layers = static_cast<std::uint32_t>(def_text->config().text.layers.size());
    const auto ple_layer    = def_text->config().text.ple.layer;

    // 1. Decoupled DP2+TP1+PP1+EP1
    {
        const auto plan = q4::plan_parallel(*def_text, make_deployment(2, 1, 1, 1),
                                            PlePlacementPolicy::Disk);
        require(plan.ranks.size() == 2 && plan.topology.replicas.size() == 2 &&
                    plan.topology.domains.size() == 2,
                "dp2+tp1+ep1 topology");
        require(!plan.topology.domains[0].coupled_ep && !plan.topology.domains[1].coupled_ep,
                "dp2+tp1+ep1 decoupled domains");
        require(plan.topology.roles.empty(), "dp2+tp1+ep1 requires zero collective roles");
        for (std::uint32_t r = 0; r < 2; ++r) {
            const auto& rp = plan.ranks[r];
            require(rp.replica_id == r && rp.domain_id == r && rp.layer_begin == 0 &&
                        rp.layer_end == total_layers && rp.owns_embedding && rp.owns_ple &&
                        rp.owns_head && rp.ple_placement == q4::ple::Placement::Disk &&
                        !rp.ple_sharded,
                    "dp2+tp1+ep1 rank properties");
        }
    }

    // 2. DP1+TP2+EP1 & EP2 across all 4 PLE policies (Auto, Disk, DeviceReplicated, DeviceSharded)
    for (std::uint32_t ep : {1U, 2U}) {
        for (auto policy : {PlePlacementPolicy::Auto, PlePlacementPolicy::Disk,
                            PlePlacementPolicy::DeviceReplicated,
                            PlePlacementPolicy::DeviceSharded}) {
            const auto plan = q4::plan_parallel(*def_mtp, make_deployment(1, 1, 2, ep), policy);
            const bool expect_disk    = (policy == PlePlacementPolicy::Disk);
            const bool expect_sharded = (policy == PlePlacementPolicy::Auto ||
                                         policy == PlePlacementPolicy::DeviceSharded);
            const auto tensor_gid = plan.topology.role_group("tensor", 0);
            require(tensor_gid.has_value() &&
                        plan.topology.group(*tensor_gid).stream_domain ==
                            distributed::StreamDomain::Compute,
                    "tp2 tensor role on Compute stream");
            const auto ple_gid = plan.topology.role_group("ple", 0);
            if (expect_sharded) {
                require(ple_gid.has_value(), "DeviceSharded must register ple role");
                require(*ple_gid != *tensor_gid &&
                            plan.topology.group(*ple_gid).stream_domain ==
                                distributed::StreamDomain::Transfer,
                        "DeviceSharded ple role MUST be isolated on StreamDomain::Transfer");
            } else {
                require(!ple_gid.has_value(),
                        "Disk and DeviceReplicated MUST NOT register ple role");
            }
            for (const auto& rp : plan.ranks) {
                require(rp.ple_placement ==
                            (expect_disk ? q4::ple::Placement::Disk : q4::ple::Placement::Device),
                        "PLE placement policy mismatch");
                require(rp.ple_sharded == expect_sharded, "PLE sharded flag mismatch");
                const std::uint32_t expected_shards =
                    expect_disk ? 0U : (expect_sharded ? 64U : 128U);
                require(rp.ple_shards.size == expected_shards, "PLE shard count mismatch");
                require(rp.vocabulary.begin % 128 == 0 && rp.vocabulary.size % 128 == 0,
                        "128-aligned vocabulary slice");
            }
        }
    }

    // 3. PP2+TP1+DP1+EP1 + strict three-state WeightOwnership::Omitted verification!
    {
        const auto plan = q4::plan_parallel(*def_text, make_deployment(1, 2, 1, 1),
                                            PlePlacementPolicy::DeviceReplicated);
        require(plan.ranks.size() == 2 && plan.topology.replicas.size() == 1 &&
                    plan.topology.domains.size() == 1,
                "pp2+tp1 topology");
        const auto& r0 = plan.ranks[0];
        const auto& r1 = plan.ranks[1];
        require(r0.layer_begin == 0 && r0.layer_end == total_layers / 2 &&
                    r1.layer_begin == total_layers / 2 && r1.layer_end == total_layers,
                "pp2 balanced layer split");
        require(r0.owns_embedding && r0.owns_vision && (r0.owns_ple == (ple_layer < r0.layer_end)) &&
                    !r0.owns_head && !r1.owns_embedding && !r1.owns_vision &&
                    (r1.owns_ple == (ple_layer >= r1.layer_begin)) && r1.owns_head,
                "pp2 component ownership");
        const auto pp_gid0 = plan.topology.role_group("pp_stage_0_to_1", 0);
        const auto pp_gid1 = plan.topology.role_group("pp_stage_0_to_1", 1);
        require(pp_gid0.has_value() && pp_gid0 == pp_gid1 &&
                    plan.topology.group(*pp_gid0).usage == distributed::GroupUsage::PeerExchange &&
                    plan.topology.group(*pp_gid0).stream_domain ==
                        distributed::StreamDomain::Pipeline,
                "pp2 directed Pipeline PeerExchange group");
        require(!plan.topology.role_group("tensor", 0).has_value() &&
                    !plan.topology.role_group("ple", 0).has_value(),
                "pp2+tp1 has no tensor or ple collective");

        // Strict three-state WeightSelection check via select_weights on CPU (header-only!)
        const auto sel0 = q4::select_weights(reader, *def_text, r0, Device::cuda(0));
        const auto sel1 = q4::select_weights(reader, *def_text, r1, Device::cuda(0));
        const auto& w   = def_text->weights().text;
        require(sel0.weights.ownership.at(w.embedding.index) != models::WeightOwnership::Omitted &&
                    sel1.weights.ownership.at(w.embedding.index) ==
                        models::WeightOwnership::Omitted,
                "pp2 embedding strictly omitted on stage 1");
        require(sel0.weights.ownership.at(w.head.index) == models::WeightOwnership::Omitted &&
                    sel1.weights.ownership.at(w.head.index) != models::WeightOwnership::Omitted,
                "pp2 head strictly omitted on stage 0");
        require(sel0.weights.ownership.at(w.ple.convolution.index) !=
                        models::WeightOwnership::Omitted &&
                    sel1.weights.ownership.at(w.ple.convolution.index) ==
                        models::WeightOwnership::Omitted,
                "pp2 PLE weights strictly omitted on non-PLE stage 1");
        require(sel0.ple.size() == 128 && sel1.ple.empty(),
                "pp2 DeviceReplicated PLE table only on owning stage");
        require(sel0.expert_bank_ids.size() == r0.layer_end - r0.layer_begin &&
                    sel1.expert_bank_ids.size() == r1.layer_end - r1.layer_begin,
                "pp2 expert banks strictly scoped to local stage layers");
        for (std::uint32_t l = 0; l < total_layers; ++l) {
            const auto router = w.layers[l].moe.router.index;
            if (l < r0.layer_end) {
                require(sel0.weights.ownership.at(router) != models::WeightOwnership::Omitted &&
                            sel1.weights.ownership.at(router) == models::WeightOwnership::Omitted,
                        "pp2 stage-0 layer router omitted on stage 1");
            } else {
                require(sel0.weights.ownership.at(router) == models::WeightOwnership::Omitted &&
                            sel1.weights.ownership.at(router) != models::WeightOwnership::Omitted,
                        "pp2 stage-1 layer router omitted on stage 0");
            }
        }
    }

    // 4. PP4+TP2 (8 GPUs): Transfer PLE only on owning stage, Pipeline links 0->1, 1->2, 2->3
    {
        const auto plan = q4::plan_parallel(*def_text, make_deployment(1, 4, 2, 2),
                                            PlePlacementPolicy::Auto);
        require(plan.ranks.size() == 8 && plan.topology.replicas.size() == 1, "pp4+tp2 world");
        for (const auto& rp : plan.ranks) {
            const bool has_ple = plan.topology.role_group("ple", rp.rank).has_value();
            require(has_ple == rp.owns_ple, "pp4+tp2 ple Transfer group only on owning stage");
            if (rp.owns_head) {
                require(rp.vocabulary.size > 0 && rp.vocabulary.begin % 128 == 0,
                        "pp4+tp2 stage-3 128-aligned vocab");
            } else {
                require(rp.vocabulary.size == 0, "pp4+tp2 non-final stage vocab empty");
            }
        }
    }

    // 5. Coupled EP: DP2+TP1+EP2 and DP4+TP2+EP8
    for (auto [dp, tp, ep] :
         std::initializer_list<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>>{
             {2, 1, 2}, {4, 2, 8}}) {
        const auto plan = q4::plan_parallel(*def_text, make_deployment(dp, 1, tp, ep),
                                            PlePlacementPolicy::Auto);
        require(plan.topology.replicas.size() == dp && plan.topology.domains.size() == 1 &&
                    plan.topology.domains[0].coupled_ep,
                "coupled EP single ExecutionDomain");
        const auto ep_gid = plan.topology.role_group("expert", 0);
        require(ep_gid.has_value() && plan.topology.group(*ep_gid).members.size() == ep,
                "coupled EP expert group covers all EP ranks");
        std::vector<int> expert_counts(def_text->config().text.moe.experts, 0);
        for (const auto& rp : plan.ranks) {
            require(rp.experts[0].ids.size() == def_text->config().text.moe.experts / ep,
                    "coupled EP local expert count");
            for (auto e : rp.experts[0].ids) ++expert_counts.at(e);
        }
        require(std::all_of(expert_counts.begin(), expert_counts.end(),
                            [](int c) { return c == 1; }),
                "coupled EP exact disjoint expert coverage");
    }

    // 6. Primary 8-chip target topology: DP8 + TP1 + EP8 + Vocab_TP8 + Coupled MTP_EP=8,
    //    plus TP4 generalization & ReplicaLocal MTP policy.
    {
        auto dep8              = make_deployment(8, 1, 1, 8);
        dep8.parallel.vocab_tp = 8;
        const auto plan8       = q4::plan_parallel(*def_mtp, dep8, PlePlacementPolicy::Auto);
        require(plan8.ranks.size() == 8 && plan8.topology.replicas.size() == 8 &&
                    plan8.topology.domains.size() == 1 && plan8.topology.domains[0].coupled_ep,
                "dp8+tp1+ep8+vocab_tp8 coupled domain");
        const auto vocab_gid = plan8.topology.role_group("vocabulary", 0);
        const auto ep_gid    = plan8.topology.role_group("expert", 0);
        require(vocab_gid && ep_gid && *vocab_gid == *ep_gid,
                "dp8+tp1+ep8+vocab_tp8 shares physical 8-rank Compute group");
        const auto total_experts = def_mtp->config().text.moe.experts;
        for (const auto& rp : plan8.ranks) {
            require(rp.size == 1 && rp.ep_size == 8 && rp.vocab_tp_size == 8 && rp.mtp_ep_size == 8,
                    "dp8+tp1+ep8+vocab_tp8 orthogonal dimensions");
            require(!rp.assemblies.empty(),
                    "vocab_tp > 1 with tp=1 must emit sharded head assemblies");
            require(rp.shared_intermediate == def_mtp->config().text.moe.shared_intermediate,
                    "coupled EP keeps shared expert unsharded");
            require(rp.experts.at(def_mtp->weights().mtp->layer.moe.bank.index).ids.size() ==
                        total_experts / 8,
                    "MTP experts shard across EP=8 under Auto policy");
        }

        auto dep8_local                       = dep8;
        dep8_local.parallel.mtp_expert_policy = MtpExpertPolicy::ReplicaLocal;
        const auto plan8_local = q4::plan_parallel(*def_mtp, dep8_local, PlePlacementPolicy::Auto);
        for (const auto& rp : plan8_local.ranks) {
            require(rp.mtp_ep_size == 1 &&
                        rp.experts.at(def_mtp->weights().mtp->layer.moe.bank.index).ids.size() ==
                            total_experts,
                    "MTP experts stay replica-local under ReplicaLocal policy");
        }

        // 16-chip coupled EP16 + Vocab_TP16 (512 experts / 16 = 32 experts/rank)
        auto dep16              = make_deployment(16, 1, 1, 16);
        dep16.parallel.vocab_tp = 16;
        const auto plan16       = q4::plan_parallel(*def_mtp, dep16, PlePlacementPolicy::Auto);
        require(plan16.ranks.size() == 16 && plan16.ranks[0].ep_size == 16 &&
                    plan16.ranks[0].vocab_tp_size == 16 && plan16.ranks[0].mtp_ep_size == 16 &&
                    plan16.ranks[0].experts[0].ids.size() == total_experts / 16,
                "16-chip DP16+TP1+EP16+Vocab_TP16 planning succeeds");

        // TP=4 on a 2-KV-head model is rejected cleanly by head-divisibility (not a TP<=2 cap).
        if (def_text->config().text.qsa.kv_heads % 4 == 0) {
            const auto plan_tp4 =
                q4::plan_parallel(*def_text, make_deployment(1, 1, 4, 4), PlePlacementPolicy::Auto);
            require(plan_tp4.ranks.size() == 4 && plan_tp4.ranks[0].size == 4, "TP=4 planning");
        } else {
            require_throws(
                [&] {
                    (void)q4::plan_parallel(*def_text, make_deployment(1, 1, 4, 4),
                                            PlePlacementPolicy::Auto);
                },
                "TP=4 rejected cleanly when kv_heads is not divisible by 4");
        }
    }

    // 7. Invalid combinations rejected
    require_throws(
        [&] { (void)q4::plan_parallel(*def_mtp, make_deployment(1, 2, 1, 1)); },
        "pp2 + mtp must be rejected");
    require_throws(
        [&] { (void)q4::plan_parallel(*def_text, make_deployment(2, 2, 1, 2)); },
        "pp2 + cross-replica ep > tp must be rejected");
    require_throws(
        [&] { (void)q4::plan_parallel(*def_text, make_deployment(1, 1, 2, 2, 2)); },
        "adp > 1 on Qwen4Exp must be rejected");
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_zero_source_and_stage_layouts();
        std::filesystem::path artifact_path;
        if (argc > 1) {
            artifact_path = argv[1];
        } else {
            const std::filesystem::path default_path = "/home/neroued/ninfer/out/qwen3_8_flash_next.ninfer";
            if (std::filesystem::exists(default_path)) artifact_path = default_path;
        }
        if (!artifact_path.empty()) {
            test_real_model_planning(artifact_path);
            std::cout << "PASS: Qwen4Exp parallel plan (synthetic + real artifact metadata)\n";
        } else {
            std::cout << "PASS: Qwen4Exp parallel plan (synthetic only)\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
