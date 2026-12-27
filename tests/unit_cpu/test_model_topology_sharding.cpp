#include "ninfer/model/contract.h"
#include "ninfer/json/json.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <doctest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using ninfer::StreamDomain;
using namespace ninfer::model;
using namespace ninfer::context;

TEST_CASE("Artifact discovery prioritizes model_type then ordered architectures") {
    class Factory final : public ModelFactory {
    public:
        explicit Factory(std::string_view key) : key_(key) {}

        std::string_view architecture() const noexcept override { return key_; }

        ArtifactMatcher artifact_matcher() const noexcept override {
            static constexpr std::string_view types[] = {"alpha_text", "beta_text"};
            static constexpr std::string_view names[] = {"AlphaLM", "BetaLM"};
            const auto i                              = key_ == "alpha" ? 0 : 1;
            return {{types + i, 1}, {names + i, 1}};
        }

        void normalize_parallel_config(const std::string&, ParallelConfig&) const override {}

        std::unique_ptr<ModelInstance> create(const ModelLoadOptions&) const override { return {}; }
    private:
        std::string_view key_;
    };

    auto& registry = ModelRegistry::instance();
    for (auto key : {"alpha", "beta"}) registry.register_factory(std::make_unique<Factory>(key));
    for (auto [config, key] :
         {std::pair{R"({"model_type":"beta_text","architectures":["AlphaLM"]})", "beta"},
          std::pair{R"({"model_type":"other","architectures":[1,"AlphaLM","BetaLM"]})", "alpha"},
          std::pair{R"({"architectures":["BetaLM","AlphaLM"]})", "beta"}}) {
        const auto* factory = registry.find_artifact(ninfer::json::Doc::parse(config).root());
        REQUIRE(factory);
        CHECK(factory->architecture() == key);
    }
    CHECK_FALSE(registry.find_artifact(ninfer::json::Doc::parse("{}").root()));
}

TEST_CASE("ModelLoadOptions uses canonical lowercase ngram placements and proposal head modes") {
    const ModelLoadOptions defaults;
    CHECK(defaults.ngram_placement == NgramPlacement::Auto);
    CHECK(defaults.proposal_head == ProposalHeadMode::Dedicated);

    constexpr std::pair<std::string_view, NgramPlacement> placements[] = {
        {"auto", NgramPlacement::Auto},
        {"device", NgramPlacement::Device},
        {"host", NgramPlacement::Host},
        {"disk", NgramPlacement::Disk},
    };
    for (const auto& [name, value] : placements) {
        CHECK(parse_ngram_placement(name) == value);
        CHECK(ngram_placement_name(value) == name);
    }
    for (const auto* name : {"", "Auto", "DEVICE", "host ", " disk", "gpu"}) {
        CHECK_THROWS_AS((void)parse_ngram_placement(name), std::invalid_argument);
    }

    constexpr std::pair<std::string_view, ProposalHeadMode> modes[] = {
        {"dedicated", ProposalHeadMode::Dedicated},
        {"main", ProposalHeadMode::Main},
    };
    for (const auto& [name, value] : modes) {
        CHECK(parse_proposal_head_mode(name) == value);
        CHECK(proposal_head_mode_name(value) == name);
    }
    for (const auto* name :
         {"", "optimized", "full", "Dedicated", "MAIN", "main ", " dedicated", "indexed"}) {
        CHECK_THROWS_AS((void)parse_proposal_head_mode(name), std::invalid_argument);
    }
}

TEST_CASE(
    "ExecutionTopology covers single-GPU, PP2 Spark, DP8xEP8, and EP16+DCP with stream isolation") {
    // 1. 2x DGX Spark PP2 across 2 physical nodes.
    {
        ParallelConfig cfg;
        cfg.pp_size        = 2;
        cfg.ranks_per_node = 1;
        cfg.stage_layers   = {{0, 20}, {20, 40}};
        const auto topo    = build_topology(cfg);
        CHECK(topo.world_size() == 2);
        CHECK(topo.domains.size() == 1);
        CHECK_FALSE(topo.domains[0].coupled_ep);
        CHECK(topo.rank(0).locality.node_id == 0);
        CHECK(topo.rank(1).locality.node_id == 1);
        CHECK(topo.replicas[0].output_rank == 1);

        // Directed Pipeline link lives strictly on StreamDomain::Pipeline, distinct from Transfer.
        const auto pp_gid = topo.role_group("pp_stage_0_to_1", 0);
        const auto tx_gid = topo.role_group("context_transfer", 0);
        REQUIRE(pp_gid.has_value());
        REQUIRE(tx_gid.has_value());
        CHECK(*pp_gid != *tx_gid);
        CHECK(topo.group(*pp_gid).stream_domain == StreamDomain::Pipeline);
        CHECK(topo.group(*tx_gid).stream_domain == StreamDomain::Transfer);
    }

    // 2. 8x H200/B200 coupled DP8 x EP8.
    {
        ParallelConfig cfg;
        cfg.dp_size       = 8;
        cfg.ep_size       = 8;
        cfg.vocab_tp_size = 8;
        const auto topo   = build_topology(cfg);
        CHECK(topo.world_size() == 8);
        CHECK(topo.replicas.size() == 8);
        CHECK(topo.domains.size() == 1);
        CHECK(topo.domains[0].coupled_ep);
        CHECK(topo.domains[0].coupled_vocab);
        CHECK(topo.domains[0].replica_ids.size() == 8);
        const auto ep_gid = topo.role_group("ep", 3);
        const auto vp_gid = topo.role_group("vocab_tp", 3);
        REQUIRE(ep_gid.has_value());
        REQUIRE(vp_gid.has_value());
        // Same (General, Compute, identical members) deduplicates cleanly!
        CHECK(*ep_gid == *vp_gid);
    }

    // 3. 16-die EP16 + DCP (dp=8, cp=2, ep=16): CP pairs sit contiguous, EP spans all 16.
    {
        ParallelConfig cfg;
        cfg.dp_size     = 8;
        cfg.pcp_size     = 2;
        cfg.ep_size     = 16;
        const auto topo = build_topology(cfg);
        CHECK(topo.world_size() == 16);
        CHECK(topo.domains.size() == 1);
        CHECK(topo.domains[0].coupled_ep);
        CHECK(topo.replicas[3].ranks == std::vector<RankId>{6, 7});
        CHECK(topo.rank(6).pcp == ParallelCoordinate{0, 2});
        CHECK(topo.rank(7).pcp == ParallelCoordinate{1, 2});
        CHECK(topo.digest == topo.recompute_digest());
        CHECK(topo.digest != ninfer::Hash128{});
    }

    // Invalid axis configuration fails fast.
    ParallelConfig bad;
    bad.dp_size = 3;
    bad.ep_size = 4;
    CHECK_THROWS_AS((void)build_topology(bad), std::invalid_argument);
}

TEST_CASE("ShardingRule plans all 7 rules with exact-once coverage and Omitted stage pruning") {
    ParallelConfig cfg;
    cfg.pp_size       = 2;
    cfg.tp_size       = 2;
    cfg.ep_size       = 2;
    cfg.vocab_tp_size = 2;
    cfg.stage_layers  = {{0, 2}, {2, 4}};
    const auto topo   = build_topology(cfg);

    // Build a realistic 7-rule parameter table spanning Embedding, layer 0, layer 2, MoE, LmHead.
    std::vector<WeightParamSpec> params;
    params.push_back({0,
                      "embed.weight",
                      {1024, 2048},
                      {.kind       = ShardingKind::StageOwned,
                       .inner_kind = ShardingKind::Replicated,
                       .stage_role = StageRole::Embedding}});
    params.push_back({1,
                      "layer0.norm",
                      {2048},
                      {.kind       = ShardingKind::StageOwned,
                       .inner_kind = ShardingKind::Replicated,
                       .stage_role = StageRole::Layer,
                       .layer_idx  = 0}});
    params.push_back({2,
                      "layer0.qkv",
                      {4096, 2048},
                      {.kind           = ShardingKind::StageOwned,
                       .axis           = ParallelAxis::Tp,
                       .inner_kind     = ShardingKind::FusedRowSharded,
                       .stage_role     = StageRole::Layer,
                       .layer_idx      = 0,
                       .fused_segments = {2048, 1024, 1024}}});
    params.push_back({3,
                      "layer0.o_proj",
                      {2048, 2048},
                      {.kind       = ShardingKind::StageOwned,
                       .axis       = ParallelAxis::Tp,
                       .inner_kind = ShardingKind::ColSharded,
                       .stage_role = StageRole::Layer,
                       .layer_idx  = 0}});
    params.push_back({4,
                      "layer2.experts",
                      {4, 512, 2048},
                      {.kind             = ShardingKind::StageOwned,
                       .inner_kind       = ShardingKind::ExpertSharded,
                       .stage_role       = StageRole::Layer,
                       .layer_idx        = 2,
                       .num_experts      = 4,
                       .expert_replicas = {{0}, {0}, {0}, {1}}}}); // EPLB hot-expert skew
    params.push_back({5,
                      "lm_head.weight",
                      {1024, 2048},
                      {.kind       = ShardingKind::StageOwned,
                       .axis       = ParallelAxis::VocabTp,
                       .inner_kind = ShardingKind::RowSharded,
                       .stage_role = StageRole::LmHead}});
    params.push_back({6,
                      "custom.rotary_aux",
                      {256},
                      {.kind   = ShardingKind::CustomAssembly,
                       .custom = [](const WeightParamSpec& p, const ExecutionTopology&, RankId r) {
                           RankWeightAssignment a;
                           a.ownership   = WeightOwnership::Sliced;
                           a.local_shape = {64};
                           a.axis_slices = {{r * 64, (r + 1) * 64}};
                           a.name        = p.name;
                           return a;
                       }}});

    // Rank 0 = (pp=0, tp=0, ep=0): owns embed + layer0 + custom; omits layer2.experts & lm_head.
    const auto plan0 = plan_rank_weights(params, topo, 0);
    CHECK(plan0.assignments.size() == 7);
    CHECK(plan0.assignments[0].ownership == WeightOwnership::Whole);
    CHECK(plan0.assignments[0].local_shape == std::vector<std::uint64_t>{1024, 2048});
    CHECK(plan0.assignments[1].ownership == WeightOwnership::Whole);
    CHECK(plan0.assignments[2].ownership == WeightOwnership::Sliced);
    CHECK(plan0.assignments[2].axis_slices ==
          std::vector<SliceRange>{{0, 1024}, {2048, 2560}, {3072, 3584}});
    CHECK(plan0.assignments[3].local_shape == std::vector<std::uint64_t>{2048, 1024});
    CHECK(plan0.assignments[4].ownership == WeightOwnership::Omitted);
    CHECK(plan0.assignments[5].ownership == WeightOwnership::Omitted);
    CHECK(plan0.assignments[6].axis_slices == std::vector<SliceRange>{{0, 64}});
    CHECK(plan0.omitted_count == 2);

    // Rank 3 = (pp=1, tp=1, ep=1): owns layer2.experts (only expert 3 via EPLB) & lm_head; omits
    // embed & layer0.
    const auto plan3 = plan_rank_weights(params, topo, 3);
    CHECK(plan3.assignments[0].ownership == WeightOwnership::Omitted);
    CHECK(plan3.assignments[1].ownership == WeightOwnership::Omitted);
    CHECK(plan3.assignments[2].ownership == WeightOwnership::Omitted);
    CHECK(plan3.assignments[3].ownership == WeightOwnership::Omitted);
    CHECK(plan3.assignments[4].ownership == WeightOwnership::Expert);
    CHECK(plan3.assignments[4].expert_ids == std::vector<std::uint32_t>{3});
    CHECK(plan3.assignments[5].ownership == WeightOwnership::Sliced);
    CHECK(plan3.assignments[5].axis_slices == std::vector<SliceRange>{{512, 1024}});
    CHECK(plan3.omitted_count == 4);
}

TEST_CASE("ExecutionTopology covers 144-die supernode EP16+DCP and EP48 configs") {
    {
        ParallelConfig cfg;
        cfg.dp_size          = 9;
        cfg.pcp_size          = 4;
        cfg.tp_size          = 4;
        cfg.ep_size          = 16;
        cfg.ranks_per_node   = 16;
        cfg.ranks_per_clique = 16;
        const auto topo      = build_topology(cfg);
        CHECK(topo.world_size() == 144);
        CHECK(topo.domains.size() == 9);
        CHECK_FALSE(topo.domains[0].coupled_ep);
        CHECK(topo.rank(0).locality.node_id == 0);
        CHECK(topo.rank(16).locality.node_id == 1);
    }

    {
        ParallelConfig cfg;
        cfg.dp_size          = 144;
        cfg.ep_size          = 48;
        cfg.ranks_per_node   = 16;
        cfg.ranks_per_clique = 48;
        const auto topo      = build_topology(cfg);
        CHECK(topo.world_size() == 144);
        CHECK(topo.domains.size() == 3);
        CHECK(topo.domains[0].coupled_ep);
        CHECK(topo.domains[0].replica_ids.size() == 48);
        CHECK(topo.rank(47).locality.clique_id == 0);
        CHECK(topo.rank(48).locality.clique_id == 1);
    }
}

TEST_CASE("ExecutionTopology isolates eplb_transfer on StreamDomain::Transfer") {
    ParallelConfig cfg;
    cfg.dp_size = 8;
    cfg.ep_size = 8;
    StandardGroupOptions opts;
    opts.include_eplb_transfer = true;
    const auto topo            = build_topology(cfg, opts);

    const auto ep_gid   = topo.role_group("ep", 0);
    const auto eplb_gid = topo.role_group("eplb_transfer", 0);
    REQUIRE(ep_gid.has_value());
    REQUIRE(eplb_gid.has_value());
    CHECK(*ep_gid != *eplb_gid);
    CHECK(topo.group(*ep_gid).members == topo.group(*eplb_gid).members);
    CHECK(topo.group(*ep_gid).stream_domain == StreamDomain::Compute);
    CHECK(topo.group(*eplb_gid).stream_domain == StreamDomain::Transfer);
}

TEST_CASE("ExecutionTopology enforces coupled-domain divisibility, lcm domains, and decoupled locality") {
    // 1. Non-multiple coupled ep_size (tp=4, dp=3, ep=6) MUST throw instead of truncating.
    {
        ParallelConfig bad;
        bad.tp_size = 4;
        bad.dp_size = 3;
        bad.ep_size = 6;
        CHECK_THROWS_AS((void)build_topology(bad), std::invalid_argument);
    }

    // 2. Coupled EP (2 replicas) + VocabTP (3 replicas) -> std::lcm(2, 3) = 6 replicas per domain!
    {
        ParallelConfig cfg;
        cfg.dp_size       = 6;
        cfg.tp_size       = 2;
        cfg.ep_size       = 4; // 2 replicas
        cfg.vocab_tp_size = 6; // 3 replicas
        const auto topo   = build_topology(cfg);
        CHECK(topo.domains.size() == 1);
        CHECK(topo.domains[0].replica_ids.size() == 6);
        CHECK(topo.domains[0].coupled_ep);
        CHECK(topo.domains[0].coupled_vocab);
        CHECK(topo.domain_of_rank(11) == 0);
        CHECK(topo.replica_of(11) == 5);
    }

    // 3. Decoupled DP + PP keeps each replica contiguous inside its physical node!
    {
        ParallelConfig cfg;
        cfg.dp_size          = 2;
        cfg.pp_size          = 2;
        cfg.tp_size          = 2;
        cfg.ranks_per_node   = 4;
        cfg.ranks_per_clique = 8;
        const auto topo      = build_topology(cfg);
        CHECK(topo.domains.size() == 2);
        CHECK(topo.replicas[0].ranks == std::vector<RankId>{0, 1, 2, 3});
        CHECK(topo.replicas[1].ranks == std::vector<RankId>{4, 5, 6, 7});
        for (RankId r : topo.replicas[0].ranks) {
            CHECK(topo.rank(r).locality.node_id == 0);
            CHECK(topo.replica_of(r) == 0);
            CHECK(topo.domain_of_rank(r) == 0);
        }
        for (RankId r : topo.replicas[1].ranks) {
            CHECK(topo.rank(r).locality.node_id == 1);
            CHECK(topo.replica_of(r) == 1);
            CHECK(topo.domain_of_rank(r) == 1);
            CHECK(topo.rank(r).local_rank == r - 4);
            CHECK(topo.rank(r).device_id == r - 4);
        }
        const auto tp0 = topo.role_group("tp", 0);
        REQUIRE(tp0.has_value());
        CHECK(topo.group(*tp0).fabric == GroupFabricProfile::IntraNodeHighSpeed);
    }
}

TEST_CASE("ShardingRule supports EPLB 1-to-many replicas, 2D EPxTP, GQA replication, MixedSegment, and QType alignment") {
    ParallelConfig cfg;
    cfg.pp_size      = 2;
    cfg.dp_size      = 2;
    cfg.tp_size      = 4;
    cfg.ep_size      = 8; // coupled across 2 replicas x 4 TP
    cfg.vocab_tp_size = 4;
    cfg.stage_layers = {{0, 2}, {2, 4}};
    const auto topo  = build_topology(cfg);

    std::vector<WeightParamSpec> params;
    // 0: Tied Embedding + LmHead owned by both PP0 and PP1
    params.push_back({0, "tied.embed_lm", {4096, 1024},
                      {.kind = ShardingKind::StageOwned,
                       .inner_kind = ShardingKind::Replicated,
                       .stage_role = StageRole::TiedEmbeddingLmHead}});
    // 1: GQA head replication (tp=4 > global_kv_heads=2)
    params.push_back({1, "layer0.k_proj", {256, 1024},
                      {.kind = ShardingKind::StageOwned,
                       .axis = ParallelAxis::Tp,
                       .inner_kind = ShardingKind::GqaHeadReplicated,
                       .stage_role = StageRole::Layer,
                       .layer_idx = 0,
                       .global_kv_heads = 2}});
    // 2: MixedSegmentSharded (e.g. KDA / conv [Q sharded, K GQA-replicated, gate replicated])
    params.push_back({2, "layer0.mixed_proj", {1024 + 256 + 128, 1024},
                      {.kind = ShardingKind::StageOwned,
                       .inner_kind = ShardingKind::MixedSegmentSharded,
                       .stage_role = StageRole::Layer,
                       .layer_idx = 0,
                       .mixed_segments = {
                           {1024, ShardingKind::RowSharded, ParallelAxis::Tp, 0, 1},
                           {256, ShardingKind::GqaHeadReplicated, ParallelAxis::Tp, 2, 1},
                           {128, ShardingKind::Replicated, ParallelAxis::Tp, 0, 1},
                       }}});
    // 3: EPLB 1-to-many replicated hot expert 0 on ep ranks {0, 1, 4} + 2D EP x TP FusedRowSharded
    params.push_back({3, "layer2.moe_w13", {4, 2048, 1024},
                      {.kind = ShardingKind::StageOwned,
                       .inner_kind = ShardingKind::ExpertSharded,
                       .stage_role = StageRole::Layer,
                       .layer_idx = 2,
                       .fused_segments = {1024, 1024},
                       .num_experts = 4,
                       .expert_replicas = {{0, 1, 2, 3, 4, 5, 6, 7}, {4, 5, 6, 7}, {4, 5, 6, 7}, {4, 5, 6, 7}},
                       .expert_inner_kind = ShardingKind::FusedRowSharded,
                       .expert_inner_axis = ParallelAxis::Tp,
                       .qtype = ninfer::QType::FP4_E2M1_G256_FP32,
                       .quant_group_size = 256}});
    // 4: Vision encoder (PP0 only) & 5: MTP head (last PP stage)
    params.push_back({4, "vision.proj", {512, 512},
                      {.kind = ShardingKind::StageOwned,
                       .inner_kind = ShardingKind::Replicated,
                       .stage_role = StageRole::Vision}});
    params.push_back({5, "mtp.head", {4096, 1024},
                      {.kind = ShardingKind::StageOwned,
                       .axis = ParallelAxis::VocabTp,
                       .inner_kind = ShardingKind::RowSharded,
                       .stage_role = StageRole::LmHead,
                       .qtype = ninfer::QType::FP8_E4M3FN_BLOCK64X64_BF16,
                       .quant_group_size = 64}});

    // Rank 0 (pp=0, tp=0, ep=0) vs Rank 1 (pp=0, tp=1, ep=1)
    const auto p0 = plan_rank_weights(params, topo, 0);
    const auto p1 = plan_rank_weights(params, topo, 1);
    CHECK(p0.assignments[0].ownership == WeightOwnership::Whole);
    CHECK(p0.assignments[0].axis_slices.empty());
    // GQA head replication: tp=0 and tp=1 BOTH hold head 0 [0, 128)!
    CHECK(p0.assignments[1].axis_slices == std::vector<SliceRange>{{0, 128}});
    CHECK(p1.assignments[1].axis_slices == std::vector<SliceRange>{{0, 128}});
    // MixedSegment: Q sliced 256, K head-replicated 128, gate replicated 128 -> local rows = 512
    CHECK(p0.assignments[2].local_shape == std::vector<std::uint64_t>{512, 1024});
    CHECK(p0.assignments[2].axis_slices ==
          std::vector<SliceRange>{{0, 256}, {1024, 1152}, {1280, 1408}});
    CHECK(p1.assignments[2].axis_slices ==
          std::vector<SliceRange>{{256, 512}, {1024, 1152}, {1280, 1408}});
    CHECK(p0.assignments[4].ownership == WeightOwnership::Whole);
    CHECK(p1.assignments[4].ownership == WeightOwnership::Omitted);
    CHECK(plan_rank_weights(params, topo, 4).assignments[4].ownership == WeightOwnership::Whole);
    CHECK(p0.assignments[5].ownership == WeightOwnership::Omitted);

    ParallelConfig pcp{};
    pcp.pcp_size = 2;
    auto parameter = params[4];
    parameter.param_id = 0;
    const auto pcp_plan = plan_rank_weights({&parameter, 1}, build_topology(pcp), 1);
    CHECK(pcp_plan.assignments.front().ownership == WeightOwnership::Omitted);

    // PP1 rank 8 (pp=1, dp=0, tp=0, ep=0) owns tied embed_lm, hot expert 0 with 2D TP slice, and MTP!
    const auto p8 = plan_rank_weights(params, topo, 8);
    CHECK(p8.assignments[0].ownership == WeightOwnership::Whole); // TiedEmbeddingLmHead on PP1 too!
    CHECK(p8.assignments[3].ownership == WeightOwnership::Expert);
    CHECK(p8.assignments[3].expert_ids == std::vector<std::uint32_t>{0});
    CHECK(p8.assignments[3].local_shape == std::vector<std::uint64_t>{1, 512, 1024});
    REQUIRE(p8.assignments[3].inner_slice_axis.has_value());
    CHECK(*p8.assignments[3].inner_slice_axis == 1);
    CHECK(p8.assignments[3].inner_axis_slices ==
          std::vector<SliceRange>{{0, 256}, {1024, 1280}});
    CHECK(p8.assignments[3].scale_slices == std::vector<SliceRange>{{0, 1}, {4, 5}});
    CHECK(p8.assignments[4].ownership == WeightOwnership::Omitted);
    CHECK(p8.assignments[5].ownership == WeightOwnership::Sliced);
    CHECK(p8.assignments[5].scale_slices == std::vector<SliceRange>{{0, 16}});

    // Only the routed bank repeats across PP. Its EP/TP slices are still local to each rank.
    auto draft            = params[3];
    draft.param_id        = 6;
    draft.name            = "draft.experts";
    draft.rule.stage_role = StageRole::Draft;
    params.push_back(draft);
    CHECK(plan_rank_weights(params, topo, 0).assignments[6].ownership == WeightOwnership::Omitted);
    auto replicated                = topo.config;
    replicated.draft_expert_policy = DraftExpertPolicy::ReplicatedAcrossDomain;
    const auto domain              = build_topology(replicated);
    for (auto r : {0U, 8U}) {
        const auto plan = plan_rank_weights(params, domain, r);
        CHECK(plan.assignments[5].ownership ==
              (r ? WeightOwnership::Sliced : WeightOwnership::Omitted));
        CHECK(plan.assignments[6].ownership == WeightOwnership::Expert);
        CHECK(plan.assignments[6].expert_ids == std::vector<std::uint32_t>{0});
        CHECK(plan.assignments[6].inner_axis_slices == p8.assignments[3].inner_axis_slices);
    }
}

TEST_CASE("ShardingRule rejects incomplete 2D EPLB TP-groups, empty PP stage_layers, and preserves explicit node local_rank") {
    ParallelConfig cfg;
    cfg.dp_size = 2;
    cfg.pp_size = 2;
    cfg.tp_size = 4;
    cfg.ep_size = 8;
    cfg.stage_layers = {{0, 2}, {2, 4}};
    const auto topo = build_topology(cfg);

    // Incomplete 2D EPLB placement (expert 3 only on ep rank 7 -> missing tp slices 0,1,2) must throw!
    std::vector<WeightParamSpec> bad_2d{
        {0, "layer2.moe_w13", {4, 2048, 1024},
         {.kind = ShardingKind::StageOwned,
          .inner_kind = ShardingKind::ExpertSharded,
          .stage_role = StageRole::Layer,
          .layer_idx = 2,
          .fused_segments = {1024, 1024},
          .num_experts = 4,
          .expert_replicas = {{0, 1, 4}, {2, 3}, {5, 6}, {7}},
          .expert_inner_kind = ShardingKind::FusedRowSharded,
          .expert_inner_axis = ParallelAxis::Tp}}};
    CHECK_THROWS_AS((void)plan_rank_weights(bad_2d, topo, 8), std::invalid_argument);

    // PP > 1 with empty stage_layers must reject StageOwned(Layer) instead of silently omitting all layers!
    ParallelConfig pp_empty;
    pp_empty.pp_size = 2;
    const auto topo_empty = build_topology(pp_empty);
    std::vector<WeightParamSpec> pp_param{
        {0, "layer0.w", {64, 64},
         {.kind = ShardingKind::StageOwned,
          .inner_kind = ShardingKind::Replicated,
          .stage_role = StageRole::Layer,
          .layer_idx = 0}}};
    CHECK_THROWS_AS((void)plan_rank_weights(pp_param, topo_empty, 0), std::invalid_argument);

    // Explicit non-contiguous physical localities assign distinct per-node local_rank / device_id!
    ParallelConfig loc_cfg;
    loc_cfg.tp_size         = 4;
    loc_cfg.ranks_per_node  = 2;
    loc_cfg.rank_localities = {
        ninfer::Locality{0, 0, 0, 0},
        ninfer::Locality{1, 0, 0, 0},
        ninfer::Locality{0, 0, 0, 0},
        ninfer::Locality{1, 0, 0, 0},
    };
    const auto loc_topo = build_topology(loc_cfg);
    CHECK(loc_topo.rank(0).local_rank == 0);
    CHECK(loc_topo.rank(2).local_rank == 1);
    CHECK(loc_topo.rank(1).local_rank == 0);
    CHECK(loc_topo.rank(3).local_rank == 1);
}

TEST_CASE("Compute-balanced stages use active widths at each dense layer position") {
    using Ranges = std::vector<StageLayerRange>;
    const std::vector<std::uint8_t> all_moe(16, 0);
    CHECK(plan_compute_balanced_stage_layers(all_moe, 1, 2, 0U) == Ranges{{0, 16}});
    CHECK(plan_compute_balanced_stage_layers(all_moe, 1, 2, 1U) == Ranges{{0, 16}});
    CHECK(plan_compute_balanced_stage_layers(all_moe, 1, 2, 2U, 3.0, 1.0) ==
          Ranges{{0, 7}, {7, 16}});
    CHECK(plan_compute_balanced_stage_layers(all_moe, 1, 2, 4U) ==
          Ranges{{0, 4}, {4, 8}, {8, 12}, {12, 16}});

    // Three half-width dense layers save 0.94875 MoE layers of work on the first stage.
    auto leading = all_moe;
    std::fill_n(leading.begin(), 3, 1);
    CHECK(plan_compute_balanced_stage_layers(leading, 1, 2, 2U) == Ranges{{0, 9}, {9, 16}});
    CHECK(plan_compute_balanced_stage_layers(leading, 1, 2, 4U) ==
          Ranges{{0, 5}, {5, 9}, {9, 13}, {13, 16}});
    CHECK(plan_compute_balanced_stage_layers(leading, 1, 2, 8U) ==
          Ranges{{0, 3}, {3, 5}, {5, 7}, {7, 9}, {9, 11}, {11, 13}, {13, 15}, {15, 16}});
    const std::vector<std::uint8_t> interleaved{0, 0, 0, 0, 0, 1, 1, 0, 1, 1};
    CHECK(plan_compute_balanced_stage_layers(interleaved, 1, 2, 2U) == Ranges{{0, 4}, {4, 10}});

    // At the lower clamp two dense layers cost just over one MoE layer. At the
    // upper clamp the planning cost is identical for both layer types.
    const std::vector<std::uint8_t> narrow{1, 1, 0, 0};
    CHECK(plan_compute_balanced_stage_layers(narrow, 1, 16, 2U, 0.0, 0.0) ==
          Ranges{{0, 2}, {2, 4}});
    CHECK(plan_compute_balanced_stage_layers(leading, 4, 1, 2U) == Ranges{{0, 8}, {8, 16}});

    // Eleven fallback-width dense layers save just enough work to shift the PP2 cut.
    std::vector<std::uint8_t> half_dense(22, 0);
    std::fill_n(half_dense.begin(), 11, 1);
    for (const auto& [dense, active] : {std::pair{0, 1}, {1, 0}, {0, 0}}) {
        CHECK(plan_compute_balanced_stage_layers(half_dense, dense, active, 2U) ==
              Ranges{{0, 12}, {12, 22}});
    }
}

TEST_CASE("plan_balanced_stage_layers balances mixed-precision and lm_head stage weights") {
    using ninfer::model::plan_balanced_stage_layers;
    using ninfer::model::StageLayerRange;

    // 1. Uniform 64-layer model without head bias -> exact 32/32.
    std::vector<double> uniform(64, 250.0);
    const auto u2 = plan_balanced_stage_layers(uniform, 0.0, 0.0, 2U);
    REQUIRE(u2.size() == 2U);
    CHECK(u2[0] == StageLayerRange{0U, 32U});
    CHECK(u2[1] == StageLayerRange{32U, 64U});

    // 2. Late mixed-precision layers (L56..63 1.4x heavier, matching real mixed NVFP4/FP8 artifact):
    //    PP=2 -> 0:34,34:64 and PP=4 -> 0:17,17:34,34:51,51:64!
    std::vector<double> late_heavy(64, 254.5);
    for (std::size_t l = 56; l < 64; ++l) late_heavy[l] = 355.1;
    const auto lh2 = plan_balanced_stage_layers(late_heavy, 0.0, 1213.0 * 0.25, 2U);
    REQUIRE(lh2.size() == 2U);
    CHECK(lh2[0] == StageLayerRange{0U, 34U});
    CHECK(lh2[1] == StageLayerRange{34U, 64U});

    const auto lh4 = plan_balanced_stage_layers(late_heavy, 0.0, 1213.0 * 0.25, 4U);
    REQUIRE(lh4.size() == 4U);
    CHECK(lh4[0] == StageLayerRange{0U, 17U});
    CHECK(lh4[1] == StageLayerRange{17U, 34U});
    CHECK(lh4[2] == StageLayerRange{34U, 51U});
    CHECK(lh4[3] == StageLayerRange{51U, 64U});

    // 3. Explicit stage_layers depth validation table.
    using ninfer::model::validate_stage_layers;
    struct StageValidationCase {
        const char* name;
        std::vector<StageLayerRange> ranges;
        std::uint32_t pp_size;
        std::uint32_t layers;
        bool valid;
    };
    const std::vector<StageValidationCase> cases = {
        {"empty_noop", {}, 2U, 4U, true},
        {"pp1_exact", {{0U, 4U}}, 1U, 4U, true},
        {"pp2_exact", {{0U, 1U}, {1U, 4U}}, 2U, 4U, true},
        {"pp1_short", {{0U, 3U}}, 1U, 4U, false},
        {"pp1_over", {{0U, 5U}}, 1U, 4U, false},
        {"pp2_short", {{0U, 2U}, {2U, 3U}}, 2U, 4U, false},
        {"pp2_over", {{0U, 2U}, {2U, 5U}}, 2U, 4U, false},
        {"pp2_gap", {{0U, 1U}, {2U, 4U}}, 2U, 4U, false},
        {"pp2_empty_stage", {{0U, 0U}, {0U, 4U}}, 2U, 4U, false},
        {"pp2_nonzero_start", {{1U, 2U}, {2U, 4U}}, 2U, 4U, false},
        {"count_mismatch", {{0U, 4U}}, 2U, 4U, false},
        {"zero_depth", {{0U, 1U}}, 1U, 0U, false},
    };
    for (const auto& tc : cases) {
        CAPTURE(tc.name);
        if (tc.valid) {
            CHECK_NOTHROW(validate_stage_layers(tc.ranges, tc.pp_size, tc.layers));
        } else {
            CHECK_THROWS_AS(validate_stage_layers(tc.ranges, tc.pp_size, tc.layers),
                            std::invalid_argument);
        }
    }
}

} // namespace


TEST_CASE("Two-Tier 8-Axis Parallelism (PCP vs DCP, ETP) and D9 4/8/16-rank compound invariants") {
    // 1. 2x Spark PCP2 x TP1 (world=2, kv_cp=2, zero FFN TP)
    {
        ParallelConfig cfg;
        cfg.pcp_size = 2;
        cfg.tp_size  = 1;
        const auto topo = build_topology(cfg);
        CHECK(topo.world_size() == 2);
        CHECK(topo.config.resolved_kv_cp() == 2);
        CHECK(topo.rank(0).pcp == ParallelCoordinate{0, 2});
        CHECK(topo.rank(1).pcp == ParallelCoordinate{1, 2});
        CHECK(topo.rank(0).dcp == ParallelCoordinate{0, 1});
        CHECK(topo.rank(0).kv_cp == ParallelCoordinate{0, 2});
        CHECK(topo.rank(1).kv_cp == ParallelCoordinate{1, 2});
        REQUIRE(topo.role_group("pcp", 0).has_value());
        REQUIRE(topo.role_group("kv_cp", 0).has_value());
        CHECK(*topo.role_group("pcp", 0) == *topo.role_group("kv_cp", 0));
    }

    // 2. 2x Spark PCP1 x TP2 + DCP2 (world=2, reuses TP2 ranks without multiplying world_size!)
    {
        ParallelConfig cfg;
        cfg.pcp_size      = 1;
        cfg.tp_size       = 2;
        cfg.dcp_size      = 2;
        cfg.ep_size       = 2;
        cfg.vocab_tp_size = 2;
        const auto topo   = build_topology(cfg);
        CHECK(topo.world_size() == 2);
        CHECK(topo.config.resolved_kv_cp() == 2);
        CHECK(topo.config.resolved_etp() == 1);
        CHECK(topo.rank(0).dcp == ParallelCoordinate{0, 2});
        CHECK(topo.rank(1).dcp == ParallelCoordinate{1, 2});
        CHECK(topo.rank(0).kv_cp == ParallelCoordinate{0, 2});
        CHECK(topo.rank(1).kv_cp == ParallelCoordinate{1, 2});
        REQUIRE(topo.role_group("dcp", 0).has_value());
        REQUIRE(topo.role_group("kv_cp", 0).has_value());
        CHECK(topo.group(*topo.role_group("kv_cp", 0)).members == std::vector<RankId>{0, 1});
    }

    // 3. 16-GPU MLA 1M: PCP2 x TP8 + DCP8 -> world=16 (NOT 128!), kv_cp = 16!
    {
        ParallelConfig cfg;
        cfg.pcp_size      = 2;
        cfg.tp_size       = 8;
        cfg.dcp_size      = 8;
        cfg.ep_size       = 16;
        cfg.vocab_tp_size = 16;
        const auto topo   = build_topology(cfg);
        CHECK(topo.world_size() == 16);
        CHECK(topo.config.resolved_kv_cp() == 16);
        CHECK(topo.rank(0).kv_cp == ParallelCoordinate{0, 16});
        CHECK(topo.rank(7).kv_cp == ParallelCoordinate{7, 16});
        CHECK(topo.rank(8).kv_cp == ParallelCoordinate{8, 16});
        CHECK(topo.rank(15).kv_cp == ParallelCoordinate{15, 16});
        REQUIRE(topo.role_group("kv_cp", 0).has_value());
        CHECK(topo.group(*topo.role_group("kv_cp", 0)).members.size() == 16);
    }

    // 4. D9: 4-rank orthogonal 2D EP2 x ETP2 (TP4, EP2, ETP2) exact-once coverage on 256 experts!
    {
        // Default vocab_tp_size=0 follows tp_size (auto-shards under TP, stays 1 under pure DP).
        {
            ParallelConfig tp2{};
            tp2.tp_size = 2;
            const auto t = build_topology(tp2);
            CHECK(t.config.vocab_tp_size == 2);
            CHECK(t.config.etp_size == 2);
            CHECK(t.rank(0).vocab_tp == ParallelCoordinate{0, 2});
            CHECK(t.rank(1).vocab_tp == ParallelCoordinate{1, 2});
        }
        {
            ParallelConfig tp2_vtp1{};
            tp2_vtp1.tp_size       = 2;
            tp2_vtp1.vocab_tp_size = 1; // Explicit override keeps unsharded lm_head.
            const auto t           = build_topology(tp2_vtp1);
            CHECK(t.config.vocab_tp_size == 1);
        }
        {
            ParallelConfig dp8{};
            dp8.dp_size = 8;
            const auto t = build_topology(dp8);
            CHECK(t.config.vocab_tp_size == 1); // Pure DP stays decoupled unless vocab_tp is set.
        }
        ParallelConfig cfg;
        cfg.tp_size       = 4;
        cfg.ep_size       = 2;
        cfg.etp_size      = 0; // auto => tp/ep = 2
        cfg.vocab_tp_size = 0; // auto => tp = 4
        const auto topo   = build_topology(cfg);
        CHECK(topo.world_size() == 4);
        CHECK(topo.config.resolved_etp() == 2);
        CHECK(topo.config.resolved_vocab_tp() == 4);
        // Ranks {0,1} -> ep=0, etp={0,1}; Ranks {2,3} -> ep=1, etp={0,1}
        CHECK(topo.rank(0).ep == ParallelCoordinate{0, 2});
        CHECK(topo.rank(0).etp == ParallelCoordinate{0, 2});
        CHECK(topo.rank(1).ep == ParallelCoordinate{0, 2});
        CHECK(topo.rank(1).etp == ParallelCoordinate{1, 2});
        CHECK(topo.rank(2).ep == ParallelCoordinate{1, 2});
        CHECK(topo.rank(2).etp == ParallelCoordinate{0, 2});
        CHECK(topo.group(*topo.role_group("ep", 0)).members == std::vector<RankId>{0, 2});
        CHECK(topo.group(*topo.role_group("ep", 1)).members == std::vector<RankId>{1, 3});
        CHECK(topo.group(*topo.role_group("etp", 0)).members == std::vector<RankId>{0, 1});
        CHECK(topo.group(*topo.role_group("etp", 2)).members == std::vector<RankId>{2, 3});

        std::vector<WeightParamSpec> moe_params;
        moe_params.push_back({0, "moe.gate_up", {256, 1024, 2048},
                              {.kind              = ShardingKind::ExpertSharded,
                               .fused_segments    = {512, 512},
                               .num_experts       = 256,
                               .expert_inner_kind = ShardingKind::FusedRowSharded,
                               .expert_inner_axis = ParallelAxis::Etp,
                               .align_multiple    = 128}});
        moe_params.push_back({1, "moe.down", {256, 2048, 512},
                              {.kind              = ShardingKind::ExpertSharded,
                               .num_experts       = 256,
                               .expert_inner_kind = ShardingKind::ColSharded,
                               .expert_inner_axis = ParallelAxis::Etp,
                               .align_multiple    = 128}});

        const auto p0 = plan_rank_weights(moe_params, topo, 0);
        const auto p1 = plan_rank_weights(moe_params, topo, 1);
        const auto p2 = plan_rank_weights(moe_params, topo, 2);
        const auto p3 = plan_rank_weights(moe_params, topo, 3);
        CHECK(p0.assignments[0].expert_ids.size() == 128);
        CHECK(p0.assignments[0].expert_ids.front() == 0);
        CHECK(p0.assignments[0].expert_ids.back() == 127);
        CHECK(p0.assignments[0].local_shape == std::vector<std::uint64_t>{128, 512, 2048});
        CHECK(p0.assignments[0].inner_axis_slices ==
              std::vector<SliceRange>{{0, 256}, {512, 768}});
        CHECK(p1.assignments[0].expert_ids == p0.assignments[0].expert_ids);
        CHECK(p1.assignments[0].inner_axis_slices ==
              std::vector<SliceRange>{{256, 512}, {768, 1024}});
        CHECK(p2.assignments[0].expert_ids.front() == 128);
        CHECK(p2.assignments[0].expert_ids.back() == 255);
        CHECK(p3.assignments[1].local_shape == std::vector<std::uint64_t>{128, 2048, 256});
        CHECK(p3.assignments[1].inner_axis_slices == std::vector<SliceRange>{{256, 512}});
    }

    // 6. D9: 8-rank coupled DP2 x TP4 with 2D EP4 x ETP2
    {
        ParallelConfig cfg;
        cfg.dp_size  = 2;
        cfg.tp_size  = 4;
        cfg.ep_size  = 4;
        cfg.etp_size = 2;
        const auto topo = build_topology(cfg);
        CHECK(topo.world_size() == 8);
        CHECK(topo.domains.size() == 1);
        CHECK(topo.domains[0].coupled_ep);
        CHECK(topo.group(*topo.role_group("ep", 0)).members == std::vector<RankId>{0, 2, 4, 6});
        CHECK(topo.group(*topo.role_group("etp", 0)).members == std::vector<RankId>{0, 1});
    }

    // 6. Invalid Tier-2 combinations must fail fast.
    {
        ParallelConfig bad_dcp;
        bad_dcp.tp_size  = 4;
        bad_dcp.dcp_size = 3; // must divide tp_size
        CHECK_THROWS_AS((void)build_topology(bad_dcp), std::invalid_argument);

        ParallelConfig bad_dcp_over;
        bad_dcp_over.tp_size  = 2;
        bad_dcp_over.dcp_size = 4; // cannot exceed tp_size
        CHECK_THROWS_AS((void)build_topology(bad_dcp_over), std::invalid_argument);

        ParallelConfig bad_etp;
        bad_etp.tp_size  = 2;
        bad_etp.ep_size  = 2;
        bad_etp.etp_size = 2; // ep*etp = 4 > world=2
        CHECK_THROWS_AS((void)build_topology(bad_etp), std::invalid_argument);
    }
}

TEST_CASE("compute_ep_input_sharing classifies full, partial, and disjoint EP replication accurately") {
    // 1. Pure DP2 x EP2: distinct inputs per EP rank.
    {
        ParallelConfig cfg;
        cfg.dp_size = 2;
        cfg.ep_size = 2;
        const auto topo = build_topology(cfg);
        const auto s0   = compute_ep_input_sharing(topo, 0);
        CHECK(s0.shared_lanes == 1U);
        CHECK_FALSE(s0.fully_replicated);
        CHECK_FALSE(s0.partially_replicated);
    }

    // 2. Single-replica TP4 x EP4: all EP ranks share identical DP/PCP/SP -> 0-AG + 1-AR.
    {
        ParallelConfig cfg;
        cfg.tp_size = 4;
        cfg.ep_size = 4;
        const auto topo = build_topology(cfg);
        const auto s2   = compute_ep_input_sharing(topo, 2);
        CHECK(s2.shared_lanes == 4U);
        CHECK(s2.my_shared_lane == 2U);
        CHECK(s2.fully_replicated);
        CHECK_FALSE(s2.partially_replicated);
    }

    // 3. DP2 x TP2 x EP2 x ETP2 (regression: ep_size <= tp_size shortcut falsely claimed replicated!).
    //    ep_group for rank 0 is {0, 2} (different DP ranks!), so shared_lanes == 1!
    {
        ParallelConfig cfg;
        cfg.dp_size  = 2;
        cfg.tp_size  = 2;
        cfg.ep_size  = 2;
        cfg.etp_size = 2;
        const auto topo = build_topology(cfg);
        const auto s0   = compute_ep_input_sharing(topo, 0);
        CHECK(s0.shared_lanes == 1U);
        CHECK_FALSE(s0.fully_replicated);
        CHECK_FALSE(s0.partially_replicated);
    }

    // 4. DP2 x TP2 x EP4 (ETP=1): ep_group={0,1,2,3}, ranks 0&1 share DP0 -> partially replicated!
    {
        ParallelConfig cfg;
        cfg.dp_size = 2;
        cfg.tp_size = 2;
        cfg.ep_size = 4;
        const auto topo = build_topology(cfg);
        const auto s0   = compute_ep_input_sharing(topo, 0);
        const auto s1   = compute_ep_input_sharing(topo, 1);
        CHECK(s0.shared_lanes == 2U);
        CHECK(s0.my_shared_lane == 0U);
        CHECK(s1.my_shared_lane == 1U);
        CHECK_FALSE(s0.fully_replicated);
        CHECK(s0.partially_replicated);
    }

    // 5. Unsplit / post-SP-gather helper: TP2 x SP2 x EP2 is split under SP, but fully
    //    replicated once SP is bypassed or gathered before MoE dispatch.
    {
        ParallelConfig cfg;
        cfg.tp_size = 2;
        cfg.sp_size = 2;
        cfg.ep_size = 2;
        const auto topo   = build_topology(cfg);
        const auto split  = compute_ep_input_sharing(topo, 0);
        const auto unsplit = compute_ep_input_sharing_unsplit(topo, 0, true, true);
        CHECK_FALSE(split.fully_replicated);
        CHECK(unsplit.shared_lanes == 2U);
        CHECK(unsplit.fully_replicated);
        CHECK_FALSE(unsplit.partially_replicated);
    }

    // 6. Coupled DP2 x TP2 x SP2 x EP4 remains partially replicated (not full) when unsplit.
    {
        ParallelConfig cfg;
        cfg.dp_size = 2;
        cfg.tp_size = 2;
        cfg.sp_size = 2;
        cfg.ep_size = 4;
        const auto topo    = build_topology(cfg);
        const auto unsplit = compute_ep_input_sharing_unsplit(topo, 0, true, true);
        CHECK(unsplit.shared_lanes == 2U);
        CHECK_FALSE(unsplit.fully_replicated);
        CHECK(unsplit.partially_replicated);
    }
}

namespace {

PdInstanceLayout pd_instance(const ParallelConfig& config, auto make_endpoint) {
    PdInstanceLayout instance;
    instance.topology = build_topology(config);
    for (const auto& rank : instance.topology.ranks) {
        instance.rank_layouts.push_back(make_endpoint(rank));
    }
    return instance;
}

TEST_CASE("PdRemapPlan assembles PP4 pages and durable state on one EP8 replica") {
    ParallelConfig p, d;
    p.pp_size                = 4;
    p.stage_layers           = {{0, 9}, {9, 18}, {18, 27}, {27, 36}};
    d.dp_size                = 8;
    d.ep_size                = 8;
    d.stage_layers           = {{0, 36}};
    constexpr std::size_t kv = 64 * 576, state = 1024 * 1024;
    const auto endpoint = [](const RankIdentity& rank) {
        std::vector<std::uint32_t> layers(36 / rank.pp.size);
        std::iota(layers.begin(), layers.end(), rank.pp.rank * layers.size());
        PdEndpointLayout ep;
        ep.tracks       = {{.name   = "mla",
                            .planes = {{.name               = "kv",
                                        .logical_layers     = layers,
                                        .row_bytes          = 576,
                                        .head_stride_bytes  = kv,
                                        .layer_stride_bytes = kv}}}};
        ep.state_fields = {{.name               = "state",
                            .logical_layers     = layers,
                            .layer_stride_bytes = state,
                            .segments = {{.segment_name = "default", .bytes_per_head = state}}}};
        return ep;
    };
    const auto src  = pd_instance(p, endpoint);
    auto dst        = pd_instance(d, endpoint);
    const auto plan = compile_pd_remap(src, dst, {.dst_replica_id = 5});
    REQUIRE(plan.dst_ranks == std::vector<RankId>{5});
    CHECK(plan.block_tokens == 64);
    CHECK(plan.cp_period == 1);
    const auto check_chunks = [](std::span<const PdRemapOp> ops, std::uint32_t track,
                                 std::size_t chunk) {
        REQUIRE(ops.size() == 4);
        for (RankId stage = 0; stage < 4; ++stage) {
            CHECK(ops[stage].src_rank == stage);
            CHECK(ops[stage].dst_rank == 5);
            CHECK(ops[stage].src_track_id == track);
            CHECK(ops[stage].dst_track_id == track);
            CHECK(ops[stage].op == PdTransferOp{0, stage * chunk, chunk});
        }
    };
    check_chunks(plan.paged_ops_for(0, 0), 0, 9 * kv);
    check_chunks(plan.state_ops_for(0), kStateTrackId, 9 * state);

    for (auto& ep : dst.rank_layouts) {
        ep.state_persistence      = StatePersistence::ExactBoundedReplay;
        ep.exact_receptive_tokens = 128;
    }
    check_chunks(compile_pd_remap(src, dst, {.dst_replica_id = 5}).state_ops_for(0), kStateTrackId,
                 9 * state);
    const auto replay = compile_pd_remap(
        src, dst, {.dst_replica_id = 5, .state_transfer_mode = PdStateTransferMode::None});
    check_chunks(replay.paged_ops_for(0, 0), 0, 9 * kv);
    CHECK(replay.state_ops_for(0).empty());
}

TEST_CASE("Encoder bridge uses final PCP rank and copies only live rows on a full KV hit") {
    ParallelConfig p, d;
    p.pcp_size = 4;
    d.dp_size = d.ep_size = 2;
    const auto encoder    = [](const RankIdentity&) {
        PdEndpointLayout ep;
        ep.state_fields = {{.name               = "encoder",
                               .logical_layers     = {0, 1},
                               .layer_stride_bytes = 512,
                               .segments = {{.segment_name = "default", .bytes_per_head = 512}}}};
        return ep;
    };
    auto src = pd_instance(p, encoder);
    auto dst = pd_instance(d, encoder);
    for (auto& ep : dst.rank_layouts) {
        auto decoder               = ep.state_fields.front();
        decoder.name               = "decoder";
        decoder.field_offset_bytes = 1024;
        ep.state_fields.push_back(decoder);
    }
    CHECK_THROWS_AS((void)compile_pd_remap(src, dst), std::invalid_argument);
    const auto plan =
        compile_pd_remap(src, dst,
                         {.dst_replica_id      = 1,
                          .state_transfer_mode = PdStateTransferMode::EncoderRegion1Only,
                          .bridge_row_bytes    = 40976});
    REQUIRE(plan.state_ops_for(0).size() == 1);
    const auto& op = plan.state_ops_for(0).front();
    CHECK(op.src_kv_cp_rank == 3);
    CHECK(op.op.bytes == 1024);
    PdContextManifest mf;
    mf.pd_handoff_mode     = PdHandoffMode::EncoderBridge;
    mf.src_kv_cp_size      = 4;
    mf.bridge_arena_offset = 1ULL << 34;
    mf.state_byte_offsets  = {kInvalidByteOffset, kInvalidByteOffset, kInvalidByteOffset, 4096};
    const SlotRef state{StorageTier::Device, kStateTrackId, 1U, 0U, 8192, 2048};
    for (auto n : {1U, 17U, 134U, 4096U}) {
        CAPTURE(n);
        mf.prompt_tokens_covered   = n;
        mf.bridge_tokens           = std::min(134U, n);
        mf.encoder_swa_valid_floor = n > 128 ? n - 128 : 0;
        mf.tail_image_mask[16]     = 32;
        const auto copy            = decode_pd_context_manifest(encode_pd_context_manifest(mf));
        CHECK(copy.tail_image_mask == mf.tail_image_mask);
        CHECK(copy.encoder_swa_valid_floor == mf.encoder_swa_valid_floor);
        const auto jobs = materialize_pd_transfers(plan, copy, {}, state, 1ULL << 33);
        REQUIRE(jobs.size() == 1);
        CHECK(jobs.front().src_rank == 3);
        CHECK(jobs.front().dst_rank == 1);
        REQUIRE(jobs.front().ops.size() == 2);
        CHECK(jobs.front().ops[0] == PdTransferOp{4096, 8192, 1024});
        CHECK(jobs.front().ops[1] ==
              PdTransferOp{1ULL << 34, 1ULL << 33, 40976ULL * mf.bridge_tokens});
    }
    mf.state_byte_offsets[3] = kInvalidByteOffset;
    CHECK_THROWS_AS((void)materialize_pd_transfers(plan, mf, {}, state, 1ULL << 33),
                    std::invalid_argument);
}

TEST_CASE("PdRemapPlan rotates CP4 sources when resharding TP2 to TP4") {
    ParallelConfig p, d;
    p.pcp_size                 = 4;
    p.tp_size                  = 2;
    d.tp_size                  = 4;
    constexpr std::size_t head = 16384;
    const auto endpoint        = [](const RankIdentity& rank) {
        const auto count = 8 / rank.tp.size;
        PdEndpointLayout ep;
        ep.tracks = {{.name   = "kv",
                             .planes = {{.name               = "data",
                                         .logical_layers     = {0, 1, 2, 3},
                                         .global_heads       = 8,
                                         .head_begin         = rank.tp.rank * count,
                                         .head_end           = (rank.tp.rank + 1) * count,
                                         .row_bytes          = 256,
                                         .head_stride_bytes  = head,
                                         .layer_stride_bytes = count * head}}}};
        return ep;
    };
    const auto plan = compile_pd_remap(pd_instance(p, endpoint), pd_instance(d, endpoint));
    REQUIRE(plan.cp_period == 4);
    for (std::uint32_t block = 0; block < 8; ++block) {
        // D rank 3 pulls heads [6, 8) from TP lane 1 of the owning CP rank.
        const auto ops = plan.paged_ops_for(3, block);
        REQUIRE(ops.size() == 4);
        for (std::size_t l = 0; l < 4; ++l) {
            CHECK(ops[l].src_rank == (block % 4) * 2 + 1);
            CHECK(ops[l].dst_rank == 3);
            CHECK(ops[l].op == PdTransferOp{(4 * l + 2) * head, 2 * l * head, 2 * head});
        }
    }
}

TEST_CASE("PdRemapPlan fans out GQA heads from plane-major PP stages to interleaved K/V") {
    ParallelConfig p, d;
    p.pp_size           = 2;
    p.tp_size           = 2;
    p.stage_layers      = {{0, 8}, {8, 16}};
    d.tp_size           = 4;
    const auto endpoint = [](const RankIdentity& rank) {
        const bool prefill = rank.pp.size == 2;
        const std::vector<std::uint32_t> full{3, 7, 11, 15};
        const auto count = full.size() / rank.pp.size;
        const auto first = full.begin() + count * rank.pp.rank;
        const std::vector<std::uint32_t> layers(first, first + count);
        const auto head = prefill ? rank.tp.rank : rank.tp.rank / 2;
        PlanePlacementDesc k{.name               = "k",
                             .logical_layers     = layers,
                             .global_heads       = 2,
                             .head_begin         = head,
                             .head_end           = head + 1,
                             .head_replicated    = !prefill,
                             .row_bytes          = 64,
                             .head_stride_bytes  = 4096,
                             .layer_stride_bytes = prefill ? 4096U : 8192U};
        auto v               = k;
        v.name               = "v";
        v.plane_offset_bytes = prefill ? 8192 : 4096;
        PdEndpointLayout ep;
        ep.tracks = {{.name = "kv", .planes = {k, v}}};
        return ep;
    };
    const auto plan = compile_pd_remap(pd_instance(p, endpoint), pd_instance(d, endpoint));
    for (RankId dr = 0; dr < 4; ++dr) {
        const auto ops = plan.paged_ops_for(dr, 0);
        REQUIRE(ops.size() == 8);
        for (std::size_t i = 0; i < 8; ++i) {
            const auto layer = i / 2, plane = i % 2;
            CHECK(ops[i].src_rank == (layer / 2) * 2 + dr / 2);
            CHECK(ops[i].dst_rank == dr);
            CHECK(ops[i].op == PdTransferOp{(2 * plane + layer % 2) * 4096, i * 4096, 4096});
        }
    }
}

TEST_CASE(
    "PdRemapPlan covers unequal planes and replicated heads exactly once and rejects ABI gaps") {
    using ninfer::DType;
    ParallelConfig config;
    config.tp_size  = 2;
    const auto src  = pd_instance(config, [](const RankIdentity& rank) {
        const auto h = rank.tp.rank * 2;
        const std::vector<std::uint32_t> layers{0, 1, 2, 3};
        PdEndpointLayout ep;
        ep.tracks = {
            {.name   = "kv",
              .planes = {
                 {"data", layers, 4, h, h + 2, false, 1, 64, 4096, 8192, 0, DType::FP8_E4M3FN},
                 {"scale", layers, 4, h, h + 2, false, 1, 4, 256, 512, 32768, DType::FP32},
                 {"index", layers, 1, 0, 1, true, 4, 32, 512, 512, 34816, DType::BF16},
             }}};
        return ep;
    });
    const auto plan = compile_pd_remap(src, src);
    for (RankId dr = 0; dr < 2; ++dr) {
        const auto ops = plan.paged_ops_for(dr, 0);
        std::vector<PdRemapOp> sorted(ops.begin(), ops.end());
        std::ranges::sort(sorted, {}, [](const auto& op) { return op.op.dst_offset; });
        std::size_t next = 0;
        for (const auto& op : sorted) {
            CHECK(op.dst_rank == dr);
            if (next < 34816) CHECK(op.src_rank == dr);
            CHECK(op.op.height == 1);
            CHECK(op.op.src_offset == next);
            CHECK(op.op.dst_offset == next);
            next += op.op.bytes;
        }
        CHECK(next == 36864);
    }

    auto dst = src;
    SUBCASE("same-width dtype mismatch") {
        dst.rank_layouts[0].tracks[0].planes.back().dtype = DType::FP16;
    }
    SUBCASE("missing layer") {
        dst.rank_layouts[0].tracks[0].planes.front().logical_layers.push_back(4);
    }
    SUBCASE("block size mismatch") { dst.block_tokens = 128; }
    SUBCASE("logical ABI mismatch") { dst.logical_abi_hash = {1, 2}; }
    CHECK_THROWS_AS((void)compile_pd_remap(src, dst), std::invalid_argument);
}

TEST_CASE(
    "PD page materialization merges adjacent pages and preserves reversed or repeated sources") {
    const auto instance = pd_instance({}, [](const RankIdentity&) {
        PdEndpointLayout ep;
        ep.tracks = {{.name   = "kv",
                      .planes = {{.name               = "data",
                                  .logical_layers     = {0},
                                  .row_bytes          = 64,
                                  .head_stride_bytes  = 4096,
                                  .layer_stride_bytes = 4096}}}};
        return ep;
    });
    const auto plan     = compile_pd_remap(instance, instance);
    ExportedTrackBlocks dst;
    for (std::uint32_t i = 0; i < 3; ++i) {
        dst.blocks.push_back({StorageTier::Device, 0, 0, i, i * 4096ULL, 4096});
    }

    struct Case {
        std::vector<std::uint32_t> offsets_256;
        std::vector<PdTransferOp> expected;
    };

    for (const auto& c : {
             Case{{0, 16, 32}, {{0, 0, 12288}}},
             Case{{32, 16, 0}, {{8192, 0, 4096}, {4096, 4096, 4096}, {0, 8192, 4096}}},
             Case{{0, 0, 0}, {{0, 0, 4096}, {0, 4096, 4096}, {0, 8192, 4096}}},
         }) {
        PdContextManifest manifest;
        manifest.tracks      = {{0, 3, 3, c.offsets_256, {}}};
        const auto transfers = materialize_pd_transfers(plan, manifest, {&dst, 1}, std::nullopt);
        REQUIRE(transfers.size() == 1);
        CHECK(transfers[0].ops == c.expected);
    }
}

} // namespace

TEST_CASE("Stage 5: Heterogeneous PdRemapPlan (PP2->PP1, TP1->TP2 3-seg 2D gdn_conv, Prefix-Delta, codec)") {
    using namespace ninfer;
    using namespace ninfer::model;
    const Hash128 abi{0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL};
    const Hash128 dabi{0xCAFEBABE12345678ULL, 0x0ULL};

    auto make_endpoint = [&](std::vector<std::uint32_t> full_layers,
                             std::vector<std::uint32_t> gdn_layers,
                             std::uint32_t tp_rank, std::uint32_t tp_size) {
        PdEndpointLayout ep;
        ep.architecture      = "qwen3_5";
        ep.model_id          = "qwen3_6_27b";
        ep.logical_abi_hash  = abi;
        ep.draft_abi_hash    = dabi;
        ep.block_tokens      = 64;
        ep.state_persistence = context::StatePersistence::Durable;

        const std::uint32_t kv_per = 4U / tp_size;
        const std::uint32_t kh_per = 4U / tp_size;
        const std::uint32_t vh_per = 8U / tp_size;

        TrackPdPlacement tk;
        tk.track_id     = 0;
        tk.name         = "main_kv";
        tk.block_tokens = 64;
        const std::size_t head_bytes  = 64ULL * 128ULL * 2ULL; // 64 tok * 128 dim * bf16
        const std::size_t layer_bytes = kv_per * head_bytes;
        const std::size_t plane_bytes = full_layers.size() * layer_bytes;
        for (int pi = 0; pi < 2; ++pi) {
            PlanePlacementDesc pl;
            pl.name               = (pi == 0) ? "k_data" : "v_data";
            pl.logical_layers     = full_layers;
            pl.global_heads       = 4U;
            pl.head_begin         = tp_rank * kv_per;
            pl.head_end           = (tp_rank + 1U) * kv_per;
            pl.tokens_per_row     = 1;
            pl.row_bytes          = 128ULL * 2ULL;
            pl.head_stride_bytes  = head_bytes;
            pl.layer_stride_bytes = layer_bytes;
            pl.plane_offset_bytes = static_cast<std::size_t>(pi) * plane_bytes;
            pl.dtype              = DType::BF16;
            tk.planes.push_back(std::move(pl));
        }
        ep.tracks.push_back(std::move(tk));

        // 3-segment 2D gdn_conv: rows=3, row=[Q(kh_per*64B) | K(kh_per*64B) | V(vh_per*64B)]
        StateFieldPdPlacement conv;
        conv.field_idx          = 0;
        conv.name               = "gdn_conv";
        conv.dtype              = DType::BF16;
        conv.logical_layers     = gdn_layers;
        conv.field_offset_bytes = 0;
        conv.rows_per_layer     = 3;
        const std::size_t q_bytes = kh_per * 64ULL;
        const std::size_t k_bytes = kh_per * 64ULL;
        const std::size_t v_bytes = vh_per * 64ULL;
        conv.row_pitch_bytes    = q_bytes + k_bytes + v_bytes;
        conv.layer_stride_bytes = 3ULL * conv.row_pitch_bytes;
        conv.segments = {
            StateSegmentDesc{"q", 0, 4U, tp_rank * kh_per, (tp_rank + 1U) * kh_per, false, 64ULL},
            StateSegmentDesc{"k", q_bytes, 4U, tp_rank * kh_per, (tp_rank + 1U) * kh_per, false, 64ULL},
            StateSegmentDesc{"v", q_bytes + k_bytes, 8U, tp_rank * vh_per, (tp_rank + 1U) * vh_per, false, 64ULL},
        };
        ep.state_fields.push_back(std::move(conv));
        return ep;
    };

    // Case A: PP2 (layers {0,1} on r0, {2,3} on r1) -> TP2 (all layers {0,1,2,3}, heads split 2-way)!
    ParallelConfig p_cfg;
    p_cfg.pp_size = 2;
    PdInstanceLayout src;
    src.topology         = build_topology(p_cfg);
    src.logical_abi_hash = abi;
    src.draft_abi_hash   = dabi;
    src.block_tokens     = 64;
    src.rank_layouts     = {
        make_endpoint({0, 1}, {0, 1}, 0, 1),
        make_endpoint({2, 3}, {2, 3}, 0, 1),
    };

    ParallelConfig d_cfg;
    d_cfg.tp_size = 2;
    PdInstanceLayout dst;
    dst.topology         = build_topology(d_cfg);
    dst.logical_abi_hash = abi;
    dst.draft_abi_hash   = dabi;
    dst.block_tokens     = 64;
    dst.rank_layouts     = {
        make_endpoint({0, 1, 2, 3}, {0, 1, 2, 3}, 0, 2),
        make_endpoint({0, 1, 2, 3}, {0, 1, 2, 3}, 1, 2),
    };

    // Round-trip binary codec check on PdInstanceLayout
    const auto enc_src = encode_pd_instance_layout(src);
    const auto dec_src = decode_pd_instance_layout(enc_src);
    CHECK(dec_src.logical_abi_hash == src.logical_abi_hash);
    CHECK(dec_src.draft_abi_hash == src.draft_abi_hash);
    CHECK(dec_src.topology.world_size() == src.topology.world_size());
    CHECK(dec_src.rank_layouts == src.rank_layouts);

    const auto plan = compile_pd_remap(src, dst);
    CHECK(plan.dst_ranks.size() == 2U);

    // 3-seg 2D gdn_conv under TP1->TP2 must produce strided 2D ops (height == 3, src_pitch != dst_pitch)!
    bool saw_2d_conv = false;
    for (std::size_t ri = 0; ri < plan.dst_ranks.size(); ++ri) {
        for (const auto& rop : plan.state_ops_for(ri)) {
            if (rop.op.height == 3U && rop.op.src_pitch > rop.op.dst_pitch) {
                saw_2d_conv = true;
            }
        }
    }
    CHECK(saw_2d_conv);

    // Same-TP (PP2 -> PP1/TP1) must collapse 3-seg gdn_conv into 1D contiguous ops (height == 1)!
    ParallelConfig d1_cfg;
    PdInstanceLayout dst1;
    dst1.topology         = build_topology(d1_cfg);
    dst1.logical_abi_hash = abi;
    dst1.draft_abi_hash   = dabi;
    dst1.block_tokens     = 64;
    dst1.rank_layouts     = {make_endpoint({0, 1, 2, 3}, {0, 1, 2, 3}, 0, 1)};
    const auto plan1      = compile_pd_remap(src, dst1);
    REQUIRE(plan1.state_ops_for(0).size() >= 2U);
    for (const auto& rop : plan1.state_ops_for(0)) {
        CHECK(rop.op.height == 1U);
    }

    // Materialize with Prefix-Delta: 3 src blocks (2 published + 1 tail), D already has 2 published ->
    // only block 2 (tail) + terminal StateImage should be transferred!
    PdContextManifest mf;
    mf.prompt_tokens_covered = 137;
    mf.logical_abi_hash      = abi;
    mf.src_kv_cp_size        = 1;
    PdManifestTrackBlocks mt;
    mt.track_id         = 0;
    mt.published_blocks = 2;
    mt.total_blocks     = 3;
    mt.page_offsets_256 = {10U, 20U, 30U};
    mf.tracks.push_back(mt);
    mf.state_byte_offsets = {1024ULL * 1024ULL};

    const auto enc_mf = encode_pd_context_manifest(mf);
    const auto dec_mf = decode_pd_context_manifest(enc_mf);
    CHECK(dec_mf.prompt_tokens_covered == 137U);
    CHECK(dec_mf.tracks.size() == 1U);
    CHECK(dec_mf.tracks[0].page_offsets_256 == mt.page_offsets_256);
    CHECK(dec_mf.state_byte_offsets == mf.state_byte_offsets);

    context::ExportedTrackBlocks dst_tk;
    dst_tk.track_id         = 0;
    dst_tk.published_blocks = 2; // Locally hit blocks 0 & 1!
    dst_tk.blocks           = {
        context::SlotRef{context::StorageTier::Device, 0U, 0U, 0U, 100ULL * 256ULL, 65536ULL},
        context::SlotRef{context::StorageTier::Device, 0U, 0U, 1U, 200ULL * 256ULL, 65536ULL},
        context::SlotRef{context::StorageTier::Device, 0U, 0U, 2U, 300ULL * 256ULL, 65536ULL},
    };
    const auto xfers = materialize_pd_transfers(
        plan, dec_mf, std::span<const context::ExportedTrackBlocks>(&dst_tk, 1),
        context::SlotRef{context::StorageTier::Device, context::kStateTrackId, 1U, 0U,
                         2ULL * 1024ULL * 1024ULL, 65536ULL});
    // Both D ranks pull from both P ranks (PP2 -> TP2 = 4 rank-pairs).
    CHECK(xfers.size() == 4U);
    // Verify none of the KV transfers touch locally cached dst offsets 100*256 or 200*256!
    for (const auto& xf : xfers) {
        for (const auto& op : xf.ops) {
            CHECK(op.dst_offset >= 300ULL * 256ULL);
        }
    }
}

TEST_CASE("PD remap materializes StateImage offsets using source kv_cp rank rather than rank modulo") {
    using namespace ninfer;
    using namespace ninfer::model;
    const Hash128 abi{0x4242ULL, 0x9999ULL};
    auto make_tp_state_ep = [](std::uint32_t tp_rank, std::uint32_t tp_size) {
        PdEndpointLayout ep;
        const std::uint32_t heads_per = 4U / tp_size;
        StateFieldPdPlacement sf;
        sf.field_idx          = 0;
        sf.name               = "gdn_state";
        sf.dtype              = DType::BF16;
        sf.logical_layers     = {0U, 1U};
        sf.field_offset_bytes = 0;
        sf.rows_per_layer     = 1;
        sf.row_pitch_bytes    = heads_per * 256ULL;
        sf.layer_stride_bytes = sf.row_pitch_bytes;
        sf.segments           = {
            StateSegmentDesc{"s", 0, 4U, tp_rank * heads_per, (tp_rank + 1U) * heads_per, false,
                             256ULL},
        };
        ep.state_fields.push_back(std::move(sf));
        return ep;
    };

    // Prefill: TP=4 x PCP=2 x DCP=1 (world=8, kv_cp=2).
    // Ranks 0..3 have pcp=0 (kv_cp=0, tp=0..3); ranks 4..7 have pcp=1 (kv_cp=1, tp=0..3).
    // Note odd ranks 1,3 have kv_cp=0 (rank%2 != kv_cp), even ranks 4,6 have kv_cp=1 (rank%2 != kv_cp).
    ParallelConfig p_cfg;
    p_cfg.tp_size  = 4;
    p_cfg.pcp_size = 2;
    PdInstanceLayout src;
    src.topology         = build_topology(p_cfg);
    src.logical_abi_hash = abi;
    src.block_tokens     = 64;
    src.rank_layouts.resize(src.topology.world_size());
    for (RankId r = 0; r < src.topology.world_size(); ++r) {
        src.rank_layouts[r] = make_tp_state_ep(src.topology.rank(r).tp.rank, 4U);
    }

    constexpr std::uint64_t kCp0Base = 0x100000ULL;
    constexpr std::uint64_t kCp1Base = 0x200000ULL;
    constexpr std::uint64_t kDstBase = 0x500000ULL;
    PdContextManifest mf;
    mf.prompt_tokens_covered = 64;
    mf.logical_abi_hash      = abi;
    mf.src_kv_cp_size        = 2;
    mf.state_byte_offsets    = {kCp0Base, kCp1Base};
    const context::SlotRef dst_state{context::StorageTier::Device, context::kStateTrackId, 1U, 0U,
                                     kDstBase, 4096ULL};

    SUBCASE("TP4 x PCP2 -> TP1 pulls from kv_cp=0 ranks 0..3 including odd ranks 1 and 3") {
        PdInstanceLayout dst;
        dst.topology         = build_topology(ParallelConfig{});
        dst.logical_abi_hash = abi;
        dst.block_tokens     = 64;
        dst.rank_layouts     = {make_tp_state_ep(0U, 1U)};

        const auto plan  = compile_pd_remap(src, dst);
        const auto xfers = materialize_pd_transfers(plan, mf, {}, dst_state);
        REQUIRE(xfers.size() == 4U);
        bool saw_odd_cp0 = false;
        for (const auto& xf : xfers) {
            CHECK(xf.dst_rank == 0U);
            CHECK(src.topology.rank(xf.src_rank).kv_cp.rank == 0U);
            if ((xf.src_rank % 2U) == 1U) saw_odd_cp0 = true;
            REQUIRE_FALSE(xf.ops.empty());
            for (const auto& op : xf.ops) {
                CHECK(op.src_offset >= kCp0Base);
                CHECK(op.src_offset < kCp0Base + 1024ULL);
            }
        }
        CHECK(saw_odd_cp0);
    }

    SUBCASE("TP4 x PCP2 -> TP2 x DCP2 routes kv_cp=0 to kCp0Base and kv_cp=1 to kCp1Base") {
        ParallelConfig d_cfg;
        d_cfg.tp_size  = 2;
        d_cfg.dcp_size = 2;
        PdInstanceLayout dst;
        dst.topology         = build_topology(d_cfg);
        dst.logical_abi_hash = abi;
        dst.block_tokens     = 64;
        dst.rank_layouts     = {make_tp_state_ep(0U, 2U), make_tp_state_ep(1U, 2U)};

        const auto plan  = compile_pd_remap(src, dst);
        const auto xfers = materialize_pd_transfers(plan, mf, {}, dst_state);
        REQUIRE(xfers.size() == 4U);
        bool saw_odd_cp0  = false;
        bool saw_even_cp1 = false;
        for (const auto& xf : xfers) {
            const std::uint32_t expected_cp = src.topology.rank(xf.src_rank).kv_cp.rank;
            CHECK(expected_cp == dst.topology.rank(xf.dst_rank).kv_cp.rank);
            if (expected_cp == 0U && (xf.src_rank % 2U) == 1U) saw_odd_cp0 = true;
            if (expected_cp == 1U && (xf.src_rank % 2U) == 0U) saw_even_cp1 = true;
            const std::uint64_t expected_base = (expected_cp == 0U) ? kCp0Base : kCp1Base;
            REQUIRE_FALSE(xf.ops.empty());
            for (const auto& op : xf.ops) {
                CHECK(op.src_offset >= expected_base);
                CHECK(op.src_offset < expected_base + 1024ULL);
            }
        }
        CHECK(saw_odd_cp0);
        CHECK(saw_even_cp1);
    }
}
