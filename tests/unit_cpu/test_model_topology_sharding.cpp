#include "ninfer/model/contract.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <doctest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::StreamDomain;
using namespace ninfer::model;
using namespace ninfer::context;

TEST_CASE(
    "ExecutionTopology covers single-GPU, PP2 Spark, DP8xEP8, and EP16+DCP with stream isolation") {
    // 1. 2x DGX Spark PP2 across 2 physical nodes.
    {
        ParallelConfig cfg;
        cfg.pp_size        = 2;
        cfg.ranks_per_node = 1;
        cfg.stage_layers   = {{0, 20, LayerPhase::PrefillOnly}, {20, 40, LayerPhase::DecodeOnly}};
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
        cfg.cp_size     = 2;
        cfg.ep_size     = 16;
        const auto topo = build_topology(cfg);
        CHECK(topo.world_size() == 16);
        CHECK(topo.domains.size() == 1);
        CHECK(topo.domains[0].coupled_ep);
        CHECK(topo.replicas[3].ranks == std::vector<RankId>{6, 7});
        CHECK(topo.rank(6).cp == ParallelCoordinate{0, 2});
        CHECK(topo.rank(7).cp == ParallelCoordinate{1, 2});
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
    cfg.stage_layers  = {{0, 2, LayerPhase::Both}, {2, 4, LayerPhase::Both}};
    const auto topo   = build_topology(cfg);

    // Build a realistic 7-rule parameter table spanning Embedding, layer 0, layer 2, MoE, LmHead.
    std::vector<WeightParamSpec> params;
    params.push_back({0,
                      "embed.weight",
                      {1024, 2048},
                      {.kind       = ShardingKind::StageOwned,
                       .axis       = ParallelAxis::VocabTp,
                       .inner_kind = ShardingKind::RowSharded,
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
                       .expert_placement = {0, 0, 0, 1}}}); // EPLB hot-expert skew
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
    CHECK(plan0.assignments[0].ownership == WeightOwnership::Sliced);
    CHECK(plan0.assignments[0].local_shape == std::vector<std::uint64_t>{512, 2048});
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

TEST_CASE("TopologyRemapCompiler precompiles PP4->EP8, TP2->TP4, and CP4->CP1 transfers") {
    // 1. PP4 Prefill (4 stages x 9 layers = 36 layers) -> EP8 Decode (1 stage x 36 layers).
    {
        ParallelConfig p_cfg;
        p_cfg.pp_size      = 4;
        p_cfg.stage_layers = {{0, 9}, {9, 18}, {18, 27}, {27, 36}};
        ParallelConfig d_cfg;
        d_cfg.dp_size      = 8;
        d_cfg.ep_size      = 8;
        d_cfg.stage_layers = {{0, 36}};

        ContextSchema p_raw;
        p_raw.streams = {
            {"mla_kv", StreamKind::PagedHistory, Residency::MustResident,
             Persistence::DurableCheckpoint, 64, 1, 9ULL * 64 * 576, 256},
            {"kda_state", StreamKind::FixedSlot, Residency::MustResident,
             Persistence::DurableCheckpoint, 0, 1, 9ULL * 1024 * 1024, 256},
            {"dflash_hint", StreamKind::WarmHint, Residency::MustResident, Persistence::Discardable,
             0, 1, 1024 * 1024, 256},
        };
        ContextSchema d_raw;
        d_raw.streams = {
            {"mla_kv", StreamKind::PagedHistory, Residency::MustResident,
             Persistence::DurableCheckpoint, 64, 1, 36ULL * 64 * 576, 256},
            {"kda_state", StreamKind::FixedSlot, Residency::MustResident,
             Persistence::DurableCheckpoint, 0, 4, 9ULL * 1024 * 1024, 256},
            {"dflash_hint", StreamKind::WarmHint, Residency::MustResident, Persistence::Discardable,
             0, 1, 1024 * 1024, 256},
        };

        EndpointContextDesc src{build_topology(p_cfg),
                                compile_schema(p_raw),
                                {{0, 0, 36, 1, false}, {1, 0, 36, 1, false}, {2, 0, 0, 1, false}}};
        EndpointContextDesc dst{build_topology(d_cfg),
                                compile_schema(d_raw),
                                {{0, 0, 36, 1, false}, {1, 0, 36, 1, false}, {2, 0, 0, 1, false}}};

        const auto remap = compile_topology_remap(src, dst);
        CHECK(remap.block_tokens() == 64);
        CHECK(remap.paged_cp_period() == 1);

        // Destination rank 5 pulls 4 coalesced 9-layer chunks from PP stages 0, 1, 2, 3.
        const auto kv_slices = remap.paged_slices(5, 0);
        REQUIRE(kv_slices.size() == 4);
        for (std::uint32_t s = 0; s < 4; ++s) {
            CHECK(kv_slices[s].src_rank == s);
            CHECK(kv_slices[s].dst_rank == 5);
            CHECK(kv_slices[s].bytes == 9ULL * 64 * 576);
            CHECK(kv_slices[s].dst_offset == s * 9ULL * 64 * 576);
        }

        // Fixed state maps 1-to-1 from src PP stage s (group 0) to dst group s; WarmHint skipped!
        const auto st_slices = remap.fixed_slices(5);
        REQUIRE(st_slices.size() == 4);
        for (std::uint32_t s = 0; s < 4; ++s) {
            CHECK(st_slices[s].src_rank == s);
            CHECK(st_slices[s].src_group == 0);
            CHECK(st_slices[s].dst_group == s);
            CHECK(st_slices[s].bytes == 9ULL * 1024 * 1024);
        }
    }

    // 2. Heterogeneous CP4 + TP2 -> CP1 + TP4 head resharding + block rotation remap.
    {
        ParallelConfig p_cfg;
        p_cfg.cp_size = 4;
        p_cfg.tp_size = 2;
        ParallelConfig d_cfg;
        d_cfg.cp_size = 1;
        d_cfg.tp_size = 4;

        // 4 layers, 8 global KV heads, 16 KiB per (layer, head).
        ContextSchema p_raw;
        p_raw.streams = {{"kv", StreamKind::PagedHistory, Residency::MustResident,
                          Persistence::DurableCheckpoint, 64, 1, 4ULL * 4 * 16384, 256}};
        ContextSchema d_raw;
        d_raw.streams = {{"kv", StreamKind::PagedHistory, Residency::MustResident,
                          Persistence::DurableCheckpoint, 64, 1, 4ULL * 2 * 16384, 256}};

        EndpointContextDesc src{build_topology(p_cfg), compile_schema(p_raw), {{0, 0, 4, 8, true}}};
        EndpointContextDesc dst{build_topology(d_cfg), compile_schema(d_raw), {{0, 0, 4, 8, true}}};

        const auto remap = compile_topology_remap(src, dst);
        CHECK(remap.paged_cp_period() == 4);

        // dst_rank=3 owns heads [6, 8) (inside src tp=1). For block 6 (6 % 4 == 2), src rank is
        // (cp=2, tp=1) -> rank = 2*2 + 1 = 5.
        const auto slices = remap.paged_slices(3, 6);
        REQUIRE(slices.size() == 4); // 4 layers, each layer copies 2 heads = 32 KiB
        for (std::uint32_t l = 0; l < 4; ++l) {
            CHECK(slices[l].src_rank == 5);
            CHECK(slices[l].dst_rank == 3);
            CHECK(slices[l].src_offset == (l * 4 + 2) * 16384ULL);
            CHECK(slices[l].dst_offset == (l * 2) * 16384ULL);
            CHECK(slices[l].bytes == 2 * 16384ULL);
        }
    }
}

TEST_CASE("ExecutionTopology covers 144-die supernode EP16+DCP and EP48 configs") {
    {
        ParallelConfig cfg;
        cfg.dp_size          = 9;
        cfg.cp_size          = 4;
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

TEST_CASE("TopologyRemapCompiler skips ExactBoundedReplay and rejects ABI mismatches") {
    ParallelConfig cfg;
    cfg.tp_size     = 1;
    const auto topo = build_topology(cfg);

    ContextSchema src_raw;
    src_raw.streams = {
        {"kv", StreamKind::PagedHistory, Residency::MustResident, Persistence::DurableCheckpoint,
         64, 1, 4096, 256},
        {"swa", StreamKind::FixedSlot, Residency::MustResident, Persistence::ExactBoundedReplay, 0,
         1, 8192, 256, 128},
    };
    ContextSchema dst_raw = src_raw;

    EndpointContextDesc src{
        topo, compile_schema(src_raw), {{0, 0, 1, 1, false}, {1, 0, 1, 1, false}}};
    EndpointContextDesc dst{
        topo, compile_schema(dst_raw), {{0, 0, 1, 1, false}, {1, 0, 1, 1, false}}};

    const auto plan = compile_topology_remap(src, dst);
    CHECK(plan.paged_slices(0, 0).size() == 1);
    CHECK(plan.fixed_slices(0).empty());

    dst_raw.streams[0].block_tokens = 128;
    EndpointContextDesc bad_dst{
        topo, compile_schema(dst_raw), {{0, 0, 1, 1, false}, {1, 0, 1, 1, false}}};
    CHECK_THROWS_AS((void)compile_topology_remap(src, bad_dst), std::invalid_argument);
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

TEST_CASE("coalesce_transfer_runs merges contiguous 1D and constant-stride 2D page runs") {
    // 1. Strictly contiguous 1D copies merge into 1 single contiguous run.
    std::vector<TransferCopy> contig;
    for (std::uint32_t i = 0; i < 16; ++i) {
        contig.push_back(TransferCopy{StorageTier::Device, StorageTier::Device, 0, 0, i * 4096ULL,
                                      8192ULL + i * 4096ULL, 4096ULL});
    }
    const auto merged_1d = coalesce_transfer_runs(contig);
    REQUIRE(merged_1d.size() == 1);
    CHECK(merged_1d[0].count == 1);
    CHECK(merged_1d[0].row_bytes == 16 * 4096ULL);
    CHECK(merged_1d[0].src_offset == 0);
    CHECK(merged_1d[0].dst_offset == 8192ULL);

    // 2. 1M-context simulation: 16,384 strided page copies collapse to 1 constant-stride 2D run!
    std::vector<TransferCopy> strided;
    strided.reserve(16384);
    for (std::uint32_t i = 0; i < 16384; ++i) {
        strided.push_back(TransferCopy{StorageTier::Device, StorageTier::Device, 0, 0, i * 65536ULL,
                                       i * 131072ULL, 32768ULL});
    }
    const auto merged_2d = coalesce_transfer_runs(strided);
    REQUIRE(merged_2d.size() == 1);
    CHECK(merged_2d[0].count == 16384);
    CHECK(merged_2d[0].row_bytes == 32768ULL);
    CHECK(merged_2d[0].src_stride == 65536LL);
    CHECK(merged_2d[0].dst_stride == 131072LL);
    CHECK(merged_2d[0].total_bytes() == 16384ULL * 32768ULL);
}

} // namespace
