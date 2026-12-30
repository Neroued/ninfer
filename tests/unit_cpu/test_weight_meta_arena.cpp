#include "common/dflash/pp_relay.h"
#include "common/qwen/vision/media_cache.h"
#include <future>
#include <barrier>
#include "ninfer/distributed/media_transfer.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/execution_arena.h"
#include "common/memory_setup.h"
#include "qwen4/ple/parameters.h"
#include "ninfer/core/memory_planner.h"
#include "ninfer/core/file.h"
#include "ninfer/core/layout.h"
#include "ninfer/core/nf4.h"
#include "ninfer/core/q8_row.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/core/weight_view.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace ninfer;

constexpr models::common::GraphCapturePolicy kSegmentedPolicy{
    .segmented_offload        = true,
    .zero_source_vocab_verify = true,
    .zero_source_ep_mtp_head  = true,
};

TEST_CASE("Tensor view, slice, permute, and MemorySpan validation") {
    alignas(256) std::array<std::byte, 4096> storage{};
    MemorySpan span{storage.data(), storage.size(), MemoryKind::Cpu, -1};

    Tensor t(span, DType::FP32, {4, 8, 2});
    CHECK(t.numel() == 64);
    CHECK(t.bytes() == 256);
    CHECK(t.is_contiguous());
    CHECK(t.memory_span().bytes == 256);

    auto reshaped = t.reshape({8, 8});
    CHECK(reshaped.numel() == 64);
    CHECK(reshaped.is_contiguous());

    auto sliced = reshaped.slice(1, 2, 4);
    CHECK(sliced.ne[0] == 8);
    CHECK(sliced.ne[1] == 4);
    CHECK(sliced.is_contiguous());

    auto transposed = reshaped.permute({1, 0, 2, 3});
    CHECK(!transposed.is_contiguous());
    CHECK_THROWS_AS((void)transposed.view({64}), std::invalid_argument);
    CHECK_THROWS_AS((void)Tensor::metadata(DType::FP4_E2M1, {16}), std::invalid_argument);
    CHECK_THROWS_AS(validate_memory_span({storage.data(), 16, MemoryKind::Device, -1}),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate_memory_span({storage.data(), 16, MemoryKind::Cpu, 0}),
                    std::invalid_argument);
}

TEST_CASE("SizingArena and WorkspaceArena deterministic scopes and disjoint sub-arenas") {
    SizingArena sizing;
    {
        auto s1 = sizing.scope();
        auto t1 = sizing.alloc_tensor(DType::BF16, {16, 128}); // 4096 B
        CHECK(t1.bytes() == 4096);
        {
            auto s2 = sizing.scope();
            auto b2 = sizing.alloc_bytes(1000, 256); // +1000 -> peak 5096
            CHECK(b2.bytes == 1000);
        }
        auto b3 = sizing.alloc_bytes(512, 256); // reuses s2 space -> 4608
        CHECK(b3.bytes == 512);
    }
    const std::size_t peak = sizing.peak_bytes(256);
    CHECK(peak == 5120);

    alignas(256) std::vector<std::byte> backing_vec(peak * 2 + 512);
    auto base_ptr = reinterpret_cast<std::uintptr_t>(backing_vec.data());
    auto aligned_off = (256 - (base_ptr % 256)) % 256;
    MemorySpan backing{backing_vec.data() + aligned_off, peak * 2, MemoryKind::Cpu, -1};

    WorkspaceArena root(backing);
    auto bucket0 = root.sub_arena(peak, 256);
    auto bucket1 = root.sub_arena(peak, 256);
    CHECK(bucket0.backing().data + peak == bucket1.backing().data);

    {
        auto sc = bucket0.scope();
        auto t1 = bucket0.alloc_tensor(DType::BF16, {16, 128});
        CHECK(t1.data == bucket0.backing().data);
        auto b2 = bucket0.alloc_bytes(1000, 256);
        CHECK(b2.data == bucket0.backing().data + 4096);
    }
    CHECK(bucket0.used_bytes() == 0);
    CHECK(bucket0.peak_bytes() == 5096);
    CHECK_THROWS_AS((void)bucket0.alloc_bytes(peak + 1, 256), std::out_of_range);
}

TEST_CASE("FixedAuxPool lays out DevicePageTable, HostPageTable, and named row/global aux slots") {
    context::ContextSchema raw_schema;
    raw_schema.model_id = "test_hybrid";
    raw_schema.paged_tracks.push_back(context::PagedTrackSpec{
        .name = "main_kv",
        .residency = context::TrackResidency::DeviceResident,
        .block_tokens = 16,
        .explicit_record_bytes = 65536,
    });
    raw_schema.paged_tracks.push_back(context::PagedTrackSpec{
        .name = "cold_host_kv",
        .residency = context::TrackResidency::HostDirect,
        .block_tokens = 16,
        .explicit_record_bytes = 65536,
    });
    auto compiled = context::compile_schema(raw_schema);

    FixedAuxPoolSpec spec;
    spec.schema            = compiled;
    spec.max_active_seqs   = 8;
    spec.max_logical_pages = 32;
    spec.row_slots.push_back({"dflash_draft", 300, 256, false});
    spec.row_slots.push_back({"host_scratch", 128, 64, true});
    spec.global_slots.push_back({"sampling_scratch", 1024, 256, false});

    auto plan = plan_fixed_aux_pool(spec);
    CHECK(plan.device_bytes >= 8 * 32 * 4 + 8 * 512 + 1024);
    CHECK(plan.host_bytes >= 8 * 32 * 8 + 8 * 128);
    CHECK(plan.device_page_tables[0].bytes == 8 * 32 * sizeof(context::PageOffset256));
    CHECK(plan.device_page_tables[1].bytes == 0);
    CHECK(plan.host_page_tables[0].bytes == 0);
    CHECK(plan.host_page_tables[1].bytes == 8 * 32 * sizeof(std::uint64_t));

    // Align mock device/host backing buffers to 256B.
    std::vector<std::byte> dev_raw(plan.device_bytes + 256);
    std::vector<std::byte> host_raw(plan.host_bytes + 256);
    auto align256 = [](std::byte* p) {
        const auto a = reinterpret_cast<std::uintptr_t>(p);
        return p + ((256 - (a % 256)) % 256);
    };
    MemorySpan dev_span{align256(dev_raw.data()), plan.device_bytes, MemoryKind::Device, 0};
    MemorySpan host_span{align256(host_raw.data()), plan.host_bytes, MemoryKind::HostPinned, -1};

    FixedAuxPool pool(plan, dev_span, host_span);
    CHECK(pool.has_device_page_table(0));
    CHECK(!pool.has_device_page_table(1));
    CHECK(!pool.has_host_page_table(0));
    CHECK(pool.has_host_page_table(1));

    auto row3_dev = pool.device_page_table_row(0, 3);
    CHECK(row3_dev.bytes == 32 * sizeof(context::PageOffset256));
    CHECK(row3_dev.kind == MemoryKind::Device);

    auto row5_host = pool.host_page_table_row(1, 5);
    CHECK(row5_host.size() == 32);
    row5_host[7] = 0x12345678ULL;
    CHECK(pool.host_page_table(1)[5 * 32 + 7] == 0x12345678ULL);

    auto row2_aux = pool.row_aux_slice("dflash_draft", 2);
    CHECK(row2_aux.bytes == 512); // 300 aligned up to 256 -> 512
    CHECK(pool.global_aux_span("sampling_scratch").bytes == 1024);
    CHECK_THROWS_AS((void)pool.row_aux_slice("dflash_draft", 8), std::out_of_range);
}

namespace {
constexpr std::size_t MiB = std::size_t{1} << 20;
constexpr std::size_t GiB = std::size_t{1} << 30;

DeviceMemorySnapshot memory_snapshot(bool unified = false) {
    return {31 * GiB, 32 * GiB, 56 * GiB, 64 * GiB, unified};
}
} // namespace

TEST_CASE("Memory profiles resolve defaults, media ownership and explicit zero independently") {
    struct Case {
        DeviceMemoryProfile profile;
        bool unified;
        std::size_t device, host, runtime;
        std::uint32_t ppm;
        std::size_t graph;
    };

    const Case cases[] = {
        {DeviceMemoryProfile::dedicated_discrete(), false, 256 * MiB, 4 * GiB, 0, 0, 14 * MiB},
        {DeviceMemoryProfile::wsl2_wddm_discrete(), false, 2 * GiB, 4 * GiB, 0, 0, 14 * MiB},
        {DeviceMemoryProfile::unified_soc(), true, 0, 2 * GiB, 512 * MiB, 11'000, 48 * MiB},
        {DeviceMemoryProfile::unified_soc(128 * GiB), true, 0, 4 * GiB, GiB, 11'000, 48 * MiB},
    };
    const GraphCaptureMemorySpec spec{true, 32, 4, 3, 4, 8};
    for (const auto& c : cases) {
        CAPTURE(c.device);
        const auto& profile = c.profile;
        CHECK(profile.shared_physical_memory == c.unified);
        CHECK(profile.alloc_granularity_bytes == 2 * MiB);
        CHECK(profile.default_device_headroom == c.device);
        CHECK(profile.default_host_headroom == c.host);
        CHECK(profile.runtime_init_reserve_bytes == c.runtime);
        CHECK(profile.zone3_page_table_overhead_ppm == c.ppm);
        CHECK(estimate_graph_driver_reserve(spec, profile.graph_model) == c.graph);
        const auto snapshot = memory_snapshot(c.unified);
        StartupMemoryPlanner planner(snapshot, {}, profile);
        CHECK(planner.report().device_headroom_bytes == (c.unified ? c.host : c.device));
        CHECK(planner.report().host_headroom_bytes == c.host);
        CHECK(planner.report().node_media_cache_bytes == (c.unified ? 0U : 512 * MiB));
        CHECK(planner.report().runtime_init_reserve_bytes == c.runtime);
        MemoryPolicyConfig policy{};
        policy.device_headroom   = 0;
        policy.host_headroom     = 0;
        policy.media_cache_bytes = 0;
        StartupMemoryPlanner disabled(snapshot, policy, profile);
        CHECK(disabled.report().device_headroom_bytes == 0U);
        CHECK(disabled.report().host_headroom_bytes == 0U);
        CHECK(disabled.report().node_media_cache_bytes == 0U);
        policy.media_cache_bytes = 127 * MiB;
        StartupMemoryPlanner owner(snapshot, policy, profile);
        StartupMemoryPlanner other(snapshot, policy, profile, 1, false);
        CHECK(owner.report().node_media_cache_bytes == 127 * MiB);
        CHECK(other.report().node_media_cache_bytes == 0U);
    }
    GraphMemoryModel model{};
    model.exec_base_bytes = MiB;
    CHECK(estimate_graph_driver_reserve(spec, model) == 34 * MiB);
    CHECK(estimate_graph_driver_reserve({}, model) == 0U);
    auto small               = memory_snapshot();
    small.system_total_bytes = small.system_available_bytes = 6 * GiB;
    CHECK(StartupMemoryPlanner(small, {}).report().host_headroom_bytes == 1536 * MiB);
    CHECK_THROWS_AS(StartupMemoryPlanner(small, {}, {}, 0), std::invalid_argument);
    CHECK_THROWS_AS(StartupMemoryPlanner(small, {}, DeviceMemoryProfile::unified_soc()),
                    std::invalid_argument);

    MemoryPolicyConfig conflict{};
    conflict.host_cache_auto   = true;
    conflict.host_cache_budget = GiB;
    CHECK_THROWS_AS(conflict.validate(), std::invalid_argument);
    conflict                     = {};
    conflict.expert_cache_auto   = true;
    conflict.expert_cache_budget = GiB;
    CHECK_THROWS_AS(conflict.validate(), std::invalid_argument);
}

TEST_CASE("Headroom shortfalls warn at initialization and warmup while only owned bytes enforce "
          "the cap") {
    const auto initial = memory_snapshot();
    const auto profile = DeviceMemoryProfile::wsl2_wddm_discrete();
    MemoryPolicyConfig policy{};
    policy.device_memory_budget = 24 * GiB;
    StartupMemoryPlanner planner(initial, policy, profile);
    planner.record_device_alloc(MemoryAllocCategory::Zone1Weights, 10 * GiB);
    auto before = initial;
    before.cuda_free_bytes -= 10 * GiB + 128 * MiB;
    Zone3PlanRequest request{};
    request.pending_backend_staging_device = 64 * MiB;
    request.graph_spec                     = {true, 1, 1};
    const auto plan                        = planner.plan_zone3(before, request);
    CHECK(plan.comm_and_retained_device == 128 * MiB);
    CHECK(plan.graph_driver_reserve_bytes == 2 * MiB);
    CHECK(plan.device_bytes == 14 * GiB - 194 * MiB);
    planner.record_device_alloc(MemoryAllocCategory::Zone2BackendStaging, 64 * MiB);

    for (const auto available : {std::size_t{0}, 300 * MiB}) {
        CAPTURE(available);
        auto final            = initial;
        final.cuda_free_bytes = final.system_available_bytes = available;
        CHECK_NOTHROW(planner.audit_post_init(final));
        const auto& ledger = planner.report();
        CHECK(ledger.post_warmup_reconciled);
        CHECK(ledger.physical_device_growth == static_cast<std::int64_t>(31 * GiB - available));
        CHECK(ledger.process_device_usage == 24 * GiB - 2 * MiB);
        CHECK(ledger.warmup_driver_growth_dev == 0);
        CHECK(ledger.device_headroom_shortfall == 2 * GiB - available);
        CHECK(ledger.host_headroom_shortfall == 4 * GiB - available);
        auto post = final;
        post.cuda_free_bytes += 2 * MiB;
        CHECK_NOTHROW(planner.reconcile_post_warmup(post, final));
        CHECK(ledger.device_headroom_shortfall == 2 * GiB - available);
        CHECK(ledger.host_headroom_shortfall == 4 * GiB - available);
        CHECK(ledger.process_device_usage == 24 * GiB);
        CHECK(ledger.device_budget_overage == 0U);
        post.cuda_free_bytes += 17;
        CHECK_THROWS_AS(planner.reconcile_post_warmup(post, final), std::runtime_error);
        CHECK(ledger.device_budget_overage == 17U);
    }
    CHECK_NOTHROW(planner.audit_post_init(initial));
    CHECK(planner.report().device_budget_overage == 0U);
    CHECK(planner.report().device_headroom_shortfall == 0U);
    CHECK(planner.report().host_headroom_shortfall == 0U);
    planner.record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, 3 * MiB);
    CHECK_THROWS_AS(planner.audit_post_init(initial), std::runtime_error);
    CHECK(planner.report().device_budget_overage == MiB);

    StartupMemoryPlanner automatic(initial, {}, profile);
    const auto arena = automatic.plan_zone3(initial, request);
    CHECK(arena.device_bytes == 29 * GiB - 66 * MiB);
    auto drained            = initial;
    drained.cuda_free_bytes = 0;
    CHECK_NOTHROW(automatic.reconcile_post_warmup(initial, drained));
    CHECK(automatic.report().device_headroom_shortfall == 2 * GiB);
    CHECK(automatic.report().device_budget_overage == 0U);
}

TEST_CASE("A unified pool charges node reserves once, fixed allocations per rank and page tables") {
    auto initial                   = memory_snapshot(true);
    initial.system_available_bytes = 20 * GiB + 128 * MiB;
    initial.cuda_free_bytes        = MiB;
    auto current                   = initial;
    current.system_available_bytes = 16 * GiB;
    auto profile                   = DeviceMemoryProfile::unified_soc();
    StartupMemoryPlanner planner(initial, {}, profile, 2);
    planner.record_device_alloc(MemoryAllocCategory::Zone1Weights, GiB);
    planner.record_host_alloc(MemoryAllocCategory::Zone1Weights, 512 * MiB);
    planner.record_shared_node_host_alloc(GiB);
    Zone3PlanRequest request{};
    request.pending_backend_staging_device = 64 * MiB;
    request.pending_backend_staging_host   = 32 * MiB;
    request.graph_spec                     = {true, 32, 4};
    const auto local                       = planner.propose_zone3(current, request);
    auto peer                              = local;
    peer.device_pool_id ^= 1U;
    peer.host_available += 64 * MiB;
    const std::array ranks{local, peer};
    const auto plan = planner.plan_zone3(ranks, 0);
    CHECK(plan.graph_driver_reserve_bytes == 32 * MiB);
    CHECK(plan.comm_and_retained_device == 64 * MiB);
    // 13,056 MiB of physical space fits two 6,456 MiB arenas plus 1.1% page tables.
    CHECK(plan.device_bytes == 6456 * MiB);
    CHECK(plan.host_bytes == 0U);
    CHECK(planner.report().page_table_overhead_bytes == 74465674U);
    CHECK(solve_node_pool_budgets(ranks)[1].device_bytes == plan.device_bytes);
    auto after = current;
    after.system_available_bytes -= 80 * MiB;
    planner.reconcile_post_warmup(current, after);
    CHECK(planner.report().process_device_usage == GiB + (6456 + 64 + 40) * MiB);
    MemoryPolicyConfig policy{};
    policy.host_cache_budget = GiB;
    StartupMemoryPlanner invalid(initial, policy, profile);
    CHECK_THROWS_AS((void)invalid.plan_zone3(current, request), std::invalid_argument);
}

TEST_CASE(
    "Shared device UUIDs share capacity and redistribute after explicit KV and process limits") {
    const auto initial = memory_snapshot();
    DeviceMemoryProfile profile{};
    profile.device_uuid = "device-a";
    MemoryPolicyConfig policy{};
    policy.device_headroom = GiB;
    StartupMemoryPlanner planner(initial, policy, profile, 4);
    const auto local    = planner.propose_zone3(initial, {});
    profile.device_uuid = "device-b";
    StartupMemoryPlanner other(initial, policy, profile, 4);
    std::array ranks{local, local, local, other.propose_zone3(initial, {})};
    ranks[0].kv_cache_budget   = 16 * GiB;
    ranks[1].device_memory_budget = 4 * GiB;
    ranks[2].device_available -= GiB;
    const auto plans = solve_node_pool_budgets(ranks);
    REQUIRE(plans.size() == 4);
    CHECK(plans[0].device_bytes == 16 * GiB);
    CHECK(plans[1].device_bytes == 4 * GiB);
    CHECK(plans[2].device_bytes == 9 * GiB);
    CHECK(plans[3].device_bytes == 30 * GiB);
    ranks[1].device_memory_budget = 0;
    CHECK(solve_node_pool_budgets(ranks)[1].device_bytes == 6656 * MiB);
    ranks[1].min_zone3_device_bytes = 7 * GiB;
    CHECK_THROWS_AS((void)solve_node_pool_budgets(ranks), std::runtime_error);
    ranks[1].min_zone3_device_bytes = 0;
    ranks[0].kv_cache_budget        = 30 * GiB;
    CHECK_THROWS_AS((void)solve_node_pool_budgets(ranks), std::runtime_error);
}

TEST_CASE(
    "Node host budgets account for shared tables, pending bytes, explicit and automatic caches") {
    const auto initial = memory_snapshot();
    StartupMemoryPlanner planner(initial, {}, {}, 8);
    CHECK(planner.available_node_host(initial.system_available_bytes) == 52736 * MiB);
    CHECK_NOTHROW(planner.validate_shared_node_host_alloc("shared table", 12 * GiB));
    planner.record_shared_node_host_alloc(12 * GiB);
    CHECK(planner.report().tracked_host_total() == 0U);
    CHECK(planner.report().per_rank_host_budget_bytes == 5056 * MiB);
    CHECK_NOTHROW(planner.validate_host_alloc("private", 5056 * MiB));
    CHECK_THROWS_AS(planner.validate_host_alloc("private", 5056 * MiB + 1), std::runtime_error);
    planner.record_host_alloc(MemoryAllocCategory::Zone1Weights, GiB);
    CHECK_THROWS_AS(planner.validate_shared_node_host_alloc("extra table", 32 * GiB),
                    std::runtime_error);
    auto current = initial;
    current.system_available_bytes -= 20 * GiB;
    Zone3PlanRequest request{};
    request.pending_backend_staging_host = 64 * MiB;
    StartupMemoryPlanner peer(initial, {}, {}, 8, false);
    std::array<NodeRankMemoryProposal, 8> ranks{};
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        ranks[i]                   = (i ? peer : planner).propose_zone3(current, request);
        ranks[i].device_pool_id    = i;
        ranks[i].host_cache_budget = 4 * GiB;
    }
    CHECK_THROWS_AS((void)solve_node_pool_budgets(ranks), std::runtime_error);
    for (auto& rank : ranks) {
        rank.host_cache_budget = 0;
        rank.host_cache_auto   = true;
    }
    for (const auto& plan : solve_node_pool_budgets(ranks)) CHECK(plan.host_bytes == 1984 * MiB);
    // Eight producers each keep the full 512 MiB. The remaining 27.5 GiB is
    // split between eight automatic host caches and 50% spare capacity.
    auto producers = ranks;
    for (auto& rank : producers) {
        const auto device    = rank.device_pool_id;
        rank                 = planner.propose_zone3(current, request);
        rank.device_pool_id  = device;
        rank.host_cache_auto = true;
        CHECK(rank.node_media_cache == 512 * MiB);
    }
    for (const auto& plan : solve_node_pool_budgets(producers))
        CHECK(plan.host_bytes == 1760 * MiB);
    ranks[0].host_cache_auto   = false;
    ranks[0].host_cache_budget = 3 * GiB;
    ranks[1].kv_cache_budget   = 512 * MiB;
    const auto plans           = solve_node_pool_budgets(ranks);
    CHECK(plans[0].host_bytes == 3 * GiB);
    CHECK(plans[1].host_bytes == GiB);
    CHECK(plans[2].host_bytes == 2 * GiB);
    ranks[0].host_cache_budget = 31 * GiB - 28 * MiB;
    CHECK(solve_node_pool_budgets(ranks)[1].host_bytes == 0U);
    ranks[1].requires_host_direct = true;
    CHECK_THROWS_AS((void)solve_node_pool_budgets(ranks), std::runtime_error);
}

TEST_CASE("Zone 3 synchronization admits the smallest nonzero producer capacity on every rank") {
    model::ParallelConfig cfg;
    cfg.dp_size = cfg.tp_size = 2;
    cfg.ep_size               = 4;
    const auto topo           = model::build_topology(cfg);
    for (auto limits : {std::array{8192U, 0U, 1024U, 0U}, std::array{0U, 0U, 0U, 0U}}) {
        const auto expected = limits.front() ? 1024U : 0U;
        std::vector<std::vector<std::byte>> messages(limits.size());
        std::barrier rendezvous(static_cast<std::ptrdiff_t>(limits.size()));
        auto exchange = [&](auto, auto, auto rank, std::span<const std::byte> payload, int) {
            messages[rank].assign(payload.begin(), payload.end());
            rendezvous.arrive_and_wait();
            return messages;
        };
        std::vector<std::future<void>> ranks;
        for (unsigned i = 0; i < limits.size(); ++i) {
            ranks.push_back(std::async(std::launch::async, [&, i] {
                std::size_t device = (4 + i) * GiB, host = (7 - i) * GiB;
                models::common::sync_zone3_budgets_across_ranks(exchange, topo, i, device, host,
                                                                limits[i]);
                CHECK(device == 4 * GiB);
                CHECK(host == 4 * GiB);
            }));
        }
        for (auto& rank : ranks) rank.get();
        for (auto limit : limits) CHECK(limit == expected);
    }
}

TEST_CASE(
    "Node proposals use little endian fields and sample only after every local rank is ready") {
    using namespace models::common;
    const NodeRankMemoryProposal proposal{
        .device_pool_id          = 0x0123456789abcdefULL,
        .shared_physical_memory  = true,
        .page_table_overhead_ppm = 11000,
        .device_available        = 17 * GiB,
        .host_available          = 18 * GiB,
        .device_headroom         = 19 * MiB,
        .host_headroom           = 20 * MiB,
        .runtime_init_reserve    = 21 * MiB,
        .node_media_cache        = 22 * MiB,
        .pending_device          = 23 * MiB,
        .pending_host            = 24 * MiB,
        .graph_reserve           = 25 * MiB,
        .measured_growth         = 26 * MiB,
        .tracked_device          = 27 * MiB,
        .tracked_host            = 28 * MiB,
        .shared_node_host        = 29 * MiB,
        .device_memory_budget       = 30 * GiB,
        .kv_cache_budget         = 31 * MiB,
        .min_zone3_device_bytes  = 32 * MiB,
        .host_cache_budget       = 33 * MiB,
        .host_cache_auto         = false,
        .requires_host_direct    = true,
    };
    auto bytes = encode_node_memory_proposal(proposal);
    REQUIRE(bytes.size() == 151U);
    CHECK(bytes.front() == std::byte{0xef});
    CHECK(bytes[7] == std::byte{0x01});
    CHECK(decode_node_memory_proposal(bytes) == proposal);
    bytes.pop_back();
    CHECK_THROWS_AS((void)decode_node_memory_proposal(bytes), std::runtime_error);

    model::ParallelConfig config{};
    config.tp_size         = 4;
    config.rank_localities = {Locality{71}, Locality{3}, Locality{71}, Locality{3}};
    const auto topology    = model::build_topology(config);
    const auto local       = compute_local_node_rank_info(topology, 3);
    CHECK(local.node_ordinal == 1U);
    CHECK(local.local_rank_index == 1U);
    REQUIRE(local.local_ranks_on_node == 2U);
    const auto initial = memory_snapshot();
    StartupMemoryPlanner planner(initial, {}, {}, 2, false);
    bool ready          = false;
    bool sampled        = false;
    const auto exchange = [&](auto group, auto count, auto index,
                              std::span<const std::byte> payload, int) {
        CHECK(count == 2U);
        CHECK(index == 1U);
        std::vector<std::vector<std::byte>> replies(count, {payload.begin(), payload.end()});
        if (group == 0x73000001U) {
            CHECK(payload.size() == 1U);
            CHECK_FALSE(sampled);
            ready = true;
        } else {
            CHECK(group == 0x74000001U);
            CHECK(sampled);
            auto peer            = decode_node_memory_proposal(payload);
            peer.kv_cache_budget = GiB;
            replies[0]           = encode_node_memory_proposal(peer);
        }
        return replies;
    };
    const auto plan = sync_node_pool_budgets(exchange, local, planner, {}, [&] {
        CHECK(ready);
        sampled = true;
        return initial;
    });
    CHECK(plan.device_bytes == 30 * GiB - 256 * MiB);
}

TEST_CASE("memory_setup resolves unified pool capacity, --min-kv-tokens, --max-context auto/explicit, and node rank count") {
    constexpr std::size_t kMiB = std::size_t{1} << 20;

    // Hybrid schema: 64-tok block = 256 KiB KV + 60 MiB StateImage
    context::ContextSchema raw{};
    raw.model_id = "test_hybrid";
    context::PagedTrackSpec kv{};
    kv.name                  = "main_kv";
    kv.block_tokens          = 64U;
    kv.explicit_record_bytes = 256U * 1024U;
    raw.paged_tracks.push_back(kv);
    context::StateImageSpec st{};
    st.name                 = "gdn_state";
    st.explicit_image_bytes = 60U * kMiB;
    raw.state_image         = st;

    const auto compiled_small = context::compile_schema(raw, 1024U * kMiB);
    CHECK(compiled_small.paged_tracks[0].slab_chunks <= 4U); // 256 KiB divides 1 chunk cleanly (0% waste)
    // Non-power-of-two record (e.g. 300 KiB quantized KV+scale): small arena caps slab_chunks <= 4, large allows > 4.
    context::ContextSchema raw_np2 = raw;
    raw_np2.paged_tracks[0].explicit_record_bytes = 300U * 1024U;
    CHECK(context::compile_schema(raw_np2, 1024U * kMiB).paged_tracks[0].slab_chunks <= 4U);
    CHECK(context::compile_schema(raw_np2, 16384U * kMiB).paged_tracks[0].slab_chunks > 4U);

    // 512 MiB Zone 3: 2 state slabs = 120 MiB reserved for 1 active seq -> 392 MiB KV = 1568 blocks = 100,352 tokens
    const std::size_t z3_bytes = 512U * kMiB;
    const auto cap_auto = models::common::resolve_context_capacity_and_validate(
        compiled_small, z3_bytes, 0U, 1U, 32U, /*requested_max_ctx=*/0U, /*model_max_pos=*/262144U,
        /*min_kv_tokens=*/65536U);
    CHECK(cap_auto.max_state_slots_peak == 8U); // 512 / 60
    CHECK(cap_auto.kv_capacity_tokens_peak == (512U * 4U) * 64U); // 131,072 peak
    CHECK(cap_auto.max_physical_context_tokens == (392U * 4U) * 64U); // 100,352
    CHECK(cap_auto.effective_max_context_tokens == 100352U);
    CHECK(cap_auto.max_context_auto_clamped);

    // Explicit --max-context 131072 exceeds single-sequence physical capacity (100,352) -> fail-fast!
    CHECK_THROWS_AS(
        (void)models::common::resolve_context_capacity_and_validate(
            compiled_small, z3_bytes, 0U, 1U, 32U, 131072U, 262144U, 0U),
        std::runtime_error);

    // --min-kv-tokens 120000 exceeds single-sequence usable capacity (100,352) -> fail-fast!
    CHECK_THROWS_AS(
        (void)models::common::resolve_context_capacity_and_validate(
            compiled_small, z3_bytes, 0U, 1U, 32U, 0U, 262144U, 120000U),
        std::runtime_error);

    // Multi-node local rank counting (2 nodes x 4 ranks/node)
    model::ParallelConfig pcfg{};
    pcfg.dp_size        = 2U;
    pcfg.tp_size        = 4U;
    pcfg.ranks_per_node = 4U;
    const auto topo = model::build_topology(pcfg);
    const auto r0 = models::common::compute_local_node_rank_info(topo, 0U);
    const auto r3 = models::common::compute_local_node_rank_info(topo, 3U);
    const auto r4 = models::common::compute_local_node_rank_info(topo, 4U);
    CHECK(r0.local_ranks_on_node == 4U);
    CHECK(r3.local_ranks_on_node == 4U);
    CHECK(r4.local_ranks_on_node == 4U);
}

TEST_CASE("Zone 3 capacity and explicit token promises use complete track slabs") {
    using namespace models::common;

    struct Case {
        std::size_t arena_mib, record_bytes, state_mib;
        std::uint32_t slots, peak, usable, at_batch, rejected, kv_required_mib;
    };

    // 16 full attention layers, 4 KV heads, 64 tokens per page, K and V including scales.
    constexpr Case cases[] = {
        {1024, 2162688, 76, 3, 24576, 20928, 13632, 25600, 1072},     // INT8 G64
        {4096, 2113536, 100, 7, 114688, 108864, 58688, 120000, 4288}, // FP8 G128
    };
    for (const auto& c : cases) {
        CAPTURE(c.record_bytes);
        const auto arena = c.arena_mib * MiB;
        context::ContextSchema raw{};
        raw.paged_tracks.push_back({.name = "main", .explicit_record_bytes = c.record_bytes});
        raw.state_image =
            context::StateImageSpec{.name = "state", .explicit_image_bytes = c.state_mib * MiB};
        const auto schema = context::compile_schema(raw, arena);
        CHECK(schema.paged_tracks.front().slots_per_slab == c.slots);
        CHECK(zone3_bytes_for_blocks(schema, c.rejected / 64U, 1U, 0U) == c.kv_required_mib * MiB);
        CHECK(max_feasible_blocks(arena, schema, 1U, 2U) == c.usable / 64U);
        auto resolve = [&](std::uint32_t requested, std::uint32_t minimum) {
            return resolve_context_capacity_and_validate(schema, arena, 0U, 1U, 32U, requested,
                                                         262144U, minimum);
        };
        const auto cap = resolve(0U, c.usable);
        CHECK(cap.kv_capacity_tokens_peak == c.peak);
        CHECK(cap.kv_capacity_tokens_at_max_batch == c.at_batch);
        CHECK(cap.effective_max_context_tokens == c.usable);
        CHECK(cap.max_context_auto_clamped);
        CHECK(resolve(c.usable, 0U).effective_max_context_tokens == c.usable);
        CHECK_THROWS_AS(resolve(c.usable + 1U, 0U), std::runtime_error);
        CHECK_THROWS_AS(resolve(0U, c.usable + 1U), std::runtime_error);
        CHECK_THROWS_AS(resolve(c.rejected, 0U), std::runtime_error);
        CHECK_THROWS_AS(resolve(0U, c.rejected), std::runtime_error);
    }
}

TEST_CASE("Zone 3 stripes each resident track after applying its logical window") {
    using namespace models::common;
    context::ContextSchema raw{};
    raw.paged_tracks.push_back({.name = "full", .explicit_record_bytes = 2162688U});
    raw.paged_tracks.push_back(
        {.name = "window", .sliding_window_blocks = 5U, .explicit_record_bytes = MiB});
    raw.paged_tracks.push_back({.name                  = "host",
                                .residency             = context::TrackResidency::HostDirect,
                                .explicit_record_bytes = 2U * MiB});
    const auto schema = context::compile_schema(raw, 20U * MiB);
    // Across two ranks, 12 pages take two 8 MiB slabs per rank. The last 5 window
    // pages need up to 3 local slots (two 2 MiB slabs), even on an odd boundary.
    CHECK(zone3_bytes_for_blocks(schema, 12U, 2U, 0U) == 20U * MiB);
    CHECK(zone3_bytes_for_blocks(schema, 13U, 2U, 0U) == 28U * MiB);
    CHECK(zone3_bytes_for_blocks(schema, 12U, 4U, 0U) == 10U * MiB);
    CHECK(zone3_bytes_for_blocks(schema, 13U, 4U, 0U) == 18U * MiB);
    CHECK(max_feasible_blocks(20U * MiB - 1U, schema, 2U, 0U) == 6U);
    const auto cap = resolve_context_capacity_and_validate(schema, 20U * MiB, 64U * MiB, 2U, 1U, 0U,
                                                           4096U, 768U);
    CHECK(cap.kv_capacity_tokens_peak == 768U);
    CHECK(cap.effective_max_context_tokens == 768U);
    CHECK(max_feasible_blocks(22U * MiB, schema, 1U, 0U) == 6U);
}

TEST_CASE("Zone 3 accounts whole multi-slot state slabs and caps tiny-arena state slabs") {
    using namespace models::common;
    constexpr std::size_t MiB = std::size_t{1} << 20;
    context::ContextSchema raw{};
    raw.paged_tracks.push_back({.name = "kv", .explicit_record_bytes = 132096U});
    raw.paged_tracks.push_back({.name = "idx", .explicit_record_bytes = 8192U});
    raw.state_image =
        context::StateImageSpec{.name = "gdn", .explicit_image_bytes = 1073152U};

    // On a 64 MiB arena, state packs 7 slots into one 8 MiB slab. Reserving 1..7 state slots
    // physically allocates one whole 8 MiB slab, and 8 slots requires two 8 MiB slabs.
    const auto large = context::compile_schema(raw, 64U * MiB);
    REQUIRE(large.state_image.has_value());
    CHECK(large.state_image->slab_bytes == 8U * MiB);
    CHECK(large.state_image->slots_per_slab == 7U);
    CHECK(zone3_bytes_for_blocks(large, 0U, 1U, 0U) == 0U);
    CHECK(zone3_bytes_for_blocks(large, 0U, 1U, 1U) == 8U * MiB);
    CHECK(zone3_bytes_for_blocks(large, 0U, 1U, 7U) == 8U * MiB);
    CHECK(zone3_bytes_for_blocks(large, 0U, 1U, 8U) == 16U * MiB);
    const auto large_cap =
        resolve_context_capacity_and_validate(large, 20U * MiB, 0U, 1U, 4U, 0U, 4096U, 0U);
    CHECK(large_cap.max_state_slots_peak == 14U); // floor(20 / 8) * 7

    // On a tiny 16 MiB arena, multi-slot state slabs stay <= arena / 8 (2 MiB) so state + KV + idx
    // all fit with room for active sequences.
    const auto tiny = context::compile_schema(raw, 16U * MiB);
    REQUIRE(tiny.state_image.has_value());
    CHECK(tiny.state_image->slab_bytes == 2U * MiB);
    CHECK(zone3_bytes_for_blocks(tiny, 48U, 1U, kSingleSequenceStateSlabs) <= 16U * MiB);
}

TEST_CASE("Decode buckets cover every requested maximum and sparse verify rounds up") {
    using namespace models::common;
    const std::vector<std::uint32_t> grid{1,  2,  3,  4,  6,  8,  10, 12, 16, 20, 24,  28,  32,
                                          36, 40, 48, 56, 64, 96, 128, 192, 256, 384, 512, 768,
                                          1024};
    for (auto max : {0U, 1U, 4U, 6U, 8U, 16U, 40U, 64U, 256U, 300U, 1024U}) {
        CAPTURE(max);
        auto expected = grid;
        std::erase_if(expected, [&](auto bucket) { return bucket > max; });
        if (max == 300U) expected.push_back(max);
        CHECK(make_fine_graph_buckets(max) == expected);
    }
    CHECK(make_offload_graph_buckets(9) == std::vector<std::uint32_t>{1, 2, 4, 8, 9});
    const DeviceProperties device{};

    struct Case {
        std::uint32_t budget;
        std::vector<std::uint32_t> small, large;
    };

    for (const auto& c : std::vector<Case>{
             {0, {}, {}}, {1, {2}, {2}}, {2, {3}, {3}}, {4, {3, 5}, {5}}, {7, {4, 8}, {8}}}) {
        for (auto bucket : {1U, 4U, 6U, 64U}) {
            CAPTURE(c.budget);
            CAPTURE(bucket);
            const auto& widths = bucket <= 4U ? c.small : c.large;
            CHECK(planned_spec_verify_widths(bucket, c.budget, device) == widths);
            CHECK(select_graph_verify_width(1, bucket, c.budget, device) == 1);
            for (auto req = 2U; req <= c.budget + 1U; ++req) {
                CHECK(select_graph_verify_width(req, bucket, c.budget, device) ==
                      *std::ranges::lower_bound(widths, req));
            }
        }
    }
}

TEST_CASE("Limited executable budgets retain the full grid with eager light heads") {
    using namespace models::common;
    DeviceProperties device{};
    device.max_graph_executables      = 120;
    device.prefer_eager_light_heads   = true;
    device.min_graph_executable_bytes = 4 * MiB;
    model::ModelLoadOptions cfg{};
    const auto topo = model::build_topology(cfg.parallel);
    for (const auto [batch, drafts, graphs] :
         {std::array{64U, 0U, 18U}, std::array{64U, 4U, 54U}, std::array{256U, 4U, 66U}}) {
        cfg.max_batch_size = batch;
        cfg.speculative    = drafts ? model::SpeculativeKind::Mtp : model::SpeculativeKind::None;
        cfg.draft_tokens   = drafts;
        const auto buckets = select_graph_buckets(cfg, topo, 40, device, kSegmentedPolicy);
        CHECK(buckets == make_fine_graph_buckets(batch));
        const GraphCaptureInputs in{cfg, topo, 40, true, buckets, device};
        for (const auto& plan :
             {plan_batched_graphs(in, kSegmentedPolicy), plan_batched_graphs(in, {})}) {
            CHECK(total_planned_graphs(plan.memory) == graphs);
            CHECK(estimate_graph_driver_reserve(plan.memory) ==
                  graphs * device.min_graph_executable_bytes);
        }
    }
    GraphCaptureMemorySpec mixed{true, 100, 1, 1, 1, 1, 4 * MiB};
    CHECK(estimate_graph_driver_reserve(mixed) == 18 * MiB);
}

TEST_CASE("Inline and asynchronous embedding graph costs match the execution paths") {
    using namespace models::common;
    model::ModelLoadOptions cfg{};
    const auto topo = model::build_topology(cfg.parallel);

    struct Case {
        model::NgramPlacement placement;
        std::uint32_t batch, drafts;
        bool eager;
        std::uint32_t heavy, light;
    };
    using enum model::NgramPlacement;
    for (const Case& c : {Case{Host, 8, 0, false, 12, 0}, Case{Host, 16, 7, false, 44, 26},
                          Case{Disk, 8, 0, false, 12, 6}, Case{Host, 65, 0, false, 38, 1},
                          Case{Host, 8, 0, true, 6, 0}, Case{Disk, 16, 7, true, 44, 13}}) {
        cfg.max_batch_size = c.batch;
        cfg.draft_tokens   = c.drafts;
        cfg.speculative = c.drafts ? model::SpeculativeKind::DFlash : model::SpeculativeKind::None;
        DeviceProperties device{};
        device.prefer_eager_light_heads = c.eager;
        const auto buckets              = select_graph_buckets(
            cfg, topo, 40, device, {.ngram_placement = c.placement, .has_ngram_table = true});
        const auto plan =
            plan_batched_graphs({cfg, topo, 40, true, buckets, device, true},
                                {.ngram_placement = c.placement, .has_ngram_table = true});
        CHECK(plan.memory.full_trunk_graphs == c.heavy);
        CHECK(plan.memory.lightweight_head_graphs == c.light);
    }
}

TEST_CASE("Host Verify uses the padded token count and never fuses the decode head") {
    using namespace models::common;
    using enum model::NgramPlacement;
    model::ModelLoadOptions cfg{};
    cfg.speculative = model::SpeculativeKind::DSpark;
    const auto topo = model::build_topology(cfg.parallel);

    struct Case {
        model::NgramPlacement placement;
        std::uint32_t batch, width;
        std::uint32_t heavy, light, depth;
    };

    // Small Host decode captures a body and a fused body. Verify keeps its own proposal
    // and decision. Three segments cover one stack when averaging depth for the driver.
    for (const Case& c :
         {Case{Host, 16, 4, 3, 2, 40}, Case{Host, 13, 5, 5, 2, 24}, Case{Host, 10, 6, 3, 2, 40},
          Case{Host, 11, 6, 5, 2, 24}, Case{Host, 65, 6, 6, 3, 14}, Case{Disk, 16, 4, 6, 3, 14},
          Case{Device, 16, 4, 2, 3, 40}}) {
        CAPTURE(c.batch);
        CAPTURE(c.width);
        CAPTURE(static_cast<int>(c.placement));
        cfg.max_batch_size = c.batch;
        cfg.draft_tokens   = c.width - 1U;
        const std::array buckets{c.batch};
        const auto plan = plan_batched_graphs({cfg, topo, 40U, true, buckets, {}, true},
                                              {.inline_host_verify   = true,
                                               .ngram_placement      = c.placement,
                                               .has_ngram_table      = true,
                                               .ngram_split_segments = 3U});
        CHECK(plan.memory.full_trunk_graphs == c.heavy);
        CHECK(plan.memory.lightweight_head_graphs == c.light);
        CHECK(plan.memory.local_layers == c.depth);
    }
}

TEST_CASE("Coupled Host Verify fits all 13 buckets under the 104 executable limit") {
    using namespace models::common;
    model::ModelLoadOptions cfg{};
    cfg.speculative      = model::SpeculativeKind::DSpark;
    cfg.draft_tokens     = 5U;
    cfg.max_batch_size   = 32U;
    cfg.parallel.dp_size = cfg.parallel.ep_size = 2U;
    DeviceProperties device{};
    device.max_graph_executables      = 104U;
    device.prefer_eager_light_heads   = true;
    device.min_graph_executable_bytes = 4 * MiB;
    const GraphCapturePolicy policy{
        .zero_source_vocab_verify = true,
        .zero_source_vtp_proposal = true,
        .zero_source_ep_proposal  = true,
        .inline_spec_decision     = true,
        .inline_host_verify       = true,
        .ngram_placement          = model::NgramPlacement::Host,
        .has_ngram_table          = true,
        .ngram_split_segments     = 3U,
    };
    // Both EP and VTP need a zero-source proposal, sharing one key when coupled together.
    for (const auto vtp : {2U, 1U}) {
        CAPTURE(vtp);
        cfg.parallel.vocab_tp_size = vtp;
        const auto topo            = model::build_topology(cfg.parallel);
        const auto buckets         = select_graph_buckets(cfg, topo, 40U, device, policy);
        REQUIRE(buckets ==
                std::vector<std::uint32_t>{1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32});
        const auto plan =
            plan_batched_graphs({cfg, topo, 40U, true, buckets, device, true}, policy);
        CHECK(plan.batches.size() == 52U);
        // Seven unified and six split targets each add just one inline-decision variant.
        CHECK(plan.memory.full_trunk_graphs == 51U);
        CHECK(plan.memory.zero_source_trunk_graphs == 26U);
        CHECK(plan.memory.lightweight_head_graphs == 26U);
        CHECK(total_planned_graphs(plan.memory) == 103U);
        CHECK(estimate_graph_driver_reserve(plan.memory) == 103U * 4 * MiB);
    }
}

TEST_CASE("Pipeline Verify charges stage-local table segments and a single decision per stage") {
    using namespace models::common;
    model::ModelLoadOptions cfg{};
    cfg.speculative           = model::SpeculativeKind::DSpark;
    cfg.draft_tokens          = 5U;
    cfg.max_batch_size        = 12U;
    cfg.parallel.pp_size      = 2U;
    cfg.parallel.stage_layers = {{0U, 14U}, {14U, 40U}};
    const auto topo           = model::build_topology(cfg.parallel);
    constexpr std::array buckets{12U};
    GraphCapturePolicy policy{
        .proposal_requires_head    = true,
        .pipeline_unified_decision = true,
        .inline_host_verify        = true,
        .ngram_placement           = model::NgramPlacement::Host,
        .has_ngram_table           = true,
    };
    // The first stage splits Verify before L1. The second stage starts at L14, so it
    // needs no prefix for its table. Only the second stage captures the proposal.
    for (const bool eager : {false, true}) {
        DeviceProperties device{};
        device.prefer_eager_light_heads = eager;
        cfg.rank                        = 0U;
        policy.ngram_split_segments     = 2U;
        const auto prefix =
            plan_batched_graphs({cfg, topo, 14U, false, buckets, device, true}, policy);
        CHECK(prefix.memory.full_trunk_graphs == 3U);
        CHECK(prefix.memory.lightweight_head_graphs == (eager ? 0U : 1U));
        cfg.rank                    = 1U;
        policy.ngram_split_segments = 1U;
        const auto head =
            plan_batched_graphs({cfg, topo, 26U, true, buckets, device, true}, policy);
        CHECK(head.memory.full_trunk_graphs == 2U);
        CHECK(head.memory.lightweight_head_graphs == (eager ? 1U : 3U));
    }
}

TEST_CASE("Automatic arena calibration uses the worst rank, retains the floor and retries once") {
    using namespace models::common;
    model::ModelLoadOptions cfg{};
    const auto single = model::build_topology(cfg.parallel);
    CHECK(calibrated_zone3_bytes(cfg, single, GiB, 128 * MiB, 64 * MiB, false) == GiB);
    const auto reduced = calibrated_zone3_bytes(cfg, single, GiB, 128 * MiB, 64 * MiB + 1, false);
    CHECK(reduced == 894 * MiB);
    CHECK(calibrated_zone3_bytes(cfg, single, reduced, 128 * MiB, 128 * MiB, true) == reduced);
    CHECK_THROWS_AS((void)calibrated_zone3_bytes(cfg, single, GiB, 896 * MiB, 64 * MiB + 1, false),
                    std::runtime_error);
    cfg.parallel.tp_size = 2;
    const auto pair      = model::build_topology(cfg.parallel);
    std::vector<std::byte> peer;
    cfg.endpoint_exchange = [&](auto, auto, auto, std::span<const std::byte> payload, auto) {
        std::vector<std::byte> self(payload.begin(), payload.end());
        if (peer.empty()) peer = self;
        return std::vector{self, peer};
    };
    CHECK(calibrated_zone3_bytes(cfg, pair, GiB, 128 * MiB, 100 * MiB, false) == 860 * MiB);
    cfg.rank = 1;
    CHECK(calibrated_zone3_bytes(cfg, pair, GiB, 128 * MiB, 0, false) == 860 * MiB);
    cfg.memory.kv_cache_budget = GiB;
    CHECK(calibrated_zone3_bytes(cfg, pair, GiB, 128 * MiB, 200 * MiB, false) == GiB);
}

TEST_CASE("Graph plans reserve each reachable batched decode/verify variant before sizing Zone 3") {
    using namespace models::common;
    model::ModelLoadOptions cfg{};
    cfg.speculative  = model::SpeculativeKind::Mtp;
    cfg.draft_tokens = 3U;
    const auto topo  = model::build_topology(cfg.parallel);
    constexpr std::array buckets{1U, 10U};
    const GraphCaptureInputs in{cfg, topo, 64U, true, buckets};
    const auto hybrid   = plan_batched_graphs(in, kSegmentedPolicy);
    const auto resident = plan_batched_graphs(in, {});
    for (const auto* plan : {&hybrid, &resident}) {
        REQUIRE(plan->batches.size() == 5U);
        for (const auto& [bucket, width] :
             std::array{std::pair{1U, 1U}, std::pair{1U, 2U}, std::pair{1U, 4U}, std::pair{10U, 1U},
                        std::pair{10U, 4U}}) {
            CHECK(std::ranges::count_if(plan->batches, [&](const auto& b) {
                      return b.bucket == bucket && b.verify_width == width;
                  }) == 1);
        }
        CHECK(plan->memory.full_trunk_graphs == plan->batches.size());
        CHECK(plan->memory.lightweight_head_graphs == 8U);
    }
    const auto reserve = estimate_graph_driver_reserve(hybrid.memory);
    CHECK(estimate_graph_driver_reserve(resident.memory) == reserve);

    DeviceMemorySnapshot snapshot{};
    snapshot.total_bytes = snapshot.cuda_free_bytes = 32U * 1024U * MiB;
    snapshot.system_total_bytes = snapshot.system_available_bytes = 64U * 1024U * MiB;
    MemoryPolicyConfig policy{};
    policy.device_memory_budget = 1024U * MiB + reserve;
    Zone3PlanRequest request{};
    request.graph_spec = hybrid.memory;
    StartupMemoryPlanner automatic(snapshot, policy);
    CHECK(automatic.plan_zone3(snapshot, request).device_bytes == 1024U * MiB);
    policy.kv_cache_budget = 1024U * MiB;
    StartupMemoryPlanner fixed(snapshot, policy);
    CHECK(fixed.plan_zone3(snapshot, request).device_bytes == policy.kv_cache_budget);
    auto after = snapshot;
    after.cuda_free_bytes -= reserve + 1U;
    CHECK_THROWS_AS(fixed.reconcile_post_warmup(snapshot, after), std::runtime_error);
    CHECK(fixed.report().device_budget_overage == 1U);
    --policy.device_memory_budget;
    StartupMemoryPlanner shortfall(snapshot, policy);
    CHECK_THROWS_AS((void)shortfall.plan_zone3(snapshot, request), std::runtime_error);
}

TEST_CASE("Graph plans distinguish padded drafts, fixed-address PLE bodies and segmented offload") {
    using namespace models::common;
    model::ModelLoadOptions cfg{};
    const auto topo = model::build_topology(cfg.parallel);
    constexpr std::array buckets{1U};
    const GraphCaptureInputs in{cfg, topo, 32U, true, buckets};
    cfg.speculative  = model::SpeculativeKind::DFlash;
    cfg.draft_tokens = 3U;
    CHECK(plan_batched_graphs(in, kSegmentedPolicy).memory.full_trunk_graphs == 3U);
    auto table_input             = in;
    table_input.owns_ngram_table = true;
    const auto disk              = plan_batched_graphs(
        table_input, {.ngram_placement = model::NgramPlacement::Disk, .has_ngram_table = true});
    REQUIRE(disk.batches.size() == 3U);
    CHECK(std::ranges::count_if(disk.batches, [](const auto& b) { return b.verify_width == 4U; }) ==
          1);
    CHECK(disk.memory.full_trunk_graphs == 6U);
    CHECK(disk.memory.lightweight_head_graphs == 5U);
    const auto host = plan_batched_graphs(
        table_input, {.ngram_placement = model::NgramPlacement::Host, .has_ngram_table = true});
    CHECK(host.memory.full_trunk_graphs == 6U);
    CHECK(host.memory.lightweight_head_graphs == 4U);
    CHECK(host.batches.size() == 3U);

    cfg.memory.expert_cache_auto = true;
    cfg.speculative              = model::SpeculativeKind::Mtp;
    const auto offload           = plan_batched_graphs(in, kSegmentedPolicy);
    CHECK(offload.memory.segmented_layer_graphs == 96U);
    CHECK(offload.memory.lightweight_head_graphs == 3U); // eager offloaded MTP proposal
    CHECK(plan_batched_graphs(in, {}).batches.empty());
    cfg.enable_graph = false;
    CHECK(estimate_graph_driver_reserve(plan_batched_graphs(in, kSegmentedPolicy).memory) == 0U);
}

TEST_CASE("Non-table pipeline ranks publish the agreed ngram placement") {
    namespace q4 = models::qwen4;
    model::ModelLoadOptions cfg;
    cfg.parallel.pp_size = 2;
    cfg.rank = 1;
    const auto topo = model::build_topology(cfg.parallel);
    q4::TextConfig text;
    text.num_hidden_layers = 2;
    text.ple.emplace().layer = 0;
    using Placement = q4::ple::ResolvedPlacement;
    for (auto owner : {Placement::Host, Placement::Disk}) {
        const auto agreed = q4::ple::sync_ple_placement_across_stage(
            [owner](auto, auto, auto, std::span<const std::byte> local, auto) {
                CHECK(local.front() == std::byte{0});
                return std::vector<std::vector<std::byte>>{{static_cast<std::byte>(owner)}, {local.front()}};
            }, topo, cfg.rank, text, Placement::Device);
        cfg.ngram_placement = static_cast<model::NgramPlacement>(agreed);
        model::ModelRuntimeDescriptor desc;
        desc.bind_ngram(2, cfg.ngram_placement);
        CHECK(desc.ngram_placement_name == (owner == Placement::Host ? "host" : "disk"));
    }
}

TEST_CASE("Graph reservations follow replica domains and pipeline stage ownership") {
    using namespace models::common;
    constexpr std::array buckets{1U};
    model::ModelLoadOptions cfg{};
    cfg.speculative        = model::SpeculativeKind::Mtp;
    cfg.draft_tokens       = 1U;
    cfg.max_context_tokens = 300U;
    cfg.max_batch_size     = 1U;
    cfg.parallel.tp_size   = 2U;
    const auto tp          = model::build_topology(cfg.parallel);
    const auto local       = plan_batched_graphs({cfg, tp, 32U, true, buckets}, kSegmentedPolicy);
    CHECK(local.memory.zero_source_trunk_graphs == 0U);
    CHECK(local.memory.full_trunk_graphs == 2U);

    cfg.parallel         = {};
    cfg.parallel.dp_size = cfg.parallel.ep_size = cfg.parallel.vocab_tp_size = 2U;
    const auto coupled = model::build_topology(cfg.parallel);
    const auto dp      = plan_batched_graphs({cfg, coupled, 32U, true, buckets}, kSegmentedPolicy);
    CHECK(dp.memory.full_trunk_graphs == 2U);
    CHECK(dp.memory.zero_source_trunk_graphs == 2U);
    CHECK(dp.memory.lightweight_head_graphs == 6U);
    cfg.parallel.vocab_tp_size = 1;
    const auto ep_only         = model::build_topology(cfg.parallel);
    const GraphCaptureInputs ep_input{cfg, ep_only, 32U, true, buckets};
    CHECK(plan_batched_graphs(ep_input, kSegmentedPolicy).memory.lightweight_head_graphs == 5U);
    CHECK(plan_batched_graphs(ep_input, {}).memory.lightweight_head_graphs == 4U);

    // Coupled DP+VTP block speculative reserves the ZeroSource proposal head graph only when
    // zero_source_vtp_proposal is set; DP+EP without coupled VTP never reserves it.
    auto dflash_cfg        = cfg;
    dflash_cfg.speculative = model::SpeculativeKind::DFlash;
    auto df_policy         = kSegmentedPolicy;
    df_policy.zero_source_vtp_proposal = true;
    const auto df_vtp_on  = plan_batched_graphs({dflash_cfg, coupled, 32U, true, buckets}, df_policy);
    const auto df_vtp_off =
        plan_batched_graphs({dflash_cfg, coupled, 32U, true, buckets}, kSegmentedPolicy);
    CHECK(df_vtp_on.memory.lightweight_head_graphs == df_vtp_off.memory.lightweight_head_graphs + 1U);
    const auto df_ep_only = plan_batched_graphs({dflash_cfg, ep_only, 32U, true, buckets}, df_policy);
    const auto df_ep_off =
        plan_batched_graphs({dflash_cfg, ep_only, 32U, true, buckets}, kSegmentedPolicy);
    CHECK(df_ep_only.memory.lightweight_head_graphs == df_ep_off.memory.lightweight_head_graphs);

    cfg.parallel         = {};
    cfg.parallel.pp_size = 2U;
    const auto pipeline  = model::build_topology(cfg.parallel);
    const auto prefix    = plan_batched_graphs(
        {cfg, pipeline, 16U, false, buckets, {}, true},
        {.ngram_placement = model::NgramPlacement::Disk, .has_ngram_table = true});
    cfg.rank             = 1U;
    const auto head      = plan_batched_graphs(
        {cfg, pipeline, 16U, true, buckets},
        {.ngram_placement = model::NgramPlacement::Disk, .has_ngram_table = true});
    CHECK(prefix.batches.size() == head.batches.size());
    CHECK(prefix.memory.full_trunk_graphs == 4U);
    CHECK(head.memory.full_trunk_graphs == 2U);
    CHECK(prefix.memory.lightweight_head_graphs == 2U); // anchor and one fold
    CHECK(head.memory.lightweight_head_graphs == 4U);
    CHECK(std::ranges::count_if(dp.batches, [](const auto& b) { return b.zero_source; }) == 2);
}

TEST_CASE("Graph budgets merge buckets consistently across ranks") {
    using namespace models::common;
    model::ModelLoadOptions cfg{};
    cfg.max_batch_size = 64U;
    cfg.speculative    = model::SpeculativeKind::Mtp;
    cfg.draft_tokens   = 3U;
    const auto single  = model::build_topology(cfg.parallel);
    const auto fine    = make_fine_graph_buckets(64U);
    DeviceProperties device{};
    struct Case {
        std::uint32_t limit;
        std::vector<std::uint32_t> buckets;
        std::uint32_t graphs;
    };
    // Decode uses two graphs, each verification width adds three.
    for (const auto& c : std::vector<Case>{
             {0, fine, 102},
             {90, fine, 90},
             {50, {1, 2, 4, 8, 12, 16, 24, 32, 48, 64}, 50},
             {32, {1, 4, 8, 16, 32, 64}, 30},
             {10, {1, 64}, 10},
         }) {
        CAPTURE(c.limit);
        device.max_graph_executables = c.limit;
        const auto buckets = select_graph_buckets(cfg, single, 40U, device, kSegmentedPolicy);
        const auto plan =
            plan_batched_graphs({cfg, single, 40U, true, buckets, device}, kSegmentedPolicy);
        CHECK(buckets == c.buckets);
        CHECK(total_planned_graphs(plan.memory) == c.graphs);
    }
    cfg.enable_graph = false;
    CHECK(select_graph_buckets(cfg, single, 40U, device, kSegmentedPolicy) == fine);
    cfg.enable_graph = true;

    device.max_graph_executables = 80U;
    // PP stages must deterministically select identical decode buckets despite differing lm_head ownership.
    model::ModelLoadOptions pp_cfg = cfg;
    pp_cfg.parallel.pp_size        = 2U;
    const auto pp_topo             = model::build_topology(pp_cfg.parallel);
    pp_cfg.rank                    = 0U;
    const auto stage0_buckets =
        select_graph_buckets(pp_cfg, pp_topo, 20U, device, kSegmentedPolicy);
    pp_cfg.rank                    = 1U;
    const auto stage1_buckets =
        select_graph_buckets(pp_cfg, pp_topo, 20U, device, kSegmentedPolicy);
    CHECK(stage0_buckets == stage1_buckets);
    const auto stage1_plan =
        plan_batched_graphs({pp_cfg, pp_topo, 20U, true, stage1_buckets, device}, kSegmentedPolicy);
    CHECK(total_planned_graphs(stage1_plan.memory) == 78U);

    // Budget fits the fine grid on the head stage alone, but not with a disk table.
    device.max_graph_executables = 115U;
    const GraphCapturePolicy disk{.ngram_placement = model::NgramPlacement::Disk,
                                  .has_ngram_table = true};
    for (auto rank : {0U, 1U}) {
        pp_cfg.rank = rank;
        CHECK(select_graph_buckets(pp_cfg, pp_topo, 20U, device, {}) == fine);
        CHECK(select_graph_buckets(pp_cfg, pp_topo, 20U, device, disk) ==
              std::vector<std::uint32_t>{1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64});
    }

    // Segmented capture must also agree when the two pipeline stages have different depths.
    device.max_graph_executables    = 100U;
    pp_cfg.parallel.stage_layers    = {{0, 5}, {5, 13}};
    pp_cfg.memory.expert_cache_auto = true;
    const auto uneven = model::build_topology(pp_cfg.parallel);
    for (auto rank : {0U, 1U}) {
        pp_cfg.rank = rank;
        const auto layers = pp_cfg.parallel.stage_layers[rank].size();
        CHECK(select_graph_buckets(pp_cfg, uneven, layers, {}, kSegmentedPolicy) ==
              make_offload_graph_buckets(64U));
        const auto buckets = select_graph_buckets(pp_cfg, uneven, layers, device, kSegmentedPolicy);
        CHECK(buckets == std::vector<std::uint32_t>{1, 8, 16, 32, 64});
    }
}

TEST_CASE("Vision preparation enforces host budgets and preserves snapshots across remote replay") {
    using namespace models::qwen::vision;
    const auto tokenizer = std::make_shared<text::Tokenizer>(
        text::TokenizerResources{R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":"a"},"behavior":"Isolated"},
            {"type":"Split","pattern":{"Regex":"b"},"behavior":"Isolated"},
            {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
        "added_tokens":[{"id":1,"content":"<|image_pad|>","special":true,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false}]})",
                                 "{}"});
    constexpr auto png = "data:image/"
                         "png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+"
                         "A8AAQUBAScY42YAAAAASUVORK5CYII=";
    const VisionConfig config;
    const VisionPreprocessorOptions options;
    const auto ref   = preprocess_image_bytes(decode_media_uri(png), config, options);
    const auto bytes = decode_media_uri(png).size();
    REQUIRE(bytes > 0);
    MediaMetaCache cache;
    const std::array inputs{model::MediaInput{"image", png},
                            model::MediaInput{"image", "data:;base64,!"}};
    const model::MultimodalExpandInput request{"aa<|image_pad|><|image_pad|>", inputs};
    const auto pads = locate_media(request);
    auto prepare    = [&] {
        return prepare_media_prompt(request, pads, *tokenizer, cache, config, options,
                                       hash_vision_options(config, options), 0);
    };
    media::VisionHostBudget budget(bytes);
    for (auto kind :
         {RequestErrorKind::ContextLengthExceeded, RequestErrorKind::MediaBudgetExceeded}) {
        CAPTURE(static_cast<int>(kind));
        media::VisionPreparation prep(budget, ref.feature_count + 1, {});
        if (kind == RequestErrorKind::MediaBudgetExceeded) prep.lease->charge(1);
        try {
            (void)prepare();
            FAIL("expected the first image to exhaust the budget");
        } catch (const RequestError& e) { CHECK(e.kind() == kind); }
    }
    std::shared_ptr<void> guard;
    {
        media::VisionPreparation prep(budget, 0, {});
        prep.lease->charge(bytes);
        guard = prep.bind({});
    }
    auto request_over_cap = std::async(std::launch::async, [&] {
        media::VisionPreparation prep(budget, 0, {});
        try {
            prep.lease->charge(1);
            return false;
        } catch (const RequestError& e) {
            return e.kind() == RequestErrorKind::MediaBudgetExceeded;
        }
    });
    CHECK(request_over_cap.get());
    guard.reset();
    {
        media::VisionHostBudget::Lease again(budget);
        CHECK_NOTHROW(again.charge(bytes));
    }

    VisionItemStore store;
    VisionPreprocessor processor(config, options, 16, tokenizer, store, 0, 0, "test");
    std::vector<model::MediaInput> images(30, inputs.front());
    std::string rendered;
    for (std::size_t i = 0; i < images.size(); ++i) rendered += "<|image_pad|>";
    model::MultimodalExpandInput in{rendered, images};
    const auto count  = images.size() * ref.feature_count;
    const auto coords = 3 * count * sizeof(std::int32_t);
    media::VisionHostBudget shared(bytes + 2 * coords);
    auto expand = [&](bool count_only) {
        media::VisionPreparation prep(shared, count, {}, count_only);
        in.count_only = count_only;
        return processor.expand(in);
    };
    const auto counted = expand(true);
    CHECK(counted.expanded_tokens.size() == count);
    CHECK_FALSE(counted.host_guard);
    CHECK(store.size() == 0U);
    CHECK(shared.used_bytes() == 0U);
    auto first  = expand(false);
    auto second = expand(false);
    CHECK(first.expanded_tokens == counted.expanded_tokens);
    CHECK(shared.used_bytes() == bytes + 2 * coords);
    REQUIRE(first.slices.size() == images.size());
    const auto slice = first.slices[0];
    CHECK_FALSE(processor.is_slice_ready(slice, 0, slice.token_count));
    auto entry = store.find(slice.media_handle);
    REQUIRE(entry);
    std::weak_ptr<const PreparedVisionItem> staged;
    for (int replay = 0; replay < 2; ++replay) {
        processor.materialize_slices({&slice, 1}, [] { return false; });
        CHECK(processor.is_slice_ready(slice, 0, slice.token_count));
        auto unit = entry->materialize_unit(0);
        CHECK(unit->patches_bf16 == ref.patches_bf16);
        staged = unit;
        unit.reset();
        processor.release_slices({&slice, 1});
        CHECK(staged.expired());
    }
    entry.reset();
    first.host_guard.reset();
    CHECK(shared.used_bytes() == bytes + coords);
    second.host_guard.reset();
    CHECK(shared.used_bytes() == 0U);
    CHECK(store.size() == 0U);

    // A suffix strictly beyond the last image can reconstruct even the MTP predecessor.
    using namespace std::chrono_literals;
    in.export_media = true;
    rendered += "aaaaaaaa";
    in.rendered_prompt = rendered;
    auto expanded      = processor.expand(in);
    REQUIRE(expanded.registration);
    VisionItemStore worker;
    std::array<std::byte, 256> backing{};
    models::vision::VisionOutputPool pool({2, 64, 1}, {backing.data(), backing.size()});
    VisionPreprocessor remote(config, options, 16, tokenizer, worker, 0, 0, "test", &pool);
    distributed::MediaTransferHub hub("127.0.0.1", 2);
    distributed::MediaTransferClient client("127.0.0.1", hub.port(), 1, remote, 0, 3000);
    hub.wait_connected(3s);
    auto prepare_first = [&] {
        auto ready  = std::make_shared<std::promise<std::string>>();
        auto future = ready->get_future();
        hub.prepare(1, 7, expanded.registration, {0, slice.token_count, slice.token_count},
                    [ready](auto error) { ready->set_value(std::move(error)); });
        REQUIRE(future.wait_for(3s) == std::future_status::ready);
        REQUIRE(future.get().empty());
    };
    auto until = [](auto predicate) {
        const auto limit = std::chrono::steady_clock::now() + 3s;
        while (!predicate() && std::chrono::steady_clock::now() < limit) std::this_thread::yield();
        REQUIRE(predicate());
    };
    prepare_first();
    const auto h     = expanded.mrope.host_positions_handle;
    const auto local = store.find(h);
    REQUIRE(local);
    REQUIRE(worker.find(h));
    CHECK(worker.find(h)->mrope_positions == local->mrope_positions);
    CHECK(expanded.mrope.t_delta == expanded.mrope.h_delta);
    CHECK(expanded.mrope.t_delta == expanded.mrope.w_delta);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (auto p = count; p < expanded.expanded_tokens.size(); ++p)
            CHECK(local->mrope_positions[axis * expanded.expanded_tokens.size() + p] ==
                  static_cast<int>(p) + expanded.mrope.t_delta);
    }
    const auto handle = expanded.slices.front().media_handle;
    REQUIRE(worker.find(handle));
    CHECK(worker.find(handle)->ready(0));
    CHECK_FALSE(store.find(handle)->ready(0));
    CHECK_FALSE(worker.find(expanded.slices.back().media_handle)->ready(0));
    CHECK(worker.find(handle)->materialize_unit(0)->patches_bf16 == ref.patches_bf16);
    hub.release_decoded(1, 7);
    until([&] { return !worker.find(handle)->ready(0); });
    CHECK(worker.find(h)->mrope_positions == local->mrope_positions);
    CHECK(client.stats().referenced_blobs == 1);
    // A resident encoder fragment can satisfy replay without a host decode.
    REQUIRE(pool.store(expanded.slices.front().unit_key(), slice.token_count, slice.token_count,
                       [](auto, auto, auto) {}));
    prepare_first();
    CHECK_FALSE(worker.find(handle)->ready(0));
    pool.reset_all();
    prepare_first();
    CHECK(worker.find(handle)->ready(0));
    CHECK(hub.stats(1).payload_bytes == bytes);
    CHECK(hub.stats(1).registrations == 1);
    hub.drop(1, 7);
    until([&] { return client.stats().requests == 0; });
    CHECK(client.stats().referenced_blobs == 0);
    CHECK(client.stats().cold_bytes == 0);
    CHECK(worker.size() == 0U);

    // Reordered media placeholders (e.g. [1, 0] tool images and video+image mix) must register
    // on remote DP workers with identical M-RoPE positions, while malformed registrations reject.
    {
        constexpr auto png_a =
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAA4CAIAAABhUg/jAAAAMUlEQVR4nO3MMQ0"
            "AAAgDsIlABP5VIAsHXJxNejfT9S5SqVQqlUqlUqlUKpVKpVLpbQELCzjbg/qKGAAAAABJRU5ErkJggg==";
        constexpr auto png_b =
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADgAAAAcCAIAAAC72etpAAAANklEQVR4nO3OAQk"
            "AMAgAMEMYzP48zEsIKgwWYJH1TojxgaioqKioqKioqOgBoqLbiYpuJ9rtAx7aqGo3N4clAAAAAElFTkSuQmCC";
        const std::array reordered_media{model::MediaInput{"image", png_a},
                                         model::MediaInput{"image", png_b}};
        constexpr std::string_view reordered_prompt = "a<|image_pad|>aa<|image_pad|>a";
        const std::array reordered_pads{
            MediaPlaceholder{1U, 14U, 1U, false},
            MediaPlaceholder{16U, 29U, 0U, false},
        };
        model::MultimodalExpandInput reordered_in{reordered_prompt, reordered_media};
        reordered_in.placeholders = reordered_pads;
        reordered_in.export_media = true;
        auto local_reordered      = processor.expand(reordered_in);
        REQUIRE(local_reordered.registration);
        REQUIRE(local_reordered.registration->items.size() == 2U);
        REQUIRE(local_reordered.registration->slices.size() == 2U);
        // Verify slices are in prompt order [1, 0] while items stay in input order [0, 1].
        CHECK(local_reordered.registration->slices[0].media_handle ==
              local_reordered.registration->items[1].media_handle);
        CHECK(local_reordered.registration->slices[1].media_handle ==
              local_reordered.registration->items[0].media_handle);
        CHECK(local_reordered.registration->slices[0].grid_h !=
              local_reordered.registration->slices[1].grid_h);

        auto remote_guard = remote.register_remote(*local_reordered.registration);
        REQUIRE(remote_guard);
        const auto mrope_h = local_reordered.mrope.host_positions_handle;
        REQUIRE(store.find(mrope_h));
        REQUIRE(worker.find(mrope_h));
        CHECK(worker.find(mrope_h)->mrope_positions == store.find(mrope_h)->mrope_positions);
        remote_guard.reset();
        CHECK(worker.size() == 0U);

        // Synthetic reordered [video(2 frames), image] registration where items = [image, video].
        model::VisionRegistration mixed = *local_reordered.registration;
        const auto img_h                = mixed.items[0].media_handle;
        const auto vid_h                = mixed.items[1].media_handle;
        const auto merge                = static_cast<std::uint32_t>(config.spatial_merge_size);
        const std::uint32_t gh = 2U * merge, gw = 4U * merge;
        const std::uint32_t frame_tokens = (gh / merge) * (gw / merge);
        mixed.items[1].video = std::make_shared<const model::RemoteMediaDescriptor::Video>(
            media::decode::VideoInfo{}, std::vector<double>{0.0, 1.0});
        mixed.slices = {
            {vid_h, {}, 0U, 1U, frame_tokens, 1U, gh, gw},
            {vid_h, {}, 1U, 1U + frame_tokens + 1U, frame_tokens, 1U, gh, gw},
            {img_h, {}, 0U, 1U + 2U * frame_tokens + 2U, frame_tokens, 1U, gw, gh},
        };
        mixed.seq_len     = 1U + 3U * frame_tokens + 4U;
        auto mixed_guard  = remote.register_remote(mixed);
        REQUIRE(mixed_guard);
        REQUIRE(worker.find(mixed.mrope_handle));
        CHECK(worker.find(mixed.mrope_handle)->mrope_positions.size() ==
              static_cast<std::size_t>(mixed.seq_len) * 3U);
        mixed_guard.reset();

        // Negative cases table.
        {
            auto bad = mixed;
            bad.mrope_handle = 0U;
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            bad.items[1].media_handle = bad.items[0].media_handle;
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            bad.slices.erase(bad.slices.begin() + 1); // missing video temporal_index 1
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            std::swap(bad.slices[0].temporal_index, bad.slices[1].temporal_index);
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            bad.slices[1].grid_h += merge; // mismatched video frame spatial grid
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            bad.slices.push_back({999999ULL, {}, 0U, mixed.seq_len - 1U, 1U, 1U, merge, merge});
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        CHECK(worker.size() == 0U);
    }
}

TEST_CASE("L0 q8_row: SIMD Q8_G32_FP16 decode matches IEEE-754 RNE and rejects non-finite scales") {
    auto fp16_to_f32_ref = [](std::uint16_t bits) -> float {
        const std::uint32_t sign = (std::uint32_t{bits} >> 15) & 1U;
        const std::uint32_t exp  = (std::uint32_t{bits} >> 10) & 0x1fU;
        const std::uint32_t frac = std::uint32_t{bits} & 0x3ffU;
        if (exp == 0U) {
            if (frac == 0U) { return std::bit_cast<float>(sign << 31); }
            const float mag = std::ldexp(static_cast<float>(frac), -24);
            return sign ? -mag : mag;
        }
        return std::bit_cast<float>((sign << 31) | ((exp + 112U) << 23) | (frac << 13));
    };
    auto f32_to_bf16_rne_ref = [](float v) -> std::uint16_t {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
        return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    };

    const std::array<std::uint16_t, 8> test_scales{
        0x3c00U, // +1.0
        0xbc00U, // -1.0
        0x0000U, // +0.0
        0x8000U, // -0.0
        0x0001U, // smallest subnormal
        0x03ffU, // largest subnormal
        0x3555U, // ~1/3 (exercises RNE ties)
        0x5b80U, // large normal
    };

    for (const std::size_t width : {std::size_t{32}, std::size_t{64}, std::size_t{128}, std::size_t{256}}) {
        const std::size_t groups = width / 32U;
        std::vector<std::byte> encoded(width + groups * 2U);
        std::vector<std::byte> split_scales(groups * 2U);
        std::vector<std::uint16_t> expected(width);

        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint16_t sw = test_scales[g % test_scales.size()];
            std::memcpy(encoded.data() + width + g * 2U, &sw, 2U);
            std::memcpy(split_scales.data() + g * 2U, &sw, 2U);
            const float sf = fp16_to_f32_ref(sw);
            for (std::size_t j = 0; j < 32U; ++j) {
                const auto code = static_cast<std::int8_t>(static_cast<int>((g * 37U + j * 9U) % 255U) - 127);
                encoded[g * 32U + j] = static_cast<std::byte>(code);
                expected[g * 32U + j] = f32_to_bf16_rne_ref(static_cast<float>(code) * sf);
            }
        }

        CHECK(validate_q8_g32_row(encoded, width));
        std::vector<std::uint16_t> got_aos(width, 0xdeadU);
        decode_q8_g32_row(encoded, got_aos);
        CHECK(got_aos == expected);

        std::vector<std::uint16_t> got_split(width, 0xbeefU);
        decode_q8_g32_row_validated(encoded.data(), split_scales.data(), got_split);
        CHECK(got_split == expected);
    }

    // Reject non-finite FP16 scales (+Inf, -Inf, qNaN) and invalid geometries.
    for (const std::uint16_t bad : {std::uint16_t{0x7c00U}, std::uint16_t{0xfc00U}, std::uint16_t{0x7e00U}}) {
        std::vector<std::byte> bad_row(128U + 8U, std::byte{0});
        std::memcpy(bad_row.data() + 128U + 2U, &bad, 2U);
        CHECK_FALSE(validate_q8_g32_row(bad_row, 128U));
        std::vector<std::uint16_t> out(128U, 0x1234U);
        CHECK_THROWS_AS(decode_q8_g32_row(bad_row, out), std::invalid_argument);
        CHECK(out[0] == 0x1234U);
    }
    CHECK_FALSE(validate_q8_g32_row({}, 0U));
    CHECK_FALSE(validate_q8_g32_row(std::vector<std::byte>(18U), 16U));
}

TEST_CASE("DFlash PP relay plan and ragged SWA window cover stage symmetry, permutations and clipping") {
    using namespace models::common::dflash;

    DFlashConfig swa_cfg{};
    swa_cfg.present          = true;
    swa_cfg.is_v2            = true;
    swa_cfg.layer_types      = {DraftLayerKind::SlidingAttention};
    swa_cfg.sliding_window   = 64U;
    swa_cfg.target_layer_ids = {0U, 1U};

    // 1. PP=1 is always inactive (zero relay overhead).
    {
        model::ParallelConfig pc{};
        pc.pp_size      = 1U;
        const auto topo = model::build_topology(pc);
        const auto p    = build_dflash_pp_relay_plan(true, swa_cfg, 256U, 2U, 0U, topo, 0U, 64U);
        CHECK_FALSE(p.active);
        CHECK_FALSE(p.needs_relay_buffer());
        CHECK_FALSE(p.receives_from_prev());
        CHECK_FALSE(p.sends_to_next());
        CHECK(p.incoming_bytes(16U) == 0U);
        CHECK(p.outgoing_bytes(16U) == 0U);
    }

    // 2. PP=2 with all target captures on the last stage stays inactive.
    {
        DFlashConfig last_only = swa_cfg;
        last_only.target_layer_ids = {1U, 2U};
        model::ParallelConfig pc{};
        pc.pp_size      = 2U;
        pc.stage_layers = {{0U, 1U}, {1U, 3U}};
        const auto topo = model::build_topology(pc);
        for (model::RankId r : {0U, 1U}) {
            const auto p = build_dflash_pp_relay_plan(true, last_only, 256U, 3U, 0U, topo, r, 64U);
            CHECK_FALSE(p.active);
            CHECK_FALSE(p.needs_relay_buffer());
        }
    }

    // 3. PP=2 cross-stage Qwen3.5 (offset=0) and Qwen4 (offset=1) satisfy exact link symmetry.
    {
        model::ParallelConfig pc{};
        pc.pp_size      = 2U;
        pc.stage_layers = {{0U, 1U}, {1U, 2U}};
        const auto topo = model::build_topology(pc);
        const auto s0   = build_dflash_pp_relay_plan(true, swa_cfg, 256U, 2U, 0U, topo, 0U, 64U);
        const auto s1   = build_dflash_pp_relay_plan(true, swa_cfg, 256U, 2U, 0U, topo, 1U, 64U);
        CHECK(s0.active);
        CHECK(s1.active);
        CHECK(s0.is_swa_only);
        CHECK(s0.incoming_slots == 0U);
        CHECK(s0.local_slots == 1U);
        CHECK(s0.outgoing_slots == 1U);
        CHECK_FALSE(s0.receives_from_prev());
        CHECK(s0.sends_to_next());
        CHECK(s0.layer_to_relay_slot == std::vector<std::int32_t>{0, -1});

        CHECK(s1.incoming_slots == 1U);
        CHECK(s1.local_slots == 1U);
        CHECK(s1.outgoing_slots == 2U);
        CHECK(s1.receives_from_prev());
        CHECK_FALSE(s1.sends_to_next());
        CHECK(s1.layer_to_relay_slot == std::vector<std::int32_t>{-1, 1});
        CHECK(s1.relay_plane_to_target_idx == std::vector<std::uint32_t>{0U, 1U});
        CHECK(s1.relay_is_identity);
        CHECK(s0.outgoing_bytes(37U) == s1.incoming_bytes(37U));
        CHECK(s0.outgoing_bytes(37U) == std::size_t{256U} * 37U * 2U);
    }
    {
        DFlashConfig q4_cfg = swa_cfg;
        q4_cfg.target_layer_ids = {0U, 2U}; // capture layers 1 (stage 0) and 3 (stage 1)
        model::ParallelConfig pc{};
        pc.pp_size      = 2U;
        pc.stage_layers = {{0U, 2U}, {2U, 4U}};
        const auto topo = model::build_topology(pc);
        const auto s0   = build_dflash_pp_relay_plan(true, q4_cfg, 128U, 4U, 1U, topo, 0U, 64U);
        const auto s1   = build_dflash_pp_relay_plan(true, q4_cfg, 128U, 4U, 1U, topo, 1U, 64U);
        CHECK(s0.active);
        CHECK(s0.layer_to_relay_slot == std::vector<std::int32_t>{-1, 0, -1, -1});
        CHECK(s1.layer_to_relay_slot == std::vector<std::int32_t>{-1, -1, -1, 1});
        CHECK(s0.outgoing_bytes(19U) == s1.incoming_bytes(19U));
        CHECK(s1.relay_is_identity);
    }

    // 4. PP=4 non-monotonic targets + 0-local stages (both leading empty and middle pass-through).
    {
        DFlashConfig perm_cfg = swa_cfg;
        perm_cfg.target_layer_ids = {7U, 2U, 5U}; // stages 3, 1, 2
        model::ParallelConfig pc{};
        pc.pp_size      = 4U;
        const auto topo = model::build_topology(pc); // uniform [0,2), [2,4), [4,6), [6,8)
        std::array<DFlashPpRelayPlan, 4> stages{};
        for (model::RankId r = 0U; r < 4U; ++r) {
            stages[r] = build_dflash_pp_relay_plan(true, perm_cfg, 64U, 8U, 0U, topo, r, 64U);
            CHECK(stages[r].active);
        }
        CHECK_FALSE(stages[0].needs_relay_buffer());
        CHECK_FALSE(stages[0].sends_to_next());
        CHECK_FALSE(stages[1].receives_from_prev());
        CHECK(stages[1].local_slots == 1U);
        CHECK(stages[1].outgoing_slots == 1U);
        CHECK(stages[2].incoming_slots == 1U);
        CHECK(stages[2].local_slots == 1U);
        CHECK(stages[2].outgoing_slots == 2U);
        CHECK(stages[3].incoming_slots == 2U);
        CHECK(stages[3].local_slots == 1U);
        CHECK(stages[3].outgoing_slots == 3U);
        CHECK_FALSE(stages[3].relay_is_identity);
        CHECK(stages[3].relay_plane_to_target_idx == std::vector<std::uint32_t>{1U, 2U, 0U});
        for (std::size_t s = 1U; s < 4U; ++s) {
            CHECK(stages[s - 1U].sends_to_next() == stages[s].receives_from_prev());
            CHECK(stages[s - 1U].outgoing_bytes(17U) == stages[s].incoming_bytes(17U));
        }

        // Pass-through middle stages (stage 0 captures layer 1, stages 1 & 2 capture 0, stage 3 captures 7).
        DFlashConfig pass_cfg = swa_cfg;
        pass_cfg.target_layer_ids = {1U, 7U};
        for (model::RankId r = 0U; r < 4U; ++r) {
            stages[r] = build_dflash_pp_relay_plan(true, pass_cfg, 64U, 8U, 0U, topo, r, 64U);
        }
        CHECK(stages[1].incoming_slots == 1U);
        CHECK(stages[1].local_slots == 0U);
        CHECK(stages[1].outgoing_slots == 1U);
        CHECK(stages[2].incoming_slots == 1U);
        CHECK(stages[2].local_slots == 0U);
        CHECK(stages[2].outgoing_slots == 1U);
        CHECK(stages[3].incoming_slots == 1U);
        CHECK(stages[3].outgoing_slots == 2U);
        CHECK(stages[3].relay_is_identity);
    }

    // 5. Invalid capture layer out of bounds or duplicated throws.
    {
        model::ParallelConfig pc{};
        pc.pp_size      = 2U;
        const auto topo = model::build_topology(pc);
        DFlashConfig oob = swa_cfg;
        oob.target_layer_ids = {3U};
        CHECK_THROWS_AS((void)build_dflash_pp_relay_plan(true, oob, 64U, 4U, 1U, topo, 0U, 64U),
                        std::invalid_argument);
        DFlashConfig dup = swa_cfg;
        dup.target_layer_ids = {0U, 0U};
        CHECK_THROWS_AS((void)build_dflash_pp_relay_plan(true, dup, 64U, 4U, 0U, topo, 0U, 64U),
                        std::invalid_argument);
    }

    // 6. Ragged SWA tail-window clipping plan & max_prefill_relay_tokens.
    {
        model::ParallelConfig pc{};
        pc.pp_size      = 2U;
        pc.stage_layers = {{0U, 1U}, {1U, 2U}};
        const auto topo = model::build_topology(pc);
        const auto p    = build_dflash_pp_relay_plan(true, swa_cfg, 256U, 2U, 0U, topo, 0U, 64U);
        CHECK(p.max_prefill_relay_tokens(512U, 2U) == 128U);
        CHECK(p.max_prefill_relay_tokens(512U, 16U) == 512U);

        const std::array<std::int32_t, 2> short_single{0, 40};
        const auto w_short = plan_dflash_ragged_relay_window(p, short_single, 40);
        CHECK_FALSE(w_short.clipped);
        CHECK(w_short.total_tokens == 40);

        const std::array<std::int32_t, 2> long_single{0, 100};
        const auto w_long = plan_dflash_ragged_relay_window(p, long_single, 100);
        CHECK(w_long.clipped);
        CHECK(w_long.contiguous);
        CHECK(w_long.contiguous_begin == 36);
        CHECK(w_long.total_tokens == 64);
        CHECK(w_long.max_seqlen == 64);
        CHECK(w_long.clipped_cu == std::vector<std::int32_t>{0, 64});
        CHECK(w_long.src_starts == std::vector<std::int32_t>{36});

        const std::array<std::int32_t, 3> short_multi{0, 40, 80};
        const auto w_sm = plan_dflash_ragged_relay_window(p, short_multi, 40);
        CHECK_FALSE(w_sm.clipped);
        CHECK(w_sm.total_tokens == 80);

        const std::array<std::int32_t, 4> mixed_multi{0, 10, 80, 180};
        const auto w_mm = plan_dflash_ragged_relay_window(p, mixed_multi, 100);
        CHECK(w_mm.clipped);
        CHECK_FALSE(w_mm.contiguous);
        CHECK(w_mm.total_tokens == 138);
        CHECK(w_mm.max_seqlen == 64);
        CHECK(w_mm.clipped_cu == std::vector<std::int32_t>{0, 10, 74, 138});
        CHECK(w_mm.src_starts == std::vector<std::int32_t>{0, 16, 116});

        // Full-attention DFlash never clips.
        DFlashConfig full_cfg = swa_cfg;
        full_cfg.layer_types = {DraftLayerKind::SlidingAttention, DraftLayerKind::FullAttention};
        const auto pf = build_dflash_pp_relay_plan(true, full_cfg, 256U, 2U, 0U, topo, 0U, 64U);
        CHECK(pf.active);
        CHECK_FALSE(pf.is_swa_only);
        CHECK(pf.max_prefill_relay_tokens(512U, 2U) == 512U);
        const auto w_full = plan_dflash_ragged_relay_window(pf, long_single, 100);
        CHECK_FALSE(w_full.clipped);
        CHECK(w_full.total_tokens == 100);
    }
}
