#include "../../src/comm/transfer/ipc_exports.h"
#include "../../src/comm/transfer/rdma_credits.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <thread>
#include <doctest.h>

#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/cpu_topology.h"

#include <cstring>
#include <vector>

namespace {

class DummyMoeBackend final : public ninfer::comm::MoeBackend {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "dummy_ep144"; }
    [[nodiscard]] std::size_t
    workspace_bytes(const ninfer::comm::MoeTopologySpec& spec) const override {
        return static_cast<std::size_t>(spec.max_tokens_per_step) * spec.hidden_size * 2;
    }
    void prepare(const ninfer::comm::MoeTopologySpec& spec) override { prepared_ep_ = spec.ep_size; }
    ninfer::comm::MoeOverflowResult dispatch_and_compute(const ninfer::comm::MoeDispatchInput&,
                                                         const ninfer::ExpertBankDeviceView&,
                                                         ninfer::Tensor, ninfer::MemorySpan,
                                                         const ninfer::ExecutionView&) override {
        return {false, 0};
    }
    void update_eplb(const ninfer::comm::MoeEplbTable& table,
                     const ninfer::ExecutionView&) override {
        last_epoch_ = table.eplb_epoch;
    }

    std::uint32_t prepared_ep_ = 0;
    std::uint64_t last_epoch_  = 0;
};

class DummyMoePlugin final : public ninfer::comm::MoeBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "dummy_ep144"; }
    [[nodiscard]] int priority(const ninfer::comm::MoeTopologySpec& spec) const noexcept override {
        if (spec.num_global_experts == 0) { return -1; }
        return spec.ep_size > 1 ? 50 : 10;
    }
    [[nodiscard]] std::unique_ptr<ninfer::comm::MoeBackend>
    create(const ninfer::comm::MoeTopologySpec&) const override {
        return std::make_unique<DummyMoeBackend>();
    }
};

} // namespace

TEST_CASE("CommBackendRegistry built-in noop single-rank collective group") {
    ninfer::comm::CommGroupCreateParams params;
    params.description.id            = 7;
    params.description.members       = {0};
    params.description.stream_domain = ninfer::StreamDomain::Compute;
    params.locality                  = {0, 0, 0, 0};

    auto plugin = ninfer::comm::CommBackendRegistry::instance().select(params);
    REQUIRE(plugin != nullptr);
    CHECK(plugin->name() == "noop");

    auto group = plugin->create_group(params);
    CHECK(group->size() == 1);
    CHECK(group->rank() == 0);
    group->variable_all_to_all(ninfer::comm::DeviceVarlenAllToAll{}, nullptr);

    std::vector<float> src{1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> dst(4, 0.0f);
    ninfer::MemorySpan src_span{reinterpret_cast<std::byte*>(src.data()),
                                src.size() * sizeof(float), ninfer::MemoryKind::Cpu, -1};
    ninfer::MemorySpan dst_span{reinterpret_cast<std::byte*>(dst.data()),
                                dst.size() * sizeof(float), ninfer::MemoryKind::Cpu, -1};

    ninfer::comm::ScopedSymmetricWindow win(*group, dst_span);
    CHECK(static_cast<bool>(win));

    ninfer::comm::CollectiveCall call{ninfer::comm::Collective::AllReduce, ninfer::DType::FP32, 4,
                                      ninfer::comm::Reduction::Sum, 0};
    group->enqueue(call, src_span, dst_span, nullptr);
    CHECK(dst == src);

    // In-place is a zero-cost no-op.
    group->enqueue(call, dst_span, dst_span, nullptr);
    CHECK(dst == src);
}

TEST_CASE("MoeBackendRegistry scales to 144-rank supernode without kEpMaxPeers cap") {
    ninfer::comm::MoeBackendRegistry reg;
    reg.register_plugin(std::make_shared<DummyMoePlugin>());

    ninfer::comm::MoeTopologySpec spec;
    spec.num_global_experts  = 256;
    spec.top_k               = 8;
    spec.hidden_size         = 7168;
    spec.intermediate_size   = 2048;
    spec.ep_size             = 144; // Exceeds legacy 32-peer ceiling cleanly
    spec.ep_rank             = 143;
    spec.max_tokens_per_step = 64;

    auto plugin = reg.select(spec);
    REQUIRE(plugin != nullptr);
    auto backend = plugin->create(spec);
    backend->prepare(spec);
    CHECK(backend->workspace_bytes(spec) == 64u * 7168u * 2u);

    ninfer::comm::MoeEplbTable eplb;
    eplb.eplb_epoch                 = 42;
    eplb.num_global_experts         = 256;
    eplb.num_local_physical_experts = 3;
    eplb.logical_to_ep_ranks.resize(256);
    eplb.logical_to_ep_ranks[0] = {0, 72, 143};
    CHECK(eplb.logical_to_ep_ranks[0].size() == 3);
}

TEST_CASE("TransferPeerKey incarnation epoch and CompletedTransfer quarantine semantics") {
    ninfer::comm::TransferPeerKey old_inst{100, 1, 0};
    ninfer::comm::TransferPeerKey new_inst{100, 2, 0};
    CHECK(old_inst < new_inst);

    ninfer::comm::CompletedTransfer failed_ambiguous;
    failed_ambiguous.ticket         = {9};
    failed_ambiguous.ok             = false;
    failed_ambiguous.remote_retired = false;
    failed_ambiguous.error          = "RDMA WR timeout";
    CHECK_FALSE(failed_ambiguous.ok);
    CHECK_FALSE(failed_ambiguous.remote_retired);
}

#include "ninfer/comm/pipeline_link.h"

TEST_CASE("CommBackendRegistry Auto vs Explicit selection policy and PpStageLink CPU contract") {
    ninfer::comm::CommGroupCreateParams params;
    params.description.id            = 11;
    params.description.members       = {0};
    params.description.stream_domain = ninfer::StreamDomain::Pipeline;
    params.policy                    = ninfer::comm::CommSelectionPolicy::explicit_backend("noop");

    auto plugin = ninfer::comm::CommBackendRegistry::instance().select(params);
    REQUIRE(plugin != nullptr);
    CHECK(plugin->name() == "noop");

    params.policy = ninfer::comm::CommSelectionPolicy::explicit_backend("nonexistent_fabric");
    CHECK(ninfer::comm::CommBackendRegistry::instance().select(params) == nullptr);

    params.policy = ninfer::comm::CommSelectionPolicy::auto_select();
    auto group    = ninfer::comm::CommBackendRegistry::instance().select(params)->create_group(params);
    ninfer::comm::PpStageLink link(*group, 0, 1024, 4, nullptr);
    CHECK(link.peer_rank() == 0);
    CHECK(link.num_slots() == 4);
    CHECK(link.slot_bytes() == 1024);
    CHECK(link.send_slot_span(0).bytes == 1024);
    CHECK(link.recv_slot_span(3).bytes == 1024);
}

TEST_CASE("CollectiveGroup::accepts_requirement and OwnedSymmetricWindow CPU contract") {
    ninfer::comm::CommGroupCreateParams params;
    params.description.id            = 12;
    params.description.members       = {0};
    params.description.stream_domain = ninfer::StreamDomain::Compute;
    auto group = ninfer::comm::CommBackendRegistry::instance().select(params)->create_group(params);
    REQUIRE(group != nullptr);

    ninfer::comm::GroupRequirements req;
    req.variable_all_to_all = ninfer::comm::VariableAllToAllRequirement{1U, 1U};
    CHECK(group->accepts_requirement(req));

    auto win = ninfer::comm::OwnedSymmetricWindow(*group, 256, -1);
    CHECK(static_cast<bool>(win));
    CHECK(win.span().bytes == 256);
    CHECK(win.span().data != nullptr);
    win.reset();
    CHECK_FALSE(static_cast<bool>(win));
}


namespace {

using namespace ninfer;
using namespace ninfer::comm;

struct DrainProbe final : TransferBackend {
    std::string_view name() const noexcept override { return "drain_probe"; }
    int priority_for(const RankWindowDescriptor&, const RankWindowDescriptor&) const noexcept
        override { return -1; }
    TransferWindowHandle register_arena(MemorySpan, Hash128) override { return {}; }
    void unregister_arena(TransferWindowHandle) noexcept override {}
    std::vector<std::byte> export_endpoint(TransferWindowHandle) const override { return {}; }
    void connect_peer(const TransferPeerKey&, const TransferPeerKey&,
                      std::span<const std::byte>, TransferQoS) override {}
    void disconnect_peer(const TransferPeerKey&, std::chrono::steady_clock::time_point) override {}
    TransferTicket submit_batch(const TransferPeerKey&, TransferWindowHandle, TransferDirection,
                                std::span<const TransferOp>, TransferQoS, void*) override { return {}; }
    int poll_fd() const noexcept override { return -1; }
    void poll_completions(std::vector<CompletedTransfer>&) override {}
    void abort_ticket(TransferTicket) noexcept override {}

    model::InboundDrainStatus disconnect_inbound(std::uint64_t id, std::uint64_t epoch) override {
        if (id == 42 && epoch == 1) { return model::InboundDrainStatus::Pending; }
        if (id == 42 && epoch == 2) { throw std::runtime_error("peer failed to drain"); }
        return model::InboundDrainStatus::Drained;
    }
};

struct DrainProbePlugin final : TransferBackendPlugin {
    std::string_view name() const noexcept override { return "drain_probe"; }
    int priority_for(const RankWindowDescriptor&, const RankWindowDescriptor&) const noexcept
        override { return -1; }
    std::unique_ptr<TransferBackend> create() const override { return std::make_unique<DrainProbe>(); }
};

} // namespace

TEST_CASE("PD hub requires positive drain confirmation from every backend") {
    TransferBackendRegistry::instance().register_plugin(std::make_shared<DrainProbePlugin>());
    PdTransferConfig cfg;
    cfg.transfer_backends = {"drain_probe", "tcp"};
    PdTransferHub hub(cfg);
    CHECK(hub.port_disconnect_inbound(42, 1) == model::InboundDrainStatus::Pending);
    CHECK(hub.port_disconnect_inbound(42, 2) == model::InboundDrainStatus::Pending);
    CHECK(hub.port_disconnect_inbound(42, 3) == model::InboundDrainStatus::Drained);
}

TEST_CASE("Direct IPC exports quarantine the exporting peer incarnation until importer retirement") {
    IpcExports exports;
    CHECK(exports.disconnect_inbound(7, 1) == model::InboundDrainStatus::Drained);
    exports.record({7, 1, 2});
    CHECK(exports.disconnect_inbound(7, 1) == model::InboundDrainStatus::Pending);
    CHECK(exports.disconnect_inbound(7, 1) == model::InboundDrainStatus::Pending);
    CHECK(exports.disconnect_inbound(7, 2) == model::InboundDrainStatus::Drained);
    CHECK(exports.disconnect_inbound(8, 1) == model::InboundDrainStatus::Drained);
    exports.record_unattributed();
    CHECK(exports.disconnect_inbound(8, 1) == model::InboundDrainStatus::Pending);
}

TEST_CASE("Signaled RDMA reads share CQ capacity and refill only the completing QP") {
    for (const auto& [cq, a, b] : {std::array{1024U, 512U, 512U}, std::array{7U, 1U, 3U},
                                   std::array{3U, 8U, 2U}, std::array{1U, 1U, 1U}}) {
        CAPTURE(cq);
        CAPTURE(a);
        CAPTURE(b);
        RdmaReadCredits credits(cq);
        credits.add_qp(19, a);
        credits.add_qp(42, b);
        std::array<unsigned, 2> depth{};
        std::deque<std::size_t> accepted;
        constexpr unsigned reads = 4097;
        unsigned posted = 0;
        for (unsigned retired = 0; retired < reads; ++retired) {
            while (posted < reads) {
                auto q = credits.acquire();
                if (!q) { break; }
                REQUIRE(*q < depth.size());
                ++depth[*q];
                REQUIRE(depth[0] <= a);
                REQUIRE(depth[1] <= b);
                accepted.push_back(*q);
                ++posted;
            }
            REQUIRE(accepted.size() == std::min({cq, a + b, reads - retired}));
            // Out-of-order completions across different QPs.
            const auto slot = retired % 2 ? accepted.front() : accepted.back();
            if (retired % 2) { accepted.pop_front(); } else { accepted.pop_back(); }
            --depth[slot];
            credits.release(slot == 0 ? 19 : 42);
        }
        CHECK(accepted.empty());
        CHECK(posted == reads);
    }
}

TEST_CASE("Stage 5: PdTransferHub TCP 1-RTT 1D+2D transfer, explicit fail-fast, and bounded disconnect") {
    constexpr std::size_t kArenaBytes = 256ULL * 1024ULL;
    std::vector<std::byte> src_buf(kArenaBytes);
    std::vector<std::byte> dst_buf(kArenaBytes, std::byte{0});
    for (std::size_t i = 0; i < kArenaBytes; ++i) {
        src_buf[i] = static_cast<std::byte>((i * 37U + 13U) & 0xFFU);
    }

    ninfer::comm::PdTransferConfig pcfg;
    pcfg.transfer_backends = {"tcp"};
    pcfg.data_bind_host    = "127.0.0.1";
    pcfg.advertised_host   = "127.0.0.1";
    pcfg.staging_ring_mb   = 1;
    SUBCASE("normal disconnect") {}
    SUBCASE("nonblocking disconnect while a worker owns the connection") {
        pcfg.disconnect_deadline_ms = 0;
    }

    ninfer::comm::PdTransferHub p_hub(pcfg);
    ninfer::comm::PdTransferHub d_hub(pcfg);

    const ninfer::Hash128 abi{0xABCD1234ULL, 0x5678EF00ULL};
    p_hub.register_arenas(ninfer::MemorySpan{src_buf.data(), src_buf.size(), ninfer::MemoryKind::HostPinned, -1},
                          {}, abi);
    d_hub.register_arenas(ninfer::MemorySpan{dst_buf.data(), dst_buf.size(), ninfer::MemoryKind::HostPinned, -1},
                          {}, abi);

    const ninfer::comm::TransferPeerKey p_key{101, 1, 0};
    const ninfer::comm::TransferPeerKey d_key{202, 1, 0};
    const auto offer  = d_hub.prepare_connect_offer(d_key, p_key, ninfer::context::StorageTier::Device);
    const auto answer = p_hub.accept_peer(p_key, d_key, ninfer::context::StorageTier::Device, offer);
    const auto chosen = d_hub.connect_peer(d_key, p_key, ninfer::context::StorageTier::Device, answer);
    CHECK(chosen == "tcp");
    CHECK(d_hub.is_peer_connected(p_key, ninfer::context::StorageTier::Device));

    // Submit mixed 1D + 2D strided ops (simulating KV page + 3-row 2D gdn_conv slice)!
    std::vector<ninfer::comm::TransferOp> ops;
    ops.push_back(ninfer::comm::TransferOp{4096, 8192, 16384, 0, 0, 1});
    ops.push_back(ninfer::comm::TransferOp{65536 + 128, 131072 + 64, 256, 1024, 512, 3});

    const auto ticket = d_hub.submit_batch(p_key, ninfer::context::StorageTier::Device,
                                           ninfer::comm::TransferDirection::ReadFromRemote, ops);
    std::vector<ninfer::comm::CompletedTransfer> done;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (done.empty() && std::chrono::steady_clock::now() < deadline) {
        d_hub.poll_completions(done);
        if (done.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(done.size() == 1U);
    CHECK(done[0].ticket.id == ticket.id);
    CHECK(done[0].ok);
    CHECK(done[0].remote_retired);

    // Byte-exact verification for both 1D and 2D strided regions!
    CHECK(std::memcmp(dst_buf.data() + 8192, src_buf.data() + 4096, 16384) == 0);
    for (std::size_t r = 0; r < 3; ++r) {
        CHECK(std::memcmp(dst_buf.data() + 131072 + 64 + r * 512,
                          src_buf.data() + 65536 + 128 + r * 1024, 256) == 0);
    }

    // Explicit unavailable backend MUST fail-fast (zero silent fallback to tcp!).
    ninfer::comm::PdTransferConfig bad_cfg;
    bad_cfg.transfer_backends = {"nonexistent_transfer_backend"};
    CHECK_THROWS((void)ninfer::comm::PdTransferHub(bad_cfg));

    const auto drain = [&] {
        return p_hub.disconnect_inbound(d_key.instance_id, d_key.incarnation_epoch);
    };
    if (!pcfg.disconnect_deadline_ms) { CHECK(drain() == model::InboundDrainStatus::Pending); }
    d_hub.disconnect_peer(p_key, std::chrono::steady_clock::now() + std::chrono::seconds(2));
    while (drain() == model::InboundDrainStatus::Pending &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    CHECK(drain() == model::InboundDrainStatus::Drained);
    CHECK_FALSE(d_hub.is_peer_connected(p_key, ninfer::context::StorageTier::Device));

    // A socket connected before disconnect, but without its first pull header,
    // cannot obtain an arena reader after a positive drain.
    const TransferPeerKey delayed{303, 1, 0};
    const auto tier = context::StorageTier::Device;
    auto delayed_offer = d_hub.prepare_connect_offer(delayed, p_key, tier);
    auto delayed_answer = p_hub.accept_peer(p_key, delayed, tier, delayed_offer);
    REQUIRE(d_hub.connect_peer(delayed, p_key, tier, delayed_answer) == "tcp");
    REQUIRE(p_hub.disconnect_inbound(303, 1) == model::InboundDrainStatus::Drained);
    const auto late = d_hub.submit_batch(p_key, tier, TransferDirection::ReadFromRemote, ops);
    done.clear();
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (done.empty() && std::chrono::steady_clock::now() < end) {
        d_hub.poll_completions(done);
        std::this_thread::yield();
    }
    REQUIRE(done.size() == 1);
    CHECK(done[0].ticket == late);
    CHECK_FALSE(done[0].ok);
    CHECK_FALSE(done[0].remote_retired);
}


TEST_CASE("Fabric PCIe HCA tier selection and RDMA rail matching") {
    SUBCASE("sysfs_common_path_depth") {
        CHECK(ninfer::sysfs_common_path_depth(
                  "/sys/devices/pci000f:00/000f:00:00.0/000f:01:00.0",
                  "/sys/devices/pci0000:00/0000:00:00.0/0000:01:00.0") == 2);
        CHECK(ninfer::sysfs_common_path_depth(
                  "/sys/devices/pci0000:48/0000:48:02.0/0000:49:00.0/0000:4a:00.0/0000:4f:00.0",
                  "/sys/devices/pci0000:48/0000:48:02.0/0000:49:00.0/0000:4a:01.0/0000:53:00.0") ==
              5);
        CHECK(ninfer::sysfs_common_path_depth("", "/sys/devices") == 0);
    }

    SUBCASE("DGX Spark Socket-Direct dual-PF tie preserves both 100G rails") {
        const std::vector<ninfer::RdmaHcaAffinity> all = {
            {"rocep1s0f0", "/sys/devices/pci0000:00/0000:00:00.0/0000:01:00.0", -1, 2, true, false},
            {"roceP2p1s0f0", "/sys/devices/pci0002:00/0002:00:00.0/0002:01:00.0", -1, 2, true, false},
        };
        const auto kept = ninfer::select_preferred_hca_tier(all, {}, /*prefer_closest_tier=*/true);
        REQUIRE(kept.size() == 2U);
    }

    SUBCASE("16-die 8-NIC + bond server selects only PXB-local non-bonded NIC") {
        const std::vector<ninfer::RdmaHcaAffinity> all = {
            {"mlx5_bond_0", "/sys/devices/pci0000:94/0000:94:06.0", 2, 2, false, true},
            {"mlx5_0", "/sys/devices/pci0000:48/0000:48:02.0/0000:49:00.0/0000:4a:01.0", 0, 5, true, false},
            {"mlx5_1", "/sys/devices/pci0000:56/0000:56:02.0", 0, 2, true, false},
            {"mlx5_2", "/sys/devices/pci0000:63/0000:63:02.0", 1, 2, false, false},
        };
        const auto kept = ninfer::select_preferred_hca_tier(all, {}, /*prefer_closest_tier=*/true);
        REQUIRE(kept.size() == 1U);
        CHECK(kept[0].device_name == "mlx5_0");

        // Explicit allowlist overrides auto narrowing & bonded exclusion.
        const std::vector<std::string> allow = {"mlx5_1", "mlx5_bond_0"};
        const auto expl = ninfer::select_preferred_hca_tier(all, allow, /*prefer_closest_tier=*/true);
        REQUIRE(expl.size() == 2U);
        CHECK(expl[0].device_name == "mlx5_1");
        CHECK(expl[1].device_name == "mlx5_bond_0");
    }

    SUBCASE("RDMA rail matching: same-subnet, dead-cable asymmetry, L3 cross-subnet, link_layer") {
        constexpr std::uint8_t kIB  = 1U;
        constexpr std::uint8_t kEth = 2U;

        // Reversed dual-PF subnets align 1:1 to exact subnets.
        const std::vector<ninfer::RdmaRailMatchEndpoint> l_dual = {{kEth, 0xC0A86400U}, {kEth, 0xC0A86500U}};
        const std::vector<ninfer::RdmaRailMatchEndpoint> r_dual = {{kEth, 0xC0A86500U}, {kEth, 0xC0A86400U}};
        const auto p_dual = ninfer::match_rdma_rail_endpoints(l_dual, r_dual);
        REQUIRE(p_dual.size() == 2U);
        CHECK(p_dual[0] == std::pair<std::size_t, std::size_t>{0U, 1U});
        CHECK(p_dual[1] == std::pair<std::size_t, std::size_t>{1U, 0U});

        // One link down on peer -> only the matching subnet pairs (no cross-subnet mispairing).
        const std::vector<ninfer::RdmaRailMatchEndpoint> r_one = {{kEth, 0xC0A86400U}};
        const auto p_one = ninfer::match_rdma_rail_endpoints(l_dual, r_one);
        REQUIRE(p_one.size() == 1U);
        CHECK(p_one[0] == std::pair<std::size_t, std::size_t>{0U, 0U});

        // L3-routed RoCE v2 across different /24 subnets (0 same-subnet matches -> Stage 2 pairs).
        const std::vector<ninfer::RdmaRailMatchEndpoint> l_l3 = {{kEth, 0xAC1A1000U}, {kEth, 0xAC1A1200U}};
        const std::vector<ninfer::RdmaRailMatchEndpoint> r_l3 = {{kEth, 0xAC1A1400U}, {kEth, 0xAC1A1100U}};
        const auto p_l3 = ninfer::match_rdma_rail_endpoints(l_l3, r_l3);
        REQUIRE(p_l3.size() == 2U);
        CHECK(p_l3[0] == std::pair<std::size_t, std::size_t>{0U, 0U});
        CHECK(p_l3[1] == std::pair<std::size_t, std::size_t>{1U, 1U});

        // IB never pairs with Ethernet.
        const std::vector<ninfer::RdmaRailMatchEndpoint> l_ib = {{kIB, 0U}};
        CHECK(ninfer::match_rdma_rail_endpoints(l_ib, r_l3).empty());
        const auto p_ib = ninfer::match_rdma_rail_endpoints(l_ib, l_ib);
        REQUIRE(p_ib.size() == 1U);
    }

    SUBCASE("P2P clique ID determinism and local host identity") {
        CHECK(ninfer::compute_p2p_clique_id({}) == 0U);
        const std::vector<std::string> a = {"gpu-b", "gpu-a", "gpu-a"};
        const std::vector<std::string> b = {"gpu-a", "gpu-b"};
        const std::vector<std::string> c = {"gpu-a", "gpu-c"};
        CHECK(ninfer::compute_p2p_clique_id(a) != 0U);
        CHECK(ninfer::compute_p2p_clique_id(a) == ninfer::compute_p2p_clique_id(b));
        CHECK(ninfer::compute_p2p_clique_id(a) != ninfer::compute_p2p_clique_id(c));

        const auto& hid = ninfer::query_local_host_identity();
        if (!hid.boot_id.empty()) {
            CHECK(ninfer::derive_host_node_id(hid.boot_id) != 0U);
        }
    }
}
