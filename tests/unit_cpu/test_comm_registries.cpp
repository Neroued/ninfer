#include "../../src/comm/transfer/ipc_exports.h"
#include "../../src/comm/transfer/rdma_credits.h"
#include "../../src/comm/transfer/staging_pool.h"
#include <atomic>
#include <future>
#include <set>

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
#include "ninfer/model/pd_transfer.h"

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

    std::uint32_t prepared_ep_ = 0;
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
    CHECK_FALSE(backend->accepts_hidden_packet());
    CHECK_FALSE(backend->accepts_hidden_packet(64U));
}

TEST_CASE("MoeBackend::accepts_hidden_packet reflects split and EP shared packet capability") {
    using namespace ninfer;
    using namespace ninfer::comm;
    const auto& reg = MoeBackendRegistry::instance();

    MoeTopologySpec base{};
    base.num_global_experts       = 64U;
    base.top_k                    = 6U;
    base.hidden_size              = 512U;
    base.intermediate_size        = 256U;
    base.max_tokens_per_step      = 4096U;
    base.epilogue                 = ops::MoeEpilogue::Write;
    base.activation.kind          = ops::MoeActivationKind::SwiGlu;
    base.shared.kind              = ops::SharedExpertKind::Unscaled;
    base.shared.ffn.hidden        = 512;
    base.shared.ffn.intermediate  = 256;
    base.shared.ffn.gate_up_policy = ops::ActivationPolicy::AllowA8;
    base.shared.ffn.down_policy    = ops::ActivationPolicy::AllowA8;

    if (auto p = reg.find("local_resident")) {
        auto sp = base;
        sp.ep_size = 1U;
        sp.etp_size = 1U;
        CHECK(p->create(sp)->accepts_hidden_packet(64U));

        auto sp_etp2 = sp;
        sp_etp2.etp_size = 2U;
        CHECK_FALSE(p->create(sp_etp2)->accepts_hidden_packet(64U));

        auto sp_a16 = sp;
        sp_a16.shared.ffn.gate_up_policy = ops::ActivationPolicy::A16Only;
        CHECK_FALSE(p->create(sp_a16)->accepts_hidden_packet(64U));

        auto sp_scaled = sp;
        sp_scaled.shared.kind = ops::SharedExpertKind::Scaled;
        CHECK_FALSE(p->create(sp_scaled)->accepts_hidden_packet(64U));
    }
    if (auto p = reg.find("ep_dense_agrs")) {
        auto sp = base;
        sp.ep_size = 8U;
        auto b8 = p->create(sp);
        CHECK(b8->accepts_hidden_packet());
        CHECK(b8->accepts_hidden_packet(64U));
        CHECK(b8->accepts_hidden_packet(1024U));
        CHECK_FALSE(b8->accepts_hidden_packet(4096U));

        auto sp2 = base;
        sp2.ep_size = 2U;
        CHECK(p->create(sp2)->accepts_hidden_packet(4096U));

        auto sp_mixed = sp;
        sp_mixed.shared.ffn.down_policy = ops::ActivationPolicy::A16Only;
        CHECK_FALSE(p->create(sp_mixed)->accepts_hidden_packet(64U));

        auto sp_a16 = sp;
        sp_a16.shared.ffn.gate_up_policy = ops::ActivationPolicy::A16Only;
        sp_a16.shared.ffn.down_policy    = ops::ActivationPolicy::A16Only;
        CHECK_FALSE(p->create(sp_a16)->accepts_hidden_packet(64U));
    }
    if (auto p = reg.find("ep_varlen_a2a")) {
        auto sp = base;
        sp.ep_size = 8U;
        CHECK_FALSE(p->create(sp)->accepts_hidden_packet(64U));
    }
    if (auto p = reg.find("local_offload")) {
        auto sp = base;
        sp.ep_size = 1U;
        sp.host_offload_enabled = true;
        CHECK_FALSE(p->create(sp)->accepts_hidden_packet(64U));
    }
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

struct DrainProbe : TransferBackend {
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
    model::PdTransferConfig cfg;
    cfg.transfer_backends = {"drain_probe", "tcp"};
    PdTransferHub hub(cfg);
    model::PdTransferPort& port = hub;
    CHECK(port.disconnect_inbound(42, 1) == model::InboundDrainStatus::Pending);
    CHECK(port.disconnect_inbound(42, 2) == model::InboundDrainStatus::Pending);
    CHECK(port.disconnect_inbound(42, 3) == model::InboundDrainStatus::Drained);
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

    model::PdTransferConfig pcfg;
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

    // A single route override must leave the other direction on automatic discovery.
    model::PdTransferConfig split;
    split.inter_node_backends = {"tcp"};
    CHECK_NOTHROW((void)PdTransferHub(split));

    // Explicit unavailable backend MUST fail-fast (zero silent fallback to tcp!).
    model::PdTransferConfig bad_cfg;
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

TEST_CASE("PD staging reserves both directions and keeps unfenced leases isolated") {
    using namespace std::chrono_literals;
    using Direction = PdStagingPool::Direction;
    using Slot      = PdStagingPool::Slot;
    using Clock     = std::chrono::steady_clock;
    model::PdTransferConfig cfg;
    cfg.staging_ring_mb             = 1;
    cfg.max_concurrent_staged_lanes = 2;
    for (auto role : {model::PdPoolRole::Bidirectional, model::PdPoolRole::PrefillOnly,
                      model::PdPoolRole::DecodeOnly}) {
        cfg.pool_role = role;
        PdStagingPool pool(cfg, 0, false);
        REQUIRE(pool.size() == 4);
        CHECK(pool.slot_bytes() == (256U << 10));
        CHECK(pool.address(3) + pool.slot_bytes() == pool.base() + pool.bytes());
        auto a = pool.acquire_lane(Clock::now());
        auto b = pool.acquire_lane(Clock::now());
        REQUIRE(a);
        REQUIRE(b);
        CHECK_FALSE(pool.acquire_lane(Clock::now()));
        a.reset();
        CHECK(pool.acquire_lane(Clock::now()));
        for (auto dir : {Direction::Rx, Direction::Tx}) {
            if (role == model::PdPoolRole::PrefillOnly && dir == Direction::Rx) continue;
            if (role == model::PdPoolRole::DecodeOnly && dir == Direction::Tx) continue;
            Slot ids[4]{};
            auto n = pool.acquire_slots(dir, 1, ids, Clock::now());
            REQUIRE(n == (role == model::PdPoolRole::Bidirectional ? 3 : 4));
            if (n == 3) {
                Slot id;
                CHECK(pool.acquire_slots(dir, 1, {&id, 1}, Clock::now()) == 0);
                auto other = dir == Direction::Rx ? Direction::Tx : Direction::Rx;
                REQUIRE(pool.acquire_slots(other, 1, {&id, 1}, Clock::now()) == 1);
                pool.release_slot(id);
            }
            for (unsigned i = 0; i < n; ++i) pool.release_slot(ids[i]);
        }
    }

    cfg.pool_role = model::PdPoolRole::DecodeOnly;
    PdStagingPool pool(cfg, 0, false);
    const TransferPeerKey old{1, 7, 0}, next{1, 8, 0};
    Slot first[2], second[2], after[4];
    REQUIRE(pool.acquire_slots(Direction::Rx, 2, first, Clock::now(), old) == 2);
    REQUIRE(pool.acquire_slots(Direction::Rx, 2, second, Clock::now(), next) == 2);
    pool.quarantine_remote_peer_slots(old);
    pool.release_remote_peer_slots(old);
    pool.release_slot(first[1]);
    CHECK(pool.acquire_slots(Direction::Rx, 1, after, Clock::now()) == 0);
    pool.release_remote_peer_slots(next);
    REQUIRE(pool.acquire_slots(Direction::Rx, 1, after, Clock::now()) == 2);
    CHECK(std::is_permutation(after, after + 2, second));
}

TEST_CASE("PD staging waiters progress before a busy peer finishes its lease") {
    using namespace std::chrono_literals;
    using Clock       = std::chrono::steady_clock;
    using Slot        = PdStagingPool::Slot;
    constexpr auto rx = PdStagingPool::Direction::Rx;
    model::PdTransferConfig cfg;
    cfg.pool_role        = model::PdPoolRole::DecodeOnly;
    cfg.staging_ring_mb  = 4;
    cfg.staging_chunk_kb = 256;
    PdStagingPool pool(cfg, 0, false);
    const TransferPeerKey peer{31, 1, 0};
    Slot ids[16];
    REQUIRE(pool.acquire_slots(rx, 1, ids, Clock::now(), peer) == 16);
    std::vector<std::future<std::size_t>> results;
    auto deadline = Clock::now() + 2s;
    for (unsigned i = 0; i < 3; ++i) {
        results.push_back(std::async(std::launch::async, [&] {
            Slot mine[4];
            auto n = pool.acquire_slots(rx, 4, mine, deadline);
            for (std::size_t j = 0; j < n; ++j) pool.release_slot(mine[j]);
            return n;
        }));
    }
    while (!pool.has_waiters(rx) && Clock::now() < deadline) std::this_thread::yield();
    REQUIRE(pool.has_waiters(rx));
    for (unsigned i = 0; i < 4; ++i) pool.release_slot(ids[i]);
    for (auto& result : results) CHECK(result.get() == 4);
    CHECK_FALSE(pool.has_waiters(rx));
    pool.release_remote_peer_slots(peer);
    CHECK(pool.acquire_slots(rx, 16, ids, Clock::now()) == 16);
}

TEST_CASE("RDMA shared completion credits isolate stalled peers and restore partial posts") {
    auto rail  = std::make_shared<RdmaReadCredits::Rail>(64);
    auto quota = std::make_shared<std::uint32_t>(32);
    RdmaReadCredits stalled(rail, quota), healthy(rail, std::make_shared<std::uint32_t>(48));
    stalled.add_qp(11, 1024);
    stalled.add_qp(12, 1024);
    healthy.add_qp(21, 1024);
    const auto batch = stalled.acquire_batch(32);
    REQUIRE(batch);
    CHECK(batch->wr_count == 32);
    CHECK(batch->cqe_count == 2);
    CHECK_FALSE(stalled.acquire_batch(1));
    REQUIRE(healthy.acquire_batch(32));
    CHECK_FALSE(healthy.acquire_batch(1));
    healthy.release_batch(21, 16, 1);
    auto more = healthy.acquire_batch(32);
    REQUIRE(more);
    CHECK(more->wr_count == 16);
    CHECK(more->cqe_count == 1);
    healthy.release_batch(21, 32, 2);
    // Nineteen accepted, including one signaled group and three unsignaled reads.
    stalled.release_batch(11, 13, 1);
    stalled.release_batch(11, 16, 1);
    CHECK(*quota == 29);
    stalled.release_fenced();
    CHECK(*quota == 32);
    CHECK(rail->cq == 64);
    CHECK(rail->flush == 64);
}

TEST_CASE("TCP fixed workers preserve per-peer ordering over sixteen sockets and a 1 MiB pool") {
    using namespace std::chrono_literals;
    constexpr unsigned peers     = 16;
    constexpr std::size_t stride = 640U << 10;
    std::vector<std::byte> src(stride * peers), dst(src.size()), expected(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<std::byte>((i * 29) % 251);
    model::PdTransferConfig cfg;
    cfg.transfer_backends = {"tcp"};
    cfg.data_bind_host = cfg.advertised_host = "127.0.0.1";
    cfg.staging_ring_mb                      = 1;
    cfg.max_concurrent_staged_lanes          = 2;
    PdTransferHub p(cfg), d(cfg);
    p.register_arenas({}, {src.data(), src.size(), MemoryKind::HostPinned}, {});
    d.register_arenas({}, {dst.data(), dst.size(), MemoryKind::HostPinned}, {});
    constexpr auto tier = context::StorageTier::Host;
    const TransferPeerKey local{144, 2, 0};
    for (unsigned i = 0; i < peers; ++i) {
        const TransferPeerKey key{i + 1, 1, 0};
        auto offer = d.prepare_connect_offer(local, key, tier);
        REQUIRE(d.connect_peer(local, key, tier, p.accept_peer(key, local, tier, offer)) == "tcp");
    }
    std::set<std::uint64_t> tickets;
    for (unsigned i = 0; i < peers; ++i) {
        const TransferPeerKey key{i + 1, 1, 0};
        const std::size_t base = stride * i;
        for (const TransferOp& op : {TransferOp{base, base, stride},
                                     TransferOp{base + 17, base + 3, 377, 480, 544, 1024}}) {
            auto t = d.submit_batch(key, tier, TransferDirection::ReadFromRemote, {&op, 1});
            REQUIRE(tickets.insert(t.id).second);
            for (std::size_t row = 0; row < op.height; ++row)
                std::memcpy(expected.data() + op.dst_offset + row * op.dst_pitch,
                            src.data() + op.src_offset + row * op.src_pitch, op.bytes);
        }
    }
    auto end = std::chrono::steady_clock::now() + 5s;
    std::vector<CompletedTransfer> done;
    while (done.size() < peers * 2 && std::chrono::steady_clock::now() < end) {
        d.poll_completions(done);
        std::this_thread::yield();
    }
    REQUIRE(done.size() == peers * 2);
    for (const auto& c : done) {
        CHECK(c.ok);
        CHECK(c.remote_retired);
        CHECK(tickets.erase(c.ticket.id) == 1);
    }
    CHECK(p.reserved_host_bytes() == (1U << 20));
    CHECK(d.reserved_host_bytes() == (1U << 20));
    CHECK(std::memcmp(dst.data(), expected.data(), dst.size()) == 0);
}

namespace {
struct OfferCounts {
    std::atomic<unsigned> prepared{}, aborted{};
    std::promise<void> entered, release;
};

struct OfferProbe : DrainProbe {
    explicit OfferProbe(std::shared_ptr<OfferCounts> counts) : counts_(std::move(counts)) {}

    std::shared_ptr<OfferCounts> counts_;

    TransferWindowHandle register_arena(MemorySpan span, Hash128 abi) override {
        return {1, span, abi};
    }

    std::vector<std::byte> prepare_connect_offer(const TransferPeerKey&, const TransferPeerKey&,
                                                 TransferWindowHandle, TransferQoS) override {
        ++counts_->prepared;
        return {std::byte{42}};
    }

    void abort_pending_offer(const TransferPeerKey&) override { ++counts_->aborted; }

    void connect_peer(const TransferPeerKey&, const TransferPeerKey&, std::span<const std::byte>,
                      TransferQoS) override {
        counts_->entered.set_value();
        counts_->release.get_future().wait_for(std::chrono::seconds(3));
    }
};

struct OfferPlugin : TransferBackendPlugin {
    explicit OfferPlugin(std::string_view n) : label(n) {}

    std::string_view label;
    std::shared_ptr<OfferCounts> counts = std::make_shared<OfferCounts>();

    std::string_view name() const noexcept override { return label; }

    int priority_for(const RankWindowDescriptor&,
                     const RankWindowDescriptor&) const noexcept override {
        return -1;
    }

    std::unique_ptr<TransferBackend> create() const override {
        return std::make_unique<OfferProbe>(counts);
    }
};
} // namespace

TEST_CASE("Hub filters losing offers, cancels only pending work and polls during connect") {
    using namespace std::chrono_literals;
    auto first     = std::make_shared<OfferPlugin>("first");
    auto second    = std::make_shared<OfferPlugin>("second");
    auto& registry = TransferBackendRegistry::instance();
    registry.register_plugin(first);
    registry.register_plugin(second);
    model::PdTransferConfig cfg;
    cfg.transfer_backends = {"first", "second"};
    std::byte b{};
    PdTransferHub d(cfg), p(cfg);
    for (auto* hub : {&p, &d}) {
        hub->register_arenas({&b, 1, MemoryKind::HostPinned}, {}, {});
        CHECK(hub->reserved_host_bytes() == 0);
    }
    TransferPeerKey local{1, 1, 0}, remote{2, 1, 0};
    constexpr auto tier = context::StorageTier::Device;
    auto caps           = p.export_transport_caps();
    auto winner         = d.select_preferred_backend(tier, caps);
    REQUIRE(winner == "first");
    CHECK(d.select_preferred_backend(tier, caps, {&winner, 1}) == "second");
    (void)d.prepare_connect_offer(local, remote, tier, {}, winner);
    d.abort_pending_offer(remote, tier);
    d.abort_pending_offer(remote, tier);
    CHECK(first->counts->aborted.load() == 1);
    auto offer   = d.prepare_connect_offer(local, remote, tier, {}, winner);
    auto answer  = p.accept_peer(remote, local, tier, offer);
    auto started = first->counts->entered.get_future();
    auto connecting =
        std::async(std::launch::async, [&] { return d.connect_peer(local, remote, tier, answer); });
    REQUIRE(started.wait_for(1s) == std::future_status::ready);
    auto polling = std::async(std::launch::async, [&] {
        std::vector<CompletedTransfer> done;
        for (unsigned i = 0; i < 1000; ++i) d.poll_completions(done);
    });
    CHECK(polling.wait_for(500ms) == std::future_status::ready);
    first->counts->release.set_value();
    CHECK(connecting.get() == winner);
    d.abort_pending_offer(remote, tier);
    CHECK(first->counts->prepared.load() == 2);
    CHECK(first->counts->aborted.load() == 1);
    CHECK(second->counts->prepared.load() == 0);
}
