#include <doctest.h>

#include "ninfer/comm/collective.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/engine/background.h"
#include "ninfer/engine/local_transfer_submitter.h"
#include "ninfer/hash.h"
#include "ninfer/model/pd_transfer.h"

#include <atomic>
#include <set>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

__global__ void fill_pattern_kernel(std::uint32_t* ptr, std::uint32_t count, std::uint32_t seed) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) { ptr[idx] = seed ^ (idx * 2654435761u); }
}

} // namespace

TEST_CASE("NoopCollectiveGroup executes real GPU async copy when out-of-place") {
    ninfer::DeviceContext ctx(0);
    auto exec = ctx.compute_view();

    ninfer::model::GroupDescription desc;
    desc.id      = 1;
    desc.members = {0};
    auto group   = ninfer::comm::make_noop_collective_group(desc);

    constexpr std::size_t kCount = 256;
    ninfer::DeviceBuffer src(0, kCount * sizeof(std::uint32_t));
    ninfer::DeviceBuffer dst(0, kCount * sizeof(std::uint32_t));
    dst.fill(0);
    fill_pattern_kernel<<<4, 64, 0, cuda_stream_of(ctx)>>>(reinterpret_cast<std::uint32_t*>(src.data()),
                                                    static_cast<std::uint32_t>(kCount), 0x12345678u);

    ninfer::comm::CollectiveCall call{ninfer::comm::Collective::AllReduce, ninfer::DType::U32,
                                      kCount, ninfer::comm::Reduction::Sum, 0};
    group->enqueue(call, src.span(), dst.span(), &exec);
    ctx.synchronize();

    std::vector<std::uint32_t> a(kCount), b(kCount);
    src.copy_to_host(a.data(), kCount * sizeof(std::uint32_t));
    dst.copy_to_host(b.data(), kCount * sizeof(std::uint32_t));
    CHECK(a == b);
}

TEST_CASE("LocalCopyTransferSubmitter async DemoteD2H and PromoteH2D with HostTransferPacer") {
    ninfer::DeviceContext ctx(0);

    // Allocate 8 MiB Device ArenaBacking and 4 MiB HostPinned ArenaBacking.
    constexpr std::size_t kPageBytes = std::size_t{512} * 1024; // 512 KiB per page
    ninfer::ArenaBacking dev_arena(ninfer::MemoryKind::Device, 0, std::size_t{8} * 1024 * 1024);
    ninfer::ArenaBacking host_arena(ninfer::MemoryKind::HostPinned, -1,
                                    std::size_t{4} * 1024 * 1024);
    dev_arena.zero_fill();
    host_arena.zero_fill();

    // Populate 6 distinct 512 KiB pages on GPU (3 MiB total).
    const std::uint32_t words_per_page = static_cast<std::uint32_t>(kPageBytes / sizeof(std::uint32_t));
    for (std::uint32_t p = 0; p < 6; ++p) {
        auto* page_ptr = reinterpret_cast<std::uint32_t*>(dev_arena.data() + p * kPageBytes);
        fill_pattern_kernel<<<(words_per_page + 255) / 256, 256, 0, cuda_stream_of(ctx)>>>(
            page_ptr, words_per_page, 0xa5000000u + p * 17u);
    }
    ctx.synchronize();

    // Reference hashes from GPU initial pages.
    std::vector<ninfer::Hash128> ref_hashes(6);
    std::vector<std::byte> tmp(kPageBytes);
    for (std::uint32_t p = 0; p < 6; ++p) {
        ninfer::copy_bytes(ninfer::MemorySpan{tmp.data(), kPageBytes, ninfer::MemoryKind::Cpu, -1},
                           dev_arena.span().subspan(p * kPageBytes, kPageBytes),
                           ctx.transfer_view());
        ref_hashes[p] = ninfer::hash128(tmp);
    }

    // Wire LocalDmaTransferEngine -> LocalCopyTransferSubmitter -> Stage I AsyncBackgroundPlane.
    ninfer::comm::LocalDmaTransferEngine dma(ctx, dev_arena.span(), host_arena.span(), 64);
    ninfer::engine::LocalCopyTransferSubmitter submitter(dma);

    ninfer::engine::HostTransferPacerConfig pacer_cfg;
    pacer_cfg.enabled             = true;
    pacer_cfg.max_bytes_per_tick  = std::size_t{1} * 1024 * 1024; // 1 MiB per tick (2 pages)
    pacer_cfg.max_in_flight_bytes = std::size_t{2} * 1024 * 1024; // 2 MiB max in-flight

    ninfer::engine::AsyncBackgroundPlane bg(pacer_cfg, &submitter, 64);

    // 1. Simulate L2 ExpertCache busy: HostTransferPacer must yield!
    bg.pacer().set_l2_offload_busy(true);
    for (std::uint32_t p = 0; p < 6; ++p) {
        ninfer::engine::BgTransferJob job;
        job.kind         = ninfer::engine::BgJobKind::DemoteCopy;
        job.job_id       = 100 + p;
        job.migration_id = p + 1;
        job.total_bytes  = kPageBytes;
        job.copies.push_back(ninfer::context::TransferCopy{
            ninfer::context::StorageTier::Device, ninfer::context::StorageTier::Host, 0,
            p * kPageBytes, p * kPageBytes, kPageBytes});
        REQUIRE(bg.enqueue(std::move(job)));
    }
    (void)bg.pump_once(1);
    CHECK(bg.pacer().yielded_count() >= 1);
    CHECK(dma.completed_jobs() == 0);

    // 2. Release L2 busy flag and pump until all 6 DemoteD2H jobs complete under pacing.
    bg.pacer().set_l2_offload_busy(false);
    std::vector<std::uint64_t> demoted_ids;
    for (int tick = 0; tick < 200 && demoted_ids.size() < 6; ++tick) {
        (void)bg.pump_once(static_cast<std::uint64_t>(tick + 2));
        ninfer::engine::BgEvent ev{};
        while (bg.poll_event(ev)) {
            if (ev.kind == ninfer::engine::BgEventKind::TransferCompleted) {
                CHECK(ev.ok);
                CHECK(ev.bytes_moved == kPageBytes);
                demoted_ids.push_back(ev.job_id);
            }
        }
        if (demoted_ids.size() < 6) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    REQUIRE(demoted_ids.size() == 6);
    CHECK(bg.pacer().throttled_count() >= 1);
    CHECK(bg.pacer().in_flight_bytes() == 0);

    // Verify HostPinned Arena holds exact bit-for-bit bytes of all 6 pages.
    for (std::uint32_t p = 0; p < 6; ++p) {
        const auto h = ninfer::hash128({host_arena.data() + p * kPageBytes, kPageBytes});
        CHECK(h == ref_hashes[p]);
    }

    // 3. PromoteH2D pages 0..3 back to Device Arena upper region [4 MiB .. 6 MiB).
    constexpr std::uint64_t kUpperBase = std::size_t{4} * 1024 * 1024;
    for (std::uint32_t p = 0; p < 4; ++p) {
        ninfer::engine::BgTransferJob job;
        job.kind         = ninfer::engine::BgJobKind::PromoteCopy;
        job.job_id       = 200 + p;
        job.migration_id = 100 + p;
        job.total_bytes  = kPageBytes;
        job.copies.push_back(ninfer::context::TransferCopy{
            ninfer::context::StorageTier::Host, ninfer::context::StorageTier::Device, 0,
            p * kPageBytes, kUpperBase + p * kPageBytes, kPageBytes});
        REQUIRE(bg.enqueue(std::move(job)));
    }
    std::vector<std::uint64_t> promoted_ids;
    for (int tick = 0; tick < 200 && promoted_ids.size() < 4; ++tick) {
        (void)bg.pump_once(static_cast<std::uint64_t>(1000 + tick));
        ninfer::engine::BgEvent ev{};
        while (bg.poll_event(ev)) {
            if (ev.kind == ninfer::engine::BgEventKind::TransferCompleted) {
                CHECK(ev.ok);
                promoted_ids.push_back(ev.job_id);
            }
        }
        if (promoted_ids.size() < 4) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    REQUIRE(promoted_ids.size() == 4);
    CHECK(dma.completed_jobs() == 10);
    CHECK(dma.completed_bytes() == 10 * kPageBytes);
    CHECK(dma.in_flight_count() == 0);

    // Read back promoted Device pages and verify exact bit-for-bit equality!
    for (std::uint32_t p = 0; p < 4; ++p) {
        ninfer::copy_bytes(ninfer::MemorySpan{tmp.data(), kPageBytes, ninfer::MemoryKind::Cpu, -1},
                           dev_arena.span().subspan(kUpperBase + p * kPageBytes, kPageBytes),
                           ctx.transfer_view());
        CHECK(ninfer::hash128(tmp) == ref_hashes[p]);
    }
}


TEST_CASE("L1 probe_device_fabric and DirectIpc locality priority") {
    const auto& fabric = ninfer::probe_device_fabric(0);
    CHECK(fabric.device_id == 0);
    CHECK(fabric.gpu_uuid.size() == 32U);
    CHECK_FALSE(fabric.pci_bus_id.empty());
    CHECK(fabric.p2p_clique_id != 0U);

    const auto loc = ninfer::derive_default_locality(fabric);
    CHECK(loc.clique_id == fabric.p2p_clique_id);

    auto dipc = ninfer::comm::TransferBackendRegistry::instance().find("direct_ipc");
    REQUIRE(dipc != nullptr);
    ninfer::comm::RankWindowDescriptor a{};
    ninfer::comm::RankWindowDescriptor b{};
    a.memory_kind = ninfer::MemoryKind::Device;
    b.memory_kind = ninfer::MemoryKind::Device;
    a.locality    = ninfer::Locality{10U, 0U, 100U, 0U};
    b.locality    = ninfer::Locality{10U, 0U, 100U, 0U};
    CHECK(dipc->priority_for(a, b) > 0);
    // Different clique_id on same node must decline direct_ipc.
    b.locality.clique_id = 200U;
    CHECK(dipc->priority_for(a, b) < 0);
    // Different node_id must decline direct_ipc.
    b.locality = ninfer::Locality{11U, 0U, 100U, 0U};
    CHECK(dipc->priority_for(a, b) < 0);
    // Host memory must decline direct_ipc.
    b.locality    = a.locality;
    b.memory_kind = ninfer::MemoryKind::HostPinned;
    CHECK(dipc->priority_for(a, b) < 0);
}

TEST_CASE("Direct IPC refuses to certify drain after exporting a live arena") {
    using namespace ninfer;
    using namespace ninfer::comm;
    const auto plugin = TransferBackendRegistry::instance().find("direct_ipc");
    REQUIRE(plugin);
    DeviceBuffer arena(0, 4096);
    auto server = plugin->create();
    auto client = plugin->create();
    const TransferPeerKey src{10, 3, 0}, dst{11, 4, 1};
    TransferWindowHandle window;
    try {
        window = server->register_arena(arena.span(), {});
    } catch (const ArenaUnsupported&) {
        // WDDM cannot export CUDA IPC. A refused registration must leave no reader.
        REQUIRE(probe_device_fabric(0).wsl2_wddm);
        CHECK(server->disconnect_inbound(11, 4) == model::InboundDrainStatus::Drained);
        return;
    }
    const auto offer = client->prepare_connect_offer(dst, src, window);
    const auto answer = server->accept_peer(src, dst, window, offer);
    client->connect_peer(dst, src, answer);
    CHECK(server->disconnect_inbound(11, 4) == model::InboundDrainStatus::Pending);
    CHECK(server->disconnect_inbound(11, 5) == model::InboundDrainStatus::Drained);
    client->disconnect_peer(src, std::chrono::steady_clock::now() + std::chrono::seconds(1));
    // Local importer cleanup is not communicated to the exporter by this protocol.
    CHECK(server->disconnect_inbound(11, 4) == model::InboundDrainStatus::Pending);
    server->unregister_arena(window);
}

namespace {
std::atomic<unsigned> events_created{};
}

#define NINFER_WRAP_CONCAT_IMPL(a, b) a##b
#define NINFER_WRAP_CONCAT(a, b)      NINFER_WRAP_CONCAT_IMPL(a, b)

extern "C" cudaError_t
NINFER_WRAP_CONCAT(__real_, cudaEventCreateWithFlags)(cudaEvent_t*, unsigned);

extern "C" cudaError_t
NINFER_WRAP_CONCAT(__wrap_, cudaEventCreateWithFlags)(cudaEvent_t* event, unsigned flags) {
    auto status = NINFER_WRAP_CONCAT(__real_, cudaEventCreateWithFlags)(event, flags);
    if (status == cudaSuccess) ++events_created;
    return status;
}

#undef NINFER_WRAP_CONCAT
#undef NINFER_WRAP_CONCAT_IMPL

TEST_CASE("Direct IPC saturates a fixed pool without losing tickets or allocating events") {
    using namespace ninfer;
    using namespace ninfer::comm;
    const auto plugin = TransferBackendRegistry::instance().find("direct_ipc");
    REQUIRE(plugin);
    for (unsigned submissions : {64U, 400U}) {
        CAPTURE(submissions);
        model::PdTransferConfig cfg;
        if (submissions == 64) cfg.max_inflight_ipc_transfers = 8;
        auto server = plugin->create(), client = plugin->create();
        client->configure(cfg);
        constexpr std::size_t slice = 4096;
        std::vector<std::byte> expected(slice * submissions), actual(expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
            expected[i] = static_cast<std::byte>((i * 37 + i / slice) % 251);
        DeviceBuffer src(0, expected.size()), dst(0, expected.size());
        src.copy_from_host(expected.data(), expected.size());
        dst.fill(0);
        const auto before = events_created.load();
        client->prepare_pools(0, nullptr);
        CHECK(events_created.load() - before == (submissions == 64 ? 8U : 256U));
        TransferWindowHandle source;
        try {
            source = server->register_arena(src.span(), {});
        } catch (const ArenaUnsupported&) {
            REQUIRE(probe_device_fabric(0).wsl2_wddm);
            CHECK(server->disconnect_inbound(2, 1) == model::InboundDrainStatus::Drained);
            continue;
        }
        auto target = client->register_arena(dst.span(), {});
        const TransferPeerKey p{1, 1, 0}, d{2, 1, 0};
        auto offer = client->prepare_connect_offer(d, p, target);
        client->connect_peer(d, p, server->accept_peer(p, d, source, offer));
        const auto allocated = events_created.load();
        std::set<std::uint64_t> outstanding;
        for (unsigned i = 0; i < submissions; ++i) {
            const TransferOp op{i * slice, i * slice, slice};
            auto t = client->submit_batch(p, target, TransferDirection::ReadFromRemote, {&op, 1});
            REQUIRE(outstanding.insert(t.id).second);
        }
        std::vector<CompletedTransfer> done;
        auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (done.size() < submissions && std::chrono::steady_clock::now() < end)
            client->poll_completions(done);
        CHECK(events_created.load() == allocated);
        REQUIRE(done.size() == submissions);
        for (auto& c : done) {
            CHECK(c.ok);
            CHECK(c.remote_retired);
            CHECK(c.bytes == slice);
            CHECK(outstanding.erase(c.ticket.id) == 1);
        }
        dst.copy_to_host(actual.data(), actual.size());
        CHECK(actual == expected);
        client->disconnect_peer(p, end);
        client->unregister_arena(target);
        server->unregister_arena(source);
    }
}

TEST_CASE("TCP device arenas preserve strided bytes through shared double buffers") {
    using namespace ninfer;
    using namespace ninfer::comm;
    model::PdTransferConfig cfg;
    cfg.transfer_backends = {"tcp"};
    cfg.data_bind_host = cfg.advertised_host = "127.0.0.1";
    cfg.staging_ring_mb                      = 1;
    cfg.max_concurrent_staged_lanes          = 2;
    bool loopback = false;
    SUBCASE("two pooled endpoints") {}
    SUBCASE("one lane shared by both directions on a single endpoint") {
        loopback = true;
        cfg.max_concurrent_staged_lanes = 1;
    }
    constexpr std::size_t bytes              = 3U << 20;
    std::vector<std::byte> input(bytes), expected(bytes), actual(bytes);
    for (std::size_t i = 0; i < bytes; ++i) input[i] = static_cast<std::byte>((i * 17 + 3) % 251);
    DeviceBuffer src(0, loopback ? 2 * bytes : bytes), dst(0, bytes);
    src.fill(0);
    src.copy_from_host(input.data(), bytes);
    dst.fill(0);
    device_synchronize(0);
    PdTransferHub server(cfg), receiver(cfg);
    auto& client = loopback ? server : receiver;
    server.prepare_pools(0);
    if (!loopback) client.prepare_pools(0);
    const auto allocated = events_created.load();
    server.register_arenas(src.span(), {}, {});
    if (!loopback) client.register_arenas(dst.span(), {}, {});
    CHECK(server.reserved_host_bytes() == (1U << 20));
    CHECK(client.reserved_host_bytes() == (1U << 20));
    const TransferPeerKey p{42, 1, 0}, d{43, 1, 0};
    constexpr auto tier = context::StorageTier::Device;
    auto offer          = client.prepare_connect_offer(d, p, tier);
    REQUIRE(client.connect_peer(d, p, tier, server.accept_peer(p, d, tier, offer)) == "tcp");
    TransferOp ops[] = {{1024, 8, 500003}, {600000, 700000, 415, 480, 512, 4096}};
    for (const auto& op : ops)
        for (std::size_t r = 0; r < op.height; ++r)
            std::memcpy(expected.data() + op.dst_offset + r * op.dst_pitch,
                        input.data() + op.src_offset + r * op.src_pitch, op.bytes);
    if (loopback) for (auto& op : ops) op.dst_offset += bytes;
    auto ticket = client.submit_batch(p, tier, TransferDirection::ReadFromRemote, ops);
    std::vector<CompletedTransfer> done;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (done.empty() && std::chrono::steady_clock::now() < end) {
        client.poll_completions(done);
        std::this_thread::yield();
    }
    REQUIRE(done.size() == 1);
    CHECK(done.front().ticket == ticket);
    REQUIRE(done.front().ok);
    CHECK(done.front().remote_retired);
    CHECK(events_created.load() == allocated);
    if (loopback) src.copy_to_host(actual.data(), bytes, bytes);
    else dst.copy_to_host(actual.data(), bytes);
    CHECK(std::memcmp(actual.data(), expected.data(), bytes) == 0);
}
