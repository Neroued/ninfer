#include <doctest.h>

#include "common/parallel_weights.h"
#include "eplb/slot_pack_kernels.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/eplb/transfer_channel.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace {
using ninfer::DeviceBuffer;
using ninfer::DeviceContext;
using ninfer::StreamDomain;
using ninfer::MemoryKind;
namespace distributed = ninfer::distributed;
using namespace ninfer::eplb;
using namespace std::chrono_literals;
using Bytes                  = std::vector<std::byte>;
constexpr std::size_t kChunk = 2ULL << 20;

TEST_CASE("Startup tax probes cross the highest locality tier without incast") {
    struct Case { unsigned size, node_width, clique_width, distance; };
    for (const auto [size, node, clique, distance] :
         {Case{16, 16, 4, 8}, Case{8, 8, 4, 4}, Case{16, 8, 4, 8}, Case{2, 1, 1, 1},
          Case{12, 12, 4, 4}, Case{8, 8, 8, 1}}) {
        TransferChannelConfig cfg;
        cfg.ep_size = size;
        for (unsigned i = 0; i < size; ++i)
            cfg.ep_peer_localities.push_back({i / node, 0, i / clique, 0});
        std::vector<unsigned> readers(size);
        for (cfg.ep_rank = 0; cfg.ep_rank < size; ++cfg.ep_rank) {
            const auto peer = detail::select_probe_peer(cfg);
            REQUIRE(peer == (cfg.ep_rank + distance) % size);
            ++readers[peer];
        }
        CHECK(*std::max_element(readers.begin(), readers.end()) == 1);
    }
}

struct Slots {
    ExpertSlotPayload payload;
    DeviceBuffer storage;
    Bytes original;

    Slots(std::uint32_t rank, std::initializer_list<std::size_t> sizes) {
        payload.slot_count = 3;
        payload.device_id  = 0;
        for (auto bytes : sizes) payload.slot_bytes += bytes;
        storage = DeviceBuffer(0, 3 * (payload.slot_bytes + sizes.size() * 32));
        original.resize(storage.size());
        std::size_t pos = 0;
        for (auto bytes : sizes) {
            const auto stride                     = ((bytes + 15) & ~std::size_t{15}) + 16;
            payload.planes[payload.plane_count++] = {storage.data() + pos, stride, bytes,
                                                     MemoryKind::Device, 0};
            pos += stride * 3;
        }
        for (std::size_t i = 0; i < original.size(); ++i)
            original[i] = static_cast<std::byte>((i * 37 + i / 113 + rank * 47) % 251);
        storage.copy_from_host(original.data(), original.size());
    }

    Bytes snapshot() const {
        Bytes bytes(storage.size());
        storage.copy_to_host(bytes.data(), bytes.size());
        return bytes;
    }

    void replace(Bytes& dst, unsigned to, const Bytes& src, unsigned from) const {
        for (const auto& p : std::span(payload.planes).first(payload.plane_count))
            std::memcpy(dst.data() + (p.slot_ptr(to) - storage.data()),
                        src.data() + (p.slot_ptr(from) - storage.data()), p.exact_bytes);
    }
};

TEST_CASE("slot packet preserves exact EXL3 transforms, unaligned tails and matrix scalars") {
    DeviceContext ctx(0);
    const auto roundtrip = [&](std::initializer_list<std::size_t> sizes) {
        Slots slots(0, sizes);
        const auto& p = slots.payload;
        DeviceBuffer packet(0, p.slot_bytes);
        pack_expert_slot_async(p, 1, packet.data(), ctx.transfer_view());
        unpack_expert_slot_async(packet.data(), p, 2, ctx.transfer_view());
        ctx.synchronize(StreamDomain::Transfer);
        Bytes expected = slots.original;
        slots.replace(expected, 2, slots.original, 1);
        CHECK(slots.snapshot() == expected);
        Bytes flat(p.slot_bytes);
        packet.copy_to_host(flat.data(), flat.size());
        std::size_t pos = 0;
        for (const auto& plane : std::span(p.planes).first(p.plane_count)) {
            CHECK(std::memcmp(flat.data() + pos,
                              slots.original.data() + (plane.slot_ptr(1) - slots.storage.data()),
                              plane.exact_bytes) == 0);
            pos += plane.exact_bytes;
        }
    };
    constexpr auto codes = 512 * 256 * 3 / 8;
    roundtrip({codes, 1024, 512, codes, 1024, 512, codes, 512, 1024});
    roundtrip({8196, 64, 512, 4, 4097, 129, 513, 4, 16383, 256, 2048, 4});
}

void finish(ExpertTransferChannel& channel, std::uint64_t id, std::size_t min_steps) {
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    std::size_t steps   = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        const auto status = channel.poll_status(id);
        if (status == TransferJobStatus::Ready) {
            REQUIRE(steps >= min_steps);
            return;
        }
        INFO(channel.last_error());
        REQUIRE(status == TransferJobStatus::InProgress);
        channel.step_budget_advance();
        ++steps;
        std::this_thread::sleep_for(100us);
    }
    FAIL("EPLB transfer timed out");
}

TEST_CASE("loopback budgets one chunk per step, handles eviction, commit and abort") {
    DeviceContext ctx(0);
    Slots slots(0, {2 * kChunk + 16, 256, 512, 4});
    TransferChannelConfig cfg;
    cfg.max_slot_bytes = slots.payload.slot_bytes;
    cfg.max_rx_slots   = 2;
    auto ch            = make_expert_transfer_channel(cfg, ctx);
    ch->register_layer(5, slots.payload);
    const auto stride = (cfg.max_slot_bytes + 255) & ~std::size_t{255};
    CHECK(ch->staging_device_bytes() == 3 * stride + 64);
    EplbMigrationPlan plan;
    plan.layer_id = 5;
    plan.plan_id  = 1;
    plan.moves    = {{EplbMoveKind::EvictReplica, 0, 0, 0, 0, 0, 2}};
    REQUIRE(ch->submit_plan(plan));
    CHECK(ch->poll_status(1) == TransferJobStatus::Ready);
    ch->wait_unpack_on_compute(1, ctx.compute_view());
    plan.plan_id = 2;
    plan.moves   = {{EplbMoveKind::SwapPrimary, 0, 0, 0, 1, 0, 1}};
    REQUIRE(ch->submit_plan(plan));
    CHECK_FALSE(ch->submit_plan(plan));
    finish(*ch, 2, 6);
    CHECK(slots.snapshot() == slots.original);
    ch->abort_plan(2);
    CHECK(ch->poll_status(2) == TransferJobStatus::Idle);
    CHECK(slots.snapshot() == slots.original);
    plan.plan_id = 3;
    REQUIRE(ch->submit_plan(plan));
    finish(*ch, 3, 6);
    ch->wait_unpack_on_compute(3, ctx.compute_view());
    ctx.synchronize();
    Bytes expected = slots.original;
    slots.replace(expected, 0, slots.original, 1);
    slots.replace(expected, 1, slots.original, 0);
    CHECK(slots.snapshot() == expected);

    plan.plan_id = 4;
    plan.moves   = {{EplbMoveKind::Replicate, 1, 0, 0, 0, 0, 2}};
    REQUIRE(ch->submit_plan(plan));
    ctx.synchronize(StreamDomain::Transfer);
    for (int i = 0; i < 2; ++i) {
        ch->step_budget_advance();
        ctx.synchronize(StreamDomain::Transfer);
        CHECK(ch->poll_status(4) == TransferJobStatus::InProgress);
    }
    for (int i = 0; i < 10; ++i) CHECK(ch->poll_status(4) == TransferJobStatus::InProgress);
    ch->step_budget_advance();
    ctx.synchronize(StreamDomain::Transfer);
    CHECK(ch->poll_status(4) == TransferJobStatus::InProgress);
    ctx.synchronize(StreamDomain::Transfer);
    CHECK(ch->poll_status(4) == TransferJobStatus::Ready);
    ch->wait_unpack_on_compute(4, ctx.compute_view());
    ctx.synchronize();
    slots.replace(expected, 2, slots.original, 1);
    CHECK(slots.snapshot() == expected);
}

void run_rank(std::uint32_t rank, const std::string& address, std::uint16_t port, bool remote) {
    distributed::BootstrapClient bootstrap;
    bootstrap.connect(address, port, rank, 97);
    DeviceContext ctx(0);
    Slots slots(rank, {kChunk, 1024, 4096, 4, kChunk, 4096, 512, 4});
    TransferChannelConfig cfg;
    cfg.ep_rank              = rank;
    cfg.ep_size              = 2;
    cfg.ep_peer_global_ranks = {7, 9};
    cfg.max_slot_bytes       = slots.payload.slot_bytes;
    cfg.max_rx_slots         = 2;
    cfg.transfer_group_id    = 12;
    cfg.all_peers_same_node  = !remote;
    cfg.endpoint_exchange    = [&](auto gid, auto size, auto peer, auto data, int timeout) {
        return bootstrap.exchange_group_endpoints(gid, size, peer, data, timeout);
    };
    auto ch = make_expert_transfer_channel(cfg, ctx);
    CHECK(ch->has_cross_node_peers() == remote);
    ch->register_layer(3, slots.payload);
    bootstrap.barrier(9);
    const auto compute        = ctx.compute_view();
    const double measured_tax = ch->warmup_and_measure_slot_tax_us(slots.payload.slot_bytes, &compute);
    CHECK(measured_tax >= 10.0);
    bootstrap.barrier(90);
    EplbMigrationPlan plan;
    plan.plan_id  = 11;
    plan.layer_id = 3;
    plan.moves    = {{EplbMoveKind::SwapPrimary, 0, 0, 0, 3, 1, 1},
                     {EplbMoveKind::Replicate, 3, 0, 0, 0, 1, 2}};
    REQUIRE(ch->submit_plan(plan));
    for (int i = 0; i < 16; ++i) {
        ch->step_budget_advance();
        std::this_thread::sleep_for(100us);
    }
    ch->abort_plan(11);
    CHECK(ch->poll_status(11) == TransferJobStatus::Idle);
    bootstrap.barrier(10);
    plan.plan_id = 12;
    REQUIRE(ch->submit_plan(plan));
    finish(*ch, 12, rank ? 6 : 3);
    bootstrap.barrier(11);
    ch->wait_unpack_on_compute(12, ctx.compute_view());
    ctx.synchronize();
    auto expected = slots.original;
    Bytes other(slots.original.size());
    for (std::size_t j = 0; j < other.size(); ++j)
        other[j] = static_cast<std::byte>((j * 37 + j / 113 + (1 - rank) * 47) % 251);
    slots.replace(expected, rank, other, 1 - rank);
    if (rank) slots.replace(expected, 2, slots.original, 1);
    CAPTURE(rank);
    CAPTURE(slots.payload.slot_bytes);
    CHECK(slots.snapshot() == expected);
    bootstrap.barrier(12);

    // Slot 2 on rank 1 is a live replica of expert 3 until the global commit.
    // Replace it with expert 1 from rank 0, first aborting a completed transfer.
    plan.moves = {{EplbMoveKind::EvictReplica, 3, 0, 0, 0, 1, 2},
                  {EplbMoveKind::Replicate, 1, 0, 1, 0, 1, 2}};
    for (auto id : {13U, 14U}) {
        plan.plan_id = id;
        REQUIRE(ch->submit_plan(plan));
        finish(*ch, id, rank ? 3 : 0);
        CHECK(slots.snapshot() == expected);
        bootstrap.barrier(2 * id);
        if (id == 13) {
            ch->abort_plan(id);
        } else {
            ch->wait_unpack_on_compute(id, ctx.compute_view());
            ctx.synchronize();
            if (rank) slots.replace(expected, 2, other, 1);
        }
        CHECK(slots.snapshot() == expected);
        bootstrap.barrier(2 * id + 1);
    }
}

TEST_CASE("two EP ranks exchange paced swap and replica packets through the negotiated hub") {
    ninfer::log::set_level(ninfer::log::Level::Debug);
    const auto* host = std::getenv("NINFER_EPLB_TEST_HOST");
    const auto* peer = std::getenv("NINFER_EPLB_TEST_RANK");
    if (host && peer) {
        const auto rank              = static_cast<std::uint32_t>(std::stoul(peer));
        constexpr std::uint16_t port = 29667;
        std::unique_ptr<distributed::BootstrapCoordinator> server;
        if (!rank) {
            server = std::make_unique<distributed::BootstrapCoordinator>(host, port, 2, 97);
            server->start();
        }
        run_rank(rank, host, port, true);
    } else {
        distributed::BootstrapCoordinator server("127.0.0.1", 0, 2, 97);
        server.start();
        auto other =
            std::async(std::launch::async, run_rank, 1U, "127.0.0.1", server.bound_port(), false);
        run_rank(0, "127.0.0.1", server.bound_port(), false);
        other.get();
    }
}
} // namespace

namespace ninfer::models::common {
namespace {
struct ExpertFile {
    using Bytes                = std::vector<std::byte>;
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("ninfer-gpu-bank-" + std::to_string(::getpid()) + ".ninfer");
    std::vector<model::WeightParamSpec> specs;
    std::vector<Bytes> weights;
    std::size_t capacity = 0, primary_bytes = 0;

    ExpertFile(QType format, QuantLayout layout, bool split) {
        std::ostringstream tensors, bindings;
        model::ShardingRule rule;
        rule.kind        = model::ShardingKind::ExpertSharded;
        rule.num_experts = 6;
        Bytes payload;
        const auto add = [&](std::string name, std::uint64_t rows, std::uint64_t cols) {
            const auto id = static_cast<std::uint32_t>(specs.size());
            if (id) {
                tensors << ',';
                bindings << ',';
            }
            specs.push_back({id, name, {6, rows, cols}, rule, WeightUsage::ExpertBank});
            const auto g = weight_geometry(format, layout, specs.back().global_shape);
            auto& bytes  = weights.emplace_back(g.bytes);
            for (std::size_t j = 0; j < g.bytes; ++j)
                bytes[j] = static_cast<std::byte>((j * 23 + j / 301 + id * 47) % 251);
            for (unsigned j = 0; j < g.matrix_scale_count; ++j) {
                const float scalar = static_cast<float>(j + 3 + id * 10);
                std::memcpy(bytes.data() + g.matrix_scale_offset + j * sizeof(float), &scalar,
                            sizeof(float));
            }
            payload.resize(artifact::align_up(payload.size(), 256, "object"));
            tensors << R"({"id":")" << name << R"(","kind":"tensor","shape":[6,)" << rows << ','
                    << cols << R"(],"format":")" << artifact::format_name(format)
                    << R"(","layout":")" << artifact::layout_name(layout) << R"(","offset":)"
                    << payload.size() << R"(,"bytes":)" << g.bytes << '}';
            bindings << '"' << name << R"(":{"object":")" << name << R"("})";
            payload.insert(payload.end(), bytes.begin(), bytes.end());
            primary_bytes += g.bytes / 2;
            capacity = artifact::align_up(capacity, 256, "device") + 5 * (g.bytes / 6);
        };
        add("gate", split ? 256 : 512, 512);
        if (split) add("up", 256, 512);
        add("down", 512, 256);
        payload.resize(artifact::align_up(payload.size(), 4096, "payload"));
        const std::string json =
            R"({"files":[{"path":null,"payload_bytes":)" + std::to_string(payload.size()) +
            R"(}],"objects":[)" + tensors.str() + R"(],"bindings":{)" + bindings.str() +
            R"(},"components":{"text":{"config":{}}},"metadata":{},"uses":[]})";
        Bytes header(artifact::align_up(32 + json.size(), artifact::kPayloadAlignment, "header"));
        std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), header.begin());
        const std::uint64_t size = json.size();
        std::memcpy(header.data() + 8, &size, sizeof(size));
        header[16] = std::byte{7};
        std::memcpy(header.data() + 32, json.data(), json.size());
        std::ofstream stream(path, std::ios::binary);
        for (const auto* bytes : {&header, &payload})
            stream.write(reinterpret_cast<const char*>(bytes->data()),
                         static_cast<std::streamsize>(bytes->size()));
    }

    ~ExpertFile() { std::filesystem::remove(path); }
};

// A target preparer with a separate panel metadata plane. Its offsets change
// with the batch size, so loading only the primary batch exercises relocation.
struct PanelPreparer final : artifact::WeightStoragePreparer {
    artifact::WeightPrepPlan
    plan_device_weight(const artifact::WeightPrepRequest& req) const override {
        const auto& g = req.geometry;
        PreparedWeightMeta panel{};
        panel.storage_tag  = 17;
        panel.code_stride  = g.bytes / g.shape[0];
        panel.code_bytes   = g.bytes;
        panel.scale_stride = 256;
        panel.scale_offset = g.bytes;
        panel.scale_bytes  = 256 * g.shape[0];
        panel.total_bytes  = panel.code_bytes + panel.scale_bytes;
        return {panel.total_bytes, 256, 0, panel};
    }

    void prepare_device_weight(const WeightParent& p, const artifact::WeightPrepRequest&,
                               MemorySpan storage, MemorySpan,
                               const ExecutionView& exec) const override {
        REQUIRE(p.geometry.shape[0] == 3);
        REQUIRE(storage.bytes == p.geometry.bytes + 3 * 256);
        fill_bytes_async(storage.subspan(p.geometry.bytes, 3 * 256), 0x39, exec);
    }
};

TEST_CASE("prepared expert panels expand in place after primary-only upload") {
    DeviceContext ctx(0);
    const auto exec = ctx.transfer_view();
    model::ParallelConfig pc;
    pc.ep_size = pc.tp_size = 2;
    ExpertFile file(QType::BF16, QuantLayout::Contiguous, false);
    artifact::Reader reader(file.path);
    ParallelWeightLoader loader;
    PanelPreparer preparer;
    artifact::MaterializeOptions options;
    options.storage_preparer = &preparer;
    loader.load(reader, model::build_topology(pc), 1, file.specs, MemoryKind::Device, 0, &exec,
                artifact::HostAccess::CpuOnly, options, nullptr, 2);
    CHECK(loader.stats().device_capacity_bytes == file.capacity + 2 * 5 * 256);
    CHECK(loader.stats().h2d_bytes == file.primary_bytes);
    const auto b = loader.bind_expert_bank_for_eplb("gate", "down", 2);
    CHECK(b.signature.prepared_storage_tag == 17);
    CHECK(b.signature.slot_bytes == file.primary_bytes / 3 + 512);
    REQUIRE(b.slot_payload.plane_count == 4);
    for (unsigned i = 0; i < 2; ++i) {
        const auto& codes  = b.slot_payload.planes.at(i * 2);
        const auto& scales = b.slot_payload.planes.at(i * 2 + 1);
        const auto& src    = file.weights[i];
        std::vector<std::byte> want(5 * (codes.exact_bytes + 256));
        std::memcpy(want.data(), src.data() + src.size() / 2, src.size() / 2);
        std::memset(want.data() + 5 * codes.exact_bytes, 0x39, 3 * 256);
        CHECK(scales.base == codes.base + 5 * codes.exact_bytes);
        std::vector<std::byte> got(want.size());
        copy_bytes({got.data(), got.size(), MemoryKind::Cpu, -1},
                   {codes.base, got.size(), MemoryKind::Device, 0}, exec);
        CHECK(got == want);
    }
}

TEST_CASE("parallel loader isolates reserved Zone 1 slots, transforms and device scalars") {
    DeviceContext ctx(0);
    const auto exec = ctx.transfer_view();
    model::ParallelConfig pc;
    pc.ep_size = pc.tp_size = 2;
    const auto topology     = model::build_topology(pc);
    const auto read         = [&](ConstMemorySpan span) {
        std::vector<std::byte> out(span.bytes);
        copy_bytes({out.data(), out.size(), MemoryKind::Cpu, -1}, span, exec);
        return out;
    };
    for (bool split : {false, true}) {
        CAPTURE(split);
        ExpertFile file(
            split ? QType::EXL3_MUL1_B3 : QType::NVFP4,
            split ? QuantLayout::Exl3TileNMajor : QuantLayout::BatchedBlockScaleK16M128x4, split);
        artifact::Reader reader(file.path);
        ParallelWeightLoader loader;
        loader.load(reader, topology, 1, file.specs, MemoryKind::Device, 0, &exec,
                    artifact::HostAccess::CpuOnly, {}, nullptr, 2);
        CHECK(loader.stats().device_capacity_bytes == file.capacity);
        CHECK(loader.stats().h2d_bytes == file.primary_bytes);
        auto b        = split ? loader.bind_expert_bank_for_eplb("gate", "up", "down", 2)
                              : loader.bind_expert_bank_for_eplb("gate", "down", 2);
        const auto& p = b.slot_payload;
        CHECK(p.slot_count == 5);
        CHECK(b.bank.count == 6);
        CHECK(b.bank.gate_up.physical_count == 5);
        CHECK(b.bank.down.physical_count == 5);
        CHECK(b.signature.slot_bytes * 3 == file.primary_bytes);
        CHECK(b.signature.has_matrix_scales == !split);
        const auto* indices =
            reinterpret_cast<const std::uint32_t*>(b.logical_to_physical_dev.data);
        REQUIRE(indices != nullptr);
        CHECK(b.bank.gate_up.expert_indices == indices);
        CHECK(b.bank.down.expert_indices == indices);
        if (split) {
            CHECK(b.bank.up.physical_count == 5);
            CHECK(b.bank.up.expert_indices == indices);
            const auto plain = loader.bind_expert_bank("gate", "up", "down");
            CHECK(plain.up.expert_indices == plain.down.expert_indices);
            CHECK(plain.up.expert_indices != nullptr);
        }
        const std::vector<std::uint32_t> mapping{UINT32_MAX, UINT32_MAX, UINT32_MAX, 0, 1, 2};
        CHECK(mapping == b.initial_logical_to_physical);
        CHECK(std::memcmp(read(b.logical_to_physical_dev).data(), mapping.data(),
                          mapping.size() * 4) == 0);

        std::uint32_t index = 0;
        for (const auto& spec : file.specs) {
            const auto& parent = loader.parent(spec.name);
            const auto& g      = reader.geometry(reader.find(spec.name));
            CHECK(parent.geometry.shape[0] == 5);
            const auto& src  = file.weights.at(spec.param_id);
            const auto check = [&](std::uint64_t off, std::uint64_t bytes, bool scalar = false) {
                if (!bytes) return;
                const auto& plane = p.planes.at(index++);
                REQUIRE(plane.exact_bytes == bytes / 6);
                auto data = read({plane.base, plane.exact_bytes * 5, MemoryKind::Device, 0});
                CHECK(std::memcmp(data.data(), src.data() + off + bytes / 2, bytes / 2) == 0);
                std::vector<std::byte> tail(plane.exact_bytes * 2);
                if (scalar) {
                    const float ones[2]{1, 1};
                    std::memcpy(tail.data(), ones, sizeof(ones));
                }
                CHECK(std::memcmp(data.data() + bytes / 2, tail.data(), tail.size()) == 0);
            };
            check(0, g.code_bytes);
            check(g.high_offset, g.high_bytes);
            check(g.scale_offset, g.scale_bytes);
            check(g.matrix_scale_offset, 4 * g.matrix_scale_count, true);
        }
        CHECK(index == p.plane_count);
        const auto& neighbor = loader.parent("down");
        const ConstMemorySpan adjacent{neighbor.data, neighbor.geometry.bytes, MemoryKind::Device,
                                       0};
        const auto before = read(adjacent);
        const auto& last  = p.planes.at(2);
        const MemorySpan extra{last.slot_ptr(4), last.exact_bytes, MemoryKind::Device, 0};
        fill_bytes_async(extra, 0x55, exec);
        ctx.synchronize(StreamDomain::Transfer);
        CHECK(read(extra) == std::vector<std::byte>(extra.bytes, std::byte{0x55}));
        CHECK(read(adjacent) == before);
    }
}
} // namespace
} // namespace ninfer::models::common
