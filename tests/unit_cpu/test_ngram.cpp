#include "common/ngram/device_staging.h"
#include "common/ngram/driver.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <unistd.h>

namespace {
using namespace ninfer;
using namespace ninfer::models::common::ngram;
constexpr std::size_t width     = 264;
constexpr std::uint32_t rows    = 46;
constexpr std::uint32_t columns = 4;

struct Hasher final : NgramHasher {
    std::vector<std::uint32_t> counts;

    explicit Hasher(std::size_t layers = 1) : counts(layers, rows) {}

    std::uint32_t layer_count() const noexcept override {
        return static_cast<std::uint32_t>(counts.size());
    }

    std::uint32_t columns() const noexcept override { return ::columns; }

    std::uint32_t row_bytes() const noexcept override { return width; }

    std::span<const std::uint32_t> table_rows() const noexcept override { return counts; }

    std::uint32_t history_tokens() const noexcept override { return 3; }

    void hash(const TokenBatch& in, LookupBatch& out) const override {
        if (in.ids.front() < 0) throw std::runtime_error("bad token");
        for (std::uint32_t l = 0; l < layer_count(); ++l) {
            for (std::size_t r = 0; r < in.rows; ++r) {
                const auto begin = in.offsets.empty() ? r * in.ids.size() / in.rows : in.offsets[r];
                const auto end =
                    in.offsets.empty() ? (r + 1) * in.ids.size() / in.rows : in.offsets[r + 1];
                for (auto i = begin; i < end; ++i) {
                    out.rows.push_back(in.ids[i]);
                    out.rows.push_back(i == begin ? in.history[3 * r + 2] : in.ids[i - 1]);
                    out.rows.push_back(l);
                    out.rows.push_back(-1);
                }
            }
        }
    }
};

struct Files {
    std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("ninfer_ngram_" + std::to_string(::getpid()));
    std::vector<std::byte> dense, paged;
    TableExtents host{rows, {}}, disk{rows, {}};

    void write(const std::filesystem::path& path, std::span<const std::byte> bytes) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out) throw std::runtime_error("write ngram fixture");
    }

    Files() : dense(rows * width), paged(4 * kPageBytes, std::byte{0xfe}) {
        std::filesystem::create_directories(dir);
        for (std::size_t i = 0; i < dense.size(); ++i)
            dense[i] = static_cast<std::byte>((i * 13 + i / width + 11) % 256);
        for (std::size_t r = 0; r < rows; ++r)
            std::memcpy(paged.data() + (r / 15) * kPageBytes + (r % 15) * width,
                        dense.data() + r * width, width);
        for (auto* table : {&host, &disk}) {
            const bool is_host = table == &host;
            auto data          = std::span(is_host ? dense : paged);
            const auto split   = is_host ? 14 * width + 260 : kPageBytes;
            for (auto part : {data.first(split), data.subspan(split)}) {
                auto path = dir / ((is_host ? "dense" : "paged") +
                                   std::to_string(table->segments.size()) + ".part");
                write(path, part);
                table->segments.push_back({path, 0, part.size()});
            }
        }
    }

    std::filesystem::path artifact_path() {
        const std::string json = R"({"files":[{"path":null,"payload_bytes":28672}],
            "objects":[{"id":"host","kind":"tensor","shape":[46,256],"format":"mxfp8",
                        "layout":"row_interleaved_mxfp8_v1","offset":0,"bytes":12144},
                       {"id":"disk","kind":"tensor","shape":[46,256],"format":"mxfp8",
                        "layout":"row_paged_g32_4k_v1","offset":12288,"bytes":16384}],
            "components":{"text":{"config":{}}},"bindings":{"alias":{"object":"host"}},"uses":[]})";
        std::vector<std::byte> file(4096 + 28672);
        std::ranges::copy(artifact::kEntryMagic, file.begin());
        for (unsigned i = 0; i < 8; ++i)
            file[8 + i] = static_cast<std::byte>(json.size() >> (8 * i));
        file[16] = std::byte{1};
        std::memcpy(file.data() + 32, json.data(), json.size());
        std::ranges::copy(dense, file.begin() + 4096);
        std::ranges::copy(paged, file.begin() + 4096 + 12288);
        write(dir / "table.ninfer", file);
        return dir / "table.ninfer";
    }

    void check(const std::byte* bytes, int row) const {
        if (row == -1)
            CHECK(std::all_of(bytes, bytes + width, [](std::byte v) { return v == std::byte{}; }));
        else
            CHECK(std::memcmp(bytes, dense.data() + row * width, width) == 0);
    }

    ~Files() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

TEST_CASE("Layer-major host gather joins split scales, zeroes masks and retains exact bytes") {
    Files files;
    Hasher hash(2);
    const std::array tables{files.host, files.host};
    HostMappedTable table(hash, tables, 3);
    LookupBatch batch{32, {}, {}};
    for (int l = 0; l < 2; ++l)
        for (int t = 0; t < 32; ++t) batch.rows.insert(batch.rows.end(), {14 + l, t, -1, 45});
    batch.active_mask.assign(batch.tokens, 1);
    batch.active_mask[3]    = 0;
    batch.rows[3 * columns] = 999;
    std::vector<std::byte> output(table.layer_bytes(batch.tokens), std::byte{0x7f});
    for (std::size_t l = 0; l < 2; ++l) {
        REQUIRE(table.prepare_layer(batch, l, output));
        for (std::size_t i = 0; i < batch.tokens * columns; ++i)
            files.check(output.data() + i * width,
                        i / columns == 3
                            ? -1
                            : static_cast<int>(batch.rows[l * batch.tokens * columns + i]));
    }
    batch.rows[0] = rows;
    CHECK_THROWS_AS((void)table.prepare_layer(batch, 0, output), std::out_of_range);
    batch.rows[0] = -2;
    CHECK_THROWS_AS((void)table.prepare_layer(batch, 0, output), std::out_of_range);
}

TEST_CASE("Reader-backed dense and paged tables retain backing after Reader destruction") {
    Files files;
    Hasher hash;
    std::unique_ptr<HostMappedTable> host;
    std::unique_ptr<DiskIoUringTable> disk;
    {
        artifact::Reader reader(files.artifact_path());
        const std::string_view dense[] = {"alias"}, paged[] = {"disk"};
        host = std::make_unique<HostMappedTable>(hash, reader, dense);
        disk = std::make_unique<DiskIoUringTable>(hash, reader, paged);
        CHECK_THROWS_AS(HostMappedTable(hash, reader, paged), std::invalid_argument);
        CHECK_THROWS_AS(DiskIoUringTable(hash, reader, dense), std::invalid_argument);
        CHECK(reader.payload_read_bytes() == 0);
    }
    LookupBatch batch{1, {0, 14, 15, 45}, {}};
    std::vector<std::byte> out(columns * width);
    for (RowTable* table : std::array<RowTable*, 2>{host.get(), disk.get()}) {
        REQUIRE(table->prepare_layer(batch, 0, out));
        for (std::size_t i = 0; i < columns; ++i)
            files.check(out.data() + i * width, static_cast<int>(batch.rows[i]));
    }
}

TEST_CASE("Disk CLOCK cache, direct and buffered page reads, column shards and cancellation") {
    Files files;
    Hasher hash;
    const std::array tables{files.disk};
    for (const auto mode : {io::ReadMode::Direct, io::ReadMode::Buffered}) {
        std::vector<bool> busy;
        std::stop_source stop;
        bool cancel = false;
        DiskOptions opts{.cache_bytes        = 2 * kPageBytes,
                         .io_depth           = 2,
                         .mode               = mode,
                         .column_shard_begin = 2,
                         .column_shard_count = 2,
                         .host_offload_busy  = [&](bool reading) {
                             busy.push_back(reading);
                             if (reading && cancel) stop.request_stop();
                         }};
        DiskIoUringTable table(hash, tables, opts);
        CHECK(table.read_mode(0) == mode);
        std::vector<std::byte> output(table.layer_bytes(2), std::byte{1});
        const auto gather = [&](int row) {
            LookupBatch batch{2, {31, 45, row, -1, 15, 31, 14, 30}, {1, 0}};
            REQUIRE(table.prepare_layer(batch, 0, output));
            files.check(output.data(), row);
            for (int i = 1; i < 4; ++i) files.check(output.data() + i * width, -1);
        };
        gather(14);
        gather(15);
        gather(0); // Reference the first page so CLOCK skips it.
        gather(30);
        gather(14);
        CHECK(table.stats().cache_hits == 2);
        CHECK(table.stats().evictions == 1);
        CHECK(table.stats().page_reads == 3);
        CHECK(table.stats().logical_rows == 5);
        CHECK(table.stats().io_bytes == 3 * kPageBytes);
        CHECK(busy == std::vector<bool>{true, false, true, false, true, false});
        cancel = true;
        LookupBatch cancelled{2, {0, 0, 45, 15, 0, 0, 30, 31}, {}};
        CHECK_FALSE(table.prepare_layer(cancelled, 0, output, stop.get_token()));
        CHECK_FALSE(busy.back());
        CHECK_FALSE(table.prepare_layer(cancelled, 0, output, stop.get_token()));
        cancel = false;
        gather(45);
        opts.column_shard_begin = 0;
        opts.column_shard_count = columns;
        DiskIoUringTable full(hash, tables, opts);
        LookupBatch all{1, {0, 14, 15, 45}, {}};
        REQUIRE(full.prepare_layer(all, 0, output));
        CHECK(full.stats().peak_outstanding == 2);
        CHECK(full.stats().page_reads == 3);
        for (std::size_t i = 0; i < columns; ++i)
            files.check(output.data() + i * width, static_cast<int>(all.rows[i]));
    }
    CHECK_THROWS_AS(DiskIoUringTable(hash, tables, {.io_depth = 513}), std::invalid_argument);
    CHECK_THROWS_AS(
        DiskIoUringTable(hash, tables, {.column_shard_begin = 3, .column_shard_count = 2}),
        std::invalid_argument);
    auto bad = tables;
    --bad[0].segments.front().bytes;
    CHECK_THROWS_AS(DiskIoUringTable(hash, bad), std::invalid_argument);
}

TEST_CASE("A short disk read retires outstanding writers before the same queue is reused") {
    Files files;
    Hasher hash;
    const std::array tables{files.disk};
    bool busy = false;
    DiskIoUringTable table(hash, tables,
                           {.io_depth          = 4,
                            .mode              = io::ReadMode::Buffered,
                            .host_offload_busy = [&](bool active) { busy = active; }});
    const auto& part = files.disk.segments.back();
    std::filesystem::resize_file(part.path, part.bytes - 1);
    LookupBatch batch{1, {0, 15, 30, 45}, {}};
    std::vector<std::byte> output(table.layer_bytes(1));
    CHECK_THROWS_AS((void)table.prepare_layer(batch, 0, output), std::system_error);
    CHECK_FALSE(busy);
    CHECK(table.stats().page_reads == 4);
    CHECK(table.stats().io_bytes == 4 * kPageBytes - 1);
    files.write(part.path, std::span(files.paged).last(part.bytes));
    REQUIRE(table.prepare_layer(batch, 0, output));
    CHECK_FALSE(busy);
    for (std::size_t i = 0; i < columns; ++i)
        files.check(output.data() + i * width, static_cast<int>(batch.rows[i]));
}

TEST_CASE("Parallel multi-ring disk gather matches exact bytes and avoids cold cache thrash") {
    constexpr std::uint32_t kPages   = 1400U;
    constexpr std::uint32_t kPerPage = kPageBytes / width;
    constexpr std::uint32_t kRows    = kPages * kPerPage;
    struct LargeHasher final : NgramHasher {
        std::array<std::uint32_t, 1> counts{kRows};
        std::uint32_t layer_count() const noexcept override { return 1U; }
        std::uint32_t columns() const noexcept override { return 1U; }
        std::uint32_t row_bytes() const noexcept override { return width; }
        std::span<const std::uint32_t> table_rows() const noexcept override { return counts; }
        std::uint32_t history_tokens() const noexcept override { return 1U; }
        void hash(const TokenBatch&, LookupBatch&) const override {}
    } hash;

    const auto dir = std::filesystem::temp_directory_path() /
                     ("ninfer_ngram_par_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{dir};

    std::vector<std::byte> paged(static_cast<std::size_t>(kPages) * kPageBytes, std::byte{0});
    auto expected_byte = [](std::uint32_t row, std::size_t b) {
        return static_cast<std::byte>((row * 37U + b * 13U + 7U) & 0xFFU);
    };
    for (std::uint32_t pg = 0U; pg < kPages; ++pg) {
        const std::uint32_t row = pg * kPerPage + (pg % kPerPage);
        auto* dst               = paged.data() + static_cast<std::size_t>(pg) * kPageBytes +
                    static_cast<std::size_t>(row % kPerPage) * width;
        for (std::size_t b = 0; b < width; ++b) dst[b] = expected_byte(row, b);
    }
    const auto path = dir / "large_paged.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(paged.data()),
                  static_cast<std::streamsize>(paged.size()));
        REQUIRE(static_cast<bool>(out));
    }

    const TableExtents ext{kRows, {{path, 0U, paged.size()}}};
    const std::array tables{ext};
    DiskIoUringTable table(hash, tables,
                           {.cache_bytes = 64U * kPageBytes,
                            .io_depth    = 64U,
                            .mode        = io::ReadMode::Buffered});

    // Request 1400 distinct pages (triggers 4-thread parallel ring path >= 1024 misses),
    // plus one reused page (page 5 requested twice).
    LookupBatch batch{};
    batch.tokens = kPages + 1U;
    batch.rows.reserve(batch.tokens);
    for (std::uint32_t pg = 0U; pg < kPages; ++pg) {
        batch.rows.push_back(static_cast<std::int64_t>(pg * kPerPage + (pg % kPerPage)));
    }
    batch.rows.push_back(static_cast<std::int64_t>(5U * kPerPage + (5U % kPerPage)));

    std::vector<std::byte> output(table.layer_bytes(batch.tokens), std::byte{0xAA});
    REQUIRE(table.prepare_layer(batch, 0U, output));
    CHECK(table.stats().page_reads == kPages);
    CHECK(table.stats().io_bytes == static_cast<std::size_t>(kPages) * kPageBytes);
    CHECK(table.stats().evictions == 0U); // Anti-thrash: 1-off pages did not thrash the 64-page cache!

    for (std::size_t t = 0U; t < batch.tokens; ++t) {
        const auto row  = static_cast<std::uint32_t>(batch.rows[t]);
        const auto* got = output.data() + t * width;
        bool match      = true;
        for (std::size_t b = 0; b < width; ++b) {
            if (got[b] != expected_byte(row, b)) {
                match = false;
                break;
            }
        }
        REQUIRE(match);
    }

    // Reused page 5 was cached -> second lookup hits PageCache with 0 new disk reads.
    LookupBatch hot{1U, {static_cast<std::int64_t>(5U * kPerPage + (5U % kPerPage))}, {}};
    std::vector<std::byte> hot_out(table.layer_bytes(1U));
    REQUIRE(table.prepare_layer(hot, 0U, hot_out));
    CHECK(table.stats().cache_hits == 1U);
    CHECK(table.stats().page_reads == kPages);
}

TEST_CASE("Device shards emit disjoint local selectors and placement respects every rank") {
    Hasher hash;
    std::vector<std::byte> storage(width * 23);
    const Tensor local[] = {Tensor(storage.data(), MemoryKind::Device, 0, DType::U8, {width, 23})};
    LookupBatch batch{1, {0, 22, 23, 45}, {}};
    for (auto rank : {0U, 1U}) {
        DeviceShardedTable table(hash, local, rank, 2);
        std::array<std::int32_t, 4> indices{};
        REQUIRE(table.prepare_layer(batch, 0, std::as_writable_bytes(std::span(indices))));
        CHECK(indices == (rank ? std::array{-1, -1, 0, 22} : std::array{0, 22, -1, -1}));
    }
    using P = model::NgramPlacement;
    PlacementBudget b{.device_bytes        = 1U << 20,
                      .node_host_bytes     = 8U << 20,
                      .per_rank_host_bytes = 3U << 20,
                      .local_weight_bytes  = 1U << 19,
                      .shared_table_bytes  = 1U << 20,
                      .node_ranks          = 2,
                      .max_tokens          = 8};
    std::array stage{b, b};
    CHECK(resolve_ngram_placement(hash, P::Auto, stage).placement == P::Device);
    stage[1].offload_moe_experts = true;
    CHECK(resolve_ngram_placement(hash, P::Auto, stage).placement == P::Host);
    stage[0].shared_physical_memory = true;
    stage[0].device_bytes           = 2U << 20;
    CHECK(resolve_ngram_placement(hash, P::Auto, stage).placement == P::Disk);
    CHECK_THROWS_AS((void)resolve_ngram_placement(hash, P::Host, stage), std::invalid_argument);
    stage[1].disk.cache_bytes = 2U << 20;
    CHECK_THROWS_AS((void)resolve_ngram_placement(hash, P::Disk, stage), std::invalid_argument);
}
} // namespace

namespace {
struct TestEvent final : Event {
    mutable bool complete = false;
    mutable int waits     = 0;

    void wait(ExecutionView) const override { ++waits; }

    bool ready() const override { return complete; }

    void synchronize() const override { complete = true; }
};

// An execution owner with independently controllable fences. Data is copied
// synchronously but cannot be read or recycled until its fence is released.
struct Transfers final : Staging {
    struct Slot {
        HostBuffer inputs, host, output;
        TestEvent copied, consumed;
        std::array<TestEvent, 2> ready;
        std::array<const Event*, 2> events{&ready[0], &ready[1]};
    };

    std::array<Slot, kFlightSlots> slots;
    bool fail_once = false;
    int uploads = 0, synchronized = 0;

    explicit Transfers(const RowTable& table) {
        for (auto& s : slots) {
            s.inputs = HostBuffer(16 * sizeof(TokenId));
            s.host   = HostBuffer(2 * table.staging_bytes(16));
            s.output = HostBuffer(2 * table.layer_bytes(16));
        }
    }

    FlightBuffers buffers(std::uint32_t i) override {
        auto& s = slots.at(i);
        return {s.inputs.span(), s.host.span(), s.output.span(), &s.copied, &s.consumed, s.events};
    }

    void append(std::uint32_t i, MemorySpan dst, std::size_t dp, ConstMemorySpan src,
                std::size_t sp, std::size_t bytes, std::uint32_t n, ExecutionView) override {
        for (std::size_t r = 0; r < n; ++r)
            std::memcpy(dst.data + r * dp, src.data + r * sp, bytes);
        slots.at(i).copied.complete = false;
    }

    void upload(std::uint32_t i, std::size_t l, ConstMemorySpan source, const DeviceShard*,
                Tensor output) override {
        ++uploads;
        std::memcpy(output.data, source.data, source.bytes);
        if (std::exchange(fail_once, false)) throw std::runtime_error("H2D failure");
        slots.at(i).ready.at(l).complete = false;
    }

    void mark_consumed(std::uint32_t i, ExecutionView) override {
        slots.at(i).consumed.complete = false;
    }

    void synchronize() override {
        ++synchronized;
        for (auto& slot : slots) {
            slot.copied.complete = slot.consumed.complete = true;
            for (auto& event : slot.ready) event.complete = true;
        }
    }
};

template <typename Predicate>
void until(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!predicate()) {
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("flight timed out");
        std::this_thread::yield();
    }
}

LayerView acquire(NgramDriver& driver, std::uint32_t key, std::size_t layer) {
    std::optional<LayerView> view;
    until([&] {
        view = driver.try_consume_layer(key, layer);
        return view.has_value();
    });
    return *view;
}

struct DelayedTable final : RowTable {
    std::mutex mutex;
    std::condition_variable_any gate;
    bool enabled = false;
    std::atomic<bool> entered{false};
    HostMappedTable& host;

    explicit DelayedTable(HostMappedTable& table) : RowTable(table.hasher()), host(table) {}

    void release() {
        std::lock_guard lock(mutex);
        enabled = true;
        gate.notify_all();
    }

    bool prepare(const LookupBatch& batch, std::size_t layer, std::span<std::byte> dst,
                 std::stop_token stop) override {
        if (layer == 1) {
            std::unique_lock lock(mutex);
            entered.store(true);
            if (!gate.wait(lock, stop, [&] { return enabled; })) return false;
        }
        return host.prepare_layer(batch, layer, dst, stop);
    }
};

TEST_CASE("A layer is independently borrowable while the next layer is blocked") {
    Files files;
    Hasher hash(2);
    const std::array tables{files.host, files.host};
    HostMappedTable host(hash, tables);
    DelayedTable table(host);
    Transfers staging(table);
    NgramDriver driver(table, staging, 16);
    const std::uint32_t offsets[] = {0, 1, 3};
    const TokenId history[]       = {-1, -1, 44, -1, 4, 2};
    const std::uint8_t mask[]     = {1, 1, 0};
    TokenId ids[]                 = {15, 45, 2};
    REQUIRE(driver.begin_ragged(91, 3, offsets, history, ids, mask));
    ids[0] = 0;
    until([&] { return table.entered.load(); });
    auto first = acquire(driver, 91, 0);
    CHECK_FALSE(driver.try_consume_layer(91, 0));
    CHECK_FALSE(driver.try_consume_layer(91, 1));
    CHECK(first.rows.dtype == DType::U8);
    CHECK(first.rows.ne[0] == width);
    CHECK(first.rows.ne[1] == 4);
    CHECK(first.rows.ne[2] == 3);
    CHECK_FALSE(first.ready_event->ready());
    first.ready_event->wait({});
    staging.slots[0].ready[0].complete = true;
    REQUIRE(first.ready_event->ready());
    const auto* data     = static_cast<const std::byte*>(first.rows.data);
    const int expected[] = {15, 44, 0, -1, 45, 2, 0, -1, -1, -1, -1, -1};
    for (std::size_t i = 0; i < std::size(expected); ++i)
        files.check(data + i * width, expected[i]);
    SUBCASE("Fence both the last upload and the final reader") {
        table.release();
        const auto second = acquire(driver, 91, 1);
        CHECK(second.ready_event != first.ready_event);
        CHECK_FALSE(second.ready_event->ready());
        CHECK(second.rows.data == data + first.rows.bytes());
        staging.slots[0].ready[1].complete = true;
        files.check(static_cast<const std::byte*>(second.rows.data) + width * 2, 1);
        driver.mark_consumed(91, {});
        CHECK_FALSE(driver.is_retired(91));
        staging.slots[0].consumed.complete = true;
        until([&] { return driver.is_retired(91); });
    }
    SUBCASE("Drain cancels the pending gather and fences the abandoned reader") {
        driver.drain();
        CHECK(driver.is_retired(91));
        CHECK(staging.slots[0].consumed.complete);
        CHECK(staging.uploads == 1);
        CHECK_THROWS_AS((void)driver.begin_ragged(1, 3, offsets, history, ids), std::logic_error);
    }
}

TEST_CASE("Three flights retain D2H, upload and consumer ownership across cancel and reuse") {
    Files files;
    Hasher hash(2);
    const std::array tables{files.host, files.host};
    HostMappedTable table(hash, tables);
    Transfers staging(table);
    NgramDriver driver(table, staging, 16);
    const TokenId history[]     = {-1, -1, 44, -1, 4, 2};
    const TokenId initial[]     = {4, 13};
    const std::uint32_t valid[] = {3, 2};
    const auto open             = [&](std::uint32_t id) {
        return driver.begin_batched(id, 2, 3, history, initial, true, valid);
    };
    REQUIRE(open(101));
    REQUIRE(open(102));
    REQUIRE(open(103));
    CHECK_FALSE(open(104));
    TokenId appended[] = {2, 3, 42, 9, 10, 42};
    Tensor source(appended, MemoryKind::Cpu, -1, DType::I32, {3, 2});
    driver.append_device_tokens(101, source.slice(0, 0, 2), 2, {});
    driver.progress();
    CHECK_FALSE(driver.try_consume_layer(101, 0));
    CHECK(staging.uploads == 0);
    staging.slots[0].copied.complete   = true;
    const auto view                    = acquire(driver, 101, 0);
    staging.slots[0].ready[0].complete = true;
    const auto* data                   = static_cast<const std::byte*>(view.rows.data);
    const int expected[]               = {4, 2, 3, 13, 9, -1};
    for (std::size_t i = 0; i < std::size(expected); ++i)
        files.check(data + i * columns * width, expected[i]);
    (void)acquire(driver, 101, 1);
    driver.mark_consumed(101, {});
    staging.slots[0].consumed.complete = true;
    CHECK_FALSE(open(104));
    staging.slots[0].ready[1].complete = true;
    until([&] { return driver.is_retired(101); });
    REQUIRE(open(104));
    driver.append_device_tokens(102, source, 1, {});
    driver.cancel(102);
    CHECK_FALSE(driver.is_retired(102));
    CHECK_FALSE(open(105));
    staging.slots[1].copied.complete = true;
    CHECK(driver.is_retired(102));
    REQUIRE(open(105));
    driver.cancel_all();
    CHECK(driver.is_retired(103));
    CHECK(driver.is_retired(104));
    CHECK(driver.is_retired(105));
}

TEST_CASE(
    "Ngram prefetch is claimable before or after upload and transfers cancellation ownership") {
    Files files;
    Hasher hash(2);
    const std::array tables{files.host, files.host};
    HostMappedTable table(hash, tables);
    Transfers staging(table);
    NgramDriver driver(table, staging, 16);
    const model::NgramLookaheadRange hint{4096, 2, {-1, 1, 2, 3, 4}};
    model::SequenceStepWork row;
    row.token_offset      = hint.token_offset;
    row.token_count       = hint.token_count;
    row.ngram_history_ids = {-1, 1, 2};
    row.input_tokens      = {3, 4};
    REQUIRE(driver.prefetch(7, hint));
    CHECK_FALSE(driver.prefetch(7, hint));
    SUBCASE("Claim already uploaded staging") {
        until([&] {
            driver.progress();
            return staging.uploads == 2;
        });
    }
    SUBCASE("Immediate claim") {}
    SUBCASE("A mismatched history supersedes the prediction") {
        row.ngram_history_ids[0] = 0;
        CHECK_FALSE(driver.try_claim(8, row));
        row.ngram_history_ids[0] = -1;
        CHECK_FALSE(driver.try_claim(8, row));
        return;
    }
    REQUIRE(driver.try_claim(8, row));
    driver.cancel(7);
    CHECK_FALSE(driver.is_retired(8));
    auto view                          = acquire(driver, 8, 1);
    staging.slots[0].ready[1].complete = true;
    files.check(static_cast<const std::byte*>(view.rows.data), 3);
    CHECK(staging.uploads == 2);
    driver.mark_consumed(8, {});
    driver.drain();
    CHECK(driver.is_retired(8));
}

TEST_CASE("An asynchronous hash or upload failure is delivered to its own flight only") {
    Files files;
    Hasher hash(2);
    const std::array tables{files.host, files.host};
    HostMappedTable table(hash, tables);
    Transfers staging(table);
    NgramDriver driver(table, staging, 16);
    TokenId ids[]     = {3};
    TokenId history[] = {-1, -1, -1};
    SUBCASE("Worker") { ids[0] = -1; }
    SUBCASE("Transfer after partial submission") { staging.fail_once = true; }
    REQUIRE(driver.begin_batched(1, 1, 1, history, ids, false));
    ids[0] = 4;
    REQUIRE(driver.begin_batched(2, 1, 1, history, ids, false));
    CHECK_THROWS_AS((void)acquire(driver, 1, 0), std::runtime_error);
    until([&] { return driver.is_retired(1); });
    auto second                        = acquire(driver, 2, 1);
    staging.slots[1].ready[1].complete = true;
    files.check(static_cast<const std::byte*>(second.rows.data), 4);
    driver.mark_consumed(2, {});
    driver.drain();
    CHECK_FALSE(driver.unrecoverable_error());
}
} // namespace
