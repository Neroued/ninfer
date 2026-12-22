#include "common/engram/disk_table.h"
#include "common/engram/host_table.h"
#include "common/engram/pipeline.h"
#include "ninfer/model/contract.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <latch>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

#include <sys/wait.h>
#include <unistd.h>

using namespace ninfer;
using namespace ninfer::models::common::engram;

namespace {

// Official EngramLayout.from_args and NgramHashState with the released tokenizer.
// The fixture below retains the compressed entries used by the input sequence.
constexpr std::array<std::int64_t, 8> multipliers{76632096046245, 4839876093313,  35959672319349,
                                                  73987337458391, 67716810739261, 51510806800915,
                                                  30921347202721, 82619226485591};
constexpr std::array<std::int64_t, 48> primes{
    16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
    16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
    16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
    16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
    16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889};

struct TempDir {
    std::filesystem::path path;

    TempDir() {
        auto name = (std::filesystem::temp_directory_path() / "ninfer-engram-XXXXXX").string();
        if (!::mkdtemp(name.data()))
            throw std::system_error(errno, std::generic_category(), "create Engram fixture");
        path = name;
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Build the on-disk fixture sequentially, including page poison, from dense
// reference bytes. Expected gathers never depend on disk address calculations.
struct Fixture {
    TempDir dir;
    std::vector<TableFile> files;
    std::vector<std::vector<std::byte>> dense;

    Fixture(std::uint32_t layers, std::uint32_t rows, bool paged) {
        std::mt19937 rng(445);
        for (std::uint32_t l = 0; l < layers; ++l) {
            auto& data = dense.emplace_back(rows * 264ULL);
            for (auto& b : data) b = static_cast<std::byte>(rng() & 255);
            const auto file   = dir.path / std::to_string(l);
            const auto prefix = paged ? 4096U : 13U;
            files.push_back({file, rows, prefix});
            std::ofstream out;
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.open(file, std::ios::binary);
            out << std::string(prefix, '!');
            if (paged) {
                for (std::size_t i = 0; i < data.size(); i += 3960) {
                    const auto n = std::min<std::size_t>(3960, data.size() - i);
                    out.write(reinterpret_cast<const char*>(data.data() + i), n);
                    out << std::string(4096 - n, '#');
                }
            } else {
                out.write(reinterpret_cast<const char*>(data.data()), data.size());
            }
            out.close();
        }
    }

    std::vector<std::byte> expected(const LookupBatch& batch) const {
        std::vector<std::byte> out(batch.rows.size() * 264);
        for (std::size_t i = 0; i < batch.rows.size(); ++i) {
            const auto token = (i / 24) % batch.tokens;
            if (!batch.active_mask.empty() && !batch.active_mask[token]) continue;
            const auto& layer = dense.at(i / (batch.tokens * 24));
            std::memcpy(out.data() + i * 264, layer.data() + batch.rows[i] * 264, 264);
        }
        return out;
    }
};

LookupBatch repeated(std::int64_t row) { return {1, std::vector<std::int64_t>(24, row), {}}; }

void check_gather(RowTable& table, const Fixture& fixture, const LookupBatch& batch) {
    // Unalign the destination too, with sentinels outside the valid range.
    std::vector<std::byte> bytes(batch.bytes() + 2, std::byte{0xcd});
    const auto out = std::span(bytes).subspan(1, batch.bytes());
    REQUIRE(table.gather(batch, out));
    CHECK(std::ranges::equal(out, fixture.expected(batch)));
    CHECK(bytes.front() == std::byte{0xcd});
    CHECK(bytes.back() == std::byte{0xcd});
}

} // namespace

TEST_CASE("Engram official 64-bit rows, chronological carry, DEAD and ragged sequence boundaries") {
    std::vector<std::int32_t> map(129280);
    map[2]      = 2;
    map[70000]  = 25842;
    map[8195]   = 6766;
    map[123456] = 94320;
    map[129279] = 99091;
    map[129264] = 99076;
    HashPlan plan(map, multipliers, primes);
    CHECK(plan.table_rows(0) == 384006168);
    CHECK(plan.table_rows(1) == 384016682);

    const std::array<TokenId, 9> ids{70000, 8195,   123456, 129279, 129264,
                                     8195,  129264, 129264, 123456};
    const std::array<std::uint8_t, 9> mask{1, 1, 1, 1, 0, 1, 0, 0, 1};
    const auto full = plan.hash(std::array{TokenSequence{ids, mask}});
    const auto row  = [](const LookupBatch& b, std::size_t l, std::size_t t) {
        return std::span(b.rows).subspan((l * b.tokens + t) * 24, 24);
    };

    // NgramHashState.forward(input_ids, 0, input_ids != 129264) [0,t,layer,:].
    struct Golden {
        std::size_t layer, token;
        std::array<std::int64_t, 24> rows;
    };

    constexpr std::array golden{
        Golden{0, 0, {5976935,   20411028,  35185500,  59608646,  71669299,  88336560,
                      105041563, 118738105, 142337086, 147965129, 167674557, 181566172,
                      192614532, 217480797, 234957021, 246681764, 257446117, 273383181,
                      289806238, 306853349, 323860960, 341836281, 367276977, 368671410}},
        Golden{0, 3, {6668628,   29332249,  41622352,  52957410,  68008811,  91705756,
                      97056612,  120453498, 133659877, 146774036, 164816111, 181163283,
                      195372770, 223649668, 234529126, 251317291, 266215040, 276770636,
                      290036589, 308282908, 327118791, 349379720, 364964205, 370114417}},
        Golden{1, 3, {7006906,   19656637,  43499325,  50098851,  69810541,  90404792,
                      110407429, 120739563, 134540084, 146155325, 162552417, 187520471,
                      196932305, 220524098, 239425805, 248944004, 257523128, 275987378,
                      295834521, 318096264, 335929017, 342546431, 366052305, 371616362}},
        Golden{0, 4, {4299726,   29253038,  43157972,  58397134,  65256332,  88876378,
                      100686433, 112312540, 129401291, 144510675, 170979806, 184903880,
                      199719089, 215127204, 230239700, 250883315, 264341430, 275127613,
                      298781502, 318608685, 331826823, 351654054, 365224186, 370096053}},
        Golden{0, 5, {15177453,  17434064,  39554716,  57102434,  69368226,  95308806,
                      108376316, 117187161, 142553562, 157644227, 170064964, 184394512,
                      200362814, 209222005, 231604742, 241031930, 268045233, 273368687,
                      299060245, 312124844, 326249087, 339556816, 357891542, 369888309}}};
    for (const auto& g : golden) CHECK(std::ranges::equal(row(full, g.layer, g.token), g.rows));
    auto dead = ids;
    std::ranges::replace(dead, 129264, ops::kEngramDeadToken);
    const auto explicit_dead = plan.hash(std::array{TokenSequence{dead}});
    CHECK(explicit_dead.rows == full.rows);
    CHECK(explicit_dead.active_mask == full.active_mask);

    History history{-1, -1, -1};
    std::size_t cursor = 0;
    for (std::size_t n : {3, 1, 1, 2, 2}) {
        const TokenSequence seq{std::span(ids).subspan(cursor, n),
                                std::span(mask).subspan(cursor, n), history, history};
        const auto chunk = plan.hash(std::array{seq});
        for (std::size_t l = 0; l < 2; ++l)
            for (std::size_t t = 0; t < n; ++t)
                CHECK(std::ranges::equal(row(chunk, l, t), row(full, l, t + cursor)));
        cursor += n;
    }
    CHECK(history == History{-1, -1, 94320});

    const auto ragged =
        plan.hash(std::array{TokenSequence{std::span(ids).first(4)}, TokenSequence{},
                             TokenSequence{std::span(ids).last(1)}});
    for (std::size_t l = 0; l < 2; ++l)
        CHECK(std::ranges::equal(row(ragged, l, 4), row(full, l, 8)));

    model::NgramLookaheadRange hint{5, 1, {123456, 129279, 129264, 8195}};
    const auto from_hint = plan.lookahead(hint, std::span(mask).subspan(2, 4));
    for (std::size_t l = 0; l < 2; ++l)
        CHECK(std::ranges::equal(row(from_hint, l, 0), row(full, l, 5)));
    hint.token_ids.pop_back();
    CHECK_THROWS_AS((void)plan.lookahead(hint), std::invalid_argument);

    auto bad = multipliers;
    bad[0]   = INT64_MAX;
    CHECK_THROWS_AS((void)HashPlan(map, bad, primes), std::invalid_argument);
}

TEST_CASE("Engram strict O_DIRECT io_uring gathers two tables with nonadjacent page reuse") {
    Fixture fixture(2, 5404, true); // 361 pages per layer, partial final page.
    LookupBatch batch{32, {}, {}};
    for (int layer = 0; layer < 2; ++layer)
        for (int i = 0; i < 768; ++i) batch.rows.push_back(i < 361 ? i * 15 : (i * 47) % 5404);
    batch.rows.back() = 5403;
    for (std::uint32_t depth : {256, 512}) {
        CAPTURE(depth);
        DiskTable table(
            fixture.files,
            {.cache_bytes = 0, .io_depth = depth, .backend = io::ReadQueueBackend::IoUring});
        REQUIRE(table.read_mode(0) == io::ReadMode::Direct);
        REQUIRE(table.read_mode(1) == io::ReadMode::Direct);
        check_gather(table, fixture, batch);
        auto stats = table.stats();
        CHECK(stats.peak_outstanding == depth);
        CHECK(stats.logical_rows == 1536);
        CHECK(stats.cache_hits == 0);
        CHECK(stats.cache_misses == 722);
        CHECK(stats.page_reads == 722);
        CHECK(stats.io_bytes == 722 * 4096);
        CHECK(stats.dedup_ratio() == doctest::Approx(1.0 - 722.0 / 1536));
        check_gather(table, fixture, batch);
        CHECK(table.stats().page_reads == 1444);
    }
}

TEST_CASE("Engram buffered queue, hot page eviction, active masking and physical boundaries") {
    Fixture fixture(1, 31, true);
    DiskTable table(fixture.files, {.cache_bytes = 4096,
                                    .io_depth    = 2,
                                    .backend     = io::ReadQueueBackend::Pread,
                                    .mode        = io::ReadMode::Buffered});
    CHECK(table.read_mode(0) == io::ReadMode::Buffered);
    for (const auto id : {14, 0, 15, 29, 30, 14}) check_gather(table, fixture, repeated(id));
    auto masked        = repeated(30);
    masked.active_mask = {0};
    check_gather(table, fixture, masked);
    const auto stats = table.stats();
    CHECK(stats.logical_rows == 144);
    CHECK(stats.cache_hits == 2);
    CHECK(stats.cache_misses == 4);
    CHECK(stats.evictions == 3);
    CHECK(stats.page_reads == 4);
    CHECK(stats.io_bytes == 16384);

    std::vector<std::byte> out(24 * 264);
    CHECK_THROWS_AS((void)table.gather(repeated(31), out), std::out_of_range);
    CHECK_THROWS_AS((void)table.gather(repeated(-1), out), std::out_of_range);
    auto partial        = repeated(30);
    partial.rows.back() = 15;
    std::filesystem::resize_file(fixture.files[0].path, 3 * 4096 + 17);
    CHECK_THROWS_AS((void)table.gather(partial, out), std::system_error);
    CHECK(table.stats().page_reads == 6);
    CHECK(table.stats().io_bytes == 5 * 4096 + 17);
    check_gather(table, fixture, repeated(0));
    CHECK_THROWS_AS((void)DiskTable(fixture.files, {.cache_bytes = 0}), std::invalid_argument);
}

TEST_CASE("Engram shared file identity survives independent attach, unlink and process exit") {
    Fixture fixture(1, 1025, false);
    HostTable primary(fixture.files);
    auto alias    = fixture.files;
    alias[0].path = fixture.dir.path / "alias";
    std::filesystem::create_hard_link(fixture.files.front().path, alias[0].path);
    LookupBatch batch{64, std::vector<std::int64_t>(64 * 24), {}};
    for (std::size_t i = 0; i < batch.rows.size(); ++i) batch.rows[i] = i % 1025;
    batch.active_mask.resize(64, 1);
    batch.active_mask[52] = 0;
    check_gather(primary, fixture, batch);
    const auto expected = fixture.expected(batch);
    const auto child    = ::fork();
    if (child == 0) {
        try {
            HostTable peer(alias);
            std::vector<std::byte> result(batch.bytes());
            const bool ok = peer.resource_id(0) == primary.resource_id(0) &&
                            peer.gather(batch, result) && expected == result;
            ::_exit(ok ? 0 : 1);
        } catch (...) { ::_exit(2); }
    }
    REQUIRE(child > 0);
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);

    HostTable parallel(alias, 4);
    CHECK(parallel.resource_id(0) == primary.resource_id(0));
    REQUIRE(std::filesystem::remove(alias[0].path));
    REQUIRE(std::filesystem::remove(fixture.files[0].path));
    check_gather(parallel, fixture, batch);
    check_gather(primary, fixture, repeated(1024));
}

namespace {

// CPU stand-in for PinnedHostBuffer and the execution owner's asynchronous
// transfer stream. Delay every read of the borrowed source until the fence.
struct DeferredUpload final : Upload {
    std::array<std::vector<std::byte>, 2> host;
    std::array<ConstMemorySpan, 2> pending{};
    std::vector<std::vector<std::byte>> received;
    bool fail_submit = false;

    PinnedSlots allocate(std::size_t capacity) {
        PinnedSlots spans;
        for (std::size_t i = 0; i < host.size(); ++i) {
            host[i].resize(capacity);
            spans[i] = {host[i].data(), capacity, MemoryKind::HostPinned};
        }
        return spans;
    }

    void copy_async(std::size_t slot, ConstMemorySpan source) override {
        REQUIRE(pending[slot].empty());
        REQUIRE(source.data == host[slot].data());
        REQUIRE(source.kind == MemoryKind::HostPinned);
        pending[slot] = source;
        if (fail_submit) throw std::runtime_error("copy event failed");
    }

    void synchronize(std::size_t slot) override {
        const auto source = pending[slot];
        REQUIRE_FALSE(source.empty());
        received.emplace_back(source.data, source.data + source.bytes);
        pending[slot] = {};
    }
};

struct WaitingTable final : RowTable {
    std::latch started{1};
    bool exited = false;

    bool gather(const LookupBatch&, std::span<std::byte> out, std::stop_token stop) override {
        std::latch cancelled{1};
        std::stop_callback wake(stop, [&] { cancelled.count_down(); });
        if (!started.try_wait()) started.count_down();
        cancelled.wait();
        out.front() = std::byte{1};
        exited      = true;
        return false;
    }
};

} // namespace

TEST_CASE(
    "Engram asynchronous lookahead retains raw history, owns input and bounds pending uploads") {
    const std::array<std::int32_t, 8> map{1, 0, 3, 5, 2, 4, 6, 5};
    std::array<std::int64_t, 48> small_primes{};
    small_primes.fill(31);
    const HashPlan plan(map, multipliers, small_primes);
    Fixture fixture(2, plan.table_rows(0), true);
    DiskTable table(fixture.files, {.cache_bytes = 4096 * 4});
    DeferredUpload dma;
    const auto buffers = dma.allocate(2 * 24 * 264 * 8);
    Pipeline pipe(table, buffers, dma);
    CHECK_FALSE(pipe.prefetch(plan, {}));

    const std::array<TokenId, 8> ids{1, 2, 3, 5, 0, 3, 4, 5};
    const std::array<std::uint8_t, 8> mask{1, 1, 0, 1, 1, 0, 1, 1};
    const auto all   = fixture.expected(plan.hash(std::array{TokenSequence{ids, mask}}));
    const auto slice = [&](std::size_t first, std::size_t length) {
        std::vector<std::byte> result;
        for (std::size_t l = 0; l < 2; ++l) {
            auto begin = all.begin() + (l * ids.size() + first) * 24 * 264;
            result.insert(result.end(), begin, begin + length * 24 * 264);
        }
        return result;
    };

    const auto t0 = pipe.try_submit(
        plan.hash(std::array{TokenSequence{std::span(ids).first(4), std::span(mask).first(4)}}));
    REQUIRE(t0);
    pipe.upload(*t0);
    CHECK(dma.received.empty());
    model::NgramLookaheadRange hint{4, 4, {2, 3, 5, 0, 3, 4, 5}};
    const auto t1 = pipe.prefetch(plan, hint, std::span(mask).subspan(1));
    REQUIRE(t1);
    hint.token_ids.clear();
    CHECK(t0->slot != t1->slot);
    auto more = plan.hash(std::array{TokenSequence{ids, mask}});
    CHECK_FALSE(pipe.try_submit(std::move(more)));
    CHECK(more.bytes() == all.size());
    pipe.upload(*t1);
    CHECK(pipe.prepared(*t1));
    pipe.wait(*t0);
    const auto t2 = pipe.try_submit(std::move(more));
    REQUIRE(t2);
    CHECK(t2->slot == t0->slot);
    CHECK_THROWS_AS(pipe.cancel(*t0), std::logic_error);
    pipe.cancel(*t1); // must fence the already submitted copy
    pipe.wait(*t2);   // combines upload with wait
    REQUIRE(dma.received.size() == 3);
    CHECK(dma.received[0] == slice(0, 4));
    CHECK(dma.received[1] == slice(4, 4));
    CHECK(dma.received[2] == all);
}

TEST_CASE("Engram staging fences cancellation, exceptional submission and teardown") {
    DeferredUpload dma;
    const auto slots = dma.allocate(24 * 264);
    WaitingTable blocked;
    {
        Pipeline pipe(blocked, slots, dma);
        const auto first = pipe.try_submit(repeated(0));
        REQUIRE(first);
        blocked.started.wait();
        CHECK_FALSE(pipe.prepared(*first));
        const auto queued = pipe.try_submit(repeated(1));
        REQUIRE(queued);
        pipe.cancel(*first);
        CHECK(blocked.exited);
        pipe.cancel(*queued);
        CHECK(dma.received.empty());
    }

    Fixture fixture(1, 64, false);
    HostTable table(fixture.files);
    CHECK_THROWS_AS((void)Pipeline(table, {slots[0], slots[0]}, dma), std::invalid_argument);
    {
        Pipeline pipe(table, slots, dma);
        LookupBatch large{2, std::vector<std::int64_t>(48), {}};
        CHECK_THROWS_AS((void)pipe.try_submit(std::move(large)), std::out_of_range);
        const auto bad = pipe.try_submit(repeated(64));
        REQUIRE(bad);
        CHECK_THROWS_AS(pipe.wait(*bad), std::out_of_range);
        CHECK(dma.received.empty());

        const auto first = pipe.try_submit(repeated(14));
        REQUIRE(first);
        dma.fail_submit = true;
        CHECK_THROWS_AS(pipe.upload(*first), std::runtime_error);
        REQUIRE(dma.received.size() == 1);
        CHECK(dma.received.back() == fixture.expected(repeated(14)));

        dma.fail_submit = false;
        auto last       = pipe.try_submit(repeated(15));
        REQUIRE(last);
        pipe.upload(*last);
    }
    REQUIRE(dma.received.size() == 2);
    CHECK(dma.received.back() == fixture.expected(repeated(15)));
}

namespace {

// A single fresh queue/cache per point. Time the full synchronous gather
// (dedup, reads, optional cache fill and scatter), excluding hash generation,
// opening files, and output allocation. No synthetic fixture timings.
void bench_gather_table(DiskTable& disk, const LookupBatch& batch, DiskOptions options,
                        const char* workload, std::size_t round_idx, bool expect_cold) {
    std::vector<std::byte> out(batch.bytes());
    const auto prev                             = disk.stats();
    const auto start                            = std::chrono::steady_clock::now();
    const bool complete                         = disk.gather(batch, out);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    REQUIRE(complete);
    const auto now          = disk.stats();
    const auto logical_rows = now.logical_rows - prev.logical_rows;
    const auto cache_hits   = now.cache_hits - prev.cache_hits;
    const auto cache_misses = now.cache_misses - prev.cache_misses;
    const auto page_reads   = now.page_reads - prev.page_reads;
    const auto io_bytes     = now.io_bytes - prev.io_bytes;
    REQUIRE(page_reads == cache_misses);
    REQUIRE(io_bytes == 4096 * page_reads);
    REQUIRE(logical_rows == batch.rows.size());
    if (expect_cold) REQUIRE(cache_hits == 0);
    const double dedup_ratio =
        logical_rows ? 1.0 - static_cast<double>(cache_hits + cache_misses) /
                                 static_cast<double>(logical_rows)
                     : 0.0;
    const double hit_rate = (cache_hits + cache_misses)
                                ? static_cast<double>(cache_hits) /
                                      static_cast<double>(cache_hits + cache_misses)
                                : 0.0;
    if (workload)
        std::cout << "Engram O_DIRECT io_uring gather workload=" << workload
                  << " round=" << round_idx << " tokens=" << batch.tokens
                  << " qd=" << options.io_depth << " peak_outstanding=" << now.peak_outstanding
                  << " cache_bytes=" << options.cache_bytes << " logical_rows=" << logical_rows
                  << " unique_pages=" << (cache_hits + cache_misses)
                  << " dedup_ratio=" << dedup_ratio << " cache_hits=" << cache_hits
                  << " cache_hit_rate=" << hit_rate << " page_reads=" << page_reads
                  << " io_bytes=" << io_bytes << " gather_ms=" << elapsed.count() * 1000
                  << " effective_iops=" << (elapsed.count() > 0 ? page_reads / elapsed.count() : 0.0)
                  << '\n';
}

void bench_gather(std::span<const TableFile> files, DiskOptions options, const LookupBatch& batch,
                  const char* workload) {
    DiskTable disk(files, options);
    bench_gather_table(disk, batch, options, workload, 0, true);
}

template <class T>
std::vector<T> read_resource_vec(const artifact::Reader& reader, std::string_view id) {
    const auto raw = reader.read_object(reader.find(id));
    REQUIRE(raw.size() % sizeof(T) == 0);
    std::vector<T> out(raw.size() / sizeof(T));
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

} // namespace

TEST_CASE("Engram disk and host tables span multi-file extents cleanly") {
    TempDir dir;
    constexpr std::uint32_t kRows = 70; // 5 disk pages (15*4 + 10), 18,480 dense bytes
    std::mt19937 rng(991);
    std::vector<std::byte> dense(kRows * kEngramRowBytes);
    for (auto& b : dense) b = static_cast<std::byte>(rng() & 255);

    // 1. Sharded 4K-paged DiskTable across 3 files (2 + 2 + 1 pages, with 4K prefixes).
    std::vector<std::byte> paged_all(5 * kEngramDiskPageBytes, std::byte{0xA5});
    for (std::uint32_t r = 0; r < kRows; ++r) {
        const auto p = r / kEngramRowsPerDiskPage;
        const auto o = (r % kEngramRowsPerDiskPage) * kEngramRowBytes;
        std::memcpy(paged_all.data() + p * kEngramDiskPageBytes + o,
                    dense.data() + r * kEngramRowBytes, kEngramRowBytes);
    }
    const std::array<std::size_t, 3> page_splits{2, 2, 1};
    TableExtents disk_extents{kRows, {}};
    std::size_t p_cursor = 0;
    for (std::size_t i = 0; i < page_splits.size(); ++i) {
        const auto path  = dir.path / ("disk_part_" + std::to_string(i));
        const auto bytes = page_splits[i] * kEngramDiskPageBytes;
        std::ofstream out(path, std::ios::binary);
        out << std::string(4096, 'P');
        out.write(reinterpret_cast<const char*>(paged_all.data() + p_cursor * kEngramDiskPageBytes),
                  static_cast<std::streamsize>(bytes));
        out.close();
        disk_extents.segments.push_back(FileExtent{path, 4096, bytes});
        p_cursor += page_splits[i];
    }
    DiskTable sharded_disk(std::array{disk_extents},
                           {.cache_bytes = 2 * kEngramDiskPageBytes,
                            .io_depth    = 16,
                            .backend     = io::ReadQueueBackend::IoUring,
                            .mode        = io::ReadMode::Direct,
                            .allow_buffered_fallback = true});

    // 2. Sharded dense HostTable across 3 files split mid-row (4096 + 4096 + 10288 bytes:
    //    4096 % 264 == 136, so rows 15 and 31 intentionally straddle file boundaries!).
    const std::array<std::size_t, 3> host_splits{4096, 4096, dense.size() - 8192};
    TableExtents host_extents{kRows, {}};
    std::size_t h_cursor = 0;
    for (std::size_t i = 0; i < host_splits.size(); ++i) {
        const auto path  = dir.path / ("host_part_" + std::to_string(i));
        const auto bytes = host_splits[i];
        std::ofstream out(path, std::ios::binary);
        out << std::string(17, 'H');
        out.write(reinterpret_cast<const char*>(dense.data() + h_cursor),
                  static_cast<std::streamsize>(bytes));
        out.close();
        host_extents.segments.push_back(FileExtent{path, 17, bytes});
        h_cursor += bytes;
    }
    HostTable sharded_host(std::array{host_extents}, 4);

    // Query all 70 rows (including straddling rows 15 & 31 and final partial page rows 60..69).
    LookupBatch batch;
    batch.tokens = 24;
    batch.rows.resize(batch.tokens * kColumns);
    for (std::size_t i = 0; i < batch.rows.size(); ++i)
        batch.rows[i] = static_cast<std::int64_t>((i * 7 + 15) % kRows);

    std::vector<std::byte> expected(batch.bytes());
    for (std::size_t i = 0; i < batch.rows.size(); ++i) {
        std::memcpy(expected.data() + i * kEngramRowBytes,
                    dense.data() + static_cast<std::size_t>(batch.rows[i]) * kEngramRowBytes,
                    kEngramRowBytes);
    }

    std::vector<std::byte> out_disk(batch.bytes());
    std::vector<std::byte> out_host(batch.bytes());
    REQUIRE(sharded_disk.gather(batch, out_disk));
    REQUIRE(sharded_host.gather(batch, out_host));
    CHECK(out_disk == expected);
    CHECK(out_host == expected);
}

// NINFER_ENGRAM_ARTIFACT=/path/to/deepseek_v41_spark_exl3.ninfer
//   OR NINFER_ENGRAM_L1=/data/l1 NINFER_ENGRAM_L14=/data/l14
// test_engram_storage -tc='*benchmark*'
// Optional: NINFER_ENGRAM_QD (default 512), NINFER_ENGRAM_CACHE_MIB (default 0),
// NINFER_ENGRAM_ROUNDS (default 1), NINFER_ENGRAM_TRACE (6144 int32 raw or compressed IDs).
TEST_CASE("Engram two-layer direct read benchmark") {
    const auto* art = std::getenv("NINFER_ENGRAM_ARTIFACT");
    const auto* l1  = std::getenv("NINFER_ENGRAM_L1");
    const auto* l14 = std::getenv("NINFER_ENGRAM_L14");
    if (!art && !l1 && !l14) {
        Fixture fixture(2, 16, true);
        bench_gather(fixture.files, {.cache_bytes = 0}, {1, std::vector<std::int64_t>(48, 15), {}},
                     nullptr);
        return;
    }
    const auto option = [](const char* name, std::uint64_t fallback) -> std::uint64_t {
        const auto* value = std::getenv(name);
        return value ? std::stoull(value) : fallback;
    };
    const auto qd     = option("NINFER_ENGRAM_QD", 512);
    const auto mib    = option("NINFER_ENGRAM_CACHE_MIB", 0);
    const auto rounds = option("NINFER_ENGRAM_ROUNDS", 1);
    REQUIRE(qd >= 1);
    REQUIRE(qd <= 512);
    REQUIRE(mib <= 1024);
    REQUIRE(rounds >= 1);
    const DiskOptions opts{.cache_bytes = mib << 20, .io_depth = static_cast<std::uint32_t>(qd)};

    if (art) {
        const artifact::Reader reader(art);
        for (std::size_t i = 0; i < reader.directory().objects.size(); ++i)
            reader.validate_object(artifact::ObjectHandle{i});
        const auto map   = read_resource_vec<std::int32_t>(reader, "resource/text/compressed_token_map");
        const auto mults = read_resource_vec<std::int64_t>(reader, "resource/text/engram_multipliers");
        const auto prms  = read_resource_vec<std::int64_t>(reader, "resource/text/engram_primes");
        const HashPlan plan(map, mults, prms);
        const std::array<std::string_view, 2> objs{"text/layers/1/engram/embed",
                                                   "text/layers/14/engram/embed"};
        const auto* trace = std::getenv("NINFER_ENGRAM_TRACE");
        std::vector<TokenId> ids(6144);
        if (trace) {
            std::ifstream input(trace, std::ios::binary);
            REQUIRE(input.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(TokenId)));
        } else {
            std::mt19937 rng(42);
            std::uniform_int_distribution<TokenId> dist(0, static_cast<TokenId>(map.size() - 1));
            for (auto& id : ids) id = dist(rng);
        }
        History history{-1, -1, -1};
        std::vector<std::size_t> chunk_sizes{2048, 4096};
        if (const auto* tok_list = std::getenv("NINFER_ENGRAM_TOKENS")) {
            chunk_sizes.clear();
            std::string_view sv(tok_list);
            while (!sv.empty()) {
                const auto comma = sv.find(',');
                const auto part  = sv.substr(0, comma);
                if (!part.empty()) chunk_sizes.push_back(std::stoull(std::string(part)));
                if (comma == std::string_view::npos) break;
                sv.remove_prefix(comma + 1);
            }
            REQUIRE(!chunk_sizes.empty());
        }
        std::vector<LookupBatch> batches;
        auto remaining = std::span(ids);
        for (std::size_t count : chunk_sizes) {
            REQUIRE(count <= remaining.size());
            const TokenSequence seq{remaining.first(count), {}, history, history};
            batches.push_back(plan.hash(std::array{seq}));
            remaining = remaining.subspan(count);
        }
        if (rounds == 1) {
            for (const auto& batch : batches) {
                DiskTable disk(reader, objs, opts);
                bench_gather_table(disk, batch, opts,
                                   trace ? "artifact_real_trace" : "artifact_synthetic_uniform", 0,
                                   true);
            }
        } else {
            DiskTable disk(reader, objs, opts);
            for (std::size_t r = 0; r < rounds; ++r) {
                for (const auto& batch : batches) {
                    bench_gather_table(disk, batch, opts,
                                       trace ? "artifact_real_trace_warm"
                                             : "artifact_synthetic_uniform_warm",
                                       r, r == 0 && &batch == &batches[0]);
                }
            }
        }
        return;
    }

    REQUIRE(l1);
    REQUIRE(l14);
    std::vector<std::int32_t> map(99092);
    std::iota(map.begin(), map.end(), 0);
    const HashPlan plan(map, multipliers, primes);
    const std::array files{
        TableFile{l1, plan.table_rows(0), option("NINFER_ENGRAM_L1_OFFSET", 0)},
        TableFile{l14, plan.table_rows(1), option("NINFER_ENGRAM_L14_OFFSET", 0)}};
    const auto* trace = std::getenv("NINFER_ENGRAM_TRACE");
    std::vector<TokenId> ids(6144);
    if (trace) {
        std::ifstream input(trace, std::ios::binary);
        REQUIRE(input.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(TokenId)));
    } else {
        std::mt19937 rng(42);
        std::uniform_int_distribution<TokenId> dist(0, 99091);
        for (auto& id : ids) id = dist(rng);
    }
    History history{-1, -1, -1};
    auto remaining = std::span(ids);
    for (std::size_t count : {2048, 4096}) {
        const TokenSequence seq{remaining.first(count), {}, history, history};
        bench_gather(files, opts, plan.hash(std::array{seq}),
                     trace ? "compressed_trace" : "synthetic_uniform");
        remaining = remaining.subspan(count);
    }
}
