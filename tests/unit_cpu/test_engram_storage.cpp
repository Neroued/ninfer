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
void bench_gather(std::span<const TableFile> files, DiskOptions options, const LookupBatch& batch,
                  const char* workload) {
    DiskTable disk(files, options);
    std::vector<std::byte> out(batch.bytes());
    const auto start                            = std::chrono::steady_clock::now();
    const bool complete                         = disk.gather(batch, out);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    REQUIRE(complete);
    const auto s = disk.stats();
    REQUIRE(s.page_reads == s.cache_misses);
    REQUIRE(s.io_bytes == 4096 * s.page_reads);
    REQUIRE(s.logical_rows == batch.rows.size());
    if (workload)
        std::cout << "Engram O_DIRECT io_uring first gather workload=" << workload
                  << " tokens=" << batch.tokens << " qd=" << options.io_depth
                  << " peak_outstanding=" << s.peak_outstanding
                  << " cache_bytes=" << options.cache_bytes << " logical_rows=" << s.logical_rows
                  << " dedup_ratio=" << s.dedup_ratio() << " page_reads=" << s.page_reads
                  << " io_bytes=" << s.io_bytes << " gather_ms=" << elapsed.count() * 1000
                  << " effective_iops=" << s.page_reads / elapsed.count() << '\n';
}

} // namespace

// NINFER_ENGRAM_L1=/data/l1 NINFER_ENGRAM_L14=/data/l14 test_engram_storage -tc='*benchmark*'
// Offsets in bytes default to 0. A trace contains 6144 consecutive compressed
// int32 text IDs in native order (2048 then 4096), with shared history.
TEST_CASE("Engram two-layer direct read benchmark") {
    const auto* l1  = std::getenv("NINFER_ENGRAM_L1");
    const auto* l14 = std::getenv("NINFER_ENGRAM_L14");
    if (!l1 && !l14) {
        Fixture fixture(2, 16, true);
        bench_gather(fixture.files, {.cache_bytes = 0}, {1, std::vector<std::int64_t>(48, 15), {}},
                     nullptr);
        return;
    }
    REQUIRE(l1);
    REQUIRE(l14);
    const auto option = [](const char* name, std::uint64_t fallback) -> std::uint64_t {
        const auto* value = std::getenv(name);
        return value ? std::stoull(value) : fallback;
    };
    const auto qd  = option("NINFER_ENGRAM_QD", 512);
    const auto mib = option("NINFER_ENGRAM_CACHE_MIB", 0);
    REQUIRE(qd >= 1);
    REQUIRE(qd <= 512);
    REQUIRE(mib <= 1024);
    const DiskOptions opts{.cache_bytes = mib << 20, .io_depth = static_cast<std::uint32_t>(qd)};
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
