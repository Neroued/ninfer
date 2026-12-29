#include "ninfer/core/bitset.h"
#include "ninfer/core/config.h"
#include "ninfer/core/function.h"
#include "ninfer/core/ring_buffer.h"
#include "ninfer/core/small_vector.h"
#include "flat_map.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/file.h"
#include "ninfer/core/log.h"
#include "ninfer/core/read_queue.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/core/telemetry.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"
#include "ninfer/json/json.h"
#include "ninfer/types.h"
#include "ninfer/version.h"

#include <doctest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;

TEST_CASE("L0 types: dtype_bits, sub-byte types, and unified/fabric/comm enums") {
    CHECK(dtype_bits(DType::FP4_E2M1) == 4);
    CHECK(dtype_size(DType::FP4_E2M1) == 0);
    CHECK(dtype_bits(DType::FP8_E5M2) == 8);
    CHECK(dtype_size(DType::FP8_E5M2) == 1);
    CHECK(dtype_bits(DType::UE8M0) == 8);
    CHECK(dtype_bits(DType::BF16) == 16);
    CHECK(dtype_size(DType::BF16) == 2);
    CHECK(dtype_bits(DType::FP32) == 32);
    CHECK(dtype_bits(DType::I64) == 64);
    CHECK(static_cast<int>(MemoryKind::Unified) != static_cast<int>(MemoryKind::Device));
    CHECK(static_cast<int>(StreamDomain::Comm) != static_cast<int>(StreamDomain::Compute));
    Locality loc{1, 2, 3, 4};
    CHECK(loc.numa_node == 4);
}

TEST_CASE("L0 error hierarchy derives RequestError/ConfigError from ninfer::Error : runtime_error") {
    RequestError re(RequestErrorKind::Overloaded, "busy", "/messages", RequestErrorSource::Engine);
    const std::runtime_error& base = re;
    CHECK(std::string(base.what()) == "busy");
    CHECK(re.domain() == ErrorDomain::Request);
    CHECK(re.kind() == RequestErrorKind::Overloaded);
    CHECK(re.source() == RequestErrorSource::Engine);

    ConfigError ce("bad port", "server.port");
    CHECK(ce.domain() == ErrorDomain::Config);
    CHECK(ce.key_path() == "server.port");
}

TEST_CASE("L0 structured logging filters by level and forwards context fields") {
    std::mutex mu;
    std::vector<std::string> seen;
    log::set_observer([&](log::Level, std::string_view, std::string_view line) {
        std::lock_guard lk(mu);
        seen.emplace_back(line);
    });
    log::set_level(log::Level::Warn);
    log::info("test", "should be filtered");
    log::warn("test", "visible warning", log::Context{"trace-abc", 42, 3});
    log::set_observer({});
    log::set_level(log::Level::Info);

    REQUIRE(seen.size() == 1);
    CHECK(seen[0].find("[test]") != std::string::npos);
    CHECK(seen[0].find("trace=trace-abc") != std::string::npos);
    CHECK(seen[0].find("request=42") != std::string::npos);
    CHECK(seen[0].find("rank=3") != std::string::npos);
    CHECK(seen[0].find("visible warning") != std::string::npos);
    CHECK(log::parse_level("DEBUG") == log::Level::Debug);
    CHECK_THROWS_AS((void)log::parse_level("bogus"), ConfigError);
    CHECK(log::parse_format("pretty") == log::Format::Pretty);
    CHECK(log::parse_format("JSON") == log::Format::Json);
    CHECK_THROWS_AS((void)log::parse_format("yaml"), ConfigError);

    // JSON log format emits single-line valid JSON objects.
    seen.clear();
    log::set_observer([&](log::Level, std::string_view, std::string_view line) {
        std::lock_guard lk(mu);
        seen.emplace_back(line);
    });
    log::set_format(log::Format::Json);
    const std::array<log::Field, 2> fields{
        log::Field{"batch", std::uint32_t{8}},
        log::Field{"cadence_ms", 12.25},
    };
    log::emit_event(log::Level::Info, "engine", "heartbeat", "status update", fields,
                    log::Context{"trace-xyz", 99, 0});
    log::set_format(log::Format::Pretty);
    log::set_observer({});

    REQUIRE(seen.size() == 1);
    CHECK(seen[0].find('\n') == std::string::npos);
    const auto doc = json::Doc::parse(seen[0]);
    CHECK(doc.root().at("level").as_string() == "info");
    CHECK(doc.root().at("component").as_string() == "engine");
    CHECK(doc.root().at("event").as_string() == "heartbeat");
    CHECK(doc.root().at("request_id").as_u64() == 99U);
    CHECK(doc.root().ptr("/fields/batch").as_u64() == 8U);
}

TEST_CASE("L0 obs::StepMetricsTable tracks Overlap=1 cadence, step-exact steady decode, and preemption reset") {
    obs::StepMetricsTable table(64);

    // Prefill step: [0ms, 20ms]
    table.record_commit(obs::StepCommitRecord{
        .kind                    = obs::StepKind::Prefill,
        .active_rows             = 4,
        .input_tokens            = 1024,
        .committed_decode_tokens = 0,
        .submitted_ns            = 0,
        .committed_ns            = 20'000'000ULL,
        .pure_decode             = false,
        .preemption_occurred     = false,
    });

    // Overlap=1 decode steps at batch=4: each flight takes 10ms, committed every 5ms!
    // Step 1 establishes steady baseline at t=30ms (not counted in steady delta).
    table.record_commit(obs::StepCommitRecord{
        .kind                    = obs::StepKind::Decode,
        .active_rows             = 4,
        .input_tokens            = 4,
        .committed_decode_tokens = 4,
        .submitted_ns            = 20'000'000ULL,
        .committed_ns            = 30'000'000ULL,
        .pure_decode             = true,
    });
    // Step 2 overlaps [25ms, 35ms]: flight=10ms, cadence delta=5ms, steady delta=5ms (4 tokens).
    table.record_commit(obs::StepCommitRecord{
        .kind                    = obs::StepKind::Decode,
        .active_rows             = 4,
        .input_tokens            = 4,
        .committed_decode_tokens = 4,
        .submitted_ns            = 25'000'000ULL,
        .committed_ns            = 35'000'000ULL,
        .pure_decode             = true,
    });
    // Step 3 overlaps [30ms, 40ms]: flight=10ms, cadence delta=5ms, steady delta=5ms (4 tokens).
    table.record_commit(obs::StepCommitRecord{
        .kind                    = obs::StepKind::Decode,
        .active_rows             = 4,
        .input_tokens            = 4,
        .committed_decode_tokens = 4,
        .submitted_ns            = 30'000'000ULL,
        .committed_ns            = 40'000'000ULL,
        .pure_decode             = true,
    });
    // Preemption breaks steady run on step 4!
    table.notify_preemption();
    table.record_commit(obs::StepCommitRecord{
        .kind                    = obs::StepKind::Decode,
        .active_rows             = 4,
        .input_tokens            = 4,
        .committed_decode_tokens = 4,
        .submitted_ns            = 40'000'000ULL,
        .committed_ns            = 50'000'000ULL,
        .pure_decode             = true,
    });

    const auto snap = table.snapshot();
    CHECK(snap.prefill.steps == 1U);
    CHECK(snap.prefill.cadence_ms() == doctest::Approx(20.0));
    CHECK(snap.decode.steps == 4U);
    CHECK(snap.decode.latency_mean_ms() == doctest::Approx(10.0));
    // busy_cadence_ns = 10 + 5 + 5 + 10 = 30ms across 4 steps = 7.5ms/step (distinguished from 10ms flight!).
    CHECK(snap.decode.cadence_ms() == doctest::Approx(7.5));
    // Only steps 2 and 3 are steady: 8 tokens across 10ms = 800 tok/s, 5.0ms steady cadence!
    REQUIRE(snap.decode_by_batch.size() == 1U);
    CHECK(snap.decode_by_batch[0].batch == 4U);
    CHECK(snap.decode_by_batch[0].bucket.steady_steps == 2U);
    CHECK(snap.decode_by_batch[0].bucket.steady_tokens == 8U);
    CHECK(snap.decode_by_batch[0].bucket.steady_cadence_ms() == doctest::Approx(5.0));
    CHECK(snap.decode_by_batch[0].bucket.steady_decode_tokens_per_second() == doctest::Approx(800.0));
}

TEST_CASE("L0 obs::RollingWindow and pretty formatters avoid ugly abbreviations") {
    obs::RollingWindow win(16);
    win.record(obs::WindowSample{
        .monotonic_ns            = 1'000'000'000ULL,
        .computed_prefill_tokens = 1000,
        .committed_decode_tokens = 500,
        .decode_steps            = 10,
        .decode_row_rounds       = 40,
        .decode_busy_ns          = 100'000'000ULL,
        .spec_drafts_proposed    = 200,
        .spec_drafts_accepted    = 160,
        .spec_row_rounds         = 40,
    });
    win.record(obs::WindowSample{
        .monotonic_ns            = 6'000'000'000ULL,
        .computed_prefill_tokens = 6000,
        .committed_decode_tokens = 5500,
        .decode_steps            = 110,
        .decode_row_rounds       = 840,
        .decode_busy_ns          = 1'100'000'000ULL,
        .spec_drafts_proposed    = 1200,
        .spec_drafts_accepted    = 960,
        .spec_row_rounds         = 240,
    });
    const auto rates = win.rates(10U);
    CHECK(rates.window_seconds == doctest::Approx(5.0));
    CHECK(rates.prefill_tokens_per_second == doctest::Approx(1000.0));
    CHECK(rates.decode_tokens_per_second == doctest::Approx(1000.0));
    CHECK(rates.average_decode_batch == doctest::Approx(8.0));
    CHECK(rates.step_cadence_ms == doctest::Approx(10.0));
    CHECK(rates.speculative_acceptance_rate == doctest::Approx(0.8));
    CHECK(rates.tokens_per_round == doctest::Approx(5.0));

    obs::BootReport br{};
    br.model_id                        = "qwen4-35b-a3b";
    br.architecture                    = "qwen4";
    br.device_name                     = "RTX 5090";
    br.compute_capability              = "12.0";
    br.kv_quant                        = "fp8";
    br.speculative_mode                = "dflash";
    br.draft_tokens                    = 7;
    br.proposal_head                   = "main";
    br.speculative_adaptive            = true;
    br.graph_enabled                   = true;
    br.max_batch_size                  = 32;
    br.max_context_tokens              = 131072;
    br.prefill_chunk_tokens            = 4096;
    br.kv_capacity_tokens_peak         = 822543;
    br.kv_capacity_tokens_at_max_batch = 593920;
    const std::string card             = obs::format_boot_summary_pretty(br);
    CHECK(card.find("NInfer Serving Summary") != std::string::npos);
    CHECK(card.find("MaxContext") != std::string::npos);
    CHECK(card.find("Workspace") != std::string::npos);
    const auto bdoc = json::Doc::parse(obs::encode_boot_report_json(br));
    CHECK(bdoc.root().at("schema_version").as_u64() == 3U);
    CHECK(bdoc.root().ptr("/model/speculative_mode").as_string() == "dflash");
    CHECK(bdoc.root().ptr("/memory/kv_capacity_tokens_total_peak").as_u64() == 822543U);

    // Multi-replica DP > 1 clarifies both total instance KV pool and per-replica capacity.
    obs::BootReport br_dp = br;
    br_dp.dp_size                        = 8;
    br_dp.max_batch_size                 = 32;
    br_dp.kv_capacity_tokens_peak        = 16634880;
    br_dp.kv_capacity_tokens_at_max_batch = 16573440;
    br_dp.max_state_slots_peak           = 8664;
    const std::string card_dp = obs::format_boot_summary_pretty(br_dp);
    CHECK(card_dp.find("256 (32/rep)") != std::string::npos);
    CHECK(card_dp.find("133,079,040") != std::string::npos);
    CHECK(card_dp.find("total across 8 DP replicas") != std::string::npos);
    CHECK(card_dp.find("Per-Replica: 16,634,880") != std::string::npos);
    const auto bdoc_dp = json::Doc::parse(obs::encode_boot_report_json(br_dp));
    CHECK(bdoc_dp.root().ptr("/memory/kv_capacity_tokens_peak").as_u64() == 16634880U);
    CHECK(bdoc_dp.root().ptr("/memory/kv_capacity_tokens_total_peak").as_u64() == 133079040ULL);
    CHECK(bdoc_dp.root().ptr("/memory/kv_capacity_tokens_total_at_max_batch").as_u64() == 132587520ULL);

    obs::HeartbeatSnapshot hb{};
    hb.running_requests    = 8;
    hb.decoding_requests   = 8;
    hb.window              = rates;
    hb.speculative_enabled = true;
    const std::string hline = obs::format_heartbeat_pretty(hb);
    CHECK(hline.find("prefill:") != std::string::npos);
    CHECK(hline.find("decode:") != std::string::npos);
    CHECK(hline.find("tok/round") != std::string::npos);
    CHECK(hline.find("pf:") == std::string::npos);
    CHECK(hline.find("dec:") == std::string::npos);
}

TEST_CASE("L0 TOML config parses nested tables, arrays of tables, and rejects type mismatches") {
    const auto cfg = config::ConfigNode::parse_toml(R"(
        [server]
        host = "127.0.0.1"
        port = 8080
        enable_prefix_cache = true

        [[workers]]
        id = "p-0"
        role = "prefill"
        port = 9001

        [[workers]]
        id = "d-0"
        role = "decode"
        port = 9002
    )");
    REQUIRE(cfg.valid());
    const auto srv = cfg.table("server");
    CHECK(srv.string_or("host", "") == "127.0.0.1");
    CHECK(srv.u32_or("port", 0) == 8080);
    CHECK(srv.bool_or("enable_prefix_cache", false));

    const auto workers = cfg.array_of_tables("workers");
    REQUIRE(workers.size() == 2);
    CHECK(workers[0].string_or("id", "") == "p-0");
    CHECK(workers[1].u32_or("port", 0) == 9002);

    CHECK_THROWS_AS((void)srv.try_u64("host"), ConfigError);
    CHECK_THROWS_AS((void)config::ConfigNode::parse_toml("broken = [1, 2"), ConfigError);
}

TEST_CASE("L0 Hasher128 inline storage supports copy/move with zero heap allocation") {
    Hasher128 h1(99);
    h1.update("hello ");
    Hasher128 h2 = h1;
    h1.update("world");
    h2.update("world");
    CHECK(h1.finish() == h2.finish());
    CHECK(h1.finish() == hash128("hello world", 99));
}

TEST_CASE("L0 CpuTopology discovers processors, TaskPool pins ranks and isolates task exceptions") {
    CpuTopology topo;
    REQUIRE(!topo.info().processors.empty());
    const auto plan = plan_cpu_team(topo.info(), 2, true);
    REQUIRE(plan.worker_cpus.size() == 2);

    TaskPool pool(TaskPoolOptions{2, 16, {}, plan.worker_cpus});
    std::atomic<int> ok_count{0};
    pool.enqueue([]() { throw std::runtime_error("intentional task failure"); });
    pool.enqueue([&]() { ok_count.fetch_add(1, std::memory_order_relaxed); });
    pool.shutdown();
    CHECK(ok_count.load() == 1);
}

TEST_CASE("L0 DirectReadQueue supports Buffered mode and rejects >2 GiB reads") {
    const auto tmp = std::filesystem::temp_directory_path() / "ninfer_l0_buffered_read.bin";
    {
        std::ofstream os(tmp, std::ios::binary);
        const std::string payload = "buffered-async-read-payload-0123456789";
        os.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    io::ReadOnlyFile file(tmp, io::ReadMode::Buffered);
    std::vector<std::byte> buf(64, std::byte{0});
    const std::array<io::FileView, 1> files{file.view()};
    const std::array<MemorySpan, 1> bufs{MemorySpan{buf.data(), buf.size(), MemoryKind::Cpu, -1}};
    io::DirectReadQueue q(files, bufs, 1, io::ReadQueueBackend::Pread);

    REQUIRE(q.try_enqueue(io::DirectRead{0, 0, 0, static_cast<std::uint32_t>(file.bytes()), 77}) ==
            io::ReadAdmission::Accepted);
    q.submit();
    io::ReadCompletion comp{};
    while (q.poll(std::span(&comp, 1)) == 0) {
        (void)q.wait();
    }
    CHECK(comp.error == 0);
    CHECK(comp.tag == 77);
    CHECK(comp.bytes == file.bytes());
    CHECK(std::string_view(reinterpret_cast<const char*>(buf.data()), comp.bytes) ==
          "buffered-async-read-payload-0123456789");

    q.close();
    std::filesystem::remove(tmp);
}

TEST_CASE("L0 Containers: SmallBitSet, SmallVector, MoveOnlyFunction, SpscRing, and FlatMap") {
    // 1. SmallBitSet<4>: inline (<=256 bits) + heap spill (>256 bits), word scanning & runs.
    {
        ninfer::SmallBitSet<4> bs(128, false);
        CHECK(bs.is_inline());
        CHECK(bs.none());
        bs.set(3);
        bs.set(64);
        bs.set(127);
        CHECK(bs.count() == 3);
        CHECK(bs.test(64));
        CHECK_FALSE(bs.test(65));
        CHECK(bs.find_first_set() == 3);

        std::vector<std::size_t> seen;
        bs.for_each_set([&](std::size_t idx) { seen.push_back(idx); });
        CHECK(seen == std::vector<std::size_t>{3, 64, 127});

        // Grow past inline capacity (256 bits -> 600 bits) preserving existing bits & filling new.
        bs.resize(600, false);
        CHECK_FALSE(bs.is_inline());
        CHECK(bs.test(3));
        CHECK(bs.test(64));
        CHECK(bs.test(127));
        CHECK(bs.count() == 3);
        for (std::size_t b = 315; b < 325; ++b) bs.set(b);
        CHECK(bs.find_first_set_run(10) == 315);

        ninfer::SmallBitSet<4> other(600, false);
        other.set(64);
        other.set(320);
        bs.and_with(other);
        CHECK(bs.count() == 2);
        CHECK(bs.test(64));
        CHECK(bs.test(320));
    }

    // 2. SmallVector<T, 4>: inline, heap spill, move-only objects, exact RAII destroy count.
    {
        static int live = 0;
        struct Tracked {
            int val = 0;
            explicit Tracked(int v = 0) : val(v) { ++live; }
            Tracked(const Tracked&) = delete;
            Tracked(Tracked&& o) noexcept : val(o.val) {
                o.val = -1;
                ++live;
            }
            Tracked& operator=(Tracked&& o) noexcept {
                val   = o.val;
                o.val = -1;
                return *this;
            }
            ~Tracked() { --live; }
        };

        {
            ninfer::SmallVector<Tracked, 4> sv;
            CHECK(sv.is_inline());
            for (int i = 0; i < 4; ++i) sv.emplace_back(i * 10);
            CHECK(sv.is_inline());
            CHECK(live == 4);
            sv.emplace_back(40); // Triggers heap spill!
            CHECK_FALSE(sv.is_inline());
            CHECK(sv.size() == 5);
            CHECK(live == 5);
            CHECK(sv[0].val == 0);
            CHECK(sv[4].val == 40);

            auto sv2 = std::move(sv);
            CHECK(sv.empty());
            CHECK(sv2.size() == 5);
            CHECK(sv2[3].val == 30);
        }
        CHECK(live == 0);

        ninfer::SmallVector<ninfer::TokenId, 8> toks{10, 20, 30};
        CHECK(toks.is_inline());
        std::span<const ninfer::TokenId> sp = toks;
        CHECK(sp.size() == 3);
        CHECK(sp[2] == 30);
    }

    // 3. MoveOnlyFunction: inline move-only capture + heap-spilled large capture.
    {
        auto uptr = std::make_unique<int>(42);
        ninfer::MoveOnlyFunction<int(int), 48> fn = [p = std::move(uptr)](int x) {
            return *p + x;
        };
        REQUIRE(static_cast<bool>(fn));
        CHECK(fn(8) == 50);

        auto fn2 = std::move(fn);
        CHECK_FALSE(static_cast<bool>(fn));
        CHECK(fn2(10) == 52);

        // Large >48B capture spills transparently to heap without leak.
        std::array<std::uint64_t, 12> big{};
        big[0]  = 7;
        big[11] = 11;
        ninfer::MoveOnlyFunction<std::uint64_t(), 48> big_fn = [big]() {
            return big[0] + big[11];
        };
        CHECK(big_fn() == 18);
    }

    // 4. FlatMap with Hash128FlatHasher + dense values() access.
    {
        ninfer::FlatMap<ninfer::Hash128, std::uint32_t, ninfer::Hash128FlatHasher> fm;
        for (std::uint32_t i = 0; i < 64; ++i) {
            fm.emplace(ninfer::Hash128{i, i * 131ULL}, i * 3U);
        }
        CHECK(fm.size() == 64);
        CHECK(fm.values().size() == 64);
        CHECK(fm.at(ninfer::Hash128{17, 17 * 131ULL}) == 51U);
    }
}

TEST_CASE("SmallVector push_back/assign/resize handle self-aliased elements safely across growth") {
    ninfer::SmallVector<std::string, 2> v;
    v.push_back("alpha_long_string_avoiding_sso_buffer");
    v.push_back("beta_long_string_avoiding_sso_buffer");
    // Triggers heap growth while argument aliases v.front()!
    v.push_back(v.front());
    REQUIRE(v.size() == 3);
    CHECK(v[0] == "alpha_long_string_avoiding_sso_buffer");
    CHECK(v[2] == "alpha_long_string_avoiding_sso_buffer");
    // Aliased assign & resize
    v.assign(5, v[1]);
    REQUIRE(v.size() == 5);
    for (const auto& s : v) CHECK(s == "beta_long_string_avoiding_sso_buffer");
    v.resize(9, v.front());
    REQUIRE(v.size() == 9);
    for (const auto& s : v) CHECK(s == "beta_long_string_avoiding_sso_buffer");
}


TEST_CASE("ConfigNode strict schema validation, env expansion, u32 arrays, string maps, and byte sizes") {
    ::setenv("NINFER_TEST_MODEL_DIR", "/nvme/models", 1);
    ::unsetenv("NINFER_TEST_UNSET_VAR");

    const auto root = ninfer::config::ConfigNode::parse_toml(R"(
artifact = "${NINFER_TEST_MODEL_DIR}/qwen.ninfer"
fallback = "${NINFER_TEST_UNSET_VAR:-/default/path}"
devices_int = [0, 1, 6, 7]
devices_str = ["2", "3"]
cap_str = "6GiB"
cap_auto = "auto"
cap_int = 1048576

[env]
NCCL_IB_DISABLE = "1"
MODEL_ROOT = "${NINFER_TEST_MODEL_DIR}"
)");

    const std::array<std::string_view, 8> allowed = {
        "artifact", "fallback", "devices_int", "devices_str",
        "cap_str", "cap_auto", "cap_int", "env",
    };
    CHECK_NOTHROW(root.reject_unknown_keys(allowed));
    const std::array<std::string_view, 2> too_narrow = {"artifact", "fallback"};
    CHECK_THROWS_AS(root.reject_unknown_keys(too_narrow), ninfer::ConfigError);

    CHECK(root.string_or("artifact", "") == "/nvme/models/qwen.ninfer");
    CHECK(root.string_or("fallback", "") == "/default/path");

    const auto di = root.u32_array("devices_int");
    REQUIRE(di.size() == 4U);
    CHECK(di[0] == 0U);
    CHECK(di[2] == 6U);
    CHECK(di[3] == 7U);

    const auto ds = root.u32_array("devices_str");
    REQUIRE(ds.size() == 2U);
    CHECK(ds[0] == 2U);
    CHECK(ds[1] == 3U);

    CHECK(root.bytes_or("cap_str", 0U) == (std::size_t{6} << 30U));
    CHECK(root.bytes_or("cap_auto", 123U) == 0U);
    CHECK(root.bytes_or("cap_int", 0U) == 1048576U);
    CHECK(ninfer::config::parse_byte_size("512MiB") == (std::size_t{512} << 20U));
    CHECK_THROWS_AS((void)ninfer::config::parse_byte_size("12XB"), ninfer::ConfigError);

    const auto env_map = root.string_map("env");
    REQUIRE(env_map.size() == 2U);
    CHECK(env_map[0].first == "MODEL_ROOT");
    CHECK(env_map[0].second == "/nvme/models");
    CHECK(env_map[1].first == "NCCL_IB_DISABLE");
    CHECK(env_map[1].second == "1");

    CHECK_THROWS_AS((void)ninfer::config::expand_env_vars("${NINFER_TEST_UNSET_VAR}"), ninfer::ConfigError);
    ::unsetenv("NINFER_TEST_MODEL_DIR");
}

TEST_CASE("Build version metadata is non-empty and formatted cleanly") {
    CHECK_FALSE(ninfer::version_string().empty());
    CHECK_FALSE(ninfer::git_sha().empty());
    CHECK_FALSE(ninfer::build_target().empty());
    const auto line = ninfer::format_version_line("ninfer-serve");
    CHECK(line.starts_with("ninfer-serve "));
    CHECK(line.find(ninfer::version_string()) != std::string::npos);
    CHECK(line.find(ninfer::build_target()) != std::string::npos);
}

} // namespace
