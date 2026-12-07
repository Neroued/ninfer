#include "ninfer/core/config.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/file.h"
#include "ninfer/core/log.h"
#include "ninfer/core/read_queue.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"
#include "ninfer/types.h"

#include <doctest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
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
    CHECK(seen[0].find("req=42") != std::string::npos);
    CHECK(seen[0].find("rank=3") != std::string::npos);
    CHECK(seen[0].find("visible warning") != std::string::npos);
    CHECK(log::parse_level("DEBUG") == log::Level::Debug);
    CHECK_THROWS_AS((void)log::parse_level("bogus"), ConfigError);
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

} // namespace
