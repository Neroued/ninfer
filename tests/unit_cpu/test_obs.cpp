#include "ninfer/obs/collectors.h"
#include "ninfer/obs/format_pretty.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/obs/prometheus.h"
#include "ninfer/json/json.h"

#include <doctest.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::obs;

TEST_CASE("Observation step cadence spans modes, batches and mixed rows exactly once") {
    StepMetricsTable table(8);
    table.record_commit({.kind         = StepKind::Decode,
                         .active_rows  = 2,
                         .decode_rows  = 2,
                         .submitted_ns = 10,
                         .committed_ns = 20,
                         .pure_decode  = true});
    table.record_commit({.kind         = StepKind::SpeculativeVerify,
                         .active_rows  = 4,
                         .decode_rows  = 4,
                         .spec_rows    = 2,
                         .submitted_ns = 15,
                         .committed_ns = 24,
                         .pure_decode  = true});
    table.record_commit({.kind         = StepKind::Mixed,
                         .active_rows  = 6,
                         .prefill_rows = 3,
                         .decode_rows  = 3,
                         .spec_rows    = 1,
                         .submitted_ns = 21,
                         .committed_ns = 30});
    table.record_commit({.kind         = StepKind::Decode,
                         .active_rows  = 2,
                         .decode_rows  = 2,
                         .submitted_ns = 25,
                         .committed_ns = 32,
                         .pure_decode  = true});
    table.record_commit({.kind         = StepKind::Prefill,
                         .active_rows  = 1,
                         .prefill_rows = 1,
                         .submitted_ns = 40,
                         .committed_ns = 42});
    auto s = table.snapshot();
    CHECK(s.decode.busy_cadence_ns == 12);
    CHECK(s.speculative_verify.busy_cadence_ns == 4);
    CHECK(s.speculative_verify.spec_rows == 2);
    CHECK(s.mixed.busy_cadence_ns == 6);
    CHECK(s.prefill.busy_cadence_ns == 2);
    CHECK(s.mixed.prefill_rows == 3);
    CHECK(s.mixed.decode_rows == 3);
    CHECK(s.mixed.spec_rows == 1);
    CHECK(s.mixed.steady_steps == 0);
    REQUIRE(s.decode_by_batch.size() == 2);
    CHECK(s.decode_by_batch[0].batch == 2);
    CHECK(s.decode_by_batch[0].bucket.busy_cadence_ns == 12);
    CHECK(s.decode_by_batch[1].batch == 4);
    CHECK(s.decode_by_batch[1].bucket.busy_cadence_ns == 4);
}

TEST_CASE("Idle time separates equal decode batches without clearing earlier timing samples") {
    StepMetricsTable table(2);
    StepCommitRecord step{.kind         = StepKind::Decode,
                          .active_rows  = 2,
                          .decode_rows  = 2,
                          .submitted_ns = 1'000'000,
                          .committed_ns = 3'000'000,
                          .pure_decode  = true};
    step.timing.present       = true;
    step.timing.gpu_active_ns = 1'500'000;
    table.record_commit(step);
    table.notify_idle();
    step.submitted_ns += 1'000'000'000;
    step.committed_ns += 1'000'000'000;
    table.record_commit(step);
    const auto s = table.snapshot();
    CHECK(s.decode.steps == 2);
    CHECK(s.decode.steady_ns == 0);
    CHECK(s.decode.busy_cadence_ns == 4'000'000);
    REQUIRE(s.decode_by_batch.size() == 1);
    CHECK(s.decode_by_batch.front().bucket.steady_steps == 0);
    REQUIRE(s.timing);
    CHECK(s.timing->samples == 2);
    CHECK(s.timing->total_cadence_ns == 4'000'000);
    CHECK(s.timing->host_bubble.mean_ms == doctest::Approx(0.5));
}

TEST_CASE(
    "Timing ring retains the newest 256 samples, per-rank skew and all speculative positions") {
    StepMetricsTable table(2);
    StepCommitRecord r{.kind            = StepKind::SpeculativeVerify,
                       .active_rows     = 2,
                       .decode_rows     = 2,
                       .spec_rows       = 2,
                       .drafted_tokens  = 32,
                       .accepted_tokens = 24,
                       .pure_decode     = true};
    r.timing.present = true;
    r.spec_attempted_per_pos.fill(2);
    r.spec_accepted_per_pos.fill(1);
    std::fill_n(r.spec_accepted_per_pos.begin(), 8, 2);
    for (std::uint64_t i = 1; i <= 300; ++i) {
        r.submitted_ns             = i * 1'000'000;
        r.committed_ns             = r.submitted_ns + 2'000'000;
        r.timing.min_gpu_active_ns = 100'000;
        r.timing.gpu_active_ns     = 100'000 + i * 1'000;
        table.record_commit(r);
    }
    const auto s = table.snapshot();
    REQUIRE(s.timing.has_value());
    CHECK(s.timing->samples == 256);
    CHECK(s.timing->cadence.mean_ms == doctest::Approx(1.0));
    // Remaining skews are 45..300 microseconds.
    CHECK(s.timing->gpu_skew.mean_us() == doctest::Approx(172.5));
    CHECK(s.timing->gpu_skew.p50_us() == doctest::Approx(172.5));
    CHECK(s.timing->gpu_skew.p95_us() == doctest::Approx(287.25));
    CHECK(s.per_position[15].attempted == 600);
    CHECK(s.per_position[15].accepted == 300);
    CHECK(s.per_position[7].acceptance_rate() == doctest::Approx(1.0));
    CHECK(s.per_position[8].acceptance_rate() == doctest::Approx(0.5));
    table.clear_timing_window();
    CHECK_FALSE(table.snapshot().timing.has_value());
    r.timing.present = false;
    table.record_commit(r);
    const auto after = table.snapshot();
    CHECK_FALSE(after.timing.has_value());
    CHECK(after.speculative_verify.steps == 301);
    CHECK(after.per_position[0].attempted == 602);
}

TEST_CASE("Step snapshots are coherent during concurrent commits and timing resets") {
    StepMetricsTable table(8);
    std::barrier start{4};
    std::atomic<bool> done{false}, valid{true};
    std::atomic<unsigned> reads{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 3; ++i)
        readers.emplace_back([&] {
            start.arrive_and_wait();
            do {
                const auto s = table.snapshot();
                const auto n = s.speculative_verify.steps;
                if (s.speculative_verify.rows != 4 * n ||
                    s.speculative_verify.committed_tokens != 6 * n ||
                    s.per_position[0].attempted != 4 * n || s.per_position[0].accepted != 2 * n ||
                    (n &&
                     (s.decode_by_batch.size() != 1 || s.decode_by_batch[0].bucket.steps != n)) ||
                    (s.timing && (s.timing->samples > 256 ||
                                  std::abs(s.timing->gpu_skew.mean_us() - 1.0) > 1.e-9)))
                    valid = false;
                ++reads;
            } while (!done.load());
        });
    start.arrive_and_wait();
    StepCommitRecord r{.kind                    = StepKind::SpeculativeVerify,
                       .active_rows             = 4,
                       .decode_rows             = 4,
                       .spec_rows               = 4,
                       .committed_decode_tokens = 6,
                       .drafted_tokens          = 4,
                       .accepted_tokens         = 2,
                       .pure_decode             = true};
    r.spec_attempted_per_pos[0] = 4;
    r.spec_accepted_per_pos[0]  = 2;
    r.timing.present            = true;
    r.timing.gpu_active_ns      = 2000;
    r.timing.min_gpu_active_ns  = 1000;
    for (unsigned i = 1; i <= 30000; ++i) {
        r.submitted_ns = r.committed_ns;
        r.committed_ns += 4000;
        table.record_commit(r);
        if (i % 500 == 0) table.clear_timing_window();
    }
    done = true;
    for (auto& reader : readers) reader.join();
    CHECK(valid.load());
    CHECK(reads.load() >= 3U);
    CHECK(table.snapshot().speculative_verify.rows == 120000);
}

TEST_CASE(
    "Independent latency distributions retain short token and multi-minute request resolution") {
    auto verify = [](auto& histogram, std::size_t n, double first, double last) {
        histogram.observe(first);
        histogram.observe(last);
        histogram.observe(last + 0.25);
        const auto h = histogram.snapshot();
        REQUIRE(h.bounds_sec.size() == n);
        REQUIRE(h.bucket_counts.size() == n + 1);
        CHECK(h.bounds_sec.front() == doctest::Approx(first));
        CHECK(h.bounds_sec.back() == doctest::Approx(last));
        CHECK(h.bucket_counts.front() == 1);
        CHECK(h.bucket_counts[n - 1] == 2);
        CHECK(h.bucket_counts.back() == 3);
        CHECK(h.count == 3);
        CHECK(h.sum_seconds == doctest::Approx(first + 2 * last + 0.25));
    };
    TtftHistogram ttft;
    TpotHistogram tpot;
    E2eHistogram e2e;
    QueueHistogram queue;
    PdTransferHistogram transfer;
    verify(ttft, 13, 0.005, 60);
    verify(tpot, 12, 0.0005, 0.5);
    verify(e2e, 14, 0.02, 600);
    verify(queue, 11, 0.001, 120);
    verify(transfer, 12, 0.0005, 15);
    for (auto ns : {1'000'000U, 2'000'000U, 4'000'000U, 6'000'000U, 10'000'000U})
        tpot.observe_ns(ns);
    const auto bins = tpot.snapshot();
    for (std::size_t i = 0; i < 6; ++i) CHECK(bins.bucket_counts[i] == i + 1);
    for (auto seconds : {60.0, 120.0, 300.0}) e2e.observe(seconds);
    const auto long_bins = e2e.snapshot();
    for (std::size_t i = 10; i < 14; ++i) CHECK(long_bins.bucket_counts[i] == i - 8);
}

TEST_CASE("Active ledger preserves metadata through phase updates, eviction and filtered queries") {
    RequestLedger ledger(2, 2);
    CHECK(ledger.upsert_active({.request_id = 1, .ingress = IngressKind::Direct}));
    CHECK(ledger.upsert_active(
        {.request_id = 2, .ingress = IngressKind::MuxDecode, .started_unix_ms = 100}));
    CHECK_FALSE(ledger.upsert_active({.request_id = 3}));
    CHECK(ledger.update_active(2, [](RequestRecord& r) {
        r.phase                = "decoding";
        r.cached_prompt_tokens = 37;
        r.pd_transfer_ns       = 2'500'000;
        r.prefill_instance_id  = "p";
        r.decode_instance_id   = "d";
    }));
    const auto q = ledger.query("active", 1, "mux_decode");
    REQUIRE(q.active.size() == 1);
    CHECK(q.active.front().phase == "decoding");
    CHECK(q.recent.empty());
    CHECK(ledger.complete_request(1, [](auto& r) { r.phase = "completed"; }));
    CHECK(ledger.complete_request(2, [](auto& r) {
        r.phase         = "failed";
        r.error_message = std::string(1024, 'x');
    }));
    CHECK_FALSE(ledger.update_active(2, [](auto&) {}));
    ledger.complete_request(
        {.request_id = 3, .phase = "rejected", .error_message = std::string(255, 'z') + "界"});
    const auto all = ledger.query();
    CHECK(all.active.empty());
    REQUIRE(all.recent.size() == 2);
    CHECK(all.recent[0].request_id == 3);
    CHECK(all.recent[0].error_message.size() == 255);
    CHECK(all.recent[1].request_id == 2);
    CHECK(all.recent[1].error_message.size() == 256);
    CHECK(ledger.query("recent", 1).recent.size() == 1);
    CHECK(ledger.query("failed", 2, "direct").recent.empty());
    const auto failed = ledger.query("failed", 1, "mux_decode");
    REQUIRE(failed.recent.size() == 1);
    const auto doc = json::Doc::parse(encode_requests_ledger_json(failed));
    CHECK(doc.ptr("/recent/0/cached_prompt_tokens").as_u64() == 37);
    CHECK(doc.ptr("/recent/0/timings_ms/pd_transfer").as_f64() == doctest::Approx(2.5));
    CHECK(doc.ptr("/recent/0/prefill_instance_id").as_string() == "p");
    CHECK(doc.ptr("/recent/0/decode_instance_id").as_string() == "d");
    CHECK_FALSE(doc.ptr("/recent/0/prompt").valid());
    CHECK_FALSE(doc.ptr("/recent/0/output").valid());
    RequestLedger disabled(0);
    CHECK(disabled.upsert_active({.request_id = 7}));
    disabled.complete_request({.request_id = 7, .phase = "completed"});
    CHECK(disabled.query().active.empty());
    CHECK(disabled.query().recent.empty());
}

TEST_CASE(
    "EventHub resumes after a sequence, bounds history and disconnects only slow subscribers") {
    EventHub hub;
    for (std::uint64_t i = 1; i <= 520; ++i) hub.publish({.event = "heartbeat"});
    CHECK(hub.latest_seq() == 520);
    const auto all = hub.recent(600);
    REQUIRE(all.size() == 512);
    CHECK(all.front().seq == 9);
    CHECK(all.back().seq == 520);
    CHECK(hub.recent(10, 518).size() == 2);
    const auto caught_up = hub.recent_snapshot(10, 520);
    CHECK(caught_up.events.empty());
    CHECK(caught_up.latest_seq == 520);
    const auto tail = hub.recent_snapshot(1, 518);
    REQUIRE(tail.events.size() == 1);
    CHECK(tail.events.back().seq == tail.latest_seq);
    CHECK(tail.latest_seq == 520);
    auto fast = hub.subscribe(518);
    REQUIRE(fast);
    std::string frame;
    REQUIRE(fast->try_pop(frame));
    CHECK(frame.starts_with("id: 519\nevent: heartbeat\ndata: "));
    REQUIRE(fast->try_pop(frame));
    CHECK(frame.starts_with("id: 520\n"));
    CHECK_FALSE(fast->try_pop(frame));
    auto slow = hub.subscribe(0, 1);
    REQUIRE(slow);
    std::vector<std::shared_ptr<EventHub::Subscription>> others;
    for (int i = 0; i < 6; ++i) others.push_back(hub.subscribe());
    CHECK_FALSE(hub.subscribe());
    for (int i = 0; i < 64; ++i) {
        hub.publish({.event = "heartbeat"});
        REQUIRE(fast->try_pop(frame));
    }
    CHECK(slow->closed());
    CHECK_FALSE(fast->closed());
    auto byte_limited = hub.subscribe();
    REQUIRE(byte_limited);
    others.clear();
    fast->close();
    hub.publish({.event = "engine_stall", .message = std::string(33000, 'x')});
    CHECK_FALSE(byte_limited->closed());
    hub.publish({.event = "engine_stall", .message = std::string(33000, 'x')});
    CHECK(byte_limited->closed());
    CHECK(hub.latest_seq() == 586);
}

TEST_CASE("Concurrent event publishers share one sequence and a gap-free replay boundary") {
    EventHub hub;
    auto live = hub.subscribe();
    REQUIRE(live);
    std::barrier start{5};
    std::vector<std::thread> publishers;
    for (int i = 0; i < 4; ++i)
        publishers.emplace_back([&] {
            start.arrive_and_wait();
            for (int j = 0; j < 16; ++j) hub.publish({.event = "worker_connected"});
        });
    start.arrive_and_wait();
    const auto replay = hub.subscribe(0, 64);
    const auto snapshot = hub.recent_snapshot(64);
    CHECK(snapshot.events.size() == snapshot.latest_seq);
    for (auto& writer : publishers) writer.join();
    REQUIRE(replay);
    const auto recent = hub.recent(64);
    REQUIRE(recent.size() == 64);
    for (std::size_t i = 0; i < recent.size(); ++i) {
        CHECK(recent[i].seq == i + 1);
        std::string a, b;
        REQUIRE(live->try_pop(a));
        REQUIRE(replay->try_pop(b));
        CHECK(a == b);
        CHECK(a.starts_with("id: " + std::to_string(i + 1) + "\n"));
    }
    CHECK_FALSE(live->closed());
    CHECK_FALSE(replay->closed());
}

TEST_CASE("Operational event fields reach NDJSON, SSE and recent JSON through one publication") {
    EventHub hub;
    auto sub            = hub.subscribe();
    const auto previous = log::format();
    const auto level    = log::level();
    log::set_format(log::Format::Json);
    log::set_level(log::Level::Info);
    std::string line;
    log::set_observer([&](log::Level, std::string_view, std::string_view text) { line = text; });
    const std::array fields{log::Field{"enabled", true}, log::Field{"reason", "operator\nrequest"}};
    hub.publish_and_log(log::Level::Info, "engine", "step_timing_toggled", "pretty only", fields,
                        {"trace", 42, 3});
    log::set_observer({});
    log::set_format(previous);
    log::set_level(level);
    CHECK(line.find('\n') == std::string::npos);
    const auto logged = json::Doc::parse(line);
    CHECK(logged.ptr("/event").as_string() == "step_timing_toggled");
    CHECK(logged.ptr("/rank").as_i64() == 3);
    CHECK_FALSE(logged.ptr("/message").valid());
    const auto recent =
        json::Doc::parse(encode_events_recent_json(hub.recent(), hub.latest_seq(), "router"));
    CHECK(recent.ptr("/service").as_string() == "router");
    CHECK(recent.ptr("/events/0/seq").as_u64() == 1);
    CHECK(recent.ptr("/events/0/trace_id").as_string() == "trace");
    CHECK(recent.ptr("/events/0/request_id").as_u64() == 42);
    CHECK(recent.ptr("/events/0/fields").dump() == logged.ptr("/fields").dump());
    std::string frame;
    REQUIRE(sub->try_pop(frame));
    REQUIRE(frame.find("data: ") != std::string::npos);
    const auto sse = json::Doc::parse(frame.substr(frame.find("data: ") + 6));
    CHECK(sse.root().dump() == recent.ptr("/events/0").dump());
}

TEST_CASE("Rank inventory and static projectors preserve coordinates, memory and startup timings") {
    RankInventory rank;
    rank.rank                              = 7;
    rank.local_rank                        = 3;
    rank.node_id                           = 2;
    rank.hostname                          = "node-2";
    rank.device_id                         = 4;
    rank.device_name                       = "accelerator";
    rank.compute_capability                = "1.2";
    rank.pci_bus_id                        = "0000:03:00.0";
    rank.numa_node                         = -1;
    rank.unified_memory                    = true;
    rank.rdma_hca_count                    = 2;
    rank.comm_backend                      = "test";
    rank.coords                            = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    rank.memory.device_total_bytes         = 1ULL << 37;
    rank.memory.device_arena_bytes         = 1ULL << 36;
    rank.memory.device_warmup_growth_bytes = -42;
    rank.memory.host_free_post_boot_bytes  = 1ULL << 34;
    rank.warmup_graphs_captured            = 21;
    rank.model_load_ms                     = 12345.5;
    rank.warmup_total_ms                   = 7.125;
    auto wire                              = encode_rank_inventory(rank);
    CHECK(decode_rank_inventory(wire) == rank);
    CHECK_THROWS((void)decode_rank_inventory(std::span(wire).first(wire.size() - 1)));
    wire.push_back(std::byte{});
    CHECK_THROWS((void)decode_rank_inventory(wire));
    InstanceInfo info;
    info.model.model_id = "sample";
    info.topology.kv_cp = 8;
    info.ranks.push_back(rank);
    const auto doc = json::Doc::parse(encode_instance_info_json(info));
    CHECK(doc.ptr("/service").as_string() == "serve");
    CHECK(doc.ptr("/version").as_string() == version_string());
    CHECK(doc.ptr("/ranks/0/coords/vocab_tp").as_u64() == 10);
    CHECK(doc.ptr("/ranks/0/memory/device_warmup_growth_bytes").as_i64() == -42);
    CHECK(doc.ptr("/topology/kv_cp").as_u64() == 8);
    CHECK(format_boot_summary_pretty(info).find(rank.hostname) != std::string::npos);

    RouterInfo router;
    router.models.push_back({"sample", 8192, "generic"});
    auto& worker                            = router.workers.emplace_back();
    worker.instance_id                      = "worker";
    worker.static_info.topology             = info.topology;
    worker.static_info.hardware.device_name = rank.device_name;
    const auto rd                           = json::Doc::parse(encode_router_info_json(router));
    CHECK(rd.ptr("/workers/0/topology/kv_cp").as_u64() == 8);
    CHECK(rd.ptr("/workers/0/hardware/device_name").as_string() == rank.device_name);
}

TEST_CASE("Full and compact snapshots share exact math while omitting only expensive detail") {
    ServeSnapshot s;
    s.monotonic_ns                 = 123;
    s.timestamp_unix_ms            = 321;
    s.instance.step_timing_enabled = true;
    s.scheduling.decode_steps      = 7;
    s.scheduling.decode_row_rounds = 28;
    s.tokens.computed_prefill      = 150;
    s.tokens.reused_prompt         = 50;
    s.steps.mixed.decode_rows      = 3;
    s.steps.decode_by_batch.push_back({4, {}});
    s.steps.timing.emplace().gpu_skew.p95_ms                                        = 0.75;
    s.speculative.per_position[15]                                                  = {10, 7};
    s.requests.by_ingress[static_cast<std::size_t>(IngressKind::MuxPrefill)].failed = 9;
    ContextShardSnapshot a, b;
    a.device.usable_bytes                          = 100;
    a.device.avail_bytes                           = 50;
    a.device.live_bytes                            = 80;
    a.device.tracks.emplace_back().evictable_pages = 3;
    a.host.state.live_slots                        = 2;
    a.host.usable_bytes                            = 100;
    a.host.avail_bytes                             = 20;
    b.replica_id                                   = 1;
    b.device.usable_bytes                          = 300;
    b.device.avail_bytes                           = 250;
    b.device.live_bytes                            = 220;
    b.host.usable_bytes                            = 300;
    b.host.avail_bytes                             = 280;
    s.context                                      = summarize_context({a, b}, 0.9, 0.6);
    CHECK(summarize_context({a, b}).host.lifetime_max_pressure_ratio == doctest::Approx(0.25));
    RouterSnapshot r;
    r.pd_bandwidth_matrix.push_back({"p", "d", 123.4});
    r.workers.emplace_back().mux_rtt_us = 50;
    for (bool compact : {true, false}) {
        const auto sd = json::Doc::parse(encode_serve_snapshot_json(s, compact));
        CHECK_FALSE(sd.ptr("/schema_version").valid());
        CHECK(sd.ptr("/monotonic_ns").as_u64() == 123);
        CHECK(sd.ptr("/timestamp_unix_ms").as_u64() == 321);
        CHECK(sd.ptr("/steps/mixed/decode_rows").as_u64() == 3);
        CHECK(sd.ptr("/requests/by_ingress/mux_prefill/failed").as_u64() == 9);
        CHECK(sd.ptr("/scheduling/average_decode_batch").as_f64() == doctest::Approx(4.0));
        CHECK(sd.ptr("/tokens/prefix_cache_hit_ratio").as_f64() == doctest::Approx(0.25));
        CHECK(sd.ptr("/context/device/pressure_ratio").as_f64() == doctest::Approx(0.25));
        CHECK(sd.ptr("/context/device/occupancy_ratio").as_f64() == doctest::Approx(0.75));
        CHECK(sd.ptr("/context/device/lifetime_max_pressure_ratio").as_f64() ==
              doctest::Approx(0.9));
        CHECK(sd.ptr("/context/host/pressure_ratio").as_f64() == doctest::Approx(0.25));
        CHECK(sd.ptr("/context/host/lifetime_max_pressure_ratio").as_f64() == doctest::Approx(0.6));
        CHECK(sd.ptr("/step_timing/gpu_skew/p95_ms").as_f64() == doctest::Approx(0.75));
        CHECK(sd.ptr("/speculative/per_position/0/position").as_u64() == 15);
        CHECK(sd.ptr("/speculative/per_position/0/acceptance_rate").as_f64() ==
              doctest::Approx(0.7));
        CHECK(sd.ptr("/context/shards").valid() == !compact);
        CHECK(sd.ptr("/steps/decode_by_batch").valid() == !compact);
        if (!compact) {
            CHECK(sd.ptr("/context/shards/0/device/tracks/0/evictable_pages").as_u64() == 3);
            CHECK(sd.ptr("/context/shards/0/host/state/live_slots").as_u64() == 2);
        }
        const auto rd = json::Doc::parse(encode_router_snapshot_json(r, compact));
        CHECK(rd.ptr("/service").as_string() == "router");
        CHECK(rd.ptr("/pd_bandwidth_matrix").valid() == !compact);
        CHECK(rd.ptr("/workers/0/mux_rtt_us").as_f64() == doctest::Approx(50.0));
    }
    ShutdownSummary summary{.service = "router", .rejected_requests = 2};
    CHECK(json::Doc::parse(encode_shutdown_summary_json(summary))
              .ptr("/rejected_requests")
              .as_u64() == 2);
    CHECK(format_shutdown_summary_pretty(summary).find("2 rejected") != std::string::npos);
    HeartbeatSnapshot hb{.service = "router", .workers_up = 1, .workers_total = 2};
    CHECK(format_heartbeat_pretty(hb).find("1/2") != std::string::npos);
}

TEST_CASE("Prometheus projects per-ingress outcomes, physical units, cumulative buckets and stable "
          "worker identities") {
    ServeSnapshot s;
    s.instance.model = "model\"\\\nnext";
    s.requests.by_ingress[static_cast<std::size_t>(IngressKind::MuxDecode)].failed = 11;
    s.pd.pull_duration_ms_total                                                    = 125;
    s.context.device.quarantined_bytes                                             = 8192;
    TpotHistogram tpot;
    tpot.observe_ns(500000);
    tpot.observe(1.5);
    ServePrometheusView v{s};
    v.tpot           = tpot.snapshot();
    const auto serve = render_prometheus_metrics(v);
    CHECK(serve.find("model=\"model\\\"\\\\\\nnext\"") != std::string::npos);
    CHECK(serve.find("ninfer_requests_total{ingress=\"mux_decode\",outcome=\"failed\"} 11\n") !=
          std::string::npos);
    CHECK(serve.find("ninfer_request_tpot_seconds_bucket{le=\"0.0005\"} 1\n") != std::string::npos);
    CHECK(serve.find("ninfer_request_tpot_seconds_bucket{le=\"+Inf\"} 2\n") != std::string::npos);
    CHECK(serve.find("ninfer_pd_pull_duration_seconds_total 0.125\n") != std::string::npos);
    CHECK(serve.find("ninfer_context_device_quarantined_bytes 8192\n") != std::string::npos);
    RouterSnapshot r;
    r.workers.push_back({.instance_id          = "d",
                         .role                 = "decode",
                         .model_id             = "a",
                         .healthy              = true,
                         .draining             = true,
                         .mux_rtt_us           = 125,
                         .active_requests      = 3,
                         .active_export_leases = 7,
                         .decode_step_ms       = 2.5});
    r.workers.push_back({.instance_id = "p", .role = "prefill", .model_id = "a"});
    r.requests.completed              = 6;
    r.routing.prefix_route_hits_total = 4;
    const auto router                 = render_prometheus_metrics(RouterPrometheusView{r});
    const std::string labels          = "{instance=\"d\",role=\"decode\",model=\"a\"} ";
    CHECK(router.find("ninfer_worker_up" + labels + "1\n") != std::string::npos);
    CHECK(router.find("ninfer_worker_draining" + labels + "1\n") != std::string::npos);
    CHECK(router.find("ninfer_worker_export_leases" + labels + "7\n") != std::string::npos);
    CHECK(router.find("ninfer_worker_decode_step_seconds" + labels + "0.0025\n") !=
          std::string::npos);
    CHECK(router.find("ninfer_worker_mux_rtt_seconds" + labels + "0.000125\n") !=
          std::string::npos);
    CHECK(router.find("ninfer_requests_total{outcome=\"completed\"} 6\n") != std::string::npos);
    CHECK(router.find("ninfer_router_prefix_route_hits_total 4\n") != std::string::npos);
    for (const auto& text : {serve, router}) {
        CHECK(text.back() == '\n');
        CHECK(text.find("healthy=") == std::string::npos);
        CHECK(text.find("draining=") == std::string::npos);
        for (const std::string stem :
             {"request_ttft", "request_tpot", "request_e2e", "request_queue", "pd_transfer"}) {
            const std::string name = "ninfer_" + stem + "_seconds";
            CHECK(text.find("# TYPE " + name + " histogram\n") != std::string::npos);
            CHECK(text.find(name + "_bucket{le=\"+Inf\"}") != std::string::npos);
            CHECK(text.find(name + "_sum ") != std::string::npos);
            CHECK(text.find(name + "_count ") != std::string::npos);
        }
    }
}

} // namespace
