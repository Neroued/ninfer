#include <doctest.h>

#include "common/bench_stats.h"
#include "common/runtime_assembly.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/error.h"
#include "ninfer/obs/format_pretty.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/json/json.h"

#include <future>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::runtime {

TEST_CASE("Local launch keeps all 16 EP ranks on one node unless explicitly split") {
    for (bool split : {false, true}) {
        ServeLaunchConfig cfg;
        auto& opt = cfg.driver.rank0_options;
        opt.parallel.dp_size = opt.parallel.ep_size = opt.parallel.vocab_tp_size = 16;
        if (split) {
            char flag[] = "--ranks-per-node", count[] = "8";
            char* argv[] = {flag, count};
            int i = 0;
            REQUIRE(parse_model_load_cli_arg(i, 2, argv, opt));
        }
        const auto topo = resolve_launch_topology(cfg.driver, false, split);
        REQUIRE(topo.world_size() == 16);
        for (const auto& r : topo.ranks) {
            CHECK(r.locality.node_id == (split ? r.rank / 8 : 0U));
            CHECK(r.device_id == (split ? r.rank % 8 : r.rank));
        }
        const auto ep = topo.role_group("ep", 0);
        REQUIRE(ep.has_value());
        CHECK((topo.group(*ep).fabric == model::GroupFabricProfile::IntraNodeHighSpeed) == !split);
    }
    for (bool split : {false, true}) {
        ServeLaunchConfig cfg;
        std::string toml = "[parallel]\ndp=16\nep=16\nvocab_tp=16";
        if (split) toml += "\nranks_per_node=8";
        parse_serve_toml(toml, cfg);
        const auto topo = resolve_launch_topology(cfg.driver, false, cfg.ranks_per_node_explicit);
        CHECK(topo.rank(15).locality.node_id == (split ? 1U : 0U));
    }
    for (bool split : {false, true}) {
        ServeLaunchConfig cfg;
        std::string toml = "[cluster]\nlauncher='local'\n[parallel]\ndp=16\nep=16\nvocab_tp=16";
        if (split) toml += "\nranks_per_node=8";
        parse_serve_toml(toml, cfg);
        const auto topo = resolve_launch_topology(cfg.driver, false, cfg.ranks_per_node_explicit);
        CHECK(topo.rank(15).locality.node_id == (split ? 1U : 0U));
        CHECK(topo.rank(15).device_id == (split ? 7U : 15U));
        const auto ep = topo.role_group("ep", 0);
        REQUIRE(ep.has_value());
        CHECK((topo.group(*ep).fabric == model::GroupFabricProfile::IntraNodeHighSpeed) == !split);
    }
    for (bool split : {false, true}) {
        ServeLaunchConfig cfg;
        std::string toml = "[parallel]\ndp=16\nep=16\nvocab_tp=16";
        if (split) toml += "\nranks_per_node=8";
        auto dep = distributed::parse_deployment_toml(toml);
        cfg.ranks_per_node_explicit |= dep.ranks_per_node_explicit;
        cfg.driver.rank0_options.parallel = dep.parallel;
        cfg.driver.deployment             = std::move(dep);
        const auto topo = resolve_launch_topology(cfg.driver, false, cfg.ranks_per_node_explicit);
        CHECK(topo.rank(15).locality.node_id == (split ? 1U : 0U));
        CHECK(topo.rank(15).device_id == (split ? 7U : 15U));
    }
}

TEST_CASE("EPLB serving pools and all migration options survive worker launch") {
    ServeLaunchConfig cfg;
    auto& opt = cfg.driver.rank0_options;
    CHECK(opt.eplb.mode == eplb::EplbMode::Off);
    parse_serve_toml(R"(
[server]
role = "decode"
[eplb]
mode = "auto"
pool_mode = "auto"
extra_slots_per_rank = "auto"
slow_window_steps = 8
fast_window_steps = 4
max_moves_per_layer = 6
window_token_budget = 32768
step_chunk_bytes = 1048576
roi_factor = 0.123456789
calib_cache_dir = "/tmp/cache dir"
enable_calibration = true
)", cfg);
    CHECK(opt.serving_role == ServingRole::DecodeOnly);
    CHECK(opt.eplb.resolved_extra_slots(opt.serving_role) == 2);
    CHECK(opt.eplb.window_token_budget == 32768);
    CHECK(opt.eplb.step_chunk_bytes == 1048576);
    CHECK(opt.eplb.mode == eplb::EplbMode::Auto);
    CHECK(opt.eplb.slow_window_steps == 8);
    CHECK(opt.eplb.fast_window_steps == 4);
    CHECK(opt.eplb.max_moves_per_layer == 6);
    CHECK(opt.eplb.roi_factor == 0.123456789);
    CHECK(opt.eplb.calib_cache_dir == "/tmp/cache dir");

    const auto apply = [&](std::string flag, std::string value) {
        char* argv[] = {flag.data(), value.data()};
        int i        = 0;
        return parse_model_load_cli_arg(i, 2, argv, opt);
    };
    REQUIRE(apply("--eplb", "on"));
    REQUIRE(apply("--eplb-pool", "prefill"));
    REQUIRE(apply("--eplb-extra-slots", "0"));
    CHECK(opt.eplb.resolved_extra_slots(opt.serving_role) == 0);
    REQUIRE(apply("--eplb-extra-slots", "1"));
    REQUIRE(apply("--eplb-no-calib", ""));
    CHECK(opt.eplb.mode == eplb::EplbMode::On);
    CHECK(opt.eplb.pool_mode == eplb::EplbPoolMode::PdPrefill);
    CHECK(opt.eplb.extra_slots_per_rank == 1);
    CHECK_FALSE(opt.eplb.enable_calibration);
    auto args = distributed::build_worker_model_args(opt, "localhost", 1, 5000);
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    model::ModelLoadOptions worker;
    for (int i = 0; i < static_cast<int>(args.size()); ++i) {
        if (args[i].starts_with("--eplb") || args[i] == "--role")
            REQUIRE(parse_model_load_cli_arg(i, args.size(), argv.data(), worker));
    }
    CHECK(worker.serving_role == opt.serving_role);
    CHECK(worker.eplb == opt.eplb);
    opt.eplb.drift_cosine_threshold = 0.63;
    opt.eplb.ema_alpha_slow         = 0.32;
    opt.eplb.ema_alpha_drift        = 0.95;
    opt.eplb.amort_horizon_steps    = 512;
    opt.eplb.step_chunk_bytes       = 4096;
    opt.eplb.slot_tax_us_override   = 1.5;
    distributed::WorkerRuntimeSpec spec;
    CHECK(distributed::decode_worker_runtime_spec(distributed::encode_worker_runtime_spec(spec))
              .model_options.eplb == eplb::EplbConfig{});
    spec.model_options = opt;
    const auto decoded = distributed::decode_worker_runtime_spec(
        distributed::encode_worker_runtime_spec(spec));
    CHECK(decoded.model_options.serving_role == opt.serving_role);
    CHECK(decoded.model_options.eplb == opt.eplb);
    REQUIRE(apply("--eplb-extra-slots", "auto"));
    CHECK(opt.eplb.resolved_extra_slots(opt.serving_role) == 2);
    CHECK_THROWS_AS(apply("--eplb-window", "0"), std::invalid_argument);
    CHECK_THROWS_AS(apply("--eplb-extra-slots", "-1"), std::invalid_argument);
    CHECK_THROWS_AS(apply("--eplb-roi", "nan"), std::invalid_argument);
    CHECK_THROWS_AS(apply("--eplb-fast-window", "3x"), std::invalid_argument);
    CHECK_THROWS_AS(apply("--eplb-pool", "bad"), std::invalid_argument);
    CHECK_THROWS_AS(parse_serve_toml("[eplb]\nenabled=true", cfg), ConfigError);
}

TEST_CASE("Launch model flags override TOML and reject malformed input") {
    ServeLaunchConfig cfg;
    CHECK(cfg.driver.rank0_options.kv_quant == model::KvQuantKind::Fp8G128);
    CHECK_FALSE(cfg.driver.rank0_options.index_cache_quant.has_value());
    parse_serve_toml(R"(
[server]
host = "localhost"
[model]
artifact = "/models/base.ninfer"
ngram_artifact = "/models/override.q8.ninfer"
index_cache_quant = "fp8"
linear_state_dtype = "BF16"
ngram_placement = "disk"
[engine]
prefix_cache = false
warmup = false
[memory]
device_memory_budget = "8GiB"
vision_memory_budget = "128MiB"
[pd]
rdma_hcas = ["hca0", "hca1"]
)",
                     cfg);
    auto& opt = cfg.driver.rank0_options;
    CHECK(cfg.serving.http.bind_host == "localhost");
    CHECK(opt.artifact_path == "/models/base.ninfer");
    CHECK(opt.ngram_artifact_path == "/models/override.q8.ninfer");
    CHECK(opt.kv_quant == model::KvQuantKind::Fp8G128);
    REQUIRE(opt.index_cache_quant.has_value());
    CHECK(*opt.index_cache_quant == model::KvQuantKind::Fp8G128);
    CHECK(opt.linear_state_dtype == DType::BF16);
    CHECK(opt.ngram_placement == model::NgramPlacement::Disk);
    CHECK_FALSE(opt.enable_prefix_cache);
    CHECK_FALSE(opt.enable_warmup);
    CHECK(opt.memory.device_memory_budget == (8ULL << 30));
    CHECK(opt.memory.vision_memory_budget == (128ULL << 20));
    CHECK(opt.pd_transfer.rdma_hcas == std::vector<std::string>{"hca0", "hca1"});

    const auto apply = [&](std::string flag, std::string value) {
        char* argv[] = {flag.data(), value.data()};
        int i        = 0;
        return parse_model_load_cli_arg(i, 2, argv, opt);
    };
    for (auto [text, dtype] : {std::pair{"fp32", DType::FP32}, std::pair{"FP32", DType::FP32},
                               std::pair{"bf16", DType::BF16}, std::pair{"BF16", DType::BF16}}) {
        REQUIRE(apply("--linear-state-dtype", text));
        CHECK(opt.linear_state_dtype == dtype);
    }
    for (const auto text : {"fp16", "Bf16", ""}) {
        CHECK_THROWS_AS(apply("--linear-state-dtype", text), std::invalid_argument);
        CHECK_THROWS_AS(
            parse_serve_toml(std::string("[model]\nlinear_state_dtype='") + text + "'", cfg),
            std::invalid_argument);
    }
    REQUIRE(apply("--index-cache-quant", "bf16"));
    REQUIRE(opt.index_cache_quant.has_value());
    CHECK(*opt.index_cache_quant == model::KvQuantKind::Bf16);
    REQUIRE(apply("--index-cache-quant", "auto"));
    CHECK_FALSE(opt.index_cache_quant.has_value());
    CHECK_THROWS_AS(apply("--index-cache-quant", "bogus"), std::invalid_argument);
    CHECK_THROWS_AS(parse_serve_toml("[model]\nindex_cache_quant='bogus'", cfg),
                    std::invalid_argument);
    REQUIRE(apply("--ngram-artifact", "/models/override.bf16.ninfer"));
    CHECK(opt.ngram_artifact_path == "/models/override.bf16.ninfer");
    REQUIRE(apply("--prefix-cache", "true"));
    CHECK(opt.enable_prefix_cache);
    for (const auto flag : {"--graph", "--warmup", "--vision", "--overlap", "--prefix-cache"}) {
        for (const auto value : {"0", "1", "true", "false"}) CHECK(apply(flag, value));
        for (const auto value : {"2", "1x", "typo", ""}) {
            CHECK_THROWS_AS(apply(flag, value), std::invalid_argument);
        }
    }
    CHECK_THROWS_AS(parse_serve_toml("[engine]\nprefix_cache=2", cfg), ConfigError);
    CHECK_THROWS_AS(parse_serve_toml("[engine]\nwarmup='true'", cfg), ConfigError);
}

TEST_CASE("Serve scheduler and grammar options resolve defaults, overrides and zero values") {
    ServeLaunchConfig cfg;
    const auto& engine_opts = cfg.engine_overrides;
    const auto& frontend    = cfg.frontend_options;
    CHECK_FALSE(engine_opts.budget_policy.has_value());
    CHECK_FALSE(engine_opts.itl_prefill_chunk_cap.has_value());
    CHECK_FALSE(engine_opts.prefill_decode_credit_tokens.has_value());
    CHECK_FALSE(engine_opts.max_prefill_decode_credit_steps.has_value());
    CHECK(frontend.grammar_cache_bytes == (std::size_t{256} << 20));
    CHECK(frontend.grammar_compiler_threads == 0U);

    for (const auto& [name, policy] : {
             std::pair{"fixed", engine::BudgetPolicy::Fixed},
             std::pair{"wave-adaptive", engine::BudgetPolicy::WaveAdaptive},
             std::pair{"itl-slo", engine::BudgetPolicy::ItlSloGuard},
         }) {
        CAPTURE(name);
        parse_serve_toml(std::string("[engine]\nbudget_policy='") + name + "'", cfg);
        CHECK(engine_opts.budget_policy == policy);
    }
    parse_serve_toml(R"(
[engine]
itl_prefill_chunk_cap = 2048
prefill_decode_credit_tokens = 512
max_prefill_decode_credit_steps = 3
[frontend]
grammar_cache_size = "384MiB"
grammar_compiler_threads = 5
)", cfg);
    CHECK(engine_opts.itl_prefill_chunk_cap == 2048U);
    CHECK(engine_opts.prefill_decode_credit_tokens == 512U);
    CHECK(engine_opts.max_prefill_decode_credit_steps == 3U);
    CHECK(frontend.grammar_cache_bytes == (std::size_t{384} << 20));
    CHECK(frontend.grammar_compiler_threads == 5U);

    parse_serve_toml(R"(
[engine]
prefill_decode_credit_tokens = 0
[frontend]
grammar_cache_size = 0
grammar_compiler_threads = 0
)", cfg);
    CHECK(engine_opts.prefill_decode_credit_tokens == 0U);
    CHECK(frontend.grammar_cache_bytes == 0U);
    CHECK(frontend.grammar_compiler_threads == 0U);

    for (const auto* invalid : {
             "[engine]\nbudget_policy='adaptive'",
             "[engine]\nitl_prefill_chunk_cap=0",
             "[engine]\nprefill_decode_credit_tokens=-1",
             "[engine]\nmax_prefill_decode_credit_steps=0",
             "[engine]\nmax_prefill_wait_steps=0",
             "[engine]\nmax_consecutive_prefill_steps=0",
             "[frontend]\ngrammar_cache_size=-1",
             "[frontend]\ngrammar_cache_size='12XB'",
             "[frontend]\ngrammar_compiler_threads=-1",
         }) {
        CAPTURE(invalid);
        CHECK_THROWS_AS(parse_serve_toml(invalid, cfg), ConfigError);
    }
}

TEST_CASE("Instance inventory separates rank zero loading, warmup timings and graph count") {
    model::ModelRuntimeDescriptor desc;
    desc.bind_ngram(2U, model::NgramPlacement::Host, "q8_g32_fp16",
                    "/models/override.q8.ninfer", 21846036480ULL);
    desc.enable_prefix_cache = true;
    desc.index_cache_quant_name = "bf16";
    distributed::Rank0StartupReport startup{
        .model_load_ms = 75.0,
        .warmup        = {.total_ms        = 16,
                          .prefill_ms      = 3,
                          .decode_graph_ms = 9,
                          .vision_ms       = 4,
                          .graphs_captured = 7},
    };
    for (const auto world : {1U, 2U}) {
        ServeLaunchConfig cfg;
        cfg.driver.rank0_options.parallel.dp_size = world;
        desc.topology                = model::build_topology(cfg.driver.rank0_options.parallel);
        desc.kv_capacity_tokens_peak = 2000;
        auto inventory               = [&](std::uint32_t rank) {
            DeviceFabricInfo fabric;
            fabric.pci_bus_id = "bus-" + std::to_string(rank);
            DeviceEnvironmentInfo env;
            env.device_id = static_cast<std::int32_t>(rank);
            return build_rank_inventory(rank, desc.topology, fabric, env, desc, "auto",
                                                      startup.model_load_ms + rank, startup.warmup);
        };
        if (world == 1) {
            startup.ranks = {inventory(0)};
        } else {
            const auto digest = desc.topology.digest.lo ^ desc.topology.digest.hi;
            distributed::BootstrapCoordinator coordinator("127.0.0.1", 0, world, digest);
            coordinator.start();
            distributed::BootstrapClient leader, worker;
            leader.connect("127.0.0.1", coordinator.bound_port(), 0, digest, 3000);
            worker.connect("127.0.0.1", coordinator.bound_port(), 1, digest, 3000);
            auto peer     = std::async(std::launch::async, [&] {
                return distributed::exchange_rank_inventory(worker, world, inventory(1), 3000);
            });
            startup.ranks = distributed::exchange_rank_inventory(leader, world, inventory(0), 3000);
            CHECK(peer.get().empty());
            coordinator.stop();
        }
        obs::InstanceInfo boot;
        populate_instance_info(boot, cfg, desc, startup, {}, 4, 100);
        const auto pretty = obs::format_boot_summary_pretty(boot);
        CHECK(pretty.find("Rank " + std::to_string(world - 1)) != std::string::npos);
        const auto doc  = json::Doc::parse(obs::encode_instance_info_json(boot));
        const auto root = doc.root();
        CHECK(root.ptr("/model/kv_quant").as_string() == "fp8");
        CHECK(root.ptr("/model/index_cache_quant").as_string() == "bf16");
        CHECK(root.ptr("/model/ngram/placement").as_string() == "host");
        CHECK(root.ptr("/model/ngram/format").as_string() == "q8_g32_fp16");
        CHECK(root.ptr("/model/ngram/artifact_path").as_string() == "/models/override.q8.ninfer");
        CHECK(root.ptr("/model/ngram/table_bytes").as_u64() == 21846036480ULL);
        CHECK(root.ptr("/model/features/prefix_cache").as_bool());
        CHECK(root.ptr("/capacity/kv_tokens_total_peak").as_u64() == 2000 * world);
        CHECK(root.ptr("/topology/dp").as_u64() == world);
        REQUIRE(root.at("ranks").size() == world);
        const auto last = root.at("ranks").at(world - 1);
        CHECK(last.at("warmup_graphs_captured").as_u64() == 7);
        CHECK(last.at("model_load_ms").as_f64() == 75 + world - 1);
        CHECK(last.ptr("/coords/dp").as_u64() == world - 1);
        CHECK(last.at("pci_bus_id").as_string() == "bus-" + std::to_string(world - 1));
        const auto ms = root.at("startup_timings_ms");
        CHECK_FALSE(ms.contains("warmup_graphs_captured"));
        CHECK(ms.at("model_load_rank0").as_f64() == 75);
        CHECK(ms.at("warmup_total_rank0").as_f64() == 16);
        CHECK(ms.at("warmup_prefill_rank0").as_f64() == 3);
        CHECK(ms.at("warmup_graphs_rank0").as_f64() == 9);
        CHECK(ms.at("warmup_vision_rank0").as_f64() == 4);
    }
}

TEST_CASE("PD configuration is visible in both dry-run summary and InstanceInfo") {
    ServeLaunchConfig cfg;
    parse_serve_toml(R"(
[server]
host = "0.0.0.0"
port = 8001
role = "prefill"
instance_id = "p-0"
[observability]
request_ledger_capacity = 0
[model]
artifact = "/models/base.ninfer"
[pd]
enabled = true
transfer_backends = ["rdma_gdr", "tcp"]
data_bind_host = "198.51.100.50"
advertised_host = "198.51.100.50"
rdma_hcas = ["rocep1s0f0"]
staging_ring_mb = 64
)",
                     cfg);
    CHECK(cfg.serving.request_ledger_capacity == 0);
    cfg.driver.rank0_options.pd_transfer.pool_role = model::PdPoolRole::PrefillOnly;
    const auto topo    = model::build_topology(cfg.driver.rank0_options.parallel);
    const auto summary = format_effective_config_summary(cfg, topo);
    CHECK(summary.find("instance=p-0") != std::string::npos);
    CHECK(summary.find("kv_quant=fp8  index_cache_quant=auto") != std::string::npos);
    CHECK(summary.find("enabled=on") != std::string::npos);
    CHECK(summary.find("pool_role=prefill") != std::string::npos);
    CHECK(summary.find("backends=rdma_gdr,tcp") != std::string::npos);
    CHECK(summary.find("data_host=198.51.100.50") != std::string::npos);
    CHECK(summary.find("advertise_host=198.51.100.50") != std::string::npos);
    CHECK(summary.find("staging=64MiB") != std::string::npos);

    model::ModelRuntimeDescriptor desc;
    desc.topology = topo;
    obs::InstanceInfo boot;
    populate_instance_info(boot, cfg, desc, {}, {}, 0, 0);
    const auto pretty = obs::format_boot_summary_pretty(boot);
    CHECK(pretty.find("prefill  full_state") != std::string::npos);
    CHECK(pretty.find("staging=64 MiB") != std::string::npos);
    const auto doc = json::Doc::parse(obs::encode_instance_info_json(boot));
    CHECK(doc.root().ptr("/pd/transfer_backends/1").as_string() == "tcp");
    CHECK(doc.root().ptr("/pd/advertised_host").as_string() == "198.51.100.50");
    CHECK(doc.root().ptr("/pd/enabled").as_bool());
    CHECK(doc.root().ptr("/pd/pool_role").as_string() == "prefill");
    CHECK(doc.root().ptr("/pd/data_bind_host").as_string() == "198.51.100.50");
    CHECK(doc.root().ptr("/pd/staging_ring_mb").as_u64() == 64U);
}

TEST_CASE("Root comm_backend, deployment merge, observability step_timing, and EPLB byte sizes") {
    {
        ServeLaunchConfig cfg;
        parse_serve_toml("comm_backend = 'roce_verbs'\n", cfg);
        CHECK(cfg.driver.rank0_options.comm_backend == "roce_verbs");
    }
    {
        ServeLaunchConfig cfg;
        parse_serve_toml("comm_backend = 'roce_verbs'\n[model]\ncomm_backend = 'nccl'\n", cfg);
        CHECK(cfg.driver.rank0_options.comm_backend == "nccl");
    }
    {
        ServeLaunchConfig cfg;
        parse_serve_toml(R"(
[parallel]
tp = 2
dcp = 2
sp = 2
[observability]
step_timing = true
[eplb]
mode = "auto"
step_chunk_bytes = "2MiB"
)",
                         cfg);
        CHECK(cfg.step_timing);
        CHECK(cfg.driver.rank0_options.eplb.step_chunk_bytes == (2ULL << 20));
        auto dep_nodes_only = distributed::parse_deployment_toml(R"(
[cluster]
launcher = "ssh"
master_host = "198.51.100.50"
bootstrap_port = 29600
control_port = 29601
connect_timeout_ms = 90000
worker_binary = "/opt/ninfer/ninfer-worker"
comm_backend = "roce_verbs"
[[nodes]]
node_id = 0
host = "198.51.100.50"
devices = [0]
[[nodes]]
node_id = 1
host = "198.51.100.51"
devices = [0]
)");
        CHECK_FALSE(dep_nodes_only.has_parallel);
        apply_deployment_config(std::move(dep_nodes_only), cfg);
        CHECK(cfg.driver.rank0_options.parallel.tp_size == 2U);
        CHECK(cfg.driver.rank0_options.parallel.dcp_size == 2U);
        CHECK(cfg.driver.rank0_options.parallel.sp_size == 2U);
        CHECK(cfg.driver.rank0_options.comm_backend == "roce_verbs");
        CHECK(cfg.driver.bootstrap_host == "198.51.100.50");
        CHECK(cfg.driver.bootstrap_port == 29600U);
        CHECK(cfg.driver.control_mux_port == 29601U);
        CHECK(cfg.driver.connect_timeout_ms == 90000);
        CHECK(cfg.driver.worker_binary == "/opt/ninfer/ninfer-worker");
        const auto topo = resolve_launch_topology(cfg.driver, false, cfg.ranks_per_node_explicit);
        CHECK(topo.world_size() == 2U);
        CHECK(topo.config.tp_size == 2U);

        auto dep_with_parallel = distributed::parse_deployment_toml("[parallel]\ndp = 2\n");
        CHECK(dep_with_parallel.has_parallel);
        apply_deployment_config(std::move(dep_with_parallel), cfg);
        CHECK(cfg.driver.rank0_options.parallel.dp_size == 2U);
        CHECK(cfg.driver.rank0_options.parallel.tp_size == 1U);
    }
    {
        ServeLaunchConfig cfg;
        parse_serve_toml("[eplb]\nstep_chunk_bytes = 'auto'\n", cfg);
        CHECK(cfg.driver.rank0_options.eplb.step_chunk_bytes == 0U);
        CHECK_THROWS_AS(parse_serve_toml("[observability]\nstep_timing = 'yes'\n", cfg),
                        ConfigError);
        CHECK_THROWS_AS(parse_serve_toml("[eplb]\nstep_chunk_bytes = '9XB'\n", cfg), ConfigError);

        auto& opt   = cfg.driver.rank0_options;
        auto apply  = [&](std::string flag, std::string value) {
            char* argv[] = {flag.data(), value.data()};
            int i        = 0;
            return parse_model_load_cli_arg(i, 2, argv, opt);
        };
        REQUIRE(apply("--eplb-step-chunk", "4MiB"));
        CHECK(opt.eplb.step_chunk_bytes == (4ULL << 20));
        REQUIRE(apply("--eplb-step-chunk", "auto"));
        CHECK(opt.eplb.step_chunk_bytes == 0U);
        CHECK_THROWS_AS(apply("--eplb-step-chunk", "bad"), ConfigError);
        CHECK_THROWS_AS(apply("--tp", "2abc"), std::invalid_argument);
        CHECK_THROWS_AS(apply("--device", "-1"), std::invalid_argument);
        CHECK_THROWS_AS((void)parse_port_strict("--port", "70000", true), std::invalid_argument);
        CHECK_THROWS_AS((void)parse_port_strict("--bootstrap-port", "0", false),
                        std::invalid_argument);
        CHECK(parse_port_strict("--port", "0", true) == 0U);
        CHECK(parse_port_strict("--port", "8000", true) == 8000U);
    }
    {
        ServeLaunchConfig cfg;
        CHECK_THROWS_AS(parse_serve_toml("[server]\nport = 70000\n", cfg), ConfigError);
        CHECK_THROWS_AS(parse_serve_toml("[pd]\nrdma_traffic_class = 256\n", cfg), ConfigError);
        CHECK_THROWS_AS(parse_serve_toml("[pd]\nrdma_sl = 300\n", cfg), ConfigError);

        // Cross-section role vs pd.handoff_mode validation happens after CLI override merge.
        ServeLaunchConfig hcfg;
        parse_serve_toml("[pd]\nhandoff_mode = 'encoder-bridge'\n", hcfg);
        CHECK_THROWS_AS(validate_serve_launch_config(hcfg), ConfigError);
        hcfg.engine_overrides.initial_role     = ServingRole::PrefillOnly;
        hcfg.driver.rank0_options.serving_role = ServingRole::PrefillOnly;
        CHECK_NOTHROW(validate_serve_launch_config(hcfg));
        const auto topo    = resolve_launch_topology(hcfg.driver, false, false);
        const auto summary = format_effective_config_summary(hcfg, topo);
        CHECK(summary.find("handoff_mode=encoder-bridge") != std::string::npos);
    }
}

} // namespace ninfer::runtime

namespace ninfer::bench {

TEST_CASE("Direct benchmark merges mixed prefill intervals and excludes fallback draft rows") {
    using enum obs::StepKind;
    const obs::StepCommitRecord steps[]{
        {.kind = Prefill, .input_tokens = 16, .submitted_ns = 0, .committed_ns = 4'000'000},
        {.kind                    = Mixed,
         .active_rows             = 2,
         .prefill_rows            = 1,
         .decode_rows             = 1,
         .input_tokens            = 9,
         .committed_decode_tokens = 1,
         .submitted_ns            = 3'000'000,
         .committed_ns            = 6'000'000},
        {.kind                    = SpeculativeVerify,
         .active_rows             = 4,
         .decode_rows             = 4,
         .spec_rows               = 2,
         .committed_decode_tokens = 7,
         .drafted_tokens          = 4,
         .accepted_tokens         = 3,
         .submitted_ns            = 6'000'000,
         .committed_ns            = 7'000'000,
         .pure_decode             = true},
    };
    const auto wave = summarize_steps(steps, 4, 24);
    CHECK(wave.prefill_steps == 2);
    CHECK(wave.prefill_time_ms == doctest::Approx(6));
    CHECK(wave.prefill_tokens_per_second.value() == doctest::Approx(4000));
    CHECK(wave.decode_steps == 2);
    CHECK(wave.committed_decode_tokens == 8);
    CHECK(wave.step_latency_samples == 1);
    CHECK(wave.tokens_per_round.value() == doctest::Approx(2.5));
}

TEST_CASE("Direct benchmark latency, commit cadence and draft acceptance have distinct samples") {
    using enum obs::StepKind;
    const obs::StepCommitRecord steps[]{
        {.kind = Prefill, .input_tokens = 32, .submitted_ns = 0, .committed_ns = 8'000'000},
        {.kind = Decode, .active_rows = 1, .committed_ns = 10'000'000, .pure_decode = true},
        {.kind = Decode, .active_rows = 2, .committed_ns = 20'000'000, .pure_decode = false},
        {.kind                = Decode,
         .active_rows         = 2,
         .committed_ns        = 30'000'000,
         .pure_decode         = true,
         .preemption_occurred = true},
        {.kind                    = Decode,
         .active_rows             = 2,
         .committed_decode_tokens = 2,
         .submitted_ns            = 31'000'000,
         .committed_ns            = 33'000'000,
         .pure_decode             = true},
        {.kind                    = SpeculativeVerify,
         .active_rows             = 2,
         .committed_decode_tokens = 3,
         .drafted_tokens          = 4,
         .accepted_tokens         = 1,
         .submitted_ns            = 34'000'000,
         .committed_ns            = 38'000'000,
         .pure_decode             = true},
    };
    const auto wave = summarize_steps(steps, 2, 32);
    CHECK(wave.prefill_tokens_per_second.value() == doctest::Approx(4000));
    CHECK(wave.step_latency_samples == 2);
    CHECK(wave.step_latency_mean_ms.value() == doctest::Approx(3));
    CHECK(wave.step_latency_p95_ms.value() == doctest::Approx(3.9));
    CHECK(wave.steady_steps == 1);
    CHECK(wave.steady_cadence_ms.value() == doctest::Approx(5));
    CHECK(wave.steady_decode_tokens_per_second.value() == doctest::Approx(600));
    CHECK(wave.speculative_acceptance_rate.value() == doctest::Approx(0.25));
    CHECK(wave.tokens_per_round.value() == doctest::Approx(1.5));

    const auto partial = summarize_steps(std::span(steps).first(5), 2, 32);
    CHECK(partial.step_latency_samples == 1);
    CHECK_FALSE(partial.steady_decode_tokens_per_second.has_value());
    CHECK_FALSE(partial.speculative_acceptance_rate.has_value());
    const auto short_wave = summarize_steps(std::span(steps).first(4), 2, 32);
    CHECK_FALSE(short_wave.step_latency_mean_ms.has_value());

    auto verify                    = steps[5];
    verify.drafted_tokens          = 2;
    verify.accepted_tokens         = 2;
    verify.committed_decode_tokens = 4;
    const auto other               = summarize_steps({&verify, 1}, 2, 0);
    PointAggregate point{};
    point.repeats = {wave, other, partial, short_wave};
    CHECK(point.mean(&RepeatStats::steady_cadence_ms).value() == doctest::Approx(5));
    CHECK(point.mean(&RepeatStats::speculative_acceptance_rate).value() == doctest::Approx(0.625));
    CHECK(point.overall_speculative_acceptance_rate().value() == doctest::Approx(0.5));
    std::string encoded;
    json::Writer writer(encoded);
    write_points_json(writer, {&point, 1});
    const auto doc = json::Doc::parse(encoded);
    CHECK(doc.root().ptr("/0/repeats/0/prefill_tokens_per_second").as_f64() ==
          doctest::Approx(4000));
    CHECK(doc.root().ptr("/0/repeats/2/steady_decode_tokens_per_second").is_null());
    CHECK(doc.root().ptr("/0/repeats/3/step_latency_mean_ms").is_null());
    CHECK(doc.root().ptr("/0/summary/overall_speculative_acceptance_rate").as_f64() ==
          doctest::Approx(0.5));

    std::ostringstream csv;
    write_points_csv(csv, {&point, 1});
    std::istringstream rows(csv.str());
    std::string header, row;
    REQUIRE(std::getline(rows, header).good());
    REQUIRE(std::getline(rows, row).good());
    std::istringstream columns(header), values(row);
    std::string column, value;
    while (std::getline(columns, column, ',')) {
        REQUIRE(static_cast<bool>(std::getline(values, value, ',')));
        const auto metric = doc.root().at(0U).at("summary").find(column);
        if (metric.valid()) CHECK(std::stod(value) == doctest::Approx(metric.as_f64()));
    }
    CHECK(header.find("peak_kv_utilization") != std::string::npos);
    CHECK(header.find("speculative_acceptance_rate_mean") != std::string::npos);
}

} // namespace ninfer::bench
