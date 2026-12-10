#include "ninfer/core/config.h"
#include "ninfer/core/log.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/execution_driver.h"
#include "common/runtime_assembly.h"
#include "ninfer/serve/server.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

ninfer::ServingRole parse_role(std::string_view r) {
    if (r == "prefill" || r == "PrefillOnly") return ninfer::ServingRole::PrefillOnly;
    if (r == "decode" || r == "DecodeOnly") return ninfer::ServingRole::DecodeOnly;
    return ninfer::ServingRole::Unified;
}

std::vector<std::uint32_t> parse_u32_csv(std::string_view s) {
    std::vector<std::uint32_t> out;
    std::size_t p = 0;
    while (p < s.size()) {
        auto c = s.find(',', p);
        if (c == std::string_view::npos) { c = s.size(); }
        out.push_back(static_cast<std::uint32_t>(std::stoul(std::string(s.substr(p, c - p)))));
        p = c + 1;
    }
    return out;
}

// Parses "<node_id>=<host>:<port>[@r0,r1,...]"
ninfer::distributed::ExternalNodeProxySpec parse_node_proxy_spec(std::string_view spec) {
    ninfer::distributed::ExternalNodeProxySpec out{};
    const auto eq = spec.find('=');
    if (eq == std::string_view::npos || eq == 0) {
        throw std::invalid_argument("invalid --node-proxy (expected <node_id>=<host>:<port>[@r0,...]): " +
                                    std::string(spec));
    }
    out.node_id = static_cast<std::uint32_t>(std::stoul(std::string(spec.substr(0, eq))));
    auto rest   = spec.substr(eq + 1);
    const auto at = rest.find('@');
    if (at != std::string_view::npos) {
        out.global_ranks = parse_u32_csv(rest.substr(at + 1));
        rest             = rest.substr(0, at);
    }
    const auto colon = rest.rfind(':');
    if (colon == std::string_view::npos || colon == 0 || colon + 1 >= rest.size()) {
        throw std::invalid_argument("invalid --node-proxy host:port: " + std::string(spec));
    }
    out.host = std::string(rest.substr(0, colon));
    out.port = static_cast<std::uint16_t>(std::stoul(std::string(rest.substr(colon + 1))));
    return out;
}

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-serve --artifact <path> [options]\n"
                 "  --config <path>              Load TOML serving configuration file\n"
                 "  --artifact <[id=]path>       Model .ninfer artifact path (required)\n"
                 "  --host <addr>                HTTP bind host (default: 0.0.0.0)\n"
                 "  --port <port>                HTTP bind port (default: 8000)\n"
                 "  --model <id>                 Served model identifier\n"
                 "  --family <name>              Frontend family override: qwen | generic\n"
                 "  --role <role>                Serving role: unified | prefill | decode\n"
                 "  --instance-id <id>           Cluster instance identifier\n"
                 "  --device <id>                Local GPU device index for rank 0 (default: 0)\n"
                 "  --local-devices <d0,d1,...>  Local Node 0 GPU device IDs\n"
                 "  --kv-quant <fmt>             int8 | bf16 | fp8 | nvfp4 | k8v4 (default: int8)\n"
                 "  --gdn-state-dtype <fmt>      fp32 | bf16 (default: fp32)\n"
                 "  --kv-capacity <auto|N>       KV token capacity (default: auto)\n"
                 "  --max-context <N>            Max context tokens (default: 131072)\n"
                 "  --max-batch <N>              Max concurrent batch size (default: 64)\n"
                 "  --prefill-chunk <N>          Max prefill tokens per step (default: 1024)\n"
                 "  --speculative <mode>         none | mtp | dflash (default: none)\n"
                 "  --draft-tokens <K>           Speculative draft tokens (default: 0/3/7)\n"
                 "  --proposal-head <mode>       full | optimized (default: optimized)\n"
                 "  --vision <0|1>               Enable multimodal vision encoder (default: 1)\n"
                 "  --media-cache-mb <N>         CPU media preprocess LRU cache in MiB (default: 512, 0=off)\n"
                 "  --vision-memory-budget <SZ>  Vision GPU budget (e.g. 64MiB/2GiB, default: auto)\n"
                 "  --default-chat-template-kwargs <json>  Default JSON kwargs for chat template\n"
                 "  --tool-strict-level <lvl>    auto | function | parameter (default: auto)\n"
                 "  --graph <0|1>                Enable CUDA/CoreX Graph decode/verify (default: 1)\n"
                 "  --warmup <0|1>               Enable startup Prefill/Graph/Vision warmup (default: 1)\n"
                 "  --prefix-reuse <0|1>         Enable L3 prefix cache reuse (default: 1)\n"
                 "  --overlap <0|1>              Enable Overlap=1 decode pipeline (default: 1)\n"
                 "  --batch-shape <policy>       graph-bucket | mixed-packed (default: graph-bucket)\n"
                 "  --spec-adaptive <0|1>        Enable adaptive speculative budget (default: 1)\n"
                 "  --spec-min-expand <f>        Adaptive spec expand EWMA threshold (default: 0.45)\n"
                 "  --spec-max-shrink <f>        Adaptive spec shrink EWMA threshold (default: 0.20)\n"
                 "  --expert-cache-bytes <B>     Enable MoE host offload with GPU cache size\n"
                 "  --comm-backend <name>        auto | roce_verbs | nccl | noop\n"
                 "  --moe-backend <name>         auto | local_resident | ep_varlen_a2a | ep_dense_agrs\n"
                 "  --ep-wire <bf16|fp8>         EP dispatch wire format (default: bf16)\n"
                 "  --dp/pp/pcp/tp/adp/dcp/sp/ep/etp/vocab-tp <N>  Parallelism dimensions\n"
                 "  --stage-layers <b0:e0,...>   Explicit PP stage layer ranges\n"
                 "  --deployment <toml>          Multi-node deployment TOML (SSH node-proxy launch)\n"
                 "  --node-proxy <id>=<ip>:<p>[@r0,...]  Connect to pre-started remote node-proxy\n"
                 "  --bootstrap-host <ip>        Leader IP advertised to remote workers\n"
                 "  --bootstrap-port <port>      Bootstrap rendezvous TCP port (default: 29500)\n"
                 "  --control-port <port>        Node-proxy control mux port (default: 29501)\n"
                 "  --worker-bin <path>          Path to ninfer-worker binary\n"
                 "  --connect-timeout-ms <ms>    Distributed startup timeout (default: 120000)\n"
                 "  --rdma-dev <hcas>            Comma-separated RoCE HCAs\n"
                 "  --log-level <lvl>            trace|debug|info|warn|error\n");
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    ninfer::serve::ServingConfig cfg{};
    cfg.http.bind_host = "0.0.0.0";
    cfg.http.port      = 8000;
    std::string family_override;
    ninfer::runtime::FrontendRuntimeOptions fe_opts{};
    std::string config_path;
    std::string deployment_path;
    std::string log_level = "info";

    ninfer::distributed::DistributedDriverConfig dcfg{};
    dcfg.rank0_options.max_batch_size = 16;
    ninfer::runtime::EngineRuntimeOverrides eng_overrides{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--config" && i + 1 < argc) { config_path = argv[++i]; }
    }

    try {
        if (!config_path.empty()) {
            const auto root         = ninfer::config::ConfigNode::load_file(config_path);
            log_level               = root.string_or("log_level", log_level);
            family_override         = root.string_or("family", family_override);
            cfg.instance_id         = root.string_or("instance_id", cfg.instance_id);
            cfg.numeric_instance_id = root.u64_or("numeric_instance_id", cfg.numeric_instance_id);
            cfg.model_id            = root.string_or("model_id", cfg.model_id);
            cfg.frontend_threads    = root.u32_or("frontend_threads", cfg.frontend_threads);
            dcfg.rank0_options.artifact_path =
                root.string_or("artifact", dcfg.rank0_options.artifact_path);
            cfg.engine.initial_role = parse_role(root.string_or("role", "unified"));
            const auto h = root.table("http");
            if (h.valid()) {
                cfg.http.bind_host  = h.string_or("bind_host", cfg.http.bind_host);
                cfg.http.port       = static_cast<std::uint16_t>(h.u64_or("port", cfg.http.port));
                cfg.http.io_threads = h.u32_or("io_threads", cfg.http.io_threads);
            }
        }

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--config") {
                ++i;
                continue;
            }
            if (ninfer::runtime::parse_model_load_cli_arg(i, argc, argv, dcfg.rank0_options)) {
                continue;
            }
            auto next = [&]() -> std::string_view {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + std::string(arg));
                }
                return argv[++i];
            };
            if (arg == "--host") {
                cfg.http.bind_host = std::string(next());
            } else if (arg == "--port") {
                cfg.http.port = static_cast<std::uint16_t>(std::stoul(std::string(next())));
            } else if (arg == "--model") {
                cfg.model_id = std::string(next());
            } else if (arg == "--family") {
                family_override = std::string(next());
            } else if (arg == "--role") {
                cfg.engine.initial_role = parse_role(next());
            } else if (arg == "--instance-id") {
                cfg.instance_id = std::string(next());
            } else if (arg == "--log-level") {
                log_level = std::string(next());
            } else if (arg == "--batch-shape") {
                const auto v = next();
                if (v == "graph-bucket" || v == "graph_bucket") {
                    eng_overrides.batch_shape = ninfer::engine::BatchShapePolicy::GraphBucketFirst;
                } else if (v == "mixed-packed" || v == "mixed_packed") {
                    eng_overrides.batch_shape = ninfer::engine::BatchShapePolicy::MixedPacked;
                } else {
                    throw std::invalid_argument("invalid --batch-shape: " + std::string(v));
                }
            } else if (arg == "--spec-adaptive") {
                eng_overrides.spec_adaptive = (std::stoi(std::string(next())) != 0);
            } else if (arg == "--spec-min-expand") {
                eng_overrides.spec_min_accept_to_expand = std::stod(std::string(next()));
            } else if (arg == "--spec-max-shrink") {
                eng_overrides.spec_max_accept_to_shrink = std::stod(std::string(next()));
            } else if (arg == "--local-devices") {
                dcfg.local_device_ids = parse_u32_csv(next());
            } else if (arg == "--deployment") {
                deployment_path = std::string(next());
            } else if (arg == "--node-proxy") {
                dcfg.external_node_proxies.push_back(parse_node_proxy_spec(next()));
            } else if (arg == "--bootstrap-host") {
                dcfg.bootstrap_host = std::string(next());
            } else if (arg == "--bootstrap-port") {
                dcfg.bootstrap_port = static_cast<std::uint16_t>(std::stoul(std::string(next())));
            } else if (arg == "--control-port") {
                dcfg.control_mux_port = static_cast<std::uint16_t>(std::stoul(std::string(next())));
            } else if (arg == "--worker-bin") {
                dcfg.worker_binary = std::string(next());
            } else if (arg == "--connect-timeout-ms") {
                dcfg.connect_timeout_ms = std::stoi(std::string(next()));
            } else if (arg == "--default-chat-template-kwargs") {
                fe_opts.default_chat_template_kwargs_json = std::string(next());
            } else if (arg == "--tool-strict-level") {
                const auto lvl = next();
                if (lvl == "auto") {
                    fe_opts.tool_strict_level = ninfer::protocol::ToolStrictLevel::Auto;
                } else if (lvl == "function") {
                    fe_opts.tool_strict_level = ninfer::protocol::ToolStrictLevel::Function;
                } else if (lvl == "parameter") {
                    fe_opts.tool_strict_level = ninfer::protocol::ToolStrictLevel::Parameter;
                } else {
                    throw std::invalid_argument(
                        "--tool-strict-level must be auto, function, or parameter");
                }
            } else {
                throw std::invalid_argument("unknown argument: " + std::string(arg));
            }
        }

        ninfer::log::set_level(ninfer::log::parse_level(log_level));

        if (dcfg.rank0_options.artifact_path.empty()) {
            throw std::invalid_argument("ninfer-serve requires --artifact <path>");
        }
        if (cfg.model_id == "default-model") {
            if (!dcfg.rank0_options.model_id.empty()) {
                cfg.model_id = dcfg.rank0_options.model_id;
            } else {
                cfg.model_id =
                    std::filesystem::path(dcfg.rank0_options.artifact_path).stem().string();
            }
        }
        dcfg.rank0_options.model_id = cfg.model_id;

        if (!deployment_path.empty()) {
            dcfg.deployment            = ninfer::distributed::load_deployment_toml(deployment_path);
            dcfg.rank0_options.parallel = dcfg.deployment->parallel;
        }

        ninfer::runtime::register_builtin_models();
        ninfer::runtime::normalize_model_parallel_config(dcfg.rank0_options.artifact_path,
                                                         dcfg.rank0_options.parallel);
        if (dcfg.deployment.has_value()) {
            dcfg.deployment->parallel = dcfg.rank0_options.parallel;
        }

        const auto topo         = ninfer::model::build_topology(dcfg.rank0_options.parallel);
        const auto initial_role = cfg.engine.initial_role;

        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        // Shared atomic offload busy signal wired from L1 LocalOffloadMoeBackend -> L4 HostTransferPacer.
        std::atomic<bool> host_offload_busy{false};
        if (dcfg.rank0_options.expert_cache_bytes > 0U) {
            dcfg.rank0_options.host_offload_busy = &host_offload_busy;
            cfg.pacer.enabled                    = true;
            cfg.pacer.external_l2_offload_busy   = &host_offload_busy;
        }

        std::unique_ptr<ninfer::model::ModelInstance> single_instance;
        std::unique_ptr<ninfer::distributed::DistributedExecutionDriver> dist_driver;
        ninfer::model::ExecutionBackend* exec_backend = nullptr;
        ninfer::model::ModelInstance* local_inst      = nullptr;

        if (topo.world_size() > 1U) {
            dist_driver = std::make_unique<ninfer::distributed::DistributedExecutionDriver>(
                dcfg, [](const ninfer::model::ModelLoadOptions& opt) {
                    return ninfer::runtime::load_model_instance(opt);
                });
            exec_backend = dist_driver.get();
            local_inst   = dist_driver->local_instance();
        } else {
            single_instance = ninfer::runtime::load_model_instance(dcfg.rank0_options);
            if (dcfg.rank0_options.enable_warmup) {
                const auto wrep =
                    single_instance->warmup(ninfer::model::ModelWarmupOptions{.enabled = true});
                ninfer::log::info("ninfer-serve",
                                  "startup warmup completed in " +
                                      std::to_string(static_cast<std::int64_t>(wrep.total_ms)) +
                                      " ms (prefill=" +
                                      std::to_string(static_cast<std::int64_t>(wrep.prefill_ms)) +
                                      " ms, graphs=" + std::to_string(wrep.graphs_captured) + "/" +
                                      std::to_string(
                                          static_cast<std::int64_t>(wrep.decode_graph_ms)) +
                                      " ms, vision=" +
                                      std::to_string(static_cast<std::int64_t>(wrep.vision_ms)) +
                                      " ms)");
            }
            exec_backend    = &single_instance->execution_backend();
            local_inst      = single_instance.get();
        }

        const auto& desc = local_inst->descriptor();
        eng_overrides.initial_role = initial_role;
        cfg.engine                 = ninfer::runtime::build_engine_config(desc, eng_overrides);
        if (dcfg.rank0_options.enable_vision) {
            cfg.multimodal_hook = ninfer::runtime::build_multimodal_hook(*local_inst);
        }
        ninfer::runtime::populate_serving_frontend_bootstrap(desc, cfg);
        auto fe      = ninfer::runtime::build_text_frontend(desc, cfg.model_id, family_override, fe_opts);
        auto grammar = ninfer::runtime::build_grammar_compiler(desc);

        ninfer::serve::ServingRuntime server(cfg, *exec_backend, std::move(fe), grammar.get());
        server.start();
        ninfer::log::info("ninfer-serve",
                          "listening on " + cfg.http.bind_host + ":" +
                              std::to_string(server.port()) + " (arch=" + desc.architecture +
                              ", model=" + cfg.model_id + ", world=" +
                              std::to_string(topo.world_size()) + ", kv_cap=" +
                              std::to_string(desc.kv_capacity_tokens) + ", graph=" +
                              (desc.graph_enabled ? "1" : "0") + ")");

        while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        ninfer::log::info("ninfer-serve", "shutdown signal received; draining active requests");
        server.begin_drain();
        (void)server.wait_drained(std::chrono::seconds(5));
        server.stop();
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ninfer-serve fatal error: %s\n", ex.what());
        return 1;
    }
}
