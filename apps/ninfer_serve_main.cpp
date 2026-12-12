#include "ninfer/core/config.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/hash.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/execution_driver.h"
#include "common/runtime_assembly.h"
#include "ninfer/serve/server.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
    if (r == "unified" || r == "Unified") return ninfer::ServingRole::Unified;
    throw std::invalid_argument("invalid --role (expected unified | prefill | decode): " +
                                std::string(r));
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
                 "Usage: ninfer-serve [--config <serve.toml>] [--artifact <path>] [options]\n"
                 "  --config <path>              Load unified serve.toml configuration\n"
                 "  --deployment <toml>          Optional standalone topology TOML (merged before CLI)\n"
                 "  --dry-run                    Validate config, print effective topology, and exit\n"
                 "  --artifact <[id=]path>       Model .ninfer artifact path\n"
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
                 "  --max-context <auto|N>       Max context tokens (default: auto = min(model_max, Zone 3))\n"
                 "  --max-batch <N>              Max concurrent batch size (default: 64)\n"
                 "  --prefill-chunk <N>          Max prefill tokens per step (default: 1024)\n"
                 "  --speculative <mode>         none | mtp | dflash (default: none)\n"
                 "  --draft-tokens <K>           Speculative draft tokens (default: 0/3/7)\n"
                 "  --proposal-head <optimized|full>  Speculative proposal head (default: optimized)\n"
                 "  --ple-placement <auto|device|host|disk>  Per-layer embeddings (default: auto)\n"
                 "  --vision <0|1>               Enable multimodal vision encoder (default: 1)\n"
                 "  --default-chat-template-kwargs <json>  Default JSON kwargs for chat template\n"
                 "  --tool-strict-level <lvl>    auto | function | parameter (default: auto)\n"
                 "  --graph <0|1>                Enable CUDA/CoreX Graph decode/verify (default: 1)\n"
                 "  --warmup <0|1>               Enable startup Prefill/Graph/Vision warmup (default: 1)\n"
                 "  --prefix-reuse <0|1>         Enable Radix prefix cache reuse (default: 1)\n"
                 "  --overlap <0|1>              Enable non-speculative Decode Overlap=1 (default: 1)\n"
                 "  --batch-shape <policy>       graph-bucket | mixed-packed (default: graph-bucket)\n"
                 "  --min-pp-chunk <N>           Min adaptive PP Prefill quantum (0=fixed, default: 512)\n"
                 "  --spec-adaptive <0|1>        Enable adaptive speculative budget (default: 1)\n"
                 "  --spec-min-expand <f>        Adaptive spec expand EWMA threshold (default: 0.45)\n"
                 "  --spec-max-shrink <f>        Adaptive spec shrink EWMA threshold (default: 0.20)\n"
                 "  --gpu-memory-utilization <auto|f>  Process GPU memory ceiling ratio in (0,1] (default: auto)\n"
                 "  --gpu-memory-budget <SZ>     Explicit total process GPU memory ceiling (mutually exclusive w/ util)\n"
                 "  --kv-cache-budget <auto|SZ>  Zone 3 Unified Context Arena GPU cap (default: auto)\n"
                 "  --min-kv-tokens <N>          Fail-fast minimum KV token SLA guarantee (default: 0)\n"
                 "  --host-cache-budget <0|auto|SZ>  Per-rank Host Tier-2 pinned cache (default: 0=off)\n"
                 "  --host-memory-reserve <auto|SZ>  Minimum host MemAvailable OS reserve (default: auto)\n"
                 "  --expert-cache <0|auto|SZ>   MoE host offload GPU expert cache (default: 0=off)\n"
                 "  --vision-memory-budget <auto|SZ>  Stage-0 Vision GPU budget (default: auto)\n"
                 "  --media-cache <SZ>           Rank-0 CPU media preprocess LRU cache (default: 512MiB, 0=off)\n"
                 "  --comm-backend <name>        auto | roce_verbs | nccl | noop\n"
                 "  --moe-backend <name>         auto | local_resident | ep_varlen_a2a | ep_dense_agrs\n"
                 "  --ep-wire <bf16|fp8>         EP dispatch wire format (default: bf16)\n"
                 "  --dp/pp/pcp/tp/adp/dcp/sp/ep/etp/vocab-tp <N>  Parallelism dimensions\n"
                 "  --stage-layers <b0:e0,...>   Explicit PP stage layer ranges\n"
                 "  --launcher <mode>            Cluster launcher: local | ssh | external\n"
                 "  --expected-nodes <N>         External mode node count (dynamic Bootstrap rendezvous)\n"
                 "  --node-proxy <id>=<ip>:<p>[@r0,...]  Connect to pre-started remote node-proxy\n"
                 "  --bootstrap-host <ip|host>   Leader address advertised to remote workers\n"
                 "  --bootstrap-port <port>      Bootstrap rendezvous TCP port (default: 29500)\n"
                 "  --control-port <port>        Node-proxy control mux port (default: 29501)\n"
                 "  --worker-bin <path>          Default path to ninfer-worker binary\n"
                 "  --connect-timeout-ms <ms>    Distributed startup timeout (default: 120000)\n"
                 "  --rdma-dev <hcas>            Comma-separated RoCE HCAs\n"
                 "  --pd-transfer-backends <csv> PD data-plane backends (auto|direct_ipc,rdma_gdr,rdma_staged,tcp)\n"
                 "  --pd-intra-backends <csv>    Intra-node PD backends override\n"
                 "  --pd-inter-backends <csv>    Inter-node PD backends override\n"
                 "  --pd-data-host <ip>          PD TCP data-plane bind IP\n"
                 "  --pd-advertise-host <ip>     PD TCP advertised IP for cross-host peers\n"
                 "  --pd-staging-mb <MiB>        PD staged RDMA ring size per peer (default: 32)\n"
                 "  --log-level <lvl>            trace|debug|info|warn|error\n");
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    ninfer::runtime::ServeLaunchConfig launch{};
    launch.serving.http.bind_host = "0.0.0.0";
    launch.serving.http.port      = 8000;

    std::string config_path;
    std::string deployment_path;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--config" && i + 1 < argc) { config_path = argv[++i]; }
        if (arg == "--deployment" && i + 1 < argc) { deployment_path = argv[++i]; }
    }

    try {
        // Layer 1: Unified serve.toml
        if (!config_path.empty()) { ninfer::runtime::load_serve_toml(config_path, launch); }

        // Layer 2: Optional standalone deployment.toml (applied BEFORE CLI so CLI always wins!)
        if (!deployment_path.empty()) {
            auto dep                           = ninfer::distributed::load_deployment_toml(deployment_path);
            launch.driver.rank0_options.parallel = dep.parallel;
            if (!dep.comm_policy.backend_name.empty() &&
                (launch.driver.rank0_options.comm_backend.empty() ||
                 launch.driver.rank0_options.comm_backend == "auto")) {
                launch.driver.rank0_options.comm_backend = dep.comm_policy.backend_name;
            }
            if (!dep.master_host.empty()) { launch.driver.bootstrap_host = dep.master_host; }
            if (!dep.bootstrap_bind_host.empty()) {
                launch.driver.bootstrap_bind_host = dep.bootstrap_bind_host;
            }
            if (dep.bootstrap_port != 0U) { launch.driver.bootstrap_port = dep.bootstrap_port; }
            if (dep.control_mux_port != 0U) {
                launch.driver.control_mux_port = dep.control_mux_port;
            }
            if (dep.bootstrap_timeout_ms > 0U) {
                launch.driver.connect_timeout_ms = static_cast<int>(dep.bootstrap_timeout_ms);
            }
            if (!dep.worker_binary.empty()) { launch.driver.worker_binary = dep.worker_binary; }
            launch.driver.deployment = std::move(dep);
        }

        // Layer 3: Explicit CLI flags (highest precedence — never clobbered by TOML)
        auto& cfg           = launch.serving;
        auto& dcfg          = launch.driver;
        auto& eng_overrides = launch.engine_overrides;
        auto& fe_opts       = launch.frontend_options;
        std::string cli_rdma_dev;

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--config" || arg == "--deployment") {
                ++i;
                continue;
            }
            if (arg == "--dry-run") {
                launch.dry_run = true;
                continue;
            }
            if (arg == "--rdma-dev") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for --rdma-dev");
                }
                cli_rdma_dev = argv[++i];
                ::setenv("NINFER_ROCE_HCAS", cli_rdma_dev.c_str(), 1);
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
                launch.family_override = std::string(next());
            } else if (arg == "--role") {
                eng_overrides.initial_role = parse_role(next());
            } else if (arg == "--instance-id") {
                cfg.instance_id = std::string(next());
            } else if (arg == "--log-level") {
                launch.log_level = std::string(next());
            } else if (arg == "--batch-shape") {
                const auto v = next();
                if (v == "graph-bucket" || v == "graph_bucket") {
                    eng_overrides.batch_shape = ninfer::engine::BatchShapePolicy::GraphBucketFirst;
                } else if (v == "mixed-packed" || v == "mixed_packed") {
                    eng_overrides.batch_shape = ninfer::engine::BatchShapePolicy::MixedPacked;
                } else {
                    throw std::invalid_argument("invalid --batch-shape: " + std::string(v));
                }
            } else if (arg == "--min-pp-chunk") {
                eng_overrides.min_pp_chunk_tokens =
                    static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--spec-adaptive") {
                eng_overrides.spec_adaptive = (std::stoi(std::string(next())) != 0);
            } else if (arg == "--spec-min-expand") {
                eng_overrides.spec_min_accept_to_expand = std::stod(std::string(next()));
            } else if (arg == "--spec-max-shrink") {
                eng_overrides.spec_max_accept_to_shrink = std::stod(std::string(next()));
            } else if (arg == "--local-devices") {
                dcfg.local_device_ids = parse_u32_csv(next());
            } else if (arg == "--launcher") {
                if (!dcfg.deployment.has_value()) {
                    dcfg.deployment = ninfer::distributed::DeploymentConfig{};
                }
                dcfg.deployment->launcher =
                    ninfer::distributed::parse_cluster_launcher_kind(next());
            } else if (arg == "--expected-nodes") {
                if (!dcfg.deployment.has_value()) {
                    dcfg.deployment = ninfer::distributed::DeploymentConfig{};
                }
                dcfg.deployment->expected_nodes =
                    static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--node-proxy") {
                dcfg.external_node_proxies.push_back(parse_node_proxy_spec(next()));
            } else if (arg == "--bootstrap-host") {
                dcfg.bootstrap_host = std::string(next());
                if (dcfg.deployment.has_value()) {
                    dcfg.deployment->master_host = dcfg.bootstrap_host;
                }
            } else if (arg == "--bootstrap-port") {
                dcfg.bootstrap_port = static_cast<std::uint16_t>(std::stoul(std::string(next())));
                if (dcfg.deployment.has_value()) {
                    dcfg.deployment->bootstrap_port = dcfg.bootstrap_port;
                }
            } else if (arg == "--control-port") {
                dcfg.control_mux_port = static_cast<std::uint16_t>(std::stoul(std::string(next())));
                if (dcfg.deployment.has_value()) {
                    dcfg.deployment->control_mux_port = dcfg.control_mux_port;
                }
            } else if (arg == "--worker-bin") {
                dcfg.worker_binary = std::string(next());
                if (dcfg.deployment.has_value()) {
                    dcfg.deployment->worker_binary = dcfg.worker_binary;
                }
            } else if (arg == "--connect-timeout-ms") {
                dcfg.connect_timeout_ms = std::stoi(std::string(next()));
                if (dcfg.deployment.has_value()) {
                    dcfg.deployment->bootstrap_timeout_ms =
                        static_cast<std::uint32_t>(dcfg.connect_timeout_ms);
                }
            } else if (arg == "--pd-transfer-backends" || arg == "--pd-intra-backends" ||
                       arg == "--pd-inter-backends") {
                const auto csv = next();
                std::vector<std::string> list;
                std::size_t pos = 0;
                while (pos < csv.size()) {
                    auto c = csv.find(',', pos);
                    if (c == std::string_view::npos) { c = csv.size(); }
                    if (c > pos) { list.emplace_back(csv.substr(pos, c - pos)); }
                    pos = c + 1U;
                }
                if (arg == "--pd-transfer-backends") {
                    dcfg.rank0_options.pd_transfer.transfer_backends = std::move(list);
                } else if (arg == "--pd-intra-backends") {
                    dcfg.rank0_options.pd_transfer.intra_node_backends = std::move(list);
                } else {
                    dcfg.rank0_options.pd_transfer.inter_node_backends = std::move(list);
                }
            } else if (arg == "--pd-data-host") {
                dcfg.rank0_options.pd_transfer.data_bind_host = std::string(next());
            } else if (arg == "--pd-advertise-host") {
                dcfg.rank0_options.pd_transfer.advertised_host = std::string(next());
            } else if (arg == "--pd-staging-mb") {
                dcfg.rank0_options.pd_transfer.staging_ring_mb =
                    static_cast<std::uint32_t>(std::stoul(std::string(next())));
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

        if (!cli_rdma_dev.empty()) {
            dcfg.rank0_options.pd_transfer.rdma_hcas.clear();
            std::size_t pos = 0;
            while (pos < cli_rdma_dev.size()) {
                auto c = cli_rdma_dev.find(',', pos);
                if (c == std::string::npos) { c = cli_rdma_dev.size(); }
                if (c > pos) {
                    dcfg.rank0_options.pd_transfer.rdma_hcas.emplace_back(
                        cli_rdma_dev.substr(pos, c - pos));
                }
                pos = c + 1U;
            }
        }
        if (!cli_rdma_dev.empty() && dcfg.deployment.has_value()) {
            dcfg.deployment->node_defaults.roce_hcas = cli_rdma_dev;
            for (auto& node : dcfg.deployment->nodes) {
                node.roce_hcas = cli_rdma_dev;
            }
        }
        ninfer::log::set_level(ninfer::log::parse_level(launch.log_level));
        dcfg.log_level = launch.log_level;

        // Resolve Node 0's effective local artifact path (per-node override takes precedence locally).
        std::string node0_artifact = dcfg.rank0_options.artifact_path;
        if (dcfg.deployment.has_value()) {
            for (const auto& n : dcfg.deployment->nodes) {
                if ((n.is_local || n.node_id == 0U) && !n.artifact_path.empty()) {
                    node0_artifact = n.artifact_path;
                    break;
                }
            }
        }
        if (node0_artifact.empty()) {
            throw std::invalid_argument(
                "ninfer-serve requires --artifact <path> (or [model].artifact / node[0].artifact)");
        }
        if (dcfg.rank0_options.artifact_path.empty()) {
            dcfg.rank0_options.artifact_path = node0_artifact;
        }
        if (cfg.model_id == "default-model") {
            if (!dcfg.rank0_options.model_id.empty()) {
                cfg.model_id = dcfg.rank0_options.model_id;
            } else {
                cfg.model_id = std::filesystem::path(node0_artifact).stem().string();
            }
        }
        dcfg.rank0_options.model_id = cfg.model_id;

        // Derive collision-free numeric_instance_id, fresh incarnation_epoch on restart, and host node_id.
        {
            const auto& host_id = ninfer::query_local_host_identity();
            if (cfg.locality.node_id == 0U) {
                cfg.locality.node_id = ninfer::derive_host_node_id(host_id.boot_id);
            }
            if (dcfg.deployment.has_value() && !dcfg.deployment->nodes.empty()) {
                const auto& n0 = dcfg.deployment->nodes[0];
                if (cfg.locality.domain_id == 0U && n0.domain_id != 0U) {
                    cfg.locality.domain_id = n0.domain_id;
                }
                if (cfg.locality.clique_id == 0U && n0.clique_id != 0U) {
                    cfg.locality.clique_id = n0.clique_id;
                }
                if (cfg.locality.numa_node == 0U && !n0.numa_nodes.empty()) {
                    cfg.locality.numa_node = n0.numa_nodes[0];
                }
            }
            if (cfg.numeric_instance_id == 1U) {
                const std::string id_seed =
                    cfg.instance_id + ":" + cfg.http.bind_host + ":" +
                    std::to_string(cfg.http.port) + ":" + host_id.boot_id;
                const auto ih = ninfer::hash128(id_seed);
                cfg.numeric_instance_id = ih.lo | 1ULL;
            }
            if (cfg.incarnation_epoch == 1U) {
                const auto now_us = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count());
                cfg.incarnation_epoch = std::max<std::uint64_t>(2ULL, now_us);
            }
        }

        // Sync final CLI-merged parallel config into DeploymentConfig before topology normalization.
        if (dcfg.deployment.has_value()) {
            dcfg.deployment->parallel = dcfg.rank0_options.parallel;
        }

        ninfer::runtime::register_builtin_models();
        if (std::filesystem::exists(node0_artifact)) {
            ninfer::runtime::normalize_model_parallel_config(node0_artifact,
                                                             dcfg.rank0_options.parallel);
            if (dcfg.deployment.has_value()) {
                dcfg.deployment->parallel = dcfg.rank0_options.parallel;
            }
        } else if (!launch.dry_run) {
            throw std::runtime_error("artifact file does not exist: " + node0_artifact);
        }

        const auto topo = dcfg.deployment.has_value()
                              ? ninfer::distributed::build_deployment_topology(*dcfg.deployment)
                              : ninfer::model::build_topology(dcfg.rank0_options.parallel);

        dcfg.rank0_options.memory.validate();
        if (launch.dry_run) {
            const std::string summary =
                ninfer::runtime::format_effective_config_summary(launch, topo);
            std::fwrite(summary.data(), 1, summary.size(), stdout);
            return 0;
        }

        // Probe L1 physical fabric on rank-0 GPU to fill auto Locality (clique_id / numa_node)
        // without overriding explicit TOML/CLI locality fields.
        {
            const std::int32_t rank0_dev =
                !topo.ranks.empty() ? topo.ranks[0].device_id : 0;
            const auto& fabric    = ninfer::probe_device_fabric(rank0_dev);
            const auto auto_loc   = ninfer::derive_default_locality(fabric);
            if (cfg.locality.node_id == 0U) { cfg.locality.node_id = auto_loc.node_id; }
            if (cfg.locality.clique_id == 0U) { cfg.locality.clique_id = auto_loc.clique_id; }
            if (cfg.locality.numa_node == 0U) { cfg.locality.numa_node = auto_loc.numa_node; }
            ninfer::log::info("fabric",
                              "rank0 dev=" + std::to_string(rank0_dev) +
                                  " uuid=" + fabric.gpu_uuid.substr(0, 12) +
                                  " pci=" + fabric.pci_bus_id +
                                  " numa=" + std::to_string(fabric.numa_node) +
                                  " node_id=" + std::to_string(cfg.locality.node_id) +
                                  " domain_id=" + std::to_string(cfg.locality.domain_id) +
                                  " clique_id=" + std::to_string(cfg.locality.clique_id) +
                                  " hcas=" + std::to_string(fabric.rdma_hcas.size()));
            if (fabric.translated_iommu_no_pt) {
                ninfer::log::warn("fabric",
                                  "kernel cmdline has translated IOMMU without iommu=pt; "
                                  "do not disable upstream PCIe ACS on this host");
            }
        }

        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        // Shared atomic offload busy signal wired from L1 LocalOffloadMoeBackend -> L4 HostTransferPacer.
        std::atomic<bool> host_offload_busy{false};
        if (dcfg.rank0_options.memory.offload_moe_requested()) {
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
            auto single_opts          = dcfg.rank0_options;
            single_opts.artifact_path = node0_artifact;
            if (dcfg.deployment.has_value()) {
                for (const auto& n : dcfg.deployment->nodes) {
                    if (n.is_local || n.node_id == 0U) {
                        for (const auto& [k, v] : n.effective_env()) {
                            ::setenv(k.c_str(), v.c_str(), 1);
                        }
                        break;
                    }
                }
            }
            single_instance = ninfer::runtime::load_model_instance(single_opts);
            if (single_opts.enable_warmup) {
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
            exec_backend = &single_instance->execution_backend();
            local_inst   = single_instance.get();
        }

        const auto& desc = local_inst->descriptor();
        cfg.engine       = ninfer::runtime::build_engine_config(desc, eng_overrides);
        if (dcfg.rank0_options.enable_vision) {
            cfg.multimodal_hook = ninfer::runtime::build_multimodal_hook(*local_inst);
        }
        ninfer::runtime::populate_serving_frontend_bootstrap(desc, cfg);
        auto fe =
            ninfer::runtime::build_text_frontend(desc, cfg.model_id, launch.family_override, fe_opts);
        auto grammar = ninfer::runtime::build_grammar_compiler(desc);

        ninfer::serve::ServingRuntime server(cfg, *exec_backend, std::move(fe), grammar.get());
        server.start();
        ninfer::log::info("ninfer-serve",
                          "listening on " + cfg.http.bind_host + ":" +
                              std::to_string(server.port()) + " (arch=" + desc.architecture +
                              ", model=" + cfg.model_id + ", world=" +
                              std::to_string(topo.world_size()) + ", zone3=" +
                              std::to_string(desc.zone3_device_bytes >> 20) + "MiB, kv_peak=" +
                              std::to_string(desc.kv_capacity_tokens_peak) + ", max_ctx=" +
                              std::to_string(desc.effective_max_context_tokens) + ", graph=" +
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
