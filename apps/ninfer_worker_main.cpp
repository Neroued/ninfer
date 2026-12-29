#include "ninfer/core/log.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/execution_driver.h"
#include "ninfer/distributed/media_transfer.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/distributed/mux_control_transport.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/net/http.h"
#include "ninfer/version.h"
#include "common/runtime_assembly.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
void on_sig(int) { g_stop.store(true, std::memory_order_release); }

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-worker --mode <rank-worker|node-proxy|shm-echo> [options]\n"
                 "  --mode rank-worker        Attach to NINFER_SHM_SOCK_FD, load shard, run loop\n"
                 "  --mode node-proxy         Run NodeProxy mux server fanning out to local workers\n"
                 "  --mode shm-echo           Pure-CPU echo worker (explicit test mode only)\n"
                 "  --node-id <id>            Node ID for node-proxy mode\n"
                 "  --bind <ip>               Bind host for node-proxy mux server (default: 0.0.0.0)\n"
                 "  --port <port>             Bind port for node-proxy mux server (0=ephemeral, default: 29501)\n"
                 "  --advertise-host <ip>     Optional IP advertised to Leader (default: auto TCP peer IP)\n"
                 "  --ranks <r0,r1,...>       Optional explicit ranks (omit to fetch from Leader via Bootstrap)\n"
                 "  --devices <d0,...>        Optional local GPU device IDs override\n"
                 "  --rank <R>                Global rank index for rank-worker mode\n"
                 "  --self-bin <path>         Worker executable path (default: argv[0])\n"
                 "  --bootstrap-host <h>      Leader bootstrap host/IP\n"
                 "  --bootstrap-port <p>      Leader bootstrap port (default: 29500)\n"
                 "  --connect-timeout-ms <ms> Bootstrap connect timeout (default: 120000)\n"
                 "  --fetch-spec <0|1>        Fetch authoritative WorkerRuntimeSpec from Leader\n"
                 "  --artifact <path>         Optional node-local .ninfer path override\n"
                 "  --ngram-artifact <path>   Optional node-local companion n-gram .ninfer override\n"
                 "  --echo-test               Spawn shm-echo workers under node-proxy (pure-CPU tests)\n"
                 "  --log-level <lvl>         trace|debug|info|warn|error\n"
                 "  --version, -V             Show build version and exit\n");
    std::fputs(ninfer::runtime::kEplbHelp, stdout);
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

int run_shm_echo() {
    auto fds = ninfer::distributed::recv_inherited_shm_fds(5000);
    ninfer::engine::ShmControlWorker worker(fds);
    while (!g_stop.load(std::memory_order_acquire) && worker.leader_alive()) {
        if (auto msg = worker.wait_broadcast(50)) {
            if (msg->step_seq == UINT64_MAX) {
                worker.send_ack(msg->step_seq, 0);
                break;
            }
            worker.send_ack(msg->step_seq, 0, msg->rank_delta);
        }
    }
    return 0;
}

int run_rank_worker(ninfer::model::ModelLoadOptions opts, const std::string& bootstrap_host,
                    std::uint16_t bootstrap_port, int connect_timeout_ms, bool fetch_spec,
                    const std::string& cli_artifact_override,
                    const std::string& cli_ngram_artifact_override) {
    auto fds = ninfer::distributed::recv_inherited_shm_fds(10000);
    ninfer::engine::ShmControlWorker shm_worker(fds);
    ninfer::distributed::BootstrapClient client;
    try {
        std::uint16_t media_port = 0;
        if (fetch_spec || opts.artifact_path.empty()) {
            const auto rank_id = opts.rank;
            const auto dev_id  = opts.device_id;
            const auto fetched = ninfer::distributed::BootstrapClient::fetch_runtime_spec(
                bootstrap_host, bootstrap_port, rank_id, connect_timeout_ms);
            const auto spec =
                ninfer::distributed::decode_worker_runtime_spec(fetched.runtime_spec_blob);
            if (!spec.log_level.empty()) {
                ninfer::log::set_level(ninfer::log::parse_level(spec.log_level));
            }
            media_port     = spec.media_port;
            opts           = spec.model_options;
            opts.rank      = rank_id;
            opts.device_id = dev_id;
            if (!cli_artifact_override.empty()) {
                opts.artifact_path = cli_artifact_override;
            } else if (!fetched.artifact_override.empty()) {
                opts.artifact_path = fetched.artifact_override;
            }
            if (!cli_ngram_artifact_override.empty()) {
                opts.ngram_artifact_path = cli_ngram_artifact_override;
            } else if (!fetched.ngram_artifact_override.empty()) {
                opts.ngram_artifact_path = fetched.ngram_artifact_override;
            }
        }
        if (opts.artifact_path.empty()) {
            throw std::invalid_argument("rank-worker requires --artifact <path> or --fetch-spec 1");
        }
        ninfer::runtime::register_builtin_models();
        ninfer::runtime::normalize_model_parallel_config(opts.artifact_path, opts.parallel);
        const auto topo = ninfer::model::build_topology(opts.parallel);
        if (opts.rank == 0U || opts.rank >= topo.world_size()) {
            throw std::invalid_argument("rank-worker invalid rank " + std::to_string(opts.rank) +
                                        " for world_size=" + std::to_string(topo.world_size()));
        }
        const std::uint64_t digest = topo.digest.lo ^ topo.digest.hi;
        ninfer::log::info("ninfer-worker",
                          "rank " + std::to_string(opts.rank) + "/" +
                              std::to_string(topo.world_size()) + " device=" +
                              std::to_string(opts.device_id) + " connecting bootstrap=" +
                              bootstrap_host + ":" + std::to_string(bootstrap_port));

        client.connect(bootstrap_host, bootstrap_port, opts.rank, digest, connect_timeout_ms);
        opts.endpoint_exchange = [&](std::uint32_t gid, std::uint32_t gsz, std::uint32_t lrk,
                                     std::span<const std::byte> ep, int tms) {
            return client.exchange_group_endpoints(
                gid, gsz, lrk, ep, std::max(tms, connect_timeout_ms));
        };

        const auto load_start = std::chrono::steady_clock::now();
        auto instance = ninfer::runtime::load_model_instance(opts);
        const double load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start)
                .count();
        ninfer::model::ModelWarmupReport wrep;
        if (opts.enable_warmup) {
            client.barrier(0x5741524DU, std::max(connect_timeout_ms, 120000));
            wrep = instance->warmup(ninfer::model::ModelWarmupOptions{.enabled = true});
            ninfer::log::info("ninfer-worker",
                              "rank " + std::to_string(opts.rank) + " warmup completed in " +
                                  std::to_string(static_cast<std::int64_t>(wrep.total_ms)) +
                                  " ms (prefill=" +
                                  std::to_string(static_cast<std::int64_t>(wrep.prefill_ms)) +
                                  " ms, graphs=" + std::to_string(wrep.graphs_captured) + "/" +
                                  std::to_string(static_cast<std::int64_t>(wrep.decode_graph_ms)) +
                                  " ms, vision=" +
                                  std::to_string(static_cast<std::int64_t>(wrep.vision_ms)) +
                                  " ms)");
        }
#ifdef NINFER_HAS_DEVICE
        const auto& fabric = ninfer::probe_device_fabric(opts.device_id);
        const auto env     = ninfer::query_device_environment(opts.device_id);
#else
        const ninfer::DeviceFabricInfo fabric{};
        ninfer::DeviceEnvironmentInfo env{};
        env.device_id = opts.device_id;
#endif
        const auto inventory = ninfer::runtime::build_rank_inventory(
            opts.rank, topo, fabric, env, instance->descriptor(), opts.comm_backend, load_ms, wrep);
        (void)ninfer::distributed::exchange_rank_inventory(client, topo.world_size(), inventory,
                                                           connect_timeout_ms);
        ninfer::log::info("ninfer-worker",
                          "rank " + std::to_string(opts.rank) + " loaded " +
                              instance->descriptor().architecture + " and entering control loop");

        std::unique_ptr<ninfer::distributed::MediaTransferClient> media;
        const auto& rank = topo.rank(opts.rank);
        const auto& desc = instance->descriptor();
        if (desc.vision_enabled && rank.dp.rank && !rank.pp.rank && !rank.tp.rank && !rank.pcp.rank) {
            auto* processor = instance->multimodal_preprocessor();
            if (!processor || !media_port)
                throw std::runtime_error("Missing distributed vision producer binding");
            media = std::make_unique<ninfer::distributed::MediaTransferClient>(
                bootstrap_host, media_port, rank.dp.rank, *processor,
                desc.remote_snapshot_budget, connect_timeout_ms);
        }
        const int rc = ninfer::distributed::run_rank_worker_loop(
            shm_worker, instance->execution_backend(), g_stop, &instance->descriptor());
        media.reset();
        instance.reset();
        client.close();
        return rc;
    } catch (const std::exception& ex) {
        ninfer::log::error("ninfer-worker",
                           "rank " + std::to_string(opts.rank) + " fatal: " + ex.what());
        try {
            ninfer::distributed::send_worker_startup_error(shm_worker, ex.what());
        } catch (...) {}
        client.send_abort();
        client.close();
        return 1;
    }
}

int run_node_proxy(std::uint32_t node_id, const std::string& bind_host, std::uint16_t port,
                   const std::string& advertise_host, std::vector<std::uint32_t> global_ranks,
                   std::vector<std::uint32_t> devices, const std::string& self_bin, bool echo_test,
                   ninfer::model::ModelLoadOptions model_opts,
                   const std::string& cli_artifact_override,
                   const std::string& cli_ngram_artifact_override,
                   const std::string& bootstrap_host, std::uint16_t bootstrap_port,
                   int connect_timeout_ms) {
    // Bind Mux HttpServer first so port=0 (ephemeral) resolves before Bootstrap registration.
    ninfer::net::HttpServerConfig hcfg{};
    hcfg.bind_host  = bind_host;
    hcfg.port       = port;
    hcfg.io_threads = 1;

    std::mutex sess_mu;
    ninfer::engine::NodeProxy* active_proxy = nullptr;
    std::vector<std::shared_ptr<ninfer::net::MuxSession>> pending_sessions;
    std::vector<std::shared_ptr<ninfer::net::MuxSession>> sessions;
    bool leader_ever_connected = false;

    ninfer::net::HttpServer srv(
        hcfg,
        [](ninfer::net::HttpRequest, std::shared_ptr<ninfer::net::ResponseStream> s) {
            s->send_response(ninfer::net::HttpResponse{404, "text/plain", {}, "not found"});
        },
        [&](std::shared_ptr<ninfer::net::MuxSession> sess) {
            std::lock_guard<std::mutex> lk(sess_mu);
            leader_ever_connected = true;
            sessions.push_back(sess);
            if (active_proxy != nullptr) {
                ninfer::distributed::MuxRemoteControlTransport::bind_proxy_session(*active_proxy,
                                                                           std::move(sess));
            } else {
                pending_sessions.push_back(std::move(sess));
            }
        });
    srv.start();
    const std::uint16_t actual_mux_port = srv.port();

    std::string effective_artifact       = cli_artifact_override;
    std::string effective_ngram_artifact = cli_ngram_artifact_override;
    bool use_fetch_spec                  = false;

    // Authoritative Bootstrap registration (used by SSH Mode B and external K8s/Slurm Mode C).
    if (!echo_test && global_ranks.empty()) {
        ninfer::distributed::NodeProxyRegistration reg{};
        reg.node_id            = node_id;
        reg.advertise_host     = advertise_host;
        reg.mux_port           = actual_mux_port;
        reg.local_device_count = static_cast<std::uint32_t>(devices.size());
        const auto welcome     = ninfer::distributed::BootstrapClient::register_node_proxy(
            bootstrap_host, bootstrap_port, reg, connect_timeout_ms);
        if (welcome.global_ranks.empty()) {
            srv.stop();
            throw std::runtime_error("node-proxy received empty rank assignment from Leader");
        }
        global_ranks = welcome.global_ranks;
        if (devices.empty()) { devices = welcome.device_ids; }
        if (effective_artifact.empty()) { effective_artifact = welcome.artifact_override; }
        if (effective_ngram_artifact.empty()) {
            effective_ngram_artifact = welcome.ngram_artifact_override;
        }
        if (!welcome.runtime_spec_blob.empty()) {
            const auto spec =
                ninfer::distributed::decode_worker_runtime_spec(welcome.runtime_spec_blob);
            if (!spec.log_level.empty()) {
                ninfer::log::set_level(ninfer::log::parse_level(spec.log_level));
            }
            model_opts     = spec.model_options;
            use_fetch_spec = true;
        }
    }

    if (global_ranks.empty()) {
        srv.stop();
        throw std::invalid_argument("node-proxy requires --ranks or --bootstrap-host registration");
    }
    if (!echo_test && !use_fetch_spec && model_opts.artifact_path.empty()) {
        srv.stop();
        throw std::invalid_argument(
            "node-proxy requires --artifact <path> (or Bootstrap WorkerRuntimeSpec / --echo-test)");
    }

    const std::uint32_t max_w = std::max<std::uint32_t>(1U, model_opts.draft_tokens + 1U);
    const std::uint32_t resolved_vtp = model_opts.parallel.resolved_vocab_tp();
    const std::uint32_t eff_vtp_div =
        (model_opts.parallel.dp_size <= 1U && resolved_vtp > 1U) ? resolved_vtp : 1U;
    const ninfer::engine::ShmControlConfig scfg =
        echo_test
            ? ninfer::engine::ShmControlConfig{.rank_count =
                                                   static_cast<std::uint32_t>(global_ranks.size())}
            : ninfer::engine::recommended_shm_control_config(
                  static_cast<std::uint32_t>(global_ranks.size()),
                  std::max<std::uint32_t>(1U, model_opts.max_batch_size), max_w, 262144U,
                  eff_vtp_div);
    ninfer::engine::ShmControlBus local_shm(scfg);
    ninfer::distributed::ProcessLauncher launcher;

    const auto legacy_model_args =
        (echo_test || use_fetch_spec)
            ? std::vector<std::string>{}
            : ninfer::distributed::build_worker_model_args(model_opts, bootstrap_host,
                                                           bootstrap_port, connect_timeout_ms);

    for (std::uint32_t local_idx = 0; local_idx < global_ranks.size(); ++local_idx) {
        auto fds = local_shm.take_worker_fds(local_idx);
        std::vector<std::string> argv;
        if (echo_test) {
            argv = {self_bin, "--mode", "shm-echo"};
        } else {
            const std::uint32_t dev =
                (local_idx < devices.size()) ? devices[local_idx] : local_idx;
            argv = {self_bin,
                    "--mode",
                    "rank-worker",
                    "--rank",
                    std::to_string(global_ranks[local_idx]),
                    "--device",
                    std::to_string(dev)};
            if (use_fetch_spec) {
                argv.emplace_back("--bootstrap-host");
                argv.push_back(bootstrap_host);
                argv.emplace_back("--bootstrap-port");
                argv.push_back(std::to_string(bootstrap_port));
                argv.emplace_back("--connect-timeout-ms");
                argv.push_back(std::to_string(connect_timeout_ms));
                argv.emplace_back("--fetch-spec");
                argv.emplace_back("1");
                if (!effective_artifact.empty()) {
                    argv.emplace_back("--artifact");
                    argv.push_back(effective_artifact);
                }
                if (!effective_ngram_artifact.empty()) {
                    argv.emplace_back("--ngram-artifact");
                    argv.push_back(effective_ngram_artifact);
                }
            } else {
                argv.insert(argv.end(), legacy_model_args.begin(), legacy_model_args.end());
            }
        }
        launcher.launch_local_worker(global_ranks[local_idx], fds, argv);
    }

    ninfer::engine::NodeProxy proxy(node_id, global_ranks, local_shm);
    {
        std::lock_guard<std::mutex> lk(sess_mu);
        active_proxy = &proxy;
        for (auto& s : pending_sessions) {
            ninfer::distributed::MuxRemoteControlTransport::bind_proxy_session(proxy, std::move(s));
        }
        pending_sessions.clear();
    }

    std::cout << "NODE_PROXY_READY node_id=" << node_id << " port=" << actual_mux_port
              << " workers=" << launcher.active_count()
              << " mode=" << (echo_test ? "echo-test" : "rank-worker") << "\n";
    std::cout.flush();

    while (!g_stop.load(std::memory_order_acquire)) {
        const auto dead = launcher.poll_exited();
        bool leader_lost = false;
        {
            std::lock_guard<std::mutex> lk(sess_mu);
            if (leader_ever_connected && !sessions.empty()) {
                const bool any_alive = std::any_of(sessions.begin(), sessions.end(),
                                                   [](const auto& s) { return s && s->alive(); });
                if (!any_alive) { leader_lost = true; }
            }
        }
        if (!dead.empty() || !proxy.all_local_peers_alive() || leader_lost) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            {
                std::lock_guard<std::mutex> lk(sess_mu);
                active_proxy = nullptr;
                for (auto& s : sessions) {
                    if (s) { s->close(); }
                }
            }
            launcher.teardown_all(2000);
            srv.stop();
            return leader_lost ? 0 : 2;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }

    {
        std::lock_guard<std::mutex> lk(sess_mu);
        active_proxy = nullptr;
    }
    launcher.teardown_all(2000);
    srv.stop();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    std::string mode             = "rank-worker";
    std::uint32_t node_id        = 1;
    std::string bind_host        = "0.0.0.0";
    std::string advertise_host;
    std::uint16_t port           = 29501;
    std::string self_bin         = (argc > 0 && argv[0] != nullptr) ? argv[0] : "ninfer-worker";
    std::string bootstrap_host   = "127.0.0.1";
    std::uint16_t bootstrap_port = 29500;
    int connect_timeout_ms       = 120000;
    bool echo_test               = false;
    bool fetch_spec              = false;
    std::string log_level        = "info";
    std::string cli_artifact;
    std::string cli_ngram_artifact;
    std::vector<std::uint32_t> ranks;
    std::vector<std::uint32_t> devices;
    ninfer::model::ModelLoadOptions model_opts{};

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view a = argv[i];
            if (a == "--help" || a == "-h") {
                print_usage();
                return 0;
            }
            if (a == "--version" || a == "-V") {
                const auto line = ninfer::format_version_line("ninfer-worker");
                std::fprintf(stdout, "%s\n", line.c_str());
                return 0;
            }
            if (a == "--artifact" && i + 1 < argc) { cli_artifact = argv[i + 1]; }
            if (a == "--ngram-artifact" && i + 1 < argc) { cli_ngram_artifact = argv[i + 1]; }
            if (ninfer::runtime::parse_model_load_cli_arg(i, argc, argv, model_opts)) { continue; }
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing arg for " + std::string(a));
                }
                return argv[++i];
            };
            if (a == "--mode") {
                mode = next();
            } else if (a == "--draft-expert-policy") {
                const auto policy = next();
                using enum ninfer::model::DraftExpertPolicy;
                if (policy == "replicated-across-domain")
                    model_opts.parallel.draft_expert_policy = ReplicatedAcrossDomain;
                else if (policy == "co-located-with-last-stage")
                    model_opts.parallel.draft_expert_policy = CoLocatedWithLastStage;
                else
                    throw std::invalid_argument("unknown draft expert policy: " + policy);
            } else if (a == "--node-id") {
                node_id = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (a == "--bind") {
                bind_host = next();
            } else if (a == "--advertise-host") {
                advertise_host = next();
            } else if (a == "--port") {
                port = static_cast<std::uint16_t>(std::stoul(next()));
            } else if (a == "--self-bin") {
                self_bin = next();
            } else if (a == "--ranks") {
                ranks = parse_u32_csv(next());
            } else if (a == "--devices") {
                devices = parse_u32_csv(next());
            } else if (a == "--rank") {
                model_opts.rank = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (a == "--model") {
                model_opts.model_id = next();
            } else if (a == "--bootstrap-host") {
                bootstrap_host = next();
            } else if (a == "--bootstrap-port") {
                bootstrap_port = static_cast<std::uint16_t>(std::stoul(next()));
            } else if (a == "--connect-timeout-ms") {
                connect_timeout_ms = std::stoi(next());
            } else if (a == "--fetch-spec") {
                fetch_spec = ninfer::runtime::parse_bool_flag(a, next());
            } else if (a == "--echo-test") {
                echo_test = true;
            } else if (a == "--log-level") {
                log_level = next();
            } else {
                throw std::invalid_argument("unknown argument: " + std::string(a));
            }
        }

        ninfer::log::set_level(ninfer::log::parse_level(log_level));

        if (mode == "shm-echo") { return run_shm_echo(); }
        if (mode == "rank-worker") {
            return run_rank_worker(std::move(model_opts), bootstrap_host, bootstrap_port,
                                   connect_timeout_ms, fetch_spec, cli_artifact,
                                   cli_ngram_artifact);
        }
        if (mode == "node-proxy") {
            return run_node_proxy(node_id, bind_host, port, advertise_host, std::move(ranks),
                                  std::move(devices), self_bin, echo_test, std::move(model_opts),
                                  cli_artifact, cli_ngram_artifact, bootstrap_host, bootstrap_port,
                                  connect_timeout_ms);
        }
        std::cerr << "Unknown --mode: " << mode << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "ninfer-worker error: " << e.what() << "\n";
        return 1;
    }
}
