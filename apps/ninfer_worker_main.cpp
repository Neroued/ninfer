#include "ninfer/core/log.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/execution_driver.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/distributed/mux_control_transport.h"
#include "ninfer/net/http.h"
#include "common/runtime_assembly.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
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
                 "  --mode rank-worker   Attach to NINFER_SHM_SOCK_FD, load model shard, run loop\n"
                 "  --mode node-proxy    Run NodeProxy mux server fanning out to local rank-workers\n"
                 "  --mode shm-echo      Pure-CPU echo worker (explicit test mode only)\n"
                 "  --node-id <id>       Node ID for node-proxy mode\n"
                 "  --bind <ip>          Bind host for node-proxy mux server (default: 0.0.0.0)\n"
                 "  --port <port>        Bind port for node-proxy mux server (default: 29501)\n"
                 "  --ranks <r0,r1,...>  Comma-separated global ranks managed by this node-proxy\n"
                 "  --devices <d0,...>   Optional local GPU device IDs matching --ranks\n"
                 "  --rank <R>           Global rank index for rank-worker mode\n"
                 "  --self-bin <path>    Worker executable path (default: argv[0])\n"
                 "  --bootstrap-host <s> Leader bootstrap host IP\n"
                 "  --bootstrap-port <p> Leader bootstrap port (default: 29500)\n"
                 "  --connect-timeout-ms <ms> Bootstrap connect timeout (default: 120000)\n"
                 "  --echo-test          Spawn shm-echo workers under node-proxy (pure-CPU tests)\n"
                 "  --log-level <lvl>    trace|debug|info|warn|error\n");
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
                    std::uint16_t bootstrap_port, int connect_timeout_ms) {
    auto fds = ninfer::distributed::recv_inherited_shm_fds(10000);
    ninfer::engine::ShmControlWorker shm_worker(fds);
    ninfer::distributed::BootstrapClient client;
    try {
        if (opts.artifact_path.empty()) {
            throw std::invalid_argument("rank-worker requires --artifact <path>");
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
        return client.exchange_group_endpoints(gid, gsz, lrk, ep, tms);
    };

        auto instance = ninfer::runtime::load_model_instance(opts);
        if (opts.enable_warmup) {
            client.barrier(0x5741524DU, std::max(connect_timeout_ms, 120000));
            const auto wrep =
                instance->warmup(ninfer::model::ModelWarmupOptions{.enabled = true});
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
        ninfer::log::info("ninfer-worker",
                          "rank " + std::to_string(opts.rank) + " loaded " +
                              instance->descriptor().architecture + " and entering control loop");

        const int rc = ninfer::distributed::run_rank_worker_loop(
            shm_worker, instance->execution_backend(), g_stop, &instance->descriptor());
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
                   const std::vector<std::uint32_t>& global_ranks,
                   const std::vector<std::uint32_t>& devices, const std::string& self_bin,
                   bool echo_test, const ninfer::model::ModelLoadOptions& model_opts,
                   const std::string& bootstrap_host, std::uint16_t bootstrap_port,
                   int connect_timeout_ms) {
    if (global_ranks.empty()) {
        throw std::invalid_argument("node-proxy requires non-empty --ranks");
    }
    if (!echo_test && model_opts.artifact_path.empty()) {
        throw std::invalid_argument(
            "node-proxy requires --artifact <path> (or explicit --echo-test for pure-CPU tests)");
    }

    const std::uint32_t max_w = std::max<std::uint32_t>(1U, model_opts.draft_tokens + 1U);
    const std::uint32_t eff_vtp_div =
        (model_opts.parallel.dp_size <= 1U && model_opts.parallel.vocab_tp_size > 1U)
            ? model_opts.parallel.vocab_tp_size
            : 1U;
    const ninfer::engine::ShmControlConfig scfg =
        echo_test
            ? ninfer::engine::ShmControlConfig{.rank_count = static_cast<std::uint32_t>(global_ranks.size())}
            : ninfer::engine::recommended_shm_control_config(
                  static_cast<std::uint32_t>(global_ranks.size()),
                  std::max<std::uint32_t>(1U, model_opts.max_batch_size), max_w, 262144U,
                  eff_vtp_div);
    ninfer::engine::ShmControlBus local_shm(scfg);
    ninfer::distributed::ProcessLauncher launcher;

    const auto model_args =
        echo_test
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
            argv.insert(argv.end(), model_args.begin(), model_args.end());
        }
        launcher.launch_local_worker(global_ranks[local_idx], fds, argv);
    }

    ninfer::engine::NodeProxy proxy(node_id, global_ranks, local_shm);
    ninfer::net::HttpServerConfig hcfg{};
    hcfg.bind_host  = bind_host;
    hcfg.port       = port;
    hcfg.io_threads = 1;

    std::mutex sess_mu;
    std::vector<std::shared_ptr<ninfer::net::MuxSession>> sessions;
    ninfer::net::HttpServer srv(
        hcfg,
        [](ninfer::net::HttpRequest, std::shared_ptr<ninfer::net::ResponseStream> s) {
            s->send_response(ninfer::net::HttpResponse{404, "text/plain", {}, "not found"});
        },
        [&](std::shared_ptr<ninfer::net::MuxSession> sess) {
            ninfer::net::MuxRemoteControlTransport::bind_proxy_session(proxy, sess);
            std::lock_guard<std::mutex> lk(sess_mu);
            sessions.push_back(std::move(sess));
        });
    srv.start();
    std::cout << "NODE_PROXY_READY node_id=" << node_id << " port=" << srv.port()
              << " workers=" << launcher.active_count()
              << " mode=" << (echo_test ? "echo-test" : "rank-worker") << "\n";
    std::cout.flush();

    while (!g_stop.load(std::memory_order_acquire)) {
        const auto dead = launcher.poll_exited();
        if (!dead.empty() || !proxy.all_local_peers_alive()) {
            // Brief flush window so ProxyRelay can deliver any final WorkerError ACK to Leader.
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            {
                std::lock_guard<std::mutex> lk(sess_mu);
                for (auto& s : sessions) {
                    if (s) { s->close(); }
                }
            }
            launcher.teardown_all(2000);
            srv.stop();
            return 2;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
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

    std::string mode           = "rank-worker";
    std::uint32_t node_id      = 1;
    std::string bind_host      = "0.0.0.0";
    std::uint16_t port         = 29501;
    std::string self_bin       = (argc > 0 && argv[0] != nullptr) ? argv[0] : "ninfer-worker";
    std::string bootstrap_host = "127.0.0.1";
    std::uint16_t bootstrap_port = 29500;
    int connect_timeout_ms     = 120000;
    bool echo_test             = false;
    std::string log_level      = "info";
    std::vector<std::uint32_t> ranks;
    std::vector<std::uint32_t> devices;
    ninfer::model::ModelLoadOptions model_opts{};
    model_opts.max_batch_size = 16;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view a = argv[i];
            if (a == "--help" || a == "-h") {
                print_usage();
                return 0;
            }
            if (ninfer::runtime::parse_model_load_cli_arg(i, argc, argv, model_opts)) { continue; }
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing arg for " + std::string(a));
                }
                return argv[++i];
            };
            if (a == "--mode") {
                mode = next();
            } else if (a == "--node-id") {
                node_id = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (a == "--bind") {
                bind_host = next();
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
                                   connect_timeout_ms);
        }
        if (mode == "node-proxy") {
            return run_node_proxy(node_id, bind_host, port, ranks, devices, self_bin, echo_test,
                                  model_opts, bootstrap_host, bootstrap_port, connect_timeout_ms);
        }
        std::cerr << "Unknown --mode: " << mode << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "ninfer-worker error: " << e.what() << "\n";
        return 1;
    }
}
