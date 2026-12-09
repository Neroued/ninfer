#include "ninfer/core/log.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/engine/mux_control_transport.h"
#include "ninfer/net/http.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
void on_sig(int) { g_stop.store(true, std::memory_order_release); }

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-worker --mode <shm-worker|node-proxy> [options]\n"
                 "  --mode shm-worker    Attach to inherited NINFER_SHM_SOCK_FD and execute control loop\n"
                 "  --mode node-proxy    Run remote NodeProxy mux server fanning out to local SHM workers\n"
                 "  --node-id <id>       Node ID for node-proxy mode\n"
                 "  --bind <ip>          Bind host for node-proxy mux server (default: 0.0.0.0)\n"
                 "  --port <port>        Bind port for node-proxy mux server\n"
                 "  --ranks <r0,r1,...>  Comma-separated global ranks managed by this node-proxy\n"
                 "  --self-bin <path>    Worker executable path (default: argv[0])\n");
}

int run_shm_worker() {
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

int run_node_proxy(std::uint32_t node_id, const std::string& bind_host, std::uint16_t port,
                   const std::vector<std::uint32_t>& global_ranks, const std::string& self_bin) {
    if (global_ranks.empty()) {
        throw std::invalid_argument("node-proxy requires non-empty --ranks");
    }
    ninfer::engine::ShmControlConfig scfg{};
    scfg.rank_count = static_cast<std::uint32_t>(global_ranks.size());
    ninfer::engine::ShmControlBus local_shm(scfg);
    ninfer::distributed::ProcessLauncher launcher;

    for (std::uint32_t local_idx = 0; local_idx < global_ranks.size(); ++local_idx) {
        auto fds = local_shm.take_worker_fds(local_idx);
        launcher.launch_local_worker(global_ranks[local_idx], fds, {self_bin, "--mode", "shm-worker"});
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
              << " workers=" << launcher.active_count() << "\n";
    std::cout.flush();

    while (!g_stop.load(std::memory_order_acquire)) {
        const auto dead = launcher.poll_exited();
        if (!dead.empty() || !proxy.all_local_peers_alive()) {
            // Instant failure-domain propagation: close mux sessions & tear down local sibling workers!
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

    std::string mode       = "shm-worker";
    std::uint32_t node_id  = 1;
    std::string bind_host  = "0.0.0.0";
    std::uint16_t port     = 29501;
    std::string self_bin   = (argc > 0 && argv[0] != nullptr) ? argv[0] : "ninfer-worker";
    std::vector<std::uint32_t> ranks;

    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto next          = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument("missing arg for " + std::string(a)); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--mode") { mode = next(); }
        else if (a == "--node-id") { node_id = static_cast<std::uint32_t>(std::stoul(next())); }
        else if (a == "--bind") { bind_host = next(); }
        else if (a == "--port") { port = static_cast<std::uint16_t>(std::stoul(next())); }
        else if (a == "--self-bin") { self_bin = next(); }
        else if (a == "--ranks") {
            std::string s = next();
            std::size_t p = 0;
            while (p < s.size()) {
                auto c = s.find(',', p);
                if (c == std::string::npos) { c = s.size(); }
                ranks.push_back(static_cast<std::uint32_t>(std::stoul(s.substr(p, c - p))));
                p = c + 1;
            }
        }
    }

    try {
        if (mode == "shm-worker") { return run_shm_worker(); }
        if (mode == "node-proxy") { return run_node_proxy(node_id, bind_host, port, ranks, self_bin); }
        std::cerr << "Unknown --mode: " << mode << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "ninfer-worker error: " << e.what() << "\n";
        return 1;
    }
}
