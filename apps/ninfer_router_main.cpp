#include "ninfer/core/config.h"
#include "ninfer/core/log.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/serve/router_server.h"

#include <array>
#include <csignal>
#include <cstdio>
#include <cstdlib>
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

// Parses --worker id=host:port:role (role defaults to unified).
ninfer::router::DiscoveredEndpoint parse_worker_cli(std::string_view spec,
                                                    const std::string& default_model) {
    ninfer::router::DiscoveredEndpoint ep;
    ep.model_id = default_model;
    const auto eq = spec.find('=');
    if (eq == std::string_view::npos || eq == 0) {
        throw std::invalid_argument("expected --worker id=host:port[:role]");
    }
    ep.instance_id     = std::string(spec.substr(0, eq));
    const auto rest    = spec.substr(eq + 1);
    const auto colon1  = rest.find(':');
    if (colon1 == std::string_view::npos) {
        throw std::invalid_argument("missing port in --worker spec");
    }
    ep.host           = std::string(rest.substr(0, colon1));
    const auto after1 = rest.substr(colon1 + 1);
    const auto colon2 = after1.find(':');
    if (colon2 == std::string_view::npos) {
        ep.port = static_cast<std::uint16_t>(std::atoi(std::string(after1).c_str()));
        ep.role = ninfer::ServingRole::Unified;
    } else {
        ep.port = static_cast<std::uint16_t>(std::atoi(std::string(after1.substr(0, colon2)).c_str()));
        ep.role = parse_role(after1.substr(colon2 + 1));
    }
    return ep;
}

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-router [options]\n"
                 "  --config <path>                Load TOML configuration (supports [[workers]])\n"
                 "  --host <addr>                  HTTP bind host (default: 0.0.0.0)\n"
                 "  --port <port>                  HTTP bind port (default: 8080)\n"
                 "  --model <id>                   Served model identifier\n"
                 "  --family <name>                Frontend family: qwen | generic (default: qwen)\n"
                 "  --worker id=host:port[:role]   Register worker endpoint (repeatable)\n"
                 "  --prefill-timeout-ms <ms>      Prefill phase timeout (default: 300000)\n"
                 "  --import-timeout-ms <ms>       Decode PD import timeout (default: 60000)\n"
                 "  --inter-token-timeout-ms <ms>  Decode inter-token idle timeout (default: 30000)\n"
                 "  --reconnect-base-ms <ms>       Worker reconnect initial backoff (default: 500)\n"
                 "  --reconnect-max-ms <ms>        Worker reconnect max backoff (default: 5000)\n"
                 "  --mux-conns <n>                Mux TCP connections per worker (default: 2)\n"
                 "  --standby                      Start in Standby HA role\n"
                 "  --log-level <lvl>              trace | debug | info | warn | error\n"
                 "  --log-format <fmt>             pretty | json (default: pretty)\n"
                 "  --dry-run                      Validate config and print summary\n"
                 "  --help                         Show this help message\n");
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    ninfer::router_service::RouterServerConfig cfg;
    cfg.http.bind_host = "0.0.0.0";
    cfg.http.port      = 8080;
    std::string family = "qwen";
    std::string config_path;
    std::string log_level  = "info";
    std::string log_format = "pretty";
    bool dry_run           = false;
    std::vector<ninfer::router::DiscoveredEndpoint> workers;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--config" && i + 1 < argc) config_path = argv[++i];
    }

    try {
        if (!config_path.empty()) {
            const auto root = ninfer::config::ConfigNode::load_file(config_path);
            constexpr std::array<std::string_view, 16> kAllowedRoot = {
                "log_level",
                "log_format",
                "family",
                "model_id",
                "frontend_threads",
                "mux_connections_per_peer",
                "upstream_timeout_ms",
                "prefill_timeout_ms",
                "import_timeout_ms",
                "inter_token_timeout_ms",
                "reconnect_base_ms",
                "reconnect_max_ms",
                "standby",
                "http",
                "server",
                "workers",
            };
            root.reject_unknown_keys(kAllowedRoot);
            log_level            = root.string_or("log_level", log_level);
            log_format           = root.string_or("log_format", log_format);
            family               = root.string_or("family", family);
            cfg.model_id         = root.string_or("model_id", cfg.model_id);
            cfg.frontend_threads = root.u32_or("frontend_threads", cfg.frontend_threads);
            cfg.mux_connections_per_peer =
                root.u32_or("mux_connections_per_peer", cfg.mux_connections_per_peer);
            cfg.upstream_timeout_ms =
                root.u32_or("upstream_timeout_ms", cfg.upstream_timeout_ms);
            cfg.prefill_timeout_ms =
                root.u32_or("prefill_timeout_ms", cfg.prefill_timeout_ms);
            cfg.import_timeout_ms =
                root.u32_or("import_timeout_ms", cfg.import_timeout_ms);
            cfg.inter_token_timeout_ms =
                root.u32_or("inter_token_timeout_ms", cfg.inter_token_timeout_ms);
            cfg.reconnect_base_ms =
                root.u32_or("reconnect_base_ms", cfg.reconnect_base_ms);
            cfg.reconnect_max_ms =
                root.u32_or("reconnect_max_ms", cfg.reconnect_max_ms);
            if (root.bool_or("standby", false)) {
                cfg.initial_ha_role = ninfer::router_service::RouterHaRole::Standby;
            }
            auto parse_http = [&](const ninfer::config::ConfigNode& tbl) {
                constexpr std::array<std::string_view, 4> kAllowedHttp = {
                    "host", "bind_host", "port", "io_threads"};
                tbl.reject_unknown_keys(kAllowedHttp);
                cfg.http.bind_host = tbl.string_or("host", cfg.http.bind_host);
                cfg.http.bind_host = tbl.string_or("bind_host", cfg.http.bind_host);
                cfg.http.port      = static_cast<std::uint16_t>(tbl.u32_or("port", cfg.http.port));
                cfg.http.io_threads = tbl.u32_or("io_threads", cfg.http.io_threads);
            };
            if (const auto http_tbl = root.table("http"); http_tbl.valid()) { parse_http(http_tbl); }
            if (const auto srv_tbl = root.table("server"); srv_tbl.valid()) { parse_http(srv_tbl); }
            for (const auto& w : root.array_of_tables("workers")) {
                constexpr std::array<std::string_view, 6> kAllowedWorker = {
                    "instance_id", "host", "port", "role", "model_id", "incarnation_epoch"};
                w.reject_unknown_keys(kAllowedWorker);
                ninfer::router::DiscoveredEndpoint ep;
                ep.instance_id       = w.string_or("instance_id", "");
                ep.host              = w.string_or("host", "127.0.0.1");
                ep.port              = static_cast<std::uint16_t>(w.u32_or("port", 8000));
                ep.role              = parse_role(w.string_or("role", "unified"));
                ep.model_id          = w.string_or("model_id", cfg.model_id);
                ep.incarnation_epoch = w.u64_or("incarnation_epoch", 1);
                if (!ep.instance_id.empty()) workers.push_back(std::move(ep));
            }
        }

        // CLI overrides & repeatable --worker flags (parse --model before --worker).
        std::vector<std::string_view> cli_worker_specs;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--config" && i + 1 < argc) {
                ++i;
            } else if (arg == "--host" && i + 1 < argc) {
                cfg.http.bind_host = argv[++i];
            } else if (arg == "--port" && i + 1 < argc) {
                cfg.http.port = static_cast<std::uint16_t>(std::atoi(argv[++i]));
            } else if (arg == "--model" && i + 1 < argc) {
                cfg.model_id = argv[++i];
            } else if (arg == "--family" && i + 1 < argc) {
                family = argv[++i];
            } else if (arg == "--prefill-timeout-ms" && i + 1 < argc) {
                cfg.prefill_timeout_ms = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (arg == "--import-timeout-ms" && i + 1 < argc) {
                cfg.import_timeout_ms = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (arg == "--inter-token-timeout-ms" && i + 1 < argc) {
                cfg.inter_token_timeout_ms = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (arg == "--reconnect-base-ms" && i + 1 < argc) {
                cfg.reconnect_base_ms = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (arg == "--reconnect-max-ms" && i + 1 < argc) {
                cfg.reconnect_max_ms = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (arg == "--mux-conns" && i + 1 < argc) {
                cfg.mux_connections_per_peer = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (arg == "--standby") {
                cfg.initial_ha_role = ninfer::router_service::RouterHaRole::Standby;
            } else if (arg == "--log-level" && i + 1 < argc) {
                log_level = argv[++i];
            } else if (arg == "--log-format" && i + 1 < argc) {
                log_format = argv[++i];
            } else if (arg == "--dry-run") {
                dry_run = true;
            } else if (arg == "--worker" && i + 1 < argc) {
                cli_worker_specs.push_back(argv[++i]);
            }
        }
        for (const auto spec : cli_worker_specs) {
            workers.push_back(parse_worker_cli(spec, cfg.model_id));
        }

        ninfer::log::set_level(ninfer::log::parse_level(log_level));
        ninfer::log::set_format(ninfer::log::parse_format(log_format));
        if (dry_run) {
            std::fprintf(stdout,
                         "=== Effective ninfer-router Configuration ===\n"
                         "  http:    %s:%u (io_threads=%u)\n"
                         "  model:   %s (family=%s, ha=%s, workers=%zu)\n",
                         cfg.http.bind_host.c_str(), cfg.http.port, cfg.http.io_threads,
                         cfg.model_id.c_str(), family.c_str(),
                         cfg.initial_ha_role == ninfer::router_service::RouterHaRole::Standby
                             ? "standby"
                             : "active",
                         workers.size());
            return 0;
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ninfer-router config error: %s\n", ex.what());
        return 1;
    }

    cfg.require_frontend_bootstrap = true;
    ninfer::frontend::TextFrontendConfig fcfg;
    fcfg.model_id = cfg.model_id;
    auto fe       = (family == "qwen") ? ninfer::frontend::make_qwen_text_frontend(fcfg)
                                       : ninfer::frontend::make_generic_text_frontend(fcfg);

    ninfer::router_service::RouterRuntime router(cfg, std::move(fe));
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    try {
        router.start();
        if (!workers.empty()) {
            auto prov = std::make_shared<ninfer::router::StaticDiscoveryProvider>(std::move(workers));
            router.attach_discovery(prov);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ninfer-router startup error: %s\n", ex.what());
        router.stop();
        return 1;
    }

    ninfer::log::info("router", "Ready — listening on http://" + cfg.http.bind_host + ":" +
                                    std::to_string(router.port()) +
                                    " (model=" + cfg.model_id + ", pure-CPU)");

    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ninfer::log::info("router", "Shutdown signal received; draining active requests...");
    router.begin_drain();
    (void)router.wait_drained(std::chrono::seconds(5));
    router.stop();
    ninfer::log::info("router", "Shutdown completed");
    return 0;
}
