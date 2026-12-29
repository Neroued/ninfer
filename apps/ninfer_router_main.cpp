#include "ninfer/core/config.h"
#include "ninfer/core/log.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/obs/format_pretty.h"
#include "ninfer/obs/json_codec.h"
#include "ninfer/router/router_server.h"
#include "ninfer/version.h"

#include <array>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

std::uint32_t parse_u32_strict(std::string_view s, std::string_view label) {
    if (s.empty()) {
        throw std::invalid_argument(std::string(label) + ": empty integer value");
    }
    std::uint32_t value = 0;
    const auto* begin   = s.data();
    const auto* end     = s.data() + s.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        throw std::invalid_argument(std::string(label) + ": invalid unsigned integer '" +
                                    std::string(s) + "'");
    }
    return value;
}

std::uint16_t parse_port_strict(std::string_view s, std::string_view label, bool allow_zero) {
    const std::uint32_t v = parse_u32_strict(s, label);
    if (v > 65535U || (!allow_zero && v == 0U)) {
        throw std::invalid_argument(std::string(label) + ": port out of range (" +
                                    (allow_zero ? "0..65535" : "1..65535") + "): '" +
                                    std::string(s) + "'");
    }
    return static_cast<std::uint16_t>(v);
}

ninfer::ServingRole parse_role(std::string_view r) {
    if (r == "unified" || r == "Unified") return ninfer::ServingRole::Unified;
    if (r == "prefill" || r == "PrefillOnly") return ninfer::ServingRole::PrefillOnly;
    if (r == "decode" || r == "DecodeOnly") return ninfer::ServingRole::DecodeOnly;
    throw std::invalid_argument("invalid worker role '" + std::string(r) +
                                "' (expected: unified | prefill | decode)");
}

const char* role_name(ninfer::ServingRole r) noexcept {
    switch (r) {
    case ninfer::ServingRole::PrefillOnly: return "prefill";
    case ninfer::ServingRole::DecodeOnly: return "decode";
    case ninfer::ServingRole::Unified: return "unified";
    }
    return "unified";
}

// Parses --worker id=host:port[:role] or id=[ipv6]:port[:role] (role defaults to unified).
ninfer::router::DiscoveredEndpoint parse_worker_cli(std::string_view spec) {
    ninfer::router::DiscoveredEndpoint ep;
    const auto eq = spec.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1 >= spec.size()) {
        throw std::invalid_argument("expected --worker id=host:port[:role], got '" +
                                    std::string(spec) + "'");
    }
    ep.instance_id = std::string(spec.substr(0, eq));
    const auto rest = spec.substr(eq + 1);
    std::string_view host_sv;
    std::string_view after_host;
    if (!rest.empty() && rest.front() == '[') {
        const auto close = rest.find(']');
        if (close == std::string_view::npos || close <= 1 || close + 1 >= rest.size() ||
            rest[close + 1] != ':') {
            throw std::invalid_argument("invalid IPv6 host:port in --worker '" +
                                        std::string(spec) + "'");
        }
        host_sv    = rest.substr(1, close - 1);
        after_host = rest.substr(close + 2);
    } else {
        const auto colon1 = rest.find(':');
        if (colon1 == std::string_view::npos || colon1 == 0) {
            throw std::invalid_argument("expected host:port[:role] in --worker '" +
                                        std::string(spec) + "'");
        }
        host_sv    = rest.substr(0, colon1);
        after_host = rest.substr(colon1 + 1);
    }
    ep.host = std::string(host_sv);
    const auto colon2 = after_host.find(':');
    if (colon2 == std::string_view::npos) {
        ep.port = parse_port_strict(after_host, "--worker port", false);
        ep.role = ninfer::ServingRole::Unified;
    } else {
        ep.port = parse_port_strict(after_host.substr(0, colon2), "--worker port", false);
        ep.role = parse_role(after_host.substr(colon2 + 1));
    }
    return ep;
}

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-router [options]\n"
                 "  --config <path>                Load TOML configuration (supports [[workers]])\n"
                 "  --host <addr>                  HTTP bind host (default: 0.0.0.0)\n"
                 "  --port <port>                  HTTP bind port (default: 8080)\n"
                 "  --model <id>                   Default model ID constraint (default: auto-discover from workers)\n"
                 "  --family <name>                Require this frontend family on all workers\n"
                 "  --worker id=host:port[:role]   Register worker endpoint (repeatable; role=unified|prefill|decode)\n"
                 "  --prefill-timeout-ms <ms>      Prefill phase timeout (default: 300000)\n"
                 "  --import-timeout-ms <ms>       Decode PD import timeout (default: 60000)\n"
                 "  --inter-token-timeout-ms <ms>  Decode inter-token idle timeout (default: 30000)\n"
                 "  --reconnect-base-ms <ms>       Worker reconnect initial backoff (default: 500)\n"
                 "  --reconnect-max-ms <ms>        Worker reconnect max backoff (default: 5000)\n"
                 "  --mux-conns <n>                Mux TCP connections per worker (default: 2)\n"
                 "  --standby                      Start in Standby HA role\n"
                 "  --log-level <lvl>              trace | debug | info | warn | error (default: info)\n"
                 "  --log-format <fmt>             pretty | json (default: pretty)\n"
                 "  --status-interval <sec>        Active traffic heartbeat (default: 10, 0 disables)\n"
                 "  --log-requests                 Log each inference request\n"
                 "  --always-return-metrics        Include ninfer_metrics in every completion\n"
                 "  --request-ledger-capacity <n>  Recent requests retained (default: 512, 0 disables history)\n"
                 "  --dry-run                      Validate config and print effective summary\n"
                 "  --version, -V                  Show build version and exit\n"
                 "  --help                         Show this help message\n");
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    ninfer::router::RouterServerConfig cfg;
    cfg.http.bind_host = "0.0.0.0";
    cfg.http.port      = 8080;
    cfg.model_id.clear(); // Empty = auto-discover model_id from each worker's MuxHello.
    auto& family = cfg.required_frontend_family;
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
        if (arg == "--version" || arg == "-V") {
            const auto line = ninfer::format_version_line("ninfer-router");
            std::fprintf(stdout, "%s\n", line.c_str());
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
                "observability",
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
                "server",
                "workers",
            };
            root.reject_unknown_keys(kAllowedRoot);
            log_level            = root.string_or("log_level", log_level);
            log_format           = root.string_or("log_format", log_format);
            if (const auto tbl = root.table("observability"); tbl.valid()) {
                constexpr std::array<std::string_view, 6> kAllowedObs = {
                    "log_level", "log_format", "status_interval", "log_requests",
                    "always_return_metrics", "request_ledger_capacity"};
                tbl.reject_unknown_keys(kAllowedObs);
                log_level  = tbl.string_or("log_level", log_level);
                log_format = tbl.string_or("log_format", log_format);
                cfg.status_log_interval_sec =
                    tbl.u32_or("status_interval", cfg.status_log_interval_sec);
                cfg.log_requests = tbl.bool_or("log_requests", cfg.log_requests);
                cfg.always_return_metrics =
                    tbl.bool_or("always_return_metrics", cfg.always_return_metrics);
                cfg.request_ledger_capacity =
                    tbl.u32_or("request_ledger_capacity",
                               static_cast<std::uint32_t>(cfg.request_ledger_capacity));
            }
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
                cfg.initial_ha_role = ninfer::router::RouterHaRole::Standby;
            }
            if (const auto tbl = root.table("server"); tbl.valid()) {
                constexpr std::array<std::string_view, 3> kAllowedServer = {
                    "host", "port", "io_threads"};
                tbl.reject_unknown_keys(kAllowedServer);
                cfg.http.bind_host = tbl.string_or("host", cfg.http.bind_host);
                const std::uint32_t sp = tbl.u32_or("port", cfg.http.port);
                if (sp > 65535U) {
                    throw std::invalid_argument("server.port out of range (0..65535): " +
                                                std::to_string(sp));
                }
                cfg.http.port       = static_cast<std::uint16_t>(sp);
                cfg.http.io_threads = tbl.u32_or("io_threads", cfg.http.io_threads);
            }
            std::size_t idx = 0;
            for (const auto& w : root.array_of_tables("workers")) {
                constexpr std::array<std::string_view, 6> kAllowedWorker = {
                    "instance_id", "host", "port", "role", "model_id", "incarnation_epoch"};
                w.reject_unknown_keys(kAllowedWorker);
                ninfer::router::DiscoveredEndpoint ep;
                ep.instance_id = w.string_or("instance_id", "");
                if (ep.instance_id.empty()) {
                    throw std::invalid_argument("workers[" + std::to_string(idx) +
                                                "]: missing required non-empty 'instance_id'");
                }
                ep.host = w.string_or("host", "127.0.0.1");
                if (ep.host.empty()) {
                    throw std::invalid_argument("workers[" + std::to_string(idx) +
                                                "]: 'host' must not be empty");
                }
                const std::uint32_t wp = w.u32_or("port", 8000U);
                if (wp == 0U || wp > 65535U) {
                    throw std::invalid_argument("workers[" + std::to_string(idx) +
                                                "]: port out of range (1..65535): " +
                                                std::to_string(wp));
                }
                ep.port              = static_cast<std::uint16_t>(wp);
                ep.role              = parse_role(w.string_or("role", "unified"));
                ep.model_id          = w.string_or("model_id", "");
                ep.incarnation_epoch = w.u64_or("incarnation_epoch", 1);
                workers.push_back(std::move(ep));
                ++idx;
            }
        }

        // CLI overrides & repeatable --worker flags.
        std::vector<std::string_view> cli_worker_specs;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--config" && i + 1 < argc) {
                ++i;
            } else if (arg == "--host" && i + 1 < argc) {
                cfg.http.bind_host = argv[++i];
            } else if (arg == "--port" && i + 1 < argc) {
                cfg.http.port = parse_port_strict(argv[++i], "--port", true);
            } else if (arg == "--model" && i + 1 < argc) {
                cfg.model_id = argv[++i];
            } else if (arg == "--family" && i + 1 < argc) {
                family = argv[++i];
            } else if (arg == "--prefill-timeout-ms" && i + 1 < argc) {
                cfg.prefill_timeout_ms = parse_u32_strict(argv[++i], "--prefill-timeout-ms");
            } else if (arg == "--import-timeout-ms" && i + 1 < argc) {
                cfg.import_timeout_ms = parse_u32_strict(argv[++i], "--import-timeout-ms");
            } else if (arg == "--inter-token-timeout-ms" && i + 1 < argc) {
                cfg.inter_token_timeout_ms =
                    parse_u32_strict(argv[++i], "--inter-token-timeout-ms");
            } else if (arg == "--reconnect-base-ms" && i + 1 < argc) {
                cfg.reconnect_base_ms = parse_u32_strict(argv[++i], "--reconnect-base-ms");
            } else if (arg == "--reconnect-max-ms" && i + 1 < argc) {
                cfg.reconnect_max_ms = parse_u32_strict(argv[++i], "--reconnect-max-ms");
            } else if (arg == "--mux-conns" && i + 1 < argc) {
                cfg.mux_connections_per_peer = parse_u32_strict(argv[++i], "--mux-conns");
                if (cfg.mux_connections_per_peer == 0U) {
                    throw std::invalid_argument("--mux-conns must be >= 1");
                }
            } else if (arg == "--standby") {
                cfg.initial_ha_role = ninfer::router::RouterHaRole::Standby;
            } else if (arg == "--log-level" && i + 1 < argc) {
                log_level = argv[++i];
            } else if (arg == "--log-format" && i + 1 < argc) {
                log_format = argv[++i];
            } else if (arg == "--status-interval" && i + 1 < argc) {
                cfg.status_log_interval_sec = parse_u32_strict(argv[++i], arg);
            } else if (arg == "--log-requests") {
                cfg.log_requests = true;
            } else if (arg == "--always-return-metrics") {
                cfg.always_return_metrics = true;
            } else if (arg == "--request-ledger-capacity" && i + 1 < argc) {
                cfg.request_ledger_capacity = parse_u32_strict(argv[++i], arg);
            } else if (arg == "--dry-run") {
                dry_run = true;
            } else if (arg == "--worker" && i + 1 < argc) {
                cli_worker_specs.push_back(argv[++i]);
            } else {
                throw std::invalid_argument("unknown or incomplete router argument: " +
                                            std::string(arg));
            }
        }
        for (const auto spec : cli_worker_specs) {
            workers.push_back(parse_worker_cli(spec));
        }

        // Apply optional global --model / model_id default and reject duplicate worker IDs.
        std::unordered_set<std::string> seen_ids;
        seen_ids.reserve(workers.size());
        for (auto& w : workers) {
            if (!seen_ids.insert(w.instance_id).second) {
                throw std::invalid_argument("duplicate worker instance_id: '" + w.instance_id + "'");
            }
            if (w.model_id.empty() && !cfg.model_id.empty()) {
                w.model_id = cfg.model_id;
            }
        }

        ninfer::log::set_level(ninfer::log::parse_level(log_level));
        ninfer::log::set_format(ninfer::log::parse_format(log_format));
        if (!family.empty()) (void)ninfer::frontend::FrontendRegistry::instance().get(family);
        if (dry_run) {
            std::fprintf(stdout,
                         "=== Effective ninfer-router Configuration ===\n"
                         "  server:   %s:%u (io_threads=%u, mux_conns=%u)\n"
                         "  model:    %s (family=%s, ha=%s, workers=%zu)\n",
                         cfg.http.bind_host.c_str(), cfg.http.port, cfg.http.io_threads,
                         cfg.mux_connections_per_peer,
                         cfg.model_id.empty() ? "auto-discover" : cfg.model_id.c_str(),
                         family.empty() ? "per-model" : family.c_str(),
                         cfg.initial_ha_role == ninfer::router::RouterHaRole::Standby
                             ? "standby"
                             : "active",
                         workers.size());
            std::fprintf(stdout,
                         "  observability: log_level=%s log_format=%s status_interval=%u "
                         "log_requests=%s always_return_metrics=%s request_ledger_capacity=%zu\n",
                         log_level.c_str(), log_format.c_str(), cfg.status_log_interval_sec,
                         cfg.log_requests ? "true" : "false",
                         cfg.always_return_metrics ? "true" : "false", cfg.request_ledger_capacity);
            if (!workers.empty()) {
                std::fprintf(stdout, "  workers:\n");
                for (const auto& w : workers) {
                    std::fprintf(stdout, "    - %-16s %s:%u  role=%-7s  model=%s\n",
                                 w.instance_id.c_str(), w.host.c_str(), w.port, role_name(w.role),
                                 w.model_id.empty() ? "auto" : w.model_id.c_str());
                }
            }
            return 0;
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ninfer-router config error: %s\n", ex.what());
        return 1;
    }

    const std::size_t worker_count = workers.size();
    cfg.require_frontend_bootstrap = true;
    ninfer::router::RouterRuntime router(cfg);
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

    const std::string model_label = cfg.model_id.empty() ? "auto" : cfg.model_id;
    const bool ready                       = router.ready();
    const ninfer::log::Field boot_fields[] = {
        {"version", ninfer::version_string()},
        {"binary", "ninfer-router"},
        {"listen_host", cfg.http.bind_host},
        {"listen_port", router.port()},
        {"configured_model_id", cfg.model_id},
        {"workers", worker_count},
        {"ha_role",
         router.ha_role() == ninfer::router::RouterHaRole::Active ? "active" : "standby"},
        {"ready", ready}};
    ninfer::log::emit_event(
        ninfer::log::Level::Info, "router", "boot_completed",
        "NInfer " + std::string(ninfer::version_string()) + " ninfer-router listening on http://" +
            cfg.http.bind_host + ":" + std::to_string(router.port()) + " (model=" + model_label +
            ", workers=" + std::to_string(worker_count) +
            ", pure-CPU, state=" + (ready ? "ready" : "waiting-for-workers") + ")",
        boot_fields);
    if (worker_count == 0U) {
        ninfer::log::warn("router", "no workers configured; waiting for discovery or registration");
    }

    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ninfer::log::info("router", "Shutdown signal received; draining active requests...");
    router.begin_drain();
    (void)router.wait_drained(std::chrono::seconds(5));
    router.stop();
    const auto summary = router.shutdown_summary();
    ninfer::log::emit_summary(ninfer::log::Level::Info, "router", "shutdown_summary",
                              ninfer::obs::format_shutdown_summary_pretty(summary),
                              ninfer::obs::encode_shutdown_summary_json(summary));
    return 0;
}
