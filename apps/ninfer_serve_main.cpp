#include "ninfer/core/config.h"
#include "ninfer/core/log.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/serve/server.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

ninfer::ServingRole parse_role(std::string_view r) {
    if (r == "prefill" || r == "PrefillOnly") return ninfer::ServingRole::PrefillOnly;
    if (r == "decode" || r == "DecodeOnly") return ninfer::ServingRole::DecodeOnly;
    return ninfer::ServingRole::Unified;
}

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-serve [options]\n"
                 "  --config <path>      Load TOML configuration file\n"
                 "  --host <addr>        HTTP bind host (default: 0.0.0.0)\n"
                 "  --port <port>        HTTP bind port (default: 8000)\n"
                 "  --model <id>         Served model identifier\n"
                 "  --family <name>      Frontend family: qwen | generic (default: qwen)\n"
                 "  --role <role>        Serving role: unified | prefill | decode\n"
                 "  --instance-id <id>   Cluster instance identifier\n"
                 "  --log-level <lvl>    trace | debug | info | warn | error\n"
                 "  --help               Show this help message\n");
}

// Minimal CPU simulation backend for cpu-only target (GPU targets bind real L2/L1 drivers).
class CpuPlaceholderBackend final : public ninfer::model::ExecutionBackend {
public:
    void submit_envelope(const ninfer::model::CollectiveEnvelope& env) override {
        pending_.push_back(env);
    }

    std::vector<ninfer::model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override {
        std::vector<ninfer::model::StepOutcome> out;
        for (const auto& env : pending_) {
            for (const auto& cmd : env.replica_commands) {
                ninfer::model::StepOutcome so;
                so.step_id                        = cmd.step_id;
                so.flight_slot                    = cmd.flight_slot;
                so.replica_id                     = cmd.replica_id;
                so.completed_ns                   = now_ns;
                so.completed_epochs.compute_epoch = cmd.step_id;
                if (cmd.mode == ninfer::model::StepMode::Decode) {
                    for (const auto& w : cmd.work) {
                        ninfer::model::SequenceStepOutput o;
                        o.request_id = w.request_id;
                        o.seq_id     = w.seq_id;
                        o.generated_tokens.push_back(256); // EOS
                        o.hit_eos = true;
                        so.outputs.push_back(std::move(o));
                    }
                }
                out.push_back(std::move(so));
            }
        }
        pending_.clear();
        return out;
    }

private:
    std::vector<ninfer::model::CollectiveEnvelope> pending_;
};

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    ninfer::serve::ServingConfig cfg;
    cfg.http.bind_host = "0.0.0.0";
    cfg.http.port      = 8000;
    std::string family = "qwen";
    std::string config_path;
    std::string log_level = "info";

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
            log_level       = root.string_or("log_level", log_level);
            family          = root.string_or("family", family);
            cfg.instance_id = root.string_or("instance_id", cfg.instance_id);
            cfg.numeric_instance_id =
                root.u64_or("numeric_instance_id", cfg.numeric_instance_id);
            cfg.model_id            = root.string_or("model_id", cfg.model_id);
            cfg.frontend_threads    = root.u32_or("frontend_threads", cfg.frontend_threads);
            if (const auto r = root.try_string("role")) cfg.engine.initial_role = parse_role(*r);
            const auto http_tbl = root.table("http");
            if (http_tbl.valid()) {
                cfg.http.bind_host = http_tbl.string_or("host", cfg.http.bind_host);
                cfg.http.port =
                    static_cast<std::uint16_t>(http_tbl.u32_or("port", cfg.http.port));
                cfg.http.io_threads = http_tbl.u32_or("io_threads", cfg.http.io_threads);
            }
        }

        // CLI overrides take precedence over TOML config.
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
            } else if (arg == "--role" && i + 1 < argc) {
                cfg.engine.initial_role = parse_role(argv[++i]);
            } else if (arg == "--instance-id" && i + 1 < argc) {
                cfg.instance_id = argv[++i];
            } else if (arg == "--log-level" && i + 1 < argc) {
                log_level = argv[++i];
            }
        }

        ninfer::log::set_level(ninfer::log::parse_level(log_level));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ninfer-serve config error: %s\n", ex.what());
        return 1;
    }

    ninfer::context::ContextSchema raw;
    raw.streams = {{"kv", ninfer::context::StreamKind::PagedHistory,
                    ninfer::context::Residency::MustResident,
                    ninfer::context::Persistence::DurableCheckpoint, 16, 1, 65536, 256}};
    cfg.engine.topology                          = ninfer::model::build_topology({});
    cfg.engine.model_spec.context_schema         = ninfer::context::compile_schema(raw);
    cfg.engine.model_spec.vocab_size             = 257;
    cfg.engine.model_spec.eos_token_ids          = {256};
    cfg.engine.context_config.device_arena_bytes = 32ULL * 1024 * 1024;

    ninfer::frontend::TextFrontendConfig fcfg;
    fcfg.model_id = cfg.model_id;
    auto fe       = (family == "qwen") ? ninfer::frontend::make_qwen_text_frontend(fcfg)
                                       : ninfer::frontend::make_generic_text_frontend(fcfg);

    CpuPlaceholderBackend backend;
    ninfer::serve::ServingRuntime server(cfg, backend, std::move(fe));
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    server.start();
    ninfer::log::info("ninfer-serve", "listening on " + cfg.http.bind_host + ":" +
                                          std::to_string(server.port()) +
                                          " (model=" + cfg.model_id + ")");

    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ninfer::log::info("ninfer-serve", "shutdown signal received; draining active requests");
    server.begin_drain();
    (void)server.wait_drained(std::chrono::seconds(5));
    server.stop();
    return 0;
}
