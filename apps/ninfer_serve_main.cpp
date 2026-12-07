#include "ninfer/frontend/frontend.h"
#include "ninfer/serve/server.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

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
    ninfer::serve::ServingConfig cfg;
    cfg.http.bind_host = "0.0.0.0";
    cfg.http.port      = 8000;
    std::string family = "qwen";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--host" && i + 1 < argc) cfg.http.bind_host = argv[++i];
        else if (arg == "--port" && i + 1 < argc)
            cfg.http.port = static_cast<std::uint16_t>(std::atoi(argv[++i]));
        else if (arg == "--model" && i + 1 < argc)
            cfg.model_id = argv[++i];
        else if (arg == "--family" && i + 1 < argc)
            family = argv[++i];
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
    auto fe = (family == "qwen") ? ninfer::frontend::make_qwen_text_frontend(fcfg)
                                 : ninfer::frontend::make_generic_text_frontend(fcfg);

    CpuPlaceholderBackend backend;
    ninfer::serve::ServingRuntime server(cfg, backend, std::move(fe));
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    server.start();
    std::fprintf(stdout, "ninfer-serve listening on %s:%u (model=%s)\n",
                 cfg.http.bind_host.c_str(), server.port(), cfg.model_id.c_str());
    std::fflush(stdout);

    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    server.begin_drain();
    (void)server.wait_drained(std::chrono::seconds(5));
    server.stop();
    return 0;
}
