#include "ninfer/frontend/frontend.h"
#include "ninfer/serve/router_server.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
} // namespace

int main(int argc, char** argv) {
    ninfer::router_service::RouterServerConfig cfg;
    cfg.http.bind_host = "0.0.0.0";
    cfg.http.port      = 8080;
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
        else if (arg == "--standby")
            cfg.initial_ha_role = ninfer::router_service::RouterHaRole::Standby;
    }

    ninfer::frontend::TextFrontendConfig fcfg;
    fcfg.model_id = cfg.model_id;
    auto fe = (family == "qwen") ? ninfer::frontend::make_qwen_text_frontend(fcfg)
                                 : ninfer::frontend::make_generic_text_frontend(fcfg);

    ninfer::router_service::RouterRuntime router(cfg, std::move(fe));
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    router.start();
    std::fprintf(stdout, "ninfer-router listening on %s:%u (model=%s, pure-CPU)\n",
                 cfg.http.bind_host.c_str(), router.port(), cfg.model_id.c_str());
    std::fflush(stdout);

    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    router.begin_drain();
    (void)router.wait_drained(std::chrono::seconds(5));
    router.stop();
    return 0;
}
