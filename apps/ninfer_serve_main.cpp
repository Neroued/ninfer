#include "ninfer/core/config.h"
#include "ninfer/core/log.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/serve/server.h"

#ifdef NINFER_SERVE_WITH_QWEN35
#include "models/qwen3_5/program/backend.h"
#include "models/qwen3_5/program/distributed_backend.h"
#include <atomic>
#endif

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

namespace {

volatile std::sig_atomic_t g_stop = 0;
std::atomic<bool> g_stop_atomic{false};
void on_signal(int) { g_stop = 1; g_stop_atomic.store(true, std::memory_order_release); }

ninfer::ServingRole parse_role(std::string_view r) {
    if (r == "prefill" || r == "PrefillOnly") return ninfer::ServingRole::PrefillOnly;
    if (r == "decode" || r == "DecodeOnly") return ninfer::ServingRole::DecodeOnly;
    return ninfer::ServingRole::Unified;
}

#ifdef NINFER_SERVE_WITH_QWEN35
bool parse_bool_flag(std::string_view v) {
    return v == "1" || v == "true" || v == "on" || v == "yes";
}
ninfer::models::qwen3_5::KvQuantMode parse_kv_quant(std::string_view s) {
    if (s == "bf16" || s == "BF16") return ninfer::models::qwen3_5::KvQuantMode::Bf16;
    if (s == "int8" || s == "int8_g64" || s == "INT8") {
        return ninfer::models::qwen3_5::KvQuantMode::Int8G64;
    }
    if (s == "fp8" || s == "fp8_g128" || s == "FP8") {
        return ninfer::models::qwen3_5::KvQuantMode::Fp8G128;
    }
    if (s == "nvfp4" || s == "NVFP4") return ninfer::models::qwen3_5::KvQuantMode::Nvfp4G16;
    if (s == "k8v4" || s == "K8V4") return ninfer::models::qwen3_5::KvQuantMode::K8V4;
    throw std::invalid_argument("unknown --kv-quant: " + std::string(s));
}

ninfer::models::qwen3_5::SpeculativeMode parse_spec(std::string_view s) {
    if (s == "none" || s == "off" || s == "0" || s == "mtp0") {
        return ninfer::models::qwen3_5::SpeculativeMode::None;
    }
    if (s == "mtp" || s == "mtp3") return ninfer::models::qwen3_5::SpeculativeMode::Mtp;
    if (s == "dflash" || s == "dflash1" || s == "dflash2") {
        return ninfer::models::qwen3_5::SpeculativeMode::DFlash;
    }
    throw std::invalid_argument("unknown --speculative: " + std::string(s));
}
#endif

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-serve [options]\n"
                 "  --config <path>              Load TOML configuration file\n"
                 "  --artifact <[id=]path>       Model .ninfer artifact path\n"
                 "  --host <addr>                HTTP bind host (default: 0.0.0.0)\n"
                 "  --port <port>                HTTP bind port (default: 8000)\n"
                 "  --model <id>                 Served model identifier\n"
                 "  --family <name>              Frontend family: qwen | generic (default: qwen)\n"
                 "  --role <role>                Serving role: unified | prefill | decode\n"
                 "  --instance-id <id>           Cluster instance identifier\n"
                 "  --device <id>                GPU device index (default: 0)\n"
                 "  --kv-quant <fmt>             int8 | bf16 | fp8 | nvfp4 | k8v4 (default: int8)\n"
                 "  --kv-capacity <auto|N>       KV token capacity (default: auto)\n"
                 "  --max-context <N>            Max context tokens (default: 131072)\n"
                 "  --max-batch <N>              Max concurrent batch size (default: 64)\n"
                 "  --prefill-chunk <N>          Max prefill tokens per step (default: 1024)\n"
                 "  --speculative <mode>         none | mtp | dflash (default: none)\n"
                 "  --draft-tokens <K>           Speculative draft tokens (default: 0/3/7)\n"
                 "  --proposal-head <mode>       full | optimized (default: optimized)\n"
                 "  --vision <0|1>               Enable multimodal vision encoder (default: 1)\n"
                 "  --graph <0|1>                Enable CUDA Graph decode/verify (default: 1)\n"
                 "  --prefix-reuse <0|1>         Enable L3 prefix cache reuse (default: 1)\n"
                 "  --overlap <0|1>              Enable Overlap=1 decode pipeline (default: 1)\n"
                 "  --expert-cache-bytes <B>     Enable MoE host offload with GPU cache size\n"
                 "  --comm-backend <name>        auto | roce_verbs | nccl | noop\n"
                 "  --moe-backend <name>         auto | local_resident | ep_varlen_a2a | ep_dense_agrs\n"
                 "  --ep-wire <bf16|fp8>         EP dispatch wire format (default: bf16)\n"
                 "  --dp/pp/pcp/tp/adp/dcp/sp/ep/etp/vocab-tp <N>  Parallelism dimensions\n"
                 "  --rank <R>                   Global rank index (default: 0)\n"
                 "  --worker                     Run as remote worker rank (rank >= 1)\n"
                 "  --bootstrap-host <ip>        Leader bootstrap/control host (default: 127.0.0.1)\n"
                 "  --bootstrap-port <port>      Bootstrap rendezvous port (default: 29500)\n"
                 "  --control-port <port>        Leader control mux port (default: 29501)\n"
                 "  --rdma-dev <hca_list>        Comma-separated RoCE HCA devices\n"
                 "  --log-level <lvl>            trace | debug | info | warn | error\n"
                 "  --help                       Show this help message\n");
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
    std::string artifact_path;
    std::string log_level = "info";

#ifdef NINFER_SERVE_WITH_QWEN35
    ninfer::models::qwen3_5::Qwen35BackendConfig qcfg{};
    ninfer::models::qwen3_5::DistributedLaunchConfig dcfg{};
    bool is_worker_mode = false;
#endif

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
            cfg.model_id         = root.string_or("model_id", cfg.model_id);
            cfg.frontend_threads = root.u32_or("frontend_threads", cfg.frontend_threads);
            artifact_path        = root.string_or("artifact", artifact_path);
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
            auto next = [&]() -> std::string_view {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + std::string(arg));
                }
                return argv[++i];
            };
            if (arg == "--config") {
                (void)next();
            } else if (arg == "--host") {
                cfg.http.bind_host = std::string(next());
            } else if (arg == "--port") {
                cfg.http.port = static_cast<std::uint16_t>(std::stoi(std::string(next())));
            } else if (arg == "--model") {
                cfg.model_id = std::string(next());
            } else if (arg == "--family") {
                family = std::string(next());
            } else if (arg == "--role") {
                cfg.engine.initial_role = parse_role(next());
            } else if (arg == "--instance-id") {
                cfg.instance_id = std::string(next());
            } else if (arg == "--log-level") {
                log_level = std::string(next());
            } else if (arg == "--artifact") {
                const std::string val(next());
                const auto eq = val.find('=');
                if (eq != std::string::npos && !std::filesystem::exists(val)) {
                    cfg.model_id  = val.substr(0, eq);
                    artifact_path = val.substr(eq + 1);
                } else {
                    artifact_path = val;
                }
#ifdef NINFER_SERVE_WITH_QWEN35
            } else if (arg == "--device") {
                qcfg.device_id = std::stoi(std::string(next()));
            } else if (arg == "--kv-quant" || arg == "--kv-dtype") {
                qcfg.kv_quant = parse_kv_quant(next());
            } else if (arg == "--kv-capacity" || arg == "--context-capacity") {
                const auto v = next();
                qcfg.kv_capacity_tokens =
                    (v == "auto") ? 0U : static_cast<std::uint32_t>(std::stoul(std::string(v)));
            } else if (arg == "--max-context") {
                qcfg.max_context_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--max-batch") {
                qcfg.max_batch_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--prefill-chunk") {
                qcfg.max_prefill_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--speculative") {
                qcfg.speculative = parse_spec(next());
            } else if (arg == "--draft-tokens") {
                qcfg.draft_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--proposal-head") {
                qcfg.use_indexed_proposal = (next() != "full");
            } else if (arg == "--vision") {
                qcfg.enable_vision = parse_bool_flag(next());
            } else if (arg == "--graph" || arg == "--cuda-graph") {
                qcfg.enable_graph = parse_bool_flag(next());
            } else if (arg == "--prefix-reuse" || arg == "--prefix-cache") {
                qcfg.enable_prefix_cache = parse_bool_flag(next());
            } else if (arg == "--overlap") {
                qcfg.enable_decode_overlap = parse_bool_flag(next());
            } else if (arg == "--expert-cache-bytes") {
                qcfg.expert_cache_bytes = std::stoull(std::string(next()));
            } else if (arg == "--comm-backend") {
                const std::string cb(next());
                qcfg.comm_policy = (cb == "auto")
                                       ? ninfer::comm::CommSelectionPolicy::auto_select()
                                       : ninfer::comm::CommSelectionPolicy::explicit_backend(cb);
            } else if (arg == "--moe-backend") {
                qcfg.moe_backend_name = std::string(next());
            } else if (arg == "--ep-wire") {
                const auto w = next();
                qcfg.ep_wire_format = (w == "fp8" || w == "FP8")
                                          ? ninfer::ops::EpWireFormat::Fp8E4m3
                                          : ninfer::ops::EpWireFormat::Bf16;
            } else if (arg == "--dp") {
                qcfg.parallel.dp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--pp") {
                qcfg.parallel.pp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--pcp") {
                qcfg.parallel.pcp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--tp") {
                qcfg.parallel.tp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--adp") {
                qcfg.parallel.adp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--dcp") {
                qcfg.parallel.dcp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--sp") {
                qcfg.parallel.sp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--ep") {
                qcfg.parallel.ep_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--etp") {
                qcfg.parallel.etp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--vocab-tp") {
                qcfg.parallel.vocab_tp_size =
                    static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--rank") {
                qcfg.rank = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--worker") {
                is_worker_mode = true;
            } else if (arg == "--bootstrap-host") {
                dcfg.bootstrap_host = std::string(next());
            } else if (arg == "--bootstrap-port") {
                dcfg.bootstrap_port = static_cast<std::uint16_t>(std::stoul(std::string(next())));
            } else if (arg == "--control-port") {
                dcfg.control_port = static_cast<std::uint16_t>(std::stoul(std::string(next())));
            } else if (arg == "--rdma-dev") {
                const std::string devs(next());
                ::setenv("NINFER_ROCE_HCAS", devs.c_str(), 1);
#endif
            }
        }

        ninfer::log::set_level(ninfer::log::parse_level(log_level));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ninfer-serve config error: %s\n", ex.what());
        return 1;
    }

#ifdef NINFER_SERVE_WITH_QWEN35
    if (!artifact_path.empty()) {
        try {
            if (cfg.model_id == "default-model") {
                cfg.model_id = std::filesystem::path(artifact_path).stem().string();
            }
            qcfg.artifact_path = artifact_path;
            qcfg.model_id      = cfg.model_id;
            const auto initial_role = cfg.engine.initial_role;

            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            const auto check_topo = ninfer::model::build_topology(qcfg.parallel);
            if (is_worker_mode || qcfg.rank > 0U) {
                return ninfer::models::qwen3_5::run_qwen35_worker(qcfg, dcfg, g_stop_atomic);
            }

            std::unique_ptr<ninfer::models::qwen3_5::Qwen35Backend> single_backend;
            std::unique_ptr<ninfer::models::qwen3_5::DistributedQwen35Backend> dist_backend;
            ninfer::model::ExecutionBackend* exec_backend = nullptr;
            ninfer::models::qwen3_5::Qwen35Backend* local_q = nullptr;

            if (check_topo.world_size() > 1U) {
                dist_backend = std::make_unique<ninfer::models::qwen3_5::DistributedQwen35Backend>(
                    qcfg, dcfg);
                exec_backend = dist_backend.get();
                local_q      = &dist_backend->local_backend();
            } else {
                single_backend = std::make_unique<ninfer::models::qwen3_5::Qwen35Backend>(qcfg);
                exec_backend   = single_backend.get();
                local_q        = single_backend.get();
            }

            cfg.engine              = local_q->engine_config();
            cfg.engine.initial_role = initial_role;
            if (qcfg.enable_vision && local_q->model_config().vision.has_value()) {
                cfg.multimodal_hook = local_q->make_multimodal_hook();
            }

            {
                auto fb = local_q->frontend_bootstrap_data();
                cfg.frontend_bootstrap.tokenizer_json        = std::move(fb.tokenizer_json);
                cfg.frontend_bootstrap.tokenizer_config_json = std::move(fb.tokenizer_config_json);
                cfg.frontend_bootstrap.chat_template_jinja   = std::move(fb.chat_template_jinja);
                cfg.frontend_bootstrap.eos_token_ids         = std::move(fb.eos_token_ids);
            }
            auto fe      = local_q->make_text_frontend();
            auto grammar = local_q->make_grammar_compiler();

            ninfer::serve::ServingRuntime server(cfg, *exec_backend, std::move(fe), grammar.get());
            server.start();
            ninfer::log::info("ninfer-serve", "listening on " + cfg.http.bind_host + ":" +
                                                  std::to_string(server.port()) +
                                                  " (model=" + cfg.model_id + ", world=" +
                                                  std::to_string(check_topo.world_size()) +
                                                  ", kv_cap=" +
                                                  std::to_string(local_q->kv_capacity_tokens()) +
                                                  ", graph=" + (local_q->graph_enabled() ? "1" : "0") +
                                                  ")");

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
#endif

    ninfer::context::ContextSchema raw;
    raw.model_id     = cfg.model_id;
    raw.paged_tracks = {{"kv", ninfer::context::TrackResidency::DeviceResident, 16, 0, 256, {},
                         65536}};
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
