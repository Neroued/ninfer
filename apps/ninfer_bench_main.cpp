#include "common/bench_stats.h"
#include "common/runtime_assembly.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/core/nvtx.h"
#include "ninfer/core/telemetry.h"
#include "ninfer/version.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/execution_driver.h"
#include "ninfer/engine/runtime.h"
#include "ninfer/json/json.h"
#include "ninfer/protocol/codec.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using ninfer::bench::PointAggregate;
using ninfer::bench::RepeatStats;

class LocalTransferSubmitter final : public ninfer::engine::TransferSubmitter {
public:
    explicit LocalTransferSubmitter(ninfer::model::ExecutionBackend& backend) : backend_(backend) {}

    bool submit_copies(std::uint64_t id,
                       std::span<const ninfer::context::TransferCopy> copies) override {
        return submit_copies_for_replica(id, 0, copies);
    }

    bool submit_copies_for_replica(std::uint64_t id, std::uint32_t replica,
                                   std::span<const ninfer::context::TransferCopy> copies) override {
        return backend_.submit_arena_transfer(id, copies, replica);
    }

    std::vector<std::uint64_t> poll_completed() override {
        return backend_.poll_arena_transfers();
    }

    bool request_release_export_lease(ninfer::context::PeerId, std::uint64_t) override {
        return false;
    }

private:
    ninfer::model::ExecutionBackend& backend_;
};

using SteadyClock = std::chrono::steady_clock;

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now().time_since_epoch())
            .count());
}

double ms_since(SteadyClock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

std::uint32_t parse_positive_u32(std::string_view flag, std::string_view value) {
    std::uint32_t parsed = 0U;
    const auto* end      = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, parsed);
    if (ec != std::errc{} || ptr != end || parsed == 0U) {
        throw std::invalid_argument(std::string(flag) + " must be an integer >= 1, got '" +
                                    std::string(value) + "'");
    }
    return parsed;
}

std::vector<std::uint32_t> parse_u32_csv(std::string_view flag, std::string_view s) {
    std::vector<std::uint32_t> out;
    std::size_t p = 0;
    while (p < s.size()) {
        auto c = s.find(',', p);
        if (c == std::string_view::npos) { c = s.size(); }
        if (c > p) {
            out.push_back(ninfer::runtime::parse_u32_strict(flag, s.substr(p, c - p)));
        }
        p = c + 1;
    }
    if (out.empty()) { throw std::invalid_argument("expected non-empty CSV integer list"); }
    return out;
}

std::string read_file_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("failed to open input file: " + path); }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<ninfer::TokenId> make_synthetic_tokens(std::uint32_t count, std::uint32_t vocab_size,
                                                   std::uint64_t seed) {
    const std::uint32_t lo   = (vocab_size > 1024U) ? 256U : 1U;
    const std::uint32_t hi   = (vocab_size > 1024U) ? (vocab_size - 256U) : std::max(vocab_size, 2U);
    const std::uint32_t span = std::max<std::uint32_t>(1U, hi - lo);
    std::vector<ninfer::TokenId> tokens;
    tokens.reserve(count);
    std::uint64_t st = seed ^ 0x517cc1b727220a95ULL;
    for (std::uint32_t i = 0; i < count; ++i) {
        tokens.push_back(static_cast<ninfer::TokenId>(lo + (splitmix64(st) % span)));
    }
    return tokens;
}

class BenchStepObserver final : public ninfer::engine::StepObserver {
public:
    BenchStepObserver() { records_.reserve(65536U); }

    void reset_and_begin() {
        records_.clear();
        preemptions_.store(0U, std::memory_order_relaxed);
        recording_.store(true, std::memory_order_release);
    }

    void stop() { recording_.store(false, std::memory_order_release); }

    void on_step_committed(const ninfer::obs::StepCommitRecord& record) override {
        if (!recording_.load(std::memory_order_acquire)) { return; }
        records_.push_back(record);
    }

    void on_preempt(ninfer::model::RequestId, std::uint32_t) override {
        if (!recording_.load(std::memory_order_acquire)) { return; }
        preemptions_.fetch_add(1U, std::memory_order_relaxed);
    }

    [[nodiscard]] const std::vector<ninfer::obs::StepCommitRecord>& records() const noexcept {
        return records_;
    }

    [[nodiscard]] std::uint64_t preemptions() const noexcept {
        return preemptions_.load(std::memory_order_relaxed);
    }

private:
    std::atomic<bool> recording_{false};
    std::atomic<std::uint64_t> preemptions_{0};
    std::vector<ninfer::obs::StepCommitRecord> records_;
};

struct BatchWaiter {
    std::mutex mu;
    std::condition_variable cv;
    std::unordered_map<ninfer::model::RequestId, ninfer::engine::RequestDeltaEvent> done_events;
    std::unordered_map<ninfer::model::RequestId, std::uint32_t> cached_tokens;
    std::size_t expected = 0;

    void reset(std::size_t n) {
        std::lock_guard lk(mu);
        done_events.clear();
        cached_tokens.clear();
        expected = n;
    }

    void on_events(std::vector<ninfer::engine::RequestDeltaEvent> events) {
        std::lock_guard lk(mu);
        for (auto& ev : events) {
            if (ev.cached_prompt_tokens > 0U) {
                cached_tokens[ev.request_id] = ev.cached_prompt_tokens;
            }
            if (ev.finished) { done_events[ev.request_id] = std::move(ev); }
        }
        if (done_events.size() >= expected) { cv.notify_all(); }
    }

    void wait_all() {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return done_events.size() >= expected; });
    }
};

enum class InputMode { Synthetic, Prompt, Messages };

struct BenchCliOptions {
    InputMode input_mode = InputMode::Synthetic;
    std::string prompt_text;
    std::string prompt_file;
    std::string messages_file;
    std::vector<std::uint32_t> prompt_tokens{2048U};
    std::uint32_t decode_tokens = 64U;
    std::vector<std::uint32_t> batches{1U};
    std::optional<bool> ignore_eos;
    double prefix_hit_ratio = 0.0;
    std::uint32_t warmup_rounds = 1U;
    std::uint32_t repeats   = 3U;
    bool profile_measured   = false;
    bool step_timing        = false;
    float temperature       = 0.0f;
    float top_p             = 1.0f;
    std::int32_t top_k      = 1;
    float presence_penalty  = 0.0f;
    std::uint32_t logprobs  = 0U;
    std::uint64_t seed      = 101ULL;
    std::string json_out;
    std::string csv_out;
};

void print_usage() {
    std::fprintf(stdout,
                 "Usage: ninfer-bench [--config <serve.toml>] --artifact <path> [model/engine options] [bench options]\n"
                 "  --input-mode <synthetic|prompt|messages>  Input construction mode (default: synthetic)\n"
                 "  --prompt <text>                           Inline prompt text for --input-mode prompt\n"
                 "  --prompt-file <path>                      File containing prompt text\n"
                 "  --messages-file <path>                    JSON file with OpenAI chat payload for messages mode\n"
                 "  --prompt-tokens <csv>                     Synthetic prompt lengths (default: 2048)\n"
                 "  --decode-tokens <N>                       Output tokens per request (default: 64)\n"
                 "  --batch <csv>                             Batch sizes to sweep (default: 1)\n"
                 "  --ignore-eos <0|1>                        Default: 1 (synthetic), 0 (prompt/messages)\n"
                 "  --prefix-hit-ratio <f>                    Shared prefix ratio in [0.0, 1.0) (default: 0.0)\n"
                 "  --warmup-rounds <N>                       Unmeasured warmup rounds per point (default: 1)\n"
                 "  --prefix-cache <0|1>                      Enable prefix caching (default: 1)\n"
                 "  --linear-state-dtype <fp32|bf16>           Linear attention state precision (default: fp32)\n"
                 "  --ngram-artifact <path>                   Optional companion n-gram table .ninfer override\n"
                 "  --ngram-placement <auto|device|host|disk>  N-gram table placement (default: auto)\n"
                 "  --rdma-hcas <csv>                         Comma-separated RDMA HCAs\n"
                 "  --warmup <0|1|true|false>                 Enable model graph/kernel startup warmup (default: 1)\n"
                 "  --repeats <N>                             Measured rounds per point (default: 3)\n"
                 "  --profile-measured                        Gate cudaProfilerStart/Stop + NVTX on 1 single point\n"
                 "  --step-timing [0|1|true|false]            Enable per-step host/GPU timing breakdown (default: off)\n"
                 "  --temperature <f> / --top-p <f> / --top-k <N> / --presence-penalty <f> / --seed <u64>\n"
                 "  --logprobs <N>                           Return top N log probabilities (0 disables)\n"
                 "  --json-out <path>                         Write structured JSON report\n"
                 "  --csv-out <path>                          Write summary CSV\n"
                 "  --device-headroom <auto|SZ>  Target free device memory (default auto, 0 disables)\n"
                 "  --host-headroom <auto|SZ>    Target free host memory (default auto, 0 disables)\n"
                 "  --device-memory-budget <SZ>  Explicit process device memory ceiling\n"
                 "  --media-cache <auto|SZ>      Per-producer media cache (auto 512 MiB discrete, 0 unified or text-only)\n"
                 "  --max-prefill-wait-steps <N> Max decode steps before forcing waiting prefill (>= 1, default: 1)\n"
                 "  --max-consecutive-prefill-steps <N>  Max consecutive prefill steps when decode waits (>= 1, default: 4)\n"
                 "  --version, -V             Show build version and exit\n"
                 "  (All standard ninfer-serve model/kv/speculative/graph/memory/parallel flags are supported.)\n");
    std::fputs(ninfer::runtime::kEplbHelp, stdout);
}

void write_json_report(const std::string& path, const ninfer::obs::BootReport& boot,
                       const BenchCliOptions& bopt, const std::vector<PointAggregate>& points) {
    std::string out;
    out.reserve(16384U);
    ninfer::json::Writer w(out);
    w.begin_obj();
    w.key("schema_version");
    w.val_u64(2);
    w.key("input_mode");
    w.val_str(bopt.input_mode == InputMode::Synthetic
                  ? "synthetic"
                  : (bopt.input_mode == InputMode::Prompt ? "prompt" : "messages"));
    w.key("prefix_hit_ratio");
    w.val_f64(bopt.prefix_hit_ratio);
    w.key("warmup_rounds");
    w.val_u64(bopt.warmup_rounds);
    w.key("repeats");
    w.val_u64(bopt.repeats);
    w.key("profile_measured");
    w.val_bool(bopt.profile_measured);
    w.key("boot");
    ninfer::obs::write_boot_report_json(w, boot);
    w.key("points");
    ninfer::bench::write_points_json(w, points);
    w.end_obj();
    out.push_back('\n');

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { throw std::runtime_error("failed to write --json-out: " + path); }
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
}

void write_csv_report(const std::string& path, const std::vector<PointAggregate>& points) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { throw std::runtime_error("failed to write --csv-out: " + path); }
    ninfer::bench::write_points_csv(f, points);
}

std::string display_value(std::optional<double> value, int digits, double scale = 1.0) {
    if (!value) return "-";
    std::ostringstream out;
    out << std::fixed << std::setprecision(digits) << (*value * scale);
    return out.str();
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    ninfer::runtime::ServeLaunchConfig launch{};
    launch.driver.rank0_options.enable_vision = false; // Text-focused direct bench by default
    BenchCliOptions bopt{};

    std::string config_path;
    std::string deployment_path;
    bool cli_prefix_cache = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            }
            if (arg == "--version" || arg == "-V") {
                const auto line = ninfer::format_version_line("ninfer-bench");
                std::fprintf(stdout, "%s\n", line.c_str());
                return 0;
            }
            if (arg == "--config") {
                if (i + 1 >= argc) { throw std::invalid_argument("missing value for --config"); }
                config_path = argv[++i];
            } else if (arg == "--deployment") {
                if (i + 1 >= argc) { throw std::invalid_argument("missing value for --deployment"); }
                deployment_path = argv[++i];
            }
        }

        if (!config_path.empty()) { ninfer::runtime::load_serve_toml(config_path, launch); }
        if (!deployment_path.empty()) {
            ninfer::runtime::apply_deployment_toml(deployment_path, launch);
        }
        bopt.step_timing = launch.step_timing;

        bool cli_device = false;
        auto& dcfg          = launch.driver;
        // A shared serve configuration may contain an enabled data plane.
        dcfg.rank0_options.pd_transfer.enabled = false;
        auto& eng_overrides = launch.engine_overrides;
        auto& fe_opts       = launch.frontend_options;

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--config" || arg == "--deployment") {
                ++i;
                continue;
            }
            auto next = [&]() -> std::string_view {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + std::string(arg));
                }
                return argv[++i];
            };
            if (arg == "--warmup-rounds") {
                const auto value = next();
                const auto end = value.data() + value.size();
                const auto [ptr, err] = std::from_chars(value.data(), end, bopt.warmup_rounds);
                if (err != std::errc{} || ptr != end) {
                    throw std::invalid_argument("--warmup-rounds expects a non-negative integer");
                }
                continue;
            }
            if (arg == "--prefix-cache") { cli_prefix_cache = true; }
            if (ninfer::runtime::parse_model_load_cli_arg(
                    i, argc, argv, dcfg.rank0_options, dcfg.deployment ? &*dcfg.deployment : nullptr)) {
                if (arg == "--device") cli_device = true;
                if (arg == "--ranks-per-node") launch.ranks_per_node_explicit = true;
                continue;
            }
            if (arg == "--input-mode") {
                const auto v = next();
                if (v == "synthetic") {
                    bopt.input_mode = InputMode::Synthetic;
                } else if (v == "prompt") {
                    bopt.input_mode = InputMode::Prompt;
                } else if (v == "messages") {
                    bopt.input_mode = InputMode::Messages;
                } else {
                    throw std::invalid_argument("invalid --input-mode: " + std::string(v));
                }
            } else if (arg == "--prompt") {
                bopt.prompt_text = std::string(next());
            } else if (arg == "--prompt-file") {
                bopt.prompt_file = std::string(next());
            } else if (arg == "--messages-file") {
                bopt.messages_file = std::string(next());
            } else if (arg == "--prompt-tokens") {
                bopt.prompt_tokens = parse_u32_csv(arg, next());
            } else if (arg == "--decode-tokens") {
                bopt.decode_tokens = ninfer::runtime::parse_u32_strict(arg, next(), 0U);
            } else if (arg == "--batch") {
                bopt.batches = parse_u32_csv(arg, next());
            } else if (arg == "--ignore-eos") {
                bopt.ignore_eos = ninfer::runtime::parse_bool_flag(arg, next());
            } else if (arg == "--prefix-hit-ratio") {
                bopt.prefix_hit_ratio = std::stod(std::string(next()));
                if (!(bopt.prefix_hit_ratio >= 0.0 && bopt.prefix_hit_ratio < 1.0)) {
                    throw std::invalid_argument("--prefix-hit-ratio must be in [0.0, 1.0)");
                }

            } else if (arg == "--repeats") {
                bopt.repeats = ninfer::runtime::parse_u32_strict(arg, next(), 0U);
            } else if (arg == "--profile-measured") {
                bopt.profile_measured = true;
            } else if (arg == "--step-timing") {
                if (i + 1 < argc) {
                    const std::string_view next_v = argv[i + 1];
                    if (next_v == "0" || next_v == "1" || next_v == "true" || next_v == "false") {
                        bopt.step_timing = ninfer::runtime::parse_bool_flag(arg, next());
                    } else {
                        bopt.step_timing = true;
                    }
                } else {
                    bopt.step_timing = true;
                }
            } else if (arg == "--temperature") {
                bopt.temperature = std::stof(std::string(next()));
            } else if (arg == "--top-p") {
                bopt.top_p = std::stof(std::string(next()));
            } else if (arg == "--top-k") {
                bopt.top_k = ninfer::runtime::parse_i32_strict(arg, next(), 0);
            } else if (arg == "--presence-penalty") {
                bopt.presence_penalty = std::stof(std::string(next()));
            } else if (arg == "--seed") {
                bopt.seed = ninfer::runtime::parse_u64_strict(arg, next());
            } else if (arg == "--logprobs") {
                bopt.logprobs = ninfer::runtime::parse_u32_strict(arg, next(), 0U);
            } else if (arg == "--json-out") {
                bopt.json_out = std::string(next());
            } else if (arg == "--csv-out") {
                bopt.csv_out = std::string(next());
            } else if (arg == "--model") {
                launch.serving.model_id = std::string(next());
            } else if (arg == "--family") {
                launch.family_override = std::string(next());
            } else if (arg == "--default-chat-template-kwargs") {
                fe_opts.default_chat_template_kwargs_json = std::string(next());
            } else if (arg == "--log-level") {
                launch.log_level = std::string(next());
            } else if (arg == "--log-format") {
                launch.log_format = std::string(next());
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
                eng_overrides.min_pp_chunk_tokens = ninfer::runtime::parse_u32_strict(arg, next(), 0U);
            } else if (arg == "--max-prefill-wait-steps") {
                launch.serving.engine.scheduler.max_prefill_wait_steps =
                    parse_positive_u32(arg, next());
            } else if (arg == "--max-consecutive-prefill-steps") {
                launch.serving.engine.scheduler.max_consecutive_prefill_steps =
                    parse_positive_u32(arg, next());
            } else if (arg == "--spec-adaptive") {
                eng_overrides.spec_adaptive = ninfer::runtime::parse_bool_flag(arg, next());
            } else {
                throw std::invalid_argument("unknown ninfer-bench argument: " + std::string(arg));
            }
        }

        if (bopt.decode_tokens == 0U) {
            throw std::invalid_argument("--decode-tokens must be >= 1");
        }
        if (bopt.repeats == 0U) { throw std::invalid_argument("--repeats must be >= 1"); }
        if (bopt.profile_measured) {
            if (bopt.repeats != 1U || bopt.prompt_tokens.size() != 1U || bopt.batches.size() != 1U) {
                throw std::invalid_argument(
                    "--profile-measured requires --repeats 1 and a single (prompt-tokens, batch) point");
            }
        }
        // Cache defaults on. Only an explicit TOML or CLI setting can disable it.
        if (bopt.prefix_hit_ratio > 0.0 && !dcfg.rank0_options.enable_prefix_cache) {
            throw std::invalid_argument(
                std::string("--prefix-hit-ratio > 0 conflicts with ") +
                (cli_prefix_cache ? "--prefix-cache false" : "[engine] prefix_cache = false"));
        }
        if (!bopt.ignore_eos.has_value()) {
            bopt.ignore_eos = (bopt.input_mode == InputMode::Synthetic);
        }

        ninfer::log::set_level(ninfer::log::parse_level(launch.log_level));
        ninfer::log::set_format(ninfer::log::parse_format(launch.log_format));

        const std::string artifact = dcfg.rank0_options.artifact_path;
        if (artifact.empty() || !std::filesystem::exists(artifact)) {
            throw std::runtime_error("valid --artifact path is required");
        }

        const auto boot_t0 = SteadyClock::now();
        ninfer::runtime::register_builtin_models();
        ninfer::runtime::normalize_model_parallel_config(artifact, dcfg.rank0_options.parallel);
        const auto topo = ninfer::runtime::resolve_launch_topology(
            dcfg, cli_device, launch.ranks_per_node_explicit);
        dcfg.rank0_options.memory.validate();

        const std::int32_t rank0_dev = static_cast<std::int32_t>(topo.rank(0).device_id);
        const auto t_fab0            = SteadyClock::now();
        const auto& fabric           = ninfer::probe_device_fabric(rank0_dev);
        const auto dev_env           = ninfer::query_device_environment(rank0_dev);
        const double fabric_ms       = ms_since(t_fab0);

        std::unique_ptr<ninfer::model::ModelInstance> single_instance;
        std::unique_ptr<ninfer::distributed::DistributedExecutionDriver> dist_driver;
        ninfer::model::ExecutionBackend* exec_backend = nullptr;
        ninfer::model::ModelInstance* local_inst      = nullptr;
        ninfer::distributed::Rank0StartupReport startup;

        if (topo.world_size() > 1U) {
            dist_driver        = std::make_unique<ninfer::distributed::DistributedExecutionDriver>(
                dcfg, [](const ninfer::model::ModelLoadOptions& opt) {
                    return ninfer::runtime::load_model_instance(opt);
                });
            startup       = dist_driver->rank0_startup();
            exec_backend  = dist_driver.get();
            local_inst    = dist_driver->local_instance();
        } else {
            const auto t_load0 = SteadyClock::now();
            single_instance    = ninfer::runtime::load_model_instance(dcfg.rank0_options);
            startup.model_load_ms = ms_since(t_load0);
            if (dcfg.rank0_options.enable_warmup) {
                startup.warmup =
                    single_instance->warmup(ninfer::model::ModelWarmupOptions{.enabled = true});
            }
            exec_backend = &single_instance->execution_backend();
            local_inst   = single_instance.get();
        }

        const auto& desc = local_inst->descriptor();
        ninfer::engine::EngineRuntimeConfig rcfg{};
        rcfg.engine = ninfer::runtime::build_engine_config(*local_inst, eng_overrides);
        rcfg.engine.scheduler.max_prefill_wait_steps =
            launch.serving.engine.scheduler.max_prefill_wait_steps;
        rcfg.engine.scheduler.max_consecutive_prefill_steps =
            launch.serving.engine.scheduler.max_consecutive_prefill_steps;
        rcfg.engine.enable_step_timing = bopt.step_timing;
        if (dist_driver) rcfg.engine.vision_transfer = dist_driver->vision_transfer();

        ninfer::obs::BootReport boot{};
        boot.binary        = "ninfer-bench";
        boot.instance_id   = "bench-0";
        boot.role          = "unified";
        boot.device_id     = rank0_dev;
        boot.device_name   = !desc.device_name.empty() ? desc.device_name : dev_env.gpu_name;
        boot.compute_capability = desc.compute_capability;
        boot.unified_memory     = desc.shared_physical_memory;
        boot.numa_node          = fabric.numa_node;
        boot.rdma_hca_count     = static_cast<std::uint32_t>(fabric.rdma_hcas.size());
        boot.comm_backend       = dcfg.rank0_options.comm_backend;
        boot.world_size         = topo.world_size();
        boot.tp_size            = topo.config.tp_size;
        boot.pp_size            = topo.config.pp_size;
        boot.dp_size            = topo.config.dp_size;
        boot.cp_size            = topo.config.resolved_kv_cp();
        boot.ep_size            = topo.config.ep_size;
        boot.etp_size           = topo.config.etp_size;
        boot.model_id =
            launch.serving.model_id.empty() ? desc.model_id : launch.serving.model_id;
        boot.architecture               = desc.architecture;
        boot.artifact_path              = artifact;
        boot.artifact_bytes             = static_cast<std::size_t>(std::filesystem::file_size(artifact));
        ninfer::runtime::populate_model_boot_report(boot, desc, startup);
        boot.speculative_adaptive = eng_overrides.spec_adaptive;
        boot.max_batch_size       = rcfg.engine.scheduler.max_batch_size;
        boot.fabric_probe_ms      = fabric_ms;
        boot.total_boot_ms        = ms_since(boot_t0);

        std::vector<ninfer::TokenId> fixed_real_prompt;
        if (bopt.input_mode != InputMode::Synthetic) {
            const auto& factory = ninfer::frontend::FrontendRegistry::instance().get(
                launch.family_override.empty() ? desc.frontend_family : launch.family_override);
            auto fe = factory.create(
                ninfer::runtime::build_frontend_config(desc, factory, boot.model_id, fe_opts));
            ninfer::protocol::CanonicalRequest creq{};
            if (bopt.input_mode == InputMode::Messages) {
                if (bopt.messages_file.empty()) {
                    throw std::invalid_argument("--input-mode messages requires --messages-file");
                }
                creq = ninfer::protocol::parse_openai_chat_request(read_file_text(bopt.messages_file));
            } else {
                const std::string ptxt =
                    !bopt.prompt_file.empty() ? read_file_text(bopt.prompt_file) : bopt.prompt_text;
                if (ptxt.empty()) {
                    throw std::invalid_argument(
                        "--input-mode prompt requires --prompt or --prompt-file");
                }
                creq.api   = ninfer::protocol::ApiFormat::OpenAiChat;
                creq.model = boot.model_id;
                creq.messages.push_back(ninfer::protocol::ChatMessage{.role = "user", .content = ptxt});
            }
            auto prepared     = fe->prepare_prompt(creq);
            fixed_real_prompt = std::move(prepared.token_ids);
            bopt.prompt_tokens = {static_cast<std::uint32_t>(fixed_real_prompt.size())};
        }

        BenchStepObserver observer;
        BatchWaiter waiter;
        LocalTransferSubmitter transfers(*exec_backend);
        ninfer::engine::EngineRuntime runtime(rcfg, *exec_backend, nullptr, &transfers, &observer);
        runtime.set_event_callback(
            [&waiter](std::vector<ninfer::engine::RequestDeltaEvent> evs) {
                waiter.on_events(std::move(evs));
            });
        runtime.start();

        const std::uint32_t vocab_size =
            desc.model_spec.vocab_size > 0U ? desc.model_spec.vocab_size : 151936U;
        std::uint64_t run_counter = 1ULL;

        auto make_sampling = [&](std::uint64_t seed) {
            ninfer::model::SamplingConfig sc{};
            sc.temperature      = bopt.temperature;
            sc.top_p            = bopt.top_p;
            sc.top_k            = bopt.top_k;
            sc.presence_penalty = bopt.presence_penalty;
            sc.return_logprobs  = bopt.logprobs > 0U;
            sc.top_logprobs     = bopt.logprobs;
            sc.seed             = seed;
            sc.ignore_eos       = *bopt.ignore_eos;
            return sc;
        };

        auto run_wave = [&](std::uint32_t prompt_len, std::uint32_t batch_size, bool measured,
                            bool profile_this, std::uint32_t rep_idx) -> RepeatStats {
            const std::uint64_t wave_tag = run_counter++;
            std::vector<ninfer::TokenId> shared_prefix;
            if (bopt.prefix_hit_ratio > 0.0 && bopt.input_mode == InputMode::Synthetic) {
                const auto shared_len =
                    static_cast<std::uint32_t>(std::floor(prompt_len * bopt.prefix_hit_ratio));
                if (shared_len > 0U) {
                    shared_prefix = make_synthetic_tokens(shared_len, vocab_size,
                                                          bopt.seed ^ (wave_tag * 0x10001ULL));
                    // Prime prefix cache outside measurement and profiler range.
                    ninfer::engine::RequestSpec prime{};
                    prime.prompt_tokens = shared_prefix;
                    prime.prompt_tokens.push_back(
                        make_synthetic_tokens(1U, vocab_size, wave_tag + 99991ULL)[0]);
                    prime.max_output_tokens = 1U;
                    prime.sampling          = make_sampling(bopt.seed + wave_tag);
                    prime.sampling.ignore_eos = true;
                    prime.arrival_ns          = steady_now_ns();
                    waiter.reset(1U);
                    (void)runtime.submit(std::move(prime));
                    waiter.wait_all();
                }
            }

            std::vector<ninfer::engine::RequestSpec> specs;
            specs.reserve(batch_size);
            for (std::uint32_t b = 0; b < batch_size; ++b) {
                ninfer::engine::RequestSpec sp{};
                if (bopt.input_mode == InputMode::Synthetic) {
                    const std::uint32_t rem =
                        prompt_len > shared_prefix.size()
                            ? (prompt_len - static_cast<std::uint32_t>(shared_prefix.size()))
                            : 0U;
                    sp.prompt_tokens.reserve(prompt_len);
                    sp.prompt_tokens.insert(sp.prompt_tokens.end(), shared_prefix.begin(),
                                            shared_prefix.end());
                    auto suffix = make_synthetic_tokens(
                        rem, vocab_size,
                        bopt.seed ^ (wave_tag * 0x9e3779b1ULL) ^ (static_cast<std::uint64_t>(b) * 0x7f4a7c15ULL));
                    sp.prompt_tokens.insert(sp.prompt_tokens.end(), suffix.begin(), suffix.end());
                } else {
                    sp.prompt_tokens = fixed_real_prompt;
                }
                sp.max_output_tokens = bopt.decode_tokens;
                sp.sampling          = make_sampling(bopt.seed + wave_tag * 37ULL + b);
                sp.arrival_ns        = steady_now_ns();
                specs.push_back(std::move(sp));
            }

            waiter.reset(batch_size);
            if (measured) { observer.reset_and_begin(); }
            if (profile_this) {
                ninfer::device_synchronize(rank0_dev);
                ninfer::profiler_start();
            }

            const auto t0 = SteadyClock::now();
            {
                std::optional<ninfer::nvtx::ScopedRange> nvtx_scope;
                if (measured) {
                    nvtx_scope.emplace(ninfer::nvtx::Name::Generate,
                                       ninfer::nvtx::Category::Runtime,
                                       (static_cast<std::uint64_t>(prompt_len) << 16) | batch_size);
                }
                for (auto& sp : specs) { (void)runtime.submit(std::move(sp)); }
                waiter.wait_all();
            }
            const double wall_ms = ms_since(t0);

            if (profile_this) {
                ninfer::device_synchronize(rank0_dev);
                ninfer::profiler_stop();
            }
            if (!measured) return {};
            observer.stop();
            std::uint64_t computed = 0;
            std::uint64_t cached = 0;
            for (const auto& [rid, ev] : waiter.done_events) {
                const auto it = waiter.cached_tokens.find(rid);
                if (it != waiter.cached_tokens.end()) cached += it->second;
                if (ev.metrics) computed += ev.metrics->computed_prefill_tokens;
            }
            auto stats = ninfer::bench::summarize_steps(observer.records(), batch_size, computed,
                                                        bopt.decode_tokens <= 1U);
            stats.repeat_index = rep_idx;
            stats.wall_time_ms = wall_ms;
            stats.cached_prompt_tokens = cached;
            stats.preemptions = observer.preemptions();
            stats.peak_kv_utilization = runtime.snapshot().kv_pressure.peak_utilization;
            return stats;
        };

        std::fprintf(stdout,
                     "\nNInfer Engine Direct Benchmark (`%s` | %s | kv=%s | spec=%s K=%u | free=%.2f GiB)\n",
                     boot.model_id.c_str(), boot.device_name.c_str(), boot.kv_quant.c_str(),
                     boot.speculative_mode.c_str(), boot.draft_tokens,
                     static_cast<double>(boot.device_free_post_boot_bytes) / (1024.0 * 1024.0 * 1024.0));
        std::fprintf(stdout,
                     "%-8s %-6s %-6s %-8s %-11s %-10s %-11s %-10s %-8s %-8s %-9s\n",
                     "Prompt", "Decode", "Batch", "Cached", "Prefill(t/s)", "StepP50ms",
                     "Steady(t/s)", "CadenceMs", "MeanAcc%", "Tok/Rnd", "Wall(ms)");

        const auto free_before = ninfer::device_memory_snapshot(rank0_dev).cuda_free_bytes;
        std::vector<PointAggregate> results;
        for (std::uint32_t plen : bopt.prompt_tokens) {
            for (std::uint32_t bsz : bopt.batches) {
                for (std::uint32_t w = 0; w < bopt.warmup_rounds; ++w) {
                    (void)run_wave(plen, bsz, /*measured=*/false, /*profile_this=*/false, w);
                }
                PointAggregate pt{};
                pt.prompt_tokens = plen;
                pt.decode_tokens = bopt.decode_tokens;
                pt.batch_size    = bsz;
                for (std::uint32_t r = 0; r < bopt.repeats; ++r) {
                    pt.repeats.push_back(
                        run_wave(plen, bsz, /*measured=*/true, bopt.profile_measured, r));
                }
                std::fprintf(stdout,
                             "%-8u %-6u %-6u %-8s %-11s %-10s %-11s %-10s %-8s %-8s %-9s\n",
                             plen, bopt.decode_tokens, bsz,
                             display_value(pt.mean(&RepeatStats::cached_prompt_tokens), 0).c_str(),
                             display_value(pt.mean(&RepeatStats::prefill_tokens_per_second), 1).c_str(),
                             display_value(pt.mean(&RepeatStats::step_latency_p50_ms), 2).c_str(),
                             display_value(pt.mean(&RepeatStats::steady_decode_tokens_per_second), 1).c_str(),
                             display_value(pt.mean(&RepeatStats::steady_cadence_ms), 2).c_str(),
                             display_value(pt.mean(&RepeatStats::speculative_acceptance_rate), 1, 100).c_str(),
                             display_value(pt.mean(&RepeatStats::tokens_per_round), 2).c_str(),
                             display_value(pt.mean(&RepeatStats::wall_time_ms), 1).c_str());
                std::fflush(stdout);
                results.push_back(std::move(pt));
            }
        }

        if (bopt.step_timing) {
            std::fprintf(stdout,
                         "\nStep Timing Breakdown (mean / p50 / p95):\n"
                         "%-8s %-6s %-6s %-7s %-19s %-19s %-19s %-8s %-15s %-15s %-15s %-15s\n",
                         "Prompt", "Decode", "Batch", "Samples", "Cadence(ms)", "GpuAct(ms)",
                         "Bubble(ms)", "GpuUtil", "Poll(us)", "Sched(us)", "Wire(us)", "Launch(us)");
            auto fmt_ms = [](const ninfer::obs::TimingMetricStats& m) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.2f/%.2f/%.2f", m.mean_ms, m.p50_ms, m.p95_ms);
                return std::string(buf);
            };
            auto fmt_us = [](const ninfer::obs::TimingMetricStats& m) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.0f/%.0f/%.0f", m.mean_us(), m.p50_us(),
                              m.p95_us());
                return std::string(buf);
            };
            for (const auto& pt : results) {
                const auto st = pt.mean_step_timing();
                if (!st.has_value()) {
                    std::fprintf(stdout, "%-8u %-6u %-6u %-7s -\n", pt.prompt_tokens,
                                 pt.decode_tokens, pt.batch_size, "0");
                    continue;
                }
                char util_buf[32];
                std::snprintf(util_buf, sizeof(util_buf), "%.1f%%", st->gpu_utilization_pct);
                std::fprintf(stdout,
                             "%-8u %-6u %-6u %-7llu %-19s %-19s %-19s %-8s %-15s %-15s %-15s %-15s\n",
                             pt.prompt_tokens, pt.decode_tokens, pt.batch_size,
                             static_cast<unsigned long long>(st->samples),
                             fmt_ms(st->cadence).c_str(), fmt_ms(st->gpu_active).c_str(),
                             fmt_ms(st->host_bubble).c_str(), util_buf,
                             fmt_us(st->poll_commit).c_str(), fmt_us(st->schedule_prep).c_str(),
                             fmt_us(st->control_wire).c_str(), fmt_us(st->stage_launch).c_str());
            }
            std::fflush(stdout);
        }

        const auto free_after = ninfer::device_memory_snapshot(rank0_dev).cuda_free_bytes;
        std::fprintf(stdout, "Device free bytes before and after benchmark: %zu %zu\n", free_before,
                     free_after);
        runtime.stop();
        if (!bopt.json_out.empty()) { write_json_report(bopt.json_out, boot, bopt, results); }
        if (!bopt.csv_out.empty()) { write_csv_report(bopt.csv_out, results); }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ninfer-bench fatal error: %s\n", ex.what());
        return 1;
    }
}
