#include "common/runtime_assembly.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/core/nvtx.h"
#include "ninfer/core/telemetry.h"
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

std::vector<std::uint32_t> parse_u32_csv(std::string_view s) {
    std::vector<std::uint32_t> out;
    std::size_t p = 0;
    while (p < s.size()) {
        auto c = s.find(',', p);
        if (c == std::string_view::npos) { c = s.size(); }
        if (c > p) {
            out.push_back(static_cast<std::uint32_t>(std::stoul(std::string(s.substr(p, c - p)))));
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

double percentile(std::vector<double> vals, double pct) {
    if (vals.empty()) { return 0.0; }
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1U) { return vals[0]; }
    const double pos  = static_cast<double>(vals.size() - 1U) * (pct / 100.0);
    const auto lo     = static_cast<std::size_t>(std::floor(pos));
    const auto hi     = std::min(vals.size() - 1U, lo + 1U);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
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

struct RepeatStats {
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t decode_tokens           = 0;
    std::uint32_t batch_size              = 1;
    std::uint32_t repeat_index            = 0;
    double wall_time_ms                   = 0.0;
    std::uint64_t prefill_steps           = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t cached_prompt_tokens    = 0;
    double prefill_time_ms                = 0.0;
    double prefill_tok_s                  = 0.0;
    std::uint64_t decode_steps            = 0;
    std::uint64_t committed_decode_tokens = 0;
    double step_latency_mean_ms           = 0.0;
    double step_latency_p50_ms            = 0.0;
    double step_latency_p95_ms            = 0.0;
    double step_latency_p99_ms            = 0.0;
    double step_latency_min_ms            = 0.0;
    double step_latency_max_ms            = 0.0;
    std::uint64_t steady_steps            = 0;
    double steady_decode_tok_s            = 0.0;
    double steady_step_cadence_ms         = 0.0;
    std::uint64_t drafted_tokens          = 0;
    std::uint64_t accepted_tokens         = 0;
    double spec_acceptance                = 0.0;
    double tokens_per_round               = 1.0;
    double peak_kv_utilization            = 0.0;
    std::uint64_t preemptions             = 0;
};

struct PointAggregate {
    std::uint32_t prompt_tokens = 0;
    std::uint32_t decode_tokens = 0;
    std::uint32_t batch_size    = 1;
    std::vector<RepeatStats> repeats;

    [[nodiscard]] double mean_field(double RepeatStats::*field) const {
        if (repeats.empty()) { return 0.0; }
        double s = 0.0;
        for (const auto& r : repeats) { s += r.*field; }
        return s / static_cast<double>(repeats.size());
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
                 "  --ngram-placement <auto|device|host|disk>  N-gram table placement (default: auto)\n"
                 "  --rdma-hcas <csv>                         Comma-separated RDMA HCAs\n"
                 "  --warmup <0|1|true|false>                 Enable model graph/kernel startup warmup (default: 1)\n"
                 "  --repeats <N>                             Measured rounds per point (default: 3)\n"
                 "  --profile-measured                        Gate cudaProfilerStart/Stop + NVTX on 1 single point\n"
                 "  --temperature <f> / --top-p <f> / --top-k <N> / --presence-penalty <f> / --seed <u64>\n"
                 "  --logprobs <N>                           Return top N log probabilities (0 disables)\n"
                 "  --json-out <path>                         Write structured JSON report\n"
                 "  --csv-out <path>                          Write summary CSV\n"
                 "  --device-headroom <auto|SZ>  Target free device memory (default auto, 0 disables)\n"
                 "  --host-headroom <auto|SZ>    Target free host memory (default auto, 0 disables)\n"
                 "  --device-memory-budget <SZ>  Explicit process device memory ceiling\n"
                 "  --media-cache <auto|SZ>      Rank 0 media cache (auto 512 MiB discrete, 0 unified or text-only)\n"
                 "  (All standard ninfer-serve model/kv/speculative/graph/memory/parallel flags are supported.)\n");
}

RepeatStats compute_repeat_stats(std::uint32_t prompt_len, std::uint32_t decode_len,
                                 std::uint32_t batch_size, std::uint32_t repeat_idx,
                                 double wall_ms, const BenchStepObserver& obs,
                                 const BatchWaiter& waiter, double peak_kv_util) {
    RepeatStats st{};
    st.prompt_tokens       = prompt_len;
    st.decode_tokens       = decode_len;
    st.batch_size          = batch_size;
    st.repeat_index        = repeat_idx;
    st.wall_time_ms        = wall_ms;
    st.preemptions         = obs.preemptions();
    st.peak_kv_utilization = peak_kv_util;

    for (const auto& [rid, ev] : waiter.done_events) {
        auto it = waiter.cached_tokens.find(rid);
        if (it != waiter.cached_tokens.end()) { st.cached_prompt_tokens += it->second; }
        if (ev.metrics.has_value()) {
            st.computed_prefill_tokens += ev.metrics->computed_prefill_tokens;
        }
    }

    std::uint64_t prefill_ns        = 0;
    std::uint64_t prefill_toks_step = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> prefill_intervals;
    std::vector<double> decode_lat_ms;
    std::uint32_t last_pure_batch   = 0;
    std::uint64_t last_pure_ns      = 0;
    std::uint64_t steady_tokens     = 0;
    std::uint64_t steady_ns         = 0;
    std::uint64_t spec_rounds       = 0;

    for (const auto& rec : obs.records()) {
        const std::uint64_t elapsed_ns =
            (rec.committed_ns >= rec.submitted_ns) ? (rec.committed_ns - rec.submitted_ns) : 0ULL;
        if (rec.kind == ninfer::obs::StepKind::Prefill) {
            ++st.prefill_steps;
            if (rec.committed_ns > rec.submitted_ns) {
                prefill_intervals.emplace_back(rec.submitted_ns, rec.committed_ns);
            }
            prefill_toks_step += rec.input_tokens;
            last_pure_batch = 0;
            last_pure_ns    = 0;
        } else {
            ++st.decode_steps;
            st.committed_decode_tokens += rec.committed_decode_tokens;
            st.drafted_tokens += rec.drafted_tokens;
            st.accepted_tokens += rec.accepted_tokens;
            if (rec.kind == ninfer::obs::StepKind::SpeculativeVerify) {
                spec_rounds += rec.active_rows;
            }
            decode_lat_ms.push_back(static_cast<double>(elapsed_ns) / 1.0e6);

            if (rec.pure_decode && !rec.preemption_occurred && rec.active_rows == batch_size) {
                if (last_pure_batch == batch_size && rec.committed_ns > last_pure_ns) {
                    ++st.steady_steps;
                    steady_tokens += rec.committed_decode_tokens;
                    steady_ns += (rec.committed_ns - last_pure_ns);
                }
                last_pure_batch = rec.active_rows;
                last_pure_ns    = rec.committed_ns;
            } else {
                last_pure_batch = 0;
                last_pure_ns    = 0;
            }
        }
    }

    if (!prefill_intervals.empty()) {
        std::sort(prefill_intervals.begin(), prefill_intervals.end());
        std::uint64_t cur_s = prefill_intervals[0].first;
        std::uint64_t cur_e = prefill_intervals[0].second;
        for (std::size_t i = 1; i < prefill_intervals.size(); ++i) {
            if (prefill_intervals[i].first <= cur_e) {
                cur_e = std::max(cur_e, prefill_intervals[i].second);
            } else {
                prefill_ns += (cur_e - cur_s);
                cur_s = prefill_intervals[i].first;
                cur_e = prefill_intervals[i].second;
            }
        }
        prefill_ns += (cur_e - cur_s);
    }

    if (st.computed_prefill_tokens == 0U) { st.computed_prefill_tokens = prefill_toks_step; }
    st.prefill_time_ms = static_cast<double>(prefill_ns) / 1.0e6;
    if (prefill_ns > 0U) {
        st.prefill_tok_s =
            static_cast<double>(st.computed_prefill_tokens) * 1.0e9 / static_cast<double>(prefill_ns);
    }
    if (!decode_lat_ms.empty()) {
        double sum = 0.0;
        for (double v : decode_lat_ms) { sum += v; }
        st.step_latency_mean_ms = sum / static_cast<double>(decode_lat_ms.size());
        st.step_latency_min_ms  = *std::min_element(decode_lat_ms.begin(), decode_lat_ms.end());
        st.step_latency_max_ms  = *std::max_element(decode_lat_ms.begin(), decode_lat_ms.end());
        st.step_latency_p50_ms  = percentile(decode_lat_ms, 50.0);
        st.step_latency_p95_ms  = percentile(decode_lat_ms, 95.0);
        st.step_latency_p99_ms  = percentile(decode_lat_ms, 99.0);
    }
    if (steady_ns > 0U && st.steady_steps > 0U) {
        st.steady_decode_tok_s =
            static_cast<double>(steady_tokens) * 1.0e9 / static_cast<double>(steady_ns);
        st.steady_step_cadence_ms =
            static_cast<double>(steady_ns) / 1.0e6 / static_cast<double>(st.steady_steps);
    }
    if (st.drafted_tokens > 0U) {
        st.spec_acceptance =
            static_cast<double>(st.accepted_tokens) / static_cast<double>(st.drafted_tokens);
    }
    if (spec_rounds > 0U) {
        st.tokens_per_round =
            1.0 + static_cast<double>(st.accepted_tokens) / static_cast<double>(spec_rounds);
    } else if (st.decode_steps > 0U) {
        st.tokens_per_round = 1.0;
    }
    return st;
}

void write_json_report(const std::string& path, const ninfer::obs::BootReport& boot,
                       const BenchCliOptions& bopt, const std::vector<PointAggregate>& points) {
    std::string out;
    out.reserve(16384U);
    ninfer::json::Writer w(out);
    w.begin_obj();
    w.key("schema_version");
    w.val_u64(1);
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
    w.begin_arr();
    for (const auto& pt : points) {
        w.begin_obj();
        w.key("prompt_tokens");
        w.val_u64(pt.prompt_tokens);
        w.key("decode_tokens");
        w.val_u64(pt.decode_tokens);
        w.key("batch");
        w.val_u64(pt.batch_size);
        w.key("summary");
        w.begin_obj();
        w.key("wall_time_ms");
        w.val_f64(pt.mean_field(&RepeatStats::wall_time_ms));
        w.key("prefill_time_ms");
        w.val_f64(pt.mean_field(&RepeatStats::prefill_time_ms));
        w.key("prefill_tok_s");
        w.val_f64(pt.mean_field(&RepeatStats::prefill_tok_s));
        w.key("step_latency_mean_ms");
        w.val_f64(pt.mean_field(&RepeatStats::step_latency_mean_ms));
        w.key("step_latency_p50_ms");
        w.val_f64(pt.mean_field(&RepeatStats::step_latency_p50_ms));
        w.key("step_latency_p95_ms");
        w.val_f64(pt.mean_field(&RepeatStats::step_latency_p95_ms));
        w.key("step_latency_p99_ms");
        w.val_f64(pt.mean_field(&RepeatStats::step_latency_p99_ms));
        w.key("steady_decode_tok_s");
        w.val_f64(pt.mean_field(&RepeatStats::steady_decode_tok_s));
        w.key("steady_step_cadence_ms");
        w.val_f64(pt.mean_field(&RepeatStats::steady_step_cadence_ms));
        w.key("spec_acceptance");
        w.val_f64(pt.mean_field(&RepeatStats::spec_acceptance));
        w.key("tokens_per_round");
        w.val_f64(pt.mean_field(&RepeatStats::tokens_per_round));
        w.key("peak_kv_utilization");
        w.val_f64(pt.mean_field(&RepeatStats::peak_kv_utilization));
        w.end_obj();

        w.key("repeats");
        w.begin_arr();
        for (const auto& r : pt.repeats) {
            w.begin_obj();
            w.key("repeat");
            w.val_u64(r.repeat_index);
            w.key("wall_time_ms");
            w.val_f64(r.wall_time_ms);
            w.key("prefill_steps");
            w.val_u64(r.prefill_steps);
            w.key("computed_prefill_tokens");
            w.val_u64(r.computed_prefill_tokens);
            w.key("cached_prompt_tokens");
            w.val_u64(r.cached_prompt_tokens);
            w.key("prefill_time_ms");
            w.val_f64(r.prefill_time_ms);
            w.key("prefill_tok_s");
            w.val_f64(r.prefill_tok_s);
            w.key("decode_steps");
            w.val_u64(r.decode_steps);
            w.key("committed_decode_tokens");
            w.val_u64(r.committed_decode_tokens);
            w.key("step_latency_mean_ms");
            w.val_f64(r.step_latency_mean_ms);
            w.key("step_latency_p50_ms");
            w.val_f64(r.step_latency_p50_ms);
            w.key("step_latency_p95_ms");
            w.val_f64(r.step_latency_p95_ms);
            w.key("step_latency_p99_ms");
            w.val_f64(r.step_latency_p99_ms);
            w.key("step_latency_min_ms");
            w.val_f64(r.step_latency_min_ms);
            w.key("step_latency_max_ms");
            w.val_f64(r.step_latency_max_ms);
            w.key("steady_steps");
            w.val_u64(r.steady_steps);
            w.key("steady_decode_tok_s");
            w.val_f64(r.steady_decode_tok_s);
            w.key("steady_step_cadence_ms");
            w.val_f64(r.steady_step_cadence_ms);
            w.key("drafted_tokens");
            w.val_u64(r.drafted_tokens);
            w.key("accepted_tokens");
            w.val_u64(r.accepted_tokens);
            w.key("spec_acceptance");
            w.val_f64(r.spec_acceptance);
            w.key("tokens_per_round");
            w.val_f64(r.tokens_per_round);
            w.key("peak_kv_utilization");
            w.val_f64(r.peak_kv_utilization);
            w.key("preemptions");
            w.val_u64(r.preemptions);
            w.end_obj();
        }
        w.end_arr();
        w.end_obj();
    }
    w.end_arr();
    w.end_obj();
    out.push_back('\n');

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { throw std::runtime_error("failed to write --json-out: " + path); }
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
}

void write_csv_report(const std::string& path, const std::vector<PointAggregate>& points) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { throw std::runtime_error("failed to write --csv-out: " + path); }
    f << "prompt_tokens,decode_tokens,batch,repeats,cached_prompt_tokens,computed_prefill_tokens,"
         "prefill_ms,prefill_tok_s,decode_step_p50_ms,decode_step_p95_ms,steady_cadence_ms,"
         "steady_decode_tok_s,spec_acceptance,tokens_per_round,wall_ms,peak_kv_util,preemptions\n";
    for (const auto& pt : points) {
        std::uint64_t cached_sum   = 0;
        std::uint64_t computed_sum = 0;
        std::uint64_t preempt_sum  = 0;
        for (const auto& r : pt.repeats) {
            cached_sum += r.cached_prompt_tokens;
            computed_sum += r.computed_prefill_tokens;
            preempt_sum += r.preemptions;
        }
        const auto n = std::max<std::size_t>(1U, pt.repeats.size());
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%u,%u,%u,%zu,%llu,%llu,%.3f,%.2f,%.3f,%.3f,%.3f,%.2f,%.4f,%.3f,%.3f,%.4f,%llu\n",
                      pt.prompt_tokens, pt.decode_tokens, pt.batch_size, pt.repeats.size(),
                      static_cast<unsigned long long>(cached_sum / n),
                      static_cast<unsigned long long>(computed_sum / n),
                      pt.mean_field(&RepeatStats::prefill_time_ms),
                      pt.mean_field(&RepeatStats::prefill_tok_s),
                      pt.mean_field(&RepeatStats::step_latency_p50_ms),
                      pt.mean_field(&RepeatStats::step_latency_p95_ms),
                      pt.mean_field(&RepeatStats::steady_step_cadence_ms),
                      pt.mean_field(&RepeatStats::steady_decode_tok_s),
                      pt.mean_field(&RepeatStats::spec_acceptance),
                      pt.mean_field(&RepeatStats::tokens_per_round),
                      pt.mean_field(&RepeatStats::wall_time_ms),
                      pt.mean_field(&RepeatStats::peak_kv_utilization),
                      static_cast<unsigned long long>(preempt_sum));
        f << buf;
    }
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

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--config" && i + 1 < argc) { config_path = argv[++i]; }
        if (arg == "--deployment" && i + 1 < argc) { deployment_path = argv[++i]; }
    }

    try {
        if (!config_path.empty()) { ninfer::runtime::load_serve_toml(config_path, launch); }
        if (!deployment_path.empty()) {
            auto dep = ninfer::distributed::load_deployment_toml(deployment_path);
            launch.driver.rank0_options.parallel = dep.parallel;
            launch.driver.deployment             = std::move(dep);
        }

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
                bopt.prompt_tokens = parse_u32_csv(next());
            } else if (arg == "--decode-tokens") {
                bopt.decode_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--batch") {
                bopt.batches = parse_u32_csv(next());
            } else if (arg == "--ignore-eos") {
                bopt.ignore_eos = ninfer::runtime::parse_bool_flag(arg, next());
            } else if (arg == "--prefix-hit-ratio") {
                bopt.prefix_hit_ratio = std::stod(std::string(next()));
                if (!(bopt.prefix_hit_ratio >= 0.0 && bopt.prefix_hit_ratio < 1.0)) {
                    throw std::invalid_argument("--prefix-hit-ratio must be in [0.0, 1.0)");
                }

            } else if (arg == "--repeats") {
                bopt.repeats = static_cast<std::uint32_t>(std::stoul(std::string(next())));
            } else if (arg == "--profile-measured") {
                bopt.profile_measured = true;
            } else if (arg == "--temperature") {
                bopt.temperature = std::stof(std::string(next()));
            } else if (arg == "--top-p") {
                bopt.top_p = std::stof(std::string(next()));
            } else if (arg == "--top-k") {
                bopt.top_k = std::stoi(std::string(next()));
            } else if (arg == "--presence-penalty") {
                bopt.presence_penalty = std::stof(std::string(next()));
            } else if (arg == "--seed") {
                bopt.seed = std::stoull(std::string(next()));
            } else if (arg == "--logprobs") {
                bopt.logprobs = static_cast<std::uint32_t>(std::stoul(std::string(next())));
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
                eng_overrides.min_pp_chunk_tokens =
                    static_cast<std::uint32_t>(std::stoul(std::string(next())));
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
        const auto topo = ninfer::runtime::resolve_launch_topology(dcfg, cli_device);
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
        ninfer::model::ModelWarmupReport warmup_rep{};
        double model_load_ms = 0.0;

        if (topo.world_size() > 1U) {
            const auto t_load0 = SteadyClock::now();
            dist_driver        = std::make_unique<ninfer::distributed::DistributedExecutionDriver>(
                dcfg, [](const ninfer::model::ModelLoadOptions& opt) {
                    return ninfer::runtime::load_model_instance(opt);
                });
            model_load_ms = ms_since(t_load0);
            exec_backend  = dist_driver.get();
            local_inst    = dist_driver->local_instance();
        } else {
            const auto t_load0 = SteadyClock::now();
            single_instance    = ninfer::runtime::load_model_instance(dcfg.rank0_options);
            model_load_ms      = ms_since(t_load0);
            if (dcfg.rank0_options.enable_warmup) {
                warmup_rep =
                    single_instance->warmup(ninfer::model::ModelWarmupOptions{.enabled = true});
            }
            exec_backend = &single_instance->execution_backend();
            local_inst   = single_instance.get();
        }

        const auto& desc = local_inst->descriptor();
        ninfer::engine::EngineRuntimeConfig rcfg{};
        rcfg.engine = ninfer::runtime::build_engine_config(*local_inst, eng_overrides);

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
        boot.adp_size           = topo.config.adp_size;
        boot.cp_size            = topo.config.resolved_kv_cp();
        boot.ep_size            = topo.config.ep_size;
        boot.etp_size           = topo.config.etp_size;
        boot.model_id =
            launch.serving.model_id.empty() ? desc.model_id : launch.serving.model_id;
        boot.architecture               = desc.architecture;
        boot.artifact_path              = artifact;
        boot.artifact_bytes             = static_cast<std::size_t>(std::filesystem::file_size(artifact));
        boot.kv_quant                   = desc.kv_quant_name;
        boot.linear_state_dtype         = desc.linear_state_dtype_name;
        boot.ple_placement              = desc.ngram_placement_name;
        boot.speculative_mode           = desc.speculative_mode_name;
        boot.draft_tokens               = desc.draft_tokens;
        boot.proposal_head              = desc.proposal_head_name;
        boot.speculative_adaptive       = eng_overrides.spec_adaptive;
        boot.graph_enabled              = desc.graph_enabled;
        boot.graph_buckets              = desc.model_spec.graph_buckets;
        boot.overlap_enabled            = desc.enable_decode_overlap;
        boot.prefix_reuse_enabled       = desc.enable_prefix_cache;
        boot.vision_enabled             = desc.vision_enabled;
        boot.max_batch_size             = rcfg.engine.scheduler.max_batch_size;
        boot.max_context_tokens         = desc.effective_max_context_tokens;
        boot.prefill_chunk_tokens       = desc.max_prefill_tokens;
        const auto& mrep                = desc.memory_report;
        boot.device_total_bytes         = mrep.physical_device_total;
        boot.device_weights_bytes       = mrep.zone1_weights_device;
        boot.device_workspace_bytes     = mrep.zone2_workspace_device;
        boot.device_vision_pool_bytes   = mrep.zone2_vision_output_device;
        boot.device_arena_bytes         = mrep.zone3_device_bytes;
        boot.device_free_post_boot_bytes =
            mrep.post_warmup_reconciled ? mrep.final_device_available : mrep.initial_device_available;
        boot.kv_capacity_tokens_peak         = desc.kv_capacity_tokens_peak;
        boot.kv_capacity_tokens_at_max_batch = desc.kv_capacity_tokens_at_max_batch;
        boot.fabric_probe_ms                 = fabric_ms;
        boot.model_load_ms                   = model_load_ms;
        boot.warmup_total_ms                 = warmup_rep.total_ms;
        boot.total_boot_ms                   = ms_since(boot_t0);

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
            if (measured) { observer.stop(); }
            const auto snap = runtime.snapshot();
            return compute_repeat_stats(prompt_len, bopt.decode_tokens, batch_size, rep_idx,
                                        wall_ms, observer, waiter, snap.kv_pressure.peak_utilization);
        };

        std::fprintf(stdout,
                     "\nNInfer v2 Engine Direct Benchmark (`%s` | %s | kv=%s | spec=%s K=%u | free=%.2f GiB)\n",
                     boot.model_id.c_str(), boot.device_name.c_str(), boot.kv_quant.c_str(),
                     boot.speculative_mode.c_str(), boot.draft_tokens,
                     static_cast<double>(boot.device_free_post_boot_bytes) / (1024.0 * 1024.0 * 1024.0));
        std::fprintf(stdout,
                     "%-8s %-6s %-6s %-8s %-11s %-10s %-11s %-10s %-8s %-8s %-9s\n",
                     "Prompt", "Decode", "Batch", "Cached", "Prefill(t/s)", "StepP50ms",
                     "Steady(t/s)", "CadenceMs", "Acc(%)", "Tok/Rnd", "Wall(ms)");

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
                std::uint64_t avg_cached = 0;
                for (const auto& r : pt.repeats) { avg_cached += r.cached_prompt_tokens; }
                avg_cached /= std::max<std::size_t>(1U, pt.repeats.size());
                std::fprintf(stdout,
                             "%-8u %-6u %-6u %-8llu %-11.1f %-10.2f %-11.1f %-10.2f %-8.1f %-8.2f %-9.1f\n",
                             plen, bopt.decode_tokens, bsz,
                             static_cast<unsigned long long>(avg_cached),
                             pt.mean_field(&RepeatStats::prefill_tok_s),
                             pt.mean_field(&RepeatStats::step_latency_p50_ms),
                             pt.mean_field(&RepeatStats::steady_decode_tok_s),
                             pt.mean_field(&RepeatStats::steady_step_cadence_ms),
                             pt.mean_field(&RepeatStats::spec_acceptance) * 100.0,
                             pt.mean_field(&RepeatStats::tokens_per_round),
                             pt.mean_field(&RepeatStats::wall_time_ms));
                std::fflush(stdout);
                results.push_back(std::move(pt));
            }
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
