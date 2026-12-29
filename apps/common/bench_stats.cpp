#include "common/bench_stats.h"

#include "ninfer/json/json.h"

#include <algorithm>
#include <array>
#include <iomanip>
#include <ostream>
#include <cmath>
#include <utility>

namespace ninfer::bench {
namespace {

double percentile(std::span<const double> vals, double pct) {
    if (vals.size() == 1U) { return vals[0]; }
    const double pos  = static_cast<double>(vals.size() - 1U) * (pct / 100.0);
    const auto lo     = static_cast<std::size_t>(std::floor(pos));
    const auto hi     = std::min(vals.size() - 1U, lo + 1U);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

using Metric = std::pair<std::string_view, std::optional<double>>;

auto summary_metrics(const PointAggregate& pt) {
    return std::to_array<Metric>({
        {"cached_prompt_tokens", pt.mean(&RepeatStats::cached_prompt_tokens)},
        {"computed_prefill_tokens", pt.mean(&RepeatStats::computed_prefill_tokens)},
        {"wall_time_ms", pt.mean(&RepeatStats::wall_time_ms)},
        {"prefill_time_ms", pt.mean(&RepeatStats::prefill_time_ms)},
        {"prefill_tokens_per_second", pt.mean(&RepeatStats::prefill_tokens_per_second)},
        {"step_latency_mean_ms", pt.mean(&RepeatStats::step_latency_mean_ms)},
        {"step_latency_p50_ms", pt.mean(&RepeatStats::step_latency_p50_ms)},
        {"step_latency_p95_ms", pt.mean(&RepeatStats::step_latency_p95_ms)},
        {"step_latency_p99_ms", pt.mean(&RepeatStats::step_latency_p99_ms)},
        {"steady_cadence_ms", pt.mean(&RepeatStats::steady_cadence_ms)},
        {"steady_decode_tokens_per_second", pt.mean(&RepeatStats::steady_decode_tokens_per_second)},
        {"speculative_acceptance_rate_mean", pt.mean(&RepeatStats::speculative_acceptance_rate)},
        {"overall_speculative_acceptance_rate", pt.overall_speculative_acceptance_rate()},
        {"tokens_per_round", pt.mean(&RepeatStats::tokens_per_round)},
        {"peak_kv_utilization", pt.mean(&RepeatStats::peak_kv_utilization)},
    });
}

void write_metric(json::Writer& w, std::string_view name, std::optional<double> value) {
    w.key(name);
    if (value)
        w.val_f64(*value);
    else
        w.val_null();
}

std::uint64_t total_preemptions(const PointAggregate& pt) {
    std::uint64_t count = 0;
    for (const auto& r : pt.repeats) count += r.preemptions;
    return count;
}

} // namespace

std::optional<double> PointAggregate::overall_speculative_acceptance_rate() const {
    std::uint64_t accepted = 0, drafted = 0;
    for (const auto& r : repeats) {
        accepted += r.accepted_tokens;
        drafted += r.drafted_tokens;
    }
    if (!drafted) return std::nullopt;
    return static_cast<double>(accepted) / static_cast<double>(drafted);
}

std::optional<obs::StepTimingSummary> PointAggregate::mean_step_timing() const {
    obs::StepTimingSummary acc{};
    std::size_t count = 0;
    auto add_metric   = [](obs::TimingMetricStats& dst, const obs::TimingMetricStats& src) {
        dst.mean_ms += src.mean_ms;
        dst.p50_ms += src.p50_ms;
        dst.p95_ms += src.p95_ms;
    };
    auto div_metric = [](obs::TimingMetricStats& dst, double inv_n) {
        dst.mean_ms *= inv_n;
        dst.p50_ms *= inv_n;
        dst.p95_ms *= inv_n;
    };
    for (const auto& r : repeats) {
        if (!r.step_timing.has_value() || r.step_timing->samples == 0U) { continue; }
        const auto& s = *r.step_timing;
        acc.samples += s.samples;
        acc.total_cadence_ns += s.total_cadence_ns;
        acc.total_gpu_active_ns += s.total_gpu_active_ns;
        add_metric(acc.cadence, s.cadence);
        add_metric(acc.gpu_active, s.gpu_active);
        add_metric(acc.gpu_skew, s.gpu_skew);
        add_metric(acc.host_bubble, s.host_bubble);
        add_metric(acc.poll_commit, s.poll_commit);
        add_metric(acc.schedule_prep, s.schedule_prep);
        add_metric(acc.control_wire, s.control_wire);
        add_metric(acc.stage_launch, s.stage_launch);
        ++count;
    }
    if (count == 0U) { return std::nullopt; }
    const double inv_n = 1.0 / static_cast<double>(count);
    div_metric(acc.cadence, inv_n);
    div_metric(acc.gpu_active, inv_n);
    div_metric(acc.gpu_skew, inv_n);
    div_metric(acc.host_bubble, inv_n);
    div_metric(acc.poll_commit, inv_n);
    div_metric(acc.schedule_prep, inv_n);
    div_metric(acc.control_wire, inv_n);
    div_metric(acc.stage_launch, inv_n);
    if (acc.total_cadence_ns > 0ULL) {
        acc.gpu_utilization_pct = 100.0 * static_cast<double>(acc.total_gpu_active_ns) /
                                  static_cast<double>(acc.total_cadence_ns);
    }
    return acc;
}

RepeatStats summarize_steps(std::span<const obs::StepCommitRecord> records,
                            std::uint32_t batch_size, std::uint64_t computed_prefill_tokens,
                            bool timing_prefill_only) {
    RepeatStats st;
    st.computed_prefill_tokens      = computed_prefill_tokens;
    std::uint64_t prefill_ns        = 0;
    std::uint64_t prefill_toks_step = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> prefill_intervals;
    std::vector<double> decode_lat_ms;
    std::uint32_t last_pure_batch = 0;
    std::uint64_t last_pure_ns    = 0;
    std::uint64_t steady_tokens   = 0;
    std::uint64_t steady_ns       = 0;
    std::uint64_t spec_rounds     = 0;
    bool any_timing_present       = false;

    for (const auto& rec : records) {
        if (rec.timing.present) { any_timing_present = true; }
        const std::uint64_t elapsed_ns =
            (rec.committed_ns >= rec.submitted_ns) ? (rec.committed_ns - rec.submitted_ns) : 0ULL;
        if (rec.kind == obs::StepKind::Prefill ||
            (rec.kind == obs::StepKind::Mixed && rec.prefill_rows)) {
            ++st.prefill_steps;
            if (rec.committed_ns > rec.submitted_ns) {
                prefill_intervals.emplace_back(rec.submitted_ns, rec.committed_ns);
            }
            // Mixed input_tokens includes decode work. Use the request counters for those steps.
            if (rec.kind == obs::StepKind::Prefill) prefill_toks_step += rec.input_tokens;
            last_pure_batch = 0;
            last_pure_ns    = 0;
        }
        if (rec.decode_rows || rec.kind != obs::StepKind::Prefill) {
            ++st.decode_steps;
            st.committed_decode_tokens += rec.committed_decode_tokens;
            st.drafted_tokens += rec.drafted_tokens;
            st.accepted_tokens += rec.accepted_tokens;
            if (rec.kind == obs::StepKind::SpeculativeVerify || rec.spec_rows)
                spec_rounds += rec.spec_rows ? rec.spec_rows : rec.active_rows;

            if (rec.pure_decode && !rec.preemption_occurred && rec.active_rows == batch_size) {
                decode_lat_ms.push_back(static_cast<double>(elapsed_ns) / 1.0e6);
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
        st.prefill_tokens_per_second = static_cast<double>(st.computed_prefill_tokens) * 1.0e9 /
                                       static_cast<double>(prefill_ns);
    }
    if (!decode_lat_ms.empty()) {
        st.step_latency_samples = decode_lat_ms.size();
        std::sort(decode_lat_ms.begin(), decode_lat_ms.end());
        double sum = 0.0;
        for (double v : decode_lat_ms) { sum += v; }
        st.step_latency_mean_ms = sum / static_cast<double>(decode_lat_ms.size());
        st.step_latency_min_ms  = decode_lat_ms.front();
        st.step_latency_max_ms  = decode_lat_ms.back();
        st.step_latency_p50_ms  = percentile(decode_lat_ms, 50.0);
        st.step_latency_p95_ms  = percentile(decode_lat_ms, 95.0);
        st.step_latency_p99_ms  = percentile(decode_lat_ms, 99.0);
    }
    if (steady_ns > 0U && st.steady_steps > 0U) {
        st.steady_decode_tokens_per_second =
            static_cast<double>(steady_tokens) * 1.0e9 / static_cast<double>(steady_ns);
        st.steady_cadence_ms =
            static_cast<double>(steady_ns) / 1.0e6 / static_cast<double>(st.steady_steps);
    }
    if (st.drafted_tokens > 0U) {
        st.speculative_acceptance_rate =
            static_cast<double>(st.accepted_tokens) / static_cast<double>(st.drafted_tokens);
    }
    if (spec_rounds > 0U) {
        st.tokens_per_round =
            1.0 + static_cast<double>(st.accepted_tokens) / static_cast<double>(spec_rounds);
    } else if (st.decode_steps > 0U) {
        st.tokens_per_round = 1.0;
    }
    if (any_timing_present) {
        auto tsum = timing_prefill_only ? obs::summarize_step_timings(records, 0U)
                                        : obs::summarize_step_timings(records, batch_size);
        if (tsum.samples > 0U) { st.step_timing = std::move(tsum); }
    }
    return st;
}

void write_points_json(json::Writer& w, std::span<const PointAggregate> points) {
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
        for (const auto& [name, value] : summary_metrics(pt)) write_metric(w, name, value);
        w.key("preemptions");
        w.val_u64(total_preemptions(pt));
        w.end_obj();
        if (const auto st = pt.mean_step_timing(); st.has_value()) {
            w.key("step_timing");
            obs::write_step_timing_summary_json(w, *st);
        }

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
            write_metric(w, "prefill_tokens_per_second", r.prefill_tokens_per_second);
            w.key("decode_steps");
            w.val_u64(r.decode_steps);
            w.key("committed_decode_tokens");
            w.val_u64(r.committed_decode_tokens);
            w.key("step_latency_samples");
            w.val_u64(r.step_latency_samples);
            write_metric(w, "step_latency_mean_ms", r.step_latency_mean_ms);
            write_metric(w, "step_latency_p50_ms", r.step_latency_p50_ms);
            write_metric(w, "step_latency_p95_ms", r.step_latency_p95_ms);
            write_metric(w, "step_latency_p99_ms", r.step_latency_p99_ms);
            write_metric(w, "step_latency_min_ms", r.step_latency_min_ms);
            write_metric(w, "step_latency_max_ms", r.step_latency_max_ms);
            w.key("steady_steps");
            w.val_u64(r.steady_steps);
            write_metric(w, "steady_decode_tokens_per_second", r.steady_decode_tokens_per_second);
            write_metric(w, "steady_cadence_ms", r.steady_cadence_ms);
            w.key("drafted_tokens");
            w.val_u64(r.drafted_tokens);
            w.key("accepted_tokens");
            w.val_u64(r.accepted_tokens);
            write_metric(w, "speculative_acceptance_rate", r.speculative_acceptance_rate);
            write_metric(w, "tokens_per_round", r.tokens_per_round);
            w.key("peak_kv_utilization");
            w.val_f64(r.peak_kv_utilization);
            w.key("preemptions");
            w.val_u64(r.preemptions);
            if (r.step_timing.has_value()) {
                w.key("step_timing");
                obs::write_step_timing_summary_json(w, *r.step_timing);
            }
            w.end_obj();
        }
        w.end_arr();
        w.end_obj();
    }
    w.end_arr();
}

void write_points_csv(std::ostream& f, std::span<const PointAggregate> points) {
    f << "prompt_tokens,decode_tokens,batch,repeats";
    for (const auto& metric : summary_metrics({})) f << ',' << metric.first;
    f << ",preemptions\n" << std::setprecision(12);
    for (const auto& pt : points) {
        f << pt.prompt_tokens << ',' << pt.decode_tokens << ',' << pt.batch_size << ','
          << pt.repeats.size();
        for (const auto& metric : summary_metrics(pt)) {
            f << ',';
            if (metric.second) f << *metric.second;
        }
        f << ',' << total_preemptions(pt) << '\n';
    }
}

} // namespace ninfer::bench
