#pragma once

#include "ninfer/core/telemetry.h"

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::bench {

struct RepeatStats {
    std::uint32_t repeat_index            = 0;
    double wall_time_ms                   = 0.0;
    std::uint64_t prefill_steps           = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t cached_prompt_tokens    = 0;
    double prefill_time_ms                = 0.0;
    std::optional<double> prefill_tokens_per_second;
    std::uint64_t decode_steps            = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t step_latency_samples    = 0;
    std::optional<double> step_latency_mean_ms;
    std::optional<double> step_latency_p50_ms;
    std::optional<double> step_latency_p95_ms;
    std::optional<double> step_latency_p99_ms;
    std::optional<double> step_latency_min_ms;
    std::optional<double> step_latency_max_ms;
    std::uint64_t steady_steps = 0;
    std::optional<double> steady_decode_tokens_per_second;
    std::optional<double> steady_cadence_ms;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::optional<double> speculative_acceptance_rate;
    std::optional<double> tokens_per_round;
    double peak_kv_utilization = 0.0;
    std::uint64_t preemptions  = 0;
    std::optional<obs::StepTimingSummary> step_timing;
};

struct PointAggregate {
    std::uint32_t prompt_tokens = 0;
    std::uint32_t decode_tokens = 0;
    std::uint32_t batch_size    = 1;
    std::vector<RepeatStats> repeats;

    // A missing observation contributes neither a zero nor a sample to the mean.
    template <class T>
    [[nodiscard]] std::optional<double> mean(T RepeatStats::*field) const {
        double sum        = 0;
        std::size_t count = 0;
        for (const auto& r : repeats) {
            const std::optional<double> value = r.*field;
            if (value) {
                sum += *value;
                ++count;
            }
        }
        if (!count) return std::nullopt;
        return sum / static_cast<double>(count);
    }

    [[nodiscard]] std::optional<double> overall_speculative_acceptance_rate() const;
    [[nodiscard]] std::optional<obs::StepTimingSummary> mean_step_timing() const;
};

// Latency uses each pure, unpreempted step at exactly batch_size. Cadence and
// throughput use intervals between consecutive such commits.
[[nodiscard]] RepeatStats summarize_steps(std::span<const obs::StepCommitRecord> records,
                                          std::uint32_t batch_size,
                                          std::uint64_t computed_prefill_tokens,
                                          bool timing_prefill_only = false);

void write_points_json(json::Writer& w, std::span<const PointAggregate> points);
void write_points_csv(std::ostream& f, std::span<const PointAggregate> points);

} // namespace ninfer::bench
