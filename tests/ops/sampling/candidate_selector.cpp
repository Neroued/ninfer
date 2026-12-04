#include "ops/suite.h"
#include "ninfer/ops/candidate_selector.h"
#include "cuda_fixture.h"
#include "core/buffer.h"

#include "ops/op_tester.h"
#include "core/decode_graph.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kCandidates   = 16;
constexpr std::int32_t kRank         = 256;
constexpr std::int32_t kCodebookRows = 248320;
constexpr std::int32_t kTokenDomain  = 248077;
constexpr std::int32_t kMaxBatch     = 8;

constexpr PointwiseCriterion kProbabilityCriterion{/*absolute=*/2.0e-6,
                                                   /*relative=*/2.0e-5};

std::uint32_t mix32(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float represented_pattern(std::uint32_t first, std::uint32_t second, std::uint32_t seed,
                          float scale) {
    const std::uint32_t mixed = mix32(first * 0x9e3779b9U ^ second * 0x85ebca6bU ^ seed);
    int centered              = static_cast<int>((mixed >> 8) & 0xffU) - 128;
    if (centered == 0) { centered = ((first + second) & 1U) == 0 ? 1 : -1; }
    return bf16_to_f32(f32_to_bf16(static_cast<float>(centered) * scale));
}

float predecessor_value(std::int32_t token, std::int32_t rank) {
    return represented_pattern(static_cast<std::uint32_t>(token), static_cast<std::uint32_t>(rank),
                               101U, 1.0F / 256.0F);
}

float successor_value(std::int32_t token, std::int32_t rank) {
    return represented_pattern(static_cast<std::uint32_t>(token), static_cast<std::uint32_t>(rank),
                               211U, 1.0F / 256.0F);
}

struct Fixture {
    explicit Fixture(int count) : steps(count) {}

    const int steps;

    std::size_t candidate_offset(std::int32_t batch, std::int32_t step, std::int32_t candidate) {
        return (static_cast<std::size_t>(batch) * steps + step) * kCandidates + candidate;
    }

    std::size_t lattice_offset(std::int32_t batch, std::int32_t step, std::int32_t predecessor_rank,
                               std::int32_t candidate) {
        return ((static_cast<std::size_t>(batch) * steps + step) * kCandidates + predecessor_rank) *
                   kCandidates +
               candidate;
    }

    std::vector<std::int32_t> make_candidate_ids() {
        std::vector<std::int32_t> result(static_cast<std::size_t>(kMaxBatch) * steps * kCandidates);
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            for (std::int32_t step = 0; step < steps; ++step) {
                for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                    const std::int32_t token = 1000 + batch * 20000 + step * 257 + candidate;
                    if (token >= kTokenDomain) {
                        throw std::logic_error("candidate fixture overflow");
                    }
                    result[candidate_offset(batch, step, candidate)] = token;
                }
            }
        }
        return result;
    }

    std::vector<float> make_unary_scores(std::uint32_t salt = 0) {
        std::vector<float> result(static_cast<std::size_t>(kMaxBatch) * steps * kCandidates);
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            for (std::int32_t step = 0; step < steps; ++step) {
                for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                    const std::uint32_t mixed = mix32(static_cast<std::uint32_t>(
                        (batch * steps + step) * kCandidates + candidate + 307 + salt * 7919));
                    const float variation =
                        static_cast<float>(static_cast<int>((mixed >> 10) & 0xffU) - 128) / 512.0F;
                    result[candidate_offset(batch, step, candidate)] =
                        variation + static_cast<float>(kCandidates - candidate) * 0.0078125F;
                }
            }
        }
        return result;
    }

    std::vector<std::uint16_t> make_projected_hidden() {
        std::vector<std::uint16_t> result(static_cast<std::size_t>(kMaxBatch) * steps * kRank);
        for (std::int32_t column = 0; column < kMaxBatch * steps; ++column) {
            for (std::int32_t rank = 0; rank < kRank; ++rank) {
                result[static_cast<std::size_t>(column) * kRank + rank] = f32_to_bf16(
                    represented_pattern(static_cast<std::uint32_t>(column),
                                        static_cast<std::uint32_t>(rank), 401U, 1.0F / 512.0F));
            }
        }
        return result;
    }

    std::vector<std::int32_t> make_anchors() {
        std::vector<std::int32_t> result(kMaxBatch);
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            result[batch] = 220000 + batch * 101;
        }
        return result;
    }

    std::vector<std::int32_t> make_base_positions() {
        std::vector<std::int32_t> result(kMaxBatch);
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            result[batch] = 1000 + batch * 97;
        }
        return result;
    }

    std::vector<std::int32_t> accessed_tokens(const std::vector<std::int32_t>& candidate_ids,
                                              const std::vector<std::int32_t>& anchors) {
        std::set<std::int32_t> tokens(anchors.begin(), anchors.end());
        tokens.insert(candidate_ids.begin(), candidate_ids.end());
        return {tokens.begin(), tokens.end()};
    }

    void populate_codebook(DeviceBuffer& device, std::span<const std::int32_t> tokens,
                           bool predecessor) {
        std::vector<std::uint16_t> row(kRank);
        for (const std::int32_t token : tokens) {
            for (std::int32_t rank = 0; rank < kRank; ++rank) {
                const float value =
                    predecessor ? predecessor_value(token, rank) : successor_value(token, rank);
                row[rank] = f32_to_bf16(value);
            }
            device.copy_from_host(row.data(), row.size() * sizeof(std::uint16_t),
                                  static_cast<std::size_t>(token) * kRank * sizeof(std::uint16_t));
        }
    }

    std::vector<double> build_lattice(const std::vector<std::int32_t>& candidate_ids,
                                      const std::vector<float>& unary_scores,
                                      const std::vector<std::uint16_t>& projected_hidden,
                                      const std::vector<std::int32_t>& anchors) {
        std::vector<double> lattice(static_cast<std::size_t>(kMaxBatch) * steps * kCandidates *
                                    kCandidates);
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            for (std::int32_t step = 0; step < steps; ++step) {
                for (std::int32_t predecessor_rank = 0; predecessor_rank < kCandidates;
                     ++predecessor_rank) {
                    const std::int32_t predecessor =
                        step == 0
                            ? anchors[batch]
                            : candidate_ids[candidate_offset(batch, step - 1, predecessor_rank)];
                    for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                        const std::int32_t successor =
                            candidate_ids[candidate_offset(batch, step, candidate)];
                        double edge = unary_scores[candidate_offset(batch, step, candidate)];
                        const std::size_t hidden_base =
                            static_cast<std::size_t>(batch * steps + step) * kRank;
                        for (std::int32_t rank = 0; rank < kRank; ++rank) {
                            edge += static_cast<double>(predecessor_value(predecessor, rank)) *
                                    static_cast<double>(
                                        bf16_to_f32(projected_hidden[hidden_base + rank])) *
                                    static_cast<double>(successor_value(successor, rank));
                        }
                        lattice[lattice_offset(batch, step, predecessor_rank, candidate)] = edge;
                    }
                }
            }
        }
        return lattice;
    }

    std::uint64_t splitmix64(std::uint64_t value) {
        value += 0x9E3779B97F4A7C15ULL;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
        return value ^ (value >> 31);
    }

    float oracle_uniform(std::uint64_t seed, std::int32_t position) {
        std::uint64_t key = seed;
        key = splitmix64(key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
                                0xD1B54A32D192ED03ULL));
        key = splitmix64(key ^
                         (static_cast<std::uint64_t>(ops::kSamplePurposeDFlash2Proposal) << 21));
        const std::uint32_t bits = static_cast<std::uint32_t>(key >> 40);
        return static_cast<float>(bits) * (1.0F / 16777216.0F);
    }

    struct WalkResult {
        std::vector<std::int32_t> drafts;
        std::vector<double> probabilities;
        std::array<double, kMaxBatch> minimum_decision_margin;
    };

    WalkResult walk_oracle(const std::vector<std::int32_t>& candidate_ids,
                           const std::vector<double>& lattice,
                           const std::vector<ops::SamplingConfig>& configs,
                           const std::vector<std::int32_t>& base_positions) {
        WalkResult result;
        result.drafts.resize(static_cast<std::size_t>(kMaxBatch) * steps);
        result.probabilities.resize(static_cast<std::size_t>(kMaxBatch) * steps * kCandidates);
        result.minimum_decision_margin.fill(std::numeric_limits<double>::infinity());
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            std::int32_t predecessor_rank = 0;
            for (std::int32_t step = 0; step < steps; ++step) {
                const std::size_t edge_base = lattice_offset(batch, step, predecessor_rank, 0);
                std::int32_t selected       = 0;
                if (configs[batch].temperature > 0.0F) {
                    double maximum = lattice[edge_base];
                    for (std::int32_t candidate = 1; candidate < kCandidates; ++candidate) {
                        maximum = std::max(maximum, lattice[edge_base + candidate]);
                    }
                    double sum = 0.0;
                    for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                        const double probability =
                            std::exp((lattice[edge_base + candidate] - maximum) /
                                     configs[batch].temperature);
                        result.probabilities[candidate_offset(batch, step, candidate)] =
                            probability;
                        sum += probability;
                    }
                    for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                        result.probabilities[candidate_offset(batch, step, candidate)] /= sum;
                    }
                    const double uniform =
                        oracle_uniform(configs[batch].seed, base_positions[batch] + step);
                    double lower      = 0.0;
                    double cumulative = 0.0;
                    selected          = kCandidates - 1;
                    for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                        cumulative +=
                            result.probabilities[candidate_offset(batch, step, candidate)];
                        if (uniform < cumulative) {
                            selected = candidate;
                            result.minimum_decision_margin[batch] =
                                std::min(result.minimum_decision_margin[batch],
                                         std::min(uniform - lower, cumulative - uniform));
                            break;
                        }
                        lower = cumulative;
                    }
                } else {
                    double best   = lattice[edge_base];
                    double second = -std::numeric_limits<double>::infinity();
                    for (std::int32_t candidate = 1; candidate < kCandidates; ++candidate) {
                        const double edge = lattice[edge_base + candidate];
                        if (edge > best) {
                            second   = best;
                            best     = edge;
                            selected = candidate;
                        } else {
                            second = std::max(second, edge);
                        }
                    }
                    result.minimum_decision_margin[batch] =
                        std::min(result.minimum_decision_margin[batch], best - second);
                    for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                        result.probabilities[candidate_offset(batch, step, candidate)] =
                            candidate == selected ? 1.0 : 0.0;
                    }
                }
                result.drafts[static_cast<std::size_t>(batch) * steps + step] =
                    candidate_ids[candidate_offset(batch, step, selected)];
                predecessor_rank = selected;
            }
        }
        return result;
    }

    std::vector<ops::SamplingConfig>
    choose_configs(const std::vector<std::int32_t>& candidate_ids,
                   const std::vector<double>& lattice,
                   const std::vector<std::int32_t>& base_positions) {
        std::vector<ops::SamplingConfig> configs(kMaxBatch);
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            if ((batch & 1) != 0) {
                configs[batch].temperature = 0.0F;
                configs[batch].seed        = 1000 + batch;
                continue;
            }
            configs[batch].temperature = 0.75F + 0.1F * static_cast<float>(batch % 3);
            bool found                 = false;
            for (std::uint64_t seed = 1; seed < 100000; ++seed) {
                configs[batch].seed = seed;
                const WalkResult candidate =
                    walk_oracle(candidate_ids, lattice, configs, base_positions);
                if (candidate.minimum_decision_margin[batch] > 5.0e-3) {
                    found = true;
                    break;
                }
            }
            if (!found) { throw std::runtime_error("failed to choose selector RNG fixture"); }
        }
        const WalkResult final = walk_oracle(candidate_ids, lattice, configs, base_positions);
        for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
            const double minimum_margin = configs[batch].temperature > 0.0F ? 5.0e-3 : 5.0e-4;
            if (final.minimum_decision_margin[batch] <= minimum_margin) {
                throw std::runtime_error(
                    "selector fixture has an unstable decision boundary at B=" +
                    std::to_string(batch) + ": " +
                    std::to_string(final.minimum_decision_margin[batch]));
            }
        }
        return configs;
    }

    int verify_draws(const std::string& label, int batch, const std::vector<int>& ids,
                     const std::vector<ops::SamplingConfig>& configs,
                     const std::vector<int>& positions, const std::vector<int>& drafts,
                     const std::vector<float>& q) {
        int failures = 0;
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < steps; ++i) {
                const auto base = candidate_offset(b, i, 0);
                double mass     = 0;
                for (int c = 0; c < kCandidates; ++c) {
                    const float value = q[base + c];
                    if (!std::isfinite(value) || value < 0) ++failures;
                    mass += value;
                    if (configs[b].temperature <= 0 && value != 0 && value != 1) ++failures;
                }
                if (std::abs(mass - 1.0) > 2.0e-6) ++failures;
                const float uniform = configs[b].temperature > 0
                                          ? oracle_uniform(configs[b].seed, positions[b] + i)
                                          : 0.0F;
                float cumulative    = 0;
                int selected        = kCandidates - 1;
                for (int c = 0; c < kCandidates; ++c) {
                    cumulative += q[base + c];
                    if (uniform < cumulative) {
                        selected = c;
                        break;
                    }
                }
                if (drafts[b * steps + i] != ids[base + selected]) ++failures;
            }
        if (failures) std::cerr << label << " output q does not describe the actual draw\n";
        return failures;
    }

    int run(bool ties = false, bool dependent = false) {

        std::vector<std::int32_t> candidate_ids = make_candidate_ids();
        std::vector<float> unary_scores;
        std::vector<std::uint16_t> projected_hidden    = make_projected_hidden();
        const std::vector<std::int32_t> anchors        = make_anchors();
        const std::vector<std::int32_t> base_positions = make_base_positions();
        std::vector<double> lattice;
        bool stable = false;
        const std::vector<ops::SamplingConfig> greedy_probe(kMaxBatch);
        for (std::uint32_t salt = 0; salt < 64; ++salt) {
            unary_scores = make_unary_scores(salt);
            lattice      = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
            const auto probe = walk_oracle(candidate_ids, lattice, greedy_probe, base_positions);
            stable           = true;
            for (int b = 1; b < kMaxBatch; b += 2)
                stable &= probe.minimum_decision_margin[b] > 5.0e-4;
            if (stable) break;
        }
        if (!stable) throw std::runtime_error("could not construct stable selector fixture");
        if (ties) {
            std::fill(unary_scores.begin(), unary_scores.end(), 0x1p120f);
            std::fill(projected_hidden.begin(), projected_hidden.end(), 0);
            for (std::size_t first = 0; first < candidate_ids.size(); first += kCandidates)
                std::reverse(candidate_ids.begin() + first,
                             candidate_ids.begin() + first + kCandidates);
            lattice = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
        }
        if (dependent) {
            std::fill(unary_scores.begin(), unary_scores.end(), 0.0F);
            lattice = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
            for (int b = 0; b < kMaxBatch; ++b) {
                for (int c = 0; c < kCandidates; ++c)
                    unary_scores[candidate_offset(b, 0, c)] = c == 5 ? 1000.0F : -1000.0F;
                int left = 0, right = 1;
                double largest = 0, midpoint = 0;
                for (int c = 0; c < kCandidates; ++c)
                    for (int d = 0; d < kCandidates; ++d) {
                        const double actual = lattice[lattice_offset(b, 1, 5, c)] -
                                              lattice[lattice_offset(b, 1, 5, d)];
                        const double other = lattice[lattice_offset(b, 1, 0, c)] -
                                             lattice[lattice_offset(b, 1, 0, d)];
                        if (actual - other > largest) {
                            largest  = actual - other;
                            left     = c;
                            right    = d;
                            midpoint = (actual + other) / 2;
                        }
                    }
                if (largest < 0.05) throw std::runtime_error("weak predecessor-sensitive fixture");
                for (int c = 0; c < kCandidates; ++c)
                    unary_scores[candidate_offset(b, 1, c)] = -1000.0F;
                unary_scores[candidate_offset(b, 1, left)]  = static_cast<float>(-midpoint);
                unary_scores[candidate_offset(b, 1, right)] = 0;
            }
            for (int b = 0; b < kMaxBatch; ++b)
                for (int i = 2; i < steps; ++i)
                    for (int c = 0; c < kCandidates; ++c)
                        unary_scores[candidate_offset(b, i, c)] = c == 0 ? 1000.0F : -1000.0F;
            lattice = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
        }
        std::vector<ops::SamplingConfig> configs;
        if (ties || dependent) {
            configs.resize(kMaxBatch);
            for (int b = 0; b < kMaxBatch; ++b) {
                configs[b].temperature = ties && (b % 2 == 0) ? 1e-6f : 0.0F;
                configs[b].seed        = 1234 + b;
            }
        } else
            configs = choose_configs(candidate_ids, lattice, base_positions);
        std::vector<int> host_counts(kTokenDomain, 7);
        DeviceBuffer counts = to_device(host_counts);
        for (auto& config : configs) {
            config.top_k             = 1;
            config.top_p             = 0.01F;
            config.min_p             = 0.9F;
            config.presence_penalty  = 2.0F;
            config.frequency_penalty = 3.0F;
            config.token_counts      = static_cast<int*>(counts.data());
        }
        const WalkResult expected = walk_oracle(candidate_ids, lattice, configs, base_positions);

        DeviceBuffer candidate_device = to_device(candidate_ids);
        DeviceBuffer unary_device     = to_device(unary_scores);
        DeviceBuffer hidden_device    = to_device(projected_hidden);
        auto packed_anchors           = anchors;
        auto packed_positions         = base_positions;
        packed_anchors.insert(packed_anchors.begin(), -1);
        packed_positions.insert(packed_positions.begin(), -1);
        DeviceBuffer anchor_device   = to_device(packed_anchors);
        DeviceBuffer position_device = to_device(packed_positions);
        DeviceBuffer config_device   = to_device(configs);
        DeviceBuffer predecessor_device(ninfer::test::cuda_environment().context.device(),
                                        static_cast<std::size_t>(kRank) * kCodebookRows *
                                            sizeof(std::uint16_t));
        DeviceBuffer successor_device(ninfer::test::cuda_environment().context.device(),
                                      static_cast<std::size_t>(kRank) * kCodebookRows *
                                          sizeof(std::uint16_t));
        predecessor_device.fill();
        successor_device.fill();
        const std::vector<std::int32_t> tokens = accessed_tokens(candidate_ids, anchors);
        populate_codebook(predecessor_device, tokens, true);
        populate_codebook(successor_device, tokens, false);

        Tensor predecessor(predecessor_device.span(), DType::BF16, {kRank, kCodebookRows});
        Tensor successor(successor_device.span(), DType::BF16, {kRank, kCodebookRows});

        int failures = 0;
        for (int batch_size = 1; batch_size <= kMaxBatch; ++batch_size) {
            const std::size_t draft_count = static_cast<std::size_t>(batch_size) * steps;
            const std::size_t q_count     = draft_count * kCandidates;
            GuardedDeviceBuffer draft_device(draft_count * sizeof(std::int32_t));
            GuardedDeviceBuffer q_device(q_count * sizeof(float));
            GuardedDeviceBuffer confidence_device(draft_count * sizeof(float));
            draft_device.fill(0xff);
            q_device.fill(0xff);
            Tensor ids(candidate_device.span(), DType::I32, {kCandidates, steps, batch_size});
            Tensor unary(unary_device.span(), DType::FP32, {kCandidates, steps, batch_size});
            Tensor hidden(hidden_device.span(), DType::BF16, {kRank, steps, batch_size});
            Tensor anchor(anchor_device.span().subspan(sizeof(std::int32_t)), DType::I32,
                          {batch_size});
            Tensor positions(position_device.span().subspan(sizeof(std::int32_t)), DType::I32,
                             {batch_size});
            Tensor drafts(draft_device.span(), DType::I32, {steps, batch_size});
            Tensor q(q_device.span(), DType::FP32, {kCandidates, steps, batch_size});
            Tensor confidence(confidence_device.span(), DType::FP32, {steps, batch_size});
            const auto capacity = ops::candidate_selector_path_workspace_capacity_bytes(
                ops::CandidateSelectorInput::Candidates, steps, steps, batch_size, batch_size);
            GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 1));
            MemoryArena workspace(scratch.span());
            const auto launch = [&](CudaExecutionView cuda, bool with_confidence) {
                const auto* cfg = static_cast<const ops::SamplingConfig*>(config_device.data());
                if (with_confidence)
                    ops::candidate_selector_path(ids, unary, hidden, anchor, predecessor, successor,
                                                 kTokenDomain, positions, cfg, drafts, q,
                                                 confidence, {}, workspace, cuda);
                else
                    ops::candidate_selector_path(ids, unary, hidden, anchor, predecessor, successor,
                                                 kTokenDomain, positions, cfg, drafts, q, {},
                                                 workspace, cuda);
            };
            const auto verify_confidence = [&](const auto& sampling, const auto& realized) {
                std::vector<double> reference;
                for (int b = 0; b < batch_size; ++b) {
                    int predecessor  = 0;
                    const double tau = sampling[b].temperature > 0 ? sampling[b].temperature : 1.0;
                    for (int step = 0; step < steps; ++step) {
                        const auto edges =
                            lattice.begin() + lattice_offset(b, step, predecessor, 0);
                        const double max = *std::max_element(edges, edges + kCandidates);
                        double mass      = 0.0;
                        for (int c = 0; c < kCandidates; ++c)
                            mass += std::exp((edges[c] - max) / tau);
                        reference.push_back(1.0 / mass);
                        const auto first = candidate_ids.begin() + candidate_offset(b, step, 0);
                        const auto found =
                            std::find(first, first + kCandidates, realized[b * steps + step]);
                        if (found == first + kCandidates) return 1;
                        predecessor = found - first;
                    }
                }
                const auto result = from_device<float>(confidence_device.data(), draft_count);
                return verify_pointwise("separate selector conditional confidence",
                                        std::vector<double>(result.begin(), result.end()),
                                        reference, kProbabilityCriterion);
            };
            const auto eager = ninfer::test::cuda_environment().default_execution;
            launch(eager, false);
            cuda_synchronize();

            const std::string label = "candidate_selector_path K=" + std::to_string(steps) +
                                      " B=" + std::to_string(batch_size);
            failures +=
                verify_exact((label + " drafts").c_str(),
                             from_device<std::int32_t>(draft_device.data(), draft_count),
                             std::vector<std::int32_t>(expected.drafts.begin(),
                                                       expected.drafts.begin() + draft_count));
            const std::vector<float> actual_q = from_device<float>(q_device.data(), q_count);
            const auto actual_drafts          = from_device<int>(draft_device.data(), draft_count);
            const auto q_bits = from_device<std::uint32_t>(q_device.data(), q_count);
            std::vector<double> actual_q_double(actual_q.begin(), actual_q.end());
            failures +=
                verify_pointwise(label + " proposal_q", actual_q_double,
                                 std::span<const double>(expected.probabilities.data(), q_count),
                                 kProbabilityCriterion);
            failures += verify_draws(label, batch_size, candidate_ids, configs, base_positions,
                                     from_device<int>(draft_device.data(), draft_count), actual_q);
            failures += draft_device.verify_guards(label + " drafts");
            failures += q_device.verify_guards(label + " proposal_q");
            launch(eager, true);
            cuda_synchronize();
            failures +=
                verify_exact((label + " confidence drafts").c_str(),
                             from_device<int>(draft_device.data(), draft_count), actual_drafts);
            failures += verify_exact((label + " confidence preserves q bits").c_str(),
                                     from_device<std::uint32_t>(q_device.data(), q_count), q_bits);
            failures += verify_confidence(configs, actual_drafts);
            failures += confidence_device.verify_guards(label + " confidence");
            failures += scratch.verify_guards(label + " workspace");
            if (workspace.used() != 0 || workspace.peak_used() != capacity) {
                std::cerr << label << " workspace scope/peak\n";
                ++failures;
            }
            if (batch_size == 1 || batch_size == 8) {
                cudaStream_t stream = nullptr;
                cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                           "selector graph stream");
                const auto stream_execution =
                    ninfer::test::cuda_environment().context.execution_view(stream);
                {
                    DecodeGraphDefinition definition;
                    DecodeGraphExecutable executable;
                    definition.capture(stream, [&] { launch(stream_execution, true); });
                    executable.instantiate(definition);
                    executable.launch(stream);
                    executable.launch(stream);
                    cuda_synchronize(stream);
                    if (!ties && !dependent && batch_size == 8 &&
                        (steps == 1 || steps == 7 || steps == 15)) {
                        auto next_positions = base_positions;
                        for (auto& position : next_positions) position += 4096;
                        const auto next_configs =
                            choose_configs(candidate_ids, lattice, next_positions);
                        const auto next_expected =
                            walk_oracle(candidate_ids, lattice, next_configs, next_positions);
                        cuda_check(cudaMemcpyAsync(positions.data, next_positions.data(),
                                                   next_positions.size() * sizeof(int),
                                                   cudaMemcpyHostToDevice, stream),
                                   "update graph positions");
                        cuda_check(
                            cudaMemcpyAsync(config_device.data(), next_configs.data(),
                                            next_configs.size() * sizeof(ops::SamplingConfig),
                                            cudaMemcpyHostToDevice, stream),
                            "update graph configs");
                        executable.launch(stream);
                        cuda_synchronize(stream);
                        const auto next_drafts = from_device<int>(draft_device.data(), draft_count);
                        const auto next_q      = from_device<float>(q_device.data(), q_count);
                        failures += verify_exact("selector graph updated RNG", next_drafts,
                                                 next_expected.drafts);
                        failures +=
                            verify_pointwise("selector graph updated conditional q",
                                             std::vector<double>(next_q.begin(), next_q.end()),
                                             next_expected.probabilities, kProbabilityCriterion);
                        failures +=
                            verify_draws("selector graph updated q", batch_size, candidate_ids,
                                         next_configs, next_positions, next_drafts, next_q);
                        failures += verify_confidence(next_configs, next_drafts);
                        cuda_check(cudaMemcpyAsync(positions.data, base_positions.data(),
                                                   base_positions.size() * sizeof(int),
                                                   cudaMemcpyHostToDevice, stream),
                                   "restore graph positions");
                        cuda_check(cudaMemcpyAsync(config_device.data(), configs.data(),
                                                   configs.size() * sizeof(ops::SamplingConfig),
                                                   cudaMemcpyHostToDevice, stream),
                                   "restore graph configs");
                        executable.launch(stream);
                        cuda_synchronize(stream);
                    }
                }
                cuda_check(cudaStreamDestroy(stream), "destroy selector stream");
                failures += verify_exact((label + " graph drafts").c_str(),
                                         from_device<int>(draft_device.data(), draft_count),
                                         std::vector<int>(expected.drafts.begin(),
                                                          expected.drafts.begin() + draft_count));
                failures +=
                    verify_exact((label + " graph q").c_str(),
                                 from_device<std::uint32_t>(q_device.data(), q_count), q_bits);
                failures += verify_confidence(configs, actual_drafts);
                failures += scratch.verify_guards(label + " graph workspace");
            }
        }
        if (!ties && !dependent && (steps == 1 || steps == 7 || steps == 15)) {
            constexpr std::array<int, 3> order{7, 0, 4};
            const auto pack = [&]<class T>(const std::vector<T>& values, int stride) {
                std::vector<T> out;
                for (int b : order)
                    out.insert(out.end(), values.begin() + b * stride,
                               values.begin() + (b + 1) * stride);
                return out;
            };
            const auto pi = pack(candidate_ids, steps * kCandidates);
            const auto pu = pack(unary_scores, steps * kCandidates);
            const auto ph = pack(projected_hidden, steps * kRank);
            const auto pa = pack(anchors, 1), pp = pack(base_positions, 1);
            const auto pc = pack(configs, 1);
            const auto ed = pack(expected.drafts, steps);
            const auto eq = pack(expected.probabilities, steps * kCandidates);
            auto di = to_device(pi), du = to_device(pu), dh = to_device(ph), da = to_device(pa),
                 dp = to_device(pp), dc = to_device(pc);
            GuardedDeviceBuffer dd(3 * steps * 4), dq(3 * steps * kCandidates * 4);
            const auto capacity = ops::candidate_selector_path_workspace_capacity_bytes(
                ops::CandidateSelectorInput::Candidates, steps, steps, 3, 3);
            GuardedDeviceBuffer sw(std::max<std::size_t>(capacity, 1));
            MemoryArena workspace(sw.span());
            Tensor ti(di.span(), DType::I32, {kCandidates, steps, 3}),
                tu(du.span(), DType::FP32, {kCandidates, steps, 3});
            Tensor th(dh.span(), DType::BF16, {kRank, steps, 3}), ta(da.span(), DType::I32, {3}),
                tp(dp.span(), DType::I32, {3});
            Tensor td(dd.span(), DType::I32, {steps, 3}),
                tq(dq.span(), DType::FP32, {kCandidates, steps, 3});
            ops::candidate_selector_path(ti, tu, th, ta, predecessor, successor, kTokenDomain, tp,
                                         static_cast<const ops::SamplingConfig*>(dc.data()), td, tq,
                                         {}, workspace,
                                         ninfer::test::cuda_environment().default_execution);
            cuda_synchronize();
            const auto actual_d = from_device<int>(dd.data(), 3 * steps);
            const auto actual_q = from_device<float>(dq.data(), 3 * steps * kCandidates);
            failures += verify_exact("selector compact row RNG", actual_d, ed);
            failures += verify_pointwise("selector compact conditional q",
                                         std::vector<double>(actual_q.begin(), actual_q.end()), eq,
                                         kProbabilityCriterion);
            failures += verify_draws("selector compact", 3, pi, pc, pp, actual_d, actual_q);
            failures += dd.verify_guards("compact drafts") + dq.verify_guards("compact q") +
                        sw.verify_guards("compact workspace");
        }
        failures += verify_exact("selector preserves candidate ids",
                                 from_device<int>(candidate_device.data(), candidate_ids.size()),
                                 candidate_ids);
        failures += verify_exact("selector preserves unary",
                                 from_device<float>(unary_device.data(), unary_scores.size()),
                                 unary_scores);
        failures +=
            verify_exact("selector preserves hidden",
                         from_device<std::uint16_t>(hidden_device.data(), projected_hidden.size()),
                         projected_hidden);
        failures += verify_exact("selector ignores token counts",
                                 from_device<int>(counts.data(), host_counts.size()), host_counts);
        return failures;
    }
};

int weight_contracts() {
    constexpr int steps = 7, batch = 1, rows = 64, domain = rows - 4;
    const auto e        = cuda_environment().context.execution_view();
    const auto device   = e.device();
    const auto capacity = ops::candidate_selector_path_workspace_capacity_bytes(
        ops::CandidateSelectorInput::Candidates, steps, steps, batch, batch);
    DeviceBuffer pred_codes(device, rows * 256 + capacity),
        succ_codes(device, rows * 512 + capacity),
        pred_scales(device, std::max<std::size_t>(rows * 256, rows * 16 + capacity)),
        succ_scales(device, rows * 16 + capacity), scratch(device, capacity);
    const auto make_q8 = [&](const DeviceBuffer& codes, const DeviceBuffer& scales) {
        Weight weight;
        weight.device   = device;
        weight.qtype    = QType::Q8_G32_FP16;
        weight.layout   = QuantLayout::RowSplit;
        weight.ndim     = 2;
        weight.shape[0] = weight.padded_shape[0] = weight.n = rows;
        weight.shape[1] = weight.padded_shape[1] = weight.k = 256;
        weight.group_size = weight.group = 32;
        weight.scale_dtype               = DType::FP16;
        weight.qdata                     = codes.data();
        weight.scales                    = scales.data();
        return weight;
    };
    const auto pred = make_q8(pred_codes, pred_scales), succ = make_q8(succ_codes, succ_scales);
    DeviceBuffer ids_storage(device, 16 * steps * 4), unary_storage(device, 16 * steps * 4),
        hidden_storage(device, 256 * steps * 2), anchor_storage(device, 4),
        positions_storage(device, 4), config_storage(device, sizeof(ops::SamplingConfig)),
        drafts_storage(device, steps * 4), q_storage(device, 16 * steps * 4),
        confidence_storage(device, steps * 4), validity_storage(device, 4);
    validity_storage.fill(0);
    const Tensor ids(ids_storage.span(), DType::I32, {16, steps, batch}),
        unary(unary_storage.span(), DType::FP32, {16, steps, batch}),
        hidden(hidden_storage.span(), DType::BF16, {256, steps, batch}),
        anchors(anchor_storage.span(), DType::I32, {batch}),
        positions(positions_storage.span(), DType::I32, {batch}),
        valid(validity_storage.span(), DType::I32, {batch}),
        q(q_storage.span(), DType::FP32, {16, steps, batch});
    Tensor drafts(drafts_storage.span(), DType::I32, {steps, batch}),
        confidence(confidence_storage.span(), DType::FP32, {steps, batch});
    const auto* configs = static_cast<const ops::SamplingConfig*>(config_storage.data());
    MemoryArena arena(scratch.span());
    int failures        = 0;
    const auto rejected = [&](const char* name, const Weight& p, const Weight& s, int tokens,
                              Tensor output, MemoryArena& workspace) {
        try {
            ops::candidate_selector_path(ids, unary, hidden, anchors, p, s, tokens, positions,
                                         configs, drafts, output, confidence, valid, workspace, e);
            std::cerr << "accepted invalid Weight selector input: " << name << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
        failures += workspace.used() != 0;
    };
    const auto bad_successor = [&](const char* name, auto mutate) {
        auto weight = succ;
        mutate(weight);
        rejected(name, pred, weight, domain, q, arena);
    };
    bad_successor("different qtype", [](Weight& w) {
        w.qtype  = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.scales = nullptr;
        w.group = w.group_size = 0;
    });
    bad_successor("unsupported qtype", [](Weight& w) { w.qtype = QType::FP32; });
    bad_successor("transposed shape", [](Weight& w) { std::swap(w.shape[0], w.shape[1]); });
    bad_successor("wrong rank", [](Weight& w) { w.ndim = 3; });
    bad_successor("padded row", [](Weight& w) { w.padded_shape[1] += 32; });
    bad_successor("different row count", [](Weight& w) {
        --w.n;
        --w.shape[0];
        --w.padded_shape[0];
    });
    bad_successor("wrong layout", [](Weight& w) { w.layout = QuantLayout::Contiguous; });
    bad_successor("wrong group", [](Weight& w) { w.group = 64; });
    bad_successor("wrong group size", [](Weight& w) { w.group_size = 64; });
    bad_successor("wrong scale dtype", [](Weight& w) { w.scale_dtype = DType::BF16; });
    bad_successor("unexpected high plane", [](Weight& w) { w.qhigh = w.qdata; });
    bad_successor("missing scales", [](Weight& w) { w.scales = nullptr; });
    bad_successor("unaligned data",
                  [](Weight& w) { w.qdata = static_cast<const std::byte*>(w.qdata) + 8; });
    bad_successor("unaligned scales",
                  [](Weight& w) { w.scales = static_cast<const std::byte*>(w.scales) + 2; });
    bad_successor("wrong device", [](Weight& w) { w.device = Device::cpu(); });
    bad_successor("same code plane", [&](Weight& w) { w.qdata = pred.qdata; });
    bad_successor("same scale plane", [&](Weight& w) { w.scales = pred.scales; });
    bad_successor("code plane aliases other scales", [&](Weight& w) { w.qdata = pred.scales; });
    bad_successor("code plane aliases own scales", [](Weight& w) { w.scales = w.qdata; });
    for (int tokens : {0, -1, rows + 1}) rejected("invalid domain", pred, succ, tokens, q, arena);

    const auto reject_plane_overlap = [&](DeviceBuffer& plane, std::size_t plane_bytes) {
        const Tensor aliased(plane.span().subspan(plane_bytes - 16), DType::FP32,
                             {16, steps, batch});
        rejected("proposal q aliases codebook tail", pred, succ, domain, aliased, arena);
        MemoryArena aliased_workspace(plane.span().subspan(plane_bytes - 256, capacity));
        rejected("workspace aliases codebook tail", pred, succ, domain, q, aliased_workspace);
    };
    for (auto* plane : {&pred_codes, &succ_codes}) reject_plane_overlap(*plane, rows * 256);
    for (auto* plane : {&pred_scales, &succ_scales}) reject_plane_overlap(*plane, rows * 16);
    cuda_synchronize(e.stream());
    return failures;
}

} // namespace

void add_gathered_selector_cases(ninfer::test::OpSuite& suite);

void add_candidate_selector_cases(ninfer::test::OpSuite& suite) {
    add_gathered_selector_cases(suite);
    suite.add("selector/weight/contracts", weight_contracts, {{"suite", "selector"}});
    for (int steps = 1; steps <= 15; ++steps)
        suite.add("candidate_selector/k" + std::to_string(steps),
                  [=] { return Fixture(steps).run(); },
                  {{"execution", "graph"}, {"suite", "selector"}});
    for (int steps : {1, 15})
        suite.add("candidate_selector/ties/k" + std::to_string(steps),
                  [=] { return Fixture(steps).run(true); },
                  {{"execution", "graph"}, {"suite", "selector"}});
    for (int steps : {2, 15})
        suite.add("candidate_selector/dependent/k" + std::to_string(steps),
                  [=] { return Fixture(steps).run(false, true); },
                  {{"execution", "graph"}, {"suite", "selector"}});
}
