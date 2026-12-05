#include "core/weight.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ninfer/ops/linear_topk.h"

#include "core/device.h"
#include "core/decode_graph.h"
#include "core/platform.h"
#include "ops/op_tester.h"
#include "ops/linear/support.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr std::int32_t kHidden    = 5120;
constexpr std::int32_t kFullRows  = 248320;
constexpr std::int32_t kValidRows = 248077;
constexpr std::int32_t kShortRows = 131072;
constexpr std::int32_t kTopK      = 16;
constexpr int kMaxColumns         = 257;

constexpr ReductionCriterion kA16ScoreCriterion{
    /*relative_l2=*/1.0 / 256.0,
    /*gross_absolute=*/1.0 / 256.0,
    /*gross_relative_to_max_reference=*/2.0 / 256.0,
};

struct FixtureWeight {
    DeviceBuffer payload;
    Weight weight;
    std::uint64_t scale_offset = 0;
};

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

FixtureWeight make_rowsplit(QType qtype, std::int32_t rows, int width = kHidden) {
    const std::int32_t group         = qtype == QType::Q8_G32_FP16 ? 32 : 64;
    const std::uint64_t groups       = static_cast<std::uint64_t>(rows) * (width / group);
    const std::uint64_t code_bytes   = qtype == QType::Q8_G32_FP16
                                           ? static_cast<std::uint64_t>(rows) * width
                                           : static_cast<std::uint64_t>(rows) * width / 2;
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t scale_bytes  = groups * sizeof(std::uint16_t);
    FixtureWeight result{DeviceBuffer(ninfer::test::cuda_environment().context.device(),
                                      static_cast<std::size_t>(scale_offset + scale_bytes)),
                         {},
                         scale_offset};
    result.payload.fill(0);
    result.weight.device           = result.payload.device();
    result.weight.payload          = result.payload.data();
    result.weight.payload_bytes    = result.payload.size();
    result.weight.high_plane_bytes = 0;
    result.weight.qtype            = qtype;
    result.weight.group_size       = group;
    result.weight.shape[0]         = rows;
    result.weight.shape[1]         = width;
    result.weight.padded_shape[0]  = rows;
    result.weight.padded_shape[1]  = width;
    result.weight.ndim             = 2;
    result.weight.qdata            = result.payload.data();
    result.weight.qhigh            = nullptr;
    result.weight.scales      = static_cast<std::uint8_t*>(result.payload.data()) + scale_offset;
    result.weight.n           = rows;
    result.weight.k           = width;
    result.weight.group       = group;
    result.weight.layout      = QuantLayout::RowSplit;
    result.weight.scale_dtype = DType::FP16;
    return result;
}

FixtureWeight make_fp8(int width = kHidden) {
    const std::uint64_t code_bytes   = static_cast<std::uint64_t>(kFullRows) * width;
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t scale_bytes  = static_cast<std::uint64_t>(kFullRows) * 2;
    FixtureWeight result{DeviceBuffer(ninfer::test::cuda_environment().context.device(),
                                      static_cast<std::size_t>(scale_offset + scale_bytes)),
                         {},
                         scale_offset};
    result.payload.fill(0);
    result.weight.device           = result.payload.device();
    result.weight.payload          = result.payload.data();
    result.weight.payload_bytes    = result.payload.size();
    result.weight.high_plane_bytes = 0;
    result.weight.qtype            = QType::FP8_E4M3FN_ROW_BF16;
    result.weight.group_size       = width;
    result.weight.shape[0]         = kFullRows;
    result.weight.shape[1]         = width;
    result.weight.padded_shape[0]  = kFullRows;
    result.weight.padded_shape[1]  = width;
    result.weight.ndim             = 2;
    result.weight.qdata            = result.payload.data();
    result.weight.qhigh            = nullptr;
    result.weight.scales      = static_cast<std::uint8_t*>(result.payload.data()) + scale_offset;
    result.weight.n           = kFullRows;
    result.weight.k           = width;
    result.weight.group       = width;
    result.weight.layout      = QuantLayout::RowScale;
    result.weight.scale_dtype = DType::BF16;
    result.weight.scale_ne[0] = kFullRows;
    result.weight.scale_nb[0] = 2;
    result.weight.scale_nb[1] = static_cast<std::int64_t>(kFullRows) * 2;
    result.weight.scale_nb[2] = result.weight.scale_nb[1];
    result.weight.scale_nb[3] = result.weight.scale_nb[1];
    return result;
}

const std::array<std::int32_t, 17> kFullWinnerRows{
    3,     127,   511,   512,   1023,   4095,   8191,   15872,  16383,
    16384, 16895, 32767, 65535, 131071, 196607, 247808, 248076,
};

const std::array<std::int32_t, 17> kShortWinnerRows{
    3,     127,   511,   512,   1023,  4095,  8191,   15872,  16383,
    16384, 16895, 32767, 32768, 65535, 65536, 130560, 131071,
};

float factor_for(std::size_t index) { return index >= 15 ? 17.0F : static_cast<float>(index + 1); }

float group_base_scale(std::int32_t group) {
    return 0.0137F + static_cast<float>(group % 7) * 0.0071F;
}

std::int32_t rowsplit_code(QType qtype, std::int32_t k) {
    const int value = 1 + k % (qtype == QType::Q8_G32_FP16 ? 113 : 7);
    return k % 5 == 0 ? -value : value;
}

std::uint8_t fp8_code(std::int32_t k) {
    constexpr std::uint8_t codes[]{0x30, 0x32, 0x34, 0x38}; // 0.5, 0.625, 0.75, 1.0
    return codes[k & 3] | (k % 5 == 0 ? 0x80 : 0);
}

void patch_rowsplit_row(FixtureWeight& fixture, QType qtype, std::int32_t row, float factor) {
    const std::size_t code_row_bytes = qtype == QType::Q8_G32_FP16 ? kHidden : kHidden / 2;
    std::vector<std::uint8_t> codes(code_row_bytes);
    if (qtype == QType::Q8_G32_FP16) {
        for (std::int32_t k = 0; k < kHidden; ++k) {
            codes[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(rowsplit_code(qtype, k));
        }
    } else {
        for (std::int32_t pair = 0; pair < kHidden / 2; ++pair) {
            const std::uint8_t low  = static_cast<std::uint8_t>(rowsplit_code(qtype, pair * 2));
            const std::uint8_t high = static_cast<std::uint8_t>(rowsplit_code(qtype, pair * 2 + 1));
            codes[static_cast<std::size_t>(pair)] =
                static_cast<std::uint8_t>((low & 15) | (high << 4));
        }
    }
    fixture.payload.copy_from_host(codes.data(), codes.size(),
                                   static_cast<std::size_t>(row) * code_row_bytes);
    const std::int32_t groups = kHidden / (qtype == QType::Q8_G32_FP16 ? 32 : 64);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(groups));
    for (std::int32_t group = 0; group < groups; ++group) {
        scales[static_cast<std::size_t>(group)] =
            quantized_weight::detail::f32_to_f16(factor * group_base_scale(group));
    }
    fixture.payload.copy_from_host(scales.data(), scales.size() * sizeof(std::uint16_t),
                                   static_cast<std::size_t>(fixture.scale_offset) +
                                       static_cast<std::size_t>(row) * groups *
                                           sizeof(std::uint16_t));
}

void patch_fp8_row(FixtureWeight& fixture, std::int32_t row, float factor) {
    std::vector<std::uint8_t> codes(kHidden);
    for (std::int32_t k = 0; k < kHidden; ++k) { codes[static_cast<std::size_t>(k)] = fp8_code(k); }
    fixture.payload.copy_from_host(codes.data(), codes.size(),
                                   static_cast<std::size_t>(row) * kHidden);
    const std::uint16_t scale = f32_to_bf16(factor);
    fixture.payload.copy_from_host(&scale, sizeof(scale),
                                   static_cast<std::size_t>(fixture.scale_offset) +
                                       static_cast<std::size_t>(row) * sizeof(scale));
}

std::vector<std::uint16_t> make_hidden() {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(kHidden) * kMaxColumns);
    for (std::int32_t column = 0; column < kMaxColumns; ++column) {
        for (std::int32_t k = 0; k < kHidden; ++k) {
            const float source = 0.25F + static_cast<float>(k & 7) * 0.125F +
                                 static_cast<float>(column % 17) * 0.0625F;
            const std::uint16_t bits                               = f32_to_bf16(source);
            hidden[static_cast<std::size_t>(column) * kHidden + k] = bits;
        }
    }
    return hidden;
}

// Decode the actual represented signed code and stored scale, without staging BF16 casts.
std::vector<double> base_scores(QType qtype, const std::vector<std::uint16_t>& hidden) {
    std::vector<double> scores(18 * kMaxColumns);
    for (int factor = 1; factor <= 17; ++factor)
        for (int column = 0; column < kMaxColumns; ++column) {
            double sum = 0;
            for (int k = 0; k < kHidden; ++k) {
                double weight;
                if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
                    weight =
                        quantized_weight::detail::decode_e4m3fn(fp8_code(k)) *
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(factor))));
                } else {
                    const int group = k / (qtype == QType::Q8_G32_FP16 ? 32 : 64);
                    const auto scale =
                        quantized_weight::detail::f32_to_f16(factor * group_base_scale(group));
                    weight = static_cast<double>(rowsplit_code(qtype, k)) *
                             quantized_weight::detail::f16_to_f32(scale);
                }
                sum += weight * bf16_to_f32(hidden[static_cast<std::size_t>(column) * kHidden + k]);
            }
            scores[factor * kMaxColumns + column] = sum;
        }
    return scores;
}

std::vector<std::pair<float, std::int32_t>>
expected_order(std::span<const std::int32_t> rows, const std::vector<std::int32_t>* id_map) {
    std::vector<std::pair<float, std::int32_t>> candidates;
    candidates.reserve(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const std::int32_t id = id_map == nullptr ? rows[index] : (*id_map)[rows[index]];
        candidates.emplace_back(factor_for(index), id);
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    });
    candidates.resize(kTopK);
    return candidates;
}

int verify_invocation(const char* profile, std::int32_t columns, const Tensor& ids_tensor,
                      const Tensor& scores_tensor, const std::vector<double>& base_score,
                      const std::vector<std::pair<float, std::int32_t>>& expected) {
    const std::size_t count = static_cast<std::size_t>(kTopK) * columns;
    const auto ids          = from_device<std::int32_t>(ids_tensor.data, count);
    const auto scores       = from_device<float>(scores_tensor.data, count);
    std::vector<double> actual_scores(count);
    std::vector<double> reference_scores(count);
    int failures = 0;
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t rank = 0; rank < kTopK; ++rank) {
            const std::size_t offset = static_cast<std::size_t>(column) * kTopK + rank;
            const auto candidate =
                std::find_if(expected.begin(), expected.end(),
                             [&](const auto& value) { return value.second == ids[offset]; });
            const double expected_score =
                base_score[static_cast<int>(expected[rank].first) * kMaxColumns + column];
            // Equal reference dots may round differently under valid reduction orders.
            // Membership follows the reference; ordering follows the published FP32 scores.
            if (candidate == expected.end() || candidate->first != expected[rank].first) {
                std::cerr << profile << " U=" << columns << " column=" << column << " rank=" << rank
                          << " id=" << ids[offset] << " is outside the reference rank group\n";
                ++failures;
            }
            const auto first = ids.begin() + static_cast<std::size_t>(column) * kTopK;
            if (std::find(first, first + rank, ids[offset]) != first + rank) {
                std::cerr << profile << " U=" << columns << " column=" << column
                          << " repeated id=" << ids[offset] << '\n';
                ++failures;
            }
            if (rank && (scores[offset - 1] < scores[offset] ||
                         (scores[offset - 1] == scores[offset] && ids[offset - 1] > ids[offset]))) {
                std::cerr << profile << " U=" << columns << " column=" << column << " rank=" << rank
                          << " candidates are not ordered by computed score/id\n";
                ++failures;
            }
            actual_scores[offset]    = static_cast<double>(scores[offset]);
            reference_scores[offset] = expected_score;
        }
    }
    failures += verify_reduction(std::string(profile) + " U=" + std::to_string(columns) + " scores",
                                 actual_scores, reference_scores, kA16ScoreCriterion);
    return failures;
}

std::vector<int> test_columns() {
    std::vector<int> result;
    for (int n = 1; n <= 120; ++n) result.push_back(n);
    for (int n : {121, 127, 128, 129, 257}) result.push_back(n);
    return result;
}

int verify_zero_ties(const FixtureWeight& fixture, const Tensor* id_map,
                     const std::vector<std::int32_t>* host_map) {
    constexpr int columns = 3;
    DeviceBuffer hidden(ninfer::test::cuda_environment().context.device(),
                        static_cast<std::size_t>(kHidden) * columns * 2);
    hidden.fill(0);
    GuardedDeviceBuffer ids(kTopK * columns * 4), scores(kTopK * columns * 4);
    Tensor x(hidden.span(), DType::BF16, {kHidden, columns});
    Tensor out_ids(ids.span(), DType::I32, {kTopK, columns});
    Tensor out_scores(scores.span(), DType::FP32, {kTopK, columns});
    ninfer::DeviceBuffer workspace_storage(
        ninfer::test::cuda_environment().context.device(),
        ops::linear_topk_workspace_capacity_bytes(fixture.weight.qtype, fixture.weight.n, kHidden,
                                                  columns, columns));
    MemoryArena workspace(workspace_storage.span());
    if (id_map)
        ops::linear_topk(x, fixture.weight, *id_map, out_ids, out_scores, workspace,
                         ninfer::test::cuda_environment().default_execution);
    else
        ops::linear_topk(x, fixture.weight, kValidRows, out_ids, out_scores, workspace,
                         ninfer::test::cuda_environment().default_execution);
    cuda_synchronize();
    std::vector<int> expected;
    if (host_map) {
        expected = *host_map;
        std::sort(expected.begin(), expected.end());
        expected.resize(kTopK);
    } else
        for (int rank = 0; rank < kTopK; ++rank) expected.push_back(rank);
    const auto got_ids    = from_device<int>(ids.data(), kTopK * columns);
    const auto got_scores = from_device<float>(scores.data(), kTopK * columns);
    int failures          = 0;
    for (int i = 0; i < kTopK * columns; ++i)
        if (got_ids[i] != expected[i % kTopK] || got_scores[i] != 0) ++failures;
    if (failures) std::cerr << "linear_topk full-vocabulary zero tie failure\n";
    return failures + ids.verify_guards("zero-tie ids") + scores.verify_guards("zero-tie scores");
}

struct Profile {
    QType qtype;
    const char* label;
    std::int32_t rows;
    std::span<const std::int32_t> winner_rows;
    bool mapped_ids;
};

int run_profile(const Profile& profile, DeviceBuffer& hidden, const std::vector<double>& base_score,
                std::span<const int> eager_cases, std::span<const int> graph_cases,
                bool zero_ties) {
    FixtureWeight fixture = profile.qtype == QType::FP8_E4M3FN_ROW_BF16
                                ? make_fp8()
                                : make_rowsplit(profile.qtype, profile.rows);
    for (std::size_t index = 0; index < profile.winner_rows.size(); ++index) {
        if (profile.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            patch_fp8_row(fixture, profile.winner_rows[index], factor_for(index));
        } else {
            patch_rowsplit_row(fixture, profile.qtype, profile.winner_rows[index],
                               factor_for(index));
        }
    }
    // The full-head fixture gives a masked-out row a larger score than every valid winner.
    if (!profile.mapped_ids) {
        if (profile.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            patch_fp8_row(fixture, kFullRows - 1, 64.0F);
        } else {
            patch_rowsplit_row(fixture, profile.qtype, kFullRows - 1, 64.0F);
        }
    }

    std::vector<std::int32_t> host_map;
    DeviceBuffer map;
    Tensor map_tensor;
    if (profile.mapped_ids) {
        host_map.resize(profile.rows);
        for (std::int32_t row = 0; row < profile.rows; ++row) host_map[row] = kValidRows - 1 - row;
        map        = to_device(host_map);
        map_tensor = Tensor(map.span(), DType::I32, {profile.rows});
    }
    const auto expected =
        expected_order(profile.winner_rows, profile.mapped_ids ? &host_map : nullptr);
    const auto launch = [&](const Tensor& input, Tensor& ids, Tensor& scores,
                            MemoryArena& workspace, CudaExecutionView cuda) {
        if (profile.mapped_ids) {
            ops::linear_topk(input, fixture.weight, map_tensor, ids, scores, workspace, cuda);
        } else {
            ops::linear_topk(input, fixture.weight, kValidRows, ids, scores, workspace, cuda);
        }
    };

    DeviceBuffer ids(ninfer::test::cuda_environment().context.device(),
                     static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(std::int32_t));
    DeviceBuffer scores(ninfer::test::cuda_environment().context.device(),
                        static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(float));
    int failures = 0;
    for (int columns : eager_cases) {
        GuardedDeviceBuffer x(static_cast<std::size_t>(kHidden) * columns * 2);
        GuardedDeviceBuffer out_ids(static_cast<std::size_t>(kTopK) * columns * 4);
        GuardedDeviceBuffer out_scores(static_cast<std::size_t>(kTopK) * columns * 4);
        cuda_check(cudaMemcpy(x.data(), hidden.data(), x.bytes(), cudaMemcpyDeviceToDevice),
                   "copy input fixture");
        const auto before = from_device<std::uint16_t>(x.data(), x.bytes() / 2);
        const auto exact  = ops::linear_topk_workspace_capacity_bytes(
            fixture.weight.qtype, fixture.weight.n, kHidden, columns, columns);
        GuardedDeviceBuffer scratch(exact);
        MemoryArena point_workspace(scratch.span().subspan(0, exact));
        Tensor hidden_tensor(x.span(), DType::BF16, {kHidden, columns});
        Tensor ids_tensor(out_ids.span(), DType::I32, {kTopK, columns});
        Tensor scores_tensor(out_scores.span(), DType::FP32, {kTopK, columns});
        out_ids.fill(0xcd);
        out_scores.fill(0xff);
        launch(hidden_tensor, ids_tensor, scores_tensor, point_workspace,
               ninfer::test::cuda_environment().default_execution);
        cuda_synchronize();
        failures += verify_invocation(profile.label, columns, ids_tensor, scores_tensor, base_score,
                                      expected);
        failures += out_ids.verify_guards("ids tail");
        failures += out_scores.verify_guards("scores tail");
        failures += scratch.verify_guards("workspace tail");
        failures += x.verify_guards("hidden guards");
        if (from_device<std::uint16_t>(x.data(), x.bytes() / 2) != before) {
            std::cerr << "linear_topk modified hidden\n";
            ++failures;
        }
        if (point_workspace.used() != 0 || point_workspace.peak_used() > exact) {
            std::cerr << "linear_topk workspace scope/peak failure\n";
            ++failures;
        }
    }

    DeviceContext context;
    cuda_synchronize();
    const auto original = from_device<std::uint16_t>(hidden.data(), hidden.size() / 2);
    auto changed        = original;
    for (auto& bits : changed) bits = f32_to_bf16(bf16_to_f32(bits) * 0.5F);
    auto changed_score = base_score;
    for (auto& score : changed_score) score *= 0.5;
    for (int graph_columns : graph_cases) {
        const auto exact = ops::linear_topk_workspace_capacity_bytes(
            profile.qtype, profile.rows, kHidden, graph_columns, graph_columns);
        GuardedDeviceBuffer graph_point_scratch(exact);
        MemoryArena graph_workspace(graph_point_scratch.span());
        Tensor graph_hidden(hidden.span(), DType::BF16, {kHidden, graph_columns});
        Tensor graph_ids(ids.span(), DType::I32, {kTopK, graph_columns});
        Tensor graph_scores(scores.span(), DType::FP32, {kTopK, graph_columns});
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(context.stream(), [&] {
            launch(graph_hidden, graph_ids, graph_scores, graph_workspace,
                   context.execution_view());
        });
        graph.instantiate(definition);
        for (int replay = 0; replay < 2; ++replay) {
            const auto& input = replay ? changed : original;
            hidden.copy_from_host(input.data(), hidden.size());
            ids.fill(0xcd);
            scores.fill(0xff);
            cuda_synchronize();
            graph.launch(context.stream());
            cuda_synchronize(context.stream());
            failures += verify_invocation(profile.label, graph_columns, graph_ids, graph_scores,
                                          replay ? changed_score : base_score, expected);
            failures += linear_common::verify_preserved(
                hidden.data(), std::as_bytes(std::span(input)), "graph hidden");
            if (graph_workspace.used() != 0 || graph_workspace.peak_used() > exact) ++failures;
        }
        failures += graph_point_scratch.verify_guards("graph workspace tail");
    }
    hidden.copy_from_host(original.data(), hidden.size());
    if (zero_ties)
        failures += verify_zero_ties(fixture, profile.mapped_ids ? &map_tensor : nullptr,
                                     profile.mapped_ids ? &host_map : nullptr);
    if (profile.mapped_ids && from_device<std::int32_t>(map.data(), host_map.size()) != host_map) {
        std::cerr << "linear_topk modified id map\n";
        ++failures;
    }
    return failures;
}

#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
constexpr int kFull2048Width        = 2048;
constexpr int kFull2048GraphColumns = 2051;
constexpr std::array kFull2048Columns{
    1, 7, 14, 16, 24, 28, 47, 56, 80, 112, 128, 129, 256, 260, 300, kFull2048GraphColumns};

std::vector<double> write_full2048_row(FixtureWeight& fixture, std::span<const int> rows, int phase,
                                       int factor) {
    const bool fp8       = fixture.weight.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const int num_scales = fp8 ? 1 : kFull2048Width / 64;
    std::vector<std::uint8_t> codes(fp8 ? kFull2048Width : kFull2048Width / 2);
    std::vector<std::uint16_t> scales(num_scales);
    for (int g = 0; g < num_scales; ++g) {
        scales[g] = fp8 ? f32_to_bf16(static_cast<float>(factor))
                        : quantized_weight::detail::f32_to_f16((factor + (g + phase) % 5) / 64.0F);
    }
    for (int k = 0; k < kFull2048Width; ++k) {
        const int sample    = k * 3 + k / 13 + phase * 5;
        const bool negative = (k / 7 + phase) % 5 == 0;
        if (fp8) {
            constexpr std::uint8_t magnitudes[]{0x18, 0x24, 0x30, 0x32, 0x34, 0x38, 0x3e, 0x40};
            codes[k] = magnitudes[sample % 8] | (negative ? 0x80 : 0);
        } else {
            const int magnitude = 1 + sample % 7;
            const int code      = negative ? -magnitude : magnitude;
            codes[k / 2] |= (code & 15) << (4 * (k % 2));
        }
    }
    for (int row : rows) {
        fixture.payload.copy_from_host(codes.data(), codes.size(), row * codes.size());
        fixture.payload.copy_from_host(scales.data(), scales.size() * sizeof(scales[0]),
                                       fixture.scale_offset +
                                           row * scales.size() * sizeof(scales[0]));
    }

    // Decode the uploaded bytes into the represented weights for the FP64 dot products.
    std::vector<double> weights(kFull2048Width);
    for (int k = 0; k < kFull2048Width; ++k) {
        if (fp8) {
            weights[k] = static_cast<double>(quantized_weight::detail::decode_e4m3fn(codes[k])) *
                         bf16_to_f32(scales[0]);
        } else {
            const int nibble = (codes[k / 2] >> (4 * (k % 2))) & 15;
            const int value  = nibble < 8 ? nibble : nibble - 16;
            weights[k] =
                static_cast<double>(value) * quantized_weight::detail::f16_to_f32(scales[k / 64]);
        }
    }
    return weights;
}

template <class F>
int expect_invalid_topk(const char* label, F&& run) {
    try {
        run();
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << "linear_topk accepted " << label << '\n';
    return 1;
}

int run_full2048(QType qtype, std::span<const std::size_t> selected) {
    const int max_columns = kFull2048Columns[selected.back()];
    auto fixture          = qtype == QType::FP8_E4M3FN_ROW_BF16
                                ? make_fp8(kFull2048Width)
                                : make_rowsplit(qtype, kFullRows, kFull2048Width);
    std::vector<std::vector<double>> weights;
    for (std::size_t i = 0; i < kFullWinnerRows.size(); ++i) {
        // Tie the first and last planted rows, including the last valid physical row.
        const bool tied = i == 0 || i + 1 == kFullWinnerRows.size();
        weights.push_back(write_full2048_row(fixture, std::span(&kFullWinnerRows[i], 1),
                                             tied ? 0 : static_cast<int>(i),
                                             tied ? 32 : static_cast<int>(i)));
    }
    std::array<int, kFullRows - kValidRows> padded_rows;
    for (int row = kValidRows; row < kFullRows; ++row) padded_rows[row - kValidRows] = row;
    const auto sentinel = write_full2048_row(fixture, padded_rows, 0, 512);

    // All other rows represent zero. Only the first 16 of those can reach the top 16.
    std::vector<std::pair<double, int>> zero_candidates;
    for (int row = 0; zero_candidates.size() < kTopK; ++row) {
        if (std::find(kFullWinnerRows.begin(), kFullWinnerRows.end(), row) == kFullWinnerRows.end())
            zero_candidates.emplace_back(0.0, row);
    }
    std::vector<std::uint16_t> input(static_cast<std::size_t>(kFull2048Width) * max_columns);
    std::vector<std::pair<double, int>> reference;
    for (int column = 0; column < max_columns; ++column) {
        const auto offset = static_cast<std::size_t>(column) * kFull2048Width;
        const bool zero   = column % 19 == 6;
        for (int k = 0; k < kFull2048Width; ++k) {
            const int sample  = (column * 13 + k * 11 + (column + 3) * (k / 16)) % 25 - 4;
            input[offset + k] = f32_to_bf16(zero ? 0.0F : sample / 32.0F);
        }
        const auto dot = [&](const std::vector<double>& row) {
            double score = 0.0;
            for (int k = 0; k < kFull2048Width; ++k)
                score += row[k] * bf16_to_f32(input[offset + k]);
            return score;
        };
        auto candidates = zero_candidates;
        for (std::size_t i = 0; i < weights.size(); ++i)
            candidates.emplace_back(dot(weights[i]), kFullWinnerRows[i]);
        std::partial_sort(candidates.begin(), candidates.begin() + kTopK, candidates.end(),
                          [](const auto& lhs, const auto& rhs) {
                              return lhs.first > rhs.first ||
                                     (lhs.first == rhs.first && lhs.second < rhs.second);
                          });
        if (!zero && dot(sentinel) <= candidates.front().first)
            throw std::logic_error("linear_topk fixture sentinel must outrank the valid prefix");
        reference.insert(reference.end(), candidates.begin(), candidates.begin() + kTopK);
    }

    const auto capacity = [qtype](int first, int last) {
        return ops::linear_topk_workspace_capacity_bytes(qtype, kFullRows, kFull2048Width, first,
                                                         last);
    };
    const auto execution = cuda_environment().default_execution;
    auto hidden          = to_device(input);
    int failures         = 0;
    for (const auto index : selected) {
        const int columns = kFull2048Columns[index];
        const auto label =
            std::string(linear_suite::format_name(qtype)) + " K=2048 T=" + std::to_string(columns);
        const auto exact = capacity(columns, columns);
        const auto count = static_cast<std::size_t>(columns) * kTopK;
        GuardedDeviceBuffer ids(count * sizeof(int)), scores(count * sizeof(float)), scratch(exact);
        ids.fill(0xcd);
        scores.fill(0xff);
        const Tensor x(hidden.span(), DType::BF16, {kFull2048Width, columns});
        Tensor out_ids(ids.span(), DType::I32, {kTopK, columns});
        Tensor out_scores(scores.span(), DType::FP32, {kTopK, columns});
        MemoryArena workspace(scratch.span());
        if (index == selected.front()) {
            for (int invalid : {0, kValidRows - 1, kValidRows + 1, kFullRows})
                failures += expect_invalid_topk("an invalid valid_rows", [&] {
                    ops::linear_topk(x, fixture.weight, invalid, out_ids, out_scores, workspace,
                                     execution);
                });
            const Tensor wrong_width(hidden.span(), DType::BF16, {kFull2048Width - 16, columns});
            failures += expect_invalid_topk("a mismatched hidden width", [&] {
                ops::linear_topk(wrong_width, fixture.weight, kValidRows, out_ids, out_scores,
                                 workspace, execution);
            });
            auto missing_scales   = fixture.weight;
            missing_scales.scales = nullptr;
            failures += expect_invalid_topk("a missing weight scale plane", [&] {
                ops::linear_topk(x, missing_scales, kValidRows, out_ids, out_scores, workspace,
                                 execution);
            });
        }
        if (columns == kFull2048GraphColumns) {
            DeviceContext context;
            DecodeGraphDefinition definition;
            DecodeGraphExecutable graph;
            cuda_synchronize();
            definition.capture(context.stream(), [&] {
                ops::linear_topk(x, fixture.weight, kValidRows, out_ids, out_scores, workspace,
                                 context.execution_view());
            });
            graph.instantiate(definition);
            graph.launch(context.stream());
            cuda_synchronize(context.stream());
        } else {
            ops::linear_topk(x, fixture.weight, kValidRows, out_ids, out_scores, workspace,
                             execution);
            cuda_synchronize();
        }
        const auto got_ids    = from_device<int>(ids.data(), count);
        const auto got_scores = from_device<float>(scores.data(), count);
        std::vector<double> expected_scores(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto [expected_score, expected_id] = reference[i];
            if (got_ids[i] != expected_id) {
                std::cerr << label << " column=" << i / kTopK << " rank=" << i % kTopK
                          << " id=" << got_ids[i] << " expected=" << expected_id
                          << (got_ids[i] >= kValidRows ? " (outside valid rows)" : "") << '\n';
                ++failures;
            }
            expected_scores[i] = expected_score;
        }
        failures +=
            verify_reduction(label, std::vector<double>(got_scores.begin(), got_scores.end()),
                             expected_scores, kA16ScoreCriterion);
        if (workspace.used() != 0 || align_up(workspace.peak_used(), 256) != exact) {
            std::cerr << label << " workspace capacity does not match aligned peak usage\n";
            ++failures;
        }
        failures += ids.verify_guards("full 2048 ids") + scores.verify_guards("full 2048 scores") +
                    scratch.verify_guards("full 2048 workspace");
    }
    std::size_t point_maximum = 0;
    for (int columns = 1; columns <= max_columns; ++columns)
        point_maximum = std::max(point_maximum, capacity(columns, columns));
    if (capacity(1, max_columns) != point_maximum) {
        std::cerr << "linear_topk interval workspace capacity misses a point high-water mark\n";
        ++failures;
    }
    failures += linear_common::verify_preserved(hidden.data(), std::as_bytes(std::span(input)),
                                                "full 2048 hidden");
    return failures;
}
#endif

} // namespace

void add_topk_keys_cases(ninfer::test::linear_suite::Suite&);

int main(int argc, char** argv) {
    linear_suite::Suite suite;
    add_topk_keys_cases(suite);
#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
    for (const auto qtype : {QType::FP8_E4M3FN_ROW_BF16, QType::Q4_G64_FP16}) {
        std::vector<linear_suite::Case> cases;
        for (int columns : kFull2048Columns) {
            const auto execution = columns == kFull2048GraphColumns
                                       ? linear_suite::Execution::Graph
                                       : linear_suite::Execution::Eager;
            cases.push_back(linear_suite::make_case(
                linear_suite::format_name(qtype), kFullRows, kFull2048Width, columns,
                ops::LinearPolicy::A16Only, execution, "valid-prefix/ranked"));
        }
        suite.add(std::move(cases),
                  [qtype](auto selected, auto) { return run_full2048(qtype, selected); });
    }
#endif
    const Profile profiles[]{
        {.qtype       = QType::Q8_G32_FP16,
         .label       = "q8-full",
         .rows        = kFullRows,
         .winner_rows = kFullWinnerRows,
         .mapped_ids  = false},
        {.qtype       = QType::FP8_E4M3FN_ROW_BF16,
         .label       = "fp8-full",
         .rows        = kFullRows,
         .winner_rows = kFullWinnerRows,
         .mapped_ids  = false},
        {.qtype       = QType::Q4_G64_FP16,
         .label       = "q4-optimized",
         .rows        = kShortRows,
         .winner_rows = kShortWinnerRows,
         .mapped_ids  = true},
    };
    for (const auto& profile : profiles) {
        struct Invocation {
            int t;
            bool graph;
            bool ties;
        };

        std::vector<Invocation> calls;
        for (int t : test_columns()) calls.push_back({t, false, false});
        for (int t : {1,  8,  9,  16, 17, 24, 25, 32,  33,  48,  49, 64,
                      65, 80, 81, 88, 89, 96, 97, 112, 113, 120, 129})
            calls.push_back({t, true, false});
        calls.push_back({3, false, true});
        std::vector<linear_suite::Case> cases;
        for (const auto& call : calls)
            cases.push_back(linear_suite::make_case(
                linear_suite::format_name(profile.qtype), profile.rows, kHidden, call.t,
                ops::LinearPolicy::A16Only,
                call.graph ? linear_suite::Execution::Graph : linear_suite::Execution::Eager,
                std::string(profile.mapped_ids ? "mapped" : "valid-prefix") +
                    (call.ties ? "/zero-ties" : "/ranked")));
        suite.add(std::move(cases), [profile, calls](auto selected, auto declared) {
            std::vector<int> eager, graph;
            bool ties = false;
            for (auto index : selected) {
                const auto call = calls[index];
                if (call.ties)
                    ties = true;
                else
                    (call.graph ? graph : eager).push_back(call.t);
            }
            const auto input = make_hidden();
            auto hidden      = to_device(input);
            return run_profile(profile, hidden, base_scores(profile.qtype, input), eager, graph,
                               ties);
        });
    }
    return suite.main(argc, argv);
}
