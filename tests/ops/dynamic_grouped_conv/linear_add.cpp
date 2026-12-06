#include "ops/suite.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "core/decode_graph.h"
#include "core/device.h"

#include "ops/input_projection_test_common.h"
#include "ops/op_tester.h"
#include "ops/linear_common.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kTaps  = 2;
constexpr std::int32_t kSides = 2;

constexpr std::array<std::int32_t, 27> kLegacySampledRows{
    0,   7,   8,   15,  16,   17,   31,   32,   63,   64,   127,  128,  255, 256,
    319, 320, 639, 640, 1023, 1024, 2047, 2048, 2559, 2560, 4095, 4096, 5119};
constexpr std::array<std::pair<int, int>, 6> kGraphCases{
    {{3, 3}, {13, 5}, {11, 7}, {14, 6}, {15, 6}, {16, 8}}};
constexpr std::array<std::pair<int, int>, 4> kGraphCases2048{{{8, 1}, {8, 11}, {15, 6}, {8, 16}}};
constexpr ReductionCriterion kCriterion{/*relative_l2=*/3.2e-3,
                                        /*gross_absolute=*/1.0e-3,
                                        /*gross_relative=*/2.0e-3};

bool is_graph_case(int hidden, std::pair<int, int> shape) {
    const std::span<const std::pair<int, int>> cases =
        hidden == 2048 ? std::span<const std::pair<int, int>>(kGraphCases2048) : kGraphCases;
    return std::find(cases.begin(), cases.end(), shape) != cases.end();
}

std::uint32_t mix32(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float signed_pattern(std::uint32_t index, std::uint32_t seed, float scale) {
    const std::uint32_t mixed = mix32(index ^ (seed * 0x9e3779b9U));
    int centered              = static_cast<int>((mixed >> 8) & 0xffU) - 128;
    if (centered == 0) { centered = (index & 1U) == 0 ? 1 : -1; }
    return static_cast<float>(centered) * scale;
}

std::vector<float> make_activation(int input_rows, int columns) {
    std::vector<float> result(static_cast<std::size_t>(input_rows) * columns);
    for (std::int32_t col = 0; col < columns; ++col) {
        for (std::int32_t row = 0; row < input_rows; ++row) {
            result[static_cast<std::size_t>(col) * input_rows + row] = signed_pattern(
                static_cast<std::uint32_t>(static_cast<std::uint64_t>(col) * input_rows + row),
                101U + static_cast<std::uint32_t>(input_rows), 1.0F / 32768.0F);
        }
    }
    round_to_bf16(result);
    return result;
}

std::vector<std::uint16_t> make_base_kernel(int hidden) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * kTaps * kSides);
    for (std::int32_t side = 0; side < kSides; ++side) {
        for (std::int32_t tap = 0; tap < kTaps; ++tap) {
            for (std::int32_t row = 0; row < hidden; ++row) {
                const float center =
                    side == 1 ? (tap == 0 ? 0.375F : -0.15625F) : (tap == 0 ? -0.25F : 0.0625F);
                const float variation =
                    signed_pattern(static_cast<std::uint32_t>((side * kTaps + tap) * hidden + row),
                                   211U, 1.0F / 32768.0F);
                result[static_cast<std::size_t>(side * kTaps + tap) * hidden + row] =
                    f32_to_bf16(center + variation);
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> make_finish_delta(int hidden, int columns) {
    const int groups = hidden / 16;
    std::vector<std::uint16_t> result(static_cast<std::size_t>(groups) * kTaps * columns);
    for (std::int32_t col = 0; col < columns; ++col) {
        for (std::int32_t tap = 0; tap < kTaps; ++tap) {
            for (std::int32_t group = 0; group < groups; ++group) {
                const float center = tap == 0 ? 0.046875F : -0.03125F;
                const float variation =
                    signed_pattern(static_cast<std::uint32_t>((col * kTaps + tap) * groups + group),
                                   307U, 1.0F / 65536.0F);
                result[(static_cast<std::size_t>(col) * kTaps + tap) * groups + group] =
                    f32_to_bf16(center + variation);
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> make_residual(int hidden, int columns) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * columns);
    for (std::int32_t col = 0; col < columns; ++col) {
        for (std::int32_t row = 0; row < hidden; ++row) {
            const float value = signed_pattern(
                static_cast<std::uint32_t>(static_cast<std::uint64_t>(col) * hidden + row), 401U,
                1.0F / 4096.0F);
            result[static_cast<std::size_t>(col) * hidden + row] = f32_to_bf16(value);
        }
    }
    return result;
}

std::vector<double> projection_oracle(const quantized_weight::PackedWeight& weight,
                                      const std::vector<float>& activation,
                                      std::span<const int> rows, int columns) {
    const int input_rows = weight.weight.k;
    // Q8 code times FP16 scale is exact in FP32. Decode once, then accumulate in FP64.
    const auto decoded = quantized_weight::materialize_rows_fp32(weight, rows);
    std::vector<double> projection(rows.size() * columns);
    parallel_rows(
        rows.size(), std::uint64_t(projection.size()) * input_rows, [&](int first, int last) {
            for (int sample = first; sample < last; ++sample) {
                const auto* coefficients = decoded.data() + std::size_t(sample) * input_rows;
                for (int col = 0; col < columns; ++col) {
                    const auto* input = activation.data() + std::size_t(col) * input_rows;
                    double value      = 0.0;
                    for (int k = 0; k < input_rows; ++k)
                        value += double(coefficients[k]) * double(input[k]);
                    projection[std::size_t(sample) * columns + col] = value;
                }
            }
        });
    return projection;
}

std::vector<double> result_oracle(const std::vector<double>& projection,
                                  const std::vector<std::uint16_t>& base_kernel,
                                  const std::vector<std::uint16_t>& finish_delta,
                                  const std::vector<std::uint16_t>& residual,
                                  std::span<const int> rows, int hidden, int width,
                                  int batch_size) {
    const std::int32_t cols             = width * batch_size;
    const int groups                    = hidden / 16;
    const std::size_t projection_stride = projection.size() / rows.size();
    std::vector<double> result;
    result.reserve(rows.size() * cols);
    for (std::size_t sample = 0; sample < rows.size(); ++sample) {
        const std::int32_t row   = rows[sample];
        const std::int32_t group = row / 16;
        for (std::int32_t col = 0; col < cols; ++col) {
            const std::size_t residual_offset = static_cast<std::size_t>(col) * hidden + row;
            const std::size_t delta0_offset =
                (static_cast<std::size_t>(col) * kTaps) * groups + group;
            const double current_coefficient =
                static_cast<double>(bf16_to_f32(base_kernel[2 * hidden + row])) +
                static_cast<double>(bf16_to_f32(finish_delta[delta0_offset]));
            double value = static_cast<double>(bf16_to_f32(residual[residual_offset])) +
                           current_coefficient * projection[sample * projection_stride + col];
            if ((col % width) != 0) {
                const double previous_coefficient =
                    static_cast<double>(bf16_to_f32(base_kernel[3 * hidden + row])) +
                    static_cast<double>(bf16_to_f32(finish_delta[delta0_offset + groups]));
                value += previous_coefficient * projection[sample * projection_stride + col - 1];
            }
            result.push_back(value);
        }
    }
    return result;
}

std::vector<double> gather_actual(const void* device, std::span<const int> rows, int hidden,
                                  int cols) {
    const std::vector<double> full =
        from_device_bf16(device, static_cast<std::size_t>(hidden) * cols);
    std::vector<double> result;
    result.reserve(rows.size() * cols);
    for (const int row : rows) {
        for (std::int32_t col = 0; col < cols; ++col) {
            result.push_back(full[static_cast<std::size_t>(col) * hidden + row]);
        }
    }
    return result;
}

int run_profile(int hidden, int input_rows, std::span<const std::pair<int, int>> cases) {
    int max_columns = 0;
    int max_batch   = 0;
    for (auto [width, batch_size] : cases) {
        max_columns = std::max(max_columns, width * batch_size);
        max_batch   = std::max(max_batch, batch_size);
    }
    std::vector<int> rows;
    if (hidden == 2048) {
        rows.resize(hidden);
        std::iota(rows.begin(), rows.end(), 0);
    } else {
        rows.assign(kLegacySampledRows.begin(), kLegacySampledRows.end());
    }
    const std::vector<float> activation = make_activation(input_rows, max_columns);
    std::vector<std::uint16_t> activation_bits(activation.size());
    std::transform(activation.begin(), activation.end(), activation_bits.begin(), f32_to_bf16);
    const std::vector<std::uint16_t> base_kernel  = make_base_kernel(hidden);
    const std::vector<std::uint16_t> finish_delta = make_finish_delta(hidden, max_columns);
    const std::vector<std::uint16_t> residual     = make_residual(hidden, max_columns);

    quantized_weight::PatternedWeightOptions weight_options;
    weight_options.row_split_scale = quantized_weight::RowSplitScalePattern::Tiny;
    weight_options.row_split_codes = quantized_weight::RowSplitCodePattern::Hashed;
    input_projection::DevicePackedWeight projection_weight(quantized_weight::make_patterned_weight(
        QType::Q8_G32_FP16, hidden, input_rows, 503U + static_cast<std::uint32_t>(input_rows),
        weight_options));
    const std::vector<double> projection =
        projection_oracle(projection_weight.host, activation, rows, max_columns);

    DeviceBuffer activation_device = to_device(activation_bits);
    DeviceBuffer base_device       = to_device(base_kernel);
    DeviceBuffer delta_device      = to_device(finish_delta);
    const std::size_t capacity     = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
        hidden, input_rows, 2, 16, 1, max_batch);

    Tensor base(base_device.span(), DType::BF16, {hidden, kTaps, kSides});
    const Weight weight = projection_weight.view();
    int failures        = 0;
    for (auto [width, batch_size] : cases) {
        const std::size_t bytes =
            static_cast<std::size_t>(hidden) * width * batch_size * sizeof(std::uint16_t);
        const auto exact = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
            hidden, input_rows, width, width, batch_size, batch_size);
        if (exact > capacity)
            throw std::runtime_error("workspace interval does not cover exact shape");
        GuardedDeviceBuffer scratch(exact);
        MemoryArena workspace(scratch.span().subspan(0, exact));
        GuardedDeviceBuffer residual_device(bytes);
        Tensor x(activation_device.span(), DType::BF16, {input_rows, width, batch_size});
        Tensor delta(delta_device.span(), DType::BF16, {hidden / 16, kTaps, width, batch_size});
        Tensor residual_view(residual_device.span(), DType::BF16, {hidden, width, batch_size});
        const auto expected   = result_oracle(projection, base_kernel, finish_delta, residual, rows,
                                              hidden, width, batch_size);
        const bool graph_case = is_graph_case(hidden, {width, batch_size});
        const auto verify     = [&](const std::string& label) {
            failures += verify_reduction(
                label, gather_actual(residual_device.data(), rows, hidden, width * batch_size),
                expected, kCriterion);
            failures += residual_device.verify_guards(label);
            failures += scratch.verify_guards(label + " workspace");
            if (workspace.used() != 0 || workspace.peak_used() != exact) {
                std::cerr << label << ": workspace mismatch\n";
                ++failures;
            }
        };
        for (int replay = 0; replay < (graph_case ? 2 : 1); ++replay) {
            residual_device.copy_from_host(residual.data(), bytes);
            workspace.reset_peak();
            const std::string label =
                "dynamic conv add H=" + std::to_string(hidden) +
                " C=" + std::to_string(input_rows) + " W=" + std::to_string(width) +
                " B=" + std::to_string(batch_size) + " graph=" + std::to_string(replay);
            const auto launch = [&](CudaExecutionView cuda) {
                ops::linear_dynamic_grouped_conv_add(x, weight, base, delta, residual_view,
                                                     workspace, cuda);
            };
            if (replay) {
                DeviceContext context;
                cuda_synchronize();
                DecodeGraphDefinition definition;
                DecodeGraphExecutable executable;
                definition.capture(context.stream(), [&] { launch(context.execution_view()); });
                executable.instantiate(definition);
                for (int iteration = 0; iteration < 2; ++iteration) {
                    cuda_check(cudaMemcpyAsync(residual_device.data(), residual.data(), bytes,
                                               cudaMemcpyHostToDevice, context.stream()),
                               "reset graph residual");
                    executable.launch(context.stream());
                    cuda_synchronize(context.stream());
                    verify(label + " phase=" + std::to_string(iteration));
                }
            } else {
                launch(ninfer::test::cuda_environment().default_execution);
                cuda_synchronize();
                verify(label);
            }
        }
    }

    failures += linear_common::verify_preserved(activation_device.data(),
                                                std::as_bytes(std::span(activation_bits)),
                                                "linear dynamic grouped conv add x");
    failures +=
        linear_common::verify_preserved(base_device.data(), std::as_bytes(std::span(base_kernel)),
                                        "linear dynamic grouped conv add base");
    failures +=
        linear_common::verify_preserved(delta_device.data(), std::as_bytes(std::span(finish_delta)),
                                        "linear dynamic grouped conv add delta");
    failures += projection_weight.verify_preserved("linear dynamic grouped conv add weight");
    return failures;
}

int verify_geometry_rejection() {
    constexpr int hidden = 2048, input_rows = 4096, width = 2, batch = 1;
    const auto initial    = make_residual(hidden, width);
    auto input            = to_device(std::vector<std::uint16_t>(input_rows * width));
    auto base_storage     = to_device(make_base_kernel(hidden));
    auto delta_storage    = to_device(make_finish_delta(hidden, width));
    auto residual_storage = to_device(initial);
    input_projection::DevicePackedWeight projection(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, hidden, input_rows, 503U));
    const auto capacity = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
        hidden, 2048, width, width, batch, batch);
    GuardedDeviceBuffer scratch(capacity);
    MemoryArena workspace(scratch.span());
    Tensor x(input.span(), DType::BF16, {input_rows, width, batch});
    Tensor base(base_storage.span(), DType::BF16, {hidden, kTaps, kSides});
    Tensor delta(delta_storage.span(), DType::BF16, {hidden / 16, kTaps, width, batch});
    Tensor residual(residual_storage.span(), DType::BF16, {hidden, width, batch});

    try {
        ops::linear_dynamic_grouped_conv_add(x, projection.view(), base, delta, residual, workspace,
                                             cuda_environment().default_execution);
    } catch (const std::invalid_argument&) {
        return verify_exact("rejected add residual",
                            from_device<std::uint16_t>(residual_storage, initial.size()), initial) +
               (workspace.used() != 0 || workspace.peak_used() != 0);
    }
    cuda_synchronize();
    std::cerr << "linear dynamic grouped conv add accepted H=2048, C=4096\n";
    return 1;
}

int verify_workspace_queries() {
    int failures = 0;
    for (auto args : std::array<std::array<int, 6>, 7>{{{2048, 4096, 2, 16, 1, 16},
                                                        {2048, 17408, 2, 16, 1, 16},
                                                        {5120, 2048, 2, 16, 1, 16},
                                                        {4096, 6144, 2, 16, 1, 16},
                                                        {2048, 2048, 1, 16, 1, 16},
                                                        {2048, 6144, 2, 17, 1, 16},
                                                        {2048, 6144, 2, 16, 0, 16}}}) {
        try {
            (void)ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                args[0], args[1], args[2], args[3], args[4], args[5]);
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    if (failures) std::cerr << "add workspace query accepted an invalid geometry or interval\n";
    return failures;
}

} // namespace

void add_linear_conv_add_cases(ninfer::test::OpSuite& suite) {
    suite.add("linear_conv_add/k4096/w2/b17",
              [] {
                  const std::array cases{std::pair{2, 17}};
                  return run_profile(5120, 4096, cases);
              },
              {{"suite", "concurrency"}});
    suite.add("linear_conv_add/h2048/geometry-rejection", verify_geometry_rejection);
    suite.add("linear_conv_add/workspace-queries", verify_workspace_queries);
    for (auto [hidden, input_rows] :
         {std::pair{5120, 4096}, {5120, 17408}, {2048, 2048}, {2048, 6144}}) {
        std::vector<std::pair<int, int>> shapes;
        if (hidden == 2048) {
            for (int width : {2, 4, 16})
                for (int batch : {1, 2, 4, 8, 16}) shapes.emplace_back(width, batch);
            for (int batch = 1; batch <= 16; ++batch) shapes.emplace_back(8, batch);
            shapes.insert(shapes.end(), {{15, 6}, {7, 13}});
        } else {
            for (int width = 2; width <= 16; ++width)
                for (int batch = 1; batch <= 8; ++batch) shapes.emplace_back(width, batch);
        }
        std::vector<OpCase> cases;
        const std::string prefix = hidden == 2048 ? "linear_conv_add/h2048/k" : "linear_conv_add/k";
        for (auto [width, batch] : shapes) {
            const bool graph = is_graph_case(hidden, {width, batch});
            cases.push_back({prefix + std::to_string(input_rows) + "/w" + std::to_string(width) +
                                 "/b" + std::to_string(batch),
                             {{"execution", graph ? "graph" : "eager"}, {"format", "q8"}}});
        }
        suite.add(std::move(cases),
                  [shapes = std::move(shapes), hidden, input_rows](auto selected) {
                      std::vector<std::pair<int, int>> cases;
                      for (auto i : selected) cases.push_back(shapes[i]);
                      return run_profile(hidden, input_rows, cases);
                  });
    }
}
