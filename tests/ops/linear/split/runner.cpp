#include "ops/linear/split/runner.h"

#include "core/decode_graph.h"
#include "core/weight_view.h"
#include "cuda_fixture.h"
#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/weight_input.h"
#include "ops/input_projection_test_common.h"
#include "ops/linear/weights.h"

#include <memory>
#include <numeric>
#include <set>

namespace ninfer::test::linear_split {
namespace {

using input_projection::DevicePackedWeight;

struct Outputs {
    std::vector<std::unique_ptr<GuardedDeviceBuffer>> backing;
    std::vector<Tensor> views;
    std::vector<void*> gaps;

    Outputs(const Profile& profile, int tokens, bool shared) {
        std::uint16_t* next = nullptr;
        if (shared) {
            std::size_t words = 0;
            for (int rows : profile.outputs) words += std::size_t(rows) * tokens + 128;
            backing.push_back(std::make_unique<GuardedDeviceBuffer>(words * 2));
            next = static_cast<std::uint16_t*>(backing.back()->data());
        }
        for (int rows : profile.outputs) {
            void* data = next;
            if (shared) {
                next += std::size_t(rows) * tokens;
                gaps.push_back(next);
                next += 128;
            } else {
                backing.push_back(
                    std::make_unique<GuardedDeviceBuffer>(std::size_t(rows) * tokens * 2));
                data = backing.back()->data();
            }
            views.emplace_back(data, backing.back()->device(), DType::BF16,
                               std::initializer_list<std::int32_t>{rows, tokens});
        }
    }

    void poison() {
        for (auto& buffer : backing) buffer->fill(0xff);
    }

    int verify_guards(std::string_view label) const {
        int failures = 0;
        for (const auto& buffer : backing) failures += buffer->verify_guards(label);
        for (const void* gap : gaps)
            failures += verify_exact((std::string(label) + " gap").c_str(),
                                     from_device<std::uint16_t>(gap, 128),
                                     std::vector<std::uint16_t>(128, 0xffff));
        return failures;
    }
};

ReductionCriterion criterion(const Profile& profile, ops::LinearPolicy policy) {
    switch (policy) {
    case ops::LinearPolicy::A16Only:
        return profile.a16;
    case ops::LinearPolicy::AllowA8:
        return {0.04, 1.0 / 256.0, 0.06};
    case ops::LinearPolicy::AllowA4:
        return {0.16, profile.a4_absolute, 0.16};
    }
    throw std::invalid_argument("unknown Linear policy");
}

std::vector<int> columns_to_check(const Invocation& call) {
    if (call.columns == Columns::All || (call.columns != Columns::Seven && call.t <= 32))
        return linear_common::all_indices(call.t);
    if (call.columns == Columns::Seven) return linear_common::sampled_indices(call.t);
    std::set<int> columns{0, 1, call.t / 2, call.t - 2, call.t - 1};
    if (call.columns == Columns::HeadBoundaries) columns.insert({15, 16, 31, 32});
    return {columns.begin(), columns.end()};
}

int verify_output(const Profile& profile, const Invocation& call,
                  const std::vector<std::unique_ptr<DevicePackedWeight>>& parents,
                  const Outputs& outputs, const std::vector<float>& input,
                  std::span<const float> bias) {
    int failures = outputs.verify_guards(call.id);
    std::vector<std::vector<std::uint16_t>> values;
    for (const auto& output : outputs.views) {
        values.push_back(
            from_device<std::uint16_t>(output.data, std::size_t(output.ne[0]) * call.t));
        if (std::any_of(values.back().begin(), values.back().end(),
                        [](auto bits) { return (bits & 0x7f80) == 0x7f80; })) {
            std::cerr << call.id << ": unwritten or non-finite output\n";
            ++failures;
        }
    }
    const auto columns = columns_to_check(call);
    if (call.token_axis) {
        const int t = call.token_axis, b = call.t / t;
        for (std::size_t i = 0; i < profile.regions.size(); ++i) {
            const auto region = profile.regions[i];
            if (region.head_dim == 0 || call.t % t)
                throw std::invalid_argument("invalid T/B fixture");
            const auto& matrix = outputs.views[i];
            const bool single  = region.rows == region.head_dim;
            const auto heads =
                single ? matrix.view({region.head_dim, t, b})
                       : matrix.view({region.head_dim, region.rows / region.head_dim, t, b});
            const int token_axis = single ? 1 : 2, batch_axis = single ? 2 : 3;
            if (heads.data != matrix.data || !heads.is_contiguous()) ++failures;
            // Read the actual downstream addresses, including the second batch's first column.
            for (int batch = 0; batch < b; ++batch)
                for (int token = 0; token < t; ++token) {
                    const auto* address = static_cast<const std::byte*>(heads.data) +
                                          token * heads.nb[token_axis] +
                                          batch * heads.nb[batch_axis];
                    const auto expected = static_cast<const std::byte*>(matrix.data) +
                                          (token + t * batch) * matrix.nb[1];
                    if (address != expected) ++failures;
                }
        }
    }
    for (const auto region : profile.regions) {
        auto rows = call.full_rows ? linear_common::all_indices(region.rows)
                                   : input_projection::sampled_rows(region.rows, call.sample_rows);
        if (!call.full_rows && region.head_dim) {
            for (int head = region.head_dim; head < region.rows; head += region.head_dim) {
                rows.push_back(head - 1);
                rows.push_back(head);
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        }
        std::size_t output_index = 0;
        int output_begin         = 0;
        while (output_begin + profile.outputs[output_index] <= region.first)
            output_begin += profile.outputs[output_index++];
        std::vector<double> actual(rows.size() * columns.size()), expected(actual.size());
        ninfer::test::parallel_rows(
            rows.size(), std::uint64_t(rows.size()) * columns.size() * profile.k,
            [&](int begin, int end) {
                std::vector<double> weight(profile.k);
                for (int r = begin; r < end; ++r) {
                    int physical_row   = profile.weight_suffix_begin + region.first + rows[r];
                    std::size_t parent = 0;
                    while (physical_row >= parents[parent]->host.weight.n)
                        physical_row -= parents[parent++]->host.weight.n;
                    for (int k = 0; k < profile.k; ++k)
                        weight[k] = quantized_weight::logical_weight_fp64(parents[parent]->host,
                                                                          physical_row, k);
                    for (std::size_t c = 0; c < columns.size(); ++c) {
                        const int token = columns[c];
                        double sum      = 0;
                        for (int k = 0; k < profile.k; ++k)
                            sum += weight[k] * double(input[std::size_t(token) * profile.k + k]);
                        if (!bias.empty()) sum += bias[region.first + rows[r]];
                        expected[r * columns.size() + c] = sum;
                        actual[r * columns.size() + c] =
                            bf16_to_f32(values[output_index]
                                              [std::size_t(token) * profile.outputs[output_index] +
                                               region.first - output_begin + rows[r]]);
                    }
                }
            });
        failures += verify_reduction(call.id + " rows=" + std::to_string(region.first), actual,
                                     expected, criterion(profile, call.policy));
    }
    return failures;
}

ops::ProjectionWeights prepare(const Profile& profile, const Invocation& call,
                               const std::vector<std::unique_ptr<DevicePackedWeight>>& weights,
                               const Weight& first_weight) {
    if (profile.binding == Binding::Direct) {
        if (weights.size() == 2)
            return ops::PairedProjectionWeights{{first_weight, call.policy},
                                                {weights[1]->view(), call.policy}};
        return ops::SingleProjectionWeight{first_weight, call.policy};
    }
    std::vector<WeightParent> parents;
    parents.reserve(weights.size());
    for (const auto& source : weights) {
        const auto weight = source->view();
        const std::array shape{std::uint64_t(weight.n), std::uint64_t(weight.k)};
        const auto divisors = weight.qtype == QType::NVFP4
                                  ? std::span(&source->host.weight.weight_scale, 1)
                                  : std::span<const float>{};
        parents.push_back({weight_geometry(weight.qtype, weight.layout, shape), weight.device,
                           static_cast<const std::byte*>(weight.payload), divisors});
    }
    std::vector<WeightView> views;
    const auto& slices = profile.input_slices.empty() ? profile.outputs : profile.input_slices;
    std::size_t parent = 0;
    std::uint64_t row  = 0;
    for (int count : slices) {
        if (row == parents[parent].geometry.shape[0]) {
            ++parent;
            row = 0;
        }
        views.push_back({{std::uint64_t(count), std::uint64_t(profile.k)},
                         {{&parents[parent], row * profile.k, (row + count) * profile.k}}});
        row += count;
    }
    std::vector<ops::WeightInput> inputs;
    for (std::size_t i = 0; i < views.size(); ++i) {
        std::optional<float> divisor;
        if (profile.binding == Binding::Nvfp4Inputs && !call.omit_divisors)
            divisor = weights[0]->view().input_scale +
                      (call.policy == ops::LinearPolicy::AllowA4 ? 0.0F : float(i));
        inputs.push_back({views[i], call.policy,
                          divisor ? ops::ActivationCalibrationView::broadcast(
                                        ops::ActivationScaleOperation::Divide, *divisor)
                                  : ops::ActivationCalibrationView{}});
    }
    if (profile.binding == Binding::Nvfp4Inputs && call.policy == ops::LinearPolicy::AllowA8) {
        auto mixed = inputs;
        for (std::size_t i = 0; i < mixed.size(); ++i)
            mixed[i].calibration = ops::ActivationCalibrationView::broadcast(
                ops::ActivationScaleOperation::Divide, weights[0]->view().input_scale + float(i));
        mixed[0].policy = ops::LinearPolicy::AllowA4;
        if (std::get<ops::SingleProjectionWeight>(ops::prepare_projection_weights(mixed)).policy !=
            call.policy)
            throw std::runtime_error("projection inputs lost their permission intersection");
    }
    const auto prepared = profile.binding == Binding::LinearInputs
                              ? ops::ProjectionWeights{ops::prepare_linear_weight(inputs)}
                              : ops::prepare_projection_weights(inputs);
    if (weights.size() == 1) {
        const auto& native = std::get<ops::SingleProjectionWeight>(prepared).weight;
        const auto source  = weights[0]->view();
        if (native.payload != source.payload || native.payload_bytes != source.payload_bytes ||
            native.qdata != source.qdata || native.scales != source.scales ||
            native.n != std::accumulate(profile.outputs.begin(), profile.outputs.end(), 0))
            throw std::runtime_error("prepared projection lost shared parent planes");
    }
    return prepared;
}

int verify_preparation_policies() {
    using Policy             = ops::LinearPolicy;
    const auto mx_geometry   = weight_geometry(QType::MXFP8, QuantLayout::RowGroupScale,
                                               std::array<std::uint64_t, 2>{32, 128});
    const auto bf16_geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                               std::array<std::uint64_t, 2>{16, 128});
    std::vector<std::byte> mx_storage(mx_geometry.bytes), bf16_storage(bf16_geometry.bytes);
    const WeightParent mx{mx_geometry, Device::cpu(), mx_storage.data()};
    const WeightParent bf16{bf16_geometry, Device::cpu(), bf16_storage.data()};
    const WeightView first{{16, 128}, {{&mx, 0, 16 * 128}}};
    const WeightView second{{16, 128}, {{&mx, 16 * 128, 32 * 128}}};
    const WeightView third{{16, 128}, {{&bf16, 0, 16 * 128}}};
    std::array inputs{ops::WeightInput{first, Policy::AllowA8},
                      ops::WeightInput{second, Policy::AllowA4},
                      ops::WeightInput{third, Policy::A16Only}};
    int failures     = 0;
    const auto check = [&](std::span<const ops::WeightInput> bank,
                           const ops::ProjectionProfile& expected) {
        if (ops::describe_projection_weights(bank) != expected ||
            ops::projection_profile(ops::prepare_projection_weights(bank)) != expected) {
            std::cerr << "projection preparation lost the parent activation permission\n";
            ++failures;
        }
    };
    check(inputs,
          {{QType::MXFP8, 32, 128, Policy::AllowA8, QuantLayout::RowGroupScale},
           ops::LinearProfile{QType::BF16, 16, 128, Policy::A16Only, QuantLayout::Contiguous}});
    inputs[1].policy = Policy::A16Only;
    check(std::span(inputs).first(2),
          {{QType::MXFP8, 32, 128, Policy::A16Only, QuantLayout::RowGroupScale}, {}});
    return failures;
}

template <class F>
int rejects(F&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << "LinearSplit accepted invalid operands\n";
    return 1;
}

int validate(const Profile& profile, const Weight& weight, CudaExecutionView cuda) {
    DeviceBuffer input(cuda_environment().context.device(), profile.k * 2 * 2);
    Tensor x(input.span(), DType::BF16, {profile.k, 2});
    Outputs outputs(profile, 2, false);
    auto out          = outputs.views;
    const auto launch = [&](const Tensor& in, const Weight& w) {
        ops::linear_split(in, w, out, cuda);
    };
    int failures = 0;
    out[0].ne[0] -= 1;
    failures += rejects([&] { launch(x, weight); });
    out         = outputs.views;
    out[1].data = static_cast<std::byte*>(out[0].data) + 16;
    failures += rejects([&] { launch(x, weight); });
    out = outputs.views;
    for (const void* overlap : {x.data, const_cast<void*>(weight.qdata)}) {
        out[0].data = const_cast<void*>(overlap);
        failures += rejects([&] { launch(x, weight); });
    }
    out          = outputs.views;
    out[0].dtype = DType::FP16;
    failures += rejects([&] { launch(x, weight); });
    out          = outputs.views;
    auto invalid = weight;
    invalid.padded_shape[1] += 128;
    failures += rejects([&] { launch(x, invalid); });
    invalid       = weight;
    invalid.qtype = weight.qtype == QType::BF16 ? QType::Q8_G32_FP16 : QType::BF16;
    failures += rejects([&] { launch(x, invalid); });
    if (weight.qtype == QType::Q8_G32_FP16) {
        out[0].data = const_cast<void*>(weight.scales);
        failures += rejects([&] { launch(x, weight); });
        out           = outputs.views;
        invalid       = weight;
        invalid.group = 64;
        failures += rejects([&] { launch(x, invalid); });
    }
    auto strided = x;
    strided.nb[1] += 16;
    failures += rejects([&] { launch(strided, weight); });
    auto empty  = x;
    empty.ne[1] = 0;
    failures += rejects([&] { launch(empty, weight); });
    return failures;
}

int run(const Profile& profile, std::span<const Invocation> calls) {
    std::vector<std::unique_ptr<DevicePackedWeight>> weights;
    for (const auto& recipe : profile.weights) {
        auto packed            = recipe.type == QType::BF16
                                     ? linear_weights::make_bf16_weight(recipe.rows, profile.k, recipe.seed)
                                     : quantized_weight::make_patterned_weight(
                                recipe.type, recipe.rows, profile.k, recipe.seed, recipe.options);
        const int logical_rows = std::accumulate(profile.outputs.begin(), profile.outputs.end(), 0);
        if (profile.weights.size() == 1 && recipe.type == QType::FP8_E4M3FN_ROW_BF16 &&
            logical_rows < recipe.rows) {
            // Poison the parent's unused query rows/scales. Prefix kernels may only read
            // K/V/index-K, and may not invent a compact scale plane at logical_rows*K.
            std::fill(packed.payload.begin() + std::size_t(logical_rows) * profile.k,
                      packed.payload.begin() + std::size_t(recipe.rows) * profile.k, 0x7f);
            std::fill(packed.payload.begin() + packed.scale_plane_offset + logical_rows * 2,
                      packed.payload.end(), 0xff);
        }
        weights.push_back(std::make_unique<DevicePackedWeight>(std::move(packed)));
    }
    auto first_weight = weights.front()->view();
    if (profile.weight_suffix_begin) {
        const std::array shape{std::uint64_t(first_weight.n), std::uint64_t(first_weight.k)};
        const WeightParent parent{weight_geometry(first_weight.qtype, first_weight.layout, shape),
                                  first_weight.device,
                                  static_cast<const std::byte*>(first_weight.payload)};
        const auto begin  = std::uint64_t(profile.weight_suffix_begin);
        const auto offset = begin * shape[1];
        auto suffix       = native_weight(
            WeightView{{shape[0] - begin, shape[1]}, {{&parent, offset, shape[0] * shape[1]}}});
        if (suffix.payload != first_weight.payload ||
            suffix.payload_bytes != first_weight.payload_bytes ||
            suffix.qdata != parent.data + offset * sizeof(std::uint16_t)) {
            throw std::runtime_error("BF16 suffix lost its zero-copy parent binding");
        }
        first_weight = suffix;
    }
    DeviceContext context;
    std::vector<float> bias_values;
    std::vector<std::uint16_t> bias_bits;
    std::optional<GuardedDeviceBuffer> bias_storage;
    Tensor bias;
    if (profile.bias) {
        const int rows = weights[0]->view().n;
        bias_values    = input_projection::make_bf16_activation(rows, 1, 419U);
        bias_bits      = input_projection::bf16_bits(bias_values);
        bias_storage.emplace(bias_bits.size() * sizeof(std::uint16_t));
        bias_storage->copy_from_host(bias_bits.data(), bias_bits.size() * sizeof(std::uint16_t));
        bias = Tensor(bias_storage->span(), DType::BF16, {rows});
    }
    int failures = 0;
    for (const auto& call : calls) {
        if (call.validate_operands) {
            failures += validate(profile, first_weight, context.execution_view());
            continue;
        }
        const auto prepared           = prepare(profile, call, weights, first_weight);
        const auto workspace_capacity = [&](int first, int last) {
            return profile.bias ? ops::linear_split_bias_workspace_capacity_bytes(
                                      profile.weights[0].type, profile.weights[0].rows, profile.k,
                                      profile.outputs, call.policy, first, last)
                                : ops::linear_split_workspace_capacity_bytes(
                                      prepared, profile.outputs, first, last);
        };
        if (call.workspace_intervals) {
            for (auto [first, last] : {std::pair{1, 48}, std::pair{33, 129}, std::pair{513, 1025},
                                       std::pair{1793, 2816}, std::pair{1, 4609}}) {
                const auto capacity = workspace_capacity(first, last);
                if (profile.zero_workspace && capacity != 0) {
                    std::cerr << call.id << ": expected zero workspace capacity\n";
                    ++failures;
                }
                std::size_t previous = 0, point_peak = 0;
                for (int t = first; t <= last; ++t) {
                    const auto prefix = workspace_capacity(first, t);
                    point_peak        = std::max(point_peak, workspace_capacity(t, t));
                    if (prefix < previous || prefix < point_peak || prefix > capacity) {
                        std::cerr << call.id << ": invalid workspace prefix ending at T=" << t
                                  << '\n';
                        ++failures;
                        break;
                    }
                    previous = prefix;
                }
            }
            continue;
        }
        auto activation =
            input_projection::make_bf16_activation(profile.k, call.t, call.input_seed + call.t);
        auto bits  = input_projection::bf16_bits(activation);
        auto input = to_device(bits);
        Tensor x(input.span(), DType::BF16, {profile.k, call.t});
        Outputs output(profile, call.t, call.shared_output);
        const auto capacity = workspace_capacity(call.t, call.t);
        if (profile.zero_workspace && capacity != 0) {
            std::cerr << call.id << ": expected zero workspace capacity\n";
            ++failures;
        }
        GuardedDeviceBuffer scratch(capacity);
        MemoryArena workspace(scratch.span());
        const auto launch = [&] {
            if (profile.bias) {
                if (call.convenience)
                    ops::linear_split(x, weights[0]->view(), bias, output.views,
                                      context.execution_view());
                else
                    ops::linear_split(x, weights[0]->view(), bias, output.views, call.policy,
                                      workspace, context.execution_view());
            } else if (call.convenience)
                ops::linear_split(x, first_weight, output.views, context.execution_view());
            else
                ops::linear_split(x, prepared, output.views, workspace, context.execution_view());
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        cuda_synchronize();
        if (call.eager_before_capture) {
            launch();
            context.synchronize();
        }
        if (call.graph) {
            definition.capture(context.stream(), launch);
            graph.instantiate(definition);
        }
        for (int phase = 0; phase < (call.graph ? 2 : 1); ++phase) {
            if (phase) {
                if (call.changed_seed)
                    activation = input_projection::make_bf16_activation(profile.k, call.t,
                                                                        call.changed_seed + call.t);
                else
                    for (auto& value : activation) value = -value;
                bits = input_projection::bf16_bits(activation);
                input.copy_from_host(bits.data(), input.size());
            }
            output.poison();
            scratch.fill(phase ? 0xa5 : 0x5a);
            cuda_synchronize();
            if (call.graph)
                graph.launch(context.stream());
            else
                launch();
            context.synchronize();
            failures += verify_output(profile, call, weights, output, activation, bias_values);
            failures += input_projection::verify_preserved(call.id, input, bits);
            failures += scratch.verify_guards(call.id);
            if (workspace.used() != 0 || workspace.peak_used() > capacity) {
                std::cerr << call.id << ": workspace query/scope mismatch\n";
                ++failures;
            }
        }
    }
    for (const auto& weight : weights) failures += weight->verify_preserved("split weight");
    if (bias_storage) {
        failures += bias_storage->verify_guards("split bias");
        failures += verify_exact("split bias preserved",
                                 from_device<std::uint16_t>(bias_storage->data(), bias_bits.size()),
                                 bias_bits);
    }
    return failures;
}
} // namespace

void add_preparation_cases(Suite& suite) {
    suite.add(linear_suite::make_case("mxfp8_bf16", 48, 128, 0, ops::LinearPolicy::AllowA8,
                                      linear_suite::Execution::Eager,
                                      "independent-parent-permissions"),
              verify_preparation_policies);
}

void add_profile(Suite& suite, const Profile& profile, std::vector<Invocation> calls) {
    std::string format, recipe;
    int n = 0;
    for (const auto& weight : profile.weights) {
        if (!format.empty()) format += "_";
        format += linear_suite::format_name(weight.type);
        recipe += "s" + std::to_string(weight.seed) + "/";
        n += weight.rows;
    }
    if (profile.bias) recipe += "bias/";
    if (profile.weight_suffix_begin)
        recipe += "suffix-" + std::to_string(profile.weight_suffix_begin) + "/";
    if (profile.weights.size() == 1)
        n = std::accumulate(profile.outputs.begin(), profile.outputs.end(), 0);
    recipe += "segments";
    for (int rows : profile.outputs) recipe += "-" + std::to_string(rows);
    std::vector<linear_suite::Case> cases;
    for (auto& call : calls) {
        std::string input =
            recipe + "/x" + std::to_string(call.input_seed) + "/next" +
            std::to_string(call.changed_seed) + "/rows" +
            (call.full_rows ? std::string("all") : std::to_string(call.sample_rows)) + "/columns" +
            std::to_string(static_cast<int>(call.columns)) +
            (call.convenience ? "/convenience" : "/policy") +
            (call.shared_output ? "/shared" : "/separate");
        if (call.omit_divisors) input += "/no-divisors";
        if (call.validate_operands) input += "/invalid-operands";
        if (call.workspace_intervals) input += "/workspace-intervals";
        auto test = linear_suite::make_case(
            format, n, profile.k, call.t, call.policy,
            call.graph ? linear_suite::Execution::Graph : linear_suite::Execution::Eager, input);
        cases.push_back(std::move(test));
    }
    suite.add(std::move(cases), [profile, calls = std::move(calls)](auto selected, auto declared) {
        std::vector<Invocation> chosen;
        for (auto index : selected) {
            chosen.push_back(calls[index]);
            chosen.back().id = declared[index].id;
        }
        return run(profile, chosen);
    });
}
} // namespace ninfer::test::linear_split
