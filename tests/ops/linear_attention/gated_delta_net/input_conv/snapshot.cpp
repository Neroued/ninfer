#include "support.h"
#include "../control/support.h"
#include "ninfer/ops/gdn_input_conv.h"
#include "ops/state_fixture.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/gdn_input_proj.h"

#include "ops/input_projection_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::input_projection;

namespace {

using namespace ninfer::test::gdn_input_conv;

constexpr std::int32_t kQueryRows = 2048;
constexpr std::int32_t kKeyRows   = 2048;

// Full-reference cases compare every output row and state channel. Sampled cases retain
// the same complete temporal formula at fixed logical coordinates.
inline constexpr std::int32_t kFullReferenceSamples = 1 << 20;

std::int32_t snapshot_sample_count(std::int32_t tokens, bool full_reference = false) {
    if (full_reference) { return kFullReferenceSamples; }
    return tokens <= 4 ? 32 : 7;
}

double silu_fp64(double value) {
    if (value >= 0.0) { return value / (1.0 + std::exp(-value)); }
    const double exponential = std::exp(value);
    return value * exponential / (1.0 + exponential);
}

std::vector<float> make_conv_weight(std::int32_t channels, std::uint32_t seed) {
    std::vector<float> weight(static_cast<std::size_t>(channels) * 4);
    fill_uniform(weight, seed, -0.02F, 0.02F);
    round_to_bf16(weight);
    return weight;
}

std::vector<std::uint16_t> make_state(std::int32_t channels, std::int32_t slots,
                                      std::int32_t initial_slot, std::uint32_t seed) {
    const std::size_t slot_stride = static_cast<std::size_t>(channels) * 3;
    std::vector<std::uint16_t> state(slot_stride * slots, 0xffffU);
    std::vector<float> initial(slot_stride);
    fill_uniform(initial, seed, -0.05F, 0.05F);
    round_to_bf16(initial);
    const std::size_t initial_base = static_cast<std::size_t>(initial_slot) * slot_stride;
    for (std::size_t index = 0; index < initial.size(); ++index) {
        state[initial_base + index] = f32_to_bf16(initial[index]);
    }
    return state;
}

struct SnapshotOracle {
    std::vector<double> query;
    std::vector<double> key;
    std::vector<double> value;
    std::vector<double> state;
};

template <class Projection>
SnapshotOracle
snapshot_oracle(std::int32_t value_rows, std::int32_t tokens, const std::vector<float>& conv_weight,
                std::span<const std::uint16_t> initial_state, Projection&& projection,
                bool full_reference = false, int qk_rows = kQueryRows) {
    const std::int32_t channels = qk_rows + qk_rows + value_rows;
    SnapshotOracle oracle;
    const std::int32_t sample_count                = snapshot_sample_count(tokens, full_reference);
    const std::vector<std::int32_t> query_rows     = sampled_rows(qk_rows, sample_count);
    const std::vector<std::int32_t> key_rows       = sampled_rows(qk_rows, sample_count);
    const std::vector<std::int32_t> value_selected = sampled_rows(value_rows, sample_count);
    const std::size_t sampled_channel_count =
        query_rows.size() + key_rows.size() + value_selected.size();
    oracle.query.reserve(query_rows.size() * static_cast<std::size_t>(tokens));
    oracle.key.reserve(key_rows.size() * static_cast<std::size_t>(tokens));
    oracle.value.reserve(value_selected.size() * static_cast<std::size_t>(tokens));
    oracle.state.reserve(sampled_channel_count * 3 * static_cast<std::size_t>(tokens));

    const auto evaluate = [&](std::int32_t global_row, std::vector<double>& output) {
        double state0        = bf16_to_f32(initial_state[global_row]);
        double state1        = bf16_to_f32(initial_state[channels + global_row]);
        double state2        = bf16_to_f32(initial_state[2 * channels + global_row]);
        const double weight0 = conv_weight[global_row];
        const double weight1 = conv_weight[channels + global_row];
        const double weight2 = conv_weight[2 * channels + global_row];
        const double weight3 = conv_weight[3 * channels + global_row];
        for (std::int32_t token = 0; token < tokens; ++token) {
            const double projected = projection(global_row, token);
            const double convolved =
                weight0 * state0 + weight1 * state1 + weight2 * state2 + weight3 * projected;
            output.push_back(silu_fp64(convolved));
            oracle.state.push_back(state1);
            oracle.state.push_back(state2);
            oracle.state.push_back(projected);
            state0 = state1;
            state1 = state2;
            state2 = projected;
        }
    };

    for (const std::int32_t row : query_rows) { evaluate(row, oracle.query); }
    for (const std::int32_t row : key_rows) { evaluate(qk_rows + row, oracle.key); }
    for (const std::int32_t row : value_selected) {
        evaluate(qk_rows + qk_rows + row, oracle.value);
    }
    return oracle;
}

std::vector<double> gather_state(const std::vector<std::uint16_t>& full, std::int32_t channels,
                                 std::int32_t value_rows, std::int32_t tokens,
                                 std::int32_t snapshot_base_slot, bool full_reference = false,
                                 int qk_rows = kQueryRows) {
    std::vector<double> gathered;
    const auto append = [&](std::int32_t global_row) {
        for (std::int32_t token = 0; token < tokens; ++token) {
            const std::size_t token_base =
                static_cast<std::size_t>(snapshot_base_slot + token) * 3 * channels;
            for (std::int32_t history = 0; history < 3; ++history) {
                gathered.push_back(bf16_to_f32(
                    full[token_base + static_cast<std::size_t>(history) * channels + global_row]));
            }
        }
    };
    const std::int32_t sample_count = snapshot_sample_count(tokens, full_reference);
    for (const std::int32_t row : sampled_rows(qk_rows, sample_count)) { append(row); }
    for (const std::int32_t row : sampled_rows(qk_rows, sample_count)) { append(qk_rows + row); }
    for (const std::int32_t row : sampled_rows(value_rows, sample_count)) {
        append(qk_rows + qk_rows + row);
    }
    return gathered;
}

int verify_state_effects(std::string_view label, const std::vector<std::uint16_t>& before,
                         const std::vector<std::uint16_t>& after, std::int32_t channels,
                         std::int32_t tokens, std::int32_t slots, std::int32_t snapshot_base_slot) {
    const std::size_t slot_stride = static_cast<std::size_t>(channels) * 3;
    for (std::int32_t slot = snapshot_base_slot; slot < snapshot_base_slot + tokens; ++slot) {
        const std::size_t base = static_cast<std::size_t>(slot) * slot_stride;
        for (std::size_t index = 0; index < slot_stride; ++index) {
            if (!std::isfinite(bf16_to_f32(after[base + index]))) {
                std::cerr << label << ": state slot " << slot << " was not fully written\n";
                return 1;
            }
        }
    }
    for (std::int32_t slot = 0; slot < slots; ++slot) {
        if (slot >= snapshot_base_slot && slot < snapshot_base_slot + tokens) { continue; }
        const std::size_t base = static_cast<std::size_t>(slot) * slot_stride;
        if (!std::equal(before.begin() + static_cast<std::ptrdiff_t>(base),
                        before.begin() + static_cast<std::ptrdiff_t>(base + slot_stride),
                        after.begin() + static_cast<std::ptrdiff_t>(base))) {
            std::cerr << label << ": state slot " << slot << " was modified\n";
            return 1;
        }
    }
    return 0;
}

int verify_snapshot_outputs(
    std::string_view suffix, const GuardedBf16Tensor& query, const GuardedBf16Tensor& key,
    const GuardedBf16Tensor& value, std::int32_t value_rows, std::int32_t tokens,
    const SnapshotOracle& oracle,
    const ReductionCriterion& criterion = kGdnInputProjConvSnapshotA16Tolerance,
    bool full_reference                 = false) {
    int failures                    = 0;
    const std::int32_t sample_count = snapshot_sample_count(tokens, full_reference);
    failures += query.verify_guards("snapshot query" + std::string(suffix));
    failures += key.verify_guards("snapshot key" + std::string(suffix));
    failures += value.verify_guards("snapshot value" + std::string(suffix));
    failures += query.verify_fully_written("snapshot query" + std::string(suffix));
    failures += key.verify_fully_written("snapshot key" + std::string(suffix));
    failures += value.verify_fully_written("snapshot value" + std::string(suffix));
    failures +=
        compare("snapshot query" + std::string(suffix),
                gather_rows(query.values(), kQueryRows, 0, kQueryRows, tokens, sample_count),
                oracle.query, criterion);
    failures += compare("snapshot key" + std::string(suffix),
                        gather_rows(key.values(), kKeyRows, 0, kKeyRows, tokens, sample_count),
                        oracle.key, criterion);
    failures +=
        compare("snapshot value" + std::string(suffix),
                gather_rows(value.values(), value_rows, 0, value_rows, tokens, sample_count),
                oracle.value, criterion);
    return failures;
}

std::vector<double> gather_batch_rows(const std::vector<double>& full, std::int32_t full_rows,
                                      std::int32_t row_count, std::int32_t width,
                                      std::int32_t batch_row, std::int32_t valid,
                                      std::int32_t sample_count) {
    std::vector<double> gathered;
    const std::vector<std::int32_t> selected = sampled_rows(row_count, sample_count);
    gathered.reserve(selected.size() * static_cast<std::size_t>(valid));
    for (const std::int32_t row : selected) {
        for (std::int32_t column = 0; column < valid; ++column) {
            const std::int32_t flat_column = batch_row * width + column;
            gathered.push_back(full[static_cast<std::size_t>(flat_column) * full_rows + row]);
        }
    }
    return gathered;
}

int verify_zero_tail(std::string_view label, const GuardedBf16Tensor& output, std::int32_t rows,
                     std::int32_t width, std::int32_t batch,
                     const std::vector<std::int32_t>& valid_columns) {
    if (valid_columns.empty()) { return 0; }
    const std::vector<std::uint16_t> bits = output.bits();
    for (std::int32_t batch_row = 0; batch_row < batch; ++batch_row) {
        for (std::int32_t column = valid_columns[static_cast<std::size_t>(batch_row)];
             column < width; ++column) {
            const std::size_t base = static_cast<std::size_t>(batch_row * width + column) * rows;
            for (std::int32_t row = 0; row < rows; ++row) {
                if (bits[base + static_cast<std::size_t>(row)] != 0) {
                    std::cerr << label << ": invalid tail was not exact zero\n";
                    return 1;
                }
            }
        }
    }
    return 0;
}

int verify_batched_state_effects(std::string_view label, const std::vector<std::uint16_t>& before,
                                 const std::vector<std::uint16_t>& after, std::int32_t channels,
                                 std::int32_t slots, std::int32_t width, std::int32_t batch,
                                 const std::vector<std::int32_t>& valid_columns,
                                 const std::vector<std::int32_t>& snapshot_bases) {
    const std::size_t slot_stride = static_cast<std::size_t>(channels) * 3;
    std::vector<bool> written(static_cast<std::size_t>(slots), false);
    for (std::int32_t batch_row = 0; batch_row < batch; ++batch_row) {
        const std::int32_t valid =
            valid_columns.empty() ? width : valid_columns[static_cast<std::size_t>(batch_row)];
        for (std::int32_t column = 0; column < valid; ++column) {
            written[static_cast<std::size_t>(snapshot_bases[static_cast<std::size_t>(batch_row)] +
                                             column)] = true;
        }
    }
    for (std::int32_t slot = 0; slot < slots; ++slot) {
        const std::size_t base = static_cast<std::size_t>(slot) * slot_stride;
        if (!written[static_cast<std::size_t>(slot)]) {
            if (!std::equal(before.begin() + static_cast<std::ptrdiff_t>(base),
                            before.begin() + static_cast<std::ptrdiff_t>(base + slot_stride),
                            after.begin() + static_cast<std::ptrdiff_t>(base))) {
                std::cerr << label << ": unwritten state slot " << slot << " was modified\n";
                return 1;
            }
            continue;
        }
        for (std::size_t index = 0; index < slot_stride; ++index) {
            if (!std::isfinite(bf16_to_f32(after[base + index]))) {
                std::cerr << label << ": state slot " << slot << " was not fully written\n";
                return 1;
            }
        }
    }
    return 0;
}

template <class ProjectQkv, class ProjectZ, class Launch>
int run_batched_case(std::string_view label, std::int32_t hidden, std::int32_t value_rows,
                     std::int32_t z_rows, std::int32_t width, std::int32_t batch,
                     std::vector<std::int32_t> valid_columns, const std::vector<float>& conv_weight,
                     std::size_t workspace_bytes, const ReductionCriterion& criterion,
                     ProjectQkv&& project_qkv, ProjectZ&& project_z, Launch&& launch,
                     int qk_rows = kQueryRows, bool graph = false, bool full_reference = false,
                     bool check_history_words = false, bool alias_last_snapshot = false,
                     gdn_control::Fixture* ctrl = nullptr) {
    const std::int32_t channels          = qk_rows + qk_rows + value_rows;
    const std::int32_t aggregate_columns = width * batch;
    const std::int32_t slots             = aggregate_columns + batch;
    const std::size_t slot_stride        = static_cast<std::size_t>(channels) * 3;
    std::vector<float> activation =
        make_bf16_activation(hidden, aggregate_columns, 1103U + width + batch);
    std::vector<std::uint16_t> activation_bits        = bf16_bits(activation);
    const std::vector<std::uint16_t> conv_weight_bits = bf16_bits(conv_weight);

    std::vector<std::int32_t> initial_slots(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> snapshot_bases(static_cast<std::size_t>(batch));
    std::vector<std::uint16_t> state_before(slot_stride * slots, 0xffffU);
    for (std::int32_t batch_row = 0; batch_row < batch; ++batch_row) {
        snapshot_bases[static_cast<std::size_t>(batch_row)] = batch_row * width;
        initial_slots[static_cast<std::size_t>(batch_row)] =
            alias_last_snapshot ? (batch_row + 1) * width - 1
            : batch_row == 0    ? 0
                                : aggregate_columns + batch_row;
        std::vector<float> initial(slot_stride);
        fill_uniform(initial, 1201U + static_cast<std::uint32_t>(batch_row), -0.05F, 0.05F);
        round_to_bf16(initial);
        const std::size_t base =
            static_cast<std::size_t>(initial_slots[static_cast<std::size_t>(batch_row)]) *
            slot_stride;
        for (std::size_t index = 0; index < slot_stride; ++index) {
            state_before[base + index] = f32_to_bf16(initial[index]);
        }
    }

    DeviceBuffer device_activation  = to_device(activation_bits);
    DeviceBuffer device_conv_weight = to_device(conv_weight_bits);
    DeviceBuffer device_valid;
    if (!valid_columns.empty()) { device_valid = to_device(valid_columns); }
    GuardedBf16Tensor state(channels * 3, slots);
    state.copy_from_bits(state_before);
    GuardedBf16Tensor query(qk_rows, aggregate_columns);
    GuardedBf16Tensor key(qk_rows, aggregate_columns);
    GuardedBf16Tensor value(value_rows, aggregate_columns);
    GuardedBf16Tensor z(z_rows, aggregate_columns);

    Tensor x(device_activation.span(), DType::BF16, {hidden, width, batch});
    Tensor conv(device_conv_weight.span(), DType::BF16, {channels, 4});
    Tensor conv_state(state.span(), DType::BF16, {channels, 3, slots});
    RecordStateFixture history(conv_state, 2);
    const bool source_aliases_snapshots = (width == 4 && batch == 2) || alias_last_snapshot;
    auto initial_offsets                = history.record_offsets(initial_slots);
    if (source_aliases_snapshots)
        for (int row = 0; row < batch; ++row)
            initial_offsets[row] = std::int64_t(initial_slots[row]) * conv_state.nb[2];
    auto destinations = history.record_offsets(snapshot_bases);
    for (int row = 0; row < batch; ++row)
        if (!valid_columns.empty() && !valid_columns[row]) {
            initial_offsets[row] = destinations[row] = -1;
            snapshot_bases[row]                      = -1;
        }
    DeviceBuffer device_snapshot_base = to_device(snapshot_bases);
    DeviceBuffer device_initial       = to_device(initial_offsets);
    Tensor valid;
    if (!valid_columns.empty()) { valid = Tensor(device_valid.span(), DType::I32, {batch}); }
    Tensor initial(device_initial.span(), DType::I64, {batch});
    const auto source = source_aliases_snapshots ? dense_record_field(conv_state, 2, initial)
                                                 : history.view(initial);
    Tensor snapshot_base(device_snapshot_base.span(), DType::I32, {batch});
    auto destination_storage = to_device(destinations);
    Tensor destination_offsets(destination_storage.span(), DType::I64, {batch});
    Tensor q(query.span(), DType::BF16, {qk_rows, width, batch});
    Tensor k(key.span(), DType::BF16, {qk_rows, width, batch});
    Tensor v(value.span(), DType::BF16, {value_rows, width, batch});
    Tensor z_output(z.span(), DType::BF16, {z_rows, width, batch});
    ninfer::DeviceBuffer workspace_storage(ninfer::test::cuda_environment().context.device(),
                                           std::max<std::size_t>(1, workspace_bytes));
    MemoryArena workspace(workspace_storage.span());

    const auto invoke = [&](CudaExecutionView execution) {
        launch(x, conv, source, history.view(destination_offsets), conv_state, valid, snapshot_base,
               q, k, v, z_output, workspace, execution);
    };
    const auto verify_launch = [&](const std::string& pass_label) -> int {
        int pass_failures = 0;
        if (ctrl) {
            ctrl->x = activation;
            pass_failures += gdn_control::verify_projection(
                "update controls", *ctrl, gdn_control::projection_reference(*ctrl));
        }
        const std::vector<double> query_values = query.values();
        const std::vector<double> key_values   = key.values();
        const std::vector<double> value_values = value.values();
        const std::vector<double> z_values     = z.values();
        if (width == 1) history.copy_back();
        const std::vector<std::uint16_t> state_after = state.bits();
        std::vector<double> query_actual;
        std::vector<double> query_expected;
        std::vector<double> key_actual;
        std::vector<double> key_expected;
        std::vector<double> value_actual;
        std::vector<double> value_expected;
        std::vector<double> state_actual;
        std::vector<double> state_expected;
        std::vector<double> z_actual;
        std::vector<double> z_expected;
        const auto append = [](std::vector<double>& destination, std::vector<double> src) {
            destination.insert(destination.end(), src.begin(), src.end());
        };
        for (std::int32_t batch_row = 0; batch_row < batch; ++batch_row) {
            const std::int32_t valid_extent =
                valid_columns.empty() ? width : valid_columns[static_cast<std::size_t>(batch_row)];
            const std::size_t initial_base =
                static_cast<std::size_t>(initial_slots[static_cast<std::size_t>(batch_row)]) *
                slot_stride;
            const std::span<const std::uint16_t> initial_state(state_before.data() + initial_base,
                                                               slot_stride);
            if (check_history_words) {
                // Only the incoming column is newly rounded. Each of the first two
                // history words comes verbatim from the prior history for this channel.
                auto previous = initial_state;
                for (int token = 0; token < valid_extent; ++token) {
                    const std::size_t slot = snapshot_bases[batch_row] + token;
                    const std::span<const std::uint16_t> next(
                        state_after.data() + slot * slot_stride, slot_stride);
                    if (!std::equal(previous.begin() + channels, previous.end(), next.begin())) {
                        std::cerr << pass_label
                                  << ": publication did not preserve shifted history words\n";
                        ++pass_failures;
                        break;
                    }
                    previous = next;
                }
            }
            const SnapshotOracle oracle = snapshot_oracle(
                value_rows, valid_extent, conv_weight, initial_state,
                [&](std::int32_t row, std::int32_t column) {
                    return project_qkv(row, batch_row * width + column, activation);
                },
                full_reference, qk_rows);
            const std::int32_t sample_count = snapshot_sample_count(valid_extent, full_reference);
            append(query_actual, gather_batch_rows(query_values, qk_rows, qk_rows, width, batch_row,
                                                   valid_extent, sample_count));
            append(query_expected, oracle.query);
            append(key_actual, gather_batch_rows(key_values, qk_rows, qk_rows, width, batch_row,
                                                 valid_extent, sample_count));
            append(key_expected, oracle.key);
            append(value_actual, gather_batch_rows(value_values, value_rows, value_rows, width,
                                                   batch_row, valid_extent, sample_count));
            append(value_expected, oracle.value);
            append(state_actual, gather_state(state_after, channels, value_rows, valid_extent,
                                              snapshot_bases[static_cast<std::size_t>(batch_row)],
                                              full_reference, qk_rows));
            append(state_expected, oracle.state);

            std::vector<double> row_z_expected;
            for (const std::int32_t row : sampled_rows(z_rows, sample_count)) {
                for (std::int32_t column = 0; column < width; ++column) {
                    row_z_expected.push_back(project_z(row, batch_row * width + column, activation));
                }
            }
            append(z_actual, gather_batch_rows(z_values, z_rows, z_rows, width, batch_row, width,
                                               sample_count));
            append(z_expected, std::move(row_z_expected));
        }
        if (!query_expected.empty()) {
            pass_failures += compare(pass_label + " query", query_actual, query_expected, criterion);
            pass_failures += compare(pass_label + " key", key_actual, key_expected, criterion);
            pass_failures += compare(pass_label + " value", value_actual, value_expected, criterion);
            pass_failures += compare(pass_label + " state", state_actual, state_expected, criterion);
        }
        pass_failures += compare(pass_label + " z", z_actual, z_expected, criterion);
        std::cout << pass_label << ": sampled FP64 reference over " << width << " columns x "
                  << batch << " batch rows (" << aggregate_columns
                  << " aggregate columns), compared "
                  << (query_actual.size() + key_actual.size() + value_actual.size())
                  << " output values + " << state_actual.size() << " state values, failures "
                  << pass_failures << '\n';

        pass_failures += query.verify_guards(pass_label + " query");
        pass_failures += key.verify_guards(pass_label + " key");
        pass_failures += value.verify_guards(pass_label + " value");
        pass_failures += z.verify_guards(pass_label + " z");
        pass_failures += history.verify_guards("snapshot history");
        pass_failures += state.verify_guards(pass_label + " state");
        pass_failures += query.verify_fully_written(pass_label + " query");
        pass_failures += key.verify_fully_written(pass_label + " key");
        pass_failures += value.verify_fully_written(pass_label + " value");
        pass_failures += z.verify_fully_written(pass_label + " z");
        pass_failures += verify_zero_tail(pass_label + " query", query, qk_rows, width, batch,
                                          valid_columns);
        pass_failures +=
            verify_zero_tail(pass_label + " key", key, qk_rows, width, batch, valid_columns);
        pass_failures += verify_zero_tail(pass_label + " value", value, value_rows, width, batch,
                                          valid_columns);
        pass_failures += verify_batched_state_effects(pass_label, state_before, state_after,
                                                      channels, slots, width, batch, valid_columns,
                                                      snapshot_bases);
        pass_failures += verify_preserved(pass_label + " x", device_activation, activation_bits);
        pass_failures +=
            verify_preserved(pass_label + " conv weight", device_conv_weight, conv_weight_bits);
        pass_failures +=
            verify_preserved(pass_label + " initial slots", device_initial, initial_offsets);
        pass_failures +=
            verify_preserved(pass_label + " snapshot bases", device_snapshot_base, snapshot_bases);
        if (!valid_columns.empty()) {
            pass_failures +=
                verify_preserved(pass_label + " valid columns", device_valid, valid_columns);
        }
        if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
            std::cerr << pass_label << ": workspace query/execution high-water mismatch\n";
            ++pass_failures;
        }
        return pass_failures;
    };

    int failures = 0;
    if (graph) {
        cudaStream_t stream;
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        cuda_synchronize();
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto stream_execution = cuda_environment().context.execution_view(stream);
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        invoke(stream_execution);
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        failures += verify_launch(std::string(label) + "/launch1");
        state.copy_from_bits(state_before);
        history.upload();
        if (!valid_columns.empty()) {
            if (valid_columns[0]) valid_columns[0] = width > 1 ? width - 1 : 1;
            CUDA_CHECK(cudaMemcpyAsync(device_valid.data(), valid_columns.data(),
                                       device_valid.size(), cudaMemcpyHostToDevice, stream));
        }
        activation      = make_bf16_activation(hidden, aggregate_columns, 1783U + width + batch);
        activation_bits = bf16_bits(activation);
        CUDA_CHECK(cudaMemcpyAsync(device_activation.data(), activation_bits.data(),
                                   device_activation.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
        CUDA_CHECK(cudaStreamDestroy(stream));
        failures += verify_launch(std::string(label));
    } else {
        invoke(cuda_environment().default_execution);
        cuda_synchronize();
        failures += verify_launch(std::string(label));
    }
    return failures;
}

int run_q4_q5_case(DevicePackedWeight& query_key, DevicePackedWeight& value_z_weight,
                   std::int32_t tokens, std::int32_t initial_slot, bool full_reference = false) {
    constexpr std::int32_t kHidden           = 5120;
    constexpr std::int32_t kValueRows        = 6144;
    constexpr std::int32_t kZRows            = 6144;
    constexpr std::int32_t kChannels         = 10240;
    constexpr std::int32_t kSnapshotBaseSlot = 1;
    const std::int32_t slots                 = std::max(tokens + 2, initial_slot + 1);
    const std::vector<float> activation      = make_bf16_activation(kHidden, tokens, 601U + tokens);
    const std::vector<std::uint16_t> activation_bits  = bf16_bits(activation);
    const std::vector<float> conv_weight              = make_conv_weight(kChannels, 607U);
    const std::vector<std::uint16_t> conv_weight_bits = bf16_bits(conv_weight);
    const std::vector<std::uint16_t> state_before =
        make_state(kChannels, slots, initial_slot, 613U + tokens);
    const std::vector<std::int32_t> initial_value{initial_slot};
    const std::vector<std::int32_t> snapshot_base_value{kSnapshotBaseSlot};

    DeviceBuffer device_activation    = to_device(activation_bits);
    DeviceBuffer device_conv_weight   = to_device(conv_weight_bits);
    DeviceBuffer device_snapshot_base = to_device(snapshot_base_value);
    GuardedBf16Tensor state(kChannels * 3, slots);
    state.copy_from_bits(state_before);
    GuardedBf16Tensor query(kQueryRows, tokens);
    GuardedBf16Tensor key(kKeyRows, tokens);
    GuardedBf16Tensor value(kValueRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.span(), DType::BF16, {kHidden, tokens});
    Tensor conv(device_conv_weight.span(), DType::BF16, {kChannels, 4});
    Tensor conv_state(state.span(), DType::BF16, {kChannels, 3, slots});
    RecordStateFixture history(conv_state, 2);
    const bool source_aliases_snapshots =
        initial_slot >= snapshot_base_value[0] && initial_slot < snapshot_base_value[0] + tokens;
    const auto initial_offsets =
        source_aliases_snapshots
            ? std::vector<std::int64_t>{std::int64_t(initial_slot) * conv_state.nb[2]}
            : history.record_offsets(initial_value);
    DeviceBuffer device_initial = to_device(initial_offsets);
    Tensor initial(device_initial.span(), DType::I64, {1});
    const auto source = source_aliases_snapshots ? dense_record_field(conv_state, 2, initial)
                                                 : history.view(initial);
    Tensor snapshot_base(device_snapshot_base.span(), DType::I32, {1});
    Tensor q                          = query.tensor();
    Tensor k                          = key.tensor();
    Tensor v                          = value.tensor();
    Tensor z_output                   = z.tensor();
    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
        ops::PairedProjectionWeights{{query_key.view()}, {value_z_weight.view()}}, 1, tokens,
        tokens);
    ninfer::DeviceBuffer workspace_storage(ninfer::test::cuda_environment().context.device(),
                                           std::max<std::size_t>(1, workspace_bytes));
    MemoryArena workspace(workspace_storage.span());

    ops::gdn_input_proj_conv_snapshot(
        x, ops::PairedProjectionWeights{{query_key.view()}, {value_z_weight.view()}}, conv,
        {source, conv_state, snapshot_base}, Tensor{}, {q, k, v, z_output}, workspace,
        ninfer::test::cuda_environment().default_execution);
    cuda_synchronize();

    const std::size_t initial_base = static_cast<std::size_t>(initial_slot) * 3 * kChannels;
    const std::span<const std::uint16_t> initial_state(state_before.data() + initial_base,
                                                       3 * kChannels);
    const SnapshotOracle oracle = snapshot_oracle(
        kValueRows, tokens, conv_weight, initial_state,
        [&](std::int32_t row, std::int32_t token) {
            const float* token_activation =
                activation.data() + static_cast<std::size_t>(token) * kHidden;
            if (row < kQueryRows + kKeyRows) {
                return quantized_weight::dot_fp64(query_key.host, row, token_activation, kHidden);
            }
            return quantized_weight::dot_fp64(value_z_weight.host, row - kQueryRows - kKeyRows,
                                              token_activation, kHidden);
        },
        full_reference);
    const std::int32_t sample_count              = snapshot_sample_count(tokens, full_reference);
    const std::vector<std::uint16_t> state_after = state.bits();
    const std::string suffix                     = " Q4/Q5 A16 T=" + std::to_string(tokens) +
                               " initial=" + std::to_string(initial_slot) +
                               " base=" + std::to_string(kSnapshotBaseSlot);
    int failures = verify_snapshot_outputs(suffix, query, key, value, kValueRows, tokens, oracle,
                                           kGdnInputProjConvSnapshotA16Tolerance, full_reference);
    failures += compare(
        "snapshot state" + suffix,
        gather_state(state_after, kChannels, kValueRows, tokens, kSnapshotBaseSlot, full_reference),
        oracle.state, kGdnInputProjConvSnapshotA16Tolerance);
    failures += history.verify_guards("snapshot history");
    failures += state.verify_guards("snapshot state" + suffix);
    failures += verify_state_effects("snapshot state" + suffix, state_before, state_after,
                                     kChannels, tokens, slots, kSnapshotBaseSlot);
    failures += z.verify_guards("snapshot z" + suffix);
    failures += z.verify_fully_written("snapshot z" + suffix);
    failures += compare("snapshot z" + suffix,
                        gather_rows(z.values(), kZRows, 0, kZRows, tokens, sample_count),
                        projection_oracle(value_z_weight.host, kValueRows, kZRows, activation,
                                          kHidden, tokens, sample_count),
                        kGdnInputProjConvSnapshotA16Tolerance);
    failures += verify_preserved("snapshot x" + suffix, device_activation, activation_bits);
    failures +=
        verify_preserved("snapshot conv weight" + suffix, device_conv_weight, conv_weight_bits);
    failures += verify_preserved("snapshot initial slot" + suffix, device_initial, initial_offsets);
    failures +=
        verify_preserved("snapshot base slot" + suffix, device_snapshot_base, snapshot_base_value);
    failures += query_key.verify_preserved("snapshot query/key weight" + suffix);
    failures += value_z_weight.verify_preserved("snapshot value/z weight" + suffix);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "snapshot" << suffix << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    // Record what was actually compared against the FP64 formula, so the run log distinguishes a
    // complete-output reference from a sampled one without inferring it from the case list.
    std::cout << "snapshot" << suffix << ": " << (full_reference ? "complete" : "sampled")
              << " FP64 reference, compared "
              << (oracle.query.size() + oracle.key.size() + oracle.value.size()) << " output values"
              << " + " << oracle.state.size() << " state values, workspace capacity "
              << workspace_bytes << " peak " << workspace.peak_used() << ", failures " << failures
              << '\n';
    return failures;
}

int run_q8_case(DevicePackedWeight& parent, std::int32_t tokens, std::int32_t initial_slot,
                bool graph = false) {
    const auto weight                        = parent.view();
    const std::int32_t kHidden               = weight.k;
    const std::int32_t kValueRows            = weight.n == 16384 ? 6144 : 4096;
    const std::int32_t kZRows                = kValueRows;
    const std::int32_t kChannels             = weight.n - kZRows;
    constexpr std::int32_t kSnapshotBaseSlot = 1;
    const std::int32_t slots                 = std::max(tokens + 2, initial_slot + 1);
    std::vector<float> activation            = make_bf16_activation(kHidden, tokens, 701U + tokens);
    std::vector<std::uint16_t> activation_bits        = bf16_bits(activation);
    const std::vector<float> conv_weight              = make_conv_weight(kChannels, 709U);
    const std::vector<std::uint16_t> conv_weight_bits = bf16_bits(conv_weight);
    const std::vector<std::uint16_t> state_before =
        make_state(kChannels, slots, initial_slot, 719U + tokens);
    const std::vector<std::int32_t> initial_value{initial_slot};
    const std::vector<std::int32_t> snapshot_base_value{kSnapshotBaseSlot};

    DeviceBuffer device_activation    = to_device(activation_bits);
    DeviceBuffer device_conv_weight   = to_device(conv_weight_bits);
    DeviceBuffer device_snapshot_base = to_device(snapshot_base_value);
    GuardedBf16Tensor state(kChannels * 3, slots);
    state.copy_from_bits(state_before);
    GuardedBf16Tensor query(kQueryRows, tokens);
    GuardedBf16Tensor key(kKeyRows, tokens);
    GuardedBf16Tensor value(kValueRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.span(), DType::BF16, {kHidden, tokens});
    Tensor conv(device_conv_weight.span(), DType::BF16, {kChannels, 4});
    Tensor conv_state(state.span(), DType::BF16, {kChannels, 3, slots});
    RecordStateFixture history(conv_state, 2);
    const bool source_aliases_snapshots =
        initial_slot >= snapshot_base_value[0] && initial_slot < snapshot_base_value[0] + tokens;
    const auto initial_offsets =
        source_aliases_snapshots
            ? std::vector<std::int64_t>{std::int64_t(initial_slot) * conv_state.nb[2]}
            : history.record_offsets(initial_value);
    DeviceBuffer device_initial = to_device(initial_offsets);
    Tensor initial(device_initial.span(), DType::I64, {1});
    const auto source = source_aliases_snapshots ? dense_record_field(conv_state, 2, initial)
                                                 : history.view(initial);
    Tensor snapshot_base(device_snapshot_base.span(), DType::I32, {1});
    Tensor q                          = query.tensor();
    Tensor k                          = key.tensor();
    Tensor v                          = value.tensor();
    Tensor z_output                   = z.tensor();
    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
        ops::SingleProjectionWeight{parent.view(), ops::LinearPolicy::A16Only}, 1, tokens, tokens);
    ninfer::DeviceBuffer workspace_storage(ninfer::test::cuda_environment().context.device(),
                                           std::max<std::size_t>(1, workspace_bytes));
    MemoryArena workspace(workspace_storage.span());

    const auto launch = [&](CudaExecutionView cuda) {
        ops::gdn_input_proj_conv_snapshot(
            x, ops::SingleProjectionWeight{parent.view(), ops::LinearPolicy::A16Only}, conv,
            {source, conv_state, snapshot_base}, Tensor{}, {q, k, v, z_output}, workspace, cuda);
    };
    if (graph) {
        cudaStream_t stream;
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        cuda_synchronize();
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto stream_execution =
            ninfer::test::cuda_environment().context.execution_view(stream);
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch(stream_execution);
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpyAsync(state.data(), state_before.data(),
                                   state_before.size() * sizeof(std::uint16_t),
                                   cudaMemcpyHostToDevice, stream));
        activation      = make_bf16_activation(kHidden, tokens, 1701U + tokens);
        activation_bits = bf16_bits(activation);
        CUDA_CHECK(cudaMemcpyAsync(device_activation.data(), activation_bits.data(),
                                   device_activation.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
        CUDA_CHECK(cudaStreamDestroy(stream));
    } else {
        launch(cuda_environment().default_execution);
        cuda_synchronize();
    }

    const std::size_t initial_base = static_cast<std::size_t>(initial_slot) * 3 * kChannels;
    const std::span<const std::uint16_t> initial_state(state_before.data() + initial_base,
                                                       3 * kChannels);
    const SnapshotOracle oracle = snapshot_oracle(
        kValueRows, tokens, conv_weight, initial_state, [&](std::int32_t row, std::int32_t token) {
            return quantized_weight::dot_fp64(
                parent.host, row, activation.data() + static_cast<std::size_t>(token) * kHidden,
                kHidden);
        });
    const std::vector<std::uint16_t> state_after = state.bits();
    const std::string suffix =
        " Q8 K=" + std::to_string(kHidden) + " A16 T=" + std::to_string(tokens) +
        " initial=" + std::to_string(initial_slot) + " base=" + std::to_string(kSnapshotBaseSlot);
    int failures = verify_snapshot_outputs(suffix, query, key, value, kValueRows, tokens, oracle,
                                           kQ8GdnInputProjConvSnapshotA16Tolerance);
    failures += compare("snapshot state" + suffix,
                        gather_state(state_after, kChannels, kValueRows, tokens, kSnapshotBaseSlot),
                        oracle.state, kQ8GdnInputProjConvSnapshotA16Tolerance);
    failures += history.verify_guards("snapshot history");
    failures += state.verify_guards("snapshot state" + suffix);
    failures += verify_state_effects("snapshot state" + suffix, state_before, state_after,
                                     kChannels, tokens, slots, kSnapshotBaseSlot);
    failures += z.verify_guards("snapshot z" + suffix);
    failures += z.verify_fully_written("snapshot z" + suffix);
    failures +=
        compare("snapshot z" + suffix, gather_rows(z.values(), kZRows, 0, kZRows, tokens),
                projection_oracle(parent.host, kChannels, kZRows, activation, kHidden, tokens),
                kQ8GdnInputProjConvSnapshotA16Tolerance);
    failures += verify_preserved("snapshot x" + suffix, device_activation, activation_bits);
    failures +=
        verify_preserved("snapshot conv weight" + suffix, device_conv_weight, conv_weight_bits);
    failures += verify_preserved("snapshot initial slot" + suffix, device_initial, initial_offsets);
    failures +=
        verify_preserved("snapshot base slot" + suffix, device_snapshot_base, snapshot_base_value);
    failures += parent.verify_preserved("snapshot parent weight" + suffix);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "snapshot" << suffix << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int run_nvfp4_case(DevicePackedWeight& parent, std::int32_t tokens, ops::LinearPolicy policy,
                   std::int32_t initial_slot) {
    constexpr std::int32_t kHidden           = 5120;
    constexpr std::int32_t kValueRows        = 6144;
    constexpr std::int32_t kZRows            = 6144;
    constexpr std::int32_t kChannels         = 10240;
    constexpr std::int32_t kRows             = kChannels + kZRows;
    constexpr std::int32_t kSnapshotBaseSlot = 1;
    const std::int32_t slots                 = std::max(tokens + 2, initial_slot + 1);
    const std::vector<float> activation =
        make_bf16_activation(kHidden, tokens, 809U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::uint16_t> activation_bits  = bf16_bits(activation);
    const std::vector<float> conv_weight              = make_conv_weight(kChannels, 811U);
    const std::vector<std::uint16_t> conv_weight_bits = bf16_bits(conv_weight);
    const std::vector<std::uint16_t> state_before =
        make_state(kChannels, slots, initial_slot, 821U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::int32_t> initial_value{initial_slot};
    const std::vector<std::int32_t> snapshot_base_value{kSnapshotBaseSlot};

    DeviceBuffer device_activation    = to_device(activation_bits);
    DeviceBuffer device_conv_weight   = to_device(conv_weight_bits);
    DeviceBuffer device_snapshot_base = to_device(snapshot_base_value);
    GuardedBf16Tensor state(kChannels * 3, slots);
    state.copy_from_bits(state_before);
    GuardedBf16Tensor query(kQueryRows, tokens);
    GuardedBf16Tensor key(kKeyRows, tokens);
    GuardedBf16Tensor value(kValueRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.span(), DType::BF16, {kHidden, tokens});
    Tensor conv(device_conv_weight.span(), DType::BF16, {kChannels, 4});
    Tensor conv_state(state.span(), DType::BF16, {kChannels, 3, slots});
    RecordStateFixture history(conv_state, 2);
    const bool source_aliases_snapshots =
        initial_slot >= snapshot_base_value[0] && initial_slot < snapshot_base_value[0] + tokens;
    const auto initial_offsets =
        source_aliases_snapshots
            ? std::vector<std::int64_t>{std::int64_t(initial_slot) * conv_state.nb[2]}
            : history.record_offsets(initial_value);
    DeviceBuffer device_initial = to_device(initial_offsets);
    Tensor initial(device_initial.span(), DType::I64, {1});
    const auto source = source_aliases_snapshots ? dense_record_field(conv_state, 2, initial)
                                                 : history.view(initial);
    Tensor snapshot_base(device_snapshot_base.span(), DType::I32, {1});
    Tensor q                          = query.tensor();
    Tensor k                          = key.tensor();
    Tensor v                          = value.tensor();
    Tensor z_output                   = z.tensor();
    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
        ops::SingleProjectionWeight{parent.view(), policy}, 1, tokens, tokens);
    ninfer::DeviceBuffer workspace_storage(ninfer::test::cuda_environment().context.device(),
                                           std::max<std::size_t>(256, workspace_bytes));
    MemoryArena workspace(workspace_storage.span());

    ops::gdn_input_proj_conv_snapshot(x, ops::SingleProjectionWeight{parent.view(), policy}, conv,
                                      {source, conv_state, snapshot_base}, Tensor{},
                                      {q, k, v, z_output}, workspace,
                                      ninfer::test::cuda_environment().default_execution);
    cuda_synchronize();

    const std::size_t initial_base = static_cast<std::size_t>(initial_slot) * 3 * kChannels;
    const std::span<const std::uint16_t> initial_state(state_before.data() + initial_base,
                                                       3 * kChannels);
    const SnapshotOracle oracle = snapshot_oracle(
        kValueRows, tokens, conv_weight, initial_state, [&](std::int32_t row, std::int32_t token) {
            return quantized_weight::dot_fp64(
                parent.host, row, activation.data() + static_cast<std::size_t>(token) * kHidden,
                kHidden);
        });
    const bool a4 = policy == ops::LinearPolicy::AllowA4;
    const ReductionCriterion& criterion =
        a4 ? kGdnInputProjConvSnapshotA4Tolerance : kGdnInputProjConvSnapshotA16Tolerance;
    const std::string suffix =
        std::string(" NVFP4 ") + (a4 ? "A4" : "A16") + " T=" + std::to_string(tokens) +
        " initial=" + std::to_string(initial_slot) + " base=" + std::to_string(kSnapshotBaseSlot);
    const std::vector<std::uint16_t> state_after = state.bits();
    int failures =
        verify_snapshot_outputs(suffix, query, key, value, kValueRows, tokens, oracle, criterion);
    failures += compare("snapshot state" + suffix,
                        gather_state(state_after, kChannels, kValueRows, tokens, kSnapshotBaseSlot),
                        oracle.state, criterion);
    failures += history.verify_guards("snapshot history");
    failures += state.verify_guards("snapshot state" + suffix);
    failures += verify_state_effects("snapshot state" + suffix, state_before, state_after,
                                     kChannels, tokens, slots, kSnapshotBaseSlot);
    failures += z.verify_guards("snapshot z" + suffix);
    failures += z.verify_fully_written("snapshot z" + suffix);
    failures +=
        compare("snapshot z" + suffix,
                gather_rows(z.values(), kZRows, 0, kZRows, tokens, snapshot_sample_count(tokens)),
                projection_oracle(parent.host, kChannels, kZRows, activation, kHidden, tokens,
                                  snapshot_sample_count(tokens)),
                criterion);
    failures += verify_preserved("snapshot x" + suffix, device_activation, activation_bits);
    failures +=
        verify_preserved("snapshot conv weight" + suffix, device_conv_weight, conv_weight_bits);
    failures += verify_preserved("snapshot initial slot" + suffix, device_initial, initial_offsets);
    failures +=
        verify_preserved("snapshot base slot" + suffix, device_snapshot_base, snapshot_base_value);
    failures += parent.verify_preserved("snapshot parent weight" + suffix);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "snapshot" << suffix << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int run_fp8_case(DevicePackedWeight& parent, std::int32_t tokens, ops::LinearPolicy policy,
                 std::int32_t initial_slot) {
    constexpr std::int32_t kHidden               = 5120;
    constexpr std::int32_t kValueRows            = 6144;
    constexpr std::int32_t kZRows                = 6144;
    constexpr std::int32_t kChannels             = 10240;
    constexpr std::int32_t kRows                 = kChannels + kZRows;
    constexpr std::int32_t kSeparateSnapshotBase = 1;
    const std::int32_t snapshot_base_slot        = kSeparateSnapshotBase;
    const std::int32_t slots = std::max(tokens + snapshot_base_slot + 1, initial_slot + 1);
    const std::vector<float> activation =
        make_bf16_activation(kHidden, tokens, 907U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::uint16_t> activation_bits  = bf16_bits(activation);
    const std::vector<float> conv_weight              = make_conv_weight(kChannels, 911U);
    const std::vector<std::uint16_t> conv_weight_bits = bf16_bits(conv_weight);
    const std::vector<std::uint16_t> state_before =
        make_state(kChannels, slots, initial_slot, 919U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::int32_t> initial_value{initial_slot};
    const std::vector<std::int32_t> snapshot_base_value{snapshot_base_slot};

    DeviceBuffer device_activation    = to_device(activation_bits);
    DeviceBuffer device_conv_weight   = to_device(conv_weight_bits);
    DeviceBuffer device_snapshot_base = to_device(snapshot_base_value);
    GuardedBf16Tensor state(kChannels * 3, slots);
    state.copy_from_bits(state_before);
    GuardedBf16Tensor query(kQueryRows, tokens);
    GuardedBf16Tensor key(kKeyRows, tokens);
    GuardedBf16Tensor value(kValueRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.span(), DType::BF16, {kHidden, tokens});
    Tensor conv(device_conv_weight.span(), DType::BF16, {kChannels, 4});
    Tensor conv_state(state.span(), DType::BF16, {kChannels, 3, slots});
    RecordStateFixture history(conv_state, 2);
    const bool source_aliases_snapshots =
        initial_slot >= snapshot_base_value[0] && initial_slot < snapshot_base_value[0] + tokens;
    const auto initial_offsets =
        source_aliases_snapshots
            ? std::vector<std::int64_t>{std::int64_t(initial_slot) * conv_state.nb[2]}
            : history.record_offsets(initial_value);
    DeviceBuffer device_initial = to_device(initial_offsets);
    Tensor initial(device_initial.span(), DType::I64, {1});
    const auto source    = source_aliases_snapshots ? dense_record_field(conv_state, 2, initial)
                                                    : history.view(initial);
    Tensor snapshot_base = Tensor(device_snapshot_base.span(), DType::I32, {1});
    Tensor q             = query.tensor();
    Tensor k             = key.tensor();
    Tensor v             = value.tensor();
    Tensor z_output      = z.tensor();
    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
        ops::SingleProjectionWeight{parent.view(), policy}, 1, tokens, tokens);
    ninfer::DeviceBuffer workspace_storage(ninfer::test::cuda_environment().context.device(),
                                           std::max<std::size_t>(256, workspace_bytes));
    MemoryArena workspace(workspace_storage.span());

    ops::gdn_input_proj_conv_snapshot(x, ops::SingleProjectionWeight{parent.view(), policy}, conv,
                                      {source, conv_state, snapshot_base}, Tensor{},
                                      {q, k, v, z_output}, workspace,
                                      ninfer::test::cuda_environment().default_execution);
    cuda_synchronize();

    const std::size_t initial_base = static_cast<std::size_t>(initial_slot) * 3 * kChannels;
    const std::span<const std::uint16_t> initial_state(state_before.data() + initial_base,
                                                       3 * kChannels);
    const SnapshotOracle oracle = snapshot_oracle(
        kValueRows, tokens, conv_weight, initial_state, [&](std::int32_t row, std::int32_t token) {
            return quantized_weight::dot_fp64(
                parent.host, row, activation.data() + static_cast<std::size_t>(token) * kHidden,
                kHidden);
        });
    const bool uses_a8                  = policy == ops::LinearPolicy::AllowA8;
    const ReductionCriterion& criterion = uses_a8 ? kFp8GdnInputProjConvSnapshotA8Tolerance
                                                  : kFp8GdnInputProjConvSnapshotA16Tolerance;
    const std::string suffix =
        std::string(" FP8 ") + (uses_a8 ? "A8" : "A16") + " T=" + std::to_string(tokens) +
        " initial=" + std::to_string(initial_slot) + " base=" + std::to_string(snapshot_base_slot);
    const std::vector<std::uint16_t> state_after = state.bits();
    int failures =
        verify_snapshot_outputs(suffix, query, key, value, kValueRows, tokens, oracle, criterion);
    failures +=
        compare("snapshot state" + suffix,
                gather_state(state_after, kChannels, kValueRows, tokens, snapshot_base_slot),
                oracle.state, criterion);
    failures += history.verify_guards("snapshot history");
    failures += state.verify_guards("snapshot state" + suffix);
    failures += verify_state_effects("snapshot state" + suffix, state_before, state_after,
                                     kChannels, tokens, slots, snapshot_base_slot);
    failures += z.verify_guards("snapshot z" + suffix);
    failures += z.verify_fully_written("snapshot z" + suffix);
    failures +=
        compare("snapshot z" + suffix,
                gather_rows(z.values(), kZRows, 0, kZRows, tokens, snapshot_sample_count(tokens)),
                projection_oracle(parent.host, kChannels, kZRows, activation, kHidden, tokens,
                                  snapshot_sample_count(tokens)),
                criterion);
    failures += verify_preserved("snapshot x" + suffix, device_activation, activation_bits);
    failures +=
        verify_preserved("snapshot conv weight" + suffix, device_conv_weight, conv_weight_bits);
    failures += verify_preserved("snapshot initial slot" + suffix, device_initial, initial_offsets);
    failures +=
        verify_preserved("snapshot base slot" + suffix, device_snapshot_base, snapshot_base_value);
    failures += parent.verify_preserved("snapshot parent weight" + suffix);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "snapshot" << suffix << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

} // namespace

namespace ninfer::test::gdn_input_conv {
int run_snapshot(Weights& weights, const SnapshotCase& c) {
    const auto p                   = weights.profile;
    const bool check_history_words = p.format == QType::FP8_E4M3FN_ROW_BF16 && p.hidden == 2048;
    const int initial              = c.initial < 0 ? c.width + 1 : c.initial;
    if (!c.batch && p.qk_rows == 2048) {
        switch (p.format) {
        case QType::Q4_G64_FP16:
            return run_q4_q5_case(weights.first, *weights.second, c.width, initial,
                                  c.full_reference);
        case QType::Q8_G32_FP16:
            return run_q8_case(weights.first, c.width, initial, c.graph);
        case QType::NVFP4:
            return run_nvfp4_case(weights.first, c.width, c.policy, initial);
        case QType::FP8_E4M3FN_ROW_BF16:
            return run_fp8_case(weights.first, c.width, c.policy, initial);
        default:
            throw std::logic_error("unknown snapshot test format");
        }
    }
    const int channels    = 2 * p.qk_rows + p.value_rows();
    const auto conv       = make_conv_weight(channels, c.conv_seed);
    const auto projection = weights.projection(c.policy);
    std::optional<gdn_control::Fixture> ctrl;
    if (c.combined) ctrl.emplace(gdn_control::Profile{32, 2048}, gdn_control::Case{c.batch}, false);
    const auto capacity = ctrl ? ops::gdn_input_proj_conv_control_workspace_capacity_bytes(
                                     ops::projection_profile(projection),
                                     ops::projection_profile(ctrl->weights.prepared), c.batch, 1, 1)
                               : ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                                     projection, c.batch ? c.batch : 1, c.width, c.width);
    const auto criterion =
        p.format == QType::Q8_G32_FP16 ? kQ8GdnInputProjConvSnapshotA16Tolerance
        : p.format == QType::FP8_E4M3FN_ROW_BF16
            ? (c.policy == ops::LinearPolicy::A16Only ? kFp8GdnInputProjConvSnapshotA16Tolerance
                                                      : kFp8GdnInputProjConvSnapshotA8Tolerance)
        : c.policy == ops::LinearPolicy::AllowA4 ? kGdnInputProjConvSnapshotA4Tolerance
                                                 : kGdnInputProjConvSnapshotA16Tolerance;
    return run_batched_case(
        std::string(p.name) + "/w" + std::to_string(c.width) + "/b" + std::to_string(c.batch),
        p.hidden, p.value_rows(), p.value_rows(), c.width, c.batch ? c.batch : 1, c.valid, conv,
        capacity, criterion,
        [&](int row, int column, const std::vector<float>& x) {
            return weights.project(row, x.data() + std::size_t(column) * p.hidden);
        },
        [&](int row, int column, const std::vector<float>& x) {
            return weights.project(channels + row, x.data() + std::size_t(column) * p.hidden);
        },
        [&](const Tensor& x, const Tensor& conv, StateFieldView source, StateFieldView destination,
            Tensor& state, const Tensor& valid, const Tensor& bases, Tensor& q, Tensor& k,
            Tensor& v, Tensor& z, MemoryArena& arena, CudaExecutionView execution) {
            if (ctrl)
                return ops::gdn_input_proj_conv_control(x, projection, conv, source, destination,
                                                        valid, {q, k, v, z},
                                                        {ctrl->weights.prepared, ctrl->a_log_tensor,
                                                         ctrl->dt_bias_tensor, ctrl->outputs},
                                                        arena, execution);
            if (x.ne[1] == 1)
                ops::gdn_input_proj_conv_update(x, projection, conv, source, destination, valid,
                                                {q, k, v, z}, arena, execution);
            else
                ops::gdn_input_proj_conv_snapshot(x, projection, conv, {source, state, bases},
                                                  valid, {q, k, v, z}, arena, execution);
        },
        p.qk_rows, c.graph, c.full_reference, check_history_words, c.alias_last_snapshot,
        ctrl ? &*ctrl : nullptr);
}
} // namespace ninfer::test::gdn_input_conv
