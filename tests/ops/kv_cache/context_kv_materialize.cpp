#include "ops/suite.h"
#include "../../../tools/support/state_record_fixture.h"
#include <optional>
#include "core/weight.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ninfer/ops/context_kv_materialize.h"

#include "ops/op_tester.h"
#include "ops/ragged_fixture.h"
#include "core/decode_graph.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

void add_bf16_context_materialize_cases(OpSuite&);

namespace {
constexpr ops::ContextKVMaterializeProfile kProfile{5120,   128,  8, 2048, QType::Q8_G32_FP16,
                                                    1.e-6F, 1.e7F};


constexpr ops::ContextKVMaterializeProfile kSmallProfile{2048,   128,  2, 2048, QType::Q8_G32_FP16,
                                                         1.e-6F, 1.e7F};

constexpr int kLayers             = static_cast<int>(ops::kContextKVMaterializeLayers);
constexpr int kHeadDim            = 128;
constexpr int kCapacity           = 2048;
constexpr int kLaneCapacity       = 8;
constexpr int kPaddedCapacity     = 2056;
constexpr std::uint16_t kSentinel = 0xffffU; // NaN in both cache formats.
constexpr double kEpsilon         = 1.0e-6;
constexpr double kTheta           = 1.0e7;

constexpr ReductionCriterion kKeyCriterion{
    3.0e-3,
    1.0e-2,
    6.0e-3,
};

constexpr ReductionCriterion kValueCriterion{
    2.9e-3,
    4.0e-3,
    3.8e-3,
};

std::size_t cache_elements(int heads) {
    return static_cast<std::size_t>(kHeadDim) * kPaddedCapacity * heads * kLaneCapacity;
}

std::size_t cache_index(int heads, int lane, int head, int slot, int dim) {
    return static_cast<std::size_t>(dim) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(slot) +
                static_cast<std::size_t>(kPaddedCapacity) *
                    (static_cast<std::size_t>(head) + static_cast<std::size_t>(heads) * lane));
}

std::vector<float> make_context(int hidden, int columns, std::uint32_t seed) {
    std::vector<float> result(static_cast<std::size_t>(hidden) * columns);
    for (int column = 0; column < columns; ++column) {
        for (int row = 0; row < hidden; ++row) {
            const std::uint32_t coordinate = static_cast<std::uint32_t>(row) * 29U +
                                             static_cast<std::uint32_t>(column) * 47U + seed * 13U;
            const int centered = static_cast<int>(coordinate % 257U) - 128;
            result[static_cast<std::size_t>(column) * hidden + row] =
                bf16_to_f32(f32_to_bf16(static_cast<float>(centered) * (1.0F / 192.0F)));
        }
    }
    return result;
}

std::vector<float> make_norm(int layer) {
    std::vector<float> result(kHeadDim);
    for (int dim = 0; dim < kHeadDim; ++dim) {
        const float value = 0.75F + static_cast<float>(layer) * 0.03125F +
                            static_cast<float>((dim * 7 + layer) % 19) * (1.0F / 128.0F);
        result[static_cast<std::size_t>(dim)] = bf16_to_f32(f32_to_bf16(value));
    }
    return result;
}

struct LayerStorage {
    quantized_weight::PackedWeight key_host;
    quantized_weight::PackedWeight value_host;
    std::vector<double> decoded_key, decoded_value_samples;
    DeviceBuffer parent_device;
    std::vector<std::uint8_t> parent_host;
    std::vector<float> norm_host;
    DeviceBuffer norm_device;
    GuardedDeviceBuffer cache_k, cache_v;

    explicit LayerStorage(std::size_t bytes) : cache_k(bytes), cache_v(bytes) {}
};

struct Fixture {
    const ops::ContextKVMaterializeProfile profile;
    std::vector<int> value_rows;
    std::vector<LayerStorage> storage;
    std::array<ops::ContextKVMaterializeLayerView, kLayers> views;
    std::optional<tool::StateRecordFixture> records;

    explicit Fixture(ops::ContextKVMaterializeProfile p = kProfile) : profile(p) {
        const int hidden = profile.hidden_size;
        const int rows   = profile.kv_heads * kHeadDim;
        if (is_small()) {
            value_rows.resize(rows);
            std::iota(value_rows.begin(), value_rows.end(), 0);
        } else {
            value_rows = {0, 127, 511, 1023};
        }
        const int key_row              = 4096;
        const int value_row            = key_row + rows;
        const std::size_t parent_codes = std::size_t(value_row + rows) * hidden;
        const std::size_t bytes        = cache_elements(profile.kv_heads) * sizeof(std::uint16_t);

        storage.reserve(kLayers);
        std::vector<Tensor> fields;
        const quantized_weight::PatternedWeightOptions weight_options{
            quantized_weight::RowSplitScalePattern::Tiny};
        for (int layer = 0; layer < kLayers; ++layer) {
            auto& target    = storage.emplace_back(bytes);
            target.key_host = quantized_weight::make_patterned_weight(
                QType::Q8_G32_FP16, rows, hidden, 0x310U + 2U * layer, weight_options);
            target.value_host = quantized_weight::make_patterned_weight(
                QType::Q8_G32_FP16, rows, hidden, 0x311U + 2U * layer, weight_options);
            target.decoded_key.resize(std::size_t(rows) * hidden);
            target.decoded_value_samples.resize(value_rows.size() * hidden);
            parallel_rows(rows, std::uint64_t(rows) * hidden, [&](int first, int last) {
                for (int row = first; row < last; ++row)
                    for (int k = 0; k < hidden; ++k)
                        target.decoded_key[std::size_t(row) * hidden + k] =
                            quantized_weight::logical_weight_fp64(target.key_host, row, k);
            });
            parallel_rows(static_cast<int>(value_rows.size()), value_rows.size() * hidden,
                          [&](int first, int last) {
                              for (int i = first; i < last; ++i)
                                  for (int k = 0; k < hidden; ++k)
                                      target.decoded_value_samples[std::size_t(i) * hidden + k] =
                                          quantized_weight::logical_weight_fp64(target.value_host,
                                                                                value_rows[i], k);
                          });
            target.parent_host.resize(parent_codes + parent_codes / 16, 0x63);
            const auto put = [&](const quantized_weight::PackedWeight& weight, int row) {
                std::copy_n(weight.payload.data(), weight.code_plane_bytes,
                            target.parent_host.data() + row * hidden);
                std::copy_n(weight.payload.data() + weight.scale_plane_offset,
                            weight.scale_plane_bytes,
                            target.parent_host.data() + parent_codes + row * (hidden / 32) * 2);
            };
            put(target.key_host, key_row);
            put(target.value_host, value_row);
            target.parent_device = to_device(target.parent_host);
            const auto row_view  = [&](const quantized_weight::PackedWeight& weight, int row) {
                auto result = weight.device_weight(target.parent_device.span());
                result.qdata =
                    static_cast<const std::uint8_t*>(target.parent_device.data()) + row * hidden;
                result.scales = static_cast<const std::uint8_t*>(target.parent_device.data()) +
                                parent_codes + row * (hidden / 32) * 2;
                result.payload_bytes = target.parent_host.size();
                return result;
            };
            target.norm_host   = make_norm(layer);
            target.norm_device = to_device_bf16(target.norm_host);
            target.cache_k.fill(0xff);
            target.cache_v.fill(0xff);

            views[static_cast<std::size_t>(layer)] = {
                row_view(target.key_host, key_row),
                row_view(target.value_host, value_row),
                Tensor(target.norm_device.span(), DType::BF16, {kHeadDim}),
                {},
            };
            fields.emplace_back(target.cache_k.span(), DType::BF16,
                                std::initializer_list<std::int32_t>{
                                    kHeadDim, kPaddedCapacity, profile.kv_heads, kLaneCapacity});
            fields.emplace_back(target.cache_v.span(), DType::FP16,
                                std::initializer_list<std::int32_t>{
                                    kHeadDim, kPaddedCapacity, profile.kv_heads, kLaneCapacity});
        }
        records.emplace(fields, 3);
    }

    bool is_small() const { return profile.kv_heads == kSmallProfile.kv_heads; }

    void bind(const Tensor& offsets) {
        for (int layer = 0; layer < kLayers; ++layer)
            views[layer].cache = {.k               = records->field(2 * layer, offsets),
                                  .v               = records->field(2 * layer + 1, offsets),
                                  .capacity        = kCapacity,
                                  .padded_capacity = kPaddedCapacity,
                                  .num_kv_heads    = profile.kv_heads,
                                  .head_dim        = kHeadDim};
    }

    void reset_cache() {
        for (LayerStorage& layer : storage) {
            layer.cache_k.fill(0xff);
            layer.cache_v.fill(0xff);
        }
        records->upload();
    }
};

double dot_fp64(const double* weight, const float* input, int hidden) {
    double result = 0;
    for (int k = 0; k < hidden; ++k) result += weight[k] * double(input[k]);
    return result;
}

float represented_projection(const double* weight, const float* input, int hidden) {
    const double dot = dot_fp64(weight, input, hidden);
    // Round the FP64 mathematical dot directly to the semantic BF16 V boundary.
    // BF16 has eight significand bits and a minimum subnormal quantum of 2^-133.
    int exponent = 0;
    (void)std::frexp(dot, &exponent);
    const double quantum = std::ldexp(1.0, std::max(-133, exponent - 8));
    return static_cast<float>(std::nearbyint(dot / quantum) * quantum);
}

void append_key_oracle(const LayerStorage& layer, const float* input, int hidden, int head,
                       int position, std::vector<double>& expected) {
    std::array<double, kHeadDim> raw{};
    double square_sum = 0.0;
    for (int dim = 0; dim < kHeadDim; ++dim) {
        const int row = head * kHeadDim + dim;
        raw[static_cast<std::size_t>(dim)] =
            dot_fp64(layer.decoded_key.data() + std::size_t(row) * hidden, input, hidden);
        square_sum += raw[static_cast<std::size_t>(dim)] * raw[static_cast<std::size_t>(dim)];
    }
    const double inverse = 1.0 / std::sqrt(square_sum / kHeadDim + kEpsilon);
    for (int pair = 0; pair < kHeadDim / 2; ++pair) {
        const double first = raw[static_cast<std::size_t>(pair)] * inverse *
                             layer.norm_host[static_cast<std::size_t>(pair)];
        const double second = raw[static_cast<std::size_t>(pair + kHeadDim / 2)] * inverse *
                              layer.norm_host[static_cast<std::size_t>(pair + kHeadDim / 2)];
        const double angle = static_cast<double>(position) *
                             std::pow(kTheta, -2.0 * static_cast<double>(pair) / kHeadDim);
        const double cosine = std::cos(angle);
        const double sine   = std::sin(angle);
        expected.push_back(first * cosine - second * sine);
        expected.push_back(second * cosine + first * sine);
    }
}

struct Snapshot {
    std::array<std::vector<std::uint16_t>, kLayers> keys, values;

    explicit Snapshot(const Fixture& fixture) {
        fixture.records->copy_back();
        for (int layer = 0; layer < kLayers; ++layer) {
            const auto& source = fixture.storage[layer];
            keys[layer]        = from_device<std::uint16_t>(source.cache_k.data(),
                                                            cache_elements(fixture.profile.kv_heads));
            values[layer]      = from_device<std::uint16_t>(source.cache_v.data(),
                                                            cache_elements(fixture.profile.kv_heads));
        }
    }
};

struct LiveToken {
    int column;
    int record;
};

int verify_state_effect(const std::string& label, const Snapshot& snapshot, int heads,
                        const std::vector<int>& positions, const std::vector<LiveToken>& tokens) {
    std::array<std::array<bool, kCapacity>, kLaneCapacity> written{};
    for (const auto [column, record] : tokens)
        written[record][positions[column] % kCapacity] = true;

    int failures = 0;
    for (int layer = 0; layer < kLayers; ++layer) {
        const auto& cache_k = snapshot.keys[layer];
        const auto& cache_v = snapshot.values[layer];
        int first_bad       = -1;
        for (int lane = 0; lane < kLaneCapacity && first_bad < 0; ++lane) {
            for (int head = 0; head < heads && first_bad < 0; ++head) {
                for (int slot = 0; slot < kPaddedCapacity && first_bad < 0; ++slot) {
                    const bool live = slot < kCapacity && written[lane][slot];
                    for (int dim = 0; dim < kHeadDim; ++dim) {
                        const std::size_t index = cache_index(heads, lane, head, slot, dim);
                        if ((cache_k[index] != kSentinel) != live ||
                            (cache_v[index] != kSentinel) != live) {
                            first_bad = static_cast<int>(index);
                            break;
                        }
                    }
                }
            }
        }
        if (first_bad >= 0) {
            std::cerr << label << " layer=" << layer
                      << ": invalid state-effect footprint at element " << first_bad << '\n';
            ++failures;
        }
    }
    return failures;
}

void append_segment(std::vector<LiveToken>& tokens, std::vector<LiveToken>& samples, int begin,
                    int count, int record, bool small_profile, bool ragged) {
    for (int i = 0; i < count; ++i) {
        const LiveToken token{begin + i, record};
        tokens.push_back(token);
        if (i == 0 || i == count - 1 || (ragged && i == 64) ||
            (small_profile &&
             (i < 8 || i == 15 || i == 16 || i == 31 || i == 32 || i == 63 || i == 64 || i == 127 ||
              i == 128 || i == 255 || i == 256 || i == 1024))) {
            samples.push_back(token);
        }
    }
}

int verify_numeric_samples(const std::string& label, const Fixture& fixture,
                           const Snapshot& snapshot, const std::vector<float>& context,
                           const std::vector<int>& positions, const std::vector<LiveToken>& samples,
                           const std::vector<int>& heads) {
    if (samples.empty()) return 0;
    const int hidden   = fixture.profile.hidden_size;
    const int kv_heads = fixture.profile.kv_heads;
    int failures       = 0;
    for (int layer = 0; layer < kLayers; ++layer) {
        const LayerStorage& source         = fixture.storage[layer];
        const auto& cache_k_bits           = snapshot.keys[layer];
        const auto& cache_v_bits           = snapshot.values[layer];
        const auto& value_rows             = fixture.value_rows;
        const std::size_t keys_per_token   = heads.size() * kHeadDim;
        const std::size_t values_per_token = value_rows.size();
        std::vector<double> key_got(samples.size() * keys_per_token), key_expected(key_got.size());
        std::vector<double> value_got(samples.size() * values_per_token),
            value_expected(value_got.size());
        parallel_rows(
            static_cast<int>(samples.size()),
            samples.size() * (keys_per_token + values_per_token) * hidden,
            [&](int first, int last) {
                std::vector<double> head_expected;
                for (int sample = first; sample < last; ++sample) {
                    const auto [column, record] = samples[sample];
                    const int position          = positions[column];
                    const int slot              = position % kCapacity;
                    const float* input          = context.data() + std::size_t(column) * hidden;
                    std::size_t key_index       = sample * keys_per_token;
                    for (int head : heads) {
                        head_expected.clear();
                        append_key_oracle(source, input, hidden, head, position, head_expected);
                        for (int pair = 0; pair < kHeadDim / 2; ++pair) {
                            const auto lo = cache_index(kv_heads, record, head, slot, pair);
                            const auto hi =
                                cache_index(kv_heads, record, head, slot, pair + kHeadDim / 2);
                            key_got[key_index]        = bf16_to_f32(cache_k_bits[lo]);
                            key_expected[key_index++] = head_expected[2 * pair];
                            key_got[key_index]        = bf16_to_f32(cache_k_bits[hi]);
                            key_expected[key_index++] = head_expected[2 * pair + 1];
                        }
                    }
                    for (std::size_t i = 0; i < values_per_token; ++i) {
                        const int row          = value_rows[i];
                        const auto represented = represented_projection(
                            source.decoded_value_samples.data() + i * hidden, input, hidden);
                        const auto expected_bits =
                            quantized_weight::detail::f32_to_f16(represented);
                        const auto index =
                            cache_index(kv_heads, record, row / kHeadDim, slot, row % kHeadDim);
                        value_expected[sample * values_per_token + i] =
                            quantized_weight::detail::f16_to_f32(expected_bits);
                        value_got[sample * values_per_token + i] =
                            quantized_weight::detail::f16_to_f32(cache_v_bits[index]);
                    }
                }
            });
        failures += verify_reduction(label + " K layer=" + std::to_string(layer), key_got,
                                     key_expected, kKeyCriterion);
        failures += verify_reduction(label + " V layer=" + std::to_string(layer), value_got,
                                     value_expected, kValueCriterion);
        if (fixture.is_small() && std::any_of(value_got.begin(), value_got.end(), [](double value) {
                const auto bf16 = bf16_to_f32(f32_to_bf16(static_cast<float>(value)));
                return quantized_weight::detail::f16_to_f32(
                           quantized_weight::detail::f32_to_f16(bf16)) != value;
            })) {
            std::cerr << label << " V layer=" << layer << " bypassed the BF16 storage boundary\n";
            ++failures;
        }
    }
    return failures;
}

int verify_result(const std::string& label, const Fixture& fixture,
                  const std::vector<float>& context, const std::vector<int>& positions,
                  const std::vector<LiveToken>& tokens, const std::vector<LiveToken>& samples,
                  const std::vector<int>& heads) {
    const Snapshot snapshot(fixture);
    return verify_state_effect(label, snapshot, fixture.profile.kv_heads, positions, tokens) +
           verify_numeric_samples(label, fixture, snapshot, context, positions, samples, heads);
}

int run_case(Fixture& fixture, const std::string& label, int width, int batch,
             const std::vector<int>& counts, const std::vector<int>& state_records,
             std::vector<int> positions, std::uint32_t input_seed, bool narrow = false,
             bool zero_input = false, std::optional<std::size_t> expected_peak = {},
             bool force_graph = false) {
    const int columns          = width * batch;
    const int hidden           = fixture.profile.hidden_size;
    std::vector<float> context = make_context(hidden, columns, input_seed);
    if (zero_input) std::fill(context.begin(), context.end(), 0.0f);
    DeviceBuffer context_device   = to_device_bf16(context);
    DeviceBuffer positions_device = to_device_i32(positions);
    DeviceBuffer counts_device    = to_device_i32(counts);
    const auto state_offsets      = fixture.records->record_offsets(state_records);
    DeviceBuffer offsets_device   = to_device(state_offsets);
    const std::size_t workspace_bytes =
        ops::context_kv_materialize_workspace_capacity_bytes(fixture.profile, batch, width, width);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 1));
    MemoryArena workspace(scratch.span());
    Tensor context_tensor(context_device.span(), DType::BF16, {hidden, width, batch});
    Tensor positions_tensor(positions_device.span(), DType::I32, {width, batch});
    Tensor counts_tensor(counts_device.span(), DType::I32, {batch});
    Tensor offsets_tensor(offsets_device.span(), DType::I64, {batch});
    fixture.bind(offsets_tensor);
    const ops::ContextKVMaterializeExecutionEnvelope envelope{
        narrow ? static_cast<std::uint32_t>(*std::min_element(counts.begin(), counts.end())) : 0U,
        narrow ? static_cast<std::uint32_t>(*std::max_element(counts.begin(), counts.end()))
               : static_cast<std::uint32_t>(width)};
    const auto launch = [&](CudaExecutionView cuda) {
        ops::context_kv_materialize(context_tensor, positions_tensor, counts_tensor, fixture.views,
                                    fixture.profile, envelope, workspace, cuda);
    };
    const auto check_pass = [&](const std::string& pass_label, const std::vector<int>& pos,
                                const std::vector<int>& live_counts,
                                const std::vector<int>& slots) {
        std::vector<LiveToken> tokens, samples;
        for (int b = 0; b < batch; ++b)
            append_segment(tokens, samples, b * width, live_counts[b], slots[b], fixture.is_small(),
                           false);
        const auto heads = fixture.is_small()                        ? std::vector{0, 1}
                           : width == 1 || width == 8 || width >= 16 ? std::vector{0, 3, 7}
                                                                     : std::vector{width % 8};
        return verify_result(pass_label, fixture, context, pos, tokens, samples, heads);
    };
    launch(ninfer::test::cuda_environment().default_execution);
    cuda_synchronize();
    int failures = check_pass(label, positions, counts, state_records);
    failures += verify_exact("counts readonly", from_device<int>(counts_device, batch), counts);
    failures +=
        verify_exact("positions readonly", from_device<int>(positions_device, columns), positions);
    failures += verify_exact("offsets readonly", from_device<std::int64_t>(offsets_device, batch),
                             state_offsets);
    failures += scratch.verify_guards(label + " workspace");
    if (workspace.used() != 0 || workspace.peak_used() > workspace_bytes) ++failures;
    if (expected_peak && workspace.peak_used() != *expected_peak) {
        std::cerr << label << " workspace peak=" << workspace.peak_used()
                  << " interval capacity=" << *expected_peak << '\n';
        ++failures;
    }
    if (force_graph ||
        (!narrow && !fixture.is_small() &&
         (batch == 8 || (batch == 1 && (width == 1 || width == 8 || width >= 16))))) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "graph stream");
        const auto stream_execution =
            ninfer::test::cuda_environment().context.execution_view(stream);
        {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
            definition.capture(stream, [&] { launch(stream_execution); });
            executable.instantiate(definition);
            for (int replay = 0; replay < 3; ++replay) {
                std::vector<int> next_counts(batch), next_slots(batch), next_positions(columns, -1);
                for (int b = 0; b < batch; ++b) {
                    next_counts[b] = replay == 0   ? width
                                     : replay == 1 ? (b + width / 2) % (width + 1)
                                                   : 0;
                    next_slots[b]  = next_counts[b] ? (b * 3 + 1) % 8 : -1;
                    for (int i = 0; i < next_counts[b]; ++i)
                        next_positions[b * width + i] =
                            (fixture.is_small() ? 4093 : 262140) + b * 4096 + i;
                }
                fixture.reset_cache();
                cuda_synchronize();
                counts_device.copy_from_host(next_counts.data(), batch * 4);
                const auto next_offsets = fixture.records->record_offsets(next_slots);
                offsets_device.copy_from_host(next_offsets.data(), batch * sizeof(std::int64_t));
                positions_device.copy_from_host(next_positions.data(), columns * 4);
                executable.launch(stream);
                cuda_synchronize(stream);
                failures += check_pass(label + " replay " + std::to_string(replay), next_positions,
                                       next_counts, next_slots);
                failures += scratch.verify_guards(label + " replay scratch");
                failures += verify_exact("replay counts readonly",
                                         from_device<int>(counts_device, batch), next_counts);
                failures +=
                    verify_exact("replay positions readonly",
                                 from_device<int>(positions_device, columns), next_positions);
                failures +=
                    verify_exact("replay offsets readonly",
                                 from_device<std::int64_t>(offsets_device, batch), next_offsets);
            }
        }
        cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
    }
    failures += verify_exact("context readonly", from_device_bf16(context_device, context.size()),
                             std::vector<double>(context.begin(), context.end()));
    failures += !fixture.records->guards_intact();
    for (const auto& layer : fixture.storage) {
        failures += layer.cache_k.verify_guards(label + " K ring");
        failures += layer.cache_v.verify_guards(label + " V ring");
    }

    return failures;
}

int run_ragged_case(Fixture& fixture, const std::string& label, std::vector<int> lengths,
                    bool graph) {
    RaggedFixture ragged(std::move(lengths));
    const int tokens = ragged.tokens(), segments = ragged.segments();
    const int hidden           = fixture.profile.hidden_size;
    std::vector<float> context = make_context(hidden, tokens, 0x901U + tokens);
    std::vector<int> positions(tokens), slots(segments);
    const auto fill_inputs = [&](int pass) {
        for (int s = 0; s < segments; ++s) {
            slots[s] = (s * 3 + 1 + pass) % 8;
            const int base =
                fixture.is_small() ? (s + 1 + pass) * 2048 - 3 : 262140 + s * 4096 + pass * 17;
            for (int t = 0; t < ragged.lengths[s]; ++t) positions[ragged.prefix[s] + t] = base + t;
        }
    };
    fill_inputs(0);
    DeviceBuffer context_device       = to_device_bf16(context);
    DeviceBuffer positions_device     = to_device_i32(positions);
    auto state_offsets                = fixture.records->record_offsets(slots);
    DeviceBuffer offsets_device       = to_device(state_offsets);
    const std::size_t workspace_bytes = ops::context_kv_materialize_workspace_capacity_bytes(
        fixture.profile, tokens, tokens, segments, segments);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 1));
    MemoryArena workspace(scratch.span());
    Tensor context_tensor(context_device.span(), DType::BF16, {hidden, tokens});
    Tensor positions_tensor(positions_device.span(), DType::I32, {tokens});
    Tensor offsets_tensor(offsets_device.span(), DType::I64, {segments});
    fixture.bind(offsets_tensor);
    const auto launch = [&](CudaExecutionView cuda) {
        ops::context_kv_materialize(context_tensor, ragged.view, positions_tensor, fixture.views,
                                    fixture.profile, workspace, cuda);
    };
    const auto check_pass = [&](const std::string& pass_label) {
        std::vector<LiveToken> live, samples;
        for (int s = 0; s < segments; ++s) {
            append_segment(live, samples, ragged.prefix[s], ragged.lengths[s], slots[s],
                           fixture.is_small(), true);
        }
        const auto heads = fixture.is_small() ? std::vector{0, 1} : std::vector{0, 3, 7};
        int failures = verify_result(pass_label, fixture, context, positions, live, samples, heads);
        failures += verify_exact("ragged positions readonly",
                                 from_device<int>(positions_device, tokens), positions);
        failures +=
            verify_exact("ragged offsets readonly",
                         from_device<std::int64_t>(offsets_device, segments), state_offsets);
        failures += scratch.verify_guards(pass_label + " workspace");
        failures += !fixture.records->guards_intact();
        return failures;
    };
    fixture.reset_cache();
    launch(ninfer::test::cuda_environment().default_execution);
    cuda_synchronize();
    int failures = check_pass(label);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << " ragged workspace peak=" << workspace.peak_used()
                  << " capacity=" << workspace_bytes << '\n';
        ++failures;
    }
    if (graph) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "graph stream");
        const auto stream_exec = ninfer::test::cuda_environment().context.execution_view(stream);
        {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
            definition.capture(stream, [&] { launch(stream_exec); });
            executable.instantiate(definition);
            for (int replay = 1; replay <= 2; ++replay) {
                fill_inputs(replay);
                fixture.reset_cache();
                cuda_synchronize();
                state_offsets = fixture.records->record_offsets(slots);
                offsets_device.copy_from_host(state_offsets.data(),
                                              segments * sizeof(std::int64_t));
                positions_device.copy_from_host(positions.data(), tokens * 4);
                executable.launch(stream);
                cuda_synchronize(stream);
                failures += check_pass(label + " replay=" + std::to_string(replay));
            }
        }
        cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
    }
    return failures;
}

int run_small_batched_case(Fixture& fixture, const std::string& label, int width, int batch,
                           bool graph, bool narrow = false,
                           std::optional<std::size_t> expected_peak = {}) {
    std::vector<int> counts(batch), slots(batch), positions(width * batch, -1);
    const int max_count = narrow ? width / 2 : width;
    for (int b = 0; b < batch; ++b) {
        counts[b]       = b == batch - 1 ? max_count : b % 3 == 0 ? 0 : width / 2;
        slots[b]        = counts[b] ? (3 * b + 2) % kLaneCapacity : -1;
        const int start = (b % 2 + 1) * kCapacity - 3;
        for (int i = 0; i < counts[b]; ++i) positions[b * width + i] = start + i;
    }
    fixture.reset_cache();
    return run_case(fixture, label, width, batch, counts, slots, positions, 0x705U + width, narrow,
                    false, expected_peak, graph);
}

void add_small_context_materialize_cases(OpSuite& suite) {
    struct Case {
        int width, batch;
        bool graph;
        std::vector<int> lengths;
    };

    const std::vector<Case> cases{
        {8, 1, true, {}},
        {8, 2, false, {}},
        {8, 4, false, {}},
        {8, 8, true, {}},
        {1, 1, false, {}},
        {17, 1, false, {}},
        {64, 1, false, {}},
        {128, 1, false, {}},
        {256, 1, true, {}},
        {384, 1, false, {}},
        {2048, 1, false, {}},
        {0, 0, false, {17}},
        {0, 0, true, {4, 4, 4}},
        {0, 0, true, {15, 17, 33}},
        {0, 0, true, {513, 512, 256}},
        {0, 0, true, {1025, 1025, 17}},
    };
    std::vector<OpCase> catalogue;
    for (const auto& [width, batch, graph, lengths] : cases) {
        std::string label = "context_materialize/h2048/";
        if (lengths.empty()) {
            label += "C=" + std::to_string(width) + " B=" + std::to_string(batch);
        } else {
            label += "ragged";
            for (const int length : lengths) label += "_" + std::to_string(length);
        }
        catalogue.push_back(
            {std::move(label), {{"format", "q8"}, {"execution", graph ? "graph" : "eager"}}});
    }
    suite.add(catalogue, [cases, catalogue](auto selected) {
        Fixture fixture(kSmallProfile);
        int failures = 0;
        for (const auto i : selected) {
            const auto& [width, batch, graph, lengths] = cases[i];
            const auto& label                          = catalogue[i].id;
            if (lengths.empty())
                failures += run_small_batched_case(fixture, label, width, batch, graph);
            else
                failures += run_ragged_case(fixture, label, lengths, graph);
        }
        return failures;
    });

    suite.add(
        "context_materialize/h2048/capacity",
        [] {
            const auto ragged = [](int lo, int hi, int min_seqs, int max_seqs) {
                return ops::context_kv_materialize_workspace_capacity_bytes(kSmallProfile, lo, hi,
                                                                            min_seqs, max_seqs);
            };
            int failures     = 0;
            const auto equal = [&](std::string_view label, std::size_t got, std::size_t expected) {
                if (got == expected) return;
                std::cerr << label << " capacity=" << got << " expected=" << expected << '\n';
                ++failures;
            };
            Fixture fixture(kSmallProfile);
            for (int batch : {1, 2, 4, 8}) {
                const int width  = batch == 1 ? kCapacity : 16;
                int witness      = 1;
                std::size_t peak = 0;
                for (int count = 1; count <= width; ++count) {
                    const int columns  = batch * count;
                    const int segments = (columns + kCapacity - 1) / kCapacity;
                    const auto bytes   = ragged(columns, columns, segments, segments);
                    if (bytes > peak) {
                        witness = count;
                        peak    = bytes;
                    }
                }
                equal("batched width interval",
                      ops::context_kv_materialize_workspace_capacity_bytes(kSmallProfile, batch, 1,
                                                                           width),
                      peak);
                // A fixed C must cover every count envelope up to C.
                equal("batched fixed width",
                      ops::context_kv_materialize_workspace_capacity_bytes(kSmallProfile, batch,
                                                                           width, width),
                      peak);
                failures += run_small_batched_case(fixture, "h2048 batched capacity witness",
                                                   witness, batch, false, false, peak);
            }
            failures += run_small_batched_case(fixture, "h2048 narrow prefix", 8, 8, false, true,
                                               ragged(32, 32, 1, 1));

            std::size_t peak = 0;
            for (int t = 17; t <= 255; ++t) peak = std::max(peak, ragged(t, t, 17, 17));
            equal("ragged interval over schedule boundaries", ragged(1, 255, 17, 17), peak);
            equal("ragged single segment clipped at capacity", ragged(1, 4096, 1, 1),
                  ragged(1, 2048, 1, 1));
            equal("ragged interval excludes totals smaller than its segment count",
                  ragged(1, 832, 800, 800), ragged(800, 832, 800, 800));

            // Verify the query above the grid limit without allocating a multi-GiB fixture.
            constexpr int chunk    = 65535 * 16;
            constexpr int segments = (chunk + 35 + kCapacity - 1) / kCapacity;
            const auto full_chunk  = ragged(chunk, chunk, segments, segments);
            equal("ragged exact full chunk plus tail",
                  ragged(chunk + 17, chunk + 17, segments, segments),
                  std::max(full_chunk, ragged(17, 17, 1, 1)));
            equal("ragged interval crossing a chunk boundary",
                  ragged(chunk - 4, chunk + 35, segments, segments),
                  std::max(ragged(chunk - 4, chunk, segments, segments), ragged(1, 35, 1, 1)));
            return failures;
        },
        {{"format", "q8"}, {"execution", "eager"}});
}

} // namespace

int main(int argc, char** argv) {
    OpSuite suite;
    add_bf16_context_materialize_cases(suite);
    add_small_context_materialize_cases(suite);

    struct Case {
        std::string id;
        int width, batch;
        std::vector<int> counts, slots, positions;
        unsigned seed;
        bool narrow, zero;
    };

    std::vector<Case> cases;
    std::vector<OpCase> catalogue;
    const auto add = [&](std::string label, int width, int batch, std::vector<int> counts,
                         std::vector<int> slots, std::vector<int> positions, unsigned seed,
                         bool narrow = false, bool zero = false) {
        const auto id = "context_materialize/" + label;
        cases.push_back({id, width, batch, std::move(counts), std::move(slots),
                         std::move(positions), seed, narrow, zero});
        const bool graph =
            !narrow && (batch == 8 || (batch == 1 && (width == 1 || width == 8 || width >= 16)));
        catalogue.push_back({id, {{"format", "q8"}, {"execution", graph ? "graph" : "eager"}}});
        if (batch > 8) catalogue.back().tags.emplace_back("suite", "concurrency");
    };
    const std::vector<int> widths{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    for (int width : widths)
        for (int batch = 1; batch <= 8; ++batch) {
            if (batch != 1 && batch != 8 && width != 1 && width != 3 && width != 8 && width != 16)
                continue;
            std::vector<int> counts(batch), slots(batch), positions(width * batch, -12345);
            for (int b = 0; b < batch; ++b) {
                counts[b] = b == batch - 1 || b % 3 == 2 ? width
                            : b % 3 == 1                 ? std::max(1, width / 2)
                                                         : 0;
                slots[b]  = counts[b] ? (b * 3 + 2) % 8 : -1;
                for (int i = 0; i < counts[b]; ++i) positions[b * width + i] = 2046 + b * 4096 + i;
            }
            add("W=" + std::to_string(width) + " B=" + std::to_string(batch), width, batch, counts,
                slots, positions, 0x701U + width);
        }
    for (int batch : {9, 17, 129}) {
        const int width = batch == 129 ? 1 : 3;
        std::vector<int> counts(batch, 0), slots(batch, -1), positions(width * batch, -1);
        counts.front()    = 1;
        counts.back()     = width;
        slots.front()     = 7;
        slots.back()      = 2;
        positions.front() = 2047;
        for (int i = 0; i < width; ++i) positions[(batch - 1) * width + i] = 262142 + i;
        add("padded B=" + std::to_string(batch), width, batch, counts, slots, positions, 0x706U);
    }
    const auto add_narrow = [&](int width, int count) {
        std::vector<int> positions(width * 8, -1), counts(8, count), slots(8, -1);
        for (int b = 0; b < 8; ++b) {
            if (count) slots[b] = 7 - b;
            for (int i = 0; i < count; ++i) positions[b * width + i] = 262140 + b * 4096 + i;
        }
        add("narrow W=" + std::to_string(width) + " count=" + std::to_string(count), width, 8,
            counts, slots, positions, 0x704U, true);
    };
    for (int width : {1, 8, 16})
        for (int count : std::set{0, 1, std::max(1, width / 2)}) add_narrow(width, count);
    add_narrow(6, 3);
    for (int width : {17, 23, 24, 25, 31, 32,  33,  63,  64,  65,  79,
                      80, 81, 95, 96, 97, 128, 129, 255, 256, 257, 2048}) {
        std::vector<int> positions(width);
        for (int i = 0; i < width; ++i) positions[i] = 262140 + i;
        add("prefill W=" + std::to_string(width), width, 1, {width}, {7}, positions, 0x702U);
    }
    for (int count : {0, 1, 96, 128, 257}) {
        std::vector<int> positions(2048, -1);
        for (int i = 0; i < count; ++i) positions[i] = 262140 + i;
        add("wide narrow count=" + std::to_string(count), 2048, 1, {count}, {count ? 3 : -1},
            positions, 0x705U, true);
    }
    add("zero projection", 3, 3, {0, 1, 3}, {-1, 7, 2},
        {-1, -1, -1, 2047, -1, -1, 262142, 262143, 262144}, 0, true, true);
    suite.add(std::move(catalogue), [cases = std::move(cases)](auto selected) {
        Fixture fixture;
        int failures = 0;
        for (auto i : selected) {
            const auto& c = cases[i];
            fixture.reset_cache();
            failures += run_case(fixture, c.id, c.width, c.batch, c.counts, c.slots, c.positions,
                                 c.seed, c.narrow, c.zero);
        }
        for (const auto& layer : fixture.storage) {
            failures += verify_exact(
                "QKV parent readonly",
                from_device<std::uint8_t>(layer.parent_device, layer.parent_host.size()),
                layer.parent_host);
            failures +=
                verify_exact("norm readonly", from_device_bf16(layer.norm_device, kHeadDim),
                             std::vector<double>(layer.norm_host.begin(), layer.norm_host.end()));
        }
        return failures;
    });
    suite.add(
        "context_materialize/capacity",
        [] {
            Fixture fixture;
            int failures = 0;
            for (int batch = 1; batch <= 8; ++batch) {
                const int last   = batch == 1 ? 2048 : 16;
                std::size_t peak = 0;
                int witness      = 1;
                for (int width = 1; width <= last; ++width) {
                    const auto capacity = ops::context_kv_materialize_workspace_capacity_bytes(
                        kProfile, batch, width, width);
                    if (capacity > peak) {
                        peak    = capacity;
                        witness = width;
                    }
                }
                const auto interval =
                    ops::context_kv_materialize_workspace_capacity_bytes(kProfile, batch, 1, last);
                if (peak != interval) {
                    std::cerr << "workspace interval peak mismatch B=" << batch << '\n';
                    ++failures;
                }
                std::vector<int> counts(batch, witness), slots(batch), positions(witness * batch);
                for (int b = 0; b < batch; ++b) {
                    slots[b] = b;
                    for (int i = 0; i < witness; ++i)
                        positions[b * witness + i] = 262140 + b * 4096 + i;
                }
                fixture.reset_cache();
                failures +=
                    run_case(fixture, "capacity witness B=" + std::to_string(batch), witness, batch,
                             counts, slots, positions, 0x702U, false, false, interval);
            }
            return failures;
        },
        {{"format", "q8"}, {"execution", "graph"}});
    suite.add("context_materialize/ragged/all_regimes",
              [] {
                  Fixture fixture;
                  int failures = 0;
                  failures += run_ragged_case(fixture, "ragged grouped16", {1, 3, 5, 2}, true);
                  failures += run_ragged_case(fixture, "ragged grouped24", {3, 7, 11}, false);
                  failures += run_ragged_case(fixture, "ragged mma64x32", {1, 13, 29, 7}, true);
                  failures += run_ragged_case(fixture, "ragged mma128x64", {17, 65, 31, 19}, true);
                  failures += run_ragged_case(fixture, "ragged wide324", {65, 129, 97, 33}, false);
                  failures += run_ragged_case(fixture, "ragged over2048", {1025, 1025, 17}, false);
                  const auto envelope =
                      ops::context_kv_materialize_workspace_capacity_bytes(kProfile, 1, 4096, 1, 8);
                  for (int t : {1, 16, 24, 32, 64, 80, 96, 128, 256, 257, 2048, 4096}) {
                      if (ops::context_kv_materialize_workspace_capacity_bytes(kProfile, t, t, 1,
                                                                               8) > envelope)
                          ++failures;
                  }
                  return failures;
              },
              {{"format", "q8"}, {"execution", "graph"}});
    return suite.main(argc, argv);
}
