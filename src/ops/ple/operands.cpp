#include "ops/ple/operands.h"
#include "ops/common/host/operands.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::ple {
namespace {

void require(bool condition, const char* label) {
    if (!condition) throw std::invalid_argument(std::string("PLE: invalid ") + label);
}

void contiguous(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                std::size_t alignment, const char* label, Device device) {
    common::operand::device(t.device, device, "PLE", label);
    const auto expected = Tensor::metadata(dtype, shape);
    require(t.dtype == dtype && t.is_contiguous() && common::operand::aligned(t.data, alignment),
            label);
    for (int d = 0; d < 4; ++d) require(t.ne[d] == expected.ne[d], label);
}

using common::operand::Range;

// A column is contiguous. The two outer axes can be padded or interleaved.
struct Columns {
    Range bounds;
    std::uint64_t width, small_count, small_stride, large_count, large_stride;
};

Columns columns(const Tensor& t, int count, int outer, const char* label, Device device,
                int features) {
    common::operand::device(t.device, device, "PLE", label);
    require(count > 0 && outer > 0 && t.dtype == DType::BF16 && t.ne[0] == features &&
                t.ne[1] == count && t.ne[2] == outer && t.ne[3] == 1 && t.nb[0] == 2 &&
                common::operand::aligned(t.data, 2),
            label);
    const std::uint64_t width = features * 2;
    std::uint64_t bytes       = width;
    for (int d = 1; d <= 2; ++d) {
        if (t.ne[d] == 1) continue;
        require(t.nb[d] >= static_cast<std::int64_t>(width) && t.nb[d] % 2 == 0, label);
        const auto step = static_cast<std::uint64_t>(t.nb[d]);
        const auto n    = static_cast<std::uint64_t>(t.ne[d] - 1);
        require(step <= (std::numeric_limits<std::int64_t>::max() - bytes) / n, label);
        bytes += step * n;
    }
    const int small = count <= outer ? 1 : 2, large = 3 - small;
    Columns result{common::operand::range(t.data, bytes, "PLE"),
                   width,
                   static_cast<std::uint64_t>(t.ne[small]),
                   t.ne[small] == 1 ? width : static_cast<std::uint64_t>(t.nb[small]),
                   static_cast<std::uint64_t>(t.ne[large]),
                   t.ne[large] == 1 ? width : static_cast<std::uint64_t>(t.nb[large])};
    if (result.large_stride >= (result.small_count - 1) * result.small_stride + width ||
        result.small_stride >= (result.large_count - 1) * result.large_stride + width)
        return result;
    // Columns from different small-axis positions must not overlap any column of
    // the other progression. Only the two nearest large-axis offsets can overlap.
    for (std::uint64_t delta = 1; delta < result.small_count; ++delta) {
        const auto distance = delta * result.small_stride;
        const auto q        = distance / result.large_stride;
        if (q < result.large_count) require(distance - q * result.large_stride >= width, label);
        if (q + 1 < result.large_count)
            require((q + 1) * result.large_stride - distance >= width, label);
    }
    return result;
}

bool overlaps_columns(Range a, const Columns& b) {
    if (!common::operand::overlaps(a, b.bounds)) return false;
    const auto width = b.width;
    for (std::uint64_t i = 0; i < b.small_count; ++i) {
        const auto first = b.bounds.begin + i * b.small_stride;
        if (a.end <= first) continue;
        const auto j = a.begin < first + width ? 0 : (a.begin - first - width) / b.large_stride + 1;
        if (j < b.large_count && first + j * b.large_stride < a.end) return true;
    }
    return false;
}

Columns ragged_columns(const Tensor& records, int tokens, Device device, int channels) {
    require(records.nb[1] >= channels * 2 && records.nb[1] % 2 == 0, "record column stride");
    return columns(records, tokens, 1, "records", device, channels);
}

void metadata(const Tensor& t, int batch, const char* label, Device device) {
    contiguous(t, DType::I32, {batch}, 4, label, device);
}

void validate_batch_extent(int batch) { require(batch >= 1, "batch extent"); }

void validate_features(int features) {
    require(features == kFeatures128 || features == kFeatures160, "stream width");
}

void validate_history(const ConstStateFieldView& state, int rows, Device device, int channels) {
    require(state.field.layers == 1, "history layer");
    common::operand::state_field(state, DType::BF16, {channels, kHistory}, 2, "PLE", "history",
                                 device);
    common::operand::shape(state.records.byte_offsets, {rows, 1, 1, 1}, "PLE",
                           "state byte offsets");
}

std::pair<Columns, Columns> gate_inputs(const PleProjectionView& projected, const Tensor& residual,
                                        const PleGateParameters& parameters,
                                        const PleBatchView& batch, CudaExecutionView execution) {
    const int tokens = residual.ne[2], rows = residual.ne[3];
    const int features = residual.ne[0];
    validate_features(features);
    const int channels = features * kStreams;
    validate_batch_extent(rows);
    require(tokens > 0, "token extent");
    contiguous(residual, DType::BF16, {features, kStreams, tokens, rows}, 16, "activation",
               execution.device());
    for (const Tensor* t : {&parameters.norm_key, &parameters.norm_query, &parameters.norm_conv})
        contiguous(*t, DType::BF16, {features, kStreams}, 2, "norm weight", execution.device());
    require(std::isfinite(parameters.rms_epsilon) && parameters.rms_epsilon > 0, "norm epsilon");
    metadata(batch.valid_columns, rows, "valid columns", execution.device());

    auto key = projected.key;
    require(key.ne[0] == features && key.ne[1] == kStreams && key.ne[2] == tokens &&
                key.ne[3] == rows && key.nb[1] == features * 2,
            "key shape/stream stride");
    key.ne[0]       = channels;
    key.ne[1]       = tokens;
    key.ne[2]       = rows;
    key.ne[3]       = 1;
    key.nb[1]       = projected.key.nb[2];
    key.nb[2]       = projected.key.nb[3];
    const auto keys = columns(key, tokens, rows, "key", execution.device(), channels);
    const auto values =
        columns(projected.value, tokens, rows, "value", execution.device(), features);
    return {keys, values};
}
} // namespace

void validate_gate(const PleProjectionView& projected, const Tensor& residual,
                   const PleGateParameters& parameters, const PleBatchView& batch,
                   const PleConvRecordWindowView& records, const Tensor& gated,
                   CudaExecutionView execution) {
    const int rows = residual.ne[3], channels = residual.ne[0] * kStreams;
    const auto [keys, values] = gate_inputs(projected, residual, parameters, batch, execution);
    contiguous(gated, DType::BF16, {residual.ne[0], kStreams, residual.ne[2], rows}, 16, "gated",
               execution.device());
    metadata(records.offsets, rows, "record offsets", execution.device());
    const auto record = columns(records.values, records.values.ne[1], rows, "records",
                                execution.device(), channels);
    const auto out    = common::operand::range(gated.data, gated.bytes(), "PLE");
    for (const Tensor* input : {&residual, &parameters.norm_key, &parameters.norm_query,
                                &parameters.norm_conv, &batch.valid_columns, &records.offsets})
        require(!common::operand::overlaps(out, common::operand::range(*input, "PLE")),
                "gate output/input overlap");
    require(!overlaps_columns(out, keys) && !overlaps_columns(out, values) &&
                !overlaps_columns(out, record),
            "gate output/projection or record overlap");
    // Record writes depend on Device offsets/counts. Their disjointness from inputs is a
    // caller promise; unrelated columns and gaps may share an allocation with another view.
}

void validate_gate_conv(const PleProjectionView& projected, const Tensor& residual,
                        const PleGateParameters& parameters, const Tensor& kernel,
                        const PleBatchView& batch, const ConstPleConvStateView& before,
                        const PleConvRecordWindowView* records, const PleConvStateUpdate* state,
                        const Tensor& updated, const PleConvNormOutput* norm,
                        CudaExecutionView execution) {
    const auto dev            = execution.device();
    const auto [keys, values] = gate_inputs(projected, residual, parameters, batch, execution);
    const int h = residual.ne[0], d = h * kStreams, b = residual.ne[3];
    const auto shape = {h, kStreams, residual.ne[2], b};
    contiguous(kernel, DType::BF16, {d, 4}, 2, "convolution kernel", dev);
    contiguous(updated, DType::BF16, shape, 16, "updated residual", dev);
    if (updated.data == residual.data)
        for (int axis = 0; axis < 4; ++axis)
            require(updated.nb[axis] == residual.nb[axis], "in-place residual strides");
    validate_history(before.history, b, dev, d);
    if (state) {
        validate_history(state->after.history, b, dev, d);
        if (state->live_rows.data) metadata(state->live_rows, b, "live rows", dev);
    }
    if (records) metadata(records->offsets, b, "record offsets", dev);
    if (norm) {
        contiguous(norm->weight, DType::BF16, {h, kStreams}, 2, "norm weight", dev);
        contiguous(norm->normalized, DType::BF16, shape, 16, "normalized", dev);
        require(std::isfinite(norm->epsilon) && norm->epsilon > 0, "norm epsilon");
    }
    const auto record =
        records ? columns(records->values, records->values.ne[1], b, "records", dev, d) : Columns{};
    for (const Tensor* output : {&updated, norm ? &norm->normalized : nullptr}) {
        if (!output) continue;
        const auto out = common::operand::range(*output, "PLE");
        require(!overlaps_columns(out, keys) && !overlaps_columns(out, values) &&
                    (!records || !overlaps_columns(out, record)),
                "fused output overlap");
        for (const Tensor* input :
             {&kernel, &parameters.norm_key, &parameters.norm_query, &parameters.norm_conv,
              &batch.valid_columns, &before.history.records.byte_offsets,
              records ? &records->offsets : nullptr,
              state ? &state->after.history.records.byte_offsets : nullptr,
              state && state->live_rows.data ? &state->live_rows : nullptr,
              norm ? &norm->weight : nullptr, output == &updated ? nullptr : &updated,
              output == &updated && updated.data == residual.data ? nullptr : &residual})
            if (input)
                require(!common::operand::overlaps(out, common::operand::range(*input, "PLE")),
                        "fused output/input overlap");
    }
}

void validate_conv(const Tensor& residual, const Tensor& gated, const Tensor& kernel,
                   const PleBatchView& batch, const ConstPleConvStateView& before,
                   const PleConvRecordWindowView& current, const Tensor& updated,
                   const Tensor* norm_weight, float epsilon, const Tensor* normalized,
                   CudaExecutionView execution, const RaggedSequenceView* ragged) {
    const int tokens   = ragged ? ragged->total_tokens() : residual.ne[2];
    const int rows     = ragged ? 1 : residual.ne[3];
    const int features = residual.ne[0];
    validate_features(features);
    const int channels = features * kStreams;
    validate_batch_extent(rows);
    require(tokens > 0, "token extent");
    for (const Tensor* t : {&residual, &gated, &updated})
        contiguous(*t, DType::BF16, {features, kStreams, tokens, rows}, 16, "activation",
                   execution.device());
    if (updated.data == residual.data)
        for (int d = 0; d < 4; ++d)
            require(updated.nb[d] == residual.nb[d], "in-place residual strides");
    contiguous(kernel, DType::BF16, {channels, 4}, 2, "convolution kernel", execution.device());
    validate_history(before.history, ragged ? ragged->num_seqs() : rows, execution.device(),
                     channels);
    if (!ragged) {
        metadata(batch.valid_columns, rows, "valid columns", execution.device());
        metadata(current.offsets, rows, "record offsets", execution.device());
    }
    const auto records = ragged
                             ? ragged_columns(current.values, tokens, execution.device(), channels)
                             : columns(current.values, current.values.ne[1], rows, "records",
                                       execution.device(), channels);
    if (normalized) {
        contiguous(*normalized, DType::BF16, {features, kStreams, tokens, rows}, 16, "normalized",
                   execution.device());
        contiguous(*norm_weight, DType::BF16, {features, kStreams}, 2, "norm weight",
                   execution.device());
        require(std::isfinite(epsilon) && epsilon > 0, "norm epsilon");
    }
    for (const Tensor* output : {&updated, normalized}) {
        if (!output) continue;
        const auto out      = common::operand::range(output->data, output->bytes(), "PLE");
        const auto disjoint = [&](const Tensor& input) {
            require(!common::operand::overlaps(out, common::operand::range(input, "PLE")),
                    "output/input overlap");
        };
        for (const Tensor* input :
             {&residual, &gated, &kernel, &before.history.records.byte_offsets, norm_weight}) {
            if (!input || (output == &updated && input == &residual && output->data == input->data))
                continue;
            disjoint(*input);
        }
        if (ragged) {
            for (const auto* input :
                 {&ragged->cu_seqlens, &ragged->seq_lengths, &ragged->token_to_seq})
                disjoint(*input);
        } else {
            disjoint(batch.valid_columns);
            disjoint(current.offsets);
        }
        require(!overlaps_columns(out, records), "output/record overlap");
        // State fields are selected by Device offsets. Addressed input/output disjointness
        // is a caller promise; unrelated records may share the same arena.
    }
    if (normalized)
        require(!common::operand::overlaps(
                    common::operand::range(updated.data, updated.bytes(), "PLE"),
                    common::operand::range(normalized->data, normalized->bytes(), "PLE")),
                "output overlap");
}

void validate_extract(const ConstPleConvStateView& before, const PleConvRecordReadView& records,
                      const Tensor& accepted, const PleConvStateView& after,
                      const Tensor& live_rows, CudaExecutionView execution) {
    const int channels = records.values.ne[0];
    require(channels % kStreams == 0, "channel count");
    validate_features(channels / kStreams);
    const int batch = accepted.ne[0];
    validate_batch_extent(batch);
    metadata(accepted, batch, "accepted columns", execution.device());
    if (live_rows.data) metadata(live_rows, batch, "live rows", execution.device());
    metadata(records.valid_columns, batch, "record valid columns", execution.device());
    validate_history(before.history, batch, execution.device(), channels);
    validate_history(after.history, batch, execution.device(), channels);
    (void)columns(records.values, records.values.ne[1], batch, "records", execution.device(),
                  channels);
    // Only selected records are read/written. Their cross-row and in-place relationships
    // are Device-index promises; overlapping pool descriptors alone are not an error.
}

void validate_extract(const ConstPleConvStateView& before, const Tensor& records,
                      const RaggedSequenceView& ragged, const PleConvStateView& after,
                      CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "ple_state_extract";
    const auto device        = execution.device();
    const int channels       = records.ne[0];
    require(channels % kStreams == 0, "channel count");
    validate_features(channels / kStreams);
    operand::ragged_sequence(ragged, op, device);
    validate_history(before.history, ragged.num_seqs(), device, channels);
    validate_history(after.history, ragged.num_seqs(), device, channels);
    (void)ragged_columns(records, ragged.total_tokens(), device, channels);
    // The caller guarantees disjointness of the writes selected by Device offsets.
}

} // namespace ninfer::ops::detail::ple
