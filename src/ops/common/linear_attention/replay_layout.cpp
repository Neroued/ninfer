#include "ninfer/ops/linear_attention/types.h"
#include "ops/common/linear_attention/operands.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

namespace {

void validate_replay_spec(const LinearReplayRecordSpec& spec, const char* op_name) {
    if (spec.kind != LinearReplayKind::Gdn && spec.kind != LinearReplayKind::Kda) {
        throw std::invalid_argument(std::string(op_name) + ": unknown replay record kind");
    }
    if (spec.layers <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": layers must be positive");
    }
    if (spec.record_capacity <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": record_capacity must be positive");
    }
    if (spec.width <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": width must be positive");
    }
    if (spec.conv_channels < 0) {
        throw std::invalid_argument(std::string(op_name) + ": conv_channels must be nonnegative");
    }
    common::check_linear_geometry(spec.geometry, op_name);
    const std::int64_t total_rows =
        static_cast<std::int64_t>(spec.layers) * static_cast<std::int64_t>(spec.record_capacity);
    if (total_rows > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": layers * record_capacity overflows int32");
    }
    if (total_rows * spec.width > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": layers * record_capacity * width overflows int32");
    }
}

TensorRegion compact_width(const TensorRegion& base, std::int32_t new_width,
                           int width_dim) {
    if (base.region.bytes == 0) { return {}; }
    TensorRegion out = base;
    out.shape[static_cast<std::size_t>(width_dim)] = new_width;
    const auto elem_bytes                          = dtype_size(out.dtype);
    std::size_t total                              = elem_bytes;
    for (int d = 0; d < 4; ++d) {
        total *= static_cast<std::size_t>(out.shape[static_cast<std::size_t>(d)]);
    }
    out.region.bytes = total;
    return out;
}

} // namespace

LinearReplayRecordLayout LinearReplayRecordLayout::with_width(std::int32_t new_width) const {
    if (new_width <= 0 || new_width > spec.width) {
        throw std::invalid_argument(
            "LinearReplayRecordLayout::with_width: new_width must be in [1, spec.width]");
    }
    LinearReplayRecordLayout out = *this;
    out.spec.width               = new_width;
    if (spec.conv_channels > 0) {
        out.conv = compact_width(conv, new_width, 1);
    }
    out.key_   = compact_width(key_, new_width, 2);
    out.delta_ = compact_width(delta_, new_width, 2);
    out.alpha_ = compact_width(alpha_, new_width, spec.kind == LinearReplayKind::Gdn ? 1 : 2);
    return out;
}

LinearReplayRecordLayout plan_linear_replay_records(const LinearReplayRecordSpec& spec) {
    validate_replay_spec(spec, "plan_linear_replay_records");
    const auto total_rows =
        static_cast<std::int32_t>(static_cast<std::int64_t>(spec.layers) * spec.record_capacity);

    LayoutBuilder builder;
    LinearReplayRecordLayout layout{};
    layout.spec = spec;

    if (spec.conv_channels > 0) {
        layout.conv = builder.add_tensor(DType::BF16, {spec.conv_channels, spec.width, total_rows},
                                         256, "linear_replay.conv");
    }
    layout.key_ = builder.add_tensor(
        DType::BF16, {spec.geometry.key_dim, spec.geometry.qk_heads, spec.width, total_rows}, 256,
        "linear_replay.key");
    layout.delta_ = builder.add_tensor(
        DType::FP32, {spec.geometry.value_dim, spec.geometry.value_heads, spec.width, total_rows},
        256, "linear_replay.delta");
    if (spec.kind == LinearReplayKind::Gdn) {
        layout.alpha_ = builder.add_tensor(
            DType::FP32, {spec.geometry.value_heads, spec.width, total_rows}, 256,
            "linear_replay.alpha_gdn");
    } else {
        layout.alpha_ = builder.add_tensor(
            DType::FP32,
            {spec.geometry.key_dim, spec.geometry.value_heads, spec.width, total_rows}, 256,
            "linear_replay.alpha_kda");
    }
    layout.total_bytes = builder.finish(256, "LinearReplayRecordLayout");
    return layout;
}

LinearReplayRecordView bind_linear_replay_records(MemorySpan backing,
                                                  const LinearReplayRecordLayout& layout) {
    validate_replay_spec(layout.spec, "bind_linear_replay_records");
    if (backing.data == nullptr || backing.bytes < layout.total_bytes) {
        throw std::invalid_argument(
            "bind_linear_replay_records: backing span is null or smaller than layout.total_bytes");
    }
    if ((reinterpret_cast<std::uintptr_t>(backing.data) & 255U) != 0U) {
        throw std::invalid_argument("bind_linear_replay_records: backing must be 256-byte aligned");
    }
    LinearReplayRecordView view{};
    view.spec = layout.spec;
    if (layout.spec.conv_channels > 0) { view.conv = layout.conv.bind(backing); }
    const auto planes = common::LinearReplayRecordAccess::planes(layout);
    view.recurrence_  = common::LinearReplayRecordAccess::make_view(
        layout.spec.kind, layout.spec.normalize_qk, planes.key.bind(backing),
        planes.delta.bind(backing), planes.alpha.bind(backing));
    return view;
}

LinearReplayLayerView LinearReplayRecordView::layer(std::int32_t layer_idx,
                                                    std::int32_t active_rows) const {
    if (layer_idx < 0 || layer_idx >= spec.layers) {
        throw std::invalid_argument("LinearReplayRecordView::layer: layer_idx out of range");
    }
    if (active_rows <= 0 || active_rows > spec.record_capacity) {
        throw std::invalid_argument(
            "LinearReplayRecordView::layer: active_rows must be in [1, record_capacity]");
    }
    const std::int32_t row_begin = layer_idx * spec.record_capacity;
    LinearReplayLayerView out{};
    if (spec.conv_channels > 0) { out.conv = conv.slice(2, row_begin, active_rows); }
    const auto planes = common::LinearReplayRecordAccess::planes(recurrence_);
    Tensor key_l      = planes.key.slice(3, row_begin, active_rows);
    Tensor delta_l    = planes.delta.slice(3, row_begin, active_rows);
    Tensor alpha_l    = spec.kind == LinearReplayKind::Gdn
                            ? planes.alpha.slice(2, row_begin, active_rows)
                            : planes.alpha.slice(3, row_begin, active_rows);
    out.recurrence    = common::LinearReplayRecordAccess::make_view(
        spec.kind, spec.normalize_qk, key_l, delta_l, alpha_l);
    return out;
}

} // namespace ninfer::ops
