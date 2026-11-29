#include "core/linear_replay_records.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

constexpr std::size_t kRecordAlignment = 256;

template <ReplayAlphaLayout Alpha>
constexpr const char* kReplayTag =
    Alpha == ReplayAlphaLayout::PerHead ? "GDN replay" : "KDA replay";

void require_positive(std::int32_t value, const char* tag, const char* label) {
    if (value <= 0) {
        throw std::invalid_argument(std::string(tag) + ' ' + label + " must be positive");
    }
}

std::int32_t checked_outer_extent(const LinearReplayRecordSpec& spec, const char* tag) {
    const auto layers   = static_cast<std::int64_t>(spec.layers);
    const auto capacity = static_cast<std::int64_t>(spec.record_capacity);
    if (layers > std::numeric_limits<std::int32_t>::max() / capacity) {
        throw std::overflow_error(std::string(tag) + " layer/row extent exceeds int32");
    }
    return static_cast<std::int32_t>(layers * capacity);
}

void validate_spec(const LinearReplayRecordSpec& spec, const char* tag) {
    require_positive(spec.layers, tag, "layer count");
    require_positive(spec.record_capacity, tag, "record capacity");
    require_positive(spec.width, tag, "width");
    require_positive(spec.conv_channels, tag, "convolution channel count");
    require_positive(spec.qk_heads, tag, "Q/K head count");
    require_positive(spec.value_heads, tag, "value head count");
    require_positive(spec.key_dim, tag, "key dimension");
    require_positive(spec.value_dim, tag, "value dimension");
    if (spec.value_heads % spec.qk_heads != 0) {
        throw std::invalid_argument(std::string(tag) + " value heads must be grouped by Q/K heads");
    }
    (void)checked_outer_extent(spec, tag);
}

void require_region(const TensorRegion& region, DType dtype,
                    const std::array<std::int32_t, 4>& shape, const char* tag, const char* label) {
    if (region.dtype != dtype || region.shape != shape ||
        region.region.alignment != kRecordAlignment ||
        region.region.offset % kRecordAlignment != 0) {
        throw std::logic_error(std::string(tag) + ' ' + label + " layout does not match its spec");
    }
    const auto expected = Tensor::metadata(dtype, {shape[0], shape[1], shape[2], shape[3]});
    if (region.region.bytes != expected.bytes()) {
        throw std::logic_error(std::string(tag) + ' ' + label +
                               " layout has an inconsistent byte size");
    }
}

void require_disjoint(const TensorRegion& a, const TensorRegion& b, const char* tag) {
    const std::size_t a_begin = a.region.offset;
    const std::size_t b_begin = b.region.offset;
    if (a.region.bytes > std::numeric_limits<std::size_t>::max() - a_begin ||
        b.region.bytes > std::numeric_limits<std::size_t>::max() - b_begin) {
        throw std::overflow_error(std::string(tag) + " region end overflows size_t");
    }
    const std::size_t a_end = a_begin + a.region.bytes;
    const std::size_t b_end = b_begin + b.region.bytes;
    if (a_begin < b_end && b_begin < a_end) {
        throw std::logic_error(std::string(tag) + " record planes overlap");
    }
}

template <ReplayAlphaLayout Alpha>
void validate_layout(const LinearReplayRecordLayout<Alpha>& layout) {
    constexpr const char* tag = kReplayTag<Alpha>;
    validate_spec(layout.spec, tag);
    const auto [key, delta, alpha] = detail::LinearReplayRecordAccess::planes(layout);
    const std::int32_t outer       = checked_outer_extent(layout.spec, tag);
    require_region(layout.conv, DType::BF16,
                   {layout.spec.conv_channels, layout.spec.width, outer, 1}, tag, "conv");
    require_region(key, DType::BF16,
                   {layout.spec.key_dim, layout.spec.qk_heads, layout.spec.width, outer}, tag,
                   "key");
    require_region(delta, DType::FP32,
                   {layout.spec.value_dim, layout.spec.value_heads, layout.spec.width, outer}, tag,
                   "delta");
    if constexpr (Alpha == ReplayAlphaLayout::PerHead) {
        require_region(alpha, DType::FP32, {layout.spec.value_heads, layout.spec.width, outer, 1},
                       tag, "alpha");
    } else {
        require_region(alpha, DType::FP32,
                       {layout.spec.key_dim, layout.spec.value_heads, layout.spec.width, outer},
                       tag, "alpha");
    }

    const TensorRegion* regions[] = {&layout.conv, &key, &delta, &alpha};
    for (std::size_t i = 0; i < std::size(regions); ++i) {
        for (std::size_t j = 0; j < i; ++j) { require_disjoint(*regions[i], *regions[j], tag); }
    }
}

} // namespace

template <ReplayAlphaLayout Alpha>
LinearReplayRecordLayout<Alpha> plan_linear_replay_records(LayoutBuilder& builder,
                                                           const LinearReplayRecordSpec& spec) {
    constexpr const char* tag = kReplayTag<Alpha>;
    validate_spec(spec, tag);
    const std::int32_t outer = checked_outer_extent(spec, tag);

    LinearReplayRecordLayout<Alpha> layout;
    layout.spec = spec;
    layout.conv = builder.add_tensor(DType::BF16, {spec.conv_channels, spec.width, outer},
                                     kRecordAlignment,
                                     Alpha == ReplayAlphaLayout::PerHead
                                         ? "GDN replay conv records"
                                         : "KDA replay conv records");
    layout.key_ = builder.add_tensor(DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, outer},
                                     kRecordAlignment,
                                     Alpha == ReplayAlphaLayout::PerHead
                                         ? "GDN replay key records"
                                         : "KDA replay key records");
    layout.delta_ =
        builder.add_tensor(DType::FP32, {spec.value_dim, spec.value_heads, spec.width, outer},
                           kRecordAlignment,
                           Alpha == ReplayAlphaLayout::PerHead ? "GDN replay delta records"
                                                               : "KDA replay delta records");
    if constexpr (Alpha == ReplayAlphaLayout::PerHead) {
        layout.alpha_ = builder.add_tensor(DType::FP32, {spec.value_heads, spec.width, outer},
                                           kRecordAlignment, "GDN replay alpha records");
    } else {
        layout.alpha_ =
            builder.add_tensor(DType::FP32, {spec.key_dim, spec.value_heads, spec.width, outer},
                               kRecordAlignment, "KDA replay alpha records");
    }
    return layout;
}

template <ReplayAlphaLayout Alpha>
std::size_t LinearReplayRecordLayout<Alpha>::payload_bytes() const noexcept {
    return conv.region.bytes + key_.region.bytes + delta_.region.bytes + alpha_.region.bytes;
}

template <ReplayAlphaLayout Alpha>
LinearReplayRecordLayout<Alpha>
LinearReplayRecordLayout<Alpha>::with_width(std::int32_t width) const {
    validate_layout(*this);
    if (width < 1 || width > spec.width)
        throw std::invalid_argument(std::string(kReplayTag<Alpha>) +
                                    ": requested width exceeds record layout");
    auto narrowed  = spec;
    narrowed.width = width;
    LayoutBuilder builder;
    auto result                 = plan_linear_replay_records<Alpha>(builder, narrowed);
    result.conv.region.offset   = conv.region.offset;
    result.key_.region.offset   = key_.region.offset;
    result.delta_.region.offset = delta_.region.offset;
    result.alpha_.region.offset = alpha_.region.offset;
    return result;
}

template <ReplayAlphaLayout Alpha>
LinearReplayRecords<Alpha>::LinearReplayRecords(MemorySpan backing,
                                                const LinearReplayRecordLayout<Alpha>& layout)
    : spec(layout.spec) {
    validate_layout(layout);
    const auto [key, delta, alpha] = detail::LinearReplayRecordAccess::planes(layout);
    conv                           = layout.conv.bind(backing);
    recurrence_                    = {key.bind(backing), delta.bind(backing), alpha.bind(backing)};
}

template <ReplayAlphaLayout Alpha>
LinearReplayRecordLayer<Alpha> LinearReplayRecords<Alpha>::layer(std::int32_t layer_index,
                                                                 std::int32_t rows) const {
    constexpr const char* tag = kReplayTag<Alpha>;
    validate_spec(spec, tag);
    if (layer_index < 0 || layer_index >= spec.layers) {
        throw std::out_of_range(std::string(tag) + " layer index out of range");
    }
    if (rows <= 0 || rows > spec.record_capacity) {
        throw std::out_of_range(std::string(tag) + " active row count out of range");
    }
    const std::int32_t outer_begin = layer_index * spec.record_capacity;
    constexpr int alpha_outer_axis = Alpha == ReplayAlphaLayout::PerHead ? 2 : 3;
    return LinearReplayRecordLayer<Alpha>{
        .conv       = conv.slice(2, outer_begin, rows).view({spec.conv_channels, spec.width, rows}),
        .recurrence = {recurrence_.key_.slice(3, outer_begin, rows),
                       recurrence_.delta_.slice(3, outer_begin, rows),
                       recurrence_.alpha_.slice(alpha_outer_axis, outer_begin, rows)},
    };
}

template class LinearReplayRecordLayout<ReplayAlphaLayout::PerHead>;
template class LinearReplayRecordLayout<ReplayAlphaLayout::PerKeyChannel>;
template class LinearReplayRecords<ReplayAlphaLayout::PerHead>;
template class LinearReplayRecords<ReplayAlphaLayout::PerKeyChannel>;
template LinearReplayRecordLayout<ReplayAlphaLayout::PerHead>
plan_linear_replay_records<ReplayAlphaLayout::PerHead>(LayoutBuilder&,
                                                       const LinearReplayRecordSpec&);
template LinearReplayRecordLayout<ReplayAlphaLayout::PerKeyChannel>
plan_linear_replay_records<ReplayAlphaLayout::PerKeyChannel>(LayoutBuilder&,
                                                             const LinearReplayRecordSpec&);

} // namespace ninfer
