#pragma once

#include "core/layout.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {

enum class ReplayAlphaLayout : std::uint8_t {
    PerHead,       // GDN: FP32 [value_heads, width, outer]
    PerKeyChannel, // KDA: FP32 [key_dim, value_heads, width, outer]
};

struct LinearReplayRecordSpec {
    std::int32_t layers          = 0;
    std::int32_t record_capacity = 0;
    std::int32_t width           = 0;
    std::int32_t conv_channels   = 0;
    std::int32_t qk_heads        = 0;
    std::int32_t value_heads     = 0;
    std::int32_t key_dim         = 0;
    std::int32_t value_dim       = 0;
};

namespace detail {
struct LinearReplayRecordAccess;
}

template <ReplayAlphaLayout Alpha>
class LinearReplayRecordLayout;

template <ReplayAlphaLayout Alpha>
[[nodiscard]] LinearReplayRecordLayout<Alpha>
plan_linear_replay_records(LayoutBuilder& builder, const LinearReplayRecordSpec& spec);

template <ReplayAlphaLayout Alpha>
class LinearReplayRecordLayout {
public:
    LinearReplayRecordSpec spec;
    TensorRegion conv;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
    // Compact rows within each existing plane. Plane bases and record capacity are preserved.
    [[nodiscard]] LinearReplayRecordLayout with_width(std::int32_t width) const;

private:
    TensorRegion key_, delta_, alpha_;

    friend struct detail::LinearReplayRecordAccess;
    friend LinearReplayRecordLayout plan_linear_replay_records<Alpha>(
        LayoutBuilder&, const LinearReplayRecordSpec&);
};

template <ReplayAlphaLayout Alpha>
class LinearReplayRecords;

template <ReplayAlphaLayout Alpha>
class LinearRecurrenceRecordView {
    // Raw represented BF16 keys, FP32 solved corrections, and FP32 decay tensors.
    Tensor key_, delta_, alpha_;

    LinearRecurrenceRecordView(Tensor key, Tensor delta, Tensor alpha)
        : key_(key), delta_(delta), alpha_(alpha) {}

    friend class LinearReplayRecords<Alpha>;
    friend struct detail::LinearReplayRecordAccess;
};

template <ReplayAlphaLayout Alpha>
struct LinearReplayRecordLayer {
    Tensor conv; // BF16 [conv_channels, width, rows]
    LinearRecurrenceRecordView<Alpha> recurrence;
};

/**
 * Bound non-owning all-layer ReplaySSM transition records.
 *
 * Layer and physical record row share the outer index `layer * record_capacity + row` in every
 * plane. The object owns no allocation and stores no active-row or valid-prefix metadata.
 */
template <ReplayAlphaLayout Alpha>
class LinearReplayRecords {
public:
    Tensor conv;
    LinearReplayRecordSpec spec;

    LinearReplayRecords() = default;
    LinearReplayRecords(MemorySpan backing, const LinearReplayRecordLayout<Alpha>& layout);

    [[nodiscard]] LinearReplayRecordLayer<Alpha> layer(std::int32_t layer,
                                                       std::int32_t rows) const;

private:
    LinearRecurrenceRecordView<Alpha> recurrence_{{}, {}, {}};

    friend struct detail::LinearReplayRecordAccess;
};

namespace detail {

// The record producer, fold consumer and layout checks share the private payload.
struct LinearReplayRecordAccess {
    template <class Plane>
    struct Planes {
        const Plane& key;
        const Plane& delta;
        const Plane& alpha;
    };

    template <ReplayAlphaLayout Alpha>
    static Planes<TensorRegion> planes(const LinearReplayRecordLayout<Alpha>& layout) {
        return {layout.key_, layout.delta_, layout.alpha_};
    }

    template <ReplayAlphaLayout Alpha>
    static Planes<Tensor> planes(const LinearRecurrenceRecordView<Alpha>& view) {
        return {view.key_, view.delta_, view.alpha_};
    }

    template <ReplayAlphaLayout Alpha>
    static Planes<Tensor> planes(const LinearReplayRecords<Alpha>& records) {
        return planes(records.recurrence_);
    }
};

} // namespace detail

using GdnReplayRecordSpec     = LinearReplayRecordSpec;
using GdnReplayRecordLayout   = LinearReplayRecordLayout<ReplayAlphaLayout::PerHead>;
using GdnRecurrenceRecordView = LinearRecurrenceRecordView<ReplayAlphaLayout::PerHead>;
using GdnReplayRecordLayer    = LinearReplayRecordLayer<ReplayAlphaLayout::PerHead>;
using GdnReplayRecords        = LinearReplayRecords<ReplayAlphaLayout::PerHead>;

[[nodiscard]] inline GdnReplayRecordLayout
plan_gdn_replay_records(LayoutBuilder& builder, const GdnReplayRecordSpec& spec) {
    return plan_linear_replay_records<ReplayAlphaLayout::PerHead>(builder, spec);
}

using KdaReplayRecordSpec     = LinearReplayRecordSpec;
using KdaReplayRecordLayout   = LinearReplayRecordLayout<ReplayAlphaLayout::PerKeyChannel>;
using KdaRecurrenceRecordView = LinearRecurrenceRecordView<ReplayAlphaLayout::PerKeyChannel>;
using KdaReplayRecordLayer    = LinearReplayRecordLayer<ReplayAlphaLayout::PerKeyChannel>;
using KdaReplayRecords        = LinearReplayRecords<ReplayAlphaLayout::PerKeyChannel>;

[[nodiscard]] inline KdaReplayRecordLayout
plan_kda_replay_records(LayoutBuilder& builder, const KdaReplayRecordSpec& spec) {
    return plan_linear_replay_records<ReplayAlphaLayout::PerKeyChannel>(builder, spec);
}

extern template class LinearReplayRecordLayout<ReplayAlphaLayout::PerHead>;
extern template class LinearReplayRecordLayout<ReplayAlphaLayout::PerKeyChannel>;
extern template class LinearReplayRecords<ReplayAlphaLayout::PerHead>;
extern template class LinearReplayRecords<ReplayAlphaLayout::PerKeyChannel>;
extern template LinearReplayRecordLayout<ReplayAlphaLayout::PerHead>
plan_linear_replay_records<ReplayAlphaLayout::PerHead>(LayoutBuilder&,
                                                       const LinearReplayRecordSpec&);
extern template LinearReplayRecordLayout<ReplayAlphaLayout::PerKeyChannel>
plan_linear_replay_records<ReplayAlphaLayout::PerKeyChannel>(LayoutBuilder&,
                                                             const LinearReplayRecordSpec&);

} // namespace ninfer
