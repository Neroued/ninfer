#pragma once

namespace ninfer::ops::detail::hc::mix::fp8 {
enum class DownSchedule {
    SplitVector,
    Vector,
    A16Mma,
    A16Split,
    A8Segmented,
    A8Thin,
    A8Medium,
    A8Wide,
    A8Bulk,
    A8Prefill
};

enum class UpSchedule { Thin, Medium, WideRows, WideTokens };
enum class UpEncoding { None, Row, Group, FusedRow };

struct Plan {
    DownSchedule down;
    UpEncoding up_encoding;
    UpSchedule up;

    constexpr bool down_a8() const { return down >= DownSchedule::A8Segmented; }

    constexpr bool up_a8() const { return up_encoding != UpEncoding::None; }

    constexpr bool grouped_up() const { return up_encoding == UpEncoding::Group; }

    constexpr bool fused_row() const { return up_encoding == UpEncoding::FusedRow; }
};
} // namespace ninfer::ops::detail::hc::mix::fp8
