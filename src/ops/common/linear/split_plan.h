#pragma once

#include "ninfer/ops/linear/linear_split.h"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {

inline constexpr std::int32_t kMaxLinearSplitSegments = 8;

struct LinearSplitSegment {
    void* data               = nullptr;
    std::int32_t dst_ld      = 0; // leading dimension (dst.ne[0])
    std::int32_t row_offset  = 0; // row offset inside dst
    std::int32_t parent_begin = 0; // row start inside parent weight [0, w.n)
    std::int32_t rows        = 0;
};

struct LinearSplitPlan {
    LinearSplitSegment segments[kMaxLinearSplitSegments]{};
    std::int32_t count      = 0;
    std::int32_t total_rows = 0;
};

// Validates SplitOutputSlice span against parent weight rows N, tokens T, and device residency.
[[nodiscard]] inline LinearSplitPlan
validate_split_outputs(std::span<const SplitOutputSlice> outputs, std::int32_t expected_rows,
                       std::int32_t tokens, MemoryKind expected_memory,
                       std::int32_t expected_device, const void* forbid_input_ptr = nullptr) {
    if (outputs.empty()) {
        throw std::invalid_argument("linear_split: outputs must not be empty");
    }
    if (outputs.size() > static_cast<std::size_t>(kMaxLinearSplitSegments)) {
        throw std::invalid_argument("linear_split: too many output segments (max 8)");
    }

    LinearSplitPlan plan{};
    std::int32_t parent_cursor = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& s = outputs[i];
        if (!s.dst.data) {
            throw std::invalid_argument("linear_split: output slice " + std::to_string(i) +
                                        " has null data pointer");
        }
        if (s.dst.dtype != DType::BF16) {
            throw std::invalid_argument("linear_split: output slice " + std::to_string(i) +
                                        " must have BF16 dtype");
        }
        if (s.dst.memory_kind != expected_memory || s.dst.device_id != expected_device) {
            throw std::invalid_argument("linear_split: output slice " + std::to_string(i) +
                                        " device/memory_kind mismatch");
        }
        if (!s.dst.is_contiguous() || s.dst.ne[2] != 1 || s.dst.ne[3] != 1) {
            throw std::invalid_argument("linear_split: output slice " + std::to_string(i) +
                                        " must be contiguous 2D");
        }
        if (s.dst.ne[1] != tokens) {
            throw std::invalid_argument("linear_split: output slice " + std::to_string(i) +
                                        " token dimension mismatch");
        }
        const std::int32_t slice_rows = (s.rows == 0 && s.row_offset == 0) ? s.dst.ne[0] : s.rows;
        if (slice_rows <= 0 || s.row_offset < 0 ||
            static_cast<std::int64_t>(s.row_offset) + slice_rows > s.dst.ne[0]) {
            throw std::invalid_argument("linear_split: output slice " + std::to_string(i) +
                                        " row_offset/rows out of range");
        }
        if (slice_rows % 8 || s.dst.ne[0] % 8 || s.row_offset % 8 ||
            reinterpret_cast<std::uintptr_t>(s.dst.data) % 16) {
            throw std::invalid_argument("linear_split: slices must be aligned to 16 bytes");
        }
        if (forbid_input_ptr != nullptr && s.dst.data == forbid_input_ptr) {
            throw std::invalid_argument("linear_split: output aliases input tensor");
        }
        // Check pairwise non-overlap when writing slices into the same backing tensor.
        for (std::int32_t j = 0; j < plan.count; ++j) {
            const auto& prev = plan.segments[j];
            if (prev.data == s.dst.data) {
                const bool disjoint =
                    (s.row_offset + slice_rows <= prev.row_offset) ||
                    (prev.row_offset + prev.rows <= s.row_offset);
                if (!disjoint) {
                    throw std::invalid_argument("linear_split: overlapping output slices");
                }
            }
        }
        plan.segments[plan.count++] = LinearSplitSegment{
            .data         = s.dst.data,
            .dst_ld       = s.dst.ne[0],
            .row_offset   = s.row_offset,
            .parent_begin = parent_cursor,
            .rows         = slice_rows,
        };
        parent_cursor += slice_rows;
    }
    if (parent_cursor != expected_rows) {
        throw std::invalid_argument("linear_split: sum of output slice rows (" +
                                    std::to_string(parent_cursor) + ") != weight rows (" +
                                    std::to_string(expected_rows) + ")");
    }
    plan.total_rows = parent_cursor;
    return plan;
}

} // namespace ninfer::ops::common
