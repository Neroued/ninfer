#pragma once

#include "ninfer/types.h"

#include <cstdint>

namespace ninfer {

// Borrowed compressed scale planes. Bases and indices begin at one matrix; exceptions
// remain bank-global. A submatrix retains the original geometry and a logical row origin.
struct Csf32ScaleView {
    const std::uint8_t* bases       = nullptr;
    const std::uint8_t* nibbles     = nullptr;
    const std::uint16_t* offsets    = nullptr;
    const std::uint32_t* page_bases = nullptr;
    const std::uint16_t* exceptions = nullptr;
    std::uint64_t rows = 0, columns = 0, row_begin = 0;
    std::uint64_t exception_count = 0;
};

// Physical slicing topology of a device-prepared (repacked) weight buffer.
enum class PreparedSliceKind : std::uint8_t {
    WholeMatrixOnly = 0, // Only whole-matrix bindings are valid (e.g. opaque or 3D banks).
    RowBlocked      = 1, // Contiguous row blocks of slice_rows rows: [E?, N_pad / slice_rows, ...].
    ColPitched      = 2, // Inner-row pitched layout [E?, K_axis, leading_rows] sliced along rows.
};

// Target-defined metadata describing a device-prepared (repacked) weight buffer.
// storage_tag == 0 indicates the raw hardware-neutral artifact layout.
struct PreparedWeightMeta {
    std::uint32_t storage_tag       = 0;
    PreparedSliceKind slice_kind    = PreparedSliceKind::WholeMatrixOnly;
    std::uint32_t slice_rows        = 0;
    std::uint32_t padded_rows       = 0;
    std::uint32_t padded_cols       = 0;
    std::uint32_t leading_rows      = 0;
    std::uint64_t total_bytes       = 0;
    std::uint64_t code_offset       = 0;
    std::uint64_t code_bytes        = 0;
    std::uint64_t scale_offset      = 0;
    std::uint64_t scale_bytes       = 0;
    std::uint64_t code_stride       = 0;
    std::uint64_t scale_stride      = 0;
    std::uint64_t block_code_bytes  = 0;
    std::uint64_t block_scale_bytes = 0;

    friend bool operator==(const PreparedWeightMeta&, const PreparedWeightMeta&) = default;
};

struct Weight {
    MemoryKind memory_kind         = MemoryKind::Cpu;
    std::int32_t device_id         = -1;
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata        = nullptr;
    const void* qhigh        = nullptr;
    const void* scales       = nullptr;
    std::int32_t n           = 0;
    std::int32_t k           = 0;
    std::int32_t group       = 0;
    QuantLayout layout       = QuantLayout::RowSplit;
    DType scale_dtype        = DType::FP32;
    std::int32_t scale_ne[4] = {1, 1, 1, 1};
    std::int64_t scale_nb[4] = {0, 0, 0, 0};
    float weight_scale       = 0.0F;
    float input_scale        = 0.0F;
    Csf32ScaleView csf;
    PreparedWeightMeta prepared{};
};

} // namespace ninfer
