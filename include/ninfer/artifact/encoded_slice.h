#pragma once

#include "ninfer/artifact/schema.h"
#include "ninfer/core/weight_view.h"

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::artifact {

class Reader;

struct StorageId {
    std::size_t index                            = 0;
    friend bool operator==(StorageId, StorageId) = default;
};

// A rectangular selection in flattened matrix rows. A 1D vector is one row.
struct MatrixSlice {
    ObjectHandle object;
    std::uint64_t row                = 0;
    std::uint64_t column             = 0;
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t destination_row    = 0;
    std::uint64_t destination_column = 0;
    friend bool operator==(const MatrixSlice&, const MatrixSlice&) = default;
};

// Repeated encoded byte ranges, without decoding or changing scale/divisor domains.
struct EncodedCopy {
    ObjectHandle object;
    std::uint64_t source             = 0;
    std::uint64_t destination        = 0;
    std::uint64_t bytes              = 0;
    std::uint64_t count              = 1;
    std::uint64_t source_stride      = 0;
    std::uint64_t destination_stride = 0;
    friend bool operator==(const EncodedCopy&, const EncodedCopy&) = default;
};

struct EncodedPreparationStats {
    std::uint64_t read_bytes = 0;
};

struct EncodedTensor {
    WeightGeometry geometry;
    std::vector<EncodedCopy> copies;
    std::optional<ObjectHandle> whole_object;
    std::vector<MatrixSlice> csf_slices;
    std::shared_ptr<const EncodedPreparationStats> preparation;
};

[[nodiscard]] EncodedTensor whole_tensor(const Reader& reader, ObjectHandle object);
[[nodiscard]] EncodedTensor slice_tensor(const Reader& reader, std::span<const std::uint64_t> shape,
                                         std::span<const MatrixSlice> slices);

} // namespace ninfer::artifact
