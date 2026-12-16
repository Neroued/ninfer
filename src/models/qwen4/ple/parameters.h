#pragma once

#include "artifact/schema.h"
#include "core/nf4.h"
#include "core/weight_view.h"

#include <array>
#include <span>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::qwen4::ple {

enum class Placement { Disk, Device, Host };

inline constexpr std::uint32_t kHeads          = 16;
inline constexpr std::uint32_t kMaxRowElements = 160;
// Maximum encoded row bytes across supported formats (BF16: 160 * 2 = 320).
inline constexpr std::size_t kMaxRowBytes = kMaxRowElements * sizeof(std::uint16_t);

struct RowGeometry {
    std::uint32_t elements = 0;
    QType format           = QType::NF4_G16_E4M3FN;
    QuantLayout layout     = QuantLayout::RowPagedG16_4K;

    [[nodiscard]] bool supported() const noexcept {
        if (elements != 128 && elements != 160) return false;
        return (format == QType::NF4_G16_E4M3FN && layout == QuantLayout::RowPagedG16_4K) ||
               (format == QType::Q8_G32_FP16 && layout == QuantLayout::RowPagedG32_4K) ||
               (format == QType::BF16 && layout == QuantLayout::Contiguous);
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        switch (format) {
        case QType::NF4_G16_E4M3FN:
            return std::size_t(elements) * 9 / 16;
        case QType::Q8_G32_FP16:
            return std::size_t(elements) + (std::size_t(elements) / 32) * 2;
        case QType::BF16:
            return std::size_t(elements) * sizeof(std::uint16_t);
        default:
            return 0;
        }
    }

    [[nodiscard]] std::uint32_t embedding_elements() const noexcept { return kHeads * elements; }

    [[nodiscard]] std::size_t embedding_bytes() const noexcept {
        return embedding_elements() * sizeof(std::uint16_t);
    }
};

struct HashGeometry {
    std::uint32_t ngram_size, heads_per_ngram;
};

struct HashControls {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, kHeads> vocab_sizes;
    std::array<std::int64_t, kHeads> offsets;
};

struct TableShard {
    artifact::ObjectHandle object;
    WeightGeometry geometry;
    std::uint64_t row_end;
    float divisor;
};

// Immutable lookup parameters in binding order. Representation and logical rows do not
// prescribe residency. Object handles belong to the Reader used to load these parameters.
struct LookupParameters {
    HashControls hash;
    std::vector<TableShard> shards;
    std::uint64_t rows;
    RowGeometry row;

    [[nodiscard]] std::size_t shard_index(std::uint32_t global_row) const;

    [[nodiscard]] std::uint64_t device_shard_bytes(const TableShard& shard) const noexcept {
        return row.format == QType::NF4_G16_E4M3FN ? shard.geometry.matrix_scale_offset
                                                   : shard.geometry.bytes;
    }

    [[nodiscard]] std::size_t device_lut_bytes(std::size_t shard_count) const noexcept {
        return row.format == QType::NF4_G16_E4M3FN ? shard_count * sizeof(Nf4Bf16Lut) : 0;
    }

    [[nodiscard]] std::uint64_t row_byte_offset(const TableShard& shard,
                                                std::uint64_t local_row) const {
        if (row.layout == QuantLayout::Contiguous) {
            if (local_row >= shard.geometry.shape[0])
                throw std::invalid_argument("invalid contiguous PLE row");
            return local_row * row.bytes();
        }
        return weight_paged_row_offset(shard.geometry, local_row);
    }
};

// Parses controls and reads divisors (for NF4), without materializing table rows or opening I/O
// backing. Supported representations are complete NF4_G16_E4M3FN/RowPagedG16_4K,
// Q8_G32_FP16/RowPagedG32_4K, or BF16/Contiguous shards with a common width of 128 or 160.
[[nodiscard]] LookupParameters load_lookup_parameters(const artifact::Reader&,
                                                      const artifact::Binding& table,
                                                      std::span<const std::byte> controls,
                                                      HashGeometry);

} // namespace ninfer::models::qwen4::ple
