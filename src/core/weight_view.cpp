#include "ninfer/core/weight_view.h"
#include "ninfer/core/weight_bank.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer {
namespace {

std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a)
        throw std::overflow_error("weight geometry addition overflows u64");
    return a + b;
}

std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw std::overflow_error("weight geometry multiplication overflows u64");
    return a * b;
}

std::uint64_t aligned(std::uint64_t n, std::uint64_t alignment) {
    return add(n, alignment - 1) / alignment * alignment;
}

std::int32_t dimension(std::uint64_t n) {
    if (!n || n > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("weight dimension is outside the native i32 domain");
    return static_cast<std::int32_t>(n);
}

std::uint64_t word_bytes(QType format) {
    switch (format) {
    case QType::BF16:
        return 2;
    case QType::FP32:
    case QType::INT32:
        return 4;
    default:
        throw std::invalid_argument("direct weight requires BF16, FP32 or INT32");
    }
}

DType direct_dtype(QType format) {
    switch (format) {
    case QType::BF16:
        return DType::BF16;
    case QType::FP32:
        return DType::FP32;
    case QType::INT32:
        return DType::I32;
    default:
        throw std::invalid_argument("quantized weight cannot be bound as a direct tensor");
    }
}

void validate_region(const WeightRegion& region) {
    if (!region.parent || region.begin >= region.end ||
        region.end > region.parent->geometry.elements)
        throw std::invalid_argument("weight region exceeds its parent element domain");
}

} // namespace

std::uint64_t weight_element_count(std::span<const std::uint64_t> shape) {
    if (shape.size() > 16) throw std::invalid_argument("weight rank exceeds 16");
    std::uint64_t count = 1;
    for (const auto dim : shape) {
        if (!dim) throw std::invalid_argument("weight dimensions must be positive");
        count = mul(count, dim);
    }
    return count;
}

WeightStorageGeometry weight_storage_geometry(QType format, QuantLayout layout,
                                              std::span<const std::uint64_t> shape,
                                              WeightLayoutParameters parameters) {
    WeightStorageGeometry out;
    out.format   = format;
    out.layout   = layout;
    out.elements = weight_element_count(shape);
    if (parameters.exception_count.has_value() != (layout == QuantLayout::Csf32))
        throw std::invalid_argument("CSF layout requires its exception count exclusively");
    if (layout == QuantLayout::Contiguous) {
        out.bytes = out.code_bytes = mul(out.elements, word_bytes(format));
        if (shape.size() >= 2) {
            out.padded_columns     = shape.back();
            out.code_bytes_per_row = mul(shape.back(), word_bytes(format));
        }
        return out;
    }
    const bool nvfp4_bank = layout == QuantLayout::BatchedBlockScaleK16M128x4;
    const bool fp8_block =
        layout == QuantLayout::BlockScaleM128K128 || layout == QuantLayout::BlockScaleM64K64;
    const bool exl3 =
        layout == QuantLayout::Exl3TileNMajor || layout == QuantLayout::Exl3TileKMajor;
    const bool matrix_bank =
        exl3 || fp8_block || layout == QuantLayout::Csf32 || layout == QuantLayout::RowGroupScale ||
        layout == QuantLayout::RowScale || layout == QuantLayout::RowSplit;
    if ((nvfp4_bank && shape.size() != 3) ||
        (matrix_bank && shape.size() != 2 && shape.size() != 3) ||
        (!nvfp4_bank && !matrix_bank && shape.size() != 2))
        throw std::invalid_argument("quantized weight rank differs from its layout");
    const auto n        = shape[shape.size() - 2];
    const auto k        = shape.back();
    const auto matrices = shape.size() == 3 ? shape[0] : 1;
    out.padded_columns  = k;
    if (exl3) {
        if (n % 128 || k % 128)
            throw std::invalid_argument(
                "EXL3 requires complete 128-element Hadamard blocks on N and K");
        std::uint64_t bits;
        switch (format) {
        case QType::EXL3_MUL1_B2:
            bits = 2;
            break;
        case QType::EXL3_MUL1_B3:
            bits = 3;
            break;
        case QType::EXL3_MUL1_B4:
            bits = 4;
            break;
        default:
            throw std::invalid_argument("EXL3 tiles require mul1 B2, B3 or B4");
        }
        // 16x16 trellis tiles, then one FP16 suh[K] and one FP16 svh[N] per matrix.
        // code_bytes_per_row measures volume. Only complete tile strips are contiguous.
        out.group_size         = k;
        out.code_bytes_per_row = mul(k / 8, bits);
        out.code_bytes         = mul(out.elements / 8, bits);
        out.high_offset        = out.code_bytes;
        out.high_bytes         = mul(mul(matrices, k), 2);
        out.scale_offset       = add(out.high_offset, out.high_bytes);
        out.scale_word_bytes   = 2;
        out.scale_row_bytes    = 2;
        out.scale_bytes        = mul(mul(matrices, n), 2);
        out.bytes              = add(out.scale_offset, out.scale_bytes);
        return out;
    }
    if (layout == QuantLayout::RowInterleavedMxfp8 ||
        (layout == QuantLayout::RowPagedG32_4K && format == QType::MXFP8)) {
        if (format != QType::MXFP8 || k != 256)
            throw std::invalid_argument("interleaved MXFP8 requires logical [rows,256]");
        // Logical K excludes the UE8M0 suffix. Disk pages contain 15 complete rows
        // followed by 136 zero bytes. Host rows have no gap or trailing scalar.
        out.group_size         = 32;
        out.code_bytes_per_row = k;
        out.scale_word_bytes   = 1;
        out.scale_row_bytes    = k / 32;
        out.row_bytes          = k + out.scale_row_bytes;
        out.code_bytes         = out.elements;
        out.scale_bytes        = mul(n, out.scale_row_bytes);
        out.scale_offset       = k;
        if (layout == QuantLayout::RowPagedG32_4K) {
            out.alignment     = 4096;
            out.rows_per_page = 4096 / out.row_bytes;
            out.page_count    = add(n, out.rows_per_page - 1) / out.rows_per_page;
            out.bytes         = mul(out.page_count, 4096);
        } else {
            out.bytes = mul(n, out.row_bytes);
        }
        return out;
    }
    if (layout == QuantLayout::Csf32) {
        if (format != QType::NVFP4_MUL || n % 32 || k % 16)
            throw std::invalid_argument("CSF32 requires multiplier NVFP4 with N%32=0 and K%16=0");
        const auto columns      = k / 16;
        const auto pairs        = add(columns, 1) / 2;
        const auto tiles        = mul(add(n / 32, 3) / 4, add(pairs, 1) / 2);
        out.group_size          = 16;
        out.code_bytes_per_row  = k / 2;
        out.code_bytes          = out.elements / 2;
        out.matrix_scale_offset = aligned(out.code_bytes, 256);
        out.matrix_scale_count  = matrices;
        auto& c                 = out.csf;
        c.exception_count       = *parameters.exception_count;
        if (c.exception_count > out.elements / 16 || mul(c.exception_count, 2) >= (1ULL << 32))
            throw std::invalid_argument("CSF exceptions exceed their scale or byte-address domain");
        c.blocks_per_matrix       = mul(n / 32, pairs);
        c.pages_per_matrix        = add(tiles, 31) / 32;
        c.offsets_per_matrix      = add(c.blocks_per_matrix, c.pages_per_matrix);
        c.nibble_bytes_per_matrix = mul(n, columns) / 2;
        c.bases_offset            = aligned(add(out.matrix_scale_offset, mul(matrices, 4)), 256);
        c.nibbles_offset          = aligned(add(c.bases_offset, mul(matrices, n)), 256);
        c.offsets_offset =
            aligned(add(c.nibbles_offset, mul(matrices, c.nibble_bytes_per_matrix)), 256);
        c.page_bases_offset =
            aligned(add(c.offsets_offset, mul(mul(matrices, c.offsets_per_matrix), 2)), 256);
        c.exceptions_offset =
            aligned(add(c.page_bases_offset, mul(mul(matrices, c.pages_per_matrix), 4)), 256);
        out.bytes        = add(c.exceptions_offset, mul(c.exception_count, 2));
        out.scale_offset = c.bases_offset;
        out.scale_bytes  = out.bytes - out.scale_offset;
        return out;
    }
    if (layout == QuantLayout::RowPagedG16_4K) {
        if (format != QType::NF4_G16_E4M3FN || k % 16)
            throw std::invalid_argument("paged NF4 requires K%16=0");
        out.alignment          = 4096;
        out.group_size         = 16;
        out.code_bytes_per_row = k / 2;
        out.scale_row_bytes    = k / 16;
        out.scale_word_bytes   = 1;
        out.row_bytes          = add(k / 2, k / 16);
        out.rows_per_page      = 4096 / out.row_bytes;
        if (!out.rows_per_page) throw std::invalid_argument("NF4 row exceeds page");
        out.page_count          = add(n, out.rows_per_page - 1) / out.rows_per_page;
        out.code_bytes          = mul(n, out.code_bytes_per_row);
        out.scale_bytes         = mul(n, out.scale_row_bytes);
        out.matrix_scale_offset = mul(out.page_count, 4096);
        out.matrix_scale_count  = 1;
        out.bytes               = add(out.matrix_scale_offset, 4);
        return out;
    }
    if (layout == QuantLayout::RowPagedG32_4K) {
        if (format != QType::Q8_G32_FP16 || k % 32)
            throw std::invalid_argument("paged Q8 requires Q8_G32_FP16 and K%32=0");
        out.alignment          = 4096;
        out.group_size         = 32;
        out.code_bytes_per_row = k;
        out.scale_row_bytes    = mul(k / 32, 2);
        out.scale_word_bytes   = 2;
        out.row_bytes          = add(out.code_bytes_per_row, out.scale_row_bytes);
        out.rows_per_page      = 4096 / out.row_bytes;
        if (!out.rows_per_page) throw std::invalid_argument("Q8 paged row exceeds 4K page");
        out.page_count          = add(n, out.rows_per_page - 1) / out.rows_per_page;
        out.code_bytes          = mul(n, out.code_bytes_per_row);
        out.scale_bytes         = mul(n, out.scale_row_bytes);
        out.matrix_scale_offset = 0;
        out.matrix_scale_count  = 0;
        out.bytes               = mul(out.page_count, 4096);
        return out;
    }
    if (layout == QuantLayout::RowSplit) {
        std::uint64_t high_per_group = 0;
        switch (format) {
        case QType::Q4_G64_FP16:
            out.group_size = 64;
            break;
        case QType::Q5_G64_FP16:
            out.group_size = 64;
            high_per_group = 8;
            break;
        case QType::Q6_G64_FP16:
            out.group_size = 64;
            high_per_group = 16;
            break;
        case QType::Q8_G32_FP16:
            out.group_size = 32;
            break;
        default:
            throw std::invalid_argument("RowSplit requires a grouped integer format");
        }
        out.padded_columns     = aligned(k, 128);
        const auto groups      = out.padded_columns / out.group_size;
        out.code_bytes_per_row = mul(groups, 32);
        out.high_bytes_per_row = mul(groups, high_per_group);
        out.scale_row_bytes    = mul(groups, 2);
        out.scale_word_bytes   = 2;
        const auto total_rows  = mul(matrices, n);
        out.code_bytes         = mul(total_rows, out.code_bytes_per_row);
        out.high_offset        = aligned(out.code_bytes, 256);
        out.high_bytes         = mul(total_rows, out.high_bytes_per_row);
        out.scale_offset       = add(out.high_offset, aligned(out.high_bytes, 256));
    } else if (layout == QuantLayout::RowScale) {
        if (format == QType::FP8_E4M3FN_ROW_BF16) {
            out.group_size         = k;
            out.code_bytes_per_row = k;
            out.scale_row_bytes    = 2;
            out.scale_word_bytes   = 2;
            out.code_bytes         = out.elements;
        } else if (format == QType::INT8_ROW_FP32) {
            out.group_size         = k;
            out.code_bytes_per_row = k;
            out.scale_row_bytes    = 4;
            out.scale_word_bytes   = 4;
            out.code_bytes         = out.elements;
        } else if (format == QType::INT4_ROW_FP32) {
            if (k % 2) throw std::invalid_argument("INT4_ROW_FP32 requires K%2=0");
            out.group_size         = k;
            out.code_bytes_per_row = k / 2;
            out.scale_row_bytes    = 4;
            out.scale_word_bytes   = 4;
            out.code_bytes         = out.elements / 2;
        } else {
            throw std::invalid_argument("RowScale requires row-scaled FP8, INT8, or INT4");
        }
        out.scale_offset = aligned(out.code_bytes, 256);
    } else if (layout == QuantLayout::RowGroupScale) {
        if (format == QType::MXFP8) {
            if (k % 32) throw std::invalid_argument("MXFP8 requires K%32=0");
            out.group_size         = 32;
            out.code_bytes_per_row = k;
            out.scale_row_bytes    = k / 32;
            out.scale_word_bytes   = 1;
            out.code_bytes         = out.elements;
        } else if (format == QType::FP4_E2M1_G256_FP32) {
            if (k % 256) throw std::invalid_argument("G256 RowGroupScale requires K%256=0");
            out.group_size         = 256;
            out.code_bytes_per_row = k / 2;
            out.scale_word_bytes   = 4;
            out.scale_row_bytes    = mul(k / 256, 4);
            out.code_bytes         = out.elements / 2;
        } else {
            throw std::invalid_argument(
                "RowGroupScale requires MXFP8 or FP4_E2M1_G256_FP32");
        }
        out.scale_offset = aligned(out.code_bytes, 256);
    } else if (fp8_block) {
        const auto block = layout == QuantLayout::BlockScaleM64K64 ? 64U : 128U;
        const auto expected =
            block == 64 ? QType::FP8_E4M3FN_BLOCK64X64_BF16 : QType::FP8_E4M3FN_BLOCK128X128_BF16;
        const bool fp32 = block == 128 && format == QType::FP8_E4M3FN_BLOCK128X128_FP32;
        if ((!fp32 && format != expected) || (!fp32 && n % block) || k % block)
            throw std::invalid_argument(
                "block-scaled FP8 format or matrix block alignment differs");
        out.group_size         = block;
        out.scale_block_rows   = block;
        out.code_bytes_per_row = k;
        out.scale_word_bytes   = fp32 ? 4 : 2;
        out.scale_row_bytes    = mul(k / block, out.scale_word_bytes);
        out.code_bytes         = out.elements;
        out.scale_offset       = aligned(out.code_bytes, 256);
    } else if (layout == QuantLayout::BlockScaleK16M128x4 || nvfp4_bank) {
        if ((format != QType::NVFP4 && format != QType::NVFP4_MUL) || n % 128 || k % 64)
            throw std::invalid_argument("NVFP4 BlockScale requires N%128=0 and K%64=0");
        out.group_size         = 16;
        out.code_bytes_per_row = k / 2;
        out.scale_row_bytes    = k / 16;
        out.scale_word_bytes   = 1;
        out.code_bytes         = out.elements / 2;
        out.scale_offset       = aligned(out.code_bytes, 256);
    } else {
        throw std::invalid_argument("unknown quantized weight layout");
    }
    const auto scale_rows = n / out.scale_block_rows + (n % out.scale_block_rows != 0);
    out.scale_bytes       = mul(mul(matrices, scale_rows), out.scale_row_bytes);
    out.bytes             = add(out.scale_offset, out.scale_bytes);
    if (format == QType::NVFP4 || format == QType::NVFP4_MUL) {
        out.matrix_scale_offset = out.bytes;
        out.matrix_scale_count  = matrices;
        out.bytes               = add(out.bytes, mul(matrices, 4));
    }
    return out;
}

WeightGeometry weight_geometry(QType format, QuantLayout layout,
                               std::span<const std::uint64_t> shape,
                               WeightLayoutParameters parameters) {
    return {weight_storage_geometry(format, layout, shape, parameters),
            {shape.begin(), shape.end()}};
}

Csf32Block csf32_block(const WeightGeometry& g, std::uint64_t ordinal) {
    if (g.layout != QuantLayout::Csf32 || ordinal >= g.csf.blocks_per_matrix)
        throw std::out_of_range("CSF block is outside its matrix");
    const auto row_blocks = g.shape[g.shape.size() - 2] / 32;
    const auto columns    = g.shape.back() / 16;
    const auto pairs      = (columns + 1) / 2;
    const auto row_tile   = ordinal / (4 * pairs);
    const auto local      = ordinal % (4 * pairs);
    const auto tile_rows  = std::min<std::uint64_t>(4, row_blocks - row_tile * 4);
    const auto pair       = local / (2 * tile_rows) * 2 + local % (2 * tile_rows) / tile_rows;
    const auto row_block  = row_tile * 4 + local % tile_rows;
    const auto width      = std::min<std::uint64_t>(2, columns - pair * 2);
    const auto tile       = row_tile * ((pairs + 1) / 2) + pair / 2;
    const auto page       = tile / 32;
    const auto nibble =
        (row_tile * 128 * columns + pair * 64 * tile_rows + (row_block % 4) * 32 * width) / 2;
    return {row_block * 32, pair * 2, width, ordinal, page, ordinal + page, nibble};
}

std::uint64_t csf32_block_index(const WeightGeometry& g, std::uint64_t row, std::uint64_t column) {
    if (g.layout != QuantLayout::Csf32 || row >= g.shape[g.shape.size() - 2] ||
        column >= g.shape.back() / 16)
        throw std::out_of_range("CSF scale coordinate is outside its matrix");
    const auto rows      = g.shape[g.shape.size() - 2];
    const auto pairs     = (g.shape.back() / 16 + 1) / 2;
    const auto row_block = row / 32;
    const auto pair      = column / 2;
    const auto row_tile  = row_block / 4;
    const auto tile_rows = std::min<std::uint64_t>(4, rows / 32 - row_tile * 4);
    return row_tile * 4 * pairs + pair / 2 * 2 * tile_rows + pair % 2 * tile_rows + row_block % 4;
}

Csf32Page csf32_page(const WeightGeometry& g, std::uint64_t page) {
    if (g.layout != QuantLayout::Csf32 || page >= g.csf.pages_per_matrix)
        throw std::out_of_range("CSF page is outside its matrix");
    const auto rows      = g.shape[g.shape.size() - 2] / 32;
    const auto pairs     = (g.shape.back() / 16 + 1) / 2;
    const auto tile_cols = (pairs + 1) / 2;
    const auto tiles     = ((rows + 3) / 4) * tile_cols;
    const auto first     = [&](std::uint64_t tile) {
        if (tile >= tiles) return g.csf.blocks_per_matrix;
        const auto row = tile / tile_cols * 4;
        return row * pairs + tile % tile_cols * 2 * std::min<std::uint64_t>(4, rows - row);
    };
    const auto begin = first(page * 32);
    return {begin, first((page + 1) * 32), begin + page};
}

Csf32ScaleView csf32_scale_view(const WeightParent& parent, std::uint64_t matrix) {
    const auto& g = parent.geometry;
    if (!parent.data || g.layout != QuantLayout::Csf32 || matrix >= g.matrix_scale_count)
        throw std::invalid_argument("CSF view requires a resident matrix");
    const auto& c   = g.csf;
    const auto rows = g.shape[g.shape.size() - 2];
    return {reinterpret_cast<const std::uint8_t*>(parent.data + c.bases_offset) + matrix * rows,
            reinterpret_cast<const std::uint8_t*>(parent.data + c.nibbles_offset) +
                matrix * c.nibble_bytes_per_matrix,
            reinterpret_cast<const std::uint16_t*>(parent.data + c.offsets_offset) +
                matrix * c.offsets_per_matrix,
            reinterpret_cast<const std::uint32_t*>(parent.data + c.page_bases_offset) +
                matrix * c.pages_per_matrix,
            reinterpret_cast<const std::uint16_t*>(parent.data + c.exceptions_offset),
            rows,
            g.shape.back() / 16,
            0,
            c.exception_count};
}

WeightRegion contiguous_weight_region(const WeightView& view) {
    if (view.parts.empty()) throw std::invalid_argument("weight view has no regions");
    WeightRegion merged = view.parts.front();
    validate_region(merged);
    for (std::size_t i = 1; i < view.parts.size(); ++i) {
        const auto& next = view.parts[i];
        validate_region(next);
        if (next.parent != merged.parent || next.begin != merged.end)
            throw std::invalid_argument("native input requires one contiguous parent region");
        merged.end = next.end;
    }
    if (merged.end - merged.begin != weight_element_count(view.shape))
        throw std::invalid_argument("weight view shape differs from its regions");
    return merged;
}

bool is_complete_weight(const WeightView& view) {
    if (view.parts.empty()) return false;
    const auto* parent = view.parts.front().parent;
    if (!parent || view.shape != parent->geometry.shape) return false;
    std::uint64_t end = 0;
    for (const auto& part : view.parts) {
        if (part.parent != parent || part.begin != end || part.end <= part.begin) return false;
        end = part.end;
    }
    return end == parent->geometry.elements;
}

std::uint64_t weight_paged_row_offset(const WeightGeometry& geometry, std::uint64_t row) {
    if ((geometry.layout != QuantLayout::RowPagedG16_4K &&
         geometry.layout != QuantLayout::RowPagedG32_4K) ||
        geometry.shape.size() != 2 ||
        !geometry.rows_per_page || row >= geometry.shape[0])
        throw std::invalid_argument("invalid paged weight row");
    return row / geometry.rows_per_page * 4096 + row % geometry.rows_per_page * geometry.row_bytes;
}

std::uint64_t weight_scale_offset(const WeightGeometry& geometry, std::uint64_t row,
                                  std::uint64_t group) {
    if (geometry.shape.size() < 2 || !geometry.group_size ||
        row >= geometry.elements / geometry.shape.back() ||
        group >= geometry.padded_columns / geometry.group_size)
        throw std::invalid_argument("weight scale coordinate exceeds its parent");
    if (geometry.layout == QuantLayout::RowPagedG16_4K ||
        geometry.layout == QuantLayout::RowPagedG32_4K)
        return weight_paged_row_offset(geometry, row) + geometry.code_bytes_per_row +
               group * geometry.scale_word_bytes;
    if (geometry.layout == QuantLayout::RowInterleavedMxfp8)
        return row * geometry.row_bytes + geometry.scale_offset + group;
    if (geometry.layout == QuantLayout::Csf32)
        throw std::invalid_argument("compressed scales require CSF block addressing");
    if (geometry.layout == QuantLayout::BlockScaleK16M128x4 ||
        geometry.layout == QuantLayout::BatchedBlockScaleK16M128x4) {
        const auto inner = row % 128;
        return geometry.scale_offset +
               (row / 128 * (geometry.shape.back() / 64) + group / 4) * 512 + inner % 32 * 16 +
               inner / 32 * 4 + group % 4;
    }
    auto scale_row = row / geometry.scale_block_rows;
    if (geometry.format == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
        const auto rows = geometry.shape[geometry.shape.size() - 2];
        const auto per_matrix =
            rows / geometry.scale_block_rows + (rows % geometry.scale_block_rows != 0);
        scale_row = row / rows * per_matrix + row % rows / geometry.scale_block_rows;
    }
    return geometry.scale_offset + scale_row * geometry.scale_row_bytes +
           group * geometry.scale_word_bytes;
}

WeightRowPlanes weight_row_planes(const WeightRegion& region) {
    validate_region(region);
    const auto& parent = *region.parent;
    const auto& g      = parent.geometry;
    if (g.layout == QuantLayout::RowPagedG16_4K || g.layout == QuantLayout::RowPagedG32_4K ||
        g.layout == QuantLayout::RowInterleavedMxfp8 || g.layout == QuantLayout::Exl3TileNMajor ||
        g.layout == QuantLayout::Exl3TileKMajor || g.layout == QuantLayout::Csf32)
        throw std::invalid_argument("encoded weight layout requires its native addressing");
    if (!parent.data || g.shape.size() < 2 || region.begin % g.shape.back() ||
        region.end % g.shape.back())
        throw std::invalid_argument("row view requires resident complete logical rows");
    WeightRowPlanes out;
    out.memory_kind      = parent.memory_kind;
    out.device_id        = parent.device_id;
    out.row_begin        = region.begin / g.shape.back();
    out.row_count        = (region.end - region.begin) / g.shape.back();
    out.code_row_bytes   = g.code_bytes_per_row;
    out.high_row_bytes   = g.high_bytes_per_row;
    out.scale_row_bytes  = g.scale_row_bytes;
    out.scale_block_rows = g.scale_block_rows;
    out.codes            = parent.data + out.row_begin * out.code_row_bytes;
    if (g.high_bytes) out.high = parent.data + g.high_offset + out.row_begin * out.high_row_bytes;
    out.swizzled_scales = g.layout == QuantLayout::BlockScaleK16M128x4 ||
                          g.layout == QuantLayout::BatchedBlockScaleK16M128x4;
    if (g.scale_bytes) {
        if (g.format == QType::FP8_E4M3FN_BLOCK128X128_FP32) {
            out.scales = parent.data + weight_scale_offset(g, out.row_begin, 0);
        } else {
            out.scales =
                parent.data + g.scale_offset +
                (out.swizzled_scales ? 0
                                     : out.row_begin / out.scale_block_rows * out.scale_row_bytes);
        }
    }
    return out;
}

Tensor weight_tensor(const WeightView& view, std::initializer_list<std::int32_t> internal_shape) {
    const auto region = contiguous_weight_region(view);
    const auto& g     = region.parent->geometry;
    if (g.layout != QuantLayout::Contiguous || !region.parent->data ||
        region.parent->prepared.storage_tag != 0U)
        throw std::invalid_argument("direct tensor requires a resident unprepared contiguous weight");
    const auto offset = mul(region.begin, word_bytes(g.format));
    Tensor out(const_cast<std::byte*>(region.parent->data + offset), region.parent->memory_kind,
               region.parent->device_id, direct_dtype(g.format), internal_shape);
    if (static_cast<std::uint64_t>(out.numel()) != region.end - region.begin)
        throw std::invalid_argument("native tensor shape differs from its logical weight");
    return out;
}

Weight native_weight(const WeightView& view, float input_scale) {
    const auto region = contiguous_weight_region(view);
    const auto& g     = region.parent->geometry;
    if ((view.shape.size() != 2 && view.shape.size() != 3) || !region.parent->data)
        throw std::invalid_argument("native Weight requires a resident logical 2D or 3D weight");
    Weight out;
    out.memory_kind      = region.parent->memory_kind;
    out.device_id        = region.parent->device_id;
    out.payload          = region.parent->data;
    out.payload_bytes    = g.bytes;
    out.high_plane_bytes = g.high_bytes;
    out.qtype            = g.format;
    out.layout           = g.layout;

    if (view.shape.size() == 3) {
        if (region.parent->prepared.storage_tag != 0U)
            throw std::invalid_argument("native 3D Weight requires an unprepared raw layout");
        if (g.shape.size() != 3 || view.shape[1] != g.shape[1] || view.shape[2] != g.shape[2])
            throw std::invalid_argument("native 3D Weight requires matching parent [N_g, K_g]");
        if (g.layout != QuantLayout::Contiguous && g.layout != QuantLayout::RowScale &&
            g.layout != QuantLayout::RowGroupScale)
            throw std::invalid_argument(
                "native 3D Weight supports Contiguous, RowScale, or RowGroupScale layouts only");
        const auto group_elems = mul(g.shape[1], g.shape[2]);
        if (region.begin % group_elems || region.end % group_elems)
            throw std::invalid_argument("native 3D Weight requires complete group slices");
        out.ndim            = 3;
        out.shape[0]        = out.padded_shape[0] = dimension(view.shape[0]);
        out.n = out.shape[1] = out.padded_shape[1] = dimension(view.shape[1]);
        out.k = out.shape[2] = out.padded_shape[2] = dimension(view.shape[2]);
        out.input_scale                            = input_scale;
        if (g.layout == QuantLayout::Contiguous) {
            out.qdata = region.parent->data + mul(region.begin, word_bytes(g.format));
            return out;
        }
        const auto planes   = weight_row_planes(region);
        out.padded_shape[2] = dimension(g.padded_columns);
        out.qdata           = planes.codes;
        out.qhigh           = nullptr;
        out.scales          = planes.scales;
        out.group_size      = static_cast<std::uint32_t>(g.group_size);
        out.group           = g.group_size ? dimension(g.group_size) : 0;
        if (g.layout == QuantLayout::RowScale) {
            out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::BF16;
            out.scale_ne[0] = out.n;
            out.scale_ne[1] = out.shape[0];
            out.scale_nb[0] = static_cast<std::int64_t>(g.scale_word_bytes);
            out.scale_nb[1] = static_cast<std::int64_t>(out.n) * out.scale_nb[0];
            out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * out.shape[0];
        } else {
            out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::U8;
            out.scale_ne[0] = dimension(g.padded_columns / g.group_size);
            out.scale_ne[1] = out.n;
            out.scale_ne[2] = out.shape[0];
            out.scale_nb[0] = static_cast<std::int64_t>(g.scale_word_bytes);
            out.scale_nb[1] = static_cast<std::int64_t>(g.scale_row_bytes);
            out.scale_nb[2] = out.scale_nb[1] * out.n;
            out.scale_nb[3] = out.scale_nb[2] * out.shape[0];
        }
        return out;
    }

    out.ndim             = 2;
    out.n = out.shape[0] = out.padded_shape[0] = dimension(view.shape[0]);
    out.k = out.shape[1] = out.padded_shape[1] = dimension(view.shape[1]);
    if (region.parent->prepared.storage_tag != 0U) {
        if (g.shape.size() < 2 || view.shape[1] != g.shape.back())
            throw std::invalid_argument("prepared native Weight requires unchanged parent K");
        if (region.begin % g.shape.back() || region.end % g.shape.back())
            throw std::invalid_argument("prepared native Weight requires complete encoded rows");
        const auto row_begin       = region.begin / g.shape.back();
        const auto row_count       = (region.end - region.begin) / g.shape.back();
        const auto matrix_rows     = g.shape[g.shape.size() - 2];
        const auto matrix          = row_begin / matrix_rows;
        const auto local_row_begin = row_begin % matrix_rows;
        if ((row_begin + row_count - 1) / matrix_rows != matrix)
            throw std::invalid_argument("prepared native Weight cannot span multiple matrices");
        const auto& pm             = region.parent->prepared;
        const bool is_whole_matrix = (local_row_begin == 0U && row_count == matrix_rows);
        const bool sliceable       = (pm.slice_kind != PreparedSliceKind::WholeMatrixOnly);
        if (sliceable) {
            if (pm.slice_rows == 0U)
                throw std::invalid_argument(
                    "prepared native Weight with sliceable layout requires positive slice_rows");
            const bool aligned_begin = (local_row_begin % pm.slice_rows) == 0U;
            const bool aligned_end =
                (row_count % pm.slice_rows) == 0U || (local_row_begin + row_count == matrix_rows);
            if (!aligned_begin || !aligned_end)
                throw std::invalid_argument(
                    "prepared native Weight row slice is misaligned with slice_rows");
        } else if (!is_whole_matrix) {
            throw std::invalid_argument(
                "prepared native Weight with WholeMatrixOnly layout requires a complete matrix");
        }
        out.input_scale = input_scale;
        if (g.matrix_scale_count) {
            if (region.parent->matrix_scales.size() != g.matrix_scale_count)
                throw std::invalid_argument("prepared native Weight has incomplete matrix scales");
            out.weight_scale = region.parent->matrix_scales[matrix];
            if (!std::isfinite(out.weight_scale) || out.weight_scale <= 0)
                throw std::invalid_argument(
                    "prepared native Weight requires a positive finite matrix scale");
        }
        const std::uint64_t parent_padded_rows =
            pm.padded_rows ? std::uint64_t{pm.padded_rows}
                           : (sliceable ? aligned(matrix_rows, pm.slice_rows) : matrix_rows);
        const std::uint64_t block_begin = sliceable ? (local_row_begin / pm.slice_rows) : 0U;
        const std::uint64_t slice_padded_rows =
            sliceable ? aligned(row_count, pm.slice_rows) : parent_padded_rows;
        const std::uint64_t slice_blocks = sliceable ? (slice_padded_rows / pm.slice_rows) : 1U;
        const std::uint64_t code_slice_offset  = mul(block_begin, pm.block_code_bytes);
        const std::uint64_t scale_slice_offset = mul(block_begin, pm.block_scale_bytes);
        out.payload_bytes   = std::max<std::uint64_t>(g.bytes, pm.total_bytes);
        out.padded_shape[0] = dimension(slice_padded_rows);
        out.padded_shape[1] = dimension(
            pm.padded_cols ? std::uint64_t{pm.padded_cols}
                           : (g.padded_columns ? g.padded_columns : g.shape.back()));
        out.qdata = region.parent->data + pm.code_offset + matrix * pm.code_stride +
                    code_slice_offset;
        out.qhigh  = nullptr;
        out.scales = pm.scale_bytes
                         ? (region.parent->data + pm.scale_offset + matrix * pm.scale_stride +
                            scale_slice_offset)
                         : nullptr;
        out.group_size = static_cast<std::uint32_t>(g.group_size);
        out.group      = g.group_size ? dimension(g.group_size) : 0;
        if (g.layout == QuantLayout::RowScale) {
            out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::BF16;
        } else if (g.layout == QuantLayout::RowGroupScale) {
            out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::U8;
        } else if (g.layout == QuantLayout::BlockScaleM128K128 ||
                   g.layout == QuantLayout::BlockScaleM64K64) {
            out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::BF16;
        }
        out.prepared              = pm;
        out.prepared.padded_rows  = static_cast<std::uint32_t>(slice_padded_rows);
        out.prepared.leading_rows =
            (pm.slice_kind == PreparedSliceKind::ColPitched)
                ? (pm.leading_rows ? pm.leading_rows : static_cast<std::uint32_t>(parent_padded_rows))
                : static_cast<std::uint32_t>(slice_padded_rows);
        out.prepared.code_offset  = 0U;
        out.prepared.scale_offset = 0U;
        if (pm.slice_kind == PreparedSliceKind::RowBlocked) {
            if (pm.block_code_bytes > 0U) {
                out.prepared.code_bytes = mul(slice_blocks, pm.block_code_bytes);
            }
            if (pm.block_scale_bytes > 0U) {
                out.prepared.scale_bytes = mul(slice_blocks, pm.block_scale_bytes);
            }
        } else if (pm.slice_kind == PreparedSliceKind::ColPitched) {
            if (pm.code_bytes > code_slice_offset) {
                out.prepared.code_bytes = pm.code_bytes - code_slice_offset;
            }
            if (pm.scale_bytes > scale_slice_offset) {
                out.prepared.scale_bytes = pm.scale_bytes - scale_slice_offset;
            }
        }
        return out;
    }
    if (g.layout == QuantLayout::Contiguous) {
        out.qdata = region.parent->data + mul(region.begin, word_bytes(g.format));
        return out;
    }
    if (g.shape.size() < 2 || view.shape[1] != g.shape.back())
        throw std::invalid_argument("quantized native Weight requires unchanged parent K");
    if (region.begin % g.shape.back() || region.end % g.shape.back())
        throw std::invalid_argument("native Weight requires complete encoded rows");
    const auto row_begin = region.begin / g.shape.back();
    const auto row_count = (region.end - region.begin) / g.shape.back();
    out.input_scale      = input_scale;
    if (g.matrix_scale_count) {
        const auto rows_per_matrix = g.shape[g.shape.size() - 2];
        const auto matrix          = row_begin / rows_per_matrix;
        if (region.parent->matrix_scales.size() != g.matrix_scale_count ||
            (row_begin + row_count - 1) / rows_per_matrix != matrix)
            throw std::invalid_argument(
                "native weight has an incomplete or split matrix scale domain");
        out.weight_scale = region.parent->matrix_scales[matrix];
        if (!std::isfinite(out.weight_scale) || out.weight_scale <= 0)
            throw std::invalid_argument("native weight requires a positive finite matrix scale");
    }
    if (g.layout == QuantLayout::Exl3TileNMajor || g.layout == QuantLayout::Exl3TileKMajor) {
        const auto bank =
            describe_weight_bank(g, {row_begin, 1, row_count, g.shape[g.shape.size() - 2]});
        out.qdata      = region.parent->data + bank.codes.offset;
        out.qhigh      = region.parent->data + bank.high.offset;
        out.scales     = region.parent->data + bank.scales.offset;
        out.group_size = out.group = out.k;
        out.scale_dtype            = DType::FP16;
        out.scale_ne[0]            = out.n;
        out.scale_nb[0]            = 2;
        out.scale_nb[1] = out.scale_nb[2] = out.scale_nb[3] = static_cast<std::int64_t>(out.n) * 2;
        return out;
    }
    if (g.layout == QuantLayout::RowInterleavedMxfp8) {
        out.qdata      = region.parent->data + row_begin * g.row_bytes;
        out.scales     = region.parent->data + weight_scale_offset(g, row_begin, 0);
        out.group_size = out.group = 32;
        out.scale_dtype            = DType::U8;
        out.scale_ne[0]            = dimension(g.scale_row_bytes);
        out.scale_ne[1]            = out.n;
        out.scale_nb[0]            = 1;
        out.scale_nb[1]            = static_cast<std::int64_t>(g.row_bytes);
        out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * out.n;
        return out;
    }
    if (g.layout == QuantLayout::Csf32) {
        if (row_begin % 32 || row_count % 32)
            throw std::invalid_argument("CSF native weight view splits a 32-row block");
        const auto rows = g.shape[g.shape.size() - 2];
        out.qdata       = region.parent->data + row_begin * g.code_bytes_per_row;
        out.group_size = out.group = 16;
        out.scale_dtype            = DType::FP8_E4M3FN;
        out.csf                    = csf32_scale_view(*region.parent, row_begin / rows);
        out.csf.row_begin          = row_begin % rows;
        return out;
    }
    const auto planes        = weight_row_planes(region);
    const auto row_alignment = planes.swizzled_scales ? 128 : g.scale_block_rows;
    const auto matrix_rows   = g.shape[g.shape.size() - 2];
    const bool fp32_block    = g.format == QType::FP8_E4M3FN_BLOCK128X128_FP32;
    const auto start         = fp32_block ? planes.row_begin % matrix_rows : planes.row_begin;
    const bool aligned_count = planes.row_count % row_alignment == 0;
    const bool valid_count   = fp32_block ? (planes.row_count <= matrix_rows - start ||
                                             (matrix_rows % row_alignment == 0 && aligned_count))
                                          : aligned_count;
    if (start % row_alignment || !valid_count)
        throw std::invalid_argument("native weight view splits a scale tile");
    out.padded_shape[1] = dimension(g.padded_columns);
    out.qdata           = planes.codes;
    out.qhigh           = planes.high;
    out.scales          = planes.scales;
    out.group_size      = static_cast<std::uint32_t>(g.group_size);
    out.group           = g.group_size ? dimension(g.group_size) : 0;
    if (g.layout == QuantLayout::RowSplit) {
        out.scale_dtype = DType::FP16;
        out.scale_ne[0] = dimension(g.padded_columns / g.group_size);
        out.scale_ne[1] = out.n;
        out.scale_nb[0] = 2;
        out.scale_nb[1] = static_cast<std::int64_t>(g.scale_row_bytes);
        out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * out.n;
    } else if (g.layout == QuantLayout::RowScale) {
        out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::BF16;
        out.scale_ne[0] = out.n;
        out.scale_nb[0] = static_cast<std::int64_t>(g.scale_word_bytes);
        out.scale_nb[1] = out.scale_nb[2] = out.scale_nb[3] =
            static_cast<std::int64_t>(out.n) * static_cast<std::int64_t>(g.scale_word_bytes);
    } else if (g.layout == QuantLayout::RowGroupScale) {
        out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::U8;
        out.scale_ne[0] = dimension(g.padded_columns / g.group_size);
        out.scale_ne[1] = out.n;
        out.scale_nb[0] = static_cast<std::int64_t>(g.scale_word_bytes);
        out.scale_nb[1] = static_cast<std::int64_t>(g.scale_row_bytes);
        out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * out.n;
    } else if (g.layout == QuantLayout::BlockScaleM128K128 ||
               g.layout == QuantLayout::BlockScaleM64K64) {
        out.scale_dtype = g.scale_word_bytes == 4 ? DType::FP32 : DType::BF16;
        out.scale_ne[0] = dimension(g.padded_columns / g.group_size);
        out.scale_ne[1] = dimension(planes.row_count / g.scale_block_rows +
                                    (planes.row_count % g.scale_block_rows != 0));
        out.scale_nb[0] = static_cast<std::int64_t>(g.scale_word_bytes);
        out.scale_nb[1] = static_cast<std::int64_t>(g.scale_row_bytes);
        out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * out.scale_ne[1];
    } else if (planes.swizzled_scales) {
        out.layout      = QuantLayout::BlockScaleK16M128x4;
        out.scale_dtype = DType::FP8_E4M3FN;
        out.scales = region.parent->data + g.scale_offset + planes.row_begin * g.scale_row_bytes;
    }
    return out;
}

} // namespace ninfer
