#include "ninfer/artifact/encoded_slice.h"
#include "ninfer/artifact/csf_selection.h"
#include "ninfer/artifact/reader.h"

#include <algorithm>

namespace ninfer::artifact {
namespace {

std::uint64_t columns(const WeightGeometry& g) { return g.shape.empty() ? 1 : g.shape.back(); }

bool is_nvfp4(QuantLayout layout) {
    return layout == QuantLayout::BlockScaleK16M128x4 ||
           layout == QuantLayout::BatchedBlockScaleK16M128x4;
}

} // namespace

EncodedTensor whole_tensor(const Reader& reader, ObjectHandle object) {
    const auto& g = reader.geometry(object);
    EncodedTensor out;
    out.geometry     = g;
    out.copies       = {EncodedCopy{object, 0, 0, g.bytes, 1, 0, 0}};
    out.whole_object = object;
    return out;
}

EncodedTensor slice_tensor(const Reader& reader, std::span<const std::uint64_t> shape,
                           std::span<const MatrixSlice> slices) {
    if (slices.empty()) { throw ArtifactError("encoded selection has no source slices"); }
    const auto& source = reader.geometry(slices.front().object);
    auto format        = source.format;
    auto layout        = source.layout;
    if (layout == QuantLayout::Csf32) { return select_csf_tensor(reader, shape, slices); }
    if (is_nvfp4(layout)) {
        layout = shape.size() == 3 ? QuantLayout::BatchedBlockScaleK16M128x4
                                   : QuantLayout::BlockScaleK16M128x4;
    }
    const bool refine = format == QType::FP8_E4M3FN_BLOCK128X128_BF16 &&
                        std::any_of(slices.begin(), slices.end(), [](const MatrixSlice& s) {
                            return s.row % 128 || s.rows % 128 || s.column % 128 ||
                                   s.columns % 128 || s.destination_row % 128 ||
                                   s.destination_column % 128;
                        });
    if (refine) {
        format = QType::FP8_E4M3FN_BLOCK64X64_BF16;
        layout = QuantLayout::BlockScaleM64K64;
    }
    const bool exl3 =
        layout == QuantLayout::Exl3TileNMajor || layout == QuantLayout::Exl3TileKMajor;
    if (format == QType::FP4_E2M1_G256_FP32 && !shape.empty() && shape.back() % 256)
        throw ArtifactError("FP4_E2M1_G256_FP32 requires K slices divisible by 256");
    if (exl3 && shape.size() >= 2 && (shape.back() % 128 || shape[shape.size() - 2] % 128))
        throw ArtifactError("EXL3 destination splits a 128-element Hadamard block");
    EncodedTensor out;
    out.geometry  = weight_geometry(format, layout, shape);
    const auto& d = out.geometry;
    if (layout == QuantLayout::RowPagedG16_4K || layout == QuantLayout::RowPagedG32_4K) {
        throw ArtifactError("paged row-quantized selection requires complete source shards");
    }
    const auto dk         = columns(d);
    const auto dn         = d.elements / dk;
    std::uint64_t covered = 0;
    std::vector<std::optional<std::pair<ObjectHandle, std::uint64_t>>> matrix_scales(
        d.matrix_scale_count);
    // Overlapping transform ranges (e.g. a shared suh for two N rectangles)
    // must refer to the same input, and only one copy may write each block.
    using TransformOrigin = std::pair<ObjectHandle, std::uint64_t>;
    std::vector<std::optional<TransformOrigin>> transforms;
    if (exl3) transforms.resize((d.bytes - d.high_offset) / 256);
    for (std::size_t i = 0; i < slices.size(); ++i) {
        const auto& s = slices[i];
        const auto& g = reader.geometry(s.object);
        const auto sk = columns(g);
        const auto sn = g.elements / sk;
        if (g.format != source.format ||
            (g.layout != source.layout && !(is_nvfp4(g.layout) && is_nvfp4(source.layout))) ||
            !s.rows || !s.columns || s.row > sn || s.rows > sn - s.row || s.column > sk ||
            s.columns > sk - s.column || s.destination_row > dn ||
            s.rows > dn - s.destination_row || s.destination_column > dk ||
            s.columns > dk - s.destination_column) {
            throw ArtifactError("encoded selection exceeds its matrix or changes representation");
        }
        for (std::size_t j = 0; j < i; ++j) {
            const auto& p = slices[j];
            if (s.destination_row < p.destination_row + p.rows &&
                p.destination_row < s.destination_row + s.rows &&
                s.destination_column < p.destination_column + p.columns &&
                p.destination_column < s.destination_column + s.columns) {
                throw ArtifactError("encoded selection overlaps destination elements");
            }
        }
        covered = checked_add(covered, checked_mul(s.rows, s.columns, "selected elements"),
                              "selected elements");
        const auto copy = [&](std::uint64_t src, std::uint64_t dst, std::uint64_t bytes,
                              std::uint64_t count, std::uint64_t src_stride,
                              std::uint64_t dst_stride) {
            if (!bytes || !count) { return; }
            if (src_stride == bytes && dst_stride == bytes) {
                bytes      = checked_mul(bytes, count, "encoded copy bytes");
                count      = 1;
                src_stride = 0;
                dst_stride = 0;
            }
            out.copies.push_back({s.object, src, dst, bytes, count, src_stride, dst_stride});
        };
        if (layout == QuantLayout::Contiguous) {
            const auto word = d.bytes / d.elements;
            copy((s.row * sk + s.column) * word,
                 (s.destination_row * dk + s.destination_column) * word, s.columns * word, s.rows,
                 sk * word, dk * word);
            continue;
        }
        if (layout == QuantLayout::RowInterleavedMxfp8) {
            if (s.columns != dk) throw ArtifactError("interleaved MXFP8 requires whole rows");
            copy(s.row * g.row_bytes, s.destination_row * d.row_bytes, s.rows * d.row_bytes, 1, 0,
                 0);
            continue;
        }
        if (exl3) {
            if (s.row % 128 || s.column % 128 || s.rows % 128 || s.columns % 128 ||
                s.destination_row % 128 || s.destination_column % 128)
                throw ArtifactError("EXL3 slice splits a 128-element Hadamard block");
            const auto transform = [&](std::uint64_t src, std::uint64_t dst, std::uint64_t length) {
                std::uint64_t run = 0;
                for (std::uint64_t pos = 0; pos < length * 2; pos += 256) {
                    auto& prev = transforms[(dst + pos - d.high_offset) / 256];
                    const TransformOrigin origin{s.object, src + pos};
                    if (prev) {
                        if (*prev != origin)
                            throw ArtifactError("EXL3 slice mixes independent transforms");
                        copy(src + run, dst + run, pos - run, 1, 0, 0);
                        run = pos + 256;
                    }
                    prev = origin;
                }
                copy(src + run, dst + run, length * 2 - run, 1, 0, 0);
            };
            const auto src_rows = g.shape[g.shape.size() - 2];
            const auto dst_rows = d.shape[d.shape.size() - 2];
            const auto tile     = g.code_bytes / (g.elements / 256); // 32 * bits
            const bool n_major  = layout == QuantLayout::Exl3TileNMajor;
            for (std::uint64_t row = 0; row < s.rows;) {
                const auto sr     = s.row + row;
                const auto dr     = s.destination_row + row;
                const auto sm     = sr / src_rows;
                const auto dm     = dr / dst_rows;
                const auto sl     = sr % src_rows;
                const auto dl     = dr % dst_rows;
                const auto chunk  = std::min({s.rows - row, src_rows - sl, dst_rows - dl});
                const auto offset = [=](std::uint64_t matrix, std::uint64_t n, std::uint64_t k,
                                        std::uint64_t r, std::uint64_t c) {
                    const auto index = n_major ? (matrix * n + r) / 16 * (k / 16) + c / 16
                                               : (matrix * k + c) / 16 * (n / 16) + r / 16;
                    return index * tile;
                };
                copy(offset(sm, src_rows, sk, sl, s.column),
                     offset(dm, dst_rows, dk, dl, s.destination_column),
                     (n_major ? s.columns : chunk) / 16 * tile, (n_major ? chunk : s.columns) / 16,
                     (n_major ? sk : src_rows) / 16 * tile, (n_major ? dk : dst_rows) / 16 * tile);
                transform(g.high_offset + (sm * sk + s.column) * 2,
                          d.high_offset + (dm * dk + s.destination_column) * 2, s.columns);
                transform(g.scale_offset + sr * 2, d.scale_offset + dr * 2, chunk);
                row += chunk;
            }
            continue;
        }
        if (format == QType::FP4_E2M1_G256_FP32 && layout == QuantLayout::RowGroupScale &&
            (s.column % 256 || s.columns % 256 || s.destination_column % 256))
            throw ArtifactError("FP4_E2M1_G256_FP32 slice splits a 256-column K group");
        if (layout == QuantLayout::Ix30KMajorPack32) {
            if (s.column % 256 || s.columns % 256 || s.destination_column % 256) {
                throw ArtifactError("Ix30KMajorPack32 encoded selection splits a K256 scale group");
            }
            const auto src_rows = g.shape[g.shape.size() - 2];
            const auto dst_rows = d.shape[d.shape.size() - 2];
            for (std::uint64_t row = 0; row < s.rows;) {
                const auto sr    = s.row + row;
                const auto dr    = s.destination_row + row;
                const auto sm    = sr / src_rows;
                const auto sl    = sr % src_rows;
                const auto dm    = dr / dst_rows;
                const auto dl    = dr % dst_rows;
                const auto chunk = std::min({s.rows - row, src_rows - sl, dst_rows - dl});
                copy((sm * (sk / 2) + s.column / 2) * src_rows + sl,
                     (dm * (dk / 2) + s.destination_column / 2) * dst_rows + dl, chunk,
                     s.columns / 2, src_rows, dst_rows);
                copy(g.scale_offset + ((sm * (sk / 256) + s.column / 256) * src_rows + sl) * 4,
                     d.scale_offset +
                         ((dm * (dk / 256) + s.destination_column / 256) * dst_rows + dl) * 4,
                     chunk * 4, s.columns / 256, src_rows * 4, dst_rows * 4);
                row += chunk;
            }
            continue;
        }
        if (layout == QuantLayout::RowScale) {
            const bool is_4bit = (g.format == QType::INT4_ROW_FP32);
            if (is_4bit && ((s.column % 2) != 0 || (s.columns % 2) != 0 ||
                            (s.destination_column % 2) != 0)) {
                throw ArtifactError("4-bit row-scaled selection requires even column boundaries");
            }
            const auto src_col = is_4bit ? (s.column / 2) : s.column;
            const auto dst_col = is_4bit ? (s.destination_column / 2) : s.destination_column;
            const auto cols_b  = is_4bit ? (s.columns / 2) : s.columns;
            copy(s.row * g.code_bytes_per_row + src_col,
                 s.destination_row * d.code_bytes_per_row + dst_col, cols_b, s.rows,
                 g.code_bytes_per_row, d.code_bytes_per_row);
            if (s.destination_column != 0 || s.columns != dk) {
                throw ArtifactError("row-scaled assembly requires complete destination rows");
            }
            const auto sw = g.scale_word_bytes;
            copy(g.scale_offset + s.row * sw, d.scale_offset + s.destination_row * sw, s.rows * sw,
                 1, 0, 0);
            continue;
        }
        const auto group = d.group_size;
        const bool full_columns =
            s.column == 0 && s.columns == sk && s.destination_column == 0 && dk == sk;
        const auto block_rows = is_nvfp4(layout) ? 64 : d.scale_block_rows;
        if (s.row % block_rows || s.rows % block_rows || s.destination_row % block_rows ||
            (!full_columns &&
             (s.column % group || s.columns % group || s.destination_column % group)) ||
            (is_nvfp4(layout) && (s.column % 64 || s.columns % 64 || s.destination_column % 64))) {
            throw ArtifactError("encoded selection splits a scale block");
        }
        const auto groups = full_columns ? g.padded_columns / group : s.columns / group;
        const auto plane  = [&](std::uint64_t source_base, std::uint64_t destination_base,
                                std::uint64_t source_row, std::uint64_t destination_row) {
            const auto word = source_row / (g.padded_columns / group);
            copy(source_base + s.row * source_row + s.column / group * word,
                 destination_base + s.destination_row * destination_row +
                     s.destination_column / group * word,
                 groups * word, s.rows, source_row, destination_row);
        };
        plane(0, 0, g.code_bytes_per_row, d.code_bytes_per_row);
        if (g.high_bytes) {
            plane(g.high_offset, d.high_offset, g.high_bytes_per_row, d.high_bytes_per_row);
        }
        if (is_nvfp4(layout)) {
            for (std::uint64_t row = 0; row < s.rows;) {
                const auto sr = s.row + row;
                const auto dr = s.destination_row + row;
                if (sr % 128 == 0 && dr % 128 == 0 && s.rows - row >= 128) {
                    const auto tiles = (s.rows - row) / 128;
                    copy(g.scale_offset + (sr / 128 * (sk / 64) + s.column / 64) * 512,
                         d.scale_offset + (dr / 128 * (dk / 64) + s.destination_column / 64) * 512,
                         s.columns / 64 * 512, tiles, sk / 64 * 512, dk / 64 * 512);
                    row += tiles * 128;
                } else {
                    copy(g.scale_offset + (sr / 128 * (sk / 64) + s.column / 64) * 512 +
                             sr % 128 / 32 * 4,
                         d.scale_offset + (dr / 128 * (dk / 64) + s.destination_column / 64) * 512 +
                             dr % 128 / 32 * 4,
                         8, s.columns / 64 * 32, 16, 16);
                    row += 64;
                }
            }
            const auto source_rows = g.shape[g.shape.size() - 2];
            const auto target_rows = d.shape[d.shape.size() - 2];
            for (std::uint64_t row = 0; row < s.rows;) {
                const auto sr            = s.row + row;
                const auto dr            = s.destination_row + row;
                const auto source_matrix = sr / source_rows;
                const auto target_matrix = dr / target_rows;
                const auto origin        = std::pair{s.object, source_matrix};
                auto& matrix_scale       = matrix_scales[target_matrix];
                if (matrix_scale && *matrix_scale != origin) {
                    throw ArtifactError("NVFP4 assembly mixes matrix scale domains");
                }
                if (!matrix_scale) {
                    copy(g.matrix_scale_offset + source_matrix * 4,
                         d.matrix_scale_offset + target_matrix * 4, 4, 1, 0, 0);
                }
                matrix_scale = origin;
                row += std::min(
                    {s.rows - row, source_rows - sr % source_rows, target_rows - dr % target_rows});
            }
        } else if (refine) {
            for (std::uint64_t row = 0; row < s.rows; row += 64) {
                for (std::uint64_t parity = 0; parity < 2 && parity < groups; ++parity) {
                    copy(g.scale_offset + (s.row + row) / 128 * g.scale_row_bytes +
                             (s.column + parity * 64) / 128 * 2,
                         d.scale_offset + (s.destination_row + row) / 64 * d.scale_row_bytes +
                             (s.destination_column / 64 + parity) * 2,
                         2, (groups - parity + 1) / 2, 2, 4);
                }
            }
        } else {
            const auto scale_word = g.scale_row_bytes / (g.padded_columns / group);
            copy(g.scale_offset + s.row / block_rows * g.scale_row_bytes +
                     s.column / group * scale_word,
                 d.scale_offset + s.destination_row / block_rows * d.scale_row_bytes +
                     s.destination_column / group * scale_word,
                 groups * scale_word, s.rows / block_rows, g.scale_row_bytes, d.scale_row_bytes);
        }
    }
    if (covered != d.elements) {
        throw ArtifactError("encoded selection does not cover destination");
    }
    return out;
}

} // namespace ninfer::artifact
