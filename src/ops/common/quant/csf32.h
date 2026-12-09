#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/core/weight_view.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::common {

// Pure-CPU Csf32 (csf_32x2_v1) scale codec matching src/core/weight_view.cpp bit-for-bit.
// Decodes a complete matrix [rows, k] (rows % 32 == 0, k % 16 == 0) into row-major
// E4M3FN scale bytes [rows, k / 16].
inline void csf32_decode_matrix_scales(const Csf32ScaleView& view, std::uint8_t* dst_row_major) {
    if (!view.bases || !view.nibbles || !view.offsets || !view.page_bases || !dst_row_major) {
        throw std::invalid_argument("csf32_decode_matrix_scales: null plane pointer");
    }
    const std::uint64_t rows    = view.rows;
    const std::uint64_t columns = view.columns;
    if (rows == 0 || (rows % 32) != 0 || columns == 0) {
        throw std::invalid_argument("csf32_decode_matrix_scales: invalid matrix scale dimensions");
    }
    const std::uint64_t row_blocks = rows / 32;
    const std::uint64_t pairs      = (columns + 1) / 2;
    const std::uint64_t blocks     = row_blocks * pairs;

    for (std::uint64_t ordinal = 0; ordinal < blocks; ++ordinal) {
        const std::uint64_t row_tile  = ordinal / (4 * pairs);
        const std::uint64_t local     = ordinal % (4 * pairs);
        const std::uint64_t tile_rows = std::min<std::uint64_t>(4, row_blocks - row_tile * 4);
        const std::uint64_t pair =
            (local / (2 * tile_rows)) * 2 + (local % (2 * tile_rows)) / tile_rows;
        const std::uint64_t row_block = row_tile * 4 + (local % tile_rows);
        const std::uint64_t col0      = pair * 2;
        const std::uint64_t width     = std::min<std::uint64_t>(2, columns - col0);
        const std::uint64_t tile      = row_tile * ((pairs + 1) / 2) + pair / 2;
        const std::uint64_t page      = tile / 32;
        const std::uint64_t nib_off =
            (row_tile * 128 * columns + pair * 64 * tile_rows + (row_block % 4) * 32 * width) / 2;
        const std::uint64_t row0 = row_block * 32;

        for (std::uint64_t lane = 0; lane < 32; ++lane) {
            const std::uint64_t r     = row0 + lane;
            const std::uint8_t base   = view.bases[view.row_begin + r];
            const std::uint8_t packed = view.nibbles[nib_off + (width == 2 ? lane : lane / 2)];
            const std::uint8_t lo_nib =
                static_cast<std::uint8_t>((packed >> (width == 2 ? 0 : (lane & 1) * 4)) & 0x0FU);
            dst_row_major[r * columns + col0] = static_cast<std::uint8_t>(base + lo_nib);
            if (width == 2) {
                const std::uint8_t hi_nib = static_cast<std::uint8_t>((packed >> 4) & 0x0FU);
                dst_row_major[r * columns + col0 + 1] = static_cast<std::uint8_t>(base + hi_nib);
            }
        }

        const std::uint64_t off_idx = ordinal + page;
        const std::uint32_t begin   = view.offsets[off_idx];
        const std::uint32_t end     = view.offsets[off_idx + 1];
        if (begin < end) {
            if (!view.exceptions) {
                throw std::invalid_argument("csf32_decode_matrix_scales: missing exceptions plane");
            }
            const std::uint64_t page_base_elems = static_cast<std::uint64_t>(view.page_bases[page]) / 2;
            for (std::uint32_t idx = begin; idx < end; ++idx) {
                const std::uint16_t rec  = view.exceptions[page_base_elems + idx];
                const std::uint64_t pos  = rec & 0xFFU;
                const std::uint64_t lane = pos / 2;
                const std::uint64_t c    = pos & 1U;
                const std::uint8_t val   = static_cast<std::uint8_t>(rec >> 8);
                dst_row_major[(row0 + lane) * columns + col0 + c] = val;
            }
        }
    }
}

// Encodes E matrices of row-major E4M3FN scales [E, rows, k / 16] into contiguous Csf32 planes
// matching weight_storage_geometry(QType::NVFP4_MUL, QuantLayout::Csf32, {E, rows, k}, {exc}).
struct Csf32EncodedBank {
    std::vector<std::uint8_t> bases;
    std::vector<std::uint8_t> nibbles;
    std::vector<std::uint16_t> offsets;
    std::vector<std::uint32_t> page_bases;
    std::vector<std::uint16_t> exceptions;
};

inline Csf32EncodedBank csf32_encode_bank_scales(std::uint64_t matrices, std::uint64_t rows,
                                                 std::uint64_t k,
                                                 const std::uint8_t* src_row_major) {
    if (matrices == 0 || rows == 0 || (rows % 32) != 0 || k == 0 || (k % 16) != 0) {
        throw std::invalid_argument("csf32_encode_bank_scales: invalid dimensions");
    }
    const std::uint64_t columns    = k / 16;
    const std::uint64_t row_blocks = rows / 32;
    const std::uint64_t pairs      = (columns + 1) / 2;
    const std::uint64_t blocks     = row_blocks * pairs;
    const std::uint64_t tile_cols  = (pairs + 1) / 2;
    const std::uint64_t tiles      = ((row_blocks + 3) / 4) * tile_cols;
    const std::uint64_t pages      = (tiles + 31) / 32;
    const std::uint64_t offs_per_m = blocks + pages;
    const std::uint64_t nib_per_m  = (rows * columns) / 2;

    Csf32EncodedBank out;
    out.bases.resize(matrices * rows, 0);
    out.nibbles.resize(matrices * nib_per_m, 0);
    out.offsets.resize(matrices * offs_per_m, 0);
    out.page_bases.resize(matrices * pages, 0);

    for (std::uint64_t m = 0; m < matrices; ++m) {
        const std::uint8_t* mat_src = src_row_major + m * rows * columns;
        std::uint8_t* mat_bases     = out.bases.data() + m * rows;
        std::uint8_t* mat_nibbles   = out.nibbles.data() + m * nib_per_m;
        std::uint16_t* mat_offsets  = out.offsets.data() + m * offs_per_m;
        std::uint32_t* mat_pbases   = out.page_bases.data() + m * pages;

        // Choose base[r] as the 25th percentile (or min) of row r to minimize exceptions while
        // keeping realistic exception tails when dynamic range exceeds 15.
        std::vector<std::uint8_t> row_vals(columns);
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::copy_n(mat_src + r * columns, columns, row_vals.begin());
            std::sort(row_vals.begin(), row_vals.end());
            mat_bases[r] = row_vals[columns / 8];
        }

        std::uint64_t cur_page     = static_cast<std::uint64_t>(-1);
        std::uint32_t page_exc_cnt = 0;
        for (std::uint64_t ordinal = 0; ordinal < blocks; ++ordinal) {
            const std::uint64_t row_tile  = ordinal / (4 * pairs);
            const std::uint64_t local     = ordinal % (4 * pairs);
            const std::uint64_t tile_rows = std::min<std::uint64_t>(4, row_blocks - row_tile * 4);
            const std::uint64_t pair =
                (local / (2 * tile_rows)) * 2 + (local % (2 * tile_rows)) / tile_rows;
            const std::uint64_t row_block = row_tile * 4 + (local % tile_rows);
            const std::uint64_t col0      = pair * 2;
            const std::uint64_t width     = std::min<std::uint64_t>(2, columns - col0);
            const std::uint64_t tile      = row_tile * tile_cols + pair / 2;
            const std::uint64_t page      = tile / 32;
            const std::uint64_t nib_off =
                (row_tile * 128 * columns + pair * 64 * tile_rows + (row_block % 4) * 32 * width) / 2;
            const std::uint64_t row0 = row_block * 32;

            if (page != cur_page) {
                if (cur_page != static_cast<std::uint64_t>(-1)) {
                    mat_offsets[ordinal + cur_page] = static_cast<std::uint16_t>(page_exc_cnt);
                }
                cur_page           = page;
                page_exc_cnt       = 0;
                mat_pbases[page]   = static_cast<std::uint32_t>(out.exceptions.size() * 2);
            }
            mat_offsets[ordinal + page] = static_cast<std::uint16_t>(page_exc_cnt);

            for (std::uint64_t lane = 0; lane < 32; ++lane) {
                const std::uint64_t r    = row0 + lane;
                const std::uint8_t base  = mat_bases[r];
                const std::uint8_t s0    = mat_src[r * columns + col0];
                std::uint8_t n0          = 0;
                if (s0 >= base && (s0 - base) <= 15) {
                    n0 = static_cast<std::uint8_t>(s0 - base);
                } else {
                    const std::uint16_t rec = static_cast<std::uint16_t>((std::uint16_t(s0) << 8) |
                                                                         static_cast<std::uint16_t>(lane * 2));
                    out.exceptions.push_back(rec);
                    ++page_exc_cnt;
                }
                std::uint8_t n1 = 0;
                if (width == 2) {
                    const std::uint8_t s1 = mat_src[r * columns + col0 + 1];
                    if (s1 >= base && (s1 - base) <= 15) {
                        n1 = static_cast<std::uint8_t>(s1 - base);
                    } else {
                        const std::uint16_t rec = static_cast<std::uint16_t>(
                            (std::uint16_t(s1) << 8) | static_cast<std::uint16_t>(lane * 2 + 1));
                        out.exceptions.push_back(rec);
                        ++page_exc_cnt;
                    }
                    mat_nibbles[nib_off + lane] = static_cast<std::uint8_t>(n0 | (n1 << 4));
                } else {
                    if ((lane & 1U) == 0U) {
                        mat_nibbles[nib_off + lane / 2] = n0;
                    } else {
                        mat_nibbles[nib_off + lane / 2] =
                            static_cast<std::uint8_t>(mat_nibbles[nib_off + lane / 2] | (n0 << 4));
                    }
                }
            }
        }
        if (cur_page != static_cast<std::uint64_t>(-1)) {
            mat_offsets[blocks + cur_page] = static_cast<std::uint16_t>(page_exc_cnt);
        }
    }
    return out;
}


// Zero-allocation host decode of one 32-row x 2-col Csf32 scale block into out_32x2[32][2].
inline void csf32_decode_block_32x2_host(const Csf32ScaleView& view, std::uint64_t row32,
                                         std::uint64_t col2,
                                         std::uint8_t (&out_32x2)[32][2]) noexcept {
    const std::uint64_t rows       = view.rows;
    const std::uint64_t columns    = view.columns;
    const std::uint64_t abs_row    = row32 + view.row_begin;
    const std::uint64_t row_block  = abs_row >> 5;
    const std::uint64_t row_tile   = row_block >> 2;
    const std::uint64_t pair       = col2 >> 1;
    const std::uint64_t pairs      = (columns + 1ULL) >> 1;
    const std::uint64_t tile_rows  = std::min<std::uint64_t>(4ULL, (rows >> 5) - (row_tile << 2));
    const std::uint64_t width      = std::min<std::uint64_t>(2ULL, columns - col2);
    const std::uint64_t ordinal =
        row_tile * 4ULL * pairs + (pair / 2ULL) * 2ULL * tile_rows + (pair & 1ULL) * tile_rows +
        (row_block & 3ULL);
    const std::uint64_t page = (row_tile * ((pairs + 1ULL) >> 1) + (pair >> 1)) >> 5;
    const std::uint64_t nib_off =
        ((columns & 1ULL) == 0ULL)
            ? (ordinal * 32ULL)
            : (row_tile * 64ULL * columns + pair * 32ULL * tile_rows +
               (row_block & 3ULL) * 16ULL * width);

    for (std::uint64_t lane = 0; lane < 32ULL; ++lane) {
        const std::uint8_t base   = view.bases[abs_row + lane];
        const std::uint8_t packed = view.nibbles[nib_off + (width == 2ULL ? lane : (lane >> 1))];
        const std::uint8_t lo =
            static_cast<std::uint8_t>(base + ((packed >> (width == 2ULL ? 0 : (lane & 1ULL) * 4)) & 0x0FU));
        out_32x2[lane][0] = lo;
        out_32x2[lane][1] = (width == 2ULL) ? static_cast<std::uint8_t>(base + (packed >> 4)) : 0U;
    }

    const std::uint32_t begin = view.offsets[ordinal + page];
    const std::uint32_t end   = view.offsets[ordinal + page + 1];
    if (begin < end && view.exceptions) {
        const std::uint64_t pbase = static_cast<std::uint64_t>(view.page_bases[page]) >> 1;
        for (std::uint32_t idx = begin; idx < end; ++idx) {
            const std::uint16_t rec        = view.exceptions[pbase + idx];
            const std::uint32_t pos        = rec & 0xFFU;
            out_32x2[pos >> 1][pos & 1U]   = static_cast<std::uint8_t>(rec >> 8);
        }
    }
}

} // namespace ninfer::ops::common
