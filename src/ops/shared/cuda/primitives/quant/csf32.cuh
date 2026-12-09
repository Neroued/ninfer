#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ops/common/quant/nvfp4.h"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cstdint>

namespace ninfer::ops::common {

namespace csf32_dev {

__device__ __forceinline__ unsigned lane_id() {
    unsigned lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}

template <class T>
__device__ __forceinline__ const T* byte_advance(const T* ptr, std::uint64_t byte_offset) {
    return reinterpret_cast<const T*>(reinterpret_cast<const std::byte*>(ptr) + byte_offset);
}

struct BlockLoc {
    std::uint64_t nibbles;
    std::uint64_t offset;
    std::uint64_t page;
    unsigned row;
    unsigned columns;
};

// Fully runtime-general Csf32 block locator (supports arbitrary rows % 32 == 0, cols = K / 16).
__device__ __forceinline__ BlockLoc locate_block(const Csf32ScaleView& src, unsigned row,
                                                 unsigned col) {
    const unsigned rows      = static_cast<unsigned>(src.rows);
    const unsigned columns   = static_cast<unsigned>(src.columns);
    const unsigned abs_row   = row + static_cast<unsigned>(src.row_begin);
    const unsigned row_block = abs_row >> 5;
    const unsigned row_tile  = row_block >> 2;
    const unsigned pair      = col >> 1;
    const unsigned pairs     = (columns + 1U) >> 1;
    const unsigned tile_rows = min(4U, (rows >> 5) - (row_tile << 2));
    const unsigned width     = min(2U, columns - col);
    const std::uint64_t ordinal =
        static_cast<std::uint64_t>(row_tile) * 4ULL * pairs +
        static_cast<std::uint64_t>(pair / 2) * 2ULL * tile_rows +
        static_cast<std::uint64_t>(pair & 1U) * tile_rows + (row_block & 3U);
    const std::uint64_t page =
        (static_cast<std::uint64_t>(row_tile) * ((pairs + 1U) >> 1) + (pair >> 1)) >> 5;
    const std::uint64_t packed =
        ((columns & 1U) == 0U)
            ? (ordinal * 32ULL)
            : (static_cast<std::uint64_t>(row_tile) * 64ULL * columns +
               static_cast<std::uint64_t>(pair) * 32ULL * tile_rows +
               static_cast<std::uint64_t>(row_block & 3U) * 16ULL * width);
    return {packed, ordinal + page, page, abs_row, width};
}

// Warp-cooperative decode of one 32-row x 2-scale-col Csf32 block into a 32x2 SMEM tile
// (dst_row_stride is byte stride between consecutive rows in destination, e.g. kStep/16).
__device__ __forceinline__ void decode_block_32x2_to_linear(const Csf32ScaleView& src,
                                                            unsigned row32, unsigned col2,
                                                            std::uint8_t* dst_base,
                                                            unsigned dst_row_stride) {
    const unsigned lane = lane_id();
    const BlockLoc b    = locate_block(src, row32, col2);
    const unsigned base = src.bases[b.row + lane];
    const unsigned pack = src.nibbles[b.nibbles + (b.columns == 2U ? lane : (lane >> 1))];
    const unsigned lo   = base + ((pack >> (b.columns == 2U ? 0U : ((lane & 1U) << 2))) & 15U);
    dst_base[lane * dst_row_stride] = static_cast<std::uint8_t>(lo);
    if (b.columns == 2U) {
        const unsigned hi                   = base + (pack >> 4);
        dst_base[lane * dst_row_stride + 1] = static_cast<std::uint8_t>(hi);
    }
    const unsigned begin = src.offsets[b.offset];
    const unsigned end   = src.offsets[b.offset + 1];
    if (begin != end) {
        __syncwarp(0xFFFFFFFFU);
        const auto* exc = src.exceptions + (static_cast<std::uint64_t>(src.page_bases[b.page]) >> 1);
        for (unsigned idx = begin + lane; idx < end; idx += 32U) {
            const unsigned rec = exc[idx];
            const unsigned pos = rec & 255U;
            dst_base[(pos >> 1) * dst_row_stride + (pos & 1U)] =
                static_cast<std::uint8_t>(rec >> 8);
        }
        __syncwarp(0xFFFFFFFFU);
    }
}

// Decode a single scale byte for (row, group) without warp cooperation (used by scalar/decode fallbacks).
__device__ __forceinline__ std::uint8_t decode_single_scale(const Csf32ScaleView& src,
                                                            unsigned row, unsigned group) {
    const unsigned row32 = row & ~31U;
    const unsigned lane  = row & 31U;
    const unsigned col2  = group & ~1U;
    const unsigned c     = group & 1U;
    const BlockLoc b     = locate_block(src, row32, col2);
    const unsigned begin = src.offsets[b.offset];
    const unsigned end   = src.offsets[b.offset + 1];
    if (begin != end) {
        const auto* exc = src.exceptions + (static_cast<std::uint64_t>(src.page_bases[b.page]) >> 1);
        const unsigned target = (lane << 1) | c;
        for (unsigned idx = begin; idx < end; ++idx) {
            const unsigned rec = exc[idx];
            if ((rec & 255U) == target) { return static_cast<std::uint8_t>(rec >> 8); }
        }
    }
    const unsigned base = src.bases[b.row + lane];
    const unsigned pack = src.nibbles[b.nibbles + (b.columns == 2U ? lane : (lane >> 1))];
    const unsigned nib =
        (b.columns == 2U) ? ((pack >> (c << 2)) & 15U) : ((pack >> ((lane & 1U) << 2)) & 15U);
    return static_cast<std::uint8_t>(base + nib);
}

__device__ __forceinline__ Csf32ScaleView expert_csf_view(const Csf32BankDeviceView& bank,
                                                          std::uint64_t physical) {
    Csf32ScaleView v = bank.first;
    v.bases          = byte_advance(v.bases, physical * bank.bases_stride);
    v.nibbles        = byte_advance(v.nibbles, physical * bank.nibbles_stride);
    v.offsets        = byte_advance(v.offsets, physical * bank.offsets_stride);
    v.page_bases     = byte_advance(v.page_bases, physical * bank.page_bases_stride);
    return v;
}

} // namespace csf32_dev
} // namespace ninfer::ops::common
