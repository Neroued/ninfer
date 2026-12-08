#pragma once

#include "ninfer/context/types.h"
#include "ops/common/attention/operands.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {

struct PagedKvDeviceDesc {
    std::uint8_t* arena_base   = nullptr;
    const void* page_table     = nullptr; // I32 PageOffset256::raw (DeviceResident) or I64 (HostDirect)
    std::size_t k_data_off     = 0;
    std::size_t v_data_off     = 0;
    std::size_t k_scale_off    = 0;
    std::size_t v_scale_off    = 0;
    std::uint32_t block_tokens = 64;
    std::uint32_t page_shift   = 6;
    std::uint32_t page_mask    = 63;
    std::uint32_t max_pages    = 0;
    std::uint32_t swa_blocks   = 0;
    std::uint32_t cp_rank      = 0;
    std::uint32_t cp_size      = 1;
    bool host_direct           = false;
    bool v_is_f16              = true;
};

inline PagedKvDeviceDesc make_paged_kv_desc(const PagedKvTrackView& track,
                                            const common::ResolvedKvPlanes& kv) noexcept {
    std::uint32_t shift = 0;
    std::uint32_t bt    = kv.block_tokens;
    while (bt > 1U) {
        bt >>= 1U;
        ++shift;
    }
    return PagedKvDeviceDesc{
        .arena_base   = reinterpret_cast<std::uint8_t*>(track.arena_base.data),
        .page_table   = track.page_table.data,
        .k_data_off   = kv.k_data_off,
        .v_data_off   = kv.v_data_off,
        .k_scale_off  = kv.k_scale_off,
        .v_scale_off  = kv.v_scale_off,
        .block_tokens = kv.block_tokens,
        .page_shift   = shift,
        .page_mask    = kv.block_tokens - 1U,
        .max_pages    = kv.max_pages,
        .swa_blocks   = kv.swa_blocks,
        .cp_rank      = kv.cp_rank,
        .cp_size      = kv.cp_size,
        .host_direct  = kv.host_direct,
        .v_is_f16     = kv.codec == common::KvCodecKind::Bf16F16,
    };
}

#if defined(__CUDACC__)
// Resolve physical byte offset inside arena_base for a local page index (after CP division).
// Returns context::kInvalidByteOffset if page is unmapped.
template <bool HostDirect, bool PagedSwa>
__device__ __forceinline__ std::uint64_t
resolve_local_page_offset(const PagedKvDeviceDesc& desc, std::int32_t table_row,
                          std::uint32_t local_page) {
    const std::uint32_t slot =
        PagedSwa ? (local_page % desc.swa_blocks) : local_page;
    if (slot >= desc.max_pages) { return context::kInvalidByteOffset; }
    const std::int64_t idx =
        static_cast<std::int64_t>(table_row) * static_cast<std::int64_t>(desc.max_pages) + slot;
    if constexpr (HostDirect) {
        return static_cast<std::uint64_t>(
            __ldg(static_cast<const std::int64_t*>(desc.page_table) + idx));
    } else {
        const std::uint32_t raw =
            __ldg(static_cast<const std::uint32_t*>(desc.page_table) + idx);
        if (raw == context::PageOffset256::kInvalidRaw) { return context::kInvalidByteOffset; }
        return static_cast<std::uint64_t>(raw) << 8;
    }
}

// Runtime dispatch wrapper for general kernels.
__device__ __forceinline__ std::uint64_t
resolve_logical_page_offset_any(const PagedKvDeviceDesc& desc, std::int32_t table_row,
                                std::uint32_t logical_page) {
    if (desc.cp_size > 1U) {
        if ((logical_page % desc.cp_size) != desc.cp_rank) { return context::kInvalidByteOffset; }
        logical_page /= desc.cp_size;
    }
    const std::uint32_t slot =
        desc.swa_blocks > 0U ? (logical_page % desc.swa_blocks) : logical_page;
    if (slot >= desc.max_pages) { return context::kInvalidByteOffset; }
    const std::int64_t idx =
        static_cast<std::int64_t>(table_row) * static_cast<std::int64_t>(desc.max_pages) + slot;
    if (desc.host_direct) {
        return static_cast<std::uint64_t>(
            __ldg(static_cast<const std::int64_t*>(desc.page_table) + idx));
    }
    const std::uint32_t raw = __ldg(static_cast<const std::uint32_t*>(desc.page_table) + idx);
    if (raw == context::PageOffset256::kInvalidRaw) { return context::kInvalidByteOffset; }
    return static_cast<std::uint64_t>(raw) << 8;
}
#endif // __CUDACC__

struct CyclicRingDeviceDesc {
    const std::uint8_t* arena_base  = nullptr;
    const std::int64_t* src_offsets = nullptr;
    std::size_t k_field_off         = 0;
    std::size_t v_field_off         = 0;
    std::uint32_t capacity          = 0;
    std::uint32_t padded_capacity   = 0;
    std::uint32_t cap_mask          = 0; // capacity - 1 iff power-of-two, else 0
    bool v_is_f16                   = true;
};

inline CyclicRingDeviceDesc make_cyclic_ring_desc(const CyclicKvRingView& ctx,
                                                  const common::ValidatedCyclicSwaOperands& v) noexcept {
    const bool pow2 = (ctx.capacity > 0U) && ((ctx.capacity & (ctx.capacity - 1U)) == 0U);
    return CyclicRingDeviceDesc{
        .arena_base      = reinterpret_cast<const std::uint8_t*>(ctx.state.arena_base.data),
        .src_offsets     = static_cast<const std::int64_t*>(ctx.state.src_offsets.data),
        .k_field_off     = v.k_field_off,
        .v_field_off     = v.v_field_off,
        .capacity        = ctx.capacity,
        .padded_capacity = ctx.padded_capacity,
        .cap_mask        = pow2 ? (ctx.capacity - 1U) : 0U,
        .v_is_f16        = v.v_is_f16,
    };
}

} // namespace ninfer::ops::sm12x_attn
