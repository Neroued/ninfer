#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/eplb/types.h"
#include "ninfer/ops/moe/types.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

inline constexpr std::uint32_t kEpFp8GroupSize = 128;

// Wire activation encoding for EP Dispatch payloads.
// Fp8E4m3 uses per-128-element dynamic FP8 E4M3FN quantization + FP32 group scales,
// cutting Dispatch wire bandwidth by ~48% while preserving block-scaled precision.
enum class EpWireFormat : std::uint8_t {
    Bf16    = 0,
    Fp8E4m3 = 1,
};

struct EpWireRoute {
    std::uint32_t unique_u = 0;
    std::int32_t expert    = 0;
    float weight           = 0.0F;
};
static_assert(sizeof(EpWireRoute) == 12);

struct alignas(16) EpWireHeader {
    std::uint32_t unique_count = 0;
    std::uint32_t route_count  = 0;
    std::uint32_t wire_format  = 0;
    std::uint32_t pad1         = 0;
};
static_assert(sizeof(EpWireHeader) == 16);

[[nodiscard]] constexpr std::size_t ep_align16(std::size_t n) noexcept {
    return (n + 15U) & ~std::size_t(15U);
}

[[nodiscard]] constexpr std::size_t ep_align64(std::size_t n) noexcept {
    return (n + 63U) & ~std::size_t(63U);
}

[[nodiscard]] constexpr std::size_t ep_align256(std::size_t n) noexcept {
    return (n + 255U) & ~std::size_t(255U);
}

[[nodiscard]] constexpr std::size_t
ep_wire_token_bytes(std::uint32_t hidden, EpWireFormat format = EpWireFormat::Bf16) noexcept {
    if (format == EpWireFormat::Fp8E4m3) {
        const std::size_t groups = (std::size_t(hidden) + kEpFp8GroupSize - 1U) / kEpFp8GroupSize;
        return ep_align16(ep_align16(std::size_t(hidden)) + groups * sizeof(float));
    }
    return std::size_t(hidden) * 2U;
}

// Dynamic peer-count device metadata layout (no static kEpMaxPeers cap; scales to arbitrary ep_size).
struct EpDispatchMetaLayout {
    std::uint32_t ep_size                = 0;
    std::size_t send_unique_off          = 0; // u32[ep_size]
    std::size_t send_routes_off          = 0; // u32[ep_size]
    std::size_t recv_unique_off          = 0; // u32[ep_size]
    std::size_t recv_routes_off          = 0; // u32[ep_size]
    std::size_t unique_offsets_off       = 0; // u32[ep_size + 1]
    std::size_t route_offsets_off        = 0; // u32[ep_size + 1]
    std::size_t peer_route_cursor_off    = 0; // u32[ep_size]
    std::size_t dispatch_send_bytes_off  = 0; // u64[ep_size]
    std::size_t dispatch_recv_bytes_off  = 0; // u64[ep_size]
    std::size_t combine_send_bytes_off   = 0; // u64[ep_size]
    std::size_t combine_send_offsets_off = 0; // u64[ep_size]
    std::size_t combine_recv_bytes_off   = 0; // u64[ep_size]
    std::size_t live_recv_tokens_off     = 0; // i32[1]
    std::size_t overflow_flag_off        = 0; // u32[1]
    std::size_t total_bytes              = 0; // 256B-aligned
};

[[nodiscard]] constexpr EpDispatchMetaLayout
plan_ep_dispatch_meta(std::uint32_t ep_size) noexcept {
    EpDispatchMetaLayout l{};
    l.ep_size = ep_size;
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) constexpr noexcept {
        const std::size_t cur = off;
        off = ep_align64(off + bytes);
        return cur;
    };
    const std::size_t p_u32  = std::size_t(ep_size) * sizeof(std::uint32_t);
    const std::size_t p1_u32 = std::size_t(ep_size + 1U) * sizeof(std::uint32_t);
    const std::size_t p_u64  = std::size_t(ep_size) * sizeof(std::uint64_t);

    l.send_unique_off          = alloc(p_u32);
    l.send_routes_off          = alloc(p_u32);
    l.recv_unique_off          = alloc(p_u32);
    l.recv_routes_off          = alloc(p_u32);
    l.unique_offsets_off       = alloc(p1_u32);
    l.route_offsets_off        = alloc(p1_u32);
    l.peer_route_cursor_off    = alloc(p_u32);
    l.dispatch_send_bytes_off  = alloc(p_u64);
    l.dispatch_recv_bytes_off  = alloc(p_u64);
    l.combine_send_bytes_off   = alloc(p_u64);
    l.combine_send_offsets_off = alloc(p_u64);
    l.combine_recv_bytes_off   = alloc(p_u64);
    l.live_recv_tokens_off     = alloc(sizeof(std::int32_t));
    l.overflow_flag_off        = alloc(sizeof(std::uint32_t));
    l.total_bytes              = ep_align256(off);
    return l;
}

// Trivially copyable device-side metadata pointers bound into a single contiguous slab.
struct EpDispatchMetaView {
    std::uint32_t ep_size                = 0;
    std::uint32_t* send_unique           = nullptr;
    std::uint32_t* send_routes           = nullptr;
    std::uint32_t* recv_unique           = nullptr;
    std::uint32_t* recv_routes           = nullptr;
    std::uint32_t* unique_offsets        = nullptr;
    std::uint32_t* route_offsets         = nullptr;
    std::uint32_t* peer_route_cursor     = nullptr;
    std::uint64_t* dispatch_send_bytes   = nullptr;
    std::uint64_t* dispatch_recv_bytes   = nullptr;
    std::uint64_t* combine_send_bytes    = nullptr;
    std::uint64_t* combine_send_offsets  = nullptr;
    std::uint64_t* combine_recv_bytes    = nullptr;
    std::int32_t* live_recv_tokens       = nullptr; // Bind into TokenValidity::active_limit via live_recv_tokens_tensor()
    std::uint32_t* overflow_flag         = nullptr;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return ep_size > 0 && send_unique != nullptr && dispatch_send_bytes != nullptr &&
               live_recv_tokens != nullptr;
    }

    [[nodiscard]] Tensor live_recv_tokens_tensor(std::int32_t device_id) const noexcept {
        return live_recv_tokens != nullptr
                   ? Tensor(live_recv_tokens, MemoryKind::Device, device_id, DType::I32, {1})
                   : Tensor{};
    }
};

[[nodiscard]] inline EpDispatchMetaView
bind_ep_dispatch_meta(void* device_slab, const EpDispatchMetaLayout& layout) noexcept {
    EpDispatchMetaView v{};
    if (device_slab == nullptr || layout.ep_size == 0) { return v; }
    auto* base = static_cast<std::byte*>(device_slab);
    v.ep_size                = layout.ep_size;
    v.send_unique            = reinterpret_cast<std::uint32_t*>(base + layout.send_unique_off);
    v.send_routes            = reinterpret_cast<std::uint32_t*>(base + layout.send_routes_off);
    v.recv_unique            = reinterpret_cast<std::uint32_t*>(base + layout.recv_unique_off);
    v.recv_routes            = reinterpret_cast<std::uint32_t*>(base + layout.recv_routes_off);
    v.unique_offsets         = reinterpret_cast<std::uint32_t*>(base + layout.unique_offsets_off);
    v.route_offsets          = reinterpret_cast<std::uint32_t*>(base + layout.route_offsets_off);
    v.peer_route_cursor      = reinterpret_cast<std::uint32_t*>(base + layout.peer_route_cursor_off);
    v.dispatch_send_bytes    = reinterpret_cast<std::uint64_t*>(base + layout.dispatch_send_bytes_off);
    v.dispatch_recv_bytes    = reinterpret_cast<std::uint64_t*>(base + layout.dispatch_recv_bytes_off);
    v.combine_send_bytes     = reinterpret_cast<std::uint64_t*>(base + layout.combine_send_bytes_off);
    v.combine_send_offsets   = reinterpret_cast<std::uint64_t*>(base + layout.combine_send_offsets_off);
    v.combine_recv_bytes     = reinterpret_cast<std::uint64_t*>(base + layout.combine_recv_bytes_off);
    v.live_recv_tokens       = reinterpret_cast<std::int32_t*>(base + layout.live_recv_tokens_off);
    v.overflow_flag          = reinterpret_cast<std::uint32_t*>(base + layout.overflow_flag_off);
    return v;
}

// Use the static disjoint placement unless a layer supplies EPLB headers and owner ranks.
struct EpOwnerMap {
    const std::int32_t* primary_owner             = nullptr; // Device I32[E]
    const eplb::EplbA2aHeader* a2a_headers        = nullptr; // Device [E]
    const std::uint16_t* a2a_owner_ranks          = nullptr; // Device U16[sum(max_r)]
    const std::uint32_t* global_active_tokens_dev = nullptr;
    std::uint32_t global_token_offset             = 0;
};

// Observe complete source routes before EP redistribution. Empty sources only pad the sample.
// The packet overload reads the same IDs from the opaque per-token encoding.
struct MoeTokenPacket;
void observe_moe_routes(const std::int32_t* route_ids, std::uint32_t tokens, std::uint32_t top_k,
                        std::uint32_t experts, TokenValidity validity, MoeHitCounter hit_counter,
                        const ExecutionView& exec);
void observe_moe_routes(const MoeTokenPacket& packet, std::uint32_t tokens, std::uint32_t experts,
                        TokenValidity validity, MoeHitCounter hit_counter, const ExecutionView& exec);

// Varlen sources count only their owned range. A replicated source may sample the full
// batch even when its dispatch partition contains fewer than four tokens.
void observe_owned_moe_routes(const std::int32_t* route_ids, std::uint32_t tokens,
                              std::uint32_t top_k, std::uint32_t experts, TokenValidity validity,
                              MoeHitCounter hit_counter, const ExecutionView& exec,
                              std::uint32_t owned_begin, std::uint32_t owned_count,
                              bool sample_full_batch);

// BF16 token rows use the MoE hidden width (a multiple of 16). Token buffers,
// peer bases and peer strides must be 16-byte aligned throughout dispatch and combine.
//
// 1. Device-driven dispatch count, header finalize, and unique-token + route packing.
//    Zero Host sync, 100% CUDA Graph capturable, trap-free.
//    When `owned_count == 0` (ZeroSource), never dereferences x_bf16 / route_ids / route_weights /
//    peer_token_index / unique_to_token, and publishes zero byte counts to all peers.
void ep_prepare_dispatch(const void* x_bf16, const std::int32_t* route_ids,
                         const float* route_weights, const EpOwnerMap& owner_map,
                         std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                         void* send_buf, void* recv_buf, std::size_t peer_stride,
                         const EpDispatchMetaView& meta, std::uint32_t hidden,
                         std::uint32_t owned_begin, std::uint32_t owned_count,
                         std::uint32_t top_k, std::uint32_t ep_rank, const ExecutionView& exec,
                         EpWireFormat wire_format = EpWireFormat::Bf16);

// 2. Parallel block-wide prefix scan over received EpWireHeaders (scales to arbitrary ep_size),
//    populates `meta.live_recv_tokens` & combine metadata, unpacks/dequantizes active tokens into
//    contiguous `x_recv_bf16`, and scatters routes into `recv_route_ids` / `recv_route_weights`.
void ep_unpack_recv(const void* recv_buf, std::size_t peer_stride, const EpDispatchMetaView& meta,
                    std::uint32_t hidden, std::uint32_t top_k, std::uint32_t recv_cap,
                    std::uint32_t* token_route_cursor, void* x_recv_bf16,
                    std::int32_t* recv_route_ids, float* recv_route_weights,
                    const ExecutionView& exec, EpWireFormat wire_format = EpWireFormat::Bf16);

// 3. Vectorized combine of remote BF16 partials + local BF16 partial + optional shared_out
//    with epilogue (Write / AddResidual, optional aux_residual) and token validity masking.
void ep_combine_outputs(const void* shared_out_bf16, const void* local_partial_bf16,
                        const EpDispatchMetaView& meta, const void* recv_buf,
                        std::size_t peer_stride, const std::int32_t* peer_token_index,
                        void* output_bf16, std::uint32_t hidden, std::uint32_t local_tokens,
                        std::uint32_t owned_begin, std::uint32_t owned_count,
                        std::uint32_t ep_rank, MoeEpilogue epilogue, const ExecutionView& exec,
                        TokenValidity validity = {}, const void* aux_residual_bf16 = nullptr);

// 4. Vectorized post-allreduce/local epilogue combining routed_bf16 + optional shared_out_bf16
//    into output_bf16 with optional AddResidual / aux_residual and token validity masking.
void ep_add_shared_and_epilogue(const void* routed_bf16, const void* shared_out_bf16,
                                void* output_bf16, std::uint32_t hidden,
                                std::uint32_t local_tokens, MoeEpilogue epilogue,
                                const ExecutionView& exec, TokenValidity validity = {},
                                const void* aux_residual_bf16 = nullptr);

// 5. Materializes a per-token [0/1] validity mask for a contiguous slice
//    [col_begin, col_begin + local_valid.ne[0]) of a row-major [stride_per_row, rows] batch
//    whose per-row valid column counts live in `valid_columns`.
void slice_token_validity(const Tensor& valid_columns, std::int32_t stride_per_row,
                          std::int32_t col_begin, Tensor& local_valid,
                          const ExecutionView& exec);

// 6. Single-source TokenValidity slicer for chunked EP, SP/PCP, and DPxTPxEP slices.
//    `active_limit` slices with O(1) zero-copy via `active_offset += offset`;
//    `valid_columns` uses zero-copy row subspan when aligned, else materializes a per-token mask.
[[nodiscard]] inline TokenValidity slice_token_validity(const TokenValidity& src,
                                                        std::uint32_t offset, std::uint32_t len,
                                                        WorkspaceArena& workspace,
                                                        const ExecutionView& exec) {
    if (src.empty() || len == 0U) { return {}; }
    TokenValidity dst{};
    if (src.active_limit.data != nullptr) {
        dst.active_limit  = src.active_limit;
        dst.active_offset = src.active_offset + offset;
    }
    if (src.valid_columns.data != nullptr) {
        if (src.stride_per_row <= 0) {
            throw std::invalid_argument("slice_token_validity: invalid stride_per_row");
        }
        const auto spr = static_cast<std::uint32_t>(src.stride_per_row);
        if (offset % spr == 0U && len % spr == 0U) {
            const std::uint32_t row_off = offset / spr;
            const std::uint32_t row_cnt = len / spr;
            const std::size_t off_bytes = static_cast<std::size_t>(row_off) * sizeof(std::int32_t);
            const std::size_t cnt_bytes = static_cast<std::size_t>(row_cnt) * sizeof(std::int32_t);
            dst.valid_columns = Tensor(src.valid_columns.memory_span().subspan(off_bytes, cnt_bytes),
                                       DType::I32, {static_cast<std::int32_t>(row_cnt)});
            dst.stride_per_row = src.stride_per_row;
        } else {
            Tensor local_mask = workspace.alloc_tensor(DType::I32, {static_cast<std::int32_t>(len)});
            slice_token_validity(src.valid_columns, src.stride_per_row,
                                 static_cast<std::int32_t>(offset), local_mask, exec);
            dst.valid_columns  = local_mask;
            dst.stride_per_row = 1;
        }
    }
    return dst;
}

} // namespace ninfer::ops
