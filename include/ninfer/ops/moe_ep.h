#pragma once

#include "core/device.h"
#include "ninfer/ops/moe.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::uint32_t kEpMaxPeers = 32;

enum class EpWireCompression : std::uint8_t {
    Bf16        = 0,
    Fp8Group128 = 1,
};

struct EpWireRoute {
    std::uint32_t unique_u = 0;
    std::int32_t expert    = 0;
    float weight           = 0.0f;
};
static_assert(sizeof(EpWireRoute) == 12);

struct alignas(16) EpWireHeader {
    std::uint32_t unique_count = 0;
    std::uint32_t route_count  = 0;
    std::uint32_t pad0         = 0;
    std::uint32_t pad1         = 0;
};
static_assert(sizeof(EpWireHeader) == 16);

// Device-resident per-layer EP dispatch/combine metadata (L2 baseline, zero Host sync,
// 100% CUDA Graph capturable).
struct EpDeviceMeta {
    std::uint32_t send_unique[kEpMaxPeers]{};
    std::uint32_t send_routes[kEpMaxPeers]{};
    std::uint32_t recv_unique[kEpMaxPeers]{};
    std::uint32_t recv_routes[kEpMaxPeers]{};
    std::uint32_t unique_offsets[kEpMaxPeers + 1]{};
    std::uint32_t route_offsets[kEpMaxPeers + 1]{};
    std::uint64_t dispatch_send_bytes[kEpMaxPeers]{};
    std::uint64_t dispatch_recv_bytes[kEpMaxPeers]{};
    std::uint64_t combine_send_bytes[kEpMaxPeers]{};
    std::uint64_t combine_send_offsets[kEpMaxPeers]{};
    std::uint64_t combine_recv_bytes[kEpMaxPeers]{};
    std::uint32_t peer_route_cursor[kEpMaxPeers]{};
};

[[nodiscard]] constexpr std::size_t ep_wire_token_bytes(std::uint32_t hidden,
                                                        EpWireCompression comp) noexcept {
    if (comp == EpWireCompression::Fp8Group128)
        return std::size_t(hidden) + std::size_t((hidden + 127U) / 128U) * sizeof(float);
    return std::size_t(hidden) * 2U;
}

[[nodiscard]] constexpr std::size_t ep_align16(std::size_t n) noexcept {
    return (n + 15U) & ~std::size_t(15U);
}

// === Device-driven L2 EP kernels (zero Host sync, 100% CUDA Graph capturable) ===

// L2-1. Count unique tokens & routes per peer, write EpWireHeader + dispatch_send_bytes into `meta`,
//       and pack unique tokens (BF16/FP8Group128) + EpWireRoute records directly into send/recv bufs.
//       When `owned_count == 0` (ZeroSource), never dereferences x_bf16/route_ids/route_weights.
void ep_prepare_dispatch_device(const void* x_bf16, const std::int32_t* route_ids,
                                const float* route_weights, const std::int32_t* owner_table,
                                std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                                void* send_buf, void* recv_buf, std::size_t peer_stride,
                                EpDeviceMeta* meta, std::uint32_t hidden,
                                std::uint32_t owned_begin, std::uint32_t owned_count,
                                std::uint32_t top_k, std::uint32_t ep_rank, std::uint32_t ep_size,
                                EpWireCompression compression, CudaExecutionView execution);

// L2-2. Parse received EpWireHeaders from `recv_buf` using `meta->dispatch_recv_bytes`, compute
//       prefix sums + zero-copy combine metadata on device, and unpack into contiguous `x_recv_bf16`
//       / `recv_route_ids` / `recv_route_weights` of fixed upper-bound width `recv_cap`
//       (inactive rows [total_recv_u .. recv_cap - 1] have route IDs = -1 and weights = 0).
void ep_unpack_recv_device(const void* recv_buf, std::size_t peer_stride, EpDeviceMeta* meta,
                           std::uint32_t ep_size, std::uint32_t hidden, std::uint32_t top_k,
                           std::uint32_t recv_cap, EpWireCompression compression,
                           std::uint32_t* token_route_cursor, void* x_recv_bf16,
                           std::int32_t* recv_route_ids, float* recv_route_weights,
                           CudaExecutionView execution);

// L2-3. Combine returned remote BF16 partial sums (in `recv_buf[p * peer_stride]`) + local BF16
//       partial sum (at `y_recv[meta->unique_offsets[ep_rank]]`) + optional shared_out into output.
void ep_combine_outputs_bf16_device(const void* shared_out_bf16, const float* shared_coeff,
                                    const void* local_partial_bf16, const EpDeviceMeta* meta,
                                    const void* recv_buf, std::size_t peer_stride,
                                    const std::int32_t* peer_token_index, void* output_bf16,
                                    std::uint32_t hidden, std::uint32_t local_tokens,
                                    std::uint32_t owned_begin, std::uint32_t owned_count,
                                    std::uint32_t ep_rank, std::uint32_t ep_size,
                                    MoeEpilogue epilogue, CudaExecutionView execution);

} // namespace ninfer::ops
