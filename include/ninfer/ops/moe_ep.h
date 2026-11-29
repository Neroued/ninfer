#pragma once

#include "core/device.h"
#include "ninfer/ops/moe.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::uint32_t kEpMaxPeers     = 32;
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
    float weight           = 0.0f;
};
static_assert(sizeof(EpWireRoute) == 12);

struct alignas(16) EpWireHeader {
    std::uint32_t unique_count = 0;
    std::uint32_t route_count  = 0;
    std::uint32_t wire_format  = 0;
    std::uint32_t pad1         = 0;
};
static_assert(sizeof(EpWireHeader) == 16);

// Device-resident per-layer EP dispatch/combine metadata (L2 baseline, zero Host sync,
// 100% CUDA Graph capturable, trap-free).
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
    // Exact device-side count of active received tokens (clamped <= recv_cap), passed directly as
    // `active_tokens_dev` into ops::routed_swiglu to avoid dummy-row overhead under CUDA Graph.
    std::uint32_t live_recv_tokens = 0;
    // Trap-free diagnostics: 0 = ok; non-zero = peer dispatch exceeded recv_cap (clamped safely).
    std::uint32_t overflow_flag = 0;
};

[[nodiscard]] constexpr std::size_t ep_align16(std::size_t n) noexcept {
    return (n + 15U) & ~std::size_t(15U);
}

[[nodiscard]] constexpr std::size_t
ep_wire_token_bytes(std::uint32_t hidden, EpWireFormat format = EpWireFormat::Bf16) noexcept {
    if (format == EpWireFormat::Fp8E4m3) {
        const std::size_t groups = (std::size_t(hidden) + kEpFp8GroupSize - 1U) / kEpFp8GroupSize;
        return ep_align16(ep_align16(std::size_t(hidden)) + groups * sizeof(float));
    }
    return std::size_t(hidden) * 2U;
}

// === Device-driven L2 EP kernels (zero Host sync, 100% CUDA Graph capturable, trap-free) ===

// L2-1. Fused count, metadata finalize, and unique token + route packing into send/recv buffers.
//       Supports both BF16 and per-128-group FP8 E4M3 wire compression.
//       When `owned_count == 0` (ZeroSource), never dereferences x_bf16/route_ids/route_weights.
void ep_prepare_dispatch_device(const void* x_bf16, const std::int32_t* route_ids,
                                const float* route_weights, const std::int32_t* owner_table,
                                std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                                void* send_buf, void* recv_buf, std::size_t peer_stride,
                                EpDeviceMeta* meta, std::uint32_t hidden,
                                std::uint32_t owned_begin, std::uint32_t owned_count,
                                std::uint32_t top_k, std::uint32_t ep_rank, std::uint32_t ep_size,
                                CudaExecutionView execution,
                                EpWireFormat wire_format = EpWireFormat::Bf16);

// L2-2. Parallel warp-scan over received EpWireHeaders (zero <<<1,1>>>, trap-free), populates
//       `meta->live_recv_tokens` & combine metadata, unpacks/dequantizes active tokens into
//       contiguous `x_recv_bf16`, and scatters routes into `recv_route_ids` / `recv_route_weights`.
void ep_unpack_recv_device(const void* recv_buf, std::size_t peer_stride, EpDeviceMeta* meta,
                           std::uint32_t ep_size, std::uint32_t hidden, std::uint32_t top_k,
                           std::uint32_t recv_cap, std::uint32_t* token_route_cursor,
                           void* x_recv_bf16, std::int32_t* recv_route_ids,
                           float* recv_route_weights, CudaExecutionView execution,
                           EpWireFormat wire_format = EpWireFormat::Bf16);

// L2-3. Vectorized combine of remote BF16 partial sums + local BF16 partial sum + optional
//       shared_out into output with epilogue (Write / AddResidual) and token validity masking.
void ep_combine_outputs_bf16_device(const void* shared_out_bf16, const void* local_partial_bf16,
                                    const EpDeviceMeta* meta, const void* recv_buf,
                                    std::size_t peer_stride, const std::int32_t* peer_token_index,
                                    void* output_bf16, std::uint32_t hidden,
                                    std::uint32_t local_tokens, std::uint32_t owned_begin,
                                    std::uint32_t owned_count, std::uint32_t ep_rank,
                                    std::uint32_t ep_size, MoeEpilogue epilogue,
                                    CudaExecutionView execution, MoeTokenValidity validity = {});

// L2-4. Vectorized epilogue for Dense AllGather/ReduceScatter MoE backend:
//       output = (add_residual ? output : 0) + routed_bf16 + (shared_out_bf16 ? shared : 0),
//       respecting token validity masking for inactive rows.
void ep_add_shared_and_epilogue_bf16_device(const void* routed_bf16, const void* shared_out_bf16,
                                            void* output_bf16, std::uint32_t hidden,
                                            std::uint32_t local_tokens, MoeEpilogue epilogue,
                                            CudaExecutionView execution,
                                            MoeTokenValidity validity = {});

} // namespace ninfer::ops
