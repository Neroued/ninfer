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

[[nodiscard]] constexpr std::size_t ep_wire_token_bytes(std::uint32_t hidden,
                                                        EpWireCompression comp) noexcept {
    if (comp == EpWireCompression::Fp8Group128)
        return std::size_t(hidden) + std::size_t((hidden + 127U) / 128U) * sizeof(float);
    return std::size_t(hidden) * 2U;
}

[[nodiscard]] constexpr std::size_t ep_align16(std::size_t n) noexcept {
    return (n + 15U) & ~std::size_t(15U);
}

struct EpPeerPackTable {
    void* token_dst[kEpMaxPeers]{};
    void* route_dst[kEpMaxPeers]{};
    std::uint32_t send_unique[kEpMaxPeers]{};
};

struct EpPeerRecvTable {
    const void* token_src[kEpMaxPeers]{};
    const void* route_src[kEpMaxPeers]{};
    std::uint32_t unique_offsets[kEpMaxPeers + 1]{};
    std::uint32_t route_offsets[kEpMaxPeers + 1]{};
};

struct EpPeerReturnTable {
    const void* recv_bf16[kEpMaxPeers]{};
    std::uint32_t send_unique[kEpMaxPeers]{};
};

// 1. Count unique tokens & total routes per EP peer for owned slice [owned_begin, owned_begin + owned_count).
//    Writes meta_local[0..ep_size-1] = send_unique, meta_local[ep_size..2*ep_size-1] = send_routes.
//    Writes peer_token_index[p * owned_count + idx] = unique_u (or -1),
//    and unique_to_token[p * owned_count + u] = t (in [owned_begin, owned_begin + owned_count)).
void ep_count_dispatch(const std::int32_t* route_ids, const std::int32_t* owner_table,
                       std::uint32_t owned_begin, std::uint32_t owned_count, std::uint32_t top_k,
                       std::uint32_t ep_size, std::uint32_t* meta_local,
                       std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                       CudaExecutionView execution);

// 2. Pack deduplicated unique tokens (BF16 or FP8Group128) and compact EpWireRoute records per peer.
void ep_pack_dispatch(const void* x_bf16, const std::int32_t* route_ids,
                      const float* route_weights, const std::int32_t* owner_table,
                      const std::int32_t* peer_token_index, const std::int32_t* unique_to_token,
                      std::uint32_t* peer_route_cursor, const EpPeerPackTable& table,
                      std::uint32_t hidden, std::uint32_t owned_begin, std::uint32_t owned_count,
                      std::uint32_t top_k, std::uint32_t ep_size, EpWireCompression compression,
                      CudaExecutionView execution);

// 3. Unpack a contiguous slice [chunk_begin, chunk_begin + chunk_routes) of received routes across
//    all peers, group them by global expert ID (0..experts-1), and materialize compact x_packed
//    [H, chunk_routes] BF16 + per-packed-slot (dest_unique, weight) metadata.
void ep_unpack_group_chunk(const EpPeerRecvTable& table, std::uint32_t ep_size,
                           std::uint32_t hidden, std::uint32_t experts,
                           std::uint32_t chunk_begin, std::uint32_t chunk_routes,
                           EpWireCompression compression, std::int32_t* expert_counts,
                           std::int32_t* expert_offsets, std::int32_t* expert_cursors,
                           std::uint32_t* packed_dest_unique, float* packed_weight,
                           std::uint32_t* packed_src_peer, std::uint32_t* packed_src_u,
                           void* x_packed_bf16, CudaExecutionView execution);

// 3b. Unpack received unique tokens & routes into contiguous buffers suitable for native
//     ops::routed_swiglu: x_recv_bf16 [H, total_recv_u], recv_route_ids [top_k, total_recv_u]
//     (unused slots = -1), recv_route_weights [top_k, total_recv_u] (unused slots = 0).
void ep_unpack_routed_tokens(const EpPeerRecvTable& table, std::uint32_t ep_size,
                             std::uint32_t hidden, std::uint32_t top_k,
                             std::uint32_t total_recv_u, std::uint32_t total_recv_r,
                             EpWireCompression compression, std::uint32_t* token_route_cursor,
                             void* x_recv_bf16, std::int32_t* recv_route_ids,
                             float* recv_route_weights, CudaExecutionView execution);

// 4. Accumulate weighted FP32 expert outputs y_packed [H, chunk_routes] into partial_sum_fp32 [H, total_recv_unique].
void ep_accumulate_partial(const float* y_packed_fp32, const std::uint32_t* packed_dest_unique,
                           const float* packed_weight, float* partial_sum_fp32,
                           std::uint32_t hidden, std::uint32_t chunk_routes,
                           CudaExecutionView execution);

// 5. Cast FP32 partial sums [H, count] into contiguous BF16 return buffer [H, count].
void ep_cast_partial_bf16(const float* src_fp32, void* dst_bf16, std::uint32_t hidden,
                          std::uint32_t count, CudaExecutionView execution);

// 6. Combine returned remote BF16 partial sums + local FP32 partial sum + optional shared_out into
//    final BF16 output [H, local_tokens] (Write or AddResidual).
//    shared_out_bf16 == nullptr omits shared term; shared_coeff == nullptr applies unscaled 1.0f.
void ep_combine_outputs(const void* shared_out_bf16, const float* shared_coeff,
                        const float* local_partial_fp32, std::uint32_t local_unique_base,
                        const EpPeerReturnTable& ret_table, const std::int32_t* peer_token_index,
                        void* output_bf16, std::uint32_t hidden, std::uint32_t local_tokens,
                        std::uint32_t owned_begin, std::uint32_t owned_count,
                        std::uint32_t ep_rank, std::uint32_t ep_size, MoeEpilogue epilogue,
                        CudaExecutionView execution);

// 6b. Combine returned remote BF16 partial sums + local BF16 partial sum + optional shared_out
//     into final BF16 output [H, local_tokens] (Write or AddResidual).
void ep_combine_outputs_bf16(const void* shared_out_bf16, const float* shared_coeff,
                             const void* local_partial_bf16, std::uint32_t local_unique_base,
                             const EpPeerReturnTable& ret_table,
                             const std::int32_t* peer_token_index, void* output_bf16,
                             std::uint32_t hidden, std::uint32_t local_tokens,
                             std::uint32_t owned_begin, std::uint32_t owned_count,
                             std::uint32_t ep_rank, std::uint32_t ep_size, MoeEpilogue epilogue,
                             CudaExecutionView execution);

} // namespace ninfer::ops
