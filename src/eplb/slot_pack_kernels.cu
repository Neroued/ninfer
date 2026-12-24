#include "eplb/slot_pack_kernels.h"

#include "cuda_bridge.h"

namespace ninfer::eplb {
namespace {
constexpr unsigned kThreads = 256;
constexpr unsigned kTile    = kThreads * sizeof(uint4);

template <class Word>
__device__ void copy_tile(std::byte* dst, const std::byte* src, unsigned bytes) {
    const unsigned count = bytes / sizeof(Word);
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        reinterpret_cast<Word*>(dst)[i] = reinterpret_cast<const Word*>(src)[i];
    }
    const unsigned tail = count * sizeof(Word) + threadIdx.x;
    if (tail < bytes) dst[tail] = src[tail];
}

// Map CTAs to packet tiles, not planes. Only boundary tiles visit multiple copies,
// so even a 4-byte matrix scalar needs neither a launch nor a full plane-sized grid.
template <bool Pack>
__global__ void copy_slot(ExpertSlotPayload payload, std::uint32_t slot, const std::byte* input,
                          std::byte* output) {
    const auto* planes = reinterpret_cast<const ExpertSlotPlane*>(&payload.planes);
    const auto begin   = static_cast<std::size_t>(blockIdx.x) * kTile;
    const auto end     = begin + kTile;
    std::size_t offset = 0;
    for (unsigned i = 0; i < payload.plane_count && offset < end; ++i) {
        const auto& p   = planes[i];
        const auto next = offset + p.exact_bytes;
        if (next > begin) {
            const auto pos       = begin > offset ? begin : offset;
            const unsigned bytes = static_cast<unsigned>((end < next ? end : next) - pos);
            auto* weight         = p.base + slot * p.slot_stride + (pos - offset);
            auto* dst            = Pack ? output + pos : weight;
            const auto* src      = Pack ? weight : input + pos;
            const auto alignment =
                reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src);
            if (!(alignment & 15))
                copy_tile<uint4>(dst, src, bytes);
            else if (!(alignment & 3))
                copy_tile<unsigned>(dst, src, bytes);
            else
                copy_tile<std::byte>(dst, src, bytes);
        }
        offset = next;
    }
}
} // namespace

void warmup_slot_pack_kernels(const ExecutionView& transfer_exec) {
    const ExpertSlotPayload empty{};
    copy_slot<true><<<1, 1, 0, cuda_stream_of(transfer_exec)>>>(empty, 0, nullptr, nullptr);
    copy_slot<false><<<1, 1, 0, cuda_stream_of(transfer_exec)>>>(empty, 0, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void pack_expert_slot_async(const ExpertSlotPayload& payload, std::uint32_t src_slot,
                            std::byte* dst_packet, const ExecutionView& transfer_exec) {
    const auto blocks = static_cast<unsigned>((payload.slot_bytes + kTile - 1) / kTile);
    copy_slot<true><<<blocks, kThreads, 0, cuda_stream_of(transfer_exec)>>>(payload, src_slot,
                                                                            nullptr, dst_packet);
    CUDA_CHECK(cudaGetLastError());
}

void unpack_expert_slot_async(const std::byte* src_packet, const ExpertSlotPayload& payload,
                              std::uint32_t dst_slot, const ExecutionView& transfer_exec) {
    const auto blocks = static_cast<unsigned>((payload.slot_bytes + kTile - 1) / kTile);
    copy_slot<false><<<blocks, kThreads, 0, cuda_stream_of(transfer_exec)>>>(payload, dst_slot,
                                                                             src_packet, nullptr);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::eplb
