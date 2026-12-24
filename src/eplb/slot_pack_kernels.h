#pragma once

#include "ninfer/eplb/types.h"

namespace ninfer {
class ExecutionView;
}

namespace ninfer::eplb {

// Each packet is the exact concatenation of the planes, with no inter-plane padding.
// Payloads and slot bounds are admitted by the channel before submission.
void warmup_slot_pack_kernels(const ExecutionView& transfer_exec);
void pack_expert_slot_async(const ExpertSlotPayload& payload, std::uint32_t src_slot,
                            std::byte* dst_packet, const ExecutionView& transfer_exec);
void unpack_expert_slot_async(const std::byte* src_packet, const ExpertSlotPayload& payload,
                              std::uint32_t dst_slot, const ExecutionView& transfer_exec);

// Global-memory streaming read probe launched once at startup on compute_exec to measure
// real memory-bus contention while a slot transfer runs concurrently on the transfer stream.
void launch_memory_bandwidth_probe_async(const std::byte* buf, std::size_t bytes,
                                         std::uint32_t* sink_dev, int sm_count,
                                         const ExecutionView& compute_exec);
} // namespace ninfer::eplb
