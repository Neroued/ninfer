#pragma once

#include "ninfer/comm/collective.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::comm::roce {

// C1: Non-cooperative dual-rail fast path covers up to 64 KiB (2 rails x 32 KiB).
// Payloads <= 8 KiB use 1 rail / 1 CTA for minimum latency; 8..64 KiB stripe across 2 rails / 2 CTAs.
inline constexpr unsigned kSmallSingleRailBytes = 8192;
inline constexpr unsigned kSmallRailCapacity    = 32768;
inline constexpr unsigned kSmallBytes           = 65536;

// C2: Deeper slot rings + piggybacked reverse-direction consumed sequence in every data packet.
inline constexpr unsigned kSmallSlots           = 8;
inline constexpr unsigned kSmallLanes           = 2;
inline constexpr unsigned kBulkSlots            = 2;
inline constexpr unsigned kMaxLanes             = 16;
inline constexpr unsigned kMaxSlots             = 8; // >= max(kSmallSlots, kBulkSlots)
inline constexpr unsigned kMaxRails             = 2;
inline constexpr unsigned kDirectSlots          = 4;

inline constexpr unsigned kHeaderBytes          = 64;
inline constexpr unsigned kBulkTileBytes        = 131072;
inline constexpr unsigned kPeerTileBytes        = 65536;
inline constexpr unsigned kZeroCopyMinBytes     = 262144;

// Operation tags carried inside Packet::operation.
inline constexpr unsigned kPeerOperation        = 16;
inline constexpr unsigned kVarlenPeerOperation  = 17;

// C3 direct zero-copy request flags.
inline constexpr unsigned kDirectFlagSend       = 1U << 0;
inline constexpr unsigned kDirectFlagRecv       = 1U << 1;

struct alignas(64) Signal {
    std::uint64_t value = 0;
};

struct alignas(64) Signal32 {
    std::uint32_t value = 0;
};

// C3 GPU -> Host direct zero-copy RDMA transfer descriptor (one per DirectSlot).
struct alignas(64) DirectRequest {
    std::uint64_t sequence    = 0;
    std::uint64_t send_offset = 0;
    std::uint64_t recv_offset = 0;
    std::uint64_t send_bytes  = 0;
    std::uint64_t recv_bytes  = 0;
    std::uint32_t src_win_id  = 0;
    std::uint32_t dst_win_id  = 0;
    std::uint32_t flags       = 0;
    std::uint32_t pad         = 0;
};
static_assert(sizeof(DirectRequest) == 64);

struct Control {
    // Per-slot GPU->Host ready and Host->GPU received notifications.
    Signal ready[kMaxSlots][kMaxLanes];
    Signal received[kMaxSlots][kMaxLanes];
    // C2: Monotonic per-lane credit counters!
    // tx_reusable[lane]: highest TX sequence peer has consumed on this lane (Host RX -> GPU TX).
    // rx_consumed[lane]: highest RX sequence local GPU has consumed on this lane (GPU RX -> Host TX/ACK).
    Signal tx_reusable[kMaxLanes];
    Signal rx_consumed[kMaxLanes];
    // Bulk activity & abort signaling.
    Signal expected[kMaxLanes];
    Signal issued;
    Signal completed;
    Signal abort;
    // C3: Direct zero-copy symmetric window channel.
    DirectRequest direct_req[kDirectSlots];
    Signal direct_ready[kDirectSlots];
    Signal direct_done[kDirectSlots];
    Signal32 direct_done_flag;
};

struct alignas(kHeaderBytes) Packet {
    std::uint64_t sequence           = 0;
    std::uint64_t total_bytes        = 0;
    std::uint64_t offset             = 0;
    std::uint64_t piggyback_consumed = 0; // C2: sender's latest rx_consumed[lane]
    std::uint32_t bytes              = 0;
    std::uint32_t operation          = 0;
    std::uint32_t dtype              = 0;
    std::uint32_t reduction          = 0;
    std::uint32_t root               = 0;
    std::uint32_t pad                = 0;
};
static_assert(sizeof(Packet) == kHeaderBytes);

struct DeviceState {
    std::uint64_t send[kMaxLanes]{};
    std::uint64_t receive[kMaxLanes]{};
    std::uint64_t epoch           = 0;
    unsigned completed            = 0;
    std::uint64_t varlen_rx_epoch = 0;
    std::uint64_t varlen_rx_bytes = 0;
    std::uint64_t direct_seq      = 0;
};

struct DeviceView {
    std::byte* send          = nullptr;
    const std::byte* receive = nullptr;
    Control* control         = nullptr;
    DeviceState* state       = nullptr;
    unsigned capacity        = 0;
    unsigned slots           = 0;
    unsigned lanes           = 0;
    unsigned rails           = 0;
    std::size_t packet_stride = 0;
    std::size_t slot_stride   = 0;
};

struct StreamPlan {
    unsigned lanes      = 0;
    unsigned tile_bytes = 0;
    unsigned tiles      = 0;
};

struct Operation {
    DeviceView send;
    DeviceView receive;
    Control* activity           = nullptr;
    DeviceState* activity_state = nullptr;
    const std::byte* input      = nullptr;
    const std::byte* local      = nullptr;
    std::byte* output           = nullptr;
    std::byte* local_copy       = nullptr;
    std::size_t send_bytes      = 0;
    std::size_t receive_bytes   = 0;
    std::size_t local_copy_bytes = 0;
    StreamPlan tx{};
    StreamPlan rx{};
    unsigned kind               = 0;
    unsigned dtype              = 0;
    unsigned reduction          = 0;
    unsigned root               = 0;
    unsigned rank               = 0;
    bool pdl_dependent          = true;
};

struct DirectOperation {
    Control* control             = nullptr;
    DeviceState* state           = nullptr;
    const std::byte* local_src   = nullptr;
    std::byte* local_dst         = nullptr;
    std::size_t local_copy_bytes = 0;
    std::uint64_t send_offset    = 0;
    std::uint64_t recv_offset    = 0;
    std::uint64_t send_bytes     = 0;
    std::uint64_t recv_bytes     = 0;
    std::uint32_t src_win_id     = 0;
    std::uint32_t dst_win_id     = 0;
    std::uint32_t flags          = 0;
    bool pdl_dependent           = true;
};

struct VarlenOperation {
    DeviceView view;
    const std::byte* send_base           = nullptr;
    std::byte* recv_base                 = nullptr;
    const std::uint64_t* send_offset_dev = nullptr;
    const std::uint64_t* recv_offset_dev = nullptr;
    const std::uint64_t* send_bytes_dev  = nullptr;
    std::uint64_t* recv_bytes_dev        = nullptr;
    std::size_t max_send_bytes           = 0;
    std::size_t max_receive_bytes        = 0;
    unsigned rank                        = 0;
};

#ifdef __CUDACC__
__host__ __device__
#endif
[[nodiscard]] constexpr std::size_t align_up(std::size_t n, std::size_t by) noexcept {
    return (n + by - 1U) / by * by;
}

[[nodiscard]] constexpr std::size_t packet_stride(unsigned capacity) noexcept {
    return align_up(kHeaderBytes + capacity, 256U);
}

void launch_small(const Operation& op, const ExecutionView& exec);
void launch_bulk(const Operation& op, const ExecutionView& exec);
void launch_direct(const DirectOperation& op, const ExecutionView& exec);
void launch_varlen(const VarlenOperation& op, const ExecutionView& exec);

} // namespace ninfer::comm::roce
