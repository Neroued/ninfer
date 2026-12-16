#pragma once

#include "ninfer/comm/transfer.h"
#include "ninfer/model/pd_transfer.h"
#include <array>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <utility>
// Forward declarations keep this internal type identical in host-only consumers.
struct CUstream_st;
struct CUevent_st;

namespace ninfer::comm {
class PdStagingPool {
public:
    enum class Direction { Rx, Tx };
    using Deadline = std::chrono::steady_clock::time_point;
    using Slot     = std::uint16_t;

    struct DmaLane {
        CUstream_st* stream{};
        CUevent_st* ev[2]{};
        ~DmaLane();
    };

    struct ReturnLane {
        PdStagingPool* pool;
        void operator()(DmaLane*) const;
    };

    using Lane = std::unique_ptr<DmaLane, ReturnLane>;

    PdStagingPool(const model::PdTransferConfig&, int device_id, bool uma);
    ~PdStagingPool();
    PdStagingPool(const PdStagingPool&)            = delete;
    PdStagingPool& operator=(const PdStagingPool&) = delete;

    std::byte* base() const { return data_; }

    std::size_t bytes() const { return bytes_; }

    std::size_t slot_bytes() const { return slot_bytes_; }

    std::size_t size() const { return slots_.size(); }

    std::size_t lane_count() const { return lanes_.size(); }

    std::byte* address(Slot i) const { return data_ + i * slot_bytes_; }

    Lane acquire_lane(Deadline deadline);
    // A peer lease is only returned after the final write has arrived and local DMA retired,
    // or by the failure path after destroying every remote writer's QP.
    std::size_t acquire_slots(Direction, std::size_t minimum, std::span<Slot> output, Deadline,
                              std::optional<TransferPeerKey> remote = {});
    void release_slot(Slot);
    void release_remote_peer_slots(TransferPeerKey);
    void quarantine_remote_peer_slots(TransferPeerKey);
    bool has_waiters(Direction) const;
private:
    enum class State { Free, LocalInUse, LeasedToRemote, Quarantined };

    struct Entry {
        State state = State::Free;
        Direction dir{};
        TransferPeerKey peer{};
    };

    void retire_peer(TransferPeerKey, State);
    void retire(Slot, State);
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::size_t bytes_{}, slot_bytes_{}, reserve_{};
    std::byte* data_{};
    std::vector<DmaLane> lanes_;
    std::vector<DmaLane*> available_;
    std::vector<Entry> slots_;
    std::vector<Slot> free_;
    std::size_t used_[2]{};

    struct Waiter {
        Waiter* next{};
    };

    Waiter* head_[2]{};
};
} // namespace ninfer::comm
