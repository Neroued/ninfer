#include "comm/transfer/staging_pool.h"
#include "ninfer/model/pd_transfer.h"
#include <algorithm>
#include <limits>
#include <new>
#if NINFER_HAS_GPU
#    include <cuda_runtime_api.h>
#endif

namespace ninfer::comm {
#if NINFER_HAS_GPU
namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string("PD staging: ") + cudaGetErrorString(rc));
}
} // namespace

PdStagingPool::DmaLane::~DmaLane() {
    for (auto event : ev)
        if (event) cudaEventDestroy(static_cast<cudaEvent_t>(event));
    if (stream) cudaStreamDestroy(static_cast<cudaStream_t>(stream));
}
#else
PdStagingPool::DmaLane::~DmaLane() = default;
#endif

PdStagingPool::PdStagingPool(const model::PdTransferConfig& cfg, [[maybe_unused]] int device_id,
                             [[maybe_unused]] bool uma) {
    if (cfg.staging_chunk_kb < 256 || cfg.staging_chunk_kb > 8192 ||
        cfg.max_concurrent_staged_lanes > 16)
        throw std::invalid_argument("PD staging chunk must be 256..8192 KiB and lanes 1..16");
    lanes_.resize(cfg.max_concurrent_staged_lanes ? cfg.max_concurrent_staged_lanes : 4);
#if NINFER_HAS_GPU
    const unsigned default_mb = uma ? 64 : 128;
#else
    constexpr unsigned default_mb = 16;
#endif
    bytes_      = std::size_t(cfg.staging_ring_mb ? cfg.staging_ring_mb : default_mb) << 20;
    slot_bytes_ = std::min(std::size_t(cfg.staging_chunk_kb) << 10, bytes_ / 4);
    if (bytes_ / slot_bytes_ > std::numeric_limits<Slot>::max())
        throw std::invalid_argument("PD pool has more slots than the wire format allows");
    slots_.resize(bytes_ / slot_bytes_);
    reserve_ = cfg.pool_role == model::PdPoolRole::Bidirectional
                   ? std::min<std::size_t>(4, size() / 4)
                   : 0;
    free_.reserve(size());
    for (std::size_t i = 0; i < size(); ++i) free_.push_back(static_cast<Slot>(i));
#if NINFER_HAS_GPU
    check(cudaSetDevice(device_id));
#endif
    for (auto& lane : lanes_) {
#if NINFER_HAS_GPU
        cudaStream_t stream{};
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        lane.stream = stream;
        for (auto& e : lane.ev) {
            cudaEvent_t event{};
            check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            e = event;
        }
#endif
        available_.push_back(&lane);
    }
#if NINFER_HAS_GPU
    check(cudaHostAlloc(reinterpret_cast<void**>(&data_), bytes_, cudaHostAllocMapped));
#else
    data_ = static_cast<std::byte*>(::operator new(bytes_, std::align_val_t{64}));
#endif
}

PdStagingPool::~PdStagingPool() {
#if NINFER_HAS_GPU
    cudaFreeHost(data_);
#else
    ::operator delete(data_, std::align_val_t{64});
#endif
}

PdStagingPool::Lane PdStagingPool::acquire_lane(Deadline deadline) {
    std::unique_lock lock(mu_);
    if (!cv_.wait_until(lock, deadline, [&] { return !available_.empty(); }))
        return {nullptr, ReturnLane{this}};
    auto* lane = available_.back();
    available_.pop_back();
    return {lane, ReturnLane{this}};
}

void PdStagingPool::ReturnLane::operator()(DmaLane* lane) const {
    std::lock_guard lock(pool->mu_);
    pool->available_.push_back(lane);
    pool->cv_.notify_all();
}

std::size_t PdStagingPool::acquire_slots(Direction dir, std::size_t minimum, std::span<Slot> output,
                                         Deadline deadline, std::optional<TransferPeerKey> remote) {
    const auto d = static_cast<unsigned>(dir);
    std::unique_lock lock(mu_);
    auto usable = [&] {
        const auto held = reserve_ - std::min(reserve_, used_[1 - d]);
        return free_.size() - std::min(held, free_.size());
    };
    // FIFO within each direction. The other direction can always claim its own reserve.
    if (head_[d] || usable() < minimum) {
        Waiter w;
        auto** tail = &head_[d];
        while (*tail) tail = &(*tail)->next;
        *tail = &w;
        bool ready =
            cv_.wait_until(lock, deadline, [&] { return head_[d] == &w && usable() >= minimum; });
        auto** link = &head_[d];
        while (*link != &w) link = &(*link)->next;
        *link = w.next;
        cv_.notify_all();
        if (!ready) return 0;
    }
    auto count = std::min(usable(), output.size());
    for (auto& id : output.first(count)) {
        id = free_.back();
        free_.pop_back();
        slots_[id] = {remote ? State::LeasedToRemote : State::LocalInUse, dir,
                      remote.value_or(TransferPeerKey{})};
    }
    used_[d] += count;
    return count;
}

void PdStagingPool::retire(Slot id, State state) {
    auto& entry = slots_[id];
    --used_[static_cast<unsigned>(entry.dir)];
    entry.state = state;
    if (state == State::Free) free_.push_back(id);
}

void PdStagingPool::release_slot(Slot id) {
    std::lock_guard lock(mu_);
    if (slots_[id].state == State::LocalInUse || slots_[id].state == State::LeasedToRemote) {
        retire(id, State::Free);
        cv_.notify_all();
    }
}

void PdStagingPool::retire_peer(TransferPeerKey peer, State state) {
    std::lock_guard lock(mu_);
    for (Slot i = 0; i < size(); ++i) {
        if (slots_[i].state == State::LeasedToRemote && slots_[i].peer == peer) retire(i, state);
    }
    cv_.notify_all();
}

void PdStagingPool::release_remote_peer_slots(TransferPeerKey peer) {
    retire_peer(peer, State::Free);
}

void PdStagingPool::quarantine_remote_peer_slots(TransferPeerKey peer) {
    retire_peer(peer, State::Quarantined);
}

bool PdStagingPool::has_waiters(Direction dir) const {
    std::lock_guard lock(mu_);
    return head_[static_cast<unsigned>(dir)] != nullptr;
}
} // namespace ninfer::comm
