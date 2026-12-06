#include "models/qwen4/ple/host/row_decoder.h"

#include <algorithm>

namespace ninfer::models::qwen4::ple::host {
namespace {
constexpr std::size_t kParallelRows = 16 * kHeads;
}

RowDecoder::RowDecoder(const Table& table, std::uint32_t slots, std::uint32_t rows_per_slot,
                       CpuAffinity affinity)
    : table_(table), slots_(slots) {
    for (auto& slot : slots_) slot.requests.reserve(rows_per_slot);
    if (!affinity.empty() || rows_per_slot >= kParallelRows) {
        CpuTopology topology;
        if (!affinity.empty()) validate_cpu_affinity(topology.info(), affinity);
        if (rows_per_slot < kParallelRows) return;
        const auto cpus = affinity.empty() ? cpu_worker_order(topology.info()) : affinity;
        const auto count = std::min(kWorkers, cpus.size());
        if (count > 1)
            workers_ = cpu_detail::start_workers(
                count,
                [&](std::uint32_t) {
                    if (!affinity.empty()) bind_current_thread(topology, affinity);
                },
                [](void* self, std::uint32_t) noexcept { static_cast<RowDecoder*>(self)->work(); },
                this);
    }
}

RowDecoder::~RowDecoder() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    available_.notify_all();
    cpu_detail::join_workers(workers_);
}

void RowDecoder::work() noexcept {
    for (;;) {
        std::unique_lock lock(mutex_);
        const auto next = [&] { return std::ranges::find_if(slots_, &Slot::unclaimed); };
        available_.wait(lock, [&] { return stopping_ || next() != slots_.end(); });
        auto slot = next();
        if (slot == slots_.end()) return;
        const auto task  = --slot->unclaimed;
        const auto rows  = std::span<const RowRequest>(slot->requests);
        const auto first = task * rows.size() / slot->tasks;
        const auto end   = (task + 1) * rows.size() / slot->tasks;
        lock.unlock();
        decode(*slot, rows.subspan(first, end - first), task);
        slot->active.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void RowDecoder::begin(std::uint32_t slot, std::span<std::uint16_t> output, bool) {
    slots_[slot].output = output;
}

void RowDecoder::request(std::uint32_t id, std::uint32_t destination, std::uint32_t row) {
    auto& slot = slots_[id];
    if (slot.dispatched) {
        slot.requests.clear();
        slot.dispatched = false;
    }
    slot.requests.push_back({destination, row});
    ++requested_rows_;
}

void RowDecoder::release(std::uint32_t id) {
    if (pending(id)) throw std::logic_error("PLE Host slot has pending rows");
    auto& slot  = slots_[id];
    slot.output = {};
    slot.requests.clear();
    slot.errors.fill({});
    slot.dispatched = false;
}

std::size_t RowDecoder::pending(std::uint32_t slot) const noexcept {
    return slots_[slot].active.load(std::memory_order_acquire);
}

std::exception_ptr RowDecoder::error(std::uint32_t id) const noexcept {
    if (pending(id)) return {};
    for (const auto& error : slots_[id].errors)
        if (error) return error;
    return {};
}

void RowDecoder::decode(Slot& slot, std::span<const RowRequest> requests,
                        std::size_t task) const noexcept {
    try {
        table_.decode_rows(requests, slot.output);
    } catch (...) { slot.errors[task] = std::current_exception(); }
}

void RowDecoder::pump() {
    for (auto& slot : slots_) {
        if (slot.dispatched || slot.requests.empty()) continue;
        slot.dispatched = true;
        const auto rows = std::span<const RowRequest>(slot.requests);
        if (rows.size() < kParallelRows || workers_.empty()) {
            decode(slot, rows, 0);
            continue;
        }
        {
            std::lock_guard lock(mutex_);
            slot.tasks = std::min(workers_.size(), rows.size() / (kParallelRows / 2));
            slot.active.store(slot.tasks, std::memory_order_relaxed);
            slot.unclaimed = slot.tasks;
        }
        available_.notify_all();
    }
}

std::size_t RowDecoder::dynamic_bytes(std::uint32_t slots, std::uint32_t rows_per_slot) noexcept {
    const auto threads = rows_per_slot >= kParallelRows ? kWorkers * sizeof(std::thread) : 0;
    return std::size_t(slots) * (sizeof(Slot) + std::size_t(rows_per_slot) * sizeof(RowRequest)) +
           threads;
}

} // namespace ninfer::models::qwen4::ple::host
