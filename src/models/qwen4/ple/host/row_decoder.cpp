#include "models/qwen4/ple/host/row_decoder.h"

#include <algorithm>

namespace ninfer::models::qwen4::ple::host {
namespace {
constexpr std::size_t kParallelRows = 128 * kHeads;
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
        workers_        = std::min(kWorkers, cpus.size());
        if (workers_ > 1)
            pool_ = std::make_unique<TaskPool>(TaskPoolOptions{
                static_cast<std::uint32_t>(workers_), slots * workers_, std::move(affinity)});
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
        if (rows.size() < kParallelRows || !pool_) {
            decode(slot, rows, 0);
            continue;
        }
        const auto tasks = std::min(workers_, rows.size() / (32 * kHeads));
        std::size_t task = 0;
        slot.active.store(tasks, std::memory_order_relaxed);
        try {
            for (; task < tasks; ++task) {
                const auto first = task * rows.size() / tasks;
                const auto end   = (task + 1) * rows.size() / tasks;
                pool_->enqueue([this, &slot, chunk = rows.subspan(first, end - first), task] {
                    decode(slot, chunk, task);
                    slot.active.fetch_sub(1, std::memory_order_acq_rel);
                });
            }
        } catch (...) {
            slot.errors.back() = std::current_exception();
            slot.active.fetch_sub(tasks - task, std::memory_order_acq_rel);
        }
    }
}

std::size_t RowDecoder::dynamic_bytes(std::uint32_t slots, std::uint32_t rows_per_slot) noexcept {
    const auto queue = rows_per_slot >= kParallelRows ? kWorkers * sizeof(TaskPool::Task) : 0;
    return std::size_t(slots) *
           (sizeof(Slot) + std::size_t(rows_per_slot) * sizeof(RowRequest) + queue);
}

} // namespace ninfer::models::qwen4::ple::host
