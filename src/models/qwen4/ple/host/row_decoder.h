#pragma once

#include "models/qwen4/ple/host/table.h"
#include "core/cpu/task_pool.h"

#include <atomic>
#include <exception>

namespace ninfer::models::qwen4::ple::host {

// Receives one batch per idle slot. Pool tasks own disjoint output rows and retire before the
// slot can be sealed (zeroed), reused, or destroyed. Small batches complete on the caller.
class RowDecoder {
public:
    RowDecoder(const Table&, std::uint32_t slots, std::uint32_t rows_per_slot, CpuAffinity);
    void begin(std::uint32_t slot, std::span<std::uint16_t> output, bool);
    void request(std::uint32_t slot, std::uint32_t destination, std::uint32_t row);

    void cancel(std::uint32_t, std::uint32_t, std::uint32_t) noexcept {}

    void prioritize(std::uint32_t) noexcept {}

    void release(std::uint32_t slot);
    void pump();

    [[nodiscard]] bool runnable() const noexcept { return false; }

    [[nodiscard]] std::size_t pending(std::uint32_t slot) const noexcept;

    [[nodiscard]] bool drained(std::uint32_t slot) const noexcept { return !pending(slot); }

    [[nodiscard]] std::exception_ptr error(std::uint32_t slot) const noexcept;

    [[nodiscard]] std::uint64_t requested_rows() const noexcept { return requested_rows_; }

    [[nodiscard]] static std::size_t dynamic_bytes(std::uint32_t slots,
                                                   std::uint32_t rows_per_slot) noexcept;

private:
    static constexpr std::size_t kWorkers = 8;

    struct Slot {
        std::span<std::uint16_t> output;
        std::vector<RowRequest> requests;
        std::array<std::exception_ptr, kWorkers + 1> errors;
        std::atomic<std::size_t> active = 0;
        bool dispatched                 = false;
    };

    void decode(Slot&, std::span<const RowRequest>, std::size_t task) const noexcept;
    const Table& table_;
    std::vector<Slot> slots_;
    std::size_t workers_          = 0;
    std::uint64_t requested_rows_ = 0;
    // Destroy first so its tasks can no longer reference slots_.
    std::unique_ptr<TaskPool> pool_;
};

} // namespace ninfer::models::qwen4::ple::host
