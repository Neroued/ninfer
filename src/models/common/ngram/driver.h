#pragma once

#include "common/ngram/staging.h"
#include "ninfer/model/contract.h"

#include <exception>
#include <optional>

namespace ninfer::models::common::ngram {

// One program thread. RowTable and Staging are borrowed through terminal drain.
// Inputs are copied on admission. Slot keys are external flight IDs, independent
// of the three internal storage slots. False denotes backpressure or a stale hint.
class NgramDriver {
public:
    NgramDriver(RowTable&, Staging&, std::uint32_t max_tokens);
    ~NgramDriver();

    [[nodiscard]] bool begin_batched(std::uint32_t flight_slot, std::uint32_t rows,
                                     std::uint32_t width, std::span<const TokenId> history,
                                     std::span<const TokenId> initial, bool expect_device_append,
                                     std::span<const std::uint32_t> valid_columns = {},
                                     std::span<const std::uint8_t> active_mask    = {});
    [[nodiscard]] bool begin_ragged(std::uint32_t flight_slot, std::uint32_t tokens,
                                    std::span<const std::uint32_t> offsets,
                                    std::span<const TokenId> history, std::span<const TokenId> ids,
                                    std::span<const std::uint8_t> active_mask = {});
    // Keep source alive through the asynchronous D2H. Each call appends a dense
    // vector or a pitched [count_per_row, rows] slice, ordered after compute.
    void append_device_tokens(std::uint32_t flight_slot, const Tensor& source,
                              std::uint32_t count_per_row, ExecutionView compute);
    [[nodiscard]] bool prefetch(std::uint32_t origin, const model::NgramLookaheadRange&,
                                std::span<const std::uint8_t> active_mask = {});
    [[nodiscard]] bool try_claim(std::uint32_t flight_slot, const model::SequenceStepWork&,
                                 std::span<const std::uint8_t> active_mask = {});
    void progress() noexcept;
    // Each layer is borrowed once. Wait on its ready event before the first
    // reader. Errors are raised only to the owner of the affected flight.
    [[nodiscard]] std::optional<LayerView> try_consume_layer(std::uint32_t flight_slot,
                                                             std::size_t layer);
    // Fence the final reader of every borrowed layer (including graph replay).
    void mark_consumed(std::uint32_t flight_slot, ExecutionView compute);
    void cancel(std::uint32_t flight_slot) noexcept;
    void cancel_all() noexcept;
    [[nodiscard]] bool is_retired(std::uint32_t flight_slot) const noexcept;
    [[nodiscard]] std::exception_ptr unrecoverable_error() const noexcept;
    void drain() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::models::common::ngram
