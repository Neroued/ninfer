#pragma once

#include "ninfer/core/context_bridge.h"
#include "ninfer/model/contract.h"
#include "qwen4/ple/hash.h"
#include "qwen4/ple/upload.h"

#include <memory>
#include <optional>

namespace ninfer::comm {
class CollectiveGroup;
}

namespace ninfer::models::qwen4 {
struct PleLayerWeights;
}

namespace ninfer::models::qwen4::ple {

class HostTable;
class DiskTable;

// Shared production Device PLE lookup + optional stage/attn_tp AllReduce(Sum).
void run_device_ple_lookup_batched(const PleLayerWeights& weights,
                                   const ops::NgramHashParameters& hash, TokenId eos,
                                   comm::CollectiveGroup* ple_group, const Tensor& token_ids,
                                   const Tensor& valid_columns,
                                   const ops::PleTokenTailView& before, Tensor& embedding,
                                   const ExecutionView& exec);
void run_device_ple_lookup_ragged(const PleLayerWeights& weights,
                                  const ops::NgramHashParameters& hash, TokenId eos,
                                  comm::CollectiveGroup* ple_group, const Tensor& token_ids,
                                  const ops::RaggedBatchView& batch,
                                  const ops::PleTokenTailView& before, Tensor& embedding,
                                  const ExecutionView& exec);

// Single program-thread facade. The device context, weights, group and tables
// passed by reference are borrowed through drain. Each DiskTable has one driver.
class PleDriver {
public:
    PleDriver(); // Disabled
    PleDriver(const PleLayerWeights&, const LookupParameters&, TokenId eos,
              const PleDeviceShardAssignment&, comm::CollectiveGroup* ple_device_group = nullptr);
    PleDriver(const DeviceContext&, const HostTable&, TokenId eos, std::uint32_t max_step_tokens,
              std::uint32_t host_workers = 2);
    PleDriver(const DeviceContext&, DiskTable&, TokenId eos, std::uint32_t max_step_tokens);
    ~PleDriver();

    [[nodiscard]] bool requires_handoff() const noexcept;
    [[nodiscard]] bool is_host_ram() const noexcept;
    void run_device_lookup_batched(const Tensor& token_ids, const Tensor& valid_columns,
                                   const ops::PleTokenTailView& before, Tensor& embedding,
                                   const ExecutionView& exec) const;
    void run_device_lookup_ragged(const Tensor& token_ids, const ops::RaggedBatchView& batch,
                                  const ops::PleTokenTailView& before, Tensor& embedding,
                                  const ExecutionView& exec) const;

    // False means both upload slots are busy or this flight is still retiring.
    // Host data is copied before return. Batched prefixes are dense [prefix,B].
    // Optional valid_columns includes the final extent after all device appends.
    [[nodiscard]] bool begin_batched(std::uint32_t flight_slot, std::uint32_t rows,
                                     std::uint32_t tokens,
                                     std::span<const TokenTail> ple_prev_tails,
                                     std::span<const TokenId> initial_tokens,
                                     bool expect_device_append,
                                     std::span<const std::uint32_t> valid_columns = {},
                                     ExecutionView inline_upload_stream = {});
    [[nodiscard]] bool begin_ragged(std::uint32_t flight_slot, std::uint32_t total_tokens,
                                    std::span<const std::uint32_t> seg_offsets,
                                    std::span<const TokenTail> ple_prev_tails,
                                    std::span<const TokenId> token_ids);
    // Submit only into a spare slot. The originating step may cancel this prediction,
    // but its own retirement never depends on it. A single prefill/replay row can take
    // ownership before or after upload. Any other demand supersedes the prediction.
    bool prefetch(std::uint32_t origin, const model::NgramLookaheadRange& hint);
    [[nodiscard]] bool try_claim(std::uint32_t flight_slot, const model::SequenceStepWork& row);

    // Append [count_per_row,B] (or a single [B] column), ordered after compute.
    // Keep the source alive and unmodified through D2H on the transfer stream.
    void append_device_tokens(std::uint32_t flight_slot, const Tensor& device_tokens_i32,
                              std::uint32_t count_per_row, ExecutionView compute_exec);

    void progress() noexcept;
    // Once acquired, wait on ready_event on the reader stream before using the tensor.
    // Throws this flight's deferred preparation/upload error (if any) without affecting peers.
    // Call mark_consumed after the final reader or graph replay. An unmarked borrowed
    // view abandoned via cancel is fenced on the context's default compute stream.
    [[nodiscard]] std::optional<DeviceEmbeddingView> try_consume(std::uint32_t flight_slot);
    void mark_consumed(std::uint32_t flight_slot, ExecutionView compute_exec);
    [[nodiscard]] Tensor stage_for_compute(const DeviceEmbeddingView&, ExecutionView);
    void cancel(std::uint32_t flight_slot) noexcept;
    void cancel_all() noexcept;
    [[nodiscard]] bool is_retired(std::uint32_t flight_slot) const noexcept;
    // Report device fence errors to the execution backend. Preparation errors stay per flight.
    [[nodiscard]] const GpuStepFailure& unrecoverable_error() const noexcept;
    void drain() noexcept; // Terminal.

private:
    struct DeviceLookup;
    struct Handoff;
    std::unique_ptr<DeviceLookup> device_;
    std::unique_ptr<Handoff> handoff_;
};

} // namespace ninfer::models::qwen4::ple
