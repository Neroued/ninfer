#pragma once

#include "models/qwen4/ple/upload.h"
#include "models/qwen4/ple/prepare.h"
#include "runtime/executor/contract.h"

#include <optional>

namespace ninfer::models::qwen4 {

struct ExecutionShape;

class PlePipeline {
public:
    PlePipeline(const ExecutionShape&, const DeviceContext&, CudaExecutionView transfer,
                MemorySpan handoff, ple::UploadSlots*, std::unique_ptr<ple::PrepareService>&);
    ~PlePipeline();
    // A missing ticket means the required slot is still retiring. Successful calls claim
    // matching prefetch work for this execution and copy all input identities and IDs.
    [[nodiscard]] std::optional<ple::Ticket> try_require(runtime::ExecutionTicket,
                                                         std::uint32_t tokens,
                                                         std::uint32_t physical_rows,
                                                         std::span<const ple::InputRow>);
    [[nodiscard]] std::optional<ple::Ticket> try_begin(runtime::ExecutionTicket,
                                                       std::uint32_t tokens,
                                                       std::uint32_t physical_rows,
                                                       std::span<const ple::InputRow>);
    [[nodiscard]] std::optional<ple::Ticket> try_require_ragged(runtime::ExecutionTicket,
                                                                std::uint32_t total_tokens,
                                                                std::span<const ple::InputRow>);
    void append_device(ple::Ticket, const Tensor& ids, std::span<const std::uint32_t> extents,
                       std::uint32_t step);
    // Capture only the CUDA handoff. Host bookkeeping follows the submitted chain replay.
    void capture_append(std::uint32_t slot, const Tensor& ids, std::uint32_t step,
                        CudaExecutionView);
    void append_submitted(ple::Ticket, std::span<const std::uint32_t> extents, std::uint32_t step);
    void append_device_block(ple::Ticket, const Tensor&, std::span<const std::uint32_t> extents);
    void capture_append_block(std::uint32_t slot, const Tensor&, CudaExecutionView);
    void append_block_submitted(ple::Ticket, std::span<const std::uint32_t> extents,
                                std::uint32_t steps);
    void seal(ple::Ticket, std::span<const std::uint32_t> valid_columns);
    [[nodiscard]] bool input_ready(ple::Ticket);
    // IDs are available once appends have retired, before embedding preparation completes.
    // The borrowed input remains valid until progress() retires this window.
    [[nodiscard]] std::span<const std::int32_t> input(ple::Ticket, std::uint32_t row);
    void prefetch(std::uint32_t tokens, std::span<const ple::InputRow>);
    // Returns after upload submission; the consumer waits on DeviceEmbedding::ready and
    // records DeviceEmbedding::consumed after its last reader, including graph replay.
    [[nodiscard]] std::optional<ple::DeviceEmbedding> try_consume(ple::Ticket);
    void consumer_submitted(ple::Ticket);
    void progress();
    void cancel(runtime::ExecutionTicket);
    // Drops unclaimed prefetch only; an owned batch is cancelled through its execution ticket.
    void cancel_sequence(std::uint64_t sequence);
    [[nodiscard]] bool retired(runtime::ExecutionTicket) const;
    [[nodiscard]] bool idle() const;
    // Terminal shutdown; stops the Host producer and retires CUDA consumers. Repeated calls
    // are harmless. Ordinary execution advances through progress() and readiness queries.
    void drain();
private:
    struct Window {
        ple::Ticket ticket;
        std::optional<runtime::ExecutionTicket> owner;
        std::uint32_t tokens = 0, physical_rows = 0;
        bool allocated = false;
        ple::InputPrefixes prefixes{};
        std::vector<std::uint32_t> valid; // Requested final lengths while draft DMAs are in flight.
        void reset();
        bool seal_requested = false, sealed = false;
        bool ragged                = false;
        std::uint32_t append_count = 0, next_append = 0, block_steps = 0;
        bool uploaded = false, acquired = false, consumed = false, cancelled = false;
        std::exception_ptr error;
    };

    struct DeviceAppend {
        CudaCompletionEvent produced, copied;
        std::vector<std::uint8_t> lengths;
        bool pending = false;

        DeviceAppend(const DeviceContext& device, std::uint32_t capacity)
            : produced(device), copied(device), lengths(capacity) {}
    };

    [[nodiscard]] bool matches(const Window&, std::uint32_t, std::uint32_t,
                               std::span<const ple::InputRow>) const;
    [[nodiscard]] std::optional<ple::Ticket> prepare(std::uint32_t, std::uint32_t,
                                                     std::span<const ple::InputRow>,
                                                     std::optional<runtime::ExecutionTicket> owner,
                                                     bool complete);
    Window& window(ple::Ticket);
    void collect_appends(Window&);
    void submit_append(Window&, DeviceAppend&, const Tensor&, MemorySpan destination);
    [[nodiscard]] std::uint32_t appends_per_slot() const noexcept;
    [[nodiscard]] MemorySpan append_destination(std::uint32_t slot, std::uint32_t step,
                                                std::uint32_t batch);
    void abandon_consumer(Window&);
    void cancel(Window&);
    const ExecutionShape& shape_;
    CudaExecutionView transfer_;
    MemorySpan handoff_;
    ple::UploadSlots* upload_;
    std::unique_ptr<ple::PrepareService>& prepare_;
    CudaExecutionView cuda_;
    std::array<Window, 2> windows_;
    std::vector<ple::Append> additions_;
    std::vector<DeviceAppend> appends_;
    bool drained_ = false;
};

} // namespace ninfer::models::qwen4
