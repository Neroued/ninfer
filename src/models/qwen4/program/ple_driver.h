#pragma once

#include "models/common/graph/target_body.h"
#include "models/qwen4/execution/text.h"
#include "models/qwen4/program/buffers.h"
#include "models/qwen4/work.h"
#include "models/qwen4/ple/input.h"
#include "ninfer/observability/resources.h"

namespace ninfer::models::qwen4 {
class Resources;

class PleDriver {
public:
    PleDriver(const execution::Parameters&, Resources&, DeviceContext&);
    ~PleDriver();
    bool requires_handoff() const noexcept;
    bool require(std::optional<ple::Ticket>&, runtime::ExecutionTicket, std::span<const WorkRow>,
                 std::uint32_t tokens, std::uint32_t rows, bool proposals = false,
                 std::span<const std::uint32_t> segments = {});
    void lookup(const execution::BatchView&, ParallelExecution*, const PackedInputLayout* = nullptr,
                const ops::RaggedSequenceView* = nullptr);
    const CudaCompletionEvent* collective_ready() const;
    void wait_for_lookup(cudaStream_t) const;
    bool consume(std::optional<ple::Ticket>, execution::TextRun*, const execution::BatchView&,
                 const std::function<void(std::uint32_t)>& launch_hook = {});
    void prefetch(const PlePrefetch&);
    void append(std::optional<ple::Ticket>, const Tensor&, std::span<const std::uint32_t>,
                std::uint32_t step);
    void proposal_submitted(ple::Ticket, std::span<const std::uint32_t>, std::uint32_t steps);
    void append_block(std::optional<ple::Ticket>, const Tensor&, std::span<const std::uint32_t>);
    void proposal_block_submitted(ple::Ticket, std::span<const std::uint32_t>, std::uint32_t steps);
    void bind_proposal_block(ProposalCapture&, const Tensor&);
    void seal(std::optional<ple::Ticket>, std::span<const std::uint32_t> extents);
    bool input_ready(std::optional<ple::Ticket>, const CudaCompletionEvent&) const;
    std::span<const TokenId> verify_input(std::optional<ple::Ticket>, std::uint32_t row,
                                          const TokenId* readback, int width, int count) const;
    void bind_proposal(ProposalCapture&, std::function<Tensor(std::uint32_t)> ids);
    void graph_handoff(execution::TextRun&, const execution::BatchView&, std::uint32_t slot,
                       CudaExecutionView);
    void graph_consume(execution::TextRun&, const execution::BatchView&);
    void prepare_graph_inputs();
    void progress();
    void cancel(runtime::ExecutionTicket);
    void cancel_sequence(std::uint64_t);
    bool retired(runtime::ExecutionTicket) const;
    void drain();
    std::uint64_t uploaded_bytes() const;
    std::optional<PleReadStats> stats() const;
private:
    struct HostPle;
    struct DevicePle;

    struct DisabledPle {};

    std::variant<DisabledPle, std::unique_ptr<HostPle>, std::unique_ptr<DevicePle>> mode_;
    HostPle* host() const;
    DevicePle* device() const;
};
} // namespace ninfer::models::qwen4
