#pragma once

#include "models/qwen4_exp/parallel/wire.h"
#include "models/qwen4_exp/wire.h"
#include "runtime/executor/protocol.h"
#include "runtime/executor/input.h"
#include "models/common/qwen/vision/control.h"
#include "models/common/vision/input.h"

namespace ninfer::models::qwen4_exp {

struct GroupExecutionPlan {
    SessionPlan session;
    runtime::ExecutionCapacity capacity;
};

[[nodiscard]] GroupExecutionPlan plan_group_execution(const ParallelPlan&,
                                                      std::span<const RankExecutionDescription>);
[[nodiscard]] GroupExecutionPlan plan_group_execution(const ParallelPlan&,
                                                      std::span<const RankExecutionDescription>,
                                                      std::uint32_t replica_id);

class ExecutionCodec {
public:
    ExecutionCodec(const ModelDefinition&, const RankExecutionDescription&,
                   const distributed::ExecutionTopology&);

    [[nodiscard]] runtime::protocol::ControlBudget control_budget() const noexcept {
        return budget_;
    }

    void bind_input_storage(MemorySpan storage) { vision_transport_.bind_storage(storage); }

    void validate_work(const Work&, runtime::FrameKind) const;
    void validate_decision(const Work&, const runtime::DecisionRequest&,
                           const runtime::DecisionInput&) const;
    void validate_commit(const Work&, const Result&, const Commit&) const;
    [[nodiscard]] bool is_auto_retire(const Work&) const noexcept;
    [[nodiscard]] runtime::protocol::Scope scope(const Work&,
                                                 const distributed::ExecutionTopology&) const;
    [[nodiscard]] std::vector<runtime::InputResource>
    prepare_inputs(const Work&, const distributed::ExecutionTopology&);
    [[nodiscard]] std::vector<runtime::InputRelease> retire_inputs(const Work&);
    [[nodiscard]] std::optional<std::uint64_t> receive_input(distributed::wire::Kind,
                                                             std::span<const std::byte>);

    void encode_work(distributed::wire::Encoder&, const Work&, distributed::RankId) const;
    [[nodiscard]] Work decode_work(distributed::wire::Decoder&) const;
    void encode_commit(distributed::wire::Encoder&, const Commit&, distributed::RankId) const;
    [[nodiscard]] Commit decode_commit(distributed::wire::Decoder&) const;
    void encode_result(distributed::wire::Encoder&, const Result&) const;
    [[nodiscard]] Result decode_result(distributed::wire::Decoder&) const;

    [[nodiscard]] Result merge_context_results(const runtime::protocol::Scope&,
                                               const std::vector<std::optional<Result>>&) const;

private:
    struct VisionBatchCodec {
        static void encode_batch(distributed::wire::Encoder&, const qwen::VisionEncoderBatch&);
        static void decode_batch(distributed::wire::Decoder&, qwen::VisionEncoderBatch&);
    };

    WorkContract contract_;
    runtime::protocol::ControlBudget budget_;
    runtime::protocol::Scope scope_;
    std::vector<distributed::RankId> stage0_ranks_;
    vision::InputTransport<qwen::VisionWork, qwen::VisionWindowInput, VisionBatchCodec>
        vision_transport_{0, 1, 0, 0};
};

} // namespace ninfer::models::qwen4_exp
