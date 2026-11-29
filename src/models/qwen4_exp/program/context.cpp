#include "models/qwen4_exp/program/internal.h"
#include "core/transfer.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp::detail {

ContextFrame
RankProgramImpl::begin_context_frame(const runtime::ExecutionRequest<ExecutionTypes>& req) {
    ContextFrame f;
    f.request = req;
    resources.context_actions->submit(
        local_actions(f.request.work.actions, parameters.profile->local.rank));
    const auto& work      = std::get<ContextWork>(f.request.work.operation);
    const auto transfer   = device.transfer_view();
    const auto vocabulary = parameters.profile->public_tokens;
    auto* counts          = static_cast<std::int32_t*>(resources.context_counts().data);
    for (const auto id : work.releases) {
        auto& resident = binding(id);
        if (host_ple) host_ple->cancel_sequence(resident.member.sequence.value);
        retire_vision(resident);
        bindings[id.lane.value].reset();
    }
    bool restored_counts = false;
    for (const auto& input : work.bindings) {
        const auto lane = input.member.residency.lane.value;
        if (bindings[lane]) retire_vision(*bindings[lane]);
        bindings[lane].emplace(ResidentBinding{input.member});
        if (resources.buffers().token_counts) {
            auto output = device_tensor(*resources.buffers().token_counts).slice(1, lane, 1);
            if (input.counts.empty()) {
                CUDA_CHECK(cudaMemsetAsync(output.data, 0, output.bytes(), transfer.stream()));
            } else {
                if (restored_counts) CUDA_CHECK(cudaStreamSynchronize(transfer.stream()));
                input.counts.restore({counts, vocabulary});
                copy_bytes_async({output.data, output.bytes(), transfer.device()},
                                 {counts, output.bytes(), Device::cpu(), true}, transfer);
                restored_counts = true;
            }
        }
    }
    f.submitted = true;
    context_done.record(transfer.stream());
    return f;
}

bool RankProgramImpl::context_frame_ready(const ContextFrame&) const {
    return context_done.ready();
}

std::pair<Result, RankExecutionObservation>
RankProgramImpl::finish_context_frame(ContextFrame&) {
    ContextResult result;
    const auto observations = resources.context_actions->observations();
    result.transfers.assign(observations.begin(), observations.end());
    resources.context_actions->finish();
    return {Result(std::move(result)), retirement_observation()};
}

} // namespace ninfer::models::qwen4_exp::detail
