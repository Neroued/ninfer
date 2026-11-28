#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/execution/text.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

// --- Qwen35StageKernel forwarding into RankProgramImpl ---

void Qwen35StageKernel::validate_work(const Work& work, runtime::FrameKind kind) const {
    owner_.validate_work_impl(work, kind);
}

Qwen35StageKernel::SlotState
Qwen35StageKernel::begin_compute(const runtime::ExecutionRequest<ExecutionTypes>& req) {
    return owner_.begin_compute_op(req);
}

runtime::stage::ForwardStepOutcome
Qwen35StageKernel::advance_forward(SlotState& slot,
                                   std::deque<runtime::ExecutionEvent<ExecutionTypes>>& out) {
    EventsGuard guard(owner_.active_events, &out);
    return owner_.advance_compute_op(*slot);
}

void Qwen35StageKernel::validate_decision(const SlotState& slot,
                                          const runtime::DecisionInput& input) const {
    owner_.validate_decision_op(*slot, input);
}

void Qwen35StageKernel::supply_decision(SlotState& slot, runtime::CommandSequence command,
                                        runtime::DecisionInput&& input,
                                        std::deque<runtime::ExecutionEvent<ExecutionTypes>>&) {
    slot->last_command      = command;
    slot->decision          = std::move(input);
    slot->decision_supplied = true;
}

bool Qwen35StageKernel::result_ready(const SlotState&) const {
    return owner_.result_ready.ready();
}

Result Qwen35StageKernel::collect_result(SlotState& slot) {
    return owner_.collect_compute_result(*slot);
}

void Qwen35StageKernel::prepare_commit(const SlotState& slot, Commit& commit) const {
    owner_.prepare_commit_op(*slot, commit);
}

void Qwen35StageKernel::begin_commit(SlotState& slot, runtime::CommandSequence command,
                                     Commit&& value) {
    owner_.begin_commit_op(*slot, command, std::move(value));
}

bool Qwen35StageKernel::can_discard(const SlotState&, runtime::stage::FlightPhase phase) const {
    return phase != runtime::stage::FlightPhase::Retiring &&
           phase != runtime::stage::FlightPhase::Discarding;
}

void Qwen35StageKernel::begin_discard(SlotState& slot, runtime::CommandSequence command) {
    owner_.begin_discard_op(*slot, command);
}

bool Qwen35StageKernel::retire_ready(const SlotState& slot) const {
    return slot->retire_immediate || owner_.compute_retired.ready();
}

RankExecutionObservation Qwen35StageKernel::finish_retire(SlotState& slot) {
    return owner_.finish_retire_op(*slot);
}

Qwen35StageKernel::ContextState
Qwen35StageKernel::begin_context(const runtime::ExecutionRequest<ExecutionTypes>& req) {
    return owner_.begin_context_op(req);
}

bool Qwen35StageKernel::context_ready(const ContextState&) const {
    return owner_.context_ready.ready();
}

std::pair<Result, RankExecutionObservation>
Qwen35StageKernel::finish_context(ContextState& state) {
    return owner_.finish_context_op(*state);
}

void Qwen35StageKernel::drain_device() { owner_.drain_device_impl(); }

RankMemoryUsage Qwen35StageKernel::observe_resources() const { return owner_.observe_resources(); }

void Qwen35StageKernel::reset_measurement_peaks() noexcept { owner_.reset_measurement_peaks(); }

// --- RankProgramImpl ---

RankProgramImpl::RankProgramImpl(const execution::Parameters& values, const SequencePlanImpl& plan,
                                 DeviceContext& context, const StartupObserver& observer)
    : parameters(values), device(context), capacity(plan.capacity),
      max_concurrency(plan.max_concurrency), batch_execution(plan.batch_execution),
      decode_routes(plan.decode_routes), prefill_chunk(plan.prefill_chunk),
      draft_window(plan.draft_window), backend(plan.speculative_backend),
      proposal_head(plan.proposal_head), use_cuda_graph(plan.use_cuda_graph),
      kv_storage(plan.kv_storage), workspace_plan(plan.workspace),
      resources(context, plan.persistent, plan.workspace, observer),
      context_counts(plan.persistent.pinned_context_counts_bytes()),
      residencies(plan.max_concurrency), validation_marks(plan.max_concurrency),
      result_ready(context), drafts_ready(context), compute_retired(context),
      context_ready(context), prefill_timer(context), gpu_timer(context, plan.gpu_timing) {
    if (parameters.profile != plan.profile || parameters.profile->options != plan.features)
        throw std::invalid_argument("Qwen3.5 rank parameters differ from the prepared plan");
    std::vector<context::ContextTableStorage> tables{{0, &resources.decoder.text_kv.tables()}};
    if (auto* cache = resources.backend_kv()) tables.push_back({1, &cache->tables()});
    storage = std::make_unique<context::ContextStorage>(resources.context.span(),
                                                        resources.host_context.span(), tables);
    compute_actions =
        std::make_unique<context::ContextMigration>(device, *storage, device.execution_view());
    context_actions = std::make_unique<context::ContextMigration>(device, *storage);
    if (plan.moe) {
        std::vector<const moe::Parameters*> layers;
        for (const auto& block : parameters.text.layers)
            if (const auto* layer = std::get_if<moe::Parameters>(&block.ffn))
                layers.push_back(layer);
        resources.moe = plan.moe->create(layers, parameters.model.expert_banks(), device,
                                         plan.graph_probe ? moe::ResourcePurpose::GraphCalibration
                                                          : moe::ResourcePurpose::Execution);
    }
    const runtime::stage::StageRole role{0U, 1U};
    runtime_ = std::make_unique<
        runtime::stage::StageProgramRuntime<ExecutionTypes, Qwen35StageKernel>>(
        role, runtime::ExecutionCapacity{1, 1}, Qwen35StageKernel(*this));
}

RankProgramImpl::~RankProgramImpl() {
    try {
        drain();
    } catch (...) {
        device.bind_to_current_thread_noexcept();
        (void)cudaStreamSynchronize(device.stream());
        (void)cudaStreamSynchronize(device.transfer_stream());
    }
    runtime_.reset();
}

void RankProgramImpl::install_residencies(const ContextWork& work) {
    const auto vocabulary = static_cast<std::size_t>(parameters.profile->public_tokens);
    for (auto id : work.releases) {
        auto& residency = residencies[id.lane.value];
        if (!residency.installed || residency.id != id)
            throw std::logic_error("Qwen3.5 release no longer matches its residency");
        if (resources.vision) {
            const auto* active = resources.vision->current();
            if (active && active->owner.residency == residency.id)
                resources.vision->release(active->id);
        }
        residency.installed = false;
    }
    auto* counts = static_cast<std::int32_t*>(context_counts.data());
    for (const auto& binding : work.bindings) {
        const auto lane = binding.member.residency.lane.value;
        auto& residency = residencies[lane];
        if (resources.vision) {
            const auto* active = resources.vision->current();
            if (active && active->owner.residency == residency.id)
                resources.vision->release(active->id);
        }
        residency.id        = binding.member.residency;
        residency.sequence  = binding.member.sequence;
        residency.installed = true;
        residency.penalties =
            binding.sampling.presence_penalty != 0.0F || binding.sampling.frequency_penalty != 0.0F;
        if (!resources.token_counts.data || !residency.penalties) continue;
        Tensor destination = resources.token_counts.slice(1, static_cast<int>(lane), 1);
        if (binding.counts.empty()) {
            CUDA_CHECK(cudaMemsetAsync(destination.data, 0, destination.bytes(),
                                       device.transfer_stream()));
            continue;
        }
        binding.counts.restore({counts, vocabulary});
        CUDA_CHECK(cudaMemcpyAsync(destination.data, counts, vocabulary * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.transfer_stream()));
    }
}

void RankProgramImpl::validate_work(const Work& work, runtime::FrameKind kind) const {
    runtime_->validate_work(work, kind);
}

void RankProgramImpl::validate_decision(runtime::ExecutionTicket ticket,
                                        const runtime::DecisionInput& input) const {
    runtime_->validate_decision(ticket, input);
}

bool RankProgramImpl::can_commit(runtime::ExecutionTicket ticket) const noexcept {
    return runtime_->can_commit(ticket);
}

void RankProgramImpl::prepare_commit(runtime::ExecutionTicket ticket, Commit& value) const {
    runtime_->prepare_commit(ticket, value);
}

void RankProgramImpl::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    runtime_->start(std::move(request));
}

void RankProgramImpl::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             runtime::DecisionInput&& input) {
    runtime_->supply(ticket, command, std::move(input));
}

void RankProgramImpl::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             Commit&& value) {
    runtime_->commit(ticket, command, std::move(value));
}

bool RankProgramImpl::can_discard(runtime::ExecutionTicket ticket) const {
    return runtime_->can_discard(ticket);
}

void RankProgramImpl::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    runtime_->discard(ticket, command);
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgramImpl::poll() {
    return runtime_->poll();
}

void RankProgramImpl::drain() {
    if (runtime_)
        runtime_->drain();
    else
        drain_device_impl();
}

std::unique_ptr<ComputeOperation>
RankProgramImpl::begin_compute_op(const runtime::ExecutionRequest<ExecutionTypes>& request) {
    gpu_timer.begin();
    auto op = std::make_unique<ComputeOperation>(runtime::ExecutionRequest<ExecutionTypes>(request));
    compute = op.get();
    compute_actions->submit(op->request.work.context);
    initialize_inputs(*op);
    return op;
}

void RankProgramImpl::begin_commit_op(ComputeOperation& operation,
                                      runtime::CommandSequence command, Commit&& value) {
    gpu_timer.resolve();
    operation.last_command = command;
    operation.commit       = std::move(value);
    operation.stage        = ComputeStage::Commit;
    launch_commit(operation);
}

void RankProgramImpl::begin_discard_op(ComputeOperation& operation,
                                       runtime::CommandSequence command) {
    gpu_timer.resolve();
    operation.last_command = command;
    operation.cancelled    = true;
    if (operation.text) {
        operation.text->cancel();
        operation.text.reset();
    }
    if (operation.graph_target) {
        operation.graph_target->cancel();
        operation.graph_target = nullptr;
    }
    if (resources.moe) resources.moe->cancel();
    gpu_timer.record_retirement();
    compute_retired.record(device.stream());
    operation.stage = ComputeStage::Retiring;
}

RankExecutionObservation RankProgramImpl::finish_retire_op(ComputeOperation& operation) {
    return finalize_retire(operation);
}

std::unique_ptr<ContextOperation>
RankProgramImpl::begin_context_op(const runtime::ExecutionRequest<ExecutionTypes>& request) {
    auto op = std::make_unique<ContextOperation>(ContextOperation{request, request.command});
    context_actions->submit(op->request.work.context);
    install_residencies(std::get<ContextWork>(op->request.work.operation));
    context_ready.record(device.transfer_stream());
    return op;
}

std::pair<Result, RankExecutionObservation>
RankProgramImpl::finish_context_op(ContextOperation&) {
    const auto transfers = context_actions->observations();
    ContextResult result;
    result.transfers.assign(transfers.begin(), transfers.end());
    context_actions->finish();
    return {Result{std::move(result)}, retirement_observation()};
}

void RankProgramImpl::drain_device_impl() {
    std::exception_ptr failure;
    const auto attempt = [&](auto&& action) {
        try {
            action();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    };
    attempt([&] { device.bind_to_current_thread(); });
    if (compute && compute->text) attempt([&] { compute->text->cancel(); });
    if (compute && compute->graph_target) attempt([&] { compute->graph_target->cancel(); });
    if (resources.moe) {
        attempt([&] { resources.moe->cancel(); });
        attempt([&] { resources.moe->synchronize(); });
    }
    attempt([&] { compute_actions->drain(); });
    attempt([&] { context_actions->drain(); });
    const auto wait_stream = [](cudaStream_t stream) {
        const auto status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("Qwen3.5 stream drain: ") +
                                     cudaGetErrorString(status));
    };
    attempt([&] { wait_stream(device.transfer_stream()); });
    attempt([&] { wait_stream(device.stream()); });
    compute = nullptr;
    if (resources.vision)
        if (const auto* active = resources.vision->current()) resources.vision->release(active->id);
    if (failure) std::rethrow_exception(failure);
}

} // namespace ninfer::models::qwen3_5::detail
