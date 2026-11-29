#include "models/glm5next/program/internal.h"

#include "core/transfer.h"
#include "models/glm5next/program/graph_inputs.h"

#include <algorithm>

namespace ninfer::models::glm5next::detail {
namespace {
bool same(const runtime::ExecutionMember& a, const runtime::ExecutionMember& b) {
    return a.sequence == b.sequence && a.residency == b.residency;
}
} // namespace

// --- Glm5StageKernel forwarding into RankProgramImpl under RAII FrameGuard ---

void Glm5StageKernel::validate_work(const Work& work, runtime::FrameKind kind) const {
    owner_.validate_work_impl(work, kind);
}

bool Glm5StageKernel::is_auto_retire(const Work& work) const noexcept {
    if (const auto* z = std::get_if<ZeroSourceWork>(&work.operation)) return z->auto_retire;
    return false;
}

Glm5StageKernel::SlotState
Glm5StageKernel::begin_compute(const runtime::ExecutionRequest<ExecutionTypes>& req) {
    return owner_.begin_compute_frame(req);
}

runtime::stage::ForwardStepOutcome
Glm5StageKernel::advance_forward(SlotState& slot,
                                 std::deque<runtime::ExecutionEvent<ExecutionTypes>>& out) {
    FrameGuard guard(owner_.compute, slot.get(), owner_.active_events, &out);
    return owner_.advance_compute_frame();
}

void Glm5StageKernel::validate_decision(const SlotState& slot,
                                        const runtime::DecisionInput& input) const {
    owner_.validate_decision_frame(*slot, input);
}

void Glm5StageKernel::supply_decision(SlotState& slot, runtime::CommandSequence command,
                                      runtime::DecisionInput&& input,
                                      std::deque<runtime::ExecutionEvent<ExecutionTypes>>&) {
    slot->decision   = std::move(input);
    slot->retirement = command;
}

bool Glm5StageKernel::result_ready(const SlotState& slot) const {
    return slot->score_ready || owner_.compute_done.ready();
}

Result Glm5StageKernel::collect_result(SlotState& slot) {
    FrameGuard guard(owner_.compute, slot.get(), owner_.active_events, nullptr);
    return owner_.collect_frame_result();
}

void Glm5StageKernel::prepare_commit(const SlotState& slot, const Commit& commit) const {
    owner_.prepare_commit_frame(*slot, commit);
}

void Glm5StageKernel::begin_commit(SlotState& slot, runtime::CommandSequence command,
                                   Commit&& commit) {
    FrameGuard guard(owner_.compute, slot.get(), owner_.active_events, nullptr);
    owner_.begin_commit_frame(command, std::move(commit));
}

bool Glm5StageKernel::can_discard(const SlotState& slot, runtime::stage::FlightPhase phase) const {
    if (phase == runtime::stage::FlightPhase::PendingCommit ||
        phase == runtime::stage::FlightPhase::AwaitResult)
        return true;
    return phase == runtime::stage::FlightPhase::Decision && !slot->decision;
}

void Glm5StageKernel::begin_discard(SlotState& slot, runtime::CommandSequence command) {
    FrameGuard guard(owner_.compute, slot.get(), owner_.active_events, nullptr);
    owner_.begin_discard_frame(command);
}

bool Glm5StageKernel::retire_ready(const SlotState&) const { return owner_.compute_done.ready(); }

RankExecutionObservation Glm5StageKernel::finish_retire(SlotState& slot) {
    FrameGuard guard(owner_.compute, slot.get(), owner_.active_events, nullptr);
    return owner_.finish_retire_frame();
}

Glm5StageKernel::ContextState
Glm5StageKernel::begin_context(const runtime::ExecutionRequest<ExecutionTypes>& req) {
    return owner_.begin_context_frame(req);
}

bool Glm5StageKernel::context_ready(const ContextState&) const {
    return owner_.context_done.ready();
}

std::pair<Result, RankExecutionObservation>
Glm5StageKernel::finish_context(ContextState& state) {
    return owner_.finish_context_frame(*state);
}

void Glm5StageKernel::drain_device() { owner_.drain_device_impl(); }

RankMemoryUsage Glm5StageKernel::observe_resources() const { return owner_.memory(); }

void Glm5StageKernel::reset_measurement_peaks() noexcept { owner_.reset_peaks(); }

// --- RankProgramImpl ---

RankProgramImpl::RankProgramImpl(const execution::Parameters& p, std::unique_ptr<Resources> r,
                                 DeviceContext& d, ParallelBinding binding,
                                 const distributed::Group* expert)
    : parameters(p), device(d), cuda(d.execution_view()), owner(std::move(r)), resources(*owner),
      shape(resources.plan.shape), frame(resources.plan.frame), timer(d, shape.gpu_timing),
      compute_done(d), context_done(d), drafts_done(d) {
    bindings.resize(shape.max_concurrency);
    if (p.profile != resources.plan.profile)
        throw std::invalid_argument("GLM5Next resources have another profile");
    if (binding.group) parallel.emplace(binding);
    if (expert) expert_parallel.emplace(ParallelBinding{expert});
    if (p.profile->local.size != (parallel ? parallel->size() : 1))
        throw std::invalid_argument("GLM5Next communication differs from weight partition");
    if (shape.gpu_timing) prefill_timer.emplace(d);
    const auto& local = p.profile->local;
    const runtime::stage::StageRole role{local.pp_rank, std::max<std::uint32_t>(1U, local.pp_size)};
    runtime_ = std::make_unique<
        runtime::stage::StageProgramRuntime<ExecutionTypes, Glm5StageKernel>>(
        role, RankProgram::capacity(), Glm5StageKernel(*this));
}

RankProgramImpl::~RankProgramImpl() {
    try {
        drain();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
    }
    runtime_.reset();
    graphs.reset();
    graph_inputs.reset();
}

WorkContract RankProgramImpl::contract() const {
    return {shape,
            resources.plan.batches,
            parameters.profile->config.text.vocabulary,
            parameters.profile->public_tokens,
            parameters.profile->local.size,
            resources.vision ? resources.vision->capacity().max_features : 0,
            parameters.profile->control_token_limit,
            resources.plan.decode_routes};
}

void RankProgramImpl::validate_work(const Work& work, runtime::FrameKind kind) const {
    runtime_->validate_work(work, kind);
}

void RankProgramImpl::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    if (drained) throw std::logic_error("GLM5Next Program is drained");
    runtime_->start(std::move(request));
}

void RankProgramImpl::validate_decision(runtime::ExecutionTicket ticket,
                                        const runtime::DecisionInput& in) const {
    runtime_->validate_decision(ticket, in);
}

void RankProgramImpl::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             runtime::DecisionInput&& in) {
    runtime_->supply(ticket, command, std::move(in));
}

bool RankProgramImpl::can_commit(runtime::ExecutionTicket ticket) const noexcept {
    return runtime_->can_commit(ticket);
}

void RankProgramImpl::prepare_commit(runtime::ExecutionTicket ticket, Commit& commit) const {
    runtime_->prepare_commit(ticket, commit);
}

void RankProgramImpl::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             Commit&& commit) {
    runtime_->commit(ticket, command, std::move(commit));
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

void RankProgramImpl::validate_work_impl(const Work& work, runtime::FrameKind kind) const {
    contract().validate(work, kind);
    if (std::holds_alternative<ZeroSourceWork>(work.operation)) return;
    const auto rank   = parameters.profile->local.rank;
    const auto active = [&](const runtime::ExecutionMember& m) {
        const auto& binding = bindings.at(m.residency.lane.value);
        if (!binding || !same(*binding, m)) throw std::logic_error("GLM5Next stale residency");
    };
    for (const auto& row : work_rows(work)) {
        active(row.member);
        const auto offsets = row.states.at(rank);
        const auto& image  = resources.states.image(rank == row.attention_rank);
        (void)image.image(offsets.source);
        (void)image.image(offsets.destination);
        if (row.main_table.index >= std::uint32_t(resources.main.tables().matrix().ne[1]))
            throw std::invalid_argument("GLM5Next table row exceeds rank storage");
        if (resources.mtp &&
            row.mtp_table.index >= std::uint32_t(resources.mtp->tables().matrix().ne[1]))
            throw std::invalid_argument("GLM5Next MTP table row exceeds rank storage");
    }
    if (const auto* c = std::get_if<ContextWork>(&work.operation)) {
        std::vector<std::uint8_t> released(bindings.size());
        for (auto r : c->releases) {
            if (!bindings[r.lane.value] || bindings[r.lane.value]->residency != r)
                throw std::logic_error("GLM5Next stale residency release");
            if (live_compute)
                for (const auto& row : work_rows(live_compute->request.work))
                    if (row.member.residency == r)
                        throw std::logic_error("GLM5Next residency has live compute");
            released[r.lane.value] = true;
        }
        for (const auto& b : c->bindings) {
            const auto lane = b.member.residency.lane.value;
            if (bindings[lane] &&
                (!released[lane] || bindings[lane]->residency == b.member.residency))
                throw std::logic_error("GLM5Next residency already installed");
            for (std::size_t i = 0; i < bindings.size(); ++i)
                if (bindings[i] && !released[i] && bindings[i]->sequence == b.member.sequence)
                    throw std::logic_error("GLM5Next sequence already bound");
        }
    }
    const auto& migration =
        kind == runtime::FrameKind::Compute ? resources.compute_actions : resources.context_actions;
    migration->validate(local_actions(work.actions, rank));
}

std::unique_ptr<ComputeFrame>
RankProgramImpl::begin_compute_frame(const runtime::ExecutionRequest<ExecutionTypes>& request) {
    auto f        = std::make_unique<ComputeFrame>();
    f->request    = request;
    f->retirement = request.command;
    if (const auto* z = std::get_if<ZeroSourceWork>(&request.work.operation)) {
        f->zero_source       = true;
        f->domain_max_tokens = z->domain_max_tokens;
        live_compute         = f.get();
        return f;
    }
    if (const auto* fw = std::get_if<ForwardWork>(&request.work.operation))
        f->domain_max_tokens = fw->domain_max_tokens;
    else if (const auto* sp = std::get_if<SpeculativeWork>(&request.work.operation))
        f->domain_max_tokens = sp->domain_max_tokens;
    f->result.rows.resize(work_rows(f->request.work).size());
    resources.compute_actions->submit(
        local_actions(f->request.work.actions, parameters.profile->local.rank));
    timer.begin();
    live_compute = f.get();
    return f;
}

void RankProgramImpl::validate_decision_frame(const ComputeFrame& f,
                                              const runtime::DecisionInput& in) const {
    if (!f.requested || f.decision || f.phase == ComputePhase::Retiring ||
        f.phase == ComputePhase::PendingCommit)
        throw std::logic_error("GLM5Next decision has no pending request");
    contract().validate(f.request.work, *f.requested, in);
}

void RankProgramImpl::prepare_commit_frame(const ComputeFrame& f, const Commit& commit) const {
    if (f.zero_source) return;
    contract().validate_commit(f.request.work, f.result.rows, commit);
    resources.compute_actions->validate(
        local_actions(commit.actions, parameters.profile->local.rank));
}

void RankProgramImpl::begin_discard_frame(runtime::CommandSequence command) {
    auto& f = *compute;
    if (!f.zero_source) {
        timer.resolve();
        timer.record_retirement();
    }
    compute_done.record(cuda.stream());
    f.release_vision = true;
    f.phase          = ComputePhase::Retiring;
    f.retirement     = command;
}

RankExecutionObservation RankProgramImpl::finish_retire_frame() {
    auto& f = *compute;
    if (f.zero_source) {
        live_compute = nullptr;
        return observation();
    }
    if (resources.compute_actions->occupied()) resources.compute_actions->finish();
    collect_vision_timing();
    if (const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
        forward && forward->visual) {
        const auto& use = forward->visual->window;
        const auto& row = forward->rows.front();
        if (f.release_vision || row.main_frontier + row.ids.size() >= use.plan->consume_end)
            resources.vision->release(use.id);
    }
    auto observed = observation();
    observed.path = f.graph_route ? ExecutionPath::Graph : ExecutionPath::Eager;
    timer.observe_retirement(f.gpu);
    observed.gpu       = f.gpu;
    observed.attention = {ExecutionTypes::describe_work(f.request.work).kind, f.attention};
    live_compute       = nullptr;
    return observed;
}

std::unique_ptr<ContextFrame>
RankProgramImpl::begin_context_frame(const runtime::ExecutionRequest<ExecutionTypes>& request) {
    auto f           = std::make_unique<ContextFrame>();
    f->request       = request;
    const auto rank  = parameters.profile->local.rank;
    resources.context_actions->submit(local_actions(f->request.work.actions, rank));
    const auto& work      = std::get<ContextWork>(f->request.work.operation);
    const auto transfer   = device.transfer_view();
    const auto vocabulary = parameters.profile->public_tokens;
    for (auto r : work.releases) {
        retire_vision(r);
        bindings[r.lane.value].reset();
    }
    for (const auto& b : work.bindings) {
        const auto lane = b.member.residency.lane.value;
        bindings[lane]  = b.member;
        if (!frame.token_counts) continue;
        auto counts = resources.tensor(*frame.token_counts).slice(1, lane, 1);
        if (b.counts.empty())
            CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), transfer.stream()));
        else {
            auto* host = static_cast<std::int32_t*>(resources.context_counts().data);
            b.counts.restore({host, vocabulary});
            copy_bytes_async({counts.data, counts.bytes(), transfer.device()},
                             {host, counts.bytes(), Device::cpu(), true}, transfer);
        }
    }
    context_done.record(transfer.stream());
    f->submitted = true;
    return f;
}

std::pair<Result, RankExecutionObservation>
RankProgramImpl::finish_context_frame(ContextFrame&) {
    const auto transfers = resources.context_actions->observations();
    ContextResult result{{transfers.begin(), transfers.end()}};
    resources.context_actions->finish();
    return {Result(std::move(result)), observation()};
}

void RankProgramImpl::drain_device_impl() {
    if (drained) return;
    std::exception_ptr error;
    try {
        resources.synchronize();
    } catch (...) { error = std::current_exception(); }
    live_compute = nullptr;
    if (resources.vision)
        if (const auto* active = resources.vision->current()) resources.vision->release(active->id);
    for (auto& b : bindings) b.reset();
    drained = true;
    if (error) std::rethrow_exception(error);
}

RankExecutionObservation RankProgramImpl::observation() const {
    RankExecutionObservation out;
    const auto peak            = std::max({resources.workspace.peak_used(),
                                resources.vision ? resources.vision->workspace_peak_bytes() : 0,
                                graphs ? graphs->workspace_peak() : 0});
    out.workspace_peak_bytes   = std::max(lifetime_peak, peak);
    out.measurement_peak_bytes = peak;
    return out;
}

RankMemoryUsage RankProgramImpl::memory() const {
    auto out      = resources.observe();
    const auto& w = parameters.model.storage_stats();
    out.allocations.device_weights_bytes =
        w.device_capacity_bytes + parameters.model.metadata_bytes();
    out.allocations.host_weights_bytes   = w.host_capacity_bytes;
    const auto execution                 = observation();
    out.workspace.required_peak_bytes    = execution.workspace_peak_bytes;
    out.workspace.measurement_peak_bytes = execution.measurement_peak_bytes;
    return out;
}

RankMemoryBudget RankProgramImpl::budget() const {
    const auto& c = resources.plan.capacity;
    RankMemoryBudget out{.runtime_reservation_bytes         = c.runtime_reservation_bytes,
                         .minimum_runtime_reservation_bytes = c.minimum_runtime_reservation_bytes,
                         .context_capacity_bytes            = c.device_bytes,
                         .minimum_context_capacity_bytes    = c.minimum_device_bytes,
                         .context_control_budget_bytes      = c.control_reservation_bytes};
    if (graphs) out.graphs = graph_memory;
    return out;
}

void RankProgramImpl::reset_peaks() {
    lifetime_peak = observation().workspace_peak_bytes;
    resources.workspace.reset_peak();
    if (resources.vision) resources.vision->reset_peaks();
    if (graphs) graphs->reset_workspace_peak();
}

} // namespace ninfer::models::glm5next::detail

namespace ninfer::models::glm5next {
RankProgram::RankProgram(const execution::Parameters& p, std::unique_ptr<Resources> r,
                         DeviceContext& d, ParallelBinding b, const distributed::Group* expert)
    : impl_(std::make_unique<detail::RankProgramImpl>(p, std::move(r), d, b, expert)) {}

RankProgram::~RankProgram() = default;

void RankProgram::validate_work(const Work& w, runtime::FrameKind k) const {
    impl_->validate_work(w, k);
}

void RankProgram::start(runtime::ExecutionRequest<ExecutionTypes>&& r) {
    impl_->start(std::move(r));
}

void RankProgram::validate_decision(runtime::ExecutionTicket t,
                                    const runtime::DecisionInput& d) const {
    impl_->validate_decision(t, d);
}

void RankProgram::supply(runtime::ExecutionTicket t, runtime::CommandSequence c,
                         runtime::DecisionInput&& d) {
    impl_->supply(t, c, std::move(d));
}

bool RankProgram::can_commit(runtime::ExecutionTicket t) const noexcept {
    return impl_->can_commit(t);
}

void RankProgram::prepare_commit(runtime::ExecutionTicket t, Commit& c) const {
    impl_->prepare_commit(t, c);
}

void RankProgram::commit(runtime::ExecutionTicket t, runtime::CommandSequence s, Commit&& c) {
    impl_->commit(t, s, std::move(c));
}

void RankProgram::discard(runtime::ExecutionTicket t, runtime::CommandSequence c) {
    impl_->discard(t, c);
}

bool RankProgram::can_discard(runtime::ExecutionTicket t) const { return impl_->can_discard(t); }

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgram::poll() { return impl_->poll(); }

void RankProgram::drain() { impl_->drain(); }

const ExecutionPlan& RankProgram::plan() const { return impl_->resources.plan; }

MemorySpan RankProgram::input_storage() {
    return impl_->resources.vision ? impl_->resources.vision->staging() : MemorySpan{};
}

RankMemoryUsage RankProgram::observe_resources() const { return impl_->memory(); }

RankMemoryBudget RankProgram::resource_budget() const { return impl_->budget(); }

GraphPreparationSample RankProgram::prepare_execution(GraphPreparationMode mode) {
    return impl_->prepare_graphs(mode);
}

void RankProgram::release_execution() { impl_->release_graphs(); }

void RankProgram::reset_measurement_peaks() noexcept { impl_->reset_peaks(); }

} // namespace ninfer::models::glm5next
