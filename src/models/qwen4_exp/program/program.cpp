#include "models/qwen4_exp/program/internal.h"
#include "core/startup.h"

#include <algorithm>
#include <type_traits>

namespace ninfer::models::qwen4_exp::detail {
namespace {
bool same_member(const runtime::ExecutionMember& a, const runtime::ExecutionMember& b) {
    return a.sequence == b.sequence && a.residency == b.residency;
}

void check_selectors(context::StateSelectors offsets, const StateImageStorage& storage) {
    (void)storage.image(offsets.source);
    (void)storage.image(offsets.destination);
}

void check_table(context::TableRow row, std::uint32_t pool, const QsaCache& cache) {
    if (!row.valid() || row.pool_id != pool ||
        row.index >= static_cast<std::uint32_t>(cache.tables().row_count()))
        throw std::invalid_argument("Qwen4Exp table row exceeds its local pool");
}
} // namespace

// --- RankProgramImpl ---

RankProgramImpl::RankProgramImpl(const execution::Parameters& p, ExecutionPlan plan,
                                 DeviceContext& d, const StartupObserver& observer,
                                 StageParallelBindings binding)
    : parameters(p), device(d), cuda(d.execution_view()),
      resources(p, std::move(plan), d, observer, binding.expert, binding.pp_prev, binding.pp_next),
      ple_inputs(d), ple_ready(d), draft_copied(d),
      draft_output(resources.plan.pinned_draft_bytes), shape(resources.plan.shape),
      gpu_timer(d, shape.gpu_timing), context_done(d),
      bindings(shape.max_concurrency), input_rows(shape.max_concurrency),
      mtp_rows(shape.max_concurrency), valid_rows(shape.max_concurrency),
      live_frames(std::max<std::size_t>(1U, resources.plan.compute_frame_slots), nullptr) {
    if (binding.tensor.group) parallel.emplace(binding.tensor);
    if (parameters.profile->local.size != (parallel ? parallel->size() : 1))
        throw std::logic_error("Qwen4Exp Program communication differs from its weight partition");
    if (binding.ple.group && parameters.profile->local.ple_sharded) ple_parallel.emplace(binding.ple);
    if (parameters.profile->local.ple_sharded && !ple_parallel)
        throw std::logic_error("Qwen4Exp DeviceSharded PLE requires its Transfer communicator");
    if (binding.vocabulary.group)
        vocab_parallel.emplace(binding.vocabulary);
    else if (binding.tensor.group &&
             parameters.profile->local.vocab_tp_size == parameters.profile->local.size &&
             parameters.profile->local.vocab_tp_size > 1)
        vocab_parallel.emplace(binding.tensor);
    if (parameters.profile->local.vocab_tp_size > parameters.profile->local.size &&
        parameters.profile->local.owns_head)
        throw std::invalid_argument(
            "Qwen4Exp runtime execution does not yet wire cross-replica CoupledVocabExecutor "
            "lockstep into Prefill/Decision/ZeroSource head paths (use vocab_tp <= tp)");
    if (binding.expert) expert_parallel.emplace(ParallelBinding{binding.expert});
    if (resources.ple_prepare) host_ple = std::make_unique<PlePipeline>(resources, d);
    const auto& local = parameters.profile->local;
    const runtime::stage::StageRole role{local.pp_rank, std::max<std::uint32_t>(1U, local.pp_size)};
    const runtime::ExecutionCapacity cap{
        std::max<std::uint32_t>(1U, resources.plan.compute_frame_slots), 1U};
    runtime_ = std::make_unique<runtime::stage::StageProgramRuntime<
        ExecutionTypes, runtime::stage::StageKernelRef<RankProgramImpl>>>(
        role, cap, runtime::stage::StageKernelRef<RankProgramImpl>(*this));
}

RankProgramImpl::~RankProgramImpl() {
    try {
        drain();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
    }
    runtime_.reset();
    graphs.reset();
    for (auto& resident : bindings)
        if (resident) retire_vision(*resident);
}

ResidentBinding& RankProgramImpl::binding(runtime::ResidencyId residency) {
    if (residency.lane.value >= shape.max_concurrency)
        throw std::logic_error("Qwen4Exp residency lane is not available");
    auto& resident = bindings[residency.lane.value];
    if (!resident || resident->member.residency != residency)
        throw std::logic_error("stale Qwen4Exp residency");
    return *resident;
}

void RankProgramImpl::validate_work(const Work& work, runtime::FrameKind kind) const {
    runtime_->validate_work(work, kind);
}

void RankProgramImpl::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    runtime_->start(std::move(request));
}

void RankProgramImpl::validate_decision(runtime::ExecutionTicket ticket,
                                        const runtime::DecisionInput& input) const {
    runtime_->validate_decision(ticket, input);
}

void RankProgramImpl::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             runtime::DecisionInput&& input) {
    runtime_->supply(ticket, command, std::move(input));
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
    if (host_ple) host_ple->progress();
    return runtime_->poll();
}

void RankProgramImpl::drain() {
    if (runtime_) runtime_->drain();
    else drain_device_impl();
}

void RankProgramImpl::validate_work_impl(const Work& work, runtime::FrameKind kind) const {
    WorkContract{shape,
                 parameters.profile->config.text.vocabulary,
                 parameters.profile->public_tokens,
                 bool(parameters.mtp),
                 bool(parameters.vision),
                 parameters.profile->control_token_limit,
                 resources.plan.batches,
                 resources.plan.decode_routes}
        .validate(work, kind);
    if (std::holds_alternative<ZeroSourceWork>(work.operation)) return;
    const auto check_resident = [&](const runtime::ExecutionMember& member) {
        const auto& resident = bindings[member.residency.lane.value];
        if (!resident || !same_member(resident->member, member))
            throw std::logic_error("Qwen4Exp work refers to a stale resident");
    };
    for (const auto& row : work_rows(work)) {
        check_resident(row.member);
        check_selectors(row.states.at(parameters.profile->local.rank), resources.states->storage());
        check_table(row.main_table, 0, *resources.main);
        if (parameters.mtp) check_table(row.mtp_table, 1, *resources.mtp);
    }
    if (const auto* forward = std::get_if<ForwardWork>(&work.operation);
        forward && forward->prefetch)
        check_resident(forward->prefetch->member);
    if (const auto* context = std::get_if<ContextWork>(&work.operation)) {
        std::vector<std::uint32_t> released;
        released.reserve(context->releases.size());
        for (const auto residency : context->releases) {
            const auto lane = residency.lane.value;
            if (!bindings[lane] || bindings[lane]->member.residency != residency)
                throw std::logic_error("Qwen4Exp release refers to a stale resident");
            released.push_back(lane);
            for (const auto* active : live_frames) {
                if (!active) continue;
                for (const auto& row : work_rows(active->request.work))
                    if (row.member.residency == residency)
                        throw std::logic_error("Qwen4Exp resident still has live compute");
            }
        }
        std::sort(released.begin(), released.end());
        const auto is_released = [&](std::uint32_t lane) {
            return std::binary_search(released.begin(), released.end(), lane);
        };
        for (const auto& resident : context->bindings) {
            const auto lane = resident.member.residency.lane.value;
            if ((bindings[lane] && !is_released(lane)) ||
                (bindings[lane] && bindings[lane]->member.residency == resident.member.residency))
                throw std::logic_error("Qwen4Exp residency is already installed");
            for (std::size_t i = 0; i < bindings.size(); ++i)
                if (bindings[i] && !is_released(i) &&
                    bindings[i]->member.sequence == resident.member.sequence)
                    throw std::logic_error("Qwen4Exp sequence is already resident");
        }
    }
    const auto& actions =
        kind == runtime::FrameKind::Context ? resources.context_actions
                                            : resources.compute_actions_slots_.front();
    actions->validate(local_actions(work.actions, parameters.profile->local.rank));
}

bool RankProgramImpl::is_auto_retire(const Work& work) const noexcept {
    if (const auto* z = std::get_if<ZeroSourceWork>(&work.operation)) return z->auto_retire;
    return false;
}

void RankProgramImpl::validate_decision_frame(const ComputeFrame& frame,
                                              const runtime::DecisionInput& input) const {
    if (!frame.decision_requested || frame.decision || input.stage != 0)
        throw std::logic_error("Qwen4Exp decision does not match the active execution");
    std::vector<std::uint32_t> positions(frame.rows.size());
    for (std::size_t b = 0; b < frame.rows.size(); ++b)
        if (frame.rows[b].constrained)
            positions[b] = frame.verify ? frame.verify->extents[b] + 1 : 1;
    validate_decision_rows(input, 0, parameters.profile->public_tokens,
                           {positions.data(), frame.rows.size()});
}

void RankProgramImpl::supply_frame_decision(ComputeFrame& f, runtime::CommandSequence command,
                                            runtime::DecisionInput&& input, EventQueue&) {
    f.decision   = std::move(input);
    f.retirement = command;
}

bool RankProgramImpl::frame_result_ready(const ComputeFrame& f) const {
    return f.compute_done.ready();
}

bool RankProgramImpl::can_discard_frame(const ComputeFrame& f,
                                        runtime::stage::FlightPhase phase) const {
    if (phase == runtime::stage::FlightPhase::PendingCommit ||
        phase == runtime::stage::FlightPhase::AwaitResult)
        return true;
    return phase == runtime::stage::FlightPhase::Decision && !f.decision;
}

void RankProgramImpl::prepare_commit_frame(const ComputeFrame& frame, const Commit& commit) const {
    if (frame.zero_source) return;
    if (parameters.profile->local.owns_head) {
        WorkContract{shape,
                     parameters.profile->config.text.vocabulary,
                     parameters.profile->public_tokens,
                     bool(parameters.mtp),
                     bool(parameters.vision),
                     parameters.profile->control_token_limit,
                     resources.plan.batches,
                     resources.plan.decode_routes}
            .validate_commit(frame.request.work, frame.result.rows, commit);
    }
    for (const auto& row : commit.rows)
        check_selectors(row.states.at(parameters.profile->local.rank), resources.states->storage());
    resources.compute_actions_slot(frame.frame_slot)
        .validate(local_actions(commit.actions, parameters.profile->local.rank));
}

} // namespace ninfer::models::qwen4_exp::detail

namespace ninfer::models::qwen4_exp {
RankProgram::RankProgram(const execution::Parameters& parameters, ExecutionPlan plan,
                         DeviceContext& device, const StartupObserver& observer,
                         ParallelBinding binding)
    : RankProgram(parameters, std::move(plan), device, observer,
                  StageParallelBindings{.tensor = binding}) {}

RankProgram::RankProgram(const execution::Parameters& parameters, ExecutionPlan plan,
                         DeviceContext& device, const StartupObserver& observer,
                         StageParallelBindings binding)
    : impl_(std::make_unique<detail::RankProgramImpl>(parameters, std::move(plan), device, observer,
                                                      binding)) {}

runtime::ExecutionCapacity RankProgram::capacity() const noexcept { return impl_->capacity(); }

GraphPreparationSample RankProgram::prepare_execution(GraphPreparationMode mode) {
    return impl_->initialize_graphs(mode);
}

void RankProgram::release_execution() { impl_->release_graphs(); }

RankProgram::~RankProgram() = default;

SessionPlan RankProgram::session_plan() const {
    auto plan = plan_session(impl_->resources.plan);
    return plan;
}

void RankProgram::validate_work(const Work& work, runtime::FrameKind kind) const {
    impl_->validate_work(work, kind);
}

void RankProgram::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    impl_->start(std::move(request));
}

void RankProgram::validate_decision(runtime::ExecutionTicket ticket,
                                    const runtime::DecisionInput& input) const {
    impl_->validate_decision(ticket, input);
}

void RankProgram::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                         runtime::DecisionInput&& input) {
    impl_->supply(ticket, command, std::move(input));
}

bool RankProgram::can_commit(runtime::ExecutionTicket ticket) const noexcept {
    return impl_->can_commit(ticket);
}

void RankProgram::prepare_commit(runtime::ExecutionTicket ticket, Commit& commit) const {
    impl_->prepare_commit(ticket, commit);
}

void RankProgram::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                         Commit&& commit) {
    impl_->commit(ticket, command, std::move(commit));
}

bool RankProgram::can_discard(runtime::ExecutionTicket ticket) const {
    return impl_->can_discard(ticket);
}

void RankProgram::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    impl_->discard(ticket, command);
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgram::poll() { return impl_->poll(); }

void RankProgram::drain() { impl_->drain(); }

std::optional<GraphMemorySummary> RankProgram::graph_memory_observation() const {
    return impl_->graph_memory;
}

RankMemoryBudget RankProgram::resource_budget() const {
    RankMemoryBudget result;
    const auto& plan                         = impl_->resources.plan;
    result.runtime_reservation_bytes         = plan.device_reservation_bytes();
    result.minimum_runtime_reservation_bytes = plan.capacity.minimum_runtime_reservation_bytes;
    result.context_capacity_bytes            = plan.capacity.device_bytes;
    result.minimum_context_capacity_bytes    = plan.capacity.minimum_device_bytes;
    result.context_control_budget_bytes      = plan.capacity.metadata_budget_bytes;
    result.graphs                            = impl_->graph_memory;
    return result;
}

RankMemoryUsage RankProgram::observe_resources() const { return impl_->observe_resources(); }

MemorySpan RankProgram::input_storage() {
    return impl_->resources.vision ? impl_->resources.vision->staging() : MemorySpan{};
}

void RankProgram::reset_measurement_peaks() noexcept { impl_->reset_measurement_peaks(); }
} // namespace ninfer::models::qwen4_exp
