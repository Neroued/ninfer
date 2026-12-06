#include "models/qwen4/program/internal.h"
#include "core/nvtx.h"

#include <algorithm>

namespace ninfer::models::qwen4::detail {

void RankProgramImpl::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    if (request.ticket.frame.kind == runtime::FrameKind::Context) {
        if (context) throw std::logic_error("Qwen4 context frame is occupied");
        context.emplace(ContextFrame{std::move(request), false});
        resources.context_actions->submit(
            local_actions(context->request.work.actions, parameters.profile->local.rank));
        advance_context();
        return;
    }
    if (compute) throw std::logic_error("Qwen4 compute frame is occupied");
    gpu_timer.begin();
    compute.emplace();
    auto& f             = *compute;
    f.request           = std::move(request);
    f.physical          = work_shape(f.request.work);
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    const auto* proposal = std::get_if<SpeculativeWork>(&f.request.work.operation);
    if (graphs && (proposal || (forward && forward->kind == ForwardKind::Ordinary))) {
        const auto& geometry = proposal ? proposal->speculative : forward->speculative;
        if (geometry) {
            // The frozen target can be wider than the largest row extent in this round.
            f.graph_route.emplace(f.physical, geometry->verify_width, geometry->mtp_steps,
                                  geometry->head_columns, geometry->graph_entry);
        } else {
            f.graph_route =
                resources.plan.decode_routes->select_route(f.physical, shape.speculative, 0);
        }
    }
    resources.select_batch(f.physical.rows);
    f.retirement = f.request.command;
    std::visit(
        [&](const auto& work) {
            using T = std::decay_t<decltype(work)>;
            if constexpr (std::is_same_v<T, ForwardWork> || std::is_same_v<T, SpeculativeWork>)
                f.rows = work.rows;
            else if constexpr (std::is_same_v<T, ScoreWork>)
                f.rows = {&work.row, 1};
        },
        f.request.work.operation);
    if (forward && forward->kind == ForwardKind::Prefill && !forward->visual) {
        auto& packed = f.packed.emplace();
        packed.sample_columns.reserve(f.rows.size());
        for (std::uint32_t b = 0; b < f.rows.size(); ++b) {
            const auto& row = f.rows[b];
            f.tokens += row.ids.size();
            if (!row.ids.empty()) packed.segments.push_back(b);
            if (row.sample) packed.sampled_members.push_back(b);
            packed.sample_columns.push_back(!row.ids.empty() && (row.sample || row.retain_sample)
                                                ? dimension(f.tokens) - 1
                                                : -1);
        }
    }
    resources.compute_actions->submit(
        local_actions(f.request.work.actions, parameters.profile->local.rank));
    advance_compute();
}

void RankProgramImpl::advance_compute() {
    if (!compute) return;
    auto& f = *compute;
    for (;;) {
        switch (f.phase) {
        case ComputePhase::Prepare:
            if (std::holds_alternative<SpeculativeWork>(f.request.work.operation)) {
                if (parameters.draft)
                    prepare_dflash();
                else
                    prepare_mtp();
            } else {
                prepare_forward();
            }
            if (f.phase == ComputePhase::Prepare) return;
            break;
        case ComputePhase::Prefix:
            if (f.graph ? f.graph->advance_until(*f.graph->hook_layer()) != TargetProgress::Complete
                        : !advance_layers(parameters.profile->config.text.sp_start_layer()))
                return;
            f.phase = ComputePhase::AwaitPle;
            break;
        case ComputePhase::AwaitPle: {
            if (f.graph && !f.ple &&
                !ple_driver.require(f.ple, f.request.ticket, f.rows, f.tokens, f.physical.rows))
                return;
            const auto launch = [&](std::uint32_t slot) {
                if (f.graph->hook_layer())
                    f.graph->launch_hook(slot);
                else {
                    f.target_replay.slot = slot;
                    (void)graphs->start_target(*f.graph_route, f.target_replay);
                }
            };
            const bool consumed = ple_driver.consume(f.ple, f.run.get(), f.batch, launch);
            request_decision();
            if (!consumed) return;
            if (f.run) f.run->enter_sequence_parallel();
            f.phase = ComputePhase::Suffix;
            break;
        }
        case ComputePhase::Suffix:
            if (f.graph) {
                if (f.graph->poll() != TargetProgress::Complete) return;
            } else {
                if (!advance_layers(parameters.text.layers.size())) return;
                Tensor logits;
                const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
                if (f.verify || (forward && forward->sample == SampleKind::NextToken))
                    logits = packed_tensor(*resources.buffers().logits,
                                           {dimension(parameters.profile->local.vocabulary),
                                            static_cast<int>(f.tokens),
                                            static_cast<int>(f.sequence ? 1 : f.physical.rows)});
                const std::int32_t last = dimension(f.tokens) - 1;
                std::span<const std::int32_t> columns;
                if (f.packed)
                    columns = f.packed->sample_columns;
                else if (f.sequence && forward)
                    columns = {&last, 1};
                f.run->finish(f.sample, logits, columns);
            }
            f.phase = ComputePhase::AfterMain;
            break;
        case ComputePhase::AfterMain:
            after_main();
            if (const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
                forward && forward->prefetch)
                ple_driver.prefetch(*forward->prefetch);
            break;
        case ComputePhase::Decision:
            prepare_decision();
            if (f.phase == ComputePhase::Decision) return;
            break;
        case ComputePhase::AwaitResult:
            if (!compute_done.ready()) return;
            if (const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
                forward && forward->kind == ForwardKind::Control)
                finish_control_window();
            else
                finish_result();
            return;
        case ComputePhase::Score:
            score_next();
            if (f.phase == ComputePhase::Score) return;
            break;
        case ComputePhase::AwaitScore:
            if (!compute_done.ready()) return;
            {
                const auto* values = static_cast<const float*>(resources.egress().data);
                f.logprobs.insert(f.logprobs.end(), values, values + f.score_count);
                f.score_at += f.score_count;
                f.phase = ComputePhase::Score;
            }
            break;
        case ComputePhase::ControlCounts:
            enqueue_control_counts();
            break;
        case ComputePhase::AwaitControl:
            if (!compute_done.ready()) return;
            if (f.control_row != std::get<ForwardWork>(f.request.work.operation).rows.size()) {
                f.phase = ComputePhase::ControlCounts;
                break;
            }

            gpu_timer.observe_result(f.gpu);
            events.emplace_back(
                runtime::ResultReady<ExecutionTypes>{f.request.ticket, Result(f.result)});
            if (resources.compute_actions->occupied()) resources.compute_actions->finish();
            f.phase = ComputePhase::PendingCommit;
            return;
        case ComputePhase::PendingCommit:
            return;
        case ComputePhase::Retiring:
            if (!compute_done.ready() || !ple_driver.retired(f.request.ticket)) return;
            retire_compute();
            return;
        }
    }
}

void RankProgramImpl::finish_result() {
    auto& f      = *compute;
    auto& result = f.result;
    result.rows.resize(f.rows.size());
    const auto& buffers      = resources.buffers();
    const auto* ids          = static_cast<const TokenId*>(resources.egress().data);
    const auto* forward      = std::get_if<ForwardWork>(&f.request.work.operation);
    const bool sampled       = f.verify || (forward && forward->sample != SampleKind::None);
    const auto probabilities = [&](const TensorRegion& region) {
        return static_cast<const float*>(
            resources.egress()
                .subspan(region.region.offset - buffers.sampled_ids->region.offset)
                .data);
    };
    const auto* top1 =
        forward && forward->sample == SampleKind::NextToken && buffers.top1_probabilities
            ? probabilities(*buffers.top1_probabilities)
            : nullptr;
    const auto* confidence     = f.verify ? probabilities(*buffers.draft_confidences) : nullptr;
    const std::int32_t* counts = nullptr;
    std::uint32_t head_columns = 0;
    if (f.verify) {
        head_columns =
            std::get<SpeculativeWork>(f.request.work.operation).speculative->head_columns;
        counts = reinterpret_cast<const std::int32_t*>(
            resources.egress()
                .subspan(buffers.output_counts->region.offset - buffers.sampled_ids->region.offset)
                .data);
    }
    for (std::size_t b = 0; b < f.rows.size(); ++b) {
        auto& row     = result.rows[b];
        row.processed = f.verify ? 0 : f.rows[b].ids.size();
        row.drafts    = f.verify ? f.verify->extents[b] : 0;
        if (top1) row.target_top1_probability = top1[b];
        for (std::uint32_t step = 0; step < row.drafts; ++step) {
            const auto index = head_columns ? b * head_columns + step : step * f.physical.rows + b;
            row.draft_confidences.push_back(confidence[index]);
        }
        if (sampled && !f.packed) {
            const auto count = counts ? counts[b] : 1;
            if (count < 1 || static_cast<std::uint32_t>(count) > row.drafts + 1)
                throw std::logic_error("Qwen4 generated prefix exceeds its licensed extent");
            const auto stride = f.verify ? f.verify->width : 1;
            row.tokens.assign(ids + stride * b, ids + stride * b + count);
            row.accepted_drafts = count - 1;
            row.dead_positions  = f.dead_positions[b];
        }
        if (auto ns = collect_vision_timing(binding(f.rows[b].member.residency)))
            f.gpu.add_vision(*ns);
    }
    if (f.packed) {
        const auto& members = f.packed->sampled_members;
        for (std::size_t i = 0; i < members.size(); ++i) {
            auto& row          = result.rows[members[i]];
            row.tokens         = {ids[i]};
            row.dead_positions = f.dead_positions[members[i]];
        }
    }
    if (f.timer_started)
        f.gpu.add_prefill(
            static_cast<std::uint64_t>(double(prefill_timer.elapsed_ms()) * 1.0e6 + 0.5));

    gpu_timer.observe_result(f.gpu);
    if (ExecutionTypes::describe_work(f.request.work).kind == ExecutionKind::Decode)
        gpu_timer.observe_decode(f.gpu, f.verify.has_value());
    events.emplace_back(runtime::ResultReady<ExecutionTypes>{f.request.ticket, Result(result)});
    if (resources.compute_actions->occupied()) resources.compute_actions->finish();
    f.phase = ComputePhase::PendingCommit;
}

void RankProgramImpl::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             Commit&& commit) {
    if (!compute || compute->request.ticket != ticket)
        throw std::logic_error("Qwen4 commit refers to an inactive execution");
    auto& f = *compute;
    gpu_timer.resolve();
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    if (shape.draft_tokens && (f.verify || (forward && forward->kind == ForwardKind::Ordinary))) {
        if (parameters.draft)
            commit_dflash(commit);
        else
            commit_mtp(commit);
    } else if (const auto* work = std::get_if<ForwardWork>(&f.request.work.operation);
               work && work->sample != SampleKind::None) {
        if (work->kind == ForwardKind::Ordinary) {
            // Only published continuations need a sample after the decision consumes logits.
            for (std::size_t i = 0; i < commit.rows.size(); ++i) {
                const auto& decision = commit.rows[i];
                if (!work->rows[i].retain_sample || !decision.accepted || decision.failed ||
                    decision.cancelled)
                    continue;
                const auto value = f.sample.slice(2, i, 1);
                auto state       = resources.states->sample_hidden(
                    decision.states.at(parameters.profile->local.rank).destination);
                copy_bytes_async({state.data, state.bytes(), cuda.device()},
                                 {value.data, value.bytes(), cuda.device()}, cuda);
            }
        }
        const auto& io = resources.buffers();
        const int batch =
            f.packed ? dimension(f.packed->sampled_members.size()) : dimension(commit.rows.size());
        auto* lengths = static_cast<std::int32_t*>(host_tensor(io.batch.count_columns).data);
        bool any      = false;
        for (int b = 0; b < batch; ++b) {
            const auto member    = f.packed ? f.packed->sampled_members[b] : b;
            const auto& sampling = f.rows[member].sampling;
            lengths[b]           = sampling.presence_penalty || sampling.frequency_penalty
                                       ? commit.rows[member].accepted
                                       : 0;
            any |= lengths[b] != 0;
        }
        if (any) {
            auto columns = device_tensor(io.batch.count_columns).slice(0, 0, batch);
            copy_bytes_async({columns.data, columns.bytes(), cuda.device()},
                             {lengths, columns.bytes(), Device::cpu(), true}, cuda);
            auto counts = device_tensor(*io.token_counts);
            ops::increment_token_counts_batch(
                packed_tensor(*io.sampled_ids, {1, batch}), columns,
                device_tensor(io.batch.count_slots).slice(0, 0, batch), counts, cuda);
        }
    }
    for (const auto& row : commit.rows)
        f.release_vision |= row.cancelled || row.failed || row.terminal;
    resources.compute_actions->submit(
        local_actions(commit.actions, parameters.profile->local.rank));
    gpu_timer.record_retirement();
    compute_done.record(cuda.stream());
    f.retirement = command;
    f.phase      = ComputePhase::Retiring;
}

void RankProgramImpl::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    if (!compute || compute->request.ticket != ticket)
        throw std::logic_error("Qwen4 discard refers to an inactive execution");
    std::erase_if(events, [&](const auto& event) {
        return std::visit(
            [&](const auto& value) {
                using Event = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<Event, runtime::DecisionNeeded> ||
                              std::is_same_v<Event, runtime::ResultReady<ExecutionTypes>>)
                    return value.ticket == ticket;
                return false;
            },
            event);
    });
    auto& f = *compute;
    gpu_timer.resolve();
    f.release_vision = true;
    f.retirement     = command;
    ple_driver.cancel(ticket);
    if (f.graph) f.graph->cancel();
    if (resources.experts) resources.experts->cancel();
    f.run.reset();
    gpu_timer.record_retirement();
    compute_done.record(cuda.stream());
    f.phase = ComputePhase::Retiring;
}

void RankProgramImpl::retire_compute() {
    const auto ticket  = compute->request.ticket;
    const auto command = compute->retirement;
    if (resources.compute_actions->occupied()) resources.compute_actions->finish();
    if (resources.vision) {
        const auto* active  = resources.vision->current();
        const auto* forward = std::get_if<ForwardWork>(&compute->request.work.operation);
        if (active && forward && forward->visual && forward->visual->window.id == active->id &&
            (compute->release_vision ||
             forward->rows.front().main_frontier + forward->rows.front().ids.size() >=
                 active->plan->consume_end))
            resources.vision->release(active->id);
    }
    auto observation = retirement_observation();
    gpu_timer.observe_retirement(compute->gpu);
    observation.gpu = compute->gpu;
    const auto work = ExecutionTypes::describe_work(compute->request.work);
    if (compute->attention.forwards) observation.attention = {work.kind, compute->attention};
    observation.path = !compute->graph     ? ExecutionPath::Eager
                       : resources.experts ? ExecutionPath::Mixed
                                           : ExecutionPath::Graph;
    compute.reset();
    events.emplace_back(runtime::DeviceRetired{ticket, command, observation});
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgramImpl::poll() {
    // AwaitPle drives its pending upload from consume(). Other phases can retire slots
    // and service prefetched windows while the target stream is busy.
    if (!compute || compute->phase != ComputePhase::AwaitPle || !compute->ple)
        ple_driver.progress();
    advance_context();
    advance_compute();
    if (events.empty()) return {};
    auto event = std::move(events.front());
    events.pop_front();
    return event;
}

void RankProgramImpl::drain() {
    if (drained) return;
    std::exception_ptr failure;
    const auto attempt = [&](auto&& action) {
        try {
            action();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    };
    if (compute) {
        attempt([&] { ple_driver.cancel(compute->request.ticket); });
        if (compute->graph) attempt([&] { compute->graph->cancel(); });
    }
    if (resources.experts) attempt([&] { resources.experts->cancel(); });
    attempt([&] { ple_driver.drain(); });
    attempt([&] { resources.synchronize(); });
    compute.reset();
    context.reset();
    events.clear();
    for (auto& resident : bindings) {
        if (resident) attempt([&] { retire_vision(*resident); });
        resident.reset();
    }
    drained = true;
    if (failure) std::rethrow_exception(failure);
}

} // namespace ninfer::models::qwen4::detail
