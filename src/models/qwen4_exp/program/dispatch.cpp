#include "models/qwen4_exp/program/internal.h"
#include "core/nvtx.h"
#include "core/transfer.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp::detail {

std::unique_ptr<ComputeFrame>
RankProgramImpl::begin_compute_frame(const runtime::ExecutionRequest<ExecutionTypes>& request) {
    auto f        = std::make_unique<ComputeFrame>(device);
    f->request    = request;
    f->frame_slot = request.ticket.frame.index;
    f->retirement = request.command;
    if (const auto* z = std::get_if<ZeroSourceWork>(&request.work.operation)) {
        f->zero_source                = true;
        f->domain_max_tokens          = z->domain_max_tokens;
        f->zero_source_rounds         = std::max<std::uint32_t>(1U, z->rounds);
        f->mtp_rounds                 = z->mtp_rounds;
        f->mtp_max_tokens             = z->mtp_max_tokens;
        f->vocab_slot_cols            = z->vocab_slot_cols;
        f->vocab_mode                 = z->vocab_mode;
        live_frames.at(f->frame_slot) = f.get();
        return f;
    }
    f->physical         = work_shape(f->request.work);
    const auto* forward = std::get_if<ForwardWork>(&f->request.work.operation);
    const auto* mtp     = std::get_if<MtpWork>(&f->request.work.operation);
    if (mtp) {
        f->domain_max_tokens = mtp->domain_max_tokens;
        f->mtp_rounds        = mtp->mtp_rounds;
        f->mtp_max_tokens    = mtp->mtp_max_tokens;
        f->vocab_slot_cols   = mtp->vocab_slot_cols;
        f->vocab_mode        = mtp->vocab_mode;
    } else if (forward) {
        f->domain_max_tokens = forward->domain_max_tokens;
        f->mtp_rounds        = forward->mtp_rounds;
        f->mtp_max_tokens    = forward->mtp_max_tokens;
        f->vocab_slot_cols   = forward->vocab_slot_cols;
        f->vocab_mode        = forward->vocab_mode;
    }
    const auto& local = parameters.profile->local;
    const bool coupled_mtp =
        local.mtp_ep_size > local.size || (local.owns_head && local.vocab_tp_size > local.size);
    const std::uint32_t my_steps = mtp && mtp->speculative ? mtp->speculative->mtp_steps : 0U;
    const bool mtp_pad_mismatch  = coupled_mtp && f->mtp_rounds > my_steps;
    const bool vocab_graph_ok =
        !resources.coupled_vocab ||
        f->vocab_mode != static_cast<std::uint8_t>(CoupledVocabMode::FullLogits);
    const bool allow_graph = !mtp_pad_mismatch && vocab_graph_ok &&
                             (mtp ? mtp->allow_graph : (forward ? forward->allow_graph : true));
    if (graphs && allow_graph && (mtp || (forward && forward->kind == ForwardKind::Ordinary))) {
        const auto& geometry = mtp ? mtp->speculative : forward->speculative;
        f->graph_route       = resources.plan.decode_routes->select_route(
            f->physical, geometry ? SpeculativeBackend::Mtp : SpeculativeBackend::None,
            geometry ? geometry->mtp_steps : 0);
    }
    std::visit(
        [&](const auto& work) {
            using T = std::decay_t<decltype(work)>;
            if constexpr (std::is_same_v<T, ForwardWork> || std::is_same_v<T, MtpWork>)
                f->rows = work.rows;
            else if constexpr (std::is_same_v<T, ScoreWork>)
                f->rows = {&work.row, 1};
        },
        f->request.work.operation);
    if (forward && forward->kind == ForwardKind::Prefill && !forward->visual) {
        auto& packed = f->packed.emplace();
        packed.last_columns.reserve(f->rows.size());
        for (std::uint32_t b = 0; b < f->rows.size(); ++b) {
            const auto& row = f->rows[b];
            f->tokens += row.ids.size();
            if (!row.ids.empty()) packed.segments.push_back(b);
            if (row.sample) packed.sampled_members.push_back(b);
            packed.last_columns.push_back(row.ids.empty() ? -1 : dimension(f->tokens) - 1);
        }
    }
    live_frames.at(f->frame_slot) = f.get();
    return f;
}

runtime::stage::ForwardStepOutcome
RankProgramImpl::advance_compute_frame(ComputeFrame& f, EventQueue& out) {
    using runtime::stage::ForwardStepOutcome;
    const auto& local = parameters.profile->local;
    const bool pp     = local.pp_size > 1;

    if (f.zero_source) {
        if (f.mtp_rounds) run_mtp_zero_source(f.mtp_rounds, f.mtp_max_tokens);
        if (resources.distributed_moe) {
            for (std::uint32_t r = 0; r < f.zero_source_rounds; ++r) {
                for (std::uint32_t i = 0; i < parameters.text.layers.size(); ++i)
                    resources.distributed_moe->execute_zero_source(
                        i, execution::distributed_moe_inputs(parameters.text.layers[i].moe),
                        resources.workspace, cuda, f.domain_max_tokens);
            }
        }
        if (f.vocab_slot_cols) run_vocab_zero_source(f.vocab_slot_cols, f.vocab_mode);
        f.compute_done.record(cuda.stream());
        if (std::get<ZeroSourceWork>(f.request.work.operation).auto_retire)
            return ForwardStepOutcome::AutoRetire;
        f.phase = ComputePhase::AwaitResult;
        return ForwardStepOutcome::AwaitResult;
    }

    if (!f.actions_submitted) {
        if (!pp) gpu_timer.begin();
        resources.select_batch(f.physical.rows);
        if (const auto work_actions = local_actions(f.request.work.actions, local.rank);
            !work_actions.empty())
            resources.compute_actions_slot(f.frame_slot).submit(work_actions);
        f.actions_submitted = true;
    }

    for (;;) {
        switch (f.phase) {
        case ComputePhase::ControlIngressWait:
            if (!f.ingress_done.ready()) return ForwardStepOutcome::InProgress;
            f.phase = ComputePhase::Prepare;
            break;

        case ComputePhase::Prepare:
#if NINFER_ENABLE_DISTRIBUTED
            if (resources.pp_send && !resources.pp_send->available())
                return ForwardStepOutcome::InProgress;
#endif
            if (pp && !f.pp_sequence) f.pp_sequence = ++next_pp_sequence;
            if (std::holds_alternative<MtpWork>(f.request.work.operation))
                prepare_mtp(f, out);
            else
                prepare_forward(f, out);
            if (f.phase == ComputePhase::Prepare) return ForwardStepOutcome::InProgress;
            break;

        case ComputePhase::PpRecv: {
#if NINFER_ENABLE_DISTRIBUTED
            if (!resources.pp_recv)
                throw std::logic_error("Qwen4Exp non-first PP stage lacks pp_recv link");
            auto& res = f.run->stage_residual();
            MemorySpan span{res.data, res.bytes(), cuda.device()};
            auto xfer = resources.pp_recv->try_receive(f.pp_sequence, {&span, 1}, cuda);
            if (!xfer) return ForwardStepOutcome::InProgress;
            f.pp_recv_transfer = *xfer;
            const auto ple_global = parameters.profile->config.text.ple.layer;
            if (local.owns_ple && ple_global == local.layer_begin) {
                f.phase = ComputePhase::AwaitPle;
            } else {
                f.run->normalize_stage_entry();
                f.phase = local.owns_ple ? ComputePhase::Prefix : ComputePhase::Suffix;
            }
            break;
#else
            throw std::logic_error("Qwen4Exp pipeline receive requires distributed build");
#endif
        }

        case ComputePhase::Prefix: {
            const auto ple_local =
                parameters.profile->config.text.ple.layer - local.layer_begin;
            if (f.graph ? f.graph->advance_until(*f.graph->hook_layer()) != TargetProgress::Complete
                        : !advance_layers(f, ple_local))
                return ForwardStepOutcome::InProgress;
            f.phase = ComputePhase::AwaitPle;
            break;
        }

        case ComputePhase::AwaitPle: {
            if (local.owns_head) request_decision(f, out);
            if (!host_ple) {
                ple_ready.wait(cuda.stream());
                f.run->consume_ple(device_embedding(f.tokens, f.sequence ? 1 : f.physical.rows));
                f.phase = ComputePhase::Suffix;
                break;
            }
            const auto embedding = host_ple->try_consume(*f.ple);
            if (!embedding) return ForwardStepOutcome::InProgress;
            if (local.owns_head) request_decision(f, out);
            if (f.graph) {
                std::optional<nvtx::ScopedRange> range;
                if (f.verify) range.emplace(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp);
                if (f.graph->hook_layer()) {
                    f.graph->launch_hook(f.ple->slot);
                } else {
                    f.target_replay.slot = f.ple->slot;
                    (void)graphs->start_target(*f.graph_route, f.target_replay);
                }
            } else {
                embedding->ready.wait(cuda.stream());
                f.run->consume_ple(embedding->values);
                embedding->consumed.record(cuda.stream());
            }
            host_ple->consumer_submitted(*f.ple);
            if (const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
                forward && forward->prefetch) {
                const auto& next = *forward->prefetch;
                const ple::InputRow input{{next.member.sequence.value,
                                           next.member.sequence.generation, next.frontier,
                                           next.raw_tail},
                                          next.ids};
                host_ple->prefetch(next.ids.size(), {&input, 1});
            }
            f.phase =
                f.graph && !f.graph->hook_layer() ? ComputePhase::AfterMain : ComputePhase::Suffix;
            break;
        }

        case ComputePhase::Suffix:
            if (f.graph) {
                if (f.graph->poll() != TargetProgress::Complete)
                    return ForwardStepOutcome::InProgress;
                f.phase = ComputePhase::AfterMain;
            } else {
                if (!advance_layers(f, parameters.text.layers.size()))
                    return ForwardStepOutcome::InProgress;
                if (!local.owns_head) {
                    f.phase = ComputePhase::PpSend;
                } else {
                    Tensor logits;
                    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
                    const bool decode_head =
                        f.verify || (forward && forward->sample == SampleKind::NextToken);
                    if (decode_head && !resources.coupled_vocab)
                        logits = packed_tensor(*resources.buffers().logits,
                                               {dimension(local.vocabulary),
                                                static_cast<int>(f.tokens),
                                                static_cast<int>(f.sequence ? 1 : f.physical.rows)});
                    f.run->finish({f.sample, f.conditioning}, logits);
                    if (decode_head && resources.coupled_vocab) {
                        const int rows = static_cast<int>(f.sequence ? 1 : f.physical.rows);
                        const int t    = static_cast<int>(f.tokens);
                        const int h    = dimension(parameters.profile->config.text.hidden);
                        project_head_coupled(f.sample.view({h, t * rows}), t, rows,
                                             f.vocab_slot_cols, f.vocab_mode, &f.slow_full_logits);
                        f.head_ready = true;
                    }
                    f.phase = ComputePhase::AfterMain;
                }
            }
            break;

        case ComputePhase::PpSend: {
            if (f.tokens > 0) {
#if NINFER_ENABLE_DISTRIBUTED
                if (!resources.pp_send)
                    throw std::logic_error("Qwen4Exp non-final PP stage lacks pp_send link");
                auto& res = f.run->stage_residual();
                ConstMemorySpan span{res.data, res.bytes(), cuda.device()};
                auto xfer = resources.pp_send->try_send(f.pp_sequence, {&span, 1}, cuda);
                if (!xfer) return ForwardStepOutcome::InProgress;
                f.pp_send_transfer = *xfer;
#else
                throw std::logic_error("Qwen4Exp pipeline send requires distributed build");
#endif
            }
            f.run.reset();
            if (f.timer_started) f.prefill_timer.record_stop();
            // Multi-window control on non-final PP stage loops through all control windows cleanly.
            if (const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
                forward && forward->kind == ForwardKind::Control && f.control_window) {
                f.control_offset += f.tokens;
                if (f.control_offset == forward->rows[f.control_row].ids.size()) {
                    ++f.control_row;
                    f.control_offset = 0;
                }
                if (f.control_row != forward->rows.size()) {
                    f.pp_sequence = 0;
                    f.phase       = ComputePhase::ControlIngressWait;
                    f.ple.reset();
                    f.visual.reset();
                    break;
                }
                f.rows = forward->rows;
            }
            // Record this flight's compute-stream completion BEFORE releasing forward_owner_ to
            // the next micro-batch so an empty Commit can retire immediately without stalling
            // behind Flight k+1 on the shared FIFO compute stream!
            f.compute_done.record(cuda.stream());
            f.phase = ComputePhase::PendingCommit;
            return ForwardStepOutcome::SentToNext;
        }

        case ComputePhase::AfterMain:
            after_main(f);
            break;

        case ComputePhase::Decision:
            prepare_decision(f, out);
            if (f.phase == ComputePhase::Decision)
                return f.decision_requested ? ForwardStepOutcome::NeedDecision
                                            : ForwardStepOutcome::InProgress;
            break;

        case ComputePhase::AwaitResult:
            return ForwardStepOutcome::AwaitResult;

        case ComputePhase::Score:
            score_next(f);
            if (f.phase == ComputePhase::Score) return ForwardStepOutcome::InProgress;
            break;

        case ComputePhase::AwaitScore:
            if (!f.compute_done.ready()) return ForwardStepOutcome::InProgress;
            {
                const auto* values =
                    static_cast<const float*>(resources.egress_slot(f.frame_slot).data);
                f.logprobs.insert(f.logprobs.end(), values, values + f.score_count);
                f.score_at += f.score_count;
                f.phase = ComputePhase::Score;
            }
            break;

        case ComputePhase::ControlStepWait:
            if (!f.compute_done.ready()) return ForwardStepOutcome::InProgress;
            finish_control_window(f);
            break;

        case ComputePhase::ControlCounts:
            enqueue_control_counts(f);
            break;

        case ComputePhase::AwaitControl:
            if (!f.compute_done.ready()) return ForwardStepOutcome::InProgress;
            if (f.control_row != std::get<ForwardWork>(f.request.work.operation).rows.size()) {
                f.phase = ComputePhase::ControlCounts;
                break;
            }
            if (!pp) gpu_timer.observe_result(f.gpu);
            f.collected_result.emplace(Result(f.result));
            f.phase = ComputePhase::AwaitResult;
            return ForwardStepOutcome::AwaitResult;

        case ComputePhase::PendingCommit:
        case ComputePhase::Retiring:
            return ForwardStepOutcome::InProgress;
        }
    }
}

Result RankProgramImpl::collect_frame_result(ComputeFrame& f) {
    if (f.zero_source) {
        f.phase = ComputePhase::PendingCommit;
        return Result(ComputeResult{});
    }
    auto& actions = resources.compute_actions_slot(f.frame_slot);
    if (actions.occupied()) actions.finish();
    if (f.collected_result) {
        auto out = std::move(*f.collected_result);
        f.collected_result.reset();
        f.phase = ComputePhase::PendingCommit;
        return out;
    }
    finish_result(f);
    f.phase = ComputePhase::PendingCommit;
    return Result(f.result);
}

void RankProgramImpl::finish_result(ComputeFrame& f) {
    auto& result = f.result;
    result.rows.resize(f.rows.size());
    const auto& buffers      = resources.buffers();
    const auto egress        = resources.egress_slot(f.frame_slot);
    const auto* ids          = static_cast<const TokenId*>(egress.data);
    const auto* forward      = std::get_if<ForwardWork>(&f.request.work.operation);
    const bool sampled       = f.verify || (forward && forward->sample != SampleKind::None);
    const auto probabilities = [&](const TensorRegion& region) {
        return static_cast<const float*>(
            egress.subspan(region.region.offset - buffers.sampled_ids->region.offset).data);
    };
    const bool skip_top1 =
        resources.coupled_vocab &&
        f.vocab_mode == static_cast<std::uint8_t>(CoupledVocabMode::Keys);
    const auto* top1 = forward && forward->sample == SampleKind::NextToken &&
                       buffers.top1_probabilities && !skip_top1
                           ? probabilities(*buffers.top1_probabilities)
                           : nullptr;
    const auto* confidence     = f.verify ? probabilities(*buffers.draft_confidences) : nullptr;
    const std::int32_t* counts = nullptr;
    if (f.verify) {
        counts = reinterpret_cast<const std::int32_t*>(
            egress.subspan(buffers.output_counts->region.offset - buffers.sampled_ids->region.offset)
                .data);
    }
    f.commit_sampled_tokens.clear();
    for (std::size_t b = 0; b < f.rows.size(); ++b) {
        auto& row     = result.rows[b];
        row.processed = f.verify ? 0 : f.rows[b].ids.size();
        row.drafts    = f.verify ? f.verify->extents[b] : 0;
        if (top1) row.target_top1_probability = top1[b];
        for (std::uint32_t step = 0; step < row.drafts; ++step)
            row.draft_confidences.push_back(confidence[step * f.physical.rows + b]);
        if (sampled && !f.packed) {
            const auto count = counts ? counts[b] : 1;
            if (count < 1 || static_cast<std::uint32_t>(count) > row.drafts + 1)
                throw std::logic_error("Qwen4Exp generated prefix exceeds its licensed extent");
            const auto stride = f.verify ? f.verify->width : 1;
            row.tokens.assign(ids + stride * b, ids + stride * b + count);
            row.accepted_drafts = count - 1;
            row.dead_positions  = f.dead_positions[b];
            f.commit_sampled_tokens.push_back(row.tokens.front());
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
            f.commit_sampled_tokens.push_back(ids[i]);
        }
    }
    if (f.timer_started)
        f.gpu.add_prefill(
            static_cast<std::uint64_t>(double(f.prefill_timer.elapsed_ms()) * 1.0e6 + 0.5));

    if (parameters.profile->local.pp_size == 1) {
        gpu_timer.observe_result(f.gpu);
        if (ExecutionTypes::describe_work(f.request.work).kind == ExecutionKind::Decode)
            gpu_timer.observe_decode(f.gpu, f.verify.has_value());
    }
}

void RankProgramImpl::begin_commit_frame(ComputeFrame& f, runtime::CommandSequence command,
                                         Commit&& commit) {
    if (f.zero_source) {
        f.compute_done.record(cuda.stream());
        f.retirement = command;
        f.phase      = ComputePhase::Retiring;
        return;
    }
    const auto& local      = parameters.profile->local;
    const bool pp          = local.pp_size > 1;
    bool launched_gpu_work = false;
    if (!pp) gpu_timer.resolve();

    if (local.owns_head) {
        const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
        if (f.verify || (parameters.mtp && forward && forward->kind == ForwardKind::Ordinary))
            launched_gpu_work |= commit_mtp(f, commit);
        else if (const auto* work = std::get_if<ForwardWork>(&f.request.work.operation);
                 work && work->sample != SampleKind::None) {
            const auto& io = pp ? resources.plan.persistent.buffers : resources.buffers();
            const int batch =
                f.packed ? dimension(f.packed->sampled_members.size()) : dimension(commit.rows.size());
            auto* lengths =
                static_cast<std::int32_t*>(host_tensor(io.batch.count_columns, f.frame_slot).data);
            auto* slots =
                static_cast<std::int32_t*>(host_tensor(io.batch.count_slots, f.frame_slot).data);
            bool any = false;
            for (int b = 0; b < batch; ++b) {
                const auto member      = f.packed ? f.packed->sampled_members[b] : b;
                const auto& sampling   = f.rows[member].sampling;
                const auto& row_commit = commit.rows[member];
                lengths[b] =
                    !row_commit.terminal && !row_commit.cancelled && !row_commit.failed &&
                            (sampling.presence_penalty || sampling.frequency_penalty)
                        ? row_commit.accepted
                        : 0;
                slots[b] = f.rows[member].member.residency.lane.value;
                any |= lengths[b] != 0;
            }
            if (any) {
                auto counts = device_tensor(*io.token_counts);
                if (pp) {
                    auto columns     = device_tensor(*io.pp_commit_columns).slice(0, 0, batch);
                    auto count_slots = device_tensor(*io.pp_commit_slots).slice(0, 0, batch);
                    auto sampled_dev = packed_tensor(*io.pp_commit_sampled_ids, {1, batch});
                    copy_bytes_async({columns.data, columns.bytes(), cuda.device()},
                                     {lengths, columns.bytes(), Device::cpu(), true}, cuda);
                    copy_bytes_async({count_slots.data, count_slots.bytes(), cuda.device()},
                                     {slots, count_slots.bytes(), Device::cpu(), true}, cuda);
                    auto* aux = static_cast<TokenId*>(resources.compute_aux_slot(f.frame_slot).data);
                    std::copy_n(f.commit_sampled_tokens.begin(), batch, aux);
                    copy_bytes_async({sampled_dev.data, sampled_dev.bytes(), cuda.device()},
                                     {aux, sampled_dev.bytes(), Device::cpu(), true}, cuda);
                    ops::increment_token_counts_batch(sampled_dev, columns, count_slots, counts,
                                                      cuda);
                } else {
                    auto columns = device_tensor(io.batch.count_columns).slice(0, 0, batch);
                    copy_bytes_async({columns.data, columns.bytes(), cuda.device()},
                                     {lengths, columns.bytes(), Device::cpu(), true}, cuda);
                    ops::increment_token_counts_batch(
                        packed_tensor(*io.sampled_ids, {1, batch}), columns,
                        device_tensor(io.batch.count_slots).slice(0, 0, batch), counts, cuda);
                }
                launched_gpu_work = true;
            }
        }
    }
    for (const auto& row : commit.rows)
        f.release_vision |= row.cancelled || row.failed || row.terminal;
    auto& actions = resources.compute_actions_slot(f.frame_slot);
    if (actions.occupied() && actions.ready()) actions.finish();
    const auto commit_actions = local_actions(commit.actions, local.rank);
    if (!commit_actions.empty()) {
        if (actions.occupied()) actions.drain();
        actions.submit(commit_actions);
        launched_gpu_work = true;
    }
    if (!pp) gpu_timer.record_retirement();
    // In PP > 1, skip re-recording compute_done on a no-op Commit so retirement is NOT pushed
    // behind the next overlapped micro-batch already enqueued on `cuda.stream()`!
    if (!pp || launched_gpu_work) f.compute_done.record(cuda.stream());
    f.retirement = command;
    f.phase      = ComputePhase::Retiring;
}

void RankProgramImpl::begin_discard_frame(ComputeFrame& f, runtime::CommandSequence command) {
    const bool pp = parameters.profile->local.pp_size > 1;
    if (!pp && !f.zero_source) gpu_timer.resolve();
    f.release_vision = true;
    f.retirement     = command;
    if (host_ple && parameters.profile->local.owns_ple) host_ple->cancel(f.request.ticket);
    if (f.graph) f.graph->cancel();
    if (resources.experts) resources.experts->cancel();
    f.run.reset();
    if (!pp && !f.zero_source) gpu_timer.record_retirement();
    f.compute_done.record(cuda.stream());
    f.phase = ComputePhase::Retiring;
}

bool RankProgramImpl::frame_retire_ready(const ComputeFrame& f) const {
    if (!f.compute_done.ready()) return false;
    if (!resources.compute_actions_slot(f.frame_slot).ready()) return false;
#if NINFER_ENABLE_DISTRIBUTED
    if (f.pp_send_transfer && resources.pp_send && !resources.pp_send->retired(*f.pp_send_transfer))
        return false;
    if (f.pp_recv_transfer && resources.pp_recv && !resources.pp_recv->retired(*f.pp_recv_transfer))
        return false;
#endif
    if (host_ple && parameters.profile->local.owns_ple && !host_ple->retired(f.request.ticket))
        return false;
    return true;
}

RankExecutionObservation RankProgramImpl::finish_retire_frame(ComputeFrame& f) {
    const bool pp = parameters.profile->local.pp_size > 1;
    auto& actions = resources.compute_actions_slot(f.frame_slot);
    if (actions.occupied()) actions.finish();
    if (resources.vision) {
        const auto* active  = resources.vision->current();
        const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
        if (active && forward && forward->visual && forward->visual->window.id == active->id &&
            (f.release_vision ||
             forward->rows.front().main_frontier + forward->rows.front().ids.size() >=
                 active->plan->consume_end))
            resources.vision->release(active->id);
    }
    auto observation = retirement_observation();
    if (!f.zero_source) {
        if (!parameters.profile->local.owns_head && f.timer_started)
            f.gpu.add_prefill(
                static_cast<std::uint64_t>(double(f.prefill_timer.elapsed_ms()) * 1.0e6 + 0.5));
        if (!pp) gpu_timer.observe_retirement(f.gpu);
        observation.gpu = f.gpu;
    }
    const auto work = ExecutionTypes::describe_work(f.request.work);
    if (f.attention.forwards) observation.attention = {work.kind, f.attention};
    observation.path = !f.graph            ? ExecutionPath::Eager
                       : resources.experts ? ExecutionPath::Mixed
                                           : ExecutionPath::Graph;
    live_frames.at(f.frame_slot) = nullptr;
    return observation;
}

void RankProgramImpl::drain_device_impl() {
    if (drained) return;
    drained = true;
    std::exception_ptr failure;
    const auto attempt = [&](auto&& action) {
        try {
            action();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    };
    for (const auto* f : live_frames) {
        if (!f) continue;
        if (host_ple && parameters.profile->local.owns_ple)
            attempt([&] { host_ple->cancel(f->request.ticket); });
        if (f->graph) attempt([&] { f->graph->cancel(); });
    }
    if (host_ple) attempt([&] { host_ple->drain(); });
    if (resources.experts) attempt([&] { resources.experts->cancel(); });
    attempt([&] { resources.synchronize(); });
    std::fill(live_frames.begin(), live_frames.end(), nullptr);
    if (failure) std::rethrow_exception(failure);
}

} // namespace ninfer::models::qwen4_exp::detail
