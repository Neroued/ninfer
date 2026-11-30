#include "models/glm5next/program/internal.h"

#include "models/glm5next/execution/mtp.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sequence.h"

namespace ninfer::models::glm5next::detail {
void RankProgramImpl::stage_conditioning(int rows) {
    const auto& io = frame;
    auto out       = resources.packed(io.mtp->previous_hidden,
                                      {dimension(parameters.profile->config.text.hidden), rows});
    ops::gather(resources.states.hidden(row(io.rows.source_offsets, rows)),
                row(io.rows.base_positions, rows), out, cuda);
}

void RankProgramImpl::gather_decode_state(const execution::BatchView& call) {
    const auto& io = frame;
    const auto& m  = *io.mtp;
    const int c = call.attention.rows, h = parameters.profile->config.text.hidden;
    const int d                      = m.tail_keys.shape[0] * m.tail_keys.shape[1];
    auto tail                        = resources.states.mtp_tail(call.attention.source_offsets);
    tail.raw_keys.field.tensor.shape = tail.raw_gates.field.tensor.shape = {d, 1, 1, 1};
    const auto scratch = [&](const TensorRegion& input) {
        return resources.tensor(input).slice(3, 0, 1).slice(2, 0, c).view({d, c});
    };
    const std::array fields{
        ops::StateGather{resources.states.hidden(call.source_offsets),
                         row(io.rows.base_positions, call.rows),
                         resources.packed(m.previous_hidden, {h, call.rows})},
        ops::StateGather{tail.raw_keys, call.attention.live_rows, scratch(m.tail_keys)},
        ops::StateGather{tail.raw_gates, call.attention.live_rows, scratch(m.tail_gates)}};
    ops::gather_state_fields(fields, cuda);
}

Tensor RankProgramImpl::mtp_output_ids(int step, int batch) {
    return resources.packed(frame.speculative->drafts, {batch, dimension(shape.draft_tokens)})
        .slice(1, step, 1)
        .view({batch});
}

void RankProgramImpl::prepare_history_metadata(const ComputeFrame& f,
                                               std::span<const WorkRow> rows) {
    const auto& region = frame.mtp->skip_first;
    auto* values       = static_cast<std::int32_t*>(host(region).data);
    std::fill_n(values, f.batch.rows, 0);
    for (std::size_t b = 0; b < rows.size(); ++b)
        values[b] = rows[f.physical.members[b]].main_frontier == 0;
    upload_region(region.region, f.batch.rows * sizeof(std::int32_t));
}

void RankProgramImpl::align_history(const execution::BatchView& main, Tensor hidden, int width) {
    const auto& m = *frame.mtp;
    const int b = main.rows, t = main.tokens, h = parameters.profile->config.text.hidden;
    const int c = main.attention.rows;
    auto call =
        batch(m.history, width, c, c, main.attention.max_visible_tokens, main.sequence_owner);
    auto conditioning = resources.packed(m.conditioning, {h, width, c});
    ops::prepare_causal_pairs({hidden.view({h, t, b}),
                               resources.packed(m.previous_hidden, {h, b}),
                               main.ids,
                               main.positions,
                               {},
                               {},
                               main.valid_columns,
                               row(m.skip_first, b),
                               main.attention.to_global},
                              {conditioning, call.ids, call.positions, call.valid_columns, {}},
                              cuda);
    const bool step = !main.sequence_owner;
    const auto before =
        step ? resources.mtp_tail(0, c) : resources.states.mtp_tail(main.attention.source_offsets);
    const auto after =
        step ? before : resources.states.mtp_tail(main.attention.destination_offsets);
    execution::mtp_history(parameters, {resources.workspace, *resources.mtp, before, after}, call,
                           conditioning.view({h, width * c}), cuda);
    if (step) {
        auto destination = resources.states.mtp_tail(main.attention.destination_offsets);
        const int d      = m.tail_keys.shape[0] * m.tail_keys.shape[1];
        destination.raw_keys.field.tensor.shape =
            destination.raw_gates.field.tensor.shape = {d, 1, 1, 1};
        const auto scratch                           = [&](const TensorRegion& input) {
            return resources.tensor(input).slice(3, 0, 1).slice(2, 0, c).view({d, 1, c});
        };
        const std::array fields{
            ops::StateColumnScatter{scratch(m.tail_keys), row(frame.attention.live_columns, c),
                                    destination.raw_keys},
            ops::StateColumnScatter{scratch(m.tail_gates), row(frame.attention.live_columns, c),
                                    destination.raw_gates}};
        ops::scatter_state_fields(fields, cuda);
    }
}

void RankProgramImpl::align_packed_history(const execution::BatchView& main,
                                           const PackedPrefill& packed, const Tensor& hidden) {
    const auto& ragged = packed.mtp_ragged;
    const int segments = ragged.num_seqs();
    if (!segments) return;
    const auto& layout = *frame.packed_prefill->mtp;
    const auto& m      = *frame.mtp;
    const int h = hidden.ne[0], n = ragged.total_tokens();
    const auto source      = row(layout.source_offsets, segments);
    const auto destination = row(layout.destination_offsets, segments);
    auto previous          = resources.packed(m.previous_hidden, {h, segments});
    ops::gather(resources.states.hidden(source), row(layout.base_positions, segments), previous,
                cuda);
    auto conditioning         = resources.packed(m.conditioning, {h, n});
    const auto ids            = row(m.history.ids, n);
    const auto positions      = row(m.history.positions, n);
    const auto input_segments = row(layout.input_segments, segments);
    // Previous hidden is compact, while input segments index the global pack.
    const auto previous_rows = row(frame.attention.selection_rows, segments);
    ops::prepare_causal_pairs({packed.update.ragged,
                               hidden,
                               previous,
                               main.ids,
                               main.positions,
                               {},
                               {},
                               input_segments,
                               previous_rows,
                               row(layout.skip_first, segments)},
                              {ragged, conditioning, ids, positions, {}}, cuda);
    execution::mtp_history(
        parameters,
        {resources.workspace, *resources.mtp, resources.states.mtp_tail(source),
         resources.states.mtp_tail(destination)},
        ops::KpoolMlaRaggedBatchView{ragged, positions, row(layout.table_rows, segments)}, ids,
        conditioning, cuda);
}

void RankProgramImpl::run_mtp_zero_source(std::uint32_t rounds, std::uint32_t max_peer_tokens) {
    if (!rounds || !parameters.mtp) return;
    const bool coupled_mtp_ep =
        resources.distributed_moe &&
        parameters.profile->local.mtp_ep_size > parameters.profile->local.size;
    const bool coupled_vocab = static_cast<bool>(resources.coupled_vocab);
    if (!coupled_mtp_ep && !coupled_vocab) return;
    const auto inputs =
        execution::distributed_moe_inputs(parameters.profile->mtp->moe, parameters.mtp->moe);
    const auto& head = parameters.mtp->head;
    const auto slot_cols = std::max<std::uint32_t>(1U, max_peer_tokens);
    for (std::uint32_t r = 0; r < rounds; ++r) {
        if (coupled_mtp_ep) {
            resources.distributed_moe->execute_zero_source(0U, inputs, resources.workspace, cuda,
                                                           max_peer_tokens);
        }
#if NINFER_ENABLE_DISTRIBUTED
        if (coupled_vocab) {
            resources.coupled_vocab->propose_greedy_zero_source(
                slot_cols, head.weight, head.policy, resources.workspace, cuda);
        }
#else
        (void)head;
        (void)slot_cols;
#endif
    }
}

execution::MtpRun RankProgramImpl::mtp_run(std::uint32_t step, const execution::BatchView& call,
                                           std::uint32_t max_peer_tokens) {
    const int c       = call.attention.rows;
    const auto before = step ? resources.mtp_tail(step == 1 ? 0 : 1 + (step - 2) % 2, c)
                             : resources.states.mtp_tail(call.attention.source_offsets);
    const auto after  = resources.mtp_tail(step ? 1 + (step - 1) % 2 : 0, c);
    const bool coupled_mtp =
        resources.distributed_moe &&
        parameters.profile->local.mtp_ep_size > parameters.profile->local.size;
    return execution::MtpRun(
        parameters,
        {resources.workspace, *resources.mtp, before, after, parallel ? &*parallel : nullptr,
         coupled_mtp ? resources.distributed_moe.get() : nullptr,
         max_peer_tokens ? max_peer_tokens : static_cast<std::uint32_t>(call.rows)},
        call, cuda);
}

execution::MlaSelection RankProgramImpl::mtp_selection(std::uint32_t step, int c) {
    auto selected          = frame.mtp->selection.bind(resources.fixed());
    selected.pool_ids      = selected.pool_ids.slice(1, 0, c);
    selected.pool_counts   = selected.pool_counts.slice(0, 0, c);
    selected.selection_end = selected.selection_end.slice(0, 0, c);
    return {selected, step && parameters.profile->config.text.mla.share_mtp_selection};
}

void RankProgramImpl::mtp_forward(std::uint32_t step, const execution::BatchView& call,
                                  const execution::MlaSubmit& submit,
                                  std::uint32_t max_peer_tokens) {
    const auto& io = frame;
    const auto& m  = *io.mtp;
    const int b = call.rows, c = call.attention.rows, h = parameters.profile->config.text.hidden;
    auto recursive      = resources.packed(m.recursive_hidden, {h, b, 2});
    const auto previous = step ? recursive.slice(2, (step - 1) % 2, 1).view({h, b})
                               : resources.packed(m.previous_hidden, {h, b});
    auto next           = recursive.slice(2, step % 2, 1).view({h, b});
    {
        auto run = mtp_run(step, call, max_peer_tokens);
        run.stem(previous);
        run.local_attention(mtp_selection(step, c), submit);
        run.finish_attention();
        run.ffn();
        run.finish(next);
    }
    auto ids         = mtp_output_ids(step, b);
    auto confidences = resources.tensor(*io.draft_confidences).slice(0, step * b, b);
    const auto& head = parameters.mtp->head;
#if NINFER_ENABLE_DISTRIBUTED
    if (resources.coupled_vocab) {
        const auto slot_cols = max_peer_tokens ? max_peer_tokens : static_cast<std::uint32_t>(b);
        resources.coupled_vocab->propose_greedy(next, slot_cols, head.weight, head.policy,
                                                call.valid_columns, ids, confidences,
                                                resources.workspace, cuda);
        return;
    }
#endif
    auto logits =
        resources.packed(*io.logits, {dimension(parameters.profile->local.vocabulary.size), b});
    ops::linear(next, head.weight, logits, head.policy, resources.workspace, cuda);
    vocabulary().propose_greedy(logits.view({logits.ne[0], 1, b}), call.valid_columns, ids,
                                confidences);
}

void RankProgramImpl::accept_mtp(int b, int w, const Tensor* slow_full_logits) {
    const auto& io    = frame;
    const auto& local = parameters.profile->local;
    auto drafts       = draft_proposals(b, dimension(shape.draft_tokens));
    auto positions = row(io.rows.sampling_positions, b), extents = row(io.speculative->extents, b);
    auto licensed = resources.packed(*io.sampled_ids, {w, b});
    auto counts   = row(*io.output_counts, b);
    const auto* configs =
        static_cast<const ops::SamplingConfig*>(resources.tensor(*io.sampling).data);
    if (resources.coupled_vocab) {
        if (slow_full_logits && slow_full_logits->data) {
            const Vocabulary full_vocab{0, parameters.profile->public_tokens, resources.workspace,
                                        cuda};
            full_vocab.accept(
                slow_full_logits->view({dimension(parameters.profile->config.text.vocabulary), w, b}),
                configs, row(io.decode.valid_columns, b), row(io.rows.live_rows, b), drafts,
                extents, positions, licensed, counts);
            return;
        }
        auto gathered = resources.packed(
            *io.gathered_candidates,
            {Vocabulary::candidates, w, b, dimension(local.vocab_tp_size)});
        ops::accept_vocabulary_candidates(gathered, configs, drafts, extents, positions, licensed,
                                          counts, row(io.rows.live_rows, b), cuda);
        return;
    }
    auto logits = resources.packed(*io.logits, {dimension(local.vocabulary.size), w, b});
    vocabulary().accept(logits, configs, row(io.decode.valid_columns, b), row(io.rows.live_rows, b),
                        drafts, extents, positions, licensed, counts);
}

void RankProgramImpl::repair_mtp_history(const execution::BatchView& call, bool repair,
                                         const SectionRecorder& record_repair) {
    const auto& io = frame;
    const auto& m  = *io.mtp;
    const int b = call.rows, w = call.tokens, c = call.attention.rows,
              h               = parameters.profile->config.text.hidden;
    const auto hidden         = resources.packed(io.pending_hidden, {h, w, b});
    auto accepted             = row(io.rows.accepted_columns, b);
    const auto& local         = call.attention;
    const auto history_update = [&] {
        const int pairs   = std::max(1, w - 1);
        auto history      = batch(m.history, pairs, c, c, call.attention.max_visible_tokens);
        auto conditioning = resources.packed(m.conditioning, {h, pairs, c});
        ops::prepare_causal_pairs(
            {hidden,
             resources.packed(m.previous_hidden, {h, b}),
             call.ids,
             call.positions,
             {},
             {},
             accepted,
             row(m.skip_first, b),
             call.attention.to_global},
            {conditioning, history.ids, history.positions, history.valid_columns, {}}, cuda);
        const auto tail = resources.mtp_tail(0, c);
        execution::mtp_history(parameters, {resources.workspace, *resources.mtp, tail, tail},
                               history, conditioning.view({h, pairs * c}), cuda);
    };
    if (record_repair)
        record_repair(history_update);
    else if (repair)
        history_update();
    auto tail                        = resources.states.mtp_tail(local.destination_offsets);
    const int features               = m.tail_keys.shape[0] * m.tail_keys.shape[1];
    tail.raw_keys.field.tensor.shape = tail.raw_gates.field.tensor.shape = {features, 1, 1, 1};
    const auto scratch = [&](const TensorRegion& input) {
        return resources.tensor(input).slice(3, 0, 1).slice(2, 0, c).view({features, 1, c});
    };
    const std::array fields{
        ops::StateColumnScatter{hidden, row(io.speculative->last_columns, b),
                                resources.states.hidden(call.destination_offsets)},
        ops::StateColumnScatter{scratch(m.tail_keys), row(io.attention.active_columns, c),
                                tail.raw_keys},
        ops::StateColumnScatter{scratch(m.tail_gates), row(io.attention.active_columns, c),
                                tail.raw_gates}};
    ops::scatter_state_fields(fields, cuda);
}

} // namespace ninfer::models::glm5next::detail
