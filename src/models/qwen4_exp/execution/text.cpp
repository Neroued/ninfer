#include "models/qwen4_exp/execution/text.h"
#include "models/qwen4_exp/execution/gdn.h"
#include "models/qwen4_exp/execution/qsa.h"
#include "models/qwen4_exp/execution/ple.h"
#include "core/transfer.h"
#include "core/nvtx.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"

namespace ninfer::models::qwen4_exp::execution {

TextRun::TextRun(const Parameters& p, TextExecution execution, BatchView batch, StateUpdate update,
                 CudaExecutionView cuda)
    : parameters_(p), execution_(execution), batch_(batch), update_(update), cuda_(cuda),
      partition_(sequence_update(update) && p.profile->local.pp_size == 1
                     ? sequence_parallel_policy(p.profile->local.size)
                           .partition(batch.tokens, p.profile->local.tp_rank)
                     : TokenPartition(batch.tokens * batch.batch)),
      scope_(execution.workspace.scope()),
      roots_(workspace::roots(execution.workspace, p.profile->config.text,
                              batch.tokens * batch.batch, partition_.padded)),
      expert_activity_(execution.experts ? execution.experts->begin(batch.tokens * batch.batch,
                                                                    batch.active_tokens)
                                         : std::nullopt) {
    if (batch.tokens <= 0 || batch.batch < 1 || (sequence_update(update) && batch.batch != 1) ||
        (std::holds_alternative<StepUpdate>(update) && batch.tokens != 1) ||
        (std::holds_alternative<VerifyRecords>(update) && batch.tokens < 2))
        throw std::invalid_argument("invalid Qwen4Exp sequence/step window");
    if (partition_.split() && !execution_.parallel)
        throw std::invalid_argument("Qwen4Exp sequence partition requires its parallel group");
    partition_.clear_padding(roots_.exchange_input, 1, cuda_);
    partition_.clear_padding(roots_.exchange_output, 1, cuda_);
}

void TextRun::mix(const HcParameters& p) {
    auto input = partitioned_ ? partition_.local(roots_.exchange_input, 1) : roots_.input;
    ops::hc_mix(roots_.normalized, p.mix, execution_.workspace, input, roots_.injection, cuda_);
    if (partitioned_) {
        const auto local = partition_.exchange(roots_.exchange_input, 1);
        execution_.parallel->gather(local, roots_.exchange_input, cuda_);
    }
}

Tensor TextRun::reduce_output() {
    if (partitioned_) {
        auto local = partition_.exchange(roots_.exchange_output, 1);
        execution_.parallel->sum_scatter(roots_.exchange_output, local, cuda_);
        return partition_.local(roots_.exchange_output, 1);
    }
    if (execution_.parallel) execution_.parallel->sum(roots_.output, cuda_);
    return roots_.output;
}

void TextRun::stem(std::optional<models::vision::EmbeddingView> visual) {
    const auto& p = parameters_.text;
    ops::embedding(batch_.ids.view({batch_.tokens * batch_.batch}), p.embedding, roots_.input,
                   cuda_);
    if (visual)
        for (const auto& slice : visual->slices)
            ops::scatter(slice.features, slice.columns, roots_.input, cuda_);
    ops::hc_expand_norm(roots_.input, p.layers.front().attention_hc.norm,
                        parameters_.profile->config.text.norm_epsilon, roots_.residual,
                        roots_.normalized, cuda_);
}

void TextRun::normalize_stage_entry() {
    ops::hc_grouped_rmsnorm(roots_.residual, parameters_.text.layers.front().attention_hc.norm,
                            parameters_.profile->config.text.norm_epsilon, roots_.normalized,
                            cuda_);
}

bool TextRun::advance_layer(std::uint32_t i) {
    const nvtx::ScopedRange range(nvtx::Name::TextLayer, nvtx::Category::Runtime, i);
    const auto& p = parameters_.text.layers[i];
    if (waiting_moe_) {
        if (!execution_.experts->poll()) return false;
        waiting_moe_ = false;
    } else {
        if (execution_.experts && !execution_.experts->try_before_layer(p.moe.bank)) return false;
        mixer(i);
        if (execution_.experts) {
            const auto valid = std::holds_alternative<PackedPrefillState>(update_)
                                   ? Tensor{}
                                   : batch_.valid_columns;
            if (!execution_.experts->start(p.moe.bank, roots_.input, roots_.output,
                                           {valid, batch_.tokens}, execution_.workspace, {})) {
                waiting_moe_ = true;
                return false;
            }
        } else
            resident_moe(i);
    }
    combine(i);
    return true;
}

QsaRun TextRun::local_qsa(std::uint32_t i) {
    const auto& local    = parameters_.profile->local;
    const auto global_i  = local.layer_begin + i;
    const auto& state    = parameters_.profile->config.text.layers[global_i];
    const auto qsa_index = state.state_index - local.qsa_layer_begin;
    const auto& p        = parameters_.text.layers[i];
    auto& arena          = execution_.workspace;
    ops::QsaRawRecordWriteView records;
    if (!sequence_update(update_)) {
        records = {
            execution_.qsa_raw_records.slice(3, qsa_index, 1).slice(2, 0, batch_.batch),
            execution_.qsa_coordinate_records.slice(3, qsa_index, 1).slice(2, 0, batch_.batch),
            batch_.record_offsets};
    }
    const auto after = std::holds_alternative<VerifyRecords>(update_)
                           ? std::nullopt
                           : std::optional{execution_.states.main_tail(qsa_index,
                                                                       batch_.destination_offsets)};
    return QsaRun(roots_.input, parameters_.profile->local.qsa, std::get<QsaParameters>(p.mixer),
                  batch_, execution_.states.main_tail(qsa_index, batch_.source_offsets), after,
                  execution_.cache.layer(qsa_index), records, roots_.output, arena, cuda_,
                  std::get_if<PackedPrefillState>(&update_));
}

void TextRun::mixer(std::uint32_t i, const QsaSubmit& submit) {
    const auto& config   = parameters_.profile->config.text;
    const auto& local    = parameters_.profile->local;
    const auto global_i  = local.layer_begin + i;
    const auto& p        = parameters_.text.layers[i];
    const auto& state    = config.layers[global_i];
    mix(p.attention_hc);
    if (const auto* g = std::get_if<GdnParameters>(&p.mixer)) {
        const auto gdn_index = state.state_index - local.gdn_layer_begin;
        gdn(roots_.input, parameters_.profile->local.gdn, *g, batch_, execution_.states.gdn(),
            gdn_index, update_, config.norm_epsilon, roots_.output, execution_.workspace, cuda_);
    } else {
        local_qsa(i).execute(submit);
    }
    if (i == 0 && execution_.first_collective_ready)
        execution_.first_collective_ready->wait(cuda_.stream());
    const auto output = reduce_output();
    ops::hc_combine_norm(roots_.residual, output, roots_.injection, p.moe_hc.norm,
                         config.norm_epsilon, roots_.residual, roots_.normalized, cuda_);
    mix(p.moe_hc);
}

void TextRun::resident_moe(std::uint32_t i) {
    const auto& p = parameters_.text.layers[i].moe;
    if (execution_.distributed_moe) {
        if (partitioned_) {
            auto x_in  = partition_.local(roots_.exchange_input, 1);
            auto y_out = partition_.local(roots_.exchange_output, 1);
            execution_.distributed_moe->execute(i, x_in, distributed_moe_inputs(p),
                                                ops::MoeEpilogue::Write, y_out,
                                                {Tensor{}, x_in.ne[1]}, execution_.workspace, cuda_,
                                                execution_.distributed_moe_max_peer_tokens);
        } else {
            execution_.distributed_moe->execute(i, roots_.input, distributed_moe_inputs(p),
                                                ops::MoeEpilogue::Write, roots_.output,
                                                {batch_.valid_columns, batch_.tokens},
                                                execution_.workspace, cuda_,
                                                execution_.distributed_moe_max_peer_tokens);
        }
        return;
    }
    moe::execute_softmax(roots_.input, p, p.resident, ops::MoeEpilogue::Write, roots_.output,
                         {batch_.valid_columns, batch_.tokens}, execution_.workspace, cuda_);
}

void TextRun::gpu_moe(const moe::GpuCall& call) {
    auto scratch = execution_.workspace.scope();
    call(roots_.input, roots_.output, {batch_.valid_columns, batch_.tokens}, execution_.workspace,
         {});
}

void TextRun::combine(std::uint32_t i) {
    // DistributedMoeBackend returns semantically complete FFN output (Routed + Shared);
    // skip redundant TP reduce_output() when distributed_moe handled this layer.
    const auto output =
        execution_.distributed_moe
            ? (partitioned_ ? partition_.local(roots_.exchange_output, 1) : roots_.output)
            : reduce_output();
    const auto& config  = parameters_.profile->config.text;
    const auto& local   = parameters_.profile->local;
    const auto global_i = local.layer_begin + i;
    const bool stage_exit_to_next =
        (i + 1 == parameters_.text.layers.size()) && !local.owns_head;
    if (stage_exit_to_next || global_i + 1 == config.ple.layer) {
        ops::hc_combine(roots_.residual, output, roots_.injection, roots_.residual, cuda_);
    } else {
        const auto& norm = i + 1 < parameters_.text.layers.size()
                               ? parameters_.text.layers[i + 1].attention_hc.norm
                               : parameters_.text.final_hc->norm;
        ops::hc_combine_norm(roots_.residual, output, roots_.injection, norm, config.norm_epsilon,
                             roots_.residual, roots_.normalized, cuda_);
    }
}

void TextRun::consume_ple(const Tensor& embedding) {
    const auto& p       = parameters_.text;
    const auto& local   = parameters_.profile->local;
    const auto local_st = parameters_.profile->config.text.ple.layer - local.layer_begin;
    ops::PleConvRecordWindowView records;
    if (!sequence_update(update_))
        records = {execution_.ple_records.slice(2, 0, batch_.batch), batch_.record_offsets};
    const auto after = std::holds_alternative<VerifyRecords>(update_)
                           ? std::nullopt
                           : std::optional{execution_.states.ple(batch_.destination_offsets)};
    ple(embedding, parameters_.profile->config.text, *p.ple, batch_,
        execution_.states.ple(batch_.source_offsets), after, records,
        p.layers[local_st].attention_hc, roots_.residual, roots_.normalized, execution_.workspace,
        cuda_, std::get_if<PackedPrefillState>(&update_));
    if (partition_.split()) {
        roots_.residual   = partition_.local(roots_.residual, 2);
        roots_.normalized = partition_.local(roots_.normalized, 2);
        roots_.injection  = partition_.local(roots_.injection, 1);
        partitioned_      = true;
    }
}

void TextRun::finish(TextOutputs output, Tensor logits) {
    const auto& p = parameters_.text;
    if (output.conditioning.data)
        copy_bytes_async({output.conditioning.data, output.conditioning.bytes(), cuda_.device()},
                         {roots_.residual.data, roots_.residual.bytes(), cuda_.device()}, cuda_);
    auto sample =
        output.sample.view({dimension(parameters_.profile->config.text.hidden), partition_.padded});
    auto local = partitioned_ ? partition_.local(sample, 1) : sample;
    ops::hc_mix(roots_.normalized, p.final_hc->mix, execution_.workspace, local, cuda_);
    if (partitioned_) {
        partition_.clear_padding(sample, 1, cuda_);
        execution_.parallel->gather(partition_.exchange(sample, 1), sample, cuda_);
    }
    sample = sample.slice(1, 0, partition_.columns);
    if (logits.data) {
        logits = logits.view({logits.ne[0], batch_.tokens * batch_.batch});
        project_head(sample, *p.head, logits, execution_.workspace, cuda_);
    }
}

void project_head(const Tensor& sample, const LinearParameters& head, Tensor& logits,
                  MemoryArena& arena, CudaExecutionView cuda) {
    auto scope = arena.scope();
    ops::linear(sample, head.weight, logits, head.policy, arena, cuda);
}

} // namespace ninfer::models::qwen4_exp::execution
