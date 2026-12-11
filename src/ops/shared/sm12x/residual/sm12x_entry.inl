#pragma once

#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/residual/ple.h"
#include "common/residual/operands.h"

#include <stdexcept>

namespace ninfer::ops {

void hc_expand_norm(const Tensor& embedding, const Tensor& norm_weight, float epsilon,
                    Tensor& residual, Tensor& normalized, const ExecutionView&) {
    (void)common::validate_hc_expand_norm(embedding, norm_weight, epsilon, residual, normalized);
    throw std::runtime_error("hc_expand_norm: SM12x implementation pending M4");
}

void hc_grouped_rmsnorm(const Tensor& residual, const Tensor& norm_weight, float epsilon,
                        Tensor& normalized, const ExecutionView&) {
    (void)common::validate_hc_grouped_rmsnorm(residual, norm_weight, epsilon, normalized);
    throw std::runtime_error("hc_grouped_rmsnorm: SM12x implementation pending M4");
}

void hc_combine(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                Tensor& updated_residual, const ExecutionView&) {
    (void)common::validate_hc_combine(residual, block_output, injection, updated_residual);
    throw std::runtime_error("hc_combine: SM12x implementation pending M4");
}

void hc_stream_mean(const Tensor& residual, Tensor& output, const ExecutionView&) {
    (void)common::validate_hc_stream_mean(residual, output);
    throw std::runtime_error("hc_stream_mean: SM12x implementation pending M4");
}

void hc_combine_norm(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                     const Tensor& next_norm_weight, float epsilon, Tensor& updated_residual,
                     Tensor& normalized, const ExecutionView&) {
    (void)common::validate_hc_combine_norm(residual, block_output, &injection, next_norm_weight,
                                           epsilon, updated_residual, normalized);
    throw std::runtime_error("hc_combine_norm: SM12x implementation pending M4");
}

void hc_combine_norm(const Tensor& residual, const Tensor& block_output,
                     const Tensor& next_norm_weight, float epsilon, Tensor& updated_residual,
                     Tensor& normalized, const ExecutionView&) {
    (void)common::validate_hc_combine_norm(residual, block_output, nullptr, next_norm_weight,
                                           epsilon, updated_residual, normalized);
    throw std::runtime_error("hc_combine_norm(unit): SM12x implementation pending M4");
}

std::size_t hc_mix_workspace_capacity_bytes(const HcMixWeights&, std::int32_t, std::int32_t,
                                            std::int32_t, HcMixOptions) {
    return 0;
}

void hc_mix(const Tensor& normalized, const HcMixWeights& weights, WorkspaceArena&, Tensor& x_out,
            Tensor& injection_out, const ExecutionView&, HcMixOptions) {
    (void)common::validate_hc_mix(normalized, weights, x_out, injection_out);
    throw std::runtime_error("hc_mix: SM12x implementation pending M4");
}

std::size_t hc_combine_mix_workspace_capacity_bytes(const HcMixWeights&, std::int32_t,
                                                    std::int32_t, std::int32_t, HcMixOptions) {
    return 0;
}

void hc_combine_mix(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                    const Tensor& next_norm_weight, float epsilon, const HcMixWeights& weights,
                    WorkspaceArena&, Tensor& updated_residual, Tensor& x_out,
                    Tensor& next_injection_out, const ExecutionView&, HcMixOptions) {
    (void)common::validate_hc_combine_mix(residual, block_output, injection, next_norm_weight,
                                          epsilon, weights, updated_residual, x_out,
                                          next_injection_out);
    throw std::runtime_error("hc_combine_mix: SM12x implementation pending M4");
}

void ngram_embedding_lookup(const Tensor& token_ids, const Tensor& valid_columns,
                            const PleTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleTableShard> shards,
                            Tensor& embedding, const ExecutionView&) {
    (void)common::validate_ple_lookup(token_ids, &valid_columns, nullptr, before, hash, eos, shards,
                                      embedding);
    throw std::runtime_error("ngram_embedding_lookup: SM12x implementation pending M4");
}

void ngram_embedding_lookup(const Tensor& token_ids, const RaggedBatchView& batch,
                            const PleTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleTableShard> shards,
                            Tensor& embedding, const ExecutionView&) {
    (void)common::validate_ple_lookup(token_ids, nullptr, &batch, before, hash, eos, shards,
                                      embedding);
    throw std::runtime_error("ngram_embedding_lookup(ragged): SM12x implementation pending M4");
}

void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const Tensor& valid_columns,
              PleConvRecordWindowView records, Tensor& gated_value, const ExecutionView&) {
    (void)common::validate_ple_gate(projected, residual, parameters, &valid_columns, nullptr,
                                    records.values, &records.offsets, gated_value);
    throw std::runtime_error("ple_gate: SM12x implementation pending M4");
}

void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const RaggedBatchView& batch,
              Tensor& record_values, Tensor& gated_value, const ExecutionView&) {
    (void)common::validate_ple_gate(projected, residual, parameters, nullptr, &batch, record_values,
                                    nullptr, gated_value);
    throw std::runtime_error("ple_gate(ragged): SM12x implementation pending M4");
}

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const Tensor& valid_columns, const PleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated_residual,
                  const ExecutionView&, const PleConvNormOutput* norm) {
    (void)common::validate_ple_conv_add(residual, gated_value, kernel, &valid_columns, nullptr,
                                        before, current.values, &current.offsets, updated_residual,
                                        norm);
    throw std::runtime_error("ple_conv_add: SM12x implementation pending M4");
}

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const RaggedBatchView& batch, const PleConvStateView& before,
                  const Tensor& current_values, Tensor& updated_residual, const ExecutionView&,
                  const PleConvNormOutput* norm) {
    (void)common::validate_ple_conv_add(residual, gated_value, kernel, nullptr, &batch, before,
                                        current_values, nullptr, updated_residual, norm);
    throw std::runtime_error("ple_conv_add(ragged): SM12x implementation pending M4");
}

std::size_t ple_gate_conv_add_workspace_capacity_bytes(std::int32_t features,
                                                       std::int32_t max_tokens,
                                                       std::int32_t max_batch,
                                                       bool update_history) {
    return common::ple_gate_conv_add_scratch_bytes(features, max_tokens, max_batch, update_history);
}

void ple_gate_conv_add(const PleProjectionView& projected, const Tensor& residual,
                       const PleGateParameters& parameters, const Tensor& kernel,
                       const Tensor& valid_columns, const PleConvStateView& before,
                       const PleConvRecordWindowView* record_dest,
                       const PleConvStateView* state_after, const Tensor* live_rows,
                       Tensor& updated_residual, const PleConvNormOutput* norm, WorkspaceArena&,
                       const ExecutionView&) {
    (void)common::validate_ple_gate_conv_add(projected, residual, parameters, kernel, valid_columns,
                                             before, record_dest, state_after, live_rows,
                                             updated_residual, norm);
    throw std::runtime_error("ple_gate_conv_add: SM12x implementation pending M4");
}

void ple_state_extract(const PleConvStateView& before, const PleConvRecordReadView& records,
                       const Tensor& accepted_columns, const PleConvStateView& after,
                       const Tensor& live_rows, const ExecutionView&) {
    (void)common::validate_ple_state_extract(before, records.values, &records.valid_columns,
                                             &accepted_columns, nullptr, after, &live_rows);
    throw std::runtime_error("ple_state_extract: SM12x implementation pending M4");
}

void ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                       const RaggedBatchView& batch, const PleConvStateView& after,
                       const ExecutionView&) {
    (void)common::validate_ple_state_extract(before, record_values, nullptr, nullptr, &batch, after,
                                             nullptr);
    throw std::runtime_error("ple_state_extract(ragged): SM12x implementation pending M4");
}

} // namespace ninfer::ops
