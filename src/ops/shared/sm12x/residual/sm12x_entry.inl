#pragma once

#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/residual/mhc.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/residual/engram.h"
#include "common/residual/engram_operands.h"
#include "shared/sm12x/residual/mhc/launch.h"
#include "ninfer/ops/residual/ple.h"
#include "common/residual/operands.h"
#include "cuda_bridge.h"
#include "shared/sm12x/residual/gated_residual/launch.h"
#include "shared/sm12x/residual/ple/launch.h"

#include <stdexcept>

namespace ninfer::ops {

void hc_expand_norm(const Tensor& embedding, const Tensor& norm_weight, float epsilon,
                    Tensor& residual, Tensor& normalized, const ExecutionView& exec) {
    const auto v = common::validate_hc_expand_norm(embedding, norm_weight, epsilon, residual,
                                                   normalized);
    sm12x::residual::hc::launch_hc_expand_norm(embedding, norm_weight, epsilon, residual,
                                               normalized, v, target_hw::kChipProfile,
                                               cuda_stream_of(exec));
}

void hc_grouped_rmsnorm(const Tensor& residual, const Tensor& norm_weight, float epsilon,
                        Tensor& normalized, const ExecutionView& exec) {
    const auto v = common::validate_hc_grouped_rmsnorm(residual, norm_weight, epsilon, normalized);
    sm12x::residual::hc::launch_hc_grouped_rmsnorm(residual, norm_weight, epsilon, normalized, v,
                                                   target_hw::kChipProfile, cuda_stream_of(exec));
}

void hc_combine(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                Tensor& updated_residual, const ExecutionView& exec) {
    const auto v = common::validate_hc_combine(residual, block_output, injection, updated_residual);
    sm12x::residual::hc::launch_hc_combine(residual, block_output, injection, updated_residual, v,
                                           target_hw::kChipProfile, cuda_stream_of(exec));
}

void hc_stream_mean(const Tensor& residual, Tensor& output, const ExecutionView& exec) {
    const auto v = common::validate_hc_stream_mean(residual, output);
    sm12x::residual::hc::launch_hc_stream_mean(residual, output, v, target_hw::kChipProfile,
                                               cuda_stream_of(exec));
}

void hc_combine_norm(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                     const Tensor& next_norm_weight, float epsilon, Tensor& updated_residual,
                     Tensor& normalized, const ExecutionView& exec) {
    const auto v = common::validate_hc_combine_norm(residual, block_output, &injection,
                                                    next_norm_weight, epsilon, updated_residual,
                                                    normalized);
    sm12x::residual::hc::launch_hc_combine_norm(residual, block_output, &injection,
                                                next_norm_weight, epsilon, updated_residual,
                                                normalized, v, target_hw::kChipProfile,
                                                cuda_stream_of(exec));
}

void hc_combine_norm(const Tensor& residual, const Tensor& block_output,
                     const Tensor& next_norm_weight, float epsilon, Tensor& updated_residual,
                     Tensor& normalized, const ExecutionView& exec) {
    const auto v = common::validate_hc_combine_norm(residual, block_output, nullptr,
                                                    next_norm_weight, epsilon, updated_residual,
                                                    normalized);
    sm12x::residual::hc::launch_hc_combine_norm(residual, block_output, nullptr, next_norm_weight,
                                                epsilon, updated_residual, normalized, v,
                                                target_hw::kChipProfile, cuda_stream_of(exec));
}

std::size_t hc_mix_workspace_capacity_bytes(const HcMixWeights& weights, std::int32_t hidden_size,
                                            std::int32_t min_tokens, std::int32_t max_tokens,
                                            HcMixOptions opts) {
    return sm12x::residual::hc::hc_mix_workspace_bytes(weights, hidden_size, min_tokens, max_tokens,
                                                       opts, target_hw::kChipProfile);
}

void hc_mix(const Tensor& normalized, const HcMixWeights& weights, WorkspaceArena& workspace,
            Tensor& x_out, Tensor& injection_out, const ExecutionView& exec, HcMixOptions opts) {
    const auto v = common::validate_hc_mix(normalized, weights, x_out, &injection_out);
    sm12x::residual::hc::launch_hc_mix(normalized, weights, workspace, x_out, static_cast<float*>(injection_out.data), v,
                                       opts, target_hw::kChipProfile, exec);
}

std::size_t hc_combine_mix_workspace_capacity_bytes(const HcMixWeights& weights,
                                                    std::int32_t hidden_size,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens, HcMixOptions opts) {
    return sm12x::residual::hc::hc_combine_mix_workspace_bytes(
        weights, hidden_size, min_tokens, max_tokens, opts, target_hw::kChipProfile);
}

void hc_combine_mix(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                    const Tensor& next_norm_weight, float epsilon, const HcMixWeights& weights,
                    WorkspaceArena& workspace, Tensor& updated_residual, Tensor& x_out,
                    Tensor& next_injection_out, const ExecutionView& exec, HcMixOptions opts) {
    const auto v = common::validate_hc_combine_mix(residual, block_output, injection,
                                                   next_norm_weight, epsilon, weights,
                                                   updated_residual, x_out, &next_injection_out);
    sm12x::residual::hc::launch_hc_combine_mix(residual, block_output, injection, next_norm_weight,
                                               epsilon, weights, workspace, updated_residual, x_out,
                                               static_cast<float*>(next_injection_out.data), v, opts, target_hw::kChipProfile,
                                               exec);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFinalMixWeights& weights, std::int32_t hidden_size,
                                            std::int32_t min_tokens, std::int32_t max_tokens,
                                            HcMixOptions opts) {
    return sm12x::residual::hc::hc_mix_workspace_bytes(weights, hidden_size, min_tokens, max_tokens,
                                                       opts, target_hw::kChipProfile);
}

void hc_mix(const Tensor& normalized, const HcFinalMixWeights& weights, WorkspaceArena& workspace,
            Tensor& x_out, const ExecutionView& exec, HcMixOptions opts) {
    const auto v = common::validate_hc_mix(normalized, weights, x_out, nullptr);
    sm12x::residual::hc::launch_hc_mix(normalized, weights, workspace, x_out, nullptr, v,
                                       opts, target_hw::kChipProfile, exec);
}

std::size_t hc_combine_mix_workspace_capacity_bytes(const HcFinalMixWeights& weights,
                                                    std::int32_t hidden_size,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens, HcMixOptions opts) {
    return sm12x::residual::hc::hc_combine_mix_workspace_bytes(
        weights, hidden_size, min_tokens, max_tokens, opts, target_hw::kChipProfile);
}

void hc_combine_mix(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                    const Tensor& next_norm_weight, float epsilon, const HcFinalMixWeights& weights,
                    WorkspaceArena& workspace, Tensor& updated_residual, Tensor& x_out,
                    const ExecutionView& exec, HcMixOptions opts) {
    const auto v = common::validate_hc_combine_mix(residual, block_output, injection,
                                                   next_norm_weight, epsilon, weights,
                                                   updated_residual, x_out, nullptr);
    sm12x::residual::hc::launch_hc_combine_mix(residual, block_output, injection, next_norm_weight,
                                               epsilon, weights, workspace, updated_residual, x_out,
                                               nullptr, v, opts, target_hw::kChipProfile,
                                               exec);
}

void ngram_embedding_lookup(const Tensor& token_ids, const Tensor& valid_columns,
                            const PleTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleTableShard> shards,
                            Tensor& embedding, const ExecutionView& exec) {
    const auto v = common::validate_ple_lookup(token_ids, &valid_columns, nullptr, before, hash,
                                               eos, shards, embedding);
    sm12x::residual::ple::launch_ngram_embedding_lookup(
        token_ids, &valid_columns, nullptr, before, hash, eos, shards, embedding, v,
        target_hw::kChipProfile, cuda_stream_of(exec));
}

void ngram_embedding_lookup(const Tensor& token_ids, const RaggedBatchView& batch,
                            const PleTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleTableShard> shards,
                            Tensor& embedding, const ExecutionView& exec) {
    const auto v = common::validate_ple_lookup(token_ids, nullptr, &batch, before, hash, eos,
                                               shards, embedding);
    sm12x::residual::ple::launch_ngram_embedding_lookup(token_ids, nullptr, &batch, before, hash,
                                                        eos, shards, embedding, v,
                                                        target_hw::kChipProfile,
                                                        cuda_stream_of(exec));
}

void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const Tensor& valid_columns,
              PleConvRecordWindowView records, Tensor& gated_value, const ExecutionView& exec) {
    const auto v = common::validate_ple_gate(projected, residual, parameters, &valid_columns,
                                             nullptr, records.values, &records.offsets,
                                             gated_value);
    sm12x::residual::ple::launch_ple_gate(projected, residual, parameters, &valid_columns, nullptr,
                                          records.values, &records.offsets, gated_value, v,
                                          target_hw::kChipProfile, cuda_stream_of(exec));
}

void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const RaggedBatchView& batch,
              Tensor& record_values, Tensor& gated_value, const ExecutionView& exec) {
    const auto v = common::validate_ple_gate(projected, residual, parameters, nullptr, &batch,
                                             record_values, nullptr, gated_value);
    sm12x::residual::ple::launch_ple_gate(projected, residual, parameters, nullptr, &batch,
                                          record_values, nullptr, gated_value, v,
                                          target_hw::kChipProfile, cuda_stream_of(exec));
}

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const Tensor& valid_columns, const PleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated_residual,
                  const ExecutionView& exec, const PleConvNormOutput* norm) {
    const auto v = common::validate_ple_conv_add(residual, gated_value, kernel, &valid_columns,
                                                 nullptr, before, current.values, &current.offsets,
                                                 updated_residual, norm);
    sm12x::residual::ple::launch_ple_conv_add(residual, gated_value, kernel, &valid_columns,
                                              nullptr, before, current.values, &current.offsets,
                                              updated_residual, norm, v, target_hw::kChipProfile,
                                              cuda_stream_of(exec));
}

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const RaggedBatchView& batch, const PleConvStateView& before,
                  const Tensor& current_values, Tensor& updated_residual, const ExecutionView& exec,
                  const PleConvNormOutput* norm) {
    const auto v = common::validate_ple_conv_add(residual, gated_value, kernel, nullptr, &batch,
                                                 before, current_values, nullptr, updated_residual,
                                                 norm);
    sm12x::residual::ple::launch_ple_conv_add(residual, gated_value, kernel, nullptr, &batch,
                                              before, current_values, nullptr, updated_residual,
                                              norm, v, target_hw::kChipProfile,
                                              cuda_stream_of(exec));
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
                       Tensor& updated_residual, const PleConvNormOutput* norm,
                       WorkspaceArena& workspace, const ExecutionView& exec) {
    const auto v = common::validate_ple_gate_conv_add(projected, residual, parameters, kernel,
                                                      valid_columns, before, record_dest,
                                                      state_after, live_rows, updated_residual,
                                                      norm);
    sm12x::residual::ple::launch_ple_gate_conv_add(projected, residual, parameters, kernel,
                                                   valid_columns, before, record_dest, state_after,
                                                   live_rows, updated_residual, norm, workspace, v,
                                                   target_hw::kChipProfile, cuda_stream_of(exec));
}

void ple_state_extract(const PleConvStateView& before, const PleConvRecordReadView& records,
                       const Tensor& accepted_columns, const PleConvStateView& after,
                       const Tensor& live_rows, const ExecutionView& exec) {
    const auto v = common::validate_ple_state_extract(before, records.values,
                                                      &records.valid_columns, &accepted_columns,
                                                      nullptr, after, &live_rows);
    sm12x::residual::ple::launch_ple_state_extract(before, records.values, &accepted_columns,
                                                   nullptr, after, &live_rows, v,
                                                   cuda_stream_of(exec));
}

void ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                       const RaggedBatchView& batch, const PleConvStateView& after,
                       const ExecutionView& exec) {
    const auto v = common::validate_ple_state_extract(before, record_values, nullptr, nullptr,
                                                      &batch, after, nullptr);
    sm12x::residual::ple::launch_ple_state_extract(before, record_values, nullptr, &batch, after,
                                                   nullptr, v, cuda_stream_of(exec));
}

void ple_token_tail_extract(const Tensor& token_ids, const Tensor& accepted_columns,
                            const PleTokenTailView& before, std::int32_t eos,
                            const PleTokenTailView& after, const Tensor* live_rows,
                            const ExecutionView& exec) {
    const auto shape = common::validate_ple_token_tail_extract(
        token_ids, &accepted_columns, nullptr, before, after, live_rows);
    sm12x::residual::ple::launch_ple_token_tail_extract(
        token_ids, accepted_columns, before, eos, after, live_rows, shape, cuda_stream_of(exec));
}

void ple_token_tail_extract(const Tensor& token_ids, const RaggedBatchView& batch,
                            const PleTokenTailView& before, std::int32_t eos,
                            const PleTokenTailView& after, const ExecutionView& exec) {
    const auto shape = common::validate_ple_token_tail_extract(
        token_ids, nullptr, &batch, before, after, nullptr);
    sm12x::residual::ple::launch_ple_token_tail_extract(
        token_ids, batch.cu_seqlens, before, eos, after, nullptr, shape, cuda_stream_of(exec));
}

// ============================================================================
// Manifold-Constrained Hyper-Connections
// ============================================================================
namespace {
using MhcForm = common::mhc::Form;

std::size_t mhc_capacity(MhcForm form, MhcGeometry g, int first, int last, int sm) {
    return common::mhc::capacity(form, g, first, last,
                                 sm == 0 ? target_hw::kChipProfile.sm_count : sm,
                                 /*stage_packet=*/true);
}

void run_mhc(const common::mhc::Request& r, WorkspaceArena& workspace, const ExecutionView& exec) {
    auto scope = workspace.scope();
    const auto dispatch =
        common::mhc::validate(r, &workspace, exec.device_id(), /*stage_packet=*/true);
    sm12x::residual::mhc::launch(r.form, dispatch, exec);
    if (!r.out || !r.out->packet) return;
    const auto& o = dispatch.operands;
    const Tensor source(o.output, MemoryKind::Device, exec.device_id(), DType::BF16,
                        {o.geometry.hidden, o.columns});
    auto& packet = *r.out->packet;
    prepare_activation_packet(source, *r.out->packet_plan, packet, workspace, exec);
    // Never publish a view into the temporary arena, even for aliasable plans.
    if (!r.out->packet_plan->requires_bf16) packet.bf16_view = r.out->block_input;
}
} // namespace

std::size_t mhc_pre_workspace_capacity_bytes(MhcGeometry g, int first, int last, int sm) {
    return mhc_capacity(MhcForm::Pre, g, first, last, sm);
}

std::size_t mhc_expand_pre_workspace_capacity_bytes(MhcGeometry g, int first, int last, int sm) {
    return mhc_capacity(MhcForm::ExpandPre, g, first, last, sm);
}

std::size_t mhc_post_pre_workspace_capacity_bytes(MhcGeometry g, int first, int last, int sm) {
    return mhc_capacity(MhcForm::PostPre, g, first, last, sm);
}

std::size_t mhc_post_mean_norm_workspace_capacity_bytes(MhcGeometry g, int first, int last,
                                                        int sm) {
    return mhc_capacity(MhcForm::PostMeanNorm, g, first, last, sm);
}

void mhc_pre(const Tensor& x, const MhcPreWeights& w, const MhcParams& p, MhcPreOutputs& out,
             WorkspaceArena& workspace, const ExecutionView& exec,
             const Tensor* external_pre_mix) {
    run_mhc({.form             = MhcForm::Pre,
             .input            = x,
             .weights          = &w,
             .params           = &p,
             .out              = &out,
             .external_pre_mix = external_pre_mix},
            workspace, exec);
}

void mhc_post(const Tensor& x, const Tensor& block, const MhcCoefficients& c, Tensor& updated,
              const ExecutionView& exec, const Tensor* aux) {
    const common::mhc::Request r{.form    = MhcForm::Post,
                                 .input   = x,
                                 .block   = &block,
                                 .coeff   = &c,
                                 .updated = &updated,
                                 .aux     = aux};
    sm12x::residual::mhc::launch(r.form, common::mhc::validate(r, nullptr, exec.device_id()), exec);
}

void mhc_expand_pre(const Tensor& x, const MhcPreWeights& w, const MhcParams& p, Tensor& residual,
                    MhcPreOutputs& out, WorkspaceArena& workspace, const ExecutionView& exec,
                    const Tensor* external_pre_mix) {
    run_mhc({.form             = MhcForm::ExpandPre,
             .input            = x,
             .weights          = &w,
             .params           = &p,
             .updated          = &residual,
             .out              = &out,
             .external_pre_mix = external_pre_mix},
            workspace, exec);
}

void mhc_post_pre(const Tensor& x, const Tensor& block, const MhcCoefficients& c,
                  const MhcPreWeights& w, const MhcParams& p, Tensor& updated, MhcPreOutputs& out,
                  WorkspaceArena& workspace, const ExecutionView& exec,
                  const MhcPostPreOptions& options) {
    run_mhc({.form             = MhcForm::PostPre,
             .input            = x,
             .block            = &block,
             .coeff            = &c,
             .weights          = &w,
             .params           = &p,
             .updated          = &updated,
             .out              = &out,
             .tap              = options.mean_tap,
             .aux              = options.aux_block_output,
             .external_pre_mix = options.external_pre_mix},
            workspace, exec);
}

void mhc_post_mean_norm(const Tensor& x, const Tensor& block, const MhcCoefficients& c,
                        const Tensor& gamma, float epsilon, Tensor& hidden,
                        WorkspaceArena& workspace, const ExecutionView& exec,
                        const MhcPostMeanNormOptions& options) {
    run_mhc({.form                   = MhcForm::PostMeanNorm,
             .input                  = x,
             .block                  = &block,
             .coeff                  = &c,
             .gamma                  = &gamma,
             .epsilon                = epsilon,
             .hidden                 = &hidden,
             .aux                    = options.aux_block_output,
             .collapse_pre_mix       = options.collapse_pre_mix,
             .round_collapse_to_bf16 = options.round_collapse_to_bf16,
             .collapsed_pre_norm_out = options.collapsed_pre_norm_out},
            workspace, exec);
}

} // namespace ninfer::ops

#include "shared/sm12x/residual/engram/launch.h"

namespace ninfer::ops {

void engram_mxfp8_dequant(const Tensor& packed_rows, std::int32_t num_hash_cols,
                          std::int32_t row_dim, Tensor& out_bf16, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("engram_mxfp8_dequant: invalid ExecutionView"); }
    const auto shape = common::validate_engram_mxfp8_dequant(
        packed_rows, num_hash_cols, row_dim, out_bf16, exec.device_id());
    sm12x::residual::engram::launch_dequant(packed_rows, out_bf16, shape, cuda_stream_of(exec));
}

void engram_gated_residual(const Tensor& key, const Tensor& value, const Tensor& qk_weight,
                           const Tensor& residual, const Tensor& active_mask,
                           EngramGateParams params, Tensor& out, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("engram_gated_residual: invalid ExecutionView");
    }
    const auto shape = common::validate_engram_gated_residual(
        key, value, qk_weight, residual, active_mask, params, out, exec.device_id());
    sm12x::residual::engram::launch_gated_residual(
        key, value, qk_weight, residual, active_mask, params, out, shape, cuda_stream_of(exec));
}

} // namespace ninfer::ops
