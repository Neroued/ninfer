#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "common/linear_attention/operands.h"
#include "common/linear_attention/planner.h"
#include "shared/sm12x/linear_attention/causal_conv/launch.h"
#include "shared/sm12x/linear_attention/gdn/launch.h"
#include "shared/sm12x/linear_attention/kda/launch.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace sm12x_la = ninfer::ops::sm12x::linear_attn;

void require_sm12x_head_dim_128(LinearAttentionGeometry g, const char* op_name) {
    if (g.key_dim != common::kLinearHeadDim || g.value_dim != common::kLinearHeadDim) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": SM12x linear attention requires key_dim == value_dim == 128");
    }
}

sm12x_la::CausalConvOutputDesc make_conv_out_desc(const Tensor& out) {
    return {out.data, nullptr, nullptr, static_cast<std::int32_t>(out.ne[0]), 0, 0, false};
}

sm12x_la::CausalConvOutputDesc make_conv_out_desc(const CausalConvSplitOutputs& outs) {
    return {outs.out0.data,
            outs.out1.data,
            outs.out2.data,
            static_cast<std::int32_t>(outs.out0.ne[0]),
            static_cast<std::int32_t>(outs.out1.ne[0]),
            static_cast<std::int32_t>(outs.out2.ne[0]),
            true};
}

std::size_t query_workspace_bytes(LinearReplayKind kind, LinearAttentionGeometry geometry,
                                  std::int32_t min_tokens, std::int32_t max_tokens,
                                  std::int32_t min_seqs, std::int32_t max_seqs, bool is_ragged,
                                  DType state_dtype, const char* op_name) {
    common::check_linear_geometry(geometry, op_name);
    require_sm12x_head_dim_128(geometry, op_name);
    if (!common::is_supported_linear_state_dtype(state_dtype)) {
        throw std::invalid_argument(std::string(op_name) + ": state_dtype must be FP32 or BF16");
    }
    if (min_tokens < 0 || max_tokens < min_tokens) {
        throw std::invalid_argument(std::string(op_name) + ": invalid [min_tokens, max_tokens]");
    }
    if (is_ragged && (min_seqs < 0 || max_seqs < min_seqs)) {
        throw std::invalid_argument(std::string(op_name) + ": invalid [min_seqs, max_seqs]");
    }
    if (max_tokens == 0 || (is_ragged && max_seqs == 0)) { return 0; }
    const auto& pol = (kind == LinearReplayKind::Gdn) ? target_linear_attention::kPolicy.gdn_chunk
                                                      : target_linear_attention::kPolicy.kda_chunk;
    return common::plan_linear_chunk_workspace(kind, geometry, max_tokens, is_ragged ? max_seqs : 1,
                                               is_ragged, state_dtype, pol)
        .total_bytes;
}

void split_combined_ab_weight(const Tensor& ab_weight, std::int32_t hv, std::int32_t hidden_dim,
                              Tensor& a_out, Tensor& b_out, const char* op_name) {
    if (ab_weight.dtype != DType::BF16 || !ab_weight.is_contiguous() || ab_weight.data == nullptr) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": ab_weight must be non-null contiguous BF16");
    }
    if (ab_weight.ne[0] != hidden_dim || ab_weight.ne[1] != static_cast<std::int64_t>(hv) * 2 ||
        ab_weight.ne[2] != 1 || ab_weight.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": ab_weight shape must be [hidden_dim, 2 * value_heads]");
    }
    a_out = ab_weight.slice(1, 0, hv);
    b_out = ab_weight.slice(1, hv, hv);
}

} // namespace

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                        Tensor& state_out, Tensor& out, const ExecutionView& exec,
                        CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_direct(
        x, weight, state_in, state_out, &out, nullptr, opts, exec.device_id(),
        "causal_conv1d_silu");
    sm12x_la::launch_causal_conv_direct(x.data, weight.data, state_in.data, state_out.data,
                                        make_conv_out_desc(out), v, target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                        Tensor& state_out, const CausalConvSplitOutputs& outputs,
                        const ExecutionView& exec, CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_direct(
        x, weight, state_in, state_out, nullptr, &outputs, opts, exec.device_id(),
        "causal_conv1d_silu(split)");
    sm12x_la::launch_causal_conv_direct(x.data, weight.data, state_in.data, state_out.data,
                                        make_conv_out_desc(outputs), v, target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                        const Tensor& valid_columns, Tensor& out, const ExecutionView& exec,
                        CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_batched(
        x, weight, state, valid_columns, nullptr, &out, nullptr, opts, exec.device_id(),
        "causal_conv1d_silu(batched)");
    sm12x_la::launch_causal_conv_batched(
        x.data, weight.data, state.state.arena_base.data,
        static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data),
        static_cast<const std::int32_t*>(valid_columns.data), nullptr, make_conv_out_desc(out), v,
        cuda_stream_of(exec));
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                        const Tensor& valid_columns, const CausalConvSplitOutputs& outputs,
                        const ExecutionView& exec, CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_batched(
        x, weight, state, valid_columns, nullptr, nullptr, &outputs, opts, exec.device_id(),
        "causal_conv1d_silu(batched,split)");
    sm12x_la::launch_causal_conv_batched(
        x.data, weight.data, state.state.arena_base.data,
        static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data),
        static_cast<const std::int32_t*>(valid_columns.data), nullptr, make_conv_out_desc(outputs),
        v, cuda_stream_of(exec));
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const RaggedBatchView& batch,
                        const LinearStateView& state, Tensor& out, const ExecutionView& exec,
                        CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_ragged(
        x, weight, batch, state, &out, nullptr, opts, exec.device_id(),
        "causal_conv1d_silu(ragged)");
    sm12x_la::launch_causal_conv_ragged(
        x.data, weight.data, static_cast<const std::int32_t*>(batch.cu_seqlens.data),
        state.state.arena_base.data, static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data), make_conv_out_desc(out), v,
        target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const RaggedBatchView& batch,
                        const LinearStateView& state, const CausalConvSplitOutputs& outputs,
                        const ExecutionView& exec, CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_ragged(
        x, weight, batch, state, nullptr, &outputs, opts, exec.device_id(),
        "causal_conv1d_silu(ragged,split)");
    sm12x_la::launch_causal_conv_ragged(
        x.data, weight.data, static_cast<const std::int32_t*>(batch.cu_seqlens.data),
        state.state.arena_base.data, static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data), make_conv_out_desc(outputs),
        v, target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void causal_conv1d_silu_record(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                               const Tensor& valid_columns, Tensor& conv_record, Tensor& out,
                               const ExecutionView& exec, CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_batched(
        x, weight, state, valid_columns, &conv_record, &out, nullptr, opts, exec.device_id(),
        "causal_conv1d_silu_record");
    sm12x_la::launch_causal_conv_batched(
        x.data, weight.data, state.state.arena_base.data,
        static_cast<const std::int64_t*>(state.state.src_offsets.data), nullptr,
        static_cast<const std::int32_t*>(valid_columns.data), conv_record.data,
        make_conv_out_desc(out), v, cuda_stream_of(exec));
}

void causal_conv1d_silu_record(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                               const Tensor& valid_columns, Tensor& conv_record,
                               const CausalConvSplitOutputs& outputs, const ExecutionView& exec,
                               CausalConvOptions opts) {
    const auto v = common::validate_causal_conv_batched(
        x, weight, state, valid_columns, &conv_record, nullptr, &outputs, opts, exec.device_id(),
        "causal_conv1d_silu_record(split)");
    sm12x_la::launch_causal_conv_batched(
        x.data, weight.data, state.state.arena_base.data,
        static_cast<const std::int64_t*>(state.state.src_offsets.data), nullptr,
        static_cast<const std::int32_t*>(valid_columns.data), conv_record.data,
        make_conv_out_desc(outputs), v, cuda_stream_of(exec));
}

std::size_t gdn_workspace_capacity_bytes(LinearAttentionGeometry geometry, std::int32_t min_tokens,
                                         std::int32_t max_tokens, DType state_dtype,
                                         std::int32_t /*sm_count*/) {
    return query_workspace_bytes(LinearReplayKind::Gdn, geometry, min_tokens, max_tokens, 1, 1,
                                 false, state_dtype, "gdn_workspace_capacity_bytes");
}

std::size_t gdn_ragged_workspace_capacity_bytes(LinearAttentionGeometry geometry,
                                                std::int32_t min_tokens, std::int32_t max_tokens,
                                                std::int32_t min_seqs, std::int32_t max_seqs,
                                                DType state_dtype, std::int32_t /*sm_count*/) {
    return query_workspace_bytes(LinearReplayKind::Gdn, geometry, min_tokens, max_tokens, min_seqs,
                                 max_seqs, true, state_dtype,
                                 "gdn_ragged_workspace_capacity_bytes");
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, LinearAttentionGeometry geometry, const Tensor& state_in,
                     Tensor& state_out, WorkspaceArena& workspace, Tensor& out,
                     const ExecutionView& exec, GdnOptions opts) {
    const auto val = common::validate_gdn_direct(q, k, v, g, beta, geometry, state_in, state_out,
                                                 out, opts, exec.device_id(), "gated_delta_net");
    require_sm12x_head_dim_128(val.geometry, "gated_delta_net");

    const sm12x_la::GdnKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        val.has_state_in ? state_in.data : nullptr,
        state_out.data,
        nullptr,
        nullptr,
        nullptr,
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        1,
        val.scale,
        val.normalize_qk,
    };

    const auto& pol = target_linear_attention::kPolicy;
    const auto ws_plan = common::plan_linear_chunk_workspace(
        LinearReplayKind::Gdn, val.geometry, val.width, 1, false, val.state_dtype, pol.gdn_chunk);
    if (!ws_plan.needs_chunked) {
        sm12x_la::launch_gdn_recurrent_direct(kargs, pol, cuda_stream_of(exec));
        return;
    }
    const auto scratch = workspace.alloc_bytes(ws_plan.total_bytes, 256);
    sm12x_la::launch_gdn_chunked_single(kargs, ws_plan, scratch, pol, cuda_stream_of(exec));
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const Tensor& valid_columns,
                     LinearAttentionGeometry geometry, const LinearStateView& state,
                     WorkspaceArena& /*workspace*/, Tensor& out, const ExecutionView& exec,
                     GdnOptions opts) {
    const auto val = common::validate_gdn_batched(q, k, v, g, beta, valid_columns, geometry, state,
                                                  nullptr, out, opts, exec.device_id(),
                                                  "gated_delta_net(batched)");
    require_sm12x_head_dim_128(val.geometry, "gated_delta_net(batched)");

    auto* arena_field = state.state.arena_base.data + val.state_field_offset;
    const sm12x_la::GdnKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        arena_field,
        arena_field,
        static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        val.batch,
        val.scale,
        val.normalize_qk,
    };
    sm12x_la::launch_gdn_recurrent_batched(kargs, target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const RaggedBatchView& batch,
                     LinearAttentionGeometry geometry, const LinearStateView& state,
                     WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                     GdnOptions opts) {
    const auto val = common::validate_gdn_ragged(q, k, v, g, beta, batch, geometry, state, out,
                                                 opts, exec.device_id(), "gated_delta_net(ragged)");
    require_sm12x_head_dim_128(val.geometry, "gated_delta_net(ragged)");

    auto* arena_field = state.state.arena_base.data + val.state_field_offset;
    const sm12x_la::GdnKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        arena_field,
        arena_field,
        static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data),
        nullptr,
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        val.batch,
        val.scale,
        val.normalize_qk,
    };
    const auto* cu  = static_cast<const std::int32_t*>(batch.cu_seqlens.data);
    const auto& pol = target_linear_attention::kPolicy;
    const auto ws_plan = common::plan_linear_chunk_workspace(
        LinearReplayKind::Gdn, val.geometry, val.width, val.batch, true, val.state_dtype,
        pol.gdn_chunk);
    if (!ws_plan.needs_chunked) {
        sm12x_la::launch_gdn_recurrent_ragged_short(kargs, cu, nullptr, nullptr, val.batch, pol,
                                                    cuda_stream_of(exec));
        return;
    }
    const auto scratch = workspace.alloc_bytes(ws_plan.total_bytes, 256);
    sm12x_la::launch_gdn_chunked_ragged(kargs, cu, ws_plan, scratch, pol, cuda_stream_of(exec));
}

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, const Tensor& valid_columns,
                                   LinearAttentionGeometry geometry,
                                   const LinearStateView& initial_state,
                                   LinearRecurrenceRecordView records, Tensor& out,
                                   const ExecutionView& exec, GdnOptions opts) {
    const auto val = common::validate_gdn_batched(q, k, v, g, beta, valid_columns, geometry,
                                                  initial_state, &records, out, opts,
                                                  exec.device_id(),
                                                  "gated_delta_net_replay_record");
    require_sm12x_head_dim_128(val.geometry, "gated_delta_net_replay_record");

    const auto planes = common::LinearReplayRecordAccess::planes(records);
    const auto* arena_field = initial_state.state.arena_base.data + val.state_field_offset;
    const sm12x_la::GdnKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        arena_field,
        nullptr,
        static_cast<const std::int64_t*>(initial_state.state.src_offsets.data),
        nullptr,
        static_cast<const std::int32_t*>(valid_columns.data),
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        val.batch,
        val.scale,
        val.normalize_qk,
    };
    sm12x_la::launch_gdn_replay_record(kargs, planes.key.data,
                                       static_cast<float*>(planes.delta.data),
                                       static_cast<float*>(planes.alpha.data),
                                       target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void gated_delta_net_replay_fold(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 const Tensor& commit_columns, const ExecutionView& exec,
                                 std::int32_t record_row_begin) {
    const auto v = common::validate_replay_fold_device(
        LinearReplayKind::Gdn, records, states, commit_columns, record_row_begin, exec.device_id(),
        "gated_delta_net_replay_fold");
    require_sm12x_head_dim_128(v.geometry, "gated_delta_net_replay_fold");
    sm12x_la::launch_gdn_replay_fold_device(records, states,
                                            static_cast<const std::int32_t*>(commit_columns.data),
                                            v, target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void gated_delta_net_replay_fold(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const ExecutionView& exec, std::int32_t record_row_begin) {
    const auto v = common::validate_replay_fold_host(
        LinearReplayKind::Gdn, records, states, rows, record_row_begin, exec.device_id(),
        "gated_delta_net_replay_fold(host)");
    require_sm12x_head_dim_128(v.geometry, "gated_delta_net_replay_fold(host)");
    sm12x_la::launch_gdn_replay_fold_host(records, states, rows, v,
                                          target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void gdn_control(const Tensor& a, const Tensor& b, const Tensor& a_log, const Tensor& dt_bias,
                 GdnControlOutputs out, const ExecutionView& exec) {
    const std::int32_t tokens =
        common::validate_gdn_control(a, b, a_log, dt_bias, out, exec.device_id(), "gdn_control");
    sm12x_la::launch_gdn_control(a.data, b.data, static_cast<const float*>(a_log.data),
                                 static_cast<const float*>(dt_bias.data),
                                 static_cast<float*>(out.g.data),
                                 static_cast<float*>(out.beta.data),
                                 static_cast<std::int32_t>(a.ne[0]), tokens, cuda_stream_of(exec));
}

std::size_t gdn_control_proj_workspace_capacity_bytes(std::int32_t value_heads,
                                                      std::int32_t hidden_dim,
                                                      std::int32_t min_tokens,
                                                      std::int32_t max_tokens) {
    if (value_heads <= 0 || hidden_dim <= 0 || min_tokens < 0 || max_tokens < min_tokens) {
        throw std::invalid_argument(
            "gdn_control_proj_workspace_capacity_bytes: invalid dimensions or token range");
    }
    return 0;
}

void gdn_control_proj(const Tensor& x, const Tensor& a_weight, const Tensor& b_weight,
                      const Tensor& a_log, const Tensor& dt_bias, GdnControlOutputs out,
                      WorkspaceArena& /*workspace*/, const ExecutionView& exec,
                      GdnControlProjOptions opts) {
    const auto v = common::validate_gdn_control_proj(x, nullptr, 0.0F, a_weight, b_weight, a_log,
                                                     dt_bias, nullptr, out, true, exec.device_id(),
                                                     "gdn_control_proj");
    sm12x_la::launch_gdn_control_proj(x.data, nullptr, a_weight.data, b_weight.data,
                                      static_cast<const float*>(a_log.data),
                                      static_cast<const float*>(dt_bias.data), nullptr,
                                      static_cast<float*>(out.g.data),
                                      static_cast<float*>(out.beta.data), v,
                                      target_linear_attention::kPolicy, exec.device_id(), cuda_stream_of(exec),
                                      nullptr, nullptr, opts.pdl_dependent);
}

void gdn_control_proj(const Tensor& x, const Tensor& ab_weight, const Tensor& a_log,
                      const Tensor& dt_bias, GdnControlOutputs out, WorkspaceArena& workspace,
                      const ExecutionView& exec, GdnControlProjOptions opts) {
    Tensor a_w, b_w;
    split_combined_ab_weight(ab_weight, static_cast<std::int32_t>(a_log.ne[0]),
                             static_cast<std::int32_t>(x.ne[0]), a_w, b_w,
                             "gdn_control_proj(combined)");
    gdn_control_proj(x, a_w, b_w, a_log, dt_bias, out, workspace, exec, opts);
}

void gdn_norm_control_proj(const Tensor& x, const Tensor& norm_weight, float epsilon,
                           const Tensor& a_weight, const Tensor& b_weight, const Tensor& a_log,
                           const Tensor& dt_bias, Tensor& normalized_out,
                           GdnControlOutputs control_out, WorkspaceArena& /*workspace*/,
                           const ExecutionView& exec, bool unit_offset, const Tensor* residual,
                           Tensor* residual_out) {
    const auto v = common::validate_gdn_control_proj(x, &norm_weight, epsilon, a_weight, b_weight,
                                                     a_log, dt_bias, &normalized_out, control_out,
                                                     unit_offset, exec.device_id(),
                                                     "gdn_norm_control_proj", residual,
                                                     residual_out);
    sm12x_la::launch_gdn_control_proj(x.data, norm_weight.data, a_weight.data, b_weight.data,
                                      static_cast<const float*>(a_log.data),
                                      static_cast<const float*>(dt_bias.data), normalized_out.data,
                                      static_cast<float*>(control_out.g.data),
                                      static_cast<float*>(control_out.beta.data), v,
                                      target_linear_attention::kPolicy, exec.device_id(), cuda_stream_of(exec),
                                      residual ? residual->data : nullptr,
                                      residual_out ? residual_out->data : nullptr);
}

void gdn_norm_control_proj(const Tensor& x, const Tensor& norm_weight, float epsilon,
                           const Tensor& ab_weight, const Tensor& a_log, const Tensor& dt_bias,
                           Tensor& normalized_out, GdnControlOutputs control_out,
                           WorkspaceArena& workspace, const ExecutionView& exec, bool unit_offset,
                           const Tensor* residual, Tensor* residual_out) {
    Tensor a_w, b_w;
    split_combined_ab_weight(ab_weight, static_cast<std::int32_t>(a_log.ne[0]),
                             static_cast<std::int32_t>(x.ne[0]), a_w, b_w,
                             "gdn_norm_control_proj(combined)");
    gdn_norm_control_proj(x, norm_weight, epsilon, a_w, b_w, a_log, dt_bias, normalized_out,
                          control_out, workspace, exec, unit_offset, residual, residual_out);
}

std::size_t kda_workspace_capacity_bytes(LinearAttentionGeometry geometry, std::int32_t min_tokens,
                                         std::int32_t max_tokens, DType state_dtype,
                                         std::int32_t /*sm_count*/) {
    return query_workspace_bytes(LinearReplayKind::Kda, geometry, min_tokens, max_tokens, 1, 1,
                                 false, state_dtype, "kda_workspace_capacity_bytes");
}

std::size_t kda_ragged_workspace_capacity_bytes(LinearAttentionGeometry geometry,
                                                std::int32_t min_tokens, std::int32_t max_tokens,
                                                std::int32_t min_seqs, std::int32_t max_seqs,
                                                DType state_dtype, std::int32_t /*sm_count*/) {
    return query_workspace_bytes(LinearReplayKind::Kda, geometry, min_tokens, max_tokens, min_seqs,
                                 max_seqs, true, state_dtype,
                                 "kda_ragged_workspace_capacity_bytes");
}

void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                          LinearAttentionGeometry geometry, const Tensor& state_in,
                          Tensor& state_out, WorkspaceArena& workspace, Tensor& out,
                          const ExecutionView& exec, KdaOptions opts) {
    const auto val = common::validate_kda_direct(q, k, v, g, beta, a_log, dt_bias, geometry,
                                                 state_in, state_out, out, opts, exec.device_id(),
                                                 "kimi_delta_attention");
    require_sm12x_head_dim_128(val.geometry, "kimi_delta_attention");

    const sm12x_la::KdaKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        g.data,
        beta.data,
        static_cast<const float*>(a_log.data),
        static_cast<const float*>(dt_bias.data),
        val.has_state_in ? state_in.data : nullptr,
        state_out.data,
        nullptr,
        nullptr,
        nullptr,
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        1,
        val.lower_bound,
        val.scale,
        val.normalize_qk,
    };

    const auto& pol = target_linear_attention::kPolicy;
    const auto ws_plan = common::plan_linear_chunk_workspace(
        LinearReplayKind::Kda, val.geometry, val.width, 1, false, val.state_dtype, pol.kda_chunk);
    if (!ws_plan.needs_chunked) {
        sm12x_la::launch_kda_recurrent_direct(kargs, pol, cuda_stream_of(exec));
        return;
    }
    const auto scratch = workspace.alloc_bytes(ws_plan.total_bytes, 256);
    sm12x_la::launch_kda_chunked_single(kargs, ws_plan, scratch, pol, cuda_stream_of(exec));
}

void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                          const Tensor& valid_columns, LinearAttentionGeometry geometry,
                          const LinearStateView& state, WorkspaceArena& /*workspace*/, Tensor& out,
                          const ExecutionView& exec, KdaOptions opts) {
    const auto val = common::validate_kda_batched(q, k, v, g, beta, a_log, dt_bias, valid_columns,
                                                  geometry, state, nullptr, out, opts,
                                                  exec.device_id(),
                                                  "kimi_delta_attention(batched)");
    require_sm12x_head_dim_128(val.geometry, "kimi_delta_attention(batched)");

    auto* arena_field = state.state.arena_base.data + val.state_field_offset;
    const sm12x_la::KdaKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        g.data,
        beta.data,
        static_cast<const float*>(a_log.data),
        static_cast<const float*>(dt_bias.data),
        arena_field,
        arena_field,
        static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        val.batch,
        val.lower_bound,
        val.scale,
        val.normalize_qk,
    };
    sm12x_la::launch_kda_recurrent_batched(kargs, target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                          const RaggedBatchView& batch, LinearAttentionGeometry geometry,
                          const LinearStateView& state, WorkspaceArena& workspace, Tensor& out,
                          const ExecutionView& exec, KdaOptions opts) {
    const auto val = common::validate_kda_ragged(q, k, v, g, beta, a_log, dt_bias, batch, geometry,
                                                 state, out, opts, exec.device_id(),
                                                 "kimi_delta_attention(ragged)");
    require_sm12x_head_dim_128(val.geometry, "kimi_delta_attention(ragged)");

    auto* arena_field = state.state.arena_base.data + val.state_field_offset;
    const sm12x_la::KdaKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        g.data,
        beta.data,
        static_cast<const float*>(a_log.data),
        static_cast<const float*>(dt_bias.data),
        arena_field,
        arena_field,
        static_cast<const std::int64_t*>(state.state.src_offsets.data),
        static_cast<const std::int64_t*>(state.state.dst_offsets.data),
        nullptr,
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        val.batch,
        val.lower_bound,
        val.scale,
        val.normalize_qk,
    };
    const auto* cu  = static_cast<const std::int32_t*>(batch.cu_seqlens.data);
    const auto& pol = target_linear_attention::kPolicy;
    const auto ws_plan = common::plan_linear_chunk_workspace(
        LinearReplayKind::Kda, val.geometry, val.width, val.batch, true, val.state_dtype,
        pol.kda_chunk);
    if (!ws_plan.needs_chunked) {
        sm12x_la::launch_kda_recurrent_ragged_short(kargs, cu, nullptr, nullptr, val.batch, pol,
                                                    cuda_stream_of(exec));
        return;
    }
    const auto scratch = workspace.alloc_bytes(ws_plan.total_bytes, 256);
    sm12x_la::launch_kda_chunked_ragged(kargs, cu, ws_plan, scratch, pol, cuda_stream_of(exec));
}

void kimi_delta_attention_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                        const Tensor& g, const Tensor& beta, const Tensor& a_log,
                                        const Tensor& dt_bias, const Tensor& valid_columns,
                                        LinearAttentionGeometry geometry,
                                        const LinearStateView& initial_state,
                                        LinearRecurrenceRecordView records, Tensor& out,
                                        const ExecutionView& exec, KdaOptions opts) {
    const auto val = common::validate_kda_batched(q, k, v, g, beta, a_log, dt_bias, valid_columns,
                                                  geometry, initial_state, &records, out, opts,
                                                  exec.device_id(),
                                                  "kimi_delta_attention_replay_record");
    require_sm12x_head_dim_128(val.geometry, "kimi_delta_attention_replay_record");

    const auto planes = common::LinearReplayRecordAccess::planes(records);
    const auto* arena_field = initial_state.state.arena_base.data + val.state_field_offset;
    const sm12x_la::KdaKernelArgs kargs{
        q.data,
        k.data,
        v.data,
        g.data,
        beta.data,
        static_cast<const float*>(a_log.data),
        static_cast<const float*>(dt_bias.data),
        arena_field,
        nullptr,
        static_cast<const std::int64_t*>(initial_state.state.src_offsets.data),
        nullptr,
        static_cast<const std::int32_t*>(valid_columns.data),
        out.data,
        val.state_dtype,
        val.geometry.qk_heads,
        val.geometry.value_heads,
        val.width,
        val.batch,
        val.lower_bound,
        val.scale,
        val.normalize_qk,
    };
    sm12x_la::launch_kda_replay_record(kargs, planes.key.data,
                                       static_cast<float*>(planes.delta.data),
                                       static_cast<float*>(planes.alpha.data),
                                       target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void kimi_delta_attention_replay_fold(const LinearReplayRecordView& records,
                                      const LinearStateAllLayersView& states,
                                      const Tensor& commit_columns, const ExecutionView& exec,
                                      std::int32_t record_row_begin) {
    const auto v = common::validate_replay_fold_device(
        LinearReplayKind::Kda, records, states, commit_columns, record_row_begin, exec.device_id(),
        "kimi_delta_attention_replay_fold");
    require_sm12x_head_dim_128(v.geometry, "kimi_delta_attention_replay_fold");
    sm12x_la::launch_kda_replay_fold_device(records, states,
                                            static_cast<const std::int32_t*>(commit_columns.data),
                                            v, target_linear_attention::kPolicy, cuda_stream_of(exec));
}

void kimi_delta_attention_replay_fold(const LinearReplayRecordView& records,
                                      const LinearStateAllLayersView& states,
                                      std::span<const LinearReplayFoldRow> rows,
                                      const ExecutionView& exec, std::int32_t record_row_begin) {
    const auto v = common::validate_replay_fold_host(
        LinearReplayKind::Kda, records, states, rows, record_row_begin, exec.device_id(),
        "kimi_delta_attention_replay_fold(host)");
    require_sm12x_head_dim_128(v.geometry, "kimi_delta_attention_replay_fold(host)");
    sm12x_la::launch_kda_replay_fold_host(records, states, rows, v,
                                          target_linear_attention::kPolicy, cuda_stream_of(exec));
}

} // namespace ninfer::ops
