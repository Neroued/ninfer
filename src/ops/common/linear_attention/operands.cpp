#include "ops/common/linear_attention/operands.h"
#include "ops/common/base/operands.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {

namespace {

void check_shape_eq(const Tensor& t, std::initializer_list<std::int32_t> expected,
                    const char* name, const char* op_name) {
    std::int32_t exp[4] = {1, 1, 1, 1};
    int idx             = 0;
    for (std::int32_t v : expected) {
        if (idx < 4) { exp[idx++] = v; }
    }
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] != exp[d]) {
            throw std::invalid_argument(std::string(op_name) + ": " + name + " shape mismatch");
        }
    }
}

void check_aligned(const Tensor& t, std::size_t align, const char* name, const char* op_name) {
    if (t.data != nullptr && !is_aligned_ptr(t.data, align)) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " misaligned");
    }
}

void check_valid_columns(const Tensor& valid_columns, std::int32_t batch, std::int32_t exec_device,
                         const char* op_name) {
    if (valid_columns.data == nullptr) { return; }
    check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", exec_device, op_name, false);
    check_shape_eq(valid_columns, {batch, 1, 1, 1}, "valid_columns", op_name);
    check_aligned(valid_columns, 4, "valid_columns", op_name);
}

void check_disjoint_list(const Tensor& target, const char* target_name,
                         std::initializer_list<const Tensor*> others, const char* op_name) {
    for (const Tensor* other : others) {
        if (other != nullptr && other->data != nullptr) {
            check_disjoint(target, *other, target_name, op_name);
        }
    }
}

void validate_causal_conv_options(const CausalConvOptions& opts, const char* op_name) {
    if (opts.width != kCausalConvWidth) {
        throw std::invalid_argument(std::string(op_name) + ": only causal conv width 4 is supported");
    }
}

void validate_causal_conv_weight(const Tensor& weight, std::int32_t channels, std::int32_t width,
                                 bool& weight_is_fp32, std::int32_t exec_device,
                                 const char* op_name) {
    check_device_tensor(weight, "weight", exec_device, op_name, false);
    if (!weight.is_contiguous()) {
        throw std::invalid_argument(std::string(op_name) + ": weight must be contiguous");
    }
    if (weight.dtype == DType::BF16) {
        weight_is_fp32 = false;
    } else if (weight.dtype == DType::FP32) {
        weight_is_fp32 = true;
    } else {
        throw std::invalid_argument(std::string(op_name) + ": weight must be BF16 or FP32");
    }
    check_shape_eq(weight, {channels, width, 1, 1}, "weight", op_name);
    check_aligned(weight, weight_is_fp32 ? 4U : 2U, "weight", op_name);
}

void validate_causal_conv_outputs(std::int32_t channels, std::int32_t dim1, std::int32_t dim2,
                                  const Tensor* out_single, const CausalConvSplitOutputs* out_split,
                                  ValidatedCausalConv& res, std::int32_t exec_device,
                                  const char* op_name) {
    if ((out_single == nullptr) == (out_split == nullptr)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": must provide either single or split outputs");
    }
    if (out_single != nullptr) {
        res.is_split = false;
        check_contiguous_dtype(*out_single, DType::BF16, "out", exec_device, op_name, false);
        check_shape_eq(*out_single, {channels, dim1, dim2, 1}, "out", op_name);
        check_aligned(*out_single, 2, "out", op_name);
        return;
    }
    res.is_split = true;
    const Tensor* outs[3] = {&out_split->out0, &out_split->out1, &out_split->out2};
    std::int64_t sum_c    = 0;
    for (int i = 0; i < 3; ++i) {
        check_contiguous_dtype(*outs[i], DType::BF16, "split_out", exec_device, op_name, false);
        if (outs[i]->ne[0] <= 0 || outs[i]->ne[1] != dim1 || outs[i]->ne[2] != dim2 ||
            outs[i]->ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": invalid split output shape");
        }
        check_aligned(*outs[i], 2, "split_out", op_name);
        res.split[i] = outs[i]->ne[0];
        sum_c += outs[i]->ne[0];
    }
    if (sum_c != channels) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": split output channels do not sum to input channels");
    }
    check_disjoint(out_split->out0, out_split->out1, "out0/out1", op_name);
    check_disjoint(out_split->out0, out_split->out2, "out0/out2", op_name);
    check_disjoint(out_split->out1, out_split->out2, "out1/out2", op_name);
}

void validate_replay_record_planes(LinearReplayKind expected_kind, bool expected_normalize_qk,
                                   const LinearRecurrenceRecordView& record,
                                   LinearAttentionGeometry geom, std::int32_t width,
                                   std::int32_t batch, std::int32_t exec_device,
                                   const char* op_name) {
    if (record.kind() != expected_kind) {
        throw std::invalid_argument(std::string(op_name) + ": replay record kind mismatch");
    }
    if (record.normalize_qk() != expected_normalize_qk) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": replay record normalize_qk mismatch with options");
    }
    const auto planes = LinearReplayRecordAccess::planes(record);
    check_contiguous_dtype(planes.key, DType::BF16, "record.key", exec_device, op_name, false);
    check_contiguous_dtype(planes.delta, DType::FP32, "record.delta", exec_device, op_name, false);
    check_contiguous_dtype(planes.alpha, DType::FP32, "record.alpha", exec_device, op_name, false);
    check_shape_eq(planes.key, {geom.key_dim, geom.qk_heads, width, batch}, "record.key", op_name);
    check_shape_eq(planes.delta, {geom.value_dim, geom.value_heads, width, batch}, "record.delta",
                   op_name);
    if (expected_kind == LinearReplayKind::Gdn) {
        check_shape_eq(planes.alpha, {geom.value_heads, width, batch, 1}, "record.alpha", op_name);
    } else {
        check_shape_eq(planes.alpha, {geom.key_dim, geom.value_heads, width, batch}, "record.alpha",
                       op_name);
    }
    check_aligned(planes.key, 16, "record.key", op_name);
    check_aligned(planes.delta, 16, "record.delta", op_name);
    check_aligned(planes.alpha, expected_kind == LinearReplayKind::Gdn ? 4U : 16U, "record.alpha",
                  op_name);
    check_disjoint(planes.key, planes.delta, "record.key/delta", op_name);
    check_disjoint(planes.key, planes.alpha, "record.key/alpha", op_name);
    check_disjoint(planes.delta, planes.alpha, "record.delta/alpha", op_name);
}

void validate_all_layers_state_fields(const LinearReplayRecordView& records,
                                      const LinearStateAllLayersView& states,
                                      std::int32_t active_rows, std::int32_t record_row_begin,
                                      bool check_device_offsets, std::int32_t exec_device,
                                      ValidatedReplayFold& res, const char* op_name) {
    const auto& spec = records.spec;
    if (spec.layers <= 0 || spec.record_capacity <= 0 || spec.width <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": invalid replay record spec");
    }
    check_linear_geometry(spec.geometry, op_name);
    if (active_rows <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": active_rows must be positive");
    }
    if (record_row_begin < 0 || record_row_begin + active_rows > spec.record_capacity) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": [record_row_begin, record_row_begin + active_rows) out of "
                                    "record_capacity");
    }
    const auto& rec_field = states.recurrent_field;
    if (!is_supported_linear_state_dtype(rec_field.dtype)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": recurrent state dtype must be FP32 or BF16");
    }
    const std::size_t expected_rec_bytes =
        static_cast<std::size_t>(spec.geometry.key_dim) *
        static_cast<std::size_t>(spec.geometry.value_dim) *
        static_cast<std::size_t>(spec.geometry.value_heads) * dtype_size(rec_field.dtype);
    if (rec_field.layers < static_cast<std::uint32_t>(spec.layers) ||
        rec_field.per_layer_bytes < expected_rec_bytes ||
        (rec_field.offset_bytes & 15U) != 0U || (rec_field.layer_stride_bytes & 15U) != 0U) {
        throw std::invalid_argument(std::string(op_name) + ": invalid recurrent StateFieldSlice");
    }
    if (states.state.arena_base.data == nullptr || states.state.image_bytes == 0 ||
        states.state.arena_base.kind != MemoryKind::Device ||
        states.state.arena_base.device_id != exec_device) {
        throw std::invalid_argument(std::string(op_name) + ": invalid StateImage arena_base");
    }
    const std::size_t rec_end =
        rec_field.offset_bytes +
        static_cast<std::size_t>(spec.layers - 1) * rec_field.layer_stride_bytes +
        expected_rec_bytes;
    if (rec_end > states.state.image_bytes) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": recurrent state exceeds image_bytes");
    }

    const auto planes = LinearReplayRecordAccess::planes(records);
    const auto total_rows =
        static_cast<std::int32_t>(static_cast<std::int64_t>(spec.layers) * spec.record_capacity);
    check_contiguous_dtype(planes.key, DType::BF16, "records.key", exec_device, op_name, false);
    check_contiguous_dtype(planes.delta, DType::FP32, "records.delta", exec_device, op_name, false);
    check_contiguous_dtype(planes.alpha, DType::FP32, "records.alpha", exec_device, op_name, false);
    check_shape_eq(planes.key,
                   {spec.geometry.key_dim, spec.geometry.qk_heads, spec.width, total_rows},
                   "records.key", op_name);
    check_shape_eq(planes.delta,
                   {spec.geometry.value_dim, spec.geometry.value_heads, spec.width, total_rows},
                   "records.delta", op_name);
    if (spec.kind == LinearReplayKind::Gdn) {
        check_shape_eq(planes.alpha, {spec.geometry.value_heads, spec.width, total_rows, 1},
                       "records.alpha", op_name);
    } else {
        check_shape_eq(planes.alpha,
                       {spec.geometry.key_dim, spec.geometry.value_heads, spec.width, total_rows},
                       "records.alpha", op_name);
    }

    if (spec.conv_channels > 0) {
        check_contiguous_dtype(records.conv, DType::BF16, "records.conv", exec_device, op_name,
                               false);
        check_shape_eq(records.conv, {spec.conv_channels, spec.width, total_rows, 1},
                       "records.conv", op_name);
        const auto& conv_field = states.conv_field;
        const std::size_t expected_conv_bytes =
            static_cast<std::size_t>(spec.conv_channels) * (kCausalConvWidth - 1) * sizeof(std::uint16_t);
        if (conv_field.dtype != DType::BF16 ||
            conv_field.layers < static_cast<std::uint32_t>(spec.layers) ||
            conv_field.per_layer_bytes < expected_conv_bytes ||
            (conv_field.offset_bytes & 1U) != 0U || (conv_field.layer_stride_bytes & 1U) != 0U) {
            throw std::invalid_argument(std::string(op_name) + ": invalid conv StateFieldSlice");
        }
        const std::size_t conv_end =
            conv_field.offset_bytes +
            static_cast<std::size_t>(spec.layers - 1) * conv_field.layer_stride_bytes +
            expected_conv_bytes;
        if (conv_end > states.state.image_bytes) {
            throw std::invalid_argument(std::string(op_name) + ": conv state exceeds image_bytes");
        }
        res.conv_offset_bytes = conv_field.offset_bytes;
        res.conv_layer_stride = conv_field.layer_stride_bytes;
    }

    if (check_device_offsets) {
        if (states.state.num_seqs != active_rows) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": StateImageBatchView num_seqs != active_rows");
        }
        check_contiguous_dtype(states.state.src_offsets, DType::I64, "src_offsets", exec_device,
                               op_name, false);
        check_contiguous_dtype(states.state.dst_offsets, DType::I64, "dst_offsets", exec_device,
                               op_name, false);
        check_shape_eq(states.state.src_offsets, {active_rows, 1, 1, 1}, "src_offsets", op_name);
        check_shape_eq(states.state.dst_offsets, {active_rows, 1, 1, 1}, "dst_offsets", op_name);
    }

    res.kind                   = spec.kind;
    res.geometry               = spec.geometry;
    res.layers                 = spec.layers;
    res.record_capacity        = spec.record_capacity;
    res.width                  = spec.width;
    res.conv_channels          = spec.conv_channels;
    res.active_rows            = active_rows;
    res.record_row_begin       = record_row_begin;
    res.state_dtype            = rec_field.dtype;
    res.recurrent_offset_bytes = rec_field.offset_bytes;
    res.recurrent_layer_stride = rec_field.layer_stride_bytes;
    res.normalize_qk           = spec.normalize_qk;
}

} // namespace

bool is_supported_linear_state_dtype(DType dtype) noexcept {
    return dtype == DType::FP32 || dtype == DType::BF16;
}

void check_linear_geometry(LinearAttentionGeometry geom, const char* op_name) {
    if (!geom.valid()) {
        throw std::invalid_argument(std::string(op_name) + ": invalid LinearAttentionGeometry");
    }
}

float resolve_linear_scale(LinearAttentionGeometry geom, float requested_scale,
                           const char* op_name) {
    check_linear_geometry(geom, op_name);
    if (requested_scale == 0.0F) {
        return static_cast<float>(1.0 / std::sqrt(static_cast<double>(geom.key_dim)));
    }
    if (!std::isfinite(requested_scale) || requested_scale <= 0.0F) {
        throw std::invalid_argument(std::string(op_name) + ": scale must be positive and finite");
    }
    return requested_scale;
}

void validate_linear_ragged_batch(const RaggedBatchView& batch, std::int32_t exec_device,
                                  const char* op_name) {
    if (batch.num_seqs <= 0 || batch.total_tokens <= 0 || batch.max_seqlen <= 0 ||
        batch.max_seqlen > batch.total_tokens) {
        throw std::invalid_argument(std::string(op_name) + ": invalid RaggedBatchView counts");
    }
    check_contiguous_dtype(batch.cu_seqlens, DType::I32, "batch.cu_seqlens", exec_device, op_name,
                           false);
    check_shape_eq(batch.cu_seqlens, {batch.num_seqs + 1, 1, 1, 1}, "batch.cu_seqlens", op_name);
    check_aligned(batch.cu_seqlens, 4, "batch.cu_seqlens", op_name);
}

std::size_t validate_linear_state_view(const LinearStateView& view, DType expected_dtype,
                                       std::size_t expected_layer_bytes,
                                       std::int32_t expected_seqs, bool read_only,
                                       std::int32_t exec_device, const char* op_name) {
    const auto& st = view.state;
    const auto& fl = view.field;
    if (st.arena_base.data == nullptr || st.image_bytes == 0 ||
        st.arena_base.kind != MemoryKind::Device ||
        st.arena_base.device_id != exec_device) {
        throw std::invalid_argument(std::string(op_name) + ": invalid StateImage arena_base");
    }
    if (st.num_seqs != expected_seqs) {
        throw std::invalid_argument(std::string(op_name) + ": StateImageBatchView num_seqs mismatch");
    }
    if (fl.dtype != expected_dtype) {
        throw std::invalid_argument(std::string(op_name) + ": StateFieldSlice dtype mismatch");
    }
    if (view.layer_idx >= fl.layers) {
        throw std::invalid_argument(std::string(op_name) + ": layer_idx out of StateFieldSlice range");
    }
    if (fl.per_layer_bytes < expected_layer_bytes) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": StateFieldSlice per_layer_bytes too small");
    }
    const std::size_t field_off =
        fl.offset_bytes + static_cast<std::size_t>(view.layer_idx) * fl.layer_stride_bytes;
    if (field_off + expected_layer_bytes > st.image_bytes) {
        throw std::invalid_argument(std::string(op_name) + ": StateFieldSlice exceeds image_bytes");
    }
    check_contiguous_dtype(st.src_offsets, DType::I64, "state.src_offsets", exec_device, op_name,
                           false);
    check_shape_eq(st.src_offsets, {expected_seqs, 1, 1, 1}, "state.src_offsets", op_name);
    if (!read_only) {
        check_contiguous_dtype(st.dst_offsets, DType::I64, "state.dst_offsets", exec_device,
                               op_name, false);
        check_shape_eq(st.dst_offsets, {expected_seqs, 1, 1, 1}, "state.dst_offsets", op_name);
    }
    return field_off;
}

ValidatedCausalConv
validate_causal_conv_direct(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                            const Tensor& state_out, const Tensor* out_single,
                            const CausalConvSplitOutputs* out_split, const CausalConvOptions& opts,
                            std::int32_t exec_device, const char* op_name) {
    validate_causal_conv_options(opts, op_name);
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, op_name, false);
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": x must be contiguous BF16 [C, T]");
    }
    ValidatedCausalConv res{};
    res.channels      = x.ne[0];
    res.width         = x.ne[1];
    res.batch         = 1;
    res.apply_silu    = opts.apply_silu;
    res.pdl_dependent = opts.pdl_dependent;
    validate_causal_conv_weight(weight, res.channels, opts.width, res.weight_is_fp32, exec_device,
                                op_name);

    check_contiguous_dtype(state_out, DType::BF16, "state_out", exec_device, op_name, false);
    check_shape_eq(state_out, {res.channels, opts.width - 1, 1, 1}, "state_out", op_name);
    if (state_in.data != nullptr) {
        check_contiguous_dtype(state_in, DType::BF16, "state_in", exec_device, op_name, false);
        check_shape_eq(state_in, {res.channels, opts.width - 1, 1, 1}, "state_in", op_name);
        check_disjoint_or_exact_alias(state_in, state_out, "state_in/state_out", op_name);
    }
    validate_causal_conv_outputs(res.channels, res.width, 1, out_single, out_split, res,
                                 exec_device, op_name);

    check_disjoint_list(state_out, "state_out", {&x, &weight}, op_name);
    if (out_single != nullptr) {
        check_disjoint_list(*out_single, "out", {&x, &weight, &state_in, &state_out}, op_name);
    } else {
        for (const Tensor* o : {&out_split->out0, &out_split->out1, &out_split->out2}) {
            check_disjoint_list(*o, "split_out", {&x, &weight, &state_in, &state_out}, op_name);
        }
    }
    return res;
}

ValidatedCausalConv
validate_causal_conv_batched(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                             const Tensor& valid_columns, const Tensor* conv_record,
                             const Tensor* out_single, const CausalConvSplitOutputs* out_split,
                             const CausalConvOptions& opts, std::int32_t exec_device,
                             const char* op_name) {
    validate_causal_conv_options(opts, op_name);
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, op_name, false);
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] <= 0 || x.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": x must be contiguous BF16 [C, W, B]");
    }
    const std::int64_t total_cols = static_cast<std::int64_t>(x.ne[1]) * x.ne[2];
    if (total_cols > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op_name) + ": W * B overflows int32");
    }
    ValidatedCausalConv res{};
    res.channels      = x.ne[0];
    res.width         = x.ne[1];
    res.batch         = x.ne[2];
    res.masked        = valid_columns.data != nullptr;
    res.apply_silu    = opts.apply_silu;
    res.pdl_dependent = opts.pdl_dependent;
    validate_causal_conv_weight(weight, res.channels, opts.width, res.weight_is_fp32, exec_device,
                                op_name);
    check_valid_columns(valid_columns, res.batch, exec_device, op_name);

    const bool is_record = conv_record != nullptr;
    const std::size_t state_bytes =
        static_cast<std::size_t>(res.channels) * (opts.width - 1) * sizeof(std::uint16_t);
    res.state_field_offset = validate_linear_state_view(state, DType::BF16, state_bytes, res.batch,
                                                        is_record, exec_device, op_name);
    validate_causal_conv_outputs(res.channels, res.width, res.batch, out_single, out_split, res,
                                 exec_device, op_name);
    if (conv_record != nullptr) {
        check_contiguous_dtype(*conv_record, DType::BF16, "conv_record", exec_device, op_name,
                               false);
        check_shape_eq(*conv_record, {res.channels, res.width, res.batch, 1}, "conv_record",
                       op_name);
        check_disjoint_list(*conv_record, "conv_record",
                            {&x, &weight, &valid_columns, &state.state.src_offsets}, op_name);
    }
    if (out_single != nullptr) {
        check_disjoint_list(*out_single, "out",
                            {&x, &weight, &valid_columns, &state.state.src_offsets,
                             &state.state.dst_offsets, conv_record},
                            op_name);
    } else {
        for (const Tensor* o : {&out_split->out0, &out_split->out1, &out_split->out2}) {
            check_disjoint_list(*o, "split_out",
                                {&x, &weight, &valid_columns, &state.state.src_offsets,
                                 &state.state.dst_offsets, conv_record},
                                op_name);
        }
    }
    return res;
}

ValidatedCausalConv
validate_causal_conv_ragged(const Tensor& x, const Tensor& weight, const RaggedBatchView& batch,
                            const LinearStateView& state, const Tensor* out_single,
                            const CausalConvSplitOutputs* out_split, const CausalConvOptions& opts,
                            std::int32_t exec_device, const char* op_name) {
    validate_causal_conv_options(opts, op_name);
    validate_linear_ragged_batch(batch, exec_device, op_name);
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, op_name, false);
    if (x.ne[0] <= 0 || x.ne[1] != batch.total_tokens || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": x must be contiguous BF16 [C, total_tokens]");
    }
    ValidatedCausalConv res{};
    res.channels      = x.ne[0];
    res.width         = batch.total_tokens;
    res.batch         = batch.num_seqs;
    res.apply_silu    = opts.apply_silu;
    res.pdl_dependent = opts.pdl_dependent;
    validate_causal_conv_weight(weight, res.channels, opts.width, res.weight_is_fp32, exec_device,
                                op_name);

    const std::size_t state_bytes =
        static_cast<std::size_t>(res.channels) * (opts.width - 1) * sizeof(std::uint16_t);
    res.state_field_offset = validate_linear_state_view(
        state, DType::BF16, state_bytes, batch.num_seqs, false, exec_device, op_name);
    validate_causal_conv_outputs(res.channels, batch.total_tokens, 1, out_single, out_split, res,
                                 exec_device, op_name);
    if (out_single != nullptr) {
        check_disjoint_list(*out_single, "out",
                            {&x, &weight, &batch.cu_seqlens, &state.state.src_offsets,
                             &state.state.dst_offsets},
                            op_name);
    } else {
        for (const Tensor* o : {&out_split->out0, &out_split->out1, &out_split->out2}) {
            check_disjoint_list(*o, "split_out",
                                {&x, &weight, &batch.cu_seqlens, &state.state.src_offsets,
                                 &state.state.dst_offsets},
                                op_name);
        }
    }
    return res;
}

ValidatedGdnOperands
validate_gdn_direct(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, LinearAttentionGeometry geometry, const Tensor& state_in,
                    const Tensor& state_out, const Tensor& out, const GdnOptions& opts,
                    std::int32_t exec_device, const char* op_name) {
    const float scale = resolve_linear_scale(geometry, opts.scale, op_name);
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, op_name, false);
    check_contiguous_dtype(k, DType::BF16, "k", exec_device, op_name, false);
    check_contiguous_dtype(v, DType::BF16, "v", exec_device, op_name, false);
    check_contiguous_dtype(g, DType::FP32, "g", exec_device, op_name, false);
    check_contiguous_dtype(beta, DType::FP32, "beta", exec_device, op_name, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, op_name, false);
    check_device_tensor(state_out, "state_out", exec_device, op_name, false);
    if (!state_out.is_contiguous() || !is_supported_linear_state_dtype(state_out.dtype)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": state_out must be contiguous FP32 or BF16");
    }
    const std::int32_t tokens = q.ne[2];
    if (tokens <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": tokens must be positive");
    }
    check_shape_eq(q, {geometry.key_dim, geometry.qk_heads, tokens, 1}, "q", op_name);
    check_shape_eq(k, {geometry.key_dim, geometry.qk_heads, tokens, 1}, "k", op_name);
    check_shape_eq(v, {geometry.value_dim, geometry.value_heads, tokens, 1}, "v", op_name);
    check_shape_eq(out, {geometry.value_dim, geometry.value_heads, tokens, 1}, "out", op_name);
    check_shape_eq(g, {geometry.value_heads, tokens, 1, 1}, "g", op_name);
    check_shape_eq(beta, {geometry.value_heads, tokens, 1, 1}, "beta", op_name);
    check_shape_eq(state_out, {geometry.key_dim, geometry.value_dim, geometry.value_heads, 1},
                   "state_out", op_name);
    check_aligned(state_out, 16, "state_out", op_name);

    const bool has_state_in = state_in.data != nullptr;
    if (has_state_in) {
        check_contiguous_dtype(state_in, state_out.dtype, "state_in", exec_device, op_name, false);
        check_shape_eq(state_in, {geometry.key_dim, geometry.value_dim, geometry.value_heads, 1},
                       "state_in", op_name);
        check_aligned(state_in, 16, "state_in", op_name);
        check_disjoint_or_exact_alias(state_in, state_out, "state_in/state_out", op_name);
    }
    check_disjoint_list(out, "out", {&q, &k, &v, &g, &beta, &state_in, &state_out}, op_name);
    check_disjoint_list(state_out, "state_out", {&q, &k, &v, &g, &beta}, op_name);

    return {geometry, tokens, 1, state_out.dtype, scale, opts.normalize_qk, false, has_state_in, 0};
}

ValidatedGdnOperands
validate_gdn_batched(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const Tensor& valid_columns,
                     LinearAttentionGeometry geometry, const LinearStateView& state,
                     const LinearRecurrenceRecordView* record, const Tensor& out,
                     const GdnOptions& opts, std::int32_t exec_device, const char* op_name) {
    const float scale = resolve_linear_scale(geometry, opts.scale, op_name);
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, op_name, false);
    check_contiguous_dtype(k, DType::BF16, "k", exec_device, op_name, false);
    check_contiguous_dtype(v, DType::BF16, "v", exec_device, op_name, false);
    check_contiguous_dtype(g, DType::FP32, "g", exec_device, op_name, false);
    check_contiguous_dtype(beta, DType::FP32, "beta", exec_device, op_name, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, op_name, false);

    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    if (width <= 0 || batch <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": width and batch must be positive");
    }
    check_shape_eq(q, {geometry.key_dim, geometry.qk_heads, width, batch}, "q", op_name);
    check_shape_eq(k, {geometry.key_dim, geometry.qk_heads, width, batch}, "k", op_name);
    check_shape_eq(v, {geometry.value_dim, geometry.value_heads, width, batch}, "v", op_name);
    check_shape_eq(out, {geometry.value_dim, geometry.value_heads, width, batch}, "out", op_name);
    check_shape_eq(g, {geometry.value_heads, width, batch, 1}, "g", op_name);
    check_shape_eq(beta, {geometry.value_heads, width, batch, 1}, "beta", op_name);
    check_valid_columns(valid_columns, batch, exec_device, op_name);

    const DType state_dtype = state.field.dtype;
    if (!is_supported_linear_state_dtype(state_dtype)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": state field dtype must be FP32 or BF16");
    }
    const std::size_t state_bytes = static_cast<std::size_t>(geometry.key_dim) *
                                    static_cast<std::size_t>(geometry.value_dim) *
                                    static_cast<std::size_t>(geometry.value_heads) *
                                    dtype_size(state_dtype);
    const std::size_t field_off = validate_linear_state_view(
        state, state_dtype, state_bytes, batch, record != nullptr, exec_device, op_name);
    if ((field_off & 15U) != 0U) {
        throw std::invalid_argument(std::string(op_name) + ": state field offset must be 16B aligned");
    }

    check_disjoint_list(out, "out",
                        {&q, &k, &v, &g, &beta, &valid_columns, &state.state.src_offsets,
                         &state.state.dst_offsets},
                        op_name);
    if (record != nullptr) {
        validate_replay_record_planes(LinearReplayKind::Gdn, opts.normalize_qk, *record, geometry,
                                      width, batch, exec_device, op_name);
        const auto planes = LinearReplayRecordAccess::planes(*record);
        for (const Tensor* p : {&planes.key, &planes.delta, &planes.alpha}) {
            check_disjoint_list(*p, "record",
                                {&q, &k, &v, &g, &beta, &out, &valid_columns,
                                 &state.state.src_offsets},
                                op_name);
        }
    }
    return {geometry,
            width,
            batch,
            state_dtype,
            scale,
            opts.normalize_qk,
            valid_columns.data != nullptr,
            true,
            field_off};
}

ValidatedGdnOperands
validate_gdn_ragged(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, const RaggedBatchView& batch,
                    LinearAttentionGeometry geometry, const LinearStateView& state,
                    const Tensor& out, const GdnOptions& opts, std::int32_t exec_device,
                    const char* op_name) {
    validate_linear_ragged_batch(batch, exec_device, op_name);
    const float scale = resolve_linear_scale(geometry, opts.scale, op_name);
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, op_name, false);
    check_contiguous_dtype(k, DType::BF16, "k", exec_device, op_name, false);
    check_contiguous_dtype(v, DType::BF16, "v", exec_device, op_name, false);
    check_contiguous_dtype(g, DType::FP32, "g", exec_device, op_name, false);
    check_contiguous_dtype(beta, DType::FP32, "beta", exec_device, op_name, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, op_name, false);

    check_shape_eq(q, {geometry.key_dim, geometry.qk_heads, batch.total_tokens, 1}, "q", op_name);
    check_shape_eq(k, {geometry.key_dim, geometry.qk_heads, batch.total_tokens, 1}, "k", op_name);
    check_shape_eq(v, {geometry.value_dim, geometry.value_heads, batch.total_tokens, 1}, "v",
                   op_name);
    check_shape_eq(out, {geometry.value_dim, geometry.value_heads, batch.total_tokens, 1}, "out",
                   op_name);
    check_shape_eq(g, {geometry.value_heads, batch.total_tokens, 1, 1}, "g", op_name);
    check_shape_eq(beta, {geometry.value_heads, batch.total_tokens, 1, 1}, "beta", op_name);

    const DType state_dtype = state.field.dtype;
    if (!is_supported_linear_state_dtype(state_dtype)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": state field dtype must be FP32 or BF16");
    }
    const std::size_t state_bytes = static_cast<std::size_t>(geometry.key_dim) *
                                    static_cast<std::size_t>(geometry.value_dim) *
                                    static_cast<std::size_t>(geometry.value_heads) *
                                    dtype_size(state_dtype);
    const std::size_t field_off = validate_linear_state_view(
        state, state_dtype, state_bytes, batch.num_seqs, false, exec_device, op_name);
    if ((field_off & 15U) != 0U) {
        throw std::invalid_argument(std::string(op_name) + ": state field offset must be 16B aligned");
    }
    check_disjoint_list(out, "out",
                        {&q, &k, &v, &g, &beta, &batch.cu_seqlens, &state.state.src_offsets,
                         &state.state.dst_offsets},
                        op_name);
    return {geometry,       batch.total_tokens, batch.num_seqs, state_dtype, scale,
            opts.normalize_qk, false,           true,           field_off};
}

ValidatedKdaOperands
validate_kda_direct(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                    LinearAttentionGeometry geometry, const Tensor& state_in,
                    const Tensor& state_out, const Tensor& out, const KdaOptions& opts,
                    std::int32_t exec_device, const char* op_name) {
    const float scale = resolve_linear_scale(geometry, opts.scale, op_name);
    if (!std::isfinite(opts.lower_bound) || opts.lower_bound > 0.0F || opts.lower_bound < -5.0F) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": lower_bound must be finite in [-5, 0]");
    }
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, op_name, false);
    check_contiguous_dtype(k, DType::BF16, "k", exec_device, op_name, false);
    check_contiguous_dtype(v, DType::BF16, "v", exec_device, op_name, false);
    check_contiguous_dtype(g, DType::BF16, "g", exec_device, op_name, false);
    check_contiguous_dtype(beta, DType::BF16, "beta", exec_device, op_name, false);
    check_contiguous_dtype(a_log, DType::FP32, "a_log", exec_device, op_name, false);
    check_contiguous_dtype(dt_bias, DType::FP32, "dt_bias", exec_device, op_name, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, op_name, false);
    check_device_tensor(state_out, "state_out", exec_device, op_name, false);
    if (!state_out.is_contiguous() || !is_supported_linear_state_dtype(state_out.dtype)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": state_out must be contiguous FP32 or BF16");
    }

    const std::int32_t tokens = q.ne[2];
    if (tokens <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": tokens must be positive");
    }
    check_shape_eq(q, {geometry.key_dim, geometry.qk_heads, tokens, 1}, "q", op_name);
    check_shape_eq(k, {geometry.key_dim, geometry.qk_heads, tokens, 1}, "k", op_name);
    check_shape_eq(v, {geometry.value_dim, geometry.value_heads, tokens, 1}, "v", op_name);
    check_shape_eq(g, {geometry.key_dim, geometry.value_heads, tokens, 1}, "g", op_name);
    check_shape_eq(beta, {geometry.value_heads, tokens, 1, 1}, "beta", op_name);
    check_shape_eq(a_log, {geometry.value_heads, 1, 1, 1}, "a_log", op_name);
    check_shape_eq(dt_bias, {geometry.key_dim, geometry.value_heads, 1, 1}, "dt_bias", op_name);
    check_shape_eq(out, {geometry.value_dim, geometry.value_heads, tokens, 1}, "out", op_name);
    check_shape_eq(state_out, {geometry.key_dim, geometry.value_dim, geometry.value_heads, 1},
                   "state_out", op_name);
    check_aligned(state_out, 16, "state_out", op_name);

    const bool has_state_in = state_in.data != nullptr;
    if (has_state_in) {
        check_contiguous_dtype(state_in, state_out.dtype, "state_in", exec_device, op_name, false);
        check_shape_eq(state_in, {geometry.key_dim, geometry.value_dim, geometry.value_heads, 1},
                       "state_in", op_name);
        check_aligned(state_in, 16, "state_in", op_name);
        check_disjoint_or_exact_alias(state_in, state_out, "state_in/state_out", op_name);
    }
    check_disjoint_list(out, "out", {&q, &k, &v, &g, &beta, &a_log, &dt_bias, &state_in, &state_out},
                        op_name);
    check_disjoint_list(state_out, "state_out", {&q, &k, &v, &g, &beta, &a_log, &dt_bias}, op_name);

    return {geometry,    tokens, 1, state_out.dtype, opts.lower_bound, scale, opts.normalize_qk,
            false,       has_state_in, 0};
}

ValidatedKdaOperands
validate_kda_batched(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                     const Tensor& valid_columns, LinearAttentionGeometry geometry,
                     const LinearStateView& state, const LinearRecurrenceRecordView* record,
                     const Tensor& out, const KdaOptions& opts, std::int32_t exec_device,
                     const char* op_name) {
    const float scale = resolve_linear_scale(geometry, opts.scale, op_name);
    if (!std::isfinite(opts.lower_bound) || opts.lower_bound > 0.0F || opts.lower_bound < -5.0F) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": lower_bound must be finite in [-5, 0]");
    }
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, op_name, false);
    check_contiguous_dtype(k, DType::BF16, "k", exec_device, op_name, false);
    check_contiguous_dtype(v, DType::BF16, "v", exec_device, op_name, false);
    check_contiguous_dtype(g, DType::BF16, "g", exec_device, op_name, false);
    check_contiguous_dtype(beta, DType::BF16, "beta", exec_device, op_name, false);
    check_contiguous_dtype(a_log, DType::FP32, "a_log", exec_device, op_name, false);
    check_contiguous_dtype(dt_bias, DType::FP32, "dt_bias", exec_device, op_name, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, op_name, false);

    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    if (width <= 0 || batch <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": width and batch must be positive");
    }
    check_shape_eq(q, {geometry.key_dim, geometry.qk_heads, width, batch}, "q", op_name);
    check_shape_eq(k, {geometry.key_dim, geometry.qk_heads, width, batch}, "k", op_name);
    check_shape_eq(v, {geometry.value_dim, geometry.value_heads, width, batch}, "v", op_name);
    check_shape_eq(g, {geometry.key_dim, geometry.value_heads, width, batch}, "g", op_name);
    check_shape_eq(beta, {geometry.value_heads, width, batch, 1}, "beta", op_name);
    check_shape_eq(a_log, {geometry.value_heads, 1, 1, 1}, "a_log", op_name);
    check_shape_eq(dt_bias, {geometry.key_dim, geometry.value_heads, 1, 1}, "dt_bias", op_name);
    check_shape_eq(out, {geometry.value_dim, geometry.value_heads, width, batch}, "out", op_name);
    check_valid_columns(valid_columns, batch, exec_device, op_name);

    const DType state_dtype = state.field.dtype;
    if (!is_supported_linear_state_dtype(state_dtype)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": state field dtype must be FP32 or BF16");
    }
    const std::size_t state_bytes = static_cast<std::size_t>(geometry.key_dim) *
                                    static_cast<std::size_t>(geometry.value_dim) *
                                    static_cast<std::size_t>(geometry.value_heads) *
                                    dtype_size(state_dtype);
    const std::size_t field_off = validate_linear_state_view(
        state, state_dtype, state_bytes, batch, record != nullptr, exec_device, op_name);
    if ((field_off & 15U) != 0U) {
        throw std::invalid_argument(std::string(op_name) + ": state field offset must be 16B aligned");
    }

    check_disjoint_list(out, "out",
                        {&q, &k, &v, &g, &beta, &a_log, &dt_bias, &valid_columns,
                         &state.state.src_offsets, &state.state.dst_offsets},
                        op_name);
    if (record != nullptr) {
        validate_replay_record_planes(LinearReplayKind::Kda, opts.normalize_qk, *record, geometry,
                                      width, batch, exec_device, op_name);
        const auto planes = LinearReplayRecordAccess::planes(*record);
        for (const Tensor* p : {&planes.key, &planes.delta, &planes.alpha}) {
            check_disjoint_list(*p, "record",
                                {&q, &k, &v, &g, &beta, &a_log, &dt_bias, &out, &valid_columns,
                                 &state.state.src_offsets},
                                op_name);
        }
    }
    return {geometry,         width, batch, state_dtype, opts.lower_bound, scale, opts.normalize_qk,
            valid_columns.data != nullptr, true, field_off};
}

ValidatedKdaOperands
validate_kda_ragged(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                    const RaggedBatchView& batch, LinearAttentionGeometry geometry,
                    const LinearStateView& state, const Tensor& out, const KdaOptions& opts,
                    std::int32_t exec_device, const char* op_name) {
    validate_linear_ragged_batch(batch, exec_device, op_name);
    const float scale = resolve_linear_scale(geometry, opts.scale, op_name);
    if (!std::isfinite(opts.lower_bound) || opts.lower_bound > 0.0F || opts.lower_bound < -5.0F) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": lower_bound must be finite in [-5, 0]");
    }
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, op_name, false);
    check_contiguous_dtype(k, DType::BF16, "k", exec_device, op_name, false);
    check_contiguous_dtype(v, DType::BF16, "v", exec_device, op_name, false);
    check_contiguous_dtype(g, DType::BF16, "g", exec_device, op_name, false);
    check_contiguous_dtype(beta, DType::BF16, "beta", exec_device, op_name, false);
    check_contiguous_dtype(a_log, DType::FP32, "a_log", exec_device, op_name, false);
    check_contiguous_dtype(dt_bias, DType::FP32, "dt_bias", exec_device, op_name, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, op_name, false);

    check_shape_eq(q, {geometry.key_dim, geometry.qk_heads, batch.total_tokens, 1}, "q", op_name);
    check_shape_eq(k, {geometry.key_dim, geometry.qk_heads, batch.total_tokens, 1}, "k", op_name);
    check_shape_eq(v, {geometry.value_dim, geometry.value_heads, batch.total_tokens, 1}, "v",
                   op_name);
    check_shape_eq(g, {geometry.key_dim, geometry.value_heads, batch.total_tokens, 1}, "g",
                   op_name);
    check_shape_eq(beta, {geometry.value_heads, batch.total_tokens, 1, 1}, "beta", op_name);
    check_shape_eq(a_log, {geometry.value_heads, 1, 1, 1}, "a_log", op_name);
    check_shape_eq(dt_bias, {geometry.key_dim, geometry.value_heads, 1, 1}, "dt_bias", op_name);
    check_shape_eq(out, {geometry.value_dim, geometry.value_heads, batch.total_tokens, 1}, "out",
                   op_name);

    const DType state_dtype = state.field.dtype;
    if (!is_supported_linear_state_dtype(state_dtype)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": state field dtype must be FP32 or BF16");
    }
    const std::size_t state_bytes = static_cast<std::size_t>(geometry.key_dim) *
                                    static_cast<std::size_t>(geometry.value_dim) *
                                    static_cast<std::size_t>(geometry.value_heads) *
                                    dtype_size(state_dtype);
    const std::size_t field_off = validate_linear_state_view(
        state, state_dtype, state_bytes, batch.num_seqs, false, exec_device, op_name);
    if ((field_off & 15U) != 0U) {
        throw std::invalid_argument(std::string(op_name) + ": state field offset must be 16B aligned");
    }
    check_disjoint_list(out, "out",
                        {&q, &k, &v, &g, &beta, &a_log, &dt_bias, &batch.cu_seqlens,
                         &state.state.src_offsets, &state.state.dst_offsets},
                        op_name);
    return {geometry,         batch.total_tokens, batch.num_seqs, state_dtype, opts.lower_bound,
            scale,            opts.normalize_qk,  false,          true,        field_off};
}

ValidatedReplayFold
validate_replay_fold_device(LinearReplayKind expected_kind, const LinearReplayRecordView& records,
                            const LinearStateAllLayersView& states, const Tensor& commit_columns,
                            std::int32_t record_row_begin, std::int32_t exec_device,
                            const char* op_name) {
    if (records.spec.kind != expected_kind) {
        throw std::invalid_argument(std::string(op_name) + ": replay record kind mismatch");
    }
    check_contiguous_dtype(commit_columns, DType::I32, "commit_columns", exec_device, op_name,
                           false);
    if (commit_columns.ne[0] <= 0 || commit_columns.ne[1] != 1 || commit_columns.ne[2] != 1 ||
        commit_columns.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": commit_columns must be 1D I32 [B]");
    }
    ValidatedReplayFold res{};
    validate_all_layers_state_fields(records, states, commit_columns.ne[0], record_row_begin, true,
                                     exec_device, res, op_name);
    return res;
}

ValidatedReplayFold
validate_replay_fold_host(LinearReplayKind expected_kind, const LinearReplayRecordView& records,
                          const LinearStateAllLayersView& states,
                          std::span<const LinearReplayFoldRow> rows, std::int32_t record_row_begin,
                          std::int32_t exec_device, const char* op_name) {
    if (records.spec.kind != expected_kind) {
        throw std::invalid_argument(std::string(op_name) + ": replay record kind mismatch");
    }
    ValidatedReplayFold res{};
    validate_all_layers_state_fields(records, states, static_cast<std::int32_t>(rows.size()),
                                     record_row_begin, false, exec_device, res, op_name);
    for (const auto& r : rows) {
        if (r.commit_columns < 0 || r.commit_columns > res.width) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": host commit_columns out of [0, width]");
        }
        if (r.commit_columns > 0) {
            if (r.destination_offset < 0 ||
                static_cast<std::size_t>(r.destination_offset) + states.state.image_bytes >
                    states.state.arena_base.bytes ||
                (static_cast<std::size_t>(r.destination_offset) & 15U) != 0U) {
                throw std::invalid_argument(std::string(op_name) +
                                            ": invalid host destination_offset");
            }
            if (r.source_offset != static_cast<std::int64_t>(context::kInvalidByteOffset)) {
                if (r.source_offset < 0 ||
                    static_cast<std::size_t>(r.source_offset) + states.state.image_bytes >
                        states.state.arena_base.bytes ||
                    (static_cast<std::size_t>(r.source_offset) & 15U) != 0U) {
                    throw std::invalid_argument(std::string(op_name) +
                                                ": invalid host source_offset");
                }
            }
        }
    }
    return res;
}

std::int32_t validate_gdn_control(const Tensor& a, const Tensor& b, const Tensor& a_log,
                                  const Tensor& dt_bias, const GdnControlOutputs& out,
                                  std::int32_t exec_device, const char* op_name) {
    check_contiguous_dtype(a, DType::BF16, "a", exec_device, op_name, false);
    check_contiguous_dtype(b, DType::BF16, "b", exec_device, op_name, false);
    check_contiguous_dtype(a_log, DType::FP32, "a_log", exec_device, op_name, false);
    check_contiguous_dtype(dt_bias, DType::FP32, "dt_bias", exec_device, op_name, false);
    check_contiguous_dtype(out.g, DType::FP32, "out.g", exec_device, op_name, false);
    check_contiguous_dtype(out.beta, DType::FP32, "out.beta", exec_device, op_name, false);

    const std::int32_t heads  = a.ne[0];
    const std::int32_t tokens = a.ne[1];
    if (heads <= 0 || tokens < 0 || a.ne[2] != 1 || a.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": a must be BF16 [Hv, M]");
    }
    check_shape_eq(b, {heads, tokens, 1, 1}, "b", op_name);
    check_shape_eq(a_log, {heads, 1, 1, 1}, "a_log", op_name);
    check_shape_eq(dt_bias, {heads, 1, 1, 1}, "dt_bias", op_name);
    check_shape_eq(out.g, {heads, tokens, 1, 1}, "out.g", op_name);
    check_shape_eq(out.beta, {heads, tokens, 1, 1}, "out.beta", op_name);

    check_disjoint(out.g, out.beta, "out.g/beta", op_name);
    check_disjoint_list(out.g, "out.g", {&a, &b, &a_log, &dt_bias}, op_name);
    check_disjoint_list(out.beta, "out.beta", {&a, &b, &a_log, &dt_bias}, op_name);
    return tokens;
}

ValidatedGdnControlProj
validate_gdn_control_proj(const Tensor& x, const Tensor* norm_weight, float epsilon,
                          const Tensor& a_weight, const Tensor& b_weight, const Tensor& a_log,
                          const Tensor& dt_bias, const Tensor* normalized_out,
                          const GdnControlOutputs& out, bool unit_offset, std::int32_t exec_device,
                          const char* op_name, const Tensor* residual,
                          const Tensor* residual_out) {
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, op_name, false);
    check_contiguous_dtype(a_weight, DType::BF16, "a_weight", exec_device, op_name, false);
    check_contiguous_dtype(b_weight, DType::BF16, "b_weight", exec_device, op_name, false);
    check_contiguous_dtype(a_log, DType::FP32, "a_log", exec_device, op_name, false);
    check_contiguous_dtype(dt_bias, DType::FP32, "dt_bias", exec_device, op_name, false);
    check_contiguous_dtype(out.g, DType::FP32, "out.g", exec_device, op_name, false);
    check_contiguous_dtype(out.beta, DType::FP32, "out.beta", exec_device, op_name, false);

    const std::int32_t k      = x.ne[0];
    const std::int32_t tokens = x.ne[1];
    const std::int32_t heads  = a_weight.ne[1];
    if (k <= 0 || tokens <= 0 || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": x must be BF16 [K, M] with K,M > 0");
    }
    if (heads <= 0 || a_weight.ne[0] != k || a_weight.ne[2] != 1 || a_weight.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": a_weight must be BF16 [K, Hv]");
    }
    check_shape_eq(b_weight, {k, heads, 1, 1}, "b_weight", op_name);
    check_shape_eq(a_log, {heads, 1, 1, 1}, "a_log", op_name);
    check_shape_eq(dt_bias, {heads, 1, 1, 1}, "dt_bias", op_name);
    check_shape_eq(out.g, {heads, tokens, 1, 1}, "out.g", op_name);
    check_shape_eq(out.beta, {heads, tokens, 1, 1}, "out.beta", op_name);
    check_aligned(x, (k % 8 == 0) ? 16U : 2U, "x", op_name);
    check_aligned(a_weight, (k % 8 == 0) ? 16U : 2U, "a_weight", op_name);
    check_aligned(b_weight, (k % 8 == 0) ? 16U : 2U, "b_weight", op_name);
    check_aligned(a_log, 4, "a_log", op_name);
    check_aligned(dt_bias, 4, "dt_bias", op_name);
    check_aligned(out.g, 4, "out.g", op_name);
    check_aligned(out.beta, 4, "out.beta", op_name);

    const bool with_norm = norm_weight != nullptr || normalized_out != nullptr;
    if (with_norm) {
        if (norm_weight == nullptr || normalized_out == nullptr) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": norm_weight and normalized_out must both be provided");
        }
        check_positive_finite(epsilon, "epsilon", op_name);
        check_contiguous_dtype(*norm_weight, DType::BF16, "norm_weight", exec_device, op_name,
                               false);
        check_shape_eq(*norm_weight, {k, 1, 1, 1}, "norm_weight", op_name);
        check_aligned(*norm_weight, (k % 8 == 0) ? 16U : 2U, "norm_weight", op_name);
        check_contiguous_dtype(*normalized_out, DType::BF16, "normalized_out", exec_device,
                               op_name, false);
        check_shape_eq(*normalized_out, {k, tokens, 1, 1}, "normalized_out", op_name);
        check_aligned(*normalized_out, (k % 8 == 0) ? 16U : 2U, "normalized_out", op_name);
        check_disjoint_list(*normalized_out, "normalized_out",
                            {&x, norm_weight, &a_weight, &b_weight, &a_log, &dt_bias, &out.g,
                             &out.beta},
                            op_name);
    }
    const bool has_residual = residual != nullptr || residual_out != nullptr;
    if (has_residual) {
        if (!with_norm) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": residual fusion requires norm_weight/normalized_out");
        }
        if (residual == nullptr) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": residual_out requires residual");
        }
        check_contiguous_dtype(*residual, DType::BF16, "residual", exec_device, op_name, false);
        check_shape_eq(*residual, {k, tokens, 1, 1}, "residual", op_name);
        check_aligned(*residual, (k % 8 == 0) ? 16U : 2U, "residual", op_name);
        check_disjoint_list(*normalized_out, "normalized_out", {residual, residual_out}, op_name);
        if (residual_out != nullptr) {
            check_contiguous_dtype(*residual_out, DType::BF16, "residual_out", exec_device,
                                   op_name, false);
            check_shape_eq(*residual_out, {k, tokens, 1, 1}, "residual_out", op_name);
            check_aligned(*residual_out, (k % 8 == 0) ? 16U : 2U, "residual_out", op_name);
            check_disjoint_list(*residual_out, "residual_out",
                                {norm_weight, &a_weight, &b_weight, &a_log, &dt_bias, &out.g,
                                 &out.beta, normalized_out},
                                op_name);
        }
    }
    check_disjoint(out.g, out.beta, "out.g/beta", op_name);
    check_disjoint_list(out.g, "out.g",
                        {&x, norm_weight, &a_weight, &b_weight, &a_log, &dt_bias, residual,
                         residual_out},
                        op_name);
    check_disjoint_list(out.beta, "out.beta",
                        {&x, norm_weight, &a_weight, &b_weight, &a_log, &dt_bias, residual,
                         residual_out},
                        op_name);

    return {heads, k, tokens, with_norm, unit_offset, has_residual, epsilon};
}

} // namespace ninfer::ops::common
