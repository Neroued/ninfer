#include "common/attention/qsa_operands.h"

#include "common/numeric/math.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

void require(bool cond, const char* op, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string(op) + ": " + msg); }
}

ResolvedKvPlanes resolve_qsa_main_kv(const PagedKvTrackView& track, std::uint32_t layer_idx,
                                     std::int32_t kv_heads, const char* op) {
    require(track.arena_base.data != nullptr && track.arena_base.bytes > 0 &&
                track.block_tokens == 64,
            op, "main_track must be non-empty with 64-token pages");
    require(track.num_planes >= 2 && track.num_planes <= kMaxPagedTrackPlanes, op,
            "main_track must have at least 2 planes");
    const auto& kp = track.planes[0];
    const auto& vp = track.planes[1];
    require(layer_idx < kp.layers && layer_idx < vp.layers, op, "layer_idx out of range");
    require(kp.head_extent == static_cast<std::uint32_t>(kv_heads) &&
                vp.head_extent == static_cast<std::uint32_t>(kv_heads),
            op, "main_track kv_heads mismatch");
    const bool host_direct = (track.residency == context::TrackResidency::HostDirect);
    require(track.page_table.data != nullptr && track.page_table.is_contiguous() &&
                track.max_pages_per_seq > 0 &&
                track.page_table.ne[0] == static_cast<std::int32_t>(track.max_pages_per_seq) &&
                track.page_table.ne[1] >= 1 && track.page_table.ne[2] == 1 &&
                track.page_table.ne[3] == 1 &&
                track.page_table.dtype == (host_direct ? DType::I64 : DType::I32),
            op, "main_track page_table invalid");

    ResolvedKvPlanes p{};
    p.k_data_off   = kp.offset_bytes + static_cast<std::size_t>(layer_idx) * kp.layer_stride_bytes;
    p.v_data_off   = vp.offset_bytes + static_cast<std::size_t>(layer_idx) * vp.layer_stride_bytes;
    p.block_tokens = track.block_tokens;
    p.max_pages    = track.max_pages_per_seq;
    p.host_direct  = host_direct;
    p.swa_blocks   = track.sliding_window_blocks;
    p.cp_rank      = track.cp_rank;
    p.cp_size      = track.cp_size;

    if (kp.quant == context::KvQuantFormat::None && vp.quant == context::KvQuantFormat::None) {
        require(kp.dtype == DType::BF16 && (vp.dtype == DType::FP16 || vp.dtype == DType::BF16), op,
                "unquantized main_track expects BF16 K and FP16/BF16 V");
        p.codec = (vp.dtype == DType::FP16) ? KvCodecKind::Bf16F16 : KvCodecKind::Bf16Bf16;
    } else if (kp.quant == context::KvQuantFormat::Int8Group64F16 &&
               vp.quant == context::KvQuantFormat::Int8Group64F16) {
        p.codec       = KvCodecKind::Int8G64;
        p.has_k_scale = true;
        p.has_v_scale = true;
        p.hadamard_k  = true;
        p.hadamard_v  = false;
    } else if (kp.quant == context::KvQuantFormat::Fp8Group128Ue8m0 &&
               vp.quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        p.codec       = KvCodecKind::Fp8G128;
        p.has_k_scale = true;
        p.has_v_scale = true;
        p.hadamard_k  = true;
        p.hadamard_v  = false;
    } else if (kp.quant == context::KvQuantFormat::Nvfp4Group16Ue4m3 &&
               vp.quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
        p.codec       = KvCodecKind::Nvfp4G16;
        p.has_k_scale = true;
        p.has_v_scale = true;
        p.hadamard_k  = true;
        p.hadamard_v  = true;
    } else if (kp.quant == context::KvQuantFormat::Fp8Group128Ue8m0 &&
               vp.quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
        p.codec       = KvCodecKind::K8V4;
        p.has_k_scale = true;
        p.has_v_scale = true;
        p.hadamard_k  = true;
        p.hadamard_v  = true;
    } else {
        require(false, op, "unsupported main_track KV quant combination");
    }
    if (p.has_k_scale || p.has_v_scale) {
        require(track.num_planes >= 4, op, "quantized main_track requires scale planes[2..3]");
        const auto& ksp = track.planes[2];
        const auto& vsp = track.planes[3];
        require(layer_idx < ksp.layers && layer_idx < vsp.layers, op,
                "scale plane layer_idx out of range");
        p.k_scale_off =
            ksp.offset_bytes + static_cast<std::size_t>(layer_idx) * ksp.layer_stride_bytes;
        p.v_scale_off =
            vsp.offset_bytes + static_cast<std::size_t>(layer_idx) * vsp.layer_stride_bytes;
    }
    return p;
}

} // namespace

ValidatedQsaPrepare
validate_qsa_prepare(const Tensor* p_query, const Tensor& p_key, const Tensor& p_value,
                     const Tensor* p_index_query, const Tensor& p_index_key,
                     const QsaKvPrepareParameters& kv_params, const Tensor* query_norm,
                     const Tensor* index_query_norm, const Tensor* positions,
                     const Tensor* valid_columns, const Tensor* table_rows,
                     const RaggedBatchView* ragged, const Tensor& rope_positions,
                     const QsaTailStateView& before, const PagedKvTrackView& main_track,
                     const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                     const QsaRawRecordWriteView& records, const Tensor* query_out,
                     const Tensor* index_query_out) {
    const bool has_q = (p_query != nullptr);
    const char* kOp  = has_q ? "qsa_prepare" : "qsa_prepare_kv";

    require(std::isfinite(kv_params.rms_epsilon) && kv_params.rms_epsilon > 0.0F, kOp,
            "rms_epsilon must be positive finite");
    require(std::isfinite(kv_params.rope_theta) && kv_params.rope_theta > 0.0F, kOp,
            "rope_theta must be positive finite");
    require(kv_params.rotary_dim == 64 && kv_params.rope_interleaved &&
                kv_params.rope_sections == std::array<std::uint32_t, 3>{11, 11, 10},
            kOp, "only rotary_dim=64 interleaved [11,11,10] M-RoPE is supported");
    require(kv_params.key_norm.data != nullptr && kv_params.key_norm.dtype == DType::BF16 &&
                kv_params.key_norm.is_contiguous() && kv_params.key_norm.ne[0] == kQsaHeadDim &&
                kv_params.key_norm.ne[1] == 1,
            kOp, "key_norm must be contiguous BF16 [256]");
    require(kv_params.index_key_norm.data != nullptr &&
                kv_params.index_key_norm.dtype == DType::BF16 &&
                kv_params.index_key_norm.is_contiguous() &&
                kv_params.index_key_norm.ne[0] == kQsaIndexHeadDim &&
                kv_params.index_key_norm.ne[1] == 1,
            kOp, "index_key_norm must be contiguous BF16 [128]");

    ValidatedQsaPrepare out{};
    out.has_queries = has_q;
    out.is_ragged   = (ragged != nullptr);

    if (ragged != nullptr) {
        require(ragged->total_tokens > 0 && ragged->num_seqs > 0, kOp, "invalid ragged batch");
        require(p_key.data != nullptr && p_key.dtype == DType::BF16 && p_key.is_contiguous() &&
                    p_key.ne[0] == kQsaHeadDim && p_key.ne[1] > 0 &&
                    p_key.ne[2] == ragged->total_tokens && p_key.ne[3] == 1,
                kOp, "ragged key must be BF16 [256, Hkv, N]");
        out.kv_heads = p_key.ne[1];
        out.tokens   = ragged->total_tokens;
        out.batch    = 1;
        out.num_seqs = ragged->num_seqs;
        require(p_value.data != nullptr && p_value.dtype == DType::BF16 &&
                    p_value.is_contiguous() && p_value.ne[0] == kQsaHeadDim &&
                    p_value.ne[1] == out.kv_heads && p_value.ne[2] == out.tokens &&
                    p_value.ne[3] == 1,
                kOp, "ragged value mismatch");
        require(p_index_key.data != nullptr && p_index_key.dtype == DType::BF16 &&
                    p_index_key.is_contiguous() && p_index_key.ne[0] == kQsaIndexHeadDim &&
                    p_index_key.ne[1] == out.tokens && p_index_key.ne[2] == 1 &&
                    p_index_key.ne[3] == 1,
                kOp, "ragged index_key must be BF16 [128, N]");
        require(rope_positions.data != nullptr && rope_positions.dtype == DType::I32 &&
                    rope_positions.is_contiguous() && rope_positions.ne[0] == out.tokens &&
                    (rope_positions.ne[1] == 1 || rope_positions.ne[1] == 3) &&
                    rope_positions.ne[2] == 1 && rope_positions.ne[3] == 1,
                kOp, "ragged rope_positions must be I32 [N] or [N, A] (A=1 or 3)");
        out.rope_axes = rope_positions.ne[1];
        if (has_q) {
            require(p_query->data != nullptr && p_query->dtype == DType::BF16 &&
                        p_query->is_contiguous() && p_query->ne[0] == kQsaHeadDim &&
                        p_query->ne[1] > 0 && (p_query->ne[1] % out.kv_heads) == 0 &&
                        p_query->ne[2] == out.tokens && p_query->ne[3] == 1,
                    kOp, "ragged query must be BF16 [256, Hq, N] with Hq % Hkv == 0");
            out.query_heads = p_query->ne[1];
            require(p_index_query && p_index_query->data != nullptr &&
                        p_index_query->dtype == DType::BF16 && p_index_query->is_contiguous() &&
                        p_index_query->ne[0] == kQsaIndexHeadDim &&
                        p_index_query->ne[1] == kQsaIndexHeads &&
                        p_index_query->ne[2] == out.tokens && p_index_query->ne[3] == 1,
                    kOp, "ragged index_query must be BF16 [128, 4, N]");
            require(query_out && query_out->data != nullptr && query_out->dtype == DType::BF16 &&
                        query_out->is_contiguous() && query_out->ne[0] == kQsaHeadDim &&
                        query_out->ne[1] == out.query_heads && query_out->ne[2] == out.tokens &&
                        query_out->ne[3] == 1,
                    kOp, "ragged query_out shape mismatch");
            require(index_query_out && index_query_out->data != nullptr &&
                        index_query_out->dtype == DType::BF16 && index_query_out->is_contiguous() &&
                        index_query_out->ne[0] == kQsaIndexHeadDim &&
                        index_query_out->ne[1] == kQsaIndexHeads &&
                        index_query_out->ne[2] == out.tokens && index_query_out->ne[3] == 1,
                    kOp, "ragged index_query_out shape mismatch");
        }
        if (records.raw_keys.data != nullptr) {
            require(records.raw_keys.dtype == DType::BF16 &&
                        records.raw_keys.ne[0] == kQsaIndexHeadDim &&
                        records.raw_keys.ne[1] == out.tokens && records.raw_keys.ne[2] == 1 &&
                        records.rope_positions.data != nullptr &&
                        records.rope_positions.dtype == DType::I32 &&
                        records.rope_positions.ne[0] == 3 &&
                        records.rope_positions.ne[1] == out.tokens &&
                        records.rope_positions.ne[2] == 1,
                    kOp, "ragged raw records mismatch");
            out.has_records = true;
            out.record_cols = out.tokens;
        }
    } else {
        require(p_key.data != nullptr && p_key.dtype == DType::BF16 && p_key.is_contiguous() &&
                    p_key.ne[0] == kQsaHeadDim && p_key.ne[1] > 0 && p_key.ne[2] > 0 &&
                    p_key.ne[3] > 0,
                kOp, "batched key must be BF16 [256, Hkv, T, B]");
        out.kv_heads = p_key.ne[1];
        out.tokens   = p_key.ne[2];
        out.batch    = p_key.ne[3];
        out.num_seqs = out.batch;
        require(p_value.data != nullptr && p_value.dtype == DType::BF16 &&
                    p_value.is_contiguous() && p_value.ne[0] == kQsaHeadDim &&
                    p_value.ne[1] == out.kv_heads && p_value.ne[2] == out.tokens &&
                    p_value.ne[3] == out.batch,
                kOp, "batched value mismatch");
        require(p_index_key.data != nullptr && p_index_key.dtype == DType::BF16 &&
                    p_index_key.is_contiguous() && p_index_key.ne[0] == kQsaIndexHeadDim &&
                    p_index_key.ne[1] == out.tokens && p_index_key.ne[2] == out.batch &&
                    p_index_key.ne[3] == 1,
                kOp, "batched index_key must be BF16 [128, T, B]");
        require(positions && positions->data != nullptr && positions->dtype == DType::I32 &&
                    positions->is_contiguous() && positions->ne[0] == out.tokens &&
                    positions->ne[1] == out.batch && positions->ne[2] == 1 &&
                    positions->ne[3] == 1,
                kOp, "positions must be I32 [T, B]");
        if (valid_columns && valid_columns->data != nullptr) {
            require(valid_columns->dtype == DType::I32 && valid_columns->is_contiguous() &&
                        valid_columns->ne[0] == out.batch && valid_columns->ne[1] == 1,
                    kOp, "valid_columns must be I32 [B]");
            out.has_valid_columns = true;
        }
        require(table_rows && table_rows->data != nullptr && table_rows->dtype == DType::I32 &&
                    table_rows->is_contiguous() && table_rows->ne[0] == out.batch &&
                    table_rows->ne[1] == 1,
                kOp, "table_rows must be I32 [B]");
        require(rope_positions.data != nullptr && rope_positions.dtype == DType::I32 &&
                    rope_positions.is_contiguous() && rope_positions.ne[0] == out.tokens &&
                    (rope_positions.ne[1] == 1 || rope_positions.ne[1] == 3) &&
                    rope_positions.ne[2] == out.batch && rope_positions.ne[3] == 1,
                kOp, "batched rope_positions must be I32 [T, A, B] with A=1 or 3");
        out.rope_axes = rope_positions.ne[1];
        if (has_q) {
            require(p_query->data != nullptr && p_query->dtype == DType::BF16 &&
                        p_query->is_contiguous() && p_query->ne[0] == kQsaHeadDim &&
                        p_query->ne[1] > 0 && (p_query->ne[1] % out.kv_heads) == 0 &&
                        p_query->ne[2] == out.tokens && p_query->ne[3] == out.batch,
                    kOp, "batched query must be BF16 [256, Hq, T, B] with Hq % Hkv == 0");
            out.query_heads = p_query->ne[1];
            require(p_index_query && p_index_query->data != nullptr &&
                        p_index_query->dtype == DType::BF16 && p_index_query->is_contiguous() &&
                        p_index_query->ne[0] == kQsaIndexHeadDim &&
                        p_index_query->ne[1] == kQsaIndexHeads &&
                        p_index_query->ne[2] == out.tokens && p_index_query->ne[3] == out.batch,
                    kOp, "batched index_query must be BF16 [128, 4, T, B]");
            require(query_out && query_out->data != nullptr && query_out->dtype == DType::BF16 &&
                        query_out->is_contiguous() && query_out->ne[0] == kQsaHeadDim &&
                        query_out->ne[1] == out.query_heads && query_out->ne[2] == out.tokens &&
                        query_out->ne[3] == out.batch,
                    kOp, "batched query_out shape mismatch");
            require(index_query_out && index_query_out->data != nullptr &&
                        index_query_out->dtype == DType::BF16 && index_query_out->is_contiguous() &&
                        index_query_out->ne[0] == kQsaIndexHeadDim &&
                        index_query_out->ne[1] == kQsaIndexHeads &&
                        index_query_out->ne[2] == out.tokens &&
                        index_query_out->ne[3] == out.batch,
                    kOp, "batched index_query_out shape mismatch");
        }
        if (records.raw_keys.data != nullptr) {
            require(records.raw_keys.dtype == DType::BF16 &&
                        records.raw_keys.ne[0] == kQsaIndexHeadDim &&
                        records.raw_keys.ne[1] > 0 && records.raw_keys.ne[2] == out.batch &&
                        records.raw_keys.ne[3] == 1 && records.rope_positions.data != nullptr &&
                        records.rope_positions.dtype == DType::I32 &&
                        records.rope_positions.ne[0] == 3 &&
                        records.rope_positions.ne[1] == records.raw_keys.ne[1] &&
                        records.rope_positions.ne[2] == out.batch &&
                        records.offsets.data != nullptr && records.offsets.dtype == DType::I32 &&
                        records.offsets.is_contiguous() && records.offsets.ne[0] == out.batch,
                    kOp, "batched raw records mismatch");
            out.has_records = true;
            out.record_cols = records.raw_keys.ne[1];
        }
    }

    if (has_q) {
        require(query_norm && query_norm->data != nullptr && query_norm->dtype == DType::BF16 &&
                    query_norm->is_contiguous() && query_norm->ne[0] == kQsaHeadDim,
                kOp, "query_norm must be BF16 [256]");
        require(index_query_norm && index_query_norm->data != nullptr &&
                    index_query_norm->dtype == DType::BF16 && index_query_norm->is_contiguous() &&
                    index_query_norm->ne[0] == kQsaIndexHeadDim,
                kOp, "index_query_norm must be BF16 [128]");
    }

    require(before.state.arena_base.data != nullptr && before.state.arena_base.bytes > 0 &&
                before.state.num_seqs == out.num_seqs &&
                before.layer_idx < before.raw_keys_field.layers &&
                before.layer_idx < before.first_rope_field.layers &&
                before.raw_keys_field.dtype == DType::BF16 &&
                before.raw_keys_field.per_layer_bytes >= kQsaIndexHeadDim * kQsaTailTokens * 2U &&
                before.first_rope_field.dtype == DType::I32 &&
                before.first_rope_field.per_layer_bytes >= 3U * sizeof(std::int32_t),
            kOp, "before tail state view invalid");

    out.main_kv = resolve_qsa_main_kv(main_track, layer_idx, out.kv_heads, kOp);
    require(index_track.arena_base.data != nullptr && index_track.arena_base.bytes > 0 &&
                index_track.block_tokens == 64 && index_track.num_planes >= 1 &&
                layer_idx < index_track.planes[0].layers &&
                index_track.planes[0].leading_extent == kQsaIndexHeadDim &&
                index_track.planes[0].dtype == DType::BF16 &&
                index_track.planes[0].quant == context::KvQuantFormat::None,
            kOp, "index_track must be 64-tok BF16 [128] paged track");
    out.index_key_off =
        index_track.planes[0].offset_bytes +
        static_cast<std::size_t>(layer_idx) * index_track.planes[0].layer_stride_bytes;
    out.index_max_pages = index_track.max_pages_per_seq;
    return out;
}

ValidatedQsaTailExtract
validate_qsa_tail_extract(const QsaTailStateView& before, const Tensor& raw_keys,
                          const Tensor& rope_positions, const Tensor* base_positions,
                          const Tensor* record_valid, const Tensor* accepted_columns,
                          const RaggedBatchView* ragged, const QsaTailStateView& after,
                          const Tensor* live_rows) {
    constexpr const char* kOp = "qsa_tail_extract";
    ValidatedQsaTailExtract out{};
    if (ragged != nullptr) {
        require(ragged->total_tokens > 0 && ragged->num_seqs > 0, kOp, "invalid ragged batch");
        require(raw_keys.data != nullptr && raw_keys.dtype == DType::BF16 &&
                    raw_keys.ne[0] == kQsaIndexHeadDim && raw_keys.ne[1] == ragged->total_tokens &&
                    raw_keys.ne[2] == 1 && raw_keys.ne[3] == 1,
                kOp, "ragged raw_keys must be BF16 [128, N]");
        require(rope_positions.data != nullptr && rope_positions.dtype == DType::I32 &&
                    rope_positions.ne[0] == 3 && rope_positions.ne[1] == ragged->total_tokens &&
                    rope_positions.ne[2] == 1 && rope_positions.ne[3] == 1,
                kOp, "ragged rope_positions must be I32 [3, N]");
        out = {ragged->num_seqs, ragged->total_tokens, true, false};
    } else {
        require(raw_keys.data != nullptr && raw_keys.dtype == DType::BF16 &&
                    raw_keys.ne[0] == kQsaIndexHeadDim && raw_keys.ne[1] > 0 &&
                    raw_keys.ne[2] > 0 && raw_keys.ne[3] == 1,
                kOp, "batched raw_keys must be BF16 [128, R, B]");
        const auto R = raw_keys.ne[1];
        const auto B = raw_keys.ne[2];
        require(rope_positions.data != nullptr && rope_positions.dtype == DType::I32 &&
                    rope_positions.ne[0] == 3 && rope_positions.ne[1] == R &&
                    rope_positions.ne[2] == B && rope_positions.ne[3] == 1,
                kOp, "batched rope_positions must be I32 [3, R, B]");
        require(base_positions && record_valid && accepted_columns &&
                    base_positions->data != nullptr && record_valid->data != nullptr &&
                    accepted_columns->data != nullptr && base_positions->dtype == DType::I32 &&
                    base_positions->ne[0] == B && record_valid->dtype == DType::I32 &&
                    record_valid->ne[0] == B && accepted_columns->dtype == DType::I32 &&
                    accepted_columns->ne[0] == B,
                kOp, "batched metadata tensors must be I32 [B]");
        const bool has_lr = (live_rows != nullptr && live_rows->data != nullptr);
        if (has_lr) {
            require(live_rows->dtype == DType::I32 && live_rows->is_contiguous() &&
                        live_rows->ne[0] == B && live_rows->ne[1] == 1,
                    kOp, "live_rows must be I32 [B]");
        }
        out = {B, R, false, has_lr};
    }

    for (const auto* sv : {&before, &after}) {
        require(sv->state.arena_base.data != nullptr && sv->state.arena_base.bytes > 0 &&
                    sv->state.num_seqs == out.batch &&
                    sv->layer_idx < sv->raw_keys_field.layers &&
                    sv->layer_idx < sv->first_rope_field.layers &&
                    sv->raw_keys_field.dtype == DType::BF16 &&
                    sv->raw_keys_field.per_layer_bytes >= kQsaIndexHeadDim * kQsaTailTokens * 2U &&
                    sv->first_rope_field.dtype == DType::I32 &&
                    sv->first_rope_field.per_layer_bytes >= 3U * sizeof(std::int32_t),
                kOp, "tail state view invalid");
    }
    require(after.state.dst_offsets.data != nullptr &&
                after.state.dst_offsets.dtype == DType::I64 &&
                after.state.dst_offsets.ne[0] == out.batch,
            kOp, "after.dst_offsets invalid");
    return out;
}

namespace {
int union_waves(AttentionHeadGeometry g) { return g.query_heads / g.kv_heads <= 8 ? 2 : 1; }
} // namespace

QsaSparsePlan plan_qsa_sparse_gqa(AttentionHeadGeometry g, bool quantized, int batch, int tokens,
                                  int segments, int sms) {
    QsaSparsePlan plan{};
    const int ratio = g.query_heads / g.kv_heads;
    if (ratio != 4 && ratio != 6 && ratio != 8 && ratio != 12) { return plan; }

    int partial_slots = 0;
    const int q       = batch * tokens;
    const int tiles   = batch * div_up(tokens, 8);
    if (tokens >= 8 && tiles * g.kv_heads >= 16) {
        // Reserve an extra boundary tile per ragged segment, but base the
        // split budget on packed tiles so padding cannot suppress splitting.
        plan.max_tiles = tiles + segments;
        plan.union_splits =
            std::clamp(sms * union_waves(g) / (tiles * g.kv_heads), 1, kQsaMaxUnionSplits);
        if (segments && plan.union_splits == 1) {
            plan.pool_splits = std::max(1, 2 * sms / g.kv_heads);
        }
        partial_slots   = plan.union_splits > 1 ? q * plan.union_splits : plan.pool_splits;
        plan.meta_bytes = plan.max_tiles * kQsaUnionTileMaxBytes + sizeof(QsaScheduleHeader) +
                          q * sizeof(int) * (plan.union_splits > 1 ? 2 : 1);
    } else {
        // Split-D targets three waves. Compact kernels can round up to the
        // next whole split per row without exceeding four resident CTAs/SM.
        const int waves = ratio == 8 ? 3 : 2;
        const int raw   = std::max(1, sms * waves / g.kv_heads);
        if (q == 1) {
            const int want   = ratio != 8  ? 4 * sms / g.kv_heads
                               : sms <= 64 ? sms / g.kv_heads
                               : quantized ? 32
                                           : 64;
            plan.pool_splits = std::clamp(want, 1, 64);
        } else if (q <= kQsaWarpPoolLimit) {
            const int target =
                ratio == 8 ? raw : div_up((q <= 8 ? 2 : 3) * sms, g.kv_heads) + q - 1;
            plan.pool_splits = std::min(q * kQsaPoolSplitCap,
                                        std::max(target, q + std::min(raw, kQsaPoolSplitCap)));
        } else {
            // One primary worker per row plus one shared wave budget for stragglers.
            plan.pool_splits = q + raw;
            plan.meta_bytes  = sizeof(QsaScheduleHeader) + q * sizeof(QsaSplitRow) +
                              plan.pool_splits * sizeof(int);
        }
        partial_slots = plan.pool_splits;
    }

    const std::size_t heads = static_cast<std::size_t>(partial_slots) * g.query_heads;
    plan.acc_bytes          = heads * kQsaHeadDim * sizeof(float);
    plan.ml_bytes           = heads * 2 * sizeof(float);
    return plan;
}

std::size_t compute_qsa_sparse_gqa_workspace_bytes(AttentionHeadGeometry g,
                                                   const AttentionKvFormat& fmt, int batch,
                                                   int min_tokens, int max_tokens, int max_segments,
                                                   int sms) {
    require(g.head_dim == kQsaHeadDim && g.query_heads > 0 && g.kv_heads > 0 &&
                (g.query_heads % g.kv_heads) == 0,
            "qsa_sparse_gqa_workspace_capacity_bytes",
            "requires head_dim=256 and positive Hq % Hkv == 0");

    // Within each regime all allocations are monotone. Check the right edge before
    // switching to Union, and the last token at each Union split depth.
    std::size_t peak = 0;
    auto check       = [&](int t) {
        if (t < min_tokens || t > max_tokens) { return; }
        const auto p = plan_qsa_sparse_gqa(g, fmt.k_quant != context::KvQuantFormat::None, batch, t,
                                                 max_segments, sms);
        peak         = std::max(peak, align_up<256U>(p.meta_bytes) + align_up<256U>(p.acc_bytes) +
                                                align_up<256U>(p.ml_bytes));
    };
    check(max_tokens);
    check(1);
    check(kQsaWarpPoolLimit / batch);
    check(std::max(7, (15 / g.kv_heads / batch) * 8));
    for (int splits = 2; splits <= kQsaMaxUnionSplits; ++splits) {
        check(8 * (sms * union_waves(g) / g.kv_heads / batch / splits));
    }
    return peak;
}

ValidatedQsaSparseGqa
validate_qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                        const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                        const Tensor* positions, const Tensor* valid_columns,
                        const Tensor* table_rows, const RaggedBatchView* ragged,
                        const SparseBlockSelection& selected, AttentionHeadGeometry geometry,
                        const Tensor& out) {
    constexpr const char* kOp = "qsa_sparse_gqa";
    require(geometry.head_dim == kQsaHeadDim && geometry.query_heads > 0 &&
                geometry.kv_heads > 0 && (geometry.query_heads % geometry.kv_heads) == 0,
            kOp, "requires head_dim=256 and positive Hq % Hkv == 0");

    ValidatedQsaSparseGqa v{};
    v.geometry  = geometry;
    v.is_ragged = (ragged != nullptr);
    if (ragged != nullptr) {
        require(ragged->total_tokens > 0 && ragged->num_seqs > 0, kOp, "invalid ragged batch");
        require(query.data != nullptr && query.dtype == DType::BF16 && query.is_contiguous() &&
                    query.ne[0] == kQsaHeadDim && query.ne[1] == geometry.query_heads &&
                    query.ne[2] == ragged->total_tokens && query.ne[3] == 1,
                kOp, "ragged query must be BF16 [256, Hq, N]");
        require(output_gate.data != nullptr && output_gate.dtype == DType::BF16 &&
                    output_gate.is_contiguous() && output_gate.ne[0] == kQsaHeadDim &&
                    output_gate.ne[1] == geometry.query_heads &&
                    output_gate.ne[2] == ragged->total_tokens && output_gate.ne[3] == 1,
                kOp, "ragged output_gate shape mismatch");
        require(out.data != nullptr && out.dtype == DType::BF16 && out.is_contiguous() &&
                    out.ne[0] == kQsaHeadDim && out.ne[1] == geometry.query_heads &&
                    out.ne[2] == ragged->total_tokens && out.ne[3] == 1,
                kOp, "ragged out shape mismatch");
        require(selected.block_ids.data != nullptr && selected.block_ids.dtype == DType::I32 &&
                    selected.block_ids.is_contiguous() && selected.block_ids.ne[0] > 0 &&
                    selected.block_ids.ne[1] == ragged->total_tokens &&
                    selected.block_ids.ne[2] == 1 && selected.block_counts.data != nullptr &&
                    selected.block_counts.dtype == DType::I32 &&
                    selected.block_counts.is_contiguous() &&
                    selected.block_counts.ne[0] == ragged->total_tokens &&
                    selected.block_counts.ne[1] == 1,
                kOp, "ragged selected blocks mismatch");
        v.tokens   = ragged->total_tokens;
        v.batch    = 1;
        v.num_seqs = ragged->num_seqs;
        v.top_k    = selected.block_ids.ne[0];
    } else {
        require(query.data != nullptr && query.dtype == DType::BF16 && query.is_contiguous() &&
                    query.ne[0] == kQsaHeadDim && query.ne[1] == geometry.query_heads &&
                    query.ne[2] > 0 && query.ne[3] > 0,
                kOp, "batched query must be BF16 [256, Hq, T, B]");
        const auto T = query.ne[2];
        const auto B = query.ne[3];
        require(output_gate.data != nullptr && output_gate.dtype == DType::BF16 &&
                    output_gate.is_contiguous() && output_gate.ne[0] == kQsaHeadDim &&
                    output_gate.ne[1] == geometry.query_heads && output_gate.ne[2] == T &&
                    output_gate.ne[3] == B,
                kOp, "batched output_gate shape mismatch");
        require(out.data != nullptr && out.dtype == DType::BF16 && out.is_contiguous() &&
                    out.ne[0] == kQsaHeadDim && out.ne[1] == geometry.query_heads &&
                    out.ne[2] == T && out.ne[3] == B,
                kOp, "batched out shape mismatch");
        require(positions && positions->data != nullptr && positions->dtype == DType::I32 &&
                    positions->is_contiguous() && positions->ne[0] == T && positions->ne[1] == B &&
                    positions->ne[2] == 1 && positions->ne[3] == 1,
                kOp, "positions must be I32 [T, B]");
        if (valid_columns && valid_columns->data != nullptr) {
            require(valid_columns->dtype == DType::I32 && valid_columns->is_contiguous() &&
                        valid_columns->ne[0] == B && valid_columns->ne[1] == 1,
                    kOp, "valid_columns must be I32 [B]");
            v.has_valid_columns = true;
        }
        require(table_rows && table_rows->data != nullptr && table_rows->dtype == DType::I32 &&
                    table_rows->is_contiguous() && table_rows->ne[0] == B &&
                    table_rows->ne[1] == 1,
                kOp, "table_rows must be I32 [B]");
        require(selected.block_ids.data != nullptr && selected.block_ids.dtype == DType::I32 &&
                    selected.block_ids.is_contiguous() && selected.block_ids.ne[0] > 0 &&
                    selected.block_ids.ne[1] == T && selected.block_ids.ne[2] == B &&
                    selected.block_ids.ne[3] == 1 && selected.block_counts.data != nullptr &&
                    selected.block_counts.dtype == DType::I32 &&
                    selected.block_counts.is_contiguous() && selected.block_counts.ne[0] == T &&
                    selected.block_counts.ne[1] == B && selected.block_counts.ne[2] == 1,
                kOp, "batched selected blocks mismatch");
        v.tokens   = T;
        v.batch    = B;
        v.num_seqs = B;
        v.top_k    = selected.block_ids.ne[0];
    }
    v.main_kv = resolve_qsa_main_kv(main_track, layer_idx, geometry.kv_heads, kOp);
    return v;
}

} // namespace ninfer::ops::common
