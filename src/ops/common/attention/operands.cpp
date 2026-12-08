#include "ops/common/attention/operands.h"

#include "ops/common/base/operands.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

void require(bool cond, const char* op_name, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string(op_name) + ": " + msg); }
}

bool is_power_of_two(std::uint32_t v) noexcept { return v > 0U && std::has_single_bit(v); }

bool is_bf16_3d_padded(const Tensor& t, std::int32_t d0, std::int32_t d1, std::int32_t d2,
                       std::int32_t exec_device) noexcept {
    if (t.dtype != DType::BF16 || t.device_id != exec_device || t.data == nullptr) { return false; }
    if (t.ne[0] != d0 || t.ne[1] != d1 || t.ne[2] != d2 || t.ne[3] != 1) { return false; }
    if (t.nb[0] != 2) { return false; }
    if (t.nb[1] != static_cast<std::int64_t>(d0) * 2) { return false; }
    const std::int64_t min_tok_stride = static_cast<std::int64_t>(d0) * static_cast<std::int64_t>(d1) * 2;
    if (t.nb[2] < min_tok_stride || (t.nb[2] % 2) != 0) { return false; }
    return true;
}

void check_geometry_common(AttentionHeadGeometry g, const char* op_name) {
    require(g.valid(), op_name, "invalid AttentionHeadGeometry (head_dim/query_heads/kv_heads)");
    require(g.head_dim >= 16 && g.head_dim <= 256 && (g.head_dim % 8) == 0, op_name,
            "head_dim must be a multiple of 8 in [16, 256]");
}

void check_16b_aligned(const Tensor& t, const char* op_name, const char* name) {
    if (t.data != nullptr) {
        require((reinterpret_cast<std::uintptr_t>(t.data) & 15U) == 0U, op_name,
                (std::string(name) + " must be 16-byte aligned").c_str());
    }
}

void check_disjoint_arena(const Tensor& t, const MemorySpan& arena, const char* op_name,
                          const char* name) {
    if (t.data != nullptr && arena.data != nullptr && arena.bytes > 0) {
        require(!ranges_overlap(t.data, t.bytes(), arena.data, arena.bytes), op_name,
                (std::string(name) + " must not overlap KV/State arena").c_str());
    }
}

} // namespace

float resolve_attention_scale(AttentionHeadGeometry geometry, float requested_scale,
                              const char* op_name) {
    check_geometry_common(geometry, op_name);
    if (requested_scale == 0.0F) {
        return 1.0F / std::sqrt(static_cast<float>(geometry.head_dim));
    }
    check_positive_finite(requested_scale, "scale", op_name);
    return requested_scale;
}

KvCodecKind classify_kv_codec(const AttentionKvFormat& fmt, AttentionHeadGeometry geometry,
                              const char* op_name) {
    check_geometry_common(geometry, op_name);
    require(is_power_of_two(fmt.block_tokens) && fmt.block_tokens >= 16U &&
                fmt.block_tokens <= 256U,
            op_name, "block_tokens must be a power of two in [16, 256]");
    if (fmt.hadamard_k || fmt.hadamard_v) {
        require(geometry.head_dim == 256, op_name, "Hadamard KV rotation requires head_dim == 256");
    }

    using Q = context::KvQuantFormat;
    if (fmt.k_quant == Q::None && fmt.v_quant == Q::None) {
        if (fmt.v_unquantized_dtype == DType::FP16) { return KvCodecKind::Bf16F16; }
        if (fmt.v_unquantized_dtype == DType::BF16) { return KvCodecKind::Bf16Bf16; }
        require(false, op_name, "unquantized V dtype must be FP16 or BF16");
    }
    if (fmt.k_quant == Q::Int8Group64F16 && fmt.v_quant == Q::Int8Group64F16) {
        require((geometry.head_dim % 64) == 0, op_name, "Int8Group64 requires head_dim % 64 == 0");
        return KvCodecKind::Int8G64;
    }
    if (fmt.k_quant == Q::Fp8Group128Ue8m0 && fmt.v_quant == Q::Fp8Group128Ue8m0) {
        require((geometry.head_dim % 128) == 0, op_name,
                "Fp8Group128 requires head_dim % 128 == 0");
        return KvCodecKind::Fp8G128;
    }
    if (fmt.k_quant == Q::Nvfp4Group16Ue4m3 && fmt.v_quant == Q::Nvfp4Group16Ue4m3) {
        require((geometry.head_dim % 16) == 0, op_name, "Nvfp4Group16 requires head_dim % 16 == 0");
        return KvCodecKind::Nvfp4G16;
    }
    if (fmt.k_quant == Q::Fp8Group128Ue8m0 && fmt.v_quant == Q::Nvfp4Group16Ue4m3) {
        require((geometry.head_dim % 128) == 0, op_name, "K8V4 requires head_dim % 128 == 0");
        return KvCodecKind::K8V4;
    }
    throw std::invalid_argument(std::string(op_name) + ": unsupported K/V quant format combination");
}

ResolvedKvPlanes validate_paged_kv_track(const PagedKvTrackView& track, std::uint32_t layer_idx,
                                         AttentionHeadGeometry geometry,
                                         const AttentionMathOptions& opts,
                                         std::int32_t exec_device, const char* op_name) {
    require(track.arena_base.data != nullptr && track.arena_base.bytes > 0, op_name,
            "PagedKvTrackView arena_base must be non-empty");
    const bool host_direct = track.residency == context::TrackResidency::HostDirect;
    if (!host_direct) {
        require(track.arena_base.device_id == exec_device, op_name,
                "DeviceResident PagedKvTrackView arena_base device mismatch");
    }
    require(track.page_table.data != nullptr && track.page_table.is_contiguous() &&
                track.page_table.device_id == exec_device,
            op_name, "PagedKvTrackView page_table must be contiguous on execution device");
    const DType expected_pt_dtype = host_direct ? DType::I64 : DType::I32;
    require(track.page_table.dtype == expected_pt_dtype, op_name,
            "PagedKvTrackView page_table dtype mismatch (I32 for DeviceResident, I64 for HostDirect)");
    require(track.max_pages_per_seq > 0U &&
                track.page_table.ne[0] == static_cast<std::int32_t>(track.max_pages_per_seq) &&
                track.page_table.ne[1] >= 1 && track.page_table.ne[2] == 1 &&
                track.page_table.ne[3] == 1,
            op_name, "PagedKvTrackView page_table shape must be [max_pages_per_seq, num_rows]");
    require(track.cp_size >= 1U && track.cp_rank < track.cp_size, op_name,
            "PagedKvTrackView invalid cp_rank/cp_size");
    require(track.num_planes >= 2U && track.num_planes <= kMaxPagedTrackPlanes, op_name,
            "PagedKvTrackView must have at least 2 planes (K, V)");
    if (opts.sliding_window > 0U && track.sliding_window_blocks > 0U) {
        const std::uint64_t capacity_tokens =
            static_cast<std::uint64_t>(track.sliding_window_blocks) * track.block_tokens *
            track.cp_size;
        require(capacity_tokens >= opts.sliding_window, op_name,
                "PagedKvTrackView sliding_window_blocks capacity smaller than opts.sliding_window");
    }

    const AttentionKvFormat fmt = kv_format_from_track(track, opts.hadamard_k, opts.hadamard_v);
    const KvCodecKind codec     = classify_kv_codec(fmt, geometry, op_name);

    const auto& kp = track.planes[0];
    const auto& vp = track.planes[1];
    require(layer_idx < kp.layers && layer_idx < vp.layers, op_name, "layer_idx out of range");
    require(kp.head_extent == static_cast<std::uint32_t>(geometry.kv_heads) &&
                vp.head_extent == static_cast<std::uint32_t>(geometry.kv_heads),
            op_name, "PagedKvTrackView plane head_extent must match geometry.kv_heads");

    ResolvedKvPlanes out{};
    out.codec        = codec;
    out.k_data_off   = kp.offset_bytes + static_cast<std::size_t>(layer_idx) * kp.layer_stride_bytes;
    out.v_data_off   = vp.offset_bytes + static_cast<std::size_t>(layer_idx) * vp.layer_stride_bytes;
    out.host_direct  = host_direct;
    out.hadamard_k   = opts.hadamard_k;
    out.hadamard_v   = opts.hadamard_v;
    out.block_tokens = track.block_tokens;
    out.max_pages    = track.max_pages_per_seq;
    out.swa_blocks   = track.sliding_window_blocks;
    out.cp_rank      = track.cp_rank;
    out.cp_size      = track.cp_size;

    const bool k_quantized = fmt.k_quant != context::KvQuantFormat::None;
    const bool v_quantized = fmt.v_quant != context::KvQuantFormat::None;
    if (k_quantized || v_quantized) {
        require(track.num_planes >= 4U, op_name,
                "quantized PagedKvTrackView must expose K/V scale planes at planes[2..3]");
        const auto& ksp = track.planes[2];
        const auto& vsp = track.planes[3];
        require(layer_idx < ksp.layers && layer_idx < vsp.layers, op_name,
                "layer_idx out of range for scale planes");
        out.has_k_scale = k_quantized;
        out.has_v_scale = v_quantized;
        out.k_scale_off =
            ksp.offset_bytes + static_cast<std::size_t>(layer_idx) * ksp.layer_stride_bytes;
        out.v_scale_off =
            vsp.offset_bytes + static_cast<std::size_t>(layer_idx) * vsp.layer_stride_bytes;
    }
    return out;
}

void validate_math_options(const AttentionMathOptions& opts, AttentionHeadGeometry geometry,
                           std::int32_t tokens, std::int32_t batch, bool is_ragged,
                           std::int32_t exec_device, const Tensor& out, const char* op_name) {
    if (opts.logit_softcap != 0.0F) {
        check_positive_finite(opts.logit_softcap, "logit_softcap", op_name);
    }
    if (opts.sinks != nullptr) {
        const Tensor& s = *opts.sinks;
        require(s.data != nullptr && s.is_contiguous() && s.device_id == exec_device &&
                    (s.dtype == DType::FP32 || s.dtype == DType::BF16),
                op_name, "sinks must be contiguous Device FP32 or BF16");
        require(s.ne[0] == geometry.query_heads && s.ne[1] == 1 && s.ne[2] == 1 && s.ne[3] == 1,
                op_name, "sinks shape must be [Hq]");
        check_disjoint(s, out, "sinks/out", op_name);
    }
    if (opts.output_gate != nullptr) {
        const Tensor& g = *opts.output_gate;
        check_contiguous_dtype(g, DType::BF16, "output_gate", exec_device, op_name, false);
        if (is_ragged) {
            require(g.ne[0] == geometry.head_dim && g.ne[1] == geometry.query_heads &&
                        g.ne[2] == tokens && g.ne[3] == 1,
                    op_name, "output_gate ragged shape must be [D, Hq, N]");
        } else {
            require(g.ne[0] == geometry.head_dim && g.ne[1] == geometry.query_heads &&
                        g.ne[2] == tokens && g.ne[3] == batch,
                    op_name, "output_gate batched shape must be [D, Hq, W, B]");
        }
        check_disjoint(g, out, "output_gate/out", op_name);
    }
    if (opts.lse_out != nullptr) {
        const Tensor& lse = *opts.lse_out;
        check_contiguous_dtype(lse, DType::FP32, "lse_out", exec_device, op_name, false);
        if (is_ragged) {
            require(lse.ne[0] == geometry.query_heads && lse.ne[1] == tokens && lse.ne[2] == 1 &&
                        lse.ne[3] == 1,
                    op_name, "lse_out ragged shape must be [Hq, N]");
        } else {
            require(lse.ne[0] == geometry.query_heads && lse.ne[1] == tokens &&
                        lse.ne[2] == batch && lse.ne[3] == 1,
                    op_name, "lse_out batched shape must be [Hq, W, B]");
        }
        check_disjoint(lse, out, "lse_out/out", op_name);
    }
}

ValidatedDenseOperands validate_dense_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                                AttentionHeadGeometry geometry, const Tensor& out,
                                                const AttentionMathOptions& opts,
                                                std::int32_t exec_device, const char* op_name) {
    const float scale = resolve_attention_scale(geometry, opts.scale, op_name);
    require(opts.sliding_window == 0U && !opts.hadamard_k && !opts.hadamard_v, op_name,
            "stateless dense/packed attention does not accept paged sliding_window or KV Hadamard");
    const std::int32_t tokens = q.ne[2];
    require(tokens > 0, op_name, "token count T must be positive");
    require(is_bf16_3d_padded(q, geometry.head_dim, geometry.query_heads, tokens, exec_device),
            op_name, "q must be BF16 [D, Hq, T] with contiguous D/Hq");
    require(is_bf16_3d_padded(k, geometry.head_dim, geometry.kv_heads, tokens, exec_device),
            op_name, "k must be BF16 [D, Hkv, T] with contiguous D/Hkv");
    require(is_bf16_3d_padded(v, geometry.head_dim, geometry.kv_heads, tokens, exec_device),
            op_name, "v must be BF16 [D, Hkv, T] with contiguous D/Hkv");
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, op_name, false);
    require(out.ne[0] == geometry.head_dim && out.ne[1] == geometry.query_heads &&
                out.ne[2] == tokens && out.ne[3] == 1,
            op_name, "out shape must be contiguous BF16 [D, Hq, T]");
    check_disjoint(q, out, "q/out", op_name);
    check_disjoint(k, out, "k/out", op_name);
    check_disjoint(v, out, "v/out", op_name);
    validate_math_options(opts, geometry, tokens, 1, true, exec_device, out, op_name);
    return ValidatedDenseOperands{
        .tokens   = tokens,
        .q_stride = static_cast<std::int64_t>(q.nb[2] / 2),
        .k_stride = static_cast<std::int64_t>(k.nb[2] / 2),
        .v_stride = static_cast<std::int64_t>(v.nb[2] / 2),
        .scale    = scale,
    };
}

ValidatedDenseOperands validate_packed_varlen_attention(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& cu_seqlens,
    AttentionHeadGeometry geometry, const Tensor& out, const AttentionMathOptions& opts,
    std::int32_t exec_device, std::int32_t& out_segments) {
    constexpr const char* kOp = "packed_attention";
    const auto base = validate_dense_attention(q, k, v, geometry, out, opts, exec_device, kOp);
    check_contiguous_dtype(cu_seqlens, DType::I32, "cu_seqlens", exec_device, kOp, false);
    require(cu_seqlens.ne[0] >= 2 && cu_seqlens.ne[1] == 1 && cu_seqlens.ne[2] == 1 &&
                cu_seqlens.ne[3] == 1,
            kOp, "cu_seqlens must be contiguous I32 [S + 1] with S >= 1");
    out_segments = cu_seqlens.ne[0] - 1;
    require(out_segments <= base.tokens, kOp, "segment count S cannot exceed total tokens T");
    check_disjoint(cu_seqlens, out, "cu_seqlens/out", kOp);
    return base;
}

ValidatedDenseOperands validate_packed_uniform_attention(const Tensor& q, const Tensor& k,
                                                         const Tensor& v,
                                                         std::int32_t segment_length,
                                                         AttentionHeadGeometry geometry,
                                                         const Tensor& out,
                                                         const AttentionMathOptions& opts,
                                                         std::int32_t exec_device) {
    constexpr const char* kOp = "packed_attention(uniform)";
    const auto base = validate_dense_attention(q, k, v, geometry, out, opts, exec_device, kOp);
    require(segment_length > 0 && (base.tokens % segment_length) == 0, kOp,
            "segment_length must be positive and evenly divide T");
    return base;
}

ValidatedCausalBatchedOperands validate_causal_paged_batched(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
    const Tensor& valid_columns, const Tensor& table_rows, AttentionHeadGeometry geometry,
    const PagedKvTrackView& track, std::uint32_t layer_idx, const Tensor& out,
    const AttentionMathOptions& opts, std::int32_t exec_device) {
    constexpr const char* kOp = "causal_paged_attention(batched)";
    const float scale         = resolve_attention_scale(geometry, opts.scale, kOp);
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, kOp, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    require(q.ne[0] == geometry.head_dim && q.ne[1] == geometry.query_heads && width >= 1 &&
                batch >= 1,
            kOp, "q shape must be [D, Hq, W, B]");
    require(out.ne[0] == geometry.head_dim && out.ne[1] == geometry.query_heads &&
                out.ne[2] == width && out.ne[3] == batch,
            kOp, "out shape must match q [D, Hq, W, B]");
    check_16b_aligned(q, kOp, "q");
    check_16b_aligned(out, kOp, "out");

    const bool has_k = k.data != nullptr;
    const bool has_v = v.data != nullptr;
    require(has_k == has_v, kOp, "k and v must either both be provided (append) or both empty (cached)");
    if (has_k) {
        check_contiguous_dtype(k, DType::BF16, "k", exec_device, kOp, false);
        check_contiguous_dtype(v, DType::BF16, "v", exec_device, kOp, false);
        require(k.ne[0] == geometry.head_dim && k.ne[1] == geometry.kv_heads &&
                    k.ne[2] == width && k.ne[3] == batch,
                kOp, "k shape must be [D, Hkv, W, B]");
        require(v.ne[0] == geometry.head_dim && v.ne[1] == geometry.kv_heads &&
                    v.ne[2] == width && v.ne[3] == batch,
                kOp, "v shape must be [D, Hkv, W, B]");
        check_16b_aligned(k, kOp, "k");
        check_16b_aligned(v, kOp, "v");
        check_disjoint(k, out, "k/out", kOp);
        check_disjoint(v, out, "v/out", kOp);
    }

    check_contiguous_dtype(positions, DType::I32, "positions", exec_device, kOp, false);
    require(positions.ne[0] == width && positions.ne[1] == batch && positions.ne[2] == 1 &&
                positions.ne[3] == 1,
            kOp, "positions shape must be [W, B]");

    const bool masked = valid_columns.data != nullptr;
    if (masked) {
        check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", exec_device, kOp, false);
        require(valid_columns.ne[0] == batch && valid_columns.ne[1] == 1 &&
                    valid_columns.ne[2] == 1 && valid_columns.ne[3] == 1,
                kOp, "valid_columns shape must be [B]");
        check_disjoint(valid_columns, out, "valid_columns/out", kOp);
    }

    check_contiguous_dtype(table_rows, DType::I32, "table_rows", exec_device, kOp, false);
    require(table_rows.ne[0] == batch && table_rows.ne[1] == 1 && table_rows.ne[2] == 1 &&
                table_rows.ne[3] == 1,
            kOp, "table_rows shape must be [B]");

    const auto kv = validate_paged_kv_track(track, layer_idx, geometry, opts, exec_device, kOp);
    check_disjoint(q, out, "q/out", kOp);
    check_disjoint(positions, out, "positions/out", kOp);
    check_disjoint(table_rows, out, "table_rows/out", kOp);
    check_disjoint(track.page_table, out, "page_table/out", kOp);
    check_disjoint_arena(out, track.arena_base, kOp, "out");
    check_disjoint_arena(q, track.arena_base, kOp, "q");
    if (has_k) {
        check_disjoint_arena(k, track.arena_base, kOp, "k");
        check_disjoint_arena(v, track.arena_base, kOp, "v");
    }
    validate_math_options(opts, geometry, width, batch, false, exec_device, out, kOp);
    return ValidatedCausalBatchedOperands{
        .width      = width,
        .batch      = batch,
        .appends_kv = has_k,
        .masked     = masked,
        .scale      = scale,
        .kv         = kv,
    };
}

ValidatedCausalRaggedOperands validate_causal_paged_ragged(
    const Tensor& q, const Tensor& k, const Tensor& v, const RaggedBatchView& batch,
    AttentionHeadGeometry geometry, const PagedKvTrackView& track, std::uint32_t layer_idx,
    const Tensor& out, const AttentionMathOptions& opts, std::int32_t exec_device) {
    constexpr const char* kOp = "causal_paged_attention(ragged)";
    const float scale         = resolve_attention_scale(geometry, opts.scale, kOp);
    require(batch.num_seqs >= 1 && batch.total_tokens >= 1 && batch.max_seqlen >= 1 &&
                batch.max_seqlen <= batch.total_tokens,
            kOp, "invalid RaggedBatchView counts");
    check_contiguous_dtype(batch.cu_seqlens, DType::I32, "batch.cu_seqlens", exec_device, kOp,
                           false);
    check_contiguous_dtype(batch.table_rows, DType::I32, "batch.table_rows", exec_device, kOp,
                           false);
    check_contiguous_dtype(batch.positions, DType::I32, "batch.positions", exec_device, kOp, false);
    require(batch.cu_seqlens.ne[0] == batch.num_seqs + 1 && batch.cu_seqlens.ne[1] == 1 &&
                batch.cu_seqlens.ne[2] == 1 && batch.cu_seqlens.ne[3] == 1,
            kOp, "batch.cu_seqlens shape must be [num_seqs + 1]");
    require(batch.table_rows.ne[0] == batch.num_seqs && batch.table_rows.ne[1] == 1 &&
                batch.table_rows.ne[2] == 1 && batch.table_rows.ne[3] == 1,
            kOp, "batch.table_rows shape must be [num_seqs]");
    require(batch.positions.ne[0] == batch.total_tokens && batch.positions.ne[1] == 1 &&
                batch.positions.ne[2] == 1 && batch.positions.ne[3] == 1,
            kOp, "batch.positions shape must be [total_tokens]");

    check_contiguous_dtype(q, DType::BF16, "q", exec_device, kOp, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    require(q.ne[0] == geometry.head_dim && q.ne[1] == geometry.query_heads &&
                q.ne[2] == batch.total_tokens && q.ne[3] == 1,
            kOp, "q shape must be [D, Hq, total_tokens]");
    require(out.ne[0] == geometry.head_dim && out.ne[1] == geometry.query_heads &&
                out.ne[2] == batch.total_tokens && out.ne[3] == 1,
            kOp, "out shape must be [D, Hq, total_tokens]");
    check_16b_aligned(q, kOp, "q");
    check_16b_aligned(out, kOp, "out");

    const bool has_k = k.data != nullptr;
    const bool has_v = v.data != nullptr;
    require(has_k == has_v, kOp, "k and v must either both be provided or both empty");
    if (has_k) {
        check_contiguous_dtype(k, DType::BF16, "k", exec_device, kOp, false);
        check_contiguous_dtype(v, DType::BF16, "v", exec_device, kOp, false);
        require(k.ne[0] == geometry.head_dim && k.ne[1] == geometry.kv_heads &&
                    k.ne[2] == batch.total_tokens && k.ne[3] == 1,
                kOp, "k shape must be [D, Hkv, total_tokens]");
        require(v.ne[0] == geometry.head_dim && v.ne[1] == geometry.kv_heads &&
                    v.ne[2] == batch.total_tokens && v.ne[3] == 1,
                kOp, "v shape must be [D, Hkv, total_tokens]");
        check_16b_aligned(k, kOp, "k");
        check_16b_aligned(v, kOp, "v");
        check_disjoint(k, out, "k/out", kOp);
        check_disjoint(v, out, "v/out", kOp);
    }

    const auto kv = validate_paged_kv_track(track, layer_idx, geometry, opts, exec_device, kOp);
    check_disjoint(q, out, "q/out", kOp);
    check_disjoint_arena(out, track.arena_base, kOp, "out");
    check_disjoint_arena(q, track.arena_base, kOp, "q");
    if (has_k) {
        check_disjoint_arena(k, track.arena_base, kOp, "k");
        check_disjoint_arena(v, track.arena_base, kOp, "v");
    }
    validate_math_options(opts, geometry, batch.total_tokens, 1, true, exec_device, out, kOp);
    return ValidatedCausalRaggedOperands{
        .total_tokens = batch.total_tokens,
        .num_seqs     = batch.num_seqs,
        .max_seqlen   = batch.max_seqlen,
        .appends_kv   = has_k,
        .scale        = scale,
        .kv           = kv,
    };
}

ValidatedContextQueryOperands validate_context_query_attention(
    const Tensor& q, const Tensor& query_k, const Tensor& query_v, const Tensor& context_lengths,
    const Tensor& valid_columns, const Tensor& table_rows, AttentionHeadGeometry geometry,
    const PagedKvTrackView& context, std::uint32_t layer_idx, const Tensor& out,
    const AttentionMathOptions& opts, std::int32_t exec_device) {
    constexpr const char* kOp = "context_query_attention";
    const float scale         = resolve_attention_scale(geometry, opts.scale, kOp);
    require(opts.sliding_window == 0U && !opts.hadamard_k && !opts.hadamard_v, kOp,
            "context_query_attention uses unrotated persistent context without paged sliding_window");
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, kOp, false);
    check_contiguous_dtype(query_k, DType::BF16, "query_k", exec_device, kOp, false);
    check_contiguous_dtype(query_v, DType::BF16, "query_v", exec_device, kOp, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    require(q.ne[0] == geometry.head_dim && q.ne[1] == geometry.query_heads && tokens >= 1 &&
                batch >= 1,
            kOp, "q shape must be [D, Hq, T, B]");
    require(query_k.ne[0] == geometry.head_dim && query_k.ne[1] == geometry.kv_heads &&
                query_k.ne[2] == tokens && query_k.ne[3] == batch,
            kOp, "query_k shape must be [D, Hkv, T, B]");
    require(query_v.ne[0] == geometry.head_dim && query_v.ne[1] == geometry.kv_heads &&
                query_v.ne[2] == tokens && query_v.ne[3] == batch,
            kOp, "query_v shape must be [D, Hkv, T, B]");
    require(out.ne[0] == geometry.head_dim && out.ne[1] == geometry.query_heads &&
                out.ne[2] == tokens && out.ne[3] == batch,
            kOp, "out shape must be [D, Hq, T, B]");
    check_16b_aligned(q, kOp, "q");
    check_16b_aligned(query_k, kOp, "query_k");
    check_16b_aligned(query_v, kOp, "query_v");
    check_16b_aligned(out, kOp, "out");

    check_contiguous_dtype(context_lengths, DType::I32, "context_lengths", exec_device, kOp, false);
    check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", exec_device, kOp, false);
    check_contiguous_dtype(table_rows, DType::I32, "table_rows", exec_device, kOp, false);
    require(context_lengths.ne[0] == batch && context_lengths.ne[1] == 1 &&
                context_lengths.ne[2] == 1 && context_lengths.ne[3] == 1,
            kOp, "context_lengths must be [B]");
    require(valid_columns.ne[0] == batch && valid_columns.ne[1] == 1 && valid_columns.ne[2] == 1 &&
                valid_columns.ne[3] == 1,
            kOp, "valid_columns must be [B]");
    require(table_rows.ne[0] == batch && table_rows.ne[1] == 1 && table_rows.ne[2] == 1 &&
                table_rows.ne[3] == 1,
            kOp, "table_rows must be [B]");

    const auto kv = validate_paged_kv_track(context, layer_idx, geometry, opts, exec_device, kOp);
    require(kv.codec == KvCodecKind::Bf16F16 || kv.codec == KvCodecKind::Bf16Bf16, kOp,
            "context_query_attention requires unquantized BF16 K + FP16/BF16 V context");
    check_disjoint(q, out, "q/out", kOp);
    check_disjoint(query_k, out, "query_k/out", kOp);
    check_disjoint(query_v, out, "query_v/out", kOp);
    check_disjoint_arena(out, context.arena_base, kOp, "out");
    validate_math_options(opts, geometry, tokens, batch, false, exec_device, out, kOp);
    return ValidatedContextQueryOperands{
        .tokens = tokens,
        .batch  = batch,
        .scale  = scale,
        .kv     = kv,
    };
}

ValidatedCyclicSwaOperands validate_cyclic_swa_attention(
    const Tensor& q, const Tensor& query_k, const Tensor& query_v, const CyclicWindowAnchor& anchor,
    const Tensor& valid_columns, AttentionHeadGeometry geometry, std::uint32_t window,
    CyclicWindowMode mode, const CyclicKvRingView& context, const Tensor& out,
    const AttentionMathOptions& opts, std::int32_t exec_device) {
    constexpr const char* kOp = "cyclic_sliding_window_attention";
    const float scale         = resolve_attention_scale(geometry, opts.scale, kOp);
    require(window >= 1U, kOp, "window must be positive");
    require(opts.sliding_window == 0U && !opts.hadamard_k && !opts.hadamard_v, kOp,
            "pass window via parameter, not opts.sliding_window; cyclic SWA does not use Hadamard");
    check_contiguous_dtype(q, DType::BF16, "q", exec_device, kOp, false);
    check_contiguous_dtype(query_k, DType::BF16, "query_k", exec_device, kOp, false);
    check_contiguous_dtype(query_v, DType::BF16, "query_v", exec_device, kOp, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    require(q.ne[0] == geometry.head_dim && q.ne[1] == geometry.query_heads && tokens >= 1 &&
                batch >= 1,
            kOp, "q shape must be [D, Hq, T, B]");
    require(query_k.ne[0] == geometry.head_dim && query_k.ne[1] == geometry.kv_heads &&
                query_k.ne[2] == tokens && query_k.ne[3] == batch,
            kOp, "query_k shape must be [D, Hkv, T, B]");
    require(query_v.ne[0] == geometry.head_dim && query_v.ne[1] == geometry.kv_heads &&
                query_v.ne[2] == tokens && query_v.ne[3] == batch,
            kOp, "query_v shape must be [D, Hkv, T, B]");
    require(out.ne[0] == geometry.head_dim && out.ne[1] == geometry.query_heads &&
                out.ne[2] == tokens && out.ne[3] == batch,
            kOp, "out shape must be [D, Hq, T, B]");
    check_16b_aligned(q, kOp, "q");
    check_16b_aligned(query_k, kOp, "query_k");
    check_16b_aligned(query_v, kOp, "query_v");
    check_16b_aligned(out, kOp, "out");

    check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", exec_device, kOp, false);
    require(valid_columns.ne[0] == batch && valid_columns.ne[1] == 1 && valid_columns.ne[2] == 1 &&
                valid_columns.ne[3] == 1,
            kOp, "valid_columns must be [B]");

    check_contiguous_dtype(anchor.data, DType::I32, "anchor", exec_device, kOp, false);
    if (mode == CyclicWindowMode::BlockWide) {
        require(anchor.kind == CyclicWindowAnchor::Kind::ContextLengths, kOp,
                "BlockWide mode requires CyclicWindowAnchor::from_context_lengths");
        require(anchor.data.ne[0] == batch && anchor.data.ne[1] == 1 && anchor.data.ne[2] == 1 &&
                    anchor.data.ne[3] == 1,
                kOp, "context_lengths anchor shape must be [B]");
    } else {
        require(anchor.kind == CyclicWindowAnchor::Kind::Positions, kOp,
                "Symmetric/Causal mode requires CyclicWindowAnchor::from_positions");
        require(anchor.data.ne[0] == tokens && anchor.data.ne[1] == batch &&
                    anchor.data.ne[2] == 1 && anchor.data.ne[3] == 1,
                kOp, "positions anchor shape must be [T, B]");
    }

    require(context.capacity >= window && context.padded_capacity >= context.capacity, kOp,
            "CyclicKvRingView requires padded_capacity >= capacity >= window");
    require(context.k_field.dtype == DType::BF16, kOp, "k_field.dtype must be BF16");
    require(context.v_field.dtype == DType::FP16 || context.v_field.dtype == DType::BF16, kOp,
            "v_field.dtype must be FP16 or BF16");
    const std::size_t expected_field_bytes = static_cast<std::size_t>(geometry.head_dim) *
                                             context.padded_capacity *
                                             static_cast<std::size_t>(geometry.kv_heads) * 2;
    validate_state_image_batch(context.state, context.k_field, context.layer_idx, batch,
                               expected_field_bytes, exec_device, kOp);
    validate_state_image_batch(context.state, context.v_field, context.layer_idx, batch,
                               expected_field_bytes, exec_device, kOp);

    const std::size_t k_off = context.k_field.offset_bytes +
                              static_cast<std::size_t>(context.layer_idx) *
                                  context.k_field.layer_stride_bytes;
    const std::size_t v_off = context.v_field.offset_bytes +
                              static_cast<std::size_t>(context.layer_idx) *
                                  context.v_field.layer_stride_bytes;
    require((k_off & 15U) == 0U && (v_off & 15U) == 0U, kOp,
            "CyclicKvRingView K/V field offsets must be 16-byte aligned");

    check_disjoint(q, out, "q/out", kOp);
    check_disjoint(query_k, out, "query_k/out", kOp);
    check_disjoint(query_v, out, "query_v/out", kOp);
    check_disjoint(anchor.data, out, "anchor/out", kOp);
    check_disjoint(valid_columns, out, "valid_columns/out", kOp);
    check_disjoint_arena(out, context.state.arena_base, kOp, "out");
    validate_math_options(opts, geometry, tokens, batch, false, exec_device, out, kOp);

    return ValidatedCyclicSwaOperands{
        .tokens      = tokens,
        .batch       = batch,
        .scale       = scale,
        .v_is_f16    = context.v_field.dtype == DType::FP16,
        .k_field_off = k_off,
        .v_field_off = v_off,
    };
}

} // namespace ninfer::ops::common
