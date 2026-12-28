#include "common/attention/csa2_operands.h"
#include "common/base/operands.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

std::size_t align_up_256(std::size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

void require_csa2(bool cond, const char* op, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string(op) + ": " + msg); }
}

bool is_valid_compressed_kv_quant(context::KvQuantFormat q, std::int32_t head_dim) noexcept {
    switch (q) {
    case context::KvQuantFormat::None:
    case context::KvQuantFormat::Fp8PerTokenFp32:
        return head_dim > 0 && (head_dim % 32) == 0;
    case context::KvQuantFormat::Fp8Group128Ue8m0:
        return head_dim > 0 && (head_dim % 128) == 0;
    case context::KvQuantFormat::Nvfp4Group16Ue4m3:
        return head_dim > 0 && (head_dim % 16) == 0;
    default:
        return false;
    }
}

bool is_valid_index_k_quant(context::KvQuantFormat q, std::int32_t index_dim) noexcept {
    switch (q) {
    case context::KvQuantFormat::None:
    case context::KvQuantFormat::Fp8Static:
        return index_dim > 0 && (index_dim % 32) == 0;
    case context::KvQuantFormat::Fp8Group128Ue8m0:
        return index_dim > 0 && (index_dim % 128) == 0;
    case context::KvQuantFormat::Mxfp4Group32Ue8m0:
        return index_dim > 0 && (index_dim % 32) == 0;
    default:
        return false;
    }
}

} // namespace

bool is_valid_csa2_kv_format(const Csa2KvFormat& fmt, std::int32_t head_dim,
                             std::int32_t index_dim) noexcept {
    if (fmt.page_tokens == 0 || !std::has_single_bit(fmt.page_tokens)) { return false; }
    if (fmt.swa_slot_bytes(head_dim) == 0) { return false; }
    if (!is_valid_compressed_kv_quant(fmt.compressed_kv_quant, head_dim)) { return false; }
    if (index_dim > 0 && !is_valid_index_k_quant(fmt.index_k_quant, index_dim)) { return false; }
    return true;
}

void validate_csa2_compressed_track(const Csa2CompressedTrackBinding& binding,
                                    const Csa2KvFormat& kv_format, std::int32_t head_dim,
                                    std::int32_t index_dim, std::int32_t compress_ratio,
                                    std::int32_t exec_device, const char* op_name) {
    const auto& tr = binding.track;
    require_csa2(compress_ratio > 0, op_name, "compressed track requires compress_ratio > 0");
    require_csa2(tr.arena_base.data != nullptr && tr.arena_base.bytes > 0 &&
                    is_device_memory(tr.arena_base.kind) &&
                    (exec_device < 0 || tr.arena_base.device_id == exec_device),
                op_name, "compressed track arena_base invalid");
    require_csa2(tr.residency == context::TrackResidency::DeviceResident, op_name,
                "compressed track must be DeviceResident");
    require_csa2(tr.block_tokens == kv_format.page_tokens &&
                    (tr.block_tokens % static_cast<std::uint32_t>(compress_ratio)) == 0,
                op_name, "compressed track block_tokens must match kv_format and divide by ratio");
    require_csa2(tr.cp_size >= 1U && tr.cp_rank < tr.cp_size, op_name,
                "compressed track invalid cp_rank/cp_size");
    require_csa2(tr.num_planes <= kMaxPagedTrackPlanes, op_name,
                "compressed track num_planes exceeds kMaxPagedTrackPlanes");
    const bool has_index_scale = kv_format.has_index_k_scale_plane();
    const std::uint32_t needed_planes = has_index_scale ? 4U : 3U;
    require_csa2(binding.plane_base + needed_planes <= tr.num_planes, op_name,
                "compressed track plane_base + group_planes exceeds num_planes");
    require_csa2(tr.page_table.data != nullptr && tr.page_table.dtype == DType::I32 &&
                    tr.page_table.is_contiguous() && tr.max_pages_per_seq > 0 &&
                    tr.page_table.ne[0] == static_cast<std::int32_t>(tr.max_pages_per_seq) &&
                    tr.page_table.ne[1] >= 1 && tr.page_table.ne[2] == 1 &&
                    tr.page_table.ne[3] == 1,
                op_name, "compressed track page_table must be contiguous I32 [max_pages, rows]");
    check_device_tensor(tr.page_table, "page_table", exec_device, op_name, false);

    const auto& p_kv  = tr.planes[binding.plane_base + 0];
    const auto& p_kvs = tr.planes[binding.plane_base + 1];
    const auto& p_ik  = tr.planes[binding.plane_base + 2];
    require_csa2(binding.layer_idx < p_kv.layers && binding.layer_idx < p_ik.layers, op_name,
                "compressed track layer_idx out of range");
    require_csa2(p_kv.leading_extent == static_cast<std::uint32_t>(head_dim) &&
                    p_kv.tokens_per_row == static_cast<std::uint32_t>(compress_ratio) &&
                    p_kv.quant == kv_format.compressed_kv_quant,
                op_name, "compressed KV code plane geometry or quant mismatch");
    require_csa2(p_ik.leading_extent == static_cast<std::uint32_t>(index_dim) &&
                    p_ik.tokens_per_row == static_cast<std::uint32_t>(compress_ratio) &&
                    p_ik.quant == kv_format.index_k_quant,
                op_name, "index K code plane geometry or quant mismatch");
    if (kv_format.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32) {
        require_csa2(binding.layer_idx < p_kvs.layers && p_kvs.dtype == DType::FP32 &&
                        p_kvs.leading_extent == 1U &&
                        p_kvs.tokens_per_row == static_cast<std::uint32_t>(compress_ratio),
                    op_name, "compressed KV per-token FP32 scale plane geometry mismatch");
    } else if (kv_format.compressed_kv_quant != context::KvQuantFormat::None) {
        const std::uint32_t g =
            kv_format.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3 ? 16U : 128U;
        require_csa2(binding.layer_idx < p_kvs.layers &&
                        p_kvs.leading_extent == static_cast<std::uint32_t>(head_dim) / g &&
                        p_kvs.tokens_per_row == static_cast<std::uint32_t>(compress_ratio),
                    op_name, "compressed KV scale plane geometry mismatch");
    }
    if (has_index_scale) {
        const auto& p_iks = tr.planes[binding.plane_base + 3];
        const std::uint32_t g =
            kv_format.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0 ? 32U : 128U;
        require_csa2(binding.layer_idx < p_iks.layers &&
                        p_iks.leading_extent == static_cast<std::uint32_t>(index_dim) / g &&
                        p_iks.tokens_per_row == static_cast<std::uint32_t>(compress_ratio),
                    op_name, "index K scale plane geometry mismatch");
    }
}

void validate_csa2_swa_ring_view(const Csa2SwaRingStateView& swa, std::int32_t expected_batch,
                                 std::int32_t exec_device, const char* op_name) {
    require_csa2(swa.cp_size >= 1U && swa.cp_rank < swa.cp_size, op_name,
                "swa ring invalid cp_rank/cp_size");
    require_csa2(swa.swa_ring_slots > 0 && swa.head_dim > 0, op_name,
                "swa ring invalid swa_ring_slots or head_dim");
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant = swa.quant;
    const std::int32_t local_slots = static_cast<std::int32_t>(
        (static_cast<std::size_t>(swa.swa_ring_slots) + swa.cp_size - 1U) / swa.cp_size);
    const std::size_t needed_bytes = fmt.swa_layer_bytes(swa.head_dim, local_slots);
    require_csa2(needed_bytes > 0, op_name, "unsupported SWA ring KvQuantFormat");
    validate_state_image_batch(swa.state, swa.swa_field, swa.layer_idx, expected_batch,
                               needed_bytes, exec_device, op_name);
}

void validate_csa2_temp_swa_buffer(const Csa2TempSwaBuffer& buf, bool is_ragged,
                                   std::int32_t tokens_or_t, std::int32_t batch_or_1,
                                   std::int32_t exec_device, const char* op_name) {
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant        = buf.quant;
    const std::size_t row_b = fmt.swa_code_row_bytes(buf.head_dim);
    require_csa2(row_b > 0, op_name, "temp_swa unsupported KvQuantFormat or head_dim");
    check_contiguous_dtype(buf.data, DType::U8, "temp_swa.data", exec_device, op_name, true);
    if (is_ragged) {
        require_csa2(buf.data.ne[0] == static_cast<std::int32_t>(row_b) &&
                        buf.data.ne[1] == tokens_or_t && buf.data.ne[2] == 1 &&
                        buf.data.ne[3] == 1,
                    op_name, "temp_swa ragged shape must be U8 [row_bytes, N]");
    } else {
        require_csa2(buf.data.ne[0] == static_cast<std::int32_t>(row_b) &&
                        buf.data.ne[1] == tokens_or_t && buf.data.ne[2] == batch_or_1 &&
                        buf.data.ne[3] == 1,
                    op_name, "temp_swa batched shape must be U8 [row_bytes, T, B]");
    }
    if (Csa2KvFormat::swa_is_planar(buf.quant)) {
        check_contiguous_dtype(buf.scales, DType::FP32, "temp_swa.scales", exec_device, op_name,
                               true);
        if (is_ragged) {
            require_csa2(buf.scales.ne[0] == tokens_or_t && buf.scales.ne[1] == 1 &&
                            buf.scales.ne[2] == 1 && buf.scales.ne[3] == 1,
                        op_name, "temp_swa planar ragged scales must be FP32 [N]");
        } else {
            require_csa2(buf.scales.ne[0] == tokens_or_t && buf.scales.ne[1] == batch_or_1 &&
                            buf.scales.ne[2] == 1 && buf.scales.ne[3] == 1,
                        op_name, "temp_swa planar batched scales must be FP32 [T, B]");
        }
    } else {
        require_csa2(buf.scales.data == nullptr, op_name,
                    "temp_swa.scales must be empty for AoS SWA KvQuantFormat");
    }
}

void validate_csa2_ca_state_view(const Csa2CaStateView& ca, std::int32_t head_dim,
                                 std::int32_t compress_ratio, std::int32_t expected_batch,
                                 std::int32_t exec_device, const char* op_name) {
    require_csa2(compress_ratio > 1, op_name, "ca_state requires compress_ratio > 1");
    require_csa2(ca.ca_slots >= compress_ratio &&
                    std::has_single_bit(static_cast<std::uint32_t>(ca.ca_slots)),
                op_name, "ca_slots must be a power of two >= compress_ratio");
    const std::size_t bytes =
        static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(ca.ca_slots) * sizeof(float);
    validate_state_image_batch(ca.state, ca.ca_kv_field, ca.layer_idx, expected_batch, bytes,
                               exec_device, op_name);
    validate_state_image_batch(ca.state, ca.ca_score_field, ca.layer_idx, expected_batch, bytes,
                               exec_device, op_name);
}

void validate_csa2_ca_batched_tokens(std::int32_t tokens_per_seq, std::int32_t compress_ratio,
                                     std::int32_t ca_slots, const char* op_name) {
    if (compress_ratio <= 1) { return; }
    require_csa2(ca_slots >= compress_ratio &&
                    std::has_single_bit(static_cast<std::uint32_t>(ca_slots)),
                op_name, "ca_slots must be a power of two >= compress_ratio");
    const std::int32_t max_batched_tokens = compress_ratio * (ca_slots - 1);
    require_csa2(tokens_per_seq >= 0 && tokens_per_seq <= max_batched_tokens, op_name,
                "batched tokens T exceeds ring carry safety bound compress_ratio * (ca_slots - 1)");
}

void validate_csa2_attention_options(const Csa2AttentionOptions& opts,
                                     const Csa2Geometry& geometry, std::int32_t total_q,
                                     const Tensor& out, std::int32_t exec_device,
                                     const char* op_name) {
    if (opts.inverse_rope != nullptr) {
        const auto& r = *opts.inverse_rope;
        validate_csa2_rope_spec(r, geometry.head_dim, op_name);
        require_csa2(r.inverse, op_name, "inverse_rope requires inverse == true");
        require_csa2(r.layout == RopeLayout::Interleaved && r.rotary_dim == geometry.rope_dim &&
                        r.rotary_offset == geometry.head_dim - geometry.rope_dim,
                    op_name, "inverse_rope must be tail-rope_dim Interleaved");
        if (r.inv_freq != nullptr) {
            check_contiguous_dtype(*r.inv_freq, DType::FP32, "inverse_rope.inv_freq", exec_device,
                                   op_name, false);
            require_csa2(r.inv_freq->ne[0] == geometry.rope_dim / 2 && r.inv_freq->ne[1] == 1 &&
                            r.inv_freq->ne[2] == 1 && r.inv_freq->ne[3] == 1,
                        op_name, "inverse_rope.inv_freq must be 1D FP32 [rope_dim / 2]");
        }
    }
    require_csa2((opts.out_plan != nullptr) == (opts.out_packet != nullptr), op_name,
                "out_plan and out_packet must be provided together");
    if (opts.out_packet != nullptr) {
        require_csa2(opts.lse_out == nullptr, op_name,
                    "out_packet is forbidden when lse_out != nullptr (use attention_lse_merge for DCP > 1)");
        const auto& plan = *opts.out_plan;
        const auto& pkt  = *opts.out_packet;
        const std::int64_t full_dim =
            static_cast<std::int64_t>(geometry.query_heads) * geometry.head_dim;
        require_csa2(pkt.k > 0 && (pkt.k % geometry.head_dim) == 0 && (full_dim % pkt.k) == 0,
                    op_name, "out_packet.k must be a positive multiple of head_dim dividing Hq*D");
        const std::int64_t groups = full_dim / pkt.k;
        require_csa2(static_cast<std::int64_t>(pkt.tokens) == groups * static_cast<std::int64_t>(total_q),
                    op_name, "out_packet.tokens must equal (Hq * D / out_packet.k) * total_q");
        if (plan.packet_bytes > 0) {
            require_csa2(pkt.opaque_storage.data != nullptr &&
                            pkt.opaque_storage.bytes >= plan.packet_bytes &&
                            is_device_memory(pkt.opaque_storage.kind) &&
                            (exec_device < 0 || pkt.opaque_storage.device_id == exec_device),
                        op_name, "out_packet.opaque_storage invalid or undersized for out_plan");
        }
        if (out.data == nullptr) {
            require_csa2(!plan.requires_bf16, op_name,
                        "empty out tensor is only permitted when !out_plan->requires_bf16");
        }
        if (pkt.bf16_view.data != nullptr) {
            check_contiguous_dtype(pkt.bf16_view, DType::BF16, "out_packet.bf16_view", exec_device,
                                   op_name, total_q == 0);
            require_csa2(pkt.bf16_view.ne[0] == pkt.k && pkt.bf16_view.ne[1] == pkt.tokens &&
                            pkt.bf16_view.ne[2] == 1 && pkt.bf16_view.ne[3] == 1,
                        op_name, "out_packet.bf16_view shape mismatch");
        }
    }
}

void validate_csa2_rope_spec(const RopeSpec& spec, std::int32_t head_dim, const char* op_name) {
    require_csa2(head_dim > 0, op_name, "invalid head_dim");
    const std::int32_t rdim = spec.rotary_dim == 0 ? head_dim : spec.rotary_dim;
    require_csa2(rdim > 0 && (rdim & 1) == 0 && rdim <= head_dim, op_name, "invalid rotary_dim");
    require_csa2(spec.rotary_offset >= 0 && spec.rotary_offset + rdim <= head_dim, op_name,
                "rotary_offset + rotary_dim exceeds head_dim");
    require_csa2(std::isfinite(spec.theta) && spec.theta > 0.0F, op_name,
                "rope theta must be positive finite");
    require_csa2(std::isfinite(spec.attention_scale) && spec.attention_scale > 0.0F, op_name,
                "rope attention_scale must be positive finite");
}

std::size_t compute_csa2_indexer_workspace_bytes(Csa2IndexerGeometry geometry,
                                                 context::KvQuantFormat index_k_quant,
                                                 std::int32_t batch_size, std::int32_t min_tokens,
                                                 std::int32_t max_tokens, std::int32_t sm_count) {
    constexpr const char* kOp = "csa2_sparse_indexer_workspace";
    require_csa2(geometry.valid(), kOp, "invalid Csa2IndexerGeometry");
    require_csa2(is_valid_index_k_quant(index_k_quant, geometry.head_dim), kOp,
                "unsupported index_k_quant");
    require_csa2(batch_size >= 1 && min_tokens >= 1 && max_tokens >= min_tokens && sm_count > 0,
                kOp, "invalid batch/token/sm_count range");

    // O(1) strictly independent of context length L:
    //  - Quantized query scratch: max_q * H_I * (D bytes + scale bytes)
    //  - Per-CTA split-K top-k partial merge buffer bounded by sm_count * top_k * 8 B
    //  - Optional candidate block partial merge buffer bounded by sm_count * candidate_topk * 8 B
    const std::size_t max_q =
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(max_tokens);
    const std::size_t q_bytes =
        align_up_256(max_q * static_cast<std::size_t>(geometry.index_heads) *
                     (static_cast<std::size_t>(geometry.head_dim) + 4ULL));
    const std::size_t splits =
        std::min<std::size_t>(static_cast<std::size_t>(sm_count) * 4ULL,
                              std::max<std::size_t>(max_q * 8ULL, 64ULL));
    const std::size_t slot_merge =
        align_up_256(splits * static_cast<std::size_t>(geometry.top_k) * sizeof(std::uint64_t));
    const std::size_t cand_merge =
        geometry.candidate_topk_blocks > 0
            ? align_up_256(splits * static_cast<std::size_t>(geometry.candidate_topk_blocks) *
                           sizeof(std::uint64_t))
            : 0ULL;
    return q_bytes + slot_merge + cand_merge;
}

std::size_t compute_csa2_attention_workspace_bytes(Csa2Geometry geometry,
                                                   const Csa2KvFormat& kv_format,
                                                   std::int32_t batch_size,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens,
                                                   std::int32_t sm_count) {
    constexpr const char* kOp = "csa2_attention_workspace";
    require_csa2(geometry.valid(), kOp, "invalid Csa2Geometry");
    require_csa2(is_valid_csa2_kv_format(kv_format, geometry.head_dim,
                                        geometry.compress_ratio > 0 ? geometry.index_dim : 0),
                kOp, "invalid Csa2KvFormat");
    require_csa2(batch_size >= 1 && min_tokens >= 1 && max_tokens >= min_tokens && sm_count > 0,
                kOp, "invalid batch/token/sm_count range");

    // O(1) dynamic Split-KV workspace bounded strictly by (Hq, D, max_q, sm_count):
    //   max_splits = clamp(ceil(sm_count * 2 / max_q), 1, 16)
    //   partials = max_q * max_splits * Hq * (head_dim + 1) * sizeof(float)
    const std::size_t max_q =
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(max_tokens);
    const std::size_t max_splits = std::clamp<std::size_t>(
        (static_cast<std::size_t>(sm_count) * 2ULL + max_q - 1ULL) / max_q, 1ULL, 16ULL);
    const std::size_t partial_elems = max_q * max_splits *
                                      static_cast<std::size_t>(geometry.query_heads) *
                                      static_cast<std::size_t>(geometry.head_dim + 1);
    return align_up_256(partial_elems * sizeof(float));
}

} // namespace ninfer::ops::common
