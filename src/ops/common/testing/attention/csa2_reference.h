#pragma once

#include "ninfer/ops/attention/csa2.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

// Exact quantize/dequantize helpers matching DeepSeek-V4.1 inference/kernel.py and NInfer L3 layouts.
void csa2_quantize_fp8_ue8m0(std::span<const double> src, std::int32_t group_size,
                             std::span<std::uint8_t> dst_codes,
                             std::span<std::uint8_t> dst_scales);
void csa2_dequantize_fp8_ue8m0(std::span<const std::uint8_t> codes,
                               std::span<const std::uint8_t> scales, std::int32_t group_size,
                               std::span<double> dst);

void csa2_quantize_nvfp4_e4m3(std::span<const double> src, std::span<std::uint8_t> dst_codes_packed,
                              std::span<std::uint8_t> dst_scales_e4m3);
void csa2_dequantize_nvfp4_e4m3(std::span<const std::uint8_t> codes_packed,
                                std::span<const std::uint8_t> scales_e4m3, std::span<double> dst);

void csa2_quantize_mxfp4_ue8m0(std::span<const double> src,
                               std::span<std::uint8_t> dst_codes_packed,
                               std::span<std::uint8_t> dst_scales_ue8m0);
void csa2_dequantize_mxfp4_ue8m0(std::span<const std::uint8_t> codes_packed,
                                 std::span<const std::uint8_t> scales_ue8m0, std::span<double> dst);

void csa2_quantize_fp8_pertoken_f32(std::span<const double> src,
                                    std::span<std::uint8_t> dst_codes, float& dst_scale);
void csa2_dequantize_fp8_pertoken_f32(std::span<const std::uint8_t> codes, float scale,
                                      std::span<double> dst);

void csa2_quantize_fp8_static(std::span<const double> src, float static_scale,
                              std::span<std::uint8_t> dst_codes);
void csa2_dequantize_fp8_static(std::span<const std::uint8_t> codes, float static_scale,
                                std::span<double> dst);

// Pure FP64 SWA slot encode/decode for None (BF16), Fp8Group128Ue8m0, Fp8Group32Ue8m0,
// and Fp8PerTokenFp32 (for Fp8PerTokenFp32 single-slot helper, scale sits at [head_dim..head_dim+4)).
void csa2_encode_swa_slot(std::span<const double> src, context::KvQuantFormat quant,
                          std::span<std::uint8_t> dst_slot);
void csa2_decode_swa_slot(std::span<const std::uint8_t> src_slot, std::int32_t head_dim,
                          context::KvQuantFormat quant, std::span<double> dst);

// Planar-aware SWA ring slot encode/decode (handles both AoS and Planar Fp8PerTokenFp32 ring buffers).
void csa2_encode_swa_ring_slot(std::span<const double> src, std::int32_t head_dim,
                               std::int32_t local_slots, std::int32_t slot_idx,
                               context::KvQuantFormat quant, std::span<std::uint8_t> ring_bytes);
void csa2_decode_swa_ring_slot(std::span<const std::uint8_t> ring_bytes, std::int32_t head_dim,
                               std::int32_t local_slots, std::int32_t slot_idx,
                               context::KvQuantFormat quant, std::span<double> dst);

// Pure FP64 SWA ring commit matching token-interleaved DCP ownership:
//   owner = pos % cp_size, local_slot = (pos / cp_size) % ceil(swa_ring_slots / cp_size).
// `before_ring` and `after_ring` are host byte arrays [swa_layer_bytes(head_dim, local_ring_slots)].
void reference_csa2_swa_commit_host(std::span<const std::uint8_t> before_ring,
                                    std::span<const std::uint8_t> temp_swa,
                                    std::span<const std::int32_t> positions,
                                    std::int32_t accepted_tokens, std::int32_t swa_ring_slots,
                                    std::size_t slot_bytes, std::uint32_t cp_rank,
                                    std::uint32_t cp_size, std::span<std::uint8_t> after_ring);

void reference_csa2_swa_commit_planar_host(std::span<const std::uint8_t> before_ring,
                                           std::span<const std::uint8_t> temp_swa_codes,
                                           std::span<const float> temp_swa_scales,
                                           std::span<const std::int32_t> positions,
                                           std::int32_t accepted_tokens,
                                           std::int32_t swa_ring_slots, std::int32_t head_dim,
                                           std::uint32_t cp_rank, std::uint32_t cp_size,
                                           std::span<std::uint8_t> after_ring);

// Pure FP64 compressor pooling (ratio=2 FP32 softmax pooling -> BF16 -> RMSNorm; ratio=1 BF16 -> RMSNorm).
// Returns completed groups' unrotated BF16-rounded latents [num_groups * head_dim] and updates ca_state.
struct Csa2CompressHostResult {
    std::vector<std::uint16_t> unrotated_latents_bf16;
    std::vector<std::int32_t> group_origin_positions;
};

Csa2CompressHostResult reference_csa2_compress_host(
    std::span<const float> wkv_raw_f32, std::span<const float> wgate_raw_f32,
    std::span<const double> latent_norm, float norm_epsilon, std::int32_t head_dim,
    std::int32_t compress_ratio, std::int32_t start_pos, std::int32_t seq_len,
    std::vector<float>& ca_kv_state, std::vector<float>& ca_score_state,
    std::int32_t ca_slots = 4, bool is_ragged = false);

// Pure FP64 CSA2 Sparse Indexer reference (supports single-rank & sharded cp_size > 1,
// L20 candidate block selection with Cq > 0 pin, and level-2 candidate block filtering).
struct Csa2IndexerHostResult {
    std::vector<std::int32_t> slot_ids;        // [Q * top_k], sorted ascending, -1 unused
    std::vector<std::int32_t> slot_counts;     // [Q]
    std::vector<std::uint64_t> slot_keys;      // [Q * top_k], packed descending order keys
    std::vector<std::int32_t> cand_block_ids;  // [Q * candidate_topk_blocks] (when is_candidate_source)
    std::vector<std::int32_t> cand_counts;     // [Q]
    std::vector<std::uint64_t> cand_keys;      // [Q * candidate_topk_blocks]
};

// `index_q`: [Q, H_I, D], `head_weights`: [Q, H_I], `index_k`: [K_len, D] (all compressed slots [0..K_len)),
// `slot_visible_mask`: optional [K_len] (1 if owned by this CP rank, 0 otherwise; empty => all owned).
Csa2IndexerHostResult reference_csa2_sparse_indexer_f64(
    std::span<const double> index_q, std::span<const double> head_weights,
    std::span<const double> index_k, std::span<const std::int32_t> query_positions,
    Csa2IndexerGeometry geometry, bool is_candidate_source,
    std::span<const std::int32_t> candidates_in_ids,
    std::span<const std::int32_t> candidates_in_counts,
    std::span<const std::uint8_t> slot_owned_mask = {});

// Pure CPU CP merge helpers matching csa2_candidate_block_merge and csa2_index_topk_merge.
void reference_csa2_candidate_block_merge(std::span<const std::uint64_t> gathered_keys,
                                          std::int32_t num_queries, std::int32_t topk_blocks,
                                          std::uint32_t cp_size,
                                          std::vector<std::int32_t>& out_block_ids,
                                          std::vector<std::int32_t>& out_counts);

void reference_csa2_index_topk_merge(std::span<const std::uint64_t> gathered_keys,
                                     std::int32_t num_queries, std::int32_t top_k,
                                     std::uint32_t slots_per_page, std::uint32_t cp_rank,
                                     std::uint32_t cp_size,
                                     std::vector<std::int32_t>& out_slot_ids,
                                     std::vector<std::int32_t>& out_counts);

// Pure FP64 CSA2 single-sequence joint attention reference (SWA before_ring + temp_swa + selected
// compressed KV slots without overlap deduplication + optional attn_sink + optional epilogue inverse_rope).
// Writes out_f64 [Q * Hq * D] and lse_f64 [Q * Hq] (natural log; empty local domain => out=0, lse=-inf).
void reference_csa2_attention_seq_f64(
    std::span<const double> query_f64, std::span<const std::uint8_t> before_swa_ring,
    std::int32_t before_frontier, std::span<const std::uint8_t> temp_swa,
    std::span<const std::int32_t> query_positions, std::span<const double> compressed_kv_f64,
    std::span<const std::int32_t> selected_slots, std::span<const std::int32_t> selected_counts,
    std::span<const double> attn_sink_f64, std::int32_t swa_valid_floor,
    bool bidirectional_temp_kv, Csa2Geometry geometry, context::KvQuantFormat swa_quant,
    std::uint32_t cp_rank, std::uint32_t cp_size, double scale, std::vector<double>& out_f64,
    std::vector<double>& lse_f64, const RopeSpec* inverse_rope = nullptr,
    std::span<const float> inverse_rope_inv_freq = {},
    std::span<const float> temp_swa_scales = {});

} // namespace ninfer::ops::common
