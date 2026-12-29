#pragma once

#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/qsa.h"
#include "common/attention/operands.h"
#include "common/testing/linear/reference.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

// Exact normalized D256 Sylvester Hadamard transform (orthogonal: R^T == R, R * R == I).
void reference_hadamard_d256_f64(double* vec256) noexcept;

// Exact FP16 round-to-nearest-even encoding from float (matches GPU __float2half_rn).
[[nodiscard]] std::uint16_t float_to_fp16_bits_rn(float value) noexcept;

// Exact persistent KV codec round-trip for one head vector (matches Wave 1 kv_cache.cu).
// Input: raw BF16[D]; Output: decoded double[D] representing the exact stored persistent cache row
// (including optional D=256 Sylvester Hadamard rotation when `apply_hadamard == true`).
void reference_kv_codec_roundtrip_f64(std::span<const std::uint16_t> src_bf16,
                                      context::KvQuantFormat quant, DType unquantized_dtype,
                                      bool apply_hadamard, std::vector<double>& decoded_f64);

struct ReferenceAttentionModifiers {
    float scale                  = 0.0F; // 0.0F => auto 1/sqrt(D)
    std::uint32_t sliding_window = 0;    // 0 => full
    bool hadamard_k              = false;
    bool hadamard_v              = false;
    float logit_softcap          = 0.0F;
    std::span<const double> sinks{};          // Empty or [Hq]
    std::span<const std::uint16_t> gate{};    // Empty or BF16 matching out layout
    std::int32_t causal_block_size = 0;       // 0 => off; > 0 => block-causal chunk mask
};

// 1. Stateless single-segment / packed dense attention FP64 reference.
//    q: BF16 [D, Hq, T] (with optional token stride q_stride >= D*Hq),
//    k/v: BF16 [D, Hkv, T] (strides k_stride/v_stride),
//    cu_seqlens: [S + 1] (pass {0, T} for single-segment dense_attention).
void reference_packed_attention_f64(std::span<const std::uint16_t> q, std::int64_t q_stride,
                                    std::span<const std::uint16_t> k, std::int64_t k_stride,
                                    std::span<const std::uint16_t> v, std::int64_t v_stride,
                                    std::span<const std::int32_t> cu_seqlens,
                                    AttentionHeadGeometry geometry, bool causal,
                                    const ReferenceAttentionModifiers& mods,
                                    std::vector<double>& out_f64,
                                    std::vector<double>* lse_f64 = nullptr);

// 2. Causal Paged-KV Attention FP64 reference (supports Batched & Ragged, Paged SWA, CP striping,
//    all 5 KV codecs with exact quantization boundary, Hadamard R/R^T, softcap/sinks/gate/LSE).
//    kv_history_k / kv_history_v: decoded persistent cache vectors per sequence [seq][pos][hkv][D]
//    (or flattened via callback/span). Here we take per-sequence decoded history arrays:
//      seq_k[s]: [seq_kv_len[s] * Hkv * D] double (already passed through kv_codec_roundtrip_f64)
//      seq_v[s]: [seq_kv_len[s] * Hkv * D] double (already passed through kv_codec_roundtrip_f64)
//    For each live query token i in sequence s with absolute position p = query_pos:
//      visible keys are logical positions j in [k_begin, p] such that (j / block_tokens) % cp_size == cp_rank.
void reference_causal_sequence_f64(std::span<const std::uint16_t> q_seq_bf16,
                                   std::span<const std::int32_t> q_positions,
                                   std::int32_t valid_queries,
                                   std::span<const double> kv_k_decoded,
                                   std::span<const double> kv_v_decoded,
                                   std::int32_t kv_total_len, AttentionHeadGeometry geometry,
                                   std::uint32_t block_tokens, std::uint32_t cp_rank,
                                   std::uint32_t cp_size, const ReferenceAttentionModifiers& mods,
                                   std::vector<double>& out_f64,
                                   std::vector<double>* lse_f64 = nullptr);

// 3. Context-Query Attention FP64 reference (read-only paged context [0, L) + temp [0, V)).
//    ctx_k_bf16: [L * Hkv * D] BF16, ctx_v_raw: [L * Hkv * D] FP16 or BF16 (ctx_v_is_f16),
//    q_bf16: [T * Hq * D], qk_bf16/qv_bf16: [T * Hkv * D].
void reference_context_query_sequence_f64(std::span<const std::uint16_t> q_bf16,
                                          std::span<const std::uint16_t> qk_bf16,
                                          std::span<const std::uint16_t> qv_bf16,
                                          std::int32_t tokens, std::int32_t valid_columns,
                                          std::span<const std::uint16_t> ctx_k_bf16,
                                          std::span<const std::uint16_t> ctx_v_raw,
                                          bool ctx_v_is_f16, std::int32_t context_len,
                                          AttentionHeadGeometry geometry, bool causal,
                                          const ReferenceAttentionModifiers& mods,
                                          std::vector<double>& out_f64,
                                          std::vector<double>* lse_f64 = nullptr);

// 4. Cyclic-Ring SWA FP64 reference (Symmetric / Causal / BlockWide over [0, L) ring + [0, V) temp).
//    ring_k_bf16 / ring_v_raw: logical committed history indexed by absolute position p in [0, L)
//    (or directly from cyclic ring slot p % capacity -- caller supplies committed [max(0,L-W), L)).
void reference_cyclic_swa_sequence_f64(std::span<const std::uint16_t> q_bf16,
                                       std::span<const std::uint16_t> qk_bf16,
                                       std::span<const std::uint16_t> qv_bf16,
                                       std::int32_t tokens, std::int32_t valid_columns,
                                       std::span<const std::int32_t> positions,
                                       std::int32_t context_len, std::uint32_t window,
                                       CyclicWindowMode mode,
                                       std::span<const std::uint16_t> ring_k_bf16,
                                       std::span<const std::uint16_t> ring_v_raw, bool ring_v_is_f16,
                                       std::uint32_t ring_capacity, std::uint32_t padded_capacity,
                                       AttentionHeadGeometry geometry,
                                       const ReferenceAttentionModifiers& mods,
                                       std::vector<double>& out_f64,
                                       std::vector<double>* lse_f64 = nullptr);

// Exact CP/DCP multi-rank LSE combine helper for closed-loop CP verification.
void reference_combine_cp_ranks_f64(std::span<const std::vector<double>> rank_outs,
                                    std::span<const std::vector<double>> rank_lses,
                                    std::int32_t head_dim, std::int32_t num_head_rows,
                                    std::vector<double>& combined_out,
                                    std::vector<double>* combined_lse = nullptr);


// 5. Unified Sparse Block Indexer FP64 reference (QSA H_I=4 unweighted & KPool H_I=32 weighted,
//    exact 64-bit tie-break preferring smaller logical block id g).
//    index_keys_f64 is the original unrotated key when hadamard_keys is set.
//    Otherwise supply keys decoded from the cache. Use position=-1 for an inert row.
void reference_sparse_block_indexer_f64(std::span<const std::uint16_t> index_query_bf16, // [D, H_I]
                                        std::span<const double> head_weights_f64, // empty or [H_I]
                                        std::span<const double> index_keys_f64,   // [D, num_blocks]
                                        std::int32_t position, SparseBlockIndexerGeometry geometry,
                                        std::vector<std::int32_t>& block_ids_out,
                                        std::int32_t& block_count_out,
                                        std::int32_t* selection_end_out = nullptr);

// 6. QSA Prepare FP64 reference (single sequence of T live tokens starting at F0 = positions[0]):
//    offset RMSNorm + interleaved 3D M-RoPE (rotary_dim=64, [11,11,10]) + 4-tok BF16 mean pooling.
void reference_qsa_prepare_sequence_f64(
    std::span<const std::uint16_t> proj_q_bf16,     // [256, Hq, T]
    std::span<const std::uint16_t> proj_k_bf16,     // [256, Hkv, T]
    std::span<const std::uint16_t> proj_v_bf16,     // [256, Hkv, T]
    std::span<const std::uint16_t> proj_iq_bf16,    // [128, 4, T]
    std::span<const std::uint16_t> proj_ik_bf16,    // [128, T]
    std::span<const std::uint16_t> q_norm_bf16,     // [256]
    std::span<const std::uint16_t> k_norm_bf16,     // [256]
    std::span<const std::uint16_t> iq_norm_bf16,    // [128]
    std::span<const std::uint16_t> ik_norm_bf16,    // [128]
    std::span<const std::int32_t> rope_pos_3d,      // [3, T]
    std::span<const std::uint16_t> tail_raw_keys,   // [128, 3]
    std::span<const std::int32_t> tail_first_rope,  // [3]
    std::int32_t F0, std::int32_t T, std::int32_t Hq, std::int32_t Hkv,
    float rms_epsilon, float rope_theta,
    std::vector<double>& q_out_f64,                 // [256, Hq, T]
    std::vector<double>& k_out_f64,                 // [256, Hkv, T]
    std::vector<double>& iq_out_f64,                // [128, 4, T]
    std::vector<double>& completed_ik_f64);         // [128, num_new_blocks]

// 7. QSA Tail Extract exact bit-preserving reference (single sequence).
void reference_qsa_tail_extract(std::span<const std::uint16_t> before_raw_keys,  // [128, 3]
                                std::span<const std::int32_t> before_first_rope, // [3]
                                std::span<const std::uint16_t> rec_raw_keys,     // [128, R]
                                std::span<const std::int32_t> rec_rope_pos,      // [3, R]
                                std::int32_t F0, std::int32_t accepted,
                                std::vector<std::uint16_t>& after_raw_keys_out,  // [128, 3]
                                std::array<std::int32_t, 3>& after_first_rope_out);

// 8. QSA Sparse GQA FP64 reference (single live query token):
//    Attends over union_{i < count} {4*g..4*g+3} U [4*floor((p+1)/4), p+1) + fused sigmoid(gate).
void reference_qsa_sparse_gqa_query_f64(std::span<const std::uint16_t> q_bf16,    // [256, Hq]
                                        std::span<const std::uint16_t> gate_bf16, // [256, Hq]
                                        std::span<const double> hist_k_f64,       // [256, Hkv, L]
                                        std::span<const double> hist_v_f64,       // [256, Hkv, L]
                                        std::int32_t position,
                                        std::span<const std::int32_t> block_ids,  // [count]
                                        AttentionHeadGeometry geometry, bool hadamard_k,
                                        bool hadamard_v, std::vector<double>& out_f64);

} // namespace ninfer::ops::common
