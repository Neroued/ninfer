#pragma once

#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "ops/common/attention/operands.h"
#include "ops/common/testing/linear/reference.h"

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
//    (or directly from cyclic ring slot p % capacity 鈥?caller supplies committed [max(0,L-W), L)).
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

} // namespace ninfer::ops::common
