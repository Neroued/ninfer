#pragma once

#include "ninfer/ops/conv1d.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sampling.h"
#include "common/testing/linear/reference.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

void reference_residual_add_f64(std::span<const std::uint16_t> y, std::span<const std::uint16_t> x,
                                float scale, std::vector<double>& out_f64);

void reference_silu_mul_f64(std::span<const std::uint16_t> gate, std::span<const std::uint16_t> up,
                            float clamp_limit, std::vector<double>& out_f64);

void reference_sigmoid_mul_f64(std::span<const std::uint16_t> gate, std::span<const std::uint16_t> x,
                               std::vector<double>& out_f64);

void reference_gelu_f64(std::span<const std::uint16_t> x, GeluMode mode,
                        std::vector<double>& out_f64);

void reference_relu_f64(std::span<const std::uint16_t> x, std::vector<double>& out_f64);

void reference_mean_pool_columns_f64(std::span<const std::uint16_t> source, std::int32_t rows,
                                     std::int32_t cols, std::int32_t group_size,
                                     std::vector<double>& out_f64);

void reference_conv1d_f64(std::span<const double> input, std::span<const double> weight,
                          std::span<const double> bias, std::int32_t c_in, std::int32_t t_in,
                          std::int32_t k_size, std::int32_t c_out, const Conv1dOptions& opts,
                          std::vector<double>& out_f64);

void reference_logit_softcap_f64(std::span<const double> x, float softcap,
                                 std::vector<double>& out_f64);

void reference_rmsnorm_f64(std::span<const std::uint16_t> x, std::span<const double> weight,
                           std::int32_t d, std::int64_t rows, float eps, bool unit_offset,
                           std::span<const std::uint16_t> residual,
                           std::span<const std::uint16_t> gate, bool has_gate,
                           NormGateKind gate_kind, std::vector<double>& out_f64,
                           std::vector<double>* residual_out_f64 = nullptr,
                           std::vector<double>* inv_rms_f64      = nullptr);

void reference_layer_norm_f64(std::span<const std::uint16_t> x, std::span<const double> weight,
                              std::span<const double> bias, std::int32_t d, std::int64_t rows,
                              float eps, std::span<const std::uint16_t> residual,
                              std::span<const double> residual_gamma, std::vector<double>& out_f64,
                              std::vector<double>* residual_out_f64 = nullptr);

void reference_l2norm_f64(std::span<const std::uint16_t> x, std::int32_t d, std::int64_t rows,
                          float eps, std::vector<double>& out_f64);

// Pure FP64 1D RoPE reference supporting arbitrary head_dim (e.g. 512), rotary_offset (e.g. 448),
// inverse rotation (sin -> -sin), SplitHalf/Interleaved, and optional inv_freq table.
void reference_rope_1d_f64(std::span<const std::uint16_t> x_bf16,
                           std::span<const std::int32_t> positions, std::int32_t head_dim,
                           std::int32_t heads, const RopeSpec& spec,
                           std::span<const float> inv_freq, std::vector<double>& out_f64);

// Pure FP64 Markov logits: out[v, b] = base_logits[v, b] + dot(markov_head[v,:], markov_embed[:,b]).
void reference_markov_logits_f64(std::span<const double> base_logits,
                                        std::span<const std::uint16_t> markov_embed_bf16,
                                        std::span<const std::uint16_t> markov_head_bf16,
                                        std::int32_t vocab_size, std::int32_t rank,
                                        std::int32_t batch_size, std::vector<double>& out_f64);

// Pure FP64 Markov pre-norm confidence head: dot(proj, concat(pre_norm_hidden, markov_embed)).
void reference_markov_confidence_head_f64(std::span<const std::uint16_t> hidden_bf16,
                                          std::span<const std::uint16_t> markov_embeds_bf16,
                                          std::span<const double> proj_f64, std::int32_t hidden,
                                          std::int32_t rank, std::int32_t columns,
                                          std::vector<double>& out_f64);

// Deterministic counter-based uniform draw in [0, 1) keyed by (seed, pos, purpose, step_nonce).
[[nodiscard]] double reference_exact_uniform_f64(std::uint64_t seed, std::int32_t pos,
                                                 SamplePurpose purpose,
                                                 std::uint64_t step_nonce) noexcept;

// Pure FP64 exact lossless speculative rejection sampling reference (min(1, P/Q) + normalized (P-Q)+).
struct ExactAcceptResult {
    std::vector<std::int32_t> licensed_tokens; // [count]
    std::int32_t licensed_count = 0;           // in [1, D + 1]
    bool rejected               = false;
};

ExactAcceptResult reference_accept_exact_f64(
    std::span<const double> target_probs, std::span<const double> proposal_probs,
    std::span<const std::int32_t> drafts, std::int32_t vocab_size, std::int32_t current_extent,
    std::int32_t base_position, std::uint64_t seed, std::uint64_t step_nonce, bool greedy);

// Pure CPU reference for sample_proposal_candidates matching ParallelFilter + 53-bit exact_uniform
// (SamplePurpose::MarkovProposal) + token-order CDF exact_draw.
// gathered_keys: [K_in, B, R] (rank slowest, batch middle, key fastest).
struct SampleProposalHostResult {
    std::vector<std::int32_t> drafts;         // [B]
    std::vector<std::int32_t> candidate_ids;  // [K_q, B] (-1 unused)
    std::vector<float> proposal_probs;        // [K_q, B] (0.0f unused)
};

SampleProposalHostResult reference_sample_proposal_f64(
    std::span<const std::uint64_t> gathered_keys, std::int32_t k_in, std::int32_t batch_size,
    std::int32_t ranks, CandidateFormat format, std::span<const SamplingRowDesc> rows,
    std::span<const std::int32_t> base_positions, std::span<const std::uint64_t> step_nonces,
    std::int32_t step_index, std::span<const std::int32_t> live_rows, std::int32_t k_q);

// Bit-exact CPU reference for vision_unfold_3x3:
//   patch_hidden: [C, total_patches] BF16 raw bits
//   grid_hw:      [2, num_images] I32 pairs (grid_h, grid_w)
//   returns:      [9 * C, total_out_tokens] BF16 raw bits in exact C-order [C, kh=3, kw=3]:
//                 out[c * 9 + kh * 3 + kw, out_tok] (zero-padded with 0x0000).
std::vector<std::uint16_t> reference_vision_unfold_3x3_u16(
    std::span<const std::uint16_t> patch_hidden, std::span<const std::int32_t> grid_hw,
    std::int32_t channels);

} // namespace ninfer::ops::common
