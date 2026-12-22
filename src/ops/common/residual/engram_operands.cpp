#include "common/residual/engram_operands.h"
#include "common/base/operands.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {

void compute_engram_hashes_cpu(const EngramHashSpec& spec,
                               std::span<const std::int32_t> history_in,
                               std::span<const std::int32_t> input_ids,
                               std::span<const std::uint8_t> token_active_mask,
                               std::span<std::int64_t> out_hash_ids,
                               std::span<std::int32_t> history_out) {
    if (spec.max_ngram_size < 2 || spec.num_heads <= 0) {
        throw std::invalid_argument("compute_engram_hashes_cpu: invalid max_ngram_size or num_heads");
    }
    const std::size_t n_cols   = static_cast<std::size_t>(spec.num_hash_cols());
    const std::size_t hist_len = static_cast<std::size_t>(spec.history_len());
    const std::size_t max_ng   = static_cast<std::size_t>(spec.max_ngram_size);
    if (spec.compressed_token_map.empty() || spec.multipliers.size() != max_ng ||
        spec.primes.size() != n_cols || spec.offsets.size() != n_cols) {
        throw std::invalid_argument("compute_engram_hashes_cpu: spec table size mismatch");
    }
    for (std::size_t i = 0; i < max_ng; ++i) {
        if (spec.multipliers[i] <= 0 || (spec.multipliers[i] & 1LL) == 0) {
            throw std::invalid_argument("compute_engram_hashes_cpu: multipliers must be positive odd i64");
        }
    }
    for (std::size_t c = 0; c < n_cols; ++c) {
        if (spec.primes[c] <= 0 || spec.offsets[c] < 0) {
            throw std::invalid_argument("compute_engram_hashes_cpu: invalid primes or offsets");
        }
    }
    if (!history_in.empty() && history_in.size() != hist_len) {
        throw std::invalid_argument("compute_engram_hashes_cpu: history_in size must equal max_ngram_size - 1");
    }
    if (!history_out.empty() && history_out.size() != hist_len) {
        throw std::invalid_argument("compute_engram_hashes_cpu: history_out size must equal max_ngram_size - 1");
    }
    if (!token_active_mask.empty() && token_active_mask.size() != input_ids.size()) {
        throw std::invalid_argument("compute_engram_hashes_cpu: token_active_mask length mismatch");
    }
    if (out_hash_ids.size() != input_ids.size() * n_cols) {
        throw std::invalid_argument("compute_engram_hashes_cpu: out_hash_ids size mismatch");
    }

    const std::size_t T = input_ids.size();
    std::vector<std::int32_t> stream(hist_len + T, kEngramDeadToken);
    if (!history_in.empty()) {
        for (std::size_t i = 0; i < hist_len; ++i) { stream[i] = history_in[i]; }
    }
    const auto vocab_size = static_cast<std::int64_t>(spec.compressed_token_map.size());
    for (std::size_t t = 0; t < T; ++t) {
        const std::int32_t raw_id = input_ids[t];
        if (raw_id < 0 || static_cast<std::int64_t>(raw_id) >= vocab_size) {
            throw std::out_of_range("compute_engram_hashes_cpu: input token ID out of vocab range");
        }
        const bool active = token_active_mask.empty() || token_active_mask[t] != 0U;
        stream[hist_len + t] = active ? spec.compressed_token_map[static_cast<std::size_t>(raw_id)]
                                      : kEngramDeadToken;
    }

    std::vector<std::int64_t> window_toks(max_ng, 0);
    for (std::size_t t = 0; t < T; ++t) {
        const std::size_t cur = hist_len + t;
        bool blocked          = false;
        for (std::size_t shift = 0; shift < max_ng; ++shift) {
            const std::int32_t src = stream[cur - shift];
            if (src == kEngramDeadToken) { blocked = true; }
            window_toks[shift] = blocked ? static_cast<std::int64_t>(spec.pad_compressed_id)
                                         : static_cast<std::int64_t>(src);
        }
        std::int64_t rolling = window_toks[0] * spec.multipliers[0];
        std::size_t col_base = 0;
        for (std::size_t i = 1; i < max_ng; ++i) {
            rolling ^= (window_toks[i] * spec.multipliers[i]);
            for (std::int32_t h = 0; h < spec.num_heads; ++h) {
                const std::size_t col = col_base + static_cast<std::size_t>(h);
                const std::int64_t p  = spec.primes[col];
                // Match Python non-negative modulo semantics (products are non-negative when bounded).
                std::int64_t rem = rolling % p;
                if (rem < 0) { rem += p; }
                out_hash_ids[t * n_cols + col] = spec.offsets[col] + rem;
            }
            col_base += static_cast<std::size_t>(spec.num_heads);
        }
    }

    if (!history_out.empty()) {
        for (std::size_t i = 0; i < hist_len; ++i) { history_out[i] = stream[T + i]; }
    }
}

namespace common {

ValidatedEngramDequant validate_engram_mxfp8_dequant(const Tensor& packed_rows,
                                                     std::int32_t num_hash_cols,
                                                     std::int32_t row_dim, const Tensor& out_bf16,
                                                     std::int32_t exec_device) {
    constexpr const char* kOp = "engram_mxfp8_dequant";
    if (num_hash_cols <= 0 || row_dim <= 0 || (row_dim % kEngramMxfp8GroupSize) != 0) {
        throw std::invalid_argument(
            "engram_mxfp8_dequant: num_hash_cols > 0 and row_dim positive multiple of 32 required");
    }
    const std::int32_t row_bytes = row_dim + (row_dim / kEngramMxfp8GroupSize);
    check_contiguous_dtype(packed_rows, DType::U8, "packed_rows", exec_device, kOp, true);
    check_contiguous_dtype(out_bf16, DType::BF16, "out_bf16", exec_device, kOp, true);

    std::int32_t tokens = 0;
    if (packed_rows.ne[0] == row_bytes && packed_rows.ne[1] == num_hash_cols &&
        packed_rows.ne[3] == 1) {
        tokens = packed_rows.ne[2];
    } else if (packed_rows.ne[0] == row_bytes * num_hash_cols && packed_rows.ne[2] == 1 &&
               packed_rows.ne[3] == 1) {
        tokens = packed_rows.ne[1];
    } else {
        throw std::invalid_argument(
            "engram_mxfp8_dequant: packed_rows shape must be [row_bytes, num_hash_cols, T] or [row_bytes*num_hash_cols, T]");
    }
    if (out_bf16.ne[0] != num_hash_cols * row_dim || out_bf16.ne[1] != tokens ||
        out_bf16.ne[2] != 1 || out_bf16.ne[3] != 1) {
        throw std::invalid_argument(
            "engram_mxfp8_dequant: out_bf16 shape must be [num_hash_cols * row_dim, T]");
    }
    check_disjoint(packed_rows, out_bf16, "packed_rows and out_bf16", kOp);
    return {num_hash_cols, row_dim, row_bytes, tokens};
}

ValidatedEngramGatedResidual validate_engram_gated_residual(
    const Tensor& key, const Tensor& value, const Tensor& qk_weight, const Tensor& residual,
    const Tensor& active_mask, EngramGateParams params, const Tensor& out,
    std::int32_t exec_device) {
    constexpr const char* kOp = "engram_gated_residual";
    check_positive_finite(params.norm_epsilon, "norm_epsilon", kOp);
    check_positive_finite(params.dot_clamp_min, "dot_clamp_min", kOp);

    check_contiguous_dtype(residual, DType::BF16, "residual", exec_device, kOp, true);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, true);
    check_contiguous_dtype(key, DType::BF16, "key", exec_device, kOp, true);
    check_contiguous_dtype(value, DType::BF16, "value", exec_device, kOp, true);
    if (residual.ne[0] <= 0 || (residual.ne[0] % 16) != 0 || residual.ne[1] <= 0 ||
        residual.ne[3] != 1) {
        throw std::invalid_argument(
            "engram_gated_residual: residual must be BF16 [H, S, T] with H%16==0, S>0");
    }
    const std::int32_t H = residual.ne[0];
    const std::int32_t S = residual.ne[1];
    const std::int32_t T = residual.ne[2];
    if (!same_shape(key, residual) || !same_shape(out, residual)) {
        throw std::invalid_argument("engram_gated_residual: key, residual, and out shapes must match");
    }
    if (value.ne[0] != H || value.ne[1] != T || value.ne[2] != 1 || value.ne[3] != 1) {
        throw std::invalid_argument("engram_gated_residual: value must be BF16 [H, T]");
    }
    if (qk_weight.dtype != DType::FP32 && qk_weight.dtype != DType::BF16) {
        throw std::invalid_argument("engram_gated_residual: qk_weight must be FP32 or BF16");
    }
    check_contiguous_dtype(qk_weight, qk_weight.dtype, "qk_weight", exec_device, kOp, false);
    if (qk_weight.ne[0] != H || qk_weight.ne[1] != S || qk_weight.ne[2] != 1 ||
        qk_weight.ne[3] != 1) {
        throw std::invalid_argument("engram_gated_residual: qk_weight must be [H, S]");
    }

    bool has_mask        = false;
    DType mask_dtype     = DType::U8;
    if (active_mask.data != nullptr && tensor_numel(active_mask) > 0) {
        if (active_mask.dtype != DType::U8 && active_mask.dtype != DType::BOOL) {
            throw std::invalid_argument("engram_gated_residual: active_mask must be U8 or BOOL");
        }
        check_contiguous_dtype(active_mask, active_mask.dtype, "active_mask", exec_device, kOp,
                               false);
        if (active_mask.ne[0] != T || active_mask.ne[1] != 1 || active_mask.ne[2] != 1 ||
            active_mask.ne[3] != 1) {
            throw std::invalid_argument("engram_gated_residual: active_mask must be 1D [T]");
        }
        check_disjoint(out, active_mask, "out and active_mask", kOp);
        has_mask   = true;
        mask_dtype = active_mask.dtype;
    }

    check_disjoint_or_exact_alias(out, residual, "out and residual", kOp);
    check_disjoint(out, key, "out and key", kOp);
    check_disjoint(out, value, "out and value", kOp);
    check_disjoint(out, qk_weight, "out and qk_weight", kOp);

    return {H, S, T, qk_weight.dtype, mask_dtype, has_mask, tensors_exact_alias(out, residual)};
}

} // namespace common
} // namespace ninfer::ops
