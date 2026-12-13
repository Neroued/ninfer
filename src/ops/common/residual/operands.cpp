#include "common/residual/operands.h"

#include "ninfer/core/weight_view.h"
#include "common/numeric/math.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

void require(bool cond, const char* op, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string(op) + ": " + msg); }
}

bool is_aligned(const void* ptr, std::size_t align) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) % align) == 0;
}

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b,
                    std::size_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) { return false; }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

bool exact_alias(const Tensor& a, const Tensor& b) noexcept {
    if (a.data != b.data || a.dtype != b.dtype) { return false; }
    for (int i = 0; i < 4; ++i) {
        if (a.ne[i] != b.ne[i] || a.nb[i] != b.nb[i]) { return false; }
    }
    return true;
}

void check_bf16_contig_16b(const Tensor& t, const char* op, const char* name) {
    require(t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous(), op,
            (std::string(name) + " must be contiguous BF16").c_str());
    require(is_aligned(t.data, 16), op, (std::string(name) + " must be 16-byte aligned").c_str());
}

void check_i32_contig_1d(const Tensor& t, std::int32_t len, const char* op, const char* name) {
    require(t.data != nullptr && t.dtype == DType::I32 && t.is_contiguous() && t.ne[0] == len &&
                t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1,
            op, (std::string(name) + " must be contiguous I32 [len]").c_str());
}

void check_ple_token_ids(const Tensor& token_ids, const RaggedBatchView* ragged, const char* op) {
    if (ragged != nullptr) {
        require(ragged->total_tokens > 0 && ragged->num_seqs > 0, op, "invalid ragged batch");
        check_i32_contig_1d(token_ids, ragged->total_tokens, op, "token_ids");
    } else {
        require(token_ids.data != nullptr && token_ids.dtype == DType::I32 &&
                    token_ids.nb[0] == 4 && token_ids.ne[0] > 0 && token_ids.ne[1] > 0 &&
                    token_ids.ne[2] == 1 && token_ids.ne[3] == 1 &&
                    token_ids.nb[1] >= static_cast<std::int64_t>(token_ids.ne[0]) * 4 &&
                    (token_ids.nb[1] % 4) == 0,
                op, "batched token_ids must be I32 [T, B] with contiguous dim 0");
        const auto max_rows = static_cast<std::int64_t>(token_ids.ne[1] - 1);
        const auto row_bytes = static_cast<std::int64_t>(token_ids.ne[0]) * 4;
        require(max_rows == 0 ||
                    token_ids.nb[1] <= (std::numeric_limits<std::int64_t>::max() - row_bytes) /
                                           max_rows,
                op, "batched token_ids stride overflows 64-bit byte indexing");
    }
}

void check_state_view(const StateImageBatchView& st, const StateFieldSlice& field,
                      std::uint32_t layer_idx, std::int32_t num_seqs, DType expected_dtype,
                      std::size_t min_bytes, const char* op, const char* name) {
    require(st.arena_base.data != nullptr && st.arena_base.bytes > 0, op,
            (std::string(name) + " arena_base empty").c_str());
    require(st.num_seqs == num_seqs && num_seqs >= 1, op,
            (std::string(name) + " num_seqs mismatch").c_str());
    require(layer_idx < field.layers, op, (std::string(name) + " layer_idx out of range").c_str());
    require(field.dtype == expected_dtype && field.per_layer_bytes >= min_bytes, op,
            (std::string(name) + " field dtype/bytes invalid").c_str());
    const std::size_t elem_align = expected_dtype == DType::I32 ? 4U : 2U;
    require((field.offset_bytes % elem_align) == 0 &&
                (field.layer_stride_bytes % elem_align) == 0,
            op, (std::string(name) + " field alignment invalid").c_str());
    const auto image_bytes = st.image_bytes > 0 ? st.image_bytes : st.arena_base.bytes;
    require(layer_idx == 0 ||
                field.layer_stride_bytes <=
                    (std::numeric_limits<std::size_t>::max() - field.offset_bytes) / layer_idx,
            op, (std::string(name) + " field layer offset overflow").c_str());
    const std::size_t field_begin =
        field.offset_bytes + static_cast<std::size_t>(layer_idx) * field.layer_stride_bytes;
    require(field_begin <= image_bytes && (image_bytes - field_begin) >= min_bytes &&
                image_bytes <= st.arena_base.bytes,
            op, (std::string(name) + " field exceeds state image/arena bounds").c_str());
    require(st.src_offsets.data != nullptr && st.src_offsets.dtype == DType::I64 &&
                st.src_offsets.is_contiguous() && st.src_offsets.ne[0] == num_seqs &&
                st.src_offsets.ne[1] == 1 && st.src_offsets.ne[2] == 1 &&
                st.src_offsets.ne[3] == 1,
            op, (std::string(name) + " src_offsets invalid").c_str());
}

} // namespace

ValidatedHcGeometry validate_hc_expand_norm(const Tensor& embedding, const Tensor& norm_weight,
                                            float epsilon, const Tensor& residual,
                                            const Tensor& normalized) {
    constexpr const char* kOp = "hc_expand_norm";
    require(std::isfinite(epsilon) && epsilon > 0.0F, kOp, "epsilon must be positive finite");
    check_bf16_contig_16b(embedding, kOp, "embedding");
    check_bf16_contig_16b(norm_weight, kOp, "norm_weight");
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(normalized, kOp, "normalized");
    require(embedding.ne[0] > 0 && (embedding.ne[0] % 8) == 0 && embedding.ne[1] > 0 &&
                embedding.ne[2] == 1 && embedding.ne[3] == 1,
            kOp, "embedding must be [H, M] with H % 8 == 0, M > 0");
    const auto H = embedding.ne[0];
    const auto M = embedding.ne[1];
    require(norm_weight.ne[0] == H && norm_weight.ne[1] == kHcStreams && norm_weight.ne[2] == 1 &&
                norm_weight.ne[3] == 1,
            kOp, "norm_weight must be [H, 4]");
    require(residual.ne[0] == H && residual.ne[1] == kHcStreams && residual.ne[2] == M &&
                residual.ne[3] == 1,
            kOp, "residual must be [H, 4, M]");
    require(normalized.ne[0] == H && normalized.ne[1] == kHcStreams && normalized.ne[2] == M &&
                normalized.ne[3] == 1,
            kOp, "normalized must be [H, 4, M]");
    require(!ranges_overlap(residual.data, residual.bytes(), normalized.data, normalized.bytes()),
            kOp, "residual and normalized must be disjoint");
    for (const Tensor* in : {&embedding, &norm_weight}) {
        require(!ranges_overlap(in->data, in->bytes(), residual.data, residual.bytes()) &&
                    !ranges_overlap(in->data, in->bytes(), normalized.data, normalized.bytes()),
                kOp, "outputs must be disjoint from inputs");
    }
    return {H, M};
}

ValidatedHcGeometry validate_hc_grouped_rmsnorm(const Tensor& residual, const Tensor& norm_weight,
                                                float epsilon, const Tensor& normalized) {
    constexpr const char* kOp = "hc_grouped_rmsnorm";
    require(std::isfinite(epsilon) && epsilon > 0.0F, kOp, "epsilon must be positive finite");
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(norm_weight, kOp, "norm_weight");
    check_bf16_contig_16b(normalized, kOp, "normalized");
    require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kHcStreams &&
                residual.ne[2] > 0 && residual.ne[3] == 1,
            kOp, "residual must be [H, 4, M] with H % 8 == 0, M > 0");
    const auto H = residual.ne[0];
    const auto M = residual.ne[2];
    require(norm_weight.ne[0] == H && norm_weight.ne[1] == kHcStreams && norm_weight.ne[2] == 1 &&
                norm_weight.ne[3] == 1,
            kOp, "norm_weight must be [H, 4]");
    require(normalized.ne[0] == H && normalized.ne[1] == kHcStreams && normalized.ne[2] == M &&
                normalized.ne[3] == 1,
            kOp, "normalized must be [H, 4, M]");
    require(!ranges_overlap(residual.data, residual.bytes(), normalized.data, normalized.bytes()) &&
                !ranges_overlap(norm_weight.data, norm_weight.bytes(), normalized.data,
                                normalized.bytes()),
            kOp, "normalized must be disjoint from inputs");
    return {H, M};
}

ValidatedHcGeometry validate_hc_combine(const Tensor& residual, const Tensor& block_output,
                                        const Tensor& injection, const Tensor& updated_residual) {
    constexpr const char* kOp = "hc_combine";
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(block_output, kOp, "block_output");
    check_bf16_contig_16b(updated_residual, kOp, "updated_residual");
    require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kHcStreams &&
                residual.ne[2] > 0 && residual.ne[3] == 1,
            kOp, "residual must be [H, 4, M] with H % 8 == 0, M > 0");
    const auto H = residual.ne[0];
    const auto M = residual.ne[2];
    require(block_output.ne[0] == H && block_output.ne[1] == M && block_output.ne[2] == 1 &&
                block_output.ne[3] == 1,
            kOp, "block_output must be [H, M]");
    require(injection.data != nullptr && injection.dtype == DType::FP32 &&
                injection.is_contiguous() && injection.ne[0] == kHcStreams &&
                injection.ne[1] == M && injection.ne[2] == 1 && injection.ne[3] == 1 &&
                is_aligned(injection.data, 16),
            kOp, "injection must be 16B-aligned contiguous FP32 [4, M]");
    require(updated_residual.ne[0] == H && updated_residual.ne[1] == kHcStreams &&
                updated_residual.ne[2] == M && updated_residual.ne[3] == 1,
            kOp, "updated_residual must be [H, 4, M]");
    if (!exact_alias(residual, updated_residual)) {
        require(!ranges_overlap(residual.data, residual.bytes(), updated_residual.data,
                                updated_residual.bytes()),
                kOp, "updated_residual must exact-alias or be disjoint from residual");
    }
    require(!ranges_overlap(block_output.data, block_output.bytes(), updated_residual.data,
                            updated_residual.bytes()) &&
                !ranges_overlap(injection.data, injection.bytes(), updated_residual.data,
                                updated_residual.bytes()),
            kOp, "updated_residual must be disjoint from block_output and injection");
    return {H, M};
}

ValidatedHcGeometry validate_hc_stream_mean(const Tensor& residual, const Tensor& output) {
    constexpr const char* kOp = "hc_stream_mean";
    check_bf16_contig_16b(residual, kOp, "residual");
    require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kHcStreams &&
                residual.ne[2] > 0 && residual.ne[3] == 1,
            kOp, "residual must be [H, 4, M] with H % 8 == 0, M > 0");
    const auto H = residual.ne[0];
    const auto M = residual.ne[2];
    require(output.data != nullptr && output.dtype == DType::BF16 && output.ne[0] == H &&
                output.ne[1] == M && output.ne[2] == 1 && output.ne[3] == 1 && output.nb[0] == 2 &&
                output.nb[1] >= static_cast<std::int64_t>(2 * H) && (output.nb[1] % 16) == 0 &&
                is_aligned(output.data, 16),
            kOp, "output must be 16B-aligned BF16 [H, M] with nb[0]=2, nb[1]>=2*H, nb[1]%16==0");
    const std::size_t out_span =
        static_cast<std::size_t>(M - 1) * static_cast<std::size_t>(output.nb[1]) +
        static_cast<std::size_t>(H) * 2U;
    require(!ranges_overlap(residual.data, residual.bytes(), output.data, out_span), kOp,
            "residual and output must be disjoint");
    return {H, M};
}

ValidatedHcGeometry validate_hc_combine_norm(const Tensor& residual, const Tensor& block_output,
                                             const Tensor* injection,
                                             const Tensor& next_norm_weight, float epsilon,
                                             const Tensor& updated_residual,
                                             const Tensor& normalized) {
    constexpr const char* kOp = "hc_combine_norm";
    require(std::isfinite(epsilon) && epsilon > 0.0F, kOp, "epsilon must be positive finite");
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(block_output, kOp, "block_output");
    check_bf16_contig_16b(next_norm_weight, kOp, "next_norm_weight");
    check_bf16_contig_16b(updated_residual, kOp, "updated_residual");
    check_bf16_contig_16b(normalized, kOp, "normalized");
    require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kHcStreams &&
                residual.ne[2] > 0 && residual.ne[3] == 1,
            kOp, "residual must be [H, 4, M] with H % 8 == 0, M > 0");
    const auto H = residual.ne[0];
    const auto M = residual.ne[2];
    require(block_output.ne[0] == H && block_output.ne[1] == M && block_output.ne[2] == 1 &&
                block_output.ne[3] == 1,
            kOp, "block_output must be [H, M]");
    if (injection != nullptr && injection->data != nullptr) {
        require(injection->dtype == DType::FP32 && injection->is_contiguous() &&
                    injection->ne[0] == kHcStreams && injection->ne[1] == M &&
                    injection->ne[2] == 1 && injection->ne[3] == 1 &&
                    is_aligned(injection->data, 16),
                kOp, "injection must be 16B-aligned contiguous FP32 [4, M]");
    }
    require(next_norm_weight.ne[0] == H && next_norm_weight.ne[1] == kHcStreams &&
                next_norm_weight.ne[2] == 1 && next_norm_weight.ne[3] == 1,
            kOp, "next_norm_weight must be [H, 4]");
    require(updated_residual.ne[0] == H && updated_residual.ne[1] == kHcStreams &&
                updated_residual.ne[2] == M && updated_residual.ne[3] == 1,
            kOp, "updated_residual must be [H, 4, M]");
    require(normalized.ne[0] == H && normalized.ne[1] == kHcStreams && normalized.ne[2] == M &&
                normalized.ne[3] == 1,
            kOp, "normalized must be [H, 4, M]");
    if (!exact_alias(residual, updated_residual)) {
        require(!ranges_overlap(residual.data, residual.bytes(), updated_residual.data,
                                updated_residual.bytes()),
                kOp, "updated_residual must exact-alias or be disjoint from residual");
    }
    require(!ranges_overlap(updated_residual.data, updated_residual.bytes(), normalized.data,
                            normalized.bytes()),
            kOp, "updated_residual and normalized must be disjoint");
    require(!ranges_overlap(next_norm_weight.data, next_norm_weight.bytes(), updated_residual.data,
                            updated_residual.bytes()),
            kOp, "next_norm_weight must not overlap updated_residual");
    for (const Tensor* in : {&residual, &block_output, &next_norm_weight}) {
        require(!ranges_overlap(in->data, in->bytes(), normalized.data, normalized.bytes()), kOp,
                "normalized must be disjoint from inputs");
    }
    return {H, M};
}

void validate_hc_weight_shapes(const HcMixWeightView& weights, int H, const char* op) {
    require(H > 0 && H % 8 == 0 && H <= INT32_MAX / kHcStreams, op, "invalid hidden size");
    const auto matches = [](const Weight& w, int n, int k) {
        return w.ndim == 2 && w.shape[0] == n && w.shape[1] == k && w.n == n && w.k == k;
    };
    const int D = H * kHcStreams;
    const int R = weights.down.shape[0];
    require(R > 0 && matches(weights.down, R, D), op, "weights.down must be [R, 4*H]");
    require(matches(weights.up, D, R), op, "weights.up must be [4*H, R]");
    if (weights.inject) {
        require(matches(*weights.inject, kHcStreams, D), op, "weights.inject must be [4, 4*H]");
    }
}

namespace {

bool overlaps_output(const Tensor& t, const Tensor& x, const Tensor* injection) {
    return ranges_overlap(t.data, t.bytes(), x.data, x.bytes()) ||
           (injection && ranges_overlap(t.data, t.bytes(), injection->data, injection->bytes()));
}

ValidatedHcMixOperands validate_hc_weights_common(std::int32_t H, std::int32_t M,
                                                  const HcMixWeightView& weights, const Tensor& x_out,
                                                  const Tensor* injection_out, const char* op) {
    validate_hc_weight_shapes(weights, H, op);
    for (const auto* w : {&weights.down, &weights.up, weights.inject}) {
        if (!w) { continue; }
        require(is_device_memory(w->memory_kind) && w->device_id == x_out.device_id, op,
                "weights must be on the output device");
        if (w->qtype == QType::BF16) {
            require(w->layout == QuantLayout::Contiguous && (w->qdata || w->payload), op,
                    "invalid BF16 weight");
        } else {
            require(w->qdata && w->scales, op, "missing weight codes or scales");
            if (w->qtype == QType::FP8_E4M3FN_ROW_BF16) {
                require(w->layout == QuantLayout::RowScale && w->scale_dtype == DType::BF16,
                        op, "FP8 row weights require BF16 row scales");
            }
        }
    }
    check_bf16_contig_16b(x_out, op, "x_out");
    require(x_out.ne[0] == H && x_out.ne[1] == M && x_out.ne[2] == 1 && x_out.ne[3] == 1, op,
            "x_out must be [H, M]");
    require(bool(weights.inject) == bool(injection_out), op, "injection weight/output mismatch");
    if (injection_out) {
        require(injection_out->data != nullptr && injection_out->dtype == DType::FP32 &&
                    injection_out->is_contiguous() && injection_out->ne[0] == kHcStreams &&
                    injection_out->ne[1] == M && injection_out->ne[2] == 1 &&
                    injection_out->ne[3] == 1 && is_aligned(injection_out->data, 16),
                op, "injection_out must be 16B-aligned contiguous FP32 [4, M]");
        require(!ranges_overlap(x_out.data, x_out.bytes(), injection_out->data, injection_out->bytes()),
                op, "x_out and injection_out must be disjoint");
    }
    ValidatedHcMixOperands out{};
    out.hidden_size  = H;
    out.bottleneck   = weights.down.n;
    out.tokens       = M;
    return out;
}

} // namespace

ValidatedHcMixOperands validate_hc_mix(const Tensor& normalized, const HcMixWeightView& weights,
                                       const Tensor& x_out, const Tensor* injection_out) {
    constexpr const char* kOp = "hc_mix";
    check_bf16_contig_16b(normalized, kOp, "normalized");
    require(normalized.ne[0] > 0 && (normalized.ne[0] % 8) == 0 && normalized.ne[1] == kHcStreams &&
                normalized.ne[2] > 0 && normalized.ne[3] == 1,
            kOp, "normalized must be [H, 4, M] with H % 8 == 0, M > 0");
    const auto H = normalized.ne[0];
    const auto M = normalized.ne[2];
    auto v       = validate_hc_weights_common(H, M, weights, x_out, injection_out, kOp);
    require(!overlaps_output(normalized, x_out, injection_out),
            kOp, "outputs must be disjoint from normalized");
    return v;
}

ValidatedHcMixOperands validate_hc_combine_mix(const Tensor& residual, const Tensor& block_output,
                                               const Tensor& injection,
                                               const Tensor& next_norm_weight, float epsilon,
                                               const HcMixWeightView& weights,
                                               const Tensor& updated_residual, const Tensor& x_out,
                                               const Tensor* next_injection_out) {
    constexpr const char* kOp = "hc_combine_mix";
    require(std::isfinite(epsilon) && epsilon > 0.0F, kOp, "epsilon must be positive finite");
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(block_output, kOp, "block_output");
    check_bf16_contig_16b(next_norm_weight, kOp, "next_norm_weight");
    check_bf16_contig_16b(updated_residual, kOp, "updated_residual");
    require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kHcStreams &&
                residual.ne[2] > 0 && residual.ne[3] == 1,
            kOp, "residual must be [H, 4, M] with H % 8 == 0, M > 0");
    const auto H = residual.ne[0];
    const auto M = residual.ne[2];
    require(block_output.ne[0] == H && block_output.ne[1] == M && block_output.ne[2] == 1 &&
                block_output.ne[3] == 1,
            kOp, "block_output must be [H, M]");
    const bool has_inj = (injection.data != nullptr);
    if (has_inj) {
        require(injection.dtype == DType::FP32 && injection.is_contiguous() &&
                    injection.ne[0] == kHcStreams && injection.ne[1] == M &&
                    injection.ne[2] == 1 && injection.ne[3] == 1 &&
                    is_aligned(injection.data, 16),
                kOp, "injection must be 16B-aligned contiguous FP32 [4, M]");
    }
    require(next_norm_weight.ne[0] == H && next_norm_weight.ne[1] == kHcStreams &&
                next_norm_weight.ne[2] == 1 && next_norm_weight.ne[3] == 1,
            kOp, "next_norm_weight must be [H, 4]");
    require(updated_residual.ne[0] == H && updated_residual.ne[1] == kHcStreams &&
                updated_residual.ne[2] == M && updated_residual.ne[3] == 1,
            kOp, "updated_residual must be [H, 4, M]");
    const bool in_place = exact_alias(residual, updated_residual);
    if (!in_place) {
        require(!ranges_overlap(residual.data, residual.bytes(), updated_residual.data,
                                updated_residual.bytes()),
                kOp, "updated_residual must exact-alias or be disjoint from residual");
    }
    auto v              = validate_hc_weights_common(H, M, weights, x_out, next_injection_out, kOp);
    v.has_injection     = has_inj;
    v.in_place_residual = in_place;
    require(!overlaps_output(updated_residual, x_out, next_injection_out),
            kOp, "updated_residual and mix outputs must be disjoint");
    for (const Tensor* in : {&residual, &block_output, &next_norm_weight, &injection}) {
        if (!in->data) { continue; }
        require(!overlaps_output(*in, x_out, next_injection_out),
                kOp, "mix outputs must be disjoint from inputs");
        if (in != &residual) {
            require(!ranges_overlap(in->data, in->bytes(), updated_residual.data, updated_residual.bytes()),
                    kOp, "updated_residual must be disjoint from block, norm and injection");
        }
    }
    return v;
}

ValidatedPleLookupOperands
validate_ple_lookup(const Tensor& token_ids, const Tensor* valid_columns,
                    const RaggedBatchView* ragged, const PleTokenTailView& before,
                    const NgramHashParameters& hash, std::int32_t eos,
                    std::span<const PleTableShard> shards, const Tensor& embedding) {
    constexpr const char* kOp = "ngram_embedding_lookup";
    require(eos >= 0, kOp, "eos must be nonnegative");
    require(!shards.empty() && shards.size() <= 128, kOp, "shards count must be in [1, 128]");

    const QType fmt       = shards[0].format;
    const QuantLayout lay = shards[0].layout;
    const std::uint32_t W = shards[0].width;
    require(W > 0, kOp, "shard width must be positive");
    if (fmt == QType::NF4_G16_E4M3FN) {
        require(lay == QuantLayout::RowPagedG16_4K && (W % 16) == 0, kOp,
                "NF4 PLE requires RowPagedG16_4K and W % 16 == 0");
    } else if (fmt == QType::Q8_G32_FP16) {
        require((lay == QuantLayout::RowSplit || lay == QuantLayout::RowPagedG32_4K) &&
                    (W % 32) == 0,
                kOp, "Q8 PLE requires RowSplit or RowPagedG32_4K and W % 32 == 0");
    } else if (fmt == QType::BF16) {
        require(lay == QuantLayout::Contiguous && (W % 8) == 0, kOp,
                "BF16 PLE requires Contiguous and W % 8 == 0");
    } else {
        require(false, kOp, "unsupported PLE shard format (supported: NF4, Q8_G32_FP16, BF16)");
    }

    for (std::size_t h = 0; h < kPleNgramHeads; ++h) {
        require(hash.vocab_sizes[h] > 0, kOp, "hash.vocab_sizes must be positive");
        require(static_cast<std::uint64_t>(hash.offsets[h]) + hash.vocab_sizes[h] <=
                    (1ULL << 32),
                kOp, "hash offset + vocab_size exceeds U32 row domain");
    }

    std::uint64_t prev_end = 0;
    for (const auto& sh : shards) {
        require(sh.format == fmt && sh.layout == lay && sh.width == W, kOp,
                "all shards must share format, layout, and width");
        require(sh.rows > 0 && sh.row_begin >= prev_end &&
                    static_cast<std::uint64_t>(sh.row_begin) + sh.rows <= (1ULL << 32),
                kOp, "shards must be sorted, disjoint, and fit U32 row domain");
        const std::uint64_t shape[2]{sh.rows, sh.width};
        const auto geom = weight_geometry(sh.format, sh.layout, shape);
        require(sh.data.data != nullptr && sh.data.bytes >= geom.bytes, kOp,
                "shard data span smaller than layout geometry bytes");
        if (fmt == QType::NF4_G16_E4M3FN) {
            require(sh.nf4_decode_lut.data != nullptr && sh.nf4_decode_lut.dtype == DType::BF16 &&
                        sh.nf4_decode_lut.is_contiguous() && sh.nf4_decode_lut.ne[0] == 16 &&
                        sh.nf4_decode_lut.ne[1] == 128 && sh.nf4_decode_lut.ne[2] == 1 &&
                        sh.nf4_decode_lut.ne[3] == 1,
                    kOp, "NF4 shard requires contiguous BF16 [16, 128] nf4_decode_lut");
        }
        prev_end = static_cast<std::uint64_t>(sh.row_begin) + sh.rows;
    }

    const std::int32_t H = static_cast<std::int32_t>(W) * kPleNgramHeads;
    check_bf16_contig_16b(embedding, kOp, "embedding");

    ValidatedPleLookupOperands out{};
    out.width       = static_cast<std::int32_t>(W);
    out.hidden_size = H;
    out.format      = fmt;
    out.layout      = lay;
    check_ple_token_ids(token_ids, ragged, kOp);
    if (ragged != nullptr) {
        require(embedding.ne[0] == H && embedding.ne[1] == ragged->total_tokens &&
                    embedding.ne[2] == 1 && embedding.ne[3] == 1,
                kOp, "ragged embedding must be BF16 [H, N]");
        check_state_view(before.state, before.token_ids_field, before.layer_idx, ragged->num_seqs,
                         DType::I32, 2U * sizeof(std::int32_t), kOp, "before.token_ids");
        out.tokens    = ragged->total_tokens;
        out.batch     = 1;
        out.num_seqs  = ragged->num_seqs;
        out.is_ragged = true;
    } else {
        const auto T = token_ids.ne[0];
        const auto B = token_ids.ne[1];
        require(valid_columns != nullptr, kOp, "valid_columns required for batched lookup");
        check_i32_contig_1d(*valid_columns, B, kOp, "valid_columns");
        require(embedding.ne[0] == H && embedding.ne[1] == T && embedding.ne[2] == B &&
                    embedding.ne[3] == 1,
                kOp, "batched embedding must be BF16 [H, T, B]");
        check_state_view(before.state, before.token_ids_field, before.layer_idx, B, DType::I32,
                         2U * sizeof(std::int32_t), kOp, "before.token_ids");
        out.tokens    = T;
        out.batch     = B;
        out.num_seqs  = B;
        out.is_ragged = false;
    }
    return out;
}

namespace {

// Tensor::bytes() is the logical size. Strided projection/record views can
// address bytes beyond it, including in the final batch row.
struct PleRange {
    const void* data = nullptr;
    std::size_t bytes = 0;

    PleRange() = default;
    PleRange(const Tensor* t) {
        if (!t || !t->data) { return; }
        data = t->data;
        const auto element = static_cast<std::int64_t>(dtype_size(t->dtype));
        std::int64_t span = element;
        for (int d = 0; d < 4; ++d) {
            if (t->ne[d] <= 1) { continue; }
            const auto stride = t->nb[d];
            if (stride < 0 || stride % element != 0 ||
                stride > (std::numeric_limits<std::int64_t>::max() - span) / (t->ne[d] - 1)) {
                throw std::invalid_argument("PLE: invalid byte stride");
            }
            span += stride * (t->ne[d] - 1);
        }
        bytes = static_cast<std::size_t>(span);
    }

    PleRange(const MemorySpan& arena) : data(arena.data), bytes(arena.bytes) {}
};

void check_ple_outputs(const char* op, std::initializer_list<PleRange> writes,
                       std::initializer_list<PleRange> reads) {
    for (auto w = writes.begin(); w != writes.end(); ++w) {
        if (!w->data) { continue; }
        for (auto prev = writes.begin(); prev != w; ++prev) {
            require(!ranges_overlap(w->data, w->bytes, prev->data, prev->bytes), op,
                    "overlapping outputs");
        }
        for (const auto& r : reads) {
            require(!ranges_overlap(w->data, w->bytes, r.data, r.bytes), op,
                    "output overlaps a read operand");
        }
    }
}

void check_ple_record_stride(const Tensor& values, const char* op) {
    if (values.ne[2] <= 1) { return; }
    const auto row_bytes = 2LL * values.ne[0];
    require(values.nb[2] >= row_bytes &&
                values.ne[1] - 1 <= (values.nb[2] - row_bytes) / values.nb[1],
            op, "record batch stride overlaps the preceding row");
}

// After verifying identical contiguous residual shapes, a shared start
// implies exact alias. An in-place input is covered by its writable range,
// which must still be disjoint from all other inputs and outputs.
PleRange ple_history_input(const PleConvStateView& before, const PleConvStateView* after) {
    const auto field_offset = [](const PleConvStateView& v) {
        return v.history_field.offset_bytes + v.layer_idx * v.history_field.layer_stride_bytes;
    };
    const auto& src = before.state.arena_base;
    if (after && src.data == after->state.arena_base.data &&
        src.bytes == after->state.arena_base.bytes &&
        before.state.image_bytes == after->state.image_bytes &&
        field_offset(before) == field_offset(*after)) {
        // Offset tables are device inputs and may change between replays.
        return {};
    }
    return src;
}

} // namespace

ValidatedPleGateOperands
validate_ple_gate(const PleProjectionView& projected, const Tensor& residual,
                  const PleGateParameters& parameters, const Tensor* valid_columns,
                  const RaggedBatchView* ragged, const Tensor& record_values,
                  const Tensor* record_offsets, const Tensor& gated_value) {
    constexpr const char* kOp = "ple_gate";
    require(std::isfinite(parameters.rms_epsilon) && parameters.rms_epsilon > 0.0F, kOp,
            "rms_epsilon must be positive finite");
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(gated_value, kOp, "gated_value");
    check_bf16_contig_16b(parameters.norm_key, kOp, "norm_key");
    check_bf16_contig_16b(parameters.norm_query, kOp, "norm_query");
    check_bf16_contig_16b(parameters.norm_conv, kOp, "norm_conv");

    ValidatedPleGateOperands out{};
    if (ragged != nullptr) {
        require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kPleStreams &&
                    residual.ne[2] == ragged->total_tokens && residual.ne[3] == 1 &&
                    ragged->total_tokens > 0,
                kOp, "ragged residual must be [H, 4, N] with H % 8 == 0");
        const auto H = residual.ne[0];
        const auto N = ragged->total_tokens;
        const auto D = H * kPleStreams;
        require(gated_value.ne[0] == H && gated_value.ne[1] == kPleStreams &&
                    gated_value.ne[2] == N && gated_value.ne[3] == 1,
                kOp, "ragged gated_value shape mismatch");
        require(projected.key.data != nullptr && projected.key.dtype == DType::BF16 &&
                    projected.key.ne[0] == H && projected.key.ne[1] == kPleStreams &&
                    projected.key.ne[2] == N && projected.key.ne[3] == 1 &&
                    projected.key.nb[0] == 2 && projected.key.nb[1] == 2 * H &&
                    projected.key.nb[2] >= 2 * D,
                kOp, "ragged projected.key must be BF16 [H, 4, N]");
        require(projected.value.data != nullptr && projected.value.dtype == DType::BF16 &&
                    projected.value.ne[0] == H && projected.value.ne[1] == N &&
                    projected.value.ne[2] == 1 && projected.value.ne[3] == 1 &&
                    projected.value.nb[0] == 2 && projected.value.nb[1] >= 2 * H,
                kOp, "ragged projected.value must be BF16 [H, N]");
        require(record_values.data != nullptr && record_values.dtype == DType::BF16 &&
                    record_values.ne[0] == D && record_values.ne[1] == N &&
                    record_values.ne[2] == 1 && record_values.ne[3] == 1 &&
                    record_values.nb[0] == 2 && record_values.nb[1] >= 2 * D,
                kOp, "ragged record_values must be BF16 [D, N]");
        out = {H, N, 1, N, true};
    } else {
        require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kPleStreams &&
                    residual.ne[2] > 0 && residual.ne[3] > 0,
                kOp, "batched residual must be [H, 4, T, B] with H % 8 == 0");
        const auto H = residual.ne[0];
        const auto T = residual.ne[2];
        const auto B = residual.ne[3];
        const auto D = H * kPleStreams;
        require(valid_columns != nullptr && record_offsets != nullptr, kOp,
                "batched valid_columns and record_offsets required");
        check_i32_contig_1d(*valid_columns, B, kOp, "valid_columns");
        check_i32_contig_1d(*record_offsets, B, kOp, "record_offsets");
        require(gated_value.ne[0] == H && gated_value.ne[1] == kPleStreams &&
                    gated_value.ne[2] == T && gated_value.ne[3] == B,
                kOp, "batched gated_value shape mismatch");
        require(projected.key.data != nullptr && projected.key.dtype == DType::BF16 &&
                    projected.key.ne[0] == H && projected.key.ne[1] == kPleStreams &&
                    projected.key.ne[2] == T && projected.key.ne[3] == B &&
                    projected.key.nb[0] == 2 && projected.key.nb[1] == 2 * H &&
                    projected.key.nb[2] >= 2 * D,
                kOp, "batched projected.key must be BF16 [H, 4, T, B]");
        require(projected.value.data != nullptr && projected.value.dtype == DType::BF16 &&
                    projected.value.ne[0] == H && projected.value.ne[1] == T &&
                    projected.value.ne[2] == B && projected.value.ne[3] == 1 &&
                    projected.value.nb[0] == 2 && projected.value.nb[1] >= 2 * H,
                kOp, "batched projected.value must be BF16 [H, T, B]");
        require(record_values.data != nullptr && record_values.dtype == DType::BF16 &&
                    record_values.ne[0] == D && record_values.ne[1] > 0 &&
                    record_values.ne[2] == B && record_values.ne[3] == 1 &&
                    record_values.nb[0] == 2 && record_values.nb[1] >= 2 * D,
                kOp, "batched record_values must be BF16 [D, R, B]");
        out = {H, T, B, record_values.ne[1], false};
    }

    for (const Tensor* nw : {&parameters.norm_key, &parameters.norm_query, &parameters.norm_conv}) {
        require(nw->ne[0] == out.hidden_size && nw->ne[1] == kPleStreams && nw->ne[2] == 1 &&
                    nw->ne[3] == 1,
                kOp, "norm weights must be [H, 4]");
    }
    check_ple_record_stride(record_values, kOp);
    check_ple_outputs(kOp, {&record_values, &gated_value},
                      {&projected.key, &projected.value, &residual, &parameters.norm_key,
                       &parameters.norm_query, &parameters.norm_conv, valid_columns, record_offsets,
                       ragged ? &ragged->cu_seqlens : nullptr});
    return out;
}

ValidatedPleConvOperands
validate_ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                      const Tensor* valid_columns, const RaggedBatchView* ragged,
                      const PleConvStateView& before, const Tensor& current_values,
                      const Tensor* current_offsets, const Tensor& updated_residual,
                      const PleConvNormOutput* norm) {
    constexpr const char* kOp = "ple_conv_add";
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(gated_value, kOp, "gated_value");
    check_bf16_contig_16b(updated_residual, kOp, "updated_residual");
    require(kernel.data != nullptr && kernel.dtype == DType::BF16 && kernel.is_contiguous() &&
                kernel.ne[1] == kPleConvTaps && kernel.ne[2] == 1 && kernel.ne[3] == 1,
            kOp, "kernel must be contiguous BF16 [D, 4]");

    ValidatedPleConvOperands out{};
    if (ragged != nullptr) {
        require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kPleStreams &&
                    residual.ne[2] == ragged->total_tokens && residual.ne[3] == 1 &&
                    ragged->total_tokens > 0 && ragged->num_seqs > 0,
                kOp, "ragged residual must be [H, 4, N]");
        const auto H = residual.ne[0];
        const auto D = H * kPleStreams;
        const auto N = ragged->total_tokens;
        require(kernel.ne[0] == D, kOp, "kernel channels mismatch");
        require(gated_value.ne[0] == H && gated_value.ne[1] == kPleStreams &&
                    gated_value.ne[2] == N && gated_value.ne[3] == 1,
                kOp, "ragged gated_value shape mismatch");
        require(updated_residual.ne[0] == H && updated_residual.ne[1] == kPleStreams &&
                    updated_residual.ne[2] == N && updated_residual.ne[3] == 1,
                kOp, "ragged updated_residual shape mismatch");
        require(current_values.data != nullptr && current_values.dtype == DType::BF16 &&
                    current_values.ne[0] == D && current_values.ne[1] == N &&
                    current_values.ne[2] == 1 && current_values.ne[3] == 1 &&
                    current_values.nb[0] == 2 && current_values.nb[1] >= 2 * D,
                kOp, "ragged current_values must be BF16 [D, N]");
        check_state_view(before.state, before.history_field, before.layer_idx, ragged->num_seqs,
                         DType::BF16, static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp,
                         "before.history");
        out = {H, D, N, 1, ragged->num_seqs, N, true, norm != nullptr};
    } else {
        require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kPleStreams &&
                    residual.ne[2] > 0 && residual.ne[3] > 0,
                kOp, "batched residual must be [H, 4, T, B]");
        const auto H = residual.ne[0];
        const auto D = H * kPleStreams;
        const auto T = residual.ne[2];
        const auto B = residual.ne[3];
        require(kernel.ne[0] == D, kOp, "kernel channels mismatch");
        require(valid_columns != nullptr && current_offsets != nullptr, kOp,
                "batched valid_columns and current_offsets required");
        check_i32_contig_1d(*valid_columns, B, kOp, "valid_columns");
        check_i32_contig_1d(*current_offsets, B, kOp, "current_offsets");
        require(gated_value.ne[0] == H && gated_value.ne[1] == kPleStreams &&
                    gated_value.ne[2] == T && gated_value.ne[3] == B,
                kOp, "batched gated_value shape mismatch");
        require(updated_residual.ne[0] == H && updated_residual.ne[1] == kPleStreams &&
                    updated_residual.ne[2] == T && updated_residual.ne[3] == B,
                kOp, "batched updated_residual shape mismatch");
        require(current_values.data != nullptr && current_values.dtype == DType::BF16 &&
                    current_values.ne[0] == D && current_values.ne[1] > 0 &&
                    current_values.ne[2] == B && current_values.ne[3] == 1 &&
                    current_values.nb[0] == 2 && current_values.nb[1] >= 2 * D,
                kOp, "batched current_values must be BF16 [D, R, B]");
        check_state_view(before.state, before.history_field, before.layer_idx, B, DType::BF16,
                         static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp, "before.history");
        out = {H, D, T, B, B, current_values.ne[1], false, norm != nullptr};
    }

    if (norm != nullptr) {
        require(std::isfinite(norm->epsilon) && norm->epsilon > 0.0F, kOp,
                "norm.epsilon must be positive finite");
        check_bf16_contig_16b(norm->weight, kOp, "norm.weight");
        check_bf16_contig_16b(norm->normalized, kOp, "norm.normalized");
        require(norm->weight.ne[0] == out.hidden_size && norm->weight.ne[1] == kPleStreams &&
                    norm->weight.ne[2] == 1 && norm->weight.ne[3] == 1,
                kOp, "norm.weight must be [H, 4]");
        for (int i = 0; i < 4; ++i) {
            require(norm->normalized.ne[i] == residual.ne[i], kOp,
                    "norm.normalized shape mismatch");
        }
    }
    check_ple_outputs(kOp, {&updated_residual, norm ? &norm->normalized : nullptr},
                      {updated_residual.data == residual.data ? nullptr : &residual,
                       &gated_value, &kernel, valid_columns, &current_values, current_offsets,
                       ragged ? &ragged->cu_seqlens : nullptr, norm ? &norm->weight : nullptr,
                       before.state.arena_base, &before.state.src_offsets});
    return out;
}

ValidatedPleConvOperands validate_ple_gate_conv_add(
    const PleProjectionView& projected, const Tensor& residual, const PleGateParameters& parameters,
    const Tensor& kernel, const Tensor& valid_columns, const PleConvStateView& before,
    const PleConvRecordWindowView* record_dest, const PleConvStateView* state_after,
    const Tensor* live_rows, const Tensor& updated_residual, const PleConvNormOutput* norm) {
    constexpr const char* kOp = "ple_gate_conv_add";
    require(std::isfinite(parameters.rms_epsilon) && parameters.rms_epsilon > 0.0F, kOp,
            "rms_epsilon must be positive finite");
    require((record_dest != nullptr) != (state_after != nullptr), kOp,
            "specify exactly one of record_dest or state_after");
    check_bf16_contig_16b(residual, kOp, "residual");
    check_bf16_contig_16b(updated_residual, kOp, "updated_residual");
    require(residual.ne[0] > 0 && (residual.ne[0] % 8) == 0 && residual.ne[1] == kPleStreams &&
                residual.ne[2] > 0 && residual.ne[3] > 0,
            kOp, "residual must be BF16 [H, 4, T, B] with H % 8 == 0");
    const auto H = residual.ne[0];
    const auto D = H * kPleStreams;
    const auto T = residual.ne[2];
    const auto B = residual.ne[3];
    check_i32_contig_1d(valid_columns, B, kOp, "valid_columns");
    if (live_rows != nullptr && live_rows->data != nullptr) {
        check_i32_contig_1d(*live_rows, B, kOp, "live_rows");
    }
    require(projected.key.data != nullptr && projected.key.dtype == DType::BF16 &&
                projected.key.ne[0] == H && projected.key.ne[1] == kPleStreams &&
                projected.key.ne[2] == T && projected.key.ne[3] == B && projected.key.nb[0] == 2 &&
                projected.key.nb[1] == 2 * H && projected.key.nb[2] >= 2 * D,
            kOp, "projected.key must be BF16 [H, 4, T, B]");
    require(projected.value.data != nullptr && projected.value.dtype == DType::BF16 &&
                projected.value.ne[0] == H && projected.value.ne[1] == T &&
                projected.value.ne[2] == B && projected.value.ne[3] == 1 &&
                projected.value.nb[0] == 2 && projected.value.nb[1] >= 2 * H,
            kOp, "projected.value must be BF16 [H, T, B]");
    for (const Tensor* nw : {&parameters.norm_key, &parameters.norm_query, &parameters.norm_conv}) {
        check_bf16_contig_16b(*nw, kOp, "gate norm weight");
        require(nw->ne[0] == H && nw->ne[1] == kPleStreams && nw->ne[2] == 1 && nw->ne[3] == 1,
                kOp, "gate norm weights must be [H, 4]");
    }
    require(kernel.data != nullptr && kernel.dtype == DType::BF16 && kernel.is_contiguous() &&
                kernel.ne[0] == D && kernel.ne[1] == kPleConvTaps && kernel.ne[2] == 1 &&
                kernel.ne[3] == 1,
            kOp, "kernel must be contiguous BF16 [D, 4]");
    check_state_view(before.state, before.history_field, before.layer_idx, B, DType::BF16,
                     static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp, "before.history");
    std::int32_t rec_cols = T;
    if (record_dest != nullptr) {
        require(record_dest->values.data != nullptr && record_dest->values.dtype == DType::BF16 &&
                    record_dest->values.ne[0] == D && record_dest->values.ne[1] > 0 &&
                    record_dest->values.ne[2] == B && record_dest->values.ne[3] == 1 &&
                    record_dest->values.nb[0] == 2 && record_dest->values.nb[1] >= 2 * D,
                kOp, "record_dest.values must be BF16 [D, R, B]");
        check_i32_contig_1d(record_dest->offsets, B, kOp, "record_dest.offsets");
        check_ple_record_stride(record_dest->values, kOp);
        rec_cols = record_dest->values.ne[1];
    } else {
        check_state_view(state_after->state, state_after->history_field, state_after->layer_idx, B,
                         DType::BF16, static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp,
                         "state_after.history");
        require(state_after->state.dst_offsets.data != nullptr &&
                    state_after->state.dst_offsets.dtype == DType::I64 &&
                    state_after->state.dst_offsets.is_contiguous() &&
                    state_after->state.dst_offsets.ne[0] == B,
                kOp, "state_after.dst_offsets invalid");
    }
    require(updated_residual.ne[0] == H && updated_residual.ne[1] == kPleStreams &&
                updated_residual.ne[2] == T && updated_residual.ne[3] == B,
            kOp, "updated_residual shape mismatch");
    if (norm != nullptr) {
        require(std::isfinite(norm->epsilon) && norm->epsilon > 0.0F, kOp,
                "norm.epsilon must be positive finite");
        check_bf16_contig_16b(norm->weight, kOp, "norm.weight");
        check_bf16_contig_16b(norm->normalized, kOp, "norm.normalized");
        require(norm->weight.ne[0] == H && norm->weight.ne[1] == kPleStreams &&
                    norm->weight.ne[2] == 1 && norm->weight.ne[3] == 1,
                kOp, "norm.weight must be [H, 4]");
        require(norm->normalized.ne[0] == H && norm->normalized.ne[1] == kPleStreams &&
                    norm->normalized.ne[2] == T && norm->normalized.ne[3] == B,
                kOp, "norm.normalized shape mismatch");
    }
    check_ple_outputs(
        kOp, {&updated_residual, norm ? &norm->normalized : nullptr,
              record_dest ? &record_dest->values : nullptr,
              state_after ? state_after->state.arena_base : MemorySpan{}},
        {updated_residual.data == residual.data ? nullptr : &residual,
         &projected.key, &projected.value, &parameters.norm_key, &parameters.norm_query,
         &parameters.norm_conv, &kernel, &valid_columns, live_rows, norm ? &norm->weight : nullptr,
         record_dest ? &record_dest->offsets : nullptr, ple_history_input(before, state_after),
         &before.state.src_offsets, state_after ? &state_after->state.dst_offsets : nullptr});
    return {H, D, T, B, B, rec_cols, false, norm != nullptr};
}

ValidatedPleExtractOperands
validate_ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                           const Tensor* record_valid, const Tensor* accepted_columns,
                           const RaggedBatchView* ragged, const PleConvStateView& after,
                           const Tensor* live_rows) {
    constexpr const char* kOp = "ple_state_extract";
    if (ragged != nullptr) {
        require(ragged->total_tokens > 0 && ragged->num_seqs > 0, kOp, "invalid ragged batch");
        require(record_values.data != nullptr && record_values.dtype == DType::BF16 &&
                    record_values.ne[0] > 0 && (record_values.ne[0] % (8 * kPleStreams)) == 0 &&
                    record_values.ne[1] == ragged->total_tokens && record_values.ne[2] == 1 &&
                    record_values.ne[3] == 1 && record_values.nb[0] == 2 &&
                    record_values.nb[1] >= 2 * record_values.ne[0],
                kOp, "ragged record_values must be BF16 [D, N]");
        const auto D = record_values.ne[0];
        check_state_view(before.state, before.history_field, before.layer_idx, ragged->num_seqs,
                         DType::BF16, static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp,
                         "before.history");
        check_state_view(after.state, after.history_field, after.layer_idx, ragged->num_seqs,
                         DType::BF16, static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp,
                         "after.history");
        require(after.state.dst_offsets.data != nullptr &&
                    after.state.dst_offsets.dtype == DType::I64 &&
                    after.state.dst_offsets.ne[0] == ragged->num_seqs,
                kOp, "after.dst_offsets invalid");
        return {D, ragged->num_seqs, ragged->total_tokens, true};
    }

    require(record_values.data != nullptr && record_values.dtype == DType::BF16 &&
                record_values.ne[0] > 0 && (record_values.ne[0] % (8 * kPleStreams)) == 0 &&
                record_values.ne[1] > 0 && record_values.ne[2] > 0 && record_values.ne[3] == 1 &&
                record_values.nb[0] == 2 && record_values.nb[1] >= 2 * record_values.ne[0],
            kOp, "batched record_values must be BF16 [D, R, B]");
    const auto D = record_values.ne[0];
    const auto R = record_values.ne[1];
    const auto B = record_values.ne[2];
    require(record_valid != nullptr && accepted_columns != nullptr, kOp,
            "record_valid and accepted_columns required");
    check_i32_contig_1d(*record_valid, B, kOp, "records.valid_columns");
    check_i32_contig_1d(*accepted_columns, B, kOp, "accepted_columns");
    if (live_rows != nullptr && live_rows->data != nullptr) {
        check_i32_contig_1d(*live_rows, B, kOp, "live_rows");
    }
    check_state_view(before.state, before.history_field, before.layer_idx, B, DType::BF16,
                     static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp, "before.history");
    check_state_view(after.state, after.history_field, after.layer_idx, B, DType::BF16,
                     static_cast<std::size_t>(D) * kPleConvHistory * 2U, kOp, "after.history");
    require(after.state.dst_offsets.data != nullptr &&
                after.state.dst_offsets.dtype == DType::I64 && after.state.dst_offsets.ne[0] == B,
            kOp, "after.dst_offsets invalid");
    return {D, B, R, false};
}

PleTokenTailExtractShape
validate_ple_token_tail_extract(const Tensor& token_ids, const Tensor* accepted_columns,
                                const RaggedBatchView* ragged, const PleTokenTailView& before,
                                const PleTokenTailView& after, const Tensor* live_rows) {
    constexpr const char* kOp = "ple_token_tail_extract";
    check_ple_token_ids(token_ids, ragged, kOp);
    const auto num_seqs = ragged ? ragged->num_seqs : token_ids.ne[1];
    if (ragged != nullptr) {
        require(accepted_columns == nullptr && live_rows == nullptr, kOp,
                "accepted_columns and live_rows are batched only");
        require(num_seqs < INT32_MAX, kOp, "cu_seqlens length exceeds I32");
        check_i32_contig_1d(ragged->cu_seqlens, num_seqs + 1, kOp, "cu_seqlens");
    } else {
        require(accepted_columns != nullptr, kOp, "accepted_columns required for batched input");
        check_i32_contig_1d(*accepted_columns, num_seqs, kOp, "accepted_columns");
        if (live_rows != nullptr) { check_i32_contig_1d(*live_rows, num_seqs, kOp, "live_rows"); }
    }
    check_state_view(before.state, before.token_ids_field, before.layer_idx, num_seqs, DType::I32,
                     2U * sizeof(std::int32_t), kOp, "before.token_ids");
    check_state_view(after.state, after.token_ids_field, after.layer_idx, num_seqs, DType::I32,
                     2U * sizeof(std::int32_t), kOp, "after.token_ids");
    const auto& dst = after.state.dst_offsets;
    require(dst.data != nullptr && dst.dtype == DType::I64 && dst.is_contiguous() &&
                dst.ne[0] == num_seqs && dst.ne[1] == 1 && dst.ne[2] == 1 && dst.ne[3] == 1,
            kOp, "after.dst_offsets must be contiguous I64 [num_seqs]");
    return {token_ids.ne[0], num_seqs, ragged != nullptr};
}

std::size_t ple_gate_conv_add_scratch_bytes(std::int32_t features, std::int32_t max_tokens,
                                            std::int32_t max_batch, bool update_history) {
    require(features > 0 && (features % 8) == 0 && max_tokens > 0 && max_batch > 0,
            "ple_gate_conv_add_workspace_capacity_bytes",
            "features (%8==0), max_tokens, max_batch must be positive");
    const std::size_t D = static_cast<std::size_t>(features) * kPleStreams;
    const std::size_t elem_bytes =
        D * static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(max_batch) * 2U;
    std::size_t total = align_up<256U>(elem_bytes);
    if (update_history) {
        total += align_up<256U>(elem_bytes);
        total += align_up<256U>(static_cast<std::size_t>(max_batch) * sizeof(std::int32_t));
    }
    return total;
}

ValidatedDynamicGroupedConv
validate_dynamic_grouped_conv(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                              const Tensor& out, const DynamicGroupedConvOptions& opts) {
    constexpr const char* kOp = "dynamic_grouped_conv";
    require(x.data != nullptr && base_kernel.data != nullptr && delta.data != nullptr &&
                out.data != nullptr && x.dtype == DType::BF16 && base_kernel.dtype == DType::BF16 &&
                delta.dtype == DType::BF16 && out.dtype == DType::BF16 && x.is_contiguous() &&
                base_kernel.is_contiguous() && delta.is_contiguous() && out.is_contiguous(),
            kOp, "x, base_kernel, delta, out must be contiguous BF16");
    require(opts.group_size > 0 && (opts.side == 0 || opts.side == 1), kOp,
            "invalid group_size or side");
    require(x.ne[3] == 1, kOp, "x must be [H, W] or [H, W, B]");
    const auto H = x.ne[0];
    const auto W = x.ne[1];
    const auto B = x.ne[2];
    require(H > 0 && W > 0 && B > 0 && (H % opts.group_size) == 0, kOp,
            "invalid x shape [H, W, B] or H % group_size != 0");
    require(out.ne[0] == H && out.ne[1] == W && out.ne[2] == B && out.ne[3] == 1, kOp,
            "out shape mismatch");
    require(!ranges_overlap(x.data, x.bytes(), out.data, out.bytes()), kOp,
            "out must be disjoint from x");

    bool base_two_sides = false;
    if (base_kernel.ne[0] == H && base_kernel.ne[1] == 2 && base_kernel.ne[2] == 2 &&
        base_kernel.ne[3] == 1) {
        base_two_sides = true;
    } else if (base_kernel.ne[0] == H && base_kernel.ne[1] == 2 && base_kernel.ne[2] == 1 &&
               base_kernel.ne[3] == 1) {
        base_two_sides = false;
    } else {
        require(false, kOp, "base_kernel must be [H, 2, 2] or [H, 2]");
    }

    const std::int32_t G = H / opts.group_size;
    std::int32_t delta_stride   = 0;
    std::int32_t delta_side_off = 0;
    const bool delta_2d = (delta.ne[1] == W * B && delta.ne[2] == 1 && delta.ne[3] == 1);
    const bool delta_3d = (delta.ne[1] == W && delta.ne[2] == B && delta.ne[3] == 1);
    require(delta_2d || delta_3d, kOp, "invalid delta shape");
    if (delta.ne[0] == 4 * G) {
        delta_stride   = 4 * G;
        delta_side_off = opts.side * 2 * G;
    } else if (delta.ne[0] == 2 * G) {
        delta_stride   = 2 * G;
        delta_side_off = 0;
    } else {
        require(false, kOp, "delta dim 0 must be 2*G or 4*G");
    }

    if (opts.residual != nullptr && opts.residual->data != nullptr) {
        const auto& r = *opts.residual;
        require(r.dtype == DType::BF16 && r.is_contiguous() && r.ne[0] == H && r.ne[1] == W &&
                    r.ne[2] == B && r.ne[3] == 1,
                kOp, "residual shape/dtype mismatch");
    }
    if (opts.valid_columns != nullptr && opts.valid_columns->data != nullptr) {
        check_i32_contig_1d(*opts.valid_columns, B, kOp, "valid_columns");
    }
    return {H, W, B, opts.group_size, G, opts.side, delta_stride, delta_side_off, base_two_sides};
}

} // namespace ninfer::ops::common
