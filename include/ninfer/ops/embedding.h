#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/types.h"

#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

struct EmbeddingOptions {
    std::int32_t vocab_begin = 0;    // VocabTP shard start ID; out-of-shard IDs produce 0
    float scale              = 1.0F; // Optional in-register multiplier (e.g. sqrt(H))
    bool add_to              = false;// true: out += scale * embed(id); false: out = scale * embed(id)
};

// out[d, t] = (add_to ? out[d, t] : 0) + scale * decode(table)[ids[t] - vocab_begin, d]
// Supports BF16 (Contiguous), Q8_G32_FP16 (RowSplit), Q6_G64_FP16 (RowSplit), and
// FP8_E4M3FN_ROW_BF16 (RowScale). ids: contiguous Device I32 [T]; out: contiguous Device BF16 [D, T].
// Out-of-shard IDs (ids[t] < vocab_begin || ids[t] >= vocab_begin + table.n) contribute 0.
void embedding(const Tensor& ids, const Weight& table, Tensor& out, const ExecutionView& exec,
               EmbeddingOptions opts = {});

// 2D bilinear visual position embedding lookup + residual add:
//   x[d, p] += sum_{c=0..3} table[d, indices[c, p]] * weights[c, p]
// table: BF16 [D, R]; indices: I32 [4, P]; weights: FP32 [4, P]; x: BF16 [D, P].
void embedding_interpolate_add(const Tensor& table, const Tensor& indices, const Tensor& weights,
                               Tensor& x, const ExecutionView& exec);

} // namespace ninfer::ops
