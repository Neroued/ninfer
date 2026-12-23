#include "ninfer/ops/normalization.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

float decode(std::uint16_t word) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16);
}

std::uint16_t encode(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

} // namespace

// Synchronous CPU implementation for the CPU-only numerical contract.
void embedding_paired_rmsnorm_concat(const Tensor& ids, const Weight& token_embedding,
                                     const Tensor& hidden, const Tensor& embedding_weight,
                                     const Tensor& hidden_weight, const Tensor& positions,
                                     float epsilon, Tensor& out, const ExecutionView&,
                                     bool unit_offset) {
    const int d = token_embedding.k, m = ids.ne[0];
    const auto valid = [](const Tensor& t, DType type, int rows, int cols = 1) {
        return t.memory_kind == MemoryKind::Cpu && t.dtype == type && t.is_contiguous() &&
               t.ne[0] == rows && t.ne[1] == cols && t.ne[2] == 1 && t.ne[3] == 1;
    };
    const auto gain = [&](const Tensor& w) {
        return valid(w, DType::BF16, d) || valid(w, DType::FP32, d);
    };
    if (token_embedding.memory_kind != MemoryKind::Cpu || token_embedding.qtype != QType::BF16 ||
        token_embedding.layout != QuantLayout::Contiguous || token_embedding.n <= 0 || d <= 0 ||
        !valid(ids, DType::I32, m) || !valid(positions, DType::I32, m) ||
        !valid(hidden, DType::BF16, d, m) || !valid(out, DType::BF16, 2 * d, m) ||
        !gain(embedding_weight) || !gain(hidden_weight) || !(epsilon > 0) ||
        !std::isfinite(epsilon)) {
        throw std::invalid_argument("embedding_paired_rmsnorm_concat: invalid CPU operands");
    }

    const auto normalize = [&](const std::uint16_t* x, const Tensor& w, std::uint16_t* y) {
        double ss = 0;
        for (int i = 0; i < d; ++i) {
            const double value = decode(x[i]);
            ss += value * value;
        }
        const double inv = 1.0 / std::sqrt(ss / d + epsilon);
        for (int i = 0; i < d; ++i) {
            const double scale = w.dtype == DType::BF16
                                     ? decode(static_cast<const std::uint16_t*>(w.data)[i])
                                     : static_cast<const float*>(w.data)[i];
            y[i] = encode(static_cast<float>(decode(x[i]) * inv * (scale + unit_offset)));
        }
    };
    const auto* table = static_cast<const std::uint16_t*>(token_embedding.qdata);
    for (int col = 0; col < m; ++col) {
        const int id      = static_cast<const std::int32_t*>(ids.data)[col];
        const auto offset = static_cast<std::size_t>(col) * d;
        auto* dst         = static_cast<std::uint16_t*>(out.data) + 2 * offset;
        if (static_cast<const std::int32_t*>(positions.data)[col] && id >= 0 &&
            id < token_embedding.n) {
            normalize(table + static_cast<std::size_t>(id) * d, embedding_weight, dst);
        } else {
            std::fill_n(dst, d, 0);
        }
        normalize(static_cast<const std::uint16_t*>(hidden.data) + offset, hidden_weight, dst + d);
    }
}

} // namespace ninfer::ops
