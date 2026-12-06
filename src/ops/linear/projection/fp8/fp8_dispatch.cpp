#include "ops/linear/projection/fp8/fp8_dispatch.h"
#include "core/platform.h"
#include "ops/common/host/operands.h"
#include "ops/linear/projection/fp8/fp8_shapes.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
const std::array kShapes{&kFp8N14336K5120, &kFp8N16384K5120,  &kFp8N34816K5120,
#if NINFER_TARGET_RTX5090
                         &kFp8N14976K5120, &kFp8N5120K5120,   &kFp8N2048K2048,
                         &kFp8N2048K4096,  &kFp8N248320K2048,
#endif
                         &kFp8N5120K6144,  &kFp8N5120K17408,  &kFp8N248320K5120};

const Fp8LinearShape& resolve_shape(std::int32_t n, std::int32_t k, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("fp8 linear: unsupported policy");
    for (const auto* shape : kShapes)
        if (shape->n == n && shape->k == k) return *shape;
    throw std::invalid_argument("fp8 linear: unsupported shape");
}
} // namespace

std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t n, std::int32_t k, LinearPolicy policy,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("fp8 linear workspace: invalid token interval");
    const auto& shape = resolve_shape(n, k, policy);
    return allows_a8(policy) && shape.uses_a8(min_tokens, max_tokens)
               ? fp8_a8_workspace_capacity_bytes(
                     max_tokens, k,
                     shape.partial_capacity_bytes
                         ? shape.partial_capacity_bytes(min_tokens, max_tokens)
                         : 0)
               : 0;
}

bool fp8_linear_uses_a8(std::int32_t n, std::int32_t k, LinearPolicy policy,
                        std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("fp8 linear: invalid token interval");
    const auto& shape = resolve_shape(n, k, policy);
    return allows_a8(policy) && shape.a8 != nullptr && shape.uses_a8(min_tokens, max_tokens);
}

std::size_t fp8_linear_partial_capacity_bytes(std::int32_t n, std::int32_t k, LinearPolicy policy,
                                              std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("fp8 linear: invalid token interval");
    const auto& shape = resolve_shape(n, k, policy);
    if (!allows_a8(policy) || !shape.uses_a8(min_tokens, max_tokens) ||
        shape.partial_capacity_bytes == nullptr)
        return 0;
    return shape.partial_capacity_bytes(min_tokens, max_tokens);
}

void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  MemoryArena* workspace, cudaStream_t stream) {
    common::validate_fp8_weight(weight, "fp8 linear");
    if (x.ne[1] <= 0) throw std::invalid_argument("fp8 linear: T must be positive");
    const auto& shape = resolve_shape(weight.n, weight.k, policy);
    if (!allows_a8(policy) || !shape.uses_a8(x.ne[1], x.ne[1]))
        return shape.a16(x, weight, out, stream);
    if (workspace == nullptr)
        throw std::invalid_argument("fp8 A8 linear requires caller workspace");
    auto scope         = workspace->scope();
    const auto scratch = allocate_fp8_a8_workspace(
        *workspace, x.ne[1], weight.k,
        shape.partial_capacity_bytes ? shape.partial_capacity_bytes(x.ne[1], x.ne[1]) : 0);
    shape.a8(x, weight, out, scratch, stream);
}

void fp8_dispatch_prequantized(std::int32_t tokens, const Weight& weight, Tensor& out,
                               LinearPolicy policy, Fp8A8Workspace scratch, cudaStream_t stream) {
    common::validate_fp8_weight(weight, "fp8 linear");
    if (tokens <= 0) throw std::invalid_argument("fp8 linear: T must be positive");
    const auto& shape = resolve_shape(weight.n, weight.k, policy);
    if (!allows_a8(policy) || shape.a8 == nullptr || !shape.uses_a8(tokens, tokens))
        throw std::invalid_argument("fp8 linear: prequantized A8 route not active");
    Tensor prequantized{};
    prequantized.dtype = DType::BF16;
    prequantized.ne[0] = weight.k;
    prequantized.ne[1] = tokens;
    prequantized.ne[2] = 1;
    prequantized.ne[3] = 1;
    shape.a8(prequantized, weight, out, scratch, stream);
}
} // namespace ninfer::ops::detail
