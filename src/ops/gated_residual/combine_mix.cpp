#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/mix/bf16/operands.h"

namespace ninfer::ops {
namespace {
namespace hc          = detail::hc;
namespace fp8         = hc::mix::fp8;
namespace bf          = hc::mix::bf16;
namespace operand     = common::operand;
constexpr char name[] = "hc_combine_norm_mix";

LinearProfile profile(LinearProfile p) { return p; }

LinearProfile profile(const SingleProjectionWeight& w) { return linear_profile(w); }

LinearProfile profile(const Weight& w) {
    return {w.qtype, w.n, w.k, LinearPolicy::A16Only, w.layout};
}

template <class W>
auto down(const W& w) {
    if constexpr (requires { w.down_injection; })
        return profile(w.down_injection);
    else
        return profile(w.down);
}

template <class W>
const fp8::FusedImplementation* native(const W& w) {
    if constexpr (requires { w.down; }) {
        const auto d = down(w);
        if (d.qtype == QType::FP8_E4M3FN_ROW_BF16)
            return fp8::implementation(d, profile(w.up)).fused;
    }
    return nullptr;
}

template <class W>
std::size_t fused_capacity(const W& w, int first, int last) {
    const auto mix = hc_mix_workspace_capacity_bytes(w, first, last);
    if (auto* impl = native(w))
        return impl->capacity(
            down(w).policy, profile(w.up).policy, requires { w.injection; }, first, last);
    return std::size_t(down(w).k) * last * 2 + mix;
}

template <class Weights>
void combine_mix(const Tensor& residual, const Tensor& block, const Tensor* previous,
                 const Tensor& gain, float eps, const Weights& weights, MemoryArena& arena,
                 Tensor& updated, Tensor& x, Tensor* j, CudaExecutionView e) {
    const auto form = previous ? hc::Form::CombineNorm : hc::Form::AddNorm;
    auto o = hc::validate(form, residual, &block, previous, &gain, eps, &updated, nullptr, e, name);
    operand::device(arena.device(), e.device(), name, "workspace");
    auto scope = arena.scope();
    std::visit(
        [&](const auto& w) {
            const auto storage = arena.alloc_bytes(fused_capacity(w, o.columns, o.columns), 256);
            const auto work    = operand::range(storage.data, storage.bytes, name);
            for (const auto* t :
                 {&residual, &block, previous, &gain, static_cast<const Tensor*>(&updated)}) {
                if (!t) continue;
                const auto r = operand::range(t->data, t->bytes(), name);
                operand::disjoint(work, r, name);
                operand::disjoint(operand::range(x.data, x.bytes(), name), r, name);
                if (j) operand::disjoint(operand::range(j->data, j->bytes(), name), r, name);
            }
            MemoryArena local(storage);
            if constexpr (requires { w.up.policy; }) {
                const Weight* injection = nullptr;
                if constexpr (requires { w.injection; }) injection = &w.injection;
                const fp8::Weights bound{w.down, w.up, injection};
                fp8::validate_mix(bound, updated, local, x, j, e, work,
                                  operand::range(updated.data, updated.bytes(), name));
                if (auto* impl = native(w)) {
                    impl->launch(bound, o, x, j, storage, e);
                    return;
                }
            } else {
                const auto bound = [&] {
                    if constexpr (requires { w.down_injection; })
                        return bf::Weights{bf::Kind::Block, w.down_injection, w.up};
                    else
                        return bf::Weights{bf::Kind::Final, w.down, w.up};
                }();
                (void)bf::validate(bound, updated, x, j, e);
                bf::validate_scratch(bound, updated, x, j, storage);
                for (const auto* weight : {&bound.down, &bound.up})
                    operand::disjoint(
                        operand::range(updated.data, updated.bytes(), name),
                        operand::range(weight->qdata, std::size_t(weight->n) * weight->k * 2, name),
                        name);
            }
            auto z       = local.alloc(DType::BF16, {o.width, hc::kStreams, o.columns});
            o.normalized = z.data;
            hc::launch_norm_combine(form, o, e);
            if constexpr (requires { w.injection; } || requires { w.down_injection; })
                hc_mix(z, w, local, x, *j, e);
            else
                hc_mix(z, w, local, x, e);
        },
        weights);
}
} // namespace

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block, const Tensor& previous,
                         const Tensor& norm_weight, float epsilon, const HcMixWeights& weights,
                         MemoryArena& workspace, Tensor& updated, Tensor& output, Tensor& next,
                         CudaExecutionView execution) {
    combine_mix(residual, block, &previous, norm_weight, epsilon, weights, workspace, updated,
                output, &next, execution);
}

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block, const Tensor& norm_weight,
                         float epsilon, const HcMixWeights& weights, MemoryArena& workspace,
                         Tensor& updated, Tensor& output, Tensor& next,
                         CudaExecutionView execution) {
    combine_mix(residual, block, nullptr, norm_weight, epsilon, weights, workspace, updated, output,
                &next, execution);
}

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block, const Tensor& previous,
                         const Tensor& norm_weight, float epsilon, const HcFinalMixWeights& weights,
                         MemoryArena& workspace, Tensor& updated, Tensor& output,
                         CudaExecutionView execution) {
    combine_mix(residual, block, &previous, norm_weight, epsilon, weights, workspace, updated,
                output, nullptr, execution);
}

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block, const Tensor& norm_weight,
                         float epsilon, const HcFinalMixWeights& weights, MemoryArena& workspace,
                         Tensor& updated, Tensor& output, CudaExecutionView execution) {
    combine_mix(residual, block, nullptr, norm_weight, epsilon, weights, workspace, updated, output,
                nullptr, execution);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcMixWeights& weights,
                                                         std::int32_t first, std::int32_t last) {
    return std::visit([&](const auto& w) { return fused_capacity(w, first, last); }, weights);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcMixProfile& weights,
                                                         std::int32_t first, std::int32_t last) {
    return std::visit([&](const auto& w) { return fused_capacity(w, first, last); }, weights);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcFinalMixWeights& weights,
                                                         std::int32_t first, std::int32_t last) {
    return std::visit([&](const auto& w) { return fused_capacity(w, first, last); }, weights);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcFinalMixProfile& weights,
                                                         std::int32_t first, std::int32_t last) {
    return std::visit([&](const auto& w) { return fused_capacity(w, first, last); }, weights);
}
} // namespace ninfer::ops
