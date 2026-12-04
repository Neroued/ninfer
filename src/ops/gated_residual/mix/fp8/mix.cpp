#include "ops/gated_residual/mix/fp8/operands.h"
#include "core/platform.h"
#include "ops/common/host/operands.h"
#include "ops/gated_residual/operands.h"
#include <array>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::hc::mix::fp8 {
#if !NINFER_TARGET_RTX5090
const Implementation& implementation(LinearProfile, LinearProfile) {
    throw std::invalid_argument("hc_mix FP8: unsupported backend");
}
#endif
namespace {
constexpr const char* kOp  = "hc_mix FP8";
constexpr int kInputRanges = 7;

void require(bool x, const char* why) {
    if (!x) throw std::invalid_argument(std::string(kOp) + ": " + why);
}

const Implementation& profile(LinearProfile d, LinearProfile u, const LinearProfile* j, int first,
                              int last) {
    require(first > 0 && last >= first, "invalid column interval");
    const auto fp = [](LinearProfile p) {
        return p.qtype == QType::FP8_E4M3FN_ROW_BF16 && p.layout == QuantLayout::RowScale &&
               (p.policy == LinearPolicy::A16Only || p.policy == LinearPolicy::AllowA8);
    };
    require(fp(d) && fp(u), "unsupported format or policy");
    const auto& target = implementation(d, u);
    if (j)
        require(j->qtype == QType::BF16 && j->layout == QuantLayout::Contiguous &&
                    j->n == hc::kStreams && j->k == d.k && j->policy == LinearPolicy::A16Only,
                "invalid injection profile");
    return target;
}

LinearProfile injection_profile(const Weight& j) {
    return {j.qtype, j.n, j.k, LinearPolicy::A16Only, j.layout};
}

std::array<common::operand::Range, kInputRanges + 2> inputs(Weights w, const Tensor& z) {
    const int total = w.down.weight.k;
    std::array<common::operand::Range, kInputRanges + 2> a{};
    a[0]  = common::operand::range(z.data, z.bytes(), kOp);
    int i = 1;
    for (const auto* p : {&w.down, &w.up}) {
        const auto g = common::validate_fp8_weight(p->weight, kOp);
        a[i++]       = common::operand::range(p->weight.qdata, g.code_plane_bytes, kOp);
        a[i++]       = common::operand::range(p->weight.scales, g.scale_plane_bytes, kOp);
    }
    if (w.injection) {
        const auto& j = *w.injection;
        require(j.ndim == 2 && j.shape[0] == hc::kStreams && j.shape[1] == total &&
                    j.shape[2] == 1 && j.shape[3] == 1 && j.padded_shape[0] == hc::kStreams &&
                    j.padded_shape[1] == total && j.padded_shape[2] == 1 &&
                    j.padded_shape[3] == 1 && !j.qhigh && !j.scales && !j.high_plane_bytes &&
                    !j.group_size && !j.group &&
                    j.payload_bytes >= std::uint64_t(hc::kStreams) * total * 2,
                "invalid compact BF16 injection");
        require(common::operand::aligned(j.qdata, 16), "injection alignment");
        a[i] = common::operand::range(j.qdata, std::uint64_t(hc::kStreams) * total * 2, kOp);
    }
    return a;
}

common::operand::Range tensor(const Tensor& t, DType type, int n, int s, int m, Device dev) {
    common::operand::device(t.device, dev, kOp, "tensor");
    require(t.dtype == type && t.ne[0] == n && t.ne[1] == s && t.ne[2] == m && t.ne[3] == 1 &&
                t.is_contiguous() && common::operand::aligned(t.data, 16),
            "invalid tensor shape, dtype, strides or alignment");
    return common::operand::range(t.data, t.bytes(), kOp);
}

std::size_t checked_capacity(LinearProfile d, LinearProfile u, const LinearProfile* j, int first,
                             int last) {
    return profile(d, u, j, first, last).capacity(d.policy, u.policy, j != nullptr, first, last);
}

auto binding(Weights w, const Tensor& z, MemoryArena& arena, Tensor& out, Tensor* j,
             CudaExecutionView e) {
    const auto jp = w.injection ? injection_profile(*w.injection) : LinearProfile{};
    const int m   = z.ne[2];
    const auto& target =
        profile(linear_profile(w.down), linear_profile(w.up), w.injection ? &jp : nullptr, m, m);
    common::operand::device(arena.device(), e.device(), kOp, "workspace");
    for (const auto* p : {&w.down.weight, &w.up.weight, w.injection})
        if (p) common::operand::device(p->device, e.device(), kOp, "weight");
    const int width = target.width;
    (void)tensor(z, DType::BF16, width, hc::kStreams, m, e.device());
    const auto x = tensor(out, DType::BF16, width, m, 1, e.device());
    auto ins     = inputs(w, z);
    for (auto r : ins) common::operand::disjoint(x, r, kOp);
    common::operand::Range jr{};
    if (j) {
        jr = tensor(*j, DType::FP32, hc::kStreams, m, 1, e.device());
        common::operand::disjoint(x, jr, kOp);
        for (auto r : ins) common::operand::disjoint(jr, r, kOp);
    }
    ins[kInputRanges]     = x;
    ins[kInputRanges + 1] = jr;
    return std::pair{&target, ins};
}

void execute(Weights w, const Tensor& z, MemoryArena& arena, Tensor& out, Tensor* j,
             CudaExecutionView e) {
    const auto [target, ins] = binding(w, z, arena, out, j, e);
    auto scope               = arena.scope();
    target->launch(w, z, out, j, {arena, ins}, e);
}
} // namespace

void validate_mix(Weights w, const Tensor& z, MemoryArena& arena, Tensor& x, Tensor* j,
                  CudaExecutionView e, common::operand::Range scratch,
                  common::operand::Range updated) {
    const auto [target, ranges] = binding(w, z, arena, x, j, e);
    for (auto r : ranges) common::operand::disjoint(scratch, r, kOp);
    // ranges[0] is the updated residual used as the logical mix shape.
    for (std::size_t i = 1; i < ranges.size(); ++i)
        common::operand::disjoint(updated, ranges[i], kOp);
}

MemorySpan Workspace::reserve(std::size_t bytes) const {
    auto mem        = arena.alloc_bytes(bytes, 256);
    const auto work = common::operand::range(mem.data, mem.bytes, kOp);
    for (auto operand : operands) common::operand::disjoint(work, operand, kOp);
    return mem;
}

Scratch Workspace::allocate(Layout l) const {
    const auto mem = reserve(l.bytes);
    Scratch s{};
    s.u = l.u.bytes ? static_cast<__nv_bfloat16*>(l.u.bind(mem).data) : nullptr;
    if (l.codes.bytes) {
        s.encoded.codes  = static_cast<std::uint8_t*>(l.codes.bind(mem).data);
        s.encoded.scales = static_cast<float*>(l.scales.bind(mem).data);
    }
    if (l.partials.bytes) s.encoded.partials = static_cast<float*>(l.partials.bind(mem).data);
    return s;
}
} // namespace ninfer::ops::detail::hc::mix::fp8

namespace ninfer::ops {
namespace f = detail::hc::mix::fp8;

void hc_mix(const Tensor& z, const HcFp8MixWeights& w, MemoryArena& a, Tensor& x, Tensor& j,
            CudaExecutionView e) {
    f::execute({w.down, w.up, &w.injection}, z, a, x, &j, e);
}

void hc_mix(const Tensor& z, const HcFp8FinalMixWeights& w, MemoryArena& a, Tensor& x,
            CudaExecutionView e) {
    f::execute({w.down, w.up, nullptr}, z, a, x, nullptr, e);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8MixProfile& p, int first, int last) {
    return f::checked_capacity(p.down, p.up, &p.injection, first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8FinalMixProfile& p, int first, int last) {
    return f::checked_capacity(p.down, p.up, nullptr, first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8MixWeights& w, int first, int last) {
    return hc_mix_workspace_capacity_bytes(HcFp8MixProfile{linear_profile(w.down),
                                                           linear_profile(w.up),
                                                           f::injection_profile(w.injection)},
                                           first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8FinalMixWeights& w, int first, int last) {
    return hc_mix_workspace_capacity_bytes(
        HcFp8FinalMixProfile{linear_profile(w.down), linear_profile(w.up)}, first, last);
}
} // namespace ninfer::ops
