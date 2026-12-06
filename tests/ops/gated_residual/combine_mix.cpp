#include "support.h"
#include "mix/fp8/support.h"
#include "mix/bf16/support.h"
#include "core/platform.h"
#include "core/decode_graph.h"

namespace ninfer::test::hc {
namespace {
template <class T>
std::vector<T> repeat_catalog(const std::vector<T>& values, int count, int columns) {
    const auto stride = values.size() / count;
    std::vector<T> repeated(std::size_t(columns) * stride);
    for (int start = 0; start < columns; start += count)
        std::copy_n(values.begin(), std::min(count, columns - start) * stride,
                    repeated.begin() + start * stride);
    return repeated;
}

std::vector<float> normalized_words(const Reference& norm) {
    std::vector<float> z(norm.normalized.size());
    std::transform(norm.normalized.begin(), norm.normalized.end(), z.begin(),
                   [](double v) { return bf16_to_f32(rounded_word(v)); });
    return z;
}

struct FusedCase {
    int m;
    bool unit, final, alias;
    ops::LinearPolicy policy;
    bool mixed = false;
};

int fp8_case(mix::fp8::Weights& weights, const Fixture& catalog, const Reference& norm,
             const mix::fp8::Ref& reference, FusedCase c, bool exact_output = false) {
    namespace f   = mix::fp8;
    const int h   = weights.width;
    auto e        = cuda_environment().context.execution_view();
    auto w        = weights.bound;
    w.down.policy = c.policy;
    w.up.policy   = c.mixed ? (c.policy == ops::LinearPolicy::A16Only ? ops::LinearPolicy::AllowA8
                                                                      : ops::LinearPolicy::A16Only)
                            : c.policy;
    const ops::HcFp8FinalMixWeights final{w.down, w.up};
    const auto bytes = c.final ? ops::hc_combine_norm_mix_workspace_capacity_bytes(final, c.m, c.m)
                               : ops::hc_combine_norm_mix_workspace_capacity_bytes(w, c.m, c.m);
    f::Fixture v(weights, c.m, c.final, c.policy, w.up.policy);
    GuardedDeviceBuffer scratch(bytes), residual(c.alias ? 0 : v.dz.bytes());
    MemoryArena arena(scratch.span());
    auto b = repeat_catalog(bf16_words(catalog.block), f::Catalog, c.m);
    auto j = repeat_catalog(catalog.injection, f::Catalog, c.m);
    GuardedDeviceBuffer db(b.size() * 2), dj(j.size() * 4);
    db.copy_from_host(b.data(), db.bytes());
    dj.copy_from_host(j.data(), dj.bytes());
    Tensor block(db.span(), DType::BF16, {h, c.m}), previous(dj.span(), DType::FP32, {4, c.m});
    Tensor updated(c.alias ? v.dz.span() : residual.span(), DType::BF16, {h, 4, c.m});
    v.upload(catalog.h, e.stream());
    const auto invoke = [&] {
        if (c.unit && c.final)
            ops::hc_combine_norm_mix(v.z, block, catalog.tw, catalog.epsilon, final, arena, updated,
                                     v.x, e);
        else if (c.unit)
            ops::hc_combine_norm_mix(v.z, block, catalog.tw, catalog.epsilon, w, arena, updated,
                                     v.x, v.j, e);
        else if (c.final)
            ops::hc_combine_norm_mix(v.z, block, previous, catalog.tw, catalog.epsilon, final,
                                     arena, updated, v.x, e);
        else
            ops::hc_combine_norm_mix(v.z, block, previous, catalog.tw, catalog.epsilon, w, arena,
                                     updated, v.x, v.j, e);
    };
    if (c.m == 3 || c.m == 48 || c.m == 513 || c.m == 4096) {
        DecodeGraphDefinition definition;
        definition.capture(e.stream(), invoke);
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        graph.launch(e.stream());
        cuda_synchronize(e.stream());
        if (c.alias) v.upload(catalog.h, e.stream());
        cuda_check(cudaMemsetAsync(scratch.data(), 0xa5, scratch.bytes(), e.stream()),
                   "replace fused scratch");
        graph.launch(e.stream());
        cuda_synchronize(e.stream());
    } else {
        invoke();
        cuda_synchronize(e.stream());
    }
    int failed = v.check({}, reference, "fused FP8 M=" + std::to_string(c.m), !c.alias);
    if (exact_output) {
        std::vector<std::uint16_t> words(reference.output.size());
        std::transform(reference.output.begin(), reference.output.end(), words.begin(),
                       rounded_word);
        const auto expected = repeat_catalog(words, f::Catalog, c.m);
        failed += verify_exact("BF16 normalization before mix",
                               from_device<std::uint16_t>(v.x.data, expected.size()), expected);
    }
    const auto expected = repeat_catalog(norm.residual_words, f::Catalog, c.m);
    failed += verify_exact("fused residual",
                           from_device<std::uint16_t>(updated.data, expected.size()), expected);
    return failed + (arena.used() != 0) + scratch.verify_guards("fused workspace") +
           residual.verify_guards("updated residual");
}
} // namespace

void add_combine_mix_cases(OpSuite& suite) {
    using namespace mix::fp8;
    using enum ops::LinearPolicy;
#if NINFER_TARGET_RTX5090
    constexpr int widths[]{2048, 5120};
#else
    constexpr int widths[]{2048};
#endif
    for (int width : widths) {
#if NINFER_TARGET_SPARK
        const std::vector<int> extent{1, 3, 4, 5, 47, 48, 128, 129, 513, 4096};
#else
        const std::vector<int> extent =
            width == 5120 ? std::vector<int>{3, 33}
                          : std::vector<int>{1,  2,  3,   4,   5,   6,   8,   9,    16,   32,
                                             33, 64, 128, 129, 256, 512, 513, 1024, 4096, 8192};
#endif
        for (bool unit : {false, true}) {
            std::vector<OpCase> ids;
            std::vector<FusedCase> cases;
            for (int m : extent)
                for (bool final : {false, true})
                    for (auto policy : {AllowA8, A16Only})
                        for (bool alias : {false, true}) {
                            cases.push_back({m, unit, final, alias, policy});
                            ids.push_back({"combine-norm-mix/fp8/h" + std::to_string(width) +
                                               (unit ? "/unit" : "/weighted") +
                                               (final ? "/final" : "/block") +
                                               (policy == AllowA8 ? "/a8" : "/a16") +
                                               (alias ? "/alias" : "/disjoint") + "/m" +
                                               std::to_string(m),
                                           {{"width", std::to_string(width)},
                                            {"format", "fp8"},
                                            {"suite", "fused"}}});
                        }
            if (width == 2048 && !unit) {
                for (auto down : {AllowA8, A16Only})
                    for (int m : {3, 33, 65, 513}) {
                        cases.push_back({m, false, false, true, down, true});
                        ids.push_back({"combine-norm-mix/fp8/h2048/mixed/" +
                                           std::string(down == AllowA8 ? "a8-a16" : "a16-a8") +
                                           "/m" + std::to_string(m),
                                       {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}}});
                    }
            }
            suite.add(std::move(ids), [=](auto selected) {
                mix::fp8::Weights weights(mix::fp8::Pattern::Dense, width, width / 8);
                hc::Fixture catalog(unit ? Form::AddNorm : Form::CombineNorm, Catalog, false,
                                    width);
                catalog.set(hc::Pattern::Random);
                catalog.upload(cuda_environment().context.execution_view().stream());
                const auto norm = reference(catalog);
                auto mix_ref    = mix::fp8::reference(weights, normalized_words(norm));
                int failed      = 0;
                for (auto i : selected)
                    failed += fp8_case(weights, catalog, norm, mix_ref, cases[i]);
                return failed;
            });
        }
    }
    suite.add("combine-norm-mix/fp8/normalized-word",
              [] {
                  // Zero up weights give exactly 1/2 gates. The first two rounded streams
                  // nearly cancel, making omission of the normalized BF16 cast observable.
                  mix::fp8::Weights w(mix::fp8::Pattern::Zero, 2048, 256);
                  hc::Fixture n(Form::CombineNorm, Catalog, false, 2048);
                  n.set(hc::Pattern::Gain);
                  std::fill_n(n.weight.begin() + 2048, 2048, -2.F);
                  std::fill(n.weight.begin() + 4096, n.weight.end(), -1.F);
                  n.upload(cuda_environment().context.execution_view().stream());
                  const auto norm = reference(n);
                  const auto ref  = mix::fp8::reference(w, normalized_words(norm));
                  int failed      = 0;
                  for (int m : {1, 16, 513})
                      failed += fp8_case(w, n, norm, ref, {m, false, false, true, AllowA8}, true);
                  return failed;
              },
              {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    for (auto pattern : {hc::Pattern::Midpoint, hc::Pattern::Zero}) {
        suite.add("combine-norm-mix/fp8/" +
                      std::string(pattern == hc::Pattern::Zero ? "zero" : "midpoint"),
                  [=] {
                      mix::fp8::Weights weights(mix::fp8::Pattern::Dense, 2048, 256);
                      hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
                      catalog.set(pattern);
                      catalog.upload(cuda_environment().context.execution_view().stream());
                      const auto norm = reference(catalog);
                      const auto ref  = mix::fp8::reference(weights, normalized_words(norm));
                      int failed      = 0;
                      for (int m : {1, 16, 513})
                          failed += fp8_case(weights, catalog, norm, ref,
                                             {m, false, false, true, AllowA8});
                      return failed;
                  },
                  {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    }
    suite.add(
        "combine-norm-mix/fp8/contract",
        [] {
            namespace f = mix::fp8;
            f::Weights w(f::Pattern::Mapping, 2048, 256);
            hc::Fixture n(Form::CombineNorm, 1, true, 2048);
            n.set(hc::Pattern::Midpoint);
            const auto e = cuda_environment().context.execution_view();
            n.upload(e.stream());
            f::Fixture v(w, 1, false, AllowA8);
            const auto required = ops::hc_combine_norm_mix_workspace_capacity_bytes(w.bound, 1, 1);
            GuardedDeviceBuffer storage(required);
            MemoryArena valid(storage.span()), short_arena(storage.span().subspan(0, required - 1)),
                aliased(w.dd.span());
            const auto submit = [&](MemoryArena& arena, Tensor& out) {
                ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, w.bound, arena, n.tr,
                                         out, v.j, e);
            };
            const auto rejected = [&](auto call) {
                try {
                    call();
                } catch (const std::invalid_argument&) { return 0; } catch (const std::bad_alloc&) {
                    return 0;
                }
                return 1;
            };
            int failed = rejected([&] { submit(aliased, v.x); }) +
                         rejected([&] { submit(short_arena, v.x); }) +
                         rejected([&] { submit(valid, n.tb); });
            cuda_synchronize(e.stream());
            failed +=
                verify_exact("invalid fused call preserves residual",
                             from_device<std::uint16_t>(n.th.data, n.h.size()), bf16_words(n.h));
            const ops::HcFp8MixProfile p{ops::linear_profile(w.bound.down),
                                         ops::linear_profile(w.bound.up),
                                         {QType::BF16, 4, 8192, A16Only, QuantLayout::Contiguous}};
            for (auto [first, last] : {std::pair{1, 9},
                                       {8, 33},
                                       {47, 49},
                                       {63, 65},
                                       {95, 97},
                                       {128, 513},
                                       {512, 1025},
                                       {1, 8192}}) {
                const auto bytes =
                    ops::hc_combine_norm_mix_workspace_capacity_bytes(p, first, last);
                for (int m : {first, last, 8, 9, 47, 48, 63, 64, 65, 96, 97, 128, 129, 512, 513})
                    if (m >= first && m <= last)
                        failed += ops::hc_combine_norm_mix_workspace_capacity_bytes(w.bound, m, m) >
                                  bytes;
            }
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    for (bool final : {false, true}) {
        suite.add(final ? "combine-norm-mix/bf16/unit-final/alias" : "combine-norm-mix/bf16/alias",
                  [=] {
                      namespace f = mix::bf16;
                      auto e      = cuda_environment().context.execution_view();
                      hc::Fixture n(final ? Form::AddNorm : Form::CombineNorm, 3, true);
                      n.set(hc::Pattern::Midpoint);
                      n.upload(e.stream());
                      const auto norm = reference(n);
                      f::Weights w(final ? f::Kind::Final : f::Kind::Block, f::Pattern::Dense);
                      f::Fixture v(w, 3);
                      const ops::HcBf16MixWeights block{w.down, w.up};
                      const ops::HcBf16FinalMixWeights last{w.down, w.up};
                      GuardedDeviceBuffer scratch(
                          final ? ops::hc_combine_norm_mix_workspace_capacity_bytes(last, 3, 3)
                                : ops::hc_combine_norm_mix_workspace_capacity_bytes(block, 3, 3));
                      MemoryArena arena(scratch.span());
                      if (final)
                          ops::hc_combine_norm_mix(n.th, n.tb, n.tw, n.epsilon, last, arena, n.tr,
                                                   v.x, e);
                      else
                          ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, block, arena,
                                                   n.tr, v.x, v.j, e);
                      cuda_synchronize(e.stream());
                      return f::verify(v, f::reference(w, normalized_words(norm)), "fused BF16") +
                             verify_exact("fused BF16 residual",
                                          from_device<std::uint16_t>(n.tr.data, n.h.size()),
                                          norm.residual_words);
                  },
                  {{"format", "bf16"}, {"width", "2560"}, {"suite", "fused"}});
    }
}
} // namespace ninfer::test::hc
