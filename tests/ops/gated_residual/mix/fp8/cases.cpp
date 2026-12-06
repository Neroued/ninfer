#include "support.h"
#include "core/decode_graph.h"
#include "core/platform.h"

namespace ninfer::test::hc {
void add_fp8_mix_cases(OpSuite& suite) {
    namespace f = mix::fp8;
    using enum ops::LinearPolicy;

    struct Case {
        int m;
        bool final, graph;
        ops::LinearPolicy policy;
        bool mixed = false;
    };

#if NINFER_TARGET_RTX5090
    constexpr std::pair<int, int> geometries[]{{5120, 640}, {2048, 256}};
#else
    constexpr std::pair<int, int> geometries[]{{2048, 256}};
#endif
    for (const auto [width, rank] : geometries) {
        const auto geometry = "/fp8/h" + std::to_string(width);
        for (auto pattern :
             {f::Pattern::Dense, f::Pattern::Mapping, f::Pattern::Saturation, f::Pattern::Zero}) {
            std::vector<Case> cases;
            for (bool final : {false, true}) {
                if (pattern == f::Pattern::Dense && width == 2048) {
#if NINFER_TARGET_SPARK
                    for (int m : {1, 4, 5, 63, 64, 65, 128, 129, 512, 513, 4096})
                        cases.push_back({m, final, m == 1 || m == 64 || m == 129, AllowA8});
                    for (int m : {3, 5, 129, 4096})
                        cases.push_back({m, final, m == 5, A16Only});
                    for (auto p : {A16Only, AllowA8}) {
                        cases.push_back({65, final, true, p, true});
                        cases.push_back({129, final, true, p, true});
                    }
#else
                    for (int m : {1,   2,    4,    5,    8,    9,    16,   17,   32,
                                  33,  128,  129,  256,  257,  320,  321,  511,  512,
                                  513, 1024, 1025, 2048, 2049, 2815, 2816, 2817, 4096})
                        cases.push_back(
                            {m, final, m == 1 || m == 17 || m == 33 || m == 4096, AllowA8});
                    for (int m : {2, 4, 5, 8, 9, 16, 17, 64, 65, 128, 129, 512, 513, 1024, 1025})
                        cases.push_back({m, final, m == 2 || m == 65, A16Only});
                    // Mixed policies exercise distinct down reductions and the BF16-to-A8 seam.
                    for (int m : {9, 16, 17, 32, 33, 96, 97})
                        cases.push_back({m, final, m == 97, AllowA8, true});
                    for (int m : {9, 32, 33, 65, 321})
                        cases.push_back({m, final, m == 9, A16Only, true});
#endif
                } else if (pattern == f::Pattern::Dense) {
                    for (int m : {1,  2,   4,   5,   16,  17,  32,  33,   34,   64,   65,
                                  66, 128, 129, 130, 320, 321, 322, 1024, 1025, 1026, 2048})
                        cases.push_back(
                            {m, final, m == 1 || m == 128 || m == 129 || m == 2048, AllowA8});
                    cases.push_back({1, final, false, A16Only});
                    cases.push_back({2, final, true, A16Only});
                    cases.push_back({4, final, true, A16Only});
                    cases.push_back({512, final, true, A16Only});
                    cases.push_back({16, final, true, A16Only, true});
                    cases.push_back({16, final, true, AllowA8, true});
                    cases.push_back({48, final, true, A16Only, true});
                    cases.push_back({48, final, true, AllowA8, true});
                } else {
                    cases.push_back({3, final, false, AllowA8});
                    cases.push_back({33, final, true, AllowA8});
                }
            }
            std::vector<OpCase> catalogue;
            for (auto c : cases)
                catalogue.push_back(
                    {std::string(c.final ? "final-mix" : "block-mix") + geometry + "/p" +
                         std::to_string(int(pattern)) + "/m" + std::to_string(c.m) +
                         (c.policy == A16Only ? "/a16" : "/a8") + (c.mixed ? "/mixed-up" : "") +
                         (c.graph ? "/graph" : "/eager"),
                     {{"format", "fp8"},
                      {"width", std::to_string(width)},
                      {"execution", c.graph ? "graph" : "eager"}}});
            suite.add(std::move(catalogue), [=](auto selected) {
                f::Weights weights(pattern, width, rank);
                const auto values    = f::input(weights);
                const auto ref       = f::reference(weights, values);
                const bool any_graph = std::any_of(selected.begin(), selected.end(),
                                                   [&](auto i) { return cases[i].graph; });
                auto next            = any_graph ? f::input(weights, 1) : std::vector<float>{};
                auto next_ref        = any_graph ? f::reference(weights, next) : f::Ref{};
                auto e               = cuda_environment().context.execution_view();
                int failed           = 0;
                for (auto i : selected) {
                    auto c = cases[i];
                    f::Fixture fixture(weights, c.m, c.final, c.policy,
                                       c.mixed ? (c.policy == A16Only ? AllowA8 : A16Only)
                                               : c.policy);
                    fixture.upload(values, e.stream());
                    DecodeGraphDefinition definition;
                    DecodeGraphExecutable graph;
                    if (c.graph) {
                        definition.capture(e.stream(), [&] { fixture.invoke(e); });
                        graph.instantiate(definition);
                        graph.launch(e.stream());
                    } else
                        fixture.invoke(e);
                    cuda_synchronize(e.stream());
                    const auto policy_name = [](ops::LinearPolicy policy) {
                        return policy == A16Only ? "a16" : "a8";
                    };
                    std::string label = std::string(c.final ? "Final" : "Block") + " FP8 HC h" +
                                        std::to_string(width) + " down=" + policy_name(c.policy) +
                                        " up=" + policy_name(fixture.up_policy) +
                                        " pattern=" + std::to_string(int(pattern)) +
                                        " M=" + std::to_string(c.m);
                    failed += fixture.check(values, ref, label, c.graph || c.m <= 32);
                    if (c.graph) {
                        fixture.upload(next, e.stream());
                        graph.launch(e.stream());
                        cuda_synchronize(e.stream());
                        failed += fixture.check(next, next_ref, label + " changed input");
                    }
                }
                failed +=
                    verify_exact("HC FP8 down preserved",
                                 from_device<std::uint8_t>(weights.dd.data(), weights.dd.bytes()),
                                 weights.down.payload);
                failed +=
                    verify_exact("HC FP8 up preserved",
                                 from_device<std::uint8_t>(weights.du.data(), weights.du.bytes()),
                                 weights.up.payload);
                failed += verify_exact(
                    "HC BF16 injection preserved",
                    from_device<std::uint16_t>(weights.dj.data(), weights.inject.bits.size()),
                    weights.inject.bits);
                return failed + weights.dd.verify_guards("down") + weights.du.verify_guards("up") +
                       weights.dj.verify_guards("inject");
            });
        }
        suite.add(
            "block-mix" + geometry + "/contract",
            [=] {
                f::Weights w(f::Pattern::Mapping, width, rank);
                auto e = cuda_environment().context.execution_view();
                f::Fixture v(w, 3, false, AllowA8);
                auto z = f::input(w);
                v.upload(z, e.stream());
                int failed        = 0;
                const auto reject = [&](auto call) {
                    try {
                        call();
                        ++failed;
                    } catch (const std::invalid_argument&) {
                    } catch (const std::out_of_range&) {}
                };
                auto saved = w.bound;
                w.bound.down.weight.n -= 1;
                reject([&] { v.invoke(e); });
                w.bound             = saved;
                w.bound.down.policy = ops::LinearPolicy::AllowA4;
                reject([&] { ops::hc_mix(v.z, w.bound, v.arena, v.x, v.j, e); });
                w.bound                 = saved;
                w.bound.injection.qtype = QType::FP8_E4M3FN_ROW_BF16;
                reject([&] { v.invoke(e); });
                w.bound  = saved;
                auto old = v.x;
                v.x.data = v.z.data;
                reject([&] { v.invoke(e); });
                v.x      = old;
                old      = v.j;
                v.j.data = v.x.data;
                reject([&] { v.invoke(e); });
                v.j = old;
                old = v.z;
                v.z.nb[1] += 16;
                reject([&] { v.invoke(e); });
                v.z        = old;
                old        = v.z;
                v.z.device = Device::cpu();
                reject([&] { v.invoke(e); });
                v.z = old;
                MemoryArena too_small(v.scratch.span().subspan(0, v.scratch.bytes() - 1));
                try {
                    ops::hc_mix(v.z, w.bound, too_small, v.x, v.j, e);
                    ++failed;
                } catch (const std::bad_alloc&) {}
                MemoryArena overlap(w.dd.span());
                reject([&] { ops::hc_mix(v.z, w.bound, overlap, v.x, v.j, e); });
                reject([&] { (void)ops::hc_mix_workspace_capacity_bytes(w.bound, 0, 3); });
                const ops::HcFp8MixProfile p{
                    ops::linear_profile(w.bound.down),
                    ops::linear_profile(w.bound.up),
                    {QType::BF16, 4, w.total, A16Only, QuantLayout::Contiguous}};
                for (auto policy : {A16Only, AllowA8}) {
                    auto bound        = w.bound;
                    bound.down.policy = bound.up.policy = policy;
                    DeviceBuffer storage(e.device(),
                                         ops::hc_mix_workspace_capacity_bytes(bound, 1, 8));
                    MemoryArena arena(storage.span());
                    for (int m : {1, 4, 5, 8}) {
                        f::Fixture small(w, m, false, policy);
                        small.upload(z, e.stream());
                        ops::hc_mix(small.z, bound, arena, small.x, small.j, e);
                        cuda_synchronize(e.stream());
                    }
                }
                const int other_rank = width == 2048 ? 640 : 256;
                auto incompatible    = p;
                incompatible.down.n  = other_rank;
                incompatible.up.k    = other_rank;
                reject([&] { (void)ops::hc_mix_workspace_capacity_bytes(incompatible, 1, 8); });
                const ops::HcFp8FinalMixProfile incompatible_final{incompatible.down,
                                                                   incompatible.up};
                reject(
                    [&] { (void)ops::hc_mix_workspace_capacity_bytes(incompatible_final, 1, 8); });
                auto bad        = w.bound;
                bad.up.weight.k = other_rank;
                reject([&] { ops::hc_mix(v.z, bad, v.arena, v.x, v.j, e); });
                reject([&] {
                    ops::hc_mix(v.z, ops::HcFp8FinalMixWeights{bad.down, bad.up}, v.arena, v.x, e);
                });
                for (auto down : {A16Only, AllowA8})
                    for (auto up : {A16Only, AllowA8}) {
                        auto block        = p;
                        block.down.policy = down;
                        block.up.policy   = up;
                        const ops::HcFp8FinalMixProfile final{block.down, block.up};
                        const auto intervals = [&](const auto& profile) {
                            for (auto [first, last] : {std::pair{1, 5},
                                                       {3, 8},
                                                       {4, 17},
                                                       {17, 33},
                                                       {32, 129},
                                                       {128, 129},
                                                       {511, 513},
                                                       {1024, 1025},
                                                       {2815, 2817},
                                                       {1, 4096}}) {
                                const auto cap =
                                    ops::hc_mix_workspace_capacity_bytes(profile, first, last);
                                std::size_t peak = 0;
                                for (int m = first; m <= last; ++m)
                                    peak = std::max(
                                        peak, ops::hc_mix_workspace_capacity_bytes(profile, m, m));
                                if (cap != peak) {
                                    std::cerr << "FP8 HC h" << width
                                              << " interval capacity M=" << first << ".." << last
                                              << ": " << cap << " vs. " << peak << '\n';
                                    ++failed;
                                }
                            }
                        };
                        intervals(block);
                        intervals(final);
                    }
                return failed;
            },
            {{"format", "fp8"}, {"width", std::to_string(width)}});
    }
}
} // namespace ninfer::test::hc
