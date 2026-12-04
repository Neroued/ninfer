#include "ops/linear/split/runner.h"
#include "core/platform.h"
#include "ninfer/ops/linear_split.h"

#include <iostream>
#include <limits>

namespace ninfer::test::linear_split {
namespace {

void add_q8_attention_splits(Suite& suite, ReductionCriterion a16) {
    using Policy = ops::LinearPolicy;
    for (const std::vector<int>& rows : {std::vector{2048, 256, 256}, std::vector{256, 256, 2048},
                                         std::vector{1, 257, 3, 64, 7, 8, 9, 32, 2179}}) {
        const bool attention = rows.size() == 3;
        Profile profile{2048, {{QType::Q8_G32_FP16, 2560, 347U}}, rows, {}, a16};
        profile.binding        = attention ? Binding::LinearInputs : Binding::Direct;
        profile.zero_workspace = true;
        int begin              = 0;
        for (int count : rows) {
            profile.regions.push_back({begin, count});
            begin += count;
        }

        std::vector<Invocation> calls;
        for (int t : {1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 96, 97, 128, 129, 192, 193, 257})
            calls.push_back({.t = t, .input_seed = 349U, .full_rows = t <= 2, .convenience = true});
        calls.push_back({.t = 7, .graph = true, .input_seed = 349U, .shared_output = attention});
        calls.push_back({.t = 112, .policy = Policy::AllowA8, .input_seed = 349U});
        calls.push_back({.t = 0, .workspace_intervals = true});
        if (attention) calls.push_back({.t = 0, .validate_operands = true});
        add_profile(suite, profile, std::move(calls));
    }

    suite.add(linear_suite::make_case("q8", 2560, 2048, 0, Policy::A16Only,
                                      linear_suite::Execution::Eager, "split-domain"),
              [] {
                  const ops::ProjectionProfile profile{
                      {QType::Q8_G32_FP16, 2560, 2048, Policy::A16Only, QuantLayout::RowSplit}, {}};
                  int failures = 0;
                  for (const auto& rows : {std::vector<int>{}, std::vector{2559}, std::vector{2561},
                                           std::vector{2560, 0}, std::vector{-1, 2561},
                                           std::vector{std::numeric_limits<int>::max(), 257}}) {
                      try {
                          (void)ops::linear_split_workspace_capacity_bytes(profile, rows, 1, 128);
                          std::cerr << "Q8 LinearSplit accepted an invalid partition\n";
                          ++failures;
                      } catch (const std::invalid_argument&) {}
                  }
                  for (const auto& rows : {std::vector{2560}, std::vector<int>(2560, 1)}) {
                      if (ops::linear_split_workspace_capacity_bytes(
                              profile, rows, 1, std::numeric_limits<int>::max()) != 0) {
                          std::cerr << "Q8 LinearSplit expected zero workspace\n";
                          ++failures;
                      }
                  }
                  return failures;
              });
}

} // namespace

void add_multi_output_cases(Suite& suite) {
    using Policy = ops::LinearPolicy;
    constexpr ReductionCriterion a16{2.9e-3, 4.0e-3, 4.5e-3};
    constexpr ReductionCriterion fp8_a16{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    add_q8_attention_splits(suite, a16);
#if NINFER_TARGET_SPARK
    {
        Profile profile{4096,
                        {{QType::BF16, 3072, 2339U}},
                        {512, 512, 2048},
                        {{0, 512, 128}, {512, 512, 128}, {1024, 2048, 128}},
                        a16};
        std::vector<Invocation> calls{{.t = 0, .validate_operands = true}};
        for (int t : {1, 2, 7, 8, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129})
            calls.push_back(
                {.t = t, .input_seed = 2341U, .full_rows = t <= 17, .convenience = true});
        for (int t : {7, 33, 65, 128, 129})
            calls.push_back({.t            = t,
                             .graph        = true,
                             .input_seed   = 2341U,
                             .changed_seed = 2347U,
                             .sample_rows  = 31});
        calls.push_back({.t = 0, .workspace_intervals = true});
        add_profile(suite, profile, std::move(calls));
    }
#endif
#if NINFER_TARGET_RTX5090
    for (bool history : {false, true}) {
        Profile profile{5120,
                        {{QType::FP8_E4M3FN_ROW_BF16, 14976, 457U}},
                        history ? std::vector<int>{1024, 1024, 128}
                                : std::vector<int>{1024, 1024, 128, 6144, 6144, 512},
                        {{0, 1024, 256}, {1024, 1024, 256}, {2048, 128, 128}},
                        fp8_a16,
                        1.0 / 256.0,
                        Binding::ProjectionInputs};
        if (!history)
            profile.regions.insert(profile.regions.end(),
                                   {{2176, 6144, 256}, {8320, 6144, 256}, {14464, 512, 128}});
        std::vector<Invocation> calls;
        // Evaluate the L2 criterion over every column of each output, including
        // cancellation-heavy inputs that a five-column sample mischaracterizes.
        for (int t : {1, 4, 16, 17, 32, 33, 47, 48, 119, 128, 129, 257, 512, 1024, 2048})
            calls.push_back({.t           = t,
                             .policy      = Policy::AllowA8,
                             .input_seed  = 461U,
                             .columns     = Columns::All,
                             .sample_rows = 15});
        for (int t : {6, 65, 513})
            calls.push_back({.t             = t,
                             .policy        = Policy::AllowA8,
                             .graph         = true,
                             .input_seed    = 461U,
                             .columns       = Columns::All,
                             .sample_rows   = 15,
                             .shared_output = true,
                             .token_axis    = t == 6    ? 3
                                              : t == 65 ? 13
                                                        : 0});
        for (int t : {4, 33, 129})
            calls.push_back({.t = t, .input_seed = 443U, .columns = Columns::Projection});
        calls.push_back({.t = 0, .policy = Policy::AllowA8, .workspace_intervals = true});
        add_profile(suite, profile, std::move(calls));
    }
#endif
    const std::vector<int> segments{6144, 1024, 6144, 1024};
    const std::vector<Region> regions{{0, 6144}, {6144, 1024}, {7168, 6144}, {13312, 1024}};
    const std::vector<int> bulk{129, 191, 192, 193, 256, 257, 287,  288,
                                289, 383, 384, 385, 512, 513, 1024, 1025};
    {
        Profile profile{5120,
                        {{QType::Q4_G64_FP16, 7168, 103U}, {QType::Q5_G64_FP16, 7168, 107U}},
                        segments,
                        regions,
                        a16,
                        1.0 / 256.0,
                        Binding::ProjectionInputs};
        std::vector<Invocation> calls;
        for (int t = 1; t <= 128; ++t) calls.push_back({.t = t, .input_seed = 101U});
        for (int t : bulk) calls.push_back({.t = t, .input_seed = 101U});
        for (int t :
             {1, 7, 8, 9, 12, 13, 16, 32, 63, 64, 65, 96, 104, 105, 127, 128, 129, 192, 193, 17})
            calls.push_back({.t = t, .graph = true, .input_seed = 101U, .sample_rows = 31});
        add_profile(suite, profile, std::move(calls));
    }
    {
        Profile profile{5120, {{QType::BF16, 14336, 313U}}, segments, regions, a16};
        std::vector<Invocation> calls;
        for (int t :
             {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,  11,  12,  13,  15,  16,  17,  31,  32,  33,
              34, 63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024})
            calls.push_back({.t           = t,
                             .input_seed  = 317U,
                             .columns     = Columns::Projection,
                             .full_rows   = t == 1,
                             .convenience = true});
        for (int t : {4, 5, 16, 17, 32, 33, 64, 65, 96, 97, 128, 129, 192, 193})
            calls.push_back({.t           = t,
                             .graph       = true,
                             .input_seed  = 317U,
                             .columns     = Columns::Projection,
                             .convenience = true});
        calls.push_back({.t = 0, .workspace_intervals = true});
        add_profile(suite, profile, std::move(calls));
    }
    {
        Profile profile{
            5120,
            {{QType::NVFP4, 14336, 331U, {.weight_scale = 0.125F, .input_scale = 3.5F}}},
            segments,
            regions,
            a16,
            1.0 / 256.0,
            Binding::Nvfp4Inputs};
        std::vector<Invocation> calls;
        for (int t : {1, 2, 4, 8, 16, 20, 32, 33})
            calls.push_back({.t = t, .input_seed = 337U, .omit_divisors = t == 1});
        calls.push_back({.t = 4, .policy = Policy::AllowA8, .input_seed = 337U});
        calls.push_back(
            {.t = 4, .policy = Policy::AllowA8, .input_seed = 337U, .omit_divisors = true});
        for (int t : {4, 17, 1023, 1024, 1025})
            calls.push_back(
                {.t = t, .policy = Policy::AllowA4, .input_seed = 337U, .sample_rows = 31});
        add_profile(suite, profile, std::move(calls));
    }
    {
        Profile profile{5120,
                        {{QType::FP8_E4M3FN_ROW_BF16, 14336, 349U}},
                        segments,
                        regions,
                        fp8_a16,
                        1.0 / 256.0,
                        Binding::ProjectionInputs};
        std::vector<Invocation> calls;
        for (auto policy : {Policy::A16Only, Policy::AllowA8}) {
            const int sample_rows = policy == Policy::A16Only ? 7 : 31;
            for (int t = 1; t <= 128; ++t)
                calls.push_back(
                    {.t = t, .policy = policy, .input_seed = 101U, .sample_rows = sample_rows});
            for (int t : bulk)
                calls.push_back(
                    {.t = t, .policy = policy, .input_seed = 101U, .sample_rows = sample_rows});
            for (int t : {1,   4,   8,   16,  17,  32,  33,  64,  65,  96,  97,
                          128, 129, 192, 193, 288, 289, 385, 512, 513, 1025})
                calls.push_back({.t           = t,
                                 .policy      = policy,
                                 .graph       = true,
                                 .input_seed  = 101U,
                                 .sample_rows = 31});
            calls.push_back({.t = 0, .policy = policy, .workspace_intervals = true});
        }
        for (int t : {1, 17, 129})
            calls.push_back({.t           = t,
                             .policy      = Policy::AllowA4,
                             .graph       = t == 17,
                             .input_seed  = 101U,
                             .sample_rows = 31});
        add_profile(suite, profile, std::move(calls));
    }
    {
        Profile profile{2048,
                        {{QType::Q8_G32_FP16, 9216, 211U}},
                        {4096, 512, 4096, 512},
                        {{0, 4096}, {4096, 512}, {4608, 4096}, {8704, 512}},
                        a16};
        std::vector<Invocation> calls;
        for (int t : {1, 2, 17, 48, 64, 65, 129})
            calls.push_back({.t = t, .input_seed = 201U, .convenience = true});
        add_profile(suite, profile, std::move(calls));
    }
    for (int k : {2048, 5120}) {
        Profile profile{k,
                        {{QType::Q8_G32_FP16, 6144, k == 2048 ? 307U : 313U}},
                        {4096, 1024, 1024},
                        {{0, 4096}, {4096, 1024}, {5120, 1024}},
                        a16,
                        1.0 / 256.0,
                        Binding::LinearInputs};
        std::vector<Invocation> calls;
        if (k == 2048) {
            for (int t : {1, 2, 97, 193, 289, 321, 385, 449})
                calls.push_back({.t = t, .input_seed = 301U, .convenience = true});
        } else {
            for (int t = 1; t <= 128; ++t)
                calls.push_back({.t = t, .input_seed = 301U, .convenience = true});
            for (int t : {129, 192, 193, 1024})
                calls.push_back({.t = t, .input_seed = 301U, .convenience = true});
            for (int t : {1, 8, 16, 48, 49, 53, 54, 63, 64, 65, 96, 97, 112, 127, 128, 129})
                calls.push_back({.t           = t,
                                 .graph       = true,
                                 .input_seed  = 301U,
                                 .sample_rows = 31,
                                 .convenience = true});
        }
        add_profile(suite, profile, std::move(calls));
    }
}
} // namespace ninfer::test::linear_split
