#include "ops/linear/split/runner.h"
#include "core/platform.h"
#include "ninfer/ops/linear_split.h"

#include <algorithm>
#include <iostream>
#include <set>

namespace ninfer::test::linear_split {

namespace {
#if NINFER_TARGET_RTX5090

Profile inkling_split_profile(int parent_rows, int suffix_begin, std::vector<int> outputs) {
    std::vector<Region> regions;
    int begin = 0;
    for (int rows : outputs) {
        regions.push_back({begin, rows, 128});
        begin += rows;
    }
    return {.k                   = 2304,
            .weights             = {{QType::BF16, parent_rows, 503U}},
            .outputs             = std::move(outputs),
            .regions             = std::move(regions),
            .a16                 = {1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0},
            .weight_suffix_begin = suffix_begin,
            .zero_workspace      = true};
}

void add_inkling_split(Suite& suite, const Profile& profile, const std::set<int>& tokens) {
    std::vector<Invocation> calls{{.t = 0, .validate_operands = true},
                                  {.t = 0, .workspace_intervals = true}};
    for (int t : tokens) {
        for (bool graph : {false, true}) {
            calls.push_back({.t            = t,
                             .graph        = graph,
                             .input_seed   = 317U,
                             .changed_seed = 348U,
                             .columns      = Columns::HeadBoundaries,
                             .full_rows    = t == 1,
                             .convenience  = profile.weight_suffix_begin != 0});
        }
    }
    add_profile(suite, profile, std::move(calls));
}

void add_inkling_split(Suite& suite, int rows, std::vector<int> outputs,
                       std::initializer_list<int> route_ends) {
    std::set<int> tokens{1, 4, 8, 17, 128, 256, 512, 1023, 1024, 1025, 2048, 4096, 4097};
    for (int end : route_ends)
        for (int t : {end - 1, end, end + 1})
            if (t > 0) tokens.insert(t);
    add_inkling_split(suite, inkling_split_profile(rows, 0, std::move(outputs)), tokens);
}

#endif

Profile qwen4_fp8_split_profile(int parent_rows, std::vector<int> outputs,
                                Binding binding = Binding::Direct) {
    Profile profile{.k       = 2048,
                    .weights = {{QType::FP8_E4M3FN_ROW_BF16, parent_rows, 541U}},
                    .outputs = std::move(outputs),
                    .a16     = {1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0},
                    .binding = binding};
    int offset = 0;
    for (int rows : profile.outputs) {
        profile.regions.push_back({offset, rows, 128});
        offset += rows;
    }
    return profile;
}

int verify_fp8_split_intervals(int n, int k, const std::vector<int>& rows) {
    const ops::ProjectionProfile profile{
        {QType::FP8_E4M3FN_ROW_BF16, n, k, ops::LinearPolicy::AllowA8, QuantLayout::RowScale}, {}};
    const auto capacity = [&](int first, int last) {
        return ops::linear_split_workspace_capacity_bytes(profile, rows, first, last);
    };
    // The minimum interval capacity is the largest singleton requirement in it.
    // The allocation peak can move when a shape selects a different contraction.
    for (auto [first, last] :
         {std::pair{1, 128}, std::pair{65, 896}, std::pair{513, 2816}, std::pair{1793, 2816}}) {
        std::size_t peak = 0;
        for (int t = first; t <= last; ++t) peak = std::max(peak, capacity(t, t));
        if (capacity(first, last) != peak) {
            std::cerr << "FP8 split workspace interval [" << first << ',' << last << "] requires "
                      << peak << " bytes\n";
            return 1;
        }
    }
    return 0;
}

void add_qwen4_fp8_split(Suite& suite, const Profile& profile, std::initializer_list<int> a16,
                         std::initializer_list<int> a8, int a4_tokens, int graph_tokens) {
    using Policy = ops::LinearPolicy;
    const int n  = profile.weights.front().rows;
    suite.add(linear_suite::make_case("fp8", n, profile.k, 0, Policy::AllowA8,
                                      linear_suite::Execution::Eager,
                                      "disjoint-workspace-interval"),
              [n, k = profile.k, rows = profile.outputs] {
                  return verify_fp8_split_intervals(n, k, rows);
              });
    std::vector<Invocation> calls{
        {.t = 0, .validate_operands = true},
        {.t = 0, .workspace_intervals = true},
        {.t = 0, .policy = Policy::AllowA8, .workspace_intervals = true},
        {.t = 1, .full_rows = true, .convenience = true},
        {.t       = a4_tokens,
         .policy  = Policy::AllowA4,
         .graph   = true,
         .columns = Columns::HeadBoundaries},
    };
    for (int t : a16)
        calls.push_back({.t = t, .input_seed = 571U, .columns = Columns::HeadBoundaries});
    for (int t : a8)
        calls.push_back({.t             = t,
                         .policy        = Policy::AllowA8,
                         .graph         = t == graph_tokens,
                         .input_seed    = 571U,
                         .columns       = Columns::HeadBoundaries,
                         .shared_output = t == graph_tokens});
    add_profile(suite, profile, std::move(calls));
}


} // namespace

void add_segmented_cases(Suite& suite) {
    add_qwen4_fp8_split(suite, qwen4_fp8_split_profile(9856, {512, 512, 128, 4096, 4096, 512}),
                        {8, 16, 32, 40, 64, 128, 192, 256, 320, 4096},
                        {22, 23, 32, 33, 48, 64, 96, 128, 256, 448, 640, 4096}, 65, 640);
    add_qwen4_fp8_split(suite, qwen4_fp8_split_profile(1152, {512, 512, 128}),
                        {2, 32, 48, 64, 80, 128, 192, 448, 640, 896, 1792, 4096},
                        {16, 17, 64, 65, 96, 256, 576, 960, 1280, 2560, 4096, 4609}, 4609, 1280);
    add_profile(suite, qwen4_fp8_split_profile(9856, {512, 512, 128}, Binding::ProjectionInputs),
                {{.t = 2, .full_rows = true},
                 {.t       = 1280,
                  .policy  = ops::LinearPolicy::AllowA8,
                  .graph   = true,
                  .columns = Columns::HeadBoundaries}});
    add_qwen4_fp8_split(suite, qwen4_fp8_split_profile(12288, {8192, 4096}),
                        {8, 16, 24, 32, 40, 64, 96, 128, 192, 256, 448, 4096},
                        {16, 17, 32, 33, 64, 96, 128, 192, 256, 384, 640, 960, 1024, 2816, 4096},
                        1024, 960);
#if NINFER_TARGET_RTX5090
    add_inkling_split(suite, 8576, {1024, 1024, 3072, 3072, 384},
                      {1, 16, 64, 96, 128, 160, 240, 320, 336, 400, 512});
    add_inkling_split(suite, 6528, {3072, 3072, 384},
                      {16, 48, 96, 144, 192, 240, 288, 336, 432, 512});
    add_inkling_split(suite, 5120, {1024, 1024, 3072}, {16, 32, 64, 128, 192, 256, 384});
    add_inkling_split(suite, 2048, {1024, 1024}, {16, 48, 72, 160, 320, 480, 640, 800, 1040, 2112});
    add_inkling_split(suite, inkling_split_profile(8576, 2048, {3072, 3072, 384}),
                      {1, 8, 17, 128, 1024});
#endif
    constexpr ReductionCriterion a16{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    const quantized_weight::PatternedWeightOptions small{
        quantized_weight::RowSplitScalePattern::Small,
        quantized_weight::RowSplitCodePattern::Hashed};

    struct Fixture {
        Profile profile;
        std::vector<int> tokens;
    };

    std::vector<Fixture> fixtures{
#if NINFER_TARGET_SPARK
        {{2560,
          {{QType::BF16, 640, 331U}},
          {256, 256, 128},
          {{0, 256, 256}, {256, 256, 256}, {512, 128, 128}},
          a16},
         {1, 4, 8, 9, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096}},
        {{2560,
          {{QType::BF16, 1152, 331U}},
          {256, 256, 512, 128},
          {{0, 256, 256}, {256, 256, 256}, {512, 512, 128}, {1024, 128, 128}},
          a16},
         {1,   4,   7,   8,   9,   32,   63,   64,   65,   127,  128,  129, 255,
          256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4096}},
        {{2560,
          {{QType::BF16, 7296, 331U}},
          {256, 256, 128, 3072, 3072, 512},
          {{0, 256, 256},
           {256, 256, 256},
           {512, 128, 128},
           {640, 3072, 256},
           {3712, 3072, 256},
           {6784, 512, 128}},
          a16},
         {1,   4,   7,   8,   9,   32,  63,   64,   65,   95,   96,  97,
          127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 2048, 4096}},
#endif
        {{2560,
          {{QType::BF16, 1152, 331U}},
          {512, 512, 128},
          {{0, 512, 256}, {512, 512, 256}, {1024, 128, 128}},
          a16},
         {1,   4,   8,   16,  17,  48,  49,   64,   65,   96,   97,
          128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096}},
        {{2560,
          {{QType::Q8_G32_FP16, 12288, 317U, small}},
          {6144, 6144},
          {{0, 6144, 256}, {6144, 6144, 256}},
          a16},
         {1,   2,   4,   8,   15,  16,  17,  31,  32,   33,   34,   35,  39,  40,
          41,  63,  64,  65,  79,  80,  81,  95,  96,   97,   103,  104, 105, 109,
          110, 111, 112, 113, 127, 128, 129, 512, 1024, 2048, 4096, 4097}},
        {{2560,
          {{QType::BF16, 1664, 331U}},
          {512, 512, 512, 128},
          {{0, 512, 256}, {512, 512, 256}, {1024, 512, 128}, {1536, 128, 128}},
          a16},
         {1,  2,  4,  8,   15,  16,  17,  47,  48,  49,   63,   64,   65,
          95, 96, 97, 127, 128, 129, 511, 512, 513, 1024, 2048, 4096, 4097}},
        {{2560,
          {{QType::BF16, 13952, 331U}},
          {512, 512, 128, 6144, 6144, 512},
          {{0, 512, 256},
           {512, 512, 256},
           {1024, 128, 128},
           {1152, 6144, 256},
           {7296, 6144, 256},
           {13440, 512, 128}},
          a16},
         {1,  2,  4,  7,  8,  9,   15,  16,  17,  31,  32,  33,   47,   48,   49,  63,
          64, 65, 95, 96, 97, 127, 128, 129, 511, 512, 513, 1024, 2048, 4096, 4097}},
    };
#if NINFER_TARGET_SPARK
    fixtures.push_back({{1536,
                         {{QType::BF16, 20480, 379U}},
                         {16384, 4096},
                         {{0, 16384, 128}, {16384, 4096, 128}},
                         a16},
                        {1,   4,   8,   16,  17,   32,   33,   64,   65,   128, 129,
                         256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097}});
    fixtures.push_back({{4096,
                         {{QType::BF16, 288, 373U}},
                         {32, 128, 128},
                         {{0, 32, 32}, {32, 128, 32}, {160, 128, 32}},
                         a16},
                        {1, 4, 6, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 4097}});
    fixtures.push_back(
        {{4096,
          {{QType::Q8_G32_FP16, 12288, 367U, small}},
          {4096, 4096, 4096},
          {{0, 4096, 128}, {4096, 4096, 128}, {8192, 4096, 128}},
          a16},
         {1, 4, 6, 8, 16, 32, 40, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096, 4097}});
    fixtures.push_back({{2560,
                         {{QType::Q8_G32_FP16, 8192, 347U, small}},
                         {5120, 3072},
                         {{0, 1024, 128}, {1024, 1024, 128}, {2048, 3072, 128}, {5120, 3072, 128}},
                         a16},
                        {1,   2,   4,   6,   8,   9,   15,   16,   17,   23,   24,   25,  31,  32,
                         33,  39,  40,  41,  63,  64,  65,   95,   96,   97,   127,  128, 129, 191,
                         192, 193, 256, 511, 512, 513, 1023, 1024, 1025, 2048, 4096, 4097}});
    fixtures.push_back({{2560,
                         {{QType::Q8_G32_FP16, 6144, 353U, small}},
                         {3072, 3072},
                         {{0, 3072, 256}, {3072, 3072, 256}},
                         a16},
                        {1,   2,   4,   6,   8,   9,   15,   16,   17,   23,   24,   25,  31,  32,
                         33,  39,  40,  41,  63,  64,  65,   95,   96,   97,   127,  128, 129, 191,
                         192, 193, 256, 511, 512, 513, 1023, 1024, 1025, 2048, 4096, 4097}});
#endif
    for (const auto& fixture : fixtures) {
        std::set<int> tokens(fixture.tokens.begin(), fixture.tokens.end());
        std::set<int> graph_tokens{1, 8, 32, 64, 128, 129};
        const bool w_b =
            fixture.profile.k == 1536 && fixture.profile.outputs == std::vector<int>{16384, 4096};
        if (w_b) graph_tokens.insert({17, 65, 257, 4097});
        if (fixture.profile.k == 4096 &&
            fixture.profile.outputs == std::vector<int>{32, 128, 128}) {
            for (int end : {320, 640, 1536}) {
                tokens.insert({end - 1, end, end + 1});
                graph_tokens.insert({end, end + 1});
            }
        }
        if (fixture.profile.k == 4096) {
            for (int m = 1; m <= 128; ++m) tokens.insert(m);
            for (int b : {4, 8, 16, 32, 40, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096}) {
                tokens.insert({b - 1, b, b + 1});
                graph_tokens.insert({b, b + 1});
            }
        }
        if (fixture.profile.weights.size() == 1 && fixture.profile.weights[0].type == QType::BF16 &&
            fixture.profile.weights[0].rows == 1664) {
            for (int end : {32,  64,   96,   128,  160,  256,  336,  448,  560,  640,
                            896, 1024, 1152, 1280, 1408, 1440, 1664, 1856, 2048, 4096}) {
                tokens.insert({end - 1, end, end + 1});
                graph_tokens.insert({end, end + 1});
            }
            // Full and partial token tiles for each new warp-store shape.
            tokens.insert({288, 384});
            graph_tokens.insert({288, 384});
        }
        if (fixture.profile.weights.size() == 1 && fixture.profile.weights[0].type == QType::BF16 &&
            fixture.profile.weights[0].rows == 13952) {
            for (int end : {256, 512, 3072, 3839, 4096}) {
                tokens.insert({end - 1, end, end + 1});
                graph_tokens.insert({end, end + 1});
            }
            graph_tokens.insert(1024);
        }
        if (fixture.profile.weights.size() == 1 &&
            fixture.profile.weights[0].type == QType::Q8_G32_FP16) {
            tokens.insert({191, 192, 193, 1023, 1025, 1151, 1152, 1153});
            graph_tokens.insert({192, 1024, 1152});
        }
        std::vector<Invocation> calls{{.t = 0, .validate_operands = true}};
        for (int t : tokens) {
            calls.push_back({.t            = t,
                             .graph        = graph_tokens.contains(t),
                             .input_seed   = 317U,
                             .changed_seed = 348U,
                             .columns      = Columns::HeadBoundaries,
                             .full_rows    = t <= 8 || (w_b && (t == 32 || t == 128)),
                             .convenience  = true});
        }
        calls.push_back({.t             = 17,
                         .graph         = true,
                         .input_seed    = 317U,
                         .changed_seed  = 348U,
                         .columns       = Columns::HeadBoundaries,
                         .convenience   = true,
                         .shared_output = true});
        if (fixture.profile.k == 4096 || w_b) {
            calls.push_back({.t            = 17,
                             .graph        = true,
                             .input_seed   = 317U,
                             .changed_seed = 348U,
                             .columns      = Columns::HeadBoundaries,
                             .convenience  = false});
            calls.push_back({.t = 0, .workspace_intervals = true});
        }
        add_profile(suite, fixture.profile, std::move(calls));
    }
}
} // namespace ninfer::test::linear_split
