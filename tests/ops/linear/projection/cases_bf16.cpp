#include "core/weight.h"
#include "core/platform.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "core/decode_graph.h"
#include "ninfer/ops/linear.h"

#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/linear/projection/runner.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>
#include <set>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace ninfer::test::linear_weights;

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;
using ninfer::test::linear_suite::Suite;

std::vector<std::uint16_t> make_bf16_activation(std::int32_t hidden, std::int32_t tokens,
                                                std::uint32_t) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * tokens);
    parallel_rows(tokens, result.size(), [&](int first, int last) {
        for (int token = first; token < last; ++token) {
            for (std::int32_t column = 0; column < hidden; ++column) {
                const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
                result[static_cast<std::size_t>(token) * hidden + column] =
                    f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
            }
        }
    });
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t rows) {
    auto result = linear_common::sampled_indices(rows);
    if (rows == 14336) {
        result.insert(result.end(), {1023, 6143, 6144, 7167, 7168, 13311, 13312});
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) return linear_common::all_indices(tokens);
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

ninfer::test::linear::ShapeCase
bf16_fixture(std::int32_t n, std::int32_t k, std::uint32_t seed,
             ninfer::test::linear::Comparison comparison,
             std::span<const ninfer::test::linear::Invocation> calls) {
    ninfer::test::linear::ShapeCase shape{n, k, seed, comparison, true, calls};
    shape.activation_generator = make_bf16_activation;
    shape.row_sampler          = sampled_rows;
    shape.column_sampler       = sampled_tokens;
    return shape;
}

void run_bf16_projection(Suite& suite, std::int32_t n, std::int32_t k, std::uint32_t seed) {
    using namespace ninfer::test::linear;
    namespace linear_suite = ninfer::test::linear_suite;
    // These geometries keep their original activation recipe, weight seeds, and coordinates:
    // T=1 checks every row; larger T checks the established row/token samples.
    const std::array full{Invocation{1}};
    add_shape(suite, ninfer::QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
              bf16_fixture(n, k, seed, Comparison::Full, full));
    std::vector<Invocation> calls;
    for (int tokens = 2; tokens <= 33; ++tokens) calls.push_back({tokens});
    for (int tokens :
         {63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024, 1536}) {
        calls.push_back({tokens});
    }
    for (int tokens : {3, 7, 13, 19, 23, 25, 29, 33, 64, 65, 97, 129, 193}) {
        // The original graph cases also made an eager call before capture.
        calls.push_back({tokens});
        calls.push_back({tokens, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    }
    add_shape(suite, ninfer::QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
              bf16_fixture(n, k, seed, Comparison::Sampled, calls));
}

void run_selector_linear(Suite& suite) {
    using namespace ninfer::test::linear;
    namespace linear_suite = ninfer::test::linear_suite;
    std::vector<Invocation> calls;
    for (int tokens = 1; tokens <= 120; ++tokens) calls.push_back({tokens});
    for (int tokens : {121, 127, 128,  129,  159,  160,  161,  162,  256,  639,  640,
                       641, 642, 1023, 1024, 1025, 1026, 1279, 1280, 1281, 1282, 2048}) {
        calls.push_back({tokens});
    }
    for (int tokens : {1,   7,   8,   15,  16,  63,  64,  65,   76,   77,   80,   81,
                       119, 120, 129, 160, 161, 640, 641, 1024, 1025, 1280, 1281, 2048}) {
        calls.push_back({tokens, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    }
    add_shape(suite, ninfer::QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
              bf16_fixture(256, 5120, 419U, Comparison::Full, calls));
}

void run_hidden_projection(Suite& suite) {
    using namespace ninfer::test::linear;
    const std::array full{Invocation{1, CallForm::A16Convenience},
                          Invocation{7},
                          Invocation{14},
                          Invocation{28},
                          Invocation{56},
                          Invocation{76},
                          Invocation{77},
                          Invocation{112, CallForm::Policy, ops::LinearPolicy::A16Only, true},
                          Invocation{160},
                          Invocation{161}};
    add_shape(suite, QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
              bf16_fixture(256, 2048, 421U, Comparison::Full, full));

    const std::array large{Invocation{640},  Invocation{641},  Invocation{1024}, Invocation{1025},
                           Invocation{1280}, Invocation{1281}, Invocation{2048}, Invocation{4097}};
    add_shape(suite, QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
              bf16_fixture(256, 2048, 421U, Comparison::Sampled, large));
    add_workspace_cases(suite, QType::BF16, 256, 2048, 4097);
}

enum class ColumnDomain { Text, RawPatch, Merger };

struct Geometry {
    int n, k;
    std::initializer_list<int> boundaries;
    ColumnDomain domain = ColumnDomain::Text;
};

const std::array kNewGeometries{
#if NINFER_TARGET_SPARK
    Geometry{1152, 2560, {1, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096}},
    Geometry{7296, 2560, {1, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096}},
    Geometry{640, 2560, {1, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096}},
    Geometry{2560, 320, {1, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096}},
    Geometry{77440, 4096, {1,    8,    16,   96,   128,  256,  384,  512,  576,  640,
                           768,  896,  1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920,
                           2048, 2176, 2304, 2432, 2560, 3072, 3583, 3584, 4096}},
    Geometry{4096, 1024, {1, 8, 16, 128, 256, 512, 1024, 2048, 4096}},
    Geometry{2048, 4096, {1, 8, 16, 32, 128, 512, 1024, 2048, 4096}},
    Geometry{4096, 128, {1, 32, 128, 512, 1024, 2048, 4096}},
    Geometry{288, 4096, {1, 16, 40, 64, 96, 256, 320, 448, 512, 1024, 1536, 2048, 3072, 4096}},
    Geometry{2560, 3072, {1, 16, 32, 64, 96, 128, 256, 576, 896, 1152, 4096}},
    Geometry{124160,
             2560,
             {8, 16, 96, 128, 256, 384, 512, 576, 640, 1024, 1152, 2048, 2432, 4096, 4352}},
#endif
    Geometry{48, 2560, {1, 8, 12, 16, 64, 128, 256, 1024}},
    Geometry{96, 2560, {1, 4, 16, 128, 512}},
    Geometry{1664, 2560, {1,   16,  32,  48,   64,   96,   128,  160,  256,  336,  448,  512,
                          560, 640, 896, 1024, 1152, 1280, 1408, 1440, 1664, 1856, 2048, 4096}},
    Geometry{324, 10240, {1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 512, 1024, 1536, 2048, 4096}},
    Geometry{320, 10240, {1, 4, 8, 16, 32, 48, 64, 96, 128, 512, 576, 768, 1216, 1536, 2048, 4096}},
    Geometry{10240, 320, {1, 16, 48, 64, 128, 448, 512, 576, 640, 896, 1024, 4096}},
    Geometry{12800, 2560, {1, 8, 16, 32, 48, 64, 96, 128, 384, 512, 3840, 4032, 4096}},
    Geometry{248320,
             2560,
             {1, 8, 16, 32, 64, 96, 128, 256, 511, 512, 576, 640, 1024, 1152, 2560, 3839, 4096}},
    Geometry{13952, 2560, {1, 8, 16, 32, 48, 64, 96, 128, 256, 384, 512, 3840, 4096}},
    Geometry{2560, 6144, {1,    8,    16,   32,   64,   96,   128,  256,  512,
                          576,  896,  1152, 1280, 1344, 1920, 2048, 2112, 2304,
                          2688, 2880, 3328, 3456, 3968, 4032, 4096}},
    Geometry{2560, 2560, {1, 8, 32, 48, 64, 96, 128, 256, 512, 576, 896, 1152, 2048, 4096}},
    Geometry{1152,
             1536,
             {4, 8, 16, 32, 64, 128, 192, 256, 320, 512, 640, 768, 1024, 2048, 4096},
             ColumnDomain::RawPatch},
    Geometry{
        3456, 1152, {4, 16, 64, 96, 128, 256, 384, 512, 640, 1024, 4096}, ColumnDomain::RawPatch},
    Geometry{1152,
             1152,
             {4, 16, 32, 40, 64, 128, 192, 256, 320, 512, 640, 1024, 2048, 4096},
             ColumnDomain::RawPatch},
    Geometry{4304,
             1152,
             {32, 64, 96, 128, 256, 320, 384, 512, 1024, 2048, 4096},
             ColumnDomain::RawPatch},
    Geometry{1152,
             4304,
             {16, 32, 40, 64, 80, 96, 116, 128, 160, 256, 384, 512, 640, 1024, 2048, 4096},
             ColumnDomain::RawPatch},
    Geometry{4608,
             4608,
             {1, 2, 3, 4, 8, 16, 32, 64, 96, 128, 256, 512, 2112, 4096},
             ColumnDomain::Merger},
    Geometry{2560,
             4608,
             {1, 2, 8, 24, 64, 96, 128, 192, 256, 384, 512, 1984, 2048, 2111, 2112, 4096},
             ColumnDomain::Merger},
};

ninfer::test::quantized_weight::PackedWeight cancellation_weight(int n, int k, std::uint32_t seed) {
    auto result = ninfer::test::linear_weights::make_bf16_weight(n, k, seed);
    ninfer::test::parallel_rows(n, std::uint64_t(n) * k, [&](int first, int last) {
        for (int row = first; row < last; ++row) {
            for (int column = 0; column < k; column += 2) {
                const auto offset = (static_cast<std::size_t>(row) * k + column) * 2;
                auto value =
                    ninfer::test::quantized_weight::detail::load_u16_le(result.payload, offset);
                if (column == k - 2 && (value & 0x7fff) == 0) value = 0x3d80;
                ninfer::test::quantized_weight::detail::store_u16_le(result.payload, offset, value);
                ninfer::test::quantized_weight::detail::store_u16_le(result.payload, offset + 2,
                                                                     value);
            }
        }
    });
    return result;
}

void run_new_bf16_geometry(Suite& suite, const Geometry& shape) {
    using namespace ninfer::test::linear;
    namespace linear_suite = ninfer::test::linear_suite;
    const bool raw         = shape.domain == ColumnDomain::RawPatch;
    const bool text        = shape.domain == ColumnDomain::Text;
    const int step         = raw ? 4 : 1;
    const int maximum      = raw ? 131072 : text ? std::numeric_limits<int>::max() : 32768;
    const bool wide        = (shape.n == 2560 && (shape.k == 2560 || shape.k == 3072)) ||
                      shape.n == 124160 || shape.n == 77440 || shape.n == 48;
    auto test     = linear_suite::make_case("bf16", shape.n, shape.k, 0, ops::LinearPolicy::A16Only,
                                            linear_suite::Execution::Eager, "column-domain");
    test.policies = 7;
    suite.add(std::move(test), [shape, step, maximum, raw, text] {
        int failures = 0;
        for (const auto policy :
             {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8, ops::LinearPolicy::AllowA4}) {
            if (ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k, policy, step,
                                                     maximum) != 0) {
                std::cerr << "BF16: expected zero workspace across the admitted column domain\n";
                ++failures;
            }
            std::vector<std::pair<int, int>> invalid{{0, step}, {-1, step}, {8, 4}};
            if (!text) invalid.push_back({step, maximum + step});
            if (raw) invalid.insert(invalid.end(), {{1, 4}, {4, 5}, {3, 8}});
            for (auto [lo, hi] : invalid) {
                try {
                    (void)ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k,
                                                               policy, lo, hi);
                    std::cerr << "BF16: accepted an invalid column domain\n";
                    ++failures;
                } catch (const std::invalid_argument&) {}
            }
            if (!text) {
                for (auto [lo, hi] : {std::pair{step, 128}, std::pair{512, 1024},
                                      std::pair{maximum - step, maximum}}) {
                    const auto capacity = ops::linear_workspace_capacity_bytes(
                        QType::BF16, shape.n, shape.k, policy, lo, hi);
                    for (int t = lo; t <= hi; t += step) {
                        if (ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k,
                                                                 policy, t, t) > capacity) {
                            std::cerr << "BF16: insufficient vision workspace envelope\n";
                            ++failures;
                        }
                    }
                }
            }
        }
        if (text) failures += verify_workspace_envelopes(QType::BF16, shape.n, shape.k);
        if (raw) {
            DeviceWeight weight(make_patterned(shape.n, shape.k, 503U));
            DeviceBuffer input(ninfer::test::cuda_environment().context.device(),
                               static_cast<std::size_t>(shape.k) * 8 * 2);
            DeviceBuffer output(ninfer::test::cuda_environment().context.device(),
                                static_cast<std::size_t>(shape.n) * 8 * 2);
            ninfer::DeviceBuffer scratch_storage(ninfer::test::cuda_environment().context.device(),
                                                 256);
            MemoryArena scratch(scratch_storage.span());
            for (int t : {1, 3, 5, 7}) {
                Tensor x(input.span(), DType::BF16, {shape.k, t});
                Tensor y(output.span(), DType::BF16, {shape.n, t});
                for (bool convenience : {false, true}) {
                    try {
                        if (convenience)
                            ops::linear(x, weight.view(), y,
                                        ninfer::test::cuda_environment().default_execution);
                        else
                            ops::linear(x, weight.view(), y, ops::LinearPolicy::A16Only, scratch,
                                        ninfer::test::cuda_environment().default_execution);
                        std::cerr << "BF16: accepted an invalid raw-patch extent\n";
                        ++failures;
                    } catch (const std::invalid_argument&) {}
                }
            }
        }
        return failures;
    });
    std::set<int> points;
    if (shape.n <= 640 || raw || shape.n == 77440 || (shape.n == 2048 && shape.k == 4096) ||
        (shape.n == 4096 && shape.k == 1024)) {
        for (int t = step; t <= 128; t += step) points.insert(t);
    } else {
        for (int t : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128})
            points.insert(t);
    }
    points.insert({raw ? 132 : 129, 256, 512, 1024});
    if (!raw) points.insert(1025);
    if (raw || wide) points.insert({2048, 4096});
    if (!text) points.insert({maximum - step, maximum});
    for (int end : shape.boundaries)
        for (int t : {end - step, end, end + step})
            if (t >= step && t <= maximum && t % step == 0) points.insert(t);
    std::vector<Invocation> calls;
    for (int t : points) calls.push_back({t});
    std::set<int> anchors{step, 4, 8, 128, 512, 1024};
    if (!text) anchors.insert(256);
    if (raw || wide) anchors.insert({2048, 4096});
    for (int t : anchors) {
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        calls.push_back({t, CallForm::A16Convenience});
    }
    for (int end : shape.boundaries) {
        for (int t : {end, end + step})
            if (t >= step && t <= maximum && t % step == 0)
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        if (end >= step && end % step == 0) calls.push_back({end, CallForm::A16Convenience});
    }
    calls.push_back({raw ? 20 : 17, CallForm::Policy, ops::LinearPolicy::AllowA8});
    calls.push_back({64, CallForm::Policy, ops::LinearPolicy::AllowA4});
    const std::uint32_t seed = static_cast<std::uint32_t>(shape.n + shape.k + 431);
    add_shape(suite, ninfer::QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
              {shape.n, shape.k, seed, shape.n <= 640 ? Comparison::Full : Comparison::Sampled,
               true, calls});
    if (shape.n > 640) {
        std::set<int> full_points{step, 4, 8};
        if (shape.n == 4096 && shape.k == 128) full_points.insert({16, 24, 32, 129, 511});
        std::vector<Invocation> full;
        for (int t : full_points) full.push_back({t});
        add_shape(suite, ninfer::QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
                  {shape.n, shape.k, seed + 1, Comparison::Full, true, full});
    }
    if (shape.n <= 640 || shape.k == 320 || shape.k % 64 != 0 ||
        (shape.n == 2048 && shape.k == 4096) || (shape.n == 4096 && shape.k == 1024) ||
        (shape.n == 4096 && shape.k == 128)) {
        std::set<int> tail_points{step, 4, 8, 128};
        std::vector<Invocation> tail;
        for (int t : tail_points) tail.push_back({t});
        tail.push_back({128, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        add_shape(suite, ninfer::QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
                  {shape.n, shape.k, seed + 2,
                   shape.n <= 640 ? Comparison::Full : Comparison::Sampled, true, tail,
                   ActivationPattern::KTail});
    }
    if (shape.n <= 96 || (shape.n == 288 && shape.k == 4096) ||
        (shape.n == 2048 && shape.k == 4096) || (shape.n == 4096 && shape.k == 1024) ||
        (shape.n == 4096 && shape.k == 128)) {
        const std::array cancel{Invocation{1}, Invocation{4}, Invocation{8}, Invocation{128},
                                Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only, true}};
        add_shape(suite, ninfer::QType::BF16, ActivationRecipe::TokenBlocks, cancellation_weight,
                  {shape.n, shape.k, seed + 3, Comparison::Full, true, cancel,
                   ActivationPattern::Cancellation});
    }
}

#if NINFER_TARGET_RTX5090
void run_inkling_patch_tail(Suite& suite, std::initializer_list<int> boundaries) {
    using namespace ninfer::test::linear;
    namespace linear_suite = ninfer::test::linear_suite;
    constexpr int n = 1024, k = 1200;
    constexpr std::uint32_t seed = n + k + 505;
    constexpr auto policy        = ops::LinearPolicy::A16Only;
    std::set<int> tokens{1, 4, 8, 128, 1024, 4097};
    for (const int end : boundaries) tokens.insert(end + 1);
    std::vector<Invocation> tail;
    std::vector<linear_suite::Case> exact;
    for (const int t : tokens) {
        tail.push_back({t});
        tail.push_back({t, CallForm::Policy, policy, true});
        exact.push_back(linear_suite::make_case("bf16", n, k, t, policy,
                                                linear_suite::Execution::Graph, "exact-k-tail"));
    }
    add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight,
              {n, k, seed, Comparison::Sampled, true, tail, ActivationPattern::KTail});

    suite.add(std::move(exact),
              [](std::span<const std::size_t> selected, std::span<const linear_suite::Case> cases) {
                  const DeviceWeight weight(make_patterned(n, k, seed));
                  DeviceContext context;
                  const auto execution = context.execution_view();
                  constexpr int period = 3;
                  std::array<std::array<std::uint16_t, k>, period> input_rows{};
                  std::array<std::array<std::uint16_t, n>, period> expected{};
                  for (int i = 0; i < period; ++i) {
                      // Exercise all 48 residual K values. Each sum is an exact multiple of 2^-12
                      // and fits in the FP32 mantissa before the final BF16 rounding.
                      std::array<float, k> activation{};
                      for (int col = k - k % 64; col < k; ++col) {
                          activation[col]    = ((col + i) % period - 1) * 0.25F;
                          input_rows[i][col] = f32_to_bf16(activation[col]);
                      }
                      for (int row = 0; row < n; ++row) {
                          const double reference = dot_fp64(weight.host, row, activation);
                          expected[i][row]       = f32_to_bf16(static_cast<float>(reference));
                      }
                  }
                  int failures = 0;
                  for (auto index : selected) {
                      const auto& call = cases[index];
                      std::vector<std::uint16_t> input(std::size_t(k) * call.t);
                      for (int t = 0; t < call.t; ++t)
                          std::copy(input_rows[t % period].begin(), input_rows[t % period].end(),
                                    input.begin() + std::size_t(t) * k);
                      DeviceBuffer dx(execution.device(), input.size() * sizeof(std::uint16_t));
                      std::vector<std::uint16_t> actual(std::size_t(n) * call.t);
                      DeviceBuffer dy(execution.device(), actual.size() * sizeof(std::uint16_t));
                      dx.copy_from_host(input.data(), dx.size());
                      cuda_synchronize();
                      const Tensor x(dx.span(), DType::BF16, {k, call.t});
                      Tensor y(dy.span(), DType::BF16, {n, call.t});
                      DecodeGraphDefinition definition;
                      definition.capture(execution.stream(),
                                         [&] { ops::linear(x, weight.view(), y, execution); });
                      DecodeGraphExecutable graph;
                      graph.instantiate(definition);
                      graph.launch(execution.stream());
                      cuda_synchronize(execution.stream());
                      dy.copy_to_host(actual.data(), dy.size());
                      for (std::size_t i = 0; i < actual.size(); ++i) {
                          const auto reference = expected[(i / n) % period][i % n];
                          // Product sums that cancel to zero may have either signed zero.
                          if (bf16_to_f32(actual[i]) == bf16_to_f32(reference)) continue;
                          std::cerr << call.id << ": rounded FP64 mismatch at token " << i / n
                                    << ", row " << i % n << '\n';
                          ++failures;
                          break;
                      }
                  }
                  return failures;
              });
}

void run_inkling_bf16_projection(Suite& suite, int n, int k,
                                 std::initializer_list<int> boundaries) {
    using namespace ninfer::test::linear;
    namespace linear_suite = ninfer::test::linear_suite;
    const auto seed        = std::uint32_t(n + k + 503);
    constexpr auto policy  = ops::LinearPolicy::A16Only;
    const std::array full{Invocation{1}, Invocation{1, CallForm::Policy, policy, true}};
    add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight,
              {n, k, seed, Comparison::Full, true, full});

    std::set<int> tokens{4, 8, 17, 128, 256, 512, 1023, 1024, 1025, 2048, 4096, 4097};
    for (int boundary : boundaries)
        for (int t : {boundary - 1, boundary, boundary + 1})
            if (t > 1) tokens.insert(t);
    std::vector<Invocation> calls;
    for (int t : tokens) {
        calls.push_back({t});
        calls.push_back({t, CallForm::Policy, policy, true});
    }
    calls.push_back({8, CallForm::A16Convenience});
    add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight,
              {n, k, seed, Comparison::Sampled, true, calls});

    suite.add(linear_suite::make_case("bf16", n, k, 0, policy, linear_suite::Execution::Eager,
                                      "zero-workspace-and-invalid-operands"),
              [=] {
                  int failures = 0;
                  if (ops::linear_workspace_capacity_bytes(QType::BF16, n, k, policy, 1,
                                                           std::numeric_limits<int>::max()) != 0) {
                      std::cerr << "BF16: expected zero workspace for N=" << n << '\n';
                      ++failures;
                  }
                  const auto rejects = [&](const auto& operation) {
                      try {
                          operation();
                          std::cerr << "BF16: accepted invalid operands for N=" << n << '\n';
                          ++failures;
                      } catch (const std::invalid_argument&) {}
                  };
                  rejects([&] {
                      (void)ops::linear_workspace_capacity_bytes(QType::BF16, n, k, policy, 0, 1);
                  });
                  rejects([&] {
                      (void)ops::linear_workspace_capacity_bytes(QType::BF16, n, k, policy, 2, 1);
                  });
                  const auto& env = cuda_environment();
                  DeviceWeight weight(make_patterned(n, k, seed));
                  DeviceBuffer input(env.context.device(), k * 2);
                  DeviceBuffer output(env.context.device(), n * 2);
                  const Tensor x(input.span(), DType::BF16, {k, 1});
                  Tensor y(output.span(), DType::BF16, {n, 1});
                  auto invalid  = x;
                  invalid.dtype = DType::FP16;
                  rejects([&] { ops::linear(invalid, weight.view(), y, env.default_execution); });
                  invalid       = x;
                  invalid.ne[1] = 0;
                  rejects([&] { ops::linear(invalid, weight.view(), y, env.default_execution); });
                  invalid = x;
                  invalid.ne[0] -= 8;
                  rejects([&] { ops::linear(invalid, weight.view(), y, env.default_execution); });
                  return failures;
              });
}
#endif

#if NINFER_TARGET_SPARK
void run_dflash_bf16_projections(Suite& suite) {
    using namespace ninfer::test::linear;
    for (auto [n, k] : std::array<std::array<int, 2>, 5>{
             {{2048, 20480}, {3072, 4096}, {12288, 4096}, {4096, 2048}, {4096, 6144}}}) {
        const auto seed = std::uint32_t(n + k + 541);
        std::vector<Invocation> full{Invocation{1}, Invocation{8}, Invocation{17}};
        if (k == 20480 || n == 3072) full.push_back({65});
        add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight,
                  {n, k, seed, Comparison::Full, true, full});

        // Odd columns exercise predicated output tiles; the larger extents cross contraction
        // routes and include the DFlash block/batch products. This is not the performance sweep.
        std::vector<Invocation> calls;
        for (int t :
             {2, 3, 4, 5, 7, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129})
            calls.push_back({t});
        for (int t : {8, 33, 65, 129})
            calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        for (int t : {1, 33, 128}) calls.push_back({t, CallForm::A16Convenience});
        if (k == 20480) {
            for (int t : {255, 256, 257, 511, 512, 513, 1024, 2048, 2049}) calls.push_back({t});
            calls.push_back({2048, CallForm::Policy, ops::LinearPolicy::A16Only, true});
            calls.push_back({2048, CallForm::A16Convenience});
        }
        ShapeCase sampled{n, k, seed + 1, Comparison::Sampled, true, calls};
        sampled.workspace_prefix = 256;
        add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight, sampled);
        add_workspace_cases(suite, QType::BF16, n, k);

        const std::array tails{Invocation{1}, Invocation{16}, Invocation{33}, Invocation{128}};
        add_shape(suite, QType::BF16, ActivationRecipe::Hashed, make_bf16_weight,
                  {n, k, seed + 2, Comparison::Sampled, true, tails, ActivationPattern::KTail});
        const std::array cancel{Invocation{1}, Invocation{16}, Invocation{33}, Invocation{128}};
        add_shape(
            suite, QType::BF16, ActivationRecipe::Hashed, cancellation_weight,
            {n, k, seed + 3, Comparison::Sampled, true, cancel, ActivationPattern::Cancellation});
    }
}

void run_bf16_extensions(Suite& suite) {
    using namespace ninfer::test::linear;
    const std::array native_calls{
        Invocation{1, CallForm::A16Convenience}, Invocation{8}, Invocation{129}, Invocation{4096},
        Invocation{33, CallForm::Policy, ops::LinearPolicy::A16Only, true}};
    for (auto [n, k] :
         std::array<std::array<int, 2>, 3>{{{128, 4096}, {256, 4096}, {4096, 1536}}}) {
        std::vector<Invocation> calls(native_calls.begin(), native_calls.end());
        if (n == 128 && k == 4096) {
            for (int t :
                 {2, 4, 5, 7, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
            for (int t : {3, 9, 17, 49, 65, 97, 193, 257, 385, 513, 769, 1025, 2049})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
            for (int t : {1152, 1535, 1536})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
            for (int t : {1153, 1537, 4097})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        }
        if (n == 256 && k == 4096) {
            for (int t : {2, 4, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 1024, 1536,
                          2048, 3072})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
            for (int t : {3, 5, 25, 65, 97, 193, 257, 385, 513, 641, 1025, 1537, 3073})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        }
        if (n == 4096 && k == 1536) {
            for (int t : {2,   4,   16,  24,  32,  48,   64,   96,   128,  192,
                          256, 384, 512, 768, 896, 1024, 1152, 1280, 1536, 2048})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
            for (int t :
                 {3, 9, 17, 65, 129, 193, 257, 385, 513, 769, 897, 1025, 1153, 1281, 1537, 4097})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        }
        add_shape(suite, QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
                  {n, k, 1973U, Comparison::Sampled, true, calls});
    }
    const std::array geometries{
        Geometry{20480, 1536, {16, 32, 64, 128, 256, 1024}},
        Geometry{16384, 1536, {16, 32, 64, 128, 256, 1024}},
        Geometry{
            4096, 8192, {1, 8, 16, 32, 128, 192, 256, 384, 512, 576, 640, 768, 1024, 1536, 2048}},
        Geometry{1024, 1176, {1, 16, 32, 128, 192, 256, 512, 1536, 2304}},
        Geometry{3072, 1024, {1, 16, 32, 64, 128, 256, 2048}},
        Geometry{1024, 1024, {1, 8, 16, 32, 64, 256, 384, 768, 1536, 2304}},
        Geometry{8192, 1024, {1, 16, 32, 128, 256, 1024}},
        Geometry{1024, 4096, {1, 8, 16, 32, 64, 128, 256, 384, 768, 1536, 2304}},
        Geometry{4096, 4096, {1, 16, 32, 192, 256, 512, 2560}},
        Geometry{20480, 4096, {1, 16, 32, 64, 192, 256, 512, 2560}},
        Geometry{4096, 10240, {1, 16, 32, 128, 384, 512, 2048}},
    };
    for (const auto& geometry : geometries) {
        std::set<int> points{1, 4, 8, 128, 4096, 4097};
        for (int boundary : geometry.boundaries)
            for (int t : {boundary - 1, boundary, boundary + 1})
                if (t > 0) points.insert(t);
        std::vector<Invocation> calls;
        for (int t : points) calls.push_back({t});
        for (int t : {1, 17, 129, 4097})
            calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        if (geometry.n == 4096 && geometry.k == 8192) {
            for (int t : {2,   4,   8,   16,  24,  64,  128,  160,  193,  258,  272,
                          288, 320, 383, 513, 640, 767, 1025, 1152, 1280, 1535, 2048})
                calls.push_back({t});
            for (int t :
                 {3, 9, 193, 257, 258, 383, 385, 511, 513, 575, 577, 641, 767, 1025, 1153, 1535})
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        }
        if ((geometry.n == 20480 || geometry.n == 16384) && geometry.k == 1536)
            calls.push_back({1025, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        calls.push_back({8, CallForm::A16Convenience});
        calls.push_back({17, CallForm::Policy, ops::LinearPolicy::AllowA8});
        calls.push_back({64, CallForm::Policy, ops::LinearPolicy::AllowA4});
        const auto seed       = std::uint32_t(geometry.n + geometry.k + 431);
        const int parent_rows = geometry.n == 16384 && geometry.k == 1536 ? 20480 : 0;
        ShapeCase sampled{geometry.n, geometry.k, seed, Comparison::Sampled, true, calls};
        sampled.parent_rows = parent_rows;
        add_shape(suite, QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight, sampled);
        add_workspace_cases(suite, QType::BF16, geometry.n, geometry.k);

        const std::array full{Invocation{1}, Invocation{17}};
        ShapeCase complete{geometry.n, geometry.k, seed + 1, Comparison::Full, true, full};
        complete.parent_rows = parent_rows;
        add_shape(suite, QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight, complete);

        if (geometry.k == 1176) {
            const std::array tail{Invocation{1}, Invocation{16}, Invocation{32}, Invocation{193},
                                  Invocation{2305}};
            add_shape(suite, QType::BF16, ActivationRecipe::TokenBlocks, make_bf16_weight,
                      {geometry.n, geometry.k, seed + 2, Comparison::Sampled, true, tail,
                       ActivationPattern::KTail});
        }
        if (geometry.k == 1536 || (geometry.n == 4096 && geometry.k == 4096)) {
            const std::array calls{Invocation{16}, Invocation{33}, Invocation{65}, Invocation{129},
                                   Invocation{257}};
            ShapeCase cancellation{geometry.n,
                                   geometry.k,
                                   seed + 3,
                                   Comparison::Sampled,
                                   true,
                                   calls,
                                   ActivationPattern::Cancellation};
            cancellation.parent_rows = parent_rows;
            add_shape(suite, QType::BF16, ActivationRecipe::TokenBlocks, cancellation_weight,
                      cancellation);
        }
    }
}
#endif

void run_bf16(Suite& suite) {

    struct ProjectionFixture {
        std::int32_t n, k;
        std::uint32_t seed;
    };

    for (const auto shape :
         {ProjectionFixture{14336, 5120, 401U}, ProjectionFixture{5120, 6144, 409U}}) {
        run_bf16_projection(suite, shape.n, shape.k, shape.seed);
    }
    { run_selector_linear(suite); }
    run_hidden_projection(suite);
    for (const auto& shape : kNewGeometries) { run_new_bf16_geometry(suite, shape); }
#if NINFER_TARGET_RTX5090
    run_inkling_bf16_projection(suite, 3072, 1024,
                                {2, 17, 49, 81, 145, 193, 337, 449, 561, 673, 785, 897, 1121, 1345,
                                 1569, 1793, 1921, 2017, 2241});
    run_inkling_bf16_projection(
        suite, 1024, 1024,
        {2, 113, 321, 641, 801, 1009, 1177, 1345, 1681, 2017, 2353, 2689, 3361, 4033});
    run_inkling_bf16_projection(
        suite, 4096, 1024,
        {2, 48, 64, 97, 161, 241, 321, 401, 481, 561, 641, 801, 961, 1041, 1457, 1601});
    run_inkling_bf16_projection(
        suite, 1024, 4096,
        {2, 35, 73, 129, 257, 481, 641, 801, 1009, 1177, 1345, 1601, 2017, 2353, 2689, 3361, 4033});
    run_inkling_bf16_projection(suite, 32, 2304, {1, 8, 64, 256, 512, 2048});
    run_inkling_bf16_projection(
        suite, 1024, 2304,
        {2, 25, 81, 145, 321, 481, 641, 913, 1281, 1681, 1921, 2353, 2561, 3361, 3841});
    run_inkling_bf16_projection(
        suite, 768, 2304,
        {2, 25, 49, 81, 225, 385, 641, 897, 1121, 1345, 1793, 2241, 2689, 3137, 3585});
    run_inkling_bf16_projection(suite, 8576, 2304,
                                {1, 16, 64, 96, 128, 160, 240, 320, 336, 400, 512});
    run_inkling_bf16_projection(suite, 6528, 2304, {16, 48, 96, 144, 192, 240, 288, 336, 432, 512});
    run_inkling_bf16_projection(suite, 5120, 2304, {16, 32, 64, 128, 192, 256, 384});
    run_inkling_bf16_projection(suite, 2048, 2304,
                                {16, 48, 72, 160, 320, 480, 640, 800, 1040, 2112});
    run_inkling_bf16_projection(suite, 18432, 2304, {16, 64, 96, 128, 144, 160, 384});
    run_inkling_bf16_projection(suite, 2304, 3072,
                                {1, 8, 16, 24, 64, 72, 128, 192, 256, 384, 576, 768, 1152, 1280});
    run_inkling_bf16_projection(suite, 200064, 2304, {1, 8, 16, 32, 64, 128, 640});
    run_inkling_bf16_projection(suite, 10240, 2048,
                                {1, 16, 32, 64, 96, 128, 160, 192, 256, 288, 320});
    run_inkling_bf16_projection(
        suite, 2304, 9216,
        {1, 16, 32, 64, 72, 80, 96, 192, 256, 384, 576, 768, 1152, 1280, 1728, 3072});
    const std::initializer_list<int> patch_boundaries{1,   24,  128,  320,  480,
                                                      640, 800, 1344, 1600, 2352};
    run_inkling_bf16_projection(suite, 1024, 1200, patch_boundaries);
    run_inkling_patch_tail(suite, patch_boundaries);
    run_inkling_bf16_projection(
        suite, 4096, 4096,
        {1, 32, 64, 96, 128, 160, 240, 280, 320, 400, 560, 640, 800, 1040, 1344, 1600, 3920});
    run_inkling_bf16_projection(suite, 2304, 4096,
                                {1, 24, 48, 64, 128, 192, 256, 320, 448, 576, 896, 1152, 2632});
#endif
#if NINFER_TARGET_SPARK
    run_bf16_projection(suite, 10240, 2048, 433U);
    run_dflash_bf16_projections(suite);
    run_bf16_extensions(suite);
#endif
}

} // namespace

void ninfer::test::linear::add_bf16_cases(Suite& suite) { run_bf16(suite); }
