#include "ninfer/ops/sampling.h"

#include <doctest.h>

#include <array>
#include <bit>
#include <type_traits>

namespace {
using namespace ninfer::ops;

TEST_CASE("Sampling rows and summaries retain their collective wire layout") {
    static_assert(std::is_standard_layout_v<SamplingRowDesc>);
    static_assert(std::is_standard_layout_v<ShardSummary>);
    static_assert(sizeof(SamplingRowDesc) == 96 && alignof(SamplingRowDesc) == 16);
    static_assert(sizeof(ShardSummary) == 68 * sizeof(std::int64_t) && alignof(ShardSummary) == 16);
    static_assert(kMaxTopLogprobs <= kUnifiedShardSummaryCap);
    SamplingRowDesc row{};
    CHECK(row.penalty_slot == -1);
    CHECK(row.mask_slot == -1);
    row.seed             = 0xfedcba9876543210ULL;
    row.banned_tokens[7] = 245123;
    auto wire            = std::bit_cast<std::array<std::uint64_t, 12>>(row);
    const auto copy      = std::bit_cast<SamplingRowDesc>(wire);
    CHECK(copy.seed == row.seed);
    CHECK(copy.banned_tokens[7] == row.banned_tokens[7]);
    CHECK(ShardedPenaltyTable{}.empty());
    CHECK(ShardedGrammarMaskTable{}.empty());
}

TEST_CASE("Sampling shortcuts respect clipping and requested side effects") {
    using Row = SamplingRowDesc;
    Row row{};
    CHECK(row.is_pure_greedy_fast());
    CHECK_FALSE(row.is_unclipped_stochastic());
    for (auto flag : {Row::kFlagHasMask, Row::kFlagHasOutputPen, Row::kFlagHasRepPen,
                      Row::kFlagTop1Prob, Row::kFlagWantLogprobs}) {
        row.flags = flag;
        CHECK_FALSE(row.is_pure_greedy_fast());
    }
    row.flags                = 0;
    row.min_tokens_remaining = 1;
    CHECK_FALSE(row.is_pure_greedy_fast());
    row             = {};
    row.temperature = 0.7F;
    CHECK_FALSE(row.is_pure_greedy_fast());
    CHECK(row.is_unclipped_stochastic());
    row.top_k = 1000;
    CHECK_FALSE(row.is_unclipped_stochastic());
    row.top_k = 0;
    row.top_p = 0.999F;
    CHECK_FALSE(row.is_unclipped_stochastic());
    row.top_p = 1;
    row.min_p = 0.01F;
    CHECK_FALSE(row.is_unclipped_stochastic());
}
} // namespace
