#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/views.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/linear/routing_types.h"
#include "common/linear/operands.h"
#include "common/testing/linear/reference.h"

#include <doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

TEST_CASE("Paired linear validates both lanes and complete output spans before dispatch") {
    std::array<std::uint16_t, 96> storage{};
    auto matrix = [&](int begin, int rows = 4, int tokens = 2) {
        return Tensor(storage.data() + begin, MemoryKind::Device, 0, DType::BF16, {rows, tokens});
    };
    const auto input = matrix(0);
    const auto first = matrix(8);
    const auto second = matrix(16);
    const auto bias = matrix(24, 4, 1);
    const Weight weight{.memory_kind = MemoryKind::Device, .device_id = 0,
                        .payload = storage.data() + 32, .payload_bytes = 32,
                        .qtype = QType::BF16, .qdata = storage.data() + 32,
                        .n = 4, .k = 4, .layout = QuantLayout::Contiguous, .csf = {}};
    auto check = [&](const Tensor& other_input, const Weight& other_weight, const Tensor& output,
                     LinearEpilogue ep0 = {}, LinearEpilogue ep1 = {}) {
        validate_linear_pair_operands(input, other_input, weight, other_weight,
                                      first, output, ep0, ep1, 0);
    };
    // Identical read-only spans and two independent in-place residuals.
    CHECK_NOTHROW(check(input, weight, second, {&bias, &first}, {&bias, &second}));
    for (int start : {0, 4, 8, 12, 31, 40}) {
        CAPTURE(start);
        CHECK_THROWS_AS(check(input, weight, matrix(start)), std::invalid_argument);
    }
    const auto partial = matrix(9);
    const auto other_bias = matrix(14, 4, 1);
    CHECK_THROWS_AS(check(matrix(6), weight, second), std::invalid_argument);
    CHECK_THROWS_AS(check(input, weight, second, {nullptr, &partial}), std::invalid_argument);
    CHECK_THROWS_AS(check(input, weight, second, {nullptr, &second}), std::invalid_argument);
    CHECK_THROWS_AS(check(input, weight, second, {}, {&other_bias, nullptr}), std::invalid_argument);
    CHECK_THROWS_AS(check(matrix(48, 4, 3), weight, matrix(60, 4, 3)), std::invalid_argument);
    auto different = weight;
    different.k = 2;
    CHECK_THROWS_AS(check(matrix(48, 2), different, second), std::invalid_argument);
    different = weight;
    different.n = 8;
    CHECK_THROWS_AS(check(input, different, matrix(48, 8)), std::invalid_argument);
}

TEST_CASE("linear candidate order key packing preserves strict score desc and id asc order") {
    const auto k_pos_hi = pack_candidate_order_key(2.5F, 100);
    const auto k_pos_lo = pack_candidate_order_key(2.5F, 200);
    const auto k_zero   = pack_candidate_order_key(0.0F, 5);
    const auto k_neg_hi = pack_candidate_order_key(-1.25F, 10);
    const auto k_neg_lo = pack_candidate_order_key(-5.0F, 0);

    CHECK(k_pos_hi > k_pos_lo);
    CHECK(k_pos_lo > k_zero);
    CHECK(k_zero > k_neg_hi);
    CHECK(k_neg_hi > k_neg_lo);
    CHECK(unpack_candidate_score(k_neg_hi) == doctest::Approx(-1.25F));
    CHECK(unpack_candidate_id(k_neg_hi) == 10);
    CHECK(unpack_candidate_id(pack_candidate_order_key(1.0F, INT_MAX)) == INT_MAX);
}

TEST_CASE("FP64 reference decodes BF16 with bias/residual, SwiGLU, and Top1WithLse accurately") {
    std::vector<std::uint16_t> w_bf16 = {
        float_to_bf16_bits_rn(1.0F), float_to_bf16_bits_rn(-2.0F),
        float_to_bf16_bits_rn(0.5F), float_to_bf16_bits_rn(4.0F),
        float_to_bf16_bits_rn(-1.5F), float_to_bf16_bits_rn(0.25F),
        float_to_bf16_bits_rn(2.0F), float_to_bf16_bits_rn(-0.5F),
    };
    std::vector<std::uint16_t> x_bf16 = {
        float_to_bf16_bits_rn(2.0F), float_to_bf16_bits_rn(1.0F),
        float_to_bf16_bits_rn(-2.0F), float_to_bf16_bits_rn(0.5F),
        float_to_bf16_bits_rn(0.0F), float_to_bf16_bits_rn(4.0F),
        float_to_bf16_bits_rn(1.0F), float_to_bf16_bits_rn(-1.0F),
    };
    std::vector<std::uint16_t> bias = {
        float_to_bf16_bits_rn(0.5F), float_to_bf16_bits_rn(-0.5F)
    };
    std::vector<std::uint16_t> res = {
        float_to_bf16_bits_rn(10.0F), float_to_bf16_bits_rn(-10.0F),
        float_to_bf16_bits_rn(1.0F), float_to_bf16_bits_rn(2.0F),
    };
    HostWeightView wv{
        .qtype = QType::BF16, .layout = QuantLayout::Contiguous,
        .n = 2, .k = 4, .padded_k = 4, .qdata = w_bf16.data(),
    };
    std::vector<double> out;
    reference_linear_f64(wv, x_bf16.data(), 2, bias.data(), res.data(), {}, out);
    CHECK(out[0] == doctest::Approx(11.5));
    CHECK(out[1] == doctest::Approx(-17.5));

    CandidateSpec spec{.kind = CandidateKind::Top1WithLse, .k = 1, .token_begin = 100, .token_domain = 102};
    std::vector<std::int64_t> keys;
    reference_linear_candidates_f64(wv, x_bf16.data(), 2, bias.data(), spec, nullptr, keys);
    CHECK(unpack_candidate_id(static_cast<std::uint64_t>(keys[0])) == 100);
    CHECK(unpack_candidate_score(static_cast<std::uint64_t>(keys[0])) == doctest::Approx(1.5F));
    const double expected_lse = 1.5 + std::log(1.0 + std::exp(-7.5 - 1.5));
    CHECK(std::bit_cast<double>(keys[1]) == doctest::Approx(expected_lse));

    std::vector<double> swiglu_out;
    reference_linear_swiglu_f64(wv, x_bf16.data(), 2, bias.data(), 1.0F, {}, swiglu_out);
    const double expected_sw = (1.0 / (1.0 + std::exp(-1.0))) * (-1.0);
    CHECK(swiglu_out[0] == doctest::Approx(expected_sw));
}

TEST_CASE("FP64 reference decodes FP4_E2M1_G256 and standard INT8/INT4 formats accurately") {
    {
        const std::array<std::int8_t, 4> codes{2, -3, 4, -5};
        const std::array<float, 1> scales{0.5F};
        HostWeightView wv{.qtype = QType::INT8_ROW_FP32, .layout = QuantLayout::RowScale,
                          .n = 1, .k = 4, .padded_k = 4,
                          .qdata = codes.data(), .scales = scales.data()};
        std::array<double, 4> row{};
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(1.0));
        CHECK(row[1] == doctest::Approx(-1.5));
        CHECK(row[2] == doctest::Approx(2.0));
        CHECK(row[3] == doctest::Approx(-2.5));
    }
    {
        const std::array<std::uint8_t, 2> codes{0xE3U, 0x97U};
        const std::array<float, 1> scales{2.0F};
        HostWeightView wv{.qtype = QType::INT4_ROW_FP32, .layout = QuantLayout::RowScale,
                          .n = 1, .k = 4, .padded_k = 4,
                          .qdata = codes.data(), .scales = scales.data()};
        std::array<double, 4> row{};
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(6.0));
        CHECK(row[1] == doctest::Approx(-4.0));
        CHECK(row[2] == doctest::Approx(14.0));
        CHECK(row[3] == doctest::Approx(-14.0));
    }
    {
        std::vector<std::uint8_t> codes(128, 0x21U);
        const std::array<float, 2> scales{1.0F, 0.25F};
        HostWeightView wv{.qtype = QType::INT4_G128_FP32, .layout = QuantLayout::RowGroupScale,
                          .n = 1, .k = 256, .padded_k = 256,
                          .qdata = codes.data(), .scales = scales.data()};
        std::vector<double> row(256, 0.0);
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(1.0));
        CHECK(row[1] == doctest::Approx(2.0));
        CHECK(row[128] == doctest::Approx(0.25));
        CHECK(row[129] == doctest::Approx(0.50));
    }
    {
        std::vector<std::uint8_t> codes(128, 0xA2U);
        const std::array<float, 1> scales{3.0F};
        HostWeightView wv{.qtype = QType::FP4_E2M1_G256_FP32, .layout = QuantLayout::RowGroupScale,
                          .n = 1, .k = 256, .padded_k = 256,
                          .qdata = codes.data(), .scales = scales.data()};
        std::vector<double> row(256, 0.0);
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(3.0));
        CHECK(row[1] == doctest::Approx(-3.0));
    }
}

TEST_CASE("views.h PagedKvTrackView circular window & StateImageBatchView invariants") {
    PagedKvTrackView full{};
    full.sliding_window_blocks = 0;
    CHECK(full.logical_to_slot_page(0) == 0);
    CHECK(full.logical_to_slot_page(17) == 17);

    PagedKvTrackView swa{};
    swa.sliding_window_blocks = 8;
    CHECK(swa.logical_to_slot_page(0) == 0);
    CHECK(swa.logical_to_slot_page(7) == 7);
    CHECK(swa.logical_to_slot_page(8) == 0);
    CHECK(swa.logical_to_slot_page(19) == 3);
}
