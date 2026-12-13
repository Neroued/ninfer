#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/reduction.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"
#include "common/base/operands.h"
#include "common/testing/base/reference.h"

#include <doctest.h>

#include <cmath>
#include <cstdint>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

TEST_CASE("Wave 1A pure-CPU validation rejects invalid shapes, overlap, and non-finite params") {
    alignas(16) std::byte buf[128]{};
    Tensor a(MemorySpan{buf, sizeof(buf), MemoryKind::Device, 0}, DType::BF16, {8, 4});
    Tensor b(MemorySpan{buf + 64, 64, MemoryKind::Device, 0}, DType::BF16, {8, 4});
    Tensor w(MemorySpan{buf, 16, MemoryKind::Device, 0}, DType::BF16, {8});

    CHECK_THROWS_AS(validate_residual_add(a, a, 1.0F, 0), std::invalid_argument);
    CHECK_THROWS_AS(validate_residual_add(a, b, NAN, 0), std::invalid_argument);
    CHECK_THROWS_AS(validate_logit_softcap(a, 0.0F, b, 0), std::invalid_argument);
    CHECK_THROWS_AS(validate_logit_softcap(a, -1.0F, b, 0), std::invalid_argument);
    CHECK_THROWS_AS(validate_rmsnorm(a, w, &b, nullptr, {.epsilon = 0.0F}, 0, "rmsnorm"),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate_rmsnorm(a, w, &a, nullptr, {.epsilon = 1e-6F}, 0, "rmsnorm"),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate_l2norm(a, -1e-5F, b, 0), std::invalid_argument);
}

TEST_CASE("normalization rejects overlapping output byte ranges") {
    alignas(16) std::byte buf[512]{};
    auto rows = [&](int off) {
        return Tensor(MemorySpan{buf + off, 64, MemoryKind::Device, 0}, DType::BF16, {8, 4});
    };
    auto x = rows(0), res = rows(64), gate = rows(128), out = rows(192), sum = rows(256);
    Tensor w({buf + 320, 32, MemoryKind::Device, 0}, DType::FP32, {8});
    Tensor bias({buf + 352, 32, MemoryKind::Device, 0}, DType::FP32, {8});
    RmsNormOptions opts{.residual = &res, .residual_out = &x};
    CHECK_NOTHROW(validate_rmsnorm(x, w, &out, &gate, opts, 0, "rmsnorm"));
    CHECK_THROWS_AS(validate_rmsnorm(x, w, &out, &x, opts, 0, "rmsnorm"), std::invalid_argument);
    opts.residual_out = &sum;
    for (int off : {48, 112, 144, 208, 272, 324}) {
        Tensor inv({buf + off, 16, MemoryKind::Device, 0}, DType::FP32, {4});
        opts.inv_rms_out = &inv;
        CHECK_THROWS_AS(validate_rmsnorm(x, w, &out, &gate, opts, 0, "rmsnorm"), std::invalid_argument);
    }
    for (int off : {272, 352}) {
        auto overlap = rows(off);
        CHECK_THROWS_AS(validate_layer_norm(x, w, &bias, out,
                                           {.residual = &res, .residual_out = &overlap}, 0),
                        std::invalid_argument);
    }
}

TEST_CASE("Wave 1A FP64 reference math matches analytic values") {
    const std::vector<std::uint16_t> x = {
        float_to_bf16_bits_rn(3.0F),
        float_to_bf16_bits_rn(4.0F),
    };
    const std::vector<double> w = {1.0, 2.0};
    std::vector<double> out, inv;
    reference_rmsnorm_f64(x, w, 2, 1, 0.0F, false, {}, {}, false, NormGateKind::SiLU, out, nullptr,
                          &inv);
    // rms = sqrt((9+16)/2) = sqrt(12.5)
    const double expected_inv = 1.0 / std::sqrt(12.5);
    CHECK(inv[0] == doctest::Approx(expected_inv));
    CHECK(out[0] == doctest::Approx(3.0 * expected_inv * 1.0));
    CHECK(out[1] == doctest::Approx(4.0 * expected_inv * 2.0));

    std::vector<double> l2;
    reference_l2norm_f64(x, 2, 1, 0.0F, l2);
    CHECK(l2[0] == doctest::Approx(0.6));
    CHECK(l2[1] == doctest::Approx(0.8));
}


TEST_CASE("Wave 1B/1C pure-CPU contracts: views, rope, kv_cache, reduction, sampling, sequence") {
    // 1. PagedKvTrackView SWA circular slot mapping
    PagedKvTrackView tr{};
    tr.sliding_window_blocks = 0;
    CHECK(tr.logical_to_slot_page(17) == 17);
    tr.sliding_window_blocks = 4;
    CHECK(tr.logical_to_slot_page(17) == 1);

    // 2. Unified candidate order key: descending score, ascending ID, signed-zero canonicalization, NaN -> 0
    const auto k_pos_zero = pack_candidate_order_key(0.0F, 5);
    const auto k_neg_zero = pack_candidate_order_key(-0.0F, 5);
    CHECK(k_pos_zero == k_neg_zero);
    CHECK(pack_candidate_order_key(NAN, 3) == 0ULL);
    CHECK(pack_candidate_order_key(1.0F, INT_MAX) == 0ULL);
    CHECK(pack_candidate_order_key(2.5F, 10) > pack_candidate_order_key(2.5F, 11));
    CHECK(pack_candidate_order_key(2.5F, 99) > pack_candidate_order_key(-1.0F, 0));
    CHECK(unpack_candidate_id(pack_candidate_order_key(-3.25F, 12345)) == 12345);
    CHECK(unpack_candidate_score(pack_candidate_order_key(-3.25F, 12345)) == doctest::Approx(-3.25F));

    // 3. Pure-CPU header structs and defaults
    RopeSpec rspec{};
    CHECK(rspec.layout == RopeLayout::SplitHalf);
    CHECK(rspec.attention_scale == doctest::Approx(1.0F));
    SamplingMask mask{};
    CHECK(mask.vocab_begin == 0);
    LookaheadDeviceControl ctrl{};
    CHECK(sizeof(ctrl) == 16);
}
