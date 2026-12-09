#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ops/common/linear_attention/operands.h"
#include "ops/common/linear_attention/planner.h"
#include "ops/common/testing/linear/reference.h"
#include "ops/common/testing/linear_attention/reference.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

TEST_CASE("linear_attention: geometry and scale validation") {
    LinearAttentionGeometry g{128, 128, 16, 48};
    CHECK(g.valid());
    CHECK(g.group_size() == 3);
    CHECK(resolve_linear_scale(g, 0.0F, "test") == doctest::Approx(1.0F / std::sqrt(128.0F)));
    CHECK(resolve_linear_scale(g, 0.25F, "test") == doctest::Approx(0.25F));

    CHECK_FALSE((LinearAttentionGeometry{128, 128, 16, 30}).valid());
    CHECK_FALSE((LinearAttentionGeometry{128, 128, 16, 8}).valid());
    CHECK_FALSE((LinearAttentionGeometry{0, 128, 16, 32}).valid());
    CHECK_THROWS_AS((void)resolve_linear_scale(g, -1.0F, "test"), std::invalid_argument);
    CHECK_THROWS_AS((void)resolve_linear_scale(g, std::nanf(""), "test"), std::invalid_argument);
}

TEST_CASE("linear_attention: replay record layout, with_width, binding, and layer slicing") {
    LinearReplayRecordSpec spec{};
    spec.kind            = LinearReplayKind::Gdn;
    spec.layers          = 4;
    spec.record_capacity = 8;
    spec.width           = 16;
    spec.conv_channels   = 10240;
    spec.geometry        = {128, 128, 16, 48};

    const auto full = plan_linear_replay_records(spec);
    CHECK(full.total_bytes > 0);
    CHECK((full.total_bytes & 255U) == 0U);
    CHECK(full.conv.region.bytes > 0);

    const auto narrow = full.with_width(6);
    CHECK(narrow.spec.width == 6);
    CHECK(narrow.conv.region.offset == full.conv.region.offset);
    CHECK(narrow.conv.shape[1] == 6);
    CHECK(narrow.total_bytes == full.total_bytes);
    CHECK_THROWS_AS((void)full.with_width(0), std::invalid_argument);
    CHECK_THROWS_AS((void)full.with_width(17), std::invalid_argument);

    alignas(256) std::vector<std::byte> storage(full.total_bytes + 256);
    auto addr = reinterpret_cast<std::uintptr_t>(storage.data());
    addr      = (addr + 255U) & ~std::uintptr_t{255U};
    MemorySpan span{reinterpret_cast<std::byte*>(addr), full.total_bytes, MemoryKind::Cpu, -1};

    auto view  = bind_linear_replay_records(span, narrow);
    auto layer = view.layer(2, 5);
    CHECK(layer.conv.ne[0] == 10240);
    CHECK(layer.conv.ne[1] == 6);
    CHECK(layer.conv.ne[2] == 5);
    CHECK(layer.recurrence.kind() == LinearReplayKind::Gdn);
    const auto planes = LinearReplayRecordAccess::planes(layer.recurrence);
    CHECK(planes.key.ne[2] == 6);
    CHECK(planes.key.ne[3] == 5);
    CHECK(planes.delta.ne[1] == 48);
    CHECK(planes.alpha.ne[0] == 48);
    CHECK(planes.alpha.ne[1] == 6);
    CHECK(planes.alpha.ne[2] == 5);

    // KDA with conv_channels == 0
    LinearReplayRecordSpec kspec = spec;
    kspec.kind                   = LinearReplayKind::Kda;
    kspec.conv_channels          = 0;
    kspec.geometry               = {128, 128, 32, 32};
    const auto klayout           = plan_linear_replay_records(kspec);
    CHECK(klayout.conv.region.bytes == 0);
    std::vector<std::byte> kbuf(klayout.total_bytes + 256);
    auto kaddr = (reinterpret_cast<std::uintptr_t>(kbuf.data()) + 255U) & ~std::uintptr_t{255U};
    auto kview = bind_linear_replay_records(
        MemorySpan{reinterpret_cast<std::byte*>(kaddr), klayout.total_bytes, MemoryKind::Cpu, -1},
        klayout);
    auto klayer  = kview.layer(1, 3);
    CHECK(klayer.conv.data == nullptr);
    const auto kp = LinearReplayRecordAccess::planes(klayer.recurrence);
    CHECK(kp.alpha.ne[0] == 128);
    CHECK(kp.alpha.ne[1] == 32);
    CHECK(kp.alpha.ne[2] == 16);
    CHECK(kp.alpha.ne[3] == 3);
}

TEST_CASE("linear_attention: planner L2 windowing, carry slots, and ragged chunk bound") {
    ChipHardwareProfile hw5090{};
    hw5090.sm_count = 170;
    hw5090.l2_bytes = 96ULL << 20;

    const LinearAttentionGeometry gdn_geom{128, 128, 16, 48};
    const auto gdn_pol = default_chunk_policy(LinearReplayKind::Gdn, hw5090);

    // Below threshold -> zero workspace
    const auto small_plan = plan_linear_chunk_workspace(LinearReplayKind::Gdn, gdn_geom, 15, 1,
                                                        false, DType::FP32, gdn_pol);
    CHECK_FALSE(small_plan.needs_chunked);
    CHECK(small_plan.total_bytes == 0);

    // Long single sequence -> bounded O(1) L2 window + BF16 carry
    const auto long_fp32 = plan_linear_chunk_workspace(LinearReplayKind::Gdn, gdn_geom, 16384, 1,
                                                       false, DType::FP32, gdn_pol);
    const auto long_bf16 = plan_linear_chunk_workspace(LinearReplayKind::Gdn, gdn_geom, 16384, 1,
                                                       false, DType::BF16, gdn_pol);
    const auto huge_bf16 = plan_linear_chunk_workspace(LinearReplayKind::Gdn, gdn_geom, 131072, 1,
                                                       false, DType::BF16, gdn_pol);
    CHECK(long_fp32.needs_multi_window);
    CHECK_FALSE(long_fp32.needs_fp32_carry);
    CHECK(long_bf16.needs_fp32_carry);
    CHECK(long_bf16.carry_slots == 1);
    CHECK(long_bf16.total_bytes == huge_bf16.total_bytes); // O(1) bounded even at 128K!

    // Ragged multi-window BF16 needs 2 ping-pong carry slots
    const auto rag_bf16 = plan_linear_chunk_workspace(LinearReplayKind::Kda, {128, 128, 32, 32},
                                                      16384, 64, true, DType::BF16,
                                                      default_chunk_policy(LinearReplayKind::Kda, hw5090));
    CHECK(rag_bf16.needs_multi_window);
    CHECK(rag_bf16.carry_slots == 2);
    CHECK(rag_bf16.ragged_header.bytes >= sizeof(RaggedChunkHeader));

    // Verify ragged chunk upper bound over exhaustive small partitions
    for (int n = 1; n <= 80; ++n) {
        for (int s = 1; s <= std::min(n, 8); ++s) {
            const int bound = max_ragged_chunks(n, s, 12);
            // Construct worst-case: split into m chunks of 17 if possible
            for (int m = 0; m <= std::min(s, n / 12); ++m) {
                int rem    = n - m * 12;
                int chunks = m;
                if (m > 0) {
                    const int extra_second = std::min(m, rem / 5);
                    chunks += extra_second;
                    rem -= extra_second * 5;
                    chunks += rem / 16;
                }
                CHECK(bound >= chunks);
            }
        }
    }
}

TEST_CASE("linear_attention: FP64 reference mathematical invariants (Conv, GDN, KDA)") {
    // 1. CausalConv: chunked split-in-time equals single-pass
    const int C = 8, T = 10;
    std::vector<std::uint16_t> x(static_cast<std::size_t>(C * T));
    std::vector<double> w(static_cast<std::size_t>(C * 4));
    for (int i = 0; i < C * T; ++i) x[i] = float_to_bf16_bits_rn(0.1F * ((i % 7) - 3));
    for (int i = 0; i < C * 4; ++i) w[i] = 0.25 * ((i % 5) - 2);
    std::vector<std::uint16_t> s_full, s_p1, s_p2;
    std::vector<double> o_full, o_p1, o_p2;
    reference_causal_conv1d_f64(x, w, {}, C, T, 4, true, s_full, o_full);
    reference_causal_conv1d_f64(std::span(x).subspan(0, C * 4), w, {}, C, 4, 4, true, s_p1, o_p1);
    reference_causal_conv1d_f64(std::span(x).subspan(C * 4, C * 6), w, s_p1, C, 6, 4, true, s_p2, o_p2);
    CHECK(s_full == s_p2);
    double max_err = 0.0;
    for (int i = 0; i < C * 4; ++i) max_err = std::max(max_err, std::abs(o_full[i] - o_p1[i]));
    for (int i = 0; i < C * 6; ++i) max_err = std::max(max_err, std::abs(o_full[C * 4 + i] - o_p2[i]));
    CHECK(max_err < 1e-12);

    // 2. GDN & KDA: sequential 2-part execution matches 1-part execution (FP32 state)
    const LinearAttentionGeometry geom{4, 4, 1, 2};
    const int T2 = 6;
    std::vector<std::uint16_t> q(4 * 1 * T2), k(4 * 1 * T2), v(4 * 2 * T2), gk(4 * 2 * T2), bk(2 * T2);
    std::vector<float> gf(2 * T2), bf(2 * T2), alog{0.1F, -0.2F}, bias(4 * 2, 0.05F);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = float_to_bf16_bits_rn(0.3F * static_cast<float>(static_cast<int>(i % 5) - 2));
        k[i] = float_to_bf16_bits_rn(0.2F * static_cast<float>(static_cast<int>(i % 7) - 3));
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i]  = float_to_bf16_bits_rn(0.15F * static_cast<float>(static_cast<int>(i % 9) - 4));
        gk[i] = float_to_bf16_bits_rn(-0.5F + 0.1F * static_cast<float>(i % 4));
    }
    for (std::size_t i = 0; i < gf.size(); ++i) {
        gf[i] = -0.25F * static_cast<float>((i % 3) + 1);
        bf[i] = 0.4F;
        bk[i] = float_to_bf16_bits_rn(0.2F);
    }
    std::vector<double> gdn_s_full, gdn_o_full, gdn_s1, gdn_o1, gdn_s2, gdn_o2;
    reference_gdn_sequence_f64(q, k, v, gf, bf, geom, T2, 0.5F, true, DType::FP32, {}, gdn_s_full,
                               gdn_o_full);
    reference_gdn_sequence_f64(std::span(q).subspan(0, 4 * 3), std::span(k).subspan(0, 4 * 3),
                               std::span(v).subspan(0, 8 * 3), std::span(gf).subspan(0, 2 * 3),
                               std::span(bf).subspan(0, 2 * 3), geom, 3, 0.5F, true, DType::FP32, {},
                               gdn_s1, gdn_o1);
    reference_gdn_sequence_f64(std::span(q).subspan(4 * 3), std::span(k).subspan(4 * 3),
                               std::span(v).subspan(8 * 3), std::span(gf).subspan(2 * 3),
                               std::span(bf).subspan(2 * 3), geom, 3, 0.5F, true, DType::FP32, gdn_s1,
                               gdn_s2, gdn_o2);
    double gdn_err = 0.0;
    for (std::size_t i = 0; i < gdn_s_full.size(); ++i)
        gdn_err = std::max(gdn_err, std::abs(gdn_s_full[i] - gdn_s2[i]));
    CHECK(gdn_err < 1e-6);

    std::vector<double> kda_s_full, kda_o_full, kda_s1, kda_o1, kda_s2, kda_o2;
    reference_kda_sequence_f64(q, k, v, gk, bk, alog, bias, geom, T2, -5.0F, 0.5F, true, DType::FP32,
                               {}, kda_s_full, kda_o_full);
    reference_kda_sequence_f64(std::span(q).subspan(0, 4 * 3), std::span(k).subspan(0, 4 * 3),
                               std::span(v).subspan(0, 8 * 3), std::span(gk).subspan(0, 8 * 3),
                               std::span(bk).subspan(0, 2 * 3), alog, bias, geom, 3, -5.0F, 0.5F,
                               true, DType::FP32, {}, kda_s1, kda_o1);
    reference_kda_sequence_f64(std::span(q).subspan(4 * 3), std::span(k).subspan(4 * 3),
                               std::span(v).subspan(8 * 3), std::span(gk).subspan(8 * 3),
                               std::span(bk).subspan(2 * 3), alog, bias, geom, 3, -5.0F, 0.5F, true,
                               DType::FP32, kda_s1, kda_s2, kda_o2);
    double kda_err = 0.0;
    for (std::size_t i = 0; i < kda_s_full.size(); ++i)
        kda_err = std::max(kda_err, std::abs(kda_s_full[i] - kda_s2[i]));
    CHECK(kda_err < 1e-6);
}
