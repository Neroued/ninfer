#include "../common/test_support.h"
#include "common/testing/linear/reference.h"
#include "common/testing/linear/weight_factory.h"
#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/grouped_linear.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

DeviceContext& gpu() {
    static DeviceContext ctx(0);
    return ctx;
}

struct GroupedWeightBundle {
    DeviceBuffer dev_buf;
    Weight weight{};
    std::vector<std::uint8_t> host_bytes;
    HostWeightView group0_host{};
};

GroupedWeightBundle make_grouped_test_weight(const DeviceContext& dev, QType qtype,
                                             std::int32_t groups, std::int32_t n_g,
                                             std::int32_t k_g, std::uint64_t seed) {
    const std::int32_t total_n = groups * n_g;
    auto flat                  = make_test_weight(dev, qtype, total_n, k_g, seed);

    const std::uint64_t shape3[3] = {static_cast<std::uint64_t>(groups),
                                     static_cast<std::uint64_t>(n_g),
                                     static_cast<std::uint64_t>(k_g)};
    const auto geom = weight_geometry(flat.weight.qtype, flat.weight.layout, shape3);
    REQUIRE(geom.bytes == flat.dev_buf.size());

    WeightParent parent{geom, MemoryKind::Device, dev.device_id(), flat.dev_buf.span().data, {}, {}};
    WeightView view{};
    view.shape = {shape3[0], shape3[1], shape3[2]};
    view.parts.push_back(WeightRegion{&parent, 0U, geom.elements});

    GroupedWeightBundle out{};
    out.weight            = native_weight(view, flat.weight.input_scale);
    out.dev_buf           = std::move(flat.dev_buf);
    out.host_bytes        = std::move(flat.host_bytes);
    out.group0_host       = flat.host_view;
    out.group0_host.n     = n_g;
    out.group0_host.k     = k_g;
    out.group0_host.qdata = out.host_bytes.data();
    if (geom.scale_bytes > 0) {
        out.group0_host.scales = out.host_bytes.data() + geom.scale_offset;
    }
    return out;
}

void verify_grouped_case(QType qtype, std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                         std::int32_t tokens, ActivationPolicy policy, bool via_packet,
                         bool test_graph) {
    auto& dev = gpu();
    auto exec = dev.compute_view();
    const QuantLayout layout =
        (qtype == QType::BF16)                 ? QuantLayout::Contiguous
        : (qtype == QType::FP8_E4M3FN_ROW_BF16) ? QuantLayout::RowScale
                                               : QuantLayout::RowGroupScale;

    auto wb = make_grouped_test_weight(
        dev, qtype, groups, n_g, k_g,
        0x7100ULL ^ (static_cast<std::uint64_t>(groups) << 24) ^
            (static_cast<std::uint64_t>(n_g) << 12) ^ static_cast<std::uint64_t>(k_g));

    const std::size_t x_elems   = static_cast<std::size_t>(k_g) * groups * tokens;
    const std::size_t out_elems = static_cast<std::size_t>(n_g) * groups * tokens;
    auto h_x                    = make_host_bf16(x_elems, 0x8200ULL ^ tokens);

    CanaryDeviceBuffer d_x(dev.device_id(), x_elems * 2);
    CanaryDeviceBuffer d_out(dev.device_id(), out_elems * 2);
    h2d_sync(d_x.span().data, h_x.data(), x_elems * 2);

    Tensor x_t(d_x.span(), DType::BF16, {k_g, groups, tokens});
    Tensor out_t(d_out.span(), DType::BF16, {n_g, groups, tokens});

    const std::size_t ws_cap = grouped_linear_workspace_capacity_bytes(
        qtype, layout, groups, n_g, k_g, policy, 1, std::max(tokens, 64));
    CanaryDeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 256));
    WorkspaceArena ws(ws_buf.span());

    ActivationPacketPlan pkt_plan{};
    ActivationPacket pkt{};
    DeviceBuffer pkt_buf;
    DeviceBuffer pkt_scratch;
    if (via_packet) {
        ActivationConsumerDesc desc{qtype, layout, policy, k_g, 1.0F, n_g};
        pkt_plan = plan_activation_packet(std::span(&desc, 1), groups, groups * std::max(tokens, 1));
        if (pkt_plan.packet_bytes > 0) {
            pkt_buf = DeviceBuffer(dev.device_id(), pkt_plan.packet_bytes);
        }
        pkt_scratch = DeviceBuffer(dev.device_id(), std::max<std::size_t>(pkt_plan.prepare_scratch_bytes, 256));
        pkt.opaque_storage      = pkt_plan.packet_bytes > 0 ? pkt_buf.span() : MemorySpan{};
        pkt.opaque_encoding_tag = pkt_plan.opaque_encoding_tag;
        pkt.k                   = k_g;
        pkt.tokens              = groups * tokens;
        Tensor x_flat(d_x.span(), DType::BF16, {k_g, groups * tokens});
        if (pkt_plan.requires_bf16 || pkt_plan.aliases_bf16) { pkt.bf16_view = x_flat; }
        WorkspaceArena pws(pkt_scratch.span());
        prepare_activation_packet(x_flat, pkt_plan, pkt, pws, exec);
    }

    auto launch = [&]() {
        if (via_packet) {
            grouped_linear(pkt, wb.weight, out_t, policy, ws, exec);
        } else {
            grouped_linear(x_t, wb.weight, out_t, policy, ws, exec);
        }
    };

    if (test_graph) {
        capture_and_replay_graph(cuda_stream_of(exec), launch);
    } else {
        launch();
        dev.synchronize();
    }

    CHECK(d_x.verify_guards());
    CHECK(d_out.verify_guards());
    CHECK(ws_buf.verify_guards());

    std::vector<std::uint16_t> got(out_elems);
    CUDA_CHECK(cudaMemcpy(got.data(), out_t.data, out_elems * 2, cudaMemcpyDeviceToHost));

    std::vector<double> ref;
    reference_grouped_linear_f64(wb.group0_host, groups, h_x.data(), tokens, ref);
    const auto err = compare_bf16_vs_f64(got, ref);
    const double tol =
        (qtype == QType::BF16) ? 1.5e-2 : (policy == ActivationPolicy::A16Only ? 2.0e-2 : 3.5e-2);
    INFO("qtype=" << static_cast<int>(qtype) << " G=" << groups << " N_g=" << n_g << " K_g=" << k_g
                  << " T=" << tokens << " policy=" << static_cast<int>(policy)
                  << " packet=" << via_packet << " rel_l2=" << err.rel_l2
                  << " max_abs=" << err.max_abs);
    CHECK(err.rel_l2 < tol);
}

} // namespace

TEST_CASE("grouped_linear: BF16 & FP8_ROW across production G=8/4 and small G=1/2 shapes") {
    for (const QType qt : {QType::BF16, QType::FP8_E4M3FN_ROW_BF16}) {
        const ActivationPolicy pol =
            qt == QType::BF16 ? ActivationPolicy::A16Only : ActivationPolicy::AllowA8;
        // Generalized small shapes
        verify_grouped_case(qt, 1, 128, 256, 3, pol, false, false);
        verify_grouped_case(qt, 2, 256, 512, 7, pol, true, false);
        // DeepSeek-V4.1 wo_a production shape (G=8, N_g=1024, K_g=4096) & DCP=2/ETP=2 (G=4)
        for (const int t : {1, 6, 32, 256}) {
            verify_grouped_case(qt, 8, 1024, 4096, t, pol, false, t == 6);
        }
        verify_grouped_case(qt, 8, 1024, 4096, 16, pol, true, true);
        verify_grouped_case(qt, 4, 1024, 4096, 12, pol, false, false);
    }
}

TEST_CASE("grouped_linear: MXFP8 across production G=8 and small shapes") {
    auto& dev = gpu();
    (void)dev;
    // Skip cleanly if target backend does not implement MXFP8 grouped_linear.
    bool mxfp8_supported = true;
    try {
        (void)grouped_linear_workspace_capacity_bytes(
            QType::MXFP8, QuantLayout::RowGroupScale, 8, 1024, 4096, ActivationPolicy::AllowA8, 1,
            64);
    } catch (const std::invalid_argument&) { mxfp8_supported = false; }
    if (!mxfp8_supported) { return; }

    verify_grouped_case(QType::MXFP8, 2, 256, 512, 7, ActivationPolicy::AllowA8, false, false);
    for (const int t : {1, 6, 32, 256}) {
        verify_grouped_case(QType::MXFP8, 8, 1024, 4096, t, ActivationPolicy::AllowA8, false,
                            t == 6);
    }
    verify_grouped_case(QType::MXFP8, 8, 1024, 4096, 16, ActivationPolicy::AllowA8, true, true);
}

TEST_CASE("grouped_linear: T==0 safe no-op and operand contract rejection") {
    auto& dev = gpu();
    auto exec = dev.compute_view();
    auto wb   = make_grouped_test_weight(dev, QType::BF16, 4, 128, 256, 0x9999ULL);
    DeviceBuffer ws_buf(dev.device_id(), 256);
    WorkspaceArena ws(ws_buf.span());

    // T == 0 empty no-op (Tensor & Packet)
    Tensor x_empty{}, out_empty{};
    CHECK_NOTHROW(grouped_linear(x_empty, wb.weight, out_empty, ActivationPolicy::A16Only, ws, exec));

    ActivationPacket pkt_empty{};
    pkt_empty.k      = 256;
    pkt_empty.tokens = 0;
    CHECK_NOTHROW(
        grouped_linear(pkt_empty, wb.weight, out_empty, ActivationPolicy::A16Only, ws, exec));

    // Reject 2D weight passed to grouped_linear
    auto w2d = make_test_weight(dev, QType::BF16, 512, 256, 0x1111ULL);
    DeviceBuffer dx(dev.device_id(), 256 * 4 * 2), dy(dev.device_id(), 128 * 4 * 2);
    Tensor xt(dx.span(), DType::BF16, {256, 4, 1}), yt(dy.span(), DType::BF16, {128, 4, 1});
    CHECK_THROWS_AS(grouped_linear(xt, w2d.weight, yt, ActivationPolicy::A16Only, ws, exec),
                    std::invalid_argument);
}
