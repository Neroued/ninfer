#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/dense.h"
#include "common/numeric/math.h"
#include "common/testing/prng.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

void h2d(void* dst, const void* src, std::size_t n) {
    if (n > 0) {
        CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
}
void d2h(void* dst, const void* src, std::size_t n) {
    if (n > 0) { CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); }
}

void verify_lse_merge_case(DeviceContext& ctx, std::int32_t D, std::int32_t Hq, std::int32_t T,
                           std::int32_t R, bool with_gate, bool with_lse_out, bool test_graph,
                           std::uint64_t seed) {
    auto exec = ctx.compute_view();

    const std::size_t total_rows = static_cast<std::size_t>(Hq) * T;
    std::vector<std::uint16_t> h_po(total_rows * D * R);
    std::vector<float> h_pl(total_rows * R);
    std::vector<std::uint16_t> h_gate(total_rows * D);

    std::uint64_t seq = 0;
    for (auto& v : h_po) { v = float_to_bf16_bits_rn(uniform_f32(seq++, seed, -2.0F, 2.0F)); }
    for (auto& g : h_gate) { g = float_to_bf16_bits_rn(uniform_f32(seq++, seed + 55U, -3.0F, 3.0F)); }

    for (std::size_t row = 0; row < total_rows; ++row) {
        const bool all_empty = (row == total_rows - 1U && total_rows > 1U);
        for (std::int32_t r = 0; r < R; ++r) {
            if (all_empty || (R >= 2 && ((row + r) % 3U == 0U) && r != 0)) {
                const auto slot = std::size_t(r) * total_rows + row;
                h_pl[slot] = -std::numeric_limits<float>::infinity();
                std::fill_n(h_po.begin() + slot * D, D, test_poison::kBf16QuietNaN);
            } else {
                h_pl[std::size_t(r) * total_rows + row] =
                    uniform_f32(seq++, seed + 99U, -6.0F, 6.0F);
            }
        }
    }

    DeviceBuffer d_po(ctx.device_id(), h_po.size() * 2U);
    DeviceBuffer d_pl(ctx.device_id(), h_pl.size() * 4U);
    DeviceBuffer d_gate(ctx.device_id(), h_gate.size() * 2U);
    DeviceBuffer d_out(ctx.device_id(), total_rows * D * 2U);
    DeviceBuffer d_lse(ctx.device_id(), total_rows * 4U);
    h2d(d_po.data(), h_po.data(), d_po.size());
    h2d(d_pl.data(), h_pl.data(), d_pl.size());
    h2d(d_gate.data(), h_gate.data(), d_gate.size());

    Tensor t_po(d_po.span(), DType::BF16, {D, Hq, T, R});
    Tensor t_pl(d_pl.span(), DType::FP32, {Hq, T, R});
    Tensor t_gate(d_gate.span(), DType::BF16, {D, Hq, T});
    Tensor t_out(d_out.span(), DType::BF16, {D, Hq, T});
    Tensor t_lse(d_lse.span(), DType::FP32, {Hq, T});

    test_poison::poison_bf16_qnan(d_out, cuda_stream_of(exec));
    test_poison::poison_f32_qnan(d_lse, cuda_stream_of(exec));
    auto launch = [&]() {
        attention_lse_merge(t_po, t_pl, t_out, exec, with_gate ? &t_gate : nullptr,
                            with_lse_out ? &t_lse : nullptr);
    };
    if (test_graph) {
        DecodeGraphDefinition def;
        def.capture(cuda_stream_of(exec), [&]() { launch(); });
        DecodeGraphExecutable exe;
        exe.instantiate(def);
        exe.launch(cuda_stream_of(exec));
    } else {
        launch();
    }
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    std::vector<std::uint16_t> h_out(total_rows * D);
    std::vector<float> h_lse(total_rows);
    d2h(h_out.data(), d_out.data(), h_out.size() * 2U);
    if (with_lse_out) { d2h(h_lse.data(), d_lse.data(), h_lse.size() * 4U); }

    for (std::size_t row = 0; row < total_rows; ++row) {
        double m = -std::numeric_limits<double>::infinity();
        for (std::int32_t r = 0; r < R; ++r) {
            const double v = h_pl[std::size_t(r) * total_rows + row];
            if (std::isfinite(v) && v > m) { m = v; }
        }
        if (!std::isfinite(m)) {
            for (std::int32_t d = 0; d < D; ++d) {
                CHECK(h_out[row * D + d] == 0U);
            }
            if (with_lse_out) { CHECK((std::isinf(h_lse[row]) && h_lse[row] < 0.0F)); }
            continue;
        }
        std::vector<double> w(R, 0.0);
        double sw = 0.0;
        for (std::int32_t r = 0; r < R; ++r) {
            const double v = h_pl[std::size_t(r) * total_rows + row];
            if (std::isfinite(v)) {
                w[r] = std::exp(v - m);
                sw += w[r];
            }
        }
        const double ref_lse = m + std::log(sw);
        if (with_lse_out) {
            CHECK(double(h_lse[row]) == doctest::Approx(ref_lse).epsilon(1e-4).scale(1.0));
        }
        for (std::int32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (std::int32_t r = 0; r < R; ++r) {
                if (w[r] == 0.0) { continue; }
                const float pv = bf16_bits_to_float(h_po[(std::size_t(r) * total_rows + row) * D + d]);
                acc += w[r] * double(pv);
            }
            double ref = acc / sw;
            if (with_gate) {
                const double gv = bf16_bits_to_float(h_gate[row * D + d]);
                ref *= 1.0 / (1.0 + std::exp(-gv));
            }
            const double got = bf16_bits_to_float(h_out[row * D + d]);
            CHECK(std::abs(got - ref) <= std::max(0.025, 0.02 * std::abs(ref)));
        }
    }
}

struct OwnedPagedKv {
    DeviceBuffer arena;
    DeviceBuffer pt_buf;
    PagedKvTrackView track{};
};

std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

OwnedPagedKv make_bf16_paged_kv(const DeviceContext& dev, AttentionHeadGeometry g,
                                std::uint32_t block_tokens, std::int32_t num_rows,
                                std::uint32_t max_pages, std::uint32_t cp_rank,
                                std::uint32_t cp_size) {
    const std::size_t rows_per_page = static_cast<std::size_t>(g.kv_heads) * block_tokens;
    const std::size_t k_bytes       = align256(rows_per_page * g.head_dim * 2U);
    const std::size_t v_bytes       = align256(rows_per_page * g.head_dim * 2U);
    const std::size_t page_bytes    = k_bytes + v_bytes;
    const std::uint32_t total_pages = static_cast<std::uint32_t>(num_rows) * max_pages;

    DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(total_pages) * page_bytes);
    CUDA_CHECK(cudaMemset(arena.data(), 0, arena.size()));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    std::vector<std::int32_t> pt(total_pages);
    for (std::uint32_t i = 0; i < total_pages; ++i) {
        pt[i] = static_cast<std::int32_t>((std::size_t(i) * page_bytes) >> 8);
    }
    DeviceBuffer pt_buf(dev.device_id(), pt.size() * 4U);
    h2d(pt_buf.data(), pt.data(), pt_buf.size());

    PagedKvTrackView tr{};
    tr.arena_base            = arena.span();
    tr.page_table            = Tensor(pt_buf.span(), DType::I32,
                                      {static_cast<std::int32_t>(max_pages), num_rows});
    tr.residency             = context::TrackResidency::DeviceResident;
    tr.block_tokens          = block_tokens;
    tr.max_pages_per_seq     = max_pages;
    tr.sliding_window_blocks = 0;
    tr.cp_rank               = cp_rank;
    tr.cp_size               = cp_size;
    tr.record_bytes          = page_bytes;
    tr.num_planes            = 2U;
    tr.planes[0] = {0, k_bytes, DType::BF16, context::KvQuantFormat::None,
                    static_cast<std::uint32_t>(g.head_dim), static_cast<std::uint32_t>(g.kv_heads),
                    1, 1};
    tr.planes[1] = {k_bytes, v_bytes, DType::BF16, context::KvQuantFormat::None,
                    static_cast<std::uint32_t>(g.head_dim), static_cast<std::uint32_t>(g.kv_heads),
                    1, 1};
    return {std::move(arena), std::move(pt_buf), tr};
}

} // namespace

TEST_CASE("attention_lse_merge: vectorized D=64/128/256 + general D=96, R=1..40, gate & Graph") {
    DeviceContext ctx(0);
    verify_lse_merge_case(ctx, 256, 16, 8, 2, true, true, true, 11);
    verify_lse_merge_case(ctx, 256, 8, 5, 4, true, true, false, 22);
    verify_lse_merge_case(ctx, 128, 12, 7, 8, true, true, false, 33);
    verify_lse_merge_case(ctx, 64, 6, 4, 1, false, true, false, 44);
    verify_lse_merge_case(ctx, 96, 4, 6, 40, true, true, false, 55); // R=40 > 32 warp path!
}

TEST_CASE("attention_lse_merge: exact equivalence with kv_cp=2 and kv_cp=4 causal_paged_attention + output_gate") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();

    // Qwen3.5 Full GQA geometry: D=256, Hq=16, Hkv=2, block_tokens=16.
    const AttentionHeadGeometry geom{256, 16, 2};
    for (const std::uint32_t block_tokens : {16U, 64U}) {
    const std::int32_t prefill_len   = static_cast<std::int32_t>(block_tokens * 4U + 6U);
    const std::int32_t verify_w      = 4;
    const std::int32_t B             = 2;
    const std::uint32_t max_pages    = 16;

    AttentionKvFormat fmt{};
    fmt.k_quant             = context::KvQuantFormat::None;
    fmt.v_quant             = context::KvQuantFormat::None;
    fmt.v_unquantized_dtype = DType::BF16;
    fmt.block_tokens        = block_tokens;

    const std::size_t ws_bytes = std::max(
        causal_paged_attention_workspace_capacity_bytes(geom, fmt, B, 1, prefill_len),
        causal_paged_attention_workspace_capacity_bytes(geom, fmt, B, 1, verify_w));
    DeviceBuffer ws_buf(ctx.device_id(), std::max<std::size_t>(ws_bytes, 4096U));
    WorkspaceArena ws(ws_buf.span());

    std::uint64_t seq = 0;
    auto rand_bf16 = [&](std::size_t n, std::uint64_t s) {
        std::vector<std::uint16_t> v(n);
        for (auto& x : v) { x = float_to_bf16_bits_rn(uniform_f32(seq++, s, -0.5F, 0.5F)); }
        return v;
    };

    const auto h_qp   = rand_bf16(std::size_t(geom.head_dim) * geom.query_heads * prefill_len * B, 1001);
    const auto h_kp   = rand_bf16(std::size_t(geom.head_dim) * geom.kv_heads * prefill_len * B, 1002);
    const auto h_vp   = rand_bf16(std::size_t(geom.head_dim) * geom.kv_heads * prefill_len * B, 1003);
    const auto h_qd   = rand_bf16(std::size_t(geom.head_dim) * geom.query_heads * verify_w * B, 1004);
    const auto h_kd   = rand_bf16(std::size_t(geom.head_dim) * geom.kv_heads * verify_w * B, 1005);
    const auto h_vd   = rand_bf16(std::size_t(geom.head_dim) * geom.kv_heads * verify_w * B, 1006);
    const auto h_gate = rand_bf16(std::size_t(geom.head_dim) * geom.query_heads * verify_w * B, 1007);

    std::vector<std::int32_t> h_pos_p(prefill_len * B);
    for (std::int32_t b = 0; b < B; ++b) {
        for (std::int32_t t = 0; t < prefill_len; ++t) { h_pos_p[b * prefill_len + t] = t; }
    }
    std::vector<std::int32_t> h_pos_d(verify_w * B);
    for (std::int32_t b = 0; b < B; ++b) {
        for (std::int32_t w = 0; w < verify_w; ++w) { h_pos_d[b * verify_w + w] = prefill_len + w; }
    }
    std::vector<std::int32_t> h_vc_p = {prefill_len, prefill_len - 5};
    std::vector<std::int32_t> h_vc_d = {verify_w, verify_w - 1}; // test inert tail column!
    std::vector<std::int32_t> h_rows = {0, 1};

    auto up_bf16 = [&](const std::vector<std::uint16_t>& h, std::initializer_list<std::int32_t> sh) {
        DeviceBuffer buf(ctx.device_id(), h.size() * 2U);
        h2d(buf.data(), h.data(), buf.size());
        Tensor t(buf.span(), DType::BF16, sh);
        return std::pair{std::move(buf), t};
    };
    auto up_i32 = [&](const std::vector<std::int32_t>& h, std::initializer_list<std::int32_t> sh) {
        DeviceBuffer buf(ctx.device_id(), h.size() * 4U);
        h2d(buf.data(), h.data(), buf.size());
        Tensor t(buf.span(), DType::I32, sh);
        return std::pair{std::move(buf), t};
    };

    auto [b_qp, t_qp]     = up_bf16(h_qp, {geom.head_dim, geom.query_heads, prefill_len, B});
    auto [b_kp, t_kp]     = up_bf16(h_kp, {geom.head_dim, geom.kv_heads, prefill_len, B});
    auto [b_vp, t_vp]     = up_bf16(h_vp, {geom.head_dim, geom.kv_heads, prefill_len, B});
    auto [b_qd, t_qd]     = up_bf16(h_qd, {geom.head_dim, geom.query_heads, verify_w, B});
    auto [b_kd, t_kd]     = up_bf16(h_kd, {geom.head_dim, geom.kv_heads, verify_w, B});
    auto [b_vd, t_vd]     = up_bf16(h_vd, {geom.head_dim, geom.kv_heads, verify_w, B});
    auto [b_gate, t_gate] = up_bf16(h_gate, {geom.head_dim, geom.query_heads, verify_w, B});
    auto [b_pp, t_pp]     = up_i32(h_pos_p, {prefill_len, B});
    auto [b_pd, t_pd]     = up_i32(h_pos_d, {verify_w, B});
    auto [b_vcp, t_vcp]   = up_i32(h_vc_p, {B});
    auto [b_vcd, t_vcd]   = up_i32(h_vc_d, {B});
    auto [b_rows, t_rows] = up_i32(h_rows, {B});

    DeviceBuffer d_out_p(ctx.device_id(), h_qp.size() * 2U);
    Tensor t_out_p(d_out_p.span(), DType::BF16, {geom.head_dim, geom.query_heads, prefill_len, B});
    DeviceBuffer d_ref_d(ctx.device_id(), h_qd.size() * 2U);
    Tensor t_ref_d(d_ref_d.span(), DType::BF16, {geom.head_dim, geom.query_heads, verify_w, B});

    // Reference single-rank (cp_size = 1) with fused output_gate.
    auto kv_ref = make_bf16_paged_kv(ctx, geom, block_tokens, B, max_pages, 0, 1);
    causal_paged_attention(t_qp, t_kp, t_vp, t_pp, t_vcp, t_rows, geom, kv_ref.track, 0, ws,
                           t_out_p, exec);
    AttentionMathOptions ref_opts{};
    ref_opts.output_gate = &t_gate;
    causal_paged_attention(t_qd, t_kd, t_vd, t_pd, t_vcd, t_rows, geom, kv_ref.track, 0, ws,
                           t_ref_d, exec, ref_opts);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    std::vector<std::uint16_t> h_ref(h_qd.size());
    d2h(h_ref.data(), d_ref_d.data(), d_ref_d.size());

    // Compare against sharded kv_cp = 2 and kv_cp = 4 + attention_lse_merge(..., &t_gate)!
    for (std::uint32_t cp_size : {2U, 4U}) {
        const std::int32_t T = verify_w * B;
        DeviceBuffer d_po(ctx.device_id(), h_qd.size() * 2U * cp_size);
        DeviceBuffer d_pl(ctx.device_id(), std::size_t(geom.query_heads) * T * 4U * cp_size);
        DeviceBuffer d_merged(ctx.device_id(), h_qd.size() * 2U);

        std::vector<OwnedPagedKv> rank_kvs;
        rank_kvs.reserve(cp_size);
        for (std::uint32_t cp_rank = 0; cp_rank < cp_size; ++cp_rank) {
            rank_kvs.push_back(make_bf16_paged_kv(ctx, geom, block_tokens, B, max_pages, cp_rank, cp_size));
            auto& kv_r = rank_kvs.back();
            causal_paged_attention(t_qp, t_kp, t_vp, t_pp, t_vcp, t_rows, geom, kv_r.track, 0, ws,
                                   t_out_p, exec);

            auto* po_ptr = static_cast<std::byte*>(d_po.data()) + cp_rank * h_qd.size() * 2U;
            auto* pl_ptr = static_cast<std::byte*>(d_pl.data()) +
                           cp_rank * std::size_t(geom.query_heads) * T * 4U;
            Tensor t_out_r(MemorySpan{po_ptr, h_qd.size() * 2U, MemoryKind::Device, ctx.device_id()},
                           DType::BF16, {geom.head_dim, geom.query_heads, verify_w, B});
            Tensor t_lse_r(MemorySpan{pl_ptr, std::size_t(geom.query_heads) * T * 4U,
                                      MemoryKind::Device, ctx.device_id()},
                           DType::FP32, {geom.query_heads, verify_w, B});
            AttentionMathOptions cp_opts{};
            cp_opts.lse_out = &t_lse_r;
            causal_paged_attention(t_qd, t_kd, t_vd, t_pd, t_vcd, t_rows, geom, kv_r.track, 0, ws,
                                   t_out_r, exec, cp_opts);
        }

        Tensor t_po(d_po.span(), DType::BF16, {geom.head_dim, geom.query_heads, T, static_cast<std::int32_t>(cp_size)});
        Tensor t_pl(d_pl.span(), DType::FP32, {geom.query_heads, T, static_cast<std::int32_t>(cp_size)});
        Tensor t_merged(d_merged.span(), DType::BF16, {geom.head_dim, geom.query_heads, verify_w, B});
        attention_lse_merge(t_po, t_pl, t_merged, exec, &t_gate);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> h_got(h_qd.size());
        d2h(h_got.data(), d_merged.data(), d_merged.size());

        double max_abs = 0.0;
        std::size_t max_idx = 0;
        for (std::size_t i = 0; i < h_ref.size(); ++i) {
            const double diff = std::abs(double(bf16_bits_to_float(h_got[i])) -
                                         double(bf16_bits_to_float(h_ref[i])));
            if (diff > max_abs) { max_abs = diff; max_idx = i; }
        }
        if (max_abs > 0.02) {
            std::size_t d = max_idx % geom.head_dim;
            std::size_t tmp = max_idx / geom.head_dim;
            std::size_t qh = tmp % geom.query_heads;
            tmp /= geom.query_heads;
            std::size_t w = tmp % verify_w;
            std::size_t b = tmp / verify_w;
            std::vector<float> h_pl(std::size_t(geom.query_heads) * T * cp_size);
            d2h(h_pl.data(), d_pl.data(), h_pl.size() * 4U);
            MESSAGE("cp_size=", cp_size, " max_abs=", max_abs, " at (b=", b, ",w=", w, ",qh=", qh, ",d=", d,
                    ") got=", bf16_bits_to_float(h_got[max_idx]), " ref=", bf16_bits_to_float(h_ref[max_idx]));
            for (std::uint32_t r = 0; r < cp_size; ++r) {
                MESSAGE("  rank ", r, " lse=", h_pl[(std::size_t(r) * T + (b * verify_w + w)) * geom.query_heads + qh]);
            }
        }
        CHECK(max_abs <= 0.02);
    }
    }
}
