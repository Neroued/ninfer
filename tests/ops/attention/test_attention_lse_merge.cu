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
#include <cstring>
#include <limits>
#include <stdexcept>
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

namespace {

void assert_packed_padding_zero(const std::vector<std::uint8_t>& packed_bytes,
                                const AttentionCpPackedLayout& layout, std::int32_t peers) {
    REQUIRE(packed_bytes.size() == layout.total_bytes);
    for (std::int32_t r = 0; r < peers; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * layout.peer_stride_bytes;
        for (std::size_t b = layout.o_bytes_per_peer; b < layout.lse_offset_bytes; ++b) {
            CHECK(packed_bytes[base + b] == 0U);
        }
        for (std::size_t b = layout.lse_offset_bytes + layout.lse_bytes_per_peer;
             b < layout.peer_stride_bytes; ++b) {
            CHECK(packed_bytes[base + b] == 0U);
        }
    }
}

void verify_packed_output_vs_ref(const std::vector<std::uint16_t>& h_po_rank_major,
                                 const std::vector<float>& h_pl_rank_major,
                                 const std::vector<std::uint16_t>& h_gate,
                                 const std::vector<std::uint16_t>& h_out,
                                 const std::vector<float>& h_lse, std::int32_t D, std::int32_t Hq,
                                 std::int32_t T, std::int32_t R, bool with_gate, bool with_lse_out,
                                 double abs_tol, double rel_tol) {
    const std::size_t total_rows = static_cast<std::size_t>(Hq) * T;
    for (std::size_t row = 0; row < total_rows; ++row) {
        double m = -std::numeric_limits<double>::infinity();
        for (std::int32_t r = 0; r < R; ++r) {
            const double v = h_pl_rank_major[static_cast<std::size_t>(r) * total_rows + row];
            if (std::isfinite(v) && v > m) { m = v; }
        }
        if (!std::isfinite(m)) {
            for (std::int32_t d = 0; d < D; ++d) {
                CHECK(h_out[row * D + d] == 0U);
            }
            if (with_lse_out) { CHECK((std::isinf(h_lse[row]) && h_lse[row] < 0.0F)); }
            continue;
        }
        std::vector<double> w(static_cast<std::size_t>(R), 0.0);
        double sw = 0.0;
        for (std::int32_t r = 0; r < R; ++r) {
            const double v = h_pl_rank_major[static_cast<std::size_t>(r) * total_rows + row];
            if (std::isfinite(v)) {
                w[static_cast<std::size_t>(r)] = std::exp(v - m);
                sw += w[static_cast<std::size_t>(r)];
            }
        }
        const double ref_lse = m + std::log(sw);
        if (with_lse_out) {
            CHECK(double(h_lse[row]) == doctest::Approx(ref_lse).epsilon(1e-4).scale(1.0));
        }
        for (std::int32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (std::int32_t r = 0; r < R; ++r) {
                if (w[static_cast<std::size_t>(r)] == 0.0) { continue; }
                const float pv = bf16_bits_to_float(
                    h_po_rank_major[(static_cast<std::size_t>(r) * total_rows + row) * D + d]);
                acc += w[static_cast<std::size_t>(r)] * double(pv);
            }
            double ref = acc / sw;
            if (with_gate) {
                const double gv = bf16_bits_to_float(h_gate[row * D + d]);
                ref *= 1.0 / (1.0 + std::exp(-gv));
            }
            const double got = bf16_bits_to_float(h_out[row * D + d]);
            CHECK(std::abs(got - ref) <= std::max(abs_tol, rel_tol * std::abs(ref)));
        }
    }
}

void verify_packed_alltoall_case(DeviceContext& ctx, std::int32_t D, std::int32_t Hq,
                                 std::int32_t T, std::int32_t peers,
                                 AttentionCpSplitAxis split_axis, bool use_4d, bool use_2d_packed,
                                 bool with_gate, bool with_lse_out, bool test_graph,
                                 std::uint64_t seed) {
    auto exec             = ctx.compute_view();
    const auto layout     = plan_attention_cp_packed_layout(D, Hq, T, peers);
    const std::int32_t W  = (use_4d && T >= 2 && (T % 2 == 0)) ? 2 : 1;
    const std::int32_t B  = (T == 0) ? 0 : (T / W);
    const std::size_t loc_rows = static_cast<std::size_t>(Hq) * T;

    if (T == 0) {
        REQUIRE(layout.total_bytes == 0U);
        Tensor t_po{};
        t_po.dtype       = DType::BF16;
        t_po.memory_kind = MemoryKind::Device;
        t_po.device_id   = ctx.device_id();
        t_po.ne[0]       = D;
        t_po.ne[1]       = (split_axis == AttentionCpSplitAxis::Heads) ? (Hq * peers) : Hq;
        t_po.ne[2]       = 0;
        t_po.ne[3]       = 1;

        Tensor t_pl{};
        t_pl.dtype       = DType::FP32;
        t_pl.memory_kind = MemoryKind::Device;
        t_pl.device_id   = ctx.device_id();
        t_pl.ne[0]       = t_po.ne[1];
        t_pl.ne[1]       = 0;
        t_pl.ne[2]       = 1;
        t_pl.ne[3]       = 1;

        Tensor t_pack{};
        t_pack.dtype       = DType::U8;
        t_pack.memory_kind = MemoryKind::Device;
        t_pack.device_id   = ctx.device_id();
        t_pack.ne[0]       = 0;
        t_pack.ne[1]       = 1;
        t_pack.ne[2]       = 1;
        t_pack.ne[3]       = 1;

        Tensor t_out{};
        t_out.dtype       = DType::BF16;
        t_out.memory_kind = MemoryKind::Device;
        t_out.device_id   = ctx.device_id();
        t_out.ne[0]       = D;
        t_out.ne[1]       = Hq;
        t_out.ne[2]       = 0;
        t_out.ne[3]       = 1;

        CHECK_NOTHROW(attention_cp_pack_o_lse(t_po, t_pl, split_axis, peers, t_pack, exec));
        CHECK_NOTHROW(attention_lse_merge_packed(t_pack, peers, t_out, exec));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        return;
    }

    // Generate synthetic per-rank inputs for all `peers` ranks and simulate full AllToAll.
    const std::int32_t Hq_in = (split_axis == AttentionCpSplitAxis::Heads) ? (Hq * peers) : Hq;
    const std::int32_t T_in  = (split_axis == AttentionCpSplitAxis::Tokens) ? (T * peers) : T;
    const std::size_t in_rows = static_cast<std::size_t>(Hq_in) * T_in;

    std::vector<std::vector<std::uint16_t>> rank_o_in(static_cast<std::size_t>(peers),
                                                      std::vector<std::uint16_t>(in_rows * D));
    std::vector<std::vector<float>> rank_lse_in(static_cast<std::size_t>(peers),
                                                std::vector<float>(in_rows));

    std::uint64_t seq = 0;
    for (std::int32_t src_r = 0; src_r < peers; ++src_r) {
        auto& o = rank_o_in[static_cast<std::size_t>(src_r)];
        auto& l = rank_lse_in[static_cast<std::size_t>(src_r)];
        for (auto& v : o) { v = float_to_bf16_bits_rn(uniform_f32(seq++, seed + src_r * 17U, -2.0F, 2.0F)); }
        for (std::size_t row = 0; row < in_rows; ++row) {
            const std::int32_t h_g = static_cast<std::int32_t>(row % Hq_in);
            const std::int32_t t_g = static_cast<std::int32_t>(row / Hq_in);
            const std::int32_t loc_h = (split_axis == AttentionCpSplitAxis::Heads) ? (h_g % Hq) : h_g;
            const std::int32_t loc_t = (split_axis == AttentionCpSplitAxis::Tokens) ? (t_g % T) : t_g;
            const std::size_t loc_row = static_cast<std::size_t>(loc_t) * Hq + loc_h;
            const bool all_empty      = (loc_row == loc_rows - 1U && loc_rows > 1U);
            const bool rank_empty =
                (peers >= 2 && ((loc_row + static_cast<std::size_t>(src_r)) % 3U == 0U) &&
                 src_r != 0);
            if (all_empty || rank_empty) {
                l[row] = -std::numeric_limits<float>::infinity();
                std::fill_n(o.begin() + row * D, D, test_poison::kBf16QuietNaN);
            } else {
                l[row] = uniform_f32(seq++, seed + 101U + src_r * 19U, -6.0F, 6.0F);
            }
        }
    }

    // Run attention_cp_pack_o_lse on every rank, poisoning packed_send with 0xA5 first!
    DeviceBuffer d_po(ctx.device_id(), in_rows * D * 2U);
    DeviceBuffer d_pl(ctx.device_id(), in_rows * 4U);
    DeviceBuffer d_send(ctx.device_id(), layout.total_bytes);

    std::vector<std::vector<std::uint8_t>> packed_per_src(
        static_cast<std::size_t>(peers), std::vector<std::uint8_t>(layout.total_bytes));

    for (std::int32_t src_r = 0; src_r < peers; ++src_r) {
        h2d(d_po.data(), rank_o_in[static_cast<std::size_t>(src_r)].data(), d_po.size());
        h2d(d_pl.data(), rank_lse_in[static_cast<std::size_t>(src_r)].data(), d_pl.size());
        CUDA_CHECK(cudaMemsetAsync(d_send.data(), 0xA5, d_send.size(), cuda_stream_of(exec)));

        Tensor t_po = (split_axis == AttentionCpSplitAxis::Heads && use_4d)
                          ? Tensor(d_po.span(), DType::BF16, {D, Hq_in, W, B})
                          : Tensor(d_po.span(), DType::BF16, {D, Hq_in, T_in});
        Tensor t_pl = (split_axis == AttentionCpSplitAxis::Heads && use_4d)
                          ? Tensor(d_pl.span(), DType::FP32, {Hq_in, W, B})
                          : Tensor(d_pl.span(), DType::FP32, {Hq_in, T_in});
        Tensor t_send =
            use_2d_packed
                ? Tensor(d_send.span(), DType::U8,
                         {static_cast<std::int32_t>(layout.peer_stride_bytes), peers})
                : Tensor(d_send.span(), DType::U8, {static_cast<std::int32_t>(layout.total_bytes)});

        if (test_graph && src_r == 0) {
            DecodeGraphDefinition def;
            def.capture(cuda_stream_of(exec), [&]() {
                attention_cp_pack_o_lse(t_po, t_pl, split_axis, peers, t_send, exec);
            });
            DecodeGraphExecutable exe;
            exe.instantiate(def);
            exe.launch(cuda_stream_of(exec));
        } else {
            attention_cp_pack_o_lse(t_po, t_pl, split_axis, peers, t_send, exec);
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        d2h(packed_per_src[static_cast<std::size_t>(src_r)].data(), d_send.data(), d_send.size());
        assert_packed_padding_zero(packed_per_src[static_cast<std::size_t>(src_r)], layout, peers);
    }

    // Verify receiver rank `dst_r` (test all destination ranks for small peers, or dst_r=0 and peers-1).
    std::vector<std::uint16_t> h_gate(loc_rows * D);
    for (auto& g : h_gate) { g = float_to_bf16_bits_rn(uniform_f32(seq++, seed + 555U, -3.0F, 3.0F)); }
    DeviceBuffer d_gate(ctx.device_id(), h_gate.size() * 2U);
    h2d(d_gate.data(), h_gate.data(), d_gate.size());

    DeviceBuffer d_recv(ctx.device_id(), layout.total_bytes);
    DeviceBuffer d_out_packed(ctx.device_id(), loc_rows * D * 2U);
    DeviceBuffer d_lse_packed(ctx.device_id(), loc_rows * 4U);
    DeviceBuffer d_po_unpacked(ctx.device_id(), loc_rows * D * peers * 2U);
    DeviceBuffer d_pl_unpacked(ctx.device_id(), loc_rows * peers * 4U);
    DeviceBuffer d_out_unpacked(ctx.device_id(), loc_rows * D * 2U);
    DeviceBuffer d_lse_unpacked(ctx.device_id(), loc_rows * 4U);

    for (std::int32_t dst_r = 0; dst_r < peers; ++dst_r) {
        if (peers > 4 && dst_r != 0 && dst_r != peers - 1) { continue; }
        // Simulated AllToAll: dst_r receives slot dst_r from every src_r into its slot src_r.
        std::vector<std::uint8_t> h_recv(layout.total_bytes);
        std::vector<std::uint16_t> h_po_rm(loc_rows * D * peers);
        std::vector<float> h_pl_rm(loc_rows * peers);

        for (std::int32_t src_r = 0; src_r < peers; ++src_r) {
            std::memcpy(h_recv.data() + static_cast<std::size_t>(src_r) * layout.peer_stride_bytes,
                        packed_per_src[static_cast<std::size_t>(src_r)].data() +
                            static_cast<std::size_t>(dst_r) * layout.peer_stride_bytes,
                        layout.peer_stride_bytes);

            // Build reference rank-major unpacked arrays directly from source inputs.
            const auto& src_o = rank_o_in[static_cast<std::size_t>(src_r)];
            const auto& src_l = rank_lse_in[static_cast<std::size_t>(src_r)];
            for (std::int32_t t = 0; t < T; ++t) {
                for (std::int32_t h = 0; h < Hq; ++h) {
                    const std::size_t loc_row = static_cast<std::size_t>(t) * Hq + h;
                    const std::size_t src_row =
                        (split_axis == AttentionCpSplitAxis::Heads)
                            ? (static_cast<std::size_t>(t) * Hq_in +
                               static_cast<std::size_t>(dst_r) * Hq + h)
                            : ((static_cast<std::size_t>(dst_r) * T + t) * Hq + h);
                    h_pl_rm[static_cast<std::size_t>(src_r) * loc_rows + loc_row] = src_l[src_row];
                    std::copy_n(src_o.begin() + src_row * D, D,
                                h_po_rm.begin() +
                                    (static_cast<std::size_t>(src_r) * loc_rows + loc_row) * D);
                }
            }
        }

        h2d(d_recv.data(), h_recv.data(), d_recv.size());
        h2d(d_po_unpacked.data(), h_po_rm.data(), d_po_unpacked.size());
        h2d(d_pl_unpacked.data(), h_pl_rm.data(), d_pl_unpacked.size());

        Tensor t_recv =
            use_2d_packed
                ? Tensor(d_recv.span(), DType::U8,
                         {static_cast<std::int32_t>(layout.peer_stride_bytes), peers})
                : Tensor(d_recv.span(), DType::U8, {static_cast<std::int32_t>(layout.total_bytes)});
        Tensor t_out_p = use_4d ? Tensor(d_out_packed.span(), DType::BF16, {D, Hq, W, B})
                                : Tensor(d_out_packed.span(), DType::BF16, {D, Hq, T});
        Tensor t_lse_p = use_4d ? Tensor(d_lse_packed.span(), DType::FP32, {Hq, W, B})
                                : Tensor(d_lse_packed.span(), DType::FP32, {Hq, T});
        Tensor t_gate  = use_4d ? Tensor(d_gate.span(), DType::BF16, {D, Hq, W, B})
                                : Tensor(d_gate.span(), DType::BF16, {D, Hq, T});

        test_poison::poison_bf16_qnan(d_out_packed, cuda_stream_of(exec));
        test_poison::poison_f32_qnan(d_lse_packed, cuda_stream_of(exec));
        auto launch_packed = [&]() {
            attention_lse_merge_packed(t_recv, peers, t_out_p, exec,
                                       with_gate ? &t_gate : nullptr,
                                       with_lse_out ? &t_lse_p : nullptr);
        };
        if (test_graph && dst_r == 0) {
            DecodeGraphDefinition def;
            def.capture(cuda_stream_of(exec), [&]() { launch_packed(); });
            DecodeGraphExecutable exe;
            exe.instantiate(def);
            exe.launch(cuda_stream_of(exec));
        } else {
            launch_packed();
        }

        // Unpacked reference kernel
        Tensor t_po_u(d_po_unpacked.span(), DType::BF16, {D, Hq, T, peers});
        Tensor t_pl_u(d_pl_unpacked.span(), DType::FP32, {Hq, T, peers});
        Tensor t_out_u(d_out_unpacked.span(), DType::BF16, {D, Hq, T});
        Tensor t_lse_u(d_lse_unpacked.span(), DType::FP32, {Hq, T});
        Tensor t_gate_u(d_gate.span(), DType::BF16, {D, Hq, T});
        attention_lse_merge(t_po_u, t_pl_u, t_out_u, exec, with_gate ? &t_gate_u : nullptr,
                            with_lse_out ? &t_lse_u : nullptr);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> h_out_p(loc_rows * D);
        std::vector<float> h_lse_p(loc_rows);
        std::vector<std::uint16_t> h_out_u(loc_rows * D);
        std::vector<float> h_lse_u(loc_rows);
        d2h(h_out_p.data(), d_out_packed.data(), d_out_packed.size());
        d2h(h_out_u.data(), d_out_unpacked.data(), d_out_unpacked.size());
        if (with_lse_out) {
            d2h(h_lse_p.data(), d_lse_packed.data(), d_lse_packed.size());
            d2h(h_lse_u.data(), d_lse_unpacked.data(), d_lse_unpacked.size());
        }

        // Verify against FP64 mathematical reference
        verify_packed_output_vs_ref(h_po_rm, h_pl_rm, h_gate, h_out_p, h_lse_p, D, Hq, T, peers,
                                    with_gate, with_lse_out, 0.025, 0.02);

        // Verify equivalence against unpacked attention_lse_merge
        for (std::size_t i = 0; i < h_out_p.size(); ++i) {
            const float gp = bf16_bits_to_float(h_out_p[i]);
            const float gu = bf16_bits_to_float(h_out_u[i]);
            CHECK(std::abs(gp - gu) <= 1e-4F);
        }
        if (with_lse_out) {
            for (std::size_t i = 0; i < h_lse_p.size(); ++i) {
                if (std::isinf(h_lse_u[i])) {
                    CHECK((std::isinf(h_lse_p[i]) && h_lse_p[i] < 0.0F));
                } else {
                    CHECK(double(h_lse_p[i]) == doctest::Approx(double(h_lse_u[i])).epsilon(1e-5));
                }
            }
        }
    }
}

void verify_packed_allgather_case(DeviceContext& ctx, std::int32_t D, std::int32_t Hq,
                                  std::int32_t T, std::int32_t R, AttentionCpSplitAxis axis,
                                  bool with_gate, bool with_lse_out, std::uint64_t seed) {
    auto exec               = ctx.compute_view();
    const auto layout_1     = plan_attention_cp_packed_layout(D, Hq, T, 1);
    const auto layout_r     = plan_attention_cp_packed_layout(D, Hq, T, R);
    REQUIRE(layout_r.peer_stride_bytes == layout_1.peer_stride_bytes);
    REQUIRE(layout_r.total_bytes == layout_1.peer_stride_bytes * static_cast<std::size_t>(R));

    const std::size_t rows = static_cast<std::size_t>(Hq) * T;
    std::vector<std::uint16_t> h_po_rm(rows * D * R);
    std::vector<float> h_pl_rm(rows * R);
    std::vector<std::uint16_t> h_gate(rows * D);
    std::uint64_t seq = 0;
    for (auto& v : h_po_rm) { v = float_to_bf16_bits_rn(uniform_f32(seq++, seed, -2.0F, 2.0F)); }
    for (auto& g : h_gate) { g = float_to_bf16_bits_rn(uniform_f32(seq++, seed + 77U, -3.0F, 3.0F)); }
    for (std::size_t row = 0; row < rows; ++row) {
        const bool all_empty = (row == rows - 1U && rows > 1U);
        for (std::int32_t r = 0; r < R; ++r) {
            const std::size_t slot = static_cast<std::size_t>(r) * rows + row;
            if (all_empty || (R >= 2 && ((row + r) % 3U == 0U) && r != 0)) {
                h_pl_rm[slot] = -std::numeric_limits<float>::infinity();
                std::fill_n(h_po_rm.begin() + slot * D, D, test_poison::kBf16QuietNaN);
            } else {
                h_pl_rm[slot] = uniform_f32(seq++, seed + 99U, -6.0F, 6.0F);
            }
        }
    }

    DeviceBuffer d_o_loc(ctx.device_id(), rows * D * 2U);
    DeviceBuffer d_l_loc(ctx.device_id(), rows * 4U);
    DeviceBuffer d_send(ctx.device_id(), layout_1.total_bytes);
    DeviceBuffer d_recv(ctx.device_id(), layout_r.total_bytes);
    std::vector<std::uint8_t> h_slot(layout_1.total_bytes);

    for (std::int32_t r = 0; r < R; ++r) {
        h2d(d_o_loc.data(), h_po_rm.data() + static_cast<std::size_t>(r) * rows * D, d_o_loc.size());
        h2d(d_l_loc.data(), h_pl_rm.data() + static_cast<std::size_t>(r) * rows, d_l_loc.size());
        CUDA_CHECK(cudaMemsetAsync(d_send.data(), 0xA5, d_send.size(), cuda_stream_of(exec)));

        Tensor t_o(d_o_loc.span(), DType::BF16, {D, Hq, T});
        Tensor t_l(d_l_loc.span(), DType::FP32, {Hq, T});
        Tensor t_send(d_send.span(), DType::U8, {static_cast<std::int32_t>(layout_1.total_bytes)});
        attention_cp_pack_o_lse(t_o, t_l, axis, 1, t_send, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        d2h(h_slot.data(), d_send.data(), d_send.size());
        assert_packed_padding_zero(h_slot, layout_1, 1);

        // Simulated AllGather: append rank r's slot into d_recv[r * peer_stride_bytes]
        CUDA_CHECK(cudaMemcpy(
            static_cast<std::byte*>(d_recv.data()) +
                static_cast<std::size_t>(r) * layout_1.peer_stride_bytes,
            d_send.data(), layout_1.peer_stride_bytes, cudaMemcpyDeviceToDevice));
    }

    DeviceBuffer d_gate(ctx.device_id(), h_gate.size() * 2U);
    h2d(d_gate.data(), h_gate.data(), d_gate.size());
    DeviceBuffer d_out(ctx.device_id(), rows * D * 2U);
    DeviceBuffer d_lse(ctx.device_id(), rows * 4U);
    test_poison::poison_bf16_qnan(d_out, cuda_stream_of(exec));
    test_poison::poison_f32_qnan(d_lse, cuda_stream_of(exec));

    Tensor t_recv(d_recv.span(), DType::U8,
                  {static_cast<std::int32_t>(layout_1.peer_stride_bytes), R});
    Tensor t_out(d_out.span(), DType::BF16, {D, Hq, T});
    Tensor t_lse(d_lse.span(), DType::FP32, {Hq, T});
    Tensor t_gate(d_gate.span(), DType::BF16, {D, Hq, T});

    attention_lse_merge_packed(t_recv, R, t_out, exec, with_gate ? &t_gate : nullptr,
                               with_lse_out ? &t_lse : nullptr);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    std::vector<std::uint16_t> h_out(rows * D);
    std::vector<float> h_lse(rows);
    d2h(h_out.data(), d_out.data(), d_out.size());
    if (with_lse_out) { d2h(h_lse.data(), d_lse.data(), d_lse.size()); }

    verify_packed_output_vs_ref(h_po_rm, h_pl_rm, h_gate, h_out, h_lse, D, Hq, T, R, with_gate,
                                with_lse_out, 0.025, 0.02);
}

} // namespace

TEST_CASE("plan_attention_cp_packed_layout: constexpr 16B alignment and boundary invariants") {
    constexpr auto empty_t0 = plan_attention_cp_packed_layout(256, 8, 0, 4);
    static_assert(empty_t0.o_bytes_per_peer == 0U);
    static_assert(empty_t0.lse_offset_bytes == 0U);
    static_assert(empty_t0.lse_bytes_per_peer == 0U);
    static_assert(empty_t0.peer_stride_bytes == 0U);
    static_assert(empty_t0.total_bytes == 0U);

    constexpr auto bad_d = plan_attention_cp_packed_layout(0, 8, 4, 2);
    static_assert(bad_d.total_bytes == 0U);
    constexpr auto bad_h = plan_attention_cp_packed_layout(64, 0, 4, 2);
    static_assert(bad_h.total_bytes == 0U);
    constexpr auto bad_t = plan_attention_cp_packed_layout(64, 4, -1, 2);
    static_assert(bad_t.total_bytes == 0U);
    constexpr auto bad_p = plan_attention_cp_packed_layout(64, 4, 4, 0);
    static_assert(bad_p.total_bytes == 0U);

    // Odd local_heads * local_tokens forcing non-zero LSE padding:
    constexpr auto odd_lse = plan_attention_cp_packed_layout(64, 3, 1, 4);
    static_assert(odd_lse.o_bytes_per_peer == 384U);
    static_assert(odd_lse.lse_offset_bytes == 384U);
    static_assert(odd_lse.lse_bytes_per_peer == 12U);
    static_assert(odd_lse.peer_stride_bytes == 400U); // 4B LSE pad
    static_assert(odd_lse.total_bytes == 1600U);

    // Non-8-multiple D and odd Hq*T forcing BOTH non-zero O pad AND non-zero LSE pad:
    constexpr auto both_pads = plan_attention_cp_packed_layout(36, 3, 1, 2);
    static_assert(both_pads.o_bytes_per_peer == 216U);
    static_assert(both_pads.lse_offset_bytes == 224U); // 8B O pad
    static_assert(both_pads.lse_bytes_per_peer == 12U);
    static_assert(both_pads.peer_stride_bytes == 240U); // 4B LSE pad
    static_assert(both_pads.total_bytes == 480U);

    for (std::int32_t D : {3, 36, 64, 96, 128, 256}) {
        for (std::int32_t Hq : {1, 2, 3, 7, 16}) {
            for (std::int32_t T : {0, 1, 3, 17, 64}) {
                for (std::int32_t P : {1, 2, 4, 8}) {
                    const auto L = plan_attention_cp_packed_layout(D, Hq, T, P);
                    CHECK(L.o_bytes_per_peer ==
                          static_cast<std::size_t>(D) * Hq * T * 2U);
                    CHECK(L.lse_bytes_per_peer == static_cast<std::size_t>(Hq) * T * 4U);
                    CHECK((L.lse_offset_bytes % 16U) == 0U);
                    CHECK((L.peer_stride_bytes % 16U) == 0U);
                    CHECK(L.lse_offset_bytes >= L.o_bytes_per_peer);
                    CHECK(L.lse_offset_bytes - L.o_bytes_per_peer < 16U);
                    CHECK(L.peer_stride_bytes >= L.lse_offset_bytes + L.lse_bytes_per_peer);
                    CHECK(L.peer_stride_bytes - (L.lse_offset_bytes + L.lse_bytes_per_peer) < 16U);
                    CHECK(L.total_bytes == L.peer_stride_bytes * static_cast<std::size_t>(P));
                }
            }
        }
    }
}

TEST_CASE("attention_cp_pack_o_lse + attention_lse_merge_packed: AllToAll Heads/Tokens, AllGather, zero-pad & Graph") {
    DeviceContext ctx(0);

    // 1. T=0 no-op across both axes
    verify_packed_alltoall_case(ctx, 256, 4, 0, 2, AttentionCpSplitAxis::Heads, false, true, true, true, false, 1);
    verify_packed_alltoall_case(ctx, 128, 4, 0, 4, AttentionCpSplitAxis::Tokens, false, false, false, false, false, 2);

    // 2. Heads (DCP) AllToAll: 3D & 4D, D in {36, 64, 96, 128, 256}, peers in {1, 2, 4, 8}, T in {1, 3, 17, 64}
    verify_packed_alltoall_case(ctx, 256, 4, 1, 2, AttentionCpSplitAxis::Heads, false, true, true, true, true, 10);
    verify_packed_alltoall_case(ctx, 256, 3, 3, 4, AttentionCpSplitAxis::Heads, false, false, true, false, false, 11);
    verify_packed_alltoall_case(ctx, 128, 2, 17, 8, AttentionCpSplitAxis::Heads, false, true, false, true, false, 12);
    verify_packed_alltoall_case(ctx, 64, 3, 64, 2, AttentionCpSplitAxis::Heads, true, true, true, true, true, 13);
    verify_packed_alltoall_case(ctx, 96, 3, 3, 4, AttentionCpSplitAxis::Heads, false, true, true, true, false, 14);
    verify_packed_alltoall_case(ctx, 36, 3, 1, 2, AttentionCpSplitAxis::Heads, false, false, true, true, false, 15); // non-8-mult D -> both O-pad & LSE-pad!
    verify_packed_alltoall_case(ctx, 128, 4, 4, 1, AttentionCpSplitAxis::Heads, true, true, true, false, false, 16);

    // 3. Tokens (PCP-split) AllToAll: D in {36, 64, 96, 128, 256}, peers in {1, 2, 4, 8}, T in {1, 3, 17, 64}
    verify_packed_alltoall_case(ctx, 256, 4, 1, 2, AttentionCpSplitAxis::Tokens, false, true, true, true, true, 20);
    verify_packed_alltoall_case(ctx, 256, 3, 17, 4, AttentionCpSplitAxis::Tokens, false, true, true, false, false, 21);
    verify_packed_alltoall_case(ctx, 128, 5, 3, 8, AttentionCpSplitAxis::Tokens, false, false, false, true, false, 22);
    verify_packed_alltoall_case(ctx, 64, 3, 64, 2, AttentionCpSplitAxis::Tokens, false, true, true, true, false, 23);
    verify_packed_alltoall_case(ctx, 96, 1, 3, 4, AttentionCpSplitAxis::Tokens, false, true, true, true, false, 24);
    verify_packed_alltoall_case(ctx, 36, 1, 3, 4, AttentionCpSplitAxis::Tokens, false, true, false, true, false, 25); // non-8-mult D + odd Hq*T
    verify_packed_alltoall_case(ctx, 256, 2, 1, 1, AttentionCpSplitAxis::Tokens, false, true, true, true, false, 26);

    // 4. peers=1 pack + AllGather across R ranks (including R=40 > 32 warp path!)
    verify_packed_allgather_case(ctx, 256, 4, 3, 2, AttentionCpSplitAxis::Tokens, true, true, 30);
    verify_packed_allgather_case(ctx, 128, 3, 1, 4, AttentionCpSplitAxis::Heads, true, false, 31);
    verify_packed_allgather_case(ctx, 64, 3, 17, 8, AttentionCpSplitAxis::Tokens, false, true, 32);
    verify_packed_allgather_case(ctx, 96, 3, 3, 40, AttentionCpSplitAxis::Tokens, true, true, 33);
    verify_packed_allgather_case(ctx, 36, 3, 1, 4, AttentionCpSplitAxis::Tokens, true, true, 34);

    // 5. Fresh un-memset allocation (for compute-sanitizer --tool initcheck): pack + direct merge
    //    with both O-pad > 0 and LSE-pad > 0 (D=36, Hq=3, T=1, peers=2).
    {
        auto exec         = ctx.compute_view();
        const auto layout = plan_attention_cp_packed_layout(36, 3, 1, 2);
        REQUIRE(layout.lse_offset_bytes > layout.o_bytes_per_peer);
        REQUIRE(layout.peer_stride_bytes > layout.lse_offset_bytes + layout.lse_bytes_per_peer);
        std::vector<std::uint16_t> h_o(36 * 6, float_to_bf16_bits_rn(0.5F));
        std::vector<float> h_l(6, 1.0F);
        DeviceBuffer d_o(ctx.device_id(), h_o.size() * 2U);
        DeviceBuffer d_l(ctx.device_id(), h_l.size() * 4U);
        DeviceBuffer d_fresh(ctx.device_id(), layout.total_bytes); // intentionally NOT memset!
        DeviceBuffer d_out(ctx.device_id(), 36 * 3 * 2U);
        h2d(d_o.data(), h_o.data(), d_o.size());
        h2d(d_l.data(), h_l.data(), d_l.size());
        Tensor t_o(d_o.span(), DType::BF16, {36, 6, 1});
        Tensor t_l(d_l.span(), DType::FP32, {6, 1});
        Tensor t_fresh(d_fresh.span(), DType::U8, {static_cast<std::int32_t>(layout.total_bytes)});
        Tensor t_out(d_out.span(), DType::BF16, {36, 3, 1});
        attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, 2, t_fresh, exec);
        attention_lse_merge_packed(t_fresh, 2, t_out, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        std::vector<std::uint8_t> h_fresh(layout.total_bytes);
        d2h(h_fresh.data(), d_fresh.data(), d_fresh.size());
        assert_packed_padding_zero(h_fresh, layout, 2);
    }
}

TEST_CASE("attention_lse_merge_packed: 2-stage hybrid DCP -> PCP merge matches flat kv_cp merge and FP64 reference") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();

    struct HybridCase {
        std::int32_t D;
        std::int32_t Hq;
        std::int32_t T;
        std::int32_t dcp;
        std::int32_t pcp;
        std::uint64_t seed;
    };
    const HybridCase cases[] = {
        {256, 4, 1, 2, 2, 201},
        {256, 3, 17, 2, 2, 202},
        {128, 2, 5, 4, 2, 203},
        {96, 3, 3, 2, 4, 204},
        {64, 2, 8, 2, 2, 205},
    };

    for (const auto& c : cases) {
        const std::int32_t kv_cp  = c.dcp * c.pcp;
        const std::int32_t Hq_dcp = c.Hq * c.dcp;
        const std::size_t loc_rows = static_cast<std::size_t>(c.Hq) * c.T;
        const std::size_t dcp_rows = static_cast<std::size_t>(Hq_dcp) * c.T;

        // Every rank (p, d) produces partial (O, LSE) for all Hq_dcp heads over its KV shard.
        std::vector<std::vector<std::uint16_t>> o_pd(static_cast<std::size_t>(kv_cp),
                                                     std::vector<std::uint16_t>(dcp_rows * c.D));
        std::vector<std::vector<float>> l_pd(static_cast<std::size_t>(kv_cp),
                                             std::vector<float>(dcp_rows));

        std::uint64_t seq = 0;
        for (std::int32_t p = 0; p < c.pcp; ++p) {
            for (std::int32_t d = 0; d < c.dcp; ++d) {
                const std::size_t idx = static_cast<std::size_t>(p * c.dcp + d);
                for (auto& v : o_pd[idx]) {
                    v = float_to_bf16_bits_rn(uniform_f32(seq++, c.seed + idx * 13U, -2.0F, 2.0F));
                }
                for (std::int32_t t = 0; t < c.T; ++t) {
                    for (std::int32_t h_g = 0; h_g < Hq_dcp; ++h_g) {
                        const std::size_t row     = static_cast<std::size_t>(t) * Hq_dcp + h_g;
                        const std::size_t loc_row = static_cast<std::size_t>(t) * c.Hq + (h_g % c.Hq);
                        // Force:
                        // - last local row: ALL ranks empty (-inf)
                        // - first local row (if loc_rows > 2): entire p==0 DCP subgroup empty!
                        // - mixed individual empty ranks
                        const bool all_empty = (loc_row == loc_rows - 1U && loc_rows > 1U);
                        const bool p0_empty  = (loc_row == 0U && loc_rows > 2U && p == 0);
                        const bool one_empty = ((loc_row + idx) % 4U == 1U && !(p == c.pcp - 1 && d == 0));
                        if (all_empty || p0_empty || one_empty) {
                            l_pd[idx][row] = -std::numeric_limits<float>::infinity();
                            std::fill_n(o_pd[idx].begin() + row * c.D, c.D, test_poison::kBf16QuietNaN);
                        } else {
                            l_pd[idx][row] = uniform_f32(seq++, c.seed + 300U + idx * 17U, -5.0F, 5.0F);
                        }
                    }
                }
            }
        }

        std::vector<std::uint16_t> h_gate(loc_rows * c.D);
        for (auto& g : h_gate) { g = float_to_bf16_bits_rn(uniform_f32(seq++, c.seed + 777U, -3.0F, 3.0F)); }
        DeviceBuffer d_gate(ctx.device_id(), h_gate.size() * 2U);
        h2d(d_gate.data(), h_gate.data(), d_gate.size());
        Tensor t_gate(d_gate.span(), DType::BF16, {c.D, c.Hq, c.T});

        const auto layout_d = plan_attention_cp_packed_layout(c.D, c.Hq, c.T, c.dcp);
        const auto layout_1 = plan_attention_cp_packed_layout(c.D, c.Hq, c.T, 1);
        const auto layout_p = plan_attention_cp_packed_layout(c.D, c.Hq, c.T, c.pcp);

        DeviceBuffer d_o_in(ctx.device_id(), dcp_rows * c.D * 2U);
        DeviceBuffer d_l_in(ctx.device_id(), dcp_rows * 4U);
        DeviceBuffer d_send_d(ctx.device_id(), layout_d.total_bytes);
        DeviceBuffer d_recv_d(ctx.device_id(), layout_d.total_bytes);
        DeviceBuffer d_o_mid(ctx.device_id(), loc_rows * c.D * 2U);
        DeviceBuffer d_l_mid(ctx.device_id(), loc_rows * 4U);
        DeviceBuffer d_send_p(ctx.device_id(), layout_1.total_bytes);
        DeviceBuffer d_recv_p(ctx.device_id(), layout_p.total_bytes);
        DeviceBuffer d_out_2s(ctx.device_id(), loc_rows * c.D * 2U);
        DeviceBuffer d_lse_2s(ctx.device_id(), loc_rows * 4U);

        // Stage 1: pack on every (p, d)
        std::vector<std::vector<std::uint8_t>> packed_s1(
            static_cast<std::size_t>(kv_cp), std::vector<std::uint8_t>(layout_d.total_bytes));
        for (std::int32_t idx = 0; idx < kv_cp; ++idx) {
            h2d(d_o_in.data(), o_pd[static_cast<std::size_t>(idx)].data(), d_o_in.size());
            h2d(d_l_in.data(), l_pd[static_cast<std::size_t>(idx)].data(), d_l_in.size());
            CUDA_CHECK(cudaMemsetAsync(d_send_d.data(), 0xA5, d_send_d.size(), cuda_stream_of(exec)));
            Tensor t_o(d_o_in.span(), DType::BF16, {c.D, Hq_dcp, c.T});
            Tensor t_l(d_l_in.span(), DType::FP32, {Hq_dcp, c.T});
            Tensor t_sd(d_send_d.span(), DType::U8,
                        {static_cast<std::int32_t>(layout_d.peer_stride_bytes), c.dcp});
            attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, c.dcp, t_sd, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d2h(packed_s1[static_cast<std::size_t>(idx)].data(), d_send_d.data(), d_send_d.size());
        }

        // Verify for every target dcp_rank `r_d`:
        for (std::int32_t r_d = 0; r_d < c.dcp; ++r_d) {
            std::vector<std::uint8_t> h_recv_p(layout_p.total_bytes);
            for (std::int32_t p = 0; p < c.pcp; ++p) {
                // Simulated dcp_group AllToAll for rank (p, r_d)
                std::vector<std::uint8_t> h_recv_d(layout_d.total_bytes);
                for (std::int32_t d = 0; d < c.dcp; ++d) {
                    const std::size_t src_idx = static_cast<std::size_t>(p * c.dcp + d);
                    std::memcpy(h_recv_d.data() + static_cast<std::size_t>(d) * layout_d.peer_stride_bytes,
                                packed_s1[src_idx].data() +
                                    static_cast<std::size_t>(r_d) * layout_d.peer_stride_bytes,
                                layout_d.peer_stride_bytes);
                }
                h2d(d_recv_d.data(), h_recv_d.data(), d_recv_d.size());
                Tensor t_rd(d_recv_d.span(), DType::U8,
                            {static_cast<std::int32_t>(layout_d.peer_stride_bytes), c.dcp});
                Tensor t_om(d_o_mid.span(), DType::BF16, {c.D, c.Hq, c.T});
                Tensor t_lm(d_l_mid.span(), DType::FP32, {c.Hq, c.T});
                attention_lse_merge_packed(t_rd, c.dcp, t_om, exec, nullptr, &t_lm);

                // Stage 2 pack (peers=1) on rank (p, r_d)
                Tensor t_sp(d_send_p.span(), DType::U8,
                            {static_cast<std::int32_t>(layout_1.peer_stride_bytes), 1});
                attention_cp_pack_o_lse(t_om, t_lm, AttentionCpSplitAxis::Tokens, 1, t_sp, exec);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                d2h(h_recv_p.data() + static_cast<std::size_t>(p) * layout_1.peer_stride_bytes,
                    d_send_p.data(), layout_1.peer_stride_bytes);
            }

            // Stage 2 merge over pcp_group with fused gate!
            h2d(d_recv_p.data(), h_recv_p.data(), d_recv_p.size());
            Tensor t_rp(d_recv_p.span(), DType::U8,
                        {static_cast<std::int32_t>(layout_1.peer_stride_bytes), c.pcp});
            Tensor t_out_2s(d_out_2s.span(), DType::BF16, {c.D, c.Hq, c.T});
            Tensor t_lse_2s(d_lse_2s.span(), DType::FP32, {c.Hq, c.T});
            attention_lse_merge_packed(t_rp, c.pcp, t_out_2s, exec, &t_gate, &t_lse_2s);

            // Flat kv_cp reference via attention_lse_merge + FP64 reference
            std::vector<std::uint16_t> h_flat_o(loc_rows * c.D * kv_cp);
            std::vector<float> h_flat_l(loc_rows * kv_cp);
            for (std::int32_t idx = 0; idx < kv_cp; ++idx) {
                for (std::int32_t t = 0; t < c.T; ++t) {
                    for (std::int32_t h = 0; h < c.Hq; ++h) {
                        const std::size_t loc_row = static_cast<std::size_t>(t) * c.Hq + h;
                        const std::size_t src_row =
                            static_cast<std::size_t>(t) * Hq_dcp +
                            static_cast<std::size_t>(r_d) * c.Hq + h;
                        h_flat_l[static_cast<std::size_t>(idx) * loc_rows + loc_row] =
                            l_pd[static_cast<std::size_t>(idx)][src_row];
                        std::copy_n(
                            o_pd[static_cast<std::size_t>(idx)].begin() + src_row * c.D, c.D,
                            h_flat_o.begin() +
                                (static_cast<std::size_t>(idx) * loc_rows + loc_row) * c.D);
                    }
                }
            }

            DeviceBuffer d_fo(ctx.device_id(), h_flat_o.size() * 2U);
            DeviceBuffer d_fl(ctx.device_id(), h_flat_l.size() * 4U);
            DeviceBuffer d_out_flat(ctx.device_id(), loc_rows * c.D * 2U);
            DeviceBuffer d_lse_flat(ctx.device_id(), loc_rows * 4U);
            h2d(d_fo.data(), h_flat_o.data(), d_fo.size());
            h2d(d_fl.data(), h_flat_l.data(), d_fl.size());
            Tensor t_fo(d_fo.span(), DType::BF16, {c.D, c.Hq, c.T, kv_cp});
            Tensor t_fl(d_fl.span(), DType::FP32, {c.Hq, c.T, kv_cp});
            Tensor t_out_f(d_out_flat.span(), DType::BF16, {c.D, c.Hq, c.T});
            Tensor t_lse_f(d_lse_flat.span(), DType::FP32, {c.Hq, c.T});
            attention_lse_merge(t_fo, t_fl, t_out_f, exec, &t_gate, &t_lse_f);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            std::vector<std::uint16_t> h_out_2s(loc_rows * c.D);
            std::vector<float> h_lse_2s(loc_rows);
            std::vector<std::uint16_t> h_out_f(loc_rows * c.D);
            std::vector<float> h_lse_f(loc_rows);
            d2h(h_out_2s.data(), d_out_2s.data(), d_out_2s.size());
            d2h(h_lse_2s.data(), d_lse_2s.data(), d_lse_2s.size());
            d2h(h_out_f.data(), d_out_flat.data(), d_out_flat.size());
            d2h(h_lse_f.data(), d_lse_flat.data(), d_lse_flat.size());

            // 2-stage quantizes intermediate o_mid to BF16 -> allow small BF16 rounding tolerance.
            verify_packed_output_vs_ref(h_flat_o, h_flat_l, h_gate, h_out_2s, h_lse_2s, c.D, c.Hq,
                                        c.T, kv_cp, true, true, 0.035, 0.025);
            for (std::size_t i = 0; i < h_out_2s.size(); ++i) {
                const double v2 = bf16_bits_to_float(h_out_2s[i]);
                const double vf = bf16_bits_to_float(h_out_f[i]);
                CHECK(std::abs(v2 - vf) <= std::max(0.035, 0.025 * std::abs(vf)));
            }
            for (std::size_t i = 0; i < h_lse_2s.size(); ++i) {
                if (std::isinf(h_lse_f[i])) {
                    CHECK((std::isinf(h_lse_2s[i]) && h_lse_2s[i] < 0.0F));
                } else {
                    CHECK(double(h_lse_2s[i]) == doctest::Approx(double(h_lse_f[i])).epsilon(1e-4).scale(1.0));
                }
            }
        }
    }
}

TEST_CASE("attention_cp_pack_o_lse & attention_lse_merge_packed: validation errors") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();
    ExecutionView bad_exec{};

    const std::int32_t D = 64, Hq = 4, T = 4, P = 2;
    const auto layout_h = plan_attention_cp_packed_layout(D, Hq / P, T, P);
    const auto layout_t = plan_attention_cp_packed_layout(D, Hq, T / P, P);

    DeviceBuffer d_o(ctx.device_id(), std::size_t(D) * Hq * T * 2U);
    DeviceBuffer d_l(ctx.device_id(), std::size_t(Hq) * T * 4U);
    DeviceBuffer d_pack_h(ctx.device_id(), layout_h.total_bytes + 32U);
    DeviceBuffer d_out(ctx.device_id(), std::size_t(D) * (Hq / P) * T * 2U);
    DeviceBuffer d_lse_out(ctx.device_id(), std::size_t(Hq / P) * T * 4U);
    std::vector<std::byte> host_buf(layout_h.total_bytes, std::byte{0});

    Tensor t_o(d_o.span(), DType::BF16, {D, Hq, T});
    Tensor t_l(d_l.span(), DType::FP32, {Hq, T});
    Tensor t_pack_h(d_pack_h.span().subspan(0, layout_h.total_bytes), DType::U8,
                    {static_cast<std::int32_t>(layout_h.total_bytes)});
    Tensor t_out(d_out.span(), DType::BF16, {D, Hq / P, T});
    Tensor t_lse_out(d_lse_out.span(), DType::FP32, {Hq / P, T});

    // Pack validation errors
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, P, t_pack_h, bad_exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, 0, t_pack_h, exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, static_cast<AttentionCpSplitAxis>(99), P, t_pack_h, exec),
                    std::invalid_argument);

    // Wrong dtypes
    Tensor t_o_fp32(d_o.span().subspan(0, std::size_t(D / 2) * Hq * T * 4U), DType::FP32, {D / 2, Hq, T});
    Tensor t_l_bf16(d_l.span().subspan(0, std::size_t(Hq) * T * 2U), DType::BF16, {Hq, T});
    Tensor t_pack_bf16(d_pack_h.span().subspan(0, layout_h.total_bytes), DType::BF16,
                       {static_cast<std::int32_t>(layout_h.total_bytes / 2U)});
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o_fp32, t_l, AttentionCpSplitAxis::Heads, P, t_pack_h, exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l_bf16, AttentionCpSplitAxis::Heads, P, t_pack_h, exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, P, t_pack_bf16, exec),
                    std::invalid_argument);

    // Host memory rejected
    Tensor t_pack_host(MemorySpan{host_buf.data(), host_buf.size(), MemoryKind::Cpu, -1}, DType::U8,
                       {static_cast<std::int32_t>(layout_h.total_bytes)});
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, P, t_pack_host, exec),
                    std::invalid_argument);

    // Non-contiguous rejected
    Tensor t_o_noncontig = t_o.slice(1, 0, Hq - 1);
    Tensor t_l_sub(d_l.span().subspan(0, std::size_t(Hq - 1) * T * 4U), DType::FP32, {Hq - 1, T});
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o_noncontig, t_l_sub, AttentionCpSplitAxis::Heads, 1, t_pack_h, exec),
                    std::invalid_argument);
    Tensor t_pack_noncontig =
        Tensor(d_pack_h.span(), DType::U8, {static_cast<std::int32_t>(layout_h.peer_stride_bytes) + 16, P})
            .slice(0, 0, static_cast<std::int32_t>(layout_h.peer_stride_bytes));
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, P, t_pack_noncontig, exec),
                    std::invalid_argument);

    // Wrong packed byte size
    Tensor t_pack_short(d_pack_h.span().subspan(0, layout_h.total_bytes - 16U), DType::U8,
                        {static_cast<std::int32_t>(layout_h.total_bytes - 16U)});
    Tensor t_pack_long(d_pack_h.span().subspan(0, layout_h.total_bytes + 16U), DType::U8,
                       {static_cast<std::int32_t>(layout_h.total_bytes + 16U)});
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, P, t_pack_short, exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, P, t_pack_long, exec),
                    std::invalid_argument);

    // Unaligned packed_send (< 4B aligned)
    Tensor t_pack_unaligned(d_pack_h.span().subspan(1, layout_h.total_bytes), DType::U8,
                            {static_cast<std::int32_t>(layout_h.total_bytes)});
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, P, t_pack_unaligned, exec),
                    std::invalid_argument);

    // Shape mismatches (not divisible by peers, mismatched LSE, 4D for Tokens)
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Heads, 3, t_pack_h, exec),
                    std::invalid_argument);
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l, AttentionCpSplitAxis::Tokens, 3, t_pack_h, exec),
                    std::invalid_argument);
    Tensor t_o_4d(d_o.span(), DType::BF16, {D, Hq, 2, 2});
    Tensor t_pack_t(d_pack_h.span().subspan(0, layout_t.total_bytes), DType::U8,
                    {static_cast<std::int32_t>(layout_t.total_bytes)});
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o_4d, t_l, AttentionCpSplitAxis::Tokens, P, t_pack_t, exec),
                    std::invalid_argument);
    Tensor t_l_bad(d_l.span().subspan(0, std::size_t(Hq / 2) * T * 4U), DType::FP32, {Hq / 2, T});
    CHECK_THROWS_AS(attention_cp_pack_o_lse(t_o, t_l_bad, AttentionCpSplitAxis::Heads, P, t_pack_h, exec),
                    std::invalid_argument);

    // Merge validation errors
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_h, P, t_out, bad_exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_h, 0, t_out, exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_bf16, P, t_out, exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_host, P, t_out, exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_short, P, t_out, exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_long, P, t_out, exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_noncontig, P, t_out, exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_unaligned, P, t_out, exec), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_h, P, t_o, exec), std::invalid_argument); // wrong out Hq
    // Bad output_gate & bad lse_out
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_h, P, t_out, exec, &t_o), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_h, P, t_out, exec, &t_lse_out), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_h, P, t_out, exec, nullptr, &t_l), std::invalid_argument);
    CHECK_THROWS_AS(attention_lse_merge_packed(t_pack_h, P, t_out, exec, nullptr, &t_out), std::invalid_argument);
}

TEST_CASE("attention_lse_merge: non-multiple-of-256 tail warp-shuffle safety (D=192, R=32)") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();
    for (const std::int32_t D : {192, 48}) {
        const std::int32_t Hq = 4, T = 3, R = 32;
        const std::size_t rows = static_cast<std::size_t>(Hq) * T;
        std::vector<std::uint16_t> h_o(static_cast<std::size_t>(R) * rows * D);
        std::vector<float> h_l(static_cast<std::size_t>(R) * rows);
        std::vector<std::uint16_t> h_g(rows * D);
        std::uint64_t seq = 777U + static_cast<std::uint64_t>(D);
        for (auto& x : h_o) { x = float_to_bf16_bits_rn(uniform_f32(seq++, 19U, -1.0F, 1.0F)); }
        for (auto& x : h_l) { x = uniform_f32(seq++, 23U, -3.0F, 3.0F); }
        for (auto& x : h_g) { x = float_to_bf16_bits_rn(uniform_f32(seq++, 29U, -1.0F, 1.0F)); }

        DeviceBuffer d_o(ctx.device_id(), h_o.size() * 2U);
        DeviceBuffer d_l(ctx.device_id(), h_l.size() * 4U);
        DeviceBuffer d_g(ctx.device_id(), h_g.size() * 2U);
        DeviceBuffer d_out(ctx.device_id(), rows * D * 2U);
        DeviceBuffer d_lse_out(ctx.device_id(), rows * 4U);
        h2d(d_o.data(), h_o.data(), d_o.size());
        h2d(d_l.data(), h_l.data(), d_l.size());
        h2d(d_g.data(), h_g.data(), d_g.size());

        Tensor t_o(d_o.span(), DType::BF16, {D, Hq, T, R});
        Tensor t_l(d_l.span(), DType::FP32, {Hq, T, R});
        Tensor t_g(d_g.span(), DType::BF16, {D, Hq, T});
        Tensor t_out(d_out.span(), DType::BF16, {D, Hq, T});
        Tensor t_lse_out(d_lse_out.span(), DType::FP32, {Hq, T});

        attention_lse_merge(t_o, t_l, t_out, exec, &t_g, &t_lse_out);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> got_o(rows * D);
        std::vector<float> got_l(rows);
        d2h(got_o.data(), d_out.data(), d_out.size());
        d2h(got_l.data(), d_lse_out.data(), d_lse_out.size());
        verify_packed_output_vs_ref(h_o, h_l, h_g, got_o, got_l, D, Hq, T, R, true, true, 0.02, 0.015);
    }
}
