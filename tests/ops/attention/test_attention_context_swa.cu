#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "common/testing/attention/reference.h"
#include "common/testing/prng.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

struct OwnedTensor {
    DeviceBuffer buf;
    Tensor tensor;
};

OwnedTensor upload_bf16(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                        const std::vector<std::uint16_t>& h) {
    DeviceBuffer buf(dev.device_id(), h.size() * sizeof(std::uint16_t));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::uint16_t));
    Tensor t(buf.span(), DType::BF16, shape);
    return {std::move(buf), t};
}

OwnedTensor upload_i32(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                       const std::vector<std::int32_t>& h) {
    DeviceBuffer buf(dev.device_id(), h.size() * sizeof(std::int32_t));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::int32_t));
    Tensor t(buf.span(), DType::I32, shape);
    return {std::move(buf), t};
}

OwnedTensor upload_i64(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                       const std::vector<std::int64_t>& h) {
    DeviceBuffer buf(dev.device_id(), h.size() * sizeof(std::int64_t));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::int64_t));
    Tensor t(buf.span(), DType::I64, shape);
    return {std::move(buf), t};
}

void d2h_sync(void* dst, const void* src, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

void check_columns(const std::vector<std::uint16_t>& got, const DeviceBuffer& lse,
                   AttentionHeadGeometry g, int width, const std::vector<int>& valid) {
    std::vector<float> logs(lse.size() / sizeof(float));
    if (!logs.empty()) { d2h_sync(logs.data(), lse.data(), lse.size()); }
    for (std::size_t b = 0; b < valid.size(); ++b) {
        const auto row = b * width * g.query_heads;
        const auto end = row + valid[b] * g.query_heads;
        const auto stop = row + width * g.query_heads;
        CHECK(std::all_of(got.begin() + row * g.head_dim, got.begin() + end * g.head_dim,
                          [](auto x) { return std::isfinite(bf16_bits_to_float(x)); }));
        CHECK(std::all_of(got.begin() + end * g.head_dim, got.begin() + stop * g.head_dim,
                          [](auto x) { return x == 0; }));
        if (!logs.empty()) {
            CHECK(std::all_of(logs.begin() + row, logs.begin() + end,
                              [](float x) { return std::isfinite(x); }));
            CHECK(std::all_of(logs.begin() + end, logs.begin() + stop,
                              [](float x) { return x == -INFINITY; }));
        }
    }
}

void run_cyclic_swa_case(const DeviceContext& dev, AttentionHeadGeometry g, std::uint32_t window,
                         std::uint32_t cap, CyclicWindowMode mode, bool v_is_f16,
                         std::int32_t T, const std::vector<std::int32_t>& ctx_lens,
                         const std::vector<std::int32_t>& valids, bool with_lse,
                         std::uint64_t seed) {
    const auto exec = dev.compute_view();
    const std::int32_t B = static_cast<std::int32_t>(ctx_lens.size());
    const std::uint32_t padded_cap = ((cap + 7U) / 8U) * 8U;
    const std::size_t q_el  = static_cast<std::size_t>(g.head_dim) * g.query_heads * T * B;
    const std::size_t kv_el = static_cast<std::size_t>(g.head_dim) * g.kv_heads * T * B;

    std::vector<std::uint16_t> hq(q_el), hqk(kv_el), hqv(kv_el);
    for (std::size_t i = 0; i < q_el; ++i)
        hq[i] = float_to_bf16_bits_rn(uniform_f32(i, seed, -0.7F, 0.7F));
    for (std::size_t i = 0; i < kv_el; ++i) {
        hqk[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 1, -0.7F, 0.7F));
        hqv[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 2, -0.7F, 0.7F));
    }

    const std::size_t field_elems =
        static_cast<std::size_t>(g.head_dim) * padded_cap * g.kv_heads;
    const std::size_t field_bytes = ((field_elems * 2 + 255U) / 256U) * 256U;
    const std::size_t img_bytes   = field_bytes * 4;
    std::vector<std::uint8_t> h_arena(static_cast<std::size_t>(B) * img_bytes, test_poison::kU8AllOnes);
    std::vector<std::int64_t> h_src_offs(static_cast<std::size_t>(B));
    std::vector<std::vector<std::uint16_t>> h_rk(static_cast<std::size_t>(B)),
        h_rv(static_cast<std::size_t>(B));

    const std::uint32_t layer_idx = 1;
    const std::size_t k_off_base  = 0;
    const std::size_t v_off_base  = field_bytes * 2;
    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t slot_idx = B - 1 - b;
        h_src_offs[static_cast<std::size_t>(b)] = static_cast<std::int64_t>(slot_idx) * img_bytes;
        h_rk[static_cast<std::size_t>(b)].resize(field_elems);
        h_rv[static_cast<std::size_t>(b)].resize(field_elems);
        for (int t = valids[b]; t < T; ++t) {
            const auto off = (b * T + t) * g.kv_heads * g.head_dim;
            std::fill_n(hqk.begin() + off, g.kv_heads * g.head_dim, test_poison::kBf16QuietNaN);
            std::fill_n(hqv.begin() + off, g.kv_heads * g.head_dim, test_poison::kBf16QuietNaN);
        }
        for (std::size_t i = 0; i < field_elems; ++i) {
            const auto slot = (i / g.head_dim) % padded_cap;
            if (!valids[b] || slot >= cap || slot >= static_cast<unsigned>(ctx_lens[b])) {
                h_rk[b][i] = h_rv[b][i] = test_poison::kBf16QuietNaN;
                continue;
            }
            h_rk[static_cast<std::size_t>(b)][i] = float_to_bf16_bits_rn(
                uniform_f32(i, seed + 10 + static_cast<std::uint64_t>(b), -0.7F, 0.7F));
            const float vf = uniform_f32(i, seed + 100 + static_cast<std::uint64_t>(b), -0.7F, 0.7F);
            h_rv[static_cast<std::size_t>(b)][i] =
                v_is_f16 ? float_to_fp16_bits_rn(vf) : float_to_bf16_bits_rn(vf);
        }
        const std::size_t rec = static_cast<std::size_t>(h_src_offs[static_cast<std::size_t>(b)]);
        std::memcpy(h_arena.data() + rec + k_off_base + layer_idx * field_bytes,
                    h_rk[static_cast<std::size_t>(b)].data(), field_elems * 2);
        std::memcpy(h_arena.data() + rec + v_off_base + layer_idx * field_bytes,
                    h_rv[static_cast<std::size_t>(b)].data(), field_elems * 2);
    }

    DeviceBuffer d_arena(dev.device_id(), h_arena.size());
    h2d_sync(d_arena.data(), h_arena.data(), h_arena.size());
    for (int b = 0; b < B; ++b) {
        if (!valids[b]) { h_src_offs[b] = -1; }
    }
    auto d_src_offs = upload_i64(dev, {B}, h_src_offs);

    CyclicKvRingView ring{
        .state = StateImageBatchView{
            .arena_base  = d_arena.span(),
            .src_offsets = d_src_offs.tensor,
            .dst_offsets = d_src_offs.tensor,
            .image_bytes = img_bytes,
            .num_seqs    = B,
        },
        .k_field = StateFieldSlice{
            .offset_bytes       = k_off_base,
            .layer_stride_bytes = field_bytes,
            .per_layer_bytes    = field_elems * 2,
            .dtype              = DType::BF16,
            .layers             = 2,
        },
        .v_field = StateFieldSlice{
            .offset_bytes       = v_off_base,
            .layer_stride_bytes = field_bytes,
            .per_layer_bytes    = field_elems * 2,
            .dtype              = v_is_f16 ? DType::FP16 : DType::BF16,
            .layers             = 2,
        },
        .layer_idx       = layer_idx,
        .capacity        = cap,
        .padded_capacity = padded_cap,
    };

    auto dq   = upload_bf16(dev, {g.head_dim, g.query_heads, T, B}, hq);
    auto dqk  = upload_bf16(dev, {g.head_dim, g.kv_heads, T, B}, hqk);
    auto dqv  = upload_bf16(dev, {g.head_dim, g.kv_heads, T, B}, hqv);
    auto dval = upload_i32(dev, {B}, valids);
    CanaryDeviceBuffer out_canary(dev.device_id(), q_el * 2);
    Tensor dout(out_canary.span(), DType::BF16, {g.head_dim, g.query_heads, T, B});

    std::vector<std::int32_t> hpos(static_cast<std::size_t>(T) * B, 0);
    for (std::int32_t b = 0; b < B; ++b) {
        for (std::int32_t t = 0; t < T; ++t) {
            hpos[static_cast<std::size_t>(b) * T + t] = ctx_lens[static_cast<std::size_t>(b)] + t;
        }
    }
    auto d_anchor_buf = (mode == CyclicWindowMode::BlockWide)
                            ? upload_i32(dev, {B}, ctx_lens)
                            : upload_i32(dev, {T, B}, hpos);
    const auto anchor = (mode == CyclicWindowMode::BlockWide)
                            ? CyclicWindowAnchor::from_context_lengths(d_anchor_buf.tensor)
                            : CyclicWindowAnchor::from_positions(d_anchor_buf.tensor);

    const std::size_t ws_bytes = cyclic_sliding_window_attention_workspace_capacity_bytes(
        g, window, mode, B, T, T, dev.multiprocessor_count());
    DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena ws(ws_buf.span());

    AttentionMathOptions opts{};
    DeviceBuffer dlse_buf;
    Tensor dlse;
    if (with_lse) {
        dlse_buf =
            DeviceBuffer(dev.device_id(), static_cast<std::size_t>(g.query_heads) * T * B * sizeof(float));
        dlse = Tensor(dlse_buf.span(), DType::FP32, {g.query_heads, T, B});
        opts.lse_out = &dlse;
    }

    test_poison::poison_bf16_qnan(out_canary.span(), cuda_stream_of(exec));
    test_poison::poison_f32_qnan(dlse_buf, cuda_stream_of(exec));
    test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
    cyclic_sliding_window_attention(dq.tensor, dqk.tensor, dqv.tensor, anchor, dval.tensor, g,
                                    window, mode, ring, ws, dout, exec, opts);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CHECK(out_canary.verify_guards());

    std::vector<std::uint16_t> got(q_el);
    d2h_sync(got.data(), dout.data, q_el * 2);
    check_columns(got, dlse_buf, g, T, valids);

    const std::size_t q_per_b  = static_cast<std::size_t>(g.head_dim) * g.query_heads * T;
    const std::size_t kv_per_b = static_cast<std::size_t>(g.head_dim) * g.kv_heads * T;
    for (std::int32_t b = 0; b < B; ++b) {
        std::vector<double> ref_out, ref_lse;
        const std::span<const std::int32_t> pos_span(hpos.data() + static_cast<std::size_t>(b) * T,
                                                     static_cast<std::size_t>(T));
        reference_cyclic_swa_sequence_f64(
            std::span<const std::uint16_t>(hq.data() + b * q_per_b, q_per_b),
            std::span<const std::uint16_t>(hqk.data() + b * kv_per_b, kv_per_b),
            std::span<const std::uint16_t>(hqv.data() + b * kv_per_b, kv_per_b), T,
            valids[static_cast<std::size_t>(b)], pos_span, ctx_lens[static_cast<std::size_t>(b)],
            window, mode, h_rk[static_cast<std::size_t>(b)], h_rv[static_cast<std::size_t>(b)],
            v_is_f16, cap, padded_cap, g, {}, ref_out, with_lse ? &ref_lse : nullptr);

        std::vector<std::uint16_t> got_b(got.begin() + static_cast<std::ptrdiff_t>(b * q_per_b),
                                         got.begin() + static_cast<std::ptrdiff_t>((b + 1) * q_per_b));
        const auto err = compare_bf16_vs_f64(got_b, ref_out);
        CHECK(err.max_abs < 8e-3);
        CHECK(err.rel_l2 < 4e-3);

    }
}

} // namespace

TEST_CASE("cyclic_sliding_window_attention matches FP64 across Symmetric, Causal, BlockWide, wrap-around, and Tier 2") {
    DeviceContext dev(0);
    for (auto mode : {CyclicWindowMode::Symmetric, CyclicWindowMode::Causal, CyclicWindowMode::BlockWide}) {
        run_cyclic_swa_case(dev, {128, 16, 4}, 129, 129, mode, false, 4,
                            {0, 0, 65, 131}, {0, 1, 3, 4}, true, 200);
    }
    run_cyclic_swa_case(dev, {128, 32, 8}, 2048, 2048, CyclicWindowMode::Symmetric, true, 8,
                        {0, 65, 2048, 3500}, {4, 8, 0, 5}, true, 201);
    run_cyclic_swa_case(dev, {128, 16, 4}, 2048, 2048, CyclicWindowMode::Symmetric, false, 4,
                        {1200, 4100}, {4, 2}, false, 202);
    run_cyclic_swa_case(dev, {128, 16, 2}, 2048, 2048, CyclicWindowMode::Causal, true, 8,
                        {50, 2050, 5000}, {8, 6, 0}, true, 203);
    run_cyclic_swa_case(dev, {128, 24, 8}, 1024, 1024, CyclicWindowMode::BlockWide, true, 8,
                        {0, 512, 1024, 3000}, {3, 8, 8, 0}, true, 204);
    run_cyclic_swa_case(dev, {128, 16, 2}, 128, 128, CyclicWindowMode::Causal, true, 16,
                        {128, 257, 0}, {16, 7, 0}, true, 207);
    run_cyclic_swa_case(dev, {128, 24, 8}, 128, 128, CyclicWindowMode::BlockWide, true, 16,
                        {131, 0, 64}, {16, 0, 13}, true, 208);
    // Partial group and a complete inactive tile after a full ring page.
    run_cyclic_swa_case(dev, {256, 16, 2}, 129, 129, CyclicWindowMode::Symmetric, false, 19,
                        {128, 129}, {3, 0}, true, 206);
    run_cyclic_swa_case(dev, {64, 8, 2}, 300, 300, CyclicWindowMode::Symmetric, true, 4,
                        {10, 450}, {4, 3}, true, 205);
}

TEST_CASE("context_query_attention matches FP64 with 4B PageOffset256 and single-graph context invariance") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    const AttentionHeadGeometry g{128, 24, 8};
    const std::int32_t B             = 4;
    const std::int32_t T             = 8;
    const std::uint32_t block_tokens = 64;
    const std::uint32_t max_pages    = 160;

    const std::size_t q_el  = static_cast<std::size_t>(g.head_dim) * g.query_heads * T * B;
    const std::size_t kv_el = static_cast<std::size_t>(g.head_dim) * g.kv_heads * T * B;
    std::vector<std::uint16_t> hq(q_el), hqk(kv_el), hqv(kv_el);
    for (std::size_t i = 0; i < q_el; ++i)
        hq[i] = float_to_bf16_bits_rn(uniform_f32(i, 301, -0.6F, 0.6F));
    for (std::size_t i = 0; i < kv_el; ++i) {
        hqk[i] = float_to_bf16_bits_rn(uniform_f32(i, 302, -0.6F, 0.6F));
        hqv[i] = float_to_bf16_bits_rn(uniform_f32(i, 303, -0.6F, 0.6F));
    }

    const std::size_t plane_elems = static_cast<std::size_t>(g.kv_heads) * block_tokens * g.head_dim;
    const std::size_t plane_bytes = ((plane_elems * 2 + 255U) / 256U) * 256U;
    const std::size_t page_bytes  = plane_bytes * 2;
    const std::uint32_t total_phys_pages = static_cast<std::uint32_t>(B) * max_pages;

    std::vector<std::uint8_t> h_arena(static_cast<std::size_t>(total_phys_pages) * page_bytes, test_poison::kU8AllOnes);
    std::vector<std::int32_t> h_pt(static_cast<std::size_t>(B) * max_pages, 0);
    std::vector<std::vector<std::uint16_t>> logical_k(B), logical_v(B);

    const std::int32_t max_test_len = 4096;
    for (std::int32_t b = 0; b < B; ++b) {
        logical_k[b].resize(static_cast<std::size_t>(max_test_len) * g.kv_heads * g.head_dim);
        logical_v[b].resize(static_cast<std::size_t>(max_test_len) * g.kv_heads * g.head_dim);
        for (std::uint32_t lp = 0; lp < max_pages; ++lp) {
            // 131 is coprime to 640 (total_phys_pages = 4 * 160), so unique bijective permutation!
            const std::uint32_t unique_phys =
                ((static_cast<std::uint32_t>(b) * max_pages + lp) * 131U + 17U) % total_phys_pages;
            const std::uint64_t byte_off = static_cast<std::uint64_t>(unique_phys) * page_bytes;
            h_pt[static_cast<std::size_t>(b) * max_pages + lp] =
                static_cast<std::int32_t>(byte_off >> 8);
            if (lp * block_tokens < static_cast<std::uint32_t>(max_test_len)) {
                auto* k_dst = reinterpret_cast<std::uint16_t*>(h_arena.data() + byte_off);
                auto* v_dst = reinterpret_cast<std::uint16_t*>(h_arena.data() + byte_off + plane_bytes);
                for (std::uint32_t h = 0; h < static_cast<std::uint32_t>(g.kv_heads); ++h) {
                    for (std::uint32_t t = 0; t < block_tokens; ++t) {
                        const std::uint32_t pos = lp * block_tokens + t;
                        if (pos >= static_cast<std::uint32_t>(max_test_len)) { continue; }
                        for (int d = 0; d < g.head_dim; ++d) {
                            const std::uint64_t id =
                                (static_cast<std::uint64_t>(b) * max_test_len + pos) *
                                    static_cast<std::uint64_t>(g.kv_heads * g.head_dim) +
                                static_cast<std::uint64_t>(h * g.head_dim + d);
                            const std::uint16_t kb =
                                float_to_bf16_bits_rn(uniform_f32(id, 401, -0.5F, 0.5F));
                            const std::uint16_t vb =
                                float_to_fp16_bits_rn(uniform_f32(id, 402, -0.5F, 0.5F));
                            k_dst[(h * block_tokens + t) * g.head_dim + d] = kb;
                            v_dst[(h * block_tokens + t) * g.head_dim + d] = vb;
                            logical_k[b][(static_cast<std::size_t>(pos) * g.kv_heads + h) * g.head_dim + d] = kb;
                            logical_v[b][(static_cast<std::size_t>(pos) * g.kv_heads + h) * g.head_dim + d] = vb;
                        }
                    }
                }
            }
        }
    }

    DeviceBuffer d_arena(dev.device_id(), h_arena.size());
    h2d_sync(d_arena.data(), h_arena.data(), h_arena.size());
    auto d_pt = upload_i32(dev, {static_cast<std::int32_t>(max_pages), B}, h_pt);

    PagedKvTrackView track{};
    track.arena_base        = d_arena.span();
    track.page_table        = d_pt.tensor;
    track.residency         = context::TrackResidency::DeviceResident;
    track.block_tokens      = block_tokens;
    track.max_pages_per_seq = max_pages;
    track.record_bytes      = page_bytes;
    track.num_planes        = 2;
    track.planes[0]         = {0, plane_bytes, DType::BF16, context::KvQuantFormat::None,
                               static_cast<std::uint32_t>(g.head_dim),
                               static_cast<std::uint32_t>(g.kv_heads), 1, 1};
    track.planes[1]         = {plane_bytes, plane_bytes, DType::FP16, context::KvQuantFormat::None,
                               static_cast<std::uint32_t>(g.head_dim),
                               static_cast<std::uint32_t>(g.kv_heads), 1, 1};

    auto dq    = upload_bf16(dev, {g.head_dim, g.query_heads, T, B}, hq);
    auto dqk   = upload_bf16(dev, {g.head_dim, g.kv_heads, T, B}, hqk);
    auto dqv   = upload_bf16(dev, {g.head_dim, g.kv_heads, T, B}, hqv);
    auto dtbl  = upload_i32(dev, {B}, {0, 1, 2, 3});
    auto dlens = upload_i32(dev, {B}, {0, 32, 128, 512});
    auto dval  = upload_i32(dev, {B}, {4, 8, 0, 6});
    CanaryDeviceBuffer out_canary(dev.device_id(), q_el * 2);
    Tensor dout(out_canary.span(), DType::BF16, {g.head_dim, g.query_heads, T, B});

    const std::size_t ws_bytes = context_query_attention_workspace_capacity_bytes(
        g, B, T, T, dev.multiprocessor_count());
    DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena ws(ws_buf.span());

    DeviceBuffer logs(dev.device_id(), B * T * g.query_heads * sizeof(float));
    Tensor lse(logs.span(), DType::FP32, {g.query_heads, T, B});
    AttentionMathOptions opts{};
    opts.lse_out = &lse;

    // Capture ONE single CUDA Graph -- replay across wildly varying context lengths (0 -> 4096)
    // with ZERO graph patching and ZERO recapture!
    DecodeGraphDefinition def;
    def.capture(cuda_stream_of(exec), [&] {
        context_query_attention(dq.tensor, dqk.tensor, dqv.tensor, dlens.tensor, dval.tensor,
                                dtbl.tensor, g, track, 0, ws, dout, exec, opts, false);
    });
    DecodeGraphExecutable graph_exec;
    graph_exec.instantiate(def);

    const std::vector<std::vector<std::int32_t>> len_steps = {
        {0, 32, 128, 512},
        {64, 1024, 2048, 4096},
        {4096, 17, 0, 3072},
    };
    const std::vector<std::vector<std::int32_t>> val_steps = {
        {4, 8, 0, 6},
        {8, 8, 5, 8},
        {8, 3, 2, 0},
    };

    const std::size_t q_per_b  = static_cast<std::size_t>(g.head_dim) * g.query_heads * T;
    const std::size_t kv_per_b = static_cast<std::size_t>(g.head_dim) * g.kv_heads * T;
    for (std::size_t step = 0; step < len_steps.size(); ++step) {
        h2d_sync(dlens.tensor.data, len_steps[step].data(), B * sizeof(std::int32_t));
        h2d_sync(dval.tensor.data, val_steps[step].data(), B * sizeof(std::int32_t));
        const auto stream = cuda_stream_of(exec);
        h2d_sync(dqk.tensor.data, hqk.data(), kv_el * 2);
        h2d_sync(dqv.tensor.data, hqv.data(), kv_el * 2);
        for (int b = 0; b < B; ++b) {
            const auto live = val_steps[step][b] * g.kv_heads * g.head_dim;
            for (auto* base : {dqk.buf.data(), dqv.buf.data()}) {
                test_poison::poison_bf16_qnan(base + (b * kv_per_b + live) * 2,
                                              (kv_per_b - live) * 2, stream);
            }
        }
        test_poison::poison_bf16_qnan(out_canary.span(), stream);
        test_poison::poison_f32_qnan(logs, stream);
        test_poison::poison_u8_ff(ws_buf, stream);
        auto pages = h_pt;
        h2d_sync(d_arena.data(), h_arena.data(), h_arena.size());
        for (int b = 0; b < B; ++b) {
            const unsigned length = val_steps[step][b] ? len_steps[step][b] : 0;
            const auto page = b * max_pages + length / block_tokens;
            const unsigned tail = length % block_tokens;
            if (tail) {
                auto* base = d_arena.data() + static_cast<std::size_t>(pages[page]) * 256;
                for (int h = 0; h < 2 * g.kv_heads; ++h) {
                    const auto offset = (h * block_tokens + tail) * g.head_dim * 2;
                    test_poison::poison_bf16_qnan(base + offset, (block_tokens - tail) * g.head_dim * 2, stream);
                }
            }
            std::fill(pages.begin() + page + (tail != 0), pages.begin() + (b + 1) * max_pages, -1);
        }
        h2d_sync(d_pt.tensor.data, pages.data(), d_pt.buf.size());
        graph_exec.launch(stream);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(out_canary.verify_guards());

        std::vector<std::uint16_t> got(q_el);
        d2h_sync(got.data(), dout.data, q_el * 2);
        check_columns(got, logs, g, T, val_steps[step]);
        for (std::int32_t b = 0; b < B; ++b) {
            std::vector<double> ref_out;
            reference_context_query_sequence_f64(
                std::span<const std::uint16_t>(hq.data() + b * q_per_b, q_per_b),
                std::span<const std::uint16_t>(hqk.data() + b * kv_per_b, kv_per_b),
                std::span<const std::uint16_t>(hqv.data() + b * kv_per_b, kv_per_b), T,
                val_steps[step][static_cast<std::size_t>(b)], logical_k[b], logical_v[b], true,
                len_steps[step][static_cast<std::size_t>(b)], g, false, {}, ref_out);
            std::vector<std::uint16_t> got_b(
                got.begin() + static_cast<std::ptrdiff_t>(b * q_per_b),
                got.begin() + static_cast<std::ptrdiff_t>((b + 1) * q_per_b));
            const auto err = compare_bf16_vs_f64(got_b, ref_out);
            CHECK(err.max_abs < 8e-3);
            CHECK(err.rel_l2 < 4e-3);
        }
    }
}

TEST_CASE("Large ContextQ and cyclic graphs redistribute skew and clear padded slots") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr AttentionHeadGeometry g{128, 4, 1};
    constexpr int L = 65536, D = g.head_dim;
    constexpr auto mode = CyclicWindowMode::BlockWide;
    constexpr int field = L * D * 2;
    constexpr int plane = 64 * D * 2;

    // Shared read-only prefix. The two halves have different logits and values,
    // so omitting one region changes both the FP64 numerator and the partition sum.
    struct Shape {
        int batch, tokens;
        bool cyclic, causal = false, fp16 = false;
    };

    const Shape shapes[] = {{192, 16, false},
                            {192, 16, true},
                            {256, 16, false},
                            {256, 16, true},
                            {513, 16, false},
                            {513, 16, true},
                            {129, 65, false, false, true},
                            {129, 80, false, true}};
    for (const auto& [B, T, cyclic, causal, fp16] : shapes) {
        CAPTURE(B);
        CAPTURE(T);
        CAPTURE(cyclic);
        std::vector<std::uint16_t> history(2 * L * D);
        std::vector<int> pages(B * (L / 64));
        for (int i = 0; i < L; ++i) {
            const int start    = cyclic ? i * D : (i / 64 * 128 + i % 64) * D;
            const int v_offset = cyclic ? L * D : 64 * D;
            std::fill_n(history.data() + start, D,
                        float_to_bf16_bits_rn(i < L / 2 ? 0.25F : -0.125F));
            const float value = i < L / 2 ? 0.5F : -0.25F;
            std::fill_n(history.data() + start + v_offset, D,
                        fp16 ? float_to_fp16_bits_rn(value) : float_to_bf16_bits_rn(value));
        }
        for (int i = 0; i < B * (L / 64); ++i) { pages[i] = (i % (L / 64)) * (2 * plane / 256); }
        DeviceBuffer arena(dev.device_id(), 2 * field);
        arena.copy_from_host(history.data(), 2 * field);
        auto offsets = upload_i64(dev, {B}, std::vector<std::int64_t>(B, 0));
        StateImageBatchView state{};
        state.arena_base  = arena.span();
        state.src_offsets = state.dst_offsets = offsets.tensor;
        state.image_bytes                     = 2 * field;
        state.num_seqs                        = B;
        CyclicKvRingView ring{
            state, {0, field, field, DType::BF16, 1}, {field, field, field, DType::BF16, 1}, 0, L,
            L};
        auto pt = upload_i32(dev, {L / 64, B}, pages);
        PagedKvTrackView track{};
        track.arena_base        = arena.span();
        track.page_table        = pt.tensor;
        track.residency         = context::TrackResidency::DeviceResident;
        track.block_tokens      = 64;
        track.max_pages_per_seq = L / 64;
        track.record_bytes      = 2 * plane;
        track.num_planes        = 2;
        track.planes[0]         = {0, plane, DType::BF16, context::KvQuantFormat::None, D, 1, 1, 1};
        track.planes[1]         = {
            plane, plane, fp16 ? DType::FP16 : DType::BF16, context::KvQuantFormat::None, D, 1,
            1,     1};
        std::vector<int> valid(B, T), lengths(B, 256), rows(B);
        for (int i = 0; i < B; ++i) { rows[i] = i; }
        auto ctx          = upload_i32(dev, {B}, lengths);
        auto val          = upload_i32(dev, {B}, valid);
        auto tbl          = upload_i32(dev, {B}, rows);
        const auto anchor = CyclicWindowAnchor::from_context_lengths(ctx.tensor);
        const int n       = B * T * g.query_heads;
        std::vector<std::uint16_t> got(n * D, float_to_bf16_bits_rn(0.25F));
        auto q = upload_bf16(dev, {D, g.query_heads, T, B}, got);
        auto k = upload_bf16(dev, {D, 1, T, B}, std::vector<std::uint16_t>(B * T * D, 0));
        auto v = upload_bf16(dev, {D, 1, T, B},
                             std::vector<std::uint16_t>(B * T * D, float_to_bf16_bits_rn(-0.5F)));
        CanaryDeviceBuffer ob(dev.device_id(), n * D * 2);
        Tensor out(ob.span(), DType::BF16, {D, g.query_heads, T, B});
        DeviceBuffer lb(dev.device_id(), n * sizeof(float));
        Tensor lse(lb.span(), DType::FP32, {g.query_heads, T, B});
        std::vector<float> logs(n);
        AttentionMathOptions opts{};
        opts.lse_out   = &lse;
        const auto sms = dev.multiprocessor_count();
        const auto bytes =
            cyclic
                ? cyclic_sliding_window_attention_workspace_capacity_bytes(g, L, mode, B, T, T, sms)
                : context_query_attention_workspace_capacity_bytes(g, B, T, T, sms);
        CanaryDeviceBuffer tmp(dev.device_id(), bytes);
        WorkspaceArena ws(tmp.span());
        DecodeGraphDefinition def;
        def.capture(cuda_stream_of(exec), [&] {
            if (cyclic) {
                cyclic_sliding_window_attention(q.tensor, k.tensor, v.tensor, anchor, val.tensor, g,
                                                L, mode, ring, ws, out, exec, opts);
            } else {
                context_query_attention(q.tensor, k.tensor, v.tensor, ctx.tensor, val.tensor,
                                        tbl.tensor, g, track, 0, ws, out, exec, opts, causal);
            }
        });
        DecodeGraphExecutable graph;
        graph.instantiate(def);
        for (int step = 0; step < 4; ++step) {
            CAPTURE(step);
            if (step == 1) {
                lengths.front() = L;
                lengths.back()  = T > 16 ? L - 13 : L;
            }
            if (step == 2) {
                std::fill(valid.begin(), valid.end(), 0);
                valid.front() = T;
                valid.back()  = 7;
            }
            if (step == 3) { std::fill(valid.begin(), valid.end(), 0); }
            ctx.buf.copy_from_host(lengths.data(), B * sizeof(int));
            val.buf.copy_from_host(valid.data(), B * sizeof(int));
            memset_sync(out.data, 0xff, got.size() * 2);
            memset_sync(lb.data(), 0xff, n * sizeof(float));
            test_poison::poison_u8_ff(tmp.span(), cuda_stream_of(exec));
            graph.launch(cuda_stream_of(exec));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d2h_sync(got.data(), out.data, got.size() * 2);
            lb.copy_to_host(logs.data(), n * sizeof(float));
            CHECK(ob.verify_guards());
            CHECK(tmp.verify_guards());
            bool padded    = true;
            double max_err = 0, max_lse = 0;
            for (int b = 0; b < B; ++b) {
                const double a = std::min(lengths[b], L / 2) * std::exp(std::sqrt(D) / 16);
                const double z = std::max(0, lengths[b] - L / 2) * std::exp(-std::sqrt(D) / 32);
                for (int r = 0; r < T * g.query_heads; ++r) {
                    const int i = b * T * g.query_heads + r;
                    if (r / g.query_heads >= valid[b]) {
                        padded &= logs[i] == -INFINITY;
                        for (int d = 0; d < D; ++d) { padded &= got[i * D + d] == 0; }
                        continue;
                    }
                    const int cols        = causal ? r / g.query_heads + 1 : valid[b];
                    const double sum      = a + z + cols;
                    const double expected = (a * 0.5 - z * 0.25 - cols * 0.5) / sum;
                    const double dl       = std::abs(logs[i] - std::log(sum));
                    max_lse               = std::isfinite(dl) ? std::max(max_lse, dl) : INFINITY;
                    for (int d = 0; d < D; ++d) {
                        const double err = std::abs(bf16_bits_to_float(got[i * D + d]) - expected);
                        max_err          = std::isfinite(err) ? std::max(max_err, err) : INFINITY;
                    }
                }
            }
            CHECK(padded);
            CHECK(max_err < 8e-3);
            CHECK(max_lse < 8e-3);
        }
    }
}
