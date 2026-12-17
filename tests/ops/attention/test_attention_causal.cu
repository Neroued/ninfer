#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/kv_cache.h"
#include "common/testing/attention/reference.h"
#include "common/testing/prng.h"
#include "common/target_hardware.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

void d2h_sync(void* dst, const void* src, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

struct OwnedPagedKv {
    DeviceBuffer arena;
    DeviceBuffer pt_buf;
    PagedKvTrackView track{};
};

std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

// Build a realistic compound L3 PagedKvTrackView (4B PageOffset256 scrambled physical pages!)
// matching Wave 1 kv_cache_append byte-for-byte across all 5 KV formats!
OwnedPagedKv make_paged_kv(const DeviceContext& dev, AttentionHeadGeometry g,
                           const AttentionKvFormat& fmt, std::int32_t num_rows,
                           std::uint32_t max_pages, std::uint32_t swa_blocks = 0,
                           std::uint32_t cp_rank = 0, std::uint32_t cp_size = 1) {
    const std::size_t rows_per_page = static_cast<std::size_t>(g.kv_heads) * fmt.block_tokens;
    auto data_row_bytes = [&](context::KvQuantFormat q, DType dt) -> std::size_t {
        switch (q) {
        case context::KvQuantFormat::None:
            return static_cast<std::size_t>(g.head_dim) * (dt == DType::FP16 ? 2U : 2U);
        case context::KvQuantFormat::Int8Group64F16: return static_cast<std::size_t>(g.head_dim);
        case context::KvQuantFormat::Fp8Group128Ue8m0: return static_cast<std::size_t>(g.head_dim);
        case context::KvQuantFormat::Nvfp4Group16Ue4m3: return static_cast<std::size_t>(g.head_dim) / 2U;
        default: return 0;
        }
    };
    auto scale_row_bytes = [&](context::KvQuantFormat q) -> std::size_t {
        switch (q) {
        case context::KvQuantFormat::Int8Group64F16: return static_cast<std::size_t>(g.head_dim / 64) * 2U;
        case context::KvQuantFormat::Fp8Group128Ue8m0: return static_cast<std::size_t>(g.head_dim / 128);
        case context::KvQuantFormat::Nvfp4Group16Ue4m3: return static_cast<std::size_t>(g.head_dim / 16);
        default: return 0;
        }
    };

    const std::size_t k_bytes  = align256(rows_per_page * data_row_bytes(fmt.k_quant, DType::BF16));
    const std::size_t v_bytes  = align256(rows_per_page * data_row_bytes(fmt.v_quant, fmt.v_unquantized_dtype));
    const bool has_sc          = fmt.k_quant != context::KvQuantFormat::None ||
                                 fmt.v_quant != context::KvQuantFormat::None;
    const std::size_t ks_bytes = has_sc ? align256(rows_per_page * scale_row_bytes(fmt.k_quant)) : 0U;
    const std::size_t vs_bytes = has_sc ? align256(rows_per_page * scale_row_bytes(fmt.v_quant)) : 0U;
    const std::size_t page_bytes = k_bytes + v_bytes + ks_bytes + vs_bytes;

    const std::uint32_t total_pages = static_cast<std::uint32_t>(num_rows) * max_pages;
    DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(total_pages) * page_bytes);
    if (has_sc) {
        test_poison::poison_u8_ff(arena, cuda_stream_of(dev.compute_view()));
    } else {
        test_poison::poison_bf16_qnan(arena, cuda_stream_of(dev.compute_view()));
    }

    // Deterministic bijective page scramble (gcd(stride, total_pages) == 1 via odd/prime step or reverse)
    std::vector<std::int32_t> h_pt(total_pages);
    for (std::uint32_t idx = 0; idx < total_pages; ++idx) {
        const std::uint32_t phys     = total_pages - 1U - idx;
        const std::uint64_t byte_off = static_cast<std::uint64_t>(phys) * page_bytes;
        h_pt[idx]                    = static_cast<std::int32_t>(byte_off >> 8);
    }
    DeviceBuffer pt_buf(dev.device_id(), h_pt.size() * sizeof(std::int32_t));
    h2d_sync(pt_buf.data(), h_pt.data(), h_pt.size() * sizeof(std::int32_t));

    PagedKvTrackView tr{};
    tr.arena_base            = arena.span();
    tr.page_table            = Tensor(pt_buf.span(), DType::I32,
                                      {static_cast<std::int32_t>(max_pages), num_rows});
    tr.residency             = context::TrackResidency::DeviceResident;
    tr.block_tokens          = fmt.block_tokens;
    tr.max_pages_per_seq     = max_pages;
    tr.sliding_window_blocks = swa_blocks;
    tr.cp_rank               = cp_rank;
    tr.cp_size               = cp_size;
    tr.record_bytes          = page_bytes;
    tr.num_planes            = has_sc ? 4U : 2U;
    tr.planes[0] = {0, k_bytes, DType::BF16, fmt.k_quant, static_cast<std::uint32_t>(g.head_dim),
                    static_cast<std::uint32_t>(g.kv_heads), 1, 1};
    tr.planes[1] = {k_bytes, v_bytes, fmt.v_unquantized_dtype, fmt.v_quant,
                    static_cast<std::uint32_t>(g.head_dim), static_cast<std::uint32_t>(g.kv_heads),
                    1, 1};
    if (has_sc) {
        tr.planes[2] = {k_bytes + v_bytes, ks_bytes, DType::U8, fmt.k_quant, 1,
                        static_cast<std::uint32_t>(g.kv_heads), 1, 1};
        tr.planes[3] = {k_bytes + v_bytes + ks_bytes, vs_bytes, DType::U8, fmt.v_quant, 1,
                        static_cast<std::uint32_t>(g.kv_heads), 1, 1};
    }
    return {std::move(arena), std::move(pt_buf), tr};
}

// Populate historical KV [0, hist_len) via Wave 1 kv_cache_append AND compute exact decoded FP64 history!
void populate_history_via_kv_append(const DeviceContext& dev, const PagedKvTrackView& track,
                                    AttentionHeadGeometry g, const AttentionKvFormat& fmt,
                                    const std::vector<std::int32_t>& hist_lens,
                                    std::vector<std::vector<double>>& decoded_k,
                                    std::vector<std::vector<double>>& decoded_v,
                                    std::uint64_t seed) {
    const auto exec      = dev.compute_view();
    const std::int32_t B = static_cast<std::int32_t>(hist_lens.size());
    std::vector<std::int32_t> cu{0}, tbl(B), pos;
    std::int32_t max_l = 0;
    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t L = hist_lens[static_cast<std::size_t>(b)];
        cu.push_back(cu.back() + L);
        tbl[static_cast<std::size_t>(b)] = b;
        max_l                            = std::max(max_l, L);
        for (std::int32_t p = 0; p < L; ++p) { pos.push_back(p); }
    }
    const std::int32_t N = cu.back();
    decoded_k.resize(B);
    decoded_v.resize(B);
    if (N == 0) { return; }

    const std::size_t row_el = static_cast<std::size_t>(g.head_dim);
    std::vector<std::uint16_t> hk(static_cast<std::size_t>(N) * g.kv_heads * row_el);
    std::vector<std::uint16_t> hv(static_cast<std::size_t>(N) * g.kv_heads * row_el);
    for (std::size_t i = 0; i < hk.size(); ++i) {
        hk[i] = float_to_bf16_bits_rn(uniform_f32(i, seed, -0.6F, 0.6F));
        hv[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 1, -0.6F, 0.6F));
    }

    KvAppendOptions aopts{fmt.hadamard_k, fmt.hadamard_v, fmt.v_unquantized_dtype == DType::FP16};
    const std::int32_t chunk_cap =
        track.sliding_window_blocks > 0U
            ? static_cast<std::int32_t>(track.sliding_window_blocks * track.block_tokens)
            : max_l;
    for (std::int32_t c0 = 0; c0 < max_l; c0 += chunk_cap) {
        std::vector<std::int32_t> c_cu{0}, c_tbl, c_pos;
        std::vector<std::uint16_t> c_hk, c_hv;
        std::int32_t c_max_l = 0;
        for (std::int32_t b = 0; b < B; ++b) {
            const std::int32_t L  = hist_lens[static_cast<std::size_t>(b)];
            const std::int32_t lo = std::min(c0, L);
            const std::int32_t hi = std::min(c0 + chunk_cap, L);
            const std::int32_t n  = hi - lo;
            if (n <= 0) { continue; }
            c_tbl.push_back(b);
            c_cu.push_back(c_cu.back() + n);
            c_max_l = std::max(c_max_l, n);
            for (std::int32_t p = lo; p < hi; ++p) { c_pos.push_back(p); }
            const std::size_t b_base = static_cast<std::size_t>(cu[static_cast<std::size_t>(b)] + lo) *
                                       g.kv_heads * row_el;
            const std::size_t b_cnt = static_cast<std::size_t>(n) * g.kv_heads * row_el;
            c_hk.insert(c_hk.end(), hk.begin() + static_cast<std::ptrdiff_t>(b_base),
                        hk.begin() + static_cast<std::ptrdiff_t>(b_base + b_cnt));
            c_hv.insert(c_hv.end(), hv.begin() + static_cast<std::ptrdiff_t>(b_base),
                        hv.begin() + static_cast<std::ptrdiff_t>(b_base + b_cnt));
        }
        const std::int32_t c_seqs = static_cast<std::int32_t>(c_tbl.size());
        const std::int32_t c_N    = c_cu.back();
        if (c_N == 0) { continue; }
        auto dk   = upload_bf16(dev, {g.head_dim, g.kv_heads, c_N}, c_hk);
        auto dv   = upload_bf16(dev, {g.head_dim, g.kv_heads, c_N}, c_hv);
        auto dcu  = upload_i32(dev, {c_seqs + 1}, c_cu);
        auto dtbl = upload_i32(dev, {c_seqs}, c_tbl);
        auto dpos = upload_i32(dev, {c_N}, c_pos);
        RaggedBatchView rb{dcu.tensor, dtbl.tensor, dpos.tensor, c_seqs, c_N, c_max_l};
        kv_cache_append(dk.tensor, dv.tensor, track, 0, rb, exec, aopts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    }

    std::vector<double> tmp;
    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t L = hist_lens[static_cast<std::size_t>(b)];
        decoded_k[b].resize(static_cast<std::size_t>(L) * g.kv_heads * row_el);
        decoded_v[b].resize(static_cast<std::size_t>(L) * g.kv_heads * row_el);
        const std::int32_t base = cu[static_cast<std::size_t>(b)];
        for (std::int32_t p = 0; p < L; ++p) {
            for (std::int32_t h = 0; h < g.kv_heads; ++h) {
                const std::size_t src =
                    (static_cast<std::size_t>(base + p) * g.kv_heads + h) * row_el;
                const std::size_t dst = (static_cast<std::size_t>(p) * g.kv_heads + h) * row_el;
                reference_kv_codec_roundtrip_f64(
                    std::span<const std::uint16_t>(hk.data() + src, row_el), fmt.k_quant,
                    DType::BF16, fmt.hadamard_k, tmp);
                std::copy(tmp.begin(), tmp.end(), decoded_k[b].begin() + static_cast<std::ptrdiff_t>(dst));
                reference_kv_codec_roundtrip_f64(
                    std::span<const std::uint16_t>(hv.data() + src, row_el), fmt.v_quant,
                    fmt.v_unquantized_dtype, fmt.hadamard_v, tmp);
                std::copy(tmp.begin(), tmp.end(), decoded_v[b].begin() + static_cast<std::ptrdiff_t>(dst));
            }
        }
    }
}

void run_causal_batched_case(const DeviceContext& dev, AttentionHeadGeometry g,
                             const AttentionKvFormat& fmt, std::int32_t W,
                             const std::vector<std::int32_t>& hist_lens,
                             const std::vector<std::int32_t>& valids, bool masked,
                             bool fused_append, std::uint32_t swa_window, std::uint32_t swa_blocks,
                             bool with_lse, std::uint64_t seed, double tol_abs, double tol_rel,
                             bool with_gate = false) {
    const auto exec      = dev.compute_view();
    const std::int32_t B = static_cast<std::int32_t>(hist_lens.size());
    std::int32_t max_end = 0;
    for (std::int32_t b = 0; b < B; ++b) {
        max_end = std::max(max_end, hist_lens[static_cast<std::size_t>(b)] + W);
    }
    const std::uint32_t max_pages =
        swa_blocks > 0U ? swa_blocks : static_cast<std::uint32_t>((max_end + fmt.block_tokens - 1) / fmt.block_tokens + 2);
    auto kv = make_paged_kv(dev, g, fmt, B, max_pages, swa_blocks);

    // Unused page-table entries are unmapped. Even an empty row must be safe.
    if (masked && !swa_blocks) {
        std::vector<std::int32_t> pages(B * max_pages);
        d2h_sync(pages.data(), kv.pt_buf.data(), kv.pt_buf.size());
        for (int b = 0; b < B; ++b) {
            const int end = hist_lens[b] + valids[b];
            const auto used = (end + fmt.block_tokens - 1) / fmt.block_tokens;
            std::fill(pages.begin() + b * max_pages + used, pages.begin() + (b + 1) * max_pages, -1);
        }
        h2d_sync(kv.pt_buf.data(), pages.data(), kv.pt_buf.size());
    }

    std::vector<std::vector<double>> dk_ref, dv_ref;
    populate_history_via_kv_append(dev, kv.track, g, fmt, hist_lens, dk_ref, dv_ref, seed);

    const std::size_t q_el  = static_cast<std::size_t>(g.head_dim) * g.query_heads * W * B;
    const std::size_t kv_el = static_cast<std::size_t>(g.head_dim) * g.kv_heads * W * B;
    std::vector<std::uint16_t> hq(q_el), hk_new(kv_el), hv_new(kv_el);
    for (std::size_t i = 0; i < q_el; ++i)
        hq[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 10, -0.5F, 0.5F));
    for (std::size_t i = 0; i < kv_el; ++i) {
        hk_new[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 11, -0.5F, 0.5F));
        hv_new[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 12, -0.5F, 0.5F));
    }

    std::vector<std::int32_t> hpos(static_cast<std::size_t>(W) * B, 0), htbl(B);
    std::vector<double> tmp;
    const std::size_t row_el = static_cast<std::size_t>(g.head_dim);
    for (std::int32_t b = 0; b < B; ++b) {
        htbl[static_cast<std::size_t>(b)] = b;
        const std::int32_t L = hist_lens[static_cast<std::size_t>(b)];
        const std::int32_t V = masked ? valids[static_cast<std::size_t>(b)] : W;
        for (std::int32_t i = 0; i < W; ++i) {
            hpos[static_cast<std::size_t>(b) * W + i] = L + i;
        }
        // Extend FP64 decoded history with the V newly appended rows
        const std::size_t new_len = static_cast<std::size_t>(L + V);
        dk_ref[b].resize(new_len * g.kv_heads * row_el);
        dv_ref[b].resize(new_len * g.kv_heads * row_el);
        for (std::int32_t i = 0; i < V; ++i) {
            for (std::int32_t h = 0; h < g.kv_heads; ++h) {
                const std::size_t src =
                    ((static_cast<std::size_t>(b) * W + i) * g.kv_heads + h) * row_el;
                const std::size_t dst = (static_cast<std::size_t>(L + i) * g.kv_heads + h) * row_el;
                reference_kv_codec_roundtrip_f64(
                    std::span<const std::uint16_t>(hk_new.data() + src, row_el), fmt.k_quant,
                    DType::BF16, fmt.hadamard_k, tmp);
                std::copy(tmp.begin(), tmp.end(), dk_ref[b].begin() + static_cast<std::ptrdiff_t>(dst));
                reference_kv_codec_roundtrip_f64(
                    std::span<const std::uint16_t>(hv_new.data() + src, row_el), fmt.v_quant,
                    fmt.v_unquantized_dtype, fmt.hadamard_v, tmp);
                std::copy(tmp.begin(), tmp.end(), dv_ref[b].begin() + static_cast<std::ptrdiff_t>(dst));
            }
        }
    }

    auto dq   = upload_bf16(dev, {g.head_dim, g.query_heads, W, B}, hq);
    auto dk   = upload_bf16(dev, {g.head_dim, g.kv_heads, W, B}, hk_new);
    auto dv   = upload_bf16(dev, {g.head_dim, g.kv_heads, W, B}, hv_new);
    auto dpos = upload_i32(dev, {W, B}, hpos);
    auto dtbl = upload_i32(dev, {B}, htbl);
    auto dval = upload_i32(dev, {B}, valids);

    // If read-only cached mode, pre-append via Wave 1 kv_cache_append_prefix!
    if (!fused_append) {
        std::vector<std::int32_t> cnts(B);
        for (std::int32_t b = 0; b < B; ++b) {
            cnts[static_cast<std::size_t>(b)] = masked ? valids[static_cast<std::size_t>(b)] : W;
        }
        auto dcnt = upload_i32(dev, {B}, cnts);
        kv_cache_append_prefix(dk.tensor, dv.tensor, dpos.tensor, dcnt.tensor, dtbl.tensor,
                               KvPrefixEnvelope{0U, static_cast<std::uint32_t>(W)}, kv.track, 0,
                               exec,
                               KvAppendOptions{fmt.hadamard_k, fmt.hadamard_v,
                                               fmt.v_unquantized_dtype == DType::FP16});
    }

    CanaryDeviceBuffer out_canary(dev.device_id(), q_el * 2);
    Tensor dout(out_canary.span(), DType::BF16, {g.head_dim, g.query_heads, W, B});
    const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
        g, fmt, B, W, W, dev.multiprocessor_count());
    DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena ws(ws_buf.span());

    AttentionMathOptions opts{};
    opts.sliding_window = swa_window;
    opts.hadamard_k     = fmt.hadamard_k;
    opts.hadamard_v     = fmt.hadamard_v;
    DeviceBuffer dlse_buf;
    Tensor dlse;
    if (with_lse) {
        dlse_buf = DeviceBuffer(dev.device_id(),
                                static_cast<std::size_t>(g.query_heads) * W * B * sizeof(float));
        dlse         = Tensor(dlse_buf.span(), DType::FP32, {g.query_heads, W, B});
        opts.lse_out = &dlse;
    }
    std::vector<std::uint16_t> hgate;
    OwnedTensor dgate;
    if (with_gate) {
        hgate.resize(q_el);
        for (std::size_t i = 0; i < q_el; ++i) {
            hgate[i] = float_to_bf16_bits_rn(uniform_f32(i, seed + 77, -1.5F, 1.5F));
        }
        dgate            = upload_bf16(dev, {g.head_dim, g.query_heads, W, B}, hgate);
        opts.output_gate = &dgate.tensor;
    }

    test_poison::poison_bf16_qnan(out_canary.span(), cuda_stream_of(exec));
    test_poison::poison_f32_qnan(dlse_buf, cuda_stream_of(exec));
    test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
    const Tensor empty_t{};
    causal_paged_attention(dq.tensor, fused_append ? dk.tensor : empty_t,
                           fused_append ? dv.tensor : empty_t, dpos.tensor,
                           masked ? dval.tensor : empty_t, dtbl.tensor, g, kv.track, 0, ws, dout,
                           exec, opts);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    CHECK(out_canary.verify_guards());

    std::vector<std::uint16_t> got(q_el);
    d2h_sync(got.data(), dout.data, q_el * 2);
    const std::size_t q_per_b = static_cast<std::size_t>(g.head_dim) * g.query_heads * W;
    CHECK(std::all_of(got.begin(), got.end(), [](auto x) { return std::isfinite(bf16_bits_to_float(x)); }));
    if (with_lse) {
        std::vector<float> logs(B * W * g.query_heads);
        d2h_sync(logs.data(), dlse.data, dlse_buf.size());
        for (int b = 0; b < B; ++b) {
            const auto begin = logs.begin() + b * W * g.query_heads;
            const auto end = begin + (masked ? valids[b] : W) * g.query_heads;
            CHECK(std::all_of(begin, end, [](float x) { return std::isfinite(x); }));
            CHECK(std::all_of(end, begin + W * g.query_heads, [](float x) { return x == -INFINITY; }));
        }
    }
    // An invalid append can stay inside the last allocated page. Check every
    // unused code and scale byte, including whole pages belonging to empty rows.
    if (masked && !swa_blocks) {
        std::vector<std::uint16_t> arena(kv.arena.size() / 2);
        d2h_sync(arena.data(), kv.arena.data(), kv.arena.size());
        const auto poison = kv.track.num_planes == 2 ? test_poison::kBf16QuietNaN : 0xFFFFU;
        for (int b = 0; b < B; ++b) {
            const auto end = hist_lens[b] + valids[b];
            for (unsigned lp = end / fmt.block_tokens; lp < max_pages; ++lp) {
                const auto phys = (B - b) * max_pages - lp - 1;
                const int live = std::max(0, end - static_cast<int>(lp * fmt.block_tokens));
                for (unsigned i = 0; i < kv.track.num_planes; ++i) {
                    const auto& plane = kv.track.planes[i];
                    auto head = arena.begin() + (phys * kv.track.record_bytes + plane.offset_bytes) / 2;
                    const auto stride = plane.layer_stride_bytes / (2 * g.kv_heads);
                    for (int h = 0; h < g.kv_heads; ++h, head += stride) {
                        CHECK(std::all_of(head + live * stride / fmt.block_tokens, head + stride,
                                          [=](auto x) { return x == poison; }));
                    }
                }
            }
        }
    }

    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t L = hist_lens[static_cast<std::size_t>(b)];
        const std::int32_t V = masked ? valids[static_cast<std::size_t>(b)] : W;
        ReferenceAttentionModifiers rmods{};
        rmods.sliding_window = swa_window;
        rmods.hadamard_k     = fmt.hadamard_k;
        rmods.hadamard_v     = fmt.hadamard_v;
        if (with_gate) {
            rmods.gate = std::span<const std::uint16_t>(hgate.data() + b * q_per_b, q_per_b);
        }
        std::vector<double> ref_out, ref_lse;
        reference_causal_sequence_f64(
            std::span<const std::uint16_t>(hq.data() + b * q_per_b, q_per_b),
            std::span<const std::int32_t>(hpos.data() + static_cast<std::size_t>(b) * W, W), V,
            dk_ref[b], dv_ref[b], L + V, g, fmt.block_tokens, 0, 1, rmods, ref_out,
            with_lse ? &ref_lse : nullptr);
        std::vector<std::uint16_t> got_b(got.begin() + static_cast<std::ptrdiff_t>(b * q_per_b),
                                         got.begin() + static_cast<std::ptrdiff_t>((b + 1) * q_per_b));
        const auto err = compare_bf16_vs_f64(got_b, ref_out);
        CHECK(err.max_abs < tol_abs);
        CHECK(err.rel_l2 < tol_rel);

        // Exact BF16 zero on inert tail i >= V
        std::uint16_t tail_or = 0;
        for (std::size_t i = static_cast<std::size_t>(V) * g.query_heads * g.head_dim; i < q_per_b; ++i) {
            tail_or |= got_b[i];
        }
        CAPTURE(W);
        CAPTURE(L);
        CAPTURE(V);
        CAPTURE(with_lse);
        CHECK(tail_or == 0);
    }
}

} // namespace

TEST_CASE("causal_paged_attention Decode and Verify match FP64 across ALL 5 KV formats + Fused/Cached") {
    DeviceContext dev(0);
    const AttentionHeadGeometry g6{256, 24, 4};
    const AttentionHeadGeometry g8{256, 16, 2};
    // 1. BF16/FP16 (Decode W=1, Verify W=4/8, Masked with V=0, Read-Only Cached closed-loop with Wave 1 kv_cache_append)
    run_causal_batched_case(dev, g6, make_kv_format_bf16(), 1, {0, 17, 130, 512}, {1, 1, 1, 1}, false, true, 0, 0, true, 501, 1e-2, 5e-3);
    run_causal_batched_case(dev, g8, make_kv_format_bf16(), 8, {63, 256, 700}, {5, 0, 8}, true, false, 0, 0, true, 502, 1e-2, 5e-3);
    const auto& caps = common::target_capabilities();
    auto supports_fmt = [&](const AttentionKvFormat& fmt) {
        return caps.supports_attention_kv(fmt.k_quant, fmt.v_quant);
    };
    // 2. INT8-G64 + Hadamard
    if (supports_fmt(make_kv_format_int8_g64())) {
        run_causal_batched_case(dev, g6, make_kv_format_int8_g64(), 1, {25, 300}, {1, 1}, false, true, 0, 0, true, 503, 1.5e-2, 8e-3);
        run_causal_batched_case(dev, g8, make_kv_format_int8_g64(), 4, {120, 400}, {3, 4}, true, false, 0, 0, false, 504, 1.5e-2, 8e-3);
    } else {
        CHECK_THROWS_AS((void)causal_paged_attention_workspace_capacity_bytes(
                            g6, make_kv_format_int8_g64(), 1, 1, 1, dev.multiprocessor_count()),
                        std::invalid_argument);
    }
    // 3. FP8-G128 + Hadamard
    if (supports_fmt(make_kv_format_fp8_g128())) {
        run_causal_batched_case(dev, g6, make_kv_format_fp8_g128(), 1, {40, 350}, {1, 1}, false, true, 0, 0, true, 505, 1.5e-2, 8e-3);
        run_causal_batched_case(dev, g8, make_kv_format_fp8_g128(), 8, {100, 500}, {8, 0}, true, false, 0, 0, true, 506, 1.5e-2, 8e-3);
    }
    // 4. NVFP4-G16 + Hadamard R*K & R*V + R^T
    if (supports_fmt(make_kv_format_nvfp4_g16())) {
        run_causal_batched_case(dev, g6, make_kv_format_nvfp4_g16(), 1, {32, 260}, {1, 1}, false, true, 0, 0, true, 507, 1.5e-2, 8e-3);
        run_causal_batched_case(dev, g8, make_kv_format_nvfp4_g16(), 4, {90, 300}, {4, 2}, true, false, 0, 0, false, 508, 1.5e-2, 8e-3);
    } else {
        CHECK_THROWS_AS((void)causal_paged_attention_workspace_capacity_bytes(
                            g6, make_kv_format_nvfp4_g16(), 1, 1, 1, dev.multiprocessor_count()),
                        std::invalid_argument);
    }
    // 5. K8V4 (FP8 K + NVFP4 V + Hadamard R*K & R*V + R^T)
    if (supports_fmt(make_kv_format_k8v4())) {
        run_causal_batched_case(dev, g6, make_kv_format_k8v4(), 1, {55, 290}, {1, 1}, false, true, 0, 0, true, 509, 1.5e-2, 8e-3);
        run_causal_batched_case(dev, g8, make_kv_format_k8v4(), 6, {80, 410}, {6, 3}, true, true, 0, 0, true, 510, 1.5e-2, 8e-3);
    } else {
        CHECK_THROWS_AS((void)causal_paged_attention_workspace_capacity_bytes(
                            g6, make_kv_format_k8v4(), 1, 1, 1, dev.multiprocessor_count()),
                        std::invalid_argument);
    }
    // 6. Standard Llama/Qwen D=128 (32, 8) BF16 & unrotated FP8
    auto fp8_d128       = make_kv_format_fp8_g128();
    fp8_d128.hadamard_k = false;
    run_causal_batched_case(dev, {128, 32, 8}, make_kv_format_bf16(), 4, {128, 512}, {4, 2}, true, true, 0, 0, true, 511, 1e-2, 5e-3);
    run_causal_batched_case(dev, {128, 32, 8}, fp8_d128, 1, {128, 512}, {1, 1}, false, true, 0, 0, false, 512, 1.5e-2, 8e-3);
}

TEST_CASE("causal_paged_attention poisoned pages, scales, split workspace and masked columns") {
    DeviceContext dev(0);
    const AttentionHeadGeometry g{256, 8, 2};
    auto bf16 = make_kv_format_bf16();
    bf16.v_unquantized_dtype = DType::BF16;
    for (const auto fmt : {bf16, make_kv_format_bf16(), make_kv_format_int8_g64(),
                           make_kv_format_fp8_g128(), make_kv_format_nvfp4_g16(), make_kv_format_k8v4()}) {
        CAPTURE(static_cast<int>(fmt.k_quant));
        CAPTURE(static_cast<int>(fmt.v_quant));
        if (!common::target_capabilities().supports_attention_kv(fmt.k_quant, fmt.v_quant)) {
            CHECK_THROWS_AS((void)causal_paged_attention_workspace_capacity_bytes(
                                g, fmt, 1, 1, 1, dev.multiprocessor_count()),
                            std::invalid_argument);
            continue;
        }
        for (const int width : {1, 4, 8}) {
            CAPTURE(width);
            std::vector<int> history{0}, valid{0};
            for (const int length : {1, 7, 15, 17, 31, 33, 63, 65, 129}) {
                const int live = std::min(length, length == 7 ? std::min(3, width) : width);
                valid.push_back(live);
                history.push_back(length - live);
            }
            for (const bool fused : {true, false}) {
                CAPTURE(fused);
                run_causal_batched_case(dev, g, fmt, width, history, valid, true, fused,
                                        0, 0, true, 1101, 0.05, 0.025, true);
            }
        }
        run_causal_batched_case(dev, g, fmt, 4, {0, 0, 62, 125}, {0, 1, 3, 4}, true, true,
                                128, 4, true, 1103, 0.05, 0.025);
        // Direct epilogues without optional outputs, including a two-warp verify tile.
        run_causal_batched_case(dev, {256, 16, 2}, fmt, 4, {96}, {3}, true, true,
                                0, 0, false, 1108, 0.05, 0.025);
        run_causal_batched_case(dev, g, fmt, 8, {31, 32}, {3, 0}, true, true,
                                0, 0, false, 1105, 0.05, 0.025);
        run_causal_batched_case(dev, g, fmt, 320, {128}, {33}, true, true,
                                0, 0, false, 1106, 0.05, 0.025);
        // The second verify tile is wholly inactive despite a live prefix.
        run_causal_batched_case(dev, {256, 32, 2}, fmt, 16, {130, 65}, {3, 0}, true, true,
                                0, 0, true, 1109, 0.05, 0.025);
        // Long interiors exercise both direct and split prefill with a single live query.
        run_causal_batched_case(dev, g, fmt, 320, {2048}, {1}, true, false,
                                0, 0, true, 1104, 0.05, 0.025);
        run_causal_batched_case(dev, g, fmt, 320, {8192}, {1}, true, false,
                                0, 0, true, 1107, 0.05, 0.025);
        // One partially live tile followed by a completely inactive tile.
        for (const int live : {0, 33}) {
            run_causal_batched_case(dev, g, fmt, 320, {0}, {live}, true, true,
                                    0, 0, true, 1102, 0.05, 0.025);
        }
    }
}

TEST_CASE("causal_paged_attention Prefill TiledMMA (incl. SM12x MXFP8) matches FP64 across all 5 KV formats") {
    DeviceContext dev(0);
    const AttentionHeadGeometry g6{256, 24, 4};
    const auto& caps = common::target_capabilities();
    auto supports_fmt = [&](const AttentionKvFormat& fmt) {
        return caps.supports_attention_kv(fmt.k_quant, fmt.v_quant);
    };
    // Crosses Grouped->Tiled threshold on all GPU targets!
    run_causal_batched_case(dev, g6, make_kv_format_bf16(), 400, {128}, {400}, false, true, 0, 0, true, 601, 1.2e-2, 6e-3);
    if (supports_fmt(make_kv_format_int8_g64())) {
        run_causal_batched_case(dev, g6, make_kv_format_int8_g64(), 200, {96}, {200}, false, true, 0, 0, false, 602, 1.8e-2, 1e-2);
    }
    // Native FP8/MXFP8 QK^T (on-chip Q->FP8 quant adds tiny FP8 Q rounding; verify tight envelope!)
    if (supports_fmt(make_kv_format_fp8_g128())) {
        run_causal_batched_case(dev, g6, make_kv_format_fp8_g128(), 160, {128}, {160}, false, true, 0, 0, true, 603, 5e-2, 2.5e-2);
    }
    if (supports_fmt(make_kv_format_nvfp4_g16())) {
        run_causal_batched_case(dev, g6, make_kv_format_nvfp4_g16(), 160, {64}, {160}, false, true, 0, 0, true, 604, 1.8e-2, 1e-2);
    }
    if (supports_fmt(make_kv_format_k8v4())) {
        run_causal_batched_case(dev, g6, make_kv_format_k8v4(), 160, {128}, {160}, false, true, 0, 0, true, 605, 5e-2, 2.5e-2);
    }
}

TEST_CASE("causal_paged_attention Paged Causal SWA, Ragged Mixed Batch, CP/LSE closed-loop, and Single-Graph invariance") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    // 1. Paged Causal SWA (window = 192, circular sliding_window_blocks = 4 => 256 slots, L = 600 wraps 2+ times!)
    run_causal_batched_case(dev, {256, 24, 4}, make_kv_format_bf16(), 4, {50, 600}, {4, 4}, false, true, 192, 4, true, 701, 1e-2, 5e-3);
    run_causal_batched_case(dev, {256, 16, 2}, make_kv_format_fp8_g128(), 1, {650}, {1}, false, true, 256, 4, false, 702, 1.5e-2, 8e-3);

    // 2. Context Parallelism (cp_size = 4) + LSE combine closed-loop vs single-rank FP64 reference!
    {
        const AttentionHeadGeometry g{128, 16, 4};
        const auto fmt = make_kv_format_bf16();
        const std::int32_t L = 320, W = 4;
        std::vector<std::uint16_t> hq(static_cast<std::size_t>(W) * g.query_heads * g.head_dim);
        std::vector<std::uint16_t> hk(static_cast<std::size_t>(L + W) * g.kv_heads * g.head_dim);
        std::vector<std::uint16_t> hv(static_cast<std::size_t>(L + W) * g.kv_heads * g.head_dim);
        for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = float_to_bf16_bits_rn(uniform_f32(i, 801, -0.5F, 0.5F));
        for (std::size_t i = 0; i < hk.size(); ++i) {
            hk[i] = float_to_bf16_bits_rn(uniform_f32(i, 802, -0.5F, 0.5F));
            hv[i] = float_to_bf16_bits_rn(uniform_f32(i, 803, -0.5F, 0.5F));
        }
        std::vector<double> dk_full(hk.size()), dv_full(hv.size());
        for (std::size_t i = 0; i < hk.size(); ++i) {
            dk_full[i] = bf16_bits_to_float(hk[i]);
            dv_full[i] = fp16_bits_to_float(float_to_fp16_bits_rn(bf16_bits_to_float(hv[i])));
        }
        const std::vector<std::int32_t> qpos{L, L + 1, L + 2, L + 3};
        std::vector<double> full_ref_out, full_ref_lse;
        reference_causal_sequence_f64(hq, qpos, W, dk_full, dv_full, L + W, g, fmt.block_tokens, 0,
                                      1, {}, full_ref_out, &full_ref_lse);

        std::vector<std::vector<double>> rank_outs(4), rank_lses(4);
        auto dq   = upload_bf16(dev, {g.head_dim, g.query_heads, W, 1}, hq);
        auto dpos = upload_i32(dev, {W, 1}, qpos);
        auto dtbl = upload_i32(dev, {1}, {0});
        std::vector<std::int32_t> all_pos(L + W);
        for (int i = 0; i < L + W; ++i) { all_pos[static_cast<std::size_t>(i)] = i; }
        auto dall_k   = upload_bf16(dev, {g.head_dim, g.kv_heads, L + W}, hk);
        auto dall_v   = upload_bf16(dev, {g.head_dim, g.kv_heads, L + W}, hv);
        auto dall_cu  = upload_i32(dev, {2}, {0, L + W});
        auto dall_pos = upload_i32(dev, {L + W}, all_pos);
        RaggedBatchView full_rb{dall_cu.tensor, dtbl.tensor, dall_pos.tensor, 1, L + W, L + W};

        const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
            g, fmt, 1, W, W, dev.multiprocessor_count());
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());

        for (std::uint32_t r = 0; r < 4U; ++r) {
            auto kv_r = make_paged_kv(dev, g, fmt, 1, 8, 0, r, 4U);
            kv_cache_append(dall_k.tensor, dall_v.tensor, kv_r.track, 0, full_rb, exec, {false, false, true});
            DeviceBuffer out_b(dev.device_id(), hq.size() * 2);
            DeviceBuffer lse_b(dev.device_id(), static_cast<std::size_t>(W) * g.query_heads * sizeof(float));
            Tensor tout(out_b.span(), DType::BF16, {g.head_dim, g.query_heads, W, 1});
            Tensor tlse(lse_b.span(), DType::FP32, {g.query_heads, W, 1});
            AttentionMathOptions opts{};
            opts.lse_out = &tlse;
            causal_paged_attention(dq.tensor, Tensor{}, Tensor{}, dpos.tensor, Tensor{}, dtbl.tensor,
                                   g, kv_r.track, 0, ws, tout, exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            std::vector<std::uint16_t> ho(hq.size());
            std::vector<float> hl(static_cast<std::size_t>(W) * g.query_heads);
            d2h_sync(ho.data(), tout.data, ho.size() * 2);
            d2h_sync(hl.data(), tlse.data, hl.size() * sizeof(float));
            rank_outs[r].resize(ho.size());
            rank_lses[r].resize(hl.size());
            for (std::size_t i = 0; i < ho.size(); ++i) rank_outs[r][i] = bf16_bits_to_float(ho[i]);
            for (std::size_t i = 0; i < hl.size(); ++i) rank_lses[r][i] = hl[i];
        }
        std::vector<double> comb_out, comb_lse;
        reference_combine_cp_ranks_f64(rank_outs, rank_lses, g.head_dim, W * g.query_heads, comb_out, &comb_lse);
        double max_cp_err = 0.0;
        for (std::size_t i = 0; i < full_ref_out.size(); ++i) {
            max_cp_err = std::max(max_cp_err, std::fabs(comb_out[i] - full_ref_out[i]));
        }
        CHECK(max_cp_err < 1e-2);

        // 2b. Tier-1 INT8 & FP8 Context Parallelism (cp_size = 2) with ContextStore kInvalidRaw unowned slots!
        for (int codec_i = 0; codec_i < 2; ++codec_i) {
            const AttentionHeadGeometry gc{256, 8, 2};
            const auto fmtc = (codec_i == 0) ? make_kv_format_int8_g64() : make_kv_format_fp8_g128();
            if (!common::target_capabilities().supports_attention_kv(fmtc.k_quant, fmtc.v_quant)) {
                continue;
            }
            const std::int32_t Lc = 320, Wc = 128; // 7 pages of 64 tokens -> tests multi-page CP striping!
            std::vector<std::uint16_t> hqc(static_cast<std::size_t>(Wc) * gc.query_heads * gc.head_dim);
            std::vector<std::uint16_t> hkc(static_cast<std::size_t>(Lc + Wc) * gc.kv_heads * gc.head_dim);
            std::vector<std::uint16_t> hvc(static_cast<std::size_t>(Lc + Wc) * gc.kv_heads * gc.head_dim);
            for (std::size_t i = 0; i < hqc.size(); ++i) hqc[i] = float_to_bf16_bits_rn(uniform_f32(i, 901 + codec_i * 7, -0.4F, 0.4F));
            for (std::size_t i = 0; i < hkc.size(); ++i) {
                hkc[i] = float_to_bf16_bits_rn(uniform_f32(i, 902 + codec_i * 7, -0.4F, 0.4F));
                hvc[i] = float_to_bf16_bits_rn(uniform_f32(i, 903 + codec_i * 7, -0.4F, 0.4F));
            }
            std::vector<std::int32_t> qposc(Wc), all_posc(Lc + Wc);
            for (int i = 0; i < Wc; ++i) qposc[i] = Lc + i;
            for (int i = 0; i < Lc + Wc; ++i) all_posc[i] = i;
            auto dqc = upload_bf16(dev, {gc.head_dim, gc.query_heads, Wc}, hqc);
            auto dkc = upload_bf16(dev, {gc.head_dim, gc.kv_heads, Lc + Wc}, hkc);
            auto dvc = upload_bf16(dev, {gc.head_dim, gc.kv_heads, Lc + Wc}, hvc);
            auto dtblc = upload_i32(dev, {1}, {0});
            auto dcu_all = upload_i32(dev, {2}, {0, Lc + Wc});
            auto dpos_all = upload_i32(dev, {Lc + Wc}, all_posc);
            auto dcu_q = upload_i32(dev, {2}, {0, Wc});
            auto dpos_q = upload_i32(dev, {Wc}, qposc);
            RaggedBatchView rb_all{dcu_all.tensor, dtblc.tensor, dpos_all.tensor, 1, Lc + Wc, Lc + Wc};
            RaggedBatchView rb_q{dcu_q.tensor, dtblc.tensor, dpos_q.tensor, 1, Wc, Wc};
            const std::size_t wsc = causal_paged_attention_ragged_workspace_capacity_bytes(
                gc, fmtc, Wc, Wc, 1, 1, dev.multiprocessor_count());
            DeviceBuffer wsb(dev.device_id(), std::max<std::size_t>(wsc, 4096));
            WorkspaceArena wsa(wsb.span());

            auto kv_ref = make_paged_kv(dev, gc, fmtc, 1, 12, 0, 0, 1U);
            kv_cache_append(dkc.tensor, dvc.tensor, kv_ref.track, 0, rb_all, exec, {false, false, true});
            DeviceBuffer ref_ob(dev.device_id(), hqc.size() * 2);
            Tensor ref_ot(ref_ob.span(), DType::BF16, {gc.head_dim, gc.query_heads, Wc});
            { auto sc = wsa.scope(); causal_paged_attention(dqc.tensor, Tensor{}, Tensor{}, rb_q, gc, kv_ref.track, 0, wsa, ref_ot, exec, {}); }
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            std::vector<std::uint16_t> href(hqc.size());
            d2h_sync(href.data(), ref_ot.data, href.size() * 2);

            std::vector<std::vector<double>> ro(2), rl(2);
            for (std::uint32_t r = 0; r < 2U; ++r) {
                // Compact CP page table: 7 logical pages / cp_size=2 -> 4 local pages (max_pages=6 < 7!)
                auto kv_r = make_paged_kv(dev, gc, fmtc, 1, 6, 0, r, 2U);
                kv_cache_append(dkc.tensor, dvc.tensor, kv_r.track, 0, rb_all, exec, {false, false, true});
                DeviceBuffer ob(dev.device_id(), hqc.size() * 2);
                DeviceBuffer lb(dev.device_id(), static_cast<std::size_t>(Wc) * gc.query_heads * sizeof(float));
                Tensor ot(ob.span(), DType::BF16, {gc.head_dim, gc.query_heads, Wc});
                Tensor lt(lb.span(), DType::FP32, {gc.query_heads, Wc});
                AttentionMathOptions ao{};
                ao.lse_out = &lt;
                { auto sc = wsa.scope(); causal_paged_attention(dqc.tensor, Tensor{}, Tensor{}, rb_q, gc, kv_r.track, 0, wsa, ot, exec, ao); }
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                std::vector<std::uint16_t> ho(hqc.size());
                std::vector<float> hl(static_cast<std::size_t>(Wc) * gc.query_heads);
                d2h_sync(ho.data(), ot.data, ho.size() * 2);
                d2h_sync(hl.data(), lt.data, hl.size() * sizeof(float));
                ro[r].resize(ho.size());
                rl[r].resize(hl.size());
                for (std::size_t i = 0; i < ho.size(); ++i) ro[r][i] = bf16_bits_to_float(ho[i]);
                for (std::size_t i = 0; i < hl.size(); ++i) rl[r][i] = hl[i];
            }
            std::vector<double> comb_o, comb_l;
            reference_combine_cp_ranks_f64(ro, rl, gc.head_dim, Wc * gc.query_heads, comb_o, &comb_l);
            double max_e = 0.0;
            for (std::size_t i = 0; i < href.size(); ++i) {
                max_e = std::max(max_e, std::fabs(comb_o[i] - static_cast<double>(bf16_bits_to_float(href[i]))));
            }
            CHECK(max_e < 1e-2);
        }
    }

    // 3. Ragged Mixed Batch (W = {1, 8, 96, 160} simultaneously with mixed histories!)
    {
        const AttentionHeadGeometry g{256, 24, 4};
        const auto fmt = make_kv_format_fp8_g128();
        const std::vector<std::int32_t> h_lens{128, 64, 0, 192};
        const std::vector<std::int32_t> q_lens{1, 8, 96, 160};
        const std::int32_t S = 4;
        auto kv = make_paged_kv(dev, g, fmt, S, 10);
        std::vector<std::vector<double>> dk_ref, dv_ref;
        populate_history_via_kv_append(dev, kv.track, g, fmt, h_lens, dk_ref, dv_ref, 901);

        std::vector<std::int32_t> cu{0}, tbl{0, 1, 2, 3}, pos;
        std::int32_t max_q = 0;
        for (std::int32_t s = 0; s < S; ++s) {
            cu.push_back(cu.back() + q_lens[s]);
            max_q = std::max(max_q, q_lens[s]);
            for (std::int32_t i = 0; i < q_lens[s]; ++i) { pos.push_back(h_lens[s] + i); }
        }
        const std::int32_t N = cu.back();
        std::vector<std::uint16_t> hq(static_cast<std::size_t>(N) * g.query_heads * g.head_dim);
        std::vector<std::uint16_t> hk(static_cast<std::size_t>(N) * g.kv_heads * g.head_dim);
        std::vector<std::uint16_t> hv(static_cast<std::size_t>(N) * g.kv_heads * g.head_dim);
        for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = float_to_bf16_bits_rn(uniform_f32(i, 910, -0.5F, 0.5F));
        for (std::size_t i = 0; i < hk.size(); ++i) {
            hk[i] = float_to_bf16_bits_rn(uniform_f32(i, 911, -0.5F, 0.5F));
            hv[i] = float_to_bf16_bits_rn(uniform_f32(i, 912, -0.5F, 0.5F));
        }

        auto dq   = upload_bf16(dev, {g.head_dim, g.query_heads, N}, hq);
        auto dk   = upload_bf16(dev, {g.head_dim, g.kv_heads, N}, hk);
        auto dv   = upload_bf16(dev, {g.head_dim, g.kv_heads, N}, hv);
        auto dcu  = upload_i32(dev, {S + 1}, cu);
        auto dtbl = upload_i32(dev, {S}, tbl);
        auto dpos = upload_i32(dev, {N}, pos);
        RaggedBatchView rb{dcu.tensor, dtbl.tensor, dpos.tensor, S, N, max_q};

        CanaryDeviceBuffer out_canary(dev.device_id(), hq.size() * 2);
        Tensor dout(out_canary.span(), DType::BF16, {g.head_dim, g.query_heads, N});
        const std::size_t ws_bytes = causal_paged_attention_ragged_workspace_capacity_bytes(
            g, fmt, 1, N, 1, S, dev.multiprocessor_count());
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());
        AttentionMathOptions opts{};
        opts.hadamard_k = fmt.hadamard_k;
        opts.hadamard_v = fmt.hadamard_v;
        causal_paged_attention(dq.tensor, dk.tensor, dv.tensor, rb, g, kv.track, 0, ws, dout, exec, opts);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        CHECK(out_canary.verify_guards());

        std::vector<std::uint16_t> got(hq.size());
        d2h_sync(got.data(), dout.data, got.size() * 2);
        std::vector<double> tmp;
        for (std::int32_t s = 0; s < S; ++s) {
            const std::int32_t L = h_lens[s], Q = q_lens[s], base = cu[s];
            dk_ref[s].resize(static_cast<std::size_t>(L + Q) * g.kv_heads * g.head_dim);
            dv_ref[s].resize(static_cast<std::size_t>(L + Q) * g.kv_heads * g.head_dim);
            for (std::int32_t i = 0; i < Q; ++i) {
                for (std::int32_t h = 0; h < g.kv_heads; ++h) {
                    const std::size_t src = (static_cast<std::size_t>(base + i) * g.kv_heads + h) * g.head_dim;
                    const std::size_t dst = (static_cast<std::size_t>(L + i) * g.kv_heads + h) * g.head_dim;
                    reference_kv_codec_roundtrip_f64(std::span<const std::uint16_t>(hk.data() + src, g.head_dim), fmt.k_quant, DType::BF16, fmt.hadamard_k, tmp);
                    std::copy(tmp.begin(), tmp.end(), dk_ref[s].begin() + static_cast<std::ptrdiff_t>(dst));
                    reference_kv_codec_roundtrip_f64(std::span<const std::uint16_t>(hv.data() + src, g.head_dim), fmt.v_quant, fmt.v_unquantized_dtype, fmt.hadamard_v, tmp);
                    std::copy(tmp.begin(), tmp.end(), dv_ref[s].begin() + static_cast<std::ptrdiff_t>(dst));
                }
            }
            const std::size_t qb = static_cast<std::size_t>(base) * g.query_heads * g.head_dim;
            const std::size_t qn = static_cast<std::size_t>(Q) * g.query_heads * g.head_dim;
            ReferenceAttentionModifiers rmods{};
            rmods.hadamard_k = fmt.hadamard_k;
            rmods.hadamard_v = fmt.hadamard_v;
            std::vector<double> ref_out;
            reference_causal_sequence_f64(std::span<const std::uint16_t>(hq.data() + qb, qn),
                                          std::span<const std::int32_t>(pos.data() + base, Q), Q,
                                          dk_ref[s], dv_ref[s], L + Q, g, fmt.block_tokens, 0, 1,
                                          rmods, ref_out);
            std::vector<std::uint16_t> got_s(got.begin() + static_cast<std::ptrdiff_t>(qb),
                                             got.begin() + static_cast<std::ptrdiff_t>(qb + qn));
            const auto err = compare_bf16_vs_f64(got_s, ref_out);
            CHECK(err.max_abs < 1.8e-2);
            CHECK(err.rel_l2 < 1e-2);
        }
    }

    // Short-only split merge, mixed prefill, and a short segment next to an empty one.
    auto run_ragged = [&](const std::vector<int>& h_lens, const std::vector<int>& q_lens) {
        const AttentionHeadGeometry g{256, 24, 4};
        const std::vector<AttentionKvFormat> fmts{
            make_kv_format_bf16(),      make_kv_format_int8_g64(),
            make_kv_format_fp8_g128(),  make_kv_format_nvfp4_g16(),
            make_kv_format_k8v4(),
        };
        const int S = static_cast<int>(q_lens.size());
        for (const auto& fmt : fmts) {
            if (!common::target_capabilities().supports_attention_kv(fmt.k_quant, fmt.v_quant)) {
                continue;
            }
            auto kv = make_paged_kv(dev, g, fmt, S, 36);
            std::vector<std::vector<double>> dk_ref, dv_ref;
            populate_history_via_kv_append(dev, kv.track, g, fmt, h_lens, dk_ref, dv_ref, 951);

            std::vector<std::int32_t> cu{0}, tbl, pos;
            std::int32_t max_q = 0;
            for (std::int32_t s = 0; s < S; ++s) {
                tbl.push_back(s);
                cu.push_back(cu.back() + q_lens[s]);
                max_q = std::max(max_q, q_lens[s]);
                for (std::int32_t i = 0; i < q_lens[s]; ++i) { pos.push_back(h_lens[s] + i); }
            }
            const std::int32_t N = cu.back();
            std::vector<std::uint16_t> hq(static_cast<std::size_t>(N) * g.query_heads * g.head_dim);
            std::vector<std::uint16_t> hk(static_cast<std::size_t>(N) * g.kv_heads * g.head_dim);
            std::vector<std::uint16_t> hv(static_cast<std::size_t>(N) * g.kv_heads * g.head_dim);
            for (std::size_t i = 0; i < hq.size(); ++i)
                hq[i] = float_to_bf16_bits_rn(uniform_f32(i, 960, -0.5F, 0.5F));
            for (std::size_t i = 0; i < hk.size(); ++i) {
                hk[i] = float_to_bf16_bits_rn(uniform_f32(i, 961, -0.5F, 0.5F));
                hv[i] = float_to_bf16_bits_rn(uniform_f32(i, 962, -0.5F, 0.5F));
            }
            auto dq   = upload_bf16(dev, {g.head_dim, g.query_heads, N}, hq);
            auto dk   = upload_bf16(dev, {g.head_dim, g.kv_heads, N}, hk);
            auto dv   = upload_bf16(dev, {g.head_dim, g.kv_heads, N}, hv);
            auto dcu  = upload_i32(dev, {S + 1}, cu);
            auto dtbl = upload_i32(dev, {S}, tbl);
            auto dpos = upload_i32(dev, {N}, pos);
            RaggedBatchView rb{dcu.tensor, dtbl.tensor, dpos.tensor, S, N, max_q};

            CanaryDeviceBuffer out_canary(dev.device_id(), hq.size() * 2);
            Tensor dout(out_canary.span(), DType::BF16, {g.head_dim, g.query_heads, N});
            const std::size_t ws_bytes = causal_paged_attention_ragged_workspace_capacity_bytes(
                g, fmt, 1, N, 1, S, dev.multiprocessor_count());
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
            WorkspaceArena ws(ws_buf.span());
            AttentionMathOptions opts{};
            opts.hadamard_k = fmt.hadamard_k;
            opts.hadamard_v = fmt.hadamard_v;
            DeviceBuffer logs(dev.device_id(), N * g.query_heads * sizeof(float));
            Tensor lse(logs.span(), DType::FP32, {g.query_heads, N});
            opts.lse_out = &lse;
            test_poison::poison_bf16_qnan(out_canary.span(), cuda_stream_of(exec));
            test_poison::poison_f32_qnan(logs, cuda_stream_of(exec));
            test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
            causal_paged_attention(dq.tensor, dk.tensor, dv.tensor, rb, g, kv.track, 0, ws, dout,
                                   exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(out_canary.verify_guards());

            std::vector<std::uint16_t> got(hq.size());
            d2h_sync(got.data(), dout.data, got.size() * 2);
            std::vector<float> lse_values(N * g.query_heads);
            d2h_sync(lse_values.data(), logs.data(), logs.size());
            CHECK(std::all_of(lse_values.begin(), lse_values.end(), [](float x) { return std::isfinite(x); }));
            CHECK(std::all_of(got.begin(), got.end(), [](auto x) { return std::isfinite(bf16_bits_to_float(x)); }));
            std::vector<double> tmp;
            for (std::int32_t s = 0; s < S; ++s) {
                const std::int32_t L = h_lens[s], Q = q_lens[s], base = cu[s];
                if (Q == 0) { continue; }
                dk_ref[s].resize(static_cast<std::size_t>(L + Q) * g.kv_heads * g.head_dim);
                dv_ref[s].resize(static_cast<std::size_t>(L + Q) * g.kv_heads * g.head_dim);
                for (std::int32_t i = 0; i < Q; ++i) {
                    for (std::int32_t h = 0; h < g.kv_heads; ++h) {
                        const std::size_t src =
                            (static_cast<std::size_t>(base + i) * g.kv_heads + h) * g.head_dim;
                        const std::size_t dst =
                            (static_cast<std::size_t>(L + i) * g.kv_heads + h) * g.head_dim;
                        reference_kv_codec_roundtrip_f64(
                            std::span<const std::uint16_t>(hk.data() + src, g.head_dim), fmt.k_quant,
                            DType::BF16, fmt.hadamard_k, tmp);
                        std::copy(tmp.begin(), tmp.end(),
                                  dk_ref[s].begin() + static_cast<std::ptrdiff_t>(dst));
                        reference_kv_codec_roundtrip_f64(
                            std::span<const std::uint16_t>(hv.data() + src, g.head_dim), fmt.v_quant,
                            fmt.v_unquantized_dtype, fmt.hadamard_v, tmp);
                        std::copy(tmp.begin(), tmp.end(),
                                  dv_ref[s].begin() + static_cast<std::ptrdiff_t>(dst));
                    }
                }
                const std::size_t qb = static_cast<std::size_t>(base) * g.query_heads * g.head_dim;
                const std::size_t qn = static_cast<std::size_t>(Q) * g.query_heads * g.head_dim;
                ReferenceAttentionModifiers rmods{};
                rmods.hadamard_k = fmt.hadamard_k;
                rmods.hadamard_v = fmt.hadamard_v;
                std::vector<double> ref_out;
                reference_causal_sequence_f64(
                    std::span<const std::uint16_t>(hq.data() + qb, qn),
                    std::span<const std::int32_t>(pos.data() + base, Q), Q, dk_ref[s], dv_ref[s],
                    L + Q, g, fmt.block_tokens, 0, 1, rmods, ref_out);
                std::vector<std::uint16_t> got_s(got.begin() + static_cast<std::ptrdiff_t>(qb),
                                                 got.begin() + static_cast<std::ptrdiff_t>(qb + qn));
                const auto err = compare_bf16_vs_f64(got_s, ref_out);
                CHECK(err.max_abs < 2.2e-2);
                CHECK(err.rel_l2 < 1.2e-2);
            }
        }
    };
    run_ragged({1024, 512, 2048, 1024}, {8, 4, 1, 1});
    run_ragged(std::vector<int>(9), {1, 7, 15, 17, 31, 33, 63, 65, 129});
    run_ragged({0, 0, 0}, {129, 0, 8});
    run_ragged({0, 0, 0, 0}, {0, 17, 3, 0});

    // 4. Single-Graph Context-Length Invariance: ONE captured CUDA Graph replays across
    //    L = {16, 16, 16, 16} -> {4096, 64, 0(empty), 2048} -> {128, 4096, 1024, 512}
    //    with ZERO graph patching and ZERO recapture!
    {
        const AttentionHeadGeometry g{256, 24, 4};
        const auto fmt       = make_kv_format_bf16();
        const std::int32_t B = 4, W = 4;
        const std::int32_t max_L = 4096;
        auto kv = make_paged_kv(dev, g, fmt, B, 70);
        std::vector<std::vector<double>> dk_ref, dv_ref;
        populate_history_via_kv_append(dev, kv.track, g, fmt, {max_L, max_L, max_L, max_L}, dk_ref,
                                       dv_ref, 1001);

        const std::size_t q_el = static_cast<std::size_t>(g.head_dim) * g.query_heads * W * B;
        std::vector<std::uint16_t> hq(q_el);
        for (std::size_t i = 0; i < q_el; ++i)
            hq[i] = float_to_bf16_bits_rn(uniform_f32(i, 1010, -0.5F, 0.5F));

        auto dq   = upload_bf16(dev, {g.head_dim, g.query_heads, W, B}, hq);
        auto dpos = upload_i32(dev, {W, B}, std::vector<std::int32_t>(W * B, 0));
        auto dval = upload_i32(dev, {B}, {4, 4, 4, 4});
        auto dtbl = upload_i32(dev, {B}, {0, 1, 2, 3});
        CanaryDeviceBuffer out_canary(dev.device_id(), q_el * 2);
        Tensor dout(out_canary.span(), DType::BF16, {g.head_dim, g.query_heads, W, B});

        const std::size_t ws_bytes = causal_paged_attention_workspace_capacity_bytes(
            g, fmt, B, W, W, dev.multiprocessor_count());
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena ws(ws_buf.span());

        DecodeGraphDefinition def;
        def.capture(cuda_stream_of(exec), [&] {
            causal_paged_attention(dq.tensor, Tensor{}, Tensor{}, dpos.tensor, dval.tensor,
                                   dtbl.tensor, g, kv.track, 0, ws, dout, exec, {});
        });
        DecodeGraphExecutable gexec;
        gexec.instantiate(def);

        const std::vector<std::vector<std::int32_t>> l_steps = {
            {16, 16, 16, 16},
            {4090, 64, 0, 2048},
            {128, 4090, 1024, 512},
        };
        const std::vector<std::vector<std::int32_t>> v_steps = {
            {4, 4, 4, 4},
            {4, 2, 0, 3},
            {1, 4, 4, 0},
        };

        const std::size_t q_per_b = static_cast<std::size_t>(g.head_dim) * g.query_heads * W;
        for (std::size_t step = 0; step < l_steps.size(); ++step) {
            std::vector<std::int32_t> hpos(W * B, 0);
            for (int b = 0; b < B; ++b) {
                const int L = l_steps[step][b];
                const int V = v_steps[step][b];
                for (int i = 0; i < W; ++i) { hpos[b * W + i] = i < V ? (L + i) : 0; }
            }
            h2d_sync(dpos.tensor.data, hpos.data(), hpos.size() * sizeof(std::int32_t));
            h2d_sync(dval.tensor.data, v_steps[step].data(), B * sizeof(std::int32_t));
            test_poison::poison_bf16_qnan(out_canary.span(), cuda_stream_of(exec));
            test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
            gexec.launch(cuda_stream_of(exec));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(out_canary.verify_guards());

            std::vector<std::uint16_t> got(q_el);
            d2h_sync(got.data(), dout.data, q_el * 2);
            for (int b = 0; b < B; ++b) {
                std::vector<double> ref_out;
                reference_causal_sequence_f64(
                    std::span<const std::uint16_t>(hq.data() + b * q_per_b, q_per_b),
                    std::span<const std::int32_t>(hpos.data() + b * W, W), v_steps[step][b],
                    dk_ref[b], dv_ref[b], max_L, g, fmt.block_tokens, 0, 1, {}, ref_out);
                std::vector<std::uint16_t> got_b(
                    got.begin() + static_cast<std::ptrdiff_t>(b * q_per_b),
                    got.begin() + static_cast<std::ptrdiff_t>((b + 1) * q_per_b));
                const auto err = compare_bf16_vs_f64(got_b, ref_out);
                CHECK(err.max_abs < 1e-2);
                CHECK(err.rel_l2 < 5e-3);
            }
        }
    }

    // 5. Tier-1 Fused Output-Gate verification (direct Grouped, multi-split Grouped, Tiled Prefill,
    //    D=128 BF16, and Ragged Mixed Batch across all 5 KV formats -> ZERO Tier-2 fallback!).
    {
        const AttentionHeadGeometry g256{256, 24, 4};
        const std::vector<std::pair<AttentionKvFormat, double>> fmts = {
            {make_kv_format_bf16(), 1.2e-2},
            {make_kv_format_int8_g64(), 2.2e-2},
            {make_kv_format_fp8_g128(), 2.2e-2},
            {make_kv_format_nvfp4_g16(), 2.5e-2},
            {make_kv_format_k8v4(), 2.5e-2},
        };
        std::uint64_t s = 4200;
        for (const auto& [fmt, tol] : fmts) {
            if (!common::target_capabilities().supports_attention_kv(fmt.k_quant, fmt.v_quant)) {
                continue;
            }
            // (a) Direct single-split GroupedMMA + output_gate (L=12, W=4, B=1)
            run_causal_batched_case(dev, g256, fmt, 4, {12}, {4}, false, true, 0, 0, false, s++,
                                    tol, tol * 0.6, /*with_gate=*/true);
            // (b) Multi-split GroupedMMA + PDL Stateless Merge + output_gate + LSE (L=384, W=4, B=2)
            run_causal_batched_case(dev, g256, fmt, 4, {384, 256}, {4, 3}, true, true, 0, 0, true,
                                    s++, tol, tol * 0.6, /*with_gate=*/true);
            // (c) TiledMMA Prefill (W=320 > grouped_max_width) + output_gate + LSE
            run_causal_batched_case(dev, g256, fmt, 320, {128}, {320}, false, true, 0, 0, true, s++,
                                    tol, tol * 0.6, /*with_gate=*/true);
        }
        // (d) D=128 BF16 Tier-1 Grouped + output_gate
        const AttentionHeadGeometry g128{128, 16, 4};
        run_causal_batched_case(dev, g128, make_kv_format_bf16(), 4, {320, 192}, {4, 4}, false,
                                true, 0, 0, true, 4300, 1.2e-2, 6e-3, /*with_gate=*/true);

        // (e) Ragged Mixed Batch (short grouped + long tiled in one batch) + output_gate
        for (const auto& fmt : {make_kv_format_bf16(), make_kv_format_fp8_g128(),
                                make_kv_format_k8v4()}) {
            if (!common::target_capabilities().supports_attention_kv(fmt.k_quant, fmt.v_quant)) {
                continue;
            }
            const std::vector<std::int32_t> h_lens{256, 128, 512, 128};
            const std::vector<std::int32_t> q_lens{8, 3, 1, 144};
            const std::int32_t S = 4;
            std::vector<std::int32_t> cu(S + 1, 0), tbl{0, 1, 2, 3};
            for (int i = 0; i < S; ++i) { cu[i + 1] = cu[i] + q_lens[i]; }
            const std::int32_t N = cu[S];

            auto kv = make_paged_kv(dev, g256, fmt, S, 16);
            std::vector<std::vector<double>> dk_ref, dv_ref;
            populate_history_via_kv_append(dev, kv.track, g256, fmt, h_lens, dk_ref, dv_ref, s++);

            std::vector<std::uint16_t> hq(static_cast<std::size_t>(N) * g256.query_heads * 256);
            std::vector<std::uint16_t> hg(hq.size());
            std::vector<std::uint16_t> hk(static_cast<std::size_t>(N) * g256.kv_heads * 256);
            std::vector<std::uint16_t> hv(hk.size());
            std::vector<std::int32_t> pos(N);
            for (std::size_t i = 0; i < hq.size(); ++i) {
                hq[i] = float_to_bf16_bits_rn(uniform_f32(i, s + 1, -0.5F, 0.5F));
                hg[i] = float_to_bf16_bits_rn(uniform_f32(i, s + 2, -1.5F, 1.5F));
            }
            for (std::size_t i = 0; i < hk.size(); ++i) {
                hk[i] = float_to_bf16_bits_rn(uniform_f32(i, s + 3, -0.5F, 0.5F));
                hv[i] = float_to_bf16_bits_rn(uniform_f32(i, s + 4, -0.5F, 0.5F));
            }
            for (int seg = 0; seg < S; ++seg) {
                for (int i = 0; i < q_lens[seg]; ++i) { pos[cu[seg] + i] = h_lens[seg] + i; }
            }
            auto dq   = upload_bf16(dev, {256, g256.query_heads, N}, hq);
            auto dg   = upload_bf16(dev, {256, g256.query_heads, N}, hg);
            auto dk   = upload_bf16(dev, {256, g256.kv_heads, N}, hk);
            auto dv   = upload_bf16(dev, {256, g256.kv_heads, N}, hv);
            auto dcu  = upload_i32(dev, {S + 1}, cu);
            auto dpos = upload_i32(dev, {N}, pos);
            auto dtbl = upload_i32(dev, {S}, tbl);
            CanaryDeviceBuffer out_c(dev.device_id(), hq.size() * 2);
            Tensor dout(out_c.span(), DType::BF16, {256, g256.query_heads, N});
            const std::size_t ws_b = causal_paged_attention_ragged_workspace_capacity_bytes(
                g256, fmt, N, N, S, S, dev.multiprocessor_count());
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
            WorkspaceArena ws(ws_buf.span());
            RaggedBatchView rb{dcu.tensor, dtbl.tensor, dpos.tensor, S, N, 144};
            AttentionMathOptions opts{};
            opts.hadamard_k  = fmt.hadamard_k;
            opts.hadamard_v  = fmt.hadamard_v;
            opts.output_gate = &dg.tensor;
            causal_paged_attention(dq.tensor, dk.tensor, dv.tensor, rb, g256, kv.track, 0, ws, dout,
                                   exec, opts);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CHECK(out_c.verify_guards());

            std::vector<std::uint16_t> got(hq.size());
            d2h_sync(got.data(), dout.data, hq.size() * 2);
            std::vector<double> tmp;
            for (int seg = 0; seg < S; ++seg) {
                const int L = h_lens[seg], Q = q_lens[seg], base = cu[seg];
                dk_ref[seg].resize(static_cast<std::size_t>(L + Q) * g256.kv_heads * 256);
                dv_ref[seg].resize(static_cast<std::size_t>(L + Q) * g256.kv_heads * 256);
                for (int i = 0; i < Q; ++i) {
                    for (int h = 0; h < g256.kv_heads; ++h) {
                        const std::size_t src =
                            (static_cast<std::size_t>(base + i) * g256.kv_heads + h) * 256;
                        const std::size_t dst =
                            (static_cast<std::size_t>(L + i) * g256.kv_heads + h) * 256;
                        reference_kv_codec_roundtrip_f64(
                            std::span<const std::uint16_t>(hk.data() + src, 256), fmt.k_quant,
                            DType::BF16, fmt.hadamard_k, tmp);
                        std::copy(tmp.begin(), tmp.end(),
                                  dk_ref[seg].begin() + static_cast<std::ptrdiff_t>(dst));
                        reference_kv_codec_roundtrip_f64(
                            std::span<const std::uint16_t>(hv.data() + src, 256), fmt.v_quant,
                            fmt.v_unquantized_dtype, fmt.hadamard_v, tmp);
                        std::copy(tmp.begin(), tmp.end(),
                                  dv_ref[seg].begin() + static_cast<std::ptrdiff_t>(dst));
                    }
                }
                const std::size_t qb = static_cast<std::size_t>(base) * g256.query_heads * 256;
                const std::size_t qn = static_cast<std::size_t>(Q) * g256.query_heads * 256;
                ReferenceAttentionModifiers rmods{};
                rmods.hadamard_k = fmt.hadamard_k;
                rmods.hadamard_v = fmt.hadamard_v;
                rmods.gate       = std::span<const std::uint16_t>(hg.data() + qb, qn);
                std::vector<double> ref_out;
                reference_causal_sequence_f64(
                    std::span<const std::uint16_t>(hq.data() + qb, qn),
                    std::span<const std::int32_t>(pos.data() + base, Q), Q, dk_ref[seg],
                    dv_ref[seg], L + Q, g256, fmt.block_tokens, 0, 1, rmods, ref_out);
                std::vector<std::uint16_t> got_s(got.begin() + static_cast<std::ptrdiff_t>(qb),
                                                 got.begin() + static_cast<std::ptrdiff_t>(qb + qn));
                const auto err = compare_bf16_vs_f64(got_s, ref_out);
                CHECK(err.max_abs < 2.5e-2);
                CHECK(err.rel_l2 < 1.5e-2);
            }
            s += 10;
        }
    }
}

TEST_CASE("Large dynamic decode and ragged worklists replay against FP64 page sums") {
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr AttentionHeadGeometry g{256, 16, 4};
    constexpr int page = 64, stride = 2052, row = g.query_heads * g.head_dim;
    auto bf16_v                = make_kv_format_bf16();
    bf16_v.v_unquantized_dtype = DType::BF16;

    struct Case {
        AttentionKvFormat fmt;
        bool general = false;
    };

    for (const Case& c :
         {Case{make_kv_format_bf16()}, Case{bf16_v}, Case{make_kv_format_int8_g64()},
          Case{make_kv_format_fp8_g128()}, Case{make_kv_format_nvfp4_g16()},
          Case{make_kv_format_k8v4()}, Case{make_kv_format_bf16(), true}}) {
        const auto& fmt = c.fmt;
        if (!common::target_capabilities().supports_attention_kv(fmt.k_quant, fmt.v_quant)) { continue; }
        CAPTURE(static_cast<int>(fmt.k_quant));
        CAPTURE(static_cast<int>(fmt.v_quant));
        CAPTURE(c.general);
        // Four different shared, read-only pages. Multiplicity-weighted FP64 sums
        // avoid materializing or rescanning 128K keys per query on the CPU.
        auto kv = make_paged_kv(dev, g, fmt, 4, 1);
        std::vector<std::vector<double>> keys, values;
        populate_history_via_kv_append(dev, kv.track, g, fmt, {page, page, page, page}, keys,
                                       values, 2811);
        std::vector<int> physical(4), table(257 * stride);
        kv.pt_buf.copy_to_host(physical.data(), 4 * sizeof(int));
        auto page_id = [](int b, int p) { return (b + p / 3 + p / 32 + p / 512) % 4; };
        for (int b = 0; b < 257; ++b) {
            for (int p = 0; p < stride; ++p) { table[b * stride + p] = physical[page_id(b, p)]; }
        }
        auto pt                    = upload_i32(dev, {stride, 257}, table);
        kv.track.page_table        = pt.tensor;
        kv.track.max_pages_per_seq = stride;
        std::vector<std::uint16_t> q_page(row * page);
        std::vector<int> indices(page);
        for (int t = 0; t < page; ++t) {
            indices[t] = t;
            for (int i = 0; i < row; ++i) {
                q_page[t * row + i] = float_to_bf16_bits_rn(uniform_f32(i, 331, -0.3F, 0.3F));
            }
        }
        ReferenceAttentionModifiers mods{};
        mods.hadamard_k    = fmt.hadamard_k;
        mods.hadamard_v    = fmt.hadamard_v;
        mods.logit_softcap = c.general ? 1.0F : 0.0F;
        std::vector<double> ref[4], lse[4];
        for (int p = 0; p < 4; ++p) {
            reference_causal_sequence_f64(q_page, indices, page, keys[p], values[p], page, g, page,
                                          0, 1, mods, ref[p], &lse[p]);
        }

        struct Shape {
            int batch;
            bool ragged;
            int width;
        };

        std::vector<Shape> shapes{{128, false, 1}, {256, false, 1}};
        shapes.push_back({3, true, 1});
        shapes.push_back({256, true, 1});
        if (!c.general) {
            shapes.push_back({5, true, 1024});
            if (fmt == make_kv_format_bf16()) { shapes.push_back({257, true, 17}); }
        }
        for (const auto [B, ragged, width] : shapes) {
            CAPTURE(B);
            CAPTURE(ragged);
            std::vector<int> cu{0}, rows(B), valid(B, 1);
            for (int b = 0; b < B; ++b) {
                cu.push_back(cu.back() + (width == 1024 && !b ? 256 : width));
                rows[b] = b;
            }
            const int N = cu.back();
            std::vector<int> pos(N);
            std::vector<std::uint16_t> q(N * row), got(N * row);
            for (int i = 0; i < N; ++i) { std::copy_n(q_page.data(), row, q.data() + i * row); }
            auto dq =
                upload_bf16(dev, {g.head_dim, g.query_heads, ragged ? N : 1, ragged ? 1 : B}, q);
            auto dpos = upload_i32(dev, {ragged ? N : 1, ragged ? 1 : B}, pos);
            auto dval = upload_i32(dev, {B}, valid);
            auto dtbl = upload_i32(dev, {B}, rows);
            auto dcu  = upload_i32(dev, {B + 1}, cu);
            RaggedBatchView rb{dcu.tensor, dtbl.tensor, dpos.tensor, B, N, width};
            CanaryDeviceBuffer ob(dev.device_id(), got.size() * 2);
            Tensor out(ob.span(), DType::BF16,
                       {g.head_dim, g.query_heads, ragged ? N : 1, ragged ? 1 : B});
            std::vector<float> logs(N * g.query_heads);
            DeviceBuffer lb(dev.device_id(), logs.size() * sizeof(float));
            Tensor log_out(lb.span(), DType::FP32, {g.query_heads, ragged ? N : 1, ragged ? 1 : B});
            AttentionMathOptions opts{};
            opts.hadamard_k    = fmt.hadamard_k;
            opts.hadamard_v    = fmt.hadamard_v;
            opts.logit_softcap = mods.logit_softcap;
            opts.lse_out       = &log_out;
            const auto sms     = dev.multiprocessor_count();
            const auto bytes =
                ragged ? causal_paged_attention_ragged_workspace_capacity_bytes(g, fmt, N, N, B, B,
                                                                                sms)
                       : causal_paged_attention_workspace_capacity_bytes(g, fmt, B, 1, 1, sms);
            CanaryDeviceBuffer tmp(dev.device_id(), bytes);
            WorkspaceArena ws(tmp.span());
            DecodeGraphDefinition def;
            def.capture(cuda_stream_of(exec), [&] {
                if (ragged) {
                    causal_paged_attention(dq.tensor, {}, {}, rb, g, kv.track, 0, ws, out, exec,
                                           opts);
                } else {
                    causal_paged_attention(dq.tensor, {}, {}, dpos.tensor, dval.tensor, dtbl.tensor,
                                           g, kv.track, 0, ws, out, exec, opts);
                }
            });
            DecodeGraphExecutable graph;
            graph.instantiate(def);
            for (int step = 0; step < (ragged ? 2 : 3); ++step) {
                CAPTURE(step);
                for (int b = 0; b < B; ++b) {
                    const int heavy = ragged && width == 1 ? 2 : 1;
                    int prefix      = step == 1 && b < heavy ? 131072 : 512;
                    if (step == 2) {
                        prefix   = 65536;
                        valid[b] = b % (B / 16) == 0;
                    }
                    for (int i = cu[b]; i < cu[b + 1]; ++i) { pos[i] = prefix + i - cu[b]; }
                }
                dpos.buf.copy_from_host(pos.data(), N * sizeof(int));
                dval.buf.copy_from_host(valid.data(), B * sizeof(int));
                memset_sync(out.data, 0xff, got.size() * 2);
                memset_sync(lb.data(), 0xff, logs.size() * sizeof(float));
                test_poison::poison_u8_ff(tmp.span(), cuda_stream_of(exec));
                graph.launch(cuda_stream_of(exec));
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                d2h_sync(got.data(), out.data, got.size() * 2);
                lb.copy_to_host(logs.data(), logs.size() * sizeof(float));
                CHECK(ob.verify_guards());
                CHECK(tmp.verify_guards());
                double max_err = 0, max_lse = 0;
                bool padding_ok = true;
                for (int b = 0; b < B; ++b) {
                    for (int i = cu[b]; i < cu[b + 1]; ++i) {
                        if (!valid[b]) {
                            for (int d = 0; d < row; ++d) { padding_ok &= got[i * row + d] == 0; }
                            for (int h = 0; h < g.query_heads; ++h) {
                                padding_ok &= logs[i * g.query_heads + h] == -INFINITY;
                            }
                            continue;
                        }
                        const int full = pos[i] / page;
                        int repeats[4]{};
                        for (int p = 0; p < full; ++p) { ++repeats[page_id(b, p)]; }
                        const int last = page_id(b, full);
                        for (int h = 0; h < g.query_heads; ++h) {
                            const int end  = (page - 1) * g.query_heads + h;
                            const int tail = (pos[i] % page) * g.query_heads + h;
                            const double w = std::exp(lse[last][tail]);
                            double mass    = w, weights[4];
                            for (int p = 0; p < 4; ++p) {
                                weights[p] = repeats[p] * std::exp(lse[p][end]);
                                mass += weights[p];
                            }
                            const int r     = i * g.query_heads + h;
                            const double dl = std::abs(logs[r] - std::log(mass));
                            max_lse         = std::isfinite(dl) ? std::max(max_lse, dl) : INFINITY;
                            for (int d = 0; d < g.head_dim; ++d) {
                                double sum = w * ref[last][tail * g.head_dim + d];
                                for (int p = 0; p < 4; ++p) {
                                    sum += weights[p] * ref[p][end * g.head_dim + d];
                                }
                                const double err = std::abs(
                                    bf16_bits_to_float(got[r * g.head_dim + d]) - sum / mass);
                                max_err = std::isfinite(err) ? std::max(max_err, err) : INFINITY;
                            }
                        }
                    }
                }
                CHECK(padding_ok);
                CHECK(max_err < 0.015);
                CHECK(max_lse < 0.015);
            }
        }
    }
}
