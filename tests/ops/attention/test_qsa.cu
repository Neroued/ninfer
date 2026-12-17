#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/qsa.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "common/testing/attention/reference.h"
#include "common/testing/prng.h"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

struct XorShift64 {
    std::uint64_t s;
    explicit XorShift64(std::uint64_t seed) : s(seed ? seed : 1ULL) {}
    float uniform(float lo, float hi) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const double u = static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

void d2h_sync(void* dst, const void* src, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}


AttentionKvFormat make_fmt(context::KvQuantFormat kq, context::KvQuantFormat vq, DType vdt) {
    AttentionKvFormat f{};
    f.k_quant = kq; f.v_quant = vq; f.v_unquantized_dtype = vdt; f.block_tokens = 64;
    return f;
}
AttentionKvFormat fmt_bf16_f16() { return make_fmt(context::KvQuantFormat::None, context::KvQuantFormat::None, DType::FP16); }
AttentionKvFormat fmt_bf16_bf16() { return make_fmt(context::KvQuantFormat::None, context::KvQuantFormat::None, DType::BF16); }
AttentionKvFormat fmt_int8() { return make_fmt(context::KvQuantFormat::Int8Group64F16, context::KvQuantFormat::Int8Group64F16, DType::FP16); }
AttentionKvFormat fmt_fp8() { return make_fmt(context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Fp8Group128Ue8m0, DType::FP16); }
AttentionKvFormat fmt_nvfp4() { return make_fmt(context::KvQuantFormat::Nvfp4Group16Ue4m3, context::KvQuantFormat::Nvfp4Group16Ue4m3, DType::FP16); }
AttentionKvFormat fmt_k8v4() { return make_fmt(context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Nvfp4Group16Ue4m3, DType::FP16); }

std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

struct OwnedPagedMain {
    DeviceBuffer arena;
    DeviceBuffer pt_buf;
    PagedKvTrackView track{};
    std::size_t k_off = 0, v_off = 0, ks_off = 0, vs_off = 0, page_bytes = 0;
    std::vector<std::uint64_t> phys_offs;
};

OwnedPagedMain make_main_track(const DeviceContext& dev, std::int32_t Hkv,
                               const AttentionKvFormat& fmt, std::int32_t num_rows,
                               std::uint32_t max_pages) {
    const std::size_t rows_p = static_cast<std::size_t>(Hkv) * 64U;
    auto data_rb = [&](context::KvQuantFormat q) -> std::size_t {
        switch (q) {
        case context::KvQuantFormat::None:             return 256U * 2U;
        case context::KvQuantFormat::Int8Group64F16:   return 256U;
        case context::KvQuantFormat::Fp8Group128Ue8m0: return 256U;
        case context::KvQuantFormat::Nvfp4Group16Ue4m3: return 128U;
        default: return 0;
        }
    };
    auto sc_rb = [&](context::KvQuantFormat q) -> std::size_t {
        switch (q) {
        case context::KvQuantFormat::Int8Group64F16:   return 4U * 2U;
        case context::KvQuantFormat::Fp8Group128Ue8m0: return 2U;
        case context::KvQuantFormat::Nvfp4Group16Ue4m3: return 16U;
        default: return 0;
        }
    };
    const bool has_sc        = fmt.k_quant != context::KvQuantFormat::None ||
                               fmt.v_quant != context::KvQuantFormat::None;
    const std::size_t k_b    = align256(rows_p * data_rb(fmt.k_quant));
    const std::size_t v_b    = align256(rows_p * data_rb(fmt.v_quant));
    const std::size_t ks_b   = has_sc ? align256(rows_p * sc_rb(fmt.k_quant)) : 0U;
    const std::size_t vs_b   = has_sc ? align256(rows_p * sc_rb(fmt.v_quant)) : 0U;
    const std::size_t pb     = k_b + v_b + ks_b + vs_b;
    const std::uint32_t tot  = static_cast<std::uint32_t>(num_rows) * max_pages;

    DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(tot) * pb);
    if (has_sc) {
        test_poison::poison_u8_ff(arena, cuda_stream_of(dev.execution_view()));
    } else {
        test_poison::poison_bf16_qnan(arena, cuda_stream_of(dev.execution_view()));
    }

    std::vector<std::int32_t> h_pt(tot);
    std::vector<std::uint64_t> phys_offs(tot);
    for (std::uint32_t i = 0; i < tot; ++i) {
        const std::uint32_t phys = tot - 1U - i;
        phys_offs[i]             = static_cast<std::uint64_t>(phys) * pb;
        h_pt[i]                  = static_cast<std::int32_t>(phys_offs[i] >> 8);
    }
    DeviceBuffer pt_buf(dev.device_id(), tot * sizeof(std::int32_t));
    h2d_sync(pt_buf.data(), h_pt.data(), pt_buf.span().bytes);

    auto data_dt = [&](context::KvQuantFormat q, DType unq) {
        switch (q) {
        case context::KvQuantFormat::None:             return unq;
        case context::KvQuantFormat::Int8Group64F16:   return DType::I8;
        case context::KvQuantFormat::Fp8Group128Ue8m0: return DType::FP8_E4M3FN;
        case context::KvQuantFormat::Nvfp4Group16Ue4m3: return DType::U8;
        default: return unq;
        }
    };
    auto sc_dt = [&](context::KvQuantFormat q) {
        return (q == context::KvQuantFormat::Int8Group64F16) ? DType::FP16 : DType::U8;
    };

    PagedKvTrackView tr{};
    tr.arena_base        = arena.span();
    tr.page_table        = Tensor(pt_buf.span(), DType::I32,
                                  {static_cast<std::int32_t>(max_pages), num_rows});
    tr.block_tokens      = 64;
    tr.max_pages_per_seq = max_pages;
    tr.residency         = context::TrackResidency::DeviceResident;
    tr.num_planes        = has_sc ? 4 : 2;
    tr.planes[0] = std::remove_reference_t<decltype(tr.planes[0])>{
        .offset_bytes = 0, .layer_stride_bytes = 0, .dtype = data_dt(fmt.k_quant, DType::BF16),
        .quant = fmt.k_quant, .leading_extent = 256, .head_extent = static_cast<std::uint32_t>(Hkv),
        .layers = 1};
    tr.planes[1] = std::remove_reference_t<decltype(tr.planes[0])>{
        .offset_bytes = k_b, .layer_stride_bytes = 0,
        .dtype = data_dt(fmt.v_quant, fmt.v_unquantized_dtype), .quant = fmt.v_quant,
        .leading_extent = 256, .head_extent = static_cast<std::uint32_t>(Hkv), .layers = 1};
    if (has_sc) {
        tr.planes[2] = std::remove_reference_t<decltype(tr.planes[0])>{
            .offset_bytes = k_b + v_b, .layer_stride_bytes = 0, .dtype = sc_dt(fmt.k_quant),
            .quant = fmt.k_quant, .leading_extent = static_cast<std::uint32_t>(sc_rb(fmt.k_quant)),
            .head_extent = static_cast<std::uint32_t>(Hkv), .layers = 1};
        tr.planes[3] = std::remove_reference_t<decltype(tr.planes[0])>{
            .offset_bytes = k_b + v_b + ks_b, .layer_stride_bytes = 0, .dtype = sc_dt(fmt.v_quant),
            .quant = fmt.v_quant, .leading_extent = static_cast<std::uint32_t>(sc_rb(fmt.v_quant)),
            .head_extent = static_cast<std::uint32_t>(Hkv), .layers = 1};
    }
    return {std::move(arena), std::move(pt_buf), tr, 0, k_b, k_b + v_b, k_b + v_b + ks_b, pb,
            std::move(phys_offs)};
}

struct OwnedIndexBf16 {
    DeviceBuffer arena;
    DeviceBuffer pt_buf;
    PagedKvTrackView track{};
    std::size_t page_bytes = 0;
    std::vector<std::uint64_t> phys_offs;
};

OwnedIndexBf16 make_qsa_index_track(const DeviceContext& dev, std::int32_t num_rows,
                                    std::uint32_t max_pages) {
    const std::size_t pb    = align256(16U * 128U * 2U);
    const std::uint32_t tot = static_cast<std::uint32_t>(num_rows) * max_pages;
    DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(tot) * pb);
    test_poison::poison_bf16_qnan(arena, cuda_stream_of(dev.execution_view()));

    std::vector<std::int32_t> h_pt(tot);
    std::vector<std::uint64_t> phys_offs(tot);
    for (std::uint32_t i = 0; i < tot; ++i) {
        const std::uint32_t phys = tot - 1U - i;
        phys_offs[i]             = static_cast<std::uint64_t>(phys) * pb;
        h_pt[i]                  = static_cast<std::int32_t>(phys_offs[i] >> 8);
    }
    DeviceBuffer pt_buf(dev.device_id(), tot * sizeof(std::int32_t));
    h2d_sync(pt_buf.data(), h_pt.data(), pt_buf.span().bytes);

    PagedKvTrackView tr{};
    tr.arena_base        = arena.span();
    tr.page_table        = Tensor(pt_buf.span(), DType::I32,
                                  {static_cast<std::int32_t>(max_pages), num_rows});
    tr.block_tokens      = 64;
    tr.max_pages_per_seq = max_pages;
    tr.residency         = context::TrackResidency::DeviceResident;
    tr.num_planes        = 1;
    tr.planes[0]         = std::remove_reference_t<decltype(tr.planes[0])>{
        .offset_bytes = 0, .layer_stride_bytes = 0, .dtype = DType::BF16,
        .quant = context::KvQuantFormat::None, .leading_extent = 128, .head_extent = 1, .layers = 1};
    return {std::move(arena), std::move(pt_buf), tr, pb, std::move(phys_offs)};
}

struct OwnedTailState {
    DeviceBuffer arena;
    DeviceBuffer src_buf;
    DeviceBuffer dst_buf;
    QsaTailStateView view{};
    std::size_t img_bytes = 0;
};

OwnedTailState make_tail_state(const DeviceContext& dev, std::int32_t num_seqs,
                               bool invalid_src = false) {
    const std::size_t raw_b  = align256(128U * 3U * 2U);
    const std::size_t rope_b = align256(3U * 4U);
    const std::size_t img_b  = raw_b + rope_b;
    DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(num_seqs) * img_b);
    test_poison::poison_bf16_qnan(arena, cuda_stream_of(dev.execution_view()));

    std::vector<std::int64_t> src(num_seqs), dst(num_seqs);
    for (int s = 0; s < num_seqs; ++s) {
        src[s] = invalid_src ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                             : static_cast<std::int64_t>(s * img_b);
        dst[s] = static_cast<std::int64_t>(s * img_b);
    }
    DeviceBuffer sb(dev.device_id(), num_seqs * 8), db(dev.device_id(), num_seqs * 8);
    h2d_sync(sb.data(), src.data(), sb.span().bytes);
    h2d_sync(db.data(), dst.data(), db.span().bytes);

    QsaTailStateView v{};
    v.state.arena_base  = arena.span();
    v.state.src_offsets = Tensor(sb.span(), DType::I64, {num_seqs});
    v.state.dst_offsets = Tensor(db.span(), DType::I64, {num_seqs});
    v.state.image_bytes = img_b;
    v.state.num_seqs    = num_seqs;
    v.raw_keys_field    = StateFieldSlice{
        .offset_bytes = 0, .layer_stride_bytes = raw_b, .per_layer_bytes = 128U * 3U * 2U,
        .dtype = DType::BF16, .layers = 1};
    v.first_rope_field  = StateFieldSlice{
        .offset_bytes = raw_b, .layer_stride_bytes = rope_b, .per_layer_bytes = 3U * 4U,
        .dtype = DType::I32, .layers = 1};
    v.layer_idx         = 0;
    return {std::move(arena), std::move(sb), std::move(db), v, img_b};
}

// Host-side decoder matching kv_codec.cuh for exact verification of qsa_prepare -> qsa_sparse_gqa!
std::vector<double> decode_main_plane_f64(const OwnedPagedMain& pm, std::int32_t row,
                                          std::int32_t Hkv, std::int32_t total_tokens,
                                          const AttentionKvFormat& fmt, bool is_v) {
    const context::KvQuantFormat q = is_v ? fmt.v_quant : fmt.k_quant;
    const std::size_t d_off        = is_v ? pm.v_off : pm.k_off;
    const std::size_t s_off        = is_v ? pm.vs_off : pm.ks_off;
    const bool is_f16              = is_v && (fmt.v_unquantized_dtype == DType::FP16);
    std::vector<std::uint8_t> h_arena(pm.arena.span().bytes);
    d2h_sync(h_arena.data(), pm.arena.data(), h_arena.size());

    std::vector<double> out(static_cast<std::size_t>(total_tokens) * Hkv * 256, 0.0);
    for (int t = 0; t < total_tokens; ++t) {
        const std::uint32_t pg  = static_cast<std::uint32_t>(t) / 64U;
        const std::uint32_t tp  = static_cast<std::uint32_t>(t) % 64U;
        const std::uint64_t off = pm.phys_offs[static_cast<std::size_t>(row) * pm.track.max_pages_per_seq + pg];
        const std::uint8_t* ptr = h_arena.data() + off;
        for (int h = 0; h < Hkv; ++h) {
            const std::size_t slot = static_cast<std::size_t>(h) * 64U + tp;
            double* dst            = out.data() + (static_cast<std::size_t>(t) * Hkv + h) * 256;
            if (q == context::KvQuantFormat::None) {
                const auto* src = reinterpret_cast<const std::uint16_t*>(ptr + d_off) + slot * 256;
                for (int d = 0; d < 256; ++d) {
                    if (is_f16) {
                        __half_raw hr{}; hr.x = src[d];
                        dst[d] = static_cast<double>(__half2float(__half(hr)));
                    } else {
                        dst[d] = static_cast<double>(bf16_bits_to_float(src[d]));
                    }
                }
            } else if (q == context::KvQuantFormat::Int8Group64F16) {
                const auto* codes = reinterpret_cast<const std::int8_t*>(ptr + d_off) + slot * 256;
                const auto* scs   = reinterpret_cast<const __half*>(ptr + s_off) + slot * 4;
                for (int d = 0; d < 256; ++d) {
                    dst[d] = static_cast<double>(codes[d]) * static_cast<double>(__half2float(scs[d >> 6]));
                }
            } else if (q == context::KvQuantFormat::Fp8Group128Ue8m0) {
                const auto* codes = ptr + d_off + slot * 256;
                const auto* scs   = ptr + s_off + slot * 2;
                for (int d = 0; d < 256; ++d) {
                    __nv_fp8_e4m3 ec;
                    ec.__x = codes[d];
                    const std::uint32_t sb = static_cast<std::uint32_t>(scs[d >> 7]) << 23;
                    float sf               = 0.0F;
                    std::memcpy(&sf, &sb, 4);
                    dst[d] = static_cast<double>(static_cast<float>(ec) * sf);
                }
            } else { // Nvfp4Group16Ue4m3
                const auto* codes = ptr + d_off + slot * 128;
                const auto* scs   = ptr + s_off + slot * 16;
                for (int d = 0; d < 256; ++d) {
                    const std::uint8_t byte = codes[d >> 1];
                    const std::uint8_t nib  = (d & 1) ? (byte >> 4) : (byte & 0x0FU);
                    __nv_fp4_e2m1 ec;
                    ec.__x = nib;
                    __nv_fp8_e4m3 esc;
                    esc.__x = scs[d >> 4];
                    dst[d]  = static_cast<double>(static_cast<float>(ec) * static_cast<float>(esc));
                }
            }
        }
    }
    return out;
}

double max_abs_diff_bf16_vs_f64(const std::vector<std::uint16_t>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double mx = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        mx = std::max(mx, std::abs(static_cast<double>(bf16_bits_to_float(got[i])) - ref[i]));
    }
    return mx;
}

} // namespace

TEST_CASE("qsa_prepare + qsa_tail_extract: multi-step block boundary, 3D M-RoPE, in-place alias, and ragged") {
    if (!common::target_capabilities().has_sparse_attention) { return; }
    DeviceContext dev(0);
    ExecutionView exec = dev.execution_view();
    cudaStream_t stream = cuda_stream_of(exec);

    constexpr int Hq = 16, Hkv = 2, T = 9, B = 2;
    const AttentionKvFormat fmt = fmt_bf16_f16();
    auto main_tr  = make_main_track(dev, Hkv, fmt, B, 8);
    auto index_tr = make_qsa_index_track(dev, B, 8);
    auto tail_a   = make_tail_state(dev, B, false);
    auto tail_b   = make_tail_state(dev, B, false);

    XorShift64 rng(0x954001ULL);
    std::vector<std::uint16_t> h_pq(B * T * Hq * 256), h_pk(B * T * Hkv * 256),
        h_pv(B * T * Hkv * 256), h_piq(B * T * 4 * 128), h_pik(B * T * 128);
    std::vector<std::uint16_t> h_qn(256), h_kn(256), h_iqn(128), h_ikn(128);
    for (auto* v : {&h_pq, &h_pk, &h_pv, &h_piq, &h_pik, &h_qn, &h_kn, &h_iqn, &h_ikn}) {
        for (auto& x : *v) { x = float_to_bf16_bits_rn(rng.uniform(-0.8F, 0.8F)); }
    }

    // Seed tail_a with 2 prior tokens for seq 0 (F0 = 6 -> F0%4=2) and 3 prior tokens for seq 1 (F0 = 3 -> F0%4=3)
    const int F0_arr[B] = {6, 3};
    std::vector<std::vector<std::uint16_t>> h_before_raw(B, std::vector<std::uint16_t>(3 * 128));
    std::vector<std::array<std::int32_t, 3>> h_before_rope(B);
    for (int b = 0; b < B; ++b) {
        for (auto& x : h_before_raw[b]) { x = float_to_bf16_bits_rn(rng.uniform(-0.8F, 0.8F)); }
        h_before_rope[b] = {10 + b, 20 + b, 30 + b};
        h2d_sync(reinterpret_cast<std::uint8_t*>(tail_a.arena.data()) + b * tail_a.img_bytes,
                 h_before_raw[b].data(), h_before_raw[b].size() * 2);
        h2d_sync(reinterpret_cast<std::uint8_t*>(tail_a.arena.data()) + b * tail_a.img_bytes +
                     tail_a.view.first_rope_field.offset_bytes,
                 h_before_rope[b].data(), 12);
    }

    std::vector<std::int32_t> h_pos(B * T), h_valid = {T, 7}, h_trow = {0, 1};
    std::vector<std::int32_t> h_rope(B * 3 * T);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            h_pos[b * T + t] = F0_arr[b] + t;
            for (int ax = 0; ax < 3; ++ax) {
                h_rope[(b * 3 + ax) * T + t] = F0_arr[b] + t + ax * 100;
            }
        }
    }

    DeviceBuffer pq_b(dev.device_id(), h_pq.size() * 2), pk_b(dev.device_id(), h_pk.size() * 2),
        pv_b(dev.device_id(), h_pv.size() * 2), piq_b(dev.device_id(), h_piq.size() * 2),
        pik_b(dev.device_id(), h_pik.size() * 2), qn_b(dev.device_id(), 512),
        kn_b(dev.device_id(), 512), iqn_b(dev.device_id(), 256), ikn_b(dev.device_id(), 256),
        pos_b(dev.device_id(), h_pos.size() * 4), val_b(dev.device_id(), B * 4),
        tr_b(dev.device_id(), B * 4), rope_b(dev.device_id(), h_rope.size() * 4),
        rec_k_b(dev.device_id(), B * T * 128 * 2), rec_r_b(dev.device_id(), B * T * 3 * 4);
    h2d_sync(pq_b.data(), h_pq.data(), pq_b.span().bytes);
    h2d_sync(pk_b.data(), h_pk.data(), pk_b.span().bytes);
    h2d_sync(pv_b.data(), h_pv.data(), pv_b.span().bytes);
    h2d_sync(piq_b.data(), h_piq.data(), piq_b.span().bytes);
    h2d_sync(pik_b.data(), h_pik.data(), pik_b.span().bytes);
    h2d_sync(qn_b.data(), h_qn.data(), 512);
    h2d_sync(kn_b.data(), h_kn.data(), 512);
    h2d_sync(iqn_b.data(), h_iqn.data(), 256);
    h2d_sync(ikn_b.data(), h_ikn.data(), 256);
    h2d_sync(pos_b.data(), h_pos.data(), pos_b.span().bytes);
    h2d_sync(val_b.data(), h_valid.data(), val_b.span().bytes);
    h2d_sync(tr_b.data(), h_trow.data(), tr_b.span().bytes);
    h2d_sync(rope_b.data(), h_rope.data(), rope_b.span().bytes);

    // Test IN-PLACE aliasing for query & index_query!
    Tensor q_t(pq_b.span(), DType::BF16, {256, Hq, T, B});
    Tensor iq_t(piq_b.span(), DType::BF16, {128, 4, T, B});
    QsaProjectionView proj{q_t, Tensor(pk_b.span(), DType::BF16, {256, Hkv, T, B}),
                           Tensor(pv_b.span(), DType::BF16, {256, Hkv, T, B}), iq_t,
                           Tensor(pik_b.span(), DType::BF16, {128, T, B})};
    QsaPrepareParameters params{};
    params.kv.key_norm       = Tensor(kn_b.span(), DType::BF16, {256});
    params.kv.index_key_norm = Tensor(ikn_b.span(), DType::BF16, {128});
    params.query_norm        = Tensor(qn_b.span(), DType::BF16, {256});
    params.index_query_norm  = Tensor(iqn_b.span(), DType::BF16, {128});

    const std::vector<std::int32_t> h_roffs(B, 0);
    DeviceBuffer roff_b(dev.device_id(), B * 4);
    h2d_sync(roff_b.data(), h_roffs.data(), B * 4);
    QsaRawRecordWriteView rec_w{Tensor(rec_k_b.span(), DType::BF16, {128, T, B}),
                                Tensor(rec_r_b.span(), DType::I32, {3, T, B}),
                                Tensor(roff_b.span(), DType::I32, {B})};

    test_poison::poison_bf16_qnan(rec_k_b, stream);
    test_poison::poison_u8_ff(rec_r_b, stream);
    const int live = T + h_valid[1];
    auto prepare = [&] {
        qsa_prepare(proj, params, Tensor(pos_b.span(), DType::I32, {T, B}),
                    Tensor(val_b.span(), DType::I32, {B}), Tensor(tr_b.span(), DType::I32, {B}),
                    Tensor(rope_b.span(), DType::I32, {T, 3, B}), tail_a.view, main_tr.track,
                    index_tr.track, 0, rec_w, q_t, iq_t, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    // No active queries. Raw records and both paged tracks are state, while Q/IQ
    // are dense outputs even in the exact-alias mode.
    CUDA_CHECK(cudaMemsetAsync(val_b.data(), 0, val_b.size(), stream));
    test_poison::poison_bf16_qnan(pq_b, stream);
    test_poison::poison_bf16_qnan(piq_b, stream);
    prepare();
    auto check_words = [](const DeviceBuffer& buf, std::uint16_t expected) {
        std::vector<std::uint16_t> data(buf.size() / 2);
        d2h_sync(data.data(), buf.data(), buf.size());
        CHECK(std::all_of(data.begin(), data.end(), [=](auto x) { return x == expected; }));
    };
    check_words(pq_b, 0);
    check_words(piq_b, 0);
    check_words(main_tr.arena, test_poison::kBf16QuietNaN);
    check_words(index_tr.arena, test_poison::kBf16QuietNaN);
    check_words(rec_k_b, test_poison::kBf16QuietNaN);
    check_words(rec_r_b, 0xFFFF);
    h2d_sync(val_b.data(), h_valid.data(), val_b.size());
    h2d_sync(pq_b.data(), h_pq.data(), live * Hq * 512);
    h2d_sync(piq_b.data(), h_piq.data(), live * 1024);
    test_poison::poison_bf16_qnan(pq_b.data() + live * Hq * 512, (T * B - live) * Hq * 512, stream);
    test_poison::poison_bf16_qnan(piq_b.data() + live * 1024, (T * B - live) * 1024, stream);
    prepare();

    std::vector<std::uint16_t> got_q(h_pq.size()), got_iq(h_piq.size());
    d2h_sync(got_q.data(), pq_b.data(), pq_b.span().bytes);
    d2h_sync(got_iq.data(), piq_b.data(), piq_b.span().bytes);
    CHECK(std::all_of(got_q.begin() + live * Hq * 256, got_q.end(), [](auto x) { return x == 0; }));
    CHECK(std::all_of(got_iq.begin() + live * 512, got_iq.end(), [](auto x) { return x == 0; }));
    std::vector<std::uint8_t> h_idx_arena(index_tr.arena.span().bytes);
    d2h_sync(h_idx_arena.data(), index_tr.arena.data(), h_idx_arena.size());

    for (int b = 0; b < B; ++b) {
        const int U = h_valid[b];
        std::vector<std::int32_t> rope_3d(U * 3);
        for (int t = 0; t < U; ++t) {
            for (int ax = 0; ax < 3; ++ax) { rope_3d[t * 3 + ax] = h_rope[(b * 3 + ax) * T + t]; }
        }
        std::vector<double> ref_q, ref_k, ref_iq, ref_cik;
        reference_qsa_prepare_sequence_f64(
            std::span<const std::uint16_t>(h_pq.data() + b * T * Hq * 256, U * Hq * 256),
            std::span<const std::uint16_t>(h_pk.data() + b * T * Hkv * 256, U * Hkv * 256),
            std::span<const std::uint16_t>(h_pv.data() + b * T * Hkv * 256, U * Hkv * 256),
            std::span<const std::uint16_t>(h_piq.data() + b * T * 4 * 128, U * 4 * 128),
            std::span<const std::uint16_t>(h_pik.data() + b * T * 128, U * 128), h_qn, h_kn, h_iqn,
            h_ikn, rope_3d, h_before_raw[b], h_before_rope[b], F0_arr[b], U, Hq, Hkv, 1e-6F, 1e7F,
            ref_q, ref_k, ref_iq, ref_cik);

        std::vector<std::uint16_t> gq(got_q.begin() + b * T * Hq * 256,
                                      got_q.begin() + (b * T + U) * Hq * 256);
        std::vector<std::uint16_t> giq(got_iq.begin() + b * T * 4 * 128,
                                       got_iq.begin() + (b * T + U) * 4 * 128);
        CHECK(max_abs_diff_bf16_vs_f64(gq, ref_q) < 0.03);
        CHECK(max_abs_diff_bf16_vs_f64(giq, ref_iq) < 0.03);

        // Verify completed compressed index keys in index_tr!
        const int g_begin = F0_arr[b] / 4;
        const int g_end   = (F0_arr[b] + U) / 4;
        for (int g = g_begin; g < g_end; ++g) {
            const std::uint64_t off =
                index_tr.phys_offs[static_cast<std::size_t>(b) * index_tr.track.max_pages_per_seq +
                                   static_cast<std::uint32_t>(g / 16)];
            const auto* got_ik =
                reinterpret_cast<const std::uint16_t*>(h_idx_arena.data() + off) + (g % 16) * 128;
            std::vector<std::uint16_t> gik(got_ik, got_ik + 128);
            std::vector<double> rik(ref_cik.begin() + (g - g_begin) * 128,
                                    ref_cik.begin() + (g - g_begin + 1) * 128);
            CHECK(max_abs_diff_bf16_vs_f64(gik, rik) < 0.03);
        }
    }

    // Verify qsa_tail_extract (both CoW tail_a -> tail_b AND in-place tail_a -> tail_a!)
    const std::vector<std::int32_t> h_base = {F0_arr[0], F0_arr[1]};
    const std::vector<std::int32_t> h_acc  = {5, 6}; // F1 = {11 (r=3), 9 (r=1)}
    DeviceBuffer base_b(dev.device_id(), B * 4), acc_b(dev.device_id(), B * 4);
    h2d_sync(base_b.data(), h_base.data(), B * 4);
    h2d_sync(acc_b.data(), h_acc.data(), B * 4);

    QsaRawRecordReadView rec_r{Tensor(rec_k_b.span(), DType::BF16, {128, T, B}),
                               Tensor(rec_r_b.span(), DType::I32, {3, T, B}),
                               Tensor(base_b.span(), DType::I32, {B}),
                               Tensor(val_b.span(), DType::I32, {B})};

    // CoW extraction
    qsa_tail_extract(tail_a.view, rec_r, Tensor(acc_b.span(), DType::I32, {B}), tail_b.view,
                     Tensor{}, exec);
    // In-place extraction (must be bit-identical to CoW!)
    qsa_tail_extract(tail_a.view, rec_r, Tensor(acc_b.span(), DType::I32, {B}), tail_a.view,
                     Tensor{}, exec);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> h_tb(tail_b.arena.span().bytes), h_ta(tail_a.arena.span().bytes);
    d2h_sync(h_tb.data(), tail_b.arena.data(), h_tb.size());
    d2h_sync(h_ta.data(), tail_a.arena.data(), h_ta.size());
    CHECK(h_ta == h_tb); // In-place 100% bit-identical to CoW!

    std::vector<std::uint16_t> h_rec_k(B * T * 128);
    std::vector<std::int32_t> h_rec_r(B * T * 3);
    d2h_sync(h_rec_k.data(), rec_k_b.data(), rec_k_b.span().bytes);
    d2h_sync(h_rec_r.data(), rec_r_b.data(), rec_r_b.span().bytes);
    CHECK(std::all_of(h_rec_k.begin() + live * 128, h_rec_k.end(),
                      [](auto x) { return x == test_poison::kBf16QuietNaN; }));
    CHECK(std::all_of(h_rec_r.begin() + live * 3, h_rec_r.end(), [](auto x) { return x == -1; }));

    for (int b = 0; b < B; ++b) {
        std::vector<std::uint16_t> ref_raw;
        std::array<std::int32_t, 3> ref_rp{};
        reference_qsa_tail_extract(
            h_before_raw[b], h_before_rope[b],
            std::span<const std::uint16_t>(h_rec_k.data() + b * T * 128, T * 128),
            std::span<const std::int32_t>(h_rec_r.data() + b * T * 3, T * 3), h_base[b], h_acc[b],
            ref_raw, ref_rp);
        const auto* got_raw =
            reinterpret_cast<const std::uint16_t*>(h_tb.data() + b * tail_b.img_bytes);
        const auto* got_rp = reinterpret_cast<const std::int32_t*>(
            h_tb.data() + b * tail_b.img_bytes + tail_b.view.first_rope_field.offset_bytes);
        for (std::size_t i = 0; i < ref_raw.size(); ++i) { CHECK(got_raw[i] == ref_raw[i]); }
        for (int ax = 0; ax < 3; ++ax) { CHECK(got_rp[ax] == ref_rp[ax]); }
    }

    // A compact batch with an empty first segment. Tail extraction must retain
    // its prior image, and the second segment starts at column zero.
    constexpr int N = 3;
    const int cu[] = {0, 0, N};
    const int pos[] = {0, 1, 2};
    DeviceBuffer cu_b(dev.device_id(), sizeof(cu));
    h2d_sync(cu_b.data(), cu, sizeof(cu));
    h2d_sync(pos_b.data(), pos, sizeof(pos));
    RaggedBatchView rb{Tensor(cu_b.span(), DType::I32, {B + 1}),
                       Tensor(tr_b.span(), DType::I32, {B}), Tensor(pos_b.span(), DType::I32, {N}),
                       B, N, N};
    QsaKvProjectionView kv{Tensor(pk_b.span(), DType::BF16, {256, Hkv, N}),
                           Tensor(pv_b.span(), DType::BF16, {256, Hkv, N}),
                           Tensor(pik_b.span(), DType::BF16, {128, N})};
    QsaRawRecordWriteView records{Tensor(rec_k_b.span(), DType::BF16, {128, N}),
                                  Tensor(rec_r_b.span(), DType::I32, {3, N}), {}};
    test_poison::poison_bf16_qnan(rec_k_b, stream);
    test_poison::poison_u8_ff(rec_r_b, stream);
    test_poison::poison_bf16_qnan(tail_b.arena, stream);
    qsa_prepare_kv(kv, params.kv, rb, rb.positions, tail_a.view, main_tr.track, index_tr.track,
                   0, records, exec);
    qsa_tail_extract(tail_a.view, records.raw_keys, records.rope_positions, rb, tail_b.view, exec);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d2h_sync(h_tb.data(), tail_b.arena.data(), h_tb.size());
    CHECK(std::equal(h_ta.begin(), h_ta.begin() + tail_a.img_bytes, h_tb.begin()));
    CHECK(std::memcmp(h_tb.data() + tail_b.img_bytes, h_pik.data(), N * 128 * 2) == 0);
}

namespace {

void exercise_qsa_schedule(const DeviceContext& dev, const ExecutionView& exec,
                           const PagedKvTrackView& track, const AttentionKvFormat& fmt,
                           const std::vector<double>& k, const std::vector<double>& v, int ratio,
                           int batch, const std::vector<int>& lengths, int width = 1) {
    const bool ragged = !lengths.empty();
    const int S       = ragged ? static_cast<int>(lengths.size()) : batch;
    std::vector<int> cu(S + 1), rows(S);
    for (int s = 0; s < S; ++s) {
        cu[s + 1] = cu[s] + (ragged ? lengths[s] : width);
        rows[s]   = s % 2;
    }
    const int Q = cu.back();
    const int T = ragged ? Q : width;
    const int B = ragged ? 1 : batch;
    const AttentionHeadGeometry g{256, ratio * 2, 2};
    const int stride    = g.query_heads * 256;
    const int device    = dev.device_id();
    const int sms       = dev.multiprocessor_count();
    cudaStream_t stream = cuda_stream_of(exec);
    XorShift64 rng(733);
    std::vector<std::uint16_t> query(Q * stride), gate(query.size()), got(query.size());
    for (auto& x : query) { x = float_to_bf16_bits_rn(rng.uniform(-0.8F, 0.8F)); }
    for (auto& x : gate) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }
    std::vector<int> ids(Q * 512), counts(Q), positions(Q), valid(B);
    for (int q = 0; q < Q; ++q) {
        for (int i = 0; i < 512; ++i) { ids[q * 512 + i] = 2 * i + (q & 1); }
    }
    const auto capacity =
        ragged ? qsa_sparse_gqa_ragged_workspace_capacity_bytes(g, fmt, 1, Q, 1, S, sms)
               : qsa_sparse_gqa_workspace_capacity_bytes(g, fmt, B, T, T, sms);
    DeviceBuffer backing(device, std::max<std::size_t>(256, capacity));
    WorkspaceArena workspace(backing.span());
    DeviceBuffer qb(device, query.size() * 2), gb(device, gate.size() * 2),
        ob(device, got.size() * 2), ib(device, ids.size() * 4), cb(device, Q * 4),
        pb(device, Q * 4), vb(device, B * 4), rb(device, S * 4), ub(device, (S + 1) * 4);
    auto upload = [](DeviceBuffer& dst, const auto& data) {
        h2d_sync(dst.data(), data.data(), dst.span().bytes);
    };
    upload(qb, query);
    upload(gb, gate);
    upload(ib, ids);
    upload(rb, rows);
    upload(ub, cu);
    Tensor qt(qb.span(), DType::BF16, {256, g.query_heads, T, B});
    Tensor gt(gb.span(), DType::BF16, {256, g.query_heads, T, B});
    Tensor out(ob.span(), DType::BF16, {256, g.query_heads, T, B});
    Tensor pt(pb.span(), DType::I32, {T, B});
    Tensor rt(rb.span(), DType::I32, {S});
    SparseBlockSelection sel{Tensor(ib.span(), DType::I32, {512, T, B}),
                             Tensor(cb.span(), DType::I32, {T, B})};

    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (ragged) {
        RaggedBatchView view{};
        view.cu_seqlens   = Tensor(ub.span(), DType::I32, {S + 1});
        view.table_rows   = rt;
        view.positions    = pt;
        view.num_seqs     = S;
        view.total_tokens = Q;
        view.max_seqlen   = *std::max_element(lengths.begin(), lengths.end());
        qsa_sparse_gqa(qt, gt, track, 0, view, sel, g, workspace, out, exec);
    } else {
        qsa_sparse_gqa(qt, gt, track, 0, pt, Tensor(vb.span(), DType::I32, {B}), rt, sel, g,
                       workspace, out, exec);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
    for (int step = 0; step < (ragged || width > 1 ? 1 : 5); ++step) {
        INFO("ratio=", ratio, " Q=", Q, " step=", step);
        std::fill(valid.begin(), valid.end(), 1);
        for (int s = 0; s < S; ++s) {
            for (int q = cu[s]; q < cu[s + 1]; ++q) {
                positions[q] = 65536 - cu[s + 1] + q;
                counts[q]    = 512;
                if (ragged) { continue; }
                if (width > 1) {
                    const int active[] = {0, 1, 3, width};
                    valid[s] = active[s % 4];
                    counts[q] = 16;
                    continue;
                }
                if (step < 2 && q >= (B == 16 ? 2 : 16)) {
                    counts[q] = step == 0 ? 16 : 0;
                    valid[q]  = step == 0;
                } else if (step == 2) {
                    constexpr int sizes[] = {0, 8, 64, 512};
                    counts[q]             = sizes[q % 4];
                    valid[q]              = q % 9 != 3;
                    positions[q]          = q % 11 == 1 ? -1 : 65535 - q % 4;
                } else if (step == 3) {
                    counts[q] = 64;
                } else if (step == 4) {
                    valid[q] = 0;
                }
            }
        }
        upload(pb, positions);
        upload(cb, counts);
        upload(vb, valid);
        test_poison::poison_bf16_qnan(ob, stream);
        test_poison::poison_u8_ff(backing, stream);
        CUDA_CHECK(cudaGraphLaunch(replay, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        d2h_sync(got.data(), ob.data(), ob.span().bytes);
        for (int s = 0; s < S; ++s) {
            for (int q = cu[s]; q < cu[s + 1]; ++q) {
                CAPTURE(q);
                const auto actual = std::span(got).subspan(q * stride, stride);
                if (!ragged && q - cu[s] >= valid[s]) {
                    CHECK(std::all_of(actual.begin(), actual.end(),
                                      [](auto x) { return x == 0; }));
                    continue;
                }
                if (positions[q] < 0 || (!counts[q] && (positions[q] + 1) % 4 == 0)) {
                    CHECK(std::all_of(actual.begin(), actual.end(), [](auto x) { return x == 0; }));
                    continue;
                }
                // Sample both ends of every long segment, including both sides of each seam.
                if (ragged && q - cu[s] >= 2 && cu[s + 1] - q > 2 && q % 257) { continue; }
                // Each table row repeats its own 4096-token prefix. Translate logical
                // addresses back into the decoded physical history for the FP64 reference.
                std::vector<int> blocks(counts[q]);
                for (int i = 0; i < counts[q]; ++i) {
                    blocks[i] = rows[s] * 1024 + ids[q * 512 + i];
                }
                const int pos = rows[s] * 4096 + positions[q] % 4096;
                std::vector<double> ref;
                reference_qsa_sparse_gqa_query_f64(
                    std::span(query).subspan(q * stride, stride),
                    std::span(gate).subspan(q * stride, stride), k, v, pos, blocks, g,
                    fmt.k_quant != context::KvQuantFormat::None,
                    fmt.v_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3, ref);
                double err = 0;
                for (int i = 0; i < stride; ++i) {
                    const double delta = std::abs(bf16_bits_to_float(actual[i]) - ref[i]);
                    if (!std::isfinite(delta)) { FAIL("nonfinite attention result"); }
                    err = std::max(err, delta);
                }
                CHECK(err < 0.02);
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(replay));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

} // namespace

TEST_CASE("qsa_sparse_gqa: all 6 KV codecs, GqaRatio {4,6,8,12} + generic G=2/3, Decode Split-D, "
          "Prefill union8/sub4/fallback, Ragged, and Graph") {
    if (!common::target_capabilities().has_sparse_attention) { return; }
    DeviceContext dev(0);
    ExecutionView exec = dev.execution_view();
    cudaStream_t stream = cuda_stream_of(exec);
    const int sms = dev.multiprocessor_count();

    const std::vector<AttentionKvFormat> codecs = {
        fmt_bf16_f16(),
        fmt_bf16_bf16(),
        fmt_int8(),
        fmt_fp8(),
        fmt_nvfp4(),
        fmt_k8v4(),
    };

    // 1. Decode Split-D across ALL 6 codecs (G=8, Qwen4-35B geometry Hq=16, Hkv=2)
    //    using qsa_prepare_kv -> qsa_sparse_gqa end-to-end!
    for (std::size_t ci = 0; ci < codecs.size(); ++ci) {
        const auto& fmt = codecs[ci];
        const AttentionHeadGeometry geom{.head_dim = 256, .query_heads = 16, .kv_heads = 2};
        constexpr int L     = 8192; // Two independent 4096-token histories.
        constexpr int K_SEL = 40;
        auto main_tr        = make_main_track(dev, geom.kv_heads, fmt, 1, L / 64);
        auto index_tr       = make_qsa_index_track(dev, 1, L / 64);
        auto tail_st  = make_tail_state(dev, 1, true);

        XorShift64 rng(0x5000ULL + ci * 17ULL);
        std::vector<std::uint16_t> h_pk(L * geom.kv_heads * 256), h_pv(L * geom.kv_heads * 256),
            h_pik(L * 128), h_kn(256), h_ikn(128);
        for (auto* v : {&h_pk, &h_pv, &h_pik, &h_kn, &h_ikn}) {
            for (auto& x : *v) { x = float_to_bf16_bits_rn(rng.uniform(-0.7F, 0.7F)); }
        }
        std::vector<std::int32_t> h_pos(L), h_trow = {0};
        for (int i = 0; i < L; ++i) { h_pos[i] = i; }

        DeviceBuffer pk_b(dev.device_id(), h_pk.size() * 2), pv_b(dev.device_id(), h_pv.size() * 2),
            pik_b(dev.device_id(), h_pik.size() * 2), kn_b(dev.device_id(), 512),
            ikn_b(dev.device_id(), 256), pos_b(dev.device_id(), L * 4), tr_b(dev.device_id(), 4);
        h2d_sync(pk_b.data(), h_pk.data(), pk_b.span().bytes);
        h2d_sync(pv_b.data(), h_pv.data(), pv_b.span().bytes);
        h2d_sync(pik_b.data(), h_pik.data(), pik_b.span().bytes);
        h2d_sync(kn_b.data(), h_kn.data(), 512);
        h2d_sync(ikn_b.data(), h_ikn.data(), 256);
        h2d_sync(pos_b.data(), h_pos.data(), pos_b.span().bytes);
        h2d_sync(tr_b.data(), h_trow.data(), 4);

        QsaKvProjectionView kvp{Tensor(pk_b.span(), DType::BF16, {256, geom.kv_heads, L, 1}),
                                Tensor(pv_b.span(), DType::BF16, {256, geom.kv_heads, L, 1}),
                                Tensor(pik_b.span(), DType::BF16, {128, L, 1})};
        QsaKvPrepareParameters kv_params{};
        kv_params.key_norm       = Tensor(kn_b.span(), DType::BF16, {256});
        kv_params.index_key_norm = Tensor(ikn_b.span(), DType::BF16, {128});

        qsa_prepare_kv(kvp, kv_params, Tensor(pos_b.span(), DType::I32, {L, 1}), Tensor{},
                       Tensor(tr_b.span(), DType::I32, {1}),
                       Tensor(pos_b.span(), DType::I32, {L, 1, 1}), tail_st.view, main_tr.track,
                       index_tr.track, 0, QsaRawRecordWriteView{}, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Decode actual stored KV planes into FP64 so our reference checks EXACT sparse_gqa accuracy
        // (independent of quantization noise, testing Hadamard-K, Hadamard-V, softmax, sigmoid gate!)
        const auto hist_k = decode_main_plane_f64(main_tr, 0, geom.kv_heads, L, fmt, false);
        const auto hist_v = decode_main_plane_f64(main_tr, 0, geom.kv_heads, L, fmt, true);

        std::vector<std::uint16_t> h_q(geom.query_heads * 256), h_gate(geom.query_heads * 256);
        for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-0.8F, 0.8F)); }
        for (auto& x : h_gate) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }

        std::vector<std::int32_t> h_bids(512, 0);
        for (int i = 0; i < K_SEL; ++i) { h_bids[i] = (i * 7) % 48; }
        // Make distinct!
        for (int i = 0; i < K_SEL; ++i) { h_bids[i] = (i * 5) % 48; }
        // Wait: gcd(5, 48) == 1 -> guaranteed 40 distinct blocks in [0..47]!
        const std::int32_t q_pos = 194; // 48 complete blocks + 3 tail tokens
        const std::int32_t q_cnt = K_SEL;

        DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), g_b(dev.device_id(), h_gate.size() * 2),
            o_b(dev.device_id(), h_q.size() * 2), qp_b(dev.device_id(), 4),
            ids_b(dev.device_id(), 512 * 4), cnt_b(dev.device_id(), 4);
        h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
        h2d_sync(g_b.data(), h_gate.data(), g_b.span().bytes);
        h2d_sync(qp_b.data(), &q_pos, 4);
        h2d_sync(ids_b.data(), h_bids.data(), 512 * 4);
        h2d_sync(cnt_b.data(), &q_cnt, 4);

        const std::size_t ws_b = qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, 1, 1, 1, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
        test_poison::poison_u8_ff(ws_buf, stream);
        test_poison::poison_bf16_qnan(o_b, stream);
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, 1, 1}),
                                 Tensor(cnt_b.span(), DType::I32, {1, 1})};
        Tensor out_t(o_b.span(), DType::BF16, {256, geom.query_heads, 1, 1});

        qsa_sparse_gqa(Tensor(q_b.span(), DType::BF16, {256, geom.query_heads, 1, 1}),
                       Tensor(g_b.span(), DType::BF16, {256, geom.query_heads, 1, 1}),
                       main_tr.track, 0, Tensor(qp_b.span(), DType::I32, {1, 1}), Tensor{},
                       Tensor(tr_b.span(), DType::I32, {1}), sel, geom, ws, out_t, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::uint16_t> got_o(h_q.size());
        d2h_sync(got_o.data(), o_b.data(), o_b.span().bytes);

        const bool had_k = (fmt.k_quant != context::KvQuantFormat::None);
        const bool had_v = (fmt.v_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3);
        std::vector<double> ref_o;
        reference_qsa_sparse_gqa_query_f64(
            h_q, h_gate, hist_k, hist_v, q_pos,
            std::span<const std::int32_t>(h_bids.data(), K_SEL), geom, had_k, had_v, ref_o);
        const double err = max_abs_diff_bf16_vs_f64(got_o, ref_o);
        INFO("Codec idx=", ci, " max_err=", err);
        CHECK(err < 0.02);

        // Repeat the physical prefix in a logical 64K page table. The two rows are
        // disjoint so an erroneous cross-sequence tile changes the actual answers.
        std::vector<int> pages(2 * 1024);
        for (int j = 0; j < 2048; ++j) {
            pages[j] = static_cast<int>(main_tr.phys_offs[(j / 1024) * 64 + j % 64] >> 8);
        }
        DeviceBuffer table(dev.device_id(), pages.size() * 4);
        h2d_sync(table.data(), pages.data(), table.span().bytes);
        auto track              = main_tr.track;
        track.page_table        = Tensor(table.span(), DType::I32, {1024, 2});
        track.max_pages_per_seq = 1024;
        for (int ratio : {2, 4, 6, 8, 12}) {
            exercise_qsa_schedule(dev, exec, track, fmt, hist_k, hist_v, ratio, 1,
                                  {257, 5, 259, 1, 261, 3, 247, 1});
        }
        if (fmt.k_quant == context::KvQuantFormat::Fp8Group128Ue8m0 && !had_v) {
            std::vector<int> mixed(16, 1);
            mixed[0] = 1024;
            exercise_qsa_schedule(dev, exec, track, fmt, hist_k, hist_v, 8, 1, mixed);
            for (int ratio : {3, 4, 8}) {
                exercise_qsa_schedule(dev, exec, track, fmt, hist_k, hist_v, ratio, 4, {}, 4);
            }
            for (int b : {1, 16, 128, 256, 273}) {
                exercise_qsa_schedule(dev, exec, track, fmt, hist_k, hist_v, 8, b, {});
            }
        }
    }

    // Preserve the short non-Union path and exercise direct Union output at L=128.
    struct Shape {
        int G, T, L;
        bool k8v4 = false;
    };

    for (const auto [G, T, L, k8v4] :
         {Shape{3, 16, 129}, Shape{4, 16, 129}, Shape{6, 16, 129}, Shape{8, 16, 129, true},
          Shape{12, 16, 129}, Shape{3, 64, 128}, Shape{4, 64, 128}, Shape{6, 64, 128},
          Shape{8, 16, 129}, Shape{8, 64, 129}, Shape{8, 64, 129, true}, Shape{12, 64, 128}}) {
        const AttentionHeadGeometry geom{.head_dim = 256, .query_heads = G * 2, .kv_heads = 2};
        const AttentionKvFormat fmt = k8v4 ? fmt_k8v4() : fmt_fp8();
        auto main_tr  = make_main_track(dev, geom.kv_heads, fmt, 1, 4);
        auto index_tr = make_qsa_index_track(dev, 1, 4);
        auto tail_st  = make_tail_state(dev, 1, true);

        XorShift64 rng(0x7000ULL + static_cast<std::uint64_t>(G) * 31ULL);
        std::vector<std::uint16_t> h_pk(L * geom.kv_heads * 256), h_pv(L * geom.kv_heads * 256),
            h_pik(L * 128), h_kn(256), h_ikn(128);
        for (auto* v : {&h_pk, &h_pv, &h_pik, &h_kn, &h_ikn}) {
            for (auto& x : *v) { x = float_to_bf16_bits_rn(rng.uniform(-0.7F, 0.7F)); }
        }
        std::vector<std::int32_t> h_pos_all(L), h_trow = {0};
        for (int i = 0; i < L; ++i) { h_pos_all[i] = i; }

        DeviceBuffer pk_b(dev.device_id(), h_pk.size() * 2), pv_b(dev.device_id(), h_pv.size() * 2),
            pik_b(dev.device_id(), h_pik.size() * 2), kn_b(dev.device_id(), 512),
            ikn_b(dev.device_id(), 256), pos_all_b(dev.device_id(), L * 4), tr_b(dev.device_id(), 4);
        h2d_sync(pk_b.data(), h_pk.data(), pk_b.span().bytes);
        h2d_sync(pv_b.data(), h_pv.data(), pv_b.span().bytes);
        h2d_sync(pik_b.data(), h_pik.data(), pik_b.span().bytes);
        h2d_sync(kn_b.data(), h_kn.data(), 512);
        h2d_sync(ikn_b.data(), h_ikn.data(), 256);
        h2d_sync(pos_all_b.data(), h_pos_all.data(), pos_all_b.span().bytes);
        h2d_sync(tr_b.data(), h_trow.data(), 4);

        QsaKvProjectionView kvp{Tensor(pk_b.span(), DType::BF16, {256, geom.kv_heads, L, 1}),
                                Tensor(pv_b.span(), DType::BF16, {256, geom.kv_heads, L, 1}),
                                Tensor(pik_b.span(), DType::BF16, {128, L, 1})};
        QsaKvPrepareParameters kv_params{};
        kv_params.key_norm       = Tensor(kn_b.span(), DType::BF16, {256});
        kv_params.index_key_norm = Tensor(ikn_b.span(), DType::BF16, {128});
        qsa_prepare_kv(kvp, kv_params, Tensor(pos_all_b.span(), DType::I32, {L, 1}), Tensor{},
                       Tensor(tr_b.span(), DType::I32, {1}),
                       Tensor(pos_all_b.span(), DType::I32, {L, 1, 1}), tail_st.view, main_tr.track,
                       index_tr.track, 0, QsaRawRecordWriteView{}, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto hist_k = decode_main_plane_f64(main_tr, 0, geom.kv_heads, L, fmt, false);
        const auto hist_v = decode_main_plane_f64(main_tr, 0, geom.kv_heads, L, fmt, true);

        std::vector<std::uint16_t> h_q(T * geom.query_heads * 256),
            h_gate(T * geom.query_heads * 256);
        for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-0.8F, 0.8F)); }
        for (auto& x : h_gate) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }

        std::vector<std::int32_t> h_qpos(T), h_cnt(T), h_bids(T * 512, 0);
        for (int t = 0; t < T; ++t) {
            h_qpos[t]     = L - T + t;
            const int C_t = (h_qpos[t] + 1) / 4;
            h_cnt[t]      = std::min(20, C_t);
            for (int i = 0; i < h_cnt[t]; ++i) { h_bids[t * 512 + i] = (i + t) % C_t; }
        }

        DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), g_b(dev.device_id(), h_gate.size() * 2),
            o_b(dev.device_id(), h_q.size() * 2), qp_b(dev.device_id(), T * 4),
            ids_b(dev.device_id(), T * 512 * 4), cnt_b(dev.device_id(), T * 4);
        h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
        h2d_sync(g_b.data(), h_gate.data(), g_b.span().bytes);
        h2d_sync(qp_b.data(), h_qpos.data(), qp_b.span().bytes);
        h2d_sync(ids_b.data(), h_bids.data(), ids_b.span().bytes);
        h2d_sync(cnt_b.data(), h_cnt.data(), cnt_b.span().bytes);

        const std::size_t ws_b = qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, 1, 1, T, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
        test_poison::poison_u8_ff(ws_buf, stream);
        test_poison::poison_bf16_qnan(o_b, stream);
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, T, 1}),
                                 Tensor(cnt_b.span(), DType::I32, {T, 1})};
        Tensor out_t(o_b.span(), DType::BF16, {256, geom.query_heads, T, 1});

        // Capture and replay via CUDA Graph!
        cudaGraph_t graph{};
        cudaGraphExec_t graph_exec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        qsa_sparse_gqa(Tensor(q_b.span(), DType::BF16, {256, geom.query_heads, T, 1}),
                       Tensor(g_b.span(), DType::BF16, {256, geom.query_heads, T, 1}),
                       main_tr.track, 0, Tensor(qp_b.span(), DType::I32, {T, 1}), Tensor{},
                       Tensor(tr_b.span(), DType::I32, {1}), sel, geom, ws, out_t, exec);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        std::vector<std::uint16_t> got_o(h_q.size());
        d2h_sync(got_o.data(), o_b.data(), o_b.span().bytes);
        const bool had_k = (fmt.k_quant != context::KvQuantFormat::None);
        const bool had_v = (fmt.v_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3);

        for (int t = 0; t < T; ++t) {
            std::vector<double> ref_o;
            reference_qsa_sparse_gqa_query_f64(
                std::span<const std::uint16_t>(h_q.data() + t * geom.query_heads * 256,
                                               geom.query_heads * 256),
                std::span<const std::uint16_t>(h_gate.data() + t * geom.query_heads * 256,
                                               geom.query_heads * 256),
                hist_k, hist_v, h_qpos[t],
                std::span<const std::int32_t>(h_bids.data() + t * 512, h_cnt[t]), geom, had_k,
                had_v, ref_o);
            std::vector<std::uint16_t> gt(got_o.begin() + t * geom.query_heads * 256,
                                          got_o.begin() + (t + 1) * geom.query_heads * 256);
            const double err = max_abs_diff_bf16_vs_f64(gt, ref_o);
            INFO("G=", G, " t=", t, " max_err=", err);
            CHECK(err < 0.02);
        }
    }
}

TEST_CASE("qsa_sparse_gqa: multi-split K=512 decode, Sub4/Fallback prefill overflow, and Ragged prepare/tail/gqa") {
    if (!common::target_capabilities().has_sparse_attention) { return; }
    DeviceContext dev(0);
    ExecutionView exec  = dev.execution_view();
    cudaStream_t stream = cuda_stream_of(exec);
    const int sms       = dev.multiprocessor_count();

    {
        const AttentionHeadGeometry geom{.head_dim = 256, .query_heads = 16, .kv_heads = 2};
        const AttentionKvFormat fmt = fmt_k8v4();
        constexpr int L             = 16385; // Eight disjoint 512-block rows plus a tail.
        auto main_tr                = make_main_track(dev, geom.kv_heads, fmt, 1, 257);
        auto index_tr               = make_qsa_index_track(dev, 1, 257);
        auto tail_st  = make_tail_state(dev, 1, true);

        XorShift64 rng(0x5B4FBULL);
        std::vector<std::uint16_t> h_pk(L * geom.kv_heads * 256), h_pv(L * geom.kv_heads * 256),
            h_pik(L * 128), h_kn(256), h_ikn(128);
        for (auto* v : {&h_pk, &h_pv, &h_pik, &h_kn, &h_ikn}) {
            for (auto& x : *v) { x = float_to_bf16_bits_rn(rng.uniform(-0.6F, 0.6F)); }
        }
        std::vector<std::int32_t> h_pos_all(L), h_trow = {0};
        for (int i = 0; i < L; ++i) { h_pos_all[i] = i; }

        DeviceBuffer pk_b(dev.device_id(), h_pk.size() * 2), pv_b(dev.device_id(), h_pv.size() * 2),
            pik_b(dev.device_id(), h_pik.size() * 2), kn_b(dev.device_id(), 512),
            ikn_b(dev.device_id(), 256), pos_all_b(dev.device_id(), L * 4), tr_b(dev.device_id(), 4);
        h2d_sync(pk_b.data(), h_pk.data(), pk_b.span().bytes);
        h2d_sync(pv_b.data(), h_pv.data(), pv_b.span().bytes);
        h2d_sync(pik_b.data(), h_pik.data(), pik_b.span().bytes);
        h2d_sync(kn_b.data(), h_kn.data(), 512);
        h2d_sync(ikn_b.data(), h_ikn.data(), 256);
        h2d_sync(pos_all_b.data(), h_pos_all.data(), pos_all_b.span().bytes);
        h2d_sync(tr_b.data(), h_trow.data(), 4);

        QsaKvProjectionView kvp{Tensor(pk_b.span(), DType::BF16, {256, geom.kv_heads, L, 1}),
                                Tensor(pv_b.span(), DType::BF16, {256, geom.kv_heads, L, 1}),
                                Tensor(pik_b.span(), DType::BF16, {128, L, 1})};
        QsaKvPrepareParameters kv_params{};
        kv_params.key_norm       = Tensor(kn_b.span(), DType::BF16, {256});
        kv_params.index_key_norm = Tensor(ikn_b.span(), DType::BF16, {128});
        qsa_prepare_kv(kvp, kv_params, Tensor(pos_all_b.span(), DType::I32, {L, 1}), Tensor{},
                       Tensor(tr_b.span(), DType::I32, {1}),
                       Tensor(pos_all_b.span(), DType::I32, {L, 1, 1}), tail_st.view, main_tr.track,
                       index_tr.track, 0, QsaRawRecordWriteView{}, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto hist_k = decode_main_plane_f64(main_tr, 0, geom.kv_heads, L, fmt, false);
        const auto hist_v = decode_main_plane_f64(main_tr, 0, geom.kv_heads, L, fmt, true);

        // 1) Multi-split Decode (B=1, T=1, K_SEL=512 -> 513 blocks -> eff_splits = 16 + PDL merge!)
        {
            std::vector<std::uint16_t> h_q(geom.query_heads * 256), h_g(geom.query_heads * 256);
            for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-0.7F, 0.7F)); }
            for (auto& x : h_g) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }
            std::vector<std::int32_t> h_bids(512);
            for (int i = 0; i < 512; ++i) { h_bids[i] = i * 2 + 1; }
            const std::int32_t qp = L - 1, qc = 512;
            DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), g_b(dev.device_id(), h_g.size() * 2),
                o_b(dev.device_id(), h_q.size() * 2), qp_b(dev.device_id(), 4),
                ids_b(dev.device_id(), 512 * 4), cnt_b(dev.device_id(), 4);
            h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
            h2d_sync(g_b.data(), h_g.data(), g_b.span().bytes);
            h2d_sync(qp_b.data(), &qp, 4);
            h2d_sync(ids_b.data(), h_bids.data(), 512 * 4);
            h2d_sync(cnt_b.data(), &qc, 4);

            const std::size_t ws_b = qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, 1, 1, 1, sms);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
            test_poison::poison_u8_ff(ws_buf, stream);
            test_poison::poison_bf16_qnan(o_b, stream);
            WorkspaceArena ws(ws_buf.span());
            SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, 1, 1}),
                                     Tensor(cnt_b.span(), DType::I32, {1, 1})};
            Tensor out_t(o_b.span(), DType::BF16, {256, geom.query_heads, 1, 1});
            qsa_sparse_gqa(Tensor(q_b.span(), DType::BF16, {256, geom.query_heads, 1, 1}),
                           Tensor(g_b.span(), DType::BF16, {256, geom.query_heads, 1, 1}),
                           main_tr.track, 0, Tensor(qp_b.span(), DType::I32, {1, 1}), Tensor{},
                           Tensor(tr_b.span(), DType::I32, {1}), sel, geom, ws, out_t, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint16_t> got_o(h_q.size());
            d2h_sync(got_o.data(), o_b.data(), o_b.span().bytes);
            std::vector<double> ref_o;
            reference_qsa_sparse_gqa_query_f64(h_q, h_g, hist_k, hist_v, qp, h_bids, geom, true,
                                               true, ref_o);
            CHECK(max_abs_diff_bf16_vs_f64(got_o, ref_o) < 0.02);
        }

        // Mix shared and disjoint rows. The longer input requires persistent
        // workers to fetch further jobs after their first fallback query.
        for (int T : {64, 384}) {
            std::vector<std::uint16_t> h_q(T * geom.query_heads * 256),
                h_g(T * geom.query_heads * 256);
            for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-0.7F, 0.7F)); }
            for (auto& x : h_g) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }
            std::vector<std::int32_t> h_qp(T, L - 1), h_cnt(T, 512), h_bids(T * 512, 0);
            for (int m = 0; m < T; ++m) {
                const int start = m < 8       ? (m / 4) * 1024 + (m % 4) * 168
                                  : m < T - 8 ? (m % 8) * 512
                                              : 0;
                for (int i = 0; i < 512; ++i) { h_bids[m * 512 + i] = start + i; }
            }
            DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), g_b(dev.device_id(), h_g.size() * 2),
                o_b(dev.device_id(), h_q.size() * 2), qp_b(dev.device_id(), T * 4),
                ids_b(dev.device_id(), T * 512 * 4), cnt_b(dev.device_id(), T * 4);
            h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
            h2d_sync(g_b.data(), h_g.data(), g_b.span().bytes);
            h2d_sync(qp_b.data(), h_qp.data(), qp_b.span().bytes);
            h2d_sync(ids_b.data(), h_bids.data(), ids_b.span().bytes);
            h2d_sync(cnt_b.data(), h_cnt.data(), cnt_b.span().bytes);

            const std::size_t ws_b = qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, 1, 1, T, sms);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
            test_poison::poison_u8_ff(ws_buf, stream);
            test_poison::poison_bf16_qnan(o_b, stream);
            WorkspaceArena ws(ws_buf.span());
            SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, T, 1}),
                                     Tensor(cnt_b.span(), DType::I32, {T, 1})};
            Tensor out_t(o_b.span(), DType::BF16, {256, geom.query_heads, T, 1});
            qsa_sparse_gqa(Tensor(q_b.span(), DType::BF16, {256, geom.query_heads, T, 1}),
                           Tensor(g_b.span(), DType::BF16, {256, geom.query_heads, T, 1}),
                           main_tr.track, 0, Tensor(qp_b.span(), DType::I32, {T, 1}), Tensor{},
                           Tensor(tr_b.span(), DType::I32, {1}), sel, geom, ws, out_t, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint16_t> got_o(h_q.size());
            d2h_sync(got_o.data(), o_b.data(), o_b.span().bytes);
            for (int t : {0, 3, 4, 7, 8, 12, 15, 16, T / 2, T - 9, T - 1}) {
                std::vector<double> ref_o;
                reference_qsa_sparse_gqa_query_f64(
                    std::span<const std::uint16_t>(h_q.data() + t * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    std::span<const std::uint16_t>(h_g.data() + t * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    hist_k, hist_v, h_qp[t],
                    std::span<const std::int32_t>(h_bids.data() + t * 512, 512), geom, true, true,
                    ref_o);
                std::vector<std::uint16_t> gt(got_o.begin() + t * geom.query_heads * 256,
                                              got_o.begin() + (t + 1) * geom.query_heads * 256);
                CHECK(max_abs_diff_bf16_vs_f64(gt, ref_o) < 0.02);
            }
        }

        // 3) Short ragged batch below the prefill threshold
        {
            constexpr int N = 10, S = 2;
            const std::vector<std::int32_t> h_cu = {0, 3, 10}, h_tr = {0, 0};
            std::vector<std::int32_t> h_qp(N, L - 1), h_cnt(N, 64), h_bids(N * 512, 0);
            for (int q = 0; q < N; ++q) {
                for (int i = 0; i < 64; ++i) { h_bids[q * 512 + i] = q * 5 + i; }
            }
            std::vector<std::uint16_t> h_q(N * geom.query_heads * 256),
                h_g(N * geom.query_heads * 256);
            for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-0.7F, 0.7F)); }
            for (auto& x : h_g) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }
            DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), g_b(dev.device_id(), h_g.size() * 2),
                o_b(dev.device_id(), h_q.size() * 2), qp_b(dev.device_id(), N * 4),
                cu_b(dev.device_id(), (S + 1) * 4), trs_b(dev.device_id(), S * 4),
                ids_b(dev.device_id(), N * 512 * 4), cnt_b(dev.device_id(), N * 4);
            h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
            h2d_sync(g_b.data(), h_g.data(), g_b.span().bytes);
            h2d_sync(qp_b.data(), h_qp.data(), qp_b.span().bytes);
            h2d_sync(cu_b.data(), h_cu.data(), cu_b.span().bytes);
            h2d_sync(trs_b.data(), h_tr.data(), trs_b.span().bytes);
            h2d_sync(ids_b.data(), h_bids.data(), ids_b.span().bytes);
            h2d_sync(cnt_b.data(), h_cnt.data(), cnt_b.span().bytes);

            RaggedBatchView rb{};
            rb.cu_seqlens   = Tensor(cu_b.span(), DType::I32, {S + 1});
            rb.table_rows   = Tensor(trs_b.span(), DType::I32, {S});
            rb.positions    = Tensor(qp_b.span(), DType::I32, {N});
            rb.num_seqs     = S;
            rb.total_tokens = N;
            rb.max_seqlen   = 7;

            const std::size_t ws_b =
                qsa_sparse_gqa_ragged_workspace_capacity_bytes(geom, fmt, 1, N, 1, S, sms);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
            test_poison::poison_u8_ff(ws_buf, stream);
            test_poison::poison_bf16_qnan(o_b, stream);
            WorkspaceArena ws(ws_buf.span());
            SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, N}),
                                     Tensor(cnt_b.span(), DType::I32, {N})};
            Tensor out_t(o_b.span(), DType::BF16, {256, geom.query_heads, N});
            qsa_sparse_gqa(Tensor(q_b.span(), DType::BF16, {256, geom.query_heads, N}),
                           Tensor(g_b.span(), DType::BF16, {256, geom.query_heads, N}),
                           main_tr.track, 0, rb, sel, geom, ws, out_t, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint16_t> got_o(h_q.size());
            d2h_sync(got_o.data(), o_b.data(), o_b.span().bytes);
            for (int q : {0, 2, 3, 7, 8, 9}) {
                std::vector<double> ref_o;
                reference_qsa_sparse_gqa_query_f64(
                    std::span<const std::uint16_t>(h_q.data() + q * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    std::span<const std::uint16_t>(h_g.data() + q * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    hist_k, hist_v, h_qp[q],
                    std::span<const std::int32_t>(h_bids.data() + q * 512, 64), geom, true, true,
                    ref_o);
                std::vector<std::uint16_t> gt(got_o.begin() + q * geom.query_heads * 256,
                                              got_o.begin() + (q + 1) * geom.query_heads * 256);
                CHECK(max_abs_diff_bf16_vs_f64(gt, ref_o) < 0.02);
            }
        }

        // 4) Union prefill with split_u > 1 (e.g. N=128 ragged & B=2,T=68 batched with partial/empty valid_cols)
        {
            constexpr int N = 128, S = 1;
            const std::vector<std::int32_t> h_cu = {0, N}, h_tr = {0};
            std::vector<std::int32_t> h_qp(N, L - 1), h_cnt(N, 64), h_bids(N * 512, 0);
            for (int q = 0; q < N; ++q) {
                for (int i = 0; i < 64; ++i) { h_bids[q * 512 + i] = i; }
            }
            std::vector<std::uint16_t> h_q(N * geom.query_heads * 256),
                h_g(N * geom.query_heads * 256);
            for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-0.7F, 0.7F)); }
            for (auto& x : h_g) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }
            DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), g_b(dev.device_id(), h_g.size() * 2),
                o_b(dev.device_id(), h_q.size() * 2), qp_b(dev.device_id(), N * 4),
                cu_b(dev.device_id(), (S + 1) * 4), trs_b(dev.device_id(), S * 4),
                ids_b(dev.device_id(), N * 512 * 4), cnt_b(dev.device_id(), N * 4);
            h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
            h2d_sync(g_b.data(), h_g.data(), g_b.span().bytes);
            h2d_sync(qp_b.data(), h_qp.data(), qp_b.span().bytes);
            h2d_sync(cu_b.data(), h_cu.data(), cu_b.span().bytes);
            h2d_sync(trs_b.data(), h_tr.data(), trs_b.span().bytes);
            h2d_sync(ids_b.data(), h_bids.data(), ids_b.span().bytes);
            h2d_sync(cnt_b.data(), h_cnt.data(), cnt_b.span().bytes);

            RaggedBatchView rb{};
            rb.cu_seqlens   = Tensor(cu_b.span(), DType::I32, {S + 1});
            rb.table_rows   = Tensor(trs_b.span(), DType::I32, {S});
            rb.positions    = Tensor(qp_b.span(), DType::I32, {N});
            rb.num_seqs     = S;
            rb.total_tokens = N;
            rb.max_seqlen   = N;

            const std::size_t ws_b =
                qsa_sparse_gqa_ragged_workspace_capacity_bytes(geom, fmt, 1, 1024, 1, S, sms);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
            test_poison::poison_u8_ff(ws_buf, stream);
            test_poison::poison_bf16_qnan(o_b, stream);
            WorkspaceArena ws(ws_buf.span());
            SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, N}),
                                     Tensor(cnt_b.span(), DType::I32, {N})};
            Tensor out_t(o_b.span(), DType::BF16, {256, geom.query_heads, N});
            qsa_sparse_gqa(Tensor(q_b.span(), DType::BF16, {256, geom.query_heads, N}),
                           Tensor(g_b.span(), DType::BF16, {256, geom.query_heads, N}),
                           main_tr.track, 0, rb, sel, geom, ws, out_t, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint16_t> got_o(h_q.size());
            d2h_sync(got_o.data(), o_b.data(), o_b.span().bytes);
            for (int q : {0, 7, 63, 127}) {
                std::vector<double> ref_o;
                reference_qsa_sparse_gqa_query_f64(
                    std::span<const std::uint16_t>(h_q.data() + q * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    std::span<const std::uint16_t>(h_g.data() + q * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    hist_k, hist_v, h_qp[q],
                    std::span<const std::int32_t>(h_bids.data() + q * 512, 64), geom, true, true,
                    ref_o);
                std::vector<std::uint16_t> gt(got_o.begin() + q * geom.query_heads * 256,
                                              got_o.begin() + (q + 1) * geom.query_heads * 256);
                CHECK(max_abs_diff_bf16_vs_f64(gt, ref_o) < 0.02);
            }

            // Batched B=2, T=68 with valid_cols={66, 0}: covers union split_u>1 + padded & empty tiles!
            constexpr int B = 2, T = 68, Q_bt = B * T;
            const std::vector<std::int32_t> h_vc = {66, 0}, h_tr2 = {0, 0};
            std::vector<std::int32_t> h_qp2(Q_bt, L - 1), h_cnt2(Q_bt, 64), h_bids2(Q_bt * 512, 0);
            for (int q = 0; q < Q_bt; ++q) {
                for (int i = 0; i < 64; ++i) { h_bids2[q * 512 + i] = i; }
            }
            std::vector<std::uint16_t> h_q2(Q_bt * geom.query_heads * 256),
                h_g2(Q_bt * geom.query_heads * 256);
            for (auto& x : h_q2) { x = float_to_bf16_bits_rn(rng.uniform(-0.7F, 0.7F)); }
            for (auto& x : h_g2) { x = float_to_bf16_bits_rn(rng.uniform(-2.0F, 2.0F)); }
            DeviceBuffer q2_b(dev.device_id(), h_q2.size() * 2),
                g2_b(dev.device_id(), h_g2.size() * 2), o2_b(dev.device_id(), h_q2.size() * 2),
                qp2_b(dev.device_id(), Q_bt * 4), vc_b(dev.device_id(), B * 4),
                tr2_b(dev.device_id(), B * 4), ids2_b(dev.device_id(), Q_bt * 512 * 4),
                cnt2_b(dev.device_id(), Q_bt * 4);
            test_poison::poison_bf16_qnan(o2_b, stream);
            h2d_sync(q2_b.data(), h_q2.data(), q2_b.span().bytes);
            h2d_sync(g2_b.data(), h_g2.data(), g2_b.span().bytes);
            h2d_sync(qp2_b.data(), h_qp2.data(), qp2_b.span().bytes);
            h2d_sync(vc_b.data(), h_vc.data(), vc_b.span().bytes);
            h2d_sync(tr2_b.data(), h_tr2.data(), tr2_b.span().bytes);
            h2d_sync(ids2_b.data(), h_bids2.data(), ids2_b.span().bytes);
            h2d_sync(cnt2_b.data(), h_cnt2.data(), cnt2_b.span().bytes);

            const std::size_t ws_bt =
                qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, B, 1, T, sms);
            DeviceBuffer ws_bt_buf(dev.device_id(), std::max<std::size_t>(ws_bt, 256));
            test_poison::poison_u8_ff(ws_bt_buf, stream);
            WorkspaceArena ws_bt_a(ws_bt_buf.span());
            SparseBlockSelection sel2{Tensor(ids2_b.span(), DType::I32, {512, T, B}),
                                      Tensor(cnt2_b.span(), DType::I32, {T, B})};
            Tensor out2_t(o2_b.span(), DType::BF16, {256, geom.query_heads, T, B});
            qsa_sparse_gqa(Tensor(q2_b.span(), DType::BF16, {256, geom.query_heads, T, B}),
                           Tensor(g2_b.span(), DType::BF16, {256, geom.query_heads, T, B}),
                           main_tr.track, 0, Tensor(qp2_b.span(), DType::I32, {T, B}),
                           Tensor(vc_b.span(), DType::I32, {B}),
                           Tensor(tr2_b.span(), DType::I32, {B}), sel2, geom, ws_bt_a, out2_t,
                           exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint16_t> got_o2(h_q2.size());
            d2h_sync(got_o2.data(), o2_b.data(), o2_b.span().bytes);
            const auto tail = got_o2.begin() + h_vc[0] * geom.query_heads * 256;
            CHECK(std::all_of(got_o2.begin(), tail, [](auto x) { return std::isfinite(bf16_bits_to_float(x)); }));
            CHECK(std::all_of(tail, got_o2.end(), [](auto x) { return x == 0; }));
            for (int q : {0, 63, 65}) {
                std::vector<double> ref_o;
                reference_qsa_sparse_gqa_query_f64(
                    std::span<const std::uint16_t>(h_q2.data() + q * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    std::span<const std::uint16_t>(h_g2.data() + q * geom.query_heads * 256,
                                                   geom.query_heads * 256),
                    hist_k, hist_v, h_qp2[q],
                    std::span<const std::int32_t>(h_bids2.data() + q * 512, 64), geom, true, true,
                    ref_o);
                std::vector<std::uint16_t> gt(got_o2.begin() + q * geom.query_heads * 256,
                                              got_o2.begin() + (q + 1) * geom.query_heads * 256);
                CHECK(max_abs_diff_bf16_vs_f64(gt, ref_o) < 0.02);
            }
        }
    }
}

TEST_CASE("qsa: unsupported target fails fast") {
    if (common::target_capabilities().has_sparse_attention) { return; }
    const AttentionHeadGeometry geom{256, 16, 2};
    const auto fmt = make_kv_format_bf16();
    CHECK_THROWS_AS((void)qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, 1, 1, 1),
                    std::runtime_error);
    CHECK_THROWS_AS((void)qsa_sparse_gqa_ragged_workspace_capacity_bytes(geom, fmt, 1, 1, 1, 1),
                    std::runtime_error);
}
