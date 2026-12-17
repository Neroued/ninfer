#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "cuda_bridge.h"
#include "decode_graph.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/indexer.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "common/testing/attention/reference.h"
#include "common/testing/prng.h"

#include <cuda_fp8.h>
#include <doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <numeric>
#include <map>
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

std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

struct OwnedIndexTrack {
    DeviceBuffer arena;
    DeviceBuffer pt_buf;
    PagedKvTrackView track{};
    std::size_t page_bytes = 0;
    std::size_t k_off      = 0;
    std::size_t s_off      = 0;
    std::uint32_t bpp      = 16;
    std::vector<std::uint64_t> phys_offs; // [row * max_pages + page]
};

OwnedIndexTrack make_index_track(const DeviceContext& dev, SparseBlockIndexerGeometry geom,
                                 bool is_fp8, std::int32_t num_rows, std::uint32_t max_pages) {
    const std::uint32_t block_tokens = 64;
    const std::uint32_t bpp          = block_tokens / static_cast<std::uint32_t>(geom.block_tokens);
    const std::size_t k_row_bytes    = is_fp8 ? static_cast<std::size_t>(geom.head_dim)
                                              : static_cast<std::size_t>(geom.head_dim) * 2U;
    const std::size_t k_bytes        = align256(static_cast<std::size_t>(bpp) * k_row_bytes);
    const std::size_t s_bytes =
        is_fp8 ? align256(static_cast<std::size_t>(bpp) * static_cast<std::size_t>(geom.head_dim / 128))
               : 0U;
    const std::size_t page_bytes    = k_bytes + s_bytes;
    const std::uint32_t total_pages = static_cast<std::uint32_t>(num_rows) * max_pages;

    DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(total_pages) * page_bytes);
    const auto stream = cuda_stream_of(dev.execution_view());
    if (is_fp8) {
        test_poison::poison_u8_ff(arena, stream);
    } else {
        test_poison::poison_bf16_qnan(arena, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::int32_t> h_pt(total_pages);
    std::vector<std::uint64_t> phys_offs(total_pages);
    for (std::uint32_t i = 0; i < total_pages; ++i) {
        const std::uint32_t phys = total_pages - 1U - i;
        const std::uint64_t off  = static_cast<std::uint64_t>(phys) * page_bytes;
        phys_offs[i]             = off;
        h_pt[i]                  = static_cast<std::int32_t>(off >> 8);
    }
    DeviceBuffer pt_buf(dev.device_id(), h_pt.size() * sizeof(std::int32_t));
    h2d_sync(pt_buf.data(), h_pt.data(), h_pt.size() * sizeof(std::int32_t));

    PagedKvTrackView tr{};
    tr.arena_base        = arena.span();
    tr.page_table        = Tensor(pt_buf.span(), DType::I32,
                                  {static_cast<std::int32_t>(max_pages), num_rows});
    tr.block_tokens      = block_tokens;
    tr.max_pages_per_seq = max_pages;
    tr.residency         = context::TrackResidency::DeviceResident;
    tr.num_planes        = is_fp8 ? 2 : 1;

    tr.planes[0].offset_bytes       = 0;
    tr.planes[0].layer_stride_bytes = 0;
    tr.planes[0].layers             = 1;
    tr.planes[0].leading_extent     = static_cast<std::uint32_t>(geom.head_dim);
    tr.planes[0].head_extent        = 1;
    tr.planes[0].dtype              = is_fp8 ? DType::FP8_E4M3FN : DType::BF16;
    tr.planes[0].quant =
        is_fp8 ? context::KvQuantFormat::Fp8Group128Ue8m0 : context::KvQuantFormat::None;

    if (is_fp8) {
        tr.planes[1].offset_bytes       = k_bytes;
        tr.planes[1].layer_stride_bytes = 0;
        tr.planes[1].layers             = 1;
        tr.planes[1].leading_extent     = static_cast<std::uint32_t>(geom.head_dim / 128);
        tr.planes[1].head_extent        = 1;
        tr.planes[1].dtype              = DType::U8;
        tr.planes[1].quant              = context::KvQuantFormat::Fp8Group128Ue8m0;
    }

    return {std::move(arena), std::move(pt_buf), tr, page_bytes, 0, k_bytes, bpp, std::move(phys_offs)};
}

void upload_bf16_keys(OwnedIndexTrack& tr, std::int32_t row, std::int32_t D,
                      const std::vector<std::uint16_t>& keys_bf16) {
    const std::size_t n_blocks = keys_bf16.size() / static_cast<std::size_t>(D);
    const std::size_t n_pages  = (n_blocks + tr.bpp - 1U) / tr.bpp;
    std::vector<std::uint16_t> page_buf(static_cast<std::size_t>(tr.bpp) * D, 0);
    for (std::size_t p = 0; p < n_pages; ++p) {
        std::fill(page_buf.begin(), page_buf.end(), 0);
        const std::size_t cnt = std::min<std::size_t>(tr.bpp, n_blocks - p * tr.bpp);
        std::copy_n(keys_bf16.data() + p * tr.bpp * D, cnt * D, page_buf.data());
        const std::uint64_t off = tr.phys_offs[static_cast<std::size_t>(row) * tr.track.max_pages_per_seq + p];
        h2d_sync(reinterpret_cast<std::uint8_t*>(tr.arena.data()) + off + tr.k_off, page_buf.data(),
                 page_buf.size() * sizeof(std::uint16_t));
    }
}

void upload_fp8_keys(OwnedIndexTrack& tr, std::int32_t row, std::int32_t D,
                     const std::vector<std::uint8_t>& codes,
                     const std::vector<std::uint8_t>& scales) {
    const std::size_t n_blocks = codes.size() / static_cast<std::size_t>(D);
    const std::size_t n_pages  = (n_blocks + tr.bpp - 1U) / tr.bpp;
    const std::size_t n_groups = static_cast<std::size_t>(D / 128);
    std::vector<std::uint8_t> k_page(static_cast<std::size_t>(tr.bpp) * D, 0);
    std::vector<std::uint8_t> s_page(static_cast<std::size_t>(tr.bpp) * n_groups, 127);
    for (std::size_t p = 0; p < n_pages; ++p) {
        std::fill(k_page.begin(), k_page.end(), 0);
        std::fill(s_page.begin(), s_page.end(), 127);
        const std::size_t cnt = std::min<std::size_t>(tr.bpp, n_blocks - p * tr.bpp);
        std::copy_n(codes.data() + p * tr.bpp * D, cnt * D, k_page.data());
        std::copy_n(scales.data() + p * tr.bpp * n_groups, cnt * n_groups, s_page.data());
        const std::uint64_t off = tr.phys_offs[static_cast<std::size_t>(row) * tr.track.max_pages_per_seq + p];
        h2d_sync(reinterpret_cast<std::uint8_t*>(tr.arena.data()) + off + tr.k_off, k_page.data(), k_page.size());
        h2d_sync(reinterpret_cast<std::uint8_t*>(tr.arena.data()) + off + tr.s_off, s_page.data(), s_page.size());
    }
}

float decode_ue8m0_host(std::uint8_t e) {
    const std::uint32_t bits = static_cast<std::uint32_t>(e) << 23;
    float f                  = 0.0F;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

float decode_e4m3_host(std::uint8_t b) {
    __nv_fp8_e4m3 x;
    x.__x = b;
    return static_cast<float>(x);
}

void check_topk_exact(const std::vector<std::int32_t>& got, std::int32_t got_cnt,
                      const std::vector<std::int32_t>& ref, std::int32_t ref_cnt,
                      bool require_strict_order = true) {
    REQUIRE(got_cnt == ref_cnt);
    if (require_strict_order) {
        for (std::int32_t i = 0; i < ref_cnt; ++i) { CHECK(got[static_cast<std::size_t>(i)] == ref[static_cast<std::size_t>(i)]); }
    } else {
        std::set<std::int32_t> sg(got.begin(), got.begin() + got_cnt);
        std::set<std::int32_t> sr(ref.begin(), ref.begin() + ref_cnt);
        CHECK(sg.size() == static_cast<std::size_t>(got_cnt));
        int overlap = 0;
        for (auto x : sg) {
            if (sr.count(x)) { ++overlap; }
        }
        CHECK(overlap >= static_cast<int>(ref_cnt) - 2);
    }
}

} // namespace

TEST_CASE("sparse_block_indexer: QSA H_I=4 batched, ragged, B=512, adversarial monotonic/ties, and static Graph 1..256K") {
    if (!common::target_capabilities().has_sparse_attention) { return; }
    DeviceContext dev(0);
    ExecutionView exec = dev.execution_view();
    cudaStream_t stream = cuda_stream_of(exec);
    const int sms = dev.multiprocessor_count();

    const SparseBlockIndexerGeometry geom{
        .head_dim = 128, .index_heads = 4, .block_tokens = 4, .top_k = 512, .weighted = false};

    // 1. Short-circuit + Multi-split + Adversarial Monotonic Ascending + All-Equal Ties
    {
        constexpr int B = 4;
        constexpr int T = 1;
        // Seq 0: short C=3 (pos=11) -> short-circuit [0,1,2]
        // Seq 1: random L=20480 (C=5120 -> triggers multi-split + PDL merge!)
        // Seq 2: ADVERSARIAL strictly ascending scores C=8192 (pos=32767) -> exact [8191..7680]!
        // Seq 3: ADVERSARIAL all-equal ties C=1024 (pos=4095) -> exact [0..511]!
        const std::vector<std::int32_t> h_pos = {11, 20479, 32767, 4095};
        const std::vector<std::int32_t> h_trow = {0, 1, 2, 3};
        const std::uint32_t max_pages = 512; // 512 * 16 = 8192 blocks!

        auto tr = make_index_track(dev, geom, false, B, max_pages);
        XorShift64 rng(0x12345678ULL);

        std::vector<std::uint16_t> h_q(static_cast<std::size_t>(B) * 4 * 128);
        std::vector<std::vector<double>> keys_f64(B);

        // Seq 0: random
        for (int i = 0; i < 4 * 128; ++i) { h_q[i] = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F)); }
        // Seq 1: random C=5120
        for (int i = 0; i < 4 * 128; ++i) { h_q[1 * 512 + i] = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F)); }
        {
            const int C = 5120;
            std::vector<std::uint16_t> kb(static_cast<std::size_t>(C) * 128);
            keys_f64[1].resize(kb.size());
            for (std::size_t i = 0; i < kb.size(); ++i) {
                kb[i]          = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F));
                keys_f64[1][i] = bf16_bits_to_float(kb[i]);
            }
            upload_bf16_keys(tr, 1, 128, kb);
        }
        // Seq 2: ADVERSARIAL strictly ascending scores (Q = [1,0,...], K[g] = [0.001*(g+1), 0,...])
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 128; ++d) {
                h_q[2 * 512 + h * 128 + d] = float_to_bf16_bits_rn(d == 0 ? 1.0F : 0.0F);
            }
        }
        {
            const int C = 8192;
            std::vector<std::uint16_t> kb(static_cast<std::size_t>(C) * 128, 0);
            keys_f64[2].assign(kb.size(), 0.0);
            for (int g = 0; g < C; ++g) {
                const float v = 1.0F + static_cast<float>(g) * 0.25F;
                // Distinct in BF16 for large g? Use 2 dims so every g has strictly unique sum!
                // Represent g/256 exactly in BF16 across 2 dims: hi = g>>7 (0..63 exact), lo = (g&127)/128.0F (exact in BF16!)
                const std::uint16_t hi = float_to_bf16_bits_rn(static_cast<float>(g >> 7));
                const std::uint16_t lo = float_to_bf16_bits_rn(static_cast<float>(g & 127) * (1.0F / 128.0F));
                (void)v;
                kb[static_cast<std::size_t>(g) * 128 + 0] = hi;
                kb[static_cast<std::size_t>(g) * 128 + 1] = lo;
                keys_f64[2][static_cast<std::size_t>(g) * 128 + 0] = bf16_bits_to_float(hi);
                keys_f64[2][static_cast<std::size_t>(g) * 128 + 1] = bf16_bits_to_float(lo);
            }
            for (int h = 0; h < 4; ++h) {
                h_q[2 * 512 + h * 128 + 0] = float_to_bf16_bits_rn(1.0F);
                h_q[2 * 512 + h * 128 + 1] = float_to_bf16_bits_rn(1.0F);
            }
            upload_bf16_keys(tr, 2, 128, kb);
        }
        // Seq 3: ADVERSARIAL all-equal ties (all keys identical [1.0, 0,...])
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 128; ++d) {
                h_q[3 * 512 + h * 128 + d] = float_to_bf16_bits_rn(d == 0 ? 1.0F : 0.0F);
            }
        }
        {
            const int C = 1024;
            std::vector<std::uint16_t> kb(static_cast<std::size_t>(C) * 128, 0);
            keys_f64[3].assign(kb.size(), 0.0);
            const std::uint16_t one = float_to_bf16_bits_rn(1.0F);
            for (int g = 0; g < C; ++g) {
                kb[static_cast<std::size_t>(g) * 128]      = one;
                keys_f64[3][static_cast<std::size_t>(g) * 128] = 1.0;
            }
            upload_bf16_keys(tr, 3, 128, kb);
        }

        DeviceBuffer q_buf(dev.device_id(), h_q.size() * 2);
        h2d_sync(q_buf.data(), h_q.data(), q_buf.span().bytes);
        Tensor q_t(q_buf.span(), DType::BF16, {128, 4, T, B});

        DeviceBuffer pos_buf(dev.device_id(), B * 4), tr_buf(dev.device_id(), B * 4);
        h2d_sync(pos_buf.data(), h_pos.data(), B * 4);
        h2d_sync(tr_buf.data(), h_trow.data(), B * 4);
        Tensor pos_t(pos_buf.span(), DType::I32, {T, B});
        Tensor tr_t(tr_buf.span(), DType::I32, {B});

        DeviceBuffer ids_buf(dev.device_id(), B * 512 * 4), cnt_buf(dev.device_id(), B * 4);
        SparseBlockSelection sel{Tensor(ids_buf.span(), DType::I32, {512, T, B}),
                                 Tensor(cnt_buf.span(), DType::I32, {T, B})};

        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom, B, 1, T, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
        WorkspaceArena ws(ws_buf.span());

        sparse_block_indexer(q_t, Tensor{}, tr.track, 0, pos_t, Tensor{}, tr_t, geom, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> got_ids(B * 512), got_cnt(B);
        // Only block_counts entries per row are defined.
        for (int i = 0; i < B; ++i) {
            const auto offset = i * 512;
            d2h_sync(got_ids.data() + offset, ids_buf.data() + offset * 4,
                     std::min(512, (h_pos[i] + 1) / 4) * 4);
        }
        d2h_sync(got_cnt.data(), cnt_buf.data(), cnt_buf.span().bytes);

        // Seq 0: short-circuit [0,1,2]
        REQUIRE(got_cnt[0] == 3);
        CHECK(got_ids[0] == 0);
        CHECK(got_ids[1] == 1);
        CHECK(got_ids[2] == 2);

        // Seq 1: random multi-split
        {
            std::vector<std::int32_t> ref_ids;
            std::int32_t ref_cnt = 0;
            reference_sparse_block_indexer_f64(
                std::span<const std::uint16_t>(h_q.data() + 1 * 512, 512), {}, keys_f64[1],
                h_pos[1], geom, ref_ids, ref_cnt);
            std::vector<std::int32_t> g1(got_ids.begin() + 512, got_ids.begin() + 1024);
            check_topk_exact(g1, got_cnt[1], ref_ids, ref_cnt, false);
        }
        // Seq 2: adversarial ascending -> exact Top-512 set {7680..8191}!
        {
            REQUIRE(got_cnt[2] == 512);
            std::vector<std::int32_t> g2(got_ids.begin() + 2 * 512, got_ids.begin() + 3 * 512);
            std::sort(g2.begin(), g2.end());
            for (int i = 0; i < 512; ++i) { CHECK(g2[i] == 7680 + i); }
        }
        // Seq 3: adversarial all-equal ties -> exact smallest-index tie-break set {0..511}!
        {
            REQUIRE(got_cnt[3] == 512);
            std::vector<std::int32_t> g3(got_ids.begin() + 3 * 512, got_ids.begin() + 4 * 512);
            std::sort(g3.begin(), g3.end());
            for (int i = 0; i < 512; ++i) { CHECK(g3[i] == i); }
        }
    }

    // 2. Prefill Q_tile=8 MMA (Ragged crossing segment boundaries) + High-Concurrency B=512
    {
        // Ragged: 3 segments of lengths {5, 11, 9} = N=25 (crosses 8-query tile boundaries!)
        constexpr int N = 25;
        constexpr int S = 3;
        const std::vector<std::int32_t> h_cu = {0, 5, 16, 25};
        const std::vector<std::int32_t> h_trow = {0, 1, 2};
        std::vector<std::int32_t> h_pos(N);
        for (int i = 0; i < 5; ++i) { h_pos[i] = 100 + i; }        // short C <= 26
        for (int i = 0; i < 11; ++i) { h_pos[5 + i] = 3200 + i; }  // C ~ 800 > 512
        for (int i = 0; i < 9; ++i) { h_pos[16 + i] = 16500 + i; } // C ~ 4125 (multi-split Q_tile8!)

        auto tr = make_index_track(dev, geom, false, S, 300); // 4800 blocks max
        XorShift64 rng(0xabcdef12ULL);
        std::vector<std::uint16_t> h_q(N * 4 * 128);
        for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F)); }
        std::vector<std::vector<double>> keys_f64(S);
        const int seg_c[S] = {30, 810, 4130};
        for (int s = 0; s < S; ++s) {
            std::vector<std::uint16_t> kb(static_cast<std::size_t>(seg_c[s]) * 128);
            keys_f64[s].resize(kb.size());
            for (std::size_t i = 0; i < kb.size(); ++i) {
                kb[i]          = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F));
                keys_f64[s][i] = bf16_bits_to_float(kb[i]);
            }
            upload_bf16_keys(tr, s, 128, kb);
        }

        DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), pos_b(dev.device_id(), N * 4),
            cu_b(dev.device_id(), (S + 1) * 4), tr_b(dev.device_id(), S * 4),
            ids_b(dev.device_id(), N * 512 * 4), cnt_b(dev.device_id(), N * 4);
        h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
        h2d_sync(pos_b.data(), h_pos.data(), pos_b.span().bytes);
        h2d_sync(cu_b.data(), h_cu.data(), cu_b.span().bytes);
        h2d_sync(tr_b.data(), h_trow.data(), tr_b.span().bytes);

        RaggedBatchView rb{};
        rb.positions    = Tensor(pos_b.span(), DType::I32, {N});
        rb.cu_seqlens   = Tensor(cu_b.span(), DType::I32, {S + 1});
        rb.table_rows   = Tensor(tr_b.span(), DType::I32, {S});
        rb.num_seqs     = S;
        rb.total_tokens = N;
        rb.max_seqlen   = 11;

        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, N}),
                                 Tensor(cnt_b.span(), DType::I32, {N})};
        const std::size_t ws_b =
            sparse_block_indexer_ragged_workspace_capacity_bytes(geom, 1, N, 1, S, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
        WorkspaceArena ws(ws_buf.span());

        sparse_block_indexer(Tensor(q_b.span(), DType::BF16, {128, 4, N}), Tensor{}, tr.track, 0,
                             rb, geom, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> got_ids(N * 512), got_cnt(N);
        for (int i = 0; i < N; ++i) {
            const auto offset = i * 512;
            d2h_sync(got_ids.data() + offset, ids_b.data() + offset * 4,
                     std::min(512, (h_pos[i] + 1) / 4) * 4);
        }
        d2h_sync(got_cnt.data(), cnt_b.data(), cnt_b.span().bytes);

        for (int q : {0, 4, 5, 10, 15, 16, 20, 24}) {
            const int seg = (q < 5) ? 0 : (q < 16 ? 1 : 2);
            std::vector<std::int32_t> ref_ids;
            std::int32_t ref_cnt = 0;
            reference_sparse_block_indexer_f64(
                std::span<const std::uint16_t>(h_q.data() + q * 512, 512), {}, keys_f64[seg],
                h_pos[q], geom, ref_ids, ref_cnt);
            std::vector<std::int32_t> gq(got_ids.begin() + q * 512, got_ids.begin() + (q + 1) * 512);
            check_topk_exact(gq, got_cnt[q], ref_ids, ref_cnt, seg == 0);
        }
    }

    // 3. Single Static CUDA Graph Replay across L = 16 -> 4096 -> 262144 (256K, ZERO patching!)
    //    AND High-Concurrency B = 512 verification!
    {
        constexpr int B = 1, T = 1;
        const std::uint32_t max_pages = 4096; // 4096 * 16 = 65536 blocks = 262,144 tokens (256K)!
        auto tr = make_index_track(dev, geom, false, 1, max_pages);

        // Plant deterministic peak blocks at specific indices across 0..65535
        std::vector<std::uint16_t> h_q(4 * 128, 0);
        for (int h = 0; h < 4; ++h) { h_q[h * 128] = float_to_bf16_bits_rn(1.0F); }

        std::vector<std::uint16_t> kb(65536ULL * 128, 0);
        const std::uint16_t base_v = float_to_bf16_bits_rn(0.5F);
        for (int g = 0; g < 65536; ++g) { kb[static_cast<std::size_t>(g) * 128] = base_v; }
        // Boost 512 blocks near the very end of 256K (65024..65535) and 10 blocks in [600..609]
        for (int g = 600; g < 610; ++g) { kb[static_cast<std::size_t>(g) * 128] = float_to_bf16_bits_rn(4.0F); }
        for (int g = 65024; g < 65536; ++g) {
            kb[static_cast<std::size_t>(g) * 128] = float_to_bf16_bits_rn(10.0F + static_cast<float>(g - 65024) * 0.1F);
        }
        upload_bf16_keys(tr, 0, 128, kb);

        DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), pos_b(dev.device_id(), 4),
            tr_b(dev.device_id(), 4), ids_b(dev.device_id(), 512 * 4), cnt_b(dev.device_id(), 4);
        h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
        const std::int32_t trow0 = 0;
        h2d_sync(tr_b.data(), &trow0, 4);
        const std::int32_t init_pos = 15;
        h2d_sync(pos_b.data(), &init_pos, 4);

        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom, B, 1, T, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, 1, 1}),
                                 Tensor(cnt_b.span(), DType::I32, {1, 1})};

        cudaGraph_t graph{};
        cudaGraphExec_t graph_exec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        sparse_block_indexer(Tensor(q_b.span(), DType::BF16, {128, 4, 1, 1}), Tensor{}, tr.track, 0,
                             Tensor(pos_b.span(), DType::I32, {1, 1}), Tensor{},
                             Tensor(tr_b.span(), DType::I32, {1}), geom, ws, sel, exec);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        // Replay 1: L=16 (C=4)
        std::vector<std::int32_t> got_ids(512);
        std::int32_t got_cnt = 0;
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        d2h_sync(&got_cnt, cnt_b.data(), 4);
        REQUIRE(got_cnt == 4);
        d2h_sync(got_ids.data(), ids_b.data(), got_cnt * 4);
        for (int i = 0; i < 4; ++i) { CHECK(got_ids[i] == i); }

        // Replay 2 (SAME static Graph, zero patching!): L=4096 (C=1024) -> {0..501,600..609}
        const std::int32_t p2 = 4095;
        h2d_sync(pos_b.data(), &p2, 4);
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        d2h_sync(&got_cnt, cnt_b.data(), 4);
        d2h_sync(got_ids.data(), ids_b.data(), 512 * 4);
        REQUIRE(got_cnt == 512);
        std::sort(got_ids.begin(), got_ids.end());
        for (int i = 0; i < 502; ++i) { CHECK(got_ids[i] == i); }
        for (int i = 0; i < 10; ++i) { CHECK(got_ids[502+i] == 600+i); }

        // Replay 3 (SAME static Graph, zero patching!): L=262144 (256K, C=65536) -> exact [65535..65024]!
        const std::int32_t p3 = 262143;
        h2d_sync(pos_b.data(), &p3, 4);
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        d2h_sync(&got_cnt, cnt_b.data(), 4);
        d2h_sync(got_ids.data(), ids_b.data(), 512 * 4);
        REQUIRE(got_cnt == 512);
        std::set<std::int32_t> top_set(got_ids.begin(), got_ids.end());
        CHECK(top_set.size() == 512);
        for (int g = 65024; g < 65536; ++g) { CHECK(top_set.count(g) == 1); }

        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    // 4. High-Concurrency B = 512, T = 1 (zero 256-slot limit!)
    {
        constexpr int B = 512, T = 1;
        auto tr = make_index_track(dev, geom, false, 1, 64); // 1024 blocks shared across all 512 rows!
        XorShift64 rng(0x512512ULL);
        std::vector<std::uint16_t> kb(1024 * 128);
        std::vector<double> kf64(kb.size());
        for (std::size_t i = 0; i < kb.size(); ++i) {
            kb[i]   = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F));
            kf64[i] = bf16_bits_to_float(kb[i]);
        }
        upload_bf16_keys(tr, 0, 128, kb);

        std::vector<std::uint16_t> h_q(B * 4 * 128);
        for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F)); }
        std::vector<std::int32_t> h_pos(B, 4095), h_trow(B, 0);

        DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), pos_b(dev.device_id(), B * 4),
            tr_b(dev.device_id(), B * 4), ids_b(dev.device_id(), B * 512 * 4), cnt_b(dev.device_id(), B * 4);
        h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
        h2d_sync(pos_b.data(), h_pos.data(), B * 4);
        h2d_sync(tr_b.data(), h_trow.data(), B * 4);

        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom, B, 1, T, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, 1, B}),
                                 Tensor(cnt_b.span(), DType::I32, {1, B})};
        sparse_block_indexer(Tensor(q_b.span(), DType::BF16, {128, 4, 1, B}), Tensor{}, tr.track, 0,
                             Tensor(pos_b.span(), DType::I32, {1, B}), Tensor{},
                             Tensor(tr_b.span(), DType::I32, {B}), geom, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> got_ids(B * 512), got_cnt(B);
        d2h_sync(got_ids.data(), ids_b.data(), ids_b.span().bytes);
        d2h_sync(got_cnt.data(), cnt_b.data(), cnt_b.span().bytes);
        for (int b : {0, 127, 255, 256, 384, 511}) {
            std::vector<std::int32_t> ref_ids;
            std::int32_t ref_cnt = 0;
            reference_sparse_block_indexer_f64(
                std::span<const std::uint16_t>(h_q.data() + b * 512, 512), {}, kf64, 4095, geom,
                ref_ids, ref_cnt);
            std::vector<std::int32_t> gb(got_ids.begin() + b * 512, got_ids.begin() + (b + 1) * 512);
            check_topk_exact(gb, got_cnt[b], ref_ids, ref_cnt, false);
        }
    }
}

TEST_CASE("sparse_block_indexer: long prefill with peaks across partition boundaries") {
    if (!common::target_capabilities().has_sparse_attention) { return; }
    DeviceContext dev(0);
    ExecutionView exec  = dev.execution_view();
    cudaStream_t stream = cuda_stream_of(exec);
    const int sms       = dev.multiprocessor_count();

    const SparseBlockIndexerGeometry geom{128, 4, 4, 512, false};
    constexpr int B    = 1;
    constexpr int C    = 18000;
    constexpr int T_ov = 512;
    auto tr = make_index_track(dev, geom, false, 1, (C + 15) / 16);

    XorShift64 rng(0x55aa77cc11223344ULL);
    std::vector<std::uint16_t> h_k(static_cast<std::size_t>(C) * 128);
    std::vector<double> k_f64(h_k.size());
    for (std::size_t i = 0; i < h_k.size(); ++i) {
        h_k[i]   = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F));
        k_f64[i] = bf16_bits_to_float(h_k[i]);
    }
    // Inject strong deterministic peaks across [0..16384) and [16384..18000)!
    for (int b_idx : {100, 5000, 16383, 16384, 17000, 17999}) {
        for (int d = 0; d < 128; ++d) {
            h_k[static_cast<std::size_t>(b_idx) * 128 + d]   = float_to_bf16_bits_rn(4.0F);
            k_f64[static_cast<std::size_t>(b_idx) * 128 + d] = 4.0;
        }
    }
    upload_bf16_keys(tr, 0, 128, h_k);

    std::vector<std::uint16_t> h_q(static_cast<std::size_t>(T_ov) * 4 * 128);
    for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(0.1F, 1.0F)); }
    DeviceBuffer q_buf(dev.device_id(), h_q.size() * 2);
    h2d_sync(q_buf.data(), h_q.data(), q_buf.span().bytes);
    Tensor q_t(q_buf.span(), DType::BF16, {128, 4, T_ov, B});

    std::vector<std::int32_t> h_pos(T_ov);
    for (int t = 0; t < T_ov; ++t) { h_pos[t] = (C - T_ov + t) * 4 + 3; }
    const std::int32_t h_trow = 0;
    DeviceBuffer pos_buf(dev.device_id(), T_ov * 4), tr_buf(dev.device_id(), 4);
    h2d_sync(pos_buf.data(), h_pos.data(), T_ov * 4);
    h2d_sync(tr_buf.data(), &h_trow, 4);
    Tensor pos_t(pos_buf.span(), DType::I32, {T_ov, B});
    Tensor tr_t(tr_buf.span(), DType::I32, {B});

    DeviceBuffer ids_buf(dev.device_id(), static_cast<std::size_t>(T_ov) * 512 * 4);
    DeviceBuffer cnt_buf(dev.device_id(), T_ov * 4);
    SparseBlockSelection sel{Tensor(ids_buf.span(), DType::I32, {512, T_ov, B}),
                             Tensor(cnt_buf.span(), DType::I32, {T_ov, B})};

    const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom, B, 1, T_ov, sms);
    DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
    WorkspaceArena ws(ws_buf.span());

    sparse_block_indexer(q_t, Tensor{}, tr.track, 0, pos_t, Tensor{}, tr_t, geom, ws, sel, exec);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::int32_t> got_ids(static_cast<std::size_t>(T_ov) * 512);
    std::vector<std::int32_t> got_cnt(T_ov);
    d2h_sync(got_ids.data(), ids_buf.data(), ids_buf.span().bytes);
    d2h_sync(got_cnt.data(), cnt_buf.data(), cnt_buf.span().bytes);

    for (int qt : {0, 127, 255, 511}) {
        std::vector<std::int32_t> ref_ids;
        std::int32_t ref_cnt = 0;
        reference_sparse_block_indexer_f64(
            std::span<const std::uint16_t>(h_q.data() + static_cast<std::size_t>(qt) * 512, 512),
            {}, k_f64, h_pos[qt], geom, ref_ids, ref_cnt);
        std::vector<std::int32_t> gq(got_ids.begin() + static_cast<std::size_t>(qt) * 512,
                                     got_ids.begin() + static_cast<std::size_t>(qt + 1) * 512);
        check_topk_exact(gq, got_cnt[qt], ref_ids, ref_cnt, false);
    }
}

TEST_CASE(
    "sparse_block_indexer: KPool H_I=32 weighted (BF16 & FP8 UE8M0 G128) + Generic geometry") {
    if (!common::target_capabilities().has_sparse_attention) { return; }
    DeviceContext dev(0);
    ExecutionView exec = dev.execution_view();
    cudaStream_t stream = cuda_stream_of(exec);
    const int sms = dev.multiprocessor_count();

    // Leave every scoring input and the page table uninitialized. Initcheck
    // must see no reads even at the final partial pool before scoring starts.
    for (bool rotate : {false, true}) {
        const SparseBlockIndexerGeometry g{128, 32, 4, 512, true, rotate};
        constexpr int T = 4;
        auto tr         = make_index_track(dev, g, rotate, 1, 33);
        DeviceBuffer page_table(0, 33 * 4), q(0, T * 8192), w(0, T * 128), p(0, T * 4), row(0, 4),
            live(0, 4), ids(0, T * 512 * 4), cnt(0, T * 4), ends(0, T * 4);
        tr.track.page_table    = Tensor(page_table.span(), DType::I32, {33, 1});
        const int positions[T] = {0, 2046, 2050, 2051};
        const int valid = 3, zero = 0;
        h2d_sync(p.data(), positions, sizeof(positions));
        h2d_sync(live.data(), &valid, 4);
        h2d_sync(row.data(), &zero, 4);
        DeviceBuffer scratch(0, sparse_block_indexer_workspace_capacity_bytes(g, 1, 1, T, sms));
        WorkspaceArena ws(scratch.span());
        SparseBlockSelection out{Tensor(ids.span(), DType::I32, {512, T, 1}),
                                 Tensor(cnt.span(), DType::I32, {T, 1}),
                                 Tensor(ends.span(), DType::I32, {T, 1})};
        sparse_block_indexer(Tensor(q.span(), DType::BF16, {128, 32, T, 1}),
                             Tensor(w.span(), DType::FP32, {32, T, 1}), tr.track, 0,
                             Tensor(p.span(), DType::I32, {T, 1}),
                             Tensor(live.span(), DType::I32, {1}),
                             Tensor(row.span(), DType::I32, {1}), g, ws, out, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int actual[T], counts[T];
        d2h_sync(actual, ends.data(), sizeof(actual));
        d2h_sync(counts, cnt.data(), sizeof(counts));
        for (int i = 0; i < T; ++i) {
            int end = i < valid ? positions[i] + 1 : 0;
            CHECK(actual[i] == end);
            CHECK(counts[i] == end / 4);
        }
    }

    // 1. KPool H_I=32 weighted BF16 & FP8 UE8M0 G128
    struct CodecCase {
        bool fp8, rotate;
        int tokens, batch = 1;
    };

    for (const auto c :
         {CodecCase{false, false, 1, 2}, CodecCase{true, false, 1, 2}, CodecCase{true, true, 1},
          CodecCase{true, true, 2}, CodecCase{true, true, 5}, CodecCase{false, false, 17},
          CodecCase{true, true, 17}, CodecCase{false, false, 16, 16}, CodecCase{true, true, 16, 16},
          CodecCase{false, false, 512}, CodecCase{true, true, 512}}) {
        const bool is_fp8 = c.fp8;
        const SparseBlockIndexerGeometry geom{128, 32, 4, 512, true, c.rotate};
        const int T = c.tokens, B = c.batch, N = B * T, C = 1200;
        INFO("T=", T, " B=", B, " fp8=", is_fp8, " rotate=", c.rotate);
        auto tr = make_index_track(dev, geom, is_fp8, B, 96);
        XorShift64 rng(is_fp8 ? 0xF8F81234ULL : 0xBF161234ULL);

        std::vector<std::uint16_t> h_q(N * 32 * 128);
        for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F)); }
        // Put one complete query below the activation amax floor.
        if (T == 2)
            for (int d = 0; d < 4096; ++d)
                h_q[d] = float_to_bf16_bits_rn(bf16_bits_to_float(h_q[d]) * 0x1p-25f);
        std::vector<float> h_w(N * 32);
        std::vector<double> w_f64(N * 32);
        for (int i = 0; i < N * 32; ++i) {
            h_w[i] = rng.uniform(-0.5F, 1.5F);
            if (T == 512 && i < 64) h_w[i] = i < 32 ? 0.f : -std::abs(h_w[i]);
            w_f64[i] = static_cast<double>(h_w[i]);
        }

        std::vector<std::vector<double>> keys_f64(B);
        for (int b = 0; b < B; ++b) {
            if (!is_fp8) {
                std::vector<std::uint16_t> kb(C * 128);
                keys_f64[b].resize(kb.size());
                for (std::size_t i = 0; i < kb.size(); ++i) {
                    kb[i]          = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F));
                    keys_f64[b][i] = bf16_bits_to_float(kb[i]);
                }
                upload_bf16_keys(tr, b, 128, kb);
            } else {
                std::vector<std::uint8_t> codes(C * 128), scales(C);
                keys_f64[b].resize(codes.size());
                for (int g = 0; g < C; ++g) {
                    if (c.rotate) {
                        float values[128];
                        for (int d = 0; d < 128; ++d) {
                            const float x            = rng.uniform(-1.f, 1.f) * (1 << (g % 5));
                            values[d]                = bf16_bits_to_float(float_to_bf16_bits_rn(x));
                            keys_f64[b][g * 128 + d] = values[d];
                        }
                        for (int step = 1; step < 128; step *= 2) {
                            for (int d = 0; d < 128; ++d) {
                                if (d & step) continue;
                                const float x = values[d], y = values[d + step];
                                values[d]        = x + y;
                                values[d + step] = x - y;
                            }
                        }
                        float peak = 0.f;
                        for (auto& x : values) {
                            x /= std::sqrt(128.f);
                            peak = std::max(peak, std::abs(x));
                        }
                        const int exp = static_cast<int>(std::ceil(std::log2(peak / 448.f)));
                        scales[g]     = exp + 127;
                        for (int d = 0; d < 128; ++d)
                            codes[g * 128 + d] = __nv_fp8_e4m3(std::ldexp(values[d], -exp)).__x;
                        continue;
                    }
                    const std::uint8_t sc = static_cast<std::uint8_t>(124 + (g % 7));
                    scales[g]             = sc;
                    const float sc_f      = decode_ue8m0_host(sc);
                    for (int d = 0; d < 128; ++d) {
                        const float v = rng.uniform(-3.0F, 3.0F);
                        __nv_fp8_e4m3 enc(v);
                        codes[static_cast<std::size_t>(g) * 128 + d]    = enc.__x;
                        keys_f64[b][static_cast<std::size_t>(g) * 128 + d] =
                            static_cast<double>(decode_e4m3_host(enc.__x) * sc_f);
                    }
                }
                upload_fp8_keys(tr, b, 128, codes, scales);
            }
        }

        std::vector<int> h_pos(N), h_trow(B);
        std::iota(h_pos.begin(), h_pos.end(), C * 4 - N);
        std::iota(h_trow.begin(), h_trow.end(), 0);
        DeviceBuffer q_b(0, h_q.size() * 2), w_b(0, h_w.size() * 4), pos_b(0, N * 4),
            tr_b(0, B * 4), ids_b(0, N * 512 * 4), cnt_b(0, N * 4), end_b(0, N * 4);
        h2d_sync(q_b.data(), h_q.data(), q_b.size());
        h2d_sync(w_b.data(), h_w.data(), w_b.size());
        h2d_sync(pos_b.data(), h_pos.data(), pos_b.size());
        h2d_sync(tr_b.data(), h_trow.data(), tr_b.size());
        DeviceBuffer ws_buf(0, sparse_block_indexer_workspace_capacity_bytes(geom, B, 1, T, sms));
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {512, T, B}),
                                 Tensor(cnt_b.span(), DType::I32, {T, B}),
                                 Tensor(end_b.span(), DType::I32, {T, B})};
        sparse_block_indexer(Tensor(q_b.span(), DType::BF16, {128, 32, T, B}),
                             Tensor(w_b.span(), DType::FP32, {32, T, B}), tr.track, 0,
                             Tensor(pos_b.span(), DType::I32, {T, B}), Tensor{},
                             Tensor(tr_b.span(), DType::I32, {B}), geom, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int> got_ids(N * 512), got_cnt(N), got_end(N);
        d2h_sync(got_ids.data(), ids_b.data(), ids_b.size());
        d2h_sync(got_cnt.data(), cnt_b.data(), cnt_b.size());
        d2h_sync(got_end.data(), end_b.data(), end_b.size());
        // In a wide window every query has different scores. Check all
        // headers and sample both ends and the center against the FP64 oracle.
        std::vector<int> sample;
        if (T == 512) {
            sample = {0, 1, 2, 3, T / 2, T - 2, T - 1};
            for (int i = 0; i < N; ++i) {
                REQUIRE(got_end[i] == h_pos[i] + 1);
                REQUIRE(got_cnt[i] == 512);
            }
        } else {
            sample.resize(N);
            std::iota(sample.begin(), sample.end(), 0);
        }
        for (int i : sample) {
            CAPTURE(i);
            std::vector<int> ref_ids;
            int ref_cnt = 0, ref_end = 0;
            reference_sparse_block_indexer_f64(
                std::span<const std::uint16_t>(h_q.data() + i * 4096, 4096),
                std::span<const double>(w_f64.data() + i * 32, 32), keys_f64[i / T], h_pos[i], geom,
                ref_ids, ref_cnt, &ref_end);
            REQUIRE(got_end[i] == ref_end);
            std::vector<int> gb(got_ids.begin() + i * 512, got_ids.begin() + (i + 1) * 512);
            check_topk_exact(gb, got_cnt[i], ref_ids, ref_cnt, false);
        }
    }

    // 2. Generic arbitrary geometry (D=64, H_I=6, top_k=128, weighted BF16)
    {
        const SparseBlockIndexerGeometry geom{
            .head_dim = 64, .index_heads = 6, .block_tokens = 4, .top_k = 128, .weighted = true};
        constexpr int C = 400;
        auto tr         = make_index_track(dev, geom, false, 1, 32);
        XorShift64 rng(0x6464ULL);
        std::vector<std::uint16_t> h_q(6 * 64), h_w(6), kb(C * 64);
        std::vector<double> w_f64(6), k_f64(C * 64);
        for (auto& x : h_q) { x = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F)); }
        for (int i = 0; i < 6; ++i) {
            h_w[i]   = float_to_bf16_bits_rn(rng.uniform(0.1F, 1.5F));
            w_f64[i] = bf16_bits_to_float(h_w[i]);
        }
        for (std::size_t i = 0; i < kb.size(); ++i) {
            kb[i]    = float_to_bf16_bits_rn(rng.uniform(-1.0F, 1.0F));
            k_f64[i] = bf16_bits_to_float(kb[i]);
        }
        upload_bf16_keys(tr, 0, 64, kb);

        std::int32_t pos = C * 4 - 1, trow = 0;
        DeviceBuffer q_b(dev.device_id(), h_q.size() * 2), w_b(dev.device_id(), h_w.size() * 2),
            pos_b(dev.device_id(), 4), tr_b(dev.device_id(), 4),
            ids_b(dev.device_id(), 128 * 4), cnt_b(dev.device_id(), 4);
        h2d_sync(q_b.data(), h_q.data(), q_b.span().bytes);
        h2d_sync(w_b.data(), h_w.data(), w_b.span().bytes);
        h2d_sync(pos_b.data(), &pos, 4);
        h2d_sync(tr_b.data(), &trow, 4);

        const std::size_t ws_b = sparse_block_indexer_workspace_capacity_bytes(geom, 1, 1, 1, sms);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_b, 256));
        WorkspaceArena ws(ws_buf.span());
        SparseBlockSelection sel{Tensor(ids_b.span(), DType::I32, {128, 1, 1}),
                                 Tensor(cnt_b.span(), DType::I32, {1, 1})};
        sparse_block_indexer(Tensor(q_b.span(), DType::BF16, {64, 6, 1, 1}),
                             Tensor(w_b.span(), DType::BF16, {6, 1, 1}), tr.track, 0,
                             Tensor(pos_b.span(), DType::I32, {1, 1}), Tensor{},
                             Tensor(tr_b.span(), DType::I32, {1}), geom, ws, sel, exec);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::int32_t> got_ids(128), ref_ids;
        std::int32_t got_cnt = 0, ref_cnt = 0;
        d2h_sync(got_ids.data(), ids_b.data(), 128 * 4);
        d2h_sync(&got_cnt, cnt_b.data(), 4);
        reference_sparse_block_indexer_f64(h_q, w_f64, k_f64, pos, geom, ref_ids, ref_cnt);
        check_topk_exact(got_ids, got_cnt, ref_ids, ref_cnt, false);
    }
}

TEST_CASE("sparse_block_indexer: exact packed ties, live split distribution and fixed capacity Graph") {
    if (!common::target_capabilities().has_sparse_attention) { return; }
    DeviceContext dev(0);
    auto exec   = dev.execution_view();
    auto stream = cuda_stream_of(exec);

    enum Pattern { Ascending, Descending, Zero, Ties, Random };

    enum Layout { Uniform, Skew, Padded, Ragged };

    struct Case {
        int heads, dim, top;
        bool fp8, host;
        Pattern pattern;
        int batch = 1, tokens = 1;
        Layout layout = Uniform;
        bool rotate   = false;
    };

    std::vector<Case> cases{{4, 128, 512, false, false, Random},
                            {4, 128, 512, false, false, Random, 1, 512},
                            {4, 128, 512, false, false, Random, 1, 4096},
                            {4, 128, 512, false, false, Ascending, 1, 32},
                            {4, 128, 512, false, false, Zero, 1, 8},
                            {4, 128, 512, false, false, Ties, 1, 33},
                            {4, 128, 513, false, false, Ascending},
                            {4, 128, 1024, false, false, Descending},
                            {4, 128, 2048, false, true, Ascending},
                            {32, 128, 512, false, false, Random},
                            {32, 128, 512, true, false, Ascending},
                            {32, 128, 512, true, true, Zero},
                            {32, 128, 1024, true, false, Ties},
                            {6, 64, 64, false, true, Random},
                            {3, 256, 2048, true, false, Descending},
                            {4, 128, 512, false, false, Random, 16, 1, Skew},
                            {32, 128, 512, true, false, Ties, 16, 1, Skew},
                            {4, 128, 512, false, false, Descending, 64, 1, Skew},
                            {4, 128, 512, false, false, Ascending, 4, 4, Padded},
                            {32, 128, 512, true, false, Ties, 4, 4, Padded},
                            {4, 128, 512, false, false, Ascending, 256, 1, Padded},
                            {32, 128, 512, true, false, Random, 256, 1, Padded},
                            {4, 128, 512, false, false, Random, 16, 1024, Ragged},
                            {32, 128, 512, true, false, Ties, 16, 1024, Ragged}};
    for (bool rotate : {false, true}) {
        for (int b : {1, 4, 16})
            for (int t : {1, 2, 4, 8, 16, 64, 256})
                cases.push_back({32, 128, 512, rotate, false, Ties, b, t, Uniform, rotate});
        cases.push_back({32, 128, 512, rotate, false, Random, 8, 1, Skew, rotate});
        cases.push_back({32, 128, 512, rotate, false, Ascending, 4, 4, Padded, rotate});
        cases.push_back({32, 128, 512, rotate, false, Random, 4, 65, Ragged, rotate});
        cases.push_back({32, 128, 512, rotate, false, Random, 1, 8, Uniform, rotate});
        cases.push_back({32, 128, 512, rotate, false, Random, 1, 64, Uniform, rotate});
    }
    for (const auto& c : cases) {
        INFO("heads=", c.heads, " dim=", c.dim, " top=", c.top, " fp8=", c.fp8, " host=", c.host,
             " pattern=", int(c.pattern), " layout=", int(c.layout), " B=", c.batch,
             " T=", c.tokens);
        SparseBlockIndexerGeometry geom{c.dim, c.heads, 4, c.top, c.heads != 4, c.rotate};
        const int b = c.batch, t = c.tokens, k = c.top;
        const bool ragged   = c.layout == Ragged;
        const int n         = ragged ? t + b - 1 : b * t;
        const bool extended = k == 513;
        auto tr             = make_index_track(dev, geom, c.fp8, 1, extended ? 65538 : 16386);
        PinnedHostBuffer pinned;
        if (c.host) {
            tr.pt_buf = DeviceBuffer(0, tr.phys_offs.size() * 8);
            h2d_sync(tr.pt_buf.data(), tr.phys_offs.data(), tr.pt_buf.span().bytes);
            tr.track.page_table = Tensor(tr.pt_buf.span(), DType::I64, {16386, 1});
            tr.track.residency  = context::TrackResidency::HostDirect;
            pinned              = PinnedHostBuffer(tr.arena.size());
            tr.track.arena_base = pinned.span();
            tr.track.arena_base.data =
                static_cast<std::byte*>(pinned.mapped_view(0).device_address);
        }

        // A six-digit base-16 dot product is exactly representable by both
        // codecs. This gives an integer CPU oracle even at the kth tie.
        const int max_blocks = extended ? 1048577 : 65537;
        std::vector<int> scores(max_blocks);
        std::vector<std::uint8_t> keys(tr.page_bytes * ((max_blocks + 15) / 16));
        XorShift64 rng(127);
        for (int g = 0; g < max_blocks; ++g) {
            int v = 0;
            switch (c.pattern) {
            case Ascending:
                v = g;
                break;
            case Descending:
                v = max_blocks - g;
                break;
            case Ties:
                v = g % 5;
                break;
            case Random:
                v = static_cast<int>(rng.uniform(0, 65536));
                break;
            case Zero:
                break;
            }
            scores[g]  = v;
            auto* page = keys.data() + keys.size() - (1 + g / 16) * tr.page_bytes;
            for (int j = 0; j < 6; ++j) {
                const float digit = (v >> (4 * j)) & 15;
                const int ix      = (g % 16) * c.dim + j;
                if (c.fp8)
                    page[ix] = __nv_fp8_e4m3(digit).__x;
                else {
                    auto bits = float_to_bf16_bits_rn(digit);
                    std::memcpy(page + 2 * ix, &bits, 2);
                }
            }
            if (c.fp8) std::fill_n(page + tr.s_off + (g % 16) * (c.dim / 128), c.dim / 128, 127);
        }
        // The last page contains just one initialized block. Leave both unused
        // key codes and UE8M0 scales poisoned even in the host-direct fixture.
        const int key_bytes = c.dim * (c.fp8 ? 1 : 2);
        std::fill_n(keys.data() + key_bytes, 15 * key_bytes, test_poison::kU8AllOnes);
        if (c.fp8) {
            std::fill_n(keys.data() + tr.s_off + c.dim / 128, 15 * (c.dim / 128),
                        test_poison::kU8AllOnes);
        }
        if (c.host)
            std::memcpy(pinned.data() + pinned.size() - keys.size(), keys.data(), keys.size());
        else
            h2d_sync(tr.arena.data() + tr.arena.span().bytes - keys.size(), keys.data(),
                     keys.size());
        std::vector<std::uint16_t> q(n * c.dim * c.heads), w(n * c.heads, float_to_bf16_bits_rn(1));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 6; ++j)
                q[i * c.dim * c.heads + j] = float_to_bf16_bits_rn(1 << (4 * j));
        if (c.rotate) {
            // A Sylvester row rotates to a positive impulse. Weight six
            // independent heads to reconstruct the base-16 score exactly.
            for (int i = 0; i < n; ++i) {
                for (unsigned h = 0; h < 6; ++h) {
                    w[i * c.heads + h] = float_to_bf16_bits_rn(1 << (4 * h));
                    for (unsigned d = 0; d < 128; ++d)
                        q[(i * c.heads + h) * 128 + d] =
                            float_to_bf16_bits_rn((std::popcount(h & d) & 1) ? -1.f : 1.f);
                }
            }
        }
        std::vector<int> rows(b), cu(b + 1), pos(n), valid(b, 1), ids(n * k), cnt(n), ends(n);
        DeviceBuffer eb(0, n * 4);
        for (int i = 0; i < b; ++i) {
            cu[i + 1] = cu[i] + (i ? 1 : t);
            if (c.layout == Padded) {
                constexpr int live[] = {0, 1, 3, 4};
                valid[i] = t == 1 ? (i % 16 == 3) : live[i];
            }
        }
        DeviceBuffer qb(0, q.size() * 2), wb(0, w.size() * 2), pb(0, n * 4), rb(0, b * 4),
            vb(0, b * 4), cb(0, (b + 1) * 4), ib(0, n * k * 4), nb(0, n * 4);
        h2d_sync(qb.data(), q.data(), qb.span().bytes);
        h2d_sync(wb.data(), w.data(), wb.span().bytes);
        h2d_sync(rb.data(), rows.data(), b * 4);
        h2d_sync(vb.data(), valid.data(), b * 4);
        h2d_sync(cb.data(), cu.data(), (b + 1) * 4);
        const int columns = ragged ? n : t, batches = ragged ? 1 : b;
        Tensor qt(qb.span(), DType::BF16, {c.dim, c.heads, columns, batches});
        auto wt =
            geom.weighted ? Tensor(wb.span(), DType::BF16, {c.heads, columns, batches}) : Tensor{};
        Tensor pt(pb.span(), DType::I32, {columns, batches}), rt(rb.span(), DType::I32, {b});
        SparseBlockSelection out{Tensor(ib.span(), DType::I32, {k, columns, batches}),
                                 Tensor(nb.span(), DType::I32, {columns, batches}),
                                 Tensor(eb.span(), DType::I32, {columns, batches})};
        auto bytes = ragged ? sparse_block_indexer_ragged_workspace_capacity_bytes(geom, 1, n, 1, b)
                            : sparse_block_indexer_workspace_capacity_bytes(geom, b, 1, t);
        DeviceBuffer scratch(0, bytes);
        WorkspaceArena ws(scratch.span());
        cudaGraph_t graph{};
        cudaGraphExec_t instance{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        if (ragged) {
            RaggedBatchView batch{};
            batch.positions    = pt;
            batch.cu_seqlens   = Tensor(cb.span(), DType::I32, {b + 1});
            batch.table_rows   = rt;
            batch.total_tokens = n;
            batch.num_seqs     = b;
            batch.max_seqlen   = t;
            sparse_block_indexer(qt, wt, tr.track, 0, batch, geom, ws, out, exec);
        } else {
            auto vc = c.layout == Padded ? Tensor(vb.span(), DType::I32, {b}) : Tensor{};
            sparse_block_indexer(qt, wt, tr.track, 0, pt, vc, rt, geom, ws, out, exec);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        std::size_t nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
        CHECK(nodes >= 1);
        CHECK(nodes <= 3 + std::size_t(c.rotate));
        CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
        std::vector<int> lengths{0,    k - 1, k,    k + 1, 512,   1024,
                                 4096, 4097,  8192, 16384, 65536, 65537};
        if (extended) lengths.push_back(max_blocks);
        if (t >= 512) lengths = {512, 4096, 8192, 16384, 65536};
        if (c.heads == 32 && c.pattern == Ties && c.top == 512 && c.layout == Uniform)
            lengths = n > 256 ? std::vector<int>{513, 1025}
                              : std::vector<int>{128, 512, 4096, 32768, 65536};
        // Cross a leaf boundary within one causal query group. A subgroup
        // can finish inside a partially filled leaf while another continues.
        const bool staggered = c.heads == 32 && c.pattern == Ties && c.layout == Uniform &&
                               t == 16 && (b == 1 || b == 16);
        if (staggered) lengths.push_back(b == 1 ? 16385 : 4097);
        // Short final parents straddle a 4096-pool boundary. Depending
        // on position they receive an empty, partial or complete leaf.
        const bool partial = c.heads == 32 && b == 1 && (t == 4 || t == 8);
        if (partial) lengths.insert(lengths.end(), {8193, 16385, 20481, 32769, 33280, 65537});
        if (c.layout != Uniform) lengths = {b == 8 ? 16384 : 65536};
        std::map<int, std::vector<int>> expected;
        for (int visible : lengths) {
            CAPTURE(visible);
            std::fill(pos.begin(), pos.end(), visible * 4 - 1);
            if (partial && visible > 8192) std::iota(pos.begin(), pos.end(), visible * 4 - t);
            if (staggered)
                for (int row = 0; row < b; ++row)
                    std::iota(pos.begin() + row * t, pos.begin() + (row + 1) * t, visible * 4 - t);
            if (c.layout == Padded) std::fill(pos.begin(), pos.end(), 65535);
            if (c.layout == Skew) std::fill(pos.begin() + 1, pos.end(), b == 16 ? 1023 : 511);
            if (ragged) {
                std::iota(pos.begin(), pos.begin() + t, 32768);
                std::fill(pos.begin() + t, pos.end(), 4095);
            }
            test_poison::poison_u8_ff(scratch, stream);
            test_poison::poison_u8_ff(ib, stream);
            test_poison::poison_u8_ff(nb, stream);
            test_poison::poison_u8_ff(eb, stream);
            h2d_sync(pb.data(), pos.data(), n * 4);
            CUDA_CHECK(cudaGraphLaunch(instance, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            d2h_sync(ids.data(), ib.data(), ib.span().bytes);
            d2h_sync(cnt.data(), nb.data(), nb.span().bytes);
            d2h_sync(ends.data(), eb.data(), eb.size());
            for (int i = 0; i < n; ++i) {
                CAPTURE(i);
                int v = c.layout == Padded && i % t >= valid[i / t] ? 0 : (pos[i] + 1) / 4;
                const int expected_end =
                    c.layout == Padded && i % t >= valid[i / t] ? 0 : pos[i] + 1;
                REQUIRE(ends[i] == expected_end);
                REQUIRE(cnt[i] == std::min(v, k));
                if (!expected.count(v)) {
                    auto& ref = expected[v];
                    ref.resize(v);
                    std::iota(ref.begin(), ref.end(), 0);
                    if (v > k) {
                        std::partial_sort(
                            ref.begin(), ref.begin() + k, ref.end(), [&](int x, int y) {
                                return scores[x] == scores[y] ? x < y : scores[x] > scores[y];
                            });
                        ref.resize(k);
                        std::sort(ref.begin(), ref.end());
                    }
                }
                auto start = ids.begin() + i * k;
                if (v > k) std::sort(start, start + k);
                REQUIRE(std::equal(expected[v].begin(), expected[v].end(), start));
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}

TEST_CASE("sparse_block_indexer: unsupported target fails fast") {
    if (common::target_capabilities().has_sparse_attention) { return; }
    const SparseBlockIndexerGeometry geom{128, 4, 4, 512, false};
    CHECK_THROWS_AS((void)sparse_block_indexer_workspace_capacity_bytes(geom, 1, 1, 1),
                    std::runtime_error);
    CHECK_THROWS_AS((void)sparse_block_indexer_ragged_workspace_capacity_bytes(geom, 1, 1, 1, 1),
                    std::runtime_error);
}
