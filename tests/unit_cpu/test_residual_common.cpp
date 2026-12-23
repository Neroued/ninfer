#include "ninfer/artifact/formats.h"
#include "ninfer/core/nf4.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/qsa.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/residual/mhc.h"
#include "ninfer/ops/residual/ple.h"
#include "common/attention/indexer_operands.h"
#include "common/attention/qsa_operands.h"
#include "common/residual/operands.h"
#include "common/residual/mhc_operands.h"
#include "common/testing/residual/mhc_reference.h"
#include "ninfer/core/execution_arena.h"
#include "common/testing/attention/reference.h"
#include "common/testing/residual/reference.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "doctest.h"

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

namespace {

alignas(256) std::uint8_t kBufA[65536];
alignas(256) std::uint8_t kBufB[65536];
alignas(256) std::uint8_t kBufC[65536];
alignas(256) std::uint8_t kBufD[65536];
alignas(256) std::uint8_t kBufE[65536];

Tensor dummy_tensor(void* ptr, DType dt, std::initializer_list<std::int32_t> dims) {
    std::size_t elems = 1;
    for (auto d : dims) { elems *= static_cast<std::size_t>(d); }
    return Tensor(MemorySpan{static_cast<std::byte*>(ptr), elems * dtype_size(dt), MemoryKind::Cpu, -1}, dt, dims);
}

} // namespace

TEST_SUITE("residual_and_qsa_common") {

TEST_CASE("QuantLayout::RowPagedG32_4K geometry, offsets, and artifact format round-trip") {
    CHECK(artifact::layout_name(QuantLayout::RowPagedG32_4K) == "row_paged_g32_4k_v1");
    CHECK(artifact::parse_layout("row_paged_g32_4k_v1") == QuantLayout::RowPagedG32_4K);

    const std::uint64_t shape[2]{100, 128};
    const auto g = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, shape);
    CHECK(g.alignment == 4096);
    CHECK(g.group_size == 32);
    CHECK(g.code_bytes_per_row == 128);
    CHECK(g.scale_row_bytes == 8);
    CHECK(g.row_bytes == 136);
    CHECK(g.rows_per_page == 30); // floor(4096 / 136) = 30
    CHECK(g.page_count == 4);     // ceil(100 / 30) = 4
    CHECK(g.bytes == 4 * 4096);
    CHECK(weight_paged_row_offset(g, 0) == 0);
    CHECK(weight_paged_row_offset(g, 29) == 29 * 136);
    CHECK(weight_paged_row_offset(g, 30) == 4096);
    CHECK(weight_scale_offset(g, 30, 0) == 4096 + 128);
    CHECK(weight_scale_offset(g, 30, 3) == 4096 + 128 + 6);

    const std::uint64_t bad_k[2]{10, 16};
    CHECK_THROWS_AS((void)weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, bad_k),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)weight_geometry(QType::BF16, QuantLayout::RowPagedG32_4K, shape),
                    std::invalid_argument);
}

TEST_CASE("HC gated_residual validation and FP64 reference consistency") {
    constexpr std::int32_t H = 16;
    constexpr std::int32_t M = 3;
    auto emb  = dummy_tensor(kBufA, DType::BF16, {H, M});
    auto nw   = dummy_tensor(kBufB, DType::BF16, {H, 4});
    auto res  = dummy_tensor(kBufC, DType::BF16, {H, 4, M});
    auto norm = dummy_tensor(kBufD, DType::BF16, {H, 4, M});

    const auto v = validate_hc_expand_norm(emb, nw, 1e-6F, res, norm);
    CHECK(v.hidden_size == H);
    CHECK(v.tokens == M);
    CHECK_THROWS_AS((void)validate_hc_expand_norm(emb, nw, 0.0F, res, norm), std::invalid_argument);
    CHECK_THROWS_AS((void)validate_hc_expand_norm(emb, nw, 1e-6F, res, res), std::invalid_argument);

    // Combine allows in-place residual, forbids partial overlap
    auto blk = dummy_tensor(kBufA, DType::BF16, {H, M});
    auto inj = dummy_tensor(kBufB, DType::FP32, {4, M});
    CHECK_NOTHROW((void)validate_hc_combine(res, blk, inj, res));
    CHECK_NOTHROW((void)validate_hc_combine(res, blk, inj, norm));

    // FP64 reference: expand_norm + combine + stream_mean
    std::vector<std::uint16_t> h_emb(H * M);
    std::vector<std::uint16_t> h_nw(H * 4);
    for (std::size_t i = 0; i < h_emb.size(); ++i) {
        h_emb[i] = float_to_bf16_bits_rn(0.25F * static_cast<float>((i % 7) - 3));
    }
    for (std::size_t i = 0; i < h_nw.size(); ++i) {
        h_nw[i] = float_to_bf16_bits_rn(0.1F * static_cast<float>(i % 4));
    }
    std::vector<std::uint16_t> h_res;
    std::vector<double> h_norm;
    reference_hc_expand_norm_f64(h_emb, h_nw, H, M, 1e-6F, h_res, h_norm);
    CHECK(h_res.size() == static_cast<std::size_t>(H * 4 * M));
    std::vector<double> h_mean;
    reference_hc_stream_mean_f64(h_res, H, M, h_mean);
    for (std::size_t i = 0; i < h_emb.size(); ++i) {
        CHECK(h_mean[i] == doctest::Approx(bf16_bits_to_float(h_emb[i])).epsilon(1e-6));
    }
}

TEST_CASE("PLE 3-format lookup reference (NF4 RowPagedG16_4K, Q8 RowSplit & RowPagedG32_4K, BF16)") {
    constexpr std::uint32_t W    = 32;
    constexpr std::uint32_t Rows = 64;
    NgramHashParameters hash{};
    hash.multipliers = {0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL};
    for (std::size_t h = 0; h < kPleNgramHeads; ++h) {
        hash.vocab_sizes[h] = 4;
        hash.offsets[h]     = static_cast<std::uint32_t>(h * 4);
    }

    // Verify p == eos forces o := eos on heads >= 8
    CHECK(ngram_hash_row(7, 2, 99, 10, hash, 2) == ngram_hash_row(7, 2, 2, 10, hash, 2));

    // Build identical Q8 data in BOTH RowSplit and RowPagedG32_4K and verify bit-identical lookup!
    const std::uint64_t q8_shape[2]{Rows, W};
    const auto g_split = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, q8_shape);
    const auto g_paged = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, q8_shape);
    std::vector<std::uint8_t> buf_split(g_split.bytes, 0);
    std::vector<std::uint8_t> buf_paged(g_paged.bytes, 0);
    const std::uint16_t sc_f16 = float_to_fp16_bits_rn(0.0625F);
    for (std::uint32_t r = 0; r < Rows; ++r) {
        const auto poff = weight_paged_row_offset(g_paged, r);
        for (std::uint32_t d = 0; d < W; ++d) {
            const auto v = static_cast<std::int8_t>((static_cast<int>(r * 3 + d) % 100) - 50);
            buf_split[r * g_split.code_bytes_per_row + d] = static_cast<std::uint8_t>(v);
            buf_paged[poff + d]                           = static_cast<std::uint8_t>(v);
        }
        std::memcpy(buf_split.data() + g_split.scale_offset + r * g_split.scale_row_bytes, &sc_f16,
                    2);
        std::memcpy(buf_paged.data() + poff + g_paged.code_bytes_per_row, &sc_f16, 2);
    }

    const std::vector<std::int32_t> tids{11, 22, 2, 33};
    const std::vector<std::int32_t> valid{4};
    const std::vector<std::int32_t> tails{5, 6};

    const HostPleShard sh_split{QType::Q8_G32_FP16, QuantLayout::RowSplit, buf_split, nullptr,
                                0, Rows, W};
    const HostPleShard sh_paged{QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, buf_paged, nullptr,
                                0, Rows, W};
    std::vector<std::uint16_t> out_split, out_paged;
    reference_ngram_embedding_lookup(tids, valid, tails, 4, 1, hash, 2, {&sh_split, 1}, out_split);
    reference_ngram_embedding_lookup(tids, valid, tails, 4, 1, hash, 2, {&sh_paged, 1}, out_paged);
    CHECK(out_split == out_paged);

    // BF16 Contiguous + NF4 RowPagedG16_4K smoke test
    const auto lut = make_nf4_bf16_lut(1.0F);
    const auto g_nf4 = weight_geometry(QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K, q8_shape);
    std::vector<std::uint8_t> buf_nf4(g_nf4.bytes, 0);
    const HostPleShard sh_nf4{QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K, buf_nf4, &lut,
                              0, Rows, W};
    std::vector<std::uint16_t> out_nf4;
    reference_ngram_embedding_lookup(tids, valid, tails, 4, 1, hash, 2, {&sh_nf4, 1}, out_nf4);
    CHECK(out_nf4.size() == static_cast<std::size_t>(kPleNgramHeads * W * 4));

    std::vector<std::uint8_t> buf_bf16(static_cast<std::size_t>(Rows) * W * 2U, 0);
    const HostPleShard sh_bf16{QType::BF16, QuantLayout::Contiguous, buf_bf16, nullptr, 0, Rows, W};
    std::vector<std::uint16_t> out_bf16;
    reference_ngram_embedding_lookup(tids, valid, tails, 4, 1, hash, 2, {&sh_bf16, 1}, out_bf16);
    CHECK(out_bf16.size() == out_nf4.size());

    // Workspace monotonicity for arbitrary large T/B
    const auto ws_small = ple_gate_conv_add_scratch_bytes(2048, 8, 4, true);
    const auto ws_large = ple_gate_conv_add_scratch_bytes(2048, 512, 32, true);
    CHECK(ws_small > 0);
    CHECK(ws_large > ws_small);
}

TEST_CASE("PLE token tail extraction validates batched and ragged operands") {
    constexpr int B = 3, T = 4, N = 7;
    const auto ids      = dummy_tensor(kBufA, DType::I32, {T + 2, B}).slice(0, 0, T);
    const auto packed   = dummy_tensor(kBufA, DType::I32, {N});
    const auto accepted = dummy_tensor(kBufB, DType::I32, {B});
    const auto live     = dummy_tensor(kBufC, DType::I32, {B});
    const auto offsets  = dummy_tensor(kBufD, DType::I64, {B});
    const MemorySpan arena{reinterpret_cast<std::byte*>(kBufE), sizeof(kBufE)};
    const PleTokenTailView state{
        {arena, offsets, offsets, 256, B}, {16, 32, 8, DType::I32, 2}, 1};
    const RaggedBatchView batch{dummy_tensor(kBufB, DType::I32, {B + 1}), {}, {}, B, N, T};

    const auto batched =
        validate_ple_token_tail_extract(ids, &accepted, nullptr, state, state, &live);
    CHECK_FALSE(batched.is_ragged);
    CHECK(batched.tokens == T);
    CHECK(batched.num_seqs == B);
    CHECK_NOTHROW(
        (void)validate_ple_token_tail_extract(ids, &accepted, nullptr, state, state, nullptr));
    const auto ragged =
        validate_ple_token_tail_extract(packed, nullptr, &batch, state, state, nullptr);
    CHECK(ragged.is_ragged);
    CHECK(ragged.tokens == N);
    CHECK(ragged.num_seqs == B);

    auto bad_pitch    = ids;
    bad_pitch.nb[1]   = 4 * T + 1;
    auto short_pitch  = ids;
    short_pitch.nb[1] = 4 * (T - 1);
    for (const auto& bad :
         {dummy_tensor(kBufA, DType::FP32, {T, B}), dummy_tensor(kBufA, DType::I32, {T, B, 2}),
          ids.permute({1, 0, 2, 3}), bad_pitch, short_pitch}) {
        CHECK_THROWS_AS(
            (void)validate_ple_token_tail_extract(bad, &accepted, nullptr, state, state, &live),
            std::invalid_argument);
    }
    for (const auto& bad : {Tensor{}, dummy_tensor(kBufB, DType::I32, {B - 1}),
                            dummy_tensor(kBufB, DType::FP32, {B})}) {
        CHECK_THROWS_AS(
            (void)validate_ple_token_tail_extract(ids, &bad, nullptr, state, state, &live),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_ple_token_tail_extract(ids, &accepted, nullptr, state, state, &bad),
            std::invalid_argument);
    }
    for (const auto& bad : {Tensor{}, accepted, dummy_tensor(kBufD, DType::I64, {B, 2}),
                            dummy_tensor(kBufD, DType::I64, {B - 1})}) {
        auto after              = state;
        after.state.dst_offsets = bad;
        CHECK_THROWS_AS((void)validate_ple_token_tail_extract(packed, nullptr, &batch, state,
                                                              after, nullptr),
                        std::invalid_argument);
    }
    auto small                            = state;
    small.token_ids_field.per_layer_bytes = sizeof(std::int32_t);
    CHECK_THROWS_AS(
        (void)validate_ple_token_tail_extract(ids, &accepted, nullptr, small, state, nullptr),
        std::invalid_argument);
    CHECK_THROWS_AS(
        (void)validate_ple_token_tail_extract(ids, &accepted, nullptr, state, small, nullptr),
        std::invalid_argument);
    auto bad_batch       = batch;
    bad_batch.cu_seqlens = accepted;
    CHECK_THROWS_AS((void)validate_ple_token_tail_extract(packed, nullptr, &bad_batch, state,
                                                          state, nullptr),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        (void)validate_ple_token_tail_extract(ids, nullptr, &batch, state, state, nullptr),
        std::invalid_argument);
}

TEST_CASE("SparseBlockIndexer and QSA O(1) workspace and exact FP64 references") {
    const SparseBlockIndexerGeometry qsa_g{128, 4, 4, 512, false};
    const SparseBlockIndexerGeometry kpool_g{128, 32, 4, 512, true};

    const auto ws_q1   = compute_sparse_block_indexer_workspace_bytes(qsa_g, 1, 170);
    const auto ws_q64  = compute_sparse_block_indexer_workspace_bytes(qsa_g, 64, 170);
    const auto ws_kp   = compute_sparse_block_indexer_workspace_bytes(kpool_g, 64, 170);
    const auto ws_q4096 = compute_sparse_block_indexer_workspace_bytes(qsa_g, 4096, 170);
    CHECK(ws_q1 > 0);
    CHECK(ws_q64 >= ws_q1);
    CHECK(ws_kp >= ws_q64);
    CHECK(ws_q4096 >= ws_q64);
    CHECK(ws_q4096 <= (42ULL << 20));

    // Exact tie-break test: identical keys must select smallest logical block ids 0..top_k-1
    const SparseBlockIndexerGeometry small_g{16, 4, 4, 4, false};
    std::vector<std::uint16_t> q_bf16(16 * 4, float_to_bf16_bits_rn(1.0F));
    std::vector<double> k_f64(16 * 12, 0.5);
    std::vector<std::int32_t> ids;
    std::int32_t count = 0;
    reference_sparse_block_indexer_f64(q_bf16, {}, k_f64, 47, small_g, ids, count);
    CHECK(count == 4);
    CHECK(ids == std::vector<std::int32_t>{0, 1, 2, 3});

    // Weighted KPool strictly ranks highest block first
    k_f64[16 * 9 + 0] = 4.0;
    const SparseBlockIndexerGeometry small_w{16, 4, 4, 4, true};
    const std::vector<double> hw{0.5, 1.0, 2.0, 0.25};
    reference_sparse_block_indexer_f64(q_bf16, hw, k_f64, 47, small_w, ids, count);
    CHECK(count == 4);
    CHECK(ids[0] == 9);

    // QSA Sparse GQA O(1) workspace + Hadamard round-trip check
    const AttentionHeadGeometry qsa_attn{256, 16, 4};
    AttentionKvFormat kv_fmt{}; kv_fmt.k_quant = context::KvQuantFormat::None; kv_fmt.v_quant = context::KvQuantFormat::None; kv_fmt.v_unquantized_dtype = DType::FP16;
    const auto gqa_ws1  = compute_qsa_sparse_gqa_workspace_bytes(qsa_attn, kv_fmt, 1, 1, 1, 0, 170);
    const auto gqa_ws64 = compute_qsa_sparse_gqa_workspace_bytes(qsa_attn, kv_fmt, 1, 1, 64, 0, 170);
    CHECK(gqa_ws1 > 0);
    CHECK(gqa_ws64 >= gqa_ws1);

    // QSA tail extract across block boundary (F0 = 2, accepted = 3 -> F1 = 5, r = 1, s = 4)
    std::vector<std::uint16_t> before_rk(kQsaIndexHeadDim * 3, 1);
    std::array<std::int32_t, 3> before_rope{10, 11, 12};
    std::vector<std::uint16_t> rec_rk(kQsaIndexHeadDim * 4, 0);
    for (std::int32_t d = 0; d < kQsaIndexHeadDim; ++d) {
        rec_rk[2 * kQsaIndexHeadDim + d] = static_cast<std::uint16_t>(0x3C00 + d);
    }
    std::vector<std::int32_t> rec_rope{100, 101, 102, 200, 201, 202, 300, 301, 302, 400, 401, 402};
    std::vector<std::uint16_t> after_rk;
    std::array<std::int32_t, 3> after_rope{};
    reference_qsa_tail_extract(before_rk, before_rope, rec_rk, rec_rope, 2, 3, after_rk, after_rope);
    CHECK(after_rope == std::array<std::int32_t, 3>{300, 301, 302});
    CHECK(after_rk[0] == 0x3C00);
    CHECK(after_rk[kQsaIndexHeadDim] == 0);
}

} // TEST_SUITE

TEST_CASE("mHC validation rejects malformed projection, coefficients, aliases and tap strides") {
    auto view = [](int slot, DType type, std::initializer_list<int> dims) {
        return Tensor(kBufA + slot * 2048, MemoryKind::Device, 0, type, dims);
    };
    auto x = view(0, DType::BF16, {16, 2, 6}), y = view(1, DType::BF16, {16, 6});
    MhcCoefficients c{view(2, DType::FP32, {2, 6}), view(3, DType::FP32, {2, 2, 6})};
    MhcPreWeights weights{
        {}, view(4, DType::BF16, {8}), view(5, DType::FP32, {3}), view(6, DType::FP32, {16})};
    auto& f  = weights.projection;
    f.ndim   = 2;
    f.layout = QuantLayout::Contiguous;
    f.qtype  = QType::BF16;
    f.n = f.shape[0] = f.padded_shape[0] = 8;
    f.k = f.shape[1] = f.padded_shape[1] = 32;
    f.memory_kind                        = MemoryKind::Device;
    f.device_id                          = 0;
    f.qdata = f.payload = kBufB;
    f.payload_bytes     = 512;
    auto updated        = x;
    MhcParams p;
    MhcPreOutputs out{view(7, DType::BF16, {16, 6}),
                      {view(8, DType::FP32, {2, 6}), view(9, DType::FP32, {2, 2, 6})}};
    Tensor aux{};
    ActivationPacket packet{};
    packet.opaque_storage = {reinterpret_cast<std::byte*>(kBufA + 12 * 2048), 512,
                             MemoryKind::Device, 0};
    ActivationPacketPlan plan{.packet_bytes = 512, .requires_bf16 = false};
    auto tap      = view(10, DType::BF16, {16, 3, 2});
    tap.nb[1]     = 34;
    tap.nb[2]     = 112;
    auto validate = [&] {
        WorkspaceArena arena(
            {reinterpret_cast<std::byte*>(kBufC), sizeof(kBufC), MemoryKind::Device, 0});
        mhc::validate({.form    = mhc::Form::PostPre,
                       .input   = x,
                       .block   = &y,
                       .coeff   = &c,
                       .weights = &weights,
                       .params  = &p,
                       .updated = &updated,
                       .out     = &out,
                       .tap     = &tap,
                       .aux     = &aux},
                      &arena, 0);
    };
    CHECK_NOTHROW(validate());
    SUBCASE("auxiliary shape") { aux = x; }
    SUBCASE("auxiliary dtype") { aux = view(11, DType::FP32, {16, 6}); }
    SUBCASE("auxiliary alias") { aux = out.block_input; }
    SUBCASE("missing plan") { out.packet = &packet; }
    SUBCASE("missing packet") { out.packet_plan = &plan; }
    SUBCASE("missing both outputs") { out.block_input = {}; }
    SUBCASE("packet with auxiliary input") {
        aux             = view(11, DType::BF16, {16, 6});
        out.packet      = &packet;
        out.packet_plan = &plan;
        CHECK_NOTHROW(validate());
        out.block_input = {};
        CHECK_NOTHROW(validate());
        SUBCASE("BF16 still required") { plan.requires_bf16 = true; }
        SUBCASE("insufficient packet storage") { --packet.opaque_storage.bytes; }
        SUBCASE("wrong device") { packet.opaque_storage.device_id = 1; }
        SUBCASE("packet alias") { packet.opaque_storage.data = static_cast<std::byte*>(aux.data); }
    }
    SUBCASE("partial overlap") { updated.data = kBufA + 16; }
    SUBCASE("live coefficients") { out.coefficients.mix = c.mix; }
    SUBCASE("wrong dtype") { weights.scale.dtype = DType::I32; }
    SUBCASE("projection size") { --f.payload_bytes; }
    SUBCASE("projection layout") { f.layout = QuantLayout::RowScale; }
    SUBCASE("gamma device") { weights.gamma.device_id = 1; }
    SUBCASE("invalid iterations") { p.sinkhorn_iters = 0; }
    SUBCASE("invalid epsilon") { p.coeff_epsilon = 0; }
    SUBCASE("tap columns overlap") { tap.nb[1] = 30; }
    SUBCASE("tap batch overlap") { tap.nb[2] = 96; }
    SUBCASE("tap alignment") { tap.nb[2] = 113; }
    SUBCASE("tap shape") { tap.ne[2] = 3; }
    SUBCASE("tap alias") { tap.data = y.data; }
    CHECK_THROWS_AS(validate(), std::invalid_argument);
}

TEST_CASE("mHC workspace intervals reject invalid dimensions and include internal maxima") {
    using mhc::Form;
    for (auto g : {MhcGeometry{4096, 4}, MhcGeometry{5120, 4}, MhcGeometry{256, 3}}) {
        for (auto form : {Form::Pre, Form::ExpandPre, Form::PostPre, Form::PostMeanNorm}) {
            for (auto first : {1, 6, 31, 140, 451, 618}) {
                for (bool stage : {false, true}) {
                    std::size_t peak = 0;
                    for (int m = first; m <= 701; ++m)
                        peak = std::max(peak, mhc::capacity(form, g, m, m, 48, stage));
                    CHECK(mhc::capacity(form, g, first, 701, 48, stage) == peak);
                }
            }
        }
    }
    for (auto g : {MhcGeometry{0, 4}, MhcGeometry{15, 2}, MhcGeometry{5120, 1}})
        CHECK_THROWS_AS(mhc::capacity(Form::Pre, g, 1, 1, 48), std::invalid_argument);
    CHECK_THROWS_AS(mhc::capacity(Form::Pre, {}, 0, 2, 48), std::invalid_argument);
    CHECK_THROWS_AS(mhc::capacity(Form::Pre, {}, 2, 1, 48), std::invalid_argument);
    CHECK_THROWS_AS(mhc::capacity(Form::Pre, {}, 1, 2, -1), std::invalid_argument);
}

TEST_CASE("mHC post oracle averages the rounded residual before normalization") {
    std::vector<std::uint16_t> x(32, 0x3f80), y(16, 0x3f80), tap(16), gamma(16, 0x3f80);
    const Tensor t(tap.data(), MemoryKind::Cpu, -1, DType::BF16, {16, 1, 1});
    const Tensor w(gamma.data(), MemoryKind::Cpu, -1, DType::BF16, {16});
    const float post[]{0.003F, 0.004F}, mix[]{1, 0, 0, 1};
    const auto ref = reference_mhc_post_f64({16, 2}, x, y, post, mix, w, 1.F, &t);
    CHECK(ref.residual[0] == 0x3f80);
    CHECK(ref.residual[16] == 0x3f81);
    CHECK(tap.front() == 0x3f80);
    const double mean = 1. + 1. / 256.;
    CHECK(ref.hidden.front() ==
          doctest::Approx(mean / std::sqrt(mean * mean + 1.)).epsilon(1.e-12));
}

TEST_CASE("mHC adds the auxiliary branch before scaling without BF16 rounding") {
    std::vector<std::uint16_t> x(32, 0x3f80), y(16, 0x3f80), aux(16, 0x3b00);
    const Tensor gamma(y.data(), MemoryKind::Cpu, -1, DType::BF16, {16});
    const float post[]{1, 1}, mix[]{-1, 0, 0, -1};
    const auto ref = reference_mhc_post_f64({16, 2}, x, y, post, mix, gamma, 1.F, nullptr, {}, false, aux);
    CHECK(ref.residual == std::vector<std::uint16_t>(32, 0x3b00));
}
