#include "ninfer/ops/residual/ple.h"
#include "common/target_hardware.h"

#include "ninfer/context/types.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/nf4.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_view.h"
#include "common/testing/residual/reference.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "../common/test_support.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

struct OwnedTensor {
    DeviceBuffer buf;
    Tensor tensor;
};

OwnedTensor alloc_tensor(const DeviceContext& dev, DType dt,
                         std::initializer_list<std::int32_t> dims) {
    std::size_t elems = 1;
    for (auto d : dims) { elems *= static_cast<std::size_t>(d); }
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(256, elems * dtype_size(dt)));
    Tensor t(buf.span(), dt, dims);
    return {std::move(buf), t};
}

OwnedTensor upload_bf16(const DeviceContext& dev, std::initializer_list<std::int32_t> dims,
                        const std::vector<std::uint16_t>& h) {
    auto o = alloc_tensor(dev, DType::BF16, dims);
    h2d_sync(o.tensor.data, h.data(), h.size() * 2U);
    return o;
}

OwnedTensor upload_i32(const DeviceContext& dev, std::initializer_list<std::int32_t> dims,
                       const std::vector<std::int32_t>& h) {
    auto o = alloc_tensor(dev, DType::I32, dims);
    h2d_sync(o.tensor.data, h.data(), h.size() * 4U);
    return o;
}

OwnedTensor upload_i64(const DeviceContext& dev, std::initializer_list<std::int32_t> dims,
                       const std::vector<std::int64_t>& h) {
    auto o = alloc_tensor(dev, DType::I64, dims);
    h2d_sync(o.tensor.data, h.data(), h.size() * 8U);
    return o;
}

NgramHashParameters make_hash_params(std::uint32_t vocab_per_head) {
    NgramHashParameters p{};
    p.multipliers = {0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL};
    for (int h = 0; h < kPleNgramHeads; ++h) {
        p.vocab_sizes[h] = vocab_per_head + static_cast<std::uint32_t>(h * 7);
        p.offsets[h]     = (h == 0) ? 0U : (p.offsets[h - 1] + p.vocab_sizes[h - 1]);
    }
    return p;
}

void invalidate_offset(OwnedTensor& offsets, int seq) {
    constexpr auto invalid = static_cast<std::int64_t>(context::kInvalidByteOffset);
    h2d_sync(static_cast<std::int64_t*>(offsets.tensor.data) + seq, &invalid, sizeof(invalid));
}

struct OwnedStateArena {
    DeviceBuffer arena;
    OwnedTensor src_offs;
    OwnedTensor dst_offs;
    StateImageBatchView view{};
    StateFieldSlice field{};
};

OwnedStateArena make_state_arena(const DeviceContext& dev, std::int32_t num_seqs, DType dtype,
                                 std::size_t per_layer_bytes, const void* init_data = nullptr) {
    const std::size_t img_bytes = ((per_layer_bytes + 255U) / 256U) * 256U;
    OwnedStateArena st;
    st.arena = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256, img_bytes * num_seqs * 2U));
    std::vector<std::int64_t> src_o(num_seqs), dst_o(num_seqs);
    for (int b = 0; b < num_seqs; ++b) {
        src_o[b] = static_cast<std::int64_t>(b) * static_cast<std::int64_t>(img_bytes);
        dst_o[b] = static_cast<std::int64_t>(num_seqs + b) * static_cast<std::int64_t>(img_bytes);
    }
    if (init_data != nullptr) {
        for (int b = 0; b < num_seqs; ++b) {
            h2d_sync(static_cast<std::byte*>(st.arena.data()) + src_o[b],
                     static_cast<const std::byte*>(init_data) + b * per_layer_bytes, per_layer_bytes);
        }
    }
    st.src_offs = upload_i64(dev, {num_seqs}, src_o);
    st.dst_offs = upload_i64(dev, {num_seqs}, dst_o);

    st.view.arena_base  = st.arena.span();
    st.view.src_offsets = st.src_offs.tensor;
    st.view.dst_offsets = st.dst_offs.tensor;
    st.view.image_bytes = img_bytes;
    st.view.num_seqs    = num_seqs;

    st.field.offset_bytes       = 0;
    st.field.layer_stride_bytes = img_bytes;
    st.field.per_layer_bytes    = per_layer_bytes;
    st.field.dtype              = dtype;
    st.field.layers             = 1;
    return st;
}

} // namespace

TEST_SUITE("ops_residual_ple") {

TEST_CASE("ngram_embedding_lookup all 3 formats (NF4 / Q8 RowSplit & RowPagedG32_4K / BF16) batched & ragged + Graph") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    auto run_format = [&](QType fmt, QuantLayout lay, std::uint32_t W, bool irregular_shards,
                          bool ragged, bool use_graph) {
        const auto hash = make_hash_params(64);
        const std::uint32_t total_rows =
            hash.offsets[kPleNgramHeads - 1] + hash.vocab_sizes[kPleNgramHeads - 1];
        const int H   = static_cast<int>(W) * kPleNgramHeads;
        const int eos = 2;

        // Build 3 shards (leaving a gap at the end when irregular_shards=true to test +0 fill!)
        std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
        if (!irregular_shards) {
            const std::uint32_t per = (total_rows + 2U) / 3U;
            ranges = {{0, per}, {per, per}, {2 * per, per}};
        } else {
            ranges = {{0, 300}, {350, 400}, {800, 200}};
        }

        const auto nf4_lut = make_nf4_bf16_lut(1.0F);
        OwnedTensor d_lut{};
        if (fmt == QType::NF4_G16_E4M3FN) {
            std::vector<std::uint16_t> h_lut(nf4_lut.words.begin(), nf4_lut.words.end());
            d_lut = upload_bf16(dev, {16, 128}, h_lut);
        }

        std::vector<std::vector<std::uint8_t>> host_bufs(ranges.size());
        std::vector<DeviceBuffer> dev_bufs;
        std::vector<HostPleShard> h_shards;
        std::vector<PleTableShard> d_shards;

        for (std::size_t si = 0; si < ranges.size(); ++si) {
            const std::uint32_t r0   = ranges[si].first;
            const std::uint32_t rows = ranges[si].second;
            const std::uint64_t shape[2]{rows, W};
            const auto geom = weight_geometry(fmt, lay, shape);
            auto& buf       = host_bufs[si];
            buf.assign(geom.bytes, 0);

            if (fmt == QType::NF4_G16_E4M3FN) {
                for (std::uint32_t r = 0; r < rows; ++r) {
                    const auto off = weight_paged_row_offset(geom, r);
                    for (std::uint32_t i = 0; i < W / 2; ++i) {
                        buf[off + i] = static_cast<std::uint8_t>((r * 37 + i * 13 + si * 7) & 0xFFU);
                    }
                    for (std::uint32_t g = 0; g < W / 16; ++g) {
                        buf[off + W / 2 + g] = static_cast<std::uint8_t>(16 + ((r + g * 5) % 96));
                    }
                }
            } else if (fmt == QType::Q8_G32_FP16 && lay == QuantLayout::RowPagedG32_4K) {
                for (std::uint32_t r = 0; r < rows; ++r) {
                    const auto off = weight_paged_row_offset(geom, r);
                    for (std::uint32_t d = 0; d < W; ++d) {
                        const auto v = static_cast<std::int8_t>(static_cast<int>((r * 29 + d * 7) % 201) - 100);
                        buf[off + d] = static_cast<std::uint8_t>(v);
                    }
                    for (std::uint32_t g = 0; g < W / 32; ++g) {
                        const float sc = 0.01F + 0.002F * static_cast<float>((r + g) % 15);
                        const __half h = __float2half_rn(sc);
                        std::uint16_t bits = 0;
                        std::memcpy(&bits, &h, 2);
                        std::memcpy(buf.data() + off + W + g * 2U, &bits, 2);
                    }
                }
            } else if (fmt == QType::Q8_G32_FP16 && lay == QuantLayout::RowSplit) {
                for (std::uint32_t r = 0; r < rows; ++r) {
                    for (std::uint32_t d = 0; d < W; ++d) {
                        const auto v = static_cast<std::int8_t>(static_cast<int>((r * 19 + d * 11) % 201) - 100);
                        buf[static_cast<std::size_t>(r) * geom.code_bytes_per_row + d] = static_cast<std::uint8_t>(v);
                    }
                    for (std::uint32_t g = 0; g < W / 32; ++g) {
                        const float sc = 0.015F + 0.001F * static_cast<float>((r + g) % 17);
                        const __half h = __float2half_rn(sc);
                        std::uint16_t bits = 0;
                        std::memcpy(&bits, &h, 2);
                        std::memcpy(buf.data() + geom.scale_offset +
                                        static_cast<std::size_t>(r) * geom.scale_row_bytes + g * 2U,
                                    &bits, 2);
                    }
                }
            } else { // BF16 Contiguous
                for (std::uint32_t r = 0; r < rows; ++r) {
                    for (std::uint32_t d = 0; d < W; ++d) {
                        const float val = uniform_f32(static_cast<std::uint64_t>(r) * W + d, 901 + si, -1.0F, 1.0F);
                        const std::uint16_t b = float_to_bf16_bits_rn(val);
                        std::memcpy(buf.data() + (static_cast<std::size_t>(r) * W + d) * 2U, &b, 2);
                    }
                }
            }

            dev_bufs.emplace_back(dev.device_id(), std::max<std::size_t>(256, buf.size()));
            h2d_sync(dev_bufs.back().data(), buf.data(), buf.size());

            h_shards.push_back({fmt, lay, buf, (fmt == QType::NF4_G16_E4M3FN) ? &nf4_lut : nullptr,
                                r0, rows, W});
            PleTableShard ds{};
            ds.format         = fmt;
            ds.layout         = lay;
            ds.data           = dev_bufs.back().span();
            ds.nf4_decode_lut = (fmt == QType::NF4_G16_E4M3FN) ? d_lut.tensor : Tensor{};
            ds.row_begin      = r0;
            ds.rows           = rows;
            ds.width          = W;
            d_shards.push_back(ds);
        }

        const int B = 4;
        const int T = 6;
        std::vector<std::int32_t> h_ids(B * T);
        std::vector<std::int32_t> h_valid{6, 0, 1, 5};
        std::vector<std::int32_t> h_tails(B * 2);
        for (int b = 0; b < B; ++b) {
            h_tails[b * 2 + 0] = (b == 1) ? eos : (100 + b * 7);
            h_tails[b * 2 + 1] = (b == 2) ? eos : (200 + b * 11);
            for (int t = 0; t < T; ++t) {
                h_ids[b * T + t] = t >= h_valid[b] ? -1
                                   : ((b + t) % 5 == 0) ? eos : (300 + b * 19 + t * 23);
            }
        }

        auto st_tail = make_state_arena(dev, B, DType::I32, 2 * sizeof(std::int32_t), h_tails.data());
        invalidate_offset(st_tail.src_offs, 3);
        test_poison::poison_u8_ff(st_tail.arena.span().subspan(3 * st_tail.view.image_bytes,
                                                               st_tail.view.image_bytes),
                                  cuda_stream_of(exec));
        h_tails[6] = h_tails[7] = eos;
        PleTokenTailView before_view{st_tail.view, st_tail.field, 0};

        if (!ragged) {
            std::vector<std::uint16_t> ref_emb;
            reference_ngram_embedding_lookup(h_ids, h_valid, h_tails, T, B, hash, eos, h_shards,
                                             ref_emb);
            auto d_ids   = upload_i32(dev, {T, B}, h_ids);
            auto d_valid = upload_i32(dev, {B}, h_valid);
            auto d_emb   = alloc_tensor(dev, DType::BF16, {H, T, B});
            test_poison::poison_bf16_qnan(d_emb.buf, cuda_stream_of(exec));

            if (use_graph) {
                cudaGraph_t graph{};
                cudaGraphExec_t ge{};
                CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeGlobal));
                ngram_embedding_lookup(d_ids.tensor, d_valid.tensor, before_view, hash, eos,
                                       d_shards, d_emb.tensor, exec);
                CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
                CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge, cuda_stream_of(exec)));
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                CUDA_CHECK(cudaGraphExecDestroy(ge));
                CUDA_CHECK(cudaGraphDestroy(graph));
            } else {
                ngram_embedding_lookup(d_ids.tensor, d_valid.tensor, before_view, hash, eos,
                                       d_shards, d_emb.tensor, exec);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            }

            std::vector<std::uint16_t> got(ref_emb.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_emb.tensor.data, got.size() * 2U, cudaMemcpyDeviceToHost));
            CHECK(got == ref_emb); // BIT-EXACT!
        } else {
            // Pack valid tokens into ragged sequence
            std::vector<std::int32_t> cu{0}, r_ids;
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < h_valid[b]; ++t) { r_ids.push_back(h_ids[b * T + t]); }
                cu.push_back(static_cast<std::int32_t>(r_ids.size()));
            }
            const int N = static_cast<int>(r_ids.size());
            std::vector<std::uint16_t> ref_batched;
            reference_ngram_embedding_lookup(h_ids, h_valid, h_tails, T, B, hash, eos, h_shards,
                                             ref_batched);
            std::vector<std::uint16_t> ref_rag(static_cast<std::size_t>(N) * H);
            int cur = 0;
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < h_valid[b]; ++t, ++cur) {
                    std::memcpy(ref_rag.data() + static_cast<std::size_t>(cur) * H,
                                ref_batched.data() + (static_cast<std::size_t>(b) * T + t) * H,
                                static_cast<std::size_t>(H) * 2U);
                }
            }
            auto d_cu  = upload_i32(dev, {B + 1}, cu);
            auto d_ids = upload_i32(dev, {N}, r_ids);
            auto d_emb = alloc_tensor(dev, DType::BF16, {H, N});
            test_poison::poison_bf16_qnan(d_emb.buf, cuda_stream_of(exec));
            RaggedBatchView rb{};
            rb.cu_seqlens   = d_cu.tensor;
            rb.num_seqs     = B;
            rb.total_tokens = N;
            rb.max_seqlen   = T;
            ngram_embedding_lookup(d_ids.tensor, rb, before_view, hash, eos, d_shards, d_emb.tensor,
                                   exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            std::vector<std::uint16_t> got(ref_rag.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_emb.tensor.data, got.size() * 2U, cudaMemcpyDeviceToHost));
            CHECK(got == ref_rag); // BIT-EXACT!
        }
    };

    run_format(QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K, 128, false, false, true);
    run_format(QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K, 160, true, false, false);
    run_format(QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K, 64, false, true, false);
    run_format(QType::Q8_G32_FP16, QuantLayout::RowSplit, 128, false, false, false);
    run_format(QType::Q8_G32_FP16, QuantLayout::RowSplit, 64, true, true, false);
    run_format(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, 128, false, false, true);
    run_format(QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, 160, true, true, false);
    run_format(QType::BF16, QuantLayout::Contiguous, 128, false, false, false);
    run_format(QType::BF16, QuantLayout::Contiguous, 72, true, true, false);
}

TEST_CASE("ple_gate_conv_add Cluster & Large-T/B fallback, ple_gate, ple_conv_add, ple_state_extract") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    auto run_gate_conv = [&](int H, int T, int B, bool with_norm, bool update_state,
                             bool inplace_state, bool inplace_res, bool use_graph, bool cold = false,
                             std::vector<int> counts = {}, bool separate_arenas = false,
                             int record_padding = 0) {
        INFO("H=" << H << " T=" << T << " B=" << B << " update=" << update_state
                  << " state alias=" << inplace_state << " residual alias=" << inplace_res);
        const int D = H * 4;
        const std::uint64_t seed = static_cast<std::uint64_t>(H) * 17 + T * 31 + B * 7;
        auto hkey  = make_host_bf16(static_cast<std::size_t>(D) * T * B, seed + 1, 0.7F);
        // Near epsilon the normalized gate retains sensitivity to the gate
        // score, including wrong residuals read at internal time boundaries.
        auto hval  = make_host_bf16(static_cast<std::size_t>(H) * T * B, seed + 2,
                                          T >= 256 ? 0.003F : 0.7F);
        const auto hres  = make_host_bf16(static_cast<std::size_t>(D) * T * B, seed + 3, 0.8F);
        const auto hnk   = make_host_bf16(static_cast<std::size_t>(D), seed + 4, 0.3F);
        const auto hnq   = make_host_bf16(static_cast<std::size_t>(D), seed + 5, 0.3F);
        const auto hnc   = make_host_bf16(static_cast<std::size_t>(D), seed + 6, 0.3F);
        const auto hkern = make_host_bf16(static_cast<std::size_t>(D) * 4, seed + 7, 0.4F);
        const auto hhist = make_host_bf16(static_cast<std::size_t>(D) * 9 * B, seed + 8, 0.6F);
        const auto hhcw  = make_host_bf16(static_cast<std::size_t>(D), seed + 9, 0.25F);
        std::vector<std::int32_t> hvalid(B), hlive(B, 1), hoffs(B, 0);
        for (int b = 0; b < B; ++b) { hvalid[b] = std::max(1, T - (b % std::max(1, T))); }
        if (!counts.empty()) {
            REQUIRE(counts.size() == hvalid.size());
            hvalid = counts;
        }
        for (int b = 0; b < B; ++b) {
            const int first = b * T + hvalid[b];
            const int tail = T - hvalid[b];
            std::fill_n(hkey.begin() + first * D, tail * D, test_poison::kBf16QuietNaN);
            std::fill_n(hval.begin() + first * H, tail * H, test_poison::kBf16QuietNaN);
        }
        if (B > 1) { hlive[B - 1] = 0; }
        if (record_padding) {
            for (int b = 0; b < B; ++b) { hoffs[b] = b + 1; }
        }

        auto st = make_state_arena(dev, B, DType::BF16, static_cast<std::size_t>(D) * 9 * 2U,
                                   hhist.data());
        auto ref_hist = hhist;
        if (cold) {
            invalidate_offset(st.src_offs, 1);
            invalidate_offset(st.dst_offs, 2);
            test_poison::poison_bf16_qnan(st.arena.span().subspan(st.view.image_bytes,
                                                                 st.view.image_bytes),
                                          cuda_stream_of(exec));
            std::fill_n(ref_hist.begin() + D * 9, D * 9, 0);
        }
        std::vector<std::uint16_t> ref_gated, ref_rec, ref_upd, ref_after;
        std::vector<double> ref_norm;
        reference_ple_gate_conv_add_f64(
            hkey, hval, hres, hnk, hnq, hnc, hkern, ref_hist, hvalid, H, T, B, 1e-6F,
            with_norm ? std::span<const std::uint16_t>(hhcw) : std::span<const std::uint16_t>{},
            1e-6F, ref_gated, ref_rec, ref_upd, with_norm ? &ref_norm : nullptr, &ref_after);
        // If live[b]==0 and in-place state update, after state stays equal to before history!
        if (update_state && B > 1 && hlive[B - 1] == 0) {
            std::memcpy(ref_after.data() + static_cast<std::size_t>(B - 1) * D * 9,
                        hhist.data() + static_cast<std::size_t>(B - 1) * D * 9,
                        static_cast<std::size_t>(D) * 9 * 2U);
        }

        auto dkey  = upload_bf16(dev, {H, 4, T, B}, hkey);
        auto dval  = upload_bf16(dev, {H, T, B}, hval);
        auto dres  = upload_bf16(dev, {H, 4, T, B}, hres);
        auto dnk   = upload_bf16(dev, {H, 4}, hnk);
        auto dnq   = upload_bf16(dev, {H, 4}, hnq);
        auto dnc   = upload_bf16(dev, {H, 4}, hnc);
        auto dkern = upload_bf16(dev, {D, 4}, hkern);
        auto dhcw  = upload_bf16(dev, {H, 4}, hhcw);
        auto dvalc = upload_i32(dev, {B}, hvalid);
        auto dlive = upload_i32(dev, {B}, hlive);
        auto doffs = upload_i32(dev, {B}, hoffs);
        auto dupd  = alloc_tensor(dev, DType::BF16, {H, 4, T, B});
        test_poison::poison_bf16_qnan(dupd.buf, cuda_stream_of(exec));
        auto dnorm = alloc_tensor(dev, DType::BF16, {H, 4, T, B});
        test_poison::poison_bf16_qnan(dnorm.buf, cuda_stream_of(exec));
        const int record_cols = T + (record_padding ? B : 0);
        const int record_stride = record_cols + record_padding;
        auto drec = alloc_tensor(dev, DType::BF16, {D, record_stride, B});
        test_poison::poison_bf16_qnan(drec.buf, cuda_stream_of(exec));
        drec.tensor.ne[1] = record_cols;

        // Pre-copy before into dst slot too so live[b]==0 verification is deterministic
        if (!inplace_state) {
            for (int b = 0; b < B; ++b) {
                const std::size_t per = static_cast<std::size_t>(D) * 9 * 2U;
                h2d_sync(static_cast<std::byte*>(st.arena.data()) + (B + b) * st.view.image_bytes,
                         hhist.data() + static_cast<std::size_t>(b) * D * 9, per);
            }
        }
        PleConvStateView before_st{st.view, st.field, 0};
        PleConvStateView after_st{st.view, st.field, 0};
        if (inplace_state) {
            // Distinct device arrays can resolve to exactly the same slots.
            CUDA_CHECK(cudaMemcpyAsync(st.dst_offs.tensor.data, st.src_offs.tensor.data, B * 8U,
                                       cudaMemcpyDeviceToDevice, cuda_stream_of(exec)));
            dev.synchronize();
        } else if (separate_arenas) {
            const auto bytes = st.view.image_bytes * B;
            before_st.state.arena_base = st.arena.span().subspan(0, bytes);
            after_st.state.arena_base  = st.arena.span().subspan(bytes, bytes);
            after_st.state.dst_offsets = st.src_offs.tensor;
        }

        const std::size_t ws_bytes =
            ple_gate_conv_add_workspace_capacity_bytes(H, T, B, update_state);
        DeviceBuffer ws_buf(dev.device_id(), ws_bytes);
        test_poison::poison_u8_ff(ws_buf, cuda_stream_of(exec));
        WorkspaceArena ws(ws_buf.span());

        PleProjectionView proj{dkey.tensor, dval.tensor};
        PleGateParameters gparams{dnk.tensor, dnq.tensor, dnc.tensor, 1e-6F};
        PleConvRecordWindowView rec_win{drec.tensor, doffs.tensor};
        PleConvNormOutput norm_out{dhcw.tensor, 1e-6F, dnorm.tensor};
        Tensor& upd_ref = inplace_res ? dres.tensor : dupd.tensor;

        if (use_graph) {
            cudaGraph_t graph{};
            cudaGraphExec_t ge{};
            CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(exec), cudaStreamCaptureModeGlobal));
            ple_gate_conv_add(proj, dres.tensor, gparams, dkern.tensor, dvalc.tensor, before_st,
                              update_state ? nullptr : &rec_win,
                              update_state ? &after_st : nullptr, &dlive.tensor, upd_ref,
                              with_norm ? &norm_out : nullptr, ws, exec);
            CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(exec), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ge, cuda_stream_of(exec)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            if (record_padding) {
                // Replay the same graph with the two history rows exchanged.
                REQUIRE(B == 2);
                std::vector<std::uint16_t> first(D);
                CUDA_CHECK(cudaMemcpy(first.data(), upd_ref.data, D * 2U, cudaMemcpyDeviceToHost));
                std::vector<double> expected(D);
                std::transform(ref_upd.begin(), ref_upd.begin() + D, expected.begin(), bf16_bits_to_float);
                CHECK(compare_bf16_vs_f64(first, expected).rel_l2 < 4e-3);
                const std::int64_t offsets[] = {static_cast<std::int64_t>(st.view.image_bytes), 0};
                h2d_sync(st.src_offs.tensor.data, offsets, sizeof(offsets));
                CUDA_CHECK(cudaGraphLaunch(ge, cuda_stream_of(exec)));
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                std::rotate(ref_hist.begin(), ref_hist.begin() + D * 9, ref_hist.end());
                reference_ple_gate_conv_add_f64(
                    hkey, hval, hres, hnk, hnq, hnc, hkern, ref_hist, hvalid, H, T, B, 1e-6F,
                    hhcw, 1e-6F, ref_gated, ref_rec, ref_upd, &ref_norm, &ref_after);
            }
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            ple_gate_conv_add(proj, dres.tensor, gparams, dkern.tensor, dvalc.tensor, before_st,
                              update_state ? nullptr : &rec_win,
                              update_state ? &after_st : nullptr, &dlive.tensor, upd_ref,
                              with_norm ? &norm_out : nullptr, ws, exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        }

        std::vector<std::uint16_t> got_upd(ref_upd.size());
        CUDA_CHECK(cudaMemcpy(got_upd.data(), upd_ref.data, got_upd.size() * 2U, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> got_norm(ref_norm.size()), got_rec(update_state ? 0 : drec.buf.size() / 2);
        if (with_norm) {
            CUDA_CHECK(cudaMemcpy(got_norm.data(), dnorm.tensor.data, got_norm.size() * 2U, cudaMemcpyDeviceToHost));
        }
        if (!update_state) {
            CUDA_CHECK(cudaMemcpy(got_rec.data(), drec.tensor.data, got_rec.size() * 2U, cudaMemcpyDeviceToHost));
        }
        // A corrupt halo can affect just a few columns of a long sequence.
        std::vector<std::uint16_t> column(D);
        std::vector<double> expected(D);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                INFO("b=" << b << " count=" << hvalid[b] << " t=" << t);
                const auto start = (b * T + t) * D;
                if (t >= hvalid[b]) {
                    const auto zero = [](auto v) { return v == 0x0000U; };
                    CHECK(std::all_of(got_upd.begin() + start, got_upd.begin() + start + D, zero));
                    if (with_norm) {
                        CHECK(std::all_of(got_norm.begin() + start, got_norm.begin() + start + D, zero));
                    }
                }
                std::copy_n(got_upd.begin() + start, D, column.begin());
                std::transform(ref_upd.begin() + start, ref_upd.begin() + start + D,
                               expected.begin(), bf16_bits_to_float);
                CHECK(compare_bf16_vs_f64(column, expected).rel_l2 < 4e-3);
                if (with_norm) {
                    std::copy_n(got_norm.begin() + start, D, column.begin());
                    std::copy_n(ref_norm.begin() + start, D, expected.begin());
                    CHECK(compare_bf16_vs_f64(column, expected).rel_l2 < 4e-3);
                }
                if (!update_state && t < hvalid[b]) {
                    const auto rec_start = (b * record_stride + hoffs[b] + t) * D;
                    std::copy_n(got_rec.begin() + rec_start, D, column.begin());
                    std::transform(ref_rec.begin() + start, ref_rec.begin() + start + D,
                                   expected.begin(), bf16_bits_to_float);
                    CHECK(compare_bf16_vs_f64(column, expected).rel_l2 < 4e-3);
                }
            }
        }
        if (record_padding) {
            for (int b = 0; b < B; ++b) {
                auto row = got_rec.begin() + b * record_stride * D;
                const auto untouched = [](auto v) { return v == test_poison::kBf16QuietNaN; };
                CHECK(std::all_of(row, row + hoffs[b] * D, untouched));
                CHECK(std::all_of(row + (hoffs[b] + T) * D, row + record_stride * D, untouched));
            }
        }
        if (update_state) {
            for (int b = 0; b < B; ++b) {
                const std::size_t off_b = inplace_state ? (b * st.view.image_bytes)
                                                        : ((B + b) * st.view.image_bytes);
                std::vector<std::uint16_t> got_h(static_cast<std::size_t>(D) * 9);
                CUDA_CHECK(cudaMemcpy(got_h.data(),
                                      static_cast<const std::byte*>(st.arena.data()) + off_b,
                                      got_h.size() * 2U, cudaMemcpyDeviceToHost));
                if (!hlive[b] || (cold && b == 2)) {
                    CHECK(std::equal(got_h.begin(), got_h.end(), hhist.begin() + b * D * 9));
                    continue;
                }
                // Old history is copied verbatim, including cold-start zeros.
                const int retained = D * std::max(0, 9 - hvalid[b]);
                CHECK(std::equal(got_h.begin(), got_h.begin() + retained,
                                 ref_after.begin() + b * D * 9));
                std::vector<double> ref_h(got_h.size());
                for (std::size_t i = 0; i < got_h.size(); ++i) {
                    ref_h[i] = static_cast<double>(
                        bf16_bits_to_float(ref_after[static_cast<std::size_t>(b) * D * 9 + i]));
                }
                CHECK(compare_bf16_vs_f64(got_h, ref_h).rel_l2 < 4e-3);
            }
        }
    };

    // Physical launch boundaries, nonuniform record starts and padded batch strides.
    for (auto [t, padding] : {std::pair{1, 1}, {255, 3}, {256, 2}, {257, 5}, {512, 4}}) {
        run_gate_conv(2048, t, 2, true, false, false, false, true, false, {}, false, padding);
    }

    // Keep the final row inactive for state writes. The other rows exercise
    // the history shift, including a completely empty live sequence.
    for (int t : {1, 4, 8, 9, 256, 512}) {
        std::vector<int> counts;
        for (int n : {0, 1, 2, 8, 9, 255, 256, 257, 512}) {
            if (n <= t) { counts.push_back(n); }
        }
        counts.push_back(t);
        run_gate_conv(2048, t, static_cast<int>(counts.size()), true, true, true, true, true,
                      false, counts);
    }
    for (int t : {256, 512}) {
        run_gate_conv(2048, t, 1, false, true, true, false, false, false, {1});
        run_gate_conv(2048, t, 4, true, true, false, false, true, true, {t, 2, 8, 9});
        run_gate_conv(2048, t, 3, false, true, false, false, true, false, {t, 1, 0}, true);
        for (bool inplace : {false, true}) {
            run_gate_conv(2048, t, 1, true, false, false, inplace, true);
        }
    }

    // SM12x Thread Block Cluster fused path (T=1, 2, 3, 4, 8; H=2048 & 2560; in-place & out-of-place; Graph)
    run_gate_conv(2048, 1, 2, true, true, true, true, true);
    run_gate_conv(2048, 3, 2, true, true, true, false, false);
    run_gate_conv(2048, 8, 2, false, true, false, true, true);
    run_gate_conv(2560, 4, 2, true, false, false, false, false);
    // Seamless large T/B & generalized H separated compact-scale path!
    run_gate_conv(2048, 20, 3, true, true, true, false, false);
    run_gate_conv(2048, 4, 12, false, true, false, true, false);
    run_gate_conv(512, 4, 2, true, true, true, false, false);
    for (const int t : {1, 4, 20}) {
        run_gate_conv(2048, t, 4, true, true, false, false, true, true);
    }
    run_gate_conv(512, 4, 4, false, true, false, false, false, true);
}

TEST_CASE("ple_token_tail_extract preserves raw IDs across checkpoints and graph replays") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int eos = 73, canary = -9999;
    constexpr auto invalid = static_cast<std::int64_t>(context::kInvalidByteOffset);

    auto run = [&](int T, const std::vector<int>& lengths, bool ragged, bool inplace) {
        const int B = static_cast<int>(lengths.size());
        INFO("T=" << T << " B=" << B << " ragged=" << ragged << " inplace=" << inplace);
        const int pitch = T + 3;
        std::vector<int> starts{0}, live(B, 1);
        for (int len : lengths) { starts.push_back(starts.back() + (ragged ? len : pitch)); }
        if (!ragged && B > 7) { live[7] = 0; }
        std::vector<int> ids(starts.back());
        auto tokens = ragged ? alloc_tensor(dev, DType::I32, {starts.back()})
                             : alloc_tensor(dev, DType::I32, {pitch, B});
        if (!ragged) { tokens.tensor = tokens.tensor.slice(0, 0, T); }
        auto columns = ragged ? upload_i32(dev, {B + 1}, starts) : upload_i32(dev, {B}, lengths);
        auto mask = upload_i32(dev, {B}, live);
        const RaggedBatchView batch{columns.tensor, {}, {}, B, starts.back(), T};

        // Two slots per sequence. Compare every word, including unused layers and padding.
        auto st = make_state_arena(dev, B, DType::I32, 2 * sizeof(int));
        const auto image_bytes = static_cast<std::int64_t>(st.view.image_bytes);
        const int words = static_cast<int>(st.view.image_bytes / sizeof(int));
        std::vector<int> expected(2 * B * words, canary), got(expected.size());
        std::vector<std::int64_t> src(B), dst(B);
        constexpr int src_word = 4 + 8, cow_word = 8 + 2 * 12;
        for (int b = 0; b < B; ++b) {
            src[b] = (b == 2 || b == 3) ? invalid : b * image_bytes;
            dst[b] = (inplace ? b : B + b) * image_bytes;
            if (b == 6) { dst[b] = invalid; }
            expected[b * words + src_word] = 100 + b;
            expected[b * words + src_word + 1] = b == 1 ? eos : 500 + b;
        }
        h2d_sync(st.src_offs.tensor.data, src.data(), B * sizeof(src[0]));
        h2d_sync(st.dst_offs.tensor.data, dst.data(), B * sizeof(dst[0]));
        h2d_sync(st.arena.data(), expected.data(), expected.size() * sizeof(int));
        PleTokenTailView before{st.view, {16, 32, 8, DType::I32, 3}, 1};
        PleTokenTailView cow{st.view, {32, 48, 8, DType::I32, 3}, 2};
        if (!inplace) {
            before.state.dst_offsets = {};
            cow.state.src_offsets = st.dst_offs.tensor;
        }
        const auto& after = inplace ? before : cow;

        cudaGraph_t graph{};
        cudaGraphExec_t ge{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        if (ragged) {
            ple_token_tail_extract(tokens.tensor, batch, before, eos, after, exec);
        } else {
            ple_token_tail_extract(tokens.tensor, columns.tensor, before, eos, after,
                                   B == 1 ? nullptr : &mask.tensor, exec);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay) {
            INFO("replay=" << replay);
            std::vector<int> accepted = lengths;
            // First capture a shorter checkpoint. Replay with full acceptance at the same address.
            if (!ragged && !inplace && replay == 0) {
                for (auto& n : accepted) { n = std::min(n, 2); }
            }
            if (!ragged) { h2d_sync(columns.tensor.data, accepted.data(), B * sizeof(int)); }
            for (int i = 0; i < starts.back(); ++i) { ids[i] = 0x40000000 + replay * 10000 + i; }
            if (B > 4 && T >= 2) { ids[starts[4] + 1] = eos; }
            h2d_sync(tokens.tensor.data, ids.data(), ids.size() * sizeof(int));
            CUDA_CHECK(cudaGraphLaunch(ge, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            for (int b = 0; b < B; ++b) {
                if (dst[b] == invalid || !live[b]) { continue; }
                std::vector<int> history{eos, eos};
                if (src[b] != invalid) {
                    std::copy_n(expected.begin() + b * words + src_word, 2, history.begin());
                }
                const int n = std::clamp(accepted[b], 0, T);
                const auto begin = ids.begin() + starts[b];
                history.insert(history.end(), begin, begin + n);
                const int out = inplace ? b * words + src_word : (B + b) * words + cow_word;
                std::copy_n(history.end() - 2, 2, expected.begin() + out);
            }
            CUDA_CHECK(cudaMemcpy(got.data(), st.arena.data(), got.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost));
            CHECK(got == expected);
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(graph));
    };

    for (bool inplace : {false, true}) {
        for (int T : {1, 4, 8}) {
            const int counts[] = {1, 0, 1, 0, 2, 5, 2, 1, -1, T + 3, T};
            for (int B : {1, 16, 300}) {
                std::vector<int> lengths(B);
                for (int b = 0; b < B; ++b) { lengths[b] = counts[b % std::size(counts)]; }
                run(T, lengths, false, inplace);
            }
        }
        run(128, {1, 0, 1, 0, 2, 17, 2, 128, 0}, true, inplace);
    }
}

TEST_CASE("PLE cold convolution and exact extraction with independently absent destinations") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr int H = 512, D = H * kPleStreams, B = 4, T = 5;
    constexpr int words = kPleConvHistory * D;
    const auto one = float_to_bf16_bits_rn(1.0F);
    const auto two = float_to_bf16_bits_rn(2.0F);
    const auto warm = float_to_bf16_bits_rn(2.0F / (1.0F + std::exp(-2.0F)));
    std::vector<std::uint16_t> history(B * words, two);
    std::fill_n(history.begin() + words, 2 * words, test_poison::kBf16QuietNaN);
    // Only t-9 contributes, so all five outputs directly distinguish cold and warm.
    std::vector<std::uint16_t> kernel(D * kPleConvTaps);
    std::fill_n(kernel.begin(), D, one);
    auto dkern = upload_bf16(dev, {D, kPleConvTaps}, kernel);
    auto counts = upload_i32(dev, {B}, {T, T, T, T});
    auto accepted = upload_i32(dev, {B}, {2, 0, 3, T});
    auto live = upload_i32(dev, {B}, {1, 1, 1, 1});
    auto offsets = upload_i32(dev, {B}, {0, 0, 0, 0});
    auto cu = upload_i32(dev, {B + 1}, {0, T, 2*T, 3*T, B*T});
    RaggedBatchView batch{};
    batch.cu_seqlens = cu.tensor;
    batch.num_seqs = B;
    batch.total_tokens = B * T;
    batch.max_seqlen = T;
    for (const bool ragged : {false, true}) {
        auto st = make_state_arena(dev, B, DType::BF16, words * 2U, history.data());
        invalidate_offset(st.src_offs, 1);
        invalidate_offset(st.src_offs, 2);
        invalidate_offset(st.dst_offs, 3);
        PleConvStateView state{st.view, st.field, 0};
        auto* dst = static_cast<std::byte*>(st.arena.data()) + B * st.view.image_bytes;
        h2d_sync(dst, history.data(), history.size() * 2U);
        const int tokens = ragged ? B * T : T;
        const int rows = ragged ? 1 : B;
        auto zero = upload_bf16(dev, {H, 4, tokens, rows}, std::vector<std::uint16_t>(D * T * B));
        auto gated = upload_bf16(dev, {H, 4, tokens, rows}, std::vector<std::uint16_t>(D * T * B));
        auto updated = alloc_tensor(dev, DType::BF16, {H, 4, tokens, rows});
        test_poison::poison_bf16_qnan(updated.buf, cuda_stream_of(exec));
        auto rec = upload_bf16(dev, {D, tokens, rows}, std::vector<std::uint16_t>(D * T * B, one));
        if (ragged) {
            ple_conv_add(zero.tensor, gated.tensor, dkern.tensor, batch, state, rec.tensor,
                         updated.tensor, exec);
            ple_state_extract(state, rec.tensor, batch, state, exec);
        } else {
            ple_conv_add(zero.tensor, gated.tensor, dkern.tensor, counts.tensor, state,
                         {rec.tensor, offsets.tensor}, updated.tensor, exec);
            ple_state_extract(state, {rec.tensor, counts.tensor}, accepted.tensor, state,
                              live.tensor, exec);
        }
        dev.synchronize();
        std::vector<std::uint16_t> got(D * T * B), after(B * words), before(B * words);
        CUDA_CHECK(cudaMemcpy(got.data(), updated.tensor.data, got.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(after.data(), dst, after.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(before.data(), st.arena.data(), before.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(before == history);
        const int kept[] = {ragged ? T : 2, ragged ? T : 0, ragged ? T : 3, 0};
        for (int b = 0; b < B; ++b) {
            const bool cold = b == 1 || b == 2;
            std::vector<std::uint16_t> expected(words, cold ? 0 : two);
            std::fill(expected.end() - kept[b] * D, expected.end(), one);
            CHECK(std::equal(expected.begin(), expected.end(), after.begin() + b * words));
            CHECK(std::all_of(got.begin() + b * T * D, got.begin() + (b + 1) * T * D,
                              [&](auto x) { return x == (cold ? 0 : warm); }));
        }
    }
}

TEST_CASE("ple_gate + ple_conv_add + ple_state_extract (Ragged Prefill & Batched Spec Verify)") {
    if (!common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev(0);
    const auto exec = dev.compute_view();

    const int H = 2048;
    const int D = H * 4;
    const int B = 3;
    std::vector<int> lens{18, 5, 11};
    std::vector<std::int32_t> cu{0};
    for (int l : lens) { cu.push_back(cu.back() + l); }
    const int N = cu.back();

    const auto hkey  = make_host_bf16(static_cast<std::size_t>(D) * N, 101, 0.7F);
    const auto hval  = make_host_bf16(static_cast<std::size_t>(H) * N, 102, 0.7F);
    const auto hres  = make_host_bf16(static_cast<std::size_t>(D) * N, 103, 0.8F);
    const auto hnk   = make_host_bf16(static_cast<std::size_t>(D), 104, 0.3F);
    const auto hnq   = make_host_bf16(static_cast<std::size_t>(D), 105, 0.3F);
    const auto hnc   = make_host_bf16(static_cast<std::size_t>(D), 106, 0.3F);
    const auto hkern = make_host_bf16(static_cast<std::size_t>(D) * 4, 107, 0.4F);
    const auto hhist = make_host_bf16(static_cast<std::size_t>(D) * 9 * B, 108, 0.6F);
    const auto hhcw  = make_host_bf16(static_cast<std::size_t>(D), 109, 0.25F);

    auto dcu   = upload_i32(dev, {B + 1}, cu);
    auto dkey  = upload_bf16(dev, {H, 4, N}, hkey);
    auto dval  = upload_bf16(dev, {H, N}, hval);
    auto dres  = upload_bf16(dev, {H, 4, N}, hres);
    auto dnk   = upload_bf16(dev, {H, 4}, hnk);
    auto dnq   = upload_bf16(dev, {H, 4}, hnq);
    auto dnc   = upload_bf16(dev, {H, 4}, hnc);
    auto dkern = upload_bf16(dev, {D, 4}, hkern);
    auto dhcw  = upload_bf16(dev, {H, 4}, hhcw);
    auto drec  = alloc_tensor(dev, DType::BF16, {D, N});
    test_poison::poison_bf16_qnan(drec.buf, cuda_stream_of(exec));
    auto dgat  = alloc_tensor(dev, DType::BF16, {H, 4, N});
    test_poison::poison_bf16_qnan(dgat.buf, cuda_stream_of(exec));
    auto dupd  = alloc_tensor(dev, DType::BF16, {H, 4, N});
    test_poison::poison_bf16_qnan(dupd.buf, cuda_stream_of(exec));
    auto dnorm = alloc_tensor(dev, DType::BF16, {H, 4, N});
    test_poison::poison_bf16_qnan(dnorm.buf, cuda_stream_of(exec));

    auto st = make_state_arena(dev, B, DType::BF16, static_cast<std::size_t>(D) * 9 * 2U,
                               hhist.data());
    PleConvStateView before_st{st.view, st.field, 0};
    PleConvStateView after_st{st.view, st.field, 0};
    after_st.state.dst_offsets = st.src_offs.tensor; // in-place state extract!

    RaggedBatchView rb{};
    rb.cu_seqlens   = dcu.tensor;
    rb.num_seqs     = B;
    rb.total_tokens = N;
    rb.max_seqlen   = 18;

    PleProjectionView proj{dkey.tensor, dval.tensor};
    PleGateParameters gparams{dnk.tensor, dnq.tensor, dnc.tensor, 1e-6F};
    PleConvNormOutput norm_out{dhcw.tensor, 1e-6F, dnorm.tensor};

    ple_gate(proj, dres.tensor, gparams, rb, drec.tensor, dgat.tensor, exec);
    ple_conv_add(dres.tensor, dgat.tensor, dkern.tensor, rb, before_st, drec.tensor, dupd.tensor,
                 exec, &norm_out);
    ple_state_extract(before_st, drec.tensor, rb, after_st, exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    std::vector<std::uint16_t> got_upd(static_cast<std::size_t>(D) * N);
    std::vector<std::uint16_t> got_norm(static_cast<std::size_t>(D) * N);
    CUDA_CHECK(cudaMemcpy(got_upd.data(), dupd.tensor.data, got_upd.size() * 2U, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_norm.data(), dnorm.tensor.data, got_norm.size() * 2U, cudaMemcpyDeviceToHost));

    // Verify each sequence in the ragged batch independently against FP64 reference!
    for (int b = 0; b < B; ++b) {
        const int off = cu[b];
        const int L   = lens[b];
        std::vector<std::int32_t> val1{L};
        std::vector<std::uint16_t> rk, rg, ru, ra;
        std::vector<double> rn;
        reference_ple_gate_conv_add_f64(
            std::span<const std::uint16_t>(hkey.data() + static_cast<std::size_t>(off) * D, L * D),
            std::span<const std::uint16_t>(hval.data() + static_cast<std::size_t>(off) * H, L * H),
            std::span<const std::uint16_t>(hres.data() + static_cast<std::size_t>(off) * D, L * D),
            hnk, hnq, hnc, hkern,
            std::span<const std::uint16_t>(hhist.data() + static_cast<std::size_t>(b) * D * 9, D * 9),
            val1, H, L, 1, 1e-6F, hhcw, 1e-6F, rg, rk, ru, &rn, &ra);

        std::vector<std::uint16_t> gu(got_upd.begin() + static_cast<std::size_t>(off) * D,
                                      got_upd.begin() + static_cast<std::size_t>(off + L) * D);
        std::vector<std::uint16_t> gn(got_norm.begin() + static_cast<std::size_t>(off) * D,
                                      got_norm.begin() + static_cast<std::size_t>(off + L) * D);
        std::vector<double> ru_f64(ru.size());
        for (std::size_t i = 0; i < ru.size(); ++i) {
            ru_f64[i] = static_cast<double>(bf16_bits_to_float(ru[i]));
        }
        CHECK(compare_bf16_vs_f64(gu, ru_f64).rel_l2 < 4e-3);
        CHECK(compare_bf16_vs_f64(gn, rn).rel_l2 < 4e-3);

        std::vector<std::uint16_t> got_h(static_cast<std::size_t>(D) * 9);
        CUDA_CHECK(cudaMemcpy(got_h.data(),
                              static_cast<const std::byte*>(st.arena.data()) + b * st.view.image_bytes,
                              got_h.size() * 2U, cudaMemcpyDeviceToHost));
        std::vector<double> ra_f64(ra.size());
        for (std::size_t i = 0; i < ra.size(); ++i) {
            ra_f64[i] = static_cast<double>(bf16_bits_to_float(ra[i]));
        }
        CHECK(compare_bf16_vs_f64(got_h, ra_f64).rel_l2 < 4e-3);
    }
}

} // TEST_SUITE
