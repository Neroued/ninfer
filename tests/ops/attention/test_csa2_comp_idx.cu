#include "../common/test_support.h"
#include "common/testing/attention/csa2_reference.h"
#include "common/testing/linear/reference.h"
#include "ninfer/core/execution_arena.h"
#include <cstring>
#include <numeric>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {
using Byte                       = std::uint8_t;
using Word                       = std::uint16_t;
using Key                        = std::uint64_t;
using Format                     = context::KvQuantFormat;
constexpr Csa2KvFormat formats[] = {Csa2KvFormat::native_fp4_fp8(),
                                    Csa2KvFormat::fp8_pertoken_static_idx(),
                                    Csa2KvFormat::fp8_g128_unified(),
                                    Csa2KvFormat::unquantized_bf16()};

struct Pool {
    std::vector<DeviceBuffer> bufs;

    MemorySpan alloc(size_t bytes) { return bufs.emplace_back(0, bytes).span(); }

    Tensor make(DType type, std::initializer_list<int> shape) {
        return Tensor(alloc(Tensor::metadata(type, shape).bytes()), type, shape);
    }

    template <class T>
    Tensor put(DType type, std::initializer_list<int> shape, const std::vector<T>& x) {
        auto t = make(type, shape);
        REQUIRE(t.bytes() == x.size() * sizeof(T));
        h2d_sync(t.data, x.data(), t.bytes());
        return t;
    }

    Tensor ints(const std::vector<int>& x) { return put(DType::I32, {int(x.size())}, x); }

    Tensor bf(std::initializer_list<int> shape, const std::vector<double>& x) {
        std::vector<Word> v;
        for (auto y : x) v.push_back(float_to_bf16_bits_rn(float(y)));
        return put(DType::BF16, shape, v);
    }
};

template <class T>
std::vector<T> read(const Tensor& t) {
    std::vector<T> result(t.bytes() / sizeof(T));
    CUDA_CHECK(cudaMemcpy(result.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
    return result;
}

template <class Fn>
void replay(const ExecutionView& e, Fn fn) {
    auto stream = cuda_stream_of(e);
    cudaGraph_t graph{};
    cudaGraphExec_t instance{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    fn();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 2; i++) CUDA_CHECK(cudaGraphLaunch(instance, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(instance));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

struct Track {
    Csa2CompressedTrackBinding binding{};
    std::vector<Byte> host;
    std::vector<int> table;
    int rows, slots, planes_per_grp;
    int width[4]{};

    Track(Pool& mem, Csa2KvFormat f, int ratio, int length, int cp, int rank, int batch = 1)
        : rows(batch),
          slots(int(f.page_tokens) / ratio),
          planes_per_grp(int(f.planes_per_group())) {
        auto& t             = binding.track;
        binding.plane_base  = ratio == 1 ? unsigned(planes_per_grp) : 0U;
        binding.layer_idx   = 1;
        t.num_planes        = unsigned(planes_per_grp * 2);
        t.cp_size           = cp;
        t.cp_rank           = rank;
        t.block_tokens      = f.page_tokens;
        t.max_pages_per_seq =
            (length + int(f.page_tokens) * cp - 1) / (int(f.page_tokens) * cp);
        size_t offset = 256;
        for (int k = 0; k < planes_per_grp; k++) {
            const int d     = k < 2 ? 512 : 128;
            const auto fmt  = k < 2 ? f.compressed_kv_quant : f.index_k_quant;
            const bool plain = fmt == Format::None;
            const bool fp8_g128 = fmt == Format::Fp8Group128Ue8m0;
            const bool fp8_pt = fmt == Format::Fp8PerTokenFp32;
            const bool fp8_st = fmt == Format::Fp8Static;
            const bool is_fp8 = fp8_g128 || fp8_pt || fp8_st;
            DType dt{};
            unsigned leading = 1;
            if (k % 2 == 0) {
                width[k] = plain ? 2 * d : (is_fp8 ? d : d / 2);
                dt       = plain ? DType::BF16 : (is_fp8 ? DType::FP8_E4M3FN : DType::FP4_E2M1);
                leading  = unsigned(d);
            } else if (plain) {
                width[k] = 0;
                dt       = DType::UE8M0;
                leading  = 1;
            } else if (fp8_pt) {
                width[k] = 4;
                dt       = DType::FP32;
                leading  = 1;
            } else {
                const int group = fp8_g128 ? 128 : (k < 2 ? 16 : 32);
                width[k]        = d / group;
                dt              = fmt == Format::Nvfp4Group16Ue4m3 ? DType::FP8_E4M3FN : DType::UE8M0;
                leading         = unsigned(d / group);
            }
            const size_t stride              = (size_t(slots) * size_t(width[k]) + 255ULL) & ~255ULL;
            t.planes[binding.plane_base + k] = {
                offset, stride, dt, fmt, leading, 1, unsigned(ratio), 2};
            offset += stride * 2;
        }
        t.record_bytes = offset;
        int pages      = t.max_pages_per_seq * rows;
        host.assign(pages * offset, 0xab);
        t.arena_base = mem.alloc(host.size());
        for (int i = 0; i < pages; i++) table.push_back((pages - i - 1) * (offset / 256));
        t.page_table = mem.put(DType::I32, {int(t.max_pages_per_seq), rows}, table);
        upload();
    }

    void upload() { h2d_sync(binding.track.arena_base.data, host.data(), host.size()); }

    std::span<Byte> plane(int k, int j, int row = 0) {
        auto& tr    = binding.track;
        auto& p     = tr.planes[binding.plane_base + k];
        size_t page = table[row * tr.max_pages_per_seq + j / slots / tr.cp_size] * 256;
        return {host.data() + page + p.offset_bytes + p.layer_stride_bytes + (j % slots) * width[k],
                size_t(width[k])};
    }

    void put(int k, int j, std::span<const double> values, int row = 0, float static_scale = 1.0F) {
        auto fmt = binding.track.planes[binding.plane_base + k].quant;
        auto dst = plane(k, j, row);
        if (fmt == Format::None) {
            for (size_t i = 0; i < values.size(); i++) {
                Word v = float_to_bf16_bits_rn(float(values[i]));
                std::memcpy(dst.data() + i * 2, &v, 2);
            }
        } else if (fmt == Format::Fp8Group128Ue8m0) {
            csa2_quantize_fp8_ue8m0(values, 128, dst, plane(k + 1, j, row));
        } else if (fmt == Format::Fp8PerTokenFp32) {
            float sc = 0.0F;
            csa2_quantize_fp8_pertoken_f32(values, dst, sc);
            std::memcpy(plane(k + 1, j, row).data(), &sc, sizeof(float));
        } else if (fmt == Format::Fp8Static) {
            csa2_quantize_fp8_static(values, static_scale, dst);
        } else if (k == 0) {
            csa2_quantize_nvfp4_e4m3(values, dst, plane(k + 1, j, row));
        } else {
            csa2_quantize_mxfp4_ue8m0(values, dst, plane(k + 1, j, row));
        }
    }
};

void check_ids(const Tensor& t, const std::vector<int>& expected) {
    auto got = read<int>(t);
    REQUIRE(got.size() == expected.size());
    for (size_t i = 0; i < got.size(); i++)
        if (got[i] != expected[i]) {
            CAPTURE(i);
            REQUIRE(got[i] == expected[i]);
        }
}

void check_keys(const std::vector<Key>& got, const std::vector<Key>& ref) {
    REQUIRE(got.size() == ref.size());
    for (size_t i = 0; i < got.size(); i++)
        if (got[i] != ref[i]) {
            CAPTURE(i);
            CAPTURE(unpack_candidate_score(got[i]));
            CAPTURE(unpack_candidate_score(ref[i]));
            REQUIRE(unpack_candidate_id(got[i]) == unpack_candidate_id(ref[i]));
            REQUIRE(unpack_candidate_score(got[i]) ==
                    doctest::Approx(unpack_candidate_score(ref[i])));
        }
}

void selection(const ExecutionView& e, Csa2KvFormat f, int ratio, bool ties) {
    const std::vector<int> lengths{0, 1, 7, 8, 9, 511, 512, 513, 16384, 16385};
    int n = lengths.size(), len = lengths.back();
    std::vector<int> positions;
    for (int v : lengths) positions.push_back(v * ratio - 1);
    Csa2IndexerGeometry g{};
    g.compress_ratio = ratio;
    const float static_s = (f.index_k_quant == Format::Fp8Static) ? 0.25F : 1.0F;
    Csa2IndexerGeometry g_gpu = g;
    if (f.index_k_quant == Format::Fp8Static) {
        g_gpu.score_scale = static_s / std::sqrt(float(g.head_dim) * float(g.index_heads));
    }
    const int pt = int(f.page_tokens);
    Pool m;
    // Dyadic inputs lie on all three storage grids. Vary head, quad and
    // exponent independently, keeping score gaps exact even after ReLU.
    std::vector<double> q(n * 4096), w(n * 32), k(len * 128);
    for (int h = 0; h < n * 32; h++) {
        w[h] = h % 5 == 0 ? -1 : 2;
        for (int d = 0; d < 128; d++)
            q[h * 128 + d] =
                (1 + int((d + h) % 3)) * (h % 7 == 0 ? -1 : 1) * (1 << ((h + d / 32) % 3));
    }
    for (int j = 0; j < len; j++)
        for (int d = 0; d < 128; d++) {
            int s          = ties ? 0 : j;
            k[j * 128 + d] = (1 + ((s * 31 + d * 7 + s / 19) % 3)) * (1 << ((s / 3 + d / 32) % 3)) *
                             (s < 512 ? 2 : 1);
        }
    auto query   = m.bf({128, 32, n}, q),
         weights = m.put(DType::FP32, {32, n}, std::vector<float>(w.begin(), w.end()));
    auto p = m.ints(positions), rows = m.ints({0}), live = m.ints({n});
    RaggedBatchView ragged{m.ints({0, 0, 4, n, n}), m.ints({0, 0, 0, 0}), p, 4, n, n - 4};
    auto size = csa2_sparse_indexer_workspace_capacity_bytes(g, f.index_k_quant, 1, 1, n);
    REQUIRE(size ==
            csa2_sparse_indexer_ragged_workspace_capacity_bytes(g, f.index_k_quant, 1, n, 1, 4));
    WorkspaceArena ws(m.alloc(size));
    Csa2CandidateBlockSelection blocks{m.make(DType::I32, {2048, n}), m.make(DType::I32, {n}),
                                       m.make(DType::U64, {2048, n})};
    Csa2IndexerSelection out{m.make(DType::I32, {512, n}), m.make(DType::I32, {n}),
                             m.make(DType::U64, {512, n})};
    bool source = ratio == 1;
    auto full   = reference_csa2_sparse_indexer_f64(q, w, k, positions, g, source, {}, {});
    std::vector<Key> slots, cands;
    for (int mode = 0; mode < 3; mode++) {
        int cp = mode ? 2 : 1, rank = mode == 2;
        CAPTURE(cp);
        CAPTURE(rank);
        Track tr(m, f, ratio, len * ratio, cp, rank);
        std::vector<Byte> mask(len);
        for (int j = 0; j < len; j++)
            if ((j * ratio / pt) % cp == rank) {
                mask[j] = 1;
                tr.put(2, j, std::span(k).subspan(128 * j, 128), 0, static_s);
            }
        tr.upload();
        auto expected =
            mode ? reference_csa2_sparse_indexer_f64(q, w, k, positions, g, source, {}, {}, mask)
                 : full;
        out.candidates_out = source ? &blocks : nullptr;
        out.candidates_in  = nullptr;
        replay(e, [&] {
            if (mode == 1)
                csa2_sparse_indexer(query, weights, tr.binding, ragged, g_gpu, ws, out, e);
            else
                csa2_sparse_indexer(query, weights, tr.binding, p, live, rows, g_gpu, ws, out, e);
        });
        check_ids(out.slot_counts, expected.slot_counts);
        check_ids(out.slot_ids, expected.slot_ids);
        auto sk = read<Key>(out.slot_keys);
        check_keys(sk, expected.slot_keys);
        if (mode) slots.insert(slots.end(), sk.begin(), sk.end());
        if (!mode && source) {
            auto dense              = blocks;
            dense.block_keys        = {};
            auto ids_only           = out;
            ids_only.slot_keys      = {};
            ids_only.candidates_out = &dense;
            replay(e, [&] {
                csa2_sparse_indexer(query, weights, tr.binding, p, live, rows, g_gpu, ws, ids_only, e);
            });
            check_ids(dense.block_ids, full.cand_block_ids);
            check_ids(dense.block_counts, full.cand_counts);
            check_ids(ids_only.slot_ids, full.slot_ids);
        }
        if (source) {
            check_ids(blocks.block_counts, expected.cand_counts);
            check_ids(blocks.block_ids, expected.cand_block_ids);
            auto bk = read<Key>(blocks.block_keys);
            check_keys(bk, expected.cand_keys);
            if (mode) cands.insert(cands.end(), bk.begin(), bk.end());
            // Reuse global L20 output but make the next layer's bound shorter.
            auto clipped   = positions;
            clipped.back() = 100;
            auto cp_pos    = m.ints(clipped);
            auto allowed   = full.cand_block_ids;
            auto counts    = full.cand_counts;
            // Leave holes in the prefix so a dense rescore cannot pass by
            // returning the same winners as the source.
            for (int i = 0; i < n; i++) {
                int keep = 0;
                for (int j = 0; j < counts[i]; j++)
                    if (j % 3 != 0 || j + 1 == counts[i])
                        allowed[i * 2048 + keep++] = allowed[i * 2048 + j];
                std::fill(allowed.begin() + i * 2048 + keep, allowed.begin() + (i + 1) * 2048, -1);
                counts[i] = keep;
            }
            blocks.block_ids    = m.put(DType::I32, {2048, n}, allowed);
            blocks.block_counts = m.ints(counts);
            out.candidates_out  = nullptr;
            out.candidates_in   = &blocks;
            auto filtered = reference_csa2_sparse_indexer_f64(q, w, k, clipped, g, false, allowed,
                                                              counts, mask);
            replay(e, [&] {
                csa2_sparse_indexer(query, weights, tr.binding, cp_pos, live, rows, g_gpu, ws, out, e);
            });
            check_ids(out.slot_ids, filtered.slot_ids);
            check_ids(out.slot_counts, filtered.slot_counts);
            check_keys(read<Key>(out.slot_keys), filtered.slot_keys);
        }
    }
    auto gathered = m.put(DType::U64, {512, n, 2}, slots);
    if (source) {
        auto candidates = m.put(DType::U64, {2048, n, 2}, cands);
        replay(e, [&] { csa2_candidate_block_merge(candidates, blocks, e); });
        check_ids(blocks.block_ids, full.cand_block_ids);
        check_ids(blocks.block_counts, full.cand_counts);
        check_keys(read<Key>(blocks.block_keys), full.cand_keys);
        blocks.block_keys = {};
        replay(e, [&] { csa2_candidate_block_merge(candidates, blocks, e); });
        check_ids(blocks.block_ids, full.cand_block_ids);
        check_ids(blocks.block_counts, full.cand_counts);
    }
    std::vector<std::vector<int>> combined(n);
    for (int rank = 0; rank < 2; rank++) {
        replay(e, [&] { csa2_index_topk_merge(gathered, pt / ratio, rank, 2, out, e); });
        std::vector<int> ids, counts;
        reference_csa2_index_topk_merge(slots, n, 512, pt / ratio, rank, 2, ids, counts);
        check_ids(out.slot_ids, ids);
        check_ids(out.slot_counts, counts);
        auto no_keys      = out;
        no_keys.slot_keys = {};
        replay(e, [&] { csa2_index_topk_merge(gathered, pt / ratio, rank, 2, no_keys, e); });
        check_ids(no_keys.slot_ids, ids);
        check_ids(no_keys.slot_counts, counts);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < counts[i]; j++) combined[i].push_back(ids[i * 512 + j]);
    }
    for (int i = 0; i < n; i++) {
        std::sort(combined[i].begin(), combined[i].end());
        REQUIRE(int(combined[i].size()) == full.slot_counts[i]);
        REQUIRE(
            std::equal(combined[i].begin(), combined[i].end(), full.slot_ids.begin() + 512 * i));
    }
}

TEST_CASE("CSA2 source pin, filtered consumer, sharded selection and exact merge") {
    DeviceContext dev(0);
    for (auto f : formats) {
        CAPTURE(int(f.index_k_quant));
        selection(dev.execution_view(), f, 1, false);
    }
    selection(dev.execution_view(), formats[0], 1, true);
    selection(dev.execution_view(), Csa2KvFormat::fp8_pertoken_static_idx(), 2, false);
}

TEST_CASE("CSA2 fan==1 short-context source block publish under CP>1 (q1 decode & q8 verify)") {
    DeviceContext dev(0);
    const auto e      = dev.execution_view();
    const auto stream = cuda_stream_of(e);
    for (auto f : formats) {
        if (f.index_k_quant == context::KvQuantFormat::None) continue;
        CAPTURE(int(f.index_k_quant));
        for (int width : {1, 6}) {
            CAPTURE(width);
            for (int base_pos : {4, 72}) {
                CAPTURE(base_pos);
                const int len = base_pos + width + 4;
                std::vector<int> positions(width);
                for (int i = 0; i < width; ++i) positions[i] = base_pos + i;
                Csa2IndexerGeometry g{};
                g.compress_ratio        = 1;
                g.top_k                 = 512;
                g.candidate_topk_blocks = 2048;
                g.candidate_block_size  = 8;

                Pool m;
                std::vector<double> q(width * 4096), w(width * 32), k(len * 128);
                for (int h = 0; h < width * 32; ++h) {
                    w[h] = (h % 5 == 0) ? -1.0 : 2.0;
                    for (int d = 0; d < 128; ++d)
                        q[h * 128 + d] = (1 + int((d + h) % 3)) * (h % 7 == 0 ? -1 : 1) *
                                         (1 << ((h + d / 32) % 3));
                }
                for (int j = 0; j < len; ++j)
                    for (int d = 0; d < 128; ++d)
                        k[j * 128 + d] = (1 + ((j * 31 + d * 7 + j / 19) % 3)) *
                                         (1 << ((j / 3 + d / 32) % 3));

                auto query = m.bf({128, 32, width, 1}, q);
                auto weights =
                    m.put(DType::FP32, {32, width, 1}, std::vector<float>(w.begin(), w.end()));
                auto p    = m.put(DType::I32, {width, 1}, positions);
                auto rows = m.ints({0});
                auto live = m.ints({width});
                auto ws_bytes =
                    csa2_sparse_indexer_workspace_capacity_bytes(g, f.index_k_quant, 1, 1, width);
                WorkspaceArena ws(m.alloc(ws_bytes));

                Csa2CandidateBlockSelection blocks{m.make(DType::I32, {2048, width, 1}),
                                                   m.make(DType::I32, {width, 1}),
                                                   m.make(DType::U64, {2048, width, 1})};
                Csa2IndexerSelection out{m.make(DType::I32, {512, width, 1}),
                                         m.make(DType::I32, {width, 1}),
                                         m.make(DType::U64, {512, width, 1})};

                auto full = reference_csa2_sparse_indexer_f64(q, w, k, positions, g, true, {}, {});
                std::vector<Key> cands;
                std::vector<Track> tracks;
                tracks.reserve(2);
                const int pt = int(f.page_tokens);
                for (int rank = 0; rank < 2; ++rank) {
                    CAPTURE(rank);
                    tracks.emplace_back(m, f, 1, len, 2, rank);
                    auto& tr = tracks.back();
                    std::vector<Byte> mask(len, 0);
                    for (int j = 0; j < len; ++j) {
                        if ((j / pt) % 2 == rank) {
                            mask[j] = 1;
                            tr.put(2, j, std::span(k).subspan(128 * j, 128));
                        }
                    }
                    tr.upload();
                    auto expected = reference_csa2_sparse_indexer_f64(q, w, k, positions, g, true,
                                                                      {}, {}, mask);

                    // Pre-poison block outputs with garbage so a skipped fan==1 block publish fails loudly!
                    CUDA_CHECK(cudaMemsetAsync(blocks.block_ids.data, 0xA5,
                                               blocks.block_ids.bytes(), stream));
                    CUDA_CHECK(cudaMemsetAsync(blocks.block_counts.data, 0xA5,
                                               blocks.block_counts.bytes(), stream));
                    CUDA_CHECK(cudaMemsetAsync(blocks.block_keys.data, 0xA5,
                                               blocks.block_keys.bytes(), stream));
                    out.candidates_out = &blocks;
                    out.candidates_in  = nullptr;
                    replay(e, [&] {
                        csa2_sparse_indexer(query, weights, tr.binding, p, live, rows, g, ws, out,
                                            e);
                    });
                    check_ids(out.slot_counts, expected.slot_counts);
                    check_ids(out.slot_ids, expected.slot_ids);
                    check_ids(blocks.block_counts, expected.cand_counts);
                    check_ids(blocks.block_ids, expected.cand_block_ids);
                    auto bk = read<Key>(blocks.block_keys);
                    check_keys(bk, expected.cand_keys);
                    cands.insert(cands.end(), bk.begin(), bk.end());
                }

                // Merge global candidate blocks across cp=2 and verify downstream filtered consumer (L24)!
                auto gathered_cands = m.put(DType::U64, {2048, width, 1, 2}, cands);
                replay(e, [&] { csa2_candidate_block_merge(gathered_cands, blocks, e); });
                check_ids(blocks.block_ids, full.cand_block_ids);
                check_ids(blocks.block_counts, full.cand_counts);
                check_keys(read<Key>(blocks.block_keys), full.cand_keys);

                for (int rank = 0; rank < 2; ++rank) {
                    std::vector<Byte> mask(len, 0);
                    for (int j = 0; j < len; ++j) {
                        if ((j / pt) % 2 == rank) mask[j] = 1;
                    }
                    auto filt_exp = reference_csa2_sparse_indexer_f64(
                        q, w, k, positions, g, false, full.cand_block_ids, full.cand_counts, mask);
                    out.candidates_out = nullptr;
                    out.candidates_in  = &blocks;
                    replay(e, [&] {
                        csa2_sparse_indexer(query, weights, tracks[rank].binding, p, live, rows, g,
                                            ws, out, e);
                    });
                    check_ids(out.slot_counts, filt_exp.slot_counts);
                    check_ids(out.slot_ids, filt_exp.slot_ids);
                }
            }
        }
    }
}
} // namespace

namespace {
RopeSpec rope_spec(int dim, const Tensor* freq = nullptr) {
    RopeSpec spec{};
    spec.layout        = RopeLayout::Interleaved;
    spec.rotary_dim    = 64;
    spec.rotary_offset = dim - 64;
    spec.theta         = 160000;
    spec.inv_freq      = freq;
    return spec;
}

double rounded(double x) { return bf16_bits_to_float(float_to_bf16_bits_rn(float(x))); }

void rotate(std::vector<double>& x, int pos, const std::vector<float>& freq) {
    for (int i = 0; i < 32; ++i) {
        int j    = int(x.size()) - 64 + 2 * i;
        double a = x[j], b = x[j + 1], angle = pos * freq[i];
        x[j]     = rounded(a * std::cos(angle) - b * std::sin(angle));
        x[j + 1] = rounded(a * std::sin(angle) + b * std::cos(angle));
    }
}

void prepare_test(const ExecutionView& e, Csa2KvFormat f, int ratio, int cp, int rank, bool ragged,
                  bool alias) {
    Pool mem;
    Track tr(mem, f, ratio, 96, cp, rank, 2);
    const auto stream = cuda_stream_of(e);
    std::vector<float> freq(32);
    for (int i = 0; i < 32; i++) freq[i] = std::pow(160000., -double(i) / 32);
    auto inv              = mem.put(DType::FP32, {32}, freq);
    int batch             = ragged ? 4 : 2;
    std::vector<int> rows = ragged ? std::vector<int>{1, 0, 0, 1} : std::vector<int>{1, 0};
    auto table            = mem.ints(rows);
    int image             = 2 * 4 * 512 * 4;
    auto arena            = mem.alloc(2 * batch * image);
    memset_sync(arena.data, 0, arena.bytes);
    std::vector<std::int64_t> src(batch), dst(batch);
    for (int i = 0; i < batch; i++) {
        src[i] = i * image;
        dst[i] = src[i] + (alias ? 0 : batch * image);
    }
    const size_t field = image / 2;
    Csa2CaStateView ca{};
    ca.state          = {arena, {}, {}, size_t(image), batch};
    ca.ca_kv_field    = {0, field, field};
    ca.ca_score_field = {field, field, field};
    std::vector<double> gain(512), kgain(128);
    for (int i = 0; i < 512; i++) gain[i] = i < 16 ? 0 : 0.5 + (i % 4) * 0.125;
    for (int i = 0; i < 128; i++) kgain[i] = i < 32 ? 0 : 1.0 + (i % 3) * 0.25;
    auto norm = mem.bf({512}, gain);
    auto kn   = mem.put(DType::FP32, {128}, std::vector<float>(kgain.begin(), kgain.end()));
    std::vector<int> start{28, 62};
    std::vector<float> ca_k[2], ca_g[2];
    for (int step = 0; step < 3; step++) {
        CAPTURE(step);
        bool readonly        = step == 2;
        ca.state.src_offsets = mem.put(DType::I64, {batch}, src);
        ca.state.dst_offsets = mem.put(DType::I64, {batch}, dst);
        const int sizes[][2] = {{3, 1}, {4, 5}, {1, 2}};
        int a = sizes[step][0], b = sizes[step][1], t = std::max(a, b) + 1;
        int n      = ragged ? a + b : t * batch;
        auto cu    = mem.ints({0, a, a, a + b, a + b});
        auto valid = mem.ints({a, b});
        std::vector<float> raw(n * 512), gate(n * 512);
        for (int i = 0; i < n * 512; i++) {
            raw[i]  = float(rounded(0.25 + 0.03 * ((i * 13 + step * 7) % 47)));
            gate[i] = float((i * 3 + step) % 13) * 0.5f;
        }
        std::vector<int> positions(n, -1), origins, expected_rows;
        std::vector<Word> latents;
        for (int s = 0; s < 2; s++) {
            int off = s ? (ragged ? a : t) : 0, len = s ? b : a;
            std::iota(positions.begin() + off, positions.begin() + off + len, start[s]);
            auto ref = reference_csa2_compress_host(
                std::span(raw).subspan(off * 512), std::span(gate).subspan(off * 512), gain, 1e-20f,
                512, ratio, start[s], len, ca_k[s], ca_g[s], 4, ragged);
            start[s] += len;
            for (auto pos : ref.group_origin_positions) {
                origins.push_back(pos);
                expected_rows.push_back(1 - s);
            }
            latents.insert(latents.end(), ref.unrotated_latents_bf16.begin(),
                           ref.unrotated_latents_bf16.end());
        }
        auto p = mem.put(DType::I32, {ragged ? n : t, ragged ? 1 : batch}, positions);
        RaggedBatchView rv{cu, table, p, 4, n, std::max(a, b)};
        Csa2CompressPrepareInput input{};
        input.compress_ratio        = ratio;
        input.is_kv_readonly_replay = readonly;
        input.latent_norm           = norm;
        if (ratio == 2) {
            input.wkv_raw   = mem.put(DType::FP32, {512, ragged ? n : t, ragged ? 1 : batch}, raw);
            input.wgate_raw = mem.put(DType::FP32, {512, ragged ? n : t, ragged ? 1 : batch}, gate);
        } else
            input.wkv_raw = mem.bf({512, ragged ? n : t, ragged ? 1 : batch},
                                   std::vector<double>(raw.begin(), raw.end()));
        Csa2CompressPrepareOutput out{mem.make(DType::BF16, {512, n}), mem.make(DType::I32, {n}),
                                      mem.make(DType::I32, {n}), mem.make(DType::I32, {1})};
        Csa2CaStateView state = ratio == 2 ? ca : Csa2CaStateView{};
        std::vector<double> keys(n * 128);
        for (int i = 0; i < n * 128; i++) keys[i] = rounded((i * 17 % 59 - 29) * 0.0625);
        auto index_raw = mem.bf({128, n}, keys);
        const float static_s = (f.index_k_quant == Format::Fp8Static) ? 0.0625F : 1.0F;
        auto run             = [&] {
            if (ragged)
                csa2_compress_prepare(input, rope_spec(512, &inv), rv, state, state, tr.binding, f,
                                      out, e);
            else
                csa2_compress_prepare(input, rope_spec(512, &inv), p, valid, table, state, state,
                                      tr.binding, f, out, e);
            csa2_index_key_prepare(index_raw, kn, 1e-20f, rope_spec(128, &inv), out.group_positions,
                                   out.group_table_rows, out.group_count, ratio, readonly,
                                   tr.binding, f, e, static_s);
        };
        if (!alias)
            replay(e, run);
        else {
            run();
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        int groups = origins.size();
        check_ids(out.group_count, {groups});
        origins.resize(n, -1);
        expected_rows.resize(n, -1);
        check_ids(out.group_positions, origins);
        check_ids(out.group_table_rows, expected_rows);
        auto got = read<Word>(out.unrotated_latent);
        for (size_t i = 0; i < latents.size(); i++)
            if (got[i] != latents[i])
                REQUIRE(bf16_bits_to_float(got[i]) ==
                        doctest::Approx(bf16_bits_to_float(latents[i])).epsilon(.008));
        const int pt = int(f.page_tokens);
        for (int i = 0; i < groups; i++) {
            if (readonly || origins[i] / pt % cp != rank) continue;
            std::vector<double> latent(512);
            for (int d = 0; d < 512; d++) latent[d] = bf16_bits_to_float(latents[512 * i + d]);
            rotate(latent, origins[i], freq);
            tr.put(0, origins[i] / ratio, latent, expected_rows[i]);
            std::vector<double> key(keys.begin() + i * 128, keys.begin() + (i + 1) * 128);
            double sum = std::inner_product(key.begin(), key.end(), key.begin(), 0.);
            for (int d = 0; d < 128; d++)
                key[d] = rounded(key[d] * kgain[d] / std::sqrt(sum / 128 + 1e-20));
            rotate(key, origins[i], freq);
            tr.put(2, origins[i] / ratio, key, expected_rows[i], static_s);
        }
        std::vector<Byte> bytes(tr.host.size());
        CUDA_CHECK(cudaMemcpy(bytes.data(), tr.binding.track.arena_base.data, bytes.size(),
                              cudaMemcpyDeviceToHost));
        if (f.compressed_kv_quant == Format::Fp8PerTokenFp32 ||
            f.index_k_quant == Format::Fp8Static) {
            // Compare Fp8PerTokenFp32 compressed KV (planes 0/1) and Fp8Static index K (plane 2)
            // with strict per-element <= 1 E4M3FN ULP + relative L2 bounds (FP32 rsqrtf/scale
            // ties at exact E4M3FN midpoints can flip by 1 ULP vs FP64 host), while verifying
            // every untouched poison byte strictly bit-exact!
            auto check_fp8_1ulp = [](std::span<const Byte> ref_c, std::span<const Byte> got_c,
                                     std::span<const double> dec_ref, std::span<const double> dec_got,
                                     std::span<const double> truth) {
                double err_got_sq = 0.0, err_ref_sq = 0.0, truth_sq = 0.0;
                for (size_t d = 0; d < truth.size(); ++d) {
                    const Byte br = ref_c[d];
                    const Byte bg = got_c[d];
                    const int mr  = int(br & 0x7FU);
                    const int mg  = int(bg & 0x7FU);
                    if (mr > 0 && mg > 0) {
                        REQUIRE((br & 0x80U) == (bg & 0x80U));
                        REQUIRE(std::abs(mg - mr) <= 1);
                    } else {
                        REQUIRE(mr <= 1);
                        REQUIRE(mg <= 1);
                    }
                    const double eg = dec_got[d] - truth[d];
                    const double er = dec_ref[d] - truth[d];
                    err_got_sq += eg * eg;
                    err_ref_sq += er * er;
                    truth_sq += truth[d] * truth[d];
                }
                const double rel_got = std::sqrt(err_got_sq / (truth_sq + 1e-20));
                const double rel_ref = std::sqrt(err_ref_sq / (truth_sq + 1e-20));
                REQUIRE(rel_got <= rel_ref + 0.005);
                REQUIRE(rel_got < 0.04);
            };
            std::vector<Byte> mask(tr.host.size(), 0);
            for (int i = 0; i < groups; i++) {
                if (readonly || origins[i] / pt % cp != rank) continue;
                const int slot = origins[i] / ratio;
                const int row  = expected_rows[i];
                if (f.compressed_kv_quant == Format::Fp8PerTokenFp32) {
                    auto c_ref         = tr.plane(0, slot, row);
                    auto s_ref         = tr.plane(1, slot, row);
                    const size_t c_off = size_t(c_ref.data() - tr.host.data());
                    const size_t s_off = size_t(s_ref.data() - tr.host.data());
                    std::fill(mask.begin() + c_off, mask.begin() + c_off + c_ref.size(), 1);
                    std::fill(mask.begin() + s_off, mask.begin() + s_off + s_ref.size(), 1);
                    float ref_sc = 0.0F, got_sc = 0.0F;
                    std::memcpy(&ref_sc, s_ref.data(), 4);
                    std::memcpy(&got_sc, bytes.data() + s_off, 4);
                    REQUIRE(got_sc == doctest::Approx(ref_sc).epsilon(0.008));
                    std::vector<double> latent(512);
                    for (int d = 0; d < 512; ++d) {
                        latent[d] = bf16_bits_to_float(latents[512 * i + d]);
                    }
                    rotate(latent, origins[i], freq);
                    std::vector<double> dec_ref(512), dec_got(512);
                    csa2_dequantize_fp8_pertoken_f32(c_ref, ref_sc, dec_ref);
                    auto c_got = std::span<const Byte>(bytes).subspan(c_off, 512);
                    csa2_dequantize_fp8_pertoken_f32(c_got, got_sc, dec_got);
                    check_fp8_1ulp(c_ref, c_got, dec_ref, dec_got, latent);
                }
                if (f.index_k_quant == Format::Fp8Static) {
                    auto k_ref         = tr.plane(2, slot, row);
                    const size_t k_off = size_t(k_ref.data() - tr.host.data());
                    std::fill(mask.begin() + k_off, mask.begin() + k_off + k_ref.size(), 1);
                    std::vector<double> key(keys.begin() + i * 128, keys.begin() + (i + 1) * 128);
                    double sum = std::inner_product(key.begin(), key.end(), key.begin(), 0.);
                    for (int d = 0; d < 128; ++d) {
                        key[d] = rounded(key[d] * kgain[d] / std::sqrt(sum / 128 + 1e-20));
                    }
                    rotate(key, origins[i], freq);
                    std::vector<double> dec_ref(128), dec_got(128);
                    csa2_dequantize_fp8_static(k_ref, static_s, dec_ref);
                    auto k_got = std::span<const Byte>(bytes).subspan(k_off, 128);
                    csa2_dequantize_fp8_static(k_got, static_s, dec_got);
                    check_fp8_1ulp(k_ref, k_got, dec_ref, dec_got, key);
                }
            }
            for (size_t i = 0; i < bytes.size(); i++) {
                if (mask[i]) {
                    tr.host[i] = bytes[i];
                    continue;
                }
                if (bytes[i] != tr.host[i]) {
                    CAPTURE(i);
                    REQUIRE(int(bytes[i]) == int(tr.host[i]));
                }
            }
        } else {
            for (size_t i = 0; i < bytes.size(); i++)
                if (bytes[i] != tr.host[i]) {
                    CAPTURE(i);
                    REQUIRE(int(bytes[i]) == int(tr.host[i]));
                }
        }
        if (ratio == 2 && !readonly)
            for (int s = 0; s < 2; s++)
                if (start[s] % 2) {
                    const int slot = ((start[s] - 1) >> 1) & 3;
                    std::vector<float> state_values(512);
                    for (int score = 0; score < 2; score++) {
                        CUDA_CHECK(cudaMemcpy(state_values.data(),
                                              arena.data + dst[s && ragged ? 2 : s] +
                                                  score * field + size_t(slot) * 512 * 4,
                                              512 * 4, cudaMemcpyDeviceToHost));
                        const auto& ref_vec = score ? ca_g[s] : ca_k[s];
                        REQUIRE(std::equal(state_values.begin(), state_values.end(),
                                           ref_vec.begin() + size_t(slot) * 512));
                    }
                }
        if (!readonly) src.swap(dst);
    }
}

// An all-ones row has unit RMS. The gain fixes the exact BF16 inputs to
// every E2M1 midpoint for each finite positive E4M3 scale.
void midpoint_test(const ExecutionView& e) {
    auto f = formats[0];
    if (f.compressed_kv_quant != Format::Nvfp4Group16Ue4m3) return;
    Pool mem;
    Track tr(mem, f, 1, int(f.page_tokens), 1, 0);
    Csa2CompressPrepareInput in{};
    in.compress_ratio = 1;
    in.wkv_raw        = mem.bf({512, 1}, std::vector<double>(512, 1));
    Csa2CompressPrepareOutput out{};
    auto origin = mem.ints({0});
    auto spec   = rope_spec(512);
    constexpr double points[]{.25, .75, 1.25, 1.75, 2.5, 3.5, 5, 6};
    for (int first = 1; first <= 126; first += 32) {
        CAPTURE(first);
        std::vector<double> values(512);
        for (int i = 0; i < 512; i++) {
            double scale = fp8_e4m3fn_to_float(std::min(126, first + i / 16));
            values[i]    = scale * points[i % 8] * (i % 16 < 8 ? 1 : -1);
        }
        in.latent_norm = mem.bf({512}, values);
        csa2_compress_prepare(in, spec, origin, {}, origin, {}, {}, tr.binding, f, out, e);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(e)));
        tr.put(0, 0, values);
        std::vector<Byte> bytes(tr.host.size());
        CUDA_CHECK(cudaMemcpy(bytes.data(), tr.binding.track.arena_base.data, bytes.size(),
                              cudaMemcpyDeviceToHost));
        REQUIRE(bytes == tr.host);
    }
}

TEST_CASE("CSA2 chronological carry, RMSNorm and rotated KV and index planes") {
    DeviceContext dev(0);
    midpoint_test(dev.execution_view());
    for (auto f : formats)
        for (int r : {1, 2})
            for (int cp : {1, 2})
                for (int rank = 0; rank < cp; rank++) {
                    CAPTURE(int(f.compressed_kv_quant));
                    CAPTURE(r);
                    CAPTURE(cp);
                    CAPTURE(rank);
                    prepare_test(dev.execution_view(), f, r, cp, rank, false, true);
                    prepare_test(dev.execution_view(), f, r, cp, rank, true, false);
                }
}

TEST_CASE("CSA2 candidate merge keeps the highest score per global ID") {
    DeviceContext dev(0);
    Pool m;
    std::vector<Key> v{pack_candidate_order_key(7, 3),
                       pack_candidate_order_key(6, 4),
                       0,
                       pack_candidate_order_key(9, 4),
                       pack_candidate_order_key(8, 5),
                       pack_candidate_order_key(6, 6)};
    auto gathered = m.put(DType::U64, {3, 1, 2}, v);
    Csa2CandidateBlockSelection out{m.make(DType::I32, {3, 1}), m.make(DType::I32, {1}), {}};
    auto e = dev.execution_view();
    replay(e, [&] { csa2_candidate_block_merge(gathered, out, e); });
    std::vector<int> ids, counts;
    reference_csa2_candidate_block_merge(v, 1, 3, 2, ids, counts);
    check_ids(out.block_ids, ids);
    check_ids(out.block_counts, counts);
}
} // namespace

namespace {
TEST_CASE("CSA2 score error against FP64 for signed, non-grid queries and grouped scales") {
    DeviceContext dev(0);
    const auto e = dev.execution_view();
    for (auto f : formats) {
        CAPTURE(int(f.index_k_quant));
        Pool m;
        constexpr int n = 241;
        Track tr(m, f, 1, n, 1, 0);
        std::vector<double> q(4096), w(32), k(n * 128);
        for (int i = 0; i < 4096; i++)
            q[i] = rounded(uniform_f32(i, 832, -1, 1) * (1 << (i / 32 % 4)));
        for (int i = 0; i < 32; i++) w[i] = uniform_f32(i, 451, -1, 1);
        const float static_s = (f.index_k_quant == Format::Fp8Static) ? 0.0625F : 1.0F;
        for (int j = 0; j < n; j++) {
            auto v = std::span(k).subspan(j * 128, 128);
            for (int d = 0; d < 128; d++)
                v[d] = rounded(uniform_f32(j * 128 + d, 754, -1, 1) * (1 << ((j + d / 32) % 3)));
            tr.put(2, j, v, 0, static_s);
            if (f.index_k_quant == Format::Mxfp4Group32Ue8m0)
                csa2_dequantize_mxfp4_ue8m0(tr.plane(2, j), tr.plane(3, j), v);
            else if (f.index_k_quant == Format::Fp8Group128Ue8m0)
                csa2_dequantize_fp8_ue8m0(tr.plane(2, j), tr.plane(3, j), 128, v);
            else if (f.index_k_quant == Format::Fp8Static)
                csa2_dequantize_fp8_static(tr.plane(2, j), static_s, v);
        }
        tr.upload();
        Csa2IndexerGeometry g{};
        g.compress_ratio = 1;
        g.score_scale    = 0.125f;
        Csa2IndexerGeometry g_gpu = g;
        if (f.index_k_quant == Format::Fp8Static) { g_gpu.score_scale *= static_s; }
        auto query       = m.bf({128, 32, 1}, q),
             weights     = m.put(DType::FP32, {32, 1}, std::vector<float>(w.begin(), w.end()));
        auto pos = m.ints({n - 1}), rows = m.ints({0}), valid = m.ints({1});
        WorkspaceArena ws(
            m.alloc(csa2_sparse_indexer_workspace_capacity_bytes(g, f.index_k_quant, 1, 1, 1)));
        Csa2IndexerSelection out{m.make(DType::I32, {512}), m.make(DType::I32, {1}),
                                 m.make(DType::U64, {512})};
        replay(e, [&] {
            csa2_sparse_indexer(query, weights, tr.binding, pos, valid, rows, g_gpu, ws, out, e);
        });
        auto keys      = read<Key>(out.slot_keys);
        auto reference = [&](const std::vector<double>& qreal) {
            return reference_csa2_sparse_indexer_f64(qreal, w, k, std::vector<int>{n - 1}, g, false,
                                                     {}, {});
        };
        auto full = reference(q);
        check_ids(out.slot_ids, full.slot_ids);
        check_ids(out.slot_counts, full.slot_counts);
        std::vector<double> baseline(n);
        for (auto v : full.slot_keys)
            if (v) baseline[unpack_candidate_id(v)] = unpack_candidate_score(v);
        if (f.index_k_quant == Format::Mxfp4Group32Ue8m0) {
            std::vector<Byte> code(q.size() / 2), scale(q.size() / 32);
            csa2_quantize_mxfp4_ue8m0(q, code, scale);
            csa2_dequantize_mxfp4_ue8m0(code, scale, q);
        } else if (f.index_k_quant == Format::Fp8Group128Ue8m0 ||
                   f.index_k_quant == Format::Fp8Static) {
            std::vector<Byte> code(q.size()), scale(q.size() / 128);
            csa2_quantize_fp8_ue8m0(q, 128, code, scale);
            csa2_dequantize_fp8_ue8m0(code, scale, 128, q);
        }
        auto rounded_ref = reference(q);
        std::vector<float> got(n);
        for (auto v : keys)
            if (v) {
                int j = unpack_candidate_id(v);
                REQUIRE(j >= 0);
                REQUIRE(j < n);
                got[j] = unpack_candidate_score(v);
            }
        std::vector<double> expected(n);
        for (auto v : rounded_ref.slot_keys)
            if (v) expected[unpack_candidate_id(v)] = unpack_candidate_score(v);
        auto numerical    = compare_f32_vs_f64(got, expected);
        auto quantization = compare_f32_vs_f64(got, baseline);
        MESSAGE("index format ", int(f.index_k_quant), "  score relative L2 vs stored Q ",
                numerical.rel_l2, "  vs input BF16 Q ", quantization.rel_l2);
        CHECK(numerical.rel_l2 < 1e-4);
        CHECK(quantization.rel_l2 < (f.index_k_quant == Format::Mxfp4Group32Ue8m0 ? 0.2
                                     : (f.index_k_quant == Format::Fp8Group128Ue8m0 ||
                                        f.index_k_quant == Format::Fp8Static)
                                         ? 0.05
                                         : 1e-4));
    }
}

TEST_CASE("CSA2 streamed top-k across repeated pruning and inert columns") {
    DeviceContext dev(0);
    auto e = dev.execution_view();
    Pool m;
    constexpr int len = 65537;
    for (auto f : {formats[0], formats[1]}) {
        Track tr(m, f, 1, len, 1, 0);
        std::vector<double> key(128);
        for (int j = 0; j < len; j++) {
            std::fill(key.begin(), key.end(), j % 3 == 0 ? 2. : 1.);
            tr.put(2, j, key);
        }
        tr.upload();
        Csa2IndexerGeometry g{};
        g.compress_ratio = 1;
        for (auto [batch, t] : {std::pair{8, 1}, std::pair{1, 8 * dev.multiprocessor_count()},
                                std::pair{1, 16 * dev.multiprocessor_count()}}) {
            int n      = batch * t;
            auto q     = m.bf({128, 32, n}, std::vector<double>(4096 * n, 1));
            auto w     = m.bf({32, n}, std::vector<double>(32 * n, -1));
            auto pos   = m.ints(std::vector<int>(n, len - 1)),
                 valid = m.ints(std::vector<int>(batch, 1)),
                 rows  = m.ints(std::vector<int>(batch, 0));
            Csa2CandidateBlockSelection cand{
                m.make(DType::I32, {2048, n}), m.make(DType::I32, {n}), {}};
            Csa2IndexerSelection out{
                m.make(DType::I32, {512, n}), m.make(DType::I32, {n}), {}, &cand};
            WorkspaceArena ws(
                m.alloc(csa2_sparse_indexer_workspace_capacity_bytes(g, f.index_k_quant, 1, 1, n)));
            replay(e,
                   [&] { csa2_sparse_indexer(q, w, tr.binding, pos, valid, rows, g, ws, out, e); });
            std::vector<int> slots(512 * n, -1), blocks(2048 * n, -1), counts(n);
            for (int b = 0; b < batch; b++) {
                int q = b * t;
                for (int i = 0; i < 512; i++) slots[q * 512 + i] = 1 + i + i / 2;
                auto begin = blocks.begin() + q * 2048;
                std::iota(begin, begin + 2047, 0);
                begin[2047] = 8192;
                counts[q]   = 512;
            }
            check_ids(out.slot_ids, slots);
            check_ids(out.slot_counts, counts);
            check_ids(cand.block_ids, blocks);
            for (int b = 0; b < batch; b++) counts[b * t] = 2048;
            check_ids(cand.block_counts, counts);
        }
    }
}
} // namespace

namespace {
TEST_CASE("CSA2 long-context phase reduction uses the full position product") {
    DeviceContext dev(0);
    auto e = dev.execution_view();
    Pool m;
    auto format = Csa2KvFormat::unquantized_bf16();
    const int pt = int(format.page_tokens);
    Track tr(m, format, 1, pt, 1, 0);
    auto& track       = tr.binding.track;
    constexpr int pos = 1048575;
    std::vector<int> pages(pos / pt + 1, -1);
    pages.back()            = tr.table[0];
    track.max_pages_per_seq = pages.size();
    track.page_table        = m.ints(pages);
    std::vector<float> freq(32);
    for (int i = 0; i < 32; i++) freq[i] = float(std::pow(160000., -double(i) / 32));
    auto inv  = m.put(DType::FP32, {32}, freq);
    auto raw  = m.bf({128, 1}, std::vector<double>(128, 1)),
         gain = m.bf({128}, std::vector<double>(128, 1));
    auto p = m.ints({pos}), row = m.ints({0});
    replay(e, [&] {
        csa2_index_key_prepare(raw, gain, 1e-20f, rope_spec(128, &inv), p, row, {}, 1, false,
                               tr.binding, format, e);
    });
    auto view = tr.plane(2, pos % pt);
    auto* ptr = track.arena_base.data + (view.data() - tr.host.data());
    std::vector<Word> data(128);
    CUDA_CHECK(cudaMemcpy(data.data(), ptr, 256, cudaMemcpyDeviceToHost));
    std::vector<double> expected(128, 1);
    for (int i = 0; i < 32; i++) {
        double angle         = double(pos) * freq[i];
        expected[64 + i * 2] = std::cos(angle) - std::sin(angle);
        expected[65 + i * 2] = std::cos(angle) + std::sin(angle);
    }
    auto err = compare_bf16_vs_f64(data, expected);
    CHECK(err.max_abs < 0.004);
}

TEST_CASE("CSA2 4-slot ring ca_state speculative verify rollback, CoW and readonly short-circuit") {
    DeviceContext dev(0);
    const auto e      = dev.execution_view();
    const auto stream = cuda_stream_of(e);
    Pool mem;
    const auto fmt = Csa2KvFormat::fp8_pertoken_static_idx();
    Track tr(mem, fmt, 2, 128, 1, 0, 2);

    std::vector<float> freq(32);
    for (int i = 0; i < 32; ++i) { freq[i] = float(std::pow(160000., -double(i) / 32)); }
    auto inv = mem.put(DType::FP32, {32}, freq);
    std::vector<double> gain(512, 1.0);
    auto norm = mem.bf({512}, gain);

    constexpr int B = 2, T = 6, kSlots = 4;
    const int image    = 2 * kSlots * 512 * 4;
    const size_t field = image / 2;

    for (const bool inplace : {true, false}) {
        CAPTURE(inplace);
        auto arena = mem.alloc(2 * B * image);
        std::vector<float> host_arena(2 * B * 2 * kSlots * 512, -999.0F);

        // Seq 0 starts at odd frontier 29 (carry at pos=28 -> slot (28>>1)&3 = 2)
        // Seq 1 starts at even frontier 30 (no pre-step carry needed)
        const std::array<int, B> starts = {29, 30};
        std::vector<float> pre_kv(512), pre_g(512);
        for (int d = 0; d < 512; ++d) {
            pre_kv[d] = 1.5F + 0.001F * d;
            pre_g[d]  = 0.75F;
        }
        const int pre_slot0 = ((starts[0] - 1) >> 1) & 3;
        std::copy(pre_kv.begin(), pre_kv.end(), host_arena.begin() + pre_slot0 * 512);
        std::copy(pre_g.begin(), pre_g.end(), host_arena.begin() + kSlots * 512 + pre_slot0 * 512);
        h2d_sync(arena.data, host_arena.data(), host_arena.size() * sizeof(float));

        std::vector<std::int64_t> src = {0, image};
        std::vector<std::int64_t> dst =
            inplace ? src : std::vector<std::int64_t>{2 * image, 3 * image};
        Csa2CaStateView ca{};
        ca.ca_slots       = kSlots;
        ca.state          = {arena, mem.put(DType::I64, {B}, src), mem.put(DType::I64, {B}, dst),
                             size_t(image), B};
        ca.ca_kv_field    = {0, field, field};
        ca.ca_score_field = {field, field, field};

        std::vector<float> raw(B * T * 512), gate(B * T * 512);
        std::vector<int> pos(B * T);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                pos[b * T + t] = starts[b] + t;
                for (int d = 0; d < 512; ++d) {
                    raw[(b * T + t) * 512 + d]  = 0.1F * float(b + 1) + 0.01F * float(t) + 1e-4F * d;
                    gate[(b * T + t) * 512 + d] = -0.2F + 0.05F * float(t);
                }
            }
        }
        Csa2CompressPrepareInput input{};
        input.compress_ratio = 2;
        input.latent_norm    = norm;
        input.wkv_raw        = mem.put(DType::FP32, {512, T, B}, raw);
        input.wgate_raw      = mem.put(DType::FP32, {512, T, B}, gate);
        Csa2CompressPrepareOutput out{mem.make(DType::BF16, {512, B * T}),
                                      mem.make(DType::I32, {B * T}), mem.make(DType::I32, {B * T}),
                                      mem.make(DType::I32, {1})};

        csa2_compress_prepare(input, rope_spec(512, &inv), mem.put(DType::I32, {T, B}, pos),
                              mem.ints({T, T}), mem.ints({0, 1}), ca, ca, tr.binding, fmt, out, e);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Verify ALL intermediate speculative carry slots for accept k = 0..6 are intact!
        for (int b = 0; b < B; ++b) {
            std::vector<float> after_kv(kSlots * 512), after_g(kSlots * 512);
            CUDA_CHECK(cudaMemcpy(after_kv.data(), arena.data + dst[b], field,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(after_g.data(), arena.data + dst[b] + field, field,
                                  cudaMemcpyDeviceToHost));
            for (int k = 0; k <= T; ++k) {
                const int next_f = starts[b] + k;
                if ((next_f & 1) == 0) { continue; }
                const int slot = ((next_f - 1) >> 1) & 3;
                for (int d = 0; d < 512; ++d) {
                    const float exp_kv =
                        (k == 0) ? pre_kv[d] : raw[(b * T + (k - 1)) * 512 + d];
                    const float exp_g =
                        (k == 0) ? pre_g[d] : gate[(b * T + (k - 1)) * 512 + d];
                    REQUIRE(after_kv[slot * 512 + d] == exp_kv);
                    REQUIRE(after_g[slot * 512 + d] == exp_g);
                }
            }
        }

        // Readonly replay with empty outputs MUST NOT mutate after_ca!
        std::vector<Byte> snap_before(arena.bytes);
        CUDA_CHECK(cudaMemcpy(snap_before.data(), arena.data, arena.bytes, cudaMemcpyDeviceToHost));
        input.is_kv_readonly_replay = true;
        Csa2CompressPrepareOutput empty_out{};
        csa2_compress_prepare(input, rope_spec(512, &inv), mem.put(DType::I32, {T, B}, pos),
                              mem.ints({T, T}), mem.ints({0, 1}), ca, ca, tr.binding, fmt,
                              empty_out, e);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<Byte> snap_after(arena.bytes);
        CUDA_CHECK(cudaMemcpy(snap_after.data(), arena.data, arena.bytes, cudaMemcpyDeviceToHost));
        REQUIRE(snap_before == snap_after);
    }
}

TEST_CASE("CSA2 prefill MMA and L24 union-tile exactness across formats, CP, ragged and unsorted filters") {
    DeviceContext dev(0);
    const auto e = dev.execution_view();

    // Use exact small integer values so Q/K quantization (both MXFP4 & FP8) is lossless
    // and Top-K IDs + tie-breaking (prefer lower ID) match FP64 reference 100% deterministically.
    constexpr int kSlots = 640; // 80 candidate blocks (each 8 slots) -> triggers compaction & topk
    constexpr int kT     = 64;  // Triggers prefill_mma_kernel (T>=16) & prefill_l24_mma_kernel

    for (auto f : formats) {
        if (f.index_k_quant == Format::None) continue;
        CAPTURE(int(f.index_k_quant));
        const int pt = int(f.page_tokens);
        for (int cp : {1, 2, 4}) {
            CAPTURE(cp);
            const int rank = cp > 1 ? 1 : 0;
            Pool m;
            Track tr(m, f, 1, kSlots, cp, rank);
            std::vector<double> k_all(kSlots * 128, 0.0);
            std::vector<std::uint8_t> owned_mask(kSlots, 0);
            for (int j = 0; j < kSlots; ++j) {
                const bool own = ((j / pt) % cp) == rank;
                owned_mask[j]  = own ? 1 : 0;
                auto kv        = std::span(k_all).subspan(j * 128, 128);
                // Distinct patterns + deliberate ties (j % 17 == 0) to verify lower-ID tie-breaking.
                const double base = (j % 17 == 0) ? 2.0 : ((j % 5 == 0) ? 1.0 : 0.5);
                for (int d = 0; d < 128; ++d) {
                    kv[d] = ((d + j) % 7 == 0) ? -base : ((d % 4 == 0) ? base : 0.0);
                }
                if (own) tr.put(2, j, kv);
            }
            tr.upload();

            std::vector<double> q_all(kT * 4096, 0.0);
            std::vector<float> w_all(kT * 32, 0.0F);
            std::vector<double> w_f64(kT * 32, 0.0);
            std::vector<int> h_pos(kT);
            for (int t = 0; t < kT; ++t) {
                h_pos[t] = 560 + t; // causal frontier grows across 560..623
                for (int h = 0; h < 32; ++h) {
                    const float wv        = ((h + t) % 3 == 0) ? 1.0F : 0.5F;
                    w_all[t * 32 + h]     = wv;
                    w_f64[t * 32 + h]     = wv;
                    for (int d = 0; d < 128; ++d) {
                        const double qv = ((d + h + t) % 8 == 0) ? 1.0 : (((d + h) % 5 == 0) ? -1.0 : 0.0);
                        q_all[(t * 32 + h) * 128 + d] = qv;
                    }
                }
            }

            auto d_q    = m.bf({128, 32, kT, 1}, q_all);
            auto d_w    = m.put(DType::FP32, {32, kT, 1}, w_all);
            auto d_pos  = m.put(DType::I32, {kT, 1}, h_pos);
            auto d_val  = m.ints({kT});
            auto d_rows = m.ints({0});

            Csa2IndexerGeometry g{};
            g.compress_ratio = 1;
            g.score_scale    = 0.0F; // Exercise dynamic 1/sqrt(head_dim * index_heads) derivation!

            // 1) Level-1 L20 prefill (block source + pin) via prefill_mma_kernel
            {
                WorkspaceArena ws(m.alloc(
                    csa2_sparse_indexer_workspace_capacity_bytes(g, f.index_k_quant, 1, 1, kT)));
                Csa2CandidateBlockSelection cand{
                    m.make(DType::I32, {2048, kT, 1}),
                    m.make(DType::I32, {kT, 1}),
                    cp > 1 ? m.make(DType::U64, {2048, kT, 1}) : Tensor{}};
                Csa2IndexerSelection out{
                    m.make(DType::I32, {512, kT, 1}),
                    m.make(DType::I32, {kT, 1}),
                    cp > 1 ? m.make(DType::U64, {512, kT, 1}) : Tensor{},
                    &cand,
                    nullptr};
                replay(e, [&] {
                    csa2_sparse_indexer(d_q, d_w, tr.binding, d_pos, d_val, d_rows, g, ws, out, e);
                });
                auto ref = reference_csa2_sparse_indexer_f64(q_all, w_f64, k_all, h_pos, g, true,
                                                             {}, {}, owned_mask);
                check_ids(out.slot_ids, ref.slot_ids);
                check_ids(out.slot_counts, ref.slot_counts);
                check_ids(cand.block_ids, ref.cand_block_ids);
                check_ids(cand.block_counts, ref.cand_counts);
            }

            // 2) Level-2 L24 filtered prefill via prefill_l24_mma_kernel: BOTH sorted AND unsorted+negative!
            Csa2IndexerGeometry g_l24 = g;
            constexpr int kCandCap    = 64;
            g_l24.candidate_topk_blocks = kCandCap;
            for (const bool unsorted : {false, true}) {
                CAPTURE(unsorted);
                std::vector<int> h_cids(kT * kCandCap, -1);
                std::vector<int> h_ccnt(kT, 0);
                for (int t = 0; t < kT; ++t) {
                    const int max_blk = (h_pos[t] + 1) / 8;
                    std::vector<int> blks;
                    // Mix overlapping blocks + per-query shifted blocks + edge block
                    for (int b = 0; b < max_blk && static_cast<int>(blks.size()) < 28; ++b) {
                        if ((b + (t / 4)) % 2 == 0) blks.push_back(b);
                    }
                    if (unsorted) {
                        // Reverse & interleave a negative entry inside [0..cnt) to trigger unsorted fallback
                        std::reverse(blks.begin(), blks.end());
                        if (blks.size() >= 4) blks.insert(blks.begin() + 2, -1);
                    }
                    h_ccnt[t] = static_cast<int>(blks.size());
                    for (size_t i = 0; i < blks.size(); ++i) h_cids[t * kCandCap + i] = blks[i];
                }
                Csa2CandidateBlockSelection cin{m.put(DType::I32, {kCandCap, kT, 1}, h_cids),
                                                m.put(DType::I32, {kT, 1}, h_ccnt),
                                                {}};
                WorkspaceArena ws(m.alloc(
                    csa2_sparse_indexer_workspace_capacity_bytes(g_l24, f.index_k_quant, 1, 1, kT)));
                Csa2IndexerSelection out{
                    m.make(DType::I32, {512, kT, 1}),
                    m.make(DType::I32, {kT, 1}),
                    cp > 1 ? m.make(DType::U64, {512, kT, 1}) : Tensor{},
                    nullptr,
                    &cin};
                replay(e, [&] {
                    csa2_sparse_indexer(d_q, d_w, tr.binding, d_pos, d_val, d_rows, g_l24, ws, out, e);
                });
                auto ref = reference_csa2_sparse_indexer_f64(q_all, w_f64, k_all, h_pos, g_l24, false,
                                                             h_cids, h_ccnt, owned_mask);
                check_ids(out.slot_ids, ref.slot_ids);
                check_ids(out.slot_counts, ref.slot_counts);
            }

            // 3) Ragged 2-segment prefill (lengths 20 + 44 = 64) on cp == 1
            if (cp == 1) {
                RaggedBatchView rb{m.ints({0, 20, kT}), m.ints({0, 0}), m.ints(h_pos), 2, kT, 44};
                auto d_qr = m.bf({128, 32, kT}, q_all);
                auto d_wr = m.put(DType::FP32, {32, kT}, w_all);
                WorkspaceArena ws(m.alloc(
                    csa2_sparse_indexer_workspace_capacity_bytes(g, f.index_k_quant, 1, 2, kT)));
                Csa2IndexerSelection out{m.make(DType::I32, {512, kT}), m.make(DType::I32, {kT}), {},
                                         nullptr, nullptr};
                replay(e, [&] { csa2_sparse_indexer(d_qr, d_wr, tr.binding, rb, g, ws, out, e); });
                auto ref = reference_csa2_sparse_indexer_f64(q_all, w_f64, k_all, h_pos, g, false,
                                                             {}, {}, owned_mask);
                check_ids(out.slot_ids, ref.slot_ids);
                check_ids(out.slot_counts, ref.slot_counts);
            }
        }
    }
}

TEST_CASE("CSA2 L=1M sparse indexer O(1) workspace, L20 pin and cp=1/2/4") {
    DeviceContext dev(0);
    const auto e = dev.execution_view();
    constexpr int kL        = 1048576; // 1M tokens (ratio=1 => 131,072 L20 blocks)
    constexpr int kPinBlock = (kL - 1) / 8; // 131,071

    for (auto f : formats) {
        if (f.index_k_quant == Format::None) continue;
        CAPTURE(int(f.index_k_quant));
        const int pt = int(f.page_tokens);
        Csa2IndexerGeometry g{};
        g.compress_ratio = 1;
        g.score_scale    = 0.0F; // Exercise dynamic scale
        int sm_count = 48;
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
        const std::size_t ws_bytes =
            csa2_sparse_indexer_workspace_capacity_bytes(g, f.index_k_quant, 1, 1, 1);
        const std::size_t max_ws_bytes =
            static_cast<std::size_t>(std::max(sm_count, 48)) * (512ULL << 10);
        CHECK(ws_bytes <= max_ws_bytes); // Strictly O(1) in L=1M, <= 512 KiB/SM!

        for (int cp : {1, 2, 4}) {
            CAPTURE(cp);
            Pool m;
            // Allocate only 2 physical pages: page 0 (high score keys = 2.0) and page 1 (low score
            // keys = 0.25) mapped to the very last page so block 131,071 MUST be pinned despite
            // having the lowest score!
            Track tr(m, f, 1, pt * 2, cp, 0);
            std::vector<double> hi_k(128, 2.0), lo_k(128, 0.25);
            for (int j = 0; j < pt; ++j) tr.put(2, j, hi_k);
            for (int j = pt; j < pt * 2; ++j) tr.put(2, j, lo_k);
            tr.upload();

            auto& track             = tr.binding.track;
            const int total_gpages  = kL / pt;
            const int local_pages   = (total_gpages + cp - 1) / cp;
            const int hi_phys       = tr.table[0];
            const int lo_phys       = tr.table[1];
            std::vector<int> pt(local_pages, hi_phys);
            const int last_gp = total_gpages - 1;
            if ((last_gp % cp) == 0) { pt[last_gp / cp] = lo_phys; }
            track.max_pages_per_seq = static_cast<std::uint32_t>(local_pages);
            track.page_table        = m.put(DType::I32, {local_pages, 1}, pt);

            auto q   = m.bf({128, 32, 1, 1}, std::vector<double>(4096, 1.0));
            auto w   = m.put(DType::FP32, {32, 1, 1}, std::vector<float>(32, 1.0F));
            auto pos = m.put(DType::I32, {1, 1}, std::vector<int>{kL - 1});
            auto val = m.ints({1});
            auto row = m.ints({0});

            Csa2CandidateBlockSelection cand{
                m.make(DType::I32, {2048, 1, 1}),
                m.make(DType::I32, {1, 1}),
                cp > 1 ? m.make(DType::U64, {2048, 1, 1}) : Tensor{}};
            Csa2IndexerSelection out{
                m.make(DType::I32, {512, 1, 1}),
                m.make(DType::I32, {1, 1}),
                cp > 1 ? m.make(DType::U64, {512, 1, 1}) : Tensor{},
                &cand,
                nullptr};
            WorkspaceArena ws(m.alloc(ws_bytes));
            replay(e, [&] { csa2_sparse_indexer(q, w, tr.binding, pos, val, row, g, ws, out, e); });

            auto sc = read<int>(out.slot_counts);
            auto bc = read<int>(cand.block_counts);
            auto bi = read<int>(cand.block_ids);
            REQUIRE(sc[0] == 512);
            REQUIRE(bc[0] == 2048);
            const bool pin_owned = ((last_gp % cp) == 0);
            bool found_pin       = false;
            for (int i = 0; i < bc[0]; ++i) {
                if (bi[i] == kPinBlock) found_pin = true;
                if (i > 0) CHECK(bi[i] > bi[i - 1]); // Strictly ascending unique IDs
            }
            CHECK(found_pin == pin_owned);
        }
    }
}

TEST_CASE("CSA2 cp_merge cp=4 1M_id deduplication and lower-ID tie-breaking") {
    DeviceContext dev(0);
    const auto e = dev.execution_view();
    Pool m;
    constexpr int Q  = 16;
    constexpr int cp = 4;

    // 1) csa2_candidate_block_merge K=2048, cp=4, 1M block IDs + cross-rank duplicates + ties
    {
        constexpr int K = 2048;
        std::vector<Key> v(static_cast<size_t>(cp) * Q * K, 0ULL);
        for (int r = 0; r < cp; ++r) {
            for (int q = 0; q < Q; ++q) {
                for (int i = 0; i < K; ++i) {
                    const int id = (i < 64) ? (130000 + i) : (100000 + r * 3000 + i * 2 + (q & 1));
                    const float sc = (i % 13 == 0) ? 42.0F : float(K - i) * 0.1F + float(r) * 0.01F;
                    v[(static_cast<size_t>(r) * Q + q) * K + i] = pack_candidate_order_key(sc, id);
                }
            }
        }
        auto gathered = m.put(DType::U64, {K, Q, cp}, v);
        Csa2CandidateBlockSelection out{m.make(DType::I32, {K, Q}), m.make(DType::I32, {Q}), {}};
        replay(e, [&] { csa2_candidate_block_merge(gathered, out, e); });
        std::vector<int> ids, counts;
        reference_csa2_candidate_block_merge(v, Q, K, cp, ids, counts);
        check_ids(out.block_ids, ids);
        check_ids(out.block_counts, counts);
    }

    // 2) csa2_index_topk_merge K=512, cp=4, 1M slot IDs + ties + rank filter
    {
        constexpr int K   = 512;
        constexpr int spp = 16;
        std::vector<Key> v(static_cast<size_t>(cp) * Q * K, 0ULL);
        for (int r = 0; r < cp; ++r) {
            for (int q = 0; q < Q; ++q) {
                for (int i = 0; i < K; ++i) {
                    const int page = (10000 + i) * cp + r;
                    const int id   = page * spp + ((i + q) % spp);
                    const float sc = (i % 11 == 0) ? 19.5F : float(K - i) * 0.25F;
                    v[(static_cast<size_t>(r) * Q + q) * K + i] = pack_candidate_order_key(sc, id);
                }
            }
        }
        auto gathered = m.put(DType::U64, {K, Q, cp}, v);
        Csa2IndexerSelection out{m.make(DType::I32, {K, Q}), m.make(DType::I32, {Q}), {}, nullptr,
                                 nullptr};
        replay(e, [&] { csa2_index_topk_merge(gathered, spp, 2, cp, out, e); });
        std::vector<int> ids, counts;
        reference_csa2_index_topk_merge(v, Q, K, spp, 2, cp, ids, counts);
        check_ids(out.slot_ids, ids);
        check_ids(out.slot_counts, counts);
    }
}

TEST_CASE("CSA2 compressor contract edges: Batched T>6 reject, empty ragged CoW, readonly output and host 1M RoPE") {
    DeviceContext dev(0);
    const auto e      = dev.execution_view();
    const auto stream = cuda_stream_of(e);
    Pool mem;
    const auto fmt = Csa2KvFormat::fp8_pertoken_static_idx();
    Track tr(mem, fmt, 2, 128, 1, 0, 2);
    auto norm = mem.bf({512}, std::vector<double>(512, 1.0));

    constexpr int kSlots = 4;
    const int image      = 2 * kSlots * 512 * 4;
    const size_t field   = image / 2;

    // 1) Batched ratio=2 with T=7 > 2*(ca_slots-1)=6 MUST throw std::invalid_argument
    {
        auto arena = mem.alloc(image);
        Csa2CaStateView ca{};
        ca.ca_slots       = kSlots;
        ca.state          = {arena, mem.put(DType::I64, {1}, std::vector<std::int64_t>{0}),
                             mem.put(DType::I64, {1}, std::vector<std::int64_t>{0}), size_t(image), 1};
        ca.ca_kv_field    = {0, field, field};
        ca.ca_score_field = {field, field, field};
        Csa2CompressPrepareInput in{};
        in.compress_ratio = 2;
        in.latent_norm    = norm;
        in.wkv_raw        = mem.put(DType::FP32, {512, 7, 1}, std::vector<float>(512 * 7, 1.0F));
        in.wgate_raw      = mem.put(DType::FP32, {512, 7, 1}, std::vector<float>(512 * 7, 0.0F));
        Csa2CompressPrepareOutput out{};
        CHECK_THROWS_AS(
            csa2_compress_prepare(in, rope_spec(512),
                                  mem.put(DType::I32, {7, 1}, std::vector<int>{0, 1, 2, 3, 4, 5, 6}),
                                  mem.ints({7}), mem.ints({0}), ca, ca, tr.binding, fmt, out, e),
            std::invalid_argument);
    }

    // 2) Empty ragged segment CoW (cu_seqlens = {0, 0, 5}) preserves ALL 4 ca_slots of empty seq 0
    //    AND readonly replay with non-empty outputs does not mutate track or after_ca!
    {
        auto arena = mem.alloc(4 * image);
        std::vector<float> h_arena(4 * 2 * kSlots * 512, 0.0F);
        for (int i = 0; i < 2 * kSlots * 512; ++i) h_arena[i] = 3.25F + 0.001F * float(i % 97);
        h2d_sync(arena.data, h_arena.data(), h_arena.size() * sizeof(float));

        Csa2CaStateView ca{};
        ca.ca_slots       = kSlots;
        ca.state          = {arena, mem.put(DType::I64, {2}, std::vector<std::int64_t>{0, image}),
                             mem.put(DType::I64, {2}, std::vector<std::int64_t>{2 * image, 3 * image}),
                             size_t(image), 2};
        ca.ca_kv_field    = {0, field, field};
        ca.ca_score_field = {field, field, field};

        Csa2CompressPrepareInput in{};
        in.compress_ratio = 2;
        in.latent_norm    = norm;
        in.wkv_raw        = mem.put(DType::FP32, {512, 5}, std::vector<float>(512 * 5, 0.5F));
        in.wgate_raw      = mem.put(DType::FP32, {512, 5}, std::vector<float>(512 * 5, 0.25F));
        RaggedBatchView rb{mem.ints({0, 0, 5}), mem.ints({0, 1}), mem.ints({10, 11, 12, 13, 14}), 2,
                           5, 5};
        Csa2CompressPrepareOutput out{mem.make(DType::BF16, {512, 5}), mem.make(DType::I32, {5}),
                                      mem.make(DType::I32, {5}), mem.make(DType::I32, {1})};
        csa2_compress_prepare(in, rope_spec(512), rb, ca, ca, tr.binding, fmt, out, e);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> got_empty(2 * kSlots * 512);
        CUDA_CHECK(cudaMemcpy(got_empty.data(), arena.data + 2 * image, image, cudaMemcpyDeviceToHost));
        REQUIRE(std::equal(got_empty.begin(), got_empty.end(), h_arena.begin()));
        check_ids(out.group_count, {2}); // positions 10..14 => 2 pairs + trailing even 14

        // Readonly replay with non-empty outputs: track + ca arena stay byte-identical while outputs work
        std::vector<Byte> tr_snap(tr.host.size()), ca_snap(arena.bytes);
        CUDA_CHECK(cudaMemcpy(tr_snap.data(), tr.binding.track.arena_base.data, tr_snap.size(),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ca_snap.data(), arena.data, ca_snap.size(), cudaMemcpyDeviceToHost));
        in.is_kv_readonly_replay = true;
        Csa2CompressPrepareOutput ro_out{mem.make(DType::BF16, {512, 5}), mem.make(DType::I32, {5}),
                                         mem.make(DType::I32, {5}), mem.make(DType::I32, {1})};
        csa2_compress_prepare(in, rope_spec(512), rb, ca, ca, tr.binding, fmt, ro_out, e);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_ids(ro_out.group_count, {2});
        std::vector<Byte> tr_after(tr.host.size()), ca_after(arena.bytes);
        CUDA_CHECK(cudaMemcpy(tr_after.data(), tr.binding.track.arena_base.data, tr_after.size(),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ca_after.data(), arena.data, ca_after.size(), cudaMemcpyDeviceToHost));
        REQUIRE(tr_snap == tr_after);
        REQUIRE(ca_snap == ca_after);
    }

    // 3) Host-precomputed (inv_freq == nullptr) 5-bit double-word RoPE accuracy at pos = 1,048,575
    {
        auto bf_fmt  = Csa2KvFormat::unquantized_bf16();
        const int pt = int(bf_fmt.page_tokens);
        Track tr1m(mem, bf_fmt, 1, pt, 1, 0);
        auto& track       = tr1m.binding.track;
        constexpr int pos = 1048575;
        std::vector<int> pages(pos / pt + 1, -1);
        pages.back()            = tr1m.table[0];
        track.max_pages_per_seq = pages.size();
        track.page_table        = mem.ints(pages);
        auto raw  = mem.bf({128, 1}, std::vector<double>(128, 1.0));
        auto gain = mem.bf({128}, std::vector<double>(128, 1.0));
        auto d_p  = mem.ints({pos});
        auto d_r  = mem.ints({0});
        replay(e, [&] {
            csa2_index_key_prepare(raw, gain, 1e-20f, rope_spec(128, nullptr), d_p, d_r, {}, 1,
                                   false, tr1m.binding, bf_fmt, e);
        });
        auto view = tr1m.plane(2, pos % pt);
        auto* ptr = track.arena_base.data + (view.data() - tr1m.host.data());
        std::vector<Word> data(128);
        CUDA_CHECK(cudaMemcpy(data.data(), ptr, 256, cudaMemcpyDeviceToHost));
        std::vector<double> expected(128, 1.0);
        for (int i = 0; i < 32; ++i) {
            const double angle   = double(pos) * std::pow(160000.0, -double(i) / 32.0);
            expected[64 + i * 2] = std::cos(angle) - std::sin(angle);
            expected[65 + i * 2] = std::cos(angle) + std::sin(angle);
        }
        auto err = compare_bf16_vs_f64(data, expected);
        CHECK(err.max_abs < 0.004);
    }
}

TEST_CASE("CSA2 pipeline parent_kernel single-split wide candidate block_bw (2048 < bw < 4096) & poisoned workspace") {
    DeviceContext dev(0);
    const auto e      = dev.execution_view();
    const auto stream = cuda_stream_of(e);
    int sm_count      = 48;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));

    // Exact production trigger on GB10 (SM=48): multi-seq ragged prefill with b.b > 1 and
    // b.n >= sms * 16 (768) forces pipeline_kernel with a.splits == 1 at L20 (candidates_out != nullptr).
    // At L = 32970 with cp = 2 (ratio = 1), local block count is ~2061 (2048 < part.bw < 4096),
    // where parent_kernel MUST read candidates[0..part.bw-1] contiguously (padded == false)
    // instead of jumping to candidates[4096..] (next query's leaf / uninitialized a.parents).
    const int n_seqs  = 14;
    const int per_seq = std::max(60, (sm_count * 16 + n_seqs - 1) / n_seqs);
    const int total_q = n_seqs * per_seq; // >= sms * 16 => direct == false, a.splits == 1
    constexpr int kL  = 32970;            // blocks = 4122, per-rank ~2061 in (2048, 4096)
    const auto f      = Csa2KvFormat::native_fp4_fp8();
    const int pt      = int(f.page_tokens);

    Csa2IndexerGeometry g{};
    g.compress_ratio = 1;
    g.score_scale    = 0.0F;

    Pool m;
    // Reuse 2 physical pages across the 32970-token prefix (page 0: high score, page 1: low score).
    std::vector<double> hi_k(128, 2.0), lo_k(128, 0.25);
    const int total_gpages = (kL + pt - 1) / pt;

    std::vector<int> h_cu(n_seqs + 1, 0);
    std::vector<int> h_rows(n_seqs, 0);
    std::vector<int> h_pos(total_q, 0);
    for (int s = 0; s < n_seqs; ++s) {
        h_cu[s + 1] = (s + 1) * per_seq;
        for (int j = 0; j < per_seq; ++j) {
            h_pos[s * per_seq + j] = kL - per_seq + j;
        }
    }
    RaggedBatchView rb{m.ints(h_cu), m.ints(h_rows), m.ints(h_pos), n_seqs, total_q, per_seq};
    auto d_q = m.bf({128, 32, total_q}, std::vector<double>(size_t(total_q) * 4096, 1.0));
    auto d_w = m.put(DType::FP32, {32, total_q}, std::vector<float>(size_t(total_q) * 32, 1.0F));

    const std::size_t ws_bytes = csa2_sparse_indexer_ragged_workspace_capacity_bytes(
        g, f.index_k_quant, 1, total_q, 1, n_seqs, sm_count);
    auto ws_span = m.alloc(ws_bytes);

    // Poison the entire workspace with 0xffe81234e8123456ULL:
    //   - upper 32 bits 0xffe81234 look like a massive positive score (beats real scores!)
    //   - lower 32 bits ~0xe8123456 = 0x17edcba9 (positive int whose id*8 overflows signed int < 0!)
    // Any out-of-bounds read into uninitialized a.parents will inject 0x17edcba9 into cand_blocks
    // and immediately trigger illegal address in downstream filtered L24 indexer!
    {
        std::vector<Key> poison(ws_bytes / sizeof(Key), 0xffe81234e8123456ULL);
        h2d_sync(ws_span.data, poison.data(), poison.size() * sizeof(Key));
    }
    WorkspaceArena ws(ws_span);

    Csa2CandidateBlockSelection cand{
        m.make(DType::I32, {2048, total_q}),
        m.make(DType::I32, {total_q}),
        m.make(DType::U64, {2048, total_q})};
    Csa2IndexerSelection out{
        m.make(DType::I32, {512, total_q}),
        m.make(DType::I32, {total_q}),
        m.make(DType::U64, {512, total_q}),
        &cand,
        nullptr};

    for (int rank : {0, 1}) {
        CAPTURE(rank);
        // Allocate 2 local pages per rank (4 global pages at cp=2): global pages rank and rank+2.
        Track tr(m, f, 1, pt * 4, 2, rank);
        for (int j = 0; j < pt; ++j) tr.put(2, rank * pt + j, hi_k);
        for (int j = 0; j < pt; ++j) tr.put(2, (rank + 2) * pt + j, lo_k);
        tr.upload();

        const int local_pages = (total_gpages + 1) / 2;
        std::vector<int> ptab(local_pages, tr.table[0]);
        ptab.back()                        = tr.table[1];
        tr.binding.track.max_pages_per_seq = static_cast<std::uint32_t>(local_pages);
        tr.binding.track.page_table        = m.put(DType::I32, {local_pages, 1}, ptab);

        // Re-poison workspace before each rank's L20 run
        {
            std::vector<Key> poison(ws_bytes / sizeof(Key), 0xffe81234e8123456ULL);
            h2d_sync(ws_span.data, poison.data(), poison.size() * sizeof(Key));
        }

        // 1) L20 candidate source indexer (enters pipeline_kernel + parent_kernel with a.splits == 1)
        out.candidates_out = &cand;
        out.candidates_in  = nullptr;
        csa2_sparse_indexer(d_q, d_w, tr.binding, rb, g, ws, out, e);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Verify ALL candidate block IDs are strictly valid local blocks in [0, (kL+7)/8)
        auto h_bc = read<int>(cand.block_counts);
        auto h_bi = read<int>(cand.block_ids);
        const int max_blk = (kL + 7) / 8;
        for (int q_idx : {0, total_q / 2, total_q - 1}) {
            CAPTURE(q_idx);
            REQUIRE(h_bc[q_idx] == 2048);
            const int q_max_blk = (h_pos[q_idx] + 1 + 7) / 8;
            for (int j = 0; j < 2048; ++j) {
                const int bid = h_bi[size_t(q_idx) * 2048 + j];
                REQUIRE(bid >= 0);
                REQUIRE(bid < std::min(max_blk, q_max_blk));
                if (j > 0) { REQUIRE(bid > h_bi[size_t(q_idx) * 2048 + j - 1]); }
            }
        }

        // 2) Downstream L24 filtered indexer consuming L20 cand_blocks (crashes on bogus IDs!)
        out.candidates_out = nullptr;
        out.candidates_in  = &cand;
        csa2_sparse_indexer(d_q, d_w, tr.binding, rb, g, ws, out, e);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto h_sc = read<int>(out.slot_counts);
        REQUIRE(h_sc[total_q - 1] == 512);
    }

    // 3) Also verify a.splits == 2 with width > 2048 (padded == true, part.fan == 2) at L = 65600
    {
        const int q2       = std::max(1, (sm_count * 6) / 2); // a.splits == 2
        constexpr int kL2  = 65600;                           // cp=1 => ~8200 blocks => width ~4100 > 2048
        const int gpages2  = (kL2 + pt - 1) / pt;
        Track tr2(m, f, 1, pt * 2, 1, 0);
        for (int j = 0; j < pt; ++j) tr2.put(2, j, hi_k);
        for (int j = pt; j < pt * 2; ++j) tr2.put(2, j, lo_k);
        tr2.upload();
        std::vector<int> ptab2(gpages2, tr2.table[0]);
        ptab2.back()                        = tr2.table[1];
        tr2.binding.track.max_pages_per_seq = static_cast<std::uint32_t>(gpages2);
        tr2.binding.track.page_table        = m.put(DType::I32, {gpages2, 1}, ptab2);

        std::vector<int> cu2{0, q2 / 2, q2};
        std::vector<int> rows2{0, 0};
        std::vector<int> pos2(q2, kL2 - 1);
        RaggedBatchView rb2{m.ints(cu2), m.ints(rows2), m.ints(pos2), 2, q2, q2 - q2 / 2};
        auto d_q2 = m.bf({128, 32, q2}, std::vector<double>(size_t(q2) * 4096, 1.0));
        auto d_w2 = m.put(DType::FP32, {32, q2}, std::vector<float>(size_t(q2) * 32, 1.0F));
        const std::size_t ws2_bytes = csa2_sparse_indexer_ragged_workspace_capacity_bytes(
            g, f.index_k_quant, 1, q2, 1, 2, sm_count);
        auto ws2_span = m.alloc(ws2_bytes);
        {
            std::vector<Key> poison(ws2_bytes / sizeof(Key), 0xffe81234e8123456ULL);
            h2d_sync(ws2_span.data, poison.data(), poison.size() * sizeof(Key));
        }
        WorkspaceArena ws2(ws2_span);
        Csa2CandidateBlockSelection cand2{
            m.make(DType::I32, {2048, q2}), m.make(DType::I32, {q2}), {}};
        Csa2IndexerSelection out2{
            m.make(DType::I32, {512, q2}), m.make(DType::I32, {q2}), {}, &cand2, nullptr};
        csa2_sparse_indexer(d_q2, d_w2, tr2.binding, rb2, g, ws2, out2, e);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto h_bc2 = read<int>(cand2.block_counts);
        auto h_bi2 = read<int>(cand2.block_ids);
        REQUIRE(h_bc2[q2 - 1] == 2048);
        const int pin_blk = (kL2 - 1) / 8;
        bool has_pin      = false;
        for (int j = 0; j < 2048; ++j) {
            const int bid = h_bi2[size_t(q2 - 1) * 2048 + j];
            REQUIRE(bid >= 0);
            REQUIRE(bid <= pin_blk);
            if (bid == pin_blk) has_pin = true;
            if (j > 0) { REQUIRE(bid > h_bi2[size_t(q2 - 1) * 2048 + j - 1]); }
        }
        REQUIRE(has_pin);
    }
}
} // namespace
