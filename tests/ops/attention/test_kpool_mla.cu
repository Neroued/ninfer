#include "../common/poison_arena.cuh"
#include "../common/test_support.h"
#include "common/testing/attention/kpool_mla_reference.h"
#include "ninfer/core/execution_arena.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {
using W = std::uint16_t;
using U = std::uint8_t;
using Q = context::KvQuantFormat;

template <class T>
struct Buffer {
    std::vector<T> host;
    CanaryDeviceBuffer device;

    explicit Buffer(std::size_t n) : host(n), device(0, n * sizeof(T)) {}

    explicit Buffer(std::vector<T> values)
        : host(std::move(values)), device(0, host.size() * sizeof(T)) {
        upload();
    }

    void upload() { h2d_sync(device.span().data, host.data(), device.payload_bytes); }

    std::vector<T> read() {
        std::vector<T> y(host.size());
        CUDA_CHECK(
            cudaMemcpy(y.data(), device.span().data, device.payload_bytes, cudaMemcpyDeviceToHost));
        CHECK(device.verify_guards());
        return y;
    }

    MemorySpan span(bool gpu) {
        return gpu ? device.span()
                   : MemorySpan{reinterpret_cast<std::byte*>(host.data()), host.size() * sizeof(T)};
    }

    Tensor view(bool gpu, std::initializer_list<int> shape,
                DType type = std::is_same_v<T, int>            ? DType::I32
                             : std::is_same_v<T, float>        ? DType::FP32
                             : std::is_same_v<T, std::int64_t> ? DType::I64
                                                               : DType::BF16) {
        return Tensor(span(gpu), type, shape);
    }
};

struct TrackFixture {
    int b, pages, d, pool, bytes;
    bool fp;
    Buffer<int> table;
    Buffer<U> arena;

    TrackFixture(int b, int pages, int d, int pool, bool fp, int physical)
        : b(b), pages(pages), d(d), pool(pool),
          bytes(256 + (64 / pool) * d * (fp ? 1 : 2) + (fp ? 256 : 0)), fp(fp), table(b * pages),
          arena(physical * bytes) {
        for (int j = 0; j < b * pages; ++j)
            table.host[j] = ((j * 17 + 3) % physical) * (bytes / 256);
        table.upload();
        std::fill(arena.host.begin(), arena.host.end(), 255);
        test_poison::poison_u8_ff(arena.device.span());
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    PagedKvTrackView view(bool gpu) {
        PagedKvTrackView t{};
        t.arena_base        = arena.span(gpu);
        t.page_table        = table.view(gpu, {pages, b});
        t.max_pages_per_seq = pages;
        t.record_bytes      = bytes;
        t.num_planes        = fp ? 2 : 1;
        t.planes[0]         = {256,
                               0,
                       fp ? DType::FP8_E4M3FN : DType::BF16,
                       fp ? Q::Fp8Group128Ue8m0 : Q::None,
                               unsigned(d),
                               1,
                               unsigned(pool)};
        if (fp)
            t.planes[1] = {std::size_t(bytes - 256), 0, DType::U8,     Q::Fp8Group128Ue8m0,
                           unsigned(d / 128),        1, unsigned(pool)};
        return t;
    }

    void fill(int span = 2) {
        for (std::size_t off = 0; off < arena.host.size(); off += bytes) {
            U* data = arena.host.data() + off + 256;
            for (int j = 0; j < 64 * d / pool; j++) {
                if (fp)
                    data[j] = (splitmix64(off + j) % 120) | (j % 3 == 0 ? 128 : 0);
                else
                    reinterpret_cast<W*>(data)[j] =
                        float_to_bf16_bits_rn(uniform_f32(off + j, 98, -1, 1));
            }
            if (fp)
                for (int j = 0; j < 64 * d / pool / 128; j++)
                    data[64 * d / pool + j] = 120 - span + (j % (span + 1));
        }
        arena.upload();
    }

    void check() {
        const auto got = arena.read();
        double error = 0, base = 0;
        std::size_t poison_changes = 0;
        for (std::size_t off = 0; off < got.size(); off += bytes) {
            for (int j = 0; j < 256; j++) poison_changes += got[off + j] != 255;
            for (int j = 0; j < 64 * d / pool; j++) {
                auto decode = [&](const auto& a) {
                    const U* data = a.data() + off + 256;
                    return fp ? fp8_e4m3fn_to_float(data[j]) *
                                    ue8m0_to_float(data[64 * d / pool + j / 128])
                              : bf16_bits_to_float(reinterpret_cast<const W*>(data)[j]);
                };
                double x = decode(arena.host), y = decode(got);
                if (std::isnan(x)) {
                    poison_changes += !std::isnan(y);
                    continue;
                }
                error += (x - y) * (x - y);
                base += x * x;
            }
        }
        CHECK(poison_changes == 0);
        CHECK(std::sqrt(error / (base + 1e-20)) < (fp ? 0.01 : 0.003));
    }
};

struct State {
    int b, l;
    Buffer<W> data;
    Buffer<std::int64_t> offsets;

    State(int b, int l, int seed)
        : b(b), l(l), data(make_host_bf16(b * l * 768, seed)), offsets(b) {
        for (int j = 0; j < b; j++) offsets.host[j] = std::int64_t(b - j - 1) * l * 1536;
        offsets.upload();
    }

    KpoolTailStateView view(bool gpu) {
        auto index = offsets.view(gpu, {b});
        return {{data.span(gpu), index, index, std::size_t(l) * 1536, b},
                {0, 768, 768, DType::BF16, unsigned(l)},
                {std::size_t(l) * 768, 768, 768, DType::BF16, unsigned(l)},
                unsigned(l - 1)};
    }
};

struct Batch {
    int b, t, n, width, height;
    bool ragged;
    Buffer<int> rows, pos, valid, cu;

    Batch(int b, int t, bool ragged)
        : b(b), t(t), n(b * t), width(ragged ? n : t), height(ragged ? 1 : b), ragged(ragged),
          rows(b), pos(n), valid(b), cu(b + 1) {
        for (int i = 0; i < b; i++) {
            rows.host[i]  = b - 1 - i;
            cu.host[i]    = i * t + (ragged && i % 2 ? 1 : 0);
            valid.host[i] = t;
        }
        cu.host[b] = n;
        rows.upload();
        cu.upload();
    }

    Tensor positions(bool gpu) { return pos.view(gpu, {width, height}); }

    RaggedBatchView packed(bool gpu) {
        return {cu.view(gpu, {b + 1}), rows.view(gpu, {b}), positions(gpu), b, n, t + 1};
    }

    KpoolReferenceBatch ref() {
        return {pos.host, rows.host, valid.host,
                ragged ? std::span<const int>(cu.host) : std::span<const int>{}};
    }
};

void check_words(Buffer<W>& v) {
    auto actual            = v.read();
    std::size_t mismatches = 0;
    double err = 0, norm = 0;
    for (std::size_t i = 0; i < actual.size(); i++) {
        double x = bf16_bits_to_float(v.host[i]), y = bf16_bits_to_float(actual[i]);
        if (v.host[i] == 0 || v.host[i] == test_poison::kBf16QuietNaN) {
            mismatches += actual[i] != v.host[i];
            continue;
        }
        err += (x - y) * (x - y);
        norm += x * x;
    }
    CHECK(mismatches == 0);
    CHECK(std::sqrt(err / (norm + 1e-20)) < 0.002);
}

// Signal before the stores so that a dependent consumer must wait for all
// producer CTAs. The test target has no projection-library dependency.
__global__ void publish_projection(const W* input, W* output) {
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    output[i]    = input[i];
}

void prepare_case(const DeviceContext& dev, int b, int t, bool ragged, bool fp, bool record,
                  int mode, bool alias) {
    INFO("B=", b, ",T=", t, ",ragged=", ragged, ",FP8=", fp, ",record=", record, ",mode=", mode,
         ",alias=", alias);
    Batch a(b, t, ragged);
    const int n = a.n, w = a.width, h = a.height, rw = ragged ? n : t + 2;
    Buffer<int> offsets(std::vector<int>(b, 1));
    for (int j = 0; j < b; j++) {
        a.valid.host[j] = j == 0 ? t : j == b - 1 ? 0 : t / 2;
        for (int m = a.cu.host[j]; m < a.cu.host[j + 1]; m++)
            a.pos.host[m] = 61 + j % 4 + m - a.cu.host[j];
    }
    a.valid.upload();
    a.pos.upload();
    TrackFixture latent(b, 3, 512, 1, fp, 3 * b), index(b, 3, 128, 4, mode == 2 ? !fp : fp, 3 * b);
    State src(b, 2, 7), dst(b, 2, 9);
    Buffer<W> c(make_host_bf16(n * 512, 31)), k(make_host_bf16(n * 128, 67)),
        g(make_host_bf16(n * 128, 70)), q(make_host_bf16(n * 1536, 11)),
        coeff(make_host_bf16(n * 32, 27)), ape(make_host_bf16(512, 12)),
        cn(make_host_bf16(512, 34)), kn(make_host_bf16(128, 4)),
        y(std::vector<W>(n * 1536, test_poison::kBf16QuietNaN)),
        rk(std::vector<W>(128 * rw * h, test_poison::kBf16QuietNaN)), rg(rk.host);
    Buffer<float> bias(make_host_f32(128, 19)), qn(make_host_f32(1536, 55)), co(n * 32);
    const bool dependent = fp && !mode;
    Buffer<W> producer(dependent ? c.host : std::vector<W>{0});
    auto exec = dev.execution_view();
    if (dependent) test_poison::poison_bf16_qnan(c.device.span(), cuda_stream_of(exec));
    auto invoke = [&](bool gpu) {
        KpoolMlaPrepareInput i{c.view(gpu, {512, w, h}), k.view(gpu, {128, w, h}),
                               g.view(gpu, {128, w, h})};
        KpoolMlaPrepareParams p{cn.view(gpu, {512}),
                                {},
                                kn.view(gpu, {128}),
                                bias.view(gpu, {128}),
                                ape.view(gpu, {128, 4})};
        p.index_hadamard = mode != 1;
        p.pdl_dependent  = dependent;
        if (gpu && dependent)
            publish_projection<<<n * 2, 256, 0, cuda_stream_of(exec)>>>(
                reinterpret_cast<const W*>(producer.device.span().data),
                static_cast<W*>(i.latent_raw.data));
        KpoolMlaPrepareOutput o{};
        if (mode < 2) {
            i.query_raw     = q.view(gpu, {1536, w, h});
            p.query_norm    = qn.view(gpu, {1536});
            o.query_lowrank = (alias ? q : y).view(gpu, {1536, w, h});
        }
        if (!mode) {
            i.head_coeff_raw = coeff.view(gpu, {32, w, h});
            o.head_coeff     = co.view(gpu, {32, w, h});
        }
        KpoolRawRecordWriteView r{};
        if (record)
            r = {rk.view(gpu, {128, rw, h}), rg.view(gpu, {128, rw, h}),
                 ragged ? Tensor{} : offsets.view(gpu, {b})};
        auto before = src.view(gpu),
             after  = record ? KpoolTailStateView{} : (alias ? before : dst.view(gpu));
        if (!gpu)
            reference_kpool_prepare_f64(a.ref(), i, p, before, after, latent.view(false),
                                        index.view(false), 0, r, o);
        else if (ragged)
            kpool_mla_prepare(i, p, a.packed(true), before, after, latent.view(true),
                              index.view(true), 0, r, o, exec);
        else
            kpool_mla_prepare(i, p, a.positions(true), a.valid.view(true, {b}),
                              a.rows.view(true, {b}), before, after, latent.view(true),
                              index.view(true), 0, r, o, exec);
    };
    capture_and_replay_graph(cuda_stream_of(exec), [&]() { invoke(true); });
    invoke(false);
    if (!mode) CHECK(co.read() == co.host);
    if (mode < 2) check_words(alias ? q : y);
    latent.check();
    index.check();
    if (record) {
        check_words(rk);
        CHECK(rg.read() == rg.host);
        CHECK(src.data.read() == src.data.host);
    } else
        check_words(alias ? src.data : dst.data);
}

void extract_case(const DeviceContext& dev, bool ragged, bool alias, int layers) {
    INFO("ragged=", ragged, ",alias=", alias, ",layers=", layers);
    constexpr int b = 8, t = 8;
    Batch a(b, t, ragged);
    State src(b, layers, 189), dst(b, layers, 42);
    Buffer<int> accepted(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 8}), base(b),
        live(std::vector<int>{1, 1, 1, 1, 1, 0, 1, 1});
    if (ragged) {
        a.cu.host[1] = 0;
        a.cu.upload();
    }
    for (int i = 0; i < b; ++i) {
        base.host[i] = 16 + i % 4;
        for (int j = a.cu.host[i]; j < a.cu.host[i + 1]; ++j)
            a.pos.host[j] = base.host[i] + j - a.cu.host[i];
    }
    base.upload();
    a.pos.upload();
    a.valid.upload();
    Buffer<W> keys(129 * b * t * layers), gates(keys.host.size());
    for (std::size_t j = 0; j < keys.host.size(); j++) {
        keys.host[j]  = splitmix64(j);
        gates.host[j] = splitmix64(j + 344);
    }
    keys.upload();
    gates.upload();
    for (bool gpu : {true, false}) {
        auto raw = [&](Buffer<W>& v) {
            auto x = ragged && alias ? v.view(gpu, {129, a.width, layers})
                                     : v.view(gpu, {129, a.width, a.height, layers});
            if (!ragged && alias) x = v.view(gpu, {129, a.width, layers, b}).permute({0, 1, 3, 2});
            x.ne[0] = 128;
            return x;
        };
        KpoolRawRecordReadView r{raw(keys), raw(gates), base.view(gpu, {b}),
                                 a.valid.view(gpu, {b})};
        auto before = src.view(gpu), after = alias ? before : dst.view(gpu);
        auto batch       = a.packed(gpu);
        batch.max_seqlen = 16;
        if (gpu) {
            auto exec = dev.execution_view();
            if (ragged)
                kpool_tail_extract(before, r.raw_keys, r.raw_gates, batch, after, exec);
            else
                kpool_tail_extract(before, r, accepted.view(true, {b}), after, live.view(true, {b}),
                                   exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        } else
            reference_kpool_extract(before, r, accepted.host, after,
                                    ragged ? std::span<const int>{}
                                           : std::span<const int>(live.host),
                                    ragged ? &batch : nullptr);
    }
    CHECK(src.data.read() == src.data.host);
    CHECK(dst.data.read() == dst.data.host);
}

struct Factor {
    bool mx;
    Buffer<U> data, scales;

    Factor(bool mx, int seed) : mx(mx), data(64 * 256 * 512 * (mx ? 1 : 2)), scales(64 * 256 * 16) {
        for (int j = 0; j < 64 * 256 * 512; ++j) {
            if (mx)
                data.host[j] =
                    ((splitmix64(j + seed) % 64) + 56) | (splitmix64(j + seed + 337) & 128);
            else
                reinterpret_cast<W*>(data.host.data())[j] =
                    float_to_bf16_bits_rn(uniform_f32(j, seed, -0.05, 0.05));
        }
        for (std::size_t i = 0; i < scales.host.size(); i++) scales.host[i] = 114 + i % 3;
        data.upload();
        scales.upload();
    }

    Weight view(bool gpu) {
        Weight w{};
        w.memory_kind = gpu ? MemoryKind::Device : MemoryKind::Cpu;
        w.device_id   = gpu ? 0 : -1;
        w.n           = 64 * 256;
        w.k           = 512;
        w.qtype       = mx ? QType::MXFP8 : QType::BF16;
        w.qdata       = data.span(gpu).data;
        w.layout      = mx ? QuantLayout::RowGroupScale : QuantLayout::Contiguous;
        if (mx) {
            w.scales      = scales.span(gpu).data;
            w.group       = 32;
            w.scale_dtype = DType::UE8M0;
        }
        return w;
    }
};

// Emulate the upstream selector on the captured stream. Replay advances
// through powers of two without any host edits to positions, pages or IDs.
__global__ void next_selection(int* position, int* count, int* ids) {
    __shared__ int pools;
    if (!threadIdx.x) {
        const int length = (*position + 1) * 2;
        *position        = length - 1;
        pools            = length / 4;
        *count           = min(pools, 512);
    }
    __syncthreads();
    ids[threadIdx.x] = (threadIdx.x * 503) % pools;
}

void sparse_case(const DeviceContext& dev, Factor& key, Factor& val, int b, int t, int pool,
                 bool fp, bool ragged, bool frozen, bool replay, int context_end = 65536,
                 int span = 2) {
    INFO("B=", b, ", T=", t, ", pool=", pool, ", FP8=", fp, ", MX=", key.mx, ", ragged=", ragged,
         ", reuse=", frozen, ", exponent span=", span);
    Batch a(b, t, ragged);
    const int n = a.n, w = a.width, h = a.height;
    KpoolMlaGeometry g{};
    g.block_tokens = pool;
    KpoolMlaKvFormat fmt{};
    fmt.latent_quant = fp ? Q::Fp8Group128Ue8m0 : Q::None;
    TrackFixture track(b, replay ? 4096 : (context_end + 63) / 64, 512, 1, fp, 73);
    track.fill(span);
    Buffer<int> counts(n), ids(n * 512), ends(n), rows(n);
    Buffer<W> query(make_host_bf16(std::size_t(n) * 16384, 337, 0.25f)), out(query.host.size());
    Buffer<float> lse(n * 64);
    KpoolMlaFactors factors{key.view(true), val.view(true)};
    const auto bytes =
        ragged ? kpool_sparse_mla_ragged_workspace_capacity_bytes(
                     g, fmt, factors.key_up.qtype, factors.value_up.qtype, n, n, b, b)
               : kpool_sparse_mla_workspace_capacity_bytes(g, fmt, factors.key_up.qtype,
                                                           factors.value_up.qtype, b, t, t);
    CanaryDeviceBuffer scratch(0, bytes);
    WorkspaceArena ws(scratch.span());
    auto selection = [&](bool gpu) {
        return SparseBlockSelection{ids.view(gpu, {512, w, h}), counts.view(gpu, {w, h}),
                                    frozen ? ends.view(gpu, {w, h}) : Tensor{}};
    };
    const auto exec   = dev.execution_view();
    const auto stream = cuda_stream_of(exec);
    Tensor o = out.view(true, {256, 64, w, h}), q = query.view(true, {256, 64, w, h}),
           log = lse.view(true, {64, w, h});
    KpoolSparseMlaOptions opts{ragged ? 0.07F : 0.F, (frozen || replay || ragged) ? &log : nullptr};
    auto launch = [&]() {
        auto map = frozen ? rows.view(true, {w, h}) : Tensor{};
        if (ragged)
            kpool_sparse_mla(q, factors, track.view(true), 0, a.packed(true), selection(true), map,
                             g, ws, o, exec, opts);
        else
            kpool_sparse_mla(q, factors, track.view(true), 0, a.positions(true),
                             a.valid.view(true, {b}), a.rows.view(true, {b}), selection(true), map,
                             g, ws, o, exec, opts);
    };
    if (replay) {
        a.pos.host[0] = 255;
        a.pos.upload();
        a.valid.upload();
    }
    cudaGraph_t capture{};
    cudaGraphExec_t graph{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (replay)
        next_selection<<<1, 512, 0, stream>>>(static_cast<int*>(a.positions(true).data),
                                              static_cast<int*>(selection(true).block_counts.data),
                                              static_cast<int*>(selection(true).block_ids.data));
    launch();
    CUDA_CHECK(cudaStreamEndCapture(stream, &capture));
    CUDA_CHECK(cudaGraphInstantiate(&graph, capture, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(capture));
    for (int length :
         replay ? std::vector<int>{512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144}
                : std::vector<int>{context_end}) {
        CAPTURE(length);
        for (int j = 0; j < b; j++) {
            const int first = a.cu.host[j], last = a.cu.host[j + 1];
            const int end   = j % 2 ? 64 : length;
            a.valid.host[j] = j == b - 1 && b >= 4 ? 0 : j > 1 ? t / 2 : t;
            for (int m = first; m < last; ++m) {
                const int p         = std::max(0, end - (last - m));
                a.pos.host[m]       = p;
                rows.host[m]        = first + ((m - first) / 4) * 4;
                const int e         = frozen ? std::max(0, p - 2) : p + 1;
                ends.host[m]        = e;
                const int available = e / pool;
                counts.host[m]      = std::min(available, 512);
                int stride          = 503;
                while (available && std::gcd(stride, available) != 1) stride += 2;
                for (int i = 0; i < counts.host[m]; i++)
                    ids.host[m * 512 + i] = (i * stride + m) % available;
            }
        }
        if (n >= 8 && frozen) {
            ends.host[4]   = 0;
            counts.host[4] = 0;
        }
        if (!replay) {
            a.pos.upload();
            a.valid.upload();
            rows.upload();
            counts.upload();
            ends.upload();
            ids.upload();
        }
        test_poison::poison_bf16_qnan(out.device.span(), stream);
        test_poison::poison_f32_qnan(scratch.span(), stream);
        CUDA_CHECK(cudaGraphLaunch(graph, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(scratch.verify_guards());
        auto y = out.read();
        std::vector<float> l;
        if (opts.lse_out) l = lse.read();
        std::vector<double> ref(y.size()), ref_lse(n * 64);
        std::vector<int> cols = {0, n - 1, n / 2};
        if (n >= 8) cols.push_back(4);
        if (b > 1 && a.cu.host[1] < n) cols.push_back(a.cu.host[1]);
        const std::array heads{0, 15, 32, 63};
        reference_kpool_sparse_f64(
            a.ref(), query.view(false, {256, 64, w, h}), {key.view(false), val.view(false)},
            track.view(false), 0, selection(false),
            frozen ? std::span<const int>(rows.host) : std::span<const int>{}, g, opts.scale, ref,
            ref_lse, cols, heads);
        for (int m : cols)
            for (int head : heads) {
                INFO("query=", m, ", head=", head);
                const int j = m * 64 + head;
                if (std::isinf(ref_lse[j])) {
                    CHECK(std::all_of(y.begin() + j * 256, y.begin() + (j + 1) * 256,
                                      [](W v) { return v == 0; }));
                    if (opts.lse_out) CHECK(l[j] == ref_lse[j]);
                    continue;
                }
                double err = 0, norm = 0;
                for (int d = j * 256; d < (j + 1) * 256; ++d) {
                    double delta = bf16_bits_to_float(y[d]) - ref[d];
                    err += delta * delta;
                    norm += ref[d] * ref[d];
                }
                CHECK(std::sqrt(err / norm) < (fp ? 0.045 : 0.012));
                if (opts.lse_out) CHECK(std::abs(l[j] - ref_lse[j]) < (fp ? 0.025 : 0.003));
            }
    }
    CUDA_CHECK(cudaGraphExecDestroy(graph));
}
} // namespace

TEST_CASE("KPool prepare and extraction state transitions") {
    DeviceContext dev(0);
    for (bool ragged : {false, true})
        for (bool alias : {false, true})
            for (int layers : {1, 20, 60}) extract_case(dev, ragged, alias, layers);
    for (bool fp : {false, true})
        for (bool record : {false, true})
            for (int mode = 0; mode < 3; ++mode) {
                for (int b : {1, 2, 4, 8, 16})
                    for (int t : {1, 4, 8, 16, 64}) {
                        const bool packed = (b == 2 || b == 8) && t > 1;
                        prepare_case(dev, b, t, packed, fp, record, mode, b <= 4 || t <= 8);
                    }
            }
}

TEST_CASE("KPool sparse replay and DSA") {
    DeviceContext dev(0);
    for (bool mx : {false, true}) {
        Factor key(mx, 1), val(mx, 2);
        if (!mx) {
            // A single sequence keeps the final query live in both direct and
            // split waves. Exercise short rows, partial tiles and full Top-K.
            for (int width : {12, 24, 48, 96, 144, 192})
                for (int span : {2, 4, 8})
                    for (int length : {48, 2051, 112640})
                        sparse_case(dev, key, val, 1, width, 4, true, false, true, false, length,
                                    span);
            // Check both sides of the fused reduction and the first full
            // wave, including the smallest possible tail on each SKU.
            for (int width : {7, 9, 15, 16, 17, 71, 72, 73, 79, 80, 81})
                sparse_case(dev, key, val, 1, width, 4, true, false, true, false, 2051);
        }
        for (bool fp : {false, true}) {
            for (int b : {1, 2, 4, 8, 16})
                for (int t : {1, 4, 8, 16, 64}) {
                    const bool packed = (b == 2 || b == 16) && t > 1;
                    sparse_case(dev, key, val, b, t, 4, fp, packed, t == 4 || t == 16,
                                b == 1 && t == 1);
                }
            sparse_case(dev, key, val, 1, 19, 4, fp, false, true, false);
            sparse_case(dev, key, val, 1, 19, 4, fp, false, false, false);
            sparse_case(dev, key, val, 4, 8, 1, fp, false, true, false);
            sparse_case(dev, key, val, 2, 1, 1, fp, true, false, false);
            // Last window reuses a full window's storage with a split singleton.
            sparse_case(dev, key, val, 1, 1025, 4, fp, false, false, false);
        }
    }
}

TEST_CASE("KPool sanitizer paths") {
    DeviceContext dev(0);
    prepare_case(dev, 4, 8, false, true, false, 0, true);
    prepare_case(dev, 2, 4, true, false, true, 0, false);
    extract_case(dev, true, false, 2);
    extract_case(dev, false, true, 2);
    Factor key(true, 15), value(false, 283);
    sparse_case(dev, key, value, 1, 1, 4, true, false, true, false);
    sparse_case(dev, key, value, 2, 1, 4, false, false, false, false);
    sparse_case(dev, value, key, 2, 4, 4, false, true, true, false);
    sparse_case(dev, value, key, 2, 4, 1, true, false, true, false);
    sparse_case(dev, key, value, 1, 64, 4, true, false, true, false);
    sparse_case(dev, key, value, 1, 64, 4, false, false, true, false);
    // A single ragged invocation includes both streaming and local gathers.
    for (bool fp : {false, true})
        sparse_case(dev, key, value, 2, 64, 4, fp, true, true, false, 262144);
}

namespace {

struct CpTrackFixture {
    int b, pages, d, pool, bytes;
    bool fp;
    unsigned cp_rank, cp_size;
    Buffer<int> table;
    Buffer<U> arena;

    CpTrackFixture(int b, int pages, int d, int pool, bool fp, unsigned cp_rank, unsigned cp_size)
        : b(b), pages(pages), d(d), pool(pool),
          bytes(256 + (64 / pool) * d * (fp ? 1 : 2) + (fp ? 256 : 0)), fp(fp), cp_rank(cp_rank),
          cp_size(cp_size), table(b * pages), arena(std::size_t(b) * pages * bytes) {
        const int total = b * pages;
        for (int j = 0; j < total; ++j) table.host[j] = (total - 1 - j) * (bytes / 256);
        table.upload();
        std::fill(arena.host.begin(), arena.host.end(), 255);
        test_poison::poison_u8_ff(arena.device.span());
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    std::size_t page_offset(int row, int local_page) const {
        return std::size_t(table.host[row * pages + local_page]) * 256;
    }

    PagedKvTrackView view(bool gpu) {
        PagedKvTrackView t{};
        t.arena_base        = arena.span(gpu);
        t.page_table        = table.view(gpu, {pages, b});
        t.max_pages_per_seq = pages;
        t.cp_rank           = cp_rank;
        t.cp_size           = cp_size;
        t.record_bytes      = bytes;
        t.num_planes        = fp ? 2 : 1;
        t.planes[0]         = {256,
                               0,
                               fp ? DType::FP8_E4M3FN : DType::BF16,
                               fp ? Q::Fp8Group128Ue8m0 : Q::None,
                               unsigned(d),
                               1,
                               unsigned(pool)};
        if (fp)
            t.planes[1] = {std::size_t(bytes - 256), 0, DType::U8, Q::Fp8Group128Ue8m0,
                           unsigned(d / 128),        1, unsigned(pool)};
        return t;
    }

    void check_against_ref(const CpTrackFixture& ref) {
        const auto got = arena.read();
        double error = 0, base = 0;
        std::size_t poison_changes = 0;
        const int row_elems        = (64 / pool) * d;
        for (int row = 0; row < b; ++row) {
            for (int lp = 0; lp < pages; ++lp) {
                const int gp            = lp * int(cp_size) + int(cp_rank);
                const std::size_t c_off = page_offset(row, lp);
                for (int j = 0; j < 256; ++j) poison_changes += got[c_off + j] != 255;
                if (gp >= ref.pages) {
                    for (int j = 256; j < bytes; ++j) poison_changes += got[c_off + j] != 255;
                    continue;
                }
                const std::size_t r_off = ref.page_offset(row, gp);
                for (int j = 0; j < row_elems; ++j) {
                    auto decode = [&](const std::vector<U>& a, std::size_t off) {
                        const U* data = a.data() + off + 256;
                        return fp ? fp8_e4m3fn_to_float(data[j]) *
                                        ue8m0_to_float(data[row_elems + j / 128])
                                  : bf16_bits_to_float(reinterpret_cast<const W*>(data)[j]);
                    };
                    const double x = decode(ref.arena.host, r_off);
                    const double y = decode(got, c_off);
                    if (std::isnan(x)) {
                        poison_changes += !std::isnan(y);
                        continue;
                    }
                    error += (x - y) * (x - y);
                    base += x * x;
                }
            }
        }
        CHECK(poison_changes == 0);
        CHECK(std::sqrt(error / (base + 1e-20)) < (fp ? 0.01 : 0.003));
    }
};

void fill_prefix_slot(CpTrackFixture& dst, int row, int local_page, int slot, std::uint64_t seed) {
    const std::size_t off = dst.page_offset(row, local_page);
    U* data               = dst.arena.host.data() + off + 256;
    const int d           = dst.d;
    const int row_elems   = (64 / dst.pool) * d;
    if (dst.fp) {
        for (int j = 0; j < d; ++j) {
            const std::uint64_t h = splitmix64(seed * 1024 + j);
            data[slot * d + j]    = static_cast<U>((h % 112) | ((h & 256) ? 128 : 0));
        }
        for (int g = 0; g < d / 128; ++g)
            data[row_elems + slot * (d / 128) + g] = static_cast<U>(118 + ((seed + g) % 3));
    } else {
        auto* words = reinterpret_cast<W*>(data);
        for (int j = 0; j < d; ++j)
            words[slot * d + j] = float_to_bf16_bits_rn(uniform_f32(seed * 1024 + j, 77, -1, 1));
    }
}

void run_cp_prepare_extract_case(const DeviceContext& dev, unsigned cp_size, bool fp, bool ragged) {
    INFO("cp_prepare_extract: cp_size=", cp_size, " fp=", fp, " ragged=", ragged);
    const auto exec   = dev.execution_view();
    const auto stream = cuda_stream_of(exec);

    // Part A: Two-step cross-page update mode (62..64 -> end=65, then 65..67 -> end=68)
    {
        constexpr int b = 2, t = 3;
        Batch a(b, t, ragged);
        const int n = a.n, w = a.width, h = a.height;
        const int global_pages = 3;
        const int local_pages  = (global_pages + int(cp_size) - 1) / int(cp_size);
        CpTrackFixture lat_ref(b, global_pages, 512, 1, fp, 0, 1);
        CpTrackFixture idx_ref(b, global_pages, 128, 4, fp, 0, 1);
        std::vector<CpTrackFixture> lat_cp, idx_cp;
        std::vector<State> src_cp, dst_cp;
        for (unsigned r = 0; r < cp_size; ++r) {
            lat_cp.emplace_back(b, local_pages, 512, 1, fp, r, cp_size);
            idx_cp.emplace_back(b, local_pages, 128, 4, fp, r, cp_size);
            src_cp.emplace_back(b, 1, 77);
            dst_cp.emplace_back(b, 1, 99);
        }
        State src_ref(b, 1, 77), dst_ref(b, 1, 99);

        Buffer<W> c(make_host_bf16(n * 512, 31)), k(make_host_bf16(n * 128, 67)),
            g(make_host_bf16(n * 128, 70)), q(make_host_bf16(n * 1536, 11)),
            coeff(make_host_bf16(n * 32, 27)), ape(make_host_bf16(512, 12)),
            cn(make_host_bf16(512, 34)), kn(make_host_bf16(128, 4));
        Buffer<float> bias(make_host_f32(128, 19)), qn(make_host_f32(1536, 55));
        Buffer<W> y_ref(n * 1536);
        Buffer<float> co_ref(n * 32);

        // Step 1: F=62, count=3 -> tokens 62, 63 (page 0), 64 (page 1); completes pool 60..63 on page 0
        // and updates canonical after_tail to [64] on ALL ranks!
        for (int s = 0; s < b; ++s) {
            const int base_pos = (s == 0) ? 62 : 126; // seq 0 crosses 0->1, seq 1 crosses 1->2
            for (int m = a.cu.host[s]; m < a.cu.host[s + 1]; ++m)
                a.pos.host[m] = base_pos + (m - a.cu.host[s]);
        }
        a.pos.upload();
        a.valid.upload();

        auto run_step = [&](bool step2) {
            const bool pdl = fp && !step2;
            Buffer<W> c_prod(c.host);
            KpoolMlaPrepareInput i_ref{c.view(false, {512, w, h}), k.view(false, {128, w, h}),
                                       g.view(false, {128, w, h}), q.view(false, {1536, w, h}),
                                       coeff.view(false, {32, w, h})};
            KpoolMlaPrepareParams p_ref{cn.view(false, {512}), qn.view(false, {1536}),
                                        kn.view(false, {128}), bias.view(false, {128}),
                                        ape.view(false, {128, 4})};
            p_ref.index_hadamard = true;
            KpoolMlaPrepareOutput o_ref{y_ref.view(false, {1536, w, h}),
                                        co_ref.view(false, {32, w, h})};
            auto& before_ref = step2 ? dst_ref : src_ref;
            auto& after_ref  = step2 ? src_ref : dst_ref;
            reference_kpool_prepare_f64(a.ref(), i_ref, p_ref, before_ref.view(false),
                                        after_ref.view(false), lat_ref.view(false),
                                        idx_ref.view(false), 0, {}, o_ref);

            for (unsigned r = 0; r < cp_size; ++r) {
                CAPTURE(r);
                CAPTURE(step2);
                Buffer<W> y_r(std::vector<W>(n * 1536, test_poison::kBf16QuietNaN));
                Buffer<float> co_r(n * 32);
                if (pdl) test_poison::poison_bf16_qnan(c.device.span(), stream);
                auto invoke = [&]() {
                    if (pdl)
                        publish_projection<<<n * 2, 256, 0, stream>>>(
                            reinterpret_cast<const W*>(c_prod.device.span().data),
                            reinterpret_cast<W*>(c.device.span().data));
                    KpoolMlaPrepareInput i_g{c.view(true, {512, w, h}), k.view(true, {128, w, h}),
                                             g.view(true, {128, w, h}), q.view(true, {1536, w, h}),
                                             coeff.view(true, {32, w, h})};
                    KpoolMlaPrepareParams p_g{cn.view(true, {512}), qn.view(true, {1536}),
                                              kn.view(true, {128}), bias.view(true, {128}),
                                              ape.view(true, {128, 4})};
                    p_g.index_hadamard = true;
                    p_g.pdl_dependent  = pdl;
                    KpoolMlaPrepareOutput o_g{y_r.view(true, {1536, w, h}),
                                              co_r.view(true, {32, w, h})};
                    auto& bef = step2 ? dst_cp[r] : src_cp[r];
                    auto& aft = step2 ? src_cp[r] : dst_cp[r];
                    if (ragged)
                        kpool_mla_prepare(i_g, p_g, a.packed(true), bef.view(true), aft.view(true),
                                          lat_cp[r].view(true), idx_cp[r].view(true), 0, {}, o_g,
                                          exec);
                    else
                        kpool_mla_prepare(i_g, p_g, a.positions(true), a.valid.view(true, {b}),
                                          a.rows.view(true, {b}), bef.view(true), aft.view(true),
                                          lat_cp[r].view(true), idx_cp[r].view(true), 0, {}, o_g,
                                          exec);
                };
                if (r == 0 && !step2) {
                    capture_and_replay_graph(stream, invoke);
                } else {
                    invoke();
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                CHECK(co_r.read() == co_ref.host);
                y_r.host = y_ref.host;
                check_words(y_r);
                auto& aft_cp = step2 ? src_cp[r] : dst_cp[r];
                aft_cp.data.host = after_ref.data.host;
                check_words(aft_cp.data);
                lat_cp[r].check_against_ref(lat_ref);
                idx_cp[r].check_against_ref(idx_ref);
            }
        };

        run_step(false);
        // Step 2: advance by 3 more tokens (65..67 completes pool 64..67 -> after_tail becomes 0!)
        for (int m = 0; m < n; ++m) a.pos.host[m] += t;
        a.pos.upload();
        run_step(true);
    }

    // Part B: Record mode across page boundary + kpool_tail_extract identical on all CP ranks
    {
        constexpr int b = 2, t = 8;
        Batch a(b, t, ragged);
        const int n = a.n, w = a.width, h = a.height, rw = ragged ? n : t + 2;
        const int global_pages = 3;
        const int local_pages  = (global_pages + int(cp_size) - 1) / int(cp_size);
        Buffer<int> rec_off(std::vector<int>(b, 1));
        for (int s = 0; s < b; ++s) {
            const int base_pos = (s == 0) ? 62 : 125;
            for (int m = a.cu.host[s]; m < a.cu.host[s + 1]; ++m)
                a.pos.host[m] = base_pos + (m - a.cu.host[s]);
        }
        a.pos.upload();
        a.valid.upload();

        CpTrackFixture lat_ref(b, global_pages, 512, 1, fp, 0, 1);
        CpTrackFixture idx_ref(b, global_pages, 128, 4, fp, 0, 1);
        State before_ref(b, 1, 13), after_ref(b, 1, 29);
        Buffer<W> c(make_host_bf16(n * 512, 41)), k(make_host_bf16(n * 128, 42)),
            g(make_host_bf16(n * 128, 43)), ape(make_host_bf16(512, 44)),
            cn(make_host_bf16(512, 45)), kn(make_host_bf16(128, 46)),
            rk_ref(std::vector<W>(128 * rw * h, test_poison::kBf16QuietNaN)), rg_ref(rk_ref.host);
        Buffer<float> bias(make_host_f32(128, 47));
        KpoolMlaPrepareInput i_ref{c.view(false, {512, w, h}), k.view(false, {128, w, h}),
                                   g.view(false, {128, w, h})};
        KpoolMlaPrepareParams p_ref{cn.view(false, {512}), {}, kn.view(false, {128}),
                                    bias.view(false, {128}), ape.view(false, {128, 4})};
        p_ref.index_hadamard = true;
        KpoolRawRecordWriteView r_ref{rk_ref.view(false, {128, rw, h}),
                                      rg_ref.view(false, {128, rw, h}),
                                      ragged ? Tensor{} : rec_off.view(false, {b})};
        KpoolMlaPrepareOutput o_empty{};
        reference_kpool_prepare_f64(a.ref(), i_ref, p_ref, before_ref.view(false), {},
                                    lat_ref.view(false), idx_ref.view(false), 0, r_ref, o_empty);

        // Extract reference (batched uses offset 0 records via separate dense copy or ragged directly)
        Buffer<int> accepted(std::vector<int>{5, 3}), base_pos(std::vector<int>{62, 125}),
            live(std::vector<int>{1, 1});
        // Build contiguous read view [128, t, b, 1] or ragged [128, n, 1] from record results
        std::vector<W> canonical_rk, canonical_rg, canonical_ext;
        for (unsigned r = 0; r < cp_size; ++r) {
            CAPTURE(r);
            CpTrackFixture lat_r(b, local_pages, 512, 1, fp, r, cp_size);
            CpTrackFixture idx_r(b, local_pages, 128, 4, fp, r, cp_size);
            State bef_r(b, 1, 13), aft_r(b, 1, 29);
            Buffer<W> rk_r(std::vector<W>(128 * rw * h, test_poison::kBf16QuietNaN)),
                rg_r(rk_r.host);
            KpoolMlaPrepareInput i_g{c.view(true, {512, w, h}), k.view(true, {128, w, h}),
                                     g.view(true, {128, w, h})};
            KpoolMlaPrepareParams p_g{cn.view(true, {512}), {}, kn.view(true, {128}),
                                      bias.view(true, {128}), ape.view(true, {128, 4})};
            p_g.index_hadamard = true;
            KpoolRawRecordWriteView r_g{rk_r.view(true, {128, rw, h}),
                                        rg_r.view(true, {128, rw, h}),
                                        ragged ? Tensor{} : rec_off.view(true, {b})};
            if (ragged)
                kpool_mla_prepare(i_g, p_g, a.packed(true), bef_r.view(true), {}, lat_r.view(true),
                                  idx_r.view(true), 0, r_g, o_empty, exec);
            else
                kpool_mla_prepare(i_g, p_g, a.positions(true), a.valid.view(true, {b}),
                                  a.rows.view(true, {b}), bef_r.view(true), {}, lat_r.view(true),
                                  idx_r.view(true), 0, r_g, o_empty, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            auto got_rk = rk_r.read(), got_rg = rg_r.read();
            rk_r.host = rk_ref.host;
            check_words(rk_r);
            CHECK(got_rg == rg_ref.host);
            CHECK(bef_r.data.read() == before_ref.data.host);
            lat_r.check_against_ref(lat_ref);
            idx_r.check_against_ref(idx_ref);
            if (r == 0) {
                canonical_rk = got_rk;
                canonical_rg = got_rg;
            } else {
                CHECK(got_rk == canonical_rk);
                CHECK(got_rg == canonical_rg);
            }

            // Run kpool_tail_extract on the recorded words
            if (ragged) {
                kpool_tail_extract(bef_r.view(true), rk_r.view(true, {128, n, 1}),
                                   rg_r.view(true, {128, n, 1}), a.packed(true), aft_r.view(true),
                                   exec);
            } else {
                auto slice_rec = [&](Buffer<W>& buf) {
                    return buf.view(true, {128, rw, b, 1}).slice(1, 1, t);
                };
                KpoolRawRecordReadView rd{slice_rec(rk_r), slice_rec(rg_r),
                                          base_pos.view(true, {b}), a.valid.view(true, {b})};
                kpool_tail_extract(bef_r.view(true), rd, accepted.view(true, {b}), aft_r.view(true),
                                   live.view(true, {b}), exec);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto got_ext = aft_r.data.read();
            if (r == 0) {
                canonical_ext = got_ext;
                // Check against CPU reference extract using GPU's exact recorded BF16 words
                rk_r.host = got_rk;
                rg_r.host = got_rg;
                if (ragged) {
                    auto rb_h = a.packed(false);
                    reference_kpool_extract(
                        before_ref.view(false),
                        {rk_r.view(false, {128, n, 1}), rg_r.view(false, {128, n, 1}), {}, {}}, {},
                        after_ref.view(false), {}, &rb_h);
                } else {
                    auto slice_h = [&](Buffer<W>& buf) {
                        return buf.view(false, {128, rw, b, 1}).slice(1, 1, t);
                    };
                    KpoolRawRecordReadView rd_h{slice_h(rk_r), slice_h(rg_r),
                                                base_pos.view(false, {b}),
                                                a.valid.view(false, {b})};
                    reference_kpool_extract(before_ref.view(false), rd_h, accepted.host,
                                            after_ref.view(false), live.host, nullptr);
                }
                CHECK(got_ext == after_ref.data.host);
            } else {
                CHECK(got_ext == canonical_ext);
            }
        }
    }
}

void run_cp_e2e_case(const DeviceContext& dev, Factor& key, Factor& val, unsigned cp_size, bool fp,
                     int b, int t, bool ragged, int context_len, bool index_share,
                     bool graph_capture) {
    INFO("cp_e2e: cp_size=", cp_size, " fp=", fp, " B=", b, " T=", t, " ragged=", ragged,
         " L=", context_len, " share=", index_share, " graph=", graph_capture);
    REQUIRE(context_len >= t);
    const auto exec   = dev.execution_view();
    const auto stream = cuda_stream_of(exec);
    const int sms     = dev.multiprocessor_count();

    Batch a(b, t, ragged);
    const int n = a.n, w = a.width, h = a.height;
    // Set sequence lengths: seq 0 has full context_len; if b > 1, seq 1 has a shorter length (or 65)
    std::vector<int> seq_ends(b, context_len);
    if (b >= 2) seq_ends[1] = std::min(context_len, std::max(t + 1, 65));
    for (int s = 0; s < b; ++s) {
        const int first = a.cu.host[s], last = a.cu.host[s + 1], len = last - first;
        const int start_p = seq_ends[s] - len;
        for (int m = first; m < last; ++m) a.pos.host[m] = start_p + (m - first);
    }
    a.pos.upload();
    a.valid.upload();

    const int max_end      = *std::max_element(seq_ends.begin(), seq_ends.end());
    const int global_pages = (max_end + 63) / 64;
    const int local_pages  = std::max(1, (global_pages + int(cp_size) - 1) / int(cp_size));

    CpTrackFixture lat_ref(b, global_pages, 512, 1, fp, 0, 1);
    CpTrackFixture idx_ref(b, global_pages, 128, 4, fp, 0, 1);
    std::vector<CpTrackFixture> lat_cp, idx_cp;
    for (unsigned r = 0; r < cp_size; ++r) {
        lat_cp.emplace_back(b, local_pages, 512, 1, fp, r, cp_size);
        idx_cp.emplace_back(b, local_pages, 128, 4, fp, r, cp_size);
    }

    // Populate prefix history [0, seq_ends[s] - len) identically into single-rank ref and owning CP rank!
    for (int s = 0; s < b; ++s) {
        const int row        = a.rows.host[s];
        const int len        = a.cu.host[s + 1] - a.cu.host[s];
        const int prefix_len = seq_ends[s] - len;
        for (int p = 0; p < prefix_len; ++p) {
            const int gp = p / 64, slot = p % 64;
            const unsigned owner = unsigned(gp) % cp_size;
            const int lp         = gp / int(cp_size);
            const std::uint64_t seed = std::uint64_t(s + 1) * 1000003ULL + p;
            fill_prefix_slot(lat_ref, row, gp, slot, seed);
            fill_prefix_slot(lat_cp[owner], row, lp, slot, seed);
        }
        const int prefix_pools = prefix_len / 4;
        for (int g = 0; g < prefix_pools; ++g) {
            const int gp = g / 16, slot = g % 16;
            const unsigned owner = unsigned(gp) % cp_size;
            const int lp         = gp / int(cp_size);
            const std::uint64_t seed = std::uint64_t(s + 1) * 2000003ULL + g;
            fill_prefix_slot(idx_ref, row, gp, slot, seed);
            fill_prefix_slot(idx_cp[owner], row, lp, slot, seed);
        }
    }
    for (unsigned r = 0; r < cp_size; ++r) {
        lat_cp[r].arena.upload();
        idx_cp[r].arena.upload();
    }

    // Prepare inputs for live frontier tokens
    State src_ref(b, 1, 17), dst_ref(b, 1, 19);
    std::vector<State> src_cp, dst_cp;
    for (unsigned r = 0; r < cp_size; ++r) {
        src_cp.emplace_back(b, 1, 17);
        dst_cp.emplace_back(b, 1, 19);
    }
    Buffer<W> c_raw(make_host_bf16(n * 512, 101)), k_raw(make_host_bf16(n * 128, 102)),
        g_raw(make_host_bf16(n * 128, 103)), w_raw(make_host_bf16(n * 32, 104)),
        ape(make_host_bf16(512, 105)), cn(make_host_bf16(512, 106)), kn(make_host_bf16(128, 107)),
        idx_q(make_host_bf16(std::size_t(n) * 32 * 128, 108, 0.5f)),
        mla_q(make_host_bf16(std::size_t(n) * 64 * 256, 109, 0.25f));
    Buffer<float> bias(make_host_f32(128, 110));

    // Reference prepare on single-rank host tracks
    Buffer<float> co_ref(n * 32);
    {
        KpoolMlaPrepareInput i_h{c_raw.view(false, {512, w, h}), k_raw.view(false, {128, w, h}),
                                 g_raw.view(false, {128, w, h}), {},
                                 w_raw.view(false, {32, w, h})};
        KpoolMlaPrepareParams p_h{cn.view(false, {512}), {}, kn.view(false, {128}),
                                  bias.view(false, {128}), ape.view(false, {128, 4})};
        p_h.index_hadamard = true;
        KpoolMlaPrepareOutput o_h{{}, co_ref.view(false, {32, w, h})};
        reference_kpool_prepare_f64(a.ref(), i_h, p_h, src_ref.view(false), dst_ref.view(false),
                                    lat_ref.view(false), idx_ref.view(false), 0, {}, o_h);
    }

    // Selection rows for index_share
    Buffer<int> sel_rows(n);
    for (int s = 0; s < b; ++s) {
        const int first = a.cu.host[s], last = a.cu.host[s + 1];
        for (int m = first; m < last; ++m)
            sel_rows.host[m] = first + ((m - first) / 2) * 2;
    }
    sel_rows.upload();

    const SparseBlockIndexerGeometry idx_geom{128, 32, 4, 512, true, fp};
    const KpoolMlaGeometry mla_geom{};
    KpoolMlaKvFormat mla_fmt{};
    mla_fmt.latent_quant = fp ? Q::Fp8Group128Ue8m0 : Q::None;
    const KpoolMlaFactors factors_g{key.view(true), val.view(true)};
    const std::size_t idx_ws_b =
        ragged ? sparse_block_indexer_ragged_workspace_capacity_bytes(idx_geom, 1, n, 1, b, sms)
               : sparse_block_indexer_workspace_capacity_bytes(idx_geom, b, 1, t, sms);
    const std::size_t mla_ws_b =
        ragged ? kpool_sparse_mla_ragged_workspace_capacity_bytes(
                     mla_geom, mla_fmt, factors_g.key_up.qtype, factors_g.value_up.qtype, n, n, b, b)
               : kpool_sparse_mla_workspace_capacity_bytes(mla_geom, mla_fmt, factors_g.key_up.qtype,
                                                           factors_g.value_up.qtype, b, t, t);
    CanaryDeviceBuffer idx_scratch(0, std::max<std::size_t>(idx_ws_b, 256));
    CanaryDeviceBuffer mla_scratch(0, std::max<std::size_t>(mla_ws_b, 256));
    WorkspaceArena idx_ws(idx_scratch.span()), mla_ws(mla_scratch.span());

    Buffer<std::uint64_t> gathered_keys(std::size_t(cp_size) * n * 512);
    std::vector<Buffer<float>> coeff_cp, lse_cp;
    std::vector<Buffer<int>> ids_cp, cnt_cp, end_cp;
    std::vector<Buffer<W>> out_cp;
    for (unsigned r = 0; r < cp_size; ++r) {
        coeff_cp.emplace_back(n * 32);
        ids_cp.emplace_back(n * 512);
        cnt_cp.emplace_back(n);
        end_cp.emplace_back(n);
        out_cp.emplace_back(std::size_t(n) * 64 * 256);
        lse_cp.emplace_back(n * 64);
    }

    Tensor gk_t = ragged ? gathered_keys.view(true, {512, n, int(cp_size)}, DType::U64)
                         : gathered_keys.view(true, {512, t, b, int(cp_size)}, DType::U64);

    auto run_pipeline = [&]() {
        // 1. kpool_mla_prepare + 2. sparse_block_indexer per CP rank
        for (unsigned r = 0; r < cp_size; ++r) {
            KpoolMlaPrepareInput i_g{c_raw.view(true, {512, w, h}), k_raw.view(true, {128, w, h}),
                                     g_raw.view(true, {128, w, h}), {},
                                     w_raw.view(true, {32, w, h})};
            KpoolMlaPrepareParams p_g{cn.view(true, {512}), {}, kn.view(true, {128}),
                                      bias.view(true, {128}), ape.view(true, {128, 4})};
            p_g.index_hadamard = true;
            KpoolMlaPrepareOutput o_g{{}, coeff_cp[r].view(true, {32, w, h})};
            if (ragged)
                kpool_mla_prepare(i_g, p_g, a.packed(true), src_cp[r].view(true),
                                  dst_cp[r].view(true), lat_cp[r].view(true), idx_cp[r].view(true),
                                  0, {}, o_g, exec);
            else
                kpool_mla_prepare(i_g, p_g, a.positions(true), a.valid.view(true, {b}),
                                  a.rows.view(true, {b}), src_cp[r].view(true),
                                  dst_cp[r].view(true), lat_cp[r].view(true), idx_cp[r].view(true),
                                  0, {}, o_g, exec);

            const std::size_t rank_off = std::size_t(r) * n * 512 * sizeof(std::uint64_t);
            MemorySpan rank_keys_span{
                reinterpret_cast<std::byte*>(gathered_keys.device.span().data) + rank_off,
                std::size_t(n) * 512 * sizeof(std::uint64_t), MemoryKind::Device, 0};
            SparseBlockSelection idx_sel{
                cp_size == 1U ? ids_cp[r].view(true, {512, w, h}) : Tensor{},
                cp_size == 1U ? cnt_cp[r].view(true, {w, h}) : Tensor{},
                end_cp[r].view(true, {w, h}),
                Tensor(rank_keys_span, DType::U64, {512, w, h})};
            if (ragged)
                sparse_block_indexer(idx_q.view(true, {128, 32, w, h}),
                                     coeff_cp[r].view(true, {32, w, h}), idx_cp[r].view(true), 0,
                                     a.packed(true), idx_geom, idx_ws, idx_sel, exec);
            else
                sparse_block_indexer(idx_q.view(true, {128, 32, w, h}),
                                     coeff_cp[r].view(true, {32, w, h}), idx_cp[r].view(true), 0,
                                     a.positions(true), a.valid.view(true, {b}),
                                     a.rows.view(true, {b}), idx_geom, idx_ws, idx_sel, exec);
        }
        // 3. sparse_block_topk_merge + 4. kpool_sparse_mla per CP rank
        for (unsigned r = 0; r < cp_size; ++r) {
            SparseBlockSelection mla_sel{ids_cp[r].view(true, {512, w, h}),
                                         cnt_cp[r].view(true, {w, h}),
                                         end_cp[r].view(true, {w, h})};
            sparse_block_topk_merge(gk_t, 16, r, cp_size, mla_sel, exec);
            Tensor out_t = out_cp[r].view(true, {256, 64, w, h});
            Tensor lse_t = lse_cp[r].view(true, {64, w, h});
            Tensor q_t   = mla_q.view(true, {256, 64, w, h});
            Tensor map_t = index_share ? sel_rows.view(true, {w, h}) : Tensor{};
            KpoolSparseMlaOptions opts{0.0F, &lse_t};
            if (ragged)
                kpool_sparse_mla(q_t, factors_g, lat_cp[r].view(true), 0, a.packed(true), mla_sel,
                                 map_t, mla_geom, mla_ws, out_t, exec, opts);
            else
                kpool_sparse_mla(q_t, factors_g, lat_cp[r].view(true), 0, a.positions(true),
                                 a.valid.view(true, {b}), a.rows.view(true, {b}), mla_sel, map_t,
                                 mla_geom, mla_ws, out_t, exec, opts);
        }
    };

    for (unsigned r = 0; r < cp_size; ++r) {
        test_poison::poison_bf16_qnan(out_cp[r].device.span(), stream);
        test_poison::poison_f32_qnan(lse_cp[r].device.span(), stream);
    }
    if (graph_capture) {
        capture_and_replay_graph(stream, run_pipeline);
    } else {
        run_pipeline();
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CHECK(idx_scratch.verify_guards());
    CHECK(mla_scratch.verify_guards());

    // Read back per-rank outputs & check invariants
    std::vector<std::vector<int>> got_ids(cp_size), got_cnt(cp_size), got_end(cp_size);
    std::vector<std::vector<W>> got_out(cp_size);
    std::vector<std::vector<float>> got_lse(cp_size);
    for (unsigned r = 0; r < cp_size; ++r) {
        CHECK(coeff_cp[r].read() == co_ref.host);
        got_ids[r] = ids_cp[r].read();
        got_cnt[r] = cnt_cp[r].read();
        got_end[r] = end_cp[r].read();
        got_out[r] = out_cp[r].read();
        got_lse[r] = lse_cp[r].read();
    }

    // Build global union selection across all CP ranks and verify ownership + empty-rank invariants
    Buffer<int> union_ids(n * 512), union_cnt(n), union_end(n);
    for (int m = 0; m < n; ++m) {
        const int expected_end = a.pos.host[m] + 1;
        union_end.host[m]      = expected_end;
        std::vector<int> all_ids;
        for (unsigned r = 0; r < cp_size; ++r) {
            REQUIRE(got_end[r][m] == expected_end);
            const int cnt = got_cnt[r][m];
            REQUIRE(cnt >= 0);
            REQUIRE(cnt <= 512);
            for (int i = 0; i < cnt; ++i) {
                const int gg = got_ids[r][m * 512 + i];
                CHECK((unsigned(gg) / 16U) % cp_size == r);
                all_ids.push_back(gg);
            }
        }
        std::sort(all_ids.begin(), all_ids.end());
        const int global_blocks = expected_end / 4;
        REQUIRE(int(all_ids.size()) == std::min(global_blocks, 512));
        if (global_blocks <= 512) {
            for (int i = 0; i < global_blocks; ++i) CHECK(all_ids[i] == i);
        } else {
            CHECK(std::adjacent_find(all_ids.begin(), all_ids.end()) == all_ids.end());
        }
        union_cnt.host[m] = int(all_ids.size());
        std::copy(all_ids.begin(), all_ids.end(), union_ids.host.begin() + m * 512);
    }

    // Check empty-rank invariant: any rank with local_count == 0 AND unowned tail must produce
    // lse == -INFINITY and exact BF16(+0.0) output for all 64 heads!
    for (int m = 0; m < n; ++m) {
        const int srow = index_share ? sel_rows.host[m] : m;
        const int end  = union_end.host[srow];
        const int rem  = end & 3;
        for (unsigned r = 0; r < cp_size; ++r) {
            const bool owns_tail =
                (rem > 0) && (((unsigned(end - 1) >> 6) % cp_size) == r);
            if (got_cnt[r][srow] == 0 && !owns_tail) {
                for (int head = 0; head < 64; ++head) {
                    const int j = m * 64 + head;
                    CHECK(std::isinf(got_lse[r][j]));
                    CHECK(got_lse[r][j] < 0.0F);
                    CHECK(std::all_of(got_out[r].begin() + j * 256,
                                      got_out[r].begin() + (j + 1) * 256,
                                      [](W v) { return v == 0; }));
                }
            }
        }
    }

    // Host FP64 LSE merge across CP ranks vs single-rank FP64 reference!
    std::vector<int> sample_cols = {0, n - 1};
    if (n > 2) sample_cols.push_back(n / 2);
    if (b > 1 && a.cu.host[1] < n) sample_cols.push_back(a.cu.host[1]);
    std::sort(sample_cols.begin(), sample_cols.end());
    sample_cols.erase(std::unique(sample_cols.begin(), sample_cols.end()), sample_cols.end());
    const std::array sample_heads{0, 15, 32, 63};

    std::vector<double> ref_out(std::size_t(n) * 64 * 256), ref_lse(n * 64);
    SparseBlockSelection union_sel{union_ids.view(false, {512, w, h}),
                                   union_cnt.view(false, {w, h}),
                                   union_end.view(false, {w, h})};
    reference_kpool_sparse_f64(
        a.ref(), mla_q.view(false, {256, 64, w, h}), {key.view(false), val.view(false)},
        lat_ref.view(false), 0, union_sel,
        index_share ? std::span<const int>(sel_rows.host) : std::span<const int>{}, mla_geom, 0.0,
        ref_out, ref_lse, sample_cols, sample_heads);

    for (int m : sample_cols) {
        for (int head : sample_heads) {
            INFO("query=", m, " head=", head);
            const int j = m * 64 + head;
            double max_lse = -std::numeric_limits<double>::infinity();
            for (unsigned r = 0; r < cp_size; ++r)
                max_lse = std::max(max_lse, double(got_lse[r][j]));
            if (std::isinf(ref_lse[j])) {
                CHECK(std::isinf(max_lse));
                CHECK(max_lse < 0.0);
                continue;
            }
            REQUIRE_FALSE(std::isinf(max_lse));
            double sum_w = 0.0;
            std::array<double, 256> merged{};
            for (unsigned r = 0; r < cp_size; ++r) {
                const double lr = double(got_lse[r][j]);
                if (std::isinf(lr)) continue;
                const double wr = std::exp(lr - max_lse);
                sum_w += wr;
                for (int d = 0; d < 256; ++d)
                    merged[d] += wr * bf16_bits_to_float(got_out[r][j * 256 + d]);
            }
            const double merged_lse = max_lse + std::log(sum_w);
            double err = 0.0, norm = 0.0;
            for (int d = 0; d < 256; ++d) {
                const double y     = merged[d] / sum_w;
                const double delta = y - ref_out[j * 256 + d];
                err += delta * delta;
                norm += ref_out[j * 256 + d] * ref_out[j * 256 + d];
            }
            CHECK(std::sqrt(err / (norm + 1e-20)) < (fp ? 0.045 : 0.012));
            CHECK(std::abs(merged_lse - ref_lse[j]) < (fp ? 0.025 : 0.003));
        }
    }
}

} // namespace

TEST_CASE("KPool MLA CP end-to-end pipeline") {
    DeviceContext dev(0);
    // 1. Prepare + Record + Extract CP cross-page invariants
    for (unsigned cp_size : {2U, 4U}) {
        for (bool fp : {false, true}) {
            for (bool ragged : {false, true}) {
                run_cp_prepare_extract_case(dev, cp_size, fp, ragged);
            }
        }
    }

    // 2. Full CP end-to-end pipeline (prepare -> indexer -> AllGather -> topk_merge -> sparse_mla -> LSE merge)
    Factor key(true, 31), val(false, 57);
    for (bool fp : {false, true}) {
        for (unsigned cp_size : {1U, 2U, 4U}) {
            // Regime 1: L=3 (tail only; ranks 1..cp-1 empty with unowned tail) & L=65 (cross-page 63->65!)
            run_cp_e2e_case(dev, key, val, cp_size, fp, 1, 1, false, 3, false, false);
            run_cp_e2e_case(dev, key, val, cp_size, fp, 1, 3, false, 65, false, cp_size == 4U);
            // Regime 2: L=2560 (no tail), L=2561 (tail), L=4096 (W=1, W=4 with index_share, Ragged)
            run_cp_e2e_case(dev, key, val, cp_size, fp, 1, 1, false, 2560, false, false);
            run_cp_e2e_case(dev, key, val, cp_size, fp, 1, 4, false, 2561, true, cp_size == 2U);
            run_cp_e2e_case(dev, key, val, cp_size, fp, 2, 4, true, 4096, true, false);
            // Regime 3: L=8195 (W=8 batched with 3-token tail) & L=32768 (W=1 decode multi-split + Graph)
            run_cp_e2e_case(dev, key, val, cp_size, fp, 2, 8, false, 8195, false, false);
            run_cp_e2e_case(dev, key, val, cp_size, fp, 1, 1, false, 32768, false, cp_size == 4U);
        }
    }

    // 3. CP Gather path (pool == 1 DSA, cp_size = 2, 4, BF16 & FP8) + inert rows
    for (bool fp : {false, true}) {
        for (unsigned cp_size : {2U, 4U}) {
            INFO("cp_dsa: cp_size=", cp_size, " fp=", fp);
            constexpr int b = 2, t = 4, n = b * t, L = 300;
            Batch a(b, t, false);
            a.valid.host[0] = t;
            a.valid.host[1] = 2; // last 2 columns inert!
            a.valid.upload();
            for (int s = 0; s < b; ++s) {
                const int end = s == 0 ? L : 65;
                for (int i = 0; i < t; ++i) a.pos.host[s * t + i] = end - t + i;
            }
            a.pos.upload();
            const int gpages = (L + 63) / 64;
            const int lpages = (gpages + int(cp_size) - 1) / int(cp_size);
            CpTrackFixture lat_ref(b, gpages, 512, 1, fp, 0, 1);
            std::vector<CpTrackFixture> lat_cp;
            for (unsigned r = 0; r < cp_size; ++r)
                lat_cp.emplace_back(b, lpages, 512, 1, fp, r, cp_size);
            for (int s = 0; s < b; ++s) {
                const int row = a.rows.host[s];
                for (int p = 0; p < L; ++p) {
                    const int gp = p / 64, slot = p % 64;
                    const std::uint64_t seed = std::uint64_t(s + 1) * 500009ULL + p;
                    fill_prefix_slot(lat_ref, row, gp, slot, seed);
                    fill_prefix_slot(lat_cp[unsigned(gp) % cp_size], row, gp / int(cp_size), slot,
                                     seed);
                }
            }
            for (unsigned r = 0; r < cp_size; ++r) lat_cp[r].arena.upload();

            Buffer<W> mla_q(make_host_bf16(std::size_t(n) * 64 * 256, 303, 0.25f));
            KpoolMlaGeometry dsa_g{};
            dsa_g.block_tokens = 1;
            KpoolMlaKvFormat dsa_fmt{};
            dsa_fmt.latent_quant = fp ? Q::Fp8Group128Ue8m0 : Q::None;
            const KpoolMlaFactors f_g{key.view(true), val.view(true)};
            CanaryDeviceBuffer ws_buf(0, kpool_sparse_mla_workspace_capacity_bytes(
                                             dsa_g, dsa_fmt, f_g.key_up.qtype, f_g.value_up.qtype,
                                             b, t, t));
            WorkspaceArena ws(ws_buf.span());
            const auto exec   = dev.execution_view();
            const auto stream = cuda_stream_of(exec);

            Buffer<int> u_ids(n * 512), u_cnt(n), u_end(n);
            std::vector<Buffer<int>> r_ids, r_cnt;
            std::vector<Buffer<W>> r_out;
            std::vector<Buffer<float>> r_lse;
            for (unsigned r = 0; r < cp_size; ++r) {
                r_ids.emplace_back(n * 512);
                r_cnt.emplace_back(n);
                r_out.emplace_back(std::size_t(n) * 64 * 256);
                r_lse.emplace_back(n * 64);
            }
            for (int m = 0; m < n; ++m) {
                const bool live = (m % t) < a.valid.host[m / t];
                const int end   = live ? a.pos.host[m] + 1 : 0;
                u_end.host[m]   = end;
                int u_n         = 0;
                for (int tok = 0; tok < end; tok += 3) {
                    const unsigned owner = (unsigned(tok) >> 6) % cp_size;
                    r_ids[owner].host[m * 512 + r_cnt[owner].host[m]++] = tok;
                    u_ids.host[m * 512 + u_n++]                         = tok;
                }
                u_cnt.host[m] = u_n;
            }
            u_end.upload();
            for (unsigned r = 0; r < cp_size; ++r) {
                r_ids[r].upload();
                r_cnt[r].upload();
                test_poison::poison_bf16_qnan(r_out[r].device.span(), stream);
                test_poison::poison_f32_qnan(r_lse[r].device.span(), stream);
                Tensor out_t = r_out[r].view(true, {256, 64, t, b});
                Tensor lse_t = r_lse[r].view(true, {64, t, b});
                SparseBlockSelection sel{r_ids[r].view(true, {512, t, b}),
                                         r_cnt[r].view(true, {t, b}), u_end.view(true, {t, b})};
                kpool_sparse_mla(mla_q.view(true, {256, 64, t, b}), f_g, lat_cp[r].view(true), 0,
                                 a.positions(true), a.valid.view(true, {b}),
                                 a.rows.view(true, {b}), sel, Tensor{}, dsa_g, ws, out_t, exec,
                                 KpoolSparseMlaOptions{0.0F, &lse_t});
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::vector<W>> got_out(cp_size);
            std::vector<std::vector<float>> got_lse(cp_size);
            for (unsigned r = 0; r < cp_size; ++r) {
                got_out[r] = r_out[r].read();
                got_lse[r] = r_lse[r].read();
            }
            std::vector<double> ref_out(std::size_t(n) * 64 * 256), ref_lse(n * 64);
            SparseBlockSelection u_sel{u_ids.view(false, {512, t, b}), u_cnt.view(false, {t, b}),
                                       u_end.view(false, {t, b})};
            const std::array cols{0, 3, 4, 6, 7};
            const std::array heads{0, 31, 63};
            reference_kpool_sparse_f64(a.ref(), mla_q.view(false, {256, 64, t, b}),
                                       {key.view(false), val.view(false)}, lat_ref.view(false), 0,
                                       u_sel, {}, dsa_g, 0.0, ref_out, ref_lse, cols, heads);
            for (int m : cols) {
                for (int head : heads) {
                    const int j = m * 64 + head;
                    if (std::isinf(ref_lse[j])) {
                        for (unsigned r = 0; r < cp_size; ++r) {
                            CHECK(std::isinf(got_lse[r][j]));
                            CHECK(got_lse[r][j] < 0.0F);
                            CHECK(std::all_of(got_out[r].begin() + j * 256,
                                              got_out[r].begin() + (j + 1) * 256,
                                              [](W v) { return v == 0; }));
                        }
                        continue;
                    }
                    double max_lse = -std::numeric_limits<double>::infinity();
                    for (unsigned r = 0; r < cp_size; ++r)
                        max_lse = std::max(max_lse, double(got_lse[r][j]));
                    double sum_w = 0.0;
                    std::array<double, 256> merged{};
                    for (unsigned r = 0; r < cp_size; ++r) {
                        const double lr = double(got_lse[r][j]);
                        if (std::isinf(lr)) continue;
                        const double wr = std::exp(lr - max_lse);
                        sum_w += wr;
                        for (int d = 0; d < 256; ++d)
                            merged[d] += wr * bf16_bits_to_float(got_out[r][j * 256 + d]);
                    }
                    double err = 0.0, norm = 0.0;
                    for (int d = 0; d < 256; ++d) {
                        const double delta = merged[d] / sum_w - ref_out[j * 256 + d];
                        err += delta * delta;
                        norm += ref_out[j * 256 + d] * ref_out[j * 256 + d];
                    }
                    CHECK(std::sqrt(err / (norm + 1e-20)) < (fp ? 0.045 : 0.012));
                    CHECK(std::abs(max_lse + std::log(sum_w) - ref_lse[j]) < (fp ? 0.025 : 0.003));
                }
            }
        }
    }
}

TEST_CASE("KPool MLA CP sanitizer paths") {
    DeviceContext dev(0);
    run_cp_prepare_extract_case(dev, 4, true, false);
    run_cp_prepare_extract_case(dev, 2, false, true);
    Factor key(true, 15), val(false, 283);
    // Cover BF16 + FP8+H128, Regime 1 (L=65 empty ranks + unowned tail), Regime 2 (L=2561),
    // Regime 3 (L=8195), Batched W=4 + index_share, Ragged, and CUDA Graph capture!
    run_cp_e2e_case(dev, key, val, 4, false, 1, 3, false, 65, false, true);
    run_cp_e2e_case(dev, key, val, 4, true, 1, 4, false, 2561, true, false);
    run_cp_e2e_case(dev, key, val, 2, false, 2, 4, true, 8195, true, false);
    run_cp_e2e_case(dev, key, val, 2, true, 1, 1, false, 8195, false, true);
}
