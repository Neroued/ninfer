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

    void fill() {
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
                    data[64 * d / pool + j] = 118 + (j % 3);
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
                 bool fp, bool ragged, bool frozen, bool replay, int context_end = 65536) {
    INFO("B=", b, ", T=", t, ", pool=", pool, ", FP8=", fp, ", MX=", key.mx, ", ragged=", ragged,
         ", reuse=", frozen);
    Batch a(b, t, ragged);
    const int n = a.n, w = a.width, h = a.height;
    KpoolMlaGeometry g{};
    g.block_tokens = pool;
    KpoolMlaKvFormat fmt{};
    fmt.latent_quant = fp ? Q::Fp8Group128Ue8m0 : Q::None;
    TrackFixture track(b, replay ? 4096 : (context_end + 63) / 64, 512, 1, fp, 73);
    track.fill();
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
