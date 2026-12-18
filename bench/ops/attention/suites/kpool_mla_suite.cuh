#pragma once
#include <bit>
#include <climits>
#include "../workload_builder.cuh"
#include "ninfer/ops/attention/kpool_mla.h"
#include "ninfer/ops/linear/linear_split.h"

#include <cuda_fp8.h>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ninfer::ops::bench_attn::kpool_bench {
struct Case {
    std::string op;
    int batch, width, length;
    std::string mode, form;
    std::string format = "all";
};

inline Case parse(const char* text) {
    char format[8] = "all";
    char op[24], mode[24], form[24], extra;
    int b, w, l;
    int consumed = 0;
    if (std::sscanf(text, "%23[^,],%d,%d,%d,%23[^,],%23[a-z-]%n", op, &b, &w, &l, mode, form,
                    &consumed) != 6 ||
        (text[consumed] && std::sscanf(text + consumed, ",%7[a-z0-9]%c", format, &extra) != 1) ||
        b < 1 || w < 1 || l < 0 || std::int64_t(b) * w > INT_MAX)
        throw std::invalid_argument("Expected --kpool-case=operation,B,T,L,mode,form[,format]");
    return {op, b, w, l, mode, form, format};
}

__device__ inline int sample(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return int(x % 1025) - 512;
}

static __global__ void initialize(void* base, std::size_t n, int dim, int stride, unsigned seed,
                                  float scale, bool fp8, unsigned char* scales, int group,
                                  float bias = 0) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += std::size_t(blockDim.x) * gridDim.x) {
        float v = sample(i + seed) * scale + bias;
        auto* p = static_cast<unsigned char*>(base) + (i / dim) * stride;
        if (fp8) {
            p[i % dim] = __nv_fp8_e4m3(v * 256).__x;
            if (i % group == 0) scales[(i / dim) * stride + (i % dim) / group] = 119;
        } else
            reinterpret_cast<__nv_bfloat16*>(p)[i % dim] = __float2bfloat16(v);
    }
}

// Phase i%4 at frontier 60+i%4. Keep unused old-tail slots canonical.
static __global__ void initialize_tail(__nv_bfloat16* words) {
    const int b = blockIdx.x, kind = threadIdx.y, d = threadIdx.x;
    for (int r = 0; r < b % 4; ++r) {
        words[b * 768 + kind * 384 + r * 128 + d] =
            __float2bfloat16(sample(d + 128 * r + 777 * b + 99 * kind) * (1.f / 512));
    }
}

struct Buffers {
    int device;
    cudaStream_t stream;
    std::vector<DeviceBuffer> storage;

    explicit Buffers(const DeviceContext& dev)
        : device(dev.device_id()), stream(cuda_stream_of(dev.compute_view())) {}

    MemorySpan alloc(std::size_t bytes) {
        storage.emplace_back(device, std::max<std::size_t>(256, bytes));
        return storage.back().span();
    }

    Tensor tensor(DType dt, std::initializer_list<int> shape) {
        return Tensor(alloc(Tensor::metadata(dt, shape).bytes()), dt, shape);
    }

    template <class T>
    Tensor upload(const std::vector<T>& host, std::initializer_list<int> shape) {
        auto t = tensor(sizeof(T) == 4 ? DType::I32 : DType::I64, shape);
        CUDA_CHECK(cudaMemcpyAsync(t.data, host.data(), host.size() * sizeof(T),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return t;
    }

    Tensor input(int dim, int n, unsigned seed, float scale, float bias = 0) {
        auto x = tensor(DType::BF16, {dim, n});
        initialize<<<1024, 256, 0, stream>>>(x.data, x.numel(), dim, dim * 2, seed, scale, false,
                                             nullptr, 0, bias);
        return x;
    }

    Weight weight(int n, int k, bool mx, unsigned seed, float scale = 1.f / 8192) {
        Weight w{};
        w.memory_kind = MemoryKind::Device;
        w.device_id   = device;
        w.qtype       = mx ? QType::MXFP8 : QType::BF16;
        w.layout      = mx ? QuantLayout::RowGroupScale : QuantLayout::Contiguous;
        w.n = w.shape[0] = w.padded_shape[0] = n;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim                               = 2;
        w.payload_bytes = std::size_t(n) * k * (mx ? 1 : 2) + (mx ? n * k / 32 : 0);
        auto* data      = reinterpret_cast<unsigned char*>(alloc(w.payload_bytes).data);
        w.payload = w.qdata = data;
        if (mx) {
            w.group = w.group_size = 32;
            w.scale_dtype          = DType::UE8M0;
            w.scales               = data + n * k;
        }
        initialize<<<1024, 256, 0, stream>>>(data, n * k, n * k, n * k * (mx ? 1 : 2), seed, scale,
                                             mx, data + n * k, 32);
        return w;
    }

    KpoolTailStateView state(int b, int l) {
        std::vector<std::int64_t> offsets(b);
        for (int i = 0; i < b; i++) offsets[i] = std::int64_t(i) * l * 1536;
        auto t    = upload(offsets, {b});
        auto data = alloc(std::size_t(l) * 1536 * b);
        CUDA_CHECK(cudaMemsetAsync(data.data, 0, data.bytes, stream));
        return {{data, t, t, std::size_t(l) * 1536, b},
                {0, 768, 768, DType::BF16, unsigned(l)},
                {std::size_t(l) * 768, 768, 768, DType::BF16, unsigned(l)},
                unsigned(l - 1)};
    }

    PagedKvTrackView track(bool fp, int d, int pool, int pages, const std::vector<int>& map,
                           int physical) {
        const int data = 64 / pool * d * (fp ? 1 : 2);
        // One native page, including the companion index plane on sparse reads.
        const int stride = data + (fp ? 256 : 0) + (d == 512 ? (fp ? 2304 : 4096) : 0);
        std::vector<int> offsets(map.size());
        for (std::size_t i = 0; i < map.size(); ++i)
            offsets[i] = map[i] < 0 ? -1 : int(std::int64_t(map[i]) * stride / 256);
        PagedKvTrackView t{};
        t.arena_base        = alloc(std::size_t(physical) * stride);
        t.page_table        = upload(offsets, {pages, int(map.size() / pages)});
        t.max_pages_per_seq = pages;
        t.record_bytes      = stride;
        t.num_planes        = fp ? 2 : 1;
        t.planes[0]         = {0,
                               0,
                       fp ? DType::FP8_E4M3FN : DType::BF16,
                       fp ? context::KvQuantFormat::Fp8Group128Ue8m0 : context::KvQuantFormat::None,
                               unsigned(d),
                               1,
                               unsigned(pool)};
        if (fp)
            t.planes[1] = {
                std::size_t(data), 0, DType::U8,     context::KvQuantFormat::Fp8Group128Ue8m0,
                unsigned(d / 128), 1, unsigned(pool)};
        return t;
    }
};

struct Run {
    DeviceContext& dev;
    const bench::HardwareRoofline& hw;
    const BenchConfig& cfg;
    const bench::L2FlushContext& flush;
    std::vector<BenchRecord>& records;

    template <class LaunchFn, class RestoreFn = bench::NoopRestore>
    void time(const Case& c, bool fp, bench::WorkloadModel work, std::size_t scratch,
              LaunchFn launch, RestoreFn restore = {}, int queries = 0) {
        // Limit sampling on wide sparse windows while keeping every sample cold.
        auto m = make_attn_measure_cfg(cfg, true, 1);
        if (queries >= 256) m.repeat = std::min(5, m.repeat);
        auto runner      = bench::CapturedGraphRunner::capture(dev, m, launch);
        const auto ts    = runner.run_samples(flush, restore);
        const auto check = bench::evaluate_roofline_check(hw, ts, work, m.cache);
        const auto key   = c.op + "-" + c.mode + "-" + c.form + "-B" + std::to_string(c.batch) +
                         "-L" + std::to_string(c.length);
        const double read_pct =
            hw.live_read_gbs > 0 ? work.read_bytes / (ts.median_us * 10 * hw.live_read_gbs) : 0;
        auto rec = evaluate_roofline(hw, "kpool_mla", key, key + "-T" + std::to_string(c.width),
                                     fp ? "fp8" : "bf16", c.width, c.batch, c.width, c.length, true,
                                     true, ts, work.flops, work.total_bytes(), work.peak_tflops);
        // The attention table uses total IO. Audit the compulsory reads and
        // writes separately so a write fitting in L2 isn't billed as a DRAM read.
        rec.flag_over_live_bw = check.flag_over_live_bw || read_pct > 100;
        rec.note              = "read=" + std::to_string(size_t(work.read_bytes)) +
                   " write=" + std::to_string(size_t(work.write_bytes)) +
                   " workspace=" + std::to_string(scratch) +
                   " calls=1 repeat=" + std::to_string(m.repeat);
        if (rec.flag_over_live_bw) rec.note += " [CHECK:OVER_LIVE_BW]";
        print_record(rec);
        records.push_back(rec);
        std::printf(
            "KPOOL,%s,%d,%d,%d,%s,%s,%s,%.5f,%.5f,%.5f,%zu,%d,%zu,%.0f,%.0f,%.4f,%.4f,%.4f\n",
            c.op.c_str(), c.batch, c.width, c.length, c.mode.c_str(), c.form.c_str(),
            fp ? "fp8" : "bf16", ts.median_us, ts.min_us, ts.p95_us, scratch, m.repeat,
            runner.kernel_node_count(), work.read_bytes, work.write_bytes, read_pct, rec.pct_comp,
            check.profile_roof_pct);
        std::fflush(stdout);
    }

    void tail(const Case& c) {
        const int b = c.batch, t = c.width, l = c.length;
        const bool alias  = c.form == "alias" || c.form == "ragged-alias";
        const bool ragged = c.form == "ragged-alias" || c.form == "ragged-disjoint";
        if (l < 1 || (!alias && !ragged && c.form != "disjoint") ||
            (c.mode != "all" && c.mode != "one" && c.mode != "mixed" &&
             (ragged || c.mode != "zero")))
            throw std::invalid_argument("Invalid tail layers, acceptance or state layout");
        Buffers buf(dev);
        auto before = buf.state(b, l), after = alias ? before : buf.state(b, l);
        const auto state   = before.state.arena_base;
        const auto initial = buf.input(768, b * l, 105, 1.f / 512);
        auto reset         = [&] {
            CUDA_CHECK(cudaMemcpyAsync(state.data, initial.data, state.bytes,
                                               cudaMemcpyDeviceToDevice, buf.stream));
        };
        reset();
        auto restore = [&] {
            if (alias) reset();
        };
        std::vector<int> counts(b), cu(b + 1), pos;
        bench::WorkloadModel work{};
        for (int i = 0; i < b; ++i) {
            const int n = c.mode == "all"    ? t
                          : c.mode == "one"  ? 1
                          : c.mode == "zero" ? 0
                                             : std::max(1, t - i % 4);
            counts[i]   = n;
            cu[i + 1]   = cu[i] + n;
            for (int j = 0; j < n; ++j) pos.push_back(3 + j);
            if (n > 0) {
                work.read_bytes += 512. * l * ((3 + n) % 4);
                work.write_bytes += 1536. * l;
            }
        }
        const auto exec = dev.compute_view();
        if (ragged) {
            const int n = cu.back();
            auto words  = [&](int seed) {
                return buf.input(128, n * l, seed, 1.f / 512).view({128, n, l});
            };
            auto keys = words(514), gates = words(150);
            RaggedBatchView packed{buf.upload(cu, {b + 1}),
                                   {},
                                   buf.upload(pos, {n}),
                                   b,
                                   n,
                                   *std::max_element(counts.begin(), counts.end())};
            time(
                c, false, work, 0,
                [&] { kpool_tail_extract(before, keys, gates, packed, after, exec); }, restore);
        } else {
            auto words = [&](int seed) {
                return buf.input(128, b * t * l, seed, 1.f / 512).view({128, t, b, l});
            };
            KpoolRawRecordReadView r{words(514), words(150),
                                     buf.upload(std::vector<int>(b, 3), {b}),
                                     buf.upload(std::vector<int>(b, t), {b})};
            auto accepted = buf.upload(counts, {b});
            time(
                c, false, work, 0,
                [&] { kpool_tail_extract(before, r, accepted, after, {}, exec); }, restore);
        }
    }

    void prepare(const Case& c, bool fp) {
        const int b = c.batch, t = c.width, n = b * t, pages = (63 + t + 63) / 64;
        const bool record = c.form == "record", full = c.mode == "full",
                   query = c.mode != "history";
        if (c.length != 0 || (!record && c.form != "update") ||
            (!full && query && c.mode != "query-history"))
            throw std::invalid_argument("invalid prepare mode or form");
        Buffers buf(dev);
        std::vector<int> lengths(b, t), positions(n), table(b), map(b * pages);
        std::iota(map.begin(), map.end(), 0);
        int tail_reads = 0, complete = 0;
        for (int i = 0; i < b; i++) {
            table[i]         = b - 1 - i;
            const int f      = 60 + i % 4;
            const int groups = (f + t) / 4 - f / 4;
            if (groups || !record) tail_reads += (f % 4) * 512;
            complete += groups;
            for (int j = 0; j < t; j++) positions[i * t + j] = f + j;
        }
        const auto p = buf.upload(positions, {t, b}), valid = buf.upload(lengths, {b}),
                   rows   = buf.upload(table, {b});
        const auto before = buf.state(b, 1), after = buf.state(b, 1);
        if (b > 1)
            initialize_tail<<<b, dim3(128, 2), 0, buf.stream>>>(
                reinterpret_cast<__nv_bfloat16*>(before.state.arena_base.data));
        const auto latent = buf.track(fp, 512, 1, pages, map, map.size()),
                   index  = buf.track(fp, 128, 4, pages, map, map.size());
        std::vector<int> segments;
        std::vector<SplitOutputSlice> outputs;
        auto projected = [&](int d) {
            auto x = buf.tensor(DType::BF16, {d, n});
            segments.push_back(d);
            outputs.push_back({x, 0, d});
            return x.view({d, t, b});
        };
        KpoolMlaPrepareInput i{projected(512), projected(128), projected(128)};
        if (query) i.query_raw = projected(1536);
        if (full) i.head_coeff_raw = projected(32);
        const int m = std::accumulate(segments.begin(), segments.end(), 0);
        auto weight = buf.weight(m, 4096, false, 171, 1.f / 16384);
        auto x      = buf.input(4096, n, 331, 1.f / 256);
        KpoolMlaPrepareOutput o{i.query_raw, full ? buf.tensor(DType::FP32, {32, t, b}) : Tensor{}};
        auto param = [&](int d) { return buf.input(d, 1, 42, 1.f / 2048, 1.f); };
        KpoolMlaPrepareParams params{param(512), query ? param(1536) : Tensor{}, param(128),
                                     buf.input(128, 1, 111, 1.f / 2048),
                                     buf.input(512, 1, 811, 1.f / 256).view({128, 4})};
        KpoolRawRecordWriteView records_view{};
        if (record) {
            std::vector<int> offsets(b);
            for (int row = 0; row < b; ++row) offsets[row] = 3 + row % 3;
            records_view = {buf.tensor(DType::BF16, {128, t + 8, b}),
                            buf.tensor(DType::BF16, {128, t + 8, b}), buf.upload(offsets, {b})};
        }
        const auto cap = linear_split_workspace_capacity_bytes(
            weight.qtype, weight.layout, segments, 4096, ActivationPolicy::A16Only, n, n);
        WorkspaceArena ws(buf.alloc(cap));
        const auto exec = dev.compute_view();
        auto split = [&] { linear_split(x, weight, outputs, ActivationPolicy::A16Only, ws, exec); };
        auto post  = [&] {
            kpool_mla_prepare(i, params, p, valid, rows, before, after, latent, index, 0,
                               records_view, o, exec);
        };

        // Count payload once per call. Projected slices are internal to the
        // chain and charged explicitly only at standalone operator boundaries.
        const double proj   = weight.payload_bytes + 8192. * n;
        const double raw    = 2. * m * n;
        const double norms  = 2. * (768 + (complete ? 512 : 0) + (query ? 1536 : 0)) + tail_reads;
        const double writes = n * ((fp ? 516. : 1024.) + (record ? 512. : 0.) +
                                   (query ? 3072. : 0.) + (full ? 128. : 0.)) +
                              complete * (fp ? 129. : 256.) + (record ? 0. : 1536. * b);
        const double flops = 2. * 4096 * m * n;
        // Keep the same physical operands for all parts of the breakdown.
        // Each graph is primed and captured independently and evicted per call.
        Case part = c;
        for (const char* op : {"prepare", "ordered", "split", "post"}) {
            if (c.op != "breakdown" && c.op != op) continue;
            part.op              = op;
            params.pdl_dependent = part.op == "prepare";
            if (part.op == "post") {
                split();
                // Keep projected inputs immutable across replays.
                if (query) o.query_lowrank = buf.tensor(DType::BF16, {1536, t, b});
                time(part, fp, {norms + raw, writes}, 0, post);
            } else if (part.op == "split") {
                time(part, fp, {proj, raw, flops, hw.bf16_f32_tflops}, cap, split);
            } else {
                time(part, fp, {proj + norms, writes, flops, hw.bf16_f32_tflops}, cap, [&] {
                    split();
                    post();
                });
            }
        }
    }

    void sparse(const Case& c, bool fp) {
        const int b = c.batch, t = c.width, l = c.length, pages = (l + 63) / 64;
        const bool mx = c.mode == "mxfp8", ragged = c.form == "ragged", skew = c.form == "skew";
        if ((!mx && c.mode != "bf16") || (!ragged && !skew && c.form != "dense") || l < t)
            throw std::invalid_argument("invalid sparse mode, form or T > exclusive end");
        KpoolMlaGeometry geometry{};
        if (c.op == "dsa") geometry.block_tokens = 1;
        const int pool = geometry.block_tokens;
        Buffers buf(dev);
        std::vector<int> cu(b + 1), valid(b), table(b);
        for (int i = 0; i < b; ++i) {
            table[i]  = b - 1 - i;
            valid[i]  = ragged ? std::max(1, t - i % 4) : t;
            cu[i + 1] = cu[i] + valid[i];
        }
        const int n = cu.back(), w = ragged ? n : t, h = ragged ? 1 : b;
        std::vector<int> pos(n), ids(std::size_t(n) * 512), end(n), count(n), rows(n),
            map(b * pages, -1);
        std::vector<std::uint64_t> seen(b * pages);
        std::uint64_t visits = 0, unique = 0;
        int physical = 0;
        for (int i = 0; i < b; i++) {
            const int e = skew && i ? std::min(l, std::max(64, valid[i])) : l;
            auto mark   = [&](int p, int len) {
                const int idx   = i * pages + p / 64;
                const auto bits = ((1ULL << len) - 1) << (p % 64);
                unique += std::popcount(bits & ~seen[idx]);
                seen[idx] |= bits;
            };
            for (int j = 0; j < valid[i]; ++j) {
                int m = cu[i] + j, r = cu[i + 1] - 1 - j;
                rows[m]    = r;
                pos[m]     = e - valid[i] + j;
                end[r]     = pos[m] + 1;
                int blocks = end[r] / pool, stride = 503;
                while (blocks && std::gcd(blocks, stride) != 1) stride += 2;
                count[r] = std::min(512, blocks);
                for (int k = 0; k < count[r]; ++k) {
                    const int id = (std::int64_t(k) * stride + j + 17 * i) % blocks;
                    ids[std::size_t(r) * 512 + k] = id;
                    mark(id * pool, pool);
                }
                if (end[r] % pool) mark(blocks * pool, end[r] % pool);
                visits += count[r] * pool + end[r] % pool;
            }
        }
        for (auto x : seen) physical += x != 0;
        int multiplier = 17;
        while (std::gcd(multiplier, physical) != 1) multiplier += 2;
        int ordinal = 0;
        for (int i = 0; i < b; i++)
            for (int j = 0; j < pages; ++j)
                if (seen[i * pages + j])
                    map[table[i] * pages + j] =
                        (std::int64_t(ordinal++) * multiplier + physical / 2) % physical;
        auto tr = buf.track(fp, 512, 1, pages, map, physical);
        initialize<<<4096, 256, 0, buf.stream>>>(
            tr.arena_base.data, std::size_t(physical) * 64 * 512, 64 * 512, tr.record_bytes, 3351,
            1.f / 512, fp, reinterpret_cast<unsigned char*>(tr.arena_base.data) + 64 * 512, 128);
        auto q   = buf.input(64 * 256, n, 719, 1.f / 512).view({256, 64, w, h});
        auto out = buf.tensor(DType::BF16, {256, 64, w, h});
        auto p = buf.upload(pos, {w, h}), v = buf.upload(valid, {b}), r = buf.upload(table, {b}),
             sr = buf.upload(rows, {w, h});
        SparseBlockSelection sel{buf.upload(ids, {512, w, h}), buf.upload(count, {w, h}),
                                 buf.upload(end, {w, h})};
        KpoolMlaFactors f{buf.weight(64 * 256, 512, mx, 1157), buf.weight(64 * 256, 512, mx, 7759)};
        KpoolMlaKvFormat fmt{};
        fmt.latent_quant = tr.planes[0].quant;
        const auto type  = f.key_up.qtype;
        auto cap =
            ragged ? kpool_sparse_mla_ragged_workspace_capacity_bytes(geometry, fmt, type, type, n,
                                                                      n, b, b)
                   : kpool_sparse_mla_workspace_capacity_bytes(geometry, fmt, type, type, b, t, t);
        WorkspaceArena ws(buf.alloc(cap));
        const auto exec = dev.compute_view();
        const RaggedBatchView packed{buf.upload(cu, {b + 1}), r, p, b, n, t};

        // Count the union of addressed latent tokens, not per-query visits.
        // Both factor formats run BF16 MMA after any on-chip dequantization.
        const double reads = f.key_up.payload_bytes + f.value_up.payload_bytes + n * 32768. +
                             unique * (fp ? 516. : 1024.);
        const double factors = 4. * 64 * 256 * 512 * n, qk = 2. * 64 * 512 * visits;
        const double bf = hw.bf16_f32_tflops, score = fp ? hw.fp8_f32_tflops : bf;
        const double peak = (factors + 2 * qk) / ((factors + qk) / bf + qk / score);
        time(
            c, fp, {reads, n * 32768., factors + 2 * qk, peak}, cap,
            [&] {
                if (ragged)
                    kpool_sparse_mla(q, f, tr, 0, packed, sel, sr, geometry, ws, out, exec);
                else
                    kpool_sparse_mla(q, f, tr, 0, p, v, r, sel, sr, geometry, ws, out, exec);
            },
            bench::NoopRestore{}, n);
    }

    void run(const Case& c) {
        if (c.format != "all" && cfg.format != "all" && cfg.format != c.format)
            throw std::invalid_argument("KPool case format conflicts with --format");
        if (c.op == "tail") {
            tail(c);
            return;
        }
        if (c.format != "all" && c.format != "bf16" && c.format != "fp8")
            throw std::invalid_argument("KPool format must be bf16 or fp8");
        for (bool fp : {false, true}) {
            const char* fmt = fp ? "fp8" : "bf16";
            if ((cfg.format != "all" && cfg.format != fmt) ||
                (c.format != "all" && c.format != fmt))
                continue;
            if (c.op == "sparse" || c.op == "dsa")
                sparse(c, fp);
            else if (c.op == "prepare" || c.op == "post" || c.op == "split" || c.op == "ordered" ||
                     c.op == "breakdown")
                prepare(c, fp);
            else
                throw std::invalid_argument("Unknown KPool operation");
        }
    }
};

inline void suite(Run run, const std::vector<Case>& cases) {
    const auto m = make_attn_measure_cfg(run.cfg, true, 1);
    if (m.cache != bench::CacheProtocol::ColdPerCall || m.timing != bench::TimingMode::GraphBody ||
        run.cfg.graph == "0" || run.flush.bytes() < (256ULL << 20) || m.repeat <= 0 ||
        (run.cfg.format != "all" && run.cfg.format != "bf16" && run.cfg.format != "fp8"))
        throw std::invalid_argument(
            "KPool requires cold graph body timing, >=256 MiB eviction and all|bf16|fp8");
    if (!cases.empty()) {
        for (const auto& c : cases) run.run(c);
        return;
    }
    const bool full = run.cfg.profile == "full";
    int row         = 0;
    for (int b : {1, 4, 16, 64})
        for (int l : {1, 20, 60}) {
            int k = 0;
            for (int t : {1, 4, 8, 16}) {
                const char* forms[] = {"disjoint", "alias", "ragged-disjoint", "ragged-alias"};
                const int layout    = (row + k++) % 4;
                const char* mode    = t == 4 ? (layout ? "one" : "zero") : t == 8 ? "mixed" : "all";
                if (full || b == 4) run.run({"tail", b, t, l, mode, forms[layout]});
            }
            ++row;
        }
    for (auto mode : {"full", "query-history", "history"})
        for (auto form : {"update", "record"}) {
            for (int t = 1; t <= (full ? 4096 : 8); t *= 2)
                run.run({"breakdown", 1, t, 0, mode, form});
            if (full) {
                for (int b = 2; b <= 64; b *= 2) run.run({"breakdown", b, 1, 0, mode, form});
                run.run({"breakdown", 4, 128, 0, mode, form});
                run.run({"breakdown", 64, 8, 0, mode, form});
            }
        }
    for (auto mode : {"bf16", "mxfp8"})
        for (auto form : {"dense", "ragged"}) {
            run.run({"dsa", 1, 1, 8192, mode, form});
            if (full)
                for (int l : {64, 2047, 2049, 2050, 2051}) run.run({"sparse", 1, 1, l, mode, form});
            for (int b = 1; b <= (full ? 64 : 1); b *= 2)
                for (int t : {1, 2, 4, 8})
                    for (int l : {2048, 8192, 32768, 131072, 262144, 1048576})
                        if (full || l == 8192) run.run({"sparse", b, t, l, mode, form});
            if (full)
                for (int b : {1, 2, 4})
                    for (int t = 16; b * t <= 4096; t *= 2)
                        for (int l : {8192, 32768, 131072, 1048576})
                            run.run({"sparse", b, t, l, mode, form});
        }
}
} // namespace ninfer::ops::bench_attn::kpool_bench
