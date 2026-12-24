#include "cuda_bridge.h"
#include "ninfer/ops/attention/csa2.h"
#include "suites/context_suite.cuh"
#include "suites/decode_suite.cuh"
#include "suites/prefill_suite.cuh"
#include "suites/ragged_suite.cuh"
#include "suites/swa_suite.cuh"
#include "suites/verify_suite.cuh"
#include "suites/vision_suite.cuh"
#include "suites/qsa_suite.cuh"
#include "suites/indexer_suite.cuh"
#include "suites/kpool_mla_suite.cuh"
#include "suites/csa2_attn_suite.cuh"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops::bench_attn;

namespace {

namespace csa2_comp_idx_bench {
using namespace ninfer::ops;

struct Workload {
    DeviceContext& dev;
    bench::HardwareRoofline hw;
    const BenchConfig& cfg;
    const bench::L2FlushContext& flush;
    std::vector<BenchRecord>& records;
    bool native;
    std::vector<DeviceBuffer> storage;

    MemorySpan alloc(size_t bytes) { return storage.emplace_back(dev.device_id(), bytes).span(); }

    Tensor make(DType type, std::initializer_list<int> dims) {
        return Tensor(alloc(Tensor::metadata(type, dims).bytes()), type, dims);
    }

    template <class T>
    Tensor upload(DType type, std::initializer_list<int> dims, const std::vector<T>& v) {
        auto t = make(type, dims);
        CUDA_CHECK(cudaMemcpy(t.data, v.data(), t.bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        return t;
    }

    Tensor ints(const std::vector<int>& v) { return upload(DType::I32, {int(v.size())}, v); }

    Csa2KvFormat format() const {
        return native ? Csa2KvFormat::native_fp4_fp8() : Csa2KvFormat::fp8_g128_unified();
    }

    Csa2CompressedTrackBinding track(int ratio, int cp, int b, int len) {
        Csa2CompressedTrackBinding binding{};
        binding.plane_base   = ratio == 2 ? 0 : 4;
        auto& tr             = binding.track;
        tr.cp_size           = cp;
        tr.block_tokens      = 32;
        tr.num_planes        = 8;
        tr.max_pages_per_seq = (len + 32 * cp - 1) / (32 * cp);
        size_t offset        = 0;
        for (int i = 0; i < 8; i++) {
            bool idx = i % 4 >= 2, scale = i % 2;
            unsigned r = i < 4 ? 2 : 1, layers = i < 4 ? 3 : 1, dim = idx ? 128 : 512;
            unsigned extent = scale ? dim / (native ? (idx ? 32 : 16) : 128) : dim;
            unsigned stride = (extent * (32 / r) / (native && !scale ? 2 : 1) + 255) & ~255u;
            auto type       = scale    ? (native && !idx ? DType::FP8_E4M3FN : DType::UE8M0)
                              : native ? DType::FP4_E2M1
                                       : DType::FP8_E4M3FN;
            tr.planes[i]    = {
                offset, stride, type, idx ? format().index_k_quant : format().compressed_kv_quant,
                extent, 1,      r,    layers};
            offset += stride * layers;
        }
        int pages       = tr.max_pages_per_seq * b;
        tr.record_bytes = offset;
        tr.arena_base   = alloc(offset * pages);
        std::vector<int> pt(pages);
        int mul = 17;
        while (std::gcd(mul, pages) > 1) mul += 2;
        for (int i = 0; i < pages; i++) pt[i] = (i * mul % pages) * (offset / 256);
        tr.page_table = upload(DType::I32, {int(tr.max_pages_per_seq), b}, pt);
        return binding;
    }

    RopeSpec rope(int d) {
        RopeSpec spec{};
        spec.layout        = RopeLayout::Interleaved;
        spec.rotary_dim    = 64;
        spec.rotary_offset = d - 64;
        spec.theta         = 160000;
        return spec;
    }

    template <class Call>
    void time(std::string op, int b, int t, int l, int cp, double reads, double writes,
              double flops, Call invoke) {
        auto m = make_attn_measure_cfg(cfg, true, 1, 200);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(dev.execution_view())));
        auto ts               = bench::measure_op(dev, m, flush, invoke);
        auto profile          = hw;
        profile.dram_spec_gbs = hw.sustained_read_gbs;
        bench::WorkloadModel work{reads, writes, flops,
                                  native ? hw.nvfp4_f32_tflops : hw.fp8_f32_tflops};
        const auto check = bench::evaluate_roofline_check(hw, ts, work, m.cache);
        // Only writes exceeding write-back L2 capacity are compulsory DRAM
        // traffic during the measured graph. Keep logical IO separate.
        double mandatory = reads + std::max(0., writes - double(hw.l2_bytes));
        std::string series =
            op + "-cp" + std::to_string(cp) + "-b" + std::to_string(b) + "-t" + std::to_string(t);
        auto r =
            evaluate_roofline(profile, "csa2_comp_idx", series, series + "-l" + std::to_string(l),
                              op.starts_with("merge") ? "u64"
                              : native                ? "fp4"
                                                      : "fp8",
                              l, b, t, l, true, true, ts, flops, mandatory, work.peak_tflops);
        r.flag_over_live_bw = check.flag_over_live_bw;
        r.note              = "live=" + std::to_string(l ? std::min(t, l) : t) +
                 " logical_GBs=" + std::to_string(check.eff_bw_gbs) +
                 " read=" + std::to_string(size_t(reads)) +
                 " write=" + std::to_string(size_t(writes));
        print_record(r);
        records.push_back(r);
        std::printf("CSA2,%s,%s,%d,%d,%d,%d,%.0f,%.0f,%.0f,%.0f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    op.c_str(), r.format.c_str(), b, t, l, cp, reads, writes, mandatory, flops,
                    ts.median_us, ts.min_us, ts.p95_us, r.eff_bw_gbs, check.eff_bw_gbs);
        std::fflush(stdout);
    }

    void index(indexer_bench::Case shape, int cp, int mode);
    void prepare(int t, int ratio);

    void merge(int n, int k) {
        storage.clear();
        auto e     = dev.execution_view();
        bool block = k == 2048;
        std::vector<std::uint64_t> keys(2 * n * k);
        // Two descending streams with interleaved winners. IDs follow CP
        // ownership while the coprime permutation decorrelates ID and score.
        for (int r = 0; r < 2; r++)
            for (int q = 0; q < n; q++)
                for (int i = 0; i < k; i++) {
                    int span = block ? 4 : 32, x = (i * 127 + q * 223) % k;
                    int id = (x / span * 2 + r) * span + x % span;
                    keys[(r * n + q) * k + i] =
                        pack_candidate_order_key(float(k - i) + r * 0.25f, id);
                }
        auto in  = upload(DType::U64, {k, n, 2}, keys);
        auto ids = make(DType::I32, {k, n}), counts = make(DType::I32, {n});
        Csa2CandidateBlockSelection cand{ids, counts, {}};
        Csa2IndexerSelection slots{ids, counts, {}};
        time(block ? "merge-block" : "merge-slot", 1, n, 0, 2, 16. * k * n, 4. * (k + 1) * n, 0,
             [&] {
                 if (block)
                     csa2_candidate_block_merge(in, cand, e);
                 else
                     csa2_index_topk_merge(in, 32, 0, 2, slots, e);
             });
    }
};

static __global__ void features(__nv_bfloat16* raw, int n, int* pos, int* row, int length,
                                int ratio) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) raw[i] = __float2bfloat16(indexer_bench::sample(i + 619));
    if (pos && i < n / 128) {
        pos[i] = i % length * ratio;
        row[i] = i / length;
    }
}

void Workload::index(indexer_bench::Case shape, int cp, int mode) {
    storage.clear();
    if (shape.capacity < 2)
        throw std::invalid_argument("csa2 expects at least two context positions");
    int b = shape.batch, t = shape.tokens, l = shape.capacity, n = b * t, live = std::min(l, t);
    int ratio = mode == 2 ? 2 : 1, slots = l / ratio, per_page = 32 / ratio;
    auto e      = dev.execution_view();
    auto stream = cuda_stream_of(e);
    auto tr     = track(ratio, cp, b, l);
    auto raw = make(DType::BF16, {128, slots * b}), pos = make(DType::I32, {slots * b}),
         rows = make(DType::I32, {slots * b});
    features<<<(slots * b + 1) / 2, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(raw.data),
                                                      128 * slots * b, static_cast<int*>(pos.data),
                                                      static_cast<int*>(rows.data), slots, ratio);
    auto norm = upload(DType::FP32, {128}, std::vector<float>(128, 1));
    csa2_index_key_prepare(raw, norm, 1e-20f, rope(128), pos, rows, {}, ratio, false, tr, format(),
                           e);
    auto q = make(DType::BF16, {128, 32, t, b}), w = make(DType::FP32, {32, t, b});
    indexer_bench::fill_queries<<<n * 16, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(q.data),
                                                            static_cast<float*>(w.data), n);
    CUDA_CHECK(cudaGetLastError());
    Csa2IndexerGeometry g{};
    g.compress_ratio = ratio;
    Csa2IndexerSelection out{make(DType::I32, {512, t, b}), make(DType::I32, {t, b}),
                             cp > 1 ? make(DType::U64, {512, t, b}) : Tensor{}};
    Csa2CandidateBlockSelection cand{};
    if (mode == 0) {
        cand               = {make(DType::I32, {2048, t, b}), make(DType::I32, {t, b}),
                cp > 1 ? make(DType::U64, {2048, t, b}) : Tensor{}};
        out.candidates_out = &cand;
    }
    std::vector<int> p(n, -1), ids(b), filter(mode == 1 ? n * 2048 : 0, -1), counts(n);
    std::iota(ids.begin(), ids.end(), 0);
    double pairs = 0, unique = 0, pages = 0, filters = 0;
    for (int seq = 0; seq < b; seq++) {
        std::vector<bool> used(slots), seen((slots + per_page - 1) / per_page);
        for (int i = 0; i < live; i++) {
            int j = seq * t + i;
            p[j]  = l - live + i;
            int c = (p[j] + 1) / ratio;
            if (mode == 1) {
                int blocks = (c + 7) / 8, num = std::min(2048, blocks);
                counts[j] = num;
                filters += num;
                for (int z = 0; z < num; z++) {
                    // Stratified, row-dependent blocks with the final visible block pinned.
                    int lo = z * blocks / num, hi = (z + 1) * blocks / num;
                    int id               = z + 1 == num ? blocks - 1
                                                        : lo + (unsigned(j * 937 + z * 419) % unsigned(hi - lo));
                    filter[2048 * j + z] = id;
                    if ((id * 8 / per_page) % cp) continue;
                    seen[id * 8 / per_page] = true;
                    for (int s = id * 8; s < std::min(c, id * 8 + 8); s++) {
                        used[s] = true;
                        pairs++;
                    }
                }
            } else {
                int cycle = cp * per_page;
                pairs += c / cycle * per_page + std::min(c % cycle, per_page);
            }
        }
        if (mode == 1) {
            unique += std::count(used.begin(), used.end(), true);
            pages += std::count(seen.begin(), seen.end(), true);
        } else {
            int cycle = cp * per_page;
            unique += slots / cycle * per_page + std::min(slots % cycle, per_page);
            pages += (slots + cycle - 1) / cycle;
        }
    }
    if (mode == 1) {
        cand              = {upload(DType::I32, {2048, t, b}, filter), ints(counts), {}};
        out.candidates_in = &cand;
    }
    auto positions = upload(DType::I32, {t, b}, p), table = ints(ids),
         valid = ints(std::vector<int>(b, live));
    WorkspaceArena ws(alloc(csa2_sparse_indexer_workspace_capacity_bytes(
        g, format().index_k_quant, b, 1, t, dev.multiprocessor_count())));
    double reads = (8192 + 128 + 4) * b * live + 8 * b + unique * (native ? 68 : 129) + pages * 4 +
                   (mode == 1 ? 4 * (filters + b * live) : 0);
    double writes = n * ((512 + (mode == 0 ? 2048 : 0)) * (cp > 1 ? 12 : 4) + (mode == 0 ? 8 : 4));
    time(mode == 0   ? "source"
         : mode == 1 ? "consumer"
                     : "encoder",
         b, t, l, cp, reads, writes, pairs * 8192,
         [&] { csa2_sparse_indexer(q, w, tr, positions, valid, table, g, ws, out, e); });
}

void Workload::prepare(int t, int ratio) {
    storage.clear();
    auto e      = dev.execution_view();
    auto stream = cuda_stream_of(e);
    auto tr     = track(ratio, 1, 1, t + 1);
    int carry = ratio == 2 && t % 2, groups = (t + carry) / ratio;
    std::vector<int> p(t);
    std::iota(p.begin(), p.end(), carry);
    auto pos = ints(p), valid = ints({t}), row = ints({0});
    Csa2CompressPrepareInput input{};
    input.compress_ratio = ratio;
    input.latent_norm    = upload(DType::FP32, {512}, std::vector<float>(512, 1));
    Csa2CaStateView ca{};
    if (ratio == 2) {
        std::vector<float> x(512 * t);
        for (int k = 0; k < 2; k++) {
            for (int i = 0; i < 512 * t; i++) x[i] = std::sin(float(i * 17 + k));
            (k ? input.wgate_raw : input.wkv_raw) = upload(DType::FP32, {512, t, 1}, x);
        }
        size_t bytes      = 7 * 512 * 4;
        auto off          = upload(DType::I64, {1}, std::vector<std::int64_t>{0});
        ca.state          = {alloc(2 * bytes), off, off, 2 * bytes, 1};
        ca.ca_kv_field    = {0, bytes, bytes};
        ca.ca_score_field = {bytes, bytes, bytes};
        CUDA_CHECK(cudaMemsetAsync(ca.state.arena_base.data, 0x3d, 2 * bytes, stream));
    } else {
        input.wkv_raw = make(DType::BF16, {512, t, 1});
        features<<<t * 2, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(input.wkv_raw.data),
                                            512 * t, nullptr, nullptr, 0, ratio);
    }
    Csa2CompressPrepareOutput out{make(DType::BF16, {512, groups}), make(DType::I32, {groups}),
                                  make(DType::I32, {groups}), make(DType::I32, {1})};
    auto prepare = [&] {
        csa2_compress_prepare(input, rope(512), pos, valid, row, ca, ca, tr, format(), out, e);
    };
    double reads = (ratio == 1 ? 1024 : 4096) * t + 4104 * carry + 2048 + 4 * t + 8 +
                   4 * ((t + carry + 31) / 32);
    double writes = 4 + groups * (1024 + 8 + (native ? 288 : 516));
    time(ratio == 1 ? "compress1" : "compress2", 1, t, 0, 1, reads, writes,
         groups * (512 * (ratio == 1 ? 4 : 10) + 192), prepare);
    if (ratio == 1) {
        auto raw  = make(DType::BF16, {128, t});
        auto norm = upload(DType::FP32, {128}, std::vector<float>(128, 1));
        features<<<(t + 1) / 2, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(raw.data), 128 * t,
                                                  nullptr, nullptr, 0, 1);
        time("key", 1, t, 0, 1, t * (256 + 8) + 512 + 4 + 4 * ((t + 31) / 32),
             t * (native ? 68 : 129), t * (128 * 4 + 192), [&] {
                 csa2_index_key_prepare(raw, norm, 1e-20f, rope(128), out.group_positions,
                                        out.group_table_rows, out.group_count, 1, false, tr,
                                        format(), e);
             });
    }
}

void suite(Workload work, std::vector<indexer_bench::Case> shapes) {
    bool full = work.cfg.profile == "full", custom = !shapes.empty();
    if (!custom) {
        for (int l : {1024, 16384, 65536, 131072, 262144}) {
            if (!full && l != 131072) continue;
            for (int t : {1, 6, 512, 2048, 4096})
                for (int b : {1, 8})
                    if ((b == 1 || t <= 6) && (t != 4096 || l == 65536) &&
                        (full || (t == 1 && b == 1)))
                        shapes.push_back({b, t, l});
        }
    }
    if (!custom)
        for (int t : {1, 6, 48, 512, 2048})
            for (int k : {512, 2048}) work.merge(t, k);
    for (bool native : {true, false}) {
        if (work.cfg.format != "all" && work.cfg.format != (native ? "fp4" : "fp8")) continue;
        work.native = native;
        if (!custom)
            for (int t : {1, 6, 48, 2048, 4096})
                for (int r : {1, 2}) work.prepare(t, r);
        for (auto c : shapes)
            for (int cp : {1, 2})
                for (int mode : {0, 1, 2}) work.index(c, cp, mode);
    }
}
} // namespace csa2_comp_idx_bench


bool starts_with(const char* s, const char* prefix) {
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

void print_usage() {
    std::printf(
        "Usage: ninfer_bench_attention [options]\n"
        "  --suite=all|decode|verify|prefill|ragged|swa|context|lse_merge|vision|qsa|indexer|kpool_mla|csa2_comp_idx|csa2_attn\n"
        "  --format=all|bf16|int8|fp8|fp4|nvfp4|k8v4\n"
        "  --profile=quick|full\n"
        "  --csa2-case=kind,fmt,B,T[,L[,cp_size[,mode]]] (repeatable)\n"
        "  --kpool-case=op,B,T,L,mode,form[,format] (repeatable, cold graph body only)\n"
        "    sparse|dsa with bf16|mxfp8 and dense|ragged|skew\n"
        "    breakdown|prepare|ordered|split|post with full|query-history|history and update|record\n"
        "    tail with all|one|mixed|zero and [ragged-]alias|disjoint (L=layers)\n"
        "  --indexer-shape=B,T,L  (repeat to select specific dense points)\n"
        "  --cold-cache=1|0\n"
        "  --body-timing=1|0\n"
        "  --graph=auto|1|0\n"
        "  --warmup=N  --repeat=N  --flush-mib=M\n"
        "  --json=PATH\n");
}

} // namespace

int main(int argc, char** argv) {
    BenchConfig cfg{};
    std::vector<kpool_bench::Case> kpool_shapes;
    std::vector<csa2_bench::Case> csa2_cases;
    bool explicit_timing = false;
    std::vector<indexer_bench::Case> indexer_shapes;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            print_usage();
            return 0;
        } else if (starts_with(a, "--suite=")) {
            cfg.suite = a + 8;
        } else if (std::strcmp(a, "--suite") == 0 && i + 1 < argc) {
            cfg.suite = argv[++i];
        } else if (starts_with(a, "--format=")) {
            cfg.format = a + 9;
        } else if (starts_with(a, "--profile=")) {
            cfg.profile = a + 10;
        } else if (starts_with(a, "--csa2-case=")) {
            try {
                csa2_cases.push_back(csa2_bench::parse(a + 12));
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "%s\n", e.what());
                return 2;
            }
        } else if (starts_with(a, "--kpool-case=")) {
            try {
                kpool_shapes.push_back(kpool_bench::parse(a + 13));
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "%s\n", e.what());
                return 2;
            }
        } else if (starts_with(a, "--indexer-shape=")) {
            indexer_bench::Case c{};
            char extra;
            if (std::sscanf(a + 16, "%d,%d,%d%c", &c.batch, &c.tokens, &c.capacity, &extra) != 3 ||
                c.batch < 1 || c.tokens < 1 || c.capacity < 1) {
                std::fprintf(stderr, "Expected positive --indexer-shape=B,T,L\n");
                return 2;
            }
            indexer_shapes.push_back(c);
        } else if (starts_with(a, "--cold-cache=")) {
            cfg.cold_cache = std::atoi(a + 13) != 0;
        } else if (starts_with(a, "--body-timing=")) {
            explicit_timing = true;
            cfg.body_timing = std::atoi(a + 14) != 0;
        } else if (std::strcmp(a, "--body-timing") == 0) {
            cfg.body_timing = true;
        } else if (starts_with(a, "--graph=")) {
            cfg.graph = a + 8;
        } else if (starts_with(a, "--warmup=")) {
            cfg.warmup = std::atoi(a + 9);
        } else if (starts_with(a, "--repeat=")) {
            cfg.repeat = std::atoi(a + 9);
        } else if (starts_with(a, "--flush-mib=")) {
            cfg.flush_mib = std::stoull(a + 12);
        } else if (starts_with(a, "--json=")) {
            cfg.json = a + 7;
        } else {
            std::fprintf(stderr, "Unknown flag: %s\n", a);
            print_usage();
            return 2;
        }
    }

    if (cfg.suite == "kpool_mla") {
        if (!explicit_timing) { cfg.body_timing = true; }
        if (!cfg.flush_mib) { cfg.flush_mib = 256; }
    }
    if (cfg.suite == "csa2_comp_idx") {
        if (!cfg.cold_cache || (explicit_timing && !cfg.body_timing) || cfg.graph == "0" ||
            (cfg.format != "all" && cfg.format != "fp4" && cfg.format != "fp8")) {
            std::fprintf(stderr, "csa2_comp_idx requires cold GraphBody and fp4|fp8|all\n");
            return 2;
        }
        cfg.body_timing = true;
        cfg.flush_mib = std::max<std::size_t>(96, cfg.flush_mib);
    }
    if (cfg.suite == "csa2_attn") {
        if (!explicit_timing) { cfg.body_timing = true; }
        if (!cfg.flush_mib) { cfg.flush_mib = 72; }
    }
    DeviceContext dev(0);
    ops::bench::L2FlushContext flush(dev, cfg.flush_mib << 20);
    flush.wake_clocks(dev);
    const auto hw    = ops::bench::detect_roofline(dev, &flush);
    const auto& prop = dev.properties();
    const auto proto = cfg.cold_cache ? ops::bench::CacheProtocol::ColdPerCall
                                      : ops::bench::CacheProtocol::WarmUpperBound;
    std::printf("NInfer v2 Attention Roofline Benchmark | GPU=%s (%s, SM%d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name.c_str(), hw.name, prop.compute_capability_major,
                prop.compute_capability_minor, dev.multiprocessor_count(),
                static_cast<double>(flush.device_l2_bytes()) / (1024.0 * 1024.0));
    const double fp8_peak =
        (hw.mxfp8_f32_tflops > 0.0) ? hw.mxfp8_f32_tflops : hw.fp8_f32_tflops;
    std::printf("Roofline Ceilings: LiveRead=%.1f GB/s | BW_Spec=%.1f GB/s (Profile=%.1f) | BF16=%.1f TFLOPS | FP8=%.1f TFLOPS | Hybrid(FP8+FP16)=%.1f TFLOPS\n",
                hw.live_read_gbs, hw.dram_spec_gbs, hw.sustained_read_gbs, hw.bf16_f32_tflops,
                fp8_peak, effective_peak_tflops(hw, ops::common::KvCodecKind::Fp8G128, true));
    std::printf("Config: suite=%s format=%s profile=%s protocol=%s%s%s flush=%zuMiB(%.1fx L2) graph=%s body=%d warmup=%d repeat=%d\n\n",
                cfg.suite.c_str(), cfg.format.c_str(), cfg.profile.c_str(),
                ops::bench::protocol_name(proto),
                proto == ops::bench::CacheProtocol::WarmUpperBound ? " " : "",
                ops::bench::warm_marker(proto), flush.bytes() >> 20, flush.l2_multiplier(),
                cfg.graph.c_str(), cfg.body_timing ? 1 : 0, cfg.warmup, cfg.repeat);

    print_table_header();
    std::vector<BenchRecord> records;
    if (want_suite(cfg, "decode"))  { run_decode_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "verify"))  { run_verify_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "prefill")) { run_prefill_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "ragged"))  { run_ragged_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "swa"))     { run_swa_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "context")) { run_context_suite(dev, hw, cfg, flush, records); }
    if (cfg.suite == "lse_merge")   { run_lse_merge_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "vision"))  { run_vision_suite(dev, hw, cfg, flush, records); }
    if (cfg.suite == "kpool_mla") {
        try {
            kpool_bench::suite({dev, hw, cfg, flush, records}, kpool_shapes);
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }
    if (cfg.suite == "csa2_comp_idx") {
        csa2_comp_idx_bench::suite({dev, hw, cfg, flush, records, true, {}}, indexer_shapes);
    }
    if (cfg.suite == "csa2_attn") {
        try {
            csa2_bench::suite({dev, hw, cfg, flush, records}, csa2_cases);
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }
    if (want_suite(cfg, "indexer")) {
        run_indexer_suite(dev, hw, cfg, flush, records, indexer_shapes);
    }
    if (want_suite(cfg, "qsa") &&
        (cfg.suite == "qsa" || ops::common::target_capabilities().has_sparse_attention)) {
        run_qsa_suite(dev, hw, cfg, flush, records);
    }

    print_diagnostics(records);
    ops::bench::AuditSummary audit{};
    for (const auto& r : records) {
        ++audit.points;
        if (r.flag_over_live_bw) { ++audit.over_live_bw_hits; }
    }
    ops::bench::print_audit_footer(flush, make_attn_measure_cfg(cfg, cfg.graph != "0"), hw, audit);
    write_json_report(cfg.json, hw, records);
    return 0;
}
