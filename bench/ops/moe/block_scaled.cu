#include "core/buffer.h"
#include "ninfer/ops/moe.h"
#include "ninfer_bench_common.h"
#include "timing.h"
#include "op_measurement.cuh"

#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>

using namespace ninfer;

namespace {
constexpr int H = 2560, I = 640, E = 512, TopK = 10;

struct Options {
    std::vector<int> tokens{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    std::string format = "nvfp4", profile = "h2560_i640_e512_k10", policy = "allow_a4";
    std::string distribution = "all", operation = "routed", cache = "both";
    std::string route_file;
    int warmup = 5, repeat = 30, shared_intermediate = I;

    bool row_scaled_shared() const { return profile == "h2048_i512_e256_k8"; }
};

Options parse(int argc, char** argv) {
    Options o;
    for (int a = 1; a < argc; ++a) {
        const std::string key = argv[a];
        if (key == "--help") {
            std::puts(
                "--profile h2560_i640_e512_k10|h2048_i512_e256_k8 --policy allow_a4|a16_only "
                "--format nvfp4|fp8 --tokens M[,M...] --distribution "
                "independent|balanced|same|mixed|correlated|all --route-ids FILE (one token count, "
                "K whitespace-separated IDs per token) "
                "--operation "
                "routed|routed-shared|complete|route|shared --shared-intermediate 320|512|640 "
                "--execution graph --cache cold|warm|both --warmup N --repeat N");
            std::exit(0);
        }
        if (++a == argc) { throw std::invalid_argument("missing option value"); }
        const std::string value = argv[a];
        if (key == "--format") {
            o.format = value;
        } else if (key == "--profile") {
            o.profile = value;
        } else if (key == "--policy") {
            o.policy = value;
        } else if (key == "--tokens") {
            o.tokens.clear();
            std::stringstream input(value);
            std::string part;
            while (std::getline(input, part, ',')) { o.tokens.push_back(std::stoi(part)); }
        } else if (key == "--distribution") {
            o.distribution = value;
        } else if (key == "--route-ids") {
            o.route_file = value;
        } else if (key == "--operation") {
            o.operation = value;
        } else if (key == "--shared-intermediate") {
            o.shared_intermediate = std::stoi(value);
        } else if (key == "--execution") {
            if (value != "graph") throw std::invalid_argument("this benchmark measures graph replay");
        } else if (key == "--cache") {
            o.cache = value;
        } else if (key == "--warmup") {
            o.warmup = std::stoi(value);
        } else if (key == "--repeat") {
            o.repeat = std::stoi(value);
        } else {
            throw std::invalid_argument("unknown option: " + key);
        }
    }
    if (!o.route_file.empty()) {
        if (o.distribution != "all" || o.tokens.size() != 1 || o.operation == "shared")
            throw std::invalid_argument(
                "--route-ids requires a single token count and a routed operation");
        o.distribution = "trace";
    } else if (o.distribution == "trace") {
        throw std::invalid_argument("trace distribution requires --route-ids");
    }
    const bool row = o.row_scaled_shared();
    if (row) o.shared_intermediate = 512;
    if ((!row && o.profile != "h2560_i640_e512_k10") || (row && o.format != "nvfp4") ||
        (o.policy != "allow_a4" && (o.policy != "a16_only" || !row)) ||
        (o.format != "nvfp4" && o.format != "fp8") || o.tokens.empty() ||
        std::any_of(o.tokens.begin(), o.tokens.end(), [](int x) { return x <= 0; }) ||
        o.warmup < 0 || o.repeat <= 0 ||
        (!row && o.shared_intermediate != 320 && o.shared_intermediate != 640) ||
        (o.distribution != "all" && o.distribution != "independent" && o.distribution != "same" &&
         o.distribution != "mixed" && o.distribution != "correlated" &&
         o.distribution != "balanced" && o.distribution != "trace") ||
        (o.operation != "routed" && o.operation != "routed-shared" && o.operation != "complete" &&
         o.operation != "route" && o.operation != "shared") ||
        (o.cache != "cold" && o.cache != "warm" && o.cache != "both")) {
        throw std::invalid_argument("invalid benchmark options");
    }
    return o;
}

__global__ void fill_scales(std::uint8_t* bytes, std::size_t size) {
    constexpr std::uint8_t scales[]{0x04, 0x08, 0x0b, 0x10, 0x13, 0x18, 0x1d, 0};
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
         i += gridDim.x * blockDim.x) {
        bytes[i] = scales[(i * 13 + i / 512) % 8];
    }
}

__global__ void fill_fp8(std::uint8_t* codes, std::size_t bytes, __nv_bfloat16* scales,
                         std::size_t groups, unsigned seed) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes;
         i += gridDim.x * blockDim.x) {
        unsigned code = bench::fixture::bits(i, seed) & 255;
        if ((code & 127) == 127) { --code; }
        codes[i] = code;
    }
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < groups;
         i += gridDim.x * blockDim.x) {
        scales[i] = __float2bfloat16_rn((1 + (i * 7 + seed) % 13) * .0000083F);
    }
}

struct Bank {
    DeviceBuffer codes, scales, divisors;
    bool fp8;
    int experts;
    std::size_t code_bytes, scale_bytes;

    Bank(int experts, int rows, int columns, unsigned seed, bool is_fp8)
        : codes(bench::make_buffer(std::size_t(experts) * rows * columns / (is_fp8 ? 1 : 2))),
          scales(
              bench::make_buffer(std::size_t(experts) * (is_fp8 ? rows / 128 * (columns / 128) * 2
                                                                : rows * columns / 16))),
          divisors(bench::make_buffer(is_fp8 ? 0 : experts * 4)), fp8(is_fp8), experts(experts),
          code_bytes(codes.size() / experts), scale_bytes(scales.size() / experts) {
        if (fp8) {
            fill_fp8<<<2048, 256>>>(static_cast<std::uint8_t*>(codes.data()), codes.size(),
                                    static_cast<__nv_bfloat16*>(scales.data()), scales.size() / 2,
                                    seed);
            CUDA_CHECK(cudaGetLastError());
        } else {
            CUDA_CHECK(bench::fixture::fill_bytes(codes.data(), codes.size(), seed));
            fill_scales<<<2048, 256>>>(static_cast<std::uint8_t*>(scales.data()), scales.size());
            CUDA_CHECK(cudaGetLastError());
            std::vector<float> dw(experts);
            for (int e = 0; e < experts; ++e) {
                dw[e] = (rows < columns ? 6.0F : 3.0F) + (e % 8) * .5F;
            }
            divisors.copy_from_host(dw.data(), divisors.size());
        }
    }

    ExpertMatrixDeviceView view() const {
        ExpertMatrixDeviceView v;
        v.codes               = static_cast<const std::byte*>(codes.data());
        v.scales              = static_cast<const std::byte*>(scales.data());
        v.code_stride         = code_bytes;
        v.scale_stride        = scale_bytes;
        v.matrix_scales       = static_cast<const float*>(divisors.data());
        v.matrix_scale_stride = fp8 ? 0 : 1;
        v.format              = fp8 ? QType::FP8_E4M3FN_BLOCK128X128_BF16 : QType::NVFP4;
        v.layout         = fp8 ? QuantLayout::BlockScaleM128K128 : QuantLayout::BlockScaleK16M128x4;
        v.physical_count = experts;
        return v;
    }
};

Weight dense(const DeviceBuffer& b, int n, int k) {
    Weight w;
    w.device  = b.device();
    w.payload = w.qdata = b.data();
    w.payload_bytes     = b.size();
    w.qtype             = QType::BF16;
    w.layout            = QuantLayout::Contiguous;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    return w;
}

Weight fp8_row(DeviceBuffer& b, int n, int k, unsigned seed) {
    Weight w                = dense(b, n, k);
    const std::size_t codes = std::size_t(n) * k;
    auto* scales = reinterpret_cast<__nv_bfloat16*>(static_cast<std::byte*>(b.data()) + codes);
    fill_fp8<<<256, 256>>>(static_cast<std::uint8_t*>(b.data()), codes, scales, n, seed);
    CUDA_CHECK(cudaGetLastError());
    w.qtype       = QType::FP8_E4M3FN_ROW_BF16;
    w.layout      = QuantLayout::RowScale;
    w.scales      = scales;
    w.scale_dtype = DType::BF16;
    w.group       = k;
    w.group_size  = k;
    w.scale_ne[0] = n;
    w.scale_ne[1] = w.scale_ne[2] = w.scale_ne[3] = 1;
    w.scale_nb[0]                                 = 2;
    w.scale_nb[1] = w.scale_nb[2] = w.scale_nb[3] = n * 2;
    return w;
}

struct SharedWeights {
    DeviceBuffer gate_up, down;
    ops::SwiGLUWeights weights;

    SharedWeights(const Options& options, int hidden, int intermediate) {
        if (options.row_scaled_shared()) {
            gate_up           = bench::make_buffer(std::size_t(2 * intermediate) * (hidden + 2));
            down              = bench::make_buffer(std::size_t(hidden) * (intermediate + 2));
            const auto policy = options.policy == "a16_only" ? ops::LinearPolicy::A16Only
                                                             : ops::LinearPolicy::AllowA8;
            weights           = {{fp8_row(gate_up, 2 * intermediate, hidden, 991), policy},
                                 {fp8_row(down, hidden, intermediate, 1011), policy}};
        } else {
            gate_up = bench::make_bf16(2 * intermediate * hidden, 991, -.012F, .012F);
            down    = bench::make_bf16(hidden * intermediate, 1011, -.025F, .025F);
            weights = {{dense(gate_up, 2 * intermediate, hidden)},
                       {dense(down, hidden, intermediate)}};
        }
    }
};

struct Fixture {
    const bool row, fp8;
    const int hidden, intermediate, experts, top_k;
    Bank gu, down;
    DeviceBuffer control;
    SharedWeights shared;
    bench::L2FlushBuffer flush{256ULL << 20};
    ops::MoeWeights weights;
    ops::MoeProfile profile;

    explicit Fixture(const Options& o)
        : row(o.row_scaled_shared()), fp8(o.format == "fp8"), hidden(row ? 2048 : H),
          intermediate(row ? 512 : I), experts(row ? 256 : E), top_k(row ? 8 : TopK),
          gu(experts, 2 * intermediate, hidden, 811, fp8),
          down(experts, hidden, intermediate, 919, fp8),
          control(bench::make_buffer(std::size_t(experts + 1) * hidden * 2)),
          shared(o, hidden, o.shared_intermediate) {
        std::vector<std::uint16_t> router(std::size_t(experts + 1) * hidden);
        for (int e = 0; e <= experts; ++e)
            router[std::size_t(e) * hidden + e] = bench::f32_to_bf16(2);
        control.copy_from_host(router.data(), control.size());
        const bool a16 = o.policy == "a16_only";
        const auto activation_calibration =
            fp8 || a16 ? ops::ExpertActivationCalibration{}
                       : ops::ExpertActivationCalibration{
                             ops::ActivationCalibrationView::broadcast(
                                 ops::ActivationScaleOperation::Divide, 719.7991333F),
                             ops::ActivationCalibrationView::broadcast(
                                 ops::ActivationScaleOperation::Divide, 313.927002F)};
        weights           = {dense(control, experts + 1, hidden),
                             {{gu.view(), down.view(), std::uint32_t(experts), control.device()},
                              activation_calibration},
                             shared.weights};
        const auto type   = gu.view().format;
        const auto layout = gu.view().layout;
        const auto policy = a16   ? ops::LinearPolicy::A16Only
                            : fp8 ? ops::LinearPolicy::AllowA8
                                  : ops::LinearPolicy::AllowA4;
        profile           = {
            {{hidden, intermediate, type, type, layout, layout, policy, policy}, experts, top_k},
            ops::swiglu_profile(weights.shared)};
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

struct Workload {
    DeviceBuffer input, output, ids, alpha, beta, scratch;
    Tensor x, y, shared;
    ops::ExpertRoutes routes;
    MemoryArena arena;
    std::size_t workspace_bytes;
    int unique;
    std::vector<int> counts;

    Workload(Fixture& f, int m, const std::string& distribution, const std::string& operation,
             const std::string& route_file)
        : input(bench::make_buffer(std::size_t(m) * f.hidden * 2)),
          output(bench::make_buffer(std::size_t(m) * f.hidden * 2)),
          ids(bench::make_buffer(std::size_t(m) * f.top_k * 4)),
          alpha(bench::make_buffer(std::size_t(m) * f.top_k * 4)), beta(bench::make_buffer(m * 4)),
          scratch(bench::make_buffer(capacity(f.profile, m, operation))),
          x(input.span(), DType::BF16, {f.hidden, m}), y(output.span(), DType::BF16, {f.hidden, m}),
          shared(beta.span(), DType::FP32, {m}),
          routes{Tensor(ids.span(), DType::I32, {f.top_k, m}),
                 Tensor(alpha.span(), DType::FP32, {f.top_k, m})},
          arena(scratch.span()), workspace_bytes(scratch.size()), counts(f.experts) {
        std::mt19937 rng(1729);
        const int H = f.hidden, E = f.experts, TopK = f.top_k;
        std::vector<int> pool(E), selected(m * TopK), balanced(E);
        std::iota(balanced.begin(), balanced.end(), 0);
        if (distribution == "balanced") std::shuffle(balanced.begin(), balanced.end(), rng);
        std::vector<std::uint16_t> values(std::size_t(m) * f.hidden);
        std::vector<float> coefficients(m * TopK), shared_coefficients(m, .5F);
        std::ifstream trace;
        if (distribution == "trace") {
            trace.open(route_file);
            if (!trace) throw std::runtime_error("cannot open route IDs: " + route_file);
        }
        for (int t = 0; t < m; ++t) {
            std::iota(pool.begin(), pool.end(), 0);
            if (distribution == "independent") { std::shuffle(pool.begin(), pool.end(), rng); }
            // Three common experts per token approximate overlap within a verify step.
            if (distribution == "correlated") std::shuffle(pool.begin() + 3, pool.end(), rng);
            if (distribution == "mixed") { std::shuffle(pool.begin() + 6, pool.end(), rng); }
            if (distribution == "balanced")
                for (int j = 0; j < TopK; ++j) pool[j] = balanced[(t * TopK + j) % E];
            if (distribution == "trace") {
                for (int j = 0; j < TopK; ++j) {
                    int id;
                    if (!(trace >> id) || id < 0 || id >= E ||
                        std::find(pool.begin(), pool.begin() + j, id) != pool.begin() + j)
                        throw std::runtime_error("invalid or missing expert ID at token " +
                                                 std::to_string(t));
                    pool[j] = id;
                }
            }
            for (int h = 0; h < H; ++h) {
                values[std::size_t(t) * H + h] = bench::f32_to_bf16(
                    h < E ? -.75F
                          : bench::fixture::uniform(std::size_t(t) * H + h, 151, -.7F, .7F));
            }
            double total = 0;
            for (int j = 0; j < TopK; ++j) { total += std::exp(2 * (.75F - j / 32.F)); }
            for (int j = 0; j < TopK; ++j) {
                selected[t * TopK + j] = pool[j];
                ++counts[pool[j]];
                const float value                    = .75F - j / 32.F;
                values[std::size_t(t) * H + pool[j]] = bench::f32_to_bf16(value);
                coefficients[t * TopK + j]           = std::exp(2 * value) / total;
            }
            values[std::size_t(t) * H + E] = 0;
        }
        if (distribution == "trace" && !(trace >> std::ws).eof())
            throw std::runtime_error("extra route IDs after final token");
        unique = std::count_if(counts.begin(), counts.end(), [](int n) { return n != 0; });
        input.copy_from_host(values.data(), input.size());
        ids.copy_from_host(selected.data(), ids.size());
        alpha.copy_from_host(coefficients.data(), alpha.size());
        beta.copy_from_host(shared_coefficients.data(), beta.size());
    }

    static std::size_t capacity(const ops::MoeProfile& p, int m, const std::string& operation) {
        if (operation == "complete") {
            return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
                p, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, m, m);
        }
        if (operation == "route") {
            return ops::topk_softmax_route_workspace_capacity_bytes(
                {p.routed.ffn.hidden, p.routed.experts, p.routed.top_k}, m, m);
        }
        if (operation == "routed-shared") {
            return ops::routed_swiglu_workspace_capacity_bytes(
                p.routed, p.shared, ops::ExpertSubsetKind::All, DType::BF16,
                ops::MoeEpilogue::Write, m, m);
        }
        return ops::routed_swiglu_workspace_capacity_bytes(
            p.routed, ops::ExpertSubsetKind::All, DType::BF16, ops::MoeEpilogue::Write, m, m);
    }

    void launch(Fixture& f, const std::string& operation, CudaExecutionView cuda) {
        if (operation == "complete") {
            ops::topk_softmax_swiglu_moe(x, f.profile, f.weights, {}, ops::MoeEpilogue::Write, y,
                                         {}, arena, cuda);
        } else if (operation == "route") {
            ops::topk_softmax_route(x, {f.hidden, f.experts, f.top_k}, f.weights.control, routes,
                                    shared, {}, arena, cuda);
        } else if (operation == "routed-shared") {
            ops::routed_swiglu(x, f.profile.routed, f.weights.routed, routes, {},
                               {f.weights.shared, shared}, ops::MoeEpilogue::Write, y, arena, cuda);
        } else {
            ops::routed_swiglu(x, f.profile.routed, f.weights.routed, routes, {},
                               ops::MoeEpilogue::Write, y, arena, cuda);
        }
    }
};

void measure_shared(const Options& options) {
    const int intermediate = options.shared_intermediate;
    const bool row         = options.row_scaled_shared();
    const bool fp8         = options.format == "fp8";
    const int hidden       = row ? 2048 : H;
    const auto type        = fp8 ? QType::FP8_E4M3FN_BLOCK128X128_BF16 : QType::NVFP4;
    const auto layout = fp8 ? QuantLayout::BlockScaleM128K128 : QuantLayout::BlockScaleK16M128x4;
    const auto policy = options.policy == "a16_only" ? ops::LinearPolicy::A16Only
                        : fp8                        ? ops::LinearPolicy::AllowA8
                                                     : ops::LinearPolicy::AllowA4;
    const ops::RoutedSwiGLUProfile routed{
        {hidden, row ? 512 : I, type, type, layout, layout, policy, policy},
        row ? 256 : E,
        row ? 8 : TopK};
    const SharedWeights fixture(options, hidden, intermediate);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto profile  = ops::swiglu_profile(fixture.weights);
    const bool allow_a8 = ops::allows_a8(profile.gate_up_policy);
    const auto peak_tflops =
        allow_a8 ? bench::kRoofline.mxfp8_f32_tflops : bench::kRoofline.bf16_f32_tflops;
    const auto execution = bench::device_context().execution_view();
    bench::measurement::Options timing;
    timing.warmup = options.warmup;
    timing.repeat = options.repeat;
    bench::L2FlushBuffer flush(timing.flush_bytes);
    bench::measurement::Csv csv({}, "routed_profile,logical_bytes,useful_flops,logical_GBps,"
                                    "logical_TFLOps,memory_lower_bound_us,compute_lower_bound_us");
    for (int tokens : options.tokens) {
        auto input          = bench::make_bf16(std::size_t(hidden) * tokens, 151, -.7F, .7F);
        auto output         = bench::make_buffer(std::size_t(hidden) * tokens * 2);
        auto coefficients   = bench::make_f32(tokens, 103, .25F, .5F);
        const auto capacity = ops::routed_swiglu_workspace_capacity_bytes(
            routed, profile, ops::ExpertSubsetKind::None, DType::BF16, ops::MoeEpilogue::Write,
            tokens, tokens);
        auto scratch = bench::make_buffer(capacity);
        MemoryArena workspace(scratch.span());
        Tensor x(input.span(), DType::BF16, {hidden, tokens});
        Tensor y(output.span(), DType::BF16, {hidden, tokens});
        const ops::ScaledSwiGLUTerm shared{fixture.weights,
                                           Tensor(coefficients.span(), DType::FP32, {tokens})};
        const auto call = [&](CudaExecutionView cuda) {
            ops::routed_swiglu(x, routed, {}, {}, {ops::ExpertSubsetKind::None}, shared,
                               ops::MoeEpilogue::Write, y, workspace, cuda);
        };
        bench::measurement::Row row;
        row.op              = "routed_swiglu/shared";
        row.format          = options.row_scaled_shared() ? "fp8_row" : "bf16";
        row.policy          = allow_a8 ? "allow_a8" : "a16";
        row.n               = hidden;
        row.k               = intermediate;
        row.tokens          = tokens;
        row.workspace_bytes = capacity;
        const auto bytes =
            fixture.gate_up.size() + fixture.down.size() + (4ULL * hidden + 4) * tokens;
        const double flops = 6.0 * hidden * intermediate * tokens;
        for (const auto& cache : bench::measurement::selections(options.cache, "cold", "warm")) {
            const auto result = bench::measurement::measure(
                call, [](auto) {}, flush, execution, timing, "graph", cache);
            row.workspace_peak = workspace.peak_used();
            std::ostringstream metrics;
            metrics << options.profile << ',' << bytes << ',' << flops << ','
                    << bytes / (result.gpu.median_us * 1000) << ','
                    << flops / (result.gpu.median_us * 1e6) << ','
                    << bytes / (bench::kRoofline.memory_gbs * 1000) << ','
                    << flops / (peak_tflops * 1e6);
            csv.write(row, result, "graph", cache, metrics.str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        if (options.operation == "shared") {
            measure_shared(options);
            return 0;
        }
        Fixture fixture(options);
        const int H = fixture.hidden, I = fixture.intermediate, E = fixture.experts;
        const int TopK     = fixture.top_k;
        const char* policy = fixture.fp8 ? "allow_a8" : options.policy.c_str();
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto execution = bench::device_context().execution_view(stream);
        std::puts("format,operation,distribution,shared_intermediate,M,unique,cache,median_us,p95_"
                  "us,min_us,workspace_MiB,"
                  "useful_TFLOPs,unique_weight_GBps,profile,policy,weight_bytes,max_load");
        for (const std::string distribution :
             {"independent", "same", "mixed", "balanced", "correlated", "trace"}) {
            if (distribution == "trace" && options.route_file.empty()) continue;
            if ((distribution == "balanced" || distribution == "correlated") &&
                options.distribution == "all" && !fixture.row)
                continue;
            if (options.distribution != "all" && options.distribution != distribution) { continue; }
            for (int m : options.tokens) {
                Workload state(fixture, m, distribution, options.operation, options.route_file);
                state.launch(fixture, options.operation, execution);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                bench::moe::BodyTimedGraph graph;
                graph.capture(execution,
                              [&](auto cuda) { state.launch(fixture, options.operation, cuda); });
                for (const std::string cache : {"cold", "warm"}) {
                    if (options.cache != "both" && options.cache != cache) { continue; }
                    std::vector<double> samples;
                    for (int r = -options.warmup; r < options.repeat; ++r) {
                        if (cache == "cold") { fixture.flush.evict(execution); }
                        const auto us = graph.launch_body_timed(execution);
                        if (r >= 0) { samples.push_back(us); }
                    }
                    const auto stats = bench::moe::summarize(samples);
                    double flops     = options.operation == "route" ? 2.0 * H * (E + 1) * m
                                                                    : 6.0 * H * I * TopK * m;
                    if (options.operation == "complete" || options.operation == "routed-shared") {
                        flops += 6.0 * H * options.shared_intermediate * m;
                    }
                    if (options.operation == "complete") { flops += 2.0 * H * (E + 1) * m; }
                    double bytes = options.operation == "route"
                                       ? 2.0 * H * (E + 1)
                                       : double(state.unique) *
                                             (fixture.gu.code_bytes + fixture.gu.scale_bytes +
                                              fixture.down.code_bytes + fixture.down.scale_bytes +
                                              (fixture.fp8 ? 0 : 8));
                    if (options.operation == "complete" || options.operation == "routed-shared")
                        bytes += fixture.row ? 3.0 * H * I + 2.0 * (H + 2 * I)
                                             : 6.0 * H * options.shared_intermediate;
                    if (options.operation == "complete") bytes += 2.0 * H * (E + 1);
                    std::printf(
                        "%s,%s,%s,%d,%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%s,%s,%.0f,%d\n",
                        options.format.c_str(), options.operation.c_str(), distribution.c_str(),
                        options.shared_intermediate, m, state.unique, cache.c_str(),
                        stats.median_us, stats.p95_us, stats.min_us,
                        state.workspace_bytes / 1048576.0, flops / stats.median_us / 1e6,
                        bytes / stats.median_us / 1e3, options.profile.c_str(), policy, bytes,
                        *std::max_element(state.counts.begin(), state.counts.end()));
                    std::fflush(stdout);
                }
            }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
