// Public-Op benchmark for sliding-window Softmax Attention.

#include "common/roofline.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "core/buffer.h"

#include "core/device.h"
#include "core/cyclic_kv_cache.h"
#include "context_bucket_workload.h"
#include "op_measurement.cuh"

#include <cuda_profiler_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
namespace workload = ninfer::bench::workload;

namespace {

constexpr std::int32_t kHeadDim        = 128;
constexpr std::int32_t kMaximumContext = ops::context_bucket_tokens(ops::ContextBucket::M1);
constexpr float kScale                 = 0.08838834764831844055F;
constexpr std::size_t kFlushBytes      = std::size_t{256} << 20;

enum class Execution : std::uint8_t { Eager, Graph, Both };
enum class CacheMode : std::uint8_t { Cold, Warm, Both };
enum class CacheState : std::uint8_t { Cold, Warm };

struct Options {
    std::vector<std::int32_t> tokens{1, 2, 4, 8, 12, 16};
    std::vector<std::int32_t> contexts{0, 128, 2048, 4095, 4096, 8192, 262144};
    std::vector<std::int32_t> batches{1};
    std::int32_t query_heads = 0;
    std::int32_t kv_heads    = 0;
    workload::ContextQueryOptions workload;
    std::int32_t window = 0;
    Execution execution = Execution::Graph;
    CacheMode cache     = CacheMode::Cold;
    int warmup          = 5;
    int repeat          = 50;
    int graph_calls     = 1;
    bool body_timer     = false;
    bool profile        = false;
    bool causal         = false;
    std::string csv_out;
};

struct Result {
    std::int32_t window;
    std::int32_t query_heads;
    std::int32_t kv_heads;
    bool causal;
    std::string_view valid, lengths;
    std::int64_t live_columns;
    std::int32_t tokens;
    std::int32_t batch;
    std::int32_t context;
    std::int32_t envelope_max;
    ops::ContextBucket bucket;
    std::size_t graph_nodes;
    const char* timer_scope;
    int graph_calls;
    Execution execution;
    CacheState cache;
    std::size_t workspace_bytes;
    double useful_bytes;
    double useful_flops;
    bench::ColdTiming timing;
};

[[noreturn]] void usage(const char* message) {
    std::fprintf(
        stderr,
        "error: %s\n"
        "usage: ninfer_sliding_window_attention_bench "
        "[--causal] [--query-heads 16|24|32] [--kv-heads 2|4|8] [--window 1024|2048|4096] "
        "[--tokens 1,...,16] "
        "[--batches B,...] "
        "[--context 0,...,1048576] [--envelope-max N] "
        "[--bucket auto|2k|8k|16k|32k|64k|128k|256k|512k|1m] "
        "[--length-dist uniform|skewed-1long|staggered|shared-prefix] "
        "[--valid-dist full|ragged|with-inert] [--valid full|half|mixed|zero] "
        "[--lengths uniform|mixed] "
        "[--execution eager|graph|both] [--graph-timer launch|body] [--cache cold|warm|both] "
        "[--warmup N] [--repeat N] [--graph-calls N] [--profile] [--csv-out PATH]\n"
        "--context is committed history. Buckets cover history plus live queries.\n"
        "--envelope-max sets the auto bucket input when supplied.\n",
        message);
    std::exit(2);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto next = [&](const char* flag) -> const char* {
            if (++index == argc) { usage(flag); }
            return argv[index];
        };
        if (argument == "--causal") {
            options.causal = true;
        } else if (argument == "--tokens") {
            options.tokens = bench::measurement::integers(next("--tokens requires a value"), 1, 16);
        } else if (argument == "--batches" || argument == "--batch") {
            options.batches =
                bench::measurement::integers(next("--batches requires a value"), 1, INT32_MAX);
        } else if (argument == "--query-heads") {
            options.query_heads =
                bench::measurement::integer(next("--query-heads requires a value"), 16, 32);
        } else if (argument == "--kv-heads") {
            options.kv_heads =
                bench::measurement::integer(next("--kv-heads requires a value"), 2, 8);
            if (options.kv_heads != 2 && options.kv_heads != 4 && options.kv_heads != 8)
                usage("--kv-heads expects 2, 4 or 8");
        } else if (argument == "--valid") {
            const std::string_view valid(next("--valid requires a value"));
            if (valid != "full" && valid != "half" && valid != "mixed" && valid != "zero")
                usage("valid mode");
            options.workload.valid = valid;
        } else if (argument == "--lengths") {
            const std::string_view lengths(next("--lengths requires a value"));
            if (lengths != "uniform" && lengths != "mixed") usage("lengths mode");
            options.workload.lengths = lengths;
        } else if (argument == "--valid-dist") {
            options.workload.valid_dist =
                workload::parse_valid_dist(next("--valid-dist requires a value"));
        } else if (argument == "--length-dist") {
            options.workload.length_dist =
                workload::parse_length_dist(next("--length-dist requires a value"));
        } else if (argument == "--bucket") {
            options.workload.bucket =
                workload::parse_bucket_override(next("--bucket requires a value"));
        } else if (argument == "--window") {
            options.window =
                bench::measurement::integer(next("--window requires a value"), 1024, 4096);
            if (options.window != 1024 && options.window != 2048 && options.window != 4096) {
                usage("--window expects 1024, 2048 or 4096");
            }
        } else if (argument == "--context") {
            options.contexts = bench::measurement::integers(next("--context requires a value"), 0,
                                                            kMaximumContext);
        } else if (argument == "--envelope-max") {
            options.workload.envelope_max = bench::measurement::integer(
                next("--envelope-max requires a value"), 0, kMaximumContext);
        } else if (argument == "--execution") {
            const std::string_view value(next("--execution requires a value"));
            if (value == "eager")
                options.execution = Execution::Eager;
            else if (value == "graph")
                options.execution = Execution::Graph;
            else if (value == "both")
                options.execution = Execution::Both;
            else
                usage("--execution expects eager, graph, or both");
        } else if (argument == "--graph-timer") {
            const std::string_view value(next("--graph-timer requires a value"));
            if (value != "body" && value != "launch") usage("--graph-timer expects launch or body");
            options.body_timer = value == "body";
        } else if (argument == "--cache") {
            const std::string_view value(next("--cache requires a value"));
            if (value == "cold")
                options.cache = CacheMode::Cold;
            else if (value == "warm")
                options.cache = CacheMode::Warm;
            else if (value == "both")
                options.cache = CacheMode::Both;
            else
                usage("--cache expects cold, warm, or both");
        } else if (argument == "--warmup") {
            options.warmup =
                bench::measurement::integer(next("--warmup requires a value"), 0, 10000);
        } else if (argument == "--repeat") {
            options.repeat =
                bench::measurement::integer(next("--repeat requires a value"), 1, 10000);
        } else if (argument == "--graph-calls") {
            options.graph_calls =
                bench::measurement::integer(next("--graph-calls requires a value"), 1, 64);
        } else if (argument == "--profile") {
            options.profile = true;
        } else if (argument == "--csv-out") {
            options.csv_out = next("--csv-out requires a path");
        } else if (argument == "--help" || argument == "-h") {
            usage("help");
        } else {
            usage("unknown argument");
        }
    }
    if (options.profile && (options.tokens.size() != 1 || options.contexts.size() != 1 ||
                            options.batches.size() != 1 || options.execution == Execution::Both ||
                            options.cache == CacheMode::Both)) {
        usage("--profile requires one T, one B, one context, one execution, and one cache state");
    }
    if (options.graph_calls > 1 && (options.execution != Execution::Graph || options.profile))
        usage("graph bundles require --execution graph and no --profile");
    if (options.kv_heads == 0) options.kv_heads = options.causal ? 2 : 8;
    if (options.window == 0) options.window = options.causal ? 2048 : 4096;
    if (options.query_heads == 0) options.query_heads = options.causal ? 16 : options.kv_heads * 4;
    return options;
}

CyclicKVCacheLayerView make_context_view(DeviceBuffer& k, DeviceBuffer& v, std::int32_t window,
                                         const Tensor& offsets, int kv_heads) {
    const std::size_t bytes = std::size_t(kHeadDim) * window * kv_heads * 2;
    return {
        .k               = {{k.span(), offsets},
                            {{{0, bytes, 16}, DType::BF16, {kHeadDim, window, kv_heads, 1}}, 1, bytes}},
        .v               = {{v.span(), offsets},
                            {{{0, bytes, 16}, DType::FP16, {kHeadDim, window, kv_heads, 1}}, 1, bytes}},
        .capacity        = static_cast<std::uint32_t>(window),
        .padded_capacity = static_cast<std::uint32_t>(window),
        .num_kv_heads    = kv_heads,
        .head_dim        = kHeadDim,
    };
}

DeviceBuffer make_context_values(std::size_t elements) {
    DeviceBuffer result(ninfer::bench::device_context().device(), elements * sizeof(__half));
    CUDA_CHECK(bench::fixture::fill_values(static_cast<__half*>(result.data()), elements, 311U,
                                           -1.F, 1.F));
    CUDA_CHECK(cudaDeviceSynchronize());
    return result;
}

class Case {
public:
    Case(std::int32_t window, std::int32_t tokens, std::int32_t batch, std::int32_t context,
         const Options& options)
        : geometry_{kHeadDim, options.query_heads, options.kv_heads}, window_(window),
          block_(window == 1024 && !options.causal), causal_(options.causal), tokens_(tokens),
          batch_(batch), workload_(workload::generate_context_query_workload(context, tokens, batch,
                                                                             options.workload)),
          bucket_(options.workload.select_bucket(workload_.max_visible_tokens)),
          workspace_bytes_((causal_  ? ops::causal_sliding_window_attention_workspace_capacity_bytes
                            : block_ ? ops::block_sliding_window_attention_workspace_capacity_bytes
                                     : ops::sliding_window_attention_workspace_capacity_bytes)(
              geometry_, window, bucket_, batch, tokens, tokens)),
          q_(bench::make_bf16(
              static_cast<std::size_t>(kHeadDim) * geometry_.query_heads * tokens * batch, 101U)),
          query_k_(bench::make_bf16(
              static_cast<std::size_t>(kHeadDim) * geometry_.kv_heads * tokens * batch, 103U)),
          query_v_(bench::make_bf16(
              static_cast<std::size_t>(kHeadDim) * geometry_.kv_heads * tokens * batch, 105U)),
          sequence_(ninfer::bench::device_context().device(),
                    static_cast<std::size_t>(block_ ? 1 : tokens) * batch * sizeof(std::int32_t)),
          valid_(ninfer::bench::device_context().device(),
                 static_cast<std::size_t>(batch) * sizeof(std::int32_t)),
          lane_(ninfer::bench::device_context().device(),
                static_cast<std::size_t>(batch) * sizeof(std::int64_t)),
          context_k_(bench::make_bf16(
              static_cast<std::size_t>(kHeadDim) * window * geometry_.kv_heads * batch, 107U)),
          context_v_(make_context_values(static_cast<std::size_t>(kHeadDim) * window *
                                         geometry_.kv_heads * batch)),
          output_(bench::make_zeros(static_cast<std::size_t>(kHeadDim) * geometry_.query_heads *
                                    tokens * batch * 2)),
          workspace_storage_(bench::make_buffer(std::max<std::size_t>(workspace_bytes_, 1))),
          workspace_(workspace_storage_.span()),
          q_tensor_(q_.span(), DType::BF16, {kHeadDim, geometry_.query_heads, tokens, batch}),
          query_k_tensor_(query_k_.span(), DType::BF16,
                          {kHeadDim, geometry_.kv_heads, tokens, batch}),
          query_v_tensor_(query_v_.span(), DType::BF16,
                          {kHeadDim, geometry_.kv_heads, tokens, batch}),
          sequence_tensor_(sequence_.span(), DType::I32,
                           block_ ? std::initializer_list<std::int32_t>{batch}
                                  : std::initializer_list<std::int32_t>{tokens, batch}),
          valid_tensor_(valid_.span(), DType::I32, {batch}),
          lane_tensor_(lane_.span(), DType::I64, {batch}),
          output_tensor_(output_.span(), DType::BF16,
                         {kHeadDim, geometry_.query_heads, tokens, batch}),
          context_view_(
              make_context_view(context_k_, context_v_, window, lane_tensor_, geometry_.kv_heads)) {
        std::vector<std::int32_t> host_sequence(block_ ? batch
                                                       : static_cast<std::size_t>(tokens) * batch);
        const auto& valids  = workload_.valid_columns;
        const auto& lengths = workload_.lengths;
        std::vector<std::int64_t> host_lanes(static_cast<std::size_t>(batch));
        for (std::int32_t row = 0; row < batch; ++row) {
            live_columns_ += valids[row];
            host_lanes[row] =
                valids[row] ? std::int64_t(row) * kHeadDim * window * geometry_.kv_heads * 2 : -1;
            if (block_) {
                host_sequence[row] = lengths[row];
                continue;
            }
            for (std::int32_t token = 0; token < tokens; ++token) {
                host_sequence[static_cast<std::size_t>(row) * tokens + token] =
                    token < valids[row] ? lengths[row] + token : -1234567;
            }
        }
        CUDA_CHECK(cudaMemcpy(sequence_.data(), host_sequence.data(), sequence_.size(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(valid_.data(), valids.data(), valid_.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(lane_.data(), host_lanes.data(), lane_.size(), cudaMemcpyHostToDevice));
        // Metadata uploads use the default stream. The timed stream is nonblocking.
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void launch(CudaExecutionView cuda) {
        const auto attention = causal_  ? ops::causal_sliding_window_attention
                               : block_ ? ops::block_sliding_window_attention
                                        : ops::sliding_window_attention;
        attention(q_tensor_, query_k_tensor_, query_v_tensor_, sequence_tensor_, valid_tensor_,
                  geometry_, static_cast<std::uint32_t>(window_), kScale, context_view_, bucket_,
                  workspace_, output_tensor_, cuda);
    }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return workspace_bytes_; }

    ops::ContextBucket bucket() const { return bucket_; }

    std::int64_t live_columns() const { return live_columns_; }

    double useful_bytes() const {
        double bytes = 2. * 128 * geometry_.query_heads * tokens_ * batch_ + 4. * batch_;
        for (int b = 0; b < batch_; ++b)
            if (workload_.valid_columns[b]) {
                bytes += 4. * 128 * geometry_.kv_heads *
                             std::min(workload_.lengths[b], block_ ? window_ : window_ - 1) +
                         (2. * 128 * geometry_.query_heads + 4. * 128 * geometry_.kv_heads +
                          (block_ ? 0. : 4.)) *
                             workload_.valid_columns[b] +
                         8 + (block_ ? 4 : 0);
            }
        return bytes;
    }

    double useful_flops() const {
        std::int64_t keys = 0;
        for (int b = 0; b < batch_; ++b)
            for (int t = 0; t < workload_.valid_columns[b]; ++t)
                keys += std::min(workload_.lengths[b],
                                 block_ ? window_ : std::max(0, window_ - 1 - t)) +
                        (causal_ ? t + 1 : workload_.valid_columns[b]);
        return 4. * 128 * geometry_.query_heads * keys;
    }
private:
    ops::AttentionHeadGeometry geometry_;
    std::int32_t window_;
    bool block_;
    bool causal_;
    std::int32_t tokens_;
    std::int32_t batch_;
    workload::ContextQueryWorkload workload_;
    ops::ContextBucket bucket_;
    std::int64_t live_columns_ = 0;
    std::size_t workspace_bytes_;
    DeviceBuffer q_;
    DeviceBuffer query_k_;
    DeviceBuffer query_v_;
    DeviceBuffer sequence_;
    DeviceBuffer valid_;
    DeviceBuffer lane_;
    DeviceBuffer context_k_;
    DeviceBuffer context_v_;
    DeviceBuffer output_;
    DeviceBuffer workspace_storage_;
    MemoryArena workspace_;
    Tensor q_tensor_;
    Tensor query_k_tensor_;
    Tensor query_v_tensor_;
    Tensor sequence_tensor_;
    Tensor valid_tensor_;
    Tensor lane_tensor_;
    Tensor output_tensor_;
    CyclicKVCacheLayerView context_view_;
};

const char* execution_name(Execution execution) {
    return execution == Execution::Eager ? "eager" : "graph";
}

const char* cache_name(CacheState cache, int graph_calls = 1) {
    if (cache == CacheState::Warm) return "warm";
    return graph_calls == 1 ? "cold" : "cold-before-graph-bundle";
}

template <class Graph>
bench::ColdTiming measure(Case& data, Execution execution, CacheState cache, const Graph* graph,
                          bench::L2FlushBuffer& flush, CudaExecutionView cuda, int warmup,
                          int repeat) {
    if (execution == Execution::Eager) {
        const auto launch = [&](CudaExecutionView cuda) { data.launch(cuda); };
        return cache == CacheState::Cold
                   ? bench::measure_cold_launch(launch, flush, cuda, warmup, repeat)
                   : bench::measure_launch(launch, cuda, warmup, repeat);
    }
    return cache == CacheState::Cold
               ? bench::measure_cold_graph(*graph, flush, cuda, warmup, repeat)
               : bench::measure_graph(*graph, cuda, warmup, repeat);
}

void report(const Result& result) {
    const double seconds = result.timing.median_us * 1.0e-6;
    const double gbps    = result.useful_bytes / seconds / 1.0e9;
    const double tflops  = result.useful_flops / seconds / 1.0e12;
    std::printf("entry=%s execution=%-5s cache=%-4s W=%d Hq=%d Hkv=%d T=%2d B=%d L=%6d "
                "bucket=%s lengths=%s valid=%s graph_nodes=%zu timer=%s "
                "graph_calls=%d workspace=%8zu "
                "median=%9.3f us min=%9.3f us p95=%9.3f us "
                "useful=%8.1f GB/s ",
                result.causal ? "causal_sliding_window" : "sliding_window",
                execution_name(result.execution), cache_name(result.cache, result.graph_calls),
                result.window, result.query_heads, result.kv_heads, result.tokens, result.batch,
                result.context, ops::context_bucket_name(result.bucket).data(),
                result.lengths.data(), result.valid.data(), result.graph_nodes, result.timer_scope,
                result.graph_calls, result.workspace_bytes, result.timing.median_us,
                result.timing.min_us, result.timing.p95_us, gbps);
    if (result.cache == CacheState::Cold && result.graph_calls == 1) {
        std::printf("logical/DRAM-roof=%5.1f%% of %.0f GB/s ",
                    gbps / bench::kRoofline.memory_gbs * 100.0, bench::kRoofline.memory_gbs);
    } else {
        std::printf("DRAM=n/a ");
    }
    std::printf("math=%7.2f TFLOP/s (%5s%% of %s)\n", tflops,
                bench::format_metric(tflops / bench::kRoofline.bf16_f32_tflops * 100.0, 1).c_str(),
                bench::format_metric(bench::kRoofline.bf16_f32_tflops, 1).c_str());
}

void write_csv(const Options& options, const std::vector<Result>& results) {
    if (options.csv_out.empty()) { return; }
    const std::filesystem::path path(options.csv_out);
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    std::ofstream output(path);
    if (!output) { throw std::runtime_error("failed to open CSV output"); }
    output << "entry,execution,cache,window,kv_heads,valid,lengths,live_columns,T,B,context,"
              "envelope_max,"
              "graph_nodes,graph_calls,"
              "workspace_bytes,useful_bytes,useful_flops,median_us,min_us,p95_us,bucket,query_"
              "heads,timer_scope\n";
    for (const Result& result : results) {
        output << (result.causal ? "causal_sliding_window," : "sliding_window,")
               << execution_name(result.execution) << ','
               << cache_name(result.cache, result.graph_calls) << ',' << result.window << ','
               << result.kv_heads << ',' << result.valid << ',' << result.lengths << ','
               << result.live_columns << ',' << result.tokens << ',' << result.batch << ','
               << result.context << ',' << result.envelope_max << ',' << result.graph_nodes << ','
               << result.graph_calls << ',' << result.workspace_bytes << ',' << result.useful_bytes
               << ',' << result.useful_flops << ',' << result.timing.median_us << ','
               << result.timing.min_us << ',' << result.timing.p95_us << ','
               << ops::context_bucket_name(result.bucket) << ',' << result.query_heads << ','
               << result.timer_scope << '\n';
    }
}

void profile(Case& data, const Options& options, bench::L2FlushBuffer& flush,
             CudaExecutionView cuda) {
    const auto stream         = cuda.stream();
    const Execution execution = options.execution;
    const CacheState cache = options.cache == CacheMode::Cold ? CacheState::Cold : CacheState::Warm;
    bench::TimedGraph graph;
    if (execution == Execution::Graph) {
        data.launch(cuda);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        graph.capture(cuda, [&](CudaExecutionView cuda) { data.launch(cuda); });
        for (int index = 0; index < options.warmup; ++index) { graph.launch(cuda); }
    } else {
        for (int index = 0; index < options.warmup; ++index) { data.launch(cuda); }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (cache == CacheState::Cold) {
        bench::flush_l2(flush, cuda);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    std::printf(
        "PROFILE entry=%s dispatch=public W=%d bucket=%s execution=%s cache=%s\n",
        options.causal ? "causal_sliding_window" : "sliding_window", options.window,
        ops::context_bucket_name(data.bucket()).data(), execution_name(execution),
        cache_name(cache));
    std::fflush(stdout);
    CUDA_CHECK(cudaProfilerStart());
    if (execution == Execution::Graph)
        graph.launch(cuda);
    else
        data.launch(cuda);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaProfilerStop());
}

} // namespace

int main(int argc, char** argv) {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("SKIP: no usable CUDA device\n");
            return 0;
        }
        const Options options = parse_options(argc, argv);
        cudaStream_t stream   = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto cuda = ninfer::bench::device_context().execution_view(stream);
        bench::L2FlushBuffer flush(kFlushBytes);

        if (options.profile) {
            Case data(options.window, options.tokens.front(), options.batches.front(),
                      options.contexts.front(), options);
            profile(data, options, flush, cuda);
            CUDA_CHECK(cudaStreamDestroy(stream));
            return 0;
        }

        std::vector<Result> results;
        for (const std::int32_t context : options.contexts) {
            for (const std::int32_t tokens : options.tokens) {
                for (const std::int32_t batch : options.batches) {
                    Case data(options.window, tokens, batch, context, options);
                    bench::TimedGraph graph;
                    std::optional<bench::measurement::BodyTimedGraph> body_graph;
                    if (options.execution != Execution::Eager) {
                        data.launch(cuda);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        const auto launch = [&](CudaExecutionView cuda) {
                            for (int call = 0; call < options.graph_calls; ++call)
                                data.launch(cuda);
                        };
                        if (options.body_timer) {
                            body_graph.emplace();
                            body_graph->capture(cuda, launch);
                        } else {
                            graph.capture(cuda, launch);
                        }
                    }
                    for (const Execution execution : {Execution::Eager, Execution::Graph}) {
                        if ((options.execution == Execution::Eager &&
                             execution != Execution::Eager) ||
                            (options.execution == Execution::Graph &&
                             execution != Execution::Graph)) {
                            continue;
                        }
                        for (const CacheState cache : {CacheState::Cold, CacheState::Warm}) {
                            if ((options.cache == CacheMode::Cold && cache != CacheState::Cold) ||
                                (options.cache == CacheMode::Warm && cache != CacheState::Warm)) {
                                continue;
                            }
                            const bool is_graph     = execution == Execution::Graph;
                            const auto nodes        = !is_graph    ? 0
                                                      : body_graph ? body_graph->body_nodes()
                                                                   : graph.nodes();
                            const char* timer_scope = !is_graph    ? "eager-launch"
                                                      : body_graph ? "gpu-body"
                                                                   : "graph-launch";
                            const auto timing =
                                is_graph && body_graph
                                    ? measure(data, execution, cache, &*body_graph, flush, cuda,
                                              options.warmup, options.repeat)
                                    : measure(data, execution, cache, &graph, flush, cuda,
                                              options.warmup, options.repeat);
                            Result result{
                                options.window,
                                options.query_heads,
                                options.kv_heads,
                                options.causal,
                                options.workload.valid_name(),
                                options.workload.length_name(),
                                data.live_columns(),
                                tokens,
                                batch,
                                context,
                                options.workload.envelope_max,
                                data.bucket(),
                                nodes,
                                timer_scope,
                                options.graph_calls,
                                execution,
                                cache,
                                data.workspace_bytes(),
                                data.useful_bytes(),
                                data.useful_flops(),
                                timing,
                            };
                            result.timing.median_us /= options.graph_calls;
                            result.timing.min_us /= options.graph_calls;
                            result.timing.p95_us /= options.graph_calls;
                            report(result);
                            results.push_back(result);
                        }
                    }
                }
            }
        }
        write_csv(options, results);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_sliding_window_attention_bench: %s\n", error.what());
        return 1;
    }
}
