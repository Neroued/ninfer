// Cold-cache benchmark for the complete DFlash2 five-layer context state transition.

#include "core/weight.h"
#include "core/buffer.h"
#include "ninfer/ops/context_kv_materialize.h"

#include "ninfer_bench_common.h"
#include "quantized_weight.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <optional>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;

namespace {
constexpr int kLayers       = static_cast<int>(ops::kContextKVMaterializeLayers);
constexpr int kHeadDim      = 128;
constexpr int kCapacity     = 2048;
constexpr int kPackedTokens = 2 * kCapacity;

enum class Execution : std::uint8_t { Eager, Graph };

struct Options {
    int hidden = 5120;
    std::vector<int> widths{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::string counts = "full";
    std::vector<int> batches{1, 2, 3, 4, 5, 6, 7, 8};
    Execution execution     = Execution::Graph;
    int warmup              = 10;
    int repeat              = 100;
    std::size_t flush_bytes = 256ULL << 20;
};

[[noreturn]] void usage(const char* program, const char* error) {
    std::fprintf(
        stderr,
        "error: %s\nusage: %s [--hidden 2048|5120] [--widths W,...] [--batches B,...] [--counts "
        "full|one|ragged|zero] [--execution eager|graph] "
        "[--warmup N] [--repeat N] [--flush-mib N]\n",
        error, program);
    std::exit(2);
}

int parse_i32(std::string_view text, int minimum, int maximum, const char* flag) {
    const std::string value(text);
    char* end         = nullptr;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (end == value.c_str() || *end != '\0' || parsed < minimum || parsed > maximum) {
        throw std::invalid_argument(std::string("invalid ") + flag);
    }
    return static_cast<int>(parsed);
}

std::vector<int> parse_list(std::string_view text, int maximum) {
    std::vector<int> result;
    while (!text.empty()) {
        const std::size_t comma     = text.find(',');
        const std::string_view item = text.substr(0, comma);
        result.push_back(parse_i32(item, 1, maximum, "list"));
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    if (result.empty()) throw std::invalid_argument("empty --batches");
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto next = [&]() -> std::string_view {
            if (++index >= argc) usage(argv[0], "missing option value");
            return argv[index];
        };
        if (argument == "--batches") {
            options.batches = parse_list(next(), INT32_MAX);
        } else if (argument == "--hidden") {
            options.hidden = parse_i32(next(), 2048, 5120, "--hidden");
            if (options.hidden != 2048 && options.hidden != 5120)
                usage(argv[0], "--hidden expects 2048 or 5120");
        } else if (argument == "--widths") {
            options.widths = parse_list(next(), kPackedTokens);
        } else if (argument == "--counts") {
            options.counts = next();
            if (options.counts != "full" && options.counts != "one" && options.counts != "ragged" &&
                options.counts != "zero")
                usage(argv[0], "invalid --counts");
        } else if (argument == "--execution") {
            const std::string_view value = next();
            if (value == "eager")
                options.execution = Execution::Eager;
            else if (value == "graph")
                options.execution = Execution::Graph;
            else
                usage(argv[0], "--execution expects eager or graph");
        } else if (argument == "--warmup") {
            options.warmup = parse_i32(next(), 0, 10000, "--warmup");
        } else if (argument == "--repeat") {
            options.repeat = parse_i32(next(), 1, 10000, "--repeat");
        } else if (argument == "--flush-mib") {
            const int mib       = parse_i32(next(), 1, 4096, "--flush-mib");
            options.flush_bytes = static_cast<std::size_t>(mib) << 20;
        } else if (argument == "--help" || argument == "-h") {
            usage(argv[0], "help");
        } else {
            usage(argv[0], "unknown option");
        }
    }
    for (const int width : options.widths)
        if (width > kCapacity && (width != kPackedTokens || options.counts != "full" ||
                                  options.batches != std::vector{1}))
            usage(argv[0],
                  "4096 tokens require full counts and use two packed 2048-token segments");
    return options;
}

struct Fixture {
    ops::ContextKVMaterializeProfile profile;
    std::array<bench::PackedQuantizedWeight, kLayers> parents;
    std::array<DeviceBuffer, kLayers> norms;
    StateImageLayout state_layout;
    CyclicKVCacheLayout cache_layout;
    DeviceBuffer state;
    std::optional<StateImageStorage> images;
    std::array<ops::ContextKVMaterializeLayerView, kLayers> layers;
    DeviceBuffer context;
    int lane_capacity;
    DeviceBuffer positions;
    DeviceBuffer counts;
    DeviceBuffer offsets;
    DeviceBuffer direct_workspace;
    MemoryArena direct_arena;
    ops::ContextKVMaterializeExecutionEnvelope envelope{};
    std::array<int, 3> host_prefix{0, kCapacity, kPackedTokens};
    DeviceBuffer packed_prefix, packed_lengths, packed_segments;

    static std::size_t maximum_columns(const Options& options) {
        std::size_t maximum = 0;
        for (int width : options.widths)
            for (int batch : options.batches)
                if (width <= 16 || batch == 1)
                    maximum = std::max(maximum, std::size_t(width) * batch);
        return maximum;
    }

    static std::size_t workspace_capacity(const Options& options,
                                          const ops::ContextKVMaterializeProfile& profile) {
        std::size_t maximum = 0;
        for (int width : options.widths)
            for (int batch : options.batches)
                if (width <= 16 || batch == 1)
                    maximum = std::max(maximum, capacity(profile, width, batch));
        return maximum;
    }

    static std::size_t capacity(const ops::ContextKVMaterializeProfile& profile, int width,
                                int batch) {
        if (width == kPackedTokens)
            return ops::context_kv_materialize_workspace_capacity_bytes(profile, width, width, 2,
                                                                        2);
        return ops::context_kv_materialize_workspace_capacity_bytes(profile, batch, width, width);
    }

    explicit Fixture(const Options& options)
        : profile{options.hidden, kHeadDim,           options.hidden == 2048 ? 2 : 8,
                  kCapacity,      QType::Q8_G32_FP16, 1.e-6F,
                  1.e7F},
          context(
              bench::make_bf16(std::size_t(profile.hidden_size) * maximum_columns(options), 101U)),
          lane_capacity(
              std::max(maximum_columns(options) >= kPackedTokens ? 2 : 1,
                       *std::max_element(options.batches.begin(), options.batches.end()))),
          positions(ninfer::bench::device_context().device(),
                    sizeof(std::int32_t) * maximum_columns(options)),
          counts(ninfer::bench::device_context().device(), sizeof(std::int32_t) * lane_capacity),
          offsets(ninfer::bench::device_context().device(), sizeof(std::int64_t) * lane_capacity),
          direct_workspace(ninfer::bench::device_context().device(),
                           workspace_capacity(options, profile)),
          direct_arena(direct_workspace.span()) {
        StateImageBuilder builder;
        cache_layout =
            plan_cyclic_kv_cache(builder, kLayers, kCapacity, profile.kv_heads, kHeadDim);
        state_layout = builder.finish();
        state        = DeviceBuffer(ninfer::bench::device_context().device(),
                                    state_layout.image_bytes * lane_capacity);
        images.emplace(state.span(), state_layout);
        const int rows        = profile.kv_heads * kHeadDim;
        const int key_row     = profile.hidden_size == 2048 ? 2048 : 4096;
        const int value_row   = key_row + rows;
        const int parent_rows = profile.hidden_size == 2048 ? 2560 : 6144;
        for (int layer = 0; layer < kLayers; ++layer) {
            parents[static_cast<std::size_t>(layer)] =
                bench::make_row_split_weight(QType::Q8_G32_FP16, parent_rows, profile.hidden_size,
                                             profile.hidden_size, 501U + layer);
            norms[static_cast<std::size_t>(layer)] =
                bench::make_bf16(kHeadDim, 103U + layer, .8F, 1.2F);
            layers[static_cast<std::size_t>(layer)] = {
                bench::row_view(parents[static_cast<std::size_t>(layer)].weight, key_row, rows),
                bench::row_view(parents[static_cast<std::size_t>(layer)].weight, value_row, rows),
                Tensor(norms[static_cast<std::size_t>(layer)].span(), DType::BF16, {kHeadDim}),
                {},
            };
        }
    }

    void prepare(int width, int batch, const std::string& mode) {
        direct_arena.reset_peak();
        if (width == kPackedTokens) {
            width = kCapacity;
            batch = 2;
            const std::array lengths{kCapacity, kCapacity};
            std::array<int, 2> host_lengths{};
            std::vector<int> segments(kPackedTokens);
            ops::populate_ragged_host_metadata(lengths, host_prefix, host_lengths, segments);
            packed_prefix   = bench::make_buffer(sizeof(host_prefix));
            packed_lengths  = bench::make_buffer(sizeof(host_lengths));
            packed_segments = bench::make_buffer(segments.size() * sizeof(int));
            packed_prefix.copy_from_host(host_prefix.data(), packed_prefix.size());
            packed_lengths.copy_from_host(host_lengths.data(), packed_lengths.size());
            packed_segments.copy_from_host(segments.data(), packed_segments.size());
        }
        std::vector<int> host_positions(std::size_t(width) * batch), host_counts(batch);
        std::vector<std::int64_t> host_offsets(batch);
        for (int b = 0; b < batch; ++b) {
            host_counts[b] = mode == "zero"     ? 0
                             : mode == "one"    ? 1
                             : mode == "ragged" ? (std::int64_t(b) * 7 + width) % (width + 1)
                                                : width;
            host_offsets[b] =
                static_cast<std::int64_t>((lane_capacity - 1 - b) * state_layout.image_bytes);
            for (int i = 0; i < width; ++i) host_positions[std::size_t(b) * width + i] = 262140 + i;
        }
        envelope = {
            static_cast<std::uint32_t>(*std::min_element(host_counts.begin(), host_counts.end())),
            static_cast<std::uint32_t>(*std::max_element(host_counts.begin(), host_counts.end()))};
        positions.copy_from_host(host_positions.data(), host_positions.size() * 4);
        counts.copy_from_host(host_counts.data(), host_counts.size() * 4);
        offsets.copy_from_host(host_offsets.data(), host_offsets.size() * sizeof(std::int64_t));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        const CyclicKVCacheView cache(*images, cache_layout);
        const Tensor table(offsets.span(), DType::I64, {batch});
        for (int layer = 0; layer < kLayers; ++layer)
            layers[layer].cache = cache.layer_view(layer, table);
    }

    void launch(int width, int batch, CudaExecutionView cuda) {
        if (width == kPackedTokens) {
            const ops::RaggedSequenceView ragged{
                Tensor(packed_prefix.span(), DType::I32, {3}),
                Tensor(packed_lengths.span(), DType::I32, {2}),
                Tensor(packed_segments.span(), DType::I32, {width}), host_prefix};
            ops::context_kv_materialize(
                Tensor(context.span(), DType::BF16, {profile.hidden_size, width}), ragged,
                Tensor(positions.span(), DType::I32, {width}), layers, profile, direct_arena, cuda);
            return;
        }
        Tensor x(context.span(), DType::BF16, {profile.hidden_size, width, batch});
        Tensor pos(positions.span(), DType::I32, {width, batch});
        Tensor count(counts.span(), DType::I32, {batch});
        ops::context_kv_materialize(x, pos, count, layers, profile, envelope, direct_arena, cuda);
    }
};

template <class Launch>
bench::ColdTiming measure(const Options& options, Launch&& launch, bench::L2FlushBuffer& flush,
                          CudaExecutionView cuda, std::size_t* graph_nodes) {
    if (options.execution == Execution::Eager) {
        *graph_nodes = 0;
        return bench::measure_cold_launch(launch, flush, cuda, options.warmup, options.repeat);
    }
    bench::TimedGraph graph;
    graph.capture(cuda, launch);
    *graph_nodes = graph.nodes();
    return bench::measure_cold_graph(graph, flush, cuda, options.warmup, options.repeat);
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
        int device      = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        Fixture fixture(options);
        bench::L2FlushBuffer flush(options.flush_bytes);
        std::printf("# gpu=%s public=context_kv_materialize geometry=L5_K%d_N%d cache=cold "
                    "flush_mib=%zu execution=%s\n",
                    properties.name, fixture.profile.hidden_size,
                    fixture.profile.kv_heads * kHeadDim, options.flush_bytes >> 20,
                    options.execution == Execution::Graph ? "graph" : "eager");
        std::printf("layout,width,batch,columns,counts,min_count,max_count,median_us,min_us,p95_us,"
                    "nodes,workspace_bytes,workspace_peak_bytes\n");
        for (const int width : options.widths)
            for (const int batch : options.batches) {
                if (width > 16 && batch != 1) continue;
                const bool packed     = width == kPackedTokens;
                const char* layout    = packed ? "ragged" : "rectangular";
                const int eff_width   = packed ? kCapacity : width;
                const int eff_batch   = packed ? 2 : batch;
                const std::size_t col = std::size_t(eff_width) * eff_batch;
                fixture.prepare(width, batch, options.counts);
                std::size_t nodes = 0;
                if (fixture.envelope.max_count == 0) {
                    // No GPU interval exists to time. Verify the public no-op produces no
                    // capture nodes or scratch and report latency as not applicable.
                    cudaGraph_t empty = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                    fixture.launch(width, batch, cuda);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &empty));
                    CUDA_CHECK(cudaGraphGetNodes(empty, nullptr, &nodes));
                    CUDA_CHECK(cudaGraphDestroy(empty));
                    if (nodes != 0 || fixture.direct_arena.peak_used() != 0)
                        throw std::runtime_error("zero-count materialization is not empty");
                    std::printf("%s,%d,%d,%zu,%s,0,0,nan,nan,nan,0,%zu,0\n", layout, eff_width,
                                eff_batch, col, options.counts.c_str(),
                                Fixture::capacity(fixture.profile, width, batch));
                    continue;
                }
                const auto timing = measure(
                    options, [&](CudaExecutionView cuda) { fixture.launch(width, batch, cuda); },
                    flush, cuda, &nodes);
                std::printf("%s,%d,%d,%zu,%s,%u,%u,%.3f,%.3f,%.3f,%zu,%zu,%zu\n", layout, eff_width,
                            eff_batch, col, options.counts.c_str(), fixture.envelope.min_count,
                            fixture.envelope.max_count, timing.median_us, timing.min_us,
                            timing.p95_us, nodes, Fixture::capacity(fixture.profile, width, batch),
                            fixture.direct_arena.peak_used());
            }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_context_kv_materialize_bench: %s\n", error.what());
        return 1;
    }
}
