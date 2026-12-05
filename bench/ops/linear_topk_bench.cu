#include "ninfer/ops/linear_topk.h"

#include "op_measurement.cuh"
#include "quantized_weight.cuh"

#include <array>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

constexpr int kTopK          = 16;
constexpr int kValidFullRows = 248077;

struct Profile {
    std::string_view name;
    QType qtype;
    int rows, hidden;
    bool mapped = false;
};

constexpr std::array kProfiles{
    Profile{"q8-full", QType::Q8_G32_FP16, 248320, 5120},
    Profile{"fp8-full", QType::FP8_E4M3FN_ROW_BF16, 248320, 5120},
    Profile{"q4-optimized", QType::Q4_G64_FP16, 131072, 5120, true},
    Profile{"fp8-full2048", QType::FP8_E4M3FN_ROW_BF16, 248320, 2048},
    Profile{"q4-full2048", QType::Q4_G64_FP16, 248320, 2048},
};

void run(Profile profile, const std::vector<int>& extents, const measurement::Options& options,
         L2FlushBuffer& flush, measurement::Csv& csv) {
    const auto& device = device_context();
    const auto packed  = profile.qtype == QType::FP8_E4M3FN_ROW_BF16
                             ? make_fp8_weight(profile.rows, profile.hidden)
                             : make_row_split_weight(profile.qtype, profile.rows, profile.hidden,
                                                     profile.hidden, 501U);
    const int maximum  = *std::max_element(extents.begin(), extents.end());
    auto input         = make_bf16(std::size_t(profile.hidden) * maximum, 101U);
    auto ids           = make_buffer(std::size_t(kTopK) * maximum * sizeof(std::int32_t));
    auto scores        = make_buffer(std::size_t(kTopK) * maximum * sizeof(float));
    auto id_map        = make_buffer(profile.mapped ? std::size_t(profile.rows) * sizeof(int) : 0);
    Tensor map;
    if (profile.mapped) {
        std::vector<std::int32_t> host_ids(profile.rows);
        for (int row = 0; row < profile.rows; ++row) host_ids[row] = row;
        id_map.copy_from_host(host_ids.data(), id_map.size());
        map = Tensor(id_map.span(), DType::I32, {profile.rows});
    }
    const auto capacity = ops::linear_topk_workspace_capacity_bytes(
        profile.qtype, profile.rows, profile.hidden,
        *std::min_element(extents.begin(), extents.end()), maximum);
    auto storage = make_buffer(capacity);
    MemoryArena workspace(storage.span());
    for (const int columns : extents) {
        const Tensor hidden(input.span(), DType::BF16, {profile.hidden, columns});
        Tensor out_ids(ids.span(), DType::I32, {kTopK, columns});
        Tensor out_scores(scores.span(), DType::FP32, {kTopK, columns});
        const auto launch = [&](CudaExecutionView cuda) {
            if (profile.mapped)
                ops::linear_topk(hidden, packed.weight, map, out_ids, out_scores, workspace, cuda);
            else
                ops::linear_topk(hidden, packed.weight, kValidFullRows, out_ids, out_scores,
                                 workspace, cuda);
        };
        const auto bytes = packed.model_weight_bytes() + hidden.bytes() + out_ids.bytes() +
                           out_scores.bytes() + id_map.size();
        const auto flops =
            2ULL * (profile.mapped ? profile.rows : kValidFullRows) * profile.hidden * columns;
        for (const auto& execution : measurement::selections(options.execution, "graph", "eager"))
            for (const auto& cache : measurement::selections(options.cache, "cold", "warm")) {
                workspace.reset_peak();
                const auto timing = measurement::measure(
                    launch, [](auto) {}, flush, device.execution_view(), options, execution, cache);
                measurement::Row row{.op              = "linear_topk",
                                     .format          = std::string(profile.name),
                                     .policy          = "a16",
                                     .n               = profile.rows,
                                     .k               = profile.hidden,
                                     .tokens          = columns,
                                     .workspace_bytes = capacity,
                                     .workspace_peak  = workspace.peak_used()};
                csv.write(row, timing, execution, cache,
                          std::to_string(bytes) + ',' + std::to_string(flops) + ',' +
                              format_metric(bytes / (timing.gpu.median_us * 1000), 3, "") + ',' +
                              format_metric(flops / (timing.gpu.median_us * 1.e6), 3, ""));
            }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        measurement::Options options{.warmup = 8, .repeat = 60, .cache = "cold"};
        std::string_view profile_name = "all";
        std::vector<int> columns;
        for (int i = 1; i < argc; ++i) {
            const std::string_view flag = argv[i];
            if (flag == "--help") {
                std::cout
                    << "LinearTopK public Op benchmark\n"
                       "  --profile all|q8-full|fp8-full|q4-optimized|fp8-full2048|q4-full2048\n"
                       "  --columns T[,T...] --profile-run 0|1\n"
                       "  --execution graph|eager|both --cache cold|warm|both\n"
                       "  --warmup N --repeat N --flush-mib N --csv-out PATH\n";
                return 0;
            }
            const auto value = measurement::take(argc, argv, i);
            if (flag == "--profile")
                profile_name = value;
            else if (flag == "--columns") {
                const auto values = measurement::integers(value);
                columns.insert(columns.end(), values.begin(), values.end());
            } else if (!measurement::parse(options, flag == "--profile-run" ? "--profile" : flag,
                                           value))
                throw std::invalid_argument("unknown option: " + std::string(flag));
        }
        if (options.profile && (profile_name == "all" || columns.size() != 1))
            throw std::invalid_argument("profiling requires one profile and column extent");
        if (columns.empty())
            for (int n = 1; n <= 120; ++n) columns.push_back(n);
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 0;
        }
        L2FlushBuffer flush(options.flush_bytes);
        measurement::Csv csv(options.csv_out,
                             "logical_bytes,useful_flops,logical_gb_s,useful_tflops");
        bool matched = false;
        for (const auto profile : kProfiles) {
            if (profile_name == "all" || profile.name == profile_name) {
                matched = true;
                run(profile, columns, options, flush, csv);
            }
        }
        if (!matched) throw std::invalid_argument("unknown LinearTopK profile");
    } catch (const std::exception& error) {
        std::cerr << "linear_topk benchmark: " << error.what() << '\n';
        return 1;
    }
}
