#include "op_measurement.cuh"
#include "common/roofline.h"
#include "common/gpu_activity.cuh"
#include "ninfer/ops/gated_rmsnorm_linear.h"
#include "ninfer/ops/paired_rmsnorm_concat.h"
#include "quantized_weight.cuh"
#include "ninfer/ops/residual_add_rmsnorm.h"

#include <optional>

using namespace ninfer;
using namespace ninfer::bench;

namespace {
void run_gated(std::string_view gate, ops::LinearPolicy policy, const std::vector<int>& columns,
               const measurement::Options& options) {
    constexpr int kHeadDim = 128, kHeads = 32, kInput = kHeadDim * kHeads, kOutput = 2048;
    const auto gate_type = gate == "gated-sigmoid" ? ops::GatedRmsNormGate::Sigmoid
                                                   : ops::GatedRmsNormGate::SiLU;
    const int maximum = *std::max_element(columns.begin(), columns.end());
    const auto weight = make_fp8_weight(kOutput, kInput);
    auto input = make_bf16(std::size_t(kInput) * maximum, 4013U);
    auto gates = make_bf16(std::size_t(kInput) * maximum, 4019U, -2.F, 2.F);
    auto gain = make_bf16(kHeadDim, 4021U, .8F, 1.2F);
    auto output = make_buffer(std::size_t(kOutput) * maximum * 2);
    const auto capacity = ops::gated_rmsnorm_linear_workspace_capacity_bytes(
        weight.weight.qtype, kOutput, kInput, kHeadDim, policy,
        *std::min_element(columns.begin(), columns.end()), maximum);
    auto storage = make_buffer(capacity);
    MemoryArena workspace(storage.span());
    Tensor w(gain.span(), DType::BF16, {kHeadDim});
    L2FlushBuffer flush(options.flush_bytes);
    measurement::Csv csv(options.csv_out, "logical_bytes,useful_flops,activation_staging_bytes");
    for (int tokens : columns) {
        const Tensor x(input.span(), DType::BF16, {kHeadDim, kHeads, tokens});
        const Tensor z(gates.span(), DType::BF16, {kHeadDim, kHeads, tokens});
        Tensor y(output.span(), DType::BF16, {kOutput, tokens});
        const auto launch = [&](CudaExecutionView e) {
            ops::gated_rmsnorm_linear(x, w, z, 1.e-5F, gate_type, weight.weight, y, policy,
                                       workspace, e);
        };
        const auto bytes = weight.model_weight_bytes() + x.bytes() + z.bytes() + w.bytes() +
                           y.bytes();
        const auto flops = 2ULL * kOutput * kInput * tokens;
        const bool a8 = ops::linear_workspace_capacity_bytes(
            weight.weight.qtype, kOutput, kInput, policy, tokens, tokens) != 0;
        const auto scratch = a8 ? 2ULL * (kInput + sizeof(float)) * tokens
                                : 4ULL * kInput * tokens;
        for (const auto& execution : measurement::selections(options.execution, "graph", "eager"))
            for (const auto& cache : measurement::selections(options.cache, "cold", "warm")) {
                workspace.reset_peak();
                const auto timing = measurement::measure(
                    launch, [](auto e) { condition_gpu(e, 200); }, flush,
                    device_context().execution_view(), options, execution, cache);
                measurement::Row row{.op = std::string(gate),
                                     .format = "fp8",
                                     .policy = policy == ops::LinearPolicy::AllowA8 ? "allow-a8"
                                                                                    : "a16",
                                     .n = kOutput,
                                     .k = kInput,
                                     .value_heads = kHeads,
                                     .tokens = tokens,
                                     .workspace_bytes = capacity,
                                     .workspace_peak = workspace.peak_used()};
                csv.write(row, timing, execution, cache,
                          std::to_string(bytes) + ',' + std::to_string(flops) + ',' +
                              std::to_string(scratch));
            }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        measurement::Options timing;
        std::string_view op = "paired";
        auto policy = ops::LinearPolicy::AllowA8;
        bool alias = false;
        int d = 4096, calls = 1;
        std::vector<int> columns{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
        for (int i = 1; i < argc; ++i) {
            const std::string_view flag = argv[i];
            if (flag == "--help") {
                std::cout << "Fused normalization public Op benchmark\n"
                             "  --op paired|residual|gated-sigmoid|gated-silu --columns M[,M...]\n"
                             "  --dim D --calls N (paired and residual)\n"
                             "  --policy a16|allow-a8 (gated FP8, 2048x4096, head_dim=128)\n"
                             "  --alias disjoint|inplace (residual only)\n";
                measurement::help();
                return 0;
            }
            const auto value = measurement::take(argc, argv, i);
            if (flag == "--op") {
                if (value != "paired" && value != "residual" && value != "gated-sigmoid" &&
                    value != "gated-silu")
                    throw std::invalid_argument("unknown Op");
                op = value;
            } else if (flag == "--policy") {
                if (value != "a16" && value != "allow-a8")
                    throw std::invalid_argument("policy: a16|allow-a8");
                policy = value == "a16" ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA8;
            } else if (flag == "--dim")
                d = measurement::integer(value);
            else if (flag == "--alias") {
                if (value != "disjoint" && value != "inplace")
                    throw std::invalid_argument("alias: disjoint|inplace");
                alias = value == "inplace";
            } else if (flag == "--columns")
                columns = measurement::integers(value);
            else if (flag == "--calls")
                calls = measurement::integer(value);
            else if (!measurement::parse(timing, flag, value))
                throw std::invalid_argument("unknown option");
        }
        if (op == "gated-sigmoid" || op == "gated-silu") {
            if (alias || calls != 1)
                throw std::invalid_argument("gated RMSNorm Linear requires disjoint output and one call");
            measurement::hardware();
            run_gated(op, policy, columns, timing);
            return 0;
        }
        const bool paired = op == "paired";
        if (calls > 1 && timing.cache != "warm")
            throw std::invalid_argument("--calls > 1 requires --cache warm");
        if (alias && (paired || calls != 1))
            throw std::invalid_argument("inplace requires one residual call");
        measurement::hardware();
        L2FlushBuffer flush(timing.flush_bytes);
        measurement::Csv csv(timing.csv_out,
                             "semantic_bytes,logical_gb_s,bandwidth_reference_us,calls,alias");
        for (int m : columns) {
            const auto count = std::size_t(d) * m;
            auto x = make_bf16(count, 3901, -2.F, 2.F), y = make_bf16(count, 3903, -1.F, 1.F),
                 gx = make_bf16(d, 3907, -1.F, 1.F), gy = make_bf16(d, 3909, -1.F, 1.F),
                 out = make_zeros(count * (paired ? 4 : 2)), residual = make_zeros(count * 2);
            auto enabled = make_zeros(std::size_t(m) * sizeof(int));
            const std::vector<int> host_enabled(m, 1);
            CUDA_CHECK(cudaMemcpy(enabled.data(), host_enabled.data(),
                                  host_enabled.size() * sizeof(int), cudaMemcpyHostToDevice));
            Tensor tx(x.span(), DType::BF16, {d, m}), ty(y.span(), DType::BF16, {d, m}),
                wx(gx.span(), DType::BF16, {d}), wy(gy.span(), DType::BF16, {d}),
                mask(enabled.span(), DType::I32, {m}),
                result(out.span(), DType::BF16, {paired ? 2 * d : d, m}),
                r(alias ? x.span() : residual.span(), DType::BF16, {d, m});
            std::optional<SavedBuffer> saved;
            if (alias) saved.emplace(x);
            const auto launch = [&](CudaExecutionView e) {
                for (int i = 0; i < calls; ++i)
                    if (paired)
                        ops::paired_rmsnorm_concat(tx, ty, wx, wy, mask, 1.e-5F, result, e);
                    else
                        ops::residual_add_rmsnorm(tx, ty, wx, 1.e-5F, r, result, e);
            };
            for (const auto& execution :
                 measurement::selections(timing.execution, "graph", "eager"))
                for (const auto& cache : measurement::selections(timing.cache, "cold", "warm")) {
                    auto measured = measurement::measure(
                        launch,
                        [&](auto e) {
                            if (saved) saved->restore(e);
                            condition_gpu(e, 200);
                        },
                        flush, device_context().execution_view(), timing, execution, cache);
                    for (auto* time : {&measured.gpu, &measured.host}) {
                        time->median_us /= calls;
                        time->min_us /= calls;
                        time->p95_us /= calls;
                    }
                    measured.kernels /= calls;
                    measurement::Row row;
                    row.op           = paired ? "paired_rmsnorm_concat" : "residual_add_rmsnorm";
                    row.format       = "bf16";
                    row.n            = d;
                    row.tokens       = m;
                    const auto bytes = count * 8 + d * (paired ? 4 : 2) + (paired ? m * 4 : 0);
                    csv.write(
                        row, measured, execution, cache,
                        std::to_string(bytes) + "," +
                            format_metric(bytes / (measured.gpu.median_us * 1000), 3, "") + "," +
                            format_metric(bytes / (kRoofline.memory_gbs * 1000), 3, "") + "," +
                            std::to_string(calls) + "," + (alias ? "inplace" : "disjoint"));
                }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
