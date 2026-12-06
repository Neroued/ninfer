#include "fixture.cuh"
#include "mix/bf16_fixture.cuh"
#include "mix/combine_fixture.cuh"
#include "common/gpu_activity.cuh"
#include "common/roofline.h"

using namespace ninfer;
using namespace ninfer::bench;

namespace {
std::size_t mix_weight_bytes(bool final, bool fp8, int width, int rank) {
    const auto total = std::size_t(width) * hc::kStreams;
    if (fp8) return 2 * rank * total + 2 * (rank + total) + (!final ? hc::kStreams * total * 2 : 0);
    const int down_rows = hc::kRank + (!final ? hc::kStreams : 0);
    return std::size_t(hc::kWidth) * hc::kStreams * (down_rows + hc::kRank) * 2;
}

std::size_t logical_bytes(const hc::Options& options, int columns, int width) {
    const auto op        = options.op;
    const auto rank      = options.rank;
    const auto fp8_mix   = options.fp8_mix;
    const auto final     = options.final;
    const auto block     = std::size_t(width) * columns * 2;
    const auto residual  = block * hc::kStreams;
    const auto weight    = std::size_t(width) * hc::kStreams * 2;
    const auto injection = std::size_t(hc::kStreams) * columns * sizeof(float);
    switch (op) {
    case hc::Op::ExpandNorm:
        return block + 2 * residual + weight;
    case hc::Op::GroupedNorm:
        return 2 * residual + weight;
    case hc::Op::StreamMean:
        return residual + block;
    case hc::Op::Combine:
        return 2 * residual + block + injection;
    case hc::Op::CombineNorm:
        return 3 * residual + block + injection + weight;
    case hc::Op::AddNorm:
        return 3 * residual + block + weight;
    case hc::Op::CombineThenNorm:
        return 4 * residual + block + injection + weight;
    case hc::Op::AddThenNorm:
        return 4 * residual + block + weight;
    case hc::Op::CombineMix:
        return mix_weight_bytes(final, fp8_mix, width, rank) + 2 * residual + 2 * block +
               injection * (int(options.previous) + int(!final)) + weight;
    case hc::Op::CombineThenMix:
        return mix_weight_bytes(final, fp8_mix, width, rank) + 4 * residual + 2 * block +
               injection * (int(options.previous) + int(!final)) + weight;
    case hc::Op::BlockMix:
    case hc::Op::FinalMix:
        // Public operand traffic is a lower bound: private staging, repeated reads and
        // cache/writeback traffic depend on the selected implementation.
        return mix_weight_bytes(final, fp8_mix, width, rank) + residual + block +
               (!final ? injection : 0);
    }
    throw std::logic_error("unknown HC Op");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = hc::parse(argc, argv);
        measurement::hardware();
        auto& device = ninfer::bench::device_context();
        L2FlushBuffer flush(options.timing.flush_bytes);
        measurement::Csv csv(
            options.timing.csv_out,
            "alias,condition_us,previous,next,logical_bytes,logical_gb_s,bandwidth_reference_us,"
            "weight_bytes,weight_gb_s,contraction_flops,contraction_tflops");
        const auto measure = [&](int tokens, auto& f) {
            for (const auto& execution :
                 measurement::selections(options.timing.execution, "graph", "eager"))
                for (const auto& cache :
                     measurement::selections(options.timing.cache, "cold", "warm")) {
                    const auto result = measurement::measure(
                        [&](CudaExecutionView cuda) { f.launch(cuda); },
                        [&](CudaExecutionView cuda) {
                            condition_gpu(cuda, options.condition_us);
                            f.restore(cuda);
                        },
                        flush, device.execution_view(), options.timing, execution, cache);
                    measurement::Row row;
                    row.op     = hc::name(options.op);
                    row.format = hc::mixes(options.op) && options.fp8_mix ? "fp8" : "bf16";
                    row.policy =
                        hc::mixes(options.op) && options.fp8_mix
                            ? (options.policy == ops::LinearPolicy::AllowA8 ? "allow_a8" : "a16")
                            : "none";
                    row.n               = f.width;
                    row.k               = hc::mixes(options.op) ? options.rank : 0;
                    row.value_heads     = hc::kStreams;
                    row.tokens          = tokens;
                    row.batch           = options.batch;
                    row.workspace_bytes = f.workspace_capacity();
                    row.workspace_peak  = f.workspace_peak();
                    auto extra          = std::string(options.in_place ? "inplace,"
                                                      : options.restore_disjoint ? "disjoint-restored,"
                                                                                 : "disjoint,") +
                                 std::to_string(options.condition_us);
                    const int m      = hc::columns(tokens, options.batch);
                    const auto bytes = logical_bytes(options, m, f.width);
                    extra += hc::combines_mix(options.op)
                                 ? (options.previous ? ",weighted" : ",unit")
                                 : ",";
                    extra += hc::mixes(options.op) ? (options.final ? ",final" : ",block") : ",";
                    extra += ',' + std::to_string(bytes) + ',' +
                             format_metric(bytes / (result.gpu.median_us * 1000.0), 3, "") + ',' +
                             format_metric(bytes / (kRoofline.memory_gbs * 1000.0), 3, "");
                    if (hc::mixes(options.op)) {
                        const auto weights =
                            mix_weight_bytes(options.final, options.fp8_mix, f.width, options.rank);
                        // Two FLOPs per represented matrix element and column, including injection.
                        const double flops =
                            (options.fp8_mix ? double(std::size_t(f.width) * hc::kStreams *
                                                      (4 * options.rank +
                                                       (!options.final ? 2 * hc::kStreams : 0)))
                                             : double(weights)) *
                            m;
                        extra += ',' + std::to_string(weights) + ',' +
                                 format_metric(weights / (result.gpu.median_us * 1000.0), 3, "") +
                                 ',' + format_metric(flops, 0, "") + ',' +
                                 format_metric(flops / (result.gpu.median_us * 1.e6), 3, "");
                    } else
                        extra += ",,,,";
                    csv.write(row, result, execution, cache, extra);
                }
        };
        if (hc::mixes(options.op) && options.fp8_mix) {
            const hc::Fp8MixWeights weights(options);
            for (int tokens : options.tokens) {
                if (hc::combines_mix(options.op)) {
                    hc::CombineMixFixture f(options, tokens, weights);
                    measure(tokens, f);
                } else {
                    hc::Fp8MixFixture f(options, tokens, weights);
                    measure(tokens, f);
                }
            }
        } else if (hc::mixes(options.op)) {
            const hc::Bf16MixWeights weights(options.op);
            for (int tokens : options.tokens) {
                hc::Bf16MixFixture f(options, tokens, weights);
                measure(tokens, f);
            }
        } else {
            for (int tokens : options.tokens) {
                hc::Fixture f(options, tokens);
                measure(tokens, f);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
