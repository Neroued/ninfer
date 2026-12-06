#include "support.h"
#include "core/decode_graph.h"

#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test::hc {
namespace {

int run_stream_mean(int width, int columns, bool strided, bool captured = false) {
    constexpr int slot      = 2;
    const int parent_width  = strided ? 5 * width : width;
    const auto output_start = strided ? slot * width : 0;
    std::vector<std::uint16_t> input(std::size_t(width) * kStreams * columns);
    std::vector<std::uint16_t> expected(std::size_t(parent_width) * columns);
    GuardedDeviceBuffer device_input(input.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_output(expected.size() * sizeof(std::uint16_t));
    const Tensor residual(device_input.span(), DType::BF16, {width, kStreams, columns});
    const Tensor parent(device_output.span(), DType::BF16, {parent_width, columns});
    auto output          = parent.slice(0, output_start, width);
    const auto execution = cuda_environment().context.execution_view();
    const auto invoke    = [&] { ops::hc_stream_mean(residual, output, execution); };

    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (captured) {
        definition.capture(execution.stream(), invoke);
        graph.instantiate(definition);
    }

    auto label = "hc_stream_mean H=" + std::to_string(width) + " M=" + std::to_string(columns) +
                 (strided ? " slice" : " contiguous");
    std::mt19937 random(0x7042U);
    int failures = 0;
    for (int replay = 0; replay < (captured ? 2 : 1); ++replay) {
        // Bounded dyadic inputs make all four-term sums exact in FP32.
        for (auto& word : input) word = f32_to_bf16((int(random() % 2048) - 1024) / 64.0F);
        // Even/odd BF16 midpoints and cancellation that would lose data in a BF16 sum.
        const float values[3][kStreams]{
            {4.0F, 1.0F / 64, 0.0F, 0.0F},
            {-4.0F, -3.0F / 64, 0.0F, 0.0F},
            {4.0F, 1.0F / 64, -4.0F, 0.0F},
        };
        for (int d = 0; d < 3; ++d)
            for (int s = 0; s < kStreams; ++s) input[s * width + d] = f32_to_bf16(values[d][s]);
        for (int m = 0; m < columns; ++m) {
            auto* column = expected.data() + std::size_t(m) * parent_width;
            for (int d = 0; d < parent_width; ++d)
                column[d] = 0x7f80U | (1 + (d + 7 * m + replay) % 127);
        }
        device_input.copy_from_host(input.data(), device_input.bytes());
        device_output.copy_from_host(expected.data(), device_output.bytes());

        if (captured)
            graph.launch(execution.stream());
        else
            invoke();
        cuda_synchronize(execution.stream());

        for (int m = 0; m < columns; ++m) {
            const auto input_base = std::size_t(m) * kStreams * width;
            auto* result          = expected.data() + std::size_t(m) * parent_width + output_start;
            for (int d = 0; d < width; ++d) {
                double sum = 0.0;
                for (int s = 0; s < kStreams; ++s)
                    sum += double(bf16_to_f32(input[input_base + s * width + d]));
                result[d] = rounded_word(sum / kStreams);
            }
        }
        failures += verify_exact(label.c_str(),
                                 from_device<std::uint16_t>(device_output.data(), expected.size()),
                                 expected);
        failures +=
            verify_exact((label + " residual").c_str(),
                         from_device<std::uint16_t>(device_input.data(), input.size()), input);
        failures += device_output.verify_guards(label + " output");
        failures += device_input.verify_guards(label + " residual");
    }
    return failures;
}

int stream_mean_contract() {
    const auto execution = cuda_environment().default_execution;
    constexpr int width = 8, columns = 2, row_bytes = 16;
    constexpr int input_bytes = kStreams * columns * row_bytes;
    DeviceBuffer storage(execution.device(), 12 * row_bytes);
    const Tensor residual(storage.span().subspan(2 * row_bytes, input_bytes), DType::BF16,
                          {width, kStreams, columns});
    Tensor output(storage.span().subspan(10 * row_bytes, 2 * row_bytes), DType::BF16,
                  {width, columns});
    int failures      = 0;
    const auto reject = [&](const char* label, const Tensor& src, Tensor dst) {
        try {
            ops::hc_stream_mean(src, dst, execution);
            std::cerr << "hc_stream_mean accepted invalid " << label << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
    };
    for (bool change_residual : {true, false}) {
        auto src         = residual;
        auto dst         = output;
        auto& changed    = change_residual ? src : dst;
        const auto saved = changed;
        changed.dtype    = DType::FP16;
        reject("dtype", src, dst);
        changed      = saved;
        changed.data = nullptr;
        reject("null data", src, dst);
        changed.data = static_cast<std::byte*>(saved.data) + 2;
        reject("base alignment", src, dst);
        changed        = saved;
        changed.device = Device::cpu();
        reject("device", src, dst);
        changed       = saved;
        changed.ne[3] = 2;
        reject("rank", src, dst);
        changed       = saved;
        changed.ne[0] = 7;
        reject("width", src, dst);
        changed       = saved;
        changed.nb[0] = 4;
        reject("element stride", src, dst);
    }
    auto src  = residual;
    src.ne[1] = 3;
    reject("stream count", src, output);
    src       = residual;
    src.ne[2] = 0;
    reject("zero columns", src, output);
    src = residual;
    src.nb[2] += 16;
    reject("residual column stride", src, output);
    auto dst  = output;
    dst.ne[1] = 1;
    reject("column count mismatch", residual, dst);
    dst       = output;
    dst.ne[2] = 2;
    reject("output third axis", residual, dst);
    dst = output;
    for (int stride : {-row_bytes, 0, row_bytes - 2, row_bytes + 2}) {
        dst.nb[1] = stride;
        reject("output column stride", residual, dst);
    }
    dst      = output;
    dst.data = residual.data;
    reject("direct overlap", residual, dst);
    dst.data  = storage.data();
    dst.nb[1] = 10 * row_bytes;
    reject("overlap in the output bounding extent between columns", residual, dst);

    // The input ends exactly where the valid output starts.
    storage.fill(0x3f);
    ops::hc_stream_mean(residual, output, execution);
    cuda_synchronize(execution.stream());
    failures += verify_exact("hc_stream_mean adjacent disjoint buffers",
                             from_device<std::uint16_t>(output.data, width * columns),
                             std::vector<std::uint16_t>(width * columns, 0x3f3f));
    return failures;
}

} // namespace

void add_stream_mean_cases(OpSuite& suite) {
    for (int width : {2048, 2560}) {
        for (int columns : {1, 8, 64, 4096}) {
            for (bool strided : {false, true}) {
                suite.add(
                    "hc_stream_mean/h" + std::to_string(width) + "/m" + std::to_string(columns) +
                        (strided ? "/slice" : "/contiguous"),
                    [=] { return run_stream_mean(width, columns, strided); },
                    {{"width", std::to_string(width)}, {"format", "bf16"}, {"execution", "eager"}});
            }
        }
    }
    suite.add("hc_stream_mean/h2048/m2048/slice/graph",
              [] { return run_stream_mean(2048, 2048, true, true); },
              {{"width", "2048"}, {"format", "bf16"}, {"execution", "graph"}});
    suite.add("hc_stream_mean/h5120/m8/slice/graph",
              [] { return run_stream_mean(5120, 8, true, true); },
              {{"width", "5120"}, {"format", "bf16"}, {"execution", "graph"}});
    suite.add("hc_stream_mean/h8/m65536/slice", [] { return run_stream_mean(8, 65536, true); },
              {{"width", "8"}, {"format", "bf16"}, {"execution", "eager"}});
    suite.add("hc_stream_mean/contract", stream_mean_contract);
}

} // namespace ninfer::test::hc
