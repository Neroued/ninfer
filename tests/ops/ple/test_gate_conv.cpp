#include "conv_fixture.h"
#include "gate_fixture.h"
#include "core/decode_graph.h"
#include "ops/suite.h"

namespace {
using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::ple;

int run(int h, int t, int b, bool strided = false, bool live_zero = false, bool graph = false,
        GateSignal signal = GateSignal::Random) {
    auto& device    = cuda_environment().context;
    const auto cuda = device.execution_view();
    GateFixture g(t, b, strided ? GateLayout::OddStride : GateLayout::Packed, h);
    ConvFixture c(t, b, strided ? 1 : 0, false, h);
    g.prepare(live_zero ? GateSignal::ZeroKey : signal);
    if (live_zero) {
        // Constant magnitudes give an exact square sum. Alternating signs make
        // token/channel swaps observable in the appended BF16 words.
        for (int row = 0; row < b; ++row)
            for (int i = 0; i < g.valid[row]; ++i)
                for (int d = 0; d < h; ++d)
                    g.projected.host[g.index(g.value, d, i, row)] =
                        f32_to_bf16((i + d) % 2 ? -1.f : 1.f);
        g.projected.upload();
        cuda_synchronize();
    }
    c.prepare();
    if (live_zero) {
        c.source[1] = 0;
        upload_offsets(c.d_source, c.history.tensor, c.source);
        cuda_synchronize();
    }
    const int channels = h * C;
    auto source        = c.state_view();
    if (!strided) source.history.field.tensor.region.alignment = 16;
    // Use independent FP64 gate/conv references and also retain the actual
    // represented words to check exact history movement, including padding.
    g.launch(cuda);
    device.synchronize();
    int failures            = g.verify("gate reference");
    c.residual.host         = g.residual.host;
    c.gated.host            = g.gated.download();
    const auto record_words = g.records.download();
    for (int row = 0; row < b; ++row)
        for (int i = 0; i < g.valid[row]; ++i)
            for (int d = 0; d < channels; ++d)
                c.records.host[c.records.index(d, c.offset[row] + i, row)] =
                    record_words[g.records.index(d, g.offsets[row] + i, row)];
    c.residual.upload();
    c.gated.upload();
    c.records.upload();
    cuda_synchronize();
    c.launch(true, cuda);
    device.synchronize();
    failures += c.verify(true, "composed reference");
    auto norm        = ops::PleConvNormOutput{c.norm.tensor, epsilon, c.normalized.tensor};
    const auto bytes = ops::ple_gate_conv_add_workspace_capacity_bytes(h, t, b, true);
    DeviceBuffer scratch(device.device(), bytes);
    MemoryArena workspace(scratch.span());
    const auto call = [&](const auto& destination, Tensor& y, bool with_norm) {
        const auto launch = [&] {
            ops::ple_gate_conv_add({g.key, g.value}, g.residual.tensor, g.parameters(),
                                   c.kernel.tensor, g.batch_view(), source, destination, y,
                                   with_norm ? &norm : nullptr, workspace, cuda);
        };
        DecodeGraphExecutable executable;
        if (graph) {
            DecodeGraphDefinition definition;
            definition.capture(device.stream(), launch);
            executable.instantiate(definition);
            executable.launch(device.stream());
        } else {
            launch();
        }
        device.synchronize();
    };
    c.updated.upload();
    c.normalized.upload();
    g.records.upload();
    cuda_synchronize();
    call(g.record_view(), c.updated.tensor, true);
    const auto n = g.records.download();
    const auto y = c.updated.download(), z = c.normalized.download();
    auto untouched = g.records.host;
    std::vector<double> actual_n, ideal_n;
    for (int row = 0; row < b; ++row) {
        for (int i = 0; i < g.valid[row]; ++i) {
            for (int stream = 0; stream < C; ++stream) {
                const double gate = g.reference_gate(row, i, stream);
                double uu         = 0;
                for (int d = 0; d < h; ++d) {
                    const double v   = bf16_to_f32(g.projected.host[g.index(g.value, d, i, row)]);
                    const auto at    = c.gated.index(d, stream, i, row);
                    c.gated.host[at] = f32_to_bf16(static_cast<float>(gate * v));
                    const double u   = bf16_to_f32(c.gated.host[at]);
                    uu += u * u;
                }
                const double inverse = 1. / std::sqrt(uu / h + g.eps);
                for (int d = 0; d < h; ++d) {
                    const auto at = g.records.index(stream * h + d, g.offsets[row] + i, row);
                    actual_n.push_back(bf16_to_f32(n[at]));
                    ideal_n.push_back(value(c.gated, d, stream, i, row) * inverse *
                                      (1. + value(g.norm_conv, d, stream)));
                    untouched[at]                                                           = n[at];
                    c.records.host[c.records.index(stream * h + d, c.offset[row] + i, row)] = n[at];
                }
            }
        }
    }
    failures += verify_reduction("fused norm(rounded U)", actual_n, ideal_n, gate_criterion);
    failures += verify_exact("unwritten records", n, untouched);
    // The convolution oracle consumes represented N and independently rounded U.
    // The final norm oracle consumes the represented updated_residual words.
    c.gated.upload();
    c.records.upload();
    cuda_synchronize();
    failures += c.verify(true, "fused records", &y, &z);
    std::vector<int> live(b), dest(b);
    for (int row = 0; row < b; ++row) {
        live[row] = g.valid[row] != 0 || (live_zero && row == 1);
        dest[row] = live[row] ? c.source[row] : -1;
    }
    auto live_tensor = Tensor(c.d_valid.span(), DType::I32, {b});
    upload_i32(c.d_valid, live);
    for (bool alias : {false, true}) {
        Words separate({channels, 9, c.slots}, strided,
                       history_strides(c.slots, strided, channels));
        separate.fill(919, 1.F, true);
        separate.upload();
        auto& out   = alias ? c.history : separate;
        auto target = ops::PleConvStateView{
            history_field(out.tensor, out.device->span(), source.history.records.byte_offsets)};
        if (!strided) target.history.field.tensor.region.alignment = 16;
        c.normalized.upload();
        cuda_synchronize();
        call(ops::PleConvStateUpdate{target, live_tensor}, g.residual.tensor, alias);
        const auto actual = out.download();
        auto words        = out.host;
        std::vector<double> appended, reference;
        std::size_t first = 0;
        for (int row = 0; row < b; ++row) {
            if (!live[row]) continue;
            for (int j = 0; j < 9; ++j) {
                const int i = g.valid[row] - 9 + j;
                for (int d = 0; d < channels; ++d) {
                    const auto at = out.index(d, j, dest[row]);
                    if (i < 0) {
                        words[at] = c.history.host[c.history.index(d, 9 + i, c.source[row])];
                    } else {
                        const auto ideal = ideal_n[first + std::size_t(i) * channels + d];
                        appended.push_back(bf16_to_f32(actual[at]));
                        reference.push_back(ideal);
                        words[at] = live_zero ? f32_to_bf16(static_cast<float>(ideal)) : actual[at];
                        c.records.host[c.records.index(d, c.offset[row] + i, row)] = actual[at];
                    }
                }
            }
            first += std::size_t(g.valid[row]) * channels;
        }
        failures += verify_exact("history shift and untouched slots", actual, words);
        failures += verify_reduction("appended gate records", appended, reference, gate_criterion);
        const auto inplace_y = g.residual.download();
        const auto inplace_z = c.normalized.download();
        failures +=
            c.verify_values(alias, "direct update", &inplace_y, alias ? &inplace_z : nullptr);
        failures += out.device->verify_guards("state guards");
        g.residual.upload();
    }
    if (workspace.used() != 0 || workspace.peak_used() > bytes || (t * b <= 8 && bytes != 0))
        ++failures;
    return failures;
}
} // namespace

void add_ple_gate_conv_cases(ninfer::test::OpSuite& suite) {
    for (int h : {2048, 2560})
        for (int t = 1; t <= 8; ++t)
            for (int b = 1; b <= 4; ++b)
                suite.add("ple_gate_conv/h" + std::to_string(h) + "/t" + std::to_string(t) + "/b" +
                              std::to_string(b),
                          [=] { return run(h, t, b); });
    suite.add("ple_gate_conv/live-zero", [] { return run(2048, 2, 3, false, true); });
    suite.add("ple_gate_conv/h2048/verify-graph",
              [] { return run(2048, 16, 2, false, false, true); });
    // A zero key gives an exact gate scale while exercising strided BF16
    // operands, history aliases and inactive rows through graph replay.
    suite.add("ple_gate_conv/h2048/strided-prefill-graph",
              [] { return run(2048, 65, 3, true, false, true, GateSignal::ZeroKey); });
    suite.add("ple_gate_conv/strided-short", [] { return run(2560, 7, 1, true); });
    suite.add("ple_gate_conv/strided-prefill", [] { return run(2560, 12, 3, true); });
}
