#pragma once

#include "../fixture.cuh"
#include "fp8_fixture.cuh"

namespace ninfer::bench::hc {
struct CombineMixFixture : Fixture {
    CombineMixFixture(const Options& options, int tokens, const Fp8MixWeights& w)
        : Fixture(options, tokens), weights(w.block()),
          output(make_zeros(std::size_t(width) * m * 2)),
          injection_out(make_zeros(std::size_t(kStreams) * m * 4)),
          x(output.span(), DType::BF16, {width, m}),
          next(injection_out.span(), DType::FP32, {kStreams, m}),
          scratch(make_buffer(op == Op::CombineMix
                                  ? ops::hc_combine_norm_mix_workspace_capacity_bytes(weights, m, m)
                                  : ops::hc_mix_workspace_capacity_bytes(weights, m, m))),
          arena(scratch.span()) {}

    void launch(CudaExecutionView e) {
        if (op == Op::CombineMix)
            return ops::hc_combine_norm_mix(h, b, j, w, kEpsilon, weights, arena, r, x, next, e);
        ops::hc_combine_norm(h, b, j, w, kEpsilon, r, z, e);
        ops::hc_mix(z, weights, arena, x, next, e);
    }

    std::size_t workspace_capacity() const { return arena.capacity(); }

    std::size_t workspace_peak() const { return arena.peak_used(); }

    ops::HcFp8MixWeights weights;
    DeviceBuffer output, injection_out;
    Tensor x, next;
    DeviceBuffer scratch;
    MemoryArena arena;
};
} // namespace ninfer::bench::hc
