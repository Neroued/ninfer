#pragma once

#include "../fixture.cuh"
#include "fp8_fixture.cuh"

namespace ninfer::bench::hc {
struct CombineMixFixture : Fixture {
    CombineMixFixture(const Options& options, int tokens, const Fp8MixWeights& w)
        : Fixture(options, tokens), previous(options.previous), final(options.final),
          weights(w.block()), last(w.final()), output(make_zeros(std::size_t(width) * m * 2)),
          injection_out(final ? DeviceBuffer{} : make_zeros(std::size_t(kStreams) * m * 4)),
          x(output.span(), DType::BF16, {width, m}),
          next(final ? Tensor{} : Tensor(injection_out.span(), DType::FP32, {kStreams, m})),
          scratch(make_buffer(final ? workspace_bytes(last) : workspace_bytes(weights))),
          arena(scratch.span()) {}

    void launch(CudaExecutionView e) {
        if (op == Op::CombineMix) {
            if (final) {
                if (previous)
                    ops::hc_combine_norm_mix(h, b, j, w, kEpsilon, last, arena, r, x, e);
                else
                    ops::hc_combine_norm_mix(h, b, w, kEpsilon, last, arena, r, x, e);
            } else if (previous)
                ops::hc_combine_norm_mix(h, b, j, w, kEpsilon, weights, arena, r, x, next, e);
            else
                ops::hc_combine_norm_mix(h, b, w, kEpsilon, weights, arena, r, x, next, e);
            return;
        }
        if (previous)
            ops::hc_combine_norm(h, b, j, w, kEpsilon, r, z, e);
        else
            ops::hc_combine_norm(h, b, w, kEpsilon, r, z, e);
        if (final)
            ops::hc_mix(z, last, arena, x, e);
        else
            ops::hc_mix(z, weights, arena, x, next, e);
    }

    template <class Weights>
    std::size_t workspace_bytes(const Weights& bound) const {
        if (op == Op::CombineMix)
            return ops::hc_combine_norm_mix_workspace_capacity_bytes(bound, m, m);
        return ops::hc_mix_workspace_capacity_bytes(bound, m, m);
    }

    std::size_t workspace_capacity() const { return arena.capacity(); }

    std::size_t workspace_peak() const { return arena.peak_used(); }

    bool previous, final;
    ops::HcFp8MixWeights weights;
    ops::HcFp8FinalMixWeights last;
    DeviceBuffer output, injection_out;
    Tensor x, next;
    DeviceBuffer scratch;
    MemoryArena arena;
};
} // namespace ninfer::bench::hc
