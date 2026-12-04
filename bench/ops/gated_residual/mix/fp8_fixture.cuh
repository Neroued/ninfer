#pragma once
#include "../options.h"
#include "quantized_weight.cuh"
#include "ninfer/ops/gated_residual.h"
#include "bf16_fixture.cuh"

#include <limits>

namespace ninfer::bench::hc {
struct Fp8MixWeights {
    explicit Fp8MixWeights(const Options& o)
        : total(validate_profile(o)), policy(o.policy),
          down(make_fp8_weight(o.rank, total, 6203, 2.F / std::sqrt(float(total)))),
          up(make_fp8_weight(total, o.rank, 6207, 8.F / std::sqrt(float(o.rank)))),
          inject(o.op != Op::FinalMix
                     ? make_bf16(std::size_t(kStreams) * total, 6211,
                                 -1.F / std::sqrt(float(total)), 1.F / std::sqrt(float(total)))
                     : DeviceBuffer{}),
          injection(inject.size() ? bf16_weight(inject, kStreams, total) : Weight{}) {}

    int total;
    ops::LinearPolicy policy;
    PackedQuantizedWeight down, up;
    DeviceBuffer inject;
    Weight injection;

    ops::HcFp8MixWeights block() const {
        return {{down.weight, policy}, {up.weight, policy}, injection};
    }

    ops::HcFp8FinalMixWeights final() const { return {{down.weight, policy}, {up.weight, policy}}; }

private:
    static int validate_profile(const Options& o) {
        const auto rows = std::int64_t(o.width) * kStreams;
        if (rows > std::numeric_limits<int>::max())
            throw std::invalid_argument("FP8 mixer fixture row count overflow");
        const int total = int(rows);
        const ops::LinearProfile down{QType::FP8_E4M3FN_ROW_BF16, o.rank, total, o.policy,
                                      QuantLayout::RowScale};
        const ops::LinearProfile up{QType::FP8_E4M3FN_ROW_BF16, total, o.rank, o.policy,
                                    QuantLayout::RowScale};
        if (o.op != Op::FinalMix) {
            const ops::LinearProfile injection{QType::BF16, kStreams, total,
                                               ops::LinearPolicy::A16Only, QuantLayout::Contiguous};
            (void)ops::hc_mix_workspace_capacity_bytes(ops::HcFp8MixProfile{down, up, injection}, 1,
                                                       1);
        } else {
            (void)ops::hc_mix_workspace_capacity_bytes(ops::HcFp8FinalMixProfile{down, up}, 1, 1);
        }
        return total;
    }
};

struct Fp8MixFixture {
    Fp8MixFixture(const Options& options, int tokens, const Fp8MixWeights& w)
        : weights(w), op(options.op), m(columns(tokens, options.batch)), width(options.width),
          input(make_bf16(std::size_t(w.total) * m, 6201, -1.F, 1.F)),
          output(make_zeros(std::size_t(width) * m * 2)),
          injection(op == Op::BlockMix ? make_zeros(std::size_t(kStreams) * m * 4)
                                       : DeviceBuffer{}),
          z(input.span(), DType::BF16, {width, kStreams, m}),
          x(output.span(), DType::BF16, {width, m}),
          j(injection.size() ? Tensor(injection.span(), DType::FP32, {kStreams, m}) : Tensor{}),
          capacity(op == Op::BlockMix ? ops::hc_mix_workspace_capacity_bytes(w.block(), m, m)
                                      : ops::hc_mix_workspace_capacity_bytes(w.final(), m, m)),
          scratch(make_zeros(capacity)), arena(scratch.span()) {}

    void launch(CudaExecutionView e) {
        if (op == Op::BlockMix)
            ops::hc_mix(z, weights.block(), arena, x, j, e);
        else
            ops::hc_mix(z, weights.final(), arena, x, e);
    }

    void restore(CudaExecutionView) {}

    std::size_t workspace_capacity() const { return capacity; }

    std::size_t workspace_peak() const { return arena.peak_used(); }

    const Fp8MixWeights& weights;
    Op op;
    int m, width;
    DeviceBuffer input, output, injection;
    Tensor z, x, j;
    std::size_t capacity;
    DeviceBuffer scratch;
    MemoryArena arena;
};
} // namespace ninfer::bench::hc
