#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <algorithm>

namespace ninfer::ops::detail {
namespace {
constexpr int kRows  = 248320;
constexpr int kInput = 2048;

template <class Schedule>
void launch_mma(Fp8A16Operands p, LinearBf16Output out, cudaStream_t stream) {
    using Instance = Fp8ScheduleInstance<Schedule, kInput>;
    // Keep about 16 MiB of weights active while successive token tiles reuse the rows.
    constexpr int kRowsPerWindow = 8192;
    if (p.tokens <= Schedule::kBlockTokens)
        return launch_fp8_a16_mma<Instance>(p, out, LinearIdentityEpilogue{}, stream);
    for (int first = 0; first < p.rows; first += kRowsPerWindow) {
        const Fp8A16Operands window{p.x,
                                    p.codes + std::int64_t(first) * kInput,
                                    p.scales + first,
                                    std::min(p.rows - first, kRowsPerWindow),
                                    p.k,
                                    p.tokens};
        launch_fp8_a16_mma<Instance>(window, LinearBf16Output{out.data + first, out.rows},
                                     LinearIdentityEpilogue{}, stream);
    }
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto p = fp8_a16_operands(x, w);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), kRows};
    const auto sliced = [&]<int Tokens, int Warps, int Stages>() {
        using S = Fp8ScheduleInstance<Fp8SlicedInstance<Tokens, Warps, Stages>, kInput, Tokens>;
        launch_fp8_a16_sliced_k_mma<S>(p, output, LinearIdentityEpilogue{}, stream);
    };
    if (p.tokens == 1) {
        using Gemv =
            Fp8ScheduleInstance<Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Streaming, 2, 2>,
                                kInput>;
        return launch_fp8_a16_gemv<Gemv>(p, output, LinearIdentityEpilogue{}, stream);
    }
    if (p.tokens <= 8) return sliced.template operator()<8, 4, 2>();
    if (p.tokens <= 16) return sliced.template operator()<16, 4, 2>();
    if (p.tokens <= 24) return sliced.template operator()<24, 8, 1>();
    if (p.tokens <= 32) return sliced.template operator()<32, 4, 2>();
    if (p.tokens <= 48) return sliced.template operator()<48, 4, 1>();
    if (p.tokens <= 64)
        return launch_mma<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>(p, output, stream);
    if (p.tokens <= 96)
        return launch_mma<Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>(p, output, stream);
    if (p.tokens <= 128)
        return launch_mma<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>(p, output, stream);
    launch_mma<Fp8A16MmaSchedule<64, 256, 64, 64, 32, 1, 2>>(p, output, stream);
}

bool uses_a8(int, int) { return false; }
} // namespace

const Fp8LinearShape kFp8N248320K2048{kRows, kInput, launch_a16, nullptr, uses_a8};
} // namespace ninfer::ops::detail
