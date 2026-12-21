#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/moe/fp8/launch.h"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_a16_tma.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

__global__ void stage_live_input(const __nv_bfloat16* input, __nv_bfloat16* dense, int hidden,
                                 int tokens, DeviceValidity validity) {
    const int t      = blockIdx.x;
    const bool valid = validity.is_valid(t, tokens);
    for (int i = threadIdx.x; i < hidden / 8; i += blockDim.x) {
        const auto offset = std::int64_t(t) * hidden + i * 8;
        common::store_vec(dense + offset,
                          valid ? common::load_vec<uint4>(input + offset) : uint4{});
    }
}

// Use the native block-scale contraction directly. The MoE operator owns
// the storage and does not need a linear plan or an occupancy probe.
template <class S, bool Gate, class Epilogue>
void project(const __nv_bfloat16* input, const Weight& weight, int rows, int k, int tokens,
             __nv_bfloat16* output, Epilogue epilogue, int dev, cudaStream_t stream) {
    using namespace fp8_block;
    const Fp8BlockA16Operands<> p{
        input,
        static_cast<const std::uint8_t*>(weight.qdata ? weight.qdata : weight.payload),
        weight.scales,
        rows,
        k,
        tokens,
        weight.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16};
    const auto maps     = fp8_block_a16_tma_descriptors<S, Gate>(p);
    constexpr int bytes = fp8_block_a16_tma_bytes<S, Epilogue>;
    const int grid      = (rows / S::kBlockRows) * common::div_up(tokens, S::kBlockTokens);
    const auto launch   = [&]<bool Full>() {
        constexpr auto kernel =
            fp8_block_a16_tma_kernel<S, Full, ContiguousBf16Output, Epilogue, Gate>;
        common::prepare_shared<bytes, kernel, true>(dev);
        kernel<<<grid, S::kThreads, bytes, stream>>>(maps, p, {output, Gate ? rows / 2 : rows},
                                                       epilogue, 0);
        CUDA_CHECK(cudaGetLastError());
    };
    if (tokens % S::kBlockTokens == 0)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

} // namespace

void launch_fp8_shared_block_a16(const __nv_bfloat16* x, int tokens, const MoeFfnSpec& spec,
                                 const SharedExpertWeights& weights, DeviceValidity validity,
                                 __nv_bfloat16* mid, __nv_bfloat16* out, int dev,
                                 cudaStream_t stream) {
    const int h = spec.hidden, i = spec.intermediate;
    if (validity.valid_columns || validity.active_limit) {
        // The down output is idle until gate-up finishes on this stream.
        // Stage only readable rows before using a dense TMA descriptor.
        stage_live_input<<<tokens, 128, 0, stream>>>(x, out, h, tokens, validity);
        CUDA_CHECK(cudaGetLastError());
        x = out;
    }
    const float limit = spec.activation.kind == MoeActivationKind::ClampedSwiGlu
                            ? spec.activation.clamp_limit
                            : 0.F;
    const SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct> activation{{nullptr, i, limit}};
    auto run = [&]<class Gate, class Down>() {
        project<Gate, true>(x, weights.gate_up, 2 * i, h, tokens, mid, activation, dev, stream);
        project<Down, false>(mid, weights.down, h, i, tokens, out, IdentityEpilogue{}, dev, stream);
    };
    using namespace fp8_block;
    using Short   = Fp8BlockA16TmaSchedule<32, 16, 128, 16, 8, 3>;
    using Medium  = Fp8BlockA16TmaSchedule<64, 32, 128, 32, 16, 3>;
    using MidGate = Fp8BlockA16TmaSchedule<64, 64, 128, 32, 32, 2>;
    using MidDown = Fp8BlockA16TmaSchedule<128, 64, 128, 32, 32, 2>;
    using Wide    = Fp8BlockA16TmaSchedule<128, 128, 64, 16, 128, 3>;
    const int sms = common::cached_sm_count(dev);
    if (tokens <= 16) {
        run.template operator()<Short, Short>();
    } else if (tokens <= 32) {
        if (sms <= 64 && (2 * i / 64) < sms) {
            run.template operator()<Short, Medium>();
        } else {
            run.template operator()<Medium, Medium>();
        }
    } else if (tokens <= 128) {
        if (sms <= 64 && tokens <= 64 &&
            ((2 * i / 64) * common::div_up(tokens, 64) < sms ||
             (h / 128) * common::div_up(tokens, 64) < sms)) {
            run.template operator()<Medium, Medium>();
        } else {
            run.template operator()<MidGate, MidDown>();
        }
    } else {
        run.template operator()<Wide, Wide>();
    }
}

} // namespace ninfer::ops::sm12x::moe
