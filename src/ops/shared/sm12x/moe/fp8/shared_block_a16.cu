#include "cuda_bridge.h"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/moe/fp8/fp8_block_scaled_product.cuh"
#include "shared/sm12x/moe/fp8/launch.h"

#include <limits>
#include <stdexcept>

namespace ninfer::ops::sm12x::moe {
namespace {

using namespace fp8_block;
using namespace fp8_native;
using namespace fp8_block_shared;

template <class B, int K>
using StaticK = NativeFp8ScheduleInstance<B, K>;

template <class B, int Group>
struct InputGroup : B {
    static constexpr int kInputGroup = Group;
};

// Both row warps own one complete physical N128 scale group, gate and up respectively.
struct WidePairedGuSchedule : Fp8BlockA16TmaSchedule<128, 64, 64, 64, 16, 3, 8> {
    static constexpr int kBlockRows    = 256;
    static constexpr int kWarpRows     = 128;
    static constexpr int kMmaRows      = 8;
    static constexpr int kStorageBytes = kStages * (kBlockRows + 2 * kBlockTokens) * kBlockK;
};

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

inline const std::uint8_t* weight_codes(const Weight& w) {
    return static_cast<const std::uint8_t*>(w.qdata ? w.qdata : w.payload);
}

inline bool weight_scale_is_bf16(const Weight& w) {
    return w.qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16;
}

template <class G, class D, int StaticH, int StaticI, bool Joined>
void run_sliced_float(const __nv_bfloat16* x, int tokens, int h, int i,
                      const SharedExpertWeights& weights, DeviceValidity validity, float limit,
                      __nv_bfloat16* out, WorkspaceArena& ws, int dev, cudaStream_t stream,
                      Fp8RowSharedEpilogue join) {
    auto* mid = reinterpret_cast<float*>(ws.alloc_bytes(std::size_t(i) * tokens * sizeof(float)).data);
    const Fp8BlockA16Operands<__nv_bfloat16> gu{x,
                                                weight_codes(weights.gate_up),
                                                weights.gate_up.scales,
                                                2 * i,
                                                h,
                                                tokens,
                                                weight_scale_is_bf16(weights.gate_up)};
    launch_fp8_block_sliced_k<StaticK<G, StaticH>, true>(
        gu, validity, FloatProductOutput{mid, i}, SwiGluFloatSlicedEpilogue{{limit}, validity}, dev,
        stream);

    const Fp8BlockA16Operands<float> dn{mid,
                                        weight_codes(weights.down),
                                        weights.down.scales,
                                        h,
                                        i,
                                        tokens,
                                        weight_scale_is_bf16(weights.down)};
    launch_fp8_block_sliced_k<StaticK<D, StaticI>, false>(
        dn, validity, ContiguousBf16Output{out, h}, SlicedDownEpilogue<Joined>{join, validity}, dev,
        stream);
}

template <int GateTokens, int StaticH, int StaticI, bool Joined>
void run_scaled_f16_decode(const __nv_bfloat16* x, int tokens, int h, int i,
                           const SharedExpertWeights& weights, DeviceValidity validity, float limit,
                           __nv_bfloat16* out, WorkspaceArena& ws, int dev, cudaStream_t stream,
                           Fp8RowSharedEpilogue join) {
    constexpr int kGroup      = 16;
    constexpr int kDownTokens = 16;
    const int physical        = (tokens > 16 && tokens <= 24) ? common::div_up(tokens, 8) * 8 : tokens;
    auto* values = reinterpret_cast<__half*>(ws.alloc_bytes(std::size_t(i) * physical * 2).data);
    auto* scales = reinterpret_cast<float*>(
        ws.alloc_bytes(std::size_t(i / kGroup) * physical * sizeof(float)).data);

    using G = StaticK<NativeFp8A16SlicedKSchedule<32, GateTokens, 4, 128, 1>, StaticH>;
    const Fp8BlockA16Operands<__nv_bfloat16> gu{x,
                                                weight_codes(weights.gate_up),
                                                weights.gate_up.scales,
                                                2 * i,
                                                h,
                                                tokens,
                                                weight_scale_is_bf16(weights.gate_up)};
    launch_fp8_block_sliced_k<G, true>(
        gu, validity, ScaledF16Output{values, scales, i},
        ScaledF16SlicedProductEpilogue{{limit}, physical}, dev, stream);

    using D =
        StaticK<InputGroup<Fp8BlockA16TmaSchedule<32, kDownTokens, 128, 16, 8, 2, 2>, kGroup>,
                StaticI>;
    const ScaledF16BlockOperands dn{values,
                                    weight_codes(weights.down),
                                    weights.down.scales,
                                    scales,
                                    h,
                                    i,
                                    physical,
                                    weight_scale_is_bf16(weights.down)};
    const auto maps       = scaled_f16_block_maps<D>(dn);
    using Ep              = DownEpilogue<Joined>;
    constexpr auto kernel = scaled_f16_block_tma_kernel<D, ContiguousBf16Output, Ep>;
    constexpr int bytes   = fp8_block_a16_tma_bytes<D, Ep>;
    static_assert(bytes <= 99 * 1024);
    common::prepare_shared<bytes, kernel, true>(dev);
    const int blocks = (h / D::kBlockRows) * common::div_up(tokens, D::kBlockTokens);
    kernel<<<static_cast<unsigned>(blocks), D::kThreads, bytes, stream>>>(
        maps, dn, ContiguousBf16Output{out, h}, Ep{tokens, join, validity});
    CUDA_CHECK(cudaGetLastError());
}

template <class G, class D, int StaticH, int StaticI, bool Joined>
void run_scaled_f16_tma(const __nv_bfloat16* x, int tokens, int physical, int h, int i,
                        const SharedExpertWeights& weights, DeviceValidity validity, float limit,
                        __nv_bfloat16* out, WorkspaceArena& ws, int dev, cudaStream_t stream,
                        Fp8RowSharedEpilogue join) {
    if (validity.valid_columns || validity.active_limit) {
        // Never overwrite `out` (in-place residual lives in `out` when joined).
        // Stage live tokens into workspace so TMA never reads uninitialized/NaN inactive rows.
        auto* staged = reinterpret_cast<__nv_bfloat16*>(
            ws.alloc_bytes(std::size_t(tokens) * h * sizeof(__nv_bfloat16)).data);
        stage_live_input<<<tokens, 128, 0, stream>>>(x, staged, h, tokens, validity);
        CUDA_CHECK(cudaGetLastError());
        x = staged;
    }

    constexpr int Group = G::kBlockRows / 2;
    using Product       = ScaledF16ProductEpilogue<Group>;
    auto* values = reinterpret_cast<__half*>(ws.alloc_bytes(std::size_t(i) * physical * 2).data);
    auto* scales = reinterpret_cast<float*>(
        ws.alloc_bytes(std::size_t(i / Group) * physical * sizeof(float)).data);

    using GS = StaticK<G, StaticH>;
    Fp8BlockA16Operands<__nv_bfloat16> gu{x,
                                          weight_codes(weights.gate_up),
                                          weights.gate_up.scales,
                                          2 * i,
                                          h,
                                          tokens,
                                          weight_scale_is_bf16(weights.gate_up)};
    const auto gmaps       = fp8_block_a16_tma_descriptors<GS, true>(gu);
    gu.tokens              = physical;
    constexpr auto gkernel = fp8_block_a16_tma_kernel<GS, true, ScaledF16Output, Product, true>;
    constexpr int gbytes   = fp8_block_a16_tma_bytes<GS, Product>;
    static_assert(gbytes <= 99 * 1024);
    const std::int64_t gblocks =
        std::int64_t(2 * i / GS::kBlockRows) * (physical / GS::kBlockTokens);

    using DS = StaticK<InputGroup<D, Group>, StaticI>;
    const std::int64_t dblocks = std::int64_t(h / DS::kBlockRows) * (physical / DS::kBlockTokens);
    if (gblocks > std::numeric_limits<int>::max() || dblocks > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("scaled F16 shared FFN grid exceeds CUDA grid.x");
    }

    common::prepare_shared<gbytes, gkernel, true>(dev);
    gkernel<<<static_cast<unsigned>(gblocks), GS::kThreads, gbytes, stream>>>(
        gmaps, gu, ScaledF16Output{values, scales, i}, Product{{limit}}, 0);
    CUDA_CHECK(cudaGetLastError());

    const ScaledF16BlockOperands dn{values,
                                    weight_codes(weights.down),
                                    weights.down.scales,
                                    scales,
                                    h,
                                    i,
                                    physical,
                                    weight_scale_is_bf16(weights.down)};
    const auto dmaps       = scaled_f16_block_maps<DS>(dn);
    using Ep               = DownEpilogue<Joined>;
    constexpr auto dkernel = scaled_f16_block_tma_kernel<DS, ContiguousBf16Output, Ep>;
    constexpr int dbytes   = fp8_block_a16_tma_bytes<DS, Ep>;
    static_assert(dbytes <= 99 * 1024);
    common::prepare_shared<dbytes, dkernel, true>(dev);
    dkernel<<<static_cast<unsigned>(dblocks), DS::kThreads, dbytes, stream>>>(
        dmaps, dn, ContiguousBf16Output{out, h}, Ep{tokens, join, validity});
    CUDA_CHECK(cudaGetLastError());
}

template <class Gate, class Down, bool Joined>
void run_bf16_tma(const __nv_bfloat16* x, int tokens, int h, int i,
                  const SharedExpertWeights& weights, DeviceValidity validity, float limit,
                  __nv_bfloat16* out, WorkspaceArena& ws, int dev, cudaStream_t stream,
                  Fp8RowSharedEpilogue join) {
    if (validity.valid_columns || validity.active_limit) {
        // Never overwrite `out` (in-place residual lives in `out` when joined).
        // Stage live tokens into workspace so TMA never reads uninitialized/NaN inactive rows.
        auto* staged = reinterpret_cast<__nv_bfloat16*>(
            ws.alloc_bytes(std::size_t(tokens) * h * sizeof(__nv_bfloat16)).data);
        stage_live_input<<<tokens, 128, 0, stream>>>(x, staged, h, tokens, validity);
        CUDA_CHECK(cudaGetLastError());
        x = staged;
    }

    auto* mid = reinterpret_cast<__nv_bfloat16*>(
        ws.alloc_bytes(std::size_t(tokens) * i * sizeof(__nv_bfloat16)).data);

    const Fp8BlockA16Operands<> gu{x,
                                   weight_codes(weights.gate_up),
                                   weights.gate_up.scales,
                                   2 * i,
                                   h,
                                   tokens,
                                   weight_scale_is_bf16(weights.gate_up)};
    const auto gmaps = fp8_block_a16_tma_descriptors<Gate, true>(gu);
    const SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct> act_ep{{nullptr, i, limit}};
    constexpr int gbytes       = fp8_block_a16_tma_bytes<Gate, decltype(act_ep)>;
    static_assert(gbytes <= 99 * 1024);
    const std::int64_t gblocks =
        std::int64_t(2 * i / Gate::kBlockRows) * common::div_up(tokens, Gate::kBlockTokens);

    using Ep                   = DownEpilogue<Joined>;
    constexpr int dbytes       = fp8_block_a16_tma_bytes<Down, Ep>;
    static_assert(dbytes <= 99 * 1024);
    const std::int64_t dblocks =
        std::int64_t(h / Down::kBlockRows) * common::div_up(tokens, Down::kBlockTokens);
    if (gblocks > std::numeric_limits<int>::max() || dblocks > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("BF16-mid shared FFN grid exceeds CUDA grid.x");
    }

    const auto launch_gu = [&]<bool Full>() {
        constexpr auto fn =
            fp8_block_a16_tma_kernel<Gate, Full, ContiguousBf16Output, decltype(act_ep), true>;
        common::prepare_shared<gbytes, fn, true>(dev);
        fn<<<static_cast<unsigned>(gblocks), Gate::kThreads, gbytes, stream>>>(
            gmaps, gu, ContiguousBf16Output{mid, i}, act_ep, 0);
        CUDA_CHECK(cudaGetLastError());
    };
    if (tokens % Gate::kBlockTokens == 0)
        launch_gu.template operator()<true>();
    else
        launch_gu.template operator()<false>();

    const Fp8BlockA16Operands<> dn{mid,
                                   weight_codes(weights.down),
                                   weights.down.scales,
                                   h,
                                   i,
                                   tokens,
                                   weight_scale_is_bf16(weights.down)};
    const auto dmaps = fp8_block_a16_tma_descriptors<Down, false>(dn);
    if constexpr (!Joined) {
        if (!validity.valid_columns && !validity.active_limit) {
            constexpr int id_bytes = fp8_block_a16_tma_bytes<Down, IdentityEpilogue>;
            static_assert(id_bytes <= 99 * 1024);
            const auto launch_dn = [&]<bool Full>() {
                constexpr auto fn =
                    fp8_block_a16_tma_kernel<Down, Full, ContiguousBf16Output, IdentityEpilogue,
                                             false>;
                common::prepare_shared<id_bytes, fn, true>(dev);
                fn<<<static_cast<unsigned>(dblocks), Down::kThreads, id_bytes, stream>>>(
                    dmaps, dn, ContiguousBf16Output{out, h}, IdentityEpilogue{}, 0);
                CUDA_CHECK(cudaGetLastError());
            };
            if (tokens % Down::kBlockTokens == 0)
                launch_dn.template operator()<true>();
            else
                launch_dn.template operator()<false>();
            return;
        }
    }
    constexpr auto dkernel = fp8_block_a16_tma_kernel<Down, true, ContiguousBf16Output, Ep, false>;
    common::prepare_shared<dbytes, dkernel, true>(dev);
    dkernel<<<static_cast<unsigned>(dblocks), Down::kThreads, dbytes, stream>>>(
        dmaps, dn, ContiguousBf16Output{out, h}, Ep{tokens, join, validity}, 0);
    CUDA_CHECK(cudaGetLastError());
}

template <int StaticH, int StaticI, bool Joined>
void dispatch_regime(const __nv_bfloat16* x, int tokens, int h, int i,
                     const SharedExpertWeights& weights, DeviceValidity validity, float limit,
                     __nv_bfloat16* out, WorkspaceArena& ws, int dev, cudaStream_t stream,
                     Fp8RowSharedEpilogue join) {
    if (tokens <= 2) {
        run_sliced_float<NativeFp8A16SlicedKSchedule<8, 2, 8, 128, 1>,
                         NativeFp8A16SlicedKSchedule<16, 2, 8, 128, 1>, StaticH, StaticI, Joined>(
            x, tokens, h, i, weights, validity, limit, out, ws, dev, stream, join);
        return;
    }
    if (tokens <= 8) {
        run_sliced_float<NativeFp8A16SlicedKSchedule<16, 8, 8, 128, 1>,
                         NativeFp8A16SlicedKSchedule<16, 8, 8, 128, 1>, StaticH, StaticI, Joined>(
            x, tokens, h, i, weights, validity, limit, out, ws, dev, stream, join);
        return;
    }
    const int sms = common::cached_sm_count(dev);
    if (sms > 64) {
        using Short   = Fp8BlockA16TmaSchedule<32, 16, 128, 16, 8, 3>;
        using Medium  = Fp8BlockA16TmaSchedule<64, 32, 128, 32, 16, 3>;
        using MidGate = Fp8BlockA16TmaSchedule<64, 64, 128, 32, 32, 2>;
        using MidDown = Fp8BlockA16TmaSchedule<128, 64, 128, 32, 32, 2>;
        using Wide    = Fp8BlockA16TmaSchedule<128, 128, 64, 16, 128, 3>;
        if (tokens <= 16) {
            run_bf16_tma<Short, Short, Joined>(x, tokens, h, i, weights, validity, limit, out, ws,
                                               dev, stream, join);
        } else if (tokens <= 32) {
            run_bf16_tma<Medium, Medium, Joined>(x, tokens, h, i, weights, validity, limit, out, ws,
                                                 dev, stream, join);
        } else if (tokens <= 128) {
            run_bf16_tma<MidGate, MidDown, Joined>(x, tokens, h, i, weights, validity, limit, out,
                                                   ws, dev, stream, join);
        } else {
            run_bf16_tma<Wide, Wide, Joined>(x, tokens, h, i, weights, validity, limit, out, ws,
                                             dev, stream, join);
        }
        return;
    }
    if (tokens <= 24) {
        run_scaled_f16_decode<8, StaticH, StaticI, Joined>(x, tokens, h, i, weights, validity,
                                                           limit, out, ws, dev, stream, join);
        return;
    }
    if (tokens <= 32) {
        run_scaled_f16_decode<16, StaticH, StaticI, Joined>(x, tokens, h, i, weights, validity,
                                                            limit, out, ws, dev, stream, join);
        return;
    }
    if (tokens <= 128) {
        const int physical = common::div_up(tokens, 32) * 32;
        run_scaled_f16_tma<Fp8BlockA16TmaSchedule<64, 32, 128, 32, 16, 3, 2>,
                           Fp8BlockA16TmaSchedule<64, 32, 128, 32, 16, 3, 2>, StaticH, StaticI,
                           Joined>(x, tokens, physical, h, i, weights, validity, limit, out, ws,
                                   dev, stream, join);
        return;
    }
    if (tokens <= 192) {
        const int physical = common::div_up(tokens, 64) * 64;
        run_scaled_f16_tma<Fp8BlockA16TmaSchedule<64, 64, 64, 32, 16, 3, 2>,
                           Fp8BlockA16TmaSchedule<128, 64, 64, 32, 32, 3, 2>, StaticH, StaticI,
                           Joined>(x, tokens, physical, h, i, weights, validity, limit, out, ws,
                                   dev, stream, join);
        return;
    }
    if (tokens <= 384 || tokens > 2048) {
        const int physical = common::div_up(tokens, 128) * 128;
        run_scaled_f16_tma<WidePairedGuSchedule, Fp8BlockA16TmaSchedule<128, 128, 64, 32, 32, 3, 8>,
                           StaticH, StaticI, Joined>(x, tokens, physical, h, i, weights, validity,
                                                     limit, out, ws, dev, stream, join);
        return;
    }
    const int physical = common::div_up(tokens, 128) * 128;
    run_scaled_f16_tma<Fp8BlockA16TmaSchedule<128, 128, 64, 64, 32, 2, 8>,
                       Fp8BlockA16TmaSchedule<128, 128, 64, 32, 64, 2, 8>, StaticH, StaticI,
                       Joined>(x, tokens, physical, h, i, weights, validity, limit, out, ws, dev,
                               stream, join);
}

} // namespace

void launch_fp8_shared_block_a16(const __nv_bfloat16* x, int tokens, const MoeFfnSpec& spec,
                                 const SharedExpertWeights& weights, DeviceValidity validity,
                                 __nv_bfloat16* out, WorkspaceArena& ws, int dev,
                                 cudaStream_t stream, Fp8RowSharedEpilogue join) {
    // Caller owns workspace lifetime: synchronous callers wrap in ws.scope(), while
    // concurrent aux_stream launches keep scratch live until aux_join_event completes.
    const int h       = spec.hidden;
    const int i       = spec.intermediate;
    const float limit = spec.activation.kind == MoeActivationKind::ClampedSwiGlu
                            ? spec.activation.clamp_limit
                            : 0.0F;
    const bool joined = join.routed_sum || join.shared_coeff || join.add_residual;
    auto run          = [&]<int StaticH, int StaticI>() {
        if (joined) {
            dispatch_regime<StaticH, StaticI, true>(x, tokens, h, i, weights, validity, limit, out,
                                                    ws, dev, stream, join);
        } else {
            dispatch_regime<StaticH, StaticI, false>(x, tokens, h, i, weights, validity, limit, out,
                                                     ws, dev, stream, join);
        }
    };
    if (h == 4096 && i == 1024) {
        run.template operator()<4096, 1024>();
    } else {
        run.template operator()<0, 0>();
    }
}

} // namespace ninfer::ops::sm12x::moe
