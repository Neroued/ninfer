#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/bf16/bf16_cpasync_mma.cuh"
#include "shared/sm12x/linear/bf16/bf16_gemv.cuh"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/bf16/bf16_sliced_k.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_swiglu_small(std::uint32_t id, const Bf16LaunchArgs& a, float clamp_limit) {
    const int half_rows = a.m / 2;
    const ContiguousBf16Output out{a.out, half_rows};

    auto go_gemv = [&]<GemmKernelSpec Spec>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_bf16_gemv_simt<Spec, true>(
                a.x, a.w, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.m, a.k, a.n,
                a.sched.k_phase_stride, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<GemmKernelSpec Spec>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            // Use four K warps on wider token strips. This doubles the
            // number of reductions that fit on an SM for the short gate.
            if constexpr (Spec.tile.m == 16 && Spec.warp.k_warps == 8) {
                if (a.k == 1024) {
                    constexpr auto fixed = [] {
                        auto s = Spec;
                        if (s.tile.n >= 16) { s.warp.k_warps = 4; }
                        s.static_k = 1024;
                        return s;
                    }();
                    launch_bf16_sliced_k_mma<fixed, true>(
                        a.x, a.w, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.sched, a.m, a.k,
                        a.n, a.device_id, a.stream);
                    return;
                }
            }
            launch_bf16_sliced_k_mma<Spec, true>(
                a.x, a.w, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.sched, a.m, a.k, a.n,
                a.device_id, a.stream);
        });
        return true;
    };
    auto go_cpasync = [&]<GemmKernelSpec Spec>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_bf16_cpasync_mma<Spec, true>(
                a.x, a.w, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.split_partials, a.sched,
                a.m, a.k, a.n, a.device_id, a.stream);
        });
        return true;
    };

    switch (id) {
    case kBf16Gemv_R16_RPW4_KW1: return go_gemv.template operator()<kSpecGemv_R16_RPW4_KW1>();
    case kBf16Gemv_R4_KW4_V8:    return go_gemv.template operator()<kSpecGemv_R4_KW4_V8>();
    case kBf16Gemv_R2_KW4_V8:    return go_gemv.template operator()<kSpecGemv_R2_KW4_V8>();
    case kBf16Gemv_R2_KW4_V16:   return go_gemv.template operator()<kSpecGemv_R2_KW4_V16>();

    case kBf16Simt_R16_RPW4_T2:  return go_gemv.template operator()<kSpecSimt_R16_RPW4_T2>();
    case kBf16Simt_R16_RPW4_T3:  return go_gemv.template operator()<kSpecSimt_R16_RPW4_T3>();
    case kBf16Simt_R16_RPW4_T4:  return go_gemv.template operator()<kSpecSimt_R16_RPW4_T4>();
    case kBf16Simt_R4_T2_KW2:    return go_gemv.template operator()<kSpecSimt_R4_T2_KW2>();
    case kBf16Simt_R4_T4_KW2:    return go_gemv.template operator()<kSpecSimt_R4_T4_KW2>();

    case kBf16Sliced_16x8_KW16:    return go_sk.template operator()<kSpecSliced_16x8_KW16>();
    case kBf16Sliced_16x8_KW8:     return go_sk.template operator()<kSpecSliced_16x8_KW8>();
    case kBf16Sliced_16x16_KW4:    return go_sk.template operator()<kSpecSliced_16x16_KW4>();
    case kBf16Sliced_16x16_KW4_K64: return go_sk.template operator()<kSpecSliced_16x16_KW4_K64>();
    case kBf16Sliced_16x16_KW8:    return go_sk.template operator()<kSpecSliced_16x16_KW8>();
    case kBf16Sliced_16x32_KW8:    return go_sk.template operator()<kSpecSliced_16x32_KW8>();
    case kBf16Sliced_32x8_KW4:     return go_sk.template operator()<kSpecSliced_32x8_KW4>();
    case kBf16Sliced_32x16_KW4:    return go_sk.template operator()<kSpecSliced_32x16_KW4>();
    case kBf16Sliced_32x32_KW4:    return go_sk.template operator()<kSpecSliced_32x32_KW4>();
    case kBf16Sliced_64x32_KW8:    return go_sk.template operator()<kSpecSliced_64x32_KW8>();

    case kBf16CpAsync_16x16_K64:  return go_cpasync.template operator()<kSpecCpAsync_16x16_K64>();
    case kBf16CpAsync_32x16_K64:  return go_cpasync.template operator()<kSpecCpAsync_32x16_K64>();
    case kBf16CpAsync_32x32_K128: return go_cpasync.template operator()<kSpecCpAsync_32x32_K128>();
    case kBf16CpAsync_32x64_K256: return go_cpasync.template operator()<kSpecCpAsync_32x64_K256>();
    case kBf16CpAsync_64x32_K64:  return go_cpasync.template operator()<kSpecCpAsync_64x32_K64>();
    case kBf16CpAsync_64x64_K64:  return go_cpasync.template operator()<kSpecCpAsync_64x64_K64>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
