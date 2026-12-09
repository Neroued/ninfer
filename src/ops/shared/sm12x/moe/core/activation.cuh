#pragma once

#include "ninfer/ops/moe/types.h"
#include "ops/shared/cuda/primitives/math.cuh"

#include <cfloat>
#include <cmath>

namespace ninfer::ops::sm12x::moe {

struct SwiGluAct {
    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        return common::silu(gate) * up;
    }
};

struct ClampedSwiGluAct {
    float limit = 0.0F;

    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        return common::silu(fminf(gate, limit)) * fmaxf(-limit, fminf(up, limit));
    }
};

struct SoftcappedSwiGluAct {
    float gate_cap     = 1.0F;
    float up_cap       = 1.0F;
    float gate_inv     = 1.0F;
    float up_inv       = 1.0F;

    __host__ explicit SoftcappedSwiGluAct(float gc, float uc) noexcept
        : gate_cap(gc), up_cap(uc), gate_inv(safe_inv(gc)), up_inv(safe_inv(uc)) {}

    __host__ static float safe_inv(float cap) noexcept {
        const float v = 1.0F / cap;
        return (v >= FLT_MIN && v <= FLT_MAX) ? v : 0.0F;
    }

    __device__ __forceinline__ static float apply_cap(float raw, float cap, float inv) noexcept {
        const float arg = inv ? (raw * inv) : __fdiv_rn(raw, cap);
        float bounded;
        asm("tanh.approx.f32 %0, %1;" : "=f"(bounded) : "f"(arg));
        return fabsf(arg) < 0x1p-12F ? raw : (cap * bounded);
    }

    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        const float z   = common::exp2_approx(-fabsf(gate) * common::kLog2E);
        const float sig = (gate >= 0.0F ? 1.0F : z) * common::rcp_approx_ftz(1.0F + z);
        return (apply_cap(gate, gate_cap, gate_inv) * sig) * apply_cap(up, up_cap, up_inv);
    }
};

struct GeGluAct {
    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        constexpr float kSqrt2OverPi = 0.79788456080286535588F;
        const float inner            = kSqrt2OverPi * (gate + 0.044715F * gate * gate * gate);
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
        return (0.5F * gate * (1.0F + t)) * up;
    }
};

struct Relu2Act {
    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        const float r = gate > 0.0F ? gate : 0.0F;
        return (r * r) * up;
    }
};

template <class Fn>
inline void dispatch_moe_activation(const MoeActivationSpec& spec, Fn&& fn) {
    switch (spec.kind) {
    case MoeActivationKind::SwiGlu:
        fn(SwiGluAct{});
        return;
    case MoeActivationKind::ClampedSwiGlu:
        fn(ClampedSwiGluAct{spec.clamp_limit});
        return;
    case MoeActivationKind::SoftcappedSwiGlu:
        fn(SoftcappedSwiGluAct{spec.gate_softcap, spec.up_softcap});
        return;
    case MoeActivationKind::GeGlu:
        fn(GeGluAct{});
        return;
    case MoeActivationKind::Relu2:
        fn(Relu2Act{});
        return;
    }
}

} // namespace ninfer::ops::sm12x::moe
