#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/types.h"
#include "common/moe/bucket_hash.h"
#if defined(__CUDACC__)
#include "shared/cuda/primitives/quant/csf32.cuh"
#endif

#include <climits>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

inline bool per_assignment_input(const ExpertActivationCalibration& cal) noexcept {
    return cal.gate_up_scales != nullptr && cal.gate_up_count > 1;
}

struct DeviceValidity {
    const std::int32_t* valid_columns = nullptr;
    std::int32_t tokens_per_row       = 1;
    const std::uint32_t* active_dev   = nullptr;

#if defined(__CUDACC__)
    __device__ __forceinline__ std::int32_t live_tokens(std::int32_t cap) const noexcept {
        if (!active_dev) { return cap; }
        const std::uint32_t a = *active_dev;
        return a < static_cast<std::uint32_t>(cap) ? static_cast<std::int32_t>(a) : cap;
    }

    __device__ __forceinline__ bool is_valid(std::int32_t t, std::int32_t cap) const noexcept {
        if (t >= live_tokens(cap)) { return false; }
        if (!valid_columns) { return true; }
        const std::int32_t row = t / tokens_per_row;
        const std::int32_t col = t % tokens_per_row;
        return col < valid_columns[row];
    }
#endif
};

inline DeviceValidity make_device_validity(const MoeExecOptions& opts) noexcept {
    return DeviceValidity{
        opts.validity.valid_columns.data
            ? static_cast<const std::int32_t*>(opts.validity.valid_columns.data)
            : nullptr,
        opts.validity.tokens_per_row,
        opts.active_tokens_dev,
    };
}

struct DeviceSubset {
    ExpertSubsetKind kind       = ExpertSubsetKind::All;
    const std::uint32_t* mask   = nullptr;
    std::uint32_t token_offset  = 0;

#if defined(__CUDACC__)
    __device__ __forceinline__ bool selects(std::int32_t expert_id,
                                            std::int32_t token_idx) const noexcept {
        if (expert_id < 0) { return false; }
        switch (kind) {
        case ExpertSubsetKind::All:
            return true;
        case ExpertSubsetKind::None:
            return false;
        case ExpertSubsetKind::MaskOnes:
            return mask[expert_id] != 0U;
        case ExpertSubsetKind::MaskZeros:
            return mask[expert_id] == 0U;
        case ExpertSubsetKind::BucketMask32: {
            const std::uint32_t b =
                common::moe_bucket32(token_offset + static_cast<std::uint32_t>(token_idx),
                                     static_cast<std::uint32_t>(expert_id));
            return ((mask[expert_id] >> b) & 1U) != 0U;
        }
        }
        return false;
    }
#endif
};

inline DeviceSubset make_device_subset(const ExpertSubset& subset,
                                                std::uint32_t global_token_offset) noexcept {
    return DeviceSubset{
        subset.kind,
        subset.mask.data ? static_cast<const std::uint32_t*>(subset.mask.data) : nullptr,
        global_token_offset,
    };
}

#if defined(__CUDACC__)
__device__ __forceinline__ std::uint32_t resolve_physical_slot(const ExpertMatrixDeviceView& bank,
                                                               std::int32_t expert) noexcept {
    if (expert < 0) { return bank.physical_count; }
    return bank.expert_indices ? bank.expert_indices[expert] : static_cast<std::uint32_t>(expert);
}

struct ResolvedExpertMatrix {
    const std::byte* codes  = nullptr;
    const std::byte* high   = nullptr;
    const std::byte* scales = nullptr;
    float matrix_scale      = 1.0F;
    Csf32ScaleView csf{};
    bool valid              = false;
};

__device__ __forceinline__ ResolvedExpertMatrix
resolve_expert_matrix(const ExpertMatrixDeviceView& view, std::int32_t logical_expert) noexcept {
    ResolvedExpertMatrix out;
    if (logical_expert < 0) { return out; }
    std::uint64_t phys   = static_cast<std::uint64_t>(logical_expert);
    std::uint64_t offset = 0;
    const bool indexed   = (view.offsets != nullptr);
    if (indexed) {
        offset = view.offsets[logical_expert];
        if (offset == kExpertAbsentOffset) { return out; }
    } else if (view.expert_indices != nullptr) {
        const std::uint32_t idx = view.expert_indices[logical_expert];
        if (idx == UINT32_MAX) { return out; }
        phys = static_cast<std::uint64_t>(idx);
    }

    out.codes = view.codes + (indexed ? offset : (phys * view.code_stride));
    if (view.high) {
        out.high = view.high + (indexed ? offset : (phys * view.high_stride));
    }
    if (view.scales) {
        out.scales = view.scales + (indexed ? offset : (phys * view.scale_stride));
    }
    if (view.matrix_scales) {
        out.matrix_scale = view.matrix_scales[phys * view.matrix_scale_stride];
    }
    if (view.layout == QuantLayout::Csf32) {
        out.csf = common::csf32_dev::expert_csf_view(view.csf, phys);
    }
    out.valid = true;
    return out;
}

__device__ __forceinline__ float
resolve_activation_divisor(const ExpertActivationCalibration& cal, bool is_down,
                           std::int32_t logical_expert) noexcept {
    const float* arr = is_down ? cal.down_scales : cal.gate_up_scales;
    const auto count = is_down ? cal.down_count : cal.gate_up_count;
    const float value = arr ? arr[count > 1 ? logical_expert : 0]
                            : (is_down ? cal.down_scalar : cal.gate_up_scalar);
    return value > 0.0F && isfinite(value) ? value : 1.0F;
}

// An explicit packet divisor applies only to a shared token encoding.
__device__ __forceinline__ float
resolve_gate_up_input_divisor(float explicit_div, const ExpertActivationCalibration& cal,
                              std::int32_t logical_expert) noexcept {
    if (cal.gate_up_count <= 1 && explicit_div > 0.0F && isfinite(explicit_div)) {
        return explicit_div;
    }
    return resolve_activation_divisor(cal, false, logical_expert);
}

// Keep the original factors for the exceptional path. A subnormal product
// can lose significant bits even when its reciprocal is a normal float.
struct Nvfp4Rescale {
    float act, weight;
    bool mul;
    float alpha;
    bool fast;

    __device__ __forceinline__ static bool normal(float v) {
        return isfinite(v) && fabsf(v) >= 0x1p-126F;
    }

    __device__ __forceinline__ Nvfp4Rescale(float a, float w, bool is_mul)
        : act(a), weight(w), mul(is_mul) {
        const float product = a * w;
        alpha = mul ? w / a : 1.0F / product;
        fast = (mul || normal(product)) && normal(alpha);
    }

    __device__ __forceinline__ bool can_weight(float weighted, float coeff) const {
        return fast && (normal(weighted) || coeff == 0.0F);
    }

    __device__ __forceinline__ float wide(float v, float coeff = 1.0F) const {
        // The FP64 factor is shared by all lanes' accumulator fragments.
        const double a = act, w = weight;
        const double factor = mul ? w / a : 1.0 / (a * w);
        return static_cast<float>(static_cast<double>(v) * factor * static_cast<double>(coeff));
    }

    __device__ __forceinline__ float operator()(float v) const {
        return __builtin_expect(fast, true) ? v * alpha : wide(v);
    }
};

// High-precision FP64 widened rescaling when combining extreme finite NVFP4 factors.
__device__ __forceinline__ float scale_wide_f32(float v, float a, float b, float c = 1.0F) noexcept {
    const float prod = (a * b) * c;
    if (__builtin_expect(isfinite(prod) && (prod != 0.0F || a == 0.0F || b == 0.0F || c == 0.0F),
                         true)) {
        return v * prod;
    }
    return static_cast<float>(static_cast<double>(v) * static_cast<double>(a) *
                              static_cast<double>(b) * static_cast<double>(c));
}

// Wraps a single Weight (e.g. Shared Expert) as a 1-expert ExpertMatrixDeviceView so every
// quantized kernel family serves shared experts without duplicating format decoders.
__host__ inline ExpertMatrixDeviceView single_weight_as_expert_view(const Weight& w) noexcept {
    ExpertMatrixDeviceView v{};
    v.codes         = static_cast<const std::byte*>(w.qdata ? w.qdata : w.payload);
    v.high          = static_cast<const std::byte*>(w.qhigh);
    v.scales        = static_cast<const std::byte*>(w.scales);
    v.format        = w.qtype;
    v.layout        = w.layout;
    v.physical_count = 1;
    v.csf.first     = w.csf;
    return v;
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::sm12x::moe
