#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/types.h"
#include "common/moe/bucket_hash.h"
#if defined(__CUDACC__)
#include "pdl.cuh"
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
    std::int32_t stride_per_row       = 1;
    std::uint32_t active_offset       = 0;
    const std::int32_t* active_limit  = nullptr;

#if defined(__CUDACC__)
    __device__ __forceinline__ std::int32_t live_tokens(std::int32_t cap) const noexcept {
        if (!active_limit) { return cap; }
        const std::int32_t lim = *active_limit;
        if (lim <= 0 || static_cast<std::uint32_t>(lim) <= active_offset) { return 0; }
        const std::uint32_t rel = static_cast<std::uint32_t>(lim) - active_offset;
        return rel < static_cast<std::uint32_t>(cap) ? static_cast<std::int32_t>(rel) : cap;
    }

    __device__ __forceinline__ bool is_valid(std::int32_t t, std::int32_t cap) const noexcept {
        return static_cast<std::uint32_t>(t) < static_cast<std::uint32_t>(live_tokens(cap)) &&
               column_valid(t);
    }

    // Grouping bounds the assignment loop by live_tokens(cap) once per thread.
    __device__ __forceinline__ bool column_valid(std::int32_t t) const noexcept {
        if (!valid_columns) { return true; }
        const std::int32_t row = t / stride_per_row;
        const std::int32_t col = t % stride_per_row;
        return col < valid_columns[row];
    }
#endif
};

inline DeviceValidity make_device_validity(const MoeExecOptions& opts) noexcept {
    return DeviceValidity{
        opts.validity.valid_columns.data
            ? static_cast<const std::int32_t*>(opts.validity.valid_columns.data)
            : nullptr,
        opts.validity.stride_per_row,
        opts.validity.active_offset,
        opts.validity.active_limit.data
            ? static_cast<const std::int32_t*>(opts.validity.active_limit.data)
            : nullptr,
    };
}

struct DeviceSubset {
    ExpertSubsetKind kind                         = ExpertSubsetKind::All;
    const std::uint32_t* mask                     = nullptr;
    std::uint32_t token_offset                    = 0;
    std::uint32_t experts                         = 0;
    const std::uint32_t* global_active_tokens_dev = nullptr;
    std::uint32_t token_block_size                = 0;
    std::uint32_t token_block_gap                 = 0;

#if defined(__CUDACC__)
    // Only consumers of raw route IDs need the logical domain check. Grouped tiles
    // receive validated jobs, and physical presence is a separate bank property.
    __device__ __forceinline__ bool valid_route(std::int32_t expert_id) const noexcept {
        return static_cast<std::uint32_t>(expert_id) < experts;
    }

    __device__ __forceinline__ bool selects(std::int32_t expert_id,
                                            std::int32_t token_idx) const noexcept {
        return valid_route(expert_id) && selects_valid(expert_id, token_idx);
    }

    __device__ __forceinline__ bool selects_valid(std::int32_t expert_id,
                                                  std::int32_t token_idx) const noexcept {
        switch (kind) {
        case ExpertSubsetKind::All:
            return true;
        case ExpertSubsetKind::None:
            return false;
        case ExpertSubsetKind::MaskOnes:
            return mask[expert_id] != 0U;
        case ExpertSubsetKind::MaskZeros:
            return mask[expert_id] == 0U;
        case ExpertSubsetKind::ReplicaGated: {
            const auto meta = mask[expert_id];
            const auto idx  = meta & 0xffU;
            if (idx == 0xffU) { return false; }
            const auto replicas = (meta >> 8) & 0xffU;
            if (replicas <= 1U) { return true; }
            const auto wake   = (meta >> 16) << 3;
            const auto tokens = global_active_tokens_dev ? *global_active_tokens_dev : 0U;
            const auto active = wake ? min(replicas, 1U + tokens / wake) : replicas;
            if (active <= 1U) { return idx == 0U; }
            auto token = token_offset + token_idx;
            if (token_block_gap) { token += (token_idx / token_block_size) * token_block_gap; }
            return common::moe_bucket32(token, expert_id) % active == idx;
        }
        }
        return false;
    }
#endif
};

inline DeviceSubset make_device_subset(const ExpertSubset& subset,
                                       std::uint32_t global_token_offset, std::int32_t experts) noexcept {
    return DeviceSubset{
        subset.kind,
        subset.mask.data ? static_cast<const std::uint32_t*>(subset.mask.data) : nullptr,
        global_token_offset,
        static_cast<std::uint32_t>(experts),
        subset.global_active_tokens_dev,
        subset.token_block_size,
        subset.token_block_gap,
    };
}

#if defined(__CUDACC__)
// One warp observes the token domain before any route, subset or physical-slot filter.
// The normal contiguous prefix needs no scan. Ballots compact holes in token order.
// Grouping and direct decode share this path, including entirely inactive graph replays.
__device__ __forceinline__ void observe_route_tokens(const std::int32_t* ids, int tokens, int top_k,
                                                     DeviceValidity validity, MoeHitCounter counter,
                                                     bool wait_route_pdl = false) {
    if ((!counter.valid_token_count && !counter.coact_sample_dev) || blockIdx.x || blockIdx.y ||
        blockIdx.z || threadIdx.x >= 32) {
        return;
    }
    const auto live = validity.live_tokens(tokens);
    const auto lane = threadIdx.x;
    const auto cap  = counter.coact_sample_dev ? counter.coact_sample_tokens : 0U;
    if (cap && wait_route_pdl) { pdl::wait_for_dependencies(); }
    unsigned count  = 0;
    unsigned sample = 0;
    for (int base = 0; base < live; base += 32) {
        if (sample >= cap && (!counter.valid_token_count || !validity.valid_columns)) { break; }
        const int t = base + static_cast<int>(lane);
        auto mask   = __ballot_sync(0xffffffffU, t < live && validity.column_valid(t));
        count += __popc(mask);
        while (mask && sample < cap) {
            const int src = base + __ffs(mask) - 1;
            for (int k = lane; k < top_k; k += 32) {
                counter.coact_sample_dev[sample * top_k + k] = ids[src * top_k + k];
            }
            ++sample;
            mask &= mask - 1U;
        }
    }
    for (unsigned a = sample * top_k + lane; a < cap * top_k; a += 32) {
        counter.coact_sample_dev[a] = -1;
    }
    if (counter.valid_token_count && lane == 0) {
        const auto bank = counter.bank_dev ? (*counter.bank_dev & 1U) : 0U;
        atomicAdd(counter.valid_token_count + bank,
                  validity.valid_columns ? count : unsigned(live));
    }
}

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
    // Direct routes have passed valid_route and grouped jobs contain only logical IDs.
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
    return value == 0.0F ? 1.0F : value;
}

// An explicit packet divisor applies only to a shared token encoding.
__device__ __forceinline__ float
resolve_gate_up_input_divisor(float explicit_div, const ExpertActivationCalibration& cal,
                              std::int32_t logical_expert) noexcept {
    if (cal.gate_up_count <= 1 && explicit_div > 0.0F) {
        return explicit_div;
    }
    return resolve_activation_divisor(cal, false, logical_expert);
}

__device__ __forceinline__ float nvfp4_alpha(float act, float weight, bool mul) noexcept {
    return mul ? weight / act : 1.0F / (act * weight);
}

// Apply the routing coefficient before combining the two global factors.
// The unweighted ratio can overflow even when the routed result fits in FP32.
struct Nvfp4RouteScale {
    float weight_factor;
    float inv_act;

    __device__ __forceinline__ Nvfp4RouteScale(float act, float weight, bool mul)
        : weight_factor(mul ? weight : 1.0F / weight), inv_act(1.0F / act) {}

    __device__ __forceinline__ float operator()(float coeff) const {
        return (weight_factor * coeff) * inv_act;
    }
};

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
