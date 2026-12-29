#pragma once

#include "ninfer/context/types.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

// Logical head geometry shared across all attention and SWA operators.
struct AttentionHeadGeometry {
    std::int32_t head_dim    = 0;
    std::int32_t query_heads = 0;
    std::int32_t kv_heads    = 0;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return head_dim > 0 && query_heads > 0 && kv_heads > 0 && (query_heads % kv_heads) == 0;
    }

    [[nodiscard]] constexpr std::int32_t group_size() const noexcept {
        return kv_heads > 0 ? (query_heads / kv_heads) : 0;
    }

    friend constexpr bool operator==(AttentionHeadGeometry, AttentionHeadGeometry) noexcept = default;
};

// Startup-only KV cache encoding descriptor used by workspace_capacity_bytes queries before a
// PagedKvTrackView is bound. Runtime execution reads physical format strictly from PagedKvTrackView.
struct AttentionKvFormat {
    context::KvQuantFormat k_quant = context::KvQuantFormat::None;
    context::KvQuantFormat v_quant = context::KvQuantFormat::None;
    DType v_unquantized_dtype      = DType::FP16; // FP16 or BF16 when v_quant == None
    bool hadamard_k                = false;       // D=256 Sylvester R*K rotation
    bool hadamard_v                = false;       // D=256 Sylvester R*V rotation (inverse R^T on out)
    std::uint32_t block_tokens     = 64;          // Power-of-two physical page size

    friend constexpr bool operator==(AttentionKvFormat, AttentionKvFormat) noexcept = default;
};

[[nodiscard]] constexpr AttentionKvFormat
make_kv_format_bf16(std::uint32_t block_tokens = 64) noexcept {
    return AttentionKvFormat{
        .k_quant             = context::KvQuantFormat::None,
        .v_quant             = context::KvQuantFormat::None,
        .v_unquantized_dtype = DType::FP16,
        .hadamard_k          = false,
        .hadamard_v          = false,
        .block_tokens        = block_tokens,
    };
}

[[nodiscard]] constexpr AttentionKvFormat
make_kv_format_int8_g64(std::uint32_t block_tokens = 64) noexcept {
    return AttentionKvFormat{
        .k_quant             = context::KvQuantFormat::Int8Group64F16,
        .v_quant             = context::KvQuantFormat::Int8Group64F16,
        .v_unquantized_dtype = DType::FP16,
        .hadamard_k          = true,
        .hadamard_v          = false,
        .block_tokens        = block_tokens,
    };
}

[[nodiscard]] constexpr AttentionKvFormat
make_kv_format_fp8_g128(std::uint32_t block_tokens = 64) noexcept {
    return AttentionKvFormat{
        .k_quant             = context::KvQuantFormat::Fp8Group128Ue8m0,
        .v_quant             = context::KvQuantFormat::Fp8Group128Ue8m0,
        .v_unquantized_dtype = DType::FP16,
        .hadamard_k          = true,
        .hadamard_v          = false,
        .block_tokens        = block_tokens,
    };
}

[[nodiscard]] constexpr AttentionKvFormat
make_kv_format_nvfp4_g16(std::uint32_t block_tokens = 64) noexcept {
    return AttentionKvFormat{
        .k_quant             = context::KvQuantFormat::Nvfp4Group16Ue4m3,
        .v_quant             = context::KvQuantFormat::Nvfp4Group16Ue4m3,
        .v_unquantized_dtype = DType::FP16,
        .hadamard_k          = true,
        .hadamard_v          = true,
        .block_tokens        = block_tokens,
    };
}

[[nodiscard]] constexpr AttentionKvFormat
make_kv_format_k8v4(std::uint32_t block_tokens = 64) noexcept {
    return AttentionKvFormat{
        .k_quant             = context::KvQuantFormat::Fp8Group128Ue8m0,
        .v_quant             = context::KvQuantFormat::Nvfp4Group16Ue4m3,
        .v_unquantized_dtype = DType::FP16,
        .hadamard_k          = true,
        .hadamard_v          = true,
        .block_tokens        = block_tokens,
    };
}

[[nodiscard]] inline AttentionKvFormat kv_format_from_track(const PagedKvTrackView& track,
                                                            bool hadamard_k = false,
                                                            bool hadamard_v = false) {
    if (track.num_planes < 2U) {
        throw std::invalid_argument("kv_format_from_track: track must expose at least K and V planes");
    }
    return AttentionKvFormat{
        .k_quant             = track.planes[0].quant,
        .v_quant             = track.planes[1].quant,
        .v_unquantized_dtype = track.planes[1].quant == context::KvQuantFormat::None
                                   ? track.planes[1].dtype
                                   : DType::FP16,
        .hadamard_k          = hadamard_k,
        .hadamard_v          = hadamard_v,
        .block_tokens        = track.block_tokens,
    };
}

// Optional mathematical modifiers and auxiliary outputs (all zero/null by default => zero overhead).
struct AttentionMathOptions {
    float scale                  = 0.0F;    // 0.0F => auto 1 / sqrt(head_dim)
    std::uint32_t sliding_window = 0;       // 0 => full causal; > 0 => Paged Causal SWA window W
    bool hadamard_k              = false;   // Matches KvAppendOptions::hadamard_k (R*K in cache)
    bool hadamard_v              = false;   // Matches KvAppendOptions::hadamard_v (R*V in cache)
    float logit_softcap          = 0.0F;    // 0.0F => off; > 0 => cap * tanh(score / cap)
    const Tensor* sinks          = nullptr; // Optional Device FP32/BF16 [Hq] per-head sink logit
    const Tensor* output_gate    = nullptr; // Optional Device BF16 [D, Hq, ...] fused sigmoid gate
    Tensor* lse_out              = nullptr; // Optional Device FP32 [Hq, W, B] or [Hq, N] natural LSE
    std::int32_t causal_block_size = 0;     // 0 => off; > 0 => block-causal chunk mask (stateless dense/packed)
};

} // namespace ninfer::ops
