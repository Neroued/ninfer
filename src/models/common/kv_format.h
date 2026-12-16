#pragma once

#include "ninfer/model/registry.h"
#include "ninfer/ops/attention/geometry.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::common {

[[nodiscard]] inline ops::AttentionKvFormat kv_format_for_kind(model::KvQuantKind kind,
                                                               std::uint32_t block_tokens) {
    switch (kind) {
    case model::KvQuantKind::Bf16:
        return ops::make_kv_format_bf16(block_tokens);
    case model::KvQuantKind::Int8G64:
        return ops::make_kv_format_int8_g64(block_tokens);
    case model::KvQuantKind::Fp8G128:
        return ops::make_kv_format_fp8_g128(block_tokens);
    case model::KvQuantKind::Nvfp4G16:
        return ops::make_kv_format_nvfp4_g16(block_tokens);
    case model::KvQuantKind::K8V4:
        return ops::make_kv_format_k8v4(block_tokens);
    }
    throw std::invalid_argument("unknown KvQuantKind");
}

} // namespace ninfer::models::common
