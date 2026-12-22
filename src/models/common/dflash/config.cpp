#include "common/dflash/config.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>

namespace ninfer::models::common::dflash {
namespace {

using artifact::ArtifactError;

std::uint32_t dimension(json::Val obj, std::string_view key) {
    const auto n = artifact::require_u64(obj.find(key), key, true);
    if (n > std::numeric_limits<std::int32_t>::max()) {
        throw ArtifactError("DFlash: " + std::string(key) + " exceeds tensor dimension range");
    }
    return static_cast<std::uint32_t>(n);
}

float positive_float(json::Val obj, std::string_view key) {
    const auto value   = obj.find(key);
    const float result = value.is_number() ? static_cast<float>(value.as_f64()) : 0.F;
    if (!std::isfinite(result) || result <= 0.F) {
        throw ArtifactError("DFlash: " + std::string(key) + " must be positive finite FP32");
    }
    return result;
}

} // namespace

DFlashConfig parse_dflash_config(const artifact::Reader& reader, std::uint32_t target_layers,
                                 std::uint32_t vocab_size) {
    const auto& dir = reader.directory();
    DFlashConfig df{};
    df.is_v2 = dir.components.contains("dflash2");
    if (!df.is_v2 && !dir.components.contains("dflash")) { return df; }

    df.present             = true;
    df.binding_prefix      = df.is_v2 ? "dflash2" : "dflash";
    const auto& component  = dir.component(df.binding_prefix);
    if (component.target != "text") { throw ArtifactError("DFlash: expected text target"); }
    const auto dc    = component.config;
    const auto names = dc.find("architectures");
    if (!names.is_array() || names.size() != 1 ||
        artifact::require_id(names.at(0), "architecture") !=
            (df.is_v2 ? "DFlash2DraftModel" : "DFlashDraftModel") ||
        artifact::require_id(dc.find("model_type"), "model_type") != "qwen3") {
        throw ArtifactError("DFlash: architecture/model type mismatch");
    }
    (void)dimension(dc, "max_position_embeddings");
    df.num_hidden_layers   = dimension(dc, "num_hidden_layers");
    df.intermediate_size   = dimension(dc, "intermediate_size");
    df.num_attention_heads = dimension(dc, "num_attention_heads");
    df.num_key_value_heads = dimension(dc, "num_key_value_heads");
    df.head_dim            = dimension(dc, "head_dim");
    if (df.num_attention_heads % df.num_key_value_heads != 0) {
        throw ArtifactError("DFlash: query heads must be divisible by KV heads");
    }
    if (df.head_dim % 2 != 0) { throw ArtifactError("DFlash: head_dim must be even"); }
    if ((df.num_attention_heads + 2ULL * df.num_key_value_heads) * df.head_dim >
        std::numeric_limits<std::int32_t>::max()) {
        throw ArtifactError("DFlash: QKV projection width exceeds tensor dimension range");
    }
    df.rms_norm_eps = positive_float(dc, "rms_norm_eps");
    const auto rp   = dc.find("rope_parameters");
    artifact::require_members(rp, {"rope_theta"}, {}, "DFlash RoPE");
    df.rope_theta = positive_float(rp, "rope_theta");
    if (const auto causal = dc.find("is_causal"); causal.valid()) {
        if (!causal.is_bool()) { throw ArtifactError("DFlash: is_causal must be boolean"); }
        df.is_causal = causal.as_bool();
    }
    const auto layers = dc.find("layer_types");
    if (!layers.is_array() || layers.size() != df.num_hidden_layers) {
        throw ArtifactError("DFlash: layer_types length mismatch");
    }
    for (const auto layer : layers.array()) {
        if (layer.is_string() && layer.as_string() == "sliding_attention") {
            df.layer_types.push_back(DraftLayerKind::SlidingAttention);
        } else if (layer.is_string() && layer.as_string() == "full_attention") {
            df.layer_types.push_back(DraftLayerKind::FullAttention);
        } else {
            throw ArtifactError("DFlash: unknown layer type");
        }
    }
    if (df.num_sliding_layers() > 0 || dc.contains("sliding_window")) {
        df.sliding_window = dimension(dc, "sliding_window");
    }

    const auto draft = dc.find("dflash_config");
    if (draft.contains("block_size")) { (void)dimension(draft, "block_size"); }
    const auto taps  = draft.find("target_layer_ids");
    if (!taps.is_array() || taps.empty()) {
        throw ArtifactError("DFlash: target_layer_ids must be a nonempty array");
    }
    for (const auto tap : taps.array()) {
        const auto id = artifact::require_u64(tap, "target layer index", false);
        if (id >= target_layers ||
            std::ranges::find(df.target_layer_ids, id) != df.target_layer_ids.end()) {
            throw ArtifactError("DFlash: duplicate or out-of-range target layer index");
        }
        df.target_layer_ids.push_back(static_cast<std::uint32_t>(id));
    }
    const auto mask = artifact::require_u64(draft.find("mask_token_id"), "mask_token_id", false);
    if (mask >= vocab_size || mask > std::numeric_limits<TokenId>::max()) {
        throw ArtifactError("DFlash: mask_token_id outside target vocabulary");
    }
    df.mask_token_id = static_cast<TokenId>(mask);
    if (df.is_v2) {
        df.conv_kernel_size = dimension(draft, "conv_kernel_size");
        df.conv_group_size  = dimension(draft, "conv_group_size");
        df.selector_rank    = dimension(draft, "selector_rank");
        df.selector_top_k   = dimension(draft, "selector_top_k");
        if (df.selector_top_k > vocab_size) {
            throw ArtifactError("DFlash2: selector_top_k exceeds target vocabulary");
        }
        if (df.conv_kernel_size != 2) {
            throw ArtifactError("DFlash2: expected two-tap convolution");
        }
    }
    return df;
}

bool can_tp_row_shard_feature_projection(const artifact::Reader& reader, std::string_view name,
                                         std::uint64_t hidden_size, std::uint32_t tp_size) {
    if (tp_size <= 1U || hidden_size == 0U || (hidden_size % tp_size) != 0U) { return false; }
    const auto& bindings = reader.directory().bindings;
    const auto it        = bindings.find(name);
    if (it == bindings.end() || it->second.parts.empty()) { return false; }
    const std::uint64_t shard_rows = hidden_size / tp_size;
    for (const auto& part : it->second.parts) {
        const auto& g            = reader.geometry(part.object);
        const std::uint64_t cols = g.shape.empty() ? std::uint64_t{1} : g.shape.back();
        if (cols == 0U || (part.begin % cols) != 0U || (part.end % cols) != 0U) { return false; }
        std::uint64_t row_align = 1U;
        switch (g.layout) {
        case QuantLayout::Contiguous:
        case QuantLayout::RowSplit:
        case QuantLayout::RowScale:
        case QuantLayout::RowGroupScale:
        case QuantLayout::Ix30KMajorPack32:
            row_align = 1U;
            break;
        case QuantLayout::Csf32:
            row_align = 32U;
            break;
        case QuantLayout::BlockScaleM64K64:
            row_align = 64U;
            break;
        case QuantLayout::BlockScaleM128K128:
            row_align = (g.format == QType::FP8_E4M3FN_BLOCK128X128_BF16) ? 64U : 128U;
            break;
        case QuantLayout::BlockScaleK16M128x4:
        case QuantLayout::BatchedBlockScaleK16M128x4:
        case QuantLayout::Exl3TileNMajor:
        case QuantLayout::Exl3TileKMajor:
            row_align = 128U;
            break;
        case QuantLayout::RowPagedG16_4K:
        case QuantLayout::RowPagedG32_4K:
        case QuantLayout::RowInterleavedMxfp8:
            return false;
        }
        if ((shard_rows % row_align) != 0U) { return false; }
        if (row_align > 1U) {
            const auto part_row_begin = part.begin / cols;
            const auto part_rows      = (part.end - part.begin) / cols;
            if ((part_row_begin % row_align) != 0U || (part_rows % row_align) != 0U) {
                return false;
            }
        }
    }
    return true;
}

} // namespace ninfer::models::common::dflash
