#pragma once

#include "ninfer/artifact/reader.h"
#include "ninfer/json/json.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen::vision {

struct VisionConfig {
    std::uint32_t depth                   = 27;
    std::uint32_t hidden_size             = 1152;
    std::uint32_t intermediate_size       = 4304;
    std::uint32_t num_heads               = 16;
    std::uint32_t patch_size              = 16;
    std::uint32_t temporal_patch_size     = 2;
    std::uint32_t spatial_merge_size      = 2;
    std::uint32_t num_position_embeddings = 2304;
    std::uint32_t position_grid_side      = 48;
    std::uint32_t output_hidden_size      = 0; // Text hidden_size (set by caller/artifact)

    [[nodiscard]] std::uint64_t patch_width() const noexcept {
        return std::uint64_t{3} * temporal_patch_size * patch_size * patch_size;
    }
    [[nodiscard]] std::uint64_t merger_width() const noexcept {
        return std::uint64_t{hidden_size} * spatial_merge_size * spatial_merge_size;
    }
    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return num_heads > 0 ? hidden_size / num_heads : 0;
    }
};

struct VisionPreprocessorOptions {
    std::uint64_t image_min_pixels = 65'536ULL;
    std::uint64_t image_max_pixels = 16'777'216ULL;
    std::uint64_t video_min_pixels = 65'536ULL;
    std::uint64_t video_max_pixels = 16'777'216ULL;
    double video_fps               = 2.0;
    std::uint32_t video_min_frames = 4;
    std::uint32_t video_max_frames = 768;
};

[[nodiscard]] inline VisionConfig parse_vision_config(const artifact::Reader& reader,
                                                      std::uint32_t text_hidden_size) {
    const auto& dir = reader.directory();
    const auto& comp = dir.component("vision");
    const json::Val cfg = comp.config;
    VisionConfig out{};
    out.depth = static_cast<std::uint32_t>(artifact::require_u64(cfg.at("depth"), "vision.depth", true));
    out.hidden_size =
        static_cast<std::uint32_t>(artifact::require_u64(cfg.at("hidden_size"), "vision.hidden_size", true));
    out.intermediate_size = static_cast<std::uint32_t>(
        artifact::require_u64(cfg.at("intermediate_size"), "vision.intermediate_size", true));
    out.num_heads =
        static_cast<std::uint32_t>(artifact::require_u64(cfg.at("num_heads"), "vision.num_heads", true));
    out.patch_size =
        static_cast<std::uint32_t>(artifact::require_u64(cfg.at("patch_size"), "vision.patch_size", true));
    out.temporal_patch_size = static_cast<std::uint32_t>(
        artifact::require_u64(cfg.at("temporal_patch_size"), "vision.temporal_patch_size", true));
    out.spatial_merge_size = static_cast<std::uint32_t>(
        artifact::require_u64(cfg.at("spatial_merge_size"), "vision.spatial_merge_size", true));
    out.num_position_embeddings = static_cast<std::uint32_t>(
        artifact::require_u64(cfg.at("num_position_embeddings"), "vision.num_position_embeddings", true));
    const auto side = static_cast<std::uint32_t>(
        std::llround(std::sqrt(static_cast<double>(out.num_position_embeddings))));
    if (side * side != out.num_position_embeddings) {
        throw std::invalid_argument("vision.num_position_embeddings must be a perfect square");
    }
    out.position_grid_side = side;
    out.output_hidden_size = text_hidden_size;
    return out;
}

[[nodiscard]] inline VisionPreprocessorOptions
parse_vision_preprocessor_options(const artifact::Reader& reader) {
    VisionPreprocessorOptions opts{};
    const auto& dir = reader.directory();
    auto comp_it    = dir.components.find("vision");
    if (comp_it == dir.components.end()) { return opts; }
    const auto& resources = comp_it->second.resources;

    auto read_json_res = [&](std::string_view key) -> std::optional<json::Doc> {
        auto it = resources.find(key);
        if (it == resources.end()) { return std::nullopt; }
        const auto bytes = reader.read_object(it->second);
        std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        return artifact::parse_json(sv, key);
    };

    if (auto doc = read_json_res("preprocessor_config.json")) {
        json::Val root = doc->root();
        if (auto sz = root.find("size"); sz.is_object()) {
            if (auto sp = sz.find("shortest_edge"); sp.is_uint() && sp.as_u64() > 0) {
                opts.image_min_pixels = sp.as_u64();
            }
            if (auto lp = sz.find("longest_edge"); lp.is_uint() && lp.as_u64() > 0) {
                opts.image_max_pixels = lp.as_u64();
            }
        }
        if (auto mp = root.find("min_pixels"); mp.is_uint() && mp.as_u64() > 0) {
            opts.image_min_pixels = mp.as_u64();
        }
        if (auto xp = root.find("max_pixels"); xp.is_uint() && xp.as_u64() > 0) {
            opts.image_max_pixels = xp.as_u64();
        }
    }
    if (auto doc = read_json_res("video_preprocessor_config.json")) {
        json::Val root = doc->root();
        if (auto sz = root.find("size"); sz.is_object()) {
            if (auto sp = sz.find("shortest_edge"); sp.is_uint() && sp.as_u64() > 0) {
                opts.video_min_pixels = sp.as_u64();
            }
            if (auto lp = sz.find("longest_edge"); lp.is_uint() && lp.as_u64() > 0) {
                opts.video_max_pixels = lp.as_u64();
            }
        }
        if (auto fps = root.find("fps"); fps.is_number() && fps.as_f64() > 0.0) {
            opts.video_fps = fps.as_f64();
        }
        if (auto mf = root.find("min_frames"); mf.is_uint() && mf.as_u64() > 0) {
            opts.video_min_frames = static_cast<std::uint32_t>(mf.as_u64());
        }
        if (auto xf = root.find("max_frames"); xf.is_uint() && xf.as_u64() > 0) {
            opts.video_max_frames = static_cast<std::uint32_t>(xf.as_u64());
        }
    }
    return opts;
}

} // namespace ninfer::models::qwen::vision
