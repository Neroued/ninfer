#pragma once

#include "ninfer/artifact/reader.h"
#include "ninfer/json/json.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen::vision {

enum class VisionKind : std::uint8_t {
    Qwen3_5     = 0,
    MiniCpmV4_7 = 1,
};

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
    // MiniCPM-V 4.7 extensions (appended to preserve aggregate initialization):
    VisionKind kind                        = VisionKind::Qwen3_5;
    std::uint32_t insert_layer_id          = 0;
    std::uint32_t window_kernel_size       = 1;
    std::uint32_t window_intermediate_size = 0;
    std::uint32_t padded_patch_width       = 0;
    std::uint32_t scale_resolution         = 448;
    std::uint32_t max_slice_nums           = 9;
    bool use_image_id                      = true;

    [[nodiscard]] std::uint64_t patch_width() const noexcept {
        if (kind == VisionKind::MiniCpmV4_7 && padded_patch_width > 0) {
            return padded_patch_width;
        }
        return std::uint64_t{3} * temporal_patch_size * patch_size * patch_size;
    }
    [[nodiscard]] std::uint64_t merger_width() const noexcept {
        return std::uint64_t{hidden_size} * spatial_merge_size * spatial_merge_size;
    }
    [[nodiscard]] std::uint64_t window_merger_width() const noexcept {
        return std::uint64_t{hidden_size} * window_kernel_size * window_kernel_size;
    }
    [[nodiscard]] std::uint64_t raw_patches_per_token() const noexcept {
        const std::uint64_t m2 = std::uint64_t{spatial_merge_size} * spatial_merge_size;
        return kind == VisionKind::MiniCpmV4_7
                   ? m2 * window_kernel_size * window_kernel_size
                   : m2;
    }
    [[nodiscard]] std::uint32_t spatial_align() const noexcept {
        return kind == VisionKind::MiniCpmV4_7 ? window_kernel_size * spatial_merge_size
                                               : spatial_merge_size;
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
    // MiniCPM-V 4.7 slicing & placeholder tokens:
    bool slice_mode                = true;
    std::uint32_t scale_resolution = 448;
    std::uint32_t max_slice_nums   = 9;
    bool use_image_id              = true;
    std::string im_start           = "<image>";
    std::string im_end             = "</image>";
    std::string slice_start        = "<slice>";
    std::string slice_end          = "</slice>";
    std::string im_id_start        = "<image_id>";
    std::string im_id_end          = "</image_id>";
    std::string unk                = "<unk>";
    // Audio input / omni interleaving options (populated when audio component is present):
    bool enable_audio                = false;
    bool audio_stream_input          = true;
    std::uint32_t audio_pool_step    = 5;
    std::uint32_t audio_chunk_tokens = 10;
    std::string audio_start          = "<|audio_start|>";
    std::string audio_end            = "<|audio_end|>";
};

[[nodiscard]] inline VisionConfig parse_vision_config(const artifact::Reader& reader,
                                                      std::uint32_t text_hidden_size) {
    const auto& dir = reader.directory();
    const auto& comp = dir.component("vision");
    const json::Val cfg = comp.config;
    VisionConfig out{};
    const auto mt = cfg.find("model_type");
    const bool is_minicpm = mt.valid() && mt.is_string() && mt.as_string() == "minicpmv4_7_vision";

    out.depth = static_cast<std::uint32_t>(artifact::require_u64(cfg.at("depth"), "vision.depth", true));
    out.hidden_size =
        static_cast<std::uint32_t>(artifact::require_u64(cfg.at("hidden_size"), "vision.hidden_size", true));
    out.intermediate_size = static_cast<std::uint32_t>(
        artifact::require_u64(cfg.at("intermediate_size"), "vision.intermediate_size", true));
    out.num_heads =
        static_cast<std::uint32_t>(artifact::require_u64(cfg.at("num_heads"), "vision.num_heads", true));
    out.patch_size =
        static_cast<std::uint32_t>(artifact::require_u64(cfg.at("patch_size"), "vision.patch_size", true));
    out.spatial_merge_size = static_cast<std::uint32_t>(
        artifact::require_u64(cfg.at("spatial_merge_size"), "vision.spatial_merge_size", true));
    out.num_position_embeddings = static_cast<std::uint32_t>(
        artifact::require_u64(cfg.at("num_position_embeddings"), "vision.num_position_embeddings", true));

    if (is_minicpm) {
        out.kind                = VisionKind::MiniCpmV4_7;
        out.temporal_patch_size = 1;
        out.insert_layer_id     = static_cast<std::uint32_t>(
            artifact::require_u64(cfg.at("insert_layer_id"), "vision.insert_layer_id", false));
        if (out.insert_layer_id >= out.depth) {
            throw std::invalid_argument("vision.insert_layer_id must be < vision.depth");
        }
        out.window_kernel_size = static_cast<std::uint32_t>(
            artifact::require_u64(cfg.at("window_kernel_size"), "vision.window_kernel_size", true));
        out.window_intermediate_size = static_cast<std::uint32_t>(artifact::require_u64(
            cfg.at("window_intermediate_size"), "vision.window_intermediate_size", true));
        out.padded_patch_width = static_cast<std::uint32_t>(
            artifact::require_u64(cfg.at("padded_patch_width"), "vision.padded_patch_width", true));
        if (out.padded_patch_width < std::uint64_t{3} * out.patch_size * out.patch_size) {
            throw std::invalid_argument("vision.padded_patch_width smaller than raw patch width");
        }
        if (auto sr = cfg.find("scale_resolution"); sr.valid() && sr.is_uint() && sr.as_u64() > 0) {
            out.scale_resolution = static_cast<std::uint32_t>(sr.as_u64());
        }
        if (auto ms = cfg.find("max_slice_nums"); ms.valid() && ms.is_uint() && ms.as_u64() > 0) {
            out.max_slice_nums = static_cast<std::uint32_t>(ms.as_u64());
        }
        if (auto ui = cfg.find("use_image_id"); ui.valid() && ui.is_bool()) {
            out.use_image_id = ui.as_bool();
        }
    } else {
        out.temporal_patch_size = static_cast<std::uint32_t>(artifact::require_u64(
            cfg.at("temporal_patch_size"), "vision.temporal_patch_size", true));
    }

    const auto side = static_cast<std::uint32_t>(
        std::llround(std::sqrt(static_cast<double>(out.num_position_embeddings))));
    if (side * side != out.num_position_embeddings) {
        throw std::invalid_argument("vision.num_position_embeddings must be a perfect square");
    }
    if (out.hidden_size % out.num_heads != 0) {
        throw std::invalid_argument("vision.hidden_size must be divisible by vision.num_heads");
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

    // Seed MiniCPM slicing defaults from vision component config when present.
    const json::Val vcfg = comp_it->second.config;
    if (auto mt = vcfg.find("model_type");
        mt.valid() && mt.is_string() && mt.as_string() == "minicpmv4_7_vision") {
        if (auto sr = vcfg.find("scale_resolution"); sr.valid() && sr.is_uint() && sr.as_u64() > 0) {
            opts.scale_resolution = static_cast<std::uint32_t>(sr.as_u64());
        }
        if (auto ms = vcfg.find("max_slice_nums"); ms.valid() && ms.is_uint() && ms.as_u64() > 0) {
            opts.max_slice_nums = static_cast<std::uint32_t>(ms.as_u64());
        }
        if (auto ui = vcfg.find("use_image_id"); ui.valid() && ui.is_bool()) {
            opts.use_image_id = ui.as_bool();
        }
        // MiniCPM video default: 1 fps, 1..64 frames when no video_preprocessor_config.json exists.
        opts.video_fps        = 1.0;
        opts.video_min_frames = 1;
        opts.video_max_frames = 64;
    }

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
        if (auto sm = root.find("slice_mode"); sm.valid() && sm.is_bool()) {
            opts.slice_mode = sm.as_bool();
        }
        if (auto sr = root.find("scale_resolution"); sr.valid() && sr.is_uint() && sr.as_u64() > 0) {
            opts.scale_resolution = static_cast<std::uint32_t>(sr.as_u64());
        }
        if (auto ms = root.find("max_slice_nums"); ms.valid() && ms.is_uint() && ms.as_u64() > 0) {
            opts.max_slice_nums = static_cast<std::uint32_t>(ms.as_u64());
        }
        if (auto ui = root.find("use_image_id"); ui.valid() && ui.is_bool()) {
            opts.use_image_id = ui.as_bool();
        }
        auto opt_str = [&](std::string_view key, std::string& dst) {
            if (auto v = root.find(key); v.valid() && v.is_string() && !v.as_string().empty()) {
                dst = std::string(v.as_string());
            }
        };
        opt_str("im_start_token", opts.im_start);
        opt_str("im_end_token", opts.im_end);
        opt_str("slice_start_token", opts.slice_start);
        opt_str("slice_end_token", opts.slice_end);
        opt_str("im_id_start", opts.im_id_start);
        opt_str("im_id_end", opts.im_id_end);
        opt_str("unk_token", opts.unk);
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
