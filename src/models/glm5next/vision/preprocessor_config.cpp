#include "glm5next/vision/preprocessor_config.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace ninfer::models::glm5next::vision {
namespace {

std::uint32_t read_positive_u32(json::Val obj, std::string_view key, std::uint32_t fallback) {
    const auto v = obj.find(key);
    if (!v.valid()) return fallback;
    if (v.is_uint()) {
        const auto u = v.as_u64();
        if (u == 0 || u > std::numeric_limits<std::uint32_t>::max()) {
            throw artifact::ArtifactError("invalid GLM processor " + std::string(key));
        }
        return static_cast<std::uint32_t>(u);
    }
    if (v.is_int()) {
        const auto i = v.as_i64();
        if (i <= 0 || i > std::numeric_limits<std::uint32_t>::max()) {
            throw artifact::ArtifactError("invalid GLM processor " + std::string(key));
        }
        return static_cast<std::uint32_t>(i);
    }
    throw artifact::ArtifactError("invalid GLM processor " + std::string(key));
}

std::array<float, 3> read_rgb_triple(json::Val obj, std::string_view key,
                                     std::array<float, 3> fallback) {
    const auto v = obj.find(key);
    if (!v.valid()) return fallback;
    if (!v.is_array() || v.size() != 3U) {
        throw artifact::ArtifactError("invalid GLM processor " + std::string(key));
    }
    std::array<float, 3> out{};
    for (std::size_t c = 0; c < 3U; ++c) {
        const auto item = v.at(c);
        if (!item.is_number()) {
            throw artifact::ArtifactError("invalid GLM processor " + std::string(key));
        }
        out[c] = static_cast<float>(item.as_f64());
    }
    return out;
}

bool read_bool_or(json::Val obj, std::string_view key, bool fallback) {
    const auto v = obj.find(key);
    if (!v.valid()) return fallback;
    if (!v.is_bool()) throw artifact::ArtifactError("invalid GLM processor " + std::string(key));
    return v.as_bool();
}

GlmMediaProcessorConfig parse_media_config(json::Val obj, std::uint32_t default_max_tokens) {
    if (!obj.is_object()) {
        throw artifact::ArtifactError("GLM media processor must be an object");
    }
    GlmMediaProcessorConfig out;
    out.patch_size          = read_positive_u32(obj, "patch_size", out.patch_size);
    out.temporal_patch_size = read_positive_u32(obj, "temporal_patch_size", out.temporal_patch_size);
    out.merge_size          = read_positive_u32(obj, "merge_size", out.merge_size);
    out.patch_expand_factor = read_positive_u32(obj, "patch_expand_factor", out.patch_expand_factor);
    out.min_tokens          = read_positive_u32(obj, "min_image_tokens", out.min_tokens);
    out.max_tokens          = read_positive_u32(obj, "max_image_tokens", default_max_tokens);
    out.mean                = read_rgb_triple(obj, "image_mean", out.mean);
    out.std                 = read_rgb_triple(obj, "image_std", out.std);

    if (out.min_tokens > out.max_tokens || out.temporal_patch_size != 2U) {
        throw artifact::ArtifactError(
            "GLM processor requires ordered token bounds and temporal patch size 2");
    }
    const auto area    = std::uint64_t{out.patch_size} * out.patch_size;
    const auto spatial = std::uint64_t{out.patch_size} * out.merge_size;
    if (area > std::numeric_limits<std::uint32_t>::max() / (3U * out.temporal_patch_size) ||
        spatial > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) /
                      out.patch_expand_factor ||
        out.max_tokens >
            std::numeric_limits<std::size_t>::max() / (out.temporal_patch_size * spatial * spatial)) {
        throw artifact::ArtifactError("GLM processor geometry exceeds its numeric representation");
    }
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(out.mean[c]) || !std::isfinite(out.std[c]) || out.std[c] <= 0.0F) {
            throw artifact::ArtifactError("invalid GLM processor normalization");
        }
    }
    for (const auto flag : {"do_resize", "do_rescale", "do_normalize", "do_convert_rgb"}) {
        if (!read_bool_or(obj, flag, true)) {
            throw artifact::ArtifactError(std::string("GLM processor requires ") + flag);
        }
    }
    if (const auto rm = obj.find("resize_mode"); rm.valid()) {
        if (!rm.is_string() || rm.as_string() != "pad") {
            throw artifact::ArtifactError("GLM processor requires bicubic pad and 1/255 rescaling");
        }
    }
    if (const auto rs = obj.find("resample"); rs.valid()) {
        if (!rs.is_int() || rs.as_i64() != 3) {
            throw artifact::ArtifactError("GLM processor requires bicubic pad and 1/255 rescaling");
        }
    }
    if (const auto rf = obj.find("rescale_factor"); rf.valid()) {
        if (!rf.is_number() || rf.as_f64() != 1.0 / 255.0) {
            throw artifact::ArtifactError("GLM processor requires bicubic pad and 1/255 rescaling");
        }
    }
    return out;
}

} // namespace

GlmProcessorConfig parse_glm_processor_config(std::string_view source) {
    const auto doc  = artifact::parse_json(source, "processor_config.json");
    const auto root = doc.root();
    if (!root.is_object()) {
        throw artifact::ArtifactError("GLM processor_config.json must be an object");
    }
    const auto img_v = root.find("image_processor");
    const auto vid_v = root.find("video_processor");
    if (!img_v.valid() || !vid_v.valid()) {
        throw artifact::ArtifactError(
            "GLM processor_config.json requires image_processor and video_processor");
    }
    GlmProcessorConfig out;
    out.image = parse_media_config(img_v, 8000U);
    out.video = parse_media_config(vid_v, 240000U);
    if (const auto fps = vid_v.find("fps"); fps.valid()) {
        if (!fps.is_number()) {
            throw artifact::ArtifactError("invalid GLM video sampling configuration");
        }
        out.video_fps = fps.as_f64();
    }
    out.max_video_frames = read_positive_u32(vid_v, "max_frame_count_dynamic", 2048U);
    if (!std::isfinite(out.video_fps) || out.video_fps <= 0.0 ||
        out.max_video_frames > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        throw artifact::ArtifactError("invalid GLM video sampling configuration");
    }
    if (out.image.patch_size != out.video.patch_size ||
        out.image.temporal_patch_size != out.video.temporal_patch_size ||
        out.image.merge_size != out.video.merge_size) {
        throw artifact::ArtifactError("GLM image/video patch geometry must agree");
    }
    return out;
}

GlmProcessorConfig parse_glm_processor_config(const artifact::Reader& reader) {
    const auto& dir = reader.directory();
    const auto it   = dir.components.find("vision");
    if (it == dir.components.end()) return GlmProcessorConfig{};
    const auto res_it = it->second.resources.find("processor_config.json");
    if (res_it == it->second.resources.end()) {
        throw artifact::ArtifactError("GLM vision component missing processor_config.json");
    }
    const auto bytes = reader.read_object(res_it->second);
    return parse_glm_processor_config(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
}

} // namespace ninfer::models::glm5next::vision
