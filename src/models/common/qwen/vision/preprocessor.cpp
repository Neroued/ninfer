#include "common/qwen/vision/preprocessor.h"

#include "ninfer/media/image_transform.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen::vision {
namespace {

std::uint16_t float_to_bf16_rne(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

const std::array<std::uint16_t, 256>& norm_lut() {
    static const std::array<std::uint16_t, 256> kLut = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t v = 0; v < out.size(); ++v) {
            out[v] = float_to_bf16_rne(static_cast<float>(v) / 127.5F - 1.0F);
        }
        return out;
    }();
    return kLut;
}

int round_even(double v) noexcept { return static_cast<int>(std::nearbyint(v)); }

struct ResizedDims {
    int h = 0;
    int w = 0;
};

ResizedDims smart_resize_image(int height, int width, int factor, std::uint64_t min_pixels,
                               std::uint64_t max_pixels) {
    if (height <= 0 || width <= 0 || factor <= 0 || min_pixels == 0 || min_pixels > max_pixels) {
        throw std::invalid_argument("invalid image smart_resize arguments");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("image aspect ratio exceeds 200");
    }
    int h = std::max(factor, round_even(static_cast<double>(height) / factor) * factor);
    int w = std::max(factor, round_even(static_cast<double>(width) / factor) * factor);
    const std::uint64_t area = static_cast<std::uint64_t>(h) * static_cast<std::uint64_t>(w);
    if (area > max_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(height) * static_cast<double>(width) / max_pixels);
        h = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (area < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * beta / factor)) * factor;
        w = static_cast<int>(std::ceil(width * beta / factor)) * factor;
    }
    return {h, w};
}

ResizedDims smart_resize_video(int frames, int height, int width, int factor, int temporal_patch,
                               std::uint64_t min_pixels, std::uint64_t max_pixels) {
    if (frames <= 0 || height <= 0 || width <= 0 || factor <= 0 || temporal_patch <= 0 ||
        min_pixels == 0 || min_pixels > max_pixels) {
        throw std::invalid_argument("invalid video smart_resize arguments");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("video aspect ratio exceeds 200");
    }
    const int padded_frames = ((frames + temporal_patch - 1) / temporal_patch) * temporal_patch;
    int h = std::max(factor, round_even(static_cast<double>(height) / factor) * factor);
    int w = std::max(factor, round_even(static_cast<double>(width) / factor) * factor);
    const std::uint64_t vol = static_cast<std::uint64_t>(padded_frames) *
                              static_cast<std::uint64_t>(h) * static_cast<std::uint64_t>(w);
    if (vol > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(frames) * height * width / max_pixels);
        h = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (vol < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(frames) * height * width));
        h                 = static_cast<int>(std::ceil(height * beta / factor)) * factor;
        w                 = static_cast<int>(std::ceil(width * beta / factor)) * factor;
    }
    return {h, w};
}

void append_patch(const std::vector<const media::decode::Image*>& frames, int grid_y, int grid_x,
                  int patch_size, int temporal_patch, std::span<std::uint16_t> out,
                  std::size_t& cursor) {
    const auto& lut            = norm_lut();
    std::uint16_t* destination = out.data() + cursor;
    std::size_t local          = 0;
    for (int channel = 0; channel < 3; ++channel) {
        for (int temporal = 0; temporal < temporal_patch; ++temporal) {
            const media::decode::Image& frame = *frames[static_cast<std::size_t>(temporal)];
            for (int y = 0; y < patch_size; ++y) {
                const std::uint8_t* src =
                    frame.rgb.data() +
                    (static_cast<std::size_t>(grid_y * patch_size + y) * frame.width +
                     static_cast<std::size_t>(grid_x * patch_size)) *
                        3 +
                    static_cast<std::size_t>(channel);
                for (int x = 0; x < patch_size; ++x) {
                    destination[local++] = lut[src[static_cast<std::size_t>(x) * 3]];
                }
            }
        }
    }
    cursor += local;
}

float interp_coord(std::int32_t pos, std::int32_t size, std::int32_t side) noexcept {
    if (size <= 1 || side <= 1) { return 0.0F; }
    return static_cast<float>(pos) * static_cast<float>(side - 1) / static_cast<float>(size - 1);
}

} // namespace

std::vector<std::uint8_t> decode_media_uri(std::string_view uri,
                                           const media::MediaAcquirePolicy& policy) {
    return media::acquire_media(uri, policy);
}

static PreparedVisionItem image_layout(media::decode::ImageInfo image, const VisionConfig& cfg,
                                       const VisionPreprocessorOptions& opts) {
    const int patch  = static_cast<int>(cfg.patch_size);
    const int merge  = static_cast<int>(cfg.spatial_merge_size);
    const int factor = patch * merge;

    const ResizedDims dims = smart_resize_image(image.height, image.width, factor,
                                                opts.image_min_pixels, opts.image_max_pixels);

    const int gh = dims.h / patch;
    const int gw = dims.w / patch;
    PreparedVisionItem item{};
    item.modality           = MediaModality::Image;
    item.grid               = {1, gh, gw};
    item.patch_count        = static_cast<std::uint32_t>(gh * gw);
    item.feature_count      = item.patch_count / static_cast<std::uint32_t>(merge * merge);
    item.features_per_patch = static_cast<std::uint32_t>(cfg.patch_width());
    return item;
}

InspectedMediaMeta inspect_image_meta(std::span<const std::uint8_t> bytes, const VisionConfig& cfg,
                                      const VisionPreprocessorOptions& opts,
                                      const media::decode::Policy& policy) {
    return {image_layout(media::decode::inspect_image(bytes, policy), cfg, opts), {}};
}

PreparedVisionItem preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                          const VisionConfig& cfg,
                                          const VisionPreprocessorOptions& opts,
                                          const media::decode::Policy& policy) {
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    auto item                  = image_layout({image.width, image.height}, cfg, opts);
    const auto gh = item.grid.height, gw = item.grid.width;
    const int patch = cfg.patch_size, merge = cfg.spatial_merge_size,
              tpatch = cfg.temporal_patch_size;
    media::resize_bicubic(image, gh * patch, gw * patch, policy.checkpoint);
    item.patches_bf16.resize(static_cast<std::size_t>(item.patch_count) * item.features_per_patch);

    std::vector<const media::decode::Image*> frames(static_cast<std::size_t>(tpatch), &image);
    std::size_t cursor = 0;
    for (int by = 0; by < gh / merge; ++by) {
        for (int bx = 0; bx < gw / merge; ++bx) {
            for (int my = 0; my < merge; ++my) {
                for (int mx = 0; mx < merge; ++mx) {
                    append_patch(frames, by * merge + my, bx * merge + mx, patch, tpatch,
                                 item.patches_bf16, cursor);
                }
            }
        }
    }
    return item;
}

InspectedMediaMeta inspect_video_meta(std::span<const std::uint8_t> bytes, const VisionConfig& cfg,
                                      const VisionPreprocessorOptions& opts,
                                      const media::decode::Policy& policy) {
    const media::decode::VideoSource src = media::decode::probe_video(bytes, policy);
    const int tpatch                     = static_cast<int>(cfg.temporal_patch_size);
    const int patch                      = static_cast<int>(cfg.patch_size);
    const int merge                      = static_cast<int>(cfg.spatial_merge_size);
    const int factor                     = patch * merge;

    if (tpatch <= 0 || !std::isfinite(opts.video_fps) || opts.video_fps <= 0 ||
        !opts.video_min_frames || opts.video_min_frames > opts.video_max_frames) {
        throw std::invalid_argument("invalid video sampling configuration");
    }
    const auto total = static_cast<std::uint32_t>(src.total_frames);
    const auto lo    = std::min(opts.video_min_frames, total);
    const auto hi    = std::min(opts.video_max_frames, total);
    const int target_frames =
        static_cast<int>(std::clamp<double>(src.total_frames / src.fps * opts.video_fps, lo, hi));
    media::decode::VideoSelection sel{};
    sel.source         = src;
    sel.minimum_frames = static_cast<int>(lo);
    sel.indices.reserve(static_cast<std::size_t>(target_frames));
    for (int i = 0; i < target_frames; ++i) {
        sel.indices.push_back(target_frames == 1
                                  ? 0
                                  : round_even(static_cast<double>(i) * (src.total_frames - 1) /
                                               (target_frames - 1)));
    }

    auto video      = media::decode::inspect_video(bytes, policy, sel);
    const auto dims = smart_resize_video(video.sampled_frames, video.height, video.width, factor,
                                         tpatch, opts.video_min_pixels, opts.video_max_pixels);
    const int gt    = (video.sampled_frames + tpatch - 1) / tpatch;
    const int gh    = dims.h / patch;
    const int gw    = dims.w / patch;
    PreparedVisionItem item{};
    item.modality = MediaModality::Video;
    item.grid     = {gt, gh, gw};
    item.timestamps.reserve(static_cast<std::size_t>(gt));
    for (int t = 0; t < gt; ++t) {
        const auto first = static_cast<std::size_t>(t * tpatch);
        const auto last  = static_cast<std::size_t>((t + 1) * tpatch - 1);
        item.timestamps.push_back(
            (video.indices[first] + video.indices[std::min(last, video.indices.size() - 1)]) /
            (2.0 * video.fps));
    }
    item.patch_count        = static_cast<std::uint32_t>(gt * gh * gw);
    item.feature_count      = item.patch_count / static_cast<std::uint32_t>(merge * merge);
    item.features_per_patch = static_cast<std::uint32_t>(cfg.patch_width());
    return {std::move(item), std::move(video)};
}

PreparedVisionItem preprocess_video_bytes(std::span<const std::uint8_t> bytes,
                                          const VisionConfig& cfg,
                                          const VisionPreprocessorOptions& opts,
                                          const media::decode::Policy& policy) {
    const auto meta = inspect_video_meta(bytes, cfg, opts, policy);
    auto item       = meta.layout;
    item.patches_bf16.reserve(static_cast<std::size_t>(item.patch_count) * item.features_per_patch);
    stream_video_units(
        bytes, cfg, meta, 0, item.grid.temporal, policy, [&](PreparedVisionItem unit) {
            item.patches_bf16.insert(item.patches_bf16.end(), unit.patches_bf16.begin(),
                                     unit.patches_bf16.end());
        });
    return item;
}

void stream_video_units(std::span<const std::uint8_t> bytes, const VisionConfig& cfg,
                        const InspectedMediaMeta& meta, std::size_t begin, std::size_t end,
                        const media::decode::Policy& policy,
                        const std::function<void(PreparedVisionItem)>& consume) {
    if (begin >= end || end > static_cast<std::size_t>(meta.layout.grid.temporal))
        throw std::invalid_argument("invalid temporal interval");
    const int gh = meta.layout.grid.height, gw = meta.layout.grid.width;
    const int patch = cfg.patch_size, merge = cfg.spatial_merge_size;
    const std::size_t tpatch = cfg.temporal_patch_size;
    auto temporal            = begin;
    std::vector<media::decode::Image> frames;
    frames.reserve(tpatch);
    std::vector<const media::decode::Image*> group(tpatch);
    auto pack = [&] {
        PreparedVisionItem item;
        item.modality           = MediaModality::Video;
        item.grid               = {1, gh, gw};
        item.timestamps         = {meta.layout.timestamps[temporal++]};
        item.patch_count        = item.grid.total_patches();
        item.feature_count      = item.patch_count / (merge * merge);
        item.features_per_patch = meta.layout.features_per_patch;
        item.patches_bf16.resize(static_cast<std::size_t>(item.patch_count) *
                                 item.features_per_patch);
        std::size_t cursor = 0;
        for (std::size_t k = 0; k < tpatch; ++k) group[k] = &frames[std::min(k, frames.size() - 1)];
        for (int by = 0; by < gh / merge; ++by) {
            for (int bx = 0; bx < gw / merge; ++bx) {
                for (int my = 0; my < merge; ++my) {
                    for (int mx = 0; mx < merge; ++mx) {
                        append_patch(group, by * merge + my, bx * merge + mx, patch, tpatch,
                                     item.patches_bf16, cursor);
                    }
                }
            }
        }
        frames.clear();
        consume(std::move(item));
    };
    media::decode::decode_video_frames(
        bytes, policy, meta.video, begin * tpatch,
        std::min(end * tpatch, meta.video.indices.size()), [&](media::decode::Image frame) {
            media::resize_bicubic(frame, gh * patch, gw * patch, policy.checkpoint);
            frames.emplace_back(std::move(frame));
            if (frames.size() == tpatch) pack();
        });
    if (!frames.empty()) pack();
}

VisionEncoderBatch build_unit_encoder_batch(const PreparedVisionItem& item,
                                            std::uint32_t temporal_index, const VisionConfig& cfg) {
    if (temporal_index >=
        static_cast<std::uint32_t>(std::max<std::int32_t>(0, item.grid.temporal))) {
        throw std::out_of_range("build_unit_encoder_batch: temporal_index out of range");
    }
    const auto merge          = static_cast<std::int32_t>(cfg.spatial_merge_size);
    const auto side           = static_cast<std::int32_t>(cfg.position_grid_side);
    const auto m2             = static_cast<std::uint32_t>(merge * merge);
    const std::uint32_t fp    = item.grid.patches_per_frame();
    const std::uint32_t ffeat = fp / m2;
    if (ffeat == 0U || fp % m2 != 0U) {
        throw std::invalid_argument("VisionItem grid is incompatible with spatial_merge_size");
    }
    const std::size_t src_off =
        static_cast<std::size_t>(temporal_index) * fp * item.features_per_patch;
    const std::size_t src_cnt = static_cast<std::size_t>(fp) * item.features_per_patch;
    if (src_off + src_cnt > item.patches_bf16.size()) {
        throw std::out_of_range("build_unit_encoder_batch: patches_bf16 slice out of range");
    }

    VisionEncoderBatch out{};
    out.patch_spans.push_back(
        {reinterpret_cast<const std::byte*>(item.patches_bf16.data() + src_off),
         src_cnt * sizeof(std::uint16_t), MemoryKind::Cpu, -1});
    out.positions.resize(static_cast<std::size_t>(fp) * 2U);
    out.position_indices.reserve(static_cast<std::size_t>(fp) * 4U);
    out.position_weights.reserve(static_cast<std::size_t>(fp) * 4U);
    out.cu_seqlens = {0, static_cast<std::int32_t>(fp)};
    out.patches    = fp;
    out.features   = ffeat;

    const std::int32_t h = item.grid.height;
    const std::int32_t w = item.grid.width;
    std::size_t pidx     = 0;
    for (std::int32_t by = 0; by < h / merge; ++by) {
        for (std::int32_t bx = 0; bx < w / merge; ++bx) {
            for (std::int32_t iy = 0; iy < merge; ++iy) {
                for (std::int32_t ix = 0; ix < merge; ++ix) {
                    const std::int32_t y     = by * merge + iy;
                    const std::int32_t x     = bx * merge + ix;
                    out.positions[pidx]      = y;
                    out.positions[fp + pidx] = x;
                    ++pidx;
                    const float yf        = interp_coord(y, h, side);
                    const float xf        = interp_coord(x, w, side);
                    const std::int32_t y0 = static_cast<std::int32_t>(yf);
                    const std::int32_t x0 = static_cast<std::int32_t>(xf);
                    const std::int32_t y1 = std::min(y0 + 1, side - 1);
                    const std::int32_t x1 = std::min(x0 + 1, side - 1);
                    const float wy        = yf - static_cast<float>(y0);
                    const float wx        = xf - static_cast<float>(x0);
                    out.position_indices.push_back(y0 * side + x0);
                    out.position_indices.push_back(y0 * side + x1);
                    out.position_indices.push_back(y1 * side + x0);
                    out.position_indices.push_back(y1 * side + x1);
                    out.position_weights.push_back((1.0F - wy) * (1.0F - wx));
                    out.position_weights.push_back((1.0F - wy) * wx);
                    out.position_weights.push_back(wy * (1.0F - wx));
                    out.position_weights.push_back(wy * wx);
                }
            }
        }
    }
    return out;
}

std::vector<VisionEncoderBatch> build_encoder_batches(std::span<const PreparedVisionItem> items,
                                                      const VisionConfig& cfg,
                                                      std::uint32_t max_features_per_batch) {
    if (max_features_per_batch == 0) {
        throw std::invalid_argument("max_features_per_batch must be positive");
    }
    const auto merge = static_cast<std::int32_t>(cfg.spatial_merge_size);
    const auto side  = static_cast<std::int32_t>(cfg.position_grid_side);
    const auto m2    = static_cast<std::uint32_t>(merge * merge);

    std::vector<VisionEncoderBatch> batches;
    VisionEncoderBatch cur{};
    std::vector<std::int32_t> cur_x;
    cur.cu_seqlens.push_back(0);

    auto flush = [&]() {
        if (cur.features == 0) { return; }
        cur.positions.insert(cur.positions.end(), cur_x.begin(), cur_x.end());
        batches.push_back(std::move(cur));
        cur = VisionEncoderBatch{};
        cur.cu_seqlens.push_back(0);
        cur_x.clear();
    };

    for (const auto& item : items) {
        const std::uint32_t frame_patches  = item.grid.patches_per_frame();
        const std::uint32_t frame_features = frame_patches / m2;
        if (frame_features == 0 || frame_patches % m2 != 0) {
            throw std::invalid_argument("VisionItem grid is incompatible with spatial_merge_size");
        }
        if (frame_features > max_features_per_batch) {
            throw std::invalid_argument("single vision frame exceeds max_features_per_batch");
        }
        const std::int32_t h = item.grid.height;
        const std::int32_t w = item.grid.width;
        for (std::int32_t t = 0; t < item.grid.temporal; ++t) {
            if (cur.features > 0 && cur.features + frame_features > max_features_per_batch) {
                flush();
            }
            const std::size_t src_off =
                static_cast<std::size_t>(t) * frame_patches * item.features_per_patch;
            const std::size_t src_cnt =
                static_cast<std::size_t>(frame_patches) * item.features_per_patch;
            cur.patch_spans.push_back(
                {reinterpret_cast<const std::byte*>(item.patches_bf16.data() + src_off),
                 src_cnt * sizeof(std::uint16_t), MemoryKind::Cpu, -1});
            for (std::int32_t by = 0; by < h / merge; ++by) {
                for (std::int32_t bx = 0; bx < w / merge; ++bx) {
                    for (std::int32_t iy = 0; iy < merge; ++iy) {
                        for (std::int32_t ix = 0; ix < merge; ++ix) {
                            const std::int32_t y = by * merge + iy;
                            const std::int32_t x = bx * merge + ix;
                            cur.positions.push_back(y);
                            cur_x.push_back(x);
                            const float yf        = interp_coord(y, h, side);
                            const float xf        = interp_coord(x, w, side);
                            const std::int32_t y0 = static_cast<std::int32_t>(yf);
                            const std::int32_t x0 = static_cast<std::int32_t>(xf);
                            const std::int32_t y1 = std::min(y0 + 1, side - 1);
                            const std::int32_t x1 = std::min(x0 + 1, side - 1);
                            const float wy        = yf - static_cast<float>(y0);
                            const float wx        = xf - static_cast<float>(x0);
                            cur.position_indices.insert(
                                cur.position_indices.end(),
                                {y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1});
                            cur.position_weights.insert(cur.position_weights.end(),
                                                        {(1.0F - wy) * (1.0F - wx),
                                                         (1.0F - wy) * wx, wy * (1.0F - wx),
                                                         wy * wx});
                        }
                    }
                }
            }
            cur.patches += frame_patches;
            cur.features += frame_features;
            cur.cu_seqlens.push_back(static_cast<std::int32_t>(cur.patches));
        }
    }
    flush();
    return batches;
}

std::vector<model::MediaPlaceholder> locate_media(const model::MultimodalExpandInput& input) {
    constexpr std::string_view image_pad = "<|image_pad|>";
    constexpr std::string_view video_pad = "<|video_pad|>";
    std::vector<model::MediaPlaceholder> pads;
    const auto text = input.rendered_prompt;
    if (input.placeholders.empty()) {
        std::size_t pos = 0;
        while (pos < text.size()) {
            const auto v = text.find(video_pad, pos);
            pos          = std::min(text.find(image_pad, pos), v);
            if (pos == std::string_view::npos) break;
            const auto end = pos + (pos == v ? video_pad : image_pad).size();
            if (!text::overlaps(input.literal_spans, pos, end))
                pads.push_back({pos, end, pads.size(), pos == v});
            pos = end;
        }
    } else {
        for (const auto& ph : input.placeholders)
            if (!text::overlaps(input.literal_spans, ph.byte_begin, ph.byte_end))
                pads.push_back(ph);
        std::ranges::sort(pads, {}, &model::MediaPlaceholder::byte_begin);
    }
    if (pads.size() != input.media.size())
        throw std::invalid_argument("Qwen media and placeholder counts differ");
    std::size_t cursor = 0;
    std::vector<bool> seen(pads.size());
    for (const auto& ph : pads) {
        if (ph.byte_begin < cursor || ph.byte_end > text.size() || ph.byte_end <= ph.byte_begin ||
            ph.media_index >= pads.size() || seen[ph.media_index] ||
            input.media[ph.media_index].kind != (ph.is_video ? "video" : "image") ||
            text.substr(ph.byte_begin, ph.byte_end - ph.byte_begin) !=
                (ph.is_video ? video_pad : image_pad))
            throw std::invalid_argument("Invalid Qwen media placeholder");
        seen[ph.media_index] = true;
        cursor               = ph.byte_end;
    }
    return pads;
}

VisionPrompt expand_vision_prompt(const model::MultimodalExpandInput& input,
                                  std::span<const model::MediaPlaceholder> pads,
                                  std::span<const PreparedVisionItem> items) {
    VisionPrompt out;
    std::vector<std::size_t> ends;
    std::size_t cursor = 0;
    for (const auto& pad : pads) {
        if (pad.byte_begin < cursor || pad.byte_end > input.rendered_prompt.size() ||
            pad.byte_end <= pad.byte_begin || pad.media_index >= items.size()) {
            throw std::invalid_argument("invalid vision placeholder");
        }
        out.text.append(input.rendered_prompt.substr(cursor, pad.byte_begin - cursor));
        const auto& item = items[pad.media_index];
        if (pad.is_video &&
            item.timestamps.size() != static_cast<std::size_t>(item.grid.temporal)) {
            throw std::invalid_argument("video timestamps do not cover temporal grid");
        }
        for (std::int32_t t = 0; t < item.grid.temporal; ++t) {
            if (pad.is_video) {
                out.text += std::format("<{:.1f} seconds><|vision_start|>", item.timestamps[t]);
            }
            const auto begin = out.text.size();
            out.text.append(
                input.rendered_prompt.substr(pad.byte_begin, pad.byte_end - pad.byte_begin));
            out.units.push_back(
                {begin, out.text.size(), pad.media_index, static_cast<std::uint32_t>(t)});
            if (pad.is_video) out.text += "<|vision_end|>";
        }
        ends.push_back(out.text.size());
        cursor = pad.byte_end;
    }
    out.text.append(input.rendered_prompt.substr(cursor));

    const auto map = [&](std::size_t pos) {
        const auto next =
            std::ranges::upper_bound(pads, pos, {}, &model::MediaPlaceholder::byte_end);
        if (pos > input.rendered_prompt.size() || (next != pads.end() && next->byte_begin < pos)) {
            throw std::invalid_argument("invalid prompt boundary inside or beyond media");
        }
        const auto n = static_cast<std::size_t>(next - pads.begin());
        return n ? ends[n - 1] + (pos - pads[n - 1].byte_end) : pos;
    };
    for (const auto span : input.literal_spans)
        out.literals.push_back({map(span.begin), map(span.end)});
    for (const auto cut : input.segment_boundaries) out.cuts.push_back(map(cut));
    for (const auto marker : input.semantic_byte_boundaries) out.markers.push_back(map(marker));
    return out;
}

MropePositions compute_mrope_positions(std::uint32_t seq_len,
                                       std::span<const PreparedVisionItem> items,
                                       std::span<const MediaTokenRun> runs,
                                       const VisionConfig& cfg) {
    MropePositions out{};
    out.positions.assign(static_cast<std::size_t>(seq_len) * 3U, 0);
    auto set = [&](int axis, std::size_t idx, std::int32_t val) {
        out.positions[static_cast<std::size_t>(axis) * seq_len + idx] = val;
    };

    const std::int32_t merge = static_cast<std::int32_t>(cfg.spatial_merge_size);
    std::int32_t current     = 0;
    std::int32_t maximum     = -1;
    std::uint32_t cursor     = 0;

    auto assign_text = [&](std::uint32_t begin, std::uint32_t end) {
        for (std::uint32_t i = begin; i < end; ++i) {
            set(0, i, current);
            set(1, i, current);
            set(2, i, current);
            maximum = std::max(maximum, current);
            ++current;
        }
    };

    for (const auto& run : runs) {
        if (run.token_begin < cursor || run.token_begin + run.token_count > seq_len) {
            throw std::invalid_argument("compute_mrope_positions: unsorted or out-of-range run");
        }
        assign_text(cursor, run.token_begin);
        if (run.item_index >= items.size()) {
            throw std::out_of_range("compute_mrope_positions: item_index out of range");
        }
        const auto& item      = items[run.item_index];
        const std::int32_t gh = item.grid.height / merge;
        const std::int32_t gw = item.grid.width / merge;
        if (run.token_count != static_cast<std::uint32_t>(gh * gw)) {
            throw std::invalid_argument("compute_mrope_positions: run length mismatch vs grid");
        }
        std::uint32_t idx = run.token_begin;
        for (std::int32_t y = 0; y < gh; ++y) {
            for (std::int32_t x = 0; x < gw; ++x, ++idx) {
                set(0, idx, current);
                set(1, idx, current + y);
                set(2, idx, current + x);
                maximum = std::max({maximum, current, current + y, current + x});
            }
        }
        current += std::max(gh, gw);
        cursor = run.token_begin + run.token_count;
    }
    assign_text(cursor, seq_len);
    out.rope_delta = maximum + 1 - static_cast<std::int32_t>(seq_len);
    return out;
}

} // namespace ninfer::models::qwen::vision
