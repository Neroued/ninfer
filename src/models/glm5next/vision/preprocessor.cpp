#include "glm5next/vision/preprocessor.h"

#include "ninfer/error.h"
#include "ninfer/media/image_transform.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::glm5next::vision {
namespace {

constexpr std::string_view kImageStart = "<|begin_of_image|>";
constexpr std::string_view kImagePad   = "<|image|>";
constexpr std::string_view kImageEnd   = "<|end_of_image|>";
constexpr std::string_view kVideoStart = "<|begin_of_video|>";
constexpr std::string_view kVideoPad   = "<|video|>";
constexpr std::string_view kVideoEnd   = "<|end_of_video|>";

[[noreturn]] void fail_budget(std::string message) {
    throw RequestError(RequestErrorKind::MediaBudgetExceeded, std::move(message));
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a != 0U && b > std::numeric_limits<std::size_t>::max() / a) {
        fail_budget("GLM media geometry exceeds addressable capacity");
    }
    return a * b;
}

std::uint16_t float_to_bf16_rne(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

std::array<std::array<std::uint16_t, 256>, 3>
make_norm_lut(const GlmMediaProcessorConfig& cfg) noexcept {
    std::array<std::array<std::uint16_t, 256>, 3> lut{};
    for (int c = 0; c < 3; ++c) {
        const float mean = cfg.mean[c] * 255.0F;
        const float std  = cfg.std[c] * 255.0F;
        for (int p = 0; p < 256; ++p) {
            lut[c][static_cast<std::size_t>(p)] = float_to_bf16_rne((static_cast<float>(p) - mean) / std);
        }
    }
    return lut;
}

struct CanvasSize {
    int height = 0;
    int width  = 0;
};

CanvasSize compute_canvas(int frames, int h, int w, const GlmMediaProcessorConfig& c) {
    if (frames <= 0 || h <= 0 || w <= 0) {
        throw std::invalid_argument("invalid GLM media dimensions");
    }
    const auto factor = checked_mul(checked_mul(c.patch_size, c.merge_size), c.patch_expand_factor);
    const auto spatial = checked_mul(c.patch_size, c.merge_size);
    const auto volume_per_token =
        checked_mul(c.temporal_patch_size, checked_mul(spatial, spatial));
    const auto minimum = checked_mul(c.min_tokens, volume_per_token);
    const auto maximum = checked_mul(c.max_tokens, volume_per_token);
    const auto align   = [&](std::size_t value) {
        return checked_mul((value + factor - 1U) / factor, factor);
    };
    auto bh = align(static_cast<std::size_t>(h));
    auto bw = align(static_cast<std::size_t>(w));
    const auto pixels = [&](std::size_t height, std::size_t width) {
        return checked_mul(static_cast<std::size_t>(frames), checked_mul(height, width));
    };
    const auto fit = [&] {
        if (pixels(factor, factor) > maximum) {
            fail_budget("GLM video cannot fit one aligned spatial block per temporal group");
        }
        int low  = 1;
        int high = h;
        bh = bw = factor;
        while (low <= high) {
            const int ch = (low + high) / 2;
            const int cw = std::max(
                1, static_cast<int>(std::floor(static_cast<double>(w) * ch / static_cast<double>(h))));
            const auto ah = align(static_cast<std::size_t>(ch));
            const auto aw = align(static_cast<std::size_t>(cw));
            if (pixels(ah, aw) <= maximum) {
                bh  = ah;
                bw  = aw;
                low = ch + 1;
            } else {
                high = ch - 1;
            }
        }
    };
    if (pixels(bh, bw) > maximum) {
        fit();
    } else if (pixels(bh, bw) < minimum) {
        const double scale =
            std::sqrt(static_cast<double>(minimum) /
                      (static_cast<double>(frames) * static_cast<double>(h) * static_cast<double>(w)));
        bh = align(std::max<std::size_t>(1U, static_cast<std::size_t>(std::ceil(h * scale))));
        bw = align(std::max<std::size_t>(1U, static_cast<std::size_t>(std::ceil(w * scale))));
        if (pixels(bh, bw) > maximum) fit();
    }
    if (bh > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        bw > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        fail_budget("GLM resized media dimensions exceed int32");
    }
    return {static_cast<int>(bh), static_cast<int>(bw)};
}

std::vector<int> sample_video_indices(const media::decode::VideoSource& source,
                                      const GlmProcessorConfig& c) {
    const int total       = source.total_frames;
    const double duration = source.duration > 0.0
                                ? source.duration
                                : std::nearbyint(static_cast<double>(total - 1) / source.fps) + 1.0;
    const int count = static_cast<int>(
        std::min(static_cast<double>(c.max_video_frames), std::floor(duration * c.video_fps)));
    if (count <= 0) return {0};
    std::vector<int> out;
    if (total < count) {
        out.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            out.push_back(static_cast<int>(
                std::floor(static_cast<double>(i) * total / static_cast<double>(count))));
        }
    } else {
        double next                = 0.0;
        const double interval      = 1.0 / (c.video.temporal_patch_size * c.video_fps);
        const double frame_seconds = 1.0 / source.fps;
        for (int i = 0; i < total; ++i) {
            if (i * frame_seconds < next) continue;
            next += interval;
            out.push_back(i);
            if (next >= static_cast<int>(duration)) break;
        }
    }
    if (out.size() != static_cast<std::size_t>(count)) {
        const int first = out.size() < static_cast<std::size_t>(count) && !out.empty() ? out.front() : 0;
        const int last =
            out.size() < static_cast<std::size_t>(count) && !out.empty() ? out.back() : total - 1;
        out.clear();
        out.reserve(static_cast<std::size_t>(count));
        // Match NumPy linspace's step-first arithmetic before flooring source frame indices.
        const double step = count > 1 ? static_cast<double>(last - first) / (count - 1) : 0.0;
        for (int i = 0; i < count; ++i) {
            out.push_back(static_cast<int>(std::floor(first + i * step)));
        }
        if (count > 1) out.back() = last;
    }
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void pack_temporal_group(std::span<const media::decode::Image* const> frames,
                         const VisionGrid& grid, const GlmMediaProcessorConfig& c,
                         const std::array<std::array<std::uint16_t, 256>, 3>& lut,
                         const std::function<void()>& checkpoint, std::uint16_t* dst) {
    const int merge  = static_cast<int>(c.merge_size);
    const int patch  = static_cast<int>(c.patch_size);
    const int tpatch = static_cast<int>(c.temporal_patch_size);
    for (int by = 0; by < grid.height; by += merge) {
        if (checkpoint) checkpoint();
        for (int bx = 0; bx < grid.width; bx += merge) {
            for (int dy = 0; dy < merge; ++dy) {
                for (int dx = 0; dx < merge; ++dx) {
                    for (int channel = 0; channel < 3; ++channel) {
                        for (int dt = 0; dt < tpatch; ++dt) {
                            const auto& frame = *frames[static_cast<std::size_t>(dt)];
                            for (int py = 0; py < patch; ++py) {
                                const int y = (by + dy) * patch + py;
                                for (int px = 0; px < patch; ++px) {
                                    const int x = (bx + dx) * patch + px;
                                    const std::uint8_t pixel =
                                        (y < frame.height && x < frame.width)
                                            ? frame.rgb[(static_cast<std::size_t>(y) *
                                                             static_cast<std::size_t>(frame.width) +
                                                         static_cast<std::size_t>(x)) *
                                                            3U +
                                                        static_cast<std::size_t>(channel)]
                                            : 0U;
                                    *dst++ = lut[channel][pixel];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

PreparedVisionItem build_image_layout(media::decode::ImageInfo image,
                                      const GlmMediaProcessorConfig& c) {
    const auto [grid, content] =
        compute_glm_geometry(static_cast<int>(c.temporal_patch_size), image.height, image.width, c);
    PreparedVisionItem item{};
    item.modality           = MediaModality::Image;
    item.grid               = grid;
    item.content_size       = content;
    item.patch_count        = grid.total_patches();
    item.feature_count      = item.patch_count / (c.merge_size * c.merge_size);
    item.features_per_patch = c.features_per_patch();
    return item;
}

} // namespace

std::vector<std::uint8_t> decode_media_uri(std::string_view uri,
                                           const media::MediaAcquirePolicy& policy) {
    return media::acquire_media(uri, policy);
}

std::pair<VisionGrid, ContentSize> compute_glm_geometry(int frames, int height, int width,
                                                        const GlmMediaProcessorConfig& c) {
    const int tpatch = static_cast<int>(c.temporal_patch_size);
    const int padded = ((frames + tpatch - 1) / tpatch) * tpatch;
    const auto size  = compute_canvas(padded, height, width, c);
    const auto spatial = checked_mul(c.patch_size, c.merge_size);
    const auto minimum =
        checked_mul(c.min_tokens, checked_mul(c.temporal_patch_size, checked_mul(spatial, spatial)));
    double scale =
        std::min(static_cast<double>(size.height) / height, static_cast<double>(size.width) / width);
    if (checked_mul(static_cast<std::size_t>(padded),
                    checked_mul(static_cast<std::size_t>(height), static_cast<std::size_t>(width))) >=
        minimum) {
        scale = std::min(1.0, scale);
    }
    ContentSize content{
        std::max(1, std::min(size.height, static_cast<int>(std::floor(height * scale)))),
        std::max(1, std::min(size.width, static_cast<int>(std::floor(width * scale)))),
    };
    VisionGrid grid{
        padded / tpatch,
        size.height / static_cast<int>(c.patch_size),
        size.width / static_cast<int>(c.patch_size),
    };
    (void)checked_mul(static_cast<std::size_t>(grid.temporal),
                      checked_mul(static_cast<std::size_t>(grid.height),
                                  static_cast<std::size_t>(grid.width)));
    return {grid, content};
}

std::vector<MediaPlaceholder> locate_glm_media(const model::MultimodalExpandInput& input) {
    std::vector<MediaPlaceholder> pads;
    const auto text = input.rendered_prompt;
    if (input.placeholders.empty()) {
        std::size_t pos = 0;
        while (pos < text.size()) {
            const auto v = text.find(kVideoPad, pos);
            pos          = std::min(text.find(kImagePad, pos), v);
            if (pos == std::string_view::npos) break;
            const bool is_video = (pos == v);
            const auto token    = is_video ? kVideoPad : kImagePad;
            const auto end      = pos + token.size();
            if (!text::overlaps(input.literal_spans, pos, end)) {
                pads.push_back({pos, end, pads.size(), is_video});
            }
            pos = end;
        }
    } else {
        for (const auto& ph : input.placeholders) {
            if (!text::overlaps(input.literal_spans, ph.byte_begin, ph.byte_end)) {
                pads.push_back(ph);
            }
        }
        std::ranges::sort(pads, {}, &MediaPlaceholder::byte_begin);
    }
    if (pads.size() != input.media.size()) {
        throw std::invalid_argument("GLM media and placeholder counts differ");
    }
    std::size_t cursor = 0;
    std::vector<bool> seen(pads.size());
    for (const auto& ph : pads) {
        const auto start  = ph.is_video ? kVideoStart : kImageStart;
        const auto token  = ph.is_video ? kVideoPad : kImagePad;
        const auto finish = ph.is_video ? kVideoEnd : kImageEnd;
        if (ph.byte_begin < cursor || ph.byte_end > text.size() || ph.byte_end <= ph.byte_begin ||
            ph.media_index >= pads.size() || seen[ph.media_index] ||
            input.media[ph.media_index].kind != (ph.is_video ? "video" : "image") ||
            text.substr(ph.byte_begin, ph.byte_end - ph.byte_begin) != token ||
            ph.byte_begin < start.size() || ph.byte_end + finish.size() > text.size() ||
            text.substr(ph.byte_begin - start.size(), start.size()) != start ||
            text.substr(ph.byte_end, finish.size()) != finish ||
            text::overlaps(input.literal_spans, ph.byte_begin - start.size(),
                           ph.byte_end + finish.size())) {
            throw std::invalid_argument("Invalid GLM media placeholder");
        }
        seen[ph.media_index] = true;
        cursor               = ph.byte_end;
    }
    return pads;
}

VisionPrompt expand_glm_vision_prompt(const model::MultimodalExpandInput& input,
                                      std::span<const MediaPlaceholder> pads,
                                      std::span<const PreparedVisionItem> items) {
    VisionPrompt out;
    std::vector<std::size_t> ends;
    ends.reserve(pads.size());
    std::size_t cursor = 0;
    for (const auto& pad : pads) {
        if (pad.byte_begin < cursor || pad.byte_end > input.rendered_prompt.size() ||
            pad.byte_end <= pad.byte_begin || pad.media_index >= items.size()) {
            throw std::invalid_argument("invalid GLM vision placeholder");
        }
        out.text.append(input.rendered_prompt.substr(cursor, pad.byte_begin - cursor));
        const auto& item = items[pad.media_index];
        if (!pad.is_video) {
            const auto begin = out.text.size();
            out.text.append(kImagePad);
            out.units.push_back({begin, out.text.size(), pad.media_index, 0U});
        } else {
            if (item.timestamps.size() != static_cast<std::size_t>(item.grid.temporal)) {
                throw std::invalid_argument("GLM video timestamps do not cover temporal grid");
            }
            for (std::int32_t t = 0; t < item.grid.temporal; ++t) {
                out.text.append(kImageStart);
                const auto begin = out.text.size();
                out.text.append(kImagePad);
                out.units.push_back(
                    {begin, out.text.size(), pad.media_index, static_cast<std::uint32_t>(t)});
                out.text.append(kImageEnd);
                out.text +=
                    std::to_string(static_cast<std::uint64_t>(item.timestamps[static_cast<std::size_t>(t)])) +
                    ".0 seconds";
            }
        }
        ends.push_back(out.text.size());
        cursor = pad.byte_end;
    }
    out.text.append(input.rendered_prompt.substr(cursor));

    const auto map = [&](std::size_t pos) {
        const auto next = std::ranges::upper_bound(pads, pos, {}, &MediaPlaceholder::byte_end);
        if (pos > input.rendered_prompt.size() || (next != pads.end() && next->byte_begin < pos)) {
            throw std::invalid_argument("invalid prompt boundary inside or beyond media");
        }
        const auto n = static_cast<std::size_t>(next - pads.begin());
        return n ? ends[n - 1] + (pos - pads[n - 1].byte_end) : pos;
    };
    for (const auto span : input.literal_spans) {
        out.literals.push_back({map(span.begin), map(span.end)});
    }
    for (const auto cut : input.segment_boundaries) out.cuts.push_back(map(cut));
    for (const auto marker : input.semantic_byte_boundaries) out.markers.push_back(map(marker));
    return out;
}

InspectedMediaMeta inspect_glm_image_meta(std::span<const std::uint8_t> bytes,
                                          const GlmProcessorConfig& cfg,
                                          const media::decode::Policy& policy) {
    return {build_image_layout(media::decode::inspect_image(bytes, policy), cfg.image), {}};
}

PreparedVisionItem preprocess_glm_image_bytes(std::span<const std::uint8_t> bytes,
                                              const GlmProcessorConfig& cfg,
                                              const media::decode::Policy& policy) {
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    auto item                  = build_image_layout({image.width, image.height}, cfg.image);
    media::resize_bicubic_uint8(image, item.content_size.height, item.content_size.width,
                                policy.checkpoint);
    const auto lut = make_norm_lut(cfg.image);
    item.patches_bf16.resize(static_cast<std::size_t>(item.patch_count) * item.features_per_patch);
    std::vector<const media::decode::Image*> frames(cfg.image.temporal_patch_size, &image);
    pack_temporal_group(frames, item.grid, cfg.image, lut, policy.checkpoint,
                        item.patches_bf16.data());
    return item;
}

InspectedMediaMeta inspect_glm_video_meta(std::span<const std::uint8_t> bytes,
                                          const GlmProcessorConfig& cfg,
                                          const media::decode::Policy& policy) {
    media::decode::VideoSelection sel{};
    sel.source  = media::decode::probe_video(bytes, policy);
    sel.indices = sample_video_indices(sel.source, cfg);
    auto video  = media::decode::inspect_video(bytes, policy, sel);

    const auto [grid, content] =
        compute_glm_geometry(video.sampled_frames, video.height, video.width, cfg.video);
    PreparedVisionItem item{};
    item.modality           = MediaModality::Video;
    item.grid               = grid;
    item.content_size       = content;
    item.patch_count        = grid.total_patches();
    item.feature_count      = item.patch_count / (cfg.video.merge_size * cfg.video.merge_size);
    item.features_per_patch = cfg.video.features_per_patch();
    item.timestamps.reserve(static_cast<std::size_t>(grid.temporal));
    for (std::size_t i = 0; i < video.indices.size(); i += cfg.video.temporal_patch_size) {
        item.timestamps.push_back(std::floor(video.indices[i] / video.fps));
    }
    return {std::move(item), std::move(video)};
}

void stream_glm_video_units(std::span<const std::uint8_t> bytes, const GlmProcessorConfig& cfg,
                            const InspectedMediaMeta& meta, std::size_t begin, std::size_t end,
                            const media::decode::Policy& policy,
                            const std::function<void(PreparedVisionItem)>& consume) {
    if (begin >= end || end > static_cast<std::size_t>(meta.layout.grid.temporal)) {
        throw std::invalid_argument("invalid GLM video temporal interval");
    }
    const auto tpatch = static_cast<std::size_t>(cfg.video.temporal_patch_size);
    const auto lut    = make_norm_lut(cfg.video);
    auto temporal     = begin;
    std::vector<media::decode::Image> frames;
    frames.reserve(tpatch);
    std::vector<const media::decode::Image*> group(tpatch);

    auto pack = [&] {
        PreparedVisionItem unit{};
        unit.modality           = MediaModality::Video;
        unit.grid               = {1, meta.layout.grid.height, meta.layout.grid.width};
        unit.content_size       = meta.layout.content_size;
        unit.timestamps         = {meta.layout.timestamps[temporal++]};
        unit.patch_count        = unit.grid.total_patches();
        unit.feature_count      = unit.patch_count / (cfg.video.merge_size * cfg.video.merge_size);
        unit.features_per_patch = meta.layout.features_per_patch;
        unit.patches_bf16.resize(static_cast<std::size_t>(unit.patch_count) *
                                 unit.features_per_patch);
        for (std::size_t k = 0; k < tpatch; ++k) {
            group[k] = &frames[std::min(k, frames.size() - 1U)];
        }
        pack_temporal_group(group, unit.grid, cfg.video, lut, policy.checkpoint,
                            unit.patches_bf16.data());
        frames.clear();
        consume(std::move(unit));
    };

    media::decode::decode_video_frames(
        bytes, policy, meta.video, begin * tpatch,
        std::min(end * tpatch, meta.video.indices.size()), [&](media::decode::Image frame) {
            media::resize_bicubic_uint8(frame, meta.layout.content_size.height,
                                        meta.layout.content_size.width, policy.checkpoint);
            frames.emplace_back(std::move(frame));
            if (frames.size() == tpatch) pack();
        });
    if (!frames.empty()) pack();
}

PreparedVisionItem preprocess_glm_video_bytes(std::span<const std::uint8_t> bytes,
                                              const GlmProcessorConfig& cfg,
                                              const media::decode::Policy& policy) {
    const auto meta = inspect_glm_video_meta(bytes, cfg, policy);
    auto item       = meta.layout;
    item.patches_bf16.reserve(static_cast<std::size_t>(item.patch_count) * item.features_per_patch);
    stream_glm_video_units(
        bytes, cfg, meta, 0U, static_cast<std::size_t>(item.grid.temporal), policy,
        [&](PreparedVisionItem unit) {
            item.patches_bf16.insert(item.patches_bf16.end(), unit.patches_bf16.begin(),
                                     unit.patches_bf16.end());
        });
    return item;
}

GlmVisionEncoderBatch build_glm_unit_encoder_batch(const PreparedVisionItem& item,
                                                   std::uint32_t temporal_index,
                                                   std::uint32_t merge_size) {
    if (temporal_index >= static_cast<std::uint32_t>(std::max<std::int32_t>(0, item.grid.temporal))) {
        throw std::out_of_range("build_glm_unit_encoder_batch: temporal_index out of range");
    }
    const auto merge          = static_cast<std::int32_t>(merge_size);
    const auto m2             = merge_size * merge_size;
    const std::uint32_t fp    = item.grid.patches_per_frame();
    const std::uint32_t ffeat = m2 ? (fp / m2) : 0U;
    if (merge <= 0 || ffeat == 0U || fp % m2 != 0U) {
        throw std::invalid_argument("GLM VisionItem grid is incompatible with merge_size");
    }
    const std::size_t src_off =
        static_cast<std::size_t>(temporal_index) * fp * item.features_per_patch;
    const std::size_t src_cnt = static_cast<std::size_t>(fp) * item.features_per_patch;
    if (src_off + src_cnt > item.patches_bf16.size()) {
        throw std::out_of_range("build_glm_unit_encoder_batch: patches_bf16 slice out of range");
    }

    GlmVisionEncoderBatch out{};
    out.patch_spans.push_back(
        {reinterpret_cast<const std::byte*>(item.patches_bf16.data() + src_off),
         src_cnt * sizeof(std::uint16_t), MemoryKind::Cpu, -1});
    out.positions.resize(static_cast<std::size_t>(fp) * 2U);
    out.cu_seqlens = {0, static_cast<std::int32_t>(fp)};
    out.patches    = fp;
    out.features   = ffeat;

    std::size_t pidx = 0;
    for (std::int32_t by = 0; by < item.grid.height; by += merge) {
        for (std::int32_t bx = 0; bx < item.grid.width; bx += merge) {
            for (std::int32_t dy = 0; dy < merge; ++dy) {
                for (std::int32_t dx = 0; dx < merge; ++dx) {
                    out.positions[pidx]      = by + dy;
                    out.positions[fp + pidx] = bx + dx;
                    ++pidx;
                }
            }
        }
    }
    return out;
}

} // namespace ninfer::models::glm5next::vision
