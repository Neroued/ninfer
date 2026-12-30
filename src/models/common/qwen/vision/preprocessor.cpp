#include "common/qwen/vision/preprocessor.h"

#include "ninfer/media/audio.h"
#include "ninfer/media/image_transform.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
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

// ============================================================================
// MiniCPM-V 4.7 image slicing, patch extraction, nearest-neighbor position IDs,
// and Canvas 3D M-RoPE helpers
// ============================================================================

int minicpm_ensure_divide(double length, int divisor) {
    return std::max<int>(static_cast<int>(std::nearbyint(length / static_cast<double>(divisor))) *
                             divisor,
                         divisor);
}

std::optional<std::pair<int, int>> minicpm_sliced_grid(int orig_w, int orig_h, int scale_resolution,
                                                       int max_slice_nums, bool never_split) {
    if (orig_w <= 0 || orig_h <= 0 || scale_resolution <= 0 || max_slice_nums <= 0) {
        throw std::invalid_argument("invalid MiniCPM image slice configuration");
    }
    const double log_ratio = std::log(static_cast<double>(orig_w) / static_cast<double>(orig_h));
    const double ratio     = static_cast<double>(orig_w) * static_cast<double>(orig_h) /
                         (static_cast<double>(scale_resolution) * scale_resolution);
    const int multiple = std::min<int>(static_cast<int>(std::ceil(ratio)), max_slice_nums);
    if (multiple <= 1 || never_split) { return std::nullopt; }
    int best_cols  = 1;
    int best_rows  = 1;
    double min_err = std::numeric_limits<double>::infinity();
    for (int split_num : {multiple - 1, multiple, multiple + 1}) {
        if (split_num <= 1 || split_num > max_slice_nums) { continue; }
        for (int m = 1; m <= split_num; ++m) {
            if (split_num % m != 0) { continue; }
            const int cols   = m;
            const int rows   = split_num / m;
            const double err = std::abs(
                log_ratio - std::log(static_cast<double>(cols) / static_cast<double>(rows)));
            if (err < min_err) {
                min_err   = err;
                best_cols = cols;
                best_rows = rows;
            }
        }
    }
    return std::pair{best_cols, best_rows};
}

std::pair<int, int> minicpm_best_resize(double width, double height, int scale_resolution,
                                        int size_divisor, bool allow_upscale) {
    if ((width * height > static_cast<double>(scale_resolution) * scale_resolution) ||
        allow_upscale) {
        const double r = width / height;
        height         = std::floor(static_cast<double>(scale_resolution) / std::sqrt(r));
        width          = std::floor(height * r);
    }
    return {minicpm_ensure_divide(width, size_divisor),
            minicpm_ensure_divide(height, size_divisor)};
}

std::pair<int, int> minicpm_refine_size(int orig_w, int orig_h, int cols, int rows,
                                        int scale_resolution, int size_divisor,
                                        bool allow_upscale) {
    const int rw        = minicpm_ensure_divide(static_cast<double>(orig_w), cols);
    const int rh        = minicpm_ensure_divide(static_cast<double>(orig_h), rows);
    const auto [gw, gh] = minicpm_best_resize(static_cast<double>(rw) / cols,
                                              static_cast<double>(rh) / rows, scale_resolution,
                                              size_divisor, allow_upscale);
    return {gw * cols, gh * rows};
}

media::decode::Image crop_rgb(const media::decode::Image& image, int x0, int y0, int w, int h) {
    media::decode::Image out;
    out.width  = w;
    out.height = h;
    out.rgb.resize(static_cast<std::size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        const std::uint8_t* src =
            image.rgb.data() + (static_cast<std::size_t>(y0 + y) * image.width + x0) * 3;
        std::uint8_t* dst = out.rgb.data() + static_cast<std::size_t>(y) * w * 3;
        std::memcpy(dst, src, static_cast<std::size_t>(w) * 3);
    }
    return out;
}

void append_minicpm_image_patches(const media::decode::Image& image, int patch_size,
                                  int padded_patch_width, std::span<std::uint16_t> out,
                                  std::size_t& cursor,
                                  const std::function<void()>& checkpoint) {
    const auto& lut = norm_lut();
    const int gh    = image.height / patch_size;
    const int gw    = image.width / patch_size;
    for (int gy = 0; gy < gh; ++gy) {
        if (checkpoint) { checkpoint(); }
        for (int gx = 0; gx < gw; ++gx) {
            if (cursor > out.size() ||
                out.size() - cursor < static_cast<std::size_t>(padded_patch_width)) {
                throw std::logic_error("MiniCPM Vision patch writer exceeded its allocation");
            }
            std::uint16_t* dst = out.data() + cursor;
            std::size_t local  = 0;
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < patch_size; ++py) {
                    const std::uint8_t* src =
                        image.rgb.data() +
                        (static_cast<std::size_t>(gy * patch_size + py) * image.width +
                         static_cast<std::size_t>(gx * patch_size)) *
                            3 +
                        static_cast<std::size_t>(c);
                    for (int px = 0; px < patch_size; ++px) {
                        dst[local++] = lut[src[static_cast<std::size_t>(px) * 3]];
                    }
                }
            }
            while (local < static_cast<std::size_t>(padded_patch_width)) { dst[local++] = 0; }
            cursor += local;
        }
    }
}

// Match PyTorch `get_vision_nearest_position_ids`:
//   boundaries = torch.arange(1 / side, 1.0, 1 / side)  (float32, len = side - 1)
//   bucket = torch.bucketize(torch.arange(size) / size, boundaries, right=True)
std::vector<std::int32_t> nearest_buckets(std::int32_t size, std::int32_t side) {
    std::vector<float> boundaries;
    boundaries.reserve(static_cast<std::size_t>(std::max(0, side - 1)));
    const double step = 1.0 / static_cast<double>(side);
    for (std::int32_t k = 0; k < side - 1; ++k) {
        const float value = static_cast<float>(step + static_cast<double>(k) * step);
        if (value < 1.0F) { boundaries.push_back(value); }
    }
    std::vector<std::int32_t> out(static_cast<std::size_t>(size), 0);
    for (std::int32_t i = 0; i < size; ++i) {
        const float coord = static_cast<float>(i) / static_cast<float>(size);
        const auto it     = std::upper_bound(boundaries.begin(), boundaries.end(), coord);
        out[static_cast<std::size_t>(i)] =
            std::min(side - 1, static_cast<std::int32_t>(it - boundaries.begin()));
    }
    return out;
}

void append_minicpm_batch_grid(VisionEncoderBatch& out, const VisionGrid& g,
                               const VisionConfig& cfg) {
    const std::int32_t side       = static_cast<std::int32_t>(cfg.position_grid_side);
    const std::int32_t win        = static_cast<std::int32_t>(cfg.window_kernel_size);
    const std::int32_t mrg        = static_cast<std::int32_t>(cfg.spatial_merge_size);
    const std::int32_t align      = static_cast<std::int32_t>(cfg.spatial_align());
    const std::int32_t h          = g.height;
    const std::int32_t w          = g.width;
    if (h <= 0 || w <= 0 || (h % align) != 0 || (w % align) != 0) {
        throw std::invalid_argument("MiniCPM Vision grid is incompatible with spatial alignment");
    }
    const std::int32_t base_patch = out.cu_seqlens.back();
    const std::int32_t base_down  = out.downsampled_cu_seqlens.back();
    const auto bh                 = nearest_buckets(h, side);
    const auto bw                 = nearest_buckets(w, side);
    for (std::int32_t y = 0; y < h; ++y) {
        for (std::int32_t x = 0; x < w; ++x) {
            out.position_indices.push_back(bh[static_cast<std::size_t>(y)] * side +
                                           bw[static_cast<std::size_t>(x)]);
        }
    }
    const std::int32_t nwh = h / win;
    const std::int32_t nww = w / win;
    for (std::int32_t wy = 0; wy < nwh; ++wy) {
        for (std::int32_t wx = 0; wx < nww; ++wx) {
            for (std::int32_t dy = 0; dy < win; ++dy) {
                for (std::int32_t dx = 0; dx < win; ++dx) {
                    out.window_index.push_back(base_patch + (wy * win + dy) * w + (wx * win + dx));
                }
            }
        }
    }
    const std::int32_t dh = h / win;
    const std::int32_t dw = w / win;
    const std::int32_t mh = dh / mrg;
    const std::int32_t mw = dw / mrg;
    for (std::int32_t my = 0; my < mh; ++my) {
        for (std::int32_t mx = 0; mx < mw; ++mx) {
            for (std::int32_t dy = 0; dy < mrg; ++dy) {
                for (std::int32_t dx = 0; dx < mrg; ++dx) {
                    out.resampler_index.push_back(base_down + (my * mrg + dy) * dw +
                                                  (mx * mrg + dx));
                }
            }
        }
    }
    const std::uint32_t fp = static_cast<std::uint32_t>(h * w);
    const std::uint32_t ff = fp / static_cast<std::uint32_t>(cfg.raw_patches_per_token());
    out.patches += fp;
    out.features += ff;
    out.cu_seqlens.push_back(base_patch + static_cast<std::int32_t>(fp));
    out.downsampled_cu_seqlens.push_back(base_down + dh * dw);
}

std::pair<int, int> compute_canvas_llm_grid(int n_tokens, int vh, int vw) {
    if (n_tokens <= 0 || vh <= 0 || vw <= 0) { return {0, 0}; }
    const int vit_total = vh * vw;
    if (vit_total == n_tokens) { return {vh, vw}; }
    if (vit_total < n_tokens) { return {0, 0}; }
    const int factor = static_cast<int>(std::nearbyint(std::sqrt(double(vit_total) / n_tokens)));
    if (factor > 0 && vh % factor == 0 && vw % factor == 0) {
        const int h = vh / factor, w = vw / factor;
        if (h * w == n_tokens) { return {h, w}; }
    }
    const double ratio = double(vh) / double(vw);
    const int w = std::max(1, static_cast<int>(std::nearbyint(std::sqrt(double(n_tokens) / ratio))));
    const int h = n_tokens / w;
    if (h * w == n_tokens && h > 0) { return {h, w}; }
    return {0, 0};
}

std::vector<int> canvas_linspace_round(int stop, int count) {
    std::vector<int> out(static_cast<std::size_t>(count), 0);
    if (count <= 1) { return out; }
    const double step = static_cast<double>(stop) / static_cast<double>(count - 1);
    for (int i = 0; i < count; ++i) {
        out[static_cast<std::size_t>(i)] =
            i == count - 1 ? stop : static_cast<int>(std::nearbyint(static_cast<double>(i) * step));
    }
    return out;
}

struct CanvasSpanInfo {
    std::size_t bs = 0;
    std::size_t be = 0;
    int vh         = 0;
    int vw         = 0;
};

struct CanvasRawGroup {
    CanvasSpanInfo thumbnail;
    std::vector<CanvasSpanInfo> slices;
};

struct CanvasGroup {
    bool is_video = false;
    std::vector<CanvasRawGroup> frames;
    std::vector<std::size_t> frame_ends;
    std::size_t group_end = 0;
};

MropePositions paint_canvas_groups(std::size_t length, const std::vector<CanvasGroup>& groups) {
    MropePositions out{};
    out.positions.assign(length * 3U, 0);
    auto set = [&](int axis, std::size_t index, std::int32_t value) {
        out.positions[static_cast<std::size_t>(axis) * length + index] = value;
    };

    auto paint_frame = [&](const CanvasRawGroup& vf, std::size_t frame_end, std::int32_t& pos) {
        const auto& thumb           = vf.thumbnail;
        const std::size_t im_start_p = thumb.bs > 0 ? thumb.bs - 1 : 0;
        const std::int32_t base     = pos;
        const std::int32_t halo_lo  = std::max(base - 1, 0);
        const int n_thumb           = static_cast<int>(thumb.be - thumb.bs);
        const auto [llm_th, llm_tw] = compute_canvas_llm_grid(n_thumb, thumb.vh, thumb.vw);

        int rows = 0, cols = 0, llm_sh = 0, llm_sw = 0, canvas_h = 1, canvas_w = 1;
        if (!vf.slices.empty()) {
            cols = static_cast<int>(vf.slices.size());
            for (std::size_t k = 0; k + 1 < vf.slices.size(); ++k) {
                if (vf.slices[k + 1].bs - vf.slices[k].be > 2) {
                    cols = static_cast<int>(k + 1);
                    break;
                }
            }
            rows = cols > 0 ? static_cast<int>(vf.slices.size()) / cols : 1;
            if (rows * cols != static_cast<int>(vf.slices.size())) {
                rows = 1;
                cols = static_cast<int>(vf.slices.size());
            }
            const auto& s0  = vf.slices[0];
            auto [sh0, sw0] = compute_canvas_llm_grid(static_cast<int>(s0.be - s0.bs), s0.vh, s0.vw);
            llm_sh          = sh0;
            llm_sw          = sw0;
            canvas_h        = rows * llm_sh;
            canvas_w        = cols * llm_sw;
        } else {
            canvas_h = std::max(llm_th, 1);
            canvas_w = std::max(llm_tw, 1);
        }

        for (std::size_t p = im_start_p; p < frame_end; ++p) {
            set(0, p, base);
            set(1, p, base);
            set(2, p, base);
        }
        if (thumb.bs > 0) {
            set(1, im_start_p, halo_lo);
            set(2, im_start_p, halo_lo);
        }
        if (thumb.be < frame_end) {
            set(1, thumb.be, base + canvas_h);
            set(2, thumb.be, base + canvas_w);
        }
        if (llm_th > 0 && llm_tw > 0 && llm_th * llm_tw == n_thumb) {
            std::vector<int> h_c, w_c;
            if (!vf.slices.empty() && canvas_h > 0 && canvas_w > 0) {
                h_c = canvas_linspace_round(canvas_h - 1, llm_th);
                w_c = canvas_linspace_round(canvas_w - 1, llm_tw);
            } else {
                h_c.resize(static_cast<std::size_t>(llm_th));
                w_c.resize(static_cast<std::size_t>(llm_tw));
                for (int i = 0; i < llm_th; ++i) { h_c[static_cast<std::size_t>(i)] = i; }
                for (int i = 0; i < llm_tw; ++i) { w_c[static_cast<std::size_t>(i)] = i; }
            }
            std::size_t idx = thumb.bs;
            for (int r = 0; r < llm_th; ++r) {
                for (int c = 0; c < llm_tw; ++c, ++idx) {
                    set(0, idx, base);
                    set(1, idx, base + h_c[static_cast<std::size_t>(r)]);
                    set(2, idx, base + w_c[static_cast<std::size_t>(c)]);
                }
            }
        } else {
            for (int i = 0; i < n_thumb; ++i) {
                for (int d = 0; d < 3; ++d) {
                    set(d, thumb.bs + static_cast<std::size_t>(i), base + i);
                }
            }
        }
        for (std::size_t k = 0; k < vf.slices.size(); ++k) {
            const auto& sl      = vf.slices[k];
            const int n_s       = static_cast<int>(sl.be - sl.bs);
            const auto [sh, sw] = compute_canvas_llm_grid(n_s, sl.vh, sl.vw);
            const int gr        = static_cast<int>(k) / cols;
            const int gc        = static_cast<int>(k) % cols;
            const int h_off     = gr * llm_sh;
            const int w_off     = gc * llm_sw;
            if (sl.bs > 0 && sl.bs - 1 >= im_start_p) {
                set(1, sl.bs - 1, base + h_off);
                set(2, sl.bs - 1, base + w_off);
            }
            if (sl.be < frame_end) {
                const int end_h = (sh > 0 && sw > 0) ? (h_off + sh - 1) : h_off;
                const int end_w = (sh > 0 && sw > 0) ? (w_off + sw - 1) : w_off;
                set(1, sl.be, base + end_h);
                set(2, sl.be, base + end_w);
            }
            if (sh > 0 && sw > 0 && sh * sw == n_s) {
                std::size_t idx = sl.bs;
                for (int r = 0; r < sh; ++r) {
                    for (int c = 0; c < sw; ++c, ++idx) {
                        set(0, idx, base);
                        set(1, idx, base + h_off + r);
                        set(2, idx, base + w_off + c);
                    }
                }
            } else {
                for (int i = 0; i < n_s; ++i) {
                    for (int d = 0; d < 3; ++d) {
                        set(d, sl.bs + static_cast<std::size_t>(i), base + i);
                    }
                }
            }
        }
        if (!vf.slices.empty()) {
            for (std::size_t k = 0; k + 1 < vf.slices.size(); ++k) {
                const std::size_t gap_s = vf.slices[k].be;
                const std::size_t gap_e = vf.slices[k + 1].bs;
                if (gap_e - gap_s <= 2) { continue; }
                const int row_ended    = static_cast<int>(k) / cols;
                const int boundary_h   = (row_ended + 1) * llm_sh - 1;
                const int right_edge_w = cols * llm_sw;
                for (std::size_t nl = gap_s + 1; nl + 1 < gap_e; ++nl) {
                    set(1, nl, base + boundary_h);
                    set(2, nl, base + right_edge_w);
                }
            }
        }
        pos = base + std::max(canvas_h, canvas_w) + 1;
    };

    std::int32_t pos   = 0;
    std::size_t cursor = 0;
    auto paint_text    = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const std::int32_t p = pos + static_cast<std::int32_t>(i - begin);
            for (int d = 0; d < 3; ++d) { set(d, i, p); }
        }
        pos += static_cast<std::int32_t>(end - begin);
    };

    for (const auto& group : groups) {
        const auto& first_frame   = group.frames.front();
        const std::size_t g_start = first_frame.thumbnail.bs > 0 ? first_frame.thumbnail.bs - 1 : 0;
        const std::size_t g_end   = std::min(group.group_end, length);
        if (g_start > cursor) { paint_text(cursor, g_start); }
        if (group.is_video) {
            std::size_t frame_cursor = g_start;
            for (std::size_t fi = 0; fi < group.frames.size(); ++fi) {
                const auto& vf               = group.frames[fi];
                const std::size_t im_start_p = vf.thumbnail.bs > 0 ? vf.thumbnail.bs - 1 : 0;
                if (im_start_p > frame_cursor) {
                    paint_text(frame_cursor, im_start_p);
                    pos += 1; // buffer prevents halo_lo collision
                }
                const std::size_t f_end = std::min(group.frame_ends[fi], g_end);
                paint_frame(vf, f_end, pos);
                frame_cursor = f_end;
            }
            if (frame_cursor < g_end) { paint_text(frame_cursor, g_end); }
        } else {
            paint_frame(first_frame, g_end, pos);
        }
        cursor = g_end;
    }
    if (cursor < length) { paint_text(cursor, length); }

    std::int32_t maximum = -1;
    for (std::int32_t v : out.positions) { maximum = std::max(maximum, v); }
    out.rope_delta = maximum + 1 - static_cast<std::int32_t>(length);
    return out;
}

TokenId single_token_id(const text::Tokenizer& tokenizer, std::string_view piece) {
    const auto ids = tokenizer.encode(piece, {.parse_added_tokens = true});
    if (ids.size() != 1) {
        throw std::invalid_argument("MiniCPM special token did not encode to a single token: " +
                                    std::string(piece));
    }
    return ids.front();
}

} // namespace

std::vector<std::uint8_t> decode_media_uri(std::string_view uri,
                                           const media::MediaAcquirePolicy& policy) {
    return media::acquire_media(uri, policy);
}

static PreparedVisionItem image_layout(media::decode::ImageInfo image, const VisionConfig& cfg,
                                       const VisionPreprocessorOptions& opts) {
    const int patch = static_cast<int>(cfg.patch_size);
    if (cfg.kind == VisionKind::MiniCpmV4_7) {
        const int size_divisor = patch * static_cast<int>(cfg.spatial_align());
        const auto ratio       = static_cast<std::uint32_t>(cfg.raw_patches_per_token());
        PreparedVisionItem item{};
        item.modality           = MediaModality::Image;
        item.features_per_patch = static_cast<std::uint32_t>(cfg.patch_width());
        const auto grid =
            opts.slice_mode ? minicpm_sliced_grid(image.width, image.height,
                                                  static_cast<int>(opts.scale_resolution),
                                                  static_cast<int>(opts.max_slice_nums), false)
                            : std::nullopt;
        if (!grid) {
            const auto [bw, bh] = minicpm_best_resize(image.width, image.height,
                                                      static_cast<int>(opts.scale_resolution),
                                                      size_divisor, /*allow_upscale=*/true);
            const int gh = bh / patch;
            const int gw = bw / patch;
            item.sub_grids.push_back({1, gh, gw});
            item.grid          = {1, gh, gw};
            item.patch_count   = static_cast<std::uint32_t>(gh * gw);
            item.feature_count = item.patch_count / ratio;
            return item;
        }
        const auto [cols, rows] = *grid;
        const auto [tw, th]     = minicpm_best_resize(image.width, image.height,
                                                      static_cast<int>(opts.scale_resolution),
                                                      size_divisor, /*allow_upscale=*/false);
        const auto [rw, rh]     = minicpm_refine_size(image.width, image.height, cols, rows,
                                                      static_cast<int>(opts.scale_resolution),
                                                      size_divisor, /*allow_upscale=*/true);
        const int sw            = rw / cols;
        const int sh            = rh / rows;
        item.slice_cols         = cols;
        item.slice_rows         = rows;
        item.sub_grids.reserve(static_cast<std::size_t>(1 + cols * rows));
        item.sub_grids.push_back({1, th / patch, tw / patch});
        for (int i = 0; i < cols * rows; ++i) {
            item.sub_grids.push_back({1, sh / patch, sw / patch});
        }
        item.grid = {static_cast<int>(item.sub_grids.size()), th / patch, tw / patch};
        for (const auto& sg : item.sub_grids) { item.patch_count += sg.patches_per_frame(); }
        item.feature_count = item.patch_count / ratio;
        return item;
    }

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

std::vector<PreparedVisionItem>
preprocess_minicpm_image_units(std::span<const std::uint8_t> bytes, const VisionConfig& cfg,
                               const VisionPreprocessorOptions& opts, std::size_t begin,
                               std::size_t end, const media::decode::Policy& policy) {
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    const int orig_w           = image.width;
    const int orig_h           = image.height;
    const auto layout          = image_layout({orig_w, orig_h}, cfg, opts);
    if (begin >= end || end > layout.unit_count()) {
        throw std::invalid_argument("preprocess_minicpm_image_units: invalid unit range");
    }
    const int patch       = static_cast<int>(cfg.patch_size);
    const int padded_w    = static_cast<int>(cfg.patch_width());
    const auto ratio      = static_cast<std::uint32_t>(cfg.raw_patches_per_token());
    const int size_div    = patch * static_cast<int>(cfg.spatial_align());
    const bool need_slice = end > 1U && layout.slice_rows > 0 && layout.slice_cols > 0;

    std::vector<PreparedVisionItem> units;
    units.reserve(end - begin);

    media::decode::Image refined;
    int sw = 0, sh = 0;
    if (need_slice) {
        const auto [rw, rh] =
            minicpm_refine_size(orig_w, orig_h, layout.slice_cols, layout.slice_rows,
                                static_cast<int>(opts.scale_resolution), size_div,
                                /*allow_upscale=*/true);
        refined = (begin == 0U) ? image : std::move(image);
        media::resize_bicubic(refined, rh, rw, policy.checkpoint);
        sw = rw / layout.slice_cols;
        sh = rh / layout.slice_rows;
    }

    for (std::size_t u = begin; u < end; ++u) {
        const auto& ug = layout.sub_grids[u];
        PreparedVisionItem unit{};
        unit.modality           = MediaModality::Image;
        unit.grid               = ug;
        unit.sub_grids          = {ug};
        unit.patch_count        = ug.patches_per_frame();
        unit.feature_count      = unit.patch_count / ratio;
        unit.features_per_patch = static_cast<std::uint32_t>(padded_w);
        unit.patches_bf16.resize(static_cast<std::size_t>(unit.patch_count) * padded_w);
        std::size_t cursor = 0;
        if (u == 0U) {
            media::decode::Image thumb = std::move(image);
            media::resize_bicubic(thumb, ug.height * patch, ug.width * patch, policy.checkpoint);
            append_minicpm_image_patches(thumb, patch, padded_w, unit.patches_bf16, cursor,
                                         policy.checkpoint);
        } else {
            const int sidx = static_cast<int>(u - 1U);
            const int r    = sidx / layout.slice_cols;
            const int c    = sidx % layout.slice_cols;
            media::decode::Image patch_img = crop_rgb(refined, c * sw, r * sh, sw, sh);
            append_minicpm_image_patches(patch_img, patch, padded_w, unit.patches_bf16, cursor,
                                         policy.checkpoint);
        }
        units.push_back(std::move(unit));
    }
    return units;
}

PreparedVisionItem preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                          const VisionConfig& cfg,
                                          const VisionPreprocessorOptions& opts,
                                          const media::decode::Policy& policy) {
    if (cfg.kind == VisionKind::MiniCpmV4_7) {
        const auto info = media::decode::inspect_image(bytes, policy);
        auto item       = image_layout(info, cfg, opts);
        const auto units =
            preprocess_minicpm_image_units(bytes, cfg, opts, 0U, item.unit_count(), policy);
        item.patches_bf16.reserve(static_cast<std::size_t>(item.patch_count) *
                                  item.features_per_patch);
        for (const auto& u : units) {
            item.patches_bf16.insert(item.patches_bf16.end(), u.patches_bf16.begin(),
                                     u.patches_bf16.end());
        }
        return item;
    }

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

    auto video = media::decode::inspect_video(bytes, policy, sel);
    if (cfg.kind == VisionKind::MiniCpmV4_7) {
        const int size_divisor = patch * static_cast<int>(cfg.spatial_align());
        const auto ratio       = static_cast<std::uint32_t>(cfg.raw_patches_per_token());
        const auto [bw, bh]    = minicpm_best_resize(video.width, video.height,
                                                     static_cast<int>(opts.scale_resolution),
                                                     size_divisor, /*allow_upscale=*/true);
        const int gt           = video.sampled_frames;
        const int gh           = bh / patch;
        const int gw           = bw / patch;
        PreparedVisionItem item{};
        item.modality = MediaModality::Video;
        item.grid     = {gt, gh, gw};
        item.sub_grids.assign(static_cast<std::size_t>(gt), {1, gh, gw});
        item.timestamps.reserve(static_cast<std::size_t>(gt));
        for (int t = 0; t < gt; ++t) {
            item.timestamps.push_back(video.indices[static_cast<std::size_t>(t)] / video.fps);
        }
        item.patch_count        = static_cast<std::uint32_t>(gt * gh * gw);
        item.feature_count      = item.patch_count / ratio;
        item.features_per_patch = static_cast<std::uint32_t>(cfg.patch_width());
        if (opts.enable_audio) {
            if (auto pcm = media::audio::try_decode_audio_track(
                    bytes, policy, media::audio::kWhisperSampleRate);
                pcm && !pcm->samples.empty()) {
                const std::size_t total_samples = pcm->samples.size();
                const auto pool = static_cast<std::int32_t>(std::max(1U, opts.audio_pool_step));
                for (std::size_t off = 0; off < total_samples;
                     off += media::audio::kWhisperChunkMaxSamples) {
                    const std::size_t len = std::min(media::audio::kWhisperChunkMaxSamples,
                                                     total_samples - off);
                    const auto mel_len = media::audio::whisper_mel_frames(len);
                    const auto tok_cnt = media::audio::whisper_audio_tokens(len, pool);
                    if (tok_cnt <= 0) { continue; }
                    item.audio_segments.push_back(AudioSegmentLayout{
                        .sample_offset = static_cast<std::uint32_t>(off),
                        .sample_count  = static_cast<std::uint32_t>(len),
                        .mel_frames    = mel_len,
                        .token_count   = static_cast<std::uint32_t>(tok_cnt),
                    });
                    item.feature_count += static_cast<std::uint32_t>(tok_cnt);
                }
            }
        }
        return {std::move(item), std::move(video)};
    }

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
    if (cfg.kind == VisionKind::MiniCpmV4_7) {
        const int padded_w = static_cast<int>(cfg.patch_width());
        const auto ratio   = static_cast<std::uint32_t>(cfg.raw_patches_per_token());
        auto temporal      = begin;
        media::decode::decode_video_frames(
            bytes, policy, meta.video, begin, std::min(end, meta.video.indices.size()),
            [&](media::decode::Image frame) {
                media::resize_bicubic(frame, gh * patch, gw * patch, policy.checkpoint);
                PreparedVisionItem item{};
                item.modality           = MediaModality::Video;
                item.grid               = {1, gh, gw};
                item.sub_grids          = {{1, gh, gw}};
                item.timestamps         = {meta.layout.timestamps[temporal++]};
                item.patch_count        = item.grid.total_patches();
                item.feature_count      = item.patch_count / ratio;
                item.features_per_patch = static_cast<std::uint32_t>(padded_w);
                item.patches_bf16.resize(static_cast<std::size_t>(item.patch_count) * padded_w);
                std::size_t cursor = 0;
                append_minicpm_image_patches(frame, patch, padded_w, item.patches_bf16, cursor,
                                             policy.checkpoint);
                consume(std::move(item));
            });
        return;
    }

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

InspectedMediaMeta inspect_audio_meta(std::span<const std::uint8_t> bytes,
                                      const VisionPreprocessorOptions& opts,
                                      const media::decode::Policy& policy) {
    const auto decoded =
        media::audio::decode_audio_pcm(bytes, policy, media::audio::kWhisperSampleRate);
    if (decoded.samples.empty()) {
        throw media::decode::Error(media::decode::ErrorKind::InvalidInput,
                                   "decoded audio contains no samples");
    }
    PreparedVisionItem item{};
    item.modality       = MediaModality::Audio;
    const auto pool     = static_cast<std::int32_t>(std::max(1U, opts.audio_pool_step));
    const std::size_t n = decoded.samples.size();
    for (std::size_t off = 0; off < n; off += media::audio::kWhisperChunkMaxSamples) {
        const std::size_t len = std::min(media::audio::kWhisperChunkMaxSamples, n - off);
        const auto mel_len    = media::audio::whisper_mel_frames(len);
        const auto tok_cnt    = media::audio::whisper_audio_tokens(len, pool);
        if (tok_cnt <= 0) { continue; }
        item.audio_segments.push_back(AudioSegmentLayout{
            .sample_offset = static_cast<std::uint32_t>(off),
            .sample_count  = static_cast<std::uint32_t>(len),
            .mel_frames    = mel_len,
            .token_count   = static_cast<std::uint32_t>(tok_cnt),
        });
        item.feature_count += static_cast<std::uint32_t>(tok_cnt);
    }
    if (item.audio_segments.empty()) {
        throw media::decode::Error(media::decode::ErrorKind::InvalidInput,
                                   "audio clip too short to produce Whisper audio tokens");
    }
    return {std::move(item), {}};
}

std::vector<PreparedVisionItem>
preprocess_audio_units(std::span<const std::uint8_t> bytes, const InspectedMediaMeta& meta,
                       std::size_t seg_begin, std::size_t seg_end,
                       const media::decode::Policy& policy) {
    const auto& segs = meta.layout.audio_segments;
    if (seg_begin >= seg_end || seg_end > segs.size()) {
        throw std::invalid_argument("preprocess_audio_units: invalid segment range");
    }
    const auto decoded =
        media::audio::decode_audio_pcm(bytes, policy, media::audio::kWhisperSampleRate);
    std::vector<PreparedVisionItem> units;
    units.reserve(seg_end - seg_begin);
    for (std::size_t s = seg_begin; s < seg_end; ++s) {
        const auto& seg = segs[s];
        const std::size_t beg = std::min<std::size_t>(seg.sample_offset, decoded.samples.size());
        const std::size_t cnt =
            std::min<std::size_t>(seg.sample_count, decoded.samples.size() - beg);
        const auto mel = media::audio::compute_whisper_log_mel_80(
            std::span<const float>(decoded.samples.data() + beg, cnt));
        PreparedVisionItem unit{};
        unit.modality         = MediaModality::Audio;
        unit.feature_count    = seg.token_count;
        unit.audio_mel_frames = mel.frames;
        unit.audio_mel_bf16.resize(mel.data.size());
        for (std::size_t i = 0; i < mel.data.size(); ++i) {
            unit.audio_mel_bf16[i] = float_to_bf16_rne(mel.data[i]);
        }
        units.push_back(std::move(unit));
    }
    return units;
}

VisionEncoderBatch build_unit_encoder_batch(const PreparedVisionItem& item,
                                            std::uint32_t temporal_index, const VisionConfig& cfg) {
    if (cfg.kind == VisionKind::MiniCpmV4_7) {
        if (temporal_index >= item.unit_count()) {
            throw std::out_of_range("build_unit_encoder_batch: temporal_index out of range");
        }
        std::size_t patch_off = 0;
        for (std::uint32_t u = 0; u < temporal_index; ++u) {
            patch_off += item.unit_grid(u).patches_per_frame();
        }
        const VisionGrid ug     = item.unit_grid(temporal_index);
        const std::uint32_t fp  = ug.patches_per_frame();
        const std::size_t s_off = patch_off * item.features_per_patch;
        const std::size_t s_cnt = static_cast<std::size_t>(fp) * item.features_per_patch;
        if (s_off + s_cnt > item.patches_bf16.size()) {
            throw std::out_of_range("build_unit_encoder_batch: patches_bf16 slice out of range");
        }
        VisionEncoderBatch out{};
        out.patch_spans.push_back(
            {reinterpret_cast<const std::byte*>(item.patches_bf16.data() + s_off),
             s_cnt * sizeof(std::uint16_t), MemoryKind::Cpu, -1});
        out.cu_seqlens             = {0};
        out.downsampled_cu_seqlens = {0};
        append_minicpm_batch_grid(out, ug, cfg);
        return out;
    }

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
    if (cfg.kind == VisionKind::MiniCpmV4_7) {
        const auto ratio = static_cast<std::uint32_t>(cfg.raw_patches_per_token());
        std::vector<VisionEncoderBatch> batches;
        VisionEncoderBatch cur{};
        cur.cu_seqlens.push_back(0);
        cur.downsampled_cu_seqlens.push_back(0);
        auto flush = [&]() {
            if (cur.features == 0) { return; }
            batches.push_back(std::move(cur));
            cur = VisionEncoderBatch{};
            cur.cu_seqlens.push_back(0);
            cur.downsampled_cu_seqlens.push_back(0);
        };
        for (const auto& item : items) {
            std::size_t patch_off = 0;
            for (std::uint32_t u = 0; u < item.unit_count(); ++u) {
                const VisionGrid ug     = item.unit_grid(u);
                const std::uint32_t fp  = ug.patches_per_frame();
                const std::uint32_t ff  = fp / ratio;
                if (ff == 0 || (fp % ratio) != 0) {
                    throw std::invalid_argument("MiniCPM VisionItem grid is incompatible with downsample ratio");
                }
                if (ff > max_features_per_batch) {
                    throw std::invalid_argument("single vision unit exceeds max_features_per_batch");
                }
                if (cur.features > 0 && cur.features + ff > max_features_per_batch) { flush(); }
                const std::size_t s_off = patch_off * item.features_per_patch;
                const std::size_t s_cnt = static_cast<std::size_t>(fp) * item.features_per_patch;
                cur.patch_spans.push_back(
                    {reinterpret_cast<const std::byte*>(item.patches_bf16.data() + s_off),
                     s_cnt * sizeof(std::uint16_t), MemoryKind::Cpu, -1});
                append_minicpm_batch_grid(cur, ug, cfg);
                patch_off += fp;
            }
        }
        flush();
        return batches;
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

std::vector<MediaPlaceholder> locate_media(const model::MultimodalExpandInput& input) {
    constexpr std::string_view image_pad      = "<|image_pad|>";
    constexpr std::string_view video_pad      = "<|video_pad|>";
    constexpr std::string_view audio_pad      = "<|audio_pad|>";
    constexpr std::string_view mini_img_wrap  = "(<image>./</image>)";
    constexpr std::string_view mini_img       = "<image>./</image>";
    constexpr std::string_view mini_vid_wrap  = "(<video>./</video>)";
    constexpr std::string_view mini_vid       = "<video>./</video>";
    constexpr std::string_view mini_aud_wrap  = "(<audio>./</audio>)";
    constexpr std::string_view mini_aud       = "<audio>./</audio>";

    auto matches_placeholder = [&](std::string_view sv, bool is_video, bool is_audio) noexcept {
        if (is_audio) {
            return sv == audio_pad || sv == mini_aud_wrap || sv == mini_aud;
        }
        if (is_video) {
            return sv == video_pad || sv == mini_vid_wrap || sv == mini_vid;
        }
        return sv == image_pad || sv == mini_img_wrap || sv == mini_img;
    };

    std::vector<MediaPlaceholder> pads;
    const auto text = input.rendered_prompt;
    if (input.placeholders.empty()) {
        std::size_t pos = 0;
        while (pos < text.size()) {
            const auto qi  = text.find(image_pad, pos);
            const auto qv  = text.find(video_pad, pos);
            const auto qa  = text.find(audio_pad, pos);
            const auto miw = text.find(mini_img_wrap, pos);
            const auto mi  = text.find(mini_img, pos);
            const auto mvw = text.find(mini_vid_wrap, pos);
            const auto mv  = text.find(mini_vid, pos);
            const auto maw = text.find(mini_aud_wrap, pos);
            const auto ma  = text.find(mini_aud, pos);
            pos            = std::min({qi, qv, qa, miw, mi, mvw, mv, maw, ma});
            if (pos == std::string_view::npos) break;
            std::size_t len = 0;
            bool is_video   = false;
            bool is_audio   = false;
            if (pos == qi) {
                len = image_pad.size();
            } else if (pos == qv) {
                len      = video_pad.size();
                is_video = true;
            } else if (pos == qa) {
                len      = audio_pad.size();
                is_audio = true;
            } else if (pos == miw) {
                len = mini_img_wrap.size();
            } else if (pos == mi) {
                len = mini_img.size();
            } else if (pos == mvw) {
                len      = mini_vid_wrap.size();
                is_video = true;
            } else if (pos == mv) {
                len      = mini_vid.size();
                is_video = true;
            } else if (pos == maw) {
                len      = mini_aud_wrap.size();
                is_audio = true;
            } else {
                len      = mini_aud.size();
                is_audio = true;
            }
            const auto end = pos + len;
            if (!text::overlaps(input.literal_spans, pos, end))
                pads.push_back({pos, end, pads.size(), is_video, is_audio});
            pos = end;
        }
    } else {
        for (const auto& ph : input.placeholders)
            if (!text::overlaps(input.literal_spans, ph.byte_begin, ph.byte_end))
                pads.push_back(ph);
        std::ranges::sort(pads, {}, &MediaPlaceholder::byte_begin);
    }
    if (pads.size() != input.media.size())
        throw std::invalid_argument("Qwen media and placeholder counts differ");
    std::size_t cursor = 0;
    std::vector<bool> seen(pads.size());
    for (const auto& ph : pads) {
        const std::string_view expected_kind =
            ph.is_audio ? "audio" : (ph.is_video ? "video" : "image");
        if (ph.byte_begin < cursor || ph.byte_end > text.size() || ph.byte_end <= ph.byte_begin ||
            ph.media_index >= pads.size() || seen[ph.media_index] ||
            input.media[ph.media_index].kind != expected_kind ||
            !matches_placeholder(text.substr(ph.byte_begin, ph.byte_end - ph.byte_begin),
                                 ph.is_video, ph.is_audio))
            throw std::invalid_argument("Invalid Qwen media placeholder");
        seen[ph.media_index] = true;
        cursor               = ph.byte_end;
    }
    return pads;
}

VisionPrompt expand_vision_prompt(const model::MultimodalExpandInput& input,
                                  std::span<const MediaPlaceholder> pads,
                                  std::span<const PreparedVisionItem> items,
                                  const VisionConfig* cfg,
                                  const VisionPreprocessorOptions* opts) {
    const bool minicpm = cfg != nullptr && cfg->kind == VisionKind::MiniCpmV4_7;
    const VisionPreprocessorOptions default_opts{};
    const auto& popts = opts != nullptr ? *opts : default_opts;

    VisionPrompt out;
    std::vector<std::size_t> ends;
    std::size_t cursor        = 0;
    std::size_t image_counter = 0;
    for (const auto& pad : pads) {
        if (pad.byte_begin < cursor || pad.byte_end > input.rendered_prompt.size() ||
            pad.byte_end <= pad.byte_begin || pad.media_index >= items.size()) {
            throw std::invalid_argument("invalid vision placeholder");
        }
        out.text.append(input.rendered_prompt.substr(cursor, pad.byte_begin - cursor));
        const auto& item = items[pad.media_index];
        auto emit_audio_chunks = [&](std::uint32_t unit_base,
                                     std::vector<VisionPrompt::Unit>& chunks_out) {
            for (std::size_t s = 0; s < item.audio_segments.size(); ++s) {
                const auto& seg = item.audio_segments[s];
                const auto u_id = unit_base + static_cast<std::uint32_t>(s);
                if (popts.audio_stream_input && popts.audio_chunk_tokens > 0U) {
                    for (std::uint32_t off = 0; off < seg.token_count;
                         off += popts.audio_chunk_tokens) {
                        const std::uint32_t len =
                            std::min(popts.audio_chunk_tokens, seg.token_count - off);
                        chunks_out.push_back(VisionPrompt::Unit{
                            0U, 0U, pad.media_index, u_id, true, off, seg.token_count, len});
                    }
                } else {
                    chunks_out.push_back(VisionPrompt::Unit{
                        0U, 0U, pad.media_index, u_id, true, 0U, seg.token_count, seg.token_count});
                }
            }
        };
        auto append_audio_unit = [&](VisionPrompt::Unit u) {
            out.text += popts.audio_start;
            u.byte_begin = out.text.size();
            out.text += popts.unk;
            u.byte_end = out.text.size();
            out.units.push_back(u);
            out.text += popts.audio_end;
        };
        if (minicpm) {
            if (pad.is_audio) {
                std::vector<VisionPrompt::Unit> achunks;
                emit_audio_chunks(0U, achunks);
                for (const auto& ac : achunks) { append_audio_unit(ac); }
            } else if (!pad.is_video) {
                if (popts.use_image_id) {
                    out.text += popts.im_id_start;
                    out.text += std::to_string(image_counter);
                    out.text += popts.im_id_end;
                }
                ++image_counter;
                out.text += popts.im_start;
                const auto tb = out.text.size();
                out.text += popts.unk;
                out.units.push_back({tb, out.text.size(), pad.media_index, 0U});
                out.text += popts.im_end;
                if (popts.slice_mode && item.slice_rows > 0 && item.slice_cols > 0) {
                    for (int r = 0; r < item.slice_rows; ++r) {
                        if (r > 0) { out.text += '\n'; }
                        for (int c = 0; c < item.slice_cols; ++c) {
                            const auto u =
                                static_cast<std::uint32_t>(1 + r * item.slice_cols + c);
                            out.text += popts.slice_start;
                            const auto sb = out.text.size();
                            out.text += popts.unk;
                            out.units.push_back({sb, out.text.size(), pad.media_index, u});
                            out.text += popts.slice_end;
                        }
                    }
                }
            } else if (!item.audio_segments.empty()) {
                // Omni video + audio interleaving: frame_i followed by audio_chunk_i.
                const auto n_frames = item.vision_unit_count();
                std::vector<VisionPrompt::Unit> achunks;
                emit_audio_chunks(n_frames, achunks);
                for (std::uint32_t f = 0; f < n_frames; ++f) {
                    out.text += popts.im_start;
                    const auto fb = out.text.size();
                    out.text += popts.unk;
                    out.units.push_back({fb, out.text.size(), pad.media_index, f});
                    out.text += popts.im_end;
                    if (f < achunks.size()) { append_audio_unit(achunks[f]); }
                }
                for (std::size_t a = n_frames; a < achunks.size(); ++a) {
                    append_audio_unit(achunks[a]);
                }
            } else {
                const auto n_frames = item.vision_unit_count();
                for (std::uint32_t f = 0; f < n_frames; ++f) {
                    if (f > 0) { out.text += '\n'; }
                    out.text += popts.im_start;
                    const auto fb = out.text.size();
                    out.text += popts.unk;
                    out.units.push_back({fb, out.text.size(), pad.media_index, f});
                    out.text += popts.im_end;
                }
            }
        } else {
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
        }
        ends.push_back(out.text.size());
        cursor = pad.byte_end;
    }
    out.text.append(input.rendered_prompt.substr(cursor));

    const auto map = [&](std::size_t pos) {
        const auto next =
            std::ranges::upper_bound(pads, pos, {}, &MediaPlaceholder::byte_end);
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

MropePositions compute_canvas_mrope_positions(
    std::span<const TokenId> input_ids, std::span<const PreparedVisionItem> items,
    std::span<const MediaTokenRun> runs, const text::Tokenizer& tokenizer, const VisionConfig& cfg,
    const VisionPreprocessorOptions& opts) {
    const std::size_t length = input_ids.size();
    const auto ratio         = static_cast<std::size_t>(cfg.raw_patches_per_token());
    std::vector<CanvasSpanInfo> seq_imgs;
    seq_imgs.reserve(runs.size());
    std::size_t prev_end = 0;
    for (const auto& run : runs) {
        if (run.token_begin < prev_end || run.token_count == 0 ||
            run.token_begin + run.token_count > length || run.item_index >= items.size()) {
            throw std::invalid_argument("compute_canvas_mrope_positions: invalid run");
        }
        const auto ug              = items[run.item_index].unit_grid(run.frame_index);
        const std::size_t expected = static_cast<std::size_t>(ug.height) * ug.width / ratio;
        if (run.token_count != expected) {
            throw std::invalid_argument("compute_canvas_mrope_positions: run length mismatch");
        }
        const std::size_t end = static_cast<std::size_t>(run.token_begin) + run.token_count;
        seq_imgs.push_back({run.token_begin, end, ug.height, ug.width});
        prev_end = end;
    }
    if (seq_imgs.empty()) {
        MropePositions out{};
        out.positions.resize(length * 3U);
        for (std::size_t i = 0; i < length; ++i) {
            for (int d = 0; d < 3; ++d) {
                out.positions[static_cast<std::size_t>(d) * length + i] =
                    static_cast<std::int32_t>(i);
            }
        }
        out.rope_delta = 0;
        return out;
    }

    const TokenId im_start_id    = single_token_id(tokenizer, opts.im_start);
    const TokenId im_end_id      = single_token_id(tokenizer, opts.im_end);
    const TokenId slice_start_id = single_token_id(tokenizer, opts.slice_start);
    const TokenId slice_end_id   = single_token_id(tokenizer, opts.slice_end);
    const auto nl_ids            = tokenizer.encode("\n");
    const std::optional<TokenId> newline_id =
        nl_ids.size() == 1 ? std::optional<TokenId>(nl_ids[0]) : std::nullopt;
    const auto is_structural = [&](TokenId tok) {
        return tok == im_start_id || tok == im_end_id || tok == slice_start_id ||
               tok == slice_end_id;
    };
    const auto is_gap_ok = [&](TokenId tok) {
        return is_structural(tok) || (newline_id && tok == *newline_id);
    };

    std::vector<CanvasRawGroup> raw_groups;
    for (const auto& sp : seq_imgs) {
        const bool is_slice =
            sp.bs > 0 && input_ids[sp.bs - 1] == slice_start_id && !raw_groups.empty();
        if (is_slice) {
            raw_groups.back().slices.push_back(sp);
        } else {
            raw_groups.push_back({sp, {}});
        }
    }

    auto group_end_pos = [&](const CanvasRawGroup& g) -> std::size_t {
        std::size_t ge = g.slices.empty() ? g.thumbnail.be : g.slices.back().be;
        while (ge < length && is_structural(input_ids[ge])) { ++ge; }
        return std::min(ge, length);
    };
    auto is_tight_gap = [&](const CanvasRawGroup& prev, const CanvasRawGroup& next) -> bool {
        const std::size_t ge = group_end_pos(prev);
        if (next.thumbnail.bs == 0) { return false; }
        const std::size_t ns = next.thumbnail.bs - 1;
        for (std::size_t p = ge; p < ns; ++p) {
            if (!is_gap_ok(input_ids[p])) { return false; }
        }
        return true;
    };

    std::vector<CanvasGroup> groups;
    for (std::size_t i = 0; i < raw_groups.size();) {
        std::size_t j = i + 1;
        while (j < raw_groups.size() && is_tight_gap(raw_groups[j - 1], raw_groups[j])) { ++j; }
        CanvasGroup g;
        g.is_video  = (j - i) > 1;
        g.group_end = group_end_pos(raw_groups[j - 1]);
        for (std::size_t k = i; k < j; ++k) {
            g.frames.push_back(raw_groups[k]);
            g.frame_ends.push_back(group_end_pos(raw_groups[k]));
        }
        groups.push_back(std::move(g));
        i = j;
    }
    return paint_canvas_groups(length, groups);
}

MropePositions compute_canvas_mrope_positions_from_runs(
    std::uint32_t seq_len, std::span<const PreparedVisionItem> items,
    std::span<const MediaTokenRun> runs, const VisionConfig& cfg) {
    const std::size_t length = seq_len;
    const auto ratio         = static_cast<std::size_t>(cfg.raw_patches_per_token());
    std::vector<CanvasRawGroup> raw_groups;
    std::vector<std::uint32_t> raw_item_indices;
    std::size_t prev_end = 0;
    for (const auto& run : runs) {
        if (run.token_begin < prev_end || run.token_count == 0 ||
            run.token_begin + run.token_count > length || run.item_index >= items.size()) {
            throw std::invalid_argument("compute_canvas_mrope_positions_from_runs: invalid run");
        }
        const auto& item           = items[run.item_index];
        const auto ug              = item.unit_grid(run.frame_index);
        const std::size_t expected = static_cast<std::size_t>(ug.height) * ug.width / ratio;
        if (run.token_count != expected) {
            throw std::invalid_argument("compute_canvas_mrope_positions_from_runs: length mismatch");
        }
        const std::size_t end = static_cast<std::size_t>(run.token_begin) + run.token_count;
        const CanvasSpanInfo sp{run.token_begin, end, ug.height, ug.width};
        if (item.modality == MediaModality::Image && run.frame_index > 0 && !raw_groups.empty() &&
            raw_item_indices.back() == run.item_index) {
            raw_groups.back().slices.push_back(sp);
        } else {
            raw_groups.push_back({sp, {}});
            raw_item_indices.push_back(run.item_index);
        }
        prev_end = end;
    }
    if (raw_groups.empty()) {
        MropePositions out{};
        out.positions.resize(length * 3U);
        for (std::size_t i = 0; i < length; ++i) {
            for (int d = 0; d < 3; ++d) {
                out.positions[static_cast<std::size_t>(d) * length + i] =
                    static_cast<std::int32_t>(i);
            }
        }
        out.rope_delta = 0;
        return out;
    }
    auto end_of = [&](const CanvasRawGroup& g) -> std::size_t {
        const std::size_t be = g.slices.empty() ? g.thumbnail.be : g.slices.back().be;
        return std::min(be + 1U, length); // include closing </image> or </slice>
    };
    std::vector<CanvasGroup> groups;
    for (std::size_t i = 0; i < raw_groups.size();) {
        std::size_t j = i + 1;
        while (j < raw_groups.size() && raw_item_indices[j] == raw_item_indices[i] &&
               items[raw_item_indices[i]].modality == MediaModality::Video) {
            ++j;
        }
        CanvasGroup g;
        g.is_video  = (j - i) > 1;
        g.group_end = end_of(raw_groups[j - 1]);
        for (std::size_t k = i; k < j; ++k) {
            g.frames.push_back(raw_groups[k]);
            g.frame_ends.push_back(end_of(raw_groups[k]));
        }
        groups.push_back(std::move(g));
        i = j;
    }
    return paint_canvas_groups(length, groups);
}

} // namespace ninfer::models::qwen::vision
