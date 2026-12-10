#include "media/decode/png.h"

#include <png.h>

#include <algorithm>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace ninfer::media::decode::detail {
namespace {

struct PngCursor {
    const std::uint8_t* data = nullptr;
    std::size_t size         = 0;
    std::size_t offset       = 0;
};

struct PngState {
    png_structp png = nullptr;
    png_infop info  = nullptr;
    PngCursor cursor{};
    char error_buf[256]{};

    ~PngState() {
        if (png != nullptr) {
            png_destroy_read_struct(&png, info != nullptr ? &info : nullptr, nullptr);
        }
    }

    [[nodiscard]] std::string error_message() const {
        return error_buf[0] != '\0' ? std::string(error_buf) : std::string("libpng decode error");
    }
};

// Error callback uses ONLY fixed POD buffer so longjmp never bypasses any C++ destructor.
void png_error_fn(png_structp png, png_const_charp msg) {
    auto* state = static_cast<PngState*>(png_get_error_ptr(png));
    if (state != nullptr) {
        const char* src = (msg != nullptr && msg[0] != '\0') ? msg : "libpng decode error";
        std::size_t n   = std::strlen(src);
        if (n >= sizeof(state->error_buf)) { n = sizeof(state->error_buf) - 1U; }
        std::memcpy(state->error_buf, src, n);
        state->error_buf[n] = '\0';
    }
    longjmp(png_jmpbuf(png), 1);
}

void png_warning_fn(png_structp, png_const_charp) noexcept {}

void png_read_fn(png_structp png, png_bytep out, png_size_t length) {
    auto* state = static_cast<PngState*>(png_get_io_ptr(png));
    if (state == nullptr || length > state->cursor.size - state->cursor.offset) {
        png_error(png, "truncated PNG stream");
    }
    if (length > 0) {
        std::memcpy(out, state->cursor.data + state->cursor.offset, length);
        state->cursor.offset += length;
    }
}

// Pure POD-frame libpng wrappers: ZERO non-trivial C++ objects in any setjmp frame (ISO C++ compliant,
// zero LeakSanitizer leaks when libpng longjmps on corrupt/truncated input).
bool png_read_header_pod(png_structp png, png_infop info, PngState* state) noexcept {
    if (setjmp(png_jmpbuf(png)) != 0) { return false; }
    png_set_user_limits(png, 1U << 20, 1U << 20);
    png_set_read_fn(png, state, png_read_fn);
    png_read_info(png, info);
    return true;
}

bool png_configure_transforms_pod(png_structp png, png_infop info, int color_type, int bit_depth,
                                  bool has_trns, bool has_alpha, bool composite_alpha,
                                  bool interlaced) noexcept {
    if (setjmp(png_jmpbuf(png)) != 0) { return false; }
    if (bit_depth == 16) { png_set_strip_16(png); }
    if (color_type == PNG_COLOR_TYPE_PALETTE) { png_set_palette_to_rgb(png); }
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) {
        png_set_expand_gray_1_2_4_to_8(png);
    }
    if (has_trns) { png_set_tRNS_to_alpha(png); }
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(png);
    }
    if (!composite_alpha && has_alpha) { png_set_strip_alpha(png); }
    if (interlaced) { (void)png_set_interlace_handling(png); }
    png_read_update_info(png, info);
    return true;
}

bool png_read_row_pod(png_structp png, png_bytep dst) noexcept {
    if (setjmp(png_jmpbuf(png)) != 0) { return false; }
    png_read_row(png, dst, nullptr);
    return true;
}

bool png_read_rows_strip_pod(png_structp png, png_bytep base, std::size_t row_bytes,
                             int count) noexcept {
    if (setjmp(png_jmpbuf(png)) != 0) { return false; }
    for (int i = 0; i < count; ++i) {
        png_read_row(png, base + static_cast<std::size_t>(i) * row_bytes, nullptr);
    }
    return true;
}

bool png_read_image_pod(png_structp png, png_bytepp rows) noexcept {
    if (setjmp(png_jmpbuf(png)) != 0) { return false; }
    png_read_image(png, rows);
    return true;
}

bool png_read_end_pod(png_structp png) noexcept {
    if (setjmp(png_jmpbuf(png)) != 0) { return false; }
    png_read_end(png, nullptr);
    return true;
}

class PngDecoder {
public:
    PngDecoder(std::span<const std::uint8_t> bytes, const Policy& policy)
        : state_(std::make_unique<PngState>()), policy_(policy) {
        state_->cursor = PngCursor{bytes.data(), bytes.size(), 0};
        state_->png =
            png_create_read_struct(PNG_LIBPNG_VER_STRING, state_.get(), png_error_fn, png_warning_fn);
        if (state_->png == nullptr) { throw std::bad_alloc(); }
        state_->info = png_create_info_struct(state_->png);
        if (state_->info == nullptr) { throw std::bad_alloc(); }

        if (!png_read_header_pod(state_->png, state_->info, state_.get())) {
            throw Error(ErrorKind::InvalidInput,
                        "failed to decode PNG: " + state_->error_message());
        }

        const png_uint_32 w = png_get_image_width(state_->png, state_->info);
        const png_uint_32 h = png_get_image_height(state_->png, state_->info);
        if (w == 0 || h == 0 || w > static_cast<png_uint_32>(std::numeric_limits<int>::max()) ||
            h > static_cast<png_uint_32>(std::numeric_limits<int>::max())) {
            throw Error(ErrorKind::InvalidInput, "PNG dimensions are invalid");
        }
        const std::uint64_t pixels = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
        if (pixels > policy_.max_decoded_pixels) {
            throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
        }
        width_  = static_cast<int>(w);
        height_ = static_cast<int>(h);
    }

    [[nodiscard]] ImageInfo info() const noexcept { return ImageInfo{width_, height_}; }

    [[nodiscard]] Image decode(AlphaComposite alpha_mode) {
        if (policy_.checkpoint) { policy_.checkpoint(); }

        const int color_type       = png_get_color_type(state_->png, state_->info);
        const int bit_depth        = png_get_bit_depth(state_->png, state_->info);
        const bool has_trns        = png_get_valid(state_->png, state_->info, PNG_INFO_tRNS) != 0;
        const bool has_alpha       = ((color_type & PNG_COLOR_MASK_ALPHA) != 0) || has_trns;
        const bool composite_alpha = (alpha_mode != AlphaComposite::Drop) && has_alpha;
        const bool interlaced =
            png_get_interlace_type(state_->png, state_->info) != PNG_INTERLACE_NONE;

        if (!png_configure_transforms_pod(state_->png, state_->info, color_type, bit_depth,
                                          has_trns, has_alpha, composite_alpha, interlaced)) {
            throw Error(ErrorKind::InvalidInput,
                        "failed to decode PNG: " + state_->error_message());
        }

        const int channels          = static_cast<int>(png_get_channels(state_->png, state_->info));
        const int expected_channels = composite_alpha ? 4 : 3;
        if (channels != expected_channels) {
            throw Error(ErrorKind::InvalidInput, "PNG produced unexpected channel count");
        }

        Image out;
        out.width                       = width_;
        out.height                      = height_;
        const std::size_t rgb_row_bytes = static_cast<std::size_t>(width_) * 3U;
        out.rgb.resize(static_cast<std::size_t>(height_) * rgb_row_bytes);

        auto composite_row = [&](int y, const std::uint8_t* src, std::uint8_t* dst) {
            for (int x = 0; x < width_; ++x) {
                const int a  = src[4 * x + 3];
                const int bg = (alpha_mode == AlphaComposite::Checkerboard8x8)
                                   ? ((((x / 8) + (y / 8)) % 2 == 0) ? 204 : 153)
                                   : 255;
                for (int c = 0; c < 3; ++c) {
                    dst[3 * x + c] = static_cast<std::uint8_t>(
                        ((255 - a) * bg + a * src[4 * x + c] + 127) / 255);
                }
            }
        };

        if (!interlaced) {
            if (!composite_alpha) {
                for (int y = 0; y < height_; y += 16) {
                    if (policy_.checkpoint) { policy_.checkpoint(); }
                    const int cnt = std::min(16, height_ - y);
                    if (!png_read_rows_strip_pod(
                            state_->png,
                            out.rgb.data() + static_cast<std::size_t>(y) * rgb_row_bytes,
                            rgb_row_bytes, cnt)) {
                        throw Error(ErrorKind::InvalidInput,
                                    "failed to decode PNG: " + state_->error_message());
                    }
                }
            } else {
                std::vector<std::uint8_t> rgba_row(static_cast<std::size_t>(width_) * 4U);
                for (int y = 0; y < height_; ++y) {
                    if ((y & 15) == 0 && policy_.checkpoint) { policy_.checkpoint(); }
                    if (!png_read_row_pod(state_->png, rgba_row.data())) {
                        throw Error(ErrorKind::InvalidInput,
                                    "failed to decode PNG: " + state_->error_message());
                    }
                    composite_row(y, rgba_row.data(),
                                  out.rgb.data() + static_cast<std::size_t>(y) * rgb_row_bytes);
                }
            }
        } else {
            if (!composite_alpha) {
                std::vector<png_bytep> rows(static_cast<std::size_t>(height_));
                for (int y = 0; y < height_; ++y) {
                    rows[static_cast<std::size_t>(y)] =
                        out.rgb.data() + static_cast<std::size_t>(y) * rgb_row_bytes;
                }
                if (!png_read_image_pod(state_->png, rows.data())) {
                    throw Error(ErrorKind::InvalidInput,
                                "failed to decode PNG: " + state_->error_message());
                }
            } else {
                const std::size_t rgba_row_bytes = static_cast<std::size_t>(width_) * 4U;
                std::vector<std::uint8_t> rgba(static_cast<std::size_t>(height_) * rgba_row_bytes);
                std::vector<png_bytep> rows(static_cast<std::size_t>(height_));
                for (int y = 0; y < height_; ++y) {
                    rows[static_cast<std::size_t>(y)] =
                        rgba.data() + static_cast<std::size_t>(y) * rgba_row_bytes;
                }
                if (!png_read_image_pod(state_->png, rows.data())) {
                    throw Error(ErrorKind::InvalidInput,
                                "failed to decode PNG: " + state_->error_message());
                }
                for (int y = 0; y < height_; ++y) {
                    if ((y & 15) == 0 && policy_.checkpoint) { policy_.checkpoint(); }
                    composite_row(y, rgba.data() + static_cast<std::size_t>(y) * rgba_row_bytes,
                                  out.rgb.data() + static_cast<std::size_t>(y) * rgb_row_bytes);
                }
            }
        }

        if (!png_read_end_pod(state_->png)) {
            throw Error(ErrorKind::InvalidInput,
                        "failed to decode PNG: " + state_->error_message());
        }
        return out;
    }

private:
    std::unique_ptr<PngState> state_;
    Policy policy_;
    int width_  = 0;
    int height_ = 0;
};

} // namespace

ImageInfo inspect_png(std::span<const std::uint8_t> bytes, const Policy& policy) {
    return PngDecoder(bytes, policy).info();
}

Image decode_png(std::span<const std::uint8_t> bytes, const Policy& policy,
                 AlphaComposite alpha_mode) {
    return PngDecoder(bytes, policy).decode(alpha_mode);
}

} // namespace ninfer::media::decode::detail
