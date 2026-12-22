#pragma once

#include "ninfer/media/decode.h"

#include <functional>

namespace ninfer::media {

// Torchvision/Pillow-compatible antialiased Keys bicubic RGB8 resize (a = -0.5).
void resize_bicubic(decode::Image& input, int height, int width,
                    const std::function<void()>& checkpoint = {});

void resize_bicubic_uint8(decode::Image& input, int height, int width,
                          const std::function<void()>& checkpoint = {});

// Pillow RGB resize uses 22 fractional bits and rounds to uint8 after each axis.
void resize_bicubic_pillow(decode::Image& input, int height, int width,
                           const std::function<void()>& checkpoint = {});

} // namespace ninfer::media
