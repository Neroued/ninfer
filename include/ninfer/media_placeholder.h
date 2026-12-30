#pragma once

#include <cstdint>

namespace ninfer {

// Half-open byte range of a template-emitted pad in the rendered prompt.
// media_index identifies its input in the request's media list.
struct MediaPlaceholder {
    std::uint64_t byte_begin  = 0;
    std::uint64_t byte_end    = 0;
    std::uint64_t media_index = 0;
    bool is_video             = false;
    bool is_audio             = false;
};

} // namespace ninfer
