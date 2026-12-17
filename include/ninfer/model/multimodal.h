#pragma once

#include "ninfer/context/types.h"
#include "ninfer/media_placeholder.h"
#include "ninfer/media/acquire.h"
#include "ninfer/media/decode.h"
#include "ninfer/model/contract.h"
#include "ninfer/text/byte_span.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::model {

struct MediaInput {
    std::string kind; // "image" | "video"
    std::string uri;
    Hash128 content_hash{};
};

struct MultimodalExpandInput {
    std::string_view rendered_prompt;
    std::span<const MediaInput> media{};
    // User-content literal spans from Jinja rendering; protected from added/special tokenization.
    std::span<const text::ByteSpan> literal_spans{};
    // Template-emitted pad placeholders in rendered_prompt (ignored if overlaps literal_spans).
    std::span<const MediaPlaceholder> placeholders{};
    // Optional message byte boundaries to map into expanded token offsets in the same single pass.
    std::span<const std::size_t> semantic_byte_boundaries{};
    // Tokenization cuts in the original rendered prompt, before media expansion.
    std::span<const std::size_t> segment_boundaries{};
    bool count_only = false;
    bool export_media = false;
};

// Immutable source bytes and inspection results. Grid geometry travels in the slices.
struct RemoteMediaDescriptor {
    std::uint64_t media_handle = 0;
    Hash128 content_hash{}, options_hash{};
    std::shared_ptr<const media::CompressedMedia> snapshot;
    struct Video {
        media::decode::VideoInfo info;
        std::vector<double> timestamps;
    };
    std::shared_ptr<const Video> video; // Null for images
};

struct VisionRegistration {
    std::uint32_t seq_len = 0;
    std::uint64_t mrope_handle = 0;
    std::vector<MultimodalSliceRef> slices;
    std::vector<RemoteMediaDescriptor> items;
};

struct MultimodalExpandResult {
    std::vector<TokenId> expanded_tokens;
    std::vector<context::MultimodalTag> mm_tags;
    std::vector<MultimodalSliceRef> slices;
    std::vector<std::uint32_t> semantic_token_boundaries;
    MRopeDelta mrope{};
    std::shared_ptr<const VisionRegistration> registration;
    // Opaque RAII lifetime guard releasing model-private host vision/M-RoPE entries when dropped.
    std::shared_ptr<void> host_guard{};
};

class VisionMaterializer {
public:
    virtual ~VisionMaterializer() = default;
    // Offset and count are relative to the unit. A cached fragment can satisfy a
    // partial step without preparing any host patches.
    [[nodiscard]] virtual bool is_slice_ready(const MultimodalSliceRef& slice,
                                              std::uint32_t offset, std::uint32_t count) const = 0;
    virtual void materialize_slices(std::span<const MultimodalSliceRef> slices,
                                    const std::function<bool()>& cancelled) = 0;
    virtual void release_slices(std::span<const MultimodalSliceRef> slices) = 0;
};

// Pure-L2 multimodal expansion boundary (zero protocol/frontend/engine/CUDA dependencies).
class MultimodalPreprocessor : public VisionMaterializer {
public:
    virtual ~MultimodalPreprocessor() = default;

    // The returned guard owns all producer-side handles until the request is dropped.
    [[nodiscard]] virtual std::shared_ptr<void>
    register_remote(const VisionRegistration& registration) = 0;

    [[nodiscard]] virtual MultimodalExpandResult
    expand(const MultimodalExpandInput& input) = 0;
};

} // namespace ninfer::model
