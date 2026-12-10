#pragma once

#include "ninfer/context/types.h"
#include "ninfer/model/contract.h"
#include "ninfer/types.h"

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

struct MultimodalExpandResult {
    std::vector<TokenId> expanded_tokens;
    std::vector<context::MultimodalTag> mm_tags;
    std::vector<MultimodalSliceRef> slices;
    MRopeDelta mrope{};
};

// Pure-L2 multimodal expansion boundary (zero protocol/frontend/engine/CUDA dependencies).
class MultimodalPreprocessor {
public:
    virtual ~MultimodalPreprocessor() = default;

    [[nodiscard]] virtual MultimodalExpandResult
    expand(std::string_view rendered_prompt, std::span<const MediaInput> media) = 0;
};

} // namespace ninfer::model
