#pragma once

#include "common/qwen/vision/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/model/sharding.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::qwen::vision {

[[nodiscard]] inline std::string vision_layer_prefix(std::uint32_t layer) {
    return "vision/layers/" + std::to_string(layer) + "/";
}

// Appends Qwen Vision parameter specs (StageOwned on Stage 0) and composite QKV bindings.
void register_vision_weight_specs(const artifact::Reader& reader, const VisionConfig& cfg,
                                  std::vector<model::WeightParamSpec>& out_specs,
                                  artifact::CompositeBindingMap& out_composites);

} // namespace ninfer::models::qwen::vision
