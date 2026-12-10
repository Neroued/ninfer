#pragma once

#include "ninfer/model/registry.h"

#include <memory>
#include <string>

namespace ninfer::models::qwen3_5 {

// Registers the Qwen3.5 L2 ModelFactory ("qwen3_5") into ninfer::model::ModelRegistry.
void register_qwen3_5_model();

// Direct L2 factory entry point (prefer ninfer::model::ModelRegistry in upper layers).
[[nodiscard]] std::unique_ptr<model::ModelInstance>
create_qwen3_5_instance(const model::ModelLoadOptions& options);

// Populates balanced PP stage_layers when pp_size > 1 and stage_layers is empty.
void normalize_qwen35_parallel_config(const std::string& artifact_path,
                                      model::ParallelConfig& parallel);

} // namespace ninfer::models::qwen3_5
