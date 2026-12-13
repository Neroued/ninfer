#pragma once

#include "ninfer/model/registry.h"

#include <memory>
#include <string>

namespace ninfer::models::qwen4 {

// Registers the Qwen4 L2 ModelFactory ("qwen4") into ninfer::model::ModelRegistry.
void register_qwen4_model();

// Direct L2 factory entry point (prefer ninfer::model::ModelRegistry in upper layers).
[[nodiscard]] std::unique_ptr<model::ModelInstance>
create_qwen4_instance(const model::ModelLoadOptions& options);

// Populates weight-balanced PP stage_layers when pp_size > 1 and stage_layers is empty.
void normalize_qwen4_parallel_config(const std::string& artifact_path,
                                     model::ParallelConfig& parallel);

} // namespace ninfer::models::qwen4
