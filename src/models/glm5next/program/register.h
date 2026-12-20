#pragma once

#include "ninfer/model/registry.h"

#include <memory>
#include <string>

namespace ninfer::models::glm5next {

// Registers the GLM5Next L2 ModelFactory ("glm5next") into ninfer::model::ModelRegistry.
void register_glm5next_model();

// Direct L2 factory entry point (prefer ninfer::model::ModelRegistry in upper layers).
[[nodiscard]] std::unique_ptr<model::ModelInstance>
create_glm5next_instance(const model::ModelLoadOptions& options);

// Populates byte-balanced PP stage_layers when pp_size > 1 and stage_layers is empty.
void normalize_glm5next_parallel_config(const std::string& artifact_path,
                                        model::ParallelConfig& parallel);

} // namespace ninfer::models::glm5next
