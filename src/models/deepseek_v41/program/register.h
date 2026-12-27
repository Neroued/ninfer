#pragma once

#include "ninfer/model/registry.h"

#include <memory>

namespace ninfer::models::deepseek_v41 {

[[nodiscard]] std::unique_ptr<model::ModelInstance>
create_deepseek_v41_instance(const model::ModelLoadOptions& options);

void register_deepseek_v41_model();

} // namespace ninfer::models::deepseek_v41
