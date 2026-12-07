#pragma once

#include "ninfer/artifact/binder.h"
#include "ninfer/artifact/materializer.h"
#include "ninfer/core/weight_view.h"

namespace ninfer::artifact {

[[nodiscard]] WeightView bind_view(const ParameterReference& reference,
                                   const MaterializedArtifact& materialized, MemoryKind memory_kind,
                                   std::int32_t device_id = -1);

} // namespace ninfer::artifact
