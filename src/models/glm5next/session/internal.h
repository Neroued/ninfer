#pragma once

#include "models/common/session/checkpoint_record.h"
#include "models/glm5next/session/session.h"
#include "models/glm5next/state/continuation.h"

namespace ninfer::models::glm5next::detail {

using Checkpoints = session::CheckpointStoreFor<ContinuationMetadata>;

} // namespace ninfer::models::glm5next::detail
