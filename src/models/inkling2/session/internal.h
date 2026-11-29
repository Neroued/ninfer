#pragma once

#include "models/common/session/checkpoint_record.h"
#include "models/inkling2/session/session.h"
#include "models/inkling2/state/continuation.h"

namespace ninfer::models::inkling2::detail {

using Checkpoints = session::CheckpointStoreFor<ContinuationMetadata>;

} // namespace ninfer::models::inkling2::detail
