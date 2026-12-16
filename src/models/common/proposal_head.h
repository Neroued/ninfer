#pragma once

#include "common/parallel_weights.h"

namespace ninfer::models::common {

struct ProposalHeadView {
    bool loaded  = false;
    bool indexed = false; // Only indexed heads remap local rows through proposal/token_ids.
    ProjWeight head;
    Tensor token_ids; // Device I32 [local_proposal_rows] if indexed, empty otherwise
};

} // namespace ninfer::models::common
