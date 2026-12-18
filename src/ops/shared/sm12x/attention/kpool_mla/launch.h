#pragma once
#include "common/attention/kpool_mla_operands.h"

namespace ninfer::ops::sm12x_attn::kpool {
void sparse(common::kpool::Batch, const Tensor&, const KpoolMlaFactors&, const PagedKvTrackView&,
            unsigned, const SparseBlockSelection&, const Tensor&, KpoolMlaGeometry, WorkspaceArena&,
            Tensor&, const ExecutionView&, KpoolSparseMlaOptions, int sms);
}
