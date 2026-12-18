#pragma once
#include "ninfer/ops/attention/kpool_mla.h"
#include <span>

namespace ninfer::ops::common {

// All views here refer to host memory. cu_seqlens empty denotes rectangular input.
struct KpoolReferenceBatch {
    std::span<const int> positions, rows, valid, cu_seqlens;
};

void reference_kpool_prepare_f64(KpoolReferenceBatch, const KpoolMlaPrepareInput&,
                                 const KpoolMlaPrepareParams&, const KpoolTailStateView&,
                                 const KpoolTailStateView&, const PagedKvTrackView&,
                                 const PagedKvTrackView&, unsigned layer, KpoolRawRecordWriteView,
                                 KpoolMlaPrepareOutput&);
void reference_kpool_extract(const KpoolTailStateView&, const KpoolRawRecordReadView&,
                             std::span<const int> accepted, const KpoolTailStateView&,
                             std::span<const int> live     = {},
                             const RaggedBatchView* ragged = nullptr);
// Empty samples evaluate all columns and heads. Output and LSE are dense doubles.
void reference_kpool_sparse_f64(KpoolReferenceBatch, const Tensor&, const KpoolMlaFactors&,
                                const PagedKvTrackView&, unsigned layer,
                                const SparseBlockSelection&, std::span<const int> selection_rows,
                                KpoolMlaGeometry, double scale, std::span<double> out,
                                std::span<double> lse, std::span<const int> columns = {},
                                std::span<const int> heads = {});
} // namespace ninfer::ops::common
