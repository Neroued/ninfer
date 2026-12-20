#pragma once
#include "ninfer/ops/attention/kpool_mla.h"

namespace ninfer::ops::common::kpool {

struct Batch {
    const int *positions, *valid, *rows, *cu;
    int tokens, sequences, columns;
};

Batch batch(const Tensor& positions, const Tensor& valid, const Tensor& rows,
            const RaggedBatchView* ragged);

struct Track {
    std::uint8_t *data, *scales;
    const std::uint32_t* pages;
    int stride, page_shift;
    int cp_rank, cp_size;
    std::size_t bytes;
};

Track track(const PagedKvTrackView&, unsigned layer, int dimension);

struct Tail {
    std::uint8_t* base;
    const std::int64_t* offsets;
    std::size_t offset[2], stride[2];
};

Tail tail(const KpoolTailStateView&, int sequences, bool source, unsigned layers = 0);

void validate_prepare(Batch, const KpoolMlaPrepareInput&, const KpoolMlaPrepareParams&,
                      const KpoolRawRecordWriteView&, const KpoolMlaPrepareOutput&, int pool,
                      const Track& latent, const Track& index);
// Returns the layer axis of the validation records.
[[nodiscard]] int validate_extract(const KpoolRawRecordReadView&, const Tensor& accepted,
                                   const Tensor& live, const RaggedBatchView* ragged);
void validate_sparse(Batch, const Tensor& query, const KpoolMlaFactors&,
                     const SparseBlockSelection&, const Tensor& selection_rows, KpoolMlaGeometry,
                     const Tensor& out, KpoolSparseMlaOptions, const Track& latent);
inline constexpr int kWindow = 1024;
int split_capacity(int columns, int sms);
std::size_t capacity(KpoolMlaGeometry, const KpoolMlaKvFormat&, QType key, QType value,
                     int batch_size, int min_tokens, int max_tokens, int sm_count);

} // namespace ninfer::ops::common::kpool
