#pragma once

#include "glm5next/config.h"
#include "glm5next/execution/comm_bindings.h"
#include "glm5next/weights.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/kpool_mla.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::glm5next {

struct MlaCache {
    ops::PagedKvTrackView latent{};
    ops::PagedKvTrackView index{};
    ops::KpoolTailStateView before_tail{};
    ops::KpoolTailStateView after_tail{};
    std::uint32_t layer_idx = 0;
};

struct MlaSelectionReuse {
    // Non-null to either capture (reuse == false) or consume (reuse == true)
    // a shared SparseBlockSelection across MTP draft steps.
    // When capturing, caller supplies pre-allocated block_ids, block_counts,
    // and optional selection_end in *selection.
    // When reusing, Prepare skips IndexWeight, query projection skips index_query,
    // and sparse_block_indexer (+ kv_cp selection merge) is skipped completely.
    ops::SparseBlockSelection* selection = nullptr;
    bool reuse                           = false;
    Tensor selection_rows{}; // optional I32 [T, B] or [N]; empty => identity
};

[[nodiscard]] ops::KpoolMlaGeometry mla_geometry(const TextConfig& cfg,
                                                 const model::RankIdentity& rank);

[[nodiscard]] ops::SparseBlockIndexerGeometry
mla_indexer_geometry(const TextConfig& cfg, const ops::KpoolMlaKvFormat& kv_format);

[[nodiscard]] std::size_t mla_workspace_bytes(const TextConfig& cfg, const MlaLayerWeights& w,
                                              const ops::KpoolMlaKvFormat& kv_format,
                                              const model::RankIdentity& rank,
                                              std::int32_t max_tokens, std::int32_t max_batch);

// Executes KPool Sparse MLA with full orthogonal TP x PCP x DCP support.
// - When pcp_split == false: input is [H, M], output is [H, M] (partial TP sum; caller reduces).
// - When pcp_split == true:  ragged only (pcp > 1 && N >= pcp); input is [H, n_loc],
//   output is [H, n_loc] (partial TP sum when tp > 1; caller reduces).
void run_mla(const TextConfig& cfg, const MlaLayerWeights& w,
             const ops::KpoolMlaKvFormat& kv_format, const model::RankIdentity& rank,
             const ParallelCommBindings& comm, const Tensor& input, const TextBatch& step,
             const MlaCache& cache, ops::KpoolRawRecordWriteView records, bool pcp_split,
             MlaSelectionReuse reuse_sel, Tensor output, WorkspaceArena& ws,
             const ExecutionView& exec, const ops::ActivationPacket* input_packet = nullptr);

// History-only KPool MLA prepare (MlaPrepareMode::History) for MTP KV/tail materialization.
void run_mla_history(const TextConfig& cfg, const MlaLayerWeights& w,
                     const ops::KpoolMlaKvFormat& kv_format, const Tensor& input,
                     const TextBatch& step, const MlaCache& cache,
                     ops::KpoolRawRecordWriteView records, WorkspaceArena& ws,
                     const ExecutionView& exec);

} // namespace ninfer::models::glm5next
