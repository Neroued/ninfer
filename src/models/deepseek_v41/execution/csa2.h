#pragma once

#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/execution/comm_bindings.h"
#include "deepseek_v41/weights.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::deepseek_v41 {

// Pre-allocated workspace slot holding ONE temporary unsharded (cp_size = 1) compressed KV track
// gathered across dcp_group for a contiguous group of layers sharing one KV source (L2/L8/L14/L20).
// Zone-3 main_compressed remains 100% DCP-sharded; the buffer is reused across source tracks.
struct Csa2GatheredKvWorkspace {
    bool enabled                    = false;
    std::uint32_t active_source     = UINT32_MAX;
    std::int32_t ratio              = 0;
    std::int32_t total_local_pages  = 0;
    std::int32_t max_full_pages     = 0;
    std::size_t page_kv_stride      = 0;
    Tensor seq_end_positions{};     // Device I32 [B]
    Tensor gathered_recv{};         // Device U8 [page_kv_stride, total_local_pages, dcp]
    Tensor gathered_page_table{};   // Device I32 [max_full_pages, B]
    Tensor gathered_table_rows{};   // Device I32 [B] = {0, 1, ..., B - 1}
    ops::Csa2CompressedTrackBinding binding{};
};

// Pre-allocated batched unsharded (cp_size = 1) SWA ring workspace covering a contiguous slice
// [layer_begin, layer_end) within ONE Zone-3 SWA field (encoder L0..19 or decoder L20..39).
// Gathered once at phase start in a single dcp_group AllGather; Zone-3 SWA stays 100% DCP-sharded.
struct Csa2GatheredSwaWorkspace {
    bool enabled                  = false;
    std::uint32_t layer_begin     = 0;
    std::uint32_t layer_end       = 0;
    Tensor unpacked_rings{};      // Device U8 [seq_stride, num_layers, B]
    Tensor unpacked_offsets{};    // Device I64 [B]
    ops::Csa2SwaRingStateView view{};
};

// Pre-allocated O(top_k) sparse selected-slot compressed KV workspace for DCP > 1 batched decode.
// Reused across all index source groups (L2/L8/L14/L20/L24/L28/L32/L36) in a single forward pass;
// Zone-3 main_compressed remains 100% DCP-sharded and context-length scaling is O(1).
struct Csa2SparseGatheredKvWorkspace {
    bool enabled                       = false;
    std::uint64_t layer_mask           = 0;
    std::uint32_t active_index_source  = UINT32_MAX;
    std::int32_t batch_size            = 0;
    std::int32_t width                 = 0;
    std::int32_t top_k                 = 0;
    std::int32_t max_pages_per_tok     = 0;
    Tensor packed_kv_raw{};            // Device U8 [max_packed_bytes] (256B aligned)
    Tensor remapped_slot_ids{};        // Device I32 [K, W, B]
    Tensor gathered_page_table{};      // Device I32 [W * max_pages_per_tok, B]
    Tensor gathered_table_rows{};      // Device I32 [B] = {0, 1, ..., B - 1}
    ops::Csa2CompressedTrackBinding binding{};
    ops::Csa2IndexerSelection remapped_sel{};
};

// Persistent step-scoped buffers shared across CSA2 layers inside a single forward pass:
//   - index_sel:        most recent index source's selected top-k slot IDs/counts
//   - cand_blocks:      L20 candidate block selection consumed by L24/28/32/36
//   - gathered_kv:      optional DCP > 1 full-prefix compressed KV workspace (ragged prefill)
//   - sparse_kv:        optional DCP > 1 sparse top-k compressed KV workspace (batched decode)
//   - gathered_swa_*:   optional DCP > 1 batched unsharded SWA rings (encoder / decoder field)
struct Csa2StepSharedState {
    ops::Csa2IndexerSelection index_sel{};
    ops::Csa2CandidateBlockSelection cand_blocks{};
    Csa2GatheredKvWorkspace gathered_kv{};
    Csa2SparseGatheredKvWorkspace sparse_kv{};
    Csa2GatheredSwaWorkspace gathered_swa_enc{};
    Csa2GatheredSwaWorkspace gathered_swa_dec{};
    bool has_index_sel   = false;
    bool has_cand_blocks = false;
};

[[nodiscard]] ops::RopeSpec make_csa2_rope_spec(const DeepSeekV41Config& cfg,
                                                const DeepSeekV41Weights& weights,
                                                std::uint32_t layer_idx, std::int32_t dim,
                                                bool inverse = false) noexcept;

[[nodiscard]] ops::RopeSpec make_dspark_rope_spec(const DeepSeekV41Config& cfg, std::int32_t dim,
                                                  bool inverse = false) noexcept;

[[nodiscard]] ops::Csa2Geometry make_csa2_geometry(const DeepSeekV41Config& cfg,
                                                   std::uint32_t layer_idx,
                                                   std::uint32_t local_heads,
                                                   std::uint32_t swa_ring_slots) noexcept;

[[nodiscard]] ops::Csa2Geometry make_dspark_geometry(const DeepSeekV41Config& cfg,
                                                     std::uint32_t local_heads,
                                                     std::uint32_t swa_ring_slots) noexcept;

// Gathers a DCP-sharded SWA ring (before_swa.cp_size > 1) across dcp_group into a contiguous
// unsharded (cp_size = 1) workspace view with swa_ring_slots = cp_size * local_slots.
// Zone-3 before_swa remains untouched and 100% DCP-sharded.
[[nodiscard]] ops::Csa2SwaRingStateView
gather_dcp_swa_ring(const ops::Csa2SwaRingStateView& before_swa, const ops::Csa2KvFormat& kv_fmt,
                    comm::CollectiveGroup* dcp_group, WorkspaceArena& ws,
                    const ExecutionView& exec);

void reserve_dcp_swa_ring_gather(SizingArena& sa, const ops::Csa2KvFormat& kv_fmt,
                                 std::int32_t head_dim, std::uint32_t swa_ring_slots,
                                 std::uint32_t dcp_size, std::int32_t max_batch);

// Gathers a contiguous range [begin_layer, end_layer) within ONE Zone-3 SWA field (must not
// straddle decoder_start_layer) across dcp_group in a single AllGather.
[[nodiscard]] Csa2GatheredSwaWorkspace
gather_dcp_swa_ring_view_range(const ops::Csa2SwaRingStateView& before_swa,
                               std::uint32_t layer_begin, std::uint32_t num_layers,
                               const ops::Csa2KvFormat& kv_fmt, comm::CollectiveGroup* dcp_group,
                               WorkspaceArena& ws, const ExecutionView& exec);

[[nodiscard]] Csa2GatheredSwaWorkspace
gather_dcp_swa_ring_range(const DeepSeekV41Config& cfg, const DeepSeekV41ContextViews& ctx,
                          const ops::StateImageBatchView& state, std::uint32_t begin_layer,
                          std::uint32_t end_layer, comm::CollectiveGroup* dcp_group,
                          WorkspaceArena& ws, const ExecutionView& exec);

void reserve_dcp_swa_ring_range(SizingArena& sa, const ops::Csa2KvFormat& kv_fmt,
                                std::int32_t head_dim, std::uint32_t swa_ring_slots,
                                std::uint32_t dcp_size, std::uint32_t num_layers,
                                std::int32_t max_batch);

// Plans and allocates a reusable temporary DCP > 1 compressed KV-gather workspace when
// total KV-gather bytes strictly beat Q/O exchange bytes across `num_consumers` layers and
// fit within `ws_cap_bytes`. Leaves `out.enabled = false` otherwise.
void plan_dcp_compressed_kv_gather(const DeepSeekV41Config& cfg,
                                   const DeepSeekV41ContextLayout& ctx_layout,
                                   const model::RankIdentity& rank,
                                   std::span<const std::int32_t> seq_end_positions_host,
                                   const Tensor& seq_end_positions_dev, std::int32_t tokens,
                                   std::int32_t ratio, std::int32_t num_consumers,
                                   std::size_t ws_cap_bytes, Csa2GatheredKvWorkspace& out,
                                   WorkspaceArena& ws);

// Plans and allocates a reusable O(top_k) sparse selected-slot compressed KV workspace for
// DCP > 1 batched decode across [begin_layer, end_layer). Evaluates physical wire-volume
// crossover per index source group and sets `out.layer_mask` for every qualifying layer.
void plan_dcp_sparse_kv_gather_batched(const DeepSeekV41Config& cfg,
                                       const DeepSeekV41ContextLayout& ctx_layout,
                                       const DeepSeekV41Weights& weights,
                                       const model::RankIdentity& rank, std::uint32_t begin_layer,
                                       std::uint32_t end_layer, std::int32_t batch_size,
                                       std::int32_t width, Csa2SparseGatheredKvWorkspace& out,
                                       WorkspaceArena& ws);

void reserve_dcp_sparse_kv_gather_batched(SizingArena& sa, const DeepSeekV41Config& cfg,
                                          const DeepSeekV41ContextLayout& ctx_layout,
                                          const model::RankIdentity& rank, std::int32_t max_batch,
                                          std::int32_t max_batched_w);

[[nodiscard]] ops::ActivationPacketPlan plan_wo_a_packet(const DeepSeekV41Config& cfg,
                                                         const ProjWeight& wo_a,
                                                         std::uint32_t local_groups,
                                                         std::int32_t min_tokens,
                                                         std::int32_t max_tokens);

[[nodiscard]] ops::ActivationPacketPlan
plan_csa2_input_packet(const DeepSeekV41Config& cfg, const MainLayerWeights& lw,
                       std::uint32_t layer_idx, bool skip_compressor, std::int32_t min_tokens,
                       std::int32_t max_tokens);

[[nodiscard]] ops::ActivationPacketPlan
plan_l20_bridge_input_packet(const DeepSeekV41Config& cfg, const MainLayerWeights& l20,
                             std::uint32_t l20_idx, std::int32_t min_tokens,
                             std::int32_t max_tokens);

[[nodiscard]] std::size_t csa2_shared_state_workspace_bytes(const DeepSeekV41Config& cfg,
                                                            std::int32_t max_tokens,
                                                            bool needs_cp_keys);

[[nodiscard]] Csa2StepSharedState allocate_csa2_shared_state(const DeepSeekV41Config& cfg,
                                                             std::int32_t tokens,
                                                             std::int32_t batch,
                                                             std::int32_t width,
                                                             bool needs_cp_keys,
                                                             WorkspaceArena& ws);

[[nodiscard]] std::size_t csa2_layer_workspace_bytes(const DeepSeekV41Config& cfg,
                                                     const DeepSeekV41ContextLayout& ctx,
                                                     const MainLayerWeights& lw,
                                                     std::uint32_t layer_idx,
                                                     const model::RankIdentity& rank,
                                                     std::int32_t max_tokens,
                                                     std::int32_t max_batch,
                                                     std::int32_t max_batched_w = 1);

struct Csa2RaggedStepArgs {
    const ops::RaggedBatchView* batch      = nullptr;
    const DeepSeekV41ContextViews* ctx     = nullptr;
    const ops::StateImageBatchView* state  = nullptr;
    const Tensor* swa_valid_floor          = nullptr; // Optional Device I32 [num_seqs]
    bool is_kv_readonly_replay             = false;
    bool skip_compressor                   = false; // True on L20 after YoCo pre-compact KV fill
    bool pcp_split_active                  = false; // True when PCP>1 and chunk len >= 128 * pcp_size
    bool skip_swa_commit                   = false;
    const ops::ActivationPacket* x_packet  = nullptr;
};

struct Csa2BatchedStepArgs {
    Tensor positions{};          // Device I32 [W, B]
    Tensor valid_columns{};      // Device I32 [B]
    Tensor table_rows{};         // Device I32 [B]
    const DeepSeekV41ContextViews* ctx    = nullptr;
    const ops::StateImageBatchView* state = nullptr;
    const Tensor* swa_valid_floor         = nullptr; // Optional Device I32 [B]
    bool is_kv_readonly_replay            = false;
    // When non-empty (SpeculativeVerify W > 1), temp_swa is written directly into this
    // persistent per-layer buffer and SWA commit is deferred until Verify Decision!
    ops::Csa2TempSwaBuffer* deferred_temp_swa_out = nullptr;
    const ops::ActivationPacket* x_packet         = nullptr;
};

// Executes one main-layer CSA2 attention block: x [H, T] -> out [H, T].
void run_csa2_attention_ragged(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                               const MainLayerWeights& lw, std::uint32_t layer_idx,
                               const model::RankIdentity& rank, const ParallelCommBindings& comm,
                               const Tensor& x, const Csa2RaggedStepArgs& args,
                               Csa2StepSharedState& shared, Tensor& out, WorkspaceArena& ws,
                               const ExecutionView& exec);

void run_csa2_attention_batched(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                                const MainLayerWeights& lw, std::uint32_t layer_idx,
                                const model::RankIdentity& rank, const ParallelCommBindings& comm,
                                const Tensor& x, const Csa2BatchedStepArgs& args,
                                Csa2StepSharedState& shared, Tensor& out, WorkspaceArena& ws,
                                const ExecutionView& exec);

// Runs ONLY L20's compressor + indexer.wk + csa2_index_key_prepare over full encoder sequence x [H, N]
// (used by Form II Encoder-Only P and by YoCo Prefill right before compacting to decoder tail).
void run_l20_kv_bridge_ragged(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                              const MainLayerWeights& l20, std::uint32_t l20_idx,
                              const Tensor& x_l20_normed, const ops::RaggedBatchView& batch,
                              const DeepSeekV41ContextViews& ctx,
                              const ops::StateImageBatchView& state, bool is_kv_readonly_replay,
                              WorkspaceArena& ws, const ExecutionView& exec,
                              const ops::ActivationPacket* x_packet = nullptr);

} // namespace ninfer::models::deepseek_v41
