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

// Persistent step-scoped buffers shared across CSA2 layers inside a single forward pass:
//   - index_sel:     most recent index source's selected top-k slot IDs/counts (reused by downstream layers)
//   - cand_blocks:   L20 candidate block selection consumed by L24/28/32/36
struct Csa2StepSharedState {
    ops::Csa2IndexerSelection index_sel{};
    ops::Csa2CandidateBlockSelection cand_blocks{};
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

[[nodiscard]] ops::ActivationPacketPlan plan_wo_a_packet(const DeepSeekV41Config& cfg,
                                                         const ProjWeight& wo_a,
                                                         std::uint32_t local_groups,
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
