#pragma once

#include "common/dflash/executor.h"
#include "common/dflash/pp_relay.h"
#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/execution/comm_bindings.h"
#include "glm5next/weights.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::glm5next {

struct RaggedTextStepInput {
    Tensor token_ids{}; // I32 [N]
    ops::RaggedBatchView batch{};
    ops::PagedKvTrackView main_latent{};
    ops::PagedKvTrackView main_index{};
    ops::StateImageBatchView state{};
    Tensor vision_features{};
    Tensor vision_dst_cols{};
    Tensor external_embed_in{};   // Optional pre-embedded BF16 [H, N]
    Tensor external_hidden_in{};  // PP input BF16 [4*H, N]
    Tensor external_hidden_out{}; // PP output BF16 [4*H, N]
    Tensor mtp_conditioning_out{}; // Optional BF16 [H, N] (post-final_norm)
    Tensor dflash_features_out{};  // Optional BF16 [H * num_targets, T_eff]
    Tensor dflash_relay_buf{};     // Optional BF16 [H, T_eff, outgoing_slots]
    const common::dflash::DFlashRaggedRelayDeviceWindow* dflash_relay_window = nullptr;
    std::uint64_t microbatch_id = 0;
    std::int32_t slot_tokens    = 0;
    comm::MoeRegime moe_regime  = comm::MoeRegime::Prefill;
    bool graph_capture_mode     = false;
    bool zero_source            = false;
};

struct BatchedTextStepInput {
    Tensor token_ids{};     // I32 [W, B]
    Tensor positions{};     // I32 [W, B]
    Tensor valid_columns{}; // Optional I32 [B] (defaults to W)
    Tensor table_rows{};    // I32 [B]
    ops::PagedKvTrackView main_latent{};
    ops::PagedKvTrackView main_index{};
    ops::StateImageBatchView state{};
    const Glm5NextReplayRecords* replay_records = nullptr;
    Tensor external_hidden_in{};   // PP input BF16 [4*H, W*B]
    Tensor external_hidden_out{};  // PP output BF16 [4*H, W*B]
    Tensor mtp_conditioning_out{}; // Optional BF16 [H, W*B] (post-final_norm)
    Tensor dflash_features_out{};  // Optional BF16 [H * num_targets, W*B]
    Tensor dflash_relay_buf{};     // Optional BF16 [H, W*B, outgoing_slots]
    std::uint64_t microbatch_id = 0;
    std::int32_t slot_tokens    = 0;
    comm::MoeRegime moe_regime  = comm::MoeRegime::Decode;
    bool graph_capture_mode     = false;
    bool zero_source            = false;
};

class Glm5NextTextExecutor {
public:
    Glm5NextTextExecutor(const Glm5NextConfig& cfg, const Glm5NextContextLayout& ctx,
                         const Glm5NextWeights& weights, const model::ExecutionTopology& topo,
                         model::RankId rank, ParallelCommBindings comm, std::int32_t max_tokens,
                         std::int32_t max_batch,
                         common::dflash::DFlashPpRelayPlan dflash_relay = {});

    // max_tokens bounds flattened tokens N or W*B (including collective slot padding).
    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens,
                                              std::int32_t max_batch) const;

    void forward_ragged(const RaggedTextStepInput& in, Tensor& hidden_out, WorkspaceArena& ws,
                        const ExecutionView& exec) const;

    void forward_batched(const BatchedTextStepInput& in, Tensor& hidden_out, WorkspaceArena& ws,
                         const ExecutionView& exec) const;

    // Folds speculative replay records into durable StateImage (KDA recurrent+conv + KPool tails).
    // commit_columns[b] is accepted count in [0, valid_columns[b]]; 0 leaves row untouched.
    void fold_speculative_state(const Glm5NextReplayRecords& records,
                                const ops::StateImageBatchView& state, const Tensor& commit_columns,
                                const ExecutionView& exec) const;

    // Folds a single verify batch row into an arbitrary checkpoint StateImage destination
    // for cap_cols columns BEFORE live state mutation overwrites src_state_offset.
    void fold_speculative_checkpoint_row(const Glm5NextReplayRecords& records, MemorySpan arena_base,
                                         std::size_t state_image_bytes, std::int32_t row,
                                         std::int64_t src_state_offset,
                                         std::int64_t dst_state_offset, std::int32_t cap_cols,
                                         const Tensor& single_src_off, const Tensor& single_dst_off,
                                         const Tensor& single_cap_cols,
                                         const ExecutionView& exec) const;

private:
    template <class Step>
    void run(const Step& in, Tensor& hidden_out, WorkspaceArena& ws,
             const ExecutionView& exec) const;

    const Glm5NextConfig& cfg_;
    const Glm5NextContextLayout& ctx_;
    const Glm5NextWeights& w_;
    model::RankIdentity rank_;
    model::EpInputSharing sharing_;
    model::EpInputSharing no_sp_sharing_;
    ParallelCommBindings comm_;
    std::vector<std::uint32_t> feature_slot_for_layer_;
    common::dflash::DFlashPpRelayPlan dflash_relay_{};
    std::vector<std::size_t> moe_workspace_;
    bool has_local_moe_ = false;
};

void vtp_embed_tokens(const Tensor& ids, const Weight& weight, std::int32_t vocab_begin,
                      Tensor& out, std::uint32_t vtp_size, bool distinct,
                      comm::CollectiveGroup* group, WorkspaceArena& ws, const ExecutionView& exec);

} // namespace ninfer::models::glm5next
