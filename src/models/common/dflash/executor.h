#pragma once

#include "common/coupled_vocab.h"
#include "common/dflash/pp_relay.h"
#include "common/dflash/weights.h"
#include "common/proposal_head.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/registry.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/views.h"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::common::dflash {

struct DFlashGeometry {
    std::uint32_t hidden_size      = 0;
    std::uint32_t vocab_size       = 0;
    std::int32_t vocab_shard_begin = 0;
    std::uint32_t swa_capacity     = 0;
    std::uint32_t swa_padded_cap   = 0;
    ops::StateFieldSlice swa_k_field{};
    ops::StateFieldSlice swa_v_field{};
    bool has_swa_fields = false;
    std::uint32_t vtp_replicas = 1U;
};

// The model owns the configuration, device weight views and collective groups for the
// executor's lifetime. State storage is supplied separately for each batch.
struct DFlashBindings {
    const DFlashConfig& config;
    const DFlashWeights& weights;
    const ProposalHeadView& proposal;
    const Weight& token_embedding;
    const ProjWeight& output_head;
    DFlashGeometry geometry;
    std::uint32_t tp_size            = 1;
    std::uint32_t vtp_size           = 1;
    comm::CollectiveGroup* tp_group  = nullptr;
    comm::CollectiveGroup* vtp_group = nullptr;
    // Independent context K/V policies, one pair per layer. Empty selects A16 for both.
    std::span<const std::array<ops::ActivationPolicy, 2>> context_policies{};
    std::optional<model::ProposalHeadMode> proposal_mode{};
};

struct DFlashProposeInput {
    Tensor anchors;       // Device I32 [B] (latest committed token per row)
    Tensor frontiers;     // Device I32 [B] (committed context length L per row)
    Tensor valid_columns; // Device I32 [B] (query block width V in [0, W] per row; 0 = inactive)
    Tensor table_rows;    // Device I32 [B] (used by full_attention layers)
    Tensor live_rows;     // Device I32 [B]
    ops::StateImageBatchView state{};
    ops::PagedKvTrackView full_kv{};           // Required for full_attention layers
    std::int32_t block_width              = 8; // W = 1 anchor + (W-1) masks (e.g. K=7 => W=8)
    model::ProposalHeadMode proposal_head = model::ProposalHeadMode::Dedicated;
    // Device SamplingConfig[B] required for DFlash2 (temperature zero for greedy)
    const ops::SamplingConfig* sampling_configs = nullptr;
};

struct DFlashProposeOutputs {
    Tensor drafts; // Device I32 [W - 1, B]
    // Populated only for DFlash2 (sparse candidate selector):
    Tensor candidate_ids; // Device I32 [top_k, W - 1, B]
    Tensor proposal_q;    // Device FP32 [top_k, W - 1, B]
    Tensor confidence;    // Device FP32 [W - 1, B]
};

class DFlashExecutor {
public:
    explicit DFlashExecutor(const DFlashBindings& bindings);

    // max_tokens bounds the total columns of any one invocation, including W * B.
    // Specify max_block_width when the proposal width has a tighter bound than prefill.
    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens,
                                              std::int32_t max_batch) const {
        return workspace_bytes(max_tokens, max_batch, max_tokens);
    }

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens, std::int32_t max_batch,
                                              std::int32_t max_block_width) const;

    // Materialize captured target features into the cyclic and paged KV tracks.
    // Optional host_cu mirrors batch.cu_seqlens during the call and avoids a
    // device readback for packed prefill with overlong rows.
    void materialize_ragged(const Tensor& captured_features, const ops::RaggedBatchView& batch,
                            const ops::StateImageBatchView& state,
                            const ops::PagedKvTrackView* full_kv, WorkspaceArena& workspace,
                            const ExecutionView& exec,
                            std::span<const std::int32_t> host_cu = {}) const;

    void materialize_prefix(const Tensor& captured_features, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows, std::uint32_t min_count,
                            std::uint32_t max_count, const ops::StateImageBatchView& state,
                            const ops::PagedKvTrackView* full_kv, WorkspaceArena& workspace,
                            const ExecutionView& exec) const;

    // Runs DFlash1 or DFlash2 masked-block draft forward and proposal.
    void propose_block(const DFlashProposeInput& in, const common::CoupledVocabExecutor& vocab,
                       DFlashProposeOutputs& out, WorkspaceArena& workspace,
                       const ExecutionView& exec) const;

    // An idle replica still owns output rows for every active replica.
    void propose_zero_source(std::int32_t batch, std::int32_t width, model::ProposalHeadMode mode,
                             WorkspaceArena& workspace, const ExecutionView& exec) const;

private:
    [[nodiscard]] bool cross_replica() const noexcept {
        return geom_.vtp_replicas > 1U && vtp_size_ > 1U;
    }

    [[nodiscard]] Tensor head_keys(const Tensor& tail, bool dedicated, WorkspaceArena& workspace,
                                   const ExecutionView& exec) const;
    void materialize(const Tensor& captured_features, const Tensor& positions,
                     const ops::RaggedBatchView* ragged, const Tensor& counts,
                     const Tensor& table_rows, ops::KvPrefixEnvelope envelope,
                     const ops::StateImageBatchView& state, const ops::PagedKvTrackView* full_kv,
                     WorkspaceArena& workspace, const ExecutionView& exec,
                     std::span<const std::int32_t> host_cu = {}) const;

    std::array<ops::ActivationPolicy, 2> context_policies(std::size_t i) const;
    std::span<const std::array<ops::ActivationPolicy, 2>> context_policies_;
    std::optional<model::ProposalHeadMode> proposal_mode_;

    const DFlashConfig& cfg_;
    const DFlashWeights& w_;
    const ProposalHeadView& proposal_;
    const Weight& token_embedding_;
    const ProjWeight& output_head_;
    DFlashGeometry geom_;
    std::uint32_t tp_size_;
    std::uint32_t vtp_size_;
    comm::CollectiveGroup* tp_group_;
    comm::CollectiveGroup* vtp_group_;
    std::int32_t local_hq_     = 0;
    std::int32_t local_hk_     = 0;
    bool feature_proj_sharded_ = false;
};

struct DFlashRaggedRelayDeviceWindow {
    bool clipped                  = false;
    bool contiguous               = true;
    std::int32_t contiguous_begin = 0;
    std::int32_t total_tokens     = 0;
    Tensor keep_indices;                  // Device I32 [total_tokens] when clipped && !contiguous
    ops::RaggedBatchView clipped_batch{}; // Populated when clipped && need_clipped_batch
};

[[nodiscard]] DFlashRaggedRelayDeviceWindow
bind_dflash_ragged_relay_device_window(const DFlashRaggedRelayWindow& window,
                                       const ops::RaggedBatchView& batch, bool need_clipped_batch,
                                       WorkspaceArena& workspace, const ExecutionView& exec);

void capture_dflash_relay_plane(const Tensor& src_h_n, Tensor& relay_buf, std::int32_t plane_idx,
                                const DFlashRaggedRelayDeviceWindow* window,
                                const ExecutionView& exec);

void materialize_dflash_relay_features(const DFlashPpRelayPlan& plan, const Tensor& relay_buf,
                                       Tensor& dst_features, const ExecutionView& exec);

} // namespace ninfer::models::common::dflash
