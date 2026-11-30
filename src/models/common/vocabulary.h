#pragma once

#include "core/buffer.h"
#include "models/common/parallel_execution.h"
#include "models/common/parallel.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/sampling.h"

#if NINFER_ENABLE_DISTRIBUTED
#    include "distributed/communication.h"
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models {

// Single model-layer vocabulary orchestrator for both single-device (peer == nullptr, R = 1)
// and distributed sharded vocabulary (peer != nullptr, R = peer->size()).
// Owns transient single-device candidate allocation in `workspace` vs pre-registered
// collective spans (`local`/`gathered`) for distributed gather.
struct Vocabulary {
    static constexpr int candidates          = 20;
    static constexpr int candidates_with_lse = candidates + 1;
    static constexpr int greedy_candidates   = 1;
    static constexpr int greedy_with_lse     = greedy_candidates + 1;

    std::uint32_t begin  = 0;
    std::uint32_t domain = 0;
    MemoryArena& workspace;
    CudaExecutionView cuda;
    ParallelExecution* peer = nullptr;
    MemorySpan local        = {};
    MemorySpan gathered     = {};

    [[nodiscard]] static std::size_t workspace_bytes(std::int32_t physical_rows,
                                                     std::int64_t max_columns, std::int32_t k,
                                                     ops::CandidateFormat format,
                                                     bool distributed);

    void sample(const Tensor& logits, const ops::SamplingConfig* configs, const Tensor& valid,
                const Tensor& live_rows, const Tensor& positions, int purpose, Tensor& ids,
                Tensor top1_probabilities = {}) const;

    // Raw greedy top-1 token + full-domain top-1 probability (draft/MTP proposal heads).
    // `valid` may be empty (dense all columns active) or Device I32 [B] with 0/1 flags.
    void propose_greedy(const Tensor& logits, const Tensor& valid, Tensor& ids,
                        Tensor& confidences) const;

    void accept(const Tensor& logits, const ops::SamplingConfig* configs, const Tensor& valid,
                const Tensor& live_rows, const Tensor& drafts, const Tensor& extents,
                const Tensor& positions, Tensor& licensed, Tensor& counts) const;

    void accept_sparse(const Tensor& logits, const ops::SamplingConfig* configs,
                       const Tensor& valid, const Tensor& live_rows, const Tensor& drafts,
                       const Tensor& candidate_ids, const Tensor& q, const Tensor& extents,
                       const Tensor& positions, Tensor& licensed, Tensor& counts) const;

private:
    [[nodiscard]] Tensor collect(const Tensor& logits, const ops::SamplingConfig* configs,
                                 const Tensor& valid, const Tensor& drafts, int k,
                                 ops::CandidateFormat format) const;
};

#if NINFER_ENABLE_DISTRIBUTED
// Cross-replica coupled vocabulary projector for `vocab_tp > tp` (e.g. DP8 + TP1 + EP8 + Vocab_TP8).
// Executes: AllGather(hidden [H, B_slot]) -> local [V_local, H] head GEMM -> Peer AllToAll
// exchange of logit shards -> 2D scatter into local complete [V_total, B_slot] BF16 logits.
// Every replica receives complete logits for its own rows so Sampling, Penalties, Grammar masks,
// and RNG remain 100% replica-local with zero host sync and full CUDA Graph capturability.
class CoupledVocabExecutor {
public:
    struct Config {
        std::uint32_t hidden           = 0;
        std::uint32_t total_vocabulary = 0;
        std::uint32_t max_slot_columns = 0;
        // Contiguous vocabulary shard [begin, size) owned by each rank in `vocab_group`.
        std::vector<IndexRange> shard_ranges;
    };

    // Builds aligned contiguous vocabulary shard ranges for a coupled `vocab_tp_size` group.
    [[nodiscard]] static Config make_config(std::uint32_t hidden, std::uint32_t total_vocabulary,
                                            std::uint32_t max_slot_columns,
                                            std::uint32_t vocab_tp_size);

    [[nodiscard]] static distributed::GroupRequirements
    group_requirements(distributed::GroupId group_id, std::uint32_t self_rank, const Config&);

    [[nodiscard]] static std::size_t device_memory_bytes(std::uint32_t self_rank, const Config&);

    CoupledVocabExecutor(Config, const distributed::Group& vocab_group, DeviceContext&);
    ~CoupledVocabExecutor() = default;
    CoupledVocabExecutor(const CoupledVocabExecutor&)            = delete;
    CoupledVocabExecutor& operator=(const CoupledVocabExecutor&) = delete;

    [[nodiscard]] std::size_t device_bytes() const noexcept { return storage_.size(); }

    // Projects `local_hidden [H, active_cols]` (0 <= active_cols <= slot_cols <= max_slot_columns)
    // and writes complete `[V_total, slot_cols]` BF16 logits into `full_logits_out`.
    void project(const Tensor& local_hidden, std::uint32_t slot_cols, const Weight& head_weight,
                 ops::LinearPolicy head_policy, Tensor& full_logits_out, MemoryArena& workspace,
                 CudaExecutionView cuda);

    // Zero-source participation (active_cols == 0): contributes zero hidden rows while still
    // computing this rank's vocabulary shard GEMM for active peers in the coupled group.
    void project_zero_source(std::uint32_t slot_cols, const Weight& head_weight,
                             ops::LinearPolicy head_policy, MemoryArena& workspace,
                             CudaExecutionView cuda);

private:
    void execute_impl(const Tensor* local_hidden, std::uint32_t slot_cols,
                      const Weight& head_weight, ops::LinearPolicy head_policy,
                      Tensor* full_logits_out, MemoryArena& workspace, CudaExecutionView cuda);

    Config cfg_;
    const distributed::Group& group_;
    std::uint32_t self_rank_ = 0;
    std::size_t hidden_pad_offset_     = 0;
    std::size_t hidden_gather_offset_  = 0;
    std::size_t local_logits_offset_   = 0;
    std::size_t recv_logits_offset_    = 0;
    DeviceBuffer storage_;
    distributed::ScopedSymmetricWindow recv_window_;
};
#endif

} // namespace ninfer::models
