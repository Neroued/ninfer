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

// Agreed cross-replica coupled vocabulary protocol mode for one step (`vocab_tp > tp`).
enum class CoupledVocabMode : std::uint8_t {
    None        = 0, // No replica in the coupled vocab group samples on this step.
    Keys        = 1, // Candidate-First K=20 Keys (160 B/tok; Verify, Prefill, non-LSE Decode).
    KeysWithLse = 2, // Candidate-First K=20 KeysWithLse (168 B/tok + sanitized SamplingConfig AG).
    FullLogits  = 3, // Optional Eager slow path (Grammar Mask / non-zero Penalties; 0 persistent recv_logits).
};

struct CoupledVocabConfig {
    std::uint32_t hidden           = 0;
    std::uint32_t total_vocabulary = 0;
    std::uint32_t token_domain     = 0; // Public token domain <= total_vocabulary (0 -> total_vocabulary)
    std::uint32_t max_slot_columns = 0;
    // Contiguous vocabulary shard [begin, size) owned by each rank in `vocab_group`.
    std::vector<IndexRange> shard_ranges;
};

class CoupledVocabExecutor;

#if NINFER_ENABLE_DISTRIBUTED
// Cross-replica Candidate-First coupled vocabulary projector for `vocab_tp > tp`
// (e.g. DP8 + TP1 + EP8 + Vocab_TP8, DP16 + TP1 + EP16 + Vocab_TP16).
//
// Hot path (100% CUDA Graph capturable, zero Host sync, zero recv_logits VRAM, zero cudaMemcpy2DAsync):
//   1. AllGather(BF16 hidden [H, slot_cols]) (+ tiny sanitized SamplingConfig AG only for KeysWithLse)
//   2. Local sharded BF16 lm_head GEMM: [V_self, H] x [H, slot_cols * vtp] -> local_logits
//   3. Local ops::vocabulary_candidates -> compact candidate keys (16 B/tok MTP, 160-168 B/tok Main)
//   4. Compact PeerTransfer of candidate keys -> gathered_candidates [W, width, rows, vtp]
//   5. Replica-local ops::sample_vocabulary_candidates / accept_vocabulary_candidates.
//
// Optional slow path (FullLogits, ONLY when any replica uses Grammar Mask or non-zero Penalties):
//   Lazily allocates per-call full logits buffer and exchanges 1 column at a time (still zero
//   persistent recv_logits on default hot path and zero cudaMemcpy2DAsync).
class CoupledVocabExecutor {
public:
    using Config = CoupledVocabConfig;

    // Builds aligned contiguous vocabulary shard ranges for a coupled `vocab_tp_size` group.
    [[nodiscard]] static Config make_config(std::uint32_t hidden, std::uint32_t total_vocabulary,
                                            std::uint32_t max_slot_columns,
                                            std::uint32_t vocab_tp_size,
                                            std::uint32_t token_domain = 0);

    [[nodiscard]] static distributed::GroupRequirements
    group_requirements(distributed::GroupId group_id, std::uint32_t self_rank, const Config&);

    [[nodiscard]] static std::size_t device_memory_bytes(std::uint32_t self_rank, const Config&);

    // Peak workspace scratch bytes required for local vocabulary_candidates across slot_cols * vtp.
    [[nodiscard]] static std::size_t workspace_bytes(std::uint32_t self_rank, const Config&);

    CoupledVocabExecutor(Config, const distributed::Group& vocab_group, DeviceContext&);
    ~CoupledVocabExecutor() = default;
    CoupledVocabExecutor(const CoupledVocabExecutor&)            = delete;
    CoupledVocabExecutor& operator=(const CoupledVocabExecutor&) = delete;

    [[nodiscard]] std::size_t device_bytes() const noexcept { return storage_.size(); }
    [[nodiscard]] const Config& config() const noexcept { return cfg_; }
    [[nodiscard]] std::uint32_t vocab_tp_size() const noexcept {
        return static_cast<std::uint32_t>(cfg_.shard_ranges.size());
    }
    [[nodiscard]] std::uint64_t candidate_exchanges() const noexcept { return candidate_exchanges_; }
    [[nodiscard]] std::uint64_t full_logits_fallbacks() const noexcept {
        return full_logits_fallbacks_;
    }

    // Candidate-First main/verify path: gathers compact candidates [W, width, rows, vtp] into
    // `gathered_candidates_out` (where W = k + (format == KeysWithLse ? 1 : 0)).
    // `local_sanitized_configs_dev` is used ONLY when `format == KeysWithLse && k > 1` (must hold
    // device SamplingConfig[width * rows] with null pointers and temperature = tau > 0).
    void collect_candidates(const Tensor& local_hidden, std::uint32_t slot_cols, std::int32_t width,
                            std::int32_t rows, const Weight& head_weight,
                            ops::LinearPolicy head_policy, std::int32_t k,
                            ops::CandidateFormat format,
                            const ops::SamplingConfig* local_sanitized_configs_dev,
                            Tensor& gathered_candidates_out, MemoryArena& workspace,
                            CudaExecutionView cuda);

    // Zero-source participation matching `collect_candidates(slot_cols, k, format)`.
    void collect_candidates_zero_source(std::uint32_t slot_cols, const Weight& head_weight,
                                        ops::LinearPolicy head_policy, std::int32_t k,
                                        ops::CandidateFormat format, MemoryArena& workspace,
                                        CudaExecutionView cuda);

    // Candidate-First MTP greedy proposal (k=1, KeysWithLse, 16 B/tok on wire, configs=nullptr).
    void propose_greedy(const Tensor& local_hidden, std::uint32_t slot_cols,
                        const Weight& head_weight, ops::LinearPolicy head_policy,
                        const Tensor& valid, Tensor& ids, Tensor& confidences,
                        MemoryArena& workspace, CudaExecutionView cuda);

    // Zero-source participation matching `propose_greedy(slot_cols)`.
    void propose_greedy_zero_source(std::uint32_t slot_cols, const Weight& head_weight,
                                    ops::LinearPolicy head_policy, MemoryArena& workspace,
                                    CudaExecutionView cuda);

    // Optional eager slow path for Grammar Mask / non-zero Penalties: returns complete
    // `[V_total, active_cols]` BF16 logits in a lazily allocated buffer (0 bytes on hot path).
    [[nodiscard]] Tensor project_full_logits_slow(const Tensor& local_hidden,
                                                  std::uint32_t slot_cols,
                                                  const Weight& head_weight,
                                                  ops::LinearPolicy head_policy,
                                                  MemoryArena& workspace, CudaExecutionView cuda);

    // Zero-source participation matching `project_full_logits_slow(slot_cols)`.
    void project_full_logits_slow_zero_source(std::uint32_t slot_cols, const Weight& head_weight,
                                              ops::LinearPolicy head_policy, MemoryArena& workspace,
                                              CudaExecutionView cuda);

private:
    void gather_and_gemm(const Tensor* local_hidden, std::uint32_t slot_cols,
                         const Weight& head_weight, ops::LinearPolicy head_policy,
                         MemoryArena& workspace, CudaExecutionView cuda);

    void collect_candidates_impl(const Tensor* local_hidden, std::uint32_t slot_cols,
                                 std::int32_t width, std::int32_t rows, const Weight& head_weight,
                                 ops::LinearPolicy head_policy, std::int32_t k,
                                 ops::CandidateFormat format,
                                 const ops::SamplingConfig* local_sanitized_configs_dev,
                                 Tensor* gathered_candidates_out, MemoryArena& workspace,
                                 CudaExecutionView cuda);

    void full_logits_slow_impl(const Tensor* local_hidden, std::uint32_t slot_cols,
                               const Weight& head_weight, ops::LinearPolicy head_policy,
                               Tensor* full_logits_out, MemoryArena& workspace,
                               CudaExecutionView cuda);

    Config cfg_;
    const distributed::Group& group_;
    std::uint32_t self_rank_                  = 0;
    std::size_t zero_hidden_offset_           = 0;
    std::size_t hidden_pad_offset_            = 0;
    std::size_t hidden_gather_offset_         = 0;
    std::size_t local_logits_offset_          = 0;
    std::size_t local_candidates_offset_      = 0;
    std::size_t gathered_candidates_offset_   = 0;
    std::size_t default_configs_offset_       = 0;
    std::size_t sanitized_configs_pad_offset_ = 0;
    std::size_t sanitized_configs_gather_offset_ = 0;
    DeviceBuffer storage_;
    distributed::ScopedSymmetricWindow recv_window_;
    DeviceBuffer slow_full_logits_; // Lazily allocated ONLY on Grammar/Penalty slow path.
    std::uint64_t candidate_exchanges_   = 0;
    std::uint64_t full_logits_fallbacks_ = 0;
};
#endif

} // namespace ninfer::models
