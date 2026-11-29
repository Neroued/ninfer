#pragma once

#include "models/common/parallel_execution.h"
#include "ninfer/ops/sampling.h"

#include <cstddef>
#include <cstdint>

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

} // namespace ninfer::models
