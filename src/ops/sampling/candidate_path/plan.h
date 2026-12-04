#pragma once
#include "core/tensor.h"
#include "core/layout.h"
#include "core/arena.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/candidate_selector.h"
#include <cuda_runtime.h>
#include <span>

namespace ninfer::ops::common::operand {
struct Range;
}

namespace ninfer::ops::candidate_path_detail {
inline constexpr int kCodebookRank   = 256;
inline constexpr int kCodebookGroup  = 32;
inline constexpr int kCodebookGroups = kCodebookRank / kCodebookGroup;

struct CodebookPlanes {
    const void* data;
    const void* scales;
};

struct Codebooks {
    QType type;
    CodebookPlanes predecessor, successor;
};

enum class SelectorRoute { Direct, Lattice };

struct SelectorPlan {
    SelectorRoute route;
    int warps;
};

struct SelectorWorkspace {
    Tensor edges;
};

SelectorPlan select_candidate_path(CandidateSelectorInput input, int steps, int batch);
int maximum_lattice_batch(CandidateSelectorInput input, int steps);

template <class Allocator>
SelectorWorkspace allocate_selector_workspace(Allocator& allocator, SelectorPlan plan, int steps,
                                              int batch) {
    SelectorWorkspace out;
    if (plan.route == SelectorRoute::Lattice)
        out.edges = allocator.alloc(DType::FP32, {16, 16, steps, batch}, 256);
    return out;
}

void execute_candidate_path(CandidateSelectorInput input, const Tensor& candidate_ids,
                            const Tensor& unary_scores, const Tensor& keys,
                            const Tensor& projected_hidden, const Tensor& anchors,
                            Codebooks codebooks, const Tensor& base_positions,
                            const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                            const Tensor& confidence, const Tensor& live_rows,
                            std::span<const common::operand::Range> operands,
                            MemoryArena& workspace, cudaStream_t stream);
} // namespace ninfer::ops::candidate_path_detail
