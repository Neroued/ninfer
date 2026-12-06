#pragma once

#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/execution_shape.h"
#include "models/qwen4/state/state_image.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"

#include <functional>

namespace ninfer::models::qwen4::execution {

struct DraftExecution {
    MemoryArena& workspace;
    const StateViews& states;
};

struct DraftInputs {
    Tensor anchors, frontiers, valid_columns, state_offsets, live_rows;
    const ops::SamplingConfig* sampling;
    ops::ContextBucket bucket;
};

struct DraftOutputs {
    Tensor ids, positions, drafts, candidate_ids, proposal_q, confidences;
};

struct DraftReadout {
    Tensor query, key, value, positions, valid_columns, output;
    ConstCyclicKVCacheLayerView context;
    ops::AttentionHeadGeometry geometry;
    MemorySpan scratch;
    bool causal;

    [[nodiscard]] ops::OpGraphProfile profile(ops::ContextBucket) const;
    void execute(ops::ContextBucket, CudaExecutionView) const;
};

using DraftSubmit = std::function<void(const DraftReadout&)>;

class DFlashRun {
public:
    DFlashRun(const Parameters&, DraftExecution, DraftInputs, DraftOutputs, CudaExecutionView);
    void stem();
    void attention(std::uint32_t layer, const DraftSubmit& = {});
    [[nodiscard]] DraftReadout bind_attention(std::uint32_t layer) const;
    void mlp(std::uint32_t layer);
    void finish();

private:
    [[nodiscard]] DraftReadout readout(std::uint32_t layer, const std::array<Tensor, 4>&) const;
    const Parameters& parameters_;
    DraftExecution execution_;
    DraftInputs inputs_;
    DraftOutputs outputs_;
    CudaExecutionView cuda_;
    MemoryArena::Scope scope_;
    Tensor residual_;
};

void draft_append_context(const Parameters&, DraftExecution, const Tensor& features,
                          const Tensor& positions, const Tensor& counts, const Tensor& offsets,
                          ops::ContextKVMaterializeExecutionEnvelope, CudaExecutionView);
void draft_append_context(const Parameters&, DraftExecution, const Tensor& features,
                          const Tensor& positions, const ops::RaggedSequenceView&,
                          const Tensor& offsets, CudaExecutionView);

[[nodiscard]] std::size_t draft_workspace_capacity(const ModelProfile&, int width, int max_batch,
                                                   std::uint32_t max_context);
[[nodiscard]] std::size_t draft_context_workspace_capacity(const ModelProfile&,
                                                           const ExecutionShape&);

} // namespace ninfer::models::qwen4::execution
