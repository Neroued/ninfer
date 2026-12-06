#pragma once

#include "models/qwen4/execution/qsa.h"

#include "models/qwen4/execution/batch.h"
#include "models/qwen4/execution/workspace.h"
#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/state/state_image.h"
#include "models/qwen4/state/kv_cache.h"
#include "models/common/moe/schedule.h"
#include "models/common/parallel_execution.h"

namespace ninfer::models::qwen4::execution {

struct TextExecution {
    MemoryArena& workspace;
    const StateViews& states;
    const QsaCache& cache;
    moe::Schedule* experts = nullptr;
    Tensor qsa_raw_records, qsa_coordinate_records, ple_records;
    ParallelExecution* parallel = nullptr;
    // A preceding producer may use the same communicator on its own stream.
    const CudaCompletionEvent* first_collective_ready = nullptr;
    Tensor conditioning;
    Tensor features;
};

// Activations stay live across the Host PLE handoff. All borrowed views follow the Program's
// compute stream; canonical publication belongs to Program.
class TextRun {
public:
    TextRun(const Parameters&, TextExecution, BatchView, StateUpdate, CudaExecutionView);
    void enter_sequence_parallel();
    void consume_ple(const Tensor& embedding);

    // GPU bodies share the same activation frame in eager execution and graph capture.
    void stem(std::optional<models::vision::EmbeddingView> = {});
    [[nodiscard]] bool advance_layer(std::uint32_t layer);
    void mixer(std::uint32_t layer, const QsaSubmit& = {});
    [[nodiscard]] QsaRun local_qsa(std::uint32_t layer);
    void resident_ffn(std::uint32_t layer);
    void gpu_moe(const moe::GpuCall&);
    void combine(std::uint32_t layer);
    void finish(Tensor sample, Tensor logits = {}, std::span<const std::int32_t> columns = {});

    [[nodiscard]] Tensor& block_output() { return roots_.output; }


private:
    [[nodiscard]] bool needs_attention_mix(std::uint32_t layer) const;
    void mix(const HcParameters&, Tensor& injection);
    void combine_mix(const Tensor& output, const Tensor& previous_injection,
                     const HcParameters& next, Tensor& next_injection);
    [[nodiscard]] Tensor reduce_output();
    const Parameters& parameters_;
    TextExecution execution_;
    BatchView batch_;
    StateUpdate update_;
    CudaExecutionView cuda_;
    TokenPartition partition_;
    MemoryArena::Scope scope_;
    workspace::Roots roots_;
    std::optional<moe::Schedule::Activity> expert_activity_;
    bool waiting_moe_ = false;
    bool partitioned_ = false;
};

void project_head(const Tensor& sample, const LinearParameters&, Tensor& logits, MemoryArena&,
                  CudaExecutionView);

} // namespace ninfer::models::qwen4::execution
