#pragma once

#include "qwen4/execution/text.h"

namespace ninfer::models::qwen4 {

// Program owns the prepared backends and ExpertCache. Use the same math and
// placement spec for preparation, workspace sizing, and dispatch.
[[nodiscard]] comm::MoeTopologySpec
make_qwen4_moe_topology_spec(const Qwen4Config&, const MoeFfnWeights&, const model::RankIdentity&,
                             const ParallelCommBindings&, int max_tokens, bool host_offload = false,
                             const DeviceContext* device = nullptr, ExpertCache* cache = nullptr,
                             ops::EpWireFormat wire               = ops::EpWireFormat::Bf16,
                             std::atomic<bool>* host_offload_busy = nullptr,
                             bool replicated                      = false,
                             comm::MoeRegime regime               = comm::MoeRegime::Unified);

struct FfnDispatch {
    const model::RankIdentity& rank;
    const ParallelCommBindings& comm;
    comm::MoeBackend* backend = nullptr;
    ExpertBankId bank{};
    std::size_t backend_bytes = 0;
    int slot_tokens           = 0;
    bool replicated           = false;
    bool graph_capture        = false;
    bool zero_source          = false;
};

[[nodiscard]] std::size_t moe_backend_workspace_bytes(const Qwen4Config&, const MoeFfnWeights&,
                                                      const model::RankIdentity&,
                                                      const ParallelCommBindings&,
                                                      comm::MoeBackend*, int max_tokens,
                                                      bool replicated, comm::MoeRegime);

[[nodiscard]] std::size_t ffn_workspace_bytes(const TextConfig&, const DenseMlpWeights&,
                                              const MoeFfnWeights&, const model::RankIdentity&,
                                              int tokens, std::size_t backend_bytes);

void run_ffn(const TextConfig&, const DenseMlpWeights&, const MoeFfnWeights&, const FfnDispatch&,
             const Tensor& input, ops::MoeTokenValidity, Tensor output, WorkspaceArena&,
             const ExecutionView&);

} // namespace ninfer::models::qwen4
