#pragma once

#include "glm5next/config.h"
#include "glm5next/execution/comm_bindings.h"
#include "glm5next/weights.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
struct DeviceContext;
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::glm5next {

[[nodiscard]] ops::MoeActivationSpec glm5next_activation(const TextConfig& tc) noexcept;

// Builds the authoritative MoE topology & math contract for main MoE layers and MTP MoE.
// Shared expert sharding follows ETP so shared + routed reductions fuse into a single ETP AllReduce.
[[nodiscard]] comm::MoeTopologySpec make_glm5next_moe_topology_spec(
    const Glm5NextConfig& cfg, const MoeFfnWeights& mw, const model::RankIdentity& rank,
    const ParallelCommBindings& comm, std::int32_t max_tokens,
    const DeviceContext* device = nullptr, ops::EpWireFormat wire = ops::EpWireFormat::Bf16,
    bool replicated = false, comm::MoeRegime regime = comm::MoeRegime::Unified);

struct MoeDispatchParams {
    const model::RankIdentity& rank;
    const ParallelCommBindings& comm;
    comm::MoeBackend* backend = nullptr;
    std::size_t backend_bytes = 0;
    std::int32_t slot_tokens  = 0;
    std::uint32_t owned_begin = 0;
    std::uint32_t owned_count = UINT32_MAX;
    bool ep_input_replicated  = false;
    bool graph_capture_mode   = false;
    bool zero_source          = false;
    bool skip_etp_all_reduce  = false;
    const ops::ActivationPacket* hidden_packet = nullptr;
    Tensor* split_shared_output                = nullptr;
};

[[nodiscard]] std::size_t moe_backend_workspace_bytes(const Glm5NextConfig& cfg,
                                                      const MoeFfnWeights& mw,
                                                      const model::RankIdentity& rank,
                                                      const ParallelCommBindings& comm,
                                                      comm::MoeBackend* backend,
                                                      std::int32_t max_tokens, bool replicated,
                                                      comm::MoeRegime regime);

[[nodiscard]] std::size_t dense_ffn_workspace_bytes(const TextConfig& cfg,
                                                    const DenseMlpWeights& w, std::int32_t tokens);

[[nodiscard]] std::size_t moe_ffn_workspace_bytes(std::size_t backend_bytes);

// Pure local Dense FFN: out = down(ClampedSwiGLU(gate_up(x), swiglu_limit)).
// Caller handles TP AllReduce / SP ReduceScatter.
void run_dense_ffn(const TextConfig& cfg, const DenseMlpWeights& w, const Tensor& input,
                   Tensor& output, WorkspaceArena& ws, const ExecutionView& exec,
                   const ops::ActivationPacket* input_packet = nullptr);

// Semantically complete MoE FFN (routed + shared, including EP & ETP reductions inside MoeBackend).
// Caller MUST NOT add an extra TP/ETP AllReduce after run_moe_ffn.
void run_moe_ffn(const TextConfig& cfg, const MoeFfnWeights& mw, const MoeDispatchParams& dispatch,
                 const Tensor& input, ops::TokenValidity validity, Tensor& output,
                 WorkspaceArena& ws, const ExecutionView& exec);

} // namespace ninfer::models::glm5next
