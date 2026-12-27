#pragma once

#include "deepseek_v41/config.h"
#include "deepseek_v41/execution/comm_bindings.h"
#include "deepseek_v41/weights.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/moe/types.h"

#include <climits>
#include <cstddef>
#include <cstdint>

namespace ninfer {
struct DeviceContext;
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::deepseek_v41 {

[[nodiscard]] ops::MoeActivationSpec deepseek_v41_activation(const TextConfig& tc) noexcept;

[[nodiscard]] comm::MoeTopologySpec
make_deepseek_v41_moe_topology_spec(const DeepSeekV41Config& cfg, const MoeFfnWeights& mw,
                                    std::uint32_t num_experts, std::uint32_t top_k,
                                    const model::RankIdentity& rank,
                                    const ParallelCommBindings& comm, std::int32_t max_tokens,
                                    const DeviceContext* device, ops::EpWireFormat wire,
                                    bool replicated, comm::MoeRegime regime);

[[nodiscard]] std::size_t
moe_backend_workspace_bytes(const DeepSeekV41Config& cfg, const MoeFfnWeights& mw,
                            std::uint32_t num_experts, std::uint32_t top_k,
                            const model::RankIdentity& rank, const ParallelCommBindings& comm,
                            comm::MoeBackend* backend, std::int32_t max_tokens, bool replicated,
                            comm::MoeRegime regime = comm::MoeRegime::Unified);

struct MoeDispatchParams {
    model::RankIdentity rank{};
    ParallelCommBindings comm{};
    comm::MoeBackend* backend                   = nullptr;
    std::size_t backend_bytes                   = 0;
    std::uint32_t num_experts                   = 0;
    std::uint32_t top_k                         = 0;
    std::uint32_t owned_begin                   = 0;
    std::uint32_t owned_count                   = UINT32_MAX;
    std::int32_t slot_tokens                    = 0;
    bool ep_input_replicated                    = false;
    bool graph_capture_mode                     = false;
    bool zero_source                            = false;
    bool skip_etp_all_reduce                    = false;
    const ops::ActivationPacket* hidden_packet  = nullptr;
    Tensor* split_shared_output                 = nullptr;
    Tensor image_token_mask{}; // Optional Device U8 [T] for main 40L bias_vl (always empty on DSpark/Decode)
};

void run_moe_ffn(const DeepSeekV41Config& cfg, const MoeFfnWeights& mw,
                 const MoeDispatchParams& dispatch, const Tensor& input,
                 ops::TokenValidity validity, Tensor& output, WorkspaceArena& ws,
                 const ExecutionView& exec);

} // namespace ninfer::models::deepseek_v41
