#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/context/types.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::comm {

enum class MoeActivation : std::uint8_t {
    SwiGlu,
    GeGlu,
    Relu2,
};

enum class MoeRoutingPolicy : std::uint8_t {
    TopKSoftmax,
    TopKSigmoid,
    GroupLimitedTopK,
};

// Topology and execution contract for unified single-GPU and distributed MoE backends.
// Zero hardcoded peer limits (scales uniformly from 1 GPU to 144-die supernodes).
struct MoeTopologySpec {
    std::uint32_t num_global_experts   = 0;
    std::uint32_t top_k                = 1;
    std::uint32_t hidden_size          = 0;
    std::uint32_t intermediate_size    = 0;
    std::uint32_t ep_rank              = 0;
    std::uint32_t ep_size              = 1;
    std::uint32_t etp_rank             = 0;
    std::uint32_t etp_size             = 1;
    bool host_offload_enabled          = false;
    std::uint32_t max_tokens_per_step  = 0;
    DType activation_dtype             = DType::BF16;
    QType weight_qtype                 = QType::BF16;
    QuantLayout weight_layout          = QuantLayout::Contiguous;
    MoeActivation activation           = MoeActivation::SwiGlu;
    MoeRoutingPolicy routing_policy    = MoeRoutingPolicy::TopKSoftmax;
    CollectiveGroup* ep_group          = nullptr; // Required when ep_size > 1
    CollectiveGroup* etp_group         = nullptr; // Required when etp_size > 1
};

// Group-consistent overflow indicator across all EP participants.
struct MoeOverflowResult {
    bool overflowed                 = false;
    std::uint32_t required_capacity = 0;

    friend bool operator==(const MoeOverflowResult&, const MoeOverflowResult&) = default;
};

struct MoeDispatchInput {
    Tensor hidden; // [tokens, hidden_size]
    std::optional<Tensor> router_logits;
    std::optional<Tensor> topk_ids;     // [tokens, top_k] I32
    std::optional<Tensor> topk_weights; // [tokens, top_k] FP32 or BF16
    std::uint32_t active_tokens            = 0;
    const std::uint32_t* active_tokens_dev = nullptr; // Optional device scalar for Graph replay
    std::uint64_t eplb_epoch               = 0;
};

// Dynamic EPLB placement update table (no fixed peer/expert upper bound).
struct MoeEplbTable {
    std::uint64_t eplb_epoch                 = 0;
    std::uint32_t num_global_experts         = 0;
    std::uint32_t num_local_physical_experts = 0;
    // Per logical expert: ordered list of owning EP ranks (supports hot-expert replication).
    std::vector<std::vector<std::uint32_t>> logical_to_ep_ranks;
    // Per local physical expert slot: corresponding logical expert id.
    std::vector<std::uint32_t> physical_to_logical;
    context::RetirementFence retirement_fence{};
};

// Unified semantic MoE execution backend consumed by all model layers (Qwen3.5/Qwen4/Inkling2/GLM).
// Implementations:
//   - LocalResidentMoeBackend  (EP=1 resident, or EP=1 & ETP>1 + AllReduce)
//   - LocalOffloadMoeBackend   (EP=1 + ExpertCache + HostTransferPacer)
//   - DistributedEpMoeBackend  (EP>1 VarlenA2A / PackedFp8AgRs / two-level supernode A2A+GEMM)
class MoeBackend {
public:
    virtual ~MoeBackend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept                   = 0;
    [[nodiscard]] virtual bool supports_graph_capture() const noexcept             = 0;
    [[nodiscard]] virtual std::size_t workspace_bytes(const MoeTopologySpec& spec) const = 0;

    virtual void prepare(const MoeTopologySpec& spec) = 0;

    virtual MoeOverflowResult dispatch_and_compute(const MoeDispatchInput& input,
                                                   const ExpertBankDeviceView& layer_experts,
                                                   Tensor output, MemorySpan workspace,
                                                   const ExecutionView& exec) = 0;

    virtual void update_eplb(const MoeEplbTable& table, const ExecutionView& exec) = 0;
};

class MoeBackendPlugin {
public:
    virtual ~MoeBackendPlugin() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept                   = 0;
    [[nodiscard]] virtual int priority(const MoeTopologySpec& spec) const noexcept = 0;
    [[nodiscard]] virtual bool supports(const MoeTopologySpec& spec) const noexcept = 0;
    [[nodiscard]] virtual std::unique_ptr<MoeBackend> create(const MoeTopologySpec& spec) const = 0;
};

class MoeBackendRegistry {
public:
    MoeBackendRegistry();
    ~MoeBackendRegistry();

    [[nodiscard]] static MoeBackendRegistry& instance();

    void register_plugin(std::shared_ptr<MoeBackendPlugin> plugin);
    [[nodiscard]] std::shared_ptr<MoeBackendPlugin> find(std::string_view name) const;
    [[nodiscard]] std::shared_ptr<MoeBackendPlugin> select(const MoeTopologySpec& spec) const;
    [[nodiscard]] std::vector<std::string> list_names() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::comm
