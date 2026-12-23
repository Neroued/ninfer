#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/context/types.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "ninfer/types.h"

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
struct DeviceContext;
class ExecutionView;
class ExpertCache;
} // namespace ninfer

namespace ninfer::comm {

// Unified topology and math contract for single-GPU resident, host-offload, and distributed MoE.
// Zero hardcoded peer limits (scales uniformly from 1 GPU to 144-die supernodes).
enum class MoeRegime : std::uint8_t {
    Unified = 0,
    Decode  = 1,
    Prefill = 2,
};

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
    std::uint32_t min_tokens_per_step  = 1;
    std::uint32_t max_ep_recv_tokens   = 0; // 0 => auto (max_tokens_per_step * ep_size)
    DType activation_dtype             = DType::BF16;
    DType output_dtype                 = DType::BF16;
    QType weight_qtype                 = QType::BF16;
    QType down_weight_qtype            = QType::BF16; // Defaults to weight_qtype when left equal
    QuantLayout weight_layout          = QuantLayout::Contiguous;
    QuantLayout down_weight_layout     = QuantLayout::Contiguous;
    ops::ActivationPolicy gate_up_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy down_policy    = ops::ActivationPolicy::A16Only;
    ops::MoeActivationSpec activation{};
    ops::MoeRoutingSpec routing{};
    ops::SharedExpertSpec shared{};
    ops::MoeEpilogue epilogue          = ops::MoeEpilogue::Write;
    ops::EpWireFormat ep_wire_format   = ops::EpWireFormat::Bf16;
    CollectiveGroup* ep_group          = nullptr; // Required when ep_size > 1
    CollectiveGroup* etp_group         = nullptr; // Required when etp_size > 1
    CollectiveGroup* shared_tp_group   = nullptr; // Optional: reduces TP-sharded shared expert
    const DeviceContext* device_context = nullptr; // Optional: enables aux overlap stream & events
    ExpertCache* expert_cache          = nullptr; // Required when host_offload_enabled == true
    ops::CpuExecutionView cpu_exec{};             // Optional CPU thread pool for offload misses
    // Optional atomic busy signal wired from L4 HostTransferPacer (keeps L1 independent of L4).
    std::atomic<bool>* host_offload_busy = nullptr;
    MoeRegime regime                     = MoeRegime::Unified;
    // True iff every member of ep_group holds identical input tokens (e.g. single-replica TP x EP
    // without SP), enabling 0-AG + 1-AR fast path.
    bool ep_input_replicated             = false;
    // True when gate_up NVFP4 activation calibration may be non-unit or per-expert device-table.
    // Locks uncompressed BF16 packet transport uniformly across all EP peers regardless of whether
    // an individual call supplies a host scalar or device calibration table.
    bool calibrated_gate_up              = false;
};

// Group-consistent overflow indicator across all EP participants.
struct MoeOverflowResult {
    bool overflowed                 = false;
    std::uint32_t required_capacity = 0;

    friend bool operator==(const MoeOverflowResult&, const MoeOverflowResult&) = default;
};

struct MoeDispatchInput {
    Tensor hidden; // [hidden_size, tokens]
    // Either provide router weights (for fused/internal routing) OR precomputed topk_ids/topk_weights.
    std::optional<ops::MoeRoutingInputs> routing_weights;
    std::optional<Tensor> topk_ids;            // [top_k, tokens] I32
    std::optional<Tensor> topk_weights;        // [top_k, tokens] FP32
    std::optional<Tensor> shared_coefficients; // [tokens] FP32 (when precomputed + Scaled shared)
    std::optional<ops::SharedExpertWeights> shared_weights;
    ops::ExpertActivationCalibration calibration{};
    ops::ExpertSubset subset{};
    ops::MoeEpilogue epilogue              = ops::MoeEpilogue::Write;
    ops::MoeExecOptions exec_options{};
    std::uint32_t active_tokens            = 0;
    std::uint64_t eplb_epoch               = 0;
    // Host-offload inputs (consumed only by LocalOffloadMoeBackend).
    ExpertBankId offload_bank{};
    std::optional<ops::CpuMoeExpertsView> host_experts;
    std::span<const ExpertKey> offload_prefetch;
    // Distributed EP token ownership (owned_count == UINT32_MAX => all hidden.ne[1]; 0 => ZeroSource).
    std::uint32_t owned_begin              = 0;
    std::uint32_t owned_count              = UINT32_MAX;
    std::uint32_t slot_tokens              = 0;     // 0 => hidden.ne[1]; uniform per-rank slot across EP
    bool ep_input_replicated               = false; // True iff all ranks in ep_group hold identical input
    bool graph_capture_mode                = false; // Suppresses host-syncing overflow readbacks
    // True when the caller immediately follows EP=1, ETP>1 MoE with a ReduceScatter across the
    // same group (e.g. Sequence Parallelism), replacing AllReduce+slice with direct ReduceScatter.
    bool skip_etp_all_reduce               = false;
    // Optional pre-quantized view of hidden for the unscaled shared projection.
    const ops::ActivationPacket* hidden_packet = nullptr;
    // Request separate routed (output) and shared contributions for a fused consumer.
    // Both destinations are disjoint BF16 [H, local_tokens]. Only live columns are defined.
    // ZeroSource participates in collectives but writes neither output.
    Tensor* split_shared_output = nullptr;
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

// An additive consumer accepts either a single result or a pair of BF16 terms.
// At binding time the backend sizes the extra destination, if any, per token.
struct MoeAdditiveOutputPlan {
    std::uint32_t shared_width = 0;
};

// Unified semantic MoE execution backend consumed by all model layers (Qwen3.5/Qwen4/Inkling2/GLM).
// Implementations:
//   - LocalResidentMoeBackend  (EP=1 resident, or EP=1 & ETP>1 + AllReduce)
//   - LocalOffloadMoeBackend   (EP=1 + ExpertCache + HostTransferPacer + cpu_routed_moe)
//   - EpVarlenA2aMoeBackend    (EP>1 VarlenA2A: BF16/FP8-g128, Shared overlap, ZeroSource, 2D ETP)
//   - EpDenseAgRsMoeBackend    (EP>1 DenseAgRs: MoeTokenPacket AG/RS or replicated single-AR)
class MoeBackend {
public:
    virtual ~MoeBackend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept                         = 0;
    [[nodiscard]] virtual std::size_t workspace_bytes(const MoeTopologySpec& spec) const = 0;

    virtual void prepare(const MoeTopologySpec& spec) = 0;

    [[nodiscard]] virtual MoeAdditiveOutputPlan plan_additive_output() const noexcept { return {}; }

    virtual MoeOverflowResult dispatch_and_compute(const MoeDispatchInput& input,
                                                   const ExpertBankDeviceView& layer_experts,
                                                   Tensor output, MemorySpan workspace,
                                                   const ExecutionView& exec) = 0;

    virtual void update_eplb(const MoeEplbTable& table, const ExecutionView& exec) = 0;

    // Non-capturing post-step overflow query (useful after CUDA Graph replay).
    [[nodiscard]] virtual MoeOverflowResult
    check_last_overflow(const ExecutionView& /*exec*/) const {
        return {};
    }

    // Two-phase host-offload segmented graph state & hooks (implemented by LocalOffloadMoeBackend):
    //   Phase 1 (enqueue_route_and_stage): pure GPU route + async D2H, capturable inside LayerPreMoeGraph.
    //   Phase 2 (execute_routed_after_sync): host sync + ExpertCache paging + GPU/CPU routed MoE.
    struct OffloadStageState {
        ops::ExpertRoutes routes{};
        Tensor shared_coeff{};
        std::uint32_t local_tokens       = 0;
        std::size_t workspace_used_bytes = 0;
        bool hybrid_cpu                  = false;
    };

    virtual OffloadStageState enqueue_route_and_stage(const MoeDispatchInput& /*input*/,
                                                      MemorySpan /*workspace*/,
                                                      const ExecutionView& /*exec*/) {
        throw std::logic_error(
            "MoeBackend::enqueue_route_and_stage is only supported by host-offload backends");
    }

    virtual MoeOverflowResult execute_routed_after_sync(const MoeDispatchInput& /*input*/,
                                                        const OffloadStageState& /*stage*/,
                                                        Tensor /*output*/, MemorySpan /*workspace*/,
                                                        const ExecutionView& /*exec*/) {
        throw std::logic_error(
            "MoeBackend::execute_routed_after_sync is only supported by host-offload backends");
    }
};

class MoeBackendPlugin {
public:
    virtual ~MoeBackendPlugin() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept                                = 0;
    // Returns < 0 when this plugin is not applicable for spec.
    [[nodiscard]] virtual int priority(const MoeTopologySpec& spec) const noexcept              = 0;
    [[nodiscard]] virtual std::unique_ptr<MoeBackend> create(const MoeTopologySpec& spec) const = 0;
};

class MoeBackendRegistry {
public:
    MoeBackendRegistry();
    ~MoeBackendRegistry();

    [[nodiscard]] static MoeBackendRegistry& instance();

    void register_plugin(std::shared_ptr<MoeBackendPlugin> plugin);
    [[nodiscard]] std::shared_ptr<MoeBackendPlugin> find(std::string_view name) const;
    [[nodiscard]] std::shared_ptr<MoeBackendPlugin>
    select(const MoeTopologySpec& spec) const;
    // Resolves preferred_name (when non-empty) or highest-priority backend; throws if none/incompatible.
    [[nodiscard]] std::shared_ptr<MoeBackendPlugin>
    resolve(const MoeTopologySpec& spec, std::string_view preferred_name = {}) const;
    [[nodiscard]] std::vector<std::string> list_names() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Built-in MoE plugin factories (wired per-target in src/comm/targets/${NINFER_TARGET}/register.cpp).
[[nodiscard]] std::shared_ptr<MoeBackendPlugin> make_local_resident_moe_plugin();
[[nodiscard]] std::shared_ptr<MoeBackendPlugin> make_local_offload_moe_plugin();
[[nodiscard]] std::shared_ptr<MoeBackendPlugin>
make_ep_varlen_a2a_moe_plugin(int default_priority = 150);
[[nodiscard]] std::shared_ptr<MoeBackendPlugin>
make_ep_dense_agrs_moe_plugin(int default_priority = 100);

} // namespace ninfer::comm
