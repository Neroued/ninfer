#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class TaskPool;
} // namespace ninfer

namespace ninfer::ops {

// Non-owning CPU execution handle for host-resident / offloaded MoE experts.
// When pool == nullptr or workers <= 1, execution runs synchronously on the calling thread.
struct CpuExecutionView {
    TaskPool* pool        = nullptr;
    std::uint32_t workers = 1;
};

// Gated FFN activation family. All MoE experts pack gate_up as [2 * I, H]
// with gate rows [0, I) followed by up rows [I, 2 * I), and down as [H, I].
enum class MoeActivationKind : std::uint8_t {
    SwiGlu           = 0, // SiLU(gate) * up
    ClampedSwiGlu    = 1, // SiLU(min(gate, L)) * clamp(up, -L, L)
    SoftcappedSwiGlu = 2, // gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)
    GeGlu            = 3, // GeLU_tanh(gate) * up
    Relu2            = 4, // max(0, gate)^2 * up
};

struct MoeActivationSpec {
    MoeActivationKind kind = MoeActivationKind::SwiGlu;
    float clamp_limit      = 0.0F; // Required finite > 0 when kind == ClampedSwiGlu
    float gate_softcap     = 0.0F; // Required finite > 0 when kind == SoftcappedSwiGlu
    float up_softcap       = 0.0F; // Required finite > 0 when kind == SoftcappedSwiGlu

    friend bool operator==(const MoeActivationSpec&, const MoeActivationSpec&) = default;
};

// Router scoring and top-k selection policies.
enum class MoeRoutingKind : std::uint8_t {
    TopKSoftmax      = 0, // Select top-k logits; softmax over top-k (renormalize=true) or all E; optional sigmoid shared gate
    TopKSigmoid      = 1, // Select by sigmoid(logit) + correction_bias[e]; weight = scaling_factor * sigmoid(logit) / (sum + eps)
    GroupLimitedTopK = 2, // Partition E into num_groups; pick top_k_groups by top-2 score sum, then top_k within selected groups
    TopKSqrtSoftplus = 3, // Select by sqrt(softplus(logit / gate_temperature)) + bias[e]; weight = scaling_factor * score / (sum + eps)
};

struct MoeRoutingSpec {
    std::int32_t hidden         = 0;
    std::int32_t experts        = 0;
    std::int32_t top_k          = 0;
    MoeRoutingKind kind         = MoeRoutingKind::TopKSoftmax;
    bool has_shared_gate        = false; // TopKSoftmax: control has [E + 1, H] and writes sigmoid(l[E])
    bool renormalize            = true;  // TopKSoftmax: normalize over selected top_k logits
    float scaling_factor        = 1.0F;  // TopKSigmoid / GroupLimitedTopK weight multiplier
    float normalization_epsilon = 1e-20F;
    std::int32_t num_groups     = 1;     // GroupLimitedTopK: E % num_groups == 0
    std::int32_t top_k_groups   = 1;     // GroupLimitedTopK: 1 <= top_k_groups <= num_groups
    float gate_temperature      = 1.0F;  // TopKSqrtSoftplus: positive finite logit divisor

    friend bool operator==(const MoeRoutingSpec&, const MoeRoutingSpec&) = default;
};

// Geometry, quantization, and activation contract for an expert FFN (routed or shared).
struct MoeFfnSpec {
    std::int32_t hidden             = 0;
    std::int32_t intermediate       = 0;
    QType gate_up_qtype             = QType::BF16;
    QType down_qtype                = QType::BF16;
    QuantLayout gate_up_layout      = QuantLayout::Contiguous;
    QuantLayout down_layout         = QuantLayout::Contiguous;
    ActivationPolicy gate_up_policy = ActivationPolicy::A16Only;
    ActivationPolicy down_policy    = ActivationPolicy::A16Only;
    MoeActivationSpec activation{};

    friend bool operator==(const MoeFfnSpec&, const MoeFfnSpec&) = default;
};

struct RoutedMoeSpec {
    MoeFfnSpec ffn;
    std::int32_t experts = 0;
    std::int32_t top_k   = 0;

    friend bool operator==(const RoutedMoeSpec&, const RoutedMoeSpec&) = default;
};

enum class SharedExpertKind : std::uint8_t {
    None     = 0,
    Unscaled = 1, // Adds F_shared(x) directly
    Scaled   = 2, // Adds coefficients[t] * F_shared(x[:, t])
};

struct SharedExpertSpec {
    SharedExpertKind kind = SharedExpertKind::None;
    MoeFfnSpec ffn{};

    friend bool operator==(const SharedExpertSpec&, const SharedExpertSpec&) = default;
};

struct FusedMoeSpec {
    MoeRoutingSpec routing;
    RoutedMoeSpec routed;
    SharedExpertSpec shared{};

    friend bool operator==(const FusedMoeSpec&, const FusedMoeSpec&) = default;
};

// Activation quantization divisors for NVFP4/NVFP4_MUL experts.
// Each pointer may be null (defaults to 1.0f / A16), a single global scalar (count == 1),
// or a device/host array indexed by logical expert ID (count == experts).
struct ExpertActivationCalibration {
    const float* gate_up_scales = nullptr;
    const float* down_scales    = nullptr;
    std::uint32_t gate_up_count = 0;
    std::uint32_t down_count    = 0;
    float gate_up_scalar        = 0.0F; // Optional host scalar convenience when gate_up_scales == nullptr
    float down_scalar           = 0.0F; // Optional host scalar convenience when down_scales == nullptr
};

struct MoeExpertsView {
    ExpertBankDeviceView bank;
    ExpertActivationCalibration calibration{};
};

struct CpuMoeExpertsView {
    WeightBankView gate_up;
    WeightBankView down;
};

struct SharedExpertWeights {
    Weight gate_up; // [2 * I_s, H]
    Weight down;    // [H, I_s]
};

struct SharedExpertTerm {
    SharedExpertKind kind = SharedExpertKind::None;
    SharedExpertWeights weights{};
    Tensor coefficients; // Required Device FP32 [T] when kind == SharedExpertKind::Scaled
    ActivationPolicy gate_up_policy = ActivationPolicy::A16Only;
    ActivationPolicy down_policy    = ActivationPolicy::A16Only;
};

struct ExpertRoutes {
    Tensor ids;          // Contiguous I32 [K, T]; -1 means inactive/ignored; nonnegative IDs distinct per token
    Tensor coefficients; // Contiguous FP32 [K, T]; consumed directly without renormalization
};

// Expert subset filter supporting resident single-GPU, host offload (MaskOnes/MaskZeros),
// EP disjoint sharding (MaskOnes), and EPLB token-dependent replica selection (ReplicaGated).
enum class ExpertSubsetKind : std::uint8_t {
    All          = 0,
    None         = 1,
    MaskOnes     = 2, // Execute logical expert e iff mask[e] != 0
    MaskZeros    = 3, // Execute logical expert e iff mask[e] == 0
    ReplicaGated = 4, // U32 [E] packed by eplb::pack_replica_meta (0xff = absent replica index)
};

struct ExpertSubset {
    ExpertSubsetKind kind = ExpertSubsetKind::All;
    Tensor mask; // I32/U32 [E] for MaskOnes/MaskZeros, U32 [E] for ReplicaGated.
    // Device scalar (host for CPU). Null means zero tokens. A zero wake threshold always
    // enables every replica, otherwise only the primary is active below the threshold.
    const std::uint32_t* global_active_tokens_dev = nullptr;
    // Chunked AllGather packs one block per source. Restore rank-major global indices
    // by skipping token_block_gap columns after every token_block_size columns.
    std::uint32_t token_block_size = 0;
    std::uint32_t token_block_gap  = 0;
};

// Logical routes before subset filtering. EP observes once at the source before dispatch.
// When bank_dev != nullptr, writes target base + ((*bank_dev & 1u) * bank_stride) for zero-stall
// ping-pong double buffering across CUDA Graph replays.
struct MoeHitCounter {
    std::uint32_t* base                = nullptr;
    const std::uint32_t* bank_dev      = nullptr;
    std::uint32_t bank_stride          = 0;
    // Optional per-layer valid-token counter (device U32[2] ping-pong by bank_dev & 1).
    std::uint32_t* valid_token_count   = nullptr;
    // First valid local routes, padded with -1 (device I32[coact_sample_tokens * top_k]).
    std::int32_t* coact_sample_dev     = nullptr;
    std::uint32_t coact_sample_tokens  = 0;
};

enum class MoeEpilogue : std::uint8_t {
    Write       = 0, // out = contribution
    AddResidual = 1, // out = residual + contribution (reads aux_residual if non-null, else out)
};

// Unified execution options shared across routing, routed_moe, and fused_moe.
struct MoeExecOptions {
    // Unified token validity (per-row valid_columns and/or device-side active_limit + active_offset).
    // Inactive tokens publish route ids = -1, weights = 0, shared_coeff = 0, skip EPLB hits,
    // and write exact 0 (Write) or preserve residual (AddResidual).
    TokenValidity validity{};
    // Global token base offset for ReplicaGated hashing (ensures cross-rank / chunked-batch consistency).
    std::uint32_t global_token_offset      = 0;
    // Optional out-of-place residual input for MoeEpilogue::AddResidual (Class III fusion).
    const Tensor* aux_residual             = nullptr;
    // Optional online EPLB logical expert hit counter.
    MoeHitCounter hit_counter{};
    // Pure L2 read-ahead hint (zero semantic effect).
    const void* read_ahead                 = nullptr;
    std::size_t read_ahead_bytes           = 0;
};

} // namespace ninfer::ops
