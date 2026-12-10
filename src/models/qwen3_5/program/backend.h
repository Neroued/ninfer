#pragma once

#include "models/common/qwen/vision/preprocessor.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/context_schema.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/engine/config.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/protocol/types.h"
#include "ninfer/text/grammar.h"
#include "ninfer/text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace ninfer::models::qwen3_5 {

enum class SpeculativeMode : std::uint8_t {
    None   = 0,
    Mtp    = 1,
    DFlash = 2,
};

struct Qwen35BackendConfig {
    std::string artifact_path;
    std::string model_id               = "qwen3_5";
    std::int32_t device_id             = 0;
    model::ParallelConfig parallel{};
    model::RankId rank                 = 0;
    KvQuantMode kv_quant               = KvQuantMode::Int8G64;
    DType gdn_state_dtype              = DType::FP32;
    std::uint32_t max_context_tokens   = 131072;
    std::uint32_t max_batch_size       = 16;
    std::uint32_t max_prefill_tokens   = 1024;
    std::uint32_t kv_capacity_tokens   = 0; // 0 = auto fill remaining Zone 3 VRAM
    SpeculativeMode speculative        = SpeculativeMode::None;
    std::uint32_t draft_tokens         = 0; // 0..3 for MTP, 0..7 for DFlash
    bool use_indexed_proposal          = true;
    bool enable_vision                 = true;
    bool enable_graph                  = true;
    bool enable_prefix_cache           = true;
    bool enable_decode_overlap         = true;
    std::size_t expert_cache_bytes     = 0; // >0 enables local_offload MoE with ExpertCache
    std::size_t max_zone3_device_bytes = 0; // Optional explicit Zone 3 byte cap
    comm::CommSelectionPolicy comm_policy = comm::CommSelectionPolicy::auto_select();
    std::string moe_backend_name       = "auto";
    ops::EpWireFormat ep_wire_format   = ops::EpWireFormat::Bf16;
    distributed::BootstrapClient* bootstrap = nullptr; // Required when world_size > 1
};

// Complete single-rank Qwen3.5 execution backend implementing model::ExecutionBackend
// (via GpuExecutionBackend + Qwen35StepExecutor). 100% platform-agnostic C++20.

// Populates balanced stage_layers when pp_size > 1 and stage_layers is empty.
void normalize_qwen35_parallel_config(const std::string& artifact_path,
                                      model::ParallelConfig& parallel);

class Qwen35Backend final : public model::ExecutionBackend {
public:
    explicit Qwen35Backend(const Qwen35BackendConfig& config);
    ~Qwen35Backend() override;

    Qwen35Backend(const Qwen35Backend&)            = delete;
    Qwen35Backend& operator=(const Qwen35Backend&) = delete;

    // model::ExecutionBackend interface:
    void submit_envelope(const model::CollectiveEnvelope& envelope) override;
    [[nodiscard]] std::vector<model::DecisionNeeded> poll_decisions(std::uint64_t now_ns) override;
    void submit_decisions(const model::DecisionBatch& batch) override;
    [[nodiscard]] std::vector<model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override;
    void on_refit_weights(std::uint64_t new_weight_epoch) override;
    void on_eplb_update(std::uint64_t new_eplb_epoch,
                        std::span<const std::vector<std::uint32_t>> expert_to_ranks) override;
    void on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) override;

    // Accessors for ninfer-serve wiring:
    [[nodiscard]] const Qwen35Config& model_config() const noexcept;
    [[nodiscard]] const model::ExecutionTopology& topology() const noexcept;
    [[nodiscard]] const engine::EngineConfig& engine_config() const noexcept;
    [[nodiscard]] std::shared_ptr<const text::Tokenizer> tokenizer() const noexcept;
    struct FrontendBootstrapData {
        std::string tokenizer_json;
        std::string tokenizer_config_json;
        std::string chat_template_jinja;
        std::vector<TokenId> eos_token_ids{};
    };
    [[nodiscard]] FrontendBootstrapData frontend_bootstrap_data() const;
    [[nodiscard]] std::unique_ptr<frontend::TextFrontend> make_text_frontend() const;
    [[nodiscard]] std::unique_ptr<text::GrammarCompiler> make_grammar_compiler() const;

    // Pure-CPU multimodal preprocessing hook invoked on ServingRuntime's frontend_pool.
    [[nodiscard]] std::function<void(const protocol::CanonicalRequest&, frontend::PreparedPrompt&,
                                     engine::RequestSpec&)>
    make_multimodal_hook();

    // Diagnostics:
    [[nodiscard]] std::size_t weight_arena_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_arena_bytes() const noexcept;
    [[nodiscard]] std::size_t zone3_device_bytes() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity_tokens() const noexcept;
    [[nodiscard]] bool owns_lm_head() const noexcept;
    [[nodiscard]] bool graph_enabled() const noexcept;
    [[nodiscard]] std::uint64_t graph_body_hits() const noexcept;
    [[nodiscard]] std::uint64_t graph_body_misses() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen3_5
