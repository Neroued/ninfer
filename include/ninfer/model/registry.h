#pragma once

#include "ninfer/core/memory_planner.h"
#include "ninfer/eplb/types.h"
#include "ninfer/model/audio_synthesizer.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/model/pd_transfer.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/topology.h"
#include "ninfer/types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
class ArenaBacking;
namespace json { class Val; }
} // namespace ninfer

namespace ninfer::model {

enum class KvQuantKind : std::uint8_t {
    Bf16     = 0,
    Int8G64  = 1,
    Fp8G128  = 2,
    Nvfp4G16 = 3,
    K8V4     = 4,
};

enum class SpeculativeKind : std::uint8_t {
    None   = 0,
    Mtp    = 1,
    DFlash = 2,
    DSpark = 3,
};

enum class NgramPlacement : std::uint8_t { Auto = 0, Device = 1, Host = 2, Disk = 3 };
enum class ProposalHeadMode : std::uint8_t { Dedicated = 0, Main = 1 };

[[nodiscard]] KvQuantKind parse_kv_quant_kind(std::string_view s);
[[nodiscard]] SpeculativeKind parse_speculative_kind(std::string_view s);
[[nodiscard]] std::string_view kv_quant_kind_name(KvQuantKind kind) noexcept;
[[nodiscard]] std::string_view speculative_kind_name(SpeculativeKind kind) noexcept;

[[nodiscard]] NgramPlacement parse_ngram_placement(std::string_view text);
[[nodiscard]] std::string_view ngram_placement_name(NgramPlacement placement) noexcept;
[[nodiscard]] ProposalHeadMode parse_proposal_head_mode(std::string_view text);
[[nodiscard]] std::string_view proposal_head_mode_name(ProposalHeadMode mode) noexcept;

[[nodiscard]] eplb::EplbMode parse_eplb_mode(std::string_view text);
[[nodiscard]] eplb::EplbPoolMode parse_eplb_pool(std::string_view text);
[[nodiscard]] std::string_view eplb_mode_name(eplb::EplbMode mode);
[[nodiscard]] std::string_view eplb_pool_name(eplb::EplbPoolMode pool);

// Model-agnostic load configuration passed from thin runtime assembly into L2 ModelRegistry.
struct ModelLoadOptions {
    std::string artifact_path;
    std::string ngram_artifact_path;
    std::string model_id;
    std::int32_t device_id             = 0;
    ParallelConfig parallel{};
    RankId rank                        = 0;
    KvQuantKind kv_quant                        = KvQuantKind::Fp8G128;
    std::optional<KvQuantKind> index_cache_quant{}; // nullopt = model default
    DType linear_state_dtype                    = DType::FP32;
    // 0 = auto: min(model.max_position_embeddings, single-sequence physical context capacity).
    std::uint32_t max_context_tokens   = 0;
    std::uint32_t max_batch_size       = 64;
    std::uint32_t max_prefill_tokens   = 1024;
    SpeculativeKind speculative        = SpeculativeKind::None;
    std::uint32_t draft_tokens         = 0;
    ProposalHeadMode proposal_head     = ProposalHeadMode::Dedicated;
    NgramPlacement ngram_placement         = NgramPlacement::Auto;
    bool enable_vision                 = true;
    bool enable_graph                  = true;
    bool enable_warmup                 = true;
    bool enable_prefix_cache           = true;
    bool enable_decode_overlap         = true;
    MemoryPolicyConfig memory{};
    std::atomic<bool>* host_offload_busy = nullptr;
    std::string comm_backend           = "auto";
    std::string moe_backend            = "auto";
    std::string moe_decode_backend     = "inherit";
    std::string moe_prefill_backend    = "inherit";
    std::string ep_wire_format         = "bf16";
    eplb::EplbConfig eplb{};
    ServingRole serving_role          = ServingRole::Unified;
    PdHandoffMode pd_handoff_mode     = PdHandoffMode::FullState;
    PdTransferConfig pd_transfer{};
    // Optional rendezvous callback (group_id, group_size, local_rank, local_endpoint, timeout_ms)
    // returning ordered peer endpoints [0..group_size-1]. Required when world_size > 1.
    using EndpointExchangeFn = std::function<std::vector<std::vector<std::byte>>(
        std::uint32_t, std::uint32_t, std::uint32_t, std::span<const std::byte>, int)>;
    EndpointExchangeFn endpoint_exchange{};
};

struct ModelTextResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::vector<TokenId> eos_token_ids;
};

// Pure-L2 runtime descriptor published by an initialized ModelInstance for upper-layer assembly.
struct ModelRuntimeDescriptor {
    std::string architecture;
    std::string frontend_family; // e.g. "qwen", "generic"
    std::string model_id;
    ModelSpec model_spec;
    PdEndpointLayout pd_layout{};
    ExecutionTopology topology;
    RankId rank                         = 0;
    std::size_t weight_arena_bytes      = 0;
    std::size_t workspace_arena_bytes   = 0;
    std::size_t remote_snapshot_budget = 0;
    std::size_t vision_output_bytes     = 0;
    std::size_t context_device_bytes    = 0;
    std::size_t context_host_bytes      = 0;
    bool shared_physical_memory         = false;
    std::uint32_t max_active_seqs                 = 64;
    std::uint32_t max_prefill_tokens              = 1024;
    std::uint32_t effective_max_context_tokens    = 0;
    // Honest Unified Pool capacity views (L3 shares the context arena dynamically between KV and State).
    std::uint32_t kv_capacity_tokens_peak         = 0;
    std::uint32_t kv_capacity_tokens_at_max_batch = 0;
    std::uint32_t max_state_slots_peak            = 0;
    std::size_t state_slab_bytes                  = 0;
    MemoryBudgetReport memory_report{};
    bool owns_lm_head                   = true;
    std::uint32_t local_mask_word_begin = 0;
    std::uint32_t local_mask_word_count = 0;
    bool graph_enabled                  = false;
    bool speculative_enabled            = false;
    std::uint32_t draft_tokens          = 0;
    bool enable_prefix_cache            = true;
    bool enable_decode_overlap          = false;
    std::string kv_quant_name           = "fp8";
    std::string index_cache_quant_name  = "none";
    std::string linear_state_dtype_name = "fp32";
    std::string ngram_placement_name      = "none";
    std::string ngram_format_name         = "none";
    std::string ngram_artifact_path{};
    std::size_t ngram_table_bytes         = 0;
    std::string speculative_mode_name   = "none";
    std::string proposal_head_name      = "none";
    bool eplb_enabled                   = false;
    std::uint32_t eplb_extra_slots      = 0;
    bool offload_moe_enabled            = false;
    bool vision_enabled                 = false;
    bool audio_output_enabled           = false;
    std::vector<std::string> audio_voices{};
    std::string default_audio_voice{};
    TokenId tts_bos_token_id            = -1;
    TokenId tts_eos_token_id            = -1;
    std::string device_name{};
    std::string compute_capability{};
    ModelTextResources text_resources;

    // All pipeline stages publish the agreed placement, including ranks without a local table.
    void bind_ngram(std::uint32_t history_tokens, NgramPlacement placement,
                    std::string format_name = {}, std::string artifact_path = {},
                    std::size_t table_bytes = 0) {
        model_spec.ngram_history_tokens = history_tokens;
        if (history_tokens == 0U) {
            ngram_placement_name = "none";
            ngram_format_name    = "none";
            ngram_artifact_path.clear();
            ngram_table_bytes = 0;
        } else {
            ngram_placement_name = model::ngram_placement_name(placement);
            ngram_format_name    = format_name.empty() ? "unknown" : std::move(format_name);
            ngram_artifact_path  = std::move(artifact_path);
            ngram_table_bytes    = table_bytes;
        }
    }
};

struct ModelWarmupOptions {
    bool enabled       = true;
    bool prefill       = true;
    bool decode_graphs = true;
    bool vision        = true;
    bool speculative   = true;
};

struct ModelWarmupReport {
    double total_ms                              = 0.0;
    double prefill_ms                            = 0.0;
    double decode_graph_ms                       = 0.0;
    double vision_ms                             = 0.0;
    std::uint32_t graphs_captured                = 0;
    std::int64_t warmup_driver_growth_bytes      = 0;
    std::size_t device_budget_overage_bytes      = 0;
    std::size_t device_headroom_shortfall_bytes  = 0;
    std::size_t host_headroom_shortfall_bytes    = 0;
};

// Pure-L2 model instance abstraction hiding model-specific implementation from L4/L5/apps.
class ModelInstance {
public:
    virtual ~ModelInstance() = default;

    [[nodiscard]] virtual ExecutionBackend& execution_backend() noexcept             = 0;
    [[nodiscard]] virtual const ExecutionBackend& execution_backend() const noexcept = 0;
    [[nodiscard]] virtual const ModelRuntimeDescriptor& descriptor() const noexcept  = 0;

    [[nodiscard]] virtual MultimodalPreprocessor* multimodal_preprocessor() noexcept {
        return nullptr;
    }
    [[nodiscard]] virtual AudioSynthesizer* audio_synthesizer() noexcept { return nullptr; }
    [[nodiscard]] virtual ArenaBacking* device_arena() noexcept { return nullptr; }
    [[nodiscard]] virtual ArenaBacking* host_arena() noexcept { return nullptr; }

    // Model-agnostic startup warmup (Prefill + Decode/Spec Graphs + Vision) with zero state residue.
    // Must be called in lockstep across all ranks after load_model_instance() and before serving.
    [[nodiscard]] virtual ModelWarmupReport warmup(const ModelWarmupOptions& opts = {}) {
        (void)opts;
        return {};
    }

    [[nodiscard]] virtual eplb::EplbRuntimeStats eplb_stats() const noexcept { return {}; }
    [[nodiscard]] virtual std::uint64_t graph_body_hits() const noexcept { return 0; }
    [[nodiscard]] virtual std::uint64_t graph_body_misses() const noexcept { return 0; }
};

// Borrowed names have static lifetime. Model type precedes architectures in declaration order.
struct ArtifactMatcher {
    std::span<const std::string_view> model_types;
    std::span<const std::string_view> architectures;
    [[nodiscard]] std::optional<std::size_t> match_priority(json::Val config) const;
};

class ModelFactory {
public:
    virtual ~ModelFactory() = default;

    [[nodiscard]] virtual std::string_view architecture() const noexcept = 0;
    [[nodiscard]] virtual ArtifactMatcher artifact_matcher() const noexcept = 0;

    // Populates default balanced PP stage_layers or model-specific parallel constraints.
    virtual void normalize_parallel_config(const std::string& artifact_path,
                                           ParallelConfig& parallel) const = 0;

    [[nodiscard]] virtual std::unique_ptr<ModelInstance>
    create(const ModelLoadOptions& options) const = 0;
};

// Global registry mapping .ninfer architecture names (e.g. "qwen3_5") to L2 ModelFactory instances.
class ModelRegistry {
public:
    static ModelRegistry& instance();

    void register_factory(std::unique_ptr<ModelFactory> factory);
    [[nodiscard]] const ModelFactory* find(std::string_view architecture) const noexcept;
    [[nodiscard]] const ModelFactory* find_artifact(json::Val text_config) const;
    [[nodiscard]] std::vector<std::string> registered_architectures() const;

private:
    ModelRegistry() = default;
};

} // namespace ninfer::model
