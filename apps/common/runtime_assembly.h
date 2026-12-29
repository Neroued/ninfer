#pragma once

#include "ninfer/core/device.h"
#include "ninfer/obs/types.h"
#include "ninfer/engine/config.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/model/registry.h"
#include "ninfer/distributed/execution_driver.h"
#include "ninfer/serve/server.h"
#include "ninfer/text/grammar.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace ninfer::runtime {

inline constexpr char kEplbHelp[] =
    "\nExpert parallel load balancing (EP > 1)\n"
    "  --eplb <off|auto|on>                     Default off, incompatible with --expert-cache\n"
    "  --eplb-pool <auto|unified|prefill|decode> Default follows serving role\n"
    "  --eplb-extra-slots <auto|N>              Extra expert slots per rank and layer\n"
    "  --eplb-window <N> --eplb-fast-window <N> Observation windows in steps (128 and 64)\n"
    "  --eplb-window-tokens <N>                 Routed token budget (65536, 0 for steps only)\n"
    "  --eplb-step-chunk <auto|SZ>              Transfer bytes per step (0/auto for automatic)\n"
    "  --eplb-max-moves <N>                     Transfer slot budget per layer (0 for automatic)\n"
    "  --eplb-roi <factor>                      Migration ROI multiplier (0 for automatic)\n"
    "  --eplb-calib-cache <dir>                 Calibration cache directory\n"
    "  --eplb-no-calib                          Use supplied cache only, observe on miss\n";

// Idempotently registers all compiled-in L2 model factories into model::ModelRegistry.
void register_builtin_models();

// Inspects .ninfer artifact metadata and returns canonical architecture key (e.g. "qwen3_5").
[[nodiscard]] std::string detect_artifact_architecture(const std::string& artifact_path);

// Returns total byte size across all parts of a .ninfer artifact (0 if file does not exist).
[[nodiscard]] std::size_t artifact_total_bytes(const std::string& artifact_path);

// Normalizes parallel configuration (e.g. default balanced PP stage_layers) via ModelRegistry.
void normalize_model_parallel_config(const std::string& artifact_path,
                                     model::ParallelConfig& parallel);

// Resolve the single-device ordinal for both the topology and model loader.
[[nodiscard]] model::ExecutionTopology
resolve_launch_topology(distributed::DistributedDriverConfig& driver, bool cli_device,
                        bool ranks_per_node_explicit = false);

// Dispatches .ninfer artifact to the registered L2 ModelFactory and returns a ModelInstance.
[[nodiscard]] std::unique_ptr<model::ModelInstance>
load_model_instance(const model::ModelLoadOptions& options);

struct EngineRuntimeOverrides {
    ServingRole initial_role               = ServingRole::Unified;
    engine::BatchShapePolicy batch_shape   = engine::BatchShapePolicy::GraphBucketFirst;
    std::uint32_t min_pp_chunk_tokens      = 512;
    bool spec_adaptive                     = true;
    double spec_min_accept_to_expand       = 0.45;
    double spec_max_accept_to_shrink       = 0.20;
    std::optional<engine::BudgetPolicy> budget_policy{};
    std::optional<std::uint32_t> itl_prefill_chunk_cap{};
    std::optional<std::uint32_t> prefill_decode_credit_tokens{};
    std::optional<std::uint32_t> max_prefill_decode_credit_steps{};
};

// Translates pure-L2 ModelRuntimeDescriptor into L4 engine::EngineConfig.
[[nodiscard]] engine::EngineConfig
build_engine_config(model::ModelInstance& instance,
                    const EngineRuntimeOverrides& overrides = {});

struct FrontendRuntimeOptions {
    std::string default_chat_template_kwargs_json{};
    protocol::ToolStrictLevel tool_strict_level = protocol::ToolStrictLevel::Auto;
    std::size_t grammar_cache_bytes             = std::size_t{256} << 20;
    std::uint32_t grammar_compiler_threads      = 0; // Auto-select from hardware concurrency.
};

// Share a single tokenizer and its control-token visibility between text and grammar.
[[nodiscard]] frontend::TextFrontendConfig
build_frontend_config(const model::ModelRuntimeDescriptor& desc, const frontend::FrontendFactory& factory,
                      std::string_view model_id_override, const FrontendRuntimeOptions& opts);

[[nodiscard]] std::unique_ptr<text::GrammarCompiler>
build_grammar_compiler(const frontend::TextFrontendConfig& cfg,
                       const FrontendRuntimeOptions& opts = {});

// Populates ServingConfig::frontend_bootstrap from ModelRuntimeDescriptor::text_resources.
void populate_serving_frontend_bootstrap(const model::ModelRuntimeDescriptor& desc,
                                         serve::ServingConfig& cfg);

// Adapts pure-L2 ModelInstance::multimodal_preprocessor() to ServingConfig::multimodal_hook.
[[nodiscard]] std::function<void(const protocol::CanonicalRequest&, frontend::PreparedPrompt&,
                                 engine::RequestSpec&)>
build_multimodal_hook(model::ModelInstance& instance);

[[nodiscard]] obs::RankInventory rank_hardware(const DeviceFabricInfo& fabric,
                                               const DeviceEnvironmentInfo& env);
[[nodiscard]] obs::RankInventory
build_rank_inventory(model::RankId rank, const model::ExecutionTopology& topology,
                     const DeviceFabricInfo& fabric, const DeviceEnvironmentInfo& env,
                     const model::ModelRuntimeDescriptor& desc, std::string_view comm_backend,
                     double model_load_ms, const model::ModelWarmupReport& warmup);

// Unified serving configuration (single source of truth for TOML + CLI + --dry-run).
struct ServeLaunchConfig {
    bool pd_explicitly_disabled = false;
    bool ranks_per_node_explicit = false;
    serve::ServingConfig serving{};
    distributed::DistributedDriverConfig driver{};
    EngineRuntimeOverrides engine_overrides{};
    FrontendRuntimeOptions frontend_options{};
    std::string family_override;
    std::string log_level  = "info";
    std::string log_format = "pretty";
    bool step_timing       = false;
    bool dry_run           = false;
};

void populate_instance_info(obs::InstanceInfo& info, const ServeLaunchConfig& launch,
                            const model::ModelRuntimeDescriptor& desc,
                            const distributed::Rank0StartupReport& startup,
                            const std::string& artifact, double fabric_ms, double total_boot_ms);

// Parses unified serve.toml ([server], [model], [engine], [frontend], [parallel],
// [cluster], [node_defaults], [[nodes]], optional topology_file) with strict unknown-key checks.
void parse_serve_toml(std::string_view toml_text, ServeLaunchConfig& out,
                      const std::filesystem::path& base_dir = {});
void load_serve_toml(const std::filesystem::path& path, ServeLaunchConfig& out);

// Merges a standalone deployment configuration (Layer 2) onto ServeLaunchConfig without
// clobbering serve.toml's [parallel] when the deployment omits [parallel].
void apply_deployment_config(distributed::DeploymentConfig dep, ServeLaunchConfig& launch);
void apply_deployment_toml(const std::filesystem::path& path, ServeLaunchConfig& launch);

// Validates cross-section launch invariants after TOML, deployment, and CLI layers are merged.
void validate_serve_launch_config(const ServeLaunchConfig& launch);

// Formats a concise human-readable summary of the resolved config, topology, and node map.
[[nodiscard]] std::string format_effective_config_summary(const ServeLaunchConfig& cfg,
                                                          const model::ExecutionTopology& topo);

[[nodiscard]] engine::BudgetPolicy parse_budget_policy(std::string_view value);
[[nodiscard]] bool parse_bool_flag(std::string_view flag, std::string_view value);
[[nodiscard]] std::uint32_t parse_u32_strict(std::string_view flag, std::string_view value,
                                             std::uint32_t minimum = 0U);
[[nodiscard]] std::uint64_t parse_u64_strict(std::string_view flag, std::string_view value);
[[nodiscard]] std::int32_t
parse_i32_strict(std::string_view flag, std::string_view value,
                 std::int32_t minimum = std::numeric_limits<std::int32_t>::min());
[[nodiscard]] std::uint16_t parse_port_strict(std::string_view flag, std::string_view value,
                                              bool allow_zero = false);

// Shared CLI parser for serve, bench and worker model/parallel flags.
// Returns true if argv[i] (and its argument) was consumed.
[[nodiscard]] bool parse_model_load_cli_arg(int& i, int argc, char** argv,
                                            model::ModelLoadOptions& opt,
                                            distributed::DeploymentConfig* deployment = nullptr);

} // namespace ninfer::runtime
