#include "common/runtime_assembly.h"

#include "ninfer/artifact/reader.h"
#include "ninfer/media/acquire.h"
#include "ninfer/text/tokenizer.h"

#ifdef NINFER_HAS_MODEL_QWEN3_5
#include "qwen3_5/program/register.h"
#endif
#ifdef NINFER_HAS_MODEL_QWEN4
#include "qwen4/program/register.h"
#endif
#ifdef NINFER_HAS_MODEL_GLM5NEXT
#include "glm5next/program/register.h"
#endif
#ifdef NINFER_HAS_MODEL_DEEPSEEK_V41
#include "deepseek_v41/program/register.h"
#endif

#include "ninfer/core/config.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/error.h"
#include <algorithm>
#include <array>
#include <sstream>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::runtime {

bool parse_bool_flag(std::string_view flag, std::string_view value) {
    if (value == "1" || value == "true") return true;
    if (value == "0" || value == "false") return false;
    throw std::invalid_argument(std::string(flag) + " expects 0, 1, true or false, got '" +
                                std::string(value) + "'");
}

std::uint32_t parse_u32_strict(std::string_view flag, std::string_view value,
                               std::uint32_t minimum) {
    std::uint32_t parsed = 0U;
    const auto* end      = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, parsed);
    if (value.empty() || ec != std::errc{} || ptr != end || parsed < minimum) {
        throw std::invalid_argument(std::string(flag) + " must be an integer >= " +
                                    std::to_string(minimum) + ", got '" + std::string(value) + "'");
    }
    return parsed;
}

std::uint64_t parse_u64_strict(std::string_view flag, std::string_view value) {
    std::uint64_t parsed = 0U;
    const auto* end      = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, parsed);
    if (value.empty() || ec != std::errc{} || ptr != end) {
        throw std::invalid_argument(std::string(flag) + " must be a non-negative integer, got '" +
                                    std::string(value) + "'");
    }
    return parsed;
}

std::int32_t parse_i32_strict(std::string_view flag, std::string_view value,
                              std::int32_t minimum) {
    std::int32_t parsed  = 0;
    const auto* end      = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, parsed);
    if (value.empty() || ec != std::errc{} || ptr != end || parsed < minimum) {
        throw std::invalid_argument(std::string(flag) + " must be an integer >= " +
                                    std::to_string(minimum) + ", got '" + std::string(value) + "'");
    }
    return parsed;
}

std::uint16_t parse_port_strict(std::string_view flag, std::string_view value, bool allow_zero) {
    const std::uint32_t parsed = parse_u32_strict(flag, value, allow_zero ? 0U : 1U);
    if (parsed > std::numeric_limits<std::uint16_t>::max()) {
        throw std::invalid_argument(std::string(flag) + " must be in [" +
                                    (allow_zero ? "0" : "1") + ", 65535], got '" +
                                    std::string(value) + "'");
    }
    return static_cast<std::uint16_t>(parsed);
}

namespace {

constexpr std::pair<std::string_view, engine::BudgetPolicy> kBudgetPolicies[] = {
    {"fixed", engine::BudgetPolicy::Fixed},
    {"wave-adaptive", engine::BudgetPolicy::WaveAdaptive},
    {"itl-slo", engine::BudgetPolicy::ItlSloGuard},
};

std::string_view budget_policy_name(engine::BudgetPolicy policy) {
    for (const auto& [name, kind] : kBudgetPolicies) {
        if (kind == policy) return name;
    }
    throw std::logic_error("unknown scheduler budget policy");
}

void apply_engine_overrides(engine::SchedulerPolicy& scheduler,
                            const EngineRuntimeOverrides& overrides) {
    scheduler.batch_shape         = overrides.batch_shape;
    scheduler.min_pp_chunk_tokens = overrides.min_pp_chunk_tokens;
    scheduler.budget              = overrides.budget_policy.value_or(scheduler.budget);
    scheduler.itl_prefill_chunk_cap =
        overrides.itl_prefill_chunk_cap.value_or(scheduler.itl_prefill_chunk_cap);
    scheduler.prefill_decode_credit_tokens =
        overrides.prefill_decode_credit_tokens.value_or(scheduler.prefill_decode_credit_tokens);
    scheduler.max_prefill_decode_credit_steps =
        overrides.max_prefill_decode_credit_steps.value_or(scheduler.max_prefill_decode_credit_steps);
    if (overrides.spec_adaptive) {
        scheduler.speculative.min_accept_to_expand = overrides.spec_min_accept_to_expand;
        scheduler.speculative.max_accept_to_shrink = overrides.spec_max_accept_to_shrink;
    } else {
        scheduler.speculative.min_accept_to_expand = 0.0;
        scheduler.speculative.max_accept_to_shrink = -1.0;
    }
}

std::uint32_t resolve_grammar_threads(const FrontendRuntimeOptions& opts) noexcept {
    if (opts.grammar_compiler_threads != 0U) return opts.grammar_compiler_threads;
    return std::clamp(std::thread::hardware_concurrency() / 2U, 2U, 8U);
}

DType parse_linear_state_dtype(std::string_view value) {
    if (value == "bf16" || value == "BF16") return DType::BF16;
    if (value == "fp32" || value == "FP32") return DType::FP32;
    throw std::invalid_argument("linear_state_dtype expects fp32 or bf16, got '" +
                                std::string(value) + "'");
}

std::vector<model::StageLayerRange> parse_stage_layers(std::string_view s) {
    std::vector<model::StageLayerRange> out;
    std::size_t p = 0;
    while (p < s.size()) {
        std::size_t comma = s.find(',', p);
        if (comma == std::string_view::npos) { comma = s.size(); }
        const auto part  = s.substr(p, comma - p);
        const auto colon = part.find(':');
        if (colon == std::string_view::npos) {
            throw std::invalid_argument("invalid --stage-layers item (expected begin:end): " +
                                        std::string(part));
        }
        const auto beg = parse_u32_strict("--stage-layers", part.substr(0, colon));
        const auto end = parse_u32_strict("--stage-layers", part.substr(colon + 1));
        out.push_back(model::StageLayerRange{beg, end});
        p = comma + 1;
    }
    return out;
}

} // namespace

engine::BudgetPolicy parse_budget_policy(std::string_view value) {
    for (const auto& [name, kind] : kBudgetPolicies) {
        if (name == value) return kind;
    }
    throw ConfigError("invalid budget_policy '" + std::string(value) +
                          "' (expected fixed, wave-adaptive or itl-slo)",
                      "engine.budget_policy");
}

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, []() {
#ifdef NINFER_HAS_MODEL_QWEN3_5
        models::qwen3_5::register_qwen3_5_model();
#endif
#ifdef NINFER_HAS_MODEL_QWEN4
        models::qwen4::register_qwen4_model();
#endif
#ifdef NINFER_HAS_MODEL_GLM5NEXT
        models::glm5next::register_glm5next_model();
#endif
#ifdef NINFER_HAS_MODEL_DEEPSEEK_V41
        models::deepseek_v41::register_deepseek_v41_model();
#endif
    });
}

std::size_t artifact_total_bytes(const std::string& artifact_path) {
    if (artifact_path.empty() || !std::filesystem::exists(artifact_path)) { return 0U; }
    artifact::Reader reader(artifact_path);
    return static_cast<std::size_t>(reader.file_bytes());
}

std::string detect_artifact_architecture(const std::string& artifact_path) {
    if (artifact_path.empty()) {
        throw std::invalid_argument("detect_artifact_architecture: empty artifact_path");
    }
    register_builtin_models();
    artifact::Reader reader(artifact_path);
    const auto& dir = reader.directory();
    const auto it   = dir.components.find("text");
    if (it == dir.components.end()) {
        throw std::invalid_argument("artifact missing 'text' component: " + artifact_path);
    }
    const auto cfg = it->second.config;
    if (const auto* factory = model::ModelRegistry::instance().find_artifact(cfg))
        return std::string(factory->architecture());
    if (auto mt = cfg.find("model_type"); mt.valid() && mt.is_string()) {
        return std::string(mt.as_string());
    }
    if (auto archs = cfg.find("architectures"); archs.valid() && archs.is_array()) {
        for (const auto a : archs.array()) {
            if (a.is_string()) { return std::string(a.as_string()); }
        }
    }
    throw std::invalid_argument("unable to determine model architecture from artifact: " +
                                artifact_path);
}

void normalize_model_parallel_config(const std::string& artifact_path,
                                     model::ParallelConfig& parallel) {
    if (artifact_path.empty()) { return; }
    const std::string arch = detect_artifact_architecture(artifact_path);
    const auto* factory    = model::ModelRegistry::instance().find(arch);
    if (factory == nullptr) {
        throw std::runtime_error("no registered model factory for architecture '" + arch + "'");
    }
    factory->normalize_parallel_config(artifact_path, parallel);
}

model::ExecutionTopology resolve_launch_topology(distributed::DistributedDriverConfig& driver,
                                                  bool cli_device, bool ranks_per_node_explicit) {
    auto& opt = driver.rank0_options;
    auto& p   = opt.parallel;
    if (p.dp_size == 1 && p.pp_size == 1 && p.pcp_size == 1 && p.tp_size == 1) {
        if (opt.device_id < 0) throw std::invalid_argument("device ordinal must be nonnegative");
        auto device = static_cast<std::uint32_t>(opt.device_id);
        auto* deployment = driver.deployment ? &*driver.deployment : nullptr;
        auto* devices = deployment && !deployment->nodes.empty()
                            ? &deployment->nodes.front().device_ids
                            : deployment && deployment->expected_nodes > 0
                                  ? &deployment->node_defaults.device_ids
                                  : nullptr;
        if (!cli_device) {
            if (!driver.local_device_ids.empty()) device = driver.local_device_ids.front();
            else if (devices && !devices->empty()) device = devices->front();
            else if (!p.rank_device_ids.empty()) device = p.rank_device_ids.front();
        }
        if (devices) {
            if (devices->empty()) devices->push_back(device);
            else devices->front() = device;
        }
        if (p.rank_device_ids.empty()) p.rank_device_ids.push_back(device);
        else p.rank_device_ids.front() = device;
        opt.device_id = static_cast<std::int32_t>(device);
    }
    const std::uint64_t world =
        static_cast<std::uint64_t>(p.dp_size) * p.pp_size * p.pcp_size * p.tp_size;
    const bool single_local_node =
        !driver.deployment ||
        (driver.deployment->nodes.empty() && driver.deployment->expected_nodes <= 1U);
    if (world > 1U && !ranks_per_node_explicit && single_local_node &&
        driver.external_node_proxies.empty() && p.rank_localities.empty()) {
        p.ranks_per_node   = std::max(p.ranks_per_node, static_cast<std::uint32_t>(world));
        p.ranks_per_clique = std::max(p.ranks_per_clique, p.ranks_per_node);
    }
    if (single_local_node && !driver.local_device_ids.empty() && p.rank_device_ids.empty() &&
        driver.external_node_proxies.empty()) {
        if (world > 1U && world <= 1024U) {
            p.rank_device_ids.reserve(static_cast<std::size_t>(world));
            for (std::uint32_t r = 0U; r < static_cast<std::uint32_t>(world); ++r) {
                p.rank_device_ids.push_back(
                    r < driver.local_device_ids.size() ? driver.local_device_ids[r] : r);
            }
            if (!cli_device) {
                opt.device_id = static_cast<std::int32_t>(p.rank_device_ids.front());
            }
        }
    }
    if (driver.deployment) {
        driver.deployment->parallel = p;
        return distributed::build_deployment_topology(*driver.deployment);
    }
    return model::build_topology(p);
}

std::unique_ptr<model::ModelInstance> load_model_instance(const model::ModelLoadOptions& options) {
    if (options.serving_role == ServingRole::Unified &&
        options.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
        throw std::invalid_argument(
            "pd_handoff_mode=encoder-bridge is invalid under serving role unified");
    }
    const std::string arch = detect_artifact_architecture(options.artifact_path);
    const auto* factory    = model::ModelRegistry::instance().find(arch);
    if (factory == nullptr) {
        throw std::runtime_error("no registered model factory for architecture '" + arch +
                                 "' (gpu build required)");
    }
    return factory->create(options);
}

engine::EngineConfig build_engine_config(model::ModelInstance& instance,
                                         const EngineRuntimeOverrides& overrides) {
    const auto& desc = instance.descriptor();
    engine::EngineConfig eng{};
    eng.vision_materializer = instance.multimodal_preprocessor();
    eng.topology              = desc.topology;
    eng.domain_id             = 0;
    eng.initial_role          = overrides.initial_role;
    eng.enable_prefix_cache   = desc.enable_prefix_cache;
    eng.enable_decode_overlap = desc.enable_decode_overlap;
    eng.model_spec            = desc.model_spec;

    const auto& rid                           = desc.topology.rank(desc.rank);
    eng.context_config.device_arena_bytes     = desc.context_device_bytes;
    eng.context_config.host_arena_bytes       = desc.context_host_bytes;
    eng.context_config.shared_physical_memory = desc.shared_physical_memory;
    eng.context_config.max_active_seqs        = desc.max_active_seqs;
    eng.context_config.cp_rank                = rid.kv_cp.rank;
    eng.context_config.cp_size                = rid.kv_cp.size;

    eng.scheduler.max_prefill_tokens_per_step      = desc.max_prefill_tokens;
    eng.scheduler.max_batch_size                   = desc.model_spec.max_batch_size;
    eng.scheduler.speculative.enabled              = desc.speculative_enabled;
    eng.scheduler.speculative.max_draft_tokens     = desc.draft_tokens;
    apply_engine_overrides(eng.scheduler, overrides);
    return eng;
}

frontend::TextFrontendConfig
build_frontend_config(const model::ModelRuntimeDescriptor& desc, const frontend::FrontendFactory& factory,
                      std::string_view model_id_override, const FrontendRuntimeOptions& opts) {
    auto tok = std::make_shared<text::Tokenizer>(text::TokenizerResources{
        desc.text_resources.tokenizer_json,
        desc.text_resources.tokenizer_config_json,
        factory.visible_added_tokens(desc.text_resources.tokenizer_config_json),
    });

    frontend::TextFrontendConfig fcfg{};
    fcfg.model_id =
        model_id_override.empty() ? desc.model_id : std::string(model_id_override);
    fcfg.tokenizer                         = std::move(tok);
    fcfg.tokenizer_config_json             = desc.text_resources.tokenizer_config_json;
    fcfg.chat_template_source              = desc.text_resources.chat_template_jinja;
    fcfg.default_chat_template_kwargs_json = opts.default_chat_template_kwargs_json;
    fcfg.tool_strict_level                 = opts.tool_strict_level;
    fcfg.block_tokens                      = desc.model_spec.context_schema.block_tokens;
    fcfg.eos_token_ids                     = desc.text_resources.eos_token_ids;

    return fcfg;
}

std::unique_ptr<text::GrammarCompiler>
build_grammar_compiler(const frontend::TextFrontendConfig& cfg,
                       const FrontendRuntimeOptions& opts) {
    const auto& tok = *cfg.tokenizer;
    const std::size_t V = tok.vocab_size();
    std::vector<std::string> vocab;
    vocab.reserve(V);
    for (std::size_t i = 0; i < V; ++i) {
        const auto tv = tok.decoded_token(static_cast<TokenId>(i));
        if (tv.special) {
            vocab.emplace_back();
        } else {
            vocab.emplace_back(tv.bytes);
        }
    }
    return std::make_unique<text::GrammarCompiler>(
        std::move(vocab), cfg.eos_token_ids, opts.grammar_cache_bytes, resolve_grammar_threads(opts));
}

void populate_serving_frontend_bootstrap(const model::ModelRuntimeDescriptor& desc,
                                         serve::ServingConfig& cfg) {
    cfg.frontend_bootstrap.tokenizer_json        = desc.text_resources.tokenizer_json;
    cfg.frontend_bootstrap.tokenizer_config_json = desc.text_resources.tokenizer_config_json;
    cfg.frontend_bootstrap.chat_template_jinja   = desc.text_resources.chat_template_jinja;
    cfg.frontend_bootstrap.eos_token_ids         = desc.text_resources.eos_token_ids;
}

std::function<void(const protocol::CanonicalRequest&, frontend::PreparedPrompt&,
                   engine::RequestSpec&)>
build_multimodal_hook(model::ModelInstance& instance) {
    auto* mm = instance.multimodal_preprocessor();
    if (mm == nullptr) { return {}; }
    const bool distributed = instance.descriptor().topology.config.dp_size > 1U;
    return [mm, distributed](const protocol::CanonicalRequest&, frontend::PreparedPrompt& prepared,
                engine::RequestSpec& rspec) {
        if (prepared.media_refs.empty()) { return; }
        std::vector<model::MediaInput> inputs;
        inputs.reserve(prepared.media_refs.size());
        for (const auto& ref : prepared.media_refs) {
            inputs.push_back(model::MediaInput{
                .kind = ref.kind,
                .uri  = ref.uri,
                // URI hashes are router affinity hints only. The model snapshots the bytes.
                .content_hash = {},
            });
        }
        auto* prep = media::VisionPreparation::current();
        model::MultimodalExpandInput exp_in{
            .rendered_prompt          = prepared.rendered_prompt,
            .media                    = inputs,
            .literal_spans            = prepared.literal_spans,
            .placeholders             = prepared.media_placeholders,
            .semantic_byte_boundaries = prepared.semantic_byte_boundaries,
            .segment_boundaries       = prepared.segment_boundaries,
            .count_only               = prep && prep->count_only,
            .export_media             = distributed,
        };
        auto res                = mm->expand(exp_in);
        prepared.token_ids      = std::move(res.expanded_tokens);
        prepared.mm_tags        = std::move(res.mm_tags);
        prepared.tokenized      = true;
        if (res.semantic_token_boundaries.size() != prepared.semantic_boundary_roles.size()) {
            throw std::invalid_argument("media expansion lost semantic boundaries");
        }
        prepared.semantic_boundaries.clear();
        bool in_leading_system = true;
        for (std::size_t j = 0; j < res.semantic_token_boundaries.size(); ++j) {
            const bool is_sys =
                in_leading_system && (prepared.semantic_boundary_roles[j] == "system");
            if (!is_sys) { in_leading_system = false; }
            prepared.semantic_boundaries.push_back(frontend::SemanticBoundary{
                res.semantic_token_boundaries[j], prepared.semantic_boundary_roles[j], is_sys});
        }
        rspec.multimodal_slices     = std::move(res.slices);
        rspec.mrope                 = res.mrope;
        rspec.vision_registration   = std::move(res.registration);
        rspec.multimodal_host_guard = std::move(res.host_guard);
    };
}

obs::RankInventory rank_hardware(const DeviceFabricInfo& fabric, const DeviceEnvironmentInfo& env) {
    obs::RankInventory out;
    out.device_id                 = env.device_id;
    out.device_name               = env.gpu_name;
    out.memory.device_total_bytes = env.total_device_memory_bytes;
    if (env.compute_capability_major > 0)
        out.compute_capability = std::to_string(env.compute_capability_major) + "." +
                                 std::to_string(env.compute_capability_minor);
    out.pci_bus_id     = fabric.pci_bus_id;
    out.numa_node      = fabric.numa_node;
    out.rdma_hca_count = static_cast<std::uint32_t>(fabric.rdma_hcas.size());
    return out;
}

obs::RankInventory
build_rank_inventory(model::RankId rank, const model::ExecutionTopology& topology,
                     const DeviceFabricInfo& fabric, const DeviceEnvironmentInfo& env,
                     const model::ModelRuntimeDescriptor& desc, std::string_view comm_backend,
                     double model_load_ms, const model::ModelWarmupReport& warmup) {
    return distributed::describe_rank(rank_hardware(fabric, env), topology.rank(rank), desc,
                                      comm_backend, model_load_ms, warmup);
}

void populate_instance_info(obs::InstanceInfo& info, const ServeLaunchConfig& launch,
                            const model::ModelRuntimeDescriptor& desc,
                            const distributed::Rank0StartupReport& startup,
                            const std::string& artifact, double fabric_ms, double total_boot_ms) {
    const auto& cfg          = launch.serving;
    const auto& topo         = desc.topology;
    const auto& p            = topo.config;
    const auto& spec         = desc.model_spec;
    const auto& pd           = launch.driver.rank0_options.pd_transfer;
    const auto role          = launch.engine_overrides.initial_role;
    info.instance_id         = cfg.instance_id;
    info.numeric_instance_id = cfg.numeric_instance_id;
    info.incarnation_epoch   = cfg.incarnation_epoch;
    info.role                = role == ServingRole::PrefillOnly  ? "prefill"
                               : role == ServingRole::DecodeOnly ? "decode"
                                                                 : "unified";
    info.listen_host         = cfg.http.bind_host;
    info.listen_port         = cfg.http.port;
    info.locality            = cfg.locality;
    info.started_unix_ms =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::system_clock::now().time_since_epoch())
                                       .count() -
                                   static_cast<std::int64_t>(total_boot_ms));
    info.topology  = {topo.world_size(),
                      p.dp_size,
                      p.pp_size,
                      p.pcp_size,
                      p.tp_size,
                      p.dcp_size,
                      p.resolved_kv_cp(),
                      p.sp_size,
                      p.ep_size,
                      p.resolved_etp(),
                      p.resolved_vocab_tp(),
                      cfg.coupled_ep_domain_id};
    auto& m        = info.model;
    m.model_id     = cfg.model_id.empty() ? desc.model_id : cfg.model_id;
    m.architecture = desc.architecture;
    m.frontend_family =
        launch.family_override.empty() ? desc.frontend_family : launch.family_override;
    m.artifact_path      = artifact;
    m.artifact_bytes     = artifact_total_bytes(artifact);
    m.kv_quant           = desc.kv_quant_name;
    m.index_cache_quant  = desc.index_cache_quant_name;
    m.linear_state_dtype = desc.linear_state_dtype_name;
    m.ngram         = {desc.ngram_placement_name, desc.ngram_format_name, desc.ngram_artifact_path,
                       desc.ngram_table_bytes};
    m.speculative   = {desc.speculative_mode_name, desc.draft_tokens, desc.proposal_head_name,
                       desc.speculative_enabled && launch.engine_overrides.spec_adaptive};
    m.graph         = {desc.graph_enabled, spec.graph_buckets};
    m.features      = {desc.enable_decode_overlap, desc.enable_prefix_cache, desc.vision_enabled,
                       desc.offload_moe_enabled,   desc.eplb_enabled,        desc.eplb_extra_slots};
    m.limits        = {spec.max_batch_size, spec.max_batch_size * p.dp_size,
                       desc.effective_max_context_tokens, desc.max_prefill_tokens};
    info.pd.enabled = pd.enabled;
    info.pd.pool_role         = pd.pool_role == model::PdPoolRole::PrefillOnly  ? "prefill"
                                : pd.pool_role == model::PdPoolRole::DecodeOnly ? "decode"
                                                                                : "bidirectional";
    info.pd.handoff_mode      = spec.pd_handoff_mode == model::PdHandoffMode::EncoderBridge
                                    ? "encoder_bridge"
                                    : "full_state";
    info.pd.transfer_backends = pd.transfer_backends;
    info.pd.data_bind_host    = pd.data_bind_host;
    info.pd.advertised_host   = pd.advertised_host;
    info.pd.staging_ring_mb   = pd.staging_ring_mb;

    const auto& sc               = spec.context_schema;
    const std::uint64_t replicas = p.dp_size;
    info.capacity                = {desc.kv_capacity_tokens_peak,
                                    desc.kv_capacity_tokens_at_max_batch,
                                    replicas * desc.kv_capacity_tokens_peak,
                                    replicas * desc.kv_capacity_tokens_at_max_batch,
                                    desc.max_state_slots_peak,
                                    sc.block_tokens,
                                    sc.device_paged_bytes_per_block + sc.host_direct_bytes_per_block,
                                    sc.device_state_bytes};
    const auto& w                = startup.warmup;
    info.startup_timings_ms = {fabric_ms,         startup.model_load_ms, w.total_ms,   w.prefill_ms,
                               w.decode_graph_ms, w.vision_ms,           total_boot_ms};
    info.ranks              = startup.ranks;
}

namespace {

ServingRole parse_serving_role_str(std::string_view r);

template <typename T>
T parse_eplb_number(std::string_view flag, std::string_view value) {
    T result{};
    const auto end      = value.data() + value.size();
    const auto [p, err] = std::from_chars(value.data(), end, result);
    if (err != std::errc{} || p != end || !std::isfinite(result) || result < 0) {
        throw std::invalid_argument("invalid value for " + std::string(flag));
    }
    return result;
}

std::uint32_t eplb_window(std::uint32_t steps) {
    if (!steps) throw std::invalid_argument("EPLB observation windows must be positive");
    return steps;
}

} // namespace

bool parse_model_load_cli_arg(int& i, int argc, char** argv, model::ModelLoadOptions& opt,
                              distributed::DeploymentConfig* deployment) {
    const std::string_view arg = argv[i];
    auto next                  = [&]() -> std::string_view {
        if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + std::string(arg)); }
        return argv[++i];
    };

    if (arg == "--artifact") {
        std::string v(next());
        const auto eq = v.find('=');
        if (eq != std::string::npos && eq > 0 && eq + 1 < v.size()) {
            if (opt.model_id.empty()) { opt.model_id = v.substr(0, eq); }
            opt.artifact_path = v.substr(eq + 1);
        } else {
            opt.artifact_path = std::move(v);
        }
        return true;
    }
    if (arg == "--device") {
        opt.device_id = parse_i32_strict(arg, next(), 0);
        return true;
    }
    auto is_auto_tok = [](std::string_view v) {
        return v == "auto" || v == "AUTO" || v == "Auto";
    };
    if (arg == "--role") {
        opt.serving_role = parse_serving_role_str(next());
        return true;
    }
    if (arg.starts_with("--eplb")) {
        auto& e = opt.eplb;
        if (arg == "--eplb") e.mode = model::parse_eplb_mode(next());
        else if (arg == "--eplb-pool") e.pool_mode = model::parse_eplb_pool(next());
        else if (arg == "--eplb-extra-slots") {
            const auto v = next();
            e.extra_slots_per_rank = is_auto_tok(v) ? -1 : parse_eplb_number<std::int32_t>(arg, v);
        } else if (arg == "--eplb-window") {
            e.slow_window_steps = eplb_window(parse_eplb_number<std::uint32_t>(arg, next()));
        } else if (arg == "--eplb-fast-window") {
            e.fast_window_steps = eplb_window(parse_eplb_number<std::uint32_t>(arg, next()));
        } else if (arg == "--eplb-window-tokens") {
            e.window_token_budget = parse_eplb_number<std::uint64_t>(arg, next());
        } else if (arg == "--eplb-step-chunk") {
            e.step_chunk_bytes = config::parse_byte_size(next());
        } else if (arg == "--eplb-max-moves") {
            e.max_moves_per_layer = parse_eplb_number<std::uint32_t>(arg, next());
        } else if (arg == "--eplb-roi") {
            e.roi_factor = parse_eplb_number<double>(arg, next());
        } else if (arg == "--eplb-calib-cache") {
            e.calib_cache_dir = next();
        } else if (arg == "--eplb-no-calib") {
            e.enable_calibration = false;
        } else {
            return false;
        }
        return true;
    }
    if (arg == "--kv-quant") {
        opt.kv_quant = model::parse_kv_quant_kind(next());
        return true;
    }
    if (arg == "--index-cache-quant") {
        const auto v = next();
        if (is_auto_tok(v)) {
            opt.index_cache_quant.reset();
        } else {
            opt.index_cache_quant = model::parse_kv_quant_kind(v);
        }
        return true;
    }
    if (arg == "--linear-state-dtype") {
        opt.linear_state_dtype = parse_linear_state_dtype(next());
        return true;
    }
    if (arg == "--max-context") {
        const auto v           = next();
        opt.max_context_tokens = is_auto_tok(v) ? 0U : parse_u32_strict(arg, v);
        return true;
    }
    if (arg == "--max-batch") {
        opt.max_batch_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--prefill-chunk") {
        opt.max_prefill_tokens = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--speculative") {
        opt.speculative = model::parse_speculative_kind(next());
        return true;
    }
    if (arg == "--draft-tokens") {
        opt.draft_tokens = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--proposal-head") {
        opt.proposal_head = model::parse_proposal_head_mode(next());
        return true;
    }
    if (arg == "--ngram-artifact") {
        opt.ngram_artifact_path = std::string(next());
        return true;
    }
    if (arg == "--ngram-placement") {
        opt.ngram_placement = model::parse_ngram_placement(next());
        return true;
    }
    if (arg == "--pd-handoff-mode") {
        const auto mode = next();
        if (mode == "full-state" || mode == "full_state") {
            opt.pd_handoff_mode = model::PdHandoffMode::FullState;
        } else if (mode == "encoder-bridge" || mode == "encoder_bridge") {
            opt.pd_handoff_mode = model::PdHandoffMode::EncoderBridge;
        } else {
            throw std::invalid_argument(
                "--pd-handoff-mode expects full-state or encoder-bridge, got '" +
                std::string(mode) + "'");
        }
        return true;
    }
    if (arg == "--vision") {
        opt.enable_vision = parse_bool_flag(arg, next());
        return true;
    }
    if (arg == "--graph") {
        opt.enable_graph = parse_bool_flag(arg, next());
        return true;
    }
    if (arg == "--warmup") {
        opt.enable_warmup = parse_bool_flag(arg, next());
        return true;
    }
    if (arg == "--prefix-cache") {
        opt.enable_prefix_cache = parse_bool_flag(arg, next());
        return true;
    }
    if (arg == "--overlap") {
        opt.enable_decode_overlap = parse_bool_flag(arg, next());
        return true;
    }
    if (arg == "--gpu-memory-utilization") {
        throw std::invalid_argument(
            "--gpu-memory-utilization was removed; use --device-headroom or --device-memory-budget");
    }
    if (arg == "--host-memory-reserve") {
        throw std::invalid_argument("--host-memory-reserve was removed; use --host-headroom");
    }
    if (arg == "--device-headroom" || arg == "--host-headroom" || arg == "--media-cache") {
        const auto v = next();
        auto& target = arg == "--device-headroom" ? opt.memory.device_headroom
                     : arg == "--host-headroom"   ? opt.memory.host_headroom
                                                  : opt.memory.media_cache_bytes;
        target = is_auto_tok(v) ? std::nullopt : std::optional{config::parse_byte_size(v)};
        return true;
    }
    if (arg == "--device-memory-budget") {
        opt.memory.device_memory_budget = config::parse_byte_size(next());
        return true;
    }
    if (arg == "--kv-cache-budget") {
        opt.memory.kv_cache_budget = config::parse_byte_size(next());
        return true;
    }
    if (arg == "--min-kv-tokens") {
        opt.memory.min_kv_tokens = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--host-cache-budget") {
        const auto v = next();
        if (is_auto_tok(v)) {
            opt.memory.host_cache_auto   = true;
            opt.memory.host_cache_budget = 0U;
        } else {
            opt.memory.host_cache_auto   = false;
            opt.memory.host_cache_budget = config::parse_byte_size(v);
        }
        return true;
    }
    if (arg == "--expert-cache") {
        const auto v = next();
        if (is_auto_tok(v)) {
            opt.memory.expert_cache_auto   = true;
            opt.memory.expert_cache_budget = 0U;
        } else {
            opt.memory.expert_cache_auto   = false;
            opt.memory.expert_cache_budget = config::parse_byte_size(v);
        }
        return true;
    }
    if (arg == "--vision-memory-budget") {
        opt.memory.vision_memory_budget = config::parse_byte_size(next());
        return true;
    }
    if (arg == "--comm-backend") {
        opt.comm_backend = std::string(next());
        return true;
    }
    if (arg == "--moe-backend") {
        opt.moe_backend = std::string(next());
        return true;
    }
    if (arg == "--moe-decode-backend") {
        opt.moe_decode_backend = std::string(next());
        return true;
    }
    if (arg == "--moe-prefill-backend") {
        opt.moe_prefill_backend = std::string(next());
        return true;
    }
    if (arg == "--ep-wire") {
        opt.ep_wire_format = std::string(next());
        return true;
    }
    if (arg == "--dp") {
        opt.parallel.dp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--pp") {
        opt.parallel.pp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--pcp") {
        opt.parallel.pcp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--tp") {
        opt.parallel.tp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--dcp") {
        opt.parallel.dcp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--sp") {
        opt.parallel.sp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--ep") {
        opt.parallel.ep_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--etp") {
        opt.parallel.etp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--vocab-tp") {
        opt.parallel.vocab_tp_size = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--ranks-per-node") {
        opt.parallel.ranks_per_node = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--ranks-per-clique") {
        opt.parallel.ranks_per_clique = parse_u32_strict(arg, next());
        return true;
    }
    if (arg == "--rank-localities") {
        opt.parallel.rank_localities.clear();
        const std::string_view spec = next();
        std::size_t pos             = 0;
        while (pos < spec.size()) {
            auto comma = spec.find(',', pos);
            if (comma == std::string_view::npos) { comma = spec.size(); }
            const auto item = spec.substr(pos, comma - pos);
            std::uint32_t vals[4]{0, 0, 0, 0};
            std::size_t ipos = 0;
            for (int k = 0; k < 4; ++k) {
                auto colon = item.find(':', ipos);
                if (colon == std::string_view::npos) { colon = item.size(); }
                if (ipos < colon) {
                    vals[k] = parse_u32_strict(arg, item.substr(ipos, colon - ipos));
                }
                ipos = (colon < item.size()) ? (colon + 1) : item.size();
            }
            opt.parallel.rank_localities.push_back(
                Locality{vals[0], vals[1], vals[2], vals[3]});
            pos = (comma < spec.size()) ? (comma + 1) : spec.size();
        }
        return true;
    }
    if (arg == "--rank-device-ids") {
        opt.parallel.rank_device_ids.clear();
        const std::string_view spec = next();
        std::size_t pos             = 0;
        while (pos < spec.size()) {
            auto comma = spec.find(',', pos);
            if (comma == std::string_view::npos) { comma = spec.size(); }
            if (pos < comma) {
                opt.parallel.rank_device_ids.push_back(
                    parse_u32_strict(arg, spec.substr(pos, comma - pos)));
            }
            pos = (comma < spec.size()) ? (comma + 1) : spec.size();
        }
        return true;
    }
    if (arg == "--stage-layers") {
        opt.parallel.stage_layers = parse_stage_layers(next());
        return true;
    }
    if (arg == "--rdma-hcas") {
        const std::string csv(next());
        auto& hcas = opt.pd_transfer.rdma_hcas;
        hcas.clear();
        for (std::size_t pos = 0;;) {
            const auto end = csv.find(',', pos);
            const auto name = csv.substr(pos, end - pos);
            if (name.empty()) throw std::invalid_argument("--rdma-hcas expects a list of HCA names");
            hcas.push_back(name);
            if (end == std::string::npos) break;
            pos = end + 1;
        }
        ::setenv("NINFER_RDMA_HCAS", csv.c_str(), 1);
        if (deployment) {
            deployment->node_defaults.rdma_hcas = csv;
            for (auto& node : deployment->nodes) node.rdma_hcas = csv;
        }
        return true;
    }
    return false;
}


namespace {

ServingRole parse_serving_role_str(std::string_view r) {
    if (r == "prefill" || r == "PrefillOnly") return ServingRole::PrefillOnly;
    if (r == "decode" || r == "DecodeOnly") return ServingRole::DecodeOnly;
    if (r == "unified" || r == "Unified") return ServingRole::Unified;
    throw ConfigError("invalid serving role '" + std::string(r) +
                          "' (expected: unified | prefill | decode)",
                      "role");
}

engine::BatchShapePolicy parse_batch_shape_str(std::string_view v) {
    if (v == "graph-bucket" || v == "graph_bucket") {
        return engine::BatchShapePolicy::GraphBucketFirst;
    }
    if (v == "mixed-packed" || v == "mixed_packed") {
        return engine::BatchShapePolicy::MixedPacked;
    }
    throw ConfigError("invalid batch_shape '" + std::string(v) +
                          "' (expected: graph-bucket | mixed-packed)",
                      "engine.batch_shape");
}

protocol::ToolStrictLevel parse_tool_strict_str(std::string_view lvl) {
    if (lvl == "auto") return protocol::ToolStrictLevel::Auto;
    if (lvl == "function") return protocol::ToolStrictLevel::Function;
    if (lvl == "parameter") return protocol::ToolStrictLevel::Parameter;
    throw ConfigError("invalid tool_strict_level '" + std::string(lvl) +
                          "' (expected: auto | function | parameter)",
                      "frontend.tool_strict_level");
}

void parse_serve_root(const config::ConfigNode& root, ServeLaunchConfig& out,
                      const std::filesystem::path& base_dir) {
    constexpr std::array<std::string_view, 24> kAllowedRoot = {
        "topology_file", "log_level",           "log_format",     "family",
        "instance_id",   "numeric_instance_id", "model_id",       "frontend_threads",
        "artifact",      "ngram_artifact",      "role",           "server",
        "model",         "memory",              "engine",         "frontend",
        "parallel",      "cluster",             "node_defaults",  "nodes",
        "comm_backend",  "pd",                  "observability",  "eplb",
    };
    root.reject_unknown_keys(kAllowedRoot);

    // Optional flat root keys (kept for concise single-node configs)
    if (root.contains("log_level")) { out.log_level = root.string_or("log_level", out.log_level); }
    if (root.contains("log_format")) {
        out.log_format = root.string_or("log_format", out.log_format);
    }
    if (root.contains("family")) {
        out.family_override = root.string_or("family", out.family_override);
    }
    if (root.contains("instance_id")) {
        out.serving.instance_id = root.string_or("instance_id", out.serving.instance_id);
    }
    if (root.contains("numeric_instance_id")) {
        out.serving.numeric_instance_id =
            root.u64_or("numeric_instance_id", out.serving.numeric_instance_id);
    }
    if (root.contains("model_id")) {
        out.serving.model_id = root.string_or("model_id", out.serving.model_id);
    }
    if (root.contains("frontend_threads")) {
        const auto threads = root.u32_or("frontend_threads", out.serving.frontend_threads);
        if (threads == 0U) {
            throw ConfigError("frontend_threads must be >= 1", "frontend_threads");
        }
        out.serving.frontend_threads = threads;
    }
    if (root.contains("artifact")) {
        out.driver.rank0_options.artifact_path =
            root.string_or("artifact", out.driver.rank0_options.artifact_path);
    }
    if (root.contains("ngram_artifact")) {
        out.driver.rank0_options.ngram_artifact_path =
            root.string_or("ngram_artifact", out.driver.rank0_options.ngram_artifact_path);
    }
    if (root.contains("role")) {
        out.engine_overrides.initial_role =
            parse_serving_role_str(root.string_or("role", "unified"));
    }
    if (root.contains("comm_backend")) {
        out.driver.rank0_options.comm_backend =
            root.string_or("comm_backend", out.driver.rank0_options.comm_backend);
    }

    if (const auto tbl = root.table("server"); tbl.valid()) {
        constexpr std::array<std::string_view, 9> kAllowedServer = {
            "host",                               "port",     "io_threads",
            "frontend_threads", "role",           "instance_id", "numeric_instance_id",
            "log_level",   "family",
        };
        tbl.reject_unknown_keys(kAllowedServer);
        if (tbl.contains("host")) {
            out.serving.http.bind_host = tbl.string_or("host", out.serving.http.bind_host);
        }
        if (tbl.contains("port")) {
            const std::uint32_t port = tbl.u32_or("port", out.serving.http.port);
            if (port > std::numeric_limits<std::uint16_t>::max()) {
                throw ConfigError("server.port out of range [0, 65535]: " + std::to_string(port),
                                  "server.port");
            }
            out.serving.http.port = static_cast<std::uint16_t>(port);
        }
        if (tbl.contains("io_threads")) {
            out.serving.http.io_threads = tbl.u32_or("io_threads", out.serving.http.io_threads);
        }
        if (tbl.contains("frontend_threads")) {
            const auto threads = tbl.u32_or("frontend_threads", out.serving.frontend_threads);
            if (threads == 0U) {
                throw ConfigError("frontend_threads must be >= 1", "server.frontend_threads");
            }
            out.serving.frontend_threads = threads;
        }
        if (tbl.contains("role")) {
            out.engine_overrides.initial_role =
                parse_serving_role_str(tbl.string_or("role", "unified"));
        }
        if (tbl.contains("instance_id")) {
            out.serving.instance_id = tbl.string_or("instance_id", out.serving.instance_id);
        }
        if (tbl.contains("numeric_instance_id")) {
            out.serving.numeric_instance_id =
                tbl.u64_or("numeric_instance_id", out.serving.numeric_instance_id);
        }
        if (tbl.contains("log_level")) {
            out.log_level = tbl.string_or("log_level", out.log_level);
        }
        if (tbl.contains("family")) {
            out.family_override = tbl.string_or("family", out.family_override);
        }
    }

    out.driver.rank0_options.serving_role = out.engine_overrides.initial_role;
    if (const auto tbl = root.table("eplb"); tbl.valid()) {
        constexpr std::array<std::string_view, 11> keys = {
            "window_token_budget", "step_chunk_bytes",     "mode",
            "pool_mode",           "extra_slots_per_rank", "slow_window_steps",
            "fast_window_steps",   "max_moves_per_layer",  "roi_factor",
            "calib_cache_dir",     "enable_calibration"};
        tbl.reject_unknown_keys(keys);
        auto& e = out.driver.rank0_options.eplb;
        if (const auto v = tbl.try_string("mode")) e.mode = model::parse_eplb_mode(*v);
        if (const auto v = tbl.try_string("pool_mode")) e.pool_mode = model::parse_eplb_pool(*v);
        if (tbl.contains("extra_slots_per_rank")) {
            if (tbl.is_auto("extra_slots_per_rank")) {
                e.extra_slots_per_rank = -1;
            } else {
                const auto n = tbl.u32_or("extra_slots_per_rank", 0);
                if (n > std::numeric_limits<std::int32_t>::max())
                    throw ConfigError("extra slot count too large", "eplb.extra_slots_per_rank");
                e.extra_slots_per_rank = static_cast<std::int32_t>(n);
            }
        }
        e.slow_window_steps   = eplb_window(tbl.u32_or("slow_window_steps", e.slow_window_steps));
        e.fast_window_steps   = eplb_window(tbl.u32_or("fast_window_steps", e.fast_window_steps));
        e.window_token_budget = tbl.u64_or("window_token_budget", e.window_token_budget);
        e.step_chunk_bytes    = tbl.bytes_or("step_chunk_bytes", e.step_chunk_bytes);
        e.max_moves_per_layer = tbl.u32_or("max_moves_per_layer", e.max_moves_per_layer);
        e.roi_factor          = tbl.f64_or("roi_factor", e.roi_factor);
        if (!std::isfinite(e.roi_factor) || e.roi_factor < 0)
            throw ConfigError("expected a nonnegative ROI factor", "eplb.roi_factor");
        e.calib_cache_dir    = tbl.string_or("calib_cache_dir", e.calib_cache_dir);
        e.enable_calibration = tbl.bool_or("enable_calibration", e.enable_calibration);
    }

    // [model]
    if (const auto mt = root.table("model"); mt.valid()) {
        constexpr std::array<std::string_view, 17> kAllowedModel = {
            "artifact",           "ngram_artifact",      "model_id",           "device",
            "kv_quant",           "index_cache_quant",   "linear_state_dtype", "speculative",
            "draft_tokens",       "proposal_head",       "vision",             "comm_backend",
            "moe_backend",        "moe_decode_backend",  "moe_prefill_backend", "ep_wire",
            "ngram_placement",
        };
        mt.reject_unknown_keys(kAllowedModel);
        auto& o = out.driver.rank0_options;
        if (mt.contains("artifact")) { o.artifact_path = mt.string_or("artifact", o.artifact_path); }
        if (mt.contains("ngram_artifact")) {
            o.ngram_artifact_path = mt.string_or("ngram_artifact", o.ngram_artifact_path);
        }
        if (mt.contains("model_id")) {
            out.serving.model_id = mt.string_or("model_id", out.serving.model_id);
            o.model_id           = out.serving.model_id;
        }
        if (mt.contains("device")) {
            o.device_id = static_cast<std::int32_t>(mt.u32_or("device", static_cast<std::uint32_t>(o.device_id)));
        }
        if (mt.contains("kv_quant")) {
            o.kv_quant = model::parse_kv_quant_kind(mt.string_or("kv_quant", "fp8"));
        }
        if (mt.contains("index_cache_quant")) {
            const auto v = mt.string_or("index_cache_quant", "auto");
            if (v == "auto" || v == "AUTO" || v == "Auto") {
                o.index_cache_quant.reset();
            } else {
                o.index_cache_quant = model::parse_kv_quant_kind(v);
            }
        }
        if (mt.contains("linear_state_dtype")) {
            o.linear_state_dtype = parse_linear_state_dtype(mt.string_or("linear_state_dtype", ""));
        }
        if (mt.contains("speculative")) {
            o.speculative = model::parse_speculative_kind(mt.string_or("speculative", "none"));
        }
        if (mt.contains("draft_tokens")) {
            o.draft_tokens = mt.u32_or("draft_tokens", o.draft_tokens);
        }
        if (mt.contains("proposal_head")) {
            o.proposal_head =
                model::parse_proposal_head_mode(mt.string_or("proposal_head", "dedicated"));
        }
        if (mt.contains("ngram_placement")) {
            o.ngram_placement = model::parse_ngram_placement(mt.string_or("ngram_placement", "auto"));
        }
        if (mt.contains("vision")) { o.enable_vision = mt.bool_or("vision", o.enable_vision); }
        if (mt.contains("comm_backend")) {
            o.comm_backend = mt.string_or("comm_backend", o.comm_backend);
        }
        if (mt.contains("moe_backend")) {
            o.moe_backend = mt.string_or("moe_backend", o.moe_backend);
        }
        if (mt.contains("moe_decode_backend")) {
            o.moe_decode_backend = mt.string_or("moe_decode_backend", o.moe_decode_backend);
        }
        if (mt.contains("moe_prefill_backend")) {
            o.moe_prefill_backend = mt.string_or("moe_prefill_backend", o.moe_prefill_backend);
        }
        if (mt.contains("ep_wire")) {
            o.ep_wire_format = mt.string_or("ep_wire", o.ep_wire_format);
        }
    }

    // [memory]
    if (const auto mem = root.table("memory"); mem.valid()) {
        constexpr std::array<std::string_view, 9> kAllowedMemory = {
            "device_headroom", "device_memory_budget",   "kv_cache_budget", "min_kv_tokens",
            "host_cache_budget", "host_headroom", "expert_cache",  "vision_memory_budget",
            "media_cache",
        };
        mem.reject_unknown_keys(kAllowedMemory);
        auto& m = out.driver.rank0_options.memory;
        const auto read_optional = [&](std::string_view key, std::optional<std::size_t>& value) {
            if (mem.contains(key)) {
                value = mem.is_auto(key) ? std::nullopt : std::optional{mem.bytes_or(key, 0U)};
            }
        };
        read_optional("device_headroom", m.device_headroom);
        read_optional("host_headroom", m.host_headroom);
        read_optional("media_cache", m.media_cache_bytes);
        if (mem.contains("device_memory_budget")) {
            m.device_memory_budget = mem.bytes_or("device_memory_budget", m.device_memory_budget);
        }
        if (mem.contains("kv_cache_budget")) {
            m.kv_cache_budget = mem.bytes_or("kv_cache_budget", m.kv_cache_budget);
        }
        if (mem.contains("min_kv_tokens")) {
            m.min_kv_tokens = mem.u32_or("min_kv_tokens", m.min_kv_tokens);
        }
        if (mem.contains("host_cache_budget")) {
            if (mem.is_auto("host_cache_budget")) {
                m.host_cache_auto   = true;
                m.host_cache_budget = 0U;
            } else {
                m.host_cache_auto   = false;
                m.host_cache_budget = mem.bytes_or("host_cache_budget", m.host_cache_budget);
            }
        }
        if (mem.contains("expert_cache")) {
            if (mem.is_auto("expert_cache")) {
                m.expert_cache_auto   = true;
                m.expert_cache_budget = 0U;
            } else {
                m.expert_cache_auto   = false;
                m.expert_cache_budget = mem.bytes_or("expert_cache", m.expert_cache_budget);
            }
        }
        if (mem.contains("vision_memory_budget")) {
            m.vision_memory_budget = mem.bytes_or("vision_memory_budget", m.vision_memory_budget);
        }
    }

    // [engine]
    if (const auto et = root.table("engine"); et.valid()) {
        constexpr std::array<std::string_view, 18> kAllowedEngine = {
            "max_batch",
            "max_context",
            "prefill_chunk",
            "min_pp_chunk",
            "budget_policy",
            "itl_prefill_chunk_cap",
            "prefill_decode_credit_tokens",
            "max_prefill_decode_credit_steps",
            "max_prefill_wait_steps",
            "max_consecutive_prefill_steps",
            "graph",
            "warmup",
            "prefix_cache",
            "overlap",
            "batch_shape",
            "spec_adaptive",
            "spec_min_expand",
            "spec_max_shrink",
        };
        et.reject_unknown_keys(kAllowedEngine);
        auto& o = out.driver.rank0_options;
        if (et.contains("max_batch")) { o.max_batch_size = et.u32_or("max_batch", o.max_batch_size); }
        if (et.contains("max_context")) {
            o.max_context_tokens =
                et.is_auto("max_context") ? 0U : et.u32_or("max_context", o.max_context_tokens);
        }
        if (et.contains("prefill_chunk")) {
            o.max_prefill_tokens = et.u32_or("prefill_chunk", o.max_prefill_tokens);
        }
        if (et.contains("min_pp_chunk")) {
            out.engine_overrides.min_pp_chunk_tokens =
                et.u32_or("min_pp_chunk", out.engine_overrides.min_pp_chunk_tokens);
        }
        const auto positive = [&](std::string_view key) {
            const auto value = et.u32_or(key, 0U);
            if (value == 0U) {
                throw ConfigError(std::string(key) + " must be >= 1", "engine." + std::string(key));
            }
            return value;
        };
        if (et.contains("budget_policy")) {
            out.engine_overrides.budget_policy = parse_budget_policy(et.string_or("budget_policy", ""));
        }
        if (et.contains("itl_prefill_chunk_cap")) {
            out.engine_overrides.itl_prefill_chunk_cap = positive("itl_prefill_chunk_cap");
        }
        if (et.contains("prefill_decode_credit_tokens")) {
            out.engine_overrides.prefill_decode_credit_tokens =
                et.u32_or("prefill_decode_credit_tokens", 0U);
        }
        if (et.contains("max_prefill_decode_credit_steps")) {
            out.engine_overrides.max_prefill_decode_credit_steps =
                positive("max_prefill_decode_credit_steps");
        }
        if (et.contains("max_prefill_wait_steps")) {
            out.serving.engine.scheduler.max_prefill_wait_steps = positive("max_prefill_wait_steps");
        }
        if (et.contains("max_consecutive_prefill_steps")) {
            out.serving.engine.scheduler.max_consecutive_prefill_steps =
                positive("max_consecutive_prefill_steps");
        }
        if (et.contains("graph")) { o.enable_graph = et.bool_or("graph", o.enable_graph); }
        if (et.contains("warmup")) { o.enable_warmup = et.bool_or("warmup", o.enable_warmup); }
        if (et.contains("prefix_cache")) {
            o.enable_prefix_cache = et.bool_or("prefix_cache", o.enable_prefix_cache);
        }
        if (et.contains("overlap")) {
            o.enable_decode_overlap = et.bool_or("overlap", o.enable_decode_overlap);
        }
        if (et.contains("batch_shape")) {
            out.engine_overrides.batch_shape =
                parse_batch_shape_str(et.string_or("batch_shape", "graph-bucket"));
        }
        if (et.contains("spec_adaptive")) {
            out.engine_overrides.spec_adaptive =
                et.bool_or("spec_adaptive", out.engine_overrides.spec_adaptive);
        }
        if (et.contains("spec_min_expand")) {
            out.engine_overrides.spec_min_accept_to_expand =
                et.f64_or("spec_min_expand", out.engine_overrides.spec_min_accept_to_expand);
        }
        if (et.contains("spec_max_shrink")) {
            out.engine_overrides.spec_max_accept_to_shrink =
                et.f64_or("spec_max_shrink", out.engine_overrides.spec_max_accept_to_shrink);
        }
    }

    // [observability]
    if (const auto obs_tbl = root.table("observability"); obs_tbl.valid()) {
        constexpr std::array<std::string_view, 7> kAllowedObs = {
            "log_level",
            "log_format",
            "status_interval",
            "log_requests",
            "always_return_metrics",
            "step_timing",
            "request_ledger_capacity",
        };
        obs_tbl.reject_unknown_keys(kAllowedObs);
        if (obs_tbl.contains("log_level")) {
            out.log_level = obs_tbl.string_or("log_level", out.log_level);
        }
        if (obs_tbl.contains("log_format")) {
            out.log_format = obs_tbl.string_or("log_format", out.log_format);
        }
        if (obs_tbl.contains("status_interval")) {
            out.serving.status_log_interval_sec =
                obs_tbl.u32_or("status_interval", out.serving.status_log_interval_sec);
        }
        if (obs_tbl.contains("log_requests")) {
            out.serving.log_requests =
                obs_tbl.bool_or("log_requests", out.serving.log_requests);
        }
        if (obs_tbl.contains("always_return_metrics")) {
            out.serving.always_return_metrics =
                obs_tbl.bool_or("always_return_metrics", out.serving.always_return_metrics);
        }
        if (obs_tbl.contains("request_ledger_capacity"))
            out.serving.request_ledger_capacity = obs_tbl.u32_or("request_ledger_capacity", 512);
        if (obs_tbl.contains("step_timing")) {
            out.step_timing = obs_tbl.bool_or("step_timing", out.step_timing);
        }
    }

    // [frontend]
    if (const auto ft = root.table("frontend"); ft.valid()) {
        constexpr std::array<std::string_view, 5> kAllowedFrontend = {
            "family", "default_chat_template_kwargs", "tool_strict_level",
            "grammar_cache_size", "grammar_compiler_threads",
        };
        ft.reject_unknown_keys(kAllowedFrontend);
        if (ft.contains("family")) {
            out.family_override = ft.string_or("family", out.family_override);
        }
        if (ft.contains("default_chat_template_kwargs")) {
            out.frontend_options.default_chat_template_kwargs_json = ft.string_or(
                "default_chat_template_kwargs",
                out.frontend_options.default_chat_template_kwargs_json);
        }
        auto& opts = out.frontend_options;
        opts.grammar_cache_bytes = ft.bytes_or("grammar_cache_size", opts.grammar_cache_bytes);
        opts.grammar_compiler_threads =
            ft.u32_or("grammar_compiler_threads", opts.grammar_compiler_threads);
        if (ft.contains("tool_strict_level")) {
            out.frontend_options.tool_strict_level =
                parse_tool_strict_str(ft.string_or("tool_strict_level", "auto"));
        }
    }

    if (const auto pd_tbl = root.table("pd"); pd_tbl.valid()) {
        constexpr std::array<std::string_view, 21> kAllowedPd = {
            "transfer_backends",      "intra_node_backends", "inter_node_backends",
            "data_bind_host",         "advertised_host",     "rdma_hcas",
            "rdma_gid_index",         "rdma_traffic_class",  "rdma_sl",
            "rdma_qps_per_rail",      "staging_ring_mb",     "transfer_timeout_ms",
            "disconnect_deadline_ms", "enabled", "staging_chunk_kb", "max_concurrent_staged_lanes",
            "rdma_ctrl_srq_slots", "rdma_shared_cq_entries", "rdma_max_inflight_per_peer",
            "max_inflight_ipc_transfers", "handoff_mode",
        };
        pd_tbl.reject_unknown_keys(kAllowedPd);
        auto& pt = out.driver.rank0_options.pd_transfer;
        pt.enabled = pd_tbl.bool_or("enabled", true);
        out.pd_explicitly_disabled = !pt.enabled;
        if (pd_tbl.contains("handoff_mode")) {
            const auto mode = pd_tbl.string_or("handoff_mode", "full-state");
            if (mode == "full-state" || mode == "full_state") {
                out.driver.rank0_options.pd_handoff_mode = model::PdHandoffMode::FullState;
            } else if (mode == "encoder-bridge" || mode == "encoder_bridge") {
                out.driver.rank0_options.pd_handoff_mode = model::PdHandoffMode::EncoderBridge;
            } else {
                throw ConfigError("invalid pd.handoff_mode '" + mode +
                                      "' (expected: full-state | encoder-bridge)",
                                  "pd.handoff_mode");
            }
        }
        pt.staging_chunk_kb = pd_tbl.u32_or("staging_chunk_kb", pt.staging_chunk_kb);
        pt.max_concurrent_staged_lanes = pd_tbl.u32_or("max_concurrent_staged_lanes", pt.max_concurrent_staged_lanes);
        pt.rdma_ctrl_srq_slots = pd_tbl.u32_or("rdma_ctrl_srq_slots", pt.rdma_ctrl_srq_slots);
        pt.rdma_shared_cq_entries = pd_tbl.u32_or("rdma_shared_cq_entries", pt.rdma_shared_cq_entries);
        pt.rdma_max_inflight_per_peer = pd_tbl.u32_or("rdma_max_inflight_per_peer", pt.rdma_max_inflight_per_peer);
        pt.max_inflight_ipc_transfers = pd_tbl.u32_or("max_inflight_ipc_transfers", pt.max_inflight_ipc_transfers);
        if (pd_tbl.contains("transfer_backends")) {
            pt.transfer_backends = pd_tbl.string_array("transfer_backends");
        }
        if (pd_tbl.contains("intra_node_backends")) {
            pt.intra_node_backends = pd_tbl.string_array("intra_node_backends");
        }
        if (pd_tbl.contains("inter_node_backends")) {
            pt.inter_node_backends = pd_tbl.string_array("inter_node_backends");
        }
        if (pd_tbl.contains("rdma_hcas")) { pt.rdma_hcas = pd_tbl.string_array("rdma_hcas"); }
        if (pd_tbl.contains("data_bind_host")) {
            pt.data_bind_host = pd_tbl.string_or("data_bind_host", pt.data_bind_host);
        }
        if (pd_tbl.contains("advertised_host")) {
            pt.advertised_host = pd_tbl.string_or("advertised_host", pt.advertised_host);
        }
        if (const auto v = pd_tbl.try_i64("rdma_gid_index"); v.has_value()) {
            pt.rdma_gid_index = static_cast<int>(*v);
        }
        if (pd_tbl.contains("rdma_traffic_class")) {
            const std::uint32_t tc = pd_tbl.u32_or("rdma_traffic_class", pt.rdma_traffic_class);
            if (tc > std::numeric_limits<std::uint8_t>::max()) {
                throw ConfigError("pd.rdma_traffic_class out of range [0, 255]: " +
                                      std::to_string(tc),
                                  "pd.rdma_traffic_class");
            }
            pt.rdma_traffic_class = static_cast<std::uint8_t>(tc);
        }
        if (pd_tbl.contains("rdma_sl")) {
            const std::uint32_t sl = pd_tbl.u32_or("rdma_sl", pt.rdma_sl);
            if (sl > std::numeric_limits<std::uint8_t>::max()) {
                throw ConfigError("pd.rdma_sl out of range [0, 255]: " + std::to_string(sl),
                                  "pd.rdma_sl");
            }
            pt.rdma_sl = static_cast<std::uint8_t>(sl);
        }
        if (pd_tbl.contains("rdma_qps_per_rail")) {
            pt.rdma_qps_per_rail = pd_tbl.u32_or("rdma_qps_per_rail", pt.rdma_qps_per_rail);
        }
        if (pd_tbl.contains("staging_ring_mb")) {
            pt.staging_ring_mb = pd_tbl.u32_or("staging_ring_mb", pt.staging_ring_mb);
        }
        if (pd_tbl.contains("transfer_timeout_ms")) {
            pt.transfer_timeout_ms = pd_tbl.u32_or("transfer_timeout_ms", pt.transfer_timeout_ms);
        }
        if (pd_tbl.contains("disconnect_deadline_ms")) {
            pt.disconnect_deadline_ms =
                pd_tbl.u32_or("disconnect_deadline_ms", pt.disconnect_deadline_ms);
        }
    }

    // Optional distributed / topology sections ([cluster], [parallel], [node_defaults], [[nodes]], topology_file)
    const bool has_dist_sections = root.contains("topology_file") || root.contains("cluster") ||
                                   root.contains("node_defaults") || root.contains("nodes") ||
                                   (out.driver.deployment && root.contains("parallel"));
    if (const auto pt = root.table("parallel"); pt.valid()) {
        out.ranks_per_node_explicit |= pt.contains("ranks_per_node");
        // A bare parallel table sets the same local geometry as the CLI.
        if (!has_dist_sections)
            distributed::parse_parallel_table(pt, out.driver.rank0_options.parallel);
    }
    if (has_dist_sections) {
        if (!out.driver.deployment.has_value()) {
            out.driver.deployment = distributed::DeploymentConfig{};
        }
        auto& dcfg = *out.driver.deployment;
        distributed::parse_deployment_sections(root, dcfg, base_dir, false);
        out.ranks_per_node_explicit |= dcfg.ranks_per_node_explicit;
        out.driver.rank0_options.parallel = dcfg.parallel;
        if (!dcfg.comm_policy.backend_name.empty() &&
            (out.driver.rank0_options.comm_backend.empty() ||
             out.driver.rank0_options.comm_backend == "auto")) {
            out.driver.rank0_options.comm_backend = dcfg.comm_policy.backend_name;
        }
        if (!dcfg.master_host.empty()) { out.driver.bootstrap_host = dcfg.master_host; }
        if (!dcfg.bootstrap_bind_host.empty()) {
            out.driver.bootstrap_bind_host = dcfg.bootstrap_bind_host;
        }
        if (dcfg.bootstrap_port != 0U) { out.driver.bootstrap_port = dcfg.bootstrap_port; }
        if (dcfg.control_mux_port != 0U) { out.driver.control_mux_port = dcfg.control_mux_port; }
        if (dcfg.bootstrap_timeout_ms > 0U) {
            out.driver.connect_timeout_ms = static_cast<int>(dcfg.bootstrap_timeout_ms);
        }
        if (!dcfg.worker_binary.empty()) { out.driver.worker_binary = dcfg.worker_binary; }
    }
}

} // namespace

void parse_serve_toml(std::string_view toml_text, ServeLaunchConfig& out,
                      const std::filesystem::path& base_dir) {
    const auto root = config::ConfigNode::parse_toml(toml_text);
    parse_serve_root(root, out, base_dir);
}

void load_serve_toml(const std::filesystem::path& path, ServeLaunchConfig& out) {
    const auto root = config::ConfigNode::load_file(path);
    parse_serve_root(root, out, path.parent_path());
}

void apply_deployment_config(distributed::DeploymentConfig dep, ServeLaunchConfig& launch) {
    launch.ranks_per_node_explicit |= dep.ranks_per_node_explicit;
    if (dep.has_parallel) { launch.driver.rank0_options.parallel = dep.parallel; }
    if (!dep.comm_policy.backend_name.empty() &&
        (launch.driver.rank0_options.comm_backend.empty() ||
         launch.driver.rank0_options.comm_backend == "auto")) {
        launch.driver.rank0_options.comm_backend = dep.comm_policy.backend_name;
    }
    if (!dep.master_host.empty()) { launch.driver.bootstrap_host = dep.master_host; }
    if (!dep.bootstrap_bind_host.empty()) {
        launch.driver.bootstrap_bind_host = dep.bootstrap_bind_host;
    }
    if (dep.bootstrap_port != 0U) { launch.driver.bootstrap_port = dep.bootstrap_port; }
    if (dep.control_mux_port != 0U) { launch.driver.control_mux_port = dep.control_mux_port; }
    if (dep.bootstrap_timeout_ms > 0U) {
        launch.driver.connect_timeout_ms = static_cast<int>(dep.bootstrap_timeout_ms);
    }
    if (!dep.worker_binary.empty()) { launch.driver.worker_binary = dep.worker_binary; }
    launch.driver.deployment = std::move(dep);
}

void apply_deployment_toml(const std::filesystem::path& path, ServeLaunchConfig& launch) {
    apply_deployment_config(distributed::load_deployment_toml(path), launch);
}

void validate_serve_launch_config(const ServeLaunchConfig& launch) {
    const auto role = launch.engine_overrides.initial_role;
    if ((role == ServingRole::PrefillOnly || role == ServingRole::DecodeOnly) &&
        launch.pd_explicitly_disabled) {
        throw ConfigError("prefill/decode requires PD, conflicts with [pd] enabled=false",
                          "pd.enabled");
    }
    if (role == ServingRole::Unified &&
        launch.driver.rank0_options.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
        throw ConfigError("pd.handoff_mode=encoder-bridge is invalid under role=unified",
                          "pd.handoff_mode");
    }
}

std::string format_effective_config_summary(const ServeLaunchConfig& cfg,
                                            const model::ExecutionTopology& topo) {
    const auto& o = cfg.driver.rank0_options;
    const auto& p = topo.config;
    std::ostringstream oss;
    oss << "=== Effective ninfer-serve Configuration ===\n";
    oss << "  server:   " << cfg.serving.http.bind_host << ":" << cfg.serving.http.port
        << "  instance=" << cfg.serving.instance_id
        << "  role=" << (cfg.engine_overrides.initial_role == ServingRole::PrefillOnly
                             ? "prefill"
                             : (cfg.engine_overrides.initial_role == ServingRole::DecodeOnly
                                    ? "decode"
                                    : "unified"))
        << "  frontend_threads=" << cfg.serving.frontend_threads
        << "  log_level=" << cfg.log_level << "\n";
    oss << "  model:    id=" << cfg.serving.model_id << "  artifact=" << o.artifact_path;
    if (!o.ngram_artifact_path.empty()) { oss << "  ngram_artifact=" << o.ngram_artifact_path; }
    oss << "\n";
    oss << "  quant:    kv_quant=" << model::kv_quant_kind_name(o.kv_quant)
        << "  index_cache_quant="
        << (o.index_cache_quant ? std::string(model::kv_quant_kind_name(*o.index_cache_quant))
                                : std::string("auto"))
        << "  linear_state_dtype=" << (o.linear_state_dtype == DType::BF16 ? "bf16" : "fp32")
        << "  ngram_placement=" << model::ngram_placement_name(o.ngram_placement)
        << "  proposal_head=" << model::proposal_head_mode_name(o.proposal_head)
        << "  speculative=" << model::speculative_kind_name(o.speculative) << "(K=" << o.draft_tokens
        << ")"
        << "  vision=" << (o.enable_vision ? "on" : "off") << "\n";
    auto scheduler = cfg.serving.engine.scheduler;
    apply_engine_overrides(scheduler, cfg.engine_overrides);
    oss << "  engine:   max_batch=" << o.max_batch_size
        << "  max_context="
        << (o.max_context_tokens == 0U ? std::string("auto") : std::to_string(o.max_context_tokens))
        << "  prefill_chunk=" << o.max_prefill_tokens
        << "  min_pp_chunk=" << scheduler.min_pp_chunk_tokens
        << "  budget_policy=" << budget_policy_name(scheduler.budget)
        << "  itl_prefill_chunk_cap=" << scheduler.itl_prefill_chunk_cap
        << "  prefill_decode_credit_tokens=" << scheduler.prefill_decode_credit_tokens
        << "  max_prefill_decode_credit_steps=" << scheduler.max_prefill_decode_credit_steps
        << "  max_prefill_wait=" << scheduler.max_prefill_wait_steps
        << "  max_consec_prefill=" << scheduler.max_consecutive_prefill_steps
        << "  graph=" << (o.enable_graph ? "on" : "off")
        << "  warmup=" << (o.enable_warmup ? "on" : "off")
        << "  overlap=" << (o.enable_decode_overlap ? "on" : "off")
        << "  prefix_cache=" << (o.enable_prefix_cache ? "on" : "off") << "\n";
    if (o.eplb.mode != eplb::EplbMode::Off) {
        oss << "  eplb=" << model::eplb_mode_name(o.eplb.mode)
            << "  pool=" << model::eplb_pool_name(o.eplb.resolve_pool_mode(o.serving_role))
            << "  extra_slots_per_rank=" << o.eplb.resolved_extra_slots(o.serving_role)
            << "  calibration=" << (o.eplb.enable_calibration ? "on" : "off") << "\n";
    }
    const auto& m = o.memory;
    const auto format_optional = [](std::optional<std::size_t> bytes) {
        if (!bytes) return std::string("auto");
        if (*bytes % (1U << 20)) return std::to_string(*bytes) + "B";
        return std::to_string(*bytes >> 20) + "MiB";
    };
    oss << "  frontend: grammar_cache_size=" << format_optional(cfg.frontend_options.grammar_cache_bytes)
        << "  grammar_compiler_threads=" << resolve_grammar_threads(cfg.frontend_options) << "\n";
    oss << "  memory:   device_headroom=" << format_optional(m.device_headroom)
        << "  host_headroom=" << format_optional(m.host_headroom)
        << "  device_memory_budget="
        << (m.device_memory_budget > 0U ? (std::to_string(m.device_memory_budget >> 20) + "MiB") : std::string("auto"))
        << "  kv_cache_budget="
        << (m.kv_cache_budget > 0U ? (std::to_string(m.kv_cache_budget >> 20) + "MiB") : std::string("auto"))
        << "  min_kv_tokens=" << m.min_kv_tokens
        << "  host_cache_budget="
        << (m.host_cache_auto ? std::string("auto")
                              : (m.host_cache_budget > 0U ? (std::to_string(m.host_cache_budget >> 20) + "MiB")
                                                          : std::string("off")))
        << "  expert_cache="
        << (m.expert_cache_auto ? std::string("auto")
                                : (m.expert_cache_budget > 0U ? (std::to_string(m.expert_cache_budget >> 20) + "MiB")
                                                              : std::string("off")))
        << "  vision_memory_budget=" << format_optional(m.vision_memory_budget)
        << "  media_cache=" << format_optional(m.media_cache_bytes) << "\n";
    if (topo.world_size() == 1) oss << "  device:   " << topo.rank(0).device_id << "\n";
    oss << "  parallel: world=" << topo.world_size() << "  dp=" << p.dp_size
        << " pp=" << p.pp_size << " pcp=" << p.pcp_size << " tp=" << p.tp_size
        << " dcp=" << p.dcp_size << " sp=" << p.sp_size
        << " ep=" << p.ep_size << " etp=" << p.etp_size << " vocab_tp=" << p.vocab_tp_size
        << "  comm=" << o.comm_backend << "  moe=" << o.moe_backend << "\n";
    const auto& pd_cfg = o.pd_transfer;
    if (pd_cfg.enabled || cfg.engine_overrides.initial_role != ServingRole::Unified ||
        !pd_cfg.rdma_hcas.empty()) {
        auto join_csv = [](const std::vector<std::string>& items) {
            std::string s;
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i) s.push_back(',');
                s += items[i];
            }
            return s;
        };
        const char* pool_role_str =
            (pd_cfg.pool_role == model::PdPoolRole::PrefillOnly)
                ? "prefill"
                : (pd_cfg.pool_role == model::PdPoolRole::DecodeOnly ? "decode" : "bidirectional");
        const char* handoff_mode_str =
            (o.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) ? "encoder-bridge"
                                                                       : "full-state";
        oss << "  pd:       enabled=" << (pd_cfg.enabled ? "on" : "off")
            << "  pool_role=" << pool_role_str
            << "  handoff_mode=" << handoff_mode_str;
        if (!pd_cfg.transfer_backends.empty()) {
            oss << "  backends=" << join_csv(pd_cfg.transfer_backends);
        }
        if (!pd_cfg.intra_node_backends.empty()) {
            oss << "  intra=" << join_csv(pd_cfg.intra_node_backends);
        }
        if (!pd_cfg.inter_node_backends.empty()) {
            oss << "  inter=" << join_csv(pd_cfg.inter_node_backends);
        }
        if (!pd_cfg.data_bind_host.empty()) { oss << "  data_host=" << pd_cfg.data_bind_host; }
        if (!pd_cfg.advertised_host.empty()) {
            oss << "  advertise_host=" << pd_cfg.advertised_host;
        }
        if (!pd_cfg.rdma_hcas.empty()) { oss << "  rdma_hcas=" << join_csv(pd_cfg.rdma_hcas); }
        oss << "  staging="
            << (pd_cfg.staging_ring_mb > 0U
                    ? (std::to_string(pd_cfg.staging_ring_mb) + "MiB")
                    : std::string("auto"))
            << "  chunk=" << pd_cfg.staging_chunk_kb << "KiB"
            << "  lanes="
            << (pd_cfg.max_concurrent_staged_lanes > 0U
                    ? std::to_string(pd_cfg.max_concurrent_staged_lanes)
                    : std::string("auto"))
            << "\n";
    }
    if (!p.stage_layers.empty()) {
        oss << "  stages:   ";
        for (std::size_t i = 0; i < p.stage_layers.size(); ++i) {
            if (i > 0U) oss << ", ";
            oss << "S" << i << "=[" << p.stage_layers[i].begin << "," << p.stage_layers[i].end
                << ")";
        }
        oss << "\n";
    }
    if (topo.world_size() > 1U) {
        const auto lkind = cfg.driver.deployment.has_value()
                               ? distributed::cluster_launcher_kind_name(cfg.driver.deployment->launcher)
                               : (cfg.driver.external_node_proxies.empty() ? "local" : "external");
        oss << "  cluster:  launcher=" << lkind
            << "  bootstrap=" << cfg.driver.bootstrap_host << ":" << cfg.driver.bootstrap_port
            << "  control_port=" << cfg.driver.control_mux_port << "\n";
        if (cfg.driver.deployment.has_value() && !cfg.driver.deployment->nodes.empty()) {
            for (const auto& n : cfg.driver.deployment->nodes) {
                oss << "    node[" << n.node_id << "]: host=" << n.host
                    << " clique=" << n.clique_id << " domain=" << n.domain_id
                    << " local=" << (n.is_local ? "yes" : "no") << " devices=[";
                for (std::size_t i = 0; i < n.device_ids.size(); ++i) {
                    if (i > 0U) oss << ",";
                    oss << n.device_ids[i];
                }
                oss << "]";
                if (!n.numa_nodes.empty()) {
                    oss << " numa=[";
                    for (std::size_t i = 0; i < n.numa_nodes.size(); ++i) {
                        if (i > 0U) oss << ",";
                        oss << n.numa_nodes[i];
                    }
                    oss << "]";
                }
                if (!n.artifact_path.empty()) { oss << " artifact=" << n.artifact_path; }
                if (!n.ngram_artifact_path.empty()) {
                    oss << " ngram_artifact=" << n.ngram_artifact_path;
                }
                if (!n.worker_binary.empty()) { oss << " bin=" << n.worker_binary; }
                const auto eff_env = n.effective_env();
                if (!eff_env.empty()) {
                    oss << " env={";
                    for (std::size_t i = 0; i < eff_env.size(); ++i) {
                        if (i > 0U) oss << ", ";
                        oss << eff_env[i].first << "=" << eff_env[i].second;
                    }
                    oss << "}";
                }
                oss << "\n";
            }
        } else if (cfg.driver.deployment.has_value() &&
                   cfg.driver.deployment->expected_nodes > 0U) {
            oss << "    external_rendezvous: expected_nodes="
                << cfg.driver.deployment->expected_nodes << " (dynamic pod IP via Bootstrap)\n";
        }
    }
    return oss.str();
}

} // namespace ninfer::runtime
