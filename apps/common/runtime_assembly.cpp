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

#include "ninfer/core/config.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/error.h"
#include <array>
#include <sstream>
#include <cctype>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::runtime {
namespace {

bool parse_bool_flag(std::string_view v) {
    return v == "1" || v == "true" || v == "on" || v == "yes";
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
        const auto beg = static_cast<std::uint32_t>(std::stoul(std::string(part.substr(0, colon))));
        const auto end = static_cast<std::uint32_t>(std::stoul(std::string(part.substr(colon + 1))));
        out.push_back(model::StageLayerRange{beg, end});
        p = comma + 1;
    }
    return out;
}

} // namespace

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, []() {
#ifdef NINFER_HAS_MODEL_QWEN3_5
        models::qwen3_5::register_qwen3_5_model();
#endif
#ifdef NINFER_HAS_MODEL_QWEN4
        models::qwen4::register_qwen4_model();
#endif
    });
}

std::string detect_artifact_architecture(const std::string& artifact_path) {
    if (artifact_path.empty()) {
        throw std::invalid_argument("detect_artifact_architecture: empty artifact_path");
    }
    artifact::Reader reader(artifact_path);
    const auto& dir = reader.directory();
    const auto it   = dir.components.find("text");
    if (it == dir.components.end()) {
        throw std::invalid_argument("artifact missing 'text' component: " + artifact_path);
    }
    const auto cfg = it->second.config;
    if (auto mt = cfg.find("model_type"); mt.valid() && mt.is_string()) {
        const auto s = mt.as_string();
        if (s == "qwen3_5_text" || s == "qwen3_5_moe_text") { return "qwen3_5"; }
        if (s == "qwen4_text" || s == "qwen4" || s == "qwen4_moe_text" || s == "qwen4_moe" ||
            s == "qwen4_exp_text" || s == "qwen4_exp") {
            return "qwen4";
        }
    }
    if (auto archs = cfg.find("architectures"); archs.valid() && archs.is_array()) {
        for (const auto a : archs.array()) {
            if (!a.is_string()) { continue; }
            const auto s = a.as_string();
            if (s == "Qwen3_5ForCausalLM" || s == "Qwen3_5MoeForCausalLM") { return "qwen3_5"; }
            if (s == "Qwen4ForCausalLM" || s == "Qwen4ForConditionalGeneration" ||
                s == "Qwen4MoeForCausalLM" || s == "Qwen4MoeForConditionalGeneration" ||
                s == "Qwen4ExpForCausalLM" || s == "Qwen4ExpForConditionalGeneration") {
                return "qwen4";
            }
        }
    }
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
    register_builtin_models();
    if (artifact_path.empty()) { return; }
    const std::string arch = detect_artifact_architecture(artifact_path);
    const auto* factory    = model::ModelRegistry::instance().find(arch);
    if (factory == nullptr) {
        throw std::runtime_error("no registered model factory for architecture '" + arch + "'");
    }
    factory->normalize_parallel_config(artifact_path, parallel);
}

model::ExecutionTopology resolve_launch_topology(distributed::DistributedDriverConfig& driver,
                                                  bool cli_device) {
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
    if (driver.deployment) {
        driver.deployment->parallel = p;
        return distributed::build_deployment_topology(*driver.deployment);
    }
    return model::build_topology(p);
}

std::unique_ptr<model::ModelInstance> load_model_instance(const model::ModelLoadOptions& options) {
    register_builtin_models();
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
    eng.adp_size              = desc.topology.config.adp_size;
    eng.model_spec            = desc.model_spec;

    const auto& rid                           = desc.topology.rank(desc.rank);
    eng.context_config.device_arena_bytes     = desc.zone3_device_bytes;
    eng.context_config.host_arena_bytes       = desc.zone3_host_bytes;
    eng.context_config.shared_physical_memory = desc.shared_physical_memory;
    eng.context_config.max_active_seqs        = desc.max_active_seqs;
    eng.context_config.cp_rank                = rid.kv_cp.rank;
    eng.context_config.cp_size                = rid.kv_cp.size;

    eng.scheduler.batch_shape                      = overrides.batch_shape;
    eng.scheduler.max_prefill_tokens_per_step      = desc.max_prefill_tokens;
    eng.scheduler.min_pp_chunk_tokens              = overrides.min_pp_chunk_tokens;
    eng.scheduler.max_batch_size                   = desc.model_spec.max_batch_size;
    eng.scheduler.speculative.enabled              = desc.speculative_enabled;
    eng.scheduler.speculative.max_draft_tokens     = desc.draft_tokens;
    if (overrides.spec_adaptive) {
        eng.scheduler.speculative.min_accept_to_expand = overrides.spec_min_accept_to_expand;
        eng.scheduler.speculative.max_accept_to_shrink = overrides.spec_max_accept_to_shrink;
    } else {
        eng.scheduler.speculative.min_accept_to_expand = 0.0;
        eng.scheduler.speculative.max_accept_to_shrink = -1.0;
    }
    return eng;
}

std::unique_ptr<frontend::TextFrontend>
build_text_frontend(const model::ModelRuntimeDescriptor& desc, std::string_view model_id_override,
                    std::string_view family_override, const FrontendRuntimeOptions& opts) {
    const std::string_view fam =
        family_override.empty() ? std::string_view(desc.frontend_family) : family_override;
    const auto proto = (fam == "qwen")
                           ? frontend::detect_qwen_chat_protocol(
                                 desc.text_resources.tokenizer_config_json)
                           : frontend::QwenChatProtocol::Legacy;
    auto tok = std::make_shared<text::Tokenizer>(text::TokenizerResources{
        desc.text_resources.tokenizer_json,
        desc.text_resources.tokenizer_config_json,
        frontend::qwen_visible_added_tokens(proto),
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

    if (fam == "generic") { return frontend::make_generic_text_frontend(std::move(fcfg)); }
    return frontend::make_qwen_text_frontend(std::move(fcfg));
}

std::unique_ptr<text::GrammarCompiler>
build_grammar_compiler(const model::ModelRuntimeDescriptor& desc) {
    const auto proto = (desc.frontend_family == "qwen")
                           ? frontend::detect_qwen_chat_protocol(
                                 desc.text_resources.tokenizer_config_json)
                           : frontend::QwenChatProtocol::Legacy;
    text::Tokenizer tok(text::TokenizerResources{
        desc.text_resources.tokenizer_json,
        desc.text_resources.tokenizer_config_json,
        frontend::qwen_visible_added_tokens(proto),
    });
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
    return std::make_unique<text::GrammarCompiler>(std::move(vocab),
                                                   desc.text_resources.eos_token_ids,
                                                   std::size_t{64} << 20, 2U);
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
    return [mm](const protocol::CanonicalRequest&, frontend::PreparedPrompt& prepared,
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
        std::vector<model::MediaPlaceholder> placeholders;
        placeholders.reserve(prepared.media_placeholders.size());
        for (const auto& mp : prepared.media_placeholders) {
            placeholders.push_back(model::MediaPlaceholder{
                mp.byte_begin, mp.byte_end, mp.media_index, mp.is_video});
        }
        auto* prep = media::VisionPreparation::current();
        model::MultimodalExpandInput exp_in{
            .rendered_prompt          = prepared.rendered_prompt,
            .media                    = inputs,
            .literal_spans            = prepared.literal_spans,
            .placeholders             = placeholders,
            .semantic_byte_boundaries = prepared.semantic_byte_boundaries,
            .segment_boundaries       = prepared.segment_boundaries,
            .count_only               = prep && prep->count_only,
        };
        auto res                = mm->expand(exp_in);
        prepared.token_ids      = std::move(res.expanded_tokens);
        prepared.mm_tags        = std::move(res.mm_tags);
        prepared.tokenized      = true;
        if (res.semantic_token_boundaries.size() != prepared.semantic_boundary_roles.size()) {
            throw std::invalid_argument("media expansion lost semantic boundaries");
        }
        prepared.semantic_boundaries.clear();
        for (std::size_t j = 0; j < res.semantic_token_boundaries.size(); ++j) {
            const bool is_sys = (j == 0 && prepared.semantic_boundary_roles[j] == "system");
            prepared.semantic_boundaries.push_back(frontend::SemanticBoundary{
                res.semantic_token_boundaries[j], prepared.semantic_boundary_roles[j], is_sys});
        }
        rspec.multimodal_slices     = std::move(res.slices);
        rspec.mrope                 = res.mrope;
        rspec.multimodal_host_guard = std::move(res.host_guard);
    };
}

bool parse_model_load_cli_arg(int& i, int argc, char** argv, model::ModelLoadOptions& opt) {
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
        opt.device_id = std::stoi(std::string(next()));
        return true;
    }
    if (arg == "--kv-quant" || arg == "--kv-dtype") {
        opt.kv_quant = model::parse_kv_quant_kind(next());
        return true;
    }
    if (arg == "--gdn-state-dtype") {
        const auto s        = next();
        opt.gdn_state_dtype = (s == "bf16" || s == "BF16") ? DType::BF16 : DType::FP32;
        return true;
    }
    auto is_auto_tok = [](std::string_view v) {
        return v == "auto" || v == "AUTO" || v == "Auto";
    };
    if (arg == "--max-context") {
        const auto v           = next();
        opt.max_context_tokens = is_auto_tok(v)
                                     ? 0U
                                     : static_cast<std::uint32_t>(std::stoul(std::string(v)));
        return true;
    }
    if (arg == "--max-batch") {
        opt.max_batch_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--prefill-chunk") {
        opt.max_prefill_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--speculative") {
        opt.speculative = model::parse_speculative_kind(next());
        return true;
    }
    if (arg == "--draft-tokens") {
        opt.draft_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--proposal-head") {
        opt.proposal_head = model::parse_proposal_head_mode(next());
        return true;
    }
    if (arg == "--ple-placement") {
        opt.ngram_placement = model::parse_ngram_placement(next());
        return true;
    }
    if (arg == "--vision") {
        opt.enable_vision = parse_bool_flag(next());
        return true;
    }
    if (arg == "--graph" || arg == "--cuda-graph") {
        opt.enable_graph = parse_bool_flag(next());
        return true;
    }
    if (arg == "--warmup") {
        opt.enable_warmup = parse_bool_flag(next());
        return true;
    }
    if (arg == "--prefix-reuse" || arg == "--prefix-cache") {
        opt.enable_prefix_cache = parse_bool_flag(next());
        return true;
    }
    if (arg == "--overlap") {
        opt.enable_decode_overlap = parse_bool_flag(next());
        return true;
    }
    if (arg == "--gpu-memory-utilization") {
        throw std::invalid_argument(
            "--gpu-memory-utilization was removed; use --device-headroom or --gpu-memory-budget");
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
    if (arg == "--gpu-memory-budget") {
        opt.memory.gpu_memory_budget = config::parse_byte_size(next());
        return true;
    }
    if (arg == "--kv-cache-budget") {
        opt.memory.kv_cache_budget = config::parse_byte_size(next());
        return true;
    }
    if (arg == "--min-kv-tokens") {
        opt.memory.min_kv_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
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
        opt.parallel.dp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--pp") {
        opt.parallel.pp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--pcp") {
        opt.parallel.pcp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--tp") {
        opt.parallel.tp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--adp") {
        opt.parallel.adp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--dcp") {
        opt.parallel.dcp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--sp") {
        opt.parallel.sp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--ep") {
        opt.parallel.ep_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--etp") {
        opt.parallel.etp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--vocab-tp") {
        opt.parallel.vocab_tp_size = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--ranks-per-node") {
        opt.parallel.ranks_per_node = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        return true;
    }
    if (arg == "--ranks-per-clique") {
        opt.parallel.ranks_per_clique = static_cast<std::uint32_t>(std::stoul(std::string(next())));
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
                    vals[k] = static_cast<std::uint32_t>(
                        std::stoul(std::string(item.substr(ipos, colon - ipos))));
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
                opt.parallel.rank_device_ids.push_back(static_cast<std::uint32_t>(
                    std::stoul(std::string(spec.substr(pos, comma - pos)))));
            }
            pos = (comma < spec.size()) ? (comma + 1) : spec.size();
        }
        return true;
    }
    if (arg == "--stage-layers") {
        opt.parallel.stage_layers = parse_stage_layers(next());
        return true;
    }
    if (arg == "--rdma-dev") {
        const std::string devs(next());
        ::setenv("NINFER_ROCE_HCAS", devs.c_str(), 1);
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
    constexpr std::array<std::string_view, 23> kAllowedRoot = {
        "topology_file", "log_level",           "log_format", "family",
        "instance_id",   "numeric_instance_id", "model_id",   "frontend_threads",
        "artifact",      "role",                "server",     "http",
        "model",         "memory",              "engine",     "frontend",
        "parallel",      "cluster",             "node_defaults", "nodes",
        "comm_backend",  "pd",                  "observability",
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
        out.serving.frontend_threads =
            root.u32_or("frontend_threads", out.serving.frontend_threads);
    }
    if (root.contains("artifact")) {
        out.driver.rank0_options.artifact_path =
            root.string_or("artifact", out.driver.rank0_options.artifact_path);
    }
    if (root.contains("role")) {
        out.engine_overrides.initial_role =
            parse_serving_role_str(root.string_or("role", "unified"));
    }

    // [http] / [server]
    auto parse_server_table = [&](const config::ConfigNode& tbl) {
        constexpr std::array<std::string_view, 10> kAllowedServer = {
            "host",        "bind_host",           "port",     "io_threads",
            "frontend_threads", "role",           "instance_id", "numeric_instance_id",
            "log_level",   "family",
        };
        tbl.reject_unknown_keys(kAllowedServer);
        if (tbl.contains("host")) {
            out.serving.http.bind_host = tbl.string_or("host", out.serving.http.bind_host);
        }
        if (tbl.contains("bind_host")) {
            out.serving.http.bind_host = tbl.string_or("bind_host", out.serving.http.bind_host);
        }
        if (tbl.contains("port")) {
            out.serving.http.port =
                static_cast<std::uint16_t>(tbl.u32_or("port", out.serving.http.port));
        }
        if (tbl.contains("io_threads")) {
            out.serving.http.io_threads = tbl.u32_or("io_threads", out.serving.http.io_threads);
        }
        if (tbl.contains("frontend_threads")) {
            out.serving.frontend_threads =
                tbl.u32_or("frontend_threads", out.serving.frontend_threads);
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
    };
    if (const auto ht = root.table("http"); ht.valid()) { parse_server_table(ht); }
    if (const auto st = root.table("server"); st.valid()) { parse_server_table(st); }

    // [model]
    if (const auto mt = root.table("model"); mt.valid()) {
        constexpr std::array<std::string_view, 15> kAllowedModel = {
            "artifact",        "model_id",           "device",              "kv_quant",
            "gdn_state_dtype", "speculative",        "draft_tokens",        "proposal_head",
            "vision",          "comm_backend",       "moe_backend",         "moe_decode_backend",
            "moe_prefill_backend", "ep_wire",        "ple_placement",
        };
        mt.reject_unknown_keys(kAllowedModel);
        auto& o = out.driver.rank0_options;
        if (mt.contains("artifact")) { o.artifact_path = mt.string_or("artifact", o.artifact_path); }
        if (mt.contains("model_id")) {
            out.serving.model_id = mt.string_or("model_id", out.serving.model_id);
            o.model_id           = out.serving.model_id;
        }
        if (mt.contains("device")) {
            o.device_id = static_cast<std::int32_t>(mt.u32_or("device", static_cast<std::uint32_t>(o.device_id)));
        }
        if (mt.contains("kv_quant")) {
            o.kv_quant = model::parse_kv_quant_kind(mt.string_or("kv_quant", "int8"));
        }
        if (mt.contains("gdn_state_dtype")) {
            const auto ds     = mt.string_or("gdn_state_dtype", "fp32");
            o.gdn_state_dtype = (ds == "bf16" || ds == "BF16") ? DType::BF16 : DType::FP32;
        }
        if (mt.contains("speculative")) {
            o.speculative = model::parse_speculative_kind(mt.string_or("speculative", "none"));
        }
        if (mt.contains("draft_tokens")) {
            o.draft_tokens = mt.u32_or("draft_tokens", o.draft_tokens);
        }
        if (mt.contains("proposal_head")) {
            o.proposal_head =
                model::parse_proposal_head_mode(mt.string_or("proposal_head", "optimized"));
        }
        if (mt.contains("ple_placement")) {
            o.ngram_placement = model::parse_ngram_placement(mt.string_or("ple_placement", "auto"));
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
            "device_headroom", "gpu_budget",   "kv_cache_budget", "min_kv_tokens",
            "host_cache_budget", "host_headroom", "expert_cache",  "vision_budget",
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
        if (mem.contains("gpu_budget")) {
            m.gpu_memory_budget = mem.bytes_or("gpu_budget", m.gpu_memory_budget);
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
        if (mem.contains("vision_budget")) {
            m.vision_memory_budget = mem.bytes_or("vision_budget", m.vision_memory_budget);
        }
    }

    // [engine]
    if (const auto et = root.table("engine"); et.valid()) {
        constexpr std::array<std::string_view, 12> kAllowedEngine = {
            "max_batch",     "max_context",     "prefill_chunk",  "min_pp_chunk",
            "graph",         "warmup",          "prefix_cache",   "overlap",
            "batch_shape",   "spec_adaptive",   "spec_min_expand", "spec_max_shrink",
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
        constexpr std::array<std::string_view, 5> kAllowedObs = {
            "log_level", "log_format", "status_interval", "log_requests", "always_return_metrics",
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
    }

    // [frontend]
    if (const auto ft = root.table("frontend"); ft.valid()) {
        constexpr std::array<std::string_view, 3> kAllowedFrontend = {
            "family", "default_chat_template_kwargs", "tool_strict_level",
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
        if (ft.contains("tool_strict_level")) {
            out.frontend_options.tool_strict_level =
                parse_tool_strict_str(ft.string_or("tool_strict_level", "auto"));
        }
    }

    if (const auto pd_tbl = root.table("pd"); pd_tbl.valid()) {
        constexpr std::array<std::string_view, 20> kAllowedPd = {
            "transfer_backends",      "intra_node_backends", "inter_node_backends",
            "data_bind_host",         "advertised_host",     "rdma_hcas",
            "rdma_gid_index",         "rdma_traffic_class",  "rdma_sl",
            "rdma_qps_per_rail",      "staging_ring_mb",     "transfer_timeout_ms",
            "disconnect_deadline_ms", "enabled", "staging_chunk_kb", "max_concurrent_staged_lanes",
            "rdma_ctrl_srq_slots", "rdma_shared_cq_entries", "rdma_max_inflight_per_peer",
            "max_inflight_ipc_transfers",
        };
        pd_tbl.reject_unknown_keys(kAllowedPd);
        auto& pt = out.driver.rank0_options.pd_transfer;
        pt.enabled = pd_tbl.bool_or("enabled", true);
        out.pd_explicitly_disabled = !pt.enabled;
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
            pt.rdma_traffic_class =
                static_cast<std::uint8_t>(pd_tbl.u32_or("rdma_traffic_class", pt.rdma_traffic_class));
        }
        if (pd_tbl.contains("rdma_sl")) {
            pt.rdma_sl = static_cast<std::uint8_t>(pd_tbl.u32_or("rdma_sl", pt.rdma_sl));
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
                                   root.contains("parallel");
    if (has_dist_sections) {
        if (!out.driver.deployment.has_value()) {
            out.driver.deployment = distributed::DeploymentConfig{};
        }
        auto& dcfg = *out.driver.deployment;
        distributed::parse_deployment_sections(root, dcfg, base_dir, false);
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

std::string format_effective_config_summary(const ServeLaunchConfig& cfg,
                                            const model::ExecutionTopology& topo) {
    const auto& o = cfg.driver.rank0_options;
    const auto& p = topo.config;
    std::ostringstream oss;
    oss << "=== Effective ninfer-serve Configuration ===\n";
    oss << "  server:   " << cfg.serving.http.bind_host << ":" << cfg.serving.http.port
        << "  role=" << (cfg.engine_overrides.initial_role == ServingRole::PrefillOnly
                             ? "prefill"
                             : (cfg.engine_overrides.initial_role == ServingRole::DecodeOnly
                                    ? "decode"
                                    : "unified"))
        << "  log_level=" << cfg.log_level << "\n";
    oss << "  model:    id=" << cfg.serving.model_id << "  artifact=" << o.artifact_path << "\n";
    oss << "  quant:    kv=" << model::kv_quant_kind_name(o.kv_quant)
        << "  gdn_state=" << (o.gdn_state_dtype == DType::BF16 ? "bf16" : "fp32")
        << "  spec=" << model::speculative_kind_name(o.speculative) << "(K=" << o.draft_tokens
        << ")"
        << "  vision=" << (o.enable_vision ? "on" : "off") << "\n";
    oss << "  engine:   max_batch=" << o.max_batch_size
        << "  max_ctx="
        << (o.max_context_tokens == 0U ? std::string("auto") : std::to_string(o.max_context_tokens))
        << "  prefill_chunk=" << o.max_prefill_tokens
        << "  min_pp_chunk=" << cfg.engine_overrides.min_pp_chunk_tokens
        << "  graph=" << (o.enable_graph ? "on" : "off")
        << "  warmup=" << (o.enable_warmup ? "on" : "off")
        << "  overlap=" << (o.enable_decode_overlap ? "on" : "off")
        << "  prefix_cache=" << (o.enable_prefix_cache ? "on" : "off") << "\n";
    const auto& m = o.memory;
    const auto format_optional = [](std::optional<std::size_t> bytes) {
        if (!bytes) return std::string("auto");
        if (*bytes % (1U << 20)) return std::to_string(*bytes) + "B";
        return std::to_string(*bytes >> 20) + "MiB";
    };
    oss << "  memory:   device_headroom=" << format_optional(m.device_headroom)
        << "  host_headroom=" << format_optional(m.host_headroom)
        << "  gpu_budget="
        << (m.gpu_memory_budget > 0U ? (std::to_string(m.gpu_memory_budget >> 20) + "MiB") : std::string("auto"))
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
        << "  vision_budget=" << format_optional(m.vision_memory_budget)
        << "  media_cache=" << format_optional(m.media_cache_bytes) << "\n";
    if (topo.world_size() == 1) oss << "  device:   " << topo.rank(0).device_id << "\n";
    oss << "  parallel: world=" << topo.world_size() << "  dp=" << p.dp_size
        << " pp=" << p.pp_size << " pcp=" << p.pcp_size << " tp=" << p.tp_size
        << " adp=" << p.adp_size << " dcp=" << p.dcp_size << " sp=" << p.sp_size
        << " ep=" << p.ep_size << " etp=" << p.etp_size << " vocab_tp=" << p.vocab_tp_size
        << "  comm=" << o.comm_backend << "  moe=" << o.moe_backend << "\n";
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
