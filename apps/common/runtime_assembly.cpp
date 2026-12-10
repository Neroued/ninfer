#include "common/runtime_assembly.h"

#include "ninfer/artifact/reader.h"
#include "ninfer/text/tokenizer.h"

#ifdef NINFER_RUNTIME_HAS_GPU
#include "qwen3_5/program/register.h"
#endif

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

std::size_t parse_byte_size(std::string_view v) {
    if (v.empty() || v == "auto" || v == "0") { return 0U; }
    std::size_t idx = 0U;
    while (idx < v.size() && std::isdigit(static_cast<unsigned char>(v[idx])) != 0) { ++idx; }
    if (idx == 0U) {
        throw std::invalid_argument("invalid byte size: " + std::string(v));
    }
    const std::uint64_t num = std::stoull(std::string(v.substr(0U, idx)));
    std::string suf;
    suf.reserve(v.size() - idx);
    for (std::size_t j = idx; j < v.size(); ++j) {
        suf.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(v[j]))));
    }
    std::uint64_t mul = 1ULL;
    if (suf.empty() || suf == "b") {
        mul = 1ULL;
    } else if (suf == "k" || suf == "kb" || suf == "kib") {
        mul = 1ULL << 10U;
    } else if (suf == "m" || suf == "mb" || suf == "mib") {
        mul = 1ULL << 20U;
    } else if (suf == "g" || suf == "gb" || suf == "gib") {
        mul = 1ULL << 30U;
    } else {
        throw std::invalid_argument("unknown byte size suffix in: " + std::string(v));
    }
    return static_cast<std::size_t>(num * mul);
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
#ifdef NINFER_RUNTIME_HAS_GPU
        models::qwen3_5::register_qwen3_5_model();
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
    }
    if (auto archs = cfg.find("architectures"); archs.valid() && archs.is_array()) {
        for (const auto a : archs.array()) {
            if (!a.is_string()) { continue; }
            const auto s = a.as_string();
            if (s == "Qwen3_5ForCausalLM" || s == "Qwen3_5MoeForCausalLM") { return "qwen3_5"; }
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

engine::EngineConfig build_engine_config(const model::ModelRuntimeDescriptor& desc,
                                         const EngineRuntimeOverrides& overrides) {
    engine::EngineConfig eng{};
    eng.topology              = desc.topology;
    eng.domain_id             = 0;
    eng.initial_role          = overrides.initial_role;
    eng.enable_prefix_cache   = desc.enable_prefix_cache;
    eng.enable_decode_overlap = desc.enable_decode_overlap;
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
    auto tok = std::make_shared<text::Tokenizer>(
        text::TokenizerResources{desc.text_resources.tokenizer_json,
                                 desc.text_resources.tokenizer_config_json});

    frontend::TextFrontendConfig fcfg{};
    fcfg.model_id =
        model_id_override.empty() ? desc.model_id : std::string(model_id_override);
    fcfg.tokenizer                         = std::move(tok);
    fcfg.chat_template_source              = desc.text_resources.chat_template_jinja;
    fcfg.default_chat_template_kwargs_json = opts.default_chat_template_kwargs_json;
    fcfg.tool_strict_level                 = opts.tool_strict_level;
    fcfg.block_tokens                      = desc.model_spec.context_schema.block_tokens;
    fcfg.eos_token_ids                     = desc.text_resources.eos_token_ids;

    const std::string_view fam =
        family_override.empty() ? std::string_view(desc.frontend_family) : family_override;
    if (fam == "generic") { return frontend::make_generic_text_frontend(std::move(fcfg)); }
    return frontend::make_qwen_text_frontend(std::move(fcfg));
}

std::unique_ptr<text::GrammarCompiler>
build_grammar_compiler(const model::ModelRuntimeDescriptor& desc) {
    text::Tokenizer tok(text::TokenizerResources{desc.text_resources.tokenizer_json,
                                                 desc.text_resources.tokenizer_config_json});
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
        std::vector<model::MediaInput> media;
        media.reserve(prepared.media_refs.size());
        for (const auto& ref : prepared.media_refs) {
            media.push_back(model::MediaInput{
                .kind         = ref.kind,
                .uri          = ref.uri,
                .content_hash = frontend::hash_media_ref(ref),
            });
        }
        std::vector<model::MediaPlaceholder> placeholders;
        placeholders.reserve(prepared.media_placeholders.size());
        for (const auto& mp : prepared.media_placeholders) {
            placeholders.push_back(model::MediaPlaceholder{
                mp.byte_begin, mp.byte_end, mp.media_index, mp.is_video});
        }
        model::MultimodalExpandInput exp_in{
            .rendered_prompt          = prepared.rendered_prompt,
            .media                    = media,
            .literal_spans            = prepared.literal_spans,
            .placeholders             = placeholders,
            .semantic_byte_boundaries = prepared.semantic_byte_boundaries,
        };
        auto res                = mm->expand(exp_in);
        prepared.token_ids      = std::move(res.expanded_tokens);
        prepared.mm_tags        = std::move(res.mm_tags);
        prepared.tokenized      = true;
        prepared.semantic_boundaries.clear();
        for (std::size_t j = 0;
             j < res.semantic_token_boundaries.size() && j < prepared.semantic_boundary_roles.size();
             ++j) {
            const bool is_sys = (j == 0 && prepared.semantic_boundary_roles[j] == "system");
            prepared.semantic_boundaries.push_back(frontend::SemanticBoundary{
                res.semantic_token_boundaries[j], prepared.semantic_boundary_roles[j], is_sys});
        }
        rspec.multimodal_slices = std::move(res.slices);
        rspec.mrope             = res.mrope;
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
    if (arg == "--kv-capacity" || arg == "--context-capacity") {
        const auto v           = next();
        opt.kv_capacity_tokens = (v == "auto")
                                     ? 0U
                                     : static_cast<std::uint32_t>(std::stoul(std::string(v)));
        return true;
    }
    if (arg == "--max-context") {
        opt.max_context_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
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
        opt.use_indexed_proposal = (next() != "full");
        return true;
    }
    if (arg == "--vision") {
        opt.enable_vision = parse_bool_flag(next());
        return true;
    }
    if (arg == "--media-cache-mb") {
        const auto mb         = static_cast<std::size_t>(std::stoull(std::string(next())));
        opt.media_cache_bytes = mb << 20U;
        return true;
    }
    if (arg == "--vision-memory-budget") {
        opt.vision_memory_budget_bytes = parse_byte_size(next());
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
    if (arg == "--expert-cache-bytes") {
        opt.expert_cache_bytes = std::stoull(std::string(next()));
        return true;
    }
    if (arg == "--max-zone3-bytes") {
        opt.max_zone3_device_bytes = std::stoull(std::string(next()));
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

} // namespace ninfer::runtime
