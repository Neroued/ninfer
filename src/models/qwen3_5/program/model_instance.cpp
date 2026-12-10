#include "qwen3_5/program/internal.h"
#include "qwen3_5/program/register.h"

#include "ninfer/artifact/reader.h"

#include <array>
#include <memory>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {

namespace {

KvQuantMode to_qwen_kv_quant(model::KvQuantKind k) noexcept {
    switch (k) {
        case model::KvQuantKind::Bf16: return KvQuantMode::Bf16;
        case model::KvQuantKind::Int8G64: return KvQuantMode::Int8G64;
        case model::KvQuantKind::Fp8G128: return KvQuantMode::Fp8G128;
        case model::KvQuantKind::Nvfp4G16: return KvQuantMode::Nvfp4G16;
        case model::KvQuantKind::K8V4: return KvQuantMode::K8V4;
    }
    return KvQuantMode::Int8G64;
}

ops::EpWireFormat to_ep_wire(std::string_view s) {
    if (s == "fp8" || s == "FP8") return ops::EpWireFormat::Fp8E4m3;
    if (s.empty() || s == "bf16" || s == "BF16") return ops::EpWireFormat::Bf16;
    throw std::invalid_argument("unknown ep_wire_format: " + std::string(s));
}

} // namespace

Qwen35ProgramConfig Qwen35ProgramConfig::from_load_options(const model::ModelLoadOptions& opt) {
    Qwen35ProgramConfig cfg{};
    cfg.artifact_path          = opt.artifact_path;
    cfg.model_id               = opt.model_id.empty() ? "qwen3_5" : opt.model_id;
    cfg.device_id              = opt.device_id;
    cfg.parallel               = opt.parallel;
    cfg.rank                   = opt.rank;
    cfg.kv_quant               = to_qwen_kv_quant(opt.kv_quant);
    cfg.gdn_state_dtype        = opt.gdn_state_dtype;
    cfg.max_context_tokens     = opt.max_context_tokens;
    cfg.max_batch_size         = opt.max_batch_size;
    cfg.max_prefill_tokens     = opt.max_prefill_tokens;
    cfg.kv_capacity_tokens     = opt.kv_capacity_tokens;
    cfg.speculative            = opt.speculative;
    cfg.draft_tokens           = opt.draft_tokens;
    cfg.use_indexed_proposal   = opt.use_indexed_proposal;
    cfg.enable_vision          = opt.enable_vision;
    cfg.enable_graph           = opt.enable_graph;
    cfg.enable_prefix_cache    = opt.enable_prefix_cache;
    cfg.enable_decode_overlap  = opt.enable_decode_overlap;
    cfg.expert_cache_bytes     = opt.expert_cache_bytes;
    cfg.max_zone3_device_bytes = opt.max_zone3_device_bytes;
    cfg.host_arena_bytes       = opt.host_arena_bytes;
    cfg.comm_policy =
        (opt.comm_backend.empty() || opt.comm_backend == "auto")
            ? comm::CommSelectionPolicy::auto_select()
            : comm::CommSelectionPolicy::explicit_backend(opt.comm_backend);
    cfg.moe_backend_name   = opt.moe_backend.empty() ? "auto" : opt.moe_backend;
    cfg.ep_wire_format     = to_ep_wire(opt.ep_wire_format);
    cfg.endpoint_exchanger = opt.endpoint_exchanger;
    return cfg;
}

void Qwen35InstanceState::build_runtime_descriptor(std::uint32_t max_seqs) {
    const auto& rid = topo.rank(config.rank);
    if (rid.pp.size > 1U || rid.adp.size > 1U) { config.enable_graph = false; }

    runtime_desc                 = model::ModelRuntimeDescriptor{};
    runtime_desc.architecture    = "qwen3_5";
    runtime_desc.frontend_family = "qwen";
    runtime_desc.model_id        = config.model_id;
    runtime_desc.topology        = topo;
    runtime_desc.rank            = config.rank;

    runtime_desc.model_spec.context_schema                = ctx_layout.compiled;
    runtime_desc.model_spec.vocab_size                    = model_cfg.text.vocab_size;
    runtime_desc.model_spec.eos_token_ids                 = model_cfg.eos_token_ids;
    runtime_desc.model_spec.max_context_tokens            = config.max_context_tokens;
    runtime_desc.model_spec.max_batch_size                = config.max_batch_size;
    runtime_desc.model_spec.speculative_grammar_decisions = false;
    runtime_desc.model_spec.max_draft_tokens              = config.draft_tokens;
    if (config.enable_graph) {
        const std::array<std::uint32_t, 7> base_buckets{1, 2, 4, 8, 16, 32, 64};
        for (auto b : base_buckets) {
            if (b <= config.max_batch_size) { runtime_desc.model_spec.graph_buckets.push_back(b); }
        }
        if (runtime_desc.model_spec.graph_buckets.empty()) {
            runtime_desc.model_spec.graph_buckets.push_back(config.max_batch_size);
        }
    }

    runtime_desc.weight_arena_bytes     = weights.device_weight_bytes();
    runtime_desc.workspace_arena_bytes  = ws_dev.size();
    runtime_desc.zone3_device_bytes     = mem_budget.zone3_device_bytes;
    runtime_desc.zone3_host_bytes       = 0;
    runtime_desc.shared_physical_memory = dev_ctx.properties().shared_physical_memory;
    runtime_desc.max_active_seqs        = max_seqs;
    runtime_desc.max_prefill_tokens     = config.max_prefill_tokens;
    runtime_desc.kv_capacity_tokens     = actual_kv_capacity_tokens;
    runtime_desc.owns_lm_head           = weights.owns_lm_head;
    runtime_desc.graph_enabled          = config.enable_graph;
    runtime_desc.speculative_enabled =
        (config.speculative != model::SpeculativeKind::None && config.draft_tokens > 0U);
    runtime_desc.draft_tokens        = config.draft_tokens;
    runtime_desc.enable_prefix_cache = config.enable_prefix_cache;
    runtime_desc.enable_decode_overlap =
        config.enable_decode_overlap && (config.speculative == model::SpeculativeKind::None) &&
        (topo.world_size() == 1U);

    runtime_desc.text_resources.tokenizer_json        = weights.resources.tokenizer_json;
    runtime_desc.text_resources.tokenizer_config_json = weights.resources.tokenizer_config_json;
    runtime_desc.text_resources.chat_template_jinja   = weights.resources.chat_template_jinja;
    runtime_desc.text_resources.eos_token_ids         = model_cfg.eos_token_ids;

    if (model_cfg.vision.has_value()) {
        mm_preprocessor = make_qwen35_multimodal_preprocessor(model_cfg, ctx_layout, tok,
                                                              vision_store);
    }
}

void normalize_qwen35_parallel_config(const std::string& artifact_path,
                                      model::ParallelConfig& parallel) {
    if (parallel.pp_size <= 1U || !parallel.stage_layers.empty() || artifact_path.empty()) {
        return;
    }
    artifact::Reader reader(artifact_path);
    const auto cfg        = parse_config(reader);
    const std::uint32_t L = cfg.text.num_hidden_layers;
    const std::uint32_t P = parallel.pp_size;
    parallel.stage_layers.clear();
    parallel.stage_layers.reserve(P);
    std::uint32_t cur = 0;
    for (std::uint32_t st = 0; st < P; ++st) {
        const std::uint32_t cnt = (L / P) + (st < (L % P) ? 1U : 0U);
        parallel.stage_layers.push_back(model::StageLayerRange{cur, cur + cnt});
        cur += cnt;
    }
}

namespace {

class Qwen35ModelInstance final : public model::ModelInstance {
public:
    explicit Qwen35ModelInstance(Qwen35ProgramConfig cfg)
        : state_(std::make_unique<Qwen35InstanceState>(std::move(cfg))) {}

    model::ExecutionBackend& execution_backend() noexcept override { return *state_->gpu_backend; }
    const model::ExecutionBackend& execution_backend() const noexcept override {
        return *state_->gpu_backend;
    }
    const model::ModelRuntimeDescriptor& descriptor() const noexcept override {
        return state_->runtime_desc;
    }
    model::MultimodalPreprocessor* multimodal_preprocessor() noexcept override {
        return state_->mm_preprocessor.get();
    }
    ArenaBacking* device_arena() noexcept override { return &state_->zone3_device_arena; }
    ArenaBacking* host_arena() noexcept override { return nullptr; }
    std::uint64_t graph_body_hits() const noexcept override {
        return state_->graph_suite.body_hits();
    }
    std::uint64_t graph_body_misses() const noexcept override {
        return state_->graph_suite.body_misses();
    }

private:
    std::unique_ptr<Qwen35InstanceState> state_;
};

class Qwen35ModelFactory final : public model::ModelFactory {
public:
    std::string_view architecture() const noexcept override { return "qwen3_5"; }

    void normalize_parallel_config(const std::string& artifact_path,
                                   model::ParallelConfig& parallel) const override {
        normalize_qwen35_parallel_config(artifact_path, parallel);
    }

    std::unique_ptr<model::ModelInstance>
    create(const model::ModelLoadOptions& options) const override {
        return create_qwen3_5_instance(options);
    }
};

} // namespace

std::unique_ptr<model::ModelInstance>
create_qwen3_5_instance(const model::ModelLoadOptions& options) {
    auto cfg = Qwen35ProgramConfig::from_load_options(options);
    normalize_qwen35_parallel_config(cfg.artifact_path, cfg.parallel);
    return std::make_unique<Qwen35ModelInstance>(std::move(cfg));
}

void register_qwen3_5_model() {
    model::ModelRegistry::instance().register_factory(std::make_unique<Qwen35ModelFactory>());
}

} // namespace ninfer::models::qwen3_5
