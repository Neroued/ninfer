#pragma once

#include "ninfer/engine/config.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/model/registry.h"
#include "ninfer/serve/server.h"
#include "ninfer/text/grammar.h"

#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace ninfer::runtime {

// Idempotently registers all compiled-in L2 model factories into model::ModelRegistry.
void register_builtin_models();

// Inspects .ninfer artifact metadata and returns canonical architecture key (e.g. "qwen3_5").
[[nodiscard]] std::string detect_artifact_architecture(const std::string& artifact_path);

// Normalizes parallel configuration (e.g. default balanced PP stage_layers) via ModelRegistry.
void normalize_model_parallel_config(const std::string& artifact_path,
                                     model::ParallelConfig& parallel);

// Dispatches .ninfer artifact to the registered L2 ModelFactory and returns a ModelInstance.
[[nodiscard]] std::unique_ptr<model::ModelInstance>
load_model_instance(const model::ModelLoadOptions& options);

struct EngineRuntimeOverrides {
    ServingRole initial_role               = ServingRole::Unified;
    engine::BatchShapePolicy batch_shape   = engine::BatchShapePolicy::GraphBucketFirst;
    bool spec_adaptive                     = true;
    double spec_min_accept_to_expand       = 0.45;
    double spec_max_accept_to_shrink       = 0.20;
};

// Translates pure-L2 ModelRuntimeDescriptor into L4 engine::EngineConfig.
[[nodiscard]] engine::EngineConfig
build_engine_config(const model::ModelRuntimeDescriptor& desc,
                    const EngineRuntimeOverrides& overrides = {});

struct FrontendRuntimeOptions {
    std::string default_chat_template_kwargs_json{};
    protocol::ToolStrictLevel tool_strict_level = protocol::ToolStrictLevel::Auto;
};

// Builds pure-CPU L5 TextFrontend from pure-L2 ModelRuntimeDescriptor.
[[nodiscard]] std::unique_ptr<frontend::TextFrontend>
build_text_frontend(const model::ModelRuntimeDescriptor& desc,
                    std::string_view model_id_override = {},
                    std::string_view family_override   = {},
                    const FrontendRuntimeOptions& opts = {});

// Builds XGrammar GrammarCompiler from pure-L2 ModelRuntimeDescriptor tokenizer resources.
[[nodiscard]] std::unique_ptr<text::GrammarCompiler>
build_grammar_compiler(const model::ModelRuntimeDescriptor& desc);

// Populates ServingConfig::frontend_bootstrap from ModelRuntimeDescriptor::text_resources.
void populate_serving_frontend_bootstrap(const model::ModelRuntimeDescriptor& desc,
                                         serve::ServingConfig& cfg);

// Adapts pure-L2 ModelInstance::multimodal_preprocessor() to ServingConfig::multimodal_hook.
[[nodiscard]] std::function<void(const protocol::CanonicalRequest&, frontend::PreparedPrompt&,
                                 engine::RequestSpec&)>
build_multimodal_hook(model::ModelInstance& instance);

// Shared CLI parser for model/parallel flags across ninfer-serve and ninfer-worker.
// Returns true if argv[i] (and its argument) was consumed.
[[nodiscard]] bool parse_model_load_cli_arg(int& i, int argc, char** argv,
                                            model::ModelLoadOptions& opt);

} // namespace ninfer::runtime
