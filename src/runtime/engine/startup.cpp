#include "runtime/engine/startup.h"
#include "runtime/engine/startup.inl"
#include "models/qwen3_5/startup.h"
#include "models/qwen3_5/measurement.h"
#include "models/qwen4/startup.h"
#include "models/glm5next/startup.h"
#include "models/inkling2/startup.h"
#include "runtime/engine/prepared_startup.inl"
#if NINFER_ENABLE_DISTRIBUTED
#    include "runtime/engine/distributed_startup.inl"
#    include "models/qwen4/parallel/startup.h"
#    include "models/glm5next/parallel/startup.h"
#endif

#include <algorithm>
#include <atomic>
#include <stdexcept>

namespace ninfer::runtime {
namespace {
using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (!options.ngram_table_path.empty() && options.ngram_table_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer --ngram-table accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.max_concurrency == 0) {
        throw std::invalid_argument("Engine max_concurrency must be positive");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

void resolve_distributed_ngram_table(EngineOptions& options) {
    if (!options.deployment) return;
    auto& deployment    = *options.deployment;
    const bool had_main = !options.ngram_table_path.empty();
    const bool any_node = std::any_of(deployment.nodes.begin(), deployment.nodes.end(),
                                      [](const auto& n) { return !n.ngram_table.empty(); });
    if (!had_main && !any_node) return;
    if (!had_main) {
        const auto coord = std::find_if(
            deployment.nodes.begin(), deployment.nodes.end(),
            [&](const auto& n) { return n.id == deployment.coordinator_node; });
        if (coord == deployment.nodes.end() || coord->ngram_table.empty())
            throw std::invalid_argument(
                "distributed: coordinator node or model.ngram_table must specify an n-gram table "
                "path when any node sets ngram_table");
        for (const auto& node : deployment.nodes) {
            if (node.ngram_table.empty())
                throw std::invalid_argument(
                    "distributed: every node must specify ngram_table when node-level ngram_table "
                    "overrides are configured without model.ngram_table (missing on node " +
                    std::to_string(node.id) + ")");
        }
        options.ngram_table_path = coord->ngram_table;
        return;
    }
    const auto fallback = std::filesystem::absolute(options.ngram_table_path).lexically_normal();
    for (auto& node : deployment.nodes) {
        if (node.ngram_table.empty()) node.ngram_table = fallback;
    }
}

} // namespace

EngineOptions normalize_engine_options(EngineOptions options) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency      = 1;
        options.max_pending_requests = 1;
        options.speculative          = {};
        options.enable_vision        = false;
        options.use_cuda_graph       = false;
        options.context_cache = ContextCacheOptions{.enabled = false, .host_capacity_bytes = 0};
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0) {
        throw std::invalid_argument("Engine max_concurrency must be positive");
    }

    if (!options.context_cache.checkpoint_interval)
        throw std::invalid_argument("checkpoint interval must be positive");
    return options;
}

SessionEpoch next_session_epoch() noexcept {
    static std::atomic<std::uint64_t> next{0};
    return {next.fetch_add(1, std::memory_order_relaxed) + 1};
}

ConstructedModel construct_model(EngineOptions& options) {
    validate_options(options);
    if (options.deployment) {
        validate_deployment(*options.deployment);
        resolve_distributed_ngram_table(options);
        if (options.deployment->ranks.size() == 1)
            options.device = options.deployment->ranks.front().device;
    }
    const auto start = Clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    inspect.complete();
    const auto architecture = models::resolve_architecture(reader.directory());
    if (!options.ngram_table_path.empty() && architecture != models::Architecture::Qwen4) {
        throw std::invalid_argument(
            "--ngram-table is not supported by architecture " +
            std::string(models::architecture_name(architecture)));
    }
    switch (architecture) {
    case models::Architecture::Glm5Next: {
#if NINFER_ENABLE_DISTRIBUTED
        if (options.deployment && options.deployment->ranks.size() > 1) {
            auto built = detail::build_distributed_model<models::glm5next::ParallelStartup>(
                reader, options, start);
            return {std::move(built.instance), std::move(built.load),
                    std::move(built.context_cost)};
        }
#endif
        auto built =
            detail::build_prepared_local_model<models::glm5next::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Inkling2: {
        auto built =
            detail::build_prepared_local_model<models::inkling2::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Qwen4: {
#if NINFER_ENABLE_DISTRIBUTED
        if (options.deployment && options.deployment->ranks.size() > 1) {
            if (options.ple_placement != PlePlacement::Auto &&
                options.ple_placement != PlePlacement::Device)
                throw std::invalid_argument(
                    "distributed Qwen4 requires Auto or Device PLE placement");
            auto built = detail::build_distributed_model<models::qwen4::ParallelStartup>(
                reader, options, start);
            return {std::move(built.instance), std::move(built.load),
                    std::move(built.context_cost)};
        }
#endif
        auto built = detail::build_local_model<models::qwen4::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Qwen3_5:
    case models::Architecture::Qwen3_5Moe: {
        auto built = detail::build_local_model<models::qwen3_5::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    }
    throw std::logic_error("architecture has no Engine construction route");
}

} // namespace ninfer::runtime
