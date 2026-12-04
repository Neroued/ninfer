#include "models/qwen4/startup.h"
#include "models/qwen4/ple/placement.h"
#include "models/common/frontend/digest.h"

#include <nlohmann/json.hpp>

#if NINFER_ENABLE_DISTRIBUTED
#    include "models/qwen4/parallel/startup.h"
#endif

namespace ninfer::models::qwen4 {
Startup::Startup(const artifact::Reader& definition_source, const artifact::Reader& rank_source,
                 const EngineOptions& options, Device device)
    : reader_(rank_source), definition_(read_definition(definition_source, load_options(options))) {
    if (options.deployment) {
        const auto parallel = plan_parallel(*definition_, *options.deployment);
        if (parallel.ranks.size() != 1)
            throw std::invalid_argument("Qwen4 distributed generation is not implemented");
    }
    batches_          = std::make_shared<const BatchExecutionPlan>(make_batch_execution_spec(
        options.max_concurrency, 1,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation));
    disk_profile_     = execution::describe_model(*definition_);
    auto host_profile = std::make_shared<execution::ModelProfile>(*disk_profile_);
    host_profile->ple_placement = ple::Placement::Host;
    host_profile_               = std::move(host_profile);
    host_table_bytes_           = ple::host::Table::memory_bytes(definition_->ple_parameters());
    auto resident               = resolve_load(reader_, definition_, device);
    placements_.push_back({WeightPlacement::Resident,
                           resident.materialization().device_capacity_bytes,
                           resident.materialization().host_capacity_bytes});
    offload_ = describe_moe_plan(*disk_profile_, options.moe);
    if (offload_) {
        const auto host = resolve_load(reader_, definition_, device, Device::cpu());
        placements_.push_back({WeightPlacement::HostExperts,
                               host.materialization().device_capacity_bytes,
                               host.materialization().host_capacity_bytes});
    }
}

std::optional<Startup::ExecutionPlan>
Startup::plan(DeviceContext& device, const EngineOptions& options, WeightPlacement placement,
              std::size_t available, std::size_t available_host_bytes,
              const ExecutionPreparation* materialized) const {
    const auto experts = placement == WeightPlacement::HostExperts ? offload_ : nullptr;
    if (placement == WeightPlacement::HostExperts && !experts) return {};

    const auto try_plan = [&](ple::Placement ple_placement) -> std::optional<ExecutionPlan> {
        const bool host = ple_placement == ple::Placement::Host;
        if (!host && !disk_table_)
            disk_table_ =
                std::make_shared<const ple::disk::Table>(reader_, definition_->ple_parameters());
        const auto geometry = host ? ple::disk::TableGeometry{} : disk_table_->geometry();
        auto planned        = plan_execution(
            host ? host_profile_ : disk_profile_, geometry, options, batches_, device, available,
            experts, true, available_host_bytes, host && !materialized ? host_table_bytes_ : 0);
        if (!planned) return {};
        const auto capacity = planned->capacity;
        const auto chunk    = planned->shape.prefill_chunk;
        const auto moe      = planned->moe;
        return ExecutionPlan{std::move(*planned), capacity, placement, chunk, {moe, ple_placement}};
    };

    if (materialized) return try_plan(materialized->ple_placement);
    switch (options.ple_placement) {
    case PlePlacement::Host:
        return try_plan(ple::Placement::Host);
    case PlePlacement::Disk:
        return try_plan(ple::Placement::Disk);
    case PlePlacement::Auto:
        try {
            if (auto host = try_plan(ple::Placement::Host)) return host;
        } catch (const ple::HostRamBudgetError&) {}
        return try_plan(ple::Placement::Disk);
    }
    throw std::invalid_argument("invalid PLE placement policy");
}

std::unique_ptr<ModelShard> Startup::materialize(DeviceContext& device, const ExecutionPlan& plan,
                                                 const StartupObserver& observer) {
    const auto placement = plan.preparation.ple_placement;
    auto resolved        = resolve_load(
        reader_, definition_, device.device(),
        plan.placement == WeightPlacement::HostExperts ? Device::cpu() : device.device(), placement,
        placement == ple::Placement::Disk ? disk_table_ : nullptr);
    auto model = materialize_model(std::move(resolved), device, &observer);
    profile    = plan.sequence.profile;
    return model;
}

void Startup::check_host_weight_budget(const EngineOptions& options, std::size_t weight_bytes,
                                       std::size_t available) const {
    if (options.ple_placement == PlePlacement::Host)
        (void)ple::host_execution_budget(available, weight_bytes, host_table_bytes_);
}

void Startup::describe_load(LoadSummary& summary, const ModelShard& model) const {
    const auto& table = model.ple_table();
    if (const auto* host = std::get_if<ple::host::Table>(&table)) {
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Host, host->memory_bytes()};
        summary.artifact_bytes_read += host->read_bytes();
        summary.host_object_count += model.definition().ple_parameters().shards.size();
    } else if (const auto* disk = std::get_if<std::shared_ptr<const ple::disk::Table>>(&table)) {
        std::uint64_t bytes = 0;
        for (const auto& shard : (*disk)->parameters().shards) bytes += shard.geometry.bytes;
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Disk, bytes};
    } else {
        const auto& device  = std::get<DevicePleTable>(table);
        std::uint64_t bytes = device.decode.size();
        for (const auto& shard : device.shards) bytes += shard.pages.bytes;
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Device, bytes};
    }
}

#if NINFER_ENABLE_DISTRIBUTED
void describe_load(LoadSummary& summary, const ParallelStartup& startup) {
    // All successfully prepared Qwen4 ranks jointly own disjoint Device PLE shards.
    std::uint64_t bytes = 0;
    for (const auto& shard : startup.definition()->ple_parameters().shards)
        bytes += shard.geometry.matrix_scale_offset + sizeof(Nf4Bf16Lut);
    summary.ple = PleLoadSummary{ResolvedPlePlacement::Device, bytes};
}
#endif

qwen::Frontend Startup::frontend(const EngineOptions& o) const {
    return create_frontend(*definition_, o);
}

qwen::Frontend create_frontend(const ModelDefinition& definition, const EngineOptions& o) {
    const auto generation =
        nlohmann::json::parse(definition.resources().text.generation_config_json);
    SamplingPreset preset;
    preset.temperature = generation.value("temperature", 1.0F);
    preset.top_k       = generation.value("top_k", 20);
    preset.top_p       = generation.value("top_p", 0.95F);
    preset.min_p       = generation.value("min_p", 0.0F);
    return qwen::make_frontend(definition.resources(),
                               {.chat_template_path       = o.chat_template_path,
                                .grammar_cache_bytes      = o.grammar_cache_bytes,
                                .vision_enabled           = o.enable_vision,
                                .max_context              = o.max_context,
                                .media_cache_bytes        = o.media_cache_bytes,
                                .media_live_bytes         = o.media_live_bytes,
                                .media_preprocess_threads = o.media_preprocess_threads},
                               {preset, preset});
}

std::unique_ptr<RankProgram> create_rank_program(const execution::Parameters& p,
                                                 qwen4::ExecutionPlan&& plan,
                                                 DeviceContext& device,
                                                 const StartupObserver& observer,
                                                 GraphPreparationMode mode) {
    auto program = std::make_unique<RankProgram>(p, std::move(plan), device, observer);
    program->prepare_execution(mode);
    return program;
}

GraphPreparationPlan Startup::graph_plan(const EngineOptions& options,
                                         const ExecutionPreparation& preparation) const {
    return describe_graph_preparation(options, *batches_, preparation.experts.get());
}

Startup::Calibration Startup::calibrate(const execution::Parameters& parameters,
                                        DeviceContext& device, const EngineOptions& options,
                                        const ExecutionPreparation& preparation) const {
    return calibrate_graphs(parameters, device, options, batches_, preparation.experts);
}

std::string prefill_signature(const ModelDefinition& model, const moe::Plan* moe,
                              std::uint32_t chunk) {
    using Json    = nlohmann::json;
    const auto& c = model.config().text;
    Json facts{{"implementation", "qwen4-exp-eager-1"},
               {"chunk", chunk},
               {"hidden", c.hidden},
               {"vocabulary", c.vocabulary},
               {"hc", {c.hc.streams, c.hc.lowrank}},
               {"gdn", {c.gdn.key_heads, c.gdn.value_heads, c.gdn.key_dim, c.gdn.value_dim}},
               {"qsa",
                {c.qsa.query_heads, c.qsa.kv_heads, c.qsa.head_dim, c.qsa.compression,
                 c.qsa.block_budget}},
               {"ple", {c.ple.layer, c.ple.shards, c.ple.rows_per_shard}}};
    auto& layers = facts["layers"] = Json::array();
    if (const auto& vision = model.config().vision)
        facts["vision"] = {vision->depth,
                           vision->hidden_size,
                           vision->intermediate_size,
                           vision->num_heads,
                           vision->patch_size,
                           vision->temporal_patch_size,
                           vision->spatial_merge_size,
                           vision->num_position_embeddings};
    for (const auto& layer : c.layers) layers.push_back(static_cast<int>(layer.mixer));
    auto& weights = facts["weights"] = Json::array();
    for (const auto& w : model.weight_data()) {
        Json item{{"role", w.name},
                  {"shape", w.view.shape},
                  {"parts", Json::array()},
                  {"uses", Json::array()}};
        for (const auto& part : w.view.parts)
            item["parts"].push_back(
                {part.parent->geometry.format, part.parent->geometry.layout, part.begin, part.end});
        for (const auto& use : w.uses) item["uses"].push_back({use.input, use.policy});
        weights.push_back(std::move(item));
    }
    if (moe)
        facts["moe"] = {moe->description().cache_bytes, moe->description().fixed_bytes,
                        moe->description().window_count, moe->description().cpu_workers};
    return models::frontend::sha256_hex(models::frontend::sha256(facts.dump()));
}

std::string Startup::prefill_signature(const ExecutionPreparation& preparation,
                                       std::uint32_t chunk) const {
    return qwen4::prefill_signature(*definition_, preparation.experts.get(), chunk);
}

} // namespace ninfer::models::qwen4
