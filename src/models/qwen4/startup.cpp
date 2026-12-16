#include "models/qwen4/startup.h"
#include "artifact/formats.h"
#include "core/nf4.h"
#include "core/platform.h"
#include "models/qwen4/ple/placement.h"
#include "models/common/frontend/digest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <set>

#if NINFER_ENABLE_DISTRIBUTED
#    include "models/qwen4/parallel/startup.h"
#endif

namespace ninfer::models::qwen4 {
namespace {

std::optional<artifact::Reader> open_ple_override(const EngineOptions& options) {
    if (options.ngram_table_path.empty()) return std::nullopt;
    return artifact::Reader(options.ngram_table_path);
}

void merge_weight_format(std::vector<std::string>& formats, QType format) {
    std::set<std::string> unique(formats.begin(), formats.end());
    unique.emplace(artifact::format_name(format));
    formats.assign(unique.begin(), unique.end());
}

} // namespace

Startup::Startup(const artifact::Reader& definition_source, const artifact::Reader& rank_source,
                 const EngineOptions& options, Device device)
    : reader_(rank_source), ple_override_reader_(open_ple_override(options)),
      definition_(read_definition(
          definition_source, load_options(options),
          ple_override_reader_ ? &*ple_override_reader_ : nullptr,
          options.ngram_table_path.empty() ? std::string{}
                                           : options.ngram_table_path.filename().string())) {
    if (options.deployment) {
        const auto parallel = plan_parallel(*definition_, *options.deployment);
        if (parallel.ranks.size() != 1)
            throw std::invalid_argument("Qwen4 distributed generation is not implemented");
    }
    batches_      = std::make_shared<const BatchExecutionPlan>(make_batch_execution_spec(
        options.max_concurrency, 1,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation));
    disk_profile_ = execution::describe_model(*definition_);
    auto resident =
        resolve_load(reader_, definition_, device, {}, ple::Placement::Disk, {}, &ple_reader());
    if (definition_->config().text.ple) {
        auto with_placement = [&](ple::Placement placement) {
            auto profile           = std::make_shared<execution::ModelProfile>(*disk_profile_);
            profile->ple_placement = placement;
            return profile;
        };
        if constexpr (NINFER_SHARED_PHYSICAL_MEMORY == 0) {
            host_profile_     = with_placement(ple::Placement::Host);
            host_table_bytes_ = ple::host::Table::memory_bytes(definition_->ple_parameters());
        }
        device_profile_  = with_placement(ple::Placement::Device);
        auto device_plan = resolve_load(reader_, definition_, device, {}, ple::Placement::Device,
                                        {}, &ple_reader());
        device_table_bytes_ =
            device_plan.device_capacity_bytes() - resident.device_capacity_bytes() +
            definition_->ple_parameters().device_lut_bytes(
                definition_->ple_parameters().shards.size());
    }
    placements_.push_back({WeightPlacement::Resident,
                           resident.materialization().device_capacity_bytes,
                           resident.materialization().host_capacity_bytes});
    offload_ = describe_moe_plan(*disk_profile_, options.moe);
    if (offload_) {
        const auto host = resolve_load(reader_, definition_, device, Device::cpu(),
                                       ple::Placement::Disk, {}, &ple_reader());
        placements_.push_back({WeightPlacement::HostExperts,
                               host.materialization().device_capacity_bytes,
                               host.materialization().host_capacity_bytes});
    }
}

std::optional<Startup::ExecutionPlan>
Startup::plan(DeviceContext& device, const EngineOptions& options, WeightPlacement placement,
              std::size_t available, std::size_t available_host_bytes,
              const ExecutionPreparation* materialized) const {
    if (options.ple_placement == PlePlacement::Host ||
        (materialized && materialized->ple_placement == ple::Placement::Host))
        ple::require_host_placement();
    const auto experts = placement == WeightPlacement::HostExperts ? offload_ : nullptr;
    if (placement == WeightPlacement::HostExperts && !experts) return {};

    const auto try_plan =
        [&](std::optional<ple::Placement> ple_placement) -> std::optional<ExecutionPlan> {
        const bool host      = ple_placement == ple::Placement::Host;
        const bool on_device = ple_placement == ple::Placement::Device;
        const bool on_disk   = ple_placement == ple::Placement::Disk;
        if (on_disk && !disk_table_)
            disk_table_ = std::make_shared<const ple::disk::Table>(ple_reader(),
                                                                   definition_->ple_parameters());
        const auto charge = on_device && !materialized ? device_table_bytes_ : 0;
        if (charge > available) return {};
        auto planned =
            plan_execution(on_device ? device_profile_
                           : host    ? host_profile_
                                     : disk_profile_,
                           on_disk ? disk_table_->geometry() : ple::disk::TableGeometry{}, options,
                           batches_, device, available - charge, experts, true,
                           available_host_bytes, host && !materialized ? host_table_bytes_ : 0);
        if (!planned) return {};
        const auto capacity = planned->capacity;
        const auto chunk    = planned->shape.prefill_chunk;
        const auto moe      = planned->moe;
        return ExecutionPlan{std::move(*planned), capacity, placement, chunk, {moe, ple_placement}};
    };

    if (!definition_->config().text.ple) return try_plan(std::nullopt);
    if (materialized) return try_plan(materialized->ple_placement);
    ple_fallback_reason_.clear();
    switch (options.ple_placement) {
    case PlePlacement::Device:
        return try_plan(ple::Placement::Device);
    case PlePlacement::Host:
        return try_plan(ple::Placement::Host);
    case PlePlacement::Disk:
        return try_plan(ple::Placement::Disk);
    case PlePlacement::Auto:
        if (placement == WeightPlacement::Resident)
            if (auto gpu = try_plan(ple::Placement::Device)) return gpu;
        if constexpr (NINFER_SHARED_PHYSICAL_MEMORY == 0) {
            try {
                if (auto host = try_plan(ple::Placement::Host)) return host;
            } catch (const ple::HostRamBudgetError& e) {
                ple_fallback_reason_ = std::string("host->disk: ") + e.what();
            }
        }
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
        placement == ple::Placement::Disk ? disk_table_ : nullptr, &ple_reader());
    auto model = materialize_model(std::move(resolved), device, &observer);
    profile    = plan.sequence.profile;
    return model;
}

void Startup::check_host_weight_budget(const EngineOptions& options, std::size_t weight_bytes,
                                       std::size_t available) const {
    if (options.ple_placement != PlePlacement::Host) return;
    ple::require_host_placement();
    if (definition_->config().text.ple)
        (void)ple::host_execution_budget(available, weight_bytes, host_table_bytes_);
}

void Startup::describe_load(LoadSummary& summary, const ModelShard& model) const {
    const auto& table = model.ple_table();
    if (std::holds_alternative<std::monostate>(table)) return;
    const auto& params = model.definition().ple_parameters();
    const auto fmt     = std::string(artifact::format_name(params.row.format));
    const auto src     = std::string(model.definition().ple_source_name());
    merge_weight_format(summary.weight_formats, params.row.format);
    if (const auto* host = std::get_if<ple::host::Table>(&table)) {
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Host, host->memory_bytes(), fmt, src,
                                     {}};
        summary.artifact_bytes_read += host->read_bytes();
        summary.host_object_count += params.shards.size();
    } else if (const auto* disk = std::get_if<std::shared_ptr<const ple::disk::Table>>(&table)) {
        std::uint64_t bytes = 0;
        for (const auto& shard : (*disk)->parameters().shards) bytes += shard.geometry.bytes;
        summary.ple =
            PleLoadSummary{ResolvedPlePlacement::Disk, bytes, fmt, src, ple_fallback_reason_};
    } else if (const auto* device = std::get_if<DevicePleTable>(&table)) {
        std::uint64_t bytes = device->decode.size();
        for (const auto& shard : device->shards) bytes += shard.pages.bytes;
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Device, bytes, fmt, src, {}};
    }
}

#if NINFER_ENABLE_DISTRIBUTED
void describe_load(LoadSummary& summary, const ParallelStartup& startup) {
    if (!startup.definition()->config().text.ple) return;
    // All successfully prepared Qwen4 ranks jointly own disjoint Device PLE shards.
    const auto& params  = startup.definition()->ple_parameters();
    std::uint64_t bytes = params.device_lut_bytes(params.shards.size());
    for (const auto& shard : params.shards) bytes += params.device_shard_bytes(shard);
    merge_weight_format(summary.weight_formats, params.row.format);
    summary.ple = PleLoadSummary{ResolvedPlePlacement::Device, bytes,
                                 std::string(artifact::format_name(params.row.format)),
                                 std::string(startup.definition()->ple_source_name()), {}};
}
#endif

qwen::Frontend Startup::frontend(const EngineOptions& o) const {
    return create_frontend(*definition_, o);
}

qwen::Frontend create_frontend(const ModelDefinition& definition, const EngineOptions& o) {
    return qwen::make_frontend(definition.resources(),
                               {.chat_template_path       = o.chat_template_path,
                                .grammar_cache_bytes      = o.grammar_cache_bytes,
                                .vision_enabled           = o.enable_vision,
                                .max_context              = o.max_context,
                                .media_cache_bytes        = o.media_cache_bytes,
                                .media_live_bytes         = o.media_live_bytes,
                                .media_preprocess_threads = o.media_preprocess_threads},
                               qwen::default_sampling_defaults(definition.resources()));
}

std::unique_ptr<RankProgram> create_rank_program(const execution::Parameters& p,
                                                 qwen4::ExecutionPlan&& plan, DeviceContext& device,
                                                 const StartupObserver& observer,
                                                 GraphPreparationMode mode) {
    auto program = std::make_unique<RankProgram>(p, std::move(plan), device, observer);
    program->prepare_execution(mode);
    return program;
}

GraphPreparationPlan Startup::graph_plan(const EngineOptions& options,
                                         const ExecutionPreparation& preparation) const {
    return describe_graph_preparation(options, *batches_, preparation.experts.get(),
                                      preparation.ple_placement);
}

Startup::Calibration Startup::calibrate(const execution::Parameters& parameters,
                                        DeviceContext& device, const EngineOptions& options,
                                        const ExecutionPreparation& preparation) const {
    return calibrate_graphs(parameters, device, options, batches_, preparation.experts);
}

std::string prefill_signature(const ModelDefinition& model, const moe::Plan* moe,
                              std::uint32_t chunk, std::optional<ple::Placement> ple_placement) {
    using Json    = nlohmann::json;
    const auto& c = model.config().text;
    Json ple_json = nullptr;
    if (c.ple) {
        const auto& row = model.ple_parameters().row;
        ple_json = Json{c.ple->layer,   c.ple->shards,   c.ple->rows_per_shard, c.ple->embedding,
                        c.ple->row_width, row.format,    row.layout};
    }
    Json facts{
        {"implementation", "qwen4-eager-2"},
        {"chunk", chunk},
        {"hidden", c.hidden},
        {"vocabulary", c.vocabulary},
        {"hc", {c.hc.streams, c.hc.lowrank}},
        {"gdn", {c.gdn.key_heads, c.gdn.value_heads, c.gdn.key_dim, c.gdn.value_dim}},
        {"qsa",
         {c.qsa.query_heads, c.qsa.kv_heads, c.qsa.head_dim, c.qsa.compression,
          c.qsa.block_budget}},
        {"ffn", c.is_moe() ? "moe" : "dense"},
        {"output_gate_type", c.gdn.output_gate_type == GdnOutputGate::Sigmoid ? "sigmoid" : "silu"},
        {"ple", std::move(ple_json)}};
    if (ple_placement) facts["ple_placement"] = static_cast<int>(*ple_placement);
    if (const auto& draft = model.config().draft)
        facts["draft_context"] = {draft->num_hidden_layers, draft->sliding_window.value(),
                                  draft->target_layer_ids, draft->is_causal};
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
    return qwen4::prefill_signature(*definition_, preparation.experts.get(), chunk,
                                    preparation.ple_placement);
}

} // namespace ninfer::models::qwen4
