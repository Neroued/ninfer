#include "models/qwen4/definition.h"

#include "models/qwen4/load/bindings.h"

#include <cstring>

namespace ninfer::models::qwen4 {
namespace {

void validate_ngram_override_directory(const artifact::Directory& base_dir,
                                       const artifact::Directory& override_dir,
                                       const PleConfig& ple_config, std::string_view table_name) {
    using artifact::ArtifactError;
    const auto& base_cfg     = base_dir.component("text").config;
    const auto& override_cfg = override_dir.component("text").config;
    const auto& archs        = override_cfg.at("architectures");
    if (!archs.is_array() || archs.size() != 1 ||
        artifact::require_id(archs[0], "override architecture") != "NInferTableOverride") {
        throw ArtifactError(
            "n-gram table override artifact must declare architectures=[\"NInferTableOverride\"]");
    }
    if (artifact::require_id(override_cfg.at("model_type"), "override model_type") !=
        "ninfer_table_override") {
        throw ArtifactError(
            "n-gram table override artifact must declare model_type=\"ninfer_table_override\"");
    }
    if (artifact::require_id(override_cfg.at("override_kind"), "override_kind") != "ngram_table") {
        throw ArtifactError(
            "n-gram table override artifact must declare override_kind=\"ngram_table\"");
    }
    const auto base_arch = artifact::require_id(base_cfg.at("architectures").at(0), "architecture");
    const auto base_type = artifact::require_id(base_cfg.at("model_type"), "model_type");
    const auto target_arch =
        artifact::require_id(override_cfg.at("target_architecture"), "target_architecture");
    const auto target_type =
        artifact::require_id(override_cfg.at("target_model_type"), "target_model_type");
    if (target_arch != base_arch || target_type != base_type) {
        throw ArtifactError("n-gram table override target (" + target_arch + "/" + target_type +
                            ") does not match base model (" + base_arch + "/" + base_type + ")");
    }
    const auto& layer_ids = override_cfg.at("ple_layer_ids");
    if (!layer_ids.is_array() || layer_ids.size() != 1 ||
        artifact::require_u64(layer_ids[0], "override ple_layer_ids[0]") != ple_config.layer) {
        throw ArtifactError("n-gram table override ple_layer_ids does not match base model");
    }
    if (artifact::require_u64(override_cfg.at("ple_embed_dim"), "override ple_embed_dim", true) !=
            ple_config.embedding ||
        artifact::require_u64(override_cfg.at("ngram_size"), "override ngram_size", true) !=
            ple_config.ngram_size ||
        artifact::require_u64(override_cfg.at("heads_per_ngram"), "override heads_per_ngram",
                              true) != ple_config.heads_per_ngram ||
        artifact::require_u64(override_cfg.at("split_ngram_parts"), "override split_ngram_parts",
                              true) != ple_config.shards) {
        throw ArtifactError("n-gram table override PLE geometry does not match base model");
    }
    const auto& shard_shape = override_cfg.at("ple_shard_shape");
    if (!shard_shape.is_array() || shard_shape.size() != 2 ||
        artifact::require_u64(shard_shape[0], "override ple_shard_shape[0]", true) !=
            ple_config.rows_per_shard ||
        artifact::require_u64(shard_shape[1], "override ple_shard_shape[1]", true) !=
            ple_config.row_width) {
        throw ArtifactError("n-gram table override ple_shard_shape does not match base model");
    }
    if (override_dir.bindings.size() != 1 || !override_dir.bindings.contains(table_name)) {
        throw ArtifactError("n-gram table override must bind only " + std::string(table_name));
    }
}

} // namespace

struct ModelDefinition::Impl {
    artifact::PreparedResources prepared_resources;
    artifact::ArtifactId artifact_id;
    artifact::ArtifactId ple_artifact_id;
    std::string ple_source_name = "embedded";
    bool has_external_ple       = false;
    artifact::MaterializationStats resource_stats;
    Config config;
    LoadOptions options;
    ModelWeights weights;
    qwen::FrontendResources resources;
    InstanceInfo info;
    std::vector<artifact::ParameterReference> references;
    std::vector<moe::BankDescription> banks;
    std::vector<WeightParent> parents;
    std::vector<BoundWeight> descriptions;
    std::optional<ple::LookupParameters> ple;
};

ModelDefinition::ModelDefinition(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ModelDefinition::~ModelDefinition() = default;

const Config& ModelDefinition::config() const { return impl_->config; }

const LoadOptions& ModelDefinition::options() const { return impl_->options; }

const ModelWeights& ModelDefinition::weights() const { return impl_->weights; }

const qwen::FrontendResources& ModelDefinition::resources() const { return impl_->resources; }

const InstanceInfo& ModelDefinition::info() const { return impl_->info; }

const artifact::ArtifactId& ModelDefinition::artifact_id() const { return impl_->artifact_id; }

const artifact::ArtifactId& ModelDefinition::ple_artifact_id() const {
    return impl_->ple_artifact_id;
}

std::string_view ModelDefinition::ple_source_name() const noexcept {
    return impl_->ple_source_name;
}

bool ModelDefinition::has_external_ple() const noexcept { return impl_->has_external_ple; }

const artifact::MaterializationStats& ModelDefinition::resource_stats() const {
    return impl_->resource_stats;
}

const artifact::ParameterReference& ModelDefinition::parameter(WeightId id) const {
    return impl_->references.at(id.index);
}

std::span<const artifact::ParameterReference> ModelDefinition::parameters() const {
    return impl_->references;
}

std::span<const WeightUse> ModelDefinition::uses(WeightId id) const {
    return impl_->descriptions.at(id.index).uses;
}

std::span<const BoundWeight> ModelDefinition::weight_data() const { return impl_->descriptions; }

std::span<const moe::BankDescription> ModelDefinition::expert_banks() const { return impl_->banks; }

ops::WeightInput ModelDefinition::input(WeightId id) const {
    return weight_input(impl_->descriptions, id);
}

const ple::LookupParameters& ModelDefinition::ple_parameters() const { return impl_->ple.value(); }

std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader& reader,
                                                       LoadOptions options,
                                                       const artifact::Reader* ple_reader,
                                                       std::string ple_source) {
    auto out             = std::make_unique<ModelDefinition::Impl>();
    out->artifact_id     = reader.artifact_id();
    out->ple_artifact_id = reader.artifact_id();
    out->options         = options;
    out->config          = parse_config(reader.directory(), options);
    artifact::Binder binder(reader);
    out->resources = loading::bind_resources(binder, out->config);
    Bindings b(binder);
    const auto& c     = out->config.text;
    out->weights.text = loading::bind_text(b, c);
    if (out->config.mtp)
        out->weights.mtp = loading::bind_mtp(b, c, out->weights.text, options.proposal_head);
    if (out->config.draft)
        out->weights.draft =
            loading::bind_dflash2(b, out->config, out->weights.text, options.proposal_head);
    if (out->config.vision)
        out->weights.vision = qwen::bind_vision(b, *out->config.vision, c.hidden);
    std::uint64_t external_ple_resource_read_bytes = 0;
    if (!c.ple && ple_reader) {
        throw std::invalid_argument(
            "this Qwen4 model has no PLE n-gram table; cannot apply --ngram-table override");
    }
    if (c.ple) {
        const auto table_name = "text/layers/" + std::to_string(c.ple->layer) + "/ple/table";
        const artifact::Shape table_shape{std::uint64_t(c.ple->shards) * c.ple->rows_per_shard,
                                          c.ple->row_width};
        const auto base_controls =
            binder.resource_bytes(binder.resource("text", "ple_hash_controls"));
        if (ple_reader) {
            validate_ngram_override_directory(reader.directory(), ple_reader->directory(), *c.ple,
                                              table_name);
            artifact::Binder override_binder(*ple_reader);
            const auto override_controls = override_binder.resource_bytes(
                override_binder.resource("text", "ple_hash_controls"));
            external_ple_resource_read_bytes = override_controls.size();
            if (override_controls.size() != base_controls.size() ||
                std::memcmp(override_controls.data(), base_controls.data(), base_controls.size()) !=
                    0) {
                throw artifact::ArtifactError(
                    "n-gram table override ple_hash_controls differs from base model");
            }
            const auto table = override_binder.parameter(table_name, table_shape);
            auto lookup = ple::load_lookup_parameters(*ple_reader, table.binding, override_controls,
                                                      {c.ple->ngram_size, c.ple->heads_per_ngram});
            if (lookup.shards.size() != c.ple->shards)
                throw artifact::ArtifactError("PLE table shard count differs from config");
            for (const auto& shard : lookup.shards)
                if (shard.geometry.shape[0] != c.ple->rows_per_shard)
                    throw artifact::ArtifactError("PLE shard rows differ from config");
            out->ple             = std::move(lookup);
            out->ple_artifact_id = ple_reader->artifact_id();
            out->has_external_ple = true;
            out->ple_source_name  = !ple_source.empty()
                                        ? std::move(ple_source)
                                        : ple_reader->directory().metadata.value(
                                              "name", std::string("override"));
        } else {
            const auto table = binder.parameter(table_name, table_shape);
            auto lookup = ple::load_lookup_parameters(reader, table.binding, base_controls,
                                                      {c.ple->ngram_size, c.ple->heads_per_ngram});
            if (lookup.shards.size() != c.ple->shards)
                throw artifact::ArtifactError("PLE table shard count differs from config");
            for (const auto& shard : lookup.shards)
                if (shard.geometry.shape[0] != c.ple->rows_per_shard)
                    throw artifact::ArtifactError("PLE shard rows differ from config");
            out->ple = std::move(lookup);
        }
    }
    const auto bank = [&](MoeWeights& w) {
        w.bank = {static_cast<std::uint32_t>(out->banks.size())};
        out->banks.push_back(moe::describe_bank(
            reader, moe::ExpertBinding{b.at(w.gate).reference, b.at(w.up).reference,
                                       b.at(w.down).reference}));
    };
    for (auto& layer : out->weights.text.layers)
        if (auto* m = std::get_if<MoeWeights>(&layer.ffn)) bank(*m);
    if (out->weights.mtp && c.is_moe()) bank(std::get<MoeWeights>(out->weights.mtp->layer.ffn));
    auto pending            = std::move(b.weights);
    out->prepared_resources = std::move(binder).finish();
    out->info.name          = reader.directory().metadata.value(
        "name",
        reader.directory().component("text").config.at("architectures").at(0).get<std::string>());
    out->parents.resize(reader.directory().objects.size());
    out->references.reserve(pending.size());
    out->descriptions.reserve(pending.size());
    for (auto& parameter : pending) {
        WeightView view{parameter.reference.shape, {}};
        for (const auto& part : parameter.reference.binding.parts) {
            auto& parent = out->parents.at(part.object.index);
            if (!parent.geometry.elements) parent.geometry = reader.geometry(part.object);
            view.parts.push_back({&parent, part.begin, part.end});
        }
        out->descriptions.push_back({parameter.reference.name, std::move(parameter.source_objects),
                                     std::move(view), std::move(parameter.uses)});
        out->references.push_back(std::move(parameter.reference));
    }
    out->prepared_resources.source = nullptr;
    auto& stats                    = out->resource_stats;
    stats.file_bytes               = reader.file_bytes();
    stats.read_bytes               = out->prepared_resources.read_bytes +
                                     external_ple_resource_read_bytes;
    stats.owned_value_bytes        = out->prepared_resources.owned_value_bytes;
    stats.host_object_count        = out->prepared_resources.objects.size();
    for (const auto& resource : out->prepared_resources.objects)
        stats.retained_host_bytes += resource.data.size();
    if (out->ple && out->ple->row.format == QType::NF4_G16_E4M3FN)
        stats.read_bytes += sizeof(float) * out->ple->shards.size();
    return std::shared_ptr<const ModelDefinition>(new ModelDefinition(std::move(out)));
}

} // namespace ninfer::models::qwen4
