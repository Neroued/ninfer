#include "models/qwen4/load.h"

#include "models/common/bindings.h"
#include "core/nf4.h"
#include "models/qwen4/ple/placement.h"

namespace ninfer::models::qwen4 {

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   const artifact::Reader& ple_reader,
                                   std::shared_ptr<const ModelDefinition> definition,
                                   artifact::MaterializationPlan materialization,
                                   std::optional<artifact::MaterializationPlan> ple_materialization,
                                   std::vector<Device> devices, std::vector<Device> bank_devices,
                                   std::shared_ptr<const ple::disk::Table> ple)
    : reader_(&reader), ple_reader_(&ple_reader), definition_(std::move(definition)),
      materialization_(std::move(materialization)),
      ple_materialization_(std::move(ple_materialization)), devices_(std::move(devices)),
      bank_devices_(std::move(bank_devices)), disk_ple_(std::move(ple)),
      rank_(plan_single_rank(*definition_)) {}

const ple::disk::Table& ResolvedLoadPlan::disk_ple_table() {
    if (rank_.ple_placement != ple::Placement::Disk)
        throw std::logic_error("load plan does not use Disk PLE");
    if (!disk_ple_)
        disk_ple_ =
            std::make_shared<const ple::disk::Table>(*ple_reader_, definition_->ple_parameters());
    return *disk_ple_;
}

ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                              std::shared_ptr<const ModelDefinition> definition, Device cuda,
                              std::optional<Device> main_experts,
                              std::optional<ple::Placement> placement,
                              std::shared_ptr<const ple::disk::Table> table,
                              const artifact::Reader* ple_reader) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("model definition belongs to another artifact");
    const auto& active_ple_reader = ple_reader ? *ple_reader : reader;
    if (definition->config().text.ple &&
        definition->ple_artifact_id() != active_ple_reader.artifact_id())
        throw artifact::ArtifactError("PLE table definition belongs to another artifact");
    if (!definition->config().text.ple)
        placement.reset();
    else if (!placement)
        throw artifact::ArtifactError("missing local Qwen4 PLE placement");
    if (placement == ple::Placement::Host) ple::require_host_placement();
    const auto expert_device = main_experts.value_or(cuda);
    if (cuda.type() != DeviceType::CUDA ||
        (expert_device != cuda && expert_device != Device::cpu()))
        throw artifact::ArtifactError("weight placement requires the selected GPU or CPU");
    std::vector<Device> devices(definition->weight_data().size(), cuda);
    std::vector<Device> banks(definition->expert_banks().size(), cuda);
    for (const auto& layer : definition->weights().text.layers) {
        if (!std::holds_alternative<MoeWeights>(layer.ffn)) continue;
        const auto& w = std::get<MoeWeights>(layer.ffn);
        for (const auto id : {w.gate, w.up, w.down}) devices[id.index] = expert_device;
        banks[w.bank.index] = expert_device;
    }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < devices.size(); ++i)
        for (const auto& part : definition->parameter({i}).binding.parts)
            requests.push_back({part.object, devices[i],
                                devices[i] == Device::cpu() ? artifact::HostAccess::CudaTransfer
                                                            : artifact::HostAccess::CpuOnly});
    std::vector<std::size_t> device_ple;
    std::optional<artifact::MaterializationPlan> ple_storage;
    if (placement == ple::Placement::Device) {
        if (&active_ple_reader == &reader) {
            for (const auto& shard : definition->ple_parameters().shards) {
                device_ple.push_back(requests.size());
                requests.push_back({shard.object, cuda, artifact::HostAccess::CpuOnly});
            }
        } else {
            std::vector<artifact::PlacementRequest> ple_requests;
            ple_requests.reserve(definition->ple_parameters().shards.size());
            for (const auto& shard : definition->ple_parameters().shards) {
                device_ple.push_back(ple_requests.size());
                ple_requests.push_back({shard.object, cuda, artifact::HostAccess::CpuOnly});
            }
            ple_storage = artifact::plan_materialization(active_ple_reader, ple_requests);
        }
    }
    auto storage = artifact::plan_materialization(reader, requests);
    ResolvedLoadPlan out(reader, active_ple_reader, std::move(definition), std::move(storage),
                         std::move(ple_storage), std::move(devices), std::move(banks),
                         std::move(table));
    out.rank_.ple_placement  = placement;
    out.device_ple_requests_ = std::move(device_ple);
    return out;
}

ResolvedLoadPlan resolve_rank_load(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   Device device, const artifact::Reader* ple_reader) {
    if (rank.size == 1)
        return resolve_load(reader, std::move(definition), device, {}, rank.ple_placement, {},
                            ple_reader);
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("rank definition belongs to another artifact");
    const auto& active_ple_reader = ple_reader ? *ple_reader : reader;
    if (definition->config().text.ple &&
        definition->ple_artifact_id() != active_ple_reader.artifact_id())
        throw artifact::ArtifactError("PLE table definition belongs to another artifact");
    if (definition->config().draft)
        throw std::invalid_argument("Qwen4 DFlash2 requires a single GPU");
    if (definition->config().text.ple && rank.ple_placement != ple::Placement::Device)
        throw artifact::ArtifactError("distributed Qwen4 requires Device PLE placement");
    const bool external_ple = definition->config().text.ple && &active_ple_reader != &reader;
    auto selection          = select_weights(reader, *definition, rank, device, !external_ple);
    std::optional<artifact::MaterializationPlan> ple_storage;
    if (external_ple) {
        std::vector<artifact::PlacementRequest> ple_requests;
        ple_requests.reserve(rank.ple_shards.size);
        for (std::uint32_t i = rank.ple_shards.begin;
             i < rank.ple_shards.begin + rank.ple_shards.size; ++i) {
            selection.ple.push_back(ple_requests.size());
            ple_requests.push_back({definition->ple_parameters().shards.at(i).object, device,
                                    artifact::HostAccess::CpuOnly});
        }
        ple_storage = artifact::plan_materialization(active_ple_reader, ple_requests);
    }
    auto storage = artifact::plan_materialization(reader, selection.weights.requests);
    ResolvedLoadPlan out(reader, active_ple_reader, std::move(definition), std::move(storage),
                         std::move(ple_storage), {}, {}, {});
    out.rank_      = std::move(rank);
    out.selection_ = std::move(selection);
    out.parents_.reserve(out.materialization_.tensors.size());
    for (const auto& tensor : out.materialization_.tensors)
        out.parents_.push_back({tensor.geometry, device, nullptr, {}});
    out.descriptions_ =
        bind_selected_weights(out.definition_->weight_data(), out.selection_->weights,
                              out.materialization_.requests, out.parents_);
    return out;
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("load plan was already consumed");
    if (plan.rank_.ple_placement == ple::Placement::Disk) (void)plan.disk_ple_table();
    auto definition         = std::move(plan.definition_);
    auto requests           = std::move(plan.materialization_.requests);
    const auto parent_count = plan.materialization_.tensors.size();
    auto backing            = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                                    device.transfer_view(), observer);
    PleTable table;
    if (plan.rank_.ple_placement) {
        switch (*plan.rank_.ple_placement) {
        case ple::Placement::Host:
            table.emplace<ple::host::Table>(*plan.ple_reader_, definition->ple_parameters());
            break;
        case ple::Placement::Disk:
            table = std::move(plan.disk_ple_);
            break;
        case ple::Placement::Device: {
            const auto& ple_params = definition->ple_parameters();
            const bool nf4         = ple_params.row.format == QType::NF4_G16_E4M3FN;
            const auto& indices =
                plan.selection_ ? plan.selection_->ple : plan.device_ple_requests_;
            DevicePleTable device_table;
            device_table.format = ple_params.row.format;
            device_table.layout = ple_params.row.layout;
            std::vector<artifact::StorageId> ple_requests;
            if (plan.ple_materialization_) {
                ple_requests = std::move(plan.ple_materialization_->requests);
                device_table.backing.emplace(
                    artifact::materialize(*plan.ple_reader_, std::move(*plan.ple_materialization_),
                                          device.transfer_view(), observer));
            }
            const auto& ple_backing = device_table.backing ? *device_table.backing : backing;
            const auto& ple_handles = device_table.backing ? ple_requests : requests;
            if (nf4) {
                device_table.decode =
                    DeviceBuffer(device.device(), indices.size() * sizeof(Nf4Bf16Lut));
            }
            device_table.shards.reserve(indices.size());
            for (std::size_t i = 0; i < indices.size(); ++i) {
                const auto shard_id = plan.rank_.ple_shards.begin + i;
                const auto& shard   = ple_params.shards.at(shard_id);
                const auto& p =
                    ple_backing.parent(ple_handles.at(indices[i]), device.device());
                Tensor decode_tensor;
                if (nf4) {
                    const auto lut    = make_nf4_bf16_lut(shard.divisor);
                    const auto offset = i * sizeof(lut);
                    device_table.decode.copy_from_host(&lut, sizeof(lut), offset);
                    decode_tensor = Tensor(device_table.decode.span().subspan(offset, sizeof(lut)),
                                           DType::BF16, {16, 128});
                }
                device_table.shards.push_back(
                    {{p.data, ple_params.device_shard_bytes(shard), device.device()},
                     std::move(decode_tensor),
                     static_cast<std::uint32_t>(shard.row_end - shard.geometry.shape[0]),
                     static_cast<std::uint32_t>(shard.geometry.shape[0]),
                     ple_params.row.format,
                     ple_params.row.layout});
            }
            table = std::move(device_table);
            break;
        }
        }
    }
    if (plan.selection_) {
        auto out = std::unique_ptr<ModelShard>(
            new ModelShard(definition, std::move(backing), {}, {}, std::move(table)));
        out->rank_ = std::move(plan.rank_);
        out->local_parents_.reserve(parent_count);
        for (std::size_t i = 0; i < parent_count; ++i)
            out->local_parents_.push_back(out->backing_.parent({i}, device.device()));
        out->bound_ = bind_selected_weights(definition->weight_data(), plan.selection_->weights,
                                            requests, out->local_parents_);
        out->local_banks_         = bind_selected_experts(plan.selection_->weights, requests,
                                                          out->local_parents_, device.device());
        out->expert_descriptions_ = std::move(plan.selection_->weights.expert_descriptions);
        return out;
    }
    std::vector<PendingWeight> pending;
    pending.reserve(definition->weight_data().size());
    for (std::size_t i = 0; i < definition->weight_data().size(); ++i) {
        const auto& description = definition->weight_data()[i];
        pending.push_back(
            {definition->parameter({i}), description.uses, description.source_objects});
    }
    auto bound = resolve_weights(std::move(pending), backing, plan.devices_);
    auto banks = moe::bind_banks(definition->expert_banks(), backing, plan.bank_devices_);
    auto out = std::unique_ptr<ModelShard>(new ModelShard(std::move(definition), std::move(backing),
                                                          std::move(bound), std::move(banks),
                                                          std::move(table)));
    out->rank_ = std::move(plan.rank_);
    return out;
}

} // namespace ninfer::models::qwen4
