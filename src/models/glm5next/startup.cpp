#include "models/glm5next/startup.h"

#include "models/common/rank_preparation.h"
#include "models/glm5next/program/graph_inputs.h"

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace ninfer::models::glm5next {

KvCacheVectorFormat index_format_from_environment() {
    const auto* value = std::getenv("NINFER_KPOOL_INDEXER_BF16");
    if (!value || std::string_view(value) == "0")
        return KvCacheVectorFormat::Fp8E4m3fnGroup128Ue8m0;
    if (std::string_view(value) == "1") return KvCacheVectorFormat::BFloat16;
    throw std::invalid_argument("NINFER_KPOOL_INDEXER_BF16 must be 0 or 1");
}

bool can_narrow_dflash_targets(const EngineOptions& options) noexcept {
    return options.use_cuda_graph && options.purpose == EnginePurpose::Generation &&
           options.speculative.length_policy == SpeculativeLengthPolicy::Adaptive &&
           options.speculative.backend == SpeculativeBackend::DFlash2 &&
           options.speculative.draft_tokens >= 5;
}

RankPreparation::RankPreparation(const artifact::Reader& reader, RankLoadRequest request,
                                 DeviceContext& device, ContextCommunication peer,
                                 const distributed::Group* expert_group)
    : device_(device), options_(std::move(request.options)), peer_(peer),
      expert_group_(expert_group), control_owner_(request.control_owner) {
    if (request.artifact != reader.artifact_id())
        throw artifact::ArtifactError("GLM5Next worker artifact differs from coordinator");
    auto definition = read_definition(reader, load_options(options_));
    load_.emplace(
        resolve_rank_load(reader, std::move(definition), std::move(request.rank), device.device()));
    memory_      = {load_->materialization().device_capacity_bytes,
                    load_->materialization().host_capacity_bytes, request.host_reservation_bytes};
    auto profile = execution::describe_model(load_->definition(), load_->weight_data(),
                                             load_->expert_data(), load_->rank_plan());
#if NINFER_ENABLE_DISTRIBUTED
    const auto expert_fabric =
        expert_group_ ? expert_group_->fabric_profile() : distributed::GroupFabricProfile{};
    plan_ = plan_execution(std::move(profile), options_, request.index_format,
                           device.multiprocessor_count(), std::move(request.batches),
                           expert_fabric);
#else
    plan_ = plan_execution(std::move(profile), options_, request.index_format,
                           device.multiprocessor_count(), std::move(request.batches));
#endif
    if (request.narrow_dflash_targets) select_narrow_targets(true);
    capacity_ = describe_execution_capacity(plan_);
}

RankPreparation::~RankPreparation() = default;

runtime::PreparationMemory RankPreparation::memory() const { return memory_; }

void RankPreparation::materialize() {
    if (!load_) throw std::logic_error("GLM5Next rank weights are already materialized");
    instance_ = std::make_unique<Instance>(
        materialize_model(std::move(*load_), device_, &options_.startup_observer), plan_.profile);
    load_.reset();
}

runtime::RankPreparationReport RankPreparation::report(std::size_t available) const {
    return rank_preparation::make_report("GLM5Next", instance_, capacity_, graph_memory_,
                                         plan_.use_cuda_graph, control_owner_, available);
}

void RankPreparation::prepare_probe() {
    if (!plan_.use_cuda_graph) return;
    create_probe(detail::graph_context_bytes(plan_));
}

void RankPreparation::prepare_rebuild_probe() {
    if (!plan_.use_cuda_graph) return;
    create_probe(capacity_.minimum_capacity().device_bytes);
}

void RankPreparation::create_probe(std::size_t context_bytes) {
    auto plan                               = plan_;
    plan.capacity                           = {};
    plan.capacity.device_bytes              = context_bytes;
    plan.capacity.runtime_reservation_bytes = plan.reservation_bytes();
    auto resources = std::make_unique<Resources>(std::move(plan), device_, ContextCommunication{},
                                                 expert_group_, vocab_binding_.group);
    probe_ = std::make_unique<RankProgram>(instance_->parameters, std::move(resources), device_,
                                           binding_, expert_group_, vocab_binding_);
}

void RankPreparation::calibrate() {
    rank_preparation::calibrate_probe(device_, probe_, graph_memory_);
}

void RankPreparation::calibrate_rebuild() {
    rank_preparation::calibrate_rebuild_probe(device_, probe_, graph_memory_);
}

void RankPreparation::prepare_execution() {
    instance_->program->prepare_execution(GraphPreparationMode::Capture);
}

void RankPreparation::prepare(runtime::ContextCapacity capacity, std::size_t available,
                              std::size_t available_host) {
    auto plan     = plan_;
    plan.capacity = rank_preparation::resolve_prepare_capacity(
        "GLM5Next", instance_, capacity_, graph_memory_, control_owner_, capacity, available,
        available_host);
    auto resources     = std::make_unique<Resources>(std::move(plan), device_, peer_, expert_group_,
                                                     vocab_binding_.group);
    instance_->program = std::make_unique<RankProgram>(instance_->parameters, std::move(resources),
                                                       device_, binding_, expert_group_,
                                                       vocab_binding_);
}

void RankPreparation::release_resources() {
    rank_preparation::release_program(instance_, graph_memory_);
}

void RankPreparation::reconfigure(std::span<const std::byte> payload) {
    if (payload.size() != 1)
        throw std::invalid_argument("GLM5Next Phase-2 reconfigure payload has invalid size");
    select_narrow_targets(payload[0] != std::byte{0});
}

void RankPreparation::select_narrow_targets(bool enabled, GraphMemorySummary measured) {
    if ((enabled && !can_narrow_dflash_targets(options_)) || (instance_ && instance_->program))
        throw std::logic_error("GLM5Next cannot change the decode graph catalog");
    probe_.reset();
    plan_.shape.narrow_dflash_targets = enabled;
    plan_.decode_routes               = make_decode_routes(plan_.shape, *plan_.batches);
    graph_memory_                     = measured;
}

RankResourceDescription RankPreparation::describe() const {
    if (!instance_ || !instance_->program)
        throw std::logic_error("GLM5Next resources have not been prepared");
    const auto& p = instance_->program->plan();
    RankResourceDescription out{.rank    = p.profile->local.global_rank,
                                .shape   = p.shape,
                                .batches = p.batches->spec(),
                                .state   = describe_state(p.state),
                                .context = describe_context(p)};
    rank_preparation::populate_budget_and_observation(
        out, *instance_->program, device_, p.profile->local.global_rank, graph_memory_,
        plan_.use_cuda_graph);
    out.caches.push_back(p.main.cache.page.geometry);
    if (p.mtp) out.caches.push_back(p.mtp->cache.page.geometry);
    if (p.workspace.vision) out.vision_max_features = p.workspace.vision->max_features;
    return out;
}

std::unique_ptr<RankPreparation::Instance> RankPreparation::finish() && {
    if (!instance_ || !instance_->program)
        throw std::logic_error("GLM5Next execution resources have not been prepared");
    return std::move(instance_);
}

Frontend create_frontend(const ModelDefinition& definition, const EngineOptions& o) {
    return make_frontend(definition.resources(),
                         {o.chat_template_path, o.grammar_cache_bytes,
                          definition.config().vision.has_value(), o.max_context,
                          o.media_cache_bytes, o.media_live_bytes, o.media_preprocess_threads});
}

Startup::Startup(const artifact::Reader& reader, const artifact::Reader& rank,
                 const EngineOptions& options, Device)
    : definition_(read_definition(reader, load_options(options))),
      index_format_(index_format_from_environment()) {
    if (reader.artifact_id() != rank.artifact_id())
        throw artifact::ArtifactError("GLM5Next local artifact differs from coordinator");
    rank_ = options.deployment ? plan_parallel(*definition_, *options.deployment).ranks.at(0)
                               : plan_single_rank(*definition_);
    if (rank_.world_size != 1) throw std::invalid_argument("GLM5Next local startup requires one rank");
}

Frontend Startup::frontend(const EngineOptions& options) const {
    return create_frontend(*definition_, options);
}

bool Startup::narrow_targets(const EngineOptions& options) const noexcept {
    return can_narrow_dflash_targets(options);
}

std::unique_ptr<RankPreparation> Startup::preparation(const artifact::Reader& reader,
                                                      const EngineOptions& options,
                                                      DeviceContext& device) const {
    return std::make_unique<RankPreparation>(
        reader,
        RankLoadRequest{.artifact = definition_->artifact_id(),
                        .rank     = rank_,
                        .options  = options,
                        .batches  = make_batch_execution_spec(
                            options.max_concurrency, 1,
                            options.use_cuda_graph && options.purpose == EnginePurpose::Generation),
                        .index_format = index_format_,
                        .host_reservation_bytes =
                            options.enable_vision ? options.media_live_bytes : 0,
                        .control_owner = true},
        device);
}

PreparedSession Startup::session(const RankResourceDescription& rank,
                                 std::uint32_t interval) const {
    ParallelPlan group;
    group.ranks.push_back(rank_);
    return prepare_session(definition_, prepare_context(group, {&rank, 1}), interval);
}

std::string prefill_signature(const ModelDefinition& d, std::uint32_t chunk, std::uint32_t ranks,
                              std::uint32_t ep_size) {
    const auto& c = d.config().text;
    return "glm5next:h=" + std::to_string(c.hidden) + ";layers=" + std::to_string(c.layers.size()) +
           ";chunk=" + std::to_string(chunk) + ";tp=" + std::to_string(ranks) +
           ";ep=" + std::to_string(ep_size) + ";adp=" + std::to_string(ranks);
}

std::string Startup::prefill_signature(std::uint32_t chunk) const {
    return glm5next::prefill_signature(*definition_, chunk, 1, 1);
}

} // namespace ninfer::models::glm5next
