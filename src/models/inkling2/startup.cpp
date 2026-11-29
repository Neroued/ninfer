#include "models/inkling2/startup.h"

#include "models/common/rank_preparation.h"
#include "models/inkling2/program/graph_inputs.h"
#include "models/inkling2/work.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::inkling2 {

namespace {
bool can_narrow_dspark_targets(const EngineOptions& options) noexcept {
    return options.use_cuda_graph && options.purpose == EnginePurpose::Generation &&
           options.speculative.backend == SpeculativeBackend::DSpark &&
           options.speculative.length_policy == SpeculativeLengthPolicy::Adaptive &&
           options.speculative.draft_tokens >= 2;
}
} // namespace

RankPreparation::RankPreparation(const artifact::Reader& reader, RankLoadRequest request,
                                 DeviceContext& device)
    : device_(device), options_(std::move(request.options)), control_owner_(request.control_owner) {
    if (request.artifact != reader.artifact_id())
        throw artifact::ArtifactError("Inkling2 worker artifact differs from coordinator");
    auto definition = read_definition(reader, load_options(options_));
    load_.emplace(
        resolve_rank_load(reader, std::move(definition), std::move(request.rank), device.device()));
    memory_      = {load_->materialization().device_capacity_bytes,
                    load_->materialization().host_capacity_bytes, request.host_reservation_bytes};
    auto profile = execution::describe_model(load_->definition(), load_->weight_data(),
                                             load_->expert_data(), load_->rank_plan());
    plan_        = plan_execution(std::move(profile), options_, device.multiprocessor_count(),
                                  std::move(request.batches));
    capacity_    = describe_execution_capacity(plan_);
}

RankPreparation::~RankPreparation() = default;

runtime::PreparationMemory RankPreparation::memory() const { return memory_; }

void RankPreparation::materialize() {
    if (!load_) throw std::logic_error("Inkling2 rank weights are already materialized");
    instance_ = std::make_unique<Instance>(
        materialize_model(std::move(*load_), device_, &options_.startup_observer), plan_.profile);
    load_.reset();
}

runtime::RankPreparationReport RankPreparation::report(std::size_t available) const {
    return rank_preparation::make_report("Inkling2", instance_, capacity_, graph_memory_,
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
    auto resources                          = std::make_unique<Resources>(std::move(plan), device_);
    probe_ = std::make_unique<RankProgram>(instance_->parameters, std::move(resources), device_);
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
        "Inkling2", instance_, capacity_, graph_memory_, control_owner_, capacity, available,
        available_host);
    auto resources = std::make_unique<Resources>(std::move(plan), device_);
    instance_->program =
        std::make_unique<RankProgram>(instance_->parameters, std::move(resources), device_);
}

void RankPreparation::release_resources() {
    rank_preparation::release_program(instance_, graph_memory_);
}

void RankPreparation::select_narrow_targets(bool enabled, GraphMemorySummary measured) {
    if ((enabled && (!plan_.use_cuda_graph || !can_narrow_dspark_targets(options_))) ||
        (instance_ && instance_->program))
        throw std::logic_error("Inkling2 cannot change the decode graph catalog");
    probe_.reset();
    plan_.shape.narrow_dspark_targets = enabled;
    plan_.decode_routes               = make_decode_routes(plan_.shape, *plan_.batches);
    graph_memory_                     = measured;
}

PreparedRankDescription RankPreparation::describe() const {
    if (!instance_ || !instance_->program)
        throw std::logic_error("Inkling2 resources have not been prepared");
    const auto& p = instance_->program->plan();
    PreparedRankDescription out{{.rank    = p.profile->local.rank,
                                 .shape   = p.shape,
                                 .batches = p.batches->spec(),
                                 .state   = describe_state(p.state),
                                 .context = describe_context(p)}};
    rank_preparation::populate_budget_and_observation(
        out, *instance_->program, device_, out.rank, graph_memory_, plan_.use_cuda_graph);
    out.caches.push_back(p.main.page.geometry);
    if (p.dspark) out.caches.push_back(p.dspark->page.geometry);
    if (p.workspace.vision) out.vision_max_features = p.workspace.vision->max_features;
    return out;
}

std::unique_ptr<RankPreparation::Instance> RankPreparation::finish() && {
    if (!instance_ || !instance_->program)
        throw std::logic_error("Inkling2 execution resources have not been prepared");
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
    : definition_(read_definition(reader, load_options(options))) {
    if (reader.artifact_id() != rank.artifact_id())
        throw artifact::ArtifactError("Inkling2 local artifact differs from coordinator");
    rank_ = options.deployment ? plan_parallel(*definition_, *options.deployment).ranks.at(0)
                               : plan_single_rank(*definition_);
    if (rank_.size != 1) throw std::invalid_argument("Inkling2 local startup requires one rank");
}

Frontend Startup::frontend(const EngineOptions& options) const {
    return create_frontend(*definition_, options);
}

bool Startup::narrow_targets(const EngineOptions& options) const noexcept {
    return can_narrow_dspark_targets(options);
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
                        .host_reservation_bytes =
                            options.enable_vision ? options.media_live_bytes : 0,
                        .control_owner = true},
        device);
}

PreparedSession Startup::session(const PreparedRankDescription& rank,
                                 std::uint32_t interval) const {
    ParallelPlan group;
    group.ranks.push_back(rank_);
    const RankResourceDescription& context = rank;
    return prepare_session(definition_, prepare_context(group, {&context, 1}), interval,
                           rank.vision_max_features);
}

std::string Startup::prefill_signature(std::uint32_t chunk) const {
    const auto& c = definition_->config().text;
    return "inkling2:h=" + std::to_string(c.hidden) +
           ";logical=" + std::to_string(c.logical_layer_count()) +
           ";chunk=" + std::to_string(chunk);
}

} // namespace ninfer::models::inkling2
