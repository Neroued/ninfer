#include "models/qwen4_exp/parallel/preparation.h"
#include "models/common/vocabulary.h"
#include "core/platform.h"
#include "distributed/pipeline_link.h"

#include <algorithm>
#include <string>

namespace ninfer::models::qwen4_exp {

RankPreparation::RankPreparation(const artifact::Reader& reader, std::span<const std::byte> payload,
                                 const distributed::RankIdentity& identity, DeviceContext& device,
                                 const distributed::ExecutionTopology& topology,
                                 distributed::CommunicationContext& communication,
                                 const StartupObserver& observer)
    : device_(device) {
    distributed::wire::Decoder in(payload);
    auto request = decode_rank_load(in);
    in.finish();
    const auto& rep = topology.replica_of(identity.rank);
    const auto& dom = topology.domain_of_rank(identity.rank);
    if (request.rank.rank != identity.rank || request.rank.world_size != topology.ranks.size() ||
        request.rank.size != identity.tp.size || request.rank.tp_rank != identity.tp.rank ||
        request.rank.ep_size != identity.ep.size || request.rank.ep_rank != identity.ep.rank ||
        request.rank.dp_size != identity.dp.size || request.rank.dp_rank != identity.dp.rank ||
        request.rank.pp_size != identity.pp.size || request.rank.pp_rank != identity.pp.rank ||
        request.rank.vocab_tp_size != identity.vocab_tp.size ||
        request.rank.vocab_tp_rank != identity.vocab_tp.rank ||
        request.rank.replica_id != rep.replica_id || request.rank.domain_id != dom.domain_id ||
        identity.adp.size != 1)
        throw std::invalid_argument("Qwen4Exp rank plan differs from worker identity");
    if (request.artifact != reader.artifact_id())
        throw artifact::ArtifactError("Qwen4Exp worker artifact differs from coordinator");

    if (identity.tp.size > 1) {
        const auto gid = topology.role_group("tensor", identity.rank);
        if (!gid) throw std::invalid_argument("Qwen4Exp tensor group is absent");
        const auto& group = topology.group(*gid);
        binding_.tensor   = {&communication.group(group.id)};
    }
    if (identity.vocab_tp.size > 1 && request.rank.owns_head) {
        const auto gid = topology.role_group("vocabulary", identity.rank);
        if (!gid) throw std::invalid_argument("Qwen4Exp vocabulary group is absent");
        binding_.vocabulary = {&communication.group(*gid)};
    }
    if (request.rank.owns_ple && request.rank.ple_sharded) {
        const auto gid = topology.role_group("ple", identity.rank);
        if (!gid) throw std::invalid_argument("Qwen4Exp PLE transfer group is absent");
        const auto& group = topology.group(*gid);
        binding_.ple      = {&communication.group(group.id)};
    }
    if (identity.ep.size > identity.tp.size) {
        const auto gid = topology.role_group("expert", identity.rank);
        if (!gid) throw std::invalid_argument("Qwen4Exp expert group is absent");
        binding_.expert = &communication.group(*gid);
    }
    if (identity.pp.rank > 0) {
        const auto role = "pp_stage_" + std::to_string(identity.pp.rank - 1) + "_to_" +
                          std::to_string(identity.pp.rank);
        const auto gid = topology.role_group(role, identity.rank);
        if (!gid) throw std::invalid_argument("Qwen4Exp incoming pipeline link is absent");
        pp_prev_desc_    = topology.group(*gid);
        binding_.pp_prev = &communication.group(*gid);
    }
    if (identity.pp.rank + 1 < identity.pp.size) {
        const auto role = "pp_stage_" + std::to_string(identity.pp.rank) + "_to_" +
                          std::to_string(identity.pp.rank + 1);
        const auto gid = topology.role_group(role, identity.rank);
        if (!gid) throw std::invalid_argument("Qwen4Exp outgoing pipeline link is absent");
        pp_next_desc_    = topology.group(*gid);
        binding_.pp_next = &communication.group(*gid);
    }

    batches_                  = std::make_shared<const BatchExecutionPlan>(std::move(request.batches));
    options_                  = std::move(request.options);
    options_.startup_observer = observer;
    host_reservation_bytes_   = request.host_reservation_bytes;
    control_owner_            = request.control_owner;
    auto definition           = read_definition(reader, models::load_options(options_));
    load_.emplace(resolve_rank_load(reader, std::move(definition), std::move(request.rank),
                                    device_.device()));
    ple_geometry_  = load_->ple_table_geometry();
    profile_       = execution::describe_model(load_->definition(), load_->weight_data(),
                                               load_->expert_data(), load_->rank_plan());
    capacity_plan_ = describe_execution_capacity(profile_, options_, batches_, device_, ple_geometry_);
    const WorkContract contract{describe_execution_shape(*profile_, options_),
                                profile_->config.text.vocabulary,
                                profile_->public_tokens,
                                bool(profile_->mtp),
                                bool(profile_->vision),
                                profile_->control_token_limit,
                                batches_};
    const auto expected_capacity = runtime::ExecutionCapacity::pipeline(
        identity.pp.size, options_.max_concurrency, options_.purpose == EnginePurpose::Generation);
    host_reservation_bytes_ += runtime::protocol::work_payload_memory(
        contract.payload_capacity(static_cast<std::uint32_t>(rep.ranks.size())), expected_capacity,
        static_cast<std::uint32_t>(topology.ranks.size()), control_owner_);
}

runtime::PreparationMemory RankPreparation::memory() const {
    return {load_->materialization().device_capacity_bytes,
            load_->materialization().host_capacity_bytes, host_reservation_bytes_};
}

void RankPreparation::materialize() {
    if (!load_) throw std::logic_error("Qwen4Exp rank weights are already materialized");
    instance_ = std::make_unique<Instance>(
        materialize_model(std::move(*load_), device_, &options_.startup_observer), profile_);
    load_.reset();
}

std::vector<distributed::GroupRequirements> RankPreparation::communication_requirements() const {
    using distributed::Collective;
    using distributed::Reduction;
    const auto plan    = plan_graph_probe(profile_, ple_geometry_, options_, batches_, device_, {});
    const auto& shape  = plan.shape;
    const auto hidden  = std::size_t(profile_->config.text.hidden);
    const auto batch   = std::size_t(shape.max_concurrency);
    const auto decode  = batch * (shape.draft_tokens + 1);
    const auto columns = std::max({batch, decode, std::size_t(shape.prefill_chunk)});

    std::vector<distributed::GroupRequirements> requirements;
    if (binding_.tensor.group && binding_.tensor.group->size() > 1) {
        distributed::GroupRequirements result{binding_.tensor.group->id(), {}, {}};
        auto& work = result.collectives;
        work.push_back({Collective::AllReduce, DType::BF16, hidden, hidden * columns, hidden});
        const auto sequence = execution::sequence_parallel_policy(profile_->local.size);
        if (sequence.minimum_columns &&
            shape.prefill_chunk >= std::uint32_t(sequence.minimum_columns)) {
            const auto local = sequence.partition(dimension(shape.prefill_chunk), 0).segment;
            work.push_back(
                {Collective::ReduceScatter, DType::BF16, hidden, hidden * local, hidden});
            work.push_back({Collective::AllGather, DType::BF16, hidden, hidden * local, hidden});
            if (profile_->mtp) {
                const auto conditioning = std::size_t(profile_->config.text.residual_width());
                for (std::uint32_t owner = 0; owner < profile_->local.size; ++owner)
                    work.push_back({Collective::Broadcast, DType::BF16, conditioning,
                                    conditioning * batch, 1, Reduction::Sum, owner});
            }
        }
        if (plan.workspace.vision)
            for (std::uint32_t root = 0; root < binding_.tensor.group->size(); ++root)
                work.push_back({Collective::Broadcast, DType::BF16, hidden,
                                plan.workspace.vision->output_bytes / dtype_size(DType::BF16),
                                hidden, Reduction::Sum, root});
        requirements.push_back(std::move(result));
    }

    const auto add_or_merge = [&](distributed::GroupRequirements req) {
        auto it = std::find_if(requirements.begin(), requirements.end(),
                               [&](const auto& existing) { return existing.group == req.group; });
        if (it == requirements.end()) {
            requirements.push_back(std::move(req));
            return;
        }
        it->collectives.insert(it->collectives.end(), req.collectives.begin(),
                               req.collectives.end());
        for (const auto& p : req.peers) {
            auto pit = std::find_if(it->peers.begin(), it->peers.end(),
                                    [&](const auto& ep) { return ep.peer == p.peer; });
            if (pit == it->peers.end()) {
                it->peers.push_back(p);
            } else {
                pit->send_bytes    = std::max(pit->send_bytes, p.send_bytes);
                pit->receive_bytes = std::max(pit->receive_bytes, p.receive_bytes);
            }
        }
        if (req.variable_all_to_all) {
            if (!it->variable_all_to_all) {
                it->variable_all_to_all = req.variable_all_to_all;
            } else {
                it->variable_all_to_all->max_peer_send_bytes =
                    std::max(it->variable_all_to_all->max_peer_send_bytes,
                             req.variable_all_to_all->max_peer_send_bytes);
                it->variable_all_to_all->max_peer_receive_bytes =
                    std::max(it->variable_all_to_all->max_peer_receive_bytes,
                             req.variable_all_to_all->max_peer_receive_bytes);
            }
        }
    };

    if (binding_.vocabulary.group && binding_.vocabulary.group->size() > 1 &&
        profile_->local.owns_head) {
        distributed::GroupRequirements vocab_req{binding_.vocabulary.group->id(), {}, {}};
        auto& work = vocab_req.collectives;
        if (profile_->local.vocab_tp_size <= profile_->local.size) {
            if (shape.purpose == EnginePurpose::Generation) {
                constexpr auto candidates = std::size_t(Vocabulary::candidates);
                work.push_back({Collective::AllGather, DType::I64, candidates, candidates * decode,
                                candidates});
                if (profile_->mtp) {
                    constexpr auto records = std::size_t(Vocabulary::candidates_with_lse);
                    work.push_back(
                        {Collective::AllGather, DType::U64, records, records * batch, records});
                    work.push_back({Collective::AllGather, DType::U64, Vocabulary::greedy_with_lse,
                                    Vocabulary::greedy_with_lse * batch,
                                    Vocabulary::greedy_with_lse});
                }
            } else {
                work.push_back({Collective::AllGather, DType::FP32, 3,
                                3 * std::size_t(std::min(shape.prefill_chunk, 1024U)), 3});
            }
            add_or_merge(std::move(vocab_req));
        } else {
            const auto vtp   = profile_->local.vocab_tp_size;
            const auto vocab = profile_->config.text.vocabulary;
            const auto align = (vocab >= 128U * vtp && vocab % 128U == 0) ? 128U : 1U;
            CoupledVocabExecutor::Config vcfg;
            vcfg.hidden           = profile_->config.text.hidden;
            vcfg.total_vocabulary = vocab;
            vcfg.max_slot_columns = static_cast<std::uint32_t>(decode);
            vcfg.shard_ranges.reserve(vtp);
            for (std::uint32_t r = 0; r < vtp; ++r)
                vcfg.shard_ranges.push_back(partition_vocabulary_range(vocab, vtp, r, align));
            add_or_merge(CoupledVocabExecutor::group_requirements(
                binding_.vocabulary.group->id(), profile_->local.vocab_tp_rank, vcfg));
        }
    }

    if (binding_.ple.group && binding_.ple.group->size() > 1 &&
        plan.persistent.buffers.ple_embedding) {
        distributed::GroupRequirements ple_req{binding_.ple.group->id(), {}, {}};
        const auto words =
            profile_->config.text.ple.embedding * dtype_size(DType::BF16) / dtype_size(DType::U32);
        ple_req.collectives.push_back(
            {Collective::AllReduce, DType::U32, words, words * columns, words});
        add_or_merge(std::move(ple_req));
    }
    if (binding_.expert && binding_.expert->size() > 1 && plan.distributed_moe) {
        add_or_merge(moe::distributed_moe_group_requirements(
            binding_.expert->id(), *plan.distributed_moe, binding_.expert->fabric_profile()));
    }
    if (pp_prev_desc_ && plan.persistent.buffers.pp_recv_staging) {
        const auto slot_bytes =
            plan.persistent.buffers.pp_recv_staging->bytes / distributed::PpStageLink::kDefaultSlots;
        requirements.push_back(distributed::PpStageLink::requirements(
            *pp_prev_desc_, profile_->local.rank, slot_bytes));
    }
    if (pp_next_desc_ && plan.persistent.buffers.pp_send_staging) {
        const auto slot_bytes =
            plan.persistent.buffers.pp_send_staging->bytes / distributed::PpStageLink::kDefaultSlots;
        requirements.push_back(distributed::PpStageLink::requirements(
            *pp_next_desc_, profile_->local.rank, slot_bytes));
    }
    return requirements;
}

runtime::RankPreparationReport RankPreparation::report(std::size_t available) const {
    const auto& model  = *instance_->model;
    const auto& s      = model.storage_stats();
    const auto reserve = graph_memory_.rebuild_estimate_bytes;
    return {.capacity             = {capacity_plan_, available > reserve ? available - reserve : 0},
            .weight_bytes         = s.device_capacity_bytes + model.metadata_bytes(),
            .host_weight_bytes    = s.host_capacity_bytes,
            .staging_bytes        = s.peak_staging_bytes,
            .read_bytes           = s.read_bytes,
            .upload_bytes         = s.h2d_bytes,
            .load_seconds         = s.upload_seconds,
            .device_objects       = s.device_object_count,
            .host_objects         = s.host_object_count,
            .preparation_required = options_.use_cuda_graph && profile_->local.pp_size == 1,
            .control_owner        = control_owner_};
}

void RankPreparation::prepare_probe() {
    if (!options_.use_cuda_graph || profile_->local.pp_size > 1) return;
    create_probe(GraphProbeBacking::Inputs);
}

void RankPreparation::prepare_rebuild_probe() {
    if (!options_.use_cuda_graph || profile_->local.pp_size > 1) return;
    create_probe(GraphProbeBacking::StartupWorkingSet);
}

void RankPreparation::create_probe(GraphProbeBacking backing) {
    auto plan =
        plan_graph_probe(profile_, ple_geometry_, options_, batches_, device_, {}, backing);
    probe_ = std::make_unique<RankProgram>(instance_->parameters, std::move(plan), device_,
                                           options_.startup_observer, binding_);
}

void RankPreparation::calibrate() {
    if (!probe_) return;
    graph_memory_ = begin_graph_calibration(
        device_, [&](GraphPreparationMode mode) { return probe_->prepare_execution(mode); },
        [&] { probe_->release_execution(); });
    probe_.reset();
    device_.synchronize();
}

void RankPreparation::calibrate_rebuild() {
    if (!probe_) return;
    complete_graph_calibration(
        graph_memory_, device_,
        [&](GraphPreparationMode mode) { return probe_->prepare_execution(mode); },
        [&] { probe_->release_execution(); });
    probe_.reset();
    device_.synchronize();
}

void RankPreparation::prepare_execution() {
    if (profile_->local.pp_size > 1) return;
    instance_->program->prepare_execution(GraphPreparationMode::Capture);
}

void RankPreparation::prepare(runtime::ContextCapacity capacity, std::size_t available,
                              std::size_t available_host_bytes) {
    if (instance_->program) throw std::logic_error("Qwen4Exp rank Program is already prepared");
    auto options             = options_;
    options.context_capacity = ContextCapacityPolicy::explicit_capacity(capacity.device_bytes);
    const auto reserve       = graph_memory_.rebuild_estimate_bytes;
    auto plan                = plan_execution(profile_, ple_geometry_, options, batches_, device_,
                                              available > reserve ? available - reserve : 0, {},
                                              control_owner_, available_host_bytes);
    if (!plan) {
        const auto control   = control_owner_ && NINFER_SHARED_PHYSICAL_MEMORY
                                   ? capacity_plan_.control_bytes(capacity)
                                   : 0;
        const auto required  = capacity_plan_.reservation_bytes(capacity) + control;
        const auto remaining = available > reserve ? available - reserve : 0;
        throw std::runtime_error("Qwen4Exp rank allocation budget exceeded: required " +
                                 std::to_string(required) + " bytes, available " +
                                 std::to_string(remaining) + " bytes, shortfall " +
                                 std::to_string(required - remaining) + " bytes");
    }
    instance_->program = std::make_unique<RankProgram>(
        instance_->parameters, std::move(*plan), device_, options_.startup_observer, binding_);
}

void RankPreparation::release_resources() {
    if (instance_->program)
        if (const auto graph = instance_->program->graph_memory_observation())
            graph_memory_.rebuild_estimate_bytes =
                std::max(graph_memory_.rebuild_estimate_bytes, graph->preparation_peak_bytes);
    instance_->program.reset();
    device_.synchronize();
}

RankExecutionDescription RankPreparation::describe() const {
    const auto& program = *instance_->program;
    RankExecutionDescription result{program.session_plan(), program.capacity(),
                                    program.resource_budget()};
    result.observation.rank     = profile_->local.rank;
    result.observation.memory   = program.observe_resources();
    result.observation.hardware = device_.properties().name;
    result.observation.physical_memory.emplace();
    if (result.budget.graphs) {
        const auto increment = result.budget.graphs->preparation_increment_bytes;
        const auto peak      = result.budget.graphs->preparation_peak_bytes;
        result.budget.graphs = graph_memory_;
        result.budget.graphs->preparation_increment_bytes = increment;
        result.budget.graphs->preparation_peak_bytes      = peak;
    }
    return result;
}

ExecutionCodec RankPreparation::codec(const distributed::ExecutionTopology& topology) const {
    return ExecutionCodec(instance_->model->definition(), describe(), topology);
}

std::unique_ptr<RankPreparation::Instance> RankPreparation::finish() && {
    if (!instance_ || !instance_->program)
        throw std::logic_error("Qwen4Exp rank Program has not been prepared");
    return std::move(instance_);
}

} // namespace ninfer::models::qwen4_exp
