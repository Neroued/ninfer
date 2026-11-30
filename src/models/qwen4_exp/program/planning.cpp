#include "models/qwen4_exp/program/planning.h"
#include "models/qwen4_exp/parallel/plan.h"
#include "models/qwen4_exp/session/planning.h"
#include "core/platform.h"
#include "models/common/context/storage.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <numeric>

namespace ninfer::models::qwen4_exp {
namespace {
PersistentLayout persistent(const execution::ModelProfile& p, const EngineOptions& o) {
    LayoutBuilder b;
    PersistentLayout out;
    out.state = plan_state_image(p.config, p.local.gdn, o.linear_state_dtype,
                                 {.gdn_layers = p.local.gdn_layers,
                                  .qsa_layers = p.local.qsa_layers,
                                  .owns_ple   = p.local.owns_ple,
                                  .owns_head  = p.local.owns_head,
                                  .owns_mtp   = p.local.owns_mtp});
    out.main  = plan_qsa_cache(b, p.local.qsa, p.local.qsa_layers, o.max_context, o.max_concurrency,
                               o.kv_cache);
    if (p.mtp)
        out.mtp = plan_qsa_cache(b, p.local.qsa, 1, o.max_context, o.max_concurrency, o.kv_cache);
    out.buffers = plan_buffers(b, p.config, o, o.prefill_chunk, p.public_tokens, p.local.gdn,
                               p.local.vocabulary, p.local.size,
                               p.ple_placement == ple::Placement::Device,
                               {.gdn_layers  = p.local.gdn_layers,
                                .qsa_layers  = p.local.qsa_layers,
                                .pp_rank     = p.local.pp_rank,
                                .pp_size     = p.local.pp_size,
                                .vocab_ranks = p.local.vocab_tp_size,
                                .owns_ple    = p.local.owns_ple,
                                .owns_head   = p.local.owns_head,
                                .owns_mtp    = p.local.owns_mtp,
                                .owns_vision = p.local.owns_vision});
    out.bytes   = b.finish(256);
    return out;
}

} // namespace

std::shared_ptr<const moe::Plan> describe_moe_plan(const execution::ModelProfile& p,
                                                   const MoeOptions& o) {
    if (o.expert_priority && o.expert_priority->size() != p.text.layers.size())
        throw std::invalid_argument("expert priority must cover every Main layer");
    std::vector<moe::LayerSpec> layers;
    for (std::size_t i = 0; i < p.text.layers.size(); ++i) {
        const auto& m = p.text.layers[i].moe;
        moe::LayerSpec layer{m.bank, m.math, ops::MoeEpilogue::Write, {}, {64, 15}};
        if (o.expert_priority)
            layer.priority = (*o.expert_priority)[i];
        else if (const auto priority = default_expert_priority(p.config.text, i); !priority.empty())
            layer.priority.assign(priority.begin(), priority.end());
        else {
            layer.priority.resize(m.math.routed.experts);
            std::iota(layer.priority.begin(), layer.priority.end(), 0U);
        }
        layers.push_back(std::move(layer));
    }
    std::vector<ExpertBankCacheSpec> banks;
    for (const auto& bank : p.banks) banks.push_back({bank.gate_up, bank.down, true});
    for (const auto& layer : layers) banks[layer.bank.index].resident = false;
    return moe::describe_plan(banks, layers);
}

namespace {
EngineOptions options(const execution::ModelProfile& profile, const EngineOptions& supplied) {
    auto o = supplied;
    if (load_options(o) != profile.options || o.max_concurrency == 0 || !o.max_context ||
        o.max_context > profile.config.text.max_context)
        throw std::invalid_argument(
            "execution options differ from selected Qwen4Exp components or domain");
    if (o.speculative.backend == SpeculativeBackend::None) {
        if (o.speculative.draft_tokens || o.speculative.proposal_head != ProposalHead::Full)
            throw std::invalid_argument("disabled MTP requires zero drafts and the full head");
    } else if (o.speculative.backend != SpeculativeBackend::Mtp || !o.speculative.draft_tokens ||
               o.speculative.draft_tokens > 5)
        throw std::invalid_argument("Qwen4Exp MTP draft count must be in [1,5]");
    if (o.purpose == EnginePurpose::CausalScoring &&
        (o.max_concurrency != 1 || o.enable_vision ||
         o.speculative.backend != SpeculativeBackend::None))
        throw std::invalid_argument("scoring requires normalized single-lane text options");
    if (!o.prefill_chunk) o.prefill_chunk = 4096;
    if (o.prefill_chunk % 128)
        throw std::invalid_argument("prefill chunk must be a multiple of 128");
    o.prefill_chunk = std::min(o.prefill_chunk, o.max_context);
    return o;
}

ExecutionPlan physical_plan(std::shared_ptr<const execution::ModelProfile> profile,
                            ple::disk::TableGeometry table, const EngineOptions& o,
                            std::shared_ptr<const BatchExecutionPlan> batches,
                            DeviceContext& device, const moe::Plan* schedule,
                            const distributed::GroupFabricProfile& expert_fabric = {}) {
    ExecutionPlan out;
    if (!batches || batches->resident_capacity() != o.max_concurrency ||
        batches->attention_owners() != 1)
        throw std::invalid_argument("Qwen4Exp batch plan differs from execution configuration");
    out.batches = std::move(batches);
    out.profile = std::move(profile);
    out.shape   = describe_execution_shape(*out.profile, o);
    if (out.shape.cuda_graph)
        out.decode_routes = std::make_shared<const speculative::DecodeGraphRoutes>(
            *out.batches, o.speculative.backend, out.shape.draft_tokens);
    out.persistent        = persistent(*out.profile, o);
    out.workspace         = execution::plan_workspace(*out.profile, o, o.prefill_chunk,
                                                      device.multiprocessor_count(), schedule);
    out.ple.max_rows      = o.max_concurrency;
    out.ple.max_positions = dimension(std::max<std::uint64_t>(
        o.prefill_chunk, std::uint64_t(o.max_concurrency) * (o.speculative.draft_tokens + 1)));
    if (out.profile->local.ep_size > out.profile->local.size &&
        !out.profile->text.layers.empty()) {
        moe::DistributedMoeConfig dcfg;
        dcfg.hidden           = out.profile->config.text.hidden;
        dcfg.experts          = out.profile->config.text.moe.experts;
        dcfg.top_k            = out.profile->config.text.moe.top_k;
        dcfg.max_local_tokens = out.ple.max_positions;
        if (o.deployment && !o.deployment->moe_backend.empty())
            dcfg.backend_name = o.deployment->moe_backend;
        // DistributedMoeBackend returns semantically complete FFN output (Routed + Shared) and
        // TextRun::combine() skips TP reduce_output() for distributed_moe layers, so each rank
        // owns the local tokens it submits (full local batch or SP local slice).
        dcfg.geometry = {.tp_rank  = out.profile->local.tp_rank,
                         .tp_size  = out.profile->local.size,
                         .adp_rank = out.profile->local.tp_rank,
                         .adp_size = out.profile->local.size,
                         .ep_rank  = out.profile->local.ep_rank,
                         .ep_size  = out.profile->local.ep_size,
                         .dp_rank  = out.profile->local.dp_rank,
                         .dp_size  = out.profile->local.dp_size};
        const bool coupled_mtp =
            out.profile->mtp.has_value() && out.profile->local.mtp_ep_size > out.profile->local.size;
        dcfg.layer_placements.reserve(out.profile->text.layers.size() + (coupled_mtp ? 1U : 0U));
        for (std::size_t i = 0; i < out.profile->text.layers.size(); ++i) {
            const auto global_l = out.profile->local.layer_begin + static_cast<std::uint32_t>(i);
            dcfg.layer_placements.push_back(expert_placement_for_layer(
                out.profile->config.text, global_l, out.profile->local.ep_size,
                out.profile->local.size, out.profile->local.tp_rank));
        }
        if (coupled_mtp) {
            dcfg.layer_placements.push_back(expert_placement_for_layer(
                out.profile->config.text,
                static_cast<std::uint32_t>(out.profile->config.text.layers.size()),
                out.profile->local.mtp_ep_size, out.profile->local.size,
                out.profile->local.tp_rank));
        }
        const auto chunk_cap =
            static_cast<std::int32_t>(moe::distributed_moe_chunk_capacity(dcfg));
        dcfg.routed_weights_quantized =
            (out.profile->text.layers.front().moe.math.routed.ffn.gate_up_type != QType::BF16);
        std::size_t shared_ws = 0;
        for (const auto& layer : out.profile->text.layers) {
            shared_ws = std::max(shared_ws, ops::routed_swiglu_workspace_capacity_bytes(
                                                layer.moe.math.routed, layer.moe.math.shared,
                                                ops::ExpertSubsetKind::None, DType::BF16,
                                                ops::MoeEpilogue::Write, 1, chunk_cap));
        }
        if (coupled_mtp) {
            const auto& mm = out.profile->mtp->layer.moe.math;
            shared_ws      = std::max(
                shared_ws, ops::routed_swiglu_workspace_capacity_bytes(
                               mm.routed, mm.shared, ops::ExpertSubsetKind::None, DType::BF16,
                               ops::MoeEpilogue::Write, 1, chunk_cap));
        }
        dcfg.shared_workspace_bytes = shared_ws;
        out.distributed_moe_memory  = moe::distributed_moe_memory_bytes(dcfg, expert_fabric);
        out.distributed_moe         = std::move(dcfg);
    }
#if NINFER_ENABLE_DISTRIBUTED
    if (o.purpose == EnginePurpose::Generation && out.profile->local.owns_head &&
        out.profile->local.vocab_tp_size > out.profile->local.size) {
        const auto& local = out.profile->local;
        const auto max_slot_cols = std::max<std::uint32_t>(
            1U, static_cast<std::uint32_t>(std::uint64_t(o.max_concurrency) *
                                           (o.speculative.draft_tokens + 1ULL)));
        auto vcfg = CoupledVocabExecutor::make_config(
            out.profile->config.text.hidden, out.profile->config.text.vocabulary, max_slot_cols,
            local.vocab_tp_size, out.profile->public_tokens);
        out.coupled_vocab_device_bytes =
            CoupledVocabExecutor::device_memory_bytes(local.vocab_tp_rank, vcfg);
        out.coupled_vocab = std::move(vcfg);
    }
#endif
    if (out.profile->local.owns_ple && out.profile->ple_placement == ple::Placement::Disk) {
        out.ple_upload        = ple::UploadSlots::memory(out.ple.max_positions, 2);
        out.ple_prepare_bytes = ple::disk::PrepareService::memory_bytes(table, out.ple, 2);
    }
    if (out.profile->local.world_size > 1 && o.context_cache.host_capacity_bytes.value_or(0)) {
        throw std::invalid_argument("Qwen4Exp distributed context uses device-resident storage");
    }
    out.host_context_bytes =
        out.profile->local.world_size > 1
            ? 0
            : context::host_context_capacity(o.context_cache.host_capacity_bytes,
                                             out.persistent.state.images.image_bytes);
    const auto compute_slots = runtime::ExecutionCapacity::pipeline(
                                   out.profile->local.pp_size, o.max_concurrency,
                                   o.purpose == EnginePurpose::Generation)
                                   .compute_frames;
    const auto align_slot = [](std::size_t bytes, std::size_t alignment) {
        const auto a = std::max<std::size_t>(256U, alignment);
        return (bytes + a - 1U) & ~(a - 1U);
    };
    out.compute_frame_slots  = compute_slots;
    out.pinned_io_slot_bytes = align_slot(out.persistent.buffers.host_region.bytes,
                                          out.persistent.buffers.host_region.alignment);
    out.pinned_io_bytes      = out.pinned_io_slot_bytes * compute_slots;
    if (out.persistent.buffers.mtp && out.profile->local.owns_ple &&
        out.profile->ple_placement == ple::Placement::Disk)
        out.pinned_ple_handoff_bytes =
            2ULL * o.speculative.draft_tokens * o.max_concurrency * sizeof(TokenId);
    if (out.persistent.buffers.mtp && out.profile->local.owns_ple &&
        out.profile->ple_placement == ple::Placement::Device)
        out.pinned_draft_bytes =
            (o.speculative.draft_tokens + 1) * o.max_concurrency * sizeof(TokenId);
    if (out.persistent.buffers.sampled_ids) {
        out.pinned_sampling_slot_bytes = align_slot(
            out.persistent.buffers.grammar_masks->region.bytes, 256U);
        out.pinned_sampling_bytes = out.pinned_sampling_slot_bytes * compute_slots;
        const auto& buffers       = out.persistent.buffers;
        const auto& end =
            buffers.draft_confidences ? *buffers.draft_confidences : *buffers.output_counts;
        const auto slot_bytes = align_slot(
            end.region.offset + end.region.bytes - buffers.sampled_ids->region.offset, 256U);
        out.pinned_output_slot_bytes = slot_bytes;
        out.pinned_output_bytes      = slot_bytes * compute_slots;
    }
    if (o.purpose == EnginePurpose::CausalScoring && out.profile->local.owns_head) {
        const auto slot_bytes = align_slot(std::min(o.prefill_chunk, 1024U) * sizeof(float), 256U);
        out.pinned_output_slot_bytes = slot_bytes;
        out.pinned_output_bytes      = slot_bytes * compute_slots;
    }
    return out;
}
} // namespace

ExecutionShape describe_execution_shape(const execution::ModelProfile& profile,
                                        const EngineOptions& supplied) {
    const auto o = options(profile, supplied);
    return {o.max_context,
            o.max_concurrency,
            o.prefill_chunk,
            o.speculative.draft_tokens,
            o.kv_cache,
            o.purpose,
            o.context_cache.enabled,
            o.use_cuda_graph && profile.local.pp_size == 1,
            o.observability.gpu_timing,
            o.speculative.length_policy,
            o.linear_state_dtype};
}

std::size_t ExecutionPlan::device_bytes() const {
    return capacity.device_bytes + persistent.bytes + workspace.bytes + ple_upload.device_bytes +
           distributed_moe_memory.device_bytes + coupled_vocab_device_bytes +
           (workspace.vision ? workspace.vision->output_bytes : 0) +
           (moe ? moe->description().device_bytes : 0);
}

std::size_t ExecutionPlan::pinned_context_bytes() const {
    const auto mapping_elements = [](const QsaCacheLayout& pool) {
        return std::size_t(pool.tables.spec.logical_page_capacity) * pool.tables.spec.table_rows;
    };
    const auto elements = mapping_elements(persistent.main) +
                          (persistent.mtp ? mapping_elements(*persistent.mtp) : 0);
    const auto compute_slots = std::max<std::size_t>(1U, compute_frame_slots);
    return (compute_slots + 1U) * elements * sizeof(std::int64_t);
}

std::size_t ExecutionPlan::pinned_aux_slot_bytes() const {
    return (std::size_t(std::max(1024U, persistent.buffers.batch.max_positions)) * sizeof(TokenId) +
            255U) &
           ~std::size_t(255U);
}

std::size_t ExecutionPlan::pinned_aux_bytes() const {
    return pinned_aux_slot_bytes() * std::max<std::size_t>(1U, compute_frame_slots);
}

std::size_t ExecutionPlan::pinned_context_counts_bytes() const {
    return persistent.buffers.token_counts
               ? std::size_t(profile->public_tokens) * sizeof(std::int32_t)
               : 0;
}

std::size_t ExecutionPlan::host_reservation_bytes() const {
    const auto expert =
        moe ? moe->description().bridge_pinned_bytes + moe->description().cpu_workspace_bytes : 0;
    return host_context_bytes + pinned_draft_bytes + ple_prepare_bytes +
           ple_upload.ordinary_host_bytes + ple_upload.pinned_host_bytes + pinned_io_bytes +
           pinned_output_bytes + pinned_sampling_bytes + pinned_ple_handoff_bytes +
           pinned_context_bytes() + pinned_aux_bytes() + pinned_context_counts_bytes() +
           distributed_moe_memory.host_bytes + expert +
           (workspace.vision ? workspace.vision->encoder.host_staging_bytes : 0);
}

std::size_t ExecutionPlan::device_reservation_bytes() const {
    return device_bytes() + ((NINFER_SHARED_PHYSICAL_MEMORY != 0) ? host_reservation_bytes() : 0);
}

namespace {
runtime::ContextCapacityPlan capacity_plan(const ExecutionPlan& base, const EngineOptions& o) {
    runtime::ContextCapacityPlan plan;
    const auto& state = base.persistent.state.images;
    plan.records.push_back({state.image_bytes, state.alignment});
    plan.records.push_back(
        {base.persistent.main.pages.page_bytes, base.persistent.main.pages.alignment});
    if (base.persistent.mtp)
        plan.records.push_back(
            {base.persistent.mtp->pages.page_bytes, base.persistent.mtp->pages.alignment});
    const auto geometry = describe_context_pool(plan.records);
    const auto work     = [&](std::string name, std::uint32_t states, std::uint32_t main,
                          std::uint32_t mtp) {
        runtime::ContextStartupWorkingSet set{std::move(name)};
        set.records.push_back({geometry.spec_classes[0], states});
        set.records.push_back({geometry.spec_classes[1], main});
        if (base.persistent.mtp) set.records.push_back({geometry.spec_classes[2], mtp});
        return set;
    };
    const auto pages = [](std::uint64_t tokens) {
        return static_cast<std::uint32_t>((tokens + 63) / 64);
    };
    auto maximum   = work("maximum context", 1, pages(o.max_context),
                          pages(o.max_context ? o.max_context - 1 : 0));
    plan.reference = {o.max_context, 1, geometry.required_bytes(maximum.records)};
    plan.working_sets.push_back(std::move(maximum));
    const auto short_tokens = std::min<std::uint64_t>(
        o.max_context, std::uint64_t(o.prefill_chunk) + o.speculative.draft_tokens + 1);
    plan.working_sets.push_back(
        work("concurrent requests", o.max_concurrency, o.max_concurrency * pages(short_tokens),
             o.max_concurrency * pages(short_tokens ? short_tokens - 1 : 0)));
    plan.fixed_device_bytes = base.device_reservation_bytes();
    plan.fixed_host_bytes   = base.host_reservation_bytes();
    plan.metadata           = session_metadata_plan(base, geometry);
    return plan;
}
} // namespace

std::optional<ExecutionPlan> plan_execution(std::shared_ptr<const execution::ModelProfile> profile,
                                            ple::disk::TableGeometry table,
                                            const EngineOptions& supplied,
                                            std::shared_ptr<const BatchExecutionPlan> batches,
                                            DeviceContext& device, std::size_t available,
                                            std::shared_ptr<const moe::Plan> prototype,
                                            bool control_owner, std::size_t available_host_bytes,
                                            const distributed::GroupFabricProfile& expert_fabric) {
    if (!profile) throw std::invalid_argument("execution planning requires a model profile");
    const auto o = options(*profile, supplied);
    auto out     = physical_plan(std::move(profile), table, o, std::move(batches), device,
                                 prototype.get(), expert_fabric);
    auto budget        = capacity_plan(out, o);
    const auto& policy = o.context_capacity;
    if (prototype) {
        const auto capacity = policy.mode == ContextCapacityMode::Explicit
                                  ? runtime::ContextCapacity{policy.explicit_bytes}
                                  : budget.minimum_capacity();
        const auto required =
            budget.reservation_bytes(capacity) +
            ((control_owner && NINFER_SHARED_PHYSICAL_MEMORY != 0) ? budget.control_bytes(capacity)
                                                                   : 0);
        if (required > available) return {};
        const auto geometries =
            moe::decode_geometries(*out.batches, o.speculative.draft_tokens + 1);
        out.moe = prototype->resolve(available - required, out.ple.max_positions, geometries,
                                     o.moe.cpu_workers);
        if (!out.moe) return {};
        out.workspace = execution::plan_workspace(*out.profile, o, o.prefill_chunk,
                                                  device.multiprocessor_count(), out.moe.get());
        budget        = capacity_plan(out, o);
    }
    const auto minimum  = budget.minimum_capacity();
    const auto required = policy.mode == ContextCapacityMode::Explicit
                              ? runtime::ContextCapacity{policy.explicit_bytes}
                              : minimum;
    const auto reserved = budget.reservation_bytes(required);
    const auto metadata =
        (control_owner && NINFER_SHARED_PHYSICAL_MEMORY != 0) ? budget.control_bytes(required) : 0;
    if (reserved > available || metadata > available - reserved) return {};
    out.capacity =
        runtime::resolve_context_capacity(policy, budget, available, available_host_bytes,
                                          NINFER_SHARED_PHYSICAL_MEMORY != 0, control_owner);
    out.capacity.mode       = o.context_capacity.mode;
    out.checkpoint_interval = o.context_cache.checkpoint_interval;
    return out;
}

ExecutionPlan plan_graph_probe(std::shared_ptr<const execution::ModelProfile> profile,
                               ple::disk::TableGeometry table, const EngineOptions& supplied,
                               std::shared_ptr<const BatchExecutionPlan> batches,
                               DeviceContext& device, std::shared_ptr<const moe::Plan> schedule,
                               GraphProbeBacking backing,
                               const distributed::GroupFabricProfile& expert_fabric) {
    auto o                              = options(*profile, supplied);
    o.context_cache.host_capacity_bytes = 0;
    auto plan = physical_plan(std::move(profile), table, o, std::move(batches), device,
                              schedule.get(), expert_fabric);
    plan.moe            = std::move(schedule);
    plan.graph_probe    = true;
    auto budget         = capacity_plan(plan, o);
    const auto geometry = describe_context_pool(budget.records);
    std::vector<RecordRequest> records;
    for (const auto id : geometry.spec_classes) records.push_back({id, o.max_concurrency});
    plan.capacity.device_bytes              = backing == GraphProbeBacking::Inputs
                                                  ? geometry.required_bytes(records)
                                                  : budget.minimum_capacity().device_bytes;
    plan.capacity.block_bytes               = geometry.block_bytes;
    plan.capacity.runtime_reservation_bytes = plan.device_reservation_bytes();
    return plan;
}

runtime::ContextCapacityPlan describe_execution_capacity(
    std::shared_ptr<const execution::ModelProfile> profile, const EngineOptions& supplied,
    std::shared_ptr<const BatchExecutionPlan> batches, DeviceContext& device,
    ple::disk::TableGeometry table, const distributed::GroupFabricProfile& expert_fabric) {
    const auto o = options(*profile, supplied);
    if (profile->local.world_size == 1)
        throw std::invalid_argument("resident rank capacity requires partitioned execution");
    return capacity_plan(
        physical_plan(profile, table, o, std::move(batches), device, nullptr, expert_fabric), o);
}

} // namespace ninfer::models::qwen4_exp
