#include "qwen4/program/internal.h"
#include "common/graph_warmup.h"

#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/weight_preparer.h"
#include "qwen4/expert_priority.h"
#include "qwen4/weights.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::models::qwen4 {
namespace {

constexpr std::size_t kWorkspaceAlignPadBytes  = std::size_t{4} << 20;
constexpr model::GroupId kPleStageGroupIdBase  = 0x71000000U;
constexpr model::GroupId kPleHostKeyExchangeId = 0x72000000U;

ops::EpWireFormat to_ep_wire(std::string_view s) {
    if (s == "fp8" || s == "FP8") return ops::EpWireFormat::Fp8E4m3;
    if (s.empty() || s == "bf16" || s == "BF16") return ops::EpWireFormat::Bf16;
    throw std::invalid_argument("unknown ep_wire_format: " + std::string(s));
}

const char* placement_name(ple::ResolvedPlacement p) noexcept {
    switch (p) {
        case ple::ResolvedPlacement::Device: return "device";
        case ple::ResolvedPlacement::Host: return "host";
        case ple::ResolvedPlacement::Disk: return "disk";
    }
    return "device";
}

model::NgramPlacement to_explicit_ple_placement(ple::ResolvedPlacement p) noexcept {
    switch (p) {
        case ple::ResolvedPlacement::Device: return model::NgramPlacement::Device;
        case ple::ResolvedPlacement::Host: return model::NgramPlacement::Host;
        case ple::ResolvedPlacement::Disk: return model::NgramPlacement::Disk;
    }
    return model::NgramPlacement::Device;
}

std::size_t compute_warmup_scratch_bytes(const Qwen4ContextLayout& ctx_layout,
                                         std::uint32_t warm_seqs, std::uint32_t max_prefill_tokens,
                                         std::uint32_t provisional_max_ctx) noexcept {
    const std::size_t state_stride = align_up(ctx_layout.compiled.device_state_bytes, 256U);
    const std::uint32_t blk_toks   = std::max<std::uint32_t>(1U, ctx_layout.compiled.block_tokens);
    const std::uint32_t max_warm_prefill =
        std::min<std::uint32_t>(max_prefill_tokens, std::min<std::uint32_t>(provisional_max_ctx, 256U));
    const std::uint32_t warm_pages =
        std::max<std::uint32_t>(1U, (max_warm_prefill + blk_toks - 1U) / blk_toks);

    std::size_t cur_off = align_up(static_cast<std::size_t>(warm_seqs) * state_stride, 256U);
    for (const auto& tr : ctx_layout.compiled.paged_tracks) {
        if (tr.record_bytes == 0U) { continue; }
        for (std::uint32_t s = 0U; s < warm_seqs; ++s) {
            for (std::uint32_t pg = 0U; pg < warm_pages; ++pg) {
                cur_off = align_up(cur_off + tr.record_bytes, 256U);
            }
        }
    }
    return align_up(cur_off, 256U);
}

std::pair<std::size_t, std::size_t>
estimate_non_ple_weight_bytes(const artifact::Reader& reader, const Qwen4Config& cfg,
                              const model::ExecutionTopology& topo, model::RankId rank,
                              std::int32_t device_id, const Qwen4LoadOptions& base_opts) {
    Qwen4LoadOptions probe = base_opts;
    probe.load_device_ple  = false;
    const auto plan        = build_sharding_plan(reader, cfg, topo, probe);
    const auto dev_preparer = ops::make_weight_preparer();
    auto plan_bytes        = [&](const std::vector<model::WeightParamSpec>& specs,
                                 const artifact::CompositeBindingMap& comps, MemoryKind mk,
                                 std::int32_t dev) -> std::size_t {
        if (specs.empty()) { return 0U; }
        const auto rp = model::plan_rank_weights(specs, topo, rank);
        const auto rt = artifact::build_rank_tensor_requests(
            reader, rp, mk, dev,
            mk == MemoryKind::Device ? artifact::HostAccess::CpuOnly
                                     : artifact::HostAccess::DeviceTransfer,
            &comps, nullptr, probe.eplb ? probe.eplb->extra_slots : 0U);
        const auto mp = artifact::plan_materialization(
            reader, rt.requests, {}, mk == MemoryKind::Device ? dev_preparer.get() : nullptr);
        return mk == MemoryKind::Device ? mp.device_capacity_bytes : mp.host_capacity_bytes;
    };
    const std::size_t dev_bytes =
        plan_bytes(plan.device_specs, plan.device_composites, MemoryKind::Device, device_id);
    const std::size_t host_bytes =
        probe.offload_moe_experts
            ? plan_bytes(plan.host_expert_specs, plan.host_expert_composites, MemoryKind::Cpu, -1)
            : 0U;
    return {dev_bytes, host_bytes};
}

std::string sync_node_ple_shared_key(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     const ple::PleNodeSharingInfo& node_info) {
    if (!node_info.owns_ple_layer || node_info.node_ple_ranks <= 1U) { return {}; }
    if (!exchange) {
        throw std::invalid_argument("multi-rank Host PLE requires endpoint_exchange callback");
    }
    const auto& self = topo.rank(rank);
    std::vector<model::RankId> node_members;
    std::uint32_t local_idx = 0;
    for (const auto& peer : topo.ranks) {
        if (peer.locality.node_id != self.locality.node_id) { continue; }
        if (peer.pp.rank != self.pp.rank) { continue; }
        if (peer.rank == self.rank) { local_idx = static_cast<std::uint32_t>(node_members.size()); }
        node_members.push_back(peer.rank);
    }
    std::array<std::byte, 16> nonce{};
    if (node_info.is_node_ple_loader) {
        std::random_device rd;
        for (std::size_t i = 0; i < 16U; i += 4U) {
            const std::uint32_t v = rd();
            std::memcpy(nonce.data() + i, &v, 4U);
        }
    }
    const model::GroupId gid = kPleHostKeyExchangeId + self.locality.node_id;
    const std::vector<std::byte> local_ep(nonce.begin(), nonce.end());
    const auto all_eps = exchange(
        gid, static_cast<std::uint32_t>(node_members.size()), local_idx, local_ep, 60000U);
    if (all_eps.empty() || all_eps[0].size() != 16U) {
        throw std::runtime_error("Qwen4 Host PLE shared key exchange failed");
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string key;
    key.reserve(32U);
    for (std::byte b : all_eps[0]) {
        const auto u = std::to_integer<std::uint8_t>(b);
        key.push_back(kHex[u >> 4]);
        key.push_back(kHex[u & 0x0FU]);
    }
    return key;
}

common::dflash::DFlashBindings
bind_dflash(const Qwen4Config& config, const Qwen4ContextLayout& layout,
            const Qwen4Weights& weights, const model::RankIdentity& rank,
            const ParallelCommBindings& comm, std::uint32_t public_vocab_size,
            model::ProposalHeadMode mode, std::uint32_t vtp_replicas) {
    common::dflash::DFlashGeometry geometry{
        .hidden_size       = config.text.hidden_size,
        .vocab_size        = public_vocab_size,
        .vocab_shard_begin = weights.vocab_shard_begin,
        .swa_capacity      = layout.dflash_swa_capacity,
        .swa_padded_cap    = layout.dflash_swa_padded_cap,
        .vtp_replicas      = vtp_replicas,
    };
    if (layout.dflash_swa_k_field_idx != UINT32_MAX &&
        layout.dflash_swa_v_field_idx != UINT32_MAX) {
        geometry.swa_k_field    = layout.state_field(layout.dflash_swa_k_field_idx);
        geometry.swa_v_field    = layout.state_field(layout.dflash_swa_v_field_idx);
        geometry.has_swa_fields = true;
    }
    return {
        .config           = config.dflash,
        .weights          = weights.dflash,
        .proposal         = weights.dflash_proposal,
        .token_embedding  = weights.draft_token_embedding,
        .output_head      = weights.dflash_output_head,
        .geometry         = geometry,
        .tp_size          = rank.tp.size,
        .vtp_size         = rank.vocab_tp.size,
        .tp_group         = comm.tp_group,
        .vtp_group        = comm.vtp_group,
        .context_policies = weights.dflash_context_policies,
        .proposal_mode    = mode,
    };
}

} // namespace

Qwen4InstanceState::Qwen4InstanceState(model::ModelLoadOptions opt)
    : config(std::move(opt)),
      comm_policy((config.comm_backend.empty() || config.comm_backend == "auto")
                      ? comm::CommSelectionPolicy::auto_select()
                      : comm::CommSelectionPolicy::explicit_backend(config.comm_backend)),
      ep_wire_format(to_ep_wire(config.ep_wire_format)),
      topo(model::build_topology(config.parallel)),
      dev_ctx(config.device_id) {
    config.memory.validate();
    if (config.artifact_path.empty()) {
        throw std::invalid_argument("Qwen4Instance: artifact_path is empty");
    }
    artifact::Reader reader(config.artifact_path);
    if (!is_qwen4_artifact(reader)) {
        throw std::invalid_argument("Qwen4Instance: artifact is not Qwen4");
    }
    model_cfg = parse_config(reader);

    // Validate explicit PP stage_layers against actual model depth BEFORE any planning/rendezvous.
    model::validate_stage_layers(config.parallel.stage_layers, config.parallel.pp_size,
                                 model_cfg.text.num_hidden_layers);

    // Fail-fast on requested speculative/proposal capabilities missing from artifact.
    if (config.speculative == model::SpeculativeKind::Mtp && !model_cfg.mtp.present) {
        throw std::invalid_argument(
            "Qwen4Instance: --spec mtp requested but artifact has no mtp component");
    }
    if (config.speculative == model::SpeculativeKind::DFlash && !model_cfg.dflash.present) {
        throw std::invalid_argument(
            "Qwen4Instance: --spec dflash requested but artifact has no dflash2 component");
    }
    if (config.speculative == model::SpeculativeKind::Mtp && config.draft_tokens == 0U) {
        config.draft_tokens = 3U;
    }
    if (config.speculative == model::SpeculativeKind::DFlash && config.draft_tokens == 0U) {
        config.draft_tokens = 7U;
    }
    if (config.speculative == model::SpeculativeKind::None) { config.draft_tokens = 0U; }

    const auto& rid          = topo.rank(config.rank);
    const bool enable_mtp    = (config.speculative == model::SpeculativeKind::Mtp);
    const bool enable_dflash = (config.speculative == model::SpeculativeKind::DFlash);
    const bool has_ple       = model_cfg.text.ple.has_value();

    if ((enable_mtp || enable_dflash) &&
        config.proposal_head == model::ProposalHeadMode::Dedicated &&
        !model_cfg.text.has_proposal_head) {
        throw std::invalid_argument("Qwen4Instance: --proposal-head dedicated requested but "
                                    "artifact declares no proposal/head");
    }

    // Fail-fast on unsupported parallel/modality layouts instead of silently producing wrong output.
    if (rid.kv_cp.size > 1U) {
        throw std::invalid_argument(
            "Qwen4Instance: PCP/DCP (kv_cp > 1) is unsupported for QSA sparse block attention");
    }
    const std::uint32_t rep_stage_check = std::max(1U, rid.tp.size * rid.pcp.size);
    const std::uint32_t vtp_rep_check =
        (rid.vocab_tp.size > rep_stage_check) ? (rid.vocab_tp.size / rep_stage_check) : 1U;
    if (enable_dflash && vtp_rep_check > 1U) {
        throw std::invalid_argument(
            "Qwen4Instance: cross-replica VTP (DP x VTP) is unsupported with DFlash2");
    }
    const bool vision_active = config.enable_vision && model_cfg.vision.has_value();
    const bool forward_history = vision_active && enable_mtp && rid.pp.size > 1U;

    if (!has_ple && config.ngram_placement != model::NgramPlacement::Auto) {
        throw std::invalid_argument(
            "Qwen4Instance: --ngram-placement is not valid on a model without PLE tables");
    }
    if (!has_ple && !config.ngram_artifact_path.empty()) {
        throw std::invalid_argument(
            "Qwen4Instance: --ngram-artifact is not valid on a model without PLE tables");
    }
    const auto effective_index_quant = config.index_cache_quant.value_or(model::KvQuantKind::Bf16);
    if (effective_index_quant != model::KvQuantKind::Bf16) {
        throw std::invalid_argument(
            "Qwen4Instance: --index-cache-quant only supports bf16 for QSA index cache, got '" +
            std::string(model::kv_quant_kind_name(effective_index_quant)) + "'");
    }

    const bool enable_eplb = common::EplbModelHost::resolve_enabled(
        config, rid, config.memory.offload_moe_requested());
    if (config.memory.offload_moe_requested()) {
        if (!model_cfg.text.is_moe) {
            throw std::invalid_argument("Qwen4Instance: --expert-cache is only valid for MoE models");
        }
        if (rid.ep.size > 1U) {
            throw std::invalid_argument(
                "Qwen4Instance: --expert-cache (local MoE host offload) is incompatible with EP > 1");
        }
    }
    offload_moe = config.memory.offload_moe_requested();

    const std::uint32_t dflash_swa_cap =
        (enable_dflash && model_cfg.dflash.present && model_cfg.dflash.num_sliding_layers() > 0U)
            ? model_cfg.dflash.sliding_window
            : 0U;
    dflash_relay = common::dflash::build_dflash_pp_relay_plan(
        enable_dflash, model_cfg.dflash, model_cfg.text.hidden_size,
        model_cfg.text.num_hidden_layers, /*capture_layer_offset=*/1U, topo, config.rank,
        dflash_swa_cap);

    std::optional<artifact::Reader> ngram_override_reader;
    const artifact::Reader* effective_ngram_reader = &reader;
    if (has_ple) {
        ple_device_assignment = ple::compute_device_shard_assignment(
            model_cfg.text, topo, config.rank, model_cfg.text.ple->shards);
        ple_node_sharing = ple::compute_node_sharing_info(model_cfg.text, topo, config.rank);
        // Only ranks on the PP stage owning the PLE layer open/validate the n-gram table source
        // (and fail fast BEFORE initializing GPU memory or multi-rank collectives).
        if (ple_device_assignment.owns_ple_layer) {
            const auto embedded = load_embedded_resources(reader);
            if (!config.ngram_artifact_path.empty()) {
                ngram_override_reader.emplace(config.ngram_artifact_path);
                ple::validate_ngram_override_artifact(reader, *ngram_override_reader,
                                                      model_cfg.text, embedded.ple_hash_controls);
                effective_ngram_reader = &*ngram_override_reader;
            }
            ple_params.emplace(ple::load_lookup_parameters(*effective_ngram_reader, model_cfg.text,
                                                           embedded.ple_hash_controls));
        }
    }

    // Phase 0: Anchor initial Device + Host snapshot BEFORE any comm, weight, or arena allocations.
    const auto initial_snap = device_memory_snapshot(config.device_id);
    const auto node_info    = common::compute_local_node_rank_info(topo, config.rank);
    const bool is_vis_producer =
        vision_active && rid.pp.rank == 0U && rid.tp.rank == 0U && rid.pcp.rank == 0U;
    mem_planner.emplace(initial_snap, config.memory, dev_ctx.properties().memory_profile,
                        node_info.local_ranks_on_node, is_vis_producer);
    if (mem_planner->report().ceiling_clamped_by_available) {
        log::warn("qwen4",
                  "requested GPU memory ceiling (" +
                      std::to_string(mem_planner->report().requested_device_ceiling >> 20) +
                      " MiB) exceeds available memory at startup (" +
                      std::to_string(mem_planner->report().device_ceiling_bytes >> 20) +
                      " MiB); clamped to available capacity");
    }

    max_flight_slots = std::max<std::uint32_t>(4U, rid.pp.size + 2U);

    const std::int32_t max_w =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(config.draft_tokens + 1U));
    const std::int32_t max_b =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(config.max_batch_size));
    max_graph_batch          = max_b;
    const std::int32_t max_tok =
        std::max<std::int32_t>(static_cast<std::int32_t>(config.max_prefill_tokens),
                               max_graph_batch * max_w);
    max_step_tokens = max_tok;

    // 1. Initialize multi-rank collectives.
    init_comm_groups();

    // 2. Build provisional L3 ContextSchema + inspect embedded PLE hash controls & resolve placement.
    ContextBuildOptions copts{};
    copts.model_id        = config.model_id;
    copts.kv_quant        = config.kv_quant;
    copts.block_tokens    = 64U;
    copts.linear_state_dtype = config.linear_state_dtype;
    copts.enable_mtp      = enable_mtp;
    copts.enable_dflash   = enable_dflash;
    if (config.memory.kv_cache_budget) copts.reference_arena_bytes = config.memory.kv_cache_budget;
    ctx_layout            = build_context_layout(model_cfg, topo, config.rank, copts);

    model_max_pos = model_cfg.text.max_position_embeddings > 0U
                        ? model_cfg.text.max_position_embeddings
                        : 262144U;
    const std::uint32_t provisional_max_ctx =
        config.max_context_tokens > 0U ? config.max_context_tokens : model_max_pos;
    const std::uint32_t warm_seqs = 1U;
    warmup_scratch_bytes          = compute_warmup_scratch_bytes(
        ctx_layout, warm_seqs, config.max_prefill_tokens, provisional_max_ctx);
    const std::size_t provisional_min_zone3 =
        common::compute_min_viable_zone3_bytes(ctx_layout.compiled, warmup_scratch_bytes);
    const auto reserved_zone3 =
        std::max(provisional_min_zone3,
                 common::requested_zone3_bytes(ctx_layout.compiled, rid.kv_cp.size, config));

    graph_suite.set_max_entries(dev_ctx.properties().max_graph_executables);
    graph_suite.set_eager_light_heads(dev_ctx.properties().prefer_eager_light_heads);
    const auto device_decode_buckets = common::select_graph_buckets(
        config, topo, ctx_layout.local_qsa_layers + ctx_layout.local_gdn_layers,
        dev_ctx.properties(), graph_policy(model::NgramPlacement::Device));

    Qwen4LoadOptions lopts{};
    lopts.load_vision           = vision_active;
    lopts.load_mtp              = enable_mtp;
    lopts.load_dflash           = enable_dflash;
    lopts.load_proposal       = (enable_mtp || enable_dflash) &&
                                config.proposal_head == model::ProposalHeadMode::Dedicated &&
                                model_cfg.text.has_proposal_head;
    common::EplbLoadPlan eplb_plan{
        eplb_host, common::EplbModelHost::resolve_extra_slots(config, enable_eplb),
        model_cfg.text.num_experts_per_tok};
    lopts.eplb = enable_eplb ? &eplb_plan : nullptr;
    lopts.offload_moe_experts = offload_moe;
    lopts.load_device_ple     = false;

    ple::PlePlacementDecision ple_decision{};
    if (has_ple) {
        ple::PlePlacementBudgetInput b_in{};
        std::size_t dev_avail_for_ple = 0U;
        std::size_t host_avail_node   = 0U;
        if (ple_device_assignment.owns_ple_layer) {
            const auto [non_ple_dev_bytes, non_ple_host_bytes] = estimate_non_ple_weight_bytes(
                reader, model_cfg, topo, config.rank, config.device_id, lopts);
            const auto pre_w_snap = device_memory_snapshot(config.device_id);
            // Evaluate the device placement candidate with its own graph keys.
            const auto device_graphs = common::plan_batched_graphs(
                {config, topo, ctx_layout.local_qsa_layers + ctx_layout.local_gdn_layers,
                 rid.pp.rank + 1U == rid.pp.size, device_decode_buckets, dev_ctx.properties(),
                 true},
                graph_policy(model::NgramPlacement::Device));
            // Keep the existing 256-token-per-row target for automatic KV sizing.
            const auto batch_blocks = config.max_batch_size * 256U / copts.block_tokens;
            const auto kv_floor =
                config.memory.kv_cache_budget
                    ? reserved_zone3
                    : std::max(reserved_zone3,
                               common::zone3_bytes_for_blocks(ctx_layout.compiled, batch_blocks,
                                                              rid.kv_cp.size,
                                                              common::kSingleSequenceStateSlabs));
            const std::size_t est_ws = align_up(
                static_cast<std::size_t>(max_tok) * model_cfg.text.hidden_size * 48U +
                    (std::size_t{256} << 20),
                context::kChunkBytes);
            const std::size_t est_aux =
                static_cast<std::size_t>(model_cfg.text.vocab_size) *
                    std::max<std::uint32_t>(config.max_batch_size * 2U, 16U) * sizeof(std::int32_t) +
                (std::size_t{192} << 20);
            const std::size_t est_zone2 = est_ws + est_aux;
            dev_avail_for_ple = mem_planner->available_device_for_optional(
                pre_w_snap, non_ple_dev_bytes + est_zone2, device_graphs.memory, kv_floor);
            const auto host_available =
                mem_planner->available_node_host(pre_w_snap.system_available_bytes);
            const auto pending_host = non_ple_host_bytes * node_info.local_ranks_on_node;
            host_avail_node = host_available > pending_host ? host_available - pending_host : 0U;

            b_in.requested                 = config.ngram_placement;
            b_in.shared_physical_memory    = dev_ctx.properties().memory_profile.shared_physical_memory;
            b_in.offload_moe_experts       = offload_moe;
            b_in.device_available_for_ple  = dev_avail_for_ple;
            b_in.node_host_available_bytes = host_avail_node;
            b_in.per_rank_host_staging_budget =
                host_avail_node / node_info.local_ranks_on_node;
            b_in.max_step_tokens  = static_cast<std::uint32_t>(max_tok);
            b_in.disk_cache_bytes = ple::kDefaultDiskCacheBytes;

            ple_decision  = ple::resolve_ple_placement(*ple_params, ple_device_assignment,
                                                       ple_node_sharing, b_in);
            ple_placement = ple_decision.placement;
        } else {
            ple_placement = ple::ResolvedPlacement::Device;
        }
        // All world ranks MUST participate in Auto PLE placement consensus (non-owners vote 0).
        if (config.ngram_placement == model::NgramPlacement::Auto && topo.world_size() > 1U) {
            const auto synced = ple::sync_ple_placement_across_stage(
                config.endpoint_exchange, topo, config.rank, model_cfg.text, ple_placement);
            config.ngram_placement = to_explicit_ple_placement(synced);
            if (ple_device_assignment.owns_ple_layer && synced != ple_placement) {
                b_in.requested = to_explicit_ple_placement(synced);
                ple_decision   = ple::resolve_ple_placement(*ple_params, ple_device_assignment,
                                                            ple_node_sharing, b_in);
                ple_placement  = ple_decision.placement;
            }
        }
        // Preserve the agreed placement on every stage so all ranks run the same warmup waves.
        if (config.ngram_placement == model::NgramPlacement::Auto) {
            config.ngram_placement = to_explicit_ple_placement(ple_placement);
        }
        if (ple_device_assignment.owns_ple_layer) {
            lopts.load_device_ple   = (ple_placement == ple::ResolvedPlacement::Device);
            lopts.ple_device_shards = ple_device_assignment;
            lopts.ple_total_shards  = static_cast<std::uint32_t>(ple_params->shards.size());
            if (lopts.load_device_ple && ple_device_assignment.needs_all_reduce()) {
                init_ple_device_group();
            }
            log::debug("memory",
                       "PLE placement resolved: " + std::string(placement_name(ple_placement)) +
                           " (rank=" + std::to_string(config.rank) + ", format=" +
                           std::string(artifact::format_name(ple_params->format)) + ", source=" +
                           (ngram_override_reader ? "override" : "embedded") + ", unified=" +
                           (b_in.shared_physical_memory ? "1" : "0") + ", device_ple=" +
                           std::to_string(ple_decision.device_weight_bytes >> 20) +
                           " MiB, node_host_ple=" +
                           std::to_string(ple_decision.node_shared_host_bytes >> 20) + " MiB)");
        }
    }

    // 3. Load Zone 1 weights via ParallelWeightLoader.
    auto upload_exec = dev_ctx.compute_view();
    weights          = load_weights(reader, model_cfg, topo, config.rank, config.device_id,
                                    upload_exec, lopts, ple_params ? &*ple_params : nullptr, {},
                                    effective_ngram_reader);
    dev_ctx.synchronize(StreamDomain::Compute);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone1Weights,
                                     weights.device_weight_bytes());
    if (weights.host_weight_bytes() > 0U) {
        mem_planner->validate_host_alloc("offloaded MoE pinned host experts",
                                         weights.host_weight_bytes());
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone1Weights,
                                       weights.host_weight_bytes());
    }

    // 4. Construct PLE runtime table & async PleDriver BEFORE Zone 3 snapshot!
    if (weights.owns_ple_layer && ple_params.has_value()) {
        const auto ple_eos = model_cfg.text.ple->eos_token_id;
        if (ple_placement == ple::ResolvedPlacement::Device) {
            comm_bindings.ple_hash = ple_params->hash.to_ops();
            ple_driver             = std::make_unique<ple::PleDriver>(
                weights.ple, *ple_params, ple_eos, ple_device_assignment,
                comm_bindings.ple_group);
        } else if (ple_placement == ple::ResolvedPlacement::Host) {
            const std::string shared_key = sync_node_ple_shared_key(
                config.endpoint_exchange, topo, config.rank, ple_node_sharing);
            mem_planner->validate_shared_node_host_alloc("node-shared Host PLE table",
                                                         ple_decision.node_shared_host_bytes);
            ple_host_table = std::make_unique<ple::HostTable>(
                *effective_ngram_reader, *ple_params, ple_node_sharing, shared_key);
            ple_driver = std::make_unique<ple::PleDriver>(
                dev_ctx, *ple_host_table, ple_eos, static_cast<std::uint32_t>(max_tok));
            mem_planner->record_shared_node_host_alloc(ple_decision.node_shared_host_bytes);
            mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                             ple_decision.device_staging_bytes);
            mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                           ple_decision.per_rank_host_aux_bytes);
        } else {
            ple::DiskOptions dopts{};
            dopts.cache_bytes       = ple::kDefaultDiskCacheBytes;
            dopts.io_depth          = ple::kDefaultDiskIoDepth;
            dopts.host_offload_busy = config.host_offload_busy;
            ple_disk_table =
                std::make_unique<ple::DiskTable>(*effective_ngram_reader, *ple_params, dopts);
            ple_driver = std::make_unique<ple::PleDriver>(
                dev_ctx, *ple_disk_table, ple_eos, static_cast<std::uint32_t>(max_tok));
            mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                             ple_decision.device_staging_bytes);
            mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                           ple_decision.per_rank_host_aux_bytes);
        }
    }

    tok = make_qwen4_tokenizer(model_cfg, weights.resources);
    public_vocab_size = model_cfg.text.vocab_size;
    if (tok != nullptr && tok->vocab_size() > 0U) {
        if (tok->vocab_size() > model_cfg.text.vocab_size) {
            throw std::invalid_argument(
                "Qwen4Instance: tokenizer vocab_size exceeds model physical vocab_size");
        }
        if (!tok->has_exact_token_domain(tok->vocab_size())) {
            throw std::invalid_argument(
                "Qwen4Instance: tokenizer must cover a contiguous token domain");
        }
        public_vocab_size = tok->vocab_size();
    }
    for (const TokenId eos_id : model_cfg.eos_token_ids) {
        if (eos_id < 0 || static_cast<std::uint32_t>(eos_id) >= public_vocab_size) {
            throw std::invalid_argument(
                "Qwen4Instance: EOS token ID outside public tokenizer vocabulary domain");
        }
    }

    const bool split_ple = (ple_driver != nullptr && ple_driver->requires_handoff());
    const auto decode_buckets = common::select_graph_buckets(
        config, topo, static_cast<std::uint32_t>(weights.layers.size()), dev_ctx.properties(),
        graph_policy(config.ngram_placement));
    const auto graph_spec =
        common::plan_batched_graphs(
            {config, topo, static_cast<std::uint32_t>(weights.layers.size()), weights.owns_lm_head,
             decode_buckets, dev_ctx.properties(), weights.owns_ple_layer},
            graph_policy(config.ngram_placement))
            .memory;

    // 5. Allocate Zone 2 fixed metadata & auxiliary buffers.
    const std::uint32_t max_seqs = std::max<std::uint32_t>(config.max_batch_size * 2U, 16U);
    const std::uint32_t max_pages =
        (provisional_max_ctx + ctx_layout.compiled.block_tokens - 1U) /
            ctx_layout.compiled.block_tokens +
        2U;

    FixedAuxPoolSpec aux_spec{};
    aux_spec.schema            = ctx_layout.compiled;
    aux_spec.max_active_seqs   = max_seqs;
    aux_spec.max_logical_pages = max_pages;
    aux_spec.cp_size           = rid.kv_cp.size;
    const auto aux_plan        = plan_fixed_aux_pool(aux_spec);
    aux_dev                    = DeviceBuffer(config.device_id, std::max<std::size_t>(256U, aux_plan.device_bytes));
    aux_pool                   = FixedAuxPool(aux_plan, aux_dev.span());
    initialize_fixed_aux_page_tables(aux_pool, upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, aux_dev.size());

    if (max_w > 1) {
        replay_layout  = plan_qwen4_replay_records(model_cfg.text, ctx_layout, max_w, max_graph_batch);
        replay_backing = DeviceBuffer(config.device_id, std::max<std::size_t>(256U, replay_layout.total_bytes));
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, replay_backing.size());
    }

    last_tokens_dev = DeviceBuffer(config.device_id, max_seqs * sizeof(std::int32_t));
    zero_device_bytes_kernel_async(last_tokens_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, last_tokens_dev.size());

    const std::size_t tc_bytes =
        static_cast<std::size_t>(model_cfg.text.vocab_size) * max_seqs * sizeof(std::int32_t);
    token_counts_dev = DeviceBuffer(config.device_id, tc_bytes);
    zero_device_bytes_kernel_async(token_counts_dev.span(), upload_exec);
    if (token_counts_dev.size() > 0U) {
        penalty_seeds.emplace(dev_ctx, max_seqs, public_vocab_size, model_cfg.text.vocab_size);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       common::PenaltySeedStaging::kSlots *
                                           common::PenaltySeedStaging::kChunkBytes);
    }
    row_penalties_zeroed.assign(max_seqs, true);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, token_counts_dev.size());

    common::CoupledVocabConfig vcfg{};
    vcfg.vocab_size  = static_cast<std::int32_t>(public_vocab_size);
    vcfg.shard_begin = weights.vocab_shard_begin;
    vcfg.shard_rows  = weights.owns_lm_head ? weights.vocab_shard_rows
                                            : static_cast<std::int32_t>(model_cfg.text.vocab_size);
    const std::uint32_t rep_stage = std::max(1U, rid.tp.size * rid.pcp.size);
    vcfg.vtp_rank                 = rid.vocab_tp.rank;
    vcfg.vtp_size                 = rid.vocab_tp.size;
    vcfg.vtp_replicas = (rid.vocab_tp.size > rep_stage) ? (rid.vocab_tp.size / rep_stage) : 1U;
    vcfg.hidden_size  = static_cast<std::int32_t>(model_cfg.text.hidden_size);
    vcfg.max_batch    = max_graph_batch;
    vcfg.max_width    = max_w;
    vcfg.lm_head_qtype =
        weights.owns_lm_head ? weights.output_head.weight.qtype : QType::BF16;
    vcfg.lm_head_layout =
        weights.owns_lm_head ? weights.output_head.weight.layout : QuantLayout::Contiguous;
    vcfg.policy    = weights.owns_lm_head ? weights.output_head.policy
                                          : ops::ActivationPolicy::A16Only;
    vcfg.vtp_group = comm_bindings.vtp_group;
    vocab_exec     = std::make_unique<common::CoupledVocabExecutor>(vcfg);

    const bool force_full_vocab_mask =
        !weights.owns_lm_head || (vcfg.vtp_replicas > 1U && vcfg.vtp_size > 1U);
    step_meta = std::make_unique<Qwen4StepMeta>(model_cfg, weights, max_tok, max_graph_batch, max_w,
                                                config.device_id, max_flight_slots,
                                                force_full_vocab_mask, public_vocab_size);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, step_meta->device_bytes());
    mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                   step_meta->pinned_bytes_total());

    const bool has_mtp_weights    = (enable_mtp && weights.mtp.loaded);
    const bool has_dflash_weights = (enable_dflash && weights.dflash.loaded);
    const std::size_t gscratch_bytes = Qwen4StepExecutor::required_graph_scratch_bytes(
        model_cfg, max_graph_batch, max_w, has_mtp_weights, has_dflash_weights, rid.pp.size > 1U,
        dflash_relay);
    graph_scratch_dev = DeviceBuffer(config.device_id, gscratch_bytes);
    zero_device_bytes_kernel_async(graph_scratch_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, graph_scratch_dev.size());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 6. Optional ExpertCache (calibrated Flash Next priority pre-warm) + deduplicated MoE backends.
    if (model_cfg.text.is_moe) {
        if (offload_moe) {
            std::size_t ec_bytes = config.memory.expert_cache_budget;
            if (config.memory.expert_cache_auto) {
                const std::size_t est_ws = align_up(
                    std::max<std::size_t>(
                        common::CoupledVocabExecutor::workspace_bytes(vcfg),
                        static_cast<std::size_t>(max_tok) * model_cfg.text.hidden_size * 24U +
                            (std::size_t{64} << 20)),
                    context::kChunkBytes);
                ec_bytes = mem_planner->plan_auto_expert_cache(
                    device_memory_snapshot(config.device_id), weights.host_weight_bytes(), est_ws,
                    graph_spec, reserved_zone3);
            }
            init_expert_cache(ec_bytes);
        }
        init_moe_backends(max_tok, offload_moe);
    }

    // 7. Build executors & compute exact Zone 2 workspace + VisionOutputPool + backend staging.
    if (!eplb_plan.layers.empty()) {
        const auto* backend = comm_bindings.moe_backend;
        eplb_host.initialize(config, topo, config.rank, dev_ctx, comm_bindings.ep_group,
                             backend ? backend->name() : config.moe_backend,
                             std::move(eplb_plan.layers), &*mem_planner,
                             eplb_host.max_routed_tokens_per_call(moe_pool));
    }
    text_exec = std::make_unique<Qwen4TextExecutor>(model_cfg, ctx_layout, weights, topo,
                                                    config.rank, comm_bindings, max_tok,
                                                    max_graph_batch, dflash_relay);
    if (has_mtp_weights) {
        MtpCommBindings mb{};
        mb.tp                = comm_bindings.tp_group;
        mb.vocab_tp          = comm_bindings.vtp_group;
        mb.ep                = comm_bindings.ep_group;
        mb.etp               = comm_bindings.etp_group;
        mb.expert_cache      = expert_cache.get();
        mb.device_context    = &dev_ctx;
        mb.host_offload_busy = config.host_offload_busy;
        mb.ep_wire_format    = ep_wire_format;
        mtp_exec = std::make_unique<Qwen4MtpExecutor>(
            model_cfg, ctx_layout, weights, topo, config.rank, mb, max_graph_batch,
            static_cast<std::int32_t>(public_vocab_size));
    }
    if (has_dflash_weights) {
        dflash_exec = std::make_unique<common::dflash::DFlashExecutor>(
            bind_dflash(model_cfg, ctx_layout, weights, rid, comm_bindings, public_vocab_size,
                        config.proposal_head, vcfg.vtp_replicas));
    }

    // Account for simultaneously live ragged outputs + vision chunk alongside inner executor peaks.
    std::size_t llm_ws_bytes = 0U;
    {
        const std::int32_t H = static_cast<std::int32_t>(model_cfg.text.hidden_size);
        const std::int32_t D = static_cast<std::int32_t>(model_cfg.text.residual_width());
        const bool has_vis_b = weights.owns_embedding && vision_active;
        SizingArena sa;
        if (has_vis_b) {
            (void)sa.alloc_tensor(DType::BF16, {H, max_tok});
            (void)sa.alloc_tensor(DType::I32, {2, max_tok});
            // History can require separate features when a prompt starts with a pad.
            (void)sa.alloc_tensor(DType::BF16, {H, max_tok});
        } else if (forward_history) {
            (void)sa.alloc_tensor(DType::BF16, {H, max_tok});
            (void)sa.alloc_tensor(DType::I32, {max_tok});
        }
        if (weights.owns_lm_head) { (void)sa.alloc_tensor(DType::BF16, {H, max_tok}); }
        if (weights.owns_lm_head && mtp_exec) { (void)sa.alloc_tensor(DType::BF16, {D, max_tok}); }
        const std::int32_t max_prefill_relay_toks = static_cast<std::int32_t>(
            dflash_relay.max_prefill_relay_tokens(static_cast<std::size_t>(max_tok),
                                                  static_cast<std::size_t>(max_graph_batch)));
        if (dflash_relay.needs_relay_buffer()) {
            (void)sa.alloc_tensor(
                DType::BF16,
                {H, max_prefill_relay_toks, static_cast<std::int32_t>(dflash_relay.outgoing_slots)});
            if (dflash_relay.is_swa_only) {
                (void)sa.alloc_tensor(DType::I32, {max_prefill_relay_toks});
                (void)sa.alloc_tensor(DType::I32, {static_cast<std::int32_t>(max_seqs + 1U)});
                (void)sa.alloc_tensor(DType::I32, {max_prefill_relay_toks});
            }
        }
        if (weights.owns_lm_head && dflash_exec && !model_cfg.dflash.target_layer_ids.empty()) {
            const std::int32_t nt =
                static_cast<std::int32_t>(model_cfg.dflash.target_layer_ids.size());
            (void)sa.alloc_tensor(
                DType::BF16, {nt * H, dflash_relay.active ? max_prefill_relay_toks : max_tok});
        }
        {
            auto s1 = sa.scope();
            (void)sa.alloc_bytes(text_exec->workspace_bytes(max_tok, max_graph_batch));
        }
        if (mtp_exec) {
            auto s2 = sa.scope();
            (void)sa.alloc_bytes(mtp_exec->workspace_bytes(max_tok, max_graph_batch));
        }
        if (dflash_exec) {
            auto s3 = sa.scope();
            (void)sa.alloc_bytes(dflash_exec->workspace_bytes(max_tok, max_graph_batch, max_w));
        }
        {
            auto s4 = sa.scope();
            (void)sa.alloc_tensor(DType::BF16, {H, max_graph_batch});
            (void)sa.alloc_bytes(static_cast<std::size_t>(max_graph_batch) * sizeof(ops::SamplingConfig));
            (void)sa.alloc_bytes(common::CoupledVocabExecutor::workspace_bytes(vcfg));
        }
        llm_ws_bytes = std::max(sa.peak_bytes(), common::PenaltySeedStaging::kChunkBytes);
    }
    llm_ws_bytes = align_up(llm_ws_bytes + kWorkspaceAlignPadBytes, 256U);

    const auto max_staging =
        OutputStagingLayout::compute(max_graph_batch, max_w, true, true, kMaxTopLogprobs);
    const std::size_t output_staging_bytes_per_slot = align_up(max_staging.total_bytes + 4096U, 256U);
    const std::size_t scatter_cap_per_slot          = std::max<std::size_t>(8192U, max_pages * 4U);
    const std::size_t ple_cont_dev_bytes =
        split_ple ? align_up(ResidualContinuation::bytes(
                                 static_cast<int>(model_cfg.text.hidden_size), max_tok),
                             256U)
                  : 0U;
    const std::size_t ple_dflash_dev_bytes = ple_dflash_buffer_bytes(split_ple);
    const unsigned split_ple_vis =
        split_ple && vision_active ? unsigned(weights.owns_embedding) +
                                         unsigned(mtp_exec && weights.owns_lm_head)
                                   : 0U;
    const std::size_t ple_vis_dev_bytes =
        split_ple_vis
            ? align_up(static_cast<std::size_t>(max_tok) *
                           (model_cfg.text.hidden_size * 2U + sizeof(std::int32_t)) *
                           split_ple_vis,
                       256U)
            : 0U;
    const std::size_t draft_readback_per_slot =
        align_up(static_cast<std::size_t>(max_graph_batch) *
                         static_cast<std::size_t>(std::max<std::int32_t>(1, max_w - 1)) *
                         sizeof(std::int32_t) +
                     64U,
                 256U);
    const std::size_t ragged_samp_per_slot =
        align_up(static_cast<std::size_t>(max_graph_batch) * 4U * sizeof(std::int32_t) + 256U, 256U);
    const std::size_t backend_staging_dev_bytes =
        static_cast<std::size_t>(max_flight_slots) * scatter_cap_per_slot *
            sizeof(DevicePageScatterEntry) +
        ple_cont_dev_bytes + ple_dflash_dev_bytes + ple_vis_dev_bytes;
    const std::size_t backend_staging_host_bytes =
        static_cast<std::size_t>(max_flight_slots) *
        (output_staging_bytes_per_slot + scatter_cap_per_slot * sizeof(DevicePageScatterEntry) +
         draft_readback_per_slot + ragged_samp_per_slot);

    // Stage-0 VisionOutputPool + Qwen4VisionRunner
    std::size_t ws_bytes = llm_ws_bytes;
    const bool has_vis_stage = (weights.owns_embedding && vision_active) || forward_history;
    if (is_vis_producer) {
        const auto mem_snap_pre = device_memory_snapshot(config.device_id);
        const std::size_t avail_for_vision = mem_planner->available_device_for_optional(
            mem_snap_pre, llm_ws_bytes + backend_staging_dev_bytes, graph_spec, reserved_zone3);

        const auto& vcfg_m = *model_cfg.vision;
        const std::size_t bytes_per_feature =
            static_cast<std::size_t>(model_cfg.text.hidden_size) * 2U;
        const std::uint64_t pm =
            static_cast<std::uint64_t>(vcfg_m.patch_size) * vcfg_m.spatial_merge_size;
        const std::uint64_t px_per_feat = std::max<std::uint64_t>(1ULL, pm * pm);
        const std::uint32_t model_max_unit_features = static_cast<std::uint32_t>(std::max<std::uint64_t>(
            1ULL, model_cfg.vision_preprocessor.image_max_pixels / px_per_feat));

        qwen::vision::QwenVisionEncoder probe_enc(vcfg_m, *weights.vision);
        vision::VisionPoolPlanInputs vpin{};
        vpin.llm_workspace_bytes     = llm_ws_bytes;
        vpin.constrain_to_available  = true;
        vpin.available_output_bytes  = avail_for_vision;
        vpin.explicit_budget_bytes   = config.memory.vision_memory_budget;
        vpin.bytes_per_feature       = bytes_per_feature;
        vpin.block_features          = 64U;
        vpin.model_max_unit_features = model_max_unit_features;
        vpin.max_context_tokens      = provisional_max_ctx;
        vpin.max_prefill_tokens      = config.max_prefill_tokens;

        auto query_vis_ws = [&](std::uint32_t f) -> std::size_t {
            return Qwen4VisionRunner::workspace_bytes(
                static_cast<std::int32_t>(model_cfg.text.hidden_size), &probe_enc, f, max_tok);
        };
        vision_pool_plan  = vision::plan_vision_pool_capacity(vpin, query_vis_ws);
        if (vision_pool_plan.output_bytes)
            vision_output_dev = DeviceBuffer(config.device_id, vision_pool_plan.output_bytes);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2VisionOutput,
                                         vision_output_dev.size());
        vision_output_pool.emplace(
            vision::VisionOutputPoolConfig{bytes_per_feature, vision_pool_plan.block_features,
                                           vision_pool_plan.pool_blocks},
            vision_output_dev.span());

        const std::uint32_t m2 = vcfg_m.spatial_merge_size * vcfg_m.spatial_merge_size;
        const auto init_stage_feats = std::clamp(vision_pool_plan.max_unit_features, 1U, 1024U);
        const auto slot_bytes = probe_enc.staging_bytes(init_stage_feats * m2, 1U);
        vision_staging_ring.emplace(dev_ctx, slot_bytes);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       qwen::vision::VisionStagingRing::kSlots * slot_bytes);
    }
    if (has_vis_stage) {
        const auto col_stage_bytes = static_cast<std::size_t>(max_tok) * 2U * sizeof(std::int32_t) + 256U;
        slot_vision_cols_pinned.reserve(max_flight_slots);
        for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
            slot_vision_cols_pinned.emplace_back(col_stage_bytes);
            mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta, col_stage_bytes);
        }
        vision_runner = std::make_unique<Qwen4VisionRunner>(
            model_cfg, weights, vision_store, rid,
            vision_output_pool ? &*vision_output_pool : nullptr,
            vision_staging_ring ? &*vision_staging_ring : nullptr,
            comm_bindings.tp_group, comm_bindings.pcp_group);
        ws_bytes = align_up(std::max(llm_ws_bytes, vision_pool_plan.workspace_bytes), 256U);
    }

    ws_dev   = DeviceBuffer(config.device_id, ws_bytes);
    // Cold ragged graphs can read padded columns before any warmup has run.
    zero_device_bytes_kernel_async(ws_dev.span(), upload_exec);
    ws_arena = WorkspaceArena(ws_dev.span());
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2Workspace, ws_dev.size());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 8. Phase 2: Exact single-anchor Zone 3 planning + multi-rank sync + ContextSchema finalization.
    Zone3PlanRequest z3_req{};
    z3_req.pending_backend_staging_device = backend_staging_dev_bytes;
    // Retain at most one default acquisition limit of idle compressed snapshots,
    // separately from the full per-producer decoded cache. Active input is leased.
    const auto snapshot_budget = is_vis_producer && rid.dp.rank != 0U
        ? std::min(media::MediaAcquirePolicy{}.max_bytes, mem_planner->report().node_media_cache_bytes)
        : 0U;
    z3_req.pending_backend_staging_host = backend_staging_host_bytes + snapshot_budget;
    z3_req.graph_spec                     = graph_spec;
    z3_req.min_zone3_device_bytes         = provisional_min_zone3;
    z3_req.requires_host_direct           = ctx_layout.compiled.has_host_direct_tracks;

    if (config.pd_transfer.enabled) {
        pd_hub = std::make_unique<comm::PdTransferHub>(config.pd_transfer);
        pd_hub->prepare_pools(config.device_id);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2BackendStaging,
                                       pd_hub->reserved_host_bytes());
    }

    const auto z3_plan = common::sync_node_pool_budgets(
        config.endpoint_exchange, node_info, *mem_planner, z3_req,
        [&] { return device_memory_snapshot(config.device_id); });

    std::size_t synced_dev_bytes  = z3_plan.device_bytes;
    std::size_t synced_host_bytes = z3_plan.host_bytes;
    common::sync_zone3_budgets_across_ranks(config.endpoint_exchange, topo, config.rank,
                                            synced_dev_bytes, synced_host_bytes,
                                            vision_pool_plan.max_unit_features);

    common::bind_device_arena(*this, synced_dev_bytes, synced_host_bytes);

    if (synced_host_bytes >= context::kChunkBytes * 2U) {
        zone3_host_arena.emplace(MemoryKind::HostPinned, config.device_id, synced_host_bytes,
                                 ArenaBackingKind::DirectMalloc);
    }

    // 9. Wire Qwen4StepExecutor + GpuExecutionBackend + PdTransferHub.
    max_active_seqs = static_cast<std::int32_t>(max_seqs);
    step_executor   = std::make_unique<Qwen4StepExecutor>(*this);

    GpuExecutionBackendConfig gcfg{};
    gcfg.max_flight_slots          = max_flight_slots;
    gcfg.output_staging_bytes      = output_staging_bytes_per_slot;
    gcfg.scatter_capacity_per_slot = scatter_cap_per_slot;
    gcfg.state_image_bytes         = ctx_layout.compiled.device_state_bytes;
    gcfg.local_replica_id          = rid.dp.rank;
    gcfg.local_cp_rank             = rid.kv_cp.rank;
    gcfg.lifecycle                 = eplb_host.enabled() ? &eplb_host : nullptr;
    gcfg.execute_zero_source       = (topo.world_size() > 1U);

    gpu_backend = std::make_unique<GpuExecutionBackend>(
        dev_ctx, zone3_device_arena, zone3_host_arena ? &*zone3_host_arena : nullptr, aux_pool,
        ws_arena, *step_executor, gcfg);
    if (pd_hub) {
        pd_hub->register_arenas(zone3_device_arena.span(),
                                zone3_host_arena ? zone3_host_arena->span() : MemorySpan{},
                                ctx_layout.pd_layout.logical_abi_hash);
        gpu_backend->attach_pd_port(pd_hub.get(), topo, ctx_layout.pd_layout);
    }
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2BackendStaging,
                                     backend_staging_dev_bytes);
    mem_planner->record_host_alloc(MemoryAllocCategory::Zone2BackendStaging,
                                   backend_staging_host_bytes);
    dev_ctx.synchronize(StreamDomain::Compute);
    post_zone3_snap = device_memory_snapshot(config.device_id);
    if (config.enable_warmup) {
        log::debug("memory", "pre-warmup ledger: " + mem_planner->report().format_summary());
    } else {
        mem_planner->audit_post_init(post_zone3_snap);
        log::debug("memory", "post-init ledger: " + mem_planner->report().format_summary());
    }

    // 10. Populate ModelRuntimeDescriptor for L4 EngineCore / ServingRuntime.
    build_runtime_descriptor(max_seqs);
    runtime_desc.remote_snapshot_budget = snapshot_budget;

    log::debug("model",
               "initialized qwen4 artifact=" + config.artifact_path +
                   " rank=" + std::to_string(config.rank) + "/" +
                   std::to_string(topo.world_size()) + " " + capacity_summary.format_capacity() +
                   " ple=" + (has_ple ? placement_name(ple_placement) : "none") +
                   " speculative=" + std::string(model::speculative_kind_name(config.speculative)) +
                   " draft_tokens=" + std::to_string(config.draft_tokens) +
                   " graph=" + (config.enable_graph ? "on" : "off") +
                   " overlap=" + (runtime_desc.enable_decode_overlap ? "on" : "off") +
                   " offload_moe=" + (offload_moe ? "on" : "off"));
}

std::size_t Qwen4InstanceState::ple_dflash_buffer_bytes(bool split_ple) const noexcept {
    if (!split_ple) { return 0U; }
    if (dflash_relay.active) {
        if (!dflash_relay.needs_relay_buffer()) { return 0U; }
        const std::size_t max_relay_toks = dflash_relay.max_prefill_relay_tokens(
            static_cast<std::size_t>(max_step_tokens), static_cast<std::size_t>(max_graph_batch));
        return align_up(dflash_relay.buffer_bytes(max_relay_toks), 256U);
    }
    if (weights.owns_lm_head && dflash_exec != nullptr &&
        !model_cfg.dflash.target_layer_ids.empty()) {
        return align_up(static_cast<std::size_t>(model_cfg.dflash.target_layer_ids.size()) *
                            model_cfg.text.hidden_size *
                            static_cast<std::size_t>(max_step_tokens) * 2U,
                        256U);
    }
    return 0U;
}

Qwen4InstanceState::~Qwen4InstanceState() {
    if (ple_driver) { ple_driver->cancel_all(); }
    graph_suite.invalidate_all();
    comm::close_collective_groups(comm_groups, *comm_stop, dev_ctx,
                                  std::chrono::steady_clock::now() + std::chrono::seconds(2));
    gpu_backend.reset();
    if (ple_driver) { ple_driver->drain(); }
    ple_driver.reset();
    ple_host_table.reset();
    ple_disk_table.reset();
}

void Qwen4InstanceState::init_comm_groups() {
    const auto& rid = topo.rank(config.rank);
    if (topo.world_size() <= 1U) { return; }
    if (!config.endpoint_exchange) {
        throw std::invalid_argument(
            "Qwen4Instance: world_size > 1 requires endpoint_exchange callback");
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    std::unordered_map<model::GroupId, comm::CollectiveGroup*> by_id;

    auto get_role_group = [&](std::string_view role) -> comm::CollectiveGroup* {
        const auto gid_opt = topo.role_group(role, config.rank);
        if (!gid_opt.has_value()) { return nullptr; }
        const model::GroupId gid = *gid_opt;
        if (auto it = by_id.find(gid); it != by_id.end()) { return it->second; }
        const auto& desc = topo.group(gid);
        if (desc.members.size() <= 1U) { return nullptr; }
        const std::uint32_t lrank = desc.index(config.rank);

        comm::CommGroupCreateParams params{};
        params.description      = desc;
        params.local_group_rank = lrank;
        params.device_id        = config.device_id;
        params.locality         = rid.locality;
        params.policy           = comm_policy;
        params.stop             = comm_stop;

        auto plugin = comm::CommBackendRegistry::instance().select(params);
        if (!plugin) {
            throw std::runtime_error("Qwen4Instance: no comm plugin for role " + std::string(role));
        }
        auto grp   = plugin->create_group(params);
        auto ep    = grp->local_endpoint();
        auto peers = config.endpoint_exchange(
            desc.id, static_cast<std::uint32_t>(desc.members.size()), lrank, ep, 120000);
        grp->connect(peers, deadline);
        const auto view = dev_ctx.view(desc.stream_domain);
        grp->warmup(&view);
        auto* raw = grp.get();
        comm_groups.push_back(std::move(grp));
        comm_group_members.push_back(desc.members);
        by_id.emplace(gid, raw);
        return raw;
    };

    comm_bindings.tp_group      = get_role_group("tp");
    comm_bindings.pcp_group     = get_role_group("pcp");
    comm_bindings.sp_group      = get_role_group("sp");
    comm_bindings.ep_group      = get_role_group("ep");
    comm_bindings.etp_group     = get_role_group("etp");
    comm_bindings.vtp_group     = get_role_group("vocab_tp");

    comm::CollectiveGroup* pp_prev_grp = nullptr;
    comm::CollectiveGroup* pp_next_grp = nullptr;
    if (rid.pp.rank > 0U) {
        const std::string r = "pp_stage_" + std::to_string(rid.pp.rank - 1U) + "_to_" +
                              std::to_string(rid.pp.rank);
        pp_prev_grp = get_role_group(r);
    }
    if (rid.pp.rank + 1U < rid.pp.size) {
        const std::string r = "pp_stage_" + std::to_string(rid.pp.rank) + "_to_" +
                              std::to_string(rid.pp.rank + 1U);
        pp_next_grp = get_role_group(r);
    }
    pp_prev_group = pp_prev_grp;
    pp_next_group = pp_next_grp;

    if (rid.pp.size > 1U) {
        pipeline_exec_storage.emplace(dev_ctx.view(StreamDomain::Pipeline));
        comm_bindings.pipeline_exec = &*pipeline_exec_storage;
        const std::size_t pp_max_toks = std::max<std::size_t>(
            config.max_prefill_tokens,
            static_cast<std::size_t>(max_graph_batch) *
                static_cast<std::size_t>(std::max<std::uint32_t>(8U, config.draft_tokens + 1U)));
        const std::size_t mrope_bytes =
            (pp_max_toks + max_graph_batch) * 3U * sizeof(std::int32_t);
        // Qwen4 exchanges 4-stream HC residual [4*H, M] BF16 between PP stages!
        const std::size_t base_slot_bytes =
            static_cast<std::size_t>(model_cfg.text.residual_width()) * pp_max_toks * 2U +
            mrope_bytes;
        const std::size_t max_dflash_relay_toks = std::max<std::size_t>(
            dflash_relay.max_prefill_relay_tokens(config.max_prefill_tokens,
                                                  static_cast<std::size_t>(max_graph_batch)),
            static_cast<std::size_t>(max_graph_batch) *
                static_cast<std::size_t>(std::max<std::uint32_t>(8U, config.draft_tokens + 1U)));
        const std::size_t prev_slot_bytes =
            align_up(base_slot_bytes + dflash_relay.incoming_bytes(max_dflash_relay_toks), 4096U);
        const std::size_t next_slot_bytes =
            align_up(base_slot_bytes + dflash_relay.outgoing_bytes(max_dflash_relay_toks), 4096U);
        if (pp_prev_grp != nullptr) {
            pp_prev_link = std::make_unique<comm::PpStageLink>(
                *pp_prev_grp, 0U, prev_slot_bytes, max_flight_slots, &dev_ctx);
        }
        if (pp_next_grp != nullptr) {
            pp_next_link = std::make_unique<comm::PpStageLink>(
                *pp_next_grp, 1U, next_slot_bytes, max_flight_slots, &dev_ctx);
        }
        common::PipelineStageBindings pb{};
        pb.pp_rank   = rid.pp.rank;
        pb.pp_size   = rid.pp.size;
        pb.prev_link = pp_prev_link.get();
        pb.next_link = pp_next_link.get();
        stage_rt     = std::make_unique<common::StageProgramRuntime>(
            common::StageScheduleKind::PipelineDualFrontier, pb);
        comm_bindings.stage_rt = stage_rt.get();
    }
}

void Qwen4InstanceState::init_ple_device_group() {
    if (!ple_device_assignment.needs_all_reduce()) { return; }
    const auto& members = ple_device_assignment.group_members;
    // Reuse an already-connected collective group if its member list matches exactly.
    for (std::size_t i = 0; i < comm_groups.size() && i < comm_group_members.size(); ++i) {
        if (comm_groups[i] != nullptr && comm_group_members[i] == members) {
            comm_bindings.ple_group = comm_groups[i].get();
            return;
        }
    }
    if (!config.endpoint_exchange) {
        throw std::invalid_argument(
            "Qwen4Instance: multi-rank Device PLE requires endpoint_exchange");
    }
    const auto& rid = topo.rank(config.rank);
    model::GroupDescription desc{};
    desc.id            = kPleStageGroupIdBase + rid.dp.rank * rid.pp.size + rid.pp.rank;
    desc.members       = members;
    desc.usage         = model::GroupUsage::General;
    desc.stream_domain = StreamDomain::Compute;

    comm::CommGroupCreateParams params{};
    params.description      = desc;
    params.local_group_rank = ple_device_assignment.group_rank;
    params.device_id        = config.device_id;
    params.locality         = rid.locality;
    params.policy           = comm_policy;
    params.stop             = comm_stop;

    auto plugin = comm::CommBackendRegistry::instance().select(params);
    if (!plugin) { throw std::runtime_error("Qwen4Instance: no comm plugin for PLE group"); }
    auto grp            = plugin->create_group(params);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    auto ep             = grp->local_endpoint();
    auto peers          = config.endpoint_exchange(
        desc.id, static_cast<std::uint32_t>(members.size()), ple_device_assignment.group_rank, ep,
        120000);
    grp->connect(peers, deadline);
    const auto view = dev_ctx.view(StreamDomain::Compute);
    grp->warmup(&view);
    comm_bindings.ple_group = grp.get();
    comm_groups.push_back(std::move(grp));
    comm_group_members.push_back(desc.members);
}

void Qwen4InstanceState::init_expert_cache(std::size_t capacity_bytes) {
    offload_sources.clear();
    auto add_bank = [&](const std::string& prefix, const MoeFfnWeights& mw) {
        if (!mw.host_experts.has_value()) { return; }
        ExpertBankSource src{};
        src.gate_up = mw.host_experts->gate_up;
        src.down    = mw.host_experts->down;
        src.gate_up_upload =
            weights.host_expert_loader.host_transfer_view(prefix + "moe/experts/gate_up");
        src.down_upload =
            weights.host_expert_loader.host_transfer_view(prefix + "moe/experts/down");
        offload_sources.push_back(src);
    };
    for (const auto& lw : weights.layers) {
        add_bank("text/layers/" + std::to_string(lw.global_layer_idx) + "/", lw.moe);
    }
    if (offload_sources.empty()) { return; }
    ExpertCacheConfig ecfg{};
    ecfg.capacity_bytes  = (capacity_bytes / 256U) * 256U;
    auto expert_preparer = ops::make_expert_matrix_preparer();
    const auto reqs      = describe_expert_cache(offload_sources, ecfg, expert_preparer.get());
    if (config.memory.expert_cache_budget > 0U) {
        const auto smallest =
            std::ranges::min_element(reqs.banks, {}, &ExpertBankCacheLayout::entry_bytes);
        if (ecfg.capacity_bytes < smallest->entry_bytes) {
            throw std::invalid_argument("Qwen4 ExpertCache requires at least " +
                                        std::to_string(smallest->entry_bytes) +
                                        " bytes for one local expert");
        }
    }
    if (mem_planner.has_value()) {
        mem_planner->validate_host_alloc("ExpertCache pinned index ring", reqs.pinned_bytes);
    }
    expert_cache = std::make_unique<ExpertCache>(offload_sources, reqs, dev_ctx,
                                                 dev_ctx.transfer_view(),
                                                 std::span<const ExpertPlacement>{},
                                                 std::function<void(bool)>{},
                                                 std::move(expert_preparer));
    if (mem_planner.has_value()) {
        mem_planner->record_device_alloc(
            MemoryAllocCategory::Zone1ExpertCache,
            reqs.config.capacity_bytes + reqs.offset_bytes + reqs.divisor_bytes);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone1ExpertCache, reqs.pinned_bytes);
    }

    // Pre-populate ExpertCache round-robin across local layers using calibrated priority order
    // (e.g. 48x512 Flash Next hot experts) so decode hits warm GPU experts from token 0.
    const std::size_t num_banks = reqs.banks.size();
    if (num_banks > 0U && reqs.config.capacity_bytes > 0U) {
        std::vector<ExpertPlacement> initial;
        std::size_t cursor = 0U;
        std::uint32_t max_e = 0U;
        for (const auto& b : reqs.banks) { max_e = std::max(max_e, b.count); }
        for (std::uint32_t rank_e = 0U; rank_e < max_e; ++rank_e) {
            bool any_fit = false;
            for (std::size_t bi = 0U; bi < num_banks; ++bi) {
                const auto& b = reqs.banks[bi];
                if (rank_e >= b.count || b.entry_bytes == 0U) { continue; }
                if (cursor + b.entry_bytes > reqs.config.capacity_bytes) { continue; }
                std::uint32_t expert_id = rank_e;
                if (bi < weights.layers.size()) {
                    const auto prio =
                        default_expert_priority(model_cfg.text, weights.layers[bi].global_layer_idx);
                    if (rank_e < prio.size()) { expert_id = prio[rank_e]; }
                }
                if (expert_id < b.count) {
                    initial.push_back(ExpertPlacement{
                        ExpertKey{ExpertBankId{static_cast<std::uint32_t>(bi)}, expert_id}, cursor});
                    cursor += b.entry_bytes;
                    any_fit = true;
                }
            }
            if (!any_fit) { break; }
        }
        if (!initial.empty()) {
            expert_cache->replace(LayoutRegion{0U, reqs.config.capacity_bytes, 256U}, initial);
            std::vector<ExpertKey> keys;
            keys.reserve(initial.size());
            for (const auto& placement : initial) { keys.push_back(placement.key); }
            expert_cache->prepare({keys, {}});
            while (!expert_cache->progress().required_published) {
                expert_cache->wait_for_progress();
            }
            dev_ctx.synchronize(StreamDomain::Transfer);
            const auto ready = expert_cache->usage().ready_experts_per_bank;
            if (std::accumulate(ready.begin(), ready.end(), std::size_t{}) != initial.size()) {
                throw std::runtime_error("Qwen4 ExpertCache failed to warm all initial placements");
            }
            log::info("qwen4",
                      "ExpertCache pre-warmed " + std::to_string(initial.size()) + " experts (" +
                          std::to_string(cursor >> 20) + " / " +
                          std::to_string(reqs.config.capacity_bytes >> 20) + " MiB)");
        }
    }
}

void Qwen4InstanceState::init_moe_backends(std::int32_t max_tok, bool offload_moe_flag) {
    const auto& rid        = topo.rank(config.rank);
    const auto ep_sharing  = model::compute_ep_input_sharing_unsplit(topo, config.rank, true, true);
    const auto resolve_req = [&](const std::string& specific) -> std::string {
        const auto& requested =
            (specific.empty() || specific == "inherit") ? config.moe_backend : specific;
        return requested == "auto" ? std::string{} : requested;
    };
    const std::string dec_req = resolve_req(config.moe_decode_backend);
    const std::string pre_req = resolve_req(config.moe_prefill_backend);

    struct CacheKey {
        std::array<int, 15> fmt{};
        std::string plugin_name;
        bool operator==(const CacheKey&) const = default;
    };
    std::vector<std::pair<CacheKey, comm::MoeBackend*>> cache;

    auto get_or_make = [&](const MoeFfnWeights& mw, comm::MoeRegime regime,
                           const std::string& requested) -> comm::MoeBackend* {
        const bool layer_offload = offload_moe_flag && mw.host_experts.has_value();
        const auto mspec = make_qwen4_moe_topology_spec(
            model_cfg, mw, rid, comm_bindings, max_tok, layer_offload, &dev_ctx,
            layer_offload ? expert_cache.get() : nullptr, ep_wire_format, config.host_offload_busy,
            ep_sharing.fully_replicated, regime);
        auto plugin = comm::MoeBackendRegistry::instance().resolve(mspec, requested);
        const CacheKey key{
            {
                static_cast<int>(mw.device_experts.gate_up.format),
                static_cast<int>(mw.device_experts.gate_up.layout),
                static_cast<int>(mw.device_experts.down.format),
                static_cast<int>(mw.device_experts.down.layout),
                static_cast<int>(mw.shared_gate_up.weight.qtype),
                static_cast<int>(mw.shared_gate_up.weight.layout),
                static_cast<int>(mw.shared_down.weight.qtype),
                static_cast<int>(mw.shared_down.weight.layout),
                static_cast<int>(mw.gate_up_policy),
                static_cast<int>(mw.down_policy),
                static_cast<int>(mw.shared_gate_up.policy),
                static_cast<int>(mw.shared_down.policy),
                static_cast<int>(regime),
                static_cast<int>(layer_offload),
                static_cast<int>(mspec.calibrated_gate_up),
            },
            std::string(plugin->name()),
        };
        for (const auto& kv : cache) {
            if (kv.first == key) { return kv.second; }
        }
        auto ptr = plugin->create(mspec);
        ptr->prepare(mspec);
        auto* raw = ptr.get();
        moe_pool.push_back(std::move(ptr));
        cache.push_back({key, raw});
        return raw;
    };

    comm_bindings.layer_moe_backends.resize(weights.layers.size(), nullptr);
    comm_bindings.layer_moe_decode_backends.resize(weights.layers.size(), nullptr);
    comm_bindings.layer_moe_prefill_backends.resize(weights.layers.size(), nullptr);
    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        auto* dec_b = get_or_make(weights.layers[i].moe, comm::MoeRegime::Decode, dec_req);
        auto* pre_b = get_or_make(weights.layers[i].moe, comm::MoeRegime::Prefill, pre_req);
        comm_bindings.layer_moe_decode_backends[i]  = dec_b;
        comm_bindings.layer_moe_prefill_backends[i] = pre_b;
        comm_bindings.layer_moe_backends[i]         = dec_b;
    }
    if (!comm_bindings.layer_moe_backends.empty()) {
        comm_bindings.moe_backend = comm_bindings.layer_moe_backends[0];
    }
    if (comm_bindings.moe_backend != nullptr && rid.ep.size > 1U) {
        auto* dec0 = comm_bindings.moe_backend_for_layer(0, comm::MoeRegime::Decode);
        auto* pre0 = comm_bindings.moe_backend_for_layer(0, comm::MoeRegime::Prefill);
        log::info("qwen4", "Qwen4 EP MoE backend selected (rank=" + std::to_string(config.rank) +
                               " ep=" + std::to_string(rid.ep.size) + " decode=" +
                               std::string(dec0 ? dec0->name() : "none") + " prefill=" +
                               std::string(pre0 ? pre0->name() : "none") + " replicated=" +
                               (ep_sharing.fully_replicated ? "1" : "0") + ")");
    }
}

} // namespace ninfer::models::qwen4
