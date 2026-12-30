#include "deepseek_v41/program/internal.h"
#include "common/graph_warmup.h"
#include "common/speculative_config.h"
#include "deepseek_v41/execution/ffn.h"

#include "ninfer/artifact/reader.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"
#include "ninfer/media/acquire.h"
#include "ninfer/ops/residual/engram.h"
#include "ninfer/ops/weight_preparer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr std::size_t kWorkspaceAlignPadBytes  = std::size_t{4} << 20;
constexpr std::size_t kDefaultDiskCacheBytes   = std::size_t{256} << 20;
constexpr std::uint32_t kDefaultDiskIoDepth    = 256U;
constexpr model::GroupId kEngramPlacementSyncId = 0x73000000U;
constexpr std::int32_t kPcpSkipSwaFloorSentinel = 0x3FFFFFFF;

std::pair<std::size_t, std::size_t>
estimate_non_engram_weight_bytes(const artifact::Reader& reader, const DeepSeekV41Config& cfg,
                                 const model::ExecutionTopology& topo, model::RankId rank,
                                 std::int32_t device_id, const DeepSeekV41LoadOptions& base_opts) {
    DeepSeekV41LoadOptions probe = base_opts;
    probe.load_device_engram     = false;
    const auto plan              = build_sharding_plan(reader, cfg, topo, probe);
    const auto dev_preparer      = ops::make_weight_preparer();
    auto plan_bytes              = [&](const std::vector<model::WeightParamSpec>& specs,
                                       const artifact::CompositeBindingMap& comps, MemoryKind mk,
                                       std::int32_t dev) -> std::size_t {
        if (specs.empty()) { return 0U; }
        const auto rp = model::plan_rank_weights(specs, topo, rank);
        const auto rt = artifact::build_rank_tensor_requests(
            reader, rp, mk, dev,
            mk == MemoryKind::Device ? artifact::HostAccess::CpuOnly
                                     : artifact::HostAccess::DeviceTransfer,
            &comps, nullptr, probe.eplb_extra_slots);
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

std::uint8_t placement_to_vote(model::NgramPlacement p) noexcept {
    switch (p) {
    case model::NgramPlacement::Device: return 0U;
    case model::NgramPlacement::Host: return 1U;
    case model::NgramPlacement::Disk: return 2U;
    case model::NgramPlacement::Auto: return 0U;
    }
    return 0U;
}

model::NgramPlacement vote_to_placement(std::uint8_t v) noexcept {
    if (v >= 2U) { return model::NgramPlacement::Disk; }
    if (v == 1U) { return model::NgramPlacement::Host; }
    return model::NgramPlacement::Device;
}

model::NgramPlacement
sync_engram_placement_across_world(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                   const model::ExecutionTopology& topo, model::RankId rank,
                                   model::NgramPlacement local_vote) {
    const std::uint32_t world = topo.world_size();
    if (world <= 1U) { return local_vote; }
    if (!exchange) {
        throw std::invalid_argument(
            "DeepSeekV41Instance: Auto Engram placement consensus requires endpoint_exchange");
    }
    const std::array<std::byte, 1> payload{std::byte{placement_to_vote(local_vote)}};
    const auto peers = exchange(kEngramPlacementSyncId, world, rank, payload, 120000);
    if (peers.size() != world) {
        throw std::runtime_error("DeepSeekV41Instance: incomplete Engram placement exchange");
    }
    std::uint8_t agreed = 0U;
    for (const auto& peer : peers) {
        if (peer.size() != 1U) {
            throw std::runtime_error("DeepSeekV41Instance: malformed Engram placement vote");
        }
        agreed = std::max(agreed, static_cast<std::uint8_t>(peer[0]));
    }
    return vote_to_placement(agreed);
}

ops::EpWireFormat to_ep_wire(std::string_view s) {
    if (s == "fp8" || s == "FP8") return ops::EpWireFormat::Fp8E4m3;
    if (s.empty() || s == "bf16" || s == "BF16") return ops::EpWireFormat::Bf16;
    throw std::invalid_argument("deepseek_v41: unknown ep_wire_format: " + std::string(s));
}

bool is_supported_csa2_kv_quant(model::KvQuantKind kind) noexcept {
    return kind == model::KvQuantKind::Fp8G128 || kind == model::KvQuantKind::Nvfp4G16 ||
           kind == model::KvQuantKind::Bf16;
}

std::size_t compute_warmup_scratch_bytes(const DeepSeekV41ContextLayout& ctx_layout,
                                         std::uint32_t warm_seqs, std::uint32_t max_prefill_tokens,
                                         std::uint32_t provisional_max_ctx) noexcept {
    const std::size_t state_stride = align_up(ctx_layout.compiled.device_state_bytes, 256U);
    const std::uint32_t blk_toks   = std::max<std::uint32_t>(1U, ctx_layout.compiled.block_tokens);
    const std::uint32_t max_warm_prefill =
        std::min<std::uint32_t>(max_prefill_tokens,
                                std::min<std::uint32_t>(provisional_max_ctx, 256U));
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

std::vector<artifact::ObjectHandle>
engram_embed_object_handles(const artifact::Reader& reader, const DeepSeekV41Config& cfg,
                            std::span<const std::uint32_t> owned_slots) {
    std::vector<artifact::ObjectHandle> handles;
    const auto& bindings = reader.directory().bindings;
    for (const std::uint32_t slot : owned_slots) {
        const std::uint32_t lid = cfg.text.engram.layer_ids.at(slot);
        const std::string param = "text/layers/" + std::to_string(lid) + "/engram/embed";
        const auto it           = bindings.find(param);
        if (it == bindings.end() || it->second.parts.empty()) {
            throw std::invalid_argument("deepseek_v41: missing engram binding " + param);
        }
        handles.push_back(it->second.parts.front().object);
    }
    return handles;
}

struct MoeBackendCacheKey {
    std::uint32_t num_global_experts   = 0;
    std::uint32_t top_k                = 0;
    std::uint32_t hidden_size          = 0;
    std::uint32_t intermediate_size    = 0;
    std::uint32_t max_tokens_per_step  = 0;
    bool host_offload_enabled          = false;
    bool ep_input_replicated           = false;
    bool calibrated_gate_up            = false;
    QType weight_qtype                 = QType::BF16;
    QType down_weight_qtype            = QType::BF16;
    QuantLayout weight_layout          = QuantLayout::Contiguous;
    QuantLayout down_weight_layout     = QuantLayout::Contiguous;
    ops::ActivationPolicy gate_up_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy down_policy    = ops::ActivationPolicy::A16Only;
    ops::MoeActivationKind act_kind      = ops::MoeActivationKind::SwiGlu;
    std::uint32_t act_clamp_bits         = 0;
    ops::MoeRoutingKind route_kind       = ops::MoeRoutingKind::TopKSoftmax;
    bool route_has_shared_gate           = false;
    bool route_renormalize               = false;
    ops::SharedExpertKind shared_kind    = ops::SharedExpertKind::None;
    std::int32_t shared_intermediate     = 0;
    QType shared_gu_qtype                = QType::BF16;
    QType shared_dn_qtype                = QType::BF16;
    QuantLayout shared_gu_layout         = QuantLayout::Contiguous;
    QuantLayout shared_dn_layout         = QuantLayout::Contiguous;
    ops::ActivationPolicy shared_gu_pol  = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy shared_dn_pol  = ops::ActivationPolicy::A16Only;
    ops::EpWireFormat ep_wire_format     = ops::EpWireFormat::Bf16;
    comm::MoeRegime regime               = comm::MoeRegime::Unified;
    std::string plugin_name;

    bool operator==(const MoeBackendCacheKey&) const = default;
};

MoeBackendCacheKey make_moe_cache_key(const comm::MoeTopologySpec& s, std::string_view plugin,
                                      comm::MoeRegime key_regime) {
    return MoeBackendCacheKey{
        .num_global_experts  = s.num_global_experts,
        .top_k               = s.top_k,
        .hidden_size         = s.hidden_size,
        .intermediate_size   = s.intermediate_size,
        .max_tokens_per_step = s.max_tokens_per_step,
        .host_offload_enabled = s.host_offload_enabled,
        .ep_input_replicated = s.ep_input_replicated,
        .calibrated_gate_up  = s.calibrated_gate_up,
        .weight_qtype        = s.weight_qtype,
        .down_weight_qtype   = s.down_weight_qtype,
        .weight_layout       = s.weight_layout,
        .down_weight_layout  = s.down_weight_layout,
        .gate_up_policy      = s.gate_up_policy,
        .down_policy         = s.down_policy,
        .act_kind            = s.activation.kind,
        .act_clamp_bits      = std::bit_cast<std::uint32_t>(s.activation.clamp_limit),
        .route_kind          = s.routing.kind,
        .route_has_shared_gate = s.routing.has_shared_gate,
        .route_renormalize   = s.routing.renormalize,
        .shared_kind         = s.shared.kind,
        .shared_intermediate = s.shared.ffn.intermediate,
        .shared_gu_qtype     = s.shared.ffn.gate_up_qtype,
        .shared_dn_qtype     = s.shared.ffn.down_qtype,
        .shared_gu_layout    = s.shared.ffn.gate_up_layout,
        .shared_dn_layout    = s.shared.ffn.down_layout,
        .shared_gu_pol       = s.shared.ffn.gate_up_policy,
        .shared_dn_pol       = s.shared.ffn.down_policy,
        .ep_wire_format      = s.ep_wire_format,
        .regime              = key_regime,
        .plugin_name         = std::string(plugin),
    };
}

} // namespace

DeepSeekV41InstanceState::DeepSeekV41InstanceState(model::ModelLoadOptions opt)
    : config(std::move(opt)),
      comm_policy((config.comm_backend.empty() || config.comm_backend == "auto")
                      ? comm::CommSelectionPolicy::auto_select()
                      : comm::CommSelectionPolicy::explicit_backend(config.comm_backend)),
      ep_wire_format(to_ep_wire(config.ep_wire_format)),
      topo(model::build_topology(config.parallel)),
      dev_ctx(config.device_id) {
    config.memory.validate();
    if (config.artifact_path.empty()) {
        throw std::invalid_argument("DeepSeekV41Instance: artifact_path is empty");
    }
    if (config.serving_role == ServingRole::Unified &&
        config.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
        throw std::invalid_argument(
            "DeepSeekV41Instance: EncoderBridge handoff mode is invalid under Unified serving role");
    }

    artifact::Reader reader(config.artifact_path);
    if (!is_deepseek_v41_artifact(reader)) {
        throw std::invalid_argument("DeepSeekV41Instance: artifact is not DeepSeek-V4.1");
    }
    model_cfg = parse_config(reader);

    model::validate_stage_layers(config.parallel.stage_layers, config.parallel.pp_size,
                                 model_cfg.text.num_hidden_layers);

    if (!is_supported_csa2_kv_quant(config.kv_quant)) {
        throw std::invalid_argument(
            "DeepSeekV41Instance: --kv-quant supports fp8, nvfp4, or bf16 for CSA2, got '" +
            std::string(model::kv_quant_kind_name(config.kv_quant)) + "'");
    }
    if (config.index_cache_quant.has_value() &&
        !is_supported_csa2_kv_quant(*config.index_cache_quant)) {
        throw std::invalid_argument(
            "DeepSeekV41Instance: unsupported --index-cache-quant '" +
            std::string(model::kv_quant_kind_name(*config.index_cache_quant)) + "'");
    }

    const auto& rid          = topo.rank(config.rank);
    vtp_peers                = common::resolve_vtp_peer_replicas(topo, config.rank);
    const bool enc_only_p    = (config.serving_role == ServingRole::PrefillOnly &&
                                config.pd_handoff_mode == model::PdHandoffMode::EncoderBridge);
    const bool full_p_role   = (config.serving_role == ServingRole::PrefillOnly && !enc_only_p);

    // Validate and resolve speculative backend symmetrically against declared capabilities.
    const std::array<common::SpeculativeCapability, 1> spec_caps{{
        {model::SpeculativeKind::DSpark,
         model_cfg.dspark.present && model_cfg.dspark.num_layers > 0U,
         model_cfg.dspark.block_size, model_cfg.dspark.block_size},
    }};
    common::resolve_speculative_config("DeepSeekV41Instance", config.speculative,
                                       config.draft_tokens, spec_caps);
    if (enc_only_p) {
        config.speculative  = model::SpeculativeKind::None;
        config.draft_tokens = 0U;
    }

    const bool enable_dspark_spec =
        (config.speculative == model::SpeculativeKind::DSpark && config.draft_tokens > 0U);
    const bool enable_dspark_light = full_p_role && model_cfg.dspark.present;
    const bool load_dspark_any     = enable_dspark_spec || enable_dspark_light;
    has_full_dspark                = enable_dspark_spec;

    const bool dedicated_proposal =
        enable_dspark_spec && config.proposal_head == model::ProposalHeadMode::Dedicated &&
        model_cfg.text.has_proposal_head;
    if (enable_dspark_spec && config.proposal_head == model::ProposalHeadMode::Dedicated &&
        !model_cfg.text.has_proposal_head) {
        // Explicit fallback or fail? Follow GLM5Next contract: fail-fast if explicitly dedicated and absent.
        // Note: ModelLoadOptions default is Dedicated, so allow graceful fallback to Main if absent.
        config.proposal_head = model::ProposalHeadMode::Main;
    }

    const bool vision_active = config.enable_vision && model_cfg.vision.has_value() &&
                               config.serving_role != ServingRole::DecodeOnly;
    const bool enable_eplb = common::EplbModelHost::resolve_enabled(
        config, rid, config.memory.offload_moe_requested());

    // Phase 0: Anchor initial Device + Host snapshot BEFORE any comm, weight, or arena allocations.
    const auto initial_snap = device_memory_snapshot(config.device_id);
    const auto node_info    = common::compute_local_node_rank_info(topo, config.rank);
    const bool is_vis_producer =
        vision_active && rid.pp.rank == 0U && rid.tp.rank == 0U && rid.pcp.rank == 0U;
    mem_planner.emplace(initial_snap, config.memory, dev_ctx.properties().memory_profile,
                        node_info.local_ranks_on_node, is_vis_producer);

    max_flight_slots = std::max<std::uint32_t>(4U, rid.pp.size + 2U);

    const std::int32_t max_w =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(config.draft_tokens + 1U));
    const std::int32_t max_b =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(config.max_batch_size));
    max_graph_batch = max_b;
    const std::int32_t max_tok =
        std::max<std::int32_t>(static_cast<std::int32_t>(config.max_prefill_tokens),
                               max_graph_batch * max_w);
    max_step_tokens = max_tok;

    // 1. Initialize multi-rank collectives across all orthogonal axes.
    init_comm_groups();

    // 2. Build provisional L3 ContextSchema.
    ContextBuildOptions copts{};
    copts.model_id           = config.model_id;
    copts.kv_quant           = config.kv_quant;
    copts.index_cache_quant  = config.index_cache_quant;
    copts.block_tokens       = kDefaultCsa2BlockTokens;
    copts.serving_role       = config.serving_role;
    copts.pd_handoff_mode    = config.pd_handoff_mode;
    copts.include_dspark_swa = load_dspark_any;
    if (config.memory.kv_cache_budget) copts.reference_arena_bytes = config.memory.kv_cache_budget;
    ctx_layout = build_context_layout(model_cfg, topo, config.rank, copts);

    model_max_pos = model_cfg.text.max_position_embeddings > 0U
                        ? model_cfg.text.max_position_embeddings
                        : 1048576U;
    const std::uint32_t provisional_max_ctx =
        config.max_context_tokens > 0U ? config.max_context_tokens : model_max_pos;
    warmup_scratch_bytes =
        compute_warmup_scratch_bytes(ctx_layout, 1U, config.max_prefill_tokens, provisional_max_ctx);
    const std::size_t provisional_min_zone3 =
        common::compute_min_viable_zone3_bytes(ctx_layout.compiled, warmup_scratch_bytes);
    const auto reserved_zone3 =
        std::max(provisional_min_zone3,
                 common::requested_zone3_bytes(ctx_layout.compiled, rid.kv_cp.size, config));

    // 3. Resolve Engram placement (Device / Host / Disk) with accurate post-Zone1/Zone2/KV budget
    //    and all-world consensus across all ranks (including non-Engram PP stages).
    owned_engram_slots.clear();
    if (model_cfg.text.engram.present) {
        for (std::uint32_t slot = 0U; slot < model_cfg.text.engram.layer_ids.size(); ++slot) {
            const std::uint32_t lid = model_cfg.text.engram.layer_ids[slot];
            if (lid >= ctx_layout.stage_layer_begin && lid < ctx_layout.stage_layer_end) {
                owned_engram_slots.push_back(slot);
            }
        }
    }
    owns_engram_layers = !owned_engram_slots.empty();

    DeepSeekV41LoadOptions lopts{};
    lopts.serving_role          = config.serving_role;
    lopts.pd_handoff_mode       = config.pd_handoff_mode;
    lopts.load_vision           = vision_active;
    lopts.load_dspark_full      = enable_dspark_spec;
    lopts.load_dspark_light_swa = enable_dspark_light;
    lopts.load_proposal_head    = dedicated_proposal;
    lopts.load_device_engram    = false;
    lopts.offload_moe_experts   = config.memory.offload_moe_requested();
    lopts.eplb_extra_slots      = common::EplbModelHost::resolve_extra_slots(config, enable_eplb);

    std::vector<std::string> engram_objs;
    common::ngram::DiskOptions engram_disk_opts{};
    common::ngram::PlacementBudget engram_budget{};
    common::ngram::PlacementDecision engram_decision{};
    std::uint32_t engram_dev_row_rank  = 0U;
    std::uint32_t engram_dev_row_ranks = 1U;
    std::uint32_t engram_total_cols    = 0U;
    if (model_cfg.text.engram.present) {
        model::NgramPlacement local_vote = model::NgramPlacement::Device;
        if (owns_engram_layers) {
            const auto baked   = load_engram_resources(reader, model_cfg);
            engram_hasher      = std::make_unique<DeepSeekEngramHasher>(model_cfg, baked,
                                                                        owned_engram_slots);
            const auto handles = engram_embed_object_handles(reader, model_cfg, owned_engram_slots);
            engram_objs.reserve(handles.size());
            for (const auto h : handles) {
                engram_objs.push_back(artifact::object_id(reader.directory().object(h)));
            }

            const auto geom0      = reader.geometry(handles.front());
            const bool is_paged4k = (geom0.layout == QuantLayout::RowPagedG32_4K);
            engram_format_name    = is_paged4k ? "mxfp8_paged4k" : "mxfp8_interleaved";
            engram_table_bytes    = 0U;
            for (const auto h : handles) {
                engram_table_bytes += artifact::object_bytes(reader.directory().object(h));
            }

            // TP column sharding for Disk reads (2x Spark TP=2 halves NVMe IOPS & doubles PageCache).
            engram_total_cols = engram_hasher->columns();
            if (rid.tp.size > 1U && (engram_total_cols % rid.tp.size) == 0U) {
                engram_disk_opts.column_shard_count = engram_total_cols / rid.tp.size;
                engram_disk_opts.column_shard_begin =
                    rid.tp.rank * engram_disk_opts.column_shard_count;
            }
            engram_disk_opts.io_depth = kDefaultDiskIoDepth;
            engram_disk_opts.backend  = io::ReadQueueBackend::IoUring;
            engram_disk_opts.mode     = io::ReadMode::Direct;
            if (config.host_offload_busy != nullptr) {
                auto* busy_flag = config.host_offload_busy;
                engram_disk_opts.host_offload_busy = [busy_flag](bool busy) noexcept {
                    busy_flag->store(busy, std::memory_order_relaxed);
                };
            }

            // Estimate non-Engram Zone 1 weights, Zone 2 buffers, CUDA graphs, and KV floor
            // (mirroring qwen4/program/resources.cpp) before evaluating Device vs Host vs Disk.
            const auto [non_engram_dev_bytes, non_engram_host_bytes] =
                estimate_non_engram_weight_bytes(reader, model_cfg, topo, config.rank,
                                                 config.device_id, lopts);
            const auto pre_w_snap = device_memory_snapshot(config.device_id);
            const std::uint32_t local_layers =
                ctx_layout.stage_layer_end - ctx_layout.stage_layer_begin;
            const auto dev_gpolicy = graph_policy(model::NgramPlacement::Device);
            const auto dev_buckets = common::select_graph_buckets(
                config, topo, local_layers, dev_ctx.properties(), dev_gpolicy);
            const auto device_graphs = common::plan_batched_graphs(
                {config, topo, local_layers,
                 !ctx_layout.encoder_only_prefill && (rid.pp.rank + 1U == rid.pp.size), dev_buckets,
                 dev_ctx.properties(), true},
                dev_gpolicy);
            const auto batch_blocks =
                std::max<std::uint32_t>(1U, config.max_batch_size * 256U / copts.block_tokens);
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
                    std::max<std::uint32_t>(config.max_batch_size * 2U, 16U) *
                    sizeof(std::int32_t) +
                (std::size_t{192} << 20);
            const std::size_t est_zone2 = est_ws + est_aux;
            const std::size_t dev_avail_for_engram = mem_planner->available_device_for_optional(
                pre_w_snap, non_engram_dev_bytes + est_zone2, device_graphs.memory, kv_floor);

            const auto host_available =
                mem_planner->available_node_host(pre_w_snap.system_available_bytes);
            const auto pending_host = non_engram_host_bytes * node_info.local_ranks_on_node;
            const auto host_avail =
                host_available > pending_host ? host_available - pending_host : 0U;
            const std::size_t per_rank_host = host_avail / node_info.local_ranks_on_node;
            const std::size_t target_disk_cache =
                dev_ctx.properties().memory_profile.shared_physical_memory
                    ? std::min<std::size_t>(std::size_t{64} << 20, per_rank_host / 8U)
                    : std::min<std::size_t>(kDefaultDiskCacheBytes, per_rank_host / 4U);
            engram_disk_opts.cache_bytes =
                (target_disk_cache / common::ngram::kPageBytes) * common::ngram::kPageBytes;

            // Device row-sharding across TP ranks if Device placement is chosen.
            engram_dev_row_rank  = rid.tp.rank;
            engram_dev_row_ranks = rid.tp.size;

            engram_budget.device_bytes        = dev_avail_for_engram;
            engram_budget.node_host_bytes     = host_avail;
            engram_budget.per_rank_host_bytes = per_rank_host;
            engram_budget.local_weight_bytes  = is_paged4k
                                                    ? 0U
                                                    : align_up((engram_table_bytes +
                                                                engram_dev_row_ranks - 1U) /
                                                                   engram_dev_row_ranks,
                                                               256U);
            engram_budget.shared_table_bytes     = is_paged4k ? 0U : engram_table_bytes;
            engram_budget.node_ranks             = node_info.local_ranks_on_node;
            engram_budget.max_tokens             = static_cast<std::uint32_t>(max_tok);
            engram_budget.shared_physical_memory =
                dev_ctx.properties().memory_profile.shared_physical_memory;
            engram_budget.offload_moe_experts = config.memory.offload_moe_requested();
            engram_budget.disk                = engram_disk_opts;

            const std::array<common::ngram::PlacementBudget, 1> single_budget{engram_budget};
            engram_decision = common::ngram::resolve_ngram_placement(
                *engram_hasher, config.ngram_placement, single_budget, 0U);
            local_vote = engram_decision.placement;
        } else {
            local_vote = (config.ngram_placement == model::NgramPlacement::Auto)
                             ? model::NgramPlacement::Device
                             : config.ngram_placement;
        }

        // All world ranks participate in Auto Engram placement consensus (non-owners vote 0=Device).
        model::NgramPlacement agreed = local_vote;
        if (config.ngram_placement == model::NgramPlacement::Auto && topo.world_size() > 1U) {
            agreed = sync_engram_placement_across_world(config.endpoint_exchange, topo, config.rank,
                                                        local_vote);
            if (owns_engram_layers && agreed != local_vote) {
                const std::array<common::ngram::PlacementBudget, 1> single_budget{engram_budget};
                engram_decision = common::ngram::resolve_ngram_placement(*engram_hasher, agreed,
                                                                         single_budget, 0U);
            }
        }
        resolved_engram_placement = agreed;
        if (config.ngram_placement == model::NgramPlacement::Auto) {
            config.ngram_placement = agreed;
        }
        engram_column_sharded = (owns_engram_layers &&
                                 resolved_engram_placement == model::NgramPlacement::Disk &&
                                 engram_disk_opts.column_shard_count > 0U &&
                                 engram_disk_opts.column_shard_count < engram_total_cols);
    }

    // 4. Load Zone 1 weights via ParallelWeightLoader.
    lopts.load_device_engram =
        (owns_engram_layers && resolved_engram_placement == model::NgramPlacement::Device);

    common::EplbLoadPlan eplb_plan{
        eplb_host, lopts.eplb_extra_slots, model_cfg.text.moe.n_activated_experts,
        deepseek_v41_activation(model_cfg.text)};

    auto upload_exec = dev_ctx.compute_view();
    weights          = load_weights(reader, model_cfg, topo, config.rank, config.device_id, lopts,
                                    enable_eplb ? &eplb_plan : nullptr, &upload_exec);
    dev_ctx.synchronize(StreamDomain::Compute);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone1Weights,
                                     weights->device_weight_bytes);
    if (weights->host_weight_bytes > 0U) {
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone1Weights,
                                       weights->host_weight_bytes);
    }

    // 5. Construct unified common/ngram Engram table, DeviceStaging, and NgramDriver.
    if (owns_engram_layers && engram_hasher != nullptr) {
        std::vector<std::string_view> obj_views;
        obj_views.reserve(engram_objs.size());
        for (const auto& s : engram_objs) { obj_views.push_back(s); }

        if (resolved_engram_placement == model::NgramPlacement::Device) {
            engram_table = std::make_unique<common::ngram::DeviceShardedTable>(
                *engram_hasher, weights->device_engram_tables, engram_dev_row_rank,
                engram_dev_row_ranks);
        } else if (resolved_engram_placement == model::NgramPlacement::Host) {
            engram_table = std::make_unique<common::ngram::HostMappedTable>(
                *engram_hasher, reader, obj_views);
            mem_planner->record_shared_node_host_alloc(engram_decision.node_shared_host_bytes);
        } else {
            engram_table = std::make_unique<common::ngram::DiskIoUringTable>(
                *engram_hasher, reader, obj_views, engram_disk_opts);
        }
        engram_staging =
            std::make_unique<common::ngram::DeviceStaging>(dev_ctx, *engram_table,
                                                           static_cast<std::uint32_t>(max_tok));
        engram_driver =
            std::make_unique<common::ngram::NgramDriver>(*engram_table, *engram_staging,
                                                         static_cast<std::uint32_t>(max_tok));
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         engram_decision.device_staging_bytes);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       engram_decision.per_rank_host_aux_bytes);
    }

    if (!weights->resources.tokenizer_json.empty()) {
        tok = make_deepseek_v41_tokenizer(weights->resources);
    }
    public_vocab_size = model_cfg.text.vocab_size;
    if (tok != nullptr && tok->vocab_size() > 0U) {
        if (tok->vocab_size() > model_cfg.text.vocab_size) {
            throw std::invalid_argument(
                "DeepSeekV41Instance: tokenizer vocab_size exceeds physical vocab_size");
        }
        if (!tok->has_exact_token_domain(tok->vocab_size())) {
            throw std::invalid_argument(
                "DeepSeekV41Instance: tokenizer must cover a contiguous token domain");
        }
        public_vocab_size = static_cast<std::uint32_t>(tok->vocab_size());
    }

    // 6. Execution graph bucket & capture planning (respects target graph-cap and eager-head properties).
    graph_suite.set_max_entries(dev_ctx.properties().max_graph_executables);
    graph_suite.set_eager_light_heads(dev_ctx.properties().prefer_eager_light_heads);
    const std::uint32_t local_layers =
        ctx_layout.stage_layer_end - ctx_layout.stage_layer_begin;
    auto gpolicy = graph_policy(resolved_engram_placement);
    auto buckets = common::select_graph_buckets(config, topo, local_layers, dev_ctx.properties(),
                                                gpolicy);
    gpolicy.ngram_split_segments =
        engram_segments({ctx_layout.stage_layer_begin, ctx_layout.stage_layer_end});
    graph_capture_plan = common::plan_batched_graphs(
        {config, topo, local_layers, weights->owns_output_head, buckets, dev_ctx.properties(),
         owns_engram_layers},
        gpolicy);
    const auto& graph_spec = graph_capture_plan.memory;

    // 7. Allocate Zone 2 fixed metadata & auxiliary buffers.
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
    aux_dev  = DeviceBuffer(config.device_id, std::max<std::size_t>(256U, aux_plan.device_bytes));
    aux_pool = FixedAuxPool(aux_plan, aux_dev.span());
    initialize_fixed_aux_page_tables(aux_pool, upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, aux_dev.size());

    last_tokens_dev = DeviceBuffer(config.device_id, max_seqs * sizeof(std::int32_t));
    zero_device_bytes_kernel_async(last_tokens_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, last_tokens_dev.size());

    common::CoupledVocabConfig vcfg{};
    vcfg.vocab_size   = static_cast<std::int32_t>(public_vocab_size);
    vcfg.shard_begin  = weights->owns_output_head ? weights->vocab_shard_begin : 0;
    vcfg.shard_rows   = weights->owns_output_head
                            ? weights->vocab_shard_rows
                            : static_cast<std::int32_t>(model_cfg.text.vocab_size);
    vcfg.vtp_rank     = rid.vocab_tp.rank;
    vcfg.vtp_size     = rid.vocab_tp.size;
    vcfg.vtp_replicas = vtp_peers.distinct_dp_ranks.size();
    vcfg.hidden_size  = static_cast<std::int32_t>(model_cfg.text.hidden_size);
    vcfg.max_batch    = max_graph_batch;
    vcfg.max_width    = max_w;
    vcfg.lm_head_qtype =
        weights->owns_output_head ? weights->output_head.weight.qtype : QType::BF16;
    vcfg.lm_head_layout =
        weights->owns_output_head ? weights->output_head.weight.layout : QuantLayout::Contiguous;
    vcfg.policy    = weights->owns_output_head ? weights->output_head.policy
                                               : ops::ActivationPolicy::A16Only;
    vcfg.vtp_group = comm_bindings.vtp_group;
    vocab_exec     = std::make_unique<common::CoupledVocabExecutor>(vcfg);

    common::CoupledVocabConfig pvcfg = vcfg;
    if (weights->dspark.loaded && !weights->dspark.light_swa_only &&
        weights->dspark.dspark_head.weight.qdata != nullptr) {
        pvcfg.lm_head_qtype  = weights->dspark.dspark_head.weight.qtype;
        pvcfg.lm_head_layout = weights->dspark.dspark_head.weight.layout;
        pvcfg.policy         = weights->dspark.dspark_head.policy;
    }
    proposal_vocab_exec = std::make_unique<common::CoupledVocabExecutor>(pvcfg);

    if (weights->owns_output_head) {
        penalties.emplace(dev_ctx, max_seqs, vcfg.vtp_replicas, vcfg.shard_begin, vcfg.shard_rows,
                          true, vcfg.vocab_size);
        penalties->clear(upload_exec);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         common::ShardedPenaltyState::device_bytes(
                                             max_seqs, vcfg.vtp_replicas, vcfg.shard_rows));
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       penalties->pinned_bytes());
    }
    step_meta = std::make_unique<DeepSeekV41StepMeta>(
        model_cfg, *weights, max_tok, max_graph_batch, max_w, config.device_id, max_flight_slots,
        vcfg.vtp_replicas > 1U ? vcfg.vtp_size : 1U, public_vocab_size);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                     step_meta->device_bytes());
    mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                   step_meta->pinned_bytes_total());

    const std::size_t gscratch_bytes = DeepSeekV41StepExecutor::required_graph_scratch_bytes(
        model_cfg, max_graph_batch, max_w, weights->dspark.loaded, rid.pp.size > 1U);
    graph_scratch_dev = DeviceBuffer(config.device_id, gscratch_bytes);
    zero_device_bytes_kernel_async(graph_scratch_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                     graph_scratch_dev.size());

    // Pre-allocate resident step-executor device buffers BEFORE Zone 3 planning (F-09 / F-15).
    if (owns_engram_layers && engram_driver != nullptr) {
        const std::int32_t H = static_cast<std::int32_t>(model_cfg.text.hidden_size);
        const std::int32_t S = static_cast<std::int32_t>(model_cfg.text.mhc.streams);
        const std::int32_t cols =
            static_cast<std::int32_t>(model_cfg.text.engram.num_hash_cols());
        const std::int32_t rb = static_cast<std::int32_t>(ops::kEngramMxfp8RowBytes);

        const std::size_t cont_bytes = ResidualContinuation::bytes(H, S, max_step_tokens);
        engram_cont_dev = DeviceBuffer(config.device_id, std::max<std::size_t>(256U, cont_bytes));
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         engram_cont_dev.size());

        const std::size_t per_layer_bytes =
            align_up(static_cast<std::size_t>(rb) * static_cast<std::size_t>(cols) *
                         static_cast<std::size_t>(max_step_tokens),
                     256U);
        engram_staged_dev = DeviceBuffer(config.device_id, per_layer_bytes * 2U);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         engram_staged_dev.size());
        if (engram_column_sharded) {
            engram_ag_scratch_dev = DeviceBuffer(config.device_id, per_layer_bytes);
            mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                             engram_ag_scratch_dev.size());
        }
    }
    if (max_w > 1) {
        const auto& kv_fmt = ctx_layout.kv_format;
        const std::size_t swa_row_b =
            kv_fmt.swa_code_row_bytes(static_cast<std::int32_t>(model_cfg.text.csa2.head_dim));
        const std::size_t max_slots =
            static_cast<std::size_t>(max_w) * static_cast<std::size_t>(max_graph_batch);
        const std::size_t codes_bytes = align_up(swa_row_b * max_slots, 256U);
        const std::size_t scales_bytes =
            ops::Csa2KvFormat::swa_is_planar(kv_fmt.swa_kv_quant)
                ? align_up(sizeof(float) * max_slots, 256U)
                : 0U;
        const std::size_t per_layer_swa = codes_bytes + scales_bytes;
        if (local_layers > 0U && per_layer_swa > 0U) {
            verify_temp_swa_dev =
                DeviceBuffer(config.device_id, per_layer_swa * local_layers);
            mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                             verify_temp_swa_dev.size());
        }
    }
    if (rid.dcp.size == 1U && rid.pcp.size > 1U) {
        std::vector<std::int32_t> h_skip(static_cast<std::size_t>(max_graph_batch),
                                         kPcpSkipSwaFloorSentinel);
        const std::size_t skip_bytes = h_skip.size() * sizeof(std::int32_t);
        pcp_skip_swa_floor_dev = DeviceBuffer(config.device_id, align_up(skip_bytes, 256U));
        pcp_skip_swa_floor_dev.copy_from_host(h_skip.data(), skip_bytes);
        comm_bindings.pcp_skip_swa_floor =
            Tensor(pcp_skip_swa_floor_dev.span().subspan(0U, skip_bytes), DType::I32,
                   {max_graph_batch});
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         pcp_skip_swa_floor_dev.size());
    }
    dev_ctx.synchronize(StreamDomain::Compute);

    // 8. Initialize MoE backends (main 40L + DSpark 3L) & unified 40+3L EPLB host.
    init_moe_backends(max_tok);

    if (!eplb_plan.layers.empty()) {
        const auto* backend = comm_bindings.moe_backend;
        eplb_host.initialize(config, topo, config.rank, dev_ctx, comm_bindings.ep_group,
                             backend ? backend->name() : config.moe_backend,
                             std::move(eplb_plan.layers), &*mem_planner,
                             eplb_host.max_routed_tokens_per_call(moe_pool));
    }

    // 9. Build Text & DSpark executors and compute exact workspace budget.
    text_exec = std::make_unique<DeepSeekV41TextExecutor>(
        model_cfg, ctx_layout, *weights, topo, config.rank, comm_bindings, max_tok, max_graph_batch,
        config.device_id);
    if (weights->dspark.loaded) {
        dspark_exec = std::make_unique<DeepSeekV41DsparkExecutor>(
            model_cfg, ctx_layout, *weights, topo, config.rank, comm_bindings, max_tok,
            max_graph_batch, config.device_id);
    }

    std::size_t llm_ws_bytes = 0U;
    {
        const std::int32_t H  = static_cast<std::int32_t>(model_cfg.text.hidden_size);
        const std::int32_t nt = static_cast<std::int32_t>(model_cfg.dspark.target_layer_ids.size());
        SizingArena sa;
        if (weights->owns_output_head) { (void)sa.alloc_tensor(DType::BF16, {H, max_tok}); }
        if (dspark_exec != nullptr && nt > 0) {
            (void)sa.alloc_tensor(DType::BF16, {nt * H, max_tok});
        }
        {
            auto s1 = sa.scope();
            (void)sa.alloc_bytes(text_exec->workspace_bytes(max_tok, max_graph_batch, max_w));
        }
        if (dspark_exec != nullptr) {
            auto s2 = sa.scope();
            (void)sa.alloc_bytes(dspark_exec->workspace_bytes(max_tok, max_graph_batch, pvcfg));
        }
        {
            auto s3 = sa.scope();
            (void)sa.alloc_tensor(DType::BF16, {H, max_graph_batch});
            (void)sa.alloc_bytes(2U * max_graph_batch * sizeof(std::int32_t));
            (void)sa.alloc_tensor(DType::I32, {max_graph_batch});
            (void)sa.alloc_bytes(common::CoupledVocabExecutor::workspace_bytes(vcfg));
        }
        if (has_full_dspark && max_w > 1) {
            auto decision = sa.scope();
            (void)sa.alloc_tensor(DType::I32,
                                  {ops::kMarkovProposalCandidates, max_w - 1, max_graph_batch});
            (void)sa.alloc_tensor(DType::FP32,
                                  {ops::kMarkovProposalCandidates, max_w - 1, max_graph_batch});
            (void)sa.alloc_bytes(common::CoupledVocabExecutor::workspace_bytes(vcfg));
        }
        llm_ws_bytes = std::max(sa.peak_bytes(), common::ShardedPenaltyState::kChunkBytes);
    }
    llm_ws_bytes = align_up(llm_ws_bytes + kWorkspaceAlignPadBytes, 256U);

    const auto max_staging =
        OutputStagingLayout::compute(max_graph_batch, max_w, true, true, kMaxTopLogprobs);
    const std::size_t output_staging_bytes_per_slot =
        align_up(max_staging.total_bytes + 4096U, 256U);
    const std::size_t scatter_cap_per_slot = std::max<std::size_t>(8192U, max_pages * 4U);
    const std::size_t draft_readback_per_slot =
        align_up(static_cast<std::size_t>(max_graph_batch) *
                         static_cast<std::size_t>(std::max<std::int32_t>(1, max_w - 1)) *
                         sizeof(std::int32_t) +
                     64U,
                 256U);
    const std::size_t ragged_samp_per_slot =
        align_up(static_cast<std::size_t>(max_graph_batch) * 4U * sizeof(std::int32_t) + 256U,
                 256U);
    const std::size_t backend_staging_dev_bytes =
        static_cast<std::size_t>(max_flight_slots) * scatter_cap_per_slot *
        sizeof(DevicePageScatterEntry);
    const std::size_t backend_staging_host_bytes =
        static_cast<std::size_t>(max_flight_slots) *
        (output_staging_bytes_per_slot + scatter_cap_per_slot * sizeof(DevicePageScatterEntry) +
         draft_readback_per_slot + ragged_samp_per_slot);

    // 10. Stage-0 VisionOutputPool + VisionStagingRing + DeepSeekVisionRunner
    std::size_t ws_bytes     = llm_ws_bytes;
    const bool has_vis_stage = weights->owns_embedding && vision_active;
    if (is_vis_producer) {
        const auto mem_snap_pre = device_memory_snapshot(config.device_id);
        const std::size_t avail_for_vision = mem_planner->available_device_for_optional(
            mem_snap_pre, llm_ws_bytes + backend_staging_dev_bytes, graph_spec, reserved_zone3);

        const auto& vcfg_m = *model_cfg.vision;
        const std::size_t bytes_per_feature =
            static_cast<std::size_t>(model_cfg.text.hidden_size) * 2U;
        const std::uint32_t model_max_unit_features =
            std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(model_cfg.vision_processor.max_image_tokens));

        DeepSeekVisionEncoder probe_enc(vcfg_m, *weights->vision);
        models::vision::VisionPoolPlanInputs vpin{};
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
            return DeepSeekVisionRunner::workspace_bytes(
                static_cast<std::int32_t>(model_cfg.text.hidden_size), &probe_enc, f,
                static_cast<std::uint32_t>(max_tok));
        };
        vision_pool_plan = models::vision::plan_vision_pool_capacity(vpin, query_vis_ws);
        if (vision_pool_plan.output_bytes > 0U) {
            vision_output_dev = DeviceBuffer(config.device_id, vision_pool_plan.output_bytes);
        }
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2VisionOutput,
                                         vision_output_dev.size());
        vision_output_pool.emplace(
            models::vision::VisionOutputPoolConfig{bytes_per_feature,
                                                   vision_pool_plan.block_features,
                                                   vision_pool_plan.pool_blocks},
            vision_output_dev.span());

        const auto init_stage_feats = std::clamp(vision_pool_plan.max_unit_features, 1U, 1024U);
        const auto slot_bytes       = probe_enc.staging_bytes(init_stage_feats);
        vision_staging_ring.emplace(dev_ctx, slot_bytes);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       VisionStagingRing::kSlots * slot_bytes);
    }
    if (has_vis_stage) {
        const auto col_stage_bytes =
            DeepSeekVisionRunner::staging_bytes_for(static_cast<std::uint32_t>(max_tok));
        slot_vision_cols_pinned.reserve(max_flight_slots);
        for (std::uint32_t i = 0U; i < max_flight_slots; ++i) {
            slot_vision_cols_pinned.emplace_back(col_stage_bytes);
            mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta, col_stage_bytes);
        }
        vision_runner = std::make_unique<DeepSeekVisionRunner>(
            model_cfg, *weights, vision_store, rid,
            vision_output_pool ? &*vision_output_pool : nullptr,
            vision_staging_ring ? &*vision_staging_ring : nullptr, comm_bindings.tp_group,
            comm_bindings.pcp_group);
        ws_bytes = align_up(std::max(llm_ws_bytes, vision_pool_plan.workspace_bytes), 256U);
    }

    ws_dev = DeviceBuffer(config.device_id, ws_bytes);
    zero_device_bytes_kernel_async(ws_dev.span(), upload_exec);
    ws_arena = WorkspaceArena(ws_dev.span());
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2Workspace, ws_dev.size());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 11. Zone 3 planning + multi-rank sync + ContextSchema finalization.
    Zone3PlanRequest z3_req{};
    z3_req.pending_backend_staging_device = backend_staging_dev_bytes;
    const auto snapshot_budget = is_vis_producer && rid.dp.rank != 0U
                                     ? std::min(media::MediaAcquirePolicy{}.max_bytes,
                                                mem_planner->report().node_media_cache_bytes)
                                     : 0U;
    z3_req.pending_backend_staging_host = backend_staging_host_bytes + snapshot_budget;
    z3_req.graph_spec                   = graph_spec;
    z3_req.min_zone3_device_bytes       = provisional_min_zone3;
    z3_req.requires_host_direct         = ctx_layout.compiled.has_host_direct_tracks;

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

    // 12. Wire DeepSeekV41StepExecutor + GpuExecutionBackend + PdTransferHub.
    max_active_seqs = static_cast<std::int32_t>(max_seqs);
    step_executor   = std::make_unique<DeepSeekV41StepExecutor>(*this);

    GpuExecutionBackendConfig gcfg{};
    gcfg.max_flight_slots          = max_flight_slots;
    gcfg.output_staging_bytes      = output_staging_bytes_per_slot;
    gcfg.scatter_capacity_per_slot = scatter_cap_per_slot;
    gcfg.state_image_bytes         = ctx_layout.compiled.device_state_bytes;
    gcfg.local_replica_id          = rid.dp.rank;
    if (weights->owns_output_head) gcfg.vtp_served_replicas = vtp_peers.distinct_dp_ranks;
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
    if (!config.enable_warmup) { mem_planner->audit_post_init(post_zone3_snap); }

    // 13. Populate ModelRuntimeDescriptor.
    build_runtime_descriptor(max_seqs);
    if (config.enable_graph) { runtime_desc.model_spec.graph_buckets = std::move(buckets); }
    runtime_desc.remote_snapshot_budget = snapshot_budget;
}

DeepSeekV41InstanceState::~DeepSeekV41InstanceState() {
    if (engram_driver) {
        try {
            engram_driver->drain();
        } catch (...) {}
    }
    graph_suite.invalidate_all();
    comm::close_collective_groups(comm_groups, *comm_stop, dev_ctx,
                                  std::chrono::steady_clock::now() + std::chrono::seconds(2));
    gpu_backend.reset();
    engram_driver.reset();
    engram_staging.reset();
    engram_table.reset();
}

void DeepSeekV41InstanceState::init_comm_groups() {
    const auto& rid = topo.rank(config.rank);
    if (topo.world_size() <= 1U) { return; }
    if (!config.endpoint_exchange) {
        throw std::invalid_argument(
            "DeepSeekV41Instance: world_size > 1 requires endpoint_exchange callback");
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
            throw std::runtime_error("DeepSeekV41Instance: no comm plugin for role " +
                                     std::string(role));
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
        by_id.emplace(gid, raw);
        return raw;
    };

    comm_bindings.tp_group    = get_role_group("tp");
    comm_bindings.pcp_group   = get_role_group("pcp");
    comm_bindings.dcp_group   = get_role_group("dcp");
    comm_bindings.kv_cp_group = get_role_group("kv_cp");
    comm_bindings.sp_group    = get_role_group("sp");
    comm_bindings.ep_group    = get_role_group("ep");
    comm_bindings.etp_group   = get_role_group("etp");
    comm_bindings.vtp_group   = get_role_group("vocab_tp");

    if (rid.pp.rank > 0U) {
        const std::string r = "pp_stage_" + std::to_string(rid.pp.rank - 1U) + "_to_" +
                              std::to_string(rid.pp.rank);
        pp_prev_group = get_role_group(r);
    }
    if (rid.pp.rank + 1U < rid.pp.size) {
        const std::string r = "pp_stage_" + std::to_string(rid.pp.rank) + "_to_" +
                              std::to_string(rid.pp.rank + 1U);
        pp_next_group = get_role_group(r);
    }

    if (rid.pp.size > 1U) {
        pipeline_exec_storage.emplace(dev_ctx.view(StreamDomain::Pipeline));
        comm_bindings.pipeline_exec = &*pipeline_exec_storage;
        const std::size_t pp_max_toks = std::max<std::size_t>(
            config.max_prefill_tokens,
            static_cast<std::size_t>(max_graph_batch) *
                static_cast<std::size_t>(std::max<std::uint32_t>(8U, config.draft_tokens + 1U)));
        // Exchange 4-stream mHC residual [S*H, T] BF16 + pre_mix [S, T] FP32.
        const std::size_t slot_bytes = align_up(
            pp_max_toks * (static_cast<std::size_t>(model_cfg.text.mhc.streams) *
                               model_cfg.text.hidden_size * 2U +
                           static_cast<std::size_t>(model_cfg.text.mhc.streams) * sizeof(float)),
            4096U);
        if (pp_prev_group != nullptr) {
            pp_prev_link = std::make_unique<comm::PpStageLink>(
                *pp_prev_group, 0U, slot_bytes, max_flight_slots, &dev_ctx);
        }
        if (pp_next_group != nullptr) {
            pp_next_link = std::make_unique<comm::PpStageLink>(
                *pp_next_group, 1U, slot_bytes, max_flight_slots, &dev_ctx);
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

void DeepSeekV41InstanceState::init_moe_backends(std::int32_t max_tok) {
    const auto& rid       = topo.rank(config.rank);
    const auto ep_sharing = model::compute_ep_input_sharing(topo, config.rank);

    const auto resolve_req = [&](const std::string& specific) -> std::string {
        const auto& requested =
            (specific.empty() || specific == "inherit") ? config.moe_backend : specific;
        return requested == "auto" ? std::string{} : requested;
    };
    const std::string dec_req = resolve_req(config.moe_decode_backend);
    const std::string pre_req = resolve_req(config.moe_prefill_backend);

    std::vector<std::pair<MoeBackendCacheKey, comm::MoeBackend*>> backend_cache;

    auto get_or_create_backend = [&](const MoeFfnWeights& mw, std::uint32_t num_experts,
                                     std::uint32_t top_k, std::int32_t cap_tok,
                                     comm::MoeRegime regime,
                                     const std::string& requested) -> comm::MoeBackend* {
        const auto mspec = make_deepseek_v41_moe_topology_spec(
            model_cfg, mw, num_experts, top_k, rid, comm_bindings, cap_tok, &dev_ctx,
            ep_wire_format, ep_sharing.fully_replicated, regime);
        auto plugin = comm::MoeBackendRegistry::instance().resolve(mspec, requested);
        // Share prepared backends across Decode/Prefill when both resolve to the same plugin
        // with identical topology/weight/layout/policy signature; keep distinct when regimes differ
        // in explicit request or resolved plugin.
        const comm::MoeRegime key_regime =
            (pre_req == dec_req) ? comm::MoeRegime::Unified : regime;
        const auto key = make_moe_cache_key(mspec, plugin->name(), key_regime);
        for (const auto& [k, ptr] : backend_cache) {
            if (k == key) { return ptr; }
        }
        auto ptr = plugin->create(mspec);
        ptr->prepare(mspec);
        auto* raw = ptr.get();
        moe_pool.push_back(std::move(ptr));
        backend_cache.emplace_back(key, raw);
        return raw;
    };

    // Per-layer main MoE backends (deduplicated by exact weight/quant/layout/policy/plugin signature,
    // supporting heterogeneous layers such as Spark EXL3 L0..17/25..39 (b3,b3,b3) vs L18..24 (b2,b2,b3)).
    const std::size_t n_layers = model_cfg.text.num_hidden_layers;
    comm_bindings.moe_decode_backends.assign(n_layers, nullptr);
    comm_bindings.moe_prefill_backends.assign(n_layers, nullptr);
    comm_bindings.moe_backend = nullptr;
    for (std::uint32_t l = ctx_layout.stage_layer_begin; l < ctx_layout.stage_layer_end; ++l) {
        const auto& lw = weights->layers[l];
        if (!lw.loaded || lw.kv_bridge_only) { continue; }
        comm_bindings.moe_decode_backends[l] = get_or_create_backend(
            lw.moe, model_cfg.text.moe.n_routed_experts, model_cfg.text.moe.n_activated_experts,
            max_tok, comm::MoeRegime::Decode, dec_req);
        comm_bindings.moe_prefill_backends[l] = get_or_create_backend(
            lw.moe, model_cfg.text.moe.n_routed_experts, model_cfg.text.moe.n_activated_experts,
            max_tok, comm::MoeRegime::Prefill, pre_req);
        if (comm_bindings.moe_backend == nullptr) {
            comm_bindings.moe_backend = comm_bindings.moe_decode_backends[l];
        }
    }

    // Per-layer DSpark MoE backends (128E top-3, Decode regime, deduplicated across layers).
    comm_bindings.dspark_moe_backends.clear();
    if (weights->dspark.loaded && !weights->dspark.light_swa_only &&
        !weights->dspark.layers.empty()) {
        const std::int32_t draft_cap =
            std::max<std::int32_t>(1, max_graph_batch *
                                          static_cast<std::int32_t>(model_cfg.dspark.block_size));
        comm_bindings.dspark_moe_backends.assign(weights->dspark.layers.size(), nullptr);
        for (std::size_t d = 0U; d < weights->dspark.layers.size(); ++d) {
            const auto& dl = weights->dspark.layers[d];
            if (!dl.loaded || dl.light_swa_only) { continue; }
            comm_bindings.dspark_moe_backends[d] = get_or_create_backend(
                dl.moe, model_cfg.dspark.n_routed_experts, model_cfg.dspark.n_activated_experts,
                draft_cap, comm::MoeRegime::Decode, dec_req);
        }
    }
}

} // namespace ninfer::models::deepseek_v41
