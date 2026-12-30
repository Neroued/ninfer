#include "qwen3_5/program/internal.h"
#include "common/graph_warmup.h"
#include "common/speculative_config.h"

#include "ninfer/ops/weight_preparer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::models::qwen3_5 {

namespace {

ops::EpWireFormat to_ep_wire(std::string_view s) {
    if (s == "fp8" || s == "FP8") return ops::EpWireFormat::Fp8E4m3;
    if (s.empty() || s == "bf16" || s == "BF16") return ops::EpWireFormat::Bf16;
    throw std::invalid_argument("unknown ep_wire_format: " + std::string(s));
}

std::size_t compute_warmup_scratch_bytes(const Qwen35ContextLayout& ctx_layout,
                                         std::uint32_t warm_seqs, std::uint32_t max_prefill_tokens,
                                         std::uint32_t provisional_max_ctx) noexcept {
    const std::size_t state_stride = align_up(ctx_layout.compiled.device_state_bytes, 256U);
    const std::uint32_t blk_toks   = std::max<std::uint32_t>(1U, ctx_layout.compiled.block_tokens);
    const std::uint32_t max_warm_prefill =
        std::min<std::uint32_t>(max_prefill_tokens, std::min<std::uint32_t>(provisional_max_ctx, 1024U));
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

} // namespace

Qwen35InstanceState::Qwen35InstanceState(model::ModelLoadOptions opt)
    : config(std::move(opt)),
      comm_policy((config.comm_backend.empty() || config.comm_backend == "auto")
                      ? comm::CommSelectionPolicy::auto_select()
                      : comm::CommSelectionPolicy::explicit_backend(config.comm_backend)),
      ep_wire_format(to_ep_wire(config.ep_wire_format)),
      topo(model::build_topology(config.parallel)),
      dev_ctx(config.device_id) {
    config.memory.validate();
    if (config.artifact_path.empty()) {
        throw std::invalid_argument("Qwen35Instance: artifact_path is empty");
    }
    artifact::Reader reader(config.artifact_path);
    if (!is_qwen3_5_artifact(reader)) {
        throw std::invalid_argument("Qwen35Instance: artifact is not Qwen3.5");
    }
    model_cfg = parse_config(reader);
    model::validate_stage_layers(config.parallel.stage_layers, config.parallel.pp_size,
                                 model_cfg.text.num_hidden_layers);

    // Validate and resolve speculative backend symmetrically against declared capabilities.
    const std::array<common::SpeculativeCapability, 2> spec_caps{{
        {model::SpeculativeKind::Mtp, model_cfg.mtp.present, 3U, 0U},
        {model::SpeculativeKind::DFlash, model_cfg.dflash.present, 7U, 0U},
    }};
    common::resolve_speculative_config("Qwen35Instance", config.speculative, config.draft_tokens,
                                       spec_caps);

    const auto& rid          = topo.rank(config.rank);
    const bool enable_mtp    = (config.speculative == model::SpeculativeKind::Mtp);
    const bool enable_dflash = (config.speculative == model::SpeculativeKind::DFlash);

    const bool vision_active = config.enable_vision && model_cfg.vision.has_value();

    vtp_peers = common::resolve_vtp_peer_replicas(topo, config.rank);
    if (enable_dflash && rid.kv_cp.size > 1U && model_cfg.dflash.num_full_layers() > 0U) {
        throw std::invalid_argument(
            "Qwen35Instance: full-attention DFlash requires unstriped KV (CP=1)");
    }
    const bool dedicated =
        (enable_mtp || enable_dflash) && config.proposal_head == model::ProposalHeadMode::Dedicated;
    if (dedicated &&
        (!model_cfg.text.proposal_rows || !reader.directory().bindings.contains("proposal/head") ||
         (model_cfg.text.has_indexed_proposal &&
          !reader.directory().bindings.contains("proposal/token_ids")))) {
        throw std::invalid_argument("Qwen35Instance: requested dedicated proposal head is missing");
    }

    // Fail-fast if --ngram-placement or --ngram-artifact was requested on Qwen3.5 (no PLE tables).
    if (config.ngram_placement != model::NgramPlacement::Auto) {
        throw std::invalid_argument(
            "Qwen35Instance: --ngram-placement is not supported on Qwen3.5 (model has no PLE tables)");
    }
    if (!config.ngram_artifact_path.empty()) {
        throw std::invalid_argument(
            "Qwen35Instance: --ngram-artifact is not supported on Qwen3.5 (model has no n-gram tables)");
    }
    if (config.index_cache_quant.has_value()) {
        throw std::invalid_argument(
            "Qwen35Instance: --index-cache-quant is not supported on Qwen3.5 (model has no sparse indexer cache)");
    }

    // Fail-fast if --expert-cache was explicitly requested on an incompatible model/topology.
    const bool enable_eplb = common::EplbModelHost::resolve_enabled(
        config, rid, config.memory.offload_moe_requested());
    if (config.memory.offload_moe_requested()) {
        if (!model_cfg.text.is_moe) {
            throw std::invalid_argument(
                "Qwen35Instance: --expert-cache is only valid for MoE models");
        }
        if (rid.ep.size > 1U) {
            throw std::invalid_argument(
                "Qwen35Instance: --expert-cache (local MoE host offload) is incompatible with EP > 1");
        }
    }
    offload_moe = config.memory.offload_moe_requested();

    const std::uint32_t dflash_swa_cap =
        (enable_dflash && model_cfg.dflash.present && model_cfg.dflash.num_sliding_layers() > 0U)
            ? model_cfg.dflash.sliding_window
            : 0U;
    dflash_relay = common::dflash::build_dflash_pp_relay_plan(
        enable_dflash, model_cfg.dflash, model_cfg.text.hidden_size,
        model_cfg.text.num_hidden_layers, /*capture_layer_offset=*/0U, topo, config.rank,
        dflash_swa_cap);

    // Phase 0: Anchor initial Device + Host snapshot BEFORE any comm, weight, or arena allocations.
    const auto initial_snap = device_memory_snapshot(config.device_id);
    const auto node_info    = common::compute_local_node_rank_info(topo, config.rank);
    const bool is_vis_producer =
        vision_active && rid.pp.rank == 0U && rid.tp.rank == 0U && rid.pcp.rank == 0U;
    mem_planner.emplace(initial_snap, config.memory, dev_ctx.properties().memory_profile,
                        node_info.local_ranks_on_node, is_vis_producer);
    if (mem_planner->report().ceiling_clamped_by_available) {
        log::warn("qwen3_5",
                  "requested GPU memory ceiling (" +
                      std::to_string(mem_planner->report().requested_device_ceiling >> 20) +
                      " MiB) exceeds available memory at startup (" +
                      std::to_string(mem_planner->report().device_ceiling_bytes >> 20) +
                      " MiB); clamped to available capacity");
    }

    // P-03: Dynamic P+2 flight slots computed BEFORE init_comm_groups() so PpStageLink matches.
    max_flight_slots = std::max<std::uint32_t>(4U, rid.pp.size + 2U);

    const std::int32_t max_w =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(config.draft_tokens + 1U));
    const std::int32_t max_b =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(config.max_batch_size));
    max_graph_batch = max_b;
    const std::int32_t max_tok =
        std::max<std::int32_t>(static_cast<std::int32_t>(config.max_prefill_tokens),
                               max_graph_batch * max_w);

    // 1. Initialize multi-rank collectives (captured automatically in comm_and_retained_device).
    init_comm_groups();

    // 2. Load Zone 1 weights via ParallelWeightLoader.
    Qwen35LoadOptions lopts{};
    lopts.load_vision         = vision_active;
    lopts.load_audio          = vision_active && model_cfg.audio.has_value();
    lopts.load_mtp            = enable_mtp;
    lopts.load_dflash         = enable_dflash;
    lopts.load_proposal       = dedicated;
    common::EplbLoadPlan eplb_plan{
        eplb_host, common::EplbModelHost::resolve_extra_slots(config, enable_eplb),
        model_cfg.text.num_experts_per_tok};
    lopts.eplb = enable_eplb ? &eplb_plan : nullptr;
    lopts.offload_moe_experts = offload_moe;

    auto upload_exec = dev_ctx.compute_view();
    weights = load_weights(reader, model_cfg, topo, config.rank, config.device_id, upload_exec,
                           lopts);
    dev_ctx.synchronize(StreamDomain::Compute);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone1Weights,
                                     weights.device_weight_bytes());
    if (weights.host_weight_bytes() > 0U) {
        mem_planner->validate_host_alloc("offloaded MoE pinned host experts",
                                         weights.host_weight_bytes());
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone1Weights,
                                       weights.host_weight_bytes());
    }

    tok                     = weights.tokenizer;
    const auto token_domain = weights.token_domain();
    const auto& proposal    = enable_mtp ? weights.mtp_proposal : weights.dflash_proposal;
    if (weights.owns_lm_head &&
        ((dedicated && !proposal.loaded) || (enable_mtp && !weights.mtp.loaded) ||
         (enable_dflash && !weights.dflash.loaded))) {
        throw std::invalid_argument("Qwen35Instance: missing requested draft or proposal weights");
    }
    if (proposal.indexed) {
        const auto& ids = proposal.token_ids;
        if (ids.dtype != DType::I32 || ids.numel() != proposal.head.weight.n) {
            throw std::invalid_argument("Qwen35Instance: invalid proposal token mapping");
        }
        std::vector<TokenId> mapping(static_cast<std::size_t>(ids.numel()));
        copy_bytes({reinterpret_cast<std::byte*>(mapping.data()), ids.bytes(), MemoryKind::Cpu},
                   ids.const_memory_span(), upload_exec);
        for (const auto id : mapping) {
            if (!tok->is_valid_token(id)) {
                throw std::invalid_argument("Qwen35Instance: proposal ID outside tokenizer domain");
            }
        }
    }

    // 3. Build provisional L3 ContextSchema (re-compiled with actual Zone 3 size after sync).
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
                        : 131072U;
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
    const auto decode_buckets = common::select_graph_buckets(
        config, topo, static_cast<std::uint32_t>(weights.layers.size()), dev_ctx.properties(),
        kGraphPolicy);
    const auto graph_spec = common::plan_batched_graphs(
                                {config, topo, static_cast<std::uint32_t>(weights.layers.size()),
                                 weights.owns_lm_head, decode_buckets, dev_ctx.properties()},
                                kGraphPolicy)
                                .memory;

    // 4. Allocate deterministic Zone 2 fixed metadata & auxiliary buffers (fully tracked in planner).
    const std::uint32_t max_seqs =
        std::max<std::uint32_t>(config.max_batch_size * 2U, 16U);
    const std::uint32_t max_pages =
        (provisional_max_ctx + ctx_layout.compiled.block_tokens - 1U) /
            ctx_layout.compiled.block_tokens +
        2U;

    FixedAuxPoolSpec aux_spec{};
    aux_spec.schema            = ctx_layout.compiled;
    aux_spec.max_active_seqs   = max_seqs;
    aux_spec.max_logical_pages = max_pages;
    aux_spec.cp_size           = topo.rank(config.rank).kv_cp.size;
    const auto aux_plan        = plan_fixed_aux_pool(aux_spec);
    aux_dev                    = DeviceBuffer(config.device_id, std::max<std::size_t>(256, aux_plan.device_bytes));
    aux_pool                   = FixedAuxPool(aux_plan, aux_dev.span());
    initialize_fixed_aux_page_tables(aux_pool, upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, aux_dev.size());

    if (max_w > 1 && ctx_layout.local_gdn_layers > 0U) {
        ops::LinearReplayRecordSpec rspec{};
        rspec.kind            = ops::LinearReplayKind::Gdn;
        rspec.layers          = static_cast<std::int32_t>(ctx_layout.local_gdn_layers);
        rspec.record_capacity = max_b;
        rspec.width           = max_w;
        rspec.conv_channels   = static_cast<std::int32_t>(ctx_layout.local_gdn_conv_ch);
        rspec.geometry        = ops::LinearAttentionGeometry{
            static_cast<std::int32_t>(model_cfg.text.linear_key_head_dim),
            static_cast<std::int32_t>(model_cfg.text.linear_value_head_dim),
            static_cast<std::int32_t>(ctx_layout.local_gdn_key_heads),
            static_cast<std::int32_t>(ctx_layout.local_gdn_value_heads),
        };
        rspec.normalize_qk = true;
        replay_layout      = ops::plan_linear_replay_records(rspec);
        replay_backing     = DeviceBuffer(config.device_id, replay_layout.total_bytes);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, replay_backing.size());
    }

    last_tokens_dev = DeviceBuffer(config.device_id, max_seqs * sizeof(std::int32_t));
    zero_device_bytes_kernel_async(last_tokens_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, last_tokens_dev.size());

    common::CoupledVocabConfig vcfg{};
    vcfg.vocab_size   = static_cast<std::int32_t>(token_domain);
    vcfg.shard_begin  = weights.owns_lm_head ? weights.vocab_shard_begin : 0;
    vcfg.shard_rows   = weights.owns_lm_head ? weights.vocab_shard_rows : vcfg.vocab_size;
    vcfg.vtp_rank     = rid.vocab_tp.rank;
    vcfg.vtp_size     = rid.vocab_tp.size;
    vcfg.vtp_replicas = vtp_peers.distinct_dp_ranks.size();
    vcfg.hidden_size = static_cast<std::int32_t>(model_cfg.text.hidden_size);
    vcfg.max_batch   = max_graph_batch;
    vcfg.max_width   = max_w;
    vcfg.lm_head_qtype =
        weights.owns_lm_head ? weights.output_head.weight.qtype : QType::BF16;
    vcfg.lm_head_layout =
        weights.owns_lm_head ? weights.output_head.weight.layout : QuantLayout::Contiguous;
    vcfg.policy    = weights.owns_lm_head ? weights.output_head.policy
                                          : ops::ActivationPolicy::A16Only;
    vcfg.vtp_group = comm_bindings.vtp_group;
    vocab_exec     = std::make_unique<common::CoupledVocabExecutor>(vcfg);

    if (weights.owns_lm_head) {
        penalties.emplace(dev_ctx, max_seqs, vcfg.vtp_replicas, vcfg.shard_begin, vcfg.shard_rows,
                          true, vcfg.vocab_size);
        penalties->clear(upload_exec);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         common::ShardedPenaltyState::device_bytes(
                                             max_seqs, vcfg.vtp_replicas, vcfg.shard_rows));
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       penalties->pinned_bytes());
    }
    meta_layout =
        StepMetaLayout::build(max_graph_batch, max_w, vcfg.vocab_size, vcfg.shard_begin,
                              vcfg.shard_rows, vcfg.vtp_replicas > 1U ? vcfg.vtp_size : 1U);
    fixed_meta_dev = DeviceBuffer(config.device_id, meta_layout.total_bytes);
    zero_device_bytes_kernel_async(fixed_meta_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, fixed_meta_dev.size());

    const std::size_t draft_readback_bytes =
        align_up(static_cast<std::size_t>(max_graph_batch) *
                     static_cast<std::size_t>(std::max<std::int32_t>(1, max_w - 1)) *
                     sizeof(std::int32_t) +
                     64U,
                 256U);
    // Capture rows remain live across the asynchronous grammar decision, one per request.
    const auto slot_bytes = meta_layout.total_bytes +
                            static_cast<std::size_t>(max_b) * sizeof(model::SpecCaptureTarget);
    const std::size_t hidden_capture_bytes = align_up(
        static_cast<std::size_t>(max_b) * static_cast<std::size_t>(model_cfg.text.hidden_size) *
            sizeof(std::uint16_t),
        256U);
    slot_meta_pinned.reserve(max_flight_slots);
    slot_decision_pinned.reserve(max_flight_slots);
    slot_draft_readback_pinned.reserve(max_flight_slots);
    slot_hidden_capture_pinned.reserve(max_flight_slots);
    proposal_ready_events.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        slot_meta_pinned.emplace_back(slot_bytes);
        slot_decision_pinned.emplace_back(meta_layout.decision_bytes);
        slot_draft_readback_pinned.emplace_back(draft_readback_bytes);
        slot_hidden_capture_pinned.emplace_back(hidden_capture_bytes);
        proposal_ready_events.emplace_back(dev_ctx);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       slot_bytes + meta_layout.decision_bytes +
                                           draft_readback_bytes + hidden_capture_bytes);
    }

    const bool has_mtp_weights    = (enable_mtp && weights.mtp.loaded);
    const bool has_dflash_weights = (enable_dflash && weights.dflash.loaded);
    const std::size_t gscratch_bytes = Qwen35StepExecutor::required_graph_scratch_bytes(
        model_cfg, max_graph_batch, max_w, has_mtp_weights, has_dflash_weights, rid.pp.size > 1U,
        dflash_relay);
    graph_scratch_dev = DeviceBuffer(config.device_id, gscratch_bytes);
    zero_device_bytes_kernel_async(graph_scratch_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, graph_scratch_dev.size());

    const std::size_t rmeta_bytes =
        align_up(static_cast<std::size_t>(max_tok) * (8U + has_mtp_weights) * sizeof(std::int32_t) +
                     static_cast<std::size_t>(max_seqs + 2U) * 19U * sizeof(std::int32_t) + 4096U,
                 256U);
    ragged_meta_dev = DeviceBuffer(config.device_id, rmeta_bytes);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, ragged_meta_dev.size());
    slot_ragged_meta_pinned.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        slot_ragged_meta_pinned.emplace_back(rmeta_bytes);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta, rmeta_bytes);
    }

    dev_ctx.synchronize(StreamDomain::Compute);

    const auto hidden = static_cast<std::int32_t>(model_cfg.text.hidden_size);
    const auto capture_layers =
        has_dflash_weights ? static_cast<std::int32_t>(model_cfg.dflash.target_layer_ids.size())
                           : 0;
    SizingArena plan;
    const bool forward_vision = rid.pp.size > 1U && enable_mtp;
    if (vision_active && (weights.owns_embedding || forward_vision)) {
        (void)plan.alloc_tensor(DType::BF16, {hidden, max_tok}); // gathered visual features
    }
    if (has_mtp_weights) {
        ragged_mtp_previous_hidden = DeviceBuffer(
            config.device_id, static_cast<std::size_t>(hidden) * max_b * sizeof(std::uint16_t));
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         ragged_mtp_previous_hidden.size());
    }
    const std::int32_t max_prefill_relay_toks = static_cast<std::int32_t>(
        dflash_relay.max_prefill_relay_tokens(static_cast<std::size_t>(max_tok),
                                              static_cast<std::size_t>(max_graph_batch)));
    if (dflash_relay.needs_relay_buffer()) {
        (void)plan.alloc_tensor(
            DType::BF16,
            {hidden, max_prefill_relay_toks, static_cast<std::int32_t>(dflash_relay.outgoing_slots)});
        if (dflash_relay.is_swa_only) {
            (void)plan.alloc_tensor(DType::I32, {max_prefill_relay_toks}); // keep_indices
            (void)plan.alloc_tensor(DType::I32, {static_cast<std::int32_t>(max_seqs + 1U)}); // clipped cu
            (void)plan.alloc_tensor(DType::I32, {max_prefill_relay_toks}); // clipped positions
        }
    }
    (void)PrefillOutputs::allocate(plan, hidden, max_tok, weights.owns_lm_head, has_mtp_weights,
                                   capture_layers,
                                   dflash_relay.active ? max_prefill_relay_toks : max_tok);

    // 5. Optional ExpertCache (explicit or auto-sized within unified budget) + deduplicated MoE backends.
    if (model_cfg.text.is_moe) {
        if (offload_moe) {
            std::size_t ec_bytes = config.memory.expert_cache_budget;
            if (config.memory.expert_cache_auto) {
                // Conservative pending estimate for LLM workspace + backend staging before text_exec exists.
                const std::size_t est_ws = align_up(
                    plan.used_bytes() +
                        std::max<std::size_t>(common::CoupledVocabExecutor::workspace_bytes(vcfg),
                                              static_cast<std::size_t>(max_tok) *
                                                      model_cfg.text.hidden_size * 16U +
                                                  (std::size_t{64} << 20)),
                    context::kChunkBytes);
                ec_bytes = mem_planner->plan_auto_expert_cache(
                    device_memory_snapshot(config.device_id), weights.host_weight_bytes(), est_ws,
                    graph_spec, reserved_zone3);
            }
            expert_cache.emplace(weights, dev_ctx, *mem_planner, ec_bytes);
        }
        init_moe_backends(max_tok, offload_moe);
    }

    // 6. Build executors and compute exact Zone 2 workspace + GpuExecutionBackend staging requirements.
    if (!eplb_plan.layers.empty()) {
        const auto* backend = comm_bindings.moe_backend;
        eplb_host.initialize(config, topo, config.rank, dev_ctx, comm_bindings.ep_group,
                             backend ? backend->name() : config.moe_backend,
                             std::move(eplb_plan.layers), &*mem_planner,
                             eplb_host.max_routed_tokens_per_call(moe_pool));
    }
    text_exec = std::make_unique<Qwen35TextExecutor>(model_cfg, ctx_layout, weights, topo,
                                                     config.rank, comm_bindings, max_tok,
                                                     max_graph_batch, dflash_relay);
    if (has_mtp_weights) {
        mtp_exec = std::make_unique<Qwen35MtpExecutor>(
            model_cfg, ctx_layout, weights, topo, config.rank, comm_bindings, max_tok,
            max_graph_batch);
    }
    if (has_dflash_weights) {
        dflash_exec = std::make_unique<common::dflash::DFlashExecutor>(
            bind_dflash(model_cfg, ctx_layout, weights, topo, config.rank, comm_bindings));
    }
    if (weights.vision.has_value() && model_cfg.vision.has_value()) {
        vision_encoder = std::make_unique<qwen::vision::QwenVisionEncoder>(
            *model_cfg.vision, std::move(*weights.vision));
    }
    if (weights.audio.has_value() && model_cfg.audio.has_value()) {
        audio_encoder = std::make_unique<qwen::audio::WhisperAudioEncoder>(
            *model_cfg.audio, std::move(*weights.audio));
    }
    if (model_cfg.tts.has_value() && config.rank == 0U) {
        audio_synthesizer = std::make_unique<qwen::tts::MiniCpmSpeechSynthesizer>(
            reader, *model_cfg.tts, config.device_id);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone1Weights,
                                         audio_synthesizer->device_weight_bytes());
    }

    // The text trunk, draft history and sampling reuse storage above the live outputs.
    {
        auto scope = plan.scope();
        (void)plan.alloc_bytes(text_exec->workspace_bytes(max_tok, max_graph_batch));
    }
    if (mtp_exec) {
        auto scope = plan.scope();
        (void)plan.alloc_tensor(DType::BF16, {hidden, max_tok}); // paired hidden states
        (void)plan.alloc_tensor(DType::I32, {max_tok});          // token IDs
        (void)plan.alloc_tensor(DType::I32, {max_tok});          // positions
        (void)plan.alloc_tensor(DType::I32, {max_tok, 3});       // paired M-RoPE positions
        (void)plan.alloc_bytes(mtp_exec->workspace_bytes(max_tok, max_graph_batch));
    }
    if (dflash_exec) {
        auto scope = plan.scope();
        (void)plan.alloc_bytes(dflash_exec->workspace_bytes(max_tok, max_graph_batch, max_w));
    }
    if (weights.owns_lm_head) {
        auto scope = plan.scope();
        (void)plan.alloc_tensor(DType::BF16, {hidden, max_graph_batch});
        (void)plan.alloc_tensor(DType::I32, {max_graph_batch});
        (void)plan.alloc_bytes(common::CoupledVocabExecutor::workspace_bytes(vcfg));
    }
    const auto llm_ws_bytes =
        std::max(plan.peak_bytes(256U), common::ShardedPenaltyState::kChunkBytes);

    const auto max_staging =
        OutputStagingLayout::compute(max_graph_batch, max_w, true, true, kMaxTopLogprobs);
    const std::size_t output_staging_bytes_per_slot = align_up(max_staging.total_bytes + 4096U, 256U);
    const std::size_t scatter_cap_per_slot          = std::max<std::size_t>(8192U, max_pages * 4U);
    const std::size_t backend_staging_dev_bytes =
        static_cast<std::size_t>(max_flight_slots) * scatter_cap_per_slot *
        sizeof(DevicePageScatterEntry);
    const std::size_t backend_staging_host_bytes =
        static_cast<std::size_t>(max_flight_slots) *
        (output_staging_bytes_per_slot + scatter_cap_per_slot * sizeof(DevicePageScatterEntry));

    // Physics-derived Stage-0 VisionOutputPool sizing strictly inside StartupMemoryPlanner ceiling.
    std::size_t ws_bytes = llm_ws_bytes;
    if (is_vis_producer) {
        const auto mem_snap_pre = device_memory_snapshot(config.device_id);
        const std::size_t avail_for_vision = mem_planner->available_device_for_optional(
            mem_snap_pre, llm_ws_bytes + backend_staging_dev_bytes, graph_spec, reserved_zone3);

        const auto& vcfg_m = *model_cfg.vision;
        const std::size_t bytes_per_feature =
            static_cast<std::size_t>(model_cfg.text.hidden_size) * 2U;
        const std::uint64_t pm =
            static_cast<std::uint64_t>(vcfg_m.patch_size) * vcfg_m.spatial_align();
        const std::uint64_t px_per_feat = std::max<std::uint64_t>(1ULL, pm * pm);
        const std::uint64_t vit_max_pixels =
            (vcfg_m.kind == qwen::vision::VisionKind::MiniCpmV4_7)
                ? (static_cast<std::uint64_t>(model_cfg.vision_preprocessor.scale_resolution) + pm) *
                      static_cast<std::uint64_t>(model_cfg.vision_preprocessor.scale_resolution)
                : model_cfg.vision_preprocessor.image_max_pixels;
        const std::uint32_t max_vit_unit_features =
            static_cast<std::uint32_t>(std::max<std::uint64_t>(1ULL, vit_max_pixels / px_per_feat));
        std::uint32_t model_max_unit_features = max_vit_unit_features;
        if (audio_encoder != nullptr && model_cfg.audio.has_value()) {
            model_max_unit_features =
                std::max(model_max_unit_features, model_cfg.audio->max_segment_tokens());
        }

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
            const std::uint32_t vit_f = std::min(f, max_vit_unit_features);
            SizingArena sizing;
            (void)sizing.alloc_tensor(DType::BF16, {hidden, max_tok});
            (void)sizing.alloc_tensor(DType::BF16, {hidden, static_cast<int>(vit_f)});
            (void)sizing.alloc_bytes(vision_encoder->workspace_bytes(vit_f));
            std::size_t peak = sizing.peak_bytes(256U);
            if (audio_encoder != nullptr && model_cfg.audio.has_value()) {
                const std::int32_t mel_frames = std::min<std::int32_t>(
                    3000, static_cast<std::int32_t>(f) *
                              static_cast<std::int32_t>(model_cfg.audio->pool_step) * 2);
                SizingArena asizing;
                (void)asizing.alloc_tensor(DType::BF16, {hidden, max_tok});
                (void)asizing.alloc_tensor(DType::BF16, {hidden, static_cast<int>(f)});
                (void)asizing.alloc_bytes(audio_encoder->workspace_bytes(mel_frames));
                peak = std::max(peak, asizing.peak_bytes(256U));
            }
            return peak;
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

        const std::uint32_t m2 = static_cast<std::uint32_t>(vcfg_m.raw_patches_per_token());
        const auto init_stage_feats = std::clamp(vision_pool_plan.max_unit_features, 1U, 1024U);
        std::size_t vision_slot_bytes = vision_encoder->staging_bytes(init_stage_feats * m2, 1U);
        if (audio_encoder != nullptr) {
            vision_slot_bytes =
                std::max(vision_slot_bytes, audio_encoder->staging_bytes(3000));
        }
        vision_staging_ring.emplace(dev_ctx, vision_slot_bytes);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       qwen::vision::VisionStagingRing::kSlots * vision_slot_bytes);

        std::size_t multimodal_ws = vision_pool_plan.workspace_bytes;
        if (audio_encoder != nullptr) {
            SizingArena asizing;
            (void)asizing.alloc_tensor(DType::BF16, {hidden, max_tok});
            (void)asizing.alloc_tensor(DType::BF16, {hidden, 300});
            (void)asizing.alloc_bytes(audio_encoder->workspace_bytes(3000));
            multimodal_ws = std::max(multimodal_ws, asizing.peak_bytes(256U));
        }
        ws_bytes = align_up(std::max(llm_ws_bytes, multimodal_ws), 256U);
    }

    ws_dev   = DeviceBuffer(config.device_id, ws_bytes);
    // Cold ragged graphs can read padded columns before any warmup has run.
    zero_device_bytes_kernel_async(ws_dev.span(), upload_exec);
    ws_arena = WorkspaceArena(ws_dev.span());
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2Workspace, ws_dev.size());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 7. Phase 2: Exact single-anchor Zone 3 planning + multi-rank sync + ContextSchema finalization.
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

    // Finalize ContextSchema slab layout against the ACTUAL synced Zone 3 size (fixes 8 GiB hardcode).
    common::bind_device_arena(*this, synced_dev_bytes, synced_host_bytes);

    if (synced_host_bytes >= context::kChunkBytes * 2U) {
        zone3_host_arena.emplace(MemoryKind::HostPinned, config.device_id, synced_host_bytes,
                                 ArenaBackingKind::DirectMalloc);
    }

    // 8. Wire Qwen35StepExecutor + GpuExecutionBackend and snapshot post-Zone-3 state for warmup audit.
    max_active_seqs = static_cast<std::int32_t>(max_seqs);
    step_executor   = std::make_unique<Qwen35StepExecutor>(*this);

    GpuExecutionBackendConfig gcfg{};
    gcfg.max_flight_slots          = max_flight_slots;
    gcfg.output_staging_bytes      = output_staging_bytes_per_slot;
    gcfg.scatter_capacity_per_slot = scatter_cap_per_slot;
    gcfg.state_image_bytes         = ctx_layout.compiled.device_state_bytes;
    gcfg.local_replica_id          = rid.dp.rank;
    if (weights.owns_lm_head) gcfg.vtp_served_replicas = vtp_peers.distinct_dp_ranks;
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

    // 9. Populate ModelRuntimeDescriptor for L4 EngineCore / ServingRuntime.
    build_runtime_descriptor(max_seqs);
    runtime_desc.remote_snapshot_budget = snapshot_budget;
    runtime_desc.model_spec.vocab_size = token_domain;

    log::debug("model",
               "initialized qwen3_5 artifact=" + config.artifact_path +
                   " rank=" + std::to_string(config.rank) + "/" +
                   std::to_string(topo.world_size()) + " " + capacity_summary.format_capacity() +
                   " speculative=" + std::string(model::speculative_kind_name(config.speculative)) +
                   " draft_tokens=" + std::to_string(config.draft_tokens) +
                   " graph=" + (config.enable_graph ? "on" : "off") +
                   " overlap=" + (runtime_desc.enable_decode_overlap ? "on" : "off") +
                   " offload_moe=" + (offload_moe ? "on" : "off"));
}

Qwen35InstanceState::~Qwen35InstanceState() {
    graph_suite.invalidate_all();
    comm::close_collective_groups(comm_groups, *comm_stop, dev_ctx,
                                  std::chrono::steady_clock::now() + std::chrono::seconds(2));
    gpu_backend.reset();
}

void Qwen35InstanceState::init_comm_groups() {
    const auto& rid = topo.rank(config.rank);
    if (topo.world_size() <= 1U) { return; }
    if (!config.endpoint_exchange) {
        throw std::invalid_argument("Qwen35Instance: world_size > 1 requires endpoint_exchange callback");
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
            throw std::runtime_error("Qwen35Instance: no comm plugin for role " +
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

    comm_bindings.tp_group      = get_role_group("tp");
    comm_bindings.pcp_group     = get_role_group("pcp");
    comm_bindings.dcp_group     = get_role_group("dcp");
    comm_bindings.kv_cp_group   = get_role_group("kv_cp");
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
    comm_bindings.pp_prev_group = pp_prev_grp;
    comm_bindings.pp_next_group = pp_next_grp;

    if (rid.pp.size > 1U) {
        pipeline_exec_storage.emplace(dev_ctx.view(StreamDomain::Pipeline));
        comm_bindings.pipeline_exec = &*pipeline_exec_storage;
        const std::size_t pp_max_toks = std::max<std::size_t>(
            config.max_prefill_tokens,
            static_cast<std::size_t>(max_graph_batch) *
                static_cast<std::size_t>(std::max<std::uint32_t>(8U, config.draft_tokens + 1U)));
        const std::size_t mrope_bytes = (pp_max_toks + max_graph_batch) * 3U * sizeof(std::int32_t);
        const std::size_t base_slot_bytes =
            static_cast<std::size_t>(model_cfg.text.hidden_size) * pp_max_toks * 2U + mrope_bytes;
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

StageExpertCache::StageExpertCache(Qwen35Weights& weights, const DeviceContext& device,
                                   StartupMemoryPlanner& planner, std::size_t capacity_bytes) {
    for (auto& layer : weights.layers) {
        auto& mw = layer.moe;
        if (!mw.host_experts) { continue; }
        const auto prefix =
            "text/layers/" + std::to_string(layer.global_layer_idx) + "/moe/experts/";
        mw.offload_bank = ExpertBankId{static_cast<std::uint32_t>(sources_.size())};
        ExpertBankSource src{};
        src.gate_up        = mw.host_experts->gate_up;
        src.down           = mw.host_experts->down;
        src.gate_up_upload = weights.host_expert_loader.host_transfer_view(prefix + "gate_up");
        src.down_upload    = weights.host_expert_loader.host_transfer_view(prefix + "down");
        sources_.push_back(src);
    }
    ExpertCacheConfig config{};
    config.capacity_bytes = (capacity_bytes / 256U) * 256U;
    auto expert_preparer  = ops::make_expert_matrix_preparer();
    const auto reqs       = describe_expert_cache(sources_, config, expert_preparer.get());

    // Allocate one expert per bank per round in natural priority order. Entry sizes
    // already include alignment, scales and any auxiliary quantization planes.
    std::vector<ExpertKey> keys;
    std::vector<ExpertPlacement> placements;
    std::size_t cursor = 0;
    for (std::uint32_t expert = 0;; ++expert) {
        const auto before = cursor;
        for (std::uint32_t bank = 0; bank < reqs.banks.size(); ++bank) {
            const auto& layout = reqs.banks[bank];
            if (expert >= layout.count || layout.entry_bytes > config.capacity_bytes - cursor) {
                continue;
            }
            keys.push_back({ExpertBankId{bank}, expert});
            placements.push_back({keys.back(), cursor});
            cursor += layout.entry_bytes;
        }
        if (before == cursor) { break; }
    }
    if (keys.empty()) {
        throw std::invalid_argument(
            "Qwen35: ExpertCache budget cannot accommodate one local expert");
    }
    planner.validate_host_alloc("ExpertCache pinned index ring", reqs.pinned_bytes);
    cache_ = std::make_unique<ExpertCache>(sources_, reqs, device, device.transfer_view(),
                                           std::span<const ExpertPlacement>{},
                                           std::function<void(bool)>{},
                                           std::move(expert_preparer));
    cache_->replace({0U, config.capacity_bytes, 256U}, placements);
    cache_->prepare({keys, {}});
    // Published means queued on the transfer stream. Finish those writes before
    // exposing the cache to a backend that partitions routes by ready_keys().
    for (;;) {
        const auto progress = cache_->progress();
        if (progress.required_published) { break; }
        if (progress.waiting_for_uploads) {
            cache_->wait_for_progress();
        } else if (!progress.submitted_batches) {
            throw std::runtime_error("Qwen35: ExpertCache initial uploads stalled");
        }
    }
    device.synchronize(StreamDomain::Transfer);
    const auto usage  = cache_->usage();
    const auto& ready = usage.ready_experts_per_bank;
    if (std::accumulate(ready.begin(), ready.end(), std::size_t{0}) != keys.size()) {
        throw std::runtime_error("Qwen35: ExpertCache initial placement did not become ready");
    }
    planner.record_device_alloc(MemoryAllocCategory::Zone1ExpertCache,
                                config.capacity_bytes + reqs.offset_bytes + reqs.divisor_bytes);
    planner.record_host_alloc(MemoryAllocCategory::Zone1ExpertCache, reqs.pinned_bytes);
}

void Qwen35InstanceState::init_moe_backends(std::int32_t max_tok, bool offload_moe_flag) {
    const auto& rid        = topo.rank(config.rank);
    const auto ep_sharing  = compute_ep_input_sharing(topo, config.rank);
    const auto moe_tokens  = MoeTokenLayout(rid, comm_bindings).capacity(max_tok);
    const auto resolve_req = [&](const std::string& specific) -> std::string {
        if (!specific.empty() && specific != "inherit") { return specific; }
        return config.moe_backend;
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
        const auto mspec         = make_qwen35_moe_topology_spec(
            model_cfg, mw, rid, comm_bindings, moe_tokens, layer_offload, &dev_ctx,
            layer_offload ? &expert_cache->cache() : nullptr, ep_wire_format,
            config.host_offload_busy, ep_sharing.fully_replicated, regime);
        auto plugin = comm::MoeBackendRegistry::instance().resolve(
            mspec, requested == "auto" ? std::string_view{} : std::string_view{requested});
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
    if (weights.mtp.loaded) {
        comm_bindings.mtp_moe_decode_backend =
            get_or_make(weights.mtp.moe, comm::MoeRegime::Decode, dec_req);
        comm_bindings.mtp_moe_prefill_backend =
            get_or_make(weights.mtp.moe, comm::MoeRegime::Prefill, pre_req);
    }
    if (comm_bindings.moe_backend != nullptr && rid.ep.size > 1U) {
        auto* dec0 = comm_bindings.moe_backend_for_layer(0, comm::MoeRegime::Decode);
        auto* pre0 = comm_bindings.moe_backend_for_layer(0, comm::MoeRegime::Prefill);
        log::info("qwen3_5", "Qwen35 EP MoE backend selected (rank=" + std::to_string(config.rank) +
                        " ep=" + std::to_string(rid.ep.size) + " decode=" +
                        std::string(dec0 ? dec0->name() : "none") + " prefill=" +
                        std::string(pre0 ? pre0->name() : "none") + " replicated=" +
                        (ep_sharing.fully_replicated ? "1" : "0") + ")");
    }
}

} // namespace ninfer::models::qwen3_5
