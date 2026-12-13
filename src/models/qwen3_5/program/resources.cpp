#include "qwen3_5/program/internal.h"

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

constexpr std::size_t kWorkspaceAlignPadBytes = std::size_t{4} << 20; // 4 MiB deterministic alignment cushion

KvQuantMode to_qwen_kv_quant(model::KvQuantKind k) noexcept {
    switch (k) {
        case model::KvQuantKind::Bf16: return KvQuantMode::Bf16;
        case model::KvQuantKind::Int8G64: return KvQuantMode::Int8G64;
        case model::KvQuantKind::Fp8G128: return KvQuantMode::Fp8G128;
        case model::KvQuantKind::Nvfp4G16: return KvQuantMode::Nvfp4G16;
        case model::KvQuantKind::K8V4: return KvQuantMode::K8V4;
    }
    return KvQuantMode::Int8G64;
}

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

GraphCaptureMemorySpec build_graph_capture_spec(bool enable_graph, bool offload_moe,
                                                bool enable_spec, bool has_vis, bool owns_lm_head,
                                                std::uint32_t world_size,
                                                std::uint32_t local_layers,
                                                std::uint32_t max_batch_size,
                                                std::int32_t max_ragged_graph_tokens) {
    GraphCaptureMemorySpec spec{};
    spec.enabled      = enable_graph;
    spec.local_layers = std::max<std::uint32_t>(1U, local_layers);
    if (!enable_graph) { return spec; }

    const auto dec_buckets = offload_moe ? common::make_offload_graph_buckets(max_batch_size)
                                         : common::make_fine_graph_buckets(max_batch_size);
    const auto rag_buckets = common::make_ragged_token_buckets(
        static_cast<std::uint32_t>(std::max<std::int32_t>(0, max_ragged_graph_tokens)));
    const std::uint32_t n_dec   = std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(dec_buckets.size()));
    const std::uint32_t n_modes = enable_spec ? 2U : 1U;

    std::uint32_t n_vis_rag = 0U;
    if (has_vis) {
        for (const std::uint32_t r : rag_buckets) {
            if (r <= 256U) { ++n_vis_rag; }
        }
    }

    if (offload_moe) {
        spec.segmented_layer_graphs = n_dec * n_modes * spec.local_layers;
        spec.full_trunk_graphs      = static_cast<std::uint32_t>(rag_buckets.size()) + n_vis_rag;
    } else {
        spec.full_trunk_graphs =
            n_dec * n_modes + static_cast<std::uint32_t>(rag_buckets.size()) + n_vis_rag;
        if (world_size > 1U) {
            spec.zero_source_trunk_graphs = n_dec * n_modes;
        }
    }
    if (owns_lm_head) {
        // 3 head variants (FastGreedy, CandidateMasked, CandidateLogprob) + proposal/decision graphs.
        spec.lightweight_head_graphs = n_dec * n_modes * 4U;
    }
    return spec;
}

} // namespace

Qwen35InstanceState::Qwen35InstanceState(model::ModelLoadOptions opt)
    : config(std::move(opt)),
      kv_quant(to_qwen_kv_quant(config.kv_quant)),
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

    // The model contract carries resolved choices. A missing component is a load error.
    if (config.speculative == model::SpeculativeKind::Mtp && !model_cfg.mtp.present) {
        throw std::invalid_argument("Qwen35Instance: requested MTP is missing from artifact");
    }
    if (config.speculative == model::SpeculativeKind::DFlash && !model_cfg.dflash.present) {
        throw std::invalid_argument("Qwen35Instance: requested DFlash is missing from artifact");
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

    const std::uint32_t rep_stage = rid.tp.size * rid.pcp.size;
    if (enable_dflash && rid.vocab_tp.size > rep_stage) {
        throw std::invalid_argument("Qwen35Instance: cross-replica VTP is unsupported with DFlash");
    }
    const bool optimized =
        (enable_mtp || enable_dflash) && config.proposal_head == model::ProposalHeadMode::Optimized;
    if (optimized &&
        (!model_cfg.text.proposal_rows || !reader.directory().bindings.contains("proposal/head") ||
         (model_cfg.text.has_indexed_proposal &&
          !reader.directory().bindings.contains("proposal/token_ids")))) {
        throw std::invalid_argument("Qwen35Instance: requested optimized proposal head is missing");
    }

    // Fail-fast if --ple-placement was explicitly requested on Qwen3.5 (no PLE tables).
    if (config.ple_placement != model::PlePlacement::Auto) {
        throw std::invalid_argument(
            "Qwen35Instance: --ple-placement is not supported on Qwen3.5 (model has no PLE tables)");
    }

    // Fail-fast if --expert-cache was explicitly requested on an incompatible model/topology.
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
    if (offload_moe && rid.adp.size > 1U && config.enable_graph) {
        throw std::invalid_argument(
            "Qwen35Instance: ADP with host expert offload requires graph capture disabled");
    }

    // P-06 fail-fast: PP > 1 + DFlash with target_layer_ids spanning earlier stages is unsupported.
    if (enable_dflash && rid.pp.size > 1U && model_cfg.dflash.present &&
        !config.parallel.stage_layers.empty()) {
        const auto& last_stage = config.parallel.stage_layers.back();
        for (const std::uint32_t lid : model_cfg.dflash.target_layer_ids) {
            if (lid < last_stage.begin || lid >= last_stage.end) {
                throw std::invalid_argument(
                    "Qwen35Instance: DFlash target_layer_ids span multiple PP stages (layer " +
                    std::to_string(lid) + " outside last stage [" +
                    std::to_string(last_stage.begin) + "," +
                    std::to_string(last_stage.end) + ")); cross-stage DFlash is unsupported");
            }
        }
    }

    // Phase 0: Anchor initial Device + Host snapshot BEFORE any comm, weight, or arena allocations.
    const auto initial_snap = device_memory_snapshot(config.device_id);
    const auto node_info    = common::compute_local_node_rank_info(topo, config.rank);
    mem_planner.emplace(initial_snap, config.memory, node_info.local_ranks_on_node,
                        node_info.node_contains_rank0);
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
    if (rid.adp.size > 64U) {
        throw std::invalid_argument("Qwen35Instance: adp_size exceeds supported limit (64)");
    }
    const std::int32_t adp_mult = std::max<std::int32_t>(1, static_cast<std::int32_t>(rid.adp.size));
    max_graph_batch             = max_b * adp_mult;
    if (rid.adp.size > 1U && max_graph_batch > kMaxAdpStackBatch) {
        throw std::invalid_argument(
            "Qwen35Instance: max_batch_size * adp_size exceeds kMaxAdpStackBatch (" +
            std::to_string(kMaxAdpStackBatch) + ")");
    }
    max_ragged_graph_tokens =
        (config.enable_graph && !offload_moe && rid.adp.size == 1U)
            ? std::min<std::int32_t>(static_cast<std::int32_t>(config.max_prefill_tokens), 1024)
            : 0;
    const std::int32_t max_tok =
        std::max<std::int32_t>(static_cast<std::int32_t>(config.max_prefill_tokens),
                               max_graph_batch * max_w);

    // 1. Initialize multi-rank collectives (captured automatically in comm_and_retained_device).
    init_comm_groups();

    // 2. Load Zone 1 weights via ParallelWeightLoader.
    Qwen35LoadOptions lopts{};
    lopts.load_vision         = config.enable_vision && model_cfg.vision.has_value();
    lopts.load_mtp            = enable_mtp;
    lopts.load_dflash         = enable_dflash;
    lopts.load_proposal       = optimized;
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
    if (weights.owns_lm_head &&
        ((optimized && !weights.proposal.loaded) || (enable_mtp && !weights.mtp.loaded) ||
         (enable_dflash && !weights.dflash.loaded))) {
        throw std::invalid_argument("Qwen35Instance: missing requested draft or proposal weights");
    }
    if (weights.proposal.indexed) {
        const auto& ids = weights.proposal.token_ids;
        if (ids.dtype != DType::I32 || ids.numel() != weights.proposal.head.weight.n) {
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
    copts.kv_quant        = kv_quant;
    copts.block_tokens    = 64U;
    copts.gdn_state_dtype = config.gdn_state_dtype;
    copts.enable_mtp      = enable_mtp;
    copts.enable_dflash   = enable_dflash;
    ctx_layout            = build_context_layout(model_cfg, topo, config.rank, copts);

    const std::uint32_t model_max_pos =
        model_cfg.text.max_position_embeddings > 0U ? model_cfg.text.max_position_embeddings : 131072U;
    const std::uint32_t provisional_max_ctx =
        config.max_context_tokens > 0U ? config.max_context_tokens : model_max_pos;
    const std::uint32_t warm_seqs = std::max<std::uint32_t>(1U, rid.adp.size);
    const std::size_t warmup_scratch_bytes = compute_warmup_scratch_bytes(
        ctx_layout, warm_seqs, config.max_prefill_tokens, provisional_max_ctx);
    const std::size_t provisional_min_zone3 =
        common::compute_min_viable_zone3_bytes(ctx_layout.compiled, warmup_scratch_bytes);

    const bool has_vis = (config.enable_vision && model_cfg.vision.has_value());
    const GraphCaptureMemorySpec graph_spec = build_graph_capture_spec(
        config.enable_graph, offload_moe, (enable_mtp || enable_dflash), has_vis,
        weights.owns_lm_head, topo.world_size(),
        static_cast<std::uint32_t>(weights.layers.size()), config.max_batch_size,
        max_ragged_graph_tokens);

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

    const std::size_t tc_bytes =
        static_cast<std::size_t>(token_domain) * max_seqs * sizeof(std::int32_t);
    token_counts_dev = DeviceBuffer(config.device_id, tc_bytes);
    zero_device_bytes_kernel_async(token_counts_dev.span(), upload_exec);
    slot_penalty_seed_pinned.resize(max_flight_slots);
    slot_penalty_seed_dev.resize(max_flight_slots);
    row_penalties_zeroed.assign(max_seqs, true);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, token_counts_dev.size());

    common::CoupledVocabConfig vcfg{};
    vcfg.vocab_size   = static_cast<std::int32_t>(token_domain);
    vcfg.shard_begin  = weights.owns_lm_head ? weights.vocab_shard_begin : 0;
    vcfg.shard_rows   = weights.owns_lm_head ? weights.vocab_shard_rows : vcfg.vocab_size;
    vcfg.vtp_rank     = rid.vocab_tp.rank;
    vcfg.vtp_size     = rid.vocab_tp.size;
    vcfg.vtp_replicas = std::max(1U, rid.vocab_tp.size / rep_stage);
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

    const bool need_full_vocab_mask =
        !weights.owns_lm_head || (vcfg.vtp_replicas > 1U && vcfg.vtp_size > 1U);
    const auto mask_begin = need_full_vocab_mask ? 0 : vcfg.shard_begin;
    const auto mask_rows  = need_full_vocab_mask
                                ? vcfg.vocab_size
                                : std::min(vcfg.shard_rows, vcfg.vocab_size - mask_begin);
    meta_layout =
        StepMetaLayout::build(max_graph_batch, max_w, vcfg.vocab_size, mask_begin, mask_rows);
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
    slot_meta_pinned.reserve(max_flight_slots);
    slot_decision_pinned.reserve(max_flight_slots);
    slot_draft_readback_pinned.reserve(max_flight_slots);
    proposal_ready_events.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        slot_meta_pinned.emplace_back(slot_bytes);
        slot_decision_pinned.emplace_back(meta_layout.decision_bytes);
        slot_draft_readback_pinned.emplace_back(draft_readback_bytes);
        proposal_ready_events.emplace_back(dev_ctx);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       slot_bytes + meta_layout.decision_bytes +
                                           draft_readback_bytes);
    }

    const bool has_mtp_weights    = (enable_mtp && weights.mtp.loaded);
    const bool has_dflash_weights = (enable_dflash && weights.dflash.loaded);
    const std::size_t gscratch_bytes = Qwen35StepExecutor::required_graph_scratch_bytes(
        model_cfg, max_graph_batch, max_b, max_w, has_mtp_weights, has_dflash_weights,
        rid.pp.size > 1U, rid.adp.size > 1U, max_ragged_graph_tokens);
    graph_scratch_dev = DeviceBuffer(config.device_id, gscratch_bytes);
    zero_device_bytes_kernel_async(graph_scratch_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, graph_scratch_dev.size());

    ragged_graph_layout =
        RaggedGraphMetaLayout::build(std::max<std::int32_t>(1, max_ragged_graph_tokens), max_b);
    const std::size_t rmeta_bytes =
        ragged_graph_layout.total_bytes +
        align_up(static_cast<std::size_t>(max_tok) * 8U * sizeof(std::int32_t) +
                     static_cast<std::size_t>(max_seqs + 2U) * 16U * sizeof(std::int32_t) + 4096U,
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
    if (has_vis && weights.owns_embedding) {
        (void)plan.alloc_tensor(DType::BF16, {hidden, max_tok}); // gathered visual features
    }
    if (has_mtp_weights) {
        (void)plan.alloc_tensor(DType::BF16, {hidden, max_b}); // previous chunk continuation
    }
    const auto outputs = PrefillOutputs::allocate(plan, hidden, max_tok, weights.owns_lm_head,
                                                  has_mtp_weights, capture_layers);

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
                    graph_spec, provisional_min_zone3);
            }
            expert_cache.emplace(weights, dev_ctx, *mem_planner, ec_bytes);
        }
        init_moe_backends(max_tok, offload_moe);
    }

    // 6. Build executors and compute exact Zone 2 workspace + GpuExecutionBackend staging requirements.
    text_exec = std::make_unique<Qwen35TextExecutor>(model_cfg, ctx_layout, weights, topo,
                                                     config.rank, comm_bindings, max_tok,
                                                     max_graph_batch);
    if (has_mtp_weights) {
        mtp_exec = std::make_unique<Qwen35MtpExecutor>(
            model_cfg, ctx_layout, weights, topo, config.rank, comm_bindings, max_tok,
            max_graph_batch);
    }
    if (has_dflash_weights) {
        dflash_exec = std::make_unique<common::dflash::DFlashExecutor>(
            bind_dflash(model_cfg, ctx_layout, weights, rid, comm_bindings));
    }
    if (weights.vision.has_value() && model_cfg.vision.has_value()) {
        vision_encoder = std::make_unique<qwen::vision::QwenVisionEncoder>(
            *model_cfg.vision, std::move(*weights.vision));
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
        (void)plan.alloc_bytes(mtp_exec->workspace_bytes(max_tok, max_graph_batch));
    }
    if (dflash_exec) {
        auto scope = plan.scope();
        if (adp_mult > 1) {
            const auto features = outputs.captures.ne[0];
            (void)plan.alloc_tensor(DType::BF16, {features, max_tok});
            (void)plan.alloc_tensor(DType::BF16, {features, max_tok, adp_mult});
            (void)plan.alloc_tensor(DType::I32, {max_b + 1});
            (void)plan.alloc_tensor(DType::I32, {max_b});
            (void)plan.alloc_tensor(DType::I32, {max_tok});
            (void)plan.alloc_tensor(DType::I64, {max_b});
            (void)plan.alloc_tensor(DType::I64, {max_b});
        }
        (void)plan.alloc_bytes(dflash_exec->workspace_bytes(max_tok, max_graph_batch, max_w));
    }
    if (weights.owns_lm_head) {
        auto scope = plan.scope();
        if (adp_mult > 1) {
            (void)plan.alloc_tensor(DType::BF16, {hidden, max_b});
            (void)plan.alloc_tensor(DType::BF16, {hidden, max_graph_batch});
        }
        (void)plan.alloc_tensor(DType::BF16, {hidden, max_b});
        (void)plan.alloc_tensor(DType::I32, {max_b});
        (void)plan.alloc_bytes(common::CoupledVocabExecutor::workspace_bytes(vcfg));
    }
    const auto llm_ws_bytes = align_up(plan.peak_bytes() + kWorkspaceAlignPadBytes, 256U);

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
    const bool is_vis_producer =
        (weights.owns_embedding && rid.tp.rank == 0U && rid.pcp.rank == 0U &&
         vision_encoder != nullptr && config.enable_vision && model_cfg.vision.has_value());
    if (is_vis_producer) {
        const auto mem_snap_pre = device_memory_snapshot(config.device_id);
        const std::size_t avail_for_vision = mem_planner->available_device_for_optional(
            mem_snap_pre, llm_ws_bytes + backend_staging_dev_bytes, graph_spec,
            provisional_min_zone3);

        const auto& vcfg_m = *model_cfg.vision;
        const std::size_t bytes_per_feature =
            static_cast<std::size_t>(model_cfg.text.hidden_size) * 2U;
        const std::uint64_t pm =
            static_cast<std::uint64_t>(vcfg_m.patch_size) * vcfg_m.spatial_merge_size;
        const std::uint64_t px_per_feat = std::max<std::uint64_t>(1ULL, pm * pm);
        const std::uint32_t model_max_unit_features = static_cast<std::uint32_t>(
            std::max<std::uint64_t>(1ULL, model_cfg.vision_preprocessor.image_max_pixels / px_per_feat));

        vision::VisionPoolPlanInputs vpin{};
        vpin.llm_workspace_bytes     = llm_ws_bytes;
        vpin.available_output_bytes  = avail_for_vision;
        vpin.explicit_budget_bytes   = config.memory.vision_memory_budget;
        vpin.bytes_per_feature       = bytes_per_feature;
        vpin.block_features          = 64U;
        vpin.model_max_unit_features = model_max_unit_features;
        vpin.max_context_tokens      = provisional_max_ctx;
        vpin.max_prefill_tokens      = config.max_prefill_tokens;

        auto query_vis_ws = [&](std::uint32_t f) -> std::size_t {
            return vision_encoder->workspace_bytes(f) +
                   align_up(static_cast<std::size_t>(f) * bytes_per_feature, 256U);
        };
        vision_pool_plan  = vision::plan_vision_pool_capacity(vpin, query_vis_ws);
        vision_output_dev = DeviceBuffer(config.device_id, vision_pool_plan.output_bytes);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2VisionOutput,
                                         vision_output_dev.size());
        vision_output_pool.emplace(
            vision::VisionOutputPoolConfig{bytes_per_feature, vision_pool_plan.block_features,
                                           vision_pool_plan.pool_blocks},
            vision_output_dev.span());

        const std::uint32_t m2 = vcfg_m.spatial_merge_size * vcfg_m.spatial_merge_size;
        const std::uint32_t init_stage_feats =
            std::max<std::uint32_t>(1U, std::min<std::uint32_t>(vision_pool_plan.max_unit_features, 1024U));
        const std::size_t init_stage_bytes =
            vision_encoder->staging_bytes(init_stage_feats * m2, 1U);
        slot_vision_staging_pinned.reserve(max_flight_slots);
        for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
            slot_vision_staging_pinned.emplace_back(init_stage_bytes);
            mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta, init_stage_bytes);
        }

        ws_bytes = align_up(
            std::max(llm_ws_bytes, vision_pool_plan.workspace_bytes + kWorkspaceAlignPadBytes), 256U);
    }

    ws_dev   = DeviceBuffer(config.device_id, ws_bytes);
    ws_arena = WorkspaceArena(ws_dev.span());
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2Workspace, ws_dev.size());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 7. Phase 2: Exact single-anchor Zone 3 planning + multi-rank sync + ContextSchema finalization.
    Zone3PlanRequest z3_req{};
    z3_req.pending_backend_staging_device = backend_staging_dev_bytes;
    z3_req.pending_backend_staging_host   = backend_staging_host_bytes;
    z3_req.graph_spec                     = graph_spec;
    z3_req.min_zone3_device_bytes         = provisional_min_zone3;
    z3_req.requires_host_direct           = ctx_layout.compiled.has_host_direct_tracks;

    const auto pre_zone3_snap = device_memory_snapshot(config.device_id);
    const auto z3_plan        = mem_planner->plan_zone3(pre_zone3_snap, z3_req);

    std::size_t synced_dev_bytes  = z3_plan.device_bytes;
    std::size_t synced_host_bytes = z3_plan.host_bytes;
    common::sync_zone3_budgets_across_ranks(config.endpoint_exchange, topo, config.rank,
                                            synced_dev_bytes, synced_host_bytes);

    // Finalize ContextSchema slab layout against the ACTUAL synced Zone 3 size (fixes 8 GiB hardcode).
    ctx_layout.recompile_for_arena(synced_dev_bytes);
    const std::size_t final_min_zone3 =
        common::compute_min_viable_zone3_bytes(ctx_layout.compiled, warmup_scratch_bytes);
    mem_planner->finalize_zone3(synced_dev_bytes, synced_host_bytes, final_min_zone3);

    capacity_summary = common::resolve_context_capacity_and_validate(
        ctx_layout.compiled, synced_dev_bytes, synced_host_bytes, rid.kv_cp.size,
        config.max_batch_size, config.max_context_tokens, model_max_pos,
        config.memory.min_kv_tokens);
    effective_max_context_tokens = capacity_summary.effective_max_context_tokens;
    if (capacity_summary.max_context_auto_clamped) {
        log::warn("qwen3_5",
                  "auto --max-context clamped from model limit " + std::to_string(model_max_pos) +
                      " to physical Zone 3 single-sequence capacity " +
                      std::to_string(effective_max_context_tokens) + " tokens");
    }

    zone3_device_arena = ArenaBacking(MemoryKind::Device, config.device_id, synced_dev_bytes,
                                      ArenaBackingKind::DirectMalloc);
    const auto after_z3_alloc_snap = device_memory_snapshot(config.device_id);
    zero_device_bytes_kernel_async(zone3_device_arena.span(), upload_exec);
    dev_ctx.synchronize(StreamDomain::Compute);
    const auto after_z3_zero_snap = device_memory_snapshot(config.device_id);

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
    gcfg.local_cp_rank             = rid.kv_cp.rank;
    gcfg.execute_zero_source       = (topo.world_size() > 1U);

    gpu_backend = std::make_unique<GpuExecutionBackend>(
        dev_ctx, zone3_device_arena, zone3_host_arena ? &*zone3_host_arena : nullptr, aux_pool,
        ws_arena, *step_executor, gcfg);
    pd_hub = std::make_unique<comm::PdTransferHub>(config.pd_transfer);
    pd_hub->register_arenas(zone3_device_arena.span(),
                            zone3_host_arena ? zone3_host_arena->span() : MemorySpan{},
                            ctx_layout.pd_layout.logical_abi_hash);
    gpu_backend->attach_pd_port(pd_hub.get(), topo, ctx_layout.pd_layout);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2BackendStaging,
                                     backend_staging_dev_bytes);
    mem_planner->record_host_alloc(MemoryAllocCategory::Zone2BackendStaging,
                                   backend_staging_host_bytes);
    dev_ctx.synchronize(StreamDomain::Compute);
    post_zone3_snap = device_memory_snapshot(config.device_id);
    log::debug("qwen3_5",
               "zone3 alloc trace: pre_z3=" + std::to_string(pre_zone3_snap.available_bytes() >> 20) +
                   " MiB -> after_alloc=" + std::to_string(after_z3_alloc_snap.available_bytes() >> 20) +
                   " MiB (req=" + std::to_string(synced_dev_bytes >> 20) +
                   " MiB) -> after_zero=" + std::to_string(after_z3_zero_snap.available_bytes() >> 20) +
                   " MiB -> after_backend=" + std::to_string(post_zone3_snap.available_bytes() >> 20) +
                   " MiB");

    // 9. Populate ModelRuntimeDescriptor for L4 EngineCore / ServingRuntime.
    build_runtime_descriptor(max_seqs);
    runtime_desc.model_spec.vocab_size = token_domain;

    log::info("qwen3_5",
              "loaded " + config.artifact_path + " (rank=" + std::to_string(config.rank) + "/" +
                  std::to_string(topo.world_size()) + ", " + capacity_summary.format_capacity() +
                  ", vis_pool=" + std::to_string(vision_output_dev.size() >> 20) + " MiB/" +
                  std::to_string(vision_pool_plan.pool_tokens) + "tok (max_unit=" +
                  std::to_string(vision_pool_plan.max_unit_features) + "), spec=" +
                  std::to_string(static_cast<int>(config.speculative)) + " K=" +
                  std::to_string(config.draft_tokens) + ", graph=" +
                  (config.enable_graph ? "on" : "off") + ", overlap=" +
                  (runtime_desc.enable_decode_overlap ? "on" : "off") + ", offload_moe=" +
                  (offload_moe ? "on" : "off") + ")");
    log::info("qwen3_5", "memory ledger [pre-warmup]: " + mem_planner->report().format_summary());
}

Qwen35InstanceState::~Qwen35InstanceState() {
    comm_stop->store(true, std::memory_order_release);
    gpu_backend.reset();
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (auto& g : comm_groups) {
        if (g) { g->close(dl); }
    }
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
    comm_bindings.attn_tp_group = get_role_group("attn_tp");
    comm_bindings.adp_group     = get_role_group("adp");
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
        const std::size_t mrope_bytes = pp_max_toks * 3U * sizeof(std::int32_t);
        const std::size_t slot_bytes  = align_up(
            static_cast<std::size_t>(model_cfg.text.hidden_size) * pp_max_toks * 2U + mrope_bytes,
            4096U);
        if (pp_prev_grp != nullptr) {
            pp_prev_link = std::make_unique<comm::PpStageLink>(
                *pp_prev_grp, 0U, slot_bytes, max_flight_slots, &dev_ctx);
        }
        if (pp_next_grp != nullptr) {
            pp_next_link = std::make_unique<comm::PpStageLink>(
                *pp_next_grp, 1U, slot_bytes, max_flight_slots, &dev_ctx);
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
    const auto reqs       = describe_expert_cache(sources_, config);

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
    cache_ = std::make_unique<ExpertCache>(sources_, reqs, device, device.transfer_view());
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
    const auto resolve_req = [&](const std::string& specific) -> std::string {
        if (!specific.empty() && specific != "inherit") { return specific; }
        return config.moe_backend;
    };
    const std::string dec_req = resolve_req(config.moe_decode_backend);
    const std::string pre_req = resolve_req(config.moe_prefill_backend);

    struct CacheKey {
        std::array<int, 7> fmt{};
        std::string plugin_name;
        bool operator==(const CacheKey&) const = default;
    };
    std::vector<std::pair<CacheKey, comm::MoeBackend*>> cache;

    auto resolve_plugin = [&](const comm::MoeTopologySpec& mspec,
                              const std::string& requested) -> std::shared_ptr<comm::MoeBackendPlugin> {
        if (!requested.empty() && requested != "auto") {
            auto pl = comm::MoeBackendRegistry::instance().find(requested);
            if (!pl) {
                throw std::invalid_argument("Qwen35Backend: unknown moe_backend '" + requested + "'");
            }
            if (pl->priority(mspec) < 0) {
                throw std::invalid_argument("Qwen35Backend: moe_backend '" + requested +
                                            "' is incompatible with this topology/transport");
            }
            return pl;
        }
        auto pl = comm::MoeBackendRegistry::instance().select(mspec);
        if (!pl) {
            throw std::runtime_error("Qwen35Backend: no matching MoeBackend plugin");
        }
        return pl;
    };

    auto get_or_make = [&](const MoeFfnWeights& mw, comm::MoeRegime regime,
                           const std::string& requested) -> comm::MoeBackend* {
        const bool layer_offload = offload_moe_flag && mw.host_experts.has_value();
        const auto mspec         = make_qwen35_moe_topology_spec(
            model_cfg, mw, rid, comm_bindings, max_tok, layer_offload, &dev_ctx,
            layer_offload ? &expert_cache->cache() : nullptr, ep_wire_format,
            config.host_offload_busy, ep_sharing.fully_replicated, regime);
        auto plugin = resolve_plugin(mspec, requested);
        const CacheKey key{
            {
                static_cast<int>(mw.device_experts.gate_up.format),
                static_cast<int>(mw.device_experts.gate_up.layout),
                static_cast<int>(mw.device_experts.down.format),
                static_cast<int>(mw.device_experts.down.layout),
                static_cast<int>(mw.shared_gate_up.weight.qtype),
                static_cast<int>(mw.shared_down.weight.qtype),
                static_cast<int>(layer_offload),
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
        comm_bindings.mtp_moe_backend =
            get_or_make(weights.mtp.moe, comm::MoeRegime::Decode, dec_req);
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
