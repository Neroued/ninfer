#include "qwen3_5/program/internal.h"

#include "ninfer/artifact/reader.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::models::qwen3_5 {

namespace {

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
    if (config.artifact_path.empty()) {
        throw std::invalid_argument("Qwen35Instance: artifact_path is empty");
    }
    artifact::Reader reader(config.artifact_path);
    if (!is_qwen3_5_artifact(reader)) {
        throw std::invalid_argument("Qwen35Instance: artifact is not Qwen3.5");
    }
    model_cfg = parse_config(reader);

    // Normalize speculative config against artifact capabilities
    if (config.speculative == model::SpeculativeKind::Mtp && !model_cfg.mtp.present) {
        log::warn("qwen3_5", "MTP requested but absent in artifact; falling back to None");
        config.speculative  = model::SpeculativeKind::None;
        config.draft_tokens = 0;
    }
    if (config.speculative == model::SpeculativeKind::DFlash && !model_cfg.dflash.present) {
        log::warn("qwen3_5", "DFlash requested but absent in artifact; falling back to None");
        config.speculative  = model::SpeculativeKind::None;
        config.draft_tokens = 0;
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
    offload_moe = (model_cfg.text.is_moe && config.expert_cache_bytes > 0U && rid.ep.size == 1U);

    // P-06 fail-fast: PP > 1 + DFlash with target_layer_ids spanning earlier stages is unsupported
    // because PpStageLink relays only the residual tensor across stages.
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

    // P-03: Dynamic P+2 flight slots computed BEFORE init_comm_groups() so PpStageLink matches!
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

    // 1. Initialize multi-rank collectives (if world_size > 1)
    init_comm_groups();

    // 2. Load weights via ParallelWeightLoader
    Qwen35LoadOptions lopts{};
    lopts.load_vision         = config.enable_vision && model_cfg.vision.has_value();
    lopts.load_mtp            = enable_mtp;
    lopts.load_dflash         = enable_dflash;
    lopts.load_proposal       = (enable_mtp || enable_dflash) && config.use_indexed_proposal &&
                                model_cfg.text.has_indexed_proposal;
    lopts.offload_moe_experts = offload_moe;

    auto upload_exec = dev_ctx.compute_view();
    weights = load_weights(reader, model_cfg, topo, config.rank, config.device_id, upload_exec,
                           lopts);
    dev_ctx.synchronize(StreamDomain::Compute);

    tok = std::make_shared<text::Tokenizer>(
        text::TokenizerResources{weights.resources.tokenizer_json,
                                 weights.resources.tokenizer_config_json});

    // 3. Build L3 ContextSchema
    ContextBuildOptions copts{};
    copts.model_id        = config.model_id;
    copts.kv_quant        = kv_quant;
    copts.block_tokens    = 64U;
    copts.gdn_state_dtype = config.gdn_state_dtype;
    copts.enable_mtp      = enable_mtp;
    copts.enable_dflash   = enable_dflash;
    ctx_layout            = build_context_layout(model_cfg, topo, config.rank, copts);

    // 4. Optional ExpertCache + deduplicated MoE backends
    if (model_cfg.text.is_moe) {
        if (offload_moe) { init_expert_cache(); }
        init_moe_backends(max_tok, offload_moe);
    }

    // 5. Build executors
    text_exec = std::make_unique<Qwen35TextExecutor>(model_cfg, ctx_layout, weights, topo,
                                                     config.rank, comm_bindings, max_tok,
                                                     max_graph_batch);
    if (enable_mtp && weights.mtp.loaded) {
        mtp_exec = std::make_unique<Qwen35MtpExecutor>(
            model_cfg, ctx_layout, weights, topo, config.rank, comm_bindings, max_tok,
            max_graph_batch);
    }
    if (enable_dflash && weights.dflash.loaded) {
        dflash_exec = std::make_unique<Qwen35DFlashExecutor>(
            model_cfg, ctx_layout, weights, topo, config.rank, comm_bindings, max_tok,
            max_graph_batch);
    }
    if (weights.vision.has_value() && model_cfg.vision.has_value()) {
        vision_encoder = std::make_unique<qwen::vision::QwenVisionEncoder>(
            *model_cfg.vision, std::move(*weights.vision));
    }

    common::CoupledVocabConfig vcfg{};
    vcfg.vocab_size  = static_cast<std::int32_t>(model_cfg.text.vocab_size);
    vcfg.shard_begin = weights.vocab_shard_begin;
    vcfg.shard_rows  = weights.owns_lm_head ? weights.vocab_shard_rows
                                            : static_cast<std::int32_t>(model_cfg.text.vocab_size);
    const std::uint32_t rep_stage = std::max(1U, rid.tp.size * rid.pcp.size);
    vcfg.vtp_rank                 = rid.vocab_tp.rank;
    vcfg.vtp_size                 = rid.vocab_tp.size;
    vcfg.vtp_replicas =
        (rid.vocab_tp.size > rep_stage) ? (rid.vocab_tp.size / rep_stage) : 1U;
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

    // 6. Allocate Zone 2 (FixedAuxPool + Graph I/O + ReplaySSM + Stage-0 VisionOutputPool + WorkspaceArena)
    const std::uint32_t max_seqs =
        std::max<std::uint32_t>(config.max_batch_size * 2U, 16U);
    const std::uint32_t max_pages =
        (config.max_context_tokens + ctx_layout.compiled.block_tokens - 1U) /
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
    }

    last_tokens_dev = DeviceBuffer(config.device_id, max_seqs * sizeof(std::int32_t));
    zero_device_bytes_kernel_async(last_tokens_dev.span(), upload_exec);

    const std::size_t tc_bytes =
        static_cast<std::size_t>(model_cfg.text.vocab_size) * max_seqs * sizeof(std::int32_t);
    token_counts_dev = DeviceBuffer(config.device_id, tc_bytes);
    zero_device_bytes_kernel_async(token_counts_dev.span(), upload_exec);
    row_penalties_zeroed.assign(max_seqs, true);

    // P0-2: Under cross_rep (DP>1 && VTP>1), AllToAll(logits) delivers all G vocab shards of
    // this replica's batch to this rank, so local grammar masks MUST cover the full vocabulary!
    const bool need_full_vocab_mask =
        !weights.owns_lm_head || (vcfg.vtp_replicas > 1U && vcfg.vtp_size > 1U);
    const std::int32_t eff_shard_begin = need_full_vocab_mask ? 0 : weights.vocab_shard_begin;
    const std::int32_t eff_shard_rows =
        need_full_vocab_mask ? static_cast<std::int32_t>(model_cfg.text.vocab_size)
                             : weights.vocab_shard_rows;
    meta_layout = StepMetaLayout::build(max_graph_batch, max_w,
                                        static_cast<std::int32_t>(model_cfg.text.vocab_size),
                                        eff_shard_begin, eff_shard_rows);
    fixed_meta_dev = DeviceBuffer(config.device_id, meta_layout.total_bytes);
    zero_device_bytes_kernel_async(fixed_meta_dev.span(), upload_exec);

    const std::size_t draft_readback_bytes =
        align_up(static_cast<std::size_t>(max_graph_batch) *
                     static_cast<std::size_t>(std::max<std::int32_t>(1, max_w - 1)) *
                     sizeof(std::int32_t) +
                     64U,
                 256U);
    slot_meta_pinned.reserve(max_flight_slots);
    slot_decision_pinned.reserve(max_flight_slots);
    slot_draft_readback_pinned.reserve(max_flight_slots);
    proposal_ready_events.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        slot_meta_pinned.emplace_back(meta_layout.total_bytes);
        slot_decision_pinned.emplace_back(meta_layout.decision_bytes);
        slot_draft_readback_pinned.emplace_back(draft_readback_bytes);
        proposal_ready_events.emplace_back(dev_ctx);
    }

    const std::size_t gscratch_bytes = Qwen35StepExecutor::required_graph_scratch_bytes(
        model_cfg, max_graph_batch, max_b, max_w, mtp_exec != nullptr, dflash_exec != nullptr,
        rid.pp.size > 1U, rid.adp.size > 1U, max_ragged_graph_tokens);
    graph_scratch_dev = DeviceBuffer(config.device_id, gscratch_bytes);
    zero_device_bytes_kernel_async(graph_scratch_dev.span(), upload_exec);

    // Covers fixed RaggedBodyGraph meta prefix + dynamic ragged/vision/MTP/sampling metadata.
    ragged_graph_layout =
        RaggedGraphMetaLayout::build(std::max<std::int32_t>(1, max_ragged_graph_tokens), max_b);
    const std::size_t rmeta_bytes =
        ragged_graph_layout.total_bytes +
        align_up(static_cast<std::size_t>(max_tok) * 8U * sizeof(std::int32_t) +
                     static_cast<std::size_t>(max_seqs + 2U) * 16U * sizeof(std::int32_t) + 4096U,
                 256U);
    ragged_meta_dev = DeviceBuffer(config.device_id, rmeta_bytes);
    slot_ragged_meta_pinned.reserve(max_flight_slots);
    for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
        slot_ragged_meta_pinned.emplace_back(rmeta_bytes);
    }

    dev_ctx.synchronize(StreamDomain::Compute);

    // Pure LLM Zone 2 workspace requirement (shared with Stage-0 ViT activations).
    std::size_t llm_ws_bytes = text_exec->workspace_bytes(max_tok, max_graph_batch);
    if (mtp_exec) {
        llm_ws_bytes = std::max(llm_ws_bytes, mtp_exec->workspace_bytes(max_tok, max_graph_batch));
    }
    if (dflash_exec) {
        llm_ws_bytes =
            std::max(llm_ws_bytes, dflash_exec->workspace_bytes(max_tok, max_graph_batch));
    }
    llm_ws_bytes = std::max(llm_ws_bytes, common::CoupledVocabExecutor::workspace_bytes(vcfg));
    llm_ws_bytes = align_up(llm_ws_bytes + (std::size_t{16} << 20), 256U);

    // Explicit driver reserve for startup graph pre-capture (shared heavy body + light heads + ragged buckets).
    std::size_t graph_driver_reserve_bytes = 0U;
    if (config.enable_graph) {
        const auto dec_buckets = offload_moe
                                     ? common::make_offload_graph_buckets(config.max_batch_size)
                                     : common::make_fine_graph_buckets(config.max_batch_size);
        const auto rag_buckets = common::make_ragged_token_buckets(
            static_cast<std::uint32_t>(std::max<std::int32_t>(0, max_ragged_graph_tokens)));
        const std::size_t n_buckets        = std::max<std::size_t>(1U, dec_buckets.size());
        const std::size_t heavy_per_bucket = (enable_mtp || enable_dflash) ? 2U : 1U;
        if (offload_moe) {
            const std::size_t seg_graphs =
                n_buckets * heavy_per_bucket * std::max<std::size_t>(1U, weights.layers.size());
            // ~512 KiB per per-layer offload pre-MoE graph + ~2 MiB per bucket for heads/decisions.
            graph_driver_reserve_bytes =
                seg_graphs * (std::size_t{512} << 10) + n_buckets * (std::size_t{2} << 20);
        } else {
            const std::size_t heavy_graphs = n_buckets * heavy_per_bucket + rag_buckets.size();
            // ~6 MiB per heavy trunk graph + ~2 MiB per bucket for lightweight head/proposal/decision graphs.
            graph_driver_reserve_bytes =
                heavy_graphs * (std::size_t{6} << 20) + n_buckets * (std::size_t{2} << 20);
        }
    }

    const auto& props = dev_ctx.properties();
    const std::size_t discrete_safety =
        (props.total_global_mem >= (std::size_t{20} << 30)) ? (std::size_t{1536} << 20)
                                                            : (std::size_t{512} << 20);
    const std::size_t safety_margin_bytes =
        props.shared_physical_memory ? (std::size_t{2} << 30) : discrete_safety;
    const std::size_t shared_os_cpu_reserve = std::size_t{10} << 30; // Keep 10 GiB headroom on Spark!

    const std::size_t main_page_bytes =
        ctx_layout.compiled.paged_tracks[ctx_layout.main_kv_track_id].record_bytes;
    const std::size_t est_states = std::min<std::size_t>(static_cast<std::size_t>(max_b), 8U) + 2U;
    const std::size_t state_slab_bytes =
        align_up(ctx_layout.compiled.device_state_bytes * est_states, context::kChunkBytes);

    // Physics-derived Stage-0 VisionOutputPool sizing (only on Stage-0 producer when vision is enabled).
    std::size_t ws_bytes = llm_ws_bytes;
    const bool is_vis_producer =
        (weights.owns_embedding && rid.tp.rank == 0U && rid.pcp.rank == 0U &&
         vision_encoder != nullptr && config.enable_vision && model_cfg.vision.has_value());
    if (is_vis_producer) {
        const auto mem_snap_pre = device_memory_snapshot(config.device_id);
        const std::size_t min_reserved =
            llm_ws_bytes + safety_margin_bytes + graph_driver_reserve_bytes +
            (props.shared_physical_memory ? shared_os_cpu_reserve : 0U) + state_slab_bytes +
            context::kChunkBytes * 4U;
        const std::size_t avail_for_vision =
            mem_snap_pre.available_bytes() > min_reserved
                ? (mem_snap_pre.available_bytes() - min_reserved)
                : 0U;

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
        vpin.explicit_budget_bytes   = config.vision_memory_budget_bytes;
        vpin.bytes_per_feature       = bytes_per_feature;
        vpin.block_features          = 64U;
        vpin.model_max_unit_features = model_max_unit_features;
        vpin.max_context_tokens      = config.max_context_tokens;
        vpin.max_prefill_tokens      = config.max_prefill_tokens;

        auto query_vis_ws = [&](std::uint32_t f) -> std::size_t {
            return vision_encoder->workspace_bytes(f) +
                   align_up(static_cast<std::size_t>(f) * bytes_per_feature, 256U);
        };
        vision_pool_plan  = vision::plan_vision_pool_capacity(vpin, query_vis_ws);
        vision_output_dev = DeviceBuffer(config.device_id, vision_pool_plan.output_bytes);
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
        }

        ws_bytes = align_up(
            std::max(llm_ws_bytes, vision_pool_plan.workspace_bytes + (std::size_t{4} << 20)), 256U);
    }

    ws_dev   = DeviceBuffer(config.device_id, ws_bytes);
    ws_arena = WorkspaceArena(ws_dev.span());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 7. Zone 3 deterministic memory budget (honors DGX Spark shared_physical_memory!)
    const auto mem_snap = device_memory_snapshot(config.device_id);
    MemoryBudgetInputs mbi{};
    mbi.zone1_weight_bytes         = weights.device_weight_bytes();
    mbi.zone2_workspace_bytes      = ws_dev.size();
    mbi.zone2_fixed_aux_bytes      = aux_dev.size();
    mbi.zone2_vision_output_bytes  = vision_output_dev.size();
    mbi.total_usable_bytes         = mem_snap.available_bytes() + mbi.zone1_weight_bytes +
                                     mbi.zone2_workspace_bytes + mbi.zone2_fixed_aux_bytes +
                                     mbi.zone2_vision_output_bytes;
    mbi.safety_margin_bytes        = safety_margin_bytes;
    mbi.graph_driver_reserve_bytes = graph_driver_reserve_bytes;
    mbi.shared_physical_memory     = props.shared_physical_memory;
    mbi.shared_os_cpu_reserve      = shared_os_cpu_reserve;

    if (config.kv_capacity_tokens > 0U) {
        const std::size_t req_blocks =
            (config.kv_capacity_tokens + ctx_layout.compiled.block_tokens - 1U) /
            ctx_layout.compiled.block_tokens;
        const std::size_t per_blk_total =
            main_page_bytes +
            (ctx_layout.mtp_kv_track_id != UINT32_MAX
                 ? ctx_layout.compiled.paged_tracks[ctx_layout.mtp_kv_track_id].record_bytes
                 : 0U) +
            (ctx_layout.dflash_full_kv_track_id != UINT32_MAX
                 ? ctx_layout.compiled.paged_tracks[ctx_layout.dflash_full_kv_track_id]
                       .record_bytes
                 : 0U);
        const std::size_t needed =
            align_up(req_blocks * per_blk_total + state_slab_bytes + (std::size_t{16} << 20),
                     context::kChunkBytes);
        mbi.max_zone3_device_bytes = needed;
    } else if (config.max_zone3_device_bytes > 0U) {
        mbi.max_zone3_device_bytes = config.max_zone3_device_bytes;
    }
    mem_budget = plan_three_zone_memory(mbi);
    if (topo.world_size() > 1U && static_cast<bool>(config.endpoint_exchange)) {
        std::vector<std::byte> my_b(sizeof(std::uint64_t));
        const std::uint64_t z3_u64 = static_cast<std::uint64_t>(mem_budget.zone3_device_bytes);
        std::memcpy(my_b.data(), &z3_u64, sizeof(z3_u64));
        constexpr model::GroupId kZone3SyncGroupId = 0xFFFFFFFEU;
        auto all_b = config.endpoint_exchange(
            kZone3SyncGroupId, topo.world_size(), config.rank, my_b, 120000);
        std::uint64_t min_z3 = z3_u64;
        for (const auto& b : all_b) {
            if (b.size() >= sizeof(std::uint64_t)) {
                std::uint64_t v = 0;
                std::memcpy(&v, b.data(), sizeof(v));
                min_z3 = std::min(min_z3, v);
            }
        }
        mem_budget.zone3_device_bytes = static_cast<std::size_t>(min_z3);
    }
    if (mem_budget.zone3_device_bytes < context::kChunkBytes * 4U) {
        throw std::runtime_error("Qwen35Instance: insufficient GPU memory for Zone 3 KV arena");
    }
    zone3_device_arena = ArenaBacking(MemoryKind::Device, config.device_id,
                                      mem_budget.zone3_device_bytes,
                                      ArenaBackingKind::DirectMalloc);
    zero_device_bytes_kernel_async(zone3_device_arena.span(), upload_exec);
    dev_ctx.synchronize(StreamDomain::Compute);

    // Optional Zone 3 HostPinned arena (default 0; strictly forced 0 on unified memory).
    std::size_t eff_host_arena_bytes = 0U;
    if (config.host_arena_bytes > 0U) {
        if (props.shared_physical_memory) {
            log::warn("qwen3_5",
                      "host_arena_bytes requested on unified-memory device "
                      "(shared_physical_memory=true); forcing host_arena_bytes=0");
        } else {
            eff_host_arena_bytes =
                (config.host_arena_bytes / context::kChunkBytes) * context::kChunkBytes;
            if (eff_host_arena_bytes < context::kChunkBytes * 2U) {
                eff_host_arena_bytes = 0U;
            }
        }
    }
    if (topo.world_size() > 1U && static_cast<bool>(config.endpoint_exchange)) {
        std::vector<std::byte> my_hb(sizeof(std::uint64_t));
        const std::uint64_t h_u64 = static_cast<std::uint64_t>(eff_host_arena_bytes);
        std::memcpy(my_hb.data(), &h_u64, sizeof(h_u64));
        constexpr model::GroupId kZone3HostSyncGroupId = 0xFFFFFFFDU;
        auto all_hb = config.endpoint_exchange(
            kZone3HostSyncGroupId, topo.world_size(), config.rank, my_hb, 120000);
        std::uint64_t min_h = h_u64;
        for (const auto& b : all_hb) {
            if (b.size() >= sizeof(std::uint64_t)) {
                std::uint64_t v = 0;
                std::memcpy(&v, b.data(), sizeof(v));
                min_h = std::min(min_h, v);
            }
        }
        eff_host_arena_bytes = static_cast<std::size_t>(min_h);
    }
    if (eff_host_arena_bytes >= context::kChunkBytes * 2U) {
        zone3_host_arena.emplace(MemoryKind::HostPinned, config.device_id, eff_host_arena_bytes,
                                 ArenaBackingKind::DirectMalloc);
    }

    const std::size_t per_blk_all =
        main_page_bytes +
        (ctx_layout.mtp_kv_track_id != UINT32_MAX
             ? ctx_layout.compiled.paged_tracks[ctx_layout.mtp_kv_track_id].record_bytes
             : 0U) +
        (ctx_layout.dflash_full_kv_track_id != UINT32_MAX
             ? ctx_layout.compiled.paged_tracks[ctx_layout.dflash_full_kv_track_id].record_bytes
             : 0U);
    const std::size_t usable_kv_bytes =
        mem_budget.zone3_device_bytes > state_slab_bytes
            ? (mem_budget.zone3_device_bytes - state_slab_bytes)
            : 0U;
    const std::size_t approx_blocks =
        per_blk_all > 0U ? (usable_kv_bytes / per_blk_all) : 0U;
    actual_kv_capacity_tokens =
        static_cast<std::uint32_t>(approx_blocks * ctx_layout.compiled.block_tokens);

    // 8. Wire Qwen35StepExecutor + GpuExecutionBackend
    max_active_seqs = static_cast<std::int32_t>(max_seqs);
    step_executor   = std::make_unique<Qwen35StepExecutor>(*this);

    const auto max_staging =
        OutputStagingLayout::compute(max_graph_batch, max_w, true, true, kMaxTopLogprobs);
    GpuExecutionBackendConfig gcfg{};
    gcfg.max_flight_slots          = max_flight_slots;
    gcfg.output_staging_bytes      = align_up(max_staging.total_bytes + 4096U, 256U);
    gcfg.scatter_capacity_per_slot = std::max<std::size_t>(8192U, max_pages * 4U);
    gcfg.state_image_bytes         = ctx_layout.compiled.device_state_bytes;
    gcfg.local_replica_id          = rid.dp.rank;
    gcfg.local_cp_rank             = rid.kv_cp.rank;
    gcfg.execute_zero_source       = (topo.world_size() > 1U);

    gpu_backend = std::make_unique<GpuExecutionBackend>(
        dev_ctx, zone3_device_arena, zone3_host_arena ? &*zone3_host_arena : nullptr, aux_pool,
        ws_arena, *step_executor, gcfg);

    // 9. Populate EngineConfig for L4 EngineCore / ServingRuntime
    build_runtime_descriptor(max_seqs);

    log::info("qwen3_5",
              "loaded " + config.artifact_path + " (rank=" + std::to_string(config.rank) + "/" +
                  std::to_string(topo.world_size()) + ", weights=" +
                  std::to_string(weights.device_weight_bytes() >> 20) + " MiB, ws=" +
                  std::to_string(ws_bytes >> 20) + " MiB, vis_pool=" +
                  std::to_string(vision_output_dev.size() >> 20) + " MiB/" +
                  std::to_string(vision_pool_plan.pool_tokens) + "tok (max_unit=" +
                  std::to_string(vision_pool_plan.max_unit_features) + "), zone3=" +
                  std::to_string(mem_budget.zone3_device_bytes >> 20) + " MiB, host_zone3=" +
                  std::to_string((zone3_host_arena ? zone3_host_arena->size() : 0U) >> 20) +
                  " MiB, kv_cap~=" +
                  std::to_string(actual_kv_capacity_tokens) + " tok, spec=" +
                  std::to_string(static_cast<int>(config.speculative)) + " K=" +
                  std::to_string(config.draft_tokens) + ", graph=" +
                  (config.enable_graph ? "on" : "off") + ", overlap=" +
                  (runtime_desc.enable_decode_overlap ? "on" : "off") + ", offload_moe=" +
                  (offload_moe ? "on" : "off") + ")");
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

void Qwen35InstanceState::init_expert_cache() {
    offload_sources.clear();
    auto add_bank = [&](const std::string& prefix, const MoeFfnWeights& mw) {
        if (!mw.host_experts.has_value()) { return; }
        ExpertBankSource src{};
        src.gate_up        = mw.host_experts->gate_up;
        src.down           = mw.host_experts->down;
        src.gate_up_upload =
            weights.host_expert_loader.host_transfer_view(prefix + "moe/experts/gate_up");
        src.down_upload =
            weights.host_expert_loader.host_transfer_view(prefix + "moe/experts/down");
        offload_sources.push_back(src);
    };
    for (const auto& lw : weights.layers) {
        add_bank("text/layers/" + std::to_string(lw.global_layer_idx) + "/", lw.moe);
    }
    if (weights.mtp.loaded) { add_bank("mtp/layers/0/", weights.mtp.moe); }
    ExpertCacheConfig ecfg{};
    ecfg.capacity_bytes = config.expert_cache_bytes;
    const auto reqs     = describe_expert_cache(offload_sources, ecfg);
    expert_cache        = std::make_unique<ExpertCache>(offload_sources, reqs, dev_ctx,
                                                        dev_ctx.transfer_view());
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
        std::array<int, 6> fmt{};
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
        const auto mspec = make_qwen35_moe_topology_spec(
            model_cfg, mw, rid, comm_bindings, max_tok, offload_moe_flag, &dev_ctx,
            expert_cache.get(), ep_wire_format, config.host_offload_busy,
            ep_sharing.fully_replicated, regime);
        auto plugin = resolve_plugin(mspec, requested);
        const CacheKey key{
            {
                static_cast<int>(mw.device_experts.gate_up.format),
                static_cast<int>(mw.device_experts.gate_up.layout),
                static_cast<int>(mw.device_experts.down.format),
                static_cast<int>(mw.device_experts.down.layout),
                static_cast<int>(mw.shared_gate_up.weight.qtype),
                static_cast<int>(mw.shared_down.weight.qtype),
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
