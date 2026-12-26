#include "glm5next/program/internal.h"
#include "glm5next/execution/ffn.h"
#include "common/graph_warmup.h"

#include "ninfer/artifact/reader.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"
#include "ninfer/media/acquire.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::glm5next {
namespace {

constexpr std::size_t kWorkspaceAlignPadBytes = std::size_t{4} << 20;

constexpr std::int32_t align_up_i32(std::int32_t n, std::uint32_t a) noexcept {
    const auto m = static_cast<std::int32_t>(a);
    return (m <= 1) ? n : (((n + m - 1) / m) * m);
}

ops::EpWireFormat to_ep_wire(std::string_view s) {
    if (s == "fp8" || s == "FP8") return ops::EpWireFormat::Fp8E4m3;
    if (s.empty() || s == "bf16" || s == "BF16") return ops::EpWireFormat::Bf16;
    throw std::invalid_argument("unknown ep_wire_format: " + std::string(s));
}

bool is_supported_kpool_quant(model::KvQuantKind kind) noexcept {
    return kind == model::KvQuantKind::Fp8G128 || kind == model::KvQuantKind::Bf16;
}

std::size_t compute_warmup_scratch_bytes(const Glm5NextContextLayout& ctx_layout,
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

common::dflash::DFlashBindings
bind_dflash(const Glm5NextConfig& config, const Glm5NextContextLayout& layout,
            const Glm5NextWeights& weights, const model::RankIdentity& rank,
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

Glm5NextInstanceState::Glm5NextInstanceState(model::ModelLoadOptions opt)
    : config(std::move(opt)),
      comm_policy((config.comm_backend.empty() || config.comm_backend == "auto")
                      ? comm::CommSelectionPolicy::auto_select()
                      : comm::CommSelectionPolicy::explicit_backend(config.comm_backend)),
      ep_wire_format(to_ep_wire(config.ep_wire_format)),
      topo(model::build_topology(config.parallel)),
      dev_ctx(config.device_id) {
    config.memory.validate();
    if (config.artifact_path.empty()) {
        throw std::invalid_argument("Glm5NextInstance: artifact_path is empty");
    }
    artifact::Reader reader(config.artifact_path);
    if (!is_glm5next_artifact(reader)) {
        throw std::invalid_argument("Glm5NextInstance: artifact is not GLM5Next");
    }
    model_cfg = parse_config(reader);

    // Validate explicit PP stage_layers against model depth BEFORE any GPU/comm allocation.
    model::validate_stage_layers(config.parallel.stage_layers, config.parallel.pp_size,
                                 model_cfg.text.num_hidden_layers());

    // Fail-fast on requested speculative/proposal capabilities missing from artifact.
    if (config.speculative == model::SpeculativeKind::Mtp && !model_cfg.mtp.present) {
        throw std::invalid_argument(
            "Glm5NextInstance: --spec mtp requested but artifact has no mtp component");
    }
    if (config.speculative == model::SpeculativeKind::DFlash && !model_cfg.dflash.present) {
        throw std::invalid_argument(
            "Glm5NextInstance: --spec dflash requested but artifact has no dflash2 component");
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
    const bool dedicated =
        (enable_mtp || enable_dflash) && config.proposal_head == model::ProposalHeadMode::Dedicated;

    if (dedicated && !model_cfg.text.has_proposal_head) {
        throw std::invalid_argument("Glm5NextInstance: --proposal-head dedicated requested but "
                                    "artifact declares no proposal/head");
    }

    if (!is_supported_kpool_quant(config.kv_quant)) {
        throw std::invalid_argument(
            "Glm5NextInstance: --kv-quant only supports fp8 or bf16 for KPool MLA latent cache, "
            "got '" +
            std::string(model::kv_quant_kind_name(config.kv_quant)) + "'");
    }
    const auto effective_index_quant =
        config.index_cache_quant.value_or(model::KvQuantKind::Fp8G128);
    if (!is_supported_kpool_quant(effective_index_quant)) {
        throw std::invalid_argument(
            "Glm5NextInstance: --index-cache-quant only supports fp8 or bf16 for KPool index "
            "cache, got '" +
            std::string(model::kv_quant_kind_name(effective_index_quant)) + "'");
    }
    if (config.linear_state_dtype != DType::FP32 && config.linear_state_dtype != DType::BF16) {
        throw std::invalid_argument(
            "Glm5NextInstance: --linear-state-dtype only supports fp32 or bf16");
    }

    if (config.ngram_placement != model::NgramPlacement::Auto) {
        throw std::invalid_argument(
            "Glm5NextInstance: --ngram-placement is unsupported on GLM5Next (no PLE/n-gram tables)");
    }
    if (!config.ngram_artifact_path.empty()) {
        throw std::invalid_argument(
            "Glm5NextInstance: --ngram-artifact is unsupported on GLM5Next (no PLE/n-gram tables)");
    }
    const bool enable_eplb = common::EplbModelHost::resolve_enabled(
        config, rid, config.memory.offload_moe_requested());
    if (config.memory.offload_moe_requested()) {
        throw std::invalid_argument(
            "Glm5NextInstance: --expert-cache (CPU MoE offload) is unsupported on GLM5Next");
    }

    const bool vision_active   = config.enable_vision && model_cfg.vision.has_value();
    const bool forward_history = vision_active && enable_mtp && rid.pp.size > 1U;

    // GLM5Next captures DFlash2 target layer `lid` directly after layer `lid` FFN (offset 0).
    const std::uint32_t dflash_swa_cap =
        (enable_dflash && model_cfg.dflash.present && model_cfg.dflash.num_sliding_layers() > 0U)
            ? model_cfg.dflash.sliding_window
            : 0U;
    dflash_relay = common::dflash::build_dflash_pp_relay_plan(
        enable_dflash, model_cfg.dflash, model_cfg.text.hidden_size,
        model_cfg.text.num_hidden_layers(), /*capture_layer_offset=*/0U, topo, config.rank,
        dflash_swa_cap);

    // Phase 0: Anchor initial Device + Host snapshot BEFORE any comm, weight, or arena allocations.
    const auto initial_snap = device_memory_snapshot(config.device_id);
    const auto node_info    = common::compute_local_node_rank_info(topo, config.rank);
    const bool is_vis_producer =
        vision_active && rid.pp.rank == 0U && rid.tp.rank == 0U && rid.pcp.rank == 0U;
    mem_planner.emplace(initial_snap, config.memory, dev_ctx.properties().memory_profile,
                        node_info.local_ranks_on_node, is_vis_producer);
    if (mem_planner->report().ceiling_clamped_by_available) {
        log::warn("glm5next",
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
    max_graph_batch = max_b;
    const std::int32_t max_tok =
        std::max<std::int32_t>(static_cast<std::int32_t>(config.max_prefill_tokens),
                               max_graph_batch * max_w);
    max_step_tokens = max_tok;

    // 1. Initialize multi-rank collectives across all orthogonal axes.
    init_comm_groups();

    // 2. Load Zone 1 weights via ParallelWeightLoader.
    Glm5NextLoadOptions lopts{};
    lopts.load_vision         = vision_active;
    lopts.load_mtp            = enable_mtp;
    lopts.load_dflash         = enable_dflash;
    lopts.load_proposal       = dedicated;
    common::EplbLoadPlan eplb_plan{
        eplb_host, common::EplbModelHost::resolve_extra_slots(config, enable_eplb),
        model_cfg.text.moe.top_k, glm5next_activation(model_cfg.text)};
    lopts.eplb = enable_eplb ? &eplb_plan : nullptr;
    lopts.offload_moe_experts = false;

    auto upload_exec = dev_ctx.compute_view();
    weights = load_weights(reader, model_cfg, topo, config.rank, config.device_id, upload_exec,
                           lopts);
    dev_ctx.synchronize(StreamDomain::Compute);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone1Weights,
                                     weights.device_weight_bytes());

    if (weights.owns_lm_head &&
        ((enable_mtp && !weights.mtp.loaded) || (enable_dflash && !weights.dflash.loaded) ||
         (dedicated &&
          ((enable_mtp && !weights.mtp.proposal.loaded) ||
           (enable_dflash && !weights.dflash_proposal.loaded))))) {
        throw std::invalid_argument(
            "Glm5NextInstance: missing requested speculative draft or proposal head weights");
    }

    if (!weights.resources.tokenizer_json.empty()) {
        tok = make_glm5next_tokenizer(weights.resources);
    }
    public_vocab_size = model_cfg.text.vocab_size;
    if (tok != nullptr && tok->vocab_size() > 0U) {
        if (tok->vocab_size() > model_cfg.text.vocab_size) {
            throw std::invalid_argument(
                "Glm5NextInstance: tokenizer vocab_size exceeds model physical vocab_size");
        }
        if (!tok->has_exact_token_domain(tok->vocab_size())) {
            throw std::invalid_argument(
                "Glm5NextInstance: tokenizer must cover a contiguous token domain");
        }
        public_vocab_size = tok->vocab_size();
    }
    for (const TokenId eos_id : model_cfg.eos_token_ids) {
        if (eos_id < 0 || static_cast<std::uint32_t>(eos_id) >= public_vocab_size) {
            throw std::invalid_argument(
                "Glm5NextInstance: EOS token ID outside public tokenizer vocabulary domain");
        }
    }

    // 3. Build provisional L3 ContextSchema (re-compiled with actual Zone 3 size after sync).
    ContextBuildOptions copts{};
    copts.model_id           = config.model_id;
    copts.kv_quant           = config.kv_quant;
    copts.index_cache_quant  = config.index_cache_quant;
    copts.block_tokens       = 64U;
    copts.linear_state_dtype = config.linear_state_dtype;
    copts.enable_mtp         = enable_mtp;
    copts.enable_dflash      = enable_dflash;
    if (config.memory.kv_cache_budget) copts.reference_arena_bytes = config.memory.kv_cache_budget;
    ctx_layout = build_context_layout(model_cfg, topo, config.rank, copts);

    model_max_pos = model_cfg.text.max_position_embeddings > 0U
                        ? model_cfg.text.max_position_embeddings
                        : 1048576U;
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
    const common::GraphCapturePolicy policy{
        .zero_source_dflash_proposal = true,
        .inline_spec_decision        = inline_spec_decision(),
    };
    const auto local_layers = static_cast<std::uint32_t>(weights.layers.size());
    auto buckets = common::select_graph_buckets(config, topo, local_layers, dev_ctx.properties(),
                                                policy);
    graph_capture_plan = common::plan_batched_graphs(
        {config, topo, local_layers, weights.owns_lm_head, buckets, dev_ctx.properties()}, policy);
    const auto& graph_spec = graph_capture_plan.memory;

    // 4. Allocate Zone 2 fixed metadata & auxiliary buffers.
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
    aux_dev = DeviceBuffer(config.device_id, std::max<std::size_t>(256U, aux_plan.device_bytes));
    aux_pool = FixedAuxPool(aux_plan, aux_dev.span());
    initialize_fixed_aux_page_tables(aux_pool, upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, aux_dev.size());

    if (max_w > 1) {
        replay_layout =
            plan_glm5next_replay_records(model_cfg.text, ctx_layout, max_w, max_graph_batch);
        replay_backing =
            DeviceBuffer(config.device_id, std::max<std::size_t>(256U, replay_layout.total_bytes));
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                         replay_backing.size());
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
    vcfg.shard_begin = weights.owns_lm_head ? weights.vocab_shard_begin : 0;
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
    step_meta = std::make_unique<Glm5NextStepMeta>(model_cfg, weights, max_tok, max_graph_batch,
                                                   max_w, config.device_id, max_flight_slots,
                                                   force_full_vocab_mask, public_vocab_size);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                     step_meta->device_bytes());
    mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                   step_meta->pinned_bytes_total());

    const bool has_mtp_weights    = (enable_mtp && weights.mtp.loaded);
    const bool has_dflash_weights = (enable_dflash && weights.dflash.loaded);
    const std::size_t gscratch_bytes = Glm5NextStepExecutor::required_graph_scratch_bytes(
        model_cfg, max_graph_batch, max_w, has_mtp_weights, has_dflash_weights, rid.pp.size > 1U,
        dflash_relay);
    graph_scratch_dev = DeviceBuffer(config.device_id, gscratch_bytes);
    zero_device_bytes_kernel_async(graph_scratch_dev.span(), upload_exec);
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                     graph_scratch_dev.size());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 5. Deduplicated MoE backends for local MoE layers (layers 0..2 are Dense -> nullptr).
    init_moe_backends(max_tok);

    // 6. Build executors & compute exact Zone 2 workspace + VisionOutputPool + backend staging.
    if (!eplb_plan.layers.empty()) {
        const auto* backend = comm_bindings.moe_backend;
        eplb_host.initialize(config, topo, config.rank, dev_ctx, comm_bindings.ep_group,
                             backend ? backend->name() : config.moe_backend,
                             std::move(eplb_plan.layers), &*mem_planner,
                             eplb_host.max_routed_tokens_per_call(moe_pool));
    }
    text_exec = std::make_unique<Glm5NextTextExecutor>(model_cfg, ctx_layout, weights, topo,
                                                       config.rank, comm_bindings, max_tok,
                                                       max_graph_batch, dflash_relay);
    if (has_mtp_weights) {
        MtpCommBindings mb{};
        mb.tp             = comm_bindings.tp_group;
        mb.pcp            = comm_bindings.pcp_group;
        mb.dcp            = comm_bindings.dcp_group;
        mb.kv_cp          = comm_bindings.kv_cp_group;
        mb.vocab_tp       = comm_bindings.vtp_group;
        mb.ep             = comm_bindings.ep_group;
        mb.etp            = comm_bindings.etp_group;
        mb.device_context = &dev_ctx;
        mb.ep_wire_format = ep_wire_format;
        const auto& req_dec =
            (config.moe_decode_backend.empty() || config.moe_decode_backend == "inherit")
                ? config.moe_backend
                : config.moe_decode_backend;
        mb.moe_decode_backend = (req_dec == "auto") ? std::string{} : req_dec;
        mtp_exec = std::make_unique<Glm5NextMtpExecutor>(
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
        const bool has_vis_b = weights.owns_embedding && vision_active;
        SizingArena sa;
        if (has_vis_b) {
            (void)sa.alloc_tensor(DType::BF16, {H, max_tok});
            (void)sa.alloc_tensor(DType::I32, {2, max_tok});
            // History can require separate features when a prompt starts with a media pad.
            (void)sa.alloc_tensor(DType::BF16, {H, max_tok});
        } else if (forward_history) {
            (void)sa.alloc_tensor(DType::BF16, {H, max_tok});
            (void)sa.alloc_tensor(DType::I32, {max_tok});
        }
        if (weights.owns_lm_head) { (void)sa.alloc_tensor(DType::BF16, {H, max_tok}); }
        if (weights.owns_lm_head && mtp_exec) {
            // GLM5Next MTP conditioning is 1*H BF16 post-final_norm.
            (void)sa.alloc_tensor(DType::BF16, {H, max_tok});
        }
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
            (void)sa.alloc_bytes(static_cast<std::size_t>(max_graph_batch) *
                                 sizeof(ops::SamplingConfig));
            (void)sa.alloc_bytes(common::CoupledVocabExecutor::workspace_bytes(vcfg));
        }
        llm_ws_bytes = std::max(sa.peak_bytes(), common::PenaltySeedStaging::kChunkBytes);
    }
    llm_ws_bytes = align_up(llm_ws_bytes + kWorkspaceAlignPadBytes, 256U);

    const auto max_staging =
        OutputStagingLayout::compute(max_graph_batch, max_w, true, true, kMaxTopLogprobs);
    const std::size_t output_staging_bytes_per_slot = align_up(max_staging.total_bytes + 4096U, 256U);
    const std::size_t scatter_cap_per_slot          = std::max<std::size_t>(8192U, max_pages * 4U);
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
        sizeof(DevicePageScatterEntry);
    const std::size_t backend_staging_host_bytes =
        static_cast<std::size_t>(max_flight_slots) *
        (output_staging_bytes_per_slot + scatter_cap_per_slot * sizeof(DevicePageScatterEntry) +
         draft_readback_per_slot + ragged_samp_per_slot);

    // Stage-0 VisionOutputPool + GlmVisionStagingRing + Glm5NextVisionRunner
    std::size_t ws_bytes     = llm_ws_bytes;
    const bool has_vis_stage = (weights.owns_embedding && vision_active) || forward_history;
    if (is_vis_producer) {
        const auto mem_snap_pre = device_memory_snapshot(config.device_id);
        const std::size_t avail_for_vision = mem_planner->available_device_for_optional(
            mem_snap_pre, llm_ws_bytes + backend_staging_dev_bytes, graph_spec, reserved_zone3);

        const auto& vcfg_m = *model_cfg.vision;
        const std::size_t bytes_per_feature =
            static_cast<std::size_t>(model_cfg.text.hidden_size) * 2U;
        const std::uint32_t model_max_unit_features =
            std::max<std::uint32_t>(1U, model_cfg.vision_processor.image.max_tokens);

        Glm5NextVisionEncoder probe_enc(vcfg_m, *weights.vision);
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
            return Glm5NextVisionRunner::workspace_bytes(
                static_cast<std::int32_t>(model_cfg.text.hidden_size), &probe_enc, f,
                static_cast<std::uint32_t>(max_tok));
        };
        vision_pool_plan = models::vision::plan_vision_pool_capacity(vpin, query_vis_ws);
        if (vision_pool_plan.output_bytes) {
            vision_output_dev = DeviceBuffer(config.device_id, vision_pool_plan.output_bytes);
        }
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2VisionOutput,
                                         vision_output_dev.size());
        vision_output_pool.emplace(
            models::vision::VisionOutputPoolConfig{bytes_per_feature,
                                                   vision_pool_plan.block_features,
                                                   vision_pool_plan.pool_blocks},
            vision_output_dev.span());

        const std::uint32_t m2      = vcfg_m.merge_size * vcfg_m.merge_size;
        const auto init_stage_feats = std::clamp(vision_pool_plan.max_unit_features, 1U, 1024U);
        const auto slot_bytes       = probe_enc.staging_bytes(init_stage_feats * m2, 1U);
        vision_staging_ring.emplace(dev_ctx, slot_bytes);
        mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                       GlmVisionStagingRing::kSlots * slot_bytes);
    }
    if (has_vis_stage) {
        const auto col_stage_bytes =
            static_cast<std::size_t>(max_tok) * 2U * sizeof(std::int32_t) + 256U;
        slot_vision_cols_pinned.reserve(max_flight_slots);
        for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
            slot_vision_cols_pinned.emplace_back(col_stage_bytes);
            mem_planner->record_host_alloc(MemoryAllocCategory::Zone2AuxAndMeta, col_stage_bytes);
        }
        vision_runner = std::make_unique<Glm5NextVisionRunner>(
            model_cfg, weights, vision_store, rid,
            vision_output_pool ? &*vision_output_pool : nullptr,
            vision_staging_ring ? &*vision_staging_ring : nullptr, comm_bindings.tp_group,
            comm_bindings.pcp_group);
        ws_bytes = align_up(std::max(llm_ws_bytes, vision_pool_plan.workspace_bytes), 256U);
    }

    if (direct_prefill) {
        constexpr auto seed_bytes = common::PenaltySeedStaging::kChunkBytes;
        pp_alternate_ws = DeviceBuffer(config.device_id, llm_ws_bytes + seed_bytes);
        pp_alternate_arena = WorkspaceArena(pp_alternate_ws.span().subspan(0, llm_ws_bytes));
        pp_seed_arena = WorkspaceArena(pp_alternate_ws.span().subspan(llm_ws_bytes, seed_bytes));
        zero_device_bytes_kernel_async(pp_alternate_ws.span(), upload_exec);
        mem_planner->record_device_alloc(MemoryAllocCategory::Zone2Workspace, pp_alternate_ws.size());
    }
    ws_dev = DeviceBuffer(config.device_id, ws_bytes);
    // Cold ragged graphs can read padded columns before any warmup has run.
    zero_device_bytes_kernel_async(ws_dev.span(), upload_exec);
    ws_arena = WorkspaceArena(ws_dev.span());
    mem_planner->record_device_alloc(MemoryAllocCategory::Zone2Workspace, ws_dev.size());
    dev_ctx.synchronize(StreamDomain::Compute);

    // 7. Phase 2: Exact single-anchor Zone 3 planning + multi-rank sync + ContextSchema finalization.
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

    // 8. Wire Glm5NextStepExecutor + GpuExecutionBackend + PdTransferHub.
    max_active_seqs = static_cast<std::int32_t>(max_seqs);
    step_executor   = std::make_unique<Glm5NextStepExecutor>(*this);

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

    // 9. Populate ModelRuntimeDescriptor for L4 EngineCore / ServingRuntime.
    build_runtime_descriptor(max_seqs);
    if (config.enable_graph) runtime_desc.model_spec.graph_buckets = std::move(buckets);
    runtime_desc.remote_snapshot_budget = snapshot_budget;

    log::debug("model",
               "initialized glm5next artifact=" + config.artifact_path +
                   " rank=" + std::to_string(config.rank) + "/" +
                   std::to_string(topo.world_size()) + " " + capacity_summary.format_capacity() +
                   " kv_quant=" + runtime_desc.kv_quant_name +
                   " index_quant=" + runtime_desc.index_cache_quant_name +
                   " speculative=" + std::string(model::speculative_kind_name(config.speculative)) +
                   " draft_tokens=" + std::to_string(config.draft_tokens) +
                   " graph=" + (config.enable_graph ? "on" : "off") +
                   " overlap=" + (runtime_desc.enable_decode_overlap ? "on" : "off"));
}

Glm5NextInstanceState::~Glm5NextInstanceState() {
    graph_suite.invalidate_all();
    comm::close_collective_groups(comm_groups, *comm_stop, dev_ctx,
                                  std::chrono::steady_clock::now() + std::chrono::seconds(2));
    gpu_backend.reset();
}

void Glm5NextInstanceState::init_comm_groups() {
    const auto& rid = topo.rank(config.rank);
    if (topo.world_size() <= 1U) { return; }
    if (!config.endpoint_exchange) {
        throw std::invalid_argument(
            "Glm5NextInstance: world_size > 1 requires endpoint_exchange callback");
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
            throw std::runtime_error("Glm5NextInstance: no comm plugin for role " +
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
        const auto local_link = [](const comm::CollectiveGroup* group) {
            return !group || group->fabric_profile() == model::GroupFabricProfile::IntraNodeHighSpeed;
        };
        // A frame owns the complete text workspace until peer send completes.
        // Relay bundles, vision scratch and remote transports retain packed slots.
        direct_prefill = !dflash_relay.active && !(config.enable_vision && model_cfg.vision) &&
                         local_link(pp_prev_grp) && local_link(pp_next_grp);
        const std::size_t pp_max_toks = std::max<std::size_t>(
            direct_prefill ? 0U : config.max_prefill_tokens,
            static_cast<std::size_t>(max_graph_batch) *
                static_cast<std::size_t>(std::max<std::uint32_t>(8U, config.draft_tokens + 1U)));
        // GLM5Next exchanges 4-stream mHC residual [4*H, M] BF16 between PP stages (no M-RoPE).
        const std::size_t base_slot_bytes =
            static_cast<std::size_t>(model_cfg.text.residual_width()) * pp_max_toks * 2U;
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

void Glm5NextInstanceState::init_moe_backends(std::int32_t max_tok) {
    const auto& rid        = topo.rank(config.rank);
    const auto ep_sharing  = model::compute_ep_input_sharing(topo, config.rank);
    const bool gather_sp   = (rid.sp.size > 1U && rid.sp.size == rid.tp.size &&
                              rid.etp.size > 1U && comm_bindings.sp_group != nullptr);
    const std::int32_t moe_cap =
        (gather_sp && rid.ep.size > 1U) ? align_up_i32(max_tok, rid.sp.size) : max_tok;

    const auto resolve_req = [&](const std::string& specific) -> std::string {
        const auto& requested =
            (specific.empty() || specific == "inherit") ? config.moe_backend : specific;
        return requested == "auto" ? std::string{} : requested;
    };
    const std::string dec_req = resolve_req(config.moe_decode_backend);
    const std::string pre_req = resolve_req(config.moe_prefill_backend);

    struct CacheKey {
        std::array<int, 14> fmt{};
        std::string plugin_name;
        bool operator==(const CacheKey&) const = default;
    };
    std::vector<std::pair<CacheKey, comm::MoeBackend*>> cache;

    auto get_or_make = [&](const MoeFfnWeights& mw, comm::MoeRegime regime,
                           const std::string& requested) -> comm::MoeBackend* {
        const auto mspec = make_glm5next_moe_topology_spec(
            model_cfg, mw, rid, comm_bindings, moe_cap, &dev_ctx, ep_wire_format,
            ep_sharing.fully_replicated, regime);
        auto plugin = comm::MoeBackendRegistry::instance().resolve(mspec, requested);
        const CacheKey key{
            {
                static_cast<int>(mw.device_experts.gate_up.format),
                static_cast<int>(mw.device_experts.gate_up.layout),
                static_cast<int>(mw.device_experts.down.format),
                static_cast<int>(mw.device_experts.down.layout),
                static_cast<int>(mw.shared.gate_up.weight.qtype),
                static_cast<int>(mw.shared.gate_up.weight.layout),
                static_cast<int>(mw.shared.down.weight.qtype),
                static_cast<int>(mw.shared.down.weight.layout),
                static_cast<int>(mw.gate_up_policy),
                static_cast<int>(mw.down_policy),
                static_cast<int>(mw.shared.gate_up.policy),
                static_cast<int>(mw.shared.down.policy),
                static_cast<int>(regime),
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

    comm_bindings.layer_moe_backends.assign(weights.layers.size(), nullptr);
    comm_bindings.layer_moe_decode_backends.assign(weights.layers.size(), nullptr);
    comm_bindings.layer_moe_prefill_backends.assign(weights.layers.size(), nullptr);
    std::size_t first_moe_idx = weights.layers.size();
    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        if (weights.layers[i].ffn_kind != FfnKind::Moe) { continue; }
        auto* dec_b = get_or_make(weights.layers[i].moe, comm::MoeRegime::Decode, dec_req);
        auto* pre_b = get_or_make(weights.layers[i].moe, comm::MoeRegime::Prefill, pre_req);
        comm_bindings.layer_moe_decode_backends[i]  = dec_b;
        comm_bindings.layer_moe_prefill_backends[i] = pre_b;
        comm_bindings.layer_moe_backends[i]         = dec_b;
        if (first_moe_idx == weights.layers.size()) { first_moe_idx = i; }
    }
    if (first_moe_idx < weights.layers.size()) {
        comm_bindings.moe_backend = comm_bindings.layer_moe_backends[first_moe_idx];
        if (comm_bindings.moe_backend != nullptr && rid.ep.size > 1U) {
            auto* dec0 =
                comm_bindings.moe_backend_for_layer(first_moe_idx, comm::MoeRegime::Decode);
            auto* pre0 =
                comm_bindings.moe_backend_for_layer(first_moe_idx, comm::MoeRegime::Prefill);
            log::info("glm5next",
                      "GLM5Next EP MoE backend selected (rank=" + std::to_string(config.rank) +
                          " ep=" + std::to_string(rid.ep.size) +
                          " decode=" + std::string(dec0 ? dec0->name() : "none") +
                          " prefill=" + std::string(pre0 ? pre0->name() : "none") +
                          " replicated=" + (ep_sharing.fully_replicated ? "1" : "0") + ")");
        }
    }
}

} // namespace ninfer::models::glm5next
