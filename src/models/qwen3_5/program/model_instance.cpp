#include "qwen3_5/program/internal.h"
#include "common/sampling_defaults.h"
#include "ninfer/core/log.h"
#include "qwen3_5/program/register.h"

#include "ninfer/artifact/reader.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <thread>
#include <memory>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {

void Qwen35InstanceState::build_runtime_descriptor(std::uint32_t max_seqs) {
    const auto& rid = topo.rank(config.rank);

    runtime_desc                 = model::ModelRuntimeDescriptor{};
    runtime_desc.architecture    = "qwen3_5";
    runtime_desc.frontend_family = "qwen";
    runtime_desc.model_id        = config.model_id;
    runtime_desc.topology        = topo;
    runtime_desc.rank            = config.rank;

    runtime_desc.model_spec.context_schema                = ctx_layout.compiled;
    runtime_desc.pd_layout                                = ctx_layout.pd_layout;
    runtime_desc.model_spec.vocab_size                    = model_cfg.text.vocab_size;
    runtime_desc.model_spec.eos_token_ids                 = model_cfg.eos_token_ids;
    runtime_desc.model_spec.max_context_tokens            = effective_max_context_tokens;
    runtime_desc.model_spec.max_batch_size                = config.max_batch_size;
    runtime_desc.model_spec.sampling_defaults =
        common::qwen35_sampling_defaults(model_cfg.text.is_moe);
    runtime_desc.model_spec.max_draft_tokens              = config.draft_tokens;
    runtime_desc.model_spec.max_vision_unit_tokens        = vision_pool_plan.max_unit_features;
    runtime_desc.model_spec.vision_window_tokens          = vision_pool_plan.pool_tokens;
    runtime_desc.model_spec.vision_block_tokens           = vision_pool_plan.block_features;
    if (config.enable_graph) {
        const bool has_vis = (config.enable_vision && model_cfg.vision.has_value());
        const auto ragged_buckets =
            common::make_ragged_token_buckets(static_cast<std::uint32_t>(max_ragged_graph_tokens));
        runtime_desc.model_spec.graph_buckets = common::select_qwen35_graph_buckets(
            config, topo, static_cast<std::uint32_t>(weights.layers.size()),
            dev_ctx.properties().max_graph_executables, ragged_buckets, has_vis);
    }

    runtime_desc.weight_arena_bytes     = weights.device_weight_bytes();
    runtime_desc.workspace_arena_bytes  = ws_dev.size();
    runtime_desc.vision_output_bytes    = vision_output_dev.size();
    runtime_desc.zone3_device_bytes               = zone3_device_arena.size();
    runtime_desc.zone3_host_bytes                 = zone3_host_arena ? zone3_host_arena->size() : 0U;
    runtime_desc.shared_physical_memory           = dev_ctx.properties().shared_physical_memory;
    runtime_desc.max_active_seqs                  = max_seqs;
    runtime_desc.max_prefill_tokens               = config.max_prefill_tokens;
    runtime_desc.effective_max_context_tokens     = effective_max_context_tokens;
    runtime_desc.kv_capacity_tokens_peak          = capacity_summary.kv_capacity_tokens_peak;
    runtime_desc.kv_capacity_tokens_at_max_batch  = capacity_summary.kv_capacity_tokens_at_max_batch;
    runtime_desc.max_state_slots_peak             = capacity_summary.max_state_slots_peak;
    runtime_desc.state_slab_bytes                 = capacity_summary.state_slab_bytes;
    if (mem_planner.has_value()) { runtime_desc.memory_report = mem_planner->report(); }
    runtime_desc.owns_lm_head           = weights.owns_lm_head;
    runtime_desc.local_mask_word_begin =
        weights.owns_lm_head ? static_cast<std::uint32_t>(meta_layout.shard_word_begin) : 0U;
    runtime_desc.local_mask_word_count =
        weights.owns_lm_head ? static_cast<std::uint32_t>(meta_layout.shard_mask_words) : 0U;
    runtime_desc.graph_enabled          = config.enable_graph;
    runtime_desc.speculative_enabled =
        (config.speculative != model::SpeculativeKind::None && config.draft_tokens > 0U);
    runtime_desc.draft_tokens        = config.draft_tokens;
    runtime_desc.enable_prefix_cache = config.enable_prefix_cache;
    // P-02: Native multi-GPU Overlap=1 across all single-stage topologies (TP/EP/ADP/DCP/VTP/coupled DPxEP).
    runtime_desc.enable_decode_overlap =
        config.enable_decode_overlap && (config.speculative == model::SpeculativeKind::None) &&
        (rid.pp.size == 1U);
    runtime_desc.kv_quant_name           = std::string(model::kv_quant_kind_name(config.kv_quant));
    runtime_desc.linear_state_dtype_name = (config.gdn_state_dtype == DType::BF16) ? "bf16" : "fp32";
    runtime_desc.ple_placement_name      = "none";
    runtime_desc.speculative_mode_name =
        runtime_desc.speculative_enabled
            ? std::string(model::speculative_kind_name(config.speculative))
            : "none";
    runtime_desc.proposal_head_name =
        runtime_desc.speculative_enabled
            ? std::string(model::proposal_head_mode_name(config.proposal_head))
            : "none";
    runtime_desc.offload_moe_enabled = offload_moe;
    runtime_desc.vision_enabled      = config.enable_vision && model_cfg.vision.has_value();
    runtime_desc.device_name         = dev_ctx.properties().name;
    if (dev_ctx.properties().compute_capability_major > 0) {
        runtime_desc.compute_capability =
            std::to_string(dev_ctx.properties().compute_capability_major) + "." +
            std::to_string(dev_ctx.properties().compute_capability_minor);
    }

    runtime_desc.text_resources.tokenizer_json        = weights.resources.tokenizer_json;
    runtime_desc.text_resources.tokenizer_config_json = weights.resources.tokenizer_config_json;
    runtime_desc.text_resources.chat_template_jinja   = weights.resources.chat_template_jinja;
    runtime_desc.text_resources.eos_token_ids         = model_cfg.eos_token_ids;

    if (config.enable_vision && model_cfg.vision.has_value()) {
        mm_preprocessor = make_qwen35_multimodal_preprocessor(
            model_cfg, ctx_layout, tok, vision_store, config.memory.media_cache_bytes,
            vision_pool_plan.max_unit_features);
    }
}

model::ModelWarmupReport Qwen35InstanceState::warmup(const model::ModelWarmupOptions& opts) {
    model::ModelWarmupReport report{};
    if (!opts.enabled) { return report; }

    using Clock       = std::chrono::steady_clock;
    const auto t_all0 = Clock::now();
    auto ms_since     = [](Clock::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    const auto& rid                = topo.rank(config.rank);
    const std::uint32_t warm_seqs  = std::max<std::uint32_t>(1U, rid.adp.size);
    const std::size_t state_stride = align_up(ctx_layout.compiled.device_state_bytes, 256U);
    const std::uint32_t blk_toks   = std::max<std::uint32_t>(1U, ctx_layout.compiled.block_tokens);
    // Cover up to 1024 tokens so RaggedBodyGraph {64, 128, 256, 512, 1024} can be fully pre-captured.
    const std::uint32_t max_warm_prefill =
        std::min<std::uint32_t>(config.max_prefill_tokens,
                                std::min<std::uint32_t>(effective_max_context_tokens, 1024U));
    const std::uint32_t warm_pages =
        std::max<std::uint32_t>(1U, (max_warm_prefill + blk_toks - 1U) / blk_toks);

    // Prepare deterministic Zone-3 scratch mappings (pages 0..warm_pages-1 + state 0..warm_seqs-1).
    context::ContextStepPatch init_patch{};
    std::size_t cur_off = align_up(static_cast<std::size_t>(warm_seqs) * state_stride, 256U);
    for (std::uint32_t tid = 0U; tid < ctx_layout.compiled.paged_tracks.size(); ++tid) {
        const std::size_t rec_bytes = ctx_layout.compiled.paged_tracks[tid].record_bytes;
        if (rec_bytes == 0U) { continue; }
        for (std::uint32_t s = 0U; s < warm_seqs; ++s) {
            for (std::uint32_t pg = 0U; pg < warm_pages; ++pg) {
                if (cur_off + rec_bytes > zone3_device_arena.size()) {
                    throw std::runtime_error(
                        "Qwen35 warmup: Zone 3 arena too small for warmup scratch");
                }
                init_patch.device_page_writes.push_back(context::PageTableWrite{
                    .track_id     = tid,
                    .table_row    = s,
                    .logical_page = pg,
                    .offset       = context::PageOffset256::from_bytes(cur_off),
                });
                cur_off = align_up(cur_off + rec_bytes, 256U);
            }
        }
    }
    const std::size_t touched_zone3_bytes =
        std::min(zone3_device_arena.size(), align_up(cur_off, 256U));

    model::StepId next_step_id = 1U;
    bool patch_applied         = false;
    auto run_step              = [&](model::StepCommand cmd) {
        cmd.step_id       = next_step_id++;
        cmd.flight_slot   = 0U;
        cmd.microbatch_id = 0U;
        cmd.pp_stage      = rid.pp.rank;
        if (!patch_applied) {
            cmd.context_patch = init_patch;
            patch_applied     = true;
        }
        model::CollectiveEnvelope env{};
        env.step_id     = cmd.step_id;
        env.flight_slot = 0U;
        const auto& domain = topo.domain(topo.domain_of_rank(config.rank));
        env.replica_commands.reserve(domain.replica_ids.size());
        for (const auto r : domain.replica_ids) {
            model::StepCommand rc = cmd;
            rc.replica_id         = r;
            env.replica_commands.push_back(std::move(rc));
        }
        gpu_backend->submit_envelope(env);
        dev_ctx.synchronize(StreamDomain::Compute);
        if (dev_ctx.has_stream(StreamDomain::Pipeline)) {
            dev_ctx.synchronize(StreamDomain::Pipeline);
        }
        const auto retire_deadline = Clock::now() + std::chrono::seconds(10);
        bool retired               = false;
        while (!retired) {
            const auto outs = gpu_backend->poll_outcomes(0U);
            for (const auto& o : outs) {
                if (!o.ok()) throw std::runtime_error("Qwen35 warmup step failed: " + o.error);
                if (o.device_retired) { retired = true; }
            }
            if (retired) { break; }
            if (Clock::now() >= retire_deadline) {
                throw std::runtime_error(
                    "Qwen35 warmup: timed out waiting for flight slot retirement");
            }
            dev_ctx.synchronize(StreamDomain::Compute);
            std::this_thread::yield();
        }
    };

    const std::size_t graphs_before = graph_suite.cached_entries();

    const auto graphs = common::plan_qwen35_graphs(
        {config, topo, static_cast<std::uint32_t>(weights.layers.size()), weights.owns_lm_head,
         runtime_desc.model_spec.graph_buckets, dev_ctx.properties().max_graph_executables},
        common::make_ragged_token_buckets(static_cast<std::uint32_t>(max_ragged_graph_tokens)),
        runtime_desc.vision_enabled);

    // 1. Text Prefill warmup and ragged graph pre-capture.
    if (opts.prefill) {
        const auto t0 = Clock::now();
        auto run_prefill_len = [&](std::uint32_t tok_n, bool enable_mrope) {
            model::StepCommand cmd{};
            cmd.mode = model::StepMode::Prefill;
            cmd.work.reserve(warm_seqs);
            for (std::uint32_t s = 0U; s < warm_seqs; ++s) {
                model::SequenceStepWork w{};
                w.request_id       = static_cast<model::RequestId>(s + 1U);
                w.seq_id           = static_cast<context::SequenceId>(s);
                w.table_row        = s;
                w.token_offset     = 0U;
                w.token_count      = tok_n;
                w.input_tokens.assign(tok_n, 0);
                w.zero_init_state  = true;
                w.src_state_offset = context::kInvalidByteOffset;
                w.dst_state_offset = static_cast<std::uint64_t>(s) * state_stride;
                w.mrope.enabled    = enable_mrope;
                w.sample           = true;
                cmd.work.push_back(std::move(w));
            }
            run_step(std::move(cmd));
        };
        const bool has_vis = (config.enable_vision && model_cfg.vision.has_value());
        // Always run 1 eager prefill first so cuBLASLt & CUDA modules finish lazy init outside capture.
        step_executor->suppress_ragged_graph = true;
        run_prefill_len(std::min<std::uint32_t>(4U, max_warm_prefill), false);
        if (graphs.ragged.empty()) {
            if (max_warm_prefill >= 256U) { run_prefill_len(256U, false); }
            if (max_warm_prefill >= 64U) { run_prefill_len(64U, has_vis); }
            run_prefill_len(std::min<std::uint32_t>(4U, max_warm_prefill), false);
        } else {
            step_executor->suppress_ragged_graph = false;
            for (const auto& variant : graphs.ragged) {
                // A short context may reach larger buckets only via multi-row packed
                // prefill. Those keys remain reserved even when one warmup row cannot fill them.
                const auto tokens = std::min(variant.tokens, max_warm_prefill);
                if (common::select_ragged_token_bucket(tokens, variant.tokens) == variant.tokens) {
                    run_prefill_len(tokens, variant.mrope);
                }
            }
            // Finish on tok_n=4 so subsequent Decode warmup at token_offset=4 has valid state.
            run_prefill_len(std::min<std::uint32_t>(4U, max_warm_prefill), false);
        }
        step_executor->suppress_ragged_graph = false;
        report.prefill_ms                    = ms_since(t0);
    }

    // 2. Decode & SpecVerify warmup + full fine-bucket CUDA/CoreX Graph pre-capture.
    if (opts.decode_graphs) {
        const auto t0     = Clock::now();
        auto make_batched = [&](std::uint32_t width, std::uint32_t bucket, bool stochastic) {
            const bool is_spec = width > 1U;
            model::StepCommand cmd{};
            cmd.mode = is_spec ? model::StepMode::SpeculativeVerify : model::StepMode::Decode;
            cmd.is_decode_step    = true;
            cmd.use_graph         = bucket != 0U;
            cmd.graph_bucket_rows = bucket;
            cmd.verify_width      = width;
            cmd.work.reserve(warm_seqs);
            for (std::uint32_t s = 0U; s < warm_seqs; ++s) {
                model::SequenceStepWork w{};
                w.request_id         = static_cast<model::RequestId>(s + 1U);
                w.seq_id             = static_cast<context::SequenceId>(s);
                w.kind               = is_spec ? model::SequenceWorkKind::SpecVerify
                                               : model::SequenceWorkKind::Decode;
                w.table_row          = s;
                w.token_offset       = 4U;
                w.token_count        = 1U;
                w.input_tokens       = {0};
                w.use_gpu_prev_token = runtime_desc.enable_decode_overlap;
                w.zero_init_state    = false;
                w.src_state_offset   = static_cast<std::uint64_t>(s) * state_stride;
                w.dst_state_offset   = static_cast<std::uint64_t>(s) * state_stride;
                w.draft_budget       = width - 1U;
                w.sample             = true;
                if (stochastic) {
                    w.sampling.temperature = 0.7F;
                    w.sampling.top_p       = 0.9F;
                }
                cmd.work.push_back(std::move(w));
            }
            return cmd;
        };

        // Initialize libraries and kernels outside stream capture.
        auto warm_eager = [&](std::uint32_t width) {
            run_step(make_batched(width, 0U, false));
            auto cmd = make_batched(width, 0U, true);
            for (auto& w : cmd.work) {
                w.sampling.return_logprobs = true;
                w.sampling.top_logprobs    = 5U;
            }
            run_step(std::move(cmd));
        };
        warm_eager(1U);
        const bool warm_spec = opts.speculative && runtime_desc.speculative_enabled;
        if (warm_spec) warm_eager(config.draft_tokens + 1U);

        step_executor->warmup_capture_extra_heads = graphs.warmup_extra_heads;
        for (const auto& batch : graphs.batches) {
            if (batch.verify_width > 1U && !warm_spec) continue;
            step_executor->forced_adp_b_slot = rid.adp.size > 1U ? batch.bucket : 0U;
            run_step(make_batched(batch.verify_width, batch.bucket, batch.masked_fold));
        }
        step_executor->forced_adp_b_slot          = 0U;
        step_executor->warmup_capture_extra_heads = false;
        report.decode_graph_ms = ms_since(t0);
    }

    const std::size_t graphs_after = graph_suite.cached_entries();
    report.graphs_captured =
        graphs_after >= graphs_before ? static_cast<std::uint32_t>(graphs_after - graphs_before) : 0U;

    // 3. Stage-0 producer local Vision warmup across small/medium/large-TMA BF16 GEMM + packed-attn regimes.
    if (opts.vision && vision_encoder != nullptr && vision_output_pool.has_value() &&
        model_cfg.vision.has_value()) {
        const auto t0        = Clock::now();
        const auto& vcfg     = *model_cfg.vision;
        const std::int32_t m = static_cast<std::int32_t>(vcfg.spatial_merge_size);
        const std::uint32_t max_u = std::max<std::uint32_t>(1U, vision_pool_plan.max_unit_features);
        std::vector<std::uint32_t> feat_sides;
        for (std::uint32_t side : {std::uint32_t{8U}, std::uint32_t{16U}}) {
            if (side * side <= max_u) { feat_sides.push_back(side); }
        }
        if (feat_sides.empty()) { feat_sides.push_back(1U); }

        for (const std::uint32_t fside : feat_sides) {
            const std::int32_t pside    = static_cast<std::int32_t>(fside) * m;
            const std::uint32_t feats   = fside * fside;
            const std::uint32_t patches = static_cast<std::uint32_t>(pside * pside);
            qwen::vision::PreparedVisionItem dummy{};
            dummy.modality           = qwen::vision::MediaModality::Image;
            dummy.grid               = qwen::vision::VisionGrid{1, pside, pside};
            dummy.patch_count        = patches;
            dummy.feature_count      = feats;
            dummy.features_per_patch = static_cast<std::uint32_t>(vcfg.patch_width());
            dummy.patches_bf16.assign(
                static_cast<std::size_t>(patches) * dummy.features_per_patch, 0U);
            const auto vb               = qwen::vision::build_unit_encoder_batch(dummy, 0U, vcfg);
            const std::size_t req_stage = vision_encoder->staging_bytes(vb.patches, 1U);
            if (slot_vision_staging_pinned.empty() ||
                slot_vision_staging_pinned[0].size() < req_stage) {
                if (slot_vision_staging_pinned.empty()) {
                    slot_vision_staging_pinned.emplace_back(req_stage);
                } else {
                    slot_vision_staging_pinned[0] = PinnedHostBuffer(req_stage);
                }
            }
            auto vsc         = ws_arena.scope();
            Tensor dummy_out = ws_arena.alloc_tensor(
                DType::BF16,
                {static_cast<std::int32_t>(model_cfg.text.hidden_size), static_cast<std::int32_t>(feats)});
            vision_encoder->encode(
                vb, dummy_out, ws_arena,
                slot_vision_staging_pinned[0].span().subspan(0U, req_stage),
                dev_ctx.compute_view());
            // The next shape reuses the same pinned upload buffer.
            dev_ctx.synchronize(StreamDomain::Compute);
        }
        report.vision_ms = ms_since(t0);
    }

    // 4. Zero-pollution cleanup of all warmup-touched state, aux tables, Zone-3 head, and Vision pool.
    {
        auto reset_exec = dev_ctx.compute_view();
        initialize_fixed_aux_page_tables(aux_pool, reset_exec);
        if (touched_zone3_bytes > 0U) {
            zero_device_bytes_kernel_async(
                zone3_device_arena.span().subspan(0U, touched_zone3_bytes), reset_exec);
        }
        zero_device_bytes_kernel_async(last_tokens_dev.span(), reset_exec);
        zero_device_bytes_kernel_async(token_counts_dev.span(), reset_exec);
        std::fill(row_penalties_zeroed.begin(), row_penalties_zeroed.end(), true);
        if (vision_output_pool.has_value()) { vision_output_pool->reset_all(); }
        dev_ctx.synchronize(StreamDomain::Compute);
    }

    if (mem_planner.has_value()) {
        const auto post_warmup_snap = device_memory_snapshot(config.device_id);
        mem_planner->reconcile_post_warmup(post_zone3_snap, post_warmup_snap);
        const auto& mrep                        = mem_planner->report();
        runtime_desc.memory_report              = mrep;
        report.warmup_driver_growth_bytes       = mrep.warmup_driver_growth_dev;
        report.device_budget_overage_bytes      = mrep.device_budget_overage;
        report.host_os_reserve_shortfall_bytes  = mrep.host_os_reserve_shortfall;
        log::debug("memory", "post-warmup ledger: " + mrep.format_summary());
        if (mrep.device_budget_overage > 0U) {
            log::warn("memory",
                      "post-warmup device consumption exceeded configured GPU ceiling by " +
                          std::to_string((mrep.device_budget_overage + (1U << 20) - 1U) >> 20) +
                          " MiB (warmup_growth=" +
                          std::to_string(mrep.warmup_driver_growth_dev / static_cast<std::int64_t>(1U << 20)) +
                          " MiB vs reserved graph+safety=" +
                          std::to_string((mrep.graph_driver_reserve_bytes + mrep.safety_margin_bytes) >> 20) +
                          " MiB)");
        }
        if (mrep.host_os_reserve_shortfall > 0U) {
            log::warn("memory",
                      "post-warmup host memory fell below operating system reserve by " +
                          std::to_string((mrep.host_os_reserve_shortfall + (1U << 20) - 1U) >> 20) +
                          " MiB (final_host_available=" +
                          std::to_string(mrep.final_host_available >> 20) + " MiB)");
        }
    }

    report.total_ms = ms_since(t_all0);
    return report;
}

void normalize_qwen35_parallel_config(const std::string& artifact_path,
                                      model::ParallelConfig& parallel) {
    if (parallel.pp_size <= 1U || !parallel.stage_layers.empty() || artifact_path.empty()) {
        return;
    }
    artifact::Reader reader(artifact_path);
    const auto cfg        = parse_config(reader);
    const std::uint32_t L = cfg.text.num_hidden_layers;
    const std::uint32_t P = parallel.pp_size;
    const auto& dir       = reader.directory();

    // Deduplicate physical artifact objects per layer so mixed-precision (e.g. NVFP4/FP8)
    // and MoE/dense layer weight asymmetries are balanced automatically across PP stages.
    std::vector<std::vector<std::uint32_t>> layer_obj_ids(L);
    std::vector<std::uint32_t> head_obj_ids;
    constexpr std::string_view kLayerPrefix = "text/layers/";
    for (const auto& [name, binding] : dir.bindings) {
        if (name.starts_with(kLayerPrefix)) {
            const std::size_t slash = name.find('/', kLayerPrefix.size());
            if (slash != std::string::npos && slash > kLayerPrefix.size()) {
                std::uint32_t lid = 0U;
                bool ok           = true;
                for (std::size_t i = kLayerPrefix.size(); i < slash; ++i) {
                    const char ch = name[i];
                    if (ch < '0' || ch > '9') { ok = false; break; }
                    lid = lid * 10U + static_cast<std::uint32_t>(ch - '0');
                }
                if (ok && lid < L) {
                    for (const auto& part : binding.parts) {
                        layer_obj_ids[lid].push_back(part.object.index);
                    }
                }
            }
        } else if (name == "text/output_head" ||
                   (cfg.text.tie_word_embeddings && name == "text/token_embedding")) {
            for (const auto& part : binding.parts) {
                head_obj_ids.push_back(part.object.index);
            }
        }
    }

    const auto dedup_bytes = [&](std::vector<std::uint32_t>& ids) -> double {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        double total = 0.0;
        for (std::uint32_t idx : ids) {
            if (idx < dir.objects.size()) {
                total += static_cast<double>(artifact::object_bytes(dir.objects[idx]));
            }
        }
        return total;
    };

    std::vector<double> layer_costs(L, 0.0);
    for (std::uint32_t l = 0U; l < L; ++l) { layer_costs[l] = dedup_bytes(layer_obj_ids[l]); }
    const double head_bytes = dedup_bytes(head_obj_ids);
    parallel.stage_layers   = model::plan_balanced_stage_layers(layer_costs, 0.0, head_bytes * 0.25, P);
}

namespace {

class Qwen35ModelInstance final : public model::ModelInstance {
public:
    explicit Qwen35ModelInstance(model::ModelLoadOptions opt)
        : state_(std::make_unique<Qwen35InstanceState>(std::move(opt))) {}

    model::ExecutionBackend& execution_backend() noexcept override { return *state_->gpu_backend; }
    const model::ExecutionBackend& execution_backend() const noexcept override {
        return *state_->gpu_backend;
    }
    const model::ModelRuntimeDescriptor& descriptor() const noexcept override {
        return state_->runtime_desc;
    }
    model::MultimodalPreprocessor* multimodal_preprocessor() noexcept override {
        return state_->mm_preprocessor.get();
    }
    ArenaBacking* device_arena() noexcept override { return &state_->zone3_device_arena; }
    ArenaBacking* host_arena() noexcept override {
        return state_->zone3_host_arena ? &*state_->zone3_host_arena : nullptr;
    }
    model::ModelWarmupReport warmup(const model::ModelWarmupOptions& opts) override {
        return state_->warmup(opts);
    }
    ~Qwen35ModelInstance() override {
        if (state_ != nullptr) {
            log::debug("model",
                       "shutdown graph stats (rank=" + std::to_string(state_->config.rank) +
                           " body_hits=" + std::to_string(state_->graph_suite.body_hits()) +
                           " body_misses=" + std::to_string(state_->graph_suite.body_misses()) +
                           " head_hits=" + std::to_string(state_->graph_suite.head_hits()) +
                           " head_misses=" + std::to_string(state_->graph_suite.head_misses()) +
                           " cached=" + std::to_string(state_->graph_suite.cached_entries()) +
                           " evictions=" + std::to_string(state_->graph_suite.evictions()) + ")");
        }
    }

    std::uint64_t graph_body_hits() const noexcept override {
        return state_->graph_suite.body_hits();
    }
    std::uint64_t graph_body_misses() const noexcept override {
        return state_->graph_suite.body_misses();
    }

private:
    std::unique_ptr<Qwen35InstanceState> state_;
};

class Qwen35ModelFactory final : public model::ModelFactory {
public:
    std::string_view architecture() const noexcept override { return "qwen3_5"; }

    void normalize_parallel_config(const std::string& artifact_path,
                                   model::ParallelConfig& parallel) const override {
        normalize_qwen35_parallel_config(artifact_path, parallel);
    }

    std::unique_ptr<model::ModelInstance>
    create(const model::ModelLoadOptions& options) const override {
        return create_qwen3_5_instance(options);
    }
};

} // namespace

std::unique_ptr<model::ModelInstance>
create_qwen3_5_instance(const model::ModelLoadOptions& options) {
    auto opt = options;
    if (opt.model_id.empty()) { opt.model_id = "qwen3_5"; }
    normalize_qwen35_parallel_config(opt.artifact_path, opt.parallel);
    return std::make_unique<Qwen35ModelInstance>(std::move(opt));
}

void register_qwen3_5_model() {
    model::ModelRegistry::instance().register_factory(std::make_unique<Qwen35ModelFactory>());
}

} // namespace ninfer::models::qwen3_5
