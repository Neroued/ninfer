#include "deepseek_v41/program/internal.h"
#include "common/graph_warmup.h"
#include "deepseek_v41/program/register.h"

#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"
#include "ninfer/json/json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

ModelSamplingDefaults parse_deepseek_v41_sampling_defaults(std::string_view generation_config_json) {
    SamplingPreset preset{
        .temperature       = 1.0F,
        .top_k             = 0,
        .top_p             = 0.95F,
        .min_p             = 0.0F,
        .presence_penalty  = 0.0F,
        .frequency_penalty = 0.0F,
    };

    if (!generation_config_json.empty()) {
        const json::Doc doc = json::Doc::parse(generation_config_json);
        const auto cfg      = doc.root();
        if (!cfg.is_object()) {
            throw std::invalid_argument(
                "deepseek_v41: generation_config.json must be a JSON object");
        }
        auto read_float = [&](std::string_view field, float fallback, double lo, double hi) -> float {
            const auto v = cfg.find(field);
            if (!v.valid() || v.is_null()) { return fallback; }
            if (!v.is_number()) {
                throw std::invalid_argument("deepseek_v41: generation_config." +
                                            std::string(field) + " must be a number");
            }
            const double d = v.as_f64();
            if (!std::isfinite(d) || d < lo || d > hi) {
                throw std::invalid_argument("deepseek_v41: generation_config." +
                                            std::string(field) + " out of range");
            }
            return static_cast<float>(d);
        };
        preset.temperature       = read_float("temperature", preset.temperature, 0.0, 2.0);
        preset.top_p             = read_float("top_p", preset.top_p, 0.0, 1.0);
        preset.min_p             = read_float("min_p", preset.min_p, 0.0, 1.0);
        preset.presence_penalty  = read_float("presence_penalty", preset.presence_penalty, -2.0, 2.0);
        preset.frequency_penalty = read_float("frequency_penalty", preset.frequency_penalty, -2.0, 2.0);

        if (const auto k = cfg.find("top_k"); k.valid() && !k.is_null()) {
            if (!k.is_int() || k.as_i64() < 0 ||
                k.as_i64() > std::numeric_limits<std::int32_t>::max()) {
                throw std::invalid_argument("deepseek_v41: invalid generation_config.top_k");
            }
            preset.top_k = static_cast<std::int32_t>(k.as_i64());
        }
        if (const auto ds = cfg.find("do_sample"); ds.valid() && !ds.is_null() && ds.is_bool()) {
            if (!ds.as_bool()) { preset.temperature = 0.0F; }
        }
    }

    return ModelSamplingDefaults{
        .thinking     = preset,
        .non_thinking = preset,
        .has_presets  = true,
    };
}

} // namespace

void DeepSeekV41InstanceState::build_runtime_descriptor(std::uint32_t max_seqs) {
    const auto& rid = topo.rank(config.rank);

    runtime_desc                  = model::ModelRuntimeDescriptor{};
    runtime_desc.eplb_enabled     = eplb_host.enabled();
    runtime_desc.eplb_extra_slots = common::EplbModelHost::resolve_extra_slots(
        config, eplb_host.enabled());
    runtime_desc.architecture    = "deepseek_v41";
    runtime_desc.frontend_family = "deepseek";
    runtime_desc.model_id        = config.model_id;
    runtime_desc.topology        = topo;
    runtime_desc.rank            = config.rank;

    common::publish_context_capacity(*this);
    runtime_desc.pd_layout                    = ctx_layout.pd_layout;
    runtime_desc.model_spec.vocab_size        = public_vocab_size;
    runtime_desc.model_spec.eos_token_ids     = model_cfg.eos_token_ids;
    runtime_desc.model_spec.max_batch_size    = config.max_batch_size;
    runtime_desc.model_spec.max_draft_tokens  = config.draft_tokens;
    runtime_desc.model_spec.sampling_defaults =
        parse_deepseek_v41_sampling_defaults(weights->resources.generation_config_json);
    runtime_desc.model_spec.max_vision_unit_tokens = vision_pool_plan.max_unit_features;

    // CED 20+20 & PD Form I/II contract fields:
    runtime_desc.model_spec.decoder_start_layer = model_cfg.text.csa2.decoder_start_layer;
    runtime_desc.model_spec.decoder_tail_tokens = ctx_layout.swa_ring_slots;
    runtime_desc.model_spec.pd_handoff_mode     = config.pd_handoff_mode;
    runtime_desc.model_spec.bridge_row_bytes    = ctx_layout.bridge_row_bytes;
    runtime_desc.model_spec.supports_exact_swa  = !ctx_layout.encoder_only_prefill;
    runtime_desc.model_spec.seeds_draft_context = (dspark_exec != nullptr);

    runtime_desc.bind_ngram(model_cfg.text.engram.history_tokens(), resolved_engram_placement,
                            engram_format_name, config.artifact_path, engram_table_bytes);

    runtime_desc.weight_arena_bytes     = weights->device_weight_bytes;
    runtime_desc.workspace_arena_bytes  = ws_dev.size();
    runtime_desc.vision_output_bytes    = vision_output_dev.size();
    runtime_desc.context_host_bytes     = zone3_host_arena ? zone3_host_arena->size() : 0U;
    runtime_desc.shared_physical_memory = dev_ctx.properties().memory_profile.shared_physical_memory;
    runtime_desc.max_active_seqs        = max_seqs;
    runtime_desc.max_prefill_tokens     = config.max_prefill_tokens;
    if (mem_planner.has_value()) { runtime_desc.memory_report = mem_planner->report(); }
    runtime_desc.owns_lm_head = weights->owns_output_head;
    runtime_desc.local_mask_word_begin =
        weights->owns_output_head ? static_cast<std::uint32_t>(step_meta->layout().shard_word_begin)
                                  : 0U;
    runtime_desc.local_mask_word_count =
        weights->owns_output_head ? static_cast<std::uint32_t>(step_meta->layout().shard_mask_words)
                                  : 0U;
    runtime_desc.graph_enabled = config.enable_graph;
    runtime_desc.speculative_enabled =
        (config.speculative == model::SpeculativeKind::DSpark && config.draft_tokens > 0U &&
         dspark_exec != nullptr && !dspark_exec->light_swa_only());
    runtime_desc.draft_tokens        = runtime_desc.speculative_enabled ? config.draft_tokens : 0U;
    runtime_desc.enable_prefix_cache = config.enable_prefix_cache;
    runtime_desc.enable_decode_overlap =
        config.enable_decode_overlap && !runtime_desc.speculative_enabled && (rid.pp.size == 1U);
    runtime_desc.kv_quant_name =
        std::string(model::kv_quant_kind_name(ctx_layout.resolved_kv_quant));
    runtime_desc.index_cache_quant_name =
        std::string(model::kv_quant_kind_name(ctx_layout.resolved_index_quant));
    runtime_desc.linear_state_dtype_name = "fp32";
    runtime_desc.speculative_mode_name =
        runtime_desc.speculative_enabled
            ? std::string(model::speculative_kind_name(config.speculative))
            : "none";
    runtime_desc.proposal_head_name =
        runtime_desc.speculative_enabled
            ? std::string(model::proposal_head_mode_name(config.proposal_head))
            : "none";
    runtime_desc.offload_moe_enabled = config.memory.offload_moe_requested();
    runtime_desc.vision_enabled =
        config.enable_vision && model_cfg.vision.has_value() &&
        config.serving_role != ServingRole::DecodeOnly;
    runtime_desc.device_name = dev_ctx.properties().name;
    if (dev_ctx.properties().compute_capability_major > 0) {
        runtime_desc.compute_capability =
            std::to_string(dev_ctx.properties().compute_capability_major) + "." +
            std::to_string(dev_ctx.properties().compute_capability_minor);
    }

    runtime_desc.text_resources.tokenizer_json        = weights->resources.tokenizer_json;
    runtime_desc.text_resources.tokenizer_config_json = weights->resources.tokenizer_config_json;
    runtime_desc.text_resources.chat_template_jinja   = weights->resources.chat_template_jinja;
    runtime_desc.text_resources.eos_token_ids         = model_cfg.eos_token_ids;

    if (runtime_desc.vision_enabled && tok != nullptr) {
        mm_preprocessor = make_deepseek_v41_multimodal_preprocessor(
            model_cfg, ctx_layout, tok, vision_store, mem_planner->report().node_media_cache_bytes,
            vision_pool_plan.max_unit_features,
            vision_output_pool ? &*vision_output_pool : nullptr);
    }
}

model::ModelWarmupReport DeepSeekV41InstanceState::warmup(const model::ModelWarmupOptions& opts) {
    if (!opts.enabled) { return {}; }
    return common::run_graph_warmup(*this, opts, graph_capture_plan);
}

model::ModelWarmupReport
DeepSeekV41InstanceState::warmup_once(const model::ModelWarmupOptions& opts,
                                      const common::GraphCapturePlan& graphs) {
    model::ModelWarmupReport report{};
    using Clock   = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    const auto& rid                = topo.rank(config.rank);
    const std::uint32_t warm_seqs  = 1U;
    const std::size_t state_stride = align_up(ctx_layout.compiled.device_state_bytes, 256U);
    const std::uint32_t blk_toks   = std::max<std::uint32_t>(1U, ctx_layout.compiled.block_tokens);
    const std::uint32_t max_warm_prefill =
        std::min<std::uint32_t>(config.max_prefill_tokens,
                                std::min<std::uint32_t>(effective_max_context_tokens, 256U));
    const std::uint32_t warm_pages =
        std::max<std::uint32_t>(1U, (max_warm_prefill + blk_toks - 1U) / blk_toks);

    context::ContextStepPatch init_patch{};
    std::size_t cur_off = align_up(static_cast<std::size_t>(warm_seqs) * state_stride, 256U);
    for (std::uint32_t tid = 0U; tid < ctx_layout.compiled.paged_tracks.size(); ++tid) {
        const std::size_t rec_bytes = ctx_layout.compiled.paged_tracks[tid].record_bytes;
        if (rec_bytes == 0U) { continue; }
        for (std::uint32_t s = 0U; s < warm_seqs; ++s) {
            for (std::uint32_t pg = 0U; pg < warm_pages; ++pg) {
                if (cur_off + rec_bytes > zone3_device_arena.size()) {
                    throw std::runtime_error(
                        "DeepSeekV41 warmup: Zone 3 arena too small for warmup scratch");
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
        env.step_id        = cmd.step_id;
        env.flight_slot    = 0U;
        const auto& domain = topo.domain(topo.domain_of_rank(config.rank));
        env.replica_commands.reserve(domain.replica_ids.size());
        for (const auto r : domain.replica_ids) {
            model::StepCommand rc = cmd;
            rc.replica_id         = r;
            env.replica_commands.push_back(std::move(rc));
        }
        gpu_backend->submit_envelope(env);
        const auto retire_deadline = Clock::now() + std::chrono::seconds(60);
        bool retired               = false;
        while (!retired) {
            const auto outs = gpu_backend->poll_outcomes(0U);
            for (const auto& o : outs) {
                if (!o.ok()) {
                    throw std::runtime_error("DeepSeekV41 warmup step failed: " + o.error);
                }
                if (o.device_retired) { retired = true; }
            }
            if (retired) { break; }
            if (Clock::now() >= retire_deadline) {
                throw std::runtime_error(
                    "DeepSeekV41 warmup: timed out waiting for flight slot retirement");
            }
            std::this_thread::yield();
        }
        dev_ctx.synchronize(StreamDomain::Compute);
        if (dev_ctx.has_stream(StreamDomain::Pipeline)) {
            dev_ctx.synchronize(StreamDomain::Pipeline);
        }
    };

    const std::size_t graphs_before = graph_suite.cached_entries();
    const std::uint32_t ngram_hist  = model_cfg.text.engram.history_tokens();

    if (opts.prefill) {
        const auto t0        = Clock::now();
        auto run_prefill_len = [&](std::uint32_t tok_n) {
            model::StepCommand cmd{};
            cmd.mode = model::StepMode::Prefill;
            cmd.work.reserve(warm_seqs);
            for (std::uint32_t s = 0U; s < warm_seqs; ++s) {
                model::SequenceStepWork w{};
                w.request_id        = static_cast<model::RequestId>(s + 1U);
                w.seq_id            = static_cast<context::SequenceId>(s);
                w.table_row         = s;
                w.token_offset      = 0U;
                w.token_count       = tok_n;
                w.input_tokens.assign(tok_n, 0);
                w.ngram_history_ids.assign(ngram_hist, -1);
                w.zero_init_state   = true;
                w.src_state_offset  = context::kInvalidByteOffset;
                w.dst_state_offset  = static_cast<std::uint64_t>(s) * state_stride;
                w.sample            = !ctx_layout.encoder_only_prefill;
                cmd.work.push_back(std::move(w));
            }
            run_step(std::move(cmd));
        };
        run_prefill_len(std::min<std::uint32_t>(4U, max_warm_prefill));
        if (max_warm_prefill >= 64U) { run_prefill_len(64U); }
        report.prefill_ms = ms_since(t0);
    }

    if (opts.decode_graphs && !ctx_layout.encoder_only_prefill) {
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
                w.ngram_history_ids.assign(ngram_hist, -1);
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
        if (warm_spec) { warm_eager(config.draft_tokens + 1U); }

        for (const auto& batch : graphs.batches) {
            if (batch.verify_width > 1U && !warm_spec) { continue; }
            step_executor->warmup_capture_extra_heads =
                graphs.warmup_extra_heads || batch.fused_masked;
            auto cmd = make_batched(batch.verify_width, batch.bucket, batch.fused_masked);
            if (batch.zero_source) {
                cmd.mode = model::StepMode::ZeroSource;
                cmd.work.clear();
                cmd.collective.domain_max_tokens = batch.bucket * batch.verify_width;
                cmd.collective.verify_width      = batch.verify_width;
                cmd.collective.vocab_slot_cols   = cmd.collective.domain_max_tokens;
            }
            run_step(std::move(cmd));
            if (inline_spec_decision() && batch.verify_width > 1U && !batch.zero_source) {
                run_step(make_batched(batch.verify_width, batch.bucket, true));
                auto deferred = make_batched(batch.verify_width, batch.bucket, true);
                for (auto& row : deferred.work) { row.sampling.return_logprobs = true; }
                run_step(std::move(deferred));
            }
        }
        step_executor->warmup_capture_extra_heads = false;
        report.decode_graph_ms                    = ms_since(t0);
    }

    const std::size_t graphs_after = graph_suite.cached_entries();
    report.graphs_captured =
        graphs_after >= graphs_before ? static_cast<std::uint32_t>(graphs_after - graphs_before)
                                      : 0U;

    // Zero-pollution cleanup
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
        gpu_backend->reset_epoch_watermark();
    }

    return report;
}

namespace {

class DeepSeekV41ModelInstance final : public model::ModelInstance {
public:
    explicit DeepSeekV41ModelInstance(model::ModelLoadOptions opt)
        : state_(std::make_unique<DeepSeekV41InstanceState>(std::move(opt))) {}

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

    eplb::EplbRuntimeStats eplb_stats() const noexcept override {
        return state_->eplb_host.stats();
    }
    std::uint64_t graph_body_hits() const noexcept override {
        return state_->graph_suite.body_hits();
    }
    std::uint64_t graph_body_misses() const noexcept override {
        return state_->graph_suite.body_misses();
    }

private:
    std::unique_ptr<DeepSeekV41InstanceState> state_;
};

class DeepSeekV41ModelFactory final : public model::ModelFactory {
public:
    std::string_view architecture() const noexcept override { return "deepseek_v41"; }

    model::ArtifactMatcher artifact_matcher() const noexcept override {
        return deepseek_v41_artifact_matcher();
    }

    void normalize_parallel_config(const std::string& artifact_path,
                                   model::ParallelConfig& parallel) const override {
        normalize_deepseek_v41_parallel_config(artifact_path, parallel);
    }

    std::unique_ptr<model::ModelInstance>
    create(const model::ModelLoadOptions& options) const override {
        return create_deepseek_v41_instance(options);
    }
};

} // namespace

std::unique_ptr<model::ModelInstance>
create_deepseek_v41_instance(const model::ModelLoadOptions& options) {
    auto opt = options;
    if (opt.model_id.empty()) { opt.model_id = "deepseek_v41"; }
    normalize_deepseek_v41_parallel_config(opt.artifact_path, opt.parallel);
    return std::make_unique<DeepSeekV41ModelInstance>(std::move(opt));
}

void register_deepseek_v41_model() {
    model::ModelRegistry::instance().register_factory(
        std::make_unique<DeepSeekV41ModelFactory>());
}

} // namespace ninfer::models::deepseek_v41
