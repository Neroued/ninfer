#include "eplb_synthetic.h"

#include "common/eplb_host.h"
#include "common/runtime_assembly.h"
#include "common/step_meta.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/transfer.h"
#include "ninfer/distributed/execution_driver.h"

#include <doctest.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <unistd.h>

namespace ninfer::test {
namespace {

struct Cache {
    std::filesystem::path dir;

    ~Cache() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }
};

struct Observation {
    std::vector<double> logits;
    std::vector<float> logprobs;
};

float as_float(std::uint16_t bits) { return std::bit_cast<float>(std::uint32_t{bits} << 16); }

// Recover the complete vocabulary from the public state schema and the
// fixture's unquantized output head. Qwen3.5 saves its residual before final RMSNorm
// (zero unit-offset norm weights in this fixture). The other fixtures save final hidden.
std::vector<double> project(model::ModelInstance& instance, std::span<const std::uint16_t> head,
                            const ExecutionView& exec) {
    const auto& fields = instance.descriptor().model_spec.context_schema.state_image->fields;
    const auto field   = std::ranges::find_if(fields, [](const auto& f) {
        return f.spec.name == "sample_hidden" || f.spec.name == "continuation_hidden";
    });
    REQUIRE(field != fields.end());
    const auto bytes = field->spec.per_layer_bytes;
    const auto h     = bytes / 2;
    std::vector<std::uint16_t> data(h);
    copy_bytes({reinterpret_cast<std::byte*>(data.data()), bytes, MemoryKind::Cpu},
               instance.device_arena()->span().subspan(field->offset_bytes, bytes), exec);
    double scale = 1;
    if (field->spec.name == "continuation_hidden") {
        double squares = 0;
        for (const auto d : data) squares += as_float(d) * as_float(d);
        scale = 1 / std::sqrt(squares / h + 1.e-6);
    }
    std::vector<double> logits(head.size() / h);
    for (std::size_t i = 0; i < logits.size(); ++i)
        for (std::size_t j = 0; j < h; ++j)
            logits[i] += scale * as_float(data[j]) * as_float(head[i * h + j]);
    return logits;
}

constexpr unsigned steps  = 48;
constexpr unsigned prompt = 32;

std::vector<Observation> run(distributed::DistributedDriverConfig cfg,
                             std::span<const std::uint16_t> head, bool active) {
    auto& opt     = cfg.rank0_options;
    opt.eplb.mode = active ? eplb::EplbMode::On : eplb::EplbMode::Off;
    distributed::DistributedExecutionDriver driver(cfg, runtime::load_model_instance);
    driver.on_execution_thread_start();
    auto& instance   = *driver.local_instance();
    const auto& desc = instance.descriptor();
    REQUIRE(desc.eplb_enabled == active);
    REQUIRE(desc.eplb_extra_slots == (active ? 1U : 0U));
    REQUIRE(instance.eplb_stats().steps_observed == 0);
    if (active) REQUIRE(instance.eplb_stats().calib_cache_hits == 1);
    const auto& schema = desc.model_spec.context_schema;
    const auto misses  = instance.graph_body_misses();
    const auto hits    = instance.graph_body_hits();
    DeviceContext readback(0);
    unsigned split_acks = 0, spec_acks = 0;
    unsigned first_commit = 0;
    std::vector<Observation> outputs;
    for (unsigned i = 0; i < steps; ++i) {
        CAPTURE(i);
        const bool decode = i % 2 != 0;
        // At window boundaries only rank 1 requests a decision. Rank 0 must still
        // be able to drive the control bus while its own AllReduce is pending.
        const bool zero  = i % 8 == 2 || i % 8 == 3;
        const bool spec  = i % 16 == 15;
        const bool split = i % 16 == 7;
        model::CollectiveEnvelope env;
        env.step_id          = i + 1;
        const unsigned count = decode ? 1 : prompt;
        if (i % 3) env.global_active_tokens = (zero ? 1U : 2U) * count;
        for (unsigned rank : {0U, 1U}) {
            auto& cmd          = env.replica_commands.emplace_back();
            cmd.step_id        = env.step_id;
            cmd.replica_id     = rank;
            cmd.is_decode_step = cmd.use_graph = decode;
            cmd.graph_bucket_rows              = decode ? 1 : 0;
            cmd.collective.domain_max_tokens   = spec ? 2 : count;
            cmd.collective.verify_width = cmd.verify_width = spec ? 2 : 1;
            cmd.split_head_decision                        = split && rank;
            if (rank && zero) {
                cmd.mode = model::StepMode::ZeroSource;
                continue;
            }
            cmd.mode       = decode ? model::StepMode::Decode : model::StepMode::Prefill;
            auto& row      = cmd.work.emplace_back();
            row.request_id = row.seq_id = 1 + rank;
            row.table_row               = 0;
            row.kind = decode ? model::SequenceWorkKind::Decode : model::SequenceWorkKind::Prefill;
            if (spec) {
                cmd.mode         = model::StepMode::SpeculativeVerify;
                row.kind         = model::SequenceWorkKind::SpecVerify;
                row.draft_budget = 1;
            }
            row.has_grammar_mask = rank && (split || spec);
            row.token_count      = count;
            row.token_offset     = decode ? prompt : 0;
            row.input_tokens.assign(count, 42 + rank);
            row.ngram_history_ids.assign(desc.model_spec.ngram_history_tokens,
                                         decode ? 42 + rank : -1);
            row.zero_init_state          = !decode;
            row.src_state_offset         = decode ? 0 : context::kInvalidByteOffset;
            row.dst_state_offset         = 0;
            row.sampling.return_logprobs = true;
            row.sampling.top_logprobs    = 4;
            if (!i) {
                auto off = models::common::align_up(schema.device_state_bytes, 256U);
                for (unsigned t = 0; t < schema.paged_tracks.size(); ++t) {
                    const auto bytes = schema.paged_tracks[t].record_bytes;
                    if (!bytes) continue;
                    for (unsigned page = 0; page * schema.block_tokens <= prompt; ++page) {
                        cmd.context_patch.device_page_writes.push_back(
                            {t, 0, page, context::PageOffset256::from_bytes(off)});
                        off = models::common::align_up(off + bytes, 256U);
                    }
                }
                REQUIRE(off <= desc.context_device_bytes);
            }
        }
        driver.submit_envelope(env);
        auto& result        = outputs.emplace_back();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        unsigned retired    = 0;
        while (retired < 2 && std::chrono::steady_clock::now() < deadline) {
            for (const auto& need : driver.poll_decisions(0)) {
                REQUIRE(need.replica_id == 1);
                REQUIRE(need.requests.size() == 1);
                model::DecisionBatch reply;
                reply.step_id         = need.step_id;
                reply.flight_slot     = need.flight_slot;
                reply.replica_id      = need.replica_id;
                reply.stage           = need.stage;
                auto& input           = reply.inputs.emplace_back();
                const auto& req       = need.requests.front();
                input.request_id      = req.request_id;
                input.seq_id          = req.seq_id;
                input.approved_drafts = req.proposed_drafts;
                if (need.stage == model::DecisionStage::DraftProposal)
                    ++spec_acks;
                else
                    ++split_acks;
                driver.submit_decisions(reply);
            }
            for (const auto& out : driver.poll_outcomes(0)) {
                INFO(out.error);
                REQUIRE(out.ok());
                retired += out.device_retired;
                if (out.replica_id == 0 && out.tokens_ready) {
                    REQUIRE(out.outputs.size() == 1);
                    REQUIRE(!out.outputs.front().token_logprobs.empty());
                    const auto& lp = out.outputs.front().token_logprobs.front();
                    for (const auto& entry : lp.top_logprobs)
                        result.logprobs.push_back(entry.second);
                }
            }
            std::this_thread::yield();
        }
        REQUIRE(retired == 2);
        REQUIRE(result.logprobs.size() == 4);
        result.logits = project(instance, head, readback.compute_view());
        if (active) {
            const auto stats = instance.eplb_stats();
            CHECK(stats.steps_observed == i + 1);
            if (!first_commit && stats.plans_committed) first_commit = i + 1;
        }
    }
    const auto live_hits   = instance.graph_body_hits() - hits;
    const auto live_misses = instance.graph_body_misses() - misses;
    const auto s           = instance.eplb_stats();
    MESSAGE(desc.architecture << " EPLB=" << active << " committed=" << s.plans_committed
                              << " swaps=" << s.primary_swaps << " replicas=" << s.replicas_created
                              << " slots=" << s.slots_transferred << " aborted=" << s.plans_aborted
                              << " first commit step=" << first_commit
                              << " live graph hits=" << live_hits << " misses=" << live_misses);
    CHECK(split_acks == steps / 16);
    CHECK(spec_acks == steps / 16);
    CHECK(live_hits >= steps / 2);
    CHECK(live_misses == 0);
    if (active) {
        // Observe a complete high/low token cycle on the committed placement.
        CHECK(first_commit > 8);
        CHECK(first_commit <= steps - 2);
        CHECK(s.slow_windows == steps / 8);
        CHECK(s.plans_committed >= 1);
        CHECK(s.primary_swaps > 0);
        CHECK(s.replicas_created > 0);
        CHECK(s.slots_transferred > 0);
        CHECK(s.plans_aborted == 0);
    }
    return outputs;
}
} // namespace

void check_live_eplb(const std::filesystem::path& path, std::uint32_t hidden,
                     std::uint32_t intermediate) {
    runtime::register_builtin_models();
    distributed::DistributedDriverConfig cfg;
    cfg.bootstrap_port           = 0;
    cfg.bootstrap_bind_host      = "127.0.0.1";
    cfg.local_device_ids         = {0, 0};
    cfg.worker_binary            = MODEL_TEST_WORKER;
    auto& opt                    = cfg.rank0_options;
    opt.artifact_path            = path;
    opt.enable_vision            = false;
    opt.enable_decode_overlap    = false;
    opt.enable_prefix_cache      = false;
    opt.max_batch_size           = 2;
    opt.max_prefill_tokens       = 64;
    opt.max_context_tokens       = 128;
    opt.memory.kv_cache_budget   = 64U << 20;
    opt.kv_quant                 = model::KvQuantKind::Bf16;
    opt.speculative              = model::SpeculativeKind::Mtp;
    opt.proposal_head            = model::ProposalHeadMode::Main;
    opt.draft_tokens             = 1;
    opt.comm_backend             = "synthetic_loopback";
    opt.moe_backend              = "ep_dense_agrs";
    opt.parallel.dp_size         = 2;
    opt.parallel.ep_size         = 2;
    opt.parallel.rank_device_ids = {0, 0};
    runtime::normalize_model_parallel_config(opt.artifact_path, opt.parallel);
    opt.eplb.mode                = eplb::EplbMode::On;
    opt.memory.expert_cache_auto = true;
    CHECK_THROWS_WITH_AS(
        (void)runtime::load_model_instance(opt),
        doctest::Contains("EPLB cannot be enabled together with CPU MoE host offload"),
        std::invalid_argument);
    opt.memory.expert_cache_auto = false;

    // A deterministic linear test curve makes three co-located hot experts profitable
    // to balance by swapping one primary and replicating another. All route observations,
    // decisions, transfers, and commits still come from the running models.
    Cache cache{std::filesystem::temp_directory_path() /
                ("ninfer-eplb-" + std::to_string(getpid()))};
    opt.eplb.extra_slots_per_rank = 1;
    opt.eplb.fast_window_steps    = 4;
    opt.eplb.slow_window_steps    = 8;
    opt.eplb.max_moves_per_layer  = 3;
    opt.eplb.enable_calibration   = false;
    opt.eplb.calib_cache_dir      = cache.dir;
    eplb::MoeLayerSignature sig;
    sig.hidden_size      = hidden;
    sig.local_inter_size = intermediate;
    sig.global_experts   = 8;
    sig.top_k            = 3;
    sig.slot_bytes       = 6ULL * hidden * intermediate;
    const auto topo      = model::build_topology(opt.parallel);
    const auto key       = models::common::EplbModelHost::calibration_key(
        DeviceContext(0).properties(), topo.rank(0), opt.moe_backend, sig);
    {
        // Exercise the normal cold calibrator and serving-role resolution independently
        // from the deterministic cost curve used below for migration coverage.
        auto cold                         = cfg;
        auto& options                     = cold.rank0_options;
        options.enable_warmup             = false;
        options.serving_role              = ServingRole::DecodeOnly;
        options.eplb.mode                 = eplb::EplbMode::Auto;
        options.eplb.enable_calibration   = true;
        options.eplb.extra_slots_per_rank = -1;
        options.eplb.calib_cache_dir      = cache.dir / "cold";
        distributed::DistributedExecutionDriver driver(cold, runtime::load_model_instance);
        const auto& instance = *driver.local_instance();
        CHECK(instance.descriptor().eplb_enabled);
        CHECK(instance.descriptor().eplb_extra_slots == 0);
        CHECK(instance.eplb_stats().calib_cache_misses == 1);
        CHECK(instance.eplb_stats().calibrated_slot_tax_us > 0.0);
        const auto measured = eplb::load_calibrated_curve(options.eplb.calib_cache_dir, key);
        REQUIRE(measured.has_value());
        MESSAGE(instance.descriptor().architecture << " cold calibration marginal us, n=1 "
                                                   << measured->t_hat.front() << ", n=512 "
                                                   << measured->t_hat.back());
    }
    eplb::CalibratedCurve curve;
    curve.t_hat      = curve.xs;
    curve.n_split    = 8;
    curve.tail_slope = 1;
    REQUIRE(eplb::save_calibrated_curve(cache.dir, key, curve));

    const artifact::Reader reader(path);
    const auto& binding = reader.directory().bindings.at("text/output_head");
    const auto bytes    = reader.read_object(binding.parts.front().object);
    std::vector<std::uint16_t> head(bytes.size() / 2);
    std::memcpy(head.data(), bytes.data(), bytes.size());
    const auto reference = run(cfg, head, false);
    const auto balanced  = run(cfg, head, true);
    double min_cos = 1, max_abs = 0, max_lp = 0;
    for (unsigned i = 0; i < steps; ++i) {
        CAPTURE(i);
        const auto& x = reference[i];
        const auto& y = balanced[i];
        for (std::size_t j = 0; j < x.logprobs.size(); ++j) {
            const double diff = std::abs(x.logprobs[j] - y.logprobs[j]);
            REQUIRE(std::isfinite(diff));
            max_lp = std::max(max_lp, diff);
        }
        REQUIRE(x.logits.size() == 512);
        REQUIRE(y.logits.size() == x.logits.size());
        double xx = 0, yy = 0, xy = 0;
        for (unsigned j = 0; j < x.logits.size(); ++j) {
            const auto a = x.logits[j], b = y.logits[j];
            xx += a * a;
            yy += b * b;
            xy += a * b;
            max_abs = std::max(max_abs, std::abs(a - b));
        }
        const double cosine = xy / std::sqrt(xx * yy);
        REQUIRE(std::isfinite(cosine));
        min_cos = std::min(min_cos, cosine);
    }
    MESSAGE("logits min cosine=" << min_cos << " max absolute error=" << max_abs
                                 << " prefill/decode max top-logprob error=" << max_lp);
    CHECK(min_cos > 0.999);
    CHECK(max_abs < 0.1);
    CHECK(max_lp < 0.1);
}
} // namespace ninfer::test
