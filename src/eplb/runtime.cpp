#include "ninfer/eplb/runtime.h"

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"

#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace ninfer::eplb {
namespace {
using U32           = std::uint32_t;
using Probabilities = std::vector<std::vector<double>>;

// The CPU path keeps the same offsets and pointer stability for injected observations.
struct Storage {
    HostBuffer host;
#if NINFER_HAS_GPU
    DeviceBuffer device;
    PinnedHostBuffer pinned;
#endif
    MemorySpan span{};

    void allocate(DeviceContext* ctx, std::size_t size, bool staging = false) {
#if NINFER_HAS_GPU
        if (ctx) {
            if (staging) {
                pinned = PinnedHostBuffer(size);
                span   = pinned.span();
            } else {
                device = DeviceBuffer(ctx->device_id(), size);
                span   = device.span();
            }
            return;
        }
#else
        (void)ctx;
        (void)staging;
#endif
        host = HostBuffer(size);
        span = host.span();
    }

    template <class T = U32>
    T* data() const {
        return reinterpret_cast<T*>(span.data);
    }
};

void copy(MemorySpan dst, ConstMemorySpan src, [[maybe_unused]] ExecutionView exec) {
#if NINFER_HAS_GPU
    if (dst.kind == MemoryKind::Device || src.kind == MemoryKind::Device) {
        copy_bytes_async(dst, src, exec);
        return;
    }
#endif
    std::memcpy(dst.data, src.data, src.bytes);
}

void clear(MemorySpan span, [[maybe_unused]] ExecutionView exec, int value = 0) {
#if NINFER_HAS_GPU
    if (span.kind == MemoryKind::Device) {
        fill_bytes_async(span, value, exec);
        return;
    }
#endif
    std::memset(span.data, value, span.bytes);
}

struct Window {
    std::vector<std::uint64_t> hits, valid;
    double tokens = 0;
    U32 steps     = 0;

    void reset(U32 experts, U32 layers) {
        hits.assign(experts, 0);
        valid.assign(layers, 0);
        tokens = 0;
        steps  = 0;
    }

    void accumulate(const U32* counts, const U32* observed) {
        for (U32 i = 0; i < hits.size(); ++i) hits[i] += counts[i];
        for (U32 l = 0; l < valid.size(); ++l) valid[l] += observed[l];
    }
};

struct Layer {
    EplbLayerRegistration reg;
    U32 offset = 0;
    EplbLayerPlacement placement;
    CalibratedCurve curve;
    MoeLayerEplbView view;
    Storage meta, headers, owners, staging;
    std::vector<std::int32_t> samples;

    void publish(U32 rank, ExecutionView exec) {
        auto tables              = pack_layer_routing_tables(placement, rank);
        std::size_t offset_bytes = 0;
        auto upload              = [&](MemorySpan dst, const auto& values) {
            const auto src = std::as_bytes(std::span(values));
            if (src.empty()) return;
            auto page = staging.span.subspan(offset_bytes, src.size());
            std::memcpy(page.data, src.data(), src.size());
            copy(dst.subspan(0, src.size()), page, exec);
            offset_bytes += src.size();
        };
        if (!reg.logical_to_physical_dev.empty())
            upload(reg.logical_to_physical_dev, tables.logical_to_physical);
        upload(meta.span, tables.local_replica_meta);
        upload(headers.span, tables.a2a_headers);
        upload(owners.span, tables.a2a_owner_ranks);
        view.epoch = placement.epoch;
    }

    CoactivationTable coactivation(const std::vector<double>& prob) const {
        CoactivationTable result;
        const auto k = reg.signature.top_k;
        if (!k || samples.empty()) return result;
        auto& top = result.top_experts;
        top.resize(prob.size());
        std::iota(top.begin(), top.end(), 0U);
        const auto n = std::min<std::size_t>(top.size(), kCoactTopExperts);
        std::partial_sort(top.begin(), top.begin() + n, top.end(), [&](U32 a, U32 b) {
            return prob[a] == prob[b] ? a < b : prob[a] > prob[b];
        });
        top.resize(n);
        std::vector<U32> pos(prob.size(), kInvalidSlot);
        for (U32 i = 0; i < n; ++i) pos[top[i]] = i;
        result.pair_weights.resize(n * n);
        U32 tokens = 0;
        for (std::size_t off = 0; off + k <= samples.size(); off += k) {
            if (samples[off] < 0) continue;
            ++tokens;
            for (U32 i = 0; i < k; ++i) {
                const auto a = static_cast<U32>(samples[off + i]);
                if (a >= pos.size() || pos[a] >= n) continue;
                for (U32 j = 0; j < i; ++j) {
                    const auto b = static_cast<U32>(samples[off + j]);
                    if (b >= pos.size() || pos[b] >= n || a == b) continue;
                    ++result.pair_weights[pos[a] * n + pos[b]];
                    ++result.pair_weights[pos[b] * n + pos[a]];
                }
            }
        }
        if (tokens)
            for (auto& w : result.pair_weights) w /= tokens;
        return result;
    }
};
} // namespace

struct EplbRuntime::Impl {
    EplbRuntimeConfig cfg;
    comm::CollectiveGroup* group;
    std::unique_ptr<ExpertTransferChannel> channel;
    std::unique_ptr<LayerCurveCalibrator> calibrator;
    DeviceContext* ctx;
    std::vector<Layer> layers;
    U32 experts = 0, sample_width = 0, bank = 0, batch = 0, step_tokens = 0, peak_tokens_seen = 0;
    Storage global, selector, hits, valid, retired_valid, sample, counts_host, tokens_host,
        samples_host;
    Window fast, slow;
    Probabilities ema;
    std::optional<EplbMigrationPlan> pending;
    bool failed = false, ready = false, finalized = false;
    std::uint64_t next_id = 1;
    EplbRuntimeStats stats;
#if NINFER_HAS_GPU
    CompletionEvent complete;
#endif

    Impl(EplbRuntimeConfig config, comm::CollectiveGroup* ep_group,
         std::unique_ptr<ExpertTransferChannel> transfer,
         std::unique_ptr<LayerCurveCalibrator> backend, DeviceContext* device)
        : cfg(std::move(config)), group(ep_group), channel(std::move(transfer)),
          calibrator(std::move(backend)), ctx(device) {
        if (!cfg.ep_size || cfg.ep_rank >= cfg.ep_size || !cfg.config.fast_window_steps ||
            !cfg.config.slow_window_steps ||
            (group && (group->size() != cfg.ep_size || group->rank() != cfg.ep_rank)))
            throw std::invalid_argument("Invalid EPLB group or observation windows");
#if NINFER_HAS_GPU
        if (ctx) complete = CompletionEvent(*ctx);
#else
        if (ctx) throw std::invalid_argument("GPU EPLB requires GPU build");
#endif
    }

    ExecutionView execution(const ExecutionView* exec) const {
#if NINFER_HAS_GPU
        if (ctx && !exec) return ctx->compute_view();
#endif
        return exec ? *exec : ExecutionView{};
    }

    void retire([[maybe_unused]] ExecutionView exec) {
#if NINFER_HAS_GPU
        if (ctx) {
            complete.record(exec);
            complete.synchronize();
        }
#endif
    }

    void collective(comm::Collective op, MemorySpan span, ExecutionView exec) {
        if (group)
            group->enqueue({op, DType::U32, span.bytes / sizeof(U32), comm::Reduction::Sum, 0},
                           span, span, ctx ? &exec : nullptr);
    }

    CalibratedCurve calibrate(const EplbLayerRegistration& reg, ExecutionView exec) {
        CalibratedCurve curve;
        std::exception_ptr failure;
        if (!group || !cfg.ep_rank) {
            try {
                const CalibCacheKey key{
                    cfg.gpu_sku_fingerprint, cfg.ep_size,   cfg.etp_size,
                    cfg.moe_backend_name,    reg.signature, cfg.kernel_build_fingerprint};
                const auto dir = resolve_calib_cache_dir(cfg.config.calib_cache_dir);
                if (auto cached = load_calibrated_curve(dir, key)) {
                    ++stats.calib_cache_hits;
                    curve = *cached;
                } else {
                    ++stats.calib_cache_misses;
                    if (cfg.config.enable_calibration) {
#if NINFER_HAS_GPU
                        if (!calibrator && ctx) calibrator = make_gpu_layer_curve_calibrator(*ctx);
#endif
                        if (!calibrator)
                            throw std::runtime_error("EPLB cache miss without calibrator");
                        curve = calibrator->calibrate(reg, cfg.ep_size);
                        if (!curve.valid()) throw std::runtime_error("Invalid EPLB calibration");
                        (void)save_calibrated_curve(dir, key, curve);
                    }
                }
            } catch (...) {
                failure = std::current_exception();
                curve   = {};
            }
        }
        if (group) {
            // Also broadcast the invalid sentinel on a root error so peers cannot hang in startup.
            static_assert(std::is_trivially_copyable_v<CalibratedCurve>);
            Storage payload, stage;
            payload.allocate(ctx, sizeof(curve));
            stage.allocate(ctx, sizeof(curve), true);
            std::memcpy(stage.span.data, &curve, sizeof(curve));
            copy(payload.span, stage.span, exec);
            collective(comm::Collective::Broadcast, payload.span, exec);
            copy(stage.span, payload.span, exec);
            retire(exec);
            std::memcpy(&curve, stage.span.data, sizeof(curve));
        }
        if (failure) std::rethrow_exception(failure);
        if (!curve.valid() && cfg.config.enable_calibration)
            throw std::runtime_error("EP leader failed EPLB calibration");
        return curve;
    }

    void reset(ExecutionView exec) {
        fast.reset(experts, layers.size());
        slow.reset(experts, layers.size());
        bank = batch = step_tokens = 0;
        ema.clear();
        for (auto& l : layers) l.samples.clear();
        clear(global.span, exec);
        clear(selector.span, exec);
        clear(hits.span, exec);
        clear(valid.span, exec);
        clear(sample.span, exec, -1);
        retire(exec);
        stats.steps_observed = stats.fast_drifts = stats.slow_windows = 0;
        stats.last_drift_cosine                                       = 1;
    }

    void collect(ExecutionView exec) {
        auto inactive = hits.span.subspan(bank * experts * 4, experts * 4);
        bank ^= 1;
        copy(selector.span, tokens_host.span.subspan(tokens_host.span.bytes - 8 + 4 * bank, 4),
             exec);
        collective(comm::Collective::AllReduce, inactive, exec);
        // The kernel indexes a contiguous pair per layer. Gather just the retired
        // column into the flat L-element collective, before the next graph launch.
#if NINFER_HAS_GPU
        if (ctx) {
            const auto offset = 4 * (bank ^ 1);
            copy_rows_async(retired_valid.span, 4,
                            valid.span.subspan(offset, valid.span.bytes - offset), 8, 4,
                            layers.size(), exec);
        } else
#endif
        {
            for (U32 i = 0; i < layers.size(); ++i)
                retired_valid.data()[i] = valid.data()[2 * i + (bank ^ 1)];
        }
        collective(comm::Collective::AllReduce, retired_valid.span, exec);
        if (!cfg.ep_rank) {
            copy(counts_host.span.subspan(0, inactive.bytes), inactive, exec);
            copy(counts_host.span.subspan(inactive.bytes, retired_valid.span.bytes),
                 retired_valid.span, exec);
        }
        clear(inactive, exec);
        clear(valid.span, exec);
    }

    void read_window() {
        if (!cfg.ep_rank) {
            const auto* counts   = counts_host.data();
            const auto* observed = counts + experts;
            for (U32 i = 0; i < layers.size(); ++i) {
                auto& l = layers[i];
                for (U32 j = 0; j < batch; ++j) {
                    const auto* src =
                        samples_host.data<std::int32_t>() + (j * layers.size() + i) * sample_width;
                    l.samples.insert(l.samples.end(), src,
                                     src + kCoactSampleTokens * l.reg.signature.top_k);
                }
            }
            fast.accumulate(counts, observed);
            slow.accumulate(counts, observed);
        }
        batch = 0;
    }

    Probabilities probabilities(const Window& w) const {
        Probabilities result(layers.size());
        for (U32 i = 0; i < layers.size(); ++i) {
            auto& p = result[i];
            p.resize(layers[i].reg.signature.global_experts);
            if (!w.valid[i]) {
                if (!ema.empty()) p = ema[i];
                continue;
            }
            for (U32 e = 0; e < p.size(); ++e)
                p[e] = static_cast<double>(w.hits[layers[i].offset + e]) / w.valid[i];
        }
        return result;
    }

    void propose(EplbAckState& ack, bool is_fast, bool is_slow) {
        const auto& config = cfg.config;
        bool drift         = false;
        Probabilities recent;
        if (is_fast && !ema.empty()) {
            recent = probabilities(fast);
            // Subtract exact finite-sample Poisson shot-noise variance (sum(p) / N) from ||recent||^2
            // so low-batch Decode windows on large-E models do not trigger false drift alarms.
            const std::size_t begin = layers.size() / 3;
            std::size_t signal_layers = 0;
            double cos_sum            = 0.0;
            for (std::size_t i = begin; i < layers.size(); ++i) {
                if (!fast.valid[i]) continue;
                const auto& a = ema[i];
                const auto& b = recent[i];
                double aa = 0.0, bb = 0.0, dot = 0.0, sum_b = 0.0;
                for (std::size_t e = 0; e < a.size(); ++e) {
                    aa += a[e] * a[e];
                    bb += b[e] * b[e];
                    dot += a[e] * b[e];
                    sum_b += b[e];
                }
                const double noise_var = sum_b / static_cast<double>(fast.valid[i]);
                if (bb <= 2.0 * noise_var) continue;
                const double bb_clean = std::max(1e-12, bb - noise_var);
                const double c =
                    (aa > 0.0) ? std::min(1.0, dot / std::sqrt(aa * bb_clean)) : 0.0;
                cos_sum += c;
                ++signal_layers;
            }
            const std::size_t back_count = layers.size() - begin;
            if (signal_layers * 2 >= std::max<std::size_t>(1, back_count)) {
                stats.last_drift_cosine = cos_sum / static_cast<double>(signal_layers);
                drift                   = stats.last_drift_cosine < config.drift_cosine_threshold;
                if (drift) ++stats.fast_drifts;
            }
        }
        if (!drift && !is_slow) return;
        const auto& w = drift ? fast : slow;
        if (!drift) recent = probabilities(w);
        const auto alpha = drift ? config.ema_alpha_drift : config.ema_alpha_slow;
        if (ema.empty())
            ema = recent;
        else
            for (U32 i = 0; i < layers.size(); ++i)
                for (U32 e = 0; e < ema[i].size(); ++e)
                    ema[i][e] += alpha * (recent[i][e] - ema[i][e]);

        IncrementalPlanOptions opts;
        opts.pool_mode               = config.resolve_pool_mode(cfg.serving_role);
        opts.allow_replication       = opts.pool_mode != EplbPoolMode::PdDecode;
        opts.peak_tokens_for_unified = std::max(4096., static_cast<double>(peak_tokens_seen));
        opts.max_moves               = config.max_moves_per_layer;
        opts.amort_horizon = config.amort_horizon_steps;
        const bool remote =
            cfg.has_cross_node_peers || (channel && channel->has_cross_node_peers());
        opts.roi_factor = config.roi_factor > 0 ? config.roi_factor : (remote ? 3. : 2.);
        opts.slot_tax_us =
            config.slot_tax_us_override > 0 ? config.slot_tax_us_override : (remote ? 500. : 40.);
        const double tokens = w.tokens / w.steps;
        for (U32 i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];
            if (!pending && channel && w.valid[i] && tokens > 0 && l.curve.valid()) {
                auto plan =
                    plan_incremental_bounded(l.placement, l.curve, ema[i], tokens, opts,
                                             l.coactivation(ema[i]), next_id, cfg.ep_group_id);
                if (plan.accepted && (!ack.has_proposed_plan ||
                                      plan.pure_gain_us > ack.proposed_plan.expected_gain_us)) {
                    ack.proposed_plan     = std::move(plan.plan);
                    ack.has_proposed_plan = true;
                }
            }
            l.samples.clear();
        }
        if (ack.has_proposed_plan) {
            ++stats.plans_proposed;
            ++next_id;
        }
    }

    Layer& find_layer(U32 id) {
        auto it = std::ranges::find_if(layers, [&](const auto& l) { return l.reg.layer_id == id; });
        if (it == layers.end()) throw std::invalid_argument("Unknown EPLB layer");
        return *it;
    }

    void directive(const EplbStepDirective& d, ExecutionView exec) {
        if (d.ep_group_id != cfg.ep_group_id) return;
        if (d.has_launch_plan) {
            if (pending || !d.launch_plan_id || d.launch_plan_id != d.launch_plan.plan_id ||
                d.launch_plan.ep_group_id != cfg.ep_group_id)
                throw std::logic_error("Inconsistent EPLB launch");
            pending = d.launch_plan;
            ready   = false;
            failed  = !channel ||
                     find_layer(pending->layer_id).placement.epoch + 1 != pending->target_epoch;
            if (!failed) failed = !channel->submit_plan(*pending);
        } else if (d.abort_plan_id) {
            if (!pending || pending->plan_id != d.abort_plan_id)
                throw std::logic_error("Unexpected EPLB abort");
            if (channel) channel->abort_plan(d.abort_plan_id);
            pending.reset();
            ++stats.plans_aborted;
        } else if (d.commit_plan_id) {
            if (!pending || pending->plan_id != d.commit_plan_id || failed || !ready)
                throw std::logic_error("Unexpected EPLB commit");
            auto& l = find_layer(pending->layer_id);
            channel->wait_unpack_on_compute(pending->plan_id, exec);
            auto& p               = l.placement;
            p.epoch               = pending->target_epoch;
            p.expert_owners       = std::move(pending->next_expert_owners);
            p.expert_t_wake       = std::move(pending->next_expert_t_wake);
            p.rank_slot_to_expert = std::move(pending->next_rank_slot_to_expert);
            l.publish(cfg.ep_rank, exec);
            stats.slots_transferred += pending->transfer_slots;
            for (const auto& m : pending->moves) {
                switch (m.kind) {
                case EplbMoveKind::SwapPrimary: ++stats.primary_swaps; break;
                case EplbMoveKind::Replicate: ++stats.replicas_created; break;
                case EplbMoveKind::EvictReplica: ++stats.replicas_evicted; break;
                }
            }
            const auto committed_id    = pending->plan_id;
            const auto committed_layer = pending->layer_id;
            const auto committed_epoch = pending->target_epoch;
            const auto committed_slots = pending->transfer_slots;
            const auto committed_gain  = pending->expected_gain_us;
            pending.reset();
            ++stats.plans_committed;
            if (!cfg.ep_rank) {
                char cbuf[192];
                std::snprintf(cbuf, sizeof(cbuf),
                              "eplb_commit plan_id=%llu layer=%u epoch=%llu slots=%u gain_us=%.2f",
                              static_cast<unsigned long long>(committed_id), committed_layer,
                              static_cast<unsigned long long>(committed_epoch), committed_slots,
                              committed_gain);
                log::info("eplb", cbuf);
            }
        }
    }
};

EplbRuntime::EplbRuntime(EplbRuntimeConfig cfg, comm::CollectiveGroup* group,
                         std::unique_ptr<ExpertTransferChannel> channel,
                         std::unique_ptr<LayerCurveCalibrator> calibrator, DeviceContext* device)
    : impl_(std::make_unique<Impl>(std::move(cfg), group, std::move(channel), std::move(calibrator),
                                   device)) {}

EplbRuntime::~EplbRuntime() = default;

U32 EplbRuntime::register_layer(EplbLayerRegistration reg) {
    auto& s = *impl_;
    if (s.finalized) throw std::logic_error("EPLB registration after finalize");
    const auto& sig = reg.signature;
    if (sig.gate_up_layout == QuantLayout::Csf32 || sig.down_layout == QuantLayout::Csf32)
        throw std::invalid_argument("EPLB requires fixed-stride experts, got Csf32");
    if (!sig.global_experts || sig.top_k > sig.global_experts ||
        std::ranges::any_of(s.layers,
                            [&](const auto& l) { return l.reg.layer_id == reg.layer_id; }))
        throw std::invalid_argument("Invalid or duplicate EPLB layer");
    Layer l;
    l.offset        = s.experts;
    l.placement     = make_initial_placement(reg.layer_id, sig.global_experts, s.cfg.ep_size,
                                             s.cfg.config.resolved_extra_slots(s.cfg.serving_role));
    const auto rank = s.cfg.ep_rank;
    if (!reg.initial_logical_to_physical.empty() &&
        reg.initial_logical_to_physical !=
            pack_layer_routing_tables(l.placement, rank).logical_to_physical)
        throw std::invalid_argument("Initial mapping does not match EPLB sharding");
    if (s.ctx && (!sig.top_k || !reg.slot_payload.valid() ||
                  reg.slot_payload.slot_count < l.placement.rank_slot_to_expert[rank].size() ||
                  reg.logical_to_physical_dev.bytes < sig.global_experts * 4 ||
                  reg.logical_to_physical_dev.kind != MemoryKind::Device))
        throw std::invalid_argument("Incomplete EPLB device layer");
    if (s.channel) s.channel->register_layer(reg.layer_id, reg.slot_payload);
    s.experts += sig.global_experts;
    s.sample_width = std::max(s.sample_width, kCoactSampleTokens * sig.top_k);
    l.reg          = std::move(reg);
    s.layers.push_back(std::move(l));
    return s.layers.size() - 1;
}

void EplbRuntime::finalize_and_calibrate(const ExecutionView* init) {
    auto& s = *impl_;
    if (s.finalized || !layer_count()) throw std::logic_error("Invalid EPLB finalization");
    const auto exec    = s.execution(init);
    const auto& config = s.cfg.config;
    const auto window  = std::min(config.fast_window_steps, config.slow_window_steps);
    const auto n       = layer_count();
    s.global.allocate(s.ctx, 4);
    s.selector.allocate(s.ctx, 4);
    s.hits.allocate(s.ctx, s.experts * 8);
    s.valid.allocate(s.ctx, n * 8);
    s.retired_valid.allocate(s.ctx, n * 4);
    s.sample_width = std::max(s.sample_width, 1U);
    s.sample.allocate(s.ctx, n * s.sample_width * 4);
    s.tokens_host.allocate(s.ctx, (window + 2) * 4, true);
    s.tokens_host.data()[window]     = 0;
    s.tokens_host.data()[window + 1] = 1;
    if (!s.cfg.ep_rank) {
        s.samples_host.allocate(s.ctx, window * s.sample.span.bytes, true);
        s.counts_host.allocate(s.ctx, s.experts * 4 + n * 4, true);
    }
    for (auto it = s.layers.begin(); it != s.layers.end(); ++it) {
        auto& l             = *it;
        const auto& sig     = l.reg.signature;
        const auto e        = sig.global_experts;
        const auto capacity = e + s.cfg.ep_size * l.placement.extra_slots_per_rank;
        l.meta.allocate(s.ctx, e * 4);
        l.headers.allocate(s.ctx, e * sizeof(EplbA2aHeader));
        l.owners.allocate(s.ctx, capacity * 2);
        l.staging.allocate(s.ctx, e * 16 + capacity * 2, true);
        l.view = {l.meta.data(),
                  l.headers.data<EplbA2aHeader>(),
                  l.owners.data<std::uint16_t>(),
                  s.global.data(),
                  e,
                  capacity,
                  0,
                  s.cfg.device_id};
        // Cache-only mode skips probes. A missing curve leaves observation and incoming
        // directives functional, but cannot authorize migrations for this signature.
        if (config.enable_calibration || !config.calib_cache_dir.empty()) {
            auto match = std::find_if(s.layers.begin(), it, [&](const Layer& other) {
                return other.reg.signature == sig;
            });
            l.curve    = match == it ? s.calibrate(l.reg, exec) : match->curve;
        }
        l.publish(s.cfg.ep_rank, exec);
    }
    s.reset(exec);
    s.finalized = true;
}

const MoeLayerEplbView* EplbRuntime::layer_view(U32 id) const noexcept {
    return impl_->finalized && id < layer_count() ? &impl_->layers[id].view : nullptr;
}

ops::MoeHitCounter EplbRuntime::hit_counter(U32 id) const noexcept {
    auto& s = *impl_;
    if (!s.finalized || id >= layer_count()) return {};
    return {s.hits.data() + s.layers[id].offset,
            s.selector.data(),
            s.experts,
            s.valid.data() + 2 * id,
            s.cfg.ep_rank ? nullptr : s.sample.data<std::int32_t>() + id * s.sample_width,
            s.cfg.ep_rank ? 0 : kCoactSampleTokens};
}

const U32* EplbRuntime::global_active_tokens_dev() const noexcept { return impl_->global.data(); }

void EplbRuntime::on_step_begin(std::uint64_t, U32 tokens,
                                std::span<const EplbStepDirective> directives,
                                const ExecutionView* compute) {
    auto& s                       = *impl_;
    const auto exec               = s.execution(compute);
    s.step_tokens                 = tokens;
    s.peak_tokens_seen            = std::max(s.peak_tokens_seen, tokens);
    s.tokens_host.data()[s.batch] = tokens;
    copy(s.global.span, s.tokens_host.span.subspan(4 * s.batch, 4), exec);
    for (const auto& d : directives) s.directive(d, exec);
}

EplbAckState EplbRuntime::on_step_end(std::uint64_t, const ExecutionView* compute,
                                      bool* window_pending) {
    auto& s = *impl_;
    EplbAckState ack;
    ack.active      = true;
    ack.ep_group_id = s.cfg.ep_group_id;
    if (s.channel) s.channel->step_budget_advance();
    if (s.pending) {
        const auto id = s.pending->plan_id;
        if (!s.failed) {
            const auto status = s.channel->poll_status(id);
            s.failed          = status == TransferJobStatus::Failed;
            s.ready           = s.ready || status == TransferJobStatus::Ready;
        }
        if (s.failed)
            ack.failed_plan_id = id;
        else if (s.ready)
            ack.ready_plan_id = id;
    }
    const auto exec = s.execution(compute);
    if (!s.cfg.ep_rank) {
        const auto size = s.sample.span.bytes;
        copy(s.samples_host.span.subspan(s.batch * size, size), s.sample.span, exec);
        clear(s.sample.span, exec, -1);
    }
    ++s.batch;
    ++s.stats.steps_observed;
    s.fast.tokens += s.step_tokens;
    s.slow.tokens += s.step_tokens;
    const bool is_fast = ++s.fast.steps == s.cfg.config.fast_window_steps;
    const bool is_slow = ++s.slow.steps == s.cfg.config.slow_window_steps;
    if (window_pending) *window_pending = is_fast || is_slow;
    if (is_fast || is_slow) {
        s.collect(exec);
        if (!window_pending) {
            s.retire(exec);
            finish_window(ack);
        }
    }
    return ack;
}

void EplbRuntime::finish_window(EplbAckState& ack) {
    auto& s = *impl_;
    s.read_window();
    const bool is_fast = s.fast.steps == s.cfg.config.fast_window_steps;
    const bool is_slow = s.slow.steps == s.cfg.config.slow_window_steps;
    if (is_slow) ++s.stats.slow_windows;
    if (!s.cfg.ep_rank) s.propose(ack, is_fast, is_slow);
    if (is_fast) s.fast.reset(s.experts, layer_count());
    if (is_slow) s.slow.reset(s.experts, layer_count());
}

void EplbRuntime::reset_observations_after_warmup(const ExecutionView* exec) {
    impl_->reset(impl_->execution(exec));
}

void EplbRuntime::quiesce_transfers() noexcept {
    if (impl_ && impl_->channel) impl_->channel->quiesce_imports();
}

void EplbRuntime::inject_observed_step_for_test(
    std::span<const std::vector<U32>> hits, std::span<const U32> valid, U32 tokens,
    std::span<const std::vector<std::int32_t>> samples) {
    auto& s = *impl_;
    if (s.ctx || !s.finalized || hits.size() != layer_count() || valid.size() != hits.size() ||
        (!samples.empty() && samples.size() != hits.size()))
        throw std::invalid_argument("Invalid EPLB test observations");
    s.step_tokens = tokens;
    for (U32 i = 0; i < hits.size(); ++i) {
        auto counter = hit_counter(i);
        if (hits[i].size() != s.layers[i].reg.signature.global_experts)
            throw std::invalid_argument("Wrong EPLB hit vector size");
        for (U32 e = 0; e < hits[i].size(); ++e) counter.base[s.bank * s.experts + e] += hits[i][e];
        counter.valid_token_count[s.bank] += valid[i];
        if (!samples.empty() && counter.coact_sample_dev) {
            if (samples[i].size() > s.sample_width)
                throw std::invalid_argument("Too many EPLB samples");
            std::ranges::copy(samples[i], counter.coact_sample_dev);
        }
    }
}

U32 EplbRuntime::layer_count() const noexcept { return impl_->layers.size(); }

U32 EplbRuntime::ep_group_id() const noexcept { return impl_->cfg.ep_group_id; }

const EplbLayerPlacement& EplbRuntime::placement(U32 id) const {
    return impl_->layers.at(id).placement;
}

const CalibratedCurve& EplbRuntime::curve(U32 id) const { return impl_->layers.at(id).curve; }

EplbRuntimeStats EplbRuntime::stats() const noexcept { return impl_->stats; }
} // namespace ninfer::eplb
