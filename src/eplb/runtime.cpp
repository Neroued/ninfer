#include "ninfer/eplb/runtime.h"

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace ninfer::eplb {
namespace {
using U32                             = std::uint32_t;
using Probabilities                   = std::vector<std::vector<double>>;
inline constexpr U32 kCoactSnapshots  = 8U;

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

struct StepCounters {
    std::array<std::uint64_t, 2> tokens{};
    std::array<U32, 2> steps{};

    bool observe(U32 bank, U32 count, U32 limit, std::uint64_t budget) {
        tokens[bank] += count;
        ++steps[bank];
        const auto n = steps[0] + steps[1];
        return n == limit || (budget && n >= 4 && tokens[0] + tokens[1] >= budget);
    }
};

struct PendingWindow {
    U32 slot     = 0;
    bool is_fast = false;
    bool is_slow = false;
    StepCounters fast_c{}, slow_c{};
};

struct Window {
    std::vector<std::uint64_t> hits, valid;

    void reset(U32 experts, U32 layers) {
        hits.assign(experts, 0);
        valid.assign(layers, 0);
    }

    void accumulate(const U32* counts, const U32* observed) {
        for (U32 i = 0; i < hits.size(); ++i) hits[i] += counts[i];
        for (U32 l = 0; l < valid.size(); ++l) valid[l] += observed[2 * l];
    }
};

struct Regime {
    Window fast, slow;
    Probabilities ema;
    std::vector<double> layer_tokens;
};

CoactivationTable build_coactivation(U32 k, std::span<const std::int32_t> samples,
                                     std::span<const double> prob) {
    CoactivationTable result;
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

struct PlannerLayerInput {
    std::shared_ptr<const EplbLayerPlacement> placement;
    const CalibratedCurve* curve = nullptr;
    std::size_t prob_offset      = 0;
    std::size_t prob_count       = 0;
    std::vector<std::int32_t> samples;
    U32 top_k = 0;
    double tokens = 0, secondary_tokens = 0, secondary_weight = 0;
    std::size_t secondary_offset = 0;
};

struct PlannerJob {
    std::vector<PlannerLayerInput> layers;
    std::vector<double> all_probs, secondary_probs;
    IncrementalPlanOptions opts{};
    U32 ep_group_id = 0;
};

std::vector<EplbMigrationPlan> run_planner_job(const PlannerJob& job) {
    std::vector<EplbMigrationPlan> plans;
    for (const auto& l : job.layers) {
        auto opts             = job.opts;
        opts.secondary_tokens = l.secondary_tokens;
        opts.secondary_weight = l.secondary_weight;
        const auto probs = std::span(job.all_probs).subspan(l.prob_offset, l.prob_count);
        if (l.secondary_tokens > 0)
            opts.secondary_probs =
                std::span(job.secondary_probs).subspan(l.secondary_offset, l.prob_count);
        auto plan = plan_incremental_bounded(*l.placement, *l.curve, probs, l.tokens, opts,
                                             build_coactivation(l.top_k, l.samples, probs), 1ULL,
                                             job.ep_group_id);
        if (plan.accepted) plans.push_back(std::move(plan.plan));
    }
    std::stable_sort(plans.begin(), plans.end(), [](const auto& a, const auto& b) {
        return a.expected_gain_us > b.expected_gain_us;
    });
    return plans;
}

struct Layer {
    EplbLayerRegistration reg;
    U32 offset = 0;
    EplbLayerPlacement placement;
    std::shared_ptr<const EplbLayerPlacement> placement_snap;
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
};
} // namespace

struct EplbRuntime::Impl {
    EplbRuntimeConfig cfg;
    comm::CollectiveGroup* group;
    std::unique_ptr<ExpertTransferChannel> channel;
    std::unique_ptr<LayerCurveCalibrator> calibrator;
    DeviceContext* ctx;
    std::vector<Layer> layers;
    U32 experts = 0, bank_stride = 0, sample_width = 0, bank = 0, batch = 0, snap_count = 0,
        step_tokens = 0, peak_tokens_seen = 0, readback_slot = 0, token_ring_pos = 0,
        last_uploaded_tokens = UINT32_MAX, calib_exchange_seq = 0, awaiting_launch_steps = 0;
    double regime_split_tokens    = 0.0;
    double calibrated_slot_tax_us = 0.0;
    Storage global, hits, sample, sample_ring, sample_gathered, tokens_host;
    std::array<Storage, 2> counts_host, samples_host;
    std::array<Regime, 2> regimes;
    U32 regime_count = 1;
    std::optional<double> prefill_fraction;
    StepCounters fast_live, slow_live;
    std::deque<PendingWindow> pending_windows;
    std::optional<EplbMigrationPlan> pending;
    bool failed = false, ready = false, finalized = false;
    std::uint64_t next_id = 1;
    // Engine thread only. Publish the twelve counters and two doubles as atomic words.
    EplbRuntimeStats stats;
    using StatsWords = std::array<std::uint64_t, 14>;
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    std::atomic<std::uint64_t> stats_seq{0};
    std::array<std::atomic<std::uint64_t>, 14> published_stats{};

    void publish_stats() noexcept {
        const auto words = std::bit_cast<StatsWords>(stats);
        const auto seq   = stats_seq.load(std::memory_order_relaxed);
        stats_seq.store(seq + 1, std::memory_order_release);
        // If a reader sees any new word, its acquire fence must also see the odd marker.
        std::atomic_thread_fence(std::memory_order_release);
        for (std::size_t i = 0; i < words.size(); ++i)
            published_stats[i].store(words[i], std::memory_order_relaxed);
        stats_seq.store(seq + 2, std::memory_order_release);
    }

    // Rank-0 asynchronous CPU planner thread (GPU runtime only) keeps 48+ layer
    // planning completely off the step dispatch critical path.
    std::mutex plan_mu;
    std::condition_variable plan_cv;
    std::thread planner_thread;
    bool stop_planner = false;
    std::optional<PlannerJob> queued_job;
    std::deque<EplbMigrationPlan> ready_queue;
    std::atomic<bool> has_ready_plans{false};
#if NINFER_HAS_GPU
    CompletionEvent complete;
#endif

    ~Impl() {
        if (planner_thread.joinable()) {
            {
                std::lock_guard lock(plan_mu);
                stop_planner = true;
                queued_job.reset();
            }
            plan_cv.notify_all();
            planner_thread.join();
        }
    }

    void start_async_planner() {
        if (!ctx || cfg.ep_rank != 0U || planner_thread.joinable()) return;
        planner_thread = std::thread([this] {
            while (true) {
                std::optional<PlannerJob> job;
                {
                    std::unique_lock lock(plan_mu);
                    plan_cv.wait(lock, [&] { return stop_planner || queued_job.has_value(); });
                    if (stop_planner) return;
                    job = std::move(queued_job);
                    queued_job.reset();
                }
                const auto t0 = std::chrono::steady_clock::now();
                auto plans    = run_planner_job(*job);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
                if (log::level() <= log::Level::Debug) {
                    char buf[128];
                    std::snprintf(buf, sizeof(buf),
                                  "eplb_async_plan layers=%zu ms=%.2f accepted=%zu",
                                  job->layers.size(), ms, plans.size());
                    log::debug("eplb", buf);
                }
                publish_plans(std::move(plans));
            }
        });
    }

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
        publish_stats();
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

    void collective_allgather(ConstMemorySpan src, MemorySpan dst, ExecutionView exec) {
        if (group)
            group->enqueue({comm::Collective::AllGather, DType::U32, src.bytes / sizeof(U32),
                            comm::Reduction::Sum, 0},
                           src, dst, ctx ? &exec : nullptr);
    }

    double calibrate_transfer_tax(std::size_t max_slot_bytes, ExecutionView exec) {
        if (!channel || !max_slot_bytes) return 0.0;
        return channel->warmup_and_measure_slot_tax_us(max_slot_bytes, ctx ? &exec : nullptr);
    }

    CalibratedCurve calibrate(const EplbLayerRegistration& reg, ExecutionView exec) {
        CalibratedCurve curve;
        std::exception_ptr failure;
        const bool host_bcast = cfg.endpoint_exchange && cfg.ep_size > 1U;
        const U32 exchange_id = 0x50000000U | ((cfg.ep_group_id & 0xFFFFU) << 12) |
                                ((calib_exchange_seq++ & 0x7FFU) << 1);
        if (host_bcast) {
            // Quiesce all peer ranks on host before rank 0 times GPU 0 so no peer
            // setup or device collective spin-polling perturbs calibration latency.
            (void)cfg.endpoint_exchange(exchange_id, cfg.ep_size, cfg.ep_rank, {}, 120000);
        }
        if (cfg.ep_rank == 0U || (!host_bcast && !group)) {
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
        static_assert(std::is_trivially_copyable_v<CalibratedCurve>);
        if (host_bcast) {
            // Broadcast over the host bootstrap channel (peers sleep in poll() with
            // zero GPU/PCIe noise). Also sends the invalid sentinel on root failure.
            const auto local_bytes =
                !cfg.ep_rank ? std::as_bytes(std::span(&curve, 1)) : std::span<const std::byte>{};
            const auto all =
                cfg.endpoint_exchange(exchange_id | 1U, cfg.ep_size, cfg.ep_rank, local_bytes, 120000);
            if (all.empty() || all[0].size() != sizeof(curve))
                throw std::runtime_error("EPLB calibration broadcast size mismatch");
            std::memcpy(&curve, all[0].data(), sizeof(curve));
        } else if (group) {
            // Fallback for unit tests with a mock CollectiveGroup and no host exchange.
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
        for (auto& regime : regimes) {
            regime.fast.reset(experts, layers.size());
            regime.slow.reset(experts, layers.size());
            regime.ema.clear();
            regime.layer_tokens.assign(layers.size(), 0);
        }
        prefill_fraction.reset();
        peak_tokens_seen = 0;
        fast_live = {};
        slow_live = {};
        pending_windows.clear();
        {
            std::lock_guard lock(plan_mu);
            queued_job.reset();
            ready_queue.clear();
            has_ready_plans.store(false, std::memory_order_release);
        }
        bank = batch = snap_count = step_tokens = readback_slot = token_ring_pos =
            awaiting_launch_steps                                                = 0;
        last_uploaded_tokens                                                     = UINT32_MAX;
        for (auto& l : layers) l.samples.clear();
        clear(global.span, exec);
        clear(hits.span, exec);
        clear(sample.span, exec, -1);
        clear(sample_ring.span, exec, -1);
        retire(exec);
        stats.steps_observed = stats.fast_drifts = stats.slow_windows = 0;
        stats.last_drift_cosine                                       = 1;
        publish_stats();
    }

    void collect(ExecutionView exec, U32 slot = 0U) {
        // Per-regime hit banks followed by interleaved valid counts. Stream order
        // retires both banks together before the next replay writes either bank.
        collective(comm::Collective::AllReduce, hits.span, exec);
        const bool gather_samples = group != nullptr && cfg.ep_size > 1U;
        if (gather_samples) {
            collective_allgather(sample_ring.span, sample_gathered.span, exec);
        }
        if (!cfg.ep_rank) {
            auto& ch = counts_host[slot];
            auto& sh = samples_host[slot];
            copy(ch.span, hits.span, exec);
            copy(sh.span, gather_samples ? sample_gathered.span : sample_ring.span, exec);
        }
        clear(hits.span, exec);
        clear(sample_ring.span, exec, -1);
    }

    void read_window(U32 slot) {
        if (!cfg.ep_rank) {
            const auto* counts    = counts_host[slot].data();
            const auto* observed  = counts + regime_count * bank_stride;
            const U32 ranks       = (group != nullptr && cfg.ep_size > 1U) ? cfg.ep_size : 1U;
            const U32 per_rank_el = static_cast<U32>(sample_ring.span.bytes / sizeof(std::int32_t));
            const U32 snap_el     = static_cast<U32>(layers.size()) * sample_width;
            for (U32 r = 0; r < ranks; ++r) {
                const auto* rank_base = samples_host[slot].data<std::int32_t>() + r * per_rank_el;
                for (U32 j = 0; j < kCoactSnapshots; ++j) {
                    const auto* snap_base = rank_base + j * snap_el;
                    for (U32 i = 0; i < layers.size(); ++i) {
                        auto& l             = layers[i];
                        const auto* src     = snap_base + i * sample_width;
                        const std::size_t n = kCoactSampleTokens * l.reg.signature.top_k;
                        l.samples.insert(l.samples.end(), src, src + n);
                        const std::size_t cap = std::size_t{2} * kCoactSnapshots * ranks * n;
                        if (l.samples.size() > cap) {
                            l.samples.erase(l.samples.begin(),
                                            l.samples.begin() + (l.samples.size() - cap));
                        }
                    }
                }
            }
            for (U32 i = 0; i < regime_count; ++i) {
                regimes[i].fast.accumulate(counts + i * bank_stride, observed + i);
                regimes[i].slow.accumulate(counts + i * bank_stride, observed + i);
            }
        }
    }

    Probabilities probabilities(const Window& w, const Probabilities& ema) const {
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

    void publish_plans(std::vector<EplbMigrationPlan> plans) {
        // Allocate and retire the per-layer routing tables off the dispatch lock.
        std::deque<EplbMigrationPlan> next(std::make_move_iterator(plans.begin()),
                                           std::make_move_iterator(plans.end()));
        std::lock_guard lock(plan_mu);
        ready_queue.swap(next);
        has_ready_plans.store(!ready_queue.empty(), std::memory_order_release);
    }

    void propose_next(EplbAckState& ack) {
        if (pending || ack.has_proposed_plan || !has_ready_plans.load(std::memory_order_acquire))
            return;
        // Avoid popping a second queued layer while a pipelined in-flight step waits
        // for the coordinator to echo LaunchPlan for the first proposal.
        if (awaiting_launch_steps > 0U) {
            if (awaiting_launch_steps < 32U) {
                ++awaiting_launch_steps;
                return;
            }
            awaiting_launch_steps = 0U;
        }
        std::lock_guard lock(plan_mu);
        while (!ready_queue.empty()) {
            auto plan = std::move(ready_queue.front());
            ready_queue.pop_front();
            if (find_layer(plan.layer_id).placement.epoch + 1 != plan.target_epoch) continue;
            plan.plan_id          = next_id++;
            ack.proposed_plan     = std::move(plan);
            ack.has_proposed_plan = true;
            awaiting_launch_steps = 1U;
            ++stats.plans_proposed;
            break;
        }
        has_ready_plans.store(!ready_queue.empty(), std::memory_order_release);
    }

    bool update_regime(U32 index, const PendingWindow& pw) {
        auto& regime       = regimes[index];
        auto& ema          = regime.ema;
        const auto& fast   = regime.fast;
        const auto& config = cfg.config;
        bool drift         = false;
        Probabilities recent;
        if (pw.is_fast && pw.fast_c.steps[index] && !ema.empty()) {
            recent = probabilities(fast, ema);
            // Subtract exact finite-sample Poisson shot-noise variance (sum(p) / N) from ||recent||^2
            // so low-batch Decode windows on large-E models do not trigger false drift alarms.
            const std::size_t begin = layers.size() / 3;
            std::size_t signal_layers = 0;
            double cos_sum            = 0.0;
            for (std::size_t i = begin; i < layers.size(); ++i) {
                if (!fast.valid[i] || !regime.layer_tokens[i]) continue;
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
        const auto& counts = drift ? pw.fast_c : pw.slow_c;
        if ((!drift && !pw.is_slow) || !counts.steps[index]) return drift;
        const auto& w = drift ? fast : regime.slow;
        if (std::ranges::none_of(w.valid, [](auto n) { return n != 0; })) return drift;
        if (!drift) recent = probabilities(w, ema);
        const auto alpha = drift ? config.ema_alpha_drift : config.ema_alpha_slow;
        if (ema.empty()) ema.resize(layers.size());
        for (U32 i = 0; i < layers.size(); ++i) {
            if (!regime.layer_tokens[i])
                ema[i] = std::move(recent[i]);
            else if (w.valid[i])
                for (U32 e = 0; e < ema[i].size(); ++e)
                    ema[i][e] += alpha * (recent[i][e] - ema[i][e]);
            // A grouped/repeated layer can report more observations than the invocation
            // size. Normalize its distribution by all hits, cap work at the actual step.
            if (w.valid[i])
                regime.layer_tokens[i] =
                    static_cast<double>(std::min<std::uint64_t>(w.valid[i], counts.tokens[index])) /
                    counts.steps[index];
        }
        return drift;
    }

    void plan_window(const PendingWindow& pw) {
        const auto& config = cfg.config;
        bool drift         = false;
        for (U32 i = 0; i < regime_count; ++i) drift |= update_regime(i, pw);
        if (!drift && !pw.is_slow) return;
        // Smooth the fraction of steps independently of routing probabilities.
        // A pure Prefill window should not erase the Decode distribution or vice versa.
        const auto& steps     = drift ? pw.fast_c.steps : pw.slow_c.steps;
        const double fraction = static_cast<double>(steps[1]) / (steps[0] + steps[1]);
        const double alpha    = drift ? config.ema_alpha_drift : config.ema_alpha_slow;
        prefill_fraction      = prefill_fraction
                                    ? *prefill_fraction + alpha * (fraction - *prefill_fraction)
                                    : fraction;
        if (!channel) return;
        PlannerJob job;
        job.ep_group_id              = cfg.ep_group_id;
        auto& opts                   = job.opts;
        opts.pool_mode               = config.resolve_pool_mode(cfg.serving_role);
        opts.allow_replication       = config.resolved_extra_slots(cfg.serving_role) > 0;
        opts.peak_tokens_for_unified = peak_tokens_seen;
        opts.max_moves               = config.max_moves_per_layer ? config.max_moves_per_layer
                                                                  : cfg.ep_size * opts.max_parallel_rounds;
        opts.amort_horizon           = config.amort_horizon_steps;
        const bool remote            = cfg.has_cross_node_peers || channel->has_cross_node_peers();
        opts.min_relative_gain       = remote ? .025 : .0075;
        opts.roi_factor = config.roi_factor > 0 ? config.roi_factor : (remote ? 3. : 2.);
        const double default_tax     = config.enable_calibration && calibrated_slot_tax_us > 0.0
                                           ? calibrated_slot_tax_us
                                           : (remote ? 500. : 40.);
        opts.slot_tax_us = config.slot_tax_us_override > 0 ? config.slot_tax_us_override : default_tax;
        job.layers.reserve(layers.size());
        job.all_probs.reserve(experts);
        for (U32 i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];
            const bool high = !regimes[0].layer_tokens[i] ||
                              (regimes[1].layer_tokens[i] && *prefill_fraction > .5);
            const auto& primary   = regimes[high];
            const auto& secondary = regimes[!high];
            if (l.curve.valid() && primary.layer_tokens[i] &&
                (regimes[0].slow.valid[i] || regimes[1].slow.valid[i])) {
                const auto& p         = primary.ema[i];
                const auto off = job.all_probs.size();
                const auto second_off = job.secondary_probs.size();
                job.all_probs.insert(job.all_probs.end(), p.begin(), p.end());
                double weight = 0;
                if (secondary.layer_tokens[i]) {
                    const auto& p2 = secondary.ema[i];
                    job.secondary_probs.insert(job.secondary_probs.end(), p2.begin(), p2.end());
                    weight = high ? 1. - *prefill_fraction : *prefill_fraction;
                }
                job.layers.push_back({l.placement_snap, &l.curve, off, p.size(),
                                      std::move(l.samples), l.reg.signature.top_k,
                                      primary.layer_tokens[i], secondary.layer_tokens[i], weight,
                                      second_off});
            }
            l.samples.clear();
        }
        if (planner_thread.joinable()) {
            std::lock_guard lock(plan_mu);
            queued_job = std::move(job);
            plan_cv.notify_one();
        } else {
            publish_plans(run_planner_job(job));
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
            awaiting_launch_steps = 0U;
            pending               = d.launch_plan;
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
            publish_stats();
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
            l.placement_snap      = std::make_shared<const EplbLayerPlacement>(p);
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
            publish_stats();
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
    if (reg.top_k_override) {
        if (!*reg.top_k_override) throw std::invalid_argument("Invalid EPLB top_k override");
        reg.signature.top_k = *reg.top_k_override;
    }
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
    l.placement_snap = std::make_shared<const EplbLayerPlacement>(l.placement);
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
    const auto n       = layer_count();
    s.global.allocate(s.ctx, 2 * sizeof(U32));
    s.regime_count = config.resolve_pool_mode(s.cfg.serving_role) == EplbPoolMode::Unified ? 2 : 1;
    s.bank_stride  = s.experts;
    s.hits.allocate(s.ctx, (s.regime_count * s.bank_stride + 2 * n) * sizeof(U32));
    s.sample_width = std::max(s.sample_width, 1U);
    s.sample.allocate(s.ctx, n * s.sample_width * 4);
    s.sample_ring.allocate(s.ctx, kCoactSnapshots * s.sample.span.bytes);
    const bool gather_samples = s.group != nullptr && s.cfg.ep_size > 1U;
    if (gather_samples) {
        s.sample_gathered.allocate(s.ctx, s.cfg.ep_size * s.sample_ring.span.bytes);
    }
    constexpr U32 kTokenRing = 16U;
    s.tokens_host.allocate(s.ctx, kTokenRing * s.global.span.bytes, true);
    if (!s.cfg.ep_rank) {
        const std::size_t sample_bytes =
            (gather_samples ? s.cfg.ep_size : 1U) * s.sample_ring.span.bytes;
        const std::size_t count_bytes = s.hits.span.bytes;
        for (U32 k = 0; k < 2U; ++k) {
            s.samples_host[k].allocate(s.ctx, sample_bytes, true);
            s.counts_host[k].allocate(s.ctx, count_bytes, true);
        }
    }
    std::size_t max_slot_bytes = 0;
    for (auto it = s.layers.begin(); it != s.layers.end(); ++it) {
        auto& l             = *it;
        const auto& sig     = l.reg.signature;
        max_slot_bytes      = std::max(max_slot_bytes, sig.slot_bytes);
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
        if (l.curve.valid() && !s.regime_split_tokens) {
            const double ratio = static_cast<double>(sig.global_experts) / std::max(1U, sig.top_k);
            s.regime_split_tokens = std::max(256.0, 0.25 * ratio * l.curve.n_split);
        }
        l.publish(s.cfg.ep_rank, exec);
    }
    if (!s.regime_split_tokens) s.regime_split_tokens = 256.;
    s.calibrated_slot_tax_us       = s.calibrate_transfer_tax(max_slot_bytes, exec);
    s.stats.calibrated_slot_tax_us = s.calibrated_slot_tax_us;
    s.reset(exec);
    if (s.group && s.ctx) {
        // Warm up observation collectives (AllReduce U32 + AllGather sample_ring) once at
        // startup so the first live observation window never hits cold MR/channel registration.
        s.collect(exec);
        s.retire(exec);
        s.reset(exec);
    }
    s.start_async_planner();
    s.finalized = true;
}

const MoeLayerEplbView* EplbRuntime::layer_view(U32 id) const noexcept {
    return impl_->finalized && id < layer_count() ? &impl_->layers[id].view : nullptr;
}

ops::MoeHitCounter EplbRuntime::hit_counter(U32 id) const noexcept {
    auto& s = *impl_;
    if (!s.finalized || id >= layer_count()) return {};
    return {s.hits.data() + s.layers[id].offset,
            s.global.data() + 1,
            s.bank_stride,
            s.hits.data() + s.regime_count * s.bank_stride + 2 * id,
            s.sample.data<std::int32_t>() + id * s.sample_width,
            kCoactSampleTokens};
}

const U32* EplbRuntime::global_active_tokens_dev() const noexcept { return impl_->global.data(); }

void EplbRuntime::on_step_begin(std::uint64_t, U32 tokens,
                                std::span<const EplbStepDirective> directives,
                                const ExecutionView* compute) {
    auto& s            = *impl_;
    const auto exec    = s.execution(compute);
    const U32 cap      = s.cfg.max_routed_tokens_per_call;
    if (cap) tokens = std::min(tokens, cap);
    s.step_tokens      = tokens;
    s.peak_tokens_seen = std::max(s.peak_tokens_seen, tokens);
    if (tokens != s.last_uploaded_tokens) {
        // Update the graph-stable gate and counter selector in a single upload.
        s.bank                             = s.regime_count == 2 && tokens > s.regime_split_tokens;
        const U32 slot                     = s.token_ring_pos++ & 15U;
        s.tokens_host.data()[2 * slot]     = tokens;
        s.tokens_host.data()[2 * slot + 1] = s.bank;
        const auto bytes                   = s.global.span.bytes;
        copy(s.global.span, s.tokens_host.span.subspan(slot * bytes, bytes), exec);
        s.last_uploaded_tokens     = tokens;
    }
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
    const auto exec   = s.execution(compute);
    const auto window = std::min(s.cfg.config.fast_window_steps, s.cfg.config.slow_window_steps);
    const U32 stride  = std::max<U32>(1U, window / kCoactSnapshots);
    if (s.snap_count < kCoactSnapshots && (s.batch % stride == 0U || s.batch + 1U == window)) {
        const auto size = s.sample.span.bytes;
        copy(s.sample_ring.span.subspan(s.snap_count * size, size), s.sample.span, exec);
        ++s.snap_count;
    }
    ++s.batch;
    ++s.stats.steps_observed;
    const auto& config = s.cfg.config;
    const auto budget  = config.window_token_budget;
    const bool is_fast =
        s.fast_live.observe(s.bank, s.step_tokens, config.fast_window_steps, budget / 2);
    const bool is_slow =
        s.slow_live.observe(s.bank, s.step_tokens, config.slow_window_steps, budget);
    if (window_pending) *window_pending = is_fast || is_slow;
    if (is_fast || is_slow) {
        const U32 slot = s.readback_slot;
        s.readback_slot ^= 1U;
        s.collect(exec, slot);
        s.pending_windows.push_back({slot, is_fast, is_slow, s.fast_live, s.slow_live});
        s.batch      = 0;
        s.snap_count = 0;
        if (is_fast) s.fast_live = {};
        if (is_slow) s.slow_live = {};
    }
    const bool next_takes_sample =
        s.snap_count < kCoactSnapshots && (s.batch % stride == 0U || s.batch + 1U == window);
    if (!s.ctx || next_takes_sample) clear(s.sample.span, exec, -1);
    if ((is_fast || is_slow) && !window_pending) {
        s.retire(exec);
        finish_window(ack);
    } else {
        if (!s.cfg.ep_rank) s.propose_next(ack);
        s.publish_stats();
    }
    return ack;
}

void EplbRuntime::finish_window(EplbAckState& ack) {
    auto& s = *impl_;
    if (s.pending_windows.empty()) return;
    const auto t0          = std::chrono::steady_clock::now();
    const PendingWindow pw = s.pending_windows.front();
    s.pending_windows.pop_front();
    s.read_window(pw.slot);
    const auto t1 = std::chrono::steady_clock::now();
    if (pw.is_slow) ++s.stats.slow_windows;
    if (!s.cfg.ep_rank) {
        s.plan_window(pw);
        s.propose_next(ack);
    }
    // Publish the window, drift and proposal together, including deferred readbacks.
    s.publish_stats();
    const auto t2 = std::chrono::steady_clock::now();
    if (log::level() <= log::Level::Debug && !s.cfg.ep_rank) {
        const double read_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double prop_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "eplb_finish_window obs=%llu fast=%d slow=%d read_ms=%.2f propose_ms=%.2f",
                      static_cast<unsigned long long>(s.stats.steps_observed), int(pw.is_fast),
                      int(pw.is_slow), read_ms, prop_ms);
        log::debug("eplb", buf);
    }
    for (U32 i = 0; i < s.regime_count; ++i) {
        if (pw.is_fast) s.regimes[i].fast.reset(s.experts, layer_count());
        if (pw.is_slow) s.regimes[i].slow.reset(s.experts, layer_count());
    }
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
    const U32 cap = s.cfg.max_routed_tokens_per_call;
    s.step_tokens = cap ? std::min(tokens, cap) : tokens;
    for (U32 i = 0; i < hits.size(); ++i) {
        auto counter = hit_counter(i);
        if (hits[i].size() != s.layers[i].reg.signature.global_experts)
            throw std::invalid_argument("Wrong EPLB hit vector size");
        for (U32 e = 0; e < hits[i].size(); ++e)
            counter.base[s.bank * s.bank_stride + e] += hits[i][e];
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

EplbRuntimeStats EplbRuntime::stats() const noexcept {
    Impl::StatsWords words;
    for (;;) {
        const auto seq = impl_->stats_seq.load(std::memory_order_acquire);
        if (seq & 1U) continue;
        for (std::size_t i = 0; i < words.size(); ++i)
            words[i] = impl_->published_stats[i].load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (impl_->stats_seq.load(std::memory_order_acquire) == seq)
            return std::bit_cast<EplbRuntimeStats>(words);
    }
}
} // namespace ninfer::eplb
