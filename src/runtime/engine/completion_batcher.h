#pragma once

#include "ninfer/types.h"
#include "runtime/engine/host_exposure.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Owns batched request completion staging, exposure finalization, and GenerationResult assembly.
template <class Request>
class CompletionBatcher {
public:
    using Clock = std::chrono::steady_clock;

    struct PendingCompletion {
        std::shared_ptr<Request> request;
        GenerationResult result;
        std::exception_ptr error;
        HostExposureClock exposure_end;
        bool ready = false;
    };

    class Scope {
    public:
        template <class PublishFn>
        Scope(CompletionBatcher& batcher, HostExposureTracker& exposure, PublishFn&& publish_fn)
            : batcher_(batcher), exposure_(exposure), owns_(batcher.scope_depth_++ == 0) {
            (void)publish_fn;
        }

        Scope(CompletionBatcher& batcher, HostExposureTracker& exposure)
            : batcher_(batcher), exposure_(exposure), owns_(batcher.scope_depth_++ == 0) {}

        ~Scope() {
            if (!active_) return;
            --batcher_.scope_depth_;
            if (owns_) batcher_.finish_exposure(exposure_);
        }

        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;

        template <class PublishAllFn>
        void publish(PublishAllFn&& publish_all) {
            if (!owns_) return;
            batcher_.finish_exposure(exposure_);
            publish_all();
            --batcher_.scope_depth_;
            active_ = false;
        }

    private:
        CompletionBatcher& batcher_;
        HostExposureTracker& exposure_;
        bool owns_   = false;
        bool active_ = true;
    };

    [[nodiscard]] bool empty() const noexcept { return pending_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return pending_.size(); }
    [[nodiscard]] PendingCompletion& at(std::size_t index) { return pending_[index]; }
    [[nodiscard]] std::vector<PendingCompletion>& entries() noexcept { return pending_; }

    [[nodiscard]] bool is_prepared(const std::shared_ptr<Request>& request) const {
        if (request->completion_index && pending_[*request->completion_index].ready) return true;
        std::lock_guard lock(request->mutex);
        return request->response_done;
    }

    PendingCompletion& retain(const std::shared_ptr<Request>& request,
                              HostExposureTracker& exposure) {
        if (scope_depth_) exposure.begin_completion_exposure();
        if (request->completion_index) return pending_[*request->completion_index];
        const auto index = pending_.size();
        pending_.push_back({request});
        request->completion_index = index;
        return pending_.back();
    }

    void finish_exposure(HostExposureTracker& exposure) noexcept {
        exposure.finish_completion_exposure([&](std::size_t idx) -> std::optional<HostExposureClock> {
            const auto& entry = pending_[idx];
            if (entry.ready) return entry.exposure_end;
            return std::nullopt;
        });
        for (auto& completed : pending_) {
            if (completed.ready && !completed.error)
                completed.result.stats.engine_timing =
                    completed.request->host_timing.public_snapshot();
        }
    }

    [[nodiscard]] static GenerationResult build_success_result(const std::shared_ptr<Request>& req,
                                                               FinishReason reason,
                                                               Clock::time_point now) {
        double prompt_wall_seconds     = 0.0;
        double generation_wall_seconds = 0.0;
        if (req->first_token) {
            if (!req->admitted_at || !req->last_token) {
                throw std::logic_error("observed request completed without stable timing bounds");
            }
            prompt_wall_seconds =
                std::chrono::duration<double>(*req->first_token - *req->admitted_at).count();
            generation_wall_seconds =
                std::chrono::duration<double>(*req->last_token - *req->first_token).count();
        }
        if (!req->queue_wait_recorded) {
            req->host_timing.queue_wait_ns = HostExposureTracker::elapsed_ns(req->submitted, now);
            req->queue_wait_recorded       = true;
        }
        GenerationResult result;
        result.stats.engine_request_id            = req->id;
        result.stats.admission                    = req->admission;
        result.stats.computed_prefill_tokens      = req->computed_prompt_tokens;
        result.stats.scheduling.preemptions       = req->preemption_count;
        result.stats.scheduling.replay_restores   = req->replay_restores;
        result.stats.scheduling.snapshot_restores = req->snapshot_restores;
        result.stats.scheduling.direct_restores   = req->direct_restores;
        result.stats.scheduling.replayed_tokens   = req->replayed_tokens;
        if (req->paused_at) {
            req->paused_ns += HostExposureTracker::elapsed_ns(*req->paused_at, now);
            req->paused_at.reset();
        }
        result.stats.scheduling.paused_ns            = req->paused_ns;
        result.stats.scheduling.device_to_host_bytes = req->device_to_host_bytes;
        result.stats.scheduling.host_to_device_bytes = req->host_to_device_bytes;
        result.prompt                                = req->prompt_summary;
        result.generated_token_ids                   = std::move(req->generated);
        result.content                               = std::move(req->content);
        result.reasoning                             = std::move(req->reasoning);
        result.stats.constraint                      = req->output.constraint_observation();
        result.tool_calls                            = req->output.take_tool_calls();
        result.tool_call_parse                       = req->output.tool_call_parse_diagnostics();
        result.reasoning_tokens                      = req->output.reasoning_tokens();
        result.finish_reason                         = reason;
        result.matched_stop_string                   = req->output.matched_stop_string();
        if (req->admitted_begin) {
            result.stats.reused_prompt_tokens = req->admitted_begin->reused_prompt_tokens;
            result.stats.prefix_reuse_path    = req->admitted_begin->prefix_reuse_path;
        }
        result.stats.executions = req->executions;
        if (!req->decode_by_batch.empty()) {
            result.stats.decode_by_batch.resize(req->decode_by_batch.rbegin()->first);
            for (auto& [batch, exposure] : req->decode_by_batch)
                result.stats.decode_by_batch[batch - 1] = std::move(exposure);
        }
        result.stats.max_rank_gpu           = req->max_rank_gpu;
        result.stats.timings.vision_seconds = req->max_rank_gpu[3].total_ns * 1.0e-9;
        const auto work_seconds             = [&](ExecutionKind kind) {
            return req->executions[static_cast<std::size_t>(kind)].total.total_ns * 1e-9;
        };
        result.stats.timings.prefill_seconds = work_seconds(ExecutionKind::Prefill);
        result.stats.timings.decode_seconds  = work_seconds(ExecutionKind::Decode);
        result.stats.timings.replay_seconds  = work_seconds(ExecutionKind::Replay);
        result.stats.timings.control_seconds = work_seconds(ExecutionKind::Control);
        result.stats.timings.prepare_seconds = req->prepare_seconds;
        result.stats.speculative             = std::move(req->speculative_stats);
        result.stats.thinking                = req->output.thinking_stats();
        if (req->first_token) {
            result.stats.timings.first_token_seconds =
                req->prepare_seconds +
                std::chrono::duration<double>(*req->first_token - req->submitted).count();
        }
        result.stats.timings.prompt_wall_seconds     = prompt_wall_seconds;
        result.stats.timings.generation_wall_seconds = generation_wall_seconds;
        result.stats.timings.total_seconds =
            req->prepare_seconds + std::chrono::duration<double>(now - req->submitted).count();
        return result;
    }

    template <class OnFinishedIdsFn, class PublishOneFn>
    void publish_all(OnFinishedIdsFn&& on_finished_ids, PublishOneFn&& publish_one) {
        if (pending_.empty()) return;
        std::vector<std::uint64_t> finished;
        finished.reserve(pending_.size());
        for (const auto& entry : pending_) {
            if (!entry.ready) throw std::logic_error("request completion was not prepared");
            finished.push_back(entry.request->id);
        }
        std::sort(finished.begin(), finished.end());
        on_finished_ids(finished);
        for (auto& entry : pending_) {
            publish_one(entry.request, std::move(entry.result), std::move(entry.error));
            entry.request->completion_index.reset();
        }
        pending_.clear();
    }

    template <class PublishOneFn>
    void drain_on_fail(PublishOneFn&& publish_one) noexcept {
        for (auto& entry : pending_) {
            publish_one(entry.request, std::move(entry.result), std::move(entry.error));
            entry.request->completion_index.reset();
        }
        pending_.clear();
    }

private:
    std::vector<PendingCompletion> pending_;
    std::uint32_t scope_depth_ = 0;
};

} // namespace ninfer::runtime
