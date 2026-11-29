#pragma once

#include "ninfer/types.h"
#include "runtime/engine/request_record.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Shared off-lock request preparation used by both single-replica EngineCore and ClusterEngineCore.
template <class ModelContract>
[[nodiscard]] std::shared_ptr<RequestRecord<ModelContract>>
prepare_request_record(const typename ModelContract::Frontend& frontend,
                       std::size_t kv_pool_count, std::uint32_t max_context,
                       std::uint32_t speculative_positions, std::uint64_t request_id,
                       std::uint64_t publication_order,
                       typename ModelContract::PreparedPrompt prompt, PromptSummary prompt_summary,
                       double prepare_seconds, ResolvedRequestOptions options,
                       OutputConsumerMode consumer_mode, GenerationObservationOptions observation,
                       std::chrono::steady_clock::time_point submitted,
                       std::chrono::steady_clock::time_point pending_deadline) {
    using Clock   = std::chrono::steady_clock;
    using Request = RequestRecord<ModelContract>;

    const auto constraint_started = observation.constraint_timings ? Clock::now() : submitted;
    auto output                   = frontend.make_output_session(
        prompt, options.stop, options.output, options.execution.thinking, options.constraint,
        options.tool_choice);
    if (Clock::now() >= pending_deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired during grammar preparation");
    }
    const std::uint32_t capacity_output =
        max_context - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
    try {
        output.validate_generation_capacity(
            std::min(options.execution.requested_output_tokens, capacity_output));
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }
    const auto ready = Clock::now();
    output.observe_constraint(observation.constraint_timings,
                              std::chrono::duration<double>(ready - constraint_started).count());
    prepare_seconds += std::chrono::duration<double>(ready - submitted).count();
    auto request = std::make_shared<Request>(
        request_id, publication_order, std::move(prompt), std::move(output), prompt_summary,
        prepare_seconds, std::move(options), consumer_mode, std::move(observation),
        pending_deadline, ready);
    request->speculative_stats.attempted_per_position.resize(speculative_positions);
    request->speculative_stats.accepted_per_position.resize(speculative_positions);
    request->context_transfers.resize(kv_pool_count + 1);
    return request;
}

// Stateless consumer-side wait/streaming pump shared by EngineCore and ClusterEngineCore.
// Guarantees consistent cancellation propagation and ConsumerGuard cleanup on all paths.
struct RequestWaiter {
    template <class Request, class CancelFn>
    static void wait_for_admission(const std::shared_ptr<Request>& request,
                                   const CancellationView& cancellation, CancelFn&& on_cancel) {
        try {
            for (;;) {
                const bool cancelled = cancellation.requested();
                std::unique_lock lock(request->mutex);
                if (request->error) { std::rethrow_exception(request->error); }
                if (cancelled || request->cancelled.load(std::memory_order_acquire) ||
                    (request->response_done &&
                     request->result.finish_reason == FinishReason::Cancelled)) {
                    throw RequestError(RequestErrorKind::Cancelled,
                                       "inference request cancelled while waiting for admission");
                }
                if (request->generation_start || request->response_done) { return; }
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->generation_start.has_value() || request->response_done;
                });
            }
        } catch (...) {
            on_cancel(request);
            throw;
        }
    }

    template <class Request, class CancelFn, class ReleaseConsumerFn>
    static GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                             const CancellationView& cancellation,
                                             CancelFn&& on_cancel,
                                             ReleaseConsumerFn&& on_release_consumer) {
        struct ConsumerGuard {
            ReleaseConsumerFn& release;
            std::shared_ptr<Request>& req;
            ~ConsumerGuard() { release(req); }
        } guard{on_release_consumer, request};

        std::exception_ptr caller_error;
        bool scheduling_failed   = false;
        const auto fail_consumer = [&] {
            if (caller_error == nullptr) { caller_error = std::current_exception(); }
            on_cancel(request);
        };
        std::optional<GenerationStart> start;
        bool start_delivered = false;
        std::optional<PromptProgress> progress;
        std::vector<typename Request::StreamEvent> events;
        for (;;) {
            start.reset();
            progress.reset();
            events.clear();
            bool done = false;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->response_done ||
                           (!start_delivered && request->generation_start) ||
                           request->stream_progress.has_value() || !request->events.empty();
                });
                if (!start_delivered && request->generation_start) {
                    start           = request->generation_start;
                    start_delivered = true;
                }
                progress = std::move(request->stream_progress);
                request->stream_progress.reset();
                events.swap(request->events);
                done = request->response_done;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (start) { sink->start(std::move(*start)); }
                    if (progress) { sink->progress(std::move(*progress)); }
                } catch (...) { fail_consumer(); }
            }
            for (auto& event : events) {
                if (const auto* scheduling =
                        std::get_if<std::unique_ptr<GenerationSchedulingObservation>>(&event)) {
                    if (scheduling_failed) { continue; }
                    try {
                        request->observation.scheduling(**scheduling);
                    } catch (...) {
                        scheduling_failed = true;
                        fail_consumer();
                    }
                } else if (const auto* first_token =
                               std::get_if<GenerationFirstTokenObservation>(&event)) {
                    if (caller_error == nullptr) {
                        try {
                            request->observation.first_token(*first_token);
                        } catch (...) { fail_consumer(); }
                    }
                } else if (caller_error == nullptr && sink != nullptr) {
                    try {
                        if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                            sink->timing(std::move(*timing));
                        } else {
                            sink->publish(std::move(std::get<OutputEvent>(event)));
                        }
                    } catch (...) { fail_consumer(); }
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) { on_cancel(request); }
                } catch (...) { fail_consumer(); }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }
};

// Shared RAII submission handle returned by both EngineCore::submit and ClusterEngineCore::submit.
template <class Owner, class Request>
class RequestSubmission {
public:
    RequestSubmission() noexcept = default;
    RequestSubmission(Owner& owner, std::shared_ptr<Request> request) noexcept
        : owner_(&owner), request_(std::move(request)) {}

    ~RequestSubmission() { reset(); }

    RequestSubmission(RequestSubmission&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

    RequestSubmission& operator=(RequestSubmission&& other) noexcept {
        if (this != &other) {
            reset();
            owner_   = std::exchange(other.owner_, nullptr);
            request_ = std::move(other.request_);
        }
        return *this;
    }

    RequestSubmission(const RequestSubmission&)            = delete;
    RequestSubmission& operator=(const RequestSubmission&) = delete;

    [[nodiscard]] std::uint64_t request_id() const noexcept {
        return request_ ? request_->id : 0;
    }

    void wait_for_admission(const CancellationView& cancellation) {
        if (owner_ == nullptr || request_ == nullptr) {
            throw std::logic_error("concurrent submission is empty");
        }
        owner_->wait_for_admission(request_, cancellation);
    }

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        if (owner_ == nullptr || request_ == nullptr) {
            throw std::logic_error("concurrent submission is empty");
        }
        const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
        if (streaming != (sink != nullptr)) {
            throw std::invalid_argument(
                "GenerationHandle wait sink does not match its submitted consumer mode");
        }
        Owner* owner = std::exchange(owner_, nullptr);
        return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
    }

private:
    void reset() noexcept {
        if (owner_ != nullptr && request_ != nullptr) {
            owner_->abandon_request(std::move(request_));
        }
        owner_ = nullptr;
    }

    Owner* owner_ = nullptr;
    std::shared_ptr<Request> request_;
};

} // namespace ninfer::runtime
