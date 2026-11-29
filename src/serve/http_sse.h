#pragma once

#include "serve/generation_service.h"
#include "serve/http_transport.h"
#include "serve/request_log.h"

#include <httplib.h>

#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {

using SseSendError = std::function<bool(const ApiError&)>;

template <class Encoder, class Lifecycle, class MakeInternal>
bool finish_encoder_sse_stream(Encoder& encoder, const GenerationOutcome& outcome,
                               SseTransport& transport, httplib::DataSink& sink,
                               const std::shared_ptr<Lifecycle>& lifecycle,
                               MakeInternal&& make_internal, const SseSendError& send_error) {
    std::vector<std::string> terminal;
    try {
        terminal = encoder.finish(outcome);
    } catch (const std::exception& exception) {
        lifecycle->response_failure(
            make_internal_request_failure(RequestFailurePhase::ResponseRender, exception.what()));
        return send_error(make_internal(exception));
    }
    try {
        transport.write(terminal);
        sink.done();
        return true;
    } catch (const ClientDisconnected&) {
        lifecycle->response_failure(
            make_client_disconnected_failure(RequestFailurePhase::Transport));
        return false;
    }
}

// Wires the shared SSE chunked provider, cancellation/heartbeat transport, and lifecycle failure
// accounting across all streaming HTTP endpoints.
template <class Stream, class Lifecycle, class Hooks>
void serve_sse_stream(httplib::Response& res, GenerationService& service,
                      std::shared_ptr<Stream> stream, std::shared_ptr<Lifecycle> lifecycle,
                      Hooks hooks) {
    std::shared_ptr<Hooks> shared_hooks;
    try {
        shared_hooks = std::make_shared<Hooks>(std::move(hooks));
        prepare_sse_response(res);
        res.set_chunked_content_provider(
            "text/event-stream",
            [&service, stream, lifecycle, shared_hooks](
                std::size_t, httplib::DataSink& sink) mutable -> bool {
                auto& active_hooks = *shared_hooks;
                if (stream->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                SseTransport transport(sink, stream->cancelled);
                const SseSendError send_error = [&](const ApiError& error) {
                    try {
                        active_hooks.write_sse_error(transport, error);
                        sink.done();
                        return true;
                    } catch (const ClientDisconnected&) {
                        lifecycle->response_failure(
                            make_client_disconnected_failure(RequestFailurePhase::Transport));
                        return false;
                    } catch (const ResponseRenderFailure& exception) {
                        lifecycle->response_failure(make_internal_request_failure(
                            RequestFailurePhase::ResponseRender, exception.what()));
                        return false;
                    }
                };
                if constexpr (requires { active_hooks.on_open(transport); }) {
                    try {
                        active_hooks.on_open(transport);
                    } catch (const ClientDisconnected&) {
                        lifecycle->failure(
                            make_client_disconnected_failure(RequestFailurePhase::Transport));
                        return false;
                    } catch (const ResponseRenderFailure& exception) {
                        lifecycle->failure(make_internal_request_failure(
                            RequestFailurePhase::ResponseRender, exception.what()));
                        return send_error(active_hooks.make_internal(exception));
                    }
                }

                GenerationOutcome outcome;
                try {
                    StreamSink output;
                    active_hooks.configure_sink(output, transport);
                    output.is_cancelled = [&] { return transport.poll(); };
                    outcome             = service.run(stream->prepared, &output);
                } catch (const ClientDisconnected&) {
                    lifecycle->failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                } catch (const ResponseRenderFailure& exception) {
                    lifecycle->failure(make_internal_request_failure(
                        RequestFailurePhase::ResponseRender, exception.what()));
                    return send_error(active_hooks.make_internal(exception));
                } catch (const ApiException& exception) {
                    const ApiError error = active_hooks.normalize_error(exception.error());
                    lifecycle->failure(make_generation_request_failure(error));
                    return send_error(error);
                } catch (const std::exception& exception) {
                    lifecycle->failure(make_internal_request_failure(
                        RequestFailurePhase::Generation, exception.what()));
                    return send_error(active_hooks.make_internal(exception));
                }

                lifecycle->done(outcome);
                if (outcome.finish_reason == ninfer::FinishReason::Cancelled ||
                    stream->cancelled.load(std::memory_order_acquire)) {
                    lifecycle->response_failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                }
                return active_hooks.on_finish(outcome, transport, sink, send_error);
            },
            [stream, lifecycle](bool successful) {
                stream->cancelled.store(true, std::memory_order_release);
                if (!successful || !stream->started.load(std::memory_order_acquire)) {
                    lifecycle->failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                }
            });
    } catch (const std::exception& exception) {
        lifecycle->failure(
            make_internal_request_failure(RequestFailurePhase::ResponseRender, exception.what()));
        const auto& err_hooks = shared_hooks ? *shared_hooks : hooks;
        err_hooks.write_http_error(res, err_hooks.make_internal(exception));
    }
}

} // namespace ninfer::serve
