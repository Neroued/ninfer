#include "serve/http_server.h"

#include "serve/http_sse.h"
#include "serve/http_transport.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

std::string sse_error_event(const ApiError& error) {
    return "data: " + make_error_body(error) + "\n\n";
}

ApiError chat_internal_error(const std::exception& exception) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = exception.what();
    return error;
}

} // namespace

void HttpServer::handle_chat_completions(const httplib::Request& req, httplib::Response& res) {
    OpenAIChatRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.launch.generation.max_tokens;
        request                   = parse_chat_completion_request(parse_json_body(req), limits);
        validate_openai_model(request.model, public_model_id_);
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    RequestLogMetadata metadata{.http_request_id        = res.get_header_value("x-request-id"),
                                .model                  = request.model,
                                .stream                 = request.stream,
                                .output_tokens_explicit = request.output_tokens_explicit};
    observations_.preparing(req_id, "openai_chat_completions", metadata);
    PreparedRequest prepared;
    try {
        ninfer::GenerationObservationOptions observation{
            .constraint_timings = true,
            .live_timings       = request.stream && request.timings_per_token,
            .prompt_progress    = request.stream && request.return_progress,
            .scheduling         = scheduling_observer(req_id, metadata.http_request_id),
            .first_token        = first_token_observer(req_id),
        };
        prepared = service_->prepare(
            request.generation,
            request.stream ? GenerationConsumerMode::Streaming : GenerationConsumerMode::Aggregate,
            std::move(observation), [&req] { return client_disconnected(req); });
    } catch (const ApiException& exception) {
        record_request_rejected(make_request_rejection_log_context(
            req_id, "openai_chat_completions", request.generation, metadata, exception.error()));
        write_openai_error(res, exception.error());
        return;
    } catch (const std::exception& exception) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = exception.what();
        record_request_rejected(make_request_rejection_log_context(
            req_id, "openai_chat_completions", request.generation, metadata, error));
        write_openai_error(res, error);
        return;
    }

    const OpenAIChatResponseIdentity identity = make_openai_chat_response_identity(request.model);
    metadata.response_id                      = identity.id;
    auto lifecycle                            = begin_request(make_request_log_context(
        req_id, "openai_chat_completions", request.generation, metadata, prepared));

    GenerationOutcome aggregate;
    try {
        if (request.stream) {
            service_->wait_for_admission(prepared, [&req] { return client_disconnected(req); });
        } else {
            aggregate =
                service_->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        }
    } catch (const ApiException& exception) {
        lifecycle->failure(make_generation_request_failure(exception.error()));
        write_openai_error(res, exception.error());
        return;
    } catch (const std::exception& exception) {
        lifecycle->failure(
            make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = exception.what();
        write_openai_error(res, error);
        return;
    }

    if (!request.stream) {
        lifecycle->done(aggregate);
        try {
            set_owned_json_content(res, make_chat_completion_response(identity, aggregate),
                                   prepared.lifetime);
        } catch (const std::exception& exception) {
            lifecycle->response_failure(make_internal_request_failure(
                RequestFailurePhase::ResponseRender, exception.what()));
            ApiError error;
            error.status  = 500;
            error.type    = "internal_error";
            error.message = exception.what();
            write_openai_error(res, error);
        }
        return;
    }

    const bool return_progress   = request.return_progress;
    const bool timings_per_token = request.timings_per_token;
    std::shared_ptr<HttpGenerationStream> stream;
    std::shared_ptr<OpenAIChatStream> encoder;
    try {
        stream  = std::make_shared<HttpGenerationStream>(std::move(prepared));
        encoder = std::make_shared<OpenAIChatStream>(identity, request.include_usage,
                                                     timings_per_token, return_progress);
    } catch (const std::exception& exception) {
        lifecycle->failure(
            make_internal_request_failure(RequestFailurePhase::ResponseRender, exception.what()));
        write_openai_error(res, chat_internal_error(exception));
        return;
    }

    struct ChatSseHooks {
        std::shared_ptr<OpenAIChatStream> encoder;
        std::shared_ptr<RequestLifecycle> lifecycle;
        bool return_progress   = false;
        bool timings_per_token = false;

        static ApiError make_internal(const std::exception& exception) {
            return chat_internal_error(exception);
        }
        static ApiError normalize_error(const ApiError& error) { return error; }
        static void write_sse_error(SseTransport& transport, const ApiError& error) {
            render_and_write(transport, [&] { return sse_error_event(error); });
        }
        static void write_http_error(httplib::Response& response, const ApiError& error) {
            write_openai_error(response, error);
        }
        void on_open(SseTransport& transport) const {
            render_and_write(transport, [&] { return encoder->start(); });
        }
        void configure_sink(StreamSink& output, SseTransport& transport) const {
            output.on_start = [&, this](const ninfer::GenerationStart& start) {
                encoder->note_start(start);
                if (return_progress) {
                    render_and_write(transport,
                                     [&] { return encoder->initial_prompt_progress(); });
                }
            };
            if (return_progress) {
                output.on_progress = [&, this](const ninfer::PromptProgress& progress) {
                    render_and_write(transport,
                                     [&] { return encoder->prompt_progress(progress); });
                };
            }
            if (timings_per_token) {
                output.on_timing = [this](const ninfer::GenerationTimingObservation& timing) {
                    encoder->note_timing(timing);
                };
            }
            output.on_content = [&, this](const std::string& text) {
                render_and_write(transport, [&] { return encoder->content_delta(text); });
            };
            output.on_reasoning = [&, this](const std::string& text) {
                render_and_write(transport, [&] { return encoder->reasoning_delta(text); });
            };
            output.on_tool_start = [&, this](const ninfer::ToolCallStart& event) {
                render_and_write(transport, [&] { return encoder->tool_start(event); });
            };
            output.on_tool_arguments = [&, this](const ninfer::ToolArgumentsDelta& event) {
                render_and_write(transport, [&] { return encoder->tool_arguments(event); });
            };
            output.on_tool_end = [&, this](const ninfer::ToolCallEnd& event) {
                render_and_write(transport, [&] { return encoder->tool_end(event); });
            };
        }
        bool on_finish(const GenerationOutcome& outcome, SseTransport& transport,
                       httplib::DataSink& sink, const SseSendError& send_error) const {
            return finish_encoder_sse_stream(*encoder, outcome, transport, sink, lifecycle,
                                             make_internal, send_error);
        }
    };

    serve_sse_stream(res, *service_, std::move(stream), lifecycle,
                     ChatSseHooks{std::move(encoder), lifecycle, return_progress, timings_per_token});
}

} // namespace ninfer::serve
