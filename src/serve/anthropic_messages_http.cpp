#include "serve/http_server.h"

#include "serve/anthropic_messages.h"
#include "serve/http_sse.h"
#include "serve/http_transport.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {

void HttpServer::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    const std::string request_id = res.get_header_value("request-id");
    try {
        const AnthropicCountTokensRequest request =
            parse_anthropic_count_tokens_request(parse_json_body(req));
        const int input_tokens = service_->count_prompt_tokens(
            request.generation, [&req] { return client_disconnected(req); });
        res.set_content(make_anthropic_count_tokens_response(input_tokens), "application/json");
    } catch (const ApiException& exception) {
        write_anthropic_error(res, exception.error(), request_id);
    } catch (const std::exception& exception) {
        operational_log_.http_failure(
            "anthropic_count_tokens",
            make_internal_request_failure(RequestFailurePhase::Http, exception.what()), request_id);
        ApiError error;
        error.status  = 500;
        error.message = exception.what();
        write_anthropic_error(res, error, request_id);
    }
}

void HttpServer::handle_messages(const httplib::Request& req, httplib::Response& res) {
    const std::string request_id = res.get_header_value("request-id");

    AnthropicMessagesRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.launch.generation.max_tokens;
        request                   = parse_anthropic_messages_request(parse_json_body(req), limits);
    } catch (const ApiException& exception) {
        write_anthropic_error(res, exception.error(), request_id);
        return;
    } catch (const std::exception& exception) {
        operational_log_.http_failure(
            "anthropic_messages",
            make_internal_request_failure(RequestFailurePhase::Http, exception.what()), request_id);
        ApiError error;
        error.status  = 500;
        error.message = exception.what();
        write_anthropic_error(res, error, request_id);
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    RequestLogMetadata metadata{.http_request_id        = request_id,
                                .model                  = request.model,
                                .stream                 = request.stream,
                                .output_tokens_explicit = request.output_tokens_explicit};
    observations_.preparing(req_id, "anthropic_messages", metadata);
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(
            request.generation,
            request.stream ? GenerationConsumerMode::Streaming : GenerationConsumerMode::Aggregate,
            {.constraint_timings = true,
             .scheduling         = scheduling_observer(req_id, metadata.http_request_id),
             .first_token        = first_token_observer(req_id)},
            [&req] { return client_disconnected(req); });
    } catch (const ApiException& exception) {
        const ApiError error = normalize_anthropic_error(exception.error());
        record_request_rejected(make_request_rejection_log_context(
            req_id, "anthropic_messages", request.generation, metadata, error));
        write_anthropic_error(res, error, request_id);
        return;
    } catch (const std::exception& exception) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = exception.what();
        record_request_rejected(make_request_rejection_log_context(
            req_id, "anthropic_messages", request.generation, metadata, error));
        write_anthropic_error(res, error, request_id);
        return;
    }

    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity(request_id, request.model);
    metadata.response_id   = identity.message_id;
    const int input_tokens = prepared.prompt_tokens;

    auto lifecycle = begin_request(make_request_log_context(
        req_id, "anthropic_messages", request.generation, metadata, prepared));

    GenerationOutcome aggregate;
    try {
        if (request.stream) {
            service_->wait_for_admission(prepared, [&req] { return client_disconnected(req); });
        } else {
            aggregate =
                service_->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        }
    } catch (const ApiException& exception) {
        const ApiError error = normalize_anthropic_error(exception.error());
        lifecycle->failure(make_generation_request_failure(error));
        write_anthropic_error(res, error, request_id);
        return;
    } catch (const std::exception& exception) {
        lifecycle->failure(
            make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
        ApiError error;
        error.status  = 500;
        error.message = exception.what();
        write_anthropic_error(res, error, request_id);
        return;
    }

    if (!request.stream) {
        lifecycle->done(aggregate);
        try {
            set_owned_json_content(res, make_anthropic_messages_response(identity, aggregate),
                                   prepared.lifetime);
        } catch (const ApiException& exception) {
            const ApiError error = normalize_anthropic_error(exception.error());
            lifecycle->response_failure(
                make_request_failure(RequestFailurePhase::ResponseRender, error));
            write_anthropic_error(res, error, request_id);
        } catch (const std::exception& exception) {
            lifecycle->response_failure(make_internal_request_failure(
                RequestFailurePhase::ResponseRender, exception.what()));
            ApiError error;
            error.status  = 500;
            error.message = exception.what();
            write_anthropic_error(res, error, request_id);
        }
        return;
    }

    std::shared_ptr<HttpGenerationStream> stream;
    std::shared_ptr<AnthropicMessagesStream> encoder;
    try {
        stream  = std::make_shared<HttpGenerationStream>(std::move(prepared));
        encoder = std::make_shared<AnthropicMessagesStream>(identity, input_tokens,
                                                            request.eager_tool_inputs);
    } catch (const std::exception& exception) {
        lifecycle->failure(
            make_internal_request_failure(RequestFailurePhase::ResponseRender, exception.what()));
        ApiError error;
        error.status  = 500;
        error.message = exception.what();
        write_anthropic_error(res, error, request_id);
        return;
    }

    struct AnthropicSseHooks {
        std::shared_ptr<AnthropicMessagesStream> encoder;
        std::shared_ptr<RequestLifecycle> lifecycle;
        std::string request_id;

        static ApiError make_internal(const std::exception& exception) {
            ApiError error;
            error.status  = 500;
            error.message = exception.what();
            return error;
        }
        static ApiError normalize_error(const ApiError& error) {
            return normalize_anthropic_error(error);
        }
        void write_sse_error(SseTransport& transport, const ApiError& error) const {
            if (!encoder->started()) {
                render_and_write(transport, [&] { return encoder->start(); });
            }
            render_and_write(transport, [&] { return encoder->error(error); });
        }
        void write_http_error(httplib::Response& response, const ApiError& error) const {
            write_anthropic_error(response, error, request_id);
        }
        void configure_sink(StreamSink& output, SseTransport& transport) const {
            output.on_start = [&, this](const ninfer::GenerationStart& start) {
                render_and_write(transport, [&] { return encoder->start(start); });
            };
            output.on_reasoning = [&, this](const std::string& text) {
                render_and_write(transport, [&] { return encoder->reasoning_delta(text); });
            };
            output.on_content = [&, this](const std::string& text) {
                render_and_write(transport, [&] { return encoder->content_delta(text); });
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
                     AnthropicSseHooks{std::move(encoder), lifecycle, request_id});
}

} // namespace ninfer::serve
